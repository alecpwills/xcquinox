"""xcquinox.pipeline.solver_manual: Manual JAX-native SCF backend.

Implements run_manual_scf via an unrolled jax.lax.scan over cycles.
Fully differentiable end-to-end through eqx.filter_value_and_grad.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp

from xcquinox.pipeline.solver import (
    SolverConfig,
    SolverMode,
    FeaturePolicy,
    SCFResult,
    LinearMixer,
    EnergyConvergence,
    MixerState,
    _oneshot_result,
    _contract_dm_to_grid_with_nabla,
    _reassemble_features,
)

# Shared regularization constants live in ``solver`` so manual + oneshot
# paths cannot silently diverge.
from xcquinox.pipeline.solver import (
    DEGENERACY_REG,
    SYM_BREAK_SHIFT,
    _sym_break_diag as _symmetry_breaking_perturbation,
    eigh_ignoring_tied_pairs,
)


def _diagonalize_roothaan(F: jnp.ndarray, S: jnp.ndarray, nocc: int) -> jnp.ndarray:
    """Cholesky-transform Fock, eigh, rebuild DM. Restricted (factor of 2).

    ``nocc`` may be a non-integer count (the fractional-charge diagnostics):
    the mask ``clip(nocc - i, 0, 1)`` fills the orbitals in order and puts
    the fraction in the orbital after the last full one, and is the integer
    mask at every integer.

    Uses the occupation-mask form ``(C * occ) @ C.T`` rather than slicing
    ``C[:, :nocc] @ C[:, :nocc].T``. Both are algebraically equivalent
    but the slice form's reverse-mode gradient through multi-cycle
    ``lax.scan`` (eigh on Fock with degenerate p-orbital eigenvalues)
    can produce NaN that propagates via 0*NaN=NaN. The mask form avoids
    that pathway and matches the UKS path's convention.
    """
    nao = S.shape[0]
    S_reg = S + DEGENERACY_REG * jnp.eye(nao)
    L = jnp.linalg.cholesky(S_reg)
    L_inv = jnp.linalg.inv(L)
    # The tiny diagonal perturbation lifts forward eigenvalue degeneracy so the
    # reverse-mode eigh gradient (which carries 1/(lambda_i - lambda_j)) stays
    # finite at degenerate p-orbital shells, the NaN-gradient bug this guards.
    # It is intentionally in the FORWARD eigh (that is what lifts the
    # degeneracy); it therefore biases the converged DM/energy. Each
    # eigenvalue moves by at most SYM_BREAK_SHIFT (Weyl bound, 1e-6);
    # measured converged-E shifts sit orders below that bound (round-off
    # scale on non-degenerate systems). Sizing window and enforcement:
    # solver.py block comment + tests/test_sym_break_shift.py. A
    # "gradient-only" form would not lift the forward degeneracy and so
    # would not fix the gradient.
    # eigh_ignoring_tied_pairs covers the pairs the shift cannot separate:
    # those of the fictitious orbitals of a shape-padded record, whose
    # eigenvalues can be bitwise equal (solver.py).
    F_orth = L_inv @ F @ L_inv.T + jnp.diag(_symmetry_breaking_perturbation(nao, F.dtype))
    _, C_orth = eigh_ignoring_tied_pairs(F_orth, nocc)
    C = L_inv.T @ C_orth
    occ = jnp.clip(nocc - jnp.arange(nao), 0.0, 1.0).astype(F.dtype)
    return 2.0 * (C * occ) @ C.T


def _diagonalize_roothaan_unrestricted(
    F: jnp.ndarray, S: jnp.ndarray, nocc: int,
) -> jnp.ndarray:
    """Cholesky-transform Fock, eigh, rebuild one-spin DM. No factor of 2.

    ``nocc`` may be a non-integer count (the fractional-charge diagnostics):
    the mask ``clip(nocc - i, 0, 1)`` fills the orbitals in order and puts
    the fraction in the orbital after the last full one, and is the integer
    mask at every integer.

    When ``nocc == 0`` (beta channel of a UKS atom with one unpaired electron,
    e.g., H spin=1) eigh is bypassed entirely and a zero DM returned. Otherwise
    use an occupation-mask ``(C * occ) @ C.T`` instead of ``C[:, :nocc] @
    C[:, :nocc].T``. The slice form is algebraically equivalent but its
    reverse-mode gradient through multi-cycle ``lax.scan`` (multi-cycle
    eigh on a Fock with degenerate p-orbital eigenvalues) produces NaN
    that then pollutes everything via ``0 * NaN = NaN`` in IEEE arithmetic.
    """
    nao = S.shape[0]
    # Fast-path the empty channel only on the concrete-int default path. A traced
    # (padded) nocc=0 falls through: the all-zero occupation mask below rebuilds a
    # zero DM, keeping the padded kernel electron-count-agnostic (NaN-safety pinned
    # by the padded fully-polarized-atom test).
    if isinstance(nocc, int) and nocc == 0:
        return jnp.zeros((nao, nao), dtype=jnp.result_type(F, S))
    S_reg = S + DEGENERACY_REG * jnp.eye(nao)
    L = jnp.linalg.cholesky(S_reg)
    L_inv = jnp.linalg.inv(L)
    # The tiny diagonal perturbation lifts forward eigenvalue degeneracy so the
    # reverse-mode eigh gradient (which carries 1/(lambda_i - lambda_j)) stays
    # finite at degenerate p-orbital shells, the NaN-gradient bug this guards.
    # It is intentionally in the FORWARD eigh (that is what lifts the
    # degeneracy); it therefore biases the converged DM/energy. Each
    # eigenvalue moves by at most SYM_BREAK_SHIFT (Weyl bound, 1e-6);
    # measured converged-E shifts sit orders below that bound (round-off
    # scale on non-degenerate systems). Sizing window and enforcement:
    # solver.py block comment + tests/test_sym_break_shift.py. A
    # "gradient-only" form would not lift the forward degeneracy and so
    # would not fix the gradient.
    # eigh_ignoring_tied_pairs covers the pairs the shift cannot separate:
    # those of the fictitious orbitals of a shape-padded record, whose
    # eigenvalues can be bitwise equal (solver.py).
    F_orth = L_inv @ F @ L_inv.T + jnp.diag(_symmetry_breaking_perturbation(nao, F.dtype))
    _, C_orth = eigh_ignoring_tied_pairs(F_orth, nocc)
    C = L_inv.T @ C_orth
    # Occupation-mask rebuild (diag(occ) weights each orbital by its
    # occupation: 1 or 0 at an integer count).
    occ = jnp.clip(nocc - jnp.arange(nao), 0.0, 1.0).astype(F.dtype)
    return (C * occ) @ C.T


def _compute_j_matrix(D: jnp.ndarray, eri: jnp.ndarray) -> jnp.ndarray:
    """Build J[D] = sum_kl eri[ij,kl] * D[kl] from a 4-index s1 ERI tensor."""
    return jnp.einsum("ijkl,kl->ij", eri, D)


def _resolve_coulomb(config: SolverConfig, mol_data: dict):
    """Return a function ``D -> J``. Uses the density-fitted 3-index ``cderi``
    contraction when ``SolverConfig.density_fit`` is set and ``mol_data['cderi']``
    is present, else the full-ERI contraction. Both are JAX einsums on
    NN-independent precomputed tensors -> the SCF stays differentiable."""
    use_df = bool(getattr(config, "density_fit", False)) and \
        (mol_data.get("cderi") is not None)
    if use_df:
        from xcquinox.pipeline.df_jk import compute_j_df
        cderi = mol_data["cderi"]
        return lambda D: compute_j_df(D, cderi)
    eri = mol_data["eri"]
    return lambda D: _compute_j_matrix(D, eri)


def _compute_total_energy(
    model,
    D: jnp.ndarray,
    rho: jnp.ndarray,
    sigma: jnp.ndarray,
    features: jnp.ndarray,
    grid_weights: jnp.ndarray,
    h_core: jnp.ndarray,
    J: jnp.ndarray,
    e_nuc: jnp.ndarray,
) -> jnp.ndarray:
    """E_total = e_nuc + Tr[h·D] + 0.5·Tr[J·D] + ∫ exc_nn dw.

    Section 5.2 of the spec proves this reduces to fixed_density_total_energy
    when D=D_PBE and J=J[D_PBE]. The ONESHOT fast-path bypasses this helper
    for byte-identical regression; it's only invoked when max_cycles > 0.
    """
    E_xc_nn = jnp.sum(grid_weights * model.eval_exc(rho, sigma, features))
    E_one = jnp.einsum("ij,ij->", h_core, D)
    E_coul = 0.5 * jnp.einsum("ij,ij->", J, D)
    return e_nuc + E_one + E_coul + E_xc_nn


def _compute_total_energy_uks(
    model,
    D_a: jnp.ndarray,
    D_b: jnp.ndarray,
    rho_a: jnp.ndarray,
    rho_b: jnp.ndarray,
    sigma_aa: jnp.ndarray,
    sigma_bb: jnp.ndarray,
    sigma_tot: jnp.ndarray,
    features_a: jnp.ndarray,
    features_b: jnp.ndarray,
    features_tot: jnp.ndarray,
    grid_weights: jnp.ndarray,
    h_core: jnp.ndarray,
    J_total: jnp.ndarray,
    e_nuc: jnp.ndarray,
) -> jnp.ndarray:
    """UKS total energy with the SOLV-01 SPLIT NN XC.

    E_total = e_nuc + Tr[h·(D_a+D_b)] + 0.5·Tr[J_total·(D_a+D_b)] + E_xc^NN

    E_xc^NN = 0.5 * sum_g w_g [eps_x(2 rho_a, 4 sigma_aa, f_a)
                              + eps_x(2 rho_b, 4 sigma_bb, f_b)]
            +       sum_g w_g  eps_c(rho_tot, sigma_tot, f_tot)

    Only EXCHANGE obeys the spin-scaling relation (Oliver & Perdew, Phys.
    Rev. A 20, 397 (1979)). CORRELATION is evaluated ONCE on the TOTAL
    density (zeta=0), because the model's correlation baseline
    ``pw92c_unpolarized_scalar`` is spin-unpolarized (von Barth & Hedin,
    J. Phys. C 5, 1629 (1972); PW92, Phys. Rev. B 45, 13244 (1992)).

    The functional derivative of this E_xc w.r.t. D_s is exactly the split
    V_xc that ``_vxc_nn_spin`` builds (vx spin-scaled per spin + shared vc
    on the total density), which the finite-difference consistency test
    guards. ``sigma_tot`` must be |nabla rho_tot|^2 = sigma_aa + 2 sigma_ab
    + sigma_bb computed by the caller from nabla_rho_a + nabla_rho_b.

    EXACT SPIN SCALING FOR DESCRIPTOR FEATURES. ``features_a`` and
    ``features_b`` are the descriptor blocks of the symmetric doubled densities
    diag(P_a, P_a) and diag(P_b, P_b) -- the spin-unpolarized systems the
    Oliver-Perdew relation refers to -- so the relation stays exact with
    density-matrix descriptors active. ``features_tot`` is the physical block
    that the spin-interpolated correlation term consumes. At rho_a = rho_b the
    three coincide and this reduces to the RKS functional exactly. See
    ``oneshot.split_exc_energy_uks``.

    ``split_exc_energy_uks`` evaluates correlation with the real
    zeta-dependent PW92 baseline when ``cnet.use_spin_polarization`` is set
    (Dick & Fernandez-Serra, PRB 104 L161109 (2021)); flag False keeps the
    zeta=0 total-density correlation. The SCF Fock build below matches.
    """
    from xcquinox.pipeline.oneshot import split_exc_energy_uks

    D_tot = D_a + D_b
    E_one = jnp.einsum("ij,ij->", h_core, D_tot)
    E_coul = 0.5 * jnp.einsum("ij,ij->", J_total, D_tot)
    E_xc_nn = split_exc_energy_uks(
        model, rho_a, rho_b, sigma_aa, sigma_bb, sigma_tot,
        features_a, features_b, features_tot, grid_weights,
    )
    return e_nuc + E_one + E_coul + E_xc_nn


def _build_mixer(config: SolverConfig):
    """Instantiate mixer from config via the MIXER_REGISTRY.

    Looks up ``config.mixer_name`` in ``MIXER_REGISTRY`` and instantiates
    the class with kwargs from ``config.mixer_kwargs``. New mixer types
    only need to subclass ``Mixer`` with a unique ``registry_name`` and
    use ``@register_mixer``: no edits to this function are required.

    Note: ``config.mixer_kwargs`` is typed as ``tuple[tuple[str, float],
    ...]`` (frozen + hashable for jit cache keys); kwargs are converted
    to a dict and passed to ``__init__``. Mixers that need non-float
    kwargs should validate types in their own ``__init__``.
    """
    from xcquinox.pipeline.solver import MIXER_REGISTRY
    cls = MIXER_REGISTRY.get(config.mixer_name)
    if cls is None:
        raise NotImplementedError(
            f"mixer {config.mixer_name!r} not registered; available: "
            f"{sorted(MIXER_REGISTRY)}"
        )
    kwargs = {k: v for k, v in config.mixer_kwargs}
    return cls(**kwargs)


def _build_criterion(config: SolverConfig):
    """Instantiate convergence criterion from config via CRITERION_REGISTRY.

    Mirrors the ``_build_mixer`` registry-driven pattern: any subclass
    of ``ConvergenceCriterion`` decorated with ``@register_criterion``
    is dispatched here automatically, so adding a criterion needs no
    edits to this function.
    """
    from xcquinox.pipeline.solver import CRITERION_REGISTRY
    cls = CRITERION_REGISTRY.get(config.convergence_name)
    if cls is None:
        raise NotImplementedError(
            f"criterion {config.convergence_name!r} not registered; "
            f"available: {sorted(CRITERION_REGISTRY)}"
        )
    return cls(tol=config.conv_tol)


class SCFCycleState(NamedTuple):
    density_matrix: jnp.ndarray
    energy: jnp.ndarray
    mixer_state: MixerState
    converged: jnp.ndarray
    cycles_run: jnp.ndarray
    # The latched OR of the criterion over the cycles run so far; equal to
    # ``converged`` under the convergence freeze.
    converged_ever: jnp.ndarray
    # max |D_mixed - D_cur| of the last cycle that advanced the state.
    dm_residual: jnp.ndarray


def _convergence_flags(converged_ever_prev, is_conv, freeze_on_convergence):
    """``(converged, converged_ever)`` after a cycle whose criterion read
    ``is_conv``.

    ``converged_ever`` is the OR of the criterion over every cycle so far.
    Under the convergence freeze the state stops advancing once the criterion
    has fired, so the latched flag IS the final state's flag and ``converged``
    is the same OR. Without the freeze every cycle keeps running (dpyscf's
    loop), so an early cycle that dipped below the tolerance says nothing
    about the final density: ``converged`` is then the LAST cycle's
    criterion, and the latched OR is reported separately.
    """
    ever = converged_ever_prev | is_conv
    if freeze_on_convergence:
        return ever, ever
    return is_conv, ever


# mol_data keys that, when present, enter the Fock-noise key: the training
# loop's update counter and the molecule's index in the run's molecule list
# (see train._stamp_fock_noise_keys). Carried as 0-d int32 arrays so they are
# traced under the per-molecule jit and never key a recompile.
FOCK_NOISE_UPDATE_KEY = "fock_noise_update"
FOCK_NOISE_MOL_ID_KEY = "fock_noise_mol_id"


def _fock_noise(config, cycle, shape, channel: int = 0,
                update=None, mol_id=None):
    """The executed xc-diff protocol's degeneracy noise (Dick & Fernandez-Serra
    2021): a symmetrized half-normal perturbation of the ASSEMBLED Fock,
    |N(0,1)| * fock_noise_std with noise + noise.T, applied between Fock
    assembly and the Roothaan diagonalization on the differentiable path
    only -- the forward-only readout stays exact. Byte-identical SCF at std 0
    (never called then).

    The reference protocol (dpyscf torch_routines.py, the training SCF loop)
    draws ``abs(randn) * 1e-5``, symmetrized, afresh on every cycle of every
    training call, so no two updates and no two molecules see the same
    perturbation. The key here is PRNGKey(fock_noise_seed) folded with the
    cycle counter and the spin channel (UKS), and, when the molecule's data
    carries them, with the training loop's update counter and the molecule's
    id: ``update`` and ``mol_id`` are 0-d int32 arrays from ``mol_data``
    (FOCK_NOISE_UPDATE_KEY, FOCK_NOISE_MOL_ID_KEY), folded in only when
    present, so a caller that does not set them gets the draw of the cycle
    and channel alone, bit for bit."""
    key = jax.random.fold_in(
        jax.random.PRNGKey(config.fock_noise_seed), cycle)
    key = jax.random.fold_in(key, channel)
    if update is not None:
        key = jax.random.fold_in(key, jnp.asarray(update, dtype=jnp.int32))
    if mol_id is not None:
        key = jax.random.fold_in(key, jnp.asarray(mol_id, dtype=jnp.int32))
    n = config.fock_noise_std * jnp.abs(jax.random.normal(key, shape))
    return n + n.T


def _fock_noise_physical_block(config, cycle, shape, mol_data, *, channel=0,
                               update=None, mol_id=None):
    """``_fock_noise`` on the physical AO block of a padded record.

    The reference protocol perturbs the molecular Fock matrix. Shape padding
    extends that matrix with fictitious orbitals, which ``padding.py``
    keeps decoupled (overlap 1 and core Hamiltonian 1e6 on the diagonal,
    zeros elsewhere). Noise on that block couples it to the physical
    orbitals at ``fock_noise_std`` and scatters its eigenvalues at a
    magnitude where float64 resolves 1.2e-10, so two of them can be
    bitwise equal (``solver.eigh_ignoring_tied_pairs``).

    The draw is the same full-shape draw as ``_fock_noise``, so every entry
    inside the physical block is unchanged and only the entries outside it
    become exactly zero. ``mol_data["n_ao_unpadded"]``, written by the
    padding pass, is the physical AO count; a record without it is not
    padded and gets the draw unchanged.
    """
    noise = _fock_noise(config, cycle, shape, channel=channel, update=update,
                        mol_id=mol_id)
    n_physical = mol_data.get("n_ao_unpadded") if mol_data is not None else None
    if n_physical is None:
        return noise
    inside = jnp.arange(shape[0]) < jnp.asarray(n_physical)
    return jnp.where(inside[:, None] & inside[None, :], noise, 0.0)


def _iterate_scf(config: SolverConfig, body, init_state, forward_only: bool):
    """Drive the per-cycle SCF ``body`` for ``config.max_cycles`` cycles.

    ``forward_only=False`` (TRAINING, default): ``jax.lax.scan`` -- byte-identical
    to before, with optional ``jax.checkpoint`` of the body for a smaller
    reverse-mode tape.

    ``forward_only=True`` (EVAL): a plain Python loop over the SAME ``body``. XLA
    then never fuses the whole per-cycle SCF into one giant module, so the
    multi-minute, RAM-heavy big-basis ``jit__step`` compile -- recompiled for every
    distinct molecule shape -- never happens; each sub-op (``compute_vxc_nn``
    ``@eqx.filter_jit``, the J einsum, ``eigh``, the mixer) compiles small and is
    reused across cycles / same-shape molecules. Numerically identical to the scan
    (same ``body``, same post-convergence ``jnp.where(already, ...)`` freeze, same
    stacked energy trace). Valid ONLY because eval never differentiates -- a Python
    loop under ``jax.grad`` would build exactly the reverse tape being avoided, so
    this path must never be taken in a grad context.
    """
    if forward_only:
        state = init_state
        trace = []
        for _ in range(config.max_cycles):
            state, e_out = body(state, None)
            trace.append(e_out)
        return state, jnp.stack(trace)
    scan_body = jax.checkpoint(body) if config.scf_grad_checkpoint else body
    return jax.lax.scan(scan_body, init_state, None, length=config.max_cycles)


def run_manual_scf(config: SolverConfig, model, mol_data: dict,
                   forward_only: bool = False) -> SCFResult:
    if config.mode == SolverMode.ONESHOT:
        return _oneshot_result(model, mol_data)
    if bool(mol_data.get("is_unrestricted", False)):
        return _run_manual_scf_uks(config, model, mol_data, forward_only=forward_only)
    return _run_manual_scf_rks(config, model, mol_data, forward_only=forward_only)


def _run_manual_scf_rks(config: SolverConfig, model, mol_data: dict,
                        forward_only: bool = False) -> SCFResult:
    from xcquinox.pipeline.descriptors import assemble_descriptor_features
    from xcquinox.pipeline.oneshot import (
        compute_vxc_nn, feature_energy_derivative, feature_response_vxc,
        has_dm_dependent_descriptor)

    policy = config.effective_feature_policy
    mode = config.mode

    D0 = mol_data["dm_seed"]
    h_core = mol_data["h_core"]
    S = mol_data["s_matrix"]
    nocc = mol_data["nocc"]  # int (default) or traced 0-d array (padded)
    ao_grid = mol_data["ao_grid"]
    ao_grid_deriv = mol_data["ao_grid_deriv"]
    grid_weights = mol_data["grid_weights"]
    e_nuc = jnp.asarray(mol_data["e_nuc"])
    J_pinned = mol_data["j_matrix"]
    cusp_cached = mol_data.get("cusp_features")
    atom_context_cached = mol_data.get("atom_context_features")
    s_matrix = mol_data["s_matrix"]

    features_initial = assemble_descriptor_features(model.descriptors, mol_data)

    def _features_and_rho(D):
        if policy == FeaturePolicy.FROZEN:
            return (
                features_initial,
                mol_data["rho_grid"],
                mol_data["sigma_grid"],
                mol_data["nabla_rho_grid"],
            )
        rho_d, nabla_rho_d, sigma_d = _contract_dm_to_grid_with_nabla(
            D, ao_grid_deriv,
        )
        if not model.descriptors:
            # No descriptors to reassemble; reuse the correctly-shaped
            # empty features from the initial precompute.
            return features_initial, rho_d, sigma_d, nabla_rho_d
        feats = _reassemble_features(
            descriptors=model.descriptors,
            dm=D,
            s_matrix=s_matrix,
            cusp_features=cusp_cached,
            atom_context_features=atom_context_cached,
            n_grid=grid_weights.shape[0],
            rung35_proj_ao=mol_data.get("rung35_proj_ao"),
            rung35ms_proj_ao=mol_data.get("rung35ms_proj_ao"),
            # meta-GGA alpha needs the live tau (AO gradients + DM) + rho/sigma;
            # RKS rho_d/sigma_d are the total density, already computed above.
            ao_grad=ao_grid_deriv[1:4],
            rho=rho_d,
            sigma=sigma_d,
            # the Laplacian column needs the AO values and the AO Laplacian
            # table beside them (None without the column)
            ao=ao_grid,
            ao_lapl=mol_data.get("ao_grid_lapl"),
        )
        return feats, rho_d, sigma_d, nabla_rho_d

    # A DM-dependent descriptor makes E_xc depend on the density matrix through
    # a third path (features) that the per-point v_rho / v_sigma JVPs do not
    # carry, so V_xc is not dE_xc/dP without the extra term. FROZEN policy reuses
    # the precompute features, which are constant in D, so the term is zero there
    # by construction and the analytic assembly is already exact.
    _needs_feature_response = (
        policy != FeaturePolicy.FROZEN and has_dm_dependent_descriptor(model)
    )

    def _features_only(D):
        return _features_and_rho(D)[0]

    def _vxc_with_feature_response(D, rho_d, sigma_d, feats, nabla_rho_d):
        vxc = compute_vxc_nn(
            model, rho_d, sigma_d, feats, ao_grid, grid_weights,
            nabla_rho=nabla_rho_d, ao_grad=ao_grid_deriv,
        )
        if not _needs_feature_response:
            return vxc
        dedf = feature_energy_derivative(model, rho_d, sigma_d, feats)
        return vxc + feature_response_vxc(
            dedf, grid_weights, _features_only, D)

    _coulomb = _resolve_coulomb(config, mol_data)

    def _j_for_cycle(D):
        if mode == SolverMode.FIXED_J:
            return J_pinned
        return _coulomb(D)

    features_0, rho_0, sigma_0, _nabla_rho_0 = _features_and_rho(D0)
    J_0 = _j_for_cycle(D0)
    E0 = _compute_total_energy(
        model, D0, rho_0, sigma_0, features_0,
        grid_weights, h_core, J_0, e_nuc,
    )

    mixer = _build_mixer(config)
    criterion = _build_criterion(config)

    noise_update = mol_data.get(FOCK_NOISE_UPDATE_KEY)
    noise_mol_id = mol_data.get(FOCK_NOISE_MOL_ID_KEY)

    init_state = SCFCycleState(
        density_matrix=D0,
        energy=E0,
        mixer_state=mixer.init_state(S.shape[0]),
        converged=jnp.bool_(False),
        cycles_run=jnp.int32(0),
        converged_ever=jnp.bool_(False),
        dm_residual=jnp.zeros((), dtype=jnp.asarray(D0).dtype),
    )

    def body(state, _):
        D_cur = state.density_matrix
        features, rho_cur, sigma_cur, nabla_rho_cur = _features_and_rho(D_cur)
        vxc_nn = _vxc_with_feature_response(
            D_cur, rho_cur, sigma_cur, features, nabla_rho_cur)
        J_cycle = _j_for_cycle(D_cur)
        F = h_core + J_cycle + vxc_nn
        if config.fock_noise_std > 0 and not forward_only:
            # the fictitious orbitals of a padded record take no noise
            F = F + _fock_noise_physical_block(
                config, state.cycles_run, F.shape, mol_data,
                update=noise_update, mol_id=noise_mol_id)
        D_new = _diagonalize_roothaan(F, S, nocc)
        new_mixer_state, D_mixed = mixer.step(state.mixer_state, D_cur, D_new)
        # Compute E_new as a consistent functional of D_mixed: recompute
        # features / rho / sigma from D_mixed, and rebuild J from D_mixed
        # (FIXED_J mode preserves J_pinned via _j_for_cycle).
        features_mix, rho_mix, sigma_mix, _nabla_rho_mix = _features_and_rho(D_mixed)
        J_mix = _j_for_cycle(D_mixed)
        E_new = _compute_total_energy(
            model, D_mixed, rho_mix, sigma_mix, features_mix,
            grid_weights, h_core, J_mix, e_nuc,
        )
        is_conv = criterion.is_converged_from_energies(state.energy, E_new)
        converged, converged_ever = _convergence_flags(
            state.converged_ever, is_conv, config.freeze_on_convergence)
        # The convergence freeze: with freeze_on_convergence the state stops
        # advancing once converged (every campaign through v7); without it every
        # cycle runs, as dpyscf's loop does (see _convergence_flags for the
        # flags each setting reports).
        already = (state.converged_ever if config.freeze_on_convergence
                   else jnp.bool_(False))
        D_out = jnp.where(already, state.density_matrix, D_mixed)
        E_out = jnp.where(already, state.energy, E_new)
        cycles_inc = jnp.where(already, state.cycles_run, state.cycles_run + jnp.int32(1))
        dm_residual = jnp.where(already, state.dm_residual,
                                jnp.max(jnp.abs(D_mixed - D_cur)))
        # Freeze the mixer state once the scan has entered the ``already``
        # branch: otherwise emitting ``new_mixer_state`` would advance
        # ``step_index`` (and any history-tracking fields, e.g. DIIS Fock
        # buffers) on every post-convergence cycle. The leaf-wise ``where``
        # keeps the frozen mixer state pytree-shape-compatible with the new one.
        frozen_mixer_state = jax.tree_util.tree_map(
            lambda old, new: jnp.where(already, old, new),
            state.mixer_state, new_mixer_state,
        )
        next_state = SCFCycleState(
            density_matrix=D_out,
            energy=E_out,
            mixer_state=frozen_mixer_state,
            converged=converged,
            cycles_run=cycles_inc,
            converged_ever=converged_ever,
            dm_residual=dm_residual,
        )
        return next_state, E_out

    final_state, energy_trace = _iterate_scf(config, body, init_state, forward_only)

    if policy == FeaturePolicy.FROZEN:
        features_final = features_initial
    else:
        features_final, _, _, _ = _features_and_rho(final_state.density_matrix)

    return SCFResult(
        density_matrix=final_state.density_matrix,
        total_energy=final_state.energy,
        cycles_run=final_state.cycles_run,
        converged=final_state.converged,
        features_used=features_final,
        energy_trace=energy_trace,
        converged_ever=final_state.converged_ever,
        dm_residual=final_state.dm_residual,
    )


def _run_manual_scf_uks(config: SolverConfig, model, mol_data: dict,
                        forward_only: bool = False) -> SCFResult:
    """UKS SCF: spin-resolved Fock matrices with spin-scaled V_xc^NN.

    Per-cycle:
      1. rho_a/rho_b, nabla_rho_a/nabla_rho_b, sigma_aa/sigma_bb from (D_a, D_b)
      2. three descriptor blocks: the alpha and beta blocks of
         diag(P_sigma, P_sigma) for exchange, the total block for correlation
      3. V_xc^NN_s via the Task 10 spin-scaling relation
         (compute_vxc_nn called with (2 rho_s, 4 sigma_ss, 2 nabla_rho_s))
      4. J_total = J[D_a] + J[D_b] (FULL) or pinned (FIXED_J)
      5. F_s = h_core + J_total + V_xc^NN_s, diag per spin, rebuild D_s (no factor of 2)
      6. Stack (D_a, D_b) and apply the linear mixer elementwise
      7. Energy from D_mixed using ``_compute_total_energy_uks`` (spin-scaled XC)
    """
    from xcquinox.pipeline.descriptors import assemble_descriptor_features
    from xcquinox.pipeline.solver import make_uks_feature_fns
    from xcquinox.pipeline.oneshot import (
        compute_vxc_nn, compute_vc_polarized_per_spin,
        feature_energy_derivative, feature_response_vxc,
        has_dm_dependent_descriptor, uks_zeta)

    policy = config.effective_feature_policy
    mode = config.mode

    D0 = mol_data["dm_seed"]  # (2, nao, nao)
    h_core = mol_data["h_core"]
    S = mol_data["s_matrix"]
    nocc_a = mol_data["nocc_a"]  # int (default) or traced 0-d array (padded)
    nocc_b = mol_data["nocc_b"]
    ao_grid = mol_data["ao_grid"]
    ao_grid_deriv = mol_data["ao_grid_deriv"]
    ao_xyz = ao_grid_deriv[1:4]  # (3, n_grid, n_ao)
    grid_weights = mol_data["grid_weights"]
    e_nuc = jnp.asarray(mol_data["e_nuc"])
    j_pbe = mol_data["j_matrix"]  # UKS: (2, nao, nao)
    J_pinned_total = j_pbe[0] + j_pbe[1]
    cusp_cached = mol_data.get("cusp_features")
    atom_context_cached = mol_data.get("atom_context_features")
    s_matrix = mol_data["s_matrix"]

    features_initial = assemble_descriptor_features(model.descriptors, mol_data)
    if not model.descriptors:
        features_initial_a = features_initial
        features_initial_b = features_initial
    elif policy == FeaturePolicy.FROZEN:
        # Frozen per-channel blocks: the descriptor features of the symmetric
        # doubled densities diag(P_a, P_a) and diag(P_b, P_b) at the precompute
        # density matrix. Freezing one block and reusing it for all three would
        # reinstate the approximation this evaluation removes. Built only under
        # FROZEN: REASSEMBLE never reads them (the live closures below supply
        # every block), so a record without stored per-spin blocks still runs
        # self-consistently.
        features_initial_a = assemble_descriptor_features(
            model.descriptors, mol_data, spin_channel=0)
        features_initial_b = assemble_descriptor_features(
            model.descriptors, mol_data, spin_channel=1)
    else:
        features_initial_a = None
        features_initial_b = None

    # The three live ``P_ab -> block`` maps. ``make_uks_feature_fns`` is the
    # one implementation of the doubled-density convention for a live density
    # matrix; the energy, the potential, and the feature-response term all
    # consume these same closures, so the potential cannot drift from the
    # functional.
    _features_a_of, _features_b_of, _features_tot_of = make_uks_feature_fns(
        descriptors=model.descriptors,
        ao_deriv=ao_grid_deriv,
        s_matrix=s_matrix,
        n_grid=grid_weights.shape[0],
        cusp_features=cusp_cached,
        atom_context_features=atom_context_cached,
        rung35_proj_ao=mol_data.get("rung35_proj_ao"),
        rung35ms_proj_ao=mol_data.get("rung35ms_proj_ao"),
        ao_lapl=mol_data.get("ao_grid_lapl"),
    )

    def _spin_resolved_rho(D_ab):
        D_a = D_ab[0]
        D_b = D_ab[1]
        rho_a = jnp.einsum("ij,gi,gj->g", D_a, ao_grid, ao_grid)
        rho_b = jnp.einsum("ij,gi,gj->g", D_b, ao_grid, ao_grid)
        nabla_rho_a = 2.0 * jnp.einsum("ij,dgi,gj->gd", D_a, ao_xyz, ao_grid)
        nabla_rho_b = 2.0 * jnp.einsum("ij,dgi,gj->gd", D_b, ao_xyz, ao_grid)
        # The gradient invariants are reduced with the kernel's einsum
        # (``_contract_dm_to_grid_with_nabla``), the reduction the live
        # per-channel closures use for the same channel, so ``4 sigma_ss`` here
        # and the ``4 sigma_ss`` inside the channel's feature block are the same
        # array. Under JAX_PLATFORMS=cpu a ``jnp.sum(nabla * nabla, axis=1)``
        # reduction differs from the einsum by 2-3e-16 relative on 13-23% of
        # the grid points (O and Li, def2-svp), which the meta-GGA indicator
        # amplifies to 5e-11 in the resolved region and 5e-10 in the tail.
        sigma_aa = jnp.einsum("gd,gd->g", nabla_rho_a, nabla_rho_a)
        sigma_bb = jnp.einsum("gd,gd->g", nabla_rho_b, nabla_rho_b)
        # total-density gradient for the correlation piece (zeta=0).
        # nabla_rho_tot = nabla_rho_a + nabla_rho_b, sigma_tot = |nabla_rho_tot|^2
        # = sigma_aa + 2 sigma_ab + sigma_bb.
        #
        # The channel invariant above is exact; this total one is NOT bitwise
        # the kernel contraction of P_a + P_b, which is how the TOTAL feature
        # block is built. Floating-point addition is not associative, so the
        # summed form differs from ``_contract_dm_to_grid_with_nabla(D_a +
        # D_b)`` on 68-71% of the grid points of O and Li at 1.4e-15 relative
        # or below, moving the total block's iso-orbital indicator by 8.1e-12
        # (O, resolved region). Closing it costs one more grid contraction per
        # energy evaluation and buys 1e-15, twelve orders below the 1.0 mHa
        # per-atom tolerance of the program; the residual is bounded by
        # test_manual_uks_total_block_ingredients_match_the_kernel_contraction
        # instead.
        nabla_rho_tot = nabla_rho_a + nabla_rho_b
        sigma_tot = jnp.einsum("gd,gd->g", nabla_rho_tot, nabla_rho_tot)
        return (rho_a, rho_b, nabla_rho_a, nabla_rho_b,
                sigma_aa, sigma_bb, nabla_rho_tot, sigma_tot)

    def _features_for(D_ab):
        """The three descriptor blocks for the current DM pair.

        Returns ``(features_a, features_b, features_tot)``. The per-channel
        blocks are the features of the symmetric doubled densities
        diag(P_a, P_a) and diag(P_b, P_b), which is what the spin-scaled
        exchange terms evaluate (Oliver and Perdew, Phys. Rev. A 20, 397
        (1979)); the total block is the physical one the spin-interpolated
        correlation term consumes. Every density-matrix descriptor receives the
        SPIN-RESOLVED 3-D density matrix, so DMStatisticsDescriptor keeps its
        per-spin idempotency-projector branch (Pople-Nesbet 1954: D_sigma S
        D_sigma = D_sigma per spin) rather than the RKS branch, whose
        idempotency_error would be non-zero and physically meaningless.
        FROZEN policy reuses the initial blocks.
        """
        if policy == FeaturePolicy.FROZEN or not model.descriptors:
            return features_initial_a, features_initial_b, features_initial
        return (_features_a_of(D_ab), _features_b_of(D_ab),
                _features_tot_of(D_ab))

    _needs_feature_response = (
        policy != FeaturePolicy.FROZEN and has_dm_dependent_descriptor(model)
    )

    def _feature_response_uks(D_ab, features_a, features_b, features_tot,
                              rho_a, rho_b, sigma_aa, sigma_bb, sigma_tot):
        """Per-spin V_xc contribution from the descriptors' DM dependence.

        Each term of the split UKS energy carries its OWN feature block,

            E_xc = 1/2 sum_g w_g [e_x(2 rho_a, 4 sigma_aa, f_a(P))
                                  + e_x(2 rho_b, 4 sigma_bb, f_b(P))]
                 +     sum_g w_g  e_c(rho_tot, sigma_tot, f_tot(P) [, zeta]),

        and f_a, f_b, f_tot are three DIFFERENT maps of P, so the chain-rule
        term is three contractions rather than one accumulated de/df followed by
        a single contraction. f_sigma is the block of diag(P_sigma, P_sigma) and
        therefore depends on P only through P_sigma, so its contraction lands
        entirely in that spin block; the total block couples both.
        """
        rho_tot = rho_a + rho_b
        # Every descriptor column stays live in every block, including the
        # iso-orbital indicator of a one-electron block. The occupancy-keyed
        # gate that once zeroed that column's response (exact at the fixed
        # point, where the hard clip of the indicator made autodiff return a
        # rounding-selected side, and a real dropped term along the iteration)
        # was retired when the clip became a smooth positive part
        # (metagga.compute_alpha). The response of a
        # one-orbital block annihilates that block's occupied orbital exactly
        # -- the raw indicator is stationary along every rank-preserving
        # rotation -- so the fixed point never depended on it, and it is now a
        # continuous function of the density matrix wherever the density is
        # resolved; its size in the density tail is entry 30.
        v = feature_response_vxc(
            0.5 * feature_energy_derivative(
                model, 2.0 * rho_a, 4.0 * sigma_aa, features_a, part="x"),
            grid_weights, _features_a_of, D_ab)
        v = v + feature_response_vxc(
            0.5 * feature_energy_derivative(
                model, 2.0 * rho_b, 4.0 * sigma_bb, features_b, part="x"),
            grid_weights, _features_b_of, D_ab)
        if model.cnet.use_spin_polarization:
            dedf_c = feature_energy_derivative(
                model, rho_tot, sigma_tot, features_tot, part="c",
                zeta=uks_zeta(rho_a, rho_b))
        else:
            dedf_c = feature_energy_derivative(
                model, rho_tot, sigma_tot, features_tot, part="c")
        return v + feature_response_vxc(dedf_c, grid_weights,
                                        _features_tot_of, D_ab)

    def _vx_nn_spin(features_s, rho_s, sigma_ss, nabla_rho_s):
        """EXCHANGE-only spin-scaled V_x^NN for a single spin channel.

        Functional derivative of 0.5 (E_x[2 rho_a] + E_x[2 rho_b]) w.r.t. the
        spin DM (Oliver & Perdew, Phys. Rev. A 20, 397 (1979)). The shared
        correlation potential vc (computed once on the total density) is
        added separately by the caller.

        ``features_s`` is the channel's own block, the descriptor features of
        diag(P_sigma, P_sigma).
        """
        return compute_vxc_nn(
            model,
            2.0 * rho_s,
            4.0 * sigma_ss,
            features_s,
            ao_grid,
            grid_weights,
            nabla_rho=2.0 * nabla_rho_s,
            ao_grad=ao_grid_deriv,
            part="x",
        )

    def _vc_nn_total(features_tot, rho_tot, sigma_tot, nabla_rho_tot):
        """CORRELATION V_c^NN on the TOTAL density, computed ONCE.

        Correlation does not obey the exchange spin-scaling relation; it is
        evaluated on rho_tot (zeta=0, since the baseline
        ``pw92c_unpolarized_scalar`` is spin-unpolarized, von Barth & Hedin,
        J. Phys. C 5, 1629 (1972); PW92, Phys. Rev. B 45, 13244 (1992)).
        Because delta rho_tot / delta rho_a = delta rho_tot / delta rho_b = 1,
        this SAME matrix enters BOTH spin Fock matrices. This is the
        ``use_spin_polarization=False`` fast path; the zeta-dependent per-spin
        path uses ``compute_vc_polarized_per_spin`` in the SCF body.

        ``features_tot`` is the physical block; correlation never sees the
        per-channel blocks.
        """
        return compute_vxc_nn(
            model,
            rho_tot,
            sigma_tot,
            features_tot,
            ao_grid,
            grid_weights,
            nabla_rho=nabla_rho_tot,
            ao_grad=ao_grid_deriv,
            part="c",
        )

    _coulomb = _resolve_coulomb(config, mol_data)

    def _j_total_for_cycle(D_ab):
        if mode == SolverMode.FIXED_J:
            return J_pinned_total
        return _coulomb(D_ab[0]) + _coulomb(D_ab[1])

    # Initial energy at D0 = D_PBE.
    (rho_a0, rho_b0, nabla_rho_a0, nabla_rho_b0,
     sigma_aa0, sigma_bb0, _nabla_tot0, sigma_tot0) = _spin_resolved_rho(D0)
    features_0_a, features_0_b, features_0_tot = _features_for(D0)
    J_total_0 = _j_total_for_cycle(D0)
    E0 = _compute_total_energy_uks(
        model, D0[0], D0[1], rho_a0, rho_b0, sigma_aa0, sigma_bb0, sigma_tot0,
        features_0_a, features_0_b, features_0_tot,
        grid_weights, h_core, J_total_0, e_nuc,
    )

    mixer = _build_mixer(config)
    criterion = _build_criterion(config)

    noise_update = mol_data.get(FOCK_NOISE_UPDATE_KEY)
    noise_mol_id = mol_data.get(FOCK_NOISE_MOL_ID_KEY)

    init_state = SCFCycleState(
        density_matrix=D0,
        energy=E0,
        mixer_state=mixer.init_state(S.shape[0]),
        converged=jnp.bool_(False),
        cycles_run=jnp.int32(0),
        converged_ever=jnp.bool_(False),
        dm_residual=jnp.zeros((), dtype=jnp.asarray(D0).dtype),
    )

    def body(state, _):
        D_cur = state.density_matrix  # (2, nao, nao)
        (rho_a, rho_b, nabla_rho_a, nabla_rho_b,
         sigma_aa, sigma_bb, nabla_rho_tot, sigma_tot) = _spin_resolved_rho(D_cur)
        features_a, features_b, features_tot = _features_for(D_cur)
        # V_xc^s = vx_s (exchange spin-scaled, at the channel's own block)
        # + correlation (at the total block). A spin-polarization-aware cnet
        # makes correlation PER-SPIN (zeta couples the channels); otherwise vc
        # is shared (the fast path).
        vx_a = _vx_nn_spin(features_a, rho_a, sigma_aa, nabla_rho_a)
        vx_b = _vx_nn_spin(features_b, rho_b, sigma_bb, nabla_rho_b)
        if not hasattr(model.cnet, "use_spin_polarization"):
            raise AttributeError(
                "model.cnet has no `use_spin_polarization` attribute (model "
                "built outside the standard AlecGGA_CNet / create_network_pair "
                "path); refusing to silently fall back to non-polarized "
                "correlation for an open-shell system (matches oneshot.py)."
            )
        if model.cnet.use_spin_polarization:
            vc_a, vc_b = compute_vc_polarized_per_spin(
                model, rho_a, rho_b, sigma_tot, features_tot, ao_grid,
                grid_weights, nabla_rho_tot, ao_grid_deriv,
            )
            vxc_nn_a = vx_a + vc_a
            vxc_nn_b = vx_b + vc_b
        else:
            vc = _vc_nn_total(features_tot, rho_a + rho_b, sigma_tot,
                              nabla_rho_tot)
            vxc_nn_a = vx_a + vc
            vxc_nn_b = vx_b + vc
        if _needs_feature_response:
            v_feat = _feature_response_uks(
                D_cur, features_a, features_b, features_tot,
                rho_a, rho_b, sigma_aa, sigma_bb, sigma_tot)
            vxc_nn_a = vxc_nn_a + v_feat[0]
            vxc_nn_b = vxc_nn_b + v_feat[1]
        j_total = _j_total_for_cycle(D_cur)
        fock_a = h_core + j_total + vxc_nn_a
        fock_b = h_core + j_total + vxc_nn_b
        if config.fock_noise_std > 0 and not forward_only:
            # the fictitious orbitals of a padded record take no noise
            fock_a = fock_a + _fock_noise_physical_block(
                config, state.cycles_run, fock_a.shape, mol_data, channel=0,
                update=noise_update, mol_id=noise_mol_id)
            fock_b = fock_b + _fock_noise_physical_block(
                config, state.cycles_run, fock_b.shape, mol_data, channel=1,
                update=noise_update, mol_id=noise_mol_id)
        dm_new_a = _diagonalize_roothaan_unrestricted(fock_a, S, nocc_a)
        dm_new_b = _diagonalize_roothaan_unrestricted(fock_b, S, nocc_b)
        D_new = jnp.stack([dm_new_a, dm_new_b], axis=0)
        # LinearMixer is elementwise linear; applying it to (2, nao, nao)
        # mixes alpha and beta channels independently with the same alpha.
        new_mixer_state, D_mixed = mixer.step(state.mixer_state, D_cur, D_new)
        # Consistency: recompute energy from D_mixed (same principle as the
        # RKS path, avoids a hybrid D_cur/D_mixed energy).
        (rho_a_m, rho_b_m, _nra_m, _nrb_m,
         sig_aa_m, sig_bb_m, _ntot_m, sig_tot_m) = _spin_resolved_rho(D_mixed)
        features_m_a, features_m_b, features_m_tot = _features_for(D_mixed)
        j_total_m = _j_total_for_cycle(D_mixed)
        E_new = _compute_total_energy_uks(
            model, D_mixed[0], D_mixed[1], rho_a_m, rho_b_m, sig_aa_m, sig_bb_m,
            sig_tot_m, features_m_a, features_m_b, features_m_tot,
            grid_weights, h_core, j_total_m, e_nuc,
        )
        is_conv = criterion.is_converged_from_energies(state.energy, E_new)
        converged, converged_ever = _convergence_flags(
            state.converged_ever, is_conv, config.freeze_on_convergence)
        # The convergence freeze: with freeze_on_convergence the state stops
        # advancing once converged (every campaign through v7); without it every
        # cycle runs, as dpyscf's loop does (see _convergence_flags).
        already = (state.converged_ever if config.freeze_on_convergence
                   else jnp.bool_(False))
        D_out = jnp.where(already, state.density_matrix, D_mixed)
        E_out = jnp.where(already, state.energy, E_new)
        cycles_inc = jnp.where(already, state.cycles_run, state.cycles_run + jnp.int32(1))
        # Both spin channels together: one max over the (2, nao, nao) stack.
        dm_residual = jnp.where(already, state.dm_residual,
                                jnp.max(jnp.abs(D_mixed - D_cur)))
        # Freeze mixer state on ``already`` (see _run_manual_scf_rks for
        # full rationale).
        frozen_mixer_state = jax.tree_util.tree_map(
            lambda old, new: jnp.where(already, old, new),
            state.mixer_state, new_mixer_state,
        )
        next_state = SCFCycleState(
            density_matrix=D_out,
            energy=E_out,
            mixer_state=frozen_mixer_state,
            converged=converged,
            cycles_run=cycles_inc,
            converged_ever=converged_ever,
            dm_residual=dm_residual,
        )
        return next_state, E_out

    final_state, energy_trace = _iterate_scf(config, body, init_state, forward_only)

    # SCFResult.features_used records the PHYSICAL descriptor block; the two
    # per-channel blocks are internal to the exchange spin scaling.
    _features_final_a, _features_final_b, features_final = _features_for(
        final_state.density_matrix)

    return SCFResult(
        density_matrix=final_state.density_matrix,
        total_energy=final_state.energy,
        cycles_run=final_state.cycles_run,
        converged=final_state.converged,
        features_used=features_final,
        energy_trace=energy_trace,
        converged_ever=final_state.converged_ever,
        dm_residual=final_state.dm_residual,
    )
