"""xcquinox.pipeline.solver: SolverConfig, ABCs, and SCF dispatcher.

Implements the SCF solver toggle design:
the SCF-solver and reference-density rename design.

This module intentionally contains no backend SCF logic. Backends are
lazily imported inside `run_scf` so that `import xcquinox.pipeline.solver`
never pulls `pyscfad` for users who only need the manual path.
"""
from enum import Enum


class SolverBackend(str, Enum):
    MANUAL = "manual"
    PYSCFAD = "pyscfad"


class SolverMode(str, Enum):
    ONESHOT = "oneshot"
    FIXED_J = "fixed_j"
    FULL = "full"


class FeaturePolicy(str, Enum):
    FROZEN = "frozen"
    REASSEMBLE = "reassemble"


from dataclasses import dataclass, field


@dataclass(frozen=True)
class SolverConfig:
    """Configuration for SCF solver selection and behavior.

    Frozen + hashable so JAX jit caches work. mixer_kwargs is a
    tuple-of-tuples to stay hashable.
    """
    backend: SolverBackend = SolverBackend.MANUAL
    mode: SolverMode = SolverMode.ONESHOT
    max_cycles: int = 0
    conv_tol: float = 1e-6
    feature_policy: FeaturePolicy | None = None
    mixer_name: str = "linear"
    mixer_kwargs: tuple[tuple[str, float], ...] = (("alpha", 0.5),)
    convergence_name: str = "energy"
    # Density fitting: when True the Coulomb J is built from a precomputed
    # 3-index ``cderi`` (mol_data["cderi"]) instead of the full 4-index ERI,
    # making larger bases memory-feasible. ``auxbasis`` None -> auto-select
    # (df_jk.default_auxbasis from the orbital basis). Default off ->
    # byte-identical full-ERI path.
    density_fit: bool = False
    auxbasis: str | None = None
    # Gradient (activation) checkpointing of the unrolled SCF scan. When True,
    # each scan-cycle body is wrapped in ``jax.checkpoint`` (jax.remat) so the
    # reverse-mode tape stores ~O(sqrt(max_cycles)) cycle activations instead of
    # all of them (~2-3x lower backward-pass peak memory, ~1.5x recompute cost).
    # Default off -> the scan body is the original closure, giving a
    # byte-identical XLA graph and zero behavior change.
    scf_grad_checkpoint: bool = False
    # DFS (Dick & Fernandez-Serra 2021) tail-weighted SCF-energy loss knobs.
    # When True, FULL-mode training together with eval scores a
    # quadratic-weighted window
    # of the LAST ``scf_loss_tail`` SCF-cycle energies (per-step weight
    # (i/(N-1))**scf_loss_weight_power, rising toward convergence) instead of
    # only the final cycle's energy. This makes the loss penalize a
    # non-converging / oscillating SCF tail rather than chasing one arbitrary
    # final-step energy (the root cause of the full_25 collapse). Generalizes
    # DFS's fixed 25-step "last 10" rule to any max_cycles. Default off ->
    # final-cycle-only, byte-identical to the prior behavior.
    scf_loss_use_tail: bool = False
    scf_loss_tail: int = 10
    scf_loss_weight_power: float = 2.0
    # SCF convergence freeze (solver_manual.py): True, the protocol of every
    # campaign through v7, stops the state once the energy
    # step falls under conv_tol; False runs every cycle of max_cycles as
    # dpyscf's loop does, only the converged flag latching (2026-09-08).
    freeze_on_convergence: bool = True
    # Orientation lock (orientation_lock.py): coefficient on a small, fixed,
    # traceless anisotropic-quadrupole bias added to h_core so an orbitally
    # degenerate open-shell radical (OH/NO, X-2-Pi) always relaxes to the SAME
    # representative of its degenerate pi manifold -> its single-determinant
    # density on a fixed grid is reproducible across processes/machines. Applied
    # identically here (the manual/oneshot/pyscfad SCF) and in the CCSD reference
    # generation so ref and functional lock the same component. Default 0.0 ->
    # off -> byte-identical to the pre-lock pipeline.
    orientation_lock_strength: float = 0.0
    # Per-rung SCF seeding: which density matrix seeds D0 of the truncated
    # SCF. "pbe" (default) -> the converged PBE dm from precompute
    # (byte-identical to the pre-seeding protocol); "scan" -> a converged
    # SCAN dm loaded from the seed cache at the run identity (basis, grid,
    # DF, orientation lock); "minao" -> the functional-free superposition
    # guess (cold start; eval diagnostics). The supply layer
    # (data.precompute_fixed_density_data) is the single dispatch point;
    # the solver consumes mol_data["dm_seed"] unconditionally.
    seed_source: str = "pbe"
    # Root directory of the SCAN seed cache (its ``_intermediates/`` holds
    # the per-species npz files written by external_refs.run_scf_with_cache).
    # None -> the XCQUINOX_SEED_CACHE_DIR environment fallback; "scan" with
    # both unset fails loud at supply time.
    seed_cache_dir: str | None = None
    # Fock degeneracy noise (the executed xc-diff protocol, Dick &
    # Fernandez-Serra 2021: |N(0,1)| * 1e-5 added to the assembled effective
    # potential every training SCF cycle, symmetrized). Here: when std > 0,
    # each RKS/UKS scan cycle on the DIFFERENTIABLE path (never the
    # forward_only readout) draws n = std*|N(0,1)| of the Fock's shape from
    # PRNGKey(fock_noise_seed) folded with the cycle counter and adds the
    # symmetrized perturbation n + n.T between Fock assembly and the
    # Roothaan diagonalization -- breaking exact degeneracy ties in the
    # occupied manifold the way the published training did. Default 0.0 ->
    # off -> byte-identical SCF (the deterministic SYM_BREAK_SHIFT stays).
    fock_noise_std: float = 0.0
    fock_noise_seed: int = 0

    def __post_init__(self):
        if self.max_cycles < 0:
            raise ValueError(f"max_cycles must be >= 0, got {self.max_cycles}")
        if self.conv_tol <= 0:
            raise ValueError(f"conv_tol must be > 0, got {self.conv_tol}")
        if self.fock_noise_std < 0:
            raise ValueError(
                f"fock_noise_std must be >= 0, got {self.fock_noise_std}"
            )
        if self.scf_loss_tail < 1:
            raise ValueError(
                f"scf_loss_tail must be >= 1, got {self.scf_loss_tail}"
            )
        if self.scf_loss_weight_power < 0:
            raise ValueError(
                "scf_loss_weight_power must be >= 0, got "
                f"{self.scf_loss_weight_power}"
            )
        if self.orientation_lock_strength < 0:
            raise ValueError(
                "orientation_lock_strength must be >= 0, got "
                f"{self.orientation_lock_strength}"
            )
        if self.seed_source not in ("pbe", "scan", "minao"):
            raise ValueError(
                "seed_source must be one of 'pbe'/'scan'/'minao', got "
                f"{self.seed_source!r}"
            )
        if self.seed_source != "pbe" and self.mode != SolverMode.FULL:
            raise ValueError(
                "a non-pbe seed_source requires mode=FULL: ONESHOT evaluates "
                "at the stored PBE density (the seed would be silently "
                "ignored), and FIXED_J pins the PBE-density Coulomb matrix "
                "against a non-PBE D0 (a mixed-footing Fock). Got "
                f"mode={self.mode} with seed_source={self.seed_source!r}"
            )
        if self.mode == SolverMode.ONESHOT and self.max_cycles != 0:
            raise ValueError(
                f"oneshot mode requires max_cycles=0, got {self.max_cycles}"
            )
        if self.mode != SolverMode.ONESHOT and self.max_cycles == 0:
            raise ValueError(
                f"non-oneshot modes require max_cycles > 0, got 0 with mode={self.mode}"
            )
        # (FULL, FROZEN) is incoherent. FULL mode rebuilds
        # the Fock from D every cycle (J[D] explicit dependence on D), so
        # the descriptor features that condition the NN's V_xc must also
        # be reassembled with the current D, otherwise the NN sees stale
        # features that disagree with the J term, producing a Fock that
        # has no fixed point for the NN's actual functional. Allow only
        # ``feature_policy is None`` (auto-resolve to REASSEMBLE) or an
        # explicit REASSEMBLE.
        if (
            self.mode == SolverMode.FULL
            and self.feature_policy == FeaturePolicy.FROZEN
        ):
            raise ValueError(
                "feature_policy=FROZEN with mode=FULL is incoherent: FULL "
                "rebuilds the Fock per cycle so descriptor features must "
                "also be reassembled (FeaturePolicy.REASSEMBLE). Pass "
                "feature_policy=None for auto-resolution or REASSEMBLE "
                "explicitly."
            )

    @property
    def effective_feature_policy(self) -> FeaturePolicy:
        if self.feature_policy is not None:
            return self.feature_policy
        if self.mode == SolverMode.FIXED_J:
            return FeaturePolicy.FROZEN
        return FeaturePolicy.REASSEMBLE

    def describe(self) -> dict:
        """JSON-serializable form for test_metadata.json logging."""
        return {
            "backend": self.backend.value,
            "mode": self.mode.value,
            "max_cycles": self.max_cycles,
            "conv_tol": self.conv_tol,
            "feature_policy": self.effective_feature_policy.value,
            "mixer_name": self.mixer_name,
            "mixer_kwargs": dict(self.mixer_kwargs),
            "convergence_name": self.convergence_name,
            "density_fit": self.density_fit,
            "auxbasis": self.auxbasis,
            "scf_grad_checkpoint": self.scf_grad_checkpoint,
            "scf_loss_use_tail": self.scf_loss_use_tail,
            "scf_loss_tail": self.scf_loss_tail,
            "scf_loss_weight_power": self.scf_loss_weight_power,
            "freeze_on_convergence": self.freeze_on_convergence,
            "orientation_lock_strength": self.orientation_lock_strength,
            "seed_source": self.seed_source,
            "seed_cache_dir": self.seed_cache_dir,
            "fock_noise_std": self.fock_noise_std,
            "fock_noise_seed": self.fock_noise_seed,
        }


import abc
from typing import NamedTuple
import jax
import jax.numpy as jnp


# Shared numerical-regularization constants used by every SCF backend.
# When duplicated as module-level constants in both ``oneshot.py`` and
# ``solver_manual.py``, a future adjustment in one site silently diverges
# the two paths. Defined once here so all backends import the same value.
#
# DEGENERACY_REG: uniform shift on the overlap matrix before Cholesky
# decomposition (S + ε·I). Conditions S so ``cholesky`` is stable for
# near-singular basis sets.
DEGENERACY_REG = 1e-10

# SYM_BREAK_SHIFT: magnitude of the NON-UNIFORM diagonal perturbation
# added to the transformed Fock matrix before ``jnp.linalg.eigh``.
# Required because eigh's reverse-mode JVP uses 1/(λ_i - λ_j) which
# returns NaN at exact degeneracies (linear-symmetry π MOs, atomic
# p_x/p_y/p_z). Sizing window: the eigenvector backward amplifies
# matrix-level round-off ε by ε/gap², so gap² must exceed machine ε
# (2.2e-16) by a safety margin -- at 1e-8 the ratio is O(1) and the
# padded production graph at 6-311++G(3df,2pd) returned all-leaf NaN
# gradients, while at 1e-6 it is ~2e-4 and the same replay completes
# with the step loss unchanged to seven digits. The upper wall is the
# 3e-5 orientation-lock splitting (the shift must not rival it) and
# the <= 1e-6 Ha Weyl bound on eigenvalue displacement. Enforced by
# tests/test_sym_break_shift.py.
#
# The shift separates the degenerate shells of the physical orbitals, whose
# eigenvalues are of order 1. It does not keep the fictitious orbitals of a
# shape-padded record apart: their Fock diagonal is 1e6, where float64
# resolves 1.2e-10, and the 1e-6 shift leaves bitwise-equal diagonal values
# from a pad size of 167 on. eigh_ignoring_tied_pairs (below) covers that
# case, and the Fock noise of a padded training run is kept off the padded
# block (solver_manual._fock_noise_physical_block).
SYM_BREAK_SHIFT = 1e-6

# Golden-ratio constant used by the symmetry-breaking diagonal.
# Irrational so ``sin(idx · φ)`` produces a
# quasi-random spacing, no two indices give bit-equal values.
_GOLDEN_RATIO = 1.618033988749895


def _sym_break_diag(nao: int, dtype) -> jnp.ndarray:
    """Deterministic non-uniform diagonal that breaks eigh-degeneracy.

    Returns ``SYM_BREAK_SHIFT * sin(idx · φ)`` for ``idx ∈ [0, nao)``.
    Fully deterministic in ``nao`` alone (no PRNG), so forward results
    are reproducible across runs. Defined once here and re-exported by
    ``oneshot`` and ``solver_manual``.
    """
    idx = jnp.arange(nao, dtype=dtype)
    return SYM_BREAK_SHIFT * jnp.sin(idx * _GOLDEN_RATIO)


def _eigh_tied_pairs_fwd(matrix, nocc):
    # The attribute lookup at call time is deliberate: a test counts these
    # calls by patching ``jnp.linalg.eigh``. The primal output is that
    # call's own object, never a rebuilt tuple: inside a ``lax.scan`` the
    # primitive returns an ``EighResult`` container, and the forward pass of
    # a custom_vjp must hand back exactly the structure the decorated
    # function returns.
    out = jnp.linalg.eigh(matrix)
    w, v = out
    return out, (w, v, nocc)


def _eigh_tied_pairs_bwd(residuals, cotangents):
    w, v, nocc = residuals
    gw, gv = cotangents
    M = v.T @ gv
    delta = w[None, :] - w[:, None]
    n = w.shape[0]
    occ = jnp.clip(jnp.asarray(nocc, dtype=w.dtype)
                   - jnp.arange(n, dtype=w.dtype), 0.0, 1.0)
    tied = (delta == 0.0) & (occ[:, None] == occ[None, :])
    F = jnp.where(tied, 0.0, 1.0 / jnp.where(tied, 1.0, delta))
    out = v @ (F * M) @ v.T + (v * gw) @ v.T
    return 0.5 * (out + out.T), None


@jax.custom_vjp
def eigh_ignoring_tied_pairs(matrix, nocc):
    """Eigendecomposition of a real symmetric matrix with tied pairs harmless.

    The forward pass is ``jnp.linalg.eigh(matrix)``. The reverse-mode rule
    of that primitive is nondegenerate perturbation theory: the eigenvector
    derivative carries ``1 / (w_j - w_i)`` for every pair of orbitals, which
    is infinite at a pair of bitwise-equal eigenvalues. There it meets an
    eigenvector cotangent that is exactly zero (an unoccupied orbital) or
    cancels analytically (two orbitals of equal occupation), and IEEE
    arithmetic returns ``0 * inf = NaN`` in every parameter of the model.

    The backward pass is the transpose of that rule with one difference: a
    pair of exactly equal eigenvalues contributes nothing when both orbitals
    carry the same occupation ``clip(nocc - i, 0, 1)``. That is the exact
    derivative, not a repair. The density matrix ``(C * occ) @ C.T`` depends
    on the spectral projectors, whose derivative has no within-subspace
    terms; for equal occupations the within-pair terms cancel in pairs, and
    an unoccupied orbital has no cotangent at all. A tie between orbitals
    of DIFFERENT occupations, fractional ones included, is left as it is:
    the density matrix is not differentiable there and the result stays
    non-finite. Where no exact tie exists the pass agrees with the
    primitive's own rule to round-off.

    ``nocc`` is an ``int`` by default and a traced 0-d array when the
    record is shape-padded. The tie test is exact equality: adjacent
    distinct eigenvalues differ by at least one ulp of their magnitude, so
    ``1 / delta`` overflows only at an exact zero, and a near-tie has a
    finite factor that the rule keeps.

    ``SYM_BREAK_SHIFT`` separates the degenerate shells of a molecule. This
    function is the second guard, for the pairs that shift cannot separate:
    those of the fictitious orbitals of a padded record.
    """
    return jnp.linalg.eigh(matrix)


eigh_ignoring_tied_pairs.defvjp(_eigh_tied_pairs_fwd, _eigh_tied_pairs_bwd)


class MixerState(NamedTuple):
    """Base mixer state. Subclasses may extend via their own NamedTuple."""
    step_index: jnp.ndarray  # int32 scalar


# Mixer subclass registry, keyed by ``registry_name``. Populated via the
# ``register_mixer`` decorator below; ``_build_mixer`` in solver_manual.py
# consults this map instead of hard-coding the 'linear' branch. New mixers
# (e.g. DIIS, Pulay) only need to subclass ``Mixer`` with
# a unique ``registry_name`` and use ``@register_mixer``.
MIXER_REGISTRY: "dict[str, type[Mixer]]" = {}


def register_mixer(cls):
    """Decorator: register a Mixer subclass under its ``registry_name``."""
    name = getattr(cls, "registry_name", "") or ""
    if not name:
        raise ValueError(
            f"{cls.__name__} must set ``registry_name`` to a non-empty string "
            f"to use @register_mixer."
        )
    if name in MIXER_REGISTRY and MIXER_REGISTRY[name] is not cls:
        raise ValueError(
            f"mixer registry collision: {name!r} already maps to "
            f"{MIXER_REGISTRY[name].__name__}"
        )
    MIXER_REGISTRY[name] = cls
    return cls


class Mixer(abc.ABC):
    registry_name: str = ""

    @abc.abstractmethod
    def init_state(self, nao: int) -> MixerState:
        ...

    @abc.abstractmethod
    def step(self, state: MixerState, D_in: jnp.ndarray,
             D_out: jnp.ndarray) -> tuple[MixerState, jnp.ndarray]:
        """Returns (new_state, D_mixed)."""


@register_mixer
class LinearMixer(Mixer):
    registry_name = "linear"

    def __init__(self, alpha: float = 0.5):
        if not (0.0 <= alpha <= 1.0):
            raise ValueError(f"alpha must be in [0, 1], got {alpha}")
        self.alpha = alpha

    def init_state(self, nao: int) -> MixerState:
        return MixerState(step_index=jnp.int32(0))

    def step(self, state, D_in, D_out):
        D_mixed = self.alpha * D_out + (1.0 - self.alpha) * D_in
        new_state = MixerState(step_index=state.step_index + jnp.int32(1))
        return new_state, D_mixed


@register_mixer
class DecayingLinearMixer(Mixer):
    """DFS step-decaying linear mixer: ``alpha = base**step + floor``.

    Dick & Fernandez-Serra 2021 (SI Sec. III A; og_dpyscf
    ``torch_routines.py:174-178``) damps the SCF with a per-step
    ``alpha = (0.3)**step + 0.3``: aggressive early (step 0 -> 1.3, a mild
    over-relaxation), settling toward ``floor`` (0.3) as the iteration
    proceeds. INDEX NOTE: ``step_offset`` selects which reading of the
    schedule is executed. At offset 0 (the default) the SI equation is
    implemented verbatim: the first update mixes at 1.3. The paper's own
    code places the mix at the top of its loop where ``dm == dm_old`` at
    step 0, so THEIR first effective mix uses ``alpha_1 = 0.6``, then 0.39,
    0.327: offset 1 reproduces that executed schedule, ``alpha = base **
    (step + offset) + floor``. At 25 cycles the difference is immaterial; at
    3 cycles it is not, and the production solvers keep offset 0 while the
    dpyscf-parity arm states offset 1 (2026-09-08). This damps the period-2 density oscillations a
    constant linear mixer cannot, which is what lets a forced multi-cycle SCF
    converge for hard species (transition states, radicals). Unlike
    ``LinearMixer`` the alpha is intentionally NOT clamped to ``[0, 1]`` -- the
    step-0 over-relaxation (1.3) is part of the DFS schedule.

    The per-step index comes from ``MixerState.step_index`` (incremented each
    ``step``), which the SCF scan freezes once converged, so a converged tail
    stops advancing alpha along with everything else.
    """
    registry_name = "decaying_linear"

    def __init__(self, base: float = 0.3, floor: float = 0.3,
                 step_offset: float = 0):
        if not (0.0 < base < 1.0):
            raise ValueError(f"base must be in (0, 1), got {base}")
        if not (0.0 <= floor < 1.0):
            raise ValueError(f"floor must be in [0, 1), got {floor}")
        # The YAML parser hands every mixer kwarg over as a float; an
        # integral value is the offset, anything else is refused.
        off = float(step_offset)
        if not (off.is_integer() and off >= 0.0):
            raise ValueError(
                f"step_offset must be a non-negative integer value, got {step_offset!r}")
        self.base = base
        self.floor = floor
        self.step_offset = int(off)

    def init_state(self, nao: int) -> MixerState:
        return MixerState(step_index=jnp.int32(0))

    def step(self, state, D_in, D_out):
        alpha = (
            jnp.power(self.base, (state.step_index
                                  + jnp.int32(self.step_offset)).astype(jnp.float64))
            + self.floor
        )
        D_mixed = alpha * D_out + (1.0 - alpha) * D_in
        new_state = MixerState(step_index=state.step_index + jnp.int32(1))
        return new_state, D_mixed


# Convergence-criterion registry, keyed by ``registry_name``. Mirrors
# the ``MIXER_REGISTRY`` pattern: when ``_build_criterion`` in
# solver_manual.py is hard-coded to the 'energy' branch, any new criterion
# (e.g. density-RMS, Fock-error) would require editing the dispatch as well
# as defining the class.
CRITERION_REGISTRY: "dict[str, type['ConvergenceCriterion']]" = {}


def register_criterion(cls):
    """Decorator: register a ConvergenceCriterion subclass under its
    ``registry_name``."""
    name = getattr(cls, "registry_name", "") or ""
    if not name:
        raise ValueError(
            f"{cls.__name__} must set ``registry_name`` to a non-empty string "
            f"to use @register_criterion."
        )
    if name in CRITERION_REGISTRY and CRITERION_REGISTRY[name] is not cls:
        raise ValueError(
            f"criterion registry collision: {name!r} already maps to "
            f"{CRITERION_REGISTRY[name].__name__}"
        )
    CRITERION_REGISTRY[name] = cls
    return cls


class ConvergenceCriterion(abc.ABC):
    registry_name: str = ""

    @abc.abstractmethod
    def is_converged_from_energies(self, e_prev: jnp.ndarray,
                                   e_curr: jnp.ndarray) -> jnp.ndarray:
        """Return scalar JAX bool. Pure, safe inside jit'd scan body."""


@register_criterion
class EnergyConvergence(ConvergenceCriterion):
    registry_name = "energy"

    def __init__(self, tol: float):
        if tol <= 0:
            raise ValueError(f"tol must be > 0, got {tol}")
        self.tol = tol

    def is_converged_from_energies(self, e_prev, e_curr):
        return jnp.abs(e_curr - e_prev) < self.tol


@dataclass(frozen=True)
class SCFResult:
    """Result bundle returned by all SCF backend implementations."""
    density_matrix: jnp.ndarray     # (nao, nao)
    total_energy: jnp.ndarray       # scalar
    cycles_run: jnp.ndarray         # int32 scalar
    converged: jnp.ndarray          # bool scalar
    features_used: jnp.ndarray      # (n_grid, n_features) final cycle features
    energy_trace: jnp.ndarray | None = None  # (max_cycles,) per-cycle energies
    # ``converged`` reports the criterion of the LAST cycle run. Without the
    # convergence freeze every cycle advances, so an early dip below the
    # tolerance says nothing about the final state; the latched OR over the
    # cycles is kept apart as ``converged_ever`` (equal to ``converged`` under
    # the freeze, where the state stops advancing once the criterion fires).
    # Reported by the manual backend; None from the other backends.
    converged_ever: jnp.ndarray | None = None  # bool scalar
    # max |D_mixed - D_cur| over the AO matrix (spin channels together) of the
    # last cycle: the density change the energy criterion does not see. A
    # reported quantity only, never part of the criterion.
    dm_residual: jnp.ndarray | None = None     # float scalar


def _contract_dm_to_grid(D: jnp.ndarray, ao_deriv: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Return (rho, sigma) on-grid from a restricted-spin DM.

    ao_deriv matches the pyscf `eval_ao(..., deriv=1)` layout:
      shape (4, n_grid, nao): [value, d/dx, d/dy, d/dz]

    This is the layout stashed as mol_data['ao_grid_deriv'] by
    precompute_fixed_density_data.
    """
    rho, _, sigma = _contract_dm_to_grid_with_nabla(D, ao_deriv)
    return rho, sigma


def _contract_dm_to_grid_with_nabla(
    D: jnp.ndarray, ao_deriv: jnp.ndarray
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Return (rho, nabla_rho, sigma) on-grid from a restricted-spin DM.

    Same layout convention as ``_contract_dm_to_grid``; the extra return
    is ``nabla_rho`` with shape ``(n_grid, 3)`` so callers can feed the
    GGA v_sigma term of ``compute_vxc_nn`` without recomputing it.
    """
    ao = ao_deriv[0]
    ao_grad = ao_deriv[1:4]
    rho = jnp.einsum("ij,gi,gj->g", D, ao, ao)
    nabla_rho = 2.0 * jnp.einsum("ij,dgi,gj->gd", D, ao_grad, ao)
    sigma = jnp.einsum("gd,gd->g", nabla_rho, nabla_rho)
    return rho, nabla_rho, sigma


def _reassemble_features(
    descriptors: tuple,
    dm: jnp.ndarray,
    s_matrix: jnp.ndarray,
    cusp_features: jnp.ndarray | None = None,
    atom_context_features: jnp.ndarray | None = None,
    n_grid: int | None = None,
    rung35_proj_ao: jnp.ndarray | None = None,
    rung35ms_proj_ao: jnp.ndarray | None = None,
    ao_grad: jnp.ndarray | None = None,
    rho: jnp.ndarray | None = None,
    sigma: jnp.ndarray | None = None,
    spin_channel: int | None = None,
    ao: jnp.ndarray | None = None,
    ao_lapl: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Recompute descriptor features from the live (dm, S) + cached cusp.

    ``ao`` (the AO values, (n_grid, n_ao)) and ``ao_lapl`` (the AO Laplacian
    table, ``mol_data['ao_grid_lapl']``) are the constant tables the
    Laplacian column (``LaplacianDescriptor``) contracts the live matrix
    with, beside ``ao_grad`` and ``rho``; required when that descriptor is
    present, unused otherwise.

    Used by REASSEMBLE policy. CuspDescriptor features are geometry-only
    (not DM-dependent) so they are passed in as the frozen precompute value.
    DMStatisticsDescriptor features use the live DM via compute_from_dm.
    DMRung35Descriptor features use the live DM contracted with the constant
    projected-AO matrix ``rung35_proj_ao`` (= mol_data['rung35_proj_ao'], which
    the manual backend computes on the precompute grid -- the same grid this
    backend integrates on).

    ``n_grid`` supplies the grid size for DMStatisticsDescriptor when no
    CuspDescriptor (and therefore no cusp_features) is present.

    ``spin_channel`` selects the per-channel block of the symmetric doubled
    density ``diag(P_sigma, P_sigma)`` (Oliver and Perdew, Phys. Rev. A 20, 397
    (1979)) instead of the physical block: the density matrix is doubled here,
    and ``rho`` / ``sigma`` must ALREADY be that system's ``2 rho_sigma`` and
    ``4 sigma_sigma_sigma``. :func:`make_uks_feature_fns` is the one place that
    forms them, so callers should go through it rather than doubling by hand.
    """
    from xcquinox.pipeline.descriptors import (
        AtomContextDescriptor, CuspDescriptor, DMStatisticsDescriptor,
        DMRung35Descriptor, DMRung35MultishellDescriptor, LaplacianDescriptor,
        MetaGGAAlphaDescriptor, doubled_spin_dm)
    if not descriptors:
        _ng = cusp_features.shape[0] if cusp_features is not None else (n_grid or 0)
        return jnp.zeros((_ng, 0))
    if spin_channel is not None:
        dm = doubled_spin_dm(dm, spin_channel)
    cols = []
    n_grid_hint = cusp_features.shape[0] if cusp_features is not None else n_grid
    for d in descriptors:
        if isinstance(d, CuspDescriptor):
            if cusp_features is None:
                raise ValueError(
                    "cusp_features must be provided when descriptors include CuspDescriptor"
                )
            cols.append(cusp_features)
            n_grid_hint = cusp_features.shape[0]
        elif isinstance(d, AtomContextDescriptor):
            if atom_context_features is None:
                raise ValueError(
                    "atom_context_features must be provided when descriptors "
                    "include AtomContextDescriptor"
                )
            cols.append(atom_context_features)
        elif isinstance(d, DMStatisticsDescriptor):
            if n_grid_hint is None:
                raise ValueError(
                    "_reassemble_features needs a grid-size hint; pass "
                    "cusp_features or n_grid"
                )
            cols.append(d.compute_from_dm(dm=dm, s_matrix=s_matrix, n_grid=n_grid_hint))
        elif isinstance(d, DMRung35Descriptor):
            if rung35_proj_ao is None:
                raise ValueError(
                    "rung35_proj_ao (mol_data['rung35_proj_ao']) must be provided "
                    "when descriptors include DMRung35Descriptor"
                )
            cols.append(d.compute_from_dm(proj_ao=rung35_proj_ao, dm=dm))
        elif isinstance(d, DMRung35MultishellDescriptor):
            if rung35ms_proj_ao is None:
                raise ValueError(
                    "rung35ms_proj_ao (mol_data['rung35ms_proj_ao']) must be "
                    "provided when descriptors include "
                    "DMRung35MultishellDescriptor"
                )
            cols.append(d.compute_from_dm(proj_ao_stack=rung35ms_proj_ao, dm=dm))
        elif isinstance(d, MetaGGAAlphaDescriptor):
            if ao_grad is None or rho is None or sigma is None:
                raise ValueError(
                    "ao_grad, rho, and sigma must be provided when descriptors "
                    "include MetaGGAAlphaDescriptor (the live tau contraction)"
                )
            cols.append(d.compute_from_dm(ao_grad=ao_grad, rho=rho, sigma=sigma, dm=dm))
        elif isinstance(d, LaplacianDescriptor):
            if ao is None or ao_grad is None or ao_lapl is None or rho is None:
                raise ValueError(
                    "ao, ao_grad, ao_lapl (mol_data['ao_grid_lapl']) and rho "
                    "must be provided when descriptors include "
                    "LaplacianDescriptor (the live density Laplacian)")
            cols.append(d.compute_from_dm(ao, ao_grad, ao_lapl, rho, dm))
        else:
            raise NotImplementedError(
                f"_reassemble_features does not yet know how to recompute {type(d).__name__}"
            )
    return jnp.concatenate(cols, axis=1)


def make_uks_feature_fns(descriptors: tuple,
                         ao_deriv: jnp.ndarray,
                         s_matrix: jnp.ndarray,
                         n_grid: int,
                         cusp_features: jnp.ndarray | None = None,
                         atom_context_features: jnp.ndarray | None = None,
                         rung35_proj_ao: jnp.ndarray | None = None,
                         rung35ms_proj_ao: jnp.ndarray | None = None,
                         ao_lapl: jnp.ndarray | None = None):
    """Three closures ``P_ab -> (n_grid, n_features)``: alpha block, beta block,
    total block.

    The per-channel closures evaluate every density-matrix descriptor on the
    symmetric doubled density ``diag(P_sigma, P_sigma)``, the spin-unpolarized
    system the exact exchange spin-scaling relation refers to (Oliver and
    Perdew, Phys. Rev. A 20, 397 (1979)): density ``2 rho_sigma``, gradient
    invariant ``4 sigma_sigma_sigma``, kinetic-energy density ``2 tau_sigma``.
    The total closure is the physical block and feeds the correlation term,
    which is spin-interpolated rather than spin-scaled (von Barth and Hedin,
    J. Phys. C 5, 1629 (1972); Perdew and Wang, Phys. Rev. B 45, 13244 (1992))
    and therefore stays on the total density.

    This is the single implementation of the doubled-density convention for a
    live density matrix. The UKS energy, the UKS potential and the
    feature-response term all consume these closures, so the potential cannot
    drift from the functional; the same closures are what
    :func:`oneshot.feature_response_vxc` differentiates, one per channel, since
    ``f_a``, ``f_b`` and ``f_tot`` are three different maps of ``P``.

    ``ao_deriv`` is the ``(4, n_grid, n_ao)`` ``eval_ao(deriv=1)`` tensor.
    At ``rho_a = rho_b`` the three closures return the same array: doubling
    either channel of ``[D/2, D/2]`` reproduces the matrix itself, and
    ``2 rho_a`` / ``4 sigma_aa`` are then ``rho_tot`` / ``sigma_tot``, exact
    binary scalings. That is why the change leaves every closed-shell number
    untouched. Evaluated eagerly the collapse is bit for bit. Under ``jax.jit``
    the three closures are three different programs whose reductions XLA may
    fuse and order differently, and the agreement is then at the rounding
    level and depends on the process configuration (``JAX_PLATFORMS`` set or
    not): measured on H2O and O at def2-svp, the density-matrix-linear columns
    agree to one ulp (5.6e-17 in the off-diagonal norm; bitwise on H2O) and
    the iso-orbital indicator to the ingredient rounding times its
    amplification ``tau/tau_unif`` (bitwise to 6.0e-10 absolute in the density
    tail, 1e-15 relative to that factor), which is the bound the closed-shell
    collapse test asserts.
    """
    if not descriptors:
        empty = jnp.zeros((n_grid, 0))

        def _empty(_P_ab):
            return empty

        return _empty, _empty, _empty

    from xcquinox.pipeline.descriptors import (LaplacianDescriptor,
                                               MetaGGAAlphaDescriptor)
    # rho / sigma are consumed only by the meta-GGA iso-orbital indicator and
    # the Laplacian column; the contraction is skipped for every other
    # architecture, matching the cost of the pre-existing UKS feature assembly.
    needs_rho = any(isinstance(d, (MetaGGAAlphaDescriptor, LaplacianDescriptor))
                    for d in descriptors)
    ao_grad = ao_deriv[1:4]
    # The AO values, the first slice of the derivative table: the Laplacian
    # kernel's third constant beside the gradients and ``ao_lapl``.
    ao_values = ao_deriv[0]

    def _rho_sigma(D):
        # The kernel the manual solvers contract with (the total block of
        # ``_run_manual_scf_uks`` goes through it), so the block built here and
        # the block the solver assembles for the correlation term are the same
        # operations on the same arrays. The reduction matters at the bit
        # level: summing the squared gradient components with ``jnp.sum``
        # instead of the kernel's einsum rounds differently on 16-24% of the
        # grid under ``JAX_PLATFORMS=cpu`` (2.2e-16 to 2.9e-16 relative in
        # sigma; 4.3e-12 in the iso-orbital indicator on O/def2-svp once the
        # ``tau/tau_unif`` amplification is applied).
        rho, _nabla, sigma = _contract_dm_to_grid_with_nabla(D, ao_deriv)
        return rho, sigma

    def _call(dm, rho, sigma, spin_channel):
        return _reassemble_features(
            descriptors=descriptors,
            dm=dm,
            s_matrix=s_matrix,
            cusp_features=cusp_features,
            atom_context_features=atom_context_features,
            n_grid=n_grid,
            rung35_proj_ao=rung35_proj_ao,
            rung35ms_proj_ao=rung35ms_proj_ao,
            ao_grad=ao_grad,
            rho=rho,
            sigma=sigma,
            spin_channel=spin_channel,
            ao=ao_values,
            ao_lapl=ao_lapl,
        )

    def _features_spin(P_ab, spin_channel):
        if needs_rho:
            rho_s, sigma_ss = _rho_sigma(P_ab[spin_channel])
            rho, sigma = 2.0 * rho_s, 4.0 * sigma_ss
        else:
            rho, sigma = None, None
        return _call(P_ab, rho, sigma, spin_channel)

    def features_a_of(P_ab):
        return _features_spin(P_ab, 0)

    def features_b_of(P_ab):
        return _features_spin(P_ab, 1)

    def features_tot_of(P_ab):
        if needs_rho:
            rho, sigma = _rho_sigma(P_ab[0] + P_ab[1])
        else:
            rho, sigma = None, None
        return _call(P_ab, rho, sigma, None)

    return features_a_of, features_b_of, features_tot_of


def _oneshot_result(model, mol_data: dict) -> "SCFResult":
    """Fast path for ONESHOT mode: calls the existing pure one-shot helpers
    and wraps their output in an SCFResult.

    Byte-identical to pre-SCF behavior, regression tests pin this.
    """
    from xcquinox.pipeline.oneshot import (
        oneshot_dm_prediction_fast, fixed_density_total_energy,
    )
    from xcquinox.pipeline.descriptors import assemble_descriptor_features
    D = oneshot_dm_prediction_fast(model, mol_data)
    E = fixed_density_total_energy(model, mol_data)
    features = assemble_descriptor_features(model.descriptors, mol_data)
    return SCFResult(
        density_matrix=D,
        total_energy=E,
        cycles_run=jnp.int32(0),
        converged=jnp.bool_(True),
        features_used=features,
    )


def run_scf(config: SolverConfig, model, mol_data: dict,
            forward_only: bool = False) -> SCFResult:
    """Dispatch to the selected backend. Backends are imported lazily.

    ``forward_only=True`` (EVAL only) drives the MANUAL backend's SCF with a plain
    Python cycle loop instead of ``jax.lax.scan``, so XLA never compiles the whole
    per-cycle SCF as one giant fused module (the multi-minute, RAM-heavy big-basis
    compile that recompiles per molecule shape). Numerically identical to the scan;
    see ``solver_manual._iterate_scf``. No effect on the pyscfad backend. MUST stay
    False in any grad context (training) -- a Python loop under ``jax.grad`` would
    build the reverse tape this avoids.
    """
    if config.backend == SolverBackend.MANUAL:
        from xcquinox.pipeline.solver_manual import run_manual_scf
        return run_manual_scf(config, model, mol_data, forward_only=forward_only)
    if config.backend == SolverBackend.PYSCFAD:
        if getattr(config, "seed_source", "pbe") != "pbe":
            raise NotImplementedError(
                "per-rung seeding is manual-backend only: the pyscfad "
                "backend prunes its internal grid on the seed density "
                "(initialize_grids / kernel(dm0=...)), so a non-pbe seed "
                "would move the grid and break grid-identity guarantees"
            )
        from xcquinox.pipeline.solver_pyscfad import run_pyscfad_scf
        return run_pyscfad_scf(config, model, mol_data)
    raise ValueError(f"unknown solver backend: {config.backend}")
