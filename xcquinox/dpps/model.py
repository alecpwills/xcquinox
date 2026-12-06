"""The DPPS functional: r2SCAN plus a correction linear in its mesh values.

``F_x = F_x^r2SCAN + g_x(s) sum_k theta_x,k phi_k`` and
``F_c = F_c^r2SCAN + h(zeta, alpha) sum_k theta_c,k phi_k`` with ``phi_k`` the
cardinal spline mesh of :mod:`xcquinox.dpps.basis`, on the repository's
conventions (``xcquinox.pipeline.parents``): exchange per spin channel on the
doubled density, ``E_x = (1/2) sum_s E_x[2 rho_s]``; correlation on the total
density with its spin polarization, relative to the PW92 baseline.

- ``g_x(s) = 1 - exp(-a1 / s^(1/2))`` (SCAN's ``a1``) carries the exchange
  correction into r2SCAN's large-gradient decay.
- ``h = 1 - zeta^12 f_c(alpha_bar_c)``, with ``f_c`` r2SCAN's correlation
  switch (1 at ``alpha = 0``), removes the correlation correction from a fully
  polarized one-orbital density, where the exact correlation energy is zero.
- The exchange mesh is the paper's wavevector mesh
  ``(k_F, k_G, x3)`` (``x_mesh="wavevector"``, the default; Fritz,
  Fernandez-Serra, and Soler, J. Chem. Phys. 144, 224101 (2016)) or
  ``(s, x3)`` (``x_mesh="s_alpha"``), under which the correction keeps the
  uniform-scaling form ``eps_x^LDA(k_F) F_x(s, alpha)`` of exact exchange; the
  correlation mesh is ``(k_F, k_G, x3, zeta^2)``. ``x3 = (1 - alpha) / (1 + alpha)``,
  from the channel's own indicator for exchange and from r2SCAN's spin-scaled
  ``alpha / d_s(zeta)`` for correlation, so that ``x3 = 0`` at the uniform gas
  of every spin polarization. The ``x3`` axes continue linearly beyond their
  knots (the natural spline's own continuation): ``alpha = 0`` is the edge, and
  rounding puts one-orbital points on either side of it.
  The spin axis takes ``zeta^2``, so the correlation correction is even in
  ``zeta`` for every set of mesh values, as exact correlation is under the
  exchange of the two spins; signed ``zeta`` would give a closed shell unequal
  up and down potentials.
- ``k_G = sqrt(sigma) / rho`` (and ``s``) is not differentiable in ``sigma``
  at ``sigma = 0``: the potential term ``v_sigma grad rho`` stays bounded but
  changes direction there. The derivative is taken as zero at ``sigma = 0``
  exactly.
- Points below r2SCAN's density thresholds (libxc 7.0.0: 1e-11 on each spin
  channel's density for exchange, 1e-15 on the total for correlation; a density
  equal to the threshold is kept) contribute nothing, as in libxc.

One set of per-point expressions serves the energy, the potentials of the
self-consistent field (by automatic differentiation, :func:`make_eval_xc`),
and the design rows of the fit (:func:`correction_rows`), so that
``E_xc(theta) - E_xc(0) = row_x . theta_x + row_c . theta_c`` holds exactly.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from xcquinox.dpps import basis as _basis
from xcquinox.dpps.design import design_row
from xcquinox.pipeline import parents
from xcquinox.pipeline.metagga import R2SCAN_ETA
from xcquinox.utils import lda_x, pw92c_polarized_scalar

_X_MESHES = ("wavevector", "s_alpha")
#: Grid points per block when the design rows are formed, so the basis array of
#: a block (block x mesh size) is formed and discarded in turn.
_ROW_CHUNK = 8192
_TAU_UNIF_COEF = 0.3 * (3.0 * np.pi ** 2) ** (2.0 / 3.0)
#: libxc 7.0.0's density thresholds of MGGA_X_R2SCAN and MGGA_C_R2SCAN.
_X_THRESHOLD = parents.LIBXC_R2SCAN_X_DENS_THRESHOLD
_C_THRESHOLD = parents.LIBXC_SCAN_DENS_THRESHOLD


class DPPSFunctional:
    """The mesh bases and values of the exchange and correlation corrections."""

    def __init__(self, x_basis, theta_x, c_basis, theta_c, x_mesh: str = "wavevector"):
        if x_mesh not in _X_MESHES:
            raise ValueError(f"x_mesh must be one of {_X_MESHES}, got {x_mesh!r}")
        want = 3 if x_mesh == "wavevector" else 2
        if len(x_basis.axes) != want:
            raise ValueError(f"x_mesh={x_mesh!r} takes a {want}-axis exchange basis")
        if len(c_basis.axes) != 4:
            raise ValueError("the correlation basis has four axes (k_F, k_G, x3, zeta^2)")
        for name, b in (("exchange", x_basis), ("correlation", c_basis)):
            ax = b.axes[want - 1] if b is x_basis else b.axes[2]
            if getattr(ax, "extrapolate", "constant") != "linear":
                raise ValueError(f"the {name} x3 axis must continue linearly beyond its "
                                 "knots (SplineAxis(..., extrapolate=\"linear\")): alpha = 0 "
                                 "is its edge, and a held edge makes the potential jump there")
        self.x_basis, self.c_basis, self.x_mesh = x_basis, c_basis, x_mesh
        self.theta_x = jnp.asarray(theta_x, dtype=jnp.float64).reshape(-1)
        self.theta_c = jnp.asarray(theta_c, dtype=jnp.float64).reshape(-1)
        if self.theta_x.shape[0] != x_basis.n_params or self.theta_c.shape[0] != c_basis.n_params:
            raise ValueError("theta sizes must match the bases")

    def energy_density(self, rho_a, rho_b, sigma_aa, sigma_ab, sigma_bb, tau_a, tau_b):
        """E_xc per unit volume at one point (scalars)."""
        return _energy_density(self, rho_a, rho_b, sigma_aa, sigma_ab, sigma_bb, tau_a, tau_b)


def _safe(mask, value, fill):
    return jnp.where(mask, value, fill)


def _kg(rho, sigma):
    """k_G with a zero derivative at sigma = 0 (the double where)."""
    pos = sigma > 0.0
    root = jnp.sqrt(jnp.where(pos, sigma, 1.0))
    return jnp.where(pos, root, 0.0) / rho


def _alpha(rho, sigma, tau):
    return (tau - sigma / (8.0 * rho)) / (_TAU_UNIF_COEF * rho ** (5.0 / 3.0))


#: Floor of the indicator before x3 = (1 - alpha) / (1 + alpha), which is singular
#: at alpha = -1. alpha >= 0 holds exactly for a positive semi-definite density
#: matrix (tau >= tau_W), and rounding takes it below 0 only by about 1e-6
#: (measured), so no reachable value is changed.
_ALPHA_FLOOR = -0.5


def _x3(alpha):
    a = jnp.where(alpha > _ALPHA_FLOOR, alpha, _ALPHA_FLOOR)
    return _basis.alpha_coordinate(a)


def _x_terms(f, n, sigma, tau):
    """``(mask, F_x^r2SCAN, prefactor, basis values, n eps_x^LDA(n))`` of one
    doubled channel, the prefactor being ``n eps_x^LDA(n) g_x(s)`` (the energy
    per unit correction); with ``f = None`` the basis values are None (the
    r2SCAN part alone)."""
    # libxc's threshold is on the spin channel's own density, n / 2, and a
    # density equal to it is kept
    mask = 0.5 * n >= _X_THRESHOLD
    n_ = _safe(mask, n, 1.0)
    s_ = _safe(mask, sigma, 0.0)
    t_ = _safe(mask, tau, _TAU_UNIF_COEF)
    alpha = _alpha(n_, s_, t_)
    f0 = parents.r2scan_fx(n_, s_, alpha)
    k_f = _basis.fermi_wavevector(n_)
    k_g = _kg(n_, s_)
    s = k_g / (2.0 * k_f)
    pos = s > 0.0
    g_x = jnp.where(pos, 1.0 - jnp.exp(-parents.SCAN_A1 / jnp.sqrt(jnp.where(pos, s, 1.0))), 1.0)
    x3 = _x3(alpha)
    if f is None:
        phi = None
    else:
        phi = (f.x_basis.values(k_f, k_g, x3) if f.x_mesh == "wavevector"
               else f.x_basis.values(s, x3))
    return mask, f0, n_ * lda_x(n_) * g_x, phi, n_ * lda_x(n_)


def _c_terms(f, rho_a, rho_b, sigma, tau):
    """``(mask, F_c^r2SCAN, prefactor, basis values, baseline energy)``, the
    prefactor being ``rho eps_c^PW92 h(zeta, alpha)``; with ``f = None`` the
    basis values are None (the r2SCAN part alone)."""
    rho = rho_a + rho_b
    mask = rho >= _C_THRESHOLD
    ra = _safe(mask, rho_a, 0.5)
    rb = _safe(mask, rho_b, 0.5)
    r_ = ra + rb
    s_ = _safe(mask, sigma, 0.0)
    t_ = _safe(mask, tau, _TAU_UNIF_COEF)
    zeta = parents._clip_zeta((ra - rb) / r_)
    alpha = _alpha(r_, s_, t_)
    f0 = parents.r2scan_fc(r_, s_, zeta, alpha)
    k_f = _basis.fermi_wavevector(r_)
    k_g = _kg(r_, s_)
    p = (k_g / (2.0 * k_f)) ** 2
    d_s = 0.5 * ((1.0 + zeta) ** (5.0 / 3.0) + (1.0 - zeta) ** (5.0 / 3.0))
    alpha_bar = alpha / (d_s + (5.0 / 3.0) * R2SCAN_ETA * p)
    h = 1.0 - zeta ** 12 * parents._r2scan_switch(alpha_bar, parents.R2SCAN_CC,
                                                 parents.R2SCAN_C1C, parents.R2SCAN_C2C,
                                                 parents.R2SCAN_DC)
    # x3 from the spin-scaled indicator alpha / d_s (r2SCAN's, at s = 0): 1 at the
    # uniform gas of every polarization, so the uniform-gas rows hold there too.
    phi = None if f is None else f.c_basis.values(k_f, k_g, _x3(alpha / d_s), zeta * zeta)
    base = r_ * pw92c_polarized_scalar(ra, rb)
    return mask, f0, base * h, phi, base


def r2scan_energy_density(rho_a, rho_b, sigma_aa, sigma_ab, sigma_bb, tau_a, tau_b):
    """r2SCAN's E_xc per unit volume at one point (scalars), from the
    expressions and thresholds the DPPS functional's r2SCAN part uses; the
    parent of the MLXC functionals (:mod:`xcquinox.dpps.mlxc`)."""
    e = 0.0
    for rho_s, sig_ss, tau_s in ((rho_a, sigma_aa, tau_a), (rho_b, sigma_bb, tau_b)):
        mask, f0, _, _, e_lda = _x_terms(None, 2.0 * rho_s, 4.0 * sig_ss, 2.0 * tau_s)
        e = e + 0.5 * jnp.where(mask, e_lda * f0, 0.0)
    mask, f0, _, _, base = _c_terms(None, rho_a, rho_b, sigma_aa + 2.0 * sigma_ab + sigma_bb,
                                    tau_a + tau_b)
    return e + jnp.where(mask, base * f0, 0.0)


def _energy_density(f, rho_a, rho_b, sigma_aa, sigma_ab, sigma_bb, tau_a, tau_b):
    """E_xc per unit volume at one point (scalars)."""
    e = 0.0
    for rho_s, sig_ss, tau_s in ((rho_a, sigma_aa, tau_a), (rho_b, sigma_bb, tau_b)):
        mask, f0, pref, phi, e_lda = _x_terms(f, 2.0 * rho_s, 4.0 * sig_ss, 2.0 * tau_s)
        e = e + 0.5 * jnp.where(mask, e_lda * f0 + pref * (phi @ f.theta_x), 0.0)
    mask, f0, pref, phi, base = _c_terms(f, rho_a, rho_b, sigma_aa + 2.0 * sigma_ab + sigma_bb,
                                         tau_a + tau_b)
    return e + jnp.where(mask, base * f0 + pref * (phi @ f.theta_c), 0.0)


def correction_rows(f, weights, rho_a, rho_b, sigma_aa, sigma_ab, sigma_bb, tau_a, tau_b):
    """``(row_x, row_c)``: ``E_xc(theta) - E_xc(0)`` is ``row_x . theta_x +
    row_c . theta_c`` for the density given on the grid (the design rows of
    the fit, from the expressions the energy uses)."""
    args = [jnp.asarray(a, dtype=jnp.float64) for a in
            (rho_a, rho_b, sigma_aa, sigma_ab, sigma_bb, tau_a, tau_b)]
    w = np.asarray(weights, dtype=np.float64)
    x_terms = jax.jit(jax.vmap(lambda n, s, t: _x_terms(f, n, s, t)))
    c_terms = jax.jit(jax.vmap(lambda a, b, s, t: _c_terms(f, a, b, s, t)))
    sigma = args[2] + 2.0 * args[3] + args[4]
    row_x = np.zeros(f.x_basis.n_params)
    for rho_s, sig_ss, tau_s in ((args[0], args[2], args[5]), (args[1], args[4], args[6])):
        mask, _, pref, _, _ = x_terms(2.0 * rho_s, 4.0 * sig_ss, 2.0 * tau_s)
        row_x += design_row(
            w, np.asarray(0.5 * jnp.where(mask, pref, 0.0)),
            lambda a, b, r=rho_s, s=sig_ss, t=tau_s: np.asarray(
                x_terms(2.0 * r[a:b], 4.0 * s[a:b], 2.0 * t[a:b])[3]),
            chunk=_ROW_CHUNK)
    mask, _, pref, _, _ = c_terms(args[0], args[1], sigma, args[5] + args[6])
    row_c = design_row(
        w, np.asarray(jnp.where(mask, pref, 0.0)),
        lambda a, b: np.asarray(c_terms(args[0][a:b], args[1][a:b], sigma[a:b],
                                        args[5][a:b] + args[6][a:b])[3]),
        chunk=_ROW_CHUNK)
    return row_x, row_c


def make_eval_xc(f):
    """The libxc-layout MGGA callback of a functional with an
    ``energy_density(rho_a, rho_b, sigma_aa, sigma_ab, sigma_bb, tau_a, tau_b)``
    method (:class:`DPPSFunctional`, :class:`xcquinox.dpps.mlxc.MLXCFunctional`),
    for ``solver_pyscfad.install_functional(mf, callback, "MGGA")``: restricted
    rows ``(rho, grad, lapl, tau)``, unrestricted ``(2, 5, N)`` pairs
    ``(rho, grad, tau)``; returns ``exc`` (energy per particle) and
    ``(vrho, vsigma, None, vtau)`` with libxc's shapes."""
    point = f.energy_density
    uks = jax.jit(jax.vmap(jax.value_and_grad(point, argnums=tuple(range(7)))))

    def rks_point(rho, sigma, tau):
        return point(0.5 * rho, 0.5 * rho, 0.25 * sigma, 0.25 * sigma, 0.25 * sigma,
                     0.5 * tau, 0.5 * tau)
    rks = jax.jit(jax.vmap(jax.value_and_grad(rks_point, argnums=(0, 1, 2))))

    def eval_xc(xc_code, rho, spin=0, relativity=0, deriv=1, omega=None, verbose=None):
        if deriv > 1:
            raise NotImplementedError("the DPPS functional provides first derivatives only")
        rows = np.asarray(rho, dtype=np.float64)
        if spin == 0:
            r, grad, tau = rows[0], rows[1:4], rows[-1]
            sigma = np.einsum("xg,xg->g", grad, grad)
            e, (vr, vs, vt) = rks(jnp.asarray(r), jnp.asarray(sigma), jnp.asarray(tau))
            total = r
            vxc = (np.asarray(vr), np.asarray(vs), None, np.asarray(vt))
        else:
            a, b = rows[0], rows[1]
            comps = (a[0], b[0], np.einsum("xg,xg->g", a[1:4], a[1:4]),
                     np.einsum("xg,xg->g", a[1:4], b[1:4]),
                     np.einsum("xg,xg->g", b[1:4], b[1:4]), a[-1], b[-1])
            e, g = uks(*(jnp.asarray(c) for c in comps))
            g = [np.asarray(x) for x in g]
            total = a[0] + b[0]
            vxc = (np.stack([g[0], g[1]], axis=1), np.stack([g[2], g[3], g[4]], axis=1), None,
                   np.stack([g[5], g[6]], axis=1))
        e = np.asarray(e)
        exc = np.where(total > 0.0, e / np.where(total > 0.0, total, 1.0), 0.0)
        return exc, vxc, None, None

    return eval_xc


def ueg_constraint_rows(tensor_basis, kg_axis: int, x3_axis: int) -> np.ndarray:
    """Rows ``G`` with ``G theta = 0`` holding the mesh values at the uniform
    gas (the knot at 0 of the gradient axis, ``k_G`` or ``s``, and the knot at
    0 of the ``x3`` axis) to zero for every value of the other axes; with
    cardinal interpolation the correction then vanishes at ``s = 0``,
    ``alpha = 1`` everywhere. Both axes must have a knot at 0."""
    mesh = tensor_basis.mesh()
    for ax in (kg_axis, x3_axis):
        if not np.any(tensor_basis.axes[ax].knots == 0.0):
            raise ValueError(f"axis {ax} has no knot at 0")
    hit = np.where((mesh[:, kg_axis] == 0.0) & (mesh[:, x3_axis] == 0.0))[0]
    rows = np.zeros((hit.size, tensor_basis.n_params))
    rows[np.arange(hit.size), hit] = 1.0
    return rows


def run_scf(atom, basis_name, charge, spin, f, *, grid_level=3,
            orientation_lock_strength=0.0, conv_tol=1e-9, max_cycle=50, escalate=True):
    """A pyscfad RKS (``spin = 0``) or UKS run with the functional ``f`` (any
    object :func:`make_eval_xc` takes) installed; the orientation lock (for a
    degenerate open-shell atom) biases the core Hamiltonian as
    ``external_refs`` does, and its first-order energy ``tr(dm bias)`` is
    removed from the returned energy. A run that does not converge is
    escalated through ``external_refs._converge_scf_tiered`` unless
    ``escalate`` is False, in which case the plain SCF's outcome is returned.
    Returns ``(e_tot, converged, mean_field)``; ``converged`` is False when no
    tier converged."""
    from pyscfad import dft, gto

    from xcquinox.pipeline.config import mole_ecp
    from xcquinox.pipeline.external_refs import _converge_scf_tiered
    from xcquinox.pipeline.orientation_lock import orientation_lock_bias
    from xcquinox.pipeline.solver_pyscfad import install_functional

    mol = gto.Mole(atom=atom, basis=basis_name, charge=charge, spin=spin, verbose=0,
                   ecp=mole_ecp(basis_name, atom))
    mol.build()
    callback = make_eval_xc(f)

    def build():
        m = dft.UKS(mol) if spin else dft.RKS(mol)
        m.grids.level = grid_level
        m.conv_tol = conv_tol
        # the loop's own last cycle is returned, not the plain cycle that
        # pyscfad's kernel runs after convergence (the pyscfad backend)
        m.conv_check = False
        install_functional(m, callback, "MGGA")
        return m

    mf = build()
    mf.max_cycle = max_cycle
    bias = hcore = None
    if orientation_lock_strength:
        bias = np.asarray(orientation_lock_bias(mol, orientation_lock_strength))
        hcore = np.asarray(mf.get_hcore()) + bias
        mf.get_hcore = lambda *a, **k: hcore
    mf.kernel()
    if escalate and not mf.converged:
        # the escalation external_refs uses for its reference SCFs (newton,
        # a fresh guess, level shift with damping, canonical orthogonalization),
        # from the plain run's density; a tier the mean field cannot take is skipped
        tiered = _converge_scf_tiered(build, dm0=np.asarray(mf.make_rdm1()), is_uks=bool(spin),
                                      locked_hcore=hcore)
        if tiered is not None:
            mf = tiered
    e = float(mf.e_tot)
    if bias is not None:
        dm = np.asarray(mf.make_rdm1())
        e -= float(np.einsum("ij,ji->", dm if dm.ndim == 2 else dm[0] + dm[1], bias))
    return e, bool(mf.converged), mf
