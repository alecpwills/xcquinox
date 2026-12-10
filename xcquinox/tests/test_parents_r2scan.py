"""The r2SCAN parent (``parents.r2scan_fx``, ``parents.r2scan_fc``) and the
regularized indicator (``metagga.compute_alpha_bar``) against libxc's
MGGA_X_R2SCAN and MGGA_C_R2SCAN.

Conventions are ``test_parents``'s: exchange on the doubled spin channel with
the raw indicator of that channel, correlation on the total density with the
raw total-density indicator (no spin factor) relative to the model's polarized
PW92 baseline. The libxc row is built from ``tau = alpha tau_unif + tau_W``.

The mesh keeps off ``alpha_bar = 2.5`` exactly: the polynomial and exponential
branches of the switching function do not join there to better than 5.9e-11,
and libxc's indicator, recomputed from ``tau``, rounds to either side.
"""
import numpy as np

import jax
import jax.numpy as jnp

from pyscf import dft

from xcquinox.pipeline import metagga, parents
from xcquinox.pipeline.tests.test_parents import (_RS_GRID, _libxc_fc, _libxc_fx,
                                              _mgga_row, _rel, _rho_of_rs,
                                              _scan_tau, _sigma_of_s,
                                              _spin_split)
from xcquinox.utils import lda_x, pw92c_polarized_scalar

jax.config.update("jax_enable_x64", True)

#: The one-orbital limit, the uniform gas, both sides of the branch point at
#: 2.5 and the large-alpha tail.
_ALPHA = (0.0, 0.3, 1.0, 2.0, 2.49, 2.51, 2.6, 10.0, 100.0)
_ZETA = (0.0, 0.5, -0.5, 0.9, -0.9)
_TAU_UNIF = 0.3 * (3.0 * np.pi ** 2) ** (2.0 / 3.0)


def _mesh(s_grid, zetas=(0.0,)):
    grid = np.meshgrid(_RS_GRID, s_grid, np.asarray(_ALPHA), np.asarray(zetas),
                       indexing="ij")
    rho = _rho_of_rs(grid[0].ravel())
    sigma = _sigma_of_s(rho, grid[1].ravel())
    alpha = grid[2].ravel()
    return rho, sigma, alpha, grid[3].ravel(), _scan_tau(rho, sigma, alpha)


def test_r2scan_values_match_libxc():
    rho, sigma, alpha, _, tau = _mesh(np.linspace(0.0, 6.0, 13))
    got = np.asarray(jax.vmap(parents.r2scan_fx)(jnp.asarray(rho), jnp.asarray(sigma),
                                                 jnp.asarray(alpha)))
    want = np.asarray(_libxc_fx("MGGA_X_R2SCAN,", rho, sigma, tau))
    assert float(_rel(got, want).max()) <= 1e-12

    rho, sigma, alpha, zeta, tau = _mesh(np.linspace(0.0, 6.0, 13), _ZETA)
    want = np.asarray(_libxc_fc(",MGGA_C_R2SCAN", rho, sigma, zeta, tau))
    got = np.asarray(jax.vmap(parents.r2scan_fc)(jnp.asarray(rho), jnp.asarray(sigma),
                                                 jnp.asarray(zeta), jnp.asarray(alpha)))
    keep = np.abs(want) > 1e-5
    assert float(_rel(got[keep], want[keep]).max()) <= 1e-12

    # Exchange at libxc's own sanitation, MGGA_X_R2SCAN's 1e-11 density
    # threshold and its sigma floor (1e-11)^(8/3), at doubled densities the
    # model still evaluates: SCAN's threshold (1e-15) or a 1e-40 floor moves
    # F_x by 1.8e-5 at 1e-10.
    grid = np.meshgrid([2.5e-11, 1e-10, 1e-9], [0.0, 1e-35, 1e-30, 1e-28],
                       [0.0, 0.5, 2.0], indexing="ij")
    rho, sigma, alpha = (g.ravel() for g in grid)
    tau = _scan_tau(rho, sigma, alpha)
    got = np.asarray(jax.vmap(parents.r2scan_fx)(jnp.asarray(rho), jnp.asarray(sigma),
                                                 jnp.asarray(alpha)))
    want = np.asarray(_libxc_fx("MGGA_X_R2SCAN,", rho, sigma, tau))
    assert float(_rel(got, want).max()) <= 1e-12


def _ex_density(rho, sigma, alpha):
    return rho * lda_x(rho) * parents.r2scan_fx(rho, sigma, alpha)


def _ec_density(rho, sigma, zeta, alpha):
    return (rho * pw92c_polarized_scalar(rho * 0.5 * (1.0 + zeta),
                                         rho * 0.5 * (1.0 - zeta))
            * parents.r2scan_fc(rho, sigma, zeta, alpha))


def test_r2scan_potentials_match_libxc_deriv_one():
    """Autodiff through (rho, sigma, alpha), carried to libxc's (rho, sigma,
    tau) by d alpha / d rho = -(5/3) alpha / rho + (sigma / 8 rho^2) / tau_unif,
    d alpha / d sigma = -1 / (8 rho tau_unif) and d alpha / d tau = 1 / tau_unif.
    The rows at alpha = 0 exercise the branch selection at alpha_bar = 0, where
    a min/max would return JAX's balanced derivative 1/2."""
    rho, sigma, alpha, _, tau = _mesh(np.linspace(0.05, 6.0, 12))
    tau_unif = _TAU_UNIF * rho ** (5.0 / 3.0)
    drift = (5.0 / 3.0) * alpha * tau_unif / rho - sigma / (8.0 * rho ** 2)
    out = dft.libxc.eval_xc("MGGA_X_R2SCAN,", _mgga_row(rho, sigma, tau), spin=0,
                            deriv=1)
    vrho, vsigma, vtau = (np.asarray(out[1][k]) for k in (0, 1, 3))
    args = (jnp.asarray(rho), jnp.asarray(sigma), jnp.asarray(alpha))
    d = [np.asarray(jax.vmap(jax.grad(_ex_density, argnums=i))(*args)) for i in range(3)]
    for got, want in ((d[0] - vtau * drift, vrho),
                      (d[1] - vtau / (8.0 * rho), vsigma),
                      (d[2] / tau_unif, vtau)):
        keep = np.abs(want) > 1e-10
        assert float(_rel(got[keep], want[keep]).max()) <= 1e-9

    rho, sigma, alpha, zeta, tau = _mesh(np.linspace(0.05, 6.0, 12), _ZETA)
    tau_unif = _TAU_UNIF * rho ** (5.0 / 3.0)
    share_a, share_b = 0.5 * (1.0 + zeta), 0.5 * (1.0 - zeta)
    out = dft.libxc.eval_xc(",MGGA_C_R2SCAN", _spin_split(rho, sigma, zeta, tau),
                            spin=1, deriv=1)
    vrho, vsigma, vtau = (np.asarray(out[1][k]) for k in (0, 1, 3))
    v_tau = vtau[:, 0] * share_a + vtau[:, 1] * share_b
    want = {
        0: (vrho[:, 0] * share_a + vrho[:, 1] * share_b
            + v_tau * ((5.0 / 3.0) * alpha * tau_unif / rho - sigma / (8.0 * rho ** 2))),
        1: (vsigma[:, 0] * share_a ** 2 + vsigma[:, 1] * share_a * share_b
            + vsigma[:, 2] * share_b ** 2 + v_tau / (8.0 * rho)),
        3: v_tau * tau_unif,
    }
    f_c = np.asarray(_libxc_fc(",MGGA_C_R2SCAN", rho, sigma, zeta, tau))
    args = (jnp.asarray(rho), jnp.asarray(sigma), jnp.asarray(zeta), jnp.asarray(alpha))
    e_c = np.asarray(jax.vmap(_ec_density)(*args))
    # The alpha derivative carries f_c'(alpha_bar), which has zeros at 1.6432 and
    # 1.7559; next to them it is a cancellation, stated in absolute terms.
    p = np.asarray(sigma / (4.0 * (3.0 * np.pi ** 2) ** (2.0 / 3.0) * rho ** (8.0 / 3.0)))
    d_s = 0.5 * ((1.0 + zeta) ** (5.0 / 3.0) + (1.0 - zeta) ** (5.0 / 3.0))
    alpha_bar = alpha / (d_s + (5.0 / 3.0) * metagga.R2SCAN_ETA * p)
    slope = np.polynomial.polynomial.polyval(
        alpha_bar, np.polynomial.polynomial.polyder(np.asarray(parents.R2SCAN_CC)))
    steep = (alpha_bar > 2.5) | (np.abs(slope) > 1e-3)
    for index, reference in want.items():
        got = np.asarray(jax.vmap(jax.grad(_ec_density, argnums=index))(*args))
        keep = (np.abs(reference) > 1e-10) & (np.abs(f_c) > 1e-5)
        rel_rows = keep & (steep if index == 3 else True)
        assert float(_rel(got[rel_rows], reference[rel_rows]).max()) <= 1e-9
        flat = keep & ~rel_rows
        if flat.any():
            assert float((np.abs(got[flat] - reference[flat]) / np.abs(e_c[flat])).max()) <= 1e-13


def test_alpha_bar_limits_and_its_relation_to_alpha():
    """1 at the uniform gas, 0 at one orbital, alpha / (1 + (5/3) eta s^2) in
    general, so never above alpha."""
    rho = jnp.asarray(_rho_of_rs(np.asarray(_RS_GRID)))
    tau_unif = _TAU_UNIF * rho ** (5.0 / 3.0)
    assert np.allclose(metagga.compute_alpha_bar(rho, 0.0 * rho, tau_unif), 1.0,
                       rtol=1e-14)
    sigma = jnp.asarray(_sigma_of_s(np.asarray(rho), 1.3))
    tau_w = sigma / (8.0 * rho)
    assert np.allclose(metagga.compute_alpha_bar(rho, sigma, tau_w), 0.0, atol=1e-12)
    p = sigma / (4.0 * (3.0 * np.pi ** 2) ** (2.0 / 3.0) * rho ** (8.0 / 3.0))
    for a in (0.5, 1.0, 3.0, 50.0):
        bar = metagga.compute_alpha_bar(rho, sigma, a * tau_unif + tau_w)
        assert np.allclose(bar, a / (1.0 + (5.0 / 3.0) * metagga.R2SCAN_ETA * p),
                           rtol=1e-12)
        assert np.allclose(bar, metagga.alpha_bar_from_alpha(a, p), rtol=1e-12)
        assert np.all(bar < a)
