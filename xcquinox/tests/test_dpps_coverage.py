"""The parameter-space density of the data (Eqs. 16-17 of Fritz, Fernandez-Serra,
and Soler, J. Chem. Phys. 144, 224101 (2016)) and the data projection
(``xcquinox.dpps.coverage``)."""
import numpy as np
import pytest

from xcquinox.dpps import coverage, fit

_EDGES = (np.linspace(0.5, 3.5, 7), np.array([0.0, 0.5, 1.5, 3.0, 5.0]))


def test_parameter_density_bins_eq16_and_keeps_the_outside_weight():
    """The binned integral equals a weighted histogram of the points, the
    points outside the edges are reported, and a reaction difference combines
    the systems' densities linearly on identical edges only."""
    rng = np.random.default_rng(0)
    k_f, k_g = rng.uniform(0.0, 4.0, 3000), rng.uniform(0.0, 6.0, 3000)
    w, e = rng.uniform(size=3000), rng.uniform(0.0, 2.0, 3000)
    pd = coverage.parameter_density(w, e, (k_f, k_g), _EDGES)
    want, _ = np.histogramdd(np.column_stack([k_f, k_g]), bins=_EDGES, weights=w * e)
    assert np.allclose(pd.values, want, rtol=1e-13, atol=1e-13)
    assert pd.outside > 0.0
    assert np.isclose(pd.values.sum() + pd.outside, np.sum(w * e), rtol=1e-13)

    a = coverage.parameter_density(w[:1500], e[:1500], (k_f[:1500], k_g[:1500]), _EDGES)
    b = coverage.parameter_density(w[1500:], e[1500:], (k_f[1500:], k_g[1500:]), _EDGES)
    signed = np.where(np.arange(3000) < 1500, 1.0, -1.0) * w * e
    want, _ = np.histogramdd(np.column_stack([k_f, k_g]), bins=_EDGES, weights=signed)
    assert np.allclose(coverage.combine([a, b], [1.0, -1.0]).values, want, atol=1e-12)
    shifted = coverage.parameter_density(w, e, (k_f, k_g),
                                         (np.linspace(0.6, 3.6, 7), _EDGES[1]))
    with pytest.raises(ValueError, match="identical bin edges"):
        coverage.combine([a, shifted], [1.0, -1.0])


def _fit_hat_trace(d, de, gamma, **kw):
    """The data hat-matrix trace of fit.bayesian_fit itself, by unit
    perturbations of the target (the fit is affine in it)."""
    n = d.shape[0]
    base = fit.bayesian_fit(d, np.zeros(n), de, gamma=gamma, **kw).theta
    total = 0.0
    for i in range(n):
        y = np.zeros(n)
        y[i] = de[i]
        total += d[i] @ (fit.bayesian_fit(d, y, de, gamma=gamma, **kw).theta - base) / de[i]
    return total


def test_n_eff_is_the_hat_trace_of_the_fit():
    """n_eff(gamma) equals the data hat-matrix trace of bayesian_fit posed
    with the same arguments: a full-rank prior, and a rank-4 ensemble prior
    whose unspanned directions the default fit leaves to the data (counted in
    n_free) or holds (strict="paper"). The full-rank prior's modes are
    orthonormal in its metric."""
    rng = np.random.default_rng(1)
    d = rng.normal(size=(40, 12))
    de = rng.uniform(0.5, 2.0, 40)
    a = rng.normal(size=(12, 12))
    c = a @ a.T + 0.3 * np.eye(12)
    full = fit.EnsemblePrior.from_covariance(np.zeros(12), c)
    low = fit.ensemble_prior(rng.normal(size=(5, 12)))
    for pr, kw in ((full, {}), (low, {}), (low, {"strict": "paper"})):
        proj = coverage.data_projection(d, de, prior=pr, **kw)
        for gamma in (0.1, 3.0, 50.0):
            assert np.isclose(proj.n_eff(gamma), _fit_hat_trace(d, de, gamma, prior=pr, **kw),
                              rtol=1e-9)
    assert coverage.data_projection(d, de, prior=low).n_free == 8
    modes = coverage.data_projection(d, de, prior=full).modes
    assert np.allclose(modes.T @ np.linalg.inv(c) @ modes, np.eye(modes.shape[1]), atol=1e-9)


def test_exchange_energy_weight_per_spin_channel():
    """Summed over both channels with F_x = 1, the weights give abs(E_x) of
    libxc's spin-polarized LDA exchange, closed and open shells alike."""
    from pyscf import dft
    rng = np.random.default_rng(2)
    rho, w = rng.uniform(1e-4, 10.0, 200), rng.uniform(size=200)
    for zeta in (0.0, 0.5, 1.0):
        ra, rb = 0.5 * (1 + zeta) * rho, 0.5 * (1 - zeta) * rho
        wa, wb = coverage.energy_weight_exchange(ra, rb)
        exc = dft.libxc.eval_xc("LDA_X,", (ra, rb), spin=1, deriv=0)[0]
        assert np.isclose(np.sum(w * (wa + wb)), abs(np.sum(w * exc * rho)), rtol=1e-12)
