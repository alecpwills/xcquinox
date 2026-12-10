"""The DPPS mesh basis and fit (``xcquinox.dpps``): the cardinal natural cubic
spline against scipy's, the product mesh, the ensemble prior of Eqs. 9-10, and
the constrained minimizer of Eq. 11 (Fritz, Fernandez-Serra, and Soler,
J. Chem. Phys. 144, 224101 (2016))."""
import numpy as np
import pytest

import jax
import jax.numpy as jnp
from scipy.interpolate import CubicSpline

from xcquinox.dpps import basis, design, fit

jax.config.update("jax_enable_x64", True)

_KNOTS = (0.0, 0.3, 0.7, 1.5, 2.0, 3.5)


def test_spline_axis_is_the_cardinal_natural_cubic_spline():
    """p_a(t_b) = delta_ab; sum_a y_a p_a is scipy's natural spline through y;
    the edge value is continued outside the knot range; linear data are
    reproduced exactly, with unit slope up to and including the edge knots."""
    rng = np.random.default_rng(0)
    axis = basis.SplineAxis(_KNOTS)
    assert np.allclose(np.asarray(axis.values(jnp.asarray(_KNOTS))), np.eye(6), atol=1e-14)
    x = rng.uniform(0.0, 3.5, 300)
    y = rng.normal(size=6)
    want = CubicSpline(np.asarray(_KNOTS), y, bc_type="natural")(x)
    assert np.max(np.abs(np.asarray(axis.values(jnp.asarray(x))) @ y - want)) <= 1e-12
    outside = np.asarray(axis.values(jnp.asarray([-4.0, 9.0]))) @ y
    assert np.allclose(outside, [y[0], y[-1]], atol=1e-14)
    slope = jax.vmap(jax.grad(lambda t: axis.values(t) @ jnp.asarray(_KNOTS)))
    assert np.allclose(np.asarray(slope(jnp.asarray([0.0, 1.0, 3.5]))), 1.0, atol=1e-12)


def test_tensor_basis_mesh_order_and_design_row():
    """phi_k(mesh()[j]) = delta_kj in C order, and the design row is the
    quadrature of the energy, so E = row . theta for every theta."""
    rng = np.random.default_rng(1)
    tb = basis.TensorBasis((basis.SplineAxis(_KNOTS), basis.SplineAxis((-1.0, 0.0, 1.0))))
    mesh = tb.mesh()
    vals = np.asarray(tb.values(jnp.asarray(mesh[:, 0]), jnp.asarray(mesh[:, 1])))
    assert np.allclose(vals, np.eye(tb.n_params), atol=1e-14)
    x1, x2 = rng.uniform(-0.5, 4.0, 500), rng.uniform(-1.0, 1.0, 500)
    w, e = rng.uniform(size=500), rng.normal(size=500)
    grid = np.asarray(tb.values(jnp.asarray(x1), jnp.asarray(x2)))
    theta = rng.normal(size=tb.n_params)
    row = design.design_row(w, e, grid, chunk=77)
    assert np.isclose(row @ theta, np.sum(w * e * (grid @ theta)), rtol=1e-12)


def test_ensemble_prior_about_the_reference_functional():
    """Eqs. 9-10 with the covariance measured about the reference functional
    (the paper's application centres on its reference, vdW-DF-cx; here
    r2SCAN), or about the weighted mean when no reference is given."""
    rng = np.random.default_rng(2)
    values, w = rng.normal(size=(15, 8)), rng.uniform(0.5, 2.0, 15)
    pr = fit.ensemble_prior(values, w)
    assert np.allclose(pr.mean, np.average(values, axis=0, weights=w), rtol=1e-13)
    assert np.allclose(pr.cov, np.cov(values.T, aweights=w, bias=True), rtol=1e-12, atol=1e-14)
    ref = rng.normal(size=8)
    pr_ref = fit.ensemble_prior(values, w, reference=ref)
    wn = w / w.sum()
    assert np.allclose(pr_ref.mean, ref)
    assert np.allclose(pr_ref.cov, ((values - ref) * wn[:, None]).T @ (values - ref),
                       rtol=1e-12, atol=1e-14)


def test_bayesian_fit_minimizes_eq_11():
    """A full-rank prior gives the stacked least-squares minimizer of Eq. 11;
    an ill-conditioned but determined design (cond ~ 1e7) is solved to the
    accuracy of an orthogonal factorization; equality constraints hold and an
    inconsistent set raises."""
    rng = np.random.default_rng(3)
    d, theta = rng.normal(size=(60, 8)), rng.normal(size=8)
    y = d @ theta + 0.1 * rng.normal(size=60)
    a = rng.normal(size=(8, 8))
    c = a @ a.T + 0.5 * np.eye(8)
    theta0, gamma = rng.normal(size=8), 3.7
    res = fit.bayesian_fit(d, y, 0.4, fit.EnsemblePrior.from_covariance(theta0, c), gamma=gamma)
    l_mat = np.linalg.cholesky(np.linalg.inv(c))
    stack = np.vstack([d / 0.4, np.sqrt(gamma) * l_mat.T])
    rhs = np.concatenate([y / 0.4, np.sqrt(gamma) * l_mat.T @ theta0])
    assert np.max(np.abs(res.theta - np.linalg.lstsq(stack, rhs, rcond=None)[0])) <= 1e-10

    dd = rng.normal(size=(40, 6))
    dd[:, 5] = dd[:, 4] + 1e-7 * rng.normal(size=40)
    exact = np.arange(1.0, 7.0)
    assert np.max(np.abs(fit.bayesian_fit(dd, dd @ exact, 1.0, gamma=0.0).theta - exact)) <= 1e-6

    pr = fit.EnsemblePrior.from_covariance(np.zeros(8), np.eye(8))
    g, h = np.eye(8)[[1, 2]], np.array([0.5, -0.5])
    con = fit.bayesian_fit(d, y, 1.0, pr, gamma=0.1, constraints=(g, h))
    assert np.max(np.abs(g @ con.theta - h)) <= 1e-12
    with pytest.raises(ValueError):
        fit.bayesian_fit(d, y, 1.0, pr, gamma=0.1,
                         constraints=(np.vstack([g, g[0]]), np.array([0.5, -0.5, 1.0])))


def test_directions_outside_the_ensemble_span():
    """By default only named constraints are exact: a direction every
    ensemble member agrees on is left to the data, and with a smoothness
    penalty only the part outside the span is smoothed. strict="paper" holds
    it at the centre, the paper's strict constraint."""
    rng = np.random.default_rng(4)
    d, theta = rng.normal(size=(60, 8)), rng.normal(size=8)
    values = rng.normal(size=(15, 8))
    values[:, 0] = 0.25
    pr = fit.ensemble_prior(values)
    assert abs(fit.bayesian_fit(d, d @ theta, 1e-6, pr).theta[0] - theta[0]) <= 1e-6
    held = fit.bayesian_fit(d, d @ theta, 0.01, pr, strict="paper")
    assert abs(held.theta[0] - 0.25) <= 1e-12

    tb = basis.TensorBasis((basis.SplineAxis(np.linspace(0.0, 1.0, 9)),))
    x = tb.mesh()[:, 0]
    curved = fit.ensemble_prior(np.vstack([x ** 2 * k for k in (0.5, 1.0, 1.5)]),
                                reference=np.zeros(9))
    r = fit.smoothness_rows(tb, 1.0)
    assert np.max(np.abs(r @ (2.0 * x - 1.0))) <= 1e-12
    dd, yy = np.eye(9)[[0, 8]], np.array([0.0, 1.0])
    res = fit.bayesian_fit(dd, yy, 1e-3, curved, smoothness=r)
    comp = curved.complement()
    stack = np.vstack([dd / 1e-3, curved.precision_rows, r @ comp @ comp.T])
    rhs = np.concatenate([yy / 1e-3, np.zeros(stack.shape[0] - 2)])
    assert np.max(np.abs(res.theta - np.linalg.lstsq(stack, rhs, rcond=None)[0])) <= 1e-10
