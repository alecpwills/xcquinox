"""The DPPS fit: least squares on the data with an informative Bayesian prior.

Fritz, Fernandez-Serra, and Soler, J. Chem. Phys. 144, 224101 (2016), Eqs.
9-14. The prior is built from an ensemble of functionals' mesh values (Eqs.
9-10), measured about a reference functional as in the paper's application
(its vdW-DF-cx; here r2SCAN). The fit minimizes

    Z = sum_n ((row^n . theta - y^n) / dE_n)^2
        + gamma [ (theta - c)^T C^+ (theta - c) + |R P_perp (theta - c)|^2 ]   (Eq. 11)

with ``c`` the reference, ``C`` the ensemble covariance, ``P_perp`` the
projector onto the directions the ensemble does not span, and ``R`` an optional
smoothness penalty (second differences along each mesh axis, the Gaussian-
regression smoothness prior the paper names for unconstrained directions).

What is exact is a choice (``strict``):

- ``"explicit"`` (default): only the constraints passed in are exact. A
  direction the ensemble does not span is either smoothed or left to the data;
  with fewer functionals than mesh values the ensemble spans few directions,
  and holding the rest exactly would confine the fit to combinations of the
  ensemble's members.
- ``"paper"``: every direction the ensemble does not span is held exactly at
  the reference, the paper's strict constraint of a zero-variance direction
  (its ``F_x(0) = 1``). Meaningful when the ensemble is larger than the mesh.

Numerical ranks follow the LAPACK / ``numpy.linalg.matrix_rank`` convention: a
singular value is zero when at most ``eps * max(m, n)`` times the largest. The
minimizer is found by an orthogonal factorization of the whitened, stacked
system on the null space of the constraints, so the conditioning of the data is
not squared as in the normal equations of Eqs. 12-14.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

_EPS = float(np.finfo(np.float64).eps)
_STRICT_MODES = ("explicit", "paper")


def _numerical_rank(s: np.ndarray, shape) -> int:
    """Rank from singular values ``s`` (descending) of a matrix of ``shape``,
    at the ``numpy.linalg.matrix_rank`` tolerance ``eps * max(shape) * s_max``."""
    if s.size == 0 or not s[0] > 0.0:
        return 0
    return int(np.sum(s > _EPS * max(shape) * s[0]))


@dataclass(frozen=True)
class EnsemblePrior:
    """A Gaussian prior on the mesh values: centre ``mean``, covariance
    ``directions @ diag(scales**2) @ directions.T`` (``directions``: ``(p, r)``
    orthonormal columns spanning the ensemble's deviations, ``scales``: their
    standard deviations, all positive)."""
    mean: np.ndarray
    directions: np.ndarray
    scales: np.ndarray

    @property
    def n_params(self) -> int:
        return int(self.mean.shape[0])

    @property
    def cov(self) -> np.ndarray:
        return (self.directions * self.scales ** 2) @ self.directions.T

    @property
    def precision_rows(self) -> np.ndarray:
        """``(r, p)`` rows ``S^-1 V^T`` with ``|rows (theta - mean)|^2 =
        (theta - mean)^T C^+ (theta - mean)``."""
        return self.directions.T / self.scales[:, None]

    def complement(self) -> np.ndarray:
        """``(p, p - r)`` orthonormal basis of the directions the prior does
        not span."""
        p, r = self.directions.shape
        if r == 0:
            return np.eye(p)
        q = np.linalg.svd(self.directions, full_matrices=True)[0]
        return q[:, r:]

    @classmethod
    def from_covariance(cls, mean, cov) -> "EnsemblePrior":
        """A prior from an explicit covariance matrix (symmetric, positive
        semi-definite to rounding: an eigenvalue below ``-eps * p * lambda_max``
        raises)."""
        mean = np.asarray(mean, dtype=np.float64).reshape(-1)
        c = np.asarray(cov, dtype=np.float64)
        p = mean.shape[0]
        if c.shape != (p, p):
            raise ValueError(f"cov must be ({p}, {p}), got {c.shape}")
        if not np.all(np.isfinite(c)) or not np.all(np.isfinite(mean)):
            raise ValueError("the prior mean and covariance must be finite")
        if np.max(np.abs(c - c.T)) > _EPS * p * max(np.max(np.abs(c)), 1e-300):
            raise ValueError("the prior covariance must be symmetric")
        lam, u = np.linalg.eigh(0.5 * (c + c.T))
        top = max(lam.max(), 0.0)
        tol = _EPS * p * top
        if lam.min() < -tol:
            raise ValueError(f"the prior covariance is not positive semi-definite "
                             f"(eigenvalue {lam.min():.3e})")
        keep = lam > tol
        return cls(mean, u[:, keep], np.sqrt(lam[keep]))

    @classmethod
    def from_variances(cls, mean, variances) -> "EnsemblePrior":
        """The diagonal prior of Eq. 2 (independent mesh values), which the
        paper shows does not prevent oscillating fits; for comparison."""
        mean = np.asarray(mean, dtype=np.float64).reshape(-1)
        var = np.asarray(variances, dtype=np.float64).reshape(-1)
        if var.shape != mean.shape:
            raise ValueError("one variance per parameter is needed")
        if not np.all(np.isfinite(var)) or np.any(var < 0.0):
            raise ValueError("variances must be finite and non-negative")
        keep = var > 0.0
        return cls(mean, np.eye(mean.shape[0])[:, keep], np.sqrt(var[keep]))


@dataclass(frozen=True)
class FitResult:
    """``theta``: the fitted mesh values; ``residual``: ``D theta - y``;
    ``data_term`` and ``prior_term``: the two parts of ``Z`` at ``theta``."""
    theta: np.ndarray
    residual: np.ndarray
    data_term: float
    prior_term: float


def ensemble_prior(values, weights=None, reference=None) -> EnsemblePrior:
    """The prior of Eqs. 9-10 from an ensemble's mesh values ``values[i, a]``.

    The centre is ``reference`` (the reference functional's mesh values; the
    paper's application uses its vdW-DF-cx in place of the mean) or, without
    one, the weighted mean of Eq. 9. The covariance is Eq. 10 about that
    centre, ``C = sum_i w_i (theta^i - c)(theta^i - c)^T`` with the weights
    normalized to 1 (equal when omitted). It is carried as the singular value
    decomposition of ``sqrt(w_i) (theta^i - c)``, which resolves small
    variances to the precision of the deviations themselves rather than of
    their squares."""
    v = np.asarray(values, dtype=np.float64)
    if v.ndim != 2:
        raise ValueError(f"values must be (n_functionals, n_params), got {v.shape}")
    if not np.all(np.isfinite(v)):
        raise ValueError("ensemble values must be finite")
    w = (np.full(v.shape[0], 1.0) if weights is None
         else np.asarray(weights, dtype=np.float64).reshape(-1))
    if w.shape[0] != v.shape[0] or np.any(w < 0.0) or not w.sum() > 0.0:
        raise ValueError("weights must be non-negative, one per functional, "
                         "with a positive sum")
    w = w / w.sum()
    centre = (w @ v if reference is None
              else np.asarray(reference, dtype=np.float64).reshape(-1))
    if centre.shape[0] != v.shape[1]:
        raise ValueError(f"reference has {centre.shape[0]} values for "
                         f"{v.shape[1]} parameters")
    x = np.sqrt(w)[:, None] * (v - centre)
    _, s, vt = np.linalg.svd(x, full_matrices=False)
    r = _numerical_rank(s, x.shape)
    return EnsemblePrior(centre, vt[:r].T, s[:r])


def smoothness_rows(tensor_basis, strengths) -> np.ndarray:
    """Rows ``R`` with ``|R theta|^2 = sum_i strengths_i sum_lines
    sum_j w_j (f''_j)^2``: the divided second difference of the mesh values
    at each interior knot ``j`` of axis ``i``, weighted by the trapezoid
    width ``w_j = (h_{j-1} + h_j) / 2``, for every line of the mesh along that
    axis. It approximates ``strengths_i int (d^2 f / dx_i^2)^2 dx_i`` on each
    line, so it penalizes curvature and leaves functions linear along every
    axis free."""
    axes = tuple(tensor_basis.axes)
    strengths = np.broadcast_to(np.asarray(strengths, dtype=np.float64), (len(axes),))
    if np.any(strengths < 0.0) or not np.all(np.isfinite(strengths)):
        raise ValueError("smoothness strengths must be finite and non-negative")
    sizes = [axis.size for axis in axes]
    blocks = []
    for i, (axis, lam) in enumerate(zip(axes, strengths)):
        m = axis.size
        if lam == 0.0 or m < 3:
            continue
        h = np.diff(axis.knots)
        d2 = np.zeros((m - 2, m))
        for j in range(1, m - 1):
            width = 0.5 * (h[j - 1] + h[j])
            scale = np.sqrt(lam * width) / width
            d2[j - 1, j - 1] = scale / h[j - 1]
            d2[j - 1, j] = -scale * (1.0 / h[j - 1] + 1.0 / h[j])
            d2[j - 1, j + 1] = scale / h[j]
        op = np.ones((1, 1))
        for k, size in enumerate(sizes):
            op = np.kron(op, d2 if k == i else np.eye(size))
        blocks.append(op)
    if not blocks:
        return np.zeros((0, tensor_basis.n_params))
    return np.vstack(blocks)


def _reduce_constraints(rows, rhs):
    """``(theta_p, null)``: the minimum-norm solution of ``rows theta = rhs``
    and an orthonormal basis of the null space of ``rows``. Rows are normalized
    to unit length first, so the rank decision does not depend on their units;
    dependent rows are dropped at the ``matrix_rank`` tolerance, and a
    residual above the norm-wise backward-error bound
    ``max(m, p) * eps * (|h| + |theta_p|)`` raises ``ValueError``
    (inconsistent constraints)."""
    n_par = rows.shape[1]
    if rows.shape[0] == 0:
        return np.zeros(n_par), np.eye(n_par)
    norms = np.linalg.norm(rows, axis=1)
    if np.any(norms == 0.0) or not np.all(np.isfinite(rows)) or not np.all(np.isfinite(rhs)):
        raise ValueError("constraint rows must be finite and non-zero")
    g = rows / norms[:, None]
    h = rhs / norms
    u, s, vt = np.linalg.svd(g, full_matrices=True)
    rank = _numerical_rank(s, g.shape)
    theta_p = vt[:rank].T @ ((u[:, :rank].T @ h) / s[:rank])
    mismatch = np.linalg.norm(g @ theta_p - h)
    bound = max(g.shape) * _EPS * (np.linalg.norm(h) + np.linalg.norm(theta_p))
    if mismatch > bound:
        raise ValueError(f"the constraints are inconsistent (residual {mismatch:.3e}, "
                         f"rounding bound {bound:.3e})")
    return theta_p, vt[rank:].T


def _fit_problem(n_par: int, prior: EnsemblePrior | None, smoothness, constraints,
                 strict: str):
    """The prior and constraint parts of Eq. 11 as :func:`bayesian_fit` poses
    them: ``(centre, prior_rows, theta_p, null)`` with the penalty
    ``|prior_rows (theta - centre)|^2`` and ``theta`` restricted to
    ``theta_p + null z``. Shared with ``coverage.data_projection`` so that the
    projection analyzes exactly the problem the fit solves."""
    if strict not in _STRICT_MODES:
        raise ValueError(f"strict must be one of {_STRICT_MODES}, got {strict!r}")
    if prior is not None and prior.n_params != n_par:
        raise ValueError(f"the prior has {prior.n_params} parameters, the design {n_par}")
    centre = np.zeros(n_par) if prior is None else prior.mean
    prior_rows = np.zeros((0, n_par))
    con_rows = np.zeros((0, n_par))
    con_rhs = np.zeros(0)
    if prior is not None:
        prior_rows = prior.precision_rows
        comp = prior.complement()
        if strict == "paper" and comp.shape[1]:
            con_rows = comp.T
            con_rhs = comp.T @ centre
        elif smoothness is not None and comp.shape[1]:
            prior_rows = np.vstack([prior_rows,
                                    np.asarray(smoothness, dtype=np.float64) @ comp @ comp.T])
    elif smoothness is not None:
        prior_rows = np.asarray(smoothness, dtype=np.float64)
    if prior_rows.shape[1] != n_par:
        raise ValueError(f"smoothness rows have {prior_rows.shape[1]} columns for "
                         f"{n_par} parameters")
    if constraints is not None:
        g, h = constraints
        g = np.atleast_2d(np.asarray(g, dtype=np.float64))
        h = np.asarray(h, dtype=np.float64).reshape(-1)
        if g.shape != (h.shape[0], n_par):
            raise ValueError(f"constraint rows {g.shape} do not match {h.shape[0]} "
                             f"values and {n_par} parameters")
        con_rows = np.vstack([con_rows, g])
        con_rhs = np.concatenate([con_rhs, h])
    theta_p, null = _reduce_constraints(con_rows, con_rhs)
    return centre, prior_rows, theta_p, null


def bayesian_fit(design, target, energy_error, prior: EnsemblePrior | None = None,
                 gamma: float = 1.0, smoothness=None, constraints=None,
                 strict: str = "explicit") -> FitResult:
    """Minimize Eq. 11 (module docstring) subject to ``constraints = (G, h)``,
    ``G theta = h``, and, with ``strict="paper"``, to the prior's unspanned
    directions held at its centre.

    ``design``: ``(n_data, n_params)`` rows; ``target``: ``(n_data,)``;
    ``energy_error``: ``dE`` (one value for all data, or one per datum);
    ``prior``: an :class:`EnsemblePrior` or None; ``gamma``: the weight of the
    whole prior; ``smoothness``: rows ``R`` (:func:`smoothness_rows`) applied,
    with ``strict="explicit"``, to the part of ``theta - c`` the ensemble does
    not span (without a prior, to all of it, about zero). A direction that the
    data, the prior, and the constraints all leave free raises ``ValueError``."""
    if strict not in _STRICT_MODES:
        raise ValueError(f"strict must be one of {_STRICT_MODES}, got {strict!r}")
    d = np.atleast_2d(np.asarray(design, dtype=np.float64))
    y = np.asarray(target, dtype=np.float64).reshape(-1)
    n_dat, n_par = d.shape
    if y.shape[0] != n_dat:
        raise ValueError(f"target has {y.shape[0]} entries for {n_dat} rows")
    de = np.broadcast_to(np.asarray(energy_error, dtype=np.float64), (n_dat,))
    if np.any(~np.isfinite(de)) or np.any(de <= 0.0):
        raise ValueError("energy errors must be finite and positive")
    if not np.all(np.isfinite(d)) or not np.all(np.isfinite(y)):
        raise ValueError("design and target must be finite")
    if not gamma >= 0.0:
        raise ValueError(f"gamma must be non-negative, got {gamma}")
    centre, prior_rows, theta_p, null = _fit_problem(n_par, prior, smoothness,
                                                     constraints, strict)
    root = np.sqrt(gamma)
    if null.shape[1] == 0:
        theta = theta_p
    else:
        a = np.vstack([(d @ null) / de[:, None], root * (prior_rows @ null)])
        b = np.concatenate([(y - d @ theta_p) / de, root * (prior_rows @ (centre - theta_p))])
        u, s, vt = np.linalg.svd(a, full_matrices=False)
        if _numerical_rank(s, a.shape) < null.shape[1]:
            raise ValueError("the data, the prior, and the constraints leave a direction of "
                             "parameter space undetermined")
        theta = theta_p + null @ (vt.T @ ((u.T @ b) / s))
    residual = d @ theta - y
    dev = prior_rows @ (theta - centre)
    return FitResult(theta=theta, residual=residual,
                     data_term=float(np.sum((residual / de) ** 2)),
                     prior_term=float(gamma * dev @ dev))
