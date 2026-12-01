"""Where the data sit in parameter space, and what they determine there.

Two views of the same question (Fritz, Fernandez-Serra, and Soler, J. Chem.
Phys. 144, 224101 (2016), Sec. V and Eqs. 12-16):

- the parameter-space density of a system, Eq. 16, binned on the grid
  quadrature: how much density (or how much energy weight) each region of the
  coordinates holds, and, for a reaction or a deformation, how that changes
  (Eq. 17). A fit can only move a reaction energy through the regions where
  the reaction's density difference lives;
- the data projection: the singular value decomposition of the whitened design
  matrix, in the prior's own coordinates when a prior is given. Its singular
  values count the parameter combinations the data determine at a given prior
  weight (``n_eff``), and its right singular vectors, mapped back to mesh
  values, show which combinations those are.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from xcquinox.dpps.fit import EnsemblePrior, _fit_problem, _numerical_rank
from xcquinox.utils import lda_x


def energy_weight_exchange(rho_a, rho_b):
    """Per spin channel, ``rho_s |eps_x^unif(2 rho_s)|``: the magnitude of the
    change of the exchange energy density per unit change of that channel's
    enhancement factor. Exchange is posed per channel on the doubled density,
    ``E_x[rho_a, rho_b] = (E_x[2 rho_a] + E_x[2 rho_b]) / 2`` (as in
    ``xcquinox.pipeline.parents``), so each channel is one set of points with
    its own reduced gradient and this weight; a closed shell has
    ``rho_a = rho_b = rho / 2`` and the two channels together carry
    ``rho |eps_x^unif(rho)|``. Returns ``(w_a, w_b)``."""
    out = []
    for rho_s in (rho_a, rho_b):
        rho_s = np.asarray(rho_s, dtype=np.float64)
        out.append(rho_s * np.abs(np.asarray(lda_x(2.0 * rho_s))))
    return tuple(out)


@dataclass(frozen=True)
class ParameterDensity:
    """A binned parameter-space density: ``values`` holds, per bin, the sum of
    the points' weights (electrons for the density itself), ``edges`` the bin
    edges per coordinate, and ``outside`` the summed weight of the points that
    fall outside the edges, kept so that nothing is lost silently. Bins are
    closed on the left and open on the right, except the last bin of each
    axis, which is closed on both sides (numpy's ``histogramdd``)."""
    values: np.ndarray
    edges: tuple
    outside: float

    def volumes(self) -> np.ndarray:
        out = np.ones(())
        for e in self.edges:
            out = np.multiply.outer(out, np.diff(e))
        return out

    def density(self) -> np.ndarray:
        """``values`` per unit coordinate volume (the continuous Eq. 16)."""
        return self.values / self.volumes()

    def centres(self) -> tuple:
        return tuple(0.5 * (e[1:] + e[:-1]) for e in self.edges)


def parameter_density(weights, point_weight, coords, edges) -> ParameterDensity:
    """Eq. 16 on the grid: ``sum_g w_g e_g`` into the bin holding the point's
    coordinates. ``point_weight`` is ``rho`` for the paper's density of
    electrons in parameter space, or an energy weight such as
    :func:`energy_weight_exchange`; ``coords`` is a tuple of per-point
    coordinate arrays (``k_F``, ``k_G``, ``s``, the alpha coordinate, ...),
    ``edges`` the matching tuple of strictly increasing bin edges."""
    w = (np.asarray(weights, dtype=np.float64).reshape(-1)
         * np.asarray(point_weight, dtype=np.float64).reshape(-1))
    coords = tuple(np.asarray(c, dtype=np.float64).reshape(-1) for c in coords)
    edges = tuple(np.asarray(e, dtype=np.float64).reshape(-1) for e in edges)
    if len(coords) != len(edges) or not coords:
        raise ValueError("one edge array per coordinate is needed")
    if any(c.shape[0] != w.shape[0] for c in coords):
        raise ValueError("every coordinate needs one value per grid point")
    if any(e.size < 2 or not np.all(np.isfinite(e)) or np.any(np.diff(e) <= 0.0)
           for e in edges):
        raise ValueError("bin edges must be finite and strictly increasing, two at least")
    if not (np.all(np.isfinite(w)) and all(np.all(np.isfinite(c)) for c in coords)):
        raise ValueError("weights and coordinates must be finite")
    values, _ = np.histogramdd(np.column_stack(coords), bins=edges, weights=w)
    inside = np.ones(w.shape[0], dtype=bool)
    for c, e in zip(coords, edges):
        inside &= (c >= e[0]) & (c <= e[-1])
    return ParameterDensity(values, edges, float(w[~inside].sum()))


def combine(densities, coefficients) -> ParameterDensity:
    """``sum_i c_i rho_i``: a reaction's or a deformation's change of the
    parameter-space density (Eq. 17 is the trimer case), on identical bins."""
    densities = list(densities)
    coefficients = [float(c) for c in coefficients]
    if not densities or len(densities) != len(coefficients):
        raise ValueError("one coefficient per density is needed")
    if not np.all(np.isfinite(coefficients)):
        raise ValueError("coefficients must be finite")
    ref = densities[0].edges
    for pd in densities[1:]:
        if len(pd.edges) != len(ref) or not all(
                a.shape == b.shape and np.array_equal(a, b) for a, b in zip(pd.edges, ref)):
            raise ValueError("densities can only be combined on identical bin edges")
    values = sum(c * pd.values for c, pd in zip(coefficients, densities))
    outside = sum(c * pd.outside for c, pd in zip(coefficients, densities))
    return ParameterDensity(values, ref, float(outside))


@dataclass(frozen=True)
class DataProjection:
    """What the data determine in the fit :func:`xcquinox.dpps.fit.bayesian_fit`
    poses with the same prior, smoothness, constraints, and ``strict``.

    ``n_free``: the number of directions the fit leaves unpenalized that the
    data fix outright (they are determined at every prior weight), with
    ``free_modes`` (``(p, n_free)``, orthonormal mesh values) spanning them;
    ``n_undetermined``: unpenalized directions the data do not fix (the fit
    raises on them); ``singular_values`` and ``modes`` (``(p, k)``): the
    penalized directions, as a ridge problem in the penalty's own metric, best
    determined first, each mode of unit penalty ``|P m| = 1``. A singular value
    ``s`` means the data fix that combination as strongly as a prior weight
    ``gamma = s^2`` would."""
    singular_values: np.ndarray
    modes: np.ndarray
    n_free: int
    free_modes: np.ndarray
    n_undetermined: int

    def n_eff(self, gamma: float) -> float:
        """``n_free + sum_k s_k^2 / (s_k^2 + gamma)``: the trace of the data
        hat matrix of the fit at prior weight ``gamma``, the number of
        parameter combinations the data rather than the prior determine. It
        tends to ``n_free + len(singular_values)`` as ``gamma -> 0`` and to
        ``n_free`` as ``gamma -> inf``."""
        if not gamma >= 0.0:
            raise ValueError(f"gamma must be non-negative, got {gamma}")
        s2 = self.singular_values ** 2
        return float(self.n_free + np.sum(s2 / (s2 + gamma)))


def data_projection(design, energy_error, prior: EnsemblePrior | None = None,
                    smoothness=None, constraints=None,
                    strict: str = "explicit") -> DataProjection:
    """Project the whitened data ``D / dE`` onto the parameter space of the
    fit posed by :func:`xcquinox.dpps.fit.bayesian_fit` with the same
    arguments (the problem itself is built by the same code).

    On the null space ``N`` of the constraints, the penalty rows ``P N =
    U Sigma V^T`` split the parameters into penalized coordinates ``b`` (``z =
    V_r Sigma^-1 b``, penalty ``|b|^2``) and unpenalized ones ``Q`` (the null
    space of ``P N``). The fit takes the ``Q`` part from the data alone, so the
    ``b`` part is the ridge problem ``|X b - y'|^2 + gamma |b|^2`` with ``X =
    (I - Pi) (D / dE) N V_r Sigma^-1``, ``Pi`` the projector onto the data's
    image of ``Q``. Its singular values give :meth:`DataProjection.n_eff`, the
    exact hat-matrix trace of the fit; ranks are decided at the
    ``matrix_rank`` tolerance."""
    d = np.atleast_2d(np.asarray(design, dtype=np.float64))
    de = np.broadcast_to(np.asarray(energy_error, dtype=np.float64), (d.shape[0],))
    if np.any(~np.isfinite(de)) or np.any(de <= 0.0):
        raise ValueError("energy errors must be finite and positive")
    if not np.all(np.isfinite(d)):
        raise ValueError("the design must be finite")
    n_par = d.shape[1]
    _, prior_rows, _, null = _fit_problem(n_par, prior, smoothness, constraints, strict)
    dw = (d / de[:, None]) @ null
    pn = prior_rows @ null
    k_null = null.shape[1]
    if pn.shape[0]:
        _, sig, vt = np.linalg.svd(pn, full_matrices=True)
        r = _numerical_rank(sig, pn.shape)
    else:
        sig, vt, r = np.zeros(0), np.eye(k_null), 0
    lift = vt[:r].T / sig[:r]                 # z = lift @ b
    q = vt[r:].T                              # unpenalized directions in z
    aq = dw @ q
    if aq.shape[1]:
        uq, sq, vqt = np.linalg.svd(aq, full_matrices=False)
        n_free = _numerical_rank(sq, aq.shape)
        image = uq[:, :n_free]
        free_z = q @ vqt[:n_free].T
    else:
        n_free, image, free_z = 0, np.zeros((dw.shape[0], 0)), np.zeros((k_null, 0))
    x = dw @ lift
    x = x - image @ (image.T @ x)
    if x.shape[1]:
        _, s, wt = np.linalg.svd(x, full_matrices=False)
        k = _numerical_rank(s, x.shape)
        modes = null @ (lift @ wt[:k].T)
        s = s[:k]
    else:
        s, modes = np.zeros(0), np.zeros((n_par, 0))
    return DataProjection(s, modes, n_free, null @ free_z, int(q.shape[1] - n_free))
