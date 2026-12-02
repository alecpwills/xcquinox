"""Interpolation-mesh basis of the DPPS parameterization.

Fritz, Fernandez-Serra, and Soler, J. Chem. Phys. 144, 224101 (2016): the
functional is the set of its values on an interpolation mesh, interpolated by
cardinal functions ``p_a`` with ``p_a(t_b) = delta_ab`` (cubic splines; the
natural boundary condition, a zero second derivative at both ends, is one of
the two the paper names). A function on the mesh is then ``sum_a y_a p_a(x)``
and every energy is linear in the values ``y_a``.

The basis is evaluated in JAX, so a model built on it is differentiable in its
coordinates (and through them in the density) like any other xcquinox model.
"""
from __future__ import annotations

import math

import numpy as np
import jax
import jax.numpy as jnp


def _natural_second_derivative_map(knots: np.ndarray) -> np.ndarray:
    """``G`` with ``M = G y``: the knot second derivatives of the natural cubic
    spline through the knot values ``y``. ``M_0 = M_{m-1} = 0``; the interior
    rows solve ``h_{i-1} M_{i-1} + 2 (h_{i-1} + h_i) M_i + h_i M_{i+1} =
    6 [(y_{i+1} - y_i) / h_i - (y_i - y_{i-1}) / h_{i-1}]``."""
    m = knots.size
    g = np.zeros((m, m))
    if m < 3:
        return g
    h = np.diff(knots)
    n = m - 2
    tri = np.zeros((n, n))
    rhs = np.zeros((n, m))
    for i in range(1, m - 1):
        r = i - 1
        tri[r, r] = 2.0 * (h[i - 1] + h[i])
        if r > 0:
            tri[r, r - 1] = h[i - 1]
        if r < n - 1:
            tri[r, r + 1] = h[i]
        rhs[r, i - 1] = 6.0 / h[i - 1]
        rhs[r, i] = -6.0 / h[i - 1] - 6.0 / h[i]
        rhs[r, i + 1] = 6.0 / h[i]
    g[1:-1] = np.linalg.solve(tri, rhs)
    return g


class SplineAxis:
    """Cardinal natural cubic splines on one axis of the mesh.

    ``values(x)`` returns ``(..., m)``: the ``m`` cardinal functions at ``x``.
    Outside ``[t_0, t_{m-1}]`` the argument is held at the nearer end (constant
    continuation of the edge value, ``extrapolate="constant"``, the default),
    so the basis is bounded on every real input; or, with
    ``extrapolate="linear"``, the spline continues along its edge tangent,
    which joins it with a continuous first and second derivative (a natural
    spline's end curvature is zero) -- for an axis whose edge is a physical
    limit that rounding crosses, such as ``alpha = 0``. The hold is a
    ``where`` on the comparison rather than a min/max, so the derivative at a
    knot on the edge is the one-sided interior derivative and not JAX's
    balanced 1/2 at a tie."""

    def __init__(self, knots, extrapolate: str = "constant"):
        if extrapolate not in ("constant", "linear"):
            raise ValueError(f"extrapolate must be 'constant' or 'linear', got {extrapolate!r}")
        self.extrapolate = extrapolate
        t = np.asarray(knots, dtype=np.float64).reshape(-1)
        if t.size < 2:
            raise ValueError(f"SplineAxis needs at least two knots, got {t.size}")
        if not np.all(np.isfinite(t)) or np.any(np.diff(t) <= 0.0):
            raise ValueError("SplineAxis knots must be finite and strictly increasing, "
                             f"got {tuple(t)}")
        self.knots = t
        self._g = _natural_second_derivative_map(t)

    @property
    def size(self) -> int:
        return int(self.knots.size)

    def values(self, x):
        t = jnp.asarray(self.knots)
        x = jnp.asarray(x, dtype=t.dtype)
        lo, hi = self.knots[0], self.knots[-1]
        xc = jnp.where(x < lo, lo, jnp.where(x > hi, hi, x))
        v = self._inside(xc)
        if self.extrapolate == "linear":
            slope = jax.jvp(self._inside, (xc,), (jnp.ones_like(xc),))[1]
            v = v + (x - xc)[..., None] * slope
        return v

    def _inside(self, xc):
        t = jnp.asarray(self.knots)
        g = jnp.asarray(self._g)
        j = jnp.clip(jnp.searchsorted(t, xc, side="right") - 1, 0, self.size - 2)
        h = t[j + 1] - t[j]
        a = (t[j + 1] - xc) / h
        b = 1.0 - a
        c = (a ** 3 - a) * h * h / 6.0
        d = (b ** 3 - b) * h * h / 6.0
        eye = jnp.eye(self.size, dtype=t.dtype)
        return (a[..., None] * eye[j] + b[..., None] * eye[j + 1]
                + c[..., None] * g[j] + d[..., None] * g[j + 1])


class TensorBasis:
    """Product of :class:`SplineAxis` bases, ``phi_k = prod_i p_{a_i}(x_i)``,
    flattened in C order (the last axis varies fastest). ``mesh()`` lists the
    knot coordinates in the same order, so ``phi_k(mesh()[j]) = delta_kj`` and
    a parameter vector is the function's values on the mesh."""

    def __init__(self, axes):
        self.axes = tuple(axes)
        if not self.axes:
            raise ValueError("TensorBasis needs at least one axis")

    @property
    def n_params(self) -> int:
        return math.prod(axis.size for axis in self.axes)

    @property
    def shape(self) -> tuple:
        return tuple(axis.size for axis in self.axes)

    def values(self, *coords):
        if len(coords) != len(self.axes):
            raise ValueError(f"TensorBasis has {len(self.axes)} axes, got "
                             f"{len(coords)} coordinates")
        out = self.axes[0].values(coords[0])
        for axis, x in zip(self.axes[1:], coords[1:]):
            v = axis.values(x)
            out = (out[..., :, None] * v[..., None, :]).reshape(
                out.shape[:-1] + (out.shape[-1] * v.shape[-1],))
        return out

    def mesh(self) -> np.ndarray:
        grids = np.meshgrid(*(axis.knots for axis in self.axes), indexing="ij")
        return np.stack(grids, axis=-1).reshape(-1, len(self.axes))


# --- coordinates ---------------------------------------------------------------

def fermi_wavevector(rho):
    """``k_F = (3 pi^2 rho)^(1/3)`` (the paper's first mesh variable)."""
    return (3.0 * jnp.pi ** 2 * rho) ** (1.0 / 3.0)


def gradient_wavevector(rho, sigma):
    """``k_G = |grad rho| / rho = sqrt(sigma) / rho`` (the paper's second mesh
    variable). The square root has an infinite derivative at ``sigma = 0``; a
    model that differentiates through it regularizes there."""
    return jnp.sqrt(sigma) / rho


def reduced_gradient(rho, sigma):
    """``s = k_G / (2 k_F)``, the reduced gradient of PBE and SCAN."""
    return gradient_wavevector(rho, sigma) / (2.0 * fermi_wavevector(rho))


def alpha_coordinate(alpha):
    """``(1 - alpha) / (1 + alpha)``: 1 where one orbital carries the density
    (``alpha = 0``), 0 at the uniform gas, tending to -1 as ``alpha`` grows, so
    the iso-orbital indicator becomes a bounded mesh coordinate."""
    return (1.0 - alpha) / (1.0 + alpha)
