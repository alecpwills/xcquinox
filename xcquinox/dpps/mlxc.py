"""The MLXC group's DPPS functionals as xcquinox functionals.

The functionals fitted in the group's MLXC project (``mgga_dpps.py``,
``dpps_export.py``, ``dpps_iterate.py``; DPPS: Fritz, Fernandez-Serra, and Soler,
J. Chem. Phys. 144, 224101 (2016)) are r2SCAN plus a change ``dF`` given on the
nodes of their kernels (``mgga_kernels.py``):

- exchange, per spin channel on the doubled density ``n = 2 rho_s``:
  ``rho_s eps_x^unif(n) dF_x(u, x3)``, above ``rho_s > 1e-12`` at points whose
  total density is above ``1e-10``;
- correlation, on the total density: ``rho eps_c^PW92(r_s, zeta)
  dF_c(ln r_s, |zeta|, u, x3)`` with ``eps_c`` on libxc's ``LDA_C_PW_MOD``
  parameters, above ``rho > 1e-10``;
- ``u = ln(1 + s)``, ``x3 = (1 - a) / (1 + a)``, and ``a = max(tau - tau_W, 0) /
  (tau_unif d + 1e-3 tau_W)``, r2SCAN's regularized indicator floored at zero,
  with ``d = 1`` for the exchange channel and ``d = d_s(zeta)`` for correlation.

These are the definitions the kernels, and so the fits, were formed with; the
energy reproduces them. The potential differs from the MLXC code's own
evaluator (``spline_xc.py``) at two kinds of point, both on the side of the
limit from nearby densities: at ``zeta = 0`` the derivative of ``|zeta|`` is
zero (equal up and down potentials for a closed shell), and at the indicator's
floor, where a one-orbital channel sits, the derivative is the inward one. The
change is given either as tables on the node grids, interpolated multilinearly
and held constant outside the node box (``dpps_export.py``; the form whose
kinks at every node were reported to stop self-consistent convergence), or as
tensor B-splines (``dpps_iterate.py``; cubic in ``u``, ``x3``, ``ln r_s`` and
linear in ``|zeta|``).

:class:`MLXCFunctional` exposes ``energy_density``, so
:func:`xcquinox.dpps.model.make_eval_xc` and :func:`xcquinox.dpps.model.run_scf`
run it as they run :class:`~xcquinox.dpps.model.DPPSFunctional`; the r2SCAN part
is :func:`xcquinox.dpps.model.r2scan_energy_density`.
"""
from __future__ import annotations

import itertools
import json

import jax
import jax.numpy as jnp
import numpy as np

from xcquinox.dpps import model as _model
from xcquinox.pipeline import parents

#: Exchange nodes: u = ln(1 + s) for s up to 10, and x3.
UX = np.linspace(0.0, np.log(11.0), 97)
AX = np.linspace(-1.0, 1.0, 81)
#: Correlation nodes: ln r_s, |zeta|, u, x3.
LRS = np.linspace(np.log(0.01), np.log(30.0), 22)
ZC = np.linspace(0.0, 1.0, 6)
UC = np.linspace(0.0, np.log(11.0), 49)
AC = np.linspace(-1.0, 1.0, 21)
X_NODES = (UX, AX)
C_NODES = (LRS, ZC, UC, AC)

#: The regularization of the indicator, as in r2SCAN.
ETA = 1e-3
#: Density thresholds of the kernels: each spin channel for exchange, the total for correlation.
X_THRESHOLD = 1e-12
C_THRESHOLD = 1e-10
_CF = (3.0 * np.pi ** 2) ** (1.0 / 3.0)
_C_TAU = 0.3 * (3.0 * np.pi ** 2) ** (2.0 / 3.0)
_CX = -0.75 * (3.0 / np.pi) ** (1.0 / 3.0)


def _clamp(x, lo, hi):
    """x held to [lo, hi], with derivative 1 inside the box (its edges
    included) and 0 outside."""
    return jnp.where(x < lo, lo, jnp.where(x > hi, hi, x))


def _multilinear(table, coords, grids):
    """Multilinear interpolation of ``table`` on the tensor ``grids``, held
    constant outside the node box."""
    hats = []
    for x, g in zip(coords, grids):
        x = _clamp(x, g[0], g[-1])
        i = jnp.clip(jnp.searchsorted(jnp.asarray(g), x) - 1, 0, g.size - 2)
        lo = jnp.asarray(g)[i]
        hats.append((i, (x - lo) / (jnp.asarray(g)[i + 1] - lo)))
    out = 0.0
    for corner in itertools.product((0, 1), repeat=len(grids)):
        idx = tuple(i + c for (i, _), c in zip(hats, corner))
        wgt = 1.0
        for (_, t), c in zip(hats, corner):
            wgt = wgt * (t if c else 1.0 - t)
        out = out + table[idx] * wgt
    return out


def _bspline_basis(x, lo, hi, n, k=3):
    """The ``n`` clamped B-splines of degree ``k`` on ``[lo, hi]`` with
    uniform interior knots, at ``x`` (Cox-de Boor; the last axis indexes the
    basis), held constant outside the box."""
    knots = np.r_[[lo] * k, np.linspace(lo, hi, n - k + 1), [hi] * k]
    t = jnp.asarray(knots)
    # held at the box; the last non-empty interval includes its right end, so
    # x = hi is evaluated in place (no shift into the box, which would make the
    # value step at the edge) and has the inward derivative
    last = jnp.asarray((knots[:-1] < hi) & (knots[1:] == hi))
    x = _clamp(x, lo, hi)[..., None]
    b = ((t[:-1] <= x) & ((x < t[1:]) | (last & (x == hi)))).astype(x.dtype)
    for d in range(1, k + 1):
        dl, dr = t[d:-1] - t[:-d - 1], t[d + 1:] - t[1:-d]
        left = jnp.where(dl > 0, (x - t[:-d - 1]) / jnp.where(dl > 0, dl, 1.0), 0.0) * b[..., :-1]
        right = jnp.where(dr > 0, (t[d + 1:] - x) / jnp.where(dr > 0, dr, 1.0), 0.0) * b[..., 1:]
        b = left + right
    return b


class TabulatedCorrection:
    """``dF_x`` on ``UX x AX`` and ``dF_c`` on ``LRS x ZC x UC x AC``,
    multilinear between nodes, constant outside the node box."""

    def __init__(self, dfx, dfc):
        shape_x = tuple(g.size for g in X_NODES)
        shape_c = tuple(g.size for g in C_NODES)
        dfx, dfc = np.asarray(dfx, dtype=np.float64), np.asarray(dfc, dtype=np.float64)
        if dfx.size != int(np.prod(shape_x)) or dfx.ndim not in (1, 2) or (
                dfx.ndim == 2 and dfx.shape != shape_x):
            raise ValueError(f"dF_x must have {shape_x} node values, got shape {dfx.shape}")
        if dfc.size != int(np.prod(shape_c)) or dfc.ndim not in (1, 4) or (
                dfc.ndim == 4 and dfc.shape != shape_c):
            raise ValueError(f"dF_c must have {shape_c} node values, got shape {dfc.shape}")
        self.dfx = jnp.asarray(dfx.reshape(shape_x))
        self.dfc = jnp.asarray(dfc.reshape(shape_c))

    def fx(self, u, x3):
        return _multilinear(self.dfx, (u, x3), X_NODES)

    def fc(self, lrs, z, u, x3):
        return _multilinear(self.dfc, (lrs, z, u, x3), C_NODES)


class SmoothCorrection:
    """``dF_x(u, x3)`` and ``dF_c(ln r_s, |zeta|, u, x3)`` as tensor B-splines
    with coefficients ``cx (n_u, n_a)`` and ``cc (n_lc, 2, n_uc, n_ac)``;
    ``box`` gives ``(lo, hi, n)`` per axis under the keys ``u``, ``a`` (exchange)
    and ``lc``, ``uc``, ``ac`` (correlation)."""

    def __init__(self, cx, cc, box):
        self.box = {k: (float(v[0]), float(v[1]), int(v[2])) for k, v in box.items()}
        b = self.box
        self.cx = jnp.asarray(np.asarray(cx, dtype=np.float64))
        self.cc = jnp.asarray(np.asarray(cc, dtype=np.float64))
        if self.cx.shape != (b["u"][2], b["a"][2]):
            raise ValueError(f"cx must have shape {(b['u'][2], b['a'][2])}, got {self.cx.shape}")
        if self.cc.shape != (b["lc"][2], 2, b["uc"][2], b["ac"][2]):
            raise ValueError("cc must have shape "
                             f"{(b['lc'][2], 2, b['uc'][2], b['ac'][2])}, got {self.cc.shape}")

    def fx(self, u, x3):
        b = self.box
        return jnp.einsum("...a,...b,ab->...", _bspline_basis(u, *b["u"]),
                          _bspline_basis(x3, *b["a"]), self.cx)

    def fc(self, lrs, z, u, x3):
        b = self.box
        zz = jnp.stack([1.0 - z, z], -1)
        return jnp.einsum("...a,...b,...c,...d,abcd->...", _bspline_basis(lrs, *b["lc"]), zz,
                          _bspline_basis(u, *b["uc"]), _bspline_basis(x3, *b["ac"]), self.cc)


def _root(x):
    """sqrt(x) with a zero derivative at x = 0 (the double where)."""
    pos = x > 0.0
    return jnp.where(pos, jnp.sqrt(jnp.where(pos, x, 1.0)), 0.0)


def _alpha_bar(rho, sigma, tau, d):
    """``max(tau - tau_W, 0) / (tau_unif d + ETA tau_W)``. ``tau >= tau_W``
    holds for every density, and a one-orbital channel has ``tau = tau_W`` up
    to rounding, which puts its points on either side of the floor; the floor
    therefore sets the value only, and the derivative is the inward one (that
    of ``tau - tau_W`` itself), the limit from the densities nearby."""
    tw = sigma / (8.0 * rho)
    excess = tau - tw
    excess = excess + jax.lax.stop_gradient(jnp.where(excess > 0.0, excess, 0.0) - excess)
    return excess / (_C_TAU * rho ** (5.0 / 3.0) * d + ETA * tw)


def _abs_even(z):
    """``|z|`` with the derivative at ``z = 0`` the mean of its one-sided
    ones, zero: an even function of the polarization then gives a closed
    shell equal up and down potentials."""
    return jnp.where(z == 0.0, 0.0, jnp.abs(z))


def _x3(a):
    return (1.0 - a) / (1.0 + a)


def correction_energy_density(corr, rho_a, rho_b, sigma_aa, sigma_ab, sigma_bb, tau_a, tau_b):
    """The energy per unit volume of the change ``dF`` alone, at one point."""
    e = 0.0
    kept = rho_a + rho_b > C_THRESHOLD    # the kernels drop such points from both parts
    for r, sg, t in ((rho_a, sigma_aa, tau_a), (rho_b, sigma_bb, tau_b)):
        mask = (r > X_THRESHOLD) & kept
        r_ = jnp.where(mask, r, 1.0)
        n, s2, t2 = 2.0 * r_, 4.0 * jnp.where(mask, sg, 0.0), 2.0 * jnp.where(mask, t, 0.0)
        s = _root(s2) / (2.0 * _CF * n ** (4.0 / 3.0))
        dfx = corr.fx(jnp.log1p(s), _x3(_alpha_bar(n, s2, t2, 1.0)))
        e = e + jnp.where(mask, r_ * _CX * n ** (1.0 / 3.0) * dfx, 0.0)
    rho = rho_a + rho_b
    mask = rho > C_THRESHOLD
    ra = jnp.where(mask, rho_a, 0.5)
    rb = jnp.where(mask, rho_b, 0.5)
    rho_ = ra + rb
    sig = jnp.where(mask, sigma_aa + 2.0 * sigma_ab + sigma_bb, 0.0)
    tau = jnp.where(mask, tau_a + tau_b, 0.0)
    zeta = (ra - rb) / rho_
    zeta = jnp.where(zeta > 1.0, 1.0, jnp.where(zeta < -1.0, -1.0, zeta))
    d_s = 0.5 * ((1.0 + zeta) ** (5.0 / 3.0) + (1.0 - zeta) ** (5.0 / 3.0))
    s = _root(sig) / (2.0 * _CF * rho_ ** (4.0 / 3.0))
    rs = (3.0 / (4.0 * np.pi * rho_)) ** (1.0 / 3.0)
    eps = parents._pw92_mod_eps(rs, zeta, 2.0 * ra / rho_, 2.0 * rb / rho_)
    dfc = corr.fc(jnp.log(rs), _abs_even(zeta), jnp.log1p(s), _x3(_alpha_bar(rho_, sig, tau, d_s)))
    return e + jnp.where(mask, rho_ * eps * dfc, 0.0)


class MLXCFunctional:
    """r2SCAN plus an MLXC change ``dF`` (a :class:`TabulatedCorrection` or a
    :class:`SmoothCorrection`)."""

    def __init__(self, correction):
        self.correction = correction

    def energy_density(self, rho_a, rho_b, sigma_aa, sigma_ab, sigma_bb, tau_a, tau_b):
        args = (rho_a, rho_b, sigma_aa, sigma_ab, sigma_bb, tau_a, tau_b)
        return (_model.r2scan_energy_density(*args)
                + correction_energy_density(self.correction, *args))


def load_mlxc(path) -> MLXCFunctional:
    """An MLXC functional file: node tables ``dFx``, ``dFc``
    (``dpps_export.py``) or B-spline coefficients ``cx``, ``cc`` with ``box``
    (``dpps_iterate.py``)."""
    with np.load(path, allow_pickle=False) as f:
        if "cx" in f.files:
            return MLXCFunctional(SmoothCorrection(f["cx"], f["cc"], json.loads(str(f["box"]))))
        return MLXCFunctional(TabulatedCorrection(f["dFx"], f["dFc"]))
