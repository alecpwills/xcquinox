"""Design-matrix rows of the DPPS fit: the data projected onto parameter space.

With the functional linear in its mesh values ``theta``, the energy of system
``n`` is ``E^n = E^n_fixed + row^n . theta`` with ``row^n_k = int e^n(r)
phi_k(x(r)) d^3r`` (Fritz, Fernandez-Serra, and Soler, J. Chem. Phys. 144,
224101 (2016), Eqs. 5 and 15): ``e = rho`` for the paper's parameterization of
the energy per electron, ``e = rho eps_unif`` for a correction to an
enhancement factor. Reaction energies use the same rows combined with their
stoichiometric coefficients, and the fit target at first order in the change
of the functional is Eq. 4.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import numpy as np


def design_row(weights, energy_weight, basis_values, chunk: int | None = None) -> np.ndarray:
    """``row_k = sum_g w_g e_g phi_k(r_g)`` for one system.

    ``weights`` and ``energy_weight`` are per grid point. ``basis_values`` is
    either the ``(n_grid, n_params)`` array of the basis on the grid or a
    callable ``(start, stop) -> values`` of the grid points ``start:stop``;
    with ``chunk`` the grid is taken ``chunk`` points at a time, so with the
    callable form the whole basis array is never held at once."""
    we = (np.asarray(weights, dtype=np.float64)
          * np.asarray(energy_weight, dtype=np.float64)).reshape(-1)
    n_grid = we.shape[0]
    if n_grid == 0:
        raise ValueError("design_row needs at least one grid point")
    step = n_grid if chunk is None else int(chunk)
    if step <= 0:
        raise ValueError(f"chunk must be positive, got {chunk}")
    fetch: Callable = (basis_values if callable(basis_values)
                       else (lambda a, b: np.asarray(basis_values)[a:b]))
    row = None
    for start in range(0, n_grid, step):
        stop = min(start + step, n_grid)
        part = we[start:stop] @ np.asarray(fetch(start, stop), dtype=np.float64)
        row = part if row is None else row + part
    return row


def reaction_rows(system_rows: Mapping[str, np.ndarray],
                  reactions: Sequence[Mapping[str, float]]) -> np.ndarray:
    """``(n_reactions, n_params)``: each reaction's row as the sum of its
    systems' rows times their stoichiometric coefficients (products positive,
    reactants negative, as the reference reaction energy is signed)."""
    if not system_rows:
        raise ValueError("reaction_rows needs at least one system row")
    n_par = {np.asarray(row).shape for row in system_rows.values()}
    if len(n_par) != 1 or len(next(iter(n_par))) != 1:
        raise ValueError(f"system rows must be vectors of one length, got shapes {n_par}")
    n_par = next(iter(n_par))[0]
    out = np.zeros((len(reactions), n_par))
    for k, reaction in enumerate(reactions):
        if not reaction:
            raise ValueError(f"reaction {k} has no systems")
        missing = [name for name in reaction if name not in system_rows]
        if missing:
            raise KeyError(f"reaction {k} refers to systems without a row: {missing}")
        for name, c in reaction.items():
            out[k] += float(c) * np.asarray(system_rows[name], dtype=np.float64)
    return out


def first_order_target(e_ref, e_tot0, row, theta0):
    """Eq. 4: ``E_ref - E^0_tot + E^0_xc``, with ``E^0_xc`` the parameterized
    part of the starting functional's energy, ``row . theta0``. ``theta0`` is
    the mesh values of the functional whose self-consistent density and total
    energy ``E^0_tot`` were computed, which need not be the prior's centre.
    Fitting ``row . theta`` to the target changes the total energy to first
    order in ``theta - theta0`` (the density held at the starting
    functional's)."""
    return (np.asarray(e_ref, dtype=np.float64) - np.asarray(e_tot0, dtype=np.float64)
            + np.asarray(row, dtype=np.float64) @ np.asarray(theta0, dtype=np.float64))
