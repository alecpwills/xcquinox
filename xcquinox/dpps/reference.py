"""r2SCAN reference data for DPPS fits: one self-consistent calculation per
system, stored as the grid quantities every design row and coverage map is
built from.

For each system the SCF runs through
:func:`xcquinox.pipeline.external_refs.run_scf_with_cache` (cached, tiered
convergence, the orientation lock for degenerate open-shell atoms, pinned
quadrature). The output ``<out_dir>/<name>.npz`` then holds, on the SCF's own
grid and in float32, the quadrature weights, the spin densities, the gradient
invariants ``sigma_aa``, ``sigma_ab``, ``sigma_bb`` and the kinetic-energy
densities ``tau_s = (1/2) sum_i |grad phi_is|^2``, together with the energies in
float64:

- ``e_tot``: the total energy at the converged density with the plain core
  Hamiltonian, i.e. without the orientation lock's bias;
- ``e_tot_scf``: the SCF's own total energy (with the bias when locked);
- ``lock_energy``: ``tr(dm bias)``, so ``e_tot_scf - e_tot = lock_energy``;
- ``e_xc``: the exchange-correlation energy on the stored grid;
- ``n_electrons_grid``: ``sum_g w_g (rho_a + rho_b)``, accumulated in float64.

The density matrix is not repeated here: it stays in the SCF cache. A record
is reused only when its stamped identity (basis, functional, grid level, lock
strength, charge, spin) is the requested one; a different identity raises
rather than mixing levels in one output directory. An unreadable record (an
interrupted write) is recomputed.

Command line (one task of an array job; task ``i`` of ``T`` takes items
``i, i + T, ...`` of the list of atoms followed by molecules, so ``T`` fixes
the partition and a resubmission of task ``i`` with the same ``T`` redoes
exactly its systems)::

    python -m xcquinox.dpps.reference --zip <msr-acc_tae25_train.zip> --which train \\
        --subset 5000 --seed 0 --task 3 --n-tasks <N> --out <dir> --cache <dir>
"""
from __future__ import annotations

import argparse
import os
import tempfile
import time
from pathlib import Path

import numpy as np

#: Grid points per block when the densities are evaluated.
_BLOCK = 8192
_ARRAY_KEYS = ("weights", "rho_a", "rho_b", "sigma_aa", "sigma_ab", "sigma_bb",
               "tau_a", "tau_b")
_SCALAR_KEYS = ("e_tot", "e_tot_scf", "lock_energy", "e_xc", "n_electrons_grid")


def grid_arrays(mol, dm, coords, weights) -> dict:
    """Per grid point, in float32: ``weights``, ``rho_a``, ``rho_b``,
    ``sigma_aa``, ``sigma_ab``, ``sigma_bb``, ``tau_a``, ``tau_b``; and
    ``n_electrons_grid``, the float64 quadrature of ``rho_a + rho_b``. ``dm`` is a
    restricted ``(n, n)`` total density matrix (split equally between the
    spins) or an unrestricted ``(2, n, n)`` pair."""
    from pyscf.dft import numint

    dm = np.asarray(dm, dtype=np.float64)
    dms = (0.5 * dm, 0.5 * dm) if dm.ndim == 2 else (dm[0], dm[1])
    coords = np.asarray(coords, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    out = {k: np.empty(coords.shape[0], dtype=np.float32) for k in _ARRAY_KEYS}
    out["weights"][:] = weights
    n_grid = 0.0
    for start in range(0, coords.shape[0], _BLOCK):
        stop = min(start + _BLOCK, coords.shape[0])
        ao = numint.eval_ao(mol, coords[start:stop], deriv=1)
        ra = numint.eval_rho(mol, ao, dms[0], xctype="MGGA", with_lapl=False)
        rb = numint.eval_rho(mol, ao, dms[1], xctype="MGGA", with_lapl=False)
        out["rho_a"][start:stop] = ra[0]
        out["rho_b"][start:stop] = rb[0]
        out["sigma_aa"][start:stop] = np.einsum("xg,xg->g", ra[1:4], ra[1:4])
        out["sigma_ab"][start:stop] = np.einsum("xg,xg->g", ra[1:4], rb[1:4])
        out["sigma_bb"][start:stop] = np.einsum("xg,xg->g", rb[1:4], rb[1:4])
        out["tau_a"][start:stop] = ra[4]
        out["tau_b"][start:stop] = rb[4]
        n_grid += float(weights[start:stop] @ (ra[0] + rb[0]))
    out["n_electrons_grid"] = np.float64(n_grid)
    return out


def _molecule(atoms, charge, spin, basis):
    from pyscf import gto
    from xcquinox.pipeline.config import mole_ecp
    lines = [(s, tuple(p)) for s, p in zip(atoms.get_chemical_symbols(), atoms.get_positions())]
    return gto.M(atom=lines, basis=basis, charge=charge, spin=spin, unit="angstrom",
                 verbose=0, ecp=mole_ecp(basis, lines))


_IDENTITY_KEYS = ("basis", "xc", "grid_level", "orientation_lock_strength", "charge", "spin")


def _complete(path: Path) -> bool:
    """True for a readable record holding every array and energy; an
    unreadable file (a truncated or empty write) is not a record."""
    if not path.is_file():
        return False
    try:
        with np.load(path, allow_pickle=False) as z:
            return all(k in z.files for k in _ARRAY_KEYS + _SCALAR_KEYS + _IDENTITY_KEYS)
    except Exception:
        return False


def _check_identity(path: Path, identity: dict) -> None:
    with np.load(path, allow_pickle=False) as z:
        held = {k: z[k].item() for k in _IDENTITY_KEYS}
    if held != identity:
        raise ValueError(f"{path} holds a record of {held}, not the requested {identity}")


def _write_atomically(path: Path, record: dict) -> None:
    """Write to a hidden temporary file in the same directory (``*.npz``
    globs do not see it), fsync it, give it the umask's mode, rename it into
    place, and fsync the directory."""
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.stem}.",
                               suffix=".part")
    try:
        with os.fdopen(fd, "wb") as fh:
            np.savez_compressed(fh, **record)
            fh.flush()
            os.fsync(fh.fileno())
        mask = os.umask(0)
        os.umask(mask)
        os.chmod(tmp, 0o666 & ~mask)
        os.replace(tmp, path)
        dfd = os.open(str(path.parent), os.O_RDONLY)
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def run_reference(name, atoms, charge, spin, out_dir, cache_dir, *, basis="def2-qzvp",
                  grid_level=3, orientation_lock_strength=0.0, xc="r2scan") -> Path:
    """One system's reference record (module docstring); an existing complete
    record is returned untouched."""
    from pyscf import dft
    from xcquinox.pipeline.external_refs import SpeciesEntry, run_scf_with_cache
    from xcquinox.pipeline.orientation_lock import orientation_lock_bias

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.npz"
    identity = {"basis": str(basis), "xc": str(xc), "grid_level": int(grid_level),
                "orientation_lock_strength": float(orientation_lock_strength),
                "charge": int(charge), "spin": int(spin)}
    if _complete(path):
        _check_identity(path, identity)
        return path
    payload = run_scf_with_cache(SpeciesEntry(name, int(charge), int(spin), "tae25"), atoms,
                                 cache_dir=cache_dir, basis=basis, grid_level=grid_level,
                                 orientation_lock_strength=orientation_lock_strength, xc=xc)
    mol = _molecule(atoms, int(charge), int(spin), basis)
    dm = np.asarray(payload["dm"])
    coords = np.asarray(payload["grid_coords"])
    weights = np.asarray(payload["grid_weights"])

    mf = dft.UKS(mol) if payload["spin_unrestricted"] else dft.RKS(mol)
    mf.xc = xc
    mf.grids.level = grid_level
    mf.grids.coords = coords
    mf.grids.weights = weights
    mf.grids.non0tab = None
    veff = mf.get_veff(mol, dm)
    e_tot = float(mf.energy_tot(dm=dm, h1e=mf.get_hcore(), vhf=veff))
    dm_total = dm if dm.ndim == 2 else dm[0] + dm[1]
    lock_energy = (float(np.einsum("ij,ji->", dm_total,
                                   orientation_lock_bias(mol, orientation_lock_strength)))
                   if orientation_lock_strength else 0.0)

    record = grid_arrays(mol, dm, coords, weights)
    record.update(
        e_tot=np.float64(e_tot), e_tot_scf=np.float64(payload["e_tot"]),
        lock_energy=np.float64(lock_energy), e_xc=np.float64(veff.exc),
        name=np.str_(name), xc=np.str_(identity["xc"]), basis=np.str_(identity["basis"]),
        grid_level=np.int64(identity["grid_level"]), charge=np.int64(identity["charge"]),
        spin=np.int64(identity["spin"]),
        orientation_lock_strength=np.float64(identity["orientation_lock_strength"]),
        n_electrons=np.int64(mol.nelectron))
    _write_atomically(path, record)
    return path


def _items(args):
    """Atoms (locked) then molecules (unlocked), in a fixed order."""
    from ase import Atoms
    from xcquinox.pipeline import tae25

    tae25.verify_zip(args.zip, args.which)
    records = tae25.read_tae25(args.zip)
    if args.subset:
        records = tae25.stratified_subset(records, args.subset, args.seed)
    elements = sorted({s for r in records for s in r.symbols},
                      key=lambda s: list(tae25.ATOM_MULTIPLICITY).index(s))
    items = [(f"atom_{el}", Atoms(el, positions=[(0.0, 0.0, 0.0)]), 0,
              tae25.ATOM_MULTIPLICITY[el] - 1, args.lock) for el in elements]
    items += [(f"tae25_{r.key}", r.atoms_angstrom(), r.charge, r.spin, 0.0) for r in records]
    return items


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="r2SCAN reference records for TAE25.")
    ap.add_argument("--zip", required=True)
    ap.add_argument("--which", required=True, choices=("all", "train", "valid"))
    ap.add_argument("--subset", type=int, default=0, help="stratified subset size; 0 = all")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--task", type=int, default=0)
    ap.add_argument("--n-tasks", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--basis", default="def2-qzvp")
    ap.add_argument("--grid-level", type=int, default=3)
    ap.add_argument("--lock", type=float, default=3.0e-5,
                    help="orientation-lock strength for the atoms")
    ap.add_argument("--xc", default="r2scan")
    args = ap.parse_args(argv)
    if not 0 <= args.task < args.n_tasks:
        ap.error(f"--task must be in [0, {args.n_tasks})")
    mine = _items(args)[args.task::args.n_tasks]
    print(f"[tae25-ref] task {args.task}/{args.n_tasks}: {len(mine)} systems", flush=True)
    failures = 0
    for k, (name, atoms, charge, spin, lock) in enumerate(mine):
        t0 = time.time()
        try:
            run_reference(name, atoms, charge, spin, args.out, args.cache, basis=args.basis,
                          grid_level=args.grid_level, orientation_lock_strength=lock,
                          xc=args.xc)
            status = "ok"
        except Exception as exc:          # one system's failure must not stop the task
            failures += 1
            status = f"FAILED {type(exc).__name__}: {exc}"
        print(f"[tae25-ref] {k + 1}/{len(mine)} {name} {time.time() - t0:.1f}s {status}",
              flush=True)
    print(f"[tae25-ref] DONE task {args.task}: {len(mine) - failures} ok, {failures} failed",
          flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
