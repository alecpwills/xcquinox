"""CCSD(T) reference records of the registry proton-transfer notebooks, one
child process per system.

:func:`ccsd_t_relaxed` is the solve; :func:`compute` makes the record of one
system in the calling process; :func:`run_references` hands the systems to
children, each pinned to a share of the cores and admitted by the memory it
needs (:func:`memory_need_mb`). A record is written whole or not at all, and
a system whose record exists is not computed again. After a child fails no
further one starts, except that a child the kernel killed while others ran
beside it runs once more, alone. The scratch of a run sits in a directory of
its own behind a lock, so that two runs on one work root leave each other
alone.
"""
from __future__ import annotations

import fcntl
import math
import os
import pickle
import queue
import shutil
import signal
import sys
import tempfile
import threading
import time
import traceback

import numpy as np
from pyscf import cc, gto
from pyscf.cc import ccsd_t_lambda, ccsd_t_rdm, uccsd_t_lambda, uccsd_t_rdm

import xcquinox.pipeline as pipeline
from xcquinox.pipeline.external_refs import (
    _build_hf_meanfield, _converge_scf_tiered, _fsync_dir, _fsync_file,
    _require_electron_count, _t1_diagnostic)
from xcquinox.pipeline.orientation_lock import orientation_lock_bias
from xcquinox.pipeline.parallel import pyscf_pool_threads

import registry_pt_prongs as rpp

#: the child's exit code for a validation species demoted to energy-only
DEMOTED = 3

#: the thread pools a child is given, one thread per core of its share
_THREAD_VARIABLES = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")

#: a child that could not be started or run, as ``run_child`` reports one
_NOT_RUN = -1000

#: the directory, under the scratch base, that this module owns and sweeps
_ROOT_NAME = "registry_pt_refs"

#: the arrays of one block of the open-shell (T) modules that can be alive at
#: a statement: the five the aaa block holds, and two of a chained sum
_OPEN_SHELL_ARRAYS = 7

#: the grid projection at the end of :func:`compute`, outside every PySCF
#: budget: its peak in MB is this base plus this much per basis function. It
#: measured 234 MB at import and 6.6 to 11.3 MB per basis function on the
#: five largest validation species, 900 to 2,246 MB in all.
_PROBE_BASE_MB = 240
_PROBE_PER_AO_MB = 12

#: what a child's exit code is when the kernel killed it
_KILLED = -signal.SIGKILL


def ccsd_t_relaxed(mol, tag, orientation_lock):
    """Converged canonical (locked) HF -> CCSD/UCCSD -> the (T)-lambda
    equations -> the (T)-lambda CCSD(T) 1-RDM, orbital-unrelaxed (pyscf's
    opt-in ccsd_t_lambda / ccsd_t_rdm modules; with_mf, so the HF occupancy
    is included; the UHF variant returns the spin pair). The orientation
    lock biases the HF core
    exactly as the package's own CCSD reference generation does, so the
    reference and the functional's SCF lock the same degenerate component.

    Returns (dm_relaxed, dm_total, dm_ccsd_total, E_ccsd_t, t1): dm_relaxed
    keeps the shape the record's dm_pbe carries (the per-spin pair for open
    shells -- data.py refuses a dm_target of any other shape), and the grid
    projection below contracts the spin-summed dm_total.
    """
    # the package's own reference path: tiered HF convergence (plain DIIS
    # -> SOSCF/newton -> ...) with the orientation lock applied
    # idempotently on every tier, so the reference and the functional's
    # SCF lock the same degenerate component
    _is_uhf = mol.spin != 0
    _locked = None
    if orientation_lock:
        _bare = _build_hf_meanfield(mol, _is_uhf)
        _locked = (np.asarray(_bare.get_hcore())
                   + orientation_lock_bias(mol, orientation_lock))
    mf_hf = _converge_scf_tiered(
        lambda: _build_hf_meanfield(mol, _is_uhf),
        dm0=None, is_uks=_is_uhf, locked_hcore=_locked)
    assert mf_hf.converged, tag
    mycc = cc.UCCSD(mf_hf) if mol.spin else cc.CCSD(mf_hf)
    mycc.kernel()
    if not mycc.converged:
        # a stalled amplitude iteration (measured on the RKT11 triplet TS:
        # a tight limit cycle at fixed e_corr that the plain restart, damped
        # amplitudes and a looser tolerance all fail to break) -- a FRESH
        # solve with a wide DIIS space from the MP2 start escapes it; a
        # restart from the stalled amplitudes does not, even under the
        # wide DIIS (measured, smoke run 4)
        mycc = cc.UCCSD(mf_hf) if mol.spin else cc.CCSD(mf_hf)
        mycc.diis_space = 20
        mycc.max_cycle = 300
        mycc.kernel()
    assert mycc.converged, tag
    eris = mycc.ao2mo()
    _lam = uccsd_t_lambda if mol.spin else ccsd_t_lambda
    _rdm = uccsd_t_rdm if mol.spin else ccsd_t_rdm
    # The (T)-lambda solve reads its DIIS space off the CC object, so it is
    # set explicitly here. At pyscf's default space of 6 the iteration crawls
    # or stalls on open-shell points (measured at def2-svp: cation_pt 462
    # cycles; RKT11 not converged in 2000), while a space of 20 converges
    # every measured species in <= 72 cycles (cation_pt 28, RKT11 36, n2ohts
    # 30, hf2ts 72). Where both spaces converge, the (T)-lambda 1-RDMs agree to
    # within 6e-8 (hf2ts 7e-9, n2ohts 1e-8, cation_pt 5e-8). RKT11 previously
    # converged only because the CCSD restart above builds a fresh object
    # with the wide space. max_cycle 300 remains the bound.
    mycc.diis_space = 20
    conv, l1, l2 = _lam.kernel(mycc, eris, mycc.t1, mycc.t2,
                                max_cycle=300)
    assert conv, (tag, "the (T)-lambda solve did not converge")
    dm_t = np.asarray(_rdm.make_rdm1(mycc, mycc.t1, mycc.t2, l1, l2,
                                     eris, ao_repr=True))
    # AO representation throughout: every consumer contracts the DM against
    # AO products, and pyscf's make_rdm1 defaults to MO space --
    # shape-compatible garbage in those contractions (external_refs.py makes
    # the same call, with the same electron-count refusal used below).
    dm_ccsd = np.asarray(mycc.make_rdm1(ao_repr=True))
    if mol.spin:
        dm_store, dm_total = dm_t, dm_t[0] + dm_t[1]
        dm_ccsd_total = dm_ccsd[0] + dm_ccsd[1]
    else:
        dm_store, dm_total, dm_ccsd_total = dm_t, dm_t, dm_ccsd
    E_ccsd_t = float(mf_hf.e_tot + mycc.e_corr + mycc.ccsd_t())
    # the package's T1 diagnostic (Lee-Taylor; for UCCSD the spin-orbital
    # norm normalized to the restricted value at closed shell)
    return dm_store, dm_total, dm_ccsd_total, E_ccsd_t, _t1_diagnostic(mycc)


# ---------------------------------------------------------------------------
# Jobs: one system stated in plain values, pickled for its child
# ---------------------------------------------------------------------------


def _job(kind, name, spec, path, *, basis, orientation_lock, grid_level=None):
    """A system as its cell states it. ``grid_level`` marks the kinds whose
    record carries a density on the notebook's quadrature."""
    job = {
        "kind": kind, "name": name, "atom": spec.atom, "charge": spec.charge,
        "spin": spec.spin, "basis": basis, "orientation_lock": orientation_lock,
        "out": os.path.abspath(path),
    }
    if grid_level is not None:
        job["grid_level"] = grid_level
        job["atom_composition"] = spec.atom_composition
    return job


def corpus_job(spec, path, *, basis, grid_level, orientation_lock,
               energy_reference=None):
    """One corpus species: its (T)-lambda density on the notebook's
    quadrature, with ``energy_reference`` (a literature energy) recorded in
    place of the computed one where the cell gives it."""
    job = _job("corpus", spec.name, spec, path, basis=basis,
               orientation_lock=orientation_lock, grid_level=grid_level)
    job["energy_reference"] = (None if energy_reference is None
                               else float(energy_reference))
    return job


def path_point_job(spec, path, *, basis, orientation_lock):
    """One proton-transfer path point: its frozen (T)-lambda density and
    energy."""
    return _job("path_point", spec.name, spec, path, basis=basis,
                orientation_lock=orientation_lock)


def validation_job(name, spec, path, *, basis, grid_level, orientation_lock):
    """One validation species, under its qualified manifest name."""
    return _job("validation", name, spec, path, basis=basis,
                orientation_lock=orientation_lock, grid_level=grid_level)


# ---------------------------------------------------------------------------
# Records: whole or absent
# ---------------------------------------------------------------------------


def _unlink(path):
    try:
        os.unlink(path)
    except OSError:
        pass


def write_record(path, **arrays):
    """Write one npz record so that the file at ``path`` is whole or absent:
    the archive is written to a temporary file beside it (named after the
    record, with a leading dot and the suffix ``.part``, so that no reader
    of ``*.npz`` sees it), synced, moved into place, and the directory
    synced. The temporary file is removed when any step fails."""
    path = os.path.abspath(path)
    parent = os.path.dirname(path)
    os.makedirs(parent, exist_ok=True)
    handle, temporary = tempfile.mkstemp(
        dir=parent, prefix="." + os.path.basename(path) + ".", suffix=".part")
    try:
        with os.fdopen(handle, "wb") as stream:
            np.savez(stream, **arrays)
        _fsync_file(temporary)
        os.replace(temporary, path)
    except BaseException:
        _unlink(temporary)
        raise
    _fsync_dir(parent)


def energy_only_record(path, value):
    """The record of an energy-only species: the literature energy alone."""
    write_record(path, E_ref_literature=float(value))


# ---------------------------------------------------------------------------
# One reference in the calling process (the child's body)
# ---------------------------------------------------------------------------


def compute(job):
    """Make the record of one system. Returns 0, or :data:`DEMOTED` when the
    solve of a validation species raised AssertionError; every other failure
    raises. The summary line is printed last, so that it ends the child's
    log."""
    mol = gto.M(atom=job["atom"], basis=job["basis"], charge=job["charge"],
                spin=job["spin"], verbose=0)
    kind, name, out = job["kind"], job["name"], job["out"]
    if kind == "validation":
        # A species whose (T)-lambda solve does not converge at this footing
        # (observed: the quartet TS RKT17 at def2-svp) is DEMOTED to
        # energy-only validation: no density npz is written, the metric's
        # density term averages over the reference-carrying species, and the
        # coverage counts state the demotion. No npz means the next run
        # retries -- a larger footing may converge where this one stalls. The
        # corpus keeps the strict rule: its species are all measured to
        # converge under the escalation, and a failure there fails the run.
        # The checks after the solve are outside this try: a failed check is
        # an error, not a demotion.
        try:
            dm_store, dm_total, _dm_ccsd_total, E_ccsd_t, _t1 = ccsd_t_relaxed(
                mol, name, job["orientation_lock"])
        except AssertionError as _exc:
            # the line that raised tells an unconverged SCF from an
            # unconverged CCSD or (T)-lambda solve, whose bare assertion
            # carries the tag alone
            _where = traceback.extract_tb(_exc.__traceback__)[-1]
            _what = f"`{_where.line.strip()}` in " if _where.line else "an assertion in "
            print(f"val ref DEMOTED to energy-only ({name}): {_exc} "
                  f"(at {_what}{_where.name})", flush=True)
            return DEMOTED
    else:
        dm_store, dm_total, _dm_ccsd_total, E_ccsd_t, _t1 = ccsd_t_relaxed(
            mol, name, job["orientation_lock"])
    # the exact trace check: it catches a basis mix-up
    _require_electron_count(dm_store, mol, out)
    if kind == "path_point":
        # per-spin pair for the UKS cation points (the UHF (T)-RDM returns
        # the pair); the patch helper indexes exactly these shapes, and the
        # electron-count refusal above rules out a basis mix-up
        write_record(
            out,
            E_ccsd_t=np.asarray(E_ccsd_t),
            dm=dm_store,
            is_unrestricted=np.asarray(mol.spin != 0),
            t1_diagnostic=np.asarray(_t1),
            ref_density_method="ccsd(t)",
            orientation_lock_strength=job["orientation_lock"])
        print(f"  {name:<14} E_ccsd(T) = {E_ccsd_t:.6f} Ha  "
              f"({'UKS' if mol.spin else 'RKS'})", flush=True)
        return 0
    # the (T)-vs-CCSD density delta: small and nonzero on every correlated
    # species (the mutation killer for a driver that silently returns the
    # CCSD density). One-electron species (H) are the physical exception --
    # CCSD is already exact there, the (T) correction vanishes and the delta
    # is exactly zero, recorded rather than asserted. The corpus asserts it;
    # a validation species is recorded as the cell recorded it.
    _delta = float(np.max(np.abs(dm_total - _dm_ccsd_total)))
    if kind == "corpus" and mol.nelectron > 1:
        assert _delta > 0.0, (name, _delta)
    # grid projection on the record's own quadrature: two independent grid
    # builds disagree at the same level (pyscf prunes during kernel(); the
    # package pins its own pruning/cutoffs), so the projection consumes a
    # probe record's ao_grid/grid_weights rather than a hand-built grid
    _probe = pipeline.precompute_fixed_density_data(
        pipeline.MoleculeSpec(
            name=f"{name}_probe", atom=job["atom"], basis=job["basis"],
            charge=job["charge"], spin=job["spin"],
            atom_composition=job["atom_composition"],
            grid_level=job["grid_level"]),
        orientation_lock_strength=job["orientation_lock"])
    _ao = np.asarray(_probe["ao_grid"])
    _w = np.asarray(_probe["grid_weights"])
    _rho = np.einsum("ij,pi,pj->p", dm_total, _ao, _ao)
    # the projected density integrates to the electron count on this
    # quadrature (loose 1%: grid level 1); the exact trace check above
    # catches a basis mix-up, this one catches a projection slip
    assert abs(float(np.dot(_rho, _w))
               - mol.nelectron) / mol.nelectron < 0.01, name
    if job.get("energy_reference") is None:
        _e_ref = float(E_ccsd_t)
    else:
        _e_ref = float(job["energy_reference"])
    write_record(
        out,
        dm_target=dm_store,
        rho_ref_grid=_rho,
        ref_density_method="ccsd(t)",
        E_ref_literature=_e_ref,
        grid_level_used=job["grid_level"],
        basis_used=job["basis"],
        grid_weights=_w,
        t1_diagnostic=_t1,
        ccsd_converged=True,
        density_fit_used=False,
        orientation_lock_strength=job["orientation_lock"])
    if kind == "corpus":
        print(f"  {name:<7} E_ccsd(T) = {E_ccsd_t:.6f} Ha  "
              f"(T)-delta = {_delta:.2e}  t1 = {_t1:.3f}", flush=True)
    else:
        print(f"  {name}: E_ccsd(T) = {E_ccsd_t:.6f} Ha  t1 = {_t1:.3f}",
              flush=True)
    return 0


# ---------------------------------------------------------------------------
# The scratch of a run: a directory of its own behind a lock
# ---------------------------------------------------------------------------


def _scratch_root(tmp_root, log_dir):
    """The directory this module owns and sweeps: under ``tmp_root`` if it is
    given, else under the environment's ``PYSCF_TMPDIR``, else under
    ``log_dir/pyscf_tmp``."""
    base = (tmp_root or os.environ.get("PYSCF_TMPDIR")
            or os.path.join(log_dir, "pyscf_tmp"))
    return os.path.join(base, _ROOT_NAME)


def _same_file(handle, path):
    """Whether the open file is still the file at ``path``."""
    try:
        held, there = os.fstat(handle.fileno()), os.stat(path)
    except OSError:
        return False
    return (held.st_dev, held.st_ino) == (there.st_dev, there.st_ino)


def _lock_file(entry):
    """Whether ``entry`` is the name of a lock file: final (``run-<id>.lock``)
    or starting (``.run-<id>.starting``, made before the run directory
    exists, so it never has one). Nothing else written into the directory
    is a lock file."""
    for prefix, suffix in (("run-", ".lock"), (".run-", ".starting")):
        if (entry.startswith(prefix) and entry.endswith(suffix)
                and len(entry) > len(prefix) + len(suffix)):
            return True
    return False


def _sweep(root):
    """Remove the directory and the lock file of every run whose lock is
    free (that run has ended or was killed); a lock still held is left
    alone. Returns how many runs were removed."""
    removed = 0
    try:
        entries = sorted(os.listdir(root))
    except OSError:
        return 0
    for entry in entries:
        if not _lock_file(entry):
            continue
        lock_path = os.path.join(root, entry)
        try:
            # never made here: a file gone since the listing is no run
            handle = open(lock_path, "r+")
        except OSError:
            continue
        try:
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                continue
            # the file that was locked is still the one at this path: a
            # name is never used twice, and a stale descriptor must not
            # reach a run that holds the name now
            if not _same_file(handle, lock_path):
                continue
            # the run directory belongs to a final lock file alone
            run = os.path.join(root, entry[:-len(".lock")])
            if entry.endswith(".lock") and os.path.isdir(run):
                try:
                    shutil.rmtree(run)
                except OSError:
                    continue        # left for the next sweep, with its lock
            _unlink(lock_path)
            removed += 1
        finally:
            handle.close()
    return removed


def _open_run(root):
    """The directory of this run under ``root``, the path of its lock file,
    and the open handle that holds the lock. The lock file is created under
    a temporary name, locked, and renamed into place; the run directory is
    made only once its lock is held. A sweep of another process that takes
    the file before it is locked only makes the run begin again."""
    os.makedirs(root, exist_ok=True)
    while True:
        descriptor, starting = tempfile.mkstemp(
            prefix=".run-", suffix=".starting", dir=root)
        run = os.path.basename(starting)[1:-len(".starting")]
        lock_path = os.path.join(root, f"{run}.lock")
        handle = os.fdopen(descriptor, "r")
        try:
            try:
                fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                # a sweep of another process holds the new file at this moment
                handle.close()
                continue
            if not _same_file(handle, starting):
                # a sweep of another process has taken the new file
                handle.close()
                continue
            os.rename(starting, lock_path)
            os.mkdir(os.path.join(root, run), 0o700)
        except BaseException:
            # both names go while the lock is held, if it was ever taken
            _unlink(starting)
            _unlink(lock_path)
            handle.close()
            raise
        return os.path.join(root, run), lock_path, handle


def _close_run(run_dir, lock_path, handle, desc, say):
    """End a run: its directory goes first, and its lock file goes only once
    the directory is gone; a directory that cannot be removed keeps its lock
    file, free, for the next sweep, and says so. A second call on one run
    finds the directory gone and only releases the lock."""
    try:
        if os.path.isdir(run_dir):
            shutil.rmtree(run_dir, ignore_errors=True)
            if os.path.isdir(run_dir):
                _say(say, f"{desc}: the scratch directory of this run could not "
                          f"be removed; the next run removes it")
            else:
                _unlink(lock_path)
    finally:
        handle.close()


# ---------------------------------------------------------------------------
# The memory a child needs
# ---------------------------------------------------------------------------


def _read_text(path):
    """The text of a file, or None when it cannot be read."""
    try:
        with open(path) as handle:
            return handle.read()
    except OSError:
        return None


def _open_shell_bound_mb(nocca, noccb, nvira, nvirb):
    """The memory the open-shell (T) intermediates of PySCF rise by, in MB:
    eight bytes times the largest number of elements that can be alive at the
    worst statement of a block. ``uccsd_t_lambda.make_intermediates`` and
    ``uccsd_t_rdm._gamma1_intermediates`` hold whole arrays and read no
    budget. With aaa = nocca**3 * nvira**3, bbb = noccb**3 * nvirb**3, baa =
    noccb * nocca**2 * nvirb * nvira**2, and bba = nocca * noccb**2 * nvira *
    nvirb**2, the peaks are seven arrays of the aaa block, five of it and two
    of the bbb block at the turn, one block's last array and seven of the
    next in each block after. To the largest of these go three (o,v,v,v)
    arrays of each spin, nocca * nvira**3 and noccb * nvirb**3, for the
    integral copies the statements make. Both calls, run with their einsum on
    arrays of ones at seven shapes from (3, 2, 10, 11) to (10, 12, 40, 41),
    allocated 2.6 to 26% less than this bound. At the production footing it
    states n2ohts (12, 11, 120, 121) at 166,308 MB and RKT17 (14, 12, 87,
    89) at 96,905 MB."""
    aaa = nocca**3 * nvira**3
    bbb = noccb**3 * nvirb**3
    baa = noccb * nocca**2 * nvirb * nvira**2
    bba = nocca * noccb**2 * nvira * nvirb**2
    seven = _OPEN_SHELL_ARRAYS
    largest = max(seven * aaa, (seven - 2) * aaa + 2 * bbb, aaa + seven * bbb,
                  bbb + seven * baa, baa + seven * bba)
    return (largest + 3 * (nocca * nvira**3 + noccb * nvirb**3)) * 8 / 2**20


def memory_need_mb(job):
    """The memory the child of ``job`` may need at its peak, in MB of 2**20
    bytes, or None when its molecule cannot be built or its budget read (the
    child then fails at its first step and takes no memory). The base is the
    larger of the child's PySCF budget and of the grid projection at the end
    of :func:`compute`, which no budget covers. The budget is the
    environment's ``PYSCF_MAX_MEMORY`` when it is set, which a child reads as
    it is imported, and the molecule's ``max_memory`` otherwise; PySCF counts
    a MB as 1e6 bytes. A closed-shell system needs the base alone: PySCF
    sizes every blocked stage from the budget, and n2o at the production
    footing peaked at 3,108 MB under 4,000. An open-shell system needs the
    base plus :func:`_open_shell_bound_mb`.
    """
    try:
        mol = gto.M(atom=job["atom"], basis=job["basis"], charge=job["charge"],
                    spin=job["spin"], verbose=0)
        budget = (int(os.environ["PYSCF_MAX_MEMORY"]) * 1e6 / 2**20
                  if "PYSCF_MAX_MEMORY" in os.environ
                  else mol.max_memory * 1e6 / 2**20)
    except Exception:  # noqa: BLE001 -- the child fails the same way itself
        return None
    base = max(budget, _PROBE_BASE_MB + _PROBE_PER_AO_MB * mol.nao)
    if mol.spin == 0:
        return math.ceil(base)
    nocca = (mol.nelectron + mol.spin) // 2
    noccb = (mol.nelectron - mol.spin) // 2
    return math.ceil(base + _open_shell_bound_mb(nocca, noccb,
                                                 mol.nao - nocca,
                                                 mol.nao - noccb))


def _room_mb(read=None):
    """The memory free for children now, in MB; None when no source can be
    read or a line of one is malformed, which leaves no limit. The room is
    the smaller of what the cgroup hierarchy allows (cgroup v2:
    ``memory.max`` less ``memory.current`` at the calling process's cgroup
    and at each of its parents; a limit of ``max`` is none) and of
    ``MemAvailable``. ``read`` gives a file's text, or None when it cannot be
    read; by default it reads the file system."""
    read = read or _read_text
    rooms = []
    group = read("/proc/self/cgroup")
    if group is not None:
        for line in group.splitlines():
            _, separator, path = line.partition("::")
            if not separator:
                continue          # cgroup v1 names its hierarchies differently
            while True:
                limit = read(f"/sys/fs/cgroup{path}/memory.max")
                current = read(f"/sys/fs/cgroup{path}/memory.current")
                if (limit is not None and current is not None
                        and limit.strip() != "max"):
                    try:
                        rooms.append((int(limit) - int(current)) // 2**20)
                    except ValueError:
                        return None
                if path in ("", "/"):
                    break
                path = path.rpartition("/")[0] or "/"
    info = read("/proc/meminfo")
    if info is not None:
        for line in info.splitlines():
            if line.startswith("MemAvailable:"):
                try:
                    rooms.append(int(line.split()[1]) * 1024 // 2**20)
                except (ValueError, IndexError):
                    return None
                break
    return min(rooms) if rooms else None


def _peak_of(job_path):
    """The peak resident memory a child wrote beside its job file, in MB, or
    None when it wrote none (a killed child, or a child that is not this
    module's)."""
    text = _read_text(job_path + ".peak")
    try:
        return int(text) if text is not None else None
    except ValueError:
        return None


def _peak_text(peak):
    """The peak of a child as its line carries it; empty when it wrote none."""
    return f", peak {peak} MB" if peak is not None else ""


# ---------------------------------------------------------------------------
# The queue: one child per system, as many at a time as there are shares
# ---------------------------------------------------------------------------


def split_cores(cores, cap=None):
    """Cut ``cores`` (in the order given) into consecutive shares: as few as
    cover the list with none longer than ``cap``, which is
    ``min(len(cores), PYSCF_POOL_THREADS_MAX)`` unless given. Ninety-six
    cores give twelve shares of eight."""
    cores = list(cores)
    count = len(cores)
    if count == 0:
        return []
    cap = pyscf_pool_threads(count) if cap is None else int(cap)
    if cap < 1:
        raise ValueError(f"the cap on a share is {cap}; it must be at least 1")
    shares = -(-count // cap)
    return [cores[index * count // shares:(index + 1) * count // shares]
            for index in range(shares)]


def _listing(items):
    """A comma list with a serial comma: ``8``; ``6 and 7``; ``6, 7, and 8``."""
    items = [str(item) for item in items]
    if len(items) < 2:
        return "".join(items)
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return ", ".join(items[:-1]) + f", and {items[-1]}"


def _last_line(path):
    """The last non-empty line of a child's log, shortened."""
    try:
        with open(path, errors="replace") as handle:
            lines = handle.read().splitlines()
    except OSError:
        return ""
    for line in reversed(lines):
        line = line.strip()
        if line:
            return line if len(line) <= 200 else line[:197] + "..."
    return ""


def _exit(code):
    """An exit code as the notebook reader reads it."""
    if code == _NOT_RUN:
        return "not started"
    if code < 0:
        return f"killed by signal {-code}"
    return str(code)


def _child_command(job_path):
    """The command that computes one pickled job: this module's file, so
    that the notebooks directory is the interpreter's first path entry and
    ``registry_pt_prongs`` imports in the child."""
    return [sys.executable, os.path.abspath(__file__), job_path]


def _say(say, line):
    """Call ``say``; a stream that cannot take the line is not a failure of
    the reference."""
    try:
        say(line)
    except Exception:  # noqa: BLE001 -- the line is a convenience
        pass


def run_references(jobs, *, log_dir, desc="references", demote=False, say=print,
                   child_command=None, tmp_root=None, cores=None, cap=None,
                   heartbeat_s=1800.0, memory_mb=None):
    """Compute the references that are missing, one child per system.

    ``jobs`` come from :func:`corpus_job`, :func:`path_point_job`, and
    :func:`validation_job`; a system whose record exists is skipped, and a
    system named twice is refused. As many children run at a time as there
    are shares of ``cores`` (the calling process's affinity unless given)
    under ``cap`` (:func:`split_cores`). Each child is pinned to its share,
    runs with that many threads in its three pools and a scratch directory
    of its own, and logs to ``log_dir/<name>.ref.log``. The scratch of a run
    lives in a directory of its own behind a lock that is held until its last
    child has ended.

    A child is admitted by the memory it needs (:func:`memory_need_mb`): it
    starts when no other runs, or when the room less the needs of the running
    children covers its need. The room is ``memory_mb``, or else what the
    node offers (:func:`_room_mb`); with neither there is no limit. A child
    that does not fit is held and examined first at every end; when nothing
    runs it starts even beyond the room, and the queue says so. Each queue
    reads the room for its own children alone.

    With ``demote`` the exit code :data:`DEMOTED` is announced and the queue
    goes on; every other non-zero exit is a failure, after which no further
    child starts. The one exception is a child the kernel killed while others
    ran beside it, at its start or at its end: it runs once more, alone, once
    the running ones have ended. Returns ``(name, exit code)`` in the order
    the children ended, the killed attempt included; raises ``RuntimeError``
    naming every failed system and every child killed beside others whose
    second run never came, or the error a worker ended by and the systems then
    left. Interrupted in the calling thread, it claims nothing further and
    raises at once while the children running finish theirs.
    """
    jobs = list(jobs)
    todo = [job for job in jobs if not os.path.isfile(job["out"])]
    say(f"{desc}: {len(todo)} to compute, {len(jobs) - len(todo)} cached")
    if not todo:
        return []
    names = [job["name"] for job in todo]
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
        raise ValueError(f"{desc}: a system is named twice in one queue: "
                         f"{repeated}; two children of one name would share "
                         "a scratch directory and a log")
    available = sorted(os.sched_getaffinity(0))
    cores = available if cores is None else sorted(int(core) for core in cores)
    outside = [core for core in cores if core not in available]
    if not cores or outside:
        raise ValueError(
            f"cores {outside or cores} lie outside this process's affinity "
            f"(largest usable {available[-1] if available else 'none'}); a "
            "child cannot be pinned to them")
    shares = split_cores(cores, cap)
    say(f"{desc}: {len(shares)} children at a time on shares of "
        f"{_listing([len(share) for share in shares])} cores")
    needs = {job["name"]: memory_need_mb(job) for job in todo}
    room_now = memory_mb if memory_mb is not None else _room_mb()
    if room_now is not None:
        say(f"{desc}: {room_now} MB of memory for the children, a child "
            f"admitted by the memory it needs")
    os.makedirs(log_dir, exist_ok=True)
    root = _scratch_root(tmp_root, log_dir)
    os.makedirs(root, exist_ok=True)
    swept = _sweep(root)
    if swept:
        say(f"{desc}: removed the scratch of {swept} earlier "
            f"{'runs' if swept > 1 else 'run'}")
    run_dir, lock_path, lock_handle = _open_run(root)
    launcher = child_command or _child_command
    lock = threading.Lock()
    changed = threading.Condition(lock)
    pending, free = queue.Queue(), queue.Queue()
    for job in todo:
        pending.put(job)
    for share in shares:
        free.put(share)
    ended, failed, lost, running = [], [], [], {}
    held, solo, retried = [], [], set()
    exclusive = [None]
    active = [0]
    stop = threading.Event()
    beat = [0.0]

    def room():
        """The memory free for children, in MB; None when nothing limits."""
        return memory_mb if memory_mb is not None else _room_mb()

    def fits(job):
        """Whether ``job`` may start now; the lock is held. No child running
        means yes. A system of unknown need takes no memory: its child fails
        at its first step. A retry running alone admits nobody."""
        if not running:
            return True
        if exclusive[0] is not None:
            return False
        need = needs[job["name"]]
        if need is None:
            return True
        free_now = room()
        if free_now is None:
            return True
        used = sum(needs[name] for name in running if needs[name] is not None)
        return free_now - used >= need

    def claim(lines):
        """The job to start now, or None; the lock is held. A retry waits for
        the running children to end and then goes alone. Then the held
        children go in their order, and the pending ones in theirs: a pending
        child that does not fit is held, and its line goes into ``lines``,
        which is said once the lock is released."""
        if solo:
            if running:
                return None
            job = solo.pop(0)
            exclusive[0] = job["name"]
            return job
        for index, job in enumerate(held):
            if fits(job):
                return held.pop(index)
        while True:
            try:
                job = pending.get_nowait()
            except queue.Empty:
                return None
            if fits(job):
                return job
            lines.append(f"  {job['name']}: needs about "
                         f"{needs[job['name']]} MB; waiting for memory")
            held.append(job)

    def admitted(lines):
        """The job a worker starts now, or None. The lock is held, and the
        job is entered among the running children before the lock is let go,
        so that no other worker weighs the room without it; the entry keeps
        the time of the start and the children that ran beside it."""
        job = claim(lines)
        if job is not None:
            running[job["name"]] = [time.time(), len(running)]
        return job

    def note_alone(job):
        """The line of a child that starts alone with a need beyond the room.
        Said outside the lock, where the room is read."""
        need = needs[job["name"]]
        if running[job["name"]][1] or need is None:
            return
        free_now = room()
        if free_now is not None and need > free_now:
            _say(say, f"  {job['name']}: it needs about {need} MB, {free_now} MB "
                      f"are free, and it runs alone")

    def announce(lines):
        """Say the lines a claim under the lock collected."""
        for line in lines:
            _say(say, line)

    def heartbeat():
        with lock:
            waiting = sorted(running.items())
            due = time.time() - beat[0] >= 0.9 * heartbeat_s
            if due:
                beat[0] = time.time()
        if due and waiting:
            ages = [f"{name} ({(time.time() - started) / 60:.0f} min)"
                    for name, (started, _others) in waiting]
            _say(say, f"{desc}: {len(waiting)} children still running: "
                      f"{_listing(ages)}")

    def start(job, share):
        name = job["name"]
        log_path = os.path.join(log_dir, f"{name}.ref.log")
        # the job goes to its child in a file of its own: under one fixed
        # name a second run on the same work root could rewrite it while
        # this child reads it
        descriptor, job_path = tempfile.mkstemp(
            dir=log_dir, prefix=f".{name}.refjob.", suffix=".pkl")
        try:
            with os.fdopen(descriptor, "wb") as stream:
                pickle.dump(job, stream)
            scratch = os.path.join(run_dir, f"{name}.pyscf_tmp")
            os.makedirs(scratch, exist_ok=True)
            env = dict(os.environ)
            for variable in _THREAD_VARIABLES:
                env[variable] = str(len(share))
            env["PYSCF_TMPDIR"] = scratch
            clock = time.time()
            try:
                code = rpp.run_child(launcher(job_path), env=env, log_path=log_path,
                                     heartbeat=heartbeat, heartbeat_s=heartbeat_s,
                                     cpus=share)
            finally:
                shutil.rmtree(scratch, ignore_errors=True)
        except BaseException:
            _unlink(job_path)
            _unlink(job_path + ".peak")
            raise
        peak = _peak_of(job_path)
        _unlink(job_path)
        _unlink(job_path + ".peak")
        tail = _last_line(log_path)
        _say(say, f"  {name}: {(time.time() - clock) / 60:.1f} min, "
                  f"exit {code if code >= 0 else _exit(code)}"
                  f"{_peak_text(peak)}  {tail}".rstrip())
        return code

    def worker():
        last = False
        try:
            with lock:
                active[0] += 1
            share = free.get()
            while True:
                # the lines a claim collects are said once the lock is let go:
                # a stream that stalls must not hold the queue
                lines = []
                with changed:
                    if stop.is_set() or failed or lost:
                        free.put(share)
                        return
                    job = admitted(lines)
                    if job is None and pending.empty() and not held and not solo:
                        free.put(share)
                        return
                announce(lines)
                if job is None:
                    lines = []
                    with changed:
                        # a child may have ended while the lines were out
                        job = admitted(lines)
                        if job is None and not lines:
                            # children remain and none fits: a child that
                            # ends wakes the workers
                            changed.wait()
                    announce(lines)
                    if job is None:
                        continue
                name = job["name"]
                again = exclusive[0] == name
                note_alone(job)
                if again:
                    _say(say, f"  {name}: running again alone")
                try:
                    code = start(job, share)
                except Exception as exc:  # noqa: BLE001 -- that system's failure
                    try:
                        with open(os.path.join(log_dir, f"{name}.ref.log"),
                                  "a") as stream:
                            stream.write(f"# could not run: "
                                         f"{type(exc).__name__}: {exc}\n")
                    except OSError:
                        pass
                    _say(say, f"  {name}: could not run "
                              f"({type(exc).__name__}: {exc})")
                    code = _NOT_RUN
                with changed:
                    others = running.pop(name)[1]
                    if exclusive[0] == name:
                        exclusive[0] = None
                    free.put(share)
                    ended.append((name, code))
                    lines = []
                    if not (code == 0 or (demote and code == DEMOTED)):
                        # the children beside it at its start or at its end
                        company = others or len(running)
                        if (code == _KILLED and company
                                and name not in retried
                                and not stop.is_set()):
                            retried.add(name)
                            solo.append(job)
                            lines.append(
                                f"  {name}: killed while {company} "
                                f"other {'children' if company > 1 else 'child'} "
                                f"ran; it will run again alone after they end")
                        else:
                            failed.append((job, code))
                    changed.notify_all()
                announce(lines)
        except Exception as exc:  # noqa: BLE001 -- the calling thread reports it
            with changed:
                lost.append(exc)
                changed.notify_all()
        finally:
            with lock:
                active[0] -= 1
                last = active[0] == 0
            # the last worker ends the run and removes its lock: after an
            # interrupt the workers still running finish their children
            # first, so no sweep takes the scratch from under them
            if last:
                _close_run(run_dir, lock_path, lock_handle, desc, say)

    threads = [threading.Thread(target=worker, name=f"reference-{index}",
                                daemon=True)
               for index in range(len(shares))]
    started = 0
    try:
        for thread in threads:
            thread.start()
            started += 1
        for thread in threads:
            thread.join()
    except BaseException:
        # an interrupt in the calling thread: nothing further is claimed,
        # and the workers running clean up when their children have ended
        stop.set()
        with changed:
            changed.notify_all()
        if started == 0:
            _close_run(run_dir, lock_path, lock_handle, desc, say)
        raise
    if lost:
        # a worker ended by an exception, and none claimed after it: the
        # systems not ended were not computed
        computed = {name for name, _code in ended}
        left = [name for name in names if name not in computed]
        raise RuntimeError(f"{desc}: the queue ended by "
                           f"{type(lost[0]).__name__}: {lost[0]}; not computed: "
                           f"{left}; failed: {[job['name'] for job, _ in failed]}")
    if failed:
        names = "; ".join(
            f"{job['name']} ({_exit(code)}; log "
            f"{os.path.join(log_dir, job['name'] + '.ref.log')})"
            for job, code in failed)
        # a child killed beside others waits to run again alone; when the
        # queue ends first that run never comes, and no record was written
        untried = [job["name"] for job in solo]
        raise RuntimeError(
            f"{desc}: {len(failed)} of {len(ended)} children failed: {names}"
            + (f"; killed beside other children and not run again: "
               f"{_listing(untried)}" if untried else ""))
    return ended


def _write_peak(path):
    """The peak resident memory of this process, in MB, written to ``path``.
    Nothing is written, and nothing is raised, when it cannot be read or
    written: the peak is a convenience, the solve's result is not."""
    text = _read_text("/proc/self/status")
    if text is None:
        return
    for line in text.splitlines():
        if line.startswith("VmHWM:"):
            try:
                with open(path, "w") as handle:
                    handle.write(f"{int(line.split()[1]) // 1024}\n")
            except (OSError, ValueError, IndexError):
                return
            return


def main(argv=None):
    """The child's entry: the record of the pickled job named on the command
    line. Returns ``compute``'s code, or ends with its traceback in the log.
    The peak resident memory of the process, in MB, is written to ``<job
    file>.peak`` at the end whether or not the record was made; the queue
    prints it and removes the file."""
    # The pickle is the plain dictionary this process's parent wrote into
    # its own log directory a moment earlier, as the pretraining cell hands
    # its child a pickled spec; no other file is loaded here.
    argv = sys.argv[1:] if argv is None else argv
    with open(argv[0], "rb") as handle:
        job = pickle.load(handle)
    try:
        return compute(job)
    finally:
        _write_peak(argv[0] + ".peak")


if __name__ == "__main__":
    sys.exit(main())
