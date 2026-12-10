"""CCSD(T) reference records of the registry proton-transfer notebooks, each
solved by a child process of its own.

The notebooks make three sets of references: the density references of the
corpus species, the frozen densities of the proton-transfer path points, and
the density references of the validation species. Each was computed inside
the notebook kernel, one system at a time at the job's eight threads, which
left most of a 96-core node idle through the longest systems.

:func:`ccsd_t_relaxed` is the solve the cells ran, moved without change.
:func:`compute` makes the record of one system in the calling process.
:func:`run_references` hands the systems to child processes: as many at a
time as the node has shares of ``PYSCF_POOL_THREADS_MAX`` cores, each pinned
to its share with the thread pools sized to it. A record is written to a
temporary file and moved into place, so a record on disk is whole and one cut
short by the wall-clock limit is absent. A system whose record exists is not
computed again; after a child fails no further one starts.

Each run keeps the scratch of its children in a directory of its own, under a
directory this module owns, and holds a lock beside it while its children
run. Two runs on one work root (the two prongs' train stages retry the same
species) therefore leave each other alone, and the scratch of a run that was
killed at the wall is removed by the next run.
"""
from __future__ import annotations

import fcntl
import os
import pickle
import queue
import shutil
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
    free: that run has ended or was killed. A starting lock file, made
    before its run directory exists, goes alone. A lock still held belongs
    to a live run and is left alone. Returns how many runs were removed."""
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
    made only once its lock is held. In the first microseconds of a run the
    sweep of another process may take the lock file, which is not locked
    yet; the run then begins again. No sweep therefore ever sees an unlocked
    lock file under its final name, nor a directory without its lock file."""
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
    the directory is gone. A directory that cannot be removed keeps its lock
    file, free, for the next sweep, and says so. The lock is released last.
    A second call on one run (an interrupt that lands as the first worker
    starts) finds the directory gone and only releases."""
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
                   heartbeat_s=1800.0):
    """Compute the references that are missing, one child per system.

    ``jobs`` come from :func:`corpus_job`, :func:`path_point_job`, and
    :func:`validation_job`; a system whose record exists is skipped, and a
    system named twice is refused. As many children run at a time as there
    are shares of ``cores`` (the calling process's affinity unless given)
    under ``cap`` (:func:`split_cores`). Each child is pinned to its share,
    runs with that many threads in its three pools and a scratch directory
    of its own, and logs to ``log_dir/<name>.ref.log``. The scratch of a run
    lives in a directory of its own under ``registry_pt_refs`` beneath
    ``tmp_root`` (the environment's ``PYSCF_TMPDIR``, else
    ``log_dir/pyscf_tmp``), behind a lock that is held until its last child
    has ended; the scratch of a run whose lock is free is removed before the
    first child starts. With ``demote`` the exit code :data:`DEMOTED` is
    announced and the queue goes on; every other non-zero exit is a failure,
    after which no further child starts and the running ones are waited for.
    Returns ``(name, exit code)`` in the order the children ended; raises
    ``RuntimeError`` naming every failed system. Interrupted in the calling
    thread, it claims nothing further and returns at once while the children
    running finish theirs.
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
    pending, free = queue.Queue(), queue.Queue()
    for job in todo:
        pending.put(job)
    for share in shares:
        free.put(share)
    ended, failed, running = [], [], {}
    active = [0]
    stop = threading.Event()
    beat = [0.0]

    def heartbeat():
        with lock:
            waiting = sorted(running.items())
            due = time.time() - beat[0] >= 0.9 * heartbeat_s
            if due:
                beat[0] = time.time()
        if due and waiting:
            ages = [f"{name} ({(time.time() - started) / 60:.0f} min)"
                    for name, started in waiting]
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
            raise
        _unlink(job_path)
        tail = _last_line(log_path)
        _say(say, f"  {name}: {(time.time() - clock) / 60:.1f} min, "
                  f"exit {code}  {tail}".rstrip())
        return code

    def worker():
        last = False
        try:
            with lock:
                active[0] += 1
            while True:
                with lock:
                    share = free.get()
                    if stop.is_set() or failed:
                        free.put(share)
                        return
                    try:
                        job = pending.get_nowait()
                    except queue.Empty:
                        free.put(share)
                        return
                    running[job["name"]] = time.time()
                try:
                    code = start(job, share)
                except Exception as exc:  # noqa: BLE001 -- that system's failure
                    try:
                        with open(os.path.join(log_dir, f"{job['name']}.ref.log"),
                                  "a") as stream:
                            stream.write(f"# could not run: "
                                         f"{type(exc).__name__}: {exc}\n")
                    except OSError:
                        pass
                    _say(say, f"  {job['name']}: could not run "
                              f"({type(exc).__name__}: {exc})")
                    code = _NOT_RUN
                with lock:
                    del running[job["name"]]
                    free.put(share)
                    ended.append((job["name"], code))
                    if not (code == 0 or (demote and code == DEMOTED)):
                        failed.append((job, code))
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
        if started == 0:
            _close_run(run_dir, lock_path, lock_handle, desc, say)
        raise
    if failed:
        names = "; ".join(
            f"{job['name']} ({_exit(code)}; log "
            f"{os.path.join(log_dir, job['name'] + '.ref.log')})"
            for job, code in failed)
        raise RuntimeError(f"{desc}: {len(failed)} of {len(ended)} children "
                           f"failed: {names}")
    return ended


def main(argv=None):
    """The child's entry: the record of the pickled job named on the command
    line. Returns ``compute``'s code; an exception ends the child with the
    interpreter's traceback in its log."""
    # The pickle is the plain dictionary this process's parent wrote into
    # its own log directory a moment earlier, as the pretraining cell hands
    # its child a pickled spec; no other file is loaded here.
    argv = sys.argv[1:] if argv is None else argv
    with open(argv[0], "rb") as handle:
        job = pickle.load(handle)
    return compute(job)


if __name__ == "__main__":
    sys.exit(main())
