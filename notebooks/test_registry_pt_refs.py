"""The CCSD(T) reference records of the registry proton-transfer notebooks
(notebooks/registry_pt_refs.py): the shares a node is cut into, the queue of
child processes that computes one system each, the record a child writes, and
the rules that keep a record whole or absent."""
from __future__ import annotations

import json
import math
import os
import pickle
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from pyscf import gto

import xcquinox.pipeline as pipeline
from xcquinox.pipeline.parallel import pyscf_pool_threads

_NOTEBOOKS = Path(__file__).resolve().parent
sys.path.insert(0, str(_NOTEBOOKS))
import registry_pt_refs as refs  # noqa: E402

THREAD_VARIABLES = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")

# A stand-in for the reference child. For every attempt it appends a line
# "start <unix time>" to <name>.attempts.log beside the pickled job it was
# handed (the plain dictionary the queue wrote there) and counts the lines to
# tell its attempts. What it saw (its affinity, its thread pools, and its
# scratch directory) goes to <name>.<attempt>.seen.json. It acts by name: one
# with "always" in it kills itself with SIGKILL on every attempt, one with
# "kill" on its first attempt alone, "fail" exits 1, "block" waits for a file
# <name>.go beside the job (120 s at most, then exits 7), and anything else
# exits 0 at once. The queue says itself when a child ended, and how.
STAND_IN = '''
import json, os, pickle, signal, sys, time
with open(sys.argv[1], "rb") as handle:
    name = pickle.load(handle)["name"]
folder = os.path.dirname(sys.argv[1])
log = os.path.join(folder, name + ".attempts.log")
with open(log, "a") as handle:
    handle.write(f"start {time.time()}\\n")
with open(log) as handle:
    attempt = sum(1 for line in handle if line.startswith("start"))
scratch = os.environ.get("PYSCF_TMPDIR")
seen = {"attempt": attempt, "affinity": sorted(os.sched_getaffinity(0)),
        "scratch": scratch, "scratch_exists": bool(scratch) and os.path.isdir(scratch)}
seen.update({variable: os.environ.get(variable) for variable in
             ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")})
with open(os.path.join(folder, f"{name}.{attempt}.seen.json"), "w") as handle:
    json.dump(seen, handle)
if "always" in name or ("kill" in name and attempt == 1):
    os.kill(os.getpid(), signal.SIGKILL)
code = 1 if "fail" in name else 0
if "block" in name:
    go = os.path.join(folder, name + ".go")
    limit = time.time() + 120
    while time.time() < limit and not os.path.isfile(go):
        time.sleep(0.02)
    code = 0 if os.path.isfile(go) else 7
sys.exit(code)
'''

# The two open-shell (T) calls of PySCF, run in a child process on arrays of
# ones in the shapes the solve passes. einsum is replaced by a routine that
# returns an array of ones in the shape of the output, so that every
# allocation of the real call is made and no contraction is computed. The
# process is filled to a stated level first; what is read is its rise, which
# is the same at 512 MB and at the PySCF budget (677 MB for O2 in
# 6-311g(d,p) at both), and a hosted runner of 7 GB cannot hold the budget
# beside the rest of the suite. Arguments: nocca noccb nvira nvirb
# function fill_mb.
REPLAY = '''
import sys, types
import numpy as np
from pyscf import lib
from pyscf.cc import uccsd_t_lambda, uccsd_t_rdm

nocca, noccb, nvira, nvirb = (int(value) for value in sys.argv[1:5])
function, fill = sys.argv[5], float(sys.argv[6])


def shaped(subscripts, *operands):
    """An array of ones in the shape the real einsum would return."""
    left, out = subscripts.split("->")
    sizes = {}
    for labels, array in zip(left.split(","), operands):
        for label, size in zip(labels, np.asarray(array).shape):
            sizes[label] = size
    return np.ones([sizes[label] for label in out],
                   dtype=np.result_type(*operands))


def resident(key):
    with open("/proc/self/status") as handle:
        for line in handle:
            if line.startswith(key + ":"):
                return int(line.split()[1]) / 1024.0


def zeros(*shape):
    return np.zeros(shape)


def ones(*shape):
    return np.ones(shape)


np.einsum = shaped
lib.einsum = shaped
uccsd_t_lambda.uccsd_lambda = types.SimpleNamespace(
    make_intermediates=lambda *args: types.SimpleNamespace())
uccsd_t_rdm.uccsd_rdm = types.SimpleNamespace(
    _gamma1_intermediates=lambda *args: (
        (zeros(nocca, nocca), zeros(noccb, noccb)),
        (zeros(nocca, nvira), zeros(noccb, nvirb)),
        (zeros(nvira, nocca), zeros(nvirb, noccb)),
        (zeros(nvira, nvira), zeros(nvirb, nvirb))))
t1 = (ones(nocca, nvira), ones(noccb, nvirb))
t2 = (ones(nocca, nocca, nvira, nvira), ones(nocca, noccb, nvira, nvirb),
      ones(noccb, noccb, nvirb, nvirb))
eris = types.SimpleNamespace(
    mo_energy=(np.linspace(-1, 1, nocca + nvira),
               np.linspace(-1, 1, noccb + nvirb)),
    focka=zeros(nocca + nvira, nocca + nvira),
    fockb=zeros(noccb + nvirb, noccb + nvirb),
    get_ovvv=lambda: ones(nocca, nvira, nvira, nvira),
    get_OVVV=lambda: ones(noccb, nvirb, nvirb, nvirb),
    get_ovVV=lambda: ones(nocca, nvira, nvirb, nvirb),
    get_OVvv=lambda: ones(noccb, nvirb, nvira, nvira),
    ovoo=ones(nocca, nvira, nocca, nocca), ovov=ones(nocca, nvira, nocca, nvira),
    OVOO=ones(noccb, nvirb, noccb, noccb), OVOV=ones(noccb, nvirb, noccb, nvirb),
    ovOO=ones(nocca, nvira, noccb, noccb), OVoo=ones(noccb, nvirb, nocca, nocca),
    ovOV=ones(nocca, nvira, noccb, nvirb))
filler = np.ones(max(0, int((fill - resident("VmRSS")) * 2**20 / 8)))
before = resident("VmRSS")
if function == "lambda":
    uccsd_t_lambda.make_intermediates(None, t1, t2, eris)
else:
    uccsd_t_rdm._gamma1_intermediates(None, t1, t2, t1, t2, eris)
print(f"before {before:.0f} MB peak {resident('VmHWM'):.3f}")
'''


def _job(root, name):
    """A system of the cheapest kind: the stand-in child reads its name only."""
    return {"kind": "path_point", "name": name, "atom": "", "charge": 0, "spin": 0,
            "basis": "def2-svp", "orientation_lock": 0.0,
            "out": str(root / f"{name}.npz")}


def _command(events, script):
    """The launcher of the stand-in child. It notes the start in ``events``
    first, in the thread of the queue and before the child exists. The pickle
    is the job dictionary the queue wrote into the test's directory a moment
    before; nothing else is loaded here."""
    def launcher(job_path):
        with open(job_path, "rb") as handle:
            events.append(("start", pickle.load(handle)["name"]))
        return [sys.executable, str(script), job_path]
    return launcher


def _queue(jobs, root, events=None, **options):
    """run_references over the stand-in child. With ``events``, the queue's
    own actions go there in order: each start of a child, and each line it
    says."""
    script = root / "stand_in.py"
    script.write_text(STAND_IN)
    say = (lambda line: None) if events is None else (
        lambda line: events.append(("say", line)))
    return refs.run_references(
        jobs, log_dir=root / "logs", tmp_root=root / "tmp", say=say,
        child_command=_command(events if events is not None else [], script),
        **options)


def _cores(count):
    """The first cores this process may use."""
    available = sorted(os.sched_getaffinity(0))
    if len(available) < count:
        pytest.skip(f"this process may use {len(available)} cores")
    return available[:count]


def _record(path):
    with open(path) as handle:
        return json.load(handle)


def test_shares_cover_the_cores_within_the_cap():
    for count in (1, 12, 20, 96):
        cores = list(range(100, 100 + count))
        shares = refs.split_cores(cores)
        assert len(shares) == math.ceil(count / pyscf_pool_threads(count))
        assert [core for share in shares for core in share] == cores
        assert all(1 <= len(share) <= pyscf_pool_threads(count) for share in shares)
        assert all(len(set(share)) == len(share) for share in shares)
    assert [len(share) for share in refs.split_cores(list(range(20)), cap=6)] == [5, 5, 5, 5]


def test_a_cached_record_is_skipped_and_a_failure_stops_the_queue(tmp_path):
    cached, failing, later = (_job(tmp_path, name)
                              for name in ("cached", "fail-now", "later"))
    Path(cached["out"]).write_bytes(b"an old record")
    with pytest.raises(RuntimeError) as excinfo:
        _queue([cached, failing, later], tmp_path, cores=_cores(1), cap=1)
    message = str(excinfo.value)
    assert "fail-now" in message and "fail-now.ref.log" in message
    assert not list((tmp_path / "logs").glob("cached.*.seen.json"))
    assert not list((tmp_path / "logs").glob("later.*.seen.json"))
    assert not Path(failing["out"]).exists()


def test_an_interrupted_write_leaves_no_record(tmp_path, monkeypatch):
    def refusing_replace(source, destination):
        raise OSError(5, "Input/output error", str(destination))

    monkeypatch.setattr(os, "replace", refusing_replace)
    with pytest.raises(OSError):
        refs.write_record(str(tmp_path / "h2o.npz"), E_ref_literature=-76.0,
                          dm_target=np.eye(3))
    assert list(tmp_path.iterdir()) == []
    with pytest.raises(OSError):
        refs.energy_only_record(str(tmp_path / "O.npz"), -75.0673)
    assert list(tmp_path.iterdir()) == []


def test_a_child_writes_the_record_compute_writes(tmp_path):
    job = refs.corpus_job(
        pipeline.MoleculeSpec(
            name="h2o", atom="O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692",
            basis="sto-3g", charge=0, spin=0, atom_composition=(("H", 2), ("O", 1)),
            grid_level=1),
        str(tmp_path / "here" / "h2o.npz"), basis="sto-3g", grid_level=1,
        orientation_lock=0.0)
    assert refs.compute(job) == 0
    result = refs.run_references(
        [dict(job, out=str(tmp_path / "child" / "h2o.npz"))],
        log_dir=tmp_path / "logs", say=lambda line: None)
    assert dict(result) == {"h2o": 0}
    with np.load(job["out"]) as mine, np.load(tmp_path / "child" / "h2o.npz") as child:
        assert sorted(mine.files) == sorted(child.files)
        for key in mine.files:
            if mine[key].dtype.kind in "fc":
                # the child runs with its share's thread count and this process
                # with its own, which moves the arrays by at most 2.0e-13 here
                assert np.allclose(mine[key], child[key], rtol=1e-9, atol=1e-12), key
            else:
                assert mine[key].item() == child[key].item(), key


def test_only_the_solve_demotes_a_validation_species(tmp_path, monkeypatch):
    spec = pipeline.MoleculeSpec(
        name="si_letter@beh", atom="Be 0 0 0; H 0 0 1.3", basis="sto-3g", charge=0,
        spin=1, atom_composition=(("Be", 1), ("H", 1)), grid_level=1)
    job = refs.validation_job("si_letter@beh", spec, str(tmp_path / "si_letter@beh.npz"),
                              basis="sto-3g", grid_level=1, orientation_lock=3.0e-5)

    def unconverged(mol, tag, orientation_lock):
        raise AssertionError("(si_letter@beh, 'the (T)-lambda solve did not converge')")

    # a solve that does not converge demotes: no record, and the code says so
    monkeypatch.setattr(refs, "ccsd_t_relaxed", unconverged)
    assert refs.compute(job) == refs.DEMOTED
    assert not Path(job["out"]).exists()
    # a check that fails after the solve is an error, not a demotion
    monkeypatch.setattr(refs, "ccsd_t_relaxed", _overlap_density)
    monkeypatch.setattr(refs, "_require_electron_count", _failed_check)
    with pytest.raises(AssertionError):
        refs.compute(job)
    assert not Path(job["out"]).exists()


def _overlap_density(mol, tag, orientation_lock):
    """A density that integrates to the electron count of the molecule."""
    inverse = np.linalg.inv(np.asarray(mol.intor_symmetric("int1e_ovlp")))
    per_spin = [count / mol.nao_nr() * inverse for count in mol.nelec]
    pair = np.stack(per_spin)
    return pair, pair[0] + pair[1], 0.9 * (pair[0] + pair[1]), -1.0, 0.01


def _failed_check(dm, mol, cache_path):
    raise AssertionError("a check after the solve")


def _rise_is_within(script, counts, budget, fill, need):
    """Both calls replayed in a child process filled to ``fill`` megabytes
    first: the budget plus the rise of the call stays within ``need``."""
    for function in ("lambda", "rdm1"):
        run = subprocess.run(
            [sys.executable, str(script), *counts, function, str(fill)],
            capture_output=True, text=True, timeout=600, check=False)
        assert run.returncode == 0, run.stderr[-2000:]
        found = re.search(r"before (\d+) MB peak ([0-9.]+)", run.stdout)
        assert found is not None, run.stdout
        # the process holds the fill when the call begins
        assert int(found.group(1)) >= fill - 2, run.stdout
        rise = float(found.group(2)) - int(found.group(1))
        assert budget + rise <= need, (function, run.stdout, need)


def test_the_stated_need_covers_the_rise_of_the_open_shell_calls(tmp_path):
    """PySCF's open-shell (T) modules hold whole arrays that read no budget:
    both calls must rise by no more than the need the queue states."""
    script = tmp_path / "replay.py"
    script.write_text(REPLAY)
    budget = math.ceil(float(gto.M().max_memory) * 1e6 / 2**20)
    fill = 512
    # O2, through its job: the need the queue states for a system
    job = refs.path_point_job(
        pipeline.MoleculeSpec(
            name="o2", atom="O 0 0 0; O 0 0 1.2", basis="6-311g(d,p)", charge=0, spin=2,
            atom_composition=(("O", 2),), grid_level=1),
        str(tmp_path / "o2.npz"), basis="6-311g(d,p)", orientation_lock=0.0)
    need = refs.memory_need_mb(job)
    assert need > budget, "an open-shell system needs more than its base"
    mol = gto.M(atom=job["atom"], basis=job["basis"], charge=0, spin=2, verbose=0)
    nocca, noccb = (mol.nelectron + mol.spin) // 2, (mol.nelectron - mol.spin) // 2
    _rise_is_within(script, [str(count) for count in
                             (nocca, noccb, mol.nao - nocca, mol.nao - noccb)],
                    budget, fill, need)
    # a shape with more beta than alpha electrons, where the aaa term is not
    # the largest of the bound: the bound over the budget
    counts = (6, 7, 24, 25)
    bound = refs._open_shell_bound_mb(*counts)
    assert bound > 7 * counts[0]**3 * counts[2]**3 * 8 / 2**20
    _rise_is_within(script, [str(count) for count in counts], budget, fill,
                    math.ceil(budget + bound))
    # a closed-shell system needs the budget alone
    nitrogen = refs.path_point_job(
        pipeline.MoleculeSpec(
            name="n2", atom="N 0 0 0; N 0 0 1.1", basis="6-311g(d,p)", charge=0, spin=0,
            atom_composition=(("N", 2),), grid_level=1),
        str(tmp_path / "n2.npz"), basis="6-311g(d,p)", orientation_lock=0.0)
    assert refs.memory_need_mb(nitrogen) == budget


def _starts(events, name):
    """How often the queue started ``name``."""
    return sum(1 for kind, value in events if kind == "start" and value == name)


def _start_at(events, name, which=0):
    """Where in ``events`` the queue started ``name`` for the ``which``-th
    time."""
    return [index for index, (kind, value) in enumerate(events)
            if kind == "start" and value == name][which]


def _ended_at(events, name, text):
    """Where the queue said that ``name`` ended with ``text`` in its line; -1
    when it has not (a killed attempt writes an exit of another kind)."""
    for index, (kind, value) in enumerate(events):
        if kind == "say" and value.lstrip().startswith(f"{name}: ") and text in value:
            return index
    return -1


def _held(events, name):
    """Whether the queue said that ``name`` waits for memory."""
    return any(kind == "say" and value.lstrip().startswith(f"{name}: ")
               and value.rstrip().endswith("waiting for memory")
               for kind, value in events)


def _wait_until(condition, what, seconds=30.0):
    """Fail naming ``what`` when ``condition`` does not turn true in time."""
    limit = time.time() + seconds
    while time.time() < limit and not condition():
        time.sleep(0.02)
    assert condition(), f"{what} did not happen in {seconds:.0f} s"


def _stays_absent(condition, what, seconds=0.4):
    """Fail naming ``what`` when ``condition`` turns true within ``seconds``."""
    limit = time.time() + seconds
    while time.time() < limit:
        assert not condition(), f"{what} happened before it should"
        time.sleep(0.02)


def _go(root, name):
    (root / "logs" / f"{name}.go").write_text("go\n")


class _Queue:
    """run_references in a thread of its own, so that a test can act meanwhile."""

    def __init__(self, jobs, root, **options):
        self.outcome = None
        self.thread = threading.Thread(
            target=self._run, args=(jobs, root, options), daemon=True)

    def _run(self, jobs, root, options):
        try:
            self.outcome = _queue(jobs, root, **options)
        except BaseException as exc:  # noqa: BLE001 -- handed to the test
            self.outcome = exc

    def join(self, seconds=120):
        self.thread.join(seconds)
        assert not self.thread.is_alive(), "the queue did not end"
        if isinstance(self.outcome, BaseException):
            raise self.outcome
        return self.outcome


def test_a_killed_child_runs_again_alone_and_nothing_starts_beyond_the_room(
        tmp_path, monkeypatch):
    """With the room fixed: a child that does not fit beside a running one
    waits; a child the kernel killed while another ran beside it runs once
    more with the node to itself; and the queue goes on. What is read is the
    queue's own action at each start and at each hold, in order, before any
    child exists, and never a line a child process writes (a slow machine can
    reverse the order of two of those)."""
    cores = _cores(2)
    needs = {"block-keep": 1000, "block-big": 2000, "kill-block": 1000,
             "ok-small": 500, "kill-alone": 1000}
    monkeypatch.setattr(refs, "memory_need_mb", lambda job: needs[job["name"]])
    # kill-alone has a queue of its own, at the end
    jobs = [_job(tmp_path, name) for name in needs if name != "kill-alone"]
    events = []
    queue = _Queue(jobs, tmp_path, events=events, memory_mb=2000, cores=cores,
                   cap=1)
    queue.thread.start()
    try:
        _wait_until(lambda: _starts(events, "kill-block") == 1,
                    "the first run of kill-block")
        # block-big does not fit beside the two that started: the queue holds
        # it or starts it, and says which
        _wait_until(lambda: _held(events, "block-big")
                    or _starts(events, "block-big"), "the hold of block-big")
        assert _held(events, "block-big"), events
        _wait_until(lambda: _ended_at(events, "kill-block", "signal 9") >= 0,
                    "the kill of kill-block")
        # the second run waits for block-keep to end
        _stays_absent(lambda: _starts(events, "kill-block") > 1,
                      "the second run of kill-block beside block-keep")
        _go(tmp_path, "block-keep")
        _wait_until(lambda: _starts(events, "kill-block") == 2,
                    "the second run of kill-block")
        # ok-small was never weighed before. Beside the second run the queue
        # starts it or holds it, and says which before any child exists.
        _wait_until(lambda: _starts(events, "ok-small")
                    or _held(events, "ok-small"),
                    "the queue's decision on ok-small")
    finally:
        for name in ("block-keep", "block-big", "kill-block"):
            _go(tmp_path, name)
    assert sorted(queue.join()) == [("block-big", 0), ("block-keep", 0),
                                    ("kill-block", -9), ("kill-block", 0),
                                    ("ok-small", 0)]
    # the second run began after block-keep ended and had the node to itself
    # (a killed attempt writes no exit of its own); ok-small waited for
    # block-big, which waited for the second run
    assert _start_at(events, "kill-block", 1) > _ended_at(
        events, "block-keep", "exit 0"), events
    assert _start_at(events, "block-big") > _ended_at(
        events, "kill-block", "exit 0"), events
    assert _start_at(events, "ok-small") > _ended_at(
        events, "kill-block", "exit 0"), events
    assert _start_at(events, "ok-small") > _ended_at(
        events, "block-big", "exit 0"), events
    # every child ran on one core of its share with one thread in each pool,
    # in a scratch directory of its own that is gone once it has ended
    seen = [_record(path)
            for path in sorted((tmp_path / "logs").glob("*.seen.json"))]
    assert len(seen) == 5
    for record in seen:
        assert len(record["affinity"]) == 1 and record["affinity"][0] in cores
        assert all(record[variable] == "1" for variable in THREAD_VARIABLES)
        assert record["scratch_exists"] and not os.path.exists(record["scratch"])
    assert len({record["scratch"] for record in seen}) == 4
    # a child killed with the node to itself is a failure, and ran once
    with pytest.raises(RuntimeError, match="kill-alone"):
        _queue([_job(tmp_path, "kill-alone")], tmp_path, memory_mb=2000,
               cores=_cores(1), cap=1)
    assert len(list((tmp_path / "logs").glob("kill-alone.*.seen.json"))) == 1
