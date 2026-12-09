"""The CCSD(T) reference records of the registry proton-transfer notebooks
(notebooks/registry_pt_refs.py): the shares a node is cut into, the queue of
child processes that computes one system each, the record a child writes, and
the rules that keep a record whole or absent."""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest

import xcquinox.pipeline as pipeline
from xcquinox.pipeline.parallel import pyscf_pool_threads

_NOTEBOOKS = Path(__file__).resolve().parent
sys.path.insert(0, str(_NOTEBOOKS))
import registry_pt_refs as refs  # noqa: E402

THREAD_VARIABLES = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")

# A stand-in for the reference child. It records its affinity, its thread
# pools, and its scratch directory beside the pickled job it was handed (the
# plain dictionary the queue wrote there), sleeps, and exits by name: a name
# with "fail" in it exits 1.
CHILD = '''
import json, os, pickle, sys, time
with open(sys.argv[1], "rb") as handle:
    name = pickle.load(handle)["name"]
scratch = os.environ.get("PYSCF_TMPDIR")
seen = {"name": name, "start": time.time(),
        "affinity": sorted(os.sched_getaffinity(0)), "scratch": scratch,
        "scratch_exists": bool(scratch) and os.path.isdir(scratch)}
seen.update({variable: os.environ.get(variable) for variable in
             ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")})
time.sleep(0.4)
seen["end"] = time.time()
with open(os.path.join(os.path.dirname(sys.argv[1]), name + ".seen.json"), "w") as handle:
    json.dump(seen, handle)
sys.exit(1 if "fail" in name else 0)
'''


def _job(root, name):
    """A system of the cheapest kind: the stand-in child reads its name only."""
    return {"kind": "path_point", "name": name, "atom": "", "charge": 0, "spin": 0,
            "basis": "def2-svp", "orientation_lock": 0.0,
            "out": str(root / f"{name}.npz")}


def _queue(jobs, root, **options):
    """run_references over the stand-in child."""
    script = root / "child.py"
    script.write_text(CHILD)
    return refs.run_references(
        jobs, log_dir=root / "logs", tmp_root=root / "tmp", say=lambda line: None,
        child_command=lambda job_path: [sys.executable, str(script), job_path],
        **options)


def _cores(count):
    """The first cores this process may use."""
    available = sorted(os.sched_getaffinity(0))
    if len(available) < count:
        pytest.skip(f"this process may use {len(available)} cores")
    return available[:count]


def _seen(root, name):
    with open(root / "logs" / f"{name}.seen.json") as handle:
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


def test_children_run_at_once_each_on_its_own_share(tmp_path):
    cores = _cores(2)
    result = _queue([_job(tmp_path, "one"), _job(tmp_path, "two")], tmp_path,
                    cores=cores, cap=1)
    assert dict(result) == {"one": 0, "two": 0}
    seen = [_seen(tmp_path, name) for name in ("one", "two")]
    # one core each, one thread in each pool, and a scratch directory of its
    # own that is gone when the child has ended
    assert sorted(tuple(record["affinity"]) for record in seen) == [
        (core,) for core in cores]
    assert all(record[variable] == "1" for record in seen for variable in THREAD_VARIABLES)
    assert all(record["scratch_exists"] for record in seen)
    assert len({record["scratch"] for record in seen}) == 2
    assert not any(os.path.exists(record["scratch"]) for record in seen)
    # at once: each child ended after the other started
    spans = [(record["start"], record["end"]) for record in seen]
    assert spans[0][0] < spans[1][1] and spans[1][0] < spans[0][1]


def test_a_cached_record_is_skipped_and_a_failure_stops_the_queue(tmp_path):
    cached, failing, later = (_job(tmp_path, name)
                              for name in ("cached", "fail-now", "later"))
    Path(cached["out"]).write_bytes(b"an old record")
    with pytest.raises(RuntimeError) as excinfo:
        _queue([cached, failing, later], tmp_path, cores=_cores(1), cap=1)
    message = str(excinfo.value)
    assert "fail-now" in message and "fail-now.ref.log" in message
    assert not (tmp_path / "logs" / "cached.seen.json").exists()
    assert not (tmp_path / "logs" / "later.seen.json").exists()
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
