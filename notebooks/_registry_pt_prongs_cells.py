"""The cells of the two registry proton-transfer prong notebooks.

``build_cells(prong)`` returns the cell list of ``registry_pt_prong_A.ipynb``
(per-group updates, twelve optimizer steps per epoch, the DFS scheme) or
``registry_pt_prong_B.ipynb`` (gradient accumulation, the twelve group
gradients averaged into one step per epoch); ``write_notebook`` writes it.
The thin builders ``_build_registry_pt_prong_{A,B}_notebook.py`` call these,
one tracked product each (``notebooks/test_notebook_hygiene.py``).

The cells that are unchanged from the DFS-parity tutorial (imports, corpus
staging, the relaxed CCSD(T) reference driver, the proton-transfer path
geometries and their references) are taken from
``_build_registry_pt_transfer_notebook.py`` itself, so the two notebooks and
the tutorial cannot drift apart on them.

The notebook runs in one of two stages (``REGISTRY_PT_STAGE``: ``prep`` or
``train``), or ``all`` for both in sequence (the workstation smoke,
``STEP_SMOKE=1``); the cells that only one stage needs are gated on it. The
result tables are assembled at the end of every train stage; the cluster
driver assembles them alone as well (``registry_pt_prongs.assemble``).
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import nbformat as nbf

_HERE = Path(__file__).resolve().parent
CLUSTER_WORK_ROOT = "/gpfs/scratch/awills/xcquinox_runs/registry_pt_prongs_parity"
SMOKE_WORK_ROOT = "~/.cache/xcquinox/registry_pt_prongs_smoke"


def _tutorial_builder():
    path = _HERE / "_build_registry_pt_transfer_notebook.py"
    spec = importlib.util.spec_from_file_location("_registry_pt_tutorial_builder",
                                                  str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def md(source: str):
    return nbf.v4.new_markdown_cell(source.strip())


def code(source: str):
    return nbf.v4.new_code_cell(source.strip())


_PRONG_TEXT = {
    "A": ("per-group updates", "one optimizer step per training group, twelve "
          "per epoch: the DFS scheme (`_train_one_spec`, the package's "
          "`per_molecule` loop)"),
    "B": ("gradient accumulation", "the twelve group gradients averaged into "
          "one optimizer step per epoch (`registry_pt_prongs.py train-accum`, "
          "built from the package's own loop elements)"),
}


def cell_intro(prong):
    short, long = _PRONG_TEXT[prong]
    return md(f"""
# Registry proton-transfer case study, prong {prong}: {short}

Twenty-six architectures -- the MLPs three layers of sixteen nodes (the DFS
network), the three Kolmogorov-Arnold networks two layers of eight, each
KAN trained alone on its node (one KAN training reached 26 GB at three of sixteen
and 21.5 GB at three of eight at the workstation identity) -- are pretrained to
their parent functional (PBE on the GGA rung, SCAN on the meta-GGA rung) with
the DFS protocol of the v9 letter-parity configuration: the DFS set, the free
atoms of the BH76 and W4-11 pools, and Na, 20,000 updates; a network enters
training only after its certificate passes on the full test set. The GGA
networks carry the published x2 gate. Earlier pretrained networks whose
records equal this run's are reused instead of pretrained again.

The networks are then trained on the DFS-Letter training set: six atoms, the
Li and C cations, H2O with its W4-11 atomization energy, and the reactants and
transition states of the DFS barrier trio, with CCSD(T) density references.
Training runs the production Letter pathway at the production identity:
6-311++G(3df,2pd), grid level 3, density fitting, 25 differentiable SCF cycles
per update, the Letter's channel weights, the per-update seed mixture,
`adam_plateau` at lr 1e-4, 100 epochs, SCAN seeds on the meta-GGA rung.

This notebook is prong {prong}: {long}. Prong {'B' if prong == 'A' else 'A'} trains
the same architectures from the same pretrained networks and references with
the other update rule; the two share every prepared artifact.

As soon as a network finishes training it is validated self-consistently with
its own training solver on the 16 training species and the proton-transfer path
points (the water-dimer radical cation pair, a Zundel scan, and a neutral dimer
scan): training-reaction errors, the cation barrier against the tracked
CCSD(T) value, density errors against CCSD(T) (the DFS Letter's Eq. 20), and
the combined energy-density score (Eq. 21), beside the pretrained network's
and PBE's.

**Stages.** The notebook runs in one of two stages (`REGISTRY_PT_STAGE`):

* `prep` -- the campaign and run directory, the pretraining data, the
  pretrained networks and their certificates, the CCSD(T) references, and
  the training specs (once, for both prongs);
* `train` -- workers claim architectures from this prong's work queue, train,
  validate, record, and claim the next; a failure is recorded and the worker
  moves on; the result tables are assembled at the end.

`all` runs both in order (the workstation smoke, `STEP_SMOKE=1`, at
def2-svp / grid level 1 / two epochs on four architectures).
""")


def cell_setup(prong):
    return code(f"""
import json
import os
import socket
import sys
import time
from pathlib import Path

PRONG = {prong!r}
STAGE = os.environ.get("REGISTRY_PT_STAGE", "all")
assert STAGE in ("prep", "train", "all"), STAGE
SMOKE = bool(os.environ.get("STEP_SMOKE"))


def stage_is(*stages):
    return STAGE == "all" or STAGE in stages


import xcquinox
_REPO = Path(xcquinox.__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO / "notebooks"))
import registry_pt_prongs as rpp

IDENT = dict(rpp.SMOKE_IDENTITY if SMOKE else rpp.PRODUCTION_IDENTITY)
WORK_ROOT_TOP = os.path.expanduser(os.environ.get(
    "REGISTRY_PT_WORK_ROOT", {SMOKE_WORK_ROOT!r} if SMOKE else {CLUSTER_WORK_ROOT!r}))
SHARED = os.path.join(WORK_ROOT_TOP, "shared")
PRONG_ROOT = os.path.join(WORK_ROOT_TOP, f"prong_{{PRONG}}")
# the shared cells (references, pretraining data, run directory) write under
# WORK_ROOT, which is the shared tree both prongs read
WORK_ROOT = SHARED
SEED_CACHE_DIR = os.path.join(SHARED, "seed_cache")
for _d in (SHARED, PRONG_ROOT, SEED_CACHE_DIR, os.path.join(SHARED, "external_refs")):
    os.makedirs(_d, exist_ok=True)
# SCAN seeds for the meta-GGA arms are generated on a cache miss (double gate)
os.environ.setdefault("XCQUINOX_SEED_ALLOW_GENERATE", "1")

BASIS = IDENT["basis"]
GRID_LEVEL = IDENT["grid_level"]
ORIENTATION_LOCK = IDENT["orientation_lock"]
H2O_COORDS = "O 0.0000 0.0000 0.1173; H 0.0000 0.7572 -0.4692; H 0.0000 -0.7572 -0.4692"
TIMINGS = {{}}
JOB_ID = rpp.current_job_id()
HOST = socket.gethostname()

# preparation failures persist across jobs: an architecture whose clone or
# certificate could not be made is recorded here and enters the work queue
# as failed (stage "prep") instead of stopping the run
PREP_STATUS_PATH = os.path.join(SHARED, "prep_status.json")
PREP_FAILED = (json.loads(Path(PREP_STATUS_PATH).read_text())
               if os.path.isfile(PREP_STATUS_PATH) else {{}})


def prep_fail(arch, stage, error):
    PREP_FAILED[arch] = {{"stage": stage, "error": str(error)[-2000:],
                         "job": JOB_ID, "t": time.time()}}
    rpp.write_json(PREP_STATUS_PATH, PREP_FAILED)
    print(f"PREP FAILED {{arch}} ({{stage}}): {{str(error)[-300:]}}")


def prep_ok(arch):
    if PREP_FAILED.pop(arch, None) is not None:
        rpp.write_json(PREP_STATUS_PATH, PREP_FAILED)


print(f"prong {{PRONG}}, stage {{STAGE}}, identity {{IDENT['name']}}: {{BASIS}} / grid "
      f"{{GRID_LEVEL}} / density fitting {{IDENT['density_fit']}} / {{IDENT['epochs']}} epochs")
print(f"work root: {{WORK_ROOT_TOP}} (job {{JOB_ID}} on {{HOST}})")
""")


def cell_architectures():
    return code("""
# The 26 architectures: 22 registry entries and four built in
# registry_pt_prongs.unlisted_configs (the 2x8 KAN family and the meta-GGA
# atom-context arm). register_unlisted makes the four resolvable by name in
# THIS kernel only (the fidelity certificate resolves architectures through
# the registry); the package source is unchanged.
rpp.register_unlisted()
ARCH_CFGS = rpp.arch_set(rpp.SMOKE_ARCHS if SMOKE else rpp.ALL_ARCHS)
ARCH_NAMES = list(ARCH_CFGS)
CENSUS = rpp.census(ARCH_CFGS)
if not SMOKE:
    assert CENSUS == {"total": 26, "gga_mlp": 17, "meta_gga": 6, "kan": 3}, CENSUS
REGISTERED_SWEEP = [a for a in ARCH_NAMES if a in rpp.REGISTERED_ARCHS]

print(f"{'architecture':<26} {'family':<8} {'shape':>5}  descriptors")
for _name, _c in ARCH_CFGS.items():
    _fam = ("kan" if getattr(_c, "network", "mlp") == "kan"
            else "meta" if _c.meta_gga else "gga")
    _descs = ", ".join(d.name for d in _c.descriptors) or "-"
    print(f"{_name:<26} {_fam:<8} {_c.depth}x{_c.nodes:<3}  {_descs}")
print(f"census: {CENSUS}")
""")


def cell_campaign():
    return code("""
# The campaign configuration for the harness stages the preparation runs
# (dry-run submit, datagen): registry names only, the GEA arm outside the
# sweep (a sweep entry resolves under the run-wide model block, which states
# no gate). The pretraining is the v9 letter-parity protocol: the DFS set, the
# pool atoms and Na, 20,000 updates, the certificate enforced on the full test
# set. Earlier pretrained networks stand in for this run's (DONORS) only when
# their records equal this run's resolution and protocol; the preparation
# decides that once and writes it into the campaign, and every later job
# reads it back. Written once by the preparation; every later job rebuilds
# the dictionary and requires the file on disk to equal it, so no job runs
# against a configuration it did not describe.
import yaml

campaign_path = os.path.join(SHARED, "campaign.yaml")
if os.path.isfile(campaign_path):
    with open(campaign_path) as _f:
        DONORS = dict((yaml.safe_load(_f).get("pretrain") or {})
                      .get("donor_checkpoints") or {})
elif stage_is("prep"):
    _probe_path = os.path.join(SHARED, "campaign.donor_probe.yaml")
    with open(_probe_path, "w") as _f:
        yaml.safe_dump(rpp.make_campaign_dict(SHARED, REGISTERED_SWEEP, IDENT,
                                              seed_cache_dir=SEED_CACHE_DIR),
                       _f, sort_keys=False)
    _cfg0 = load_grid_config(_probe_path)
    os.remove(_probe_path)
    DONORS = rpp.parity_donors(
        {a: d for a, d in rpp.DONOR_CANDIDATES.items() if a in REGISTERED_SWEEP},
        _cfg0, lambda a: rpp.resolve(a, _cfg0))
else:
    raise RuntimeError("no campaign.yaml: the prep stage has not run")
print(f"donors (pretrained networks reused): {DONORS or 'none'}")
campaign = rpp.make_campaign_dict(SHARED, REGISTERED_SWEEP, IDENT,
                                  seed_cache_dir=SEED_CACHE_DIR, donors=DONORS)
if not os.path.isfile(campaign_path):
    if not stage_is("prep"):
        raise RuntimeError("no campaign.yaml: the prep stage has not run")
    # the one-point subset ledger the harness reads (H2O as the size-1 point)
    rpp.write_json(os.path.join(SHARED, "subset_index_log.json"),
                   {"jsd/1": {"chosen_indices": [0], "metric_value": 0.0,
                              "point_kinds": ["ae"], "point_names": ["h2o"],
                              "tag": "bin01"}})
    with open(campaign_path, "w") as _f:
        yaml.safe_dump(campaign, _f, sort_keys=False)
with open(campaign_path) as _f:
    _on_disk = yaml.safe_load(_f)
assert _on_disk == campaign, "campaign.yaml is not the configuration this notebook builds"
cfg = load_grid_config(campaign_path)
validate_grid_semantics(cfg, get_domain_profile(cfg.domain_profile))
require_explicit_bh76_mode(campaign_path)
print(f"campaign: {len(cfg.sweep.arch)} swept archs, {cfg.inputs.basis} / grid "
      f"{cfg.inputs.grid_level} / density fitting {cfg.inputs.density_fit} / "
      f"seed {cfg.inputs.seed_xc}")
""")


def cell_run_dir():
    return code("""
# The run directory: made once by the preparation's dry-run submit, reused by
# every later job (the harness layout <run>/pretrain/<arch> is what the
# training gate reads the certificate waiver from).
import subprocess

_runs = (sorted(Path(SHARED, "runs").glob("run_*"))
         if os.path.isdir(os.path.join(SHARED, "runs")) else [])
if _runs:
    RUN_DIR = str(_runs[-1])
elif stage_is("prep"):
    _proc = subprocess.run(
        [sys.executable, "-m", "xcquinox.pipeline.cluster", "submit",
         campaign_path, "--partition", "local", "--stages", "pretrain"],
        capture_output=True, text=True, check=True)
    RUN_DIR = [ln.split("run dir = ", 1)[1].strip()
               for ln in (_proc.stdout + _proc.stderr).splitlines()
               if "run dir = " in ln][-1]
else:
    raise RuntimeError("no run directory: the prep stage has not run")
assert os.path.isfile(os.path.join(RUN_DIR, "resolved_config.yaml"))
print(f"run dir: {RUN_DIR}")
""")


def cell_datagen():
    return code("""
# Pretraining data at the run identity (the harness's datagen stage: one file
# per parent density, PBE for the GGA arms and SCAN for the meta-GGA arms).
from xcquinox.pipeline.cluster import _datagen

if stage_is("prep"):
    _t0 = time.time()
    _rc = _datagen.main([RUN_DIR])
    TIMINGS["datagen"] = time.time() - _t0
    assert _rc in (0, None), _rc
    for _m in sorted(Path(cfg.pretrain.data_dir).glob("*.manifest.json")):
        _man = json.loads(_m.read_text())
        print(f"{_m.name}: basis {_man.get('basis')}, grid {_man.get('grid_level')}, "
              f"density fitting {_man.get('density_fit')}")
else:
    print("skipped: not the prep stage")
""")


def cell_resolve():
    return code("""
# THE identity every model is built at: the architecture with the run's
# polarization override and its own model block applied (rpp.resolve, through
# apply_run_config, the harness's own resolution). A GGA network is built
# under the v9 letter's block, the published x2 gate; a meta-GGA network
# under the same block without the gate, since its own gate already carries
# x2. The pretraining spec is the harness's own (pretrain_spec_from_config),
# every field read from the campaign's pretrain block.
from xcquinox.pipeline.cluster._pretrain import pretrain_spec_from_config


def resolve_arch(name):
    return rpp.resolve(name, cfg)


def make_pretrain_spec(arch_name):
    return pretrain_spec_from_config(rpp.cfg_for(arch_name, cfg),
                                     resolve_arch(arch_name),
                                     pretrain_checkpoint_dir(RUN_DIR, arch_name))


for _a in ARCH_NAMES:
    resolve_arch(_a)   # every architecture resolves before any work starts
print(f"{len(ARCH_NAMES)} architectures resolve under the run configuration")
""")


def cell_library_pretrain():
    return code("""
# Every architecture without a donor is pretrained here, one child process
# each, PREP_WORKERS at a time (default 2), each child pinned to its own
# share of the node's cores; a failed child is recorded and the next
# architecture starts.
from concurrent.futures import ThreadPoolExecutor
import pickle
import queue

if stage_is("prep"):
    _library = [a for a in ARCH_NAMES if a not in DONORS]
    _todo = [a for a in _library if not os.path.isfile(
        os.path.join(pretrain_checkpoint_dir(RUN_DIR, a), "xnet.eqx"))]
    _spec_dir = os.path.join(SHARED, "pretrain_specs")
    os.makedirs(_spec_dir, exist_ok=True)
    _child = (
        "import pickle, sys\\n"
        "import xcquinox.pipeline as pipeline\\n"
        "with open(sys.argv[1], 'rb') as f:\\n"
        "    spec = pickle.load(f)\\n"
        "pipeline.run_pretrain(spec)\\n")

    _workers = int(os.environ.get("PREP_WORKERS", "2"))
    _cores = sorted(os.sched_getaffinity(0))
    _share = max(1, len(_cores) // _workers)
    _slots = queue.Queue()
    for _i in range(_workers):
        _slots.put(_cores[_i * _share:(_i + 1) * _share] or _cores)

    def _pretrain_one(arch):
        _p = os.path.join(_spec_dir, f"{arch}.pkl")
        with open(_p, "wb") as _f:
            pickle.dump(make_pretrain_spec(arch), _f)
        _cpus = _slots.get()
        try:
            _rc = rpp.run_child([sys.executable, "-c", _child, _p], cpus=_cpus,
                                log_path=os.path.join(SHARED, "logs", f"{arch}.pretrain.log"))
        finally:
            _slots.put(_cpus)
        if _rc == 0:
            prep_ok(arch)
        else:
            prep_fail(arch, "pretrain", f"child exit {_rc}; log "
                      f"{os.path.join(SHARED, 'logs', arch + '.pretrain.log')}")
        return arch, _rc

    print(f"library pretraining: {len(_todo)} to run, {len(_library) - len(_todo)} "
          f"cached, {_workers} workers")
    _t0 = time.time()
    with ThreadPoolExecutor(max_workers=_workers) as _ex:
        for _arch, _rc in _ex.map(_pretrain_one, _todo):
            print(f"  {_arch}: {'done' if _rc == 0 else f'FAILED (rc {_rc})'}")
    TIMINGS["library pretrain"] = time.time() - _t0
else:
    print("skipped: not the prep stage")
""")


def cell_refs_gate(what):
    return code(f"""
# The {what} references are made by the preparation only; a later job
# requires them on disk (the driver below skips every reference it finds).
REFS_MAY_COMPUTE = stage_is("prep")
print(f"{what} references: {{'computed where missing' if REFS_MAY_COMPUTE else 'read from disk'}}")
""")


def cell_corpus_refs_guard():
    return code("""
if not REFS_MAY_COMPUTE:
    _missing = [s.name for s in corpus_specs
                if not os.path.isfile(os.path.join(ext_data_dir, f"{s.name}.npz"))]
    if _missing:
        raise RuntimeError(f"corpus references missing {_missing}: the prep stage has not finished")
""")


def cell_pt_refs_guard():
    return code("""
if not REFS_MAY_COMPUTE:
    _missing = [s.name for s in all_points
                if not os.path.isfile(os.path.join(SHARED, "pt_refs", f"{s.name}.npz"))]
    if _missing:
        raise RuntimeError(f"PT references missing {_missing}: the prep stage has not finished")
""")


def cell_val_refs():
    return code("""
# The manifest validation species' references, prep stage only: their SCAN
# seeds primed into the shared cache (the in-loop check refuses a
# scan-seeded spec whose validation species lack cached seeds -- without
# this priming every meta-GGA arm dies at its first validate boundary),
# then their density references at the production identity from the same
# (T)-lambda, orbital-unrelaxed driver as the training corpus (cell 19's
# _ccsd_t_relaxed), stamped with the method and the lock like every
# reference npz.
_t0 = time.time()
_val_manifest = json.loads(Path(
    rpp.REPO, "xcquinox", "pipeline", "data",
    "si_letter_validation.json").read_text())
_val_refs_dir = os.path.join(RUN_DIR, "val_refs")
os.makedirs(_val_refs_dir, exist_ok=True)
_seed_sources = sorted({
    rpp.make_solver(resolve_arch(_a), IDENT,
                    seed_cache_dir=SEED_CACHE_DIR).seed_source
    for _a in ARCH_NAMES})


def _val_mol_spec(row):
    # The resolver's own output, NO external_data_path forced in: on a
    # fresh run dir the reference npz does not exist yet, and a spec that
    # points at a missing external file makes the seed-priming precompute
    # refuse to load it. The staging in the train-specs cell (which runs
    # after this cell has written every reference) is where the
    # unconditional pointer belongs.
    from xcquinox.pipeline.cluster.spec_builder import _manifest_val_mol_spec
    return _manifest_val_mol_spec(
        row, basis=BASIS, grid_level=GRID_LEVEL,
        val_refs_dir=_val_refs_dir)


for _row in tqdm(_val_manifest["species"], desc="val seeds",
                 dynamic_ncols=True):
    _mspec = _val_mol_spec(_row)
    for _src in _seed_sources:
        pipeline.precompute_fixed_density_data(
            _mspec,
            required_keys=("rho_grid", "sigma_grid", "grid_weights",
                           "E_non_xc"),
            descriptors=(), orientation_lock_strength=ORIENTATION_LOCK,
            seed_source=_src, seed_cache_dir=SEED_CACHE_DIR,
            seed_density_fit=bool(IDENT["density_fit"]),
            seed_allow_generate=True)

for _row in tqdm(_val_manifest["species"], desc="val CCSD(T) refs",
                 dynamic_ncols=True):
    _path = os.path.join(_val_refs_dir, f"{_row['name']}.npz")
    if os.path.isfile(_path):
        continue
    _mspec = _val_mol_spec(_row)
    # the RESOLVED spec's geometry string (the manifest row's "geometry" is
    # a provenance dict: source + index, not coordinates)
    mol = gto.M(atom=_mspec.atom, basis=BASIS,
                charge=_mspec.charge, spin=_mspec.spin, verbose=0)
    # A species whose (T)-lambda solve does not converge at this footing
    # (observed: the quartet TS RKT17 at def2-svp) is DEMOTED to
    # energy-only validation: no density npz is written, the metric's
    # density term averages over the reference-carrying species, and the
    # coverage counts state the demotion. No npz means the next run retries
    # -- a larger footing may converge where this one stalls. The training
    # corpus's own driver stays untouched (its species are all measured to
    # converge under its escalation).
    try:
        dm_store, dm_total, _dm_ccsd_total, E_ccsd_t, _t1 = _ccsd_t_relaxed(
            mol, _row["name"])
    except AssertionError as _exc:
        print(f"val ref DEMOTED to energy-only ({_row['name']}): {_exc}")
        continue
    _require_electron_count(dm_store, mol, _path)
    _probe = pipeline.precompute_fixed_density_data(
        pipeline.MoleculeSpec(
            name=f"{_row['name']}_probe", atom=_mspec.atom,
            basis=BASIS, charge=_mspec.charge, spin=_mspec.spin,
            atom_composition=_mspec.atom_composition, grid_level=GRID_LEVEL),
        orientation_lock_strength=ORIENTATION_LOCK)
    _ao = np.asarray(_probe["ao_grid"])
    _w = np.asarray(_probe["grid_weights"])
    _rho = np.einsum("ij,pi,pj->p", dm_total, _ao, _ao)
    assert abs(float(np.dot(_rho, _w))
               - mol.nelectron) / mol.nelectron < 0.01, _row["name"]
    np.savez(
        _path,
        dm_target=dm_store,
        rho_ref_grid=_rho,
        ref_density_method="ccsd(t)",
        E_ref_literature=float(E_ccsd_t),
        grid_level_used=GRID_LEVEL,
        basis_used=BASIS,
        grid_weights=_w,
        t1_diagnostic=_t1,
        ccsd_converged=True,
        density_fit_used=False,
        orientation_lock_strength=ORIENTATION_LOCK,
    )
TIMINGS["val refs"] = time.time() - _t0
""")


def cell_pt_specs_save():
    return code("""
# The path points travel to the validation children as a pickle of their
# MoleculeSpecs (written by the preparation, read by every readout).
import pickle

PT_SPECS_PATH = os.path.join(SHARED, "pt_specs.pkl")
if stage_is("prep") and not os.path.isfile(PT_SPECS_PATH):
    _tmp = PT_SPECS_PATH + ".tmp"
    with open(_tmp, "wb") as _f:
        pickle.dump(list(all_points), _f)
    os.replace(_tmp, PT_SPECS_PATH)
print(f"path points: {len(all_points)} ({PT_SPECS_PATH})")
""")


def cell_certificates():
    return code("""
# Fidelity certificates on the full test set (fidelity.build_oracle_set: the
# free atoms of BH76 / W4-11, the DFS set at the network's rung, H2O, N2, and
# CH4), each network under its own model block. A donor carries its own
# certificate and is not certified again. Under the enforced gate a FAIL is a
# preparation failure: that network does not enter training, and it is refit
# alone at a new pretrain.seed.
if stage_is("prep"):
    _cfg_resolved = load_resolved_run_config(RUN_DIR)
    _t0 = time.time()
    for _arch in ARCH_NAMES:
        if _arch in DONORS:
            continue
        _ck = pretrain_checkpoint_dir(RUN_DIR, _arch)
        if not os.path.isfile(os.path.join(_ck, "xnet.eqx")):
            continue   # its pretraining failure is already recorded
        if not os.path.isfile(os.path.join(_ck, "fidelity_certificate.json")):
            try:
                fidelity_lib.fidelity_certificate(
                    rpp.cfg_for(_arch, _cfg_resolved), RUN_DIR, _arch)
                print(f"{_arch}: certificate written")
            except Exception as _exc:  # noqa: BLE001 -- recorded, the run goes on
                prep_fail(_arch, "certificate", f"{type(_exc).__name__}: {_exc}")
                continue
        _ok, _why = rpp.admitted(cfg, RUN_DIR, _arch)
        if _ok:
            prep_ok(_arch)
        else:
            prep_fail(_arch, "certificate", _why)
    TIMINGS["certificates"] = time.time() - _t0
else:
    print("skipped: not the prep stage")
""")


def cell_train_specs():
    return code("""
# The training specs of both prongs (identical but for the checkpoint
# directory): the Letter pathway at the run identity, the per-rung seed,
# 100 epochs, a resume checkpoint after every epoch. Validation is the
# executed protocol (dfs_step8.v9_dfs_letter_parity): the manifest set,
# every 10 epochs, patience 8, selected on MAE + sqrt(20) * the density
# deviation, val_best saved beside the final model.
import pickle
from xcquinox.pipeline.cluster.grid_config import pretrain_checkpoint_for
from xcquinox.pipeline.train import _DEFAULT_CHANNEL_WEIGHTS, _training_groups

CHANNEL_WEIGHTS = {"loss_AE": 1.0, "loss_BH76": 1.0, "loss_IP13": 1.0,
                   "loss_rho": 20.0, "loss_vxc": 0.0, "loss_Eatom": 0.01}
assert set(CHANNEL_WEIGHTS) == set(_DEFAULT_CHANNEL_WEIGHTS)
TARGETS = {
    **{s: ATOM_ANCHORS[s] for s in ATOM_ANCHORS},
    "Li+": ATOM_ANCHORS["Li"], "C+": ATOM_ANCHORS["C"],
    "h2o": AE_HA,
    **{n: 0.0 for n in ("HO", "N2", "HF", "CH3", "n2ohts", "RKT11", "hf2ts")},
}

# The manifest validation set, staged: the reactions VERBATIM to the JSON
# the in-loop check reads, the species through the package's own manifest
# resolver (g2_xyz frames, unit atoms, held-out-pool barrier species). The
# resolver attaches external_data_path ONLY where the reference npz exists
# by spec-build time: a species demoted by the val-refs cell (its
# (T)-lambda solve did not converge at this footing) validates energy-only,
# which is exactly the metric's own rule for a species without a reference.
from xcquinox.pipeline.cluster.spec_builder import _manifest_val_mol_spec

_manifest = json.loads(Path(
    rpp.REPO, "xcquinox", "pipeline", "data",
    "si_letter_validation.json").read_text())
VAL_REFS_DIR = os.path.join(RUN_DIR, "val_refs")
os.makedirs(VAL_REFS_DIR, exist_ok=True)
VAL_REACTIONS_PATH = os.path.join(RUN_DIR, "validation",
                                  "val_reactions.json")
os.makedirs(os.path.dirname(VAL_REACTIONS_PATH), exist_ok=True)
with open(VAL_REACTIONS_PATH, "w") as _fh:
    json.dump(list(_manifest["reactions"]), _fh, indent=2)


def _val_spec(row):
    return _manifest_val_mol_spec(
        row, basis=IDENT["basis"], grid_level=IDENT["grid_level"],
        val_refs_dir=VAL_REFS_DIR)


VAL_SPECS = tuple(_val_spec(_r) for _r in _manifest["species"])
print(f"staged {len(VAL_SPECS)} validation species and "
      f"{len(_manifest['reactions'])} reactions from the manifest; "
      f"{sum(1 for _m in VAL_SPECS if _m.external_data_path)} with "
      f"references attached")


def make_train_spec(arch_name, prong):
    arch = resolve_arch(arch_name)
    solver = rpp.make_solver(arch, IDENT, seed_cache_dir=SEED_CACHE_DIR)
    return pipeline.TrainingSpec.from_dicts(
        molecules=tuple(corpus_specs),
        targets=TARGETS,
        atom_energies=dict(ATOM_ANCHORS),
        loss_name="L6_letter_parity",
        loss_kwargs={
            "bh76_reactions": [
                *[{"name": _r["name"], "reactants": tuple(_r["reactants"]),
                   "products": (_r["ts_species"],),
                   "coeffs": (-1.0,) * len(_r["reactants"]) + (1.0,),
                   "e_rxn_ref": _r["barrier_ref"] / KCAL_PER_HA}
                  for _r in DFS_BH76_REACTIONS],
                {"name": "h2o", "reactants": ("h2o",), "products": ("H", "O"),
                 "coeffs": (-1.0, 2.0, 1.0), "e_rxn_ref": AE_HA},
            ],
            "ip13_pairs": [
                {"name": _p["name"], "neutral": _p["neutral"],
                 "cation": _p["cation"], "ip_ref": _p["ip_ref"] / KCAL_PER_HA}
                for _p in DFS_IP13_PAIRS],
            "aux_only_names": ("CH3", "HF", "HO", "N2", "RKT11", "h2o",
                               "hf2ts", "n2ohts"),
            "regularize_atom_syms": ("C", "F", "H", "Li", "N", "O"),
            "h_species": ("H", "Li"),
            "radical_species": ("HO",),
            "solver_config": solver,
            "vxc_weight": 0.01,
            "density_weight": 0.1,
            "density_per_electron": True,
        },
        arch=arch,
        n_steps=IDENT["epochs"],
        lr_start=1.0e-4, lr_end=1.0e-7, lr_decay_start=0.5,
        grad_clip=1.0, weight_decay=1.0e-6, seed=42,
        solver_config=solver,
        update_scheme="per_molecule",   # prong B's child averages the same groups
        optimizer="adam_plateau", plateau_patience=10, plateau_factor=0.1,
        seed_mix_atomic=True, respect_sc_flag=False, nonsc_weight=0.01,
        pad_group_to_common_shape=True, superset_assembly=False,
        channel_weights=dict(CHANNEL_WEIGHTS),
        val_frac=0.2, validate_every=int(IDENT.get("validate_every", 10)),
        patience=8, early_stop_min_delta=0.1,
        validation_density_weight=20.0,
        validation_molecules=tuple(VAL_SPECS),
        validation_reactions_path=VAL_REACTIONS_PATH,
        checkpoint_every=1,
        pbe_anchor_weight=0.0, require_atom_anchors=False,
        balancing=GradNormConfig(alpha=1.5),
        pretrain_checkpoint=pretrain_checkpoint_for(cfg, RUN_DIR, arch_name),
        checkpoint_dir=os.path.join(WORK_ROOT_TOP, f"prong_{prong}", "train", arch_name),
    )


def spec_path(arch_name, prong):
    return os.path.join(SHARED, "specs", prong, f"{arch_name}.pkl")


_written = 0
for _arch in ARCH_NAMES:
    # a spec is written only for a network the certificate admits (a donor
    # through its own certificate)
    _ok, _why = rpp.admitted(cfg, RUN_DIR, _arch)
    if not _ok:
        if _arch not in PREP_FAILED:
            prep_fail(_arch, "certificate", _why)
        continue
    for _prong in ("A", "B"):
        _p = spec_path(_arch, _prong)
        if os.path.isfile(_p):
            continue
        os.makedirs(os.path.dirname(_p), exist_ok=True)
        with open(_p + ".tmp", "wb") as _f:
            pickle.dump(make_train_spec(_arch, _prong), _f)
        os.replace(_p + ".tmp", _p)
        _written += 1
_spec0 = make_train_spec(ARCH_NAMES[0], PRONG)
N_GROUPS = len(_training_groups(_spec0))
assert N_GROUPS == 12, N_GROUPS
print(f"specs written: {_written}; {N_GROUPS} groups x {_spec0.n_steps} epochs; "
      f"preparation failures: {sorted(PREP_FAILED)}")
""")


def cell_train():
    return code("""
# The work queue. TRAIN_WORKERS workers (default 2) each claim the next
# pending architecture, train it in a child process, validate it in another
# (then the clone baseline, once per architecture across both prongs), record
# the result and claim the next. A failed child is recorded with its stage,
# exit code and log tail, and the worker moves on at once; a wall-clock
# interruption returns the architecture to pending for the next job. Each
# worker's children are pinned to its own share of the node's cores.
import threading

LEDGER = rpp.Ledger(os.path.join(PRONG_ROOT, "ledger.json"))
if stage_is("train"):
    # the job's SIGTERM (forwarded by the driver to this kernel's process
    # group, children included) stops further claims instead of ending the
    # kernel, so every interrupted architecture is recorded before the cell
    # returns
    rpp.install_term_handler()
    LEDGER.ensure(ARCH_NAMES, failed={a: v["stage"] for a, v in PREP_FAILED.items()})
    if os.environ.get("REGISTRY_PT_RETRY_FAILED") == "1":
        print(f"retrying failed: {LEDGER.reset_failed()}")
    _back = LEDGER.reclaim_stale(1800.0, live_jobs=rpp.live_slurm_jobs(), own_job=JOB_ID)
    if _back:
        print(f"reclaimed from jobs no longer running: {_back}")

    _pt_refs_dir = os.path.join(SHARED, "pt_refs")

    def stages_for(arch):
        _spec = spec_path(arch, PRONG)
        _train_dir = os.path.join(PRONG_ROOT, "train", arch)
        _readout = os.path.join(PRONG_ROOT, "readout", arch)
        _vb_readout = os.path.join(PRONG_ROOT, "readout_val_best", arch)
        _clone = os.path.join(SHARED, "clone_readout", arch)
        if PRONG == "A":
            _train = [sys.executable, "-m", "xcquinox.pipeline._train_one_spec",
                      _spec, "--device", "cpu", "--no-progress"]
        else:
            _train = [sys.executable, rpp.__file__, "train-accum", _spec]
        _ro = [sys.executable, rpp.__file__, "readout", "--spec", _spec,
               "--pt-specs", PT_SPECS_PATH, "--pt-refs", _pt_refs_dir]
        return [
            ("train", _train, None, os.path.join(_train_dir, "completion.json"), True),
            ("readout", _ro + ["--model", os.path.join(_train_dir, "model.eqx"),
                               "--out", _readout, "--label", f"prong_{PRONG}:{arch}"],
             None, os.path.join(_readout, "readout.json"), True),
            # the validation-best model gets its OWN out dir: the species
            # cache would otherwise serve the final model's rows to this
            # pass and report the final network's numbers as val_best's
            ("readout_val_best",
             _ro + ["--model", os.path.join(_train_dir, "model_val_best.eqx"),
                    "--out", _vb_readout,
                    "--label", f"prong_{PRONG}:{arch}:val_best"],
             None, os.path.join(_vb_readout, "readout.json"), True),
            ("clone_readout", _ro + ["--model", "clone", "--out", _clone,
                                     "--label", f"clone:{arch}"],
             None, os.path.join(_clone, "readout.json"), False),
        ]

    # Two training classes: the standard architectures TRAIN_WORKERS at a
    # time, then the KANs ONE at a time with the whole node (each KAN trains
    # alone). REGISTRY_PT_ARCH_CLASS restricts a job to one class (a KAN-only
    # job on its own node, beside standard jobs).
    _classes = ([os.environ["REGISTRY_PT_ARCH_CLASS"]]
                if os.environ.get("REGISTRY_PT_ARCH_CLASS") else list(rpp.ARCH_CLASSES))
    assert set(_classes) <= set(rpp.ARCH_CLASSES), _classes
    _cores = sorted(os.sched_getaffinity(0))
    _t0 = time.time()
    for _cls in _classes:
        if rpp.STOP.is_set():
            print(f"the job is ending; class {_cls} not started")
            break
        _names = [a for a in ARCH_NAMES if rpp.arch_class(ARCH_CFGS[a]) == _cls]
        _n_workers = 1 if _cls == "kan" else int(os.environ.get("TRAIN_WORKERS", "2"))
        _share = max(1, len(_cores) // _n_workers)
        print(f"class {_cls}: {len(_names)} architectures, {_n_workers} worker(s), "
              f"{_share} cores each")
        _threads = []
        for _i in range(_n_workers):
            _cpus = _cores[_i * _share:(_i + 1) * _share] or _cores
            _th = threading.Thread(
                target=rpp.run_worker, args=(LEDGER, stages_for),
                kwargs=dict(job=JOB_ID, worker=f"{JOB_ID}:{_cls}{_i}", host=HOST,
                            log_dir=os.path.join(PRONG_ROOT, "logs"), cpus=_cpus,
                            accept=_names, stop=rpp.STOP),
                daemon=True)
            _th.start()
            _threads.append(_th)
        for _th in _threads:
            _th.join()
    TIMINGS["train stage"] = time.time() - _t0
    print(json.dumps(LEDGER.summary()["counts"]))
else:
    print("skipped: not the train stage")
""")


def cell_assemble():
    return code("""
# Result tables from every validation present (idempotent; every train job
# ends here, so the tables always describe the queue as it stands).
if stage_is("train"):
    _res = rpp.assemble(PRONG_ROOT, clone_root=os.path.join(SHARED, "clone_readout"),
                        ledger=LEDGER)
    print(f"readouts: {_res['n_readouts']}; clone readouts: {_res['n_clone_readouts']}")
    _cols = ("arch", "state", "mae_train_kcal", "pt_err_kcal", "eps_mean_corpus",
             "ed_published", "clone_mae_train_kcal", "pbe_mae_train_kcal")

    def _fmt(v):
        return f"{v:.4g}" if isinstance(v, float) else str(v)

    print(" | ".join(_cols))
    for _row in _res["summary"]:
        print(" | ".join(_fmt(_row.get(c)) for c in _cols))
    print(f"tables: {os.path.join(PRONG_ROOT, 'results')}")
    print(f"timings: {TIMINGS}")
else:
    print("skipped: not the train stage")
""")


def cell_close(prong):
    return md(f"""
## Outputs and remaining deviations

Prong {prong} writes under its own tree (`prong_{prong}/`): `train/<arch>/`
(the final and best-loss networks, losses, the per-update log, the resume set
while running), `readout/<arch>/` (`species/<name>.json` and `.npz` per
species as soon as each SCF finishes: energies, the SCF trace and convergence,
the density matrix and the density on the grid, the CCSD(T) density and the
density error; `readout.json` assembled from them), `ledger.json` (the queue
and every architecture's history), `logs/`, and `results/` (`summary.csv`,
`reactions.csv`, `density.csv`, `status.json`). The clone baselines are under
`shared/clone_readout/`, shared with the other prong.

Deviations from the DFS Letter that remain at this identity: the tail weights
run over all 25 cycles (the package's tail machinery cannot express the
paper's skipped early window); the seed mixture draws beta from U(0.5, 1), the
executed dpyscf script's form; no validation manifest exists for this corpus,
so no in-loop validation or validation-best checkpoint is taken; the corpus
is the DFS miniature, not the DFS training set; the readout's energy term for
the combined score is the paper-form WTMAD-2 over the six training reactions,
not GMTKN55.
""")


def build_cells(prong):
    if prong not in ("A", "B"):
        raise ValueError(f"prong must be 'A' or 'B', got {prong!r}")
    tb = _tutorial_builder()
    cells = [
        cell_intro(prong),
        cell_setup(prong),
        tb.build_cell_04_imports(),
        cell_architectures(),
        cell_campaign(),
        cell_run_dir(),
        cell_datagen(),
        cell_resolve(),
        cell_library_pretrain(),
        tb.build_cell_18b_staging(),
        cell_refs_gate("corpus"),
        cell_corpus_refs_guard(),
        tb.build_cell_19_ccsd_refs(),
        tb.build_cell_28_paths(5),
        cell_refs_gate("path-point"),
        cell_pt_refs_guard(),
        tb.build_cell_29_pt_ccsd(),
        cell_val_refs(),
        cell_pt_specs_save(),
        cell_certificates(),
        cell_train_specs(),
        cell_train(),
        cell_assemble(),
        cell_close(prong),
    ]
    for idx, cell in enumerate(cells, start=1):
        cell["id"] = f"cell_{idx:02d}"
    return cells


def write_notebook(output_path, prong):
    nb = nbf.v4.new_notebook(
        cells=build_cells(prong),
        metadata={"kernelspec": {"display_name": "Python 3", "language": "python",
                                 "name": "python3"},
                  "language_info": {"name": "python"}})
    nbf.validate(nb)
    with open(output_path, "w") as f:
        nbf.write(nb, f)
    print(f"wrote {output_path} ({len(nb.cells)} cells)")
    return output_path
