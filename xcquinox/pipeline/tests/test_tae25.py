"""The MSR-ACC/TAE25 loader (``xcquinox.pipeline.tae25``) on synthetic records
in the dataset's own layout: one QCSchema molecule per file under
``msr-acc/tae25/`` in a zip, geometry in bohr, the W1-F12 atomization energy
in ``extras``."""
import json
import zipfile

import numpy as np
import pytest
from pyscf import gto

from xcquinox.pipeline import tae25


def _doc(symbols, geometry, tae):
    numbers = {"H": 1, "C": 6, "N": 7, "O": 8}
    return {"schema_name": "qcschema_molecule", "symbols": symbols,
            "geometry": list(np.asarray(geometry, dtype=float).ravel()),
            "name": "".join(symbols), "molecular_charge": 0.0, "molecular_multiplicity": 1,
            "atomic_numbers": [numbers[s] for s in symbols],
            "extras": {"tae@w1-f12": tae, "tae@r2scan/def2-qzvp": tae + 0.001,
                       "atom-count:non-h": sum(s != "H" for s in symbols)}}


@pytest.fixture()
def dataset(tmp_path):
    rng = np.random.default_rng(0)
    docs = {}
    for k in range(40):
        heavy = ["C", "N", "O"][: 1 + k % 3]
        symbols = heavy + ["H"] * (1 + k % 4)
        docs[f"{k:040x}"] = _doc(symbols, rng.normal(size=(len(symbols), 3)) * 2.0,
                                 0.1 * (k + 1))
    path = tmp_path / "msr-acc_tae25_valid.zip"
    with zipfile.ZipFile(path, "w") as z:
        for key, doc in docs.items():
            z.writestr(f"msr-acc/tae25/{key}.json", json.dumps(doc))
    return path, docs


def test_records_round_trip_the_qcschema_documents(dataset, tmp_path):
    """Fields equal their documents; the angstrom geometry pyscf converts back
    is the stored bohr geometry exactly; an extracted directory reads the same
    records; the md5 of a foreign zip is refused."""
    path, docs = dataset
    records = tae25.read_tae25(path)
    assert [r.key for r in records] == sorted(docs)
    for r in records:
        doc = docs[r.key]
        assert list(r.symbols) == doc["symbols"] and r.tae == doc["extras"]["tae@w1-f12"]
        assert r.reference("r2scan/def2-qzvp") == doc["extras"]["tae@r2scan/def2-qzvp"]
        assert r.spin == 0 and r.n_heavy == doc["extras"]["atom-count:non-h"]
        atoms = r.atoms_angstrom()
        mol = gto.M(atom=list(zip(atoms.get_chemical_symbols(), map(tuple, atoms.get_positions()))),
                    unit="angstrom", basis="sto-3g", spin=sum(r.atomic_numbers) % 2, verbose=0)
        assert np.max(np.abs(mol.atom_coords() - r.geometry_bohr)) <= 1e-12
    out = tmp_path / "extracted"
    with zipfile.ZipFile(path) as z:
        z.extractall(out)
    (out / "metadata.json").write_text("{}")
    assert [(r.key, r.tae) for r in tae25.read_tae25(out)] == [(r.key, r.tae) for r in records]
    with pytest.raises(ValueError):
        tae25.verify_zip(path, "valid")


def test_atomization_coefficients_follow_the_card(dataset):
    """TAE = sum_A n_A E(A) - E(M), atoms in the card's ground states."""
    assert tae25.ATOM_MULTIPLICITY["C"] == 3 and tae25.ATOM_MULTIPLICITY["N"] == 4
    record = tae25.read_tae25(dataset[0])[5]
    coef = tae25.atomization_coefficients(record)
    energies = {record.key: -100.0, "C": -37.8, "N": -54.5, "O": -75.0, "H": -0.5}
    want = sum(energies[s] for s in record.symbols) - energies[record.key]
    assert np.isclose(sum(c * energies[k] for k, c in coef.items()), want)


def test_stratified_subset_is_proportional_and_deterministic(dataset):
    records = tae25.read_tae25(dataset[0])
    sub = tae25.stratified_subset(records, 13, seed=1)
    assert len({r.key for r in sub}) == 13
    assert [r.key for r in tae25.stratified_subset(records[::-1], 13, seed=1)] == \
        [r.key for r in sub]
    counts, picked = {}, {}
    for r in records:
        k = (tuple(sorted(set(r.symbols))), r.n_heavy)
        counts[k] = counts.get(k, 0) + 1
    for r in sub:
        k = (tuple(sorted(set(r.symbols))), r.n_heavy)
        picked[k] = picked.get(k, 0) + 1
    for k, n in counts.items():
        share = 13 * n / len(records)
        assert np.floor(share) <= picked.get(k, 0) <= np.ceil(share)
    with pytest.raises(ValueError):
        tae25.stratified_subset(records, len(records) + 1, seed=0)
