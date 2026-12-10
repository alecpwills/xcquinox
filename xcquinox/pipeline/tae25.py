"""MSR-ACC/TAE25: 73,040 CCSD(T)/CBS (W1-F12) total atomization energies.

Ehlert et al., "Accurate Chemistry Collection: Coupled cluster atomization
energies for broad chemical space", arXiv:2506.14492; data on Zenodo, record
17629321, under the Community Data License Agreement - Permissive 2.0 (which
requires the licence text to accompany any redistributed copy of the data).
Closed-shell, neutral, covalently bound molecules of up to five non-hydrogen
atoms from H to Ar; the canonical split is ``train`` / ``valid`` (99 / 1), the
overlap with W4-17 and GMTKN55 removed by the providers.

Each Zenodo zip holds one QCSchema molecule per file,
``msr-acc/tae25/<sha1>.json``: ``symbols``, ``geometry`` (bohr, the QCSchema
unit), ``molecular_charge``, ``molecular_multiplicity``, and ``extras`` with
``tae@w1-f12`` (hartree, the reference label), its components, and the
providers' own atomization energies at other levels (``tae@r2scan/def2-qzvp``,
...). The atomization energy is ``TAE = sum_A n_A E(A) - E(M)`` with every
atom in its ground-state multiplicity (:data:`ATOM_MULTIPLICITY`).

The zips are read in place with the standard library; no data is shipped
with the package.
"""
from __future__ import annotations

import hashlib
import json
import zipfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Mapping, Sequence

import numpy as np

#: The Zenodo record the data are read from.
ZENODO_RECORD = "17629321"
#: md5 of the three zips of record 17629321, as the record lists them.
ZIP_MD5 = {
    "all": "4fb7f17dbfa77e68a5b47e442bd829f4",
    "train": "d6e79f5b8143d0fcc8c4b59384b687b0",
    "valid": "47112418fbc9376bc4eb512b57007bd2",
}
#: The zips' file names on the record.
ZIP_NAME = {which: f"msr-acc_tae25_{which}.zip" for which in ZIP_MD5}
#: Ground-state multiplicities of the free atoms, as the dataset card lists them.
ATOM_MULTIPLICITY = {
    "H": 2, "Li": 2, "Be": 1, "B": 2, "C": 3, "N": 4, "O": 3, "F": 2,
    "Na": 2, "Mg": 1, "Al": 2, "Si": 3, "P": 4, "S": 3, "Cl": 2,
}
_MEMBER_PREFIX = "msr-acc/tae25/"


@dataclass(frozen=True)
class TAE25Record:
    """One molecule: ``key`` is the record's file stem (the SHA1 of its
    QCSchema document), ``geometry_bohr`` its ``(n, 3)`` coordinates in bohr,
    ``tae`` the W1-F12 atomization energy in hartree."""
    key: str
    name: str
    symbols: tuple
    atomic_numbers: tuple
    geometry_bohr: np.ndarray = field(repr=False)
    charge: int
    multiplicity: int
    tae: float
    extras: Mapping = field(repr=False)

    @property
    def spin(self) -> int:
        """``2S = N_alpha - N_beta`` (the pyscf convention)."""
        return self.multiplicity - 1

    @property
    def n_heavy(self) -> int:
        return sum(1 for s in self.symbols if s != "H")

    def composition(self) -> Counter:
        return Counter(self.symbols)

    def reference(self, method: str) -> float:
        """The providers' atomization energy at ``method`` (hartree), e.g.
        ``"w1-f12"`` or ``"r2scan/def2-qzvp"``."""
        return float(self.extras["tae@" + method])

    def atoms_angstrom(self):
        """ASE ``Atoms`` in angstrom, converted with pyscf's own bohr, so a
        pyscf molecule built from it with ``unit="angstrom"`` returns the
        stored bohr coordinates to rounding (2e-15 bohr over the valid split)."""
        from ase import Atoms
        from pyscf.lib import param
        return Atoms(list(self.symbols), positions=self.geometry_bohr * param.BOHR)


def _record(key: str, doc: dict) -> TAE25Record:
    symbols = tuple(doc["symbols"])
    geometry = np.asarray(doc["geometry"], dtype=np.float64).reshape(-1, 3)
    if geometry.shape[0] != len(symbols):
        raise ValueError(f"record {key}: {len(symbols)} symbols, {geometry.shape[0]} positions")
    extras = dict(doc["extras"])
    return TAE25Record(
        key=key, name=str(doc["name"]), symbols=symbols,
        atomic_numbers=tuple(int(z) for z in doc["atomic_numbers"]),
        geometry_bohr=geometry, charge=int(round(float(doc["molecular_charge"]))),
        multiplicity=int(doc["molecular_multiplicity"]), tae=float(extras["tae@w1-f12"]),
        extras=MappingProxyType(extras))


def verify_zip(path, which: str) -> None:
    """Check a downloaded zip against the record's md5; a mismatch raises
    ``ValueError``."""
    if which not in ZIP_MD5:
        raise ValueError(f"which must be one of {tuple(ZIP_MD5)}, got {which!r}")
    digest = hashlib.md5()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    if digest.hexdigest() != ZIP_MD5[which]:
        raise ValueError(f"{path}: md5 {digest.hexdigest()} is not the {which!r} zip "
                         f"of Zenodo record {ZENODO_RECORD} ({ZIP_MD5[which]})")


def read_tae25(path) -> list[TAE25Record]:
    """The records of a Zenodo zip, read in place, or of a directory it was
    extracted into (only ``msr-acc/tae25/*.json`` members are records); sorted
    by key."""
    path = Path(path)
    out = []
    if path.is_dir():
        files = sorted(p for p in path.rglob("*.json")
                       if p.parent.name == "tae25" and p.parent.parent.name == "msr-acc")
        if not files:
            raise ValueError(f"no records under {path}")
        for f in files:
            out.append(_record(f.stem, json.loads(f.read_text())))
    else:
        with zipfile.ZipFile(path) as z:
            names = sorted(n for n in z.namelist()
                           if n.startswith(_MEMBER_PREFIX) and n.endswith(".json"))
            if not names:
                raise ValueError(f"no records in {path}")
            for n in names:
                out.append(_record(Path(n).stem, json.loads(z.read(n))))
    return sorted(out, key=lambda r: r.key)


def atomization_coefficients(record: TAE25Record) -> dict:
    """Stoichiometric coefficients of the atomization reaction,
    ``TAE = sum_A n_A E(A) - E(M)``: the molecule (by key) at -1 and each
    element (by symbol) at its count, the form ``dpps.design.reaction_rows``
    takes."""
    coef = {record.key: -1.0}
    for el, n in sorted(record.composition().items()):
        coef[el] = float(n)
    return coef


def _stratum(record: TAE25Record) -> tuple:
    return (tuple(sorted(set(record.symbols))), record.n_heavy)


def stratified_subset(records: Sequence[TAE25Record], n: int, seed: int) -> list[TAE25Record]:
    """``n`` records drawn proportionally from the strata (element set,
    number of non-hydrogen atoms): each stratum receives the floor of its
    share and the remaining draws go to the largest remainders (ties broken
    by the stratum's order), and within a stratum the members are taken in a
    permutation seeded by ``seed`` of their key order. Deterministic; the
    result is sorted by key."""
    records = sorted(records, key=lambda r: r.key)
    if not 0 < n <= len(records):
        raise ValueError(f"n must be in [1, {len(records)}], got {n}")
    strata: dict = {}
    for r in records:
        strata.setdefault(_stratum(r), []).append(r)
    order = sorted(strata)
    sizes = np.array([len(strata[k]) for k in order], dtype=np.float64)
    share = n * sizes / sizes.sum()
    take = np.floor(share).astype(int)
    remainder = share - take
    extra = n - int(take.sum())
    for i in np.argsort(-remainder, kind="stable")[:extra]:
        take[i] += 1
    rng = np.random.default_rng(seed)
    out = []
    for k, m in zip(order, take):
        members = strata[k]
        out.extend(members[i] for i in rng.permutation(len(members))[:m])
    return sorted(out, key=lambda r: r.key)
