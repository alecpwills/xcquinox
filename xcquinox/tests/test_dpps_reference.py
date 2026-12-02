"""The r2SCAN reference records of ``xcquinox.dpps.reference``: the grid
quantities against their integrals, and the stored energy against an
independent self-consistent calculation."""
import numpy as np
import pytest
from ase import Atoms
from pyscf import dft, gto

from xcquinox.dpps import reference


def test_grid_arrays_integrate_to_the_electron_count_and_kinetic_energy():
    """sum w rho = N and sum w tau = tr(dm T) (tau = (1/2) sum |grad phi|^2),
    on a closed shell (restricted dm) and an open shell (unrestricted)."""
    for atom, spin, cls in (("O 0 0 0; H 0 0.76 0.59; H 0 -0.76 0.59", 0, dft.RKS),
                            ("O 0 0 0; H 0 0 0.97", 1, dft.UKS)):
        mol = gto.M(atom=atom, basis="def2-svp", spin=spin, verbose=0)
        mf = cls(mol)
        mf.xc = "r2scan"
        mf.grids.level = 3
        mf.kernel()
        dm = mf.make_rdm1()
        arr = reference.grid_arrays(mol, dm, mf.grids.coords, mf.grids.weights)
        w = arr["weights"].astype(np.float64)
        assert abs(np.sum(w * (arr["rho_a"] + arr["rho_b"])) - mol.nelectron) <= 1e-4
        dm_total = dm if dm.ndim == 2 else dm[0] + dm[1]
        t_s = np.einsum("ij,ji->", dm_total, mol.intor("int1e_kin"))
        assert np.isclose(np.sum(w * (arr["tau_a"] + arr["tau_b"])), t_s, rtol=1e-4)


def test_reference_energy_is_the_plain_r2scan_energy(tmp_path):
    """The H atom's stored e_tot equals an independent UKS r2SCAN energy; a
    second call returns the stored record untouched; with the orientation
    lock on the C atom, e_tot_scf - e_tot is the lock's own energy."""
    h = reference.run_reference("H", Atoms("H", positions=[(0, 0, 0)]), 0, 1,
                                tmp_path / "out", tmp_path / "cache", basis="def2-svp")
    mf = dft.UKS(gto.M(atom="H 0 0 0", basis="def2-svp", spin=1, verbose=0))
    mf.xc = "r2scan"
    mf.grids.level = 3
    mf.kernel()
    with np.load(h) as z:
        assert abs(float(z["e_tot"]) - mf.e_tot) <= 1e-7
    stamp = h.stat().st_mtime_ns
    reference.run_reference("H", Atoms("H", positions=[(0, 0, 0)]), 0, 1,
                            tmp_path / "out", tmp_path / "cache", basis="def2-svp")
    assert h.stat().st_mtime_ns == stamp
    c = reference.run_reference("C", Atoms("C", positions=[(0, 0, 0)]), 0, 2,
                                tmp_path / "out", tmp_path / "cache", basis="def2-svp",
                                orientation_lock_strength=3e-5)
    with np.load(c) as z:
        assert abs(float(z["lock_energy"])) > 1e-9
        assert abs(float(z["e_tot_scf"]) - float(z["e_tot"]) - float(z["lock_energy"])) <= 1e-9


def test_open_shell_grid_arrays_match_the_occupied_orbitals():
    """Triplet CH2: every per-channel density, gradient invariant (sigma_ab
    with its sign), and kinetic-energy density against a direct evaluation
    from the occupied orbitals."""
    mol = gto.M(atom="C 0 0 0; H 0 0.9 0.6; H 0 -0.9 0.6", basis="def2-svp", spin=2, verbose=0)
    mf = dft.UKS(mol)
    mf.xc = "r2scan"
    mf.kernel()
    arr = reference.grid_arrays(mol, mf.make_rdm1(), mf.grids.coords, mf.grids.weights)
    ao = mol.eval_gto("GTOval_sph_deriv1", mf.grids.coords)
    want, grads = {}, []
    for s, lab in ((0, "a"), (1, "b")):
        phi = np.einsum("xgi,ij->xgj", ao, mf.mo_coeff[s][:, mf.mo_occ[s] > 0])
        want["rho_" + lab] = np.einsum("gj,gj->g", phi[0], phi[0])
        grads.append(2 * np.einsum("gj,xgj->xg", phi[0], phi[1:4]))
        want["tau_" + lab] = 0.5 * np.einsum("xgj,xgj->g", phi[1:4], phi[1:4])
    want["sigma_aa"] = np.einsum("xg,xg->g", grads[0], grads[0])
    want["sigma_ab"] = np.einsum("xg,xg->g", grads[0], grads[1])
    want["sigma_bb"] = np.einsum("xg,xg->g", grads[1], grads[1])
    for key, value in want.items():
        assert np.allclose(arr[key], value, rtol=1e-6, atol=1e-12), key


def test_a_record_of_another_identity_is_refused(tmp_path):
    """A stored record is reused only for the identity it was made with."""
    h = Atoms("H", positions=[(0, 0, 0)])
    reference.run_reference("H", h, 0, 1, tmp_path / "out", tmp_path / "cache", basis="def2-svp")
    with pytest.raises(ValueError, match="requested"):
        reference.run_reference("H", h, 0, 1, tmp_path / "out", tmp_path / "cache",
                                basis="def2-tzvp")
