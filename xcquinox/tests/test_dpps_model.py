"""The DPPS functional (``xcquinox.dpps.model``): r2SCAN plus a correction
linear in its mesh values, through pyscfad's self-consistent field."""
import numpy as np
from pyscf import dft, gto
from pyscf.dft import libxc, numint

from xcquinox.dpps import basis, model


def _functional(scale, seed=0):
    rng = np.random.default_rng(seed)
    kf = basis.SplineAxis((0.0, 0.5, 1.0, 2.0, 4.0, 8.0))
    x3 = basis.SplineAxis((-1.0, -0.5, 0.0, 0.5, 1.0), extrapolate="linear")
    zeta2 = basis.SplineAxis((0.0, 0.25, 1.0))
    xb, cb = basis.TensorBasis((kf, kf, x3)), basis.TensorBasis((kf, kf, x3, zeta2))
    return model.DPPSFunctional(xb, scale * rng.normal(size=xb.n_params),
                                cb, scale * rng.normal(size=cb.n_params))


def _rows(atom, spin):
    mol = gto.M(atom=atom, basis="def2-svp", spin=spin, verbose=0)
    mf = (dft.UKS if spin else dft.RKS)(mol)
    mf.xc = "r2scan"
    mf.kernel()
    coords, w = mf.grids.coords[::5], mf.grids.weights[::5]
    ao = numint.eval_ao(mol, coords, deriv=2)
    dm = mf.make_rdm1()
    if spin:
        return w, np.stack([numint.eval_rho(mol, ao, d, xctype="MGGA", with_lapl=False)
                            for d in dm])
    return w, numint.eval_rho(mol, ao, dm, xctype="MGGA", with_lapl=True)


def _components(rows, spin):
    if spin:
        a, b = rows
        return (a[0], b[0], np.einsum("xg,xg->g", a[1:4], a[1:4]),
                np.einsum("xg,xg->g", a[1:4], b[1:4]), np.einsum("xg,xg->g", b[1:4], b[1:4]),
                a[-1], b[-1])
    s = np.einsum("xg,xg->g", rows[1:4], rows[1:4]) / 4.0
    return rows[0] / 2, rows[0] / 2, s, s, s, rows[-1] / 2, rows[-1] / 2


def test_without_correction_the_functional_is_libxc_r2scan():
    callback = model.make_eval_xc(_functional(0.0))
    for atom, spin in (("O 0 0 0; H 0 0.76 0.59; H 0 -0.76 0.59", 0), ("O 0 0 0; H 0 0 0.97", 1)):
        _, rows = _rows(atom, spin)
        exc, vxc, _, _ = callback("", rows, spin=spin, deriv=1)
        ref_exc, ref_vxc, _, _ = libxc.eval_xc("r2scan", rows, spin=spin, deriv=1)
        rho = rows[0] if not spin else rows[0][0] + rows[1][0]
        keep = rho > 1e-8
        assert np.allclose(np.asarray(exc)[keep], ref_exc[keep], rtol=1e-9, atol=1e-13)
        for k in (0, 1, 3):
            got, want = np.asarray(vxc[k]), np.asarray(ref_vxc[k])
            assert np.allclose(got[keep], want[keep], rtol=1e-6, atol=1e-9)


def test_the_energy_is_linear_in_the_mesh_values_with_the_design_rows():
    """E_xc(theta) - E_xc(0) = row_x . theta_x + row_c . theta_c, the identity
    the first-order fit rests on."""
    f, f0 = _functional(0.05), _functional(0.0)
    for atom, spin in (("O 0 0 0; H 0 0.76 0.59; H 0 -0.76 0.59", 0), ("O 0 0 0; H 0 0 0.97", 1)):
        w, rows = _rows(atom, spin)
        comps = _components(rows, spin)
        rho = comps[0] + comps[1]
        e = [float(np.sum(w * rho * np.asarray(model.make_eval_xc(g)("", rows, spin=spin)[0])))
             for g in (f, f0)]
        row_x, row_c = model.correction_rows(f, w, *comps)
        want = row_x @ np.asarray(f.theta_x) + row_c @ np.asarray(f.theta_c)
        assert np.isclose(e[0] - e[1], want, rtol=1e-9, atol=1e-12)


def test_the_correction_respects_spin_symmetry_and_the_one_electron_limit():
    """A closed shell through the unrestricted path equals the restricted one
    (the correlation correction is even in zeta); the H atom's one-electron
    density carries no correlation correction."""
    f = _functional(0.05)
    callback = model.make_eval_xc(f)
    _, rows = _rows("O 0 0 0; H 0 0.76 0.59; H 0 -0.76 0.59", 0)
    exc, vxc, _, _ = callback("", rows, spin=0)
    half = np.stack([np.delete(rows / 2, 4, axis=0)] * 2)
    exc_u, vxc_u, _, _ = callback("", half, spin=1)
    assert np.allclose(exc_u, exc, rtol=1e-12)
    assert np.allclose(np.asarray(vxc_u[0])[:, 0], vxc[0], rtol=1e-10)
    assert np.allclose(np.asarray(vxc_u[0])[:, 1], vxc[0], rtol=1e-10)
    w, rows_h = _rows("H 0 0 0", 1)
    wo, rows_o = _rows("O 0 0 0; H 0 0 0.97", 1)
    _, row_c_h = model.correction_rows(f, w, *_components(rows_h, 1))
    _, row_c_o = model.correction_rows(f, wo, *_components(rows_o, 1))
    assert np.max(np.abs(row_c_h)) <= 1e-6 * np.max(np.abs(row_c_o))


def test_the_scf_reproduces_r2scan_and_converges_with_a_correction():
    """Through pyscfad, theta = 0 gives pyscf's r2SCAN energy (H2O, the
    quartet N atom); a corrected H2O run converges self-consistently."""
    f0 = _functional(0.0)
    for atom, spin in (("O 0 0 0; H 0 0.76 0.59; H 0 -0.76 0.59", 0), ("N 0 0 0", 3)):
        e, converged, _ = model.run_scf(atom, "def2-svp", 0, spin, f0)
        ref = (dft.UKS if spin else dft.RKS)(gto.M(atom=atom, basis="def2-svp", spin=spin,
                                                   verbose=0))
        ref.xc = "r2scan"
        ref.grids.level = 3
        assert converged and abs(e - ref.kernel()) <= 1e-7
    e, converged, mf = model.run_scf("O 0 0 0; H 0 0.76 0.59; H 0 -0.76 0.59", "def2-svp", 0, 0,
                                     _functional(0.02))
    assert converged and abs(float(mf.energy_tot()) - e) <= 1e-8


def _tau_unif(rho):
    return 0.3 * (3 * np.pi ** 2) ** (2 / 3) * rho ** (5 / 3)


def _uks_rows(ra, rb, saa, ta, tb):
    z = np.zeros_like(ra)
    return np.stack([np.stack([ra, np.sqrt(saa), z, z, ta]), np.stack([rb, z, z, z, tb])])


def test_the_uniform_gas_rows_switch_the_correction_off_at_every_polarization():
    """With the mesh values at the uniform-gas nodes held at zero, the
    correction vanishes for the uniform gas of any spin polarization (the
    correlation indicator is r2SCAN's spin-scaled alpha / d_s)."""
    f = _functional(1.0, seed=3)
    tx, tc = np.array(f.theta_x), np.array(f.theta_c)
    tx[np.any(model.ueg_constraint_rows(f.x_basis, kg_axis=1, x3_axis=2) != 0, axis=0)] = 0.0
    tc[np.any(model.ueg_constraint_rows(f.c_basis, kg_axis=1, x3_axis=2) != 0, axis=0)] = 0.0
    g = model.DPPSFunctional(f.x_basis, tx, f.c_basis, tc)
    for zeta in (0.0, 0.5, 1.0):
        rho = np.array([1e-3, 0.1, 10.0])
        ra, rb = 0.5 * (1 + zeta) * rho, 0.5 * (1 - zeta) * rho
        rows = _uks_rows(ra, rb, 0 * rho, _tau_unif(2 * ra) / 2, _tau_unif(2 * rb) / 2)
        e = np.asarray(model.make_eval_xc(g)("", rows, spin=1)[0])
        e0 = np.asarray(model.make_eval_xc(_functional(0.0))("", rows, spin=1)[0])
        assert np.allclose(e, e0, rtol=1e-12, atol=1e-15)


def test_an_empty_spin_channel_and_the_one_orbital_edge():
    """rho_b = 0: the correction's vrho_b is the limit one-sided differences
    converge to (a halved derivative, from a min/max clip at zeta = 1, would
    leave a fixed error); at alpha = 0, the edge of the x3 mesh, the
    potential is continuous."""
    ra = np.array([0.05, 0.3, 1.5])
    saa = (0.4 * ra) ** 2 * 0.1
    ta = 0.7 * _tau_unif(2 * ra) / 2 + saa / (8 * ra)
    z = 0 * ra
    r = _uks_rows(ra, z, saa, ta, z)
    cb, cb0 = model.make_eval_xc(_functional(0.05)), model.make_eval_xc(_functional(0.0))
    v_corr = np.asarray(cb("", r, spin=1)[1][0])[:, 1] - np.asarray(cb0("", r, spin=1)[1][0])[:, 1]

    def corr(rows_, tot):
        return (np.asarray(cb("", rows_, spin=1)[0]) - np.asarray(cb0("", rows_, spin=1)[0])) * tot
    errs = []
    for rel in (1e-4, 1e-7, 1e-10):
        rp = r.copy()
        rp[1][0] = rel * ra
        errs.append(np.abs((corr(rp, ra * (1 + rel)) - corr(r, ra)) / (rel * ra) - v_corr))
    assert np.all(errs[1] <= 0.5 * errs[0]) and np.all(errs[2] <= 0.5 * errs[1])
    rho, sigma = np.full(3, 0.3), np.full(3, 0.05)
    out = []
    for d in (-1e-12, 0.0, 1e-12):
        tau = sigma / (8 * rho) + d * _tau_unif(rho)
        out.append(cb("", np.stack([rho, np.sqrt(sigma), 0 * rho, 0 * rho, 0 * rho, tau]),
                      spin=0)[1])
    for k in (0, 1, 3):
        assert np.allclose(out[0][k], out[1][k], rtol=1e-6)
        assert np.allclose(out[1][k], out[2][k], rtol=1e-6)
