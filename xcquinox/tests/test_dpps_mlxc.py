"""The MLXC DPPS functionals (``xcquinox.dpps.mlxc``): r2SCAN plus a change
tabulated on the MLXC kernels' nodes or given as B-splines, run through the
DPPS model's callback."""
import numpy as np
from pyscf import dft, gto
from pyscf.dft import libxc, numint

from xcquinox.dpps import mlxc, model

_BOX = dict(u=[0.0, float(np.log(11.0)), 8], a=[-1.0, 1.0, 8],
            lc=[float(np.log(0.01)), float(np.log(30.0)), 5], uc=[0.0, float(np.log(11.0)), 6],
            ac=[-1.0, 1.0, 6])


def _tables(scale, seed=0):
    rng = np.random.default_rng(seed)
    return mlxc.MLXCFunctional(mlxc.TabulatedCorrection(
        scale * rng.normal(size=(97, 81)), scale * rng.normal(size=(22, 6, 49, 21))))


def _smooth(scale, seed=0):
    rng = np.random.default_rng(seed)
    return mlxc.MLXCFunctional(mlxc.SmoothCorrection(
        scale * rng.normal(size=(8, 8)), scale * rng.normal(size=(5, 2, 6, 6)), _BOX))


def _rows(atom, spin, step=5):
    mol = gto.M(atom=atom, basis="def2-svp", spin=spin, verbose=0)
    mf = (dft.UKS if spin else dft.RKS)(mol)
    mf.xc = "r2scan"
    mf.kernel()
    w = mf.grids.weights[::step]
    ao = numint.eval_ao(mol, mf.grids.coords[::step], deriv=1)
    dm = mf.make_rdm1()
    if spin:
        return w, np.stack([numint.eval_rho(mol, ao, d, xctype="MGGA", with_lapl=False) for d in dm])
    return w, numint.eval_rho(mol, ao, dm, xctype="MGGA", with_lapl=False)


def test_a_zero_change_is_libxc_r2scan():
    callback = model.make_eval_xc(_tables(0.0))
    for atom, spin in (("O 0 0 0; H 0 0.76 0.59; H 0 -0.76 0.59", 0), ("O 0 0 0; H 0 0 0.97", 1)):
        _, rows = _rows(atom, spin)
        exc, vxc, _, _ = callback("", rows, spin=spin)
        ref, rv, _, _ = libxc.eval_xc("r2scan", rows, spin=spin, deriv=1)
        keep = (rows[0][0] + rows[1][0] if spin else rows[0]) > 1e-8
        assert np.allclose(np.asarray(exc)[keep], ref[keep], rtol=1e-9, atol=1e-13)
        for k in (0, 1, 3):
            assert np.allclose(np.asarray(vxc[k])[keep], rv[k][keep], rtol=1e-6, atol=1e-9)


def test_a_constant_change_adds_the_lda_energies():
    """dF_x = c_x, dF_c = c_c everywhere: the energy changes by c_x E_x^LDA
    (spin-scaled, channels above 1e-12) plus c_c E_c^PW92 (libxc's
    LDA_C_PW_MOD), at points whose total density is above 1e-10."""
    cx, cc = 0.07, -0.13
    f = mlxc.MLXCFunctional(mlxc.TabulatedCorrection(np.full((97, 81), cx),
                                                     np.full((22, 6, 49, 21), cc)))
    w, rows = _rows("O 0 0 0; H 0 0 0.97", 1, step=1)
    ra, rb = rows[0][0], rows[1][0]
    tot = ra + rb
    e = [float(np.sum(w * tot * np.asarray(model.make_eval_xc(g)("", rows, spin=1)[0])))
         for g in (f, _tables(0.0))]
    kept = tot > 1e-10
    lda_x = -0.75 * (3.0 / np.pi) ** (1.0 / 3.0)
    ex = sum(np.sum(w * np.where((r > 1e-12) & kept, r * lda_x * (2 * r) ** (1 / 3), 0.0))
             for r in (ra, rb))
    ec = np.sum(w * np.where(kept, tot * libxc.eval_xc("LDA_C_PW_MOD", (ra, rb), spin=1)[0], 0.0))
    assert np.isclose(e[0] - e[1], cx * ex + cc * ec, rtol=1e-10, atol=1e-12)


def test_spin_symmetry_of_the_potential():
    """A closed shell through the unrestricted path has equal up and down
    potentials, equal to the restricted one; exchanging the spin channels of an
    open shell leaves the energy and swaps the potentials."""
    for f in (_tables(0.05), _smooth(0.05)):
        callback = model.make_eval_xc(f)
        _, rows = _rows("O 0 0 0; H 0 0.76 0.59; H 0 -0.76 0.59", 0)
        keep = rows[0] > 1e-8
        _, vr, _, _ = callback("", rows, spin=0)
        _, vu, _, _ = callback("", np.stack([0.5 * rows, 0.5 * rows]), spin=1)
        vu = np.asarray(vu[0])[keep]
        assert np.allclose(vu[:, 0], vu[:, 1], rtol=1e-10, atol=1e-12)
        assert np.allclose(vu[:, 0], np.asarray(vr[0])[keep], rtol=1e-10, atol=1e-12)
        _, rows = _rows("O 0 0 0; H 0 0 0.97", 1)
        keep = rows[0][0] + rows[1][0] > 1e-8
        e, v, _, _ = callback("", rows, spin=1)
        ef, vf, _, _ = callback("", rows[::-1], spin=1)
        assert np.allclose(np.asarray(e)[keep], np.asarray(ef)[keep], rtol=1e-12, atol=1e-15)
        assert np.allclose(np.asarray(v[0])[keep][:, ::-1], np.asarray(vf[0])[keep],
                           rtol=1e-10, atol=1e-12)


def test_one_orbital_channel_takes_the_inward_potential():
    """In the H atom tau = tau_W up to rounding, at the indicator's floor: vtau
    is the one-sided derivative toward tau > tau_W, at every point."""
    import jax
    for f in (_tables(0.05), _smooth(0.05)):
        _, rows = _rows("H 0 0 0", 1, step=7)
        rows = rows[..., rows[0][0] > 1e-5]
        _, v, _, _ = model.make_eval_xc(f)("", rows, spin=1)
        comps = [rows[0][0], rows[1][0], np.sum(rows[0][1:4] ** 2, 0),
                 np.sum(rows[0][1:4] * rows[1][1:4], 0), np.sum(rows[1][1:4] ** 2, 0),
                 rows[0][-1], rows[1][-1]]
        energy = jax.jit(jax.vmap(f.energy_density))
        h = 1e-7 * 0.3 * (3 * np.pi ** 2) ** (2 / 3) * (2 * comps[0]) ** (5 / 3) / 2
        up = list(comps)
        up[5] = comps[5] + h
        inward = (np.asarray(energy(*up)) - np.asarray(energy(*comps))) / h
        assert np.allclose(np.asarray(v[3])[:, 0], inward, rtol=1e-4, atol=1e-8)


def test_b_splines_hold_constants_and_are_linear_in_zeta(tmp_path):
    """Constant coefficients give a constant change everywhere, box edges and
    outside included (the B-splines sum to one); dF_c is linear in |zeta|;
    load_mlxc reads both file forms."""
    rng = np.random.default_rng(1)
    n = 300
    u, x3 = rng.uniform(-0.5, 3.0, n), rng.uniform(-1.2, 1.2, n)
    lrs, z = rng.uniform(-6.0, 5.0, n), rng.uniform(0.0, 1.0, n)
    u[:5], x3[:5], lrs[:5] = float(np.log(11.0)), 1.0, float(np.log(30.0))
    cc = np.empty((5, 2, 6, 6))
    cc[:, 0], cc[:, 1] = 0.2, -0.4
    s = mlxc.SmoothCorrection(np.full((8, 8), 0.3), cc, _BOX)
    assert np.allclose(np.asarray(s.fx(u, x3)), 0.3, rtol=1e-12)
    assert np.allclose(np.asarray(s.fc(lrs, z, u, x3)), 0.2 - 0.6 * z, rtol=1e-12, atol=1e-14)
    import json
    np.savez(tmp_path / "t.npz", dFx=np.zeros(97 * 81), dFc=np.zeros(22 * 6 * 49 * 21))
    np.savez(tmp_path / "s.npz", cx=np.zeros((8, 8)), cc=cc, box=json.dumps(_BOX))
    assert isinstance(mlxc.load_mlxc(tmp_path / "t.npz").correction, mlxc.TabulatedCorrection)
    assert isinstance(mlxc.load_mlxc(tmp_path / "s.npz").correction, mlxc.SmoothCorrection)


def test_the_tabulated_change_interpolates_linearly():
    """The tabulated change is the multilinear interpolation of its node
    tables (scipy's RegularGridInterpolator), held constant outside the node
    box: an oracle that needs neither the package nor the group's code."""
    from scipy.interpolate import RegularGridInterpolator
    rng = np.random.default_rng(4)
    dfx, dfc = rng.normal(size=(97, 81)), rng.normal(size=(22, 6, 49, 21))
    corr = mlxc.TabulatedCorrection(dfx, dfc)
    n = 400
    u = rng.uniform(-0.5, float(np.log(11.0)) + 0.5, n)
    x3 = rng.uniform(-1.3, 1.3, n)
    held = np.stack([np.clip(u, *mlxc.UX[[0, -1]]), np.clip(x3, *mlxc.AX[[0, -1]])], -1)
    want = RegularGridInterpolator((mlxc.UX, mlxc.AX), dfx)(held)
    assert np.allclose(np.asarray(corr.fx(u, x3)), want, rtol=1e-12, atol=1e-14)
    lrs = rng.uniform(-6.0, 5.0, n)
    z = rng.uniform(-0.2, 1.2, n)
    held_c = np.stack([np.clip(lrs, *mlxc.LRS[[0, -1]]), np.clip(z, *mlxc.ZC[[0, -1]]),
                       np.clip(u, *mlxc.UC[[0, -1]]), np.clip(x3, *mlxc.AC[[0, -1]])], -1)
    want_c = RegularGridInterpolator((mlxc.LRS, mlxc.ZC, mlxc.UC, mlxc.AC), dfc)(held_c)
    assert np.allclose(np.asarray(corr.fc(lrs, z, u, x3)), want_c, rtol=1e-12, atol=1e-14)


def _tau_unif(rho):
    return 0.3 * (3 * np.pi ** 2) ** (2 / 3) * rho ** (5 / 3)


def _uks_rows(ra, rb, saa, ta, tb):
    z = np.zeros_like(ra)
    return np.stack([np.stack([ra, np.sqrt(saa), z, z, ta]), np.stack([rb, z, z, z, tb])])


def test_an_empty_spin_channel_takes_the_one_sided_potential():
    """rho_b = 0: the change's vrho_b is the limit one-sided differences
    converge to (a comparison closed at zeta = 1 would leave a fixed error),
    for both forms."""
    ra = np.array([0.05, 0.3, 1.5])
    saa = (0.4 * ra) ** 2 * 0.1
    ta = 0.7 * _tau_unif(2 * ra) / 2 + saa / (8 * ra)
    z = 0 * ra
    r = _uks_rows(ra, z, saa, ta, z)
    zero = model.make_eval_xc(_tables(0.0))
    for f in (_tables(0.05), _smooth(0.05)):
        cb = model.make_eval_xc(f)
        v_corr = np.asarray(cb("", r, spin=1)[1][0])[:, 1] - np.asarray(zero("", r, spin=1)[1][0])[:, 1]

        def corr(rows_, tot):
            return (np.asarray(cb("", rows_, spin=1)[0]) - np.asarray(zero("", rows_, spin=1)[0])) * tot
        errs = []
        for rel in (1e-4, 1e-7, 1e-10):
            rp = r.copy()
            rp[1][0] = rel * ra
            errs.append(np.abs((corr(rp, ra * (1 + rel)) - corr(r, ra)) / (rel * ra) - v_corr))
        assert np.all(errs[1] <= 0.5 * errs[0]) and np.all(errs[2] <= 0.5 * errs[1]), (errs, v_corr)


def test_the_scf_reproduces_r2scan_and_converges_with_a_smooth_change():
    """Through pyscfad, a zero change gives pyscf's r2SCAN energy for H2O; a
    smooth change on H2O converges in the plain self-consistent run."""
    atom = "O 0 0 0; H 0 0.76 0.59; H 0 -0.76 0.59"
    e, converged, _ = model.run_scf(atom, "def2-svp", 0, 0, _tables(0.0))
    ref = dft.RKS(gto.M(atom=atom, basis="def2-svp", verbose=0))
    ref.xc = "r2scan"
    ref.grids.level = 3
    assert converged and abs(e - ref.kernel()) <= 1e-7
    e, converged, mf = model.run_scf(atom, "def2-svp", 0, 0, _smooth(0.02), escalate=False)
    assert converged and abs(float(mf.energy_tot()) - e) <= 1e-8
