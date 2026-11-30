"""Sizing and mechanism of the eigh symmetry-breaking diagonal.

``jnp.linalg.eigh``'s reverse-mode rule carries 1/(lambda_i - lambda_j)
factors, so exactly degenerate pairs (linear-symmetry pi MOs, atomic p
shells) yield non-finite or round-off-dominated gradients unless the
transformed Fock matrix is perturbed. ``_sym_break_diag`` supplies that
perturbation with magnitude ``SYM_BREAK_SHIFT``, bounded on two sides:

- LOWER: the backward pass amplifies matrix-level round-off eps by
  eps/gap^2 in the eigenvector channel. Graph-order changes (kernel
  fusion, the shape-padding pass) inject eps ~ machine epsilon on O(1)
  Fock elements, so gap^2 must exceed eps by a safety margin or the
  backward degrades to garbage and non-finite values. At 1e-8 the ratio
  eps/gap^2 is O(1) -- the regime in which production training at
  6-311++G(3df,2pd) produced all-leaf NaN gradients on the padded graph
  (group bh76:OH+N2_to_H+N2O) while the unpadded evaluation of the same
  state stayed finite. At 1e-6 the ratio is ~2e-4, and the same padded
  replay completes its epoch with the step loss unchanged to seven digits.
- UPPER: the shift must stay an order below the smallest deliberate
  splitting it may not disturb (the 3e-5 orientation-lock splitting of
  the OH 2Pi pair), and by Weyl's inequality it displaces every
  eigenvalue by at most its own magnitude (<= 1e-6 Ha forward bias).

The admissible window is roughly [7e-7, 3e-6]; 1e-6 sits inside it and
was validated by the on-cluster A/B replay pair.
"""
import jax
import jax.numpy as jnp
import numpy as np

from xcquinox.pipeline.solver import SYM_BREAK_SHIFT, _sym_break_diag, eigh_ignoring_tied_pairs

_EPS64 = float(jnp.finfo(jnp.float64).eps)
# Orientation-lock strength (orientation_lock.py; production configs pin
# inputs.orientation_lock_strength = 3e-5): the smallest deliberate
# splitting the quasi-random diagonal must not rival.
_LOCK_SPLIT = 3e-5


def _degenerate_fock(nao: int = 4) -> jnp.ndarray:
    """Non-diagonal symmetric matrix with an exactly degenerate lowest pair."""
    rng = np.random.RandomState(7)
    q, _ = np.linalg.qr(rng.standard_normal((nao, nao)))
    return jnp.asarray(q @ np.diag([1.0, 1.0, 2.0, 3.0]) @ q.T)


def _grad_of_degenerate_eigvec_element(shift_diag):
    """Gradient of a degenerate-pair eigenvector element, optionally shifted."""
    F = _degenerate_fock()

    def f(m):
        if shift_diag is not None:
            m = m + jnp.diag(shift_diag)
        _, v = jnp.linalg.eigh(m)
        return v[0, 0] ** 2

    return jax.grad(f)(F)


def test_shift_value_is_pinned():
    """The production value; the window bounds below justify it."""
    assert SYM_BREAK_SHIFT == 1e-6


def test_backward_roundoff_amplification_is_bounded():
    """eps/gap^2 must sit >= 3 orders below unity.

    Round-off eps on O(1) matrix elements reaches the eigenvector backward
    amplified by 1/gap^2; if the ratio approaches unity, graph-order
    round-off (fusion, padding) becomes O(1) gradient corruption. The
    former value 1e-8 gives eps/gap^2 ~ 2.2 and fails this bound.
    """
    assert _EPS64 / SYM_BREAK_SHIFT**2 <= 1e-3


def test_shift_stays_below_orientation_lock():
    """Degenerate-pair selection must stay with the physical lock splitting."""
    assert SYM_BREAK_SHIFT <= _LOCK_SPLIT / 10.0


def test_shift_forward_bias_bounded_by_weyl():
    """Eigenvalue displacement of the perturbation is <= its magnitude."""
    F = _degenerate_fock()
    d = _sym_break_diag(F.shape[0], F.dtype)
    w0 = jnp.linalg.eigvalsh(F)
    w1 = jnp.linalg.eigvalsh(F + jnp.diag(d))
    assert float(jnp.max(jnp.abs(w1 - w0))) <= float(SYM_BREAK_SHIFT) * (1 + 1e-12)


def test_sym_break_diag_splits_exact_degeneracy():
    """The graded diagonal opens the degenerate gap to O(SYM_BREAK_SHIFT)."""
    F = _degenerate_fock()
    d = _sym_break_diag(F.shape[0], F.dtype)
    w = jnp.linalg.eigvalsh(F + jnp.diag(d))
    gap = float(w[1] - w[0])
    # |sin(0) - sin(phi)| ~ 0.999 for the lowest pair; first-order
    # perturbation projects it through the degenerate subspace, so a
    # conservative floor of 0.1 x shift is asserted.
    assert gap >= 0.1 * float(SYM_BREAK_SHIFT)


def test_eigh_gradient_degrades_at_exact_degeneracy():
    """Documents the pathology: unshifted degenerate eigh has no usable grad.

    The reverse-mode rule of ``eigh`` divides by every eigenvalue gap. At
    exact degeneracy the gap of the lowest pair is round-off (bit-equal or
    ULP-split), so the factor ``1 / gap`` is infinite or exceeds 1e12
    whatever basis LAPACK returns inside the degenerate subspace. That basis,
    and with it the value of one eigenvector element's derivative, is the
    library's own choice and differs between machines, so the gap is what
    this test asserts; the shift's guard is the next test.
    """
    w = jnp.linalg.eigvalsh(_degenerate_fock())
    gap = float(w[1] - w[0])
    assert gap >= 0.0, gap                  # eigvalsh returns ascending order
    factor = float("inf") if gap == 0.0 else 1.0 / gap
    assert factor > 1e12, (gap, factor)


def test_sym_break_diag_restores_bounded_gradient():
    """With the shift the same gradient is finite and O(1/SYM_BREAK_SHIFT)."""
    F = _degenerate_fock()
    d = _sym_break_diag(F.shape[0], F.dtype)
    g = _grad_of_degenerate_eigvec_element(d)
    assert bool(jnp.all(jnp.isfinite(g)))
    assert float(jnp.max(jnp.abs(g))) <= 1e8


# eigh_ignoring_tied_pairs covers the ties the shift above cannot separate:
# those of the fictitious orbitals of a shape-padded record, which sit at a
# Fock diagonal of 1e6 (bitwise equal from a pad size of 167 on) and which
# Fock noise scatters into ties at any pad size. The tests below pin its
# numerical contract.


def _density_loss(A, nocc, G):
    """A linear function of the density matrix built from occupied orbitals."""
    w, v = eigh_ignoring_tied_pairs(A, nocc)
    occ = jnp.clip(nocc - jnp.arange(A.shape[0]), 0.0, 1.0)
    D = (v * occ) @ v.T
    return jnp.sum(D * G)


def _assert_tie(A, lo, hi):
    """eigh returns a bitwise tie in the sorted positions [lo, hi)."""
    w = np.asarray(jnp.linalg.eigh(A)[0])
    for i in range(lo, hi - 1):
        assert w[i] == w[i + 1], (w, i)
    return w


def test_tied_unoccupied_pair_gives_a_finite_gradient():
    """Two unoccupied orbitals with bitwise-equal eigenvalues: the gradient of
    a function of the density matrix is finite. The stock rule forms 1/0 on
    the within-pair terms and multiplies it by the zero cotangent."""
    A = jnp.diag(jnp.asarray([0.5, 1.5, 3.0, 3.0]))
    g = np.random.default_rng(101).standard_normal((4, 4))
    G = jnp.asarray(g + g.T)
    w = _assert_tie(A, 2, 4)
    assert w[1] < w[2], w
    grad = np.asarray(jax.grad(lambda a: _density_loss(a, 1, G))(A))
    assert np.isfinite(grad).all(), grad


def test_tied_occupied_pair_matches_a_central_difference():
    """Two occupied orbitals with bitwise-equal eigenvalues: the gradient
    equals the central difference of the density loss along a symmetric
    perturbation at the degenerate point, where the eigenvectors are not
    smooth and their equally occupied projector is."""
    A = jnp.diag(jnp.asarray([0.5, 2.0, 2.0, 4.0]))
    rng = np.random.default_rng(202)
    g = rng.standard_normal((4, 4))
    G = jnp.asarray(g + g.T)
    h = rng.standard_normal((4, 4))
    H = jnp.asarray(h + h.T)
    _assert_tie(A, 1, 3)
    step = 1.0e-6
    plus = float(_density_loss(A + step * H, 3, G))
    minus = float(_density_loss(A - step * H, 3, G))
    finite_difference = (plus - minus) / (2.0 * step)
    grad = np.asarray(jax.grad(lambda a: _density_loss(a, 3, G))(A))
    assert np.isfinite(grad).all(), grad
    directional = float(np.sum(grad * np.asarray(H)))
    assert abs(finite_difference - directional) <= 1.0e-6 * max(1.0, abs(finite_difference))


def test_tie_across_the_occupation_boundary_stays_nonfinite():
    """An occupied and an unoccupied orbital with bitwise-equal eigenvalues:
    the density matrix is not differentiable there and the gradient stays
    non-finite, since a tied pair is dropped only at equal occupation."""
    A = jnp.diag(jnp.asarray([0.5, 2.0, 2.0, 4.0]))
    g = np.random.default_rng(303).standard_normal((4, 4))
    G = jnp.asarray(g + g.T)
    _assert_tie(A, 1, 3)
    grad = np.asarray(jax.grad(lambda a: _density_loss(a, 2, G))(A))
    assert not np.isfinite(grad).all(), grad


def test_untied_matrix_reproduces_the_stock_rule():
    """No tie: the rule's gradient equals the stock rule's to round-off, with
    an eigenvalue cotangent and a deliberately asymmetric eigenvector
    cotangent."""
    rng = np.random.default_rng(404)
    g = rng.standard_normal((5, 5))
    A = jnp.asarray(g + g.T)
    w = np.asarray(jnp.linalg.eigh(A)[0])
    assert float(np.abs(np.diff(w)).min()) > 1.0e-4, w
    aw = jnp.asarray(rng.standard_normal(5))
    bv = jnp.asarray(rng.standard_normal((5, 5)))

    def loss_new(A_):
        w_, v_ = eigh_ignoring_tied_pairs(A_, 2)
        return jnp.sum(w_ * aw) + jnp.sum(v_ * bv)

    def loss_stock(A_):
        out = jnp.linalg.eigh(A_)
        return jnp.sum(out.eigenvalues * aw) + jnp.sum(out.eigenvectors * bv)

    new = np.asarray(jax.grad(loss_new)(A))
    stock = np.asarray(jax.grad(loss_stock)(A))
    scale = max(float(np.max(np.abs(stock))), 1e-300)
    assert float(np.max(np.abs(new - stock))) / scale <= 1.0e-12
