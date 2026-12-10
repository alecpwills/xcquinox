"""xcquinox.pipeline.networks: Exchange and correlation enhancement networks.

Implements THE SPEC §5: AlecGGA_XNet (exchange), AlecGGA_CNet (correlation),
_AlecLOB (static-limit Lieb-Oxford squash), and create_network_pair factory.
"""
import math

import jax
import jax.numpy as jnp
import equinox as eqx
import xcquinox.net as _xnet

from xcquinox.pipeline import fourier_features as _ff
from xcquinox.pipeline import kan as _kan
from xcquinox.pipeline.config import (DESCRIPTOR_COORDINATES, UEG_GATES,
                                      ArchitectureConfig, check_front_end)
from xcquinox.pipeline.constraints import Constraint, _compose_constraints
from xcquinox.pipeline.metagga import (
    _ALPHA_MAX, _ALPHA_SMOOTHING_WIDTH, invert_smooth_positive_part)
from xcquinox.pipeline.parents import (
    PARENTS, lob_preimage, parent_fc, parent_for_arch, parent_fx)


# ---------------------------------------------------------------------------
# Row coordinates shared by the two networks
# ---------------------------------------------------------------------------

#: The offset inside the logarithm of the DFS density coordinate
#: (dpyscfl net.py line 39, ``self.loge = 1e-5``).
_DFS_LOG_EPS = 1e-5


def _dfs_log_transform(x):
    """``(1 - exp(-x^2)) ln(x + 1)``: the DFS reduced-gradient coordinate
    (dpyscfl net.py lines 198 and 204 with ``s_gam = 1``, line 40; Dick and
    Fernandez-Serra, PRB 104, L161109 (2021), eq. 9)."""
    return (1.0 - jnp.exp(-x * x)) * jnp.log(x + 1.0)


# ---------------------------------------------------------------------------
# The MLP front ends: a fixed Fourier-feature map (fourier_features.py holds
# the matrix and its digest), or the sine activation
# ---------------------------------------------------------------------------

def _fourier_features(v, matrix):
    """gamma(v) = [sin(2 pi B v), cos(2 pi B v)], 2m values for a row v."""
    proj = 2.0 * jnp.pi * (jnp.asarray(matrix) @ v)
    return jnp.concatenate([jnp.sin(proj), jnp.cos(proj)])


def _extra_ranges(owner, n_extra_features, fourier_features,
                  extra_feature_ranges):
    """The descriptor columns' ranges the Fourier map divides by: one per
    column, required when the map is on; unused without it."""
    if not fourier_features:
        return ()
    if extra_feature_ranges is None:
        if n_extra_features:
            raise ValueError(
                f"{owner}: fourier_features={fourier_features!r} with "
                f"{n_extra_features} descriptor columns needs "
                "extra_feature_ranges, one range per column "
                "(Descriptor.column_ranges)")
        return ()
    ranges = tuple(extra_feature_ranges)
    if len(ranges) != int(n_extra_features):
        raise ValueError(
            f"{owner}: extra_feature_ranges has {len(ranges)} entries for "
            f"{n_extra_features} descriptor columns")
    return ranges


def _extra_bounds(owner, n_extra_features, network, extra_feature_bounds):
    """The descriptor columns' (lo, hi) bounds a spline network puts its
    grids on: one pair per column, each finite with lo < hi, or ``(None,
    None)`` for a column not bounded by construction, which
    ``config.check_front_end`` refuses naming the column; required when the
    network is a KAN, unused with the MLP."""
    if network != "kan":
        return ()
    if extra_feature_bounds is None:
        if n_extra_features:
            raise ValueError(
                f"{owner}: network='kan' with {n_extra_features} descriptor "
                "columns needs extra_feature_bounds, one (lo, hi) pair per "
                "column (Descriptor.column_bounds)")
        return ()
    bounds = tuple(tuple(pair) for pair in extra_feature_bounds)
    if len(bounds) != int(n_extra_features):
        raise ValueError(
            f"{owner}: extra_feature_bounds has {len(bounds)} entries for "
            f"{n_extra_features} descriptor columns")
    for i, pair in enumerate(bounds):
        if len(pair) != 2:
            raise ValueError(
                f"{owner}: extra_feature_bounds[{i}] = {pair!r} is not a "
                "(lo, hi) pair")
        lo, hi = pair
        if lo is None or hi is None:
            continue
        if any(isinstance(v, bool) or not isinstance(v, (int, float))
               or not math.isfinite(v) for v in (lo, hi)) or not lo < hi:
            raise ValueError(
                f"{owner}: extra_feature_bounds[{i}] = {pair!r} is not a "
                "finite (lo, hi) pair with lo < hi")
    return bounds


def _siren_initialized(net, omega_0, key):
    """``net`` with SIREN's weight initialization (Sitzmann et al. 2020,
    section 3.2 and the reference implementation): layer 0 uniform in
    (-1/n_in, 1/n_in), every later layer, the final linear included, uniform
    in (-sqrt(6/n_in)/omega_0, sqrt(6/n_in)/omega_0); the biases keep the
    library's draw."""
    layers = list(net.layers)
    keys = jax.random.split(key, len(layers))
    weights = []
    for i, (layer, k) in enumerate(zip(layers, keys)):
        n_in = layer.weight.shape[1]
        bound = 1.0 / n_in if i == 0 else math.sqrt(6.0 / n_in) / omega_0
        weights.append(jax.random.uniform(
            k, layer.weight.shape, minval=-bound, maxval=bound,
            dtype=layer.weight.dtype))
    return eqx.tree_at(lambda m: [layer.weight for layer in m.layers], net,
                       replace=weights)


def _mlp_apply(net, attention, activation, omega_0, netinp):
    """The network's output for one input row. A Kolmogorov-Arnold network
    is its own call (its activations are the tanh between its layers, and it
    takes no attention block: ``config.check_front_end``). The MLP's GELU
    path without attention is the library's own call, byte for byte the
    networks before the front-end fields; otherwise the layer loop, with the
    attention block after the first activation: GELU, or SIREN's
    sin(omega_0 (W x + b)) at every sine layer."""
    if isinstance(net, _kan.KAN):
        return net(netinp)
    if activation == "gelu" and attention is None:
        return net(netinp)
    x = netinp
    layers = net.layers
    for i, layer in enumerate(layers[:-1]):
        x = layer(x)
        x = jnp.sin(omega_0 * x) if activation == "sine" else jax.nn.gelu(x)
        if i == 0 and attention is not None:
            x = attention(x)
    return layers[-1](x)


#: Floor of the raw iso-orbital indicator fed to the DFS coordinate
#: ``ln((alpha + 1)/2)``. The logarithm is singular at ``alpha = -1``; the
#: floor sits halfway to it, far below every value a physical density can
#: produce (``alpha >= 0`` exactly, with floating-point residues measured at
#: -3.5e-9 on H and -1.6e-6 on the Li beta channel in one-orbital regions)
#: and far above the singularity, so the coordinate and its derivative stay
#: bounded (``ln(1/4)``, slope 2) on the unphysical rows of a non-positive
#: intermediate density without touching a single physical row.
_DFS_INDICATOR_FLOOR = -0.5


def _dfs_indicator_coordinate(alpha_raw):
    """``ln((alpha + 1)/2)`` of the RAW iso-orbital indicator (dpyscfl net.py
    line 220; PRB 104 L161109 eq. 10): the meta-GGA MLP coordinate under the
    DFS coordinates, bounded away from the logarithm's singularity.

    For any N-representable density ``tau_W <= tau`` pointwise (the von
    Weizsacker bound, Cauchy-Schwarz on the orbitals), so ``alpha = (tau -
    tau_W)/tau_unif >= 0`` and SCAN defines its switching function on
    ``[0, inf)`` (Sun, Ruzsinszky, Perdew, PRL 115, 036402 (2015), Eq. 2). A
    substantially negative raw indicator can only come from an unphysical
    density -- the ``decaying_linear`` mixer's step-0 coefficient 1.3 takes
    the density matrix outside the positive-semidefinite cone, and ``tau <
    tau_W`` follows in the far tail of a doubled spin channel -- and there
    the logarithm was undefined below ``alpha = -1``: every meta-GGA
    architecture returned NaN at SCF cycle 1 on open-shell species
    (2026-09-04; test_metagga_indicator_domain reproduces it on LiH, Li and
    OH). The indicator is floored at ``_DFS_INDICATOR_FLOOR`` before the
    logarithm: the identity in value and gradient for every ``alpha_raw``
    above the floor -- which is every physical row, floating-point residues
    of the one-orbital limit included, so every pretraining row, certificate
    and figure slice is unchanged bit for bit and the smooth positive part
    of ``metagga.compute_alpha`` keeps its differentiability through
    ``alpha = 0`` -- and the finite floor value with a zero gradient below
    it. The two-branch ``where`` keeps the gradient finite through
    ``_raw_indicator``'s inverse, whose derivative grows as the stored
    column shrinks.
    """
    alpha = jnp.asarray(alpha_raw)
    floor = _DFS_INDICATOR_FLOOR
    on_domain = alpha >= floor
    safe = jnp.where(on_domain, alpha, floor)
    return jnp.where(on_domain, jnp.log((safe + 1.0) / 2.0),
                     jnp.log((floor + 1.0) / 2.0) + 0.0 * safe)


def _domain_indicator(alpha_column):
    """The raw indicator a stored ``metagga`` column encodes, floored at
    ``_DFS_INDICATOR_FLOOR`` at the column level.

    The smooth positive part is monotone, so a column at or above
    ``p(_DFS_INDICATOR_FLOOR)`` encodes an indicator above the floor and is
    inverted exactly (through ``_raw_indicator``, which also keeps the
    ``_ALPHA_MAX`` ceiling); a column below it encodes an indicator below the
    floor -- an unphysical density, see ``_dfs_indicator_coordinate`` -- and
    returns the floor. The projection is done on the column rather than on
    the recovered value so that the inverse, whose derivative ``1 +
    width^2/(4 p^2)`` grows without bound as the column shrinks, is never
    differentiated below the floor: value and gradient are finite for every
    column, however small.
    """
    column = jnp.asarray(alpha_column)
    width = _ALPHA_SMOOTHING_WIDTH
    floor_alpha = _DFS_INDICATOR_FLOOR
    floor_col = 0.5 * (floor_alpha + jnp.sqrt(floor_alpha * floor_alpha
                                              + width * width))
    on_domain = column >= floor_col
    safe = jnp.where(on_domain, column, floor_col)
    return jnp.where(on_domain, _raw_indicator(safe), floor_alpha + 0.0 * safe)


def _raw_indicator(alpha_column):
    """The raw iso-orbital indicator a stored ``metagga`` column encodes.

    The column is ``min(p(alpha_raw), _ALPHA_MAX)`` with ``p`` the smooth
    positive part of width ``_ALPHA_SMOOTHING_WIDTH``
    (``metagga.compute_alpha``, the manifest's ``ALPHA_DEFINITION``): below the
    ceiling ``invert_smooth_positive_part`` recovers ``alpha_raw`` exactly; at
    and above it the ceiling is returned, where SCAN's switching function has
    saturated. Differentiable in the
    column, so a potential taken through it inherits the column's
    regularization rather than the raw indicator's response. The inverse's
    division is guarded (the column is strictly positive by construction,
    floor ``width / 2``; the guard keeps the unselected branch finite under
    differentiation).
    """
    safe = jnp.where(alpha_column > 0.0, alpha_column, 1.0)
    return jnp.where(alpha_column < _ALPHA_MAX,
                     invert_smooth_positive_part(safe, _ALPHA_SMOOTHING_WIDTH),
                     alpha_column)


class _AlecLOB(eqx.Module):
    """Output-range squash with limit marked static.

    Re-implements library xcquinox.net.LOB with limit as eqx.field(static=True)
    so gradient descent cannot modify the physical constant.

    When used for the exchange path (limit=1.804 = 1 + kappa_PBE) the
    functional form coincides with a local Lieb-Oxford-style ceiling on F_x
    (Lieb & Oxford 1981; PBE 1996 eq. 14).  Dick & Fernández-Serra (PRB 104
    L161109, 2021) use 1.174 for the exchange ceiling.

    When used for the correlation path (limit=2.0) the purpose is
    NON-NEGATIVITY of F_c, not a Lieb-Oxford bound.  The I₂(x) transform in
    Dick (2021) eq. (13) maps the network pre-activation through a symmetric
    sigmoid so that F_c ∈ [0, 2]; the upper value 2 is an incidental
    byproduct of the symmetric form, NOT a Lieb-Oxford constraint (the
    Lieb-Oxford theorem bounds the total E_xc, never F_c alone)."""
    limit: float = eqx.field(static=True)

    def __init__(self, limit: float):
        if not isinstance(limit, (int, float)) or isinstance(limit, bool):
            raise TypeError(
                f"_AlecLOB.limit must be a plain Python int/float "
                f"(got {type(limit).__name__})."
            )
        if not math.isfinite(limit):
            raise ValueError(
                f"_AlecLOB.limit must be finite (got {limit}); "
                f"float('inf')/float('nan') would produce NaN in the "
                f"forward pass via log(limit - 1)."
            )
        if limit <= 1.0:
            raise ValueError(
                f"_AlecLOB.limit must be > 1.0 (got {limit}); "
                f"the log(limit - 1) term requires a positive argument."
            )
        self.limit = limit

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        # Matches xcquinox/net.py:40 (LOB.__call__) exactly.
        return self.limit * jax.nn.sigmoid(x - jnp.log(self.limit - 1.0)) - 1.0


class AlecGGA_XNet(eqx.Module):
    """Exchange enhancement network matching GGA_FxNet_extended verbatim.

    Input: 1-D tensor ``[rho, sigma, *extras]``.
    Output: scalar 1 + F_x^enhancement.

    MLP coordinates, by ``descriptor_coordinates``:

    * ``"legacy"`` -- ``[s or its log transform, *extras]`` (today's layout,
      byte for byte; the meta-GGA extras carry the raw clamped indicator).
    * ``"dfs"`` -- ``[x_s, *extras]`` with ``x_s = (1 - exp(-s^2)) ln(s + 1)``
      of the doubled channel and, on the meta-GGA rung, ``x_alpha =
      ln((alpha + 1)/2)`` of the raw indicator in place of the indicator
      column: the inputs of the DFS exchange network, which reads the
      reduced gradient (and the indicator) and never the density (dpyscfl
      net.py ``get_scf`` lines 745 and 750, ``X_L(n_input=1, use=[1])`` and
      ``X_L(n_input=2, use=[1, 2])``). The width is the legacy width.
    * ``"paper"`` -- the published clone's coordinates (arXiv:2605.10331,
      ``preprocessing.py``): for the exchange network the same as ``"dfs"``,
      the transformed reduced gradient alone.

    ``ueg_gate`` selects the uniform-gas prefactor on the GGA rungs:
    ``"tanh2"`` is ``tanh(s)^2``, ``"x2"`` the published clone's
    ``(1 - exp(-s^2)) ln(1 + s)`` (``models.py``, ``lobf(x2 * netterm)``).

    With ``parent`` set the network is anchored to its parent functional
    (``parents.py``): see ``_core``.
    """
    n_extra_features: int = eqx.field(static=True)
    lob_lim: float | None = eqx.field(static=True)
    lower_rho_cutoff: float = eqx.field(static=True)
    use_self_attention: bool = eqx.field(static=True)
    num_heads: int = eqx.field(static=True)
    # When True, applies the Dick XCDiff log-transform
    # ``(1 - exp(-s²)) · log(s + 1)`` to the reduced-gradient feature before
    # the MLP. Prevents feature magnitude saturation for large ``s``. The
    # ``tanh(s)²`` UEG gate uses raw ``s`` (structural physics constraint, not
    # a feature transform).
    descriptor_log_transform: bool = eqx.field(default=False, static=True)
    # Meta-GGA (DFS-faithful, PRB 104 L161109 Eq. 12): when True the GGA UEG gate
    # ``tanh(s)^2`` becomes DFS's ``(x2 + tanh^2(x3))`` prefactor, where x2 is the
    # log-transformed s ``(1-e^{-s^2}) ln(s+1)`` and ``x3 = ln((alpha+1)/2)``, so the
    # gate -> 0 (UEG) at s=0 AND alpha=1. ``alpha`` is read from the descriptor
    # ``features`` at ``metagga_alpha_index`` (the MetaGGAAlphaDescriptor column).
    # Pair with ``lob_lim=1.174`` for the DFS exchange ceiling.
    meta_gga: bool = eqx.field(default=False, static=True)
    metagga_alpha_index: int = eqx.field(default=-1, static=True)
    # Physical constraints enforced INTRINSICALLY by the network forward, so the
    # same constrained functional is used in pretraining, training, and eval.
    # Stored static (constraint params are all static -> no array leaves) so the
    # serialized leaf stream is unchanged.
    constraints: tuple = eqx.field(static=True)
    # Parent anchor: one of parents.PARENTS ("pbe" | "scan" | "r2scan") or None.
    # The parent's F_x is evaluated on the row's physical inputs and the gated
    # MLP output is added in the PRE-IMAGE of the bounded map, so the network
    # returns the parent when its MLP is zero. Static: it is part of the
    # treedef, not of the leaf stream, so a checkpoint does not reveal it (the
    # record beside the checkpoint does). None = today's network, byte for byte.
    parent: str | None = eqx.field(default=None, static=True)
    # The coordinates the MLP reads the row in, "legacy" | "dfs" | "paper"
    # (class docstring).
    descriptor_coordinates: str = eqx.field(default="legacy", static=True)
    # The uniform-gas gate in front of the MLP on the GGA rungs, "tanh2"
    # (tanh(s)^2, every model built before the field) | "x2" (the published
    # clone's (1 - exp(-s^2)) ln(1 + s)). Static: part of the class record
    # beside a checkpoint, not of the leaf stream (config.UEG_GATES).
    ueg_gate: str = eqx.field(default="tanh2", static=True)
    # The second-order gradient expansion fixed by construction: with a
    # coefficient mu the gated output gains mu a/(a - 1) (1 - exp(-s^2)), a
    # being the bounded map's limit, so that F_x = 1 + mu s^2 + O(s^3) for
    # every network state (the map's slope at 0 is (a - 1)/a); None is a
    # network without the term. Static, with no parameter of its own: the leaf
    # stream is unchanged and the class record beside a checkpoint states it.
    # Requires the x2 gate (the network's term is then O(s^3)), the GGA rung,
    # no parent anchor (the anchored pre-image already carries the parent's
    # curvature), the built-in map, and no exchange constraint that wraps the
    # forward (ueg_limit zeroes the curvature; lieb_oxford scales it by the
    # slope of a second map).
    gea_mu: float | None = eqx.field(default=None, static=True)
    # The MLP's front end (config.ArchitectureConfig states the fields):
    # ``activation`` "gelu" (the library MLP) or "sine" (SIREN: sin(omega_0
    # (W x + b)) at every hidden layer, SIREN's initialization);
    # ``fourier_features`` m > 0 feeds the MLP [sin(2 pi B v), cos(2 pi B v)]
    # of its input row v in place of v, B the (m, d) matrix ``fourier_b``
    # drawn once from ``fourier_seed`` with ``fourier_scale`` frequencies per
    # coordinate range (fourier_features.frequency_matrix) and held static:
    # no parameter, no leaf, the class record states its digest.
    activation: str = eqx.field(default="gelu", static=True)
    omega_0: float = eqx.field(default=1.0, static=True)
    fourier_features: int = eqx.field(default=0, static=True)
    fourier_scale: float = eqx.field(default=1.0, static=True)
    fourier_seed: int = eqx.field(default=0, static=True)
    fourier_b: tuple | None = eqx.field(default=None, static=True)
    # The network behind the front end: "mlp" or "kan" (a Kolmogorov-Arnold
    # network of B-spline edge functions on fixed grids, kan_grid intervals
    # of degree kan_order per edge; config states the fields).
    network: str = eqx.field(default="mlp", static=True)
    kan_grid: int = eqx.field(default=0, static=True)
    kan_order: int = eqx.field(default=0, static=True)
    net: eqx.Module
    attention: _xnet.SelfAttentionBlock | None
    lobf: _AlecLOB | None

    def __init__(self, *, n_extra_features: int, depth: int, nodes: int,
                 use_self_attention: bool = False, seed: int = 42,
                 lob_lim: float | None = 1.804,
                 lower_rho_cutoff: float = 1e-12,
                 num_heads: int = 1,
                 constraints: tuple = (),
                 descriptor_log_transform: bool = False,
                 meta_gga: bool = False,
                 metagga_alpha_index: int = -1,
                 zero_init_final_layer: bool = False,
                 parent: str | None = None,
                 descriptor_coordinates: str = "legacy",
                 ueg_gate: str = "tanh2",
                 gea_mu: float | None = None,
                 activation: str = "gelu",
                 omega_0: float = 1.0,
                 fourier_features: int = 0,
                 fourier_scale: float = 1.0,
                 fourier_seed: int = 0,
                 extra_feature_ranges: tuple | None = None,
                 network: str = "mlp",
                 kan_grid: int = 0,
                 kan_order: int = 0,
                 extra_feature_bounds: tuple | None = None):
        if use_self_attention and nodes % num_heads != 0:
            raise ValueError(
                f"AlecGGA_XNet: use_self_attention=True requires "
                f"nodes ({nodes}) divisible by num_heads ({num_heads})"
            )
        if parent is not None and parent not in PARENTS:
            raise ValueError(
                f"AlecGGA_XNet: parent must be one of {PARENTS} or None, "
                f"got {parent!r}"
            )
        if parent is not None and lob_lim is None:
            raise ValueError(
                "AlecGGA_XNet: a parent anchor adds the network's output in "
                "the pre-image of the built-in bounded map, so lob_lim=None "
                "(a lieb_oxford constraint without double_lob_clamp_allowed) "
                "cannot be anchored"
            )
        if descriptor_coordinates not in DESCRIPTOR_COORDINATES:
            raise ValueError(
                f"AlecGGA_XNet: descriptor_coordinates must be one of "
                f"{DESCRIPTOR_COORDINATES}, got {descriptor_coordinates!r}"
            )
        if ueg_gate not in UEG_GATES:
            raise ValueError(
                f"AlecGGA_XNet: ueg_gate must be one of {UEG_GATES}, got "
                f"{ueg_gate!r}"
            )
        if meta_gga and ueg_gate != "tanh2":
            raise ValueError(
                f"AlecGGA_XNet: ueg_gate={ueg_gate!r} is a GGA-rung gate; the "
                "meta-GGA rung's gate is the reference implementation's "
                "x2 + tanh^2(x3), which already carries x2"
            )
        if gea_mu is not None:
            if (isinstance(gea_mu, bool) or not isinstance(gea_mu, (int, float))
                    or not math.isfinite(float(gea_mu)) or float(gea_mu) <= 0.0):
                raise ValueError(
                    f"AlecGGA_XNet: gea_mu must be a positive finite number "
                    f"(the resolved coefficient), got {gea_mu!r}")
            if ueg_gate != "x2":
                raise ValueError(
                    f"AlecGGA_XNet: gea_mu={gea_mu!r} fixes the s^2 coefficient "
                    "only under the x2 gate, whose network term is O(s^3); "
                    f"under ueg_gate={ueg_gate!r} the network adds its own "
                    "s^2 term")
            if meta_gga:
                raise ValueError(
                    f"AlecGGA_XNet: gea_mu={gea_mu!r} is a GGA-rung "
                    "construction; the meta-GGA gate carries the indicator")
            if parent is not None:
                raise ValueError(
                    f"AlecGGA_XNet: gea_mu={gea_mu!r} cannot be combined with "
                    f"the parent anchor {parent!r}: the anchored pre-image "
                    "already carries the parent's curvature")
            if lob_lim is None:
                raise ValueError(
                    f"AlecGGA_XNet: gea_mu={gea_mu!r} is stated in the "
                    "pre-image of the built-in bounded map, so lob_lim=None "
                    "cannot carry it")
            wrapping = sorted({getattr(c, "registry_name", type(c).__name__)
                               for c in constraints
                               if getattr(c, "registry_name", "")
                               in ("ueg_limit", "lieb_oxford")})
            if wrapping:
                raise ValueError(
                    f"AlecGGA_XNet: gea_mu={gea_mu!r} cannot be combined with "
                    f"the exchange constraint(s) {wrapping}: they wrap the "
                    "forward and change the curvature at s = 0 (ueg_limit "
                    "zeroes it, lieb_oxford scales it by a second map's slope)")
            gea_mu = float(gea_mu)
        self.gea_mu = gea_mu
        ranges = _extra_ranges("AlecGGA_XNet", n_extra_features,
                               fourier_features, extra_feature_ranges)
        bounds = _extra_bounds("AlecGGA_XNet", n_extra_features, network,
                               extra_feature_bounds)
        check_front_end("AlecGGA_XNet", activation=activation, omega_0=omega_0,
                        fourier_features=fourier_features,
                        fourier_scale=fourier_scale, fourier_seed=fourier_seed,
                        descriptor_coordinates=descriptor_coordinates,
                        descriptor_log_transform=descriptor_log_transform,
                        extra_feature_ranges=ranges, network=network,
                        kan_grid=kan_grid, kan_order=kan_order,
                        attention=use_self_attention,
                        extra_feature_bounds=bounds)
        self.activation = activation
        self.omega_0 = float(omega_0)
        self.fourier_features = int(fourier_features)
        self.fourier_scale = float(fourier_scale)
        self.fourier_seed = int(fourier_seed)
        self.network = str(network)
        self.kan_grid = int(kan_grid)
        self.kan_order = int(kan_order)
        self.ueg_gate = ueg_gate
        self.n_extra_features = n_extra_features
        self.lob_lim = lob_lim
        self.lower_rho_cutoff = lower_rho_cutoff
        self.use_self_attention = use_self_attention
        self.num_heads = num_heads
        self.descriptor_log_transform = descriptor_log_transform
        self.meta_gga = meta_gga
        self.metagga_alpha_index = metagga_alpha_index
        self.constraints = tuple(constraints)
        self.parent = parent
        self.descriptor_coordinates = descriptor_coordinates

        # The exchange MLP's width is the same in both coordinate sets: the
        # DFS exchange network reads the reduced gradient (and the indicator,
        # which is already an extras column) and never the density.
        in_size = 1 + n_extra_features
        # The Fourier map, when on: the scales follow the resolved coordinate
        # set (fourier_features.scales_for); the MLP then reads 2m features.
        self.fourier_b = (
            _ff.frequency_matrix(
                self.fourier_seed, self.fourier_features,
                _ff.scales_for("x", descriptor_coordinates,
                               descriptor_log_transform, False, ranges),
                self.fourier_scale)
            if self.fourier_features else None)
        if self.fourier_b is not None:
            in_size = 2 * self.fourier_features

        key = jax.random.PRNGKey(seed)
        keys = jax.random.split(key, 2)
        if self.network == "kan":
            # The Kolmogorov-Arnold network on the row's bounds (kan.bounds_for
            # states the row), from the same key the MLP would take.
            self.net = _kan.KAN(
                in_size, nodes, depth,
                _kan.bounds_for("x", descriptor_coordinates,
                                descriptor_log_transform, False, bounds),
                self.kan_grid, self.kan_order, keys[0])
        else:
            self.net = eqx.nn.MLP(
                in_size=in_size, out_size=1, depth=depth, width_size=nodes,
                activation=jax.nn.gelu, key=keys[0],
            )
            if self.activation == "sine":
                # SIREN's initialization from a key of its own, so the split
                # above and every GELU network's draw are unchanged.
                self.net = _siren_initialized(self.net, self.omega_0,
                                              jax.random.fold_in(key, 1))
        # Zero the final layer so 1 + LOB(tanh(s)² · net) ≈ 1 at init,
        # ensuring the untrained network returns F_x=1 -- Slater/LDA exchange (the
        # uniform-gas limit, since F multiplies lda_x in models.py), NOT PBE.
        if zero_init_final_layer:
            self.net = (_kan.zeroed_last_layer(self.net)
                        if self.network == "kan" else eqx.tree_at(
                lambda m: (m.layers[-1].weight, m.layers[-1].bias),
                self.net,
                replace=(jnp.zeros_like(self.net.layers[-1].weight),
                         jnp.zeros_like(self.net.layers[-1].bias))))
        self.attention = (
            _xnet.SelfAttentionBlock(hidden_size=nodes, num_heads=num_heads, key=keys[1])
            if use_self_attention else None
        )
        self.lobf = _AlecLOB(limit=lob_lim) if lob_lim is not None else None

    def _core(self, rho, sigma, features, raw=False):
        """Unconstrained exchange forward: (rho, sigma, features) -> 1 + F_x.

        This is the raw MLP path (reduced-gradient feature, tanh gate, optional
        built-in ``lobf`` wrap). The physical constraints in ``self.constraints``
        wrap THIS function, composed in ``__call__``, so a constraint that
        re-invokes its inner_fn at a rescaled density (e.g. ScalingSymmetric)
        re-runs the full forward, exactly as the model-level composition did.

        With ``parent`` set the gated output enters in the pre-image of the
        bounded map at the parent's value, ``1 + L(z_parent + gated)`` with
        ``z_parent = lob_preimage(F_parent, limit)``,
        so ``gated = 0`` returns ``F_parent`` to round-off and
        ``F`` stays in ``(0, limit)`` for every ``gated``; ``raw=True`` returns
        ``F_parent + gated`` instead, the unsquashed value ``eval_core``
        reports. ``raw`` has no effect on an unanchored network, whose path is
        today's byte for byte."""
        rho = jnp.maximum(rho, self.lower_rho_cutoff)
        sigma = jnp.maximum(sigma, 0.0)

        k_F = (3 * jnp.pi**2 * rho) ** (1 / 3)
        s = jnp.sqrt(sigma) / (2 * k_F * rho)
        s = jnp.atleast_1d(s).flatten()

        # The raw iso-orbital indicator the row's smoothed, capped column
        # encodes (``_raw_indicator``): read by the DFS coordinate x_alpha and
        # by the meta-GGA parents (SCAN, r2SCAN). None on the GGA rungs.
        alpha_raw = None
        alpha_dom = None
        if self.meta_gga:
            alpha_column = jnp.atleast_1d(features).flatten()[
                self.metagga_alpha_index]
            alpha_raw = _raw_indicator(alpha_column)
            alpha_dom = _domain_indicator(alpha_column)

        # When descriptor_log_transform=True, feed the MLP a Dick XCDiff
        # log-compressed s; otherwise raw s. The tanh(s)² UEG gate below is
        # ALWAYS computed from raw s (it's a structural physics constraint,
        # not a feature transform).
        if self.descriptor_coordinates in ("dfs", "paper"):
            # DFS coordinates, dpyscfl net.py get_descriptors, spin-scaling
            # branch (the exchange network's): x_s = (1 - exp(-s^2)) ln(s + 1)
            # of the doubled channel (lines 195-198; PRB 104 L161109 eq. 9).
            # The exchange MLP reads x_s alone at the GGA level (get_scf line
            # 745, X_L(n_input=1, use=[1])) and x_s with x_alpha at the
            # meta-GGA level (line 750, use=[1, 2]; x_alpha below).
            s_mlp = _dfs_log_transform(s)
        elif self.descriptor_log_transform:
            s_mlp = (1.0 - jnp.exp(-s * s)) * jnp.log(s + 1.0)
        else:
            s_mlp = s

        if self.n_extra_features > 0:
            extras = jnp.atleast_1d(features).flatten()
            if self.descriptor_coordinates in ("dfs", "paper") and self.meta_gga:
                # x_alpha = ln((alpha + 1)/2) of the RAW indicator (dpyscfl
                # net.py line 220; eq. 10) in place of the raw clamped column
                # the legacy layout feeds; the other extras are unchanged.
                extras = extras.at[self.metagga_alpha_index].set(
                    _dfs_indicator_coordinate(alpha_dom))
            netinp = jnp.concatenate([s_mlp, extras])
        else:
            netinp = s_mlp

        if self.meta_gga:
            # DFS Eq. 12 meta-GGA UEG-recovery prefactor (x2 + tanh^2(x3)): x2 =
            # log-transformed s, x3 = ln((alpha+1)/2) of the RAW iso-orbital
            # indicator. The stored column is the smoothed, capped
            # min(p(alpha_raw), _ALPHA_MAX) (metagga.compute_alpha), which at
            # the uniform-gas point alpha_raw = 1 reads 1 + width^2/4 and at
            # alpha_raw = 0 reads width/2, so a gate read off the column misses
            # the UEG point by O(width): tanh^2(x3) is exactly 0 only at
            # alpha_raw = 1. The gate therefore reads the same raw indicator
            # the DFS-coordinate MLP input reads (_dfs_indicator_coordinate of
            # alpha_dom, floored at _DFS_INDICATOR_FLOOR so the logarithm stays
            # defined on an unphysical row), on every coordinate set. Under the
            # legacy coordinates the MLP still receives the raw clamped column
            # (feeding it x3 would invalidate existing checkpoints).
            x2 = (1.0 - jnp.exp(-s * s)) * jnp.log(s + 1.0)
            x3 = _dfs_indicator_coordinate(alpha_dom)
            tanhterm = jnp.atleast_1d(x2).flatten() + jnp.tanh(x3) ** 2
        elif self.ueg_gate == "x2":
            # The published clone's prefactor (arXiv:2605.10331 models.py,
            # ``lobf(x2 * netterm)``): the transformed reduced gradient of the
            # row's s, in place of tanh(s)^2.
            tanhterm = _dfs_log_transform(s)
        else:
            tanhterm = jnp.tanh(s) ** 2

        if self.fourier_b is not None:
            netinp = _fourier_features(netinp, self.fourier_b)
        netterm = _mlp_apply(self.net, self.attention, self.activation,
                             self.omega_0, netinp)

        gated = tanhterm * netterm
        if self.gea_mu is not None:
            # The second-order gradient expansion in the pre-image: the
            # map's slope at 0 is (a - 1)/a, so mu a/(a - 1) s^2 there is
            # mu s^2 in F_x; the gate's own damping factor 1 - exp(-s^2)
            # (s^2 - s^4/2 + ...) keeps the term bounded at large s, where
            # it saturates at mu a/(a - 1).
            gated = gated + (self.gea_mu * self.lob_lim / (self.lob_lim - 1.0)
                             * (1.0 - jnp.exp(-s * s)))
        if self.parent is not None:
            f_parent = parent_fx(self.parent, rho, sigma, alpha_raw)
            if raw:
                return (f_parent + gated).squeeze()
            z_parent = lob_preimage(f_parent, self.lobf.limit)
            return 1 + self.lobf(z_parent + gated).squeeze()
        if self.lobf is not None:
            lobterm = self.lobf(gated)
            return 1 + lobterm.squeeze()
        return 1 + gated.squeeze()

    def eval_core(self, inputs: jnp.ndarray) -> jnp.ndarray:
        """UNCONSTRAINED 1 + F_x for a packed ``[rho, sigma, *extras]`` row.

        Exposed for introspection (constraint-violation reporting), which needs
        the raw value to compare against the constrained output. An anchored
        network reports ``F_parent + gated``, the value before the bounded
        map; an unanchored one reports today's core value."""
        return self._core(inputs[0], inputs[1], inputs[2:], raw=True)

    def __call__(self, inputs: jnp.ndarray) -> jnp.ndarray:
        rho = inputs[0]
        sigma = inputs[1]
        features = inputs[2:]
        chain = _compose_constraints(self._core, self.constraints)
        return chain(rho, sigma, features)


class AlecGGA_CNet(eqx.Module):
    """Correlation enhancement network matching GGA_FcNet_extended verbatim.

    Differs from AlecGGA_XNet: feature base is [rs, s] (MLP in_size = 2 + extras),
    lob_lim defaults to 2.0.

    The default lob_lim=2.0 is NOT a Lieb-Oxford bound on F_c.  It implements
    the I₂(x) non-negativity squash from Dick & Fernández-Serra (PRB 104
    L161109, 2021) eq. (13): a symmetric sigmoid maps the pre-activation to
    F_c ∈ [0, 2], ensuring the correlation enhancement factor is non-negative.
    The value 2.0 is an artefact of the symmetric form; the Lieb-Oxford
    theorem constrains the total E_xc, not F_c individually.

    MLP coordinates, by ``descriptor_coordinates``:

    * ``"legacy"`` -- ``[rs, s (each optionally log-transformed), x1 =
      spinscale (polarized only), *extras]``, today's layout byte for byte.
    * ``"dfs"`` -- ``[x0, x1, x_s, *extras]`` in the order the DFS correlation
      network consumes them (dpyscfl net.py ``get_scf`` lines 746 and 751,
      ``C_L(n_input=3)`` and ``C_L(n_input=4)``): ``x0 = ln(rho^(1/3) + 1e-5)``,
      ``x1 = ln(0.5 [(1 + zeta)^(4/3) + (1 - zeta)^(4/3)])``, ``x_s =
      (1 - exp(-s^2)) ln(s + 1)`` of the TOTAL density, and on the meta-GGA
      rung ``x_alpha = ln((alpha + 1)/2)`` of the raw indicator in place of
      the indicator column. Requires the polarized network (``x1`` is a DFS
      input); the width is ``3 + n_extra_features``, the legacy polarized
      width.
    * ``"paper"`` -- the published clone's coordinates (arXiv:2605.10331,
      ``preprocessing.py``): the ``"dfs"`` set with the same epsilon inside
      the spin coordinate, ``x1 = ln(spinscale + 1e-5)``.

    ``ueg_gate`` selects the uniform-gas prefactor on the GGA rungs as for
    the exchange network: ``"tanh2"`` or the published ``"x2"``.

    With ``parent`` set the network is anchored to its parent functional
    relative to the model's polarized PW92 baseline (``parents.pbe_fc``):
    see ``_core``. An anchored correlation network must be
    polarization-aware; a zeta-blind one is refused at construction.
    """
    n_extra_features: int = eqx.field(static=True)
    lob_lim: float | None = eqx.field(static=True)
    lower_rho_cutoff: float = eqx.field(static=True)
    use_self_attention: bool = eqx.field(static=True)
    num_heads: int = eqx.field(static=True)
    use_spin_polarization: bool = eqx.field(static=True)
    # When True, applies the ``(1 - exp(-x²)) · log(x + 1)`` transform to both
    # MLP inputs ``rs`` and ``s`` before concatenation with extras (prevents
    # feature magnitude saturation). This is DFS's reduced-gradient form (Eq. 9);
    # applying it to the density feature ``rs`` DEVIATES from DFS Eq. 7, which
    # uses a plain log on the density variable ``x0 = n^{1/3}`` (see ``_core``).
    # The ``tanh(s)²`` UEG gate uses raw ``s`` (structural physics constraint).
    descriptor_log_transform: bool = eqx.field(default=False, static=True)
    # Meta-GGA (DFS Eq. 13): same (x2 + tanh^2(x3)) UEG-recovery prefactor as the
    # X-net; alpha read from the descriptor features at metagga_alpha_index. lob_lim
    # stays 2.0 (F_c non-negativity, not a Lieb-Oxford bound).
    meta_gga: bool = eqx.field(default=False, static=True)
    metagga_alpha_index: int = eqx.field(default=-1, static=True)
    # Physical constraints enforced intrinsically by the forward (see XNet).
    constraints: tuple = eqx.field(static=True)
    # Parent anchor, "pbe" | "scan" | "r2scan" | None (see AlecGGA_XNet.parent).
    parent: str | None = eqx.field(default=None, static=True)
    # The coordinates the MLP reads the row in, "legacy" | "dfs" | "paper"
    # (class docstring).
    descriptor_coordinates: str = eqx.field(default="legacy", static=True)
    # The uniform-gas gate in front of the MLP on the GGA rungs, "tanh2"
    # (tanh(s)^2, every model built before the field) | "x2" (the published
    # clone's (1 - exp(-s^2)) ln(1 + s)). Static: part of the class record
    # beside a checkpoint, not of the leaf stream (config.UEG_GATES).
    ueg_gate: str = eqx.field(default="tanh2", static=True)
    # The MLP front end, as on the exchange network (AlecGGA_XNet states the
    # fields); the Fourier matrix is drawn from fourier_seed + 1.
    activation: str = eqx.field(default="gelu", static=True)
    omega_0: float = eqx.field(default=1.0, static=True)
    fourier_features: int = eqx.field(default=0, static=True)
    fourier_scale: float = eqx.field(default=1.0, static=True)
    fourier_seed: int = eqx.field(default=0, static=True)
    fourier_b: tuple | None = eqx.field(default=None, static=True)
    # The network behind the front end: "mlp" or "kan" (a Kolmogorov-Arnold
    # network of B-spline edge functions on fixed grids, kan_grid intervals
    # of degree kan_order per edge; config states the fields).
    network: str = eqx.field(default="mlp", static=True)
    kan_grid: int = eqx.field(default=0, static=True)
    kan_order: int = eqx.field(default=0, static=True)
    net: eqx.Module
    attention: _xnet.SelfAttentionBlock | None
    lobf: _AlecLOB | None

    def __init__(self, *, n_extra_features: int, depth: int, nodes: int,
                 use_self_attention: bool = False, seed: int = 42,
                 lob_lim: float | None = 2.0,
                 lower_rho_cutoff: float = 1e-12,
                 num_heads: int = 1,
                 use_spin_polarization: bool = False,
                 constraints: tuple = (),
                 descriptor_log_transform: bool = False,
                 meta_gga: bool = False,
                 metagga_alpha_index: int = -1,
                 zero_init_final_layer: bool = False,
                 parent: str | None = None,
                 descriptor_coordinates: str = "legacy",
                 ueg_gate: str = "tanh2",
                 activation: str = "gelu",
                 omega_0: float = 1.0,
                 fourier_features: int = 0,
                 fourier_scale: float = 1.0,
                 fourier_seed: int = 0,
                 extra_feature_ranges: tuple | None = None,
                 network: str = "mlp",
                 kan_grid: int = 0,
                 kan_order: int = 0,
                 extra_feature_bounds: tuple | None = None):
        if use_self_attention and nodes % num_heads != 0:
            raise ValueError(
                f"AlecGGA_CNet: use_self_attention=True requires "
                f"nodes ({nodes}) divisible by num_heads ({num_heads})"
            )
        if parent is not None and parent not in PARENTS:
            raise ValueError(
                f"AlecGGA_CNet: parent must be one of {PARENTS} or None, "
                f"got {parent!r}"
            )
        if parent is not None and not use_spin_polarization:
            raise ValueError(
                "AlecGGA_CNet: an anchored correlation network must be "
                "polarization-aware (use_spin_polarization=True). The parent's "
                "correlation is divided by the model's zeta-dependent PW92 "
                "baseline, and the pretraining data forms its open-shell Fc "
                "targets against that same baseline; a zeta-blind network "
                "multiplies the unpolarized baseline instead, and the two "
                "disagree on open shells (measured 14.9 mHa on the N atom's "
                "correlation term)"
            )
        if parent is not None and lob_lim is None:
            raise ValueError(
                "AlecGGA_CNet: a parent anchor adds the network's output in "
                "the pre-image of the built-in bounded map, so lob_lim=None "
                "cannot be anchored"
            )
        if descriptor_coordinates not in DESCRIPTOR_COORDINATES:
            raise ValueError(
                f"AlecGGA_CNet: descriptor_coordinates must be one of "
                f"{DESCRIPTOR_COORDINATES}, got {descriptor_coordinates!r}"
            )
        if (descriptor_coordinates in ("dfs", "paper")
                and not use_spin_polarization):
            raise ValueError(
                f"AlecGGA_CNet: descriptor_coordinates={descriptor_coordinates!r} "
                "requires use_spin_polarization=True: x1 = ln(spinscale) is an "
                "input of the DFS correlation network (dpyscfl net.py line "
                "191), which a zeta-blind row does not carry"
            )
        if ueg_gate not in UEG_GATES:
            raise ValueError(
                f"AlecGGA_CNet: ueg_gate must be one of {UEG_GATES}, got "
                f"{ueg_gate!r}"
            )
        if meta_gga and ueg_gate != "tanh2":
            raise ValueError(
                f"AlecGGA_CNet: ueg_gate={ueg_gate!r} is a GGA-rung gate; the "
                "meta-GGA rung's gate is the reference implementation's "
                "x2 + tanh^2(x3), which already carries x2"
            )
        self.ueg_gate = ueg_gate
        self.parent = parent
        self.descriptor_coordinates = descriptor_coordinates
        self.n_extra_features = n_extra_features
        self.lob_lim = lob_lim
        self.lower_rho_cutoff = lower_rho_cutoff
        self.use_self_attention = use_self_attention
        self.num_heads = num_heads
        self.descriptor_log_transform = descriptor_log_transform
        self.meta_gga = meta_gga
        self.metagga_alpha_index = metagga_alpha_index
        self.constraints = tuple(constraints)
        # When True, the correlation network takes a spin-polarization input
        # feature x1 = 1/2[(1+zeta)^{4/3}+(1-zeta)^{4/3}] (Dick & Fernández-Serra
        # 2021 eq. 4) allowing the correlation functional to depend on relative
        # spin density. Zeta is packed at inputs[2], descriptor extras at
        # inputs[3:].
        self.use_spin_polarization = use_spin_polarization
        ranges = _extra_ranges("AlecGGA_CNet", n_extra_features,
                               fourier_features, extra_feature_ranges)
        bounds = _extra_bounds("AlecGGA_CNet", n_extra_features, network,
                               extra_feature_bounds)
        check_front_end("AlecGGA_CNet", activation=activation, omega_0=omega_0,
                        fourier_features=fourier_features,
                        fourier_scale=fourier_scale, fourier_seed=fourier_seed,
                        descriptor_coordinates=descriptor_coordinates,
                        descriptor_log_transform=descriptor_log_transform,
                        extra_feature_ranges=ranges, network=network,
                        kan_grid=kan_grid, kan_order=kan_order,
                        attention=use_self_attention,
                        extra_feature_bounds=bounds)
        self.activation = activation
        self.omega_0 = float(omega_0)
        self.fourier_features = int(fourier_features)
        self.fourier_scale = float(fourier_scale)
        self.fourier_seed = int(fourier_seed)
        self.network = str(network)
        self.kan_grid = int(kan_grid)
        self.kan_order = int(kan_order)

        in_size = 2 + (1 if use_spin_polarization else 0) + n_extra_features
        # The Fourier map, when on (the polarized row [x_0, x_1, x_s,
        # *extras] of the paper and dfs coordinates, or the legacy row [r_s,
        # s, (spin scale), *extras] under the log transform): the scales
        # follow the resolved coordinate set and the row's composition
        # (fourier_features.scales_for); the matrix is drawn from
        # fourier_seed + 1, the exchange network's from fourier_seed, as the
        # networks' own seeds are seed and seed + 1.
        self.fourier_b = (
            _ff.frequency_matrix(
                self.fourier_seed + _ff.CORRELATION_SEED_OFFSET,
                self.fourier_features,
                _ff.scales_for("c", descriptor_coordinates,
                               descriptor_log_transform, use_spin_polarization,
                               ranges),
                self.fourier_scale)
            if self.fourier_features else None)
        if self.fourier_b is not None:
            in_size = 2 * self.fourier_features

        key = jax.random.PRNGKey(seed)
        keys = jax.random.split(key, 2)
        if self.network == "kan":
            # The Kolmogorov-Arnold network on the row's bounds (kan.bounds_for
            # states the row), from the same key the MLP would take.
            self.net = _kan.KAN(
                in_size, nodes, depth,
                _kan.bounds_for("c", descriptor_coordinates,
                                descriptor_log_transform,
                                use_spin_polarization, bounds),
                self.kan_grid, self.kan_order, keys[0])
        else:
            self.net = eqx.nn.MLP(
                in_size=in_size, out_size=1, depth=depth, width_size=nodes,
                activation=jax.nn.gelu, key=keys[0],
            )
            if self.activation == "sine":
                self.net = _siren_initialized(self.net, self.omega_0,
                                              jax.random.fold_in(key, 1))
        # Zero the final layer so 1 + LOB(tanh(s)² · net) ≈ 1 at init
        # (Fc -> 1, the PW92/LDA-correlation limit, NOT PBE).
        if zero_init_final_layer:
            self.net = (_kan.zeroed_last_layer(self.net)
                        if self.network == "kan" else eqx.tree_at(
                lambda m: (m.layers[-1].weight, m.layers[-1].bias),
                self.net,
                replace=(jnp.zeros_like(self.net.layers[-1].weight),
                         jnp.zeros_like(self.net.layers[-1].bias))))
        self.attention = (
            _xnet.SelfAttentionBlock(hidden_size=nodes, num_heads=num_heads, key=keys[1])
            if use_self_attention else None
        )
        self.lobf = _AlecLOB(limit=lob_lim) if lob_lim is not None else None

    def _core(self, rho, sigma, features, zeta, raw=False):
        """Unconstrained correlation forward: (rho, sigma, features) -> 1 + F_c.

        ``zeta`` (spin polarization) is threaded through as a closed-over scalar
        rather than via the constraint signature, because the c-constraints
        operate on (rho, sigma, F) only, matching the model-level
        ``_batched_network_apply_polarized`` base_fn that also captured zeta.

        With ``parent`` set the gated output enters in the pre-image of the
        bounded map at the parent's value (see ``AlecGGA_XNet._core``), the
        parent's ``F_c`` taken relative to the model's polarized PW92 baseline
        at the row's ``zeta``; ``raw=True`` returns ``F_parent + gated``.
        ``raw`` has no effect on an unanchored network."""
        rho = jnp.maximum(rho, self.lower_rho_cutoff)
        sigma = jnp.maximum(sigma, 0.0)

        rs = (3 / (4 * jnp.pi * rho)) ** (1 / 3)
        k_F = (3 * jnp.pi**2 * rho) ** (1 / 3)
        s = jnp.sqrt(sigma) / (2 * k_F * rho)

        rs = jnp.atleast_1d(rs).flatten()
        s = jnp.atleast_1d(s).flatten()

        # The raw iso-orbital indicator of the row's total density, from its
        # smoothed, capped column (``_raw_indicator``). None on the GGA rungs.
        alpha_raw = None
        alpha_dom = None
        if self.meta_gga:
            alpha_column = jnp.atleast_1d(features).flatten()[
                self.metagga_alpha_index]
            alpha_raw = _raw_indicator(alpha_column)
            alpha_dom = _domain_indicator(alpha_column)

        # Log-transform BOTH rs and s for the MLP input when
        # descriptor_log_transform=True. DELIBERATE DEVIATION from DFS Eq. 7:
        # the C-net density feature is r_s (not DFS's x0 = n^{1/3}), and it is
        # passed through the s-style {1 - exp(-x²)}·log(x + 1) transform (the
        # reduced-gradient form, DFS Eq. 9) rather than the plain log that DFS
        # Eq. 7 applies to the density variable. Documented, not changed (a
        # plain-log density form would invalidate existing checkpoints). zeta
        # (x1) and extras are not transformed. The tanh(s)² UEG gate below is
        # ALWAYS computed from raw s. The "dfs" coordinates below are the DFS
        # form itself, a separate checkpoint family.
        if self.descriptor_log_transform:
            rs_mlp = (1.0 - jnp.exp(-rs * rs)) * jnp.log(rs + 1.0)
            s_mlp = (1.0 - jnp.exp(-s * s)) * jnp.log(s + 1.0)
        else:
            rs_mlp = rs
            s_mlp = s

        if self.descriptor_coordinates in ("dfs", "paper"):
            # DFS coordinates, dpyscfl net.py get_descriptors, the branch
            # without spin scaling (the correlation network's), in the order
            # C_L consumes them (get_scf lines 746 and 751):
            #   x0  = ln(rho^(1/3) + 1e-5)           line 190 (l_1, line 100;
            #                                        loge, line 39); eq. 7
            #   x1  = ln(0.5 [(1+zeta)^(4/3) + (1-zeta)^(4/3)])
            #                                        line 191; eq. 4
            #   x_s = (1 - exp(-s^2)) ln(s + 1)      lines 200, 204; eq. 9,
            #         s of the TOTAL density: the zeta rescaling of s on line
            #         202 is xcdiff's, not dpyscfl's, and is not applied
            #   x_alpha = ln((alpha + 1)/2)          lines 214, 220; eq. 10,
            #         on the meta-GGA rung, in place of the raw indicator
            #         column among the extras
            # (PRB 104 L161109 equation numbers.) The polarized row is
            # required (x1), enforced at construction.
            zeta_c = jnp.clip(zeta, -1.0, 1.0)
            spinscale = 0.5 * ((1.0 + zeta_c) ** (4 / 3) + (1.0 - zeta_c) ** (4 / 3))
            x0 = jnp.atleast_1d(jnp.log(rho ** (1 / 3) + _DFS_LOG_EPS)).flatten()
            if self.descriptor_coordinates == "paper":
                # The published clone puts the same epsilon inside the spin
                # coordinate (preprocessing.py: x1 = log(zeta' + eps_log)).
                x1 = jnp.atleast_1d(
                    jnp.log(spinscale + _DFS_LOG_EPS)).flatten()
            else:
                x1 = jnp.atleast_1d(jnp.log(spinscale)).flatten()
            x_s = _dfs_log_transform(s)
            if self.n_extra_features > 0:
                extras = jnp.atleast_1d(features).flatten()
                if self.meta_gga:
                    extras = extras.at[self.metagga_alpha_index].set(
                        _dfs_indicator_coordinate(alpha_dom))
                netinp = jnp.concatenate([x0, x1, x_s, extras])
            else:
                netinp = jnp.concatenate([x0, x1, x_s])
        elif self.use_spin_polarization:
            # zeta = (rho_a - rho_b)/rho_tot feeds the bounded Dick feature
            # x1 = 1/2[(1+zeta)^{4/3}+(1-zeta)^{4/3}] (in [1, 2^{1/3}] for
            # zeta in [-1,1]; x1=1 at zeta=0, recovering the unpolarized input
            # so an RKS (zeta=0) call sees [rs, s, 1, extras]).
            zeta_c = jnp.clip(zeta, -1.0, 1.0)
            x1 = jnp.atleast_1d(
                0.5 * ((1.0 + zeta_c) ** (4 / 3) + (1.0 - zeta_c) ** (4 / 3))
            ).flatten()
            if self.n_extra_features > 0:
                extras = jnp.atleast_1d(features).flatten()
                netinp = jnp.concatenate([rs_mlp, s_mlp, x1, extras])
            else:
                netinp = jnp.concatenate([rs_mlp, s_mlp, x1])
        elif self.n_extra_features > 0:
            extras = jnp.atleast_1d(features).flatten()
            netinp = jnp.concatenate([rs_mlp, s_mlp, extras])
        else:
            netinp = jnp.concatenate([rs_mlp, s_mlp])

        if self.meta_gga:
            # meta-GGA UEG-recovery prefactor x2 + tanh^2(x3): this reuses the X-net
            # (DFS XC_L exchange) gate form (raw x2) -- a deliberate X/C unification.
            # NOTE it DEVIATES from DFS's correlation C_L, which applies tanh to x2
            # (tanh(x2) + tanh^2(x3); vendored dpyscf/net.py:820). Either form is
            # bounded by the correlation LOB below. x3 = ln((alpha+1)/2) of the
            # RAW indicator recovered from the stored column, the same value the
            # DFS-coordinate MLP input reads (see the X-net gate for why the
            # smoothed column itself misses the UEG point by O(width)). Under the
            # legacy coordinates the MLP still receives the raw clamped column.
            x2 = (1.0 - jnp.exp(-s * s)) * jnp.log(s + 1.0)
            x3 = _dfs_indicator_coordinate(alpha_dom)
            tanhterm = jnp.atleast_1d(x2).flatten() + jnp.tanh(x3) ** 2
        elif self.ueg_gate == "x2":
            # The published clone's prefactor (arXiv:2605.10331 models.py,
            # ``lobf(x2 * netterm)``): the transformed reduced gradient of the
            # row's s, in place of tanh(s)^2.
            tanhterm = _dfs_log_transform(s)
        else:
            tanhterm = jnp.tanh(s) ** 2

        if self.fourier_b is not None:
            netinp = _fourier_features(netinp, self.fourier_b)
        netterm = _mlp_apply(self.net, self.attention, self.activation,
                             self.omega_0, netinp)

        gated = tanhterm * netterm
        if self.parent is not None:
            f_parent = parent_fc(self.parent, rho, sigma, zeta, alpha_raw)
            if raw:
                return (f_parent + gated).squeeze()
            z_parent = lob_preimage(f_parent, self.lobf.limit)
            return 1 + self.lobf(z_parent + gated).squeeze()
        if self.lobf is not None:
            lobterm = self.lobf(gated)
            return 1 + lobterm.squeeze()
        return 1 + gated.squeeze()

    def eval_core(self, inputs: jnp.ndarray) -> jnp.ndarray:
        """UNCONSTRAINED 1 + F_c for a packed input row. Exposed for
        constraint-violation introspection. An anchored network reports
        ``F_parent + gated``, the value before the bounded map."""
        if self.use_spin_polarization:
            return self._core(inputs[0], inputs[1], inputs[3:], inputs[2],
                              raw=True)
        return self._core(inputs[0], inputs[1], inputs[2:], 0.0, raw=True)

    def __call__(self, inputs: jnp.ndarray) -> jnp.ndarray:
        rho = inputs[0]
        sigma = inputs[1]
        if self.use_spin_polarization:
            zeta = inputs[2]
            features = inputs[3:]
        else:
            zeta = 0.0
            features = inputs[2:]
        base = lambda r, s, f: self._core(r, s, f, zeta)  # noqa: E731
        chain = _compose_constraints(base, self.constraints)
        return chain(rho, sigma, features)


def create_network_pair(arch: ArchitectureConfig, seed: int = 42,
                        lower_rho_cutoff: float = 1e-12):
    """Build a fresh (xnet, cnet) pair for the architecture.

    Xnet lob_lim resolved via arch.resolved_xnet_lob_lim (None when
    LiebOxfordBound constraint is active).  Cnet lob_lim resolved via
    arch.resolved_cnet_lob_lim (default 2.0, a non-negativity squash on F_c
    per Dick & Fernández-Serra 2021 eq. (13), not a Lieb-Oxford bound).

    Physical constraints are materialized from the arch and handed to the
    networks, which enforce them INTRINSICALLY in their forward pass.  The same
    constrained functional is therefore used everywhere the network is called,
    pretraining, training, and evaluation, rather than being applied only by
    the composed model at train/eval time.

    ``arch.parent_anchor`` anchors both networks to the architecture's parent
    (``parents.parent_for_arch``: PBE on the GGA rungs, SCAN on the meta-GGA
    rungs) and forces ``zero_init_final_layer`` so the pair returns the parent
    at initialization; it requires ``use_polarized_correlation`` (a zeta-blind
    correlation network is refused, ``ValueError`` naming the architecture).
    A meta-GGA architecture's networks hand the SCAN parent the raw indicator
    recovered from the row's ``metagga`` column (``_raw_indicator``), the
    exchange net on the doubled channel and the correlation net on the total
    density (``parents.scan_fx`` / ``scan_fc`` state the conventions).
    ``arch.descriptor_coordinates`` selects the MLP coordinates ("dfs" and
    "paper" require the polarized correlation network) and ``arch.ueg_gate``
    the uniform-gas gate of the GGA rungs. MLP input widths: exchange
    ``1 + n_extra`` in every coordinate set; correlation ``2 + n_extra``
    (legacy, zeta-blind), ``3 + n_extra`` (legacy polarized, dfs and paper).
    """
    _descs = arch.materialize_descriptors()
    n_extra_features = sum(d.n_features for d in _descs)
    coordinates = getattr(arch, "descriptor_coordinates", "legacy")
    gate = str(getattr(arch, "ueg_gate", "tanh2"))
    # The MLP front end, the same on both networks (config states the
    # fields; an architecture from before them reads the library MLP).
    front_end = dict(
        activation=str(getattr(arch, "activation", "gelu")),
        omega_0=float(getattr(arch, "omega_0", 1.0)),
        fourier_features=int(getattr(arch, "fourier_features", 0)),
        fourier_scale=float(getattr(arch, "fourier_scale", 1.0)),
        fourier_seed=int(getattr(arch, "fourier_seed", 0)),
        network=str(getattr(arch, "network", "mlp")),
        kan_grid=int(getattr(arch, "kan_grid", 0)),
        kan_order=int(getattr(arch, "kan_order", 0)))
    # The descriptor columns' ranges the map divides by and the bounds the
    # spline network puts its grids on, read off the architecture's
    # descriptors only where the map or the spline network is on.
    front_end["extra_feature_ranges"] = (
        tuple(arch.extra_feature_ranges) if front_end["fourier_features"]
        else None)
    front_end["extra_feature_bounds"] = (
        tuple(arch.extra_feature_bounds) if front_end["network"] == "kan"
        else None)
    parent = None
    zero_init_final_layer = arch.zero_init_final_layer
    if getattr(arch, "parent_anchor", False):
        if not arch.use_polarized_correlation:
            raise ValueError(
                f"create_network_pair: architecture {arch.name!r} has "
                "parent_anchor=True with use_polarized_correlation=False. An "
                "anchored correlation network must be polarization-aware: the "
                "parent's correlation is divided by the model's zeta-dependent "
                "PW92 baseline, which the pretraining data's open-shell Fc "
                "targets are also formed against; a zeta-blind network would "
                "multiply the unpolarized baseline instead (measured 14.9 mHa "
                "on the N atom's correlation term). Build the architecture "
                "with use_polarized_correlation=True (every v6 configuration "
                "does)."
            )
        parent = parent_for_arch(arch)
        # The 2026-08-25 record: the final layer is zero whatever
        # the registry entry says, so gated = 0 and F = F_parent at
        # initialization on both the plain and the attention paths.
        zero_init_final_layer = True
    if coordinates in ("dfs", "paper") and not arch.use_polarized_correlation:
        raise ValueError(
            f"create_network_pair: architecture {arch.name!r} has "
            f"descriptor_coordinates={coordinates!r} with "
            "use_polarized_correlation=False; the correlation network of that "
            "coordinate set reads x1 = ln(spinscale), so the polarized "
            "correlation network is required."
        )
    # DFS-faithful meta-GGA: the arch flags meta_gga -> the nets use the
    # (x2 + tanh^2(x3)) UEG gate + (exchange) the 1.174 Lieb-Oxford ceiling, reading
    # alpha from the MetaGGAAlphaDescriptor's column in the concatenated features.
    meta_gga = bool(getattr(arch, "meta_gga", False))
    metagga_alpha_index = -1
    if meta_gga:
        _off = 0
        for d in _descs:
            if type(d).__name__ == "MetaGGAAlphaDescriptor":
                metagga_alpha_index = _off
                break
            _off += d.n_features
    # meta_gga hardcodes the DFS 1.174 exchange ceiling through the core _AlecLOB.
    # LATENT RISK: this bypasses the resolved_xnet_lob_lim -> None suppression
    # signal that disables the core _AlecLOB when a `lieb_oxford` x-constraint is
    # active. No meta_gga arch currently carries a lieb_oxford constraint, so the
    # two bounds never coexist today; if such an arch is ever added, that
    # constraint and this 1.174 core bound would both apply (double-bound) -- gate
    # on arch.resolved_xnet_lob_lim (or drop the constraint) before enabling it.
    xnet = AlecGGA_XNet(
        n_extra_features=n_extra_features, depth=arch.depth, nodes=arch.nodes,
        use_self_attention=arch.attention, seed=seed,
        lob_lim=(1.174 if meta_gga else arch.resolved_xnet_lob_lim),
        lower_rho_cutoff=lower_rho_cutoff,
        num_heads=arch.num_heads,
        constraints=arch.materialize_x_constraints(),
        descriptor_log_transform=arch.descriptor_log_transform,
        meta_gga=meta_gga, metagga_alpha_index=metagga_alpha_index,
        zero_init_final_layer=zero_init_final_layer,
        parent=parent, descriptor_coordinates=coordinates,
        ueg_gate=gate,
        # The gradient-expansion coefficient, resolved by the architecture
        # (a name or a number there; the float here); None for every
        # architecture without the field.
        gea_mu=getattr(arch, "resolved_gea_mu", None),
        **front_end,
    )
    cnet = AlecGGA_CNet(
        n_extra_features=n_extra_features, depth=arch.depth, nodes=arch.nodes,
        use_self_attention=arch.attention, seed=seed + 1,
        lob_lim=arch.resolved_cnet_lob_lim,
        lower_rho_cutoff=lower_rho_cutoff,
        num_heads=arch.num_heads,
        # zeta-aware correlation network when the arch opts in.
        use_spin_polarization=arch.use_polarized_correlation,
        constraints=arch.materialize_c_constraints(),
        descriptor_log_transform=arch.descriptor_log_transform,
        meta_gga=meta_gga, metagga_alpha_index=metagga_alpha_index,
        zero_init_final_layer=zero_init_final_layer,
        parent=parent, descriptor_coordinates=coordinates,
        ueg_gate=gate,
        **front_end,
    )
    return xnet, cnet
