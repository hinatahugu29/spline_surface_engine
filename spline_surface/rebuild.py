"""Rebuilding a patch from its recipe: the compute_* builders, the recipe
registry (RECIPES, @recipe) and compute_from_meta, plus Match Edge's seam
helpers that every rebuild applies last.

No operators live here; operators.py and the tool modules call into this one.
"""
import json

import bpy
import numpy as np

from .bridge.read_curves import read_polyline
from .core.bezier import fit_curve
from .core.coons import close_loop, coons_net, loop_to_sides, orient_loop, snap_corners
from .core.blend import blend_curve_net, blend_insert_net, blend_net, blend_via_net
from .core.corner import corner_net
from .core.fill import fill_patches, side_from_curve, side_from_patch
from .core.tubes import tube_halves, tube_rings
from .core.fillet import fillet_net, multi_fillet
from .core.flange import flange_net
from .core.sweep import sweep_net
from .core.mirror import mirror_net, symmetrize
from .core.network import build_network
from .core.offset import offset_net
from .core.continuity import edge_pair_gap, find_shared_edge, match_net
from .core.gap import even_gap_net
from .core.extend import bezier_orders, extend_net
from .core.fair import add_points
from .core.loft import add_rows, loft_net, order_sections
from .recipe import META_KEY, META_VERSION, NET_OVERRIDE, POINT_STEPS, edge_polyline, world_net

BOUNDARY_TYPES = {'CURVE', 'GREASEPENCIL'}


def _auto_tolerance(polys, rel):
    allpts = np.concatenate(polys)
    diag = np.linalg.norm(allpts.max(axis=0) - allpts.min(axis=0))
    return max(diag * rel, 1e-6)


def compute_coons(sources, depsgraph, settings):
    """Fit boundary curves and build a Coons control net. Returns (net, max_fit_error)."""
    polys = [read_polyline(o, depsgraph, settings.samples) for o in sources]
    loop = close_loop(orient_loop(polys, _auto_tolerance(polys, settings.gap_tolerance)))
    fits = [fit_curve(p, settings.degree) for p in loop]
    sides = snap_corners(*loop_to_sides([f[0] for f in fits]))
    return coons_net(*sides), max(f[1] for f in fits)


def compute_loft(sources, depsgraph, settings, keep_order=False, rows=0):
    """Fit section curves and loft through them.

    Returns (net, max_fit_error, ordered source objects).
    """
    polys = [read_polyline(o, depsgraph, settings.samples) for o in sources]
    order = order_sections(polys, keep_order)
    fits = [fit_curve(polys[i][::-1] if flip else polys[i], settings.degree) for i, flip in order]
    net, _ = loft_net([f[0] for f in fits], settings.degree)
    net = add_rows(net, rows, settings.degree)
    return net, max(f[1] for f in fits), [sources[i] for i, _ in order]


def compute_extend(source, meta, settings):
    net, orders = world_net(source)
    return extend_net(net, meta["edge"], meta["length"], meta["continuity"],
                      settings.degree, orders)


def compute_flange(source, meta):
    # Blender shows the side against du x dv as the front, so folding along it goes to the back
    net, orders = world_net(source)
    return flange_net(net, meta["edge"], meta["length"], meta["angle"], not meta.get("flip", False),
                      orders, meta.get("offset", 0.0))


sweep_note = None     # why the last compute_sweep fell back to Auto length (None: it did not)


def sweep_target(meta):
    """('plane', axis, value) / ('line', points) for the recipe's target, or None."""
    t = meta.get("target")
    if not t or not meta.get("straight"):
        return None
    if t["kind"] == 'plane':
        return 'plane', t["axis"], t["value"]
    ob = bpy.data.objects.get(t["source"])
    if ob is None:
        raise ValueError("the target %s is gone" % t["source"])
    if t["edge"] == 'CURVE':
        return 'line', read_polyline(ob, bpy.context.evaluated_depsgraph_get(), 48)
    net, orders = world_net(ob)
    return 'line', edge_polyline(net, orders, t["edge"], 48)


def compute_sweep(sources, meta):
    global sweep_note
    sweep_note = None
    (Pa, oa), (Pb, ob) = world_net(sources[0]), world_net(sources[1])
    args = (Pa, oa, meta["edges"][0], Pb, ob, meta["edges"][1], meta.get("flip", False),
            meta.get("straight", False), meta.get("length", 0.0))
    if meta.get("rotate"):
        return sweep_net(*args, rotate=True)
    try:
        return sweep_net(*args, target=sweep_target(meta))
    except ValueError as e:
        if not meta.get("target"):
            raise
        sweep_note = "Target not used (%s); the length is automatic" % e
        return sweep_net(*args)


def compute_corner(sources, meta, settings):
    (Pa, oa), (Pb, ob) = world_net(sources[0]), world_net(sources[1])
    size = max(np.ptp(Pa.reshape(-1, 3), axis=0).max(), np.ptp(Pb.reshape(-1, 3), axis=0).max())
    return corner_net(Pa, oa, meta["edges"][0], Pb, ob, meta["edges"][1],
                      meta["continuity"], meta.get("tension", 1.0),
                      tol=settings.gap_tolerance * 0.1 * size + 1e-6)


def compute_fillet(sources, meta, settings):
    (Pa, oa), (Pb, ob) = world_net(sources[0]), world_net(sources[1])
    return fillet_net(Pa, oa, meta["edges"][0], Pb, ob, meta["edges"][1],
                      meta["radius"], tol=_seam_tolerance(Pa, Pb, settings))


_FILLS = {}       # (recipe, the sides' shapes) -> parts, the last few fills computed
_FILLS_KEEP = 16
# what the fill is made from; the rest of a recipe (part, fingerprint, matches...) is per patch
_FILL_KEYS = ("sources", "edges", "continuity", "tension", "layout", "merge", "quad_cap",
              "curve_planes", "fair_inside", "split_concave", "aim_curved", "corner_reach",
              "cusp_smooth", "close_gaps", "fair_spaced", "spoke_curv", "fine", "any_order",
              "rim_bend", "spoke_bend", "tubes", "half", "steep_ends")


def compute_fill(meta, settings):
    """All patches of a hole fill: [(net, orders)] (one, or one per side).

    Every patch of a fill keeps the same recipe and takes its own part, so when
    a side moves Live Update asked for the whole fill once per patch (8 times on
    a pipe cross); the result is kept for the sides' current shapes (v0.95.8)."""
    dg = None       # asked for only when a side is a curve: it costs 2-3 ms each time
    read = []
    for name, edge in zip(meta["sources"], meta["edges"]):
        ob = bpy.data.objects.get(name)
        if ob is None:
            raise ValueError("Source object missing: %s" % name)
        if edge == 'CURVE' and dg is None:
            dg = bpy.context.evaluated_depsgraph_get()
        read.append((edge, read_polyline(ob, dg, 96) if edge == 'CURVE' else world_net(ob)))
    key = (json.dumps([meta.get(k) for k in _FILL_KEYS]), settings.gap_tolerance,
           tuple(np.ascontiguousarray(got if edge == 'CURVE' else got[0]).tobytes() + bytes(
               () if edge == 'CURVE' else got[1]) for edge, got in read))
    parts = _FILLS.get(key)
    if parts is None:
        sides, size = [], 0.0
        for edge, got in read:
            if edge == 'CURVE':
                pts = got
                side, _ = side_from_curve(pts)
            else:
                P, orders = got
                pts = P.reshape(-1, 3)
                side = side_from_patch(P, orders, edge)
            size = max(size, np.ptp(pts, axis=0).max())
            sides.append(side)
        if meta.get("tubes"):     # the ends of branching tubes: front or back (core.tubes)
            sides = tube_halves(sides, settings.gap_tolerance * 0.1 * size + 1e-6)[meta["half"]]
        parts = _fill_parts(meta, settings, sides, size)
        if len(_FILLS) >= _FILLS_KEEP:
            _FILLS.pop(next(iter(_FILLS)))
        _FILLS[key] = parts
    return [(np.array(net), orders) for net, orders in parts]


def tube_ends(meta, settings):
    """How many tube ends (closed rings, three or more) the picked edges make, else 0."""
    if any(e == 'CURVE' for e in meta["edges"]):
        return 0
    sides, size = [], 0.0
    for name, edge in zip(meta["sources"], meta["edges"]):
        ob = bpy.data.objects.get(name)
        if ob is None:
            return 0
        P, orders = world_net(ob)
        size = max(size, np.ptp(P.reshape(-1, 3), axis=0).max())
        sides.append(side_from_patch(P, orders, edge))
    rings = tube_rings(sides, settings.gap_tolerance * 0.1 * size + 1e-6)
    return len(rings) if rings else 0


def compute_fills(meta, settings):
    """[(meta, parts)]: the fill a Fill Hole recipe makes, or, where the picked
    edges are the whole ends of three or more tubes, its front and back."""
    if meta.get("tubes") is None and tube_ends(meta, settings):
        return [(m, compute_fill(m, settings)) for m in (dict(meta, tubes=True, half=h)
                                                         for h in (0, 1))]
    return [(meta, compute_fill(meta, settings))]


def _fill_parts(meta, settings, sides, size):
    return fill_patches(sides, meta["continuity"], meta.get("tension", 1.0),
                        merge=meta.get("merge", False),
                        quad=meta.get("quad_cap", False),
                        curve_planes=meta.get("curve_planes", False),
                        fair_inside=meta.get("fair_inside", False),
                        split_concave=meta.get("split_concave", False),
                        aim_curved=meta.get("aim_curved", False),
                        corner_reach=meta.get("corner_reach", False),
                        cusp_smooth=meta.get("cusp_smooth", False),
                        close_gaps=meta.get("close_gaps", False),
                        fair_spaced=meta.get("fair_spaced", False),
                        spoke_curv=meta.get("spoke_curv", False),
                        fine=meta.get("fine", False),
                        any_order=meta.get("any_order", False),
                        rim_bend=meta.get("rim_bend", False),
                        spoke_bend=meta.get("spoke_bend", False),
                        steep_ends=meta.get("steep_ends", False),
                        tol=settings.gap_tolerance * 0.1 * size + 1e-6,
                        layout=meta.get("layout", 'AUTO'))


def via_points(ob, depsgraph):
    """An inserted via curve for blend_insert_net: its world polyline, plus its
    control points and order while it is a single unweighted NURBS spline with
    Endpoint on (as Insert Via Curve makes it: then its points are read as
    they are, in the bridge's own structure)."""
    via = {"poly": read_polyline(ob, depsgraph, 96)}
    splines = ob.data.splines
    if len(splines) == 1:
        sp = splines[0]
        if sp.type == 'NURBS' and sp.use_endpoint_u and not sp.use_cyclic_u                 and all(abs(p.co[3] - 1.0) < 1e-9 for p in sp.points):
            M = np.array(ob.matrix_world)
            P = np.array([p.co[:3] for p in sp.points])
            via["ctrl"], via["order"] = P @ M[:3, :3].T + M[:3, 3], sp.order_u
    return via


def drop_deleted_vias(meta):
    """Take the via curves that no longer exist out of a bridge recipe (in place):
    deleting a via curve means the bridge goes on without it. Returns the
    [(name, via_at or None)] taken out."""
    names = meta.get("vias") or []
    ats = meta.get("via_at")
    gone = [(n, ats[i] if ats is not None else None)
            for i, n in enumerate(names) if n not in bpy.data.objects]
    if not gone:
        return []
    keep = [i for i, n in enumerate(names) if n in bpy.data.objects]
    if keep:
        meta["vias"] = [names[i] for i in keep]
        if ats is not None:
            meta["via_at"] = [ats[i] for i in keep]
    else:
        meta.pop("vias", None)
        meta.pop("via_at", None)
    return gone


def compute_blend(sources, meta, settings):
    """Returns (net, orders, curve_fit_error). curve_fit_error is None unless
    the second side is a curve (meta["edges"][1] == 'CURVE') or the bridge
    passes through via curves (meta["vias"])."""
    Pa, oa = world_net(sources[0])
    if meta["edges"][1] == 'CURVE':
        pts = read_polyline(sources[1], bpy.context.evaluated_depsgraph_get(), 96)
        net, orders, err = blend_curve_net(
            Pa, oa, meta["edges"][0], pts, meta["continuity"], meta.get("tension", 1.0),
            meta.get("flip", False), meta.get("curve_tangent", 'SMOOTH'))
        return net, orders, err
    Pb, ob = world_net(sources[1])
    drop_deleted_vias(meta)
    if meta.get("vias"):
        # v0.93: through section curves on the way (their fit error is returned)
        dg = bpy.context.evaluated_depsgraph_get()
        if "via_at" in meta:
            # v0.94 Insert Via Curve: each at its own place on the bridge
            vias = [via_points(bpy.data.objects[n], dg) for n in meta["vias"]]
            return blend_insert_net(Pa, oa, meta["edges"][0], Pb, ob, meta["edges"][1], vias,
                                    meta["via_at"], meta["continuity"], meta.get("tension", 1.0),
                                    meta.get("flip", False),
                                    'arc' if meta.get("reach") == 'arc' else 'corners')
        vias = [read_polyline(bpy.data.objects[n], dg, 96) for n in meta["vias"]]
        return blend_via_net(Pa, oa, meta["edges"][0], Pb, ob, meta["edges"][1], vias,
                             meta["continuity"], meta.get("tension", 1.0), meta.get("flip", False))
    net, orders = blend_net(Pa, oa, meta["edges"][0], Pb, ob, meta["edges"][1],
                            meta["continuity"], meta.get("tension", 1.0), meta.get("flip", False),
                            meta.get("reach", 'mean'))
    return net, orders, None


def fillet_base(meta, fillet_id):
    """The recipe a patch had before fillet `fillet_id` trimmed it.

    A patch filleted again keeps its earlier trim as the base of the later
    one, so walk down the chain to the right fillet.
    """
    m = meta
    while m.get("method") == "fillet_trim":
        if m["fillet"]["id"] == fillet_id:
            return m["base"]
        m = m["base"]
    raise ValueError("this patch is no longer part of the fillet")


def compute_fillet_trim(meta, context):
    """A fillet member's trimmed net: rebuild every member's untrimmed shape
    from its base recipe and fillet them all again (each reach depends on
    both sides of its seam). Returns (net, orders)."""
    from . import live
    fs = meta["fillet"]
    bases = {}
    for name in fs["members"]:
        ob = bpy.data.objects.get(name)
        if ob is None or META_KEY not in ob:
            raise ValueError("Fillet patch missing: %s" % name)
        member = meta if name == meta["member"] else json.loads(ob[META_KEY])
        bases[name] = fillet_base(member, fs["id"])
    # A member built from another member (a flange wall off the patch it was filleted with) must
    # read that one untrimmed, as it was when the fillet was made, so build in that order.
    patches, pending = {}, list(bases)
    # A member filleted twice builds the earlier fillet inside this one, which sets
    # and clears overrides of its own on the same names: put back what was there
    # (clearing them dropped this fillet's untrimmed nets, and the blends between
    # its members then read the trimmed patches and no longer met them).
    saved = {name: NET_OVERRIDE[name] for name in bases if name in NET_OVERRIDE}
    try:
        while pending:
            ready = [n for n in pending if not (set(live._inputs(bases[n])) & set(pending) - {n})]
            if not ready:
                raise ValueError("Fillet members depend on each other in a loop")
            for name in ready:
                net, orders, _ = compute_from_meta(bases[name], context)
                patches[name] = (net, orders)
                NET_OVERRIDE[name] = (net, orders)
                pending.remove(name)
    finally:
        for name in bases:
            NET_OVERRIDE.pop(name, None)
        NET_OVERRIDE.update(saved)
    seams = [tuple(s) for s in fs["seams"]]
    tol = max(_seam_tolerance(patches[a][0], patches[b][0], context.scene.spline_surface)
              for a, _, b, _ in seams)
    trimmed, _, _ = multi_fillet(patches, seams, fs["radius"], fs["continuity"], tol)
    return trimmed[meta["member"]]


def network_tolerance(polys, settings):
    """How far apart two curves may pass and still count as crossing."""
    # A typical curve's size, not the whole selection's: one stray curve far
    # away must not widen the tolerance until neighbouring curves "cross".
    size = float(np.median([np.ptp(p, axis=0).max() for p in polys]))
    # Curves are bent through the crossings, so allow generous misses (5% of size).
    return settings.gap_tolerance * 0.5 * size + 1e-6


_NETWORKS = {}    # (continuity, gap tolerance, the curves' shapes) -> (cells, info)


def _curve_shape(ob):
    """Bytes that change when the curve's shape or placement does (its control
    points, handles and matrix), read without sampling it; None if it is not a
    curve object (then the network is built every time)."""
    if ob.type != 'CURVE':
        return None
    parts = [np.array(ob.matrix_world, dtype=float).tobytes()]
    for sp in ob.data.splines:
        parts.append(("%s %d %d %d" % (sp.type, sp.use_cyclic_u, sp.order_u,
                                      sp.resolution_u)).encode())
        for coll, attrs, width in ((sp.bezier_points, ("co", "handle_left", "handle_right"), 3),
                                   (sp.points, ("co",), 4)):
            for attr in attrs:
                a = np.empty(len(coll) * width, dtype=np.float32)
                coll.foreach_get(attr, a)
                parts.append(a.tobytes())
    return b"|".join(parts)


def compute_network(sources, meta, settings, depsgraph):
    """All cells of a curve network: ([(i, j, net, orders)], info).

    Every cell keeps the same recipe and takes its own part, so Live Update
    built the whole network once per cell: moving one curve point of an 8 x 8
    network took 34 seconds (49 cells, each building all 49). The result is
    kept for the curves' current shapes (v0.95.9)."""
    shapes = [_curve_shape(o) for o in sources]
    key = (meta["continuity"], settings.gap_tolerance, tuple(shapes))
    got = _NETWORKS.get(key) if None not in shapes else None
    if got is None:
        polys = [read_polyline(o, depsgraph, 120) for o in sources]
        got = build_network(polys, network_tolerance(polys, settings), meta["continuity"])
        if len(_NETWORKS) >= 8:
            _NETWORKS.pop(next(iter(_NETWORKS)))
        _NETWORKS[key] = got
    cells, info = got
    return [(i, j, np.array(net), orders) for i, j, net, orders in cells], dict(info)


RECIPES = {}


def recipe(method):
    """Register how a recipe `method` is rebuilt.

    The function takes (meta, sources, context, settings) and returns
    (net, orders, message); orders may be None for a plain Bezier net. A new
    kind of patch registers itself here and needs no other change to the
    rebuild (Live Update, Regenerate, gizmos and Mirror all go through
    compute_from_meta)."""
    def register(fn):
        RECIPES[method] = fn
        return fn
    return register


@recipe("coons")
def _rebuild_coons(meta, sources, context, settings):
    net, err = compute_coons(sources, context.evaluated_depsgraph_get(), settings)
    return net, None, "max fit error %.3g" % err


@recipe("loft")
def _rebuild_loft(meta, sources, context, settings):
    net, err, _ = compute_loft(sources, context.evaluated_depsgraph_get(), settings,
                               keep_order=True, rows=meta.get("rows", 0))
    return net, None, "max fit error %.3g" % err


@recipe("extend")
def _rebuild_extend(meta, sources, context, settings):
    net, orders = compute_extend(sources[0], meta, settings)
    return net, orders, meta["continuity"]


@recipe("flange")
def _rebuild_flange(meta, sources, context, settings):
    net, orders = compute_flange(sources[0], meta)
    return net, orders, "flange %.4g at %.4g deg" % (meta["length"], meta["angle"])


@recipe("sweep")
def _rebuild_sweep(meta, sources, context, settings):
    net, orders = compute_sweep(sources, meta)
    return net, orders, "sweep along %s" % sources[1].name


@recipe("corner")
def _rebuild_corner(meta, sources, context, settings):
    net, orders = compute_corner(sources, meta, settings)
    return net, orders, meta["continuity"]


def fill_count(meta):
    """How many patches the fill that `meta` is part of was made with: stored
    since 0.90.2; before, the highest part number among its patches."""
    if "parts" in meta:
        return meta["parts"]
    hole = (meta.get("sources"), meta.get("edges"))   # the same hole: the same edges
    count = meta.get("part", 0) + 1
    for ob in bpy.data.objects:
        if META_KEY not in ob:
            continue
        try:
            other = json.loads(ob[META_KEY])
        except (ValueError, TypeError):
            continue
        if other.get("method") == "fill" and (other.get("sources"), other.get("edges")) == hole:
            count = max(count, other.get("part", 0) + 1)
    return count


@recipe("fill")
def _rebuild_fill(meta, sources, context, settings):
    parts = compute_fill(meta, settings)
    part = meta.get("part", 0)
    # each patch is one part of the fill: if the fill now comes out in another
    # number of patches (another version lays it out differently, or the hole
    # changed), the parts would no longer fit together, so the patches stay as
    # they are
    if len(parts) != fill_count(meta) or part >= len(parts):
        raise ValueError("the hole now fills with %d patches, not %d: run Fill Hole on it again"
                         % (len(parts), fill_count(meta)))
    net, orders = parts[part]
    return net, orders, meta["continuity"]


@recipe("blend")
def _rebuild_blend(meta, sources, context, settings):
    net, orders, _ = compute_blend(sources, meta, settings)
    return net, orders, meta["continuity"]


@recipe("fillet")
def _rebuild_fillet(meta, sources, context, settings):
    net, orders, info = compute_fillet(sources, meta, settings)
    return net, orders, "fillet r=%.4g (reach %.3g-%.3g)" % (
        meta["radius"], info["reach"].min(), info["reach"].max())


@recipe("fillet_trim")
def _rebuild_fillet_trim(meta, sources, context, settings):
    net, orders = compute_fillet_trim(meta, context)
    return net, orders, "trimmed by a r=%.4g fillet" % meta["fillet"]["radius"]


@recipe("network")
def _rebuild_network(meta, sources, context, settings):
    cells, info = compute_network(sources, meta, settings, context.evaluated_depsgraph_get())
    part = meta.get("part", 0)
    if part >= len(cells):
        raise ValueError("the curve network now has a different number of cells")
    _, _, net, orders = cells[part]
    return net, orders, "network cell %d/%d" % (part + 1, len(cells))


@recipe("offset")
def _rebuild_offset(meta, sources, context, settings):
    src_net, src_orders = world_net(sources[0])
    net, orders, err = offset_net(src_net, src_orders, meta["distance"], meta.get("refine", 2))
    return net, orders, "offset %.4g (max deviation %.2g)" % (meta["distance"], err)


@recipe("mirror")
def _rebuild_mirror(meta, sources, context, settings):
    net, orders = world_net(sources[0])
    net = mirror_net(net, meta["axis"], meta.get("offset", 0.0))
    return net, orders, "mirror of %s" % sources[0].name


@recipe("raw")
def _rebuild_raw(meta, sources, context, settings):
    return np.array(meta["net"]), tuple(meta["orders"]), "stored net"


def compute_from_meta(meta, context):
    """Rebuild a patch from its stored recipe. Returns (net, orders, message)."""
    if meta.get("ver", 1) > META_VERSION:
        raise ValueError("this patch was built by a newer version of Spline Surface; "
                         "update the add-on to rebuild it")
    settings = context.scene.spline_surface
    names = meta["sources"]
    missing = [n for n in names if n not in bpy.data.objects]
    if missing:
        raise ValueError("Source objects missing: %s" % ", ".join(missing))
    sources = [bpy.data.objects[n] for n in names]
    build = RECIPES.get(meta["method"])
    if build is None:
        raise ValueError("unknown method %r" % meta["method"])
    net, orders, msg = build(meta, sources, context, settings)
    orders = orders or bezier_orders(net)
    for match in meta.get("matches", []):
        ref = bpy.data.objects.get(match["ref"])
        if ref is None:
            raise ValueError("Matched patch missing: %s" % match["ref"])
        net, orders = apply_match(net, orders, *world_net(ref), match["continuity"], settings,
                                  match)
        msg += ", %s to %s" % (match["continuity"], ref.name)
    gap = meta.get("gap")
    if gap:
        net, orders = apply_gap(net, orders, gap)
        msg += ", %.4g gap to %s" % (gap["target"], gap["ref"])
    sym = meta.get("symmetry")
    if sym:
        net, fixed = symmetrize(net, sym["axis"], sym.get("offset", 0.0), sym["tol"])
        if fixed:
            msg += ", square to the mirror plane"
    if meta.get("normal_flip"):                      # turned over by Align Normals
        net = np.asarray(net)[::-1]
    # Refine / Add Row on a patch that follows something, replayed last: on the
    # shape as it was when they ran, so the rebuilt patch is what they made
    # (Refine exactly), and the patch keeps following its sources and links
    for step in meta.get(POINT_STEPS, []):
        net, orders = add_points(net, orders, step)
    return net, orders, msg


def _seam_tolerance(Pa, Pb, settings):
    pts = np.concatenate([Pa.reshape(-1, 3), Pb.reshape(-1, 3)])
    return max(np.ptp(pts, axis=0).max() * settings.gap_tolerance, 1e-6)


MATCH_PAIR_KEYS = ("edge_t", "edge_r", "reversed")


def match_pair(net, orders, ref_net, ref_orders, settings, match=None):
    """(edge_t, edge_r, reversed) a match works on, or None if it can't tell.

    The edge pair is remembered in the match the first time it is found. A
    remembered pair that still lies close is used as is; otherwise the closest
    pair within Gap Tolerance (after a split, say, the remembered names may be
    stale); otherwise the remembered pair again: the reference has moved
    further away than the tolerance, and the seam must follow it anyway
    (searching alone, the match was lost once a source moved ~10% away)."""
    tol = _seam_tolerance(net, ref_net, settings)
    rec = None
    if match is not None and all(k in match for k in MATCH_PAIR_KEYS):
        rec = (match["edge_t"], match["edge_r"], bool(match["reversed"]))
        if edge_pair_gap(net, ref_net, *rec, orders, ref_orders) <= tol:
            return rec
    shared = find_shared_edge(net, ref_net, tol, orders, ref_orders)
    return tuple(shared[:3]) if shared is not None else rec


def apply_match(net, orders, ref_net, ref_orders, continuity, settings, match=None,
                spread=None):
    """Match `net` to `ref_net`. With a recipe `match` entry, its edge pair is
    used and recorded in it, and its "spread" flag read (old entries: off)."""
    pair = match_pair(net, orders, ref_net, ref_orders, settings, match)
    if pair is None:
        raise ValueError("no edge lies close to the reference patch "
                         "(raise Gap Tolerance or move the patches together)")
    if spread is None:
        spread = bool(match.get("spread", False)) if match is not None else False
    out = match_net(net, ref_net, *pair, continuity, orders, ref_orders, spread=spread)
    if match is not None:
        match.update(zip(MATCH_PAIR_KEYS, pair))
    return out


def apply_gap(net, orders, gap):
    """Even Gap's recipe step: run `gap["edge"]` of the patch `gap["target"]`
    away from edge `gap["edge_ref"]` of patch `gap["ref"]` (flush if asked)."""
    ref = bpy.data.objects.get(gap["ref"])
    if ref is None:
        raise ValueError("Gap partner missing: %s" % gap["ref"])
    rnet, rorders = world_net(ref)
    line = edge_polyline(rnet, rorders, gap["edge_ref"], 64)
    try:
        net, orders, _ = even_gap_net(net, orders, gap["edge"], line, gap["target"],
                                      flush=gap.get("flush", True), reach=gap.get("reach"))
    except ValueError as e:
        if "faces" not in str(e):
            raise
        # moved out of reach (or a split piece beside the joint): nothing to even now
    return net, orders
