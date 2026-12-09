"""Seam colours: every seam between visible patches drawn in its continuity grade.

G2 green, G1 yellow, G0 red, "open" (edges close but apart) magenta. The
seams are recomputed shortly after any patch changes while the display is on.
"""
import time

import bpy
from bpy.app.handlers import persistent
import gpu
import numpy as np

from .core.diagnose import drop_intended
from .drawcache import Batches, strips_to_segments
from .recipe import edge_polyline, world_net

COLORS = {'G2': (0.25, 0.9, 0.35, 1.0), 'G1': (1.0, 0.85, 0.2, 1.0),
          'G0': (1.0, 0.25, 0.2, 1.0), 'open': (0.9, 0.3, 0.9, 1.0)}
GRADES = ('G2', 'G1', 'G0', 'open')

_state = {"handle": None, "seams": [], "dirty": False, "counts": {}}
def _contact(Pa, oa, ea, Pb, ob_, eb, tol, samples=120):
    """The stretch of edge ea of patch a lying on edge eb of patch b (world points)."""
    pa = edge_polyline(Pa, oa, ea, samples)
    pb = edge_polyline(Pb, ob_, eb, 241)
    a0, ab = pb[:-1], pb[1:] - pb[:-1]
    f = np.clip(((pa[:, None] - a0[None]) * ab[None]).sum(2)
                / np.maximum((ab * ab).sum(1), 1e-30)[None], 0.0, 1.0)
    d = np.linalg.norm(pa[:, None] - (a0[None] + f[..., None] * ab[None]), axis=2).min(1)
    on = np.flatnonzero(d <= tol)
    return pa[on.min():on.max() + 1] if len(on) >= 2 else pa


_LINES = {}   # (a, b) -> (a's shape, b's shape, edges, partial, the seam's polyline)


def _line(keys, r, Pa, oa, Pb, ob_):
    """The seam's world polyline, kept until either patch changes (the stretch
    a partial seam touches took 0.23 of 0.3 seconds a refresh on 296 patches)."""
    want = (keys[r["a"]], keys[r["b"]], r["edge_a"], r["edge_b"], bool(r.get("partial")))
    got = _LINES.get((r["a"], r["b"]))
    if got is None or got[:5] != want:
        line = (_contact(Pa, oa, r["edge_a"], Pb, ob_, r["edge_b"], 2e-3 * r["size"])
                if r.get("partial") else edge_polyline(Pa, oa, r["edge_a"], 48))
        got = want + (line,)
        _LINES[(r["a"], r["b"])] = got
    return got[5]


def shared_seams(context, among=None):
    """[dict(a, b, edge_a, edge_b, grade, measure, polyline)] for visible patches.

    Measured as Check Continuity does (seams along part of an edge included),
    without the seams Diagnose knows are apart on purpose (two patches a
    fillet trimmed apart, a split fill's piece against a whole edge). With
    `among` (names), only seams with one of those patches. `polyline` follows
    edge_a in world space (only the touching stretch along part of an edge).
    """
    from .matching import measure_pair, near_pairs, net_key, recipes
    settings = context.scene.spline_surface
    nets = {}
    for ob in context.visible_objects:
        if ob.type == 'SURFACE':
            try:
                nets[ob.name] = world_net(ob)
            except ValueError:
                pass
    keys = {n: net_key(*net) for n, net in nets.items()}
    rows = []
    for a, b in near_pairs(nets, settings):
        if among is not None and a not in among and b not in among:
            continue
        r = measure_pair(a, b, nets, settings, keys)
        if r is not None:
            rows.append(r)
    seams = []
    for r in drop_intended(rows, recipes({r["a"] for r in rows} | {r["b"] for r in rows})):
        (Pa, oa), (Pb, ob_) = nets[r["a"]], nets[r["b"]]
        m = {k: r[k] for k in ("gap", "angle", "curvature", "size")}
        line = _line(keys, r, Pa, oa, Pb, ob_)
        seams.append({"a": r["a"], "b": r["b"], "edge_a": r["edge_a"], "edge_b": r["edge_b"],
                      "grade": r["grade"], "measure": m, "polyline": line,
                      "partial": bool(r.get("partial"))})
    return seams


def compute_seams(context):
    """[(grade, polyline, measure, (name_a, name_b))] for visible patches."""
    return [(s["grade"], s["polyline"], s["measure"], (s["a"], s["b"]))
            for s in shared_seams(context)]


def refresh(context):
    _state["seams"] = compute_seams(context)
    counts = {g: 0 for g in GRADES}
    for g, *_ in _state["seams"]:
        counts[g] += 1
    _state["counts"] = counts
    _state["dirty"] = False
    for win in context.window_manager.windows:
        for area in win.screen.areas:
            if area.type == 'VIEW_3D':
                area.tag_redraw()


_BATCHES = Batches()


def _draw():
    if not _state["seams"]:
        return
    shader = gpu.shader.from_builtin('POLYLINE_UNIFORM_COLOR')
    region = bpy.context.region
    shader.uniform_float("viewportSize", (region.width, region.height))
    shader.uniform_float("lineWidth", 4.0)
    gpu.state.blend_set('ALPHA')
    gpu.state.depth_test_set('LESS_EQUAL')
    seams = _state["seams"]

    def make():
        return {g: ('LINES', {"pos": strips_to_segments([pts for g_, pts, _, _ in seams if g_ == g])})
                for g in {g_ for g_, *_ in seams}}
    for g, batch in _BATCHES.get(shader, seams, make).items():
        shader.uniform_float("color", COLORS[g])
        batch.draw(shader)
    gpu.state.depth_test_set('NONE')
    gpu.state.blend_set('NONE')


QUIET = 0.3     # seconds without a change before the overlay is measured again


def _timer():
    if _state["handle"] is None:
        return None
    # measured once things stop moving (v0.95.8): during G it measured every
    # seam every 0.4 s, half a second each on a pipe cross, so the move stuttered
    if _state["dirty"] and time.monotonic() - _state.get("moved", 0.0) >= QUIET:
        try:
            refresh(bpy.context)
        except Exception:  # never let a timer die on a half-edited scene
            _state["dirty"] = False
    return 0.1


@persistent      # kept when another file is opened
def _on_depsgraph(scene, depsgraph):
    if _state["handle"] is None:
        return
    for u in depsgraph.updates:
        idb = getattr(u.id, "original", u.id)
        if isinstance(idb, (bpy.types.Object, bpy.types.Curve)):
            _state["dirty"] = True
            _state["moved"] = time.monotonic()
            return


def show(context, on):
    if on and _state["handle"] is None:
        _state["handle"] = bpy.types.SpaceView3D.draw_handler_add(
            _draw, (), 'WINDOW', 'POST_VIEW')
        refresh(context)
        bpy.app.timers.register(_timer, first_interval=0.4, persistent=True)
    elif not on and _state["handle"] is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_state["handle"], 'WINDOW')
        _state["handle"] = None
        _state["seams"] = []
        refresh(context)


def counts():
    return _state["counts"] if _state["handle"] is not None else {}


class SS_OT_seam_colors(bpy.types.Operator):
    bl_idname = "spline_surface.seam_colors"
    bl_label = "Seam Colors"
    bl_description = ("Colour every seam between visible patches by continuity: "
                      "G2 green, G1 yellow, G0 red, open magenta. Updates as you edit")
    bl_options = {'REGISTER'}

    def execute(self, context):
        show(context, _state["handle"] is None)
        return {'FINISHED'}


classes = (SS_OT_seam_colors,)


def register():
    if _on_depsgraph not in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.append(_on_depsgraph)


def unregister():
    if _state["handle"] is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_state["handle"], 'WINDOW')
        _state["handle"] = None
    if _on_depsgraph in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.remove(_on_depsgraph)
