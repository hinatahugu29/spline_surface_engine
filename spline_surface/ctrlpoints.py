"""Control-point overlay: which points of a patch are pinned by its seams.

Pinned points (the rows next to a G0/G1/G2 seam, see core.lock) are drawn
orange, free interior points cyan, over a faint control net. Shown for the
selected patches, or every visible patch if none is selected. Display only;
nothing here edits a patch.
"""
import time

import bpy
from bpy.app.handlers import persistent
import gpu
import numpy as np

from .core.lock import lock_mask
from .drawcache import Batches, strips_to_segments
from .recipe import world_net
from .seams import shared_seams

LOCKED = (1.0, 0.55, 0.1, 1.0)
FREE = (0.2, 0.85, 1.0, 1.0)
NET = (0.7, 0.7, 0.7, 0.35)

_state = {"handle": None, "patches": [], "dirty": False, "counts": (0, 0)}


def pin_masks(context, objects):
    """{name: (world net, orders, pinned mask)} for `objects` (SURFACE patches)."""
    pinned = {ob.name: [] for ob in objects}
    for s in shared_seams(context, among=set(pinned)):
        if s["a"] in pinned:
            pinned[s["a"]].append((s["edge_a"], s["grade"]))
        if s["b"] in pinned:
            pinned[s["b"]].append((s["edge_b"], s["grade"]))
    out = {}
    for ob in objects:
        try:
            net, orders = world_net(ob)
        except ValueError:
            continue
        out[ob.name] = (net, orders, lock_mask(net.shape[:2], pinned[ob.name]))
    return out


def compute_patches(context):
    """[(world net, locked mask)] for the selected (else all visible) patches."""
    visible = [ob for ob in context.visible_objects if ob.type == 'SURFACE']
    chosen = [ob for ob in visible if ob.select_get()] or visible
    return [(net, mask) for net, _, mask in pin_masks(context, chosen).values()]


def refresh(context):
    _state["patches"] = compute_patches(context)
    locked = sum(int(m.sum()) for _, m in _state["patches"])
    total = sum(m.size for _, m in _state["patches"])
    _state["counts"] = (total - locked, locked)
    _state["dirty"] = False
    for win in context.window_manager.windows:
        for area in win.screen.areas:
            if area.type == 'VIEW_3D':
                area.tag_redraw()


_LINES, _POINTS = Batches(), Batches()


def _draw():
    if not _state["patches"]:
        return
    lines = gpu.shader.from_builtin('POLYLINE_UNIFORM_COLOR')
    points = gpu.shader.from_builtin('POINT_UNIFORM_COLOR')
    region = bpy.context.region
    lines.uniform_float("viewportSize", (region.width, region.height))
    lines.uniform_float("lineWidth", 1.0)
    gpu.state.blend_set('ALPHA')
    gpu.state.depth_test_set('NONE')
    patches = _state["patches"]

    def make_lines():
        return {"net": ('LINES', {"pos": strips_to_segments(
            [row for net, _ in patches for grid in (net, net.transpose(1, 0, 2)) for row in grid])})}

    def make_points():
        out = {}
        for key, pick in (("locked", lambda m: m), ("free", lambda m: ~m)):
            pts = [net[pick(mask)] for net, mask in patches]
            out[key] = ('POINTS', {"pos": np.concatenate(pts).astype(np.float32)
                                   if pts else np.zeros((0, 3), np.float32)})
        return out
    lines.uniform_float("color", NET)
    for batch in _LINES.get(lines, patches, make_lines).values():
        batch.draw(lines)
    gpu.state.point_size_set(9.0)
    for key, batch in _POINTS.get(points, patches, make_points).items():
        points.uniform_float("color", LOCKED if key == "locked" else FREE)
        batch.draw(points)
    gpu.state.blend_set('NONE')


QUIET = 0.3     # seconds without a change before the overlay is measured again


def _timer():
    if _state["handle"] is None:
        return None
    # once things stop moving (v0.95.10): it measures every seam to find the
    # pinned rows, which stalled a G move for 0.4 s every 0.4 s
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
        _state["patches"] = []
        refresh(context)


def counts():
    """(free, locked) control point counts while the overlay is on, else None."""
    return _state["counts"] if _state["handle"] is not None else None


class SS_OT_control_points(bpy.types.Operator):
    bl_idname = "spline_surface.control_points"
    bl_label = "Control Points"
    bl_description = ("Show a patch's control points: orange are pinned by its seams "
                      "(G0 one row, G1 two, G2 three from the edge), cyan are free to edit")
    bl_options = {'REGISTER'}

    def execute(self, context):
        show(context, _state["handle"] is None)
        return {'FINISHED'}


classes = (SS_OT_control_points,)


def register():
    if _on_depsgraph not in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.append(_on_depsgraph)


def unregister():
    if _state["handle"] is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_state["handle"], 'WINDOW')
        _state["handle"] = None
    if _on_depsgraph in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.remove(_on_depsgraph)
