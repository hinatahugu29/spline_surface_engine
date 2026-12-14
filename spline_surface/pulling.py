"""Soft Pull: click a point on a patch, drag, and the free control points around
it follow. Pinned points (rows next to G0/G1/G2 seams) never move, so every
seam keeps its continuity; the patch ends up like one edited by hand.

Strokes repeat like a sculpt mode until Enter/Space; Ctrl+Z takes back the
last stroke and Esc all of them. The whole session is one undo step.

L switches the origin from a point to an iso-line through it (D: which way,
T: taper the ends), so a whole line - a character line, an open edge - is
pulled with a band around it.
"""
import bpy
import numpy as np
from bpy_extras.view3d_utils import (location_3d_to_region_2d, region_2d_to_origin_3d,
                                     region_2d_to_vector_3d)
from mathutils import Vector
from mathutils.geometry import intersect_line_plane

from . import numinput, pick
from .core.nurbs import eval_points, eval_surface
from .core.softpull import PROFILES, greville, grid_weights, line_pull, point_pull, soft_pull
from .core.split import iso_line
from .ctrlpoints import pin_masks
from .live import _write_in_place
from .recipe import iso_lines, replace_net

GRID = 33          # surface samples per direction used for picking
PICK_PIXELS = 40.0
DEFAULT_RADIUS = 0.25  # of the patch size
EDGE_SNAP = 0.06   # a line this close (in parameter) to the boundary snaps onto it
ORIGINS = ('POINT', 'LINE', 'CTRL')  # surface point, iso-line, control point
AXES = {'X': (1.0, 0.0, 0.0), 'Y': (0.0, 1.0, 0.0), 'Z': (0.0, 0.0, 1.0)}
MODE_NAMES = {'NORMAL': "normal", 'VIEW': "view plane", 'X': "X axis", 'Y': "Y axis", 'Z': "Z axis"}


def _size(net):
    return float(np.ptp(np.asarray(net).reshape(-1, 3), axis=0).max())


def _circle(centre, radius, right, up, count=48):
    a = np.linspace(0.0, 2.0 * np.pi, count + 1)
    return centre + radius * (np.cos(a)[:, None] * right + np.sin(a)[:, None] * up)


class SS_OT_soft_pull(pick.ModalPicker, bpy.types.Operator):
    bl_idname = "spline_surface.soft_pull"
    bl_label = "Soft Pull"
    bl_description = ("Click a point on a patch and drag: the free control points around it "
                      "follow. Rows pinned by seams stay put, so G0/G1/G2 are kept. "
                      "Wheel: radius, N: surface normal, X/Y/Z: that axis, V: view plane, "
                      "L: origin point / line (D: direction, T: taper) / control point "
                      "(Wheel / Shift+Wheel: rows along U / V), F: falloff shape. While dragging, type "
                      "a distance as with G (- flips, Enter or a click keeps it)")
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.mode == 'OBJECT' and any(
            o.type == 'SURFACE' for o in context.visible_objects)

    def invoke(self, context, event):
        if context.area is None or context.area.type != 'VIEW_3D':
            self.report({'ERROR'}, "Run Soft Pull in the 3D viewport")
            return {'CANCELLED'}
        obs = [o for o in context.visible_objects if o.type == 'SURFACE']
        selected = [o for o in obs if o.select_get()]
        self._patches = pin_masks(context, selected or obs)
        if not self._patches:
            self.report({'ERROR'}, "No patches to pull")
            return {'CANCELLED'}
        self._samples = {}
        for name in self._patches:
            self._sample(name)
        self._orig = {name: net for name, (net, _, _) in self._patches.items()}
        self._history = []   # (patch name, net before the stroke)
        self._size = max(_size(n) for n, _, _ in self._patches.values())
        self._radius = DEFAULT_RADIUS * self._size
        self._hover = None   # (name, u, v, point), or (name, i, j, point) for 'CTRL'
        self._drag = None    # dict while the button is held
        self._num = None     # a distance typed during the drag (numinput.NumInput)
        self._mode = 'NORMAL'
        self._origin = 'POINT'
        self._dir = 'U'      # line u = const ('U') or v = const ('V')
        self._rows = [2.0, 2.0]  # control-point origin: reach in rows along u, v
        self._taper = False
        self._profile = 'SMOOTH'
        self._picker = pick.Overlay(context, self._lines)
        context.window_manager.modal_handler_add(self)
        self._header(context)
        return {'RUNNING_MODAL'}

    # ------------------------------------------------------------ helpers

    def _header(self, context, extra=""):
        if self._origin == 'LINE':
            origin = "L line %s=const (D)   T taper: %s   Wheel: width %.3g" % (
                self._dir.lower(), "on" if self._taper else "off", self._radius)
        elif self._origin == 'CTRL':
            origin = "L control point   Wheel: u rows %.1f   Shift+Wheel: v rows %.1f" % (
                self._rows[0], self._rows[1])
        else:
            origin = "L point   Wheel: radius %.3g" % self._radius
        context.area.header_text_set(
            "Soft Pull: drag (%d strokes)   Origin: %s   F falloff: %s   Move: %s   "
            "N / X Y Z / V   Ctrl+Z: undo stroke   Enter/Space: done   Esc: cancel all%s"
            % (len(self._history), origin, self._profile.lower(), MODE_NAMES[self._mode], extra)
            + ("   typed %s (Enter: keep, Backspace, -: flip, N / X Y Z: direction)"
               % self._num.shown() if self._num is not None else ""))

    def _sample(self, name):
        net, orders, _ = self._patches[name]
        g = np.linspace(0.0, 1.0, GRID)
        pts = eval_surface(net, orders, g, g)
        self._samples[name] = (pts.reshape(-1, 3), pts.shape[:2])

    def _set_net(self, context, name, net):
        """Make `net` the patch's current shape, in the object and for picking."""
        _, orders, mask = self._patches[name]
        self._patches[name] = (net, orders, mask)
        self._sample(name)
        ob = bpy.data.objects.get(name)
        if ob is not None:
            self._write(context, ob, net, orders)

    def _view_axes(self, context):
        rot = context.region_data.view_rotation
        return np.array(rot @ Vector((1, 0, 0))), np.array(rot @ Vector((0, 1, 0)))

    def _line_param(self, u, v):
        """(t0, along) of the iso-line through (u, v), snapped onto a boundary."""
        t0, along = (u, v) if self._dir == 'U' else (v, u)
        if t0 < EDGE_SNAP:
            t0 = 0.0
        elif t0 > 1.0 - EDGE_SNAP:
            t0 = 1.0
        return t0, along

    def _ctrl_marks(self, name, net, i, j, right, up):
        """Crosses on the control points a control-point pull would move."""
        _, _, mask = self._patches[name]
        w = grid_weights(net.shape[:2], mask, i, j, *self._rows, self._profile)
        r = 0.012 * self._size
        lines = []
        for (a, b) in np.argwhere(w > 0.0):
            p, big = net[a, b], (a, b) == (i, j)
            s = r * (1.8 if big else 1.0)
            color = pick.COLOR_SELECTED if big else pick.COLOR_HOVER
            lines += [(np.array([p - s * right, p + s * right]), color, 3.0 if big else 2.0),
                      (np.array([p - s * up, p + s * up]), color, 3.0 if big else 2.0)]
        return lines

    def _lines(self):
        ctx = bpy.context
        if self._hover is None and self._drag is None:
            return []
        right, up = self._view_axes(ctx)
        if self._drag is not None:
            d = self._drag
            lines = [(pts, pick.COLOR_PREVIEW, 1.5) for pts in iso_lines(d["net"], d["orders"], 8)]
            if "t0" in d:
                lines.append((iso_line(d["net"], d["orders"], d["dir"], d["t0"]),
                              pick.COLOR_HOVER, 3.0))
            elif "cp" in d:
                lines += self._ctrl_marks(d["name"], d["net"], *d["cp"], right, up)
            else:
                lines.append((_circle(d["anchor"], self._radius, right, up), pick.COLOR_HOVER, 2.0))
            lines.append((np.array([d["anchor"], d["anchor"] + d["delta"]]),
                          pick.COLOR_SELECTED, 3.0))
            return lines
        if self._origin == 'LINE':
            name, u, v, _ = self._hover
            net, orders, _ = self._patches[name]
            t0 = self._line_param(u, v)[0]
            return [(iso_line(net, orders, self._dir, t0), pick.COLOR_HOVER, 3.0)]
        if self._origin == 'CTRL':
            name, i, j, _ = self._hover
            return self._ctrl_marks(name, self._patches[name][0], i, j, right, up)
        return [(_circle(self._hover[3], self._radius, right, up), pick.COLOR_HOVER, 2.0)]

    def _pick(self, context, mouse):
        return (self._nearest_cp if self._origin == 'CTRL' else self._nearest)(context, mouse)

    def _nearest_cp(self, context, mouse):
        """(name, i, j, point) of the control point nearest the mouse on screen."""
        region, rv3d = context.region, context.region_data
        m = np.array(mouse, float)
        best, best_d = None, PICK_PIXELS
        for name, (net, _, _) in self._patches.items():
            pts = net.reshape(-1, 3)
            scr = np.array([(p.x, p.y) if p is not None else (1e9, 1e9)
                            for p in (location_3d_to_region_2d(region, rv3d, Vector(q))
                                      for q in pts)])
            d = np.linalg.norm(scr - m, axis=1)
            k = int(d.argmin())
            if d[k] < best_d:
                i, j = divmod(k, net.shape[1])
                best, best_d = (name, i, j, pts[k]), d[k]
        return best

    def _nearest(self, context, mouse):
        region, rv3d = context.region, context.region_data
        m = np.array(mouse, float)
        best, best_d = None, PICK_PIXELS
        for name, (pts, shape) in self._samples.items():
            scr = np.array([(p.x, p.y) if p is not None else (1e9, 1e9)
                            for p in (location_3d_to_region_2d(region, rv3d, Vector(q))
                                      for q in pts)])
            d = np.linalg.norm(scr - m, axis=1)
            k = int(d.argmin())
            if d[k] < best_d:
                i, j = divmod(k, shape[1])
                best, best_d = (name, i / (shape[0] - 1), j / (shape[1] - 1), pts[k]), d[k]
        return best

    def _delta(self, context, event):
        region, rv3d = context.region, context.region_data
        if self._num is not None:
            v = self._num.value()
            if self._mode == 'NORMAL':
                return np.asarray(self._drag["normal"], float) * v
            if self._mode in AXES:
                return np.array(AXES[self._mode]) * v
            return self._drag["num_dir"] * v
        pos = (event.mouse_region_x, event.mouse_region_y)
        o = region_2d_to_origin_3d(region, rv3d, pos)
        d = region_2d_to_vector_3d(region, rv3d, pos)
        a = Vector(self._drag["anchor"])
        if self._mode != 'VIEW':
            n = Vector(self._drag["normal"] if self._mode == 'NORMAL' else AXES[self._mode])
            w = a - o
            b, dn, e = n.dot(d), n.dot(w), d.dot(w)
            den = 1.0 - b * b
            t = (b * e - dn) / den if abs(den) > 1e-4 else 0.0
            return np.array(n * t)
        view = Vector(rv3d.view_rotation @ Vector((0, 0, -1)))
        hit = intersect_line_plane(o, o + d, a, view)
        return np.array(hit - a) if hit is not None else np.zeros(3)

    def _write(self, context, ob, net, orders):
        if not _write_in_place(ob, net, orders):
            replace_net(ob, net, context.scene.spline_surface, orders)

    def _start_drag(self, context):
        name, u, v, point = self._hover
        net, orders, _ = self._patches[name]
        line = {}
        if self._origin == 'CTRL':
            i, j = u, v
            u = greville(net.shape[0], orders[0])[i]
            v = greville(net.shape[1], orders[1])[j]
            line = {"cp": (i, j)}
        elif self._origin == 'LINE':
            t0, along = self._line_param(u, v)
            u, v = (t0, along) if self._dir == 'U' else (along, t0)
            point = eval_points(net, orders, [u], [v])[0]
            line = {"t0": t0, "along": along, "dir": self._dir}
        # Just inside the boundary, so a snapped edge still has a usable normal.
        cu, cv = np.clip(u, 1e-4, 1 - 1e-4), np.clip(v, 1e-4, 1 - 1e-4)
        du = eval_points(net, orders, [cu], [cv], 1, 0)[0]
        dv = eval_points(net, orders, [cu], [cv], 0, 1)[0]
        normal = np.cross(du, dv)
        length = np.linalg.norm(normal)
        normal = normal / length if length > 1e-12 else np.array([0.0, 0.0, 1.0])
        self._drag = {"name": name, "uv": (u, v), "anchor": np.array(point), "normal": normal,
                      "delta": np.zeros(3), "net": net, "orders": orders, "gain": 1.0, **line}

    def _apply(self, context, event):
        d = self._drag
        net, orders, mask = self._patches[d["name"]]
        d["delta"] = self._delta(context, event)
        if "t0" in d:
            d["net"], d["gain"] = line_pull(net, orders, mask, d["dir"], d["t0"], d["along"],
                                            d["delta"], self._radius, self._taper, self._profile)
        elif "cp" in d:
            d["net"], d["gain"] = point_pull(net, mask, *d["cp"], d["delta"], *self._rows,
                                             self._profile)
        else:
            d["net"], d["gain"] = soft_pull(net, orders, mask, d["uv"], d["delta"],
                                            self._radius, self._profile)
        ob = bpy.data.objects.get(d["name"])
        if ob is not None:
            self._write(context, ob, d["net"], orders)
        self._header(context, "   (anchor is pinned)" if d["gain"] == 0.0 else "")

    def _keep(self, context, mouse):
        """End the stroke in progress and keep it."""
        d, self._drag, self._num = self._drag, None, None
        if d["gain"] > 0.0 and np.any(d["delta"]):
            self._history.append((d["name"], self._patches[d["name"]][0]))
            self._set_net(context, d["name"], d["net"])
        else:
            self._set_net(context, d["name"], self._patches[d["name"]][0])
        self._hover = self._pick(context, mouse)
        self._header(context)
        context.area.tag_redraw()

    def _num_modal(self, context, event):
        """Typing a distance during a drag. True if the event was taken."""
        if not self._drag:
            return False
        if self._num is None:
            if not numinput.starts(event):
                return False
            d = self._delta(context, event)            # where the mouse has it now
            n = float(np.linalg.norm(d))
            if n < 1e-12:
                d = np.array(context.region_data.view_rotation @ Vector((1.0, 0.0, 0.0)))
                n = float(np.linalg.norm(d))
            self._drag["num_dir"] = d / n
            self._num = numinput.NumInput()
        if self._num.key(event):
            self._apply(context, event)
        elif event.value == 'PRESS' and event.type in {'RET', 'NUMPAD_ENTER', 'SPACE', 'LEFTMOUSE'}:
            self._keep(context, (event.mouse_region_x, event.mouse_region_y))
            return True
        elif event.type in {'MOUSEMOVE', 'INBETWEEN_MOUSEMOVE', 'LEFTMOUSE'}:
            return True                                # the typed value holds
        else:
            return False
        context.area.tag_redraw()
        return True

    def _revert(self, context):
        d = self._drag
        net, orders, _ = self._patches[d["name"]]
        ob = bpy.data.objects.get(d["name"])
        if ob is not None:
            self._write(context, ob, net, orders)
        self._drag = None
        self._num = None

    # ------------------------------------------------------------ modal

    def modal(self, context, event):
        if event.type in {'ESC', 'RIGHTMOUSE'} and event.value == 'PRESS':
            if self._drag:  # drop just the stroke in progress
                self._revert(context)
                self._num = None
                self._header(context)
                context.area.tag_redraw()
                return {'RUNNING_MODAL'}
            if event.type == 'RIGHTMOUSE':
                return {'RUNNING_MODAL'}
            for name in {n for n, _ in self._history}:
                self._set_net(context, name, self._orig[name])
            self._finish(context)
            return {'CANCELLED'}
        if event.type in {'RET', 'NUMPAD_ENTER', 'SPACE'} and event.value == 'PRESS' \
                and not self._drag:
            self._finish(context)
            return {'FINISHED'} if self._history else {'CANCELLED'}
        if self._num_modal(context, event):
            return {'RUNNING_MODAL'}
        if event.type == 'Z' and event.ctrl and event.value == 'PRESS':
            if self._history and not self._drag:
                name, net = self._history.pop()
                self._set_net(context, name, net)
                self._header(context)
                context.area.tag_redraw()
            return {'RUNNING_MODAL'}
        if event.type == 'MOUSEMOVE':
            if self._drag:
                self._apply(context, event)
            else:
                self._hover = self._pick(context, (event.mouse_region_x, event.mouse_region_y))
            context.area.tag_redraw()
        elif event.type == 'LEFTMOUSE' and event.value == 'PRESS' and not self._drag:
            if self._hover is not None:
                self._start_drag(context)
        elif event.type == 'LEFTMOUSE' and event.value == 'RELEASE' and self._drag:
            self._keep(context, (event.mouse_region_x, event.mouse_region_y))
        elif event.type in {'WHEELUPMOUSE', 'WHEELDOWNMOUSE'}:
            up = event.type == 'WHEELUPMOUSE'
            if self._origin == 'CTRL':
                k = 1 if event.shift else 0
                self._rows[k] = min(50.0, max(0.5, self._rows[k] + (0.5 if up else -0.5)))
            else:
                self._radius *= 1.1 if up else 1 / 1.1
            if self._drag:
                self._apply(context, event)
            self._header(context)
            context.area.tag_redraw()
        elif event.type in {'L', 'D'} and event.value == 'PRESS' and not self._drag:
            if event.type == 'L':
                self._origin = ORIGINS[(ORIGINS.index(self._origin) + 1) % len(ORIGINS)]
                self._hover = self._pick(context, (event.mouse_region_x, event.mouse_region_y))
            else:
                self._dir = 'V' if self._dir == 'U' else 'U'
            self._header(context)
            context.area.tag_redraw()
        elif event.type in {'T', 'F'} and event.value == 'PRESS':
            if event.type == 'T':
                self._taper = not self._taper
            else:
                self._profile = PROFILES[(PROFILES.index(self._profile) + 1) % len(PROFILES)]
            if self._drag:
                self._apply(context, event)
            self._header(context)
            context.area.tag_redraw()
        elif event.type in {'N', 'V', 'X', 'Y', 'Z'} and event.value == 'PRESS':
            key = {'N': 'NORMAL', 'V': 'VIEW'}.get(event.type, event.type)
            # pressing the active axis again goes back to the surface normal
            self._mode = 'NORMAL' if key == self._mode and key in AXES else key
            if self._drag:
                self._apply(context, event)
            self._header(context)
        elif self._common_modal(context, event):
            return self._common_result
        return {'RUNNING_MODAL'}


classes = (SS_OT_soft_pull,)
