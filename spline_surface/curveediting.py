"""Curve editing beyond moving points and handles one by one.

  Curve Points (object or edit mode, modal): click on a curve to add a point
      (exact, core.curvepoint), drag on a curve to pull it with a soft falloff
      along the curve (core.curvepull; crossing curves of a network follow),
      drag a point to slide it along the curve, Ctrl+click a point to remove it
      (its neighbours keep their tangents). Strokes stack; Ctrl+Z takes one
      back, Enter keeps them, Esc drops them all.
  Slide Points (edit mode, modal): the selected points slide along the curve
      as the mouse moves, like Vertex Slide on a mesh.
  Dissolve Points (edit mode): remove the selected points, refitting the
      curve so it keeps its shape and its neighbours' tangents.
  Split Points (edit mode; K in Curve Points): cut the curve at points into
      separate curve objects, its shape untouched (split_curves).

Edited splines get ALIGNED / FREE handles: Blender recomputes AUTO and VECTOR
handles from the neighbours, which would undo the edit.
"""
import bpy
import numpy as np
from bpy_extras.view3d_utils import (location_3d_to_region_2d, region_2d_to_location_3d,
                                     region_2d_to_origin_3d, region_2d_to_vector_3d)
from mathutils import Vector
from mathutils.geometry import intersect_line_plane

from . import numinput, pick
from .core.curvepoint import (arc_param, arc_table, dissolve_point, insert_point, nearest,
                              point_at, segments, slide_point, split_runs)
from .core.curvepoint import is_smooth, move_handle, move_point
from .core.curvepull import chain_plane, pull_curve, pull_gain, smooth_points
from .core.softpull import PROFILES

AXES = {'X': (1.0, 0.0, 0.0), 'Y': (0.0, 1.0, 0.0), 'Z': (0.0, 0.0, 1.0)}

POINT_PIXELS = 12.0        # how near an anchor counts as "on the point"
DRAG_PIXELS = 4.0          # movement that turns a click into a drag
PER_SEGMENT = 24           # screen samples per segment for picking and drawing


# ---------------------------------------------------------------- curve data
_SPLINE_PROPS = ("type", "use_cyclic_u", "use_smooth", "resolution_u", "material_index",
                 "tilt_interpolation", "radius_interpolation", "order_u", "use_endpoint_u",
                 "use_bezier_u", "hide")
_BEZ_PROPS = ("handle_left_type", "handle_right_type", "tilt", "radius", "weight_softbody",
              "select_control_point", "select_left_handle", "select_right_handle", "hide")
_PT_PROPS = ("tilt", "radius", "weight_softbody", "weight", "select", "hide")


def snapshot(ob):
    """Everything about the object's splines needed to rebuild them."""
    out = []
    for sp in ob.data.splines:
        d = {p: getattr(sp, p) for p in _SPLINE_PROPS if hasattr(sp, p)}
        if sp.type == 'BEZIER':
            d["points"] = [dict({p: getattr(b, p) for p in _BEZ_PROPS},
                                co=tuple(b.co), handle_left=tuple(b.handle_left),
                                handle_right=tuple(b.handle_right))
                           for b in sp.bezier_points]
        else:
            d["points"] = [dict({p: getattr(b, p) for p in _PT_PROPS if hasattr(b, p)},
                                co=tuple(b.co)) for b in sp.points]
        out.append(d)
    return out


def restore(ob, snap):
    """Rebuild the object's splines from a snapshot (same order as before)."""
    cu = ob.data
    cu.splines.clear()
    for d in snap:
        sp = cu.splines.new(d["type"])
        pts = d["points"]
        if d["type"] == 'BEZIER':
            sp.bezier_points.add(len(pts) - 1)
            for b, p in zip(sp.bezier_points, pts):
                b.handle_left_type = b.handle_right_type = 'FREE'
                b.co, b.handle_left, b.handle_right = p["co"], p["handle_left"], p["handle_right"]
                for k in _BEZ_PROPS:
                    setattr(b, k, p[k])
        else:
            sp.points.add(len(pts) - 1)
            for b, p in zip(sp.points, pts):
                b.co = p["co"]
                for k in _PT_PROPS:
                    if k in p:
                        setattr(b, k, p[k])
        for k, v in d.items():
            if k not in ("type", "points"):
                try:
                    setattr(sp, k, v)
                except (AttributeError, TypeError):
                    pass
    cu.update_tag()


def _world(ob):
    M = np.array(ob.matrix_world)
    return M[:3, :3], M[:3, 3]


def read_spline(ob, idx):
    """World (A, L, R, cyclic) of Bezier spline idx."""
    sp = ob.data.splines[idx]
    R3, t = _world(ob)
    get = lambda attr: np.array([tuple(getattr(b, attr)) for b in sp.bezier_points]) @ R3.T + t
    return get("co"), get("handle_left"), get("handle_right"), sp.use_cyclic_u


def bezier_splines(ob):
    return [i for i, sp in enumerate(ob.data.splines)
            if sp.type == 'BEZIER' and len(sp.bezier_points) >= 2]


def _collinear(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return na > 1e-9 and nb > 1e-9 and np.dot(a, b) > (1 - 1e-7) * na * nb


def write_spline(ob, idx, A, L, R, inserted=None, removed=None):
    """Write world (A, L, R) to Bezier spline idx. When the count changes,
    `inserted` / `removed` names the anchor added / taken away (its neighbours'
    attributes carry over exactly); with neither, the attributes are spread
    over the new points."""
    Minv = np.linalg.inv(np.array(ob.matrix_world))
    loc = lambda X: np.asarray(X, float) @ Minv[:3, :3].T + Minv[:3, 3]
    A, L, R = loc(A), loc(L), loc(R)
    sp = ob.data.splines[idx]
    if len(A) != len(sp.bezier_points):
        snap = snapshot(ob)
        pts = snap[idx]["points"]
        if inserted is not None:
            cyclic = snap[idx].get("use_cyclic_u", False)
            if not cyclic and inserted == 0:              # a new first point: like the old one
                a = b = pts[0]
            elif not cyclic and inserted >= len(pts):     # a new last point
                a = b = pts[-1]
            else:
                a, b = pts[inserted - 1], pts[inserted % len(pts)]
            new = dict(a)
            for k in ("tilt", "radius", "weight_softbody"):
                new[k] = 0.5 * (a[k] + b[k])
            for k in ("select_control_point", "select_left_handle", "select_right_handle"):
                new[k] = False
            pts.insert(inserted, new)
        elif removed is not None:
            pts.pop(removed)
        else:                       # any new count (Refit): attributes spread over the new points
            old = pts
            k = len(A)
            pts = []
            for j in range(k):
                f = j * (len(old) - 1) / max(k - 1, 1)
                lo = int(np.floor(f))
                hi = min(lo + 1, len(old) - 1)
                w = f - lo
                new = dict(old[lo])
                for key in ("tilt", "radius", "weight_softbody"):
                    new[key] = (1 - w) * old[lo][key] + w * old[hi][key]
                sel = old[lo]["select_control_point"] or old[hi]["select_control_point"]
                new["select_control_point"] = new["select_left_handle"] = new["select_right_handle"] = sel
                pts.append(new)
            snap[idx]["points"] = pts
        for p, a, l, r in zip(pts, A, L, R):
            p["co"], p["handle_left"], p["handle_right"] = tuple(a), tuple(l), tuple(r)
        restore(ob, snap)
        sp = ob.data.splines[idx]
    for b, a, l, r in zip(sp.bezier_points, A, L, R):
        b.handle_left_type = b.handle_right_type = 'FREE'
        b.co, b.handle_left, b.handle_right = a, l, r
    for b, a, l, r in zip(sp.bezier_points, A, L, R):
        if _collinear(a - l, r - a):
            b.handle_left_type = b.handle_right_type = 'ALIGNED'
    ob.data.update_tag()


def target_objects(context):
    """Curve objects to work on: the ones in edit mode, else the selected
    visible curves, else every visible curve."""
    if context.mode == 'EDIT_CURVE':
        return [o for o in context.objects_in_mode if o.type == 'CURVE']
    vis = [o for o in context.visible_objects if o.type == 'CURVE' and bezier_splines(o)]
    return [o for o in vis if o.select_get()] or vis


def no_bezier_message(tool, picked):
    """Why there is nothing for a Bezier-only tool to edit."""
    kinds = sorted({sp.type.title() for o in picked if o.type == 'CURVE'
                    for sp in o.data.splines if sp.type != 'BEZIER'})
    if kinds:
        return ("%s works on Bezier curves only; this curve is %s"
                % (tool, " / ".join(kinds)))
    return "No Bezier curve to edit"


# ---------------------------------------------------------------- Curve Points
class _CurveTool(pick.ModalPicker):
    """Curve Points and Curve Pull: one tool, two buttons (see the classes below)."""
    _for_pull = False           # Curve Pull: dragging a middle point pulls it (not bl_idname:
                                # on a running operator that reads SPLINE_SURFACE_OT_...)
    bl_idname = "spline_surface.curve_points"
    bl_label = "Curve Points"
    bl_description = ("Edit Bezier curves in the viewport. Click on a curve: add a point (the "
                      "shape does not change). Drag on a curve: pull it, the rest follows softly "
                      "(Wheel: range, F: falloff, E: pin the ends, N: crossing curves follow, "
                      "V / P / X / Y / Z: view plane / the curve's own plane / an axis). Drag a "
                      "point: slide it along the curve (Shift+drag: pull it; Ctrl+drag: move just that "
                      "point with its handles). The point under or last near the mouse shows its "
                      "handles: drag a handle's tip to turn and stretch it (a smooth point keeps both "
                      "in line, a corner moves one; Shift+drag the other way round). Ctrl+click a "
                      "point: remove it, keeping the shape. K over a curve or a point: cut the curve there (into separate "
                      "curves on Enter). While dragging (not sliding), type a distance as with G: it moves "
                      "exactly that far (- flips, Enter or a click keeps it). Ctrl+Z takes back one "
                      "edit, Enter keeps them, Esc drops all")
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.mode in {'OBJECT', 'EDIT_CURVE'}

    def invoke(self, context, event):
        if context.area is None or context.area.type != 'VIEW_3D':
            self.report({'ERROR'}, "Run Curve Points in the 3D viewport")
            return {'CANCELLED'}
        obs = target_objects(context)
        picked = (list(context.objects_in_mode) if context.mode == 'EDIT_CURVE'
                  else [o for o in context.selected_objects if o.type == 'CURVE'])
        if picked and not any(bezier_splines(o) for o in picked):
            obs = []        # a NURBS or Poly curve picked: say so, do not edit other curves
        self._obs = [o.name for o in obs if bezier_splines(o)]
        if not self._obs:
            self.report({'ERROR'}, no_bezier_message(self.bl_label, picked))
            return {'CANCELLED'}
        self._orig = {n: snapshot(bpy.data.objects[n]) for n in self._obs}
        self._history = []          # strokes: [[(object name, snapshot before)], ...]
        self._marks = set()         # cuts to make on Enter: {((object name, spline), anchor)}
        self._mark_history = []     # the marks before each stroke (Ctrl+Z)
        self._chains = {}
        self._read_all()
        size = max((float(np.ptp(c[0], axis=0).max()) for c in self._chains.values()), default=1.0)
        self._radius = 0.3 * (size or 1.0)
        self._profile = 'SMOOTH'
        self._pin = True
        self._net = True
        self._move = 'VIEW'         # VIEW, PLANE (the curve's own, when flat), X, Y, Z
        self._snap = True           # a dragged end lands on patch edges and curves
        self._endmove = None
        self._hover = None          # ('POINT', key, i, world) or ('CURVE', key, t, world)
        self._press = None
        self._slide = None
        self._pull = None
        self._ptmove = None         # Ctrl+drag a point: it alone moves
        self._hdrag = None          # dragging a handle's tip
        self._num = None            # a distance typed during a drag (numinput.NumInput)
        self._num_dir = None        # ... and the direction it goes, fixed when typing starts
        self._shown = None          # (key, anchor) whose handles are drawn and can be grabbed
        self._note = ""
        self._picker = pick.Overlay(context, self._lines, self._label)
        context.window_manager.modal_handler_add(self)
        self._header(context)
        return {'RUNNING_MODAL'}

    # ------------------------------------------------------------ data
    def _read_all(self):
        self._chains = {}
        for n in self._obs:
            ob = bpy.data.objects.get(n)
            if ob is None:
                continue
            for i in bezier_splines(ob):
                self._chains[(n, i)] = read_spline(ob, i)

    def _samples(self, key):
        A, L, R, cyc = self._chains[key]
        m = segments(len(A), cyc)
        t = np.linspace(0.0, m, m * PER_SEGMENT + 1)
        return t, point_at(A, L, R, t, cyc)

    def _header(self, context):
        move = {'VIEW': "view plane", 'PLANE': "curve's plane"}.get(self._move, self._move)
        title = ("Curve Pull (%d edits): drag on a curve or a point: pull   click curve: add point   "
                 "Ctrl+drag point: move it   drag handle tip: turn it   Shift+drag point: "
                 if self._for_pull else
                 "Curve Points (%d edits): click curve: add point   drag curve: pull   "
                 "Ctrl+drag point: move it   drag handle tip: turn it   drag point: ")
        context.area.header_text_set(
            (title + "slide (an end: move, S snap %s)   Ctrl+click point: remove   K: cut here%s   "
             "Wheel: range %.3g   F: %s   E: ends %s   N: crossings %s   V/P/X/Y/Z: %s   "
             "Ctrl+Z / Enter / Esc%s")
            % (len(self._history), "on" if self._snap else "off",
               " (%d)" % len(self._marks) if self._marks else "", self._radius,
               self._profile.lower(), "pinned" if self._pin else "free",
               "follow" if self._net else "stay", move, self._note)
            + ("   typed %s (Enter: keep, Backspace, -: flip, X/Y/Z: axis)" % self._num.shown()
               if self._num is not None else ""))

    # ------------------------------------------------------------ drawing
    def _reach(self, key, t):
        """Curve points within the pull range of parameter t (for the preview)."""
        A, L, R, cyc = self._chains[key]
        tt, ss = arc_table(A, L, R, cyc, 16)
        d = np.abs(ss - np.interp(t, tt, ss))
        if cyc:
            d = np.minimum(d, ss[-1] - d)
        pts = point_at(A, L, R, tt, cyc)
        inside = d < self._radius
        runs, cur = [], []
        for p, ok in zip(pts, inside):
            if ok:
                cur.append(p)
            elif cur:
                runs.append(np.array(cur))
                cur = []
        if cur:
            runs.append(np.array(cur))
        return [r for r in runs if len(r) > 1]

    def _lines(self):
        out = []
        for key in self._chains:
            out.append((self._samples(key)[1], pick.COLOR_EDGE, 1.5))
        for key, (A, L, R, cyc) in self._chains.items():
            for a in A:
                out.append((_cross(a, self._mark_size), pick.COLOR_EDGE, 2.0))
        for key, i in self._marks:          # cuts to make on Enter
            if key in self._chains and i < len(self._chains[key][0]):
                out.append((_cut_mark(self._chains[key][0][i], self._mark_size * 1.8),
                            pick.COLOR_SELECTED, 3.0))
        shown = self._shown_handles()
        if shown is not None:
            key, i = shown
            A, L, R, cyc = self._chains[key]
            out.append((np.array([L[i], A[i], R[i]]), pick.COLOR_PREVIEW, 1.5))
            for tip in (L[i], R[i]):
                out.append((_dot(tip, self._mark_size * 0.7), pick.COLOR_PREVIEW, 2.0))
        hover = self._hover
        if self._pull:
            for run in self._reach(self._pull["key"], self._pull["t"]):
                out.append((run, pick.COLOR_SELECTED, 3.0))
        elif hover is not None and (hover[0] == 'CURVE' or (
                hover[0] == 'POINT' and self._point_pulls() and not self._is_end(hover))):
            for run in self._reach(hover[1], float(hover[2])):
                out.append((run, pick.COLOR_PREVIEW, 2.5))
        if hover is not None:
            kind, key, _, p = hover
            col = (pick.COLOR_SELECTED if (self._slide or self._pull or self._ptmove or self._hdrag)
                   else pick.COLOR_HOVER)
            if kind == 'HANDLE':
                out.append((_dot(p, self._mark_size * 1.2), col, 3.0))
            else:
                out.append((_cross(p, self._mark_size * (1.6 if kind == 'POINT' else 1.2)), col, 3.0))
        return out

    def _label(self):
        if self._hover is None or self._slide or self._pull or self._endmove or self._ptmove \
                or self._hdrag:
            return None
        kind, key, i, p = self._hover
        if kind == 'HANDLE':
            A, L, R, cyc = self._chains[key]
            smooth = is_smooth(A, L, R, i[0])
            text = ("drag: turn the handle, the other stays in line   Shift+drag: this one only"
                    if smooth else
                    "drag: turn this handle only   Shift+drag: the other one lines up")
        elif kind == 'POINT' and self._is_end(self._hover):
            text = ("drag: move the end (S: snap %s)   Ctrl+drag: move it freely   Ctrl+click: remove"
                    % ("on" if self._snap else "off"))
        elif kind == 'POINT':
            text = ("drag: pull   Shift+drag: slide   Ctrl+drag: move   Ctrl+click: remove"
                    if self._point_pulls() else
                    "drag: slide   Shift+drag: pull   Ctrl+drag: move   Ctrl+click: remove")
            text += "   K: %s" % ("no cut here" if (key, i) in self._marks else "cut here")
        else:
            text = "click: add a point   drag: pull   K: cut here"
        return text, p

    # ------------------------------------------------------------ picking
    def _screen(self, context, pts):
        region, rv3d = context.region, context.region_data
        out = np.full((len(pts), 2), 1e9)
        for i, q in enumerate(pts):
            s = location_3d_to_region_2d(region, rv3d, Vector(q))
            if s is not None:
                out[i] = (s.x, s.y)
        return out

    def _shown_handles(self):
        """(key, anchor) whose handles are drawn, or None."""
        sh = self._shown
        if sh is None or sh[0] not in self._chains or sh[1] >= len(self._chains[sh[0]][0]):
            return None
        return sh

    def _pick(self, context, mouse, handles=True):
        m = np.array(mouse, float)
        best, best_d = None, POINT_PIXELS
        for key, (A, L, R, cyc) in self._chains.items():
            d = np.linalg.norm(self._screen(context, A) - m, axis=1)
            i = int(d.argmin())
            if d[i] < best_d:
                best, best_d = ('POINT', key, i, A[i]), d[i]
        shown = self._shown_handles() if handles else None
        if shown is not None:
            key, i = shown
            A, L, R, cyc = self._chains[key]
            anchor = self._screen(context, [A[i]])[0]
            for side, tip in (('L', L[i]), ('R', R[i])):
                s = self._screen(context, [tip])[0]
                # a tip on top of its point: the point wins (else a short handle's
                # point could not be grabbed)
                if np.linalg.norm(s - anchor) < POINT_PIXELS:
                    continue
                d = float(np.linalg.norm(s - m))
                if d < POINT_PIXELS and (best is None or d < best_d):
                    best, best_d = ('HANDLE', key, (i, side), tip), d
        if best is not None:
            if best[0] == 'POINT':
                self._shown = (best[1], best[2])
            return best
        best_d = pick.PICK_RADIUS
        for key in self._chains:
            t, pts = self._samples(key)
            scr = self._screen(context, pts)
            d = _seg_dist(scr, m)
            j = int(d.argmin())
            if d[j] < best_d:
                f = _seg_frac(scr[j], scr[j + 1], m)
                tt = t[j] + f * (t[j + 1] - t[j])
                A, L, R, cyc = self._chains[key]
                best, best_d = ('CURVE', key, tt, point_at(A, L, R, [tt], cyc)[0]), d[j]
        return best

    def _set_mark_size(self, context):
        region, rv3d = context.region, context.region_data
        if self._hover is None:
            return
        p = Vector(self._hover[3])
        s = location_3d_to_region_2d(region, rv3d, p)
        if s is None:
            return
        q = region_2d_to_location_3d(region, rv3d, (s.x + 6, s.y), p)
        self._mark_size = (q - p).length

    _mark_size = 0.02

    # ------------------------------------------------------------ history
    def _begin(self):
        self._history.append([])
        self._mark_history.append(set(self._marks))

    def _touch(self, name):
        """Remember the object's state before the current stroke first changes it."""
        stroke = self._history[-1]
        if all(n != name for n, _ in stroke):
            stroke.append((name, snapshot(bpy.data.objects[name])))

    def _undo(self, context):
        if not self._history:
            return
        for name, snap in reversed(self._history.pop()):
            ob = bpy.data.objects.get(name)
            if ob is not None:
                restore(ob, snap)
        self._marks = self._mark_history.pop()
        self._read_all()
        self._hover = None
        self._note = "   (undone)"

    def _cancel_all(self, context):
        touched = {n for stroke in self._history for n, _ in stroke}
        for name in touched:
            ob = bpy.data.objects.get(name)
            if ob is not None:
                restore(ob, self._orig[name])

    # ------------------------------------------------------------ insert / dissolve
    def _insert(self, context, key, t):
        name, idx = key
        A, L, R, cyc = self._chains[key]
        A2, L2, R2, i = insert_point(A, L, R, t, cyc)
        if len(A2) == len(A):
            return None                 # on an anchor already
        self._begin()
        self._touch(name)
        write_spline(bpy.data.objects[name], idx, A2, L2, R2, inserted=i)
        self._shift_marks(key, i, +1)
        self._note = "   (point added, shape unchanged)"
        self._read_all()
        return i

    def _dissolve(self, context, key, i):
        name, idx = key
        A, L, R, cyc = self._chains[key]
        if len(A) <= (3 if cyc else 2):
            self._note = "   (too few points to remove one)"
            return
        A2, L2, R2, err = dissolve_point(A, L, R, i, cyc)
        self._begin()
        self._touch(name)
        write_spline(bpy.data.objects[name], idx, A2, L2, R2, removed=i)
        self._shift_marks(key, i, -1)
        self._note = "   (point removed, shape off by %.3g)" % err
        self._read_all()

    # ------------------------------------------------------------ cut (K)
    def _shift_marks(self, key, i, step):
        """Keep the cut marks on their points when anchor i of `key` is added
        (step +1) or removed (-1: a mark on that point goes with it)."""
        out = set()
        for k, j in self._marks:
            if k != key or j < i:
                out.add((k, j))
            elif step > 0:
                out.add((k, j + 1))
            elif j > i:
                out.add((k, j - 1))
        self._marks = out

    def _toggle_cut(self, context, mouse):
        """K: mark (or unmark) a cut at the point under the mouse; on a curve, add
        a point there first (exact, the shape does not change)."""
        hover = self._pick(context, mouse, handles=False)
        if hover is None:
            return
        kind, key, where, _ = hover
        if kind == 'CURVE':
            i = self._insert(context, key, where)    # a stroke of its own
            if i is None:                            # right on an anchor
                A, L, R, cyc = self._chains[key]
                i = int(round(where)) % len(A)
                if not cyc and i in (0, len(A) - 1):
                    self._note = "   (an end: nothing to cut there)"
                    return
                self._begin()
            self._marks.add((key, i))
        elif self._is_end(hover):
            self._note = "   (an end: nothing to cut there)"
            return
        else:
            self._begin()
            self._marks ^= {(key, where)}
        self._note = "   (%d cut(s) on Enter)" % len(self._marks)
        self._hover = self._pick(context, mouse, handles=False)

    def _cuts(self):
        """The marked cuts as {key: [anchors]} for split_curves (made on Enter)."""
        cuts = {}
        for key, i in self._marks:
            if key in self._chains:
                cuts.setdefault(key, []).append(i)
        return cuts

    # ------------------------------------------------------------ slide
    def _start_slide(self, context):
        kind, key, i, p = self._press["hover"]
        self._begin()
        self._touch(key[0])
        A, L, R, cyc = self._chains[key]
        t, pts = self._samples(key)
        self._slide = {"key": key, "i": i, "chain": (A, L, R, cyc), "t": t, "pts": pts}

    def _drag_slide(self, context, mouse):
        s = self._slide
        A, L, R, cyc = s["chain"]
        i, n = s["i"], len(A)
        m = segments(n, cyc)
        t, pts = s["t"], s["pts"]
        # only the stretch between the neighbours: the point cannot pass them
        if cyc:
            tt = np.where(t > m - 1.0, t - m, t) if i == 0 else t
            sel = (tt > i - 1.0) & (tt < i + 1.0)
            tsel, psel = tt[sel], pts[sel]
            order = np.argsort(tsel)
            tsel, psel = tsel[order], psel[order]
        else:
            sel = (t > i - 1.0) & (t < i + 1.0)
            tsel, psel = t[sel], pts[sel]
        if len(tsel) < 2:
            return
        scr = self._screen(context, psel)
        mm = np.array(mouse, float)
        d = _seg_dist(scr, mm)
        j = int(d.argmin())
        f = _seg_frac(scr[j], scr[j + 1], mm)
        target = tsel[j] + f * (tsel[j + 1] - tsel[j])
        A2, L2, R2, err = slide_point(A, L, R, i, target, cyc, samples=24)
        name, idx = s["key"]
        write_spline(bpy.data.objects[name], idx, A2, L2, R2)
        self._chains[s["key"]] = (A2, L2, R2, cyc)
        self._hover = ('POINT', s["key"], i, A2[i])
        self._note = "   (sliding: shape off by %.3g)" % err

    # ------------------------------------------------------------ move a point / a handle
    def _start_ptmove(self, context):
        _, key, i, p = self._press["hover"]
        self._begin()
        self._touch(key[0])
        A, L, R, cyc = self._chains[key]
        self._ptmove = {"key": key, "i": i, "chain": (A, L, R, cyc), "anchor": np.array(p),
                        "plane": chain_plane(A, L, R)}
        self._shown = (key, i)

    def _drag_ptmove(self, context, mouse):
        M = self._ptmove
        A, L, R, cyc = M["chain"]
        delta = self._delta(context, mouse, M["anchor"], M["plane"])
        A2, L2, R2 = move_point(A, L, R, M["i"], delta)
        name, idx = M["key"]
        write_spline(bpy.data.objects[name], idx, A2, L2, R2)
        self._chains[M["key"]] = (A2, L2, R2, cyc)
        self._hover = ('POINT', M["key"], M["i"], A2[M["i"]])
        self._note = "   (moving the point %.3g%s)" % (
            float(np.linalg.norm(delta)), "" if self._move == 'VIEW' else
            " along " + ("the curve's plane" if self._move == 'PLANE' else self._move))

    def _start_hdrag(self, context):
        _, key, (i, side), p = self._press["hover"]
        self._begin()
        self._touch(key[0])
        A, L, R, cyc = self._chains[key]
        # a smooth point keeps its handles in line, a corner moves one; Shift the other way
        aligned = is_smooth(A, L, R, i) != bool(self._press["shift"])
        self._hdrag = {"key": key, "i": i, "side": side, "chain": (A, L, R, cyc),
                       "anchor": np.array(p), "plane": chain_plane(A, L, R), "aligned": aligned}

    def _drag_hdrag(self, context, mouse):
        H = self._hdrag
        A, L, R, cyc = H["chain"]
        tip = H["anchor"] + self._delta(context, mouse, H["anchor"], H["plane"])
        A2, L2, R2 = move_handle(A, L, R, H["i"], H["side"], tip, H["aligned"])
        name, idx = H["key"]
        write_spline(bpy.data.objects[name], idx, A2, L2, R2)
        self._chains[H["key"]] = (A2, L2, R2, cyc)
        self._hover = ('HANDLE', H["key"], (H["i"], H["side"]), tip)
        self._note = "   (handle: %s)" % ("both in line" if H["aligned"] else "this one only")

    # ------------------------------------------------------------ move an end
    def _is_end(self, hover):
        _, key, i, _ = hover
        A, L, R, cyc = self._chains[key]
        return not cyc and i in (0, len(A) - 1)

    def _start_end(self, context):
        from .recipe import surface_edges
        _, key, i, p = self._press["hover"]
        self._begin()
        self._touch(key[0])
        lines = surface_edges(context) if self._snap else {}
        if self._snap:
            lines.update({k: v for k, v in pick.curve_lines(context).items() if k[0] != key[0]})
        A, L, R, cyc = self._chains[key]
        self._endmove = {"key": key, "end": 'START' if i == 0 else 'END', "i": i,
                         "chain": (A, L, R, cyc), "anchor": np.array(p), "lines": lines,
                         "on": None, "plane": chain_plane(A, L, R)}

    def _drag_end(self, context, mouse):
        from .core.curveends import attach_end
        E = self._endmove
        A, L, R, cyc = E["chain"]
        q, on = None, None
        if self._move != 'VIEW' or self._num is not None:
            # an axis or the curve's plane: the end keeps to it (snapping waits for V)
            q = E["anchor"] + self._delta(context, mouse, E["anchor"], E["plane"])
        elif E["lines"]:
            on = pick.nearest_polyline(context, E["lines"], mouse)
        if q is not None:
            pass
        elif on is not None:
            pts = np.asarray(E["lines"][on], float)
            scr = self._screen(context, pts)
            mm = np.array(mouse, float)
            j = int(_seg_dist(scr, mm).argmin())
            f = _seg_frac(scr[j], scr[j + 1], mm)
            q = pts[j] + f * (pts[j + 1] - pts[j])
        else:
            region, rv3d = context.region, context.region_data
            o = region_2d_to_origin_3d(region, rv3d, mouse)
            d = region_2d_to_vector_3d(region, rv3d, mouse)
            normal = Vector(rv3d.view_rotation @ Vector((0, 0, -1)))
            hit = intersect_line_plane(o, o + d, Vector(E["anchor"]), normal)
            q = np.array(hit) if hit is not None else E["anchor"]
        A2, L2, R2 = attach_end(A, L, R, E["end"], q)
        name, idx = E["key"]
        write_spline(bpy.data.objects[name], idx, A2, L2, R2)
        self._chains[E["key"]] = (A2, L2, R2, cyc)
        self._hover = ('POINT', E["key"], E["i"], A2[E["i"]])
        if self._move != 'VIEW':
            self._note = "   (moving the end along %s)" % (
                "the curve's plane" if self._move == 'PLANE' else self._move)
        else:
            self._note = ("   (end on %s %s)" % (on[0], pick.EDGE_NAMES.get(on[1], on[1]))
                          if on is not None else "   (moving the end)")

    # ------------------------------------------------------------ pull
    def _crossing_links(self, context, key, A, L, R, cyc):
        """[(own parameter, partner key, partner parameter, partner's other crossings)]
        for the curves crossing this one (single-spline curves, as Curve Network reads)."""
        from .curvetools import crossings
        name, idx = key
        if idx != 0:
            return []
        obs = [bpy.data.objects[n] for n in self._obs
               if bpy.data.objects.get(n) is not None and len(bezier_splines(bpy.data.objects[n])) == 1
               and bezier_splines(bpy.data.objects[n])[0] == 0]
        me = bpy.data.objects[name]
        if me not in obs or len(obs) < 2:
            return []
        found = crossings(context, obs)
        out = []
        for a, b, p in found:
            if me not in (a, b):
                continue
            other = b if a is me else a
            okey = (other.name, 0)
            if okey not in self._chains:
                continue
            oA, oL, oR, ocyc = self._chains[okey]
            t_own = nearest(A, L, R, p, cyc)[0]
            t_other = nearest(oA, oL, oR, p, ocyc)[0]
            rest = [nearest(oA, oL, oR, q, ocyc)[0] for x, y, q in found
                    if other in (x, y) and me not in (x, y)]
            out.append((t_own, okey, t_other, rest))
        return out

    def _point_pulls(self, shift=None):
        """Does dragging a (middle) point pull the curve? Curve Pull: yes, Shift+drag
        slides it; Curve Points: the other way round."""
        if shift is None:
            shift = getattr(self, "_shift", False)
        return self._for_pull != bool(shift)

    def _start_pull(self, context):
        _, key, t, p = self._press["hover"]
        A, L, R, cyc = self._chains[key]
        self._begin()
        self._touch(key[0])
        added = False
        if pull_gain(A, L, R, t, self._radius, cyc, self._profile, self._pin) < 0.35:
            # Nothing free near the grab (a 2-point curve, or the nearest points pinned or
            # out of range): add a point there first - exact, the shape does not change.
            A2, L2, R2, i = insert_point(A, L, R, t, cyc)
            if len(A2) != len(A):
                write_spline(bpy.data.objects[key[0]], key[1], A2, L2, R2, inserted=i)
                self._shift_marks(key, i, +1)
                A, L, R, t, added = A2, L2, R2, float(i), True
                self._chains[key] = (A, L, R, cyc)
        plane = chain_plane(A, L, R)
        if self._move == 'PLANE' and plane is None:
            self._move = 'VIEW'
        self._pull = {"key": key, "t": t, "anchor": np.array(p), "chain": (A, L, R, cyc),
                      "plane": plane, "smooth": smooth_points(A, L, R), "added": added,
                      "links": self._crossing_links(context, key, A, L, R, cyc) if self._net else []}

    def _delta(self, context, mouse, anchor=None, plane=None):
        """How far the mouse has moved the point `anchor` (default: the pull's), in the
        chosen direction: an axis, the curve's plane, or the view plane."""
        region, rv3d = context.region, context.region_data
        if anchor is None:
            anchor, plane = self._pull["anchor"], self._pull["plane"]
        if self._num is not None:
            return self._num_delta(plane)
        o = region_2d_to_origin_3d(region, rv3d, mouse)
        d = region_2d_to_vector_3d(region, rv3d, mouse)
        a = Vector(anchor)
        if self._move in AXES:
            n = Vector(AXES[self._move])
            w = a - o
            b, dn, e = n.dot(d), n.dot(w), d.dot(w)
            den = 1.0 - b * b
            t = (b * e - dn) / den if abs(den) > 1e-4 else 0.0
            return np.array(n * t)
        normal = Vector(rv3d.view_rotation @ Vector((0, 0, -1)))
        if self._move == 'PLANE' and plane is not None:
            pn = Vector(plane[1])
            if abs(pn.dot(d)) > 0.05:          # not looking along the plane
                normal = pn
        hit = intersect_line_plane(o, o + d, a, normal)
        return np.array(hit - a) if hit is not None else np.zeros(3)

    def _drag_pull(self, context, mouse):
        P = self._pull
        A, L, R, cyc = P["chain"]
        delta = self._delta(context, mouse)
        A2, L2, R2 = pull_curve(A, L, R, P["t"], delta, self._radius, cyc, self._profile,
                                self._pin, keep_smooth=P["smooth"])
        name, idx = P["key"]
        write_spline(bpy.data.objects[name], idx, A2, L2, R2)
        moved = 0
        for t_own, okey, t_other, rest in P["links"]:
            disp = point_at(A2, L2, R2, [t_own], cyc)[0] - point_at(A, L, R, [t_own], cyc)[0]
            if np.linalg.norm(disp) < 1e-9:
                continue
            oA, oL, oR, ocyc = self._chains[okey]
            self._touch(okey[0])
            o2 = pull_curve(oA, oL, oR, t_other, disp, self._radius, ocyc, self._profile,
                            self._pin, fixed=rest)
            write_spline(bpy.data.objects[okey[0]], okey[1], *o2)
            moved += 1
        self._hover = ('CURVE', P["key"], P["t"], point_at(A2, L2, R2, [P["t"]], cyc)[0])
        pinned = pull_gain(A, L, R, P["t"], self._radius, cyc, self._profile, self._pin) < 0.05
        self._note = "   (pulling %.3g%s%s%s)" % (
            float(np.linalg.norm(delta)), ", a point added to pull" if P["added"] else "",
            ", %d crossing curve(s) follow" % moved if moved else "",
            " - the end is pinned, E frees it" if pinned else "")

    # ------------------------------------------------------------ typed distance
    def _dragging(self):
        """(anchor, plane) of the drag a typed distance applies to, or None."""
        for D in (self._pull, self._ptmove, self._hdrag, self._endmove):
            if D:
                return D["anchor"], D["plane"]
        return None

    def _start_num(self, context):
        anchor, plane = self._dragging()
        d = self._delta(context, self._mouse, anchor, plane)       # where the mouse has it now
        n = float(np.linalg.norm(d))
        if n < 1e-12:
            d = np.array(context.region_data.view_rotation @ Vector((1.0, 0.0, 0.0)))
            n = float(np.linalg.norm(d))
        self._num_dir = d / n
        self._num = numinput.NumInput()

    def _num_delta(self, plane=None):
        v = self._num.value()
        if self._move in AXES:
            return np.array(AXES[self._move]) * v
        d = np.array(self._num_dir, float)
        if self._move == 'PLANE' and plane is not None:
            pn = np.asarray(plane[1], float)
            e = d - pn * float(np.dot(d, pn))
            if np.linalg.norm(e) > 1e-9:
                d = e / np.linalg.norm(e)
        return d * v

    def _redrag(self, context):
        if self._pull:
            self._drag_pull(context, self._mouse)
        elif self._ptmove:
            self._drag_ptmove(context, self._mouse)
        elif self._hdrag:
            self._drag_hdrag(context, self._mouse)
        elif self._endmove:
            self._drag_end(context, self._mouse)

    def _end_stroke(self):
        self._slide = self._pull = self._endmove = self._ptmove = self._hdrag = None
        self._num = self._num_dir = None
        self._press = None
        self._read_all()

    def _num_modal(self, context, event):
        """Typing a distance during a drag. True if the event was taken."""
        if self._dragging() is None:
            return False
        if self._num is None:
            if not numinput.starts(event):
                return False
            self._start_num(context)
        if self._num.key(event):
            self._redrag(context)
        elif event.value == 'PRESS' and event.type in {'RET', 'NUMPAD_ENTER', 'SPACE', 'LEFTMOUSE'}:
            self._end_stroke()                                     # keep it
        elif event.type in {'MOUSEMOVE', 'INBETWEEN_MOUSEMOVE'} or event.type == 'LEFTMOUSE':
            return True                                            # the typed value holds
        else:
            return False
        self._header(context)
        context.area.tag_redraw()
        return True

    # ------------------------------------------------------------ modal
    def _keys(self, context, event):
        """Option keys; True if the event was one."""
        if event.value != 'PRESS':
            return False
        if event.type in {'WHEELUPMOUSE', 'WHEELDOWNMOUSE'}:
            self._radius *= 1.15 if event.type == 'WHEELUPMOUSE' else 1 / 1.15
        elif event.type == 'F':
            self._profile = PROFILES[(PROFILES.index(self._profile) + 1) % len(PROFILES)]
        elif event.type == 'E':
            self._pin = not self._pin
        elif event.type == 'N':
            self._net = not self._net
        elif event.type == 'S':
            self._snap = not self._snap
        elif event.type in {'V', 'P', 'X', 'Y', 'Z'} and not event.ctrl:
            self._move = {'V': 'VIEW', 'P': 'PLANE'}.get(event.type, event.type)
        else:
            return False
        if self._pull and event.type in {'WHEELUPMOUSE', 'WHEELDOWNMOUSE', 'F', 'E',
                                         'V', 'P', 'X', 'Y', 'Z'}:
            self._drag_pull(context, self._mouse)
        if self._endmove and event.type in {'V', 'P', 'X', 'Y', 'Z', 'S'}:
            self._drag_end(context, self._mouse)
        if self._ptmove and event.type in {'V', 'P', 'X', 'Y', 'Z'}:
            self._drag_ptmove(context, self._mouse)
        if self._hdrag and event.type in {'V', 'P', 'X', 'Y', 'Z'}:
            self._drag_hdrag(context, self._mouse)
        self._header(context)
        context.area.tag_redraw()
        return True

    def modal(self, context, event):
        mouse = (event.mouse_region_x, event.mouse_region_y)
        self._mouse = mouse
        if event.type in {'ESC', 'RIGHTMOUSE'} and event.value == 'PRESS':
            if self._slide or self._pull or self._endmove or self._ptmove or self._hdrag:
                self._undo(context)                            # drop just this stroke
                self._slide = self._pull = self._press = self._endmove = None
                self._ptmove = self._hdrag = None
                self._num = self._num_dir = None
                self._header(context)
                context.area.tag_redraw()
                return {'RUNNING_MODAL'}
            if event.type == 'RIGHTMOUSE':
                return {'RUNNING_MODAL'}
            self._cancel_all(context)
            self._finish(context)
            return {'CANCELLED'}
        if self._num_modal(context, event):
            return {'RUNNING_MODAL'}
        busy = self._slide or self._pull or self._endmove or self._ptmove or self._hdrag
        if event.type in {'RET', 'NUMPAD_ENTER', 'SPACE'} and event.value == 'PRESS' and not busy:
            self._finish(context)
            cuts = self._cuts()
            if cuts:
                split_report(self, *split_curves(context, cuts))
            return {'FINISHED'} if self._history else {'CANCELLED'}
        if event.type == 'K' and event.value == 'PRESS' and not busy and self._press is None:
            self._toggle_cut(context, mouse)
            self._header(context)
            context.area.tag_redraw()
            return {'RUNNING_MODAL'}
        if event.type == 'Z' and event.ctrl and event.value == 'PRESS' and not busy:
            self._undo(context)
            self._header(context)
            context.area.tag_redraw()
            return {'RUNNING_MODAL'}
        if self._keys(context, event):
            return {'RUNNING_MODAL'}
        if event.type == 'MOUSEMOVE':
            self._shift = event.shift
            if self._endmove:
                self._drag_end(context, mouse)
                self._header(context)
            elif self._ptmove:
                self._drag_ptmove(context, mouse)
                self._header(context)
            elif self._hdrag:
                self._drag_hdrag(context, mouse)
                self._header(context)
            elif self._slide:
                self._drag_slide(context, mouse)
                self._header(context)
            elif self._pull:
                self._drag_pull(context, mouse)
                self._header(context)
            elif self._press is not None:
                moved = np.linalg.norm(np.subtract(mouse, self._press["mouse"]))
                if moved > DRAG_PIXELS:
                    if self._press["hover"][0] == 'HANDLE':
                        self._start_hdrag(context)
                        self._drag_hdrag(context, mouse)
                    elif self._press["hover"][0] == 'POINT' and self._press["ctrl"]:
                        self._start_ptmove(context)
                        self._drag_ptmove(context, mouse)
                    elif self._press["hover"][0] == 'POINT' and self._is_end(self._press["hover"]):
                        self._start_end(context)
                        self._drag_end(context, mouse)
                    elif self._press["hover"][0] == 'POINT' and self._point_pulls(self._press["shift"]):
                        kind, key, i, p = self._press["hover"]
                        self._press["hover"] = ('CURVE', key, float(i), p)
                        self._start_pull(context)
                        self._drag_pull(context, mouse)
                    elif self._press["hover"][0] == 'POINT':
                        self._start_slide(context)
                        self._drag_slide(context, mouse)
                    else:
                        self._start_pull(context)
                        self._drag_pull(context, mouse)
                    self._header(context)
            else:
                self._hover = self._pick(context, mouse)
                self._set_mark_size(context)
            context.area.tag_redraw()
            return {'RUNNING_MODAL'}
        if event.type == 'LEFTMOUSE' and event.value == 'PRESS':
            self._hover = self._pick(context, mouse)
            self._set_mark_size(context)
            if self._hover is None:
                return {'RUNNING_MODAL'}
            kind, key, where, _ = self._hover
            # Ctrl on a point: a drag moves it, a click (released without moving) removes it
            self._press = {"mouse": mouse, "hover": self._hover, "shift": event.shift,
                           "ctrl": event.ctrl}
            return {'RUNNING_MODAL'}
        if event.type == 'LEFTMOUSE' and event.value == 'RELEASE':
            if self._slide or self._pull or self._endmove or self._ptmove or self._hdrag:
                self._end_stroke()
            elif (self._press is not None and self._press["hover"][0] == 'POINT'
                  and self._press["ctrl"]):
                _, key, i, _ = self._press["hover"]
                self._dissolve(context, key, i)
                self._hover = self._shown = None
            elif self._press is not None and self._press["hover"][0] == 'CURVE':
                _, key, t, _ = self._press["hover"]
                self._insert(context, key, t)
                self._hover = self._pick(context, mouse)
            self._press = None
            self._header(context)
            context.area.tag_redraw()
            return {'RUNNING_MODAL'}
        if self._common_modal(context, event):
            if self._common_result == {'CANCELLED'}:
                self._cancel_all(context)
            return self._common_result
        return {'RUNNING_MODAL'}


def _cross(p, size):
    p = np.asarray(p, float)
    s = max(size, 1e-6)
    return np.array([p - (s, 0, 0), p + (s, 0, 0), p, p - (0, s, 0), p + (0, s, 0), p,
                     p - (0, 0, s), p + (0, 0, s)])


def _dot(p, size):
    """A small diamond around p (a handle's tip), seen from any side."""
    p = np.asarray(p, float)
    s = max(size, 1e-6)
    x, y, z = np.array([s, 0, 0]), np.array([0, s, 0]), np.array([0, 0, s])
    return np.array([p + x, p + y, p - x, p - y, p + x, p + z, p - x, p - z, p + x])


def _cut_mark(p, size):
    """A diamond round a point marked for cutting (one line)."""
    p = np.asarray(p, float)
    s = max(size, 1e-6)
    return np.array([p + (s, 0, 0), p + (0, s, 0), p - (s, 0, 0), p - (0, s, 0), p + (s, 0, 0),
                     p + (0, 0, s), p - (s, 0, 0), p - (0, 0, s), p + (s, 0, 0)])


def _seg_dist(scr, m):
    """Screen distance from m to each segment of the polyline scr."""
    a, b = scr[:-1], scr[1:]
    ab = b - a
    t = np.clip(np.einsum("ij,ij->i", m - a, ab) / np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-12),
                0.0, 1.0)
    return np.linalg.norm(a + t[:, None] * ab - m, axis=1)


def _seg_frac(a, b, m):
    ab = b - a
    return float(np.clip(np.dot(m - a, ab) / max(np.dot(ab, ab), 1e-12), 0.0, 1.0))


# ---------------------------------------------------------------- edit mode
def selected_points(context):
    """{(object name, spline index): [anchor indices]} of the selected anchors."""
    out = {}
    for ob in context.objects_in_mode:
        if ob.type != 'CURVE':
            continue
        for i in bezier_splines(ob):
            sel = [j for j, b in enumerate(ob.data.splines[i].bezier_points)
                   if b.select_control_point]
            if sel:
                out[(ob.name, i)] = sel
    return out


class SS_OT_slide_curve_points(bpy.types.Operator):
    bl_idname = "spline_surface.slide_curve_points"
    bl_label = "Slide Points"
    bl_description = ("Slide the selected curve points along the curve, keeping its shape "
                      "(like Vertex Slide on a mesh). Move the mouse, click or Enter to keep, "
                      "right-click or Esc to cancel")
    bl_options = {'REGISTER', 'UNDO'}

    distance: bpy.props.FloatProperty(name="Distance", default=0.0, unit='LENGTH',
                                      description="How far along the curve (signed)")

    @classmethod
    def poll(cls, context):
        return context.mode == 'EDIT_CURVE'

    def _apply(self, context):
        worst = 0.0
        for (name, idx), sel in self._sel.items():
            ob = bpy.data.objects[name]
            A0, L0, R0, cyc = self._chains[(name, idx)]
            targets = []
            for i in sel:
                if not cyc and ((i == 0 and self.distance < 0)
                                or (i == len(A0) - 1 and self.distance > 0)):
                    targets.append(None)            # an end only slides inwards
                    continue
                t = arc_param(A0, L0, R0, float(i), self.distance, cyc)
                targets.append(point_at(A0, L0, R0, [t], cyc)[0])
            A, L, R = A0, L0, R0
            for i, p in zip(sel, targets):
                if p is None:
                    continue
                t, _ = nearest(A, L, R, p, cyc)
                A, L, R, err = slide_point(A, L, R, i, t, cyc, samples=24)
                worst = max(worst, err)
            write_spline(ob, idx, A, L, R)
        return worst

    def execute(self, context):
        if not hasattr(self, "_sel"):
            self._sel = selected_points(context)
            self._chains = {k: read_spline(bpy.data.objects[k[0]], k[1]) for k in self._sel}
        if not self._sel:
            self.report({'ERROR'}, "Select curve points to slide")
            return {'CANCELLED'}
        self._apply(context)
        return {'FINISHED'}

    def invoke(self, context, event):
        self._sel = selected_points(context)
        if not self._sel:
            self.report({'ERROR'}, "Select curve points to slide")
            return {'CANCELLED'}
        self._chains = {k: read_spline(bpy.data.objects[k[0]], k[1]) for k in self._sel}
        self._snaps = {n: snapshot(bpy.data.objects[n]) for n in {k[0] for k in self._sel}}
        # The screen direction of the first point's tangent and the world size of a pixel there.
        (name, idx), sel = next(iter(self._sel.items()))
        A, L, R, cyc = self._chains[(name, idx)]
        p = A[sel[0]]
        tan = point_at(A, L, R, [min(float(sel[0]), segments(len(A), cyc) - 1e-3)], cyc, 1)[0]
        region, rv3d = context.region, context.region_data
        s0 = location_3d_to_region_2d(region, rv3d, Vector(p))
        s1 = location_3d_to_region_2d(region, rv3d, Vector(p + 1e-3 * tan / max(np.linalg.norm(tan), 1e-12)))
        if s0 is None or s1 is None or (s1 - s0).length < 1e-9:
            self.report({'ERROR'}, "The point is not in view")
            return {'CANCELLED'}
        self._dir = np.array(s1 - s0) / (s1 - s0).length
        self._unit = 1e-3 / (s1 - s0).length          # world length of one pixel along the tangent
        self._start = np.array((event.mouse_region_x, event.mouse_region_y), float)
        self.distance = 0.0
        context.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def modal(self, context, event):
        if event.type == 'MOUSEMOVE':
            m = np.array((event.mouse_region_x, event.mouse_region_y), float)
            self.distance = float(np.dot(m - self._start, self._dir)) * self._unit
            if event.shift:
                self.distance *= 0.1
            err = self._apply(context)
            context.area.header_text_set("Slide Points: %.4g along the curve (shape off by %.3g)   "
                                         "Click/Enter: keep   Esc/RMB: cancel" % (self.distance, err))
            return {'RUNNING_MODAL'}
        if event.type in {'LEFTMOUSE', 'RET', 'NUMPAD_ENTER'} and event.value == 'PRESS':
            context.area.header_text_set(None)
            return {'FINISHED'}
        if event.type in {'RIGHTMOUSE', 'ESC'} and event.value == 'PRESS':
            for n, snap in self._snaps.items():
                restore(bpy.data.objects[n], snap)
            context.area.header_text_set(None)
            return {'CANCELLED'}
        return {'RUNNING_MODAL'}


class SS_OT_dissolve_curve_points(bpy.types.Operator):
    bl_idname = "spline_surface.dissolve_curve_points"
    bl_label = "Dissolve Points"
    bl_description = ("Remove the selected curve points and refit the curve to keep its shape; "
                      "the neighbouring points keep their tangents (stays G1)")
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.mode == 'EDIT_CURVE'

    def execute(self, context):
        sel = selected_points(context)
        if not sel:
            self.report({'ERROR'}, "Select curve points to dissolve")
            return {'CANCELLED'}
        worst, count, skipped = 0.0, 0, 0
        for (name, idx), points in sel.items():
            ob = bpy.data.objects[name]
            for i in sorted(points, reverse=True):
                A, L, R, cyc = read_spline(ob, idx)
                if len(A) <= (3 if cyc else 2):
                    skipped += 1
                    continue
                A, L, R, err = dissolve_point(A, L, R, i, cyc)
                write_spline(ob, idx, A, L, R, removed=i)
                worst, count = max(worst, err), count + 1
        if not count:
            self.report({'WARNING'}, "Nothing dissolved: a curve needs at least two points")
            return {'CANCELLED'}
        self.report({'INFO'}, "Dissolved %d point(s), shape off by %.3g%s"
                    % (count, worst, ", %d kept (too few left)" % skipped if skipped else ""))
        return {'FINISHED'}


# ---------------------------------------------------------------- split
def _end_handles(p):
    """A snapshot point that becomes a piece's end, its handles kept where they
    are: Blender recomputes AUTO and VECTOR handles from the neighbouring
    points, and an end has one neighbour fewer, so those turn FREE (the inner
    points keep their neighbours, so they keep their types and handles)."""
    p = dict(p)
    for side in ("handle_left_type", "handle_right_type"):
        if p[side] in {'AUTO', 'VECTOR'}:
            p[side] = 'FREE'
    return p


def split_curves(context, cuts):
    """Cut Bezier splines at anchors into separate curve objects.

    cuts: {(object name, spline index): [anchor indices]}. The points and
    handles are copied as they are (core.curvepoint.split_runs), so the shape
    does not change at all. The piece with the spline's start stays in its
    object (the name the recipes know); every other piece becomes a new
    object, a copy of it (place, parent, collections, material, bevel,
    modifiers). Patch recipes read a curve object's first spline; when that one
    is cut they could no longer read the whole curve, so those patches are
    frozen first as they are, as Split Patch does. Works from object or edit
    mode (and stays in it).
    Returns (new object names, frozen patch names, skipped curve names,
    number of splines cut).
    """
    from .graph import dependency_graph
    from .linked import CHAIN_KEY
    from .recipe import META_KEY
    from .splitting import _freeze
    import json
    was_edit = context.mode == 'EDIT_CURVE'
    if was_edit:
        bpy.ops.object.mode_set(mode='OBJECT')
    by_ob = {}
    for (name, idx), pts in cuts.items():
        by_ob.setdefault(name, {})[idx] = pts
    made, frozen, skipped, kept, count = [], [], [], [], 0
    down = dependency_graph()
    for name, per_spline in by_ob.items():
        ob = bpy.data.objects.get(name)
        if ob is None or ob.type != 'CURVE':
            continue
        if CHAIN_KEY in ob:            # follows a patch edge: its points are not its own
            skipped.append(name)
            continue
        snap = snapshot(ob)
        stay, extra, cut, first_cut = [], [], 0, False
        for idx, d in enumerate(snap):
            runs = []
            if idx in per_spline and d["type"] == 'BEZIER':
                runs = split_runs(len(d["points"]), per_spline[idx], d.get("use_cyclic_u", False))
            if not runs:
                stay.append(d)
                continue
            cut += 1
            first_cut = first_cut or idx == 0
            for j, run in enumerate(runs):
                piece = {k: v for k, v in d.items() if k != "points"}
                piece["use_cyclic_u"] = False
                piece["points"] = [dict(d["points"][i]) for i in run]
                piece["points"][0] = _end_handles(piece["points"][0])
                piece["points"][-1] = _end_handles(piece["points"][-1])
                (stay if j == 0 else extra).append(piece)
        if not cut:
            continue                    # nothing to cut here (only end points picked)
        count += cut
        # recipes read a curve object's first spline: only cutting that one
        # changes what they would read
        for dep in sorted(down.get(name, ()) if first_cut else ()):
            dob = bpy.data.objects.get(dep)
            if dob is None or dob.type != 'SURFACE' or META_KEY not in dob:
                continue
            try:
                _freeze(dob, json.loads(dob[META_KEY]))
                frozen.append(dep)
            except (ValueError, TypeError, KeyError):
                pass
        for piece in extra:
            new = ob.copy()
            new.data = ob.data.copy()
            restore(new, [piece])
            for coll in ob.users_collection:
                coll.objects.link(new)
            made.append(new.name)
        if ob.data.users > 1:           # shared data: the others keep the whole curve
            ob.data = ob.data.copy()
        restore(ob, stay)
        kept.append(name)
    for o in context.view_layer.objects:
        if o.name in kept or o.name in made:
            o.select_set(True)
    if kept:
        context.view_layer.objects.active = bpy.data.objects[kept[0]]
    if was_edit:
        bpy.ops.object.mode_set(mode='EDIT')
    return made, frozen, skipped, count


def split_report(op, made, frozen, skipped, count):
    """The one-line report of a split (op: the operator)."""
    if not count and not skipped:
        op.report({'WARNING'}, "Nothing split: pick points inside a curve (not its ends)")
        return
    msg = "Split %d curve(s): %d new curve object(s), shape unchanged" % (count, len(made))
    if frozen:
        msg += ". Frozen %d patch(es) that read them (kept as they are): %s" % (
            len(frozen), ", ".join(frozen[:4]) + (" ..." if len(frozen) > 4 else ""))
    if skipped:
        msg += ". Not split (follows a patch edge): %s" % ", ".join(skipped)
    op.report({'WARNING'} if frozen or skipped else {'INFO'}, msg)


class SS_OT_split_curve_points(bpy.types.Operator):
    bl_idname = "spline_surface.split_curve_points"
    bl_label = "Split Points"
    bl_description = ("Cut the curve at the selected points into separate curve objects; the "
                      "shape does not change (the points become the pieces' ends). A closed "
                      "curve cut at one point opens there. Patches made from the curve are kept "
                      "as they are (frozen), as Split Patch does")
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.mode == 'EDIT_CURVE'

    def execute(self, context):
        sel = selected_points(context)
        if not sel:
            self.report({'ERROR'}, "Select curve points to split at")
            return {'CANCELLED'}
        cuts = {}
        for (name, idx), pts in sel.items():
            sp = bpy.data.objects[name].data.splines[idx]
            if split_runs(len(sp.bezier_points), pts, sp.use_cyclic_u):
                cuts[(name, idx)] = pts
        if not cuts:
            split_report(self, [], [], [], 0)
            return {'CANCELLED'}
        made, frozen, skipped, count = split_curves(context, cuts)
        split_report(self, made, frozen, skipped, count)
        return {'FINISHED'} if count else {'CANCELLED'}


def _context_menu(self, context):
    layout = self.layout
    layout.separator()
    layout.operator("spline_surface.slide_curve_points")
    layout.operator("spline_surface.dissolve_curve_points")
    layout.operator("spline_surface.split_curve_points")
    layout.operator("spline_surface.constrained_move")
    layout.operator("spline_surface.make_g2")
    layout.operator("spline_surface.refit_curve")
    layout.operator("spline_surface.attach_curve_ends")
    layout.operator("spline_surface.curve_fillet")
    layout.operator("spline_surface.extend_curve")
    layout.operator("spline_surface.curve_pull")
    layout.operator("spline_surface.curve_points")


def register():
    bpy.types.VIEW3D_MT_edit_curve_context_menu.append(_context_menu)


def unregister():
    bpy.types.VIEW3D_MT_edit_curve_context_menu.remove(_context_menu)


class SS_OT_curve_points(_CurveTool, bpy.types.Operator):
    bl_idname = "spline_surface.curve_points"
    bl_label = "Curve Points"

    # own methods (not just inherited): finish.wrap_operators wraps what a class defines
    def invoke(self, context, event):
        return _CurveTool.invoke(self, context, event)

    def modal(self, context, event):
        return _CurveTool.modal(self, context, event)


class SS_OT_curve_pull(_CurveTool, bpy.types.Operator):
    """The same tool as Curve Points, started for pulling (its own button and name)."""
    bl_idname = "spline_surface.curve_pull"
    bl_label = "Curve Pull"
    _for_pull = True
    bl_description = ("Grab anywhere on a curve and drag: that spot follows the mouse and the "
                      "curve bends smoothly around it (a point is added there first if none is "
                      "free nearby). Wheel: range, F: falloff, E: pin the ends, N: crossing "
                      "curves follow, V / P / X / Y / Z: view plane / the curve's own plane / an "
                      "axis. Dragging a point pulls too (Shift+drag slides it along the curve, "
                      "Ctrl+drag moves just that point). Drag a shown handle's tip to turn and "
                      "stretch it (Shift: one side only / both in line). Also "
                      "adds and removes points like Curve Points. Ctrl+Z takes "
                      "back one pull, Enter keeps, Esc drops all")

    def invoke(self, context, event):
        return _CurveTool.invoke(self, context, event)

    def modal(self, context, event):
        return _CurveTool.modal(self, context, event)


classes = (SS_OT_curve_points, SS_OT_curve_pull, SS_OT_slide_curve_points,
           SS_OT_dissolve_curve_points, SS_OT_split_curve_points)
