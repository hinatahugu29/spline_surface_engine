"""Fillet: round the creases at seams where two patch edges already coincide.

Pick one or more seams, set the radius; the patches are trimmed back, the
cut edges bridged, and the holes where fillets meet filled with corner
patches. The geometry lives in core.fillet.

Each trimmed patch is saved as a "fillet_trim" recipe holding its untrimmed
recipe (base) and the fillet's seams and radius, so the trim is redone when
a base's sources move or the radius changes (set_fillet_radius, the radius
arrow on a fillet bridge). Bridges and corner patches follow through Live
Update as Bridge Edges / Fill Hole recipes tagged with the fillet's id.
"""
import json
import uuid

import bpy
import numpy as np

from . import pick, zebra
from .bridge.write_surface import build_surface_data, new_patch_object
from .core.continuity import find_shared_edge
from .core.fill import fill_patches, side_from_patch
from .core.fillet import corner_loops, multi_fillet
from .core.orient import flip_net, part_flips
from .rebuild import _seam_tolerance, compute_fill, compute_fillet_trim
from .recipe import (META_KEY, edge_polyline, hand_edited, hand_edited_net, iso_lines, raw_meta,
                     replace_net, store_meta, world_net)


def fillet_members(fillet_id):
    """[(object, recipe)] of the patches trimmed by fillet `fillet_id`."""
    out = []
    for ob in bpy.data.objects:
        if META_KEY not in ob:
            continue
        try:
            meta = json.loads(ob[META_KEY])
        except ValueError:
            continue
        if meta.get("method") == "fillet_trim" and meta["fillet"]["id"] == fillet_id:
            out.append((ob, meta))
    return out


def set_fillet_radius(context, fillet_id, radius):
    """Redo fillet `fillet_id` with a new radius; its bridges and corner
    patches follow. Nothing changes if any member can't be redone (e.g. the
    radius no longer fits) or was edited by hand since."""
    from . import live  # live imports rebuild, which this module imports
    members = fillet_members(fillet_id)
    if not members:
        raise ValueError("fillet not found")
    edited = [ob.name for ob, m in members if hand_edited(ob, m)]
    if edited:
        raise ValueError("edited by hand since the fillet (Regenerate first): " + ", ".join(edited))
    redone = []
    for ob, meta in members:
        meta = dict(meta, fillet=dict(meta["fillet"], radius=radius))
        redone.append((ob, meta, compute_fillet_trim(meta, context)))
    settings = context.scene.spline_surface
    live._state["busy"] = True
    try:
        for ob, meta, (net, orders) in redone:
            if not live._write_in_place(ob, net, orders):
                replace_net(ob, net, settings, orders)
            context.view_layer.update()
            store_meta(ob, meta)
        live.update_chain([ob.name for ob, _ in members], context)
    finally:
        live._state["busy"] = False
        live._reset()


def flange_recipe(meta):
    """The flange recipe of a wall: its own, or the one a fillet trimmed it from. None if the
    patch is no flange wall (or was filleted more than once, which can't be edited in place)."""
    if meta.get("method") == "flange":
        return meta
    if meta.get("method") == "fillet_trim" and meta["base"].get("method") == "flange":
        return meta["base"]
    return None


def set_flange(context, ob, angle=None, length=None, offset=None):
    """Change a flange wall's angle / length after the fact (and, for one made with Outside,
    the radius it stands off by). The rounded fold and everything built on the wall follow.
    Raises ValueError (and changes nothing) if it can't be done."""
    from . import live  # live imports rebuild, which this module imports
    meta = json.loads(ob[META_KEY])
    if flange_recipe(meta) is None:
        raise ValueError("%s is not a flange wall" % ob.name)
    if hand_edited(ob, meta):
        raise ValueError("%s was edited by hand (Regenerate first)" % ob.name)
    new = json.loads(json.dumps(meta))
    target = flange_recipe(new)
    if angle is not None:
        target["angle"] = float(angle)
    if length is not None:
        target["length"] = float(length)
    if offset is not None and "offset" in target:
        target["offset"] = float(offset)
    if meta.get("method") == "flange":
        ob[META_KEY] = json.dumps(new)
        status, msg = live.rebuild(ob, context)
        if status != "ok":
            ob[META_KEY] = json.dumps(meta)
            raise ValueError(msg)
        live.update_chain([ob.name], context)
        return
    members = fillet_members(meta["fillet"]["id"])
    edited = [m.name for m, mm in members if hand_edited(m, mm)]
    if edited:
        raise ValueError("edited by hand since the fillet (Regenerate first): " + ", ".join(edited))
    ob[META_KEY] = json.dumps(new)          # the other members read this wall's base from here
    try:
        redone = [(m, new if m == ob else mm, compute_fillet_trim(new if m == ob else mm, context))
                  for m, mm in members]
    except ValueError:
        ob[META_KEY] = json.dumps(meta)
        raise
    settings = context.scene.spline_surface
    live._state["busy"] = True
    try:
        for m, mm, (net, orders) in redone:
            if not live._write_in_place(m, net, orders):
                replace_net(m, net, settings, orders)
            context.view_layer.update()
            store_meta(m, mm)
        live.update_chain([m.name for m, _ in members], context)
    finally:
        live._state["busy"] = False
        live._reset()


def compute_multi_fillet(seams, radius, continuity, settings):
    """multi_fillet on the objects named in `seams` [(a, edge_a, b, edge_b)]."""
    names = {n for a, _, b, _ in seams for n in (a, b)}
    missing = sorted(n for n in names if n not in bpy.data.objects)
    if missing:
        raise ValueError("Patches missing: %s" % ", ".join(missing))
    patches = {n: world_net(bpy.data.objects[n]) for n in names}
    # Each seam was found at its own pair's tolerance; accept the loosest.
    tol = max(_seam_tolerance(patches[a][0], patches[b][0], settings) for a, _, b, _ in seams)
    return multi_fillet(patches, seams, radius, continuity, tol)


def find_fillet_seams(context, settings):
    """{(obj_a name, obj_b name): (edge_a, edge_b, polyline)} for every pair of
    visible patches that share a coincident edge (the only valid Fillet input).

    Uses the same curve-sampling match as Check Continuity, at the same
    tolerance, so a seam offered here is one Check Continuity would call G0.
    """
    nets = {}
    for ob in context.visible_objects:
        if ob.type != 'SURFACE':
            continue
        try:
            nets[ob.name] = world_net(ob)
        except ValueError:
            continue
    names = sorted(nets)
    seams = {}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            (Pa, oa), (Pb, ob_) = nets[a], nets[b]
            shared = find_shared_edge(Pa, Pb, _seam_tolerance(Pa, Pb, settings), oa, ob_)
            if shared is None:
                continue
            ea, eb, _, _ = shared
            seams[(a, b)] = (ea, eb, edge_polyline(Pa, oa, ea, 24))
    return seams


class SS_OT_fillet(pick.ModalPicker, bpy.types.Operator):
    bl_idname = "spline_surface.fillet"
    bl_label = "Fillet"
    bl_description = ("Round the creases at seams where two patch edges already coincide "
                      "(e.g. after Match Edge): the patches are trimmed back and bridged. "
                      "Click one or more seams, Enter, then set the radius")
    bl_options = {'REGISTER', 'UNDO'}

    seams: bpy.props.StringProperty(
        name="Seams", description="Picked seams as JSON [[patch a, edge a, patch b, edge b], ...]")
    radius: bpy.props.FloatProperty(
        name="Radius", default=0.1, min=1e-4, max=1000.0,
        description="Rolling-ball radius: sets how far both patches are trimmed back")
    continuity: bpy.props.EnumProperty(
        name="Continuity", default='G2',
        items=[('G1', "G1", "Tangent match at the trimmed edges; closest to a true arc"),
               ('G2', "G2", "Tangent and curvature match at the trimmed edges")])
    corners: bpy.props.BoolProperty(
        name="Fill Corners", default=True,
        description="Close the holes where fillets meet (e.g. a box corner) with corner patches")

    @classmethod
    def poll(cls, context):
        return context.mode == 'OBJECT'

    def invoke(self, context, event):
        if context.area is None or context.area.type != 'VIEW_3D':
            return self.execute(context)
        settings = context.scene.spline_surface
        self._seams = find_fillet_seams(context, settings)
        if not self._seams:
            self.report({'ERROR'}, "No coincident edges between visible patches "
                                   "(use Match Edge first, or raise Gap Tolerance)")
            return {'CANCELLED'}
        self._hover = None
        self._picked = []     # (a, b) keys of self._seams, in click order
        self._adjust = False  # picking seams, then setting the radius
        self._preview = []
        self.radius = 0.1
        self._picker = pick.Overlay(context, self._draw_lines, self._label)
        context.window_manager.modal_handler_add(self)
        self._header(context)
        return {'RUNNING_MODAL'}

    def _header(self, context):
        if not self._adjust:
            context.area.header_text_set(
                "Fillet: click seams to round (%d picked, click again to drop)   "
                "Enter/Space: set radius   Esc/RMB: cancel" % len(self._picked))
        else:
            context.area.header_text_set(
                "Fillet: %d seam(s)   Wheel: radius %.4g   C: %s   V: corner patches %s   "
                "Enter/click: confirm   Backspace: back to picking   Esc/RMB: cancel"
                % (len(self._picked), self.radius, self.continuity,
                   "on" if self.corners else "off"))

    def _label(self):
        if not self._adjust and self._hover is not None:
            a, b = self._hover
            ea, eb, pts = self._seams[self._hover]
            return "%s(%s) | %s(%s)" % (a, ea, b, eb), pts[len(pts) // 2]
        return None

    def _draw_lines(self):
        lines = [(v[2], pick.COLOR_EDGE, 2.0) for k, v in self._seams.items()
                 if k != self._hover and k not in self._picked]
        lines += [(self._seams[k][2], pick.COLOR_SELECTED, 4.0) for k in self._picked]
        if self._hover is not None and not self._adjust:
            lines.append((self._seams[self._hover][2], pick.COLOR_HOVER, 4.0))
        lines += [(pts, pick.COLOR_PREVIEW, 1.0) for pts in self._preview]
        return lines

    def _seam_list(self):
        return [list(s) for s in json.loads(self.seams or "[]")]

    def _update_preview(self, context):
        self._preview = []
        if self._adjust:
            try:
                seams = self._seam_list()
                trimmed, bridges, _ = compute_multi_fillet(
                    seams, self.radius, self.continuity, context.scene.spline_surface)
                for net, orders, _ in bridges:
                    self._preview += iso_lines(net, orders)
                for a, ea, b, eb in seams:
                    self._preview += [edge_polyline(*trimmed[a], ea, 24),
                                      edge_polyline(*trimmed[b], eb, 24)]
                if self.corners:
                    nets = [(n, o) for n, o, _ in bridges]
                    pts = np.concatenate([n.reshape(-1, 3) for n, _ in nets])
                    tol = 1e-3 * np.ptp(pts, axis=0).max() + 1e-9
                    for loop in corner_loops(nets):
                        sides = [side_from_patch(*nets[i], e) for i, e in loop]
                        for net, orders in fill_patches(sides, self.continuity, tol=tol):
                            self._preview += iso_lines(net, orders)
            except Exception:
                pass  # preview-only
        context.area.tag_redraw()

    def modal(self, context, event):
        if not self._adjust:
            if event.type == 'MOUSEMOVE':
                hover = pick.nearest_polyline(
                    context, {k: v[2] for k, v in self._seams.items()},
                    (event.mouse_region_x, event.mouse_region_y))
                if hover != self._hover:
                    self._hover = hover
                    context.area.tag_redraw()
            elif event.type == 'LEFTMOUSE' and event.value == 'PRESS':
                if self._hover is None:
                    return {'RUNNING_MODAL'}
                if self._hover in self._picked:
                    self._picked.remove(self._hover)
                else:
                    self._picked.append(self._hover)
                self._header(context)
                context.area.tag_redraw()
            elif event.type in {'RET', 'NUMPAD_ENTER', 'SPACE'} and event.value == 'PRESS':
                if not self._picked:
                    return {'RUNNING_MODAL'}
                self.seams = json.dumps([[a, self._seams[(a, b)][0], b, self._seams[(a, b)][1]]
                                         for a, b in self._picked])
                self._adjust = True
                self._header(context)
                self._update_preview(context)
            elif event.type in {'WHEELUPMOUSE', 'WHEELDOWNMOUSE'}:
                return {'PASS_THROUGH'}  # zoom while hunting for seams
            elif self._common_modal(context, event):
                return self._common_result
        else:
            if event.type == 'BACK_SPACE' and event.value == 'PRESS':
                self._adjust = False
                self._preview = []
                self._header(context)
                context.area.tag_redraw()
            elif event.type in {'WHEELUPMOUSE', 'WHEELDOWNMOUSE'} and event.value == 'PRESS':
                f = 1.1 if event.type == 'WHEELUPMOUSE' else 1 / 1.1
                self.radius = min(1000.0, max(1e-4, self.radius * f))
                self._header(context)
                self._update_preview(context)
            elif event.type in {'C', 'V'} and event.value == 'PRESS':
                if event.type == 'C':
                    self.continuity = 'G1' if self.continuity == 'G2' else 'G2'
                else:
                    self.corners = not self.corners
                self._header(context)
                self._update_preview(context)
            elif event.type in {'LEFTMOUSE', 'RET', 'NUMPAD_ENTER'} and event.value == 'PRESS':
                self._finish(context)
                return self.execute(context)
            elif self._common_modal(context, event):
                return self._common_result
        return {'RUNNING_MODAL'}

    def execute(self, context):
        settings = context.scene.spline_surface
        try:
            seams = self._seam_list()
            if not seams:
                raise ValueError("Pick at least one seam")
            trimmed, bridges, infos = compute_multi_fillet(
                seams, self.radius, self.continuity, settings)
        except ValueError as e:
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}
        partners = {}
        for a, _, b, _ in seams:
            partners.setdefault(a, set()).add(b)
            partners.setdefault(b, set()).add(a)
        from . import live  # live imports this module
        # Each trimmed patch keeps the recipe it had before (or its shape, if
        # it was edited by hand), so the fillet can be redone: a new radius,
        # or a base whose own sources moved.
        bases = {}
        for name in trimmed:
            src = bpy.data.objects[name]
            net0, orders0 = world_net(src)
            old = json.loads(src[META_KEY]) if META_KEY in src else None
            if old is None or hand_edited_net(old, net0, orders0):
                old = raw_meta(net0, orders0, matches=(old or {}).get("matches", []))
            base = {k: v for k, v in old.items() if k != "fp"}
            # Patches filleted together used to meet at the crease (e.g.
            # matched G0); re-applying that match would snap them back.
            if "matches" in base:
                base["matches"] = [m for m in base["matches"] if m["ref"] not in partners[name]]
            bases[name] = base
        external = sorted({n for b in bases.values() for n in live._inputs(b)} - set(trimmed))
        fillet_id = uuid.uuid4().hex[:8]
        record = {"id": fillet_id, "seams": seams, "radius": self.radius,
                  "continuity": self.continuity, "members": sorted(trimmed)}
        made = []
        tol = min(settings.gap_tolerance, 0.02)
        # the bridges face like the patch they start from (a turned net keeps its edge names, so
        # the corner patches built from them below see the same net)
        bridge_flips = [part_flips([trimmed[a]], [(net, orders)], tol)[0]
                        for (a, _, _, _), (net, orders, _) in zip(seams, bridges)]
        bridges = [((flip_net(net) if f else net), orders, tension)
                   for f, (net, orders, tension) in zip(bridge_flips, bridges)]
        live._state["busy"] = True      # right before the try: anything that raises must not leave it set
        try:
            for name, (P, o) in trimmed.items():
                src = bpy.data.objects[name]
                replace_net(src, P, settings, o)
                store_meta(src, {"method": "fillet_trim", "member": name, "base": bases[name],
                                 "fillet": record, "sources": external})
            for (a, ea, b, eb), (net, orders, tension), turned in zip(seams, bridges, bridge_flips):
                cu = build_surface_data(a + "_fillet", net, settings.resolution, orders, origin='centre')
                for mat in zebra.real_materials(bpy.data.objects[a]):
                    cu.materials.append(mat)
                ob = new_patch_object(cu.name, cu)
                context.collection.objects.link(ob)
                # Stored as a bridge between the trimmed edges, so Live Update
                # and Regenerate keep it following both patches.
                store_meta(ob, {"method": "blend", "sources": [a, b], "edges": [ea, eb],
                                "continuity": self.continuity, "tension": tension,
                                "flip": False, "fillet": fillet_id,
                                **({"normal_flip": True} if turned else {})})
                made.append(ob)
            context.view_layer.update()
            corner_count = corner_failed = 0
            if self.corners:
                names = [ob.name for ob in made]
                for loop in corner_loops([(n, o) for n, o, _ in bridges]):
                    # Saved as a Fill Hole between the bridges, so it follows them.
                    meta = {"method": "fill", "sources": [names[i] for i, _ in loop],
                            "edges": [e for _, e in loop], "continuity": self.continuity,
                            "tension": 1.0, "layout": 'AUTO', "fillet": fillet_id}
                    try:
                        parts = compute_fill(meta, settings)
                    except ValueError:
                        corner_failed += 1
                        continue
                    turns = part_flips([(bridges[i][0], bridges[i][1]) for i, _ in loop], parts, tol)
                    for part, ((net, orders), turned) in enumerate(zip(parts, turns)):
                        if turned:
                            net = flip_net(net)
                        cu = build_surface_data(names[loop[0][0]] + "_corner", net,
                                                settings.resolution, orders, origin='centre')
                        for mat in zebra.real_materials(made[loop[0][0]]):
                            cu.materials.append(mat)
                        cob = new_patch_object(cu.name, cu)
                        context.collection.objects.link(cob)
                        store_meta(cob, dict(meta, part=part, **({"normal_flip": True} if turned else {})))
                        made.append(cob)
                    corner_count += 1
            live.update_chain(sorted(trimmed), context)
        finally:
            live._state["busy"] = False
            live._reset()
        for o in context.selected_objects:
            o.select_set(False)
        for ob in made:
            ob.select_set(True)
        context.view_layer.objects.active = made[-1]
        trims = [i["trim"] for i in infos]
        msg = "fillet: %d seam(s), trimmed %.3g-%.3g, %d corner(s) filled" % (
            len(seams), min(trims), max(trims), corner_count)
        if corner_failed:
            self.report({'WARNING'}, msg + "; %d corner(s) left open (use Fill Hole)"
                        % corner_failed)
        else:
            self.report({'INFO'}, msg)
        return {'FINISHED'}


classes = (SS_OT_fillet,)
