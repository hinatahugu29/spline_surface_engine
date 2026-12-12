"""Align Normals: make touching patches face the same way.

A patch's normal follows from its u and v directions, and builders such as Bridge Edges
or Sweep derive those from their edges, so a new patch can come out facing against its
neighbour (a different shade in a MatCap, back-face colour in Face Orientation, and
reversed faces in To Mesh). Turning a patch over reverses its u direction; recipe
patches remember that as "normal_flip", which compute_from_meta applies last.
Align Normals does not turn patches other patches are built from (their edge names would
move under the patches that use them); the rest of their group is turned to match
instead. Flip Normals turns such a patch when only bridges read it (a Flange wall and
its rounded fold): their edge names are carried over (turn_with_users).
"""
import json

import bpy
import numpy as np

from .core.continuity import find_shared_edge
from .core.nurbs import eval_points
from .core.orient import facing_flips, flip_net, same_facing
from .graph import _inputs
from .live import dependency_graph, update_chain
from .recipe import META_KEY, hand_edited, replace_net, store_meta, world_net


def turn_over(ob, settings):
    """Turn a patch over (same surface, reversed normal)."""
    net, orders = world_net(ob)
    replace_net(ob, flip_net(net), settings, orders)
    if META_KEY in ob:
        meta = json.loads(ob[META_KEY])
        if meta.get("normal_flip"):
            del meta["normal_flip"]
        else:
            meta["normal_flip"] = True
        store_meta(ob, meta)


def face_like(ob, ref, settings):
    """Turn the new patch `ob` over if it faces against `ref`, a patch it touches.
    Returns whether it was turned."""
    try:
        (Pa, oa), (Pb, ob_) = world_net(ob), world_net(ref)
    except ValueError:
        return False
    size = max(np.ptp(Pa.reshape(-1, 3), axis=0).max(), np.ptp(Pb.reshape(-1, 3), axis=0).max())
    shared = find_shared_edge(Pa, Pb, max(size * min(settings.gap_tolerance, 0.02), 1e-6), oa, ob_)
    if shared is None or same_facing(*shared[:3]):
        return False
    turn_over(ob, settings)
    return True


_OUTWARD = {'U0': (0.0, 0.5, 0, -1.0), 'U1': (1.0, 0.5, 0, 1.0),
            'V0': (0.5, 0.0, 1, -1.0), 'V1': (0.5, 1.0, 1, 1.0)}


def face_across(ob, edge, ref, ref_edge, settings):
    """Turn `ob` over if it faces against `ref` across a gap between their edges (a
    Flange wall set off from its patch, the fold bridged later). Seen from the edge
    line, a sheet running out of ref over its edge and on into ob over ob's edge
    keeps its front on the same side of that line. Returns whether it was turned."""
    try:
        (P, o), (R, ro) = world_net(ob), world_net(ref)
    except ValueError:
        return False

    def frame(net, orders, e, at=None):
        u, v, axis, sign = _OUTWARD[e]
        if at is not None:                    # the point on this edge nearest `at`
            t = np.linspace(0.0, 1.0, 101)
            uu, vv = (t, np.full_like(t, v)) if axis == 1 else (np.full_like(t, u), t)
            k = int(np.linalg.norm(eval_points(net, orders, uu, vv) - at, axis=1).argmin())
            u, v = uu[k], vv[k]
        a, b = np.array([u]), np.array([v])
        Su, Sv = eval_points(net, orders, a, b, 1, 0)[0], eval_points(net, orders, a, b, 0, 1)[0]
        out = sign * (Su if axis == 0 else Sv)
        return eval_points(net, orders, a, b)[0], np.cross(Su, Sv), Sv if axis == 0 else Su, out

    p_r, n_r, along, out_r = frame(R, ro, ref_edge)
    _, n_o, _, out_o = frame(P, o, edge, p_r)
    # ref's front side of the edge line, going out of ref; ob's, going into ob
    side_r = np.dot(n_r, np.cross(along, out_r))
    side_o = np.dot(n_o, np.cross(along, -out_o))
    if abs(side_r) < 1e-24 or abs(side_o) < 1e-24 or side_r * side_o > 0.0:
        return False
    turn_over(ob, settings)
    return True


_SWAP = {'U0': 'U1', 'U1': 'U0'}


def turn_with_users(ob, settings, context, down):
    """Turn over a patch that others are built from, when they are all plain bridges
    (Bridge Edges, no via curves) that read it as one of their two edges and nothing
    reads them in turn: a Flange wall set off from its patch and its rounded fold.
    Turning reverses u, so a bridge's U0 / U1 on it trade names; a V edge only runs
    the other way, which a bridge pairs by itself. A bridge that comes out facing the
    other way afterwards is turned back. Returns False (nothing changed) otherwise."""
    users = [bpy.data.objects.get(n) for n in down.get(ob.name, ())]
    metas = []
    for u in users:
        meta = json.loads(u[META_KEY]) if u is not None and META_KEY in u else None
        if (meta is None or meta.get("method") != "blend" or meta.get("vias")
                or 'CURVE' in meta.get("edges", []) or down.get(u.name)
                or hand_edited(u, meta)
                or _inputs(meta).count(ob.name) != 1 or ob.name not in meta.get("sources", [])):
            return False
        metas.append(meta)
    before = {}
    for u in users:
        try:
            before[u.name] = facing(world_net(u)[0])
        except ValueError:
            return False
    turn_over(ob, settings)
    for u, meta in zip(users, metas):
        i = meta["sources"].index(ob.name)
        meta["edges"][i] = _SWAP.get(meta["edges"][i], meta["edges"][i])
        store_meta(u, meta)
    update_chain([ob.name], context)
    for u in users:
        try:
            if np.dot(facing(world_net(u)[0]), before[u.name]) < 0.0:
                turn_over(u, settings)
        except ValueError:
            pass
    return True


def facing(net):
    """The patch's overall front direction (unnormalised), as Blender shades it: the
    surface normal is -(d/du x d/dv), u being the net's first index."""
    P = np.asarray(net, dtype=float)
    n = np.zeros(3)
    for i in range(P.shape[0] - 1):
        for j in range(P.shape[1] - 1):
            du = P[i + 1, j] - P[i, j] + P[i + 1, j + 1] - P[i, j + 1]
            dv = P[i, j + 1] - P[i, j] + P[i + 1, j + 1] - P[i + 1, j]
            n -= np.cross(du, dv)
    return n


def toward_viewer(context):
    """Unit vector from the scene towards the person looking at the 3D Viewport, or None
    when the tool runs without one (scripts, background)."""
    space = getattr(context, "space_data", None)
    rv3d = getattr(space, "region_3d", None) if space is not None and space.type == 'VIEW_3D' else None
    if rv3d is None:
        return None
    from mathutils import Vector
    return np.array(rv3d.view_rotation @ Vector((0.0, 0.0, 1.0)))


def face_viewer(context, obs, settings):
    """Turn new patches that touch nothing older over, all together, if as a group they
    face away from the viewer (a Loft or Coons patch otherwise faces whichever way its
    curves happen to run). Returns whether they were turned."""
    eye = toward_viewer(context)
    if eye is None or not obs:
        return False
    total = np.zeros(3)
    for ob in obs:
        try:
            total += facing(world_net(ob)[0])
        except ValueError:
            return False
    size = np.linalg.norm(total)
    # edge-on to the view: leave it, the viewer cannot tell either side
    if size < 1e-12 or abs(np.dot(total, eye)) < 0.05 * size:
        return False
    if np.dot(total, eye) > 0:
        return False
    for ob in obs:
        turn_over(ob, settings)
    return True


class SS_OT_flip_normals(bpy.types.Operator):
    bl_idname = "spline_surface.flip_normals"
    bl_label = "Flip Normals"
    bl_description = ("Turn the selected patches over (same surface, the other side faces out). "
                      "The flip is part of the patch's recipe, so Live Update keeps it. Patches "
                      "that others are built from are left as they are, unless only bridges "
                      "read them (a Flange wall and its rounded fold)")
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.mode == 'OBJECT' and any(o.type == 'SURFACE' for o in context.selected_objects)

    def execute(self, context):
        settings = context.scene.spline_surface
        down = dependency_graph()
        turned, stuck = [], []
        for ob in [o for o in context.selected_objects if o.type == 'SURFACE']:
            if down.get(ob.name):
                if turn_with_users(ob, settings, context, down):
                    turned.append(ob.name)
                    down = dependency_graph()
                else:
                    stuck.append(ob.name)
                continue
            meta = json.loads(ob[META_KEY]) if META_KEY in ob else None
            try:
                net, orders = world_net(ob)
            except ValueError:
                stuck.append(ob.name)
                continue
            if meta is not None and hand_edited(ob, meta):
                # keep it marked as hand-edited: flip the points only, not the recipe
                replace_net(ob, flip_net(net), settings, orders)
            else:
                turn_over(ob, settings)
            turned.append(ob.name)
        if not turned and not stuck:
            self.report({'ERROR'}, "Select the patches to flip")
            return {'CANCELLED'}
        msg = "Flipped %d patch(es)" % len(turned)
        if stuck:
            self.report({'WARNING'}, msg + "; left as they are (other patches are built from them, "
                        "flip those instead or use Align Normals): " + ", ".join(stuck))
        else:
            self.report({'INFO'}, msg)
        return {'FINISHED'}


class SS_OT_align_normals(bpy.types.Operator):
    bl_idname = "spline_surface.align_normals"
    bl_label = "Align Normals"
    bl_description = ("Turn patches over where needed so that patches sharing an edge all face "
                      "the same way (the selected patches, or all visible ones if fewer than two "
                      "are selected). Patches that others are built from are left as they are")
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.mode == 'OBJECT' and any(o.type == 'SURFACE' for o in context.visible_objects)

    def execute(self, context):
        settings = context.scene.spline_surface
        obs = [o for o in context.selected_objects if o.type == 'SURFACE']
        if len(obs) < 2:
            obs = [o for o in context.visible_objects if o.type == 'SURFACE']
        patches, used = [], []
        for ob in obs:
            try:
                patches.append(world_net(ob))
                used.append(ob)
            except ValueError:
                pass
        if len(used) < 2:
            self.report({'INFO'}, "Nothing to align")
            return {'CANCELLED'}
        down = dependency_graph()
        pinned = []
        for i, ob in enumerate(used):
            meta = json.loads(ob[META_KEY]) if META_KEY in ob else None
            if down.get(ob.name) or (meta is not None and hand_edited(ob, meta)):
                pinned.append(i)
        active = context.active_object
        root = used.index(active) if active in used else 0
        flips = facing_flips(patches, min(settings.gap_tolerance, 0.02), root, pinned)
        turned, stuck = [], []
        for i, (ob, flip) in enumerate(zip(used, flips)):
            if not flip:
                continue
            if i in pinned:
                stuck.append(ob.name)
            else:
                turn_over(ob, settings)
                turned.append(ob.name)
        msg = "Turned over %d patch(es)" % len(turned)
        if stuck:
            self.report({'WARNING'}, msg + "; could not turn (other patches are built from them, or "
                        "edited by hand): " + ", ".join(stuck))
        else:
            self.report({'INFO'}, msg if turned else "All patches already face the same way")
        return {'FINISHED'}


classes = (SS_OT_flip_normals, SS_OT_align_normals)
