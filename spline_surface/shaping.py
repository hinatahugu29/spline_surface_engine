"""Fair and Refine: one-shot interior tools (no dragging needed).

Fair irons out the free interior of the selected patches; rows pinned by seams
(and, by default, the patch boundary) stay put, so continuity is kept. Refine
adds control points without changing the shape, giving Soft Pull and Control
Mesh more to work with. Both leave the patch as if edited by hand.
"""
import bpy
import numpy as np

from .core.fair import fair_net, insert_line, refine_net
from .ctrlpoints import pin_masks
from .live import _write_in_place
from .core.nurbs import eval_surface
from .graph import _meta
from .recipe import hand_edited, record_point_step, replace_net, world_net


def _patches(context):
    return [o for o in context.selected_objects if o.type == 'SURFACE']


def _recipe_state(ob):
    """(recipe, edited by hand) of a patch before a tool rewrites it."""
    meta = _meta(ob)
    return meta, meta is not None and hand_edited(ob, meta)


def _kept_note(kept):
    return ("; %d still follow%s their sources and links" % (kept, "s" if kept == 1 else "")
            if kept else "")


class SS_OT_fair(bpy.types.Operator):
    bl_idname = "spline_surface.fair"
    bl_label = "Fair"
    bl_description = ("Smooth the interior of the selected patches. Points pinned by seams "
                      "stay, so G0/G1/G2 are kept")
    bl_options = {'REGISTER', 'UNDO'}

    strength: bpy.props.FloatProperty(
        name="Strength", default=1.0, min=0.0, max=1.0, subtype='FACTOR',
        description="0 leaves the patch as it is, 1 smooths it fully")
    keep_boundary: bpy.props.BoolProperty(
        name="Keep Boundary", default=True,
        description="Also keep the patch's outer ring of points, so open edges don't move")

    @classmethod
    def poll(cls, context):
        return context.mode == 'OBJECT' and bool(_patches(context))

    def execute(self, context):
        patches = _patches(context)
        masks = pin_masks(context, patches)
        worst = 0.0
        for ob in patches:
            if ob.name not in masks:
                continue
            net, orders, pinned = masks[ob.name]
            fixed = pinned.copy()
            if self.keep_boundary:
                fixed[[0, -1]] = fixed[:, [0, -1]] = True
            # the points' own spacing (Greville): plain differences bent the rows
            # next to the edges of a patch with more points than its order (v0.95.1)
            from .core.fill import greville
            new = fair_net(net, fixed, self.strength,
                           spacing=(greville(net.shape[0], orders[0]), greville(net.shape[1], orders[1])))
            size = max(float(np.ptp(net.reshape(-1, 3), axis=0).max()), 1e-12)
            worst = max(worst, float(np.abs(new - net).max()) / size)
            if not _write_in_place(ob, new, orders):
                replace_net(ob, new, context.scene.spline_surface, orders)
        self.report({'INFO'}, "Faired %d patch(es), largest move %.2f%% of the patch size"
                    % (len(masks), 100 * worst))
        return {'FINISHED'}


class SS_OT_refine(bpy.types.Operator):
    bl_idname = "spline_surface.refine"
    bl_label = "Refine"
    bl_description = ("Add control points without changing the shape (every span is split in "
                      "two). More points to shape with; seams keep their continuity, and a patch "
                      "built by the add-on keeps following its sources and Match Edge / Even "
                      "Gap links")
    bl_options = {'REGISTER', 'UNDO'}

    direction: bpy.props.EnumProperty(
        name="Direction", default='BOTH',
        items=[('BOTH', "U and V", ""), ('U', "U", ""), ('V', "V", "")])

    @classmethod
    def poll(cls, context):
        return context.mode == 'OBJECT' and bool(_patches(context))

    def execute(self, context):
        done, kept = 0, 0
        for ob in _patches(context):
            try:
                net, orders = world_net(ob)
                new, new_orders = refine_net(net, orders, self.direction)
            except ValueError as e:
                self.report({'WARNING'}, "%s: %s" % (ob.name, e))
                continue
            meta, edited = _recipe_state(ob)
            replace_net(ob, new, context.scene.spline_surface, new_orders)
            kept += record_point_step(ob, meta, edited, ("refine", self.direction))
            done += 1
        if not done:
            return {'CANCELLED'}
        self.report({'INFO'}, "Refined %d patch(es)%s" % (done, _kept_note(kept)))
        return {'FINISHED'}


class SS_OT_insert_line(bpy.types.Operator):
    bl_idname = "spline_surface.insert_line"
    bl_label = "Add Row"
    bl_description = ("Add one row or column of control points to the patch, in Object or Edit "
                      "Mode. Exact when the direction is a single span; otherwise the net is "
                      "refitted and the shape moves slightly (the change is reported)")
    bl_options = {'REGISTER', 'UNDO'}

    direction: bpy.props.EnumProperty(
        name="Direction", default='U',
        items=[('U', "U", "One more control point along U (a new row across V)"),
               ('V', "V", "One more control point along V (a new column across U)")])

    @classmethod
    def poll(cls, context):
        return context.mode in {'OBJECT', 'EDIT_SURFACE'} and any(
            o.type == 'SURFACE' for o in (context.objects_in_mode if context.mode != 'OBJECT'
                                         else context.selected_objects))

    def execute(self, context):
        editing = context.mode == 'EDIT_SURFACE'
        patches = [o for o in (context.objects_in_mode if editing else context.selected_objects)
                   if o.type == 'SURFACE']
        if editing:
            bpy.ops.object.mode_set(mode='OBJECT')   # edit-mode points are only written on leaving
        done, worst, inexact, kept = 0, 0.0, 0, 0
        axis = 0 if self.direction == 'U' else 1
        for ob in patches:
            try:
                net, orders = world_net(ob)
                new, new_orders, exact = insert_line(net, orders, axis)
            except ValueError as e:
                self.report({'WARNING'}, "%s: %s" % (ob.name, e))
                continue
            if not exact:
                inexact += 1
                g = np.linspace(0.0, 1.0, 25)
                size = max(float(np.ptp(net.reshape(-1, 3), axis=0).max()), 1e-12)
                diff = np.abs(eval_surface(new, new_orders, g, g) - eval_surface(net, orders, g, g))
                worst = max(worst, float(np.linalg.norm(diff, axis=2).max()) / size)
            meta, edited = _recipe_state(ob)
            replace_net(ob, new, context.scene.spline_surface, new_orders)
            kept += record_point_step(ob, meta, edited, ("row", self.direction))
            done += 1
        if editing:
            bpy.ops.object.mode_set(mode='EDIT')
        if not done:
            return {'CANCELLED'}
        note = "" if not inexact else " - shape moved by up to %.3g%% of the patch size" % (100 * worst)
        self.report({'INFO'}, "Added a control point line to %d patch(es)%s%s"
                    % (done, note, _kept_note(kept)))
        return {'FINISHED'}


class SS_OT_origin_to_center(bpy.types.Operator):
    bl_idname = "spline_surface.origin_to_center"
    bl_label = "Origin to Center"
    bl_description = ("Move the origin of the selected patches (or all) to the centre of their "
                      "control points. The surface does not move; rotating and scaling then "
                      "pivot around the patch, the origin stays there when the patch is rebuilt, "
                      "and a patch far from the world origin is stored precisely (Blender keeps "
                      "points in float32: far out, seams could read a grade too low)")
    bl_options = {'REGISTER', 'UNDO'}

    all_patches: bpy.props.BoolProperty(
        name="All Patches", default=False,
        description="Every patch in the scene, not only the selected ones (for files made "
                    "before v0.89.1, whose patches have their origin at the world origin)")

    @classmethod
    def poll(cls, context):
        return context.mode == 'OBJECT' and any(o.type == 'SURFACE' for o in context.scene.objects)

    def execute(self, context):
        from mathutils import Matrix
        from . import live
        from .bridge.write_surface import place
        from .graph import _meta
        from .rebuild import compute_from_meta
        from .recipe import hand_edited, store_meta
        obs = ([o for o in context.scene.objects if o.type == 'SURFACE'] if self.all_patches
               else _patches(context))
        if not obs:
            self.report({'WARNING'}, "Select patches, or turn on All Patches")
            return {'CANCELLED'}
        done = 0
        live._state["busy"] = True
        try:
            for ob in obs:
                try:
                    net, orders = world_net(ob)
                except ValueError as e:
                    self.report({'WARNING'}, "%s: %s" % (ob.name, e))
                    continue
                meta = _meta(ob)
                edited = meta is not None and hand_edited(ob, meta)
                # The points as their recipe makes them (double precision) when that
                # is the shape stored; else the stored points as they are.
                exact = net
                if meta is not None and not edited:
                    try:
                        rnet, rorders, _ = compute_from_meta(meta, context)
                        size = max(float(np.ptp(net.reshape(-1, 3), axis=0).max()), 1e-9)
                        # the stored points are only float32: far out that is the
                        # bigger of the two allowances
                        tol = max(1e-5 * max(size, 1.0), 8 * 1.2e-7 * float(np.abs(net).max()))
                        if (rnet.shape == net.shape and tuple(rorders) == tuple(orders)
                                and np.abs(rnet - net).max() < tol):
                            exact = rnet
                    except ValueError:
                        pass
                M = ob.matrix_world.copy()
                c = M.inverted() @ Matrix.Translation(tuple(place(exact))).to_translation()
                ob.matrix_world = M @ Matrix.Translation(c)
                if not _write_in_place(ob, exact, orders):
                    replace_net(ob, exact, context.scene.spline_surface, orders)
                if meta is not None and not edited:
                    store_meta(ob, meta)   # same recipe, fingerprint of the rewritten points
                done += 1
        finally:
            # No rebuild of what reads them: the points moved by float32's last
            # digit at most. The reset takes their signatures afresh, so Live
            # Update does not take that for an edit either.
            live._state["busy"] = False
            live._reset()
        if not done:
            return {'CANCELLED'}
        self.report({'INFO'}, "Moved the origin of %d patch(es)" % done)
        return {'FINISHED'}


classes = (SS_OT_fair, SS_OT_refine, SS_OT_insert_line, SS_OT_origin_to_center)
