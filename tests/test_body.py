"""The larger sample (front of a body with its cabin), end to end.

    blender -b --factory-startup samples/body_front_cabin.blend --python tests/test_body.py

Opens the sample built by tools/build_sample_body.py, rebuilds every patch from
its recipe, and checks what the build set up still holds: the Even Gap joints
(door to fender; front window to door, handed on by Split Patch) at 4 mm and
flush, also after the door is raised, the frozen fillet partners
after Split Patch, Diagnose without false "open" seams, and a clean To Mesh.
Prints "ALL OK".
"""
import json
import os
import sys

import bmesh
import bpy
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
import spline_surface  # noqa: E402
from spline_surface import live  # noqa: E402
from spline_surface.core.gap import edge_normals, measure_gap  # noqa: E402
from spline_surface.recipe import META_KEY, edge_polyline, world_net  # noqa: E402


def meta(name):
    return json.loads(bpy.data.objects[name][META_KEY])


def joint(name, g=None):
    """Gap and step along the part of `name`'s evened edge that faces its partner
    (g: the joint as Even Gap stores it; default: `name`'s own recipe)."""
    g = g or meta(name)["gap"]
    net, orders = world_net(bpy.data.objects[name])
    rnet, rorders = world_net(bpy.data.objects[g["ref"]])
    line = edge_polyline(rnet, rorders, g["edge_ref"], 80)
    m = measure_gap(edge_polyline(net, orders, g["edge"], 40), line,
                    edge_normals(net, orders, g["edge"], 40))
    past_end = np.minimum(np.linalg.norm(m["b"] - line[0], axis=1),
                          np.linalg.norm(m["b"] - line[-1], axis=1)) < 1e-6
    facing = (m["dist"] <= g["reach"]) & ~past_end
    return m["gap"][facing], m["step"][facing]


def run():
    spline_surface.register()
    ctx = bpy.context
    patches = [o for o in ctx.scene.objects if o.type == 'SURFACE' and o.visible_get()]
    assert len(patches) == 36, len(patches)          # 18 per side (the Lip is hidden)
    for o in ctx.scene.objects:
        o.select_set(o in patches)
    ctx.view_layer.objects.active = patches[0]
    assert bpy.ops.spline_surface.regenerate_all() == {'FINISHED'}
    assert not live.FAILED, live.FAILED

    # The side was evened to the door before it was split; Split Patch hands the gap to
    # the piece that faces the door (the front window).
    assert "gap" in meta("Side_split_split") and "gap" not in meta("Side")
    for name in ("Door", "Side_split_split"):
        gap, step = joint(name)
        print("%s joint: gap %.4f-%.4f, step <= %.4f over %d samples"
              % (name, gap.min(), gap.max(), step.max(), len(gap)))
        assert len(gap) >= 8 and np.abs(gap - 0.004).max() < 1e-3 and step.max() < 1e-3, name
    # raise the door 5 mm: the front window's bottom follows, still joined to the B-pillar
    door = bpy.data.objects["Door"]
    door.location.z += 0.005
    ctx.view_layer.update()
    res = live.update_chain(["Door"], ctx)
    assert "Side_split_split" in res["ok"], res
    gap, step = joint("Side_split_split")
    print("after raising the door: belt gap %.4f-%.4f" % (gap.min(), gap.max()))
    assert np.abs(gap - 0.004).max() < 1e-3 and step.max() < 1e-3
    from spline_surface.core.continuity import find_shared_edge
    (Pw, ow), (Pp, op) = world_net(bpy.data.objects["Side_split_split"]), world_net(bpy.data.objects["Side_split"])
    shared = find_shared_edge(Pw, Pp, 1e-3, ow, op)
    assert shared is not None and shared[3] < 5e-4, shared      # the window and the pillar stay joined
    door.location.z -= 0.005
    ctx.view_layer.update()
    live.update_chain(["Door"], ctx)
    # splitting the side froze its fillet partners instead of leaving them unbuildable
    assert meta("Roof")["method"] == "raw" and meta("Side_fillet")["method"] == "raw"
    assert meta("Lip_sweep").get("rotate") is True

    for o in ctx.scene.objects:
        o.select_set(False)
    assert bpy.ops.spline_surface.diagnose() == {'FINISHED'}
    issues = json.loads(ctx.scene.spline_surface.diagnose_report)
    print("diagnose:", len(issues), sorted({i["kind"] for i in issues}))
    assert not [i for i in issues if i["kind"] == "seam_open"], issues
    # v0.82: Seam Colors measures as Diagnose does: nothing magenta ("open") here, and the
    # split fill's pieces show along the part of the edge they cover
    from spline_surface.seams import shared_seams
    colours = shared_seams(ctx)
    assert not [s for s in colours if s["grade"] == 'open'], [(s["a"], s["b"]) for s in colours
                                                              if s["grade"] == 'open']
    assert [s for s in colours if s["partial"]]
    # the door's tumblehome is an intended S: mark it, and Diagnose stops listing it
    door_wave = next(i for i in issues if i["a"] == "Door" and i["kind"] == "inflection")
    assert bpy.ops.spline_surface.diagnose_accept(a="Door", b="Door", kind="inflection") == {'FINISHED'}
    assert bpy.ops.spline_surface.diagnose() == {'FINISHED'}
    again = json.loads(ctx.scene.spline_surface.diagnose_report)
    assert door_wave["text"] not in [i["text"] for i in again] and len(again) == len(issues) - 1
    assert ctx.scene.spline_surface.diagnose_hidden == 1
    assert bpy.ops.spline_surface.diagnose_reset() == {'FINISHED'}
    assert "spline_surface_ok" not in bpy.data.objects["Door"]

    for o in ctx.scene.objects:
        o.select_set(o in patches)
    assert bpy.ops.spline_surface.to_mesh() == {'FINISHED'}
    bm = bmesh.new()
    bm.from_mesh(ctx.active_object.data)
    wrong_way = 0
    for e in bm.edges:
        if len(e.link_faces) == 2:
            a, b = (next(lp for lp in f.loops if lp.edge == e) for f in e.link_faces)
            wrong_way += a.vert == b.vert
    nonmanifold = sum(len(e.link_faces) > 2 for e in bm.edges)
    tiny = sum(f.calc_area() < 1e-10 for f in bm.faces)
    print("body mesh: faces %d, wrong-way edges %d, non-manifold %d, collapsed %d"
          % (len(bm.faces), wrong_way, nonmanifold, tiny))
    assert tiny == 0
    # v0.91.1: neighbours face alike everywhere; the lip's crowded edge used to
    # turn the bumper's two halves against each other (7 wrong-way edges)
    assert wrong_way == 0
    # the moulding lip meets the bumper and the nose bridge on one edge: To Mesh marks it
    group = ctx.active_object.vertex_groups.get("non_manifold")
    assert nonmanifold > 0 and group is not None
    marked = sum(1 for v in ctx.active_object.data.vertices if any(g.group == group.index for g in v.groups))
    print("marked %d vertices in 'non_manifold'" % marked)
    assert marked >= nonmanifold
    bm.free()
    # Separate Extras: the lip (the smallest of the three) goes into a mesh of
    # its own, and the body's mesh has no edge shared by three faces
    for o in ctx.scene.objects:
        o.select_set(o in patches)
    assert bpy.ops.spline_surface.to_mesh(separate=True) == {'FINISHED'}
    made = list(ctx.selected_objects)
    assert len(made) == 2, [o.name for o in made]
    main = ctx.active_object
    extra = next(o for o in made if o is not main)
    assert extra.name.endswith("_extras") and "patch" not in main.data.attributes
    bm = bmesh.new()
    bm.from_mesh(main.data)
    assert not any(len(e.link_faces) > 2 for e in bm.edges)
    assert main.vertex_groups.get("non_manifold") is None
    bm.free()
    lip_mesh = sum(len(p.vertices) for p in extra.data.polygons)
    print("separate extras: %s (%d faces), main manifold" % (extra.name, len(extra.data.polygons)))
    assert 0 < lip_mesh
    # v0.82.2: Zebra stripes patches inside its own operator only. A depsgraph handler used to
    # stripe the hidden Lip after the undo step was stored, and Ctrl+Z then crashed Blender
    from spline_surface import zebra
    assert bpy.ops.spline_surface.zebra_toggle() == {'FINISHED'}
    bpy.context.view_layer.update()
    lip = bpy.data.objects["Lip"]
    assert not lip.visible_get() and not zebra.is_on(lip)
    assert zebra.is_on(bpy.data.objects["Door"])
    assert bpy.ops.spline_surface.zebra_toggle() == {'FINISHED'}
    # v0.82.1: a patch moved by hand is skipped by its own rebuild, but what reads it still
    # follows it (after an undo, resync walks the whole graph: Side's mirror copy stayed behind)
    from spline_surface.rebuild import compute_from_meta
    settings = bpy.context.scene.spline_surface
    settings.live_update = False
    bpy.data.objects["Side"].location.z += 0.01
    bpy.context.view_layer.update()
    settings.live_update = True
    res = live.resync(bpy.context)
    mirror = bpy.data.objects["Side_mirror"]
    off = np.abs(compute_from_meta(json.loads(mirror[META_KEY]), bpy.context)[0]
                 - world_net(mirror)[0]).max()
    print("resync with Side moved by hand: skipped %s, mirror off by %.2g" % (res["skipped"], off))
    assert "Side" in res["skipped"] and "Side_mirror" not in res["skipped"] and off < 1e-6, res
    # v0.82.3: an operator that changes a source's point count rebuilds what reads it before
    # it returns (one undo step); the mirror copy used to follow from a timer with a step of its own
    door, door_m = bpy.data.objects["Door"], bpy.data.objects["Door_mirror"]
    count = lambda o: len(o.data.splines[0].points)
    n0 = count(door)
    for o in bpy.context.scene.objects:
        o.select_set(o is door)
    bpy.context.view_layer.objects.active = door
    assert bpy.ops.spline_surface.refine() == {'FINISHED'}
    print("refine Door: %d -> %d points, mirror copy %d" % (n0, count(door), count(door_m)))
    assert count(door) > n0 and count(door_m) == count(door)
    # what an undo cannot rebuild in place is listed (the sidebar says to Regenerate it)
    settings.live_update = False
    assert bpy.ops.spline_surface.refine() == {'FINISHED'}
    settings.live_update = True
    res = live.resync(bpy.context)
    assert "Door_mirror" in res["stale"] and count(door_m) < count(door), res["stale"]
    # v0.82.1: right after opening the file, one discrete change of a source (a value
    # typed in the sidebar) is followed; it used to become Live Update's baseline instead
    bpy.ops.wm.open_mainfile(filepath=bpy.data.filepath)
    fillet = bpy.data.objects["Fender_fillet"]
    before = world_net(fillet)[0].copy()
    bpy.data.objects["Fender"].location.z += 0.01
    bpy.context.view_layer.update()
    moved = np.abs(world_net(fillet)[0] - before).max()
    print("first edit after opening: fillet moved %.4f" % moved)
    assert abs(moved - 0.01) < 1e-4, moved
    spline_surface.unregister()
    print("ALL OK")


try:
    run()
except Exception:
    import traceback
    traceback.print_exc()
    sys.exit(1)
