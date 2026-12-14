"""Headless Blender test.
blender -b --factory-startup --python tests/test_blender.py
"""
import os
import sys
import json
import traceback

import bpy
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import spline_surface  # noqa: E402
from spline_surface.bridge.write_surface import read_surface_net  # noqa: E402
from spline_surface.core.bezier import eval_surface  # noqa: E402
from spline_surface.operators import world_net  # noqa: E402


def bezier_curve(name, pts):
    cu = bpy.data.curves.new(name, 'CURVE')
    cu.dimensions = '3D'
    sp = cu.splines.new('BEZIER')
    sp.bezier_points.add(len(pts) - 1)
    for bp, co in zip(sp.bezier_points, pts):
        bp.co = co
        bp.handle_left_type = bp.handle_right_type = 'AUTO'
    ob = bpy.data.objects.new(name, cu)
    bpy.context.collection.objects.link(ob)
    return ob


def select(objs):
    for o in bpy.context.scene.objects:
        o.select_set(False)
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]


def evaluated_verts(ob):
    ob_eval = ob.evaluated_get(bpy.context.evaluated_depsgraph_get())
    m = ob_eval.to_mesh()
    v = np.array([x.co[:] for x in m.vertices])
    ob_eval.to_mesh_clear()
    M = np.array(ob.matrix_world)  # new patches sit at their own centre (v0.89.1)
    return v @ M[:3, :3].T + M[:3, 3]


def nurbs_eval(net, orders, g):
    from spline_surface.core.nurbs import eval_surface
    return eval_surface(net, orders, g, g).reshape(-1, 3)


class _FakeLayout:
    """Records panel calls well enough to run a panel's draw code headless."""
    def __init__(self, log):
        self.log, self.alert = log, False

    def _child(self, *a, **k):
        return _FakeLayout(self.log)
    row = column = box = _child

    def label(self, text="", icon='NONE'):
        self.log.append(("label", text, icon))

    def prop(self, *a, **k):
        self.log.append(("prop", a[1]))

    def operator(self, idname, **k):
        self.log.append(("op", idname, k.get("icon")))
        return type("Props", (), {})()


def follow_map_checks(fol, ref):
    """Follow Map: links, arrows and panel list, with each follower state."""
    from spline_surface import followmap, live as live_mod
    ctx = bpy.context
    settings = ctx.scene.spline_surface
    settings.follow_scope = 'ALL'
    # an arc to a patch straight above its source (an Offset) bulges across the
    # view, so it never shrinks to a line seen from the side (v0.91.2)
    p0, p1, up = np.zeros(3), np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, 1.0])
    for view in ((0.0, 1.0, 0.0), (1.0, 0.0, 0.0), (0.6, 0.8, 0.0)):
        arc = followmap._arc(p0, p1, up, 0.25, np.array(view))
        bulge = arc[12] - 0.5 * (p0 + p1)
        assert abs(bulge @ np.array(view)) < 1e-9 and np.linalg.norm(bulge) > 0.1, (view, bulge)
    followmap.compute(ctx)
    draw = followmap._state["draw"]
    seam = [d for d in draw if len(d["heads"]) == 3]
    arcs = [d for d in draw if len(d["heads"]) == 1]
    assert seam and arcs, (len(seam), len(arcs))       # a Match seam and built-from arcs
    assert any(t.startswith("Match G2") for _, t, _ in followmap._state["labels"])
    rows, _ = followmap.list_rows(ctx)
    assert any(r["src"] == ref.name and r["dst"] == fol.name and r["kind"] == "match"
               for r in rows)
    # Group scope: only the selection's group; Selected: links touching the selection.
    for scope, picked in (('GROUP', fol), ('SELECTED', fol), ('SELECTED', ref)):
        settings.follow_scope = scope
        select([picked])
        rows, more = followmap.list_rows(ctx)
        assert {(r["src"], r["dst"]) for r in rows} == {(ref.name, fol.name)} and more == 0,             (scope, rows)
    settings.follow_scope = 'GROUP'
    select([fol])
    # States: failed, hand edited, missing source.
    live_mod.FAILED[fol.name] = "forced"
    followmap.compute(ctx)
    assert followmap._state["draw"][0]["color"] == followmap.COLORS["failed"]
    log = []
    settings.follow_list = True
    followmap.draw_list(_FakeLayout(log), ctx)
    assert ("label", "    forced", 'NONE') in log, log
    assert any(e[0] == "op" and e[1] == "spline_surface.follow_jump" for e in log)
    live_mod.FAILED.pop(fol.name)
    assert followmap.links([fol.name])[0]["state"] == "ok"
    # Panel draws (Group panel and the match box) run without errors.
    from spline_surface import ui
    log = []
    ui.SS_PT_group.draw(type("P", (), {"layout": _FakeLayout(log)})(), ctx)
    assert any(e[0] == "op" and e[1] == "spline_surface.follow_map" for e in log)
    # Toggle on/off and jump.
    assert bpy.ops.spline_surface.follow_map() == {'FINISHED'} and followmap.is_on()
    assert bpy.ops.spline_surface.follow_map() == {'FINISHED'} and not followmap.is_on()
    assert bpy.ops.spline_surface.follow_jump(a=ref.name, b=fol.name) == {'FINISHED'}
    assert ctx.view_layer.objects.active == fol
    settings.follow_scope = 'ALL'
    settings.follow_list = False
    select([fol])
    print("follow map: %d seam(s), %d arc(s)" % (len(seam), len(arcs)))


def split_keeps_links():
    """Split Patch: a Match Edge link on an edge that is not cut goes to the piece
    holding that edge and keeps following; one on a cut edge is reported."""
    from spline_surface import live as live_mod
    from spline_surface.bridge.write_surface import build_surface_data
    from spline_surface.core.continuity import find_shared_edge, grade, measure
    from spline_surface.core.extend import extend_net
    from spline_surface.recipe import META_KEY, raw_meta, store_meta
    ctx = bpy.context
    settings = ctx.scene.spline_surface
    xs, ys = np.meshgrid(np.linspace(0, 3, 4), np.linspace(-500, -497, 4), indexing="ij")
    A = np.stack([xs, ys, 0.3 * np.sin(xs) * np.cos(ys - ys.min())], -1)
    B, _ = extend_net(A, "V1", 1.5, "G1", degree=3)
    B = np.array(B)
    B[:, 1:, 2] += 0.3
    obs = []
    for name, net in (("SplitRef", A), ("SplitFollow", B)):
        cu = build_surface_data(name, net, settings.resolution)
        ob = bpy.data.objects.new(name, cu)
        ctx.collection.objects.link(ob)
        store_meta(ob, raw_meta(net, world_net(ob)[1]))
        obs.append(ob)
    ref, fol = obs
    select([fol, ref])
    ctx.view_layer.objects.active = fol
    assert bpy.ops.spline_surface.match_edge(continuity='G1') == {'FINISHED'}
    edge_t = json.loads(fol[META_KEY])["matches"][0]["edge_t"]
    keep = 'U' if edge_t[0] == 'U' else 'V'                 # this direction leaves edge_t whole
    before = {o.name for o in bpy.data.objects}
    select([fol])
    assert bpy.ops.spline_surface.split_patch(source=fol.name, direction=keep, t=0.5) == {'FINISHED'}
    piece = next(o for o in bpy.data.objects if o.name not in before)
    holder = fol if edge_t[1] == '0' else piece
    other = piece if holder is fol else fol
    assert [m["ref"] for m in json.loads(holder[META_KEY]).get("matches", [])] == [ref.name]
    # the other piece follows its sibling across the cut, so the two stay joined
    assert [m["ref"] for m in json.loads(other[META_KEY]).get("matches", [])] == [holder.name]

    def seam(ob):
        (P, o), (R, ro) = world_net(ob), world_net(ref)
        size = np.ptp(np.concatenate([P.reshape(-1, 3), R.reshape(-1, 3)]), 0).max()
        sh = find_shared_edge(P, R, 1e-3 * size, o, ro)
        return None if sh is None else grade(measure(P, R, *sh[:3], o, ro))
    ref.location.z = 0.4
    ctx.view_layer.update()
    res = live_mod.update_chain([ref.name], ctx)
    assert holder.name in res["ok"], res
    assert seam(holder) in ("G1", "G2"), seam(holder)
    assert other.name in res["ok"] + res["unchanged"], res
    (Ph, oh), (Po, oo) = world_net(holder), world_net(other)
    cut = find_shared_edge(Po, Ph, 1e-4, oo, oh)
    assert cut is not None and cut[3] < 1e-6, cut
    print("split keeps the match: %s follows %s" % (holder.name, ref.name))


def even_gap_follows():
    """Even Gap: the active panel's edge runs the target gap from its neighbour,
    level with it, and keeps doing so when the neighbour moves."""
    from spline_surface import live as live_mod
    from spline_surface.bridge.write_surface import build_surface_data
    from spline_surface.core.gap import edge_normals, measure_gap
    from spline_surface.recipe import META_KEY, edge_polyline, raw_meta, store_meta
    ctx = bpy.context
    settings = ctx.scene.spline_surface
    g = np.linspace(0, 1, 4)
    xs, ys = np.meshgrid(g, g, indexing="ij")
    door = np.stack([xs + 400, ys, 0.1 * np.sin(np.pi * xs)], -1)
    fender = door.copy()
    fender[..., 1] += 1.0 + 0.02 + 0.03 * xs            # 20-50 mm away, tapering
    fender[..., 2] += 0.004                             # and 4 mm proud
    obs = []
    for name, net in (("GapFender", fender), ("GapDoor", door)):
        cu = build_surface_data(name, net, settings.resolution)
        ob = bpy.data.objects.new(name, cu)
        ctx.collection.objects.link(ob)
        store_meta(ob, raw_meta(net, world_net(ob)[1]))
        obs.append(ob)
    ref, door_ob = obs

    def joint():
        (P, o), (R, ro) = world_net(door_ob), world_net(ref)
        m = measure_gap(edge_polyline(P, o, 'V1', 30), edge_polyline(R, ro, 'V0', 64),
                        edge_normals(P, o, 'V1', 30))
        return m["gap"], m["step"]

    select([door_ob, ref])
    ctx.view_layer.objects.active = door_ob
    assert bpy.ops.spline_surface.even_gap(target=0.01, flush=True) == {'FINISHED'}
    gap = json.loads(door_ob[META_KEY])["gap"]
    assert gap["ref"] == ref.name and gap["edge"] == 'V1' and gap["edge_ref"] == 'V0', gap
    gp, st = joint()
    assert np.abs(gp - 0.01).max() < 1.5e-3 and st.max() < 1.5e-3, (gp, st)
    assert live_mod.dependency_graph()[ref.name] >= {door_ob.name}
    ref.location.y = 0.01                                # the fender moves 10 mm further out
    ref.location.z = 0.005
    ctx.view_layer.update()
    res = live_mod.update_chain([ref.name], ctx)
    assert door_ob.name in res["ok"], res
    gp, st = joint()
    assert np.abs(gp - 0.01).max() < 1.5e-3 and st.max() < 1.5e-3, (gp, st)
    # v0.89.3: split across the gapped edge, the pieces come out as their
    # recipes make them: a rebuild right after moves nothing (it used to even
    # each shorter piece again, and what followed it moved with it)
    before = {o.name for o in bpy.data.objects}
    select([door_ob])
    assert bpy.ops.spline_surface.split_patch(source=door_ob.name, direction='U', t=0.5) \
        == {'FINISHED'}
    half = next(o for o in bpy.data.objects if o.name not in before)
    assert "gap" in json.loads(half[META_KEY]) and "gap" in json.loads(door_ob[META_KEY])
    nets = {o.name: world_net(o)[0] for o in (door_ob, half)}
    for o in (door_ob, half):
        assert live_mod.rebuild(o, ctx)[0] == "ok"
    moved = max(np.abs(world_net(o)[0] - nets[o.name]).max() for o in (door_ob, half))
    print("split across an even gap: a rebuild moves the pieces %.3g" % moved)
    assert moved < 1e-6, moved
    bpy.data.objects.remove(half)
    select([door_ob, ref])
    ctx.view_layer.objects.active = door_ob
    assert bpy.ops.spline_surface.even_gap(remove=True) == {'FINISHED'}
    assert "gap" not in json.loads(door_ob[META_KEY])
    print("even gap: %.4g-%.4g after the neighbour moved" % (gp.min(), gp.max()))


def match_links_far_move():
    """Match Edge keeps following a reference moved far beyond Gap Tolerance;
    links can be listed, changed and removed afterwards."""
    from spline_surface import live as live_mod
    from spline_surface.bridge.write_surface import build_surface_data
    from spline_surface.core.continuity import find_shared_edge, grade, measure
    from spline_surface.core.extend import extend_net
    from spline_surface.recipe import META_KEY, raw_meta, store_meta
    ctx = bpy.context
    settings = ctx.scene.spline_surface
    xs, ys = np.meshgrid(np.linspace(0, 3, 4), np.linspace(-300, -297, 4), indexing="ij")
    A = np.stack([xs, ys, 0.3 * np.sin(xs) * np.cos(ys - ys.min())], -1)
    B, _ = extend_net(A, "V1", 1.5, "G1", degree=3)
    B = np.array(B)
    B[:, 1:, 2] += 0.4                              # a kink at the seam
    obs = []
    for name, net in (("FarRef", A), ("FarFollow", B)):
        cu = build_surface_data(name, net, settings.resolution)
        ob = bpy.data.objects.new(name, cu)
        ctx.collection.objects.link(ob)
        store_meta(ob, raw_meta(net, world_net(ob)[1]))
        obs.append(ob)
    ref, fol = obs

    def seam():
        (Pf, of_), (Pr, or_) = world_net(fol), world_net(ref)
        size = np.ptp(np.concatenate([Pf.reshape(-1, 3), Pr.reshape(-1, 3)]), 0).max()
        sh = find_shared_edge(Pf, Pr, 1e-3 * size, of_, or_)
        assert sh is not None, "seam lost"
        return grade(measure(Pf, Pr, *sh[:3], of_, or_))

    select([fol, ref])
    ctx.view_layer.objects.active = fol
    assert bpy.ops.spline_surface.match_edge(continuity='G2') == {'FINISHED'}
    entry = json.loads(fol[META_KEY])["matches"][0]
    assert entry["spread"] is True and {"edge_t", "edge_r", "reversed"} <= set(entry), entry
    assert seam() == "G2"
    assert spline_surface.links.match_followers(ref.name) == [(fol.name, "G2")]
    # Far beyond Gap Tolerance (10% of the size): the match used to be lost here.
    for dz in (0.2, 1.0, 2.5):
        ref.location.z = dz
        ctx.view_layer.update()
        res = live_mod.update_chain([ref.name], ctx)
        assert fol.name in res["ok"], (dz, res)
        assert seam() == "G2", dz
    print("match follows a far move: G2 at dz=2.5")
    # Change the link afterwards: G1 without Spread.
    select([fol])
    assert bpy.ops.spline_surface.match_link_edit(ref=ref.name, continuity='G1',
                                                  spread=False) == {'FINISHED'}
    entry = json.loads(fol[META_KEY])["matches"][0]
    assert entry["continuity"] == "G1" and entry["spread"] is False
    assert seam() in ("G1", "G2")
    # Legacy link (no remembered edge pair): still works when close, and learns the pair.
    ref.location.z = 0.0
    ctx.view_layer.update()
    meta = json.loads(fol[META_KEY])
    meta["matches"] = [{"ref": ref.name, "continuity": "G2"}]
    fol[META_KEY] = json.dumps(meta)
    status, _ = live_mod.rebuild(fol, ctx, force=True)
    assert status == "ok"
    assert "edge_t" in json.loads(fol[META_KEY])["matches"][0]
    follow_map_checks(fol, ref)
    # Unlink: a free patch stays where it is and stops following.
    shape = world_net(fol)[0]
    assert bpy.ops.spline_surface.match_link_remove(ref=ref.name) == {'FINISHED'}
    meta = json.loads(fol[META_KEY])
    assert meta["method"] == "raw" and not meta.get("matches")
    assert np.allclose(world_net(fol)[0], shape)
    assert spline_surface.links.match_followers(ref.name) == []
    ref.location.z = 1.0
    ctx.view_layer.update()
    res = live_mod.update_chain([ref.name], ctx)
    assert fol.name not in res["ok"]
    assert np.allclose(world_net(fol)[0], shape)


def refine_keeps_following():
    """Refine and Add Row on a patch that follows something (a recipe, a Match
    Edge link) keep it following; a refined reference is still matched."""
    from spline_surface import live as live_mod
    from spline_surface.bridge.write_surface import build_surface_data
    from spline_surface.core.continuity import find_shared_edge, grade, measure
    from spline_surface.core.extend import extend_net
    from spline_surface.recipe import META_KEY, POINT_STEPS, hand_edited, raw_meta, store_meta
    ctx = bpy.context
    settings = ctx.scene.spline_surface

    def seam(fol, ref):
        (Pf, of_), (Pr, or_) = world_net(fol), world_net(ref)
        size = np.ptp(np.concatenate([Pf.reshape(-1, 3), Pr.reshape(-1, 3)]), 0).max()
        sh = find_shared_edge(Pf, Pr, 1e-3 * size, of_, or_)
        assert sh is not None, "seam lost"
        return grade(measure(Pf, Pr, *sh[:3], of_, or_))

    def moved(ob, dz, followers):
        ob.location.z += dz
        ctx.view_layer.update()
        res = live_mod.update_chain([ob.name], ctx)
        for f in followers:
            assert f.name in res["ok"], (f.name, res)

    # An Extend patch, refined: rebuilt from its source with the new points
    ctx.scene.cursor.location = (0, 2400, 0)
    assert bpy.ops.spline_surface.add_patch(shape='DOME', points_u=6, points_v=6) == {'FINISHED'}
    src = ctx.active_object
    assert bpy.ops.spline_surface.extend_edge(source=src.name, edge='V1', continuity='G2') \
        == {'FINISHED'}
    ext = ctx.active_object
    n0 = world_net(ext)[0].shape
    select([ext])
    assert bpy.ops.spline_surface.refine(direction='BOTH') == {'FINISHED'}
    meta = json.loads(ext[META_KEY])
    assert meta["method"] == "extend" and meta[POINT_STEPS] == [["refine", "BOTH"]], meta
    assert not hand_edited(ext, meta)
    n1 = world_net(ext)[0].shape
    assert n1[0] > n0[0] and n1[1] > n0[1], (n0, n1)
    before = world_net(ext)[0].copy()
    moved(src, 0.3, [ext])
    assert world_net(ext)[0].shape == n1 and np.abs(world_net(ext)[0] - before).max() > 0.05
    assert seam(ext, src) == 'G2'
    print("refined extend follows its source:", n0, "->", n1)

    # A Match Edge follower, refined, and its reference refined too
    xs, ys = np.meshgrid(np.linspace(0, 3, 4), np.linspace(2500, 2503, 4), indexing="ij")
    A = np.stack([xs, ys, 0.3 * np.sin(xs) * np.cos(ys - ys.min())], -1)
    B, _ = extend_net(A, "V1", 1.5, "G1", degree=3)
    B = np.array(B)
    B[:, 1:, 2] += 0.4
    obs = []
    for name, net in (("RefRef", A), ("RefFollow", B)):
        cu = build_surface_data(name, net, settings.resolution)
        ob = bpy.data.objects.new(name, cu)
        ctx.collection.objects.link(ob)
        store_meta(ob, raw_meta(net, world_net(ob)[1]))
        obs.append(ob)
    ref, fol = obs
    select([fol, ref])
    ctx.view_layer.objects.active = fol
    assert bpy.ops.spline_surface.match_edge(continuity='G2') == {'FINISHED'}
    select([fol])
    assert bpy.ops.spline_surface.refine(direction='BOTH') == {'FINISHED'}
    assert bpy.ops.spline_surface.insert_line(direction='V') == {'FINISHED'}
    meta = json.loads(fol[META_KEY])
    assert meta[POINT_STEPS] == [["refine", "BOTH"], ["row", "V"]], meta
    shape = world_net(fol)[0].shape
    moved(ref, 0.5, [fol])
    assert world_net(fol)[0].shape == shape and seam(fol, ref) == 'G2'
    select([ref])
    assert bpy.ops.spline_surface.refine(direction='U') == {'FINISHED'}
    moved(ref, -0.8, [fol])
    assert seam(fol, ref) == 'G2', seam(fol, ref)
    # Add Row on the reference along the seam (counts that do not nest)
    select([ref])
    assert bpy.ops.spline_surface.insert_line(direction='U') == {'FINISHED'}
    moved(ref, 0.3, [fol])
    assert seam(fol, ref) == 'G2', seam(fol, ref)
    print("refined Match Edge follower follows a refined reference:", shape,
          "->", world_net(fol)[0].shape)


def fillet_twice_radius():
    """v0.91.3: a fillet over patches filleted before (the first round replaced by a
    flat Bridge Edges chamfer, then both of its seams filleted) can change its
    radius. Rebuilding the earlier fillet inside the later one used to clear the
    later one's untrimmed nets: the chamfer read the trimmed patches, no longer met
    them, and the radius gizmo left steps between the pieces."""
    from spline_surface.bridge.write_surface import build_surface_data
    from spline_surface.core.continuity import find_shared_edge
    from spline_surface.filleting import set_fillet_radius
    from spline_surface.recipe import META_KEY, store_meta
    ctx = bpy.context
    g = np.linspace(0, 1, 6)
    U, V = g[:, None] + 0 * g, 0 * g[:, None] + g
    off = np.array([0.0, 0.0, 900.0])
    obs = {}
    for name, net in (("TwF", np.stack([U, V, 0 * U], -1)),        # floor, U1 is x = 1
                      ("TwW", np.stack([1 + 0 * U, V, U], -1))):   # wall, U0 is z = 0
        net = net + off
        cu = build_surface_data(name, net, 12, (6, 6))
        ob = bpy.data.objects.new(cu.name, cu)
        ctx.collection.objects.link(ob)
        store_meta(ob, {"method": "raw", "sources": [], "net": net.tolist(), "orders": [6, 6]})
        obs[name] = ob
    ctx.view_layer.update()
    F, W = obs["TwF"].name, obs["TwW"].name
    assert bpy.ops.spline_surface.fillet(seams=json.dumps([[F, "U1", W, "U0"]]), radius=0.3,
                                         continuity='G2', corners=False) == {'FINISHED'}
    for o in list(ctx.selected_objects):
        if json.loads(o[META_KEY])["method"] == "blend":
            bpy.data.objects.remove(o)
    assert bpy.ops.spline_surface.bridge_edges(source_a=F, edge_a='U1', source_b=W,
                                               edge_b='U0', continuity='G0') == {'FINISHED'}
    C = ctx.active_object.name
    ctx.view_layer.update()

    def seams_of(name):
        Pa, oa = world_net(bpy.data.objects[name])
        out = []
        for other in (F, W):
            Pb, ob = world_net(bpy.data.objects[other])
            sh = find_shared_edge(Pa, Pb, 1e-3, oa, ob)
            if sh is not None:
                out.append((other, sh[0], sh[1]))
        return out

    # the chamfer's two seams, picked as Fillet's own picker would: (patch, edge, chamfer, edge)
    picked = [[other, e_other, C, e_c] for other, e_c, e_other in seams_of(C)]
    assert len(picked) == 2, picked
    assert bpy.ops.spline_surface.fillet(seams=json.dumps(picked), radius=0.3, continuity='G2',
                                         corners=False) == {'FINISHED'}
    bridges = [o for o in ctx.selected_objects if json.loads(o[META_KEY])["method"] == "blend"]
    assert len(bridges) == 2
    fid = json.loads(bpy.data.objects[F][META_KEY])["fillet"]["id"]
    assert json.loads(bpy.data.objects[F][META_KEY])["base"]["method"] == "fillet_trim"
    ctx.view_layer.update()
    set_fillet_radius(ctx, fid, 0.2)
    ctx.view_layer.update()
    worst = 0.0
    for br in bridges:
        Pb, ob = world_net(br)
        for src in json.loads(br[META_KEY])["sources"]:
            Ps, os_ = world_net(bpy.data.objects[src])
            sh = find_shared_edge(Pb, Ps, 1e-2, ob, os_)
            assert sh is not None, (br.name, src)
            worst = max(worst, sh[3])
    print("fillet twice, radius 0.3 -> 0.2: bridges off their patches by %.2g" % worst)
    assert worst < 1e-6
    assert abs(json.loads(bpy.data.objects[C][META_KEY])["fillet"]["radius"] - 0.2) < 1e-12


def fill_cusp_cross_g2():
    """A hole with four cusps, between the G2 blends in the crotches of four
    crossing pipes (tests/cusp_cross.json, from test-14). Near a cusp the sides'
    rows are cut short so the thin wedge does not fold; cut short abruptly, the
    fill bent across its sides there and its curvature across the seams was up
    to 8 times the blends' near the tips (v0.94.10: the cut changes smoothly
    along the side). Checked from 10% to 90% along every seam, as the bench does."""
    from spline_surface.bridge.write_surface import build_surface_data
    from spline_surface.core.nurbs import eval_points
    from spline_surface.recipe import store_meta
    ctx = bpy.context
    data = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "cusp_cross.json")))
    names, blends = [], []
    for i, p in enumerate(data["patches"]):
        net = np.array(p["net"])
        cu = build_surface_data("CX%d" % i, net, 12, tuple(p["orders"]))
        ob = bpy.data.objects.new(cu.name, cu)
        ctx.collection.objects.link(ob)
        store_meta(ob, {"method": "raw", "sources": [], "net": net.tolist(), "orders": list(p["orders"])})
        names.append((ob.name, p["edge"]))
        blends.append(ob)
    ctx.view_layer.update()
    assert bpy.ops.spline_surface.fill_hole(picks=";".join("%s:%s" % n for n in names)) == {'FINISHED'}
    fill = ctx.selected_objects[0]
    Pf, of = world_net(fill)
    uv = {"U0": lambda t: (0 * t, t), "U1": lambda t: (0 * t + 1, t),
          "V0": lambda t: (t, 0 * t), "V1": lambda t: (t, 0 * t + 1)}

    def curv(P, o, u, v, d):
        Su, Sv = eval_points(P, o, u, v, 1, 0), eval_points(P, o, u, v, 0, 1)
        n = np.cross(Su, Sv)
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        L, M, N = [(eval_points(P, o, u, v, a, b) * n).sum(1) for a, b in ((2, 0), (1, 1), (0, 2))]
        out = []
        for i in range(len(u)):
            (x, y), *_ = np.linalg.lstsq(np.stack([Su[i], Sv[i]], 1), d[i], rcond=None)
            w = x * Su[i] + y * Sv[i]
            out.append((L[i] * x * x + 2 * M[i] * x * y + N[i] * y * y) / np.dot(w, w))
        return np.array(out), n
    t = np.linspace(0.1, 0.9, 17)
    dense = np.linspace(0.0, 1.0, 401)
    worst, seams = 0.0, 0
    for ef, f in uv.items():
        u, v = f(t)
        p = eval_points(Pf, of, u, v)
        for ob in blends:
            Pb, obr = world_net(ob)
            for eb, g in uv.items():
                ub, vb = g(dense)
                q = eval_points(Pb, obr, ub, vb)
                dist = np.linalg.norm(p[:, None] - q[None], axis=2)
                j = dist.argmin(1)
                if dist[np.arange(len(t)), j].max() > 1e-3:
                    continue
                seams += 1
                tang = eval_points(Pf, of, u, v, 1, 0) if ef[0] == "V" else eval_points(Pf, of, u, v, 0, 1)
                _, nf = curv(Pf, of, u, v, tang)
                across = np.cross(nf, tang)
                kf, _ = curv(Pf, of, u, v, across)
                kb, nb = curv(Pb, obr, ub[j], vb[j], across)
                kb = kb * np.sign((nf * nb).sum(1))
                worst = max(worst, float((np.abs(kf - kb) / np.maximum(np.abs(kb), 0.5)).max()))
    print("cusp cross: %d seams, worst curvature mismatch %.2f" % (seams, worst))
    assert seams == 4 and worst < 3.0, (seams, worst)     # 7.2 before
    for o in [fill] + blends:
        bpy.data.objects.remove(o)


def to_mesh_cusped_fill():
    """v0.92.1: To Mesh of a Fill Hole in a hole with cusps (tests/cusp_hole.json:
    three tubes' crotch blends) has no edge with three or more faces and no face
    turned the wrong way. The far side of the thin wedge used to be stitched in
    (51 crowded edges and holes beside them on test-08)."""
    import bmesh
    from spline_surface.bridge.write_surface import build_surface_data
    from spline_surface.recipe import store_meta
    ctx = bpy.context
    data = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "cusp_hole.json")))
    off = np.array([0.0, 0.0, -900.0])
    names = []
    for i, p in enumerate(data["patches"]):
        net = np.array(p["net"]) + off
        cu = build_surface_data("Cusp%d" % i, net, 12, tuple(p["orders"]))
        ob = bpy.data.objects.new(cu.name, cu)
        ctx.collection.objects.link(ob)
        store_meta(ob, {"method": "raw", "sources": [], "net": net.tolist(), "orders": list(p["orders"])})
        names.append((ob.name, p["edge"]))
    ctx.view_layer.update()
    for o in ctx.scene.objects:
        o.select_set(False)
    assert bpy.ops.spline_surface.fill_hole(picks=";".join("%s:%s" % n for n in names)) == {'FINISHED'}
    fills = list(ctx.selected_objects)
    for o in ctx.scene.objects:
        o.select_set(o in fills or o.name in [n for n, _ in names])
    ctx.view_layer.objects.active = fills[0]
    assert bpy.ops.spline_surface.to_mesh() == {'FINISHED'}
    bm = bmesh.new()
    bm.from_mesh(ctx.active_object.data)
    crowded = sum(len(e.link_faces) > 2 for e in bm.edges)
    wrong = 0
    for e in bm.edges:
        if len(e.link_faces) == 2:
            a, b = (next(lp for lp in f.loops if lp.edge == e) for f in e.link_faces)
            wrong += a.vert == b.vert
    print("to mesh cusped fill: %d faces, crowded edges %d, wrong-way %d" % (len(bm.faces), crowded, wrong))
    bm.free()
    assert crowded == 0 and wrong == 0
    for o in fills + [bpy.data.objects[n] for n, _ in names] + [ctx.active_object]:
        bpy.data.objects.remove(o)


def bridge_via_curves():
    """v0.93: Bridge Edges through via curves. Two pipe ends at a right angle,
    each split into halves, bridged half by half through half-ring curves:
    G2 at both pipe ends, the halves share their sides, the recipe keeps the
    curves, and moving a curve rebuilds both bridges through it."""
    from spline_surface import live as live_mod
    from spline_surface.bridge.write_surface import build_surface_data
    from spline_surface.core.continuity import find_shared_edge, grade, measure
    from spline_surface.recipe import META_KEY, raw_meta, store_meta
    ctx = bpy.context
    settings = ctx.scene.spline_surface
    R, r, off = 3.0, 1.0, np.array([0, 2100.0, 0])

    def frame(th):
        t = np.array([np.sin(th), 0, np.cos(th)])
        return off + [R - R * np.cos(th), 0, R * np.sin(th)], t, np.cross([0, 1.0, 0], t)

    def tube(name, th, a0, a1, back):
        c, t, nr = frame(th)
        net = np.array([[c + back * t * h + r * (np.cos(a) * nr + np.sin(a) * np.array([0, 1.0, 0]))
                         for a in np.radians(np.linspace(a0, a1, 7))]
                        for h in np.linspace(-1.5, 0, 4)]).transpose(1, 0, 2)
        cu = build_surface_data(name, net, settings.resolution, (4, 4))
        ob = bpy.data.objects.new(name, cu)
        ctx.collection.objects.link(ob)
        store_meta(ob, raw_meta(net, world_net(ob)[1]))
        return ob

    def ring(name, th, a0, a1):
        c, t, nr = frame(th)
        cu = bpy.data.curves.new(name, 'CURVE')
        cu.dimensions = '3D'
        sp = cu.splines.new('POLY')
        ang = np.radians(np.linspace(a0, a1, 33))
        sp.points.add(len(ang) - 1)
        for p, a in zip(sp.points, ang):
            p.co = (*(c + r * (np.cos(a) * nr + np.sin(a) * np.array([0, 1.0, 0]))), 1.0)
        ob = bpy.data.objects.new(name, cu)
        ctx.collection.objects.link(ob)
        return ob

    bridges, curves = [], []
    for i, (a0, a1) in enumerate(((0, 180), (180, 360))):
        A = tube("ViaTubeA%d" % i, 0, a0, a1, 1.0)
        B = tube("ViaTubeB%d" % i, np.pi / 2, a0, a1, -1.0)
        C = ring("ViaRing%d" % i, np.radians(45), a0, a1)
        curves.append(C)
        assert bpy.ops.spline_surface.bridge_edges(
            source_a=A.name, edge_a='V1', source_b=B.name, edge_b='V1', continuity='G2',
            vias=C.name) == {'FINISHED'}
        br = ctx.active_object
        meta = json.loads(br[META_KEY])
        assert meta["vias"] == [C.name], meta
        assert live_mod.dependency_graph()[C.name] >= {br.name}
        nb, ob_ = world_net(br)
        for src in (A, B):
            ns, os_ = world_net(src)
            sh = find_shared_edge(ns, nb, 1e-4, os_, ob_)
            m = measure(ns, nb, sh[0], sh[1], sh[2], os_, ob_)
            assert grade(m) == 'G2', (src.name, m)
        bridges.append(br)

    def side_gap():
        (P, p), (Q, q) = world_net(bridges[0]), world_net(bridges[1])
        sh = find_shared_edge(P, Q, 0.05, p, q)
        assert sh is not None
        return sh[3]

    def through(br, C):
        P, o = world_net(br)
        g = np.linspace(0, 1, 300)
        S = nurbs_eval(P, o, g)
        pts = np.array([C.matrix_world @ p.co.xyz for p in C.data.splines[0].points])
        return np.linalg.norm(pts[:, None] - S[None], axis=2).min(axis=1).max()

    assert side_gap() < 1e-5, side_gap()
    assert max(through(b, c) for b, c in zip(bridges, curves)) < 0.02
    before = [world_net(b)[0].copy() for b in bridges]
    for C in curves:                                   # pull the bend's middle outwards
        C.location = (-0.3, 0, 0.3)
    ctx.view_layer.update()
    res = live_mod.update_chain([c.name for c in curves], ctx)
    assert all(b.name in res["ok"] for b in bridges), res
    moved = max(np.abs(world_net(b)[0] - n0).max() for b, n0 in zip(bridges, before))
    assert moved > 0.1, moved
    assert side_gap() < 1e-5 and max(through(b, c) for b, c in zip(bridges, curves)) < 0.02
    assert bpy.ops.spline_surface.regenerate() == {'FINISHED'}
    # a via that is not a curve is refused
    try:
        refused = bpy.ops.spline_surface.bridge_edges(
            source_a="ViaTubeA0", edge_a='V1', source_b="ViaTubeB0", edge_b='V1',
            vias="ViaTubeA1") == {'CANCELLED'}
    except RuntimeError:                               # the error report raises headless
        refused = True
    assert refused
    print("bridge through via curves: side gap %.2g, moved %.3g after the curves moved"
          % (side_gap(), moved))


def insert_via_curve():
    """v0.94: Insert Via Curve on the two halves of a pipe bridge. The click
    on one half puts a curve on both at the same place; the bridges keep their
    shape exactly; moving, scaling and editing the curves reshapes both, still
    G2 at the tubes and closed between the halves."""
    from spline_surface import live as live_mod
    from spline_surface.bridge.write_surface import build_surface_data
    from spline_surface.core.continuity import find_shared_edge, grade, measure
    from spline_surface.recipe import META_KEY, raw_meta, store_meta
    ctx = bpy.context
    settings = ctx.scene.spline_surface
    R, r, off = 3.0, 1.0, np.array([0, 2200.0, 0])

    def tube(name, th, a0, a1, back):
        t = np.array([np.sin(th), 0, np.cos(th)])
        c, nr = off + [R - R * np.cos(th), 0, R * np.sin(th)], np.cross([0, 1.0, 0], t)
        net = np.array([[c + back * t * h + r * (np.cos(a) * nr + np.sin(a) * np.array([0, 1.0, 0]))
                         for a in np.radians(np.linspace(a0, a1, 7))]
                        for h in np.linspace(-1.5, 0, 4)]).transpose(1, 0, 2)
        cu = build_surface_data(name, net, settings.resolution, (4, 4))
        ob = bpy.data.objects.new(name, cu)
        ctx.collection.objects.link(ob)
        store_meta(ob, raw_meta(net, world_net(ob)[1]))
        return ob

    tubes, bridges = [], []
    for i, (a0, a1) in enumerate(((0, 180), (180, 360))):
        A = tube("InsTubeA%d" % i, 0, a0, a1, 1.0)
        B = tube("InsTubeB%d" % i, np.pi / 2, a0, a1, -1.0)
        assert bpy.ops.spline_surface.bridge_edges(
            source_a=A.name, edge_a='V1', source_b=B.name, edge_b='V1', continuity='G2',
            flip=False) == {'FINISHED'}
        tubes.append((A, B))
        bridges.append(ctx.active_object)
    g = np.linspace(0, 1, 40)
    before = [nurbs_eval(*world_net(b), g) for b in bridges]
    assert bpy.ops.spline_surface.insert_via_curve(source=bridges[0].name, t=0.5) == {'FINISHED'}
    curves = list(ctx.selected_objects)
    assert len(curves) == 2 and all(c.type == 'CURVE' for c in curves), curves
    for b, s0 in zip(bridges, before):
        meta = json.loads(b[META_KEY])
        assert len(meta["vias"]) == 1 and abs(meta["via_at"][0] - 0.5) < 1e-9, meta
        # nothing moved (but Blender's single floats, 2200 from the origin: ~2e-4)
        assert np.abs(nurbs_eval(*world_net(b), g) - s0).max() < 3e-4
    # the same place again: refused (one curve per place)
    try:
        again = bpy.ops.spline_surface.insert_via_curve(source=bridges[0].name, t=0.5)
    except RuntimeError:
        again = {'CANCELLED'}
    assert again == {'CANCELLED'}

    def check(tag):
        (P, p), (Q, q) = world_net(bridges[0]), world_net(bridges[1])
        sh = find_shared_edge(P, Q, 0.05, p, q)
        assert sh is not None and sh[3] < 1e-5, (tag, sh)
        for b, (A, B) in zip(bridges, tubes):
            nb, ob_ = world_net(b)
            for src in (A, B):
                ns, os_ = world_net(src)
                s2 = find_shared_edge(ns, nb, 1e-4, os_, ob_)
                m = measure(ns, nb, s2[0], s2[1], s2[2], os_, ob_)
                assert grade(m) == 'G2', (tag, m)
            meta = json.loads(b[META_KEY])
            via = bpy.data.objects[meta["vias"][0]]
            sp = via.data.splines[0]
            from spline_surface.core.nurbs import eval_curve, eval_surface
            pts = np.array([via.matrix_world @ pt.co.xyz for pt in sp.points])
            C = eval_curve(pts, sp.order_u, g)              # the curve is the bridge's own
            S = eval_surface(nb, ob_, g, [meta["via_at"][0]])[:, 0]   # iso-line there
            d = min(np.abs(C - S).max(), np.abs(C[::-1] - S).max())
            assert d < 3e-4, (tag, d)
        return sh[3]

    for c in curves:                          # out towards the outside of the bend, a bit larger
        c.location.x -= 0.4
        c.location.z += 0.4
        c.scale = (1.15, 1.15, 1.15)
    ctx.view_layer.update()
    res = live_mod.update_chain([c.name for c in curves], ctx)
    assert all(b.name in res["ok"] for b in bridges), res
    moved = max(np.abs(nurbs_eval(*world_net(b), g) - s0).max() for b, s0 in zip(bridges, before))
    assert moved > 0.2, moved
    gap = check("moved")
    for c in curves:                          # a control point edited (both ends kept: the
        c.data.splines[0].points[2].co.x += 0.2   # halves still meet)
    ctx.view_layer.update()
    res = live_mod.update_chain([c.name for c in curves], ctx)
    assert all(b.name in res["ok"] for b in bridges), res
    check("edited")
    select(bridges)                           # (the new curves were left selected)
    assert bpy.ops.spline_surface.regenerate() == {'FINISHED'}
    check("regenerated")

    # v0.94.1: one curve deleted - both halves go back to the plain bridge (the
    # other half's curve at the same place goes too, so the side stays closed)
    name0, name1 = curves[0].name, curves[1].name
    bpy.data.objects.remove(curves[0])
    rebuilt = live_mod.drop_vias({name0}, ctx)
    assert {b.name for b in bridges} <= set(rebuilt), rebuilt
    assert name1 not in bpy.data.objects
    for b, s0 in zip(bridges, before):
        meta = json.loads(b[META_KEY])
        assert "vias" not in meta and "via_at" not in meta, meta
        assert np.abs(nurbs_eval(*world_net(b), g) - s0).max() < 3e-4
    (P, p), (Q, q) = world_net(bridges[0]), world_net(bridges[1])
    assert find_shared_edge(P, Q, 0.05, p, q)[3] < 1e-5
    # with Live Update off nothing drops it on delete: Regenerate does (it failed before)
    assert bpy.ops.spline_surface.insert_via_curve(source=bridges[0].name, t=0.3) == {'FINISHED'}
    for c in list(ctx.selected_objects):
        bpy.data.objects.remove(c)
    select(bridges)
    assert bpy.ops.spline_surface.regenerate_all() == {'FINISHED'}
    for b, s0 in zip(bridges, before):
        assert "vias" not in json.loads(b[META_KEY])
        assert np.abs(nurbs_eval(*world_net(b), g) - s0).max() < 3e-4
    print("insert via curve: kept the shape, then moved %.3g, side gap %.2g" % (moved, gap))


def deferred_rebuilds():
    """Live Update's depsgraph handler only moves control points: a patch whose
    point count changes is rebuilt later by run_deferred() (a datablock made in
    the handler is missing from undo memory; undoing then emptied the patch)."""
    from spline_surface import live as live_mod
    from spline_surface.bridge.write_surface import build_surface_data
    from spline_surface.core.offset import offset_net
    from spline_surface.recipe import raw_meta, replace_net, store_meta
    ctx = bpy.context
    settings = ctx.scene.spline_surface

    def grid(n):
        g = np.stack(np.meshgrid(np.linspace(0, 2, n), np.linspace(400, 402, 4),
                                 indexing="ij"), -1)
        return np.concatenate([g[..., :2], 0.2 * np.sin(g[..., :1])], -1)
    A = grid(4)
    # A same-size surface exists: its data is copied, and every point overwritten.
    cu = build_surface_data("Tpl", A, 12)
    assert (cu.splines[0].point_count_u, cu.splines[0].point_count_v) == (4, 4)
    assert np.allclose(read_surface_net(cu), A) and not cu.materials
    bpy.data.curves.remove(cu)
    src = bpy.data.objects.new("DefSrc", build_surface_data("DefSrc", A, 12))
    ctx.collection.objects.link(src)
    store_meta(src, raw_meta(A, world_net(src)[1]))
    dep = bpy.data.objects.new("DefDep", build_surface_data("DefDep", A, 12))
    ctx.collection.objects.link(dep)
    store_meta(dep, {"method": "offset", "sources": [src.name], "distance": 0.1, "refine": 2})
    assert live_mod.rebuild(dep, ctx)[0] == "ok"
    data_before = dep.data
    shape_before = world_net(dep)[0].shape
    big = grid(6)
    replace_net(src, big, settings, (4, 4))
    store_meta(src, raw_meta(big, (4, 4)))
    want = offset_net(big, (4, 4), 0.1, 2)[0].shape
    assert want != shape_before
    res = live_mod.update_chain([src.name], ctx, allow_new_data=False)
    assert res["deferred"] == [dep.name], res
    assert dep.data == data_before and world_net(dep)[0].shape == shape_before
    live_mod._defer(res["deferred"])
    res = live_mod.run_deferred(ctx)
    assert dep.name in res["ok"], res
    assert world_net(dep)[0].shape == want
    assert live_mod.run_deferred(ctx) is None              # queue drained
    print("deferred rebuild OK")

def duplicate_edges_to_coons():
    """Duplicate Edge as Curve: the four borders of a patch, copied out as curves
    (one call, the Shift-click list), feed Coons and give back the same outline."""
    from spline_surface.bridge.write_surface import build_surface_data
    from spline_surface.core.split import iso_line
    from spline_surface.recipe import raw_meta, store_meta
    ctx = bpy.context
    xs, ys = np.meshgrid(np.linspace(0, 3, 4), np.linspace(600, 602, 4), indexing="ij")
    net = np.stack([xs, ys, 0.3 * np.sin(xs) + 0.2 * np.cos(ys - 600)], -1)
    src = bpy.data.objects.new("DupSrc", build_surface_data("DupSrc", net, 12))
    ctx.collection.objects.link(src)
    store_meta(src, raw_meta(net, world_net(src)[1]))
    before = {o.name for o in bpy.data.objects}
    edges = [["DupSrc", "U", 0.0], ["DupSrc", "U", 1.0], ["DupSrc", "V", 0.0], ["DupSrc", "V", 1.0]]
    assert bpy.ops.spline_surface.duplicate_edge_curve(edges=json.dumps(edges)) == {'FINISHED'}
    made = [o for o in bpy.data.objects if o.name not in before]
    assert len(made) == 4 and all(o.type == 'CURVE' for o in made), [o.name for o in made]
    assert world_net(src)[0].shape == net.shape            # the patch itself is untouched
    select(made)
    assert bpy.ops.spline_surface.coons() == {'FINISHED'}
    coons = ctx.active_object
    assert coons.type == 'SURFACE' and coons is not src
    P, po = world_net(src)
    C, co = world_net(coons)
    # Coons re-spaces its boundaries, so compare shapes: every point of each original
    # border lies on some border of the Coons patch.
    rim = np.concatenate([iso_line(C, co, d, t, samples=4000) for d in "UV" for t in (0.0, 1.0)])
    worst = max(float(np.linalg.norm(rim - p, axis=1).min())
                for d in "UV" for t in (0.0, 1.0) for p in iso_line(P, po, d, t, samples=40))
    assert worst < 2e-3, worst                 # the spacing of the dense line (3 / 4000)
    print("duplicate edge -> coons OK, outline off by %.3g" % worst)


def _curve_shape_off(before, ob, idx=0):
    """Largest distance of spline idx's shape from the chain `before` (A, L, R, cyclic)."""
    from spline_surface.core.curvepoint import nearest, point_at, segments
    from spline_surface.curveediting import read_spline
    A, L, R, cyc = read_spline(ob, idx)
    m = segments(len(A), cyc)
    pts = point_at(A, L, R, np.linspace(0, m, 30 * m + 1), cyc)
    return max(nearest(*before[:3], p, before[3])[1] for p in pts)


def curve_points_keep_shape():
    """Curve Points / Slide / Dissolve: points change, the curve stays."""
    from spline_surface.core.curvepoint import insert_point
    from spline_surface.curveediting import read_spline, write_spline
    ctx = bpy.context
    ob = bezier_curve("CP", [(0, 700, 0), (2, 701, 0.5), (4, 700.5, -0.3), (6, 702, 0.2)])
    for k, b in enumerate(ob.data.splines[0].bezier_points):
        b.tilt = 0.1 * k
    sp2 = ob.data.splines.new('BEZIER')                    # a second spline, left alone
    sp2.bezier_points.add(1)
    sp2.bezier_points[0].co, sp2.bezier_points[1].co = (0, 705, 0), (3, 705, 0)
    ob.location = (1.0, 0.0, 0.5)                          # world vs local must not matter
    ctx.view_layer.update()
    second = [tuple(b.co) for b in ob.data.splines[1].bezier_points]
    before = read_spline(ob, 0)
    size = float(np.ptp(before[0], 0).max())
    # insert: exact, AUTO handles turned ALIGNED so Blender does not recompute them
    A, L, R, i = insert_point(*before[:3], 1.4, before[3])
    write_spline(ob, 0, A, L, R, inserted=i)
    ctx.view_layer.update()
    pts = ob.data.splines[0].bezier_points
    assert len(pts) == 5 and len(ob.data.splines) == 2
    assert [tuple(b.co) for b in ob.data.splines[1].bezier_points] == second
    assert all(b.handle_left_type in {'ALIGNED', 'FREE'} for b in pts)
    assert abs(pts[2].tilt - 0.15) < 1e-6, pts[2].tilt         # halfway between its neighbours
    assert _curve_shape_off(before, ob) < 1e-5 * size
    # edit mode: dissolve the inserted point, slide another
    select([ob])
    ctx.view_layer.objects.active = ob
    bpy.ops.object.mode_set(mode='EDIT')
    for k, b in enumerate(ob.data.splines[0].bezier_points):
        b.select_control_point = b.select_left_handle = b.select_right_handle = (k == 2)
    for b in ob.data.splines[1].bezier_points:
        b.select_control_point = b.select_left_handle = b.select_right_handle = False
    assert bpy.ops.spline_surface.dissolve_curve_points() == {'FINISHED'}
    assert len(ob.data.splines[0].bezier_points) == 4
    assert _curve_shape_off(before, ob) < 1e-4 * size          # it was one cubic before the insert
    for k, b in enumerate(ob.data.splines[0].bezier_points):
        b.select_control_point = (k == 1)
    p1 = np.array(ob.matrix_world @ ob.data.splines[0].bezier_points[1].co)
    assert bpy.ops.spline_surface.slide_curve_points(distance=0.6) == {'FINISHED'}
    p2 = np.array(ob.matrix_world @ ob.data.splines[0].bezier_points[1].co)
    assert 0.4 < np.linalg.norm(p2 - p1) < 0.61, np.linalg.norm(p2 - p1)   # along the curve, not across
    assert _curve_shape_off(before, ob) < 5e-3 * size
    bpy.ops.object.mode_set(mode='OBJECT')
    assert len(ob.data.splines[0].bezier_points) == 4 and len(ob.data.splines) == 2
    assert _curve_shape_off(before, ob) < 5e-3 * size
    print("curve points OK")


def _pieces_cover(before, obs):
    """Largest distance of the pieces' shapes from the chain `before`, and of the
    chain from the pieces (both ways: nothing lost, nothing added)."""
    from spline_surface.core.curvepoint import nearest, point_at, segments
    from spline_surface.curveediting import read_spline
    chains = [read_spline(o, 0) for o in obs]
    off = max(_curve_shape_off(before, o) for o in obs)
    A, L, R, cyc = before
    m = segments(len(A), cyc)
    back = max(min(nearest(*c[:3], p, c[3])[1] for c in chains)
               for p in point_at(A, L, R, np.linspace(0, m, 30 * m + 1), cyc))
    return max(off, back)


def split_curve_points():
    """Split Points (edit mode): the curve falls into separate curve objects at the
    selected points, its shape untouched; patches made from it are frozen."""
    from spline_surface.curveediting import read_spline
    from spline_surface.recipe import META_KEY, world_net
    ctx = bpy.context

    def edit_select(ob, picks, spline=0):
        select([ob])
        bpy.ops.object.mode_set(mode='EDIT')
        for i, sp in enumerate(ob.data.splines):
            for k, b in enumerate(sp.bezier_points):
                b.select_control_point = b.select_left_handle = b.select_right_handle = (
                    i == spline and k in picks)

    # an open curve cut at two points: three objects, the same curve
    ob = bezier_curve("SC", [(0, 900, 0), (2, 901, 0.5), (4, 900.5, -0.3), (6, 902, 0.2),
                             (8, 901, 0)])
    ob.location = (1.0, 0.0, 0.5)
    mat = bpy.data.materials.new("SCmat")
    ob.data.materials.append(mat)
    ob.data.bevel_depth = 0.01
    ctx.view_layer.update()
    before = read_spline(ob, 0)
    size = float(np.ptp(before[0], 0).max())
    names = {o.name for o in bpy.data.objects}
    edit_select(ob, {1, 3})
    assert bpy.ops.spline_surface.split_curve_points() == {'FINISHED'}
    assert ctx.mode == 'EDIT_CURVE'                       # stays in edit mode
    bpy.ops.object.mode_set(mode='OBJECT')
    new = [o for o in bpy.data.objects if o.name not in names]
    assert len(new) == 2 and all(o.type == 'CURVE' for o in new), [o.name for o in new]
    pieces = [ob] + sorted(new, key=lambda o: o.name)
    assert [len(o.data.splines[0].bezier_points) for o in pieces] == [2, 3, 2]
    assert _pieces_cover(before, pieces) < 1e-5 * size, _pieces_cover(before, pieces)
    # and exactly: the pieces carry the very same points and handles
    got = [read_spline(o, 0) for o in pieces]
    for k, run in enumerate(([0, 1], [1, 2, 3], [3, 4])):
        for j in range(3):
            assert np.array_equal(got[k][j], before[j][run]), (k, j, got[k][j] - before[j][run])
    for o in new:                                         # a copy of the original object
        assert o.data.materials[0] is mat and abs(o.data.bevel_depth - 0.01) < 1e-9
        assert np.allclose(np.array(o.matrix_world), np.array(ob.matrix_world))
        assert set(o.users_collection) == set(ob.users_collection)
    # the cut point is the end of one piece and the start of the next, exactly
    assert np.array_equal(read_spline(ob, 0)[0][-1], read_spline(pieces[1], 0)[0][0])

    # only an end selected: nothing to cut
    names = {o.name for o in bpy.data.objects}
    edit_select(ob, {0})
    assert bpy.ops.spline_surface.split_curve_points() == {'CANCELLED'}
    bpy.ops.object.mode_set(mode='OBJECT')
    assert {o.name for o in bpy.data.objects} == names

    # a closed curve cut at one point: it opens there, no new object
    ring = bezier_curve("SR", [(3 * np.cos(a), 910 + 3 * np.sin(a), 0.0)
                               for a in np.linspace(0, 2 * np.pi, 6, endpoint=False)])
    ring.data.splines[0].use_cyclic_u = True
    ctx.view_layer.update()
    rb = read_spline(ring, 0)
    names = {o.name for o in bpy.data.objects}
    edit_select(ring, {2})
    assert bpy.ops.spline_surface.split_curve_points() == {'FINISHED'}
    bpy.ops.object.mode_set(mode='OBJECT')
    assert {o.name for o in bpy.data.objects} == names
    sp = ring.data.splines[0]
    assert not sp.use_cyclic_u and len(sp.bezier_points) == 7
    assert np.allclose(read_spline(ring, 0)[0][0], rb[0][2])
    assert _pieces_cover(rb, [ring]) < 1e-5 * 6.0

    # a curve a Coons patch was made from: the patch is frozen, its shape kept
    loop = [bezier_curve("SQ0", [(0, 920, 0), (1, 920, 0.3), (2, 920, 0)]),
            bezier_curve("SQ1", [(2, 920, 0), (2, 921, 0.2), (2, 922, 0)]),
            bezier_curve("SQ2", [(2, 922, 0), (1, 922, -0.2), (0, 922, 0)]),
            bezier_curve("SQ3", [(0, 922, 0), (0, 921, 0.1), (0, 920, 0)])]
    ctx.view_layer.update()
    select(loop)
    assert bpy.ops.spline_surface.coons() == {'FINISHED'}
    coons = ctx.active_object
    net0 = world_net(coons)[0].copy()
    assert json.loads(coons[META_KEY])["method"] == "coons"
    edit_select(loop[0], {1})
    assert bpy.ops.spline_surface.split_curve_points() == {'FINISHED'}
    bpy.ops.object.mode_set(mode='OBJECT')
    meta = json.loads(coons[META_KEY])
    assert meta["method"] == "raw", meta["method"]          # frozen: reads no curve now
    ctx.view_layer.update()
    assert np.abs(world_net(coons)[0] - net0).max() < 1e-9
    assert len(loop[0].data.splines[0].bezier_points) == 2
    print("split curve points ok")


def fill_pipe_cross():
    """Four pipes crossing (test-11, v0.94.4): each pipe in an upper and a lower
    half, half of them facing the other way, with crotch curves between the
    pipes. The upper and the lower fill share the crotch curves: they meet G1
    along them (they folded there, 88 deg), and the star's centre is not
    twisted by the halves facing different ways."""
    from spline_surface.bridge.write_surface import build_surface_data, new_patch_object
    from spline_surface.core.bezier import bernstein
    from spline_surface.matching import measure_seams
    from spline_surface.recipe import META_KEY, raw_meta, store_meta
    t = np.linspace(0, 1, 15)
    pinv = np.linalg.pinv(bernstein(5, t))
    base = (0.0, 0.0, 0.0)
    halves = {True: [], False: []}
    flips = {(0, True), (1, True), (2, False), (3, False)}
    for q in range(4):
        c, s_ = np.cos(q * np.pi / 2), np.sin(q * np.pi / 2)
        for top in (True, False):
            a = (t if top else 1 + t) * np.pi
            lat, z = np.cos(a), np.sin(a)
            along = 2.0 + 4.0 * t
            A, L = along[None, :] + 0 * lat[:, None], lat[:, None] + 0 * along[None, :]
            Z = z[:, None] + 0 * along[None, :]
            X, Y = c * A - s_ * L, s_ * A + c * L
            net = np.stack([pinv @ C @ pinv.T for C in (X + base[0], Y + base[1], Z + base[2])], -1)
            # the fit misses the half circle's ends by about 2e-4: pin them, so the
            # upper and lower halves (and the crotch curves) meet exactly there
            for row, k_ in ((0, 0), (-1, -1)):
                net[row] = np.stack([pinv @ C[k_] for C in (X + base[0], Y + base[1], Z + base[2])], -1)
            if (q, top) in flips:
                net = net[::-1]
            name = "PX%d%s" % (q, "t" if top else "b")
            cu = build_surface_data(name, net, 12, (6, 6), origin='centre')
            ob = new_patch_object(name, cu)
            bpy.context.collection.objects.link(ob)
            store_meta(ob, raw_meta(net, (6, 6)))
            halves[top].append(ob)
    crotch = []
    for q in range(4):
        c, s_ = np.cos(q * np.pi / 2), np.sin(q * np.pi / 2)
        rot = lambda x, y: (c * x - s_ * y, s_ * x + c * y, 0.0)   # local: float32 points
        cu = bpy.data.curves.new("PXc%d" % q, 'CURVE')
        cu.dimensions = '3D'
        sp = cu.splines.new('NURBS')
        sp.points.add(2)
        for p_, (x, y), w in zip(sp.points, ((2, 1), (1, 1), (1, 2)), (1.0, 0.5 ** 0.5, 1.0)):
            p_.co = rot(x, y) + (w,)
        sp.order_u, sp.use_endpoint_u = 3, True
        ob = bpy.data.objects.new(cu.name, cu)
        ob.location = base
        bpy.context.collection.objects.link(ob)
        crotch.append(ob)
    fills = {}
    for top in (True, False):
        picks = ["%s:V0" % o.name for o in halves[top]] + ["%s:CURVE" % o.name for o in crotch]
        assert bpy.ops.spline_surface.fill_hole(picks=";".join(picks), continuity='G2')             == {'FINISHED'}
        fills[top] = list(bpy.context.selected_objects)
        assert len(fills[top]) == 8, len(fills[top])
        assert json.loads(fills[top][0][META_KEY])["curve_planes"] is True
    nets = {o.name: world_net(o) for o in halves[True] + halves[False] + fills[True] + fills[False]}
    rows = measure_seams(nets, bpy.context.scene.spline_surface)
    up = {o.name for o in fills[True]}
    down = {o.name for o in fills[False]}
    across = [r_ for r_ in rows if (r_["a"] in up and r_["b"] in down) or (r_["a"] in down and r_["b"] in up)]
    print("pipe cross, along the crotch curves:", [(r_["grade"], round(r_["angle"], 3)) for r_ in across])
    # the pipes' own halves meet at 0.23 deg here (a quintic is no exact circle) and
    # the crotch planes follow them (88 deg before v0.94.4); the corner zones added
    # up to 0.9 deg until the rows there reach as far as the crotch runs (v0.94.9)
    assert len(across) == 8 and all(r_["gap"] < 1e-6 and r_["angle"] < 0.35 for r_ in across), across
    worst = max(r_["angle"] for r_ in rows)
    print("pipe cross, worst seam angle:", round(worst, 3))
    assert worst < 0.5, [r_ for r_ in rows if r_["angle"] >= 0.5]
    # no wrinkle inside the quads: where the rows carrying the pipes' slope met the
    # blend behind them, the mean curvature rippled in a line along the pipe's edge
    # (test-12, v0.94.5): its Laplacian on a 41 x 41 grid peaked at about 2.2
    from spline_surface.core.nurbs import eval_points
    m = 41
    g = np.linspace(0.0, 1.0, m)
    a_, b_ = [x.ravel() for x in np.meshgrid(g, g, indexing='ij')]
    ripple = 0.0
    for o in fills[True] + fills[False]:
        P, orders = world_net(o)
        Su, Sv = eval_points(P, orders, a_, b_, 1, 0), eval_points(P, orders, a_, b_, 0, 1)
        nrm = np.cross(Su, Sv)
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
        E_, F_, G_ = (Su * Su).sum(1), (Su * Sv).sum(1), (Sv * Sv).sum(1)
        L_, M_, N_ = [(eval_points(P, orders, a_, b_, du, dv) * nrm).sum(1)
                      for du, dv in ((2, 0), (1, 1), (0, 2))]
        H = ((E_ * N_ - 2 * F_ * M_ + G_ * L_) / (2 * (E_ * G_ - F_ * F_))).reshape(m, m)
        lap = H[2:, 1:-1] + H[:-2, 1:-1] + H[1:-1, 2:] + H[1:-1, :-2] - 4 * H[1:-1, 1:-1]
        ripple = max(ripple, float(np.abs(lap).max()))
    print("pipe cross, curvature ripple:", round(ripple, 3))
    assert ripple < 2.0, ripple   # 0.79 (8.5 before)
    tops = [world_net(o)[0][..., 2].max() - base[2] for o in fills[True]]
    assert max(tops) < 1.1, tops      # the centre stays near the pipes' tops
    # To Mesh (test-13, v0.94.6): each pipe end carries two corner quads, one on each
    # half. The fills face like the pipes (half of which are turned over here), and
    # the end gets twice the quads' count, so the seam welds as plain quads. Before,
    # the fills kept their own facing, the seam's faces turned against each other
    # (a dark line) and it was stitched with thin triangles.
    import bmesh
    from spline_surface.tomesh import weld_mesh
    me, _ = weld_mesh("PXmesh", halves[True] + halves[False] + fills[True] + fills[False], 48)
    bm = bmesh.new()
    bm.from_mesh(me)
    wrong = 0
    for e in bm.edges:
        if len(e.link_faces) == 2:
            l1, l2 = (next(lp for lp in f.loops if lp.edge == e) for f in e.link_faces)
            wrong += l1.vert == l2.vert
    tris = sum(len(f.verts) == 3 for f in bm.faces)
    print("pipe cross, To Mesh: wrong-way edges %d, triangles %d" % (wrong, tris))
    assert wrong == 0 and tris == 0, (wrong, tris)
    bm.free()
    bpy.data.meshes.remove(me)
    for o in fills[True] + fills[False] + halves[True] + halves[False] + crotch:
        bpy.data.objects.remove(o)


def _strip_hole(poly, f, prefix):
    """Strip patches (one per side, 0.6 wide) around a polygonal hole (2D corners,
    counter-clockwise) cut out of the surface z = f(x, y). Returns (strips, picks)."""
    from spline_surface.bridge.write_surface import build_surface_data, new_patch_object
    from spline_surface.core.bezier import bernstein
    from spline_surface.recipe import raw_meta, store_meta
    t = np.linspace(0, 1, 15)
    pinv = np.linalg.pinv(bernstein(5, t))
    strips, picks = [], []
    for k in range(len(poly)):
        a, b = np.array(poly[k]), np.array(poly[(k + 1) % len(poly)])
        d = (b - a) / np.linalg.norm(b - a)
        out = np.array([d[1], -d[0]])
        S, W = np.meshgrid(t, t, indexing="ij")
        X = a[0] + S * (b - a)[0] + 0.6 * W * out[0]
        Y = a[1] + S * (b - a)[1] + 0.6 * W * out[1]
        net = np.stack([pinv @ C @ pinv.T for C in (X, Y, f(X, Y))], -1)
        cu = build_surface_data("%s%d" % (prefix, k), net, 12, (6, 6), origin='centre')
        ob = new_patch_object(cu.name, cu)
        bpy.context.collection.objects.link(ob)
        store_meta(ob, raw_meta(net, (6, 6)))
        strips.append(ob)
        picks.append("%s:V0" % ob.name)     # rows run along the side: V0 is the side itself
    return strips, picks


def _off_surface(fills, f):
    """Largest |z - f(x, y)| over the fill's patches, and the steepest normal (deg off z)."""
    from spline_surface.core.nurbs import eval_points
    g = np.linspace(0.0, 1.0, 21)
    a_, b_ = [x.ravel() for x in np.meshgrid(g, g, indexing='ij')]
    off, steep = 0.0, 0.0
    for o in fills:
        P, orders = world_net(o)
        p = eval_points(P, orders, a_, b_)
        off = max(off, float(np.abs(p[:, 2] - f(p[:, 0], p[:, 1])).max()))
        n = np.cross(eval_points(P, orders, a_, b_, 1, 0), eval_points(P, orders, a_, b_, 0, 1))
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        steep = max(steep, float(np.degrees(np.arccos(np.clip(np.abs(n[:, 2]), 0, 1)).max())))
    return off, steep


def fill_pipe_cross_gaps():
    """The pipe cross again, but only the pipes' end edges picked (v0.95.0):
    Fill Hole makes the crotch curves itself (close_gaps), leaving each pipe end
    along the pipe's seam line, so the upper and the lower fill (picked apart)
    find the same curves and meet along them; moving a pipe rebuilds the fills
    and their crotch curves with it (Live Update), since they are part of the
    fills' recipes and not objects of their own."""
    from spline_surface.bridge.write_surface import build_surface_data, new_patch_object
    from spline_surface.core.bezier import bernstein
    from spline_surface.matching import measure_seams
    from spline_surface.recipe import META_KEY, raw_meta, store_meta
    settings = bpy.context.scene.spline_surface
    live_was = settings.live_update
    settings.live_update = True
    t = np.linspace(0, 1, 15)
    pinv = np.linalg.pinv(bernstein(5, t))
    halves = {True: [], False: []}
    for q in range(4):
        c, s_ = np.cos(q * np.pi / 2), np.sin(q * np.pi / 2)
        for top in (True, False):
            a = (t if top else 1 + t) * np.pi
            lat, z = np.cos(a), np.sin(a)
            along = 2.0 + 4.0 * t
            A, L = along[None, :] + 0 * lat[:, None], lat[:, None] + 0 * along[None, :]
            Z = z[:, None] + 0 * along[None, :]
            X, Y = c * A - s_ * L, s_ * A + c * L
            net = np.stack([pinv @ C @ pinv.T for C in (X, Y, Z)], -1)
            for row, k_ in ((0, 0), (-1, -1)):
                net[row] = np.stack([pinv @ C[k_] for C in (X, Y, Z)], -1)
            if (q % 2 == 1) == top:
                net = net[::-1]
            name = "PG%d%s" % (q, "t" if top else "b")
            cu = build_surface_data(name, net, 12, (6, 6), origin='centre')
            ob = new_patch_object(name, cu)
            bpy.context.collection.objects.link(ob)
            store_meta(ob, raw_meta(net, (6, 6)))
            halves[top].append(ob)
    fills = {}
    for top in (True, False):
        before = set(bpy.data.objects.keys())
        assert bpy.ops.spline_surface.fill_hole(
            picks=";".join("%s:V0" % o.name for o in halves[top])) == {'FINISHED'}
        fills[top] = [bpy.data.objects[k] for k in set(bpy.data.objects.keys()) - before]
        assert len(fills[top]) == 8, len(fills[top])
        assert json.loads(fills[top][0][META_KEY])["close_gaps"] is True
        assert json.loads(fills[top][0][META_KEY])["any_order"] is True
    # v0.95.7: picked in another order, the same fill
    before = set(bpy.data.objects.keys())
    shuffled = [halves[True][i] for i in (2, 0, 3, 1)]
    assert bpy.ops.spline_surface.fill_hole(
        picks=";".join("%s:V0" % o.name for o in shuffled)) == {'FINISHED'}
    again = [bpy.data.objects[k] for k in set(bpy.data.objects.keys()) - before]

    def pts(obs):
        return np.array(sorted(map(tuple, np.round(np.concatenate(
            [world_net(o)[0].reshape(-1, 3) for o in obs]), 6))))
    moved = np.abs(pts(again) - pts(fills[True])).max()
    print("pipe cross picked in another order: points moved %.1e" % moved)
    assert moved < 1e-5, moved
    for o in again:
        bpy.data.objects.remove(o)
    up, down = {o.name for o in fills[True]}, {o.name for o in fills[False]}

    def seams():
        nets = {o.name: world_net(o) for o in halves[True] + halves[False] + fills[True] + fills[False]}
        rows = measure_seams(nets, settings)
        across = [r_ for r_ in rows if (r_["a"] in up and r_["b"] in down) or (r_["a"] in down and r_["b"] in up)]
        outer = [r_ for r_ in rows if (r_["a"] in up | down) != (r_["b"] in up | down)]
        return across, outer, max(r_["angle"] for r_ in rows)
    across, outer, worst = seams()
    print("pipe cross from the ends: %d crotch seams (gap %.1e, %.3f deg), %d pipe seams, worst %.3f deg"
          % (len(across), max(r_["gap"] for r_ in across), max(r_["angle"] for r_ in across),
             len(outer), worst))
    assert len(across) == 8 and all(r_["gap"] < 1e-5 and r_["angle"] < 0.35 for r_ in across), across
    assert len(outer) == 16 and worst < 0.5, (len(outer), worst)
    # no ridge along the spokes (v0.95.1): across a spoke the curvature runs
    # smoothly from 30% in up to it; fairing over plain differences bent the rows
    # next to it and left a band 3% to 8% in (the bench's band: 13.6, now 3.4)
    from spline_surface.core.nurbs import eval_points

    def kcross(P, o, u, v):
        Su, Sv = eval_points(P, o, [u], [v], 1, 0)[0], eval_points(P, o, [u], [v], 0, 1)[0]
        n = np.cross(Su, Sv)
        n /= np.linalg.norm(n)
        d = np.cross(n, Sv)
        L_, M_, N_ = [float(eval_points(P, o, [u], [v], a, b)[0] @ n) for a, b in ((2, 0), (1, 1), (0, 2))]
        (x, y), *_ = np.linalg.lstsq(np.stack([Su, Sv], 1), d, rcond=None)
        w = x * Su + y * Sv
        return (L_ * x * x + 2 * M_ * x * y + N_ * y * y) / np.dot(w, w)
    band = 0.0
    for o in fills[True]:
        P, o_ = world_net(o)
        for t_ in (0.3, 0.5, 0.7):
            k0, k30 = kcross(P, o_, 1.0, t_), kcross(P, o_, 0.7, t_)
            for s_ in (0.03, 0.05, 0.08):
                band = max(band, abs(kcross(P, o_, 1.0 - s_, t_) - (k0 + (k30 - k0) * s_ / 0.3)))
    print("pipe cross from the ends: ridge beside the spokes %.3f" % band)
    assert band < 0.7, band       # 0.45 (0.80 in 0.95.1, 3.5 before)
    # v0.95.3: new fills' corner quads have at least 17 points a side (G2 to the pipes almost
    # exact); a recipe from before keeps building 13, so its shape does not change
    from spline_surface.rebuild import compute_from_meta
    meta = json.loads(fills[True][0][META_KEY])
    shape = world_net(fills[True][0])[0].shape[:2]
    print("pipe cross from the ends: corner quad %s points" % (shape,))
    assert meta["fine"] is True and min(shape) >= 17, shape
    # v0.95.8: drawn with fewer points per control point (12 per point made 63,000
    # vertices a patch, re-made on every move)
    sp = fills[True][0].data.splines[0]
    print("pipe cross from the ends: preview resolution %d x %d" % (sp.resolution_u, sp.resolution_v))
    from spline_surface.bridge.write_surface import preview_resolution
    full = settings.resolution
    assert (sp.resolution_u, sp.resolution_v) == (preview_resolution(sp.point_count_u, full),
                                                  preview_resolution(sp.point_count_v, full))
    assert sp.resolution_u * sp.point_count_u <= full * 6 + sp.point_count_u, (sp.resolution_u, full)
    # a fill saved before 0.95.8 (full resolution both ways) is lowered when the
    # file is opened, and still follows: the resolution is not in its fingerprint
    from spline_surface import live as live_mod
    from spline_surface.recipe import META_KEY as _MK, hand_edited
    ob = fills[True][0]
    sp.resolution_u = sp.resolution_v = full
    other = fills[True][1].data.splines[0]      # set some other way: left alone
    other.resolution_u, other.resolution_v = full, full - 1
    assert live_mod.lower_previews(bpy.context.scene) >= 1
    assert (sp.resolution_u, sp.resolution_v) == (preview_resolution(sp.point_count_u, full),
                                                  preview_resolution(sp.point_count_v, full))
    assert (other.resolution_u, other.resolution_v) == (full, full - 1)
    assert live_mod.lower_previews(bpy.context.scene) == 0
    assert not hand_edited(ob, json.loads(ob[_MK]))
    old = dict(meta)
    old.pop("fine")
    assert compute_from_meta(old, bpy.context)[0].shape[:2] == (13, 13)
    for o in halves[True] + halves[False]:
        if o.name.startswith("PG0"):
            o.location.x += 0.5          # pull the +x pipe out: its crotches stretch
    bpy.context.view_layer.update()
    across, outer, worst = seams()
    print("after moving a pipe: %d crotch seams (gap %.1e), %d pipe seams (gap %.1e)"
          % (len(across), max(r_["gap"] for r_ in across), len(outer), max(r_["gap"] for r_ in outer)))
    assert len(across) == 8 and len(outer) == 16 and max(r_["gap"] for r_ in outer) < 1e-5
    # v0.95.17: all eight end edges picked at once: Fill Hole sees four tube ends
    # and fills front and back (here top and bottom) itself, cutting each end
    # towards its neighbours (core.tubes)
    for o in fills[True] + fills[False]:
        bpy.data.objects.remove(o)
    before = set(bpy.data.objects.keys())
    assert bpy.ops.spline_surface.fill_hole(
        picks=";".join("%s:V0" % o.name for o in halves[True] + halves[False])) == {'FINISHED'}
    both = [bpy.data.objects[k] for k in set(bpy.data.objects.keys()) - before]
    metas = [json.loads(o[META_KEY]) for o in both]
    assert sorted(m["half"] for m in metas) == [0] * 8 + [1] * 8, len(both)
    fills = {True: [o for o, m in zip(both, metas) if m["half"] == 0],
             False: [o for o, m in zip(both, metas) if m["half"] == 1]}
    up, down = {o.name for o in fills[True]}, {o.name for o in fills[False]}
    across, outer, worst = seams()
    print("pipe cross, all ends at once: %d crotch seams (gap %.1e, %.3f deg), %d pipe seams, "
          "worst %.3f deg" % (len(across), max(r_["gap"] for r_ in across),
                              max(r_["angle"] for r_ in across), len(outer), worst))
    assert len(across) == 8 and all(r_["gap"] < 1e-5 and r_["angle"] < 0.35 for r_ in across), across
    assert len(outer) == 16 and worst < 0.5, (len(outer), worst)
    for o in halves[True] + halves[False]:
        if o.name.startswith("PG0"):
            o.location.x -= 0.5          # and they follow the pipe (Live Update)
    bpy.context.view_layer.update()
    across, outer, worst = seams()
    assert len(across) == 8 and len(outer) == 16 and max(r_["gap"] for r_ in outer) < 1e-5
    assert all(r_["gap"] < 1e-5 for r_ in across)
    for o in fills[True] + fills[False] + halves[True] + halves[False]:
        bpy.data.objects.remove(o)
    settings.live_update = live_was


def fill_tube_branch():
    """A trunk splitting into two and into three (test-18, test-17; v0.95.17):
    every tube in halves, the trunk split left/right, so its seam lines face
    the branches' plane. Picking all the ends fills front and back at once,
    cut towards the neighbours: folded up to 89 deg when the halves were
    picked as they lie, now every seam within a few degrees."""
    from spline_surface.bridge.write_surface import build_surface_data, new_patch_object
    from spline_surface.core.bezier import bernstein
    from spline_surface.matching import measure_seams
    from spline_surface.recipe import META_KEY, raw_meta, store_meta
    t = np.linspace(0, 1, 15)
    pinv = np.linalg.pinv(bernstein(5, t))
    base = np.array([0.0, 0.0, 3000.0])

    def tube(name, start, axis, phase, length=3.0, r=1.0):
        axis = np.asarray(axis, float) / np.linalg.norm(axis)
        e1 = np.cross(axis, [0.0, 1.0, 0.0] if abs(axis[1]) < 0.9 else [1.0, 0.0, 0.0])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(axis, e1)
        obs = []
        for h in (0, 1):
            a = phase + (t + h) * np.pi
            ring = r * (np.cos(a)[:, None] * e1 + np.sin(a)[:, None] * e2)
            pts = base + np.asarray(start)[None, None] + ring[:, None]                 + (length * t)[None, :, None] * axis[None, None]
            net = np.stack([pinv @ pts[..., c] @ pinv.T for c in range(3)], -1)
            for row in (0, -1):          # the seam lines exact, so the halves meet
                net[row] = np.stack([pinv @ pts[row, :, c] for c in range(3)], -1)
            cu = build_surface_data(name + str(h), net, 12, (6, 6), origin='centre')
            ob = new_patch_object(cu.name, cu)
            bpy.context.collection.objects.link(ob)
            store_meta(ob, raw_meta(net, (6, 6)))
            obs.append(ob)
        return obs
    settings = bpy.context.scene.spline_surface
    for branches in (((-1.0, 0.0, 1.0), (1.0, 0.0, 1.0)),
                     ((-1.0, 0.6, 1.0), (1.0, 0.6, 1.0), (0.0, -1.0, 1.0))):
        trunk = tube("TB", (0.0, 0.0, -3.0), (0, 0, -1), 0.0)       # V0 at z = -3, halves left/right
        tubes = [trunk]
        for i, d in enumerate(branches):
            d = np.array(d) / np.linalg.norm(d)
            tubes.append(tube("BR%d" % i, d * 2.2 + np.array([0, 0, -0.4]), d, np.pi / 2))
        picks = [o.name + ":V0" for tb in tubes for o in tb]
        before = set(bpy.data.objects.keys())
        assert bpy.ops.spline_surface.fill_hole(picks=";".join(picks)) == {'FINISHED'}
        made = [bpy.data.objects[k] for k in set(bpy.data.objects.keys()) - before]
        halves = sorted(json.loads(o[META_KEY])["half"] for o in made)
        assert halves.count(0) == halves.count(1) == 2 * len(tubes), halves
        nets = {o.name: world_net(o) for tb in tubes for o in tb}
        nets.update({o.name: world_net(o) for o in made})
        fm = {o.name for o in made}
        rows = [r_ for r_ in measure_seams(nets, settings)
                if r_["grade"] != "open" and (r_["a"] in fm or r_["b"] in fm)]
        worst = max(min(r_["angle"], 180 - r_["angle"]) for r_ in rows)
        gap = max(r_["gap"] for r_ in rows)
        print("tube branch into %d: %d fills, %d seams, worst %.2f deg, gap %.1e"
              % (len(branches), len(made), len(rows), worst, gap))
        assert worst < 3.0 and gap < 1e-4, (worst, gap)   # (3000 from the origin: float32)
        for o in made + [o for tb in tubes for o in tb]:
            bpy.data.objects.remove(o)


def flange_recipe_of(ob):
    from spline_surface.filleting import flange_recipe
    return flange_recipe(json.loads(ob[spline_surface.operators.META_KEY]))


def flange_outside_faces():
    """An Outside flange wall is set off from its patch, so it never shared an edge to
    be turned by: it could face against the patch (back-face red in test-22). Now
    every wall faces like its patch, and Flip Normals turns a wall that its rounded
    fold is built from (before, it was left as it was), the fold keeping its shape."""
    from spline_surface import orienting
    from spline_surface.core.continuity import find_shared_edge, grade, measure
    from spline_surface.core.nurbs import eval_points
    st = bpy.context.scene.spline_surface
    bpy.context.scene.cursor.location = (0, 4200, 0)
    bpy.ops.spline_surface.add_patch(shape='DOME')
    plate = bpy.context.active_object
    walls = []
    for e in ('U0', 'U1', 'V0', 'V1'):
        before = set(bpy.data.objects.keys())
        assert bpy.ops.spline_surface.flange(source=plate.name, edge=e, length=0.3, angle=90.0,
                                             radius=0.1, outside=True) == {'FINISHED'}
        walls += [bpy.data.objects[k] for k in set(bpy.data.objects.keys()) - before
                  if json.loads(bpy.data.objects[k][spline_surface.operators.META_KEY])['method'] == 'flange']
    turned = []
    orig = orienting.turn_over
    orienting.turn_over = lambda ob, s: turned.append(ob.name)
    try:
        for w, e in zip(walls, ('U0', 'U1', 'V0', 'V1')):
            orienting.face_across(w, 'V0', plate, e, st)
    finally:
        orienting.turn_over = orig
    flipped = [w.name for w in walls if json.loads(w[spline_surface.operators.META_KEY]).get("normal_flip")]
    print("outside walls turned on making:", flipped, "facing against the patch now:", turned)
    assert not turned and flipped, (turned, flipped)
    g = np.linspace(0, 1, 9)
    a, b = [x.ravel() for x in np.meshgrid(g, g, indexing="ij")]
    wall = walls[0]
    fold = [o for o in bpy.data.objects if o.name.startswith(plate.name) and o.name.endswith("_blend")
            and wall.name in json.loads(o[spline_surface.operators.META_KEY])["sources"]][0]
    P, o = world_net(fold)
    fold_before, fold_facing = eval_points(P, o, a, b), orienting.facing(P)
    wall_facing = orienting.facing(world_net(wall)[0])
    select([wall])
    assert bpy.ops.spline_surface.flip_normals() == {'FINISHED'}
    P, o = world_net(fold)
    moved = np.linalg.norm(eval_points(P, o, a, b)[:, None] - fold_before[None], axis=2).min(1).max()
    print("wall flipped:", np.dot(orienting.facing(world_net(wall)[0]), wall_facing) < 0, "fold moved", moved)
    assert np.dot(orienting.facing(world_net(wall)[0]), wall_facing) < 0
    assert moved < 1e-9 and np.dot(orienting.facing(P), fold_facing) > 0
    nw, ow = world_net(wall)
    sh = find_shared_edge(P, nw, 1e-4, o, ow)
    assert sh is not None and grade(measure(P, nw, *sh[:3], o, ow)) in ('G1', 'G2')


def fill_tube_slanted_arm():
    """Fill Hole on a Y whose arms both lie to one side of the other arm's
    end, one arm's end cut slanting past the crotch (test-21, v0.95.19).
    It was refused ("two tubes lie the same way"); its front half picked by
    hand folded 90 deg, the tube end cut off by a concave split measured at
    a corner where the half ring runs out of the plane; and the crotch curve
    left that arm back over its own tube, the two halves 0.06 apart."""
    from spline_surface.bridge.write_surface import build_surface_data, new_patch_object
    from spline_surface.core.bezier import bernstein
    from spline_surface.matching import measure_seams
    from spline_surface.recipe import raw_meta, store_meta
    t = np.linspace(0, 1, 15)
    pinv = np.linalg.pinv(bernstein(5, t))
    base = np.array([0.0, 3800.0, 0.0])

    def tube(name, centre, u, axis):
        obs = []
        for h in (0, 1):
            a = (t + h) * np.pi
            ring = np.asarray(centre) + np.cos(a)[:, None] * np.asarray(u) \
                + np.sin(a)[:, None] * np.array([0.0, 1.0, 0.0])
            pts = base + ring[:, None] - (3.0 * t)[None, :, None] * np.asarray(axis)[None, None]
            net = np.stack([pinv @ pts[..., c] @ pinv.T for c in range(3)], -1)
            for row in (0, -1):
                net[row] = np.stack([pinv @ pts[row, :, c] for c in range(3)], -1)
            cu = build_surface_data(name + str(h), net, 12, (6, 6), origin='centre')
            ob = new_patch_object(cu.name, cu)
            bpy.context.collection.objects.link(ob)
            store_meta(ob, raw_meta(net, (6, 6)))
            obs.append(ob)
        return obs
    tubes = [tube("SlA", (0, 0, -3.35), (1, 0, 0), (0, 0, -1.0)),
             tube("SlB", (-9.31, 0, -7.86), (-1.34, 0, -0.6), (0.41, 0, -0.91)),
             tube("SlC", (-5.67, 0, -12.19), (1, 0, 0), (0, 0, 1.0))]
    picks = ";".join("%s:V0" % o.name for pair in tubes for o in pair)
    before = set(bpy.data.objects.keys())
    assert bpy.ops.spline_surface.fill_hole(picks=picks, continuity='G2') == {'FINISHED'}
    made = [bpy.data.objects[k] for k in set(bpy.data.objects.keys()) - before]
    names = {o.name for o in made}
    nets = {o.name: world_net(o) for pair in tubes for o in pair}
    nets.update({o.name: world_net(o) for o in made})
    rows = [r for r in measure_seams(nets, bpy.context.scene.spline_surface)
            if r["a"] in names or r["b"] in names]
    worst = max(min(r["angle"], 180 - r["angle"]) for r in rows)
    print("tube fill, slanted arm: %d patches, %d seams, worst %.2f deg, open %d"
          % (len(made), len(rows), worst, sum(r["grade"] == 'open' for r in rows)))
    assert all(r["grade"] != 'open' for r in rows), [r for r in rows if r["grade"] == 'open']
    assert worst < 2.0, worst
    # the front half alone, picked by hand: no fold either
    for o in made:
        bpy.data.objects.remove(o)
    before = set(bpy.data.objects.keys())
    assert bpy.ops.spline_surface.fill_hole(
        picks=";".join("%s:V0" % pair[0].name for pair in tubes), continuity='G2') == {'FINISHED'}
    made = [bpy.data.objects[k] for k in set(bpy.data.objects.keys()) - before]
    names = {o.name for o in made}
    nets = {o.name: world_net(o) for pair in tubes for o in pair}
    nets.update({o.name: world_net(o) for o in made})
    worst = max(min(r["angle"], 180 - r["angle"])
                for r in measure_seams(nets, bpy.context.scene.spline_surface)
                if r["a"] in names or r["b"] in names)
    print("half of it picked by hand: %d patches, worst %.2f deg" % (len(made), worst))
    assert worst < 2.0, worst
    for o in made + [o for pair in tubes for o in pair]:
        bpy.data.objects.remove(o)


def bridge_round_bends():
    """Bridge Edges between two pipe ends at a bend (v0.95.18, test-20): each
    row across reaches as far as a circular arc needs, so the outside of the
    bend is round. With one reach for all rows it came out nearly straight,
    bent sharply next to both pipes, and a U-turn collapsed flat; Fill Hole
    across the same ends was rounder. Still G2 to both pipes, and the two
    halves' bridges share their side curves."""
    from spline_surface.bridge.write_surface import build_surface_data, new_patch_object
    from spline_surface.core.bezier import bernstein
    from spline_surface.core.nurbs import eval_points
    from spline_surface.matching import measure_seams
    from spline_surface.recipe import META_KEY, raw_meta, store_meta
    t = np.linspace(0, 1, 15)
    pinv = np.linalg.pinv(bernstein(5, t))
    base = np.array([0.0, 3400.0, 0.0])

    def tube(name, start, axis):
        axis = np.asarray(axis, float)
        side = np.cross(axis, [0.0, 0.0, 1.0])
        obs = []
        for h in (0, 1):
            a = (t + h) * np.pi
            ring = np.cos(a)[:, None] * side + np.sin(a)[:, None] * np.array([0.0, 0.0, 1.0])
            pts = base + np.asarray(start)[None, None] + ring[:, None] \
                + (3.0 * t)[None, :, None] * axis[None, None]
            net = np.stack([pinv @ pts[..., c] @ pinv.T for c in range(3)], -1)
            for row in (0, -1):
                net[row] = np.stack([pinv @ pts[row, :, c] for c in range(3)], -1)
            cu = build_surface_data(name + str(h), net, 12, (6, 6), origin='centre')
            ob = new_patch_object(cu.name, cu)
            bpy.context.collection.objects.link(ob)
            store_meta(ob, raw_meta(net, (6, 6)))
            obs.append(ob)
        return obs
    settings = bpy.context.scene.spline_surface
    for label, b_start, b_axis, limit in (("90 deg", (3.0, 3.0, 0.0), (1, 0, 0), 1.6),
                                          ("U-turn", (4.0, 0.0, 0.0), (0, -1, 0), 1.6)):
        A = tube("RB", (0.0, 0.0, 0.0), (0, -1, 0))          # V0 at y = 0, the pipe runs to -y
        B = tube("RC", b_start, b_axis)
        bridges = []
        for h in (0, 1):
            other = min(B, key=lambda o: np.linalg.norm(world_net(o)[0][:, 0].mean(0)
                                                        - world_net(A[h])[0][:, 0].mean(0)))
            assert bpy.ops.spline_surface.bridge_edges(
                source_a=A[h].name, edge_a='V0', source_b=other.name, edge_b='V0',
                continuity='G2') == {'FINISHED'}
            bridges.append(bpy.context.active_object)
            assert json.loads(bridges[-1][META_KEY])["reach"] == 'arc'
        nets = {o.name: world_net(o) for o in A + B + bridges}
        names = {b.name for b in bridges}
        rows = [r_ for r_ in measure_seams(nets, settings) if r_["a"] in names or r_["b"] in names]
        # to the pipes G2; between the two halves' bridges only the gap counts
        # (the test pipes' own halves meet 0.2 deg off, so do their bridges)
        pipe = [r_ for r_ in rows if not (r_["a"] in names and r_["b"] in names)]
        worst = max(min(r_["angle"], 180 - r_["angle"]) for r_ in pipe)
        gap = max(r_["gap"] for r_ in rows)
        # the bend's rails (the bridges' sides in the floor, z = 0): G2 to the
        # straight pipes, so their curvature rises from 0 and falls back, and it
        # peaks inside, at most 1.6 times the circle's through their
        # ends (a U-turn: two humps, at a quarter and three quarters). The old
        # reach left the outside flat in the middle (peaks next to
        # the pipes) and the inside pinched (2.5 times the circle)
        peaks = []
        for b in bridges:
            P, o = world_net(b)
            g = np.linspace(0.0, 1.0, 201)
            for u in (0.0, 1.0):
                pts = eval_points(P, o, 0 * g + u, g)
                if np.abs(pts[:, 2]).max() > 1e-3:
                    continue
                d1, d2 = (eval_points(P, o, 0 * g + u, g, 0, 1),
                          eval_points(P, o, 0 * g + u, g, 0, 2))
                kappa = np.linalg.norm(np.cross(d1, d2), axis=1) / np.linalg.norm(d1, axis=1) ** 3
                t0, t1 = d1[0] / np.linalg.norm(d1[0]), d1[-1] / np.linalg.norm(d1[-1])
                turn = np.arccos(np.clip(t0 @ t1, -1, 1))
                radius = np.linalg.norm(pts[-1] - pts[0]) / (2 * np.sin(turn / 2))
                peaks.append((round(float(kappa.max() * radius), 2), round(float(g[kappa.argmax()]), 2)))
        print("bridge %s: pipe seams worst %.3f deg, gap %.1e, rails' peak curvature "
              "(x circle, where) %s" % (label, worst, gap, peaks))
        assert worst < 0.1 and gap < 1e-4, (worst, gap)
        assert len(peaks) == 4 and all(k < limit and 0.2 < at < 0.8 for k, at in peaks), peaks
        for o in A + B + bridges:
            bpy.data.objects.remove(o)


def fill_concave_l():
    """An L-shaped hole (a concave corner) cut out of a cylinder, one strip patch
    on each side (v0.94.7; the bench's cylinder_l_shape). Filled around one
    centre it folded over at the concave corner (normals 89 deg off); now it is
    cut from that corner, corner to corner, into two four-sided halves that lie on
    the cylinder and meet along the cut."""
    from spline_surface.matching import measure_seams
    f = lambda x, y: -0.3 * x * x
    poly = [(-0.8, -0.8), (0.8, -0.8), (0.8, -0.1), (-0.1, -0.1), (-0.1, 0.8), (-0.8, 0.8)]
    strips, picks = _strip_hole(poly, f, "LS")
    assert bpy.ops.spline_surface.fill_hole(picks=";".join(picks)) == {'FINISHED'}
    fills = list(bpy.context.selected_objects)
    assert len(fills) == 2, len(fills)
    # every point faces the cylinder's way (the fold turned some over); the
    # cylinder's normal stays within 45 deg of z here
    off, turned = _off_surface(fills, f)
    rows = measure_seams({o.name: world_net(o) for o in strips + fills}, bpy.context.scene.spline_surface)
    worst = max(r_["angle"] for r_ in rows if "_fill" in r_["a"] or "_fill" in r_["b"])
    print("concave L: off the cylinder %.4f, steepest %.1f deg, worst seam %.3f deg" % (off, turned, worst))
    assert off < 0.02 and turned < 30.0 and worst < 1.0, (off, turned, worst)
    for o in fills + strips:
        bpy.data.objects.remove(o)


def fill_dome_pentagon():
    """A pentagon cut out of a dome (v0.94.8; the bench's dome_pentagon): the
    centre of the five corner quads is aimed along the sides' curvature, not
    their tangent lines, so the fill keeps to the dome (it rose 0.15 above it,
    8.5% of the hole's size; now under 0.02)."""
    import math
    f = lambda x, y: -0.35 * (x * x + y * y)
    poly = [(0.9 * math.cos(math.pi / 2 + 2 * math.pi * k / 5),
             0.9 * math.sin(math.pi / 2 + 2 * math.pi * k / 5)) for k in range(5)]
    strips, picks = _strip_hole(poly, f, "DP")
    assert bpy.ops.spline_surface.fill_hole(picks=";".join(picks)) == {'FINISHED'}
    fills = list(bpy.context.selected_objects)
    assert len(fills) == 5, len(fills)
    off, _ = _off_surface(fills, f)
    print("dome pentagon: off the dome %.4f" % off)
    assert off < 0.02, off
    for o in fills + strips:
        bpy.data.objects.remove(o)


def fill_rounded_rect():
    """Fill Hole on a tube whose outline runs straight and round in turns (a
    rounded rectangle: the curvature jumps where they meet): the Quad Cap is
    cut there, 8 outer patches round a 2 x 2 middle, G2 to every tube patch
    (v0.90.2; one outer patch per quarter missed the tube by up to 6 deg). Each
    patch knows how many the fill has, and a fill that now comes out in another
    number is left alone instead of rebuilt into the wrong pieces."""
    from spline_surface.bridge.write_surface import build_surface_data, new_patch_object
    from spline_surface.core.bezier import bernstein
    from spline_surface.matching import measure_seams
    from spline_surface.rebuild import compute_from_meta, fill_count
    from spline_surface.recipe import META_KEY, raw_meta, store_meta
    t = np.linspace(0, 1, 15)
    pinv = np.linalg.pinv(bernstein(5, t))
    w, h, r = 1.5, 1.0, 0.4
    corners = [(w - r, h - r), (r - w, h - r), (r - w, r - h), (w - r, r - h)]
    segs = []
    for k, (ox, oy) in enumerate(corners):
        a = (k + t) * np.pi / 2
        segs.append((ox + r * np.cos(a), oy + r * np.sin(a)))
        a1 = (k + 1) * np.pi / 2
        nx, ny = corners[(k + 1) % 4]
        p0 = np.array([ox + r * np.cos(a1), oy + r * np.sin(a1)])
        p1 = np.array([nx + r * np.cos(a1), ny + r * np.sin(a1)])
        segs.append((p0[0] + (p1[0] - p0[0]) * t, p0[1] + (p1[1] - p0[1]) * t))
    tube = []
    for q, (y, z) in enumerate(segs):
        X = 2.0 * t[None, :] + 0 * y[:, None]
        net = np.stack([pinv @ C @ pinv.T for C in (X, 3000.0 + y[:, None] + 0 * X,
                                                    z[:, None] + 0 * X)], -1)
        cu = build_surface_data("RR%d" % q, net, 12, (6, 6), origin='centre')
        ob = new_patch_object(cu.name, cu)
        bpy.context.collection.objects.link(ob)
        store_meta(ob, raw_meta(net, (6, 6)))
        tube.append(ob)
    assert bpy.ops.spline_surface.fill_hole(picks=";".join("%s:V0" % o.name for o in tube),
                                            continuity='G2') == {'FINISHED'}
    cap = list(bpy.context.selected_objects)
    assert len(cap) == 12, len(cap)
    metas = {o.name: json.loads(o[META_KEY]) for o in cap}
    assert all(m["parts"] == 12 for m in metas.values())
    nets = {o.name: world_net(o) for o in tube + cap}
    rows = [r_ for r_ in measure_seams(nets, bpy.context.scene.spline_surface)
            if r_["a"] in nets and r_["b"] in nets]
    outline = [r_ for r_ in rows if ("_fill" in r_["a"]) != ("_fill" in r_["b"])]
    print("rounded rect outline:", [(r_["grade"], round(r_["angle"], 4)) for r_ in outline])
    assert len(outline) == 8 and all(r_["grade"] == 'G2' for r_ in outline), outline
    inside = [r_ for r_ in rows if "_fill" in r_["a"] and "_fill" in r_["b"]]
    assert len(inside) == 20 and all(r_["grade"] in ('G1', 'G2') for r_ in inside), inside
    # the count: a fill that now has another number of patches is not rebuilt
    one = cap[0]
    meta = metas[one.name]
    assert compute_from_meta(meta, bpy.context)[0].shape == nets[one.name][0].shape
    try:
        compute_from_meta(dict(meta, parts=5), bpy.context)
        raise AssertionError("a fill with another number of patches was rebuilt")
    except ValueError as e:
        assert "run Fill Hole on it again" in str(e), e
    # made before 0.90.2 (no count stored): read from its sibling patches
    for o in cap:
        m = dict(metas[o.name])
        del m["parts"]
        store_meta(o, m)
    assert fill_count(json.loads(one[META_KEY])) == 12
    assert compute_from_meta(json.loads(one[META_KEY]), bpy.context)[0].shape == \
        nets[one.name][0].shape
    print("fill rounded rect ok")


def curve_shaping_ops():
    """Constrained Move (normal, keep G2), Make G2 and Refit Curve through Blender."""
    from spline_surface.core.curvesmooth import frame, make_all_g2, point_state
    from spline_surface.curveediting import read_spline, write_spline
    ctx = bpy.context
    s = np.linspace(0, 2.4, 7)
    pts = [(3 * np.cos(a), 800 + 3 * np.sin(a), 0.0) for a in s]
    ob = bezier_curve("CS", pts)
    ctx.view_layer.update()
    A, L, R, cyc = read_spline(ob, 0)
    T = np.stack([-np.sin(s), np.cos(s), 0 * s], -1) * 0.4        # an arc with its true tangents
    A, L, R, left = make_all_g2(A, A - T, A + T * 1.2, range(1, 6))   # start from an all-G2 arc
    assert not left, left
    write_spline(ob, 0, A, L, R)
    assert all(point_state(A, L, R, j) == 'G2' for j in range(1, 6))
    select([ob])
    bpy.ops.object.mode_set(mode='EDIT')
    for k, b in enumerate(ob.data.splines[0].bezier_points):
        b.select_control_point = (k == 3)
    t, nrm, bn = frame(A, L, R, 3)
    assert bpy.ops.spline_surface.constrained_move(axis='N', amount=0.2, keep_g2=True) == {'FINISHED'}
    A2, L2, R2, _ = read_spline(ob, 0)
    assert np.allclose(A2[3] - A[3], 0.2 * nrm, atol=1e-4)    # along its own normal (float32 at y=800)
    assert np.allclose(A2[[0, 1, 2, 4, 5, 6]], A[[0, 1, 2, 4, 5, 6]], atol=1e-4)
    assert all(point_state(A2, L2, R2, j) == 'G2' for j in (2, 3, 4)), \
        [point_state(A2, L2, R2, j) for j in (2, 3, 4)]
    bpy.ops.object.mode_set(mode='OBJECT')
    # Make G2 in object mode: uneven handles everywhere, then every inner point G2
    A, L, R, _ = read_spline(ob, 0)
    R = A + (R - A) * (1.0 + 0.3 * (np.arange(7) % 2))[:, None]
    write_spline(ob, 0, A, L, R)
    assert any(point_state(A, L, R, j) == 'G1' for j in range(1, 6))
    select([ob])
    assert bpy.ops.spline_surface.make_g2() == {'FINISHED'}
    A, L, R, _ = read_spline(ob, 0)
    assert all(point_state(A, L, R, j) == 'G2' for j in range(1, 6))
    # Refit: a dense curve to few points within the tolerance, then to a count
    dense = bezier_curve("CR", [(x, 810 + np.sin(x), 0.3 * np.cos(1.3 * x)) for x in np.linspace(0, 6, 30)])
    ctx.view_layer.update()
    before = read_spline(dense, 0)
    select([dense])
    assert bpy.ops.spline_surface.refit_curve(mode='TOLERANCE', tolerance=0.2) == {'FINISHED'}
    n1 = len(dense.data.splines[0].bezier_points)
    size = float(np.ptp(before[0], 0).max())
    assert n1 < 15, n1
    assert _curve_shape_off(before, dense) < 0.002 * size * 1.01
    assert bpy.ops.spline_surface.refit_curve(mode='COUNT', count=4) == {'FINISHED'}
    assert len(dense.data.splines[0].bezier_points) == 4
    print("curve shaping OK (refit 30 -> %d points)" % n1)


def curve_attach_ends():
    """Attach Curve Ends: G2 onto another curve's end, G1 / Normal onto a patch."""
    from spline_surface.bridge.write_surface import build_surface_data
    from spline_surface.core.curveends import end_frame
    from spline_surface.curveediting import read_spline
    from spline_surface.recipe import raw_meta, store_meta
    ctx = bpy.context
    x = bezier_curve("AX", [(0, 900, 0), (2, 901, 0.3), (4, 901.5, 0.2)])
    y = bezier_curve("AY", [(4.05, 901.55, 0.25), (6, 902, -0.4), (8, 901, 0)])   # starts a hair off
    ctx.view_layer.update()
    select([y])
    assert bpy.ops.spline_surface.attach_curve_ends(continuity='G2') == {'FINISHED'}
    p0, t0, k0 = end_frame(*read_spline(x, 0)[:3], 'END')
    p1, t1, k1 = end_frame(*read_spline(y, 0)[:3], 'START')
    assert np.linalg.norm(p1 - p0) < 1e-4 and np.allclose(t1, -t0, atol=1e-4)
    assert np.linalg.norm(k1 - k0) < 1e-3 * max(np.linalg.norm(k0), 1e-6) + 1e-4, (k0, k1)
    # onto a patch: G1 keeps the tangent in the surface, Normal leaves straight off it
    xs, ys = np.meshgrid(np.linspace(0, 4, 4), np.linspace(910, 914, 4), indexing="ij")
    net = np.stack([xs, ys, np.zeros_like(xs)], -1)
    patch = bpy.data.objects.new("AP", build_surface_data("AP", net, 12))
    ctx.collection.objects.link(patch)
    store_meta(patch, raw_meta(net, world_net(patch)[1]))
    c = bezier_curve("AC", [(2, 912, 0.05), (3, 912.5, 1.0), (4, 913, 2.0)])
    ctx.view_layer.update()
    select([c])
    assert bpy.ops.spline_surface.attach_curve_ends(continuity='G1', on_patch='TANGENT') == {'FINISHED'}
    p, t, _ = end_frame(*read_spline(c, 0)[:3], 'START')
    assert abs(p[2]) < 1e-4 and abs(t[2]) < 1e-4, (p, t)          # on it, and along it
    assert bpy.ops.spline_surface.attach_curve_ends(continuity='G1', on_patch='NORMAL') == {'FINISHED'}
    p, t, _ = end_frame(*read_spline(c, 0)[:3], 'START')
    assert abs(p[2]) < 1e-4 and abs(t[2] - 1) < 1e-4, (p, t)      # straight up off it
    print("curve attach OK")


def curve_marks_and_panel():
    """Point Continuity: states of a curve's points; the Curves panel draws in both modes."""
    from spline_surface import curvemarks, ui
    from spline_surface.core.curvesmooth import make_all_g2
    from spline_surface.curveediting import read_spline, write_spline
    ctx = bpy.context
    s = np.linspace(0, 2.4, 6)
    ob = bezier_curve("PM", [(3 * np.cos(a), 950 + 3 * np.sin(a), 0.0) for a in s])
    ctx.view_layer.update()
    A, L, R, _ = read_spline(ob, 0)
    T = np.stack([-np.sin(s), np.cos(s), 0 * s], -1) * 0.45
    A, L, R, left = make_all_g2(A, A - T, A + T, range(1, 5))
    assert not left
    L[2] = A[2] + np.array([0.0, 0.0, 0.3])                       # one corner
    write_spline(ob, 0, A, L, R)
    select([ob])
    m = curvemarks.marks(ctx)
    assert len(m['END']) == 2 and len(m['CORNER']) == 1, {k: len(v) for k, v in m.items()}
    assert len(m['G2']) + len(m['G1']) == 3
    assert bpy.ops.spline_surface.point_continuity() == {'FINISHED'}     # on
    assert curvemarks.is_on() and "corner 1" in curvemarks.summary(ctx)
    assert bpy.ops.spline_surface.point_continuity() == {'FINISHED'}     # off
    assert not curvemarks.is_on()
    for mode in ('OBJECT', 'EDIT'):
        bpy.ops.object.mode_set(mode=mode)
        log = []
        ui.SS_PT_curves.draw(type("P", (), {"layout": _FakeLayout(log)})(), ctx)
        ops = {e[1] for e in log if e[0] == "op"}
        assert {"spline_surface.curve_points", "spline_surface.curve_pull", "spline_surface.make_g2", "spline_surface.refit_curve",
                "spline_surface.attach_curve_ends", "spline_surface.point_continuity",
                "spline_surface.two_view_curve", "spline_surface.curve_fillet",
                "spline_surface.offset_curve", "spline_surface.extend_curve"} <= ops, ops
        assert ("spline_surface.constrained_move" in ops) == (mode == 'EDIT')
        assert ("spline_surface.split_curve_points" in ops) == (mode == 'EDIT')
    bpy.ops.object.mode_set(mode='OBJECT')
    print("curve marks and panel OK")


def curve_making_ops():
    """Two-View Curve, Curve Fillet, Offset Curve and Extend Curve through Blender."""
    from spline_surface.core.curvepoint import nearest
    from spline_surface.core.curvesmooth import point_state
    from spline_surface.curveediting import read_spline
    ctx = bpy.context
    ys = np.linspace(1000, 1004, 7)
    side = bezier_curve("TVside", [(5.0, y, 0.5 * np.sin(y - 1000)) for y in ys])
    top = bezier_curve("TVtop", [(1 + 0.3 * (y - 1000) ** 1.5, y, -2.0) for y in ys[::-1]])
    ctx.view_layer.update()
    select([side, top])
    assert bpy.ops.spline_surface.two_view_curve() == {'FINISHED'}
    tv = ctx.active_object
    assert tv.name.startswith("TwoViewCurve")
    A, L, R, cyc = read_spline(tv, 0)
    S0, SL, SR, _ = read_spline(side, 0)
    T0, TL, TR, _ = read_spline(top, 0)
    for p in A:
        q = p.copy()
        q[0] = 5.0                                        # seen from the side
        assert nearest(S0, SL, SR, q)[1] < 5e-3, p
        q = p.copy()
        q[2] = -2.0                                       # seen from the top
        assert nearest(T0, TL, TR, q)[1] < 5e-3, p
    # Fillet: a polyline with sharp (VECTOR) corners
    pl = bezier_curve("FL", [(0, 1010, 0), (2, 1010, 0), (2, 1012, 0), (4, 1012, 0)])
    for b in pl.data.splines[0].bezier_points:
        b.handle_left_type = b.handle_right_type = 'VECTOR'
    ctx.view_layer.update()
    select([pl])
    assert bpy.ops.spline_surface.curve_fillet(radius=0.4) == {'FINISHED'}
    A, L, R, cyc = read_spline(pl, 0)
    assert len(A) == 6 and all(point_state(A, L, R, i) != 'CORNER' for i in range(len(A)))
    # Offset: a flat arc, 0.25 inwards
    s = np.linspace(0, np.pi / 2, 5)
    arc = bezier_curve("OF", [(3 * np.cos(a), 1020 + 3 * np.sin(a), 0.0) for a in s])
    ctx.view_layer.update()
    select([arc])
    assert bpy.ops.spline_surface.offset_curve(distance=0.25) == {'FINISHED'}
    off = bpy.data.objects["OF_offset"]
    B = read_spline(off, 0)[0]
    r = np.linalg.norm(B - np.array([0.0, 1020.0, 0.0]), axis=1)
    assert np.abs(r - 2.75).max() < 0.02 or np.abs(r - 3.25).max() < 0.02, r
    # Extend: one more point at the end, its tilt carried over
    ext = bezier_curve("EX", [(0, 1030, 0), (1, 1031, 0), (2, 1030.5, 0)])
    ext.data.splines[0].bezier_points[-1].tilt = 0.7
    ctx.view_layer.update()
    select([ext])
    assert bpy.ops.spline_surface.extend_curve(length=0.5, mode='NATURAL', ends='END') == {'FINISHED'}
    pts = ext.data.splines[0].bezier_points
    assert len(pts) == 4 and abs(pts[-1].tilt - 0.7) < 1e-6 and abs(pts[0].tilt) < 1e-6
    assert bpy.ops.spline_surface.extend_curve(length=0.5, mode='STRAIGHT', ends='BOTH') == {'FINISHED'}
    assert len(ext.data.splines[0].bezier_points) == 6
    print("curve making OK")


def scene_full_copy():
    """Scene > Full Copy (what shot managers do): the copied patches still follow
    the original scene until Use This Scene's Copies points them at the copies."""
    from spline_surface import live as live_mod
    from spline_surface.recipe import META_KEY
    ctx = bpy.context
    curves = [bezier_curve("fc0", [(0, 500, 0), (2, 499.8, 0.6), (4, 500, 0)]),
              bezier_curve("fc1", [(4, 500, 0), (4.3, 501.5, 0.4), (4, 503, 0)]),
              bezier_curve("fc2", [(4, 503, 0), (2, 503.3, 0.8), (0, 503, 0)]),
              bezier_curve("fc3", [(0, 503, 0), (-0.2, 501.5, 0.3), (0, 500, 0)])]
    select(curves)
    assert bpy.ops.spline_surface.coons() == {'FINISHED'}
    orig = ctx.active_object.name
    orig_net = world_net(bpy.data.objects[orig])[0].copy()
    original_scene = ctx.scene
    assert bpy.ops.scene.new(type='FULL_COPY') == {'FINISHED'}
    sc = ctx.scene
    assert sc != original_scene
    names = [c.name for c in curves]
    copy = next(o for o in sc.objects if META_KEY in o and o.name != orig
                and json.loads(o[META_KEY]).get("sources") == names)
    assert copy.name not in original_scene.objects                         # reads the originals
    relinks = live_mod.scene_copy_relinks(sc)
    assert copy.name in relinks and len(relinks[copy.name]) == 4, relinks
    assert not live_mod.scene_copy_relinks(original_scene)
    assert bpy.ops.spline_surface.relink_scene_copies() == {'FINISHED'}
    srcs = json.loads(copy[META_KEY])["sources"]
    assert all(sc.objects.get(n) is not None for n in srcs), srcs
    assert not live_mod.hand_edited(copy, json.loads(copy[META_KEY]))
    # Editing the copy's curve now reshapes the copied patch, and only that one.
    cu = sc.objects[srcs[0]].data
    cu.splines[0].bezier_points[1].co.z += 0.5
    res = live_mod.update_chain([srcs[0]], ctx)
    assert copy.name in res["ok"] and orig not in res["ok"], res
    assert np.allclose(world_net(bpy.data.objects[orig])[0], orig_net)
    assert not np.allclose(world_net(copy)[0], orig_net)
    print("scene full copy: %d copied patch(es) relinked" % len(relinks))


def far_from_origin_keeps_g2():
    """v0.89.1: a new patch is written around its own centre (its object's
    origin), not in world space: Blender keeps control points in float32, so a
    G2 Quad Cap 5000 units out lost its curvature at the seams before.
    v0.89.2: Origin to Center gives an old patch the same precision."""
    from spline_surface.bridge.write_surface import build_surface_data, new_patch_object
    from spline_surface.core.bezier import bernstein
    from spline_surface.matching import measure_seams
    from spline_surface.recipe import META_KEY, hand_edited, raw_meta, store_meta
    from mathutils import Matrix
    t = np.linspace(0, 1, 15)
    pinv = np.linalg.pinv(bernstein(5, t))
    tube = []
    for q in range(4):
        a = (q + t) * np.pi / 2
        f = 1.0 - 0.3 * (1.0 - t[None, :]) ** 2          # a shoulder: curved across the end
        X = 5000.0 + 3.0 * t[None, :] + 0 * a[:, None]
        Y, Z = 5000.0 + 1.5 * np.cos(a)[:, None] * f, np.sin(a)[:, None] * f
        net = np.stack([pinv @ C @ pinv.T for C in (X, Y, Z)], -1)
        cu = build_surface_data("FarTube%d" % q, net, 12, (6, 6), origin='centre')
        ob = new_patch_object(cu.name, cu)
        bpy.context.collection.objects.link(ob)
        store_meta(ob, raw_meta(net, (6, 6)))
        assert np.allclose(world_net(ob)[0], net, atol=1e-5), "written around its centre"
        tube.append(ob)
    assert bpy.ops.spline_surface.fill_hole(picks=";".join("%s:V0" % o.name for o in tube),
                                            continuity='G2') == {'FINISHED'}
    cap = list(bpy.context.selected_objects)
    assert len(cap) == 5
    for o in cap:  # each fill piece's origin at its own middle
        assert np.linalg.norm(np.array(o.location) - world_net(o)[0].reshape(-1, 3).mean(0)) < 2.0
    nets = {o.name: world_net(o) for o in tube + cap}
    from spline_surface.rebuild import compute_from_meta
    net_of = {o.name: compute_from_meta(json.loads(o[META_KEY]), bpy.context)[0] for o in cap}
    rows = [r for r in measure_seams(nets, bpy.context.scene.spline_surface)
            if (r["a"] in nets and r["b"] in nets)]
    outline = [r for r in rows if ("_fill" in r["a"]) != ("_fill" in r["b"])]
    print("far from origin:", [(r["grade"], round(r["curvature"], 4)) for r in outline])
    assert len(outline) == 4 and all(r["grade"] == 'G2' for r in outline), outline
    inside = [r for r in rows if "_fill" in r["a"] and "_fill" in r["b"]]
    assert len(inside) == 8 and all(r["grade"] == 'G2' for r in inside), inside
    # A patch made before v0.89.1 (written in world space, origin at the world
    # origin): Origin to Center moves the origin and rewrites it from its recipe
    for o in cap:
        o.matrix_world = Matrix.Identity(4)
        o.data = build_surface_data(o.data.name, net_of[o.name], 12, nets[o.name][1])
        store_meta(o, json.loads(o[META_KEY]))
    lossy = {o.name: world_net(o)[0] for o in cap}
    assert max(np.abs(lossy[n] - net_of[n]).max() for n in lossy) > 1e-5, "float32 at 5000"
    bpy.ops.object.select_all(action='DESELECT')
    assert bpy.ops.spline_surface.origin_to_center(all_patches=True) == {'FINISHED'}
    for o in cap:
        assert np.linalg.norm(np.array(o.location)) > 4000, o.location
        assert np.abs(world_net(o)[0] - net_of[o.name]).max() < 1e-6, o.name
        assert not hand_edited(o, json.loads(o[META_KEY])), o.name
    for o in tube + cap:
        bpy.data.objects.remove(o)


def split_ngons_no_slivers():
    """v0.89.3: To Mesh cuts a stitched n-gon without splitting off a face of
    collinear vertices (several stitched vertices in a row on one side: the
    body sample's front corner made one of area 0)."""
    import bmesh
    from spline_surface.tomesh import _split_ngons
    ring = [(-1.0, 1.399999976158142, -0.1084214374423027),      # the sample's face, exactly
            (-1.0000009536743164, 1.399999976158142, -0.11646027117967606),
            (-1.0000003576278687, 1.399999976158142, -0.13902141153812408),
            (-1.0000001192092896, 1.399999976158142, -0.1615825742483139),
            (-1.0, 1.399999976158142, -0.16436123847961426),
            (-1.0034873485565186, 1.3416666984558105, -0.1579723358154297),
            (-1.0026532411575317, 1.3416666984558105, -0.10203254222869873)]
    bm = bmesh.new()
    bm.faces.new([bm.verts.new(p) for p in ring])
    _split_ngons(bm)
    areas = [f.calc_area() for f in bm.faces]
    assert all(len(f.verts) <= 4 for f in bm.faces)
    assert min(areas) > 1e-6, areas
    bm.free()
    # v0.95.17: stitched vertices in a row along a curved seam: no sliver standing
    # across the surface (one turned the vertex normals beside it 45 deg)
    a = np.linspace(-0.4, 0.4, 6)
    seam = [(float(np.sin(x)), 0.0, float(np.cos(x)) - 1.0) for x in a]     # in y = 0, bent
    ring = seam + [(0.4, 0.3, -0.08), (-0.4, 0.3, -0.08)]
    bm = bmesh.new()
    bm.faces.new([bm.verts.new(p) for p in ring])
    _split_ngons(bm)
    on_seam = {v for v in bm.verts if abs(v.co.y) < 1e-9}
    flat = [f for f in bm.faces if set(f.verts) <= on_seam]
    assert all(len(f.verts) <= 4 for f in bm.faces) and not flat, [len(f.verts) for f in flat]
    bm.free()


def handlers_survive_file_load():
    """Opening a file (File > New / Open) keeps the add-on's handlers: Blender
    drops every handler not marked persistent, which stopped Live Update and the
    overlays until Blender restarted (issue #1, fixed in v0.82.1; this check
    added in v0.94.11)."""

    def mine():
        return {name: sorted("%s.%s" % (f.__module__, f.__name__)
                             for f in getattr(bpy.app.handlers, name)
                             if f.__module__.startswith("spline_surface"))
                for name in ("depsgraph_update_post", "load_post", "undo_post", "redo_post")}
    before = mine()
    bpy.ops.wm.read_homefile(use_empty=True)
    after = mine()
    print("handlers before / after loading a file:", before, after)
    assert before == after and before["depsgraph_update_post"] and before["load_post"], (before, after)


def recipe_registry():
    from spline_surface.rebuild import RECIPES
    expected = {"coons", "loft", "extend", "flange", "sweep", "corner", "fill", "blend",
                "fillet", "fillet_trim", "network", "offset", "mirror", "raw"}
    assert expected <= set(RECIPES), expected - set(RECIPES)


def run():
    recipe_registry()
    spline_surface.register()
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    # A bulged 4x3 "hood" panel; curve directions deliberately mixed and
    # corners slightly off to exercise orientation and snapping.
    c = [
        bezier_curve("bottom", [(0, 0, 0), (2, -0.2, 0.6), (4, 0, 0)]),
        bezier_curve("right", [(4, 3, 0), (4.3, 1.5, 0.4), (4, 0.01, 0)]),
        bezier_curve("top", [(0, 3, 0), (2, 3.3, 0.8), (4, 3, 0)]),
        bezier_curve("left", [(0, 0, 0.005), (-0.2, 1.5, 0.3), (0, 3, 0)]),
    ]
    c[1].location = (0, 0, 0)
    bpy.context.scene.spline_surface.resolution = 64
    select(c)
    assert bpy.ops.spline_surface.coons() == {'FINISHED'}
    patch = bpy.context.active_object
    sp = patch.data.splines[0]
    print("grid", sp.point_count_u, sp.point_count_v, "order", sp.order_u, sp.order_v)
    assert (sp.point_count_u, sp.point_count_v) == (6, 6)

    # Blender's own evaluation must match our math (checks point ordering).
    net = world_net(patch)[0]
    ours = eval_surface(net, np.linspace(0, 1, 7), np.linspace(0, 1, 7)).reshape(-1, 3)
    verts = evaluated_verts(patch)
    d = np.array([np.linalg.norm(verts - p, axis=1).min() for p in ours])
    print("blender-vs-core max dist", d.max())
    assert d.max() < 0.01, d.max()  # tessellation distance only

    # Corners land on the curve ends.
    for corner in [(0, 0, 0), (4, 0, 0), (4, 3, 0), (0, 3, 0)]:
        assert np.linalg.norm(verts - np.array(corner), axis=1).min() < 0.01, corner

    # Regenerate after editing a source curve and changing degree.
    bpy.context.scene.spline_surface.degree = 3
    c[2].data.splines[0].bezier_points[1].co.z = 1.5
    select([patch])
    assert bpy.ops.spline_surface.regenerate() == {'FINISHED'}
    sp = patch.data.splines[0]
    assert (sp.point_count_u, sp.point_count_v) == (4, 4)
    assert evaluated_verts(patch)[:, 2].max() > 1.0

    # Zebra toggles on and back off.
    assert bpy.ops.spline_surface.zebra_toggle() == {'FINISHED'}
    assert patch.data.materials[0].name == "SS_Zebra"
    bpy.context.scene.spline_surface.zebra_axis = 'X'
    # stripe width and softness drive the map-range thresholds: white where sin(x) > cos(pi * width)
    import math
    ss = bpy.context.scene.spline_surface
    ss.zebra_width, ss.zebra_softness = 0.25, 0.1
    rng = bpy.data.materials["SS_Zebra"].node_tree.nodes["range"].inputs
    assert abs(rng["From Min"].default_value - (math.cos(math.pi * 0.25) - 0.1)) < 1e-6
    assert abs(rng["From Max"].default_value - (math.cos(math.pi * 0.25) + 0.1)) < 1e-4
    ss.zebra_width, ss.zebra_softness = 0.5, 0.05
    assert bpy.ops.spline_surface.zebra_toggle() == {'FINISHED'}
    assert len(patch.data.materials) == 0

    # Three-sided patch.
    tri = [bezier_curve("t0", [(0, 0, 0), (1, -0.3, 0.2), (2, 0, 0)]),
           bezier_curve("t1", [(2, 0, 0), (1.6, 1, 0.3), (1, 2, 0)]),
           bezier_curve("t2", [(1, 2, 0), (0.4, 1, 0.3), (0, 0, 0)])]
    select(tri)
    assert bpy.ops.spline_surface.coons() == {'FINISHED'}

    # Mesh output.
    select([patch])
    assert bpy.ops.spline_surface.to_mesh() == {'FINISHED'}
    mob = bpy.context.active_object
    print("mesh verts", len(mob.data.vertices), "faces", len(mob.data.polygons))
    assert mob.type == 'MESH' and len(mob.data.polygons) > 100

    # Extend the hood patch off its V max edge, then follow a source edit.
    select([patch])
    patch.location = (0.5, 0, 0)  # transforms must be honoured
    assert bpy.ops.spline_surface.extend_edge(edge='V1', length=0.4, continuity='G2') == {'FINISHED'}
    ext = bpy.context.active_object
    src_net = world_net(patch)[0]
    ext_net = world_net(ext)[0]
    assert np.allclose(ext_net[:, 0], src_net[:, -1], atol=1e-5)
    # early cutoff: rebuilding an unmoved source stops the chain at the first identical result
    select([ext])
    assert bpy.ops.spline_surface.extend_edge(edge='V1', length=0.2, continuity='G1') == {'FINISHED'}
    ext2 = bpy.context.active_object
    from spline_surface import live as live_mod
    res = live_mod.update_chain([patch.name], bpy.context)
    assert ext.name in res["ok"] and ext2.name in res["unchanged"], res
    assert live_mod.dependency_graph() is live_mod.dependency_graph()   # cached while recipes stand
    bpy.data.objects.remove(ext2, do_unlink=True)
    select([patch])
    # G1: first row direction continues the source's last row direction.
    d_src = src_net[:, -1] - src_net[:, -2]
    d_ext = ext_net[:, 1] - ext_net[:, 0]
    cos = (d_src * d_ext).sum(1) / np.linalg.norm(d_src, axis=1) / np.linalg.norm(d_ext, axis=1)
    assert cos.min() > 0.9999, cos
    patch.location = (0, 0, 0)
    assert bpy.ops.spline_surface.regenerate() == {'FINISHED'}
    assert np.allclose(world_net(ext)[0][:, 0], world_net(patch)[0][:, -1], atol=1e-5)
    for e in ('V0', 'U0', 'U1'):
        select([patch])
        assert bpy.ops.spline_surface.extend_edge(edge=e, continuity='G1') == {'FINISHED'}

    # Extend Edge's "click a second edge to reach it" length solver. Use a
    # flat, axis-aligned patch of its own so the extension direction (+x off
    # the U1 edge) is known, independent of the hood patch's own curvature.
    from spline_surface.operators import (_solve_extend_length, _extend_far_edge,
                                          edge_polyline)
    from spline_surface.core.extend import extend_net
    flat = [bezier_curve("fb", [(10, 0, 0), (11, 0, 0), (12, 0, 0)]),
           bezier_curve("ft", [(10, 2, 0), (11, 2, 0), (12, 2, 0)]),
           bezier_curve("fl", [(10, 0, 0), (10, 1, 0), (10, 2, 0)]),
           bezier_curve("fr", [(12, 0, 0), (12, 1, 0), (12, 2, 0)])]
    select(flat)
    assert bpy.ops.spline_surface.coons() == {'FINISHED'}
    flat_patch = bpy.context.active_object
    net0, orders0 = world_net(flat_patch)
    # Straight target directly ahead of the U1 edge: solved length should
    # land the far edge flush on it.
    far0 = edge_polyline(net0, orders0, 'U1', 16)
    straight_target = far0 + np.array([2.0, 0.0, 0.0])
    length = _solve_extend_length(net0, orders0, 'U1', 'G1', 5, orders0, straight_target)
    def nearest_gap(pts, target):
        # Polylines can be sampled in opposite parameter order, so match
        # each point to its own nearest target point rather than by index.
        return np.linalg.norm(pts[:, None, :] - target[None, :, :], axis=2).min(axis=1)

    net, orders = extend_net(net0, 'U1', length, 'G1', 5, orders0)
    far = _extend_far_edge(net0, orders0, 'U1', net, orders)
    far_pts = edge_polyline(net, orders, far, 16)
    gap = nearest_gap(far_pts, straight_target).max()
    print("extend-to-target straight gap", gap)
    assert gap < 0.05, gap
    # Bowed target: solved length should settle inside the target's own
    # extent (a balanced compromise), not snap to one end of it.
    bow = far0 + np.array([2.0, 0.0, 0.0]) + 0.5 * np.sin(
        np.linspace(0, np.pi, len(far0)))[:, None] * np.array([1.0, 0.0, 0.0])
    length_bow = _solve_extend_length(net0, orders0, 'U1', 'G1', 5, orders0, bow)
    net_bow, orders_bow = extend_net(net0, 'U1', length_bow, 'G1', 5, orders0)
    far_bow = _extend_far_edge(net0, orders0, 'U1', net_bow, orders_bow)
    far_bow_pts = edge_polyline(net_bow, orders_bow, far_bow, 16)
    lo_x, hi_x = bow[:, 0].min(), bow[:, 0].max()
    print("extend-to-target bowed far-edge x mean", far_bow_pts[:, 0].mean(),
         "target x range", lo_x, hi_x)
    assert lo_x - 0.1 <= far_bow_pts[:, 0].mean() <= hi_x + 0.1
    # Target further than the length upper bound: solved length clamps to hi
    # instead of raising or returning something out of range.
    far_target = far0 + np.array([50.0, 0.0, 0.0])
    length_far = _solve_extend_length(net0, orders0, 'U1', 'G1', 5, orders0, far_target,
                                      lo=0.01, hi=5.0)
    assert 0.01 <= length_far <= 5.0
    # Target behind the source edge (wrong direction): solver should still
    # return something within [lo, hi], never negative or unbounded.
    behind_target = far0 - np.array([2.0, 0.0, 0.0])
    length_behind = _solve_extend_length(net0, orders0, 'U1', 'G1', 5, orders0, behind_target,
                                         lo=0.01, hi=5.0)
    assert 0.01 <= length_behind <= 5.0
    print("extend-to-target edge cases OK (far", length_far, "behind", length_behind, ")")

    # The modal path: click source edge then a target edge in one call, as
    # the "click again / click a different edge" confirm would do.
    select([flat_patch])
    assert bpy.ops.spline_surface.extend_edge(
        source=flat_patch.name, edge='U1', length=length, continuity='G1') == {'FINISHED'}

    # Neighbouring Coons patch sharing the hood's top curve: only G0 at first.
    roof = [c[2],
            bezier_curve("r_right", [(4, 3, 0), (4.2, 4.5, 0.2), (4, 6, 0)]),
            bezier_curve("r_top", [(0, 6, 0), (2, 6.2, 0.3), (4, 6, 0)]),
            bezier_curve("r_left", [(0, 3, 0), (-0.2, 4.5, 0.2), (0, 6, 0)])]
    select(roof)
    assert bpy.ops.spline_surface.coons() == {'FINISHED'}
    roof_patch = bpy.context.active_object
    settings = bpy.context.scene.spline_surface

    def check():
        select([roof_patch, patch])
        assert bpy.ops.spline_surface.check_continuity() == {'FINISHED'}
        rows = json.loads(settings.continuity_report)
        return {(r["a"], r["b"]): r["grade"] for r in rows}

    before = check()
    print("before", before)
    assert set(before.values()) <= {"G0", "G1"}, before
    select([patch, roof_patch])
    bpy.context.view_layer.objects.active = roof_patch
    assert bpy.ops.spline_surface.match_edge(continuity='G2') == {'FINISHED'}
    after = check()
    print("after", after)
    assert set(after.values()) == {"G2"}, after
    # Regenerate keeps the match.
    select([roof_patch])
    assert bpy.ops.spline_surface.regenerate() == {'FINISHED'}
    assert set(check().values()) == {"G2"}

    # Icons used by the panel exist.
    icons = bpy.types.UILayout.bl_rna.functions["label"].parameters["icon"].enum_items.keys()
    from spline_surface.ui import GRADE_ICONS
    for name in list(GRADE_ICONS.values()) + ['VIEWZOOM', 'AUTOMERGE_ON', 'MOD_SOLIDIFY', 'SNAP_ON',
                                              'LINKED', 'DECORATE_LINKED', 'SMOOTHCURVE',
                                              'SHARPCURVE', 'X']:
        assert name in icons, name

    # Loft through 4 shuffled, mixed-direction sections.
    bpy.context.scene.spline_surface.degree = 4
    xs = [(30, 0.2), (31, 0.6), (32.2, 0.5), (33, 0.1)]
    secs = []
    for k, (x, bmp) in enumerate(xs):
        pts = [(x, -1, 0), (x, 0, 2 * bmp), (x, 1, 0)]
        secs.append(bezier_curve("sec%d" % k, pts[::-1] if k % 2 else pts))
    select([secs[2], secs[0], secs[3], secs[1]])
    assert bpy.ops.spline_surface.loft(rows=0) == {'FINISHED'}
    loft = bpy.context.active_object
    assert json.loads(loft[spline_surface.operators.META_KEY])["sources"] in (
        ["sec0", "sec1", "sec2", "sec3"], ["sec3", "sec2", "sec1", "sec0"])
    sp = loft.data.splines[0]
    assert (sp.point_count_u, sp.point_count_v) == (5, 4), (sp.point_count_u, sp.point_count_v)
    verts = evaluated_verts(loft)
    for s_ob in secs:
        mid = s_ob.data.splines[0].bezier_points[1].co
        d = np.linalg.norm(verts - np.array(mid), axis=1).min()
        assert d < 0.05, (s_ob.name, d)  # bounded by the section fit error
    secs[1].data.splines[0].bezier_points[1].co.z = 2.0
    select([loft])
    assert bpy.ops.spline_surface.regenerate() == {'FINISHED'}
    assert evaluated_verts(loft)[:, 2].max() > 1.5
    # two sections with the default extra rows: 4 rows across, same surface, kept by Regenerate
    select([secs[0], secs[3]])
    assert bpy.ops.spline_surface.loft() == {'FINISHED'}
    two = bpy.context.active_object
    assert json.loads(two[spline_surface.operators.META_KEY])["rows"] == 2
    assert two.data.splines[0].point_count_v == 4
    select([two])
    assert bpy.ops.spline_surface.regenerate() == {'FINISHED'}
    assert two.data.splines[0].point_count_v == 4

    # Hand extrusion in edit mode turns a Bezier patch into a 2-span NURBS.
    sel = [c[0], c[1], c[2], c[3]]
    select(sel)
    bpy.context.scene.spline_surface.degree = 5
    assert bpy.ops.spline_surface.coons() == {'FINISHED'}
    hand = bpy.context.active_object
    sp = hand.data.splines[0]
    nu, nv = sp.point_count_u, sp.point_count_v
    for idx, pt in enumerate(sp.points):
        pt.select = idx // nu == nv - 1
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.curve.extrude(mode='TRANSLATION')
    bpy.ops.transform.translate(value=(0.0, 1.0, 0.3))
    bpy.ops.object.mode_set(mode='OBJECT')
    sp = hand.data.splines[0]
    print("extruded", sp.point_count_u, sp.point_count_v, sp.order_u, sp.order_v)
    assert (sp.point_count_u, sp.point_count_v) == (6, 7)

    # Our B-spline evaluation must agree with Blender's (same knot vector).
    from spline_surface.core import nurbs
    hnet, horders = world_net(hand)
    assert horders == (6, 6)
    ours = nurbs.eval_surface(hnet, horders, np.linspace(0, 1, 9), np.linspace(0, 1, 9)).reshape(-1, 3)
    verts = evaluated_verts(hand)
    d = np.array([np.linalg.norm(verts - p, axis=1).min() for p in ours])
    print("multispan blender-vs-core", d.max())
    assert d.max() < 0.01, d.max()

    # Extend from the new edge, check G2, then regenerate warns about hand edits.
    select([hand])
    assert bpy.ops.spline_surface.extend_edge(edge='V1', length=0.3, continuity='G2') == {'FINISHED'}
    hext = bpy.context.active_object
    select([hand, hext])
    assert bpy.ops.spline_surface.check_continuity() == {'FINISHED'}
    rows = json.loads(bpy.context.scene.spline_surface.continuity_report)
    print("multispan seam", rows[0]["grade"], rows[0]["angle"], rows[0]["curvature"])
    assert rows[0]["grade"] == "G2"
    # report with nothing selected scans all visible patches, worst grade first, and jumps to a seam
    [o.select_set(False) for o in bpy.context.scene.objects]
    assert bpy.ops.spline_surface.check_continuity() == {'FINISHED'}
    allrows = json.loads(bpy.context.scene.spline_surface.continuity_report)
    order = {'open': -1, 'G0': 0, 'G1': 1, 'G2': 2}
    assert len(allrows) >= 1
    assert [order[r["grade"]] for r in allrows] == sorted(order[r["grade"]] for r in allrows)
    assert bpy.ops.spline_surface.seam_jump(a=allrows[0]["a"], b=allrows[0]["b"]) == {'FINISHED'}
    assert {o.name for o in bpy.context.selected_objects} == {allrows[0]["a"], allrows[0]["b"]}
    print("continuity report all", len(allrows), allrows[0]["grade"])
    meta = json.loads(hand[spline_surface.operators.META_KEY])
    assert spline_surface.operators.hand_edited(hand, meta)
    # Matching a hand-edited patch keeps the hand shape as its recipe.
    select([hext, hand])
    bpy.context.view_layer.objects.active = hand
    assert bpy.ops.spline_surface.match_edge(continuity='G1') == {'FINISHED'}
    assert json.loads(hand[spline_surface.operators.META_KEY])["method"] == "raw"
    select([hand])
    assert bpy.ops.spline_surface.regenerate() == {'FINISHED'}
    assert hand.data.splines[0].point_count_v == 7

    # Hand-drawn style: every corner open by ~8% of the size.
    gap = [bezier_curve("g0", [(20.3, 0, 0), (22, -0.3, 0.3), (23.7, 0, 0)]),
           bezier_curve("g1", [(24, 0.3, 0), (24.2, 1.5, 0.2), (24, 2.7, 0)]),
           bezier_curve("g2", [(23.7, 3, 0), (22, 3.2, 0.4), (20.3, 3, 0)]),
           bezier_curve("g3", [(20, 2.7, 0), (19.8, 1.5, 0.2), (20, 0.3, 0)])]
    select(gap)
    assert bpy.ops.spline_surface.coons() == {'FINISHED'}
    select(gap)
    assert bpy.ops.spline_surface.snap_ends() == {'FINISHED'}
    a = gap[0].matrix_world @ gap[0].data.splines[0].bezier_points[-1].co
    b = gap[1].matrix_world @ gap[1].data.splines[0].bezier_points[0].co
    assert (a - b).length < 1e-6, (a - b).length

    # Open loop is rejected.
    bad = [bezier_curve("b0", [(10, 0, 0), (11, 0, 0)]),
           bezier_curve("b1", [(11, 0, 0), (11, 1, 0)]),
           bezier_curve("b2", [(11, 1, 0), (10, 1, 0)]),
           bezier_curve("b3", [(10, 1, 0), (10, 0.5, 0)])]
    select(bad)
    try:
        r = bpy.ops.spline_surface.coons()
    except RuntimeError:
        r = {'CANCELLED'}
    assert r == {'CANCELLED'}
    # starter primitives: build, extend G2, regenerate keeps the shape
    from spline_surface.core.continuity import find_shared_edge, grade, measure
    for shape, nu in (('PLANE', 4), ('ARC', 6), ('DOME', 8)):
        bpy.context.scene.cursor.location = (10, 0, 0)
        assert bpy.ops.spline_surface.add_patch(shape=shape, points_u=nu, points_v=5) == {'FINISHED'}
        base = bpy.context.active_object
        net, orders = world_net(base)
        assert net.shape == (nu, 5, 3) and orders == (min(6, nu), 5), (net.shape, orders)
        assert abs(net[..., 0].mean() - 10) < 1e-6
        assert bpy.ops.spline_surface.regenerate() == {'FINISHED'}
        assert np.allclose(world_net(base)[0], net, atol=1e-5)
        assert bpy.ops.spline_surface.extend_edge(edge='U1', continuity='G2') == {'FINISHED'}
        ext = bpy.context.active_object
        na, oa = world_net(base)
        nb, ob_ = world_net(ext)
        ea, eb, rev, gap = find_shared_edge(na, nb, 1e-4, oa, ob_)
        g = grade(measure(na, nb, ea, eb, rev, oa, ob_))
        print("primitive", shape, g)
        assert g == 'G2', g
    # Add Boundary Curve: a true straight line and a true circular arc,
    # usable directly as patch boundaries.
    from spline_surface.bridge.read_curves import read_polyline
    bpy.context.scene.cursor.location = (10, 20, 0)
    assert bpy.ops.spline_surface.add_boundary_curve(shape='LINE', length=4.0) == {'FINISHED'}
    line = bpy.context.active_object
    dg = bpy.context.evaluated_depsgraph_get()
    pl = read_polyline(line, dg, 32)
    assert np.allclose(line.location, (10, 20, 0)), tuple(line.location)   # origin at the 3D cursor
    assert np.allclose(pl.mean(axis=0), (10, 20, 0), atol=1e-5)
    d = pl[-1] - pl[0]
    straight = np.linalg.norm(np.cross(pl - pl[0], d / np.linalg.norm(d)), axis=1).max()
    print("boundary line length", np.linalg.norm(d), "straightness", straight)
    assert abs(np.linalg.norm(d) - 4.0) < 1e-5 and straight < 1e-6
    assert bpy.ops.spline_surface.add_boundary_curve(
        shape='ARC', radius=2.0, angle=180.0, segments=2) == {'FINISHED'}
    arc = bpy.context.active_object
    pl = read_polyline(arc, dg, 64)
    radii = np.linalg.norm(pl - np.array(bpy.context.scene.cursor.location), axis=1)
    print("boundary arc radius range", radii.min(), radii.max())
    assert abs(radii.max() - 2.0) < 0.01 and radii.min() > 2.0 - 0.02
    # corner fill: two extensions off adjacent edges leave a notch; fill it G2
    bpy.context.scene.cursor.location = (0, 30, 0)
    bpy.ops.spline_surface.add_patch(shape='DOME', points_u=6, points_v=10)
    base = bpy.context.active_object
    bpy.ops.spline_surface.extend_edge(edge='U1', continuity='G2')
    e1 = bpy.context.active_object
    _make = bpy.context.view_layer.objects
    _make.active = base
    bpy.ops.spline_surface.extend_edge(edge='V1', continuity='G2')
    e2 = bpy.context.active_object
    from spline_surface.operators import surface_edges
    from spline_surface.core.corner import corner_net
    na, oa = world_net(e1)
    nb, ob_ = world_net(e2)
    # find the pair of open edges sharing the base's corner
    pairs = [(x, y) for x in ('U0', 'U1', 'V0', 'V1') for y in ('U0', 'U1', 'V0', 'V1')]
    ok = None
    for x, y in pairs:
        try:
            corner_net(na, oa, x, nb, ob_, y, tol=1e-4)
        except ValueError:
            continue
        free = surface_edges(bpy.context)
        if (e1.name, x) in free and (e2.name, y) in free:
            ok = (x, y)
            break
    assert ok, "no corner pair found"
    r = bpy.ops.spline_surface.corner_fill(source_a=e1.name, edge_a=ok[0],
                                           source_b=e2.name, edge_b=ok[1], continuity='G2')
    assert r == {'FINISHED'}
    fill = bpy.context.active_object
    nf, of = world_net(fill)
    for src in (e1, e2):
        ns, os_ = world_net(src)
        sh = find_shared_edge(ns, nf, 1e-4, os_, of)
        assert sh is not None
        m = measure(ns, nf, sh[0], sh[1], sh[2], os_, of)
        print("corner fill", src.name, grade(m), m)
        # G2 along the seam; only the sample next to the collapsed corner may drift
        assert m["gap"] < 1e-6 and m["angle"] < 0.05 and m["curvature"] < 0.05, m
    assert bpy.ops.spline_surface.regenerate() == {'FINISHED'}
    assert np.allclose(world_net(fill)[0], nf, atol=1e-5)
    # fill hole: ring of 8 patches sampled from a wavy surface, fill the middle
    from spline_surface.bridge.write_surface import build_surface_data
    from spline_surface.operators import store_meta
    from spline_surface.core.bezier import bernstein
    t = np.linspace(0, 1, 15)
    pinv = np.linalg.pinv(bernstein(5, t))
    ring = {}
    for i in range(3):
        for j in range(3):
            if (i, j) == (1, 1):
                continue
            X = 40 + i + t[:, None] + 0 * t
            Y = j + 0 * t[:, None] + t
            Z = 0.4 * np.sin(1.3 * X) * np.cos(0.9 * Y)
            net = np.stack([pinv @ c @ pinv.T for c in (X, Y, Z)], axis=-1)
            cu = build_surface_data("Ring%d%d" % (i, j), net, 12, (6, 6))
            ob = bpy.data.objects.new(cu.name, cu)
            bpy.context.collection.objects.link(ob)
            store_meta(ob, {"method": "raw", "sources": [], "net": net.tolist(), "orders": [6, 6]})
            ring[(i, j)] = ob
    picks = "%s:V1;%s:V0;%s:U0;%s:U1" % (ring[(1, 0)].name, ring[(1, 2)].name,
                                         ring[(2, 1)].name, ring[(0, 1)].name)
    assert bpy.ops.spline_surface.fill_hole(picks=picks, continuity='G2') == {'FINISHED'}
    fill = bpy.context.active_object
    nf, of = world_net(fill)
    for key in ((1, 0), (1, 2), (2, 1), (0, 1)):
        ns, os_ = world_net(ring[key])
        sh = find_shared_edge(ns, nf, 1e-4, os_, of)
        m = measure(ns, nf, sh[0], sh[1], sh[2], os_, of)
        print("fill hole", key, grade(m), m)
        assert m["gap"] < 1e-5 and m["angle"] < 0.5, m
    assert bpy.ops.spline_surface.regenerate() == {'FINISHED'}
    # bridge: two separate starter patches (different point counts) joined G2
    bpy.context.scene.cursor.location = (0, 60, 0)
    bpy.ops.spline_surface.add_patch(shape='DOME', points_u=6, points_v=6)
    pa = bpy.context.active_object
    bpy.context.scene.cursor.location = (0, 64, 0.5)
    bpy.ops.spline_surface.add_patch(shape='ARC', points_u=8, points_v=6, bulge=-0.3)
    pb = bpy.context.active_object
    for flip in (False, True):
        r = bpy.ops.spline_surface.bridge_edges(source_a=pa.name, edge_a='V1', source_b=pb.name,
                                                edge_b='V0', continuity='G2', flip=flip)
        assert r == {'FINISHED'}
        br = bpy.context.active_object
        nf, of = world_net(br)
        for src in (pa, pb):
            ns, os_ = world_net(src)
            sh = find_shared_edge(ns, nf, 1e-4, os_, of)
            m = measure(ns, nf, sh[0], sh[1], sh[2], os_, of)
            print("bridge", flip, src.name, grade(m), of, nf.shape)
            assert grade(m) == 'G2', m
        assert bpy.ops.spline_surface.regenerate() == {'FINISHED'}
        assert np.allclose(world_net(br)[0], nf, atol=1e-5)
    # edit continuity afterwards: G2 -> G1 -> G2, the seams follow without re-picking edges
    for g in ('G1', 'G2'):
        assert bpy.ops.spline_surface.edit_continuity(continuity=g) == {'FINISHED'}
        assert json.loads(br["spline_surface"])["continuity"] == g
        nf, of = world_net(br)
        for src in (pa, pb):
            ns, os_ = world_net(src)
            sh = find_shared_edge(ns, nf, 1e-4, os_, of)
            got = grade(measure(ns, nf, sh[0], sh[1], sh[2], os_, of))
            print("edit continuity", g, src.name, got, nf.shape)
            assert got == g, (g, got)
    # the panel's Tension field: setting it rebuilds the patch, the seams stay G2
    before = world_net(br)[0].copy()
    assert abs(br.ss_seam_tension - json.loads(br["spline_surface"]).get("tension", 1.0)) < 1e-6
    br.ss_seam_tension = 1.8
    assert abs(json.loads(br["spline_surface"])["tension"] - 1.8) < 1e-6
    assert abs(br.ss_seam_tension - 1.8) < 1e-6
    nf, of = world_net(br)
    assert np.abs(nf - before).max() > 1e-3, "tension field did not rebuild"
    for src in (pa, pb):
        ns, os_ = world_net(src)
        sh = find_shared_edge(ns, nf, 1e-4, os_, of)
        assert grade(measure(ns, nf, sh[0], sh[1], sh[2], os_, of)) == 'G2'
    # live update: move the base, the extension chain follows and stays G2
    bpy.context.scene.cursor.location = (0, 90, 0)
    bpy.ops.spline_surface.add_patch(shape='DOME')
    base = bpy.context.active_object
    bpy.ops.spline_surface.extend_edge(edge='U1', continuity='G2')
    e1 = bpy.context.active_object
    bpy.ops.spline_surface.extend_edge(edge='U1', continuity='G2')
    e2 = bpy.context.active_object
    vl = bpy.context.view_layer
    vl.update()

    def seam(a, b):
        na, oa = world_net(a)
        nb, ob_ = world_net(b)
        sh = find_shared_edge(na, nb, 1e-4, oa, ob_)
        return None if sh is None else grade(measure(na, nb, *sh[:3], oa, ob_))

    base.location.z += 1.0
    base.rotation_euler.x += 0.3
    vl.update()
    print("live", seam(base, e1), seam(e1, e2))
    assert seam(base, e1) == 'G2' and seam(e1, e2) == 'G2'
    # hand-edit e1: it and everything after it is left alone
    e1.location.y += 0.5
    vl.update()
    before = world_net(e2)[0].copy()
    base.location.z += 0.5
    vl.update()
    assert seam(base, e1) is None
    assert np.allclose(world_net(e2)[0], before)
    assert "hand edited" in bpy.context.scene.spline_surface.live_note
    # select group + forced regenerate puts everything back on the base
    for o in bpy.context.selected_objects:
        o.select_set(False)
    e2.select_set(True)
    bpy.ops.spline_surface.select_group()
    assert {base, e1, e2} <= set(bpy.context.selected_objects)
    assert bpy.ops.spline_surface.regenerate_all(force=True) == {'FINISHED'}
    print("forced", seam(base, e1), seam(e1, e2))
    assert seam(base, e1) == 'G2' and seam(e1, e2) == 'G2'
    # live update from curves: editing a boundary curve reshapes its Coons patch
    o = (0, 120, 0)
    cs = [bezier_curve("lb", [(0, 0, 0), (2, 0, 0.3), (4, 0, 0)]),
          bezier_curve("lr", [(4, 0, 0), (4, 1.5, 0.3), (4, 3, 0)]),
          bezier_curve("lt", [(0, 3, 0), (2, 3, 0.3), (4, 3, 0)]),
          bezier_curve("ll", [(0, 0, 0), (0, 1.5, 0.3), (0, 3, 0)])]
    for cobj in cs:
        cobj.location = o
    select(cs)
    assert bpy.ops.spline_surface.coons() == {'FINISHED'}
    cp = bpy.context.active_object
    vl.update()
    before = world_net(cp)[0].copy()
    cs[0].data.splines[0].bezier_points[1].co.z = 1.2
    vl.update()
    after = world_net(cp)[0]
    print("curve live", float(np.abs(after - before).max()))
    assert np.abs(after - before).max() > 0.3
    # after undo/redo the patches are rebuilt from their sources: an undo step holds
    # the curve one edit ahead of its patch (simulated here with Live Update off)
    sc_ = bpy.context.scene.spline_surface
    sc_.live_update = False
    cs[0].data.splines[0].bezier_points[1].co.z = 0.3
    vl.update()
    assert np.abs(world_net(cp)[0] - after).max() < 1e-6     # patch lagging behind
    sc_.live_update = True
    from spline_surface import live as live_mod
    live_mod._on_undo()
    assert bpy.app.timers.is_registered(live_mod._deferred_resync)
    bpy.app.timers.unregister(live_mod._deferred_resync)
    live_mod._deferred_resync()      # what the timer runs once the undo has finished
    print("undo resync", float(np.abs(world_net(cp)[0] - before).max()))
    assert np.abs(world_net(cp)[0] - before).max() < 1e-4
    # renaming a source curve keeps the patch following it
    from spline_surface import live as live_mod
    ops = spline_surface.operators
    old_name = cs[1].name
    cs[1].name = "RenamedSide"
    vl.update()
    meta_ = json.loads(cp[ops.META_KEY])
    assert "RenamedSide" in meta_["sources"] and old_name not in meta_["sources"], meta_
    before = world_net(cp)[0].copy()
    cs[1].data.splines[0].bezier_points[1].co.z = 1.0
    vl.update()
    print("rename live", float(np.abs(world_net(cp)[0] - before).max()))
    assert np.abs(world_net(cp)[0] - before).max() > 0.3
    assert not live_mod.hand_edited(cp, json.loads(cp[ops.META_KEY]))
    cs[1].data.splines[0].bezier_points[1].co.z = 0.3
    vl.update()
    # a deleted source is reported instead of failing silently
    ga = bezier_curve("ghostA", [(0, 300, 0), (2, 300, 0)])
    gb = bezier_curve("ghostB", [(0, 302, 0), (2, 302, 0)])
    select([ga, gb])
    assert bpy.ops.spline_surface.loft() == {'FINISHED'}
    gp = bpy.context.active_object
    vl.update()
    bpy.data.objects.remove(gb)
    vl.update()
    assert "ghostB" in live_mod._missing, live_mod._missing
    assert "ghostB" in bpy.context.scene.spline_surface.live_note
    bpy.data.objects.remove(gp)
    bpy.data.objects.remove(ga)
    vl.update()
    assert not live_mod._missing
    # a source living only in another scene is reported (its edits never reach the patch)
    from spline_surface import live as live_mod
    assert live_mod.off_scene_inputs([cp.name], bpy.context.scene) == []
    away = bpy.data.scenes.new("AwayScene")
    away.collection.objects.link(cs[0])
    for coll in list(cs[0].users_collection):
        if coll is not away.collection:
            coll.objects.unlink(cs[0])
    assert live_mod.off_scene_inputs([cp.name], bpy.context.scene) == [cs[0].name]
    bpy.context.scene.collection.objects.link(cs[0])
    away.collection.objects.unlink(cs[0])
    bpy.data.scenes.remove(away)
    # cage: deform a group with a lattice, bake, seams come back G2
    bpy.context.scene.cursor.location = (0, 150, 0)
    bpy.ops.spline_surface.add_patch(shape='DOME')
    cbase = bpy.context.active_object
    bpy.ops.spline_surface.extend_edge(edge='U1', continuity='G2')
    c1 = bpy.context.active_object
    bpy.ops.spline_surface.extend_edge(edge='U1', continuity='G2')
    c2 = bpy.context.active_object
    vl.update()
    for o in bpy.context.selected_objects:
        o.select_set(False)
    cbase.select_set(True)
    # Cancel: the cage and its modifiers go away, geometry is untouched.
    assert bpy.ops.spline_surface.cage_add() == {'FINISHED'}
    cancel_cage_name = bpy.context.active_object.name
    before_cancel = world_net(cbase)[0].copy()
    assert bpy.ops.spline_surface.cage_cancel() == {'FINISHED'}
    assert cancel_cage_name not in bpy.data.objects
    assert not any(m.name == "SS_Cage" for m in cbase.modifiers)
    assert np.allclose(world_net(cbase)[0], before_cancel)
    print("cage cancel OK")

    for o in bpy.context.selected_objects:
        o.select_set(False)
    cbase.select_set(True)
    assert bpy.ops.spline_surface.cage_add() == {'FINISHED'}
    cage = bpy.context.active_object
    assert cage.type == 'LATTICE' and all(
        any(m.name == "SS_Cage" for m in o.modifiers) for o in (cbase, c1, c2))
    for p in cage.data.points:
        if p.co[0] > 0.1:
            p.co_deform.z += 0.8  # lift one end of the cage
    before = world_net(cbase)[0].copy()
    assert bpy.ops.spline_surface.cage_apply() == {'FINISHED'}
    assert "SS_Cage" not in bpy.data.objects
    assert np.abs(world_net(cbase)[0] - before).max() > 0.05
    print("cage", seam(cbase, c1), seam(c1, c2))
    assert seam(cbase, c1) == 'G2' and seam(c1, c2) == 'G2'
    assert bpy.ops.spline_surface.regenerate_all() == {'FINISHED'}
    assert seam(cbase, c1) == 'G2'
    # weld: the three patches become one mesh with merged seams
    for o in bpy.context.selected_objects:
        o.select_set(False)
    for o in (cbase, c1, c2):
        o.select_set(True)
    bpy.context.scene.spline_surface.mesh_resolution = 24
    assert bpy.ops.spline_surface.to_mesh(weld=True) == {'FINISHED'}
    wm = bpy.context.active_object
    print("weld verts", len(wm.data.vertices), len(wm.data.polygons))
    def expected_mesh(objs, res=24):
        """(verts, faces) To Mesh should give: each patch cut in proportion to
        its size (the longest side gets `res`), coincident points welded."""
        from spline_surface.core.meshing import segment_counts
        nets = [world_net(o) for o in objs]
        counts = segment_counts(nets, res)
        assert max(max(c) for c in counts) == res
        pts = []
        for (net, o), (nu, nv) in zip(nets, counts):
            U, V = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1), indexing="ij")
            pts.append(nurbs.eval_points(net, o, U.ravel(), V.ravel()))
        pts = np.concatenate(pts)
        unique = np.unique(np.round(pts / np.ptp(pts, axis=0).max(), 4), axis=0)
        return len(unique), sum(nu * nv for nu, nv in counts)

    verts, faces = expected_mesh((cbase, c1, c2))
    print("weld expected", verts, faces)
    assert len(wm.data.vertices) == verts and len(wm.data.polygons) == faces
    # extend by name, independent of selection / active object
    for o in bpy.context.selected_objects:
        o.select_set(False)
    vl.objects.active = None
    assert bpy.ops.spline_surface.extend_edge(source=cbase.name, edge='V1') == {'FINISHED'}
    ext = bpy.context.active_object
    assert ext.name.startswith(cbase.name + "_ext") and seam(cbase, ext) == 'G2'
    # bridge to a curve: G2 at the patch, on the curve at the other side
    from spline_surface.operators import edge_polyline
    from spline_surface.bridge.read_curves import read_polyline
    bpy.context.scene.cursor.location = (0, 200, 0)
    bpy.ops.spline_surface.add_patch(shape='DOME')
    bp = bpy.context.active_object
    guide = bezier_curve("guide", [(1, 4, 1.0), (0, 4.5, 1.6), (-1, 4, 1.0)])  # reversed on purpose
    guide.location = (0, 200, 0)
    vl.update()
    for mode in ('SMOOTH', 'STRAIGHT'):
        r = bpy.ops.spline_surface.bridge_edges(source_a=bp.name, edge_a='V1', source_b=guide.name,
                                                edge_b='CURVE', curve_tangent=mode)
        assert r == {'FINISHED'}, r
        bc = bpy.context.active_object
        print("curve bridge", mode, seam(bp, bc))
        assert seam(bp, bc) == 'G2'
        net, orders = world_net(bc)
        far = min((edge_polyline(net, orders, e, 64) for e in ('U0', 'U1', 'V0', 'V1')),
                  key=lambda pl: np.linalg.norm(pl.mean(0) - np.array([0, 204.3, 1.3])))
        curve = read_polyline(guide, bpy.context.evaluated_depsgraph_get(), 200)
        dev = np.linalg.norm(far[:, None] - curve[None], axis=2).min(axis=1).max()
        print("curve deviation", dev)
        assert dev < 0.01, dev
    # moving the curve drags the (last) bridge along through live update
    before = world_net(bc)[0].copy()
    guide.location.z += 0.5
    vl.update()
    assert np.abs(world_net(bc)[0] - before).max() > 0.3
    assert seam(bp, bc) == 'G2'
    # mirror: half body on x >= 0, mirrored across x = 0 with a G2 centre
    bpy.context.scene.cursor.location = (1, 300, 0)
    bpy.ops.spline_surface.add_patch(shape='DOME')  # spans x 0..2, U0 edge on x = 0
    half = bpy.context.active_object
    bpy.ops.spline_surface.extend_edge(edge='V1', continuity='G2')
    hext = bpy.context.active_object
    vl.update()
    print("mirror before", seam(half, hext))
    for o in bpy.context.selected_objects:
        o.select_set(False)
    half.select_set(True)
    assert bpy.ops.spline_surface.mirror_group() == {'FINISHED'}
    mh = bpy.data.objects[half.name + "_mirror"]
    me_ = bpy.data.objects[hext.name + "_mirror"]
    print("mirror seams", seam(half, mh), seam(hext, me_), seam(half, hext), seam(mh, me_))
    assert seam(half, mh) == 'G2' and seam(hext, me_) == 'G2'
    assert seam(half, hext) in ('G2', 'G1') and seam(mh, me_) in ('G2', 'G1')
    # running it again does not duplicate
    half.select_set(True)
    assert bpy.ops.spline_surface.mirror_group() == {'CANCELLED'}
    # the mirror follows edits of the original
    half.scale.z = 1.5
    vl.update()
    assert np.allclose(world_net(mh)[0][..., 2], world_net(half)[0][::-1][..., 2])
    assert seam(half, mh) == 'G2'
    for o in bpy.context.selected_objects:
        o.select_set(False)
    for o in (half, hext, mh, me_):
        o.select_set(True)
    assert bpy.ops.spline_surface.to_mesh(weld=True) == {'FINISHED'}
    print("mirror weld", len(bpy.context.active_object.data.vertices))
    assert len(bpy.context.active_object.data.vertices) == expected_mesh((half, hext, mh, me_))[0]
    # a patch built from a mirrored patch is not mirrored back to the original side
    only_ = [o for o in bpy.context.selected_objects]
    for o in only_:
        o.select_set(False)
    mir_ext_src = bpy.data.objects[half.name + "_mirror"]
    mir_ext_src.select_set(True)
    bpy.context.view_layer.objects.active = mir_ext_src
    assert bpy.ops.spline_surface.extend_edge(edge='V0', continuity='G2') == {'FINISHED'}
    from_mirror = bpy.context.active_object
    n_before = len([o for o in bpy.data.objects if o.type == 'SURFACE'])
    from_mirror.select_set(True)
    assert bpy.ops.spline_surface.mirror_group() == {'CANCELLED'}
    assert len([o for o in bpy.data.objects if o.type == 'SURFACE']) == n_before
    assert bpy.ops.spline_surface.mirror_group(scope='SELECTED') == {'FINISHED'}   # explicit: allowed
    bpy.data.objects.remove(bpy.data.objects[from_mirror.name + "_mirror"], do_unlink=True)
    bpy.data.objects.remove(from_mirror, do_unlink=True)
    # Unlink keeps the mirror as it is but frees it; Remove deletes it and freezes what was built on it
    only_ = [o for o in bpy.context.selected_objects]
    for o in only_:
        o.select_set(False)
    ul_base = half
    ul_mirror = bpy.data.objects[ul_base.name + "_mirror"]
    ul_base.select_set(True)
    shape_before = world_net(ul_mirror)[0].copy()
    assert bpy.ops.spline_surface.mirror_unlink() == {'FINISHED'}
    assert json.loads(ul_mirror[spline_surface.operators.META_KEY])["method"] == "raw"
    assert np.allclose(world_net(ul_mirror)[0], shape_before)
    ul_base.scale.z = 1.2
    vl.update()
    assert np.allclose(world_net(ul_mirror)[0], shape_before)           # no longer follows
    ul_base.scale.z = 1.5
    vl.update()
    assert bpy.ops.spline_surface.mirror_unlink() == {'CANCELLED'}
    # a fresh mirror with a patch built on it, then removed
    bpy.context.scene.cursor.location = (1, 900, 0)
    bpy.ops.spline_surface.add_patch(shape='DOME')
    rm_base = bpy.context.active_object
    for o in bpy.context.selected_objects:
        o.select_set(False)
    rm_base.select_set(True)
    assert bpy.ops.spline_surface.mirror_group() == {'FINISHED'}
    rm_mirror = bpy.data.objects[rm_base.name + "_mirror"]
    select([rm_mirror])
    assert bpy.ops.spline_surface.extend_edge(source=rm_mirror.name, edge='V1', continuity='G1') == {'FINISHED'}
    on_mirror = bpy.context.active_object
    ext_shape = world_net(on_mirror)[0].copy()
    select([rm_base])
    rm_name = rm_mirror.name
    assert bpy.ops.spline_surface.mirror_remove() == {'FINISHED'}
    assert rm_name not in bpy.data.objects
    assert json.loads(on_mirror[spline_surface.operators.META_KEY])["method"] == "raw"
    assert np.allclose(world_net(on_mirror)[0], ext_shape)
    assert bpy.ops.spline_surface.mirror_remove() == {'CANCELLED'}
    for dead in (on_mirror, rm_base):
        dead_data = dead.data
        bpy.data.objects.remove(dead, do_unlink=True)
        bpy.data.curves.remove(dead_data)
    # mirror scope: Selected leaves the linked extension alone, Built From Them adds it later
    bpy.context.scene.cursor.location = (1, 500, 0)
    bpy.ops.spline_surface.add_patch(shape='DOME')
    sc_base = bpy.context.active_object
    bpy.ops.spline_surface.extend_edge(edge='V1', continuity='G2')
    sc_ext = bpy.context.active_object
    for o in bpy.context.selected_objects:
        o.select_set(False)
    sc_base.select_set(True)
    assert bpy.ops.spline_surface.mirror_group(scope='SELECTED') == {'FINISHED'}
    assert sc_base.name + "_mirror" in bpy.data.objects
    assert sc_ext.name + "_mirror" not in bpy.data.objects
    sc_base.select_set(True)
    assert bpy.ops.spline_surface.mirror_group(scope='DOWNSTREAM') == {'FINISHED'}
    assert sc_ext.name + "_mirror" in bpy.data.objects
    # split: cut a mirrored patch with extensions; links follow the pieces
    bpy.context.scene.cursor.location = (-1, 400, 0)
    bpy.ops.spline_surface.add_patch(shape='DOME')
    sp_base = bpy.context.active_object
    bpy.ops.spline_surface.extend_edge(source=sp_base.name, edge='U1')
    far = bpy.context.active_object
    bpy.ops.spline_surface.extend_edge(source=sp_base.name, edge='V1')
    side = bpy.context.active_object
    for o in bpy.context.selected_objects:
        o.select_set(False)
    sp_base.select_set(True)
    assert bpy.ops.spline_surface.mirror_group() == {'FINISHED'}
    vl.update()
    r = bpy.ops.spline_surface.split_patch(source=sp_base.name, direction='U', t=0.4)
    assert r == {'FINISHED'}
    piece = bpy.data.objects[sp_base.name + "_split"]
    meta_far = json.loads(far["spline_surface"])
    meta_side = json.loads(side["spline_surface"])
    print("split", seam(sp_base, piece), seam(piece, far), meta_far["sources"], meta_side["method"])
    assert seam(sp_base, piece) == 'G2' and seam(piece, far) == 'G2'
    assert meta_far["sources"] == [piece.name] and meta_side["method"] == "raw"
    pm = bpy.data.objects[piece.name + "_mirror"]
    bm_ = bpy.data.objects[sp_base.name + "_mirror"]
    print("split mirror", seam(sp_base, bm_), seam(piece, pm), seam(bm_, pm))
    assert seam(sp_base, bm_) == 'G2' and seam(bm_, pm) == 'G2'
    # the far extension still follows the new piece
    piece.location.z += 0.3
    vl.update()
    assert seam(piece, far) == 'G2'
    # Split Patch: direction='V' and snap=False (fitted at an arbitrary t,
    # not a span boundary), both untested by the direction='U'/snap=True
    # case above.
    bpy.context.scene.cursor.location = (1, 600, 0)
    bpy.ops.spline_surface.add_patch(shape='PLANE', points_u=6, points_v=9, order=5)
    multi = bpy.context.active_object
    net_multi, orders_multi = world_net(multi)
    print("split source spans", orders_multi, net_multi.shape)
    before_v = world_net(multi)[0].copy()
    rv = bpy.ops.spline_surface.split_patch(
        source=multi.name, direction='V', t=0.37, snap=False)
    assert rv == {'FINISHED'}
    piece_v = bpy.data.objects[multi.name + "_split"]
    print("split V snap=False", seam(multi, piece_v))
    assert seam(multi, piece_v) == 'G2'
    # The source keeps its own control net span structure (not fitted away);
    # only its V extent shrinks to the cut.
    after_a, after_orders = world_net(multi)
    assert after_orders[1] <= orders_multi[1]
    assert not np.allclose(after_a[..., 1].max(), before_v[..., 1].max())

    # N-sided holes: 5 patch edges, and 2 patch edges + 1 curve (triangle)
    def ring(n_sides, at):
        f = lambda x, y: 0.15 * x * x - 0.1 * x * y + 0.12 * y * y
        ang = np.linspace(0, 2 * np.pi, n_sides, endpoint=False) + 0.3
        c = np.stack([np.cos(ang), np.sin(ang)], axis=1)
        tt = np.linspace(0, 1, 15)
        pinv = np.linalg.pinv(bernstein(5, tt))
        obs = []
        for i in range(n_sides):
            a, b = c[i], c[(i + 1) % n_sides]
            o = np.array([b[1] - a[1], a[0] - b[0]])
            o = o / np.linalg.norm(o) * 0.6
            U, V = tt[:, None], tt[None, :]
            X = (1 - V) * ((1 - U) * a[0] + U * b[0]) + V * ((1 - U) * (a[0] + o[0]) + U * (b[0] + o[0]))
            Y = (1 - V) * ((1 - U) * a[1] + U * b[1]) + V * ((1 - U) * (a[1] + o[1]) + U * (b[1] + o[1]))
            net = np.stack([pinv @ C @ pinv.T for C in (X, Y, f(X, Y))], axis=-1) + np.array(at)
            cu = build_surface_data("Ring", net, 12, (6, 6))
            ob = bpy.data.objects.new(cu.name, cu)
            bpy.context.collection.objects.link(ob)
            store_meta(ob, {"method": "raw", "sources": [], "net": net.tolist(), "orders": [6, 6]})
            obs.append(ob)
        return obs

    five = ring(5, (0, 500, 0))
    picks = ";".join("%s:V0" % o.name for o in five)
    assert bpy.ops.spline_surface.fill_hole(picks=picks) == {'FINISHED'}
    parts5 = list(bpy.context.selected_objects)
    print("five parts", len(parts5))
    assert len(parts5) == 5
    tri = ring(3, (0, 520, 0))
    edge3 = edge_polyline(*world_net(tri[2]), 'V0', 9)
    cv = bezier_curve("tri_side", [tuple(p) for p in edge3[::4]])
    bpy.data.objects.remove(tri[2])
    picks = "%s:V0;%s:V0;%s:CURVE" % (tri[0].name, tri[1].name, cv.name)
    assert bpy.ops.spline_surface.fill_hole(picks=picks) == {'FINISHED'}
    parts3 = list(bpy.context.selected_objects)
    assert len(parts3) == 3
    vl.update()
    before = [world_net(o)[0].copy() for o in parts3]
    cv.data.splines[0].bezier_points[1].co.z += 0.3  # bend the middle, keep the ends
    vl.update()
    moved = [np.abs(world_net(o)[0] - b).max() for o, b in zip(parts3, before)]
    print("triangle parts follow curve", np.round(moved, 3))
    assert max(moved) > 0.1
    vl.objects.active = parts3[0]
    assert bpy.ops.spline_surface.regenerate() == {'FINISHED'}
    # seam colours: every seam of the scene graded; known pairs come out right
    from spline_surface import seams as seam_mod
    found = {tuple(sorted(pair)): g for g, _, _, pair in seam_mod.compute_seams(bpy.context)}
    print("seam colours", len(found), sum(1 for g in found.values() if g == 'G2'))
    assert found[tuple(sorted((half.name, mh.name)))] == 'G2'
    assert found[tuple(sorted((piece.name, far.name)))] == 'G2'
    assert bpy.ops.spline_surface.seam_colors() == {'FINISHED'}
    assert seam_mod.counts().get('G2', 0) >= 2
    assert bpy.ops.spline_surface.seam_colors() == {'FINISHED'}
    assert seam_mod._state["handle"] is None
    # offset: linked copy at a constant distance, follows the source
    for o in bpy.context.selected_objects:
        o.select_set(False)
    half.select_set(True)
    assert bpy.ops.spline_surface.offset_surface(distance=-0.1) == {'FINISHED'}
    off = bpy.context.active_object
    on, oo = world_net(off)
    hn, ho = world_net(half)
    g = np.linspace(0.1, 0.9, 9)
    pts = nurbs_eval(on, oo, g)
    dense = nurbs_eval(hn, ho, np.linspace(0, 1, 150))
    d = np.linalg.norm(pts[:, None] - dense[None], axis=2).min(axis=1)
    print("offset distance", d.min(), d.max())
    assert np.abs(d - 0.1).max() < 5e-3
    before = on.copy()
    half.location.z += 0.4
    vl.update()
    assert np.abs(world_net(off)[0] - before).max() > 0.3
    # curve network: 3 x 4 crossing curves -> 6 smoothly joined cells, live on edits
    fz = lambda x, y: 0.15 * x * x - 0.1 * x * y + 0.12 * y * y
    net_curves = []
    for y in (0.0, 1.0, 2.0):
        xs = np.linspace(-0.3, 3.3, 5)
        net_curves.append(bezier_curve("nu", [(x, y, fz(x, y) - 40) for x in xs]))
    for x in (0.0, 1.0, 1.7, 3.0):
        ys = np.linspace(-0.2, 2.2, 5)
        net_curves.append(bezier_curve("nv", [(x, y, fz(x, y) - 40) for y in ys]))
    for o in bpy.context.selected_objects:
        o.select_set(False)
    select(net_curves)
    assert bpy.ops.spline_surface.curve_network() == {'FINISHED'}
    cells = list(bpy.context.selected_objects)
    assert len(cells) == 6
    grades = []
    for a in range(len(cells)):
        for b in range(a + 1, len(cells)):
            g = seam(cells[a], cells[b])
            if g is not None:
                grades.append(g)
    print("network seams", grades)
    assert len(grades) == 7 and all(g == 'G2' for g in grades), grades
    vl.update()
    before = [world_net(o)[0].copy() for o in cells]
    bp = net_curves[0].data.splines[0].bezier_points[2]
    from spline_surface import rebuild as rebuild_mod
    built = []
    real_build = rebuild_mod.build_network
    rebuild_mod.build_network = lambda *a, **k: built.append(1) or real_build(*a, **k)
    try:
        bp.co.z += 0.02  # small: the curves must still cross
        vl.update()
    finally:
        rebuild_mod.build_network = real_build
    moved = max(np.abs(world_net(o)[0] - b).max() for o, b in zip(cells, before))
    print("network follows curve", moved, "- network built %d time(s) for %d cells" % (len(built), len(cells)))
    assert moved > 0.005
    assert len(built) == 1, built      # v0.95.9: once, not once per cell
    # curve grid starter -> curve network, all inner seams G2
    from spline_surface import zebra as zebra_mod
    bpy.context.scene.cursor.location = (0, -60, 0)
    assert bpy.ops.spline_surface.add_curve_grid() == {'FINISHED'}
    assert len(bpy.context.selected_objects) == 7
    assert bpy.ops.spline_surface.curve_network() == {'FINISHED'}
    grid_cells = list(bpy.context.selected_objects)
    gs = [seam(a, b) for k, a in enumerate(grid_cells) for b in grid_cells[k + 1:]]
    gs = [g for g in gs if g is not None]
    print("curve grid seams", gs)
    assert len(gs) == 7 and all(g == 'G2' for g in gs)
    # zebra: one click stripes every visible patch, new patches too, and back off
    sc = bpy.context.scene.spline_surface
    if sc.zebra_on:
        bpy.ops.spline_surface.zebra_toggle()
    for o in bpy.context.selected_objects:
        o.select_set(False)
    assert bpy.ops.spline_surface.zebra_toggle() == {'FINISHED'} and sc.zebra_on
    surfs = [o for o in bpy.context.visible_objects if o.type == 'SURFACE']
    assert surfs and all(zebra_mod.is_on(o) for o in surfs)
    bpy.ops.spline_surface.extend_edge(source=grid_cells[0].name, edge='U0')
    newp = bpy.context.active_object
    vl.update()
    assert zebra_mod.is_on(newp)
    assert bpy.ops.spline_surface.zebra_toggle() == {'FINISHED'} and not sc.zebra_on
    assert not any(zebra_mod.is_on(o) for o in bpy.data.objects if o.type == 'SURFACE')
    # a one-row "surface" (e.g. Add > Surface > NURBS Curve) is rejected, not a crash
    bpy.ops.surface.primitive_nurbs_surface_curve_add(location=(0, -90, 0))
    curve_surf = bpy.context.active_object
    try:
        world_net(curve_surf)
    except ValueError as e:
        print("one-row surface:", e)
    else:
        raise AssertionError("one-row surface accepted")
    from spline_surface.operators import surface_edges
    assert not any(k[0] == curve_surf.name for k in surface_edges(bpy.context))
    # ---- v0.21: Linked Edit, Edge Chain, Merge Patches
    from spline_surface import linked
    from spline_surface.core.continuity import find_shared_edge as fse, grade as grd, measure as msr
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    sc.live_update = False
    bpy.context.scene.cursor.location = (0, 0, 0)
    assert bpy.ops.spline_surface.add_patch(shape='DOME', points_u=6, points_v=6) == {'FINISHED'}
    A = bpy.context.active_object
    assert bpy.ops.spline_surface.extend_edge(source=A.name, edge='V1', continuity='G2') == {'FINISHED'}
    B = bpy.context.active_object

    def seam():
        a, oa = world_net(A)
        b, ob_ = world_net(B)
        sh = fse(b, a, 1e-4, ob_, oa)
        assert sh is not None, "seam opened"
        return grd(msr(b, a, *sh[:3], ob_, oa))

    assert seam() == 'G2'
    sc.linked_edit = True
    linked.reset()
    vl.update()
    linked.remember_all(bpy.context)
    select([A])
    sp = A.data.splines[0]
    nu = sp.point_count_u
    before_b = world_net(B)[0].copy()
    for i, p in enumerate(sp.points):   # lift the row next to the shared edge (v = max)
        if i // nu == sp.point_count_v - 2:
            p.co.z += 0.3
    A.data.update_tag()
    vl.update()
    linked.on_update({A.name}, bpy.context)  # the depsgraph handler may already have run it
    assert seam() == 'G2', seam()
    assert np.abs(world_net(B)[0] - before_b).max() > 0.01
    # Edge chain along the side of A and B
    from spline_surface.operators import surface_edges
    edges = surface_edges(bpy.context)
    side = next(e for e in ('U0', 'U1') if (A.name, e) in edges)
    assert bpy.ops.spline_surface.edge_chain(source=A.name, edge=side) == {'FINISHED'}
    cob = bpy.context.active_object
    segs = json.loads(cob[linked.CHAIN_KEY])["segments"]
    assert {s_["ob"] for s_ in segs} == {A.name, B.name}, segs
    for p in cob.data.splines[0].points:
        p.co.z += 0.2
    cob.data.update_tag()
    vl.update()
    linked.on_update({cob.name}, bpy.context)
    for o in (A, B):
        e = next(s_["edge"] for s_ in segs if s_["ob"] == o.name)
        pl = surface_edges(bpy.context, free_only=False)[(o.name, e)]
        curve = linked.chain_samples(cob)
        d = np.linalg.norm(pl[:, None] - curve[None], axis=2).min(1).max()
        assert d < 0.03, (o.name, d)  # seam re-matching may pull the corner a little
    assert seam() in ('G1', 'G2'), seam()
    sc.linked_edit = False
    # Merge
    select([A, B])
    assert bpy.ops.spline_surface.merge_patches() == {'FINISHED'}
    M = bpy.context.active_object
    assert M.name.startswith("Merged") and A.hide_get() and B.hide_get()
    mnet, mo = world_net(M)
    print("merged", mnet.shape, mo)
    # control point overlay: G2 seam pins three rows on each side, the rest is free
    from spline_surface import ctrlpoints
    bpy.context.scene.cursor.location = (0, 200, 0)
    bpy.ops.spline_surface.add_patch(shape='DOME')
    cp_base = bpy.context.active_object
    bpy.ops.spline_surface.extend_edge(edge='U1', continuity='G2')
    cp_ext = bpy.context.active_object
    bpy.ops.object.select_all(action='DESELECT')
    cp_base.select_set(True)
    cp_ext.select_set(True)
    bpy.context.view_layer.update()
    ctrlpoints.show(bpy.context, True)
    pats = ctrlpoints.compute_patches(bpy.context)
    assert len(pats) == 2
    for net, mask in pats:
        assert mask.shape == net.shape[:2] and 0 < mask.sum() < mask.size
    free, locked = ctrlpoints.counts()
    print("control points free/pinned", free, locked)
    assert free > 0 and locked > 0
    ctrlpoints.show(bpy.context, False)
    assert ctrlpoints.counts() is None
    # soft pull (the maths the modal runs): the pinned rows stay, so the seam stays G2
    from spline_surface.core.softpull import soft_pull
    from spline_surface.live import _write_in_place
    masks = ctrlpoints.pin_masks(bpy.context, [cp_base, cp_ext])
    net0, o0, mask0 = masks[cp_ext.name]
    assert mask0.any() and not mask0.all()
    new, gain = soft_pull(net0, o0, mask0, (0.5, 0.7), (0.0, 0.0, 0.3), 0.3 * np.ptp(net0.reshape(-1, 3), axis=0).max())
    assert gain > 0 and np.abs(new - net0).max() > 0.05 and np.allclose(new[mask0], net0[mask0])
    assert _write_in_place(cp_ext, new, o0)
    bpy.context.view_layer.update()
    na, oa = world_net(cp_base)
    nb, ob2 = world_net(cp_ext)
    sh = find_shared_edge(na, nb, 1e-4, oa, ob2)
    g = grade(measure(na, nb, *sh[:3], oa, ob2))
    print("soft pull seam", g)
    assert g == 'G2'
    # control mesh: free vertices move the patch, pinned ones snap back, the seam stays G2
    from spline_surface import controlmesh
    cp = controlmesh.make_control_mesh(bpy.context, cp_ext)
    n_u, n_v = nb.shape[:2]
    mask = controlmesh._masks[cp.name]
    assert len(cp.data.vertices) == n_u * n_v and cp.vertex_groups["Pinned"]
    free = int(np.flatnonzero(~mask.ravel())[0])
    pin = int(np.flatnonzero(mask.ravel())[0])
    before = world_net(cp_ext)[0].copy()
    pin_co = tuple(cp.data.vertices[pin].co)
    cp.data.vertices[free].co.z += 0.4
    cp.data.vertices[pin].co.z += 0.4
    assert controlmesh.sync(bpy.context, cp) == "ok"
    after = world_net(cp_ext)[0]
    assert abs(after.reshape(-1, 3)[free, 2] - before.reshape(-1, 3)[free, 2] - 0.4) < 1e-5
    assert np.allclose(after[mask], before[mask], atol=1e-6)
    assert np.allclose(tuple(cp.data.vertices[pin].co), pin_co, atol=1e-6)  # snapped back
    # the same through Edit Mode (what the user does)
    bpy.ops.object.select_all(action='DESELECT')
    cp.select_set(True)
    bpy.context.view_layer.objects.active = cp
    bpy.ops.object.mode_set(mode='EDIT')
    import bmesh
    bm = bmesh.from_edit_mesh(cp.data)
    bm.verts.ensure_lookup_table()
    bm.verts[free].co.z += 0.3
    bm.verts[pin].co.z += 0.3
    bmesh.update_edit_mesh(cp.data)
    assert controlmesh.sync(bpy.context, cp) == "ok"
    bm = bmesh.from_edit_mesh(cp.data)
    bm.verts.ensure_lookup_table()
    assert abs(bm.verts[pin].co.z - pin_co[2]) < 1e-5
    bpy.ops.object.mode_set(mode='OBJECT')
    assert abs(world_net(cp_ext)[0].reshape(-1, 3)[free, 2] - before.reshape(-1, 3)[free, 2] - 0.7) < 1e-5
    na, oa = world_net(cp_base)
    nb, ob2 = world_net(cp_ext)
    sh = find_shared_edge(na, nb, 1e-4, oa, ob2)
    g2 = grade(measure(na, nb, *sh[:3], oa, ob2))
    print("control mesh seam", g2)
    assert g2 == 'G2'
    assert bpy.ops.spline_surface.control_mesh_done() == {'FINISHED'}
    assert controlmesh._control_mesh_of(cp_ext) is None
    # fair keeps the seam G2; refine keeps the shape
    bpy.ops.object.select_all(action='DESELECT')
    cp_ext.select_set(True)
    bpy.context.view_layer.objects.active = cp_ext
    before = world_net(cp_ext)[0]
    assert bpy.ops.spline_surface.fair() == {'FINISHED'}
    bpy.context.view_layer.update()
    na, oa = world_net(cp_base)
    nb, ob2 = world_net(cp_ext)
    sh = find_shared_edge(na, nb, 1e-4, oa, ob2)
    gf = grade(measure(na, nb, *sh[:3], oa, ob2))
    print("fair seam", gf)
    assert gf == 'G2'
    pts_before = nurbs_eval(*world_net(cp_ext), np.linspace(0, 1, 15))
    assert bpy.ops.spline_surface.refine(direction='BOTH') == {'FINISHED'}
    after = world_net(cp_ext)
    assert after[0].shape[0] > before.shape[0] and after[0].shape[1] > before.shape[1]
    print("refine", before.shape, "->", after[0].shape, "max dist",
          float(np.abs(nurbs_eval(*after, np.linspace(0, 1, 15)) - pts_before).max()))
    assert np.abs(nurbs_eval(*after, np.linspace(0, 1, 15)) - pts_before).max() < 1e-5
    # Add Row works in Edit Mode too; one single-span direction is exact
    bpy.context.view_layer.objects.active = cp_ext
    n_before = world_net(cp_ext)[0].shape
    bpy.ops.object.mode_set(mode='EDIT')
    assert bpy.ops.spline_surface.insert_line(direction='U') == {'FINISHED'}
    assert bpy.context.mode == 'EDIT_SURFACE'
    bpy.ops.object.mode_set(mode='OBJECT')
    n_after = world_net(cp_ext)[0].shape
    assert n_after[0] == n_before[0] + 1 and n_after[1] == n_before[1], (n_before, n_after)
    assert bpy.ops.spline_surface.insert_line(direction='V') == {'FINISHED'}
    assert world_net(cp_ext)[0].shape[1] == n_before[1] + 1

    def graded(a, b):
        """Continuity grade of the seam between two patch objects (None if apart)."""
        na, oa = world_net(a)
        nb, ob_ = world_net(b)
        sh = find_shared_edge(na, nb, 1e-4, oa, ob_)
        return None if sh is None else grade(measure(na, nb, *sh[:3], oa, ob_))

    # ---- v0.30-v0.32: Soft Pull from a line and from a control point keeps the seam G2
    from spline_surface.core.softpull import line_pull, point_pull
    masks = ctrlpoints.pin_masks(bpy.context, [cp_base, cp_ext])
    net0, o0, mask0 = masks[cp_ext.name]
    reach = 0.3 * np.ptp(net0.reshape(-1, 3), axis=0).max()
    i, j = np.argwhere(~mask0)[len(np.argwhere(~mask0)) // 2]
    for label, (new, gain) in (
            ("line", line_pull(net0, o0, mask0, 'U', 0.7, 0.5, (0.0, 0.0, 0.2), reach)),
            ("point", point_pull(net0, mask0, i, j, (0.0, 0.0, 0.2), 2.0, 2.0))):
        assert gain > 0 and np.allclose(new[mask0], net0[mask0]), label
        assert _write_in_place(cp_ext, new, o0)
        vl.update()
        print("soft pull", label, "seam", graded(cp_base, cp_ext))
        assert graded(cp_base, cp_ext) == 'G2', label
    assert _write_in_place(cp_ext, net0, o0)
    vl.update()

    # ---- v0.29: curvature comb and map switch on and off
    from spline_surface import curvature as curv
    bpy.ops.object.select_all(action='DESELECT')
    cp_ext.select_set(True)
    assert bpy.ops.spline_surface.curvature_comb() == {'FINISHED'}
    assert bpy.ops.spline_surface.curvature_map() == {'FINISHED'}
    assert curv._state["teeth"] and curv._state["tris"] is not None and curv.limit() > 0
    assert bpy.ops.spline_surface.curvature_comb() == {'FINISHED'}
    assert bpy.ops.spline_surface.curvature_map() == {'FINISHED'}
    assert curv._state["handle"] is None
    print("curvature overlays OK")

    # ---- v0.33: what the Extend arrow does - rewrite the length, rebuild in place
    from spline_surface.core.extend import length_handle
    from spline_surface.recipe import META_KEY
    from spline_surface import live as live_mod
    bpy.context.scene.cursor.location = (0, 320, 0)
    bpy.ops.spline_surface.add_patch(shape='DOME')
    gb = bpy.context.active_object
    assert bpy.ops.spline_surface.extend_edge(edge='U1', length=0.3, continuity='G1') == {'FINISHED'}
    ge = bpy.context.active_object
    meta = json.loads(ge[META_KEY])
    src_net, src_orders = world_net(gb)
    base, direction, scale = length_handle(src_net, meta["edge"], src_orders)
    meta["length"] = 0.6
    ge[META_KEY] = json.dumps(meta)
    assert live_mod.rebuild(ge, bpy.context)[0] == "ok"
    gn, go = world_net(ge)
    mids = [nurbs.eval_points(gn, go, [a], [b])[0]
            for a, b in ((0.5, 0), (0.5, 1), (0, 0.5), (1, 0.5))]
    tip = base + 0.6 * scale * direction
    print("extend arrow tip error", min(np.linalg.norm(m - tip) for m in mids))
    assert min(np.linalg.norm(m - tip) for m in mids) < 1e-4
    assert graded(gb, ge) in ('G1', 'G2')

    # ---- v0.33.2-3: To Mesh closes the seams around an N-sided fill (T-junctions)
    five = ring(5, (0, 540, 0))
    assert bpy.ops.spline_surface.fill_hole(picks=";".join("%s:V0" % o.name for o in five)) \
        == {'FINISHED'}
    parts5 = list(bpy.context.selected_objects)
    bpy.ops.object.select_all(action='DESELECT')
    for o in five + parts5:
        o.select_set(True)
    vl.objects.active = five[0]
    assert bpy.ops.spline_surface.to_mesh(weld=True) == {'FINISHED'}
    tm = bpy.context.active_object
    bm = bmesh.new()
    bm.from_mesh(tm.data)
    # Along the hole's rim (each ring patch's V0, corners left out) every mesh
    # vertex must be welded inside; a boundary vertex there is a crack.
    rim = np.concatenate([edge_polyline(*world_net(o), 'V0', 400)[8:-8] for o in five])
    cracked = sum(1 for v in bm.verts
                  if v.is_boundary and np.linalg.norm(rim - np.array(v.co), axis=1).min() < 1e-3)
    print("to mesh five-sided fill: open vertices on the seams", cracked, "faces", len(bm.faces))
    bm.free()
    assert cracked == 0

    # ---- v0.28-v0.35: Fillet three seams of a box corner, with a corner patch
    from spline_surface.filleting import find_fillet_seams
    sc.live_update = True  # the v0.21 section switched it off
    g6 = np.linspace(0, 1, 6)
    U6, V6 = g6[:, None] + 0 * g6, 0 * g6[:, None] + g6
    box = {}
    for name, net in (("BoxF", np.stack([U6, V6, 0 * U6], -1)),     # floor z = 0
                      ("BoxW1", np.stack([1 + 0 * U6, V6, U6], -1)),  # wall x = 1
                      ("BoxW2", np.stack([V6, 1 + 0 * U6, U6], -1))):  # wall y = 1
        net = net + np.array([0.0, 0.0, 300.0])  # clear of the rest of the scene
        cu = build_surface_data(name, net, 12, (6, 6))
        ob = bpy.data.objects.new(cu.name, cu)
        bpy.context.collection.objects.link(ob)
        store_meta(ob, {"method": "raw", "sources": [], "net": net.tolist(), "orders": [6, 6]})
        box[name] = ob
    vl.update()
    names = {o.name for o in box.values()}
    pairs = {k: v for k, v in find_fillet_seams(bpy.context, bpy.context.scene.spline_surface).items()
             if set(k) <= names}
    print("box corner seams", sorted(pairs))
    assert len(pairs) == 3
    picked = json.dumps([[a, v[0], b, v[1]] for (a, b), v in pairs.items()])
    assert bpy.ops.spline_surface.fillet(seams=picked, radius=0.2, continuity='G2',
                                         corners=True) == {'FINISHED'}
    made = list(bpy.context.selected_objects)
    bridges = [o for o in made if json.loads(o[META_KEY])["method"] == "blend"]
    corner_parts = [o for o in made if json.loads(o[META_KEY])["method"] == "fill"]
    print("fillet bridges", len(bridges), "corner parts", len(corner_parts))
    assert len(bridges) == 3 and corner_parts
    from spline_surface.core.orient import part_flips
    for br in bridges:                     # v0.62: fillet bridges and corners face like the patches
        a = bpy.data.objects[json.loads(br[META_KEY])["sources"][0]]
        assert part_flips([world_net(a)], [world_net(br)], 0.02) == [False], br.name
    assert not any(part_flips([world_net(b) for b in bridges], [world_net(c) for c in corner_parts], 0.02))
    for br in bridges:
        a, b = json.loads(br[META_KEY])["sources"]
        assert graded(bpy.data.objects[a], br) == 'G2' and graded(bpy.data.objects[b], br) == 'G2'
    # Each bridge's end at the corner is closed off by the corner patch's rim
    # (a corner part covers part of an end, so this checks coverage, not a
    # whole shared edge; the angle there is covered by test_core).
    rims = np.concatenate([edge_polyline(*world_net(p), e, 400)
                           for p in corner_parts for e in ('U0', 'U1', 'V0', 'V1')])
    for br in bridges:
        bn, bo = world_net(br)
        covered = max(np.mean([np.linalg.norm(rims - q, axis=1).min() < 1e-3
                               for q in edge_polyline(bn, bo, e, 21)]) for e in ('U0', 'U1'))
        assert covered > 0.9, (br.name, covered)
    # v0.38: the trimmed patches keep their untrimmed recipe, so the fillet can be redone
    from spline_surface.filleting import fillet_members, set_fillet_radius
    floor_meta = json.loads(box["BoxF"][META_KEY])
    assert floor_meta["method"] == "fillet_trim" and floor_meta["base"]["method"] == "raw"
    fid = floor_meta["fillet"]["id"]
    assert sorted(ob.name for ob, _ in fillet_members(fid)) == sorted(names)
    assert all(json.loads(o[META_KEY]).get("fillet") == fid for o in bridges + corner_parts)
    vl.update()
    set_fillet_radius(bpy.context, fid, 0.3)
    vl.update()
    fx = world_net(box["BoxF"])[0]
    print("radius 0.3: floor reaches", fx[..., 0].max(), fx[..., 1].max())
    assert abs(fx[..., 0].max() - 0.7) < 1e-4 and abs(fx[..., 1].max() - 0.7) < 1e-4
    for br in bridges:
        a, b = json.loads(br[META_KEY])["sources"]
        assert graded(bpy.data.objects[a], br) == 'G2' and graded(bpy.data.objects[b], br) == 'G2'
    rims = np.concatenate([edge_polyline(*world_net(p), e, 400)
                           for p in corner_parts for e in ('U0', 'U1', 'V0', 'V1')])
    for br in bridges:
        bn, bo = world_net(br)
        assert max(np.mean([np.linalg.norm(rims - q, axis=1).min() < 1e-3
                            for q in edge_polyline(bn, bo, e, 21)]) for e in ('U0', 'U1')) > 0.9
    # Regenerate gives the same trimmed shape back
    assert live_mod.rebuild(box["BoxF"], bpy.context)[0] == "ok"
    assert np.abs(world_net(box["BoxF"])[0] - fx).max() < 1e-9
    # a radius that doesn't fit is refused and changes nothing
    try:
        set_fillet_radius(bpy.context, fid, 5.0)
    except ValueError as e:
        print("radius 5.0 refused:", e)
    else:
        raise AssertionError("an oversized radius must be refused")
    assert np.abs(world_net(box["BoxF"])[0] - fx).max() < 1e-12
    assert json.loads(box["BoxF"][META_KEY])["fillet"]["radius"] == 0.3

    # the trimmed floor moves: its bridges follow and stay G2. One evaluation
    # first, as the UI does after an operator, so Live Update has seen the floor.
    vl.update()
    before = [world_net(o)[0].copy() for o in bridges]
    box["BoxF"].location.z += 0.05
    vl.update()
    moved = [float(np.abs(world_net(o)[0] - b).max()) for o, b in zip(bridges, before)]
    print("fillet bridges follow the floor", np.round(moved, 3))
    assert max(moved) > 0.01
    for br in bridges:
        a, b = json.loads(br[META_KEY])["sources"]
        assert graded(bpy.data.objects[a], br) == 'G2' and graded(bpy.data.objects[b], br) == 'G2'

    # ---- v0.37: Network Check and curvature combs on curves
    from spline_surface import netcheck
    bpy.ops.object.select_all(action='DESELECT')
    bpy.context.scene.cursor.location = (0, 700, 0)
    assert bpy.ops.spline_surface.add_curve_grid() == {'FINISHED'}  # 3 + 4 curves
    grid_curves = list(bpy.context.selected_objects)
    assert bpy.ops.spline_surface.network_check() == {'FINISHED'}
    print("network check", netcheck.summary())
    assert netcheck.summary()[0].startswith("4 x 3") or netcheck.summary()[0].startswith("3 x 4")
    assert netcheck.summary()[0].endswith("ready")
    grid_curves[0].location.y += 50.0  # out of the grid: crosses nothing, crossings missing
    vl.update()
    netcheck.refresh(bpy.context)
    print("network check, one curve moved away", netcheck.summary())
    # the rest is still a clean grid; only the stray curve is reported
    assert not netcheck.summary()[0].endswith("ready")
    assert netcheck.summary()[1:] == ["1 curve(s) cross nothing (grey)"]
    grid_curves[0].location.y -= 50.0
    vl.update()
    assert bpy.ops.spline_surface.network_check() == {'FINISHED'}
    assert netcheck.summary() == [] and netcheck._state["handle"] is None
    assert bpy.ops.spline_surface.curvature_comb() == {'FINISHED'}
    print("curve combs", len(curv._state["envelopes"]))
    assert len(curv._state["envelopes"]) == 7 * 4  # one per Bezier segment
    assert bpy.ops.spline_surface.curvature_comb() == {'FINISHED'}

    # ---- v0.39: Move Crossing (what each drag does) and Fair Curves
    from spline_surface import curvetools as ct
    from spline_surface.core.curveedit import nearest_param, pull_chain
    bpy.ops.object.select_all(action='DESELECT')
    for o in grid_curves:
        o.select_set(True)
    vl.update()
    found = ct.crossings(bpy.context, grid_curves)
    assert len(found) == 12
    a, b, p = found[0]
    delta = np.array([0.0, 0.0, 0.3])
    for ob in (a, b):
        chain = ct.read_chain(ob)
        ct.write_chain(ob, *pull_chain(*chain, nearest_param(*chain, p), delta,
                                       ct._fixed_params(ob, chain, found, skip=p)))
    vl.update()
    after = ct.crossings(bpy.context, grid_curves)
    reached = min(np.linalg.norm(q - (p + delta)) for _, _, q in after)
    others = max(min(np.linalg.norm(q - r) for _, _, q in after) for _, _, r in found[1:])
    print("move crossing: off target", reached, "other crossings moved", others)
    assert len(after) == 12 and reached < 1e-2 and others < 1e-2
    assert all(pt.handle_left_type == 'ALIGNED' for pt in a.data.splines[0].bezier_points)
    netcheck.show(bpy.context, True)
    assert netcheck.summary()[0].endswith("ready")
    netcheck.show(bpy.context, False)
    # a bump between crossings, then Fair Curves: the crossings stay
    cv = grid_curves[1]
    mid = cv.data.splines[0].bezier_points[2]
    for attr in ("co", "handle_left", "handle_right"):
        v = getattr(mid, attr)
        v.z += 0.3
        setattr(mid, attr, v)
    vl.update()
    bumped = [q for x, y, q in ct.crossings(bpy.context, grid_curves) if cv in (x, y)]
    shape = ct.read_chain(cv)[0].copy()
    bpy.ops.object.select_all(action='DESELECT')
    cv.select_set(True)
    vl.objects.active = cv
    assert bpy.ops.spline_surface.fair_curves(strength=1.0) == {'FINISHED'}
    vl.update()
    faired = [q for x, y, q in ct.crossings(bpy.context, grid_curves) if cv in (x, y)]
    drift = max(min(np.linalg.norm(q - r) for q in faired) for r in bumped)
    changed = float(np.abs(ct.read_chain(cv)[0] - shape).max())
    print("fair curves: shape changed", changed, "crossings drifted", drift)
    assert changed > 1e-3 and drift < 2e-2 and len(faired) == len(bumped)

    # v0.60.1: a new patch shows its top (+z) as the front, as does To Mesh
    bpy.context.scene.cursor.location = (0, 650, 0)
    bpy.ops.spline_surface.add_patch(shape='PLANE')
    front = bpy.context.active_object
    me_ = front.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
    assert np.mean([f.normal.z for f in me_.polygons]) > 0.9
    select([front])
    bpy.ops.spline_surface.to_mesh()
    assert np.mean([f.normal.z for f in bpy.context.active_object.data.polygons]) > 0.9

    # ---- v0.41: Flange folds a rounded wall off a patch edge
    from spline_surface.rebuild import compute_flange  # noqa: F401
    bpy.context.scene.cursor.location = (0, 700, 0)
    bpy.ops.spline_surface.add_patch(shape='PLANE', points_u=5, points_v=5)
    panel = bpy.context.active_object
    vl.update()
    edge_y = world_net(panel)[0][..., 1].max()
    before_names = {o.name for o in bpy.data.objects}
    assert bpy.ops.spline_surface.flange(source=panel.name, edge='V1', length=0.4, angle=90.0,
                                         radius=0.08) == {'FINISHED'}
    made = [o for o in bpy.data.objects if o.name not in before_names]
    methods = sorted(json.loads(o[spline_surface.operators.META_KEY])["method"] for o in made)
    print("flange made", [(o.name, json.loads(o[spline_surface.operators.META_KEY])["method"]) for o in made])
    assert methods == ["blend", "fillet_trim"], methods
    wall = next(o for o in made if json.loads(o[spline_surface.operators.META_KEY])["method"]
                == "fillet_trim" and "_flange" in o.name)
    wnet = world_net(wall)[0]
    drop = wnet[..., 2].min()
    print("flange wall bottom z", drop)
    assert abs(drop - (-0.4)) < 1e-4, drop
    # the wall hangs below the panel's edge, square to it
    assert np.allclose(wnet[..., 1], edge_y, atol=1e-4)
    # v0.64: the angle and depth can be changed afterwards; the fold and the wall follow
    bridge = next(o for o in made if json.loads(o[spline_surface.operators.META_KEY])["method"] == "blend")
    bpy.context.view_layer.objects.active = wall
    bridge_before = world_net(bridge)[0].copy()
    wall_before = world_net(wall)[0].copy()
    bpy.context.view_layer.objects.active = wall
    assert bpy.ops.spline_surface.flange_edit(angle=60.0, length=0.4) == {'FINISHED'}
    z60 = world_net(wall)[0][..., 2].min()
    assert abs(z60 - (-0.4)) > 0.02, z60
    assert not np.allclose(world_net(bridge)[0], bridge_before, atol=1e-6), "the fold must follow"
    assert bpy.ops.spline_surface.flange_edit(angle=90.0, length=0.5) == {'FINISHED'}
    assert abs(world_net(wall)[0][..., 2].min() - (-0.5)) < 1e-4
    assert bpy.ops.spline_surface.flange_edit(angle=90.0, length=0.4) == {'FINISHED'}
    assert abs(world_net(wall)[0][..., 2].min() - (-0.4)) < 1e-4
    assert np.allclose(world_net(bridge)[0], bridge_before, atol=1e-5)
    assert np.allclose(world_net(wall)[0], wall_before, atol=1e-5), "editing must not move the wall"
    print("flange edited afterwards")
    # v0.95.25: the Active Patch panel edits a flange's radius, angle and length, from the wall
    # or from its rounded fold; an Extend's length; a value that does not fit is not taken
    from spline_surface import patchvalues
    M = spline_surface.operators.META_KEY
    assert patchvalues.kind(wall) == 'FLANGE' and patchvalues.kind(bridge) == 'FLANGE'
    assert abs(bridge.ss_radius - 0.08) < 1e-6 and abs(bridge.ss_angle - 90.0) < 1e-6
    assert abs(wall.ss_length - 0.4) < 1e-6
    b0 = world_net(bridge)[0].copy()
    bridge.ss_radius = 0.12
    assert abs(json.loads(wall[M])["fillet"]["radius"] - 0.12) < 1e-6 and abs(wall.ss_radius - 0.12) < 1e-6
    assert not np.allclose(world_net(bridge)[0], b0, atol=1e-6), "the fold must follow the radius"
    class _Layout:                                               # the panel's draw, without a window
        enabled = True
        def __init__(self): self.props, self.labels = [], []
        def column(self, **k): return self
        def prop(self, ob, name): self.props.append(name)
        def label(self, **k): self.labels.append(k.get("text"))
    lay = _Layout()
    assert patchvalues.draw(lay, bridge) and lay.props == ["ss_radius", "ss_angle", "ss_length"], lay.props
    bridge.ss_angle = 60.0
    assert abs(flange_recipe_of(wall)["angle"] - 60.0) < 1e-6
    assert abs(world_net(wall)[0][..., 2].min() - (-0.4)) > 0.02
    bridge.ss_angle = 90.0
    wall.ss_length = 0.5
    assert abs(world_net(wall)[0][..., 2].min() - (-0.5)) < 1e-4
    wall.ss_length = 0.4
    bridge.ss_radius = 50.0                                     # far too big for the wall
    assert abs(wall.ss_radius - 0.12) < 1e-6 and bridge.name in patchvalues.ERRORS, patchvalues.ERRORS
    bridge.ss_radius = 0.08
    assert bridge.name not in patchvalues.ERRORS
    assert np.allclose(world_net(bridge)[0], bridge_before, atol=1e-5)
    assert np.allclose(world_net(wall)[0], wall_before, atol=1e-5), "back where it was"
    # a Fillet that fails part-way must not leave Live Update switched off
    import spline_surface.filleting as filleting_mod
    real_part_flips = filleting_mod.part_flips
    def broken(*args, **kwargs):
        raise ValueError("forced failure")
    filleting_mod.part_flips = broken
    bpy.context.scene.cursor.location = (0, 760, 0)
    bpy.ops.spline_surface.add_patch(shape='PLANE', points_u=4, points_v=4)
    try:
        bpy.ops.spline_surface.flange(source=bpy.context.active_object.name, edge='V1', length=0.3,
                                      angle=90.0, radius=0.05)
    except Exception:
        pass
    finally:
        filleting_mod.part_flips = real_part_flips
    assert spline_surface.live._state["busy"] is False, "Live Update was left switched off"
    # a wall too shallow for the radius: the wall stays, the fold is left sharp, no traceback
    bpy.context.scene.cursor.location = (0, 770, 0)
    bpy.ops.spline_surface.add_patch(shape='PLANE', points_u=4, points_v=4)
    thin_src = bpy.context.active_object.name
    assert bpy.ops.spline_surface.flange(source=thin_src, edge='V1', length=0.001, angle=90.0,
                                         radius=0.05) == {'FINISHED'}
    assert bpy.data.objects.get(thin_src + "_flange") is not None
    print("shallow flange kept sharp")
    # Return: a second flange off the free edge of the first wall
    assert bpy.ops.spline_surface.flange(source=wall.name, edge='V1', length=0.2, angle=90.0,
                                         radius=0.04) == {'FINISHED'}
    ret = bpy.context.active_object
    print("return flange", ret.name, world_net(ret)[0][..., 2].min())
    # Outside: the patch is not cut back, the wall starts where the rounding ends, so a flange can
    # be carried on along a neighbouring patch and meet the existing wall
    bpy.context.scene.cursor.location = (0, 760, 0)
    bpy.ops.spline_surface.add_patch(shape='PLANE')
    plate = bpy.context.active_object
    x_outer = world_net(plate)[0][..., 0].max()
    assert bpy.ops.spline_surface.flange(source=plate.name, edge='U0', length=0.4, angle=90.0,
                                         radius=0.2) == {'FINISHED'}
    old_wall = [o for o in bpy.data.objects if o.name.startswith(plate.name) and o.name.endswith("_flange")][0]
    assert abs(world_net(old_wall)[0][..., 0].max() - x_outer) < 1e-4
    cut_x = world_net(plate)[0][..., 0].max()
    assert cut_x < x_outer - 0.15                      # the trimmed plate lost about the radius
    select([plate])
    assert bpy.ops.spline_surface.extend_edge(source=plate.name, edge='V1', length=1.0,
                                              continuity='G1') == {'FINISHED'}
    cont = bpy.context.active_object
    cnet, corders = world_net(cont)
    outer = max(("U0", "U1", "V0", "V1"), key=lambda e: edge_polyline(cnet, corders, e, 5)[:, 0].mean())
    net_before = cnet.copy()
    assert bpy.ops.spline_surface.flange(source=cont.name, edge=outer, length=0.4, angle=90.0,
                                         radius=0.2, outside=True) == {'FINISHED'}
    assert np.allclose(world_net(cont)[0], net_before)           # the patch is not cut back
    wall_o = [o for o in bpy.data.objects if o.name.startswith(cont.name) and o.name.endswith("_flange")][0]
    bl_o = [o for o in bpy.data.objects if o.name.startswith(cont.name) and o.name.endswith("_blend")][0]
    meta_o = json.loads(wall_o[spline_surface.operators.META_KEY])
    assert abs(meta_o["offset"] - 0.2) < 1e-6
    # at the junction the new wall's outer line is where the old wall stands
    wo = world_net(wall_o)[0]
    junction_x = wo[np.argmin(wo[:, 0, 1]), 0, 0]
    print("outside flange junction x", junction_x, "old wall x", x_outer)
    assert abs(junction_x - x_outer) < 0.05, (junction_x, x_outer)
    def grade_of(a, b):
        na, oa = world_net(a)
        nb, ob_ = world_net(b)
        sh = find_shared_edge(na, nb, 1e-4, oa, ob_)
        return None if sh is None else grade(measure(na, nb, *sh[:3], oa, ob_))
    print("outside flange seams", grade_of(cont, bl_o), grade_of(bl_o, wall_o))
    assert grade_of(cont, bl_o) in ('G1', 'G2') and grade_of(bl_o, wall_o) in ('G1', 'G2')
    from spline_surface import patchvalues
    M = spline_surface.operators.META_KEY
    # Outside: the radius is how far the wall stands off; the bridge stays round
    assert patchvalues.kind(bl_o) == 'FLANGE' and abs(bl_o.ss_radius - 0.2) < 1e-6
    bl_o.ss_radius = 0.15
    assert abs(json.loads(wall_o[M])["offset"] - 0.15) < 1e-6
    print("outside flange radius 0.15 seams", grade_of(cont, bl_o), grade_of(bl_o, wall_o))
    assert grade_of(cont, bl_o) in ('G1', 'G2') and grade_of(bl_o, wall_o) in ('G1', 'G2')
    # Extend: its length; the flange built on it follows
    assert patchvalues.kind(cont) == 'EXTEND' and abs(cont.ss_length - 1.0) < 1e-6
    w0 = world_net(wall_o)[0].copy()
    cont.ss_length = 1.3
    assert abs(json.loads(cont[M])["length"] - 1.3) < 1e-6
    assert not np.allclose(world_net(wall_o)[0], w0, atol=1e-6), "the wall on the extend must follow"
    print("active patch values ok")
    # Copy Bug Report puts versions, settings, recipes and seams on the clipboard
    select([cont, bl_o])
    assert bpy.ops.spline_surface.copy_report() == {'FINISHED'}
    from spline_surface.bugreport import build_report
    rep = build_report(bpy.context)          # the clipboard itself is not available in background mode
    assert "Spline Surface 0." in rep and "Blender" in rep and "Settings:" in rep
    assert cont.name in rep and bl_o.name in rep and '"method": "blend"' in rep and "Seams between them" in rep
    assert len(rep) < 20000
    # Origin to Center: the surface stays, the origin moves to it and stays through rebuilds
    bpy.context.scene.cursor.location = (0, 980, 0)
    bpy.ops.spline_surface.add_patch(shape='DOME')
    oc_base = bpy.context.active_object
    select([oc_base])
    assert bpy.ops.spline_surface.extend_edge(source=oc_base.name, edge='V1', length=0.5,
                                              continuity='G1') == {'FINISHED'}
    oc_ext = bpy.context.active_object
    select([oc_ext])
    shape0 = world_net(oc_ext)[0].copy()
    assert bpy.ops.spline_surface.origin_to_center() == {'FINISHED'}
    assert np.allclose(world_net(oc_ext)[0], shape0, atol=1e-5)
    pts0 = shape0.reshape(-1, 3)
    assert np.allclose(oc_ext.location, 0.5 * (pts0.min(0) + pts0.max(0)), atol=1e-3), tuple(oc_ext.location)
    assert not spline_surface.operators.hand_edited(oc_ext, json.loads(oc_ext[spline_surface.operators.META_KEY]))
    loc_before = np.array(oc_ext.location)
    oc_base.scale.z = 1.4                     # the source changes: Live Update rebuilds the extension
    vl.update()
    assert np.abs(world_net(oc_ext)[0] - shape0).max() > 0.05
    assert np.allclose(oc_ext.location, loc_before)
    select([oc_ext])
    assert bpy.ops.spline_surface.regenerate() == {'FINISHED'}
    assert np.allclose(oc_ext.location, loc_before)
    oc_base.scale.z = 1.0
    vl.update()
    # without rounding it is a single sharp wall that follows its source
    bpy.context.scene.cursor.location = (0, 720, 0)
    bpy.ops.spline_surface.add_patch(shape='PLANE', points_u=5, points_v=5)
    sharp = bpy.context.active_object
    assert bpy.ops.spline_surface.flange(source=sharp.name, edge='U0', length=0.3, angle=60.0,
                                         radius=0.0) == {'FINISHED'}
    w2 = bpy.context.active_object
    before = world_net(w2)[0].copy()
    sharp.location.x += 0.5
    vl.update()
    assert np.abs(world_net(w2)[0] - before).max() > 0.4

    # ---- v0.42: Panel Gap measures the clearance between facing panels
    from spline_surface import panelgap
    bpy.context.scene.cursor.location = (0, 800, 0)
    bpy.ops.spline_surface.add_patch(shape='PLANE', points_u=5, points_v=5, size_x=1.0, size_y=1.0)
    left = bpy.context.active_object
    bpy.context.scene.cursor.location = (1.02, 800, 0.004)   # 20 mm to the right, 4 mm proud
    bpy.ops.spline_surface.add_patch(shape='PLANE', points_u=5, points_v=5, size_x=1.0, size_y=1.0)
    right = bpy.context.active_object
    vl.update()
    hidden = [o for o in bpy.data.objects if o.type == 'SURFACE' and o not in (left, right)]
    for o in hidden:
        o.hide_set(True)
    assert bpy.ops.spline_surface.panel_gap() == {'FINISHED'}
    joints = [j for j in panelgap.joints() if {j["a"], j["b"]} == {left.name, right.name}]
    print("panel gap joints", [(j["a"], j["b"], round(j["min"], 4), round(j["max"], 4),
                                round(j["step"], 4)) for j in joints])
    assert len(joints) == 1
    j = joints[0]
    assert abs(j["min"] - 0.02) < 1e-3 and abs(j["max"] - 0.02) < 1e-3 and abs(j["step"] - 0.004) < 1e-3
    right.location.x += 0.01
    vl.update()
    panelgap.refresh(bpy.context)
    j = [j for j in panelgap.joints() if {j["a"], j["b"]} == {left.name, right.name}][0]
    assert abs(j["mean"] - 0.03) < 1e-3, j["mean"]
    assert bpy.ops.spline_surface.panel_gap() == {'FINISHED'} and not panelgap.is_on()
    for o in hidden:
        o.hide_set(False)

    # ---- v0.43: Presets drop in starting panels
    for kind in ('HOOD', 'ROOF', 'DOOR', 'BUMPER'):
        bpy.context.scene.cursor.location = (0, 900, 0)
        before = {o.name for o in bpy.data.objects}
        assert bpy.ops.spline_surface.add_preset(kind=kind) == {'FINISHED'}
        new = [o for o in bpy.data.objects if o.name not in before]
        assert len(new) == 1 and new[0].type == 'SURFACE', (kind, new)
        assert world_net(new[0])[0].shape == (6, 6, 3)
    bpy.context.scene.cursor.location = (0, 920, 0)
    before = {o.name for o in bpy.data.objects}
    assert bpy.ops.spline_surface.add_preset(kind='HOOD_FENDER', radius=0.08) == {'FINISHED'}
    new = [o for o in bpy.data.objects if o.name not in before]
    methods = sorted(json.loads(o[spline_surface.operators.META_KEY])["method"] for o in new)
    print("preset hood+fender", methods)
    assert methods == ["blend", "fillet_trim", "fillet_trim"], methods
    bpy.context.scene.cursor.location = (0, 940, 0)
    before = {o.name for o in bpy.data.objects}
    assert bpy.ops.spline_surface.add_preset(kind='HOOD_FENDER', radius=0.0) == {'FINISHED'}
    assert len([o for o in bpy.data.objects if o.name not in before]) == 2
    for i, kind in enumerate(('TRUNK', 'ROOF_SIDE')):       # v0.74: more joined presets
        bpy.context.scene.cursor.location = (0, 960 + 20 * i, 0)
        before = {o.name for o in bpy.data.objects}
        assert bpy.ops.spline_surface.add_preset(kind=kind, radius=0.05) == {'FINISHED'}
        new = [o for o in bpy.data.objects if o.name not in before]
        methods = sorted(json.loads(o[spline_surface.operators.META_KEY])["method"] for o in new)
        assert methods == ["blend", "fillet_trim", "fillet_trim"], (kind, methods)
    # splitting one fillet member freezes the other, whose trim can no longer be redone
    side = next(o for o in new if json.loads(o[spline_surface.operators.META_KEY])["method"]
                == "fillet_trim" and o.name.startswith("Side"))
    roof = next(o for o in new if o.name.startswith("Roof"))
    select([side])
    assert bpy.ops.spline_surface.split_patch(source=side.name, direction='U', t=0.5) == {'FINISHED'}
    assert json.loads(roof[spline_surface.operators.META_KEY])["method"] == "raw"
    res = spline_surface.live.update_chain([roof.name, side.name], bpy.context)
    assert not res["error"], res

    # ---- v0.44: Blueprints stand a reference drawing at its real size
    import tempfile
    img = bpy.data.images.new("bp_test", 200, 100)
    path = os.path.join(tempfile.gettempdir(), "ss_blueprint_test.png")
    img.filepath_raw = path
    img.file_format = 'PNG'
    img.save()
    for view, check in (
            ('SIDE', lambda c: abs(np.ptp(c[:, 1]) - 4.0) < 1e-4 and abs(c[:, 2].min()) < 1e-4
             and abs(c[:, 2].max() - 2.0) < 1e-4 and abs(np.ptp(c[:, 0])) < 1e-4
             and abs((c[:, 1].min() + c[:, 1].max()) / 2) < 1e-4),
            ('FRONT', lambda c: abs(np.ptp(c[:, 0]) - 4.0) < 1e-4 and abs(c[:, 2].min()) < 1e-4
             and abs(c[:, 2].max() - 2.0) < 1e-4 and abs(np.ptp(c[:, 1])) < 1e-4),
            ('TOP', lambda c: abs(np.ptp(c[:, 0]) - 4.0) < 1e-4 and abs(np.ptp(c[:, 1]) - 2.0) < 1e-4
             and abs(c[:, 1].min() + 1.0) < 1e-4 and abs(np.ptp(c[:, 2])) < 1e-4)):
        assert bpy.ops.spline_surface.add_blueprint(filepath=path, view=view, length=4.0) == {'FINISHED'}
        bp = bpy.context.active_object
        assert bp.type == 'EMPTY' and bp.empty_display_type == 'IMAGE'
        vl.update()
        sz = bp.empty_display_size
        ox, oy = bp.empty_image_offset
        asp = 0.5   # 200 x 100 image: the offset is in units of the displayed width and height
        local = [(ox * sz, oy * sz * asp), ((ox + 1) * sz, oy * sz * asp),
                 ((ox + 1) * sz, (oy + 1) * sz * asp), (ox * sz, (oy + 1) * sz * asp)]
        corners = np.array([np.array(bp.matrix_world @ __import__("mathutils").Vector((x, y, 0.0)))
                            for x, y in local])
        print("blueprint", view, corners.min(0).round(3), corners.max(0).round(3))
        assert check(corners), (view, corners)

    # ---- v0.45: Project Curve lays a curve onto a patch
    bpy.context.scene.cursor.location = (0, 1000, 0)
    bpy.ops.spline_surface.add_patch(shape='DOME', points_u=6, points_v=6, size_x=2.0, size_y=2.0)
    dome = bpy.context.active_object
    proj_src = bezier_curve("proj_line", [(-0.6, 1000.0, 3.0), (0.0, 1000.3, 3.0), (0.6, 1000.0, 3.0)])
    select([proj_src, dome])
    vl.objects.active = dome
    assert bpy.ops.spline_surface.project_curve(curve=proj_src.name, patch=dome.name, mode='Z',
                                                samples=10) == {'FINISHED'}
    proj = bpy.context.active_object
    pl = read_polyline(proj, bpy.context.evaluated_depsgraph_get(), 40)
    dnet, dord = world_net(dome)
    # every point of the new curve lies on the dome
    from spline_surface.core.project import project_points as _pp
    back, _, _ = _pp(dnet, dord, pl)
    print("project curve: max distance from the dome", np.linalg.norm(back - pl, axis=1).max())
    assert np.linalg.norm(back - pl, axis=1).max() < 5e-3
    assert abs(pl[0][0] + 0.6) < 1e-3 and abs(pl[-1][0] - 0.6) < 1e-3   # ends keep their x (along Z)
    assert pl[:, 2].max() < 3.0 and pl[:, 2].min() > -1.0

    # ---- v0.46: Trim to Mesh (prototype) cuts a hole along a closed curve
    bpy.context.scene.cursor.location = (0, 1100, 0)
    bpy.ops.spline_surface.add_patch(shape='DOME', points_u=6, points_v=6, size_x=2.0, size_y=2.0)
    cap = bpy.context.active_object
    circ = bezier_curve("hole_loop", [(0.4, 1100.0, 3.0), (0.0, 1100.4, 3.0), (-0.4, 1100.0, 3.0),
                                      (0.0, 1099.6, 3.0)])
    circ.data.splines[0].use_cyclic_u = True
    select([circ, cap])
    assert bpy.ops.spline_surface.trim_mesh(mode='Z', resolution=40, points=48) == {'FINISHED'}
    cut = bpy.context.active_object
    full_faces = 40 * 40
    xy = np.array([(v.co.x, v.co.y - 1100.0) for v in cut.data.vertices])
    r = np.hypot(xy[:, 0], xy[:, 1])
    print("trim: faces", len(cut.data.polygons), "of", full_faces, "closest vertex to the centre", r.min())
    assert len(cut.data.polygons) < full_faces - 20 and r.min() > 0.3     # the hole is open
    assert r.min() < 0.42                                                  # the ring sits on the outline
    # ---- a window opening built from four Coons strips around the opening (the manual's recipe)
    from spline_surface.seams import shared_seams
    z0 = 1200.0
    P = lambda x, y: (x, z0 + y, 0.0)
    outer = [P(0, 0), P(4, 0), P(4, 3), P(0, 3)]
    inner = [P(1, 0.8), P(3, 0.8), P(3, 2.2), P(1, 2.2)]
    cv = lambda a, b, n: bezier_curve(n, [a, tuple((np.array(a) + np.array(b)) / 2), b])
    outer_c = [cv(outer[i], outer[(i + 1) % 4], "o%d" % i) for i in range(4)]
    inner_c = [cv(inner[i], inner[(i + 1) % 4], "i%d" % i) for i in range(4)]
    conn_c = [cv(outer[i], inner[i], "c%d" % i) for i in range(4)]
    strips = []
    for i in range(4):
        j = (i + 1) % 4
        select([outer_c[i], inner_c[i], conn_c[i], conn_c[j]])
        assert bpy.ops.spline_surface.coons() == {'FINISHED'}, i
        strips.append(bpy.context.active_object)
    vl.update()
    for o in bpy.data.objects:
        if o.type == 'SURFACE' and o not in strips:
            o.hide_set(True)
    ring_seams = [s for s in shared_seams(bpy.context)
                  if s["a"] in {x.name for x in strips} and s["b"] in {x.name for x in strips}]
    print("window frame: strips", len(strips), "seams", len(ring_seams), [s["grade"] for s in ring_seams])
    assert len(ring_seams) == 4 and all(s["grade"] != 'open' for s in ring_seams)
    for o in bpy.data.objects:
        if o.type == 'SURFACE':
            o.hide_set(False)
    # ---- v0.47: To Mesh cuts the pentagons left by welded T-junctions into quads and triangles
    five_q = ring(5, (0, 1300, 0))
    assert bpy.ops.spline_surface.fill_hole(picks=";".join("%s:V0" % o.name for o in five_q))         == {'FINISHED'}
    group_q = list(five_q) + [o for o in bpy.context.selected_objects]
    for flag in (False, True):
        select(group_q)
        assert bpy.ops.spline_surface.to_mesh(quads=flag) == {'FINISHED'}
        me_ = bpy.context.active_object.data
        big = sum(1 for p in me_.polygons if len(p.vertices) > 4)
        print("to mesh quads", flag, "faces", len(me_.polygons), "n-gons", big)
        if flag:
            assert big == 0
    # ---- v0.58: Sweep carries a profile edge along a rail edge and follows both through Live Update
    bpy.context.scene.cursor.location = (0, 1500, 0)
    bpy.ops.spline_surface.add_patch(shape='ARC', points_u=6, points_v=4, bulge=0.4)
    sw_prof = bpy.context.active_object
    bpy.context.scene.cursor.location = (0, 1503, 0)
    bpy.ops.spline_surface.add_patch(shape='DOME', points_u=5, points_v=5)
    sw_rail = bpy.context.active_object
    select([sw_prof, sw_rail])
    assert bpy.ops.spline_surface.sweep(source_a=sw_prof.name, edge_a='U1', source_b=sw_rail.name,
                                        edge_b='V1') == {'FINISHED'}
    sw = bpy.context.active_object
    smeta = json.loads(sw[spline_surface.operators.META_KEY])
    assert smeta["method"] == "sweep" and smeta["sources"] == [sw_prof.name, sw_rail.name]
    def sweep_check():
        from spline_surface.core.sweep import sweep_net
        (Pa, oa), (Pb, ob_) = world_net(sw_prof), world_net(sw_rail)
        want, wo = sweep_net(Pa, oa, 'U1', Pb, ob_, 'V1')
        if json.loads(sw[spline_surface.operators.META_KEY]).get("normal_flip"):
            want = want[::-1]                  # turned over to face like its profile patch
        got, go = world_net(sw)
        assert tuple(go) == tuple(wo) and got.shape == want.shape
        return float(np.abs(got - want).max())
    assert sweep_check() < 1e-5
    assert not spline_surface.operators.hand_edited(sw, smeta)
    sw_rail.scale.z = 2.0                     # the rail moves: the sweep is rebuilt
    vl.update()
    assert sweep_check() < 1e-5
    sw_prof.scale.x = 1.5                     # so does the profile
    vl.update()
    assert sweep_check() < 1e-5
    assert bpy.ops.spline_surface.sweep(source_a=sw_prof.name, edge_a='U1', source_b=sw_rail.name,
                                        edge_b='V1', straight=True) == {'FINISHED'}
    sw = bpy.context.active_object
    assert json.loads(sw[spline_surface.operators.META_KEY]).get("straight") is True
    def straight_check():
        from spline_surface.core.sweep import sweep_net
        (Pa, oa), (Pb, ob_) = world_net(sw_prof), world_net(sw_rail)
        want, _ = sweep_net(Pa, oa, 'U1', Pb, ob_, 'V1', straight=True)
        if json.loads(sw[spline_surface.operators.META_KEY]).get("normal_flip"):
            want = want[::-1]
        return float(np.abs(world_net(sw)[0] - want).max())
    assert straight_check() < 1e-5
    sw_rail.scale.z = 1.2
    vl.update()
    assert straight_check() < 1e-5
    print("sweep follows profile and rail", sw.name)
    # ---- v0.74: Rotate turns the profile with the rail; the recipe keeps it
    assert bpy.ops.spline_surface.sweep(source_a=sw_prof.name, edge_a='U1', source_b=sw_rail.name,
                                        edge_b='V1', rotate=True) == {'FINISHED'}
    sw = bpy.context.active_object
    assert json.loads(sw[spline_surface.operators.META_KEY]).get("rotate") is True
    def rotate_check():
        from spline_surface.core.sweep import sweep_net
        (Pa, oa), (Pb, ob_) = world_net(sw_prof), world_net(sw_rail)
        want, _ = sweep_net(Pa, oa, 'U1', Pb, ob_, 'V1', rotate=True)
        if json.loads(sw[spline_surface.operators.META_KEY]).get("normal_flip"):
            want = want[::-1]
        return float(np.abs(world_net(sw)[0] - want).max())
    assert rotate_check() < 1e-5
    sw_rail.scale.z = 1.4
    vl.update()
    assert rotate_check() < 1e-5
    # ---- v0.61: the straight end stops at a target (plane or edge)
    ops = spline_surface.operators
    far_pt = world_net(sw_prof)[0][-1, -1]
    got_plane = None
    for axis in range(3):
        for delta in (0.7, -0.7):
            value = float(far_pt[axis] + delta)
            assert bpy.ops.spline_surface.sweep(
                source_a=sw_prof.name, edge_a='U1', source_b=sw_rail.name, edge_b='V1', straight=True,
                target_mode='PLANE', target_axis=str(axis), target_value=value) == {'FINISHED'}
            if spline_surface.rebuild.sweep_note is None:
                got_plane = (bpy.context.active_object, axis, value)
                break
        if got_plane:
            break
    assert got_plane, "no plane target reached"
    tp, axis, value = got_plane
    tmeta = json.loads(tp[ops.META_KEY])
    assert tmeta["target"]["kind"] == "plane" and tmeta["target"]["axis"] == axis
    value = tmeta["target"]["value"]
    tnet = world_net(tp)[0]
    assert np.abs(tnet[[0, -1]][:, [0, -1], axis] - value).min() < 1e-5
    # an edge target: the sweep depends on it and follows it
    bpy.context.scene.cursor.location = (0, 1650, 0)
    bpy.ops.spline_surface.add_patch(shape='PLANE')
    tgt = bpy.context.active_object
    assert bpy.ops.spline_surface.sweep(
        source_a=sw_prof.name, edge_a='U1', source_b=sw_rail.name, edge_b='V1', straight=True,
        target_mode='EDGE', target_source=tgt.name, target_edge='V0') == {'FINISHED'}
    te = bpy.context.active_object
    assert json.loads(te[ops.META_KEY])["target"]["source"] == tgt.name
    assert tgt.name in spline_surface.live._inputs(json.loads(te[ops.META_KEY]))
    # a target that cannot be reached falls back to the automatic length with a note
    notes = []
    for far_value in (1e6, -1e6):          # one of the two planes lies behind the straight end
        assert bpy.ops.spline_surface.sweep(
            source_a=sw_prof.name, edge_a='U1', source_b=sw_rail.name, edge_b='V1', straight=True,
            target_mode='PLANE', target_axis=str(axis), target_value=far_value) == {'FINISHED'}
        notes.append(spline_surface.rebuild.sweep_note)
    assert any(n and "Target not used" in n for n in notes), notes
    # ---- v0.60: patches that touch face the same way (Align Normals, new patches, To Mesh)
    def facing(ob):
        n, o = world_net(ob)
        du, dv = n[-1, 0] - n[0, 0], n[0, -1] - n[0, 0]
        return float(np.cross(du, dv)[2])
    bpy.context.scene.cursor.location = (0, 1700, 0)
    bpy.ops.spline_surface.add_patch(shape='PLANE', points_u=4, points_v=4)
    fa = bpy.context.active_object
    bpy.context.scene.cursor.location = (0, 1700 + 4, 0)
    bpy.ops.spline_surface.add_patch(shape='PLANE', points_u=4, points_v=4)
    fb = bpy.context.active_object
    # a bridge between the two comes out facing like its first source
    assert bpy.ops.spline_surface.bridge_edges(source_a=fa.name, edge_a='V1', source_b=fb.name,
                                               edge_b='V0', continuity='G1') == {'FINISHED'}
    fbr = bpy.context.active_object
    assert facing(fbr) * facing(fa) > 0, (facing(fbr), facing(fa))
    # turn the bridge over by hand: Align Normals brings it back (it is built from nothing else's
    # edges), and a rebuild keeps it so
    spline_surface.orienting.turn_over(fbr, bpy.context.scene.spline_surface)
    assert facing(fbr) * facing(fa) < 0
    select([fa, fb, fbr])
    bpy.context.view_layer.objects.active = fa
    r = bpy.ops.spline_surface.align_normals()
    print("align normals", r, [round(facing(o), 2) for o in (fa, fb, fbr)])
    assert facing(fa) * facing(fb) > 0 and facing(fa) * facing(fbr) > 0, "not aligned"
    assert bpy.ops.spline_surface.align_normals() == {'FINISHED'}            # nothing left to do
    assert bpy.ops.spline_surface.regenerate() == {'FINISHED'} and facing(fbr) * facing(fa) > 0
    # a patch that others are built from is not turned; the report says so
    spline_surface.orienting.turn_over(fb, bpy.context.scene.spline_surface)
    assert bpy.ops.spline_surface.align_normals() == {'FINISHED'}
    assert facing(fb) * facing(fa) < 0
    spline_surface.orienting.turn_over(fb, bpy.context.scene.spline_surface)
    # To Mesh: one consistent winding across the welded patches
    select([fa, fbr])
    assert bpy.ops.spline_surface.to_mesh() == {'FINISHED'}
    me_f = bpy.context.active_object.data
    zs = [p.normal.z for p in me_f.polygons]
    assert all(z > 0 for z in zs) or all(z < 0 for z in zs), "mixed winding"
    # ---- v0.87: Flip Normals turns a lone patch over and the recipe keeps it
    settings = bpy.context.scene.spline_surface
    bpy.context.scene.cursor.location = (0, 1720, 0)
    bpy.ops.spline_surface.add_patch(shape='DOME', points_u=4, points_v=4)
    fp = bpy.context.active_object
    before = facing(fp)
    select([fp])
    assert bpy.ops.spline_surface.flip_normals() == {'FINISHED'}
    assert facing(fp) * before < 0, "not flipped"
    assert json.loads(fp[spline_surface.operators.META_KEY]).get("normal_flip") is True
    assert bpy.ops.spline_surface.regenerate() == {'FINISHED'} and facing(fp) * before < 0, "rebuild lost the flip"
    assert bpy.ops.spline_surface.flip_normals() == {'FINISHED'} and facing(fp) * before > 0
    # a patch only a bridge is built from turns (v0.95.21); the bridge keeps facing its way
    fa_before, fbr_before = facing(fa), facing(fbr)
    select([fa])
    assert bpy.ops.spline_surface.flip_normals() == {'FINISHED'} and facing(fa) * fa_before < 0
    assert facing(fbr) * fbr_before > 0
    assert bpy.ops.spline_surface.flip_normals() == {'FINISHED'} and facing(fa) * fa_before > 0
    # one that something else is built from stays as it is (their edge names would move)
    assert bpy.ops.spline_surface.extend_edge(source=fa.name, edge='U0', length=0.5,
                                              continuity='G1') == {'FINISHED'}
    select([fa])
    assert bpy.ops.spline_surface.flip_normals() == {'FINISHED'} and facing(fa) == fa_before
    # a hand-edited patch flips and stays hand-edited (Live Update must not overwrite it)
    from spline_surface.recipe import hand_edited
    fp.data.splines[0].points[5].co.z += 0.3
    meta_fp = json.loads(fp[spline_surface.operators.META_KEY])
    assert hand_edited(fp, meta_fp)
    before = facing(fp)
    select([fp])
    assert bpy.ops.spline_surface.flip_normals() == {'FINISHED'} and facing(fp) * before < 0
    assert hand_edited(fp, json.loads(fp[spline_surface.operators.META_KEY])), "hand edit forgotten"
    # new lone patches (Loft, Coons, Network) face the viewer; without a viewport nothing changes
    from types import SimpleNamespace
    from mathutils import Quaternion
    from spline_surface.orienting import face_viewer
    def view_from(q):
        return SimpleNamespace(space_data=SimpleNamespace(type='VIEW_3D', region_3d=SimpleNamespace(view_rotation=q)))
    above = Quaternion()                                  # looking down -Z: the viewer is at +Z
    below = Quaternion((1, 0, 0), np.pi)                  # looking up: the viewer is at -Z
    bpy.context.scene.cursor.location = (0, 1730, 0)
    bpy.ops.spline_surface.add_patch(shape='PLANE', points_u=4, points_v=4)
    vp = bpy.context.active_object
    for q, sign in ((above, 1), (below, -1), (above, 1)):
        face_viewer(view_from(q), [vp], settings)
        assert -facing(vp) * sign > 0, ("does not face the viewer", sign, facing(vp))
    assert face_viewer(SimpleNamespace(space_data=None), [vp], settings) is False
    print("flip normals / face viewer ok")
    match_links_far_move()
    refine_keeps_following()
    fillet_twice_radius()
    to_mesh_cusped_fill()
    fill_cusp_cross_g2()
    bridge_via_curves()
    insert_via_curve()
    even_gap_follows()
    split_keeps_links()
    deferred_rebuilds()
    duplicate_edges_to_coons()
    curve_points_keep_shape()
    split_curve_points()
    fill_rounded_rect()
    fill_pipe_cross()
    fill_pipe_cross_gaps()
    fill_tube_branch()
    fill_tube_slanted_arm()
    flange_outside_faces()
    bridge_round_bends()
    fill_concave_l()
    fill_dome_pentagon()
    curve_shaping_ops()
    curve_attach_ends()
    curve_marks_and_panel()
    curve_making_ops()
    far_from_origin_keeps_g2()
    split_ngons_no_slivers()
    scene_full_copy()           # last: switches the context scene
    handlers_survive_file_load()  # after it: loads an empty file
    spline_surface.unregister()
    print("ALL OK")


try:
    run()
except Exception:
    traceback.print_exc()
    sys.exit(1)
