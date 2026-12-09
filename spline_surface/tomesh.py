"""To Mesh: sample patches at a uniform density and weld them into one mesh."""
import bpy
import numpy as np

from .core.orient import facing_flips, flip_net
from .core.meshing import chord_allowance, segment_counts, t_junctions
from .core.nurbs import eval_points
from . import zebra
from .recipe import world_net


def _stitch_t_junctions(bm, dist, which=None):
    """Split boundary edges where another patch's boundary vertex sits on them,
    so the following merge closes the seam (`which`: the face layer of patch
    ids, so no vertex joins its own patch's edge). Returns the number of splits."""
    import bmesh
    bm.verts.index_update()
    verts = list(bm.verts)
    boundary = [e for e in bm.edges if e.is_boundary]
    if not boundary:
        return 0
    P = np.array([v.co for v in verts])
    E = np.array([[e.verts[0].index, e.verts[1].index] for e in boundary])
    candidates = sorted({v.index for e in boundary for v in e.verts})
    edge_patch = vert_patches = None
    if which is not None:
        edge_patch = [e.link_faces[0][which] for e in boundary]
        vert_patches = {i: {f[which] for f in verts[i].link_faces} for i in candidates}
    count = 0
    for row, items in t_junctions(P, E, candidates, dist, chord_allowance(P, E),
                                  edge_patch, vert_patches).items():
        start, end = boundary[row].verts
        edge = boundary[row]
        prev = 0.0
        for f, vi in items:
            _, new = bmesh.utils.edge_split(edge, start, (f - prev) / (1.0 - prev))
            new.co = verts[vi].co
            edge = next(e for e in new.link_edges if end in e.verts)
            start, prev = new, f
            count += 1
    return count


def _split_ngons(bm):
    """Cut faces with more than four corners into quads and triangles.

    Stitching a T-junction turns a quad into a pentagon (or worse). Each such
    face is cut from its straightest corner (the stitched vertex) to a far
    corner, so the leftovers are quads and triangles. Returns the number of cuts.
    """
    import bmesh
    cuts = 0
    # the faces still to cut, kept as a list: looking for the next one among all
    # faces after every cut took most of To Mesh's time on the body sample (v0.95.5)
    todo = [f for f in bm.faces if len(f.verts) > 4]
    for _ in range(10 * len(bm.faces) + 10):
        face = None
        while todo:
            f = todo.pop()
            if f.is_valid and len(f.verts) > 4:
                face = f
                break
        if face is None:
            break
        loops = list(face.loops)
        n = len(loops)
        best, best_i = 2.0, 0
        for i, loop in enumerate(loops):
            a = loops[i - 1].vert.co - loop.vert.co
            b = loops[(i + 1) % n].vert.co - loop.vert.co
            cosang = a.dot(b) / max(a.length * b.length, 1e-30)    # -1 for a straight corner
            if cosang < best:
                best, best_i = cosang, i
        # The far corner whose cut leaves both parts the best shape: with several
        # stitched vertices in a row, the opposite corner can sit on that same
        # straight side, and the cut then splits off a face of collinear
        # vertices (area 0: To Mesh made one on the body sample).
        pts = [lp.vert.co for lp in loops]

        def area(idx):
            s = pts[idx[-1]].cross(pts[idx[0]])
            for a, b in zip(idx, idx[1:]):
                s = s + pts[a].cross(pts[b])
            return 0.5 * s.length
        def shape(idx):
            # area against the perimeter squared: 0 for a sliver of (nearly)
            # collinear vertices. Several stitched vertices in a row along a
            # curved seam leave slivers whose area passes any fixed share; one
            # of them stands across the surface and turned the vertex normals
            # beside it 45 deg (the bench's corner_unequal, v0.95.17)
            per = sum((pts[b] - pts[a]).length for a, b in zip(idx, idx[1:] + idx[:1]))
            return area(idx) / max(per * per, 1e-30)
        j, j_shape = None, 0.0
        for k in range(2, n - 1):
            jj = (best_i + k) % n
            one = [(best_i + s) % n for s in range(k + 1)]
            two = [(best_i + k + s) % n for s in range(n - k + 1)]
            q = min(shape(one), shape(two)) * (1.0 - 1e-3 * abs(k - n // 2))   # ties: the opposite
            if q > j_shape:
                j, j_shape = jj, q
        if j is None:
            j = (best_i + n // 2) % n
        try:
            new_face, _ = bmesh.utils.face_split(face, loops[best_i].vert, loops[j].vert)
        except (ValueError, RuntimeError):
            break
        todo += [f for f in (face, new_face) if f is not None and f.is_valid and len(f.verts) > 4]
        cuts += 1
    return cuts


def _edge_clusters(edges):
    """Groups of the given edges that touch each other (share a vertex)."""
    pool, out = set(edges), []
    while pool:
        stack = [pool.pop()]
        group = []
        while stack:
            x = stack.pop()
            group.append(x)
            for v in x.verts:
                for y in v.link_edges:
                    if y in pool:
                        pool.discard(y)
                        stack.append(y)
        out.append(group)
    return out


def _close_cusps(bm, dist):
    """Collapse the slivers left at the tip of a cusp (a hole's sides meeting
    tangent, filled by Fill Hole). There the wedge between the sides is narrower
    than the mesh's spacing: the three patches' rows pile up into edges with
    three or more faces, faces turned the wrong way and small holes.

    Only small clusters of such edges count as a tip (a moulding sharing a seam
    with two panels makes a long chain of them, which is left as it is and
    marked), and only holes right next to a tip. Their vertices and their
    neighbours are merged at a share of the edges around them, a little more
    each time until the tip is clean. Returns the number of tips found."""
    import bmesh
    if not bm.edges:
        return 0
    spacing = float(np.median([e.calc_length() for e in bm.edges]))

    def tips_now(centres):
        tips = []
        for group in _edge_clusters([e for e in bm.edges if len(e.link_faces) > 2]):
            pts = np.array([v.co for x in group for v in x.verts])
            if np.ptp(pts, axis=0).max() <= 2.0 * spacing:
                tips += group
                centres.append(pts.mean(0))
        if centres:
            C = np.array(centres)
            for loop in _edge_clusters([e for e in bm.edges if e.is_boundary]):
                pts = np.array([v.co for x in loop for v in x.verts])
                if (np.ptp(pts, axis=0).max() <= 2.0 * spacing
                        and np.linalg.norm(C - pts.mean(0), axis=1).min() <= 3.0 * spacing):
                    tips += loop
        return tips

    centres = []
    tips = tips_now(centres)
    found = len(centres)
    for share in CUSP_MERGE:
        for _ in range(4):
            if not tips:
                return found
            verts = {v for e in tips for v in e.verts}
            verts |= {w for v in list(verts) for e in v.link_edges for w in e.verts}
            lengths = [e.calc_length() for v in verts for e in v.link_edges]
            before = len(bm.verts)
            bmesh.ops.remove_doubles(bm, verts=list(verts),
                                     dist=max(dist, share * float(np.median(lengths))))
            bmesh.ops.dissolve_degenerate(bm, dist=dist, edges=bm.edges)
            tips = tips_now(centres)
            if len(bm.verts) == before:
                break
    return found


CUSP_MERGE = (0.5, 0.75, 1.0)   # _close_cusps: merge distances tried, of the edges around a tip


NON_MANIFOLD = "non_manifold"   # point attribute / vertex group: where 3+ patches share an edge


def weld_mesh(name, surfaces, resolution, context=None, quads=True, curve_detail=0, crowd=None):
    """One mesh of all patches, sampled uniformly and welded along shared edges.

    Each patch gets segments in proportion to its size (the longest side
    gets `resolution`), so the density is even across big and small patches.
    Patches that share a whole edge get the same count along it and share
    its parametrisation, so their seam vertices meet. Where a
    long edge meets two shorter patches (Fill Hole around a centre, a split
    neighbour), the short side's extra vertices are stitched into the long
    side's edges so the seam still closes.
    With `quads`, the pentagons the stitching leaves are cut into quads and triangles.
    Returns (mesh, fallback_names): fallback_names lists patches that weren't
    a clean control net and so used Blender's own tessellation instead.
    With a list `crowd`, it gets, for every edge shared by three or more
    patches, the set of their indices in `surfaces` (and their areas as the
    last item: {index: area}).
    """
    import bmesh
    bm = bmesh.new()
    which = bm.faces.layers.int.new("patch")
    size = 0.0
    fallback = []
    patches = []
    owners = []
    for k, ob in enumerate(surfaces):
        try:
            patches.append(world_net(ob))
            owners.append(k)
        except ValueError:
            # Not a clean patch: fall back to Blender's own tessellation.
            # Its vertex layout generally won't match a neighbour's uniform
            # sampling, so this seam may not fully weld below.
            fallback.append(ob.name)
            dg = (context or bpy.context).evaluated_depsgraph_get()
            me = bpy.data.meshes.new_from_object(ob.evaluated_get(dg))
            me.transform(ob.matrix_world)
            bm.from_mesh(me)
            bpy.data.meshes.remove(me)
    for f in bm.faces:              # Blender's own tessellation (above): no patch of ours
        f[which] = -1
    # patches that touch face the same way, so the mesh's faces do too
    flips = facing_flips(patches, min((context or bpy.context).scene.spline_surface.gap_tolerance, 0.02))
    patches = [(flip_net(net), orders) if f else (net, orders) for (net, orders), f in zip(patches, flips)]
    for k, (net, orders), (nu, nv) in zip(owners, patches,
                                          segment_counts(patches, resolution, curve_detail=curve_detail)):
        size = max(size, np.ptp(net.reshape(-1, 3), axis=0).max())
        U, V = np.meshgrid(np.linspace(0.0, 1.0, nu + 1), np.linspace(0.0, 1.0, nv + 1),
                           indexing="ij")
        pts = eval_points(net, orders, U.ravel(), V.ravel()).reshape(nu + 1, nv + 1, 3)
        verts = [[bm.verts.new(p) for p in row] for row in pts]
        for i in range(nu):
            for j in range(nv):
                f = bm.faces.new((verts[i][j], verts[i][j + 1], verts[i + 1][j + 1], verts[i + 1][j]))   # Blender's front side
                f[which] = k
    dist = 1e-4 * max(size, 1e-3)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=dist)
    if _stitch_t_junctions(bm, dist, which):
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=dist)
    bmesh.ops.dissolve_degenerate(bm, dist=dist, edges=bm.edges)
    _close_cusps(bm, dist)
    if quads:
        _split_ngons(bm)
    for f in bm.faces:
        f.smooth = True
    # Edges where three or more patches meet (a moulding on a seam, a flange off
    # a joint) cannot be one surface: mark their vertices so they can be found.
    crowded = {v.index for e in bm.edges if len(e.link_faces) > 2 for v in e.verts}
    if crowd is not None:
        for e in bm.edges:
            if len(e.link_faces) > 2:
                crowd.append({f[which] for f in e.link_faces if f[which] >= 0}
                             | ({-1} if any(f[which] < 0 for f in e.link_faces) else set()))
        areas = {}
        for f in bm.faces:
            areas[f[which]] = areas.get(f[which], 0.0) + f.calc_area()
        crowd.append(areas)
    bm.faces.layers.int.remove(which)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    if crowded:
        attr = me.attributes.new(NON_MANIFOLD, 'BOOLEAN', 'POINT')
        for i in crowded:
            attr.data[i].value = True
    return me, fallback


class SS_OT_to_mesh(bpy.types.Operator):
    bl_idname = "spline_surface.to_mesh"
    bl_label = "To Mesh"
    bl_description = ("Create a mesh of the selected surfaces at the given resolution, "
                      "welded into one object by default")
    bl_options = {'REGISTER', 'UNDO'}

    weld: bpy.props.BoolProperty(
        name="Weld", default=True,
        description="Join all patches into one mesh and merge the seams")
    quads: bpy.props.BoolProperty(
        name="Quads", default=True,
        description="Cut the pentagons that welded seams leave into quads and triangles "
                    "(so the mesh subdivides cleanly)")
    separate: bpy.props.BoolProperty(
        name="Separate Extras", default=False,
        description="Where three or more patches share an edge (a moulding on a seam, a "
                    "flange off a joint), put the smallest of them into a second mesh, so "
                    "the main one is manifold")

    @classmethod
    def poll(cls, context):
        return context.mode == 'OBJECT' and any(
            o.type == 'SURFACE' for o in context.selected_objects)

    def execute(self, context):
        settings = context.scene.spline_surface
        surfaces = [o for o in context.selected_objects if o.type == 'SURFACE']
        created = []
        weld_fallback = []
        crowded, moved = 0, []
        if self.weld:
            groups = [surfaces]
            if self.separate:
                crowd = []
                me, _ = weld_mesh("_probe", surfaces, settings.mesh_resolution, context,
                                  self.quads, settings.curve_detail, crowd=crowd)
                bpy.data.meshes.remove(me)
                out = extras(crowd)
                if out:
                    moved = [surfaces[k] for k in sorted(out)]
                    groups = [[o for o in surfaces if o not in moved], moved]
            for gi, group in enumerate(groups):
                me, fb = weld_mesh(group[0].name + ("_mesh" if gi == 0 else "_extras"), group,
                                   settings.mesh_resolution, context, self.quads,
                                   settings.curve_detail)
                weld_fallback += fb
                for ob in group:
                    for mat in zebra.real_materials(ob):
                        if mat is not None and mat.name not in me.materials:
                            me.materials.append(mat)
                mob = bpy.data.objects.new(me.name, me)
                context.collection.objects.link(mob)
                created.append(mob)
                crowded += mark_crowded(mob)
        else:
            for ob in surfaces:
                for sp in ob.data.splines:
                    sp.resolution_u = sp.resolution_v = settings.mesh_resolution
            depsgraph = context.evaluated_depsgraph_get()
            for ob in surfaces:
                mesh = bpy.data.meshes.new_from_object(ob.evaluated_get(depsgraph))
                mesh.name = ob.name + "_mesh"
                mob = bpy.data.objects.new(mesh.name, mesh)
                mob.matrix_world = ob.matrix_world
                context.collection.objects.link(mob)
                created.append(mob)
        for o in context.selected_objects:
            o.select_set(False)
        for mob in created:
            mob.select_set(True)
        context.view_layer.objects.active = created[0] if self.weld else created[-1]
        msg = "Created %d mesh object(s)" % len(created)
        if moved:
            msg += "; on their own (they shared edges with two others): " + ", ".join(
                o.name for o in moved)
        if self.weld and crowded:
            msg += ("; %d vertices sit on edges shared by three or more patches (not manifold): "
                    "see the '%s' vertex group%s" % (
                        crowded, NON_MANIFOLD,
                        "" if self.separate else ", or turn on Separate Extras"))
        if weld_fallback:
            self.report({'WARNING'}, msg + "; not a clean patch, seam may not be welded: "
                        + ", ".join(weld_fallback))
        elif self.weld and crowded:
            self.report({'WARNING'}, msg)
        else:
            self.report({'INFO'}, msg)
        return {'FINISHED'}


def extras(crowd):
    """The patches to take out so no edge is shared by more than two: at each
    such edge, the smallest of its patches first (a moulding, a flange off a
    joint), until every edge is left with two. `crowd` as weld_mesh fills it.
    Returns a set of indices into the welded surfaces."""
    if not crowd:
        return set()
    *edges, areas = crowd
    out = set()
    while True:
        left = [e - out for e in edges]
        busy = [e for e in left if len(e) > 2]
        if not busy:
            return out - {-1}
        pool = set().union(*busy) - {-1}
        if not pool:
            return out
        out.add(min(pool, key=lambda k: (areas.get(k, 0.0), k)))


def mark_crowded(ob):
    """Copy weld_mesh's non-manifold marks into a vertex group. Returns the count."""
    attr = ob.data.attributes.get(NON_MANIFOLD)
    if attr is None:
        return 0
    idx = [i for i, a in enumerate(attr.data) if a.value]
    ob.data.attributes.remove(attr)      # first: a vertex group may not share its name
    if idx:
        ob.vertex_groups.new(name=NON_MANIFOLD).add(idx, 1.0, 'REPLACE')
    return len(idx)


classes = (SS_OT_to_mesh,)
