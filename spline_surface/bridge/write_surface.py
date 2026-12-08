"""Write a Bezier control net into a Blender NURBS surface.

The Python API cannot set a surface spline's V point count directly. When
some surface in the file already has a grid of the right size, its data is
copied (no operators involved); otherwise a single U row is created and
extruded in edit mode until the grid has the right size. Either way every
point is then overwritten.
"""
import math

import bpy


def _template(name, nu, nv):
    """A copy of some plain surface datablock with an nu x nv grid, or None."""
    for t in bpy.data.curves:
        if (t.users == 0 or not isinstance(t, bpy.types.SurfaceCurve) or len(t.splines) != 1
                or t.shape_keys is not None or t.animation_data is not None or t.is_editmode):
            continue
        sp = t.splines[0]
        if (sp.point_count_u, sp.point_count_v) != (nu, nv):
            continue
        cu = t.copy()
        cu.name = name
        cu.materials.clear()
        return cu
    return None


def place(net):
    """Where a new patch's origin goes: the middle of its control points, on a
    1/1024 grid so float32 (an object's location) holds it exactly."""
    import numpy as np
    pts = np.asarray(net, dtype=float).reshape(-1, 3)
    return np.round(0.5 * (pts.min(0) + pts.max(0)) * 1024.0) / 1024.0


def preview_resolution(n, resolution):
    """Blender draws a NURBS surface with `resolution` points per control point,
    so a fill patch of 21 x 21 points at 12 made 63,000 vertices (a pipe cross
    with its fills about a million, re-made on every move of Live Update).
    Patches of up to 6 points a side keep `resolution`; with more, the
    resolution drops so a side gets about as many as a 6-point one (v0.95.8)."""
    return int(min(resolution, max(2, math.ceil(resolution * 6.0 / max(n, 1)))))


def build_surface_data(name, net, resolution=12, orders=None, origin=None):
    """Create SURFACE curve data from a control net of shape (nu, nv, 3).

    `orders` = (order_u, order_v); None means a single-span Bezier patch
    (order = point count). Endpoint is always on.

    origin: None writes the net as given (the object's own space). 'centre' or
    a point writes it relative to that point (in double precision), for a new
    object that new_patch_object places there. Blender keeps control points in
    float32 (about 1e-7 of their size): a patch far from the world origin,
    written in world space, lost enough for its curvature to read wrong at
    seams (a G2 seam 15 units out graded G1).
    """
    import numpy as np
    net = np.asarray(net, dtype=float)
    o = None
    if origin is not None:
        o = place(net) if isinstance(origin, str) else np.asarray(origin, dtype=float)
        net = net - o
    nu, nv = net.shape[0], net.shape[1]
    ku, kv = orders or (nu, nv)
    if max(ku, kv) > 6:
        raise ValueError("Blender NURBS order is limited to 6 (degree 5)")
    cu = _template(name, nu, nv) or _extruded(name, nu, nv)
    sp = cu.splines[0]
    assert (sp.point_count_u, sp.point_count_v) == (nu, nv)
    co = [0.0] * (4 * nu * nv)
    for j in range(nv):
        for i in range(nu):
            x, y, z = net[i, j]
            k = 4 * (j * nu + i)
            co[k:k + 4] = (x, y, z, 1.0)
    sp.points.foreach_set("co", co)
    sp.points.foreach_set("hide", [False] * (nu * nv))
    sp.use_cyclic_u = sp.use_cyclic_v = False
    sp.use_bezier_u = sp.use_bezier_v = False
    sp.order_u, sp.order_v = ku, kv
    sp.use_endpoint_u = sp.use_endpoint_v = True
    sp.resolution_u = preview_resolution(nu, resolution)
    sp.resolution_v = preview_resolution(nv, resolution)
    sp.use_smooth = True
    sp.material_index = 0
    if o is not None:
        cu["ss_origin"] = [float(x) for x in o]
    elif "ss_origin" in cu:     # copied from a template that never got its object
        del cu["ss_origin"]
    return cu


def new_patch_object(name, cu):
    """A new object for surface data from build_surface_data, placed at the
    origin the data was written around."""
    ob = bpy.data.objects.new(name, cu)
    o = cu.get("ss_origin")
    if o is not None:
        from mathutils import Matrix
        # matrix_world too: location alone only reaches it at the next depsgraph
        # update, and the recipe's fingerprint is read (world space) before that
        ob.matrix_world = Matrix.Translation(tuple(o))
        del cu["ss_origin"]
    return ob


def _extruded(name, nu, nv):
    """New surface data with an nu x nv grid, grown by extruding in edit mode."""
    cu = bpy.data.curves.new(name, 'SURFACE')
    sp = cu.splines.new('NURBS')
    sp.points.add(nu - 1)
    for pt in sp.points:
        pt.select = True

    tmp = bpy.data.objects.new("_ss_tmp", cu)
    scene = bpy.context.scene
    scene.collection.objects.link(tmp)
    view_layer = bpy.context.view_layer
    prev_active = view_layer.objects.active
    prev_sel = [o for o in view_layer.objects if o.select_get()]
    try:
        for o in prev_sel:
            o.select_set(False)
        view_layer.objects.active = tmp
        tmp.select_set(True)
        bpy.ops.object.mode_set(mode='EDIT')
        for _ in range(nv - 1):
            bpy.ops.curve.extrude(mode='TRANSLATION')
        bpy.ops.object.mode_set(mode='OBJECT')
    finally:
        bpy.data.objects.remove(tmp)
        for o in prev_sel:
            if o.name in view_layer.objects:
                o.select_set(True)
        if prev_active and prev_active.name in view_layer.objects:
            view_layer.objects.active = prev_active
    return cu


def read_surface_net(cu):
    """Inverse of build_surface_data: control net of the first spline."""
    return read_spline_net(cu.splines[0])[0]


def read_spline_net(sp):
    """(net (nu, nv, 3), weights (nu, nv)) of a surface spline."""
    import numpy as np

    nu, nv = sp.point_count_u, sp.point_count_v
    co = np.array([p.co[:] for p in sp.points]).reshape(nv, nu, 4).transpose(1, 0, 2)
    return co[..., :3].copy(), co[..., 3].copy()


def check_patch(ob):
    """Validate a surface object for the patch tools; returns its (order_u, order_v).

    Accepts single- and multi-span NURBS with Endpoint on in both directions.
    Raises ValueError naming exactly what does not fit.
    """
    import numpy as np

    if not ob.data.splines:
        raise ValueError("%s: surface has no splines" % ob.name)
    sp = ob.data.splines[0]
    problems = []
    for axis in ("u", "v"):
        n = getattr(sp, "point_count_" + axis)
        k = getattr(sp, "order_" + axis)
        if n < 2:
            problems.append("only %d point in %s (a single curve, not a surface: extrude it "
                            "or use Add Patch)" % (n, axis.upper()))
        elif k > n:
            problems.append("order %s is %d but only %d points" % (axis.upper(), k, n))
        if getattr(sp, "use_cyclic_" + axis):
            problems.append("%s is cyclic" % axis.upper())
        if not getattr(sp, "use_endpoint_" + axis):
            problems.append("Endpoint %s is off (turn it on so the surface reaches its edges)"
                            % axis.upper())
        if getattr(sp, "use_bezier_" + axis) and n != k:
            problems.append("Bezier %s is on with %d points / order %d (turn it off)"
                            % (axis.upper(), n, k))
    if not np.allclose(read_spline_net(sp)[1], 1.0):
        problems.append("control point weights are not all 1")
    if problems:
        raise ValueError("%s: %s" % (ob.name, "; ".join(problems)))
    return (sp.order_u, sp.order_v)
