"""Fill Hole bench: build a set of holes, fill them, measure, render, report.

    py tools/fill_bench.py                       # every case, with zebra renders
    py tools/fill_bench.py cross_equal tee       # only these cases
    py tools/fill_bench.py --no-render           # numbers only (faster)
    py tools/fill_bench.py --layout RADIAL       # every hole with this Layout (AUTO, GRID, RADIAL, QUAD)
    py tools/fill_bench.py --compare bench/fill/results_old.json
    py tools/fill_bench.py --save-baseline       # keep these numbers as the baseline

Results go to bench/fill/ (not in git): results.json, report.html, one zebra
image and one .blend per case. Each number is shown next to the baseline's in
brackets (tools/fill_bench_baseline.json, in git; or the results.json given with
--compare) where they differ, so a change to Fill Hole can be judged on the same
holes every time.

Each case is built from raw patches (and curves) in an empty scene, filled with
Fill Hole at its defaults (G2, Auto, Tension 1), then measured:
  parts      how many patches the fill made
  seam_out   worst angle (deg) between the fill and the patches around it
  seam_in    worst angle (deg) between the fill's own patches (and between two
             fills sharing a curve)
  gap        worst gap at any seam, relative to the hole's size
  ripple     curvature ripple inside the fill: the largest Laplacian of the mean
             curvature on a 41 x 41 parameter grid per patch (its outer ring left
             out), times the hole's size, so it has no unit
  curv_out   worst curvature mismatch across the seams with the patches around
             the fill (G2), sampled from 10% to 90% along each seam (the very
             tips of a cusp have no normal), relative to the neighbour's
             curvature (or to 1 / the hole's size where that is flatter)
  curv_in    the same between the fill's own patches (a ridge or a flat band along
             the spokes of a fill split around a centre shows here)
  band       a ridge along the fill's own seams (the spokes of a fill split around
             a centre): how far the curvature across a seam, just beside it
             (3% to 8% of the patch in), strays from the line between its value
             on the seam and 30% in, times the hole's size. 0 is a smooth profile;
             test-11 filled from the pipe ends showed about 4
  shape      holes cut out of a known surface: the fill's largest distance from
             that surface, relative to the hole's size (0 = it rebuilt the surface)
  mesh_wrong / mesh_tris / mesh_normal
             To Mesh of the whole case: edges whose two faces turn against each
             other, triangles, and the worst vertex normal against the surface (deg)
Lower is better everywhere. A case whose fill fails records the error instead.

This file runs twice: from the command line it starts Blender on itself; inside
Blender (bpy importable) it does the work.
"""
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "bench", "fill")
BASELINE = os.path.join(ROOT, "tools", "fill_bench_baseline.json")

try:
    import bpy  # noqa: F401
    IN_BLENDER = True
except ImportError:
    IN_BLENDER = False


# ---------------------------------------------------------------- launcher

def launch():
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    from run_tests import find_blender
    args = sys.argv[1:]
    os.makedirs(OUT, exist_ok=True)
    cmd = [find_blender(), "-b", "--factory-startup", "--python", os.path.abspath(__file__), "--"] + args
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
                          errors="replace")
    lines = (proc.stdout + proc.stderr).splitlines()
    table = [ln[6:] for ln in lines if ln.startswith("BENCH ")]
    if not table:
        print("\n".join(lines[-40:]))
        sys.exit(1)
    print("\n".join(table))
    print("(%.0fs)  report: %s" % (time.time() - t0, os.path.join(OUT, "report.html")))


# ---------------------------------------------------------------- inside Blender

def run_in_blender():
    import math
    import traceback

    import bmesh
    import mathutils
    import numpy as np

    sys.path.insert(0, ROOT)
    import spline_surface
    from spline_surface.bridge.write_surface import build_surface_data, new_patch_object
    from spline_surface.core.bezier import bernstein
    from spline_surface.core.fill import side_from_patch
    from spline_surface.core.nurbs import eval_points
    from spline_surface.matching import measure_seams
    from spline_surface.operators import world_net
    from spline_surface.recipe import raw_meta, store_meta
    from spline_surface.tomesh import weld_mesh

    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    render = "--no-render" not in argv
    compare = BASELINE if os.path.exists(BASELINE) else None
    given = None
    if "--compare" in argv:
        compare = given = argv[argv.index("--compare") + 1]
    layout = argv[argv.index("--layout") + 1] if "--layout" in argv else 'AUTO'
    wanted = [a for a in argv if not a.startswith("--") and a not in (given, layout)]

    spline_surface.register()
    scene = bpy.context.scene
    settings = scene.spline_surface
    settings.live_update = False

    T = np.linspace(0.0, 1.0, 15)
    PINV = np.linalg.pinv(bernstein(5, T))

    # ------------------------------------------------------------ building blocks

    def clear():
        for o in list(bpy.data.objects):
            bpy.data.objects.remove(o)
        for m in list(bpy.data.meshes):
            bpy.data.meshes.remove(m)

    def patch(name, X, Y, Z):
        """A raw quintic patch fitted to 15 x 15 samples (rows: first parameter)."""
        net = np.stack([PINV @ C @ PINV.T for C in (X, Y, Z)], -1)
        # the first and last rows from their own samples: exact where those run
        # straight (a pipe's seam lines), so neighbouring halves meet there
        for row in (0, -1):
            net[row] = np.stack([PINV @ C[row] for C in (X, Y, Z)], -1)
        cu = build_surface_data(name, net, 24, (6, 6), origin='centre')
        ob = new_patch_object(name, cu)
        scene.collection.objects.link(ob)
        store_meta(ob, raw_meta(net, (6, 6)))
        return ob

    def conic(name, p0, p1, p2, w):
        """A rational quadratic curve (a circular arc when w = cos of half its turn)."""
        cu = bpy.data.curves.new(name, 'CURVE')
        cu.dimensions = '3D'
        sp = cu.splines.new('NURBS')
        sp.points.add(2)
        for p, co, wt in zip(sp.points, (p0, p1, p2), (1.0, w, 1.0)):
            p.co = tuple(float(c) for c in co) + (wt,)
        sp.order_u, sp.use_endpoint_u = 3, True
        ob = bpy.data.objects.new(name, cu)
        scene.collection.objects.link(ob)
        return ob

    def line(name, p0, p1):
        return conic(name, p0, 0.5 * (np.asarray(p0) + np.asarray(p1)), p1, 1.0)

    def nearest_edge(ob, a, b):
        """The edge name of patch `ob` whose ends lie at points a and b."""
        P, orders = world_net(ob)
        best = None
        for e in ("U0", "U1", "V0", "V1"):
            R = side_from_patch(P, orders, e)[0][0]
            d = min(np.linalg.norm(R[0] - a) + np.linalg.norm(R[-1] - b),
                    np.linalg.norm(R[0] - b) + np.linalg.norm(R[-1] - a))
            if best is None or d < best[0]:
                best = (d, e)
        return best[1]

    # ------------------------------------------------------------ pipe junctions

    def junction(angles_deg, radii, fillet=1.0, length=4.0):
        """Pipes leaving the origin along `angles_deg` (in the xy plane), each in an
        upper and a lower half (the halves of every other pipe turned over, as the
        Loft of test-11 left them). Neighbouring pipes are joined at z = 0 by a
        crotch curve (a conic tangent to both pipes' side lines; a straight line
        where those run parallel). Two holes: upper and lower."""
        n = len(angles_deg)
        dirs = [np.array([math.cos(math.radians(a)), math.sin(math.radians(a))]) for a in angles_deg]
        perp = [np.array([-d[1], d[0]]) for d in dirs]
        order = sorted(range(n), key=lambda i: angles_deg[i])
        # the side line of pipe i on its left (+perp) and right (-perp)
        def meet(i, j):
            """Where pipe i's left side line meets pipe j's right side line (j next
            counter-clockwise), as distances along each pipe; None if parallel."""
            pi, di = radii[i] * perp[i], dirs[i]
            pj, dj = -radii[j] * perp[j], dirs[j]
            A = np.array([di, -dj]).T
            if abs(np.linalg.det(A)) < 1e-9:
                return None
            s, t = np.linalg.solve(A, pj - pi)
            return s, t
        start = [radii[i] for i in range(n)]
        gaps = []
        for k in range(n):
            i, j = order[k], order[(k + 1) % n]
            m = meet(i, j)
            gaps.append((i, j, m))
            if m is not None:
                start[i] = max(start[i], m[0] + fillet)
                start[j] = max(start[j], m[1] + fillet)
        halves = {True: [], False: []}
        ends = {}
        for i in range(n):
            r = radii[i]
            for top in (True, False):
                a = (T if top else 1 + T) * math.pi
                lat, z = np.cos(a), np.sin(a)
                along = start[i] + length * T
                A_ = along[None, :] + 0 * lat[:, None]
                L_ = -r * lat[:, None] + 0 * along[None, :]      # +perp side first on the top half
                Z_ = r * z[:, None] + 0 * along[None, :]
                X = dirs[i][0] * A_ + perp[i][0] * L_
                Y = dirs[i][1] * A_ + perp[i][1] * L_
                if (i % 2 == 1) == top:
                    X, Y, Z_ = X[::-1], Y[::-1], Z_[::-1]
                ob = patch("P%d%s" % (i, "t" if top else "b"), X, Y, Z_)
                halves[top].append(ob)
            left = np.append(dirs[i] * start[i] + r * perp[i], 0.0)
            right = np.append(dirs[i] * start[i] - r * perp[i], 0.0)
            ends[i] = (left, right)
        curves = []
        for k, (i, j, m) in enumerate(gaps):
            p0, p2 = ends[i][0], ends[j][1]
            if m is None:
                curves.append(line("C%d" % k, p0, p2))
                continue
            s, _ = m
            corner = np.append(radii[i] * perp[i] + dirs[i] * s, 0.0)
            # the curve turns from -dirs[i] to dirs[j]: a circular arc's weight is
            # the cosine of half that turn (exact when both ends are as far from
            # the corner)
            turn = math.acos(max(-1.0, min(1.0, -float(np.dot(dirs[i], dirs[j])))))
            curves.append(conic("C%d" % k, p0, corner, p2, math.cos(0.5 * turn)))
        holes = []
        for top in (True, False):
            picks = []
            for i, ob in enumerate(halves[top]):
                left, right = ends[i]
                picks.append("%s:%s" % (ob.name, nearest_edge(ob, left, right)))
            picks += ["%s:CURVE" % c.name for c in curves]
            holes.append(picks)
        size = 2.0 * max(start)
        return holes, size, None

    # ------------------------------------------------------------ holes in a known surface

    def surface_hole(poly, f, width=0.6):
        """A polygonal hole (2D corners, counter-clockwise) cut out of the surface
        z = f(x, y): one strip patch along each side, lying on that surface. The
        fill should rebuild the surface; `shape` measures how far it strays."""
        poly = [np.asarray(p, float) for p in poly]
        n = len(poly)
        obs = []
        picks = []
        for k in range(n):
            a, b = poly[k], poly[(k + 1) % n]
            d = (b - a) / np.linalg.norm(b - a)
            out = np.array([d[1], -d[0]])                 # outside of a CCW polygon
            S, W = np.meshgrid(T, T, indexing="ij")
            X = a[0] + S * (b - a)[0] + W * width * out[0]
            Y = a[1] + S * (b - a)[1] + W * width * out[1]
            ob = patch("S%d" % k, X, Y, f(X, Y))
            obs.append(ob)
            A3 = np.array([a[0], a[1], f(a[0], a[1])])
            B3 = np.array([b[0], b[1], f(b[0], b[1])])
            picks.append("%s:%s" % (ob.name, nearest_edge(ob, A3, B3)))
        size = max(np.ptp([p[0] for p in poly]), np.ptp([p[1] for p in poly]))
        return [picks], size, f

    def regular(nsides, r, rot=0.0, sx=1.0, sy=1.0):
        return [(sx * r * math.cos(rot + 2 * math.pi * k / nsides),
                 sy * r * math.sin(rot + 2 * math.pi * k / nsides)) for k in range(nsides)]

    saddle = lambda x, y: 0.4 * (x * x - y * y)
    dome = lambda x, y: -0.35 * (x * x + y * y)
    cylinder = lambda x, y: -0.3 * x * x

    # ------------------------------------------------------------ fillet corner

    def corner_setback(radii=(0.5, 0.5, 0.5), setback=1.0, length=3.0):
        """A box corner (the box fills x, y, z <= 0) rounded along its three edges
        (radii along x, y, z), each fillet stopping `setback` short of the corner.
        The hole: the three fillets' end arcs, and between them on each face a
        conic (a curve) running on from the fillets' edges (a quarter circle when
        the two radii are equal)."""
        fillets = []
        frames = [(0, 1, 2), (1, 2, 0), (2, 0, 1)]      # (along, side a, side b)
        ends = []
        for (ax, sa, sb), r in zip(frames, radii):
            phi = T * math.pi / 2
            t = -setback - length * T
            C = [None, None, None]
            C[ax] = t[None, :] + 0 * phi[:, None]
            C[sa] = (-r + r * np.cos(phi))[:, None] + 0 * t[None, :]
            C[sb] = (-r + r * np.sin(phi))[:, None] + 0 * t[None, :]
            ob = patch("F%d" % ax, *C)
            fillets.append(ob)
            p0 = np.zeros(3); p0[ax] = -setback; p0[sa] = 0.0; p0[sb] = -r
            p1 = np.zeros(3); p1[ax] = -setback; p1[sa] = -r; p1[sb] = 0.0
            ends.append((ob, p0, p1, ax))
        curves = []
        # face z = 0 holds fillet 0's edge (y = -r) and fillet 1's (x = -r) ...
        for k, (fa, fb) in enumerate(((0, 1), (1, 2), (2, 0))):
            pa, ax_a = ends[fa][2], ends[fa][3]   # fillet fa's end on the shared face
            pb, ax_b = ends[fb][1], ends[fb][3]
            # where the two fillets' edge lines cross on the face they share: each
            # line runs along its own fillet's axis
            corner = np.zeros(3)
            corner[ax_a], corner[ax_b] = pb[ax_a], pa[ax_b]
            curves.append(conic("Q%d" % k, pa, corner, pb, math.cos(math.pi / 4)))
        picks = ["%s:%s" % (ob.name, nearest_edge(ob, p0, p1)) for ob, p0, p1, _ in ends]
        picks += ["%s:CURVE" % c.name for c in curves]
        return [picks], 2.0 * setback, None

    def fixture(name):
        """Patches around a hole saved from a scene (tests/<name>.json: each
        patch's net, orders and the edge on the hole)."""
        with open(os.path.join(ROOT, "tests", name + ".json"), encoding="utf-8") as fh:
            data = json.load(fh)
        picks = []
        for i, p in enumerate(data["patches"]):
            net = np.array(p["net"])
            cu = build_surface_data("H%d" % i, net, 24, tuple(p["orders"]), origin='centre')
            ob = new_patch_object(cu.name, cu)
            scene.collection.objects.link(ob)
            store_meta(ob, raw_meta(net, tuple(p["orders"])))
            picks.append("%s:%s" % (ob.name, p["edge"]))
        pts = np.concatenate([np.array(p["net"]).reshape(-1, 3) for p in data["patches"]])
        return [picks], float(np.ptp(pts, axis=0).max()) * 0.5, None

    CASES = {
        "cross_equal": lambda: junction([0, 90, 180, 270], [1, 1, 1, 1]),
        "cross_unequal": lambda: junction([0, 90, 180, 270], [1, 0.6, 1, 0.6]),
        "tee": lambda: junction([0, 90, 180], [1, 1, 1]),
        "tee_thin_branch": lambda: junction([0, 90, 180], [1, 0.6, 1]),
        "y_120": lambda: junction([90, 210, 330], [1, 1, 1]),
        "y_60": lambda: junction([0, 60, 210], [1, 1, 1]),
        "corner_setback": lambda: corner_setback(),
        "corner_unequal": lambda: corner_setback((0.3, 0.5, 0.8), setback=1.2),
        "corner_short_setback": lambda: corner_setback(setback=0.6),
        "cusp_cross": lambda: fixture("cusp_cross"),
        "cusp_three_tubes": lambda: fixture("cusp_hole"),
        "saddle_square": lambda: surface_hole(regular(4, 0.9, math.pi / 4), saddle),
        "saddle_hexagon": lambda: surface_hole(regular(6, 0.9), saddle),
        "dome_pentagon": lambda: surface_hole(regular(5, 0.9, math.pi / 2), dome),
        "cylinder_slot": lambda: surface_hole([(-0.25, -1.25), (0.25, -1.25), (0.25, 1.25),
                                               (-0.25, 1.25)], cylinder),
        "cylinder_l_shape": lambda: surface_hole([(-0.8, -0.8), (0.8, -0.8), (0.8, -0.1), (-0.1, -0.1),
                                                  (-0.1, 0.8), (-0.8, 0.8)], cylinder),
    }

    # ------------------------------------------------------------ measuring

    def curvature_ripple(net, orders, size, m=41):
        g = np.linspace(0.0, 1.0, m)
        a, b = [x.ravel() for x in np.meshgrid(g, g, indexing="ij")]
        Su, Sv = eval_points(net, orders, a, b, 1, 0), eval_points(net, orders, a, b, 0, 1)
        nrm = np.cross(Su, Sv)
        ln = np.linalg.norm(nrm, axis=1, keepdims=True)
        ok = ln[:, 0] > 1e-12
        nrm = nrm / np.maximum(ln, 1e-12)
        E, F, G = (Su * Su).sum(1), (Su * Sv).sum(1), (Sv * Sv).sum(1)
        L, M, N = [(eval_points(net, orders, a, b, du, dv) * nrm).sum(1)
                   for du, dv in ((2, 0), (1, 1), (0, 2))]
        den = np.where(ok, E * G - F * F, 1.0)
        H = np.where(ok, (E * N - 2 * F * M + G * L) / (2 * den), 0.0).reshape(m, m)
        lap = H[2:, 1:-1] + H[:-2, 1:-1] + H[1:-1, 2:] + H[1:-1, :-2] - 4 * H[1:-1, 1:-1]
        inner = lap[1:-1, 1:-1]          # the rim rows see the poles of radial fills
        return float(np.abs(inner).max()) * size

    def normal_curvature(P, orders, u, v, d):
        Su, Sv = eval_points(P, orders, u, v, 1, 0), eval_points(P, orders, u, v, 0, 1)
        n = np.cross(Su, Sv)
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        L, M, N = [(eval_points(P, orders, u, v, a, b) * n).sum(1) for a, b in ((2, 0), (1, 1), (0, 2))]
        out = []
        for i in range(len(u)):
            (x, y), *_ = np.linalg.lstsq(np.stack([Su[i], Sv[i]], 1), d[i], rcond=None)
            I = np.dot(x * Su[i] + y * Sv[i], x * Su[i] + y * Sv[i])
            out.append((L[i] * x * x + 2 * M[i] * x * y + N[i] * y * y) / max(I, 1e-24))
        return np.array(out), n

    EDGE_UV = {"U0": lambda t: (0 * t, t), "U1": lambda t: (0 * t + 1, t),
               "V0": lambda t: (t, 0 * t), "V1": lambda t: (t, 0 * t + 1)}

    def seam_curvature(Pa, oa, ea, Pb, ob, eb, size):
        """Worst relative curvature mismatch across a seam, 10% to 90% along it."""
        t = np.linspace(0.1, 0.9, 17)
        ua, va = EDGE_UV[ea](t)
        pa = eval_points(Pa, oa, ua, va)
        dense = np.linspace(0.0, 1.0, 401)
        ub_all, vb_all = EDGE_UV[eb](dense)
        pb_all = eval_points(Pb, ob, ub_all, vb_all)
        j = np.linalg.norm(pa[:, None] - pb_all[None], axis=2).argmin(1)
        tang = eval_points(Pa, oa, ua, va, 1, 0) if ea[0] == "V" else eval_points(Pa, oa, ua, va, 0, 1)
        _, na = normal_curvature(Pa, oa, ua, va, tang)
        across = np.cross(na, tang)
        across /= np.maximum(np.linalg.norm(across, axis=1, keepdims=True), 1e-12)
        ka, _ = normal_curvature(Pa, oa, ua, va, across)
        kb, nb = normal_curvature(Pb, ob, ub_all[j], vb_all[j], across)
        kb = kb * np.sign((na * nb).sum(1))           # the same side up for both
        return float((np.abs(ka - kb) / np.maximum(np.abs(kb), 1.0 / size)).max())

    def seam_band(P, o, e, size):
        """The band measure along one edge of a fill patch (see the docstring)."""
        worst = 0.0
        for t in np.linspace(0.2, 0.8, 7):
            ks = []
            for s_ in (0.0, 0.03, 0.05, 0.08, 0.3):
                u, v = {"U0": (s_, t), "U1": (1 - s_, t), "V0": (t, s_), "V1": (t, 1 - s_)}[e]
                Su = eval_points(P, o, [u], [v], 1, 0)[0]
                Sv = eval_points(P, o, [u], [v], 0, 1)[0]
                along = Sv if e[0] == "U" else Su
                n = np.cross(Su, Sv)
                n /= max(np.linalg.norm(n), 1e-12)
                k, _ = normal_curvature(P, o, np.array([u]), np.array([v]), np.cross(n, along)[None])
                ks.append(float(k[0]))
            k0, k30 = ks[0], ks[-1]
            for s_, k in zip((0.03, 0.05, 0.08), ks[1:4]):
                line = k0 + (k30 - k0) * s_ / 0.3
                worst = max(worst, abs(k - line) * size)
        return worst

    def mesh_checks(obs):
        me, _ = weld_mesh("bench_mesh", obs, 48)
        bm = bmesh.new()
        bm.from_mesh(me)
        wrong = 0
        for e in bm.edges:
            if len(e.link_faces) == 2:
                l1, l2 = (next(lp for lp in f.loops if lp.edge == e) for f in e.link_faces)
                wrong += l1.vert == l2.vert
        tris = sum(len(f.verts) == 3 for f in bm.faces)
        bm.free()
        # vertex normals against the surfaces' own (nearest of a fine sampling)
        pts, nrms = [], []
        g = np.linspace(0.0, 1.0, 81)
        a, b = [x.ravel() for x in np.meshgrid(g, g, indexing="ij")]
        for ob in obs:
            P, orders = world_net(ob)
            n = np.cross(eval_points(P, orders, a, b, 1, 0), eval_points(P, orders, a, b, 0, 1))
            ln = np.linalg.norm(n, axis=1)
            keep = ln > 1e-12
            pts.append(eval_points(P, orders, a, b)[keep])
            nrms.append(n[keep] / ln[keep, None])
        pts, nrms = np.concatenate(pts), np.concatenate(nrms)
        kd = mathutils.kdtree.KDTree(len(pts))
        for i, p in enumerate(pts):
            kd.insert(p, i)
        kd.balance()
        worst = 0.0
        for v in me.vertices:
            _, j, _ = kd.find(v.co)
            c = abs(float(np.dot(np.array(v.normal[:]), nrms[j])))
            worst = max(worst, math.degrees(math.acos(min(1.0, c))))
        mesh_ob = bpy.data.objects.new("bench_mesh", me)
        return wrong, tris, worst, mesh_ob

    def shape_error(fills, f, size):
        worst = 0.0
        g = np.linspace(0.0, 1.0, 31)
        a, b = [x.ravel() for x in np.meshgrid(g, g, indexing="ij")]
        for ob in fills:
            P, orders = world_net(ob)
            p = eval_points(P, orders, a, b)
            worst = max(worst, float(np.abs(p[:, 2] - f(p[:, 0], p[:, 1])).max()))
        return worst / size

    def render_zebra(path, obs, size, centre, view=(1.0, -1.3, 1.1)):
        from spline_surface import zebra

        class St:
            zebra_axis, zebra_frequency, zebra_width, zebra_softness = 'Z', 30.0, 0.5, 0.05
        for ob in obs:
            zebra.enable(ob, St())
        scene.render.engine = 'BLENDER_EEVEE'
        scene.render.resolution_x, scene.render.resolution_y = 640, 480
        scene.render.film_transparent = False
        cam_data = bpy.data.cameras.new("bench_cam")
        cam_data.lens = 40
        cam = bpy.data.objects.new("bench_cam", cam_data)
        scene.collection.objects.link(cam)
        view = mathutils.Vector(view).normalized() * size * 2.6
        cam.location = mathutils.Vector(centre) + view
        cam.rotation_euler = (mathutils.Vector(centre) - cam.location).to_track_quat('-Z', 'Y').to_euler()
        scene.camera = cam
        if scene.world is None:
            scene.world = bpy.data.worlds.new("bench_world")
        scene.render.filepath = path
        bpy.ops.render.render(write_still=True)

    # ------------------------------------------------------------ run

    names = wanted or list(CASES)
    results = {}
    for name in names:
        clear()
        row = {}
        try:
            holes, size, base = CASES[name]()
            surrounding = [o for o in scene.objects if o.type == 'SURFACE']
            fills = []
            t0 = time.time()
            for picks in holes:
                before = set(bpy.data.objects.keys())
                res = bpy.ops.spline_surface.fill_hole(picks=";".join(picks), layout=layout)
                if res != {'FINISHED'}:
                    raise RuntimeError("Fill Hole did not finish")
                fills += [bpy.data.objects[k] for k in set(bpy.data.objects.keys()) - before]
            row["fill_seconds"] = round(time.time() - t0, 3)
            row["parts"] = len(fills)
            nets = {o.name: world_net(o) for o in surrounding + fills}
            fill_names = {o.name for o in fills}
            seam_out = seam_in = gap = curv_out = curv_in = band = 0.0
            for r in measure_seams(nets, settings):
                ina, inb = r["a"] in fill_names, r["b"] in fill_names
                if ina and inb:
                    seam_in = max(seam_in, r["angle"])
                    curv_in = max(curv_in, seam_curvature(*nets[r["a"]], r["edge_a"],
                                                          *nets[r["b"]], r["edge_b"], size))
                    band = max(band, seam_band(*nets[r["a"]], r["edge_a"], size),
                               seam_band(*nets[r["b"]], r["edge_b"], size))
                elif ina or inb:
                    seam_out = max(seam_out, r["angle"])
                    # sampled along the fill's edge: it may be a piece of the other's
                    f, o_ = ("a", "b") if ina else ("b", "a")
                    curv_out = max(curv_out, seam_curvature(*nets[r[f]], r["edge_" + f],
                                                            *nets[r[o_]], r["edge_" + o_], size))
                else:
                    continue
                gap = max(gap, r["gap"])
            row["seam_out"] = round(seam_out, 3)
            row["seam_in"] = round(seam_in, 3)
            row["gap"] = float("%.2g" % (gap / size))
            row["curv_out"] = round(curv_out, 3)
            row["curv_in"] = round(curv_in, 3)
            row["band"] = round(band, 3)
            row["ripple"] = round(max(curvature_ripple(*nets[n], size) for n in fill_names), 3)
            if base is not None:
                row["shape"] = float("%.3g" % shape_error(fills, base, size))
            wrong, tris, normal, mesh_ob = mesh_checks(surrounding + fills)
            row["mesh_wrong"], row["mesh_tris"], row["mesh_normal"] = wrong, tris, round(normal, 2)
            if render:
                centre = np.mean([world_net(o)[0].reshape(-1, 3).mean(0) for o in fills], axis=0)
                # a box corner is seen from outside it (the box fills x, y, z <= 0)
                view = (1.0, 0.8, 0.9) if name.startswith("corner") else (1.0, -1.3, 1.1)
                render_zebra(os.path.join(OUT, name + ".png"), surrounding + fills, size, centre, view)
            scene.collection.objects.link(mesh_ob)
            mesh_ob.hide_set(True)
            mesh_ob.hide_render = True
            bpy.ops.wm.save_as_mainfile(filepath=os.path.join(OUT, name + ".blend"), copy=True)
        except Exception as e:
            traceback.print_exc()
            row = {"error": "%s: %s" % (type(e).__name__, e)}
        results[name] = row

    old = {}
    if compare and os.path.exists(compare):
        with open(compare, encoding="utf-8") as fh:
            old = json.load(fh).get("cases", {})
    keys = ["parts", "seam_out", "seam_in", "gap", "curv_out", "curv_in", "band", "ripple", "shape", "mesh_wrong",
            "mesh_tris", "mesh_normal"]

    def cell(name, k):
        v = results[name].get(k)
        if v is None:
            return "-"
        o = old.get(name, {}).get(k)
        return "%s (%s)" % (v, o) if o is not None and o != v else str(v)

    print("BENCH %-18s " % "case" + " ".join("%-12s" % k for k in keys))
    for name in names:
        if "error" in results[name]:
            print("BENCH %-18s ERROR %s" % (name, results[name]["error"]))
        else:
            print("BENCH %-18s " % name + " ".join("%-12s" % cell(name, k) for k in keys))
    version = ".".join(str(v) for v in spline_surface.bl_info["version"])
    record = {"version": version, "date": time.strftime("%Y-%m-%d %H:%M"), "cases": results}
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(record, fh, indent=1)
    if "--save-baseline" in argv:
        if wanted and os.path.exists(BASELINE):     # only some cases: keep the others
            with open(BASELINE, encoding="utf-8") as fh:
                kept = json.load(fh)
            kept["cases"].update(results)
            kept["version"], kept["date"] = version, record["date"]
            record = kept
        with open(BASELINE, "w", encoding="utf-8") as fh:
            json.dump(record, fh, indent=1)
        print("BENCH baseline saved: %s" % BASELINE)
    write_report(results, keys, cell, version, render, compare)


def write_report(results, keys, cell, version, render, compare):
    import html
    rows = []
    for name, r in results.items():
        if "error" in r:
            cells = '<td colspan="%d" class="err">%s</td>' % (len(keys), html.escape(r["error"]))
        else:
            cells = "".join("<td>%s</td>" % html.escape(cell(name, k)) for k in keys)
        img = ('<img src="%s.png" alt="%s">' % (name, name)) if render and "error" not in r else ""
        rows.append("<tr><th>%s</th>%s<td class=img>%s</td></tr>" % (name, cells, img))
    head = "".join("<th>%s</th>" % k for k in keys)
    note = ("<p>Numbers in brackets: %s</p>" % html.escape(compare)) if compare else ""
    page = """<!doctype html><meta charset="utf-8"><title>Fill Hole bench</title>
<style>
body{font:14px system-ui,sans-serif;margin:24px;color:#222}
table{border-collapse:collapse}th,td{border:1px solid #ccc;padding:4px 8px;text-align:right;vertical-align:top}
th{background:#f3f3f3;text-align:left}td.err{color:#b00;text-align:left}
td.img img{width:320px;display:block}
</style>
<h1>Fill Hole bench</h1>
<p>Spline Surface %s, %s. Lower is better in every column; see tools/fill_bench.py for what each one measures.</p>
%s
<table><tr><th>case</th>%s<th>zebra</th></tr>
%s
</table>""" % (html.escape(version), time.strftime("%Y-%m-%d %H:%M"), note, head, "\n".join(rows))
    with open(os.path.join(OUT, "report.html"), "w", encoding="utf-8") as fh:
        fh.write(page)


if __name__ == "__main__":
    if IN_BLENDER:
        run_in_blender()
    else:
        launch()
