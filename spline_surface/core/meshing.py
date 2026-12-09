"""Mesh clean-up for To Mesh: find T-junctions along patch seams.

A long patch edge can meet two shorter patches (a Fill Hole around a centre,
a split neighbour), so after equal sampling the short side has vertices in
the middle of the long side's edges. Those vertices are found here so the
long side's edges can be split there and the seam welded shut.
"""
import numpy as np

from .continuity import find_shared_edge, partial_edges
from .nurbs import eval_points

# Which direction's segment count an edge's sampling follows: V-edges run
# along u, U-edges along v.
_EDGE_DIR = {'V0': 0, 'V1': 0, 'U0': 1, 'U1': 1}


def _side_lengths(net, orders, samples=24):
    """Mean length of the patch's iso-curves along u and along v."""
    t = np.linspace(0.0, 1.0, samples)
    out = []
    for d in (0, 1):
        total = 0.0
        for c in (0.0, 0.5, 1.0):
            cc = np.full(samples, c)
            pts = eval_points(net, orders, t, cc) if d == 0 else eval_points(net, orders, cc, t)
            total += np.linalg.norm(np.diff(pts, axis=0), axis=1).sum()
        out.append(total / 3.0)
    return out


def _side_turns(net, orders, samples=48):
    """Largest turning angle (degrees) of the patch's iso-curves along u and along v."""
    t = np.linspace(0.0, 1.0, samples)
    out = []
    for d in (0, 1):
        worst = 0.0
        for c in (0.0, 0.25, 0.5, 0.75, 1.0):
            cc = np.full(samples, c)
            pts = eval_points(net, orders, t, cc) if d == 0 else eval_points(net, orders, cc, t)
            seg = np.diff(pts, axis=0)
            seg = seg[np.linalg.norm(seg, axis=1) > 1e-12]
            if len(seg) < 2:
                continue
            seg = seg / np.linalg.norm(seg, axis=1)[:, None]
            cos = np.clip(np.einsum("ij,ij->i", seg[:-1], seg[1:]), -1.0, 1.0)
            worst = max(worst, float(np.degrees(np.arccos(cos)).sum()))
        out.append(worst)
    return out


# A long edge is made a multiple of the pieces on it only while that raises its
# count at most this much. On a fill built on another fill's edges (test-15: a
# pipe junction's 6 patches under two larger Fill Holes) the pieces' count was
# set by their own far side, the long edge went to 3 x 16 = 48 for 17-24 of its
# own, and through the edges it shares whole that spread to its neighbours: 2-3
# times as fine there (11,100 vertices instead of 5,300). Stitched instead, the
# seam is as smooth in zebra and the mesh has fewer thin triangles (22 under 10
# deg instead of 75). The pipe ends of test-13 stay within it, so stay quads.
PIECE_BOOST_MAX = 1.5


def segment_counts(patches, resolution, rel_tol=1e-3, curve_detail=0):
    """(segments along u, along v) per patch for an even mesh density.

    The longest side among all patches gets `resolution` segments and every
    other side about the same segment length. With `curve_detail` > 0 a side
    also gets at least that many segments per 90 degrees it turns, so small
    rounded patches (flanges, fillets) are not cut into a few flat facets.
    Patches sharing a whole edge get equal counts along it (largest wins), so
    their seam vertices meet.
    patches: [(net, orders)].
    """
    lengths = [_side_lengths(n, o) for n, o in patches]
    longest = max((max(l) for l in lengths), default=1.0)
    step = max(longest, 1e-12) / max(int(resolution), 1)
    counts = [[max(2, int(round(l / step))) for l in ls] for ls in lengths]
    if curve_detail > 0:
        for c, (n, o) in zip(counts, patches):
            for d, turn in enumerate(_side_turns(n, o)):
                c[d] = min(512, max(c[d], int(np.ceil(turn / 90.0 * curve_detail - 1e-9))))

    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a in range(len(patches)):
        Pa, oa = patches[a]
        for b in range(a + 1, len(patches)):
            Pb, ob = patches[b]
            pts = np.concatenate([Pa.reshape(-1, 3), Pb.reshape(-1, 3)])
            tol = max(rel_tol * np.ptp(pts, axis=0).max(), 1e-9)
            shared = find_shared_edge(Pa, Pb, tol, oa, ob)
            if shared is not None:
                parent[find((a, _EDGE_DIR[shared[0]]))] = find((b, _EDGE_DIR[shared[1]]))
    best = {}
    for i, c in enumerate(counts):
        for d in (0, 1):
            r = find((i, d))
            best[r] = max(best.get(r, 0), c[d])
    # A long edge with m equal pieces on it (the corner quads of a Fill Hole on a
    # pipe's end) gets m times their count, so every piece vertex lands on one of
    # its own: To Mesh stitched thin triangles there instead, and smooth shading
    # showed the seam as a dark line (test-13, v0.94.6).
    pieces = [(find((a, _EDGE_DIR[ea])), find((b, _EDGE_DIR[eb])), m)
              for a, ea, b, eb, m, _ in partial_edges(patches, rel_tol)]
    natural = dict(best)
    for _ in range(8):
        changed = False
        for ra, rb, m in pieces:
            if ra == rb:
                continue
            if m * max(best[rb], -(-best[ra] // m)) > PIECE_BOOST_MAX * natural[ra]:
                continue        # the seam is stitched instead (see PIECE_BOOST_MAX)
            n = min(512 // m, max(best[rb], -(-best[ra] // m)))
            if best[rb] != n or best[ra] != m * n:
                best[rb], best[ra] = n, m * n
                changed = True
        if not changed:
            break
    return [(best[find((i, 0))], best[find((i, 1))]) for i in range(len(patches))]


def chord_allowance(points, edges, base=0.05, cap=0.25):
    """Per boundary edge, how far (relative to its length) the true seam may sag off it.

    A chord whose neighbouring boundary edges turn away from it by phi at both
    ends spans an arc that sags about length * phi / 4 off it. Straight runs, and
    edges that turn at one end only (next to a panel's corner), keep `base`, so
    the vertices of a panel across a small gap are not pulled in."""
    P = np.asarray(points, float)
    E = np.asarray(edges, int).reshape(-1, 2)
    d = P[E[:, 1]] - P[E[:, 0]]
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-30)
    at = {}
    for i, (a, b) in enumerate(E):
        at.setdefault(int(a), []).append(i)
        at.setdefault(int(b), []).append(i)
    out = np.full(len(E), base)
    for i, (a, b) in enumerate(E):
        ends = []
        for v in (a, b):
            turn = [np.arccos(np.clip(abs(np.dot(d[i], d[j])), 0.0, 1.0)) for j in at[int(v)] if j != i]
            ends.append(max(turn) if turn else 0.0)
        # an arc bends away at both ends; an edge next to a real corner only at one
        phi = min(ends)
        out[i] = min(cap, max(base, 0.3 * phi))
    return out


def t_junctions(points, edges, verts, abs_tol, rel_tol=0.05, edge_patch=None, vert_patches=None):
    """Vertices lying on the inside of an edge they don't belong to.

    points: (n, 3) vertex positions; edges: (m, 2) vertex indices of the
    (boundary) edges to test; verts: candidate vertex indices. A vertex hits
    an edge when it projects strictly inside it and lies within
    max(abs_tol, rel_tol * edge length) of it - the relative part lets a
    curved seam's vertex sit off the coarse side's straight chord. rel_tol may
    be one value per edge (a chord across a tight bend sags further).
    edge_patch (one patch id per edge) and vert_patches ({vertex: set of patch ids})
    keep a vertex off its own patch's edges; a vertex then joins only the nearest
    edge it hits. In a cusp (a hole's sides meeting tangent) the far side of the
    thin wedge lies within the allowance too, and stitching across it made edges
    with three to six faces and holes beside them.
    Returns {edge row: [(fraction along the edge, vertex index)]}, sorted.
    """
    P = np.asarray(points, float)
    E = np.asarray(edges, int).reshape(-1, 2)
    A, B = P[E[:, 0]], P[E[:, 1]]
    AB = B - A
    L2 = np.einsum("ij,ij->i", AB, AB)
    tol = np.maximum(abs_tol, np.asarray(rel_tol, float) * np.sqrt(L2))
    hits = {}
    for v in verts:
        p = P[v]
        f = np.einsum("ij,ij->i", p - A, AB) / np.maximum(L2, 1e-30)
        d = np.linalg.norm(A + f[:, None] * AB - p, axis=1)
        clear = (np.linalg.norm(p - A, axis=1) > abs_tol) & (np.linalg.norm(p - B, axis=1) > abs_tol)
        ok = (E != v).all(axis=1) & (f > 1e-3) & (f < 1 - 1e-3) & (d < tol) & clear
        if edge_patch is not None:
            own = vert_patches.get(v, ()) if vert_patches is not None else ()
            ok &= ~np.isin(np.asarray(edge_patch), list(own))
            if ok.any():
                best = np.nonzero(ok)[0][np.argmin(d[ok])]
                ok &= d <= d[best] + abs_tol
        for e in np.nonzero(ok)[0]:
            hits.setdefault(int(e), []).append((float(f[e]), int(v)))
    for e in hits:
        hits[e].sort()
    return hits
