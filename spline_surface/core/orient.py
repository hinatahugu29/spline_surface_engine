"""Facing of patches: which way a patch's normal (du x dv) points, relative to its neighbours.

Walking round a patch counter-clockwise (seen from the front, along its normal) runs
along the edge V0 in +u, U1 in +v, V1 in -u and U0 in -v. Two patches that share an
edge face the same way exactly when they walk it in opposite directions. Reversing a
patch's u direction turns it over without changing its shape.
"""
import numpy as np

from .continuity import find_shared_edge, partial_edges
from .nurbs import eval_points

_WALK = {'V0': 1, 'U1': 1, 'V1': -1, 'U0': -1}      # counter-clockwise walk along the canonical edge direction


def same_facing(edge_a, edge_b, reversed_):
    """Whether two patches sharing an edge (as find_shared_edge reports it) face the same way."""
    return _WALK[edge_a] * _WALK[edge_b] * (-1 if reversed_ else 1) == -1


def flip_net(net):
    """The same surface turned over (u reversed)."""
    return np.asarray(net)[::-1]


def _edge_normal(patch, edge):
    """Unit normal of a patch (net, orders) at the middle of one of its edges."""
    net, orders = patch
    u, v = {'U0': (0.0, 0.5), 'U1': (1.0, 0.5), 'V0': (0.5, 0.0), 'V1': (0.5, 1.0)}[edge]
    a, b = np.array([u]), np.array([v])
    nrm = np.cross(eval_points(net, orders, a, b, 1, 0)[0], eval_points(net, orders, a, b, 0, 1)[0])
    return nrm / max(np.linalg.norm(nrm), 1e-30)


def facing_flips(patches, tol_rel=0.01, root=0, pinned=()):
    """Which patches must be turned over so that all that touch face the same way.

    patches: [(net, orders)]. Returns a list of bools, one per patch. Each group of touching
    patches is made to face like its first member (`root` for the group it is in). Patches
    in `pinned` cannot be turned over: the group takes whichever facing turns the fewest of
    them (ties: the fewest patches overall, then the root's facing).
    """
    n = len(patches)
    size = [float(np.ptp(np.asarray(P).reshape(-1, 3), axis=0).max()) for P, _ in patches]
    found = []
    for i in range(n):
        for j in range(i + 1, n):
            tol = max(max(size[i], size[j]) * tol_rel, 1e-6)
            shared = find_shared_edge(patches[i][0], patches[j][0], tol, patches[i][1], patches[j][1])
            if shared is not None:
                found.append((i, j, shared[0], shared[1], not same_facing(*shared[:3])))
    # An edge three or more patches share (a moulding on a seam) cannot face
    # all of them alike: its links only join groups the plain seams leave apart.
    # Followed like the rest, the clash landed wherever the walk closed a loop
    # (on the body sample: the bumper's centre seam, its two halves turned
    # against each other in To Mesh).
    partners = {}
    for i, j, ei, ej, _ in found:
        partners[(i, ei)] = partners.get((i, ei), 0) + 1
        partners[(j, ej)] = partners.get((j, ej), 0) + 1
    # ... except the pair on it that runs on into each other (their normals most
    # nearly parallel: the panel the fin stands on, not the fin)
    def bend(i, j, ei, ej):
        a, b = _edge_normal(patches[i], ei), _edge_normal(patches[j], ej)
        return 1.0 - abs(float(a @ b))

    scores = {(i, j): bend(i, j, ei, ej) for i, j, ei, ej, _ in found
              if partners[(i, ei)] > 1 or partners[(j, ej)] > 1}
    best = {}
    for i, j, ei, ej, _ in found:
        if (i, j) in scores:
            for key in ((i, ei), (j, ej)):
                if partners[key] > 1 and scores[(i, j)] < best.get(key, (np.inf,))[0]:
                    best[key] = (scores[(i, j)], (i, j))
    links = [[] for _ in range(n)]
    weak = [[] for _ in range(n)]
    for i, j, ei, ej, differ in found:
        crowded = any(partners[key] > 1 and best[key][1] != (i, j)
                      for key in ((i, ei), (j, ej)))
        for a, b in ((i, j), (j, i)):
            (weak if crowded else links)[a].append((b, differ))
    # An edge that two or more patches each cover part of (a pipe's end, with a
    # Fill Hole's corner quads on its halves) joins them like a plain seam: left
    # out, the fill and the pipe each faced their own way and To Mesh turned the
    # seam's faces against each other (test-13: a dark line, v0.94.6).
    linked = {(i, j) for i, j, *_ in found}
    for a, ea, b, eb, _, rev in partial_edges(patches, tol_rel):
        if (min(a, b), max(a, b)) in linked:
            continue
        differ = not same_facing(ea, eb, rev)
        links[a].append((b, differ))
        links[b].append((a, differ))
    flips = [None] * n
    pinned = set(pinned)
    for start in [root] + list(range(n)):
        if flips[start] is not None:
            continue
        flips[start] = False
        group, stack = [start], [start]
        # plain seams first; a crowded edge's link only reaches what they do not
        while stack:
            while stack:
                i = stack.pop()
                for j, differ in links[i]:
                    if flips[j] is None:
                        flips[j] = flips[i] != differ
                        group.append(j)
                        stack.append(j)
            for i in list(group):
                for j, differ in weak[i]:
                    if flips[j] is None:
                        flips[j] = flips[i] != differ
                        group.append(j)
                        stack.append(j)
                        break
                if stack:
                    break
        stuck = sum(1 for k in group if flips[k] and k in pinned)
        stuck_other = sum(1 for k in group if not flips[k] and k in pinned)
        count = sum(1 for k in group if flips[k])
        if (stuck_other, len(group) - count) < (stuck, count):
            for k in group:
                flips[k] = not flips[k]
    return flips


def part_flips(refs, parts, tol_rel=0.01):
    """Which of the new `parts` [(net, orders)] must be turned to face like the existing `refs`
    (which stay as they are). Parts that touch no ref take their own group's facing."""
    refs, parts = list(refs), list(parts)
    if not refs:
        return facing_flips(parts, tol_rel) if parts else []
    return facing_flips(refs + parts, tol_rel, 0, range(len(refs)))[len(refs):]

