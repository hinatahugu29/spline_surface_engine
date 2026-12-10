"""Fill Hole on tube ends: split a branching (a Y, a trunk into three) in two.

The picked edges are the ends of three or more tubes (each end a closed ring,
made of any number of patch edges: halves, thirds...). A surface joining the
rings is a sphere with a hole per ring, not a disk, so it is filled as two
disks, front and back: every ring is cut at two points, one towards each of
its neighbours in a loop through the rings, and the arcs on one side of that
loop, with the gap curves between them, bound one fill.

Where the cuts go is the point: the halves the tubes happen to be split in
(left/right on the trunk, inner/outer on a branch) put the cuts where a
fill folds (89 deg on a Y, test-18); cutting towards the neighbours puts
them where the fill runs from one tube straight on to the next (0.3 deg).
"""

import itertools

import numpy as np

from .fill import _join_many, _side_samples, _sub_side, order_loop

RING_SAMPLES = 64        # per side, to find a ring's centre, plane and cut points
CUT_SNAP = 0.02          # a cut this close (of a side's parameter) to a side's end goes to it
MIN_CUT_ANGLE = 60.0     # deg: a ring's two cuts at least this far apart round it


def tube_rings(sides, tol):
    """The sides grouped into closed rings (each an order_loop), or None when they
    do not all close up into rings or there are fewer than three."""
    if len(sides) < 3 or any(s[0][1] is None for s in sides):
        return None
    ends = [(s[0][0][0], s[0][0][-1]) for s in sides]
    parent = list(range(len(sides)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i, j in itertools.combinations(range(len(sides)), 2):
        if min(np.linalg.norm(a - b) for a in ends[i] for b in ends[j]) <= tol:
            parent[root(i)] = root(j)
    groups = {}
    for i in range(len(sides)):
        groups.setdefault(root(i), []).append(sides[i])
    rings = []
    for group in groups.values():
        if len(group) == 1:
            E = group[0][0][0]
            if np.linalg.norm(E[0] - E[-1]) > tol:
                return None
            rings.append(group)
            continue
        try:
            rings.append(order_loop(group, tol))
        except ValueError:
            return None
    return rings if len(rings) >= 3 else None


def _ring_frame(ring):
    t = np.linspace(0.0, 1.0, RING_SAMPLES)
    where, pts = [], []
    for j, side in enumerate(ring):
        E = _side_samples(side, t)[0]
        pts.append(E[:-1])
        where += [(j, x) for x in t[:-1]]
    pts = np.concatenate(pts)
    seg = np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1)
    w = 0.5 * (seg + np.roll(seg, 1))
    centre = (pts * w[:, None]).sum(0) / w.sum()
    normal = np.linalg.svd(pts - centre)[2][2]
    return centre, normal, pts, where


def _ring_order(centres):
    """The rings in the loop round them that is shortest (the first stays first)."""
    n = len(centres)
    best = None
    for rest in itertools.permutations(range(1, n)):
        if n > 3 and rest[0] > rest[-1]:
            continue                      # the same loop run backwards
        order = (0,) + rest
        length = sum(np.linalg.norm(centres[order[i]] - centres[order[i - 1]]) for i in range(n))
        if best is None or length < best[0]:
            best = (length, order)
    return list(best[1])


def _cut(ring, frame, towards):
    """Where on the ring (side index, parameter) it faces `towards` most."""
    centre, normal, pts, where = frame
    d = towards - centre
    d = d - np.dot(d, normal) * normal
    i = int(np.argmax((pts - centre) @ d))
    j, t = where[i]
    if t < CUT_SNAP:
        t = 0.0
    elif t > 1.0 - CUT_SNAP:
        j, t = (j + 1) % len(ring), 0.0
    return j, t


def _arc(ring, a, b):
    """The sides from cut a round to cut b (in the ring's own direction), joined."""
    n = len(ring)
    s0, s1 = a[0] + a[1], b[0] + b[1]
    if s1 <= s0:
        s1 += n
    pieces = []
    s_ = s0
    while s_ < s1 - 1e-9:
        base = np.floor(s_ + 1e-9)
        end = min(base + 1.0, s1)
        t0, t1 = max(s_ - base, 0.0), end - base
        if t1 - t0 > 1e-9:
            pieces.append(_sub_side(ring[int(base) % n], t0, t1))
        s_ = end
    return pieces[0] if len(pieces) == 1 else _join_many(pieces)


def _unit(v):
    return v / max(np.linalg.norm(v), 1e-12)


def _apart(frame, a, b):
    """The angle (deg) round the ring between cuts a and b."""
    u = [frame[2][frame[3].index(c)] - frame[0] for c in (a, b)]
    return np.degrees(np.arccos(np.clip(np.dot(_unit(u[0]), _unit(u[1])), -1.0, 1.0)))


def tube_halves(sides, tol):
    """(front sides, back sides): the rings the sides make, each cut in two
    towards its neighbours (see the module doc). Raises ValueError when the
    sides are not the ends of three or more tubes, or a tube's neighbours lie
    the same way from it."""
    rings = tube_rings(sides, tol)
    if rings is None:
        raise ValueError("pick the whole ends of three or more tubes")
    frames = [_ring_frame(r) for r in rings]
    centres = np.array([f[0] for f in frames])
    order = _ring_order(centres)
    loop_c = centres[order]
    # the loop's own normal (Newell): which side of it is the front
    N = np.zeros(3)
    for i in range(len(loop_c)):
        p, q = loop_c[i] - loop_c.mean(0), loop_c[(i + 1) % len(loop_c)] - loop_c.mean(0)
        N += np.cross(p, q)
    N /= max(np.linalg.norm(N), 1e-12)
    front, back = [], []
    for pos, r in enumerate(order):
        ring, frame = rings[r], frames[r]
        prev_c = centres[order[pos - 1]]
        next_c = centres[order[(pos + 1) % len(order)]]
        a, b = _cut(ring, frame, prev_c), _cut(ring, frame, next_c)
        if _apart(frame, a, b) < MIN_CUT_ANGLE:
            # both neighbours lie the same way (an arm of a Y whose other arm
            # and stem are both off to one side, test-21): cut where the ring
            # meets the loop's plane instead; the neighbour lying more that way
            # gets that cut, the other the opposite one (the outside of the Y)
            d = np.cross(N, frame[1])
            if np.linalg.norm(d) < 0.3:
                raise ValueError("two tubes lie the same way from a third: fill them in two steps")
            lean_p = np.dot(_unit(prev_c - frame[0]), d)
            lean_n = np.dot(_unit(next_c - frame[0]), d)
            c = frame[0] + (d if lean_p > lean_n else -d)
            a, b = _cut(ring, frame, c), _cut(ring, frame, 2 * frame[0] - c)
            if _apart(frame, a, b) < MIN_CUT_ANGLE:
                raise ValueError("two tubes lie the same way from a third: fill them in two steps")
        arcs = [_arc(ring, a, b), _arc(ring, b, a)]
        mids = [_side_samples(arc, np.array([0.5]))[0][0] for arc in arcs]
        lean = [np.dot(m - frame[0], N) for m in mids]
        if lean[0] < lean[1]:
            arcs = arcs[::-1]
        front.append(arcs[0])
        back.append(arcs[1])
    return front, back
