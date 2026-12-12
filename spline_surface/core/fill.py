"""Fill a hole bounded by patch edges and/or curves (any number of sides).

The boundary is taken exactly from the picked edges (G0). Across every patch
edge the first one or two control rows follow that neighbour's Taylor
expansion (G1/G2), as in Extend; curve sides fix the position, and (Fill Hole
since v0.94.4) between patch edges also a tangent plane from them (curve_tangents),
so two fills sharing a curve meet G1. Near the hole's corners two sides want the same
control points; there they are averaged, so continuity is exact along each
edge and approximate only in the corner zones. There the tangent rows (G1)
win over the curvature rows (G2): a kink shows more than a curvature jump, and
this keeps the corner within G1 (0.55 deg -> 0.07 deg on the sample's corner
fills). The rest is a Coons blend.

Four sides give one patch; other counts become one quad per corner around a
centre point, sharing "spokes" (and their cross-tangent field) for G1.
"""
import math

import numpy as np

from .corner import _refit, _side
from .bezier import elevate_curve
from .nurbs import basis_matrix, clamped_knots, eval_points, fit_polyline_tangent

MIN_POINTS = 6  # three rows from each side for G2
STAR_POINTS = 13  # corner quads of N-sided fills: finer, so corner averaging stays local
STAR_POINTS_FINE = 17  # ... in new fills (v0.95.3): G2 to the sides almost exact, the corner zones smaller
CUSP_ANGLE = 30.0  # a quad corner opening less than this (deg) is a cusp: near it the
CUSP_SHARE = 0.15   # sides' tangent rows reach at most this share of the wedge's width
CUSP_SIDE_REACH = 0.3  # ... and an N-sided fill with cusps reaches this much less from its sides
CUSP_SLOPE = 1.0       # ... and in a four-sided one that cap changes at most this much over a side


def _structure(na, ka, nb, kb, min_points=MIN_POINTS, max_spans=64):
    """(points, order) both opposite edges nest into, with room for G2 rows."""
    if ka == kb:
        spans = int(np.lcm(na - ka + 1, nb - kb + 1))
        if spans <= max_spans:
            while spans + ka - 1 < min_points:
                spans *= 2
            return spans + ka - 1, ka
    n, k = max((na, ka), (nb, kb))
    return max(n, min_points), k


def greville(n, k):
    U = clamped_knots(n, k)
    return np.array([U[i + 1:i + k].mean() for i in range(n)])


def side_from_patch(P, orders, edge):
    """A hole side on a patch edge: ([edge row, T, A], order, normal sign)."""
    return _side(np.asarray(P, float), orders, edge)


def side_from_curve(pts, spans=4, k=6):
    """A hole side on a free curve (position only). Returns (side, fit error)."""
    E, err = fit_polyline_tangent(pts, spans + k - 1, k)
    return ([E, None, None], k, 0.0), err


def _is_rows(R):
    return isinstance(R, np.ndarray)


def _rev(side):
    """Same side run backwards. rows may carry a 4th entry: a fixed reach (float)."""
    rows, k, sign = side
    return [R[::-1] if _is_rows(R) else R for R in rows], k, -sign


def _refit_rows(rows, n, k, n_new, k_new):
    have = [R for R in rows if _is_rows(R)]
    out = iter(_refit(have, n, k, n_new, k_new))
    return [next(out) if _is_rows(R) else R for R in rows]


def order_loop(sides, tol):
    """Chain sides head to tail. sides: [(rows, k, sign)], rows[0] = edge points.

    Returns the sides reordered and reversed as needed, each running from its
    start corner to the next side's start corner.
    """
    rest = list(sides)
    loop = [rest.pop(0)]
    while rest:
        end = loop[-1][0][0][-1]
        best = None
        for i, (rows, k, sign) in enumerate(rest):
            for rev in (False, True):
                start = rows[0][-1] if rev else rows[0][0]
                d = np.linalg.norm(start - end)
                if best is None or d < best[0]:
                    best = (d, i, rev)
        d, i, rev = best
        if d > tol:
            raise ValueError("the edges do not form a closed loop (gap %.4g)" % d)
        side = rest.pop(i)
        loop.append(_rev(side) if rev else side)
    d = np.linalg.norm(loop[-1][0][0][-1] - loop[0][0][0][0])
    if d > tol:
        raise ValueError("the edges do not close the loop (gap %.4g)" % d)
    return loop


GAP_CAP = 1.0 / 3.0   # gap_out: a gap curve's handles at most this times its chord
GAP_ALONG = 0.2   # a gap curve leaves along the patch's next edge if that heads this much to the other end


def _gap_end(side, at_end, chord, out=False):
    """Which way a gap curve leaves a side's end: along the patch's edge that
    meets the side there (a pipe half's seam line, shared with the other half,
    so both halves' fills find the same curve), or else along the chord laid
    into the patch's tangent plane there; along the chord for a curve side.
    out (v0.95.19): never back into the patch -- where the chord laid in the
    tangent plane heads back over it (an arm's tube end cut slanting, past the
    crotch: test-21), along the next edge after all. Back over the tube the
    fill folded onto it, and the two halves of a tube found curves 0.06 apart."""
    (E, T, _), k = side[0][:3], side[1]
    t = 1.0 if at_end else 0.0
    c = chord / max(np.linalg.norm(chord), 1e-12)
    if T is None:
        return c
    n = len(E)
    nxt = basis_matrix(n, k, t)[0] @ T                 # the next edge's direction, out of the patch
    ln = np.linalg.norm(nxt)
    if ln > 1e-12 and np.dot(nxt / ln, c) > GAP_ALONG:
        return nxt / ln
    normal = np.cross(basis_matrix(n, k, t, 1)[0] @ E, nxt)
    nn = np.linalg.norm(normal)
    if nn < 1e-12:
        return c
    normal /= nn
    d = c - np.dot(c, normal) * normal
    if out and ln > 1e-12 and np.dot(d, nxt) < 0.0:
        return nxt / ln
    return d / max(np.linalg.norm(d), 1e-12)


def gap_side(p0, d0, p1, d1, cap=None):
    """A curve side (position only) from p0 leaving along d0 to p1 arriving along
    d1: a cubic whose handles make a circular arc where the turn is planar and
    the two ends are alike, raised to the fill's order. The same for both ways
    round, so two fills sharing a gap get the same curve. cap: the handles at
    most this times the chord (a hairpin's arc swings far past both ends)."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    chord = np.linalg.norm(p1 - p0)
    turn = math.acos(max(-1.0, min(1.0, float(np.dot(d0, d1)))))
    if turn < 1e-3:
        h = chord / 3.0
    else:
        radius = chord / (2.0 * math.sin(0.5 * turn))
        h = 4.0 / 3.0 * math.tan(0.25 * turn) * radius
    if cap is not None:
        h = min(h, cap * chord)
    cubic = np.array([p0, p0 + h * d0, p1 - h * d1, p1])
    return [elevate_curve(cubic, 5), None, None], 6, 0.0


def chain_with_gaps(sides, tol):
    """order_loop that bridges gaps: the sides are chained by their nearest ends,
    and where the next end is farther than tol a gap curve (gap_side) is put in
    between, leaving each side's end the way the patch there runs on. Picking
    the end edges of crossing pipes is then enough: the crotch curves between
    them are made here (v0.95.0). Returns (loop, number of gap curves)."""
    rest = list(sides)
    loop = [rest.pop(0)]
    gaps = 0

    def bridge(a, b):
        """Gap curve from the end of side a to the start of side b."""
        pa, pb = a[0][0][-1], b[0][0][0]
        chord = pb - pa
        d0 = _gap_end(a, True, chord)
        d1 = -_gap_end(b, False, -chord)
        return gap_side(pa, d0, pb, d1)
    while rest:
        end = loop[-1][0][0][-1]
        best = None
        for i, (rows, k, sign) in enumerate(rest):
            for rev in (False, True):
                start = rows[0][-1] if rev else rows[0][0]
                d = np.linalg.norm(start - end)
                if best is None or d < best[0]:
                    best = (d, i, rev)
        d, i, rev = best
        side = rest.pop(i)
        side = _rev(side) if rev else side
        if d > tol:
            loop.append(bridge(loop[-1], side))
            gaps += 1
        loop.append(side)
    if np.linalg.norm(loop[-1][0][0][-1] - loop[0][0][0][0]) > tol:
        loop.append(bridge(loop[-1], loop[0]))
        gaps += 1
    return loop, gaps


LOOP_SEARCH_MAX = 10   # sides up to which chain_shortest tries every way round


def _side_key(side, tol):
    """Where a side lies, as integers on a tol-sized grid: a way of telling sides
    apart that does not depend on the order they were picked in."""
    E = side[0][0]
    mid = 0.5 * (E[0] + E[-1]) + 0.25 * (E[len(E) // 2] - 0.5 * (E[0] + E[-1]))
    return tuple(int(round(float(c) / max(tol, 1e-9))) for c in mid)


def chain_shortest(sides, tol, close_gaps=True, gap_out=False):
    """order_loop / chain_with_gaps whatever order the sides come in (v0.95.7).

    Those walked from the first picked side to the nearest end each time, so with
    gaps between the sides the pick order decided the loop: a tee's third pipe
    picked first jumped to the far end of its neighbour and the fill crossed
    over itself; and where the loop came out the same it still started at
    another corner, which moved the fill by a little. Here the loop starts at
    the patch side found first by position (_side_key), in its own direction,
    and of all ways round the one with the shortest gaps in all is taken (every
    order and direction of the others, by dynamic programming, up to
    LOOP_SEARCH_MAX sides; nearest ends past that). Gaps get gap curves as in
    chain_with_gaps, or fail as in order_loop without close_gaps.
    Returns (loop, number of gap curves)."""
    keyed = sorted(sides, key=lambda s: (s[0][1] is None, _side_key(s, tol)))
    first, rest = keyed[0], keyed[1:]
    m = len(rest)
    # each other side both ways round: its start and end point
    opts = [(i, rev) for i in range(m) for rev in (False, True)]
    S = np.array([rest[i][0][0][-1] if rev else rest[i][0][0][0] for i, rev in opts]).reshape(-1, 3)
    E = np.array([rest[i][0][0][0] if rev else rest[i][0][0][-1] for i, rev in opts]).reshape(-1, 3)
    p0, e0 = first[0][0][0], first[0][0][-1]
    if m == 0:
        order = []
    elif m <= LOOP_SEARCH_MAX - 1:
        D = np.linalg.norm(E[:, None] - S[None], axis=2)            # end of a to start of b
        from0 = np.linalg.norm(S - e0, axis=1)
        back = np.linalg.norm(E - p0, axis=1)
        full = (1 << m) - 1
        # best[mask][o] = (length, previous o): sides in mask used, ending with option o
        best = [dict() for _ in range(1 << m)]
        for o, (i, _) in enumerate(opts):
            best[1 << i][o] = (float(from0[o]), None)
        for mask in range(1, full + 1):
            for o, (cost, _) in sorted(best[mask].items()):
                for q, (j, _) in enumerate(opts):
                    if mask >> j & 1:
                        continue
                    nm = mask | (1 << j)
                    c = cost + float(D[o, q])
                    if q not in best[nm] or c < best[nm][q][0] - 1e-12:
                        best[nm][q] = (c, o)
        last = min(sorted(best[full]), key=lambda o: best[full][o][0] + float(back[o]))
        order, mask = [], full
        while last is not None:
            order.append(opts[last])
            prev = best[mask][last][1]
            mask &= ~(1 << opts[last][0])
            last = prev
        order.reverse()
    else:
        order, left, end = [], set(range(m)), e0
        while left:
            o = min((o for o, (i, _) in enumerate(opts) if i in left),
                    key=lambda o: (float(np.linalg.norm(S[o] - end)), o))
            order.append(opts[o])
            left.discard(opts[o][0])
            end = E[o]
    chain = [first] + [_rev(rest[i]) if rev else rest[i] for i, rev in order]

    def bridge(a, b):
        pa, pb = a[0][0][-1], b[0][0][0]
        chord = pb - pa
        return gap_side(pa, _gap_end(a, True, chord, gap_out), pb,
                        -_gap_end(b, False, -chord, gap_out), GAP_CAP if gap_out else None)
    loop, gaps = [], 0
    for k, side in enumerate(chain):
        nxt = chain[(k + 1) % len(chain)]
        loop.append(side)
        d = float(np.linalg.norm(nxt[0][0][0] - side[0][0][-1]))
        if d > tol:
            if not close_gaps:
                raise ValueError("the edges do not form a closed loop (gap %.4g)" % d)
            loop.append(bridge(side, nxt))
            gaps += 1
    return loop, gaps


def _taylor_rows(P0, T, A, n, k, alpha, continuity):
    """Second and third control rows from a clamped start: S' = alpha T, S'' = alpha^2 A."""
    d1 = basis_matrix(n, k, 0.0, 1)[0]
    d2 = basis_matrix(n, k, 0.0, 2)[0]
    P1 = P0 + alpha * T / d1[1]
    if continuity != 'G2':
        return [P1]
    P2 = (alpha * alpha * A - d2[0] * P0 - d2[1] * P1) / d2[2]
    return [P1, P2]


def _side_normal(side, t=0.5):
    """Source surface normal at parameter t of a loop-oriented patch side."""
    (E, T, _), k, sign = side
    n = len(E)
    dE = basis_matrix(n, k, t, 1)[0] @ E
    return sign * np.cross(dE, basis_matrix(n, k, t)[0] @ T)


def curve_tangents(loop):
    """Give the curve sides between patch edges a tangent plane (G1 rows, no G2).

    A curve side fixed only the position, so two fills sharing a curve (the
    upper and lower half of a pipe junction, joined along the crotch curves
    between the pipes) each met it at their own angle and folded there (88 deg
    on test-11). Here the plane comes from the patch edges at the curve's ends:
    at each end the neighbour's tangent plane is turned to contain the curve,
    and along the curve it blends from one end's to the other's. Both fills
    infer the same plane from the same corners, so they meet G1 without
    knowing of each other; each takes the half pointing into its own hole.
    The tangent's length blends between the neighbours' at the corners too,
    so a side reaches as far as the patch edges next to it. A curve with no
    patch edge at either end stays position only.
    """
    N = len(loop)
    out = list(loop)
    for j, (rows, k, sign) in enumerate(loop):
        if rows[1] is not None:
            continue
        E = rows[0]
        n = len(E)
        ends = []
        for end, (nb_rows, kb, sb) in ((0, loop[j - 1]), (1, loop[(j + 1) % N])):
            Eb, Tb = nb_rows[0], nb_rows[1]
            if Tb is None:
                ends.append(None)
                continue
            tb = 1.0 if end == 0 else 0.0   # the previous side ends where this one starts
            dEb = basis_matrix(len(Eb), kb, tb, 1)[0] @ Eb
            tvec = basis_matrix(len(Tb), kb, tb)[0] @ Tb
            dEc = basis_matrix(n, k, float(end), 1)[0] @ E
            d = np.cross(np.cross(dEb, tvec), dEc)
            ld = np.linalg.norm(d)
            if ld < 1e-12 * max(np.linalg.norm(dEb) * np.linalg.norm(tvec)
                                * np.linalg.norm(dEc), 1e-30):
                ends.append(None)
                continue
            d /= ld
            # which half is inside: the neighbour edge leaves the corner into it at a
            # real corner, the neighbour's own tangent does where the boundary runs on.
            # Summed, the two tied at a sharp corner whose curve halves it (a cut
            # across an L, v0.94.7): the edge decides unless it runs on along the curve.
            away = -dEb if end == 0 else dEb
            away = away / max(np.linalg.norm(away), 1e-12)
            hint = away if abs(np.dot(d, away)) > 0.2 else tvec
            if np.dot(d, hint) < 0:
                d = -d
            ends.append((d * np.linalg.norm(tvec), _side_normal(loop[j - 1] if end == 0
                                                                else loop[(j + 1) % N], tb)))
        if ends[0] is None and ends[1] is None:
            continue
        if ends[0] is None:
            ends[0] = ends[1]
        if ends[1] is None:
            ends[1] = ends[0]
        s = greville(n, k)[:, None]
        dE = basis_matrix(n, k, s[:, 0], 1) @ E
        e = dE / np.maximum(np.linalg.norm(dE, axis=1, keepdims=True), 1e-12)
        (d0, n0), (d1, n1) = ends
        V = (1 - s) * d0 + s * d1
        V -= (V * e).sum(1, keepdims=True) * e
        size = (1 - s[:, 0]) * np.linalg.norm(d0) + s[:, 0] * np.linalg.norm(d1)
        T = V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-12) * size[:, None]
        mid = basis_matrix(n, k, 0.5, 1)[0] @ E
        own = np.cross(mid, basis_matrix(n, k, 0.5)[0] @ T)
        side_sign = 1.0 if np.dot(own, n0 + n1) >= 0 else -1.0
        out[j] = ([E, T, None] + list(rows[3:]), k, side_sign)
    return out


def quad_net(loop, continuity='G2', tension=1.0, min_points=MIN_POINTS, g1_first=False,
             inside=None, lead=None, cusp=False, fair=False, cusp_smooth=False):
    """One patch from four loop-oriented sides (c0->c1, c1->c2, c2->c3, c3->c0).

    More points (min_points) keep the averaged corner zones small. With
    g1_first, tangent rows win over curvature rows where sides overlap (for
    sides whose data disagree at the corners, e.g. radial caps).
    inside: a callable (nu, ku, nv, kv) -> net giving the inner points in place
    of the Coons blend (the quad cap fits its dome there); the edges and the
    rows next to them still come from the sides.
    lead: the side (0-3) whose curvature rows win where they overlap another
    side's near a corner (the quad cap's outline: the tube's own G2 there).
    cusp: near a corner opening less than CUSP_ANGLE, the sides' tangent rows reach
    at most CUSP_SHARE of the width between the two sides (holes with cusps only:
    the quad cap's narrow corners keep their exact G2 rows).
    cusp_smooth: with cusp, the cap on a side's reach changes slowly along it
    (CUSP_SLOPE), keeping the curvature rows true near the cusps.
    fair: smooth the inner points past the sides' rows (fair_net), keeping the
    edges and the rows that carry G1 / G2. The rows reach in by the sides' own
    slope while the Coons blend behind them knows nothing of it: a line of
    wrinkle ran parallel to each side where the two met (test-12, v0.94.5).
    """
    s0, s1, s2, s3 = loop
    # Coons sides: bottom c0->c1, right c1->c2, top c3->c2, left c0->c3.
    bottom, right, top, left = s0, s1, _rev(s2), _rev(s3)
    nu, ku = _structure(len(bottom[0][0]), bottom[1], len(top[0][0]), top[1], min_points)
    nv, kv = _structure(len(left[0][0]), left[1], len(right[0][0]), right[1], min_points)
    fit = lambda s, n, k: _refit_rows(s[0], len(s[0][0]), s[1], n, k)
    B, Tp = fit(bottom, nu, ku), fit(top, nu, ku)
    L, R = fit(left, nv, kv), fit(right, nv, kv)
    corners = [0.5 * (B[0][0] + L[0][0]), 0.5 * (B[0][-1] + R[0][0]),
               0.5 * (Tp[0][0] + L[0][-1]), 0.5 * (Tp[0][-1] + R[0][-1])]
    B[0][0], L[0][0] = corners[0], corners[0]
    B[0][-1], R[0][0] = corners[1], corners[1]
    Tp[0][0], L[0][-1] = corners[2], corners[2]
    Tp[0][-1], R[0][-1] = corners[3], corners[3]

    # Coons blend with Greville weights (linear precision for B-spline nets).
    u = greville(nu, ku)[:, None, None]
    v = greville(nv, kv)[None, :, None]
    Eb, Et, El, Er = B[0][:, None], Tp[0][:, None], L[0][None], R[0][None]
    net = ((1 - v) * Eb + v * Et + (1 - u) * El + u * Er
           - ((1 - u) * (1 - v) * corners[0] + u * (1 - v) * corners[1]
              + (1 - u) * v * corners[2] + u * v * corners[3]))
    if inside is not None:
        net[1:-1, 1:-1] = inside(nu, ku, nv, kv)[1:-1, 1:-1]

    if continuity != 'G0':
        width_v = np.linalg.norm(B[0] - Tp[0], axis=1).mean()
        width_u = np.linalg.norm(L[0] - R[0], axis=1).mean()
        # At a cusp (two sides leaving a corner the same way, as where two blends
        # meet a tube along its seam line) the hole is a thin wedge, but each side's
        # tangent rows reach as far there as in the middle: they cross the other
        # side's and the patch folds over in the wedge. Near such a corner a side's
        # rows reach at most a share of the wedge's width at that point.
        def opening(a, b):
            c = np.dot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-24)
            return np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))
        angle = [opening(B[0][1] - B[0][0], L[0][1] - L[0][0]),
                 opening(B[0][-2] - B[0][-1], R[0][1] - R[0][0]),
                 opening(Tp[0][1] - Tp[0][0], L[0][-2] - L[0][-1]),
                 opening(Tp[0][-2] - Tp[0][-1], R[0][-2] - R[0][-1])]
        # the side met at each end of each side (bottom, top, left, right) and corner
        meets = {0: ((0, L), (1, R)), 1: ((2, L), (3, R)), 2: ((0, B), (2, Tp)), 3: ((1, B), (3, Tp))}

        def cusp_cap(side_i, E, T, alpha, n, k):
            m = len(E)
            s = greville(m, ku if side_i < 2 else kv)
            reach = np.linalg.norm(T, axis=1) * alpha / basis_matrix(n, k, 0.0, 1)[0][1]
            cap = np.ones(m)
            for end, (corner, other) in enumerate(meets[side_i]):
                if angle[corner] >= CUSP_ANGLE:
                    continue
                line = other[0]
                a0, ab = line[:-1], line[1:] - line[:-1]
                f = np.clip(((E[:, None] - a0[None]) * ab[None]).sum(2)
                            / np.maximum((ab * ab).sum(1), 1e-30)[None], 0.0, 1.0)
                width = np.linalg.norm(a0[None] + f[..., None] * ab[None] - E[:, None], axis=2).min(1)
                limit = np.minimum(1.0, CUSP_SHARE * width / np.maximum(reach, 1e-30))
                cap = np.minimum(cap, limit)
            if cusp_smooth and not np.all(cap >= 1.0):
                # the largest cap under it that changes by at most CUSP_SLOPE over
                # the side: a reach cut short abruptly near a cusp bent the patch
                # across the side there, and the curvature rows no longer matched
                # (test-14's four blends: 8 times the blends' curvature near the
                # tips; 2.3 at most now, v0.94.10)
                cap = np.min(cap[None, :] + CUSP_SLOPE * np.abs(s[:, None] - s[None, :]), axis=1)
            return alpha if np.all(cap >= 1.0) else alpha * cap[:, None]
        acc = np.zeros_like(net)
        cnt = np.zeros(net.shape[:2] + (1,))
        for side_i, (rows_, n, k, width, inner) in enumerate((
                (B, nv, kv, width_v, lambda j: (slice(1, -1), j)),
                (Tp, nv, kv, width_v, lambda j: (slice(1, -1), -1 - j)),
                (L, nu, ku, width_u, lambda j: (j, slice(1, -1))),
                (R, nu, ku, width_u, lambda j: (-1 - j, slice(1, -1))))):
            E, T, A = rows_[:3]
            if T is None:
                continue  # a curve side: position only
            if len(rows_) > 3:
                alpha = rows_[3]  # reach fixed by the caller (N-sided quads)
            else:
                alpha = tension * width / max(np.linalg.norm(T, axis=1).mean(), 1e-12)
            if cusp:
                alpha = cusp_cap(side_i, E, T, alpha, n, k)
            # A side without curvature rows (A None) is joined with G1 only.
            rows = _taylor_rows(E, T, A, n, k, alpha, 'G1' if A is None else continuity)
            for j, r in enumerate(rows, 1):
                # g1_first: where sides overlap near a corner, tangent rows (G1)
                # win over curvature rows (G2): a kink shows more than a jump.
                w = 1e-3 if (g1_first and j > 1) else 1.0
                if lead is not None and side_i != lead and j > 1:
                    w *= 1e-3
                acc[inner(j)] += w * r[1:-1]
                cnt[inner(j)] += w
        mask = cnt[..., 0] > 0
        net[mask] = acc[mask] / cnt[mask]
    if fair:
        from .fair import fair_net
        fixed = np.zeros(net.shape[:2], bool)
        for rows_, sl in ((B, lambda d: (slice(None), slice(0, d))),
                          (Tp, lambda d: (slice(None), slice(-d, None))),
                          (L, lambda d: (slice(0, d), slice(None))),
                          (R, lambda d: (slice(-d, None), slice(None)))):
            if continuity == 'G0' or rows_[1] is None:
                depth = 1
            else:
                depth = 3 if (continuity == 'G2' and rows_[2] is not None) else 2
            fixed[sl(depth)] = True
        # fair == 'spaced' (v0.95.1): differences over the points' own spacing; the
        # plain ones bent the rows next to the spokes into a ridge (see _fairing_rows)
        spacing = (greville(nu, ku), greville(nv, kv)) if fair == 'spaced' else None
        net = fair_net(net, fixed, spacing=spacing)
    return net, (ku, kv)


def _orient(net, orders, ref_normal, at=(0.5, 0.5)):
    """Flip the patch if its normal (at (u, v) = at) disagrees with ref_normal."""
    from .nurbs import eval_points
    du = eval_points(net, orders, [at[0]], [at[1]], 1, 0)[0]
    dv = eval_points(net, orders, [at[0]], [at[1]], 0, 1)[0]
    if np.dot(np.cross(du, dv), ref_normal) < 0:
        return net[:, ::-1]
    return net


def _halves(side):
    """Split a loop-oriented side at its middle into two sides."""
    from .split import _fit_piece
    rows, k, sign = side
    n = len(rows[0])
    spans = n - k + 1
    if spans == 1:
        n_half = n
    elif spans % 2 == 0:
        n_half = spans // 2 + k - 1
    else:
        n_half = (spans + 1) // 2 + 1 + k - 1
    have = [R for R in rows if _is_rows(R)]
    stack = np.stack(have, axis=1)  # (n, rows, 3)
    halves = []
    for t0, t1 in ((0.0, 0.5), (0.5, 1.0)):
        piece, _ = _fit_piece(stack, k, t0, t1, n_half)
        it = iter(piece[:, i] for i in range(piece.shape[1]))
        halves.append(([next(it) if _is_rows(R) else R for R in rows], k, sign))
    return halves


CORNER_REACH_LIMIT = 4.0  # _corner_reach scales a side's rows at a corner at most this much
CORNER_REACH_COS = 0.2    # ... at corners opening within this cosine of a right angle (78-102 deg)


def _corner_reach(side, alpha, other_speed, at_start):
    """A half-side whose cross rows reach as far at the hole's corner as the other
    half-side there runs along its edge (other_speed), fading back to its own
    reach (alpha) at its middle end. The rows keep their direction (G1 stays);
    the curvature rows scale with the square (so does G2).

    A star's half-sides reach as far as from the side's middle to the centre. At
    a right-angled corner the other half-side's edge is where those rows should
    end up, and where it is much shorter (the crotch curve next to a thin pipe,
    or in a 60 degree Y) the rows ran past it, were averaged with its own and
    the quad rippled next to the corner (the bench's cross_unequal: ripple 10.1,
    now 2.5; y_60: 10.0, now 3.9; the crotch seams 0.9 deg, now 0.23 deg,
    v0.94.9). At wider or narrower corners (a hexagon's 120 degrees) the edges'
    speeds do not say how far the rows should reach, and matching them only made
    the seams worse there, so those are left as they are."""
    rows, k, sign = side
    E, T, A = rows[:3]
    if T is None:
        return side
    n = len(E)
    t_corner = basis_matrix(n, k, 0.0 if at_start else 1.0)[0] @ T
    reach = alpha * np.linalg.norm(t_corner)
    if reach < 1e-12 or other_speed < 1e-12:
        return side
    f0 = np.clip(other_speed / reach, 1.0 / CORNER_REACH_LIMIT, CORNER_REACH_LIMIT)
    s = greville(n, k)
    d = s if at_start else 1.0 - s          # 0 at the corner, 1 at the middle
    w = (1.0 - d) ** 2 * (1.0 + 2.0 * d)    # smooth: flat at both ends
    f = (1.0 + (f0 - 1.0) * w)[:, None]
    return [E, T * f, None if A is None else A * f * f] + list(rows[3:]), k, sign


def _spoke_fields(E, D0, X1, Y1):
    """Cross-derivative rows on the two sides of a spoke (quintic Bezier E, middle of
    a side -> centre), for a G1 join of the two quads at every point of it.

    G1 along the spoke only asks the two sides' cross derivatives X(t), Y(t) to be
    coplanar with the spoke's tangent E'(t), on opposite sides of it. So both are
    built from one field D(t) plus multiples of E'(t):
        X = D + lam(t) E',   Y = -q(t) D + mu(t) E'
    with D linear, q, lam, mu linear in t: X and Y are then quintics (exact in the
    spoke's own Bezier basis) and lie in span(D, E') everywhere. At t = 0 they are
    D0 and -D0 (the half-sides' tangents); at t = 1 exactly X1 and Y1 (the tangents
    of the quads' other spokes at the centre). One opposite pair (X = -Y) could
    only average X1 and -Y1, which differ unless N = 4: a kink at the centre.
    Returns (X rows, Y rows), 6 control points each.
    """
    t = np.linspace(0.0, 1.0, 13)
    dE = basis_matrix(6, 6, t, 1) @ E
    e1 = dE[-1]
    ee = max(np.dot(e1, e1), 1e-24)
    lam1 = np.dot(X1, e1) / ee
    D1 = X1 - lam1 * e1                               # X1 without its part along the spoke
    mu1 = np.dot(Y1, e1) / ee
    Yp = Y1 - mu1 * e1
    dd = np.dot(D1, D1)
    q1 = -np.dot(Yp, D1) / dd if dd > 1e-24 else -1.0
    if q1 <= 0.0 or np.linalg.norm(Yp + q1 * D1) > 1e-6 * (np.linalg.norm(Y1) + 1e-12):
        # the other spokes do not lie on either side of this one (a degenerate star):
        # fall back to one opposite pair splitting the two wishes
        D1 = 0.5 * (X1 - Y1)
        lam1 = mu1 = 0.0
        q1 = 1.0
    s = t[:, None]
    D = D0 + (D1 - D0) * s
    X = D + lam1 * s * dE
    Y = -(1.0 + (q1 - 1.0) * s) * D + mu1 * s * dE
    B = basis_matrix(6, 6, t)
    Xc, *_ = np.linalg.lstsq(B, X, rcond=None)
    Yc, *_ = np.linalg.lstsq(B, Y, rcond=None)
    return Xc, Yc


def _spoke_bends(loop, alpha, T_mid, dirs, lengths, nc):
    """Second derivatives of the star's spokes at their two ends (spoke_bend).

    A spoke ran straight out of its side's middle and straight into the centre
    (zero second derivative at both ends), so on a saddle or a dome it sagged
    between them and the quads beside it came out too flat (the bench's
    saddle_hexagon: 0.9% of the hole's size off the saddle, now 0.6%; the
    dome_pentagon 0.6%, now 0.15%). At the foot it now
    bends as the side's cross curvature row says (the quad's own side carries
    that row, so the corner is compatible); at the centre as one quadratic form
    fitted to all the feet's normal curvatures along their spokes (the same
    form for every spoke, so the quads still meet in one tangent plane)."""
    N = len(loop)
    foot, kappa = [], []
    for i, side in enumerate(loop):
        (E, T, A), k = side[0][:3], side[1]
        if T is None or A is None:
            foot.append(np.zeros(3))
            kappa.append(None)
            continue
        a_mid = basis_matrix(len(E), k, 0.5)[0] @ A
        foot.append(alpha[i] ** 2 * a_mid)
        t2 = float(np.dot(T_mid[i], T_mid[i]))
        kappa.append(float(np.dot(a_mid, nc)) / max(t2, 1e-24))
    have = [i for i in range(N) if kappa[i] is not None]
    centre = [np.zeros(3)] * N
    if len(have) >= 3:
        e1 = dirs[have[0]] - np.dot(dirs[have[0]], nc) * nc
        e1 /= max(np.linalg.norm(e1), 1e-12)
        e2 = np.cross(nc, e1)
        rows = []
        for i in have:
            x, y = float(np.dot(dirs[i], e1)), float(np.dot(dirs[i], e2))
            rows.append([x * x, 2 * x * y, y * y])
        q, *_ = np.linalg.lstsq(np.array(rows), np.array([kappa[i] for i in have]), rcond=None)
        for i in range(N):
            x, y = float(np.dot(dirs[i], e1)), float(np.dot(dirs[i], e2))
            kc = q[0] * x * x + 2 * q[1] * x * y + q[2] * y * y
            centre[i] = kc * lengths[i] ** 2 * nc
    return foot, centre


SPOKE_FORM_SAMPLES = 25


def _spoke_form_rows(spoke, k_foot, k_centre, nc):
    """Second cross-derivative rows on both sides of a spoke for G2 across it
    (spoke_curv=2). G2 asks one second fundamental form along the spoke for both
    quads. In the frame (spoke tangent e, its perpendicular p in the tangent plane)
    it is [[ks, tw], [tw, kp]]: ks the spoke's own normal curvature and tw its twist
    (how the normal turns across it along the way), both fixed by the spoke and the
    G1 tangent planes; only kp, the curvature straight across, is free. A cross
    derivative X = a e + b p then needs the normal part a^2 ks + 2ab tw + b^2 kp
    of the second derivative along it. The rows before gave every X one curvature
    whatever its slant (right only where X stood square to the spoke and the hole
    bent alike every way), so the two quads disagreed by the spoke's own curvature
    and twist. kp runs from what the side's own curvature asks at the foot to
    k_centre at the centre."""
    E, X, Y = spoke
    t = np.linspace(0.0, 1.0, SPOKE_FORM_SAMPLES)
    B = basis_matrix(6, 6, t)
    d1, d2 = basis_matrix(6, 6, t, 1) @ E, basis_matrix(6, 6, t, 2) @ E
    Xt, Yt = B @ X, B @ Y
    dX = basis_matrix(6, 6, t, 1) @ X
    c = np.cross(d1, Xt)
    cl = np.maximum(np.linalg.norm(c, axis=1, keepdims=True), 1e-24)
    n = c / cl
    sgn = np.where(n @ nc < 0.0, -1.0, 1.0)[:, None]
    dc = np.cross(d2, Xt) + np.cross(d1, dX)
    dn = (dc - n * (n * dc).sum(1, keepdims=True)) / cl
    n, dn = n * sgn, dn * sgn
    sp = np.maximum(np.linalg.norm(d1, axis=1, keepdims=True), 1e-24)
    e = d1 / sp
    p = np.cross(n, e)
    ks = (d2 * n).sum(1) / sp[:, 0] ** 2
    tw = -(dn * p).sum(1) / sp[:, 0]

    def normal_part(V, kp):
        a, b = (V * e).sum(1), (V * p).sum(1)
        return a * a * ks + 2.0 * a * b * tw + b * b * kp, b

    # at the foot X runs along the side: its curvature there is the side's own
    nf, bf = normal_part(Xt[:1], 0.0)
    kp0 = (k_foot * float((Xt[0] ** 2).sum()) - nf[0]) / max(bf[0] ** 2, 1e-24)
    # evenly from the foot to the centre (sooner, as the rows before, left a ridge
    # beside the spoke: the bench's band)
    kp = (1.0 - t) * kp0 + t * k_centre
    rows = []
    for V in (Xt, Yt):
        val, _ = normal_part(V, kp)
        Ac, *_ = np.linalg.lstsq(B, val[:, None] * n, rcond=None)
        rows.append(Ac)
    return tuple(rows)


def _star_quads(loop, ref, continuity, tension, centre=None, normal=None, aim_flat=(),
                fair=False, aim_curved=False, corner_reach=False, spoke_curv=False,
                points=STAR_POINTS, spoke_bend=False):
    # fair: False, True, or 'spaced' (quad_net's fair over the points' spacing)
    """One quad per corner of an N-sided loop, around a shared centre point.

    aim_flat: ids of the edge rows of sides whose cross tangent was inferred
    (curve_tangents): they still leave along it, but the centre is placed as if
    they headed flat for the middle, as before. A crotch curve's tangent stands
    upright, and aimed along it the centre rose (1.43 instead of about 1 over a
    junction of pipes of radius 1) and the quads folded around it.
    fair: the quads' insides are smoothed past their sides' rows (quad_net).
    aim_curved: a side with curvature rows aims along its second-order Taylor
    curve, not its tangent line. On a dome the tangent line runs above the
    surface, and the centre rose about twice as far as the dome does (the
    bench's dome_pentagon: 8.5% of the hole's size above it, v0.94.8).
    corner_reach: at the hole's right-angled corners the half-sides' rows reach
    as far as the edge they meet there runs (_corner_reach)."""
    N = len(loop)
    nc = ref if normal is None else normal
    nc = nc / max(np.linalg.norm(nc), 1e-12)
    halves = [_halves(s) for s in loop]
    mids, along, into = [], [], []
    for side, (first, _) in zip(loop, halves):
        (E, T, _), k, _ = side
        n = len(E)
        mids.append(first[0][0][-1])
        along.append(basis_matrix(n, k, 0.5, 1)[0] @ E)
        into.append(None if T is None else basis_matrix(n, k, 0.5)[0] @ T)
    c0 = np.mean(mids, axis=0)
    cusped = max(_corner_turn(loop)) > 180.0 - CUSP_ANGLE
    for i in range(N):
        if into[i] is None:  # curve side: head for the middle, flat to the centre normal
            d = c0 - mids[i]
            into[i] = d - np.dot(d, nc) * nc
    into = [d / max(np.linalg.norm(d), 1e-12) for d in into]
    aims = []
    for side, m, d in zip(loop, mids, into):
        if id(side[0][0]) in aim_flat:
            d = c0 - m
            d = d - np.dot(d, nc) * nc
            d = d / max(np.linalg.norm(d), 1e-12)
        aims.append(d)
    # Each middle "aims" at the centre along its cross tangent; average the aims.
    def aim(side, m, d):
        if aim_curved:
            (E, T, A), k = side[0][:3], side[1]
            if T is not None and A is not None:
                n = len(E)
                t_mid, a_mid = basis_matrix(n, k, 0.5)[0] @ T, basis_matrix(n, k, 0.5)[0] @ A
                flat_t = t_mid - np.dot(t_mid, nc) * nc
                to_c = c0 - m
                to_c = to_c - np.dot(to_c, nc) * nc
                if np.linalg.norm(flat_t) > 1e-12:
                    # as far along the side's own parameter as the middle is from
                    # the centre across the hole's plane
                    s_ = np.linalg.norm(to_c) / np.linalg.norm(flat_t)
                    return m + s_ * t_mid + 0.5 * s_ * s_ * a_mid
        return m + d * np.linalg.norm(c0 - m)
    if centre is None:
        aimed = [aim(side, m, d) for side, m, d in zip(loop, mids, aims)
                 if id(side[0][0]) not in aim_flat]
        centre = np.mean(aimed, axis=0)
        if cusped:
            # A hole with cusps (a triangle with sides curving in, between three
            # blends that meet tubes along their seam lines) is thin near its corners
            # and its sides' middles aim at a point near the longest side: the
            # quads crowd and fold there. Its area's centroid (in the hole's plane)
            # is well inside; the height off that plane stays as aimed.
            ring = np.concatenate([basis_matrix(len(E), k, np.linspace(0, 1, 40, endpoint=False)) @ E
                                   for (E, _, _), k, _ in ((s_[0][:3], s_[1], s_[2]) for s_ in loop)])
            e1 = ring[0] - c0
            e1 = e1 - np.dot(e1, nc) * nc
            e1 /= max(np.linalg.norm(e1), 1e-12)
            e2 = np.cross(nc, e1)
            x, y = (ring - c0) @ e1, (ring - c0) @ e2
            cross = x * np.roll(y, -1) - np.roll(x, -1) * y
            area = cross.sum() / 2.0
            if abs(area) > 1e-12:
                cx = ((x + np.roll(x, -1)) * cross).sum() / (6.0 * area)
                cy = ((y + np.roll(y, -1)) * cross).sum() / (6.0 * area)
                centre = c0 + cx * e1 + cy * e2 + np.dot(centre - c0, nc) * nc

    # Corner compatibility, so neighbouring quads see the same tangents:
    # - at a side's middle the spoke leaves along the side's cross tangent
    #   alpha_i T_i (and the half-sides use that same reach alpha_i);
    # - the spoke's cross tangent there is half the side's own tangent (each
    #   half-side covers half of the side's parameter range).
    # At the centre N quads meet; each quad's cross tangent along a spoke ends on
    # the tangent of its own other spoke there (_spoke_fields), so they join G1.
    T_mid, alpha, dirs, lengths = [], [], [], []
    for i, side in enumerate(loop):
        (E, T, _), k, _ = side[0][:3], side[1], side[2]
        L = np.linalg.norm(centre - mids[i])
        t_vec = into[i] * L if T is None else basis_matrix(len(E), k, 0.5)[0] @ T
        T_mid.append(t_vec)
        # A hole with cusps folds where its sides' tangent rows run into its thin
        # wedges, also past the stretch the width cap in quad_net covers: every side
        # (and the spoke leaving its middle, to stay compatible there) reaches less.
        # The rows keep their direction, so the fill still meets its sides G1 / G2.
        alpha.append(L / max(np.linalg.norm(t_vec), 1e-12) * tension
                     * (CUSP_SIDE_REACH if cusped else 1.0))
        dc = mids[i] - centre
        dc = dc - np.dot(dc, nc) * nc
        dirs.append(dc / max(np.linalg.norm(dc), 1e-12))
        lengths.append(L)

    bend_foot, bend_centre = [np.zeros(3)] * N, [np.zeros(3)] * N
    if spoke_bend and continuity == 'G2' and not cusped:
        bend_foot, bend_centre = _spoke_bends(loop, alpha, T_mid, dirs, lengths, nc)
    spokes = []
    for i in range(N):
        m, L = mids[i], lengths[i]
        P1 = m + alpha[i] * T_mid[i] / 5.0
        P4 = centre + dirs[i] * L / 5.0
        # second derivatives at both ends (20 (P2 - 2 P1 + P0) and 20 (P3 - 2 P4 + P5))
        E = np.array([m, P1, m + 2 * (P1 - m) + bend_foot[i] / 20.0,
                      centre + 2 * (P4 - centre) + bend_centre[i] / 20.0, P4, centre])
        # Cross fields on both sides of the spoke. At the side's middle both are the
        # half-side's tangent (opposite ways); at the centre each must be the tangent
        # of its own quad's other spoke there. They need not be opposite to be G1,
        # only coplanar with the spoke's own tangent: see _spoke_fields.
        D0 = -0.5 * along[i]
        X1 = dirs[i - 1] * lengths[i - 1]               # into quad i: towards spoke i-1
        Y1 = dirs[(i + 1) % N] * lengths[(i + 1) % N]   # into quad i+1: towards spoke i+1
        spokes.append((E,) + _spoke_fields(E, D0, X1, Y1))

    spoke_rows = None
    if spoke_curv and continuity == 'G2' and not cusped:
        # Curvature across each spoke (v0.95.2). Flat across it (the zero rows used
        # before) the patches had to swing from flat to the hole's own bending
        # within a few rows beside it: a band of strong curvature, the bigger the
        # more the hole bends (the bench's band: box corner of unequal radii 12.5).
        # At the spoke's foot it is the side's own curvature along its edge (which
        # is what crosses the spoke there); towards the centre it turns soon to the
        # mean of all the feet, the same on both sides of the spoke (G2 across it).
        def foot_curvature(i):
            (E_, _, _), k_ = loop[i][0][:3], loop[i][1]
            d1 = basis_matrix(len(E_), k_, 0.5, 1)[0] @ E_
            d2 = basis_matrix(len(E_), k_, 0.5, 2)[0] @ E_
            nrm = np.cross(d1, basis_matrix(6, 6, 0.0, 1)[0] @ spokes[i][0])
            nrm /= max(np.linalg.norm(nrm), 1e-12)
            if np.dot(nrm, nc) < 0:
                nrm = -nrm
            return float(np.dot(d2, nrm)) / max(float(np.dot(d1, d1)), 1e-24)
        feet = [foot_curvature(i) for i in range(N)]
        k_centre = float(np.mean(feet))
        g6 = greville(6, 6)
        spoke_rows = []
        if spoke_curv == 2:
            # towards the centre the mean of the feet, as before (the centre's own
            # curvature form, fitted for spoke_bend, left bigger ridges)
            spoke_rows = [_spoke_form_rows(spokes[i], feet[i], k_centre, nc) for i in range(N)]
        for i in range(N if spoke_curv != 2 else 0):
            E_, X_, Y_ = spokes[i]
            dE = basis_matrix(6, 6, g6, 1) @ E_
            AX, AY = np.zeros_like(X_), np.zeros_like(Y_)
            for q in range(6):
                nrm = np.cross(dE[q], X_[q])
                if np.linalg.norm(nrm) < 1e-12:
                    nrm = np.cross(dE[q], Y_[q])
                nrm /= max(np.linalg.norm(nrm), 1e-12)
                if np.dot(nrm, nc) < 0:
                    nrm = -nrm
                # leaves the foot's value soon: a crotch's concave edge is not what
                # the patches beside it bend like a little way in (the unequal cross)
                w = 1.0 - (1.0 - g6[q]) ** 2
                kq = (1.0 - w) * feet[i] + w * k_centre
                AX[q] = kq * np.dot(X_[q], X_[q]) * nrm
                AY[q] = kq * np.dot(Y_[q], Y_[q]) * nrm
            spoke_rows.append((AX, AY))
    quads = []
    for j in range(N):
        Ej, Xj, _ = spokes[j]
        Ep, _, Yp = spokes[j - 1]
        zero = np.zeros_like(Xj)
        first = (halves[j][0][0][:3] + [alpha[j]], halves[j][0][1], halves[j][0][2])
        second = (halves[j - 1][1][0][:3] + [alpha[j - 1]], halves[j - 1][1][1],
                  halves[j - 1][1][2])
        if corner_reach and not cusped:
            # both meet at the hole's corner: the start of first, the end of second
            Ef, kf = first[0][0], first[1]
            Es, ks = second[0][0], second[1]
            de_f = basis_matrix(len(Ef), kf, 0.0, 1)[0] @ Ef
            de_s = basis_matrix(len(Es), ks, 1.0, 1)[0] @ Es
            opening = np.dot(de_f, -de_s) / max(np.linalg.norm(de_f) * np.linalg.norm(de_s), 1e-24)
            if abs(opening) < CORNER_REACH_COS:
                first = _corner_reach(first, alpha[j], np.linalg.norm(de_s), True)
                second = _corner_reach(second, alpha[j - 1], np.linalg.norm(de_f), False)
        aj = zero if spoke_rows is None else spoke_rows[j][0]
        ap = zero if spoke_rows is None else spoke_rows[j - 1][1]
        spoke_j = ([Ej, Xj, aj, 1.0], 6, 0.0)      # m_j -> centre, pointing into quad j
        spoke_p = ([Ep, Yp, ap, 1.0], 6, 0.0)      # m_{j-1} -> centre, into quad j
        loop_j = [first, spoke_j, _rev(spoke_p), second]
        quads.append(quad_net(loop_j, continuity, tension, points, g1_first=True, cusp=cusped,
                              # not in a hole with cusps: smoothed, the thin wedges
                              # folded over (two faces turned in To Mesh)
                              fair=False if cusped else fair))
    return quads


def _corner_turn(loop):
    """Turning angle (deg) of the boundary at every corner c_j (between side j-1 and j)."""
    out = []
    for j in range(len(loop)):
        (Ep, _, _), kp = loop[j - 1][0][:3], loop[j - 1][1]
        (Ej, _, _), kj = loop[j][0][:3], loop[j][1]
        a = basis_matrix(len(Ep), kp, 1.0, 1)[0] @ Ep
        b = basis_matrix(len(Ej), kj, 0.0, 1)[0] @ Ej
        cosang = np.dot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12)
        out.append(np.degrees(np.arccos(np.clip(cosang, -1.0, 1.0))))
    return out


def _side_pieces(side, count, cuts=None):
    """Cut a loop-oriented side into `count` equal parameter pieces (or at the
    parameters `cuts`, count + 1 of them from 0 to 1)."""
    if count <= 1:
        return [side]
    from .split import _fit_piece
    rows, k, sign = side
    n = len(rows[0])
    spans = n - k + 1
    n_piece = max(spans // count, 1) + 1 + k - 1 if spans > 1 else n
    have = [R for R in rows if _is_rows(R)]
    stack = np.stack(have, axis=1)
    out = []
    for i in range(count):
        t0, t1 = (i / count, (i + 1) / count) if cuts is None else (cuts[i], cuts[i + 1])
        piece, _ = _fit_piece(stack, k, t0, t1, n_piece)
        it = iter(piece[:, c] for c in range(piece.shape[1]))
        out.append(([next(it) if _is_rows(R) else R for R in rows], k, sign))
    return out


def _balanced(loop, sectors=6):
    """Split long sides so the radial patches cover similar parts of the boundary."""
    lengths = []
    for (rows, k, _) in loop:
        pts = basis_matrix(len(rows[0]), k, np.linspace(0, 1, 50)) @ rows[0]
        lengths.append(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
    total = sum(lengths)
    target = max(sectors, len(loop))
    out = []
    for side, length in zip(loop, lengths):
        # halves round up, a little early: sides of equal length (an oval's
        # quarters, each 1.5 sectors) all get the same count. round() split
        # them 1 / 2 by their last bit, and that differs from one CPU to the
        # next (a different cap on the CI machine)
        out += _side_pieces(side, max(1, int(np.floor(length / total * target + 0.5 + 1e-6))))
    return out


def _radial_patches(loop, continuity, tension, lift=None):
    """One patch per side, all meeting at a centre pole (a cap / dome).

    Used when the boundary has smooth "corners" (e.g. closing the open end
    of a tube), where quads would be crushed. Patch j: its side, two spokes
    from the side's ends to the centre, and a collapsed top at the centre.
    Neighbouring patches share each spoke with a common cross direction (the
    boundary tangent at the spoke's foot) fading to zero at the pole.
    `lift` raises the pole along the cap's axis, in boundary radii (default:
    `tension`, a hemisphere-like dome; 0 keeps it on the boundary's centroid).
    """
    loop = _balanced(loop)
    N = len(loop)
    ends = []
    for side in loop:
        (E, T, A), k = side[0][:3], side[1]
        n = len(E)
        d0, d1 = basis_matrix(n, k, 0.0, 1)[0] @ E, basis_matrix(n, k, 1.0, 1)[0] @ E
        t0 = None if T is None else basis_matrix(n, k, 0.0)[0] @ T
        t1 = None if T is None else basis_matrix(n, k, 1.0)[0] @ T
        ends.append((E[0], d0, d1, t0, t1))
    corners = [e[0] for e in ends]
    c0 = np.mean(corners, axis=0)
    # Cross tangent at each corner: mean of the two sides' (curve sides: head inwards).
    t_corner = []
    for j in range(N):
        ts = [v for v in (ends[j][3], ends[j - 1][4]) if v is not None]
        t_corner.append(np.mean(ts, axis=0) if ts else c0 - corners[j])
    unit = [t / max(np.linalg.norm(t), 1e-12) for t in t_corner]
    axis = np.mean(unit, axis=0)
    if np.linalg.norm(axis) < 1e-6:  # flat-ish ring: use the plane normal
        axis = np.cross(corners[1] - corners[0], corners[2 % N] - corners[0])
    axis /= max(np.linalg.norm(axis), 1e-12)
    # Pole: over the centroid of the whole boundary, as far out along the cap's
    # axis as the boundary is wide (a hemisphere-like cap).
    samples = np.concatenate([basis_matrix(len(sd[0][0]), sd[1], np.linspace(0, 1, 40))
                              @ sd[0][0] for sd in loop])
    c0 = samples.mean(axis=0)
    radius = np.linalg.norm(samples - c0, axis=1).mean()
    centre = c0 + axis * radius * (tension if lift is None else lift)
    L = np.mean([np.linalg.norm(centre - c) for c in corners])
    alpha = tension * L / max(np.mean([np.linalg.norm(t) for t in t_corner]), 1e-12)

    spokes = []
    s = np.linspace(0.0, 1.0, 6)[:, None]
    for j in range(N):
        c = corners[j]
        dc = c - centre
        dc = dc - np.dot(dc, axis) * axis
        dc /= max(np.linalg.norm(dc), 1e-12)
        Lj = np.linalg.norm(centre - c)
        cubic = np.array([c, c + alpha * t_corner[j] / 3.0, centre + dc * Lj / 3.0, centre])
        # Shared cross direction: the boundary's tangent at the corner.
        a, b = ends[j - 1][2], ends[j][1]
        D = a / max(np.linalg.norm(a), 1e-12) + b / max(np.linalg.norm(b), 1e-12)
        D /= max(np.linalg.norm(D), 1e-12)
        spokes.append((elevate_curve(cubic, 5), D * (1.0 - s)))

    patches = []
    for j in range(N):
        rows, k, sign = loop[j]
        n = len(rows[0])
        side = (list(rows[:3]) + [alpha] if rows[1] is not None else list(rows[:3]), k, sign)
        Ej, Dj = spokes[j]
        En, Dn = spokes[(j + 1) % N]
        lam_l = np.linalg.norm(ends[j][1])          # side j's speed at its start
        lam_r = np.linalg.norm(ends[j][2])          # and at its end
        # Spokes join the neighbouring cap patches with G1 (A = None): a
        # curvature condition there would fight the boundary's own near the
        # corners. The boundary itself keeps the requested continuity.
        left = ([Ej, lam_l * Dj, None, 1.0], 6, 0.0)       # c_j -> centre, into patch j
        right = ([En, -lam_r * Dn, None, 1.0], 6, 0.0)     # c_j+1 -> centre, into patch j
        pole = ([np.repeat(centre[None], n, axis=0), None, None], k, 0.0)
        quad = [side, right, _rev(pole), _rev(left)]
        net, orders = quad_net(quad, continuity, tension, STAR_POINTS, g1_first=True)
        patches.append((net, orders, _side_normal(loop[j]) if rows[1] is not None else axis))
    return patches


QUAD_CAP_INNER = 0.5  # radius of the middle patch's corners on the cap's unit disk
RIM_HARMONICS = 6     # the quad cap's inside follows the rim this smoothly
RIM_BAND = 0.3        # ... and the exact rim only this far in (of the radius)
# Joining a tube's edges into one outline, the parameter counts the turning as
# well as the length (JOIN_BEND: a turn of 2 pi as much as the whole length),
# so a long oval's tight ends get more control points: spread by length alone,
# one span turned through most of a right angle there and missed the tube's end
# (by 2e-3 of its size on a 4 : 1 oval, its normal by 1 deg: G0 in Diagnose).
# The turning is spread over about JOIN_SMOOTH spans.
JOIN_BEND = 1.0
JOIN_SMOOTH = 4.0
CORE_DEG = 5          # the dome's smooth core: a polynomial of this degree in (x, y),
CORE_FIT_LO = 0.45    # fitted to the rough shape from this radius out,
CORE_R0 = 0.35        # and the dome is the core alone inside this radius
RIM_BAND_E = 1.0 - QUAD_CAP_INNER  # ... the rim's own shape across the whole outer ring
POLE_RISE = 1.0       # the pole's height grows with a slanted outline's rise (see _quad_cap)
CURVATURE_JUMP = 0.25  # where neighbouring sides' curvatures differ by more (relative), the
                       # quad cap cuts its outline there (a straight run meeting an arc)
JUMP_PIECE_SPANS = 12  # spans of each outline piece the quad cap cuts at such jumps
JUMP_HARMONICS = 10    # ... and its smooth rim (Lanczos-damped, see rim_smooth)
RIM_BEND_SHARE = 0.18  # share of the angle round the dome given by the outline's (smoothed)
RIM_BEND_SMOOTH = 0.04  # turning, smoothed over this share of its length, where its tightest
RIM_BEND_TIGHT = (0.10, 0.15)  # round is this small against its half width (all of it .. none)


def _end_curvature(side, t):
    """Curvature of a side's edge curve at t (0 or 1)."""
    rows, k, _ = side
    n = len(rows[0])
    d1 = basis_matrix(n, k, [t], 1)[0] @ rows[0]
    d2 = basis_matrix(n, k, [t], 2)[0] @ rows[0]
    return float(np.linalg.norm(np.cross(d1, d2)) / max(np.linalg.norm(d1) ** 3, 1e-30))


def _curvature_jumps(loop):
    """Indices j where side j starts with another curvature than side j-1 ends
    with (by CURVATURE_JUMP): the outline is only G1 there, as where a straight
    run meets an arc (Curve Fillet makes those)."""
    if len(loop) < 2:
        return []
    pts = np.concatenate([basis_matrix(len(r[0]), k, np.linspace(0, 1, 9)) @ r[0]
                          for r, k, _ in loop])
    flat = 0.1 / max(float(np.ptp(pts, axis=0).max()), 1e-12)
    out = []
    for j in range(len(loop)):
        ka, kb = _end_curvature(loop[j - 1], 1.0), _end_curvature(loop[j], 0.0)
        big = max(ka, kb)
        if big > flat and abs(ka - kb) > CURVATURE_JUMP * big:
            out.append(j)
    return out


def _sub_side(side, t0, t1):
    """The stretch t0..t1 of a loop-oriented side, as a side of its own."""
    if t0 <= 1e-12 and t1 >= 1.0 - 1e-12:
        return side
    from .split import _fit_piece
    rows, k, sign = side
    have = [R for R in rows if _is_rows(R)]
    piece, _ = _fit_piece(np.stack(have, axis=1), k, t0, t1, len(rows[0]))
    it = iter(piece[:, c] for c in range(piece.shape[1]))
    return ([next(it) if _is_rows(R) else R for R in rows], k, sign)


def _jump_pieces(loop, jumps):
    """The outline cut at its curvature jumps into 4 m pieces (m as small as
    holds them all; the rest of the cuts halve the longest pieces), each piece
    smooth and refitted on JUMP_PIECE_SPANS spans. Neighbouring pieces share
    their end points exactly."""
    t = np.linspace(0.0, 1.0, 61)
    tables = []
    for rows, k, _ in loop:
        pts = basis_matrix(len(rows[0]), k, t) @ rows[0]
        tables.append(np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    starts = np.r_[0.0, np.cumsum([tb[-1] for tb in tables])]
    total = starts[-1]

    def at(c):                         # (side, parameter) -> arc length round the loop
        j, u = c
        return starts[j] + float(np.interp(u, t, tables[j]))

    def locate(s):                     # arc length -> (side, parameter)
        s = s % total
        j = int(np.clip(np.searchsorted(starts, s, side='right') - 1, 0, len(loop) - 1))
        return (j, float(np.interp(s - starts[j], tables[j], t)))

    cuts = sorted((j, 0.0) for j in jumps)
    count = 4 * max(1, -(-len(cuts) // 4))
    while len(cuts) < count:
        pos = [at(c) for c in cuts]
        gaps = [((pos[(i + 1) % len(pos)] - pos[i]) % total) or total for i in range(len(pos))]
        i = int(np.argmax(gaps))
        cuts.append(locate(pos[i] + 0.5 * gaps[i]))
        cuts.sort(key=at)
    pieces = []
    for i, (ja, ua) in enumerate(cuts):
        jb, ub = cuts[(i + 1) % len(cuts)]
        if ja == jb and ub > ua and not (len(cuts) == 1):
            segs = [_sub_side(loop[ja], ua, ub)]
        else:
            segs = [] if ua >= 1.0 - 1e-12 else [_sub_side(loop[ja], ua, 1.0)]
            j = (ja + 1) % len(loop)
            while j != jb:
                segs.append(loop[j])
                j = (j + 1) % len(loop)
            if ub > 1e-12:
                segs.append(_sub_side(loop[jb], 0.0, ub))
        pieces.append(_join_many(segs, JUMP_PIECE_SPANS, segs[0][1]))
    # one point where neighbours meet (the loop only closes within the tolerance)
    for i in range(len(pieces)):
        a, b = pieces[i - 1][0][0], pieces[i][0][0]
        a[-1] = b[0] = 0.5 * (a[-1] + b[0])
    return pieces


def _bend_angle_map(pieces, k):
    """Angle round the dome -> outline position (piece index + its parameter)
    where the outline's tightest round is small against its half width (a
    rounded rectangle with corners of a tenth of its short side): part of the
    angle (RIM_BEND_SHARE) goes by the outline's turning, so the tight rounds
    get more of the rim's harmonics (with angles by length alone, the long
    sides' patches each got a curvature bump next to them). The turning is
    smoothed along the outline (RIM_BEND_SMOOTH), so the rim's speed changes
    smoothly and the spokes do not crease. None if the outline is not that
    tight (the outer patches then follow the tube a little more closely).
    Returns (angles, positions, sectors)."""
    t = np.linspace(0.0, 1.0, 201)
    pts, arcs, turns = [], [], []
    for p in pieces:
        R = p[0][0]
        d = basis_matrix(len(R), k, t, 1) @ R
        q = basis_matrix(len(R), k, t) @ R
        u = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
        pts.append(q)
        arcs.append(np.linalg.norm(np.diff(q, axis=0), axis=1))
        turns.append(np.arccos(np.clip((u[1:] * u[:-1]).sum(1), -1.0, 1.0)))
    seg, ang = np.concatenate(arcs), np.concatenate(turns)
    total = seg.sum()
    # how tight: the tightest round (over a few samples) against the half width
    ring = np.concatenate(pts)
    q = ring - ring.mean(axis=0)
    e = np.linalg.svd(q, full_matrices=False)[2][:2]
    xy = q @ e.T
    dirs = np.linspace(0.0, np.pi, 90, endpoint=False)
    width = min(float(np.ptp(xy @ np.array([np.cos(a), np.sin(a)]))) for a in dirs)
    kappa_raw = np.convolve(ang, np.ones(5), 'same') / np.maximum(np.convolve(seg, np.ones(5), 'same'), 1e-30)
    tight = 1.0 / max(float(kappa_raw.max()), 1e-30) / max(0.5 * width, 1e-30)
    lo, hi = RIM_BEND_TIGHT
    share = RIM_BEND_SHARE * float(np.clip((hi - tight) / (hi - lo), 0.0, 1.0))
    if share <= 0.0:
        return None
    s_mid = np.cumsum(seg) - 0.5 * seg
    sig = RIM_BEND_SMOOTH * total
    dist = (s_mid[:, None] - s_mid[None, :] + 0.5 * total) % total - 0.5 * total
    w = np.exp(-0.5 * (dist / sig) ** 2)
    kappa = (w @ ang) / np.maximum(w @ seg, 1e-30)
    dens = (1.0 - share) / total + share * kappa / max(float((kappa * seg).sum()), 1e-30)
    theta = np.r_[0.0, np.cumsum(dens * seg)]
    theta *= 2 * np.pi / theta[-1]
    position = np.r_[0.0, np.concatenate([i + t[1:] for i in range(len(pieces))])]
    sectors = np.interp(np.arange(len(pieces) + 1), position, theta)
    sectors[-1] = 2 * np.pi
    return theta, position, sectors


def _hermite5(s):
    """Quintic Hermite basis at s: weights of (f0, f0', f0'', f1, f1', f1'')."""
    s2, s3, s4, s5 = s * s, s ** 3, s ** 4, s ** 5
    return (1 - 10 * s3 + 15 * s4 - 6 * s5, s - 6 * s3 + 8 * s4 - 3 * s5,
            0.5 * s2 - 1.5 * s3 + 1.5 * s4 - 0.5 * s5, 10 * s3 - 15 * s4 + 6 * s5,
            -4 * s3 + 7 * s4 - 3 * s5, 0.5 * s3 - s4 + 0.5 * s5)


def _fit_rows(samples, t, n, k):
    """Least-squares B-spline rows through samples at t, exact at both ends."""
    Bm = basis_matrix(n, k, t)
    exact = [0, len(t) - 1]
    C = Bm[exact]
    kkt = np.block([[2 * Bm.T @ Bm, C.T], [C, np.zeros((2, 2))]])
    sol, *_ = np.linalg.lstsq(kkt, np.vstack([2 * Bm.T @ samples, samples[exact]]),
                              rcond=None)
    return sol[:n]


def _quad_cap(loop, continuity, tension, lift=None, rim_bend=False):
    """Five patches closing a smooth outline without a pole: one in the middle
    and four around it (the layout of a quad-meshed sphere's cap). Where the
    outline's curvature jumps (straight runs meeting arcs), it is cut there
    instead: 4 m patches around an m x m middle (_jump_pieces).

    The outline is cut into four equal arcs. A smooth "dome" F over the unit
    disk carries the edges between the five patches: on the rim it is the
    boundary with its neighbours' cross tangent (and curvature), towards the
    middle it runs into a pole over the outline's centre (as Radial's), along
    a quintic Hermite in the radius. F is only evaluated on the spokes (rim to
    the middle patch's corners) and the middle patch's edges, never at the
    pole itself, so the pole's polar singularity never reaches a patch. Every
    inner edge takes its position and cross tangents from F, so neighbours
    meet with G1 (corners included: one smooth F gives them all one tangent
    plane); the outline keeps the requested continuity.
    """
    jumps = _curvature_jumps(loop)
    if jumps:
        # cut where the outline's curvature jumps (straight runs meeting arcs):
        # a patch edge is one smooth curve and cannot follow a jump inside it
        # (on a rounded square its normal missed the tube by 6 deg there), so the
        # jumps become corners between outer patches, 4 m of them round an
        # m x m middle
        pieces = _jump_pieces(loop, jumps)
        k = pieces[0][1]
        # each piece its share of the angle round the dome by its length (its
        # parameter runs evenly by length too), so the rim's speed does not jump
        # where pieces meet: F then turns smoothly across the spokes there
        sizes = [np.linalg.norm(np.diff(basis_matrix(len(p[0][0]), k, np.linspace(0, 1, 101))
                                        @ p[0][0], axis=0), axis=1).sum() for p in pieces]
        sectors = 2 * np.pi * np.r_[0.0, np.cumsum(sizes)] / np.sum(sizes)
        angle_map = _bend_angle_map(pieces, k) if rim_bend else None
        if angle_map is not None:
            sectors = angle_map[2]
        # a rim that runs straight and round in turns needs more harmonics, damped
        # (Lanczos) so they do not ring: cut off at 6, a straight run bowed in
        # and the dome kept that dent next to it (curvature changing sign)
        damp = np.sinc(np.arange(JUMP_HARMONICS + 1) / (JUMP_HARMONICS + 1.0))
    else:
        pieces, k = _equal_quarters(loop)
        sectors = np.arange(5) * np.pi / 2
        damp = np.ones(RIM_HARMONICS + 1)
        angle_map = None
    S = len(pieces)                 # outer patches
    m = S // 4                      # the middle is m x m patches
    n_piece = len(pieces[0][0][0])  # the inner edges get the same structure
    has_t = pieces[0][0][1] is not None
    has_a = has_t and pieces[0][0][2] is not None and continuity == 'G2'
    return _quad_cap_build(loop, pieces, sectors, damp, k, S, m, n_piece, has_t, has_a,
                           continuity, tension, lift, angle_map)


def _equal_quarters(loop):
    """The outline joined into one curve and cut into four arcs of equal length."""
    joined = loop[0]
    if len(loop) > 1:
        joined = _join_many(loop, bend=JOIN_BEND, closed=True)
    k = joined[1]
    # Close the outline exactly (the loop only closes within the gap tolerance):
    # F is differentiated across this point, so a gap there would read as a cliff.
    # Its first and second derivatives too, so the rim runs smoothly through
    # its start: a jump there shows as a curvature jump against the tube (G2).
    rows = [R.copy() if _is_rows(R) else R for R in joined[0]]
    n_j = len(rows[0])
    d1, e1 = basis_matrix(n_j, k, [0.0], 1)[0], basis_matrix(n_j, k, [1.0], 1)[0]
    d2, e2 = basis_matrix(n_j, k, [0.0], 2)[0], basis_matrix(n_j, k, [1.0], 2)[0]
    for R in rows[:3]:
        if _is_rows(R):
            R[0] = R[-1] = 0.5 * (R[0] + R[-1])
            g = 0.5 * (d1 @ R + e1 @ R)
            R[1] = (g - d1[0] * R[0]) / d1[1]
            R[-2] = (g - e1[-1] * R[-1]) / e1[-2]
            g = 0.5 * (d2 @ R + e2 @ R)
            R[2] = (g - d2[0] * R[0] - d2[1] * R[1]) / d2[2]
            R[-3] = (g - e2[-1] * R[-1] - e2[-2] * R[-2]) / e2[-3]
    # Four arcs of equal length (the parameter also counts the bends)
    tl = np.linspace(0.0, 1.0, 2001)
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(
        basis_matrix(n_j, k, tl) @ rows[0], axis=0), axis=1))]
    cuts = np.interp(np.linspace(0.0, 1.0, 5) * arc[-1], arc, tl)
    cuts[0], cuts[-1] = 0.0, 1.0
    return _side_pieces((rows, k, joined[2]), 4, cuts), k


def _quad_cap_build(loop, pieces, sectors, damp, k, S, m, n_piece, has_t, has_a, continuity,
                    tension, lift, angle_map=None):
    """_quad_cap's patches from its outline pieces (S = 4 m of them, piece i
    round the dome from angle sectors[i] to sectors[i + 1]); damp: the weights
    of the smooth rim's harmonics (their count is its length - 1)."""
    t_g = np.linspace(0.0, 1.0, 401)

    def even(p_, count):
        """Parameters of a piece at `count` points evenly spaced by length (its
        parameter also counts the bends, JOIN_BEND, so crowds the tight ones)."""
        arc_p = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(
            basis_matrix(n_piece, k, t_g) @ p_[0][0], axis=0), axis=1))]
        return np.interp(np.linspace(0.0, arc_p[-1], count), arc_p, t_g)

    # The cap's frame and pole, as Radial makes them.
    # (evenly by length round the outline: else a long oval's tight ends would
    # weigh more and lift the dome)
    samples = np.concatenate([basis_matrix(n_piece, k, even(p, 40)) @ p[0][0] for p in pieces])
    c0 = samples.mean(axis=0)
    radius = np.linalg.norm(samples - c0, axis=1).mean()
    if has_t:
        tq = [basis_matrix(n_piece, k, even(p, 12)) @ p[0][1] for p in pieces]
        axis = np.mean([v / max(np.linalg.norm(v), 1e-12) for v in np.concatenate(tq)], axis=0)
    else:
        axis = np.zeros(3)
    if np.linalg.norm(axis) < 1e-6:  # flat-ish ring (or curves only): the plane normal
        q = samples - c0
        axis = np.linalg.svd(q, full_matrices=False)[2][-1]
    axis /= max(np.linalg.norm(axis), 1e-12)
    h = (tension if lift is None else lift) if has_t else 0.0
    # Higher where the outline's highest point rises above its centre (a
    # slanted cut): the tube runs on upwards there, and a pole about as low as
    # that point bent the dome down again on its way in, a hollow next to the
    # middle (its curvature changed sign on 45 degree cuts). Added as a hypot,
    # so a gentle slant hardly lifts it (+6% at 17 degrees, +20% at 45).
    rise = max(float(((samples - c0) @ axis).max()), 0.0)
    pole = c0 + axis * radius * h
    if h > 0.0:
        pole = c0 + axis * h * np.hypot(radius, POLE_RISE * rise)
    L = np.linalg.norm(samples - pole, axis=1).mean()   # how far the cross tangents reach
    slope = 1.0 + (np.pi / 2 - 1.0) * min(max(h, 0.0), 1.0)  # outwards at the pole
    # and bending back towards the rim there, as a sphere's top (flat there, the
    # dome's curvature would dip in its middle)
    bend = -axis * radius * max(h, 0.0) * slope ** 2

    def rim(theta):
        """Boundary rows (E, a T, a^2 A) at angles theta (array), a T of length tension * L."""
        th = np.mod(theta, 2 * np.pi)
        if angle_map is None:
            idx = np.clip(np.searchsorted(sectors, th, side='right') - 1, 0, S - 1)
            x = idx + (th - sectors[idx]) / (sectors[idx + 1] - sectors[idx])
        else:
            x = np.interp(th, angle_map[0], angle_map[1])
            idx = np.clip(np.floor(x).astype(int), 0, S - 1)
        out = [np.zeros((len(x), 3)) for _ in range(3)]
        for i in range(S):
            sel = idx == i
            if not sel.any():
                continue
            Bm = basis_matrix(n_piece, k, np.clip(x[sel] - i, 0.0, 1.0))
            rows = pieces[i][0]
            E = Bm @ rows[0]
            out[0][sel] = E
            if not has_t:
                out[1][sel] = c0 - E
                continue
            # Every cross tangent the same length (tension * L): only its
            # direction matters for G1/G2 (A scales with the square). Joining the
            # sides scaled each by its own mean length, so where that length
            # varies around the outline (a slanted cut, a saddle) it jumped at
            # every side's end, and the jumps rippled the cap along the outline.
            T = Bm @ rows[1]
            a = (tension * L / np.maximum(np.linalg.norm(T, axis=1), 1e-12))[:, None]
            out[1][sel] = a * T
            if has_a:
                out[2][sel] = a * a * (Bm @ rows[2])
        return out

    # The rim with its ripples smoothed out (a few Fourier harmonics). The
    # neighbours' data ripple a little where their own patches meet, and carried
    # inwards those ripples bend the cap (curvature grows with their frequency
    # squared): inside, F follows this smooth rim, and the exact one only in a
    # band along the outline (where it must, for G2).
    th_s = np.linspace(0.0, 2 * np.pi, 256, endpoint=False)
    spectra = [np.fft.rfft(R, axis=0)[:len(damp)] / len(th_s) for R in rim(th_s)]

    def rim_smooth(theta):
        h = np.arange(len(damp))
        ph = np.exp(1j * np.outer(theta, h)) * damp[None]
        ph[:, 1:] *= 2.0
        return [np.real(ph @ C) for C in spectra]

    def polar(x, y):
        """The dome's rough shape (0 < r): quintic Hermite from rim to pole. Only
        a cone at the pole unless the rim is a circle, so it is only sampled away
        from there, for the smooth core below."""
        r = np.hypot(x, y)
        E, T, A = rim_smooth(np.arctan2(y, x))
        d = E - c0
        D = slope * (d - (d @ axis)[:, None] * axis)  # outward slope at the pole
        w = _hermite5((1.0 - r)[:, None])
        # s = 1 - r: f(0) = E, f'(0) = T, f''(0) = A; f(1) = pole, f'(1) = -D, f''(1) = bend
        return w[0] * E + w[1] * T + w[2] * A + w[3] * pole - w[4] * D + w[5] * bend

    # The core: a polynomial in (x, y) fitted to that shape on the outer ring
    # (where the patches meet the rim's data), so it is smooth everywhere, the
    # middle included. Quintic: a cubic could not hold a dome's even curvature
    # (no r^4), so the blend below had more to make up.
    powers = [(a, b) for a in range(CORE_DEG + 1) for b in range(CORE_DEG + 1 - a)]

    def mono(x, y, dx=0, dy=0):
        out = []
        for a, b in powers:
            if a < dx or b < dy:
                out.append(np.zeros_like(x))
                continue
            c = math.perm(a, dx) * math.perm(b, dy)   # a! / (a - dx)! ...
            out.append(c * x ** (a - dx) * y ** (b - dy))
        return np.stack(out, axis=1)

    rr, tt = np.meshgrid(np.linspace(CORE_FIT_LO, 0.95, 14), np.linspace(0, 2 * np.pi, 72,
                                                                  endpoint=False))
    xs, ys = (rr * np.cos(tt)).ravel(), (rr * np.sin(tt)).ravel()
    core, *_ = np.linalg.lstsq(mono(xs, ys), polar(xs, ys), rcond=None)

    def F(x, y):
        """The dome: the core, bent onto the rim's (E, T, A) by quintic Hermite
        weights in s = 1 - r over the ring CORE_R0 < r < 1. Those weights and
        their first two derivatives vanish at its inner edge, so inside it F is
        the core alone (smooth, no pole). Run to the middle, the blend grew like
        r^3 there, a curvature growing like |r| with the angle: a V-shaped dip
        in the middle patch's curvature at the centre (on ovals)."""
        r = np.maximum(np.hypot(x, y), 1e-12)
        theta = np.arctan2(y, x)
        E, T, A = rim_smooth(theta)
        c, s_ = x / r, y / r
        Q1 = mono(c, s_) @ core                                    # core on the rim,
        Qr = (c[:, None] * (mono(c, s_, 1, 0) @ core)               # its slope
              + s_[:, None] * (mono(c, s_, 0, 1) @ core))
        Qrr = (c[:, None] ** 2 * (mono(c, s_, 2, 0) @ core)          # and its bend
               + 2 * (c * s_)[:, None] * (mono(c, s_, 1, 1) @ core)
               + s_[:, None] ** 2 * (mono(c, s_, 0, 2) @ core))
        span = 1.0 - CORE_R0
        w = _hermite5(np.minimum((1.0 - r) / span, 1.0)[:, None])
        # d/ds = -d/dr: the core's own (value, s-slope, s-bend) on the rim are
        # (Q1, -Qr, Qrr); the weights blend in the difference to the rim's.
        out = (mono(x, y) @ core + w[0] * (E - Q1) + span * w[1] * (T + Qr)
               + span * span * w[2] * (A - Qrr))
        # The ripples: the exact rim's difference to the smooth one, as a Taylor
        # jet in s whose slope and bend terms fade out within RIM_BAND (weights 1
        # with zero slope and bend at the rim, so the rim's jet stays exact).
        s = (1.0 - r)[:, None]
        Ex, Tx, Ax = rim(theta)
        g = _hermite5(np.clip(s / RIM_BAND, 0.0, 1.0))[0]
        # The outline itself fades in over the whole outer ring: on a long oval
        # the smooth rim misses its tight ends by a lot, and squeezed into the
        # narrow band that difference bent the outer patches (a second
        # curvature bump from rim to middle). Not further in: the middle patch
        # cannot follow such tight ends (its seams then broke 1-4 deg).
        gE = _hermite5(np.clip(s / RIM_BAND_E, 0.0, 1.0))[0]
        return out + gE * (Ex - E) + g * (s * (Tx - T) + 0.5 * s * s * (Ax - A))

    # The middle region's boundary points, one per outer patch, on the rays
    # where the pieces meet (the corners of a square, unless the outline was
    # cut at curvature jumps): the spokes run along those rays, where F turns
    # from one piece to the next, so its crease there falls on a seam and never
    # inside a patch.
    rho = QUAD_CAP_INNER
    pm = rho * np.stack([np.cos(sectors[:S]), np.sin(sectors[:S])], axis=1)
    lines = [pm[[(j * m + r) % S for r in range(m + 1)]] for j in range(4)]
    bottom, right = lines[0], lines[1]
    top, left = lines[2][::-1], lines[3][::-1]   # walked from the left / bottom end

    def along(poly, s):
        """Points at s (0..1) along a polyline of m segments."""
        x = np.clip(s, 0.0, 1.0) * m
        i = np.minimum(x.astype(int), m - 1)
        f = (x - i)[:, None]
        return (1 - f) * poly[i] + f * poly[i + 1]

    def middle(s, t):
        """The middle region (a Coons map of its four boundary polylines)."""
        s_, t_ = s[:, None], t[:, None]
        return ((1 - t_) * along(bottom, s) + t_ * along(top, s)
                + (1 - s_) * along(left, t) + s_ * along(right, t)
                - (1 - s_) * (1 - t_) * bottom[0] - s_ * (1 - t_) * bottom[-1]
                - (1 - s_) * t_ * top[0] - s_ * t_ * top[-1])

    def outer_map(i):
        """Outer patch i: from its stretch of the rim to its stretch of the
        middle region's boundary."""
        qa, qb = pm[i], pm[(i + 1) % S]

        def P(u, v):
            a = sectors[i] + u * (sectors[i + 1] - sectors[i])
            inner = (1 - u)[:, None] * qa + u[:, None] * qb
            return (1 - v)[:, None] * np.stack([np.cos(a), np.sin(a)], 1) + v[:, None] * inner
        return P

    def mid_map(a, b):
        """Middle patch (a, b) of the m x m grid."""
        return lambda u, v: middle((a + u) / m, (b + v) / m)

    t = np.linspace(0.0, 1.0, 64)
    eps = 1e-5

    def surf(P, u, v):
        d = P(u, v)
        return F(d[:, 0], d[:, 1])

    # Loop sides of a quad: (u, v) along each, and the cross direction into the patch.
    one, zero = np.ones_like(t), np.zeros_like(t)
    walks = [((t, zero), (0, 1)), ((one, t), (-1, 0)),
             ((1 - t, one), (0, -1)), ((zero, 1 - t), (1, 0))]

    def side_rows(P, j):
        (u, v), (cu, cv) = walks[j]
        E = surf(P, u, v)
        # one-sided, into the patch: across an edge F may change its make (a
        # spoke at a curvature jump of the outline runs between two outline
        # pieces, whose speeds differ), and a central difference averaged the
        # two sides (the outline then missed the tube by 0.4 deg next to it)
        go = lambda h: surf(P, u + cu * h, v + cv * h)
        T = (-3 * E + 4 * go(eps) - go(2 * eps)) / (2 * eps)
        # Curvature across too (G2 inside): with the slopes alone, the two
        # patches each followed F's bend only as well as their own fit, and on
        # steep slants the middle patch missed by 4% (G1). The outline's rows
        # win at the outer patches' corners (lead=0): F's bend across a spoke
        # there feels the tube's own seams, and averaged in it broke the
        # outline's G2 (up to 48% on a two-patch tube).
        A = None
        if has_a:
            e2 = 1e-4
            A = _fit_rows((2 * E - 5 * go(e2) + 4 * go(2 * e2) - go(3 * e2)) / (e2 * e2),
                          t, n_piece, k)
        return [_fit_rows(E, t, n_piece, k), _fit_rows(T, t, n_piece, k), A, 1.0]

    # One copy of every inner edge's points, so neighbours share them exactly:
    # keyed by its ends on the unit disk, fitted once and reversed for the
    # patch that walks it the other way.
    edges = {}

    def shared(P, j):
        d = P(*walks[j][0])
        a, b = tuple(np.round(d[0], 9) + 0.0), tuple(np.round(d[-1], 9) + 0.0)
        if (b, a) in edges:
            return edges[(b, a)][::-1]
        if (a, b) not in edges:
            edges[(a, b)] = _fit_rows(F(d[:, 0], d[:, 1]), t, n_piece, k)
        return edges[(a, b)]

    def fitted(P):
        """The net (n, n) whose surface follows F over the patch's domain map P."""
        def inside(nu, ku, nv, kv):
            g = np.linspace(0.0, 1.0, 3 * max(nu, nv))
            U, V = np.meshgrid(g, g, indexing='ij')
            S = surf(P, U.ravel(), V.ravel()).reshape(len(g), len(g), 3)
            Pu = np.linalg.pinv(basis_matrix(nu, ku, g))
            Pv = np.linalg.pinv(basis_matrix(nv, kv, g))
            return np.einsum('ia,abc,jb->ijc', Pu, S, Pv)
        return inside

    # Which way each outer patch faces: the loop side its outline piece lies on.
    probes = [(j, tt, basis_matrix(len(sd[0][0]), sd[1], [tt])[0] @ sd[0][0])
              for j, sd in enumerate(loop) for tt in np.linspace(0.02, 0.98, 25)]

    def facing(i):
        if not has_t:
            return axis
        m = basis_matrix(n_piece, k, [0.5])[0] @ pieces[i][0][0]
        j, tt, _ = min(probes, key=lambda pr: np.linalg.norm(pr[2] - m))
        return _side_normal(loop[j], tt)

    patches = []
    for i in range(S):
        P = outer_map(i)
        E, T, A = pieces[i][0][:3]
        if has_t:  # the patch's own cross derivatives of F at the rim
            u, v = walks[0][0]
            e2 = 1e-4
            Sp, S0, Sm = surf(P, u, v + e2), surf(P, u, v), surf(P, u, v - e2)
            Tv = _fit_rows((Sp - Sm) / (2 * e2), t, n_piece, k)
            Av = _fit_rows((Sp - 2 * S0 + Sm) / (e2 * e2), t, n_piece, k) if has_a else None
            out_side = ([E, Tv, Av, 1.0], k, 0.0)
        else:
            out_side = ([E, None, None], k, 0.0)
        s1, s2, s3 = (side_rows(P, j) for j in (1, 2, 3))
        s1[0], s2[0], s3[0] = shared(P, 1), shared(P, 2), shared(P, 3)
        quad = [out_side, (s1, k, 0.0), (s2, k, 0.0), (s3, k, 0.0)]
        net, orders = quad_net(quad, continuity, tension, STAR_POINTS, g1_first=True,
                               inside=fitted(P), lead=0)
        patches.append((net, orders, facing(i)))
    for b in range(m):
        for a in range(m):
            P = mid_map(a, b)
            mid = []
            for j in range(4):
                s = side_rows(P, j)
                s[0] = shared(P, j)
                mid.append((s, k, 0.0))
            net, orders = quad_net(mid, continuity, tension, STAR_POINTS, g1_first=True,
                                   inside=fitted(P))
            patches.append((net, orders, None))  # faced like the outer ones by the caller
    return patches


SMOOTH_CORNER = 30.0  # deg: boundary turning less than this is not a real corner


def _quad_cap_problem(loop):
    """Why the quad cap cannot fill this loop (None if it can). It cuts the
    outline into four equal arcs wherever they fall, so a real corner would land
    inside an edge, and one side's neighbour slope cannot carry over to a curve."""
    kinds = {(rows[1] is None, rows[2] is None) for rows, _, _ in loop}
    if len(kinds) > 1:
        return "Quad Cap needs all patch edges (or all curves): use Radial"
    turn = max(_corner_turn(loop))
    if turn >= SMOOTH_CORNER:
        return "Quad Cap needs a smooth outline (a corner turns %.0f deg): use Radial" % turn
    return None


def _side_samples(side, t):
    """Every row of a side (edge points, T, A) at parameters t: list aligned with rows."""
    rows, k, _ = side
    Bm = basis_matrix(len(rows[0]), k, t)
    return [Bm @ R if _is_rows(R) else None for R in rows[:3]]


def _join_sides(a, b, spans=48, k=6):
    """One side running along side a and then side b (which starts where a ends).

    Both are sampled by arc length and refitted on one B-spline, every row on the
    same parameters. The cross rows are scaled so both pieces reach equally far
    (T by s, A by s^2: the same patch, reparametrised across), else a narrow
    neighbour (a fillet) next to a wide one would pull the fill's rows apart.
    """
    return _join_many([a, b], spans, k)


def _join_many(sides, spans=48, k=6, bend=0.0, closed=False):
    """_join_sides for any number of consecutive sides (each starts where the
    previous one ends). Exact at both ends and at every junction.

    bend > 0 gives the joined side's parameter to tight bends as well as to
    length (see JOIN_BEND); closed: the sides run round a loop (the bend
    where it closes counts at both ends)."""
    pieces = []
    for side in sides:
        t = np.linspace(0.0, 1.0, 60)
        E, T, A = _side_samples(side, t)
        length = np.linalg.norm(np.diff(E, axis=0), axis=1).sum()
        pieces.append((E, T, A, length))
    scale = [1.0 / max(np.linalg.norm(T, axis=1).mean(), 1e-12) if T is not None else 1.0
             for _, T, _, _ in pieces]
    reach = np.mean([p[3] for p in pieces])           # a common, sensible size
    E = np.concatenate([pieces[0][0]] + [p[0][1:] for p in pieces[1:]])
    rows = [E]
    for r in (1, 2):
        if any(pc[r] is None for pc in pieces):
            rows.append(None)
            continue
        p = r                                          # T scales by s, A by s^2
        parts = [pc[r] * (sc * reach) ** p for pc, sc in zip(pieces, scale)]
        rows.append(np.concatenate([parts[0]] + [q[1:] for q in parts[1:]]))
    d = np.diff(E, axis=0)
    ds = np.linalg.norm(d, axis=1)
    step = ds
    if bend > 0.0:
        # turning between neighbouring chords, half to each, in units of the
        # length a circle of the same perimeter turns by it (so a circle keeps
        # its parameter)
        u = d / np.maximum(ds, 1e-30)[:, None]
        turn = np.arccos(np.clip((u[1:] * u[:-1]).sum(1), -1.0, 1.0))
        turn_seg = np.r_[0.0, 0.5 * turn] + np.r_[0.5 * turn, 0.0]
        if closed:
            wrap = np.arccos(np.clip(u[0] @ u[-1], -1.0, 1.0))
            turn_seg[0] += 0.5 * wrap
            turn_seg[-1] += 0.5 * wrap
        # spread over about a span: the sides' own curvature may jump where
        # they meet, and a jump in the parameter's speed is one a smooth
        # curve cannot follow
        mid = np.cumsum(ds) - 0.5 * ds
        gap = np.abs(mid[:, None] - mid[None])
        if closed:
            gap = np.minimum(gap, ds.sum() - gap)
        wt = np.exp(-(gap / (JOIN_SMOOTH * ds.sum() / spans)) ** 2)
        turn_seg = wt @ turn_seg / wt.sum(1) * (turn_seg.sum() / max((wt @ turn_seg / wt.sum(1)).sum(), 1e-30))
        step = ds + bend * ds.sum() / (2 * np.pi) * turn_seg
    seg = np.r_[0.0, np.cumsum(step)]
    t = seg / seg[-1]
    n = spans + k - 1
    Bm = basis_matrix(n, k, t)
    # Exact at both ends and at the junctions (the neighbours' shared corners, where
    # To Mesh welds them): least squares with those samples as constraints.
    exact = [0] + [int(i) for i in np.cumsum([len(pc[0]) - 1 for pc in pieces])]
    C = Bm[exact]
    loose = 0
    if closed:
        # round the loop: the last junction is the first one, and the curve runs
        # on through it (position, slope and bend alike), so it needs no patching
        # up afterwards (a one-sided fit there bends differently on each side)
        exact = exact[:-1]
        C = np.vstack([Bm[exact]] + [basis_matrix(n, k, [1.0], o)[0] - basis_matrix(n, k, [0.0], o)[0]
                                     for o in (0, 1, 2)])
        loose = 3
    m = len(C)
    kkt = np.block([[2 * Bm.T @ Bm, C.T], [C, np.zeros((m, m))]])
    fitted = []
    for R in rows:
        if R is None:
            fitted.append(None)
            continue
        rhs = np.vstack([2 * Bm.T @ R, R[exact], np.zeros((loose, R.shape[1]))])
        sol, *_ = np.linalg.lstsq(kkt, rhs, rcond=None)
        fitted.append(sol[:n])
    return fitted, k, sides[0][2]


def merge_smooth_corners(loop):
    """Join neighbouring sides that continue each other smoothly (a fillet's end
    edge and the wall it runs into), so the hole is filled by its real corners.

    A quad corner where the boundary runs straight on folds the fill. Sides are
    joined only when both carry the same kind of rows (two patch edges, or two
    curves) and at least three real corners remain; otherwise the loop is kept.
    """
    loop = list(loop)
    while len(loop) > 3:
        turns = _corner_turn(loop)
        real = sum(t >= SMOOTH_CORNER for t in turns)
        cand = [j for j, t in enumerate(turns) if t < SMOOTH_CORNER
                and (loop[j - 1][0][1] is None) == (loop[j][0][1] is None)
                and (loop[j - 1][0][2] is None) == (loop[j][0][2] is None)]
        if real < 3 or not cand:
            break
        j = cand[0]
        joined = _join_sides(loop[j - 1], loop[j])
        if j == 0:
            loop = [joined] + loop[1:-1]
        else:
            loop = loop[:j - 1] + [joined] + loop[j + 1:]
    return loop


def _loop_ref(loop):
    """The way a hole faces, from its patch sides: their normals summed as the loop
    runs (the same way round for every side), then turned to face the way most
    neighbours do. Summing the neighbours' own normals cancelled out where they
    face different ways (the halves of test-11's pipes), and the star's centre
    plane came out of a zero vector (the quads twisted around it)."""
    ref, facing = np.zeros(3), 0.0
    for s in loop:
        if s[0][1] is None:
            continue
        v = _side_normal(s)
        v = v / max(np.linalg.norm(v), 1e-12)
        sign = s[2] if s[2] != 0.0 else 1.0
        ref += sign * v
        facing += 1.0 if sign > 0 else -1.0
    return -ref if facing < 0 else ref


CONCAVE_TURN = 30.0   # deg: a corner turning back by more than this is concave
CONCAVE_SNAP = 0.12   # a cut landing this close (of the side's parameter) to a corner goes to it
STEEP_SIN = 0.5       # steep_ends: a side leaving the hole's plane steeper than 30 deg off its normal


def _point_normal(side, t):
    """Unit normal of a patch side's own surface at parameter t (None for a curve)."""
    if side[0][1] is None:
        return None
    v = _side_normal(side, t)
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else None


def _concave_split(loop, ref, steep_ends=False):
    """Two smaller loops, cut from the hole's most concave corner, or None.

    Filled around one centre, a hole with a concave corner (an L) folds: the
    corner quad there opens wider than 180 degrees and turns over (the bench's
    L-shaped hole: normals 89 deg off). The cut runs from that corner along the
    bisector of its opening to where it meets the far side, which is cut there
    (or to a corner close by: an L is cut corner to corner into two four-sided
    halves). Running straight on along one of the corner's sides instead left a
    straight-through "corner" in one half, filled Radial and bulging. The cut is
    a curve that leaves both ends in their surfaces' tangent planes; it is a
    curve side of both halves, so with curve_tangents both meet G1 along it.
    """
    from .nurbs import basis_matrix as bm
    N = len(loop)
    if N < 4:
        return None
    n = ref / max(np.linalg.norm(ref), 1e-12)
    if np.linalg.norm(ref) < 1e-12:
        return None
    ends = []
    for (rows, k, _) in loop:
        E = rows[0]
        ends.append((bm(len(E), k, 0.0, 1)[0] @ E, bm(len(E), k, 1.0, 1)[0] @ E))
    turns = []
    for j in range(N):
        a, b = ends[j - 1][1], ends[j][0]
        turns.append(np.degrees(np.arctan2(np.dot(np.cross(a, b), n), np.dot(a, b))))
    if steep_ends:
        # (v0.95.19) a side whose end runs out of the hole's plane (a tube's
        # half ring: its ends are square to the plane through the tubes) has
        # no turn there to speak of: measured anyway it came out 175 deg, and
        # the cut sliced the tube end off (test-21: creases of 90 deg)
        def steep(v):
            return np.linalg.norm(v - np.dot(v, n) * n) < STEEP_SIN * max(np.linalg.norm(v), 1e-12)
        turns = [0.0 if steep(ends[j - 1][1]) or steep(ends[j][0]) else t
                 for j, t in enumerate(turns)]
    way = 1.0 if sum(turns) >= 0 else -1.0
    j = int(np.argmin([way * t for t in turns]))
    if way * turns[j] > -CONCAVE_TURN:
        return None
    c = loop[j][0][0][0]
    samples = []
    ts = np.linspace(0.0, 1.0, 65)
    for (rows, k, _) in loop:
        samples.append(bm(len(rows[0]), k, ts) @ rows[0])
    flat = lambda v: v - np.dot(v, n) * n
    best = None
    a = flat(ends[j - 1][1])
    b = flat(ends[j][0])
    a, b = a / max(np.linalg.norm(a), 1e-12), b / max(np.linalg.norm(b), 1e-12)
    for d in (a - b,):          # into the hole, halving the concave corner's opening
        if np.linalg.norm(d) < 1e-9:
            return None
        d = d / np.linalg.norm(d)
        side_dir = np.cross(n, d)
        for i in range(N):
            if i in (j, (j - 1) % N):
                continue
            P = samples[i] - c
            x, y = P @ d, P @ side_dir
            for q in range(len(ts) - 1):
                if y[q] * y[q + 1] > 0 or (y[q] == y[q + 1]):
                    continue
                f = y[q] / (y[q] - y[q + 1])
                dist = x[q] + f * (x[q + 1] - x[q])
                if dist <= 1e-9:
                    continue
                if best is None or dist < best[0]:
                    best = (dist, i, ts[q] + f * (ts[q + 1] - ts[q]), d)
    if best is None:
        return None
    _, i, t, d = best
    if t < CONCAVE_SNAP:
        t = 0.0
    elif t > 1.0 - CONCAVE_SNAP:
        t = 1.0
    side_i = loop[i]
    h = bm(len(side_i[0][0]), side_i[1], t) @ side_i[0][0]
    # the cut: a cubic leaving both ends in their surfaces' tangent planes
    nc = _point_normal(loop[j], 0.0)
    if nc is None:
        nc = _point_normal(loop[j - 1], 1.0)
    nh = _point_normal(side_i, t)
    L = np.linalg.norm(h - c)
    def tangent(normal):
        v = d if normal is None else d - np.dot(d, normal) * normal
        return v / max(np.linalg.norm(v), 1e-12) * L
    m0, m1 = tangent(nc), tangent(nh)
    u = np.linspace(0.0, 1.0, 33)[:, None]
    pts = ((2 * u ** 3 - 3 * u ** 2 + 1) * c + (u ** 3 - 2 * u ** 2 + u) * m0
           + (-2 * u ** 3 + 3 * u ** 2) * h + (u ** 3 - u ** 2) * m1)
    cut, _ = side_from_curve(pts)
    cut[0][0][0], cut[0][0][-1] = c, h
    # the two halves, each running the same way round as the hole
    after = [loop[(j + q) % N] for q in range((i - j) % N)]          # sides j .. i-1
    before = [loop[(i + 1 + q) % N] for q in range((j - i - 1) % N)]  # sides i+1 .. j-1
    if t <= 0.0:                     # the cut ends on the corner side i starts at
        first, second = after + [_rev(cut)], [cut, side_i] + before
    elif t >= 1.0:                   # ... or on the one it ends at
        first, second = after + [side_i, _rev(cut)], [cut] + before
    else:
        first = after + [_sub_side(side_i, 0.0, t), _rev(cut)]
        second = [cut, _sub_side(side_i, t, 1.0)] + before
    if len(first) < 3 or len(second) < 3:
        return None
    return first, second


def fill_patches(sides, continuity='G2', tension=1.0, tol=1e-3, layout='AUTO', merge=False,
                 quad=False, curve_planes=False, fair_inside=False, split_concave=False,
                 aim_curved=False, corner_reach=False, cusp_smooth=False, close_gaps=False,
                 fair_spaced=False, spoke_curv=False, fine=False, any_order=False, rim_bend=False,
                 spoke_bend=False, steep_ends=False, _depth=0):
    """Nets filling the hole bounded by `sides` (from side_from_patch/curve).

    layout: 'GRID' = one patch for four sides, else one quad per corner around
    a centre; 'RADIAL' = one patch per side meeting at a centre pole (caps,
    e.g. closing the end of a tube); 'AUTO' picks RADIAL when some boundary
    "corner" is smooth (quads would be crushed there), GRID otherwise;
    'QUAD' = a middle patch with four around it (no pole), for an outline
    without real corners whose sides are all patch edges (or all curves).
    G0 uses the boundary's position only: no neighbour's slope bends the
    inside and a radial pole stays on the boundary's centroid, so a planar
    boundary gives a flat lid.
    merge: for GRID and AUTO, first join sides that continue each other smoothly
    (merge_smooth_corners), so a "four-sided" hole that is really a triangle (a
    fillet's end edge running into its wall) is filled by its three real
    corners instead of folding at the false one. Off for recipes made before it
    existed: their part count must not change.
    quad: AUTO picks QUAD instead of RADIAL where it can (an outline without
    real corners, sides all of one kind). Off for recipes made before it existed.
    curve_planes: curve sides between patch edges get a tangent plane from those
    edges (curve_tangents), so two fills sharing a curve meet G1 along it. Off
    for recipes made before it existed: their shape must not change.
    fair_inside: the corner quads' insides are smoothed past the sides' rows
    (quad_net's fair). Off for recipes made before it existed.
    split_concave: a hole with a concave corner is first cut in two there
    (_concave_split), each half filled on its own (Grid and Auto only). Off for
    recipes made before it existed: their part count must not change.
    aim_curved: the star's centre is aimed along the sides' curvature too
    (_star_quads). Off for recipes made before it existed.
    corner_reach: the star's half-sides reach at right-angled corners as far as
    the edge they meet (_corner_reach). Off for recipes made before it existed.
    cusp_smooth: a four-sided hole with cusps caps its sides' reach smoothly
    (quad_net). Off for recipes made before it existed.
    fair_spaced: fair_inside over the control points' own spacing (no ridge along
    the spokes). Off for recipes made before it existed.
    spoke_curv: the star's spokes carry a curvature across them (_star_quads)
    instead of none. Off for recipes made before it existed.
    fine: four-sided fills and the star's corner quads get STAR_POINTS_FINE
    points a side, not STAR_POINTS. Off for recipes made before it existed.
    close_gaps: picked edges that leave gaps are joined by gap curves
    (chain_with_gaps) instead of failing with "do not form a closed loop".
    any_order: the loop is found from the sides' positions (chain_shortest), so
    the pick order does not change the fill. Off for recipes made before it existed.
    spoke_bend: the star's spokes bend at both ends as the hole does (_spoke_bends)
    instead of leaving and arriving straight. Off for recipes made before it existed.
    steep_ends: split_concave does not count a corner where a side runs out
    of the hole's plane (a tube's half ring) as concave, and gap curves never
    leave a patch back over it (_gap_end's out). Off for recipes made before
    it existed.
    rim_bend: a Quad Cap whose outline has tight rounds gives them more of the
    angle round its dome (_bend_angle_map). Off for recipes made before it existed.
    Returns [(net, orders)].
    """
    if continuity not in ('G0', 'G1', 'G2'):
        raise ValueError("continuity must be G0, G1 or G2")
    if len(sides) < 2:
        raise ValueError("a hole needs at least two sides")
    patch_first = sorted(sides, key=lambda s: s[0][1] is None)
    if patch_first[0][0][1] is None:
        raise ValueError("pick at least one patch edge (only curves: use Coons)")
    if any_order and _depth == 0:
        loop, _ = chain_shortest(patch_first, tol, close_gaps, steep_ends)
    elif close_gaps and _depth == 0:
        loop, _ = chain_with_gaps(patch_first, tol)
    else:
        loop = order_loop(patch_first, tol)
    if split_concave and layout in ('AUTO', 'GRID') and _depth < 4:
        halves = _concave_split(loop, _loop_ref(loop), steep_ends)
        if halves is not None:
            return [part for half in halves
                    for part in fill_patches(half, continuity, tension, tol, layout, merge, quad,
                                             curve_planes, fair_inside, split_concave, aim_curved,
                                             corner_reach, cusp_smooth, False, fair_spaced,
                                             spoke_curv, fine, False, rim_bend=rim_bend,
                                             spoke_bend=spoke_bend, steep_ends=steep_ends,
                                             _depth=_depth + 1)]
    inferred = ()
    if curve_planes and continuity != 'G0':
        before = loop
        loop = curve_tangents(loop)
        inferred = {id(s[0][0]) for s, b in zip(loop, before) if s[0][1] is not None and b[0][1] is None}
    star_fair = ('spaced' if fair_spaced else True) if fair_inside else False
    points = STAR_POINTS_FINE if fine else STAR_POINTS
    # Which way the fill faces comes from the neighbours, even for G0.
    ref = _loop_ref(loop)
    flat = continuity == 'G0'
    if flat:
        loop = [([rows[0], None, None], k, sign) for rows, k, sign in loop]
    grid = None
    if merge and layout in ('AUTO', 'GRID') and len(loop) > 3:
        joined = merge_smooth_corners(loop)
        if len(joined) < len(loop):
            if len(loop) == 4 and len(joined) == 3:
                # the star's centre and its tangent plane from a one-patch fill of the
                # same hole: averaging the sides' tangent planes puts it too deep
                # (or too high) on a corner that wraps around
                gnet, gorders = quad_net(loop, continuity, tension, points, g1_first=True)
                grid = (eval_points(gnet, gorders, [0.5], [0.5])[0],
                        np.cross(eval_points(gnet, gorders, [0.5], [0.5], 1, 0)[0],
                                 eval_points(gnet, gorders, [0.5], [0.5], 0, 1)[0]))
            loop = joined
            layout = 'GRID'
    if layout == 'AUTO':
        layout = 'RADIAL' if (len(loop) < 3 or min(_corner_turn(loop)) < SMOOTH_CORNER)             else 'GRID'
        if layout == 'RADIAL' and quad and _quad_cap_problem(loop) is None:
            layout = 'QUAD'
    if layout == 'QUAD':
        problem = _quad_cap_problem(loop)
        if problem:
            raise ValueError(problem)
        parts = _quad_cap(loop, continuity, tension, lift=0.0 if flat else None,
                          rim_bend=rim_bend)
        # compared with the tube next to the outline (v = 0): a narrow or skewed
        # outer patch's middle already turns across the tube's normal
        out = [(_orient(net, orders, ref) if flat else _orient(net, orders, side_ref, (0.5, 0.05)),
                orders) for net, orders, side_ref in parts if side_ref is not None]
        # the middle faces the way the outer patches do next to it
        mid_ref = np.sum([np.cross(eval_points(n, o, [0.5], [0.9], 1, 0)[0],
                                   eval_points(n, o, [0.5], [0.9], 0, 1)[0]) for n, o in out],
                         axis=0)
        return out + [(_orient(net, orders, mid_ref), orders)
                      for net, orders, side_ref in parts if side_ref is None]
    if layout == 'RADIAL':
        return [(_orient(net, orders, ref if flat else side_ref), orders)
                for net, orders, side_ref in _radial_patches(
                    loop, continuity, tension, lift=0.0 if flat else None)]
    if len(loop) < 3:
        raise ValueError("two sides can only be filled radially")
    if len(loop) == 4:
        cusp4 = max(_corner_turn(loop)) > 180.0 - CUSP_ANGLE
        # a four-sided hole with cusps keeps STAR_POINTS: finer, its thin wedges
        # turned over (the bench's cusp_cross: seams 180 deg)
        nets = [quad_net(loop, continuity, tension, STAR_POINTS if cusp4 else points, g1_first=True,
                         cusp=cusp4, cusp_smooth=cusp_smooth)]
    elif grid is not None:
        centre, normal = grid
        normal = normal * (1.0 if np.dot(normal, ref) >= 0 else -1.0)
        nets = _star_quads(loop, ref, continuity, tension, centre=centre, normal=normal,
                           aim_flat=inferred, fair=star_fair, aim_curved=aim_curved,
                           corner_reach=corner_reach, spoke_curv=spoke_curv,
                           points=points, spoke_bend=spoke_bend)
    else:
        nets = _star_quads(loop, ref, continuity, tension, aim_flat=inferred,
                           fair=star_fair, aim_curved=aim_curved, corner_reach=corner_reach,
                           spoke_curv=spoke_curv, points=points, spoke_bend=spoke_bend)
    return [(_orient(net, orders, ref), orders) for net, orders in nets]


def fill_net(sides, continuity='G2', tension=1.0, tol=1e-3):
    """Single net filling a four-sided hole of patch edges [(P, orders, edge)]."""
    if len(sides) != 4:
        raise ValueError("pick exactly four edges")
    raw = [side_from_patch(P, orders, edge) for P, orders, edge in sides]
    return fill_patches(raw, continuity, tension, tol)[0]
