"""Bridge the gap between two separate patch edges with a blend patch.

Across the gap the blend is a degree-5 Bezier: the first rows follow edge A's
Taylor expansion and the last rows edge B's, so both seams are G1 or G2 over
their full length (no collapsed corner, unlike Corner Fill).
"""
import numpy as np

from .corner import _refit, _side
from .fill import _structure
from .nurbs import basis_matrix, fit_polyline as _fit_polyline

DEGREE = 5


def arc_handles(Ea, Da, Eb, Db):
    """Per row, the handle length of a cubic from Ea[i] leaving along Da[i]
    (unit) to Eb[i] arriving against Db[i] (unit, pointing back into the curve)
    that makes a circular arc where the turn is planar: chord / 3 for no turn,
    up to 2/3 of it for a U-turn (as fill.gap_side)."""
    chord = np.linalg.norm(Eb - Ea, axis=1)
    turn = np.arccos(np.clip((Da * -Db).sum(axis=1), -1.0, 1.0))
    half = np.maximum(np.sin(0.5 * turn), 1e-9)
    arc = 4.0 / 3.0 * np.tan(0.25 * turn) * chord / (2.0 * half)
    return np.where(turn < 1e-3, chord / 3.0, arc)


ARC_PLANE_WEIGHT = 1e8   # _normal_fit: how much more keeping in the tangent plane counts


def _normal_fit(E, T, R, k, target=None):
    """Control rows R (one per edge control point, wanted as they are) moved as
    little as possible so that along the whole edge the curve they make has the
    normal component `target(s, N)` (none: lies in the tangent plane spanned by
    the edge and T). The first and last stay put, so two bridges sharing a
    corner keep sharing their side curve."""
    n = len(E)
    if n <= 4:
        return R
    s = np.linspace(0.0, 1.0, 8 * n)
    Bm, Bd = basis_matrix(n, k, s), basis_matrix(n, k, s, 1)
    N = np.cross(Bd @ E, Bm @ T)
    N /= np.maximum(np.linalg.norm(N, axis=1), 1e-30)[:, None]
    b = np.zeros(len(s)) if target is None else target(Bm, Bd, N)
    C = (Bm[:, :, None] * N[:, None, :]).reshape(len(s), 3 * n)    # N(s) . D(s)
    free = np.ones(3 * n, bool)
    free[:6] = free[-6:] = False         # two rows at each end (see _arc_rows)
    x0 = R.reshape(-1)
    Cf = C[:, free]
    lhs = np.eye(free.sum()) + ARC_PLANE_WEIGHT * Cf.T @ Cf
    rhs = x0[free] + ARC_PLANE_WEIGHT * Cf.T @ (b - C[:, ~free] @ x0[~free])
    x = x0.copy()
    x[free] = np.linalg.solve(lhs, rhs)
    return x.reshape(n, 3)


def _arc_rows(E, T, A, h, k, continuity):
    """First (and for G2 second) cross-derivative rows of an 'arc' bridge side:
    T scaled by h per row, kept G1 (in the tangent plane); A by h^2 per row,
    kept G2 (the normal part of the second derivative the patch's own
    curvature asks for, along the whole edge).

    The reach is the same for the last two rows at each end: the rows next to
    a side then run alongside it, so a bridge meets the one beside it (the
    other half of a pipe) without a crease (0.25 deg when they differed)."""
    h = np.array(h, float)
    if len(h) <= 4:
        h[:] = h.mean()                  # too few rows to vary it and stay exact
    else:
        h[1], h[-2] = h[0], h[-1]
    D1 = _normal_fit(E, T, h[:, None] * T, k)
    if continuity != 'G2':
        return D1, None

    def second(Bm, Bd, N):
        # D1 = alpha T + beta E' along the edge; G2 asks N.D2 = alpha^2 N.A
        # + 2 alpha beta N.dT/ds + beta^2 N.E''
        d1, t, e1 = Bm @ D1, Bm @ T, Bd @ E
        M = np.stack([t, e1], axis=2)                       # (m, 3, 2)
        coef = np.array([np.linalg.lstsq(M[j], d1[j], rcond=None)[0] for j in range(len(d1))])
        al, be = coef[:, 0], coef[:, 1]
        Bdd = basis_matrix(len(E), k, np.linspace(0.0, 1.0, len(d1)), 2)
        nA = (N * (Bm @ A)).sum(1)
        ndT = (N * (Bd @ T)).sum(1)
        nE2 = (N * (Bdd @ E)).sum(1)
        return al * al * nA + 2 * al * be * ndT + be * be * nE2
    D2 = _normal_fit(E, T, (h * h)[:, None] * A, k, second)
    return D1, D2


def blend_net(Pa, orders_a, edge_a, Pb, orders_b, edge_b,
              continuity='G2', tension=1.0, flip=False, reach='mean'):
    """Net of the patch bridging edge_a of Pa and edge_b of Pb.

    Edge ends are paired so the bridge does not twist; `flip` pairs them the
    other way. reach: how far the tangent rows reach into the bridge (one
    length per side, so the Taylor rows stay exact): 'mean' from the whole
    edges' width and tangents; 'corners' from the two ends only, so bridges
    between neighbouring pieces of two rings (the two halves of two tube ends)
    build the same curve along the edge they share; 'arc' (v0.95.18) one per
    row across, each as long as a circular arc between that row's two ends
    needs (arc_handles), so a bend is round all across: with one length for
    every row the outside of a bend (the longer way round) came out nearly
    straight, bent sharply at both ends (test-20). The same for no turn as
    'mean', and two half bridges still share their side curve (it depends on
    the corner's points and directions only). Returns (net, orders).
    """
    if continuity not in ('G0', 'G1', 'G2'):
        raise ValueError("continuity must be G0, G1 or G2")
    sa, ka, sign_a = _side(np.asarray(Pa, float), orders_a, edge_a)
    sb, kb, _ = _side(np.asarray(Pb, float), orders_b, edge_b)
    Ea, Eb = sa[0], sb[0]
    straight = np.linalg.norm(Ea[0] - Eb[0]) + np.linalg.norm(Ea[-1] - Eb[-1])
    crossed = np.linalg.norm(Ea[0] - Eb[-1]) + np.linalg.norm(Ea[-1] - Eb[0])
    if (crossed < straight) != bool(flip):
        sb = [R[::-1] for R in sb]

    na, nb = len(sa[0]), len(sb[0])
    n, k = _structure(na, ka, nb, kb, min_points=2)
    (Ea, Ta, Aa), (Eb, Tb, Ab) = _refit(sa, na, ka, n, k), _refit(sb, nb, kb, n, k)

    width = np.linalg.norm(Ea - Eb, axis=1).mean()
    if width < 1e-9:
        raise ValueError("the edges coincide; use Match Edge instead")
    d = DEGREE
    rows = [None] * (d + 1)
    rows[0], rows[d] = Ea, Eb
    if continuity == 'G0':
        for i in range(1, d):
            rows[i] = Ea + (Eb - Ea) * (i / d)
    else:
        # Constant reach per side keeps the Taylor rows exact (pure rescaling).
        ha = tension * width / max(np.linalg.norm(Ta, axis=1).mean(), 1e-12)
        hb = tension * width / max(np.linalg.norm(Tb, axis=1).mean(), 1e-12)
        if reach == 'corners':
            # (within half and twice the edge-wide reach: a collapsed corner,
            # whose tangent vanishes, must not blow the bridge up)
            ends = [0, -1]
            w = np.linalg.norm(Ea[ends] - Eb[ends], axis=1).mean()
            ha = np.clip(tension * w / max(np.linalg.norm(Ta[ends], axis=1).mean(), 1e-12),
                         0.5 * ha, 2.0 * ha)
            hb = np.clip(tension * w / max(np.linalg.norm(Tb[ends], axis=1).mean(), 1e-12),
                         0.5 * hb, 2.0 * hb)
        if reach == 'arc':
            la = np.maximum(np.linalg.norm(Ta, axis=1), 1e-12)
            lb = np.maximum(np.linalg.norm(Tb, axis=1), 1e-12)
            h = tension * arc_handles(Ea, Ta / la[:, None], Eb, Tb / lb[:, None])
            ha, hb = (3.0 * h / la)[:, None], (3.0 * h / lb)[:, None]   # cubic -> derivative
            # (one scale per row is not one scale along the edge: kept G1/G2 by
            # _arc_rows, or a dome bridged to an arc patch was 0.18 deg off G1)
            D1a, D2a = _arc_rows(Ea, Ta, Aa, ha[:, 0], k, continuity)
            D1b, D2b = _arc_rows(Eb, Tb, Ab, hb[:, 0], k, continuity)
            rows[1], rows[d - 1] = Ea + D1a / d, Eb + D1b / d
            if continuity == 'G2':
                rows[2] = 2 * rows[1] - Ea + D2a / (d * (d - 1))
                rows[d - 2] = 2 * rows[d - 1] - Eb + D2b / (d * (d - 1))
            else:
                # the cubic arc raised to degree d (its inner points too: a
                # straight middle is what flattened a bend's outside)
                c1, c2 = Ea + D1a / 3.0, Eb + D1b / 3.0
                rows[2] = (Ea + 6.0 * c1 + 3.0 * c2) / 10.0
                rows[d - 2] = (3.0 * c1 + 6.0 * c2 + Eb) / 10.0
        else:
            rows[1] = Ea + ha * Ta / d
            rows[d - 1] = Eb + hb * Tb / d
            if continuity == 'G2':
                rows[2] = 2 * rows[1] - Ea + ha * ha * Aa / (d * (d - 1))
                rows[d - 2] = 2 * rows[d - 1] - Eb + hb * hb * Ab / (d * (d - 1))
            else:
                rows[2] = rows[1] + (rows[d - 1] - rows[1]) / 3.0
                rows[d - 2] = rows[1] + 2.0 * (rows[d - 1] - rows[1]) / 3.0
    net = np.stack(rows, axis=1)
    # At edge A the bridge's normal is cross(along, +T_a); see corner_net.
    if sign_a < 0:
        net = net[:, ::-1]
    return net, (k, d + 1)


def blend_curve_net(Pa, orders_a, edge_a, curve_pts, continuity='G2', tension=1.0,
                    flip=False, curve_tangent='SMOOTH', min_spans=8):
    """Net of a patch from edge_a of Pa to a free curve (a polyline).

    The patch side joins with G1/G2; the curve side only touches the curve
    (G0). curve_tangent: 'SMOOTH' lets the patch arrive naturally, 'STRAIGHT'
    leaves the curve heading straight for the patch edge.
    Returns (net, orders, curve fit error).
    """
    if continuity not in ('G0', 'G1', 'G2'):
        raise ValueError("continuity must be G0, G1 or G2")
    sa, ka, sign_a = _side(np.asarray(Pa, float), orders_a, edge_a)
    C = np.asarray(curve_pts, float)
    Ea = sa[0]
    straight = np.linalg.norm(Ea[0] - C[0]) + np.linalg.norm(Ea[-1] - C[-1])
    crossed = np.linalg.norm(Ea[0] - C[-1]) + np.linalg.norm(Ea[-1] - C[0])
    if (crossed < straight) != bool(flip):
        C = C[::-1]

    # Refine edge A's structure (nested, so the edge stays exact) to give the
    # curve enough freedom to be followed closely.
    na = len(Ea)
    spans = na - ka + 1
    spans *= max(1, -(-min_spans // spans))
    n = spans + ka - 1
    Ea, Ta, Aa = _refit(sa, na, ka, n, ka)
    Ec, err = _fit_polyline(C, n, ka)

    width = np.linalg.norm(Ea - Ec, axis=1).mean()
    if width < 1e-9:
        raise ValueError("the curve lies on the edge")
    d = DEGREE
    rows = [None] * (d + 1)
    rows[0], rows[d] = Ea, Ec
    if continuity == 'G0':
        start = 1
    else:
        ha = tension * width / max(np.linalg.norm(Ta, axis=1).mean(), 1e-12)
        rows[1] = Ea + ha * Ta / d
        start = 2
        if continuity == 'G2':
            rows[2] = 2 * rows[1] - Ea + ha * ha * Aa / (d * (d - 1))
            start = 3
    if curve_tangent == 'STRAIGHT':
        # Leave the curve along the straight line towards the patch edge.
        for i in range(max(start, 3), d):
            rows[i] = Ec + (Ea - Ec) * ((d - i) / d)
    anchor = start - 1
    free = [i for i in range(1, d) if rows[i] is None]
    for i in free:
        # Remaining rows: even spacing between the last fixed row and the curve side.
        hi = min([j for j in range(i + 1, d + 1) if rows[j] is not None])
        f = (i - anchor) / (hi - anchor)
        rows[i] = rows[anchor] + (rows[hi] - rows[anchor]) * f
    net = np.stack(rows, axis=1)
    if sign_a < 0:
        net = net[:, ::-1]
    return net, (ka, d + 1), err


def blend_via_net(Pa, orders_a, edge_a, Pb, orders_b, edge_b, vias,
                  continuity='G2', tension=1.0, flip=False, min_spans=8):
    """blend_net passing through section curves (polylines) on the way.

    Across the bridge each column is a clamped degree-5 B-spline whose end
    rows hold the edges' Taylor rows (G1/G2 as in blend_net) and which passes
    through every via at a parameter from the chord lengths between the
    sections' end points; spare freedom goes to the smoothest rows. Everything
    the columns share (the parameters, the reach) comes from the sections' end
    points only, so two bridges between the halves of two tube ends, through
    the halves of the same rings, build the same curve along the side they
    share. Vias are passed in order; each is turned to follow the previous
    section. Returns (net, orders, max via fit error).
    """
    if continuity not in ('G0', 'G1', 'G2'):
        raise ValueError("continuity must be G0, G1 or G2")
    if not vias:
        net, orders = blend_net(Pa, orders_a, edge_a, Pb, orders_b, edge_b,
                                continuity, tension, flip, reach='corners')
        return net, orders, 0.0
    sa, ka, sign_a = _side(np.asarray(Pa, float), orders_a, edge_a)
    sb, kb, _ = _side(np.asarray(Pb, float), orders_b, edge_b)
    Ea, Eb = sa[0], sb[0]
    straight = np.linalg.norm(Ea[0] - Eb[0]) + np.linalg.norm(Ea[-1] - Eb[-1])
    crossed = np.linalg.norm(Ea[0] - Eb[-1]) + np.linalg.norm(Ea[-1] - Eb[0])
    if (crossed < straight) != bool(flip):
        sb = [R[::-1] for R in sb]

    # Along the edges: a structure both edges nest into, refined (still nested)
    # so the vias can be followed closely.
    n, k = _structure(len(sa[0]), ka, len(sb[0]), kb, min_points=2)
    spans = n - k + 1
    n = spans * max(1, -(-min_spans // spans)) + k - 1
    (Ea, Ta, Aa) = _refit(sa, len(sa[0]), ka, n, k)
    (Eb, Tb, Ab) = _refit(sb, len(sb[0]), kb, n, k)

    sections, err, prev = [Ea], 0.0, Ea
    for pts in vias:
        C = np.asarray(pts, float)
        same = np.linalg.norm(C[0] - prev[0]) + np.linalg.norm(C[-1] - prev[-1])
        cross = np.linalg.norm(C[-1] - prev[0]) + np.linalg.norm(C[0] - prev[-1])
        if cross < same:
            C = C[::-1]
        S, e = _fit_polyline(C, n, k)
        sections.append(S)
        err = max(err, e)
        prev = S
    sections.append(Eb)

    ends = [0, -1]
    step = np.array([np.linalg.norm(sections[j + 1][ends] - sections[j][ends], axis=1).mean()
                     for j in range(len(sections) - 1)])
    L = step.sum()
    if L < 1e-9 or step.min() < 1e-9 * L:
        raise ValueError("two sections of the bridge coincide")
    v = np.cumsum(step)[:-1] / L

    m = len(vias)
    d = DEGREE
    nv, kv = d + 1 + m, d + 1
    fixed = {0: Ea, nv - 1: Eb}
    if continuity != 'G0':
        ha = tension * L / max(np.linalg.norm(Ta[ends], axis=1).mean(), 1e-12)
        hb = tension * L / max(np.linalg.norm(Tb[ends], axis=1).mean(), 1e-12)
        D1 = basis_matrix(nv, kv, [0.0, 1.0], 1)
        # S'(0) = ha Ta and S'(1) = -hb Tb (Tb points from edge B into the bridge)
        fixed[1] = (ha * Ta - D1[0, 0] * Ea) / D1[0, 1]
        fixed[nv - 2] = (-hb * Tb - D1[1, nv - 1] * Eb) / D1[1, nv - 2]
        if continuity == 'G2':
            D2 = basis_matrix(nv, kv, [0.0, 1.0], 2)
            fixed[2] = (ha * ha * Aa - D2[0, 0] * Ea - D2[0, 1] * fixed[1]) / D2[0, 2]
            fixed[nv - 3] = (hb * hb * Ab - D2[1, nv - 1] * Eb
                             - D2[1, nv - 2] * fixed[nv - 2]) / D2[1, nv - 3]
    free = [i for i in range(nv) if i not in fixed]
    fix = sorted(fixed)
    # minimise the rows' second differences, passing through every via
    B = basis_matrix(nv, kv, v)
    Dd = np.diff(np.eye(nv), 2, axis=0)
    shape = Ea.shape
    Xf = np.stack([fixed[i].ravel() for i in fix])
    H = Dd[:, free].T @ Dd[:, free]
    g = Dd[:, free].T @ (Dd[:, fix] @ Xf)
    Cm = B[:, free]
    r = np.stack([S.ravel() for S in sections[1:-1]]) - B[:, fix] @ Xf
    K = np.block([[H, Cm.T], [Cm, np.zeros((m, m))]])
    sol = np.linalg.solve(K, np.vstack([-g, r]))
    rows = [None] * nv
    for i in fix:
        rows[i] = fixed[i]
    for j, i in enumerate(free):
        rows[i] = sol[j].reshape(shape)
    net = np.stack(rows, axis=1)
    if sign_a < 0:
        net = net[:, ::-1]
    return net, (k, kv), err


def _min_bend_offsets(nv, kv, params, residuals, continuity):
    """Offset rows across a bridge (nv points, order kv) that are zero where the
    end conditions sit (G2: three rows each end, G1: two, G0: one), reach
    `residuals` at `params`, and bend the least. Every column uses the same
    matrix, so a column depends only on its own residuals."""
    keep = {'G0': 1, 'G1': 2, 'G2': 3}[continuity]
    free = list(range(keep, nv - keep))
    m = len(params)
    if len(free) < m:
        raise ValueError("too many via curves for this bridge")
    B = basis_matrix(nv, kv, np.asarray(params, float))[:, free]
    Dd = np.diff(np.eye(nv), 2, axis=0)[:, free]
    K = np.block([[Dd.T @ Dd, B.T], [B, np.zeros((m, m))]])
    R = np.stack([r.ravel() for r in residuals])
    sol = np.linalg.solve(K, np.vstack([np.zeros((len(free), R.shape[1])), R]))
    out = np.zeros((nv, R.shape[1]))
    out[free] = sol[:len(free)]
    return out


def blend_insert_net(Pa, orders_a, edge_a, Pb, orders_b, edge_b, vias, params,
                     continuity='G2', tension=1.0, flip=False, reach='corners'):
    """A bridge with via curves inserted on it (Insert Via Curve, v0.94).

    The plain bridge (blend_net with the bridge's own reach: 'corners', or
    'arc' for bridges made since 0.95.18) is written in a structure
    with one more span across per via (exact: it is one polynomial), then
    offset by the least-bending rows that keep the end conditions and carry
    it through each via at its own parameter `params` (v of the bridge as
    stored). A via made from the bridge's own iso-line there gives a zero
    offset: inserting changes nothing. Each via is a dict: "poly" its
    polyline (fitted), and "ctrl"/"order" its control points and order when it
    is a NURBS curve -- used as they are if that is the bridge's own structure
    along its edges. Returns (net, orders, max via fit error).
    """
    base, (k, kd) = blend_net(Pa, orders_a, edge_a, Pb, orders_b, edge_b,
                              continuity, tension, flip, reach=reach)
    order = np.argsort(params)
    params = np.asarray(params, float)[order]
    vias = [vias[i] for i in order]
    if len(params) and (params.min() <= 0.0 or params.max() >= 1.0
                        or (len(params) > 1 and np.diff(params).min() < 1e-6)):
        raise ValueError("via curves must sit inside the bridge, at different places")
    n = base.shape[0]
    m = len(vias)
    nv, kv = kd + m, kd
    t = np.linspace(0.0, 1.0, 200)
    flat = base.transpose(1, 0, 2).reshape(kd, -1)
    X = np.linalg.lstsq(basis_matrix(nv, kv, t), basis_matrix(kd, kd, t) @ flat, rcond=None)[0]
    X[0], X[-1] = flat[0], flat[-1]
    if not m:
        return base, (k, kd), 0.0
    iso = basis_matrix(nv, kv, params) @ X
    residuals, err = [], 0.0
    for via, line in zip(vias, iso):
        line = line.reshape(n, 3)
        C = via.get("ctrl")
        if C is not None and len(C) == n and via.get("order") == k:
            C, e = np.asarray(C, float), 0.0
        else:
            C, e = _fit_polyline(np.asarray(via["poly"], float), n, k)
        same = np.linalg.norm(C[0] - line[0]) + np.linalg.norm(C[-1] - line[-1])
        cross = np.linalg.norm(C[-1] - line[0]) + np.linalg.norm(C[0] - line[-1])
        if cross < same:
            C = C[::-1]
        residuals.append(C - line)
        err = max(err, e)
    X = X + _min_bend_offsets(nv, kv, params, residuals, continuity)
    return X.reshape(nv, n, 3).transpose(1, 0, 2), (k, kv), err
