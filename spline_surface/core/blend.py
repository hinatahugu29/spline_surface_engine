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


def blend_net(Pa, orders_a, edge_a, Pb, orders_b, edge_b,
              continuity='G2', tension=1.0, flip=False, reach='mean'):
    """Net of the patch bridging edge_a of Pa and edge_b of Pb.

    Edge ends are paired so the bridge does not twist; `flip` pairs them the
    other way. reach: how far the tangent rows reach into the bridge (one
    length per side, so the Taylor rows stay exact): 'mean' from the whole
    edges' width and tangents; 'corners' from the two ends only, so bridges
    between neighbouring pieces of two rings (the two halves of two tube ends)
    build the same curve along the edge they share. Returns (net, orders).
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
                     continuity='G2', tension=1.0, flip=False):
    """A bridge with via curves inserted on it (Insert Via Curve, v0.94).

    The plain bridge (blend_net, reach 'corners') is written in a structure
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
                              continuity, tension, flip, reach='corners')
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
