"""Fair (smooth out the interior) and Refine (more control points, same shape).

Both work on control nets (numpy arrays) and know nothing about Blender.
"""
import numpy as np

from .bezier import elevate_curve
from .nurbs import basis_matrix, clamped_knots


# ---------------------------------------------------------------- refine

def _insert_knot(P, U, p, t):
    """Boehm knot insertion of `t` into a curve of degree `p`; returns (P, U)."""
    n = len(P)
    s = int(np.searchsorted(U, t, side="right")) - 1
    s = min(max(s, p), n - 1)
    Q = np.empty((n + 1,) + P.shape[1:])
    for i in range(n + 1):
        if i <= s - p:
            Q[i] = P[i]
        elif i > s:
            Q[i] = P[i - 1]
        else:
            a = (t - U[i]) / (U[i + p] - U[i])
            Q[i] = a * P[i] + (1.0 - a) * P[i - 1]
    return Q, np.insert(U, s + 1, t)


def refine_curve(P, k):
    """Same curve with every span split in two: n points -> n + (n - k + 1).

    The result is again a clamped uniform B-spline of order k, so Blender can
    store it, and its shape is unchanged.
    """
    P = np.asarray(P, float)
    U = clamped_knots(len(P), k)
    breaks = np.unique(U)
    for a, b in zip(breaks[:-1], breaks[1:]):
        P, U = _insert_knot(P, U, k - 1, 0.5 * (a + b))
    return P


def refine_net(net, orders, direction='BOTH'):
    """Split every span along u, v or both. Returns (net, orders); shape unchanged."""
    net = np.asarray(net, float)
    if direction in ('U', 'BOTH'):
        net = np.stack([refine_curve(net[:, j], orders[0]) for j in range(net.shape[1])], axis=1)
    if direction in ('V', 'BOTH'):
        net = np.stack([refine_curve(net[i], orders[1]) for i in range(net.shape[0])], axis=0)
    return net, tuple(orders)


def _insert_line_curves(lines, k):
    """One more point on every curve in `lines` (m, n, 3): (new lines, exact)."""
    n = lines.shape[1]
    if n == k and k < 6:                       # a single span is a Bezier: raise its degree
        return np.stack([elevate_curve(c, n) for c in lines]), True
    t = np.linspace(0.0, 1.0, max(8 * (n + 1), 32))
    old = basis_matrix(n, k, t)
    new = basis_matrix(n + 1, k, t)
    target = np.einsum("ti,mid->mtd", old, lines)
    first, last = lines[:, 0], lines[:, -1]
    rhs = target - new[None, :, 0, None] * first[:, None] - new[None, :, -1, None] * last[:, None]
    inner = np.linalg.lstsq(new[:, 1:-1], rhs.transpose(1, 0, 2).reshape(len(t), -1), rcond=None)[0]
    inner = inner.reshape(n - 1, len(lines), 3).transpose(1, 0, 2)
    return np.concatenate([first[:, None], inner, last[:, None]], axis=1), False


def insert_line(net, orders, axis):
    """One more row (axis 0, U) or column (axis 1, V) of control points.

    A single-span direction (points == order) is exact: its degree is raised.
    Otherwise the knots of Blender's clamped uniform B-spline cannot take a
    single new knot, so the net is refitted with one more point (ends fixed)
    and the shape moves slightly. Returns (net, orders, exact).
    """
    net = np.asarray(net, float)
    k = orders[axis]
    if axis == 0:
        new, exact = _insert_line_curves(net.transpose(1, 0, 2), k)
        net = new.transpose(1, 0, 2)
    else:
        new, exact = _insert_line_curves(net, k)
        net = new
    out = list(orders)
    if exact and net.shape[axis] - 1 == k:
        out[axis] = k + 1
    return net, tuple(out), exact


def add_points(net, orders, step):
    """Replay one recorded Refine or Add Row on a net: step is ("refine",
    'U' / 'V' / 'BOTH') or ("row", 'U' / 'V'). Returns (net, orders)."""
    kind, direction = step
    if kind == "refine":
        return refine_net(net, orders, direction)
    if kind == "row":
        new, new_orders, _ = insert_line(net, orders, 0 if direction == 'U' else 1)
        return new, new_orders
    raise ValueError("unknown point step %r" % (kind,))


# ---------------------------------------------------------------- fair

def _fairing_rows(nu, nv, gu=None, gv=None):
    """Sparse rows (as dense index/coefficient lists) of the second differences.

    With gu, gv (each point's parameter, the Greville abscissae) they are divided
    differences: the control points of a clamped spline crowd near its ends, and
    plain differences there read as bending that the surface does not have, so
    fairing straightened the rows next to every edge and left a band of strong
    curvature beside them (the spokes of a fill split around a centre, v0.95.1).
    Each row is scaled to the size a plain difference has in the middle."""
    rows = []

    def second(g, i):
        h0, h1 = g[i] - g[i - 1], g[i + 1] - g[i]
        mid = 0.5 * (h0 + h1)
        return 1.0 / (h0 * mid), -(1.0 / h0 + 1.0 / h1) / mid, 1.0 / (h1 * mid)
    hu = None if gu is None else np.median(np.diff(gu))
    hv = None if gv is None else np.median(np.diff(gv))
    for i in range(nu):
        for j in range(nv):
            if 0 < i < nu - 1:
                if gu is None:
                    a, b, c = 1.0, -2.0, 1.0
                else:
                    a, b, c = [x * hu * hu for x in second(gu, i)]
                rows.append([((i - 1, j), a), ((i, j), b), ((i + 1, j), c)])
            if 0 < j < nv - 1:
                if gv is None:
                    a, b, c = 1.0, -2.0, 1.0
                else:
                    a, b, c = [x * hv * hv for x in second(gv, j)]
                rows.append([((i, j - 1), a), ((i, j), b), ((i, j + 1), c)])
            if i < nu - 1 and j < nv - 1:
                w = np.sqrt(2.0)  # the twist counts twice in the thin-plate energy
                if gu is not None:
                    w = w * hu * hv / ((gu[i + 1] - gu[i]) * (gv[j + 1] - gv[j]))
                rows.append([((i, j), w), ((i + 1, j), -w), ((i, j + 1), -w), ((i + 1, j + 1), w)])
    return rows


_FAIR_CACHE = {}        # (shape, spacing, fixed mask) -> (D, inverse of the normal matrix)
_FAIR_CACHE_SIZE = 64


def _fairing_matrix(nu, nv, spacing):
    """The second-difference rows of _fairing_rows as a dense matrix over all
    nu * nv points (row-major), built once per shape and spacing."""
    key = ("D", nu, nv, None if spacing is None else tuple(np.round(np.concatenate(spacing), 12)))
    D = _FAIR_CACHE.get(key)
    if D is None:
        rows = _fairing_rows(nu, nv, *(spacing or (None, None)))
        D = np.zeros((len(rows), nu * nv))
        for r, row in enumerate(rows):
            for (i, j), c in row:
                D[r, i * nv + j] += c
        _FAIR_CACHE[key] = D
    return D


def fair_net(net, fixed, strength=1.0, spacing=None):
    """Smooth the free control points, leaving `fixed` ones (bool mask) as they are.

    Minimises the squared second differences of the net (a thin-plate-like
    energy) over the free points; `strength` blends from the original (0) to
    the fully faired net (1). Returns the new net.

    Solved through its normal equations, whose matrix depends only on the net's
    shape, the spacing and the mask: it is inverted once and kept, so the corner
    quads of a fill (all alike) and every rebuild after it reuse it. A general
    least-squares solve each time took most of Fill Hole's time once the corner
    quads got finer (v0.95.4: about ten times faster, the same result to 1e-9).
    """
    net = np.asarray(net, float)
    nu, nv = net.shape[:2]
    fixed = np.asarray(fixed, bool)
    free = ~fixed
    if not free.any() or strength <= 0.0:
        return net.copy()
    # A faint pull towards the original keeps the problem determined when little is fixed.
    ridge = 1e-3
    D = _fairing_matrix(nu, nv, spacing)
    fl = free.ravel()
    key = ("M", nu, nv, None if spacing is None else tuple(np.round(np.concatenate(spacing), 12)),
           fl.tobytes())
    cached = _FAIR_CACHE.get(key)
    if cached is None:
        Df = D[:, fl]
        M = Df.T @ Df + ridge * ridge * np.eye(int(fl.sum()))
        cached = (Df, D[:, ~fl], np.linalg.inv(M))
        if len(_FAIR_CACHE) > _FAIR_CACHE_SIZE:
            _FAIR_CACHE.clear()
        _FAIR_CACHE[key] = cached
    Df, Dx, Minv = cached
    flat = net.reshape(-1, 3)
    x0 = flat[fl]
    rhs = -Df.T @ (Dx @ flat[~fl]) + ridge * ridge * x0
    x = Minv @ rhs
    out = net.copy()
    out[free] = x0 + float(strength) * (x - x0)
    return out
