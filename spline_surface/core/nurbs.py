"""Clamped uniform B-spline basis, matching Blender's NURBS with Endpoint on.

A NURBS direction with `n` points and order `k` (degree k-1) uses the knot
vector [0]*k, uniform interior knots, [1]*k. With n == k this is exactly the
Bernstein (Bezier) basis.
"""
import numpy as np


def clamped_knots(n, k):
    if not 2 <= k <= n:
        raise ValueError("order %d needs 2 <= order <= points (%d)" % (k, n))
    interior = np.arange(1, n - k + 1) / (n - k + 1)
    return np.concatenate([np.zeros(k), interior, np.ones(k)])


def _inv(d):
    """1 / d, 0 where d is 0 (repeated knots)."""
    return np.divide(1.0, d, out=np.zeros_like(d), where=d != 0)


# The same few parameter arrays (edge samples, fit grids) are evaluated over and
# over (finding shared edges, measuring seams, meshing): building a body took
# 47 000 basis matrices, three quarters of its time. Results are kept, read-only
# (a caller that wrote into one would change it for everyone).
_CACHE = {}
_CACHE_BYTES = [0]
_CACHE_MAX_BYTES = 32 * 1024 * 1024   # then it starts over
_CACHE_MAX_T = 4096


def basis_matrix(n, k, t, deriv=0):
    """Basis functions (or their `deriv`-th derivative), shape (len(t), n).
    The result is read-only (it may be shared): copy it to change it."""
    t = np.atleast_1d(np.asarray(t, dtype=float))
    key = None
    if t.ndim == 1 and len(t) <= _CACHE_MAX_T:
        key = (n, k, deriv, t.tobytes())
        hit = _CACHE.get(key)
        if hit is not None:
            return hit
    N = _basis(n, k, t, deriv)
    if key is not None:
        if _CACHE_BYTES[0] + N.nbytes > _CACHE_MAX_BYTES:
            _CACHE.clear()
            _CACHE_BYTES[0] = 0
        _CACHE_BYTES[0] += N.nbytes
        N.flags.writeable = False
        _CACHE[key] = N
    return N


def _basis(n, k, t, deriv):
    U = clamped_knots(n, k)
    P = k - 1
    if deriv > P:
        return np.zeros((len(t), n))
    m = len(U) - 1
    N = ((U[None, :-1] <= t[:, None]) & (t[:, None] < U[None, 1:])).astype(float)
    last = max(i for i in range(m) if U[i] < U[i + 1])
    at_end = t >= U[-1]
    N[at_end] = 0.0
    N[at_end, last] = 1.0
    # Values up to degree P - deriv ...
    for q in range(1, P - deriv + 1):
        i = np.arange(m - q)
        left = (t[:, None] - U[i]) * _inv(U[i + q] - U[i])
        right = (U[i + q + 1] - t[:, None]) * _inv(U[i + q + 1] - U[i + 1])
        N = left * N[:, :-1] + right * N[:, 1:]
    # ... then one derivative per remaining degree step.
    for q in range(P - deriv + 1, P + 1):
        i = np.arange(m - q)
        a = np.where(U[i + q] - U[i] != 0, q / np.where(U[i + q] - U[i] != 0, U[i + q] - U[i], 1), 0)
        b = np.where(U[i + q + 1] - U[i + 1] != 0,
                     q / np.where(U[i + q + 1] - U[i + 1] != 0, U[i + q + 1] - U[i + 1], 1), 0)
        N = a * N[:, :-1] - b * N[:, 1:]
    return N


def eval_curve(P, k, t, deriv=0):
    P = np.asarray(P, dtype=float)
    return basis_matrix(len(P), k, t, deriv) @ P


def eval_surface(P, orders, u, v, du=0, dv=0):
    """Evaluate a surface (or a partial derivative) on the grid u x v."""
    P = np.asarray(P, dtype=float)
    Bu = basis_matrix(P.shape[0], orders[0], u, du)
    Bv = basis_matrix(P.shape[1], orders[1], v, dv)
    return np.einsum("ai,ijd,bj->abd", Bu, P, Bv)


def eval_points(P, orders, a, b, da=0, db=0):
    """Evaluate at paired parameters (a[k], b[k]), shape (len(a), 3)."""
    P = np.asarray(P, dtype=float)
    Ba = basis_matrix(P.shape[0], orders[0], a, da)
    Bb = basis_matrix(P.shape[1], orders[1], b, db)
    return np.einsum("ki,ijd,kj->kd", Ba, P, Bb)


def project_on_curve(P, k, pts, t, steps=8):
    """Newton-refine parameters t so eval_curve(P, k, t) is closest to pts."""
    for _ in range(steps):
        diff = eval_curve(P, k, t) - pts
        c1 = eval_curve(P, k, t, 1)
        c2 = eval_curve(P, k, t, 2)
        num = (diff * c1).sum(axis=1)
        den = (c1 * c1).sum(axis=1) + (diff * c2).sum(axis=1)
        step = np.divide(num, den, out=np.zeros_like(num), where=den > 1e-12)
        t_new = np.clip(t - step, 0.0, 1.0)
        if np.array_equal(t_new, t):
            break               # converged exactly: the remaining steps change nothing
        t = t_new
    return t


def fit_polyline(pts, n, k):
    """Control points (n, order k) of a curve through a polyline, ends fixed.

    Returns (points, max deviation from the polyline).
    """
    pts = np.asarray(pts, float)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    t = np.concatenate([[0.0], np.cumsum(seg)]) / max(seg.sum(), 1e-12)
    B = basis_matrix(n, k, t)
    inner = B[:, 1:-1]
    rhs = pts - np.outer(B[:, 0], pts[0]) - np.outer(B[:, -1], pts[-1])
    mid = np.linalg.lstsq(inner, rhs, rcond=None)[0]
    P = np.vstack([pts[0], mid, pts[-1]])
    return P, float(np.linalg.norm(B @ P - pts, axis=1).max())


def fit_polyline_tangent(pts, n, k):
    """fit_polyline with the end directions of the polyline kept.

    The second and second-to-last control points are forced onto the end
    tangents (only their reach is fitted), so the curve leaves each end the
    way the polyline does. A plain fit leaves the end tangent free, which can
    tilt it far from the real curve.
    """
    pts = np.asarray(pts, float)
    if n < 5 or len(pts) < 4:
        return fit_polyline(pts, n, k)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    t = np.concatenate([[0.0], np.cumsum(seg)]) / max(seg.sum(), 1e-12)
    d0 = -3 * pts[0] + 4 * pts[1] - pts[2]
    d1 = 3 * pts[-1] - 4 * pts[-2] + pts[-3]
    d0 = d0 / max(np.linalg.norm(d0), 1e-12)
    d1 = d1 / max(np.linalg.norm(d1), 1e-12)
    B = basis_matrix(n, k, t)
    # unknowns: reach a (CP1 = P0 + a d0), reach b (CPn-2 = Pn - b d1), CP2..CPn-3
    rhs = (pts - np.outer(B[:, 0], pts[0]) - np.outer(B[:, -1], pts[-1])
           - np.outer(B[:, 1], pts[0]) - np.outer(B[:, -2], pts[-1]))
    # a and b multiply a direction, so the three axes are solved jointly
    m = len(pts)
    big = np.zeros((3 * m, 2 + 3 * (n - 4)))
    for ax in range(3):
        big[ax * m:(ax + 1) * m, 0] = B[:, 1] * d0[ax]
        big[ax * m:(ax + 1) * m, 1] = -B[:, -2] * d1[ax]
        for c in range(n - 4):
            big[ax * m:(ax + 1) * m, 2 + 3 * c + ax] = B[:, 2 + c]
    y = rhs.T.reshape(-1)
    x = np.linalg.lstsq(big, y, rcond=None)[0]
    P = np.zeros((n, 3))
    P[0], P[-1] = pts[0], pts[-1]
    P[1] = pts[0] + x[0] * d0
    P[-2] = pts[-1] - x[1] * d1
    P[2:-2] = x[2:].reshape(n - 4, 3)
    return P, float(np.linalg.norm(B @ P - pts, axis=1).max())
