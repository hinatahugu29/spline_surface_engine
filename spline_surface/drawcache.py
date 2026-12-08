"""GPU batches for the overlays, made once per refresh instead of on every redraw.

The overlays used to build one batch per line (often converting every point to
a tuple in Python) each time the viewport drew: orbiting with Control Points
shown took 19 ms a frame instead of 7 (v0.95.12). Now an overlay groups its
lines by colour and width, makes one 'LINES' batch per group after it
refreshes, and draws those until the next refresh.
"""
import numpy as np
from gpu_extras.batch import batch_for_shader


def strips_to_segments(strips):
    """One (2n, 3) float32 array of segment end points for 'LINES' from polylines."""
    parts = []
    for pts in strips:
        P = np.asarray(pts, dtype=np.float32).reshape(-1, 3)
        if len(P) >= 2:
            parts.append(np.stack([P[:-1], P[1:]], axis=1).reshape(-1, 3))
    return np.concatenate(parts) if parts else np.zeros((0, 3), np.float32)


class Batches:
    """Batches grouped by a key (colour, width...), made again only when the
    overlay's data changes.

    get(shader, source, make): `source` is the overlay's data (compared by
    identity: a refresh puts a new list there) or a tuple of it and plain
    values (compared by value); make() returns {key: (primitive, {attribute:
    array})}."""

    def __init__(self):
        self._made = None
        self._source = None

    @staticmethod
    def _same(a, b):
        if isinstance(a, tuple) and isinstance(b, tuple) and len(a) == len(b):
            return all(x is y or (isinstance(x, (int, float, str, bool)) and x == y)
                       for x, y in zip(a, b))
        return a is b

    def get(self, shader, source, make):
        if self._made is None or not self._same(source, self._source):
            self._made = {}
            for key, (prim, attrs) in make().items():
                if any(len(v) == 0 for v in attrs.values()):
                    continue
                self._made[key] = batch_for_shader(shader, prim, attrs)
            self._source = source
        return self._made
