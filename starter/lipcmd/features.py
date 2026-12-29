"""From a lip track of any length to one fixed-length vector."""

import numpy as np

from lipcmd.landmarks import BOTTOM, TOP


def mouth_opening(points: np.ndarray) -> np.ndarray:
    """Gap between the middle of the inner lips, per frame (eye distance = 1)."""
    return np.linalg.norm(points[:, TOP] - points[:, BOTTOM], axis=1)


def active_span(points: np.ndarray, pad: int = 2, share: float = 0.2) -> slice:
    """The frames where the lips move: drop the still start and end.

    Motion = how far the 40 points travel from one frame to the next. Keep
    from the first to the last frame whose motion reaches `share` of the
    largest motion, plus `pad` frames on each side.
    """
    motion = np.linalg.norm(np.diff(points, axis=0), axis=(1, 2))
    if len(motion) < 4 or motion.max() == 0:
        return slice(0, len(points))
    moving = np.flatnonzero(motion >= share * motion.max())
    start = max(0, moving[0] - pad)
    stop = min(len(points), moving[-1] + 2 + pad)
    return slice(start, stop) if stop - start >= 4 else slice(0, len(points))


def resample(points: np.ndarray, steps: int) -> np.ndarray:
    """Any number of frames -> exactly `steps` frames, by linear interpolation."""
    last = len(points) - 1
    pos = np.linspace(0, last, steps)
    low = np.floor(pos).astype(int)
    high = np.minimum(low + 1, last)
    weight = (pos - low)[:, None, None]
    return (1 - weight) * points[low] + weight * points[high]


def to_vector(points: np.ndarray, steps: int, trim: bool = True) -> np.ndarray:
    """A lip track -> one row for the classifier: steps x 40 points x (x, y)."""
    if trim:
        points = points[active_span(points)]
    return resample(points, steps).reshape(-1).astype(np.float32)
