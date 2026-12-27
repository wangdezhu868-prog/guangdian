"""Short, single-camera image-motion baseline for a detector-seeded opponent.

Adapted from OpenCV's sparse pyramidal LK and forward-backward check:
https://github.com/opencv/opencv/blob/4.x/samples/python/lk_track.py
https://docs.opencv.org/4.x/dc/d6b/group__video__track.html

Image displacement includes camera motion. A coherent background inside the
box can still dominate. These measurements never enter the field tracker.
"""
from math import ceil, floor, isfinite
from numbers import Real

import cv2
import numpy as np


W, H = 320, 192
MAX_GAP_MS = 150       # One normal pair interval, also supports 50 ms front probes.
MAX_AGE_MS = 450       # Existing rival track timeout, measured from the last box.
MIN_POINTS = 3
LK = dict(winSize=(15, 15), maxLevel=2,
          criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, .03))


def _corners(gray, box):
    # Keep the corner detector's local support inside the observed box. Never
    # recruit new corners from the inferred motion of an unobserved target.
    left, top, right, bottom = box
    x0, y0 = ceil(left) + 3, ceil(top) + 3
    x1, y1 = floor(right) - 3, floor(bottom) - 3
    if x1 <= x0 or y1 <= y0:
        return None
    mask = np.zeros_like(gray)
    mask[y0:y1, x0:x1] = 255
    points = cv2.goodFeaturesToTrack(gray, maxCorners=64, qualityLevel=.03,
                                    minDistance=5, blockSize=5, mask=mask)
    if points is None or len(points) < MIN_POINTS:
        return None
    return points.reshape(-1, 2)


def _match(previous, gray, points, box):
    moved, status, _ = cv2.calcOpticalFlowPyrLK(previous, gray, points, None, **LK)
    if moved is None or status is None:
        return None
    moved = moved.reshape(-1, 2)
    left, top, right, bottom = (0, 0, W, H) if box is None else box
    ok = ((status.ravel() == 1) & np.isfinite(moved).all(axis=1)
          & (moved[:, 0] >= left) & (moved[:, 0] < right)
          & (moved[:, 1] >= top) & (moved[:, 1] < bottom))
    if ok.sum() < MIN_POINTS:
        return None
    p, q = points[ok], moved[ok]
    reverse, status, _ = cv2.calcOpticalFlowPyrLK(gray, previous, q, None, **LK)
    if reverse is None or status is None:
        return None
    loop_error = np.abs(reverse.reshape(-1, 2) - p).max(axis=1)
    good = (status.ravel() == 1) & (loop_error < 1.)
    if good.sum() < MIN_POINTS:
        return None

    # Require a majority of the cycle-consistent points to agree on a local
    # translation. Three pixels is a fixed image-space tolerance for this test.
    delta = q[good] - p[good]
    center = np.median(delta, axis=0)
    inlier = np.abs(delta - center).max(axis=1) <= 3.
    if inlier.sum() < MIN_POINTS or 2 * inlier.sum() <= len(delta):
        return None
    return q[good][inlier], np.median(delta[inlier], axis=0)


class Flow:
    """One rectified front stream. Call reset() between clips or camera changes.

    Supply a current detector bbox_xyxy in this image, never a predicted box.
    A new box checks the current endpoint and seeds the next comparison.
    Returns pixel motion from the preceding input frame (+right, +down), or
    None on initialization, loss, an old anchor or a timing discontinuity.
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self._last = None
        self._clear()

    def _clear(self):
        self._anchor = self._gray = self._points = None

    def step(self, bgr, t_ms, box=None):
        if not isinstance(bgr, np.ndarray) or bgr.dtype != np.uint8 or bgr.shape != (H, W, 3):
            self._clear()
            raise ValueError("expected a rectified 320x192 uint8 BGR image")
        if (isinstance(t_ms, bool) or not isinstance(t_ms, Real)
                or not isfinite(t_ms) or t_ms < 0):
            self._clear()
            raise ValueError("invalid exposure time in milliseconds")
        t = float(t_ms)
        dt = None if self._last is None else t - self._last
        if dt is not None and dt <= 0:
            self._clear()
            return None  # Keep the high-water mark and discard even a late box.
        self._last = t
        if self._anchor is not None and (dt > MAX_GAP_MS or t - self._anchor >= MAX_AGE_MS):
            self._clear()
        if box is not None:
            try:
                box = np.asarray(box, dtype=float)
                if (box.shape != (4,) or not np.isfinite(box).all()
                        or not (0 <= box[0] < box[2] <= W and 0 <= box[1] < box[3] <= H)):
                    raise ValueError("expected an in-frame bbox_xyxy")
            except (TypeError, ValueError):
                self._clear()
                raise
        if box is None and self._points is None:
            return None
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        matched = None if self._points is None else _match(self._gray, gray, self._points, box)
        if box is not None:
            self._points = _corners(gray, box)
            self._anchor = t
        elif matched is not None:
            self._points = matched[0]
        else:
            self._clear()
            return None
        if self._points is None:
            self._clear()
            return None
        self._gray = gray
        if matched is None:
            return None
        points, delta = matched
        return dict(dx_px=float(delta[0]), dy_px=float(delta[1]),
                    count=len(points), dt_ms=dt)
