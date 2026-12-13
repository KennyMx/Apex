"""Closed arc-length resampling and rigid telemetry registration."""

from pathlib import Path
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize_scalar

ROOT = Path(__file__).resolve().parent
SESSIONS = {"Monza": 9586, "Spielberg": 9541, "Silverstone": 9554, "Suzuka": 9492}


def periodic(points):
    a = np.vstack([points, points[0]])
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(a[:, :2], axis=0), axis=1))]
    return CubicSpline(s / s[-1], a, bc_type="periodic"), s[-1]


def alignment(track, xy):
    """Find the timing line without assuming the source CSV starts there."""
    grid = np.arange(1000) / 1000
    a = xy[:-1] - xy[:-1].mean(0)
    z = a[:, 0] + 1j * a[:, 1]

    def error(shift, output=False):
        pts = track(grid + shift)[:, :2]
        b = pts - pts.mean(0)
        h = b[:, 0] + 1j * b[:, 1]
        rot = np.vdot(z, h) / np.vdot(z, z)
        if output:
            return pts.mean(0), rot
        return np.mean(abs(z * rot - h) ** 2)

    start = min(np.arange(0, 1, 0.02), key=error)
    shift = minimize_scalar(
        error, bounds=(start - 0.02, start + 0.02), method="bounded"
    ).x
    return shift % 1, np.sqrt(error(shift)), error(shift, True)
