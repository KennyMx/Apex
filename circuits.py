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


from scipy.ndimage import gaussian_filter1d
from functools import lru_cache


@lru_cache
class Circuit:
    def __init__(self, name):
        self.name = name
        with np.load(ROOT / f"data/{name}.npz") as db:
            self.refs = {code: db[code + "_rows"] for code in ("VER", "NOR", "LEC")}
            self.sectors = {code: db[code + "_sectors"] for code in self.refs}
            self.errors = {
                code: float(db[code + "_registration_rmse"]) for code in self.refs
            }
            self.offset = float(db["offset"])
        f, self.length = periodic(
            np.loadtxt(ROOT / f"data/tracks/{name}.csv", delimiter=",")
        )
        self.n = round(self.length / 2.5)
        self.ds = self.length / self.n
        grid = np.arange(self.n) / self.n
        self.road = np.ascontiguousarray(f(grid + self.offset))
        self.p = self.road[:, :2]
        d = np.roll(self.p, -1, 0) - np.roll(self.p, 1, 0)
        self.angle = np.arctan2(d[:, 1], d[:, 0])
        self.k = np.angle(
            np.exp(1j * (np.roll(self.angle, -2) - np.roll(self.angle, 2)))
        ) / (4 * self.ds)
        height = np.median([r[:, 3] for r in self.refs.values()], axis=0)
        interp = lambda y: np.interp(grid, np.linspace(0, 1, len(y)), y)
        self.height = gaussian_filter1d(interp(height), 10, mode="wrap")
        self.grade = np.gradient(self.height, self.ds)
        self.drs = (
            interp(np.median([r[:, 8] for r in self.refs.values()], axis=0)) > 0.5
        )
        plan(self)


def plan(c):
    """Solve for a smooth lateral offset under left and right edge constraints."""
    import osqp
    from scipy import sparse as sp

    eye = sp.eye(c.n, format="csc")
    f = eye[np.roll(np.arange(c.n), -1)]
    diff = f + f.T - 2 * eye
    normal = np.c_[-np.sin(c.angle), np.cos(c.angle)]
    # Linearized curvature penalty along the normal, plus roughness regularization.
    H = diff + sp.diags((c.ds * c.k) ** 2)
    P = H.T @ H + 0.0001 * (f - eye).T @ (f - eye) + 0.000001 * eye
    q = H.T @ np.sum((diff @ c.p) * normal, axis=1)
    solver = osqp.OSQP()
    solver.setup(
        P=P.tocsc(),
        q=q,
        A=eye,
        l=2.4 - c.road[:, 2],
        u=c.road[:, 3] - 2.4,
        verbose=False,
        eps_abs=1e-5,
        eps_rel=1e-5,
        max_iter=40000,
    )
    result = solver.solve(raise_error=True)
    c.offsets = result.x
    c.line = c.p + normal * c.offsets[:, None]
    d = np.roll(c.line, -1, 0) - np.roll(c.line, 1, 0)
    c.line_angle = np.arctan2(d[:, 1], d[:, 0])
    c.spacing = np.linalg.norm(d, axis=1) / 2
    c.k = np.angle(
        np.exp(1j * (np.roll(c.line_angle, -2) - np.roll(c.line_angle, 2)))
    ) / (4 * c.spacing)
