"""AX-01 asset loader, camera transforms and motion channels."""

import ctypes as C
from functools import lru_cache
from math import cos, sin, pi
import numpy as np
from PySide6.QtGui import QImage, QColor, QLinearGradient, QRadialGradient
from PySide6.QtCore import Qt, QRectF
from race import lib, root

lib.draw_car.argtypes = (
    [C.c_void_p] * 5 + [C.c_int] * 2 + [C.c_void_p] * 3 + [C.c_int] * 2
)
lib.draw_car.restype = None


@lru_cache
def mesh():
    with np.load(root / "assets/ax01.npz", allow_pickle=False) as data:
        arrays = [
            np.ascontiguousarray(data[k], dtype=d)
            for k, d in zip(
                ("points", "normals", "parts", "faces", "colors"),
                (np.int16, np.int8, np.uint8, np.uint16, np.uint8),
            )
        ]
    v, n, parts, f, col = arrays
    if (
        v.shape != (len(v), 3)
        or n.shape != v.shape
        or parts.shape != (len(v), 2)
        or f.shape != (len(f), 3)
        or f.max() >= len(v)
        or col.shape != (10, 3)
        or parts[:, 0].max() >= len(col)
    ):
        raise ValueError("Invalid AX-01 mesh")
    return arrays


def draw(p, w, h, transform, spin, steer, flap, reference=False, scale=1):
    verts, normals, parts, faces, colors = mesh()
    if reference:
        colors = colors.copy()
        colors[0] = [55, 221, 212]
        colors[9] = [77, 164, 227]
    W, H = w * scale, h * scale
    params = np.array(
        [
            *transform[:12],
            *(np.array(transform[12:]) * scale),
            spin,
            steer,
            float(flap),
        ],
        np.float32,
    )
    if params.shape != (18,) or not np.isfinite(params).all():
        raise ValueError("Invalid projection")
    pixels = np.zeros((H, W, 4), np.uint8)
    depth = np.full((H, W), np.inf, np.float32)
    lib.draw_car(
        *(a.ctypes.data for a in [verts, normals, parts, faces, colors]),
        len(verts),
        len(faces),
        params.ctypes.data,
        pixels.ctypes.data,
        depth.ctypes.data,
        W,
        H
    )
    image = QImage(pixels.data, W, H, W * 4, QImage.Format_RGBA8888)
    p.setRenderHint(p.RenderHint.SmoothPixmapTransform, True)
    p.drawImage(QRectF(0, 0, w, h), image)


def motion(view):
    a = view.a
    # Wheel rotation comes from integrated road speed, not the render frame rate.
    distance = np.interp(view.t, a[:, 1], view.rolling)
    steer = np.deg2rad(np.interp(view.t, a[:, 1], a[:, 11]))
    flap = np.interp(view.t, a[:, 1], a[:, 8])
    return distance / 0.36, steer, flap


def garage(view, p, w, h):
    from panels import text, AI

    g = QLinearGradient(0, 0, 0, h)
    g.setColorAt(0, QColor("#0f151e"))
    g.setColorAt(0.6, QColor("#36414f"))
    g.setColorAt(1, QColor("#1a232f"))
    p.fillRect(QRectF(0, 0, w, h), g)
    az, el = view.azimuth, view.elevation
    position = np.array([cos(az) * cos(el), sin(az) * cos(el), sin(el)])
    right = np.array([-sin(az), cos(az), 0])
    down = np.cross(right, position)
    camera = position * 10 + [0.365, 0, 0.395]
    focal = min(w * 1.40, h * 2.8) * view.magnification
    p.save()
    p.translate(w * 0.5, h * 0.5 + focal * 0.04 * cos(el))
    p.scale(1, 0.08 + 0.28 * sin(el))
    radius = focal * 0.32
    shade = QRadialGradient(0, 0, radius)
    shade.setColorAt(0, QColor("#c9000000"))
    shade.setColorAt(1, QColor("#00000000"))
    p.setBrush(shade)
    p.setPen(Qt.NoPen)
    p.drawEllipse(QRectF(-radius, -radius, radius * 2, radius * 2))
    p.restore()
    draw(
        p,
        w,
        h,
        [*right, *down, *(-position), *camera, focal, w / 2, h / 2],
        *motion(view),
        scale=2
    )
    text(p, 18, 25, "AX-01    /    3.55 M WHEELBASE", AI, 12, True)
    text(
        p, 18, h - 13, "Drag to orbit   •   Scroll to zoom   •   Double-click to reset"
    )
    text(
        p,
        w - 120,
        h - 13,
        "DRS OPEN" if motion(view)[2] > 0.5 else "DRS CLOSED",
        "#ffffff",
        11,
        True,
    )
