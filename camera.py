"""Perspective chase view projected from the live simulation trace."""

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QPolygonF, QColor, QLinearGradient


def chase(view, p, w, h):
    from panels import line, text, AI, REF

    c = view.c
    a = view.a
    s = view.s
    grid = np.arange(c.n) * c.ds

    def point(station):
        return np.array([np.interp(station, a[:, 0], a[:, j]) for j in (2, 3)])

    xy = point(s)
    forward = point(s + 3) - point(s - 3)
    forward /= max(0.001, np.linalg.norm(forward))
    right = np.array([forward[1], -forward[0]])
    origin = xy - forward * 9
    z = np.interp(s, grid, c.height)
    slope = np.interp(s, grid, c.grade)
    horizon = h * 0.29
    focal = min(w * 0.72, h * 1.56)

    def project(points, height):
        relative = points - origin
        depth = relative @ forward
        scale = focal / np.maximum(depth, 1)
        return (
            np.c_[
                w * 0.5 + scale * (relative @ right),
                horizon + scale * (2.55 + z - height + slope * (depth - 9)),
            ],
            depth,
        )

    def polygon(pts, color):
        p.setBrush(QColor(color))
        p.setPen(Qt.NoPen)
        p.drawPolygon(QPolygonF([QPointF(*pt) for pt in pts]))

    sky = QLinearGradient(0, 0, 0, horizon)
    sky.setColorAt(0, QColor("#49637c"))
    sky.setColorAt(1, QColor("#b7c5c7"))
    p.fillRect(QRectF(0, 0, w, horizon + 1), sky)
    p.fillRect(QRectF(0, horizon, w, h), QColor("#355849"))
    idx = (np.arange(-7, 116) + int(s / c.ds)) % c.n
    mid = c.p[idx]
    r = np.c_[np.sin(c.angle[idx]), -np.cos(c.angle[idx])]
    edges = []
    for sign, col in [(-1, 3), (1, 2)]:
        dist = c.road[idx, col, None]
        edges.append(
            [
                project(mid + sign * r * (dist + extra), c.height[idx])[0]
                for extra in (0, 0.55, 3.6)
            ]
        )
    _, depth = project(mid, c.height[idx])
    for j in range(len(idx) - 2, -1, -1):
        if min(depth[j : j + 2]) < 1.5:
            continue

        def strip(l, r, color):
            polygon([l[j], l[j + 1], r[j + 1], r[j]], color)

        strip(edges[0][0], edges[1][0], "#404650" if idx[j] // 6 % 2 else "#424852")
        for edge in edges:
            strip(edge[1], edge[2], "#617671")
            strip(
                edge[0],
                edge[1],
                "#d75342" if idx[j] % 2 and abs(c.k[idx[j]]) > 0.003 else "#e3e9df",
            )
    for path, d, color in [(view.r[:, 1:3], view.dist, REF), (a[:, 2:4], a[:, 0], AI)]:
        mask = (d >= s - 8) & (d <= s + 170)
        if not np.any(mask):
            continue
        pts, dep = project(path[mask], np.interp(d[mask], grid, c.height))
        for j in range(len(pts) - 1):
            if min(dep[j : j + 2]) > 2:
                line(p, pts[j : j + 2], color, max(1, 42 / dep[j]))

    # Express the road camera in each car's local coordinate system.
    from vehicle import draw, motion

    def vehicle(center, heading, level, reference):
        left = np.array([-heading[1], heading[0]])
        local = np.column_stack((heading, left))
        eye = (origin - center) @ local
        height = 2.55 + z - level
        # Same pinhole transform as project(), including the grade adjustment.
        transform = [
            *(right @ local),
            0,
            *(slope * forward @ local),
            -1,
            *(forward @ local),
            0,
            *eye,
            height - slope * 9,
            focal,
            w / 2,
            horizon,
        ]
        pt, dep = project(center[None, :], level)
        if dep[0] <= 3 or dep[0] > 190 or pt[0, 0] < -w * 0.5 or pt[0, 0] > 1.5 * w:
            return
        size = focal / dep[0]
        p.setBrush(QColor(0, 0, 0, 100))
        p.setPen(Qt.NoPen)
        p.drawEllipse(QPointF(*pt[0]), size * 1.28, size * 0.82)
        state = motion(view)
        if reference:
            state = (
                view.ref_s / 0.36,
                0,
                np.interp(view.ref_s, view.dist, view.r[:, 8]),
            )
        draw(
            p, w, h, transform, *state, reference=reference, scale=1 if reference else 2
        )

    if view.ref_s > s + 3:
        j = min(999, max(0, np.searchsorted(view.dist, view.ref_s) - 1))
        vector = view.r[j + 1, 1:3] - view.r[j, 1:3]
        center = np.array(
            [np.interp(view.ref_s, view.dist, view.r[:, k]) for k in (1, 2)]
        )
        vehicle(
            center,
            vector / max(0.01, np.linalg.norm(vector)),
            np.interp(view.ref_s, grid, c.height),
            True,
        )
    vehicle(xy, forward, z, False)
    p.fillRect(QRectF(0, 0, w, 30), QColor("#c010171f"))
    text(
        p,
        12,
        20,
        "CHASE   /   " + c.name.upper() + "     •     APPROXIMATE ROAD PROFILE",
        "#ffffff",
        11,
        True,
    )
    text(p, w - 126, 20, f"{np.interp(s,a[:,0],a[:,4]):.0f} KM/H", "#ffffff", 13, True)
