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
    origin = xy - forward * 12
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
                horizon + scale * (3.85 + z - height + slope * (depth - 12)),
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

    # Open-wheel chassis in local longitudinal/lateral coordinates.
    def vehicle(center, heading, level, color):
        sideways = np.array([heading[1], -heading[0]])

        def part(x0, x1, y0, y1, hi, paint):
            corners = np.array(
                [
                    center + heading * x + sideways * y
                    for x, y in [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
                ]
            )
            pts, d = project(corners, level + hi)
            if min(d) > 2:
                polygon(pts, paint)

        for x in (-1.8, 1.65):
            for y in (-0.83, 0.83):
                part(x - 0.36, x + 0.36, y - 0.18, y + 0.18, 0.1, "#111417")
                part(x - 0.36, x + 0.36, y - 0.18, y + 0.18, 0.66, "#1c2229")
                part(x - 0.37, x - 0.36, y - 0.18, y + 0.18, 0.5, "#101317")
                face = np.array(
                    [
                        center + heading * (x - 0.36) + sideways * (y + b)
                        for b in [-0.18, 0.18, 0.18, -0.18]
                    ]
                )
                pts, d = project(face, level + np.array([0.05, 0.05, 0.66, 0.66]))
                if min(d) > 2:
                    polygon(pts, "#11161b")
        part(-2.4, 2.6, -0.22, 0.22, 0.38, color)
        part(-1.6, 0.68, -0.66, 0.66, 0.5, color)
        part(2.2, 2.5, -0.95, 0.95, 0.2, color)
        part(-0.4, 0.45, -0.29, 0.29, 0.7, "#0a1018")
        part(-0.18, 0.16, -0.15, 0.15, 0.85, "#f3e9be")
        part(-1.97, -1.5, -0.21, 0.21, 0.89, "#131920")
        part(-2.4, -1.95, -0.7, 0.7, 1.01, color)
        part(-2.4, -2.32, -0.7, 0.7, 1.04, "#181d24")

    if view.ref_s > s + 4:
        j = min(999, np.searchsorted(view.dist, view.ref_s))
        vector = view.r[j + 1, 1:3] - view.r[j, 1:3]
        vehicle(
            view.r[j, 1:3],
            vector / max(0.01, np.linalg.norm(vector)),
            np.interp(view.ref_s, grid, c.height),
            REF,
        )
    vehicle(xy, forward, z, AI)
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
