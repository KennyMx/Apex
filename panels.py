"""Native vector views. The overview separates paths, the detail view uses metres."""

from PySide6.QtCore import Qt, QPointF, QRectF, Signal
from PySide6.QtGui import QPainter, QPen, QColor, QPolygonF, QFont, QPainterPath
from PySide6.QtWidgets import QWidget
import numpy as np
from math import atan2, degrees

AI = "#ff744b"
REF = "#52ded4"
DIM = "#9aa9bc"


def line(p, pts, color, width=1):
    p.setPen(QPen(QColor(color), width, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
    p.setBrush(Qt.NoBrush)
    p.drawPolyline(QPolygonF([QPointF(x, y) for x, y in pts]))


def text(p, x, y, value, color=DIM, size=11, bold=False):
    font = QFont("Arial")
    font.setPixelSize(size)
    font.setBold(bold)
    p.setFont(font)
    p.setPen(QColor(color))
    p.drawText(QPointF(x, y), value)


def car(p, x, y, heading, color, size):
    p.save()
    p.translate(x, y)
    p.rotate(heading)
    p.scale(size, size)
    p.setPen(Qt.NoPen)
    p.setBrush(QColor("#060a10"))
    for a in [-10, 5]:
        for b in [-6, 2]:
            p.drawRoundedRect(QRectF(a, b, 5, 4), 0.8, 0.8)
    p.setBrush(QColor(color))
    p.drawRoundedRect(QRectF(-8, -3, 12, 6), 2, 2)
    p.drawRect(QRectF(-11, -5, 2, 10))
    p.drawRect(QRectF(10, -5, 2, 10))
    p.drawRect(QRectF(-10, -1.2, 21, 2.4))
    p.setBrush(QColor("#131923"))
    p.drawEllipse(QPointF(1, 0), 2.4, 1.7)
    p.restore()


class View(QWidget):
    seek = Signal(float)

    def __init__(self):
        super().__init__()
        self.c = None
        self.setCursor(Qt.CrossCursor)

    def set_run(self, c, a, key):
        self.c = c
        self.a = a
        self.rolling = np.r_[
            0, np.cumsum(np.diff(a[:, 1]) * (a[1:, 4] + a[:-1, 4]) / 7.2)
        ]
        self.r = c.refs[key]
        self.key = key
        self.dist = np.linspace(0, c.length, len(self.r))
        self.frame(0, False)

    def frame(self, t, clock):
        self.t = t
        self.s = np.interp(t, self.a[:, 1], self.a[:, 0])
        self.ref_s = np.interp(t, self.r[:, 0], self.dist) if clock else self.s
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        try:
            p.setRenderHint(QPainter.Antialiasing)
            p.fillRect(self.rect(), QColor("#141b24"))
            if self.c:
                self.draw(p, self.width(), self.height())
        finally:
            p.end()

    def mouseMoveEvent(self, event):
        if event.buttons() & Qt.LeftButton:
            self.mousePressEvent(event)


class Map(View):
    garage = False
    azimuth, elevation, magnification = -0.84, 0.37, 1.0

    def mouseMoveEvent(self, event):
        if not self.garage:
            return super().mouseMoveEvent(event)
        if event.buttons() & Qt.LeftButton and hasattr(self, "drag"):
            d = event.position() - self.drag
            self.azimuth -= d.x() * 0.01
            self.elevation = min(1.56, max(0.035, self.elevation + d.y() * 0.009))
            self.drag = event.position()
            self.update()

    def wheelEvent(self, event):
        if self.garage:
            self.magnification = min(
                3.0, max(0.5, self.magnification * 1.001 ** event.angleDelta().y())
            )
            self.update()

    def mouseDoubleClickEvent(self, event):
        if self.garage:
            self.azimuth, self.elevation, self.magnification = -0.84, 0.37, 1.0
            self.update()

    chase = False
    detail = False

    def mousePressEvent(self, event):
        if self.garage:
            self.drag = event.position()
            return
        if not self.chase and hasattr(self, "road"):
            i = np.argmin(
                np.sum(
                    (self.road - [event.position().x(), event.position().y()]) ** 2,
                    axis=1,
                )
            )
            self.seek.emit(i * self.c.ds)

    def draw(self, p, w, h):
        if self.garage:
            from vehicle import garage

            return garage(self, p, w, h)
        if self.chase:
            from camera import chase

            return chase(self, p, w, h)
        c = self.c
        for x in range(0, w, 32):
            line(p, [(x, 0), (x, h)], "#1b2430")
        for y in range(0, h, 32):
            line(p, [(0, y), (w, y)], "#1b2430")
        # Rotate the longest axis horizontally without mirroring the circuit.
        _, basis = np.linalg.eigh(np.cov(c.p.T))
        u = basis[:, 1]
        mat = np.array([[u[0], u[1]], [u[1], -u[0]]])
        raw = c.p @ mat
        center = (raw.max(0) + raw.min(0)) / 2
        scale = min((w - 76) / np.ptp(raw[:, 0]), (h - 84) / np.ptp(raw[:, 1]))
        if self.detail:
            center = (
                np.array(
                    [np.interp(self.s, self.a[:, 0], self.a[:, j]) for j in [2, 3]]
                )
                @ mat
            )
            scale = min(w / 175, h / 105)

        def project(xy):
            return (xy @ mat - center) * scale + [w / 2, h / 2 + 6]

        self.road = project(c.p)
        road = self.road
        visible = np.ones(len(road), bool)
        if self.detail:
            visible = (
                (road[:, 0] > -90)
                & (road[:, 0] < w + 90)
                & (road[:, 1] > -90)
                & (road[:, 1] < h + 90)
            )

        def runs(mask):
            ids = np.flatnonzero(mask)
            return np.split(ids, np.where(np.diff(ids) > 1)[0] + 1)

        normals = np.c_[-np.sin(c.angle), np.cos(c.angle)] @ mat
        right = road - normals * c.road[:, 2, None] * scale
        left = road + normals * c.road[:, 3, None] * scale
        if self.detail:
            for idx in runs(visible):
                if len(idx) < 2:
                    continue
                p.setPen(Qt.NoPen)
                p.setBrush(QColor("#343d47"))
                p.drawPolygon(
                    QPolygonF(
                        [QPointF(*q) for q in np.vstack([right[idx], left[idx[::-1]]])]
                    )
                )
                for edge in [left, right]:
                    line(p, edge[idx], "#b6bfcb", 1.5)
                    for j in idx[:-1]:
                        if abs(c.k[j]) > 0.008 and j % 2 == 0:
                            line(p, edge[j : j + 2], "#e65d58", 3)
        else:
            ring = np.vstack([road, road[0]])
            line(p, ring, "#475360", 16)
            line(p, ring, "#0a0f16", 13)
        for xy, d, s, color, side in [
            (self.r[:, 1:3], self.dist, self.ref_s, REF, -1),
            (self.a[:, 2:4], self.a[:, 0], self.s, AI, 1),
        ]:
            pos = project(xy)
            indices = np.rint(d / c.ds).astype(int) % c.n
            if not self.detail:
                pos += normals[indices] * side * 2.6
            for idx in runs(visible[indices]):
                if len(idx) > 1:
                    line(p, pos[idx], color, 2.2)
            j = min(len(pos) - 2, max(0, np.searchsorted(d, s) - 1))
            delta = pos[j + 1] - pos[j]
            pt = pos[j] + delta * (s - d[j]) / max(0.00001, d[j + 1] - d[j])
            if not self.detail:
                pt += normals[indices[j]] * side * 3
            car(
                p,
                *pt,
                degrees(atan2(delta[1], delta[0])),
                color,
                1.15 if self.detail else 0.8,
            )
        if not self.detail:
            for j, (x, y) in enumerate(road[:: max(1, int(1000 / c.ds))]):
                text(
                    p, x + 8, y - 10, "S/F" if not j else f"{j} km", "#bcc8d9", 10, True
                )
        else:
            line(p, [(20, h - 20), (20 + 10 * scale, h - 20)], "#dae1ed", 2)
            text(p, 20, h - 28, "10 m")
        text(
            p,
            16,
            23,
            c.name.upper() + "    /    " + f"{c.length/1000:.3f} KM",
            "#e4ecf7",
            12,
            True,
        )
        text(
            p,
            16,
            h - 10,
            (
                "Estimated position • no line offset"
                if self.detail
                else "Paths separated for visibility • click the circuit to seek"
            ),
        )


class Graph(View):
    mode = 0

    def mousePressEvent(self, event):
        if self.c:
            self.seek.emit(
                (event.position().x() - 42) * self.c.length / (self.width() - 64)
            )

    def draw(self, p, w, h):
        x = lambda d: 42 + (w - 64) * d / self.c.length
        upper = [380, 100, 100, 8, 1][self.mode]
        sim = self.a[:, self.mode + 4]
        ref = self.r[:, self.mode + 4] * (100 if self.mode == 2 else 1)
        y = lambda v: h - 25 - (h - 46) * v / upper
        for level in np.linspace(0, upper, 5):
            line(p, [(42, y(level)), (w - 22, y(level))], "#303946")
            text(p, 10, y(level) + 4, f"{level:g}")
        for d in np.arange(0, self.c.length, 1000):
            text(p, x(d) - 6, h - 7, f"{d/1000:g} km")
        for s in np.cumsum(self.c.sectors[self.key])[:2]:
            xx = x(np.interp(s, self.r[:, 0], self.dist))
            line(p, [(xx, 8), (xx, h - 22)], "#657385")
        for d, v, s, color in [
            (self.dist, ref, self.ref_s, REF),
            (self.a[:, 0], sim, self.s, AI),
        ]:
            line(p, np.c_[x(d), y(v)], color, 1.7)
            line(p, [(x(s), 6), (x(s), h - 22)], color)
            p.setPen(QColor("#090c11"))
            p.setBrush(QColor(color))
            p.drawEllipse(QPointF(x(s), y(np.interp(s, d, v))), 5, 5)
