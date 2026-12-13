"""Check the Blender bake against vehicle dimensions and live actuation."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import unittest
import numpy as np
from vehicle import mesh, draw
from PySide6.QtGui import QImage, QPainter


class TestVehicle(unittest.TestCase):
    def test_scale(self):
        xyz, _, parts, faces, _ = mesh()
        coords = xyz.astype(float) / 10000
        self.assertAlmostEqual(np.ptp(coords[:, 1]), 2, places=4)
        self.assertGreater(len(faces), 20000)
        hubs = []
        for group in (1, 2, 3, 4):
            wheel = coords[parts[:, 1] == group]
            hubs.append((wheel[:, 0].max() + wheel[:, 0].min()) / 2)
            self.assertAlmostEqual(wheel[:, 2].min(), 0)
            self.assertAlmostEqual(wheel[:, 2].max(), 0.72)
        np.testing.assert_allclose(hubs, [1.93, 1.93, -1.62, -1.62])
        self.assertAlmostEqual(hubs[0] - hubs[-1], 3.55)

    def test_render_channels(self):
        def frame(spin=0, steer=0, drs=0, ref=False):
            image = QImage(640, 200, QImage.Format_RGBA8888)
            image.fill(0)
            p = QPainter(image)
            try:
                draw(
                    p,
                    640,
                    200,
                    [1, 0, 0, 0, 0, -1, 0, 1, 0, 0.35, -9, 0.51, 820, 320, 100],
                    spin,
                    steer,
                    drs,
                    ref,
                )
            finally:
                p.end()
            return np.frombuffer(image.bits(), np.uint8).reshape(200, 640, 4).copy()

        first = frame()
        self.assertGreater(np.count_nonzero(first[:, :, 3]), 16000)
        for args in [dict(spin=0.32), dict(steer=0.28), dict(drs=1), dict(ref=True)]:
            self.assertGreater(np.count_nonzero(first != frame(**args)), 100)
