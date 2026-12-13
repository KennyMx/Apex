import unittest
import numpy as np
from race import Race, root, SESSIONS, DEFAULT
from circuits import Circuit
from evaluate import policy, lap, simulate, compare, baseline


class TestRace(unittest.TestCase):
    def test_reset(self):
        env = Race()
        x, _ = env.reset(seed=42)
        self.assertTrue(env.observation_space.contains(x))
        self.assertTrue((x[:19] > 0).all() and (x[:19] <= 1).all())
        np.testing.assert_array_equal(x, env.reset(seed=42)[0])

    def test_departure(self):
        env = Race()
        env.reset(options={"start": 0})
        for _ in range(50):
            _, _, done, _, info = env.apply((1, 1))
            if done:
                break
        self.assertTrue(info["crash"])

    def test_driver_data(self):
        for name in SESSIONS:
            c = Circuit(name)
            for key, r in c.refs.items():
                self.assertTrue(np.isfinite(r).all())
                self.assertTrue((np.diff(r[:, 0]) > 0).all())
                self.assertAlmostEqual(sum(c.sectors[key]), r[-1, 0], places=3)
                self.assertLess(c.errors[key], 7)

    def test_corridor(self):
        for name in SESSIONS:
            c = Circuit(name)
            self.assertGreater(min(c.road[:, 2] + c.offsets), 2.35)
            self.assertGreater(min(c.road[:, 3] - c.offsets), 2.35)

    def test_full_laps(self):
        run = policy(root / "models/apex.onnx", False)
        for name in SESSIONS:
            with self.subTest(track=name):
                r, a = lap(run, name=name)
                self.assertTrue(r["finish"])
                self.assertTrue(np.isfinite(a).all())
                self.assertTrue((np.diff(a[:, 0]) > 0).all())
                self.assertAlmostEqual(a[-1, 0], Circuit(name).length, places=4)
                self.assertAlmostEqual(
                    sum(r["comparison"]["VER"]["sectors"]), r["seconds"], delta=0.002
                )
                self.assertLess(r["seconds"], lap(baseline, name=name)[0]["seconds"])

    def test_delay(self):
        a, ok = simulate("Monza", baseline, delay=300)
        self.assertFalse(ok)
        self.assertEqual(compare(Circuit("Monza"), a, "VER")["sectors"][-1], None)
        with self.assertRaises(ValueError):
            simulate("Monza", baseline, delay=-1)

    def test_brake_and_power(self):
        speeds = []
        for cmd in [-1, 0, 1]:
            env = Race()
            env.reset(options={"start": 0})
            env.apply((0, cmd))
            speeds.append(env.s[3])
        self.assertTrue(speeds[0] < speeds[1] < speeds[2])

    @unittest.skipUnless((root / "ort.so").exists(), "Optional native inference")
    def test_parity(self):
        fn, cpp = [policy(root / "models/apex.onnx", v) for v in [False, True]]
        env = Race()
        for i in range(0, 2000, 25):
            x, _ = env.reset(options={"start": i})
            np.testing.assert_allclose(fn(x)[0], cpp(x)[0], atol=1e-6)
