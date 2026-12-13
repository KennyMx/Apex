"""Multi-circuit Gymnasium environment for a residual racing policy."""

from circuits import ROOT as root, Circuit, SESSIONS
from functools import lru_cache
import ctypes as C, math
import numpy as np
import gymnasium as gym

DEFAULT = (805.0, 2.22, 705000.0, 6.4, 1.52)
lib = C.CDLL(str(root / "sim.so"))
ptr = C.c_void_p
real = C.c_double
lib.create.argtypes = [ptr, C.c_int, real]
lib.create.restype = ptr
lib.sense.argtypes = [ptr, ptr, ptr]
lib.advance.argtypes = [ptr, ptr, real, real, ptr, real, C.c_bool, C.c_int]
lib.advance.restype = lib.sense.restype = None


@lru_cache
def track(name):
    c = Circuit(name)
    return lib.create(c.road.ctypes.data, c.n, c.ds)


@lru_cache(maxsize=48)
def envelope(name, setup):
    c = Circuit(name)
    mass, mu, _, cl, cd = setup
    q = 0.6 * cl / mass

    def limit(v2):
        return mu * 9.81 * (1 + q * v2 / 9.81) ** 0.91

    lo = np.zeros(c.n)
    hi = np.full(c.n, 102.0)
    for _ in range(15):
        v = (lo + hi) / 2
        ok = abs(c.k) * v * v < 0.78 * limit(v * v)
        lo = np.where(ok, v, lo)
        hi = np.where(ok, hi, v)
    for j in range(2 * c.n - 1, -1, -1):
        i = j % c.n
        v2 = lo[(i + 1) % c.n] ** 2
        brake = (
            0.71 * math.sqrt(max(0, limit(v2) ** 2 - (v2 * c.k[i]) ** 2))
            + 0.6 * cd * v2 / mass
            + 9.81 * c.grade[i]
        )
        lo[i] = min(lo[i], math.sqrt(v2 + 2 * c.spacing[i] * brake))
    return lo


class Race(gym.Env):
    def __init__(self, name="Monza", setup=DEFAULT):
        self.names = [name] if isinstance(name, str) else list(name)
        self.setup = np.array(setup, dtype=float)
        if (
            self.setup.shape != (5,)
            or not np.all(np.isfinite(self.setup))
            or np.any(self.setup <= 0)
        ):
            raise ValueError("Invalid car configuration")
        self.observation_space = gym.spaces.Box(
            -np.inf, np.inf, (30,), dtype=np.float32
        )
        self.action_space = gym.spaces.Box(-1.0, 1.0, (2,), dtype=np.float32)
        self.s = np.zeros(15)
        self.obs = np.zeros(30, np.float32)
        self.addr = self.s.ctypes.data
        self.buf = self.obs.ctypes.data
        self.config = self.setup.ctypes.data

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        name = str(self.np_random.choice(self.names))
        c = self.c = Circuit(name)
        self.t = track(name)
        self.target = envelope(name, tuple(self.setup))
        i = (options or {}).get("start", int(self.np_random.integers(c.n))) % c.n
        v = min(84, self.target[i])
        self.s[:] = [
            *c.line[i],
            c.line_angle[i],
            v,
            0,
            i,
            i * c.ds,
            0,
            v * c.k[i],
            0,
            0,
            0,
            1 + np.searchsorted([31, 41, 51, 60, 69, 79, 88], v),
            0,
            0,
        ]
        self.s[7] = c.offsets[i]
        self.origin = i * c.ds
        self.steps = 0
        self.last = (0.0, 0.0)
        self.drs = False
        return self.observe(), {}

    def observe(self):
        lib.sense(self.t, self.addr, self.buf)
        i = int(self.s[5]) % self.c.n
        self.obs[22:] = [
            self.s[7] / 7,
            math.sin(self.s[2] - self.c.angle[i]),
            (self.target[i] - self.s[3]) / 30,
            *[self.c.k[(i + j) % self.c.n] * 40 for j in (0, 4, 10, 22, 45)],
        ]
        return self.obs.copy()

    def control(self, a):
        x, y, h, v, _, index, *_ = self.s
        c = self.c
        i = int(index) % c.n
        j = (i + round((7 + 0.25 * v) / c.ds)) % c.n
        offset = 0.65 * float(a[0])
        dx = c.line[j, 0] - x - offset * math.sin(c.angle[j])
        dy = c.line[j, 1] - y + offset * math.cos(c.angle[j])
        # Follow velocity direction, using yaw-rate feedback to arrest slides.
        beta = math.atan2(self.s[9], max(v, 5))
        course = h + beta
        curvature = (
            2 * (math.cos(course) * dy - math.sin(course) * dx) / (dx * dx + dy * dy)
        )
        lateral = (
            self.setup[1]
            * 9.81
            * (1 + 0.6 * self.setup[3] * v * v / (self.setup[0] * 9.81)) ** 0.91
        )
        fraction = max(-0.90, min(0.90, v * v * curvature / lateral))
        desired = fraction * lateral / max(v, 5)
        slip = math.atanh(fraction) / 19
        steer = (
            beta + 1.93 * self.s[8] / max(v, 5) + slip + 0.095 * (desired - self.s[8])
        ) / 0.48
        pedal = (
            self.target[i] + float(a[1]) * min(5.0, 0.044 * self.target[i]) - v
        ) / 1.4
        return max(-1, min(1, steer)), max(-1, min(1, pedal))

    def step(self, a):
        return self.apply(self.control(a))

    def apply(self, command, hold=0):
        c = self.c
        prev = self.s[6]
        i = int(self.s[5]) % c.n
        if hold:
            lib.advance(
                self.t,
                self.addr,
                *self.last,
                self.config,
                c.grade[i],
                bool(c.drs[i] and self.last[1] > 0.8),
                hold
            )
        self.drs = bool(c.drs[i] and command[1] > 0.8)
        lib.advance(
            self.t, self.addr, *command, self.config, c.grade[i], self.drs, 10 - hold
        )
        self.steps += 1
        dist = self.s[6] - prev
        i = int(self.s[5]) % c.n
        limit = c.road[i, 3 if self.s[7] > 0 else 2] - 1.0
        crash = abs(self.s[7]) > limit or dist < 0.01
        finish = self.s[6] - self.origin >= c.length and not crash
        reward = (
            (dist / (0.05 * self.target[i]) - 1) * 2
            + 0.12 * command[1]
            - 0.009 * (self.s[7] - c.offsets[i]) ** 2
            - 0.03 * abs(command[0] - self.last[0])
        )
        self.last = command
        return (
            self.observe(),
            float(reward + 10 * finish - 40 * crash),
            bool(crash or finish),
            self.steps >= 3600,
            {"crash": bool(crash), "finish": bool(finish)},
        )
