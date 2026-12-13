"""Benchmark closed-loop inference and export synchronized traces."""

import ctypes as C, json, argparse
from collections import deque
import numpy as np
import onnxruntime as ort
from race import Race, root, DEFAULT, SESSIONS


def policy(path, native):
    if native:
        lib = C.CDLL(str(root / "ort.so"))
        lib.load_policy.argtypes = [C.c_char_p]
        lib.load_policy.restype = C.c_void_p
        lib.infer.argtypes = [C.c_void_p] * 3
        lib.infer.restype = C.c_double
        lib.release_policy.argtypes = [C.c_void_p]
        lib.release_policy.restype = None
        handle = lib.load_policy(str(path).encode())
        if not handle:
            raise RuntimeError("Failed to load model")
        y = np.empty(2, np.float32)

        def run(x):
            us = lib.infer(handle, x.ctypes.data, y.ctypes.data)
            if us < 0:
                raise RuntimeError("Inference failed")
            return y, us

        import weakref

        weakref.finalize(run, lib.release_policy, handle)
        return run
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])

    def run(x):
        from time import perf_counter_ns

        t = perf_counter_ns()
        y = session.run(None, {"sensors": x[None, :]})[0][0]
        return y, (perf_counter_ns() - t) / 1000

    return run


# Trace columns are distance, time, position, speed, pedals, gear, DRS,
# accelerations, steering angle, lateral offset and inference duration.
COLUMNS = "distance_m,time_s,x_m,y_m,speed_kmh,throttle_pct,brake_pct,gear,drs,ax_g,ay_g,steer_deg,offset_m,inference_us"


def simulate(name, run, setup=DEFAULT, delay=0):
    if not isinstance(delay, int) or not 0 <= delay <= 400 or delay % 5:
        raise ValueError("Expected delay in milliseconds, from 0 to 400 in steps of 5")
    e = Race(name, setup)
    x, _ = e.reset(options={"start": 0})
    queue = deque([(0.0, 0.0)] * (delay // 50))
    trace = []

    def sample(cmd, us):
        s = e.s
        return [
            s[6],
            e.steps * 0.05,
            *s[:2],
            s[3] * 3.6,
            100 * max(0, cmd[1]),
            100 * max(0, -cmd[1]),
            s[12],
            float(e.drs),
            s[10] / 9.81,
            s[11] / 9.81,
            np.degrees(s[4]),
            s[7],
            us,
        ]

    while True:
        action, us = run(x)
        queue.append(e.control(action))
        cmd = queue.popleft()
        trace.append(sample(cmd, us))
        x, _, done, tr, info = e.apply(cmd, (delay % 50) // 5)
        if done or tr:
            break
    trace.append(sample(cmd, us))
    a = np.array(trace)
    if info["finish"]:
        a[-1] = a[-2] + (a[-1] - a[-2]) * (e.c.length - a[-2, 0]) / (
            a[-1, 0] - a[-2, 0]
        )
    return a, info["finish"]


def compare(c, a, driver):
    r = c.refs[driver]
    d = np.linspace(0, c.length, len(r))
    end = d <= a[-1, 0] + 1e-6
    errors = np.interp(d[end], a[:, 0], a[:, 4]) - r[end, 4]
    splits = np.interp(np.cumsum(c.sectors[driver]), r[:, 0], d)
    sectors = np.diff(np.r_[0, np.interp(splits, a[:, 0], a[:, 1], right=np.nan)])
    if abs(a[-1, 0] - c.length) < 0.01:
        sectors[-1] = a[-1, 1] - sum(sectors[:2])
    return dict(
        speed_mae=float(np.mean(abs(errors))),
        speed_rmse=float(np.sqrt(np.mean(errors**2))),
        sectors=[round(v, 3) if np.isfinite(v) else None for v in sectors],
        reference_s=float(r[-1, 0]),
    )


def lap(run, delay=0, name="Monza"):
    from circuits import Circuit

    c = Circuit(name)
    a, finish = simulate(name, run, delay=delay)
    times = a[min(20, len(a) - 1) :, 13]
    result = dict(
        track=name,
        delay_ms=delay,
        finish=finish,
        progress=round(float(a[-1, 0] / c.length), 4),
        p50_us=round(float(np.median(times)), 3),
        p99_us=round(float(np.percentile(times, 99)), 3),
    )
    if finish:
        result["seconds"] = round(float(a[-1, 1]), 4)
        result["comparison"] = {key: compare(c, a, key) for key in c.refs}
    return result, a


def baseline(x):
    return (0.0, 0.0), 0.0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--native", action="store_true")
    args = parser.parse_args()
    run = policy(root / "models/apex.onnx", args.native)
    stats = []
    for name in SESSIONS:
        for label, fn, delay in [("baseline", baseline, 0)] + [
            ("ppo", run, d) for d in [0, 5, 10, 15, 20, 25, 30, 40, 50, 100, 150, 300]
        ]:
            result, _ = lap(fn, delay, name)
            print(name, label, delay, result.get("seconds", "DNF"))
            stats.append(dict(model=label, **result))
    report = dict(runtime="C++" if args.native else "Python", runs=stats)
    (root / "results/benchmark.json").write_text(json.dumps(report, indent=2))
