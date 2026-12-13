"""Build timestamp-aligned qualifying telemetry from public OpenF1 feeds."""

import json, time
from datetime import datetime
import numpy as np
import requests
from circuits import ROOT, SESSIONS, periodic, alignment


def get(session, key, num):
    path = ROOT / f".cache/{session}/{key}{num}"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        r = requests.get(
            f"https://api.openf1.org/v1/{key}?session_key={session}&driver_number={num}",
            timeout=90,
        )
        r.raise_for_status()
        if not r.json():
            raise ValueError("Empty response")
        path.write_bytes(r.content)
        time.sleep(1)
    return json.loads(path.read_text())


def read(session, num):
    lap = min(
        (
            x
            for x in get(session, "laps", num)
            if not x["is_pit_out_lap"]
            and all(x[f"duration_sector_{j}"] for j in [1, 2, 3])
        ),
        key=lambda x: x["lap_duration"] or 999,
    )
    start = datetime.fromisoformat(lap["date_start"])
    t = np.linspace(0, lap["lap_duration"], 1201)

    def load(k, fields):
        rows = get(session, k, num)
        ts = np.array(
            [(datetime.fromisoformat(r["date"]) - start).total_seconds() for r in rows]
        )
        if ts.min() > 0 or ts.max() < t[-1] or np.any(np.diff(ts) < 0):
            raise ValueError("Invalid timestamps")
        return np.array([np.interp(t, ts, [r[f] for r in rows]) for f in fields]).T

    pos = load("location", ["x", "y", "z"]) / 10
    car = load("car_data", ["speed", "throttle", "brake", "n_gear", "drs"])
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pos[:, :2], axis=0), axis=1))]
    grid = np.linspace(0, 1, 1001)
    a = np.array(
        [np.interp(grid, s / s[-1], col) for col in np.column_stack([t, pos, car]).T]
    ).T
    a[:, 6] = a[:, 6] >= 50
    a[:, 7] = a[:, 7].round()
    a[:, 8] = a[:, 8] >= 10
    return lap, a


def build(name, session):
    track, length = periodic(
        np.loadtxt(ROOT / f"data/tracks/{name}.csv", delimiter=",")
    )
    drivers = {}
    shifts = []
    for num, code in [(1, "VER"), (4, "NOR"), (16, "LEC")]:
        lap, a = read(session, num)
        shift, rmse, (center, rot) = alignment(track, a[:, 1:3])
        print(
            name,
            code,
            lap["lap_duration"],
            round(length),
            round(shift * length, 1),
            round(rmse, 2),
            round(abs(rot), 3),
            a[:, 3].min(),
            a[:, 3].max(),
        )
        shifts.append(shift)
        z = a[:, 1] + 1j * a[:, 2]
        z = (z - z[:-1].mean()) * rot
        a[:, 1:3] = center + np.c_[z.real, z.imag]
        drivers[code] = dict(
            lap=lap["lap_number"],
            sectors=[lap[f"duration_sector_{j}"] for j in (1, 2, 3)],
            registration_rmse=round(rmse, 2),
            rows=a.round(4).tolist(),
        )
    offset = float(
        np.angle(np.mean(np.exp(2j * np.pi * np.array(shifts)))) / (2 * np.pi)
    )
    np.savez_compressed(
        ROOT / f"data/{name}.npz",
        offset=offset,
        session=session,
        **{f"{code}_{key}": x for code, d in drivers.items() for key, x in d.items()},
    )


if __name__ == "__main__":
    for name, session in SESSIONS.items():
        build(name, session)
