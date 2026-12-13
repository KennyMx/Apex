"""Distance-paired telemetry for the desktop inspector and CSV export."""

import numpy as np


def braking_points(distance, values):
    # Ignore one-sample chatter and join successive taps in the same zone.
    active = values >= 15
    indices = np.flatnonzero(active[:-1] & active[1:] & ~np.r_[False, active[:-2]])
    out = []
    for i in indices:
        if not out or distance[i] - out[-1] >= 65:
            out.append(distance[i])
    return np.asarray(out)


def paired(c, a, key):
    ref = c.refs[key]
    grid = np.linspace(0, c.length, len(ref))
    human = np.column_stack(
        [np.interp(a[:, 0], grid, ref[:, i]) for i in [0, 4, 5, 6, 7, 8]]
    )
    return np.column_stack([a, human, a[:, 1] - human[:, 0], a[:, 4] - human[:, 1]])


def brake_note(s, points, human, key):
    if not len(points) or not len(human):
        return ""
    start = points[np.argmin(abs(points - s))]
    if abs(start - s) > 135:
        return ""
    diff = start - human[np.argmin(abs(human - start))]
    if abs(diff) > 100:
        return ""
    if abs(diff) < 12:
        return "Brake onsets are within about 12 m."
    return (
        f"Apex brakes roughly {round(abs(diff)/5)*5} m "
        + ("earlier" if diff < 0 else "later")
        + f" than {key}."
    )
