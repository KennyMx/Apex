from race import Race, SESSIONS, np
from itertools import product


def attempt(config):
    scores = []
    for name in SESSIONS:
        env = Race(name, config)
        env.reset(options={"start": 0})
        trace = []
        while True:
            trace.append([env.s[6], env.s[3] * 3.6])
            _, _, end, tr, info = env.step([0, 0])
            if end or tr:
                break
        if not info["finish"]:
            scores.append((999, 999))
            continue
        xy = np.array(trace)
        sim = np.interp(np.linspace(0, env.c.length, 1001), xy[:, 0], xy[:, 1])
        scores.append(
            (
                round(env.steps * 0.05, 2),
                float(round(np.mean(abs(sim - env.c.refs["VER"][:, 4])), 2)),
            )
        )
    return config, scores


from multiprocessing import Pool

if __name__ == "__main__":
    with Pool(4) as p:
        for a in p.map(
            attempt,
            [
                (805.0, mu, 705000.0, cl, 1.52)
                for mu, cl in product([1.9, 2.02, 2.12, 2.22], [5.4, 5.9, 6.4])
            ],
        ):
            print(a)
