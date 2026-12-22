import numpy as np


def schedule(env, b, method, rng):
    valid = b["vm"][:, 1:]
    ids = np.where(valid.any(1))[0]
    a = np.zeros(env.m, int)
    if method == "ga" and len(ids) > 1:
        # Evolve priority permutations, decode into feasible matchings.
        p = np.array([rng.permutation(ids) for _ in range(60)])
        weights = np.zeros(env.m)
        for i in ids:
            j = env.job(i)
            weights[i] = (
                1 + (env.t * 5 - j.arrival) / 60 + j.priority + 10 / env.estimate(i)
            )
        for _ in range(50):
            free = np.broadcast_to(valid.any(0), (60, env.n)).copy()
            scores = np.zeros(60)
            actions = np.zeros((60, env.m), int)
            rows = np.arange(60)
            for i in p.T:
                ok = free & valid[i]
                dist = b["edges"][i, env.m :, 0]
                choice = np.where(ok, dist, np.inf).argmin(1)
                take = ok.any(1)
                actions[rows, i] = (choice + 1) * take
                free[rows[take], choice[take]] = False
                scores += take * (weights[i] - dist[rows, choice])
            elite = p[scores.argsort()[-12:]]
            a = actions[scores.argmax()]
            children = elite[rng.integers(12, size=48)].copy()
            u, w = rng.integers(len(ids), size=(2, 48))
            r = np.arange(48)
            children[r, u], children[r, w] = children[r, w], children[r, u]
            p = np.concatenate([elite, children])
    else:
        free = valid.any(0)
        for i in sorted(
            ids,
            key=lambda i: env.estimate(i) if method == "spt" else env.job(i).arrival,
        ):
            options = np.flatnonzero(free & valid[i])
            if len(options):
                a[i] = options[0] + 1
                free[options[0]] = False
    return a, np.zeros(env.n, int)
