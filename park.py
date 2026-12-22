"""Five-minute scheduling simulator. Vehicle slots carry unique generation IDs."""

import numpy as np

F = 16


class Park:
    def __init__(self, c, day, jobs):
        self.c, self.day, self.jobs = c, day, jobs
        self.m, self.n = m, n = c.m, c.n
        self.t = self.ptr = self.done = self.conflicts = self.busy = 0
        self.wait = []
        self.backlog = []
        self.active = {}
        self.res = {}  # slot -> (dock, entry minute, completion minute)
        self.docks = np.stack([np.arange(n) * 12, np.full(n, 60)], 1)
        self.roles = (np.arange(n) >= n // 2).astype(int) * int(c.cross)
        self.online = ~np.isin(np.arange(n), c.offline)
        self.load()

    def load(self):
        while self.ptr < len(self.jobs) and self.jobs[self.ptr].arrival <= self.t * 5:
            self.backlog.append(self.ptr)
            self.ptr += 1
        for i in range(self.m):
            if not self.backlog:
                break
            if i not in self.active:
                self.active[i] = self.backlog.pop(0)

    def job(self, i):
        return self.jobs[self.active[i]]

    def estimate(self, i):
        j = self.job(i)
        return getattr(self.c, "estimates", {}).get(j.cargo, j.service)

    def observe(self):
        m, n, t = self.m, self.n, self.t * 5
        x = np.zeros((m + n, F), np.float32)
        pos = np.zeros((m + n, 2), np.float32)
        pos[m:] = self.docks
        ids = np.zeros(m + n, int)
        ids[m:] = -1 - np.arange(n)
        target = np.full(m, -1)
        mask = np.zeros((m, n + 1), bool)
        mask[:, 0] = True
        dm = np.zeros((n, 4), bool)
        dm[:, 0] = True
        free = self.online.copy()
        for d, _, _ in self.res.values():
            free[d] = False
        dm[free] = True
        for i, k in self.active.items():
            j = self.jobs[k]
            ids[i] = k + 1
            pos[i] = [j.zone * 12, 0]
            rem = self.estimate(i)
            if i in self.res:
                d, entry, end = self.res[i]
                pos[i] = self.docks[d]
                target[i] = d
                rem = max(0, entry + self.estimate(i) - t)
            else:
                mask[i, 1:] = (
                    free
                    & (self.roles == j.role)
                    & (np.linalg.norm(self.docks - pos[i], axis=1) <= 150)
                )
            x[i, :12] = [
                1,
                *(pos[i] / 150),
                j.role,
                j.cargo / 2,
                j.priority,
                (j.due - t) / 1440,
                j.arrival / 1440,
                rem / 60,
                (target[i] + 1) / n,
                j.destination / 3,
                (t - j.arrival) / 60,
            ]
        for d in range(n):
            rem = next(
                (
                    max(0.001, entry + self.estimate(i) - t)
                    for i, (dock, entry, end) in self.res.items()
                    if dock == d
                ),
                0,
            )
            q = sum(self.job(i).zone == d and i not in self.res for i in self.active)
            x[m + d, :12] = [
                -1,
                *(pos[m + d] / 150),
                self.roles[d],
                float(self.online[d]),
                float(rem > 0),
                q / m,
                0,
                rem / 60,
                (d + 1) / n,
                0,
                0,
            ]
        dist = np.linalg.norm(pos[:, None] - pos[None, :], axis=-1)
        near = (dist <= 150) & (ids[:, None] != 0) & (ids[None, :] != 0)
        x[:, 12] = near[:, :m].sum(1) / m
        x[:, 13:] = [np.sin(t * np.pi / 720), np.cos(t * np.pi / 720), self.day % 7 / 6]
        x[ids == 0] = 0
        edges = np.stack([dist / 150, x[:, None, 3] == x[None, :, 3]], -1).astype("f")
        return dict(x=x, ids=ids, near=near, edges=edges, vm=mask, dm=dm, target=target)

    def step(self, v, docks):
        t = self.t * 5
        pending = [i for i in self.active if i not in self.res]
        waits = [t - self.job(i).arrival for i in pending] + [
            t - self.jobs[k].arrival for k in self.backlog
        ]
        groups = {}
        for i in pending:
            if v[i]:
                groups.setdefault(int(v[i]) - 1, []).append(i)
        occupied = {r[0] for r in self.res.values()}
        collisions = 0

        def travel(i, d):
            distance = np.linalg.norm(self.docks[d] - [self.job(i).zone * 12, 0])
            return distance * (1 + len(pending) / self.m) / 45

        def assign(i, d):
            entry = t + travel(i, d)
            self.res[i] = (d, entry, entry + self.job(i).service)
            occupied.add(d)

        for d, req in groups.items():
            collisions += len(req) - 1

            def rank(i):
                j = self.job(i)
                if docks[d] == 1:
                    return (-j.priority, j.due, j.arrival)
                if docks[d] == 2:
                    return (travel(i, d), j.arrival)
                return (j.arrival, i)

            req.sort(key=rank)
            assign(req[0], d)
            if docks[d] == 3:
                for i in req[1:]:
                    alt = [
                        k
                        for k in range(self.n)
                        if self.online[k]
                        and self.roles[k] == self.job(i).role
                        and k not in occupied
                        and k not in groups
                        and abs(k - d) * 12 <= 150
                        and np.linalg.norm(self.docks[k] - [self.job(i).zone * 12, 0])
                        <= 150
                    ]
                    if alt:
                        assign(i, min(alt, key=lambda k: abs(k - d)))
        self.conflicts += collisions
        used = 0
        for i, (_, entry, end) in list(self.res.items()):
            if t <= entry < t + 5:
                self.wait.append(entry - self.job(i).arrival)
            used += max(0, min(end, t + 5) - max(t, entry))
            if end <= t + 5:
                self.last = end if not self.done else max(self.last, end)
                self.done += 1
                del self.res[i], self.active[i]
        self.busy += used
        u = used / (5 * max(1, self.online.sum()))
        self.t += 1
        self.load()
        return (
            -min(np.mean(waits) / 60 if waits else 0, 1)
            - 0.5 * min(len(waits) / (self.n * self.m), 1)
            + 0.8 * u
            - 0.3 * collisions / self.m
        )

    def metrics(self):
        return dict(
            AWT=np.mean(self.wait) if self.wait else None,
            TP=self.done * 12 / self.t,
            DU=100 * self.busy / (5 * self.t * max(1, self.online.sum())),
            CR=100 * self.conflicts / max(1, len(self.jobs)),
            unfinished=len(self.jobs) - self.done,
        )
