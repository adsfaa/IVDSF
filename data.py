"""Input contract: one row per truck, in minutes within a shift."""

from dataclasses import dataclass, replace
import csv
import numpy as np


@dataclass(frozen=True)
class Truck:
    arrival: float
    service: float
    zone: int
    role: int = 0
    cargo: int = 0
    priority: int = 0
    due: float = 1440
    destination: int = 1


def dataset(cfg):
    n = cfg.n
    if cfg.csv:
        days = {}
        with open(cfg.csv, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                j = Truck(
                    float(r["arrival"]),
                    float(r["service"]),
                    int(r["zone"]),
                    int(r["role"]),
                    int(r["cargo"]),
                    int(r["priority"]),
                    float(r["due"]),
                    int(r["destination"]),
                )
                if not (
                    0 <= j.arrival < cfg.steps * 5
                    and j.service > 0
                    and 0 <= j.zone < n
                    and j.role in (0, 1)
                    and j.cargo in range(3)
                    and np.isfinite([j.service, j.due]).all()
                ):
                    raise ValueError(r)
                days.setdefault(int(r["episode"]), []).append(j)
    else:
        rng = np.random.default_rng(87)
        days = {}
        for k in range(10 if cfg.small else 150):
            jobs = []
            for _ in range(max(8, int(cfg.steps * n * 0.054))):
                a = int(rng.integers(0, cfg.steps * 4))
                z = int(rng.integers(n))
                jobs.append(
                    Truck(
                        a,
                        float(rng.integers(6, 36)),
                        z,
                        int(cfg.cross and z >= n // 2),
                        int(rng.integers(3)),
                        int(rng.random() < 0.2),
                        a + 60,
                        z % 3 + 1,
                    )
                )
            days[k] = jobs
    ids = sorted(days)
    a, b = len(ids) * 7 // 10, len(ids) * 8 // 10
    if not 0 < a < b < len(ids):
        raise ValueError("Need nonempty train, validation and test episodes")
    return [
        [(k, sorted(days[k], key=lambda j: j.arrival)) for k in part]
        for part in (ids[:a], ids[a:b], ids[b:])
    ]


def peak(jobs):
    if len(jobs) < 60:
        return []
    start = min(
        range(len(jobs) - 59), key=lambda i: jobs[i + 59].arrival - jobs[i].arrival
    )
    return [
        replace(
            j, arrival=j.arrival - jobs[start].arrival, due=j.due - jobs[start].arrival
        )
        for j in jobs[start : start + 60]
    ]
