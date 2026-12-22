"""Convert mapped OCEL 2 JSON or truck/pallet tables into replay episodes."""

import argparse, csv, json
from collections import defaultdict, Counter
from datetime import datetime
from data import Truck
from dataclasses import asdict


def rows(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def cross(c):
    pallets = defaultdict(list)
    for p in rows(c.pallets):
        pallets[(p["episode"], p["truck"])].append(p)
    for truck in rows(c.source):
        ps = pallets[(truck["episode"], truck["truck"])]
        if not ps:
            raise ValueError(f"Missing pallet links for {truck}")
        first = min(ps, key=lambda p: float(p["due"]))
        cargo = Counter(p["cargo"] for p in ps).most_common(1)[0][0]
        yield int(truck["episode"]), Truck(
            float(truck["arrival"]),
            len(ps) * c.minutes,
            int(truck["zone"]),
            int(truck["role"]),
            "ABC".index(cargo),
            int(truck.get("priority", 0)),
            float(first["due"]),
            int(first["destination"]),
        )


def ocel(c):
    with open(c.source, encoding="utf8") as f:
        log = json.load(f)
    trucks = {o["id"] for o in log["objects"] if o["type"] == c.truck}
    if not trucks:
        raise ValueError("Check --truck type")
    visits = {}
    for time, _, e in sorted(
        (datetime.fromisoformat(e["time"].replace("Z", "+00:00")), i, e)
        for i, e in enumerate(log["events"])
    ):
        for rel in e["relationships"]:
            k = rel["objectId"]
            if k not in trucks:
                continue
            kind = e["type"]
            if kind == c.arrive:
                if k in visits:
                    raise ValueError(f"Overlapping visits {k}")
                attrs = {a["name"]: a["value"] for a in e.get("attributes", [])}
                visits[k] = [time, None, attrs]
            elif k in visits and kind == c.start:
                visits[k][1] = time
            elif k in visits and kind == c.end:
                a, s, attrs = visits.pop(k)
                if s is None or time <= s:
                    raise ValueError(f"Invalid service interval {k}")
                zone = int(attrs["zone"]) if "zone" in attrs else sum(k.encode()) % c.n
                yield a.date().toordinal(), Truck(
                    a.hour * 60 + a.minute + a.second / 60,
                    (time - s).total_seconds() / 60,
                    zone,
                    priority=int(attrs.get("priority", 0)),
                )
    if visits:
        raise ValueError(f"{len(visits)} incomplete visits. Check event mapping.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=["cross", "ocel"])
    p.add_argument("source")
    p.add_argument("output")
    for key in ["pallets", "arrive", "start", "end"]:
        p.add_argument("--" + key)
    p.add_argument("--truck", default="Truck")
    p.add_argument("--minutes", type=float, default=1)
    p.add_argument("--n", type=int, default=12)
    c = p.parse_args()
    data = list((cross if c.kind == "cross" else ocel)(c))
    if not data:
        raise ValueError("No matching records")
    with open(c.output, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["episode", *Truck.__annotations__])
        w.writeheader()
        for day, j in data:
            w.writerow(dict(episode=day, **asdict(j)))
    print(len(data), "visits", len(set(day for day, _ in data)), "episodes")
