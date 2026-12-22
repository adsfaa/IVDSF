import argparse, json, random
from pathlib import Path
import numpy as np
import torch
from scipy.stats import t
from data import dataset, peak
from train import rollout, update
from model import IVDSF
from ddpg import DDPG


def arguments(args=None):
    p = argparse.ArgumentParser()
    p.add_argument(
        "--mode",
        choices="full scratch no_ste no_dpm no_cag no_comm mappo mappo_dpm fcfs spt ga ddpg".split(),
        default="full",
    )
    for name in ["small", "cross", "sample", "evaluate"]:
        p.add_argument("--" + name, action="store_true")
    for name in [
        "n",
        "m",
        "steps",
        "episodes",
        "epochs",
        "micro",
        "batch",
        "validate",
        "pretrain",
    ]:
        p.add_argument("--" + name, type=int)
    p.add_argument("--seeds", nargs="+", type=int)
    p.add_argument("--offline", nargs="*", type=int, default=[])
    p.add_argument("--noise", type=float, default=0)
    p.add_argument("--csv")
    p.add_argument("--out", default="runs")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    c = p.parse_args(args)
    for k, quick, full in [
        ("n", 4, 12),
        ("m", 6, 20 if c.cross else 24),
        ("steps", 16, 288),
        ("episodes", 2, 500),
        ("epochs", 2, 4),
        ("micro", 8, 16),
        ("batch", 16, 256),
        ("validate", 1, 10),
        ("pretrain", 1, 1),
        ("seeds", [42], [42, 102, 202, 302, 402]),
    ]:
        if getattr(c, k) is None:
            setattr(c, k, quick if c.small else full)
    if (
        c.steps <= 5
        or min(c.m, c.n, c.batch, c.epochs, c.micro, c.validate, c.episodes) < 1
        or c.pretrain < 0
    ):
        p.error("Invalid sizes")
    if c.cross and c.n % 2:
        p.error("Cross-docking requires even n")
    if not c.csv and not c.small:
        p.error("Use --csv for benchmarks or --small for synthetic runs")
    return c


def mean(rows):
    return {
        k: (
            float(np.mean(v))
            if (v := [r[k] for r in rows if r.get(k) != None])
            else None
        )
        for k in set().union(*(r.keys() for r in rows))
    }


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False))


def run(c, parts, path, seed):
    random.seed(seed)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    train, val, test = parts
    if not c.cross:
        jobs = [j for _, group in train for j in group]
        avg = float(np.mean([j.service for j in jobs]))
        c.estimates = {
            k: float(np.mean([j.service for j in jobs if j.cargo == k] or [avg]))
            for k in range(3)
        }
    model = (
        None
        if c.mode in ["fcfs", "spt", "ga"]
        else (DDPG(c) if c.mode == "ddpg" else IVDSF(c)).to(c.device)
    )
    checkpoint = path / "best.pt"
    if c.noise:
        xs = []
        for ep in train:
            _, b, _, _ = (
                rollout(c, None, ep, rng, "pre")
                if c.mode != "ddpg"
                else reference(c, ep, rng)
            )
            xs.append(b["x"][b["ids"] != 0].cpu().numpy())
        c.ranges = np.ptp(np.concatenate(xs), axis=0)
    if model is not None:
        if not c.evaluate:
            best = -np.inf
            opt = torch.optim.Adam(model.parameters(), lr=0.0003)
            if c.mode != "ddpg" and model.dpm and c.mode != "scratch":
                for _ in range(c.pretrain):
                    for ep in train:
                        update(c, model, opt, rollout(c, model, ep, rng, "pre"), True)
            with (path / "curve.jsonl").open("w") as log:
                for i in range(1, c.episodes + 1):
                    model.train()
                    for optimizer in (
                        [model.oa, model.oq] if c.mode == "ddpg" else [opt]
                    ):
                        optimizer.param_groups[0]["lr"] = 0.0003 * 0.95 ** (
                            (i - 1) // 100
                        )
                    ep = train[(i - 1) % len(train)]
                    tr = rollout(c, model, ep, rng, "train")
                    row = dict(episode=i, steps=i * c.steps)
                    if c.mode == "ddpg":
                        row.update(tr)
                    else:
                        row.update(tr[0], loss=update(c, model, opt, tr))
                    if i % c.validate == 0 or i == c.episodes:
                        model.eval()
                        score = mean(
                            [rollout(c, model, e, rng, "validation") for e in val]
                        )["reward"]
                        row["validation"] = score
                        if score > best:
                            best = score
                            torch.save(model.state_dict(), checkpoint)
                    print(json.dumps(row), file=log, flush=True)
            print("best validation return", best)
        model.load_state_dict(
            torch.load(checkpoint, map_location=c.device, weights_only=True)
        )
        model.eval()
    rng = np.random.default_rng(seed + 10000)
    torch.manual_seed(seed + 10000)
    results = []
    for ep in test:
        r = rollout(c, model, ep, rng)
        jobs = peak(ep[1])
        r["MS"] = (
            rollout(c, model, (ep[0], jobs), rng, batch=True)["MS"] if jobs else None
        )
        r["ms_too_few"] = int(not jobs)
        r["ms_timeout"] = int(bool(jobs) and r["MS"] is None)
        results.append(r)
    name = "test_noise_" + str(c.noise)
    save(path / (name + ".json"), [dict(id=e[0], **r) for e, r in zip(test, results)])
    return mean(results)


def reference(c, ep, rng):
    from copy import copy

    cfg = copy(c)
    cfg.mode = "fcfs"
    return rollout(cfg, None, ep, rng, "pre")


if __name__ == "__main__":
    torch.set_num_threads(2)
    c = arguments()
    parts = dataset(c)
    root = Path(c.out) / c.mode
    root.mkdir(exist_ok=True, parents=True)
    save(
        root / ("eval_config.json" if c.evaluate else "config.json"),
        dict(vars(c), splits=[[e[0] for e in part] for part in parts]),
    )
    rows = []
    for seed in c.seeds:
        path = root / str(seed)
        path.mkdir(exist_ok=True)
        rows.append(run(c, parts, path, seed))
    summary = {}
    for key in sorted(rows[0]):
        x = [r[key] for r in rows if r[key] != None]
        sd = float(np.std(x, ddof=1)) if len(x) > 1 else None
        summary[key] = dict(
            mean=float(np.mean(x)) if x else None,
            sd=sd,
            seeds=len(x),
            ci95_halfwidth=(
                sd * t.ppf(0.975, len(x) - 1) / np.sqrt(len(x))
                if sd is not None
                else None
            ),
        )
    save(root / ("summary_" + str(c.noise) + ".json"), summary)
    print(mean(rows))
