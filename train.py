import torch
import numpy as np
from park import Park
from baselines import schedule


def gae(rewards, values):
    a = torch.zeros_like(values)
    carry = next_v = 0
    for i in reversed(range(len(a))):
        carry = rewards[i] + 0.99 * next_v - values[i] + 0.99 * 0.95 * carry
        a[i] = carry
        next_v = values[i]
    return a, a + values


def stack(frames):
    return {k: torch.stack([x[k] for x in frames]) for k in frames[0]}


def labels(env):
    count = np.zeros((env.c.steps, env.n), np.float32)
    for j in env.jobs:
        t = int(np.ceil(j.arrival / 5))
        if t < len(count):
            count[t, j.zone] += 1
    return torch.as_tensor(count, device=env.c.device).unfold(0, 5, 1)[1:]


def logp(v, d, a):
    return torch.cat(
        [v.log_prob(a[:, : v.logits.size(1)]), d.log_prob(a[:, v.logits.size(1) :])], 1
    )


def rollout(c, model, episode, rng, phase="eval", batch=False):
    env = Park(c, *episode)
    frames = []
    trace = []
    total = 0
    if c.mode == "ddpg":
        model.noise = 0

    def observe():
        b = env.observe()
        if phase == "eval" and c.noise:
            b["x"] += (
                (b["ids"] != 0)[:, None]
                * rng.normal(size=b["x"].shape)
                * c.noise
                * c.ranges
            )
        return {k: torch.as_tensor(v, device=c.device) for k, v in b.items()}

    limit = c.steps if not batch else c.steps * 4
    for t in range(limit):
        b = observe()
        if not frames:
            blank = {k: torch.zeros_like(x) for k, x in b.items()}
            frames = [blank] * 14
        frames.append(b)
        with torch.no_grad():
            if phase == "pre" or model is None:
                v, d = schedule(
                    env,
                    {k: x.cpu().numpy() for k, x in b.items()},
                    "fcfs" if phase == "pre" else c.mode,
                    rng,
                )
            elif c.mode == "ddpg":
                a, u = model.act(b, phase == "train")
                v, d = a.cpu().numpy(), np.zeros(c.n, int)
            else:
                pv, pd, val, _ = model(stack(frames[-15:]), value=phase == "train")
                a = torch.cat(
                    [
                        (
                            p.sample()
                            if phase == "train" or c.sample
                            else p.probs.argmax(-1)
                        )
                        for p in (pv, pd)
                    ],
                    1,
                )
                v, d = np.split(a[0].cpu().numpy(), [c.m])
                if phase == "train":
                    trace.append((a[0], logp(pv, pd, a)[0], val[0]))
        reward = env.step(v, d)
        total += reward
        if phase == "train":
            if c.mode == "ddpg":
                y = observe()
                model.memory.append(
                    tuple(
                        x.flatten().cpu()
                        for x in [
                            b["x"],
                            b["vm"],
                            u,
                            torch.tensor(float(reward)),
                            y["x"],
                            y["vm"],
                            torch.tensor(float(t + 1 < limit)),
                        ]
                    )
                )
                model.update()
            else:
                trace[-1] += (float(reward),)
        if batch and env.done == len(env.jobs):
            break
    result = dict(**env.metrics(), reward=total)
    if batch:
        result["MS"] = env.last if env.done == len(env.jobs) else None
    if phase in ("train", "pre") and c.mode != "ddpg":
        return result, stack(frames), trace, labels(env)
    return result


def update(c, model, optim, trajectory, pre=False):
    metrics, b, trace, y = trajectory
    if not pre:
        actions, old, values = [torch.stack(x) for x in list(zip(*trace))[:3]]
        adv, returns = gae([x[3] for x in trace], values)
        adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
    losses = []
    for _ in range(1 if pre else c.epochs):
        # Contiguous microbatches reuse the 14-frame receptive field.
        chunks = list(range(0, len(y) if pre else c.steps, c.micro))
        pending = 0
        optim.zero_grad()
        for num, idx in enumerate(torch.randperm(len(chunks)).tolist()):
            start = chunks[idx]
            stop = min(len(y) if pre else c.steps, start + c.micro)
            if pre and start >= len(y):
                continue
            sub = {k: x[start : stop + 14] for k, x in b.items()}
            sl = slice(start, stop)
            if pre:
                pred = model.forecast(sub, model.encode(sub))
                loss = 0
            else:
                v, d, V, pred = model(sub)
                valid = torch.cat(
                    [sub["vm"][14:, :, 1:].any(-1), sub["dm"][14:, :, 1:].any(-1)], 1
                )
                ratio = (logp(v, d, actions[sl]) - old[sl]).exp()
                A = adv[sl, None]
                entropy = torch.cat([v.entropy(), d.entropy()], 1)
                obj = (
                    torch.minimum(A * ratio, A * ratio.clamp(0.8, 1.2)) + 0.01 * entropy
                )
                clipped = values[sl] + (V - values[sl]).clamp(-0.2, 0.2)
                loss = (
                    -(valid * obj).sum() / valid.sum().clamp_min(1)
                    + 0.5
                    * torch.maximum(
                        (V - returns[sl]) ** 2, (clipped - returns[sl]) ** 2
                    ).mean()
                )
            if model.dpm and start < len(y):
                loss = (
                    loss
                    + (1 if pre else 0.2) * (pred[: len(y[sl])] - y[sl]).square().mean()
                )
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite loss")
            size = stop - start
            (loss * size).backward()
            pending += size
            if pending >= c.batch or num + 1 == len(chunks):
                for param in model.parameters():
                    if param.grad is not None:
                        param.grad.div_(pending)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                optim.step()
                optim.zero_grad()
                pending = 0
            losses.append(loss.item())
    return float(np.mean(losses))
