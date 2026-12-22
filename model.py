import torch
from torch import nn
from torch.distributions import Categorical
from park import F


def mlp(*dims):
    layers = []
    for a, b in zip(dims, dims[1:]):
        layers.extend([nn.Linear(a, b), nn.ReLU()])
    return nn.Sequential(*layers[:-1])


class GAT(nn.Module):
    def __init__(self, f, h, k):
        super().__init__()
        self.h = h
        self.project = nn.Linear(f, h * k)
        self.skip = nn.Linear(f, h * k)
        self.score = nn.Linear(f, 2 * h)
        self.edge = nn.Linear(2, h, bias=False)

    def forward(self, x, adj, edges=None):
        a, b = self.score(x).chunk(2, -1)
        score = a[:, :, None, :] + b[:, None, :, :]
        if edges is not None:
            score = score + self.edge(edges)
        score = nn.functional.leaky_relu(score, 0.2).masked_fill(~adj[..., None], -1e9)
        weights = score.softmax(2) * adj[..., None]
        values = self.project(x).unflatten(-1, (self.h, -1))
        return nn.functional.elu(
            torch.einsum("bijh,bjhd->bihd", weights, values).flatten(2) + self.skip(x)
        )


def windows(z, ids):
    # Each trailing window belongs to one vehicle generation.
    a = z.unfold(0, 8, 1).transpose(-1, -2)
    valid = ids.unfold(0, 8, 1) == ids[7:, :, None]
    return a * valid[..., None]


def conflict(target, near):
    same = target[:, :, None] == target[:, None, :]
    lane = target // 2
    valid = (target[:, :, None] >= 0) & (target[:, None, :] >= 0)
    adj = near & valid & (same | (lane[:, :, None] == lane[:, None, :]))
    return adj | torch.eye(target.size(1), device=target.device, dtype=torch.bool)


class IVDSF(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        n, m = c.n, c.m
        h, s, g, actor, critic = (
            (32, 8, 8, [64, 32, 16], [96, 48, 24])
            if c.small
            else (256, 128, 64, [512, 256, 128], [1024, 512, 256])
        )
        self.ste = c.mode not in ("no_ste", "mappo", "mappo_dpm")
        self.dpm = c.mode not in ("no_dpm", "mappo")
        self.cag = c.mode not in ("no_cag", "mappo", "mappo_dpm")
        self.g = g
        if self.ste:
            self.spatial = GAT(F, 4, s)
            self.lstm = nn.LSTM(4 * s, h, 2, batch_first=True)
        else:
            self.flat = mlp(F, h, h)
        if self.dpm:
            self.context = nn.Linear(3, h)
            self.pos = nn.Parameter(torch.randn(8, h) * 0.02)
            layer = nn.TransformerEncoderLayer(h, 4, 2 * h, dropout=0, batch_first=True)
            self.transformer = nn.TransformerEncoder(
                layer, 2, enable_nested_tensor=False
            )
            self.predict = nn.Sequential(nn.Linear(h, 5), nn.Softplus())
        if self.cag:
            self.intent = mlp(h + 5 * n, h, n)
            self.messages = GAT(h, 2, g)
        width = h + 2 * g + 5 * n
        self.vehicle = mlp(width, *actor, n + 1)
        self.dock = mlp(width, *actor, 4)
        self.critic = mlp((n + m) * F, *critic, 1)

    def encode(self, b):
        x = b["x"]
        if self.ste:
            z = self.spatial(x, b["near"], b["edges"])
            seq = windows(z, b["ids"])
            out = self.lstm(seq.flatten(0, 1))[0][:, -1].reshape(*seq.shape[:2], -1)
        else:
            out = self.flat(x[7:])
        return out * (b["ids"][7:] != 0)[..., None]

    def forecast(self, b, z):
        m, n = self.c.m, self.c.n
        if not self.dpm:
            return z.new_zeros(len(z) - 7, n, 5)
        zones = z[:, m:] + self.context(b["x"][7:, m:, -3:])
        seq = zones.unfold(0, 8, 1).transpose(-1, -2).flatten(0, 1) + self.pos
        mask = torch.ones(8, 8, device=z.device, dtype=torch.bool).triu(1)
        return self.predict(self.transformer(seq, mask=mask)[:, -1]).reshape(-1, n, 5)

    def forward(self, b, value=True):
        m, n = self.c.m, self.c.n
        history = self.encode(b)
        pred = self.forecast(b, history)
        z = history[7:]
        near = b["near"][14:]
        vm = b["vm"][14:]
        local = (near[:, :, m:, None] * pred[:, None]).flatten(2)
        if self.cag:
            logits = self.intent(torch.cat([z[:, :m], local[:, :m]], -1))
            proposal = logits.masked_fill(~vm[:, :, 1:], -1e9).argmax(-1)
            proposal = torch.where(vm[:, :, 1:].any(-1), proposal, b["target"][14:])
            target = torch.cat(
                [proposal, torch.arange(n, device=z.device).expand(len(z), -1)], 1
            )
            adj = conflict(target, near)
            if self.c.mode == "no_comm":
                adj = adj & torch.eye(m + n, device=z.device, dtype=torch.bool)
            msg = self.messages(z, adj)
        else:
            msg = z.new_zeros(*z.shape[:2], 2 * self.g)
        fused = torch.cat([z, msg, local], -1)
        v = self.vehicle(fused[:, :m])
        # Shared preference residual gives the discrete intent head a gradient.
        if self.cag:
            v = v + nn.functional.pad(logits, (1, 0))
        d = self.dock(fused[:, m:])
        V = self.critic(b["x"][14:].flatten(1)).squeeze(-1) if value else None
        return (
            Categorical(logits=v.masked_fill(~vm, -1e9)),
            Categorical(logits=d.masked_fill(~b["dm"][14:], -1e9)),
            V,
            pred,
        )
