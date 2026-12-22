from collections import deque
from copy import deepcopy
import random
import torch
from torch import nn
from model import mlp, F


class DDPG(nn.Module):
    def __init__(self, c):
        super().__init__()
        s = (c.m + c.n) * F
        a = c.m * (c.n + 1)
        self.actor = nn.Sequential(mlp(s, 256, 128, a), nn.Sigmoid())
        self.q = mlp(s + a, 256, 128, 1)
        self.ta, self.tq = deepcopy(self.actor), deepcopy(self.q)
        self.oa = torch.optim.Adam(self.actor.parameters(), lr=0.0003)
        self.oq = torch.optim.Adam(self.q.parameters(), lr=0.0003)
        self.memory = deque(maxlen=50000)
        self.c = c

    @torch.no_grad()
    def act(self, b, train):
        u = self.actor(b["x"].flatten()).view_as(b["vm"])
        if train:
            self.noise = 0.85 * self.noise + 0.2 * torch.randn_like(u)
            u = (u + self.noise).clamp(0, 1)
        return u.masked_fill(~b["vm"], -1).argmax(-1), u * b["vm"]

    def update(self):
        if len(self.memory) < self.c.batch:
            return
        x, m, a, r, y, k, live = [
            torch.stack(t).to(self.c.device)
            for t in zip(*random.sample(self.memory, self.c.batch))
        ]
        with torch.no_grad():
            target = r + 0.99 * live * self.tq(torch.cat([y, self.ta(y) * k], 1))
        loss = (self.q(torch.cat([x, a], 1)) - target).square().mean()
        self.oq.zero_grad()
        loss.backward()
        self.oq.step()
        self.oa.zero_grad()
        (-self.q(torch.cat([x, self.actor(x) * m], 1)).mean()).backward()
        self.oa.step()
        with torch.no_grad():
            for net, ref in [(self.actor, self.ta), (self.q, self.tq)]:
                for p, t in zip(net.parameters(), ref.parameters()):
                    t.lerp_(p, 0.005)
