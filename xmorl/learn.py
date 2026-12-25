"""Grid-only representation fitting, PPO and off-policy soft actor-critic."""

import argparse
import copy
import csv
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal

from .world import Fleet, scene, select_mask, stress

torch.set_num_threads(1)
ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
VARIANTS = ["xmorl", "uniform", "raw", "single", "ppo", "sac"]
SEEDS = [11, 29, 47]


def tensor(x):
    return torch.as_tensor(x, dtype=torch.float32)


def mlp(n, h, out):
    return nn.Sequential(
        nn.Linear(n, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh(), nn.Linear(h, out)
    )


def operator(s):
    # A specified risk preference is distilled once, then frozen during RL.
    a, b, c, d, e = s.T
    return torch.stack(
        [1.2 + 0.25 * a, 2.8 * c, 0.15 + 0.25 * a, 1.25 * d + 0.35 * b, 1.4 * e], 1
    ).softmax(1)


class Instruments(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = mlp(32, 32, 8)
        self.decoder = mlp(4, 32, 32)
        self.priority = mlp(5, 16, 5)
        self.register_buffer("mask", torch.ones(5, 8))

    @torch.no_grad()
    def encode(self, d):
        return self.encoder(tensor(d))[:, :4].numpy()

    @torch.no_grad()
    def weights(self, obs):
        return self.priority(tensor(stress(obs))).softmax(1).numpy()

    @classmethod
    def load(cls):
        m = cls()
        m.load_state_dict(
            torch.load(MODELS / "instruments.pt", map_location="cpu", weights_only=True)
        )
        return m.eval()


def fit():
    torch.manual_seed(130)
    f = Fleet([scene(i, "grid") for i in range(256)])
    data = []
    states = []
    paired = []
    for i in range(50):
        f.sense()
        data.append(f.depth.copy())
        states.append(f.obs.copy())
        f.tint *= -1
        f.sense()
        paired.append(f.obs.copy())
        f.tint *= -1
        f.advance(np.zeros((f.n, 4)), np.full((f.n, 5), 0.2))
    m = Instruments()
    m.mask.copy_(tensor(select_mask(np.concatenate(states), np.concatenate(paired))))
    x = tensor(np.concatenate(data))
    opt = torch.optim.Adam(m.parameters(), lr=0.003)
    for j in range(1600):
        batch = x[torch.randint(len(x), (256,))]
        mu, lv = m.encoder(batch).chunk(2, 1)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * lv)
        err = (m.decoder(z) - batch).square().mean()
        kld = 0.5 * (lv.exp() + mu.square() - 1 - lv).mean()
        s = torch.rand(256, 5)
        cross = -(operator(s) * m.priority(s).log_softmax(1)).sum(1).mean()
        loss = err + 0.001 * kld + cross
        opt.zero_grad()
        loss.backward()
        opt.step()
    torch.save(m.state_dict(), MODELS / "instruments.pt")
    print(
        "VAE training MSE (sampled z)",
        err.item(),
        "masked entries",
        torch.where(m.mask == 0),
    )


class Actor(nn.Module):
    """Per-group causal attention over the last three frames, then group weights."""

    def __init__(self, kind, mask):
        super().__init__()
        self.kind = kind
        self.gated = kind not in ("uniform", "ppo", "sac")
        self.register_buffer(
            "mask",
            torch.ones_like(mask) if kind in ("raw", "ppo", "sac") else mask.clone(),
        )
        self.embed = nn.Linear(8, 12)
        self.query = nn.Linear(12, 12)
        self.key = nn.Linear(12, 12)
        self.gate = mlp(60, 32, 5)
        self.actor = mlp(60, 64, 4)
        self.actor[-1].weight.data.mul_(0.05)
        self.actor[-1].bias.data.zero_()
        self.logstd = nn.Parameter(torch.full((4,), -0.86))

    def forward(self, x):
        emb = torch.tanh(self.embed(x * self.mask))
        q = self.query(emb[:, -1:])
        scores = (q * self.key(emb)).sum(-1, keepdim=True) / 12**0.5
        h = 0.5 * (emb[:, -1] + (scores.softmax(1) * emb).sum(1))
        g = (
            self.gate(h.flatten(1)).softmax(1)
            if self.gated
            else h.new_full(h.shape[:2], 0.2)
        )
        mu = self.actor((h * g[:, :, None] * 5).flatten(1))
        return mu, g

    def sample(self, x):
        mu, g = self(x)
        dist = Normal(mu, self.logstd.clamp(-2.5, 0).exp())
        z = dist.rsample()
        return z, dist.log_prob(z).sum(1), g

    @classmethod
    def load(cls, kind, seed):
        m = cls(kind, torch.ones(5, 8))
        m.load_state_dict(
            torch.load(
                MODELS / f"{kind}-{seed}.pt", map_location="cpu", weights_only=True
            )
        )
        return m.eval()


def advantages(reward, active, value, discount=0.985, lam=0.95):
    # Only active samples enter the loss. Terminal states do not bootstrap.
    out = torch.zeros_like(value)
    nxt = carry = 0.0
    for i in range(len(value) - 1, -1, -1):
        delta = reward[i] + discount * nxt - value[i]
        carry = (delta + discount * lam * carry) * active[i]
        out[i] = carry
        nxt = active[i] * value[i]
    return out


def train(kind, seed, updates=36, n=96):
    start = time.time()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    sensors = Instruments.load()
    pi = Actor(kind, sensors.mask)
    value = mlp(40, 64, 1)
    opt = torch.optim.Adam(pi.parameters(), lr=0.00085)
    critic = torch.optim.Adam(value.parameters(), lr=0.002)
    bank = [scene(1000 + i, "grid") for i in range(512)]
    history = []
    if kind == "sac":
        soft = Soft(pi)
    for j in range(updates):
        # Increase wind over the first third. No city scenes enter fitting.
        f = Fleet(
            [bank[i] for i in rng.integers(len(bank), size=n)],
            0.2 + 0.8 * min(1, j / 12),
        )
        buf = []
        count = 0
        with torch.no_grad():
            while not f.done.all():
                x = tensor(f.sense(sensors.encode))
                s = tensor(stress(f.obs))
                z, lp, _ = pi.sample(x)
                v = value((x[:, -1] * pi.mask).flatten(1)).squeeze(-1)
                out = f.advance(
                    z.tanh().numpy(),
                    sensors.weights(f.obs),
                    kind in ("single", "ppo", "sac"),
                )
                count += out["success"].sum()
                buf.append(
                    (x, z, lp, v, tensor(out["reward"]), tensor(out["active"]), s)
                )
        X, Z, L, V, R, M, S = [torch.stack(a) for a in zip(*buf)]
        keep = M.bool()
        adv = advantages(R, M, V)[keep]
        ret = adv + V[keep]
        adv = (adv - adv.mean()) / (adv.std() + 1e-6)
        target = (S[keep] * 2.6).softmax(1)
        if kind == "sac":
            soft.update(X, Z, R, keep, opt)
        else:
            x, z, old = X[keep], Z[keep], L[keep]
            for epoch in range(4):
                for ids in torch.randperm(len(x)).split(512):
                    mu, g = pi(x[ids])
                    dist = Normal(mu, pi.logstd.clamp(-2.5, 0).exp())
                    ratio = (dist.log_prob(z[ids]).sum(1) - old[ids]).exp()
                    pg = -torch.minimum(
                        ratio * adv[ids], ratio.clamp(0.8, 1.2) * adv[ids]
                    ).mean()
                    supervised = -(target[ids] * g.log()).sum(1).mean()
                    obj = pg + 0.12 * supervised - 0.001 * dist.entropy().sum(1).mean()
                    opt.zero_grad()
                    obj.backward()
                    nn.utils.clip_grad_norm_(pi.parameters(), 0.6)
                    opt.step()
                    v = value((x[ids, -1] * pi.mask).flatten(1)).squeeze(-1)
                    loss = (v - ret[ids]).square().mean()
                    critic.zero_grad()
                    loss.backward()
                    critic.step()
        history.append(
            {
                "update": j + 1,
                "success": count / n,
                "energy": f.energy.mean(),
                "steps": int(keep.sum()),
                "mean_return": R.sum().item() / n,
            }
        )
        if j % 10 == 0:
            print(kind, seed, j, history[-1], round(time.time() - start, 1), flush=True)
    torch.save(pi.state_dict(), MODELS / f"{kind}-{seed}.pt")
    with open(RESULTS / f"{kind}-{seed}.csv", "w") as csvfile:
        w = csv.DictWriter(csvfile, fieldnames=history[0])
        w.writeheader()
        w.writerows(history)


class Soft:
    """Twin Q networks, replay memory, fixed entropy temperature and Polyak targets."""

    def __init__(self, pi):
        self.pi = pi
        self.q = nn.ModuleList([mlp(124, 96, 1) for _ in range(2)])
        self.t = copy.deepcopy(self.q).requires_grad_(False)
        self.opt = torch.optim.Adam(self.q.parameters(), lr=0.001)
        self.pool = None

    def action(self, x):
        z, lp, _ = self.pi.sample(x)
        a = z.tanh()
        return a, lp - (1 - a * a + 1e-6).log().sum(1)

    def update(self, x, z, r, m, opt):
        new = torch.cat(
            [
                x[m].flatten(1),
                z[m].tanh(),
                r[m][:, None],
                x.roll(-1, 0)[m].flatten(1),
                torch.cat([m[1:], torch.zeros_like(m[:1])])[m][:, None],
            ],
            1,
        )
        self.pool = (new if self.pool is None else torch.cat([self.pool, new]))[-50000:]
        for _ in range(55):
            sample = self.pool[torch.randint(len(self.pool), (256,))]
            sx, a, reward, nx, alive = sample.split([120, 4, 1, 120, 1], 1)
            with torch.no_grad():
                act, log = self.action(nx.view(-1, 3, 5, 8))
                qnext = (
                    torch.cat([q(torch.cat([nx, act], 1)) for q in self.t], 1)
                    .min(1)
                    .values
                )
                y = reward[:, 0] + 0.985 * alive[:, 0] * (qnext - 0.08 * log)
            qloss = sum(
                (q(torch.cat([sx, a], 1))[:, 0] - y).square().mean() for q in self.q
            )
            self.opt.zero_grad()
            qloss.backward()
            self.opt.step()
            act, log = self.action(sx.view(-1, 3, 5, 8))
            q = torch.cat([q(torch.cat([sx, act], 1)) for q in self.q], 1).min(1).values
            loss = (0.08 * log - q).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                for a, b in zip(self.t.parameters(), self.q.parameters()):
                    a.lerp_(b, 0.01)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=VARIANTS + ["fit"])
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--updates", type=int, default=36)
    args = p.parse_args()
    MODELS.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    if args.kind == "fit":
        fit()
    else:
        train(args.kind, args.seed, args.updates)
