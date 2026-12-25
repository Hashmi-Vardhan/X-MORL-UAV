"""Batched urban testbed. Distances are metres. z points up, yaw is in radians."""

from dataclasses import dataclass
from heapq import heappop, heappush

import numpy as np

DT, HORIZON, RADIUS, CAPACITY = 0.5, 78, 0.75, 52.0
GROUPS = ["Route", "Motion", "Obstacles", "Wind", "Link"]
OBJECTIVES = ["Progress", "Clearance", "Energy", "Stability", "Coverage"]
LIMITS = np.array([[-6, -38, 1], [102, 38, 35]])
norm = lambda x: np.linalg.norm(x, axis=-1)


def unit(x):
    return x / np.maximum(norm(x)[..., None], 1e-8)


def contacts(p, q, boxes, margin=RADIUS):
    """Closed segment vs closed inflated AABBs. Broadcast over leading dimensions."""
    delta = (q - p)[..., None, :]
    lo, hi = (
        boxes[..., :3] - margin - p[..., None, :],
        boxes[..., 3:] + margin - p[..., None, :],
    )
    parallel = delta == 0
    inv = 1 / np.where(parallel, 1.0, delta)
    a, b = lo * inv, hi * inv
    first = np.where(parallel, -np.inf, np.minimum(a, b)).max(-1)
    last = np.where(parallel, np.inf, np.maximum(a, b)).min(-1)
    return (
        ~(parallel & ((lo > 0) | (hi < 0))).any(-1)
        & (np.maximum(0, first) <= np.minimum(1, last))
    ).any(-1)


def unsafe(start, end, boxes):
    return (
        contacts(start, end, boxes)
        | (end < LIMITS[0]).any(1)
        | (end > LIMITS[1]).any(1)
        | ~np.isfinite(end).all(1)
    )


def plan(boxes, start, goal, city):
    """A* on an x-monotone layered visibility graph, with a Euclidean lower bound."""
    levels = [6, 12, 18, 24, 30, 34] if city else [start[2]]
    grid = [
        np.array([16 * i, y, z], float)
        for i in range(1, 6)
        for y in range(-28, 29, 7)
        for z in levels
    ]
    layers = [start[None]] + list(np.array(grid).reshape(5, -1, 3)) + [goal[None]]
    costs = {(0, 0): 0.0}
    search = [(0.0, 0.0, 0, 0, [])]
    while search:
        _, g, i, j, hist = heappop(search)
        if g > costs[i, j]:
            continue
        p = layers[i][j]
        if i == 6:
            return np.array(hist + [p])
        nxt = layers[i + 1]
        d = norm(nxt - p)
        new_g = g + d
        eligible = np.array(
            [v < costs.get((i + 1, k), np.inf) for k, v in enumerate(new_g)]
        )
        ids = np.flatnonzero(eligible)
        if len(ids) == 0:
            continue
        clear = ~contacts(p, nxt[ids], boxes[i * 4 : (i + 1) * 4], 2.15)
        for k in ids[clear]:
            costs[i + 1, k] = new_g[k]
            heappush(
                search,
                (new_g[k] + norm(goal - nxt[k]), new_g[k], i + 1, int(k), hist + [p]),
            )
    raise RuntimeError("No visible path")


@dataclass
class Scene:
    seed: int
    route: np.ndarray
    boxes: np.ndarray
    phases: np.ndarray
    peak: float
    tint: float
    attempts: int


def scene(seed, domain="city"):
    rng = np.random.default_rng(seed)
    city = domain in ("city", "storm", "matched")
    for attempt in range(1, 101):
        x = np.repeat(np.arange(8, 96, 16), 4)
        y = np.tile([-21.0, -7.0, 7.0, 21.0], 6)
        span = rng.uniform(3.0, 4.8, (2, 24)) if city else np.full((2, 24), 3.5)
        if city:
            # Displace whole rows, then individual buildings. The end rows leave the pads open.
            y += np.repeat([0, *rng.uniform(-6, 6, 4), 0], 4) + rng.uniform(
                -0.9, 0.9, 24
            )
            x = x + rng.uniform(-1.0, 1.0, 24)
        h = (
            rng.uniform(4, 29, 24)
            if city
            else rng.choice([0.1, 20.0], 24, p=[0.42, 0.58])
        )
        boxes = np.stack(
            [x - span[0], y - span[1], x * 0, x + span[0], y + span[1], h], 1
        )
        z = rng.choice([6.0, 12.0])
        start = np.array([0, rng.choice([-14, 0, 14]), z])
        goal = np.array(
            [96, rng.choice([-14, 0, 14]), rng.choice([6, 12, 18]) if city else z]
        )
        try:
            route = plan(boxes, start, goal, city)
        except RuntimeError:
            continue
        peak = rng.uniform(5, 8) if city else rng.uniform(1, 4)
        if domain == "storm":
            peak *= 1.75
        return Scene(
            seed,
            route,
            boxes,
            rng.uniform(0, 6.28, 5),
            peak,
            -1.0 if domain in ("city", "storm") else 1.0,
            attempt,
        )
    raise ValueError(seed)


def ranges(p, boxes):
    """Analytic 4 x 8 depth sweep, limited to 20 m. Use nearest boxes to reduce CPU cost."""
    rel = boxes[:, :, :3] - p[:, None]
    far = boxes[:, :, 3:] - p[:, None]
    out = np.full((len(p), 32), 20.0)
    for k, d in enumerate(RAYS):
        a, b = rel / d, far / d
        enter = np.minimum(a, b).max(-1)
        leave = np.maximum(a, b).min(-1)
        out[:, k] = np.minimum(
            20, np.where((enter > 0) & (enter <= leave), enter, 20).min(1)
        )
    return 1 - out / 20


RAYS = unit(
    np.array(
        [
            [1.0, y, z]
            for z in [-0.65, -0.15, 0.15, 0.65]
            for y in np.linspace(-1.4, 1.4, 8)
        ]
    )
)


def local(route, x):
    t = np.clip(x / 16, 0, 6)
    i = np.minimum(5, t.astype(int))
    r = np.arange(len(x))
    return route[r, i] + (t - i)[:, None] * (route[r, i + 1] - route[r, i])


def stress(obs):
    """Operator-specified supervision signals. No access to appearance."""
    return np.stack(
        [
            0.55 + 0.4 * obs[:, 0, 3],
            np.clip(norm(obs[:, 1, 3:6]), 0, 1),
            obs[:, 2, 3],
            obs[:, 3, 3],
            1 - obs[:, 4, 0],
        ],
        1,
    )


def select_mask(a, b, tolerance=1e-6):
    """Remove features changed by a paired appearance-only intervention."""
    return (np.max(np.abs(a - b), axis=0) < tolerance).astype(np.float32)


class Fleet:
    def __init__(self, scenes, wind_scale=1.0, shield=True):
        self.n = len(scenes)
        self.box = np.stack([s.boxes for s in scenes])
        self.route = np.stack([s.route for s in scenes])
        self.phase = np.stack([s.phases for s in scenes])
        self.peak = wind_scale * np.array([s.peak for s in scenes])
        self.tint = np.array([s.tint for s in scenes])
        self.shield = shield
        self.p = self.route[:, 0].copy()
        self.v = np.zeros_like(self.p)
        self.acc = np.zeros_like(self.p)
        self.yaw = np.zeros(self.n)
        self.energy = np.zeros(self.n)
        self.done = np.zeros(self.n, bool)
        self.step = 0
        self.goal = self.route[:, -1]
        self.ids = np.arange(self.n)
        self.history = None

    def sense(self, encoder=None):
        p = self.p
        t = self.step * DT
        a, b, c, d, e = self.phase.T
        x, y, z = p.T
        gust = np.stack(
            [
                0.54 * np.sin(0.17 * x + 0.74 * t + a),
                0.78 * np.sin(0.12 * x + 0.41 * t + b) + 0.41 * np.cos(1.7 * t + c),
                0.28 * np.cos(0.41 * y + 0.65 * t + d),
            ],
            1,
        )
        self.wind = self.peak[:, None] * gust / np.maximum(norm(gust)[:, None], 1)
        self.tke = 0.5 * norm(self.wind) ** 2
        self.link = np.clip(
            0.78
            + 0.18 * np.sin(x / 9 + e)
            - 0.43 * np.exp(-((y - 7 * np.sin(x / 12)) ** 2) / 68)
            + z / 100,
            0,
            1,
        )
        closest = p[:, None] - np.clip(
            p[:, None], self.box[:, :, :3], self.box[:, :, 3:]
        )
        sep = norm(closest)
        near = sep.argmin(1)
        self.clear = sep[self.ids, near]
        self.away = unit(closest[self.ids, near])
        self.error = local(self.route, x) - p
        look = local(self.route, x + 3.5) - p
        self.ref = unit(look) * np.minimum(4.3, 1.55 * norm(look))[:, None]
        self.turn = np.arctan2(self.ref[:, 1], self.ref[:, 0]) - self.yaw
        self.turn = np.arctan2(np.sin(self.turn), np.cos(self.turn))
        obs = np.zeros((self.n, 5, 8), np.float32)
        obs[:, 0, :3] = self.ref / 4.3
        obs[:, 0, 3] = norm(self.goal - p) / 100
        obs[:, 0, 4:7] = np.clip(self.error / 4, -1, 1)
        obs[:, 0, 7] = self.turn / np.pi
        obs[:, 1, :3] = self.v / 6
        obs[:, 1, 3:6] = np.clip(self.acc / 5, -1, 1)
        obs[:, 1, 6] = 1 - self.energy / CAPACITY
        obs[:, 1, 7] = z / 35
        obs[:, 2, :3] = self.away
        obs[:, 2, 3] = np.exp(-self.clear / 4)
        # The depth camera culls all but six nearest boxes.
        ids = np.argpartition(sep, 5, axis=1)[:, :6]
        self.depth = ranges(p, self.box[self.ids[:, None], ids])
        if encoder is not None:
            obs[:, 2, 4:] = encoder(self.depth)
        obs[:, 3, :3] = self.wind / 6
        obs[:, 3, 3] = norm(self.wind) / 8
        obs[:, 3, 4] = self.tke / 32
        obs[:, 4, 0] = self.link
        obs[:, 4, 1:4] = (self.goal - p) / 100
        # Three synthetic sky-colour channels encode a shortcut correlated with wind.
        obs[:, 4, 4:7] = self.tint[:, None] * self.wind / 3
        self.obs = obs
        self.history = (
            np.stack([obs] * 3, 1)
            if self.history is None
            else np.concatenate([self.history[:, 1:], obs[:, None]], 1)
        )
        return self.history.copy()

    def advance(self, action, weights, single=False, apf=False):
        """Return unscaled objective vector and scalar reward. Absorb terminated rows."""
        active = ~self.done
        ref = self.ref
        if apf:
            ref = (
                4.3 * unit(self.goal - self.p)
                + self.away * np.clip(6 - self.clear, 0, 6)[:, None] * 1.8
            )
        cmd = ref + action[:, :3] * 2.4
        rate = np.clip(1.6 * self.turn + 0.7 * action[:, 3], -2, 2)
        v = 0.22 * self.v + 0.78 * (cmd + 0.43 * self.wind)
        end = self.p + DT * v
        risk = unsafe(self.p, end, self.box)
        override = risk & active & self.shield
        if override.any():
            # Ideal emergency mode with perfect disturbance rejection, else hold.
            safe_end = self.p + DT * self.ref
            hold = unsafe(self.p, safe_end, self.box)
            v[override] = self.ref[override]
            v[override & hold] = 0.0
            cmd[override] = ((v - 0.22 * self.v) / 0.78 - 0.43 * self.wind)[override]
        collision = risk & active & ~override
        v[~active] = 0
        acc = (v - self.v) / DT
        new = self.p + DT * v
        progress = norm(self.goal - self.p) - norm(self.goal - new)
        distance = norm(new - self.goal)
        used = (
            DT
            * (
                0.59
                + 0.029 * norm(cmd) ** 2
                + 0.012 * norm(acc) ** 2
                + 0.1 * np.maximum(cmd[:, 2], 0)
            )
            * active
        )
        self.energy += used
        flat = (self.energy > CAPACITY) & active
        success = (distance < 1.65) & active & ~(flat | collision)
        self.step += 1
        endflag = success | flat | collision | (self.step >= HORIZON)
        error = norm(local(self.route, new[:, 0]) - new)
        objective = np.stack(
            [
                progress - 0.16 - 0.35 * error + 8 * success - 10 * (collision | flat),
                -np.maximum(0, 2.8 - self.clear) - 3 * override - 12 * collision,
                -used,
                -0.022 * norm(acc) ** 2 - 0.03 * self.tke - 0.05 * np.abs(rate),
                self.link - 1,
            ],
            1,
        )
        rew = (objective * weights).sum(1) if not single else objective[:, 0] * 0.45
        self.done |= endflag
        self.p = new
        self.acc = acc
        self.v = v
        self.yaw += rate * DT * active
        return {
            "reward": rew * active,
            "objectives": objective,
            "active": active,
            "success": success,
            "collision": collision,
            "battery": flat,
            "shield": override,
            "used": used,
            "error": error,
            "cmd": cmd,
            "rate": rate,
            "proposed": ref + 2.4 * action[:, :3],
        }
