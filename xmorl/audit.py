"""A local intervention game. Only input groups of the residual policy vary."""

from math import comb

import numpy as np
import torch

from .learn import tensor
from .world import DT, norm, unsafe

COALITIONS = np.array([[(m >> k) & 1 for k in range(5)] for m in range(32)], np.float32)


def shapley(values):
    # shape = (32, batch, 3). Exact for a single all-zero reference.
    out = []
    for k in range(5):
        ids = np.where(COALITIONS[:, k] == 0)[0]
        out.append(
            sum(
                (values[i + 2**k] - values[i]) / (5 * comb(4, int(COALITIONS[i].sum())))
                for i in ids
            )
        )
    return np.stack(out, 1)


def interventions(pi, x, f):
    with torch.no_grad():
        masked = tensor(x)[None] * tensor(COALITIONS)[:, None, None, :, None]
        mu, _ = pi(masked.flatten(0, 1))
        delta = mu.tanh().numpy().reshape(32, len(x), 4)[:, :, :3] * 2.4
        effect = shapley(delta)
        velocity = 0.22 * f.v + 0.78 * (f.ref + delta + 0.43 * f.wind)
        # Evaluate the emergency selector anew under each masked input.
        end = f.p + DT * velocity
        hazard = unsafe(
            np.broadcast_to(f.p, end.shape).reshape(-1, 3),
            end.reshape(-1, 3),
            np.tile(f.box, (32, 1, 1)),
        ).reshape(32, -1)
        backup = np.where(unsafe(f.p, f.p + DT * f.ref, f.box)[:, None], 0.0, f.ref)
        executed = np.where(hazard[:, :, None], backup, velocity)
        exec_effect = shapley(executed)
        assert np.allclose(effect.sum(1), delta[-1] - delta[0], atol=4e-6)
        assert np.allclose(exec_effect.sum(1), executed[-1] - executed[0], atol=4e-6)
        flipped = x.copy()
        flipped[:, :, 4, 4:7] *= -1
        texture = norm(2.4 * pi(tensor(flipped))[0].tanh().numpy()[:, :3] - delta[-1])
        drop = norm(delta[-1] - delta[[31 - (1 << k) for k in range(5)]]).T
    data = tensor(x).requires_grad_(True)
    z = 2.4 * pi(data)[0][:, :3].tanh()
    grads = torch.stack(
        [torch.autograd.grad(col.sum(), data, retain_graph=True)[0] for col in z.T], -1
    )
    saliency = grads.square().sum((1, 3, 4)).sqrt().numpy()
    return norm(effect), norm(exec_effect), drop, saliency, texture


def dtw(a, b):
    """Absolute-cost DTW, z-normalized signals, divided by longer sequence length."""
    a, b = map(np.asarray, (a, b))
    x, y = [(s - s.mean()) / (s.std() + 1e-9) for s in (a, b)]
    best = np.full((len(x) + 1, len(y) + 1), np.inf)
    best[0, 0] = 0
    for i, u in enumerate(x, 1):
        for j, v in enumerate(y, 1):
            best[i, j] = abs(u - v) + min(
                best[i - 1, j - 1], best[i - 1, j], best[i, j - 1]
            )
    return best[-1, -1] / max(len(x), len(y))


def sat_contacts(p, q, box, radius):
    """Independent separating-axis check for each flying segment and box."""
    center = (box[:, :, :3] + box[:, :, 3:]) / 2
    ext = (box[:, :, 3:] - box[:, :, :3]) / 2 + radius
    m = (p + q)[:, None] / 2 - center
    d = (q - p)[:, None] / 2
    a = np.abs(d)
    cross_bound = (
        ext[:, :, [1, 2, 0]] * a[:, :, [2, 0, 1]]
        + ext[:, :, [2, 0, 1]] * a[:, :, [1, 2, 0]]
    )
    return (
        (np.abs(m) <= ext + a).all(-1) & (np.abs(np.cross(m, d)) <= cross_bound).all(-1)
    ).any(-1)
