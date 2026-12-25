"""Check how Shapley rankings change under a different missing-group reference."""

import numpy as np
import torch

from .audit import COALITIONS, shapley
from .evaluate import SUITES, save_csv
from .learn import RESULTS, SEEDS, Actor, Instruments, tensor
from .world import Fleet, norm, scene


@torch.inference_mode()
def compare():
    sensors = Instruments.load()
    f = Fleet([scene(i, "grid") for i in range(96)])
    bank = []
    while not f.done.all():
        data = f.sense(sensors.encode)
        bank.append(data[~f.done])
        f.advance(np.zeros((f.n, 4)), sensors.weights(f.obs))
    reference = tensor(np.concatenate(bank).mean(0))
    scenes = [scene(i, "city") for i in SUITES["city"]]
    stats = []
    for seed in SEEDS:
        pi = Actor.load("xmorl", seed)
        f = Fleet(scenes)
        records = []
        while not f.done.all():
            x = tensor(f.sense(sensors.encode))
            mu, g = pi(x)
            ranks = []
            for base in [0.0, reference]:
                masked = (
                    base + (x - base)[None] * tensor(COALITIONS)[:, None, None, :, None]
                )
                corr = (
                    2.4
                    * pi(masked.flatten(0, 1))[0]
                    .tanh()
                    .reshape(32, f.n, 4)
                    .numpy()[:, :, :3]
                )
                ranks.append(norm(shapley(corr)).argmax(1))
            action = mu.tanh().numpy()
            active = f.advance(action, sensors.weights(f.obs))["active"]
            records.append(np.column_stack([active, g.numpy().argmax(1), *ranks]))
        for sc, a in zip(scenes, np.stack(records, 1)):
            _, gate, zero, mean = a[a[:, 0] == 1].T
            stats.append(
                {
                    "seed": seed,
                    "scene": sc.seed,
                    "gate_zero": np.mean(gate == zero),
                    "gate_mean": np.mean(gate == mean),
                    "same_leader": np.mean(zero == mean),
                    "wind_zero": np.mean(zero == 3),
                    "route_gate": np.mean(gate == 0),
                }
            )
    save_csv(RESULTS / "sensitivity.csv", stats)
    for k in list(stats[0])[2:]:
        print(k, np.mean([s[k] for s in stats]))


if __name__ == "__main__":
    compare()
