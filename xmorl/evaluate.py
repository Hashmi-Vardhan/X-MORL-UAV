"""Deterministic paired evaluation, all trials including failures."""

import argparse
import csv
import time

import numpy as np
import torch

from .audit import interventions, sat_contacts
from .learn import RESULTS, SEEDS, VARIANTS, Actor, Instruments, tensor
from .world import DT, LIMITS, RADIUS, Fleet, norm, scene

SUITES = {
    "grid": range(10000, 10100),
    "city": range(20000, 20200),
    "storm": range(30000, 30100),
}
METHODS = VARIANTS + ["open", "tracker", "apf"]


def slices(names):
    return [(n, 1) if isinstance(n, str) else n for n in names]


FIELDS = slices(
    [
        "step",
        ("p", 3),
        ("end", 3),
        ("wind", 3),
        "clear",
        "link",
        "tke",
        "yaw",
        ("gate", 5),
        ("weight", 5),
        ("objective", 5),
        ("proposal", 3),
        ("executed", 3),
        ("vel", 3),
        "rate",
        "energy",
        "shield",
        "error",
        "reward",
        ("shap", 5),
        ("post", 5),
        ("drop", 5),
        ("grad", 5),
        "flip",
    ]
)


def unpack(values):
    return {
        name: arr if n > 1 else arr[..., 0]
        for (name, n), arr in zip(
            FIELDS, np.split(values, np.cumsum([n for _, n in FIELDS])[:-1], axis=-1)
        )
    }


def rollout(scenes, method, seed, sensors, audit=False):
    f = Fleet(scenes, shield=method != "open")
    pi = (
        Actor.load("xmorl" if method == "open" else method, seed)
        if method not in ("tracker", "apf")
        else None
    )
    summed = np.zeros((f.n, 13))
    minimum = np.full(f.n, np.inf)
    trace = []
    while not f.done.all():
        x = f.sense(sensors.encode)
        weights = sensors.weights(f.obs)
        with torch.no_grad():
            if pi:
                mu, g = pi(tensor(x))
                action = mu.tanh().numpy()
                g = g.numpy()
            else:
                action = np.zeros((len(x), 4))
                g = np.zeros((len(x), 5))
        if audit:
            extra = interventions(pi, x, f)
        p = f.p.copy()
        d = f.advance(
            action, weights, method in ("single", "ppo", "sac"), method == "apf"
        )
        active = d["active"]
        # Cross-check the slab routine via the independent separating-axis formulation.
        contact = (
            sat_contacts(p, f.p, f.box, RADIUS)
            | (f.p < LIMITS[0]).any(1)
            | (f.p > LIMITS[1]).any(1)
        )
        assert np.array_equal(contact & active, d["collision"])
        minimum = np.minimum(minimum, np.where(active, f.clear, np.inf))
        summed += active[:, None] * np.column_stack(
            [
                active,
                d["success"],
                d["collision"],
                d["battery"],
                d["shield"],
                norm(f.p - p),
                d["error"],
                norm(f.acc),
                f.link,
                f.tke,
                d["reward"],
                np.maximum(f.v[:, 2], 0) * DT,
                extra[-1] if audit else np.zeros(f.n),
            ]
        )
        if audit:
            row = np.column_stack(
                [
                    np.full(f.n, f.step - 1),
                    p,
                    f.p,
                    f.wind,
                    f.clear,
                    f.link,
                    f.tke,
                    f.yaw,
                    g,
                    weights,
                    d["objectives"],
                    d["proposed"],
                    d["cmd"],
                    f.v,
                    d["rate"],
                    f.energy,
                    d["shield"],
                    d["error"],
                    d["reward"],
                    *extra,
                ]
            )
            row[~active] = np.nan
            trace.append(row)
    rows = []
    for i, (
        steps,
        win,
        hit,
        flat,
        shields,
        path,
        err,
        acc,
        link,
        tke,
        ret,
        up,
        flip,
    ) in enumerate(summed):
        rows.append(
            {
                "method": method,
                "seed": seed,
                "scene": scenes[i].seed,
                "steps": int(steps),
                "success": int(win),
                "collision": int(hit),
                "battery": int(flat),
                "timeout": int(1 - win - hit - flat),
                "overrides": int(shields),
                "length_m": path,
                "seconds": steps * DT,
                "energy": f.energy[i],
                "track_m": err / steps,
                "acceleration": acc / steps,
                "coverage": link / steps,
                "tke": tke / steps,
                "min_sample_m": minimum[i],
                "utility": ret,
                "climb_m": up,
                "flip_mps": flip / steps if audit else None,
                "attempts": scenes[i].attempts,
            }
        )
    if audit:
        arr = np.stack(trace, axis=1)
        valid = np.isfinite(arr[:, :, 0])
        return rows, arr[valid]
    return rows, None


def save_csv(path, rows):
    with open(path, "w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main(domain):
    t = time.time()
    sensors = Instruments.load()
    scenes = [scene(i, domain) for i in SUITES[domain]]
    out = []
    for method in METHODS:
        for seed in SEEDS if method not in ("apf", "tracker") else [0]:
            audit = domain == "city" and method in ("xmorl", "raw")
            rows, arr = rollout(scenes, method, seed, sensors, audit)
            if audit and method == "xmorl":
                np.savez_compressed(
                    RESULTS / f"traces-{seed}.npz",
                    data=arr.astype("f4"),
                    steps=[r["steps"] for r in rows],
                )
            out += rows
            print(
                domain,
                method,
                seed,
                round(time.time() - t, 2),
                np.mean([r["success"] for r in rows]),
                np.mean([r["energy"] for r in rows]),
                flush=True,
            )
    save_csv(RESULTS / f"{domain}.csv", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("domain", choices=SUITES)
    main(p.parse_args().domain)
