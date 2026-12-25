"""Aggregate by scene before resampling to preserve pairing across seeds."""

import json
import platform
import time

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from .audit import dtw
from .evaluate import SUITES, rollout, save_csv, unpack
from .learn import RESULTS, SEEDS, Actor, Instruments, tensor
from .world import Fleet, norm, scene


def trace(seed, sid):
    with np.load(RESULTS / f"traces-{seed}.npz") as z:
        offsets = np.r_[0, z["steps"].cumsum()]
        i = SUITES["city"].index(sid)
        return unpack(z["data"][offsets[i] : offsets[i + 1]])


def alignment():
    rows = []
    for seed in SEEDS:
        with np.load(RESULTS / f"traces-{seed}.npz") as z:
            runs = np.split(z["data"], z["steps"].cumsum()[:-1])
        for sid, run in zip(SUITES["city"], runs, strict=True):
            x = unpack(run)
            g = x["gate"]
            data = {"scene": sid, "seed": seed, "steps": len(g)}
            for k, measure, name in [
                (2, -x["clear"], "obstacle"),
                (3, norm(x["wind"]), "wind"),
            ]:
                a = g[:, k]
                data[name + "_rho"] = spearmanr(a, measure).statistic
                data[name + "_dtw"] = dtw(a, measure)
                data[name + "_shift"] = dtw(np.roll(a, len(a) // 2), measure)
            for a, b in [
                ("gate", "shap"),
                ("grad", "shap"),
                ("gate", "drop"),
                ("shap", "drop"),
                ("gate", "post"),
                ("shap", "post"),
            ]:
                valid = np.max(x[b], 1) > 1e-7
                data[a + "_" + b] = (
                    np.argmax(x[a][valid], 1) == np.argmax(x[b][valid], 1)
                ).mean()
            data["post_zero"] = int((x["post"].max(1) <= 1e-7).sum())
            rows.append(data)
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "alignment.csv", index=False)
    return df


def ci(values):
    v = np.array(values, dtype=float)
    means = np.random.default_rng(573).choice(v, (10000, len(v))).mean(1)
    return [v.mean(), *np.quantile(means, [0.025, 0.975])]


def matched():
    scenes = [scene(i, "matched") for i in SUITES["city"]]
    m = Instruments.load()
    data = []
    for kind in ("xmorl", "raw"):
        for seed in SEEDS:
            data += rollout(scenes, kind, seed, m)[0]
    save_csv(RESULTS / "matched.csv", data)


def summarize():
    reports = []
    results = {}
    for domain in SUITES:
        df = pd.read_csv(RESULTS / (domain + ".csv"))
        report = (
            df.groupby("method").mean(numeric_only=True).drop(columns=["scene", "seed"])
        )
        report.insert(0, "domain", domain)
        report["trials"] = df.groupby("method").size()
        report["wins"] = df.groupby("method")["success"].sum()
        reports.append(report)
        paired = df.pivot_table(index="scene", columns="method", values="success")
        results[domain] = {k: ci(paired.xmorl - paired[k]) for k in paired}
        results[domain]["xmorl"] = ci(paired.xmorl)
    report = pd.concat(reports)
    report.to_csv(RESULTS / "summary.csv")
    alignment_df = alignment()
    avg = alignment_df.groupby("scene").mean()
    results["explanation"] = {k: ci(avg[k]) for k in avg if k not in ("seed", "steps")}
    for name in ["wind", "obstacle"]:
        results["explanation"][name + "_paired_dtw"] = ci(
            avg[name + "_dtw"] - avg[name + "_shift"]
        )
    with open(RESULTS / "intervals.json", "w") as fp:
        json.dump(results, fp, indent=2)
    print(json.dumps(results, indent=1))
    print("Traced steps", alignment_df.steps.sum())
    matched()
    a = pd.read_csv(RESULTS / "matched.csv")
    b = pd.read_csv(RESULTS / "city.csv")
    for name in ["xmorl", "raw"]:
        r = a[a.method == name].reset_index(drop=True)
        t = b[b.method == name].reset_index(drop=True)
        print(
            name,
            r.success.mean(),
            t.success.mean(),
            "max energy change",
            (r.energy - t.energy).abs().max(),
        )


@torch.inference_mode()
def latency():
    f = Fleet([scene(1900, "grid")])
    m = Instruments.load()
    x = tensor(f.sense(m.encode))
    stats = {
        "cpu": platform.machine(),
        "torch": torch.__version__,
        "threads": torch.get_num_threads(),
    }
    for kind in ["xmorl", "uniform"]:
        pi = Actor.load(kind, 11)
        for _ in range(200):
            pi(x)
        ts = []
        for _ in range(2000):
            t = time.perf_counter_ns()
            pi(x)
            ts.append((time.perf_counter_ns() - t) * 1e-6)
        stats[kind + "_ms_p50_p95"] = np.percentile(ts, [50, 95]).tolist()
    stats["gate_median_delta_ms"] = (
        stats["xmorl_ms_p50_p95"][0] - stats["uniform_ms_p50_p95"][0]
    )
    with open(RESULTS / "latency.json", "w") as fp:
        json.dump(stats, fp, indent=2)
    print(stats)


if __name__ == "__main__":
    summarize()
    latency()
