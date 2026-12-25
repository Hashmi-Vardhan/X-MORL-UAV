"""Export any stored primary city trace as CSV, JSON or an offline replay."""

import argparse
import json

import numpy as np

from .analysis import trace
from .evaluate import save_csv
from .learn import RESULTS, ROOT
from .world import GROUPS, OBJECTIVES, norm, scene

MEDIA = ROOT / "media"


def record(seed, sid):
    sc = scene(sid)
    t = trace(seed, sid)
    points = []
    for i in range(len(t["step"])):
        point = {k: np.round(v[i].astype(float), 5).tolist() for k, v in t.items()}

        def lead(key, step=i):
            return GROUPS[int(t[key][step].argmax())]

        winner = OBJECTIVES[t["weight"][i].argmax()]
        cause = (
            ("Safety hold" if norm(t["vel"][i]) < 1e-5 else "Safety backup")
            if point["shield"]
            else "Policy accepted"
        )
        point["explanation"] = (
            f"{cause}. {lead('gate')} has the largest gate. {lead('shap')} leads the residual attribution. {winner} has the largest reward weight."
        )
        points.append(point)
    return {
        "seed": seed,
        "sid": sid,
        "boxes": sc.boxes.round(6).tolist(),
        "route": sc.route.tolist(),
        "points": points,
        "success": bool(norm(t["end"][-1] - sc.route[-1]) < 1.65),
    }


def write_csv(log):
    rows = []
    for pt in log["points"]:
        row = {}
        for k, v in pt.items():
            if isinstance(v, list):
                names = (
                    (OBJECTIVES if k in ("objective", "weight") else GROUPS)
                    if len(v) == 5
                    else "xyz"
                )
                for name, value in zip(names, v):
                    row[k + "_" + name] = value
            else:
                row[k] = v
        rows.append(row)
    save_csv(RESULTS / f"flight-{log['sid']}-{log['seed']}.csv", rows)


def export(runs):
    logs = [record(seed, sid) for seed, sid in runs]
    for log in logs:
        write_csv(log)
    template = (ROOT / "xmorl" / "viewer.html").read_text()
    (MEDIA / "Flight-Lab.html").write_text(
        template.replace("/*LOGS*/[]", json.dumps(logs, separators=(",", ":")))
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--scene", type=int)
    p.add_argument("--seed", default=11, type=int)
    a = p.parse_args()
    if a.scene:
        write_csv(record(a.seed, a.scene))
    else:
        export([(11, 20166), (47, 20166), (11, 20171), (47, 20113), (29, 20001)])
