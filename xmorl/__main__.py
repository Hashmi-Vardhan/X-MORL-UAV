"""A new deterministic simulated mission with an optional on-disk decision log."""

import argparse
from pathlib import Path

from .evaluate import rollout, save_csv, unpack
from .learn import SEEDS, Instruments
from .world import GROUPS, OBJECTIVES, norm, scene


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, choices=SEEDS, default=11)
    ap.add_argument("--map", type=int, default=20166)
    ap.add_argument(
        "--domain", choices=["grid", "city", "storm", "matched"], default="city"
    )
    ap.add_argument(
        "--csv", type=Path, help="Store one row per decision, with all factors"
    )
    args = ap.parse_args()
    s = scene(args.map, args.domain)
    rows, steps = rollout([s], "xmorl", args.seed, Instruments.load(), audit=True)
    x = unpack(steps)
    log = []
    print(f"X-MORL | {args.domain} {args.map} | seed {args.seed}")
    print("   time   wind  range    top gate     top impact      objective     guard")
    for i in range(len(steps)):
        status = (
            ("hold" if norm(x["vel"][i]) < 1e-6 else "backup")
            if x["shield"][i]
            else "pass"
        )
        gate = GROUPS[x["gate"][i].argmax()]
        impact = GROUPS[x["shap"][i].argmax()]
        target = OBJECTIVES[x["weight"][i].argmax()]
        print(
            f"{i / 2:6.1f}s {norm(x['wind'][i]):5.2f} {x['clear'][i]:6.2f}    {gate:12} {impact:15} {target:13} {status}"
        )
        row = {
            "guard_mode": status,
            "lead_gate": gate,
            "lead_impact": impact,
            "lead_weight": target,
        }
        for k, v in x.items():
            if v.ndim == 1:
                row[k] = v[i]
            else:
                groups = (
                    "xyz"
                    if v.shape[1] == 3
                    else (OBJECTIVES if k in ("weight", "objective") else GROUPS)
                )
                row.update(
                    {
                        k + "_" + name: value
                        for name, value in zip(groups, v[i], strict=True)
                    }
                )
        log.append(row)
    result = rows[0]
    reason = next(
        k for k in ["success", "timeout", "battery", "collision"] if result[k]
    )
    print(
        f"{reason.upper()} | {result['length_m']:.1f} m | {result['seconds']:.1f} s | {result['overrides']} overrides"
    )
    if args.csv:
        save_csv(args.csv, log)


if __name__ == "__main__":
    main()
