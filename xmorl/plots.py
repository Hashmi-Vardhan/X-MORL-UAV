"""Rebuild publication figures directly from logged trials."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .analysis import trace
from .learn import RESULTS, ROOT, SEEDS

NAVY = "#16354b"
MINT = "#087c72"
GOLD = "#cb6428"
BLUE = "#4972a3"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#aec3c9",
        "axes.labelcolor": NAVY,
        "xtick.color": NAVY,
        "ytick.color": NAVY,
        "text.color": NAVY,
        "ytick.major.size": 0,
        "xtick.major.size": 3,
        "svg.hashsalt": "xmorl",
    }
)


def out(fig, name):
    for ext in ("svg", "png"):
        fig.savefig(
            ROOT / "media" / f"{name}.{ext}",
            dpi=175,
            bbox_inches="tight",
            pad_inches=0.09,
            metadata={"Date": None} if ext == "svg" else {},
        )
    plt.close(fig)


def comparison():
    df = pd.read_csv(RESULTS / "summary.csv")
    order = [
        "xmorl",
        "single",
        "uniform",
        "raw",
        "ppo",
        "sac",
        "open",
        "tracker",
        "apf",
    ]
    labels = [
        "X-MORL",
        "Progress only",
        "Uniform gates",
        "No filter",
        "PPO",
        "SAC",
        "No guard",
        "Tracker",
        "Potential field",
    ]
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.15), sharey=True)
    for ax, domain, title in zip(
        axes,
        ["city", "storm"],
        ["Urban   /   5–8 m/s caps", "Storm   /   8.75–14 m/s caps"],
    ):
        vals = (
            100
            * df[df.domain == domain].set_index("method").loc[order].success.to_numpy()
        )
        y = np.arange(len(vals))
        ax.barh(
            y, vals, color=[MINT] + [BLUE] * 5 + [GOLD] + ["#91a8b5"] * 2, height=0.59
        )
        ax.set_xlim(0, 119)
        ax.set_yticks(y, labels)
        ax.set_xticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])
        ax.axvline(95, color=NAVY, lw=0.8, ls=":")
        ax.set_title(title, loc="left", fontweight="bold", fontsize=11)
        for i, v in enumerate(vals):
            ax.text(v + 1.3, i, f"{v:.1f}", va="center", fontsize=8.8)
    axes[0].invert_yaxis()
    fig.subplots_adjust(wspace=0.1)
    out(fig, "success")


def audit_plot():
    a = trace(11, 20166)
    b = trace(47, 20166)
    t = a["step"] * 0.5
    fig, axes = plt.subplots(3, 1, figsize=(8.4, 4.45), sharex=True)
    for ax in axes:
        ax.grid(axis="y", lw=0.5, color="#d6dfe4")
        ax.axvspan(5, 5.5, color="#ffdfac", alpha=0.85)
        ax.set_axisbelow(True)
        ax.set_xlim(0, 20)
    for i, label, col in [
        (0, "Route", NAVY),
        (3, "Wind", MINT),
        (2, "Obstacles", GOLD),
    ]:
        axes[0].plot(t, 100 * a["gate"][:, i], color=col, label=label, lw=1.75)
        axes[1].plot(t, a["shap"][:, i], color=col, lw=1.6)
    axes[0].legend(
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0, 1.02),
        loc="lower left",
        borderaxespad=0,
    )
    axes[0].text(
        19.95, 62, "Guard intervention at 5.0 s", ha="right", fontsize=9, color=GOLD
    )
    axes[0].set_ylabel("Gate (%)")
    axes[0].set_ylim(0, 59)
    axes[1].set_ylabel("Group impact\n(m/s)")
    for v, col, label in [(a, NAVY, "Seed 11"), (b, GOLD, "Seed 47")]:
        axes[2].plot(v["step"] * 0.5, v["p"][:, 0], color=col, lw=2, label=label)
    axes[2].legend(frameon=False, ncol=2, loc="upper left")
    axes[2].set_ylabel("Eastward\nposition (m)")
    axes[2].set_xlabel("Flight time (s)")
    fig.subplots_adjust(hspace=0.25)
    out(fig, "intervention")


def curves():
    fig, axes = plt.subplots(1, 2, figsize=(8, 2.7))
    for method, col in [("xmorl", MINT), ("uniform", GOLD), ("raw", BLUE)]:
        df = pd.concat([pd.read_csv(RESULTS / f"{method}-{s}.csv") for s in SEEDS])
        for ax, k, title in zip(
            axes, ["mean_return", "energy"], ["Scalar return", "Energy proxy"]
        ):
            mean = df.groupby("update")[k].mean()
            sd = df.groupby("update")[k].std()
            ax.plot(mean.index, mean, color=col, label=method)
            ax.fill_between(mean.index, mean - sd, mean + sd, color=col, alpha=0.12)
            ax.set_title(title, loc="left", fontsize=11, weight="bold")
            ax.set_xlabel("Training update")
            ax.axvline(13, color="#567282", ls=":", lw=0.8)
    axes[0].legend(frameon=False, fontsize=8)
    out(fig, "learning")


if __name__ == "__main__":
    comparison()
    audit_plot()
    curves()
