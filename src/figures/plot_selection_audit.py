"""Plot risk at the same coverage for pooled and family-matched ranks."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def plot_panel(ax, summary, title):
    for key, label, color, marker in (
        ("pooled_loss_rank", "Pooled rank", "#255b8a", "o"),
        ("matched_loss_rank", "Within-family rank", "#a6482b", "s"),
    ):
        cells = summary["by_reference"][key]["nonpositive_gain_rate_at_matched_coverage"]
        ax.plot([float(rate) for rate in cells], list(cells.values()),
                label=label, color=color, marker=marker, linewidth=1.8)
    ax.set_title(title, loc="left", fontsize=11)
    ax.set(xlim=(0.2, 0.95), ylim=(0, 0.56), xlabel="Share of selections retained")
    ax.set_xticks([0.25, 0.5, 0.75, 0.9])
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e2e5e9", linewidth=0.7)
    ax.set_axisbelow(True)


def plot_selection_audit(tabrepo_summary: Path, m4_summary: Path, output: Path) -> None:
    tabrepo = json.loads(tabrepo_summary.read_text(encoding="utf-8"))
    m4 = json.loads(m4_summary.read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.75), sharey=True, layout="constrained")
    plot_panel(axes[0], tabrepo["natural"], "TabRepo · same test split")
    plot_panel(axes[1], m4["same_horizon"], "M4 · same test horizon")
    plot_panel(axes[2], m4["next_horizon"], "M4 · next test horizon")
    axes[0].set_ylabel("Retained selections with no gain over default")
    axes[0].legend(loc="upper left", frameon=False, fontsize=9)
    try:
        fig.savefig(output, dpi=180)
    finally:
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tabrepo", type=Path, required=True)
    parser.add_argument("--m4", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plot_selection_audit(args.tabrepo, args.m4, args.output)


if __name__ == "__main__":
    main()
