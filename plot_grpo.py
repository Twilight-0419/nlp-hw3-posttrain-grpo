import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def plot(metrics, output):
    rows = [json.loads(line) for line in metrics.read_text(encoding="utf-8").splitlines()]
    validation = [r for r in rows if r["kind"] == "validation"]
    if len(validation) < 2:
        raise ValueError("At least two validation checkpoints are required")
    steps = [r["step"] for r in validation]
    if len({r["count"] for r in validation}) != 1 or steps != sorted(set(steps)):
        raise ValueError("Inconsistent validation runs")
    config = json.loads((metrics.parent / "config.json").read_text(encoding="utf-8"))
    title = f"{config['dataset'].upper()} validation   /   {validation[0]['count']:,} problems"
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.1), layout="constrained")
    ceiling = max(0.01, max(r["format_reward"] for r in validation) * 1.23)
    fig.suptitle(title, fontsize=15, fontweight="bold", color="#192f47")
    for ax, field, label, color in zip(
        axes, ["answer_reward", "format_reward"],
        ["Answer reward", "Format reward"], ["#096790", "#b04e18"], strict=True
    ):
        values = [r[field] for r in validation]
        ax.plot(steps, values, color=color, linewidth=2.4, marker="o", markersize=6)
        ax.set_title(label, fontsize=12, color=color, pad=12)
        ax.set_xlabel("GRPO step")
        ax.set_xticks(steps)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
        ax.set_ylim(0, ceiling)
        ax.margins(x=0.12)
        ax.grid(axis="y", color="#dce5ec")
        ax.spines[["left", "right", "top"]].set_visible(False)
        ax.spines["bottom"].set_color("#9baeba")
        ax.tick_params(length=0, pad=7, colors="#354962")
        for step, value in zip(steps, values, strict=True):
            if len(steps) <= 6 or step in (steps[0], steps[-1]):
                dx = -12 if step == steps[0] else 0
                ax.annotate(f"{value:.2%}", (step, value), xytext=(dx, 10),
                            textcoords="offset points", ha="center", fontsize=9, color=color,
                            bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
    output.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics", type=Path, default=Path("results/grpo/metrics.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("figures/grpo.png"))
    args = parser.parse_args()
    plot(args.metrics, args.output)
