import argparse
import csv
import gc
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


COLORS = ("#006A8E", "#C25113", "#6247A3")
MARKERS = ("o", "s", "^")
STYLES = ("-", "--", "-.")


def read(root):
    selections = json.loads((root / "decisions.json").read_text())
    runs = {}
    for path in sorted(root.glob("*/metrics.json")):
        if not (path.parent / "status.json").exists():
            continue
        rows = json.loads(path.read_text())
        values = [r for r in rows if r["kind"] == "validation"]
        if any(r["count"] != values[0]["count"] for r in values):
            raise ValueError(path)
        runs[path.parent.name] = values
    return runs, selections


def panel(ax, data, series, title, limit=None, zoom=False, hours=False):
    for i, (key, label) in enumerate(series):
        rows = [r for r in data[key] if (limit is None or r["step"] <= limit)
                and (not zoom or r["step"] > 0)]
        x = [r["seconds"] / 3600 if hours else r["step"] for r in rows]
        ax.plot(x, [r["answer_reward"] for r in rows], STYLES[i], color=COLORS[i],
                marker=MARKERS[i], markersize=4, linewidth=1.8, label=label)
    ax.set_title(title, fontsize=13, loc="left", pad=12, color="#203348", fontweight="bold")
    ax.set_xlabel("Elapsed time (h)" if hours else "GRPO step", fontsize=10)
    if zoom:
        ax.set_ylim(0.55, 0.80)
        ax.set_yticks([0.55, 0.60, 0.65, 0.70, 0.75, 0.80])
    else:
        ax.set_ylim(0, 0.85)
    if limit:
        ax.set_xticks(range(0, limit + 1, 10))
    elif not hours:
        ax.set_xticks([10 if zoom else 0, 50, 100, 150, 200])
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid(axis="y", color="#DEE5EC", linewidth=0.8)
    ax.tick_params(colors="#42566A", length=0, pad=6, labelsize=9)
    ax.spines[["left", "top", "right"]].set_visible(False)
    ax.spines["bottom"].set_color("#C7D2DC")
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.19), frameon=False, ncol=len(series),
              fontsize=9, borderaxespad=0, columnspacing=1.25, handlelength=2.4)


def draw(root, output):
    data, choices = read(root)
    output.mkdir(exist_ok=True, parents=True)
    with (root / "validation.csv").open("w", newline="", encoding="utf-8") as f:
        keys = ["step", "update", "seconds", "count", "answer_reward", "format_reward", "length", "truncated"]
        writer = csv.writer(f)
        writer.writerow(["run", *keys])
        for name, rows in data.items():
            for row in rows:
                writer.writerow([name, *(row[k] for k in keys)])
    lr = choices["lr"]["selected"]
    baseline = choices["baseline"]["selected"]
    on = choices["std"]["selected"]
    best = choices["focus"]["selected"]
    finalists = choices["focus"]["names"]
    clipped = [(on, "On-policy")]
    for name in sorted(finalists):
        cfg = json.loads((root / name / "config.json").read_text())
        clipped.append((name, f"E={cfg['epochs']}, B={cfg['batch']}"))
    panels = {
        "learning": [
            dict(title="09   Learning rate", series=[(k, k[3:]) for k in choices["lr"]["names"]]),
            dict(title="10   Reward baseline", series=[(lr, "Group baseline"), ("no_baseline", "No baseline")],
                 limit=data["no_baseline"][-1]["step"]),
        ],
        "normalization": [
            dict(title="12   Length normalization", series=[(baseline, "Response mean"), ("fixed", "Fixed / 1024")],
                 zoom=True),
            dict(title="13   Group standard deviation", series=[(choices["std"]["names"][0], "Divide by std"),
                 ("centered", "Center only")], zoom=True),
        ],
        "policy": [
            dict(title="15   Reward by rollout step", series=clipped, zoom=True),
            dict(title="15   Reward by elapsed time", series=clipped, zoom=True, hours=True),
        ],
        "ablations": [
            dict(title="15   Importance ratio clipping", series=[(best, "GRPO-Clip"), ("no_clip", "No clipping")],
                 zoom=True),
            dict(title="16   Prompt and grader", series=[(best, "R1-Zero"), ("question_only", "Question only")],
                 limit=data["question_only"][-1]["step"]),
        ],
    }
    for name, settings in panels.items():
        fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.5))
        fig.subplots_adjust(left=0.067, right=0.987, bottom=0.25, top=0.86, wspace=0.19)
        for ax, spec in zip(axes, settings, strict=True):
            panel(ax, data, **spec)
        axes[0].set_ylabel("GSM8K validation accuracy", color="#203348", fontsize=10)
        fig.savefig(output / f"task6_{name}.png", dpi=145, bbox_inches="tight", pad_inches=0.17)
        plt.close(fig)
        del ax, axes, fig
        gc.collect()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("results/task6"))
    parser.add_argument("--figures", type=Path, default=Path("figures"))
    args = parser.parse_args()
    draw(args.root, args.figures)
