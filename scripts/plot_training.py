#!/usr/bin/env python3
"""Plot skrl TensorBoard curves of one or more runs into a report figure.

    ~/IsaacLab/isaaclab.sh -p scripts/plot_training.py logs/skrl/aerostrike_quad250/<run> \
        --output docs/figures/training_curves.png
Several run directories are concatenated in order (a continued run is appended to its parent).
To compare runs, pass labelled series instead (each is its own line, legend plus direct label):

    ... scripts/plot_training.py --series "world-fixed scan=<run6>" \
        --series "corrected scan=<run8a>,<run9>" --num_envs 64 --output docs/figures/training_curves.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator  # noqa: E402

COLORS = ("#257de0", "#f47230")  # validated categorical slots 1-2 (dataviz reference palette)
TEXT = "#333333"
PANELS = (
    ("Reward / Total reward (mean)", "Mean episode return"),
    ("Episode / Total timesteps (mean)", "Mean episode length [steps]"),
    ("Policy / Standard deviation", "Policy action std"),
)


def load(run_dirs: list[Path]) -> dict[str, tuple[list[float], list[float]]]:
    series: dict[str, tuple[list[float], list[float]]] = {tag: ([], []) for tag, _ in PANELS}
    offset = 0
    for run in run_dirs:
        events = sorted(run.glob("events.out.tfevents.*"))
        if not events:
            raise FileNotFoundError(f"no TensorBoard events in {run}")
        accumulator = EventAccumulator(str(events[-1]))
        accumulator.Reload()
        last = 0
        for tag, _ in PANELS:
            if tag not in accumulator.Tags()["scalars"]:
                continue
            for event in accumulator.Scalars(tag):
                series[tag][0].append(event.step + offset)
                series[tag][1].append(event.value)
                last = max(last, event.step)
        offset += last
    return series


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="*")
    parser.add_argument("--series", action="append", default=[], help="LABEL=RUN_DIR[,RUN_DIR...]; repeatable.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num_envs", type=int, default=128, help="Converts trainer steps to transitions.")
    args = parser.parse_args()
    groups: list[tuple[str | None, list[Path]]] = [
        (label, [Path(part) for part in dirs.split(",")])
        for label, dirs in (item.split("=", 1) for item in args.series)
    ] or [(None, args.runs)]
    if len(groups) > len(COLORS):
        parser.error(f"at most {len(COLORS)} labelled series")
    fig, axes = plt.subplots(1, len(PANELS), figsize=(13, 3.8))
    for index, (label, runs) in enumerate(groups):
        series = load(runs)
        color = COLORS[index]
        for ax, (tag, _) in zip(axes, PANELS):
            steps, values = series[tag]
            if not values:
                continue
            transitions = [s * args.num_envs / 1e6 for s in steps]
            ax.plot(transitions, values, color=color, lw=1.0, alpha=0.3)
            k = max(1, len(values) // 40)
            smooth = [sum(values[max(0, i - k):i + 1]) / len(values[max(0, i - k):i + 1]) for i in range(len(values))]
            ax.plot(transitions, smooth, color=color, lw=2.0, label=label)
            if label is not None:  # direct label at the line end, in text ink
                ax.annotate(label, (transitions[-1], smooth[-1]), xytext=(4, 0), textcoords="offset points",
                            va="center", fontsize=8, color=TEXT)
    for ax, (_, title) in zip(axes, PANELS):
        ax.set_title(title, color=TEXT)
        ax.set_xlabel("environment transitions [millions]", color=TEXT)
        ax.grid(alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
        ax.margins(x=0.18)
        ax.set_xlim(left=0)
    if groups[0][0] is not None:
        axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=160)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
