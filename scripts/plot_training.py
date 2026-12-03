#!/usr/bin/env python3
"""Plot skrl TensorBoard curves of one or more runs into a report figure.

    ~/IsaacLab/isaaclab.sh -p scripts/plot_training.py logs/skrl/aerostrike_quad250/<run> \
        --output docs/figures/training_curves.png
Several run directories are concatenated in order (a continued run is appended to its parent).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator  # noqa: E402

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
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num_envs", type=int, default=128, help="Converts trainer steps to transitions.")
    args = parser.parse_args()
    series = load(args.runs)
    fig, axes = plt.subplots(1, len(PANELS), figsize=(13, 3.6))
    for ax, (tag, title) in zip(axes, PANELS):
        steps, values = series[tag]
        transitions = [s * args.num_envs / 1e6 for s in steps]
        ax.plot(transitions, values, color="#1f6feb", lw=1.0, alpha=0.35)
        if len(values) > 10:
            k = max(1, len(values) // 40)
            smooth = [sum(values[max(0, i - k):i + 1]) / len(values[max(0, i - k):i + 1]) for i in range(len(values))]
            ax.plot(transitions, smooth, color="#1f6feb", lw=2.0)
        ax.set_title(title)
        ax.set_xlabel("environment transitions [millions]")
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=160)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
