"""Visual checks."""

import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from src.timeseries_generator.signal_generator import GroundTruthEvent


def plot_patterns(patterns: dict[str, np.ndarray]):
    """
    Plot multiple patterns in one figure
    :param patterns: Mapping from pattern name to generated pattern
    """
    n = len(patterns)

    fig, axes = plt.subplots(n, 1, figsize=(12, max(3, 2.5 * n)),)

    if n == 1:
        axes = [axes]

    for ax, (name, pattern) in zip(axes, patterns.items()):
        ax.plot(pattern)
        ax.set_title(name)
        ax.set_ylabel("Value")
        ax.grid(alpha=0.3)

    axes[-1].set_xlabel("Time")

    fig.tight_layout()
    plt.show()
    plt.close(fig)



def plot_full_signal(pattern_name: str, signals: dict[str, np.ndarray], output_dir: Path,):
    fig, axes = plt.subplots(len(signals),1, figsize=(16, 10), sharex=True,)

    if len(signals) == 1:
        axes = [axes]

    for ax, (name, signal) in zip(axes, signals.items()):
        ax.plot(signal, linewidth=0.7)
        ax.set_ylabel(name)
        ax.grid(alpha=0.2)

    axes[-1].set_xlabel("Sample index")

    fig.suptitle(f"{pattern_name}: full benchmark signal", fontsize=14,)

    fig.tight_layout()

    output_path = output_dir / f"{pattern_name}_full.png"

    fig.savefig(output_path, dpi=600, bbox_inches="tight",)

    plt.close(fig)

    print(f"Saved: {output_path}")


def plot_local_windows(pattern_name: str, signals: dict[str, np.ndarray], ground_truth: list[GroundTruthEvent], signal_length: int, output_dir: Path, rng: np.random.Generator, n_windows: int = 5,):
    """
    Plot small regions of the signal around randomly selected
    ground-truth events so individual occurrences can be
    visually inspected.
    """

    selected_events = rng.choice(ground_truth, size=min(n_windows, len(ground_truth)), replace=False,)

    for window_index, event in enumerate(selected_events):

        padding = 20

        window_start = max(0, event.start - padding,)
        window_end = min(signal_length, event.end + padding,)

        fig, axes = plt.subplots(len(signals), 1, figsize=(14, 8), sharex=True,)

        if len(signals) == 1:
            axes = [axes]

        for ax, (name, signal) in zip(axes, signals.items()):
            ax.plot(np.arange(window_start, window_end), signal[window_start:window_end], linewidth=1.0,)

            # highlight occurrence region
            ax.axvspan(event.start, event.end, color="tab:green", alpha=0.20,)
            # start boundary
            ax.axvline(event.start, linestyle="--", linewidth=1.0, color="red",)
            # end boundary
            ax.axvline(event.end, linestyle="--", linewidth=1.0, color="red",)

            ax.set_ylabel(name)
            ax.grid(alpha=0.2)

        axes[-1].set_xlabel("sample index")

        fig.suptitle(f"{pattern_name} | "f"start={event.start}, "f"end={event.end}, "f"length={event.length}",fontsize=14,)

        fig.tight_layout()

        output_path = (output_dir / f"{pattern_name}_occurrence_{window_index + 1}.png")
        fig.savefig(output_path, dpi=600, bbox_inches="tight",)

        plt.close(fig)

        print(f"Saved: {output_path}")


