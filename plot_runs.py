import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch


def load(path):
    return torch.load(path, weights_only=False)


def moving_average(values, window):
    if window <= 1 or len(values) < window:
        return np.array(values, dtype=float)
    v = np.asarray(values, dtype=float)
    kernel = np.ones(window) / window
    smoothed = np.convolve(v, kernel, mode="same")
    # fix edges with shrinking windows so the curve doesn't droop at the ends
    for i in range(window // 2):
        smoothed[i] = v[:i + window // 2 + 1].mean()
        smoothed[-(i + 1)] = v[-(i + window // 2 + 1):].mean()
    return smoothed


def plot(runs, out, title=None, smooth_window=21, which="both"):
    panels = ["train", "test"] if which == "both" else [which]
    fig, axes = plt.subplots(1, len(panels),
                             figsize=(6.5 * len(panels), 5),
                             sharey=(len(panels) > 1),
                             squeeze=False)
    axes = axes[0]

    dataset_name = None
    color_cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    for i, r in enumerate(runs):
        tag = r.get("tag", "run")
        n_params = r.get("config", {}).get("n_params", "?")
        label = f"{tag}  ({n_params} params)"
        color = color_cycle[i % len(color_cycle)]
        series_by_panel = {"train": r.get("train_losses", []), "test": r.get("test_losses", [])}

        for ax, panel in zip(axes, panels):
            s = series_by_panel[panel]
            if not s:
                continue
            epochs = np.arange(1, len(s) + 1)
            ax.plot(epochs, s, color=color, alpha=0.25, linewidth=1)
            smooth = moving_average(s, smooth_window)
            ax.plot(epochs, smooth, color=color, alpha=1.0, linewidth=2, label=label)

        if r.get("train_meta", {}).get("name"):
            dataset_name = r["train_meta"]["name"]

    for ax, panel in zip(axes, panels):
        ax.set_xlabel("epoch")
        ax.set_ylabel("MSE")
        ax.set_yscale("log")
        ax.set_title(f"{panel} MSE")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend()

    header = title or (f"loss curves — dataset: {dataset_name}" if dataset_name else "loss curves")
    fig.suptitle(header)
    plt.tight_layout()

    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"saved figure to {out}")
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", required=True, help="paths to metrics .pt files")
    parser.add_argument("--out", default="runs/compare.png")
    parser.add_argument("--title", default=None)
    parser.add_argument("--smooth", type=int, default=21, help="moving-average window (odd works best)")
    parser.add_argument("--which", choices=["train", "test", "both"], default="both")
    args = parser.parse_args()

    runs = [load(p) for p in args.runs]
    plot(runs, args.out, title=args.title, smooth_window=args.smooth, which=args.which)
