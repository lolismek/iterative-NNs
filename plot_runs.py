import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import torch


def load(path):
    return torch.load(path, weights_only=False)


def plot(runs, out, title=None):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)

    dataset_name = None
    for r in runs:
        tag = r.get("tag", "run")
        n_params = r.get("config", {}).get("n_params", "?")
        label = f"{tag}  ({n_params} params)"
        tr = r.get("train_losses", [])
        te = r.get("test_losses", [])
        epochs = range(1, len(tr) + 1)
        axes[0].plot(epochs, tr, label=label)
        if te:
            axes[1].plot(range(1, len(te) + 1), te, label=label)
        if r.get("train_meta", {}).get("name"):
            dataset_name = r["train_meta"]["name"]

    for ax, t in zip(axes, ["train MSE", "test MSE"]):
        ax.set_xlabel("epoch")
        ax.set_ylabel("MSE")
        ax.set_yscale("log")
        ax.set_title(t)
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
    args = parser.parse_args()

    runs = [load(p) for p in args.runs]
    plot(runs, args.out, title=args.title)
