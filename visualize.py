import argparse

import matplotlib.pyplot as plt
import numpy as np
import torch

from create_dataset import load_dataset
from datasets import DATASETS, make_grid


def plot_function_2d(name, bounds=(-3, 3), resolution=300, seed=0, **kwargs):
    gx, gy, _ = make_grid(bounds=bounds, resolution=resolution)
    z = DATASETS[name](gx, gy, seed=seed, **kwargs)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(z, extent=(*bounds, *bounds), origin="lower", cmap="RdBu_r")
    ax.set_title(f"{name} (seed={seed})")
    fig.colorbar(im, ax=ax)
    return fig


def plot_function_3d(name, bounds=(-3, 3), resolution=150, seed=0, **kwargs):
    gx, gy, _ = make_grid(bounds=bounds, resolution=resolution)
    z = DATASETS[name](gx, gy, seed=seed, **kwargs)
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(gx, gy, z, cmap="RdBu_r", linewidth=0, antialiased=True,
                    rstride=1, cstride=1, edgecolor="none")
    ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")
    ax.set_title(f"{name} (seed={seed})")
    return fig


def plot_saved_dataset_2d(path, resolution=300):
    X, Y, meta = load_dataset(path)
    X_np, Y_np = X.numpy(), Y.numpy().ravel()
    name = meta.get("name"); seed = meta.get("seed", 0)
    bounds = tuple(meta.get("bounds", (-3, 3)))
    vmax = np.abs(Y_np).max()

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    ax = axes[0]
    sc = ax.scatter(X_np[:, 0], X_np[:, 1], c=Y_np, cmap="RdBu_r", s=4,
                    vmin=-vmax, vmax=vmax)
    ax.set_xlim(bounds); ax.set_ylim(bounds); ax.set_aspect("equal")
    ax.set_title(f"samples  n={len(Y_np)}  seed={seed}")
    fig.colorbar(sc, ax=ax)

    ax = axes[1]
    if name in DATASETS:
        gx, gy, _ = make_grid(bounds=bounds, resolution=resolution)
        z = DATASETS[name](gx, gy, seed=seed)
        im = ax.imshow(z, extent=(*bounds, *bounds), origin="lower", cmap="RdBu_r",
                       vmin=-vmax, vmax=vmax)
        ax.set_title(f"ground truth: {name}")
        fig.colorbar(im, ax=ax)
    else:
        ax.text(0.5, 0.5, f"unknown dataset '{name}'", ha="center", va="center")
        ax.set_axis_off()
    plt.tight_layout()
    return fig


def plot_saved_dataset_3d(path, resolution=150):
    X, Y, meta = load_dataset(path)
    X_np, Y_np = X.numpy(), Y.numpy().ravel()
    name = meta.get("name"); seed = meta.get("seed", 0)
    bounds = tuple(meta.get("bounds", (-3, 3)))

    fig = plt.figure(figsize=(14, 6))

    ax = fig.add_subplot(1, 2, 1, projection="3d")
    ax.scatter(X_np[:, 0], X_np[:, 1], Y_np, c=Y_np, cmap="RdBu_r", s=4)
    ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")
    ax.set_title(f"samples  n={len(Y_np)}  seed={seed}")

    ax = fig.add_subplot(1, 2, 2, projection="3d")
    if name in DATASETS:
        gx, gy, _ = make_grid(bounds=bounds, resolution=resolution)
        z = DATASETS[name](gx, gy, seed=seed)
        ax.plot_surface(gx, gy, z, cmap="RdBu_r", linewidth=0, antialiased=True,
                    rstride=1, cstride=1, edgecolor="none")
        ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")
        ax.set_title(f"ground truth: {name}")
    else:
        ax.text2D(0.5, 0.5, f"unknown dataset '{name}'", ha="center", va="center",
                  transform=ax.transAxes)
    plt.tight_layout()
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=None, help="path to saved .pt dataset")
    parser.add_argument("--name", default="gaussian_bumps", choices=list(DATASETS))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resolution", type=int, default=300)
    parser.add_argument("--mode", choices=["2d", "3d"], default="2d")
    parser.add_argument("--out", default=None, help="save figure instead of showing")
    args = parser.parse_args()

    if args.data:
        if args.mode == "3d":
            fig = plot_saved_dataset_3d(args.data, resolution=args.resolution)
        else:
            fig = plot_saved_dataset_2d(args.data, resolution=args.resolution)
    else:
        if args.mode == "3d":
            fig = plot_function_3d(args.name, seed=args.seed, resolution=args.resolution)
        else:
            fig = plot_function_2d(args.name, seed=args.seed, resolution=args.resolution)

    if args.out:
        from pathlib import Path
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.out, dpi=150, bbox_inches="tight")
        print(f"saved figure to {args.out}")
    else:
        plt.show()
