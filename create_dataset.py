import argparse
from pathlib import Path

import torch

from datasets import DATASETS, make_dataset


def save_dataset(path, X, Y, meta):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"X": X, "Y": Y, "meta": meta}, path)


def load_dataset(path):
    obj = torch.load(path, weights_only=False)
    return obj["X"], obj["Y"], obj["meta"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="gaussian_bumps", choices=list(DATASETS))
    parser.add_argument("--n", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--bounds", type=float, nargs=2, default=[-3.0, 3.0])
    parser.add_argument("--out", required=True, help="output .pt path")
    args = parser.parse_args()

    X, Y = make_dataset(name=args.name, n=args.n, bounds=tuple(args.bounds), seed=args.seed)
    meta = {"name": args.name, "n": args.n, "seed": args.seed, "bounds": list(args.bounds)}
    save_dataset(args.out, X, Y, meta)
    print(f"saved {args.n} samples to {args.out}  meta={meta}")
