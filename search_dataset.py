"""Search for a dataset where depth matters:
   - plain 5x32 underperforms
   - plain 9x32 and iterative 4x32 i=2 do similarly well (and better than 5x32)
"""
import torch

from create_dataset import save_dataset
from datasets import DATASETS, make_dataset
from model import IterativeMLP, PlainMLP
from train import get_device, train


CANDIDATES = [
    "high_freq_sines",
    "radial_rings",
    "composite_trig",
    "sharp_bumps",
    "swirl",
    "gaussian_bumps",
]

N_TRAIN = 8000
N_TEST = 2000
EPOCHS = 300
SEED = 0


def build(model_spec):
    kind, *rest = model_spec
    if kind == "plain":
        hidden, depth = rest
        return PlainMLP(hidden=hidden, depth=depth)
    hidden, depth, iters = rest
    return IterativeMLP(hidden=hidden, depth=depth, iterations=iters)


MODELS = {
    "5x32":         ("plain", 32, 5),
    "9x32":         ("plain", 32, 9),
    "iter4x32_i2":  ("iterative", 32, 4, 2),
}


def run_one(name, device):
    X_tr, Y_tr = make_dataset(name=name, n=N_TRAIN, seed=SEED)
    X_te, Y_te = make_dataset(name=name, n=N_TEST, seed=SEED + 123)
    results = {}
    for tag, spec in MODELS.items():
        torch.manual_seed(SEED)
        model = build(spec)
        _, test_losses = train(
            model, X_tr, Y_tr, device,
            X_test=X_te, Y_test=Y_te,
            epochs=EPOCHS, batch_size=1024, lr=1e-3, log_every=10_000,
        )
        results[tag] = test_losses[-1]
    return results


def classify(r):
    t5, t9, ti = r["5x32"], r["9x32"], r["iter4x32_i2"]
    # 5x32 should be noticeably worse, 9x32 and iterative close
    better_than_5 = min(t9, ti) < 0.5 * t5
    deep_vs_iter_close = (abs(t9 - ti) / max(t9, ti)) < 0.5
    return better_than_5 and deep_vs_iter_close


if __name__ == "__main__":
    device = get_device()
    print(f"device: {device}")
    print(f"{'dataset':<20} {'5x32':>12} {'9x32':>12} {'iter4x32_i2':>14}  match?")
    print("-" * 74)
    winners = []
    for name in CANDIDATES:
        r = run_one(name, device)
        ok = classify(r)
        if ok:
            winners.append(name)
        print(f"{name:<20} {r['5x32']:>12.5f} {r['9x32']:>12.5f} {r['iter4x32_i2']:>14.5f}  {'YES' if ok else ''}")
    print()
    if winners:
        print(f"matches: {winners}")
    else:
        print("no match — widen the search")
