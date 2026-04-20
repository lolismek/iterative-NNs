import argparse
from pathlib import Path

import torch
import torch.nn as nn

from create_dataset import load_dataset
from model import IterativeMLP, PlainMLP


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@torch.no_grad()
def evaluate(model, X, Y, device):
    model.eval()
    pred = model(X.to(device))
    return nn.MSELoss()(pred, Y.to(device)).item()


def train(model, X_train, Y_train, device,
          X_test=None, Y_test=None,
          epochs=500, batch_size=1024, lr=1e-3, log_every=50):
    model.to(device)
    X_train, Y_train = X_train.to(device), Y_train.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    n = X_train.shape[0]

    train_losses, test_losses = [], []

    for epoch in range(epochs):
        model.train()
        idx = torch.randperm(n, device=device)
        total = 0.0
        for start in range(0, n, batch_size):
            b = idx[start:start + batch_size]
            pred = model(X_train[b])
            loss = loss_fn(pred, Y_train[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * b.shape[0]
        train_mse = total / n
        train_losses.append(train_mse)

        if X_test is not None:
            test_mse = evaluate(model, X_test, Y_test, device)
            test_losses.append(test_mse)

        if epoch % log_every == 0 or epoch == epochs - 1:
            msg = f"epoch {epoch:4d}  train={train_mse:.6f}"
            if test_losses:
                msg += f"  test={test_losses[-1]:.6f}"
            print(msg)

    return train_losses, test_losses


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_data", required=True, help="path to train .pt dataset")
    parser.add_argument("--test_data", default=None, help="optional path to test .pt dataset")
    parser.add_argument("--model", choices=["plain", "iterative"], default="plain")
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--depth", type=int, default=12)
    parser.add_argument("--iterations", type=int, default=2, help="iterative: times to apply core block")
    parser.add_argument("--residual", action="store_true", help="iterative: use h = h + core(h)")
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save_model", default=None, help="optional path to save trained model weights")
    parser.add_argument("--save_metrics", default=None, help="optional path to save training metrics (.pt)")
    parser.add_argument("--tag", default=None, help="label used in saved metrics (for plot legends)")
    args = parser.parse_args()

    device = get_device()
    print(f"device: {device}")
    torch.manual_seed(args.seed)

    X_train, Y_train, train_meta = load_dataset(args.train_data)
    print(f"train: {args.train_data}  meta={train_meta}")

    X_test = Y_test = test_meta = None
    if args.test_data:
        X_test, Y_test, test_meta = load_dataset(args.test_data)

    if args.model == "iterative":
        model = IterativeMLP(hidden=args.hidden, depth=args.depth,
                             iterations=args.iterations, residual=args.residual)
    else:
        model = PlainMLP(hidden=args.hidden, depth=args.depth)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model: {args.model}  params: {n_params}")

    train_losses, test_losses = train(
        model, X_train, Y_train, device,
        X_test=X_test, Y_test=Y_test,
        epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
    )

    final_train = train_losses[-1]
    final_test = test_losses[-1] if test_losses else None
    print(f"final train mse: {final_train:.6f}")
    if final_test is not None:
        print(f"final test mse:  {final_test:.6f}")

    if args.save_model:
        Path(args.save_model).parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), args.save_model)
        print(f"saved model weights to {args.save_model}")

    if args.save_metrics:
        Path(args.save_metrics).parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "tag": args.tag or args.model,
            "config": {
                "model": args.model,
                "hidden": args.hidden,
                "depth": args.depth,
                "iterations": args.iterations,
                "residual": args.residual,
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "lr": args.lr,
                "seed": args.seed,
                "n_params": n_params,
            },
            "train_meta": train_meta,
            "test_meta": test_meta,
            "train_losses": train_losses,
            "test_losses": test_losses,
        }
        torch.save(payload, args.save_metrics)
        print(f"saved metrics to {args.save_metrics}")
