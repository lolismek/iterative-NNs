import argparse

import torch
import torch.nn as nn

from create_dataset import load_dataset
from model import PlainMLP


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def train(model, X, Y, device, epochs=500, batch_size=1024, lr=1e-3, log_every=50):
    model.to(device)
    X, Y = X.to(device), Y.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    n = X.shape[0]

    for epoch in range(epochs):
        idx = torch.randperm(n, device=device)
        total = 0.0
        for start in range(0, n, batch_size):
            b = idx[start:start + batch_size]
            pred = model(X[b])
            loss = loss_fn(pred, Y[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * b.shape[0]
        if epoch % log_every == 0 or epoch == epochs - 1:
            print(f"epoch {epoch:4d}  mse={total / n:.6f}")

    return model


@torch.no_grad()
def evaluate(model, X, Y, device):
    model.eval()
    pred = model(X.to(device))
    return nn.MSELoss()(pred, Y.to(device)).item()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_data", required=True, help="path to train .pt dataset")
    parser.add_argument("--test_data", default=None, help="optional path to test .pt dataset")
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--depth", type=int, default=12)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save_model", default=None, help="optional path to save trained model")
    args = parser.parse_args()

    device = get_device()
    print(f"device: {device}")
    torch.manual_seed(args.seed)

    X_train, Y_train, meta = load_dataset(args.train_data)
    print(f"train: {args.train_data}  meta={meta}")

    model = PlainMLP(hidden=args.hidden, depth=args.depth)
    train(model, X_train, Y_train, device,
          epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)

    if args.test_data:
        X_test, Y_test, _ = load_dataset(args.test_data)
        print(f"test mse: {evaluate(model, X_test, Y_test, device):.6f}")

    if args.save_model:
        torch.save(model.state_dict(), args.save_model)
        print(f"saved model to {args.save_model}")
