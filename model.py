import torch.nn as nn


class PlainMLP(nn.Module):
    def __init__(self, hidden=64, depth=12):
        super().__init__()
        layers = [nn.Linear(2, hidden), nn.GELU()]
        for _ in range(depth - 1):
            layers += [nn.Linear(hidden, hidden), nn.GELU()]
        layers += [nn.Linear(hidden, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)
