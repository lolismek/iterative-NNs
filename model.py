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


class IterativeMLP(nn.Module):
    """Shared-weight iterative MLP.

    embed: Linear(2, hidden)
    core : depth-layer MLP hidden->hidden, applied `iterations` times
    head : Linear(hidden, 1)
    """
    def __init__(self, hidden=32, depth=4, iterations=2, residual=False):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(2, hidden), nn.GELU())
        core_layers = []
        for _ in range(depth):
            core_layers += [nn.Linear(hidden, hidden), nn.GELU()]
        self.core = nn.Sequential(*core_layers)
        self.head = nn.Linear(hidden, 1)
        self.iterations = iterations
        self.residual = residual

    def forward(self, x):
        h = self.embed(x)
        for _ in range(self.iterations):
            h = h + self.core(h) if self.residual else self.core(h)
        return self.head(h)
