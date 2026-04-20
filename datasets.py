import numpy as np
import torch


def gaussian_bumps(x, y, n_bumps=20, seed=0):
    rng = np.random.RandomState(seed)
    centers = rng.uniform(-3, 3, (n_bumps, 2))
    heights = rng.uniform(-1, 1, n_bumps)
    widths = rng.uniform(0.1, 0.5, n_bumps)
    z = 0
    for (cx, cy), h, w in zip(centers, heights, widths):
        z = z + h * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * w ** 2))
    return z


def peaks(x, y, seed=0):
    return (3 * (1 - x) ** 2 * np.exp(-(x ** 2) - (y + 1) ** 2)
            - 10 * (x / 5 - x ** 3 - y ** 5) * np.exp(-(x ** 2) - y ** 2)
            - (1 / 3) * np.exp(-((x + 1) ** 2) - y ** 2))


def high_freq_sines(x, y, seed=0, k=4.0):
    return np.sin(k * x) * np.cos(k * y)


def radial_rings(x, y, seed=0, k=1.5):
    return np.sin(k * (x ** 2 + y ** 2))


def composite_trig(x, y, seed=0):
    return np.sin(2 * x) * np.cos(2 * y) + np.tanh(x * y)


def sharp_bumps(x, y, n_bumps=10, seed=0):
    rng = np.random.RandomState(seed)
    centers = rng.uniform(-3, 3, (n_bumps, 2))
    heights = rng.uniform(-1, 1, n_bumps)
    widths = rng.uniform(0.25, 0.5, n_bumps)
    z = 0
    for (cx, cy), h, w in zip(centers, heights, widths):
        z = z + h * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * w ** 2))
    return z


def swirl(x, y, seed=0, k=2.0):
    r = np.sqrt(x ** 2 + y ** 2)
    theta = np.arctan2(y, x)
    return np.sin(k * theta + r)


DATASETS = {
    "gaussian_bumps": gaussian_bumps,
    "peaks": peaks,
    "high_freq_sines": high_freq_sines,
    "radial_rings": radial_rings,
    "composite_trig": composite_trig,
    "sharp_bumps": sharp_bumps,
    "swirl": swirl,
}


def make_dataset(name="gaussian_bumps", n=20000, bounds=(-3, 3), seed=0, **kwargs):
    if name not in DATASETS:
        raise ValueError(f"unknown dataset '{name}'. available: {list(DATASETS)}")
    fn = DATASETS[name]
    rng = np.random.RandomState(seed + 1)
    xy = rng.uniform(bounds[0], bounds[1], (n, 2)).astype(np.float32)
    z = fn(xy[:, 0], xy[:, 1], seed=seed, **kwargs).astype(np.float32)
    return torch.from_numpy(xy), torch.from_numpy(z).unsqueeze(1)


def make_grid(bounds=(-3, 3), resolution=200):
    xs = np.linspace(bounds[0], bounds[1], resolution, dtype=np.float32)
    ys = np.linspace(bounds[0], bounds[1], resolution, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys)
    xy = np.stack([gx.ravel(), gy.ravel()], axis=1)
    return gx, gy, torch.from_numpy(xy)
