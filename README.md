# iterative-NNs

Small experiments on **weight-shared iterative blocks** in feed-forward MLPs for 2D regression tasks.

Instead of stacking 9 independent layers, use 1 smaller block and apply it `k` times with shared weights — same effective depth, fewer unique parameters. On the right kind of target, it generalizes *at least as well* as the deeper plain net.

![illustration](runs/illustration.png)

## Layout

```
datasets.py        target functions (gaussian_bumps, peaks, radial_rings, ...)
model.py           PlainMLP, IterativeMLP
create_dataset.py  sample a dataset and save to .pt
train.py           train a model, save metrics / weights
visualize.py       2D / 3D plot of a dataset or function
plot_runs.py       overlay multiple saved runs' loss curves
search_dataset.py  sweep candidate functions to find one where depth matters
illustrate.py      concept figure for the weight-sharing idea
data/              saved datasets
runs/              saved metrics, figures, model weights
```

## Usage

```bash
# 1. make a dataset
python create_dataset.py --name radial_rings --n 8000 --seed 0   --out data/train.pt
python create_dataset.py --name radial_rings --n 2000 --seed 123 --out data/test.pt

# 2. train (plain or iterative)
python train.py --train_data data/train.pt --test_data data/test.pt \
    --model plain --hidden 32 --depth 9 --epochs 500 --seed 0 \
    --save_metrics runs/plain_9x32.pt --tag "plain 9x32"

python train.py --train_data data/train.pt --test_data data/test.pt \
    --model iterative --hidden 32 --depth 4 --iterations 2 --epochs 500 --seed 0 \
    --save_metrics runs/iter_4x32_i2.pt --tag "iter 4x32 i=2"

# 3. visualize dataset / function (2D or 3D)
python visualize.py --data data/train.pt --mode 3d --out runs/shape.png
python visualize.py --name radial_rings --mode 3d --resolution 600 --out runs/shape.png

# 4. compare runs
python plot_runs.py --runs runs/plain_5x32.pt runs/plain_9x32.pt runs/iter_4x32_i2.pt \
    --out runs/compare.png --which both   # or --which test
```

Device: auto-picks `mps` on Apple Silicon, falls back to CUDA / CPU.

## Models

- **PlainMLP(hidden, depth)** — `Linear(2, h) → d-1 × [Linear(h, h) + GELU] → Linear(h, 1)`
- **IterativeMLP(hidden, depth, iterations, residual=False)**
  - `embed`: `Linear(2, h)` (once)
  - `core`: `depth × [Linear(h, h) + GELU]` — applied `iterations` times with shared weights
  - `head`: `Linear(h, 1)` (once)
  - effective depth ≈ `1 + depth × iterations + 1` linear layers

## Results

All runs: 8k train / 2k test, 500 epochs, Adam lr=1e-3, seed=0, hidden=32.

### `radial_rings` — `sin(1.5·(x² + y²))`

| model | unique params | effective depth | final test MSE |
|---|---:|---:|---:|
| plain 5×32 | 4353 | 6 | **0.0134** |
| plain 9×32 | 8577 | 10 | 0.0018 |
| iter 4×32 i=2 | 4353 | 10 | **0.0010** |

The iterative model matches (slightly beats) the deeper plain net with **half the parameters**. Plain 5×32 plateaus — not enough depth for the `r²` → `sin` composition.

![radial_rings shape](runs/shape_radial_rings.png)
![radial_rings loss](runs/compare_radial_rings.png)
![radial_rings test loss](runs/compare_radial_rings_test.png)

### `high_freq_sines` — `sin(4x)·cos(4y)`

| model | unique params | effective depth | final test MSE |
|---|---:|---:|---:|
| plain 5×32 | 4353 | 6 | 0.068 |
| plain 9×32 | 8577 | 10 | 0.043 |
| iter 4×32 i=2 | 4353 | 10 | **0.0053** |

Here the iterative model *decisively* wins — ~8× better test MSE than plain 9×32 with half the params. The weight-sharing acts as a strong regularizer and the "apply the same transform twice" prior fits the periodic structure.

![high_freq_sines shape](runs/shape_high_freq_sines.png)
![high_freq_sines loss](runs/compare_high_freq_sines.png)

### `peaks` (MATLAB classic) — sanity check

Smooth, low-frequency. 5×32 plain handles it easily; depth doesn't help and can hurt. Iterative ≈ plain, no win for extra depth — the expected result when the target doesn't need it.

## Notes

- Device falls through `mps → cuda → cpu`.
- Loss plots include a moving-average overlay on top of a faint raw curve.
- Saved metrics `.pt` files contain `train_losses`, `test_losses`, `config`, and dataset metadata — easy to compare later.
