# Mitigating Negative Transfer in SOH Prediction via Attention-Based Multi-Source Domain Adaptation

Code for the battery state-of-health (SOH) experiments in the paper. The model uses a shared CNN–BiGRU encoder and two source-specific regressors. Discharge-wise attention combines their SOH estimates on the target battery.

## Results

- [Main comparison](reference/main/summary.csv) and SOH curves for [C1](reference/main/soh_C1_main.pdf), [C2](reference/main/soh_C2_main.pdf), and [C3](reference/main/soh_C3_main.pdf)
- Attention weights over the discharge sequence for [C1](reference/main/attention_C1.pdf), [C2](reference/main/attention_C2.pdf), and [C3](reference/main/attention_C3.pdf)
- [C1 ablation](reference/ablation/summary.csv) and [SOH curves](reference/ablation/soh_C1_ablation.pdf)

The main and ablation results use 500 epochs and seeds 0–4. Each fold holds out one target battery and uses the other three as unlabelled target data. Scoring starts at the 11th retained discharge. The 50:50 comparison averages the same two head predictions used by the attention model.

## Setup

Use Python 3.10 or 3.11. Install [PyTorch with CUDA support](https://pytorch.org/get-started/locally/) for GPU training, then install the remaining dependencies.

```sh
python -m pip install -r requirements.txt
```

Use a separate Python 3.9 environment for the TensorFlow baselines, with `python -m pip install -r requirements-baselines.txt`. The reference runs used PyTorch `2.12.0.dev20260408+cu128` on an RTX 5080 and TensorFlow `2.10.1` on CPU.

## Data

Download the [NASA PCoE Battery Data Set](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/#5-batteries) (Saha and Goebel, 2007). Place the twelve `Bxxxx.mat` files listed below in `data/nasa_mat/`.

| Target | Battery IDs | DSE1 source | DSE2 source |
| --- | --- | --- | --- |
| C1 | B0005, B0006, B0007, B0018 | C2 | C3 |
| C2 | B0029, B0030, B0031, B0032 | C1 | C3 |
| C3 | B0045, B0046, B0047, B0048 | C2 | C1 |

Run all commands from the repository root.

```sh
python src/data.py --mat-dir data/nasa_mat
```

Preprocessing drops discharges with capacity at or below 0.1 Ah or fewer than ten distinct valid time samples. It interpolates voltage, current, and temperature to 129 time points and applies fold-specific min–max scaling fitted on the source training batteries and the three unlabelled target batteries. The highest-numbered battery in each source is excluded from training and scaling. The two remaining input channels are discharge index divided by 200 and the time between discharge starts, scaled as `log1p(hours) / log1p(24)`. SOH is measured capacity divided by 2.0 Ah. Held-out capacity is used for quality filtering and scoring.

## Reproduce the experiments

Train the proposed model, its loss ablations, and the source-only baselines in the PyTorch environment.

```sh
python src/train_ours.py --suite final --checkpoints runs/checkpoints
python src/train_ours.py --suite ablation
python src/train_baselines.py --backend torch --targets C1 C2
```

Run the adaptation baselines in the TensorFlow environment. The C3 comparison uses MSDAN.

```sh
python src/train_baselines.py --backend tensorflow
```

Return to the PyTorch environment to generate the tables and figures.

```sh
python src/evaluate.py --suite main --out outputs/main
python src/evaluate.py --suite ablation --out outputs/ablation
```

For a single fold, use `--targets C1 --batteries 5 --seeds 0`. For example, the checkpoint saved by the first training command can be used as follows.

```sh
python src/infer.py --checkpoint runs/checkpoints/C1_B05_s0_align_0.005.pt --inputs data/prepared/C1_B05.npz --out outputs/C1_B05_predictions.npz
```

The output NPZ contains `prediction`, `heads`, and `w2`. External inputs can be passed as a float NPY array of shape `(N, 129, 5)` using the same fold's preprocessing and normalisation.

## Loss weights

The [loss weights](docs/HYPERPARAMETERS.md) for the reported models are fixed for each target. For C1, the feature alignment weight is 0.005 and the domain classification weight is 0.05.
