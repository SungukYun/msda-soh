"""Train five-channel source-only or domain-adaptation comparison models."""

import argparse
from hashlib import sha256
from pathlib import Path
import time

import numpy as np

from configurations import ADAPTATION_BASELINES, COMPARE, SOURCE_BASELINES
from data import BATCH_SIZE, CELLS, fold_path, folds, run_path, save_npz


def train_source(x, y, test, seed, epochs, device):
    import torch
    from torch import nn
    from torch.nn import functional as F

    from model import MSDA

    torch.manual_seed(seed)
    rng = torch.Generator(device=device).manual_seed(seed)
    initial = MSDA(channels=x.shape[-1])
    encoder, head = initial.encoder.to(device), initial.heads[0].to(device)
    del initial
    optimizer = torch.optim.Adam([*encoder.parameters(), *head.parameters()], lr=1e-4, eps=1e-7,
                                 fused=device.type == "cuda")
    x, y, test = (torch.as_tensor(values, device=device) for values in (x, y, test))
    for layer in head.modules():
        if isinstance(layer, nn.BatchNorm1d):
            layer.eval()
    steps = len(x) // BATCH_SIZE
    if not steps:
        raise ValueError("Source supervision needs at least one full batch")
    history = torch.empty(epochs, device=device)
    for epoch in range(epochs):
        indices = torch.randperm(len(x), device=device, generator=rng)[:steps * BATCH_SIZE].view(steps, BATCH_SIZE)
        total = torch.zeros((), device=device)
        for batch in indices:
            optimizer.zero_grad(set_to_none=True)
            loss = F.mse_loss(head(encoder(x[batch])).flatten(), y[batch])
            loss.backward()
            optimizer.step()
            total += loss.detach()
        history[epoch] = total / steps
    encoder.eval()
    head.eval()
    with torch.no_grad():
        prediction = head(encoder(test)).flatten().cpu().numpy()
    return prediction, history.cpu().numpy()


def completed(path, epochs, truth):
    if not path.exists():
        return False
    with np.load(path) as run:
        if run["epochs"].item() != epochs:
            raise ValueError(f"{path}: existing epoch count differs")
        np.testing.assert_array_equal(run["y"], truth)
    return True


def save(path, method, target, battery, seed, epochs, truth, prediction, history, started):
    if prediction.shape != truth.shape or not (np.isfinite(prediction).all() and np.isfinite(history).all()):
        raise ValueError(f"{path}: invalid baseline output")
    save_npz(path, target=target, battery=battery, seed=seed, mode=method, epochs=epochs, y=truth,
             prediction=prediction, history=history, seconds=time.perf_counter() - started)
    print(path, flush=True)


def source_data(fold, method):
    if method == "single_s1":
        return fold["s1_x"], fold["s1_y"]
    if method == "single_s2":
        return fold["s2_x"], fold["s2_y"]
    return np.concatenate((fold["s1_x"], fold["s2_x"])), np.concatenate((fold["s1_y"], fold["s2_y"]))


def fit_source(target, method, data, args, device):
    # Folds sharing byte-identical training data reuse the same source-only fit.
    groups = {}
    for battery, fold in data.items():
        x, y = source_data(fold, method)
        key = tuple(sha256(array.tobytes()).digest() for array in (x, y))
        groups.setdefault(key, []).append((battery, fold["test_x"], fold["test_y"]))
    for group in groups.values():
        x, y = source_data(data[group[0][0]], method)
        for seed in args.seeds:
            paths = [run_path(args.out, method, target, b, seed) for b, _, _ in group]
            if all(completed(path, args.epochs, entry[2]) for path, entry in zip(paths, group)):
                continue
            started = time.perf_counter()
            prediction, history = train_source(x, y, np.concatenate([row[1] for row in group]), seed, args.epochs, device)
            offset = 0
            for path, (battery, _, truth) in zip(paths, group):
                stop = offset + len(truth)
                if not completed(path, args.epochs, truth):
                    save(path, method, target, battery, seed, args.epochs, truth, prediction[offset:stop], history, started)
                offset = stop


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=("torch", "tensorflow"), required=True)
    p.add_argument("--data", type=Path, default=Path("data/prepared"))
    p.add_argument("--out", type=Path, default=Path("runs"))
    p.add_argument("--targets", nargs="+", choices=tuple(CELLS), default=list(CELLS))
    p.add_argument("--batteries", nargs="+", type=int)
    p.add_argument("--seeds", nargs="+", type=int, default=list(range(5)))
    p.add_argument("--methods", nargs="+", choices=SOURCE_BASELINES + ADAPTATION_BASELINES)
    p.add_argument("--epochs", type=int, default=500)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda", help="PyTorch device")
    args = p.parse_args()
    options = SOURCE_BASELINES if args.backend == "torch" else ADAPTATION_BASELINES
    splits = list(folds(args.targets, args.batteries))
    if not splits or (args.batteries and set(args.batteries) != {b for _, b in splits}):
        p.error("Each requested battery must belong to a selected target")
    if args.epochs < 1 or (args.methods and not set(args.methods).issubset(options)):
        p.error(f"Use positive epochs and methods for this backend: {', '.join(options)}")
    if args.backend == "torch":
        import torch

        if args.device == "cuda" and not torch.cuda.is_available():
            p.error("Install a CUDA-enabled PyTorch build or pass --device cpu for a smoke test")
        torch.set_num_threads(2)
        device = torch.device(args.device)
    else:
        from tf_baselines import fit

    for target in args.targets:
        data = {}
        for split, battery in splits:
            if split == target:
                with np.load(fold_path(args.data, target, battery)) as fold:
                    data[battery] = dict(fold)
        methods = args.methods or [m for m in options if m in COMPARE[target]]
        if not data:
            continue
        for method in methods:
            if args.backend == "torch":
                fit_source(target, method, data, args, device)
            else:
                for battery, fold in data.items():
                    for seed in args.seeds:
                        path = run_path(args.out, method, target, battery, seed)
                        if not completed(path, args.epochs, fold["test_y"]):
                            started = time.perf_counter()
                            prediction, history = fit(method, fold, seed, args.epochs)
                            save(path, method, target, battery, seed, args.epochs, fold["test_y"], prediction, history, started)


if __name__ == "__main__":
    main()
