"""Train the proposed MSDA model and its loss ablations."""

import argparse
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from configurations import ABLATIONS, CONFIGS, FINAL
from data import BATCH_SIZE, CELLS, SOURCES, fold_path, folds, run_path, save_npz
from model import MSDA, predict


def train(training, labels, seed, epochs, device, align_weight, domain_weight, second_alignment_scale):
    torch.manual_seed(seed)
    training = [torch.as_tensor(x, device=device).clone() for x in training]
    model = MSDA(channels=training[0].shape[-1]).to(device)
    labels = [torch.as_tensor(y, device=device).reshape(-1) for y in labels]
    steps = min(len(x) for x in training) // BATCH_SIZE
    if not steps:
        raise ValueError("Each training domain needs at least one full batch")
    domain_labels = torch.arange(3, device=device).repeat_interleave(BATCH_SIZE)
    optimizer = torch.optim.Adam([*model.encoder.parameters(), *model.heads.parameters(),
                                  *model.attention.parameters()], lr=1e-4, eps=1e-7, fused=device.type == "cuda")
    domain_opt = torch.optim.Adam(model.domain.parameters(), lr=1e-4, eps=1e-7, fused=device.type == "cuda")
    model.train()
    model.domain.eval()
    dropouts = [layer for layer in model.heads.modules() if isinstance(layer, nn.Dropout)]
    for layer in model.heads.modules():
        if isinstance(layer, nn.BatchNorm1d):
            layer.eval()
    rng = torch.Generator(device=device).manual_seed(seed)
    history = torch.empty((epochs, 4), device=device)
    for epoch in range(epochs):
        batches = [torch.randperm(len(x), device=device, generator=rng)[:steps * BATCH_SIZE].view(steps, BATCH_SIZE)
                   for x in training]
        totals = torch.zeros_like(history[epoch])
        for ids in zip(*batches):
            optimizer.zero_grad(set_to_none=True)
            features = model.encoder(torch.cat([x[i] for x, i in zip(training, ids)]))
            f1, f2, ft = features.chunk(3)
            gt1, gt2 = (y[i] for y, i in zip(labels, ids))
            reg = (F.mse_loss(model.heads[0](f1).flatten(), gt1) + F.mse_loss(model.heads[1](f2).flatten(), gt2)) / 2

            # Each source row is matched to its nearest target row in the batch.
            means = torch.stack((f1.detach().mean(0), f2.detach().mean(0)))
            align_first = torch.cdist(f1, ft).amin(dim=1).mean()
            align_second = torch.cdist(f2, ft).amin(dim=1).mean()
            align = align_first + second_alignment_scale * align_second
            domain = F.cross_entropy(model.domain(features), domain_labels) if domain_weight else reg.new_zeros(())

            # The fusion objective updates the gate using the sources' own SOH labels.
            source_features = torch.cat((f1, f2))
            for layer in dropouts:
                layer.eval()
            with torch.no_grad():
                predictions = model.regress(source_features)
            for layer in dropouts:
                layer.train()
            weights = model.weights(means, source_features.detach())
            gate = F.mse_loss((predictions * weights).sum(dim=1), torch.cat((gt1, gt2)))
            alignment_domain = (align_weight * (align + domain) if align_weight == domain_weight
                                else align_weight * align + domain_weight * domain)
            loss = reg + alignment_domain + gate
            loss.backward()
            optimizer.step()
            if domain_weight:
                domain_opt.zero_grad(set_to_none=True)
                F.cross_entropy(model.domain(features.detach()), domain_labels).backward()
                domain_opt.step()
            totals += torch.stack([reg.detach(), align.detach(), domain.detach(), gate.detach()])
        history[epoch] = totals / steps
        if epoch == 0 or (epoch + 1) % 100 == 0:
            print(f"epoch {epoch + 1}/{epochs}  regression={history[epoch, 0].item():.5f}", flush=True)
    model.eval()
    with torch.no_grad():
        means = torch.stack([model.encoder(x).mean(0) for x in training[:2]])
    return model, means, history.cpu().numpy()


def fit(path, fold, target, battery, config, seed, epochs, device, checkpoints):
    alignment, domain, second = CONFIGS[config]
    if path.exists():
        with np.load(path) as run:
            for key, expected in (("epochs", epochs), ("align_weight", alignment), ("domain_weight", domain),
                                  ("second_alignment_scale", second)):
                if run[key].item() != expected:
                    raise ValueError(f"{path}: existing {key} differs")
            np.testing.assert_array_equal(run["y"], fold["test_y"])
        if checkpoints is None or (checkpoints / path.with_suffix(".pt").name).exists():
            return
    print(f"{target} #{battery:02d} seed {seed}  {config}", flush=True)
    started = time.perf_counter()
    model, centres, history = train([fold[key] for key in ("s1_x", "s2_x", "t_x")],
                                    [fold[key] for key in ("s1_y", "s2_y")], seed, epochs, device,
                                    alignment, domain, second)
    p, w = predict(model, centres, torch.as_tensor(fold["test_x"], device=device))
    heads, w2 = p.cpu().numpy(), w.cpu().numpy()
    if not all(np.isfinite(x).all() for x in (heads, w2, history)):
        raise ValueError(f"{path}: non-finite outputs")
    if checkpoints is not None:
        checkpoints.mkdir(parents=True, exist_ok=True)
        ckpt = checkpoints / path.with_suffix(".pt").name
        pending = ckpt.with_suffix(".tmp")
        torch.save(dict(state_dict=model.state_dict(), source_means=centres.cpu(), channels=5,
                        source_domains=SOURCES[target], target=target, battery=battery, seed=seed), pending)
        pending.replace(ckpt)
    save_npz(path, target=target, battery=battery, seed=seed, mode=config, epochs=epochs, align_weight=alignment,
             domain_weight=domain, second_alignment_scale=second, source_domains=SOURCES[target],
             y=fold["test_y"], heads=heads, w2=w2, gap_hours=fold["gap_hours"], history=history,
             seconds=time.perf_counter() - started)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data/prepared"))
    p.add_argument("--out", type=Path, default=Path("runs"))
    p.add_argument("--targets", nargs="+", choices=tuple(CELLS))
    p.add_argument("--batteries", nargs="+", type=int)
    p.add_argument("--seeds", nargs="+", type=int)
    p.add_argument("--epochs", type=int, default=500)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--checkpoints", type=Path)
    p.add_argument("--suite", choices=("final", "ablation"), default="final")
    args = p.parse_args()
    if args.epochs < 1 or (args.device == "cuda" and not torch.cuda.is_available()):
        p.error("Use positive epochs and a device supported by the installed PyTorch build")
    targets = args.targets or (["C1"] if args.suite == "ablation" else list(CELLS))
    if args.suite == "ablation" and targets != ["C1"]:
        p.error("The reported loss ablations use C1.")
    splits = list(folds(targets, args.batteries))
    if not splits or (args.batteries and set(args.batteries) != {b for _, b in splits}):
        p.error("Each requested battery must belong to a selected target")
    seeds = args.seeds or range(5)
    torch.set_num_threads(2)
    device = torch.device(args.device)
    for target, battery in splits:
        configs = (FINAL[target],) if args.suite == "final" else tuple(ABLATIONS.values())
        with np.load(fold_path(args.data, target, battery)) as fold:
            for config in configs:
                for seed in seeds:
                    path = run_path(args.out, config, target, battery, seed)
                    fit(path, fold, target, battery, config, seed, args.epochs, device, args.checkpoints)


if __name__ == "__main__":
    main()
