"""Compute SOH metrics, paired comparisons, and figures from saved predictions."""

import argparse
from itertools import product
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from configurations import ABLATIONS, COMPARE, CONFIGS, FINAL
from data import CELLS, SCORE_START, SOURCES, folds, run_path


LABELS = {"ours": "Ours", "equal": "Same heads 50:50", "no_alignment": "Without source alignment",
          "no_domain": "Without domain classification", "single_s1": "Single source 1", "single_s2": "Single source 2",
          "combined": "Source combined", "msdan": "MSDAN", "mdan": "MDAN", "multimmd": "Multi-Source MMD"}
COLORS = {"ours": "#087B65", "equal": "#8059A5", "no_alignment": "#8059A5", "no_domain": "#B55127",
          "single_s1": "#56768F", "single_s2": "#8B69B0", "combined": "#A77A42", "msdan": "#2470B0",
          "mdan": "#AF4D61", "multimmd": "#69884E"}


def metrics(y, prediction):
    error = prediction - y
    x = np.arange(len(y), dtype=float)
    slope, offset = np.polyfit(x, error, 1)
    line = slope * x + offset
    observed_slope = np.polyfit(x, y, 1)[0]
    decline = lambda v: v[:10].mean() - v[-10:].mean()
    return dict(rmse=np.sqrt(np.mean(error**2)), mae=np.abs(error).mean(), bias=error.mean(),
                centred_rmse=error.std(), slope_error=line.std(), residual_error=(error-line).std(),
                slope_ratio=np.polyfit(x, prediction, 1)[0] / observed_slope if observed_slope else np.nan,
                observed_decline=decline(y), predicted_decline=decline(prediction),
                change5_rmse=np.sqrt(np.mean((error[5:] - error[:-5])**2)),
                second_half_rmse=np.sqrt(np.mean(error[len(error)//2:]**2)))


def suite_methods(suite, target):
    final = [("ours", FINAL[target])]
    if suite == "main":
        return final + [(m, m) for m in COMPARE[target]] + ([("equal", FINAL[target])] if target != "C1" else [])
    if suite == "ablation":
        return final + list(ABLATIONS.items()) + [("equal", FINAL[target])]
    if suite == "ours":
        return final
    raise ValueError(f"Unknown evaluation suite: {suite}")


def collect(root, suite, splits, seeds, epochs):
    scores, traces = [], []
    for (target, battery), seed in product(splits, seeds):
        truth = None
        for method, config in suite_methods(suite, target):
            path = run_path(root, config, target, battery, seed)
            with np.load(path) as run:
                found = tuple(run[k].item() for k in ("target", "battery", "seed", "mode", "epochs"))
                if found != (target, battery, seed, config, epochs):
                    raise ValueError(f"{path}: unexpected run metadata {found}")
                y = run["y"][SCORE_START:].astype(float)
                if "heads" in run:
                    found = tuple(run[k].item() for k in ("align_weight", "domain_weight", "second_alignment_scale"))
                    if found != CONFIGS[config] or tuple(run["source_domains"]) != SOURCES[target]:
                        raise ValueError(f"{path}: unexpected model configuration")
                    p1, p2 = run["heads"][SCORE_START:].astype(float).T
                    w2 = np.full_like(y, 0.5) if method == "equal" else run["w2"][SCORE_START:].astype(float)
                    if not ((w2 >= 0) & (w2 <= 1)).all():
                        raise ValueError(f"{path}: invalid attention weights")
                    prediction = p1 + w2 * (p2 - p1)
                else:
                    prediction = run["prediction"][SCORE_START:].astype(float)
                    p1, p2, w2 = (np.full_like(y, np.nan) for _ in range(3))
            if truth is None:
                truth = y
            np.testing.assert_array_equal(y, truth)
            if len(y) < 20 or prediction.shape != y.shape or not np.isfinite(prediction).all():
                raise ValueError(f"{path}: invalid evaluation arrays")
            key = dict(target=target, battery=battery, seed=seed, method=method, config=config)
            scores.append(dict(**key, **metrics(y, prediction), mean_w2=float(w2.mean())))
            traces.append(pd.DataFrame(dict(**key, discharge=np.arange(SCORE_START+1, SCORE_START+1+len(y)),
                                            observed=y, predicted=prediction, dse1=p1, dse2=p2, w2=w2)))
    return pd.DataFrame(scores), pd.concat(traces, ignore_index=True) if traces else None


def rms(values):
    return np.sqrt(np.mean(values**2))


def summarize(scores, keys):
    stats = scores.groupby(keys, as_index=False).agg(runs=("rmse", "size"), rmse=("rmse", "mean"),
              mae=("mae", "mean"), bias=("bias", "mean"), level_error=("bias", rms),
              shape_error=("centred_rmse", rms), slope_error=("slope_error", rms), residual_error=("residual_error", rms),
              slope_ratio=("slope_ratio", "mean"), slope_ratio_sd=("slope_ratio", "std"),
              second_half_rmse=("second_half_rmse", "mean"), observed_decline=("observed_decline", "mean"),
              predicted_decline=("predicted_decline", "mean"), change5_rmse=("change5_rmse", "mean"),
              mean_w2=("mean_w2", "mean"))
    seed_rmse = scores.groupby([*keys, "seed"], as_index=False).rmse.mean()
    return stats.merge(seed_rmse.groupby(keys).rmse.std().rename("rmse_seed_sd"), on=keys, validate="one_to_one")


def sign_flip(values):
    d = np.asarray(values)
    signs = np.array(list(product((-1, 1), repeat=len(d))))
    return np.mean(np.abs(signs @ d) >= abs(d.sum()) - 1e-12)


def paired(scores):
    rows = []
    for target, target_scores in scores.groupby("target", sort=False):
        pair = target_scores.pivot(index=["battery", "seed"], columns="method", values="rmse")
        if "ours" not in pair:
            continue
        for rival in [m for m in pair if m != "ours"]:
            delta = pair["ours"] - pair[rival]
            by_battery = delta.groupby(level="battery").mean()
            rows.append(dict(target=target, reference="ours", comparator=rival, rmse_difference=delta.mean(),
                             ours_wins_by_run=int((delta < 0).sum()), pairs=len(delta),
                             ours_wins_by_battery=int((by_battery < 0).sum()), batteries=len(by_battery),
                             two_sided_battery_sign_flip_p=sign_flip(by_battery)))
    return pd.DataFrame(rows)


def save_figure(fig, stem):
    fig.savefig(stem.with_suffix(".png"), dpi=180)
    fig.savefig(stem.with_suffix(".pdf"))
    plt.close(fig)


def plot(traces, out, target, scope):
    cells = traces[traces.target.eq(target)].groupby("battery", sort=False)
    fig, axes = plt.subplots(1, len(cells), figsize=(4.2 * len(cells), 4.3), squeeze=False,
                             sharey=True, layout="constrained")
    for ax, (battery, cell) in zip(axes[0], cells):
        observed = cell.groupby("discharge")["observed"].mean()
        ax.plot(observed.index, observed, color="#191919", label="Observed", lw=1.8)
        for index, (method, curves) in enumerate(cell.groupby("method", sort=False)):
            mean = curves.groupby("discharge").predicted.mean()
            ax.plot(mean.index, mean, color=COLORS.get(method, plt.get_cmap("tab10")(index)),
                    label=LABELS.get(method, method), lw=1.7, ls="-" if method == "ours" else "--")
        ax.set(title=f"#{battery:02d}", xlabel="Retained discharge")
        ax.grid(alpha=0.2)
    axes[0, 0].set_ylabel("SOH")
    fig.suptitle(f"Target {target} | mean over {traces.seed.nunique()} seeds")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=min(4, len(labels)), frameon=False)
    save_figure(fig, out / f"soh_{target}_{scope}")


def attention(traces, out, target):
    selected = traces[traces.target.eq(target) & traces.method.eq("ours")]
    if selected.empty:
        return
    cells = selected.groupby("battery", sort=False)
    fig, axes = plt.subplots(1, len(cells), figsize=(4.2*len(cells), 3.55), squeeze=False,
                             sharey=True, layout="constrained")
    for ax, (battery, cell) in zip(axes[0], cells):
        w2 = cell.groupby("discharge").w2.mean()
        ax.plot(w2.index, 1-w2, color="#2470B0", label=SOURCES[target][0])
        ax.plot(w2.index, w2, color="#A5524D", label=SOURCES[target][1])
        ax.set(title=f"#{battery:02d}", xlabel="Retained discharge", ylim=(0, 1))
        ax.grid(alpha=0.2)
    axes[0, 0].set_ylabel("Attention weight")
    fig.suptitle(f"Target {target} | mean over {traces.seed.nunique()} seeds")
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, loc="outside lower center", ncol=2, frameon=False)
    save_figure(fig, out / f"attention_{target}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, default=Path("runs"))
    p.add_argument("--out", type=Path, default=Path("outputs"))
    p.add_argument("--suite", choices=("ours", "main", "ablation"), default="main")
    p.add_argument("--targets", nargs="+", choices=tuple(CELLS))
    p.add_argument("--batteries", nargs="+", type=int)
    p.add_argument("--seeds", nargs="+", type=int)
    p.add_argument("--epochs", type=int, default=500)
    args = p.parse_args()
    targets = args.targets or (["C1"] if args.suite == "ablation" else list(CELLS))
    seeds = args.seeds or range(5)
    splits = list(folds(targets, args.batteries))
    if not splits or (args.batteries and set(args.batteries) != {b for _, b in splits}):
        p.error("Each requested battery must belong to a selected target")
    if args.suite == "ablation" and targets != ["C1"]:
        p.error("The reported ablations use C1")
    args.out.mkdir(parents=True, exist_ok=True)
    scores, traces = collect(args.runs, args.suite, splits, seeds, args.epochs)
    scores.to_csv(args.out / "scores.csv", index=False)
    summarize(scores, ["target", "method"]).to_csv(args.out / "summary.csv", index=False)
    summarize(scores, ["target", "method", "battery"]).to_csv(args.out / "by_battery.csv", index=False)
    comparisons = paired(scores)
    if not comparisons.empty:
        comparisons.to_csv(args.out / "paired.csv", index=False)
    traces.to_csv(args.out / "traces.csv", index=False)
    for target in sorted(scores.target.unique()):
        plot(traces, args.out, target, args.suite)
        if args.suite in ("main", "ours"):
            attention(traces, args.out, target)


if __name__ == "__main__":
    main()
