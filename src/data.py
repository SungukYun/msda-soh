"""Build leave-one-battery-out folds from NASA battery MAT files."""

import argparse
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np


CELLS = {"C1": (5, 6, 7, 18), "C2": (29, 30, 31, 32), "C3": (45, 46, 47, 48)}
SOURCES = {"C1": ("C2", "C3"), "C2": ("C1", "C3"), "C3": ("C2", "C1")}
POINTS = 129
SCORE_START = 10
BATCH_SIZE = 16


def save_npz(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(".tmp")
    with pending.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    pending.replace(path)


def fold_path(root, target, battery):
    return root / f"{target}_B{battery:02d}.npz"


def run_path(root, method, target, battery, seed):
    return root / f"{target}_B{battery:02d}_s{seed}_{method}.npz"


def folds(targets, batteries=None):
    for target in targets:
        for battery in CELLS[target]:
            if batteries is None or battery in batteries:
                yield target, battery


def read_battery(path):
    import pandas as pd
    from scipy.io import loadmat

    records = loadmat(path, simplify_cells=True)[path.stem]["cycle"]
    discharges = [record for record in records if record["type"] == "discharge"]
    starts = [datetime(*map(int, record["time"][:5])) + timedelta(seconds=float(record["time"][5]))
              for record in discharges]
    hours = np.array([0.0] + [(end - start).total_seconds() / 3600 for start, end in zip(starts, starts[1:])])
    if np.any(hours[1:] <= 0):
        raise ValueError(f"{path}: discharge starts are out of order")
    fields = ("Time", "Voltage_measured", "Current_measured", "Temperature_measured")
    profiles, labels, kept = [], [], []
    for index, record in enumerate(discharges, start=1):
        data = record["data"]
        cap = float(np.atleast_1d(data.get("Capacity", np.nan))[0])
        frame = pd.DataFrame({f: np.atleast_1d(np.asarray(data[f], dtype=float)) for f in fields})
        frame = frame.dropna().sort_values("Time").drop_duplicates("Time")
        if cap <= 0.1 or len(frame) < 10:
            continue
        if not np.isfinite(cap):
            raise ValueError(f"{path}: missing capacity at discharge {index}")
        elapsed = frame.Time.to_numpy() - frame.Time.iloc[0]
        grid = np.linspace(0.0, elapsed[-1], POINTS)
        vit = [np.interp(grid, elapsed, frame[field]) for field in fields[1:]]
        profiles.append(np.stack([np.full(POINTS, index, dtype=float), *vit], axis=1))
        labels.append(cap)
        kept.append(index - 1)
    return np.asarray(profiles), np.asarray(labels, dtype=np.float32) / 2.0, hours[kept]


def make_fold(data, target, battery):
    source_groups = [CELLS[source][:-1] for source in SOURCES[target]]
    pool = tuple(b for b in CELLS[target] if b != battery)
    train = np.concatenate([data[b][0] for b in (*source_groups[0], *source_groups[1], *pool)])
    lower, upper = train[:, :, 1:].min(axis=(0, 1)), train[:, :, 1:].max(axis=(0, 1))
    if np.any(upper <= lower):
        raise ValueError(f"{target} #{battery:02d}: degenerate normalisation range")

    def inputs(group):
        x = np.concatenate([data[b][0] for b in group])
        x[:, :, 0] /= 200.0
        x[:, :, 1:] = (x[:, :, 1:] - lower) / (upper - lower)
        x = x.astype(np.float32)
        gaps = np.concatenate([data[b][2] for b in group])
        channel = (np.log1p(gaps) / np.log1p(24.0)).astype(x.dtype)
        return np.concatenate((x, np.broadcast_to(channel[:, None, None], (*x.shape[:2], 1))), axis=-1)

    return dict(s1_x=inputs(source_groups[0]), s2_x=inputs(source_groups[1]),
                s1_y=np.concatenate([data[b][1] for b in source_groups[0]]),
                s2_y=np.concatenate([data[b][1] for b in source_groups[1]]),
                t_x=inputs(pool), test_x=inputs((battery,)), test_y=data[battery][1],
                gap_hours=data[battery][2], target=target, battery=battery, source_domains=SOURCES[target],
                vit_min=lower, vit_max=upper, target_pool=pool)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mat-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("data/prepared"))
    args = parser.parse_args()
    data = {b: read_battery(args.mat_dir / f"B{b:04d}.mat") for b in sum(CELLS.values(), ())}
    for target, battery in folds(CELLS):
        path = fold_path(args.out, target, battery)
        save_npz(path, **make_fold(data, target, battery))
        print(path)


if __name__ == "__main__":
    main()
