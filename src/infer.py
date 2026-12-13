"""Predict SOH from a saved model and a prepared fold, or a five-channel NPY array."""

import argparse
from pathlib import Path

import numpy as np
import torch

from data import POINTS, save_npz
from model import MSDA, predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    device = torch.device(args.device)
    torch.set_num_threads(2)
    state = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model = MSDA(channels=state["channels"]).to(device)
    model.load_state_dict(state["state_dict"])
    model.eval()
    if args.inputs.suffix == ".npz":
        with np.load(args.inputs) as fold:
            if (fold["target"].item(), fold["battery"].item()) != (state["target"], state["battery"]):
                parser.error("The prepared fold must match the checkpoint's target and battery")
            x = fold["test_x"]
    else:
        x = np.load(args.inputs)
    if x.ndim != 3 or x.shape[1:] != (POINTS, state["channels"]):
        parser.error(f"Expected N x {POINTS} x {state['channels']} inputs")
    heads, weights = predict(model, state["source_means"], torch.as_tensor(x, dtype=torch.float32, device=device))
    heads, w2 = heads.cpu().numpy(), weights.cpu().numpy()
    soh = heads[:, 0] + w2 * (heads[:, 1] - heads[:, 0])
    save_npz(args.out, prediction=soh, heads=heads, w2=w2, source_domains=state["source_domains"])


if __name__ == "__main__":
    main()
