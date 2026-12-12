#!/usr/bin/env python3
"""Predict stellar parameters with the final model (pgnn_ft, lambda_max = 0.25, 5 seeds).

Usage:
    python predict.py --data iacob                 # IACOB stars, with MAE against literature
    python predict.py --data uvespop               # UVES POP O-type stars
    python predict.py --data my_spectra.npy        # any (N, 200) array of H-alpha profiles

The input profiles must be continuum-normalized and sampled on the 200-pixel grid
6542.8-6582.8 A (see data/README.md). The output CSV has, for each spectrum, the mean and
standard deviation of the predictions of the 5 seeds.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from pgnn.config import CHECKPOINT_DIR, DATA_DIR, PARAM_NAMES
from pgnn.data import ObservedDataset
from pgnn.evaluate import evaluate_iacob
from pgnn.model import PGNNModel

ROOT = Path(__file__).resolve().parent
SEEDS = [42, 123, 2026, 7, 2024]


def load_iacob():
    """IACOB stars inside the FT26 ranges, selected as in pgnn/data.py::load_all_data."""
    raw = np.load(DATA_DIR / "iacob_halpha.npy", allow_pickle=True)
    teff, logg, r = (raw[k].astype(np.float64) for k in ("Teff", "logg", "R"))
    has_r = ~np.isnan(r) & (r > 0)
    keep = ((teff >= 30_000) & (teff <= 50_000) & (logg >= 2.9) & (logg <= 4.3)
            & (((r >= 7) & (r <= 70)) | ~has_r))
    iacob, has_r = raw[keep], has_r[keep]
    labels = {
        "teff": iacob["Teff"].astype(np.float64),
        "logg": iacob["logg"].astype(np.float64),
        "rstar": np.where(has_r, iacob["R"].astype(np.float64), np.nan),
    }
    meta = {"source": iacob["source"], "has_rstar": has_r, "star_name": iacob["star_name"]}
    return ObservedDataset(iacob["H_alpha"].astype(np.float64), labels, meta)


def load_uvespop():
    flux = np.load(DATA_DIR / "uvespop_o_halpha.npy")
    names = np.load(DATA_DIR / "uvespop_o_names.npy")
    return ObservedDataset(flux, meta={"star_name": names})


def predict(model, loader, scaler, device):
    model.eval()
    out = {k: [] for k in PARAM_NAMES}
    with torch.no_grad():
        for batch in loader:
            y = model(batch["spectrum"].to(device))
            for k in PARAM_NAMES:
                out[k].append(y[k].cpu().numpy())
    return {k: np.concatenate(v).reshape(-1) * (scaler[k]["max"] - scaler[k]["min"]) + scaler[k]["min"]
            for k, v in out.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="iacob", help="iacob, uvespop, or a path to an (N, 200) .npy")
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--out", type=Path, default=None,
                        help="output CSV (default: results/predictions_<data>.csv)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scaler = json.loads((DATA_DIR / "min_max_scaler.json").read_text())

    if args.data == "iacob":
        ds = load_iacob()
    elif args.data == "uvespop":
        ds = load_uvespop()
    else:
        flux = np.load(args.data)
        ds = ObservedDataset(flux.reshape(len(flux), -1))
    loader = DataLoader(ds, batch_size=len(ds), shuffle=False)
    name = args.data if args.data in ("iacob", "uvespop") else Path(args.data).stem

    preds, metrics = [], []
    for seed in args.seeds:
        model = PGNNModel().to(device)
        model.load_state_dict(torch.load(CHECKPOINT_DIR / f"pgnn_ft_lam025_seed{seed}.pt",
                                         map_location=device, weights_only=True))
        preds.append(predict(model, loader, scaler, device))
        if args.data == "iacob":
            metrics.append(evaluate_iacob(model, loader, scaler, device))

    table = pd.DataFrame()
    if ds.meta is not None:
        table["star_name"] = ds.meta["star_name"]
    for k in PARAM_NAMES:
        stack = np.stack([p[k] for p in preds])
        table[f"{k}_pred"] = stack.mean(axis=0)
        table[f"{k}_std"] = stack.std(axis=0)
    if ds.labels is not None:
        for k, v in ds.labels.items():
            table[f"{k}_lit"] = v

    out = args.out or ROOT / "results" / f"predictions_{name}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False, float_format="%.4f")
    print(f"{len(table)} spectra, seeds {args.seeds} -> {out}")

    if metrics:
        print("\nIACOB MAE against literature labels:")
        print(f"  {'seed':>6s} {'Teff [K]':>10s} {'log g':>8s} {'R* [Rsun]':>10s}")
        for seed, m in zip(args.seeds, metrics):
            print(f"  {seed:>6d} {m['teff']['mae']:>10.1f} {m['logg']['mae']:>8.3f} {m['rstar']['mae']:>10.2f}")
        mean = {k: np.mean([m[k]["mae"] for m in metrics]) for k in ("teff", "logg", "rstar")}
        print(f"  {'mean':>6s} {mean['teff']:>10.1f} {mean['logg']:>8.3f} {mean['rstar']:>10.2f}")


if __name__ == "__main__":
    main()
