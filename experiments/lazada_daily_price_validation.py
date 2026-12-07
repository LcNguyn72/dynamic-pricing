"""Lazada daily price timing and validation-checkpoint experiments.

Run from the repository root:
    python -m experiments.lazada_daily_price_validation --workers 3

The output directory must be new. Set --output to keep a separate rerun.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch

from experiments.forecast_torch import SequenceForecaster


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "crawler" / "data" / "daily_product_info.csv"
OUTPUT = ROOT / "experiments" / "report" / "lazada_daily_price_validation"
START = pd.Timestamp("2026-10-12")
TRAIN_END = pd.Timestamp("2026-11-09")
VAL_END = pd.Timestamp("2026-11-15")
TEST_END = pd.Timestamp("2026-11-22")
SEEDS = (42, 123, 456, 789, 1024)
RATES = {"lstm": 0.0003, "transformer": 0.001}
PRICE_MODES = ("same_day", "previous_day")
RULES = ("rmse", "median_ae")
EPOCHS = 80
BATCH = 256


@dataclass
class Dataset:
    keys: pd.DataFrame
    history: np.ndarray
    calendar: np.ndarray
    price_z: np.ndarray
    sku: np.ndarray
    target_z: np.ndarray
    mean_q: np.ndarray
    sd_q: np.ndarray
    sku_count: int


def load_windows(path: Path) -> Dataset:
    rows = pd.read_csv(path, dtype={"id": str}, parse_dates=["crawl_date"])
    rows = rows.rename(columns={"id": "sku", "crawl_date": "date", "daily_sold": "qty"})
    for col in ("qty", "price"):
        rows[col] = pd.to_numeric(rows[col], errors="coerce")
    valid = rows["date"].between(START, TEST_END) & rows["qty"].ge(0) & rows["price"].gt(0)
    valid &= np.isfinite(rows["qty"]) & np.isfinite(rows["price"]) & rows["sku"].notna()
    rows = rows.loc[valid].drop_duplicates(["sku", "date"], keep="last")
    rows = rows.sort_values(["sku", "date"]).reset_index(drop=True)
    rows["log_q"] = np.log1p(rows["qty"])
    rows["log_p"] = np.log(rows["price"])
    train = rows.loc[rows["date"] <= TRAIN_END]
    stats = train.groupby("sku")[["log_q", "log_p"]]
    means = stats.mean()
    stds = stats.std(ddof=0).where(lambda s: s > 1e-8, 1.0)
    for key in ("q", "p"):
        rows["mean_" + key] = rows["sku"].map(means["log_" + key])
        rows["sd_" + key] = rows["sku"].map(stds["log_" + key])
        rows[key + "_z"] = (rows["log_" + key] - rows["mean_" + key]) / rows["sd_" + key]
    observed = rows.set_index(["sku", "date"])
    lagged = []
    for lag in range(7, 0, -1):
        previous = pd.MultiIndex.from_arrays([rows["sku"], rows["date"] - pd.Timedelta(days=lag)])
        values = observed.reindex(previous)
        lagged.append(values[["q_z", "p_z"]].to_numpy())
        if lag == 1:
            rows["previous_price"] = values["price"].to_numpy()
    history = np.stack(lagged, axis=1)
    complete = np.isfinite(history).all(axis=(1, 2))
    has_train_window = rows.loc[complete & rows["date"].le(TRAIN_END), "sku"].unique()
    roster = sorted(set(has_train_window) & set(stats.size().loc[lambda s: s >= 14].index))
    use = complete & rows["sku"].isin(roster)
    history = history[use].astype(np.float32)
    data = rows.loc[use].reset_index(drop=True)
    dates = data["date"].dt
    weekday = 2 * np.pi * dates.dayofweek / 7
    month = 2 * np.pi * (dates.month - 1) / 12
    trend = (data["date"] - START).dt.days / ((TRAIN_END - START).days + 1)
    calendar = np.column_stack((np.sin(weekday), np.cos(weekday), np.sin(month), np.cos(month), trend))
    keys = data[["sku", "date", "qty", "price", "previous_price"]].copy()
    keys["split"] = np.select([keys.date.le(TRAIN_END), keys.date.le(VAL_END)], ["train", "validation"], default="test")
    keys["changed"] = keys.price.ne(keys.previous_price)
    counts = keys["split"].value_counts().to_dict()
    if counts != {"train": 2955, "validation": 692, "test": 469} or len(roster) != 140:
        raise ValueError(f"Input differs from the archived cohort: {counts}, {len(roster)} eligible SKUs")
    return Dataset(keys, history, calendar.astype(np.float32), data.p_z.to_numpy(np.float32),
                   pd.Categorical(data.sku, categories=roster).codes.astype(np.int64),
                   data.q_z.to_numpy(np.float32), data.mean_q.to_numpy(), data.sd_q.to_numpy(), len(roster))


def errors(actual, predicted):
    residual = np.asarray(predicted, dtype=np.float64) - actual
    if not np.isfinite(residual).all():
        raise FloatingPointError("A forecast is not finite")
    absolute = np.abs(residual)
    return {"mae": float(absolute.mean()), "rmse": float(np.sqrt(np.mean(residual**2))),
            "median_ae": float(np.median(absolute))}


def fit_run(source, scratch, architecture, price_mode, seed):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    permutation_rng = torch.Generator().manual_seed(seed)
    data = load_windows(source)
    current = data.price_z if price_mode == "same_day" else data.history[:, -1, 1]
    auxiliary = np.column_stack((current, data.calendar))
    inputs = tuple(torch.from_numpy(a) for a in (data.history, auxiliary, data.sku))
    target = torch.from_numpy(data.target_z)
    train, val, test = [np.flatnonzero(data.keys.split == s) for s in ("train", "validation", "test")]
    y_val = data.keys.qty.to_numpy()[val]
    spike = y_val == 600
    if spike.sum() != 1:
        raise ValueError("Expected one validation observation with 600 units")
    model = SequenceForecaster(architecture, 7, 2, 6, hidden_dim=32, transformer_dim=32,
                               transformer_layers=2, transformer_heads=4, dropout=0.1,
                               sku_count=data.sku_count, sku_embedding_dim=8)
    n_params = sum(p.numel() for p in model.parameters())
    if n_params != {"lstm": 7265, "transformer": 20129}[architecture]:
        raise ValueError(f"Unexpected parameter count: {n_params}")
    optimizer = torch.optim.Adam(model.parameters(), lr=RATES[architecture])

    def predict(indices):
        model.eval()
        with torch.inference_mode():
            z = model(*(a[indices] for a in inputs)).numpy().astype(np.float64)
        return np.maximum(0.0, np.expm1(z * data.sd_q[indices] + data.mean_q[indices]))

    curves, val_forecasts, selected = [], [], {}
    for epoch in range(1, EPOCHS + 1):
        model.train()
        order = train[torch.randperm(len(train), generator=permutation_rng).numpy()]
        for batch in np.array_split(order, np.arange(BATCH, len(order), BATCH)):
            optimizer.zero_grad()
            predicted = model(*(a[batch] for a in inputs))
            loss = torch.nn.functional.mse_loss(predicted, target[batch])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
        yhat = predict(val)
        val_forecasts.append(yhat)
        scores = errors(y_val, yhat)
        squares = (yhat - y_val)**2
        scores["spike_sse_pct"] = 100 * float(squares[spike].sum() / squares.sum())
        curves.append({"epoch": epoch, **scores})
        ranks = {"rmse": (scores["rmse"], epoch),
                 "median_ae": (scores["median_ae"], scores["mae"], epoch)}
        for rule, rank in ranks.items():
            if rule not in selected or rank < selected[rule][0]:
                selected[rule] = (rank, epoch, deepcopy(model.state_dict()))

    run_id = f"{architecture}_{price_mode}_{seed}"
    np.savez_compressed(scratch / f"{run_id}.npz", predictions=np.stack(val_forecasts))
    identity = {"model": architecture, "price_mode": price_mode, "seed": seed}
    curve = pd.DataFrame(curves).assign(**identity)
    test_keys = data.keys.iloc[test].reset_index(drop=True)
    results, forecasts = [], []
    for rule in RULES:
        _, epoch, state = selected[rule]
        model.load_state_dict(state)
        yhat = predict(test)
        forecasts.append(test_keys.assign(prediction=yhat, rule=rule, epoch=epoch, **identity))
        val_metrics = {f"val_{key}": value for key, value in curves[epoch - 1].items() if key != "epoch"}
        for subset, mask in (("all", np.ones(len(test), dtype=bool)), ("changed", test_keys.changed.to_numpy())):
            results.append({**identity, "rule": rule, "epoch": epoch, "subset": subset, "n": int(mask.sum()),
                            **val_metrics, **errors(test_keys.qty.to_numpy()[mask], yhat[mask])})
    print(f"{run_id}: epochs RMSE={selected['rmse'][1]}, MedianAE={selected['median_ae'][1]}", flush=True)
    return curve, pd.DataFrame(results), pd.concat(forecasts, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() or args.workers < 1:
        parser.error("Choose a new output directory and at least one worker.")
    output.parent.mkdir(parents=True, exist_ok=True)
    data = load_windows(args.source)
    print(data.keys.groupby("split").agg(n=("sku","size"), changed=("changed","sum")), flush=True)
    with TemporaryDirectory(dir=output.parent, prefix=".lazada_daily_") as temp:
        directory = Path(temp) / "results"
        raw = directory / "validation_predictions"
        raw.mkdir(parents=True)
        data.keys.to_csv(directory / "window_keys.csv", index=False)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(fit_run, args.source, raw, arch, mode, seed)
                       for arch, mode, seed in product(RATES, PRICE_MODES, SEEDS)]
            runs = [f.result() for f in futures]
        curve, scores, predictions = [pd.concat(pieces, ignore_index=True) for pieces in zip(*runs)]
        curve.to_csv(directory / "validation_curves.csv", index=False)
        scores.to_csv(directory / "results_by_seed.csv", index=False)
        predictions.to_csv(directory / "test_predictions.csv.gz", index=False, compression="gzip")
        summary = scores.groupby(["model", "price_mode", "rule", "subset"], as_index=False).agg(
            n=("n", "first"), seeds=("seed", "nunique"), mae=("mae", "mean"), mae_sd=("mae", "std"),
            rmse=("rmse", "mean"), rmse_sd=("rmse", "std"), val_spike_sse_pct=("val_spike_sse_pct", "mean"))
        summary.to_csv(directory / "summary.csv", index=False)
        meta = {"input_sha256": sha256(args.source.read_bytes()).hexdigest(),
                "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
                "model_sha256": sha256((ROOT / "experiments/forecast_torch.py").read_bytes()).hexdigest(),
                "python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
                "pandas": pd.__version__, "device": "cpu", "seeds": SEEDS, "epochs": EPOCHS, "batch": BATCH,
                "lr": RATES, "head": "Softplus on train-standardized per-SKU log1p units",
                "scale": "population SD, use 1 when SD <= 1e-8",
                "validation_archive": "Each NPZ is [epoch starting at 1, row in window_keys filtered to validation].",
                "epoch_selection": "All 80 epochs; RMSE or (median AE, MAE), earliest epoch on ties."}
        (directory / "manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        directory.rename(output)


if __name__ == "__main__":
    main()

