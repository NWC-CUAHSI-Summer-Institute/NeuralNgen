"""
Export the inputs of Figure 3 ("Inside the score") from trained checkpoints.

For every gauge and every model run, writes   <out_dir>/<gauge>_<model>.npz   with
    yc    : (C, T)  unrouted catchment runoff depth over the evaluation period
    alpha : (C,)    area weights A_c / A_g
    yg    : (T,)    observed gauge depth over the same days
    dates : (T,)    the days, as numpy datetime64
Depths are in mm per time step (mm/day for the daily CatchmentLSTM output).

Catchment predictions are produced exactly as in training: hourly forcings ->
CatchmentLSTM -> per-gauge de-normalization (q_mean, q_std) -> clamp >= 0.
They are then converted from gauge-equivalent discharge (m3/s) to depth over
the gauge drainage area, so that the area-weighted mean of yc equals the
gauge depth scale used for yg.

Usage (from the directory that contains NeuralNGEN/, i.e. /bighome/hdagne1):
    python NeuralNGEN/scripts/export_fig3_data.py \
        --run MSE=NeuralNGEN/runs/scoring_rule_multi_mse \
        --run CRPS-Q=NeuralNGEN/runs/scoring_rule_multi_fdc \
        --run CRPS-dQ=NeuralNGEN/runs/scoring_rule_multi_rfl \
        --run CRPS-Q+dQ=NeuralNGEN/runs/scoring_rule_multi_both \
        --out NeuralNGEN/fig3_data --gpu 0
Optional: --gauges 01413500 01435000 ...   (default: every gauge in the checkpoint)
          --warmup_days 60                  (LSTM spin-up before each chunk)
          --chunk_days 180                  (days per forward pass)
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

try:
    from NeuralNGEN.src.dataset.multi_gauge_batcher import GaugeHandle
    from NeuralNGEN.src.models.catchment_lstm import CatchmentLSTM
except ImportError:
    from src.dataset.multi_gauge_batcher import GaugeHandle
    from src.models.catchment_lstm import CatchmentLSTM

SECONDS_PER_DAY = 86400.0


def load_run(run_dir: Path, device):
    ckpt = torch.load(run_dir / "model_final.pt", map_location=device, weights_only=False)
    cfg = ckpt["config"]
    model = CatchmentLSTM(
        dynamic_size=len(cfg["dynamic_inputs"]),
        static_size=len(cfg["static_attributes"]),
        hidden_size=cfg.get("hidden_size", 64),
        num_layers=cfg.get("num_layers", 2),
        dropout_p=cfg.get("dropout", 0.2),
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    norm = {k: torch.as_tensor(ckpt[k], dtype=torch.float32, device=device)
            for k in ("dyn_mean", "dyn_std", "stat_mean", "stat_std")}
    return model, norm, ckpt["q_stats"], cfg, list(ckpt.get("gauge_ids", ckpt["q_stats"].keys()))


def predict_catchments(model, norm, dyn, static, q_mean, q_std, n_days,
                       warmup_days, chunk_days, device):
    """Daily catchment predictions (C, n_days) in physical gauge units (m3/s).

    dyn covers warmup_days + n_days whole days of hourly forcing. Each chunk is
    preceded by warmup_days of spin-up because CatchmentLSTM.forward re-initializes
    its state from the static attributes on every call; spin-up days are discarded.
    """
    dyn_t = torch.as_tensor(dyn, dtype=torch.float32, device=device)
    dyn_t = torch.clamp((dyn_t - norm["dyn_mean"]) / norm["dyn_std"], -10, 10)
    st = torch.as_tensor(static, dtype=torch.float32, device=device)
    st = torch.clamp((st - norm["stat_mean"]) / norm["stat_std"], -10, 10)

    out = []
    with torch.no_grad():
        for d0 in range(0, n_days, chunk_days):
            d1 = min(d0 + chunk_days, n_days)
            h_start = d0 * 24                      # warm-up starts here (offset by warmup_days)
            h_end = (warmup_days + d1) * 24
            pred = model(dyn_t[:, h_start:h_end, :], st)         # (C, warmup + d1 - d0)
            out.append(pred[:, warmup_days:].cpu().numpy())
    pred_norm = np.concatenate(out, axis=1)
    return np.clip(pred_norm * q_std + q_mean, 0.0, None)


def export_gauge(gid, handle, runs, test_start, test_end, warmup_days, chunk_days, device):
    days = pd.date_range(test_start.normalize(), test_end.normalize(), freq="D", inclusive="left")
    first = handle.date_to_idx(days[0] - pd.Timedelta(days=warmup_days))
    if handle.time_index[first] != days[0] - pd.Timedelta(days=warmup_days):
        raise ValueError(f"{gid}: forcing record does not cover the warm-up period at hour 00")
    n_hours = (warmup_days + len(days)) * 24
    if first + n_hours > len(handle.time_index):
        raise ValueError(f"{gid}: forcing record ends before the evaluation period")
    dyn = handle._dyn[:, first:first + n_hours, :]

    area_km2 = handle.areas.astype(np.float64)
    a_g = area_km2.sum()
    alpha = area_km2 / a_g
    to_mm_per_day = SECONDS_PER_DAY / (a_g * 1e6) * 1e3          # m3/s over A_g -> mm/day
    yg = handle._daily_q.reindex(days).values.astype(np.float64) * to_mm_per_day

    results = {}
    for name, (model, norm, q_stats, _, _) in runs.items():
        if gid not in q_stats:
            continue
        q_mean, q_std = q_stats[gid]
        qc = predict_catchments(model, norm, dyn, handle.static, q_mean, q_std,
                                len(days), warmup_days, chunk_days, device)
        results[name] = dict(yc=qc * to_mm_per_day, alpha=alpha, yg=yg,
                             dates=days.values.astype("datetime64[D]"))
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", action="append", required=True,
                   help="MODEL=RUN_DIR, e.g. CRPS-Q+dQ=runs/scoring_rule_multi_both")
    p.add_argument("--out", required=True)
    p.add_argument("--gauges", nargs="*", default=None)
    p.add_argument("--warmup_days", type=int, default=60)
    p.add_argument("--chunk_days", type=int, default=180)
    p.add_argument("--gpu", default=None)
    args = p.parse_args()

    device = torch.device(f"cuda:{args.gpu}" if args.gpu is not None and torch.cuda.is_available()
                          else "cpu")
    runs = {}
    for spec in args.run:
        name, path = spec.split("=", 1)
        runs[name] = load_run(Path(path), device)
        print(f"loaded {name} from {path}")

    cfg = next(iter(runs.values()))[3]
    test_start = pd.Timestamp(cfg.get("test_start_date", "2018-01-01"))
    test_end = pd.Timestamp(cfg.get("test_end_date", "2023-01-31"))
    gauges = args.gauges or sorted(set().union(*[set(r[4]) for r in runs.values()]))

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    failed = []
    for i, gid in enumerate(gauges, 1):
        try:
            handle = GaugeHandle(gid, cfg["gauges_root"], cfg["streamflow_dir"],
                                 cfg["dynamic_inputs"], cfg["static_attributes"])
            res = export_gauge(gid, handle, runs, test_start, test_end,
                               args.warmup_days, args.chunk_days, device)
            for name, d in res.items():
                np.savez_compressed(out_dir / f"{gid}_{name}.npz", **d)
            print(f"[{i}/{len(gauges)}] {gid}: {handle.n_catchments} catchments, "
                  f"{len(res)} models")
            del handle
        except Exception as e:
            failed.append((gid, str(e)))
            print(f"[{i}/{len(gauges)}] {gid}: FAILED - {e}")
    if failed:
        pd.DataFrame(failed, columns=["gauge", "error"]).to_csv(out_dir / "failed.csv", index=False)
    print(f"done: {len(gauges) - len(failed)} gauges exported to {out_dir}")


if __name__ == "__main__":
    main()