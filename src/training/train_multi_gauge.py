"""
Multi-gauge training of the shared CatchmentLSTM (Methods: Spatiotemporal Batching, Training Scenarios,
Loss Functions).

One LSTM maps the daily forcing and static attributes of every catchment to its runoff depth y_c(t)
in mm/day (Eq. 1). A batch B holds G_b gauges and T_b consecutive days after day t0 (Eq. 3). For every
gauge of the batch the network is run for all its contributing catchments, and the loss of the chosen
scenario is evaluated in mm/day against the gauge runoff depth y_g(t) (Eq. 2):

    loss_type   mse | mae_q | mae_qdq | crps_q | crps_dq | crps_qdq      (Eqs. 5, 6a, 6c, 11a, 11b, 11c)

The network is run from a zero state over `warmup_days` days before t0 and over day t0 itself, which
provides the previous day of the first difference. Only days t0+1 ... t0+T_b enter the loss.

No gauge statistics are used. Inputs are normalised with global statistics, and the output is scaled
with one global mean and standard deviation of the pooled training observations (stored in the model).
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.optim as optim

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, *args, **kwargs):
        return iterable

from src.dataset.multi_gauge_batcher import MultiGaugeBatcher
from src.models.catchment_lstm import CatchmentLSTM
from src.losses.scenario_losses import scenario_loss, LOSS_TYPES


def _global_stats(batcher, train_start, train_end, n_catch_per_gauge=10, seed=0):
    """Global mean/std of the daily forcing (from a sample of catchments), of the static attributes
    (all catchments) and of the pooled gauge runoff depth (mm/day) over the training period."""
    rng = np.random.default_rng(seed)
    n_dyn = next(iter(batcher.handles.values()))._dyn.shape[-1]
    s1, s2, n = np.zeros(n_dyn), np.zeros(n_dyn), 0
    statics, obs = [], []
    for gid in batcher.gauge_ids:
        h = batcher.handles[gid]
        a, b = h.day_to_idx(train_start), h.day_to_idx(train_end)
        sel = rng.choice(h.n_catchments, size=min(n_catch_per_gauge, h.n_catchments), replace=False)
        x = h._dyn[sel, a:b, :].reshape(-1, n_dyn).astype(np.float64)
        x = x[~np.isnan(x).any(1)]
        s1 += x.sum(0)
        s2 += (x ** 2).sum(0)
        n += len(x)
        statics.append(h.static)
        obs.append(h.obs_depth.values[a:b])
    dyn_mean = s1 / n
    dyn_std = np.sqrt(np.maximum(s2 / n - dyn_mean ** 2, 0.0)) + 1e-8
    st = np.concatenate(statics, axis=0)
    obs = np.concatenate(obs)
    return (dyn_mean.astype(np.float32), dyn_std.astype(np.float32),
            st.mean(0).astype(np.float32), (st.std(0) + 1e-8).astype(np.float32),
            float(np.nanmean(obs)), float(np.nanstd(obs)))


def train_multi_gauge(cfg, device: torch.device, run_dir: Path):
    loss_type = cfg.loss_type
    assert loss_type in LOSS_TYPES, f"unknown loss_type: {loss_type} (use one of {LOSS_TYPES})"
    lambda_q = float(cfg.get("lambda_q", 1.0))
    lambda_dq = float(cfg.get("lambda_dq", 1.0))
    print(f"=== Multi-gauge training, loss_type={loss_type}, lambda_q={lambda_q}, lambda_dq={lambda_dq}, device={device} ===")

    clusters_df = pd.read_csv(cfg.clusters_file, dtype={"gauge_id": str})
    clusters = dict(zip(clusters_df["gauge_id"], clusters_df["Clusters"]))
    gauge_ids = [g for g in cfg.basins if g in clusters]
    print(f"Basin list: {len(cfg.basins)} gauges, {len(gauge_ids)} with a cluster, "
          f"{clusters_df['Clusters'].nunique()} clusters in the file")

    batcher = MultiGaugeBatcher(
        gauge_ids=gauge_ids, clusters=clusters,
        gauges_root=cfg.gauges_root, streamflow_dir=cfg.streamflow_dir,
        dynamic_inputs=cfg.dynamic_inputs, static_attributes=cfg.static_attributes,
        seed=cfg.get("seed", 42),
    )

    train_start = pd.Timestamp(cfg.train_start_date)
    train_end = pd.Timestamp(cfg.train_end_date)
    n_dyn, n_static = len(cfg.dynamic_inputs), len(cfg.static_attributes)
    T_b = int(cfg.get("window_days", 30))
    G_b = int(cfg.get("spatial_length", 4))
    warmup = int(cfg.get("warmup_days", 365))

    # gauges with too few training observations are dropped
    excluded = []
    for gid in list(batcher.gauge_ids):
        h = batcher.handles[gid]
        a, b = h.day_to_idx(train_start), h.day_to_idx(train_end)
        if np.sum(~np.isnan(h.obs_depth.values[a:b])) < 100:
            excluded.append(gid)
    for gid in excluded:
        batcher.gauge_ids.remove(gid)
        del batcher.handles[gid]
        for lst in batcher.cluster_to_gauges.values():
            if gid in lst:
                lst.remove(gid)
    print(f"Excluded {len(excluded)} gauges with fewer than 100 training observations; "
          f"{len(batcher.gauge_ids)} gauges remain")

    dyn_mean, dyn_std, stat_mean, stat_std, y_mean, y_std = _global_stats(batcher, train_start, train_end)
    print(f"Global output scale: y_mean={y_mean:.4f} mm/day, y_std={y_std:.4f} mm/day")
    # gauges with the largest mean observed depth; a very large value usually means that the summed
    # catchment area A_g does not match the area that drains to the gauge
    means = {g: float(np.nanmean(batcher.handles[g].obs_depth.values)) for g in batcher.gauge_ids}
    top = sorted(means, key=means.get, reverse=True)[:5]
    print("Largest mean observed depth (mm/day): " + ", ".join(f"{g}={means[g]:.1f}" for g in top)
          + f"; gauges above 10 mm/day: {sum(v > 10 for v in means.values())}")

    torch.manual_seed(cfg.get("seed", 42))
    model = CatchmentLSTM(
        dynamic_size=n_dyn, static_size=n_static,
        hidden_size=cfg.get("hidden_size", 128), num_layers=cfg.get("num_layers", 2),
        dropout_p=cfg.get("dropout", 0.2), y_mean=y_mean, y_std=y_std,
    ).to(device)
    optimizer = optim.Adam(model.parameters(), lr=cfg.get("learning_rate", 1e-3))
    grad_clip = float(cfg.get("grad_clip", 1.0))
    steps_per_epoch = cfg.get("steps_per_epoch", 500)

    dm, ds_ = torch.tensor(dyn_mean, device=device), torch.tensor(dyn_std, device=device)
    sm, ss = torch.tensor(stat_mean, device=device), torch.tensor(stat_std, device=device)

    diag = 0
    n_bad = 0
    epoch_pbar = tqdm(range(cfg.num_epochs), desc="Epochs", unit="epoch")
    for epoch in epoch_pbar:
        model.train()
        run_loss, run_q, run_dq, n_q, n_dq, n_steps = 0.0, 0.0, 0.0, 0, 0, 0
        for step in tqdm(range(steps_per_epoch), desc=f"Epoch {epoch:02d} steps", unit="step", leave=False):
            batch = batcher.get_batch(G_b, T_b, warmup, train_start, train_end)

            xd, xs, yg_rows, n_c, alphas = [], [], [], [], []
            valid = []
            for gid in batch["selected_gauges"]:
                obs = batch["per_gauge_obs"][gid]
                if np.sum(~np.isnan(obs)) < 10:
                    continue
                dyn = torch.as_tensor(batch["per_gauge_dyn"][gid], dtype=torch.float32, device=device)
                st = torch.as_tensor(batch["per_gauge_static"][gid], dtype=torch.float32, device=device)
                xd.append(torch.clamp((dyn - dm) / ds_, -10, 10))
                xs.append(torch.clamp((st - sm) / ss, -10, 10))
                yg_rows.append(torch.as_tensor(np.array(obs), dtype=torch.float32, device=device))
                a = torch.as_tensor(batch["per_gauge_areas"][gid], dtype=torch.float32, device=device)
                alphas.append(a / a.sum())                       # alpha_c = A_c / A_g (Eq. 2)
                n_c.append(dyn.shape[0])
                valid.append(gid)
            if not valid:
                continue

            pred = model(torch.cat(xd, 0), torch.cat(xs, 0))     # (catchments in batch, days), mm/day
            if not torch.isfinite(pred).all():
                n_bad += 1
                bad = [g for g, p_ in zip(valid, torch.split(pred, n_c, dim=0)) if not torch.isfinite(p_).all()]
                if n_bad <= 5 or n_bad % 100 == 0:
                    print(f"\n!!! non-finite prediction at epoch {epoch} step {step}, gauges {bad} "
                          f"(parameters finite: {all(torch.isfinite(q).all().item() for q in model.parameters())})")
                if n_bad >= 200:
                    raise RuntimeError("200 batches with non-finite predictions; the weights are probably NaN. "
                                       "Check the gauges listed above and the learning rate.")
                continue
            yc_list = [p[:, -(T_b + 1):] for p in torch.split(pred, n_c, dim=0)]
            yg = torch.stack(yg_rows, 0)                         # (gauges, T_b + 1), mm/day

            optimizer.zero_grad()
            loss, parts = scenario_loss(loss_type, yc_list, alphas, yg, lambda_q, lambda_dq)
            if not loss.requires_grad:                          # no valid (gauge, day) pair in this batch
                continue
            if not torch.isfinite(loss):
                if diag < 5:
                    diag += 1
                    print(f"\n!!! NaN/Inf loss at epoch {epoch} step {step}, gauges {valid}")
                continue
            loss.backward()
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            if not torch.isfinite(gnorm):                       # never step with a non-finite gradient
                optimizer.zero_grad()
                n_bad += 1
                if n_bad <= 5 or n_bad % 100 == 0:
                    print(f"\n!!! non-finite gradient at epoch {epoch} step {step}, gauges {valid}; step skipped")
                continue
            optimizer.step()

            run_loss += loss.item()
            if parts["Q"] is not None:
                run_q += parts["Q"]; n_q += 1
            if parts["dQ"] is not None:
                run_dq += parts["dQ"]; n_dq += 1
            n_steps += 1

        avg = run_loss / n_steps if n_steps else float("nan")
        msg = f"[Epoch {epoch:02d}] avg_loss={avg:.5f}"
        if n_q and n_dq:
            msg += f" (Q={run_q / n_q:.5f}, dQ={run_dq / n_dq:.5f})"
        msg += f" ({n_steps}/{steps_per_epoch} valid steps, {n_bad} non-finite batches so far)"
        print(msg)
        if hasattr(epoch_pbar, "set_postfix"):
            epoch_pbar.set_postfix(avg_loss=f"{avg:.5f}")

    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state": model.state_dict(),
        "dyn_mean": dyn_mean, "dyn_std": dyn_std,
        "stat_mean": stat_mean, "stat_std": stat_std,
        "gauge_ids": batcher.gauge_ids,
        "config": cfg.as_dict(),
        "loss_type": loss_type,
    }, run_dir / "model_final.pt")
    print("Saved to", run_dir / "model_final.pt")






# """
# Multi-gauge training of a single catchment-scale LSTM with area-weighted aggregation.

# Each gauge's catchment predictions are de-normalized, area-weighted and aggregated
# into one series in the gauge's standardized space, and the loss compares them with
# the gauge observation. No routing model is used in training.

# Loss scenarios (config key `loss_type`):
#   "mse"  : MSE baseline. Pointwise squared error between the area-weighted aggregate
#            and the gauge observation (Eq. 8a-b).
#   "mae"  : MAE control. Pointwise absolute error between the area-weighted aggregate
#            and the gauge observation (Eq. 8c). Same norm as the CRPS, but scores only
#            the aggregate.
#   "mae_all": MAE-Q+dQ control. fdc_weight * MAE of the aggregate flow magnitudes +
#            rfl_weight * MAE of its first differences (Eq. 8d). Control for "both".
#   "fdc"  : CRPS-Q. CRPS scoring rule (Vrugt, 2024, Eq. 36-37) with the gauge's
#            catchments as area-weighted ensemble members, scored against the
#            observation at each time step (Eq. 9a).
#   "rfl"  : CRPS-dQ. Same CRPS scoring rule applied to first differences computed
#            within each catchment series and the gauge series (Eq. 9b).
#   "both" : CRPS-Q+dQ. fdc_weight * CRPS-Q + rfl_weight * CRPS-dQ (Eq. 9c).
# fdc_weight and rfl_weight (lambda_1, lambda_2) are shared by "both" and "mae_all".
# """
# from pathlib import Path
# import numpy as np
# import pandas as pd
# import torch
# import torch.optim as optim

# try:
#     from tqdm import tqdm
# except ImportError:
#     def tqdm(iterable, *args, **kwargs):
#         return iterable

# from NeuralNGEN.src.dataset.multi_gauge_batcher import MultiGaugeBatcher
# from NeuralNGEN.src.models.catchment_lstm import CatchmentLSTM
# from NeuralNGEN.src.losses import scoring_rules_Vrugt as vrugt

# LOSS_TYPES = ("mse", "mae", "mae_all", "fdc", "rfl", "both")


# def pointwise_mse(pred_agg: torch.Tensor, q_obs: torch.Tensor) -> torch.Tensor:
#     """Eq. 8b: mean squared error of the area-weighted aggregate, NaN observations masked."""
#     mask = ~torch.isnan(q_obs)
#     if mask.sum() == 0:
#         return torch.tensor(0.0, device=pred_agg.device)
#     return ((pred_agg[mask] - q_obs[mask]) ** 2).mean()


# def pointwise_mae(pred_agg: torch.Tensor, q_obs: torch.Tensor) -> torch.Tensor:
#     """Eq. 8c: mean absolute error of the area-weighted aggregate, NaN observations masked."""
#     mask = ~torch.isnan(q_obs)
#     if mask.sum() == 0:
#         return torch.tensor(0.0, device=pred_agg.device)
#     return (pred_agg[mask] - q_obs[mask]).abs().mean()


# def pointwise_mae_dq(pred_agg: torch.Tensor, q_obs: torch.Tensor) -> torch.Tensor:
#     """Eq. 8d (second term): MAE of first differences of the area-weighted aggregate,
#     computed within each gauge series; pairs with a NaN observation are masked."""
#     d_pred = pred_agg[:, 1:] - pred_agg[:, :-1]
#     d_obs = q_obs[:, 1:] - q_obs[:, :-1]
#     mask = ~torch.isnan(d_obs)
#     if mask.sum() == 0:
#         return torch.tensor(0.0, device=pred_agg.device)
#     return (d_pred[mask] - d_obs[mask]).abs().mean()


# def crps_q(q_b: torch.Tensor, member_list) -> torch.Tensor:
#     """Eq. 9a: CRPS of flow magnitudes, catchments as area-weighted members, mean over gauges."""
#     return torch.stack([vrugt.crps_fdc_rule(m, q_b[i], area_w=a, lag=0)
#                         for i, (m, a) in enumerate(member_list)]).mean()


# def crps_dq(q_b: torch.Tensor, member_list) -> torch.Tensor:
#     """Eq. 9b: CRPS of first differences, catchments as area-weighted members, mean over gauges."""
#     return torch.stack([vrugt.crps_rfl_rule(m, q_b[i], area_w=a, lag=0)
#                         for i, (m, a) in enumerate(member_list)]).mean()


# def train_multi_gauge(cfg, device: torch.device, run_dir: Path):
#     loss_type = cfg.loss_type
#     assert loss_type in LOSS_TYPES, f"unknown loss_type: {loss_type} (expected one of {LOSS_TYPES})"
#     print(f"=== Multi-gauge training (area-weighted aggregation), loss_type={loss_type}, device={device} ===")

#     gauge_ids = cfg.basins
#     print(f"Basin list: {len(gauge_ids)} gauges")

#     clusters_df = pd.read_csv(cfg.clusters_file, dtype={"gauge_id": str})
#     clusters = dict(zip(clusters_df["gauge_id"], clusters_df["Clusters"]))
#     gauge_ids = [g for g in gauge_ids if g in clusters]
#     print(f"{len(gauge_ids)} gauges have cluster assignments, proceeding with those")

#     batcher = MultiGaugeBatcher(
#         gauge_ids=gauge_ids, clusters=clusters,
#         gauges_root=cfg.gauges_root, streamflow_dir=cfg.streamflow_dir,
#         dynamic_inputs=cfg.dynamic_inputs, static_attributes=cfg.static_attributes,
#         seed=cfg.get("seed", 42),
#     )

#     train_start_date = pd.Timestamp(cfg.train_start_date)
#     train_end_date = pd.Timestamp(cfg.train_end_date)
#     print(f"Train window (calendar dates, applied per-gauge): {train_start_date} to {train_end_date}")

#     n_dyn = len(cfg.dynamic_inputs)
#     n_static = len(cfg.static_attributes)
#     batch_window_hours = cfg.get("batch_window_hours", 168)
#     G_b = cfg.get("spatial_length", 8)

#     print("Sampling for global dynamic-input normalization stats...")
#     sample_dyn = []
#     rng = np.random.default_rng(cfg.get("seed", 42))
#     n_norm_samples = cfg.get("n_norm_samples", 500)
#     attempts = 0
#     norm_pbar = tqdm(total=n_norm_samples, desc="Normalization samples", unit="sample")
#     while len(sample_dyn) < n_norm_samples and attempts < n_norm_samples * 3:
#         attempts += 1
#         gid = rng.choice(batcher.gauge_ids)
#         handle = batcher.handles[gid]
#         start_idx = handle.date_to_idx(train_start_date)
#         end_idx = handle.date_to_idx(train_end_date)
#         if end_idx - start_idx <= batch_window_hours:
#             continue
#         start_row = rng.integers(start_idx, end_idx - batch_window_hours)
#         start_date = handle.time_index[start_row]
#         dyn, _ = handle.get_window_by_date(start_date, batch_window_hours)
#         if dyn is None:
#             continue
#         sample_dyn.append(dyn.reshape(-1, n_dyn))
#         norm_pbar.update(1)
#     norm_pbar.close()
#     sample_dyn = np.concatenate(sample_dyn, axis=0)
#     dyn_mean = sample_dyn.mean(axis=0)
#     dyn_std = sample_dyn.std(axis=0) + 1e-8
#     print(f"Global dynamic stats computed from {len(sample_dyn)} sampled rows")

#     all_static = np.concatenate([batcher.handles[g].static for g in batcher.gauge_ids], axis=0)
#     stat_mean = all_static.mean(axis=0)
#     stat_std = all_static.std(axis=0) + 1e-8

#     q_stats = {}
#     excluded_gauges = []
#     for gid in tqdm(list(batcher.gauge_ids), desc="Computing per-gauge q stats", unit="gauge"):
#         handle = batcher.handles[gid]
#         start_idx = handle.date_to_idx(train_start_date)
#         end_idx = handle.date_to_idx(train_end_date)
#         q_train = handle.q_obs.values[start_idx:end_idx]
#         n_valid = np.sum(~np.isnan(q_train))
#         if n_valid < 100:
#             print(f"  Excluding gauge {gid}: only {n_valid} valid train-period observations")
#             excluded_gauges.append(gid)
#             continue
#         q_mean = np.nanmean(q_train)
#         q_std = np.nanstd(q_train) + 1e-8
#         q_stats[gid] = (q_mean, q_std)

#     for gid in excluded_gauges:
#         batcher.gauge_ids.remove(gid)
#         del batcher.handles[gid]
#         for cluster_gauges in batcher.cluster_to_gauges.values():
#             if gid in cluster_gauges:
#                 cluster_gauges.remove(gid)
#     print(f"Excluded {len(excluded_gauges)} gauges with insufficient train-period data: {excluded_gauges}")
#     print(f"Proceeding with {len(batcher.gauge_ids)} gauges")

#     torch.manual_seed(cfg.get("seed", 42))
#     model = CatchmentLSTM(
#         dynamic_size=n_dyn, static_size=n_static,
#         hidden_size=cfg.get("hidden_size", 64), num_layers=cfg.get("num_layers", 2),
#         dropout_p=cfg.get("dropout", 0.2),
#     ).to(device)
#     optimizer = optim.Adam(model.parameters(), lr=cfg.get("learning_rate", 1e-3), weight_decay=1e-5)

#     steps_per_epoch = cfg.get("steps_per_epoch", 200)
#     fdc_weight = cfg.get("fdc_weight", 1.0)   # lambda_1 in Eq. 9c
#     rfl_weight = cfg.get("rfl_weight", 1.0)   # lambda_2 in Eq. 9c
#     require_full_window = loss_type in ("rfl", "both", "mae_all")

#     diag_count = 0
#     max_diag = 5

#     epoch_pbar = tqdm(range(cfg.num_epochs), desc="Epochs", unit="epoch")
#     for epoch in epoch_pbar:
#         model.train()
#         running_loss = running_fdc = running_rfl = 0.0
#         n_steps = 0

#         step_pbar = tqdm(range(steps_per_epoch), desc=f"Epoch {epoch:02d} steps", unit="step", leave=False)
#         for step in step_pbar:
#             batch = batcher.get_batch(G_b, batch_window_hours, train_start_date, train_end_date)
#             selected = batch["selected_gauges"]

#             x_d_list, x_s_list, q_list, valid_gauges, n_catchments_per_gauge = [], [], [], [], []
#             for gid in selected:
#                 dyn = batch["per_gauge_dyn"][gid]
#                 stat = batch["per_gauge_static"][gid]
#                 q_window = batch["per_gauge_qobs"][gid]

#                 q_valid = ~np.isnan(q_window)
#                 if require_full_window and not q_valid.all():
#                     continue
#                 if q_valid.sum() < 10:
#                     continue

#                 q_mean, q_std = q_stats[gid]
#                 dyn_norm = np.clip((dyn - dyn_mean) / dyn_std, -10, 10)
#                 stat_norm = np.clip((stat - stat_mean) / stat_std, -10, 10)
#                 q_norm = (q_window - q_mean) / q_std

#                 x_d_list.append(torch.tensor(dyn_norm, dtype=torch.float32, device=device))
#                 x_s_list.append(torch.tensor(stat_norm, dtype=torch.float32, device=device))
#                 q_list.append(torch.tensor(q_norm, dtype=torch.float32, device=device))
#                 valid_gauges.append(gid)
#                 n_catchments_per_gauge.append(dyn.shape[0])

#             if len(valid_gauges) == 0:
#                 continue

#             x_d = torch.cat(x_d_list, dim=0)
#             x_s = torch.cat(x_s_list, dim=0)
#             q_b = torch.stack(q_list, dim=0)  # (n_valid_gauges, T_b)

#             optimizer.zero_grad()
#             pred = model(x_d, x_s)  # (total_catchments_in_batch, T_b), normalized space

#             # area-weighted aggregation: de-normalize each catchment's prediction to mm/h
#             # with its gauge's scale, aggregate by area, re-normalize with the same scale.
#             pred_chunks = torch.split(pred, n_catchments_per_gauge, dim=0)
#             pred_agg_list = []
#             member_list = []  # per gauge: (catchment members in gauge-normalized space (C, T_b), areas (C,))
#             for gid, pred_chunk in zip(valid_gauges, pred_chunks):
#                 q_mean, q_std = q_stats[gid]
#                 pred_mm_h = pred_chunk * q_std + q_mean
#                 pred_mm_h = torch.clamp(pred_mm_h, min=0.0)

#                 areas = batch["per_gauge_areas"][gid]
#                 areas_t = torch.tensor(areas, dtype=torch.float32, device=device).unsqueeze(1)
#                 total_area = areas_t.sum()

#                 gauge_agg_mm_h = (pred_mm_h * areas_t).sum(dim=0) / total_area  # (T_b,)
#                 gauge_agg_norm = (gauge_agg_mm_h - q_mean) / q_std
#                 pred_agg_list.append(gauge_agg_norm)
#                 member_list.append(((pred_mm_h - q_mean) / q_std, areas_t.squeeze(1)))

#             pred_agg = torch.stack(pred_agg_list, dim=0)  # (n_valid_gauges, T_b) -- matches q_b shape

#             fdc_val = rfl_val = None
#             if loss_type == "mse":
#                 loss = pointwise_mse(pred_agg, q_b)
#             elif loss_type == "mae":
#                 loss = pointwise_mae(pred_agg, q_b)
#             elif loss_type == "mae_all":
#                 fdc_loss = pointwise_mae(pred_agg, q_b)
#                 rfl_loss = pointwise_mae_dq(pred_agg, q_b)
#                 loss = fdc_weight * fdc_loss + rfl_weight * rfl_loss
#                 fdc_val, rfl_val = fdc_loss.item(), rfl_loss.item()
#             elif loss_type == "fdc":
#                 if (~torch.isnan(q_b)).sum() < 10:
#                     continue
#                 loss = crps_q(q_b, member_list)
#                 fdc_val = loss.item()
#             elif loss_type == "rfl":
#                 loss = crps_dq(q_b, member_list)
#                 rfl_val = loss.item()
#             else:  # "both"
#                 if (~torch.isnan(q_b)).sum() < 10:
#                     continue
#                 fdc_loss = crps_q(q_b, member_list)
#                 rfl_loss = crps_dq(q_b, member_list)
#                 loss = fdc_weight * fdc_loss + rfl_weight * rfl_loss
#                 fdc_val, rfl_val = fdc_loss.item(), rfl_loss.item()

#             if torch.isnan(loss) or torch.isinf(loss):
#                 if diag_count < max_diag:
#                     diag_count += 1
#                     print(f"\n!!! NaN/Inf loss at epoch {epoch} step {step} !!!")
#                     print(f"  valid_gauges in this batch: {valid_gauges}")
#                     print(f"  pred_agg: shape={pred_agg.shape} min={pred_agg.min().item():.4f} "
#                           f"max={pred_agg.max().item():.4f} has_nan={torch.isnan(pred_agg).any().item()}")
#                     print(f"  q_b: shape={q_b.shape} min={q_b.min().item():.4f} max={q_b.max().item():.4f} "
#                           f"has_nan={torch.isnan(q_b).any().item()}")
#                 else:
#                     print(f"  WARNING: NaN/Inf loss at epoch {epoch} step {step}, skipping")
#                 continue

#             loss.backward()
#             torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
#             optimizer.step()

#             running_loss += loss.item()
#             if fdc_val is not None:
#                 running_fdc += fdc_val
#             if rfl_val is not None:
#                 running_rfl += rfl_val
#             n_steps += 1
#             step_pbar.set_postfix(loss=f"{loss.item():.5f}", valid_steps=n_steps)
#         step_pbar.close()

#         avg_loss = running_loss / n_steps if n_steps > 0 else float("nan")
#         msg = f"[Epoch {epoch:02d}] avg_loss={avg_loss:.5f}"
#         if loss_type in ("both", "mae_all") and n_steps > 0:
#             msg += f" (term_q={running_fdc / n_steps:.5f}, term_dq={running_rfl / n_steps:.5f})"
#         msg += f" ({n_steps}/{steps_per_epoch} valid steps)"
#         print(msg)
#         epoch_pbar.set_postfix(avg_loss=f"{avg_loss:.5f}")

#     run_dir.mkdir(parents=True, exist_ok=True)
#     torch.save({
#         "model_state": model.state_dict(),
#         "dyn_mean": dyn_mean, "dyn_std": dyn_std,
#         "stat_mean": stat_mean, "stat_std": stat_std,
#         "q_stats": q_stats,
#         "gauge_ids": batcher.gauge_ids,
#         "config": cfg.as_dict(),
#         "aggregation": "area_weighted",
#         "loss_type": loss_type,
#     }, run_dir / "model_final.pt")
#     print("Saved to", run_dir / "model_final.pt")














# """
# Multi-gauge training of a single catchment-scale LSTM with area-weighted aggregation.

# Each gauge's catchment predictions are de-normalized, area-weighted and aggregated
# into one series in the gauge's standardized space, and the loss compares them with
# the gauge observation. No routing model is used in training.

# Loss scenarios (config key `loss_type`):
#   "mse"  : MSE baseline. Pointwise squared error between the area-weighted aggregate
#            and the gauge observation (Eq. 8a-b).
#   "mae"  : MAE control. Pointwise absolute error between the area-weighted aggregate
#            and the gauge observation (Eq. 8c). Same norm as the CRPS, but scores only
#            the aggregate.
#   "fdc"  : CRPS-Q. CRPS scoring rule (Vrugt, 2024, Eq. 36-37) with the gauge's
#            catchments as area-weighted ensemble members, scored against the
#            observation at each time step (Eq. 9a).
#   "rfl"  : CRPS-dQ. Same CRPS scoring rule applied to first differences computed
#            within each catchment series and the gauge series (Eq. 9b).
#   "both" : CRPS-Q+dQ. fdc_weight * CRPS-Q + rfl_weight * CRPS-dQ (Eq. 9c).
# """
# from pathlib import Path
# import numpy as np
# import pandas as pd
# import torch
# import torch.optim as optim

# try:
#     from tqdm import tqdm
# except ImportError:
#     def tqdm(iterable, *args, **kwargs):
#         return iterable

# from NeuralNGEN.src.dataset.multi_gauge_batcher import MultiGaugeBatcher
# from NeuralNGEN.src.models.catchment_lstm import CatchmentLSTM
# from NeuralNGEN.src.losses import scoring_rules_Vrugt as vrugt

# LOSS_TYPES = ("mse", "mae", "fdc", "rfl", "both")


# def pointwise_mse(pred_agg: torch.Tensor, q_obs: torch.Tensor) -> torch.Tensor:
#     """Eq. 8b: mean squared error of the area-weighted aggregate, NaN observations masked."""
#     mask = ~torch.isnan(q_obs)
#     if mask.sum() == 0:
#         return torch.tensor(0.0, device=pred_agg.device)
#     return ((pred_agg[mask] - q_obs[mask]) ** 2).mean()


# def pointwise_mae(pred_agg: torch.Tensor, q_obs: torch.Tensor) -> torch.Tensor:
#     """Eq. 8c: mean absolute error of the area-weighted aggregate, NaN observations masked."""
#     mask = ~torch.isnan(q_obs)
#     if mask.sum() == 0:
#         return torch.tensor(0.0, device=pred_agg.device)
#     return (pred_agg[mask] - q_obs[mask]).abs().mean()


# def crps_q(q_b: torch.Tensor, member_list) -> torch.Tensor:
#     """Eq. 9a: CRPS of flow magnitudes, catchments as area-weighted members, mean over gauges."""
#     return torch.stack([vrugt.crps_fdc_rule(m, q_b[i], area_w=a, lag=0)
#                         for i, (m, a) in enumerate(member_list)]).mean()


# def crps_dq(q_b: torch.Tensor, member_list) -> torch.Tensor:
#     """Eq. 9b: CRPS of first differences, catchments as area-weighted members, mean over gauges."""
#     return torch.stack([vrugt.crps_rfl_rule(m, q_b[i], area_w=a, lag=0)
#                         for i, (m, a) in enumerate(member_list)]).mean()


# def train_multi_gauge(cfg, device: torch.device, run_dir: Path):
#     loss_type = cfg.loss_type
#     assert loss_type in LOSS_TYPES, f"unknown loss_type: {loss_type} (expected one of {LOSS_TYPES})"
#     print(f"=== Multi-gauge training (area-weighted aggregation), loss_type={loss_type}, device={device} ===")

#     gauge_ids = cfg.basins
#     print(f"Basin list: {len(gauge_ids)} gauges")

#     clusters_df = pd.read_csv(cfg.clusters_file, dtype={"gauge_id": str})
#     clusters = dict(zip(clusters_df["gauge_id"], clusters_df["Clusters"]))
#     gauge_ids = [g for g in gauge_ids if g in clusters]
#     print(f"{len(gauge_ids)} gauges have cluster assignments, proceeding with those")

#     batcher = MultiGaugeBatcher(
#         gauge_ids=gauge_ids, clusters=clusters,
#         gauges_root=cfg.gauges_root, streamflow_dir=cfg.streamflow_dir,
#         dynamic_inputs=cfg.dynamic_inputs, static_attributes=cfg.static_attributes,
#         seed=cfg.get("seed", 42),
#     )

#     train_start_date = pd.Timestamp(cfg.train_start_date)
#     train_end_date = pd.Timestamp(cfg.train_end_date)
#     print(f"Train window (calendar dates, applied per-gauge): {train_start_date} to {train_end_date}")

#     n_dyn = len(cfg.dynamic_inputs)
#     n_static = len(cfg.static_attributes)
#     batch_window_hours = cfg.get("batch_window_hours", 168)
#     G_b = cfg.get("spatial_length", 8)

#     print("Sampling for global dynamic-input normalization stats...")
#     sample_dyn = []
#     rng = np.random.default_rng(cfg.get("seed", 42))
#     n_norm_samples = cfg.get("n_norm_samples", 500)
#     attempts = 0
#     norm_pbar = tqdm(total=n_norm_samples, desc="Normalization samples", unit="sample")
#     while len(sample_dyn) < n_norm_samples and attempts < n_norm_samples * 3:
#         attempts += 1
#         gid = rng.choice(batcher.gauge_ids)
#         handle = batcher.handles[gid]
#         start_idx = handle.date_to_idx(train_start_date)
#         end_idx = handle.date_to_idx(train_end_date)
#         if end_idx - start_idx <= batch_window_hours:
#             continue
#         start_row = rng.integers(start_idx, end_idx - batch_window_hours)
#         start_date = handle.time_index[start_row]
#         dyn, _ = handle.get_window_by_date(start_date, batch_window_hours)
#         if dyn is None:
#             continue
#         sample_dyn.append(dyn.reshape(-1, n_dyn))
#         norm_pbar.update(1)
#     norm_pbar.close()
#     sample_dyn = np.concatenate(sample_dyn, axis=0)
#     dyn_mean = sample_dyn.mean(axis=0)
#     dyn_std = sample_dyn.std(axis=0) + 1e-8
#     print(f"Global dynamic stats computed from {len(sample_dyn)} sampled rows")

#     all_static = np.concatenate([batcher.handles[g].static for g in batcher.gauge_ids], axis=0)
#     stat_mean = all_static.mean(axis=0)
#     stat_std = all_static.std(axis=0) + 1e-8

#     q_stats = {}
#     excluded_gauges = []
#     for gid in tqdm(list(batcher.gauge_ids), desc="Computing per-gauge q stats", unit="gauge"):
#         handle = batcher.handles[gid]
#         start_idx = handle.date_to_idx(train_start_date)
#         end_idx = handle.date_to_idx(train_end_date)
#         q_train = handle.q_obs.values[start_idx:end_idx]
#         n_valid = np.sum(~np.isnan(q_train))
#         if n_valid < 100:
#             print(f"  Excluding gauge {gid}: only {n_valid} valid train-period observations")
#             excluded_gauges.append(gid)
#             continue
#         q_mean = np.nanmean(q_train)
#         q_std = np.nanstd(q_train) + 1e-8
#         q_stats[gid] = (q_mean, q_std)

#     for gid in excluded_gauges:
#         batcher.gauge_ids.remove(gid)
#         del batcher.handles[gid]
#         for cluster_gauges in batcher.cluster_to_gauges.values():
#             if gid in cluster_gauges:
#                 cluster_gauges.remove(gid)
#     print(f"Excluded {len(excluded_gauges)} gauges with insufficient train-period data: {excluded_gauges}")
#     print(f"Proceeding with {len(batcher.gauge_ids)} gauges")

#     torch.manual_seed(cfg.get("seed", 42))
#     model = CatchmentLSTM(
#         dynamic_size=n_dyn, static_size=n_static,
#         hidden_size=cfg.get("hidden_size", 64), num_layers=cfg.get("num_layers", 2),
#         dropout_p=cfg.get("dropout", 0.2),
#     ).to(device)
#     optimizer = optim.Adam(model.parameters(), lr=cfg.get("learning_rate", 1e-3), weight_decay=1e-5)

#     steps_per_epoch = cfg.get("steps_per_epoch", 200)
#     fdc_weight = cfg.get("fdc_weight", 1.0)   # lambda_1 in Eq. 9c
#     rfl_weight = cfg.get("rfl_weight", 1.0)   # lambda_2 in Eq. 9c
#     require_full_window = loss_type in ("rfl", "both")

#     diag_count = 0
#     max_diag = 5

#     epoch_pbar = tqdm(range(cfg.num_epochs), desc="Epochs", unit="epoch")
#     for epoch in epoch_pbar:
#         model.train()
#         running_loss = running_fdc = running_rfl = 0.0
#         n_steps = 0

#         step_pbar = tqdm(range(steps_per_epoch), desc=f"Epoch {epoch:02d} steps", unit="step", leave=False)
#         for step in step_pbar:
#             batch = batcher.get_batch(G_b, batch_window_hours, train_start_date, train_end_date)
#             selected = batch["selected_gauges"]

#             x_d_list, x_s_list, q_list, valid_gauges, n_catchments_per_gauge = [], [], [], [], []
#             for gid in selected:
#                 dyn = batch["per_gauge_dyn"][gid]
#                 stat = batch["per_gauge_static"][gid]
#                 q_window = batch["per_gauge_qobs"][gid]

#                 q_valid = ~np.isnan(q_window)
#                 if require_full_window and not q_valid.all():
#                     continue
#                 if q_valid.sum() < 10:
#                     continue

#                 q_mean, q_std = q_stats[gid]
#                 dyn_norm = np.clip((dyn - dyn_mean) / dyn_std, -10, 10)
#                 stat_norm = np.clip((stat - stat_mean) / stat_std, -10, 10)
#                 q_norm = (q_window - q_mean) / q_std

#                 x_d_list.append(torch.tensor(dyn_norm, dtype=torch.float32, device=device))
#                 x_s_list.append(torch.tensor(stat_norm, dtype=torch.float32, device=device))
#                 q_list.append(torch.tensor(q_norm, dtype=torch.float32, device=device))
#                 valid_gauges.append(gid)
#                 n_catchments_per_gauge.append(dyn.shape[0])

#             if len(valid_gauges) == 0:
#                 continue

#             x_d = torch.cat(x_d_list, dim=0)
#             x_s = torch.cat(x_s_list, dim=0)
#             q_b = torch.stack(q_list, dim=0)  # (n_valid_gauges, T_b)

#             optimizer.zero_grad()
#             pred = model(x_d, x_s)  # (total_catchments_in_batch, T_b), normalized space

#             # area-weighted aggregation: de-normalize each catchment's prediction to mm/h
#             # with its gauge's scale, aggregate by area, re-normalize with the same scale.
#             pred_chunks = torch.split(pred, n_catchments_per_gauge, dim=0)
#             pred_agg_list = []
#             member_list = []  # per gauge: (catchment members in gauge-normalized space (C, T_b), areas (C,))
#             for gid, pred_chunk in zip(valid_gauges, pred_chunks):
#                 q_mean, q_std = q_stats[gid]
#                 pred_mm_h = pred_chunk * q_std + q_mean
#                 pred_mm_h = torch.clamp(pred_mm_h, min=0.0)

#                 areas = batch["per_gauge_areas"][gid]
#                 areas_t = torch.tensor(areas, dtype=torch.float32, device=device).unsqueeze(1)
#                 total_area = areas_t.sum()

#                 gauge_agg_mm_h = (pred_mm_h * areas_t).sum(dim=0) / total_area  # (T_b,)
#                 gauge_agg_norm = (gauge_agg_mm_h - q_mean) / q_std
#                 pred_agg_list.append(gauge_agg_norm)
#                 member_list.append(((pred_mm_h - q_mean) / q_std, areas_t.squeeze(1)))

#             pred_agg = torch.stack(pred_agg_list, dim=0)  # (n_valid_gauges, T_b) -- matches q_b shape

#             fdc_val = rfl_val = None
#             if loss_type == "mse":
#                 loss = pointwise_mse(pred_agg, q_b)
#             elif loss_type == "mae":
#                 loss = pointwise_mae(pred_agg, q_b)
#             elif loss_type == "fdc":
#                 if (~torch.isnan(q_b)).sum() < 10:
#                     continue
#                 loss = crps_q(q_b, member_list)
#                 fdc_val = loss.item()
#             elif loss_type == "rfl":
#                 loss = crps_dq(q_b, member_list)
#                 rfl_val = loss.item()
#             else:  # "both"
#                 if (~torch.isnan(q_b)).sum() < 10:
#                     continue
#                 fdc_loss = crps_q(q_b, member_list)
#                 rfl_loss = crps_dq(q_b, member_list)
#                 loss = fdc_weight * fdc_loss + rfl_weight * rfl_loss
#                 fdc_val, rfl_val = fdc_loss.item(), rfl_loss.item()

#             if torch.isnan(loss) or torch.isinf(loss):
#                 if diag_count < max_diag:
#                     diag_count += 1
#                     print(f"\n!!! NaN/Inf loss at epoch {epoch} step {step} !!!")
#                     print(f"  valid_gauges in this batch: {valid_gauges}")
#                     print(f"  pred_agg: shape={pred_agg.shape} min={pred_agg.min().item():.4f} "
#                           f"max={pred_agg.max().item():.4f} has_nan={torch.isnan(pred_agg).any().item()}")
#                     print(f"  q_b: shape={q_b.shape} min={q_b.min().item():.4f} max={q_b.max().item():.4f} "
#                           f"has_nan={torch.isnan(q_b).any().item()}")
#                 else:
#                     print(f"  WARNING: NaN/Inf loss at epoch {epoch} step {step}, skipping")
#                 continue

#             loss.backward()
#             torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
#             optimizer.step()

#             running_loss += loss.item()
#             if fdc_val is not None:
#                 running_fdc += fdc_val
#             if rfl_val is not None:
#                 running_rfl += rfl_val
#             n_steps += 1
#             step_pbar.set_postfix(loss=f"{loss.item():.5f}", valid_steps=n_steps)
#         step_pbar.close()

#         avg_loss = running_loss / n_steps if n_steps > 0 else float("nan")
#         msg = f"[Epoch {epoch:02d}] avg_loss={avg_loss:.5f}"
#         if loss_type == "both" and n_steps > 0:
#             msg += f" (crps_q={running_fdc / n_steps:.5f}, crps_dq={running_rfl / n_steps:.5f})"
#         msg += f" ({n_steps}/{steps_per_epoch} valid steps)"
#         print(msg)
#         epoch_pbar.set_postfix(avg_loss=f"{avg_loss:.5f}")

#     run_dir.mkdir(parents=True, exist_ok=True)
#     torch.save({
#         "model_state": model.state_dict(),
#         "dyn_mean": dyn_mean, "dyn_std": dyn_std,
#         "stat_mean": stat_mean, "stat_std": stat_std,
#         "q_stats": q_stats,
#         "gauge_ids": batcher.gauge_ids,
#         "config": cfg.as_dict(),
#         "aggregation": "area_weighted",
#         "loss_type": loss_type,
#     }, run_dir / "model_final.pt")
#     print("Saved to", run_dir / "model_final.pt")


























# """
# Multi-gauge training of a single catchment-scale LSTM with area-weighted aggregation.

# Each gauge's catchment predictions are de-normalized, area-weighted and aggregated
# into one series in the gauge's standardized space, and the loss compares them with
# the gauge observation. No routing model is used in training.

# Loss scenarios (config key `loss_type`):
#   "mse"  : MSE baseline. Pointwise squared error between the area-weighted aggregate
#            and the gauge observation (Eq. 8a-b).
#   "mae"  : MAE control. Pointwise absolute error between the area-weighted aggregate
#            and the gauge observation (Eq. 8c). Same norm as the CRPS, but scores only
#            the aggregate.
#   "mae_all": MAE-Q+dQ control. fdc_weight * MAE of the aggregate flow magnitudes +
#            rfl_weight * MAE of its first differences (Eq. 8d). Control for "both".
#   "fdc"  : CRPS-Q. CRPS scoring rule (Vrugt, 2024, Eq. 36-37) with the gauge's
#            catchments as area-weighted ensemble members, scored against the
#            observation at each time step (Eq. 9a).
#   "rfl"  : CRPS-dQ. Same CRPS scoring rule applied to first differences computed
#            within each catchment series and the gauge series (Eq. 9b).
#   "both" : CRPS-Q+dQ. fdc_weight * CRPS-Q + rfl_weight * CRPS-dQ (Eq. 9c).
# fdc_weight and rfl_weight (lambda_1, lambda_2) are shared by "both" and "mae_all".
# """
# from pathlib import Path
# import numpy as np
# import pandas as pd
# import torch
# import torch.optim as optim

# try:
#     from tqdm import tqdm
# except ImportError:
#     def tqdm(iterable, *args, **kwargs):
#         return iterable

# from NeuralNGEN.src.dataset.multi_gauge_batcher import MultiGaugeBatcher
# from NeuralNGEN.src.models.catchment_lstm import CatchmentLSTM
# from NeuralNGEN.src.losses import scoring_rules_Vrugt as vrugt

# LOSS_TYPES = ("mse", "mae", "mae_all", "fdc", "rfl", "both")


# def pointwise_mse(pred_agg: torch.Tensor, q_obs: torch.Tensor) -> torch.Tensor:
#     """Eq. 8b: mean squared error of the area-weighted aggregate, NaN observations masked."""
#     mask = ~torch.isnan(q_obs)
#     if mask.sum() == 0:
#         return torch.tensor(0.0, device=pred_agg.device)
#     return ((pred_agg[mask] - q_obs[mask]) ** 2).mean()


# def pointwise_mae(pred_agg: torch.Tensor, q_obs: torch.Tensor) -> torch.Tensor:
#     """Eq. 8c: mean absolute error of the area-weighted aggregate, NaN observations masked."""
#     mask = ~torch.isnan(q_obs)
#     if mask.sum() == 0:
#         return torch.tensor(0.0, device=pred_agg.device)
#     return (pred_agg[mask] - q_obs[mask]).abs().mean()


# def pointwise_mae_dq(pred_agg: torch.Tensor, q_obs: torch.Tensor) -> torch.Tensor:
#     """Eq. 8d (second term): MAE of first differences of the area-weighted aggregate,
#     computed within each gauge series; pairs with a NaN observation are masked."""
#     d_pred = pred_agg[:, 1:] - pred_agg[:, :-1]
#     d_obs = q_obs[:, 1:] - q_obs[:, :-1]
#     mask = ~torch.isnan(d_obs)
#     if mask.sum() == 0:
#         return torch.tensor(0.0, device=pred_agg.device)
#     return (d_pred[mask] - d_obs[mask]).abs().mean()


# def crps_q(q_b: torch.Tensor, member_list) -> torch.Tensor:
#     """Eq. 9a: CRPS of flow magnitudes, catchments as area-weighted members, mean over gauges."""
#     return torch.stack([vrugt.crps_fdc_rule(m, q_b[i], area_w=a, lag=0)
#                         for i, (m, a) in enumerate(member_list)]).mean()


# def crps_dq(q_b: torch.Tensor, member_list) -> torch.Tensor:
#     """Eq. 9b: CRPS of first differences, catchments as area-weighted members, mean over gauges."""
#     return torch.stack([vrugt.crps_rfl_rule(m, q_b[i], area_w=a, lag=0)
#                         for i, (m, a) in enumerate(member_list)]).mean()


# def train_multi_gauge(cfg, device: torch.device, run_dir: Path):
#     loss_type = cfg.loss_type
#     assert loss_type in LOSS_TYPES, f"unknown loss_type: {loss_type} (expected one of {LOSS_TYPES})"
#     print(f"=== Multi-gauge training (area-weighted aggregation), loss_type={loss_type}, device={device} ===")

#     gauge_ids = cfg.basins
#     print(f"Basin list: {len(gauge_ids)} gauges")

#     clusters_df = pd.read_csv(cfg.clusters_file, dtype={"gauge_id": str})
#     clusters = dict(zip(clusters_df["gauge_id"], clusters_df["Clusters"]))
#     gauge_ids = [g for g in gauge_ids if g in clusters]
#     print(f"{len(gauge_ids)} gauges have cluster assignments, proceeding with those")

#     batcher = MultiGaugeBatcher(
#         gauge_ids=gauge_ids, clusters=clusters,
#         gauges_root=cfg.gauges_root, streamflow_dir=cfg.streamflow_dir,
#         dynamic_inputs=cfg.dynamic_inputs, static_attributes=cfg.static_attributes,
#         seed=cfg.get("seed", 42),
#     )

#     train_start_date = pd.Timestamp(cfg.train_start_date)
#     train_end_date = pd.Timestamp(cfg.train_end_date)
#     print(f"Train window (calendar dates, applied per-gauge): {train_start_date} to {train_end_date}")

#     n_dyn = len(cfg.dynamic_inputs)
#     n_static = len(cfg.static_attributes)
#     batch_window_hours = cfg.get("batch_window_hours", 168)
#     G_b = cfg.get("spatial_length", 8)

#     print("Sampling for global dynamic-input normalization stats...")
#     sample_dyn = []
#     rng = np.random.default_rng(cfg.get("seed", 42))
#     n_norm_samples = cfg.get("n_norm_samples", 500)
#     attempts = 0
#     norm_pbar = tqdm(total=n_norm_samples, desc="Normalization samples", unit="sample")
#     while len(sample_dyn) < n_norm_samples and attempts < n_norm_samples * 3:
#         attempts += 1
#         gid = rng.choice(batcher.gauge_ids)
#         handle = batcher.handles[gid]
#         start_idx = handle.date_to_idx(train_start_date)
#         end_idx = handle.date_to_idx(train_end_date)
#         if end_idx - start_idx <= batch_window_hours:
#             continue
#         start_row = rng.integers(start_idx, end_idx - batch_window_hours)
#         start_date = handle.time_index[start_row]
#         dyn, _ = handle.get_window_by_date(start_date, batch_window_hours)
#         if dyn is None:
#             continue
#         sample_dyn.append(dyn.reshape(-1, n_dyn))
#         norm_pbar.update(1)
#     norm_pbar.close()
#     sample_dyn = np.concatenate(sample_dyn, axis=0)
#     dyn_mean = sample_dyn.mean(axis=0)
#     dyn_std = sample_dyn.std(axis=0) + 1e-8
#     print(f"Global dynamic stats computed from {len(sample_dyn)} sampled rows")

#     all_static = np.concatenate([batcher.handles[g].static for g in batcher.gauge_ids], axis=0)
#     stat_mean = all_static.mean(axis=0)
#     stat_std = all_static.std(axis=0) + 1e-8

#     q_stats = {}
#     excluded_gauges = []
#     for gid in tqdm(list(batcher.gauge_ids), desc="Computing per-gauge q stats", unit="gauge"):
#         handle = batcher.handles[gid]
#         start_idx = handle.date_to_idx(train_start_date)
#         end_idx = handle.date_to_idx(train_end_date)
#         q_train = handle.q_obs.values[start_idx:end_idx]
#         n_valid = np.sum(~np.isnan(q_train))
#         if n_valid < 100:
#             print(f"  Excluding gauge {gid}: only {n_valid} valid train-period observations")
#             excluded_gauges.append(gid)
#             continue
#         q_mean = np.nanmean(q_train)
#         q_std = np.nanstd(q_train) + 1e-8
#         q_stats[gid] = (q_mean, q_std)

#     for gid in excluded_gauges:
#         batcher.gauge_ids.remove(gid)
#         del batcher.handles[gid]
#         for cluster_gauges in batcher.cluster_to_gauges.values():
#             if gid in cluster_gauges:
#                 cluster_gauges.remove(gid)
#     print(f"Excluded {len(excluded_gauges)} gauges with insufficient train-period data: {excluded_gauges}")
#     print(f"Proceeding with {len(batcher.gauge_ids)} gauges")

#     torch.manual_seed(cfg.get("seed", 42))
#     model = CatchmentLSTM(
#         dynamic_size=n_dyn, static_size=n_static,
#         hidden_size=cfg.get("hidden_size", 64), num_layers=cfg.get("num_layers", 2),
#         dropout_p=cfg.get("dropout", 0.2),
#     ).to(device)
#     optimizer = optim.Adam(model.parameters(), lr=cfg.get("learning_rate", 1e-3), weight_decay=1e-5)

#     steps_per_epoch = cfg.get("steps_per_epoch", 200)
#     fdc_weight = cfg.get("fdc_weight", 1.0)   # lambda_1 in Eq. 9c
#     rfl_weight = cfg.get("rfl_weight", 1.0)   # lambda_2 in Eq. 9c
#     require_full_window = loss_type in ("rfl", "both", "mae_all")

#     diag_count = 0
#     max_diag = 5

#     epoch_pbar = tqdm(range(cfg.num_epochs), desc="Epochs", unit="epoch")
#     for epoch in epoch_pbar:
#         model.train()
#         running_loss = running_fdc = running_rfl = 0.0
#         n_steps = 0

#         step_pbar = tqdm(range(steps_per_epoch), desc=f"Epoch {epoch:02d} steps", unit="step", leave=False)
#         for step in step_pbar:
#             batch = batcher.get_batch(G_b, batch_window_hours, train_start_date, train_end_date)
#             selected = batch["selected_gauges"]

#             x_d_list, x_s_list, q_list, valid_gauges, n_catchments_per_gauge = [], [], [], [], []
#             for gid in selected:
#                 dyn = batch["per_gauge_dyn"][gid]
#                 stat = batch["per_gauge_static"][gid]
#                 q_window = batch["per_gauge_qobs"][gid]

#                 q_valid = ~np.isnan(q_window)
#                 if require_full_window and not q_valid.all():
#                     continue
#                 if q_valid.sum() < 10:
#                     continue

#                 q_mean, q_std = q_stats[gid]
#                 dyn_norm = np.clip((dyn - dyn_mean) / dyn_std, -10, 10)
#                 stat_norm = np.clip((stat - stat_mean) / stat_std, -10, 10)
#                 q_norm = (q_window - q_mean) / q_std

#                 x_d_list.append(torch.tensor(dyn_norm, dtype=torch.float32, device=device))
#                 x_s_list.append(torch.tensor(stat_norm, dtype=torch.float32, device=device))
#                 q_list.append(torch.tensor(q_norm, dtype=torch.float32, device=device))
#                 valid_gauges.append(gid)
#                 n_catchments_per_gauge.append(dyn.shape[0])

#             if len(valid_gauges) == 0:
#                 continue

#             x_d = torch.cat(x_d_list, dim=0)
#             x_s = torch.cat(x_s_list, dim=0)
#             q_b = torch.stack(q_list, dim=0)  # (n_valid_gauges, T_b)

#             optimizer.zero_grad()
#             pred = model(x_d, x_s)  # (total_catchments_in_batch, T_b), normalized space

#             # area-weighted aggregation: de-normalize each catchment's prediction to mm/h
#             # with its gauge's scale, aggregate by area, re-normalize with the same scale.
#             pred_chunks = torch.split(pred, n_catchments_per_gauge, dim=0)
#             pred_agg_list = []
#             member_list = []  # per gauge: (catchment members in gauge-normalized space (C, T_b), areas (C,))
#             for gid, pred_chunk in zip(valid_gauges, pred_chunks):
#                 q_mean, q_std = q_stats[gid]
#                 pred_mm_h = pred_chunk * q_std + q_mean
#                 pred_mm_h = torch.clamp(pred_mm_h, min=0.0)

#                 areas = batch["per_gauge_areas"][gid]
#                 areas_t = torch.tensor(areas, dtype=torch.float32, device=device).unsqueeze(1)
#                 total_area = areas_t.sum()

#                 gauge_agg_mm_h = (pred_mm_h * areas_t).sum(dim=0) / total_area  # (T_b,)
#                 gauge_agg_norm = (gauge_agg_mm_h - q_mean) / q_std
#                 pred_agg_list.append(gauge_agg_norm)
#                 member_list.append(((pred_mm_h - q_mean) / q_std, areas_t.squeeze(1)))

#             pred_agg = torch.stack(pred_agg_list, dim=0)  # (n_valid_gauges, T_b) -- matches q_b shape

#             fdc_val = rfl_val = None
#             if loss_type == "mse":
#                 loss = pointwise_mse(pred_agg, q_b)
#             elif loss_type == "mae":
#                 loss = pointwise_mae(pred_agg, q_b)
#             elif loss_type == "mae_all":
#                 fdc_loss = pointwise_mae(pred_agg, q_b)
#                 rfl_loss = pointwise_mae_dq(pred_agg, q_b)
#                 loss = fdc_weight * fdc_loss + rfl_weight * rfl_loss
#                 fdc_val, rfl_val = fdc_loss.item(), rfl_loss.item()
#             elif loss_type == "fdc":
#                 if (~torch.isnan(q_b)).sum() < 10:
#                     continue
#                 loss = crps_q(q_b, member_list)
#                 fdc_val = loss.item()
#             elif loss_type == "rfl":
#                 loss = crps_dq(q_b, member_list)
#                 rfl_val = loss.item()
#             else:  # "both"
#                 if (~torch.isnan(q_b)).sum() < 10:
#                     continue
#                 fdc_loss = crps_q(q_b, member_list)
#                 rfl_loss = crps_dq(q_b, member_list)
#                 loss = fdc_weight * fdc_loss + rfl_weight * rfl_loss
#                 fdc_val, rfl_val = fdc_loss.item(), rfl_loss.item()

#             if torch.isnan(loss) or torch.isinf(loss):
#                 if diag_count < max_diag:
#                     diag_count += 1
#                     print(f"\n!!! NaN/Inf loss at epoch {epoch} step {step} !!!")
#                     print(f"  valid_gauges in this batch: {valid_gauges}")
#                     print(f"  pred_agg: shape={pred_agg.shape} min={pred_agg.min().item():.4f} "
#                           f"max={pred_agg.max().item():.4f} has_nan={torch.isnan(pred_agg).any().item()}")
#                     print(f"  q_b: shape={q_b.shape} min={q_b.min().item():.4f} max={q_b.max().item():.4f} "
#                           f"has_nan={torch.isnan(q_b).any().item()}")
#                 else:
#                     print(f"  WARNING: NaN/Inf loss at epoch {epoch} step {step}, skipping")
#                 continue

#             loss.backward()
#             torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
#             optimizer.step()

#             running_loss += loss.item()
#             if fdc_val is not None:
#                 running_fdc += fdc_val
#             if rfl_val is not None:
#                 running_rfl += rfl_val
#             n_steps += 1
#             step_pbar.set_postfix(loss=f"{loss.item():.5f}", valid_steps=n_steps)
#         step_pbar.close()

#         avg_loss = running_loss / n_steps if n_steps > 0 else float("nan")
#         msg = f"[Epoch {epoch:02d}] avg_loss={avg_loss:.5f}"
#         if loss_type in ("both", "mae_all") and n_steps > 0:
#             msg += f" (term_q={running_fdc / n_steps:.5f}, term_dq={running_rfl / n_steps:.5f})"
#         msg += f" ({n_steps}/{steps_per_epoch} valid steps)"
#         print(msg)
#         epoch_pbar.set_postfix(avg_loss=f"{avg_loss:.5f}")

#     run_dir.mkdir(parents=True, exist_ok=True)
#     torch.save({
#         "model_state": model.state_dict(),
#         "dyn_mean": dyn_mean, "dyn_std": dyn_std,
#         "stat_mean": stat_mean, "stat_std": stat_std,
#         "q_stats": q_stats,
#         "gauge_ids": batcher.gauge_ids,
#         "config": cfg.as_dict(),
#         "aggregation": "area_weighted",
#         "loss_type": loss_type,
#     }, run_dir / "model_final.pt")
#     print("Saved to", run_dir / "model_final.pt")





















# """
# Multi-gauge training matching the paper's Eq. 3-10, REFINED so the training
# objective matches physical deployment: instead of pooling raw per-catchment
# predictions directly, each gauge's catchments are AREA-WEIGHTED AGGREGATED
# into one combined series (matching how NextGen's t-route physically sums
# area-weighted catchment contributions) BEFORE the scoring-rule comparison.

# Scoring options (config key `scoring`):
#   "divergence" (default) : CRPS divergence / energy distance between POOLED samples
#                            (scoring_rules.py) -- unchanged behaviour.
#   "rule"                 : CRPS SCORING RULE of Vrugt (2024, Eq. 36-37): at each time t the
#                            predicted distribution is scored against the single observation
#                            q_obs(t), then averaged over t (scoring_rules_Vrugt.py).
#                            Members (config key `crps_members`):
#                              "catchments" (default) : the gauge's catchment predictions at t
#                                                       (and t-crps_lag ... t), area-weighted
#                              "aggregate"            : the area-weighted aggregate only
#                                                       (one member -> mean absolute error)
# """
# from pathlib import Path
# import numpy as np
# import pandas as pd
# import torch
# import torch.optim as optim

# try:
#     from tqdm import tqdm
# except ImportError:
#     def tqdm(iterable, *args, **kwargs):
#         return iterable

# from NeuralNGEN.src.dataset.multi_gauge_batcher import MultiGaugeBatcher
# from NeuralNGEN.src.models.catchment_lstm import CatchmentLSTM
# from NeuralNGEN.src.losses.scoring_rules import fdc_divergence, rfl_divergence, pointwise_mse
# from NeuralNGEN.src.losses import scoring_rules_Vrugt as vrugt
# from NeuralNGEN.src.losses.catchment_consistency import catchment_consistency_penalty


# def fdc_term(scoring, crps_members, crps_lag, pred_agg, q_b, member_list):
#     """FDC loss term: CRPS divergence (pooled) or CRPS scoring rule (per time step)."""
#     if scoring == "divergence":
#         return fdc_divergence(pred_agg, q_b[~torch.isnan(q_b)])
#     if crps_members == "aggregate":
#         return vrugt.crps_fdc_rule(pred_agg, q_b)
#     return torch.stack([vrugt.crps_fdc_rule(m, q_b[i], area_w=a, lag=crps_lag)
#                         for i, (m, a) in enumerate(member_list)]).mean()


# def rfl_term(scoring, crps_members, crps_lag, pred_agg, q_b, member_list):
#     """RFL loss term: CRPS divergence (pooled) or CRPS scoring rule (per time step)."""
#     if scoring == "divergence":
#         return rfl_divergence(pred_agg, q_b)
#     if crps_members == "aggregate":
#         return vrugt.crps_rfl_rule(pred_agg, q_b)
#     return torch.stack([vrugt.crps_rfl_rule(m, q_b[i], area_w=a, lag=crps_lag)
#                         for i, (m, a) in enumerate(member_list)]).mean()


# def train_multi_gauge(cfg, device: torch.device, run_dir: Path):
#     loss_type = cfg.loss_type
#     assert loss_type in ("fdc", "rfl", "both", "mse"), f"unknown loss_type: {loss_type}"
#     scoring = cfg.get("scoring", "divergence")
#     crps_members = cfg.get("crps_members", "catchments")
#     crps_lag = int(cfg.get("crps_lag", 0))
#     assert scoring in ("divergence", "rule"), f"unknown scoring: {scoring}"
#     assert crps_members in ("catchments", "aggregate"), f"unknown crps_members: {crps_members}"
#     print(f"=== Multi-gauge training (area-weighted aggregation), loss_type={loss_type}, device={device} ===")
#     print(f"Scoring: {scoring}" + (f" (members={crps_members}, lag={crps_lag})" if scoring == "rule" else ""))

#     gauge_ids = cfg.basins
#     print(f"Basin list: {len(gauge_ids)} gauges")

#     clusters_df = pd.read_csv(cfg.clusters_file, dtype={"gauge_id": str})
#     clusters = dict(zip(clusters_df["gauge_id"], clusters_df["Clusters"]))
#     gauge_ids = [g for g in gauge_ids if g in clusters]
#     print(f"{len(gauge_ids)} gauges have cluster assignments, proceeding with those")

#     batcher = MultiGaugeBatcher(
#         gauge_ids=gauge_ids, clusters=clusters,
#         gauges_root=cfg.gauges_root, streamflow_dir=cfg.streamflow_dir,
#         dynamic_inputs=cfg.dynamic_inputs, static_attributes=cfg.static_attributes,
#         seed=cfg.get("seed", 42),
#     )

#     train_start_date = pd.Timestamp(cfg.train_start_date)
#     train_end_date = pd.Timestamp(cfg.train_end_date)
#     print(f"Train window (calendar dates, applied per-gauge): {train_start_date} to {train_end_date}")

#     n_dyn = len(cfg.dynamic_inputs)
#     n_static = len(cfg.static_attributes)
#     batch_window_hours = cfg.get("batch_window_hours", 168)
#     G_b = cfg.get("spatial_length", 8)

#     print("Sampling for global dynamic-input normalization stats...")
#     sample_dyn = []
#     rng = np.random.default_rng(cfg.get("seed", 42))
#     n_norm_samples = cfg.get("n_norm_samples", 500)
#     attempts = 0
#     norm_pbar = tqdm(total=n_norm_samples, desc="Normalization samples", unit="sample")
#     while len(sample_dyn) < n_norm_samples and attempts < n_norm_samples * 3:
#         attempts += 1
#         gid = rng.choice(batcher.gauge_ids)
#         handle = batcher.handles[gid]
#         start_idx = handle.date_to_idx(train_start_date)
#         end_idx = handle.date_to_idx(train_end_date)
#         if end_idx - start_idx <= batch_window_hours:
#             continue
#         start_row = rng.integers(start_idx, end_idx - batch_window_hours)
#         start_date = handle.time_index[start_row]
#         dyn, _ = handle.get_window_by_date(start_date, batch_window_hours)
#         if dyn is None:
#             continue
#         sample_dyn.append(dyn.reshape(-1, n_dyn))
#         norm_pbar.update(1)
#     norm_pbar.close()
#     sample_dyn = np.concatenate(sample_dyn, axis=0)
#     dyn_mean = sample_dyn.mean(axis=0)
#     dyn_std = sample_dyn.std(axis=0) + 1e-8
#     print(f"Global dynamic stats computed from {len(sample_dyn)} sampled rows")

#     all_static = np.concatenate([batcher.handles[g].static for g in batcher.gauge_ids], axis=0)
#     stat_mean = all_static.mean(axis=0)
#     stat_std = all_static.std(axis=0) + 1e-8

#     q_stats = {}
#     excluded_gauges = []
#     for gid in tqdm(list(batcher.gauge_ids), desc="Computing per-gauge q stats", unit="gauge"):
#         handle = batcher.handles[gid]
#         start_idx = handle.date_to_idx(train_start_date)
#         end_idx = handle.date_to_idx(train_end_date)
#         q_train = handle.q_obs.values[start_idx:end_idx]
#         n_valid = np.sum(~np.isnan(q_train))
#         if n_valid < 100:
#             print(f"  Excluding gauge {gid}: only {n_valid} valid train-period observations")
#             excluded_gauges.append(gid)
#             continue
#         q_mean = np.nanmean(q_train)
#         q_std = np.nanstd(q_train) + 1e-8
#         q_stats[gid] = (q_mean, q_std)

#     for gid in excluded_gauges:
#         batcher.gauge_ids.remove(gid)
#         del batcher.handles[gid]
#         for cluster_gauges in batcher.cluster_to_gauges.values():
#             if gid in cluster_gauges:
#                 cluster_gauges.remove(gid)
#     print(f"Excluded {len(excluded_gauges)} gauges with insufficient train-period data: {excluded_gauges}")
#     print(f"Proceeding with {len(batcher.gauge_ids)} gauges")

#     torch.manual_seed(cfg.get("seed", 42))
#     model = CatchmentLSTM(
#         dynamic_size=n_dyn, static_size=n_static,
#         hidden_size=cfg.get("hidden_size", 64), num_layers=cfg.get("num_layers", 2),
#         dropout_p=cfg.get("dropout", 0.2),
#     ).to(device)
#     optimizer = optim.Adam(model.parameters(), lr=cfg.get("learning_rate", 1e-3), weight_decay=1e-5)

#     steps_per_epoch = cfg.get("steps_per_epoch", 200)
#     fdc_weight = cfg.get("fdc_weight", 1.0)
#     rfl_weight = cfg.get("rfl_weight", 16.0)
#     pointwise_weight = cfg.get("pointwise_weight", 0.0)  # 0.0 = off by default, opt-in
#     consistency_weight = cfg.get("consistency_weight", 0.0)  # 0.0 = off by default, opt-in
#     require_full_window = loss_type in ("rfl", "both")

#     diag_count = 0
#     max_diag = 5

#     epoch_pbar = tqdm(range(cfg.num_epochs), desc="Epochs", unit="epoch")
#     for epoch in epoch_pbar:
#         model.train()
#         running_loss = running_fdc = running_rfl = 0.0
#         n_steps = 0

#         step_pbar = tqdm(range(steps_per_epoch), desc=f"Epoch {epoch:02d} steps", unit="step", leave=False)
#         for step in step_pbar:
#             batch = batcher.get_batch(G_b, batch_window_hours, train_start_date, train_end_date)
#             selected = batch["selected_gauges"]

#             x_d_list, x_s_list, q_list, valid_gauges, n_catchments_per_gauge = [], [], [], [], []
#             for gid in selected:
#                 dyn = batch["per_gauge_dyn"][gid]
#                 stat = batch["per_gauge_static"][gid]
#                 q_window = batch["per_gauge_qobs"][gid]

#                 q_valid = ~np.isnan(q_window)
#                 if require_full_window and not q_valid.all():
#                     continue
#                 if q_valid.sum() < 10:
#                     continue

#                 q_mean, q_std = q_stats[gid]
#                 dyn_norm = np.clip((dyn - dyn_mean) / dyn_std, -10, 10)
#                 stat_norm = np.clip((stat - stat_mean) / stat_std, -10, 10)
#                 q_norm = (q_window - q_mean) / q_std

#                 x_d_list.append(torch.tensor(dyn_norm, dtype=torch.float32, device=device))
#                 x_s_list.append(torch.tensor(stat_norm, dtype=torch.float32, device=device))
#                 q_list.append(torch.tensor(q_norm, dtype=torch.float32, device=device))
#                 valid_gauges.append(gid)
#                 n_catchments_per_gauge.append(dyn.shape[0])

#             if len(valid_gauges) == 0:
#                 continue

#             x_d = torch.cat(x_d_list, dim=0)
#             x_s = torch.cat(x_s_list, dim=0)
#             q_b = torch.stack(q_list, dim=0)  # (n_valid_gauges, T_b)

#             optimizer.zero_grad()
#             pred = model(x_d, x_s)  # (total_catchments_in_batch, T_b), normalized space

#             # --- area-weighted aggregation: de-normalize each catchment's
#             # prediction to physical mm/h (using ITS gauge's own scale),
#             # aggregate by area within that gauge, re-normalize the
#             # aggregated series (same gauge's scale) for cross-gauge pooling.
#             pred_chunks = torch.split(pred, n_catchments_per_gauge, dim=0)
#             pred_agg_list = []
#             member_list = []  # per gauge: (catchment members in gauge-normalized space (C, T_b), areas (C,))
#             consistency_penalties = []
#             for gid, pred_chunk in zip(valid_gauges, pred_chunks):
#                 q_mean, q_std = q_stats[gid]
#                 pred_mm_h = pred_chunk * q_std + q_mean
#                 pred_mm_h = torch.clamp(pred_mm_h, min=0.0)

#                 areas = batch["per_gauge_areas"][gid]
#                 areas_t = torch.tensor(areas, dtype=torch.float32, device=device).unsqueeze(1)
#                 total_area = areas_t.sum()

#                 gauge_agg_mm_h = (pred_mm_h * areas_t).sum(dim=0) / total_area  # (T_b,)
#                 gauge_agg_norm = (gauge_agg_mm_h - q_mean) / q_std
#                 pred_agg_list.append(gauge_agg_norm)
#                 member_list.append(((pred_mm_h - q_mean) / q_std, areas_t.squeeze(1)))

#                 if consistency_weight > 0 and pred_mm_h.shape[0] > 1:
#                     consistency_penalties.append(
#                         catchment_consistency_penalty(pred_mm_h, areas_t.squeeze(1))
#                     )

#             pred_agg = torch.stack(pred_agg_list, dim=0)  # (n_valid_gauges, T_b) -- matches q_b shape
#             consistency_loss = (torch.stack(consistency_penalties).mean()
#                                  if consistency_penalties else torch.tensor(0.0, device=device))
#             args = (scoring, crps_members, crps_lag, pred_agg, q_b, member_list)

#             fdc_val = rfl_val = None
#             if loss_type == "fdc":
#                 q_b_valid = q_b[~torch.isnan(q_b)]
#                 if q_b_valid.numel() < 10:
#                     continue
#                 pointwise_loss = pointwise_mse(pred_agg, q_b)
#                 loss = (fdc_term(*args) + consistency_weight * consistency_loss
#                         + pointwise_weight * pointwise_loss)
#                 fdc_val = loss.item()
#             elif loss_type == "rfl":
#                 pointwise_loss = pointwise_mse(pred_agg, q_b)
#                 loss = (rfl_term(*args) + consistency_weight * consistency_loss
#                         + pointwise_weight * pointwise_loss)
#                 rfl_val = loss.item()
#             elif loss_type == "mse":
#                 # baseline: plain pointwise MSE only, in the same normalized area-weighted
#                 # aggregated space as fdc/rfl/both (no signature terms)
#                 pointwise_loss = pointwise_mse(pred_agg, q_b)
#                 loss = pointwise_loss + consistency_weight * consistency_loss
#             else:
#                 q_b_valid = q_b[~torch.isnan(q_b)]
#                 if q_b_valid.numel() < 10:
#                     continue
#                 fdc_loss = fdc_term(*args)
#                 rfl_loss = rfl_term(*args)
#                 pointwise_loss = pointwise_mse(pred_agg, q_b)
#                 loss = (fdc_weight * fdc_loss + rfl_weight * rfl_loss
#                         + consistency_weight * consistency_loss + pointwise_weight * pointwise_loss)
#                 fdc_val, rfl_val = fdc_loss.item(), rfl_loss.item()

#             if torch.isnan(loss) or torch.isinf(loss):
#                 if diag_count < max_diag:
#                     diag_count += 1
#                     print(f"\n!!! NaN/Inf loss at epoch {epoch} step {step} !!!")
#                     print(f"  valid_gauges in this batch: {valid_gauges}")
#                     print(f"  pred_agg: shape={pred_agg.shape} min={pred_agg.min().item():.4f} "
#                           f"max={pred_agg.max().item():.4f} has_nan={torch.isnan(pred_agg).any().item()}")
#                     print(f"  q_b: shape={q_b.shape} min={q_b.min().item():.4f} max={q_b.max().item():.4f} "
#                           f"has_nan={torch.isnan(q_b).any().item()}")
#                 else:
#                     print(f"  WARNING: NaN/Inf loss at epoch {epoch} step {step}, skipping")
#                 continue

#             loss.backward()
#             torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
#             optimizer.step()

#             running_loss += loss.item()
#             if fdc_val is not None:
#                 running_fdc += fdc_val
#             if rfl_val is not None:
#                 running_rfl += rfl_val
#             n_steps += 1
#             step_pbar.set_postfix(loss=f"{loss.item():.5f}", valid_steps=n_steps)
#         step_pbar.close()

#         avg_loss = running_loss / n_steps if n_steps > 0 else float("nan")
#         msg = f"[Epoch {epoch:02d}] avg_loss={avg_loss:.5f}"
#         if loss_type == "both" and n_steps > 0:
#             msg += f" (fdc={running_fdc / n_steps:.5f}, rfl={running_rfl / n_steps:.5f})"
#         msg += f" ({n_steps}/{steps_per_epoch} valid steps)"
#         print(msg)
#         epoch_pbar.set_postfix(avg_loss=f"{avg_loss:.5f}")

#     run_dir.mkdir(parents=True, exist_ok=True)
#     torch.save({
#         "model_state": model.state_dict(),
#         "dyn_mean": dyn_mean, "dyn_std": dyn_std,
#         "stat_mean": stat_mean, "stat_std": stat_std,
#         "q_stats": q_stats,
#         "gauge_ids": batcher.gauge_ids,
#         "config": cfg.as_dict(),
#         "aggregation": "area_weighted",  # marks this checkpoint as using the refined training objective
#         "scoring": scoring, "crps_members": crps_members, "crps_lag": crps_lag,
#     }, run_dir / "model_final.pt")
#     print("Saved to", run_dir / "model_final.pt")








########################################
##  The following code is a modified version of the original NeuralNGEN training script, adapted to perform multi-gauge training with area-weighted aggregation of catchment predictions. The modifications ensure that the training objective aligns with physical deployment, where each gauge's catchments are aggregated before scoring-rule comparisons. The scoring-rule functions themselves remain unchanged, but the input to these functions is now the area-weighted aggregated predictions.
############################################

# """
# Multi-gauge training matching the paper's Eq. 3-10, REFINED so the training
# objective matches physical deployment: instead of pooling raw per-catchment
# predictions directly, each gauge's catchments are AREA-WEIGHTED AGGREGATED
# into one combined series (matching how NextGen's t-route physically sums
# area-weighted catchment contributions) BEFORE the scoring-rule comparison.
# The scoring-rule functions themselves are unchanged -- only what gets fed
# into them changes.
# """
# from pathlib import Path
# import numpy as np
# import pandas as pd
# import torch
# import torch.optim as optim

# try:
#     from tqdm import tqdm
# except ImportError:
#     def tqdm(iterable, *args, **kwargs):
#         return iterable

# from NeuralNGEN.src.dataset.multi_gauge_batcher import MultiGaugeBatcher
# from NeuralNGEN.src.models.catchment_lstm import CatchmentLSTM
# from NeuralNGEN.src.losses.scoring_rules import fdc_divergence, rfl_divergence, pointwise_mse
# from src.losses.scoring_rules_Vrugt import fdc_divergence, rfl_divergence, pointwise_mse
# from NeuralNGEN.src.losses.catchment_consistency import catchment_consistency_penalty


# def train_multi_gauge(cfg, device: torch.device, run_dir: Path):
#     loss_type = cfg.loss_type
#     assert loss_type in ("fdc", "rfl", "both", "mse"), f"unknown loss_type: {loss_type}"
#     print(f"=== Multi-gauge training (area-weighted aggregation), loss_type={loss_type}, device={device} ===")

#     gauge_ids = cfg.basins
#     print(f"Basin list: {len(gauge_ids)} gauges")

#     clusters_df = pd.read_csv(cfg.clusters_file, dtype={"gauge_id": str})
#     clusters = dict(zip(clusters_df["gauge_id"], clusters_df["Clusters"]))
#     gauge_ids = [g for g in gauge_ids if g in clusters]
#     print(f"{len(gauge_ids)} gauges have cluster assignments, proceeding with those")

#     batcher = MultiGaugeBatcher(
#         gauge_ids=gauge_ids, clusters=clusters,
#         gauges_root=cfg.gauges_root, streamflow_dir=cfg.streamflow_dir,
#         dynamic_inputs=cfg.dynamic_inputs, static_attributes=cfg.static_attributes,
#         seed=cfg.get("seed", 42),
#     )

#     train_start_date = pd.Timestamp(cfg.train_start_date)
#     train_end_date = pd.Timestamp(cfg.train_end_date)
#     print(f"Train window (calendar dates, applied per-gauge): {train_start_date} to {train_end_date}")

#     n_dyn = len(cfg.dynamic_inputs)
#     n_static = len(cfg.static_attributes)
#     batch_window_hours = cfg.get("batch_window_hours", 168)
#     G_b = cfg.get("spatial_length", 8)

#     print("Sampling for global dynamic-input normalization stats...")
#     sample_dyn = []
#     rng = np.random.default_rng(cfg.get("seed", 42))
#     n_norm_samples = cfg.get("n_norm_samples", 500)
#     attempts = 0
#     norm_pbar = tqdm(total=n_norm_samples, desc="Normalization samples", unit="sample")
#     while len(sample_dyn) < n_norm_samples and attempts < n_norm_samples * 3:
#         attempts += 1
#         gid = rng.choice(batcher.gauge_ids)
#         handle = batcher.handles[gid]
#         start_idx = handle.date_to_idx(train_start_date)
#         end_idx = handle.date_to_idx(train_end_date)
#         if end_idx - start_idx <= batch_window_hours:
#             continue
#         start_row = rng.integers(start_idx, end_idx - batch_window_hours)
#         start_date = handle.time_index[start_row]
#         dyn, _ = handle.get_window_by_date(start_date, batch_window_hours)
#         if dyn is None:
#             continue
#         sample_dyn.append(dyn.reshape(-1, n_dyn))
#         norm_pbar.update(1)
#     norm_pbar.close()
#     sample_dyn = np.concatenate(sample_dyn, axis=0)
#     dyn_mean = sample_dyn.mean(axis=0)
#     dyn_std = sample_dyn.std(axis=0) + 1e-8
#     print(f"Global dynamic stats computed from {len(sample_dyn)} sampled rows")

#     all_static = np.concatenate([batcher.handles[g].static for g in batcher.gauge_ids], axis=0)
#     stat_mean = all_static.mean(axis=0)
#     stat_std = all_static.std(axis=0) + 1e-8

#     q_stats = {}
#     excluded_gauges = []
#     for gid in tqdm(list(batcher.gauge_ids), desc="Computing per-gauge q stats", unit="gauge"):
#         handle = batcher.handles[gid]
#         start_idx = handle.date_to_idx(train_start_date)
#         end_idx = handle.date_to_idx(train_end_date)
#         q_train = handle.q_obs.values[start_idx:end_idx]
#         n_valid = np.sum(~np.isnan(q_train))
#         if n_valid < 100:
#             print(f"  Excluding gauge {gid}: only {n_valid} valid train-period observations")
#             excluded_gauges.append(gid)
#             continue
#         q_mean = np.nanmean(q_train)
#         q_std = np.nanstd(q_train) + 1e-8
#         q_stats[gid] = (q_mean, q_std)

#     for gid in excluded_gauges:
#         batcher.gauge_ids.remove(gid)
#         del batcher.handles[gid]
#         for cluster_gauges in batcher.cluster_to_gauges.values():
#             if gid in cluster_gauges:
#                 cluster_gauges.remove(gid)
#     print(f"Excluded {len(excluded_gauges)} gauges with insufficient train-period data: {excluded_gauges}")
#     print(f"Proceeding with {len(batcher.gauge_ids)} gauges")

#     torch.manual_seed(cfg.get("seed", 42))
#     model = CatchmentLSTM(
#         dynamic_size=n_dyn, static_size=n_static,
#         hidden_size=cfg.get("hidden_size", 64), num_layers=cfg.get("num_layers", 2),
#         dropout_p=cfg.get("dropout", 0.2),
#     ).to(device)
#     optimizer = optim.Adam(model.parameters(), lr=cfg.get("learning_rate", 1e-3), weight_decay=1e-5)

#     steps_per_epoch = cfg.get("steps_per_epoch", 200)
#     fdc_weight = cfg.get("fdc_weight", 1.0)
#     rfl_weight = cfg.get("rfl_weight", 16.0)
#     pointwise_weight = cfg.get("pointwise_weight", 0.0)  # 0.0 = off by default, opt-in
#     consistency_weight = cfg.get("consistency_weight", 0.0)  # 0.0 = off by default, opt-in
#     require_full_window = loss_type in ("rfl", "both")

#     diag_count = 0
#     max_diag = 5

#     epoch_pbar = tqdm(range(cfg.num_epochs), desc="Epochs", unit="epoch")
#     for epoch in epoch_pbar:
#         model.train()
#         running_loss = running_fdc = running_rfl = 0.0
#         n_steps = 0

#         step_pbar = tqdm(range(steps_per_epoch), desc=f"Epoch {epoch:02d} steps", unit="step", leave=False)
#         for step in step_pbar:
#             batch = batcher.get_batch(G_b, batch_window_hours, train_start_date, train_end_date)
#             selected = batch["selected_gauges"]

#             x_d_list, x_s_list, q_list, valid_gauges, n_catchments_per_gauge = [], [], [], [], []
#             for gid in selected:
#                 dyn = batch["per_gauge_dyn"][gid]
#                 stat = batch["per_gauge_static"][gid]
#                 q_window = batch["per_gauge_qobs"][gid]

#                 q_valid = ~np.isnan(q_window)
#                 if require_full_window and not q_valid.all():
#                     continue
#                 if q_valid.sum() < 10:
#                     continue

#                 q_mean, q_std = q_stats[gid]
#                 dyn_norm = np.clip((dyn - dyn_mean) / dyn_std, -10, 10)
#                 stat_norm = np.clip((stat - stat_mean) / stat_std, -10, 10)
#                 q_norm = (q_window - q_mean) / q_std

#                 x_d_list.append(torch.tensor(dyn_norm, dtype=torch.float32, device=device))
#                 x_s_list.append(torch.tensor(stat_norm, dtype=torch.float32, device=device))
#                 q_list.append(torch.tensor(q_norm, dtype=torch.float32, device=device))
#                 valid_gauges.append(gid)
#                 n_catchments_per_gauge.append(dyn.shape[0])

#             if len(valid_gauges) == 0:
#                 continue

#             x_d = torch.cat(x_d_list, dim=0)
#             x_s = torch.cat(x_s_list, dim=0)
#             q_b = torch.stack(q_list, dim=0)  # (n_valid_gauges, T_b)

#             optimizer.zero_grad()
#             pred = model(x_d, x_s)  # (total_catchments_in_batch, T_b), normalized space

#             # --- area-weighted aggregation: de-normalize each catchment's
#             # prediction to physical mm/h (using ITS gauge's own scale),
#             # aggregate by area within that gauge, re-normalize the
#             # aggregated series (same gauge's scale) for cross-gauge pooling.
#             pred_chunks = torch.split(pred, n_catchments_per_gauge, dim=0)
#             pred_agg_list = []
#             consistency_penalties = []
#             for gid, pred_chunk in zip(valid_gauges, pred_chunks):
#                 q_mean, q_std = q_stats[gid]
#                 pred_mm_h = pred_chunk * q_std + q_mean
#                 pred_mm_h = torch.clamp(pred_mm_h, min=0.0)

#                 areas = batch["per_gauge_areas"][gid]
#                 areas_t = torch.tensor(areas, dtype=torch.float32, device=device).unsqueeze(1)
#                 total_area = areas_t.sum()

#                 gauge_agg_mm_h = (pred_mm_h * areas_t).sum(dim=0) / total_area  # (T_b,)
#                 gauge_agg_norm = (gauge_agg_mm_h - q_mean) / q_std
#                 pred_agg_list.append(gauge_agg_norm)

#                 if consistency_weight > 0 and pred_mm_h.shape[0] > 1:
#                     consistency_penalties.append(
#                         catchment_consistency_penalty(pred_mm_h, areas_t.squeeze(1))
#                     )

#             pred_agg = torch.stack(pred_agg_list, dim=0)  # (n_valid_gauges, T_b) -- matches q_b shape
#             consistency_loss = (torch.stack(consistency_penalties).mean()
#                                  if consistency_penalties else torch.tensor(0.0, device=device))

#             fdc_val = rfl_val = None
#             if loss_type == "fdc":
#                 q_b_valid = q_b[~torch.isnan(q_b)]
#                 if q_b_valid.numel() < 10:
#                     continue
#                 pointwise_loss = pointwise_mse(pred_agg, q_b)
#                 loss = (fdc_divergence(pred_agg, q_b_valid) + consistency_weight * consistency_loss
#                         + pointwise_weight * pointwise_loss)
#                 fdc_val = loss.item()
#             elif loss_type == "rfl":
#                 pointwise_loss = pointwise_mse(pred_agg, q_b)
#                 loss = (rfl_divergence(pred_agg, q_b) + consistency_weight * consistency_loss
#                         + pointwise_weight * pointwise_loss)
#                 rfl_val = loss.item()
#             elif loss_type == "mse":
#                 # baseline: plain pointwise MSE only, in the same normalized area-weighted
#                 # aggregated space as fdc/rfl/both (no signature terms)
#                 pointwise_loss = pointwise_mse(pred_agg, q_b)
#                 loss = pointwise_loss + consistency_weight * consistency_loss
#             else:
#                 q_b_valid = q_b[~torch.isnan(q_b)]
#                 if q_b_valid.numel() < 10:
#                     continue
#                 fdc_loss = fdc_divergence(pred_agg, q_b_valid)
#                 rfl_loss = rfl_divergence(pred_agg, q_b)
#                 pointwise_loss = pointwise_mse(pred_agg, q_b)
#                 loss = (fdc_weight * fdc_loss + rfl_weight * rfl_loss
#                         + consistency_weight * consistency_loss + pointwise_weight * pointwise_loss)
#                 fdc_val, rfl_val = fdc_loss.item(), rfl_loss.item()

#             if torch.isnan(loss) or torch.isinf(loss):
#                 if diag_count < max_diag:
#                     diag_count += 1
#                     print(f"\n!!! NaN/Inf loss at epoch {epoch} step {step} !!!")
#                     print(f"  valid_gauges in this batch: {valid_gauges}")
#                     print(f"  pred_agg: shape={pred_agg.shape} min={pred_agg.min().item():.4f} "
#                           f"max={pred_agg.max().item():.4f} has_nan={torch.isnan(pred_agg).any().item()}")
#                     print(f"  q_b: shape={q_b.shape} min={q_b.min().item():.4f} max={q_b.max().item():.4f} "
#                           f"has_nan={torch.isnan(q_b).any().item()}")
#                 else:
#                     print(f"  WARNING: NaN/Inf loss at epoch {epoch} step {step}, skipping")
#                 continue

#             loss.backward()
#             torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
#             optimizer.step()

#             running_loss += loss.item()
#             if fdc_val is not None:
#                 running_fdc += fdc_val
#             if rfl_val is not None:
#                 running_rfl += rfl_val
#             n_steps += 1
#             step_pbar.set_postfix(loss=f"{loss.item():.5f}", valid_steps=n_steps)
#         step_pbar.close()

#         avg_loss = running_loss / n_steps if n_steps > 0 else float("nan")
#         msg = f"[Epoch {epoch:02d}] avg_loss={avg_loss:.5f}"
#         if loss_type == "both" and n_steps > 0:
#             msg += f" (fdc={running_fdc / n_steps:.5f}, rfl={running_rfl / n_steps:.5f})"
#         msg += f" ({n_steps}/{steps_per_epoch} valid steps)"
#         print(msg)
#         epoch_pbar.set_postfix(avg_loss=f"{avg_loss:.5f}")

#     run_dir.mkdir(parents=True, exist_ok=True)
#     torch.save({
#         "model_state": model.state_dict(),
#         "dyn_mean": dyn_mean, "dyn_std": dyn_std,
#         "stat_mean": stat_mean, "stat_std": stat_std,
#         "q_stats": q_stats,
#         "gauge_ids": batcher.gauge_ids,
#         "config": cfg.as_dict(),
#         "aggregation": "area_weighted",  # marks this checkpoint as using the refined training objective
#     }, run_dir / "model_final.pt")
#     print("Saved to", run_dir / "model_final.pt")