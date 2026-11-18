"""
CRPS scoring-rule losses (Vrugt, 2024, Eq. 30, 36-37) for distributional streamflow training.

Drop-in replacement for scoring_rules.py: same function names and call signatures.

Difference from scoring_rules.py
--------------------------------
scoring_rules.py      : CRPS DIVERGENCE (energy distance) between two POOLED samples;
                        pred(t) is never paired with obs(t).
scoring_rules_Vrugt.py: CRPS SCORING RULE; at every time step t, the ensemble of predicted
                        values P_t is scored against the SINGLE observation obs(t), and the
                        scores are averaged over time:

    CRPS_t = sum_i w_i |y_i - obs_t| - 1/2 sum_i sum_k w_i w_k |y_i - y_k|      (loss form)
    L      = mean_t CRPS_t

    - y_i are the ensemble members at time t: the C catchment values at t, or, with lag > 0,
      the C catchment values at t-lag ... t (a simple allowance for travel time);
    - w_i are member weights (area weights alpha_c if given, else equal), summing to 1;
    - with a single member (pred has the same shape as obs) CRPS_t = |y_t - obs_t|,
      i.e. the scoring rule reduces to the absolute error (Vrugt, 2024, Sec. 6.1.2).

Expected shapes (time is the LAST axis)
---------------------------------------
    obs  : (..., T)          gauge series, e.g. (T,) or (G, T)
    pred : (..., T)          one value per time step       -> CRPS = absolute error
           (..., C, T)       C catchment series per gauge  -> ensemble of C members
    area_w (optional): (C,) or (..., C), area weights of the catchments

FDC rule : members = values y_c(t)
RFL rule : members = rates  y_c(t) - y_c(t-1), computed within each series BEFORE any
           flattening, scored against obs(t) - obs(t-1).

The spread term is computed by sorting (O(n log n) per time step) and is exact; it equals the
O(n^2) double sum. Missing observations (NaN) are masked, never squeezed out of the series.
"""

import torch


# ------------------------------------------------------------------------------------------
# core: weighted CRPS scoring rule for an ensemble vs one observation, at many time steps
# ------------------------------------------------------------------------------------------
def crps_rule(members: torch.Tensor, w: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
    """CRPS loss per time step.

    members : (N, n)  ensemble values at each of N time steps
    w       : (N, n)  member weights, each row summing to 1
    obs     : (N,)    single observation at each time step
    returns : (N,)    CRPS_t (lower is better; equals -S_CRPS of Vrugt, 2024)
    """
    term1 = (w * (members - obs[:, None]).abs()).sum(1)                 # E_P|Y - obs|
    if members.shape[1] == 1:
        return term1                                                    # point forecast: |y - obs|
    ys, idx = torch.sort(members, dim=1)
    ws = torch.gather(w, 1, idx)
    cw = torch.cumsum(ws, 1)
    below, above = cw - ws, cw[:, -1:] - cw                             # weight below / above member i
    spread = 2.0 * (ws * ys * (below - above)).sum(1)                   # sum_i sum_k w_i w_k |y_i - y_k|
    return term1 - 0.5 * spread


# ------------------------------------------------------------------------------------------
# shape handling: build (members, weights, obs) per time step
# ------------------------------------------------------------------------------------------
def _ensemble(pred: torch.Tensor, obs: torch.Tensor, area_w=None, lag: int = 0):
    T = obs.shape[-1]
    obs2 = obs.reshape(-1, T)                                           # (G, T)
    G = obs2.shape[0]
    if pred.shape == obs.shape:
        pred2 = pred.reshape(G, 1, T)                                   # single member
    else:
        pred2 = pred.reshape(G, -1, T)                                  # (G, C, T)
    C = pred2.shape[1]

    if area_w is None:
        wc = torch.full((G, C), 1.0 / C, dtype=pred2.dtype, device=pred2.device)
    else:
        wc = torch.as_tensor(area_w, dtype=pred2.dtype, device=pred2.device).reshape(-1, C)
        wc = wc.expand(G, C) if wc.shape[0] == 1 else wc
        wc = wc / wc.sum(1, keepdim=True)

    L = int(lag)
    win = pred2.unfold(2, L + 1, 1)                                     # (G, C, T-L, L+1)
    Tn = win.shape[2]
    members = win.permute(0, 2, 1, 3).reshape(G, Tn, C * (L + 1))       # (G, T-L, n)
    w = (wc[:, :, None] / (L + 1)).expand(G, C, L + 1).reshape(G, 1, C * (L + 1)).expand(G, Tn, -1)
    o = obs2[:, L:]                                                     # (G, T-L), aligned with window end
    return members.reshape(G * Tn, -1), w.reshape(G * Tn, -1), o.reshape(-1)


def _masked_mean_crps(members, w, o):
    ok = ~torch.isnan(o) & ~torch.isnan(members).any(1)
    if ok.sum() == 0:
        return torch.tensor(0.0, device=o.device, dtype=members.dtype)
    return crps_rule(members[ok], w[ok], o[ok]).mean()


# ------------------------------------------------------------------------------------------
# public losses
# ------------------------------------------------------------------------------------------
def crps_fdc_rule(pred: torch.Tensor, obs: torch.Tensor, area_w=None, lag: int = 0) -> torch.Tensor:
    """FDC-type CRPS scoring rule: predicted values at t vs the observed value at t."""
    return _masked_mean_crps(*_ensemble(pred, obs, area_w, lag))


def crps_rfl_rule(pred: torch.Tensor, obs: torch.Tensor, area_w=None, lag: int = 0) -> torch.Tensor:
    """RFL-type CRPS scoring rule: predicted rates at t vs the observed rate at t.

    Rates are first differences along time within each series (each catchment, each gauge),
    taken before any flattening. A NaN observation makes the adjacent rates NaN, which are masked.
    """
    if obs.shape[-1] < 2:
        return torch.tensor(0.0, device=pred.device, dtype=pred.dtype)
    dpred = pred[..., 1:] - pred[..., :-1]
    dobs = obs[..., 1:] - obs[..., :-1]
    return _masked_mean_crps(*_ensemble(dpred, dobs, area_w, lag))


# drop-in names, so the training code can switch by changing only the import line
def fdc_divergence(pred: torch.Tensor, obs: torch.Tensor, max_n: int = 2000, area_w=None, lag: int = 0) -> torch.Tensor:
    """Same name as in scoring_rules.py; computes the FDC-type CRPS SCORING RULE.
    max_n is accepted for compatibility and not used (the sorted estimator is O(n log n))."""
    return crps_fdc_rule(pred, obs, area_w, lag)


def rfl_divergence(pred: torch.Tensor, obs: torch.Tensor, max_n: int = 2000, area_w=None, lag: int = 0) -> torch.Tensor:
    """Same name as in scoring_rules.py; computes the RFL-type CRPS SCORING RULE.
    max_n is accepted for compatibility and not used."""
    return crps_rfl_rule(pred, obs, area_w, lag)


def pointwise_mse(pred_agg: torch.Tensor, q_obs: torch.Tensor) -> torch.Tensor:
    """Timing-aware pointwise MSE term (unchanged from scoring_rules.py)."""
    mask = ~torch.isnan(q_obs)
    if mask.sum() == 0:
        return torch.tensor(0.0, device=pred_agg.device)
    return ((pred_agg[mask] - q_obs[mask]) ** 2).mean()