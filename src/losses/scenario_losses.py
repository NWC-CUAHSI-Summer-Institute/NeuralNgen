"""
Training losses of the six scenarios (Eqs. 4-11 of the Methods), all in mm/day.

Inputs for one batch B (Eq. 3), given per gauge g:
    yc_g  : (C_g, T_b + 1) catchment runoff for the days t0, t0+1, ..., t0+T_b
    alpha : (C_g,)         area shares, A_c / A_g (Eq. 2)
    yg    : (G, T_b + 1)   gauge runoff depth (Eq. 2), NaN where the observation is missing
Day t0 only provides the previous day of the first difference; the batch window T_B is t0+1 ... t0+T_b.

    MSE         Eq. 5
    MAE-Q       Eq. 6a
    MAE-Q+dQ    Eq. 6c     (Eq. 6b is only a component and is not trained alone)
    CRPS-Q      Eq. 11a    CRPS_g(t) from Eq. 9
    CRPS-dQ     Eq. 11b    CRPS_g^Delta(t): Eq. 9 with dy_c(t) and dy_g(t)
    CRPS-Q+dQ   Eq. 11c

Every loss is the mean over the valid (g, t) pairs of the batch (1 / N_B). A pair is valid when the
observation (and, for dQ, the observation of the previous day) exists.
"""
import torch

from src.losses.scoring_rules_Vrugt import crps_rule   # kernel form, Eq. 9 (sort-based, exact)

LOSS_TYPES = ("mse", "mae_q", "mae_qdq", "crps_q", "crps_dq", "crps_qdq")


def _aggregate(yc, alpha):
    """Eq. 4: area-weighted sum of the catchment runoff, (C, T) -> (T,)."""
    return (alpha[:, None] * yc).sum(0)


def _crps_per_day(members, alpha, obs):
    """members: (C, T), alpha: (C,), obs: (T,) -> CRPS for each day, (T,). NaN where obs is NaN."""
    T = obs.shape[0]
    m = members.t()                                  # (T, C)
    w = alpha[None, :].expand(T, -1)
    ok = ~torch.isnan(obs)
    out = torch.full((T,), float("nan"), dtype=members.dtype, device=members.device)
    if ok.any():
        out[ok] = crps_rule(m[ok], w[ok], obs[ok])
    return out


def gauge_terms(kind, yc, alpha, yg):
    """Per-day loss values of one gauge for one kind in {'mse','mae','crps'} and each of Q and dQ.
    Returns dict {'Q': (T_b,), 'dQ': (T_b,)} of values for t0+1 ... t0+T_b (NaN where not valid)."""
    yg_t, yg_prev = yg[1:], yg[:-1]
    dyg = yg_t - yg_prev
    out = {}
    if kind in ("mse", "mae"):
        ybar = _aggregate(yc, alpha)                 # Eq. 4
        e_q = ybar[1:] - yg_t
        e_dq = (ybar[1:] - ybar[:-1]) - dyg
        if kind == "mse":
            out["Q"], out["dQ"] = e_q ** 2, e_dq ** 2
        else:
            out["Q"], out["dQ"] = e_q.abs(), e_dq.abs()
    else:
        out["Q"] = _crps_per_day(yc[:, 1:], alpha, yg_t)                    # Eq. 9
        out["dQ"] = _crps_per_day(yc[:, 1:] - yc[:, :-1], alpha, dyg)       # Eq. 9 on first differences
    return out


def scenario_loss(loss_type, yc_list, alpha_list, yg, lambda_q=1.0, lambda_dq=1.0):
    """Returns (loss, parts) where parts holds the Q and dQ components for logging (floats or None)."""
    assert loss_type in LOSS_TYPES, f"unknown loss_type: {loss_type}"
    kind = "mse" if loss_type == "mse" else ("mae" if loss_type.startswith("mae") else "crps")
    use_q = loss_type in ("mse", "mae_q", "mae_qdq", "crps_q", "crps_qdq")
    use_dq = loss_type in ("mae_qdq", "crps_dq", "crps_qdq")

    q_vals, dq_vals = [], []
    for i, (yc, alpha) in enumerate(zip(yc_list, alpha_list)):
        t = gauge_terms(kind, yc, alpha, yg[i])
        q_vals.append(t["Q"])
        dq_vals.append(t["dQ"])
    q_all, dq_all = torch.cat(q_vals), torch.cat(dq_vals)

    zero = yg.new_zeros(())
    L_q = q_all[~torch.isnan(q_all)].mean() if use_q and (~torch.isnan(q_all)).any() else zero
    L_dq = dq_all[~torch.isnan(dq_all)].mean() if use_dq and (~torch.isnan(dq_all)).any() else zero
    loss = (lambda_q * L_q if use_q else zero) + (lambda_dq * L_dq if use_dq else zero)
    parts = {"Q": float(L_q.detach()) if use_q else None, "dQ": float(L_dq.detach()) if use_dq else None}
    return loss, parts
