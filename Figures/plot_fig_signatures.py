"""Figure - Which hydrologic signatures each training objective reproduces, across all basins.
Routed NextGen streamflow (MSE, CRPS-Q, CRPS-dQ, CRPS-Q+dQ) and NWM v3.0 vs USGS, 2018-2023, daily.
  (a) Median signature error over all basins, per model (columns) and signature (rows)
  (b) Error of CRPS-Q+dQ relative to MSE, per hydroclimatic cluster
  (c) Error of CRPS-Q+dQ relative to NWM v3.0, per hydroclimatic cluster
Signatures (Yilmaz et al., 2008; Sawicz et al., 2011; Addor et al., 2018):
  mean flow, Q95 (high flow), Q5 (low flow), FDC mid-segment slope, baseflow index,
  recession constant, rate of rise, high- and low-flow days per year, half-flow date.
  Errors: relative |sim-obs|/obs, or absolute for BFI, recession constant, days and dates.
Usage: python NeuralNGEN/scripts/plot_fig_signatures.py --out NeuralNGEN/Figures/fig_signatures.png
"""
import argparse, glob, os, re
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)
from matplotlib.colors import TwoSlopeNorm

SCEN = {"MSE": "mse", "CRPS-Q": "fdc", "CRPS-ΔQ": "rfl", "CRPS-Q+ΔQ": "all"}
DATES = pd.date_range("2018-01-01", "2023-01-31", freq="D")
SIGS = [  # name, kind ('rel' relative error, 'abs' absolute error in its own unit)
    ("Mean flow", "rel"), ("High flow Q95", "rel"), ("Low flow Q5", "rel"),
    ("FDC mid-slope", "rel"), ("Baseflow index", "abs"), ("Recession constant", "abs"),
    ("Rate of rise", "rel"), ("High-flow days (yr$^{-1}$)", "abs"), ("Low-flow days (yr$^{-1}$)", "abs"),
    ("Half-flow date (d)", "abs")]


def signatures(q):
    q = np.asarray(q, float)
    ok = np.isfinite(q)
    if ok.sum() < 365:
        return np.full(len(SIGS), np.nan)
    s = pd.Series(q, index=DATES)
    v = s[ok].values
    mean, med = v.mean(), np.median(v)
    q95, q5 = np.percentile(v, 95), np.percentile(v, 5)
    q33, q66 = np.percentile(v, 66), np.percentile(v, 33)          # exceedance 33% / 66%
    slope = (np.log(max(q33, 1e-6)) - np.log(max(q66, 1e-6))) / 0.33
    b, f = np.zeros_like(v), 0.0                                    # Lyne-Hollick, alpha 0.925
    for t in range(1, len(v)):
        f = 0.925 * f + 0.5 * 1.925 * (v[t] - v[t - 1])
        f = min(max(f, 0.0), v[t]); b[t] = v[t] - f
    bfi = b.sum() / max(v.sum(), 1e-9)
    dq = np.diff(v)
    rec = (dq[1:] < 0) & (dq[:-1] < 0) & (v[1:-1] > 0)               # >= 2 falling days
    k = np.median(v[2:][rec] / v[1:-1][rec]) if rec.sum() > 10 else np.nan
    rise = dq[dq > 0].mean() / max(mean, 1e-9) if np.any(dq > 0) else np.nan
    hf = np.mean(v > 9 * med) * 365.25
    lf = np.mean(v < 0.2 * mean) * 365.25
    wy = s.copy(); wy.index = wy.index + pd.DateOffset(months=3)      # water year Oct-Sep
    hfd = []
    for _, y in wy.groupby(wy.index.year):
        y = y.dropna()
        if len(y) > 300 and y.sum() > 0:
            hfd.append(np.searchsorted(y.cumsum().values, 0.5 * y.sum()))
    return np.array([mean, q95, q5, slope, bfi, k, rise, hf, lf,
                     np.mean(hfd) if hfd else np.nan])


def errors(sim, obs):
    e = np.empty(len(SIGS))
    for j, (_, kind) in enumerate(SIGS):
        if kind == "rel":
            e[j] = abs(sim[j] - obs[j]) / abs(obs[j]) if np.isfinite(obs[j]) and obs[j] != 0 else np.nan
        else:
            e[j] = abs(sim[j] - obs[j])
    return e


def to_daily(da, g, five_min):
    s = da.sel(gauge=g).to_series()
    if five_min:
        s.index = s.index - pd.Timedelta(minutes=5)
    return s.resample("D").mean().reindex(DATES).values


def load_clusters(path):
    """Map gauge id -> cluster label from hydro_clusters.csv (column names detected)."""
    if not path or not os.path.exists(path):
        return {}
    try:
        c = pd.read_csv(path, dtype=str)
        gcol = next((x for x in c.columns if re.search("gauge|gage|site|basin|^id", x, re.I)), c.columns[0])
        ccol = next((x for x in c.columns if re.search("name|label|regime", x, re.I)),
                    next(x for x in c.columns if re.search("clust", x, re.I)))
        ids = c[gcol].str.extract(r"(\d+)")[0].str.zfill(8)
        return dict(zip(ids, c[ccol]))
    except Exception as e:
        print("clusters not used:", e)
        return {}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="/bighome/hdagne1/NeuralNGEN/results")
    p.add_argument("--clusters", default="/bighome/hdagne1/NeuralNGEN/data/hydro_clusters.csv")
    p.add_argument("--out", default="fig_signatures.png")
    a = p.parse_args()
    R = a.results

    obs = xr.open_dataset(f"{R}/usgs_obs_gauges.nc").flow
    nwm = xr.open_dataset(f"{R}/nwm_gauges.nc").flow
    sims = {m: xr.open_dataset(f"{R}/troute_{s}_gauges.nc").flow for m, s in SCEN.items()}
    gauges = sorted(set(obs.gauge.values).intersection(*[set(d.gauge.values) for d in sims.values()]))
    models = list(SCEN) + ["NWM v3.0"]
    E = {m: [] for m in models}
    kept = []
    for i, g in enumerate(gauges, 1):
        so = signatures(to_daily(obs, g, False))
        if np.all(np.isnan(so)):
            continue
        row = {m: errors(signatures(to_daily(sims[m], g, True)), so) for m in SCEN}
        row["NWM v3.0"] = (errors(signatures(to_daily(nwm, g, False)), so) if g in nwm.gauge
                           else np.full(len(SIGS), np.nan))
        for m in models:
            E[m].append(row[m])
        kept.append(g)
        if i % 50 == 0:
            print(f"  {i}/{len(gauges)} gauges")
    E = {m: np.array(v) for m, v in E.items()}
    clus = load_clusters(a.clusters)
    cl = np.array([clus.get(g, "Unclustered") for g in kept])

    # ------------------------------------------------------------------ figure
    plt.rcParams.update({"font.family": "serif",
                         "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "STIXGeneral",
                                        "DejaVu Serif"], "mathtext.fontset": "stix",
                         "font.size": 12, "axes.labelsize": 13, "xtick.labelsize": 11.5,
                         "ytick.labelsize": 11.5})
    names = [s for s, _ in SIGS]
    fig = plt.figure(figsize=(18, 8.5))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.1, 1, 1], wspace=0.08)

    # (a) median error per model (numbers); colour = error relative to MSE (log2)
    ax = fig.add_subplot(gs[0])
    med = np.array([[np.nanmedian(E[m][:, j]) for m in models] for j in range(len(SIGS))])
    eps = 1e-3 * np.nanmax(med, axis=1, keepdims=True) + 1e-9
    rel = np.log2((med + eps) / (med[:, [0]] + eps))
    norm = TwoSlopeNorm(0, -1.5, 1.5)
    ax.imshow(rel, cmap="gist_rainbow_r", norm=norm, aspect="auto")
    for j in range(len(SIGS)):
        for k in range(len(models)):
            ax.text(k, j, f"{med[j, k]:.2f}", ha="center", va="center", fontsize=10.5)
    ax.set_xticks(range(len(models))); ax.set_xticklabels(models, rotation=30, ha="right")
    ax.set_yticks(range(len(SIGS))); ax.set_yticklabels(names)
    ax.set_title("(a) Median error, all basins", loc="left", fontweight="bold")

    # (b, c) per cluster: log2(error ratio) of CRPS-Q+dQ vs MSE and vs NWM
    groups = [c for c in pd.Series(cl).value_counts().index if (cl == c).sum() >= 5]
    for panel, (ref, letter) in enumerate([("MSE", "b"), ("NWM v3.0", "c")], 1):
        ax = fig.add_subplot(gs[panel])
        M = np.array([[np.log2((np.nanmedian(E["CRPS-Q+ΔQ"][cl == c, j]) + eps[j, 0]) /
                               (np.nanmedian(E[ref][cl == c, j]) + eps[j, 0])) for c in groups]
                      for j in range(len(SIGS))])
        im = ax.imshow(M, cmap="gist_rainbow_r", norm=norm, aspect="auto")
        for j in range(M.shape[0]):
            for k in range(M.shape[1]):
                if np.isfinite(M[j, k]):
                    ax.text(k, j, f"{100 * (2 ** M[j, k] - 1):+.0f}%", ha="center", va="center",
                            fontsize=10)
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels([f"{c} ({(cl == c).sum()})" for c in groups], rotation=35, ha="right")
        ax.set_yticks(range(len(SIGS))); ax.set_yticklabels([] if panel else names)
        ax.set_title(f"({letter}) CRPS-Q+ΔQ vs {ref}, by cluster", loc="left", fontweight="bold")
    cb = fig.colorbar(im, ax=fig.axes, fraction=0.02, pad=0.01)
    cb.set_label("log$_2$ error ratio to reference (< 0: lower error)")
    cb.set_ticks([-1.5, -1, -0.5, 0, 0.5, 1, 1.5])

    fig.savefig(a.out, dpi=400, bbox_inches="tight")
    print(f"saved {a.out}: {len(kept)} basins, {len(groups)} clusters")
    tab = pd.DataFrame(med, index=names, columns=models).round(3)
    print(tab.to_string())
    tab.to_csv(os.path.splitext(a.out)[0] + "_median_errors.csv")


if __name__ == "__main__":
    main()