"""Figure 4 - What joint scoring does to catchment runoff, across all gauges.
Reads the .npz files from export_fig3_data.py (yc, alpha, yg, dates per gauge and scenario).
  (a) Seasonal cycle of within-basin spatial spread of runoff
  (b) Spatial spread vs flow condition at the gauge (dry -> flood days)
  (c) Synchrony: how closely each catchment follows the basin response (CDF over gauges)
  (d) Reorganization: rank correlation of mean catchment runoff with the MSE pattern
  (e) Skill of the unrouted area-weighted runoff at the gauge (KGE, CDF over gauges)
  (f) Runoff volume, simulated / observed (CDF over gauges)
Per-gauge statistics are cached in <data>/fig4_cache.npz; use --recompute to rebuild."""
import argparse, glob, os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator, ScalarFormatter

MODELS = ["MSE", "CRPS-Q", "CRPS-dQ", "CRPS-Q+dQ"]
LABEL = {"MSE": "MSE", "CRPS-Q": "CRPS-Q", "CRPS-dQ": "CRPS-ΔQ", "CRPS-Q+dQ": "CRPS-Q+ΔQ"}
CMAP = plt.get_cmap("gist_rainbow")
COLOR = {"MSE": CMAP(0.62), "CRPS-Q": CMAP(0.30), "CRPS-dQ": CMAP(0.12), "CRPS-Q+dQ": CMAP(0.0)}
NQ = 10                                    # flow-condition classes for panel (b)
MIN_MEAN = 0.05                            # mm/d; days with lower basin runoff are skipped for CV


def spatial_cv(yc, a):
    """Area-weighted coefficient of variation across catchments, per day."""
    mu = a @ yc
    sd = np.sqrt(a @ (yc - mu) ** 2)
    return np.where(mu > MIN_MEAN, sd / np.maximum(mu, 1e-12), np.nan)


def ranks(x):
    r = np.empty(len(x)); r[np.argsort(x)] = np.arange(len(x)); return r


def kge(sim, obs):
    r = np.corrcoef(sim, obs)[0, 1]
    return 1 - np.sqrt((r - 1) ** 2 + (sim.std() / obs.std() - 1) ** 2 + (sim.mean() / obs.mean() - 1) ** 2)


def gauge_stats(d, ref_mean):
    yc, a, yg = d["yc"].astype(float), d["alpha"], d["yg"]
    ok = np.isfinite(yg)
    yc, yg, months = yc[:, ok], yg[ok], d["dates"][ok].astype("datetime64[M]").astype(int) % 12
    agg = a @ yc
    cv = spatial_cv(yc, a)
    seas = np.array([np.nanmedian(cv[months == k]) if np.any(months == k) else np.nan
                     for k in range(12)])
    cls = np.minimum((ranks(yg) / len(yg) * NQ).astype(int), NQ - 1)
    flow = np.array([np.nanmedian(cv[cls == k]) for k in range(NQ)])
    sd_c, sd_a = yc.std(1), agg.std()
    rc = ((yc - yc.mean(1, keepdims=True)) @ (agg - agg.mean())) / len(agg)
    corr = np.where(sd_c > 0, rc / np.maximum(sd_c * sd_a, 1e-12), np.nan)
    sync = np.nansum(a * corr) / np.sum(a[np.isfinite(corr)])
    mc = yc.mean(1)
    rho = np.corrcoef(ranks(mc), ranks(ref_mean))[0, 1] if len(mc) > 2 else np.nan
    return dict(seas=seas, flow=flow, sync=sync, rho=rho, kge=kge(agg, yg),
                vol=agg.mean() / yg.mean(), mean_c=mc)


def cdf(ax, v, color, label):
    v = np.sort(v[np.isfinite(v)])
    ax.plot(v, np.arange(1, len(v) + 1) / len(v), color=color, lw=2.4, label=label)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", default="fig4_all_gauges.png")
    p.add_argument("--min_catchments", type=int, default=3)
    p.add_argument("--recompute", action="store_true")
    a = p.parse_args()

    files = {}
    for f in glob.glob(os.path.join(a.data, "*_*.npz")):
        g, m = os.path.basename(f)[:-4].split("_", 1)
        if m in MODELS:
            files[(g, m)] = f
    gauges = sorted({g for g, m in files if all((g, mm) in files for mm in MODELS)})

    cache = os.path.join(a.data, "fig4_cache.npz")
    if os.path.exists(cache) and not a.recompute:
        st = dict(np.load(cache))
    else:
        st = {"ncat": []}
        for i, g in enumerate(gauges, 1):
            ref = None
            for m in MODELS:                              # MSE first: reference spatial pattern
                d = dict(np.load(files[(g, m)]))
                if ref is None:
                    ok = np.isfinite(d["yg"]); ref = d["yc"][:, ok].mean(1)
                    st["ncat"].append(len(d["alpha"]))
                s = gauge_stats(d, ref)
                for k in ["seas", "flow", "sync", "rho", "kge", "vol"]:
                    st.setdefault(f"{k}_{m}", []).append(s[k])
            if i % 25 == 0:
                print(f"  {i}/{len(gauges)} gauges")
        st = {k: np.asarray(v) for k, v in st.items()}
        np.savez(cache, **st)

    keep = st["ncat"] >= a.min_catchments
    n = st["ncat"][keep]

    plt.rcParams.update({"font.family": "serif",
                         "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "STIXGeneral",
                                        "DejaVu Serif"], "mathtext.fontset": "stix",
                         "font.size": 12, "axes.labelsize": 13, "xtick.labelsize": 11.5,
                         "ytick.labelsize": 11.5, "legend.fontsize": 10.5, "axes.linewidth": 1.0,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "legend.frameon": False, "legend.handlelength": 1.8})
    fig, ax = plt.subplots(2, 3, figsize=(17, 10))
    fig.subplots_adjust(hspace=0.36, wspace=0.30)
    ax = ax.ravel()
    for k, x in enumerate(ax):
        x.text(-0.14, 1.03, f"({'abcdef'[k]})", transform=x.transAxes, fontsize=14,
               fontweight="bold", va="bottom")

    # (a) seasonal cycle of spatial spread
    for m in MODELS:
        v = st[f"seas_{m}"][keep]
        med, lo, hi = (np.nanpercentile(v, q, axis=0) for q in (50, 25, 75))
        ax[0].fill_between(range(1, 13), lo, hi, color=COLOR[m], alpha=0.12, lw=0)
        ax[0].plot(range(1, 13), med, color=COLOR[m], lw=2.4, marker="o", ms=4, label=LABEL[m])
    ax[0].set_xticks(range(1, 13)); ax[0].set_xticklabels(list("JFMAMJJASOND"))
    ax[0].set_ylim(bottom=0)
    ax[0].set_xlabel("Month"); ax[0].set_ylabel("Spatial CV of daily catchment runoff")

    # (b) spatial spread vs flow condition at the gauge
    xc = (np.arange(NQ) + 0.5) * 100 / NQ
    for m in MODELS:
        v = st[f"flow_{m}"][keep]
        med, lo, hi = (np.nanpercentile(v, q, axis=0) for q in (50, 25, 75))
        ax[1].fill_between(xc, lo, hi, color=COLOR[m], alpha=0.12, lw=0)
        ax[1].plot(xc, med, color=COLOR[m], lw=2.4, marker="o", ms=4, label=LABEL[m])
    ax[1].set_xlim(0, 100); ax[1].set_ylim(bottom=0)
    ax[1].set_xlabel("Observed flow percentile at gauge (%)")
    ax[1].set_ylabel("Spatial CV of daily catchment runoff")

    # (c) synchrony of catchments with the basin response
    for m in MODELS:
        cdf(ax[2], st[f"sync_{m}"][keep], COLOR[m], LABEL[m])
    ax[2].set_ylim(0, 1); ax[2].set_xlim(right=1)
    ax[2].set_xlabel("Correlation of catchment runoff with basin runoff")
    ax[2].set_ylabel("Fraction of gauges")

    # (d) reorganization of the spatial pattern relative to MSE
    bins = np.logspace(np.log10(n.min()), np.log10(n.max()) + 1e-9, 7)
    for m in MODELS[1:]:
        v = st[f"rho_{m}"][keep]; k = np.digitize(n, bins)
        pts = [(np.sqrt(bins[b - 1] * bins[b]), *np.nanpercentile(v[k == b], [25, 50, 75]))
               for b in range(1, len(bins)) if np.sum(np.isfinite(v[k == b])) >= 3]
        xs, lo, md, hi = np.array(pts).T
        ax[3].scatter(n, v, s=10, color=COLOR[m], alpha=0.25, lw=0)
        ax[3].fill_between(xs, lo, hi, color=COLOR[m], alpha=0.12, lw=0)
        ax[3].plot(xs, md, color=COLOR[m], lw=2.4, label=LABEL[m])
    ax[3].axhline(1, color="0.5", lw=0.9, ls=":")
    ticks = [t for t in [3, 5, 10, 20, 50, 100, 200, 500, 1000] if n.min() <= t <= n.max()]
    ax[3].set_xscale("log"); ax[3].xaxis.set_major_locator(FixedLocator(ticks))
    ax[3].xaxis.set_minor_locator(NullLocator()); ax[3].xaxis.set_major_formatter(ScalarFormatter())
    ax[3].set_xlabel("Upstream catchments")
    ax[3].set_ylabel("Rank correlation with MSE pattern")

    # (e) skill of the unrouted area-weighted runoff
    for m in MODELS:
        cdf(ax[4], st[f"kge_{m}"][keep], COLOR[m], LABEL[m])
    ax[4].set_ylim(0, 1); ax[4].set_xlim(right=1)
    ax[4].set_xlabel("KGE of area-weighted catchment runoff")
    ax[4].set_ylabel("Fraction of gauges")

    # (f) runoff volume
    for m in MODELS:
        cdf(ax[5], st[f"vol_{m}"][keep], COLOR[m], LABEL[m])
    ax[5].axvline(1, color="k", ls="--", lw=1.2)
    ax[5].set_ylim(0, 1)
    ax[5].set_xlabel("Simulated / observed runoff volume")
    ax[5].set_ylabel("Fraction of gauges")

    handles = [plt.Line2D([], [], color=COLOR[m], lw=3, label=LABEL[m]) for m in MODELS]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.94), ncol=4,
               fontsize=13, columnspacing=2.5)
    fig.savefig(a.out, dpi=400, bbox_inches="tight")
    print(f"saved {a.out}; {keep.sum()} gauges with >= {a.min_catchments} catchments")
    for key, name in [("sync", "synchrony"), ("rho", "rank corr. with MSE"), ("kge", "unrouted KGE"),
                      ("vol", "volume ratio")]:
        print(f"{name}, median:", {LABEL[m]: round(float(np.nanmedian(st[f'{key}_{m}'][keep])), 3)
                                   for m in MODELS})


if __name__ == "__main__":
    main()