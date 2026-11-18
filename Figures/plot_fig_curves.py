
"""Figure - Hydrologic behaviour of routed NextGen streamflow across all basins, as signature curves.
Daily routed flow (MSE, CRPS-Q, CRPS-dQ, CRPS-Q+dQ), NWM v3.0 and USGS, 2018-2023. Each curve is
the median over basins (band: interquartile range); flows are divided by each basin's observed mean.
  (a) Flow duration curve            inset: FDC bias in high-flow volume, mid-segment slope and
                                            low-flow volume (Yilmaz et al., 2008), median %
  (b) Recession curve -dQ/dt vs Q (Brutsaert & Nieber, 1977)
                                     inset: median recession exponent b
  (c) Rising limb: duration curve of daily rises dQ > 0 (the quantity scored by CRPS-dQ)
                                     inset: median Richards-Baker flashiness index
  (d) Seasonal flow regime           inset: median shift of the half-flow date
Per-basin curves are computed once and saved to --cache. Every later run only reads the cache
and plots (seconds). --recompute rebuilds the cache.
Usage: python NeuralNGEN/scripts/plot_fig_curves.py --out NeuralNGEN/Figures/fig_curves.png
"""
import argparse, os, time, warnings
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from matplotlib.ticker import FixedLocator, NullLocator, FuncFormatter
warnings.filterwarnings("ignore", category=RuntimeWarning)

# Internal keys (also used in the cache file) -- do not change
SCEN = {"MSE": "mse", "CRPS-Q": "fdc", "CRPS-ΔQ": "rfl", "CRPS-Q+ΔQ": "all"}

# Display names in the legend: each label names the file its curve is read from
#   USGS -> usgs_obs_gauges.nc, NWM v3.0 -> nwm_gauges.nc, MSE/CRPS-* -> troute_<mse|fdc|rfl|all>_gauges.nc
LABEL = {"USGS": "USGS",
         "NWM v3.0": "NWM v3.0",
         "MSE": "MSE",
         "CRPS-Q": r"CRPS-$Q$",
         "CRPS-ΔQ": r"CRPS-$\Delta Q$",
         "CRPS-Q+ΔQ": r"CRPS-$Q$+$\Delta Q$"}


CMAP = plt.get_cmap("gist_rainbow")

COLOR = {"USGS": "k", "NWM v3.0": "0.45", "MSE": CMAP(0.62), "CRPS-Q": CMAP(0.30),
         "CRPS-ΔQ": CMAP(0.12), "CRPS-Q+ΔQ": CMAP(0.0)}
STYLE = {"USGS": "--", "NWM v3.0": "-."}
SERIES = ["USGS", "NWM v3.0"] + list(SCEN)
DATES = pd.date_range("2018-01-01", "2023-01-31", freq="D")
P = np.linspace(0.001, 0.999, 200)                 # exceedance probability
XB = np.logspace(-2.5, 1.5, 25)                    # recession bins of Q / mean
LAG = np.arange(-5, 21)                            # days around peak


def to_daily(path, shift):
    """All gauges of one results file as a daily table (DATES x gauge), in one vectorised pass."""
    with xr.open_dataset(path) as ds:
        da = ds.flow.load()
    if shift:                                       # 5-min t-route stamps end of interval
        da = da.assign_coords(time=da.time - np.timedelta64(5, "m"))
    d = da.resample(time="1D").mean().transpose("time", "gauge").to_pandas()
    d.columns = d.columns.astype(str)
    d.index = pd.DatetimeIndex(d.index).normalize()
    return d.reindex(DATES)


def curves(q, qo, peaks):
    """Signature curves of series q (already divided by observed mean); peaks from observations."""
    ok = np.isfinite(q)
    fdc = np.quantile(q[ok], 1 - P) if ok.sum() > 365 else np.full(len(P), np.nan)
    dq = np.diff(q)
    rec = np.r_[False, (dq[1:] < 0) & (dq[:-1] < 0)]          # 2nd+ consecutive falling day
    x, y = q[1:][rec], -dq[rec]
    k = np.digitize(x, XB)
    rc = np.array([np.median(y[k == b]) if (k == b).sum() >= 5 else np.nan for b in range(1, len(XB))])
    g = (x > 0) & (y > 0)
    bexp = np.polyfit(np.log(x[g]), np.log(y[g]), 1)[0] if g.sum() > 30 else np.nan
    ev = [q[p + LAG] / qo[p] for p in peaks if p + LAG[0] >= 0 and p + LAG[-1] < len(q)]
    event = np.nanmean(ev, axis=0) if ev else np.full(len(LAG), np.nan)
    s = pd.Series(q, index=DATES)
    reg = s.groupby(s.index.month).mean().reindex(range(1, 13)).values
    wy = s.copy(); wy.index = wy.index + pd.DateOffset(months=3)
    hfd = [np.searchsorted(y_.cumsum().values, 0.5 * y_.sum())
           for _, y_ in wy.groupby(wy.index.year) if y_.notna().sum() > 300 and y_.sum() > 0]
    return fdc, np.r_[rc, np.nan], bexp, event, reg, (np.mean(hfd) if hfd else np.nan)


def peaks_of(qo):
    thr = np.nanpercentile(qo, 95)
    cand = [t for t in range(1, len(qo) - 1)
            if qo[t] >= thr and qo[t] >= np.nanmax(qo[max(0, t - 5):t + 6])]
    out = []
    for t in cand:
        if not out or t - out[-1] >= 10:
            out.append(t)
    return out


def plain(ax, which):
    """Readable tick labels on a log axis (0.01, 0.1, 1, 10 ...)."""
    lo, hi = getattr(ax, f"get_{which}lim")()
    t = [v for v in [1e-4, 3e-4, 1e-3, 3e-3, 0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30] if lo <= v <= hi]
    a = getattr(ax, f"{which}axis")
    a.set_major_locator(FixedLocator(t)); a.set_minor_locator(NullLocator())
    a.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))


def band(ax, x, M, name, lw=2.8, fill=True):
    """Median over basins (thick line) and interquartile range over basins (shaded, outlined)."""
    md, lo, hi = (np.nanpercentile(M, q, axis=0) for q in (50, 25, 75))
    z = 6 if name == "USGS" else 3
    if fill:
        ax.fill_between(x, lo, hi, color=COLOR[name], alpha=0.16, lw=0, zorder=1)
        for e in (lo, hi):
            ax.plot(x, e, color=COLOR[name], ls=STYLE.get(name, "-"), lw=0.8, alpha=0.7, zorder=2)
    ax.plot(x, md, color=COLOR[name], ls=STYLE.get(name, "-"), lw=lw, label=LABEL[name], zorder=z)


def grid(ax):
    ax.grid(True, which="major", color="0.88", lw=0.7)
    ax.set_axisbelow(True)


def basin_series(R):
    """Yield (gauge, observed mean, {series: daily flow}) for every usable basin, in fixed order."""
    t0 = time.time()
    obs = to_daily(f"{R}/usgs_obs_gauges.nc", False)
    nwm = to_daily(f"{R}/nwm_gauges.nc", False)
    sims = {}
    for m, s in SCEN.items():
        sims[m] = to_daily(f"{R}/troute_{s}_gauges.nc", True)
        print(f"  read {m} ({time.time() - t0:.0f} s)")
    gauges = sorted(set(obs.columns) & set(nwm.columns)
                    .intersection(*[set(d.columns) for d in sims.values()]))
    for g in gauges:
        qo = obs[g].values
        mu = np.nanmean(qo)
        if not np.isfinite(mu) or mu <= 0 or np.isfinite(qo).sum() < 365:
            continue
        series = {"USGS": qo, "NWM v3.0": nwm[g].values.copy(),
                  **{m: sims[m][g].values for m in SCEN}}
        if not np.nanmax(series["NWM v3.0"]) > 0:              # NWM missing / all zero
            series["NWM v3.0"][:] = np.nan
        yield g, mu, series


def rise_curves(q):
    """Rising limb: duration curve of daily rises dQ > 0 and Richards-Baker flashiness index."""
    dq = np.diff(q)
    up = dq[np.isfinite(dq) & (dq > 0)]
    rise = np.quantile(up, 1 - P) if up.size > 30 else np.full(len(P), np.nan)
    ok = np.isfinite(q[1:]) & np.isfinite(dq)
    rb = np.abs(dq[ok]).sum() / q[1:][ok].sum() if ok.sum() > 365 else np.nan
    return rise, rb


def compute(R, cache):
    t0 = time.time()
    print("computing per-basin curves (one time only) ...")
    C = {f"{k}_{n}": [] for k in ("fdc", "rec", "b", "ev", "reg", "hfd", "rise", "rb") for n in SERIES}
    kept = []
    for g, mu, series in basin_series(R):
        qo = series["USGS"]
        pk = peaks_of(qo)
        for n, q in series.items():
            good = np.isfinite(q).sum() > 365
            out = (curves(q / mu, qo / mu, pk) if good
                   else (np.full(len(P), np.nan), np.full(len(XB), np.nan), np.nan,
                         np.full(len(LAG), np.nan), np.full(12, np.nan), np.nan))
            out += rise_curves(q / mu) if good else (np.full(len(P), np.nan), np.nan)
            for k, v in zip(("fdc", "rec", "b", "ev", "reg", "hfd", "rise", "rb"), out):
                C[f"{k}_{n}"].append(v)
        kept.append(g)
    C = {k: np.array(v, float) for k, v in C.items()}
    C["gauges"] = np.array(kept)
    os.makedirs(os.path.dirname(os.path.abspath(cache)), exist_ok=True)
    np.savez(cache, **C)
    print(f"saved cache {cache}: {len(kept)} basins ({time.time() - t0:.0f} s)")
    return C


def add_rise(C, R, cache):
    """Add only the rising-limb curves to an existing cache (same basins, same order)."""
    t0 = time.time()
    print("adding rising-limb curves to the cache (one time only) ...")
    new = {f"{k}_{n}": [] for k in ("rise", "rb") for n in SERIES}
    kept = []
    for g, mu, series in basin_series(R):
        for n, q in series.items():
            r, rb = rise_curves(q / mu) if np.isfinite(q).sum() > 365 else (np.full(len(P), np.nan), np.nan)
            new[f"rise_{n}"].append(r); new[f"rb_{n}"].append(rb)
        kept.append(g)
    if len(kept) != len(C["fdc_USGS"]):
        raise SystemExit(f"cache has {len(C['fdc_USGS'])} basins, results give {len(kept)}: run with --recompute")
    C.update({k: np.array(v, float) for k, v in new.items()})
    C["gauges"] = np.array(kept)
    np.savez(cache, **C)
    print(f"updated cache {cache} ({time.time() - t0:.0f} s)")
    return C


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="/bighome/hdagne1/NeuralNGEN/results")
    p.add_argument("--out", default="fig_curves.png")
    p.add_argument("--cache", default="/bighome/hdagne1/NeuralNGEN/Figures/fig_curves_cache.npz")
    p.add_argument("--recompute", action="store_true")
    a = p.parse_args()

    if os.path.exists(a.cache) and not a.recompute:
        C = dict(np.load(a.cache))
        if "rise_USGS" not in C:
            C = add_rise(C, a.results, a.cache)
        else:
            print(f"plotting from cache {a.cache} (no computation)")
    else:
        C = compute(a.results, a.cache)
    plot(C, a.out)


def fdc_bias(C, n):
    """Median % bias of the FDC segments (Yilmaz et al., 2008): high-flow volume (exceedance <= 2%),
    mid-segment slope (20-70%) and low-flow volume (>= 70%)."""
    o, m = C["fdc_USGS"], C[f"fdc_{n}"]
    hi, lo = P <= 0.02, P >= 0.70
    i20, i70 = np.argmin(abs(P - 0.2)), np.argmin(abs(P - 0.7))
    slope = lambda f: (np.log(np.maximum(f[:, i20], 1e-6)) - np.log(np.maximum(f[:, i70], 1e-6))) / 0.5
    vol = lambda sel: 100 * (m[:, sel].sum(1) - o[:, sel].sum(1)) / o[:, sel].sum(1)
    return [np.nanmedian(vol(hi)), np.nanmedian(100 * (slope(m) - slope(o)) / slope(o)),
            np.nanmedian(vol(lo))]


def peak_errors(C, models):
    """Per basin, from the composite event (Q / observed peak): peak of each model within -2..+5 d
    of the observed peak -> magnitude bias (%) and delay (d); median over basins."""
    w = (LAG >= -2) & (LAG <= 5)
    bias, delay = [], []
    for n in models:
        E = C[f"ev_{n}"][:, w]
        ok = np.isfinite(E).all(1)
        bias.append(np.nanmedian(100 * (E[ok].max(1) - 1)))
        delay.append(np.nanmedian(LAG[w][np.argmax(E[ok], 1)]))
    return bias, delay


def value_labels(ins, x, vals, fmt, fontsize=10):
    """Write each bar's value just beyond the end of the bar."""
    vals = np.asarray(vals, float)
    span = np.nanmax(np.abs(vals)) if np.any(np.isfinite(vals)) else 1.0
    for xi, v in zip(x, vals):
        if np.isfinite(v):
            ins.text(xi, v + (0.04 * span if v >= 0 else -0.04 * span), format(v, fmt),
                     ha="center", va="bottom" if v >= 0 else "top", fontsize=fontsize, rotation=90)
    lo, hi = ins.get_ylim()
    ins.set_ylim(lo - 0.55 * span * (lo < 0), hi + 0.55 * span)


def bars(ins, names, vals, ylabel, ref=None, fmt=".2f"):
    """Simple bar inset: one bar per series with its value, zero line, optional observed reference line."""
    x = np.arange(len(names))
    ins.bar(x, vals, width=0.7, color=[COLOR[n] for n in names], edgecolor="k", lw=0.5)
    # ins.axhline(0, color="k", lw=0.8)
    # if ref is not None:
    #     ins.axhline(ref, color="k", ls="--", lw=1.2)
    value_labels(ins, x, vals, fmt, fontsize=14)
    ins.set_xticks([])
    ins.set_ylabel(ylabel, fontsize=12); ins.tick_params(axis="y", labelsize=11)


def plot(C, out):
    nb = len(C["fdc_USGS"])
    plt.rcParams.update({"font.family": "serif",
                         "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "STIXGeneral",
                                        "DejaVu Serif"], "mathtext.fontset": "stix",
                         "font.size": 14, "axes.labelsize": 15.5, "xtick.labelsize": 14,
                         "ytick.labelsize": 14, "legend.fontsize": 14, "axes.linewidth": 1.1,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "legend.frameon": False})

    fig, ax = plt.subplots(2, 2, figsize=(20, 10))

    fig.subplots_adjust(hspace=0.30, wspace=0.25)
    ax = ax.ravel()
    tag = lambda x, s: x.text(-0.11, 1.02, f"({s})", transform=x.transAxes, fontsize=16,
                              fontweight="bold", va="bottom")
    models = SERIES[1:]

    # (a) flow duration curve; inset: segment biases as grouped bars
    for n in SERIES:
        band(ax[0], 100 * P, C[f"fdc_{n}"], n)
    top = 1.5 * np.nanmax(np.nanmedian(C["fdc_USGS"], 0))
    ax[0].set_yscale("log"); ax[0].set_xlim(0, 100); ax[0].set_ylim(1e-3, top)
    plain(ax[0], "y")
    ax[0].set_xlabel("Exceedance probability (%)"); ax[0].set_ylabel("Q / mean observed Q")
    ins = ax[0].inset_axes([0.19, 0.18, 0.46, 0.30])
    seg = ["High flows", "Mid slope", "Low flows"]
    w = 0.8 / len(models)
    for j, n in enumerate(models):
        xb = np.arange(3) + (j - (len(models) - 1) / 2) * w
        vb = fdc_bias(C, n)
        ins.bar(xb, vb, width=w, color=COLOR[n], edgecolor="k", lw=0.4)
        for xi, v in zip(xb, vb):
            if np.isfinite(v):
                ins.text(xi, v + (3 if v >= 0 else -3), f"{v:.0f}", ha="center",
                         va="bottom" if v >= 0 else "top", fontsize=12, rotation=90)
    ins.axhline(0, color="k", lw=0.8)
    lo_, hi_ = ins.get_ylim(); ins.set_ylim(lo_ - 45, hi_ + 45)
    ins.set_xticks(range(3))
    ins.set_xticklabels(seg, fontsize=11, rotation=35, ha="right", rotation_mode="anchor")
    # ins.set_title("FDC segment bias", fontsize=12)
    ins.set_ylabel("Median bias (%)", fontsize=12); ins.tick_params(axis="y", labelsize=11)
    grid(ax[0]); tag(ax[0], "a")

    # (b) recession curve; inset: median recession exponent b
    xc = np.sqrt(XB[:-1] * XB[1:])
    for n in SERIES:
        band(ax[1], xc, C[f"rec_{n}"][:, :-1], n)
    ax[1].set_xscale("log"); ax[1].set_yscale("log"); plain(ax[1], "x"); plain(ax[1], "y")
    ax[1].set_xlabel("Q / mean observed Q"); ax[1].set_ylabel("−dQ/dt / mean observed Q (d$^{-1}$)")
    ins = ax[1].inset_axes([0.67, 0.12, 0.31, 0.36])
    bars(ins, models, [np.nanmedian(C[f"b_{n}"]) for n in models], "Recession exponent $b$",
         ref=np.nanmedian(C["b_USGS"]), fmt=".2f")
    grid(ax[1]); tag(ax[1], "b")

    # (c) rising limb: duration curve of daily rises; inset: flashiness index
    for n in SERIES:
        band(ax[2], 100 * P, C[f"rise_{n}"], n)
    md = np.array([np.nanmedian(C[f"rise_{n}"], 0) for n in SERIES])
    ax[2].set_yscale("log"); ax[2].set_xlim(0, 100)
    lo, hi = max(np.nanmin(md[:, P <= 0.95]) / 2, 1e-4), 1.5 * np.nanmax(md)
    ax[2].set_ylim(lo, hi * (hi / lo) ** (0.45 / 0.55))      # top 45% kept free for the inset
    plain(ax[2], "y")
    ax[2].yaxis.set_major_locator(FixedLocator([v for v in ax[2].get_yticks() if v >= lo]))
    ax[2].set_xlabel("Exceedance probability of daily rise (%)")
    ax[2].set_ylabel(r"Daily rise $\Delta Q$ / mean observed Q")
    ax[2].set_ylim(0.0, 10)
    # ins = ax[2].inset_axes([0.60, 0.66, 0.38, 0.32])
    ins = ax[2].inset_axes([0.15, 0.08, 0.38, 0.36])
    bars(ins, models, [np.nanmedian(C[f"rb_{n}"]) for n in models], "Flashiness index",
         ref=np.nanmedian(C["rb_USGS"]), fmt=".2f")
    grid(ax[2]); tag(ax[2], "c")

    # (d) seasonal regime; inset: median half-flow date shift
    m = np.arange(1, 13)
    for n in SERIES:
        band(ax[3], m, C[f"reg_{n}"], n)
    ax[3].set_xticks(m); ax[3].set_xticklabels(list("JFMAMJJASOND"))
    ax[3].set_xlabel("Month"); ax[3].set_ylabel("Monthly Q / mean observed Q")
    ax[3].set_ylim(0, 1.6 * ax[3].get_ylim()[1])
    # ins = ax[3].inset_axes([0.62, 0.66, 0.35, 0.30])
    ins = ax[3].inset_axes([0.62, 0.62, 0.35, 0.34])      # (d)
    bars(ins, models, [np.nanmedian(C[f"hfd_{n}"] - C["hfd_USGS"]) for n in models],
         "Half-flow date\nshift (d)", fmt=".0f")
    grid(ax[3]); tag(ax[3], "d")

    h = [plt.Line2D([], [], color=COLOR[n], ls=STYLE.get(n, "-"), lw=3, label=LABEL[n])
         for n in SERIES]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 0.92), ncol=6, fontsize=15)
    fig.savefig(out, dpi=400, bbox_inches="tight")
    print(f"saved {out}: {nb} basins")
    print("median recession exponent b:", {n: round(float(np.nanmedian(C[f'b_{n}'])), 2) for n in SERIES})
    print("median half-flow date shift (d):",
          {n: round(float(np.nanmedian(C[f'hfd_{n}'] - C['hfd_USGS'])), 1) for n in models})
    print("median flashiness index:", {n: round(float(np.nanmedian(C[f'rb_{n}'])), 3) for n in SERIES})
    print("median FDC bias % [high vol, mid slope, low vol]:",
          {n: [round(float(v), 1) for v in fdc_bias(C, n)] for n in models})


if __name__ == "__main__":
    main()


















# """Figure - Hydrologic behaviour of routed NextGen streamflow across all basins, as signature curves.
# Daily routed flow (MSE, CRPS-Q, CRPS-dQ, CRPS-Q+dQ), NWM v3.0 and USGS, 2018-2023. Each curve is
# the median over basins (band: interquartile range); flows are divided by each basin's observed mean.
#   (a) Flow duration curve            inset: FDC bias in high-flow volume, mid-segment slope and
#                                             low-flow volume (Yilmaz et al., 2008), median %
#   (b) Recession curve -dQ/dt vs Q (Brutsaert & Nieber, 1977)
#                                      inset: median recession exponent b
#   (c) Rising limb: duration curve of daily rises dQ > 0 (the quantity scored by CRPS-dQ)
#                                      inset: median Richards-Baker flashiness index
#   (d) Seasonal flow regime           inset: median shift of the half-flow date
# Per-basin curves are computed once and saved to --cache. Every later run only reads the cache
# and plots (seconds). --recompute rebuilds the cache.
# Usage: python NeuralNGEN/scripts/plot_fig_curves.py --out NeuralNGEN/Figures/fig_curves.png
# """
# import argparse, os, time, warnings
# import numpy as np
# import pandas as pd
# import xarray as xr
# import matplotlib.pyplot as plt
# from mpl_toolkits.axes_grid1.inset_locator import inset_axes
# from matplotlib.ticker import FixedLocator, NullLocator, FuncFormatter
# warnings.filterwarnings("ignore", category=RuntimeWarning)

# # Internal keys (also used in the cache file) -- do not change
# SCEN = {"MSE": "mse", "CRPS-Q": "fdc", "CRPS-ΔQ": "rfl", "CRPS-Q+ΔQ": "all"}

# # Display names in the legend: each label names the file its curve is read from
# #   USGS -> usgs_obs_gauges.nc, NWM v3.0 -> nwm_gauges.nc, MSE/CRPS-* -> troute_<mse|fdc|rfl|all>_gauges.nc
# LABEL = {"USGS": "USGS",
#          "CRPS-Q+ΔQ": "NWM v3.0",
#          "CRPS-Q": "MSE",
#          "MSE": r"CRPS-$Q$",
#          "CRPS-ΔQ": r"CRPS-$\Delta Q$",
#          "NWM v3.0": r"CRPS-$Q$+$\Delta Q$"}


# CMAP = plt.get_cmap("gist_rainbow")

# COLOR = {"USGS": "k", "NWM v3.0": "0.45", "MSE": CMAP(0.62), "CRPS-Q": CMAP(0.30),
#          "CRPS-ΔQ": CMAP(0.12), "CRPS-Q+ΔQ": CMAP(0.0)}
# STYLE = {"USGS": "--", "NWM v3.0": "-."}
# SERIES = ["USGS", "NWM v3.0"] + list(SCEN)
# DATES = pd.date_range("2018-01-01", "2023-01-31", freq="D")
# P = np.linspace(0.001, 0.999, 200)                 # exceedance probability
# XB = np.logspace(-2.5, 1.5, 25)                    # recession bins of Q / mean
# LAG = np.arange(-5, 21)                            # days around peak


# def to_daily(path, shift):
#     """All gauges of one results file as a daily table (DATES x gauge), in one vectorised pass."""
#     with xr.open_dataset(path) as ds:
#         da = ds.flow.load()
#     if shift:                                       # 5-min t-route stamps end of interval
#         da = da.assign_coords(time=da.time - np.timedelta64(5, "m"))
#     d = da.resample(time="1D").mean().transpose("time", "gauge").to_pandas()
#     d.columns = d.columns.astype(str)
#     d.index = pd.DatetimeIndex(d.index).normalize()
#     return d.reindex(DATES)


# def curves(q, qo, peaks):
#     """Signature curves of series q (already divided by observed mean); peaks from observations."""
#     ok = np.isfinite(q)
#     fdc = np.quantile(q[ok], 1 - P) if ok.sum() > 365 else np.full(len(P), np.nan)
#     dq = np.diff(q)
#     rec = np.r_[False, (dq[1:] < 0) & (dq[:-1] < 0)]          # 2nd+ consecutive falling day
#     x, y = q[1:][rec], -dq[rec]
#     k = np.digitize(x, XB)
#     rc = np.array([np.median(y[k == b]) if (k == b).sum() >= 5 else np.nan for b in range(1, len(XB))])
#     g = (x > 0) & (y > 0)
#     bexp = np.polyfit(np.log(x[g]), np.log(y[g]), 1)[0] if g.sum() > 30 else np.nan
#     ev = [q[p + LAG] / qo[p] for p in peaks if p + LAG[0] >= 0 and p + LAG[-1] < len(q)]
#     event = np.nanmean(ev, axis=0) if ev else np.full(len(LAG), np.nan)
#     s = pd.Series(q, index=DATES)
#     reg = s.groupby(s.index.month).mean().reindex(range(1, 13)).values
#     wy = s.copy(); wy.index = wy.index + pd.DateOffset(months=3)
#     hfd = [np.searchsorted(y_.cumsum().values, 0.5 * y_.sum())
#            for _, y_ in wy.groupby(wy.index.year) if y_.notna().sum() > 300 and y_.sum() > 0]
#     return fdc, np.r_[rc, np.nan], bexp, event, reg, (np.mean(hfd) if hfd else np.nan)


# def peaks_of(qo):
#     thr = np.nanpercentile(qo, 95)
#     cand = [t for t in range(1, len(qo) - 1)
#             if qo[t] >= thr and qo[t] >= np.nanmax(qo[max(0, t - 5):t + 6])]
#     out = []
#     for t in cand:
#         if not out or t - out[-1] >= 10:
#             out.append(t)
#     return out


# def plain(ax, which):
#     """Readable tick labels on a log axis (0.01, 0.1, 1, 10 ...)."""
#     lo, hi = getattr(ax, f"get_{which}lim")()
#     t = [v for v in [1e-4, 3e-4, 1e-3, 3e-3, 0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30] if lo <= v <= hi]
#     a = getattr(ax, f"{which}axis")
#     a.set_major_locator(FixedLocator(t)); a.set_minor_locator(NullLocator())
#     a.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))


# def band(ax, x, M, name, lw=2.8, fill=True):
#     """Median over basins (thick line) and interquartile range over basins (shaded, outlined)."""
#     md, lo, hi = (np.nanpercentile(M, q, axis=0) for q in (50, 25, 75))
#     z = 6 if name == "USGS" else 3
#     if fill:
#         ax.fill_between(x, lo, hi, color=COLOR[name], alpha=0.16, lw=0, zorder=1)
#         for e in (lo, hi):
#             ax.plot(x, e, color=COLOR[name], ls=STYLE.get(name, "-"), lw=0.8, alpha=0.7, zorder=2)
#     ax.plot(x, md, color=COLOR[name], ls=STYLE.get(name, "-"), lw=lw, label=LABEL[name], zorder=z)


# def grid(ax):
#     ax.grid(True, which="major", color="0.88", lw=0.7)
#     ax.set_axisbelow(True)


# def basin_series(R):
#     """Yield (gauge, observed mean, {series: daily flow}) for every usable basin, in fixed order."""
#     t0 = time.time()
#     obs = to_daily(f"{R}/usgs_obs_gauges.nc", False)
#     nwm = to_daily(f"{R}/nwm_gauges.nc", False)
#     sims = {}
#     for m, s in SCEN.items():
#         sims[m] = to_daily(f"{R}/troute_{s}_gauges.nc", True)
#         print(f"  read {m} ({time.time() - t0:.0f} s)")
#     gauges = sorted(set(obs.columns) & set(nwm.columns)
#                     .intersection(*[set(d.columns) for d in sims.values()]))
#     for g in gauges:
#         qo = obs[g].values
#         mu = np.nanmean(qo)
#         if not np.isfinite(mu) or mu <= 0 or np.isfinite(qo).sum() < 365:
#             continue
#         series = {"USGS": qo, "NWM v3.0": nwm[g].values.copy(),
#                   **{m: sims[m][g].values for m in SCEN}}
#         if not np.nanmax(series["NWM v3.0"]) > 0:              # NWM missing / all zero
#             series["NWM v3.0"][:] = np.nan
#         yield g, mu, series


# def rise_curves(q):
#     """Rising limb: duration curve of daily rises dQ > 0 and Richards-Baker flashiness index."""
#     dq = np.diff(q)
#     up = dq[np.isfinite(dq) & (dq > 0)]
#     rise = np.quantile(up, 1 - P) if up.size > 30 else np.full(len(P), np.nan)
#     ok = np.isfinite(q[1:]) & np.isfinite(dq)
#     rb = np.abs(dq[ok]).sum() / q[1:][ok].sum() if ok.sum() > 365 else np.nan
#     return rise, rb


# def compute(R, cache):
#     t0 = time.time()
#     print("computing per-basin curves (one time only) ...")
#     C = {f"{k}_{n}": [] for k in ("fdc", "rec", "b", "ev", "reg", "hfd", "rise", "rb") for n in SERIES}
#     kept = []
#     for g, mu, series in basin_series(R):
#         qo = series["USGS"]
#         pk = peaks_of(qo)
#         for n, q in series.items():
#             good = np.isfinite(q).sum() > 365
#             out = (curves(q / mu, qo / mu, pk) if good
#                    else (np.full(len(P), np.nan), np.full(len(XB), np.nan), np.nan,
#                          np.full(len(LAG), np.nan), np.full(12, np.nan), np.nan))
#             out += rise_curves(q / mu) if good else (np.full(len(P), np.nan), np.nan)
#             for k, v in zip(("fdc", "rec", "b", "ev", "reg", "hfd", "rise", "rb"), out):
#                 C[f"{k}_{n}"].append(v)
#         kept.append(g)
#     C = {k: np.array(v, float) for k, v in C.items()}
#     C["gauges"] = np.array(kept)
#     os.makedirs(os.path.dirname(os.path.abspath(cache)), exist_ok=True)
#     np.savez(cache, **C)
#     print(f"saved cache {cache}: {len(kept)} basins ({time.time() - t0:.0f} s)")
#     return C


# def add_rise(C, R, cache):
#     """Add only the rising-limb curves to an existing cache (same basins, same order)."""
#     t0 = time.time()
#     print("adding rising-limb curves to the cache (one time only) ...")
#     new = {f"{k}_{n}": [] for k in ("rise", "rb") for n in SERIES}
#     kept = []
#     for g, mu, series in basin_series(R):
#         for n, q in series.items():
#             r, rb = rise_curves(q / mu) if np.isfinite(q).sum() > 365 else (np.full(len(P), np.nan), np.nan)
#             new[f"rise_{n}"].append(r); new[f"rb_{n}"].append(rb)
#         kept.append(g)
#     if len(kept) != len(C["fdc_USGS"]):
#         raise SystemExit(f"cache has {len(C['fdc_USGS'])} basins, results give {len(kept)}: run with --recompute")
#     C.update({k: np.array(v, float) for k, v in new.items()})
#     C["gauges"] = np.array(kept)
#     np.savez(cache, **C)
#     print(f"updated cache {cache} ({time.time() - t0:.0f} s)")
#     return C


# def main():
#     p = argparse.ArgumentParser()
#     p.add_argument("--results", default="/bighome/hdagne1/NeuralNGEN/results")
#     p.add_argument("--out", default="fig_curves.png")
#     p.add_argument("--cache", default="/bighome/hdagne1/NeuralNGEN/Figures/fig_curves_cache.npz")
#     p.add_argument("--recompute", action="store_true")
#     a = p.parse_args()

#     if os.path.exists(a.cache) and not a.recompute:
#         C = dict(np.load(a.cache))
#         if "rise_USGS" not in C:
#             C = add_rise(C, a.results, a.cache)
#         else:
#             print(f"plotting from cache {a.cache} (no computation)")
#     else:
#         C = compute(a.results, a.cache)
#     plot(C, a.out)


# def fdc_bias(C, n):
#     """Median % bias of the FDC segments (Yilmaz et al., 2008): high-flow volume (exceedance <= 2%),
#     mid-segment slope (20-70%) and low-flow volume (>= 70%)."""
#     o, m = C["fdc_USGS"], C[f"fdc_{n}"]
#     hi, lo = P <= 0.02, P >= 0.70
#     i20, i70 = np.argmin(abs(P - 0.2)), np.argmin(abs(P - 0.7))
#     slope = lambda f: (np.log(np.maximum(f[:, i20], 1e-6)) - np.log(np.maximum(f[:, i70], 1e-6))) / 0.5
#     vol = lambda sel: 100 * (m[:, sel].sum(1) - o[:, sel].sum(1)) / o[:, sel].sum(1)
#     return [np.nanmedian(vol(hi)), np.nanmedian(100 * (slope(m) - slope(o)) / slope(o)),
#             np.nanmedian(vol(lo))]


# def peak_errors(C, models):
#     """Per basin, from the composite event (Q / observed peak): peak of each model within -2..+5 d
#     of the observed peak -> magnitude bias (%) and delay (d); median over basins."""
#     w = (LAG >= -2) & (LAG <= 5)
#     bias, delay = [], []
#     for n in models:
#         E = C[f"ev_{n}"][:, w]
#         ok = np.isfinite(E).all(1)
#         bias.append(np.nanmedian(100 * (E[ok].max(1) - 1)))
#         delay.append(np.nanmedian(LAG[w][np.argmax(E[ok], 1)]))
#     return bias, delay


# def value_labels(ins, x, vals, fmt, fontsize=10):
#     """Write each bar's value just beyond the end of the bar."""
#     vals = np.asarray(vals, float)
#     span = np.nanmax(np.abs(vals)) if np.any(np.isfinite(vals)) else 1.0
#     for xi, v in zip(x, vals):
#         if np.isfinite(v):
#             ins.text(xi, v + (0.04 * span if v >= 0 else -0.04 * span), format(v, fmt),
#                      ha="center", va="bottom" if v >= 0 else "top", fontsize=fontsize, rotation=90)
#     lo, hi = ins.get_ylim()
#     ins.set_ylim(lo - 0.55 * span * (lo < 0), hi + 0.55 * span)


# def bars(ins, names, vals, ylabel, ref=None, fmt=".2f"):
#     """Simple bar inset: one bar per series with its value, zero line, optional observed reference line."""
#     x = np.arange(len(names))
#     ins.bar(x, vals, width=0.7, color=[COLOR[n] for n in names], edgecolor="k", lw=0.5)
#     # ins.axhline(0, color="k", lw=0.8)
#     # if ref is not None:
#     #     ins.axhline(ref, color="k", ls="--", lw=1.2)
#     value_labels(ins, x, vals, fmt, fontsize=14)
#     ins.set_xticks([])
#     ins.set_ylabel(ylabel, fontsize=12); ins.tick_params(axis="y", labelsize=11)


# def plot(C, out):
#     nb = len(C["fdc_USGS"])
#     plt.rcParams.update({"font.family": "serif",
#                          "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "STIXGeneral",
#                                         "DejaVu Serif"], "mathtext.fontset": "stix",
#                          "font.size": 14, "axes.labelsize": 15.5, "xtick.labelsize": 14,
#                          "ytick.labelsize": 14, "legend.fontsize": 14, "axes.linewidth": 1.1,
#                          "axes.spines.top": False, "axes.spines.right": False,
#                          "legend.frameon": False})

#     fig, ax = plt.subplots(2, 2, figsize=(20, 10))

#     fig.subplots_adjust(hspace=0.30, wspace=0.25)
#     ax = ax.ravel()
#     tag = lambda x, s: x.text(-0.11, 1.02, f"({s})", transform=x.transAxes, fontsize=16,
#                               fontweight="bold", va="bottom")
#     models = SERIES[1:]

#     # (a) flow duration curve; inset: segment biases as grouped bars
#     for n in SERIES:
#         band(ax[0], 100 * P, C[f"fdc_{n}"], n)
#     top = 1.5 * np.nanmax(np.nanmedian(C["fdc_USGS"], 0))
#     ax[0].set_yscale("log"); ax[0].set_xlim(0, 100); ax[0].set_ylim(1e-3, top)
#     plain(ax[0], "y")
#     ax[0].set_xlabel("Exceedance probability (%)"); ax[0].set_ylabel("Q / mean observed Q")
#     ins = ax[0].inset_axes([0.19, 0.18, 0.46, 0.30])
#     seg = ["High flows", "Mid slope", "Low flows"]
#     w = 0.8 / len(models)
#     for j, n in enumerate(models):
#         xb = np.arange(3) + (j - (len(models) - 1) / 2) * w
#         vb = fdc_bias(C, n)
#         ins.bar(xb, vb, width=w, color=COLOR[n], edgecolor="k", lw=0.4)
#         for xi, v in zip(xb, vb):
#             if np.isfinite(v):
#                 ins.text(xi, v + (3 if v >= 0 else -3), f"{v:.0f}", ha="center",
#                          va="bottom" if v >= 0 else "top", fontsize=12, rotation=90)
#     ins.axhline(0, color="k", lw=0.8)
#     lo_, hi_ = ins.get_ylim(); ins.set_ylim(lo_ - 45, hi_ + 45)
#     ins.set_xticks(range(3))
#     ins.set_xticklabels(seg, fontsize=11, rotation=35, ha="right", rotation_mode="anchor")
#     # ins.set_title("FDC segment bias", fontsize=12)
#     ins.set_ylabel("Median bias (%)", fontsize=12); ins.tick_params(axis="y", labelsize=11)
#     grid(ax[0]); tag(ax[0], "a")

#     # (b) recession curve; inset: median recession exponent b
#     xc = np.sqrt(XB[:-1] * XB[1:])
#     for n in SERIES:
#         band(ax[1], xc, C[f"rec_{n}"][:, :-1], n)
#     ax[1].set_xscale("log"); ax[1].set_yscale("log"); plain(ax[1], "x"); plain(ax[1], "y")
#     ax[1].set_xlabel("Q / mean observed Q"); ax[1].set_ylabel("−dQ/dt / mean observed Q (d$^{-1}$)")
#     ins = ax[1].inset_axes([0.67, 0.12, 0.31, 0.36])
#     bars(ins, models, [np.nanmedian(C[f"b_{n}"]) for n in models], "Recession exponent $b$",
#          ref=np.nanmedian(C["b_USGS"]), fmt=".2f")
#     grid(ax[1]); tag(ax[1], "b")

#     # (c) rising limb: duration curve of daily rises; inset: flashiness index
#     for n in SERIES:
#         band(ax[2], 100 * P, C[f"rise_{n}"], n)
#     md = np.array([np.nanmedian(C[f"rise_{n}"], 0) for n in SERIES])
#     ax[2].set_yscale("log"); ax[2].set_xlim(0, 100)
#     lo, hi = max(np.nanmin(md[:, P <= 0.95]) / 2, 1e-4), 1.5 * np.nanmax(md)
#     ax[2].set_ylim(lo, hi * (hi / lo) ** (0.45 / 0.55))      # top 45% kept free for the inset
#     plain(ax[2], "y")
#     ax[2].yaxis.set_major_locator(FixedLocator([v for v in ax[2].get_yticks() if v >= lo]))
#     ax[2].set_xlabel("Exceedance probability of daily rise (%)")
#     ax[2].set_ylabel(r"Daily rise $\Delta Q$ / mean observed Q")
#     ax[2].set_ylim(0.0, 10)
#     # ins = ax[2].inset_axes([0.60, 0.66, 0.38, 0.32])
#     ins = ax[2].inset_axes([0.15, 0.08, 0.38, 0.36])
#     bars(ins, models, [np.nanmedian(C[f"rb_{n}"]) for n in models], "Flashiness index",
#          ref=np.nanmedian(C["rb_USGS"]), fmt=".2f")
#     grid(ax[2]); tag(ax[2], "c")

#     # (d) seasonal regime; inset: median half-flow date shift
#     m = np.arange(1, 13)
#     for n in SERIES:
#         band(ax[3], m, C[f"reg_{n}"], n)
#     ax[3].set_xticks(m); ax[3].set_xticklabels(list("JFMAMJJASOND"))
#     ax[3].set_xlabel("Month"); ax[3].set_ylabel("Monthly Q / mean observed Q")
#     ax[3].set_ylim(0, 1.6 * ax[3].get_ylim()[1])
#     # ins = ax[3].inset_axes([0.62, 0.66, 0.35, 0.30])
#     ins = ax[3].inset_axes([0.62, 0.62, 0.35, 0.34])      # (d)
#     bars(ins, models, [np.nanmedian(C[f"hfd_{n}"] - C["hfd_USGS"]) for n in models],
#          "Half-flow date\nshift (d)", fmt=".0f")
#     grid(ax[3]); tag(ax[3], "d")

#     h = [plt.Line2D([], [], color=COLOR[n], ls=STYLE.get(n, "-"), lw=3, label=LABEL[n])
#          for n in SERIES]
#     fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 0.92), ncol=6, fontsize=15)
#     fig.savefig(out, dpi=400, bbox_inches="tight")
#     print(f"saved {out}: {nb} basins")
#     print("median recession exponent b:", {n: round(float(np.nanmedian(C[f'b_{n}'])), 2) for n in SERIES})
#     print("median half-flow date shift (d):",
#           {n: round(float(np.nanmedian(C[f'hfd_{n}'] - C['hfd_USGS'])), 1) for n in models})
#     print("median flashiness index:", {n: round(float(np.nanmedian(C[f'rb_{n}'])), 3) for n in SERIES})
#     print("median FDC bias % [high vol, mid slope, low vol]:",
#           {n: [round(float(v), 1) for v in fdc_bias(C, n)] for n in models})


# if __name__ == "__main__":
#     main()










# """Figure - Hydrologic behaviour of routed NextGen streamflow across all basins, as signature curves.
# Daily routed flow (MSE, CRPS-Q, CRPS-dQ, CRPS-Q+dQ), NWM v3.0 and USGS, 2018-2023. Each curve is
# the median over basins (band: interquartile range); flows are divided by each basin's observed mean.
#   (a) Flow duration curve            inset: FDC bias in high-flow volume, mid-segment slope and
#                                             low-flow volume (Yilmaz et al., 2008), median %
#   (b) Recession curve -dQ/dt vs Q (Brutsaert & Nieber, 1977)
#                                      inset: median recession exponent b
#   (c) Rising limb: duration curve of daily rises dQ > 0 (the quantity scored by CRPS-dQ)
#                                      inset: median Richards-Baker flashiness index
#   (d) Seasonal flow regime           inset: median shift of the half-flow date
# Per-basin curves are computed once and saved to --cache. Every later run only reads the cache
# and plots (seconds). --recompute rebuilds the cache.
# Usage: python NeuralNGEN/scripts/plot_fig_curves.py --out NeuralNGEN/Figures/fig_curves.png
# """
# import argparse, os, time, warnings
# import numpy as np
# import pandas as pd
# import xarray as xr
# import matplotlib.pyplot as plt
# from mpl_toolkits.axes_grid1.inset_locator import inset_axes
# from matplotlib.ticker import FixedLocator, NullLocator, FuncFormatter
# warnings.filterwarnings("ignore", category=RuntimeWarning)

# SCEN = {"MSE": "mse", "CRPS-Q": "fdc", "CRPS-ΔQ": "rfl", "CRPS-Q+ΔQ": "all"}

# CMAP = plt.get_cmap("gist_rainbow")

# COLOR = {"USGS": "k", "NWM v3.0": "0.45", "MSE": CMAP(0.62), "CRPS-Q": CMAP(0.30),
#          "CRPS-ΔQ": CMAP(0.12), "CRPS-Q+ΔQ": CMAP(0.0)}
# STYLE = {"USGS": "--", "NWM v3.0": "-."}
# SERIES = ["USGS", "NWM v3.0"] + list(SCEN)
# DATES = pd.date_range("2018-01-01", "2023-01-31", freq="D")
# P = np.linspace(0.001, 0.999, 200)                 # exceedance probability
# XB = np.logspace(-2.5, 1.5, 25)                    # recession bins of Q / mean
# LAG = np.arange(-5, 21)                            # days around peak


# def to_daily(path, shift):
#     """All gauges of one results file as a daily table (DATES x gauge), in one vectorised pass."""
#     with xr.open_dataset(path) as ds:
#         da = ds.flow.load()
#     if shift:                                       # 5-min t-route stamps end of interval
#         da = da.assign_coords(time=da.time - np.timedelta64(5, "m"))
#     d = da.resample(time="1D").mean().transpose("time", "gauge").to_pandas()
#     d.columns = d.columns.astype(str)
#     d.index = pd.DatetimeIndex(d.index).normalize()
#     return d.reindex(DATES)


# def curves(q, qo, peaks):
#     """Signature curves of series q (already divided by observed mean); peaks from observations."""
#     ok = np.isfinite(q)
#     fdc = np.quantile(q[ok], 1 - P) if ok.sum() > 365 else np.full(len(P), np.nan)
#     dq = np.diff(q)
#     rec = np.r_[False, (dq[1:] < 0) & (dq[:-1] < 0)]          # 2nd+ consecutive falling day
#     x, y = q[1:][rec], -dq[rec]
#     k = np.digitize(x, XB)
#     rc = np.array([np.median(y[k == b]) if (k == b).sum() >= 5 else np.nan for b in range(1, len(XB))])
#     g = (x > 0) & (y > 0)
#     bexp = np.polyfit(np.log(x[g]), np.log(y[g]), 1)[0] if g.sum() > 30 else np.nan
#     ev = [q[p + LAG] / qo[p] for p in peaks if p + LAG[0] >= 0 and p + LAG[-1] < len(q)]
#     event = np.nanmean(ev, axis=0) if ev else np.full(len(LAG), np.nan)
#     s = pd.Series(q, index=DATES)
#     reg = s.groupby(s.index.month).mean().reindex(range(1, 13)).values
#     wy = s.copy(); wy.index = wy.index + pd.DateOffset(months=3)
#     hfd = [np.searchsorted(y_.cumsum().values, 0.5 * y_.sum())
#            for _, y_ in wy.groupby(wy.index.year) if y_.notna().sum() > 300 and y_.sum() > 0]
#     return fdc, np.r_[rc, np.nan], bexp, event, reg, (np.mean(hfd) if hfd else np.nan)


# def peaks_of(qo):
#     thr = np.nanpercentile(qo, 95)
#     cand = [t for t in range(1, len(qo) - 1)
#             if qo[t] >= thr and qo[t] >= np.nanmax(qo[max(0, t - 5):t + 6])]
#     out = []
#     for t in cand:
#         if not out or t - out[-1] >= 10:
#             out.append(t)
#     return out


# def plain(ax, which):
#     """Readable tick labels on a log axis (0.01, 0.1, 1, 10 ...)."""
#     lo, hi = getattr(ax, f"get_{which}lim")()
#     t = [v for v in [1e-4, 3e-4, 1e-3, 3e-3, 0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30] if lo <= v <= hi]
#     a = getattr(ax, f"{which}axis")
#     a.set_major_locator(FixedLocator(t)); a.set_minor_locator(NullLocator())
#     a.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))


# def band(ax, x, M, name, lw=2.8, fill=True):
#     """Median over basins (thick line) and interquartile range over basins (shaded, outlined)."""
#     md, lo, hi = (np.nanpercentile(M, q, axis=0) for q in (50, 25, 75))
#     z = 6 if name == "USGS" else 3
#     if fill:
#         ax.fill_between(x, lo, hi, color=COLOR[name], alpha=0.16, lw=0, zorder=1)
#         for e in (lo, hi):
#             ax.plot(x, e, color=COLOR[name], ls=STYLE.get(name, "-"), lw=0.8, alpha=0.7, zorder=2)
#     ax.plot(x, md, color=COLOR[name], ls=STYLE.get(name, "-"), lw=lw, label=name, zorder=z)


# def grid(ax):
#     ax.grid(True, which="major", color="0.88", lw=0.7)
#     ax.set_axisbelow(True)


# def basin_series(R):
#     """Yield (gauge, observed mean, {series: daily flow}) for every usable basin, in fixed order."""
#     t0 = time.time()
#     obs = to_daily(f"{R}/usgs_obs_gauges.nc", False)
#     nwm = to_daily(f"{R}/nwm_gauges.nc", False)
#     sims = {}
#     for m, s in SCEN.items():
#         sims[m] = to_daily(f"{R}/troute_{s}_gauges.nc", True)
#         print(f"  read {m} ({time.time() - t0:.0f} s)")
#     gauges = sorted(set(obs.columns) & set(nwm.columns)
#                     .intersection(*[set(d.columns) for d in sims.values()]))
#     for g in gauges:
#         qo = obs[g].values
#         mu = np.nanmean(qo)
#         if not np.isfinite(mu) or mu <= 0 or np.isfinite(qo).sum() < 365:
#             continue
#         series = {"USGS": qo, "NWM v3.0": nwm[g].values.copy(),
#                   **{m: sims[m][g].values for m in SCEN}}
#         if not np.nanmax(series["NWM v3.0"]) > 0:              # NWM missing / all zero
#             series["NWM v3.0"][:] = np.nan
#         yield g, mu, series


# def rise_curves(q):
#     """Rising limb: duration curve of daily rises dQ > 0 and Richards-Baker flashiness index."""
#     dq = np.diff(q)
#     up = dq[np.isfinite(dq) & (dq > 0)]
#     rise = np.quantile(up, 1 - P) if up.size > 30 else np.full(len(P), np.nan)
#     ok = np.isfinite(q[1:]) & np.isfinite(dq)
#     rb = np.abs(dq[ok]).sum() / q[1:][ok].sum() if ok.sum() > 365 else np.nan
#     return rise, rb


# def compute(R, cache):
#     t0 = time.time()
#     print("computing per-basin curves (one time only) ...")
#     C = {f"{k}_{n}": [] for k in ("fdc", "rec", "b", "ev", "reg", "hfd", "rise", "rb") for n in SERIES}
#     kept = []
#     for g, mu, series in basin_series(R):
#         qo = series["USGS"]
#         pk = peaks_of(qo)
#         for n, q in series.items():
#             good = np.isfinite(q).sum() > 365
#             out = (curves(q / mu, qo / mu, pk) if good
#                    else (np.full(len(P), np.nan), np.full(len(XB), np.nan), np.nan,
#                          np.full(len(LAG), np.nan), np.full(12, np.nan), np.nan))
#             out += rise_curves(q / mu) if good else (np.full(len(P), np.nan), np.nan)
#             for k, v in zip(("fdc", "rec", "b", "ev", "reg", "hfd", "rise", "rb"), out):
#                 C[f"{k}_{n}"].append(v)
#         kept.append(g)
#     C = {k: np.array(v, float) for k, v in C.items()}
#     C["gauges"] = np.array(kept)
#     os.makedirs(os.path.dirname(os.path.abspath(cache)), exist_ok=True)
#     np.savez(cache, **C)
#     print(f"saved cache {cache}: {len(kept)} basins ({time.time() - t0:.0f} s)")
#     return C


# def add_rise(C, R, cache):
#     """Add only the rising-limb curves to an existing cache (same basins, same order)."""
#     t0 = time.time()
#     print("adding rising-limb curves to the cache (one time only) ...")
#     new = {f"{k}_{n}": [] for k in ("rise", "rb") for n in SERIES}
#     kept = []
#     for g, mu, series in basin_series(R):
#         for n, q in series.items():
#             r, rb = rise_curves(q / mu) if np.isfinite(q).sum() > 365 else (np.full(len(P), np.nan), np.nan)
#             new[f"rise_{n}"].append(r); new[f"rb_{n}"].append(rb)
#         kept.append(g)
#     if len(kept) != len(C["fdc_USGS"]):
#         raise SystemExit(f"cache has {len(C['fdc_USGS'])} basins, results give {len(kept)}: run with --recompute")
#     C.update({k: np.array(v, float) for k, v in new.items()})
#     C["gauges"] = np.array(kept)
#     np.savez(cache, **C)
#     print(f"updated cache {cache} ({time.time() - t0:.0f} s)")
#     return C


# def main():
#     p = argparse.ArgumentParser()
#     p.add_argument("--results", default="/bighome/hdagne1/NeuralNGEN/results")
#     p.add_argument("--out", default="fig_curves.png")
#     p.add_argument("--cache", default="/bighome/hdagne1/NeuralNGEN/Figures/fig_curves_cache.npz")
#     p.add_argument("--recompute", action="store_true")
#     a = p.parse_args()

#     if os.path.exists(a.cache) and not a.recompute:
#         C = dict(np.load(a.cache))
#         if "rise_USGS" not in C:
#             C = add_rise(C, a.results, a.cache)
#         else:
#             print(f"plotting from cache {a.cache} (no computation)")
#     else:
#         C = compute(a.results, a.cache)
#     plot(C, a.out)


# def fdc_bias(C, n):
#     """Median % bias of the FDC segments (Yilmaz et al., 2008): high-flow volume (exceedance <= 2%),
#     mid-segment slope (20-70%) and low-flow volume (>= 70%)."""
#     o, m = C["fdc_USGS"], C[f"fdc_{n}"]
#     hi, lo = P <= 0.02, P >= 0.70
#     i20, i70 = np.argmin(abs(P - 0.2)), np.argmin(abs(P - 0.7))
#     slope = lambda f: (np.log(np.maximum(f[:, i20], 1e-6)) - np.log(np.maximum(f[:, i70], 1e-6))) / 0.5
#     vol = lambda sel: 100 * (m[:, sel].sum(1) - o[:, sel].sum(1)) / o[:, sel].sum(1)
#     return [np.nanmedian(vol(hi)), np.nanmedian(100 * (slope(m) - slope(o)) / slope(o)),
#             np.nanmedian(vol(lo))]


# def peak_errors(C, models):
#     """Per basin, from the composite event (Q / observed peak): peak of each model within -2..+5 d
#     of the observed peak -> magnitude bias (%) and delay (d); median over basins."""
#     w = (LAG >= -2) & (LAG <= 5)
#     bias, delay = [], []
#     for n in models:
#         E = C[f"ev_{n}"][:, w]
#         ok = np.isfinite(E).all(1)
#         bias.append(np.nanmedian(100 * (E[ok].max(1) - 1)))
#         delay.append(np.nanmedian(LAG[w][np.argmax(E[ok], 1)]))
#     return bias, delay


# def bars(ins, names, vals, ylabel, ref=None):
#     """Simple bar inset: one bar per series, zero line, optional observed reference line."""
#     x = np.arange(len(names))
#     ins.bar(x, vals, width=0.7, color=[COLOR[n] for n in names], edgecolor="k", lw=0.5)
#     ins.axhline(0, color="k", lw=0.8)
#     if ref is not None:
#         ins.axhline(ref, color="k", ls="--", lw=1.2)
#     ins.set_xticks([])
#     ins.set_ylabel(ylabel, fontsize=12); ins.tick_params(axis="y", labelsize=11)


# def plot(C, out):
#     nb = len(C["fdc_USGS"])
#     plt.rcParams.update({"font.family": "serif",
#                          "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "STIXGeneral",
#                                         "DejaVu Serif"], "mathtext.fontset": "stix",
#                          "font.size": 14, "axes.labelsize": 15.5, "xtick.labelsize": 14,
#                          "ytick.labelsize": 14, "legend.fontsize": 14, "axes.linewidth": 1.1,
#                          "axes.spines.top": False, "axes.spines.right": False,
#                          "legend.frameon": False})
    
#     fig, ax = plt.subplots(2, 2, figsize=(12, 10))

#     fig.subplots_adjust(hspace=0.30, wspace=0.25)
#     ax = ax.ravel()
#     tag = lambda x, s: x.text(-0.11, 1.02, f"({s})", transform=x.transAxes, fontsize=16,
#                               fontweight="bold", va="bottom")
#     models = SERIES[1:]

#     # (a) flow duration curve; inset: segment biases as grouped bars
#     for n in SERIES:
#         band(ax[0], 100 * P, C[f"fdc_{n}"], n)
#     top = 1.5 * np.nanmax(np.nanmedian(C["fdc_USGS"], 0))
#     ax[0].set_yscale("log"); ax[0].set_xlim(0, 100); ax[0].set_ylim(1e-3, top)
#     plain(ax[0], "y")
#     ax[0].set_xlabel("Exceedance probability (%)"); ax[0].set_ylabel("Q / mean observed Q")
#     ins = ax[0].inset_axes([0.19, 0.18, 0.46, 0.30])
#     seg = ["High flows", "Mid slope", "Low flows"]
#     w = 0.8 / len(models)
#     for j, n in enumerate(models):
#         ins.bar(np.arange(3) + (j - (len(models) - 1) / 2) * w, fdc_bias(C, n), width=w,
#                 color=COLOR[n], edgecolor="k", lw=0.4)
#     ins.axhline(0, color="k", lw=0.8)
#     ins.set_xticks(range(3))
#     ins.set_xticklabels(seg, fontsize=11, rotation=35, ha="right", rotation_mode="anchor")
#     # ins.set_title("FDC segment bias", fontsize=12)
#     ins.set_ylabel("Median bias (%)", fontsize=12); ins.tick_params(axis="y", labelsize=11)
#     grid(ax[0]); tag(ax[0], "a")

#     # (b) recession curve; inset: median recession exponent b
#     xc = np.sqrt(XB[:-1] * XB[1:])
#     for n in SERIES:
#         band(ax[1], xc, C[f"rec_{n}"][:, :-1], n)
#     ax[1].set_xscale("log"); ax[1].set_yscale("log"); plain(ax[1], "x"); plain(ax[1], "y")
#     ax[1].set_xlabel("Q / mean observed Q"); ax[1].set_ylabel("−dQ/dt / mean observed Q (d$^{-1}$)")
#     ins = ax[1].inset_axes([0.67, 0.12, 0.31, 0.36]) 
#     bars(ins, models, [np.nanmedian(C[f"b_{n}"]) for n in models], "Recession exponent $b$",
#          ref=np.nanmedian(C["b_USGS"]))
#     grid(ax[1]); tag(ax[1], "b")

#     # (c) rising limb: duration curve of daily rises; inset: flashiness index
#     for n in SERIES:
#         band(ax[2], 100 * P, C[f"rise_{n}"], n)
#     md = np.array([np.nanmedian(C[f"rise_{n}"], 0) for n in SERIES])
#     ax[2].set_yscale("log"); ax[2].set_xlim(0, 100)
#     lo, hi = max(np.nanmin(md[:, P <= 0.95]) / 2, 1e-4), 1.5 * np.nanmax(md)
#     ax[2].set_ylim(lo, hi * (hi / lo) ** (0.45 / 0.55))      # top 45% kept free for the inset
#     plain(ax[2], "y")
#     ax[2].yaxis.set_major_locator(FixedLocator([v for v in ax[2].get_yticks() if v >= lo]))
#     ax[2].set_xlabel("Exceedance probability of daily rise (%)")
#     ax[2].set_ylabel("Daily rise ΔQ / mean observed Q")
#     ax[2].set_ylim(0.0, 10)
#     # ins = ax[2].inset_axes([0.60, 0.66, 0.38, 0.32])
#     ins = ax[2].inset_axes([0.15, 0.08, 0.38, 0.36]) 
#     bars(ins, models, [np.nanmedian(C[f"rb_{n}"]) for n in models], "Flashiness index",
#          ref=np.nanmedian(C["rb_USGS"]))
#     grid(ax[2]); tag(ax[2], "c")

#     # (d) seasonal regime; inset: median half-flow date shift
#     m = np.arange(1, 13)
#     for n in SERIES:
#         band(ax[3], m, C[f"reg_{n}"], n)
#     ax[3].set_xticks(m); ax[3].set_xticklabels(list("JFMAMJJASOND"))
#     ax[3].set_xlabel("Month"); ax[3].set_ylabel("Monthly Q / mean observed Q")
#     ax[3].set_ylim(0, 1.6 * ax[3].get_ylim()[1])
#     # ins = ax[3].inset_axes([0.62, 0.66, 0.35, 0.30])
#     ins = ax[3].inset_axes([0.62, 0.62, 0.35, 0.34])      # (d)
#     bars(ins, models, [np.nanmedian(C[f"hfd_{n}"] - C["hfd_USGS"]) for n in models],
#          "Half-flow date\nshift (d)")
#     grid(ax[3]); tag(ax[3], "d")

#     h = [plt.Line2D([], [], color=COLOR[n], ls=STYLE.get(n, "-"), lw=3, label=n) for n in SERIES]
#     fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 0.92), ncol=6, fontsize=15)
#     fig.savefig(out, dpi=400, bbox_inches="tight")
#     print(f"saved {out}: {nb} basins")
#     print("median recession exponent b:", {n: round(float(np.nanmedian(C[f'b_{n}'])), 2) for n in SERIES})
#     print("median half-flow date shift (d):",
#           {n: round(float(np.nanmedian(C[f'hfd_{n}'] - C['hfd_USGS'])), 1) for n in models})
#     print("median flashiness index:", {n: round(float(np.nanmedian(C[f'rb_{n}'])), 3) for n in SERIES})
#     print("median FDC bias % [high vol, mid slope, low vol]:",
#           {n: [round(float(v), 1) for v in fdc_bias(C, n)] for n in models})


# if __name__ == "__main__":
#     main()







# """Figure - Hydrologic behaviour of routed NextGen streamflow across all basins, as signature curves.
# Daily routed flow (MSE, CRPS-Q, CRPS-dQ, CRPS-Q+dQ), NWM v3.0 and USGS, 2018-2023. Each curve is
# the median over basins (band: interquartile range); flows are divided by each basin's observed mean.
#   (a) Flow duration curve            inset: low-flow tail
#   (b) Recession curve -dQ/dt vs Q (Brutsaert & Nieber, 1977)
#                                      inset: recession exponent b per model (median, IQR)
#   (c) Composite flood event around observed peaks
#                                      inset: the 5 days around the peak
#   (d) Seasonal flow regime           inset: timing error of the half-flow date per model
# Per-basin curves are cached next to the figure (<out>_cache.npz); --recompute rebuilds them.
# Usage: python NeuralNGEN/scripts/plot_fig_curves.py --out NeuralNGEN/Figures/fig_curves.png
# """
# import argparse, os, warnings
# import numpy as np
# import pandas as pd
# import xarray as xr
# import matplotlib.pyplot as plt
# from mpl_toolkits.axes_grid1.inset_locator import inset_axes
# from matplotlib.ticker import FixedLocator, NullLocator, FuncFormatter
# warnings.filterwarnings("ignore", category=RuntimeWarning)

# SCEN = {"MSE": "mse", "CRPS-Q": "fdc", "CRPS-ΔQ": "rfl", "CRPS-Q+ΔQ": "all"}
# CMAP = plt.get_cmap("gist_rainbow")
# COLOR = {"USGS": "k", "NWM v3.0": "0.45", "MSE": CMAP(0.62), "CRPS-Q": CMAP(0.30),
#          "CRPS-ΔQ": CMAP(0.12), "CRPS-Q+ΔQ": CMAP(0.0)}
# STYLE = {"USGS": "--", "NWM v3.0": "-."}
# SERIES = ["USGS", "NWM v3.0"] + list(SCEN)
# DATES = pd.date_range("2018-01-01", "2023-01-31", freq="D")
# P = np.linspace(0.001, 0.999, 200)                 # exceedance probability
# XB = np.logspace(-2.5, 1.5, 25)                    # recession bins of Q / mean
# LAG = np.arange(-5, 21)                            # days around peak


# def daily(da, g, shift):
#     s = da.sel(gauge=g).to_series()
#     if shift:
#         s.index = s.index - pd.Timedelta(minutes=5)
#     return s.resample("D").mean().reindex(DATES).values


# def curves(q, qo, peaks):
#     """Signature curves of series q (already divided by observed mean); peaks from observations."""
#     ok = np.isfinite(q)
#     fdc = np.quantile(q[ok], 1 - P) if ok.sum() > 365 else np.full(len(P), np.nan)
#     dq = np.diff(q)
#     rec = np.r_[False, (dq[1:] < 0) & (dq[:-1] < 0)]          # 2nd+ consecutive falling day
#     x, y = q[1:][rec], -dq[rec]
#     k = np.digitize(x, XB)
#     rc = np.array([np.median(y[k == b]) if (k == b).sum() >= 5 else np.nan for b in range(1, len(XB))])
#     g = (x > 0) & (y > 0)
#     bexp = np.polyfit(np.log(x[g]), np.log(y[g]), 1)[0] if g.sum() > 30 else np.nan
#     ev = [q[p + LAG] / qo[p] for p in peaks if p + LAG[0] >= 0 and p + LAG[-1] < len(q)]
#     event = np.nanmean(ev, axis=0) if ev else np.full(len(LAG), np.nan)
#     s = pd.Series(q, index=DATES)
#     reg = s.groupby(s.index.month).mean().reindex(range(1, 13)).values
#     wy = s.copy(); wy.index = wy.index + pd.DateOffset(months=3)
#     hfd = [np.searchsorted(y_.cumsum().values, 0.5 * y_.sum())
#            for _, y_ in wy.groupby(wy.index.year) if y_.notna().sum() > 300 and y_.sum() > 0]
#     return fdc, np.r_[rc, np.nan], bexp, event, reg, (np.mean(hfd) if hfd else np.nan)


# def peaks_of(qo):
#     thr = np.nanpercentile(qo, 95)
#     cand = [t for t in range(1, len(qo) - 1)
#             if qo[t] >= thr and qo[t] >= np.nanmax(qo[max(0, t - 5):t + 6])]
#     out = []
#     for t in cand:
#         if not out or t - out[-1] >= 10:
#             out.append(t)
#     return out


# def plain(ax, which):
#     """Readable tick labels on a log axis (0.01, 0.1, 1, 10 ...)."""
#     lo, hi = getattr(ax, f"get_{which}lim")()
#     t = [v for v in [1e-3, 3e-3, 0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30] if lo <= v <= hi]
#     a = getattr(ax, f"{which}axis")
#     a.set_major_locator(FixedLocator(t)); a.set_minor_locator(NullLocator())
#     a.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))


# def band(ax, x, M, name, lw=2.4, fill=True):
#     md, lo, hi = (np.nanpercentile(M, q, axis=0) for q in (50, 25, 75))
#     if fill:
#         ax.fill_between(x, lo, hi, color=COLOR[name], alpha=0.10, lw=0)
#     ax.plot(x, md, color=COLOR[name], ls=STYLE.get(name, "-"), lw=lw, label=name)


# def main():
#     p = argparse.ArgumentParser()
#     p.add_argument("--results", default="/bighome/hdagne1/NeuralNGEN/results")
#     p.add_argument("--out", default="fig_curves.png")
#     p.add_argument("--recompute", action="store_true")
#     a = p.parse_args()
#     cache = os.path.splitext(a.out)[0] + "_cache.npz"

#     if os.path.exists(cache) and not a.recompute:
#         C = dict(np.load(cache))
#     else:
#         R = a.results
#         obs = xr.open_dataset(f"{R}/usgs_obs_gauges.nc").flow
#         nwm = xr.open_dataset(f"{R}/nwm_gauges.nc").flow
#         sims = {m: xr.open_dataset(f"{R}/troute_{s}_gauges.nc").flow for m, s in SCEN.items()}
#         gauges = sorted(set(obs.gauge.values) & set(nwm.gauge.values)
#                         .intersection(*[set(d.gauge.values) for d in sims.values()]))
#         C = {f"{k}_{n}": [] for k in ("fdc", "rec", "b", "ev", "reg", "hfd") for n in SERIES}
#         for i, g in enumerate(gauges, 1):
#             qo = daily(obs, g, False)
#             mu = np.nanmean(qo)
#             if not np.isfinite(mu) or mu <= 0 or np.isfinite(qo).sum() < 365:
#                 continue
#             series = {"USGS": qo, "NWM v3.0": daily(nwm, g, False),
#                       **{m: daily(sims[m], g, True) for m in SCEN}}
#             if np.nanmax(series["NWM v3.0"]) <= 0:              # NWM missing / all zero
#                 series["NWM v3.0"] = np.full(len(DATES), np.nan)
#             pk = peaks_of(qo)
#             for n, q in series.items():
#                 out = (curves(q / mu, qo / mu, pk) if np.isfinite(q).sum() > 365
#                        else (np.full(len(P), np.nan), np.full(len(XB), np.nan), np.nan,
#                              np.full(len(LAG), np.nan), np.full(12, np.nan), np.nan))
#                 for k, v in zip(("fdc", "rec", "b", "ev", "reg", "hfd"), out):
#                     C[f"{k}_{n}"].append(v)
#             if i % 50 == 0:
#                 print(f"  {i}/{len(gauges)} basins")
#         C = {k: np.array(v) for k, v in C.items()}
#         np.savez(cache, **C)
#     nb = len(C["fdc_USGS"])

#     plt.rcParams.update({"font.family": "serif",
#                          "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "STIXGeneral",
#                                         "DejaVu Serif"], "mathtext.fontset": "stix",
#                          "font.size": 12, "axes.labelsize": 13, "xtick.labelsize": 11.5,
#                          "ytick.labelsize": 11.5, "legend.fontsize": 11,
#                          "axes.spines.top": False, "axes.spines.right": False,
#                          "legend.frameon": False})
#     fig, ax = plt.subplots(2, 2, figsize=(14, 11))
#     fig.subplots_adjust(hspace=0.30, wspace=0.25)
#     ax = ax.ravel()
#     tag = lambda x, s: x.text(-0.11, 1.02, f"({s})", transform=x.transAxes, fontsize=14,
#                               fontweight="bold", va="bottom")

#     # (a) flow duration curve
#     for n in SERIES:
#         band(ax[0], 100 * P, C[f"fdc_{n}"], n)
#     ax[0].set_yscale("log"); ax[0].set_xlim(0, 100)
#     plain(ax[0], "y")
#     ax[0].set_xlabel("Exceedance probability (%)"); ax[0].set_ylabel("Q / mean observed Q")
#     ins = inset_axes(ax[0], "42%", "40%", loc="upper right", borderpad=1.2)
#     sel = P >= 0.80
#     for n in SERIES:
#         band(ins, 100 * P[sel], C[f"fdc_{n}"][:, sel], n, lw=1.6, fill=False)
#     ins.set_yscale("log"); ins.set_title("Low-flow tail", fontsize=10.5); plain(ins, "y")
#     ins.tick_params(labelsize=9)
#     tag(ax[0], "a")

#     # (b) recession curve
#     xc = np.sqrt(XB[:-1] * XB[1:])
#     for n in SERIES:
#         band(ax[1], xc, C[f"rec_{n}"][:, :-1], n)
#     ax[1].set_xscale("log"); ax[1].set_yscale("log"); plain(ax[1], "x"); plain(ax[1], "y")
#     ax[1].set_xlabel("Q / mean observed Q"); ax[1].set_ylabel("−dQ/dt / mean observed Q (d$^{-1}$)")
#     ins = inset_axes(ax[1], "34%", "34%", loc="lower right", bbox_to_anchor=(0, 0.12, 0.98, 1),
#                      bbox_transform=ax[1].transAxes)
#     for j, n in enumerate(SERIES):
#         v = C[f"b_{n}"]
#         md, lo, hi = np.nanpercentile(v, [50, 25, 75])
#         ins.plot([lo, hi], [j, j], color=COLOR[n], lw=3, solid_capstyle="round")
#         ins.plot(md, j, "o", color=COLOR[n], mec="k", mew=0.5, ms=7)
#     obs_b = np.nanmedian(C["b_USGS"])
#     ins.axvline(obs_b, color="k", ls="--", lw=0.9)
#     ins.set_yticks(range(len(SERIES))); ins.set_yticklabels(SERIES, fontsize=8.5)
#     ins.set_xlabel("Recession exponent $b$", fontsize=10); ins.tick_params(labelsize=9)
#     ins.invert_yaxis()
#     tag(ax[1], "b")

#     # (c) composite flood event
#     for n in SERIES:
#         band(ax[2], LAG, C[f"ev_{n}"], n)
#     ax[2].axvline(0, color="0.6", lw=0.8, ls=":")
#     ax[2].set_xlabel("Days from observed peak"); ax[2].set_ylabel("Q / observed peak Q")
#     ax[2].set_xlim(LAG[0], LAG[-1]); ax[2].set_ylim(0, 1.75 * ax[2].get_ylim()[1])
#     ins = inset_axes(ax[2], "40%", "42%", loc="upper right", borderpad=1.2)
#     sel = (LAG >= -2) & (LAG <= 3)
#     for n in SERIES:
#         band(ins, LAG[sel], C[f"ev_{n}"][:, sel], n, lw=1.6, fill=False)
#     ins.axvline(0, color="0.6", lw=0.6, ls=":")
#     ins.set_title("Peak ±2 d", fontsize=10.5); ins.tick_params(labelsize=9)
#     tag(ax[2], "c")

#     # (d) seasonal regime
#     m = np.arange(1, 13)
#     for n in SERIES:
#         band(ax[3], m, C[f"reg_{n}"], n)
#     ax[3].set_xticks(m); ax[3].set_xticklabels(list("JFMAMJJASOND"))
#     ax[3].set_xlabel("Month"); ax[3].set_ylabel("Monthly Q / mean observed Q")
#     ax[3].set_ylim(0, 1.6 * ax[3].get_ylim()[1])
#     ins = inset_axes(ax[3], "36%", "36%", loc="upper right", borderpad=1.2)
#     models = SERIES[1:]
#     for j, n in enumerate(models):
#         d = C[f"hfd_{n}"] - C["hfd_USGS"]
#         md, lo, hi = np.nanpercentile(d, [50, 25, 75])
#         ins.plot([lo, hi], [j, j], color=COLOR[n], lw=3, solid_capstyle="round")
#         ins.plot(md, j, "o", color=COLOR[n], mec="k", mew=0.5, ms=7)
#     ins.axvline(0, color="k", ls="--", lw=0.9)
#     ins.set_yticks(range(len(models))); ins.set_yticklabels(models, fontsize=8.5)
#     ins.set_xlabel("Half-flow date shift (d)", fontsize=10); ins.tick_params(labelsize=9)
#     ins.invert_yaxis()
#     tag(ax[3], "d")

#     h = [plt.Line2D([], [], color=COLOR[n], ls=STYLE.get(n, "-"), lw=3, label=n) for n in SERIES]
#     fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 0.93), ncol=6, fontsize=12.5)
#     fig.savefig(a.out, dpi=400, bbox_inches="tight")
#     print(f"saved {a.out}: {nb} basins")
#     print("median recession exponent b:", {n: round(float(np.nanmedian(C[f'b_{n}'])), 2) for n in SERIES})
#     print("median half-flow date shift (d):",
#           {n: round(float(np.nanmedian(C[f'hfd_{n}'] - C['hfd_USGS'])), 1) for n in SERIES[1:]})


# if __name__ == "__main__":
#     main()