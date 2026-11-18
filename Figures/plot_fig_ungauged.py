"""Figure - From one gauge to every divide: routed NextGen streamflow at ungauged interior gauges.
Reads the .npz written by export_ungauged.py.
  (a) Map: median KGE at the ungauged interior gauges of each training basin (CRPS-Q+dQ)
  (b) KGE at ungauged gauges vs their share of the trained outlet's drainage area, all scenarios
  (c) Ungauged (interior) vs gauged (outlet) KGE, CRPS-Q+dQ, colored by area share
  (d) Hydrograph at one ungauged interior gauge, all scenarios and USGS
Usage: python NeuralNGEN/scripts/plot_fig_ungauged.py --data NeuralNGEN/results/ungauged.npz \
           --out NeuralNGEN/Figures/fig_ungauged.png   [--example 01012515]
"""
import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.ticker import FixedLocator, NullLocator, FuncFormatter

MODELS = ["MSE", "CRPS-Q", "CRPS-dQ", "CRPS-Q+dQ"]
LABEL = {"MSE": "MSE", "CRPS-Q": "CRPS-Q", "CRPS-dQ": "CRPS-ΔQ", "CRPS-Q+dQ": "CRPS-Q+ΔQ"}
CMAP = plt.get_cmap("gist_rainbow")
COLOR = {"MSE": CMAP(0.62), "CRPS-Q": CMAP(0.30), "CRPS-dQ": CMAP(0.12), "CRPS-Q+dQ": CMAP(0.0)}
BEST = "CRPS-Q+dQ"


def kge(sim, obs):
    ok = np.isfinite(sim) & np.isfinite(obs)
    if ok.sum() < 30 or obs[ok].std() == 0 or obs[ok].mean() == 0:
        return np.nan
    s, o = sim[ok], obs[ok]
    r = np.corrcoef(s, o)[0, 1]
    return 1 - np.sqrt((r - 1) ** 2 + (s.std() / o.std() - 1) ** 2 + (s.mean() / o.mean() - 1) ** 2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", default="fig_ungauged.png") 

    p.add_argument("--example", default=None)
    a = p.parse_args()
    d = dict(np.load(a.data, allow_pickle=False))
    n = len(d["interior"])
    K = {m: np.array([kge(d[f"sim_{m}"][i], d["obs"][i]) for i in range(n)]) for m in MODELS}
    outlets = list(d["outlets"])
    Ko = {m: np.array([kge(d[f"out_sim_{m}"][j], d["out_obs"][j]) for j in range(len(outlets))])
          for m in MODELS}
    Ko["NWM"] = np.array([kge(d["out_nwm"][j], d["out_obs"][j]) for j in range(len(outlets))])
    oidx = np.array([outlets.index(o) for o in d["outlet_of"]])
    share = d["share"]

    plt.rcParams.update({"font.family": "serif",
                         "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "STIXGeneral",
                                        "DejaVu Serif"], "mathtext.fontset": "stix",
                         "font.size": 12, "axes.labelsize": 13, "xtick.labelsize": 11.5,
                         "ytick.labelsize": 11.5, "legend.fontsize": 11, "axes.linewidth": 1.0,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "legend.frameon": False, "legend.handlelength": 1.8})
    fig = plt.figure(figsize=(14, 10))
    gs = fig.add_gridspec(2, 2, hspace=0.32, wspace=0.25)
    tag = lambda ax, s: ax.text(-0.11, 1.03, f"({s})", transform=ax.transAxes, fontsize=14,
                                fontweight="bold", va="bottom")

    # (a) map of training basins colored by median ungauged KGE
    try:
        import cartopy.crs as ccrs, cartopy.feature as cf
        axa = fig.add_subplot(gs[0, 0], projection=ccrs.LambertConformal(-96, 39))
        axa.set_extent([-125, -66.5, 24, 50], ccrs.PlateCarree())
        axa.add_feature(cf.STATES, lw=0.4, edgecolor="0.6")
        axa.add_feature(cf.COASTLINE, lw=0.6)
        tr = dict(transform=ccrs.PlateCarree())
    except Exception:
        axa = fig.add_subplot(gs[0, 0]); tr = {}
        axa.set_xlabel("Longitude"); axa.set_ylabel("Latitude"); axa.set_aspect(1.25)
    med = np.array([np.nanmedian(K[BEST][oidx == j]) for j in range(len(outlets))])
    cnt = np.array([np.sum(oidx == j) for j in range(len(outlets))])
    sc = axa.scatter(d["out_lon"], d["out_lat"], c=med, s=18 + 9 * cnt, cmap="gist_rainbow_r",
                     vmin=-0.2, vmax=0.9, edgecolor="k", lw=0.4, zorder=5, **tr)
    cb = fig.colorbar(sc, ax=axa, orientation="horizontal", fraction=0.05,
                      pad=0.04 if tr else 0.16, shrink=0.8)
    cb.set_label(f"Median KGE at ungauged interior gauges ({LABEL[BEST]})")
    tag(axa, "a")

    # (b) skill vs share of the trained outlet's drainage area
    axb = fig.add_subplot(gs[0, 1])
    ok = np.isfinite(share) & (share > 0) & (share <= 1)
    bins = np.logspace(np.log10(max(share[ok].min(), 1e-3)), 0, 7)
    k = np.digitize(share, bins)
    for m in MODELS:
        pts = [(np.sqrt(bins[b - 1] * bins[b]), *np.nanpercentile(K[m][ok & (k == b)], [25, 50, 75]))
               for b in range(1, len(bins)) if np.sum(np.isfinite(K[m][ok & (k == b)])) >= 5]
        xs, lo, md, hi = np.array(pts).T
        axb.fill_between(xs, lo, hi, color=COLOR[m], alpha=0.12, lw=0)
        axb.plot(xs, md, color=COLOR[m], lw=2.6, marker="o", ms=5, label=LABEL[m])
    for m in MODELS:
        axb.plot(1, np.nanmedian(Ko[m]), marker="*", ms=15, color=COLOR[m], mec="k", mew=0.6)
    axb.plot(1, np.nanmedian(Ko["NWM"]), marker="*", ms=15, color="k", label="NWM v3.0 (outlet)")
    axb.set_xscale("log")
    axb.xaxis.set_major_locator(FixedLocator([0.01, 0.03, 0.1, 0.3, 1]))
    axb.xaxis.set_minor_locator(NullLocator())
    axb.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{100 * v:g}%"))
    axb.set_xlabel("Drainage area relative to trained outlet")
    axb.set_ylabel("KGE of routed streamflow")
    axb.legend(loc="lower right")
    tag(axb, "b")

    # (c) ungauged vs gauged skill
    axc = fig.add_subplot(gs[1, 0])
    sc = axc.scatter(Ko[BEST][oidx], K[BEST], c=np.log10(share), cmap="gist_rainbow", s=26,
                     edgecolor="k", lw=0.3, vmin=-2, vmax=0)
    lim = [-0.5, 1]
    axc.plot(lim, lim, "k--", lw=1.2); axc.set_xlim(lim); axc.set_ylim(lim)
    axc.set_xlabel("KGE at trained outlet (gauged)")
    axc.set_ylabel("KGE at interior gauge (ungauged)")
    cb = fig.colorbar(sc, ax=axc, pad=0.02)
    cb.set_ticks([-2, -1, 0]); cb.set_ticklabels(["1%", "10%", "100%"])
    cb.set_label("Drainage area relative to outlet")
    axc.text(0.03, 0.97, LABEL[BEST], transform=axc.transAxes, va="top", fontweight="bold",
             color=COLOR[BEST])
    tag(axc, "c")

    # (d) hydrograph at one ungauged interior gauge
    axd = fig.add_subplot(gs[1, 1])
    if a.example in list(d["interior"]):
        i = list(d["interior"]).index(a.example)
    else:                      # small sub-basin with median skill
        cand = np.where(ok & (share < 0.3) & np.isfinite(K[BEST]))[0]
        i = cand[np.argmin(np.abs(K[BEST][cand] - np.nanmedian(K[BEST][cand])))]
    obs, t = d["obs"][i], d["dates"]
    pk = int(np.nanargmax(obs)); w = slice(max(0, pk - 60), pk + 90)
    for m in MODELS:
        axd.plot(t[w], d[f"sim_{m}"][i][w], color=COLOR[m], lw=1.8, label=LABEL[m])
    axd.plot(t[w], obs[w], "k--", lw=1.8, label="USGS (not used in training)")
    axd.xaxis.set_major_locator(mdates.MonthLocator())
    axd.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    axd.set_ylim(bottom=0)
    axd.set_ylabel("Streamflow (m$^3$ s$^{-1}$)")
    axd.legend(loc="upper right", fontsize=10.5,
               title=f"USGS {d['interior'][i]}, {100 * share[i]:.0f}% of outlet area",
               title_fontsize=11)
    tag(axd, "d")

    fig.savefig(a.out, dpi=400, bbox_inches="tight")
    print(f"saved {a.out}; {n} ungauged interior gauges in {len(outlets)} basins; example {d['interior'][i]}")
    print("median KGE ungauged interior:", {LABEL[m]: round(float(np.nanmedian(K[m])), 3) for m in MODELS})
    print("median KGE gauged outlet:   ", {**{LABEL[m]: round(float(np.nanmedian(Ko[m])), 3) for m in MODELS},
                                          "NWM": round(float(np.nanmedian(Ko["NWM"])), 3)})


if __name__ == "__main__":
    main()