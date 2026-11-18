"""Figure 3 - Inside the score. Reads the .npz files from export_fig3_data.py.
a) catchment runoff distribution vs gauge (one basin)
b) spread / accuracy term of the CRPS, c) CDF of the mean CRPS across gauges, d) what dQ adds by limb (all gauges)
Statistics are cached in <data>/fig3_cache.npz; use --recompute to rebuild them."""
import argparse, glob, os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
import matplotlib.dates as mdates
from matplotlib.ticker import FixedLocator, NullLocator, ScalarFormatter

MODELS = ["MSE", "CRPS-Q", "CRPS-dQ", "CRPS-Q+dQ"]
LABEL = {"MSE": "MSE", "CRPS-Q": "CRPS-Q", "CRPS-dQ": "CRPS-ΔQ", "CRPS-Q+dQ": "CRPS-Q+ΔQ"}
CMAP = plt.get_cmap("gist_rainbow")
COLOR = {"MSE": CMAP(0.62), "CRPS-Q": CMAP(0.30), "CRPS-dQ": CMAP(0.12), "CRPS-Q+dQ": CMAP(0.0)}
RISE, FALL = CMAP(0.0), CMAP(0.62)


def spread(yc, a):                      # 0.5 sum_c sum_k a_c a_k |y_c - y_k|, per time step
    i = np.argsort(yc, axis=0); y = np.take_along_axis(yc, i, 0); w = a[i]
    return np.sum(w * y * (2 * (np.cumsum(w, 0) - w) + w - 1), 0)


def accuracy(yc, a, yg):                # sum_c a_c |y_c - y_g|, per time step
    return a @ np.abs(yc - yg)


def quantiles(yc, a, qs):
    i = np.argsort(yc, axis=0); y = np.take_along_axis(yc, i, 0); w = a[i]
    cw = np.cumsum(w, 0) - 0.5 * w
    return np.array([np.interp(qs, cw[:, j], y[:, j]) for j in range(yc.shape[1])]).T


def binned(ax, x, y, color, label, bins, ls="-"):
    x, y = x[np.isfinite(y)], y[np.isfinite(y)]
    k = np.digitize(x, bins)
    pts = [(np.sqrt(bins[b - 1] * bins[b]), *np.percentile(y[k == b], [25, 50, 75]))
           for b in range(1, len(bins)) if (k == b).sum() >= 3]
    xs, lo, md, hi = np.array(pts).T
    ax.fill_between(xs, lo, hi, color=color, alpha=0.12, lw=0)
    ax.plot(xs, md, color=color, lw=2.6, ls=ls, label=label)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", default="fig3_inside_score.png")
    p.add_argument("--example", default=None)
    p.add_argument("--min_catchments", type=int, default=3)
    p.add_argument("--recompute", action="store_true")
    a = p.parse_args()

    data = {}
    for f in glob.glob(os.path.join(a.data, "*_*.npz")):
        g, m = os.path.basename(f)[:-4].split("_", 1)
        if m in MODELS:
            data[(g, m)] = dict(np.load(f))
    gauges = sorted({g for g, m in data if all((g, mm) in data for mm in MODELS)})

    cache = os.path.join(a.data, "fig3_cache.npz")
    st = dict(np.load(cache)) if os.path.exists(cache) and not a.recompute else {}
    if "crps_MSE" not in st:
        st = {"ncat": [], "rise": [], "fall": [], **{m: [] for m in MODELS},
              **{f"crps_{m}": [] for m in MODELS}}
        for g in gauges:
            st["ncat"].append(data[(g, "MSE")]["yc"].shape[0])
            for m in MODELS:
                d = data[(g, m)]; ok = np.isfinite(d["yg"])
                yc, al, yg = d["yc"][:, ok], d["alpha"], d["yg"][ok]
                acc, spr = accuracy(yc, al, yg).mean(), spread(yc, al).mean()
                st[m].append(spr / acc)
                st[f"crps_{m}"].append(acc - spr)            # mean CRPS of the gauge (mm/d)
            sc = {}
            for m in ["CRPS-Q", "CRPS-Q+dQ"]:
                d = data[(g, m)]; dyc, dyg = np.diff(d["yc"], axis=1), np.diff(d["yg"])
                c = accuracy(dyc, d["alpha"], dyg) - spread(dyc, d["alpha"])
                sc[m] = np.nanmean(c[dyg > 0]), np.nanmean(c[dyg < 0])
            st["rise"].append(100 * (1 - sc["CRPS-Q+dQ"][0] / sc["CRPS-Q"][0]))
            st["fall"].append(100 * (1 - sc["CRPS-Q+dQ"][1] / sc["CRPS-Q"][1]))
        st = {k: np.asarray(v) for k, v in st.items()}
        np.savez(cache, **st)

    keep = st["ncat"] >= a.min_catchments
    n = st["ncat"][keep]
    bins = np.logspace(np.log10(n.min()), np.log10(n.max()) + 1e-9, 7)

    plt.rcParams.update({"font.family": "serif",
                         "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "STIXGeneral",
                                        "DejaVu Serif"], "mathtext.fontset": "stix",
                         "font.size": 12, "axes.labelsize": 13, "xtick.labelsize": 11.5,
                         "ytick.labelsize": 11.5, "legend.fontsize": 11, "axes.linewidth": 1.0,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "legend.frameon": False, "legend.handlelength": 1.8})
    fig = plt.figure(figsize=(13, 9.5))
    gs = GridSpec(2, 2, figure=fig, hspace=0.32, wspace=0.26)

    def tag(ax, letter):
        ax.text(-0.13, 1.03, f"({letter})", transform=ax.transAxes, fontsize=14,
                fontweight="bold", va="bottom")

    # (a) one basin: catchment runoff distribution vs observed
    ex = a.example if a.example in gauges else gauges[int(np.argmax(st["ncat"]))]
    yg = data[(ex, "MSE")]["yg"]; pk = int(np.nanargmax(yg)); w0 = max(0, pk - 40); w1 = w0 + 120
    tt = data[(ex, "MSE")]["dates"][w0:w1].astype("datetime64[D]")
    q = {m: quantiles(data[(ex, m)]["yc"][:, w0:w1], data[(ex, m)]["alpha"],
                      [.05, .25, .5, .75, .95]) for m in ["MSE", "CRPS-Q+dQ"]}
    top = 1.08 * max(max(v[4].max() for v in q.values()), np.nanmax(yg[w0:w1]))
    sub = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 0], hspace=0.08)
    for i, m in enumerate(["MSE", "CRPS-Q+dQ"]):
        ax = fig.add_subplot(sub[i])
        ax.fill_between(tt, q[m][0], q[m][4], color=COLOR[m], alpha=0.20, lw=0, label="5–95%")
        ax.fill_between(tt, q[m][1], q[m][3], color=COLOR[m], alpha=0.45, lw=0, label="25–75%")
        ax.plot(tt, q[m][2], color=COLOR[m], lw=1.8, label="Median")
        ax.plot(tt, yg[w0:w1], color="k", ls="--", lw=1.8, label="Observed")
        ax.text(0.98, 0.90, LABEL[m], transform=ax.transAxes, ha="right", va="top",
                fontsize=12, fontweight="bold", color=COLOR[m])
        ax.set_ylim(0, top)
        ax.xaxis.set_major_locator(mdates.MonthLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
        if i == 0:
            tag(ax, "a")
            ax.set_xticklabels([])
            ax.legend(loc="upper left", ncol=2, fontsize=10, columnspacing=1.0)
        else:
            ax.set_ylabel("Runoff (mm d$^{-1}$)", y=1.04)

    # (b) spread vs accuracy term of the CRPS, all gauges
    axb, axc, axd = fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
    for m in MODELS:
        binned(axb, n, st[m][keep], COLOR[m], LABEL[m], bins)
    axb.set_ylim(bottom=0)
    axb.set_ylabel("Spread / accuracy term")
    axb.legend(loc="upper left")
    tag(axb, "b")

    # (c) CDF of the mean CRPS across gauges, one curve per scenario
    for m in MODELS:
        v = np.sort(st[f"crps_{m}"][keep])
        axc.plot(v, np.arange(1, len(v) + 1) / len(v), color=COLOR[m], lw=2.4,
                 label=f"{LABEL[m]} ({np.median(v):.2f})")
    axc.axhline(0.5, color="0.5", lw=0.9, ls=":")
    axc.set_xlim(left=0); axc.set_ylim(0, 1)
    axc.set_xlabel("Mean CRPS at gauge (mm d$^{-1}$)")
    axc.set_ylabel("Fraction of gauges")
    axc.legend(loc="lower right", title="Scenario (median)", title_fontsize=11)
    tag(axc, "c")

    # (d) what dQ adds, by limb, all gauges
    binned(axd, n, st["rise"][keep], RISE, "Rising limb", bins)
    binned(axd, n, st["fall"][keep], FALL, "Falling limb", bins, ls="--")
    axd.axhline(0, color="0.5", lw=0.9, ls=":")
    axd.set_ylabel("ΔQ score reduction (%)")
    axd.legend(loc="upper left")
    tag(axd, "d")

    ticks = [t for t in [3, 5, 10, 20, 50, 100, 200, 500, 1000] if n.min() <= t <= n.max()]
    for ax in (axb, axd):
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(FixedLocator(ticks)); ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.set_xlabel("Upstream catchments")
    fig.savefig(a.out, dpi=400, bbox_inches="tight")

    print(f"saved {a.out}; basin in (a): {ex}; {keep.sum()} gauges with >= {a.min_catchments} catchments")
    print("median spread/accuracy:", {LABEL[m]: round(float(np.nanmedian(st[m][keep])), 3) for m in MODELS})
    print("mean CRPS at gauge (mm/d), 10th / 50th / 90th percentile across gauges:")
    for m in MODELS:
        print(f"  {LABEL[m]:10s}", np.round(np.percentile(st[f"crps_{m}"][keep], [10, 50, 90]), 3))
    print(f"median reduction: rising {np.nanmedian(st['rise'][keep]):.1f}%, "
          f"falling {np.nanmedian(st['fall'][keep]):.1f}%")


if __name__ == "__main__":
    main()