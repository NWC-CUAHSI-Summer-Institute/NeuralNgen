"""
CONUS NextGen hydrofabric (v2.2): all flowpaths + USGS gauges, a zoomed box panel,
and a second row showing one gauged basin under the four training scenarios.

Jupyter:
    run_map(gpkg="/path/conus_nextgen.gpkg", big_gauge="01181000")
"""

import glob
import os
import tarfile
import time

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyogrio
import requests
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import BoundaryNorm
from matplotlib.lines import Line2D
from matplotlib.patches import ConnectionPatch, Patch, Rectangle
from shapely import get_coordinates, get_parts
from shapely.geometry import box

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",          # Times-style equations
})
from matplotlib import font_manager

# ---------------------------------------------------------------- settings
HF_URL = ("https://communityhydrofabric.s3.us-east-1.amazonaws.com/"
          "hydrofabrics/community/conus_nextgen.tar.gz")
NGIAB_GPKG = os.path.expanduser("~/.ngiab/hydrofabric/v2.2/conus_nextgen.gpkg")
GAGE_ROOT = "/bighome/hdagne1/Data/CAMELS_US_ngiab_full"
CRS = "EPSG:5070"

BLUES = plt.get_cmap("Blues")
C_LO, C_HI = 0.45, 1.0
WIDTH_POWER = 1.8
GAUGE_COLOR = "red"

ZOOM_LONLAT = (-75.4, 41.6, -74.3, 42.5)
ZOOM_NAME = "Upper Delaware River, NY"
BIG_GAUGE = "01181000"

STYLE_CONUS = dict(w_min=0.12, w_max=4.5, g_size=4)
STYLE_ZOOM = dict(w_min=0.50, w_max=8.0, g_size=60)
STYLE_BASIN = dict(w_min=1.2, w_max=9.0, outlet_size=700, nexus_size=100, nexus_edge=1.2)

CAT_FACE, CAT_EDGE, CAT_LW = "white", "0.30", 0.9
LUMP_FACE = "0.90"
NEXUS_FACE, NEXUS_EDGE = "blue", "k"
BASIN_LW = 3.0

FS_LEGEND, FS_LEGEND_TITLE = 22, 24
FS_ZOOM_TITLE, FS_SCALE = 26, 22
FS_COL_TITLE, FS_COL_TEXT = 28, 26

# catchment runoff depth (second row)
T0, T1 = "2015-01-01", "2023-01-31"          # averaging window for catchment runoff depth
TO_MM = 1000.0                               # factor to mm per time step (1000 if output is m; 1 if mm)
RUNOFF_COL = None                            # None = auto-detect; or set the exact column name
RUNOFF_KEYS = ("runoff", "q_out", "surface_runoff", "streamflow", "discharge")
DEPTH_CMAP = plt.get_cmap("RdYlGn")
NBINS = 10
DEPTH_ON_BASELINE = True                     # False = keep the grey lumped Baseline panel

SCEN = [
    dict(key="mse", title="Baseline (MSE)", lumped=True,
         eq=[r"$\tilde{y}_g(t)=\sum_{c\in g}\alpha_c\,y_c(t)$",
             r"$L_{\mathrm{MSE}}=\frac{1}{N_B}\sum_{(g,t)\in B}\left[\tilde{y}_g(t)-y_g(t)\right]^2$"]),
    dict(key="fdc", title=r"CRPS-$Q$", lumped=False,
         eq=[r"$F_{g,t}(x)=\sum_{c\in g}\alpha_c\,\mathbf{1}\{y_c(t)\leq x\}$",
             r"$L_{Q}=\frac{1}{N_B}\sum_{(g,t)\in B}\mathrm{CRPS}_g(t)$"]),
    dict(key="rfl", title=r"CRPS-$\Delta Q$", lumped=False,
         eq=[r"$\Delta y_c(t)=y_c(t)-y_c(t-1)$",
             r"$L_{\Delta Q}=\frac{1}{N_B}\sum_{(g,t)\in B}\mathrm{CRPS}^{\Delta}_g(t)$"]),
    dict(key="all", title=r"CRPS-$Q$+$\Delta Q$", lumped=False,
         eq=[r"$L_{Q+\Delta Q}=\lambda_1 L_{Q}+\lambda_2 L_{\Delta Q}$"]),
]

# ---------------------------------------------------------------- data
def get_gpkg(gpkg):
    """Given path, NGIAB cache, or download + extract."""
    for p in (gpkg, NGIAB_GPKG):
        if os.path.exists(p):
            return p
    out_dir = os.path.dirname(os.path.abspath(gpkg))
    os.makedirs(out_dir, exist_ok=True)
    tgz = os.path.join(out_dir, "conus_nextgen.tar.gz")
    if not os.path.exists(tgz):
        with requests.get(HF_URL, stream=True, timeout=60) as r:
            r.raise_for_status()
            with open(tgz + ".part", "wb") as f:
                for chunk in r.iter_content(chunk_size=8 << 20):
                    f.write(chunk)
        os.replace(tgz + ".part", tgz)
    with tarfile.open(tgz, "r:gz") as tf:
        m = next(m for m in tf.getmembers() if m.name.endswith(".gpkg"))
        m.name = os.path.basename(m.name)
        tf.extract(m, out_dir)
    os.replace(os.path.join(out_dir, m.name), gpkg)
    return gpkg


def pick_layer(gpkg, *candidates):
    names = {l[0].lower(): l[0] for l in pyogrio.list_layers(gpkg)}
    return next((names[c] for c in candidates if c in names), None)


def read(gpkg, layer, columns=None, bbox=None):
    t = time.time()
    df = gpd.read_file(gpkg, layer=layer, engine="pyogrio", use_arrow=True, columns=columns, bbox=bbox)
    if df.crs is not None and df.crs.to_string() != CRS:
        df = df.to_crs(CRS)
    print(f"[read] {layer}: {len(df):,} ({time.time() - t:.0f} s)")
    return df


def order_column(cols):
    return next(c for c in cols if c.lower() in ("order", "streamorder", "stream_order"))


def load_basin(gauge_id, order_col):
    """Catchments, flowpaths and nexuses upstream of one gauge (its NextGen subset geopackage)."""
    folder = os.path.join(GAGE_ROOT, f"gage-{gauge_id}")
    gp = (glob.glob(f"{folder}/config/*.gpkg") or glob.glob(f"{folder}/**/*.gpkg", recursive=True))[0]
    div = read(gp, pick_layer(gp, "divides"))
    fp = read(gp, pick_layer(gp, "flowpaths", "flowlines"))
    fp = fp.rename(columns={order_column(fp.columns): order_col})
    lyr_nex = pick_layer(gp, "nexus", "nexuses")
    nex = read(gp, lyr_nex) if lyr_nex else None
    return div, fp, nex


# ---------------------------------------------------------------- catchment runoff depth
def pick_runoff_col(df):
    if RUNOFF_COL:
        return RUNOFF_COL
    cols = [c for c in df.columns if c.strip().lower() not in ("time", "time step", "timestep", "")]
    for key in RUNOFF_KEYS:
        hit = [c for c in cols if key in c.strip().lower()]
        if hit:
            return hit[0]
    return [c for c in cols if pd.api.types.is_numeric_dtype(df[c])][-1]


def catchment_depths(out_dir):
    """Mean daily runoff depth (mm/day) per catchment from cat-*.csv."""
    rows = []
    for f in sorted(glob.glob(os.path.join(out_dir, "cat-*.csv"))):
        df = pd.read_csv(f)
        tcol = next((c for c in df.columns if c.strip().lower() == "time"), None)
        col = pick_runoff_col(df)
        if tcol:
            s = pd.Series(df[col].values * TO_MM, index=pd.to_datetime(df[tcol])).loc[T0:T1]
            depth = s.resample("1D").sum().mean()
        else:
            depth = (df[col] * TO_MM).mean()
        rows.append({"divide_id": os.path.splitext(os.path.basename(f))[0], "depth": depth})
    return pd.DataFrame(rows)


def scenario_depths(gauge_id, keys):
    """{scenario key: depth table}, from the output folders that hold cat-*.csv (e.g. outputs/ngen_rfl)."""
    folder = os.path.join(GAGE_ROOT, f"gage-{gauge_id}")
    dirs = {os.path.dirname(f) for f in glob.glob(f"{folder}/outputs/**/cat-*.csv", recursive=True)}
    by_key = {os.path.basename(os.path.normpath(d)).split("_")[-1].lower(): d for d in dirs}
    missing = [k for k in keys if k not in by_key]
    if missing:
        raise FileNotFoundError(f"{gauge_id}: no cat-*.csv outputs for {missing}")
    return {k: catchment_depths(by_key[k]) for k in keys}


# ---------------------------------------------------------------- drawing
def rings_of(geoms):
    return [np.asarray(p.exterior.coords)[:, :2] for p in get_parts(geoms) if p is not None and not p.is_empty]


def rings_with_values(geoms, values):
    """Rings and one value per ring (multipolygon parts keep their catchment's value)."""
    rings, vals = [], []
    for g, v in zip(geoms, values):
        for p in get_parts(np.array([g], dtype=object)):
            if p is not None and not p.is_empty:
                rings.append(np.asarray(p.exterior.coords)[:, :2]); vals.append(v)
    return rings, np.asarray(vals, dtype=float)


def segments_of(geoms):
    return [get_coordinates(g) for g in get_parts(geoms) if g is not None and not g.is_empty]


def _frac(o, omin, omax):
    return 0.0 if omax == omin else min(max((o - omin) / (omax - omin), 0.0), 1.0)


def order_color(o, omin, omax):
    return BLUES(C_LO + (C_HI - C_LO) * _frac(o, omin, omax))


def draw_rivers(ax, fp, order_col, omin, omax, w_min, w_max, rasterized=True):
    """Blues; colour and width scaled by stream order. Returns legend handles."""
    handles = []
    orders = fp[order_col].fillna(1).astype(int)
    for o in sorted(orders.unique()):
        color = order_color(o, omin, omax)
        width = w_min + (w_max - w_min) * _frac(o, omin, omax) ** WIDTH_POWER
        ax.add_collection(LineCollection(segments_of(fp.geometry[orders == o].values), colors=[color],
                                         linewidths=width, capstyle="round", joinstyle="round",
                                         rasterized=rasterized, zorder=2 + o))
        handles.append(Line2D([0], [0], color=color, lw=max(width * 2.5, 2.5), label=f"Order {o}"))
    return handles


def scatter_points(ax, gdf, size, **kw):
    pts = gdf.geometry.representative_point()
    ax.scatter(pts.x, pts.y, s=size, **kw)


def add_scalebar(ax, length_km, x_frac, y_frac):
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    xs, ys, L, tick = x0 + x_frac * (x1 - x0), y0 + y_frac * (y1 - y0), length_km * 1e3, 0.012 * (y1 - y0)
    ax.plot([xs, xs + L], [ys, ys], color="k", lw=3, solid_capstyle="butt", zorder=90)
    for x in (xs, xs + L):
        ax.plot([x, x], [ys - tick, ys + tick], color="k", lw=2.5, zorder=90)
    ax.text(xs + L / 2, ys + 1.6 * tick, f"{length_km} km", ha="center", va="bottom",
            fontsize=FS_SCALE, fontweight="bold", family="serif", zorder=90)


def map_axes(fig, rect, frame_lw=None):
    ax = fig.add_axes(rect)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([]); ax.set_facecolor("white")
    for sp in ax.spines.values():
        sp.set_visible(frame_lw is not None)
        if frame_lw:
            sp.set_edgecolor("k"); sp.set_linewidth(frame_lw)
    return ax


def connect(fig, ax_from, ax_to, x, y0, y1):
    for (xa, ya), (xb, yb) in (((x, y1), (0, 1)), ((x, y0), (0, 0))):
        fig.add_artist(ConnectionPatch(xyA=(xa, ya), coordsA=ax_from.transData, xyB=(xb, yb),
                                       coordsB=ax_to.transAxes, color="k", linewidth=1.6, zorder=96))


# ---------------------------------------------------------------- figure
def run_map(gpkg="conus_nextgen.gpkg", out="conus_hydrofabric_v2.2.png", dpi=400, simplify=100.0,
            zoom_lonlat=ZOOM_LONLAT, zoom_name=ZOOM_NAME, big_gauge=BIG_GAUGE, show=True):
    gpkg = get_gpkg(gpkg)
    lyr_div, lyr_fp = pick_layer(gpkg, "divides"), pick_layer(gpkg, "flowpaths", "flowlines")
    order_col = order_column(pyogrio.read_info(gpkg, layer=lyr_fp)["fields"])

    fp = read(gpkg, lyr_fp, columns=[order_col])
    if simplify > 0:
        fp["geometry"] = fp.geometry.simplify(simplify, preserve_topology=False)
    o_all = fp[order_col].fillna(1).astype(int)
    omin, omax = int(o_all.min()), int(o_all.max())

    hl = read(gpkg, pick_layer(gpkg, "hydrolocations"))
    src = next((c for c in hl.columns if c.lower() in ("hl_reference", "hl_source")), None)
    gauges = hl[hl[src].astype(str).str.contains("gage|usgs", case=False, na=False)] if src else hl
    gauges = gauges[~gauges.geometry.is_empty]

    fig = plt.figure(figsize=(32, 14))
    fig.patch.set_facecolor("white")
    fw, fh = fig.get_figwidth(), fig.get_figheight()

    # ---------- CONUS map ----------
    ax = map_axes(fig, [0.0, 0.20, 0.58, 0.78])
    S = STYLE_CONUS
    handles = draw_rivers(ax, fp, order_col, omin, omax, S["w_min"], S["w_max"])
    scatter_points(ax, gauges, S["g_size"], c=GAUGE_COLOR, edgecolors="none", zorder=80)
    handles.append(Line2D([0], [0], marker="o", ls="none", markersize=12, markerfacecolor=GAUGE_COLOR,
                          markeredgecolor="white", markeredgewidth=1.0, label=f"USGS gauges (n={len(gauges):,})"))
    xmin, ymin, xmax, ymax = fp.total_bounds
    ax.set_xlim(xmin, xmax); ax.set_ylim(ymin, ymax)
    add_scalebar(ax, 500, 0.78, 0.04)
    leg = ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.25, 0.2), ncol=2, frameon=0,
                    fontsize=FS_LEGEND, title="Stream order", title_fontsize=FS_LEGEND_TITLE + 3,
                    labelspacing=0.6, handlelength=2.8, columnspacing=2.0, borderpad=0.9)
    leg.get_title().set_fontweight("bold")

    # ---------- zoom box panel ----------
    zx0, zy0, zx1, zy1 = gpd.GeoSeries([box(*zoom_lonlat)], crs="EPSG:4326").to_crs(CRS).total_bounds
    div_cols = [c for c in pyogrio.read_info(gpkg, layer=lyr_div)["fields"] if c.lower() == "divide_id"]
    div_z = read(gpkg, lyr_div, columns=div_cols, bbox=(zx0, zy0, zx1, zy1))
    fp_z = read(gpkg, lyr_fp, columns=[order_col], bbox=(zx0, zy0, zx1, zy1))
    g_z = gauges.cx[zx0:zx1, zy0:zy1]
    ax.add_patch(Rectangle((zx0, zy0), zx1 - zx0, zy1 - zy0, fill=False, edgecolor="k", lw=2.2, zorder=95))

    ax.apply_aspect()
    pos = ax.get_position()
    ph = 0.95 * pos.height
    pw = ph / ((zy1 - zy0) / (zx1 - zx0) * fw / fh)
    axz = map_axes(fig, [pos.x1 + 0.03, pos.y0 + (pos.height - ph) / 2 + 0.03, pw, ph], frame_lw=2.2)
    Z = STYLE_ZOOM
    draw_rivers(axz, fp_z, order_col, omin, omax, Z["w_min"], Z["w_max"])
    scatter_points(axz, g_z, Z["g_size"], c=GAUGE_COLOR, edgecolors="none", zorder=80)
    axz.set_xlim(zx0, zx1); axz.set_ylim(zy0, zy1)
    add_scalebar(axz, int(round((zx1 - zx0) / 3e4)) * 10 or 10, 0.70, 0.04)
    n_cat, n_g = len(div_z), len(g_z)
    ratio = f"1 gauge per {n_cat / n_g:,.0f} catchments" if n_g else "no gauges"
    # axz.text(0.5, -0.03, zoom_name, transform=axz.transAxes, ha="center", va="top",
    #          fontsize=FS_ZOOM_TITLE + 2, fontweight="bold")
    axz.text(0.5, -0.10, f"{n_cat:,} catchments · {n_g:,} USGS gauges\n({ratio})", transform=axz.transAxes,
             ha="center", va="top", fontsize=FS_ZOOM_TITLE, fontweight="bold", linespacing=1.4)
    connect(fig, ax, axz, zx1, zy0, zy1)

    # ---------- second row: one basin, four scenarios ----------
    if big_gauge:
        div_b, fp_b, nex_b = load_basin(big_gauge, order_col)
        basin = div_b.geometry.union_all() if hasattr(div_b.geometry, "union_all") else div_b.geometry.unary_union
        bx0, by0, bx1, by1 = basin.bounds
        pad = 0.05 * max(bx1 - bx0, by1 - by0)
        qx0, qy0, qx1, qy1 = bx0 - pad, by0 - pad, bx1 + pad, by1 + pad
        outlet = gauges[gauges.drop(columns="geometry").astype(str)
                        .apply(lambda c: c.str.contains(big_gauge, na=False)).any(axis=1)]
        basin_ring = rings_of(np.array([basin], dtype=object))
        ob = fp_b[order_col].fillna(1).astype(int)
        bmin, bmax = int(ob.min()), int(ob.max())
        B = STYLE_BASIN

        # runoff depth per catchment and scenario, one shared discrete colour scale
        depths = scenario_depths(big_gauge, [sc["key"] for sc in SCEN])
        allv = pd.concat([d["depth"] for d in depths.values()])
        levels = np.linspace(np.nanpercentile(allv, 2), np.nanpercentile(allv, 98), NBINS + 1)
        norm = BoundaryNorm(levels, DEPTH_CMAP.N, extend="both")

        right, left, gap = pos.x1 + 0.03 + pw, 0.01, 0.025
        cw = (right - left - 3 * gap) / 4
        asp = (qy1 - qy0) / (qx1 - qx0) * fw / fh
        ch = min(cw * asp, 0.60)
        cw_used, row_top = ch / asp, -0.03

        for k, sc in enumerate(SCEN):
            x_k = left + k * (cw + gap) + (cw - cw_used) / 2
            axb = map_axes(fig, [x_k, row_top - ch, cw_used, ch], frame_lw=2.0)
            if sc["lumped"] and not DEPTH_ON_BASELINE:
                axb.add_collection(PolyCollection(basin_ring, facecolor=LUMP_FACE, edgecolor="none", zorder=1))
            else:
                v = div_b[["divide_id"]].merge(depths[sc["key"]], on="divide_id", how="left")["depth"].values
                r, rv = rings_with_values(div_b.geometry.values, v)
                fc = [DEPTH_CMAP(norm(x)) if np.isfinite(x) else (0.83, 0.83, 0.83, 1) for x in rv]
                axb.add_collection(PolyCollection(r, facecolor=fc, edgecolor=CAT_EDGE,
                                                  linewidth=CAT_LW, zorder=1))
            axb.add_collection(PolyCollection(basin_ring, facecolor="none", edgecolor="k",
                                              linewidth=BASIN_LW, zorder=60))
            draw_rivers(axb, fp_b, order_col, bmin, bmax, B["w_min"], B["w_max"], rasterized=False)
            if nex_b is not None and len(nex_b):
                scatter_points(axb, nex_b, B["nexus_size"], c=NEXUS_FACE, edgecolors=NEXUS_EDGE,
                               linewidths=B["nexus_edge"], zorder=70)
            if len(outlet):
                scatter_points(axb, outlet.iloc[:1], B["outlet_size"], marker="*", c=GAUGE_COLOR,
                               edgecolors="k", linewidths=1.2, zorder=85)
            axb.set_xlim(qx0, qx1); axb.set_ylim(qy0, qy1)
            axb.set_title(f"{chr(97 + k)}) {sc['title']}", fontsize=FS_COL_TITLE + 3, fontweight="bold", pad=12)
            axb.text(0.5, -0.04, "\n".join(sc["eq"]), transform=axb.transAxes, ha="center", va="top",
                     fontsize=30, linespacing=2.0)

            if k == 0:                                  # hydrofabric legend: first panel only
                axb.legend(handles=[
                    Patch(facecolor=CAT_FACE, edgecolor=CAT_EDGE, linewidth=1.5, label="Catchment"),
                    Line2D([0], [0], color=order_color(bmax, bmin, bmax), lw=5, label="Flowpath"),
                    Line2D([0], [0], marker="o", ls="none", markersize=11, markerfacecolor=NEXUS_FACE,
                           markeredgecolor=NEXUS_EDGE, markeredgewidth=1.2, label="Nexus"),
                    Line2D([0], [0], marker="*", ls="none", markersize=22, markerfacecolor=GAUGE_COLOR,
                           markeredgecolor="k", markeredgewidth=1.0, label="USGS gauge"),
                ], loc="upper right", frameon=0, framealpha=0.95, edgecolor="0.6",
                    fontsize=FS_COL_TEXT - 4, handlelength=1.8, borderpad=0.6).set_zorder(100)

        # runoff-depth colorbar, right of the last panel
        cax = fig.add_axes([x_k + cw_used + 0.008, row_top - ch, 0.008, ch])
        cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=DEPTH_CMAP), cax=cax, extend="both",
                          ticks=levels[::2])
        cb.set_ticklabels([f"{x:.1f}" for x in levels[::2]])
        cb.ax.tick_params(labelsize=FS_COL_TEXT - 4)
        cb.set_label("Runoff depth (mm day$^{-1}$)", fontsize=FS_COL_TEXT)

        n_nex = len(nex_b) if nex_b is not None else 0
        # fig.text(left, row_top + 0.035,
        #          f"USGS {big_gauge}: {len(div_b):,} catchments · {len(fp_b):,} flowpaths · "
        #          f"{n_nex:,} nexuses upstream of one gauge",
        #          ha="left", va="bottom", fontsize=FS_COL_TITLE, fontweight="bold")

    fig.savefig(out, dpi=dpi, bbox_inches="tight", facecolor="white")
    print(f"[saved] {out}")
    plt.show() if show else plt.close(fig)
    return fig, ax


run_map(gpkg="/path/with/space/conus_nextgen.gpkg", big_gauge="01181000")


















# # """
# # Map the full CONUS NextGen hydrofabric (v2.2): divides, flowpaths, gauged hydrolocations.

# # Jupyter:
# #     run_map(gpkg="/path/conus_nextgen.gpkg", min_order=3)

# # Command line:
# #     python map_conus_hydrofabric.py --gpkg /path/conus_nextgen.gpkg --min-order 3

# # Requirements:
# #     pip install geopandas pyogrio pyarrow shapely matplotlib requests
# # """

# # import argparse
# # import os
# # import sys
# # import tarfile
# # import time

# # import geopandas as gpd
# # import matplotlib.pyplot as plt
# # import numpy as np
# # import pyogrio
# # import requests
# # from matplotlib.collections import LineCollection, PolyCollection
# # from shapely import get_coordinates, get_parts

# # # CIROH community hydrofabric (v2.2 CONUS, used by NGIAB data preprocess).
# # # The former Lynker-Spatial public URL now returns HTTP 403.
# # HF_URL = ("https://communityhydrofabric.s3.us-east-1.amazonaws.com/"
# #           "hydrofabrics/community/conus_nextgen.tar.gz")
# # NGIAB_GPKG = os.path.expanduser("~/.ngiab/hydrofabric/v2.2/conus_nextgen.gpkg")
# # CRS = "EPSG:5070"  # CONUS Albers; native CRS of the v2.2 hydrofabric


# # def _stream(url, out):
# #     print(f"[download] {url}")
# #     with requests.get(url, stream=True, timeout=60) as r:
# #         if r.status_code in (401, 403):
# #             raise RuntimeError(f"Access denied (HTTP {r.status_code}) for {url}")
# #         r.raise_for_status()
# #         total = int(r.headers.get("content-length", 0))
# #         done = 0
# #         tmp = out + ".part"
# #         with open(tmp, "wb") as f:
# #             for chunk in r.iter_content(chunk_size=8 << 20):
# #                 f.write(chunk)
# #                 done += len(chunk)
# #                 if total:
# #                     print(f"\r  {done/1e9:6.2f} / {total/1e9:.2f} GB", end="")
# #         print()
# #         os.replace(tmp, out)


# # def get_gpkg(gpkg):
# #     """Return a path to conus_nextgen.gpkg: given path, NGIAB cache, or download."""
# #     if os.path.exists(gpkg):
# #         return gpkg
# #     if os.path.exists(NGIAB_GPKG):
# #         print(f"[found] NGIAB copy: {NGIAB_GPKG}")
# #         return NGIAB_GPKG

# #     out_dir = os.path.dirname(os.path.abspath(gpkg))
# #     os.makedirs(out_dir, exist_ok=True)
# #     tgz = os.path.join(out_dir, "conus_nextgen.tar.gz")
# #     if not os.path.exists(tgz):
# #         _stream(HF_URL, tgz)

# #     print(f"[extract] {tgz}")
# #     with tarfile.open(tgz, "r:gz") as tf:
# #         members = [m for m in tf.getmembers() if m.name.endswith(".gpkg")]
# #         if not members:
# #             raise RuntimeError("No .gpkg found in archive")
# #         m = members[0]
# #         m.name = os.path.basename(m.name)  # flatten; avoid path traversal
# #         tf.extract(m, out_dir)
# #         extracted = os.path.join(out_dir, m.name)

# #     if os.path.abspath(extracted) != os.path.abspath(gpkg):
# #         os.replace(extracted, gpkg)
# #     print(f"[ready] {gpkg}")
# #     return gpkg


# # def pick_layer(layers, *candidates):
# #     names = {n.lower(): n for n in layers}
# #     for c in candidates:
# #         if c.lower() in names:
# #             return names[c.lower()]
# #     return None


# # def read(gpkg, layer, columns=None):
# #     t = time.time()
# #     df = gpd.read_file(gpkg, layer=layer, engine="pyogrio",
# #                        use_arrow=True, columns=columns)
# #     if df.crs is not None and df.crs.to_string() != CRS:
# #         df = df.to_crs(CRS)
# #     print(f"[read] {layer}: {len(df):,} features ({time.time()-t:.0f} s)")
# #     return df


# # def polygon_rings(geoms):
# #     """Exterior rings of all polygons as a list of (N,2) arrays."""
# #     rings = []
# #     for poly in get_parts(geoms):
# #         if poly is None or poly.is_empty:
# #             continue
# #         rings.append(np.asarray(poly.exterior.coords)[:, :2])
# #     return rings


# # def line_segments(geoms):
# #     """All linestring parts as a list of (N,2) arrays."""
# #     return [get_coordinates(g) for g in get_parts(geoms)
# #             if g is not None and not g.is_empty]


# # def run_map(gpkg="conus_nextgen.gpkg", out="conus_hydrofabric_v2.2.png",
# #             dpi=400, simplify=100.0, min_order=0, show=True):
# #     """
# #     gpkg      : path to conus_nextgen.gpkg (uses ~/.ngiab copy or downloads if missing)
# #     out       : output PNG path
# #     dpi       : output resolution
# #     simplify  : simplification tolerance in metres (0 = none)
# #     min_order : plot only flowpaths with stream order >= this (0 = all)
# #     show      : display the figure inline (Jupyter)
# #     """
# #     gpkg = get_gpkg(gpkg)

# #     layers = [l[0] for l in pyogrio.list_layers(gpkg)]
# #     print("[layers]", ", ".join(layers))
# #     lyr_div = pick_layer(layers, "divides")
# #     lyr_fp = pick_layer(layers, "flowpaths", "flowlines")
# #     lyr_hl = pick_layer(layers, "hydrolocations")
# #     if lyr_div is None or lyr_fp is None:
# #         raise RuntimeError("divides/flowpaths layers not found")

# #     # ---------- divides ----------
# #     div_cols = [c for c in pyogrio.read_info(gpkg, layer=lyr_div)["fields"]
# #                 if c.lower() in ("divide_id", "vpuid")]
# #     div = read(gpkg, lyr_div, columns=div_cols)
# #     if simplify > 0:
# #         div["geometry"] = div.geometry.simplify(simplify, preserve_topology=True)

# #     # ---------- flowpaths ----------
# #     fp_fields = pyogrio.read_info(gpkg, layer=lyr_fp)["fields"]
# #     order_col = next((c for c in fp_fields
# #                       if c.lower() in ("order", "streamorder", "stream_order")), None)
# #     fp = read(gpkg, lyr_fp, columns=[order_col] if order_col else None)
# #     if min_order > 0 and order_col:
# #         fp = fp[fp[order_col] >= min_order]
# #         print(f"[filter] flowpaths with {order_col} >= {min_order}: {len(fp):,}")
# #     if simplify > 0:
# #         fp["geometry"] = fp.geometry.simplify(simplify, preserve_topology=False)

# #     # ---------- gauges (USGS hydrolocations) ----------
# #     gauges = None
# #     if lyr_hl is not None:
# #         hl = read(gpkg, lyr_hl)
# #         src_col = next((c for c in hl.columns
# #                         if c.lower() in ("hl_reference", "hl_source")), None)
# #         if src_col is not None:
# #             gauges = hl[hl[src_col].astype(str).str.contains("gage|usgs", case=False, na=False)]
# #         else:
# #             gauges = hl
# #         print(f"[gauges] {len(gauges):,}")

# #     # ---------- plot ----------
# #     fig, ax = plt.subplots(figsize=(20, 12.5))
# #     ax.set_facecolor("white")

# #     # Divides coloured by VPU
# #     vpu_col = next((c for c in div.columns if c.lower() == "vpuid"), None)
# #     if vpu_col:
# #         vpus = sorted(div[vpu_col].astype(str).unique())
# #         cmap = plt.get_cmap("tab20", len(vpus))
# #         for i, v in enumerate(vpus):
# #             rings = polygon_rings(div.geometry[div[vpu_col].astype(str) == v].values)
# #             ax.add_collection(PolyCollection(rings, facecolor=cmap(i), alpha=0.25,
# #                                              edgecolor="0.55", linewidth=0.03))
# #     else:
# #         ax.add_collection(PolyCollection(polygon_rings(div.geometry.values),
# #                                          facecolor="0.92", edgecolor="0.55", linewidth=0.03))

# #     # Flowpaths: width scaled by stream order when available
# #     if order_col:
# #         orders = fp[order_col].fillna(1).astype(int)
# #         for o in sorted(orders.unique()):
# #             segs = line_segments(fp.geometry[orders == o].values)
# #             ax.add_collection(LineCollection(segs, colors="#1f5fa8",
# #                                              linewidths=0.05 + 0.12 * (o - 1), alpha=0.9))
# #     else:
# #         ax.add_collection(LineCollection(line_segments(fp.geometry.values),
# #                                          colors="#1f5fa8", linewidths=0.08))

# #     if gauges is not None and len(gauges):
# #         ax.scatter(gauges.geometry.x, gauges.geometry.y, s=0.6, c="#c0392b",
# #                    linewidths=0, label=f"USGS gauges (n={len(gauges):,})", zorder=5)
# #         ax.legend(loc="lower left", markerscale=12, frameon=False, fontsize=11)

# #     xmin, ymin, xmax, ymax = div.total_bounds
# #     ax.set_xlim(xmin, xmax)
# #     ax.set_ylim(ymin, ymax)
# #     ax.set_aspect("equal")
# #     ax.set_axis_off()
# #     ax.set_title(f"NextGen Hydrofabric v2.2 — CONUS  |  {len(div):,} divides, "
# #                  f"{len(fp):,} flowpaths", fontsize=15)

# #     t = time.time()
# #     fig.savefig(out, dpi=dpi, bbox_inches="tight")
# #     print(f"[saved] {out} ({time.time()-t:.0f} s)")
# #     if show:
# #         plt.show()
# #     else:
# #         plt.close(fig)
# #     return fig, ax


# # def main(argv=None):
# #     ap = argparse.ArgumentParser()
# #     ap.add_argument("--gpkg", default="conus_nextgen.gpkg")
# #     ap.add_argument("--out", default="conus_hydrofabric_v2.2.png")
# #     ap.add_argument("--dpi", type=int, default=400)
# #     ap.add_argument("--simplify", type=float, default=100.0)
# #     ap.add_argument("--min-order", type=int, default=0)
# #     args, _ = ap.parse_known_args(argv)  # ignores Jupyter's --f=kernel.json
# #     run_map(gpkg=args.gpkg, out=args.out, dpi=args.dpi,
# #             simplify=args.simplify, min_order=args.min_order,
# #             show="ipykernel" in sys.modules)


# # if __name__ == "__main__" and "ipykernel" not in sys.modules:
# #     main()  # command line only; in Jupyter call run_map(...) yourself



# """
# Map the full CONUS NextGen hydrofabric (v2.2): divides, flowpaths, gauged hydrolocations,
# with a zoomed detail panel (all stream orders, catchment boundaries, USGS gauges).

# Jupyter:
#     run_map(gpkg="/path/conus_nextgen.gpkg", min_order=3)
#     run_map(gpkg="/path/conus_nextgen.gpkg", min_order=3,
#             zoom_lonlat=(-75.4, 41.6, -74.3, 42.5), zoom_name="Upper Delaware River, NY")

# Command line:
#     python map_conus_hydrofabric.py --gpkg /path/conus_nextgen.gpkg --min-order 3

# Requirements:
#     pip install geopandas pyogrio pyarrow shapely matplotlib requests
# """

# import argparse
# import os
# import sys
# import tarfile
# import time

# import geopandas as gpd
# import matplotlib.pyplot as plt
# import numpy as np
# import pyogrio
# import requests
# from matplotlib.collections import LineCollection, PolyCollection
# from matplotlib.colors import LinearSegmentedColormap, to_rgb
# from matplotlib.lines import Line2D
# from matplotlib.patches import ConnectionPatch, Rectangle
# from shapely import get_coordinates, get_parts
# from shapely.geometry import box

# # CIROH community hydrofabric (v2.2 CONUS, used by NGIAB data preprocess).
# # The former Lynker-Spatial public URL now returns HTTP 403.
# HF_URL = ("https://communityhydrofabric.s3.us-east-1.amazonaws.com/"
#           "hydrofabrics/community/conus_nextgen.tar.gz")
# NGIAB_GPKG = os.path.expanduser("~/.ngiab/hydrofabric/v2.2/conus_nextgen.gpkg")
# CRS = "EPSG:5070"  # CONUS Albers (metres); native CRS of the v2.2 hydrofabric

# RIVER_CMAP = LinearSegmentedColormap.from_list("rivers", ["#2171b5", "#08519c", "#08306b"])  # strong Blues
# GAUGE_COLOR = "#d7191c"
# DIV_EDGE = "0.45"                                  # grey catchment edges (both panels)
# DIV_ALPHA = 0.40                                   # VPU fill opacity (both panels)
# ZOOM_LONLAT = (-75.4, 41.6, -74.3, 42.5)           # (lon_min, lat_min, lon_max, lat_max)
# ZOOM_NAME = "Upper Delaware River, NY"

# # style per panel: same look, sizes scaled to the map extent
# STYLE_CONUS = dict(div_lw=0.06, w0=0.15, dw=0.28, g_size=10, g_edge=0.4)
# STYLE_ZOOM = dict(div_lw=0.40, w0=0.60, dw=0.55, g_size=55, g_edge=1.0)


# def _stream(url, out):
#     print(f"[download] {url}")
#     with requests.get(url, stream=True, timeout=60) as r:
#         if r.status_code in (401, 403):
#             raise RuntimeError(f"Access denied (HTTP {r.status_code}) for {url}")
#         r.raise_for_status()
#         total = int(r.headers.get("content-length", 0))
#         done = 0
#         tmp = out + ".part"
#         with open(tmp, "wb") as f:
#             for chunk in r.iter_content(chunk_size=8 << 20):
#                 f.write(chunk)
#                 done += len(chunk)
#                 if total:
#                     print(f"\r  {done/1e9:6.2f} / {total/1e9:.2f} GB", end="")
#         print()
#         os.replace(tmp, out)


# def get_gpkg(gpkg):
#     """Return a path to conus_nextgen.gpkg: given path, NGIAB cache, or download."""
#     if os.path.exists(gpkg):
#         return gpkg
#     if os.path.exists(NGIAB_GPKG):
#         print(f"[found] NGIAB copy: {NGIAB_GPKG}")
#         return NGIAB_GPKG

#     out_dir = os.path.dirname(os.path.abspath(gpkg))
#     os.makedirs(out_dir, exist_ok=True)
#     tgz = os.path.join(out_dir, "conus_nextgen.tar.gz")
#     if not os.path.exists(tgz):
#         _stream(HF_URL, tgz)

#     print(f"[extract] {tgz}")
#     with tarfile.open(tgz, "r:gz") as tf:
#         members = [m for m in tf.getmembers() if m.name.endswith(".gpkg")]
#         if not members:
#             raise RuntimeError("No .gpkg found in archive")
#         m = members[0]
#         m.name = os.path.basename(m.name)  # flatten; avoid path traversal
#         tf.extract(m, out_dir)
#         extracted = os.path.join(out_dir, m.name)

#     if os.path.abspath(extracted) != os.path.abspath(gpkg):
#         os.replace(extracted, gpkg)
#     print(f"[ready] {gpkg}")
#     return gpkg


# def pick_layer(layers, *candidates):
#     names = {n.lower(): n for n in layers}
#     for c in candidates:
#         if c.lower() in names:
#             return names[c.lower()]
#     return None


# def read(gpkg, layer, columns=None, bbox=None):
#     t = time.time()
#     df = gpd.read_file(gpkg, layer=layer, engine="pyogrio",
#                        use_arrow=True, columns=columns, bbox=bbox)
#     if df.crs is not None and df.crs.to_string() != CRS:
#         df = df.to_crs(CRS)
#     print(f"[read] {layer}{' (zoom)' if bbox else ''}: {len(df):,} features ({time.time()-t:.0f} s)")
#     return df


# def polygon_rings(geoms):
#     """Exterior rings of all polygons as a list of (N,2) arrays."""
#     rings = []
#     for poly in get_parts(geoms):
#         if poly is None or poly.is_empty:
#             continue
#         rings.append(np.asarray(poly.exterior.coords)[:, :2])
#     return rings


# def line_segments(geoms):
#     """All linestring parts as a list of (N,2) arrays."""
#     return [get_coordinates(g) for g in get_parts(geoms)
#             if g is not None and not g.is_empty]


# def soften(color, amount=0.35):
#     """Blend a colour toward white for a softer pastel tone."""
#     r, g, b = to_rgb(color)
#     return (r + (1 - r) * amount, g + (1 - g) * amount, b + (1 - b) * amount)


# def add_scalebar(ax, length_km=500, x_frac=0.80, y_frac=0.05, color="0.25", fs=12):
#     x0, x1 = ax.get_xlim()
#     y0, y1 = ax.get_ylim()
#     xs, ys, L = x0 + x_frac * (x1 - x0), y0 + y_frac * (y1 - y0), length_km * 1000.0
#     ax.plot([xs, xs + L], [ys, ys], color=color, lw=2.5, solid_capstyle="butt", zorder=60)
#     for x in (xs, xs + L):
#         ax.plot([x, x], [ys - 0.008 * (y1 - y0), ys + 0.008 * (y1 - y0)], color=color, lw=1.4, zorder=60)
#     ax.text(xs + L / 2, ys + 0.016 * (y1 - y0), f"{length_km} km", color=color,
#             ha="center", va="bottom", fontsize=fs, zorder=60)


# def draw_divides(ax, div, vpu_col, vpu_colors, lw):
#     if vpu_col:
#         for v, col in vpu_colors.items():
#             sel = div[vpu_col].astype(str) == v
#             if sel.any():
#                 ax.add_collection(PolyCollection(polygon_rings(div.geometry[sel].values),
#                                                  facecolor=col, alpha=DIV_ALPHA, edgecolor=DIV_EDGE,
#                                                  linewidth=lw, rasterized=True, zorder=1))
#     else:
#         ax.add_collection(PolyCollection(polygon_rings(div.geometry.values), facecolor="0.94",
#                                          edgecolor=DIV_EDGE, linewidth=lw, rasterized=True, zorder=1))


# def draw_rivers(ax, fp, order_col, omin, omax, w0, dw):
#     """Strong Blues, colour and width scaled by stream order; returns legend handles."""
#     handles = []
#     orders = fp[order_col].fillna(1).astype(int)
#     for o in sorted(orders.unique()):
#         f = 0.0 if omax == omin else (o - omin) / (omax - omin)
#         color = RIVER_CMAP(min(max(f, 0), 1))
#         width = w0 + dw * (o - omin)
#         segs = line_segments(fp.geometry[orders == o].values)
#         ax.add_collection(LineCollection(segs, colors=[color], linewidths=width, alpha=1.0,
#                                          capstyle="round", rasterized=True, zorder=2 + o))
#         handles.append(Line2D([0], [0], color=color, lw=max(width * 2.5, 1.0), label=f"Order {o}"))
#     return handles


# def draw_gauges(ax, g, size, edge_lw):
#     pts = g.geometry.representative_point()
#     ax.scatter(pts.x, pts.y, s=size, c=GAUGE_COLOR, edgecolors="white",
#                linewidths=edge_lw, alpha=1.0, zorder=80)


# def gauge_handle(n, ms=8):
#     return Line2D([0], [0], marker="o", ls="none", markersize=ms, markerfacecolor=GAUGE_COLOR,
#                   markeredgecolor="white", label=f"USGS gauges (n={n:,})")


# def run_map(gpkg="conus_nextgen.gpkg", out="conus_hydrofabric_v2.2.png",
#             dpi=400, simplify=100.0, min_order=0, zoom_lonlat=ZOOM_LONLAT,
#             zoom_name=ZOOM_NAME, show=True):
#     """
#     gpkg        : path to conus_nextgen.gpkg (uses ~/.ngiab copy or downloads if missing)
#     out         : output PNG path
#     dpi         : output resolution
#     simplify    : simplification tolerance in metres for the CONUS map (0 = none)
#     min_order   : CONUS map: plot only flowpaths with stream order >= this (0 = all)
#     zoom_lonlat : (lon_min, lat_min, lon_max, lat_max) of the detail panel; None = no zoom
#     zoom_name   : title of the detail panel
#     show        : display the figure inline (Jupyter)
#     """
#     gpkg = get_gpkg(gpkg)

#     layers = [l[0] for l in pyogrio.list_layers(gpkg)]
#     print("[layers]", ", ".join(layers))
#     lyr_div = pick_layer(layers, "divides")
#     lyr_fp = pick_layer(layers, "flowpaths", "flowlines")
#     lyr_hl = pick_layer(layers, "hydrolocations")
#     if lyr_div is None or lyr_fp is None:
#         raise RuntimeError("divides/flowpaths layers not found")

#     # ---------- divides ----------
#     div_cols = [c for c in pyogrio.read_info(gpkg, layer=lyr_div)["fields"]
#                 if c.lower() in ("divide_id", "vpuid")]
#     div = read(gpkg, lyr_div, columns=div_cols)
#     if simplify > 0:
#         div["geometry"] = div.geometry.simplify(simplify, preserve_topology=True)

#     # ---------- flowpaths ----------
#     fp_fields = pyogrio.read_info(gpkg, layer=lyr_fp)["fields"]
#     order_col = next((c for c in fp_fields
#                       if c.lower() in ("order", "streamorder", "stream_order")), None)
#     fp = read(gpkg, lyr_fp, columns=[order_col] if order_col else None)
#     if min_order > 0 and order_col:
#         fp = fp[fp[order_col] >= min_order]
#         print(f"[filter] flowpaths with {order_col} >= {min_order}: {len(fp):,}")
#     if simplify > 0:
#         fp["geometry"] = fp.geometry.simplify(simplify, preserve_topology=False)

#     # ---------- gauges (USGS hydrolocations) ----------
#     gauges = None
#     if lyr_hl is not None:
#         hl = read(gpkg, lyr_hl)
#         src_col = next((c for c in hl.columns
#                         if c.lower() in ("hl_reference", "hl_source")), None)
#         if src_col is not None:
#             gauges = hl[hl[src_col].astype(str).str.contains("gage|usgs", case=False, na=False)]
#         else:
#             gauges = hl
#         gauges = gauges[~gauges.geometry.is_empty]
#         print(f"[gauges] {len(gauges):,}")

#     # VPU colours shared by both panels
#     vpu_col = next((c for c in div.columns if c.lower() == "vpuid"), None)
#     vpu_colors = {}
#     if vpu_col:
#         vpus = sorted(div[vpu_col].astype(str).unique())
#         cmap = plt.get_cmap("tab20", len(vpus))
#         vpu_colors = {v: soften(cmap(i), 0.35) for i, v in enumerate(vpus)}

#     # ---------- layout: CONUS map (left) + detail panel (right) ----------
#     fig = plt.figure(figsize=(28, 12.5))
#     fig.patch.set_facecolor("white")
#     ax = fig.add_axes([0.0, 0.0, 0.70, 0.94])
#     ax.set_facecolor("white")

#     # ---------- CONUS map (same style as the detail panel) ----------
#     S = STYLE_CONUS
#     draw_divides(ax, div, vpu_col, vpu_colors, lw=S["div_lw"])
#     legend_handles = []
#     if order_col:
#         orders_all = fp[order_col].fillna(1).astype(int)
#         legend_handles = draw_rivers(ax, fp, order_col, int(orders_all.min()), int(orders_all.max()),
#                                      w0=S["w0"], dw=S["dw"])
#     else:
#         ax.add_collection(LineCollection(line_segments(fp.geometry.values), colors="#08519c",
#                                          linewidths=S["w0"], rasterized=True, zorder=2))
#     if gauges is not None and len(gauges):
#         draw_gauges(ax, gauges, S["g_size"], S["g_edge"])
#         legend_handles.append(gauge_handle(len(gauges)))

#     xmin, ymin, xmax, ymax = div.total_bounds
#     ax.set_xlim(xmin, xmax)
#     ax.set_ylim(ymin, ymax)
#     ax.set_aspect("equal")
#     ax.set_xticks([]); ax.set_yticks([])
#     for sp in ax.spines.values():
#         sp.set_visible(False)

#     title = f"NextGen Hydrofabric v2.2 — CONUS\n{len(div):,} catchments · {len(fp):,} flowpaths"
#     if min_order > 0:
#         title += f" (stream order ≥ {min_order})"
#     ax.set_title(title, fontsize=17, fontweight="bold", color="0.15", pad=14)
#     leg = ax.legend(handles=legend_handles, loc="lower left", frameon=True, framealpha=0.92,
#                     edgecolor="0.85", fontsize=11, title="Stream order", title_fontsize=12,
#                     labelspacing=0.5, handlelength=2.6, borderpad=0.8)
#     leg.get_frame().set_linewidth(0.6)
#     add_scalebar(ax, 500)

#     # ---------- detail panel ----------
#     if zoom_lonlat is not None:
#         zb = gpd.GeoSeries([box(*zoom_lonlat)], crs="EPSG:4326").to_crs(CRS).total_bounds
#         zx0, zy0, zx1, zy1 = zb
#         bbox = (zx0, zy0, zx1, zy1)

#         div_z = read(gpkg, lyr_div, columns=div_cols, bbox=bbox)
#         fp_z = read(gpkg, lyr_fp, columns=[order_col] if order_col else None, bbox=bbox)
#         g_z = gauges.cx[zx0:zx1, zy0:zy1] if gauges is not None else None

#         # rectangle on the CONUS map
#         ax.add_patch(Rectangle((zx0, zy0), zx1 - zx0, zy1 - zy0, fill=False,
#                                edgecolor="0.1", linewidth=1.8, zorder=90))

#         # panel sized to the zoom box aspect, centred in the right-hand area
#         aspect = (zy1 - zy0) / (zx1 - zx0)
#         pw = 0.27
#         ph = min(0.80, pw * aspect * fig.get_figwidth() / fig.get_figheight())
#         pw = ph / (aspect * fig.get_figwidth() / fig.get_figheight())
#         axz = fig.add_axes([0.715 + (0.27 - pw) / 2, 0.08 + (0.80 - ph) / 2, pw, ph])
#         axz.set_facecolor("white")

#         Z = STYLE_ZOOM
#         draw_divides(axz, div_z, vpu_col, vpu_colors, lw=Z["div_lw"])
#         zh = []
#         if order_col and len(fp_z):
#             oz = fp_z[order_col].fillna(1).astype(int)
#             zh = draw_rivers(axz, fp_z, order_col, int(oz.min()), int(oz.max()), w0=Z["w0"], dw=Z["dw"])
#         if g_z is not None and len(g_z):
#             draw_gauges(axz, g_z, Z["g_size"], Z["g_edge"])
#             zh.append(gauge_handle(len(g_z)))

#         axz.set_xlim(zx0, zx1)
#         axz.set_ylim(zy0, zy1)
#         axz.set_aspect("equal")
#         axz.set_xticks([]); axz.set_yticks([])
#         for sp in axz.spines.values():
#             sp.set_edgecolor("0.1"); sp.set_linewidth(1.8)
#         axz.set_title(f"{zoom_name}\n{len(div_z):,} catchments · {len(fp_z):,} flowpaths (all orders)",
#                       fontsize=14, fontweight="bold", color="0.15", pad=10)
#         if zh:
#             lz = axz.legend(handles=zh, loc="lower left", frameon=True, framealpha=0.92,
#                             edgecolor="0.85", fontsize=10, title="Stream order",
#                             title_fontsize=11, labelspacing=0.4, handlelength=2.4)
#             lz.get_frame().set_linewidth(0.6)
#         width_km = (zx1 - zx0) / 1000.0
#         sb = int(round(width_km / 4 / 10.0)) * 10 or 10
#         add_scalebar(axz, sb, x_frac=0.62, y_frac=0.05, fs=11)

#         # connector lines: rectangle corners -> panel corners
#         for (xa, ya), (xb, yb) in (((zx1, zy1), (0, 1)), ((zx1, zy0), (0, 0))):
#             fig.add_artist(ConnectionPatch(xyA=(xa, ya), coordsA=ax.transData,
#                                            xyB=(xb, yb), coordsB=axz.transAxes,
#                                            color="0.1", linewidth=1.0, linestyle="--", zorder=95))

#     t = time.time()
#     fig.savefig(out, dpi=dpi, bbox_inches="tight", facecolor="white")
#     print(f"[saved] {out} ({time.time()-t:.0f} s)")
#     if show:
#         plt.show()
#     else:
#         plt.close(fig)
#     return fig, ax


# def main(argv=None):
#     ap = argparse.ArgumentParser()
#     ap.add_argument("--gpkg", default="conus_nextgen.gpkg")
#     ap.add_argument("--out", default="conus_hydrofabric_v2.2.png")
#     ap.add_argument("--dpi", type=int, default=400)
#     ap.add_argument("--simplify", type=float, default=100.0)
#     ap.add_argument("--min-order", type=int, default=0)
#     ap.add_argument("--zoom", type=float, nargs=4, default=list(ZOOM_LONLAT),
#                     metavar=("LON_MIN", "LAT_MIN", "LON_MAX", "LAT_MAX"))
#     ap.add_argument("--zoom-name", default=ZOOM_NAME)
#     args, _ = ap.parse_known_args(argv)  # ignores Jupyter's --f=kernel.json
#     run_map(gpkg=args.gpkg, out=args.out, dpi=args.dpi, simplify=args.simplify,
#             min_order=args.min_order, zoom_lonlat=tuple(args.zoom), zoom_name=args.zoom_name,
#             show="ipykernel" in sys.modules)


# if __name__ == "__main__" and "ipykernel" not in sys.modules:
#     main()  # command line only; in Jupyter call run_map(...) yourself


# run_map(gpkg="/path/with/space/conus_nextgen.gpkg", min_order=3)



















# """
# CONUS NextGen hydrofabric v2.2 map: cartopy basemap, divides by VPU, rivers by stream
# order, USGS gauges, and a zoom inset showing individual divides.

# Jupyter:
#     run_map()                                   # uses ~/.ngiab copy if present
#     run_map(gpkg="/path/conus_nextgen.gpkg", min_order=3, inset=(-71.6, -70.4, 44.4, 45.3))

# Requirements:
#     pip install geopandas pyogrio pyarrow shapely matplotlib cartopy pyproj requests
# """

# import argparse
# import os
# import sys
# import tarfile
# import time

# import cartopy.crs as ccrs
# import cartopy.feature as cfeature
# import geopandas as gpd
# import matplotlib.pyplot as plt
# import numpy as np
# import pyogrio
# import requests
# from matplotlib.collections import LineCollection, PolyCollection
# from matplotlib.lines import Line2D
# from matplotlib.patches import Rectangle
# from pyproj import Transformer
# from shapely import get_coordinates, get_parts

# # ---------------------------------------------------------------------------
# # Data source
# # ---------------------------------------------------------------------------
# HF_URL = ("https://communityhydrofabric.s3.us-east-1.amazonaws.com/"
#           "hydrofabrics/community/conus_nextgen.tar.gz")
# NGIAB_GPKG = os.path.expanduser("~/.ngiab/hydrofabric/v2.2/conus_nextgen.gpkg")
# CRS = "EPSG:5070"

# # EPSG:5070 (NAD83 / CONUS Albers) expressed as a cartopy projection, so the
# # hydrofabric is drawn in its native coordinates with no reprojection.
# ALBERS = ccrs.AlbersEqualArea(central_longitude=-96.0, central_latitude=23.0,
#                               false_easting=0.0, false_northing=0.0,
#                               standard_parallels=(29.5, 45.5),
#                               globe=ccrs.Globe(ellipse="GRS80"))

# # ---------------------------------------------------------------------------
# # Style (basemap matches the KGE map: whitesmoke land, lightblue ocean, grey states)
# # ---------------------------------------------------------------------------
# LAND = "whitesmoke"
# OCEAN = "lightblue"
# STATE_EDGE = "gray"
# VPU_PALETTE = ["#e8d5b7", "#cfe3c3", "#f3d1c8", "#d9d2e9", "#fbe7a1", "#c8e0e8",
#                "#e6cfe0", "#d6e6b8", "#f6dcb2", "#cbd8ea", "#efd0d0", "#d8e8d0",
#                "#ead9c4", "#d0dcd8", "#f0e0c0", "#dcd0e8", "#cfe6dd", "#f2d6bd",
#                "#d4dce8", "#e9e2b8", "#e0cfc8"]
# RIVER_CMAP = plt.get_cmap("Blues")
# GAUGE_COLOR = "red"


# # ---------------------------------------------------------------------------
# # I/O
# # ---------------------------------------------------------------------------
# def _stream(url, out):
#     print(f"[download] {url}")
#     with requests.get(url, stream=True, timeout=60) as r:
#         if r.status_code in (401, 403):
#             raise RuntimeError(f"Access denied (HTTP {r.status_code}) for {url}")
#         r.raise_for_status()
#         total = int(r.headers.get("content-length", 0))
#         done = 0
#         tmp = out + ".part"
#         with open(tmp, "wb") as f:
#             for chunk in r.iter_content(chunk_size=8 << 20):
#                 f.write(chunk)
#                 done += len(chunk)
#                 if total:
#                     print(f"\r  {done/1e9:6.2f} / {total/1e9:.2f} GB", end="")
#         print()
#         os.replace(tmp, out)


# def get_gpkg(gpkg):
#     """Return a path to conus_nextgen.gpkg: given path, NGIAB cache, or download."""
#     if os.path.exists(gpkg):
#         return gpkg
#     if os.path.exists(NGIAB_GPKG):
#         print(f"[found] NGIAB copy: {NGIAB_GPKG}")
#         return NGIAB_GPKG
#     out_dir = os.path.dirname(os.path.abspath(gpkg))
#     os.makedirs(out_dir, exist_ok=True)
#     tgz = os.path.join(out_dir, "conus_nextgen.tar.gz")
#     if not os.path.exists(tgz):
#         _stream(HF_URL, tgz)
#     print(f"[extract] {tgz}")
#     with tarfile.open(tgz, "r:gz") as tf:
#         members = [m for m in tf.getmembers() if m.name.endswith(".gpkg")]
#         if not members:
#             raise RuntimeError("No .gpkg found in archive")
#         m = members[0]
#         m.name = os.path.basename(m.name)
#         tf.extract(m, out_dir)
#         extracted = os.path.join(out_dir, m.name)
#     if os.path.abspath(extracted) != os.path.abspath(gpkg):
#         os.replace(extracted, gpkg)
#     print(f"[ready] {gpkg}")
#     return gpkg


# def pick_layer(layers, *candidates):
#     names = {n.lower(): n for n in layers}
#     for c in candidates:
#         if c.lower() in names:
#             return names[c.lower()]
#     return None


# def read(gpkg, layer, columns=None):
#     t = time.time()
#     df = gpd.read_file(gpkg, layer=layer, engine="pyogrio", use_arrow=True, columns=columns)
#     if df.crs is not None and df.crs.to_string() != CRS:
#         df = df.to_crs(CRS)
#     print(f"[read] {layer}: {len(df):,} features ({time.time()-t:.0f} s)")
#     return df


# # ---------------------------------------------------------------------------
# # Geometry -> matplotlib collections
# # ---------------------------------------------------------------------------
# def polygon_rings(geoms):
#     rings = []
#     for poly in get_parts(geoms):
#         if poly is None or poly.is_empty:
#             continue
#         rings.append(np.asarray(poly.exterior.coords)[:, :2])
#     return rings


# def line_segments(geoms):
#     return [get_coordinates(g) for g in get_parts(geoms) if g is not None and not g.is_empty]


# def river_style(order, o_min, o_max, inset=False):
#     """Colour (light -> dark blue) and width increasing with stream order."""
#     f = 0.0 if o_max == o_min else (order - o_min) / (o_max - o_min)
#     color = RIVER_CMAP(0.45 + 0.55 * f)
#     width = (0.25 + 1.6 * f ** 1.4) if inset else (0.08 + 1.1 * f ** 1.6)
#     return color, width


# def _load_features(detail):
#     """Natural Earth features; geometries are loaded now so download errors surface here."""
#     feats = {
#         "ocean": cfeature.OCEAN.with_scale(detail),
#         "land": cfeature.LAND.with_scale(detail),
#         "lakes": cfeature.LAKES.with_scale(detail),
#         "borders": cfeature.BORDERS.with_scale(detail),
#         "coast": cfeature.COASTLINE.with_scale(detail),
#         "states": cfeature.STATES.with_scale(detail),
#     }
#     for f in feats.values():
#         next(iter(f.geometries()))
#     return feats


# def add_basemap(ax, detail="50m"):
#     feats = None
#     for d in dict.fromkeys([detail, "110m"]):
#         try:
#             feats = _load_features(d)
#             break
#         except Exception as e:
#             print(f"[warn] Natural Earth {d} unavailable: {e}")
#     if feats is None:
#         ax.set_facecolor(LAND)
#         return False
#     ax.add_feature(feats["ocean"], facecolor=OCEAN, edgecolor="none", zorder=0)
#     ax.add_feature(feats["land"], facecolor=LAND, edgecolor="none", zorder=0)
#     ax.add_feature(feats["lakes"], facecolor=OCEAN, edgecolor="none", zorder=3)
#     ax.add_feature(feats["borders"], edgecolor="0.35", linewidth=0.6, zorder=6)
#     ax.add_feature(feats["coast"], edgecolor="0.35", linewidth=0.6, zorder=6)
#     ax.add_feature(feats["states"], edgecolor=STATE_EDGE, facecolor="none",
#                    linewidth=0.5, zorder=6)
#     return True


# def draw_divides(ax, div, vpu_col, colors, edge, lw, alpha):
#     if vpu_col:
#         for v, sub in div.groupby(vpu_col):
#             ax.add_collection(PolyCollection(
#                 polygon_rings(sub.geometry.values), facecolor=colors[str(v)],
#                 edgecolor=edge, linewidth=lw, alpha=alpha, transform=ax.transData, zorder=2))
#     else:
#         ax.add_collection(PolyCollection(
#             polygon_rings(div.geometry.values), facecolor=VPU_PALETTE[0],
#             edgecolor=edge, linewidth=lw, alpha=alpha, transform=ax.transData, zorder=2))


# def draw_rivers(ax, fp, order_col, o_min, o_max, inset=False):
#     if order_col is None:
#         ax.add_collection(LineCollection(line_segments(fp.geometry.values),
#                                          colors=RIVER_CMAP(0.75), linewidths=0.2,
#                                          transform=ax.transData, zorder=4))
#         return
#     orders = fp[order_col].fillna(1).astype(int)
#     for o in sorted(orders.unique()):  # low orders first, big rivers on top
#         c, w = river_style(o, o_min, o_max, inset)
#         ax.add_collection(LineCollection(line_segments(fp.geometry[orders == o].values),
#                                          colors=[c], linewidths=w, capstyle="round",
#                                          joinstyle="round", transform=ax.transData,
#                                          zorder=4))


# # ---------------------------------------------------------------------------
# # Main map
# # ---------------------------------------------------------------------------
# def run_map(gpkg="conus_nextgen.gpkg", out="conus_hydrofabric_v2.2.png", dpi=300,
#             simplify=150.0, min_order=3, show_gauges=True,
#             inset=(-71.6, -70.4, 44.4, 45.3), basemap_detail="50m", show=True):
#     """
#     gpkg           : path to conus_nextgen.gpkg (uses ~/.ngiab copy or downloads if missing)
#     out            : output PNG path
#     dpi            : output resolution
#     simplify       : main-map simplification tolerance in metres (inset is unsimplified)
#     min_order      : main-map rivers with stream order >= this (inset shows all orders)
#     show_gauges    : plot USGS gauge hydrolocations
#     inset          : (lon_min, lon_max, lat_min, lat_max) zoom window, or None
#                      default = headwaters around USGS 01052500 (Diamond River, NH)
#     basemap_detail : Natural Earth scale "110m", "50m" or "10m"
#     show           : display inline (Jupyter)
#     """
#     gpkg = get_gpkg(gpkg)
#     layers = [l[0] for l in pyogrio.list_layers(gpkg)]
#     lyr_div = pick_layer(layers, "divides")
#     lyr_fp = pick_layer(layers, "flowpaths", "flowlines")
#     lyr_hl = pick_layer(layers, "hydrolocations")

#     # --- divides
#     div_fields = pyogrio.read_info(gpkg, layer=lyr_div)["fields"]
#     vpu_col = next((c for c in div_fields if c.lower() in ("vpuid", "vpu", "vpu_id")), None)
#     div = read(gpkg, lyr_div, columns=[vpu_col] if vpu_col else [])

#     # --- flowpaths
#     fp_fields = pyogrio.read_info(gpkg, layer=lyr_fp)["fields"]
#     order_col = next((c for c in fp_fields
#                       if c.lower() in ("order", "streamorder", "stream_order")), None)
#     fp_all = read(gpkg, lyr_fp, columns=[order_col] if order_col else [])
#     if order_col:
#         o_vals = fp_all[order_col].dropna().astype(int)
#         o_min_all, o_max = int(o_vals.min()), int(o_vals.max())
#         fp = fp_all[fp_all[order_col] >= min_order].copy()
#         print(f"[filter] main map: {order_col} >= {min_order}: {len(fp):,} flowpaths")
#     else:
#         o_min_all = o_max = 1
#         fp = fp_all.copy()

#     # --- gauges
#     gauges = None
#     if show_gauges and lyr_hl:
#         hl = read(gpkg, lyr_hl)
#         src = next((c for c in hl.columns if c.lower() in ("hl_reference", "hl_source")), None)
#         gauges = hl[hl[src].astype(str).str.contains("gage|usgs", case=False, na=False)] if src else hl
#         gauges = gauges[~gauges.geometry.duplicated()]
#         print(f"[gauges] {len(gauges):,}")

#     # --- VPU colours
#     if vpu_col:
#         vpus = sorted(div[vpu_col].astype(str).unique())
#         colors = {v: VPU_PALETTE[i % len(VPU_PALETTE)] for i, v in enumerate(vpus)}
#     else:
#         colors = {}

#     # --- inset subsets (unsimplified), taken before simplification
#     box = None
#     if inset is not None:
#         tr = Transformer.from_crs("EPSG:4326", CRS, always_xy=True)
#         lon0, lon1, lat0, lat1 = inset
#         xs, ys = tr.transform([lon0, lon1, lon0, lon1], [lat0, lat0, lat1, lat1])
#         box = (min(xs), max(xs), min(ys), max(ys))
#         div_in = div.cx[box[0]:box[1], box[2]:box[3]]
#         fp_in = fp_all.cx[box[0]:box[1], box[2]:box[3]]
#         g_in = gauges.cx[box[0]:box[1], box[2]:box[3]] if gauges is not None else None

#     t = time.time()
#     if simplify > 0:
#         div["geometry"] = div.geometry.simplify(simplify, preserve_topology=True)
#         fp["geometry"] = fp.geometry.simplify(simplify, preserve_topology=False)
#         print(f"[simplify] {time.time()-t:.0f} s")

#     # ------------------------------------------------------------------ figure
#     plt.rcParams.update({"font.family": "DejaVu Sans"})
#     fig = plt.figure(figsize=(18, 8), facecolor="white")
#     ax = fig.add_axes([0.01, 0.06, 0.74, 0.86], projection=ALBERS)
#     xmin, ymin, xmax, ymax = div.total_bounds
#     pad = 0.015 * (xmax - xmin)
#     ax.set_extent([xmin - pad, xmax + pad, ymin - pad, ymax + pad], crs=ALBERS)
#     add_basemap(ax, basemap_detail)

#     t = time.time()
#     draw_divides(ax, div, vpu_col, colors, edge=(1, 1, 1, 0.35), lw=0.04, alpha=0.95)
#     draw_rivers(ax, fp, order_col, min_order, o_max)
#     if gauges is not None and len(gauges):
#         ax.scatter(gauges.geometry.x, gauges.geometry.y, s=2, c=GAUGE_COLOR,
#                    linewidths=0.01, alpha=0.8, transform=ALBERS, zorder=7)
#     print(f"[draw] main map {time.time()-t:.0f} s")
#     ax.spines["geo"].set_edgecolor("0.6")

#     if box is not None:
#         ax.add_patch(Rectangle((box[0], box[2]), box[1] - box[0], box[3] - box[2],
#                                fill=False, edgecolor="black", linewidth=1.3,
#                                transform=ALBERS, zorder=8))

#     # Title block
#     fig.text(0.15, 0.955, "NextGen Hydrofabric v2.2 — Contiguous United States",
#              fontsize=21, weight="bold", color="0.12")
#     fig.text(0.15, 0.925,
#              f"{len(div):,} divides (catchments)  ·  {len(fp_all):,} flowpaths  ·  "
#              f"{len(gauges) if gauges is not None else 0:,} USGS gauge hydrolocations",
#              fontsize=12.5, color="0.35")

#     # ------------------------------------------------------------------ inset
#     if box is not None:
#         axi = fig.add_axes([0.765, 0.43, 0.22, 0.46], projection=ALBERS)
#         axi.set_extent([box[0], box[1], box[2], box[3]], crs=ALBERS)
#         axi.set_facecolor(LAND)
#         draw_divides(axi, div_in, vpu_col, colors, edge="0.25", lw=0.45, alpha=1.0)
#         draw_rivers(axi, fp_in, order_col, o_min_all, o_max, inset=True)
#         if g_in is not None and len(g_in):
#             axi.scatter(g_in.geometry.x, g_in.geometry.y, s=38, c=GAUGE_COLOR,
#                         edgecolors="white", linewidths=0.9, transform=ALBERS, zorder=7)
#         axi.spines["geo"].set_edgecolor("black")
#         axi.spines["geo"].set_linewidth(1.3)
#         axi.set_title(f"Selected region exmpale: {len(div_in):,} divides, all stream orders",
#                       fontsize=11, color="0.25", loc="left", pad=6)
#         # scale bar (10 km)
#         sx = box[0] + 0.06 * (box[1] - box[0])
#         sy = box[2] + 0.05 * (box[3] - box[2])
#         axi.plot([sx, sx + 10_000], [sy, sy], color="black", lw=3, transform=ALBERS,
#                  zorder=9, solid_capstyle="butt")
#         axi.text(sx + 5_000, sy + 0.025 * (box[3] - box[2]), "10 km", ha="center",
#                  fontsize=9, transform=ALBERS, zorder=9)

#     # ------------------------------------------------------------------ legend
#     handles = []
#     if order_col:
#         for o in sorted({min_order, (min_order + o_max) // 2, o_max}):
#             c, w = river_style(o, min_order, o_max)
#             handles.append(Line2D([], [], color=c, lw=max(w * 2.2, 0.8),
#                                   label=f"Stream order {o}"))
#     else:
#         handles.append(Line2D([], [], color=RIVER_CMAP(0.75), lw=1, label="Flowpaths"))
#     handles.append(Line2D([], [], color="none", marker="s", markersize=11,
#                           markerfacecolor=VPU_PALETTE[0], markeredgecolor="0.4",
#                           label="Divides (coloured by VPU)" if vpu_col else "Divides"))
#     if gauges is not None and len(gauges):
#         handles.append(Line2D([], [], color="none", marker="o", markersize=6,
#                               markerfacecolor=GAUGE_COLOR, markeredgecolor="white",
#                               label="USGS gauge"))
#     if box is not None:
#         handles.append(Rectangle((0, 0), 1, 1, fill=False, edgecolor="black",
#                                  linewidth=1.3, label="Zoom area"))
#     fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.765, 0.40),
#                frameon=False, fontsize=11.5, handlelength=2.6, labelspacing=0.9,
#                title="Legend", title_fontproperties={"weight": "bold", "size": 12.5},
#                alignment="left")

#     fig.text(0.765, 0.07,
#              "Hydrofabric: NOAA OWP / Lynker v2.2 (CIROH community copy)\n"
#              "Basemap: Natural Earth  ·  Projection: CONUS Albers (EPSG:5070)",
#              fontsize=9, color="0.45", va="bottom")

#     # t = time.time()
#     # fig.savefig(out, dpi=dpi, facecolor="white")
#     # print(f"[saved] {out} ({time.time()-t:.0f} s)")
#     # if show:
#     #     plt.show()
#     # else:
#     #     plt.close(fig)
#     # return fig


# def main(argv=None):
#     ap = argparse.ArgumentParser()
#     ap.add_argument("--gpkg", default="conus_nextgen.gpkg")
#     ap.add_argument("--out", default="conus_hydrofabric_v2.2.png")
#     ap.add_argument("--dpi", type=int, default=300)
#     ap.add_argument("--simplify", type=float, default=150.0)
#     ap.add_argument("--min-order", type=int, default=3)
#     ap.add_argument("--no-gauges", action="store_true")
#     ap.add_argument("--no-inset", action="store_true")
#     args, _ = ap.parse_known_args(argv)
#     run_map(gpkg=args.gpkg, out=args.out, dpi=args.dpi, simplify=args.simplify,
#             min_order=args.min_order, show_gauges=not args.no_gauges,
#             inset=None if args.no_inset else (-71.6, -70.4, 44.4, 45.3), show=False)


# if __name__ == "__main__" and "ipykernel" not in sys.modules:
#     main()

# run_map()