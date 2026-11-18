"""Extract routed NextGen streamflow at interior (ungauged) USGS gauges for all scenarios.

For every row of interior_gauges.csv (outlet_gage, interior_gage, flowpath):
  - skips interior gauges that are themselves training/evaluation gauges (not ungauged)
  - reads the t-route stream output of the outlet basin at that flowpath, for each scenario,
    and averages the 5-min flow to daily means (m3/s)
  - reads the USGS observation from obs_cache_interior/<interior_gage>.csv (m3/s)
  - computes the interior drainage area and its share of the outlet drainage area from the
    basin hydrofabric (.gpkg)
Outlet (gauged) daily flow is taken from results/troute_<scen>_gauges.nc, the USGS
observations from results/usgs_obs_gauges.nc and NWM v3.0 from results/nwm_gauges.nc.

Output: <out> (.npz) with dates, interior and outlet series, drainage areas and shares.
Usage:  python NeuralNGEN/scripts/export_ungauged.py --out NeuralNGEN/results/ungauged.npz
"""
import argparse, glob, os, re, sqlite3
import numpy as np
import pandas as pd
import xarray as xr

ROOT = "/bighome/hdagne1"
SCEN = {"MSE": "mse", "CRPS-Q": "fdc", "CRPS-dQ": "rfl", "CRPS-Q+dQ": "all"}
DATES = pd.date_range("2018-01-01", "2023-01-31", freq="D")


def gid(x):
    return str(int(x)).zfill(8)


def daily(series_5min, times):
    s = pd.Series(series_5min, index=pd.DatetimeIndex(times) - pd.Timedelta(minutes=5))
    return s.resample("D").mean().reindex(DATES).values


def drainage_area(gpkg, flowpaths):
    """Total upstream drainage area (km2) of each flowpath, from the hydrofabric geopackage."""
    con = sqlite3.connect(gpkg)
    tables = set(pd.read_sql("SELECT name FROM sqlite_master WHERE type='table'", con)["name"])
    fp = pd.read_sql("SELECT * FROM flowpaths", con) if "flowpaths" in tables else None
    out = {}
    if fp is not None and "tot_drainage_areasqkm" in fp.columns:
        a = dict(zip(fp["id"], fp["tot_drainage_areasqkm"]))
        out = {f: a.get(f"wb-{f}", np.nan) for f in flowpaths}
    if not out or np.all(np.isnan(list(out.values()))):
        # accumulate divide areas along the network: wb -> nex -> wb
        dv = pd.read_sql("SELECT * FROM divides", con)
        area = dict(zip(dv["divide_id"].str.replace("cat-", "wb-"), dv["areasqkm"]))
        to = dict(zip(fp["id"], fp["toid"]))
        if "nexus" in tables:
            nx = pd.read_sql("SELECT * FROM nexus", con)
            to.update(dict(zip(nx["id"], nx["toid"])))
        up = {}
        for w in fp["id"]:
            node, seen = w, set()
            while isinstance(node, str) and node not in seen:
                seen.add(node)
                if node.startswith("wb-"):
                    up[node] = up.get(node, 0.0) + area.get(w, 0.0)
                node = to.get(node)
        out = {f: up.get(f"wb-{f}", np.nan) for f in flowpaths}
    con.close()
    return out


def main():
    global ROOT
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="/bighome/hdagne1/NeuralNGEN/results/ungauged.npz")
    p.add_argument("--min_days", type=int, default=365)
    p.add_argument("--root", default=ROOT)
    a = p.parse_args()
    ROOT = a.root

    ig = pd.read_csv(f"{ROOT}/NeuralNGEN/interior_gauges.csv")
    ig["outlet"], ig["interior"] = ig.outlet_gage.map(gid), ig.interior_gage.map(gid)
    res = f"{ROOT}/NeuralNGEN/results"
    trained = set(xr.open_dataset(f"{res}/troute_all_gauges.nc").gauge.values.astype(str))
    bl = f"{ROOT}/NeuralNGEN/basin_lists/ready_basins_filtered_updated.txt"
    if os.path.exists(bl):
        trained |= set(re.findall(r"\d{8}", open(bl).read()))
    n0 = len(ig)
    ig = ig[~ig.interior.isin(trained)].drop_duplicates("interior").reset_index(drop=True)
    print(f"{n0} interior gauges; {len(ig)} are ungauged (not training/evaluation gauges)")

    rows, sim = [], {m: [] for m in SCEN}
    for k, (outlet, grp) in enumerate(ig.groupby("outlet"), 1):
        base = f"{ROOT}/Data/CAMELS_US_ngiab_full/gage-{outlet}"
        gpkg = (glob.glob(f"{base}/config/*.gpkg") + glob.glob(f"{base}/**/*.gpkg", recursive=True))
        try:
            fps = grp.flowpath.astype(int).tolist()
            area = drainage_area(gpkg[0], fps) if gpkg else {}
            series = {}
            for m, s in SCEN.items():
                f = f"{base}/outputs/troute_{s}_stream/troute_output_201801010000.nc"
                with xr.open_dataset(f) as tr:
                    have = [x for x in fps if x in set(tr.feature_id.values)]
                    q = tr.flow.sel(feature_id=have).values
                    t = tr.time.values
                series[m] = {fp: daily(q[i], t) for i, fp in enumerate(have)}
            outlet_area = None
            if gpkg:
                con = sqlite3.connect(gpkg[0])
                try:
                    outlet_area = pd.read_sql("SELECT areasqkm FROM divides", con)["areasqkm"].sum()
                finally:
                    con.close()
            for _, r in grp.iterrows():
                fp = int(r.flowpath)
                csv = f"{ROOT}/NeuralNGEN/obs_cache_interior/{r.interior}.csv"
                if not os.path.exists(csv) or any(fp not in series[m] for m in SCEN):
                    continue
                o = pd.read_csv(csv, parse_dates=["datetime"]).set_index("datetime")["Q_m3s"]
                obs = o.groupby(o.index.normalize()).mean().reindex(DATES).values
                if np.sum(np.isfinite(obs)) < a.min_days:
                    continue
                ai = area.get(fp, np.nan)
                rows.append(dict(interior=r.interior, outlet=outlet, flowpath=fp, area_km2=ai,
                                 share=ai / outlet_area if outlet_area else np.nan, obs=obs))
                for m in SCEN:
                    sim[m].append(series[m][fp])
        except Exception as e:
            print(f"  {outlet}: skipped ({e})")
        if k % 20 == 0:
            print(f"  {k}/{ig.outlet.nunique()} outlet basins, {len(rows)} interior gauges so far")

    # outlets: routed NextGen, USGS and NWM, daily
    outlets = sorted({r["outlet"] for r in rows})
    obs_o = xr.open_dataset(f"{res}/usgs_obs_gauges.nc").flow
    nwm = xr.open_dataset(f"{res}/nwm_gauges.nc").flow
    out = {"dates": DATES.values.astype("datetime64[D]"),
           "interior": np.array([r["interior"] for r in rows]),
           "outlet_of": np.array([r["outlet"] for r in rows]),
           "flowpath": np.array([r["flowpath"] for r in rows]),
           "area_km2": np.array([r["area_km2"] for r in rows], float),
           "share": np.array([r["share"] for r in rows], float),
           "obs": np.array([r["obs"] for r in rows], np.float32),
           "outlets": np.array(outlets)}
    for m, s in SCEN.items():
        out[f"sim_{m}"] = np.array(sim[m], np.float32)
        g = xr.open_dataset(f"{res}/troute_{s}_gauges.nc").flow
        out[f"out_sim_{m}"] = np.array([daily(g.sel(gauge=o).values, g.time.values)
                                        if o in g.gauge else np.full(len(DATES), np.nan)
                                        for o in outlets], np.float32)
    ser = lambda da, o: (da.sel(gauge=o).to_series().resample("D").mean().reindex(DATES).values
                         if o in da.gauge else np.full(len(DATES), np.nan))
    out["out_obs"] = np.array([ser(obs_o, o) for o in outlets], np.float32)
    out["out_nwm"] = np.array([ser(nwm, o) for o in outlets], np.float32)
    ds = xr.open_dataset(f"{res}/usgs_obs_gauges.nc")
    out["out_lat"] = np.array([float(ds.lat.sel(gauge=o)) if o in ds.gauge else np.nan for o in outlets])
    out["out_lon"] = np.array([float(ds.lon.sel(gauge=o)) if o in ds.gauge else np.nan for o in outlets])
    np.savez_compressed(a.out, **out)
    print(f"saved {a.out}: {len(rows)} ungauged interior gauges in {len(outlets)} basins")


if __name__ == "__main__":
    main()