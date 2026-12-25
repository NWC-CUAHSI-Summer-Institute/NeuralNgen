"""Tests of the daily LSTM, the scenario losses (Eqs. 4-11), the batcher, training, evaluation and the BMI,
on synthetic data. Run from the repository root:  python tests/test_v6.py"""
import os, sqlite3, sys, tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.losses.scenario_losses import scenario_loss, gauge_terms
from src.losses.scoring_rules_Vrugt import crps_rule
from src.models.catchment_lstm import CatchmentLSTM
from main import Config

torch.manual_seed(0)
rng = np.random.default_rng(0)

# ---- 1. Eq. 9 (kernel form) equals Eq. 8 (integral of the squared CDF difference)
for _ in range(20):
    C = int(rng.integers(2, 9))
    y = torch.tensor(rng.gamma(2, 1.5, C), dtype=torch.float64)
    a = torch.tensor(rng.random(C) + 0.1, dtype=torch.float64); a = a / a.sum()
    o = torch.tensor(float(rng.gamma(2, 1.5)), dtype=torch.float64)
    kernel = crps_rule(y[None], a[None], o[None]).item()
    z = np.linspace(-1, 40, 400001)
    F = (a.numpy()[None, :] * (y.numpy()[None, :] <= z[:, None])).sum(1)
    integral = np.trapezoid((F - (o.item() <= z)) ** 2, z)
    assert abs(kernel - integral) < 2e-3, (kernel, integral)
print("1  Eq. 9 equals Eq. 8 (numerical integral): ok")

# ---- 2. Eq. 10 gradient
C = 7
y = torch.tensor(rng.gamma(2, 1.5, C), requires_grad=True)
a = torch.tensor(rng.random(C) + 0.1); a = a / a.sum()
o = torch.tensor([2.3])
crps_rule(y[None], a[None], o).sum().backward()
yd, ad = y.detach().numpy(), a.numpy()
Fbar = np.array([(ad * (yd < yd[c])).sum() + 0.5 * ad[c] for c in range(C)])
g = 2 * ad * ((yd > o.item()).astype(float) - Fbar)
assert np.allclose(y.grad.numpy(), g, atol=1e-6), (y.grad.numpy(), g)
print("2  Eq. 10 gradient matches autograd: ok")

# ---- 3. losses against hand computation, including day t0 and missing observations
G, Cn, Tb = 2, [4, 3], 6
yc = [torch.tensor(rng.gamma(2, 1, (c, Tb + 1)), dtype=torch.float32, requires_grad=True) for c in Cn]
al = [torch.tensor(rng.random(c) + 0.2, dtype=torch.float32) for c in Cn]; al = [x / x.sum() for x in al]
yg = torch.tensor(rng.gamma(2, 1, (G, Tb + 1)), dtype=torch.float32)
yg[0, 3] = float("nan")
def manual(kind):
    q, dq = [], []
    for i in range(G):
        yb = (al[i][:, None] * yc[i]).sum(0).detach().numpy(); o = yg[i].numpy()
        for t in range(1, Tb + 1):
            if not np.isnan(o[t]):
                e = yb[t] - o[t]; q.append(e * e if kind == "mse" else abs(e))
            if not np.isnan(o[t]) and not np.isnan(o[t - 1]):
                e = (yb[t] - yb[t - 1]) - (o[t] - o[t - 1]); dq.append(e * e if kind == "mse" else abs(e))
    return np.mean(q), np.mean(dq)
for lt, kind, use in [("mse", "mse", "q"), ("mae_q", "mae", "q"), ("mae_qdq", "mae", "qdq")]:
    L, _ = scenario_loss(lt, yc, al, yg, 1.0, 1.0)
    q, dq = manual(kind)
    exp = q if use == "q" else q + dq
    assert abs(L.item() - exp) < 1e-5, (lt, L.item(), exp)
Lq, _ = scenario_loss("crps_q", yc, al, yg)
Ldq, _ = scenario_loss("crps_dq", yc, al, yg)
Lqdq, _ = scenario_loss("crps_qdq", yc, al, yg, 1.0, 1.0)
assert abs(Lqdq.item() - (Lq.item() + Ldq.item())) < 1e-5
# CRPS-Q by hand
vals = []
for i in range(G):
    for t in range(1, Tb + 1):
        o = yg[i, t].item()
        if np.isnan(o): continue
        y_, a_ = yc[i][:, t].detach().numpy(), al[i].numpy()
        vals.append((a_ * abs(y_ - o)).sum() - 0.5 * (a_[:, None] * a_[None, :] * abs(y_[:, None] - y_[None, :])).sum())
assert abs(Lq.item() - np.mean(vals)) < 1e-5
# one catchment: CRPS equals the absolute error (MAE)
one = [torch.tensor(rng.gamma(2, 1, (1, Tb + 1)), dtype=torch.float32)]
L1, _ = scenario_loss("crps_q", one, [torch.ones(1)], yg[:1]); L2, _ = scenario_loss("mae_q", one, [torch.ones(1)], yg[:1])
assert abs(L1.item() - L2.item()) < 1e-6
Lqdq.backward()
assert all(torch.isfinite(c.grad).all() for c in yc)
print("3  Eqs. 5, 6a, 6c, 11a-c against hand computation, missing observations, one-catchment case: ok")

# ---- 4. LSTM: whole sequence equals day-by-day steps (what the BMI does)
m = CatchmentLSTM(8, 5, hidden_size=16, num_layers=2, dropout_p=0.2, y_mean=1.0, y_std=2.0).eval()
xd, xs = torch.randn(3, 40, 8), torch.randn(3, 5)
full = m(xd, xs); st = None; steps = []
for t in range(40):
    yv, st = m.forward_step(xd[:, t], xs, st); steps.append(yv)
assert torch.allclose(full, torch.stack(steps, 1), atol=1e-5)
print("4  forward equals forward_step day by day: ok")

# ---- 5. synthetic gauges: batcher, training of every scenario, evaluation, BMI
root = Path(tempfile.mkdtemp())
dyn_names = ["APCP_surface", "DLWRF_surface", "DSWRF_surface", "PRES_surface",
             "SPFH_2maboveground", "TMP_2maboveground", "UGRD_10maboveground", "VGRD_10maboveground"]
stat_names = ["mean.elevation", "mean.slope", "mean.impervious"]
hours = pd.date_range("2000-01-01", "2004-12-31 23:00", freq="h")
gauges = {"01000001": 6, "01000002": 8, "01000003": 5}
for gid, C in gauges.items():
    d = root / f"gage-{gid}"; (d / "forcings").mkdir(parents=True); (d / "config").mkdir()
    t = hours.values.astype("datetime64[s]").astype(np.int64)
    ds = xr.Dataset({"ids": (("catchment-id",), np.array([f"cat-{i}" for i in range(C)])),
                     "Time": (("catchment-id", "time"), np.tile(t, (C, 1)))})
    base = rng.gamma(0.5, 1.0, (C, len(hours))).astype(np.float32)
    for k, v in enumerate(dyn_names):
        ds[v] = (("catchment-id", "time"), base * (k + 1) + rng.normal(0, 0.1, base.shape).astype(np.float32))
    ds.to_netcdf(d / "forcings" / "forcings.nc")
    con = sqlite3.connect(d / "config" / f"gage-{gid}_subset.gpkg")
    pd.DataFrame({"divide_id": [f"cat-{i}" for i in range(C)], "areasqkm": rng.uniform(5, 50, C)}).to_sql("divides", con, index=False)
    pd.DataFrame({"divide_id": [f"cat-{i}" for i in range(C)], "elevation": rng.uniform(0, 1000, C),
                  "slope": rng.uniform(0, 30, C), "impervious": rng.uniform(0, 1, C)}).to_sql("divide-attributes", con, index=False)
    con.close()
sf = root / "usgs"; sf.mkdir()
for gid in gauges:
    days = pd.date_range("2000-01-01", "2004-12-31", freq="D")
    q = pd.DataFrame({"flow_m3s": rng.gamma(2, 3, len(days))}, index=days); q.index.name = "datetime"
    q.iloc[100:110] = np.nan
    q.to_parquet(sf / f"{gid}.parquet")
pd.DataFrame({"gauge_id": list(gauges), "Clusters": [0, 1, 0]}).to_csv(root / "clusters.csv", index=False)

from src.dataset.multi_gauge_batcher import GaugeHandle
h = GaugeHandle("01000001", root, sf, dyn_names, stat_names)
raw = xr.open_dataset(root / "gage-01000001" / "forcings" / "forcings.nc")
want = raw["APCP_surface"].values[:, 24 * 10:24 * 11].mean(1)
assert np.allclose(h._dyn[:, h.day_to_idx("2000-01-11"), 0], want, atol=1e-5)
A = float(h.areas.astype(np.float64).sum()) * 1e6
q0 = h._daily_q.loc["2000-03-01"]
assert abs(h.obs_depth.loc["2000-03-01"] - 1e3 * q0 * 86400 / A) < 1e-4
print("5a daily forcing = mean of 24 hours; observed depth = Eq. 2: ok")

from src.dataset.multi_gauge_batcher import MultiGaugeBatcher
from src.training.train_multi_gauge import train_multi_gauge
base_cfg = dict(gauges_root=str(root), streamflow_dir=str(sf), clusters_file=str(root / "clusters.csv"),
                basins=list(gauges), dynamic_inputs=dyn_names, static_attributes=stat_names,
                train_start_date="2000-01-01", train_end_date="2003-01-01",
                test_start_date="2003-01-01", test_end_date="2004-12-31",
                hidden_size=16, num_layers=2, dropout=0.2, learning_rate=1e-3, num_epochs=2,
                steps_per_epoch=15, window_days=10, warmup_days=60, spatial_length=3, seed=1)
b = MultiGaugeBatcher(list(gauges), {g: c for g, c in zip(gauges, [0, 1, 0])}, root, sf, dyn_names, stat_names, seed=0)
bt = b.get_batch(3, 10, 60, pd.Timestamp("2000-01-01"), pd.Timestamp("2003-01-01"))
for gid in bt["selected_gauges"]:
    assert bt["per_gauge_dyn"][gid].shape[1] == 60 + 1 + 10 and len(bt["per_gauge_obs"][gid]) == 11
print("5b batch holds warm-up + t0 + T_b days, obs has T_b + 1 values: ok")

import main as M
for lt in ["mse", "mae_q", "mae_qdq", "crps_q", "crps_dq", "crps_qdq"]:
    cfgd = dict(base_cfg, loss_type=lt)
    cfg = Config(cfgd)
    out = root / f"run_{lt}"
    train_multi_gauge(cfg, torch.device("cpu"), out)
    ck = torch.load(out / "model_final.pt", weights_only=False)
    assert "q_stats" not in ck and ck["model_state"]["y_std"].item() > 0
print("5c all six scenarios train (no gauge statistics in the checkpoint): ok")

# evaluation
import types
cfgd = dict(base_cfg, loss_type="crps_qdq"); cfg = Config(cfgd)
M.load_config = lambda p: cfg
M.run_dir_for = lambda p: root / "run_crps_qdq"
os.chdir(root)
M.cmd_evaluate_multi(types.SimpleNamespace(config=Path("x"), gpu=None))
print("5d evaluate_multi runs: ok")

# BMI equals the network run on the same days
import yaml
from src.models.bmi_catchmentlstm import bmi_CatchmentLSTM
ck = torch.load(root / "run_crps_qdq" / "model_final.pt", weights_only=False)
ck["config"]["hidden_size"] = 16
torch.save(ck, root / "ck.pt")
h2 = GaugeHandle("01000002", root, sf, dyn_names, stat_names)
ci = 3
yml = {"train_cfg_file": str(root / "ck.pt"), "static_attributes": {n: float(v) for n, v in zip(stat_names, h2.static[ci])}}
(root / "c.yml").write_text(yaml.safe_dump(yml))
bmi = bmi_CatchmentLSTM(); bmi.initialize(str(root / "c.yml"))
assert bmi.get_time_step() == 3600.0
a0 = h2.day_to_idx("2003-01-01"); n = 40
dyn = h2._dyn[ci, a0:a0 + n, :]
rng_h = np.random.default_rng(3)
noise = rng_h.normal(size=(n, 24, dyn.shape[1])); noise -= noise.mean(1, keepdims=True)   # hourly values with the daily mean of dyn
hourly = dyn[:, None, :] + noise
out = []
for t in range(n):
    for hr in range(24):
        for k, name in enumerate(dyn_names):
            bmi.set_value(name, np.array([hourly[t, hr, k]]))
        bmi.update(); out.append(bmi._values["land_surface_water__runoff_volume_flux"])
out = np.array(out).reshape(n, 24)
mdl = CatchmentLSTM(8, 3, 16, 2, 0.2); mdl.load_state_dict(ck["model_state"]); mdl.eval()
xd = torch.clamp((torch.tensor(dyn[None]) - torch.tensor(ck["dyn_mean"])) / torch.tensor(ck["dyn_std"]), -10, 10)
xs = torch.clamp((torch.tensor(h2.static[ci:ci + 1]) - torch.tensor(ck["stat_mean"])) / torch.tensor(ck["stat_std"]), -10, 10)
ref = mdl(xd, xs)[0].clamp(min=0).detach().numpy() * 1e-3 / 24       # m per hour of each day
assert np.allclose(out[0], 0.0)                                      # first day has no earlier runoff
assert np.allclose(out[1:], ref[:-1, None], atol=1e-7), np.abs(out[1:] - ref[:-1, None]).max()
assert np.allclose(out[1:], out[1:, :1])                             # constant over the 24 hours
assert abs(bmi.get_current_time() - n * 24 * 3600.0) < 1e-6
bmi2 = bmi_CatchmentLSTM(); bmi2.initialize(str(root / "c.yml")); bmi2.update_until(5 * 3600.0)
assert bmi2.get_current_time() == 5 * 3600.0
print("5e BMI hourly steps: daily mean forcing, LSTM once per day, previous-day runoff per hour: ok")

# ---- 6. a gauge with NaN static attributes is skipped and listed
import shutil
root2 = Path(tempfile.mkdtemp()) / "r2"; shutil.copytree(root, root2, ignore=shutil.ignore_patterns("run_*", "*.pt"))
con = sqlite3.connect(root2 / "gage-01000003" / "config" / "gage-01000003_subset.gpkg")
con.execute('UPDATE "divide-attributes" SET elevation = NULL WHERE divide_id = "cat-1"'); con.commit(); con.close()
b2 = MultiGaugeBatcher(list(gauges), {g: c for g, c in zip(gauges, [0, 1, 0])}, root2, sf, dyn_names, stat_names, seed=0)
assert "01000003" not in b2.gauge_ids and len(b2.gauge_ids) == 2
print("6  gauge with NaN static attributes is skipped: ok")
h3 = GaugeHandle("01000001", root, sf, dyn_names, stat_names)
assert np.isfinite(h3.obs_depth.dropna().values).all()
qq = pd.read_parquet(sf / "01000001.parquet"); qq.iloc[200] = np.inf; qq.to_parquet(root2 / "inf.parquet")
(root2 / "usgs_inf").mkdir(exist_ok=True); qq.to_parquet(root2 / "usgs_inf" / "01000001.parquet")
h4 = GaugeHandle("01000001", root2, root2 / "usgs_inf", dyn_names, stat_names)
assert np.isnan(h4.obs_depth.iloc[200]) and np.isfinite(h4.obs_depth.dropna().values).all()
print("6b infinite discharge is treated as a missing observation: ok")

# ---- 7. a NaN that reaches the network no longer poisons the weights or crashes the run
import src.training.train_multi_gauge as T
class Poisoned(T.MultiGaugeBatcher):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.handles["01000002"].static[0, 0] = np.nan
T.MultiGaugeBatcher = Poisoned
out = root / "run_poison"
T.train_multi_gauge(Config(dict(base_cfg, loss_type="crps_qdq", steps_per_epoch=20, num_epochs=2)), torch.device("cpu"), out)
ck = torch.load(out / "model_final.pt", weights_only=False)
assert all(torch.isfinite(v).all() for v in ck["model_state"].values())
print("7  NaN input: bad batches skipped, weights stay finite, run completes: ok")
# ---- 8. resume: a rerun in the same folder continues after the last finished epoch
assert (out / "last.pt").exists()
import io, contextlib
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    T.train_multi_gauge(Config(dict(base_cfg, loss_type="crps_qdq", steps_per_epoch=20, num_epochs=3)), torch.device("cpu"), out)
txt = buf.getvalue()
assert "Resuming from" in txt and "at epoch 2" in txt and "[Epoch 02]" in txt and "[Epoch 00]" not in txt
print("8  resume continues from the last finished epoch: ok")
print("ALL TESTS PASSED")
