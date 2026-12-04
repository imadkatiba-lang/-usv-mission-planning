"""
Hierarchical prediction, decision and deployment framework for simulation-based
USV mission planning: Moroccan Atlantic low-cloud case study.

This single script reproduces the full workflow of the study:

  1. Data preparation   ERA5 hourly fields, marine cells, robust scaling,
                        chronological split that never crosses a year boundary.
  2. Prediction         GRU, TWIN (MLP surrogate) and WM (stochastic latent world
                        model), compared with persistence at 1 to 24 h lead times.
  3. Decision           predictor-conditioned simulator; deciders no action,
                        always max, gate rule, MPC-CEM, SAC-UTD2 and SAC-clipQ,
                        evaluated with common random numbers and bootstrap CIs.
  4. Operations         opportunity windows, sea-route distances (Dijkstra on a
                        0.05 degree land mask), mission planning from 17 ports,
                        port and platform sensitivity, scenarios S1 to S4.
  5. Outputs            summary tables (CSV) and publication figures.

Usage (command line):
    python usv_mission_planning.py --era5 ERA5_JAN_2021_2025.nc --out results
    python usv_mission_planning.py --era5 data.nc --out results --quick        # smoke test
    python usv_mission_planning.py --out results --stages figures tables       # outputs only

Usage (single notebook cell): paste the file into one cell, set ERA5_PATH and
OUTPUT_DIR in the configuration block below and run the cell.

Input: one NetCDF file with dimensions (time, lat, lon) and variables
blh, msl, tcc, tcwv, u10, v10, wspd10 and lcc (hourly, 0.25 degree).
"""

import argparse
import glob
import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd

# =============================================================================
# Configuration
# =============================================================================

ERA5_PATH = None          # path to the ERA5 NetCDF file (or use --era5)
OUTPUT_DIR = "results"    # output folder (or use --out)

STATE_VARS = ["blh", "msl", "tcc", "tcwv", "u10", "v10", "wspd10", "lcc"]
I_LCC, I_TCWV, I_WSPD = STATE_VARS.index("lcc"), STATE_VARS.index("tcwv"), STATE_VARS.index("wspd10")

CFG = dict(
    # data and prediction
    split=(0.70, 0.15, 0.15), robust_samples=150_000,
    pred_epochs=16, pred_batch=4096, pred_steps_per_epoch=53, pred_patience=5,
    # simulator and reward (physical cloud-fraction units)
    dlcc_max_phys=0.06, action_cost=0.03, nogo_gate=0.15, nogo_penalty=0.05,
    # soft actor-critic
    rl_steps=18_000, rl_batch=512, rollout_h=8, gamma=0.97, tau=0.01, actor_lr=3e-4, critic_lr=3e-4,
    # evaluation and model predictive control
    ep_len=24, n_eval_episodes=200, cem_pop=160, cem_elite=32, cem_iters=5, cem_h=8,
    viol_action_thr=0.05,
)

DECIDERS = ["no_action", "always_max", "gate_rule", "MPC_CEM", "SAC_UTD2", "SAC_clipQ"]
DEC_LABEL = {"no_action": "No action", "always_max": "Always max", "gate_rule": "Gate rule",
             "MPC_CEM": "MPC-CEM", "SAC_UTD2": "SAC-UTD2", "SAC_clipQ": "SAC-clipQ"}
OPS_POLICIES = ["gate_rule", "SAC_clipQ", "SAC_UTD2"]     # operational layer
SCENARIO_POLICIES = ["gate_rule", "SAC_UTD2"]             # scenarios S1 to S4

# Harbour coordinates (decimal degrees, WGS84) of the 17 Moroccan Atlantic ports.
PORTS = pd.DataFrame([
    ("Tanger-Ville", 35.790, -5.810), ("Larache", 35.200, -6.150), ("Kenitra-Mehdia", 34.260, -6.670),
    ("Rabat-Sale", 34.030, -6.840), ("Mohammedia", 33.720, -7.400), ("Casablanca", 33.610, -7.610),
    ("El Jadida", 33.260, -8.510), ("Jorf Lasfar", 33.130, -8.630), ("Safi", 32.310, -9.250),
    ("Essaouira", 31.510, -9.780), ("Agadir", 30.420, -9.640), ("Sidi Ifni", 29.380, -10.180),
    ("Tan-Tan", 28.490, -11.330), ("Tarfaya", 27.940, -12.920), ("Laayoune", 27.080, -13.420),
    ("Boujdour", 26.130, -14.490), ("Dakhla", 23.700, -15.930),
], columns=["base_name", "lat", "lon"])

# Routing raster (0.05 degree) covering the study domain.
MASK_LAT = np.arange(21.0, 36.25, 0.05)
MASK_LON = np.arange(-18.5, -2.5, 0.05)
MAP_EXTENT = [-18.2, -2.8, 21.0, 36.2]


def out_dirs(root):
    d = dict(root=root, learn=os.path.join(root, "prediction_decision"), ops=os.path.join(root, "operations"),
             scen=os.path.join(root, "scenarios"), fig=os.path.join(root, "figures"), tab=os.path.join(root, "tables"))
    for p in d.values():
        os.makedirs(p, exist_ok=True)
    return d


def tag_of(name):
    return "".join(ch if ch.isalnum() else "_" for ch in name)


# =============================================================================
# Utilities
# =============================================================================

def r2_rmse_mae(y, yh):
    y = np.asarray(y, np.float64); yh = np.asarray(yh, np.float64); e = y - yh
    return dict(R2=float(1 - np.sum(e ** 2) / (np.sum((y - y.mean()) ** 2) + 1e-12)),
                RMSE=float(np.sqrt(np.mean(e ** 2))), MAE=float(np.mean(np.abs(e))))


def boot_ci(x, n=1000, seed=0):
    """Percentile bootstrap 95% confidence interval of the mean."""
    x = np.asarray(x, float); rng = np.random.default_rng(seed)
    m = [rng.choice(x, x.size).mean() for _ in range(n)]
    return float(np.quantile(m, .025)), float(np.quantile(m, .975))


def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0088
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = p2 - p1
    dl = np.radians(np.asarray(lon2) - np.asarray(lon1))
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


# =============================================================================
# 1. Data preparation
# =============================================================================

def prepare_data(nc, out, lsm_path=None, max_cells=None, seed=123):
    """Load ERA5, keep marine cells, scale robustly and define the chronological split.

    Each hour t is assigned to a contiguous block; a new block starts at every gap,
    so that no sample links 31 January of one year to 1 January of the next year.
    """
    import xarray as xr
    ds = xr.open_dataset(nc)
    lat, lon = ds.lat.values, ds.lon.values
    T, Ny, Nx = ds.sizes["time"], len(lat), len(lon)
    LA, LO = np.meshgrid(lat, lon, indexing="ij")
    if lsm_path:
        lsm = xr.open_dataset(lsm_path)["lsm"].squeeze().interp(latitude=lat, longitude=lon).values
        land = lsm > 0.5; mask_src = "ERA5 lsm > 0.5"
    else:
        from global_land_mask import globe
        land = globe.is_land(LA, LO); mask_src = "global-land-mask (1 km) at cell centres"
    sea_idx = np.where(~land.ravel())[0]
    rng = np.random.default_rng(seed)
    if max_cells and len(sea_idx) > max_cells:
        sea_idx = np.sort(rng.choice(sea_idx, max_cells, replace=False))
    P = Ny * Nx
    S = np.concatenate([ds[v].values.astype(np.float32).reshape(T, P)[:, sea_idx][..., None] for v in STATE_VARS], 2)
    times = pd.DatetimeIndex(ds.time.values)
    n_tr = int(T * CFG["split"][0]); n_va = int(T * CFG["split"][1])
    rng_tr, rng_va, rng_te = (0, n_tr - 1), (n_tr, n_tr + n_va - 1), (n_tr + n_va, T - 1)
    step = np.r_[np.nan, np.diff(times.values).astype("timedelta64[m]").astype(float)]
    contiguous = step == 60.0
    block = np.cumsum(~contiguous)
    ts = rng.integers(rng_tr[0], rng_tr[1] + 1, CFG["robust_samples"]); ps = rng.integers(0, S.shape[1], CFG["robust_samples"])
    X = S[ts, ps]; med = np.median(X, 0); iqr = np.maximum(np.percentile(X, 75, 0) - np.percentile(X, 25, 0), 1e-6)
    Sn = ((S - med) / iqr).astype(np.float32)
    cells = pd.DataFrame({"cell": np.arange(len(sea_idx)), "iy": sea_idx // Nx, "ix": sea_idx % Nx,
                          "lat": LA.ravel()[sea_idx], "lon": LO.ravel()[sea_idx]})
    cells.to_csv(os.path.join(out, "cells.csv"), index=False)
    info = dict(nc=os.path.basename(nc), mask=mask_src, n_sea_cells=int(len(sea_idx)), n_total_cells=int(P), T=int(T),
                split={k: [str(times[a]), str(times[b])] for k, (a, b) in zip(["train", "val", "test"], [rng_tr, rng_va, rng_te])},
                year_boundaries=[int(i) for i in np.where(~contiguous)[0] if i > 0],
                median=dict(zip(STATE_VARS, map(float, med))), iqr=dict(zip(STATE_VARS, map(float, iqr))), cfg=CFG)
    json.dump(info, open(os.path.join(out, "data_info.json"), "w"), indent=1)
    return dict(S=S, Sn=Sn, times=times, block=block, med=med, iqr=iqr, cells=cells,
                ranges=dict(train=rng_tr, val=rng_va, test=rng_te))


def valid_starts(block, rng_, need_prev=1, need_next=1):
    """Indices t in rng_ such that t-need_prev ... t+need_next lie in the same block."""
    a, b = rng_; t = np.arange(a, b + 1)
    t = t[(t - need_prev >= 0) & (t + need_next < len(block))]
    ok = (block[t - need_prev] == block[t]) & (block[t + need_next] == block[t])
    return t[ok]


# =============================================================================
# 2. Prediction models and 3. decision layer (PyTorch)
# =============================================================================

def build_learning_layer():
    """Define the PyTorch components. Imported lazily so that the operational
    layer and the figures can run without PyTorch."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    def set_seed(s):
        np.random.seed(s); torch.manual_seed(s)

    class TwinMLP(nn.Module):
        """Deterministic one-step surrogate s_{t+1} = f(s_t)."""
        def __init__(s, d=8, h=256):
            super().__init__(); s.net = nn.Sequential(nn.Linear(d, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, d))
        def forward(s, sm1, st): return s.net(st)

    class GRUDyn(nn.Module):
        """Recurrent one-step model on the pair (s_{t-1}, s_t)."""
        def __init__(s, d=8, h=128):
            super().__init__(); s.gru = nn.GRU(d, h, batch_first=True)
            s.head = nn.Sequential(nn.Linear(h, 256), nn.SiLU(), nn.Linear(256, d))
        def forward(s, sm1, st):
            h, _ = s.gru(torch.stack([sm1, st], 1)); return s.head(h[:, -1])

    class WorldModel(nn.Module):
        """Stochastic latent world model: posterior q(z | s_{t-1}, s_t, s_{t+1}),
        prior p(z | s_{t-1}, s_t) and decoder p(s_{t+1} | z, s_t). Latent size 48,
        width 256, KL weight 0.08. forward() decodes the prior mean (causal mode)."""
        def __init__(s, d=8, h=256, z=48, beta=0.08):
            super().__init__(); s.beta = beta; s.z = z
            s.prior = nn.Sequential(nn.Linear(2 * d, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 2 * z))
            s.post = nn.Sequential(nn.Linear(3 * d, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 2 * z))
            s.dec = nn.Sequential(nn.Linear(z + d, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, d))
        def forward(s, sm1, st):
            mu, _ = s.prior(torch.cat([sm1, st], 1)).chunk(2, 1)
            return st + s.dec(torch.cat([mu, st], 1))
        def loss(s, sm1, st, sp):
            mp, lp = s.prior(torch.cat([sm1, st], 1)).chunk(2, 1)
            mq, lq = s.post(torch.cat([sm1, st, sp], 1)).chunk(2, 1)
            lp, lq = lp.clamp(-8, 8), lq.clamp(-8, 8)
            zq = mq + torch.randn_like(mq) * torch.exp(0.5 * lq)
            rec = F.mse_loss(st + s.dec(torch.cat([zq, st], 1)), sp)
            kl = 0.5 * (lp - lq + (torch.exp(lq) + (mq - mp) ** 2) / torch.exp(lp) - 1).sum(1).mean()
            return rec + s.beta * kl / s.z

    def build_pred(kind):
        return {"TWIN": TwinMLP, "GRU": GRUDyn, "WM": WorldModel}[kind]().to(DEVICE)

    @torch.no_grad()
    def eval_onestep(m, D, t_pool, rng, n=160_000):
        Sn, S = D["Sn"], D["S"]; P = Sn.shape[1]
        t = rng.choice(t_pool, n); p = rng.integers(0, P, n)
        sm1, st = (torch.from_numpy(Sn[t + k, p]).to(DEVICE) for k in (-1, 0))
        yh = m(sm1, st).cpu().numpy(); y = Sn[t + 1, p]
        iqr, med = D["iqr"], D["med"]
        out = dict(lcc_norm=r2_rmse_mae(y[:, I_LCC], yh[:, I_LCC]),
                   lcc_phys=r2_rmse_mae(y[:, I_LCC] * iqr[I_LCC] + med[I_LCC], yh[:, I_LCC] * iqr[I_LCC] + med[I_LCC]),
                   state_norm=r2_rmse_mae(y.ravel(), yh.ravel()),
                   persistence_lcc_norm=r2_rmse_mae(y[:, I_LCC], Sn[t, p, I_LCC]),
                   persistence_lcc_phys=r2_rmse_mae(S[t + 1, p, I_LCC], S[t, p, I_LCC]))
        mse_m = out["lcc_norm"]["RMSE"] ** 2; mse_p = out["persistence_lcc_norm"]["RMSE"] ** 2
        out["skill_vs_persistence"] = float(1 - mse_m / mse_p)
        return out

    def train_predictor(kind, D, seed):
        set_seed(seed); m = build_pred(kind)
        opt = torch.optim.AdamW(m.parameters(), lr=5e-4 if kind == "WM" else 3e-4, weight_decay=1e-4)
        rng = np.random.default_rng(seed)
        t_tr = valid_starts(D["block"], D["ranges"]["train"]); t_va = valid_starts(D["block"], D["ranges"]["val"])
        Sn = D["Sn"]; P = Sn.shape[1]; best, bad, state = -1e9, 0, None
        for ep in range(CFG["pred_epochs"]):
            m.train()
            for _ in range(CFG["pred_steps_per_epoch"]):
                t = rng.choice(t_tr, CFG["pred_batch"]); p = rng.integers(0, P, CFG["pred_batch"])
                sm1, st, sp = (torch.from_numpy(Sn[t + k, p]).to(DEVICE) for k in (-1, 0, 1))
                loss = m.loss(sm1, st, sp) if hasattr(m, "loss") else F.mse_loss(m(sm1, st), sp)
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(), 5.0); opt.step()
            r2 = eval_onestep(m, D, t_va, rng, n=60_000)["lcc_norm"]["R2"]
            if r2 > best + 1e-4:
                best, bad, state = r2, 0, {k: v.clone() for k, v in m.state_dict().items()}
            else:
                bad += 1
                if bad >= CFG["pred_patience"]:
                    break
        m.load_state_dict(state); m.eval(); return m

    @torch.no_grad()
    def eval_multistep(m, D, leads=(1, 3, 6, 12, 24), n=20_000, seed=0):
        """Autoregressive skill of LCC against persistence at several lead times."""
        Sn, S, iqr, med = D["Sn"], D["S"], D["iqr"], D["med"]; rng = np.random.default_rng(seed)
        H = max(leads); t0 = valid_starts(D["block"], D["ranges"]["test"], 1, H)
        t = rng.choice(t0, n); p = rng.integers(0, Sn.shape[1], n)
        sm1 = torch.from_numpy(Sn[t - 1, p]).to(DEVICE); st = torch.from_numpy(Sn[t, p]).to(DEVICE)
        rows = []
        for h in range(1, H + 1):
            sp = m(sm1, st); sm1, st = st, sp
            if h in leads:
                yh = sp[:, I_LCC].cpu().numpy() * iqr[I_LCC] + med[I_LCC]; y = S[t + h, p, I_LCC]; yp = S[t, p, I_LCC]
                mm = r2_rmse_mae(y, np.clip(yh, 0, 1)); pp = r2_rmse_mae(y, yp)
                rows.append(dict(lead_h=h, R2=mm["R2"], RMSE=mm["RMSE"], MAE=mm["MAE"], persist_R2=pp["R2"], persist_RMSE=pp["RMSE"],
                                 skill_vs_persistence=1 - mm["RMSE"] ** 2 / pp["RMSE"] ** 2))
        return rows

    class Sim:
        """Predictor-conditioned simulator. The action a in [0, 1] adds
        dlcc_max * a * g to the predicted LCC, where g is the physical gate.
        Reward r = LCC(t+1) - c a^2 - kappa a 1[g < g_min]."""
        def __init__(s, m, D):
            s.m = m; s.iqr = torch.tensor(D["iqr"], device=DEVICE); s.med = torch.tensor(D["med"], device=DEVICE)

        def gate(s, st):
            return torch.sigmoid(3.0 * st[:, I_TCWV:I_TCWV + 1]) * torch.sigmoid(2.0 * (1.0 - st[:, I_WSPD:I_WSPD + 1].abs()))

        @torch.no_grad()
        def step(s, sm1, st, a):
            g = s.gate(st)
            sp = s.m(sm1, st)
            dl_phys = CFG["dlcc_max_phys"] * a * g
            lcc_phys = (sp[:, I_LCC:I_LCC + 1] * s.iqr[I_LCC] + s.med[I_LCC] + dl_phys).clamp(0.0, 1.0)
            sp = sp.clone(); sp[:, I_LCC:I_LCC + 1] = (lcc_phys - s.med[I_LCC]) / s.iqr[I_LCC]
            r = lcc_phys - CFG["action_cost"] * a * a - CFG["nogo_penalty"] * a * (g < CFG["nogo_gate"]).float()
            return sp, r.squeeze(1), g.squeeze(1), lcc_phys.squeeze(1)

    def cem_action(sim, sm1, st):
        """Model predictive control with the cross-entropy method (batched over states)."""
        B = st.shape[0]; mu = torch.full((B, CFG["cem_h"]), 0.5, device=DEVICE); sig = torch.full_like(mu, 0.35)
        for _ in range(CFG["cem_iters"]):
            A = (mu[:, None] + sig[:, None] * torch.randn(B, CFG["cem_pop"], CFG["cem_h"], device=DEVICE)).clamp(0, 1)
            s_prev = sm1.repeat_interleave(CFG["cem_pop"], 0); s = st.repeat_interleave(CFG["cem_pop"], 0); ret = 0
            for h in range(CFG["cem_h"]):
                sp, r, _, _ = sim.step(s_prev, s, A[:, :, h].reshape(-1, 1)); ret = ret + r * CFG["gamma"] ** h; s_prev, s = s, sp
            ret = ret.view(B, CFG["cem_pop"]); idx = ret.topk(CFG["cem_elite"], 1).indices
            el = torch.gather(A, 1, idx[:, :, None].expand(-1, -1, CFG["cem_h"]))
            mu, sig = el.mean(1), el.std(1) + 1e-3
        return mu[:, :1]

    class Actor(nn.Module):
        def __init__(s, d=9, h=256):
            super().__init__(); s.net = nn.Sequential(nn.Linear(d, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU())
            s.mu = nn.Linear(h, 1); s.ls = nn.Linear(h, 1)
        def forward(s, x):
            h = s.net(x); return s.mu(h), s.ls(h).clamp(-5, 2)
        def sample(s, x):
            mu, ls = s(x); std = ls.exp(); z = mu + std * torch.randn_like(mu); a = torch.sigmoid(z)
            logp = (-0.5 * ((z - mu) / std) ** 2 - ls - 0.5 * math.log(2 * math.pi)) - torch.log(a * (1 - a) + 1e-6)
            return a, logp
        def act(s, x):
            return torch.sigmoid(s(x)[0])

    class Critic(nn.Module):
        def __init__(s, d=9, h=256):
            super().__init__(); s.q = nn.Sequential(nn.Linear(d + 1, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 1))
        def forward(s, x, a): return s.q(torch.cat([x, a], 1))

    def obs(sim, st):
        """Policy input: scaled state and gate value."""
        return torch.cat([st, sim.gate(st)], 1)

    def train_sac(sim, D, seed, utd=1, clip_q=None):
        """Soft actor-critic with automatic entropy tuning. utd is the number of critic
        updates per environment step; clip_q bounds the Q value used by the actor."""
        set_seed(seed); rng = np.random.default_rng(seed)
        actor = Actor().to(DEVICE); q1, q2 = Critic().to(DEVICE), Critic().to(DEVICE)
        q1t, q2t = Critic().to(DEVICE), Critic().to(DEVICE); q1t.load_state_dict(q1.state_dict()); q2t.load_state_dict(q2.state_dict())
        log_alpha = torch.tensor(math.log(0.05), device=DEVICE, requires_grad=True); target_ent = -1.0
        oa = torch.optim.Adam(actor.parameters(), CFG["actor_lr"])
        oq = torch.optim.Adam(list(q1.parameters()) + list(q2.parameters()), CFG["critic_lr"])
        oal = torch.optim.Adam([log_alpha], 3e-4)
        Sn = D["Sn"]; P = Sn.shape[1]; t_pool = valid_starts(D["block"], D["ranges"]["train"], 1, CFG["rollout_h"])
        cap = 300_000; buf = {k: torch.zeros((cap, d), device=DEVICE) for k, d in [("o", 9), ("a", 1), ("r", 1), ("o2", 9)]}; n = 0; i = 0
        nb = 16  # parallel rollouts per step
        for step in range(CFG["rl_steps"]):
            with torch.no_grad():
                t = rng.choice(t_pool, nb); p = rng.integers(0, P, nb)
                sm1 = torch.from_numpy(Sn[t - 1, p]).to(DEVICE); st = torch.from_numpy(Sn[t, p]).to(DEVICE)
                for _ in range(CFG["rollout_h"] if step % 8 == 0 else 1):
                    o = obs(sim, st); a, _ = actor.sample(o); sp, r, _, _ = sim.step(sm1, st, a); o2 = obs(sim, sp)
                    k = torch.arange(i, i + nb, device=DEVICE) % cap
                    buf["o"][k], buf["a"][k], buf["r"][k], buf["o2"][k] = o, a, r[:, None], o2
                    i = (i + nb) % cap; n = min(n + nb, cap); sm1, st = st, sp
            for _ in range(utd):
                j = torch.randint(0, n, (CFG["rl_batch"],), device=DEVICE)
                o, a, r, o2 = buf["o"][j], buf["a"][j], buf["r"][j], buf["o2"][j]
                with torch.no_grad():
                    a2, lp2 = actor.sample(o2); qn = torch.min(q1t(o2, a2), q2t(o2, a2)) - log_alpha.exp() * lp2
                    y = r + CFG["gamma"] * qn
                lq = F.mse_loss(q1(o, a), y) + F.mse_loss(q2(o, a), y); oq.zero_grad(); lq.backward(); oq.step()
            an, lp = actor.sample(o); qa = torch.min(q1(o, an), q2(o, an))
            if clip_q is not None:
                qa = qa.clamp(-clip_q, clip_q)
            la = (log_alpha.exp().detach() * lp - qa).mean(); oa.zero_grad(); la.backward(); oa.step()
            lal = -(log_alpha * (lp.detach() + target_ent)).mean(); oal.zero_grad(); lal.backward(); oal.step()
            with torch.no_grad():
                for tt, ss in ((q1t, q1), (q2t, q2)):
                    for pt, ps in zip(tt.parameters(), ss.parameters()):
                        pt.mul_(1 - CFG["tau"]).add_(CFG["tau"] * ps)
        actor.eval(); return actor

    def make_policy(name, sim, actor=None):
        if name == "no_action": return lambda sm1, st: torch.zeros((st.shape[0], 1), device=DEVICE)
        if name == "always_max": return lambda sm1, st: torch.ones((st.shape[0], 1), device=DEVICE)
        if name == "gate_rule": return lambda sm1, st: (lambda g: g * (g >= CFG["nogo_gate"]).float())(sim.gate(st))
        if name == "MPC_CEM": return lambda sm1, st: cem_action(sim, sm1, st)
        return lambda sm1, st: actor.act(obs(sim, st))

    @torch.no_grad()
    def evaluate(sim, policies, D, seed):
        """Common random numbers: every decider is run on the same test episodes. The
        benefit is the return difference with the no-action trajectory from the same start."""
        rng = np.random.default_rng(10_000 + seed); Sn = D["Sn"]; P = Sn.shape[1]
        t = rng.choice(valid_starts(D["block"], D["ranges"]["test"], 1, CFG["ep_len"]), CFG["n_eval_episodes"])
        p = rng.integers(0, P, CFG["n_eval_episodes"])
        sm1_0 = torch.from_numpy(Sn[t - 1, p]).to(DEVICE); st_0 = torch.from_numpy(Sn[t, p]).to(DEVICE)

        def rollout(pol):
            sm1, st = sm1_0.clone(), st_0.clone(); R = 0; L = 0; acts, viol, sat = [], 0, 0
            for _ in range(CFG["ep_len"]):
                a = pol(sm1, st).clamp(0, 1); sp, r, g, lcc = sim.step(sm1, st, a)
                R = R + r; L = L + lcc; acts.append(a.squeeze(1))
                viol = viol + ((a.squeeze(1) > CFG["viol_action_thr"]) & (g < CFG["nogo_gate"])).float()
                sat = sat + (a.squeeze(1) > 0.95).float(); sm1, st = st, sp
            A = torch.stack(acts, 1)
            return (R.cpu().numpy(), L.cpu().numpy(), A.mean(1).cpu().numpy(),
                    (viol / CFG["ep_len"]).cpu().numpy(), (sat / CFG["ep_len"]).cpu().numpy())

        R0, L0, *_ = rollout(policies["no_action"])
        rows = []
        for name, pol in policies.items():
            R, L, am, v, sat = rollout(pol)
            ben = (R - R0) / CFG["ep_len"]; lo, hi = boot_ci(ben)
            rows.append(dict(decider=name, return_mean=float(R.mean()), benefit_per_step=float(ben.mean()), benefit_ci_lo=lo, benefit_ci_hi=hi,
                             dLCC_traj_per_step=float(((L - L0) / CFG["ep_len"]).mean()), action_mean=float(am.mean()),
                             violation_rate=float(v.mean()), saturation_frac=float(sat.mean())))
        return rows

    @torch.no_grad()
    def export_cell_actions(sim, D, policies, out, tag):
        """Hourly decisions on observed test states for every marine cell (input of the
        operational layer). MPC-CEM is not exported because of its hourly cost."""
        Sn, S = D["Sn"], D["S"]; t_te = np.arange(max(D["ranges"]["test"][0], 1), D["ranges"]["test"][1] + 1)
        cells = D["cells"]; frames = []
        for name, pol in policies.items():
            if name == "MPC_CEM":
                continue
            A = np.zeros((len(t_te), Sn.shape[1]), np.float32); G = np.zeros_like(A)
            for k, t in enumerate(t_te):
                sm1 = torch.from_numpy(Sn[t - 1]).to(DEVICE); st = torch.from_numpy(Sn[t]).to(DEVICE)
                A[k] = pol(sm1, st).clamp(0, 1).squeeze(1).cpu().numpy(); G[k] = sim.gate(st).squeeze(1).cpu().numpy()
            frames.append(pd.DataFrame({"policy": name, "cell": np.tile(cells.cell.values, len(t_te)),
                                        "time": np.repeat(D["times"][t_te], len(cells)),
                                        "action": A.ravel(), "gate": G.ravel(), "wspd10": S[t_te][:, :, I_WSPD].ravel()}))
        pd.concat(frames).to_parquet(os.path.join(out, f"cell_actions_{tag}.parquet"), index=False)

    return dict(torch=torch, DEVICE=DEVICE, train_predictor=train_predictor, eval_onestep=eval_onestep,
                eval_multistep=eval_multistep, Sim=Sim, train_sac=train_sac, make_policy=make_policy,
                evaluate=evaluate, export_cell_actions=export_cell_actions)


def run_learning(nc, dirs, seeds, predictors, lsm=None, max_cells=None):
    L = build_learning_layer(); torch = L["torch"]; out = dirs["learn"]
    t0 = time.time()
    D = prepare_data(nc, out, lsm, max_cells)
    print(f"[data] marine cells: {D['Sn'].shape[1]}  ({time.time() - t0:.0f} s)", flush=True)
    pred_rows, ms_rows, dec_rows = [], [], []
    for seed in seeds:
        for kind in predictors:
            m = L["train_predictor"](kind, D, seed)
            ev = L["eval_onestep"](m, D, valid_starts(D["block"], D["ranges"]["test"]), np.random.default_rng(seed + 99))
            pred_rows.append(dict(seed=seed, predictor=kind,
                                  **{f"{k}_{kk}": vv for k, v in ev.items() if isinstance(v, dict) for kk, vv in v.items()},
                                  skill_vs_persistence=ev["skill_vs_persistence"]))
            ms_rows += [dict(seed=seed, predictor=kind, **r) for r in L["eval_multistep"](m, D, seed=seed)]
            torch.save(m.state_dict(), os.path.join(out, f"predictor_{kind}_s{seed}.pt"))
            print(f"[prediction] seed {seed} {kind}: R2 {ev['lcc_norm']['R2']:.4f}, persistence {ev['persistence_lcc_norm']['R2']:.4f}, "
                  f"skill {ev['skill_vs_persistence']:.3f}  ({time.time() - t0:.0f} s)", flush=True)
            sim = L["Sim"](m, D)
            utd2 = L["train_sac"](sim, D, seed, utd=2); clipq = L["train_sac"](sim, D, seed, utd=1, clip_q=20.0)
            torch.save(utd2.state_dict(), os.path.join(out, f"actor_SAC_UTD2_{kind}_s{seed}.pt"))
            torch.save(clipq.state_dict(), os.path.join(out, f"actor_SAC_clipQ_{kind}_s{seed}.pt"))
            mk = L["make_policy"]
            pols = {"no_action": mk("no_action", sim), "always_max": mk("always_max", sim), "gate_rule": mk("gate_rule", sim),
                    "MPC_CEM": mk("MPC_CEM", sim), "SAC_UTD2": mk("actor", sim, utd2), "SAC_clipQ": mk("actor", sim, clipq)}
            dec_rows += [dict(seed=seed, predictor=kind, **r) for r in L["evaluate"](sim, pols, D, seed)]
            print(f"[decision] seed {seed} {kind} done  ({time.time() - t0:.0f} s)", flush=True)
            if seed == seeds[0]:
                L["export_cell_actions"](sim, D, pols, out, f"{kind}_s{seed}")
            pd.DataFrame(pred_rows).to_csv(os.path.join(out, "predictor_metrics.csv"), index=False)
            pd.DataFrame(ms_rows).to_csv(os.path.join(out, "predictor_multistep.csv"), index=False)
            pd.DataFrame(dec_rows).to_csv(os.path.join(out, "decision_metrics.csv"), index=False)
    json.dump(dict(time_sec=time.time() - t0, device=L["DEVICE"], seeds=seeds, predictors=predictors, cfg=CFG),
              open(os.path.join(out, "run_info.json"), "w"), indent=1)


# =============================================================================
# 4. Operational layer
# =============================================================================

class Platform:
    """Reference USV platform."""
    def __init__(self, **kw):
        self.name = "USV_reference"
        self.cruise_speed_kmh = 26.0
        self.max_endurance_min = 600.0
        self.reserve_min = 40.0
        self.q_max_lpm = 2.0             # release rate at a = 1
        self.payload_l = 300.0
        self.setup_min = 2.0
        self.shutdown_min = 2.0
        self.max_nav_wind_ms = 14.0
        self.max_spray_wind_ms = 10.0
        self.max_hs_m = 2.5              # significant wave height limit (used when swh is supplied)
        self.turnaround_min = 20.0
        for k, v in kw.items():
            setattr(self, k, v)


def max_range_km(p):
    """One-way range: half of the usable endurance at cruise speed."""
    return (p.max_endurance_min - p.reserve_min - p.setup_min - p.shutdown_min) / 2.0 * p.cruise_speed_kmh / 60.0


def opportunity_windows(cell_ts, a_min=0.05, gate_min=0.15, platform=None, min_len_steps=2, step_min=60.0):
    """Contiguous hours with a >= a_min, g >= gate_min and spray-compatible wind form a window."""
    platform = platform or Platform()
    df = cell_ts.sort_values(["cell_id", "time"]).copy()
    ok = (df["action"] >= a_min) & (df["gate"] >= gate_min) & (df["wspd10"] <= platform.max_spray_wind_ms)
    if "swh" in df.columns:
        ok &= df["swh"] <= platform.max_hs_m
    df["ok"] = ok
    out = []
    for cid, g in df.groupby("cell_id", sort=False):
        t = pd.to_datetime(g["time"]).values
        o = g["ok"].values
        consecutive = np.r_[False, np.diff(t).astype("timedelta64[m]").astype(float) == step_min]
        run_id = np.cumsum(~(o & np.r_[False, o[:-1]] & consecutive))
        for _, gg in g[o].groupby(run_id[o]):
            if len(gg) < min_len_steps:
                continue
            out.append({"cell_id": cid, "lat": float(gg["lat"].iloc[0]), "lon": float(gg["lon"].iloc[0]),
                        "window_start": pd.Timestamp(gg["time"].iloc[0]),
                        "window_end": pd.Timestamp(gg["time"].iloc[-1]) + pd.Timedelta(minutes=step_min),
                        "window_duration_min": len(gg) * step_min, "a_series": gg["action"].to_numpy(float),
                        "a_mean": float(gg["action"].mean()), "gate_mean": float(gg["gate"].mean()),
                        "max_wind_ms": float(gg["wspd10"].max())})
    return pd.DataFrame(out)


def release_volume(a_series, spray_min, q_max_lpm, payload_l, step_min=60.0):
    """Release rate q_t = a_t q_max integrated over the sprayed part of the window,
    capped by the payload. Returns (volume in litres, effective spray time in minutes)."""
    remaining, vol, used = spray_min, 0.0, 0.0
    for a in a_series:
        if remaining <= 0:
            break
        dt = min(step_min, remaining)
        dv = a * q_max_lpm * dt
        if vol + dv > payload_l:
            dt = (payload_l - vol) / max(a * q_max_lpm, 1e-9)
            vol = payload_l; used += dt
            break
        vol += dv; used += dt; remaining -= dt
    return vol, used


def minmax(x):
    x = np.asarray(x, float)
    r = np.nanmax(x) - np.nanmin(x)
    return (x - np.nanmin(x)) / r if r > 0 else np.zeros_like(x)


def plan_missions(windows, ports, dist_km, platform=None, usv_per_port=5, weights=(0.7, 0.2, 0.1)):
    """One port-to-target mission per window.

    Priority P_i = w_s minmax(score_i) + w_d (1 - minmax(d_i)) + w_w minmax(W_i), with
    score_i = mean intensity x mean gate and d_i the distance to the nearest port.
    Windows are served in decreasing priority from the nearest port that still has a
    free USV at the required departure time (turnaround included), and are checked
    against endurance with reserve, payload and navigation wind.
    """
    platform = platform or Platform()
    if windows.empty:
        return windows.assign(status=[])
    W = windows.reset_index(drop=True).copy()
    P = ports.reset_index(drop=True).copy()
    D = np.asarray(dist_km, float)
    W["score"] = W["a_mean"] * W["gate_mean"]
    W["d_nearest_km"] = D.min(axis=1)
    ws, wd, ww = weights
    W["priority"] = ws * minmax(W["score"]) + wd * (1 - minmax(W["d_nearest_km"])) + ww * minmax(W["window_duration_min"])
    order = np.argsort(-W["priority"].values)
    busy = {k: [pd.Timestamp.min] * usv_per_port for k in range(len(P))}
    recs = []
    for i in order:
        r = W.iloc[i]
        best = None
        for k in np.argsort(D[i]):
            d = D[i, k]
            if not np.isfinite(d):
                continue
            transit = 60.0 * d / platform.cruise_speed_kmh
            depart = r["window_start"] - pd.Timedelta(minutes=transit)
            free = [u for u, t_free in enumerate(busy[k]) if t_free <= depart]
            if not free:
                continue
            best = (k, d, transit, depart, free[0])
            break
        rec = {"cell_id": r["cell_id"], "lat": r["lat"], "lon": r["lon"], "priority": r["priority"],
               "window_start": r["window_start"], "window_min": r["window_duration_min"]}
        if best is None:
            rec.update(status="NO-GO", reason="no_port_capacity_or_unreachable")
            recs.append(rec)
            continue
        k, d, transit, depart, u = best
        endurance_left = platform.max_endurance_min - platform.reserve_min - 2 * transit - platform.setup_min - platform.shutdown_min
        spray_min = max(0.0, min(r["window_duration_min"] - platform.setup_min - platform.shutdown_min, endurance_left))
        vol, used = release_volume(r["a_series"], spray_min, platform.q_max_lpm, platform.payload_l)
        reasons = []
        if endurance_left <= 0:
            reasons.append("endurance_reserve")
        if spray_min <= 0:
            reasons.append("window_too_short")
        if r["max_wind_ms"] > platform.max_nav_wind_ms:
            reasons.append("navigation_wind")
        status = "GO" if not reasons else "NO-GO"
        if status == "GO":
            busy[k][u] = depart + pd.Timedelta(minutes=2 * transit + platform.setup_min + used + platform.shutdown_min + platform.turnaround_min)
        rec.update(status=status, reason="|".join(reasons) or "ok", port=P.loc[k, "base_name"], dist_km=float(d),
                   transit_oneway_min=float(transit), spray_min=float(used), volume_l=float(vol))
        recs.append(rec)
    return pd.DataFrame(recs)


def land_mask():
    from global_land_mask import globe
    LA, LO = np.meshgrid(MASK_LAT, MASK_LON, indexing="ij")
    return globe.is_land(LA, LO), MASK_LAT, MASK_LON


def sea_graph(land, lat, lon):
    """8-neighbour sea graph with great-circle edge lengths (km)."""
    from scipy.sparse import coo_matrix
    ny, nx = land.shape
    LA, LO = np.meshgrid(lat, lon, indexing="ij")
    idx = np.arange(ny * nx).reshape(ny, nx)
    flat = land.ravel()
    r, c, w = [], [], []
    pairs = [(idx[:, :-1], idx[:, 1:]), (idx[:-1, :], idx[1:, :]), (idx[:-1, :-1], idx[1:, 1:]), (idx[:-1, 1:], idx[1:, :-1])]
    for a1, a2 in pairs:
        i1, i2 = a1.ravel(), a2.ravel()
        ok = ~flat[i1] & ~flat[i2]
        i1, i2 = i1[ok], i2[ok]
        d = haversine_km(LA.ravel()[i1], LO.ravel()[i1], LA.ravel()[i2], LO.ravel()[i2])
        r += [i1, i2]; c += [i2, i1]; w += [d, d]
    G = coo_matrix((np.concatenate(w), (np.concatenate(r), np.concatenate(c))), shape=(ny * nx, ny * nx)).tocsr()
    return G, LA, LO


def snapper(land, LA, LO):
    def snap(la, lo):
        d = haversine_km(la, lo, LA, LO); d[land] = np.inf
        return int(np.argmin(d))
    return snap


def n_go(W, ports, D, platform=None, usv_per_port=5, return_missions=False):
    """Plan the windows reachable from at least one port; the others are out of range."""
    platform = platform or Platform()
    reach = np.isfinite(D).any(1) & (np.nanmin(np.where(np.isfinite(D), D, np.inf), 1) <= max_range_km(platform))
    if reach.sum() == 0:
        return (0, None) if return_missions else 0
    m = plan_missions(W[reach].reset_index(drop=True), ports, D[reach], platform=platform, usv_per_port=usv_per_port)
    g = int((m.status == "GO").sum())
    if return_missions:
        far = (W[~reach][["cell_id", "lat", "lon", "window_start", "window_duration_min"]]
               .rename(columns={"window_duration_min": "window_min"}).assign(status="NO-GO", reason="out_of_range"))
        return g, pd.concat([m, far], ignore_index=True)
    return g


def load_policy_windows(actions_file, cells_file, policy):
    acts = pd.read_parquet(actions_file)
    acts = acts[acts["policy"] == policy]
    cells = pd.read_csv(cells_file)
    cts = acts.merge(cells[["cell", "lat", "lon"]], on="cell").rename(columns={"cell": "cell_id"})
    return cts, cells


def run_operations(actions_file, cells_file, policy, out, usv_per_port=5, sensitivity=True):
    """Feasibility of the hourly decisions from the 17 ports (scenario S1 settings),
    fleet size, greedy port order, leave-one-port-out and platform sensitivity."""
    from scipy.sparse.csgraph import dijkstra
    cts, cells = load_policy_windows(actions_file, cells_file, policy)
    W = opportunity_windows(cts)
    ports = PORTS.copy()
    land, lat, lon = land_mask()
    G, LA, LO = sea_graph(land, lat, lon); snap = snapper(land, LA, LO)
    Dp = dijkstra(G, indices=[snap(x, y) for x, y in zip(ports.lat, ports.lon)])
    cell_node = {cid: snap(la, lo) for cid, la, lo in cells[["cell", "lat", "lon"]].itertuples(index=False)}
    D = Dp[:, [cell_node[c] for c in W.cell_id]].T if len(W) else np.zeros((0, len(ports)))
    HV = haversine_km(W.lat.values[:, None], W.lon.values[:, None], ports.lat.values[None], ports.lon.values[None])

    _, M = n_go(W, ports, D, usv_per_port=usv_per_port, return_missions=True)
    tag = tag_of(policy)
    M.drop(columns=[c for c in ["a_series"] if c in M.columns]).to_csv(os.path.join(out, f"missions_{tag}.csv"), index=False)
    go = M[M.status == "GO"]
    res = dict(policy=policy, n_cells=int(cts.cell_id.nunique()), n_windows=int(len(W)), GO=int(len(go)),
               feasibility_rate=float(len(go) / max(1, len(W))), cells_served=int(go.cell_id.nunique()),
               spray_min_mean=float(go.spray_min.mean()) if len(go) else 0.0,
               volume_l_mean=float(go.volume_l.mean()) if len(go) else 0.0,
               volume_l_total=float(go.volume_l.sum()) if len(go) else 0.0,
               dist_km_median=float(go.dist_km.median()) if len(go) else None,
               GO_straight_line=n_go(W, ports, HV, usv_per_port=usv_per_port),
               reasons=M.reason.value_counts().to_dict(),
               fleet_sensitivity=[dict(usv_per_port=k, GO=n_go(W, ports, D, usv_per_port=k)) for k in [1, 2, 5, 10, 20]])

    if sensitivity and len(W):
        chosen, rem, curve = [], list(range(len(ports))), []
        for k in range(1, len(ports) + 1):
            best, bg = None, -1
            for c in rem:
                sub = chosen + [c]
                g = n_go(W, ports.iloc[sub], D[:, sub], usv_per_port=usv_per_port)
                if g > bg:
                    best, bg = c, g
            chosen.append(best); rem.remove(best)
            curve.append(dict(k=k, port=ports.base_name.iloc[best], GO=bg, rate=bg / len(W)))
        res["greedy_ports"] = curve
        lopo = []
        for k in range(len(ports)):
            sub = [i for i in range(len(ports)) if i != k]
            lopo.append(dict(removed=ports.base_name.iloc[k], delta_GO=n_go(W, ports.iloc[sub], D[:, sub], usv_per_port=usv_per_port) - len(go)))
        res["leave_one_port_out"] = sorted(lopo, key=lambda x: x["delta_GO"])
        sens = []
        for name, vals in [("cruise_speed_kmh", [15, 20, 26, 35]), ("max_endurance_min", [300, 450, 600, 900]),
                           ("reserve_min", [20, 40, 60]), ("payload_l", [150, 300, 600]), ("max_spray_wind_ms", [7, 10, 13])]:
            for v in vals:
                p = Platform(**{name: v})
                if name == "max_spray_wind_ms":
                    Wv = opportunity_windows(cts, platform=p)
                    Dv = Dp[:, [cell_node[c] for c in Wv.cell_id]].T
                    g = n_go(Wv, ports, Dv, platform=p, usv_per_port=usv_per_port); n = len(Wv)
                else:
                    g = n_go(W, ports, D, platform=p, usv_per_port=usv_per_port); n = len(W)
                sens.append(dict(param=name, value=v, windows=n, GO=g, rate=float(g / max(1, n))))
        res["platform_sensitivity"] = sens
    json.dump(res, open(os.path.join(out, f"ops_{tag}.json"), "w"), indent=1, default=str)
    print(f"[operations] {policy}: {res['GO']} feasible of {res['n_windows']} windows", flush=True)
    return res


def run_scenarios(actions_file, cells_file, policy, out):
    """Scenarios S1 whole domain, S2 reachable belt, S3 fleet sizing in the belt,
    S4 ports and K mother ships placed by k-means on the unreachable windows."""
    from scipy.cluster.vq import kmeans2
    from scipy.sparse.csgraph import dijkstra
    cts, cells = load_policy_windows(actions_file, cells_file, policy)
    W = opportunity_windows(cts); P = PORTS.copy()
    land, lat, lon = land_mask()
    G, LA, LO = sea_graph(land, lat, lon); snap = snapper(land, LA, LO)
    node = {c: snap(la, lo) for c, la, lo in cells[["cell", "lat", "lon"]].itertuples(index=False)}
    wn = np.array([node[c] for c in W.cell_id])
    Dp = dijkstra(G, indices=[snap(x, y) for x, y in zip(P.lat, P.lon)])
    D = Dp[:, wn].T
    R = max_range_km(Platform())
    dmin_cell = {c: np.nanmin(Dp[:, node[c]]) for c in cells.cell}
    belt = np.array([dmin_cell[c] <= R for c in W.cell_id])
    rows, cell_rows, mission_rows = [], [], []

    def record(name, Wx, Px, Dx, k):
        g, M = n_go(Wx, Px, Dx, usv_per_port=k, return_missions=True)
        go = M[M.status == "GO"] if M is not None else pd.DataFrame(columns=["cell_id", "volume_l", "dist_km", "spray_min"])
        if len(go):
            cell_rows.append(go.groupby("cell_id").size().rename("GO").reset_index().assign(scenario=name, usv_per_base=k))
            mission_rows.append(go[["cell_id", "port", "dist_km", "spray_min", "volume_l"]].assign(scenario=name, usv_per_base=k))
        rows.append(dict(scenario=name, usv_per_base=k, n_bases=len(Px), windows=len(Wx), GO=g, rate=g / max(1, len(Wx)),
                         cells=Wx.cell_id.nunique(), cells_served=go.cell_id.nunique(),
                         cell_coverage=go.cell_id.nunique() / max(1, Wx.cell_id.nunique()),
                         vol_mean=float(go.volume_l.mean()) if len(go) else 0,
                         dist_med=float(go.dist_km.median()) if len(go) else None))
        print(f"[scenarios] {policy} {name}, {k} USVs per base: {100 * rows[-1]['rate']:.1f}% feasible", flush=True)

    for k in [5, 10, 20]:
        record("S1_whole_domain", W, P, D, k)
    Wb = W[belt].reset_index(drop=True); Db = D[belt]
    for k in [1, 2, 5, 10, 20]:
        record("S2_S3_reachable_belt", Wb, P, Db, k)
    far = W[~belt]
    for K in [2, 4, 6, 8]:
        cent, _ = kmeans2(far[["lat", "lon"]].values, K, seed=0, minit="++")
        nodes = [snap(la, lo) for la, lo in cent]
        B = pd.DataFrame({"base_name": [f"mother_ship_{i + 1}" for i in range(K)], "lat": LA.ravel()[nodes], "lon": LO.ravel()[nodes]})
        PP = pd.concat([P, B], ignore_index=True); DD = np.hstack([D, dijkstra(G, indices=nodes)[:, wn].T])
        for k in [5, 20]:
            record(f"S4_ports_and_{K}_mother_ships", W, PP, DD, k)
        if K == 4:
            B.to_csv(os.path.join(out, "mother_ships_K4.csv"), index=False)
    tag = tag_of(policy)
    if cell_rows:
        pd.concat(cell_rows).to_csv(os.path.join(out, f"cells_go_{tag}.csv"), index=False)
        pd.concat(mission_rows).to_csv(os.path.join(out, f"missions_go_{tag}.csv"), index=False)
    pd.DataFrame(rows).to_csv(os.path.join(out, f"scenarios_{tag}.csv"), index=False)
    pd.DataFrame({"cell": list(dmin_cell), "lat": cells.set_index("cell").loc[list(dmin_cell), "lat"].values,
                  "lon": cells.set_index("cell").loc[list(dmin_cell), "lon"].values,
                  "sea_dist_nearest_port_km": list(dmin_cell.values()),
                  "reachable": [v <= R for v in dmin_cell.values()]}).to_csv(os.path.join(out, "cells_reachability.csv"), index=False)
    json.dump(dict(max_range_km=R, belt_cells=int(sum(v <= R for v in dmin_cell.values())), total_cells=len(cells),
                   belt_windows=int(belt.sum()), total_windows=len(W)), open(os.path.join(out, "belt_info.json"), "w"), indent=1)


# =============================================================================
# 5. Summary tables
# =============================================================================

def make_tables(dirs):
    V, S, T = dirs["learn"], dirs["scen"], dirs["tab"]
    fp = os.path.join(V, "predictor_metrics.csv")
    if os.path.exists(fp):
        P = pd.read_csv(fp); MS = pd.read_csv(os.path.join(V, "predictor_multistep.csv"))
        rows = [dict(model="Persistence", R2=P.persistence_lcc_norm_R2.mean(), R2_sd=np.nan, RMSE=P.persistence_lcc_phys_RMSE.mean(),
                     MAE=P.persistence_lcc_phys_MAE.mean(), skill_1h_pct=0.0, skill_6h_pct=0.0, skill_24h_pct=0.0)]
        for p in [p for p in ["GRU", "TWIN", "WM"] if p in P.predictor.unique()]:
            d = P[P.predictor == p]; ms = MS[MS.predictor == p].groupby("lead_h").skill_vs_persistence.mean()
            rows.append(dict(model=p, R2=d.lcc_norm_R2.mean(), R2_sd=d.lcc_norm_R2.std(ddof=1), RMSE=d.lcc_phys_RMSE.mean(),
                             MAE=d.lcc_phys_MAE.mean(), skill_1h_pct=100 * d.skill_vs_persistence.mean(),
                             skill_6h_pct=100 * ms.get(6, np.nan), skill_24h_pct=100 * ms.get(24, np.nan)))
        pd.DataFrame(rows).round(4).to_csv(os.path.join(T, "table_prediction.csv"), index=False)
    fd = os.path.join(V, "decision_metrics.csv")
    if os.path.exists(fd):
        D = pd.read_csv(fd)
        A = D.groupby(["predictor", "decider"]).agg(
            benefit_pct=("benefit_per_step", lambda x: 100 * x.mean()), ci_lo_pct=("benefit_ci_lo", lambda x: 100 * x.mean()),
            ci_hi_pct=("benefit_ci_hi", lambda x: 100 * x.mean()), mean_action=("action_mean", "mean"),
            saturated_pct=("saturation_frac", lambda x: 100 * x.mean()), violation_pct=("violation_rate", lambda x: 100 * x.mean())).reset_index()
        A["decider"] = pd.Categorical(A.decider, DECIDERS); A = A.sort_values(["predictor", "decider"])
        A.round(3).to_csv(os.path.join(T, "table_decision.csv"), index=False)
    fs = os.path.join(S, "scenarios_gate_rule.csv")
    if os.path.exists(fs):
        sc = pd.read_csv(fs)
        sel = [("S1 whole domain", "S1_whole_domain", "17 ports", [5, 20]),
               ("S2 reachable belt", "S2_S3_reachable_belt", "17 ports", [5]),
               ("S3 fleet sizing", "S2_S3_reachable_belt", "17 ports", [1, 2, 10, 20]),
               ("S4 mother ships", "S4_ports_and_4_mother_ships", "17 ports and 4 ships", [5, 20])]
        rows = []
        for lab, s, bases, ks in sel:
            for k in ks:
                r = sc[(sc.scenario == s) & (sc.usv_per_base == k)]
                if len(r):
                    r = r.iloc[0]
                    rows.append(dict(scenario=lab, bases=bases, usv_per_base=k, windows=int(r.windows),
                                     feasible_pct=round(100 * r.rate, 1), cells_served_pct=round(100 * r.cell_coverage, 1)))
        pd.DataFrame(rows).to_csv(os.path.join(T, "table_scenarios.csv"), index=False)
    print("[tables] written to", T, flush=True)


# =============================================================================
# 6. Figures
# =============================================================================

def setup_matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 9.5, "axes.titleweight": "bold",
        "axes.labelsize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": .25,
        "grid.linestyle": "--", "legend.frameon": False, "savefig.bbox": "tight", "savefig.pad_inches": 0.04})
    return plt


DEC_COL = {"no_action": "#8c8c8c", "always_max": "#c0392b", "gate_rule": "#1b7837", "MPC_CEM": "#2166ac",
           "SAC_UTD2": "#762a83", "SAC_clipQ": "#e08214"}
PRED_COL = {"Persistence": "#6b6b6b", "GRU": "#2166ac", "TWIN": "#b2182b", "WM": "#4d9221"}
PRED_MK = {"GRU": "o", "TWIN": "s", "WM": "D"}
SCN_COL = {"S1": "#8c8c8c", "S2": "#2166ac", "S4": "#e08214"}


def save_fig(plt, fig, out, name, dpi, exts=("pdf", "png")):
    for ext in exts:
        fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=dpi)
    plt.close(fig); print("[figures] saved", name, flush=True)


def ci95(x):
    from scipy import stats
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return float(stats.t.ppf(.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else 0.0


def panel(ax, letter, x=-0.02, y=1.03):
    ax.text(x, y, f"({letter})", transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="right")


def fig_prediction(plt, dirs, dpi):
    f = os.path.join(dirs["learn"], "predictor_metrics.csv")
    if not os.path.exists(f):
        return
    d = pd.read_csv(f); preds = [p for p in ["GRU", "TWIN", "WM"] if p in d.predictor.unique()]
    fig, ax = plt.subplots(1, 2, figsize=(8.2, 4.9), constrained_layout=True)
    names = ["Persistence"] + preds
    vals = [d.persistence_lcc_norm_R2.mean()] + [d[d.predictor == p].lcc_norm_R2.mean() for p in preds]
    errs = [0] + [ci95(d[d.predictor == p].lcc_norm_R2) for p in preds]
    x = np.arange(len(names)); lo = min(vals) - 0.02
    ax[0].bar(x, vals, yerr=errs, color=[PRED_COL[n] for n in names], width=.62, capsize=3, error_kw={"lw": .8})
    for xi, v in zip(x, vals):
        ax[0].text(xi, lo + 0.002, f"{v:.3f}", ha="center", va="bottom", fontsize=8, color="white", fontweight="bold")
    ax[0].set_xticks(x, names); ax[0].set_ylim(lo, max(vals) + 0.012)
    ax[0].set_ylabel("R² of LCC, 1 h ahead (test)"); ax[0].set_title("One-step skill"); ax[0].grid(axis="x", visible=False); panel(ax[0], "a")
    f2 = os.path.join(dirs["learn"], "predictor_multistep.csv")
    if os.path.exists(f2):
        m = pd.read_csv(f2)
        for p in preds:
            s = m[m.predictor == p].groupby("lead_h").skill_vs_persistence.agg(["mean", ci95])
            ax[1].errorbar(s.index, 100 * s["mean"], yerr=100 * s["ci95"], marker=PRED_MK[p], ms=4, lw=1.4, capsize=2, color=PRED_COL[p], label=p)
        ax[1].axhline(0, color="k", lw=.7)
        ax[1].set_xscale("log"); ax[1].set_xticks([1, 3, 6, 12, 24], ["1", "3", "6", "12", "24"]); ax[1].minorticks_off()
        ax[1].set_xlabel("Lead time (h)"); ax[1].set_ylabel("Skill vs persistence (%)"); ax[1].set_title("Gain over persistence with lead time")
        ax[1].legend(loc="upper left"); panel(ax[1], "b")
    save_fig(plt, fig, dirs["fig"], "Fig_A_prediction_skill", dpi)


def fig_decision(plt, dirs, dpi):
    from matplotlib.lines import Line2D
    f = os.path.join(dirs["learn"], "decision_metrics.csv")
    if not os.path.exists(f):
        return
    d = pd.read_csv(f); preds = [p for p in ["GRU", "TWIN", "WM"] if p in d.predictor.unique()]
    order = [k for k in DECIDERS if k in d.decider.unique()]
    fig = plt.figure(figsize=(8.6, 8.4), constrained_layout=True); gs = fig.add_gridspec(2, 2, width_ratios=[1.1, 1])
    ax = fig.add_subplot(gs[:, 0]); off = np.linspace(-.22, .22, len(preds))
    for j, p in enumerate(preds):
        s = d[d.predictor == p].groupby("decider").benefit_per_step.agg(["mean", ci95]).reindex(order)
        ax.errorbar(100 * s["mean"], np.arange(len(order)) + off[j], xerr=100 * s["ci95"], fmt=PRED_MK[p], ms=4.5,
                    color=PRED_COL[p], capsize=2, lw=1, label=p)
    ax.axvline(0, color="k", lw=.7); ax.set_yticks(np.arange(len(order)), [DEC_LABEL[k] for k in order]); ax.invert_yaxis()
    ax.set_xlabel("Benefit vs no action (ΔLCC, % points per step)"); ax.set_title("Decision benefit (mean ± 95% CI)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=3, fontsize=7.5); ax.grid(axis="y", visible=False); panel(ax, "a")
    ax = fig.add_subplot(gs[0, 1])
    agg = d.groupby(["predictor", "decider"]).agg(b=("benefit_per_step", "mean"), v=("violation_rate", "mean"),
                                                   s=("saturation_frac", "mean"), a=("action_mean", "mean")).reset_index()
    for _, r in agg.iterrows():
        ax.scatter(100 * r.v, 100 * r.b, marker=PRED_MK.get(r.predictor, "o"), s=38, color=DEC_COL[r.decider], edgecolor="k", linewidth=.4, zorder=3)
    ax.axhline(0, color="k", lw=.7); ax.set_xlabel("No-go violation rate (%)"); ax.set_ylabel("Benefit (% points per step)")
    ax.set_title("Benefit and violation rate"); panel(ax, "b")
    hd = [Line2D([], [], marker="o", ls="", mfc=DEC_COL[k], mec="k", label=DEC_LABEL[k]) for k in order]
    hd += [Line2D([], [], marker=PRED_MK[p], ls="", mfc="white", mec="k", label=p) for p in preds]
    ax.legend(handles=hd, loc="center", bbox_to_anchor=(0.55, 0.42), fontsize=7, ncol=2, frameon=True, framealpha=.9)
    ax = fig.add_subplot(gs[1, 1]); y = np.arange(len(order)); h = .8 / len(preds)
    for j, p in enumerate(preds):
        s = agg[agg.predictor == p].set_index("decider").reindex(order)
        ax.barh(y + (j - (len(preds) - 1) / 2) * h, s.a, h * .95, color=PRED_COL[p], alpha=.85, label=f"{p}: mean a")
        ax.scatter(s.s, y + (j - (len(preds) - 1) / 2) * h, marker="|", s=60, color="k", zorder=3)
    ax.set_yticks(y, [DEC_LABEL[k] for k in order]); ax.invert_yaxis(); ax.set_xlim(0, 1.05)
    ax.set_xlabel("Mean intensity a (bars) and saturated share (ticks)"); ax.set_title("Action intensity"); ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=len(preds), fontsize=7); panel(ax, "c")
    save_fig(plt, fig, dirs["fig"], "Fig_B_decision_benchmark", dpi)


def fig_maps(plt, dirs, dpi, ops_actions):
    import matplotlib.colors as mcolors
    from matplotlib.lines import Line2D
    from scipy.interpolate import griddata
    from scipy.ndimage import gaussian_filter
    from scipy.spatial import cKDTree
    import cartopy.crs as ccrs
    import cartopy.feature as cf
    cr = os.path.join(dirs["scen"], "cells_reachability.csv"); cg = os.path.join(dirs["scen"], "cells_go_gate_rule.csv")
    if not (os.path.exists(cr) and os.path.exists(cg)):
        print("[figures] maps skipped (scenario outputs missing)"); return
    C = pd.read_csv(cr); G = pd.read_csv(cg)
    act = None
    if os.path.exists(ops_actions):
        A = pd.read_parquet(ops_actions, columns=["policy", "cell", "action"])
        act = A[A.policy == "SAC_UTD2"].groupby("cell").action.mean()
    mw = os.path.join(dirs["ops"], "missions_gate_rule.csv")
    win = pd.read_csv(mw).groupby("cell_id").size() if os.path.exists(mw) else None
    ms = os.path.join(dirs["scen"], "mother_ships_K4.csv")
    MS = pd.read_csv(ms) if os.path.exists(ms) else None

    def smooth_field(lat, lon, val, res=0.05, sigma=1.2):
        """Cell values (0.25 degree) interpolated to a smooth 0.05 degree sea field for display."""
        glon = np.arange(MAP_EXTENT[0], MAP_EXTENT[1] + res, res); glat = np.arange(MAP_EXTENT[2], MAP_EXTENT[3] + res, res)
        GX, GY = np.meshgrid(glon, glat); pts = np.c_[lon, lat]
        lin = griddata(pts, val, (GX, GY), method="linear"); near = griddata(pts, val, (GX, GY), method="nearest")
        f = np.where(np.isfinite(lin), lin, near)
        dd, _ = cKDTree(pts).query(np.c_[GX.ravel(), GY.ravel()]); f = f.ravel(); f[dd > 0.3] = np.nan; f = f.reshape(GX.shape)
        m = np.isfinite(f); fs = gaussian_filter(np.where(m, f, 0), sigma); w = gaussian_filter(m.astype(float), sigma)
        return GX, GY, np.where(m, fs / np.maximum(w, 1e-6), np.nan)

    def geo_axes(fig, spec):
        ax = fig.add_subplot(spec, projection=ccrs.PlateCarree()); ax.set_extent(MAP_EXTENT, crs=ccrs.PlateCarree()); return ax

    def geo_finish(ax, left=True, bottom=True):
        ax.add_feature(cf.LAND.with_scale("50m"), facecolor="white", edgecolor="none", zorder=3)
        ax.coastlines("50m", linewidth=.6, zorder=4)
        gl = ax.gridlines(draw_labels=True, linewidth=.4, color="#999", alpha=.6, linestyle="--", zorder=5)
        gl.top_labels = gl.right_labels = False; gl.left_labels = left; gl.bottom_labels = bottom
        gl.xlabel_style = gl.ylabel_style = {"size": 6.5}

    def heat(ax, lat, lon, val, cmap, norm):
        GX, GY, F = smooth_field(lat, lon, val)
        return ax.pcolormesh(GX, GY, F, cmap=cmap, norm=norm, shading="auto", transform=ccrs.PlateCarree(), zorder=1, rasterized=True)

    def ports_layer(ax):
        ax.scatter(PORTS.lon, PORTS.lat, marker="^", s=14, c="#d7191c", edgecolor="k", linewidth=.4, zorder=6, transform=ccrs.PlateCarree())

    def go(scn, k):
        g = G[(G.scenario == scn) & (G.usv_per_base == k)].set_index("cell_id").GO
        return C.cell.map(g).fillna(0).values

    fig = plt.figure(figsize=(10.5, 8.6)); gs = fig.add_gridspec(2, 3, wspace=0.14, hspace=0.30)

    def cbar(pm, ax, label):
        cb = fig.colorbar(pm, ax=ax, orientation="horizontal", fraction=.046, pad=.075, aspect=28); cb.set_label(label, fontsize=7.5)
        cb.ax.tick_params(labelsize=6.5)

    ax = geo_axes(fig, gs[0, 0])
    d = np.minimum(C.sea_dist_nearest_port_km.values, 1500)
    pm = heat(ax, C.lat, C.lon, d, "cividis_r", mcolors.Normalize(0, 1000))
    GX, GY, F = smooth_field(C.lat, C.lon, d, sigma=0.8)
    ax.contour(GX, GY, F, levels=[max_range_km(Platform())], colors="#d7191c", linewidths=1.1, zorder=2, transform=ccrs.PlateCarree())
    ports_layer(ax); geo_finish(ax, bottom=False); ax.set_title("(a) Distance to nearest port", loc="left")
    cbar(pm, ax, "km  (red line = 120 km platform range)")
    ax = geo_axes(fig, gs[0, 1])
    if act is not None:
        pm = heat(ax, C.lat, C.lon, C.cell.map(act).values, "YlGnBu", mcolors.Normalize(0, 1)); cbar(pm, ax, "mean spray intensity a (SAC-UTD2)")
    ax.set_title("(b) Decision intensity", loc="left"); geo_finish(ax, left=False, bottom=False)
    ax = geo_axes(fig, gs[0, 2])
    if win is not None:
        pm = heat(ax, C.lat, C.lon, C.cell.map(win).fillna(0).values, "Blues", mcolors.Normalize(0, np.nanpercentile(win, 98)))
        cbar(pm, ax, "opportunity windows per cell (test period)")
    ax.set_title("(c) Opportunity windows", loc="left"); geo_finish(ax, left=False, bottom=False)
    vals = [go("S2_S3_reachable_belt", 5), go("S2_S3_reachable_belt", 20), go("S4_ports_and_4_mother_ships", 20)]
    allv = np.concatenate(vals); vmax = max(2, np.nanpercentile(allv[allv > 0], 98)) if (allv > 0).any() else 2
    norm = mcolors.Normalize(0.5, vmax); cmap = plt.get_cmap("inferno_r").copy(); cmap.set_under("#eef3f8")
    titles = ["(d) S2, 5 USVs per port", "(e) S3, 20 USVs per port", "(f) S4, ports and 4 mother ships"]
    for j, (v, t_) in enumerate(zip(vals, titles)):
        ax = geo_axes(fig, gs[1, j])
        pm = heat(ax, C.lat, C.lon, v, cmap, norm); ports_layer(ax)
        if j == 2 and MS is not None:
            ax.scatter(MS.lon, MS.lat, marker="s", s=30, c="#00a6a6", edgecolor="k", linewidth=.5, zorder=6, transform=ccrs.PlateCarree())
        geo_finish(ax, left=(j == 0)); ax.set_title(t_, loc="left"); cbar(pm, ax, "feasible missions per cell")
    h = [Line2D([], [], marker="^", ls="", mfc="#d7191c", mec="k", label="Port (17)"),
         Line2D([], [], marker="s", ls="", mfc="#00a6a6", mec="k", label="Mother ship (S4)"),
         Line2D([], [], color="#d7191c", label="120 km platform range")]
    fig.legend(handles=h, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0))
    save_fig(plt, fig, dirs["fig"], "Fig_C_maps_mosaic", dpi)


def fig_fleet(plt, dirs, dpi):
    from matplotlib.lines import Line2D
    fs = sorted(glob.glob(os.path.join(dirs["scen"], "scenarios_*.csv")))
    if not fs:
        return
    S = pd.concat([pd.read_csv(f).assign(policy=os.path.basename(f)[len("scenarios_"):-4]) for f in fs])
    pol_ls = {"gate_rule": "-", "SAC_UTD2": "--"}; pol_lab = {"gate_rule": "gate rule", "SAC_UTD2": "SAC-UTD2"}
    sc = [("S1", "S1_whole_domain", "S1, whole domain"), ("S2", "S2_S3_reachable_belt", "S2 and S3, reachable belt"),
          ("S4", "S4_ports_and_4_mother_ships", "S4, ports and 4 mother ships")]
    fig, ax = plt.subplots(2, 2, figsize=(9.2, 8.6), constrained_layout=True); ax = ax.ravel()
    for key, scn, _ in sc:
        for pol, g0 in S[S.scenario == scn].groupby("policy"):
            g = g0.sort_values("usv_per_base")
            ax[0].plot(g.usv_per_base, 100 * g.rate, ls=pol_ls.get(pol, "-"), marker="o", ms=3.5, color=SCN_COL[key])
            ax[1].plot(g.usv_per_base, 100 * g.cell_coverage, ls=pol_ls.get(pol, "-"), marker="o", ms=3.5, color=SCN_COL[key])
    for a_, yl, t in [(ax[0], "Feasible windows (%)", "Feasibility vs fleet size"), (ax[1], "Cells served (%)", "Spatial coverage vs fleet size")]:
        a_.set_xscale("log"); a_.set_xticks([1, 2, 5, 10, 20], ["1", "2", "5", "10", "20"]); a_.minorticks_off()
        a_.set_xlabel("USVs per base"); a_.set_ylabel(yl); a_.set_title(t)
    h = [Line2D([], [], color=SCN_COL[k], lw=2, label=l) for k, _, l in sc] + [Line2D([], [], color="k", ls=v, label=pol_lab[p]) for p, v in pol_ls.items()]
    ax[0].legend(handles=h, loc="upper left"); panel(ax[0], "a"); panel(ax[1], "b")
    oj = os.path.join(dirs["ops"], "ops_gate_rule.json")
    if os.path.exists(oj):
        o = json.load(open(oj))
        if "greedy_ports" in o:
            c = pd.DataFrame(o["greedy_ports"])
            ax[2].plot(c.k, 100 * c.rate, "o-", color="#2166ac", ms=3.5)
            ax[2].set_xticks(c.k, c.port, rotation=60, ha="right", fontsize=6.5); ax[2].set_ylabel("Feasible windows (%)")
            ax[2].set_title("Ports added in greedy order (S1, 5 USVs/port)"); panel(ax[2], "c")
            s = pd.DataFrame(o["platform_sensitivity"]); base = 100 * o["feasibility_rate"]
            lab = {"cruise_speed_kmh": "Cruise speed", "max_endurance_min": "Endurance", "reserve_min": "Reserve",
                   "payload_l": "Payload", "max_spray_wind_ms": "Max spray wind"}
            rows = []
            for p_, g in s.groupby("param"):
                lo, hi = g.sort_values("value").iloc[0], g.sort_values("value").iloc[-1]
                rows.append((lab[p_], 100 * lo.rate - base, 100 * hi.rate - base, lo.value, hi.value))
            rows.sort(key=lambda r: max(abs(r[1]), abs(r[2])))
            y = np.arange(len(rows))
            ax[3].barh(y - .19, [r[1] for r in rows], color="#b2182b", height=.36, label="lowest value tested")
            ax[3].barh(y + .19, [r[2] for r in rows], color="#2166ac", height=.36, label="highest value tested")
            ax[3].set_yticks(y, [f"{r[0]}  ({r[3]:g} to {r[4]:g})" for r in rows]); ax[3].axvline(0, color="k", lw=.7)
            ax[3].set_xlabel("Change in feasible windows (% points)"); ax[3].set_title("Platform sensitivity (one at a time)")
            ax[3].legend(loc="lower right"); ax[3].grid(axis="y", visible=False); panel(ax[3], "d")
    save_fig(plt, fig, dirs["fig"], "Fig_E_fleet_ports_platform", dpi)


def fig_missions(plt, dirs, dpi):
    f = os.path.join(dirs["scen"], "missions_go_gate_rule.csv")
    if not os.path.exists(f):
        return
    M = pd.read_csv(f)
    groups = [("S2, 5", ("S2_S3_reachable_belt", 5)), ("S3, 20", ("S2_S3_reachable_belt", 20)), ("S4, 20", ("S4_ports_and_4_mother_ships", 20))]
    cols = ["#2166ac", "#5aa0d6", "#e08214"]
    fig, ax = plt.subplots(1, 3, figsize=(8.4, 4.8), constrained_layout=True)
    for a_, (c, t, u) in zip(ax, [("dist_km", "Distance from port to target", "km"), ("spray_min", "Active spray time", "min"),
                                  ("volume_l", "Release volume", "L")]):
        data = [M[(M.scenario == s) & (M.usv_per_base == k)][c].values for _, (s, k) in groups]
        bp = a_.boxplot(data, widths=.5, patch_artist=True, showfliers=False, medianprops={"color": "k"})
        for b, col in zip(bp["boxes"], cols):
            b.set_facecolor(col); b.set_alpha(.8)
        for i, x in enumerate(data):
            if len(x):
                a_.text(i + 1.31, np.median(x), f"{np.median(x):.0f}", ha="left", va="center", fontsize=7.5, fontweight="bold")
        a_.set_xticks([1, 2, 3], [g for g, _ in groups]); a_.set_ylabel(u); a_.set_title(t); a_.grid(axis="x", visible=False)
    for i, a_ in enumerate(ax):
        panel(a_, "abc"[i])
    fig.supxlabel("Scenario and USVs per base (labels: medians; gate-rule policy)", fontsize=8)
    save_fig(plt, fig, dirs["fig"], "Fig_F_mission_characteristics", dpi)


def fig_architecture(plt, dirs, dpi):
    """Layered diagram of the framework."""
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Rectangle, Ellipse, Polygon, Arc
    W, H = 140, 200
    fig = plt.figure(figsize=(6.2, 6.2 * H / W)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
    INK, MUTED = "#1f2933", "#52606d"

    def ic_db(x, y, c, s=1.0):
        w, h = 3.2 * s, 3.6 * s
        ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, fc=c, ec="none"))
        ax.add_patch(Ellipse((x, y - h / 2), w, 1.1 * s, fc=c, ec=c, lw=1.2))
        ax.add_patch(Ellipse((x, y + h / 2), w, 1.1 * s, fc="white", ec=c, lw=1.2))
        ax.add_patch(Arc((x, y), w, 1.1 * s, theta1=180, theta2=360, ec="white", lw=.9))

    def ic_grid(x, y, c, s=1.0):
        for i in range(3):
            for j in range(3):
                ax.add_patch(Rectangle((x - 1.6 * s + i * 1.1 * s, y - 1.6 * s + j * 1.1 * s), .95 * s, .95 * s, fc=c, ec="white",
                                       lw=.4, alpha=.35 + .2 * ((i + j) % 3)))

    def ic_nn(x, y, c, s=1.0):
        L = [[-1.1, 0, 1.1], [-1.6, -.55, .55, 1.6], [-.6, .6]]; xs = [x - 1.8 * s, x, x + 1.8 * s]
        for k in range(2):
            for y1 in L[k]:
                for y2 in L[k + 1]:
                    ax.plot([xs[k], xs[k + 1]], [y + y1 * s, y + y2 * s], color=c, lw=.35, alpha=.7)
        for k in range(3):
            for yy in L[k]:
                ax.add_patch(Circle((xs[k], y + yy * s), .38 * s, fc="white", ec=c, lw=1.0, zorder=3))

    def ic_loop(x, y, c, s=1.0):
        ax.add_patch(Arc((x, y), 3.4 * s, 3.4 * s, theta1=40, theta2=340, ec=c, lw=1.6))
        tip = np.array([x + 1.7 * s * np.cos(np.radians(40)), y + 1.7 * s * np.sin(np.radians(40))])
        ax.add_patch(Polygon([tip + [-.7 * s, .5 * s], tip + [.6 * s, .45 * s], tip + [0, -.7 * s]], fc=c, ec="none"))

    def ic_policy(x, y, c, s=1.0):
        P = [(0, 1.2), (-1.3, -.2), (1.3, -.2), (.5, -1.4), (2.1, -1.4)]
        for i, j in [(0, 1), (0, 2), (2, 3), (2, 4)]:
            ax.plot([x + P[i][0] * s, x + P[j][0] * s], [y + P[i][1] * s, y + P[j][1] * s], color=c, lw=1)
        for px, py in P:
            ax.add_patch(Circle((x + px * s, y + py * s), .42 * s, fc=c, ec="white", lw=.6, zorder=3))

    def ic_route(x, y, c, s=1.0):
        pts = np.array([[-1.7, -1.2], [-.6, .2], [.5, -.4], [1.5, .9]]) * s + [x, y]
        ax.plot(pts[:, 0], pts[:, 1], color=c, lw=1.3, ls=(0, (2, 1)))
        ax.add_patch(Circle(pts[0], .45 * s, fc=c, ec="none")); ax.add_patch(Circle(pts[-1] + [0, .45 * s], .55 * s, fc=c, ec="none"))
        ax.add_patch(Polygon([pts[-1] + [-.5 * s, .3 * s], pts[-1] + [.5 * s, .3 * s], pts[-1] - [0, .6 * s]], fc=c))
        ax.add_patch(Circle(pts[-1] + [0, .45 * s], .22 * s, fc="white", ec="none", zorder=3))

    def ic_chart(x, y, c, s=1.0):
        for i, h in enumerate([1.2, 2.2, 1.6, 2.9]):
            ax.add_patch(Rectangle((x - 1.8 * s + i * .95 * s, y - 1.5 * s), .7 * s, h * s, fc=c, ec="none", alpha=.55 + .1 * i))
        ax.plot([x - 2 * s, x + 2 * s], [y - 1.5 * s, y - 1.5 * s], color=c, lw=.8)

    def ic_map(x, y, c, s=1.0):
        ax.add_patch(Polygon([[x - 1.9 * s, y - 1.3 * s], [x - .6 * s, y - .9 * s], [x + .6 * s, y - 1.3 * s], [x + 1.9 * s, y - .9 * s],
                              [x + 1.9 * s, y + 1.3 * s], [x + .6 * s, y + .9 * s], [x - .6 * s, y + 1.3 * s], [x - 1.9 * s, y + .9 * s]],
                             fc="white", ec=c, lw=1.1))
        ax.plot([x - .6 * s, x - .6 * s], [y - .9 * s, y + 1.3 * s], color=c, lw=.6)
        ax.plot([x + .6 * s, x + .6 * s], [y - 1.3 * s, y + .9 * s], color=c, lw=.6)
        ax.add_patch(Circle((x + .1 * s, y + .1 * s), .4 * s, fc=c))

    ICON = dict(db=ic_db, grid=ic_grid, nn=ic_nn, loop=ic_loop, policy=ic_policy, route=ic_route, chart=ic_chart, map=ic_map)

    def card(x, y, w, h, c, icon, title, sub=None):
        ax.add_patch(FancyBboxPatch((x + .35, y - .35), w, h, boxstyle="round,pad=0,rounding_size=1.1", fc="#000", ec="none", alpha=.07))
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.1", fc="white", ec=c, lw=1.1))
        ax.add_patch(Rectangle((x, y + .9), .9, h - 1.8, fc=c, ec="none"))
        ICON[icon](x + 5.4, y + h / 2, c, 1.0)
        ax.text(x + 10.5, y + h / 2 + (1.8 if sub else 0), title, fontsize=9.2, fontweight="bold", color=INK, va="center")
        if sub:
            ax.text(x + 10.5, y + h / 2 - 2.0, sub, fontsize=7.6, color=MUTED, va="center")

    def chip(x, y, w, txt, c, h=4.2):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=2.0", fc=c, ec="none"))
        ax.text(x + w / 2, y + h / 2, txt, fontsize=8, color="white", fontweight="bold", ha="center", va="center")

    def down(x, y1, y2, c="#9aa5b1"):
        ax.add_patch(FancyArrowPatch((x, y1), (x, y2), arrowstyle="simple,head_width=9,head_length=8,tail_width=3.4", fc=c, ec="none",
                                     mutation_scale=1, zorder=5))

    rows = [("INGEST", "#2563eb"), ("LEARN", "#059669"), ("DECIDE", "#7c3aed"), ("DEPLOY", "#ea580c"), ("EVALUATE", "#0f766e")]
    mods = [
        [("db", "ERA5 cube", "hourly, 0.25°, 2021 to 2025"), ("grid", "Sea-cell mask", "1546 marine cells"),
         ("grid", "Robust scaling", "median / IQR"), ("chart", "Year-blocked split", "70 / 15 / 15")],
        [("nn", "GRU", "recurrent dynamics"), ("nn", "TWIN", "MLP surrogate"), ("nn", "WM", "stochastic latent model"),
         ("chart", "Persistence", "reference forecast")],
        [("loop", "Simulator", "ΔLCC = a × g × ΔLCCmax"), ("policy", "Gate rule", "threshold baseline"), ("policy", "MPC-CEM", "planning"),
         ("policy", "SAC", "UTD-2 and clip-Q")],
        [("grid", "Windows", "a ≥ 0.05 and g ≥ 0.15"), ("route", "Sea-route graph", "Dijkstra on 0.05° mask"),
         ("map", "Mission planner", "17 ports, capacity, wind"), ("chart", "Volume model", "q = a × q_max")],
        [("chart", "Forecast skill", "vs persistence, 1 to 24 h"), ("chart", "Decision benefit", "CRN and bootstrap CI"),
         ("map", "Accessibility map", "reachable belt"), ("chart", "Fleet sizing", "USVs per port")],
    ]
    art = ["NetCDF data", "trained models", "hourly actions", "mission records", "maps and tables"]
    top, band, gap = H - 7, 34.0, 4.2
    lx, lw, cx, cw, cg, ch = 2.5, 12, 17.5, 45.5, 2.6, 13.0
    axx = cx + 2 * cw + cg + 3.0; aw = W - axx - 2.0
    for r, ((name, c), mm) in enumerate(zip(rows, mods)):
        yb = top - (r + 1) * band - r * gap
        ax.add_patch(FancyBboxPatch((lx, yb), W - lx - 2.0, band, boxstyle="round,pad=0,rounding_size=2.2", fc=c, ec="none", alpha=.06))
        ax.add_patch(FancyBboxPatch((lx, yb), lw, band, boxstyle="round,pad=0,rounding_size=2.2", fc=c, ec="none"))
        ax.text(lx + lw / 2, yb + band / 2, name, color="white", fontsize=10, fontweight="bold", ha="center", va="center", rotation=90)
        for k, (ic, t, sb) in enumerate(mm):
            card(cx + (k % 2) * (cw + cg), yb + band - 2.6 - ch - (k // 2) * (ch + 3.0), cw, ch, c, ic, t, sb)
        ya = yb + band / 2 if r != 3 else yb + band - 7.5
        ax.add_patch(FancyBboxPatch((axx, ya - 4.5), aw, 9, boxstyle="round,pad=0,rounding_size=1.8", fc="#1f2933", ec="none"))
        ax.text(axx + aw / 2, ya, art[r], color="#e4e7eb", fontsize=7.6, ha="center", va="center")
        ax.plot([cx + 2 * cw + cg + .3, axx - .3], [ya] * 2, color="#9aa5b1", lw=.9, ls=":")
        if r < 4:
            down(cx + cw + cg / 2, yb + .6, yb - gap - .4)
        if r == 3:
            cwid = aw / 2 - .6
            for j, (sname, sc) in enumerate([("S1", "#6b7280"), ("S2", "#2563eb"), ("S3", "#7c3aed"), ("S4", "#ea580c")]):
                chip(axx + (j % 2) * (cwid + 1.2), yb + 1.8 + (1 - j // 2) * 5.2, cwid, sname, sc)
            ax.text(axx + aw / 2, yb + 14.4, "scenarios", fontsize=7.2, color=MUTED, ha="center", fontweight="bold")
    ax.text(axx + aw / 2, top + 2.2, "Artefacts", fontsize=8, color=MUTED, ha="center", fontweight="bold")
    save_fig(plt, fig, dirs["fig"], "Fig_0_architecture", dpi, exts=("pdf", "eps", "png"))


def make_figures(dirs, dpi, ops_actions):
    plt = setup_matplotlib()
    fig_architecture(plt, dirs, dpi)
    fig_prediction(plt, dirs, dpi)
    fig_decision(plt, dirs, dpi)
    fig_maps(plt, dirs, dpi, ops_actions)
    fig_fleet(plt, dirs, dpi)
    fig_missions(plt, dirs, dpi)


# =============================================================================
# Main
# =============================================================================

def parse_args():
    ap = argparse.ArgumentParser(description="Prediction, decision and deployment framework for USV mission planning.")
    ap.add_argument("--era5", default=ERA5_PATH, help="ERA5 NetCDF file (time, lat, lon)")
    ap.add_argument("--out", default=OUTPUT_DIR, help="output folder")
    ap.add_argument("--stages", nargs="+", default=["learn", "ops", "figures", "tables"],
                    choices=["learn", "ops", "figures", "tables"], help="stages to run")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--predictors", nargs="+", default=["GRU", "TWIN", "WM"], choices=["GRU", "TWIN", "WM"])
    ap.add_argument("--ops_predictor", default="GRU", help="predictor whose hourly decisions feed the operational layer")
    ap.add_argument("--lsm", default=None, help="optional ERA5 land-sea mask file (otherwise global-land-mask is used)")
    ap.add_argument("--max_cells", type=int, default=None, help="random subset of marine cells (testing)")
    ap.add_argument("--usv_per_port", type=int, default=5)
    ap.add_argument("--dpi", type=int, default=1000)
    ap.add_argument("--no_sensitivity", action="store_true", help="skip port and platform sensitivity")
    ap.add_argument("--quick", action="store_true", help="short smoke test with reduced settings")
    args, _ = ap.parse_known_args()   # tolerant of notebook kernel arguments
    return args


def main():
    a = parse_args()
    if a.quick:
        CFG.update(pred_epochs=2, pred_steps_per_epoch=5, rl_steps=200, n_eval_episodes=20, cem_pop=32, cem_iters=2)
        a.seeds = a.seeds[:1]; a.dpi = min(a.dpi, 150); a.no_sensitivity = True
        a.max_cells = a.max_cells or 200
    dirs = out_dirs(os.path.abspath(a.out))
    t0 = time.time()
    if "learn" in a.stages:
        if not a.era5 or not os.path.exists(a.era5):
            sys.exit("ERA5 file not found: set ERA5_PATH or pass --era5")
        run_learning(a.era5, dirs, a.seeds, a.predictors, a.lsm, a.max_cells)
    acts = os.path.join(dirs["learn"], f"cell_actions_{a.ops_predictor}_s{a.seeds[0]}.parquet")
    cells = os.path.join(dirs["learn"], "cells.csv")
    if "ops" in a.stages:
        if not os.path.exists(acts):
            sys.exit(f"hourly decisions not found: {acts} (run the learn stage first)")
        for p in OPS_POLICIES:
            run_operations(acts, cells, p, dirs["ops"], a.usv_per_port, sensitivity=not a.no_sensitivity and p == "gate_rule")
        for p in SCENARIO_POLICIES:
            run_scenarios(acts, cells, p, dirs["scen"])
    if "tables" in a.stages:
        make_tables(dirs)
    if "figures" in a.stages:
        make_figures(dirs, a.dpi, acts)
    print(f"finished in {time.time() - t0:.0f} s, outputs in {dirs['root']}")


if __name__ == "__main__":
    main()
