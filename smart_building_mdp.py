#!/usr/bin/env python3
"""
AI-Driven Energy Management & Demand Response for Smart Buildings using MDPs
22MAT220 - Mathematics for Computing III  (Theme C: Probability & Stochastic Processes)

Adapted for multi-zone smart building dataset with columns:
  Date, z*_AC*(kW), z*_Light(kW), z*_Plug(kW), z*_S1(degC), z*_S1(RH%), z*_S1(lux)

Pipeline
  1. Load the building dataset (1-min / 10-min / hourly) -> resample to hourly
  2. Estimate the model from data   -> Markov chains (occupancy, outdoor temp) + least-squares thermal model
  3. Build the MDP                  -> states, actions, transition probabilities, reward
  4. Solve it                       -> Value Iteration (model-based)  and  Q-learning (model-free)
  5. Evaluate on held-out REAL days -> compare with rule-based baselines
  6. Extra experiments              -> demand-response (DR) effect, comfort-weight (Pareto) sweep

Run:  python smart_building_mdp.py --data your_dataset.csv --out results
All core algorithms (Value Iteration, Q-learning, Markov-chain estimation, least squares) are
implemented here from scratch with NumPy; SciPy is only used for the Gaussian CDF.
"""
import argparse, os, re, time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm

# ----------------------------------------------------------------------------------------
# 0. Design constants (all are assumptions you can change and discuss in the report)
# ----------------------------------------------------------------------------------------
ACTION_KW = np.array([0.0, 1.0, 2.0, 3.0])          # HVAC electrical power for OFF/LOW/MED/HIGH (normalized per unit)
ACTION_NAMES = ["OFF", "LOW", "MED", "HIGH"]
NA = len(ACTION_KW)
GAIN_C_PER_KW = 0.7                                   # deg C change per hour per kW of HVAC
STEP_C = 0.5                                          # temperature bin width
NO, NZ = 3, 4                                         # occupancy levels, outdoor-temp levels
OCC_NAMES = ["Low", "Med", "High"]
OCC_WEIGHT = np.array([0.3, 1.0, 1.5])                # comfort matters more when people are present
# Illustrative time-of-use tariff (currency units / kWh); replace with a real tariff if available
PRICE = np.array([5.0] * 6 + [7.0] * 12 + [10.0] * 4 + [5.0] * 2)   # h0-5 off-peak, 6-17 normal, 18-21 peak, 22-23 off-peak
DR_HOURS = np.zeros(24); DR_HOURS[18:22] = 1.0        # demand-response event window = evening peak
ALPHA, BETA, GAMMA_DR, DISC = 1.0, 3.0, 2.0, 0.95     # cost weight, comfort weight, DR weight, discount factor
N_BLOCKS = 8                                          # 3-hour blocks for time-varying Markov chains


# ----------------------------------------------------------------------------------------
# 1. Data
# ----------------------------------------------------------------------------------------
def _estimate_outdoor_temp(h):
    """
    Estimate hourly outdoor temperature when no outdoor sensor column is present.
    Uses unconditioned indoor baseline (low-AC hours) + daily variation + 24h diurnal cycle.
    """
    ac = h["ac_kw"]
    low_ac = h["Tin"][ac <= max(0.2, ac.quantile(0.25))]
    base_T = float(low_ac.mean()) if len(low_ac) >= 12 else float(h["Tin"].quantile(0.85))
    # Ensure realistic ambient cooling-season offset above conditioned indoor mean
    base_T = max(base_T + 1.5, float(h["Tin"].mean()) + 2.5)
    hrs = h.index.hour.values
    # Diurnal swing: coolest around 05:00, warmest around 15:00 (+/- 3.5 deg C)
    diurnal = 3.5 * np.sin(2.0 * np.pi * (hrs - 9.0) / 24.0)
    # Slow day-to-day drift from daily max indoor temperature
    daily_shift = h["Tin"].groupby(h.index.date).transform("max") - h["Tin"].max()
    return base_T + diurnal + 0.5 * daily_shift.values


def load_hourly(path):
    """Multi-zone smart building dataset (Date, z*_AC*(kW), z*_Light(kW), z*_Plug(kW), z*_S1(degC), ...) -> hourly table."""
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]

    date_col = next((c for c in ["Date", "date", "Timestamp", "timestamp"] if c in df.columns), None)
    if date_col is None:
        raise SystemExit(f"Dataset is missing a 'Date' timestamp column. Found: {list(df.columns)}")

    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=[date_col]).set_index(date_col).sort_index()

    # Detect zone columns by unit/type pattern
    temp_cols = [c for c in df.columns if re.search(r"\(degC\)$", c)]
    light_cols = [c for c in df.columns if re.search(r"Light\(kW\)$", c)]
    plug_cols = [c for c in df.columns if re.search(r"Plug\(kW\)$", c)]
    ac_cols = [c for c in df.columns if re.search(r"AC\d*\(kW\)$", c)]
    tout_col = next((c for c in ["T_out", "Tout", "tout", "Outdoor_Temp(degC)"] if c in df.columns), None)

    if not temp_cols:
        raise SystemExit(f"No indoor temperature columns ending in '(degC)' found. Columns: {list(df.columns)}")
    if not (light_cols or plug_cols):
        raise SystemExit(f"No 'Light(kW)' or 'Plug(kW)' columns found. Columns: {list(df.columns)}")

    num_cols = list(dict.fromkeys(temp_cols + light_cols + plug_cols + ac_cols + ([tout_col] if tout_col else [])))
    for c in num_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    non_hvac_cols = light_cols + plug_cols
    tin_series = df[temp_cols].mean(axis=1)
    load_series = df[non_hvac_cols].sum(axis=1, min_count=1)
    ac_series = df[ac_cols].sum(axis=1, min_count=1) if ac_cols else pd.Series(0.0, index=df.index)

    # All power columns are already in kW -> hourly mean kW equals hourly energy (kWh)
    h = pd.DataFrame({
        "Tin": tin_series.resample("h").mean(),
        "load_kw": load_series.resample("h").mean(),
        "ac_kw": ac_series.resample("h").mean(),
        "n": tin_series.resample("h").count(),
    })

    if tout_col is not None:
        h["Tout"] = df[tout_col].resample("h").mean()
        h["tout_estimated"] = False
    else:
        h["tout_estimated"] = True

    # Keep hours with sufficient samples regardless of dataset sampling rate (1-min, 10-min, 15-min, 1-hr)
    valid_counts = h["n"][h["n"] > 0]
    if valid_counts.empty:
        raise SystemExit("No valid temperature rows found after parsing timestamps.")
    nominal_n = float(valid_counts.median())
    min_samples = max(1, int(np.floor(0.5 * nominal_n)))
    h = h[h["n"] >= min_samples].drop(columns="n")
    h = h.dropna(subset=["Tin", "load_kw"])

    if tout_col is None:
        h["Tout"] = _estimate_outdoor_temp(h)
        print("Note: No outdoor temperature column in dataset; Tout estimated from unconditioned Tin + diurnal cycle.")
    else:
        h = h.dropna(subset=["Tout"])

    h.index.name = "ts"
    h["date"] = h.index.date
    h["hour"] = h.index.hour
    full = h.groupby("date")["hour"].transform("count") == 24      # keep only complete 24h days
    h_full = h[full].copy()
    if h_full.empty:
        raise SystemExit(
            f"No complete 24-hour days found (had {len(h)} valid hourly rows across {h['date'].nunique()} partial days)."
        )
    return h_full


def split_days(h):
    days = sorted(h["date"].unique())
    if len(days) >= 4:
        test_days = {d for i, d in enumerate(days) if i % 4 == 3}      # every 4th day held out (~25 %)
        is_test = h["date"].isin(test_days)
        return h[~is_test].copy(), h[is_test].copy()
    elif len(days) >= 2:
        test_days = {days[-1]}
        is_test = h["date"].isin(test_days)
        print(f"Warning: Only {len(days)} complete days available; holding out 1 day ({days[-1]}) for testing.")
        return h[~is_test].copy(), h[is_test].copy()
    else:
        print("Warning: Only 1 complete day available; using the same day for train and test.")
        return h.copy(), h.copy()


# ----------------------------------------------------------------------------------------
# 2. Model estimation from data
# ----------------------------------------------------------------------------------------
def _safe_cuts(values, probs, n_bins):
    cuts = np.quantile(values, probs)
    if len(np.unique(cuts)) < len(probs):
        # Fallback if data has many identical values (e.g. zeros at night)
        nonzero = values[values > values.min()]
        if len(nonzero) >= n_bins:
            cuts = np.quantile(nonzero, probs)
        if len(np.unique(cuts)) < len(probs):
            lo, hi = float(values.min()), float(values.max())
            if hi <= lo:
                hi = lo + 1.0
            cuts = np.linspace(lo, hi, n_bins + 1)[1:-1]
    return cuts


class Discretiser:
    """Turns continuous observations into MDP state indices (thresholds learnt on TRAIN data only)."""
    def __init__(self, train, t_lo, t_hi):
        self.t_lo, self.t_hi = t_lo, t_hi
        t_min = min(t_lo - 5.0, float(train["Tin"].min()) - 2.0)
        t_max = max(t_hi + 4.0, float(train["Tin"].max()) + 2.0)
        self.grid = np.arange(np.floor(t_min * 2) / 2, np.ceil(t_max * 2) / 2 + 1e-9, STEP_C)
        self.nt = len(self.grid)
        self.occ_cuts = _safe_cuts(train["load_kw"].values, [1 / 3, 2 / 3], NO)
        self.z_cuts = _safe_cuts(train["Tout"].values, [0.25, 0.5, 0.75], NZ)
        zb = self.z(train["Tout"].values)
        t_mean = float(train["Tout"].mean())
        self.z_centre = np.array([
            float(train["Tout"].values[zb == k].mean()) if np.any(zb == k) else t_mean
            for k in range(NZ)
        ])

    def tbin(self, T):
        return np.clip(np.rint((np.asarray(T) - self.grid[0]) / STEP_C).astype(int), 0, self.nt - 1)

    def occ(self, load):
        return np.digitize(load, self.occ_cuts)

    def z(self, Tout):
        return np.digitize(Tout, self.z_cuts)


def estimate_chain(states, hours, n):
    """Time-varying Markov chain P[block][i, j] by maximum likelihood with Laplace smoothing."""
    C = np.ones((N_BLOCKS, n, n))
    for s0, s1, hr in zip(states[:-1], states[1:], hours[:-1]):
        C[hr // 3, s0, s1] += 1
    return C / C.sum(axis=2, keepdims=True)


def fit_thermal(train, sign):
    """Least squares:  dT = k (Tout - Tin) + b_ac * ac_kw + c   -> returns heat-loss rate k and residual sigma."""
    T, To = train["Tin"].values, train["Tout"].values
    ok = train.index.to_series().diff().eq(pd.Timedelta(hours=1)).iloc[1:].values
    if ok.sum() < 2:
        return 0.10, 0.30, 0.10, 0.30
    dT = (T[1:] - T[:-1])[ok]
    x = (To[:-1] - T[:-1])[ok]
    if "ac_kw" in train.columns and train["ac_kw"].std() > 1e-6:
        ac = train["ac_kw"].values[:-1][ok]
        A = np.column_stack([x, ac, np.ones_like(x)])
        coef, *_ = np.linalg.lstsq(A, dT, rcond=None)
        k, _, _ = coef
    else:
        A = np.column_stack([x, np.ones_like(x)])
        coef, *_ = np.linalg.lstsq(A, dT, rcond=None)
        k, _ = coef
    sigma = np.std(dT - A @ coef)
    k_raw, s_raw = float(k), float(sigma)
    k = float(np.clip(k_raw, 0.03, 0.30))          # keep physically sensible
    sigma = float(np.clip(s_raw, 0.15, 0.60))
    return k, sigma, k_raw, s_raw


# ----------------------------------------------------------------------------------------
# 3. The MDP
# ----------------------------------------------------------------------------------------
class BuildingMDP:
    """State = (hour h, indoor-temp bin T, occupancy o, outdoor-temp level z)   Action = HVAC level a."""
    def __init__(self, disc, Pocc, Pz, k, sigma, sign, beta=BETA, gamma_dr=GAMMA_DR, alpha=ALPHA):
        self.d, self.k, self.sigma, self.sign = disc, k, sigma, sign
        self.alpha, self.beta, self.gamma_dr = alpha, beta, gamma_dr
        nt = disc.nt
        hrs = np.arange(24)
        self.Pocc_h = Pocc[hrs // 3]                      # (24, 3, 3)
        self.Pz_h = Pz[hrs // 3]                          # (24, 4, 4)
        # temperature transition  Pt[a, z, T, T'] : Gaussian around the physical mean, discretised
        edges = np.concatenate([[-np.inf], disc.grid[:-1] + STEP_C / 2, [np.inf]])
        Pt = np.zeros((NA, NZ, nt, nt))
        for a in range(NA):
            for z in range(NZ):
                mean = disc.grid + k * (disc.z_centre[z] - disc.grid) + sign * GAIN_C_PER_KW * ACTION_KW[a]
                cdf = norm.cdf((edges[None, :] - mean[:, None]) / sigma)
                Pt[a, z] = np.diff(cdf, axis=1)
        self.Pt = Pt
        # reward  R[h, a, T, o, z]  (expected over the random next temperature)
        viol = np.maximum.reduce([disc.t_lo - disc.grid, disc.grid - disc.t_hi, np.zeros(nt)])
        self.viol = viol
        EV = Pt @ viol                                     # (a, z, T)
        cost = PRICE[:, None] * ACTION_KW[None, :]         # (h, a)
        dr = DR_HOURS[:, None] * ACTION_KW[None, :]
        R = np.zeros((24, NA, nt, NO, NZ))
        for h in range(24):
            for a in range(NA):
                for o in range(NO):
                    R[h, a, :, o, :] = -(alpha * cost[h, a] + gamma_dr * dr[h, a]) \
                                       - beta * OCC_WEIGHT[o] * EV[a].T            # EV[a].T -> (T, z)
        self.R = R

    # ---------------- Value Iteration (Bellman optimality operator) ----------------
    def value_iteration(self, tol=1e-7, max_iter=2000):
        nt = self.d.nt
        V = np.zeros((24, nt, NO, NZ))
        residuals = []
        for it in range(max_iter):
            Q = self._q_from_v(V)
            Vn = Q.max(axis=1)
            res = np.abs(Vn - V).max()
            residuals.append(res)
            V = Vn
            if res < tol:
                break
        Q = self._q_from_v(V)
        return V, Q.argmax(axis=1), residuals

    def _q_from_v(self, V):
        Vn = np.roll(V, -1, axis=0)                                            # V at hour h+1
        W1 = np.einsum("hos,hTsz->hToz", self.Pocc_h, Vn)                      # expect over occupancy'
        W2 = np.einsum("hzy,hToy->hToz", self.Pz_h, W1)                        # expect over outdoor level'
        EQ = np.einsum("azTS,hSoz->haToz", self.Pt, W2)                        # expect over indoor temp'
        return self.R + DISC * EQ                                              # (h, a, T, o, z)

    # ---------------- Q-learning (model-free; learns only from sampled transitions) ----------------
    def q_learning(self, n_steps, rng, log_every=20000):
        nt = self.d.nt
        Q = np.zeros((24, nt, NO, NZ, NA))
        N = np.zeros_like(Q)
        cumT = np.cumsum(self.Pt, axis=3)
        cumO = np.cumsum(self.Pocc_h, axis=2)
        cumZ = np.cumsum(self.Pz_h, axis=2)
        cost = PRICE[:, None] * ACTION_KW[None, :]
        dr = DR_HOURS[:, None] * ACTION_KW[None, :]
        U = rng.random((n_steps, 4))
        h, T, o, z = 0, nt // 2, 1, 1
        curve, acc = [], 0.0
        for t in range(n_steps):
            if t % 96 == 0:                                                    # random restart
                h, T, o, z = rng.integers(24), rng.integers(nt), rng.integers(NO), rng.integers(NZ)
            eps = max(0.05, 1.0 - t / (0.6 * n_steps))
            q = Q[h, T, o, z]
            a = rng.integers(NA) if U[t, 0] < eps else int(q.argmax())
            T2 = min(int((U[t, 1] > cumT[a, z, T]).sum()), nt - 1)
            o2 = min(int((U[t, 2] > cumO[h, o]).sum()), NO - 1)
            z2 = min(int((U[t, 3] > cumZ[h, z]).sum()), NZ - 1)
            r = -(self.alpha * cost[h, a] + self.gamma_dr * dr[h, a]) - self.beta * OCC_WEIGHT[o] * self.viol[T2]
            h2 = (h + 1) % 24
            N[h, T, o, z, a] += 1
            lr = max(0.02, 1.0 / (1.0 + N[h, T, o, z, a]) ** 0.7)
            Q[h, T, o, z, a] += lr * (r + DISC * Q[h2, T2, o2, z2].max() - Q[h, T, o, z, a])
            h, T, o, z = h2, T2, o2, z2
            acc += r
            if (t + 1) % log_every == 0:
                curve.append(acc / log_every); acc = 0.0
        return Q, np.array(curve)


# ----------------------------------------------------------------------------------------
# 4. Evaluation on held-out REAL days (continuous temperature, real Tout & real load-based occupancy)
# ----------------------------------------------------------------------------------------
def simulate(policy, test, disc, k, sigma, sign, seeds=(0, 1, 2), t0=None):
    t0 = (disc.t_lo + disc.t_hi) / 2 if t0 is None else t0
    rows, profiles = [], []
    for seed in seeds:
        rng = np.random.default_rng(1000 + seed)
        for _, day in test.groupby("date"):
            day = day.sort_values("hour")
            To, load = day["Tout"].values, day["load_kw"].values
            ob, zb = disc.occ(load), disc.z(To)
            T, prev = t0, 0
            hv = np.zeros(24); viol = viol_w = 0.0; sw = 0; tin = np.zeros(24)
            for h in range(24):
                a = policy(h, T, ob[h], zb[h])
                sw += int(a != prev); prev = a
                hv[h] = ACTION_KW[a]
                T = T + k * (To[h] - T) + sign * GAIN_C_PER_KW * ACTION_KW[a] + rng.normal(0, sigma)
                T = float(np.clip(T, disc.grid[0] - 2, disc.grid[-1] + 2))
                v = max(disc.t_lo - T, T - disc.t_hi, 0.0)
                viol += v; viol_w += OCC_WEIGHT[ob[h]] * v; tin[h] = T
            rows.append(dict(energy_kwh=hv.sum(), cost=(hv * PRICE).sum(),
                             dr_kwh=(hv * DR_HOURS).sum(), peak_kw=(hv + load).max(),
                             comfort_dh=viol, comfort_weighted=viol_w, switches=sw))
            profiles.append(hv)
    return pd.DataFrame(rows).mean(), np.mean(profiles, axis=0)


def table_policy(pi, disc):
    return lambda h, T, o, z: int(pi[h, disc.tbin(T), o, z])


def thermostat(disc, sign):
    def pol(h, T, o, z):
        e = (disc.t_lo - T) if sign > 0 else (T - disc.t_hi)     # how far outside the comfort side we are
        return 3 if e > 0 else (1 if e > -1.0 else 0)
    return pol


# ----------------------------------------------------------------------------------------
# 5. Figures
# ----------------------------------------------------------------------------------------
def make_figures(out, h, train, disc, Pocc, mdp, resid, qcurve, pi_vi, pi_q, results, profiles, pareto, agree):
    os.makedirs(out, exist_ok=True)
    hrs = np.arange(24)
    # F1 data overview
    g = h.groupby("hour")[["Tin", "Tout", "load_kw"]].mean()
    out_label = "Outdoor (est.)" if h["tout_estimated"].iloc[0] else "Outdoor"
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    ax[0].plot(g.index, g["Tin"], label="Indoor (mean zones)"); ax[0].plot(g.index, g["Tout"], label=out_label)
    ax[0].axhspan(disc.t_lo, disc.t_hi, color="g", alpha=.12, label="Comfort band"); ax[0].set_title("Mean temperature by hour (real data)"); ax[0].legend(fontsize=8)
    ax[1].bar(g.index, g["load_kw"], color="tab:orange"); ax[1].set_title("Mean light+plug load (kW)")
    ax[2].step(hrs, PRICE, where="post", color="crimson"); ax[2].set_title("Assumed ToU price"); ax[2].axvspan(18, 22, color="r", alpha=.1)
    for a_ in ax: a_.set_xlabel("hour of day")
    fig.tight_layout(); fig.savefig(f"{out}/fig1_data_overview.png", dpi=150); plt.close(fig)
    # F2 Markov chains for occupancy
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.4))
    for a_, b in zip(ax, [0, 2, 6]):
        im = a_.imshow(Pocc[b], vmin=0, vmax=1, cmap="Blues")
        a_.set_title(f"Occupancy chain, hours {3*b}-{3*b+2}"); a_.set_xticks(range(3)); a_.set_yticks(range(3))
        a_.set_xticklabels(OCC_NAMES); a_.set_yticklabels(OCC_NAMES); a_.set_xlabel("next"); a_.set_ylabel("current")
        for i in range(3):
            for j in range(3): a_.text(j, i, f"{Pocc[b][i, j]:.2f}", ha="center", va="center", color="k" if Pocc[b][i, j] < .6 else "w")
    fig.tight_layout(); fig.savefig(f"{out}/fig2_markov_chains.png", dpi=150); plt.close(fig)
    # F3 convergence
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    ax[0].semilogy(resid); ax[0].set_title("Value Iteration: max |V_{n+1}-V_n|"); ax[0].set_xlabel("iteration")
    ax[1].plot(np.arange(1, len(qcurve) + 1) * 20000 / 1e3, qcurve); ax[1].set_title(f"Q-learning: mean reward/step (policy agreement with VI {agree:.1%})")
    ax[1].set_xlabel("training steps (thousands)"); ax[1].title.set_fontsize(9)
    fig.tight_layout(); fig.savefig(f"{out}/fig3_convergence.png", dpi=150); plt.close(fig)
    # F4 policy map
    zmid = 1
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    for a_, o in zip(ax, range(NO)):
        im = a_.imshow(pi_vi[:, :, o, zmid].T, origin="lower", aspect="auto", cmap="viridis", vmin=0, vmax=3,
                       extent=[-.5, 23.5, disc.grid[0] - .25, disc.grid[-1] + .25])
        a_.axhspan(disc.t_lo, disc.t_hi, fill=False, ec="w", ls="--"); a_.set_title(f"Optimal action, occupancy={OCC_NAMES[o]}"); a_.set_xlabel("hour")
    ax[0].set_ylabel("indoor temp (C)")
    cb = fig.colorbar(im, ax=ax, ticks=[0, 1, 2, 3]); cb.ax.set_yticklabels(ACTION_NAMES)
    fig.savefig(f"{out}/fig4_policy_map.png", dpi=150, bbox_inches="tight"); plt.close(fig)
    # F5 load profiles
    fig, ax = plt.subplots(figsize=(8, 4))
    for name, p in profiles.items(): ax.step(hrs, p, where="post", label=name)
    ax.axvspan(18, 22, color="r", alpha=.08, label="DR window"); ax.set_xlabel("hour"); ax.set_ylabel("mean HVAC power (kW)")
    ax.set_title("Average daily HVAC load on held-out real days"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(f"{out}/fig5_load_profiles.png", dpi=150); plt.close(fig)
    # F6 metric bars
    cols = ["energy_kwh", "cost", "dr_kwh", "comfort_dh"]
    titles = ["Energy (kWh/day)", "Cost (units/day)", "HVAC kWh in DR window", "Comfort violation (C-h/day)"]
    fig, ax = plt.subplots(1, 4, figsize=(15, 3.6))
    for a_, c, t in zip(ax, cols, titles):
        a_.bar(range(len(results)), results[c], color=plt.cm.tab10(range(len(results)))); a_.set_xticks(range(len(results)))
        a_.set_xticklabels(results.index, rotation=35, ha="right", fontsize=7); a_.set_title(t, fontsize=10)
    fig.tight_layout(); fig.savefig(f"{out}/fig6_metrics.png", dpi=150); plt.close(fig)
    # F7 Pareto
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(pareto["comfort_dh"], pareto["cost"], "o-", label="MDP (VI), comfort weight beta swept")
    for b, x, y in zip(pareto["beta"], pareto["comfort_dh"], pareto["cost"]): ax.annotate(f"b={b}", (x, y), fontsize=7)
    ax.scatter(results.loc["Thermostat rule", "comfort_dh"], results.loc["Thermostat rule", "cost"], c="k", marker="s", label="Thermostat rule")
    ax.set_xlabel("comfort violation (C-h/day)"); ax.set_ylabel("cost (units/day)"); ax.set_title("Cost vs comfort trade-off"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(f"{out}/fig7_pareto.png", dpi=150); plt.close(fig)


# ----------------------------------------------------------------------------------------
# 6. Main
# ----------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="path to smart-building CSV dataset")
    ap.add_argument("--out", default="results")
    ap.add_argument("--qsteps", type=int, default=3_000_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-quantum", action="store_true", help="skip the Grover/quantum demand-response module")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    h = load_hourly(args.data)
    train, test = split_days(h)
    print(f"Hourly rows: {len(h)} | train days {train['date'].nunique()} | test days {test['date'].nunique()}")

    has_ac = "ac_kw" in train.columns and train["ac_kw"].max() > 0
    if has_ac and train["Tin"].mean() >= 18.0:
        sign = -1                                               # AC units in warm/office climate -> COOLING
    else:
        sign = 1 if train["Tout"].mean() < 18 else -1
    t_lo, t_hi = (20.0, 24.0) if sign > 0 else (23.0, 27.0)
    print(f"Mode: {'HEATING' if sign > 0 else 'COOLING'}  comfort band {t_lo}-{t_hi} C")
    disc = Discretiser(train, t_lo, t_hi)
    k, sigma, k_raw, s_raw = fit_thermal(train, sign)
    print(f"Least-squares thermal fit: k={k_raw:.3f} (used {k:.3f}), sigma={s_raw:.3f} (used {sigma:.3f})")
    hrs = train["hour"].values
    Pocc = estimate_chain(disc.occ(train["load_kw"].values), hrs, NO)
    Pz = estimate_chain(disc.z(train["Tout"].values), hrs, NZ)

    mdp = BuildingMDP(disc, Pocc, Pz, k, sigma, sign)
    t = time.time(); V, pi_vi, resid = mdp.value_iteration()
    print(f"Value Iteration converged in {len(resid)} iterations ({time.time()-t:.1f}s)")
    t = time.time(); Q, qcurve = mdp.q_learning(args.qsteps, rng)
    pi_q = Q.argmax(axis=4)
    agree = float((pi_q == pi_vi).mean())
    print(f"Q-learning done ({time.time()-t:.0f}s). Greedy-policy agreement with Value Iteration: {agree:.1%}")

    mdp_nodr = BuildingMDP(disc, Pocc, Pz, k, sigma, sign, gamma_dr=0.0)
    _, pi_nodr, _ = mdp_nodr.value_iteration()

    pols = {
        "Always MED": lambda h_, T, o, z: 2,
        "Thermostat rule": thermostat(disc, sign),
        "MDP-VI (no DR term)": table_policy(pi_nodr, disc),
        "MDP-VI (with DR)": table_policy(pi_vi, disc),
        "MDP Q-learning": table_policy(pi_q, disc),
    }
    res, profiles = {}, {}
    for name, p in pols.items():
        res[name], profiles[name] = simulate(p, test, disc, k, sigma, sign)
    results = pd.DataFrame(res).T.round(3)
    results.to_csv(f"{args.out}/results_table.csv")
    print("\nHeld-out real-day results (mean per day)\n", results.to_string())

    pareto = []
    for b in [0.5, 1, 2, 3, 5, 8]:
        m = BuildingMDP(disc, Pocc, Pz, k, sigma, sign, beta=b)
        _, pi_b, _ = m.value_iteration()
        r, _ = simulate(table_policy(pi_b, disc), test, disc, k, sigma, sign)
        pareto.append(dict(beta=b, cost=r["cost"], comfort_dh=r["comfort_dh"], energy_kwh=r["energy_kwh"]))
    pareto = pd.DataFrame(pareto).round(3)
    pareto.to_csv(f"{args.out}/pareto_beta_sweep.csv", index=False)
    print("\nComfort-weight sweep\n", pareto.to_string(index=False))

    make_figures(args.out, h, train, disc, Pocc, mdp, resid, qcurve, pi_vi, pi_q, results, profiles, pareto, agree)
    if not args.no_quantum:
        from quantum_dr import run_quantum          # quantum component (see quantum_dr.py)
        run_quantum(mdp, disc, train, pi_vi, pols, args.out, seed=args.seed)
    print(f"\nSaved tables and figures in ./{args.out}/")


if __name__ == "__main__":
    main()
