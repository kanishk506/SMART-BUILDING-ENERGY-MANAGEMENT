#!/usr/bin/env python3
"""
Quantum component: Grover-based demand-response scheduling  (Theme D / Theme E of 22MAT220)

Idea
  The MDP gives us the cost model (price, comfort, DR penalty, thermal dynamics).  Choosing an HVAC level
  for each of the 8 hours 14:00-21:00 is a search over 4^8 = 65,536 schedules = 16 qubits (2 qubits/hour).
  We encode every schedule as a basis state, build a phase oracle from the MDP cost function and use
  Grover search + Durr-Hoyer minimum finding to find the cheapest schedule.

Everything is a NumPy state-vector simulation (no quantum hardware, no Qiskit needed).
Honest note: on a classical simulator there is NO real speed-up; we count ORACLE CALLS (the quantity in
which Grover gives a quadratic, O(sqrt N) vs O(N), advantage) and verify against brute force.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import smart_building_mdp as sb

H0, N_HOURS = 14, 8                      # window 14:00-21:59
N_QUBITS = 2 * N_HOURS
N = 2 ** N_QUBITS


# ---------------------------------------------------------------------------------------
# Quantum gates and state-vector tools (implemented from scratch)
# ---------------------------------------------------------------------------------------
HGATE = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
XGATE = np.array([[0, 1], [1, 0]])
I2 = np.eye(2)
CNOT = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]])


def apply_1q(psi, gate, q, n):
    """Apply a 1-qubit gate to qubit q of an n-qubit state."""
    psi = psi.reshape(2 ** (n - 1 - q), 2, 2 ** q)
    return np.einsum("ab,ibj->iaj", gate, psi).reshape(-1)


def hadamard_all(psi, n):
    for q in range(n):
        psi = apply_1q(psi, HGATE, q, n)
    return psi


def diffusion_gate_form(psi, n):
    """Grover diffusion built from gates:  H^n (2|0><0| - I) H^n."""
    psi = hadamard_all(psi, n)
    flipped = -psi
    flipped[0] = psi[0]                  # (2|0><0| - I) = flip sign of every state except |0..0>
    return hadamard_all(flipped, n)


def diffusion_fast(psi):
    """Identical operator written as 'inversion about the mean':  2|s><s| - I."""
    return 2 * psi.mean() - psi


def grover_iterate(psi, marked):
    psi = psi.copy()
    psi[marked] *= -1                    # oracle: phase flip on marked states
    return diffusion_fast(psi)


def uniform_state(n):
    psi = np.zeros(2 ** n); psi[0] = 1.0
    return hadamard_all(psi, n)


def test_gate_vs_fast_diffusion(n=6, seed=0):
    rng = np.random.default_rng(seed)
    psi = rng.normal(size=2 ** n); psi /= np.linalg.norm(psi)
    return float(np.abs(diffusion_gate_form(psi, n) - diffusion_fast(psi)).max())


# ---------------------------------------------------------------------------------------
# Bell / CHSH check  (validates the gate implementation; Theme D "Bell's inequality")
# ---------------------------------------------------------------------------------------
def chsh_value():
    psi = np.zeros(4); psi[0] = 1.0
    psi = apply_1q(psi, HGATE, 1, 2)     # H on first qubit (q index 1 = most significant)
    psi = CNOT @ psi                     # Bell state (|00>+|11>)/sqrt2

    def meas(theta):                     # observable cos(theta) Z + sin(theta) X
        return np.array([[np.cos(theta), np.sin(theta)], [np.sin(theta), -np.cos(theta)]])

    def E(ta, tb):
        return float(psi @ np.kron(meas(ta), meas(tb)) @ psi)
    a0, a1, b0, b1 = 0.0, np.pi / 2, np.pi / 4, -np.pi / 4
    return E(a0, b0) + E(a0, b1) + E(a1, b0) - E(a1, b1)


# ---------------------------------------------------------------------------------------
# Cost function of a schedule (built from the same ingredients as the MDP)
# ---------------------------------------------------------------------------------------
def window_conditions(train, disc):
    hh = train.groupby("hour")
    Tout = hh["Tout"].mean().reindex(range(24)).interpolate().bfill().ffill().values
    occ = np.array([
        int(np.median(disc.occ(hh.get_group(h)["load_kw"].values)))
        if h in hh.groups else 1
        for h in range(24)
    ])
    return Tout, occ


def all_schedule_costs(mdp, disc, Tout, occ, T0, terminal_w=2.0):
    """Vector of length N: cost of every schedule (deterministic mean dynamics)."""
    idx = np.arange(N)
    T = np.full(N, T0, dtype=float)
    cost = np.zeros(N)
    for i in range(N_HOURS):
        h = H0 + i
        kw = sb.ACTION_KW[(idx >> (2 * i)) & 3]
        T = T + mdp.k * (Tout[h] - T) + mdp.sign * sb.GAIN_C_PER_KW * kw
        v = np.maximum.reduce([disc.t_lo - T, T - disc.t_hi, np.zeros(N)])
        cost += mdp.alpha * sb.PRICE[h] * kw + mdp.gamma_dr * sb.DR_HOURS[h] * kw \
                + mdp.beta * sb.OCC_WEIGHT[occ[h]] * v
    vend = np.maximum.reduce([disc.t_lo - T, T - disc.t_hi, np.zeros(N)])
    return cost + terminal_w * mdp.beta * vend


def policy_schedule_cost(policy, mdp, disc, Tout, occ, T0, costs):
    """Roll a closed-loop policy through the same deterministic window and look up its cost."""
    T, code = T0, 0
    for i in range(N_HOURS):
        h = H0 + i
        a = policy(h, T, occ[h], int(disc.z(Tout[h])))
        code |= a << (2 * i)
        T = T + mdp.k * (Tout[h] - T) + mdp.sign * sb.GAIN_C_PER_KW * sb.ACTION_KW[a]
    return costs[code], code


# ---------------------------------------------------------------------------------------
# Durr-Hoyer minimum finding with Grover search
# ---------------------------------------------------------------------------------------
def durr_hoyer(costs, rng, max_calls=None):
    n_states = len(costs)
    sqrtN = int(np.sqrt(n_states))
    max_calls = max_calls or int(22.5 * sqrtN + 1.4 * np.log2(n_states) ** 2)
    y = int(rng.integers(n_states))
    calls, m, lam = 0, 1.0, 6 / 5
    base = uniform_state(N_QUBITS)
    history = [(0, costs[y])]
    while calls < max_calls:
        marked = costs < costs[y]
        if not marked.any():
            break                                   # nothing better exists (a real device would run out of budget)
        j = int(rng.integers(max(1, int(m))))       # random number of Grover iterations in [0, m)
        psi = base
        for _ in range(j):
            psi = grover_iterate(psi, marked)
        calls += j + 1                              # j iterations + 1 verification of the measured x
        p = psi ** 2
        x = int(rng.choice(n_states, p=p / p.sum()))     # measurement
        if costs[x] < costs[y]:
            y, m = x, 1.0
            history.append((calls, costs[y]))
        else:
            m = min(lam * m, sqrtN)
    return y, calls, history


def run_quantum(mdp, disc, train, pi_vi, pols, out, seed=0):
    rng = np.random.default_rng(seed)
    print("\n================ QUANTUM COMPONENT: Grover-based DR scheduling ================")
    err = test_gate_vs_fast_diffusion()
    S = chsh_value()
    print(f"Gate check: |H^n(2|0><0|-I)H^n - (2|s><s|-I)| max error = {err:.1e}")
    print(f"Bell/CHSH test with our gates: S = {S:.4f} (classical bound 2, quantum bound 2*sqrt2 = {2*np.sqrt(2):.4f})")

    Tout, occ = window_conditions(train, disc)
    T0 = (disc.t_lo + disc.t_hi) / 2
    costs = all_schedule_costs(mdp, disc, Tout, occ, T0)
    best = float(costs.min())
    optimal = np.where(costs <= best + 1e-9)[0]
    M = len(optimal)
    print(f"Window {H0}:00-{H0+N_HOURS}:00 | {N_QUBITS} qubits | {N} schedules | brute-force optimum cost {best:.3f} "
          f"({M} optimal schedule(s))")

    # Grover amplitude amplification toward the optimal set
    theta = np.arcsin(np.sqrt(M / N))
    k_opt = int(np.floor(np.pi / (4 * theta)))
    marked = costs <= best + 1e-9
    psi = uniform_state(N_QUBITS)
    prob = [float((psi[marked] ** 2).sum())]
    for _ in range(max(1, int(1.6 * k_opt))):
        psi = grover_iterate(psi, marked)
        prob.append(float((psi[marked] ** 2).sum()))
    prob = np.array(prob)
    print(f"Grover: optimal iterations = {k_opt}; success probability there = {prob[k_opt]:.4f} "
          f"(classical random guess = {M/N:.5f})")

    # Durr-Hoyer: no knowledge of the optimum
    trials = []
    for t in range(20):
        y, calls, hist = durr_hoyer(costs, rng)
        trials.append((costs[y] <= best + 1e-9, calls))
    succ = np.mean([s for s, _ in trials]); avg_calls = np.mean([c for _, c in trials])
    y, calls, hist = durr_hoyer(costs, np.random.default_rng(seed + 123))
    print(f"Durr-Hoyer minimum finding (20 runs): found global optimum in {succ:.0%} of runs, "
          f"avg oracle calls = {avg_calls:.0f}")
    print(f"Classical exhaustive search needs {N} cost evaluations (avg N/2 = {N//2} for unstructured random search)")

    # Compare schedules
    rows = []
    for name in ["Always MED", "Thermostat rule"]:
        c, code = policy_schedule_cost(pols[name], mdp, disc, Tout, occ, T0, costs)
        rows.append((name, c, code))
    c, code = policy_schedule_cost(pols["MDP-VI (with DR)"], mdp, disc, Tout, occ, T0, costs)
    rows.append(("MDP-VI policy (closed loop)", c, code))
    rows.append(("Grover/Durr-Hoyer optimum", best, int(optimal[0])))
    df = pd.DataFrame(rows, columns=["method", "window_cost", "schedule_code"])
    df["schedule (14h..21h)"] = [" ".join(sb.ACTION_NAMES[(code >> (2 * i)) & 3] for i in range(N_HOURS))
                                 for code in df["schedule_code"]]
    df.round(3).to_csv(f"{out}/quantum_schedule_comparison.csv", index=False)
    print(df.round(3).drop(columns="schedule_code").to_string(index=False))

    # Figures
    fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
    it = np.arange(len(prob))
    ax[0].plot(it, prob, label="simulated"); ax[0].plot(it, np.sin((2 * it + 1) * theta) ** 2, "--", label=r"$\sin^2((2k+1)\theta)$")
    ax[0].axvline(k_opt, color="g", ls=":"); ax[0].set_xlabel("Grover iterations k"); ax[0].set_ylabel("P(optimal schedule)")
    ax[0].set_title(f"Grover amplification, {N_QUBITS} qubits"); ax[0].legend(fontsize=8)
    ax[1].bar(["Exhaustive\n(N)", "Classical avg\n(N/2)", "Grover\n(optimal k)", "Durr-Hoyer\n(avg)"],
              [N, N // 2, max(k_opt, 1), max(avg_calls, 1)],
              color=["gray", "silver", "tab:blue", "tab:green"]); ax[1].set_yscale("log"); ax[1].set_ylabel("oracle calls / evaluations")
    ax[1].set_title("Query complexity: O(N) vs O(sqrt N)")
    ax[2].step([c for c, _ in hist], [v for _, v in hist], where="post"); ax[2].axhline(best, color="g", ls="--", label="global optimum")
    ax[2].set_xlabel("oracle calls"); ax[2].set_ylabel("best cost found"); ax[2].set_title("Durr-Hoyer run"); ax[2].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(f"{out}/fig8_quantum_grover.png", dpi=150); plt.close(fig)
    pd.DataFrame([dict(qubits=N_QUBITS, schedules=N, optimal_states=M, grover_k=k_opt, grover_success=prob[k_opt],
                       durr_hoyer_success=succ, durr_hoyer_avg_calls=avg_calls, chsh=S, gate_check_err=err)]
                 ).to_csv(f"{out}/quantum_summary.csv", index=False)
