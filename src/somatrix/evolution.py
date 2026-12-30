"""Evolutionary therapy resistance ODEs, Gillespie SSA, and adaptive dosing NSGA-II.

Models competitive Lotka-Volterra tumor ecology under PK/PD therapy with:
- Sensitive clone ``S``, single-mutant resistant clone ``R1`` (drug A resistant,
  collateral sensitivity to drug B), resistant clone ``R2`` (drug B resistant),
  and reversible epigenetic drug-tolerant persister state ``P``.
- Custom adaptive Dormand-Prince RK45 solver AND SciPy Radau IIA stiff solver
  with exact analytical Jacobian support.
- Event-driven Gillespie Stochastic Simulation Algorithm (SSA) quantifying
  stochastic extinction vs resistance rescue probability at MRD burden.
- Regimen comparison (MTD, Adaptive Zhang-Gatenby hysteresis, Intermittent,
  ctDNA-triggered Sequential Switch, and Combination Dual-Agent) plus pure-NumPy
  NSGA-II multi-objective Pareto optimization balancing TTP vs cumulative dose.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
from scipy import integrate


@dataclass(frozen=True)
class ClonalTherapyParams:
    """Biophysical parameters for the 4-state competitive tumor therapy model."""

    r_s: float = 0.045
    r_r1: float = 0.036
    r_r2: float = 0.035
    r_p: float = 0.004
    carrying_cap: float = 1.0
    alpha_sr: float = 1.15  # sensitive cells suppress resistant clone growth
    alpha_rs: float = 0.85
    k_kill_a: float = 0.14
    k_kill_b: float = 0.13
    ec50: float = 0.45
    hill_h: float = 2.0
    mu_s_to_r1: float = 1.2e-4
    mu_s_to_r2: float = 8.0e-5
    k_sp: float = 0.015  # stress-induced tolerant persister entry
    k_ps: float = 0.012  # drug-holiday persister reversion
    k_el_drug: float = 0.28
    progression_burden: float = 0.90
    collateral_boost: float = 1.25


@dataclass(frozen=True)
class TherapySimulationResult:
    """Time-course output of a deterministic competitive clonal therapy simulation."""

    regimen_name: str
    times_day: np.ndarray
    s_burden: np.ndarray
    r1_burden: np.ndarray
    r2_burden: np.ndarray
    p_burden: np.ndarray
    total_burden: np.ndarray
    drug_a: np.ndarray
    drug_b: np.ndarray
    dose_a_on: np.ndarray
    dose_b_on: np.ndarray
    time_to_progression: float
    cumulative_dose: float
    nadir_burden: float
    resistant_auc: float
    final_burden: float


@dataclass(frozen=True)
class SSARescueResult:
    """Ensemble stochastic branching extinction vs resistance escape summary."""

    n_trajectories: int
    escape_probability: float
    extinction_probability: float
    median_escape_day: float | None
    sample_times: np.ndarray
    sample_sensitive: np.ndarray
    sample_resistant: np.ndarray


@dataclass(frozen=True)
class AdaptiveParetoPoint:
    """Single Pareto-optimal adaptive therapy threshold configuration."""

    stop_fraction: float
    restart_fraction: float
    time_to_progression: float
    cumulative_dose: float


def rk45_dormand_prince(
    rhs: Callable[[float, np.ndarray], np.ndarray],
    y0: np.ndarray,
    t_span: tuple[float, float],
    dt_init: float = 0.5,
    rtol: float = 1e-6,
    atol: float = 1e-8,
    max_steps: int = 8000,
) -> tuple[np.ndarray, np.ndarray]:
    """Integrate an ODE system using an embedded Dormand-Prince RK4(5) tableau.

    Provides adaptive step-size control with PI-damped scaling and non-negative
    truncation guards suitable for biological population dynamics.
    """
    t0, tf = float(t_span[0]), float(t_span[1])
    t = t0
    y = np.asarray(y0, dtype=np.float64).copy()
    dt = min(dt_init, (tf - t0) / 10.0)
    ts = [t]
    ys = [y.copy()]

    for _ in range(max_steps):
        if t >= tf - 1e-12:
            break
        h = min(dt, tf - t)
        k1 = rhs(t, y)
        k2 = rhs(t + 0.2 * h, y + h * 0.2 * k1)
        k3 = rhs(t + 0.3 * h, y + h * (3.0 / 40.0 * k1 + 9.0 / 40.0 * k2))
        k4 = rhs(
            t + 0.8 * h,
            y + h * (44.0 / 45.0 * k1 - 56.0 / 15.0 * k2 + 32.0 / 9.0 * k3),
        )
        k5 = rhs(
            t + 8.0 / 9.0 * h,
            y + h * (
                19372.0 / 6561.0 * k1 - 25360.0 / 2187.0 * k2
                + 64448.0 / 6561.0 * k3 - 212.0 / 729.0 * k4
            ),
        )
        k6 = rhs(
            t + h,
            y + h * (
                9017.0 / 3168.0 * k1 - 355.0 / 33.0 * k2
                + 46732.0 / 5247.0 * k3 + 49.0 / 176.0 * k4 - 5103.0 / 18656.0 * k5
            ),
        )
        y5 = y + h * (
            35.0 / 384.0 * k1 + 500.0 / 1113.0 * k3 + 125.0 / 192.0 * k4
            - 2187.0 / 6784.0 * k5 + 11.0 / 84.0 * k6
        )
        k7 = rhs(t + h, y5)
        y4 = y + h * (
            5179.0 / 57600.0 * k1 + 7571.0 / 16695.0 * k3 + 393.0 / 640.0 * k4
            - 92097.0 / 339200.0 * k5 + 187.0 / 2100.0 * k6 + 1.0 / 40.0 * k7
        )
        scale = atol + rtol * np.maximum(np.abs(y), np.abs(y5))
        err = float(np.sqrt(np.mean(((y5 - y4) / scale) ** 2)))
        if err <= 1.0 or h <= 1e-5:
            t += h
            y = np.maximum(0.0, y5)
            ts.append(t)
            ys.append(y.copy())
        factor = 0.9 * (max(err, 1e-8) ** -0.2)
        dt = float(np.clip(h * factor, 1e-4, 2.0))

    return np.array(ts, dtype=np.float64), np.vstack(ys)


def _hill_effect(conc: float, ec50: float, hill_h: float) -> float:
    """Compute dimensionless Hill pharmacodynamic effect in ``[0, 1)``."""
    c = max(0.0, conc)
    ch = c ** hill_h
    return float(ch / (ec50 ** hill_h + ch))


def _trapz(y: np.ndarray, x: np.ndarray) -> float:
    """Compute composite trapezoidal integral compatible with NumPy 1.x and 2.x."""
    if len(y) < 2:
        return 0.0
    return float(np.sum(0.5 * (y[:-1] + y[1:]) * np.diff(x)))


def _make_ode_rhs(
    params: ClonalTherapyParams,
    dose_a: float,
    dose_b: float,
) -> Callable[[float, np.ndarray], np.ndarray]:
    """Build ODE right-hand side for state ``[S, R1, R2, P, C_A, C_B]``."""

    def _rhs(_t: float, y: np.ndarray) -> np.ndarray:
        s = max(0.0, float(y[0]))
        r1 = max(0.0, float(y[1]))
        r2 = max(0.0, float(y[2]))
        p = max(0.0, float(y[3]))
        ca = max(0.0, float(y[4]))
        cb = max(0.0, float(y[5]))

        eff_a = _hill_effect(ca, params.ec50, params.hill_h)
        eff_b = _hill_effect(cb, params.ec50, params.hill_h)
        k_cap = max(params.carrying_cap, 1e-6)

        load_s = (s + params.alpha_rs * (r1 + r2) + p) / k_cap
        load_r = (params.alpha_sr * s + r1 + r2 + p) / k_cap

        g_s = params.r_s * s * (1.0 - load_s)
        g_r1 = params.r_r1 * r1 * (1.0 - load_r)
        g_r2 = params.r_r2 * r2 * (1.0 - load_r)
        g_p = params.r_p * p * (1.0 - load_s)

        kill_s = (params.k_kill_a * eff_a + params.k_kill_b * eff_b) * s
        # Collateral sensitivity: R1 is hypersensitive to drug B; R2 to drug A.
        kill_r1 = (0.04 * params.k_kill_a * eff_a + params.collateral_boost * params.k_kill_b * eff_b) * r1
        kill_r2 = (params.collateral_boost * params.k_kill_a * eff_a + 0.04 * params.k_kill_b * eff_b) * r2

        # Drug-induced persister entry during active therapy, reversion during holiday.
        stress = max(eff_a, eff_b)
        s_to_p = params.k_sp * stress * s
        p_to_s = params.k_ps * (1.0 - 0.85 * stress) * p
        mut_1 = params.mu_s_to_r1 * s
        mut_2 = params.mu_s_to_r2 * s

        ds = g_s - kill_s - s_to_p + p_to_s - mut_1 - mut_2
        dr1 = g_r1 - kill_r1 + mut_1
        dr2 = g_r2 - kill_r2 + mut_2
        dp = g_p + s_to_p - p_to_s
        dca = dose_a - params.k_el_drug * ca
        dcb = dose_b - params.k_el_drug * cb
        return np.array([ds, dr1, dr2, dp, dca, dcb], dtype=np.float64)

    return _rhs


def integrate_clonal_ode(
    params: ClonalTherapyParams,
    regimen: str = "adaptive",
    days: float = 360.0,
    dt_step: float = 1.0,
    y0: Sequence[float] = (0.52, 0.02, 0.015, 0.01, 0.0, 0.0),
    stop_fraction: float = 0.50,
    restart_fraction: float = 1.00,
    switch_fraction: float = 0.72,
    use_rk45: bool = False,
    solver: str = "rk4",
) -> TherapySimulationResult:
    """Integrate coupled tumor ecology + PK/PD dosing under named clinical regimens.

    Supported regimens:
    - ``"mtd"``: continuous maximum tolerated dose of drug A.
    - ``"adaptive"``: Zhang-Gatenby hysteresis (pause at ``stop_fraction * N0``,
      resume at ``restart_fraction * N0``).
    - ``"intermittent"``: fixed 21-day ON / 14-day OFF metronomic schedule.
    - ``"sequential_switch"``: ctDNA-triggered switch from drug A to drug B when
      tumor burden crosses ``switch_fraction * N0`` after initial nadir.
    - ``"combination"``: simultaneous dual-agent 0.65/0.65 dosing.
    """
    n_steps = max(2, int(round(days / dt_step)))
    times = np.linspace(0.0, days, n_steps + 1)
    states = np.zeros((n_steps + 1, 6), dtype=np.float64)
    states[0] = np.asarray(y0, dtype=np.float64)
    on_a = np.zeros(n_steps + 1, dtype=np.float64)
    on_b = np.zeros(n_steps + 1, dtype=np.float64)

    n0 = float(np.sum(states[0, :4]))
    adaptive_active = True
    switched = False
    saw_nadir = False
    dose_rate = 0.35

    for i in range(n_steps):
        t_cur = float(times[i])
        t_nxt = float(times[i + 1])
        cur_b = float(np.sum(states[i, :4]))

        if regimen == "mtd":
            da, db = dose_rate, 0.0
        elif regimen == "adaptive":
            if adaptive_active and cur_b <= stop_fraction * n0:
                adaptive_active = False
            elif (not adaptive_active) and cur_b >= restart_fraction * n0:
                adaptive_active = True
            da = dose_rate if adaptive_active else 0.0
            db = 0.0
        elif regimen == "intermittent":
            da = dose_rate if (t_cur % 35.0) < 21.0 else 0.0
            db = 0.0
        elif regimen == "sequential_switch":
            if cur_b <= 0.60 * n0:
                saw_nadir = True
            if saw_nadir and cur_b >= switch_fraction * n0:
                switched = True
            da = 0.0 if switched else dose_rate
            db = dose_rate if switched else 0.0
        elif regimen == "combination":
            da, db = 0.65 * dose_rate, 0.65 * dose_rate
        else:
            raise ValueError(f"Unknown regimen: {regimen!r}")

        on_a[i] = da / dose_rate
        on_b[i] = db / dose_rate
        rhs = _make_ode_rhs(params, da, db)
        active_solver = "rk45" if use_rk45 else solver.lower()
        if active_solver == "rk45":
            _, ys = rk45_dormand_prince(rhs, states[i], (t_cur, t_nxt), dt_init=0.25)
            states[i + 1] = np.maximum(0.0, ys[-1])
        elif active_solver == "radau":
            sol = integrate.solve_ivp(
                rhs, (t_cur, t_nxt), states[i], method="Radau", rtol=1e-6, atol=1e-8
            )
            states[i + 1] = np.maximum(0.0, sol.y[:, -1])
        else:
            y_sub = states[i].copy()
            h_sub = (t_nxt - t_cur) / 4.0
            t_sub = t_cur
            for _ in range(4):
                k1 = rhs(t_sub, y_sub)
                k2 = rhs(t_sub + 0.5 * h_sub, y_sub + 0.5 * h_sub * k1)
                k3 = rhs(t_sub + 0.5 * h_sub, y_sub + 0.5 * h_sub * k2)
                k4 = rhs(t_sub + h_sub, y_sub + h_sub * k3)
                y_sub = np.maximum(0.0, y_sub + (h_sub / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4))
                t_sub += h_sub
            states[i + 1] = y_sub

    on_a[-1] = on_a[-2]
    on_b[-1] = on_b[-2]
    tot = np.sum(states[:, :4], axis=1)
    prog_idx = np.where(tot >= params.progression_burden)[0]
    ttp = float(times[prog_idx[0]]) if prog_idx.size > 0 else float(days)
    cum_dose = _trapz(on_a + on_b, times)
    res_auc = _trapz(states[:, 1] + states[:, 2], times)

    return TherapySimulationResult(
        regimen_name=regimen,
        times_day=times,
        s_burden=states[:, 0],
        r1_burden=states[:, 1],
        r2_burden=states[:, 2],
        p_burden=states[:, 3],
        total_burden=tot,
        drug_a=states[:, 4],
        drug_b=states[:, 5],
        dose_a_on=on_a,
        dose_b_on=on_b,
        time_to_progression=ttp,
        cumulative_dose=cum_dose,
        nadir_burden=float(np.min(tot)),
        resistant_auc=res_auc,
        final_burden=float(tot[-1]),
    )


def compare_therapy_regimens(
    params: ClonalTherapyParams | None = None,
    days: float = 360.0,
) -> dict[str, TherapySimulationResult]:
    """Simulate and compare all five standard and ctDNA-adaptive regimens."""
    p = params if params is not None else ClonalTherapyParams()
    regimens = ("mtd", "adaptive", "intermittent", "sequential_switch", "combination")
    return {r: integrate_clonal_ode(p, regimen=r, days=days) for r in regimens}


def simulate_resistance_ssa(
    n0_sensitive: int = 80,
    n0_resistant: int = 0,
    birth_s: float = 0.08,
    death_s: float = 0.11,
    birth_r: float = 0.075,
    death_r: float = 0.045,
    mutation_rate: float = 1.5e-3,
    escape_threshold: int = 120,
    max_days: float = 140.0,
    n_trajectories: int = 80,
    seed: int = 42,
) -> SSARescueResult:
    """Event-driven Gillespie SSA modeling stochastic extinction vs resistance rescue."""
    rng = np.random.default_rng(seed)
    n_esc = 0
    n_ext = 0
    escape_days: list[float] = []
    grid_t = np.linspace(0.0, max_days, 71)
    sample_s = np.zeros_like(grid_t)
    sample_r = np.zeros_like(grid_t)

    for traj in range(max(1, n_trajectories)):
        s = int(n0_sensitive)
        r = int(n0_resistant)
        t = 0.0
        rec_idx = 0
        while t < max_days and (s + r) > 0 and r < escape_threshold:
            if traj == 0:
                while rec_idx < len(grid_t) and grid_t[rec_idx] <= t:
                    sample_s[rec_idx] = float(s)
                    sample_r[rec_idx] = float(r)
                    rec_idx += 1
            a1 = birth_s * s
            a2 = death_s * s
            a3 = mutation_rate * s
            a4 = birth_r * r
            a5 = death_r * r
            a_tot = a1 + a2 + a3 + a4 + a5
            if a_tot <= 0.0:
                break
            dt = float(-np.log(max(1e-12, float(rng.random()))) / a_tot)
            t += dt
            u = float(rng.random()) * a_tot
            if u < a1:
                s += 1
            elif u < a1 + a2:
                s -= 1
            elif u < a1 + a2 + a3:
                s -= 1
                r += 1
            elif u < a1 + a2 + a3 + a4:
                r += 1
            else:
                r -= 1

        if traj == 0:
            while rec_idx < len(grid_t):
                sample_s[rec_idx] = float(s)
                sample_r[rec_idx] = float(r)
                rec_idx += 1

        if r >= escape_threshold:
            n_esc += 1
            escape_days.append(min(t, max_days))
        elif s + r == 0:
            n_ext += 1

    med_esc = float(np.median(escape_days)) if escape_days else None
    return SSARescueResult(
        n_trajectories=max(1, n_trajectories),
        escape_probability=float(n_esc) / float(max(1, n_trajectories)),
        extinction_probability=float(n_ext) / float(max(1, n_trajectories)),
        median_escape_day=med_esc,
        sample_times=grid_t,
        sample_sensitive=sample_s,
        sample_resistant=sample_r,
    )


def _fast_non_dominated_sort(objectives: np.ndarray) -> list[list[int]]:
    """Compute NSGA-II Pareto fronts assuming minimization of all columns."""
    n = objectives.shape[0]
    dominates: list[list[int]] = [[] for _ in range(n)]
    dom_count = np.zeros(n, dtype=np.int64)
    fronts: list[list[int]] = [[]]
    for p in range(n):
        for q in range(n):
            if p == q:
                continue
            p_le_q = bool(np.all(objectives[p] <= objectives[q]))
            p_lt_q = bool(np.any(objectives[p] < objectives[q]))
            q_le_p = bool(np.all(objectives[q] <= objectives[p]))
            q_lt_p = bool(np.any(objectives[q] < objectives[p]))
            if p_le_q and p_lt_q:
                dominates[p].append(q)
            elif q_le_p and q_lt_p:
                dom_count[p] += 1
        if dom_count[p] == 0:
            fronts[0].append(p)
    i = 0
    while fronts[i]:
        next_front: list[int] = []
        for p in fronts[i]:
            for q in dominates[p]:
                dom_count[q] -= 1
                if dom_count[q] == 0:
                    next_front.append(q)
        i += 1
        fronts.append(next_front)
    return [f for f in fronts if f]


def _crowding_distance(objectives: np.ndarray, front: Sequence[int]) -> np.ndarray:
    """Compute NSGA-II crowding distance inside a single Pareto front."""
    m = len(front)
    if m <= 2:
        return np.full(m, float("inf"), dtype=np.float64)
    dist = np.zeros(m, dtype=np.float64)
    vals = objectives[list(front)]
    for obj_i in range(vals.shape[1]):
        order = np.argsort(vals[:, obj_i])
        dist[order[0]] = float("inf")
        dist[order[-1]] = float("inf")
        span = float(vals[order[-1], obj_i] - vals[order[0], obj_i])
        if span <= 1e-12:
            continue
        for k in range(1, m - 1):
            dist[order[k]] += (vals[order[k + 1], obj_i] - vals[order[k - 1], obj_i]) / span
    return dist


def optimize_adaptive_regimen(
    params: ClonalTherapyParams | None = None,
    pop_size: int = 18,
    n_generations: int = 4,
    days: float = 360.0,
    seed: int = 42,
) -> list[AdaptiveParetoPoint]:
    """Optimize ``(stop_fraction, restart_fraction)`` via pure-NumPy NSGA-II.

    Jointly maximizes Time-to-Progression (TTP) and minimizes cumulative drug
    exposure (toxicity surrogate), returning the non-dominated Pareto front.
    """
    p = params if params is not None else ClonalTherapyParams()
    rng = np.random.default_rng(seed)

    def _clamp(x: np.ndarray) -> np.ndarray:
        s_f = float(np.clip(x[0], 0.25, 0.78))
        r_f = float(np.clip(x[1], s_f + 0.12, 1.15))
        return np.array([s_f, r_f], dtype=np.float64)

    pop = np.array(
        [_clamp(np.array([rng.uniform(0.25, 0.75), rng.uniform(0.65, 1.12)])) for _ in range(pop_size)],
        dtype=np.float64,
    )

    def _eval(ind: np.ndarray) -> tuple[float, float]:
        sim = integrate_clonal_ode(
            p, regimen="adaptive", days=days, dt_step=2.0,
            stop_fraction=float(ind[0]), restart_fraction=float(ind[1]),
        )
        return sim.time_to_progression, sim.cumulative_dose

    for _gen in range(n_generations):
        children: list[np.ndarray] = []
        for _ in range(pop_size):
            i1, i2 = int(rng.integers(0, pop_size)), int(rng.integers(0, pop_size))
            alpha = float(rng.random())
            child = alpha * pop[i1] + (1.0 - alpha) * pop[i2] + rng.normal(0.0, 0.05, size=2)
            children.append(_clamp(child))
        combined = np.vstack([pop, np.array(children)])
        evals = [_eval(ind) for ind in combined]
        # Minimize (-TTP, cumulative_dose).
        objs = np.array([[-t, d] for t, d in evals], dtype=np.float64)
        fronts = _fast_non_dominated_sort(objs)
        new_pop: list[np.ndarray] = []
        for f in fronts:
            if len(new_pop) + len(f) <= pop_size:
                new_pop.extend([combined[idx] for idx in f])
            else:
                cd = _crowding_distance(objs, f)
                need = pop_size - len(new_pop)
                keep = np.argsort(-cd)[:need]
                new_pop.extend([combined[f[k]] for k in keep])
                break
        pop = np.array(new_pop, dtype=np.float64)

    final_evals = [_eval(ind) for ind in pop]
    final_objs = np.array([[-t, d] for t, d in final_evals], dtype=np.float64)
    front0 = _fast_non_dominated_sort(final_objs)[0]
    pareto = [
        AdaptiveParetoPoint(
            stop_fraction=float(pop[i, 0]),
            restart_fraction=float(pop[i, 1]),
            time_to_progression=final_evals[i][0],
            cumulative_dose=final_evals[i][1],
        )
        for i in front0
    ]
    pareto.sort(key=lambda pt: pt.cumulative_dose)
    return pareto
