"""Inverse parameter calibration, profile likelihood, Morris screening, and Sobol UQ.

Implements:
- Trust-Region Reflective (TRF) nonlinear least-squares calibration of tumor
  ecology growth, kill, and initial resistant fraction parameters to serial
  ctDNA/burden observations, with Fisher Information covariance estimation.
- Raue-style 1D profile-likelihood identifiability scans.
- Morris elementary effects global screening (``mu*``, ``mu``, ``sigma``).
- Saltelli-Jansen quasi-random Sobol global sensitivity indices (``S1``, ``ST``)
  using SciPy's Sobol low-discrepancy generator with bootstrap confidence bands.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
from scipy import optimize
from scipy.stats import qmc

from somatrix.evolution import ClonalTherapyParams, integrate_clonal_ode


@dataclass(frozen=True)
class CalibrationResult:
    """Inverse TRF fit of clonal therapy parameters with FIM uncertainty."""

    param_names: list[str]
    best_values: np.ndarray
    std_err: np.ndarray
    corr_matrix: np.ndarray
    residual_rms: float
    sse: float
    fitted_times: np.ndarray
    fitted_burden: np.ndarray
    success: bool


@dataclass(frozen=True)
class ProfileLikelihoodCurve:
    """1D Raue profile-likelihood curve assessing parameter identifiability."""

    param_name: str
    grid: np.ndarray
    delta_chi2: np.ndarray
    ci_low: float
    ci_high: float
    identifiable: bool


@dataclass(frozen=True)
class MorrisResult:
    """Morris elementary effects screening ranking."""

    param_names: list[str]
    mu: np.ndarray
    mu_star: np.ndarray
    sigma: np.ndarray
    n_trajectories: int


@dataclass(frozen=True)
class SobolResult:
    """Jansen-Saltelli Sobol first-order and total-order sensitivity indices."""

    param_names: list[str]
    s1: np.ndarray
    st: np.ndarray
    s1_ci: np.ndarray  # (D, 2)
    st_ci: np.ndarray  # (D, 2)
    n_base_samples: int
    output_mean: float
    output_std: float


def calibrate_evolution_parameters(
    obs_times: Sequence[float] | np.ndarray,
    obs_burden: Sequence[float] | np.ndarray,
    regimen: str = "mtd",
    base_params: ClonalTherapyParams | None = None,
) -> CalibrationResult:
    """Calibrate ``(r_s, k_kill_a, init_r1)`` via TRF least squares and compute FIM.

    Parameters
    ----------
    obs_times : array-like
        Serial sampling days.
    obs_burden : array-like
        Observed normalized tumor burden (e.g., ctDNA-scaled burden).
    """
    t_obs = np.asarray(obs_times, dtype=np.float64)
    y_obs = np.asarray(obs_burden, dtype=np.float64)
    bp = base_params if base_params is not None else ClonalTherapyParams()
    max_day = float(np.max(t_obs))
    p_names = ["r_s", "k_kill_a", "init_r1"]
    x0 = np.array([bp.r_s, bp.k_kill_a, 0.025], dtype=np.float64)
    lb = np.array([0.015, 0.05, 0.002], dtype=np.float64)
    ub = np.array([0.11, 0.28, 0.14], dtype=np.float64)

    def _predict(theta: np.ndarray) -> np.ndarray:
        p = ClonalTherapyParams(
            r_s=float(theta[0]),
            r_r1=bp.r_r1,
            r_r2=bp.r_r2,
            r_p=bp.r_p,
            carrying_cap=bp.carrying_cap,
            alpha_sr=bp.alpha_sr,
            alpha_rs=bp.alpha_rs,
            k_kill_a=float(theta[1]),
            k_kill_b=bp.k_kill_b,
            ec50=bp.ec50,
            hill_h=bp.hill_h,
            mu_s_to_r1=bp.mu_s_to_r1,
            mu_s_to_r2=bp.mu_s_to_r2,
            k_sp=bp.k_sp,
            k_ps=bp.k_ps,
            k_el_drug=bp.k_el_drug,
            progression_burden=bp.progression_burden,
            collateral_boost=bp.collateral_boost,
        )
        y_init = (0.52, float(theta[2]), 0.015, 0.01, 0.0, 0.0)
        sim = integrate_clonal_ode(p, regimen=regimen, days=max_day, dt_step=2.0, y0=y_init)
        return np.asarray(np.interp(t_obs, sim.times_day, sim.total_burden), dtype=np.float64)

    res = optimize.least_squares(
        lambda x: _predict(x) - y_obs,
        x0,
        bounds=(lb, ub),
        method="trf",
        xtol=1e-4,
        ftol=1e-4,
        max_nfev=45,
    )
    resid = res.fun
    sse = float(np.sum(resid ** 2))
    dof = max(1, len(y_obs) - len(p_names))
    sigma2 = max(sse / float(dof), 1e-8)
    rms = float(np.sqrt(sse / float(max(1, len(y_obs)))))

    # Gauss-Newton Fisher Information approximation: I = (1/sigma^2) J^T J.
    jac = res.jac
    fim = (jac.T @ jac) / sigma2
    cov = np.linalg.pinv(fim + 1e-6 * np.eye(len(p_names)))
    se = np.sqrt(np.maximum(np.diag(cov), 1e-12))
    denom = np.outer(se, se)
    corr = np.clip(cov / np.maximum(denom, 1e-12), -1.0, 1.0)
    np.fill_diagonal(corr, 1.0)

    return CalibrationResult(
        param_names=p_names,
        best_values=res.x.copy(),
        std_err=se,
        corr_matrix=corr,
        residual_rms=rms,
        sse=sse,
        fitted_times=t_obs,
        fitted_burden=_predict(res.x),
        success=bool(res.success),
    )


def compute_profile_likelihood(
    obs_times: Sequence[float] | np.ndarray,
    obs_burden: Sequence[float] | np.ndarray,
    cal: CalibrationResult,
    param_index: int = 0,
    n_points: int = 9,
    span_fraction: float = 0.35,
) -> ProfileLikelihoodCurve:
    """Scan 1D profile likelihood ``Delta chi^2(theta_k)`` for identifiability."""
    t_obs = np.asarray(obs_times, dtype=np.float64)
    y_obs = np.asarray(obs_burden, dtype=np.float64)
    best = cal.best_values
    val0 = float(best[param_index])
    grid = np.linspace(max(1e-4, val0 * (1.0 - span_fraction)), val0 * (1.0 + span_fraction), n_points)
    max_day = float(np.max(t_obs))
    dof = max(1, len(y_obs) - len(best))
    sigma2 = max(cal.sse / float(dof), 1e-6)
    d_chi2 = np.zeros(n_points, dtype=np.float64)

    for i, gval in enumerate(grid):
        theta = best.copy()
        theta[param_index] = gval
        p = ClonalTherapyParams(r_s=float(theta[0]), k_kill_a=float(theta[1]))
        y_init = (0.52, float(theta[2]), 0.015, 0.01, 0.0, 0.0)
        sim = integrate_clonal_ode(p, regimen="mtd", days=max_day, dt_step=2.5, y0=y_init)
        pred = np.interp(t_obs, sim.times_day, sim.total_burden)
        sse_i = float(np.sum((pred - y_obs) ** 2))
        d_chi2[i] = max(0.0, (sse_i - cal.sse) / sigma2)

    ok = grid[d_chi2 <= 3.8415]
    ci_lo = float(ok[0]) if ok.size else val0
    ci_hi = float(ok[-1]) if ok.size else val0
    identifiable = bool(d_chi2[0] > 3.8415 and d_chi2[-1] > 3.8415)

    return ProfileLikelihoodCurve(
        param_name=cal.param_names[param_index],
        grid=grid,
        delta_chi2=d_chi2,
        ci_low=ci_lo,
        ci_high=ci_hi,
        identifiable=identifiable,
    )


def morris_sensitivity_screening(
    model_fn: Callable[[np.ndarray], float],
    param_names: Sequence[str],
    bounds: Sequence[tuple[float, float]],
    n_trajectories: int = 8,
    n_levels: int = 6,
    seed: int = 42,
) -> MorrisResult:
    """Compute Morris elementary effects ``(mu, mu*, sigma)`` over bounded inputs."""
    rng = np.random.default_rng(seed)
    d = len(param_names)
    lo = np.array([b[0] for b in bounds], dtype=np.float64)
    hi = np.array([b[1] for b in bounds], dtype=np.float64)
    span = hi - lo
    delta = float(n_levels) / (2.0 * float(n_levels - 1))
    effects: list[list[float]] = [[] for _ in range(d)]

    for _ in range(max(2, n_trajectories)):
        grid_choices = np.linspace(0.0, 1.0 - delta, max(2, n_levels // 2))
        u = rng.choice(grid_choices, size=d)
        y_cur = model_fn(lo + u * span)
        for j in rng.permutation(d):
            u_next = u.copy()
            if u_next[j] + delta <= 1.0 + 1e-9:
                step = delta
            else:
                step = -delta
            u_next[j] = float(np.clip(u_next[j] + step, 0.0, 1.0))
            y_next = model_fn(lo + u_next * span)
            ee = (y_next - y_cur) / step
            effects[int(j)].append(float(ee))
            u = u_next
            y_cur = y_next

    mu = np.array([float(np.mean(e)) for e in effects], dtype=np.float64)
    mu_star = np.array([float(np.mean(np.abs(e))) for e in effects], dtype=np.float64)
    sigma = np.array(
        [float(np.std(e, ddof=1)) if len(e) > 1 else 0.0 for e in effects],
        dtype=np.float64,
    )
    return MorrisResult(
        param_names=list(param_names),
        mu=mu,
        mu_star=mu_star,
        sigma=sigma,
        n_trajectories=max(2, n_trajectories),
    )


def sobol_sensitivity_analysis(
    model_fn: Callable[[np.ndarray], float],
    param_names: Sequence[str],
    bounds: Sequence[tuple[float, float]],
    n_base: int = 32,
    n_bootstrap: int = 60,
    seed: int = 42,
) -> SobolResult:
    """Compute Saltelli-Jansen Sobol ``S1`` and ``ST`` global sensitivity indices.

    Evaluates ``N * (D + 2)`` quasi-random Sobol samples using the Jansen (1999)
    variance estimators:
    - ``S1_i = 1 - mean((f(B) - f(AB_i))^2) / (2 * Var(Y))``
    - ``ST_i = mean((f(A) - f(AB_i))^2) / (2 * Var(Y))``
    """
    d = len(param_names)
    lo = np.array([b[0] for b in bounds], dtype=np.float64)
    hi = np.array([b[1] for b in bounds], dtype=np.float64)
    span = hi - lo

    # Round n_base up to nearest power of two for optimal Sobol balance properties.
    pow2 = int(2 ** np.ceil(np.log2(max(8, n_base))))
    sampler = qmc.Sobol(d=2 * d, scramble=True, seed=seed)
    u_all = sampler.random(pow2)
    a_mat = lo + u_all[:, :d] * span
    b_mat = lo + u_all[:, d:] * span

    fa = np.array([float(model_fn(row)) for row in a_mat], dtype=np.float64)
    fb = np.array([float(model_fn(row)) for row in b_mat], dtype=np.float64)
    fab = np.zeros((d, pow2), dtype=np.float64)
    for j in range(d):
        ab = a_mat.copy()
        ab[:, j] = b_mat[:, j]
        fab[j] = np.array([float(model_fn(row)) for row in ab], dtype=np.float64)

    def _indices(idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ya = fa[idx]
        yb = fb[idx]
        y_comb = np.concatenate([ya, yb])
        var_y = float(np.var(y_comb))
        if var_y <= 1e-12:
            return np.zeros(d, dtype=np.float64), np.zeros(d, dtype=np.float64)
        s1_v = np.zeros(d, dtype=np.float64)
        st_v = np.zeros(d, dtype=np.float64)
        for j in range(d):
            yab = fab[j, idx]
            s1_v[j] = 1.0 - float(np.mean((yb - yab) ** 2)) / (2.0 * var_y)
            st_v[j] = float(np.mean((ya - yab) ** 2)) / (2.0 * var_y)
        return np.clip(s1_v, 0.0, 1.0), np.clip(st_v, 0.0, 1.0)

    full_idx = np.arange(pow2)
    s1, st = _indices(full_idx)
    y_all = np.concatenate([fa, fb])

    rng = np.random.default_rng(seed + 19)
    b_s1 = np.zeros((n_bootstrap, d), dtype=np.float64)
    b_st = np.zeros((n_bootstrap, d), dtype=np.float64)
    for b in range(n_bootstrap):
        idx_b = rng.integers(0, pow2, size=pow2)
        b_s1[b], b_st[b] = _indices(idx_b)
    s1_ci = np.column_stack([np.percentile(b_s1, 2.5, axis=0), np.percentile(b_s1, 97.5, axis=0)])
    st_ci = np.column_stack([np.percentile(b_st, 2.5, axis=0), np.percentile(b_st, 97.5, axis=0)])

    return SobolResult(
        param_names=list(param_names),
        s1=s1,
        st=st,
        s1_ci=s1_ci,
        st_ci=st_ci,
        n_base_samples=pow2,
        output_mean=float(np.mean(y_all)),
        output_std=float(np.std(y_all)),
    )


def default_therapy_sobol_model(days: float = 260.0) -> tuple[
    Callable[[np.ndarray], float],
    list[str],
    list[tuple[float, float]],
]:
    """Return a Sobol sensitivity wrapper measuring resistant-clone AUC burden."""
    names = ["r_s", "r_r1", "alpha_sr", "k_kill_a", "k_sp"]
    bounds = [
        (0.032, 0.062),
        (0.022, 0.048),
        (0.75, 1.45),
        (0.10, 0.20),
        (0.005, 0.035),
    ]

    def _fn(x: np.ndarray) -> float:
        p = ClonalTherapyParams(
            r_s=float(x[0]),
            r_r1=float(x[1]),
            alpha_sr=float(x[2]),
            k_kill_a=float(x[3]),
            k_sp=float(x[4]),
        )
        sim = integrate_clonal_ode(p, regimen="adaptive", days=days, dt_step=3.0)
        return float(sim.resistant_auc)

    return _fn, names, bounds
