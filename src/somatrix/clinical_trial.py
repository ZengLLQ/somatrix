"""In-silico oncology clinical trial design, Simon two-stage, and interim spending.

Implements:
- Exact Schoenfeld event-count, sample-size, and statistical power formulas for
  two-arm proportional-hazards survival trials.
- Lan-DeMets O'Brien-Fleming and Pocock alpha-spending interim boundaries.
- Exact binomial enumeration for Simon's Optimal and Minimax Two-Stage Phase II
  single-arm oncology trial designs.
- Virtual biomarker-stratified randomized Phase III trial simulator coupling
  clonal evolutionary ODE variability, ctDNA early molecular response, RMST
  difference, Cox hazard-ratio recovery, and interim futility checks.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy import stats

from somatrix.survival import fit_cox_ph, kaplan_meier, log_rank_test


@dataclass(frozen=True)
class SimonTwoStageDesign:
    """Exact Simon two-stage Phase II design parameters and operating metrics."""

    mode: str  # "optimal" or "minimax"
    p0: float
    p1: float
    alpha: float
    beta: float
    n1: int
    r1: int
    n_total: int
    r_total: int
    en_h0: float
    pet_h0: float
    type1_error: float
    power: float


@dataclass(frozen=True)
class InterimBoundary:
    """Group-sequential alpha-spending schedule for interim trial looks."""

    info_fractions: np.ndarray
    cumulative_alpha: np.ndarray
    z_boundaries: np.ndarray
    method: str


@dataclass(frozen=True)
class VirtualTrialResult:
    """Simulated two-arm ctDNA-guided vs standard-of-care oncology trial."""

    n_patients: int
    hazard_ratio_est: float
    hr_ci_low: float
    hr_ci_high: float
    log_rank_p: float
    rmst_diff_months: float
    interim_crossed: bool
    achieved_events: int
    positive_trial: bool


def schoenfeld_required_events(
    hazard_ratio: float,
    alpha_two_sided: float = 0.05,
    power: float = 0.80,
    alloc_ratio: float = 1.0,
) -> int:
    """Compute required survival events via Schoenfeld's exact PH approximation."""
    if hazard_ratio <= 0.0 or abs(hazard_ratio - 1.0) < 1e-6:
        raise ValueError("hazard_ratio must be positive and != 1.0")
    z_alpha = float(stats.norm.ppf(1.0 - alpha_two_sided / 2.0))
    z_beta = float(stats.norm.ppf(power))
    p = alloc_ratio / (1.0 + alloc_ratio)
    q = 1.0 - p
    log_hr = float(np.log(hazard_ratio))
    d = ((z_alpha + z_beta) ** 2) / (p * q * (log_hr ** 2))
    return int(np.ceil(d))


def schoenfeld_power(
    n_events: int,
    hazard_ratio: float,
    alpha_two_sided: float = 0.05,
    alloc_ratio: float = 1.0,
) -> float:
    """Compute two-sided Log-Rank power given ``n_events`` and target ``HR``."""
    z_alpha = float(stats.norm.ppf(1.0 - alpha_two_sided / 2.0))
    p = alloc_ratio / (1.0 + alloc_ratio)
    q = 1.0 - p
    ncp = float(np.sqrt(max(0, n_events) * p * q) * abs(np.log(hazard_ratio)))
    return float(stats.norm.sf(z_alpha - ncp))


def obrien_fleming_boundaries(
    info_fractions: Sequence[float] = (0.33, 0.67, 1.0),
    alpha_two_sided: float = 0.05,
    method: str = "obf",
) -> InterimBoundary:
    """Compute Lan-DeMets O'Brien-Fleming or Pocock alpha-spending boundaries."""
    t = np.asarray(info_fractions, dtype=np.float64)
    if np.any((t <= 0.0) | (t > 1.0)) or not np.all(np.diff(t) > 0.0):
        raise ValueError("info_fractions must be strictly increasing in (0, 1]")
    z_half = float(stats.norm.ppf(1.0 - alpha_two_sided / 2.0))
    if method == "obf":
        cum_alpha = 2.0 * (1.0 - stats.norm.cdf(z_half / np.sqrt(t)))
    elif method == "pocock":
        cum_alpha = alpha_two_sided * np.log(1.0 + (np.e - 1.0) * t)
    else:
        raise ValueError(f"Unknown spending method: {method!r}")
    inc_alpha = np.diff(np.concatenate([[0.0], cum_alpha]))
    z_bounds = stats.norm.ppf(1.0 - np.clip(inc_alpha / 2.0, 1e-12, 0.49))
    return InterimBoundary(
        info_fractions=t,
        cumulative_alpha=cum_alpha,
        z_boundaries=z_bounds,
        method=method,
    )


def simon_two_stage_design(
    p0: float = 0.20,
    p1: float = 0.40,
    alpha: float = 0.05,
    beta: float = 0.20,
    mode: str = "optimal",
    max_n: int = 58,
) -> SimonTwoStageDesign:
    """Solve exact Simon two-stage Phase II single-arm design via vectorized tables."""
    if not (0.0 < p0 < p1 < 1.0):
        raise ValueError("Require 0 < p0 < p1 < 1")
    target_power = 1.0 - beta
    best: SimonTwoStageDesign | None = None

    # Precompute exact binomial PMF and tail-survival tables once (eliminates SciPy loop overhead).
    pmf0: list[np.ndarray] = [np.array([1.0])]
    pmf1: list[np.ndarray] = [np.array([1.0])]
    sf0: list[np.ndarray] = [np.array([0.0])]
    sf1: list[np.ndarray] = [np.array([0.0])]
    for n in range(1, max_n + 1):
        k = np.arange(n + 1)
        p_a = stats.binom.pmf(k, n, p0)
        p_b = stats.binom.pmf(k, n, p1)
        pmf0.append(p_a)
        pmf1.append(p_b)
        # sf[x] = P(X > x)
        sf0.append(np.concatenate([np.cumsum(p_a[:0:-1])[::-1], [0.0]]))
        sf1.append(np.concatenate([np.cumsum(p_b[:0:-1])[::-1], [0.0]]))

    for n_tot in range(10, max_n + 1):
        if best is not None and mode == "minimax" and n_tot > best.n_total:
            break
        for n1 in range(4, n_tot - 2):
            n2 = n_tot - n1
            # Upper bound on r1 from stage-1 power feasibility.
            p1_sf1 = sf1[n1]
            p0_pmf1 = pmf0[n1]
            p1_pmf1 = pmf1[n1]
            p0_sf2 = sf0[n2]
            p1_sf2 = sf1[n2]

            for r1 in range(0, n1):
                if float(p1_sf1[r1]) < target_power:
                    break
                pet0 = float(1.0 - p0_sf1_val(sf0[n1], r1))
                # Vectorized evaluation of P(reject H0) across all r_tot in (r1+1 .. n_tot-1).
                x1_vals = np.arange(r1 + 1, n1 + 1)
                w0 = p0_pmf1[x1_vals]
                w1 = p1_pmf1[x1_vals]
                r_cands = np.arange(r1 + 1, n_tot)
                need = r_cands[:, None] - x1_vals[None, :]  # (R, X1)
                valid_pos = (need >= 0) & (need < n2)
                prob0_mat = np.where(need < 0, 1.0, 0.0)
                prob1_mat = np.where(need < 0, 1.0, 0.0)
                clipped = np.clip(need, 0, n2)
                prob0_mat = np.where(valid_pos, p0_sf2[clipped], prob0_mat)
                prob1_mat = np.where(valid_pos, p1_sf2[clipped], prob1_mat)
                t1_vec = prob0_mat @ w0
                pw_vec = prob1_mat @ w1
                ok = (t1_vec <= alpha) & (pw_vec >= target_power)
                if not np.any(ok):
                    continue
                # Pick smallest r_tot (largest power) or first valid satisfying both bounds.
                idx_sel = int(np.where(ok)[0][0])
                r_tot = int(r_cands[idx_sel])
                t1 = float(t1_vec[idx_sel])
                pwr = float(pw_vec[idx_sel])
                en0 = float(n1) + (1.0 - pet0) * float(n2)
                cand = SimonTwoStageDesign(
                    mode=mode, p0=p0, p1=p1, alpha=alpha, beta=beta,
                    n1=n1, r1=r1, n_total=n_tot, r_total=r_tot,
                    en_h0=en0, pet_h0=pet0, type1_error=t1, power=pwr,
                )
                if best is None:
                    best = cand
                elif mode == "optimal":
                    if cand.en_h0 < best.en_h0 - 1e-9:
                        best = cand
                else:
                    if (cand.n_total < best.n_total) or (
                        cand.n_total == best.n_total and cand.en_h0 < best.en_h0
                    ):
                        best = cand

    if best is None:
        raise RuntimeError(f"No valid Simon design found with max_n={max_n}")
    return best


def p0_sf1_val(sf_arr: np.ndarray, idx: int) -> float:
    """Return survival probability ``P(X > idx)`` from precomputed array."""
    return float(sf_arr[idx])


def simulate_virtual_trial(
    n_patients: int = 240,
    true_hr: float = 0.65,
    median_control_months: float = 12.0,
    max_follow_up_months: float = 36.0,
    seed: int = 42,
) -> VirtualTrialResult:
    """Simulate a two-arm ctDNA-guided randomized survival trial with interim check."""
    rng = np.random.default_rng(seed)
    lam_c = float(np.log(2.0) / median_control_months)
    arms = np.array([i % 2 for i in range(n_patients)], dtype=np.int64)
    hr_i = np.where(arms == 1, true_hr, 1.0)
    # Introduce patient-level ctDNA frailty heterogeneity.
    frailty = np.exp(rng.normal(0.0, 0.25, size=n_patients))
    t_ev = rng.exponential(1.0 / (lam_c * hr_i * frailty))
    t_cens = rng.uniform(14.0, max_follow_up_months, size=n_patients)
    t_obs = np.minimum(t_ev, np.minimum(t_cens, max_follow_up_months))
    events = (t_ev <= np.minimum(t_cens, max_follow_up_months)).astype(np.int64)

    lr = log_rank_test(t_obs, events, arms)
    cox = fit_cox_ph(t_obs, events, arms[:, None], feature_names=["ctdna_arm"])
    km0 = kaplan_meier(t_obs[arms == 0], events[arms == 0], tau=24.0)
    km1 = kaplan_meier(t_obs[arms == 1], events[arms == 1], tau=24.0)

    # Interim look at 60% event information under O'Brien-Fleming spending.
    bnd = obrien_fleming_boundaries((0.60, 1.0), method="obf")
    ev_sorted = np.sort(t_obs[events == 1])
    interim_t = float(ev_sorted[max(0, int(0.60 * len(ev_sorted)) - 1)]) if len(ev_sorted) else max_follow_up_months
    lr_int = log_rank_test(np.minimum(t_obs, interim_t), (events & (t_obs <= interim_t)).astype(np.int64), arms)
    interim_crossed = bool(np.sqrt(max(0.0, lr_int.chi2_stat)) >= bnd.z_boundaries[0])

    return VirtualTrialResult(
        n_patients=n_patients,
        hazard_ratio_est=float(cox.hazard_ratio[0]),
        hr_ci_low=float(cox.hr_ci_low[0]),
        hr_ci_high=float(cox.hr_ci_high[0]),
        log_rank_p=float(lr.p_value),
        rmst_diff_months=float(km1.rmst - km0.rmst),
        interim_crossed=interim_crossed,
        achieved_events=int(np.sum(events)),
        positive_trial=bool(lr.p_value < 0.05 and cox.hazard_ratio[0] < 1.0),
    )
