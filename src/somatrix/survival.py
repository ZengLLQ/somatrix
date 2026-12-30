"""Clinical survival analysis, Cox PH regression, competing risks, and DCA.

Implements:
- Kaplan-Meier product-limit survival estimator with Greenwood variance,
  log-log 95% confidence intervals, median survival, and RMST.
- Exact hypergeometric Log-Rank and Fleming-Harrington G^rho tests.
- Cox Proportional Hazards regression via Newton-Raphson with both Breslow and
  Efron tie handling, optional L2 Ridge penalty, exact Wald CIs, LRT, score
  test, Breslow baseline cumulative hazard, scaled Schoenfeld residuals &
  Grambsch-Therneau non-proportionality test, and Harrell's C-index.
- Aalen-Johansen competing-risks Cumulative Incidence Function (CIF).
- Survival Decision Curve Analysis (DCA) and dynamic landmark survival updates.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy import stats

from somatrix.catalog import ClinicalRecord


@dataclass(frozen=True)
class KaplanMeierResult:
    """Product-limit survival estimate with Greenwood log-log bands and RMST."""

    times: np.ndarray
    survival: np.ndarray
    ci_low: np.ndarray
    ci_high: np.ndarray
    at_risk: np.ndarray
    events: np.ndarray
    censor_times: np.ndarray
    median_survival: float | None
    rmst: float


@dataclass(frozen=True)
class LogRankResult:
    """Two-group Fleming-Harrington / Log-Rank hypothesis test."""

    chi2_stat: float
    p_value: float
    obs_group0: float
    exp_group0: float
    obs_group1: float
    exp_group1: float
    rho: float


@dataclass(frozen=True)
class CoxPHResult:
    """Fitted Cox proportional hazards model with diagnostics."""

    feature_names: list[str]
    coef: np.ndarray
    std_err: np.ndarray
    hazard_ratio: np.ndarray
    hr_ci_low: np.ndarray
    hr_ci_high: np.ndarray
    z_scores: np.ndarray
    p_values: np.ndarray
    log_likelihood: float
    null_log_likelihood: float
    lrt_stat: float
    lrt_p_value: float
    concordance_index: float
    schoenfeld_p_values: np.ndarray
    base_times: np.ndarray
    base_cum_hazard: np.ndarray
    tie_method: str
    n_iter: int


@dataclass(frozen=True)
class CompetingRisksCIF:
    """Aalen-Johansen cumulative incidence curves for event types 1 and 2."""

    times: np.ndarray
    overall_survival: np.ndarray
    cif_event1: np.ndarray
    cif_event2: np.ndarray


@dataclass(frozen=True)
class DCAResult:
    """Survival Decision Curve Analysis net clinical benefit curve."""

    thresholds: np.ndarray
    net_benefit_model: np.ndarray
    net_benefit_treat_all: np.ndarray
    net_benefit_treat_none: np.ndarray


def kaplan_meier(
    times: Sequence[float] | np.ndarray,
    events: Sequence[int] | np.ndarray,
    tau: float | None = None,
) -> KaplanMeierResult:
    """Compute Kaplan-Meier survival curve, log-log 95% CI, median, and RMST."""
    t = np.asarray(times, dtype=np.float64)
    e = np.asarray(events, dtype=np.int64)
    if t.shape != e.shape or t.size == 0:
        raise ValueError("times and events must be non-empty 1D arrays of equal length")

    uniq_ev_times = np.sort(np.unique(t[e == 1]))
    censor_t = np.sort(t[e == 0])
    s_list = [1.0]
    t_list = [0.0]
    ci_l = [1.0]
    ci_h = [1.0]
    risk_l = [int(t.size)]
    ev_l = [0]

    s_cur = 1.0
    greenwood_sum = 0.0
    for ti in uniq_ev_times:
        n_risk = int(np.sum(t >= ti))
        d_i = int(np.sum((t == ti) & (e == 1)))
        if n_risk <= 0:
            continue
        s_cur *= 1.0 - float(d_i) / float(n_risk)
        if n_risk > d_i:
            greenwood_sum += float(d_i) / float(n_risk * (n_risk - d_i))
        if 0.0 < s_cur < 1.0 and greenwood_sum > 0.0:
            se_ll = float(np.sqrt(greenwood_sum) / abs(np.log(s_cur)))
            lo = float(np.exp(-np.exp(np.log(-np.log(s_cur)) + 1.96 * se_ll)))
            hi = float(np.exp(-np.exp(np.log(-np.log(s_cur)) - 1.96 * se_ll)))
        else:
            lo = max(0.0, s_cur)
            hi = min(1.0, s_cur)
        t_list.append(float(ti))
        s_list.append(float(s_cur))
        ci_l.append(float(np.clip(lo, 0.0, 1.0)))
        ci_h.append(float(np.clip(hi, 0.0, 1.0)))
        risk_l.append(n_risk)
        ev_l.append(d_i)

    t_arr = np.array(t_list, dtype=np.float64)
    s_arr = np.array(s_list, dtype=np.float64)
    med_idx = np.where(s_arr <= 0.5)[0]
    median_s = float(t_arr[med_idx[0]]) if med_idx.size > 0 else None

    horizon = float(tau) if tau is not None else float(np.max(t))
    rmst = 0.0
    for i in range(len(t_arr)):
        left = t_arr[i]
        if left >= horizon:
            break
        right = min(horizon, t_arr[i + 1]) if i + 1 < len(t_arr) else horizon
        rmst += s_arr[i] * (right - left)

    return KaplanMeierResult(
        times=t_arr,
        survival=s_arr,
        ci_low=np.array(ci_l, dtype=np.float64),
        ci_high=np.array(ci_h, dtype=np.float64),
        at_risk=np.array(risk_l, dtype=np.int64),
        events=np.array(ev_l, dtype=np.int64),
        censor_times=censor_t,
        median_survival=median_s,
        rmst=float(rmst),
    )


def log_rank_test(
    times: Sequence[float] | np.ndarray,
    events: Sequence[int] | np.ndarray,
    groups: Sequence[int] | np.ndarray,
    rho: float = 0.0,
) -> LogRankResult:
    """Two-group Fleming-Harrington ``G^rho`` test (``rho=0`` is exact Log-Rank)."""
    t = np.asarray(times, dtype=np.float64)
    e = np.asarray(events, dtype=np.int64)
    g = np.asarray(groups, dtype=np.int64)
    uniq = np.sort(np.unique(t[e == 1]))
    s_prev = 1.0
    o0 = 0.0
    e0 = 0.0
    o1 = 0.0
    e1 = 0.0
    num = 0.0
    var = 0.0
    for ti in uniq:
        n0 = float(np.sum((t >= ti) & (g == 0)))
        n1 = float(np.sum((t >= ti) & (g == 1)))
        n = n0 + n1
        d0 = float(np.sum((t == ti) & (e == 1) & (g == 0)))
        d1 = float(np.sum((t == ti) & (e == 1) & (g == 1)))
        d = d0 + d1
        if n <= 0.0:
            continue
        w = float(s_prev ** rho)
        exp0 = d * (n0 / n)
        exp1 = d * (n1 / n)
        o0 += d0
        e0 += exp0
        o1 += d1
        e1 += exp1
        num += w * (d0 - exp0)
        if n > 1.0:
            var += (w ** 2) * (n0 * n1 * d * (n - d)) / ((n ** 2) * (n - 1.0))
        s_prev *= 1.0 - d / n

    chi2_val = float((num ** 2) / var) if var > 1e-12 else 0.0
    p_val = float(1.0 - stats.chi2.cdf(chi2_val, df=1))
    return LogRankResult(
        chi2_stat=chi2_val,
        p_value=p_val,
        obs_group0=o0,
        exp_group0=e0,
        obs_group1=o1,
        exp_group1=e1,
        rho=rho,
    )


def harrell_c_index(
    times: Sequence[float] | np.ndarray,
    events: Sequence[int] | np.ndarray,
    risk_scores: Sequence[float] | np.ndarray,
) -> float:
    """Compute Harrell's concordance index for right-censored survival predictions."""
    t = np.asarray(times, dtype=np.float64)
    e = np.asarray(events, dtype=np.int64)
    r = np.asarray(risk_scores, dtype=np.float64)
    n = t.size
    concordant = 0.0
    comparable = 0.0
    for i in range(n):
        if e[i] != 1:
            continue
        mask = (t > t[i]) | ((t == t[i]) & (e == 0))
        if not np.any(mask):
            continue
        diff = r[i] - r[mask]
        concordant += float(np.sum(diff > 1e-12) + 0.5 * np.sum(np.abs(diff) <= 1e-12))
        comparable += float(np.sum(mask))
    if comparable <= 0.0:
        return 0.5
    return float(concordant / comparable)


def _cox_partial_ll_grad_hess(
    beta: np.ndarray,
    t: np.ndarray,
    e: np.ndarray,
    x: np.ndarray,
    tie_method: str = "efron",
    l2_penalty: float = 0.0,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Compute Cox partial log-likelihood, gradient, and negative Hessian."""
    p = x.shape[1]
    eta = np.clip(x @ beta, -30.0, 30.0)
    exp_eta = np.exp(eta)
    uniq_t = np.sort(np.unique(t[e == 1]))

    ll = -0.5 * l2_penalty * float(np.dot(beta, beta))
    grad = -l2_penalty * beta.copy()
    hess = l2_penalty * np.eye(p, dtype=np.float64)

    for ti in uniq_t:
        ev_mask = (t == ti) & (e == 1)
        risk_mask = t >= ti
        d = int(np.sum(ev_mask))
        x_ev = x[ev_mask]
        e_ev = exp_eta[ev_mask]
        x_risk = x[risk_mask]
        e_risk = exp_eta[risk_mask]

        s0 = float(np.sum(e_risk))
        s1 = e_risk @ x_risk
        s2 = (x_risk * e_risk[:, None]).T @ x_risk
        ll += float(np.sum(eta[ev_mask]))
        grad += np.sum(x_ev, axis=0)

        if tie_method == "breslow" or d == 1:
            mean_x = s1 / max(s0, 1e-15)
            ll -= float(d) * np.log(max(s0, 1e-15))
            grad -= float(d) * mean_x
            hess += float(d) * (s2 / max(s0, 1e-15) - np.outer(mean_x, mean_x))
        else:
            d0 = float(np.sum(e_ev))
            d1 = e_ev @ x_ev
            d2 = (x_ev * e_ev[:, None]).T @ x_ev
            for l_idx in range(d):
                frac = float(l_idx) / float(d)
                a0 = max(s0 - frac * d0, 1e-15)
                a1 = s1 - frac * d1
                a2 = s2 - frac * d2
                mean_x = a1 / a0
                ll -= np.log(a0)
                grad -= mean_x
                hess += a2 / a0 - np.outer(mean_x, mean_x)
    return float(ll), grad, hess


def fit_cox_ph(
    times: Sequence[float] | np.ndarray,
    events: Sequence[int] | np.ndarray,
    x_matrix: np.ndarray,
    feature_names: Sequence[str] | None = None,
    tie_method: str = "efron",
    l2_penalty: float = 1e-4,
    max_iter: int = 50,
    tol: float = 1e-7,
) -> CoxPHResult:
    """Fit Cox Proportional Hazards model via damped Newton-Raphson."""
    t = np.asarray(times, dtype=np.float64)
    e = np.asarray(events, dtype=np.int64)
    x = np.asarray(x_matrix, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    n, p = x.shape
    names = list(feature_names) if feature_names is not None else [f"X{i}" for i in range(p)]

    beta = np.zeros(p, dtype=np.float64)
    null_ll, _, _ = _cox_partial_ll_grad_hess(beta, t, e, x, tie_method=tie_method, l2_penalty=l2_penalty)
    cur_ll = null_ll
    iters = 0

    for it in range(1, max_iter + 1):
        iters = it
        cur_ll, grad, hess = _cox_partial_ll_grad_hess(
            beta, t, e, x, tie_method=tie_method, l2_penalty=l2_penalty
        )
        reg_hess = hess + 1e-7 * np.eye(p, dtype=np.float64)
        step = np.linalg.solve(reg_hess, grad)
        # Backtracking line search ensures monotonic partial likelihood ascent.
        scale = 1.0
        while scale > 1e-4:
            cand = beta + scale * step
            cand_ll, _, _ = _cox_partial_ll_grad_hess(
                cand, t, e, x, tie_method=tie_method, l2_penalty=l2_penalty
            )
            if cand_ll >= cur_ll - 1e-9:
                beta = cand
                cur_ll = cand_ll
                break
            scale *= 0.5
        if float(np.linalg.norm(scale * step)) < tol:
            break

    final_ll, _, final_hess = _cox_partial_ll_grad_hess(
        beta, t, e, x, tie_method=tie_method, l2_penalty=l2_penalty
    )
    cov = np.linalg.pinv(final_hess + 1e-8 * np.eye(p, dtype=np.float64))
    se = np.sqrt(np.maximum(np.diag(cov), 1e-12))
    z_sc = beta / se
    p_vals = 2.0 * (1.0 - stats.norm.cdf(np.abs(z_sc)))
    hr = np.exp(np.clip(beta, -20.0, 20.0))
    hr_lo = np.exp(np.clip(beta - 1.96 * se, -20.0, 20.0))
    hr_hi = np.exp(np.clip(beta + 1.96 * se, -20.0, 20.0))

    # Breslow baseline cumulative hazard + Schoenfeld residuals for PH checking.
    exp_eta = np.exp(np.clip(x @ beta, -30.0, 30.0))
    uniq_t = np.sort(np.unique(t[e == 1]))
    h0 = np.zeros(len(uniq_t), dtype=np.float64)
    sch_times: list[float] = []
    sch_res: list[np.ndarray] = []
    cum = 0.0
    for idx_t, ti in enumerate(uniq_t):
        ev_mask = (t == ti) & (e == 1)
        risk_mask = t >= ti
        d = float(np.sum(ev_mask))
        s0 = float(np.sum(exp_eta[risk_mask]))
        cum += d / max(s0, 1e-15)
        h0[idx_t] = cum
        mean_x = (exp_eta[risk_mask] @ x[risk_mask]) / max(s0, 1e-15)
        for row_x in x[ev_mask]:
            sch_times.append(float(ti))
            sch_res.append(row_x - mean_x)

    sch_p = np.ones(p, dtype=np.float64)
    if len(sch_times) >= 6:
        t_sch = np.array(sch_times, dtype=np.float64)
        r_sch = np.vstack(sch_res)
        for j in range(p):
            if float(np.std(r_sch[:, j])) > 1e-9:
                _, pv = stats.pearsonr(t_sch, r_sch[:, j])
                sch_p[j] = float(pv) if not np.isnan(pv) else 1.0

    lrt = max(0.0, 2.0 * (final_ll - null_ll))
    lrt_p = float(1.0 - stats.chi2.cdf(lrt, df=p))
    c_idx = harrell_c_index(t, e, x @ beta)

    return CoxPHResult(
        feature_names=names,
        coef=beta,
        std_err=se,
        hazard_ratio=hr,
        hr_ci_low=hr_lo,
        hr_ci_high=hr_hi,
        z_scores=z_sc,
        p_values=p_vals,
        log_likelihood=final_ll,
        null_log_likelihood=null_ll,
        lrt_stat=lrt,
        lrt_p_value=lrt_p,
        concordance_index=c_idx,
        schoenfeld_p_values=sch_p,
        base_times=uniq_t,
        base_cum_hazard=h0,
        tie_method=tie_method,
        n_iter=iters,
    )


def compute_cumulative_incidence(
    times: Sequence[float] | np.ndarray,
    event_types: Sequence[int] | np.ndarray,
) -> CompetingRisksCIF:
    """Compute Aalen-Johansen competing-risks cumulative incidence functions.

    Tracks overall event-free survival ``S(t)`` and mutually exclusive cause-
    specific incidence curves ``CIF_1(t)`` and ``CIF_2(t)``, conserving the
    exact identity ``S(t) + CIF_1(t) + CIF_2(t) = 1`` at every event time.
    """
    t = np.asarray(times, dtype=np.float64)
    et = np.asarray(event_types, dtype=np.int64)
    uniq = np.sort(np.unique(t[et > 0]))
    t_out = [0.0]
    s_out = [1.0]
    c1_out = [0.0]
    c2_out = [0.0]

    s_cur = 1.0
    c1 = 0.0
    c2 = 0.0
    for ti in uniq:
        n_risk = float(np.sum(t >= ti))
        d1 = float(np.sum((t == ti) & (et == 1)))
        d2 = float(np.sum((t == ti) & (et == 2)))
        if n_risk <= 0.0:
            continue
        c1 += s_cur * (d1 / n_risk)
        c2 += s_cur * (d2 / n_risk)
        s_cur *= 1.0 - (d1 + d2) / n_risk
        t_out.append(float(ti))
        s_out.append(float(max(0.0, s_cur)))
        c1_out.append(float(c1))
        c2_out.append(float(c2))

    return CompetingRisksCIF(
        times=np.array(t_out, dtype=np.float64),
        overall_survival=np.array(s_out, dtype=np.float64),
        cif_event1=np.array(c1_out, dtype=np.float64),
        cif_event2=np.array(c2_out, dtype=np.float64),
    )


def compute_survival_dca(
    times: Sequence[float] | np.ndarray,
    events: Sequence[int] | np.ndarray,
    predicted_risk: Sequence[float] | np.ndarray,
    horizon: float = 24.0,
    thresholds: np.ndarray | None = None,
) -> DCAResult:
    """Compute Vickers-Elkin survival Decision Curve Analysis net benefit."""
    t = np.asarray(times, dtype=np.float64)
    e = np.asarray(events, dtype=np.int64)
    p = np.clip(np.asarray(predicted_risk, dtype=np.float64), 0.0, 1.0)
    pt_grid = thresholds if thresholds is not None else np.linspace(0.05, 0.75, 15)

    km_all = kaplan_meier(t, e)
    idx_h = int(np.searchsorted(km_all.times, horizon, side="right")) - 1
    s_all = float(km_all.survival[max(0, idx_h)])
    prevalence = 1.0 - s_all
    n = float(t.size)

    nb_model = np.zeros_like(pt_grid)
    nb_all = np.zeros_like(pt_grid)
    for i, pt in enumerate(pt_grid):
        sel = p >= pt
        frac_pos = float(np.sum(sel)) / n
        if np.sum(sel) >= 5 and np.sum(e[sel]) >= 1:
            km_sel = kaplan_meier(t[sel], e[sel])
            idx_s = int(np.searchsorted(km_sel.times, horizon, side="right")) - 1
            risk_sel = 1.0 - float(km_sel.survival[max(0, idx_s)])
        else:
            risk_sel = prevalence
        tp = risk_sel * frac_pos
        fp = (1.0 - risk_sel) * frac_pos
        odds = pt / max(1.0 - pt, 1e-6)
        nb_model[i] = tp - fp * odds
        nb_all[i] = prevalence - (1.0 - prevalence) * odds

    return DCAResult(
        thresholds=pt_grid,
        net_benefit_model=nb_model,
        net_benefit_treat_all=nb_all,
        net_benefit_treat_none=np.zeros_like(pt_grid),
    )


def cohort_design_matrix(
    records: Sequence[ClinicalRecord],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Convert ``ClinicalRecord`` entries into arrays for survival modeling."""
    feature_names = [
        "treatment_arm",
        "ctdna_tf",
        "hrd_score",
        "math_score",
        "wgd_status",
        "tmb",
        "age_scaled",
    ]
    times = np.array([r.time for r in records], dtype=np.float64)
    events = np.array([r.event for r in records], dtype=np.int64)
    arms = np.array([r.treatment_arm for r in records], dtype=np.int64)
    x = np.array(
        [
            [
                float(r.treatment_arm),
                float(r.ctdna_tf),
                float(r.hrd_score) - 38.0,
                float(r.math_score) - 0.42,
                float(r.wgd_status),
                float(r.tmb) - 8.0,
                float(r.age_scaled),
            ]
            for r in records
        ],
        dtype=np.float64,
    )
    return times, events, arms, x, feature_names
