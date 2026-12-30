"""Example 4: Cox PH survival, competing risks, trial design, calibration, and Sobol UQ."""

from __future__ import annotations

import numpy as np

from somatrix.clinical_trial import (
    obrien_fleming_boundaries,
    schoenfeld_required_events,
    simon_two_stage_design,
    simulate_virtual_trial,
)
from somatrix.diagnostics import run_invariant_audit
from somatrix.evolution import compare_therapy_regimens
from somatrix.msi_hrd import compute_panel_tmb_ci, score_msi_loci, simulate_msi_loci
from somatrix.simulator import simulate_clinical_cohort
from somatrix.survival import (
    cohort_design_matrix,
    compute_cumulative_incidence,
    compute_survival_dca,
    fit_cox_ph,
    kaplan_meier,
    log_rank_test,
)
from somatrix.uncertainty import (
    calibrate_evolution_parameters,
    compute_profile_likelihood,
    default_therapy_sobol_model,
    morris_sensitivity_screening,
    sobol_sensitivity_analysis,
)
from somatrix.visualize import render_kaplan_meier, render_sobol_tornado


def main() -> None:
    cohort = simulate_clinical_cohort(n_patients=240, seed=31)
    times, events, arms, x_mat, f_names = cohort_design_matrix(cohort.records)
    ev_types = np.array([r.event_type for r in cohort.records], dtype=np.int64)

    km0 = kaplan_meier(times[arms == 0], events[arms == 0], tau=24.0)
    km1 = kaplan_meier(times[arms == 1], events[arms == 1], tau=24.0)
    lr = log_rank_test(times, events, arms)
    cox = fit_cox_ph(times, events, x_mat, feature_names=f_names, tie_method="efron")
    cif = compute_cumulative_incidence(times, ev_types)
    pred_risk = 1.0 - np.exp(-np.exp(x_mat @ cox.coef) * float(np.median(cox.base_cum_hazard)))
    dca = compute_survival_dca(times, events, pred_risk, horizon=24.0)

    print(render_kaplan_meier(km0, km1))
    print(f"Log-Rank chi2={lr.chi2_stat:.2f}, p={lr.p_value:.4g}, RMST diff={km1.rmst - km0.rmst:.2f} mo")
    print(f"Cox PH C-index={cox.concordance_index:.4f}, LRT p={cox.lrt_p_value:.4g}")
    print(f"Aalen-Johansen final sum={cif.overall_survival[-1] + cif.cif_event1[-1] + cif.cif_event2[-1]:.6f}")
    print(f"DCA net benefit @ pt=0.30: model={dca.net_benefit_model[5]:.3f}, all={dca.net_benefit_treat_all[5]:.3f}")

    # MSI + TMB confidence check.
    loci, norm_d = simulate_msi_loci(n_loci=16, msi_high=True, seed=31)
    msi = score_msi_loci(loci, norm_d)
    tmb = compute_panel_tmb_ci(n_mutations=24, panel_mb=1.5)
    print(
        f"MSI call={msi.status} ({msi.unstable_fraction:.2f}), "
        f"TMB={tmb.tmb_per_mb:.1f} [{tmb.ci_low:.1f}, {tmb.ci_high:.1f}]"
    )

    # Clinical trial design.
    ev_req = schoenfeld_required_events(hazard_ratio=0.65, power=0.85)
    bnd = obrien_fleming_boundaries((0.33, 0.67, 1.0), method="obf")
    simon = simon_two_stage_design(p0=0.20, p1=0.40, mode="optimal")
    vt = simulate_virtual_trial(n_patients=220, true_hr=0.65, seed=31)
    print(f"Schoenfeld events={ev_req}, OBF={[round(float(z), 2) for z in bnd.z_boundaries]}")
    print(f"Simon optimal: {simon.r1}/{simon.n1} -> {simon.r_total}/{simon.n_total} (EN0={simon.en_h0:.1f})")
    print(f"Virtual trial HR={vt.hazard_ratio_est:.3f}, p={vt.log_rank_p:.4g}")

    # TRF inverse calibration + Raue profile likelihood + Morris + Sobol.
    rng = np.random.default_rng(31)
    regs = compare_therapy_regimens(days=120.0)
    t_obs = np.linspace(0.0, 90.0, 12)
    y_obs = np.clip(
        np.interp(t_obs, regs["mtd"].times_day, regs["mtd"].total_burden) + rng.normal(0.0, 0.015, size=12),
        0.01,
        1.0,
    )
    cal = calibrate_evolution_parameters(t_obs, y_obs, regimen="mtd")
    prof = compute_profile_likelihood(t_obs, y_obs, cal, param_index=0, n_points=9)
    print(f"TRF calibration RMS={cal.residual_rms:.5f}, r_s profile CI=[{prof.ci_low:.4f}, {prof.ci_high:.4f}]")

    s_fn, s_names, s_bounds = default_therapy_sobol_model(days=240.0)
    mor = morris_sensitivity_screening(s_fn, s_names, s_bounds, n_trajectories=5, seed=31)
    sob = sobol_sensitivity_analysis(s_fn, s_names, s_bounds, n_base=8, n_bootstrap=25, seed=31)
    print("Morris top mu*:", s_names[int(np.argmax(mor.mu_star))])
    print(render_sobol_tornado(sob))

    for chk in run_invariant_audit(seed=31):
        status = "PASS" if chk.passed else "FAIL"
        print(f"Audit [{status}] {chk.name}: {chk.residual:.2e}")


if __name__ == "__main__":
    main()
