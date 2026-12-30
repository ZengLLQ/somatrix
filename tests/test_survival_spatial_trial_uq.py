"""Tests for survival analysis, MSI/HRD, spatial PDE, clinical trials, and audits."""

from __future__ import annotations

import numpy as np

from somatrix.clinical_trial import (
    obrien_fleming_boundaries,
    schoenfeld_power,
    schoenfeld_required_events,
    simon_two_stage_design,
    simulate_virtual_trial,
)
from somatrix.copynumber import GenomicScarReport
from somatrix.diagnostics import run_invariant_audit, run_performance_benchmarks
from somatrix.evolution import compare_therapy_regimens
from somatrix.msi_hrd import (
    compute_hrdetect_score,
    compute_panel_tmb_ci,
    compute_transcriptional_strand_bias,
    estimate_immune_editing_score,
    score_msi_loci,
    simulate_msi_loci,
)
from somatrix.simulator import simulate_clinical_cohort, simulate_patient_tumor
from somatrix.spatial_niche import (
    compute_morans_i,
    mantel_permutation_test,
    simulate_spatial_sampling_bias,
    solve_spatial_oxygen_drug_pde,
)
from somatrix.survival import (
    cohort_design_matrix,
    compute_cumulative_incidence,
    compute_survival_dca,
    fit_cox_ph,
    harrell_c_index,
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


def test_survival_km_logrank_cox_and_competing_risks() -> None:
    cohort = simulate_clinical_cohort(n_patients=260, seed=42)
    times, events, arms, x_mat, f_names = cohort_design_matrix(cohort.records)
    ev_types = np.array([r.event_type for r in cohort.records], dtype=np.int64)

    km0 = kaplan_meier(times[arms == 0], events[arms == 0], tau=24.0)
    km1 = kaplan_meier(times[arms == 1], events[arms == 1], tau=24.0)
    assert np.all(np.diff(km0.survival) <= 1e-12)
    assert km1.rmst > km0.rmst

    lr = log_rank_test(times, events, arms)
    assert lr.chi2_stat > 4.0
    assert lr.p_value < 0.05

    cox_e = fit_cox_ph(times, events, x_mat, feature_names=f_names, tie_method="efron")
    cox_b = fit_cox_ph(times, events, x_mat, feature_names=f_names, tie_method="breslow")
    assert cox_e.concordance_index > 0.65
    assert cox_e.coef[0] < 0.0  # true protective adaptive therapy effect
    assert cox_e.coef[1] > 0.0  # true adverse ctDNA tumor fraction effect
    assert np.allclose(cox_e.coef, cox_b.coef, atol=0.10)
    assert harrell_c_index([1, 2, 3, 4], [1, 1, 1, 1], [4, 3, 2, 1]) == 1.0

    cif = compute_cumulative_incidence(times, ev_types)
    assert np.allclose(cif.overall_survival + cif.cif_event1 + cif.cif_event2, 1.0, atol=1e-9)

    pred_risk = 1.0 - np.exp(-np.exp(x_mat @ cox_e.coef) * float(np.median(cox_e.base_cum_hazard)))
    dca = compute_survival_dca(times, events, pred_risk, horizon=24.0)
    assert dca.thresholds.shape == dca.net_benefit_model.shape


def test_msi_hrdetect_tmb_and_strand_bias() -> None:
    l_mss, n_mss = simulate_msi_loci(n_loci=16, msi_high=False, seed=7)
    l_msi, n_msi = simulate_msi_loci(n_loci=16, msi_high=True, seed=8)
    r_mss = score_msi_loci(l_mss, n_mss)
    r_msi = score_msi_loci(l_msi, n_msi)
    assert r_mss.status == "MSS"
    assert r_msi.status == "MSI-H"

    low_scar = GenomicScarReport(0, 1, 1, 2, 0.05, 0.9, 1, 0.1)
    hi_scar = GenomicScarReport(14, 18, 22, 54, 0.4, 0.05, 3, 0.7)
    assert not compute_hrdetect_score(0.03, 0.02, low_scar).hrd_positive
    assert compute_hrdetect_score(0.45, 0.35, hi_scar, brca_biallelic_loss=True).hrd_positive

    tmb = compute_panel_tmb_ci(n_mutations=20, panel_mb=1.5)
    assert tmb.ci_low < tmb.tmb_per_mb < tmb.ci_high
    assert tmb.tmb_high

    pat = simulate_patient_tumor(seed=9, n_mutations=200)
    strand_map = {m.gene: ("+" if hash(m.gene) % 2 == 0 else "-") for m in pat.mutations}
    sb = compute_transcriptional_strand_bias(pat.mutations, strand_map, target_sub="C>T")
    assert sb.transcribed_count + sb.untranscribed_count >= 1
    imm = estimate_immune_editing_score(pat.mutations)
    assert "clonal_obs_exp" in imm


def test_spatial_pde_morans_and_mantel() -> None:
    pde = solve_spatial_oxygen_drug_pde(grid_size=25, o2_consumption=3.0)
    assert abs(pde.proliferative_fraction + pde.hypoxic_fraction + pde.necrotic_fraction - 1.0) < 1e-9
    assert 0.0 < pde.mean_drug_penetration < 1.0
    # Center of tumor should be more hypoxic than outer boundary rim.
    mid = pde.grid_size // 2
    assert pde.oxygen_field[mid, mid] < pde.oxygen_field[0, 0]

    coords = np.array([[0, 0], [0.5, 0], [0, 0.5], [10, 10], [10.5, 10], [10, 10.5]])
    vals = np.array([1.0, 1.0, 1.0, 5.0, 5.0, 5.0])
    mi, _mz = compute_morans_i(coords, vals, length_scale=1.5)
    assert mi > 0.5

    d = np.sqrt(np.sum((coords[:, None, :] - coords[None, :, :]) ** 2, axis=2))
    r_m, p_m = mantel_permutation_test(d, d, n_perm=99, seed=1)
    assert abs(r_m - 1.0) < 1e-9
    assert p_m <= 0.05

    samp = simulate_spatial_sampling_bias(n_cells=240, n_biopsies=8, seed=12)
    assert samp.morans_i > 0.15
    assert 0.0 <= samp.mixing_entropy <= 1.0


def test_clinical_trial_design_and_uq() -> None:
    ev = schoenfeld_required_events(hazard_ratio=0.65, power=0.80)
    assert 120 <= ev <= 220
    assert schoenfeld_power(ev, hazard_ratio=0.65) >= 0.79

    obf = obrien_fleming_boundaries((0.33, 0.67, 1.0), method="obf")
    assert np.all(np.diff(obf.z_boundaries) < 0.0)
    poc = obrien_fleming_boundaries((0.5, 1.0), method="pocock")
    assert poc.cumulative_alpha[-1] > 0.04

    simon_opt = simon_two_stage_design(p0=0.20, p1=0.40, mode="optimal")
    simon_min = simon_two_stage_design(p0=0.20, p1=0.40, mode="minimax")
    assert simon_opt.type1_error <= 0.05
    assert simon_opt.power >= 0.80
    assert simon_min.n_total <= simon_opt.n_total

    vt = simulate_virtual_trial(n_patients=220, true_hr=0.65, seed=29)
    assert vt.hazard_ratio_est < 1.0

    # Calibration + Profile Likelihood + Morris + Sobol.
    regs = compare_therapy_regimens(days=110.0)
    t_obs = np.linspace(0.0, 90.0, 9)
    y_obs = np.interp(t_obs, regs["mtd"].times_day, regs["mtd"].total_burden)
    cal = calibrate_evolution_parameters(t_obs, y_obs, regimen="mtd")
    assert cal.residual_rms < 0.05
    prof = compute_profile_likelihood(t_obs, y_obs, cal, param_index=0, n_points=5)
    assert prof.grid.shape == prof.delta_chi2.shape

    s_fn, s_names, s_bounds = default_therapy_sobol_model(days=200.0)
    mor = morris_sensitivity_screening(s_fn, s_names, s_bounds, n_trajectories=4, seed=5)
    assert np.all(mor.mu_star >= 0.0)
    sob = sobol_sensitivity_analysis(s_fn, s_names, s_bounds, n_base=8, n_bootstrap=20, seed=5)
    assert np.all((sob.s1 >= 0.0) & (sob.s1 <= 1.0))
    assert np.all((sob.st >= 0.0) & (sob.st <= 1.0))


def test_invariant_audit_and_benchmarks() -> None:
    checks = run_invariant_audit(seed=42)
    assert len(checks) == 4
    assert all(c.passed for c in checks)
    bench = run_performance_benchmarks(seed=7)
    assert bench["pipeline_quick_seconds"] > 0.0
