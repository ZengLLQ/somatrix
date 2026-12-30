"""Command-line interface for Somatrix somatic genomics and oncology simulation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import numpy as np

from somatrix.catalog import format_somatic_vcf, load_reference_sbs_signatures
from somatrix.clinical_trial import (
    obrien_fleming_boundaries,
    schoenfeld_required_events,
    simon_two_stage_design,
    simulate_virtual_trial,
)
from somatrix.copynumber import (
    compute_genomic_scars,
    compute_math_score,
    estimate_purity_ploidy,
    segment_joint_logr_baf,
)
from somatrix.diagnostics import run_invariant_audit
from somatrix.msi_hrd import (
    compute_hrdetect_score,
    compute_panel_tmb_ci,
    score_msi_loci,
    simulate_msi_loci,
)
from somatrix.spatial_niche import simulate_spatial_sampling_bias, solve_spatial_oxygen_drug_pde
from somatrix.ctdna import (
    analyze_fragmentomics,
    compute_mrd_lod95,
    detect_molecular_relapse,
    evaluate_mrd_calling,
    simulate_ctdna_pk,
)
from somatrix.evolution import (
    compare_therapy_regimens,
    optimize_adaptive_regimen,
    simulate_resistance_ssa,
)
from somatrix.phylogeny import (
    annotate_tree_evolution,
    check_infinite_sites_rules,
    reconstruct_clone_trees,
)
from somatrix.pipeline import run_end_to_end_pipeline
from somatrix.signatures import (
    build_sbs96_matrix,
    detect_kataegis_foci,
    extract_signatures_nmf,
    match_signatures_to_catalog,
    refit_signatures_nnls,
)
from somatrix.simulator import (
    simulate_clinical_cohort,
    simulate_ctdna_fragments,
    simulate_patient_tumor,
    simulate_signature_count_matrix,
)
from somatrix.subclones import cluster_subclones_dpmm, compute_dndscv_selection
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
    default_therapy_sobol_model,
    sobol_sensitivity_analysis,
)
from somatrix.visualize import (
    render_clone_tree,
    render_copy_number_track,
    render_evolution_trajectory,
    render_exposure_bars,
    render_fragment_distribution,
    render_kaplan_meier,
    render_rainfall_plot,
    render_signature_spectrum,
    render_sobol_tornado,
)


def _write_json(path_str: str | None, payload: dict[str, object]) -> None:
    if not path_str:
        return
    out_path = Path(path_str)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="ascii")
    print(f"Saved JSON summary to {out_path}")


def _cmd_simulate(args: argparse.Namespace) -> int:
    patient = simulate_patient_tumor(
        patient_id=args.patient_id,
        seed=args.seed,
        n_regions=args.n_regions,
        n_mutations=args.n_mutations,
        wgd=args.wgd,
        tumor_fraction=args.tumor_fraction,
    )
    sample_ids = [s.sample_id for s in patient.samples]
    print(f"Simulated {patient.patient_id}: {len(patient.mutations)} mutations across {sample_ids}")
    print(f"  True purity={patient.true_purity:.3f}, ploidy={patient.true_ploidy:.2f}, WGD={patient.true_wgd}")
    print(f"  True cfDNA tumor fraction={patient.fragments.true_tumor_fraction:.3f}")
    if args.vcf_out:
        out_p = Path(args.vcf_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(format_somatic_vcf(patient.mutations, sample_ids), encoding="ascii")
        print(f"  Wrote VCFv4.2 to {out_p}")
    return 0


def _cmd_signatures(args: argparse.Namespace) -> int:
    ref_cat = load_reference_sbs_signatures()
    counts, _true_exp, active = simulate_signature_count_matrix(
        active_signatures=("SBS1", "SBS2", "SBS3", "SBS5"),
        n_samples=args.n_samples,
        mean_mutations=450,
        seed=args.seed,
    )
    nmf = extract_signatures_nmf(counts, rank=4, objective="kl", n_restarts=3, seed=args.seed)
    matches = match_signatures_to_catalog(nmf.w_basis, ref_cat)
    print(f"De Novo NMF (rank=4, active={active}): RSS={nmf.rss_explained:.4f}, KL={nmf.kl_divergence:.2f}")
    for comp_i, sig_name, cos_sim in matches:
        print(f"  Comp {comp_i} -> {sig_name:<6} (cosine={cos_sim:.4f})")

    patient = simulate_patient_tumor(seed=args.seed, n_mutations=240, add_kataegis=True)
    p_mat, _ = build_sbs96_matrix({patient.patient_id: patient.mutations})
    sub_cat = {k: ref_cat[k] for k in ("SBS1", "SBS2", "SBS3", "SBS5", "SBS13", "SBS17b", "SBS18")}
    refit = refit_signatures_nnls(p_mat, sub_cat, n_bootstrap=40, seed=args.seed)
    print(render_signature_spectrum(p_mat[0], title=f"{patient.patient_id} SBS96 SPECTRUM"))
    exp_map = {n: float(v) for n, v in zip(refit.signature_names, refit.exposures[0])}
    print(render_exposure_bars(exp_map, title="REFITTED EXPOSURES"))
    kata = detect_kataegis_foci(patient.mutations)
    print(render_rainfall_plot(kata))
    return 0


def _cmd_phylogeny(args: argparse.Namespace) -> int:
    patient = simulate_patient_tumor(
        seed=args.seed, n_regions=args.n_regions, n_mutations=240, wgd=args.wgd
    )
    segs = segment_joint_logr_baf(
        patient.probe_chrom, patient.probe_pos, patient.probe_logr, patient.probe_baf
    )
    pp = estimate_purity_ploidy(segs)
    scars = compute_genomic_scars(pp.segments, baseline_ploidy=pp.ploidy)
    math_sc = compute_math_score(patient.mutations, patient.samples[0].sample_id)
    print(render_copy_number_track(pp.segments, pp.purity, pp.ploidy, pp.wgd_detected))
    print(
        f"Scars: LOH={scars.loh_count}, TAI={scars.tai_count}, "
        f"LST={scars.lst_count}, HRD={scars.hrd_sum}, MATH={math_sc:.1f}"
    )

    s_ids = [s.sample_id for s in patient.samples]
    pur_map = {s.sample_id: pp.purity for s in patient.samples}
    dnds = compute_dndscv_selection(patient.mutations)
    if dnds:
        top_g = dnds[0]
        print(f"Top dN/dS gene: {top_g.gene} (w_mis={top_g.w_mis:.2f}, q={top_g.q_value:.4g})")
    sub = cluster_subclones_dpmm(patient.mutations, s_ids, pur_map, n_iter=55, burn_in=20, seed=args.seed)
    diag = check_infinite_sites_rules(sub.cluster_ids, s_ids, sub.cluster_ccf)
    trees = reconstruct_clone_trees(sub)
    evo = annotate_tree_evolution(trees[0], sub, patient.mutations)
    print(
        f"Clusters={sub.cluster_ids}, crossing_pairs={len(diag.crossing_pairs)}, "
        f"branching_idx={evo.branching_index:.2f}"
    )
    print(render_clone_tree(trees[0], evo))
    return 0


def _cmd_ctdna(args: argparse.Namespace) -> int:
    rec = simulate_ctdna_fragments(seed=args.seed, tumor_fraction=args.tumor_fraction)
    prof = analyze_fragmentomics(rec)
    print(render_fragment_distribution(prof))
    print(
        f"Features: modal={prof.modal_length_bp}bp, 10.4bp_FFT={prof.periodicity_10p4bp_power:.3f}, "
        f"WPS_period={prof.wps_periodicity_bp:.0f}bp, MDS={prof.motif_diversity_score:.3f}, "
        f"CCCA={prof.ccca_fraction:.3f}"
    )
    rng = np.random.default_rng(args.seed)
    dps = np.full(32, 4000, dtype=np.int64)
    alts = rng.binomial(dps, 0.0001 + 0.5 * args.tumor_fraction * 0.02)
    mrd = evaluate_mrd_calling(alts, dps, error_rate=1e-4)
    lod = compute_mrd_lod95(32, 4000, error_rate=1e-4)
    pk = simulate_ctdna_pk()
    rel = detect_molecular_relapse([0, 30, 60, 90, 120, 150], [0.0003, 0.0004, 0.0012, 0.0038, 0.0075, 0.014])
    print(
        f"MRD: detected={mrd.detected}, LLR={mrd.llr_stat:.2f}, p={mrd.p_value:.3g}, "
        f"TF_mle={mrd.tumor_fraction_mle:.5f}, duplex_LoD95={lod:.5f}"
    )
    print(
        f"PK Lead-Time: {pk.lead_time_days:.1f} days "
        f"(mol={pk.molecular_relapse_day}, rad={pk.radiographic_relapse_day})"
    )
    print(f"Longitudinal SPRT Alert: triggered={rel.alert_triggered}, day={rel.alert_day}")
    return 0


def _cmd_evolve(args: argparse.Namespace) -> int:
    regs = compare_therapy_regimens(days=args.days)
    print("=== THERAPY REGIMEN COMPARISON ===")
    print("  Regimen             TTP(d)   Dose    Nadir   ResAUC")
    for name, sim in regs.items():
        print(
            f"  {name:<18}  {sim.time_to_progression:6.1f}  {sim.cumulative_dose:6.1f}  "
            f"{sim.nadir_burden:6.3f}  {sim.resistant_auc:7.2f}"
        )
    print(render_evolution_trajectory(regs["adaptive"]))
    ssa = simulate_resistance_ssa(n_trajectories=50, seed=args.seed)
    print(f"Gillespie SSA rescue: P_escape={ssa.escape_probability:.3f}, P_extinct={ssa.extinction_probability:.3f}")
    pareto = optimize_adaptive_regimen(pop_size=12, n_generations=3, days=args.days, seed=args.seed)
    print(f"NSGA-II Pareto frontier ({len(pareto)} points); best TTP={max(p.time_to_progression for p in pareto):.1f}d")
    t_obs = np.linspace(0.0, 90.0, 10)
    y_obs = np.interp(t_obs, regs["mtd"].times_day, regs["mtd"].total_burden)
    cal = calibrate_evolution_parameters(t_obs, y_obs, regimen="mtd")
    print(f"TRF Calibration RMS={cal.residual_rms:.5f}, success={cal.success}")
    s_fn, s_names, s_bounds = default_therapy_sobol_model(days=min(args.days, 240.0))
    sob = sobol_sensitivity_analysis(s_fn, s_names, s_bounds, n_base=8, n_bootstrap=20, seed=args.seed)
    print(render_sobol_tornado(sob))
    return 0


def _cmd_cohort(args: argparse.Namespace) -> int:
    cohort = simulate_clinical_cohort(n_patients=args.n_patients, seed=args.seed)
    times, events, arms, x_mat, f_names = cohort_design_matrix(cohort.records)
    ev_types = np.array([r.event_type for r in cohort.records], dtype=np.int64)
    km0 = kaplan_meier(times[arms == 0], events[arms == 0])
    km1 = kaplan_meier(times[arms == 1], events[arms == 1])
    lr = log_rank_test(times, events, arms)
    cox = fit_cox_ph(times, events, x_mat, feature_names=f_names, tie_method="efron")
    cif = compute_cumulative_incidence(times, ev_types)
    pred_risk = 1.0 - np.exp(-np.exp(x_mat @ cox.coef) * float(np.median(cox.base_cum_hazard)))
    dca = compute_survival_dca(times, events, pred_risk, horizon=24.0)
    print(render_kaplan_meier(km0, km1))
    print(f"Log-Rank chi2={lr.chi2_stat:.2f}, p={lr.p_value:.4g}")
    print(f"Median PFS: Arm0={km0.median_survival}, Arm1={km1.median_survival}; RMST=({km0.rmst:.1f}, {km1.rmst:.1f})")
    print(f"Cox PH C-index={cox.concordance_index:.4f}, LRT p={cox.lrt_p_value:.4g}")
    for fn, hr, p in zip(cox.feature_names, cox.hazard_ratio, cox.p_values):
        print(f"  {fn:<14} HR={hr:6.3f}  p={p:.4g}")
    print(f"Competing Risks final CIF1={cif.cif_event1[-1]:.3f}, CIF2={cif.cif_event2[-1]:.3f}")
    print(f"DCA net benefit @ p_t=0.30: model={dca.net_benefit_model[5]:.3f}")
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    rep = run_end_to_end_pipeline(seed=args.seed, quick=args.quick)
    print("=== SOMATRIX END-TO-END ONCOLOGY GENOMICS REPORT ===")
    print(render_copy_number_track(
        rep.purity_ploidy.segments, rep.purity_ploidy.purity,
        rep.purity_ploidy.ploidy, rep.purity_ploidy.wgd_detected
    ))
    print(render_clone_tree(rep.clone_tree, rep.tree_evolution))
    print(render_rainfall_plot(rep.kataegis))
    print(render_fragment_distribution(rep.fragmentomics))
    print(render_evolution_trajectory(rep.regimens["adaptive"]))
    print(render_kaplan_meier(rep.km_arm0, rep.km_arm1))
    print(render_sobol_tornado(rep.sobol))
    _write_json(args.output_json, rep.to_summary_dict())
    return 0


def _cmd_biomarkers(args: argparse.Namespace) -> int:
    patient = simulate_patient_tumor(seed=args.seed, n_mutations=240, wgd=args.wgd)
    segs = segment_joint_logr_baf(
        patient.probe_chrom, patient.probe_pos, patient.probe_logr, patient.probe_baf
    )
    pp = estimate_purity_ploidy(segs)
    scars = compute_genomic_scars(pp.segments, baseline_ploidy=pp.ploidy)
    loci, norm_d = simulate_msi_loci(n_loci=18, msi_high=args.msi_high, seed=args.seed)
    msi = score_msi_loci(loci, norm_d)
    hrd = compute_hrdetect_score(sbs3_fraction=0.28, id6_microhomology_fraction=0.22, scars=scars)
    tmb = compute_panel_tmb_ci(n_mutations=22, panel_mb=1.5)
    pde = solve_spatial_oxygen_drug_pde(grid_size=25)
    samp = simulate_spatial_sampling_bias(n_cells=260, n_biopsies=8, seed=args.seed)
    print(f"MSI Status: {msi.status} (unstable_frac={msi.unstable_fraction:.2f}, mean_JS={msi.mean_js_divergence:.3f})")
    print(f"HRDetect: prob={hrd.probability:.3f}, positive={hrd.hrd_positive}, HRD_sum={scars.hrd_sum}")
    print(f"Panel TMB: {tmb.tmb_per_mb:.2f}/Mb (95% Garwood CI [{tmb.ci_low:.2f}, {tmb.ci_high:.2f}])")
    print(
        f"Spatial PDE: prolif={pde.proliferative_fraction:.2f}, hypoxic={pde.hypoxic_fraction:.2f}, "
        f"necrotic={pde.necrotic_fraction:.2f}, mean_drug={pde.mean_drug_penetration:.2f}"
    )
    print(
        f"Biopsy Bias: illusion={samp.illusion_of_clonality_rate:.2f}, "
        f"MoranI={samp.morans_i:.3f}, Mantel_r={samp.mantel_r:.3f} (p={samp.mantel_p:.3g})"
    )
    return 0


def _cmd_trial(args: argparse.Namespace) -> int:
    req_ev = schoenfeld_required_events(hazard_ratio=args.hr, power=0.85)
    bnd = obrien_fleming_boundaries((0.33, 0.67, 1.0), method="obf")
    simon = simon_two_stage_design(p0=0.20, p1=0.40, mode="optimal")
    vt = simulate_virtual_trial(n_patients=args.n_patients, true_hr=args.hr, seed=args.seed)
    checks = run_invariant_audit(seed=args.seed)
    print(f"Schoenfeld required events (HR={args.hr:.2f}, 85% power): {req_ev}")
    print(f"OBF Z-boundaries: {[round(float(z), 3) for z in bnd.z_boundaries]}")
    print(
        f"Simon Optimal (p0=0.20, p1=0.40): stage1={simon.r1}/{simon.n1}, "
        f"total={simon.r_total}/{simon.n_total}, EN0={simon.en_h0:.1f}, power={simon.power:.3f}"
    )
    print(
        f"Virtual Trial (N={vt.n_patients}): HR={vt.hazard_ratio_est:.3f} "
        f"[{vt.hr_ci_low:.3f}, {vt.hr_ci_high:.3f}], p={vt.log_rank_p:.4g}, dRMST={vt.rmst_diff_months:.2f}mo"
    )
    print("Invariant Audit:")
    for chk in checks:
        tag = "PASS" if chk.passed else "FAIL"
        print(f"  [{tag}] {chk.name}: residual={chk.residual:.3e} ({chk.detail})")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Construct top-level Somatrix CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="somatrix",
        description=(
            "Somatic cancer genomics, mutational signatures, tumor phylogeny, "
            "ctDNA fragmentomics, and therapy evolution."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_sim = sub.add_parser("simulate", help="Simulate multi-region tumor genomics dataset")
    p_sim.add_argument("--patient-id", default="PAT_001")
    p_sim.add_argument("--seed", type=int, default=42)
    p_sim.add_argument("--n-regions", type=int, default=3)
    p_sim.add_argument("--n-mutations", type=int, default=220)
    p_sim.add_argument("--wgd", action="store_true")
    p_sim.add_argument("--tumor-fraction", type=float, default=0.14)
    p_sim.add_argument("--vcf-out", default=None)
    p_sim.set_defaults(func=_cmd_simulate)

    p_sig = sub.add_parser("signatures", help="De novo NMF signatures, NNLS refit, and kataegis")
    p_sig.add_argument("--seed", type=int, default=42)
    p_sig.add_argument("--n-samples", type=int, default=16)
    p_sig.set_defaults(func=_cmd_signatures)

    p_phy = sub.add_parser("phylogeny", help="Copy-number purity/ploidy, dN/dS, DPMM, and clone tree")
    p_phy.add_argument("--seed", type=int, default=42)
    p_phy.add_argument("--n-regions", type=int, default=3)
    p_phy.add_argument("--wgd", action="store_true")
    p_phy.set_defaults(func=_cmd_phylogeny)

    p_ct = sub.add_parser("ctdna", help="cfDNA fragmentomics, MRD calling, LoD95, and shedding PK")
    p_ct.add_argument("--seed", type=int, default=42)
    p_ct.add_argument("--tumor-fraction", type=float, default=0.14)
    p_ct.set_defaults(func=_cmd_ctdna)

    p_ev = sub.add_parser("evolve", help="Adaptive therapy ODE/SSA, NSGA-II, calibration, and Sobol UQ")
    p_ev.add_argument("--seed", type=int, default=42)
    p_ev.add_argument("--days", type=float, default=300.0)
    p_ev.set_defaults(func=_cmd_evolve)

    p_co = sub.add_parser("cohort", help="Kaplan-Meier, Log-Rank, Cox PH, competing risks, and DCA")
    p_co.add_argument("--seed", type=int, default=42)
    p_co.add_argument("--n-patients", type=int, default=220)
    p_co.set_defaults(func=_cmd_cohort)

    p_de = sub.add_parser("demo", help="Run full integrated end-to-end Somatrix demonstration")
    p_de.add_argument("--seed", type=int, default=42)
    p_de.add_argument("--quick", action="store_true")
    p_de.add_argument("--output-json", default=None)
    p_de.set_defaults(func=_cmd_demo)

    p_bm = sub.add_parser("biomarkers", help="MSI slippage, HRDetect, TMB CI, and spatial PDE/bias")
    p_bm.add_argument("--seed", type=int, default=42)
    p_bm.add_argument("--wgd", action="store_true")
    p_bm.add_argument("--msi-high", action="store_true")
    p_bm.set_defaults(func=_cmd_biomarkers)

    p_tr = sub.add_parser("trial", help="Schoenfeld power, Simon two-stage, virtual trial, and audit")
    p_tr.add_argument("--seed", type=int, default=42)
    p_tr.add_argument("--hr", type=float, default=0.65)
    p_tr.add_argument("--n-patients", type=int, default=240)
    p_tr.set_defaults(func=_cmd_trial)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning POSIX exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
