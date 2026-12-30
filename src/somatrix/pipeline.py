"""Integrated end-to-end Somatrix oncology genomics & simulation pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from somatrix.catalog import load_reference_sbs_signatures
from somatrix.copynumber import (
    GenomicScarReport,
    PurityPloidyResult,
    compute_genomic_scars,
    compute_math_score,
    estimate_copy_number_timing,
    estimate_purity_ploidy,
    segment_joint_logr_baf,
)
from somatrix.ctdna import (
    CtDNAPKResult,
    FragmentomicsProfile,
    MRDCallResult,
    analyze_fragmentomics,
    compute_mrd_lod95,
    evaluate_mrd_calling,
    simulate_ctdna_pk,
)
from somatrix.evolution import (
    SSARescueResult,
    TherapySimulationResult,
    compare_therapy_regimens,
    simulate_resistance_ssa,
)
from somatrix.phylogeny import (
    CloneTreeCandidate,
    TreeEvolutionSummary,
    annotate_tree_evolution,
    clone_tree_distance,
    reconstruct_clone_trees,
)
from somatrix.signatures import (
    KataegisReport,
    NMFResult,
    SignatureRefitResult,
    attribute_mutation_signatures,
    build_sbs96_matrix,
    detect_kataegis_foci,
    extract_signatures_nmf,
    match_signatures_to_catalog,
    refit_signatures_nnls,
)
from somatrix.simulator import (
    SimulatedPatientData,
    simulate_clinical_cohort,
    simulate_patient_tumor,
    simulate_signature_count_matrix,
)
from somatrix.subclones import (
    DnDsGeneResult,
    SubcloneClusterResult,
    cluster_subclones_dpmm,
    compute_dndscv_selection,
)
from somatrix.survival import (
    CompetingRisksCIF,
    CoxPHResult,
    KaplanMeierResult,
    LogRankResult,
    cohort_design_matrix,
    compute_cumulative_incidence,
    fit_cox_ph,
    kaplan_meier,
    log_rank_test,
)
from somatrix.uncertainty import SobolResult, default_therapy_sobol_model, sobol_sensitivity_analysis


@dataclass
class SomatrixReport:
    """Unified scientific report spanning every Somatrix subsystem."""

    patient_data: SimulatedPatientData
    purity_ploidy: PurityPloidyResult
    scars: GenomicScarReport
    math_score: float
    cn_timing_tau: float
    nmf_result: NMFResult
    nmf_matches: list[tuple[int, str, float]]
    refit_result: SignatureRefitResult
    kataegis: KataegisReport
    dnds_top: list[DnDsGeneResult]
    subclones: SubcloneClusterResult
    clone_tree: CloneTreeCandidate
    tree_distance_to_truth: int
    tree_evolution: TreeEvolutionSummary
    fragmentomics: FragmentomicsProfile
    mrd_call: MRDCallResult
    mrd_lod95_duplex: float
    ctdna_pk: CtDNAPKResult
    regimens: dict[str, TherapySimulationResult]
    ssa_rescue: SSARescueResult
    km_arm0: KaplanMeierResult
    km_arm1: KaplanMeierResult
    log_rank: LogRankResult
    cox_ph: CoxPHResult
    competing_risks: CompetingRisksCIF
    sobol: SobolResult

    def to_summary_dict(self) -> dict[str, Any]:
        """Serialize scalar metrics cleanly for JSON telemetry export."""
        return {
            "patient_id": self.patient_data.patient_id,
            "true_purity": self.patient_data.true_purity,
            "est_purity": round(self.purity_ploidy.purity, 4),
            "true_ploidy": round(self.patient_data.true_ploidy, 4),
            "est_ploidy": round(self.purity_ploidy.ploidy, 4),
            "wgd_detected": self.purity_ploidy.wgd_detected,
            "hrd_sum": self.scars.hrd_sum,
            "chromothripsis_score": round(self.scars.chromothripsis_score, 4),
            "math_score": round(self.math_score, 3),
            "cn_timing_tau": round(self.cn_timing_tau, 4),
            "nmf_rss_explained": round(self.nmf_result.rss_explained, 4),
            "refit_mean_cosine": round(self.refit_result.mean_cosine, 4),
            "kataegis_foci_count": len(self.kataegis.foci),
            "apobec_enrichment": round(self.kataegis.apobec_enrichment, 3),
            "tmb_per_mb": round(self.kataegis.global_tmb_per_mb, 3),
            "n_subclones": len(self.subclones.cluster_ids),
            "clone_tree_newick": self.clone_tree.newick,
            "tree_distance_to_truth": self.tree_distance_to_truth,
            "cfdna_est_tf": round(self.fragmentomics.estimated_tumor_fraction, 4),
            "cfdna_true_tf": self.patient_data.fragments.true_tumor_fraction,
            "cfdna_s2l_ratio": round(self.fragmentomics.short_to_long_ratio, 4),
            "cfdna_mds": round(self.fragmentomics.motif_diversity_score, 4),
            "mrd_detected": self.mrd_call.detected,
            "mrd_lod95_duplex": round(self.mrd_lod95_duplex, 6),
            "ctdna_lead_time_days": round(self.ctdna_pk.lead_time_days, 2),
            "regimen_ttp_days": {k: round(v.time_to_progression, 2) for k, v in self.regimens.items()},
            "regimen_dose": {k: round(v.cumulative_dose, 2) for k, v in self.regimens.items()},
            "ssa_escape_prob": round(self.ssa_rescue.escape_probability, 4),
            "log_rank_p": float(self.log_rank.p_value),
            "cox_c_index": round(self.cox_ph.concordance_index, 4),
            "sobol_top_param": self.sobol.param_names[int(np.argmax(self.sobol.st))],
            "dnds_top": [asdict(g) for g in self.dnds_top[:5]],
        }


def run_end_to_end_pipeline(seed: int = 42, quick: bool = False) -> SomatrixReport:
    """Execute the complete integrated Somatrix scientific workflow."""
    n_muts = 180 if quick else 260
    n_boot = 25 if quick else 60
    n_dpmm = 45 if quick else 80
    n_sobol = 8 if quick else 16
    n_ssa = 40 if quick else 80
    n_patients = 140 if quick else 240

    patient = simulate_patient_tumor(seed=seed, n_regions=3, n_mutations=n_muts, wgd=False)
    segs = segment_joint_logr_baf(
        patient.probe_chrom, patient.probe_pos, patient.probe_logr, patient.probe_baf
    )
    pp = estimate_purity_ploidy(segs)
    scars = compute_genomic_scars(pp.segments, baseline_ploidy=pp.ploidy)
    math_sc = compute_math_score(patient.mutations, patient.samples[0].sample_id)
    timing = estimate_copy_number_timing(
        patient.mutations, patient.samples[0].sample_id, purity=pp.purity, cn_major=2, cn_minor=1
    )

    # Mutational signatures across synthetic cohort + patient spectrum.
    ref_cat = load_reference_sbs_signatures()
    sig_counts, _, _ = simulate_signature_count_matrix(
        active_signatures=("SBS1", "SBS2", "SBS3", "SBS5"),
        n_samples=14,
        mean_mutations=420,
        seed=seed,
    )
    nmf = extract_signatures_nmf(sig_counts, rank=4, objective="kl", n_restarts=2, max_iter=280, seed=seed)
    matches = match_signatures_to_catalog(nmf.w_basis, ref_cat)
    sub_cat = {k: ref_cat[k] for k in ("SBS1", "SBS2", "SBS3", "SBS5", "SBS13", "SBS17b", "SBS18")}
    patient_mat, _ = build_sbs96_matrix({patient.patient_id: patient.mutations})
    refit = refit_signatures_nnls(patient_mat, sub_cat, n_bootstrap=n_boot, seed=seed)
    patient_exp = {n: float(val) for n, val in zip(refit.signature_names, refit.exposures[0])}
    attributions = attribute_mutation_signatures(patient.mutations, patient_exp, sub_cat)
    kata = detect_kataegis_foci(patient.mutations)

    # Subclones, dN/dS, and exact tumor clonal phylogeny.
    dnds = compute_dndscv_selection(patient.mutations)
    s_ids = [s.sample_id for s in patient.samples]
    pur_map = {s.sample_id: pp.purity for s in patient.samples}
    subclones = cluster_subclones_dpmm(
        patient.mutations, s_ids, pur_map, n_iter=n_dpmm, burn_in=n_dpmm // 3, seed=seed
    )
    trees = reconstruct_clone_trees(subclones)
    best_tree = trees[0]
    t_dist = clone_tree_distance(best_tree.parent_map, patient.true_parent_map)
    t_evo = annotate_tree_evolution(best_tree, subclones, patient.mutations, attributions)

    # ctDNA fragmentomics, MRD, and shedding PK.
    frag = analyze_fragmentomics(patient.fragments)
    rng = np.random.default_rng(seed + 5)
    mrd_depths = np.full(32, 4000, dtype=np.int64)
    mrd_alts = rng.binomial(mrd_depths, 0.0012 + 0.0001)
    mrd = evaluate_mrd_calling(mrd_alts, mrd_depths, error_rate=1e-4)
    lod95 = compute_mrd_lod95(n_mutations=32, depth_per_locus=4000, error_rate=1e-4)
    pk = simulate_ctdna_pk()

    # Therapy ecology ODE/SSA and adaptive dosing comparison.
    regs = compare_therapy_regimens(days=260.0 if quick else 320.0)
    ssa = simulate_resistance_ssa(n_trajectories=n_ssa, seed=seed)

    # Survival cohort and Sobol global sensitivity.
    cohort = simulate_clinical_cohort(n_patients=n_patients, seed=seed)
    times, events, arms, x_mat, f_names = cohort_design_matrix(cohort.records)
    ev_types = np.array([r.event_type for r in cohort.records], dtype=np.int64)
    km0 = kaplan_meier(times[arms == 0], events[arms == 0])
    km1 = kaplan_meier(times[arms == 1], events[arms == 1])
    lr = log_rank_test(times, events, arms)
    cox = fit_cox_ph(times, events, x_mat, feature_names=f_names, tie_method="efron")
    cif = compute_cumulative_incidence(times, ev_types)

    s_fn, s_names, s_bounds = default_therapy_sobol_model(days=240.0 if quick else 300.0)
    sobol = sobol_sensitivity_analysis(s_fn, s_names, s_bounds, n_base=n_sobol, n_bootstrap=30, seed=seed)

    return SomatrixReport(
        patient_data=patient,
        purity_ploidy=pp,
        scars=scars,
        math_score=math_sc,
        cn_timing_tau=timing.tau_mle,
        nmf_result=nmf,
        nmf_matches=matches,
        refit_result=refit,
        kataegis=kata,
        dnds_top=dnds[:10],
        subclones=subclones,
        clone_tree=best_tree,
        tree_distance_to_truth=t_dist,
        tree_evolution=t_evo,
        fragmentomics=frag,
        mrd_call=mrd,
        mrd_lod95_duplex=lod95,
        ctdna_pk=pk,
        regimens=regs,
        ssa_rescue=ssa,
        km_arm0=km0,
        km_arm1=km1,
        log_rank=lr,
        cox_ph=cox,
        competing_risks=cif,
        sobol=sobol,
    )
