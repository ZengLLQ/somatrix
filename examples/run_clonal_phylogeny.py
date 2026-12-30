"""Example 2: Multi-region copy number, WGD, dN/dS, DPMM CCF, and clone phylogeny."""

from __future__ import annotations

from somatrix.copynumber import (
    compute_genomic_scars,
    compute_math_score,
    estimate_copy_number_timing,
    estimate_purity_ploidy,
    segment_joint_logr_baf,
)
from somatrix.phylogeny import (
    annotate_tree_evolution,
    check_infinite_sites_rules,
    clone_tree_distance,
    reconstruct_clone_trees,
)
from somatrix.simulator import simulate_patient_tumor
from somatrix.spatial_niche import simulate_spatial_sampling_bias, solve_spatial_oxygen_drug_pde
from somatrix.subclones import (
    cluster_subclones_dpmm,
    compute_ccf_posterior,
    compute_dndscv_selection,
)
from somatrix.visualize import render_clone_tree, render_copy_number_track


def main() -> None:
    pat = simulate_patient_tumor(seed=19, n_regions=3, n_mutations=250, purity=0.74, wgd=True)
    segs = segment_joint_logr_baf(
        pat.probe_chrom, pat.probe_pos, pat.probe_logr, pat.probe_baf
    )
    pp = estimate_purity_ploidy(segs)
    scars = compute_genomic_scars(pp.segments, baseline_ploidy=pp.ploidy)
    math_sc = compute_math_score(pat.mutations, pat.samples[0].sample_id)
    timing = estimate_copy_number_timing(
        pat.mutations, pat.samples[0].sample_id, purity=pp.purity, cn_major=3, cn_minor=1
    )

    print(render_copy_number_track(pp.segments, pp.purity, pp.ploidy, pp.wgd_detected))
    print(
        f"True purity={pat.true_purity:.3f} vs est={pp.purity:.3f} | "
        f"True WGD={pat.true_wgd} vs est={pp.wgd_detected}"
    )
    print(f"HRD scars: LOH={scars.loh_count}, TAI={scars.tai_count}, LST={scars.lst_count}, sum={scars.hrd_sum}")
    print(
        f"Chromothripsis={scars.chromothripsis_score:.3f}, "
        f"FGA={scars.fraction_genome_altered:.2f}, MATH={math_sc:.1f}"
    )
    print(f"Gain (3,1) timing tau={timing.tau_mle:.2f} (95% CI [{timing.ci_low:.2f}, {timing.ci_high:.2f}])")

    dnds = compute_dndscv_selection(pat.mutations)
    print(f"dN/dS evaluated {len(dnds)} genes; top={dnds[0].gene if dnds else 'none'}")

    s_ids = [s.sample_id for s in pat.samples]
    pur_map = {s.sample_id: pp.purity for s in pat.samples}
    sample_ccf = compute_ccf_posterior(pat.mutations[0], s_ids, pur_map)
    print(f"Sample mutation {sample_ccf.mut_id} MAP CCF={sample_ccf.map_ccf}")

    sub = cluster_subclones_dpmm(pat.mutations, s_ids, pur_map, n_iter=65, burn_in=25, seed=19)
    diag = check_infinite_sites_rules(sub.cluster_ids, s_ids, sub.cluster_ccf)
    trees = reconstruct_clone_trees(sub)
    best = trees[0]
    evo = annotate_tree_evolution(best, sub, pat.mutations)
    dist = clone_tree_distance(best.parent_map, pat.true_parent_map)
    print(
        f"DPMM alpha={sub.alpha_mean:.2f}, clusters={sub.cluster_ids}, "
        f"crossing={len(diag.crossing_pairs)}, dist_to_truth={dist}"
    )
    print(render_clone_tree(best, evo))

    pde = solve_spatial_oxygen_drug_pde(grid_size=27)
    bias = simulate_spatial_sampling_bias(n_cells=280, n_biopsies=8, seed=19)
    print(
        f"Spatial tumor: prolif={pde.proliferative_fraction:.2f}, hypoxic={pde.hypoxic_fraction:.2f}, "
        f"necrotic={pde.necrotic_fraction:.2f} | illusion_rate={bias.illusion_of_clonality_rate:.2f}, "
        f"Mantel_r={bias.mantel_r:.3f}"
    )


if __name__ == "__main__":
    main()
