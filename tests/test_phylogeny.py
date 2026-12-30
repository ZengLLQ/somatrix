"""Tests for dN/dS selection, CCF posteriors, DPMM clustering, and tumor phylogeny."""

from __future__ import annotations

import numpy as np

from somatrix.phylogeny import (
    annotate_tree_evolution,
    build_ancestry_matrix,
    check_infinite_sites_rules,
    clone_tree_distance,
    reconstruct_clone_trees,
    solve_clone_usage_qp,
    tree_to_newick,
)
from somatrix.simulator import simulate_patient_tumor
from somatrix.subclones import (
    benjamini_hochberg,
    cluster_subclones_dpmm,
    cluster_subclones_em,
    compute_ccf_posterior,
    compute_dndscv_selection,
)


def test_benjamini_hochberg_monotonic_and_bounded() -> None:
    p = [0.001, 0.02, 0.04, 0.50, 0.90]
    q = benjamini_hochberg(p)
    assert np.all((q >= 0.0) & (q <= 1.0))
    assert np.all(q >= np.array(p) - 1e-12)


def test_dndscv_and_ccf_posterior() -> None:
    pat = simulate_patient_tumor(seed=14, n_regions=3, n_mutations=240)
    dnds = compute_dndscv_selection(pat.mutations, min_total_muts=2)
    assert len(dnds) >= 5
    for g in dnds:
        assert 0.0 <= g.q_value <= 1.0
        assert g.lrt_stat >= 0.0

    s_ids = [s.sample_id for s in pat.samples]
    pur_map = {s.sample_id: pat.true_purity for s in pat.samples}
    trunk_mut = next(m for m in pat.mutations if m.true_clone == "C0")
    post = compute_ccf_posterior(trunk_mut, s_ids, pur_map, use_true_multiplicity=True)
    for sid in s_ids:
        assert abs(float(np.sum(post.posterior_by_sample[sid])) - 1.0) < 1e-6
        assert post.mean_ccf[sid] > 0.60


def test_em_and_dpmm_subclone_clustering() -> None:
    pat = simulate_patient_tumor(seed=18, n_regions=3, n_mutations=220)
    s_ids = [s.sample_id for s in pat.samples]
    pur_map = {s.sample_id: pat.true_purity for s in pat.samples}
    em_res = cluster_subclones_em(pat.mutations, s_ids, pur_map, k_range=(3, 4), seed=18)
    assert 2 <= len(em_res.cluster_ids) <= 5
    assert em_res.cluster_ids[0] == "C0"

    dpmm = cluster_subclones_dpmm(
        pat.mutations, s_ids, pur_map, n_iter=55, burn_in=20, seed=18
    )
    assert len(dpmm.cluster_ids) >= 2
    assert dpmm.cluster_ccf_draws.shape[1] == len(dpmm.cluster_ids)
    assert 0.05 < dpmm.alpha_mean < 4.5
    assert sum(dpmm.cluster_sizes.values()) == len(pat.mutations)


def test_ancestry_qp_and_tree_reconstruction_invariants() -> None:
    true_parent = {"C0": None, "C1": "C0", "C2": "C0", "C3": "C1"}
    c_ids = ["C0", "C1", "C2", "C3"]
    b_mat = build_ancestry_matrix(c_ids, true_parent)
    u_true = np.array([
        [0.12, 0.12],
        [0.28, 0.21],
        [0.26, 0.56],
        [0.34, 0.11],
    ])
    f_obs = b_mat @ u_true
    u_fit, f_fit, sse = solve_clone_usage_qp(b_mat, f_obs)
    assert sse < 1e-8
    assert np.all(u_fit >= -1e-9)
    assert np.allclose(np.sum(u_fit, axis=0), 1.0, atol=1e-6)
    assert np.allclose(f_fit, f_obs, atol=1e-4)
    assert tree_to_newick(true_parent) == "((C3)C1,C2)C0;"
    assert clone_tree_distance(true_parent, true_parent) == 0
    alt_parent = {"C0": None, "C1": "C0", "C2": "C1", "C3": "C1"}
    assert clone_tree_distance(true_parent, alt_parent) == 2


def test_end_to_end_phylogeny_and_annotation() -> None:
    pat = simulate_patient_tumor(seed=22, n_regions=3, n_mutations=240)
    s_ids = [s.sample_id for s in pat.samples]
    pur_map = {s.sample_id: pat.true_purity for s in pat.samples}
    sub = cluster_subclones_dpmm(pat.mutations, s_ids, pur_map, n_iter=55, burn_in=20, seed=22)
    diag = check_infinite_sites_rules(sub.cluster_ids, s_ids, sub.cluster_ccf)
    assert len(diag.valid_parent_edges) >= 1
    trees = reconstruct_clone_trees(sub)
    assert len(trees) >= 1
    best = trees[0]
    assert np.allclose(np.sum(best.usage_matrix, axis=0), 1.0, atol=1e-6)
    assert best.newick.endswith(";")
    evo = annotate_tree_evolution(best, sub, pat.mutations)
    assert 0.0 <= evo.branching_index <= 1.0
    for sid in s_ids:
        assert evo.shannon_diversity[sid] >= 0.0
        assert 0.0 <= evo.simpson_diversity[sid] <= 1.0
