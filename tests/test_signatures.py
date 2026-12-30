"""Tests for NMF signature extraction, rank selection, refitting, and kataegis."""

from __future__ import annotations

import numpy as np

from somatrix.catalog import (
    load_reference_dbs_signatures,
    load_reference_id_signatures,
    load_reference_sbs_signatures,
    signature_cosine_similarity,
)
from somatrix.signatures import (
    attribute_mutation_signatures,
    build_sbs96_matrix,
    compute_cophenetic_correlation,
    detect_kataegis_foci,
    extract_signatures_nmf,
    match_signatures_to_catalog,
    normalize_by_trinuc_opportunity,
    refit_signatures_kl_em,
    refit_signatures_nnls,
    select_signature_rank,
    summarize_signature_shift,
)
from somatrix.simulator import (
    simulate_dbs_id_counts,
    simulate_patient_tumor,
    simulate_signature_count_matrix,
)


def test_nmf_kl_and_frobenius_recovery() -> None:
    counts, _true_exp, active = simulate_signature_count_matrix(
        active_signatures=("SBS1", "SBS2", "SBS4", "SBS17b"),
        n_samples=20,
        mean_mutations=550,
        seed=9,
    )
    ref = load_reference_sbs_signatures()
    nmf_kl = extract_signatures_nmf(counts, rank=4, objective="kl", n_restarts=3, seed=9)
    assert nmf_kl.w_basis.shape == (96, 4)
    assert np.allclose(np.sum(nmf_kl.w_basis, axis=0), 1.0, atol=1e-6)
    assert nmf_kl.rss_explained > 0.90
    matches = match_signatures_to_catalog(nmf_kl.w_basis, ref)
    matched_names = {name for _i, name, _s in matches}
    mean_cos = float(np.mean([s for _i, _n, s in matches]))
    assert mean_cos > 0.80
    assert len(matched_names & set(active)) >= 3

    nmf_frob = extract_signatures_nmf(counts, rank=4, objective="frobenius", n_restarts=2, seed=9)
    assert nmf_frob.rss_explained > 0.88


def test_cophenetic_and_rank_selection() -> None:
    cons = np.array([
        [1.0, 0.95, 0.05, 0.05],
        [0.95, 1.0, 0.05, 0.05],
        [0.05, 0.05, 1.0, 0.95],
        [0.05, 0.05, 0.95, 1.0],
    ])
    assert compute_cophenetic_correlation(cons) > 0.95
    counts, _, _ = simulate_signature_count_matrix(
        active_signatures=("SBS1", "SBS2", "SBS17b"),
        n_samples=12,
        mean_mutations=450,
        seed=15,
    )
    sel = select_signature_rank(counts, ranks=(2, 3, 4), n_bootstrap=3, max_iter=150, seed=15)
    assert sel.recommended_rank in (2, 3, 4)
    assert len(sel.bic_scores) == 3


def test_nnls_and_kl_em_refit_and_opportunity_norm() -> None:
    ref = load_reference_sbs_signatures()
    sub = {k: ref[k] for k in ("SBS1", "SBS2", "SBS5", "SBS17b")}
    counts, true_exp, _ = simulate_signature_count_matrix(
        active_signatures=("SBS1", "SBS2", "SBS5", "SBS17b"),
        n_samples=6,
        mean_mutations=600,
        seed=21,
    )
    fit = refit_signatures_nnls(counts, sub, n_bootstrap=25, seed=21)
    assert fit.mean_cosine > 0.95
    assert np.all(fit.ci_low <= fit.ci_high + 1e-9)

    em = refit_signatures_kl_em(counts[0], sub)
    recon = sum(em[k] * sub[k] for k in sub)
    assert signature_cosine_similarity(counts[0], recon) > 0.95

    opp = np.linspace(0.6, 1.4, 96)
    normed = normalize_by_trinuc_opportunity(counts, opp, preserve_total=True)
    assert np.allclose(np.sum(normed, axis=1), np.sum(counts, axis=1), atol=1e-6)


def test_dbs_id_refits() -> None:
    dbs_c, id_c, _, _ = simulate_dbs_id_counts(n_samples=5, seed=4)
    dbs_fit = refit_signatures_nnls(dbs_c, load_reference_dbs_signatures(), n_bootstrap=0)
    id_fit = refit_signatures_nnls(id_c, load_reference_id_signatures(), n_bootstrap=0)
    assert dbs_fit.mean_cosine > 0.80
    assert id_fit.mean_cosine > 0.85


def test_kataegis_detection_and_signature_shift() -> None:
    pat = simulate_patient_tumor(seed=11, n_mutations=250, add_kataegis=True)
    report = detect_kataegis_foci(pat.mutations)
    assert len(report.foci) >= 1
    kat = report.foci[0]
    assert kat.chrom == "chr8"
    assert kat.apobec_tcw_fraction >= 0.80
    assert kat.fisher_p_value < 0.01
    assert report.apobec_enrichment > 1.2

    ref = load_reference_sbs_signatures()
    sub = {k: ref[k] for k in ("SBS1", "SBS2", "SBS3", "SBS5", "SBS13", "SBS17b", "SBS18")}
    p_mat, _ = build_sbs96_matrix({pat.patient_id: pat.mutations})
    em = refit_signatures_kl_em(p_mat[0], sub)
    attrs = attribute_mutation_signatures(pat.mutations, em, sub)
    assert len(attrs) > 100
    shift = summarize_signature_shift(pat.mutations, attrs, early_clone="C0")
    assert abs(sum(shift["trunk"].values()) - 1.0) < 1e-6
    assert abs(sum(shift["subclonal"].values()) - 1.0) < 1e-6
