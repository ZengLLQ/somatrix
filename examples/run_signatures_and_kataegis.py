"""Example 1: De novo SBS96/DBS78/ID83 signatures, rank selection, and kataegis."""

from __future__ import annotations

from somatrix.catalog import (
    load_reference_dbs_signatures,
    load_reference_id_signatures,
    load_reference_sbs_signatures,
)
from somatrix.signatures import (
    attribute_mutation_signatures,
    build_sbs96_matrix,
    detect_kataegis_foci,
    extract_signatures_nmf,
    match_signatures_to_catalog,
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
from somatrix.visualize import (
    render_exposure_bars,
    render_rainfall_plot,
    render_signature_spectrum,
)


def main() -> None:
    sbs_ref = load_reference_sbs_signatures()
    counts, _true_exp, active = simulate_signature_count_matrix(
        active_signatures=("SBS1", "SBS2", "SBS3", "SBS5"),
        n_samples=16,
        mean_mutations=500,
        seed=11,
    )
    rank_sel = select_signature_rank(counts, ranks=(2, 3, 4, 5), n_bootstrap=4, seed=11)
    print(f"Active signatures: {active}")
    print(f"Rank selection: recommended K={rank_sel.recommended_rank}")
    for k, cp, bic in zip(rank_sel.ranks, rank_sel.cophenetic_scores, rank_sel.bic_scores):
        print(f"  K={k}: cophenetic={cp:.3f}, Poisson_BIC={bic:.1f}")

    nmf = extract_signatures_nmf(counts, rank=4, objective="kl", n_restarts=3, seed=11)
    matches = match_signatures_to_catalog(nmf.w_basis, sbs_ref)
    print(f"De novo NMF RSS explained={nmf.rss_explained:.4f}")
    for comp, sig, cos_s in matches:
        print(f"  Component {comp} matched {sig:<6} (cosine={cos_s:.4f})")

    # DBS78 & ID83 refit check.
    dbs_c, id_c, _dbs_ch, _id_ch = simulate_dbs_id_counts(n_samples=6, seed=11)
    dbs_fit = refit_signatures_nnls(dbs_c, load_reference_dbs_signatures(), n_bootstrap=0)
    id_fit = refit_signatures_nnls(id_c, load_reference_id_signatures(), n_bootstrap=0)
    print(f"DBS78 mean cosine={dbs_fit.mean_cosine:.3f}, ID83 mean cosine={id_fit.mean_cosine:.3f}")

    # Single-patient signature shift & APOBEC kataegis storm detection.
    pat = simulate_patient_tumor(seed=11, n_mutations=280, add_kataegis=True)
    p_mat, _ = build_sbs96_matrix({pat.patient_id: pat.mutations})
    sub_cat = {k: sbs_ref[k] for k in ("SBS1", "SBS2", "SBS3", "SBS5", "SBS13", "SBS17b", "SBS18")}
    em_exp = refit_signatures_kl_em(p_mat[0], sub_cat)
    attrs = attribute_mutation_signatures(pat.mutations, em_exp, sub_cat)
    shift = summarize_signature_shift(pat.mutations, attrs, early_clone="C0")
    print(render_signature_spectrum(p_mat[0], title="PATIENT SBS96 SPECTRUM"))
    print(render_exposure_bars(shift["trunk"], title="TRUNK (C0) SIGNATURE POSTERIOR"))
    print(render_exposure_bars(shift["subclonal"], title="SUBCLONAL SIGNATURE POSTERIOR"))

    kata = detect_kataegis_foci(pat.mutations)
    print(render_rainfall_plot(kata))
    for f in kata.foci:
        print(
            f"  Focus {f.chrom}:{f.start}-{f.end} (n={f.n_mutations}, mean_IMD={f.mean_imd_bp:.0f}bp, "
            f"TCW={f.apobec_tcw_fraction:.2f}, Fisher_p={f.fisher_p_value:.3g})"
        )


if __name__ == "__main__":
    main()
