"""Tests for TV-ADMM segmentation, purity/ploidy MLE, WGD, scars, and CN timing."""

from __future__ import annotations

import numpy as np

from somatrix.catalog import CopyNumberSegment
from somatrix.copynumber import (
    classify_wgd_status,
    compute_genomic_scars,
    compute_math_score,
    estimate_copy_number_timing,
    estimate_purity_ploidy,
    segment_joint_logr_baf,
    tv1d_denoise_admm,
)
from somatrix.simulator import expected_logr_baf, simulate_patient_tumor


def test_expected_logr_baf_identities() -> None:
    lr, bf = expected_logr_baf(1, 1, purity=0.8, ploidy=2.0)
    assert abs(float(lr)) < 1e-9
    assert abs(float(bf) - 0.5) < 1e-9
    lr_loh, bf_loh = expected_logr_baf(1, 0, purity=0.7, ploidy=2.0)
    assert float(lr_loh) < -0.3
    assert float(bf_loh) > 0.70


def test_tv1d_denoise_reduces_noise_and_preserves_step() -> None:
    rng = np.random.default_rng(5)
    clean = np.concatenate([np.zeros(40), np.ones(40)])
    noisy = clean + rng.normal(0.0, 0.12, size=80)
    denoised = tv1d_denoise_admm(noisy, lam=0.8)
    assert float(np.mean((denoised - clean) ** 2)) < float(np.mean((noisy - clean) ** 2))
    assert float(np.mean(denoised[45:])) - float(np.mean(denoised[:35])) > 0.85


def test_purity_ploidy_recovery_diploid_and_wgd() -> None:
    for wgd_flag, pur in ((False, 0.72), (True, 0.68)):
        pat = simulate_patient_tumor(seed=17, n_mutations=160, purity=pur, wgd=wgd_flag)
        segs = segment_joint_logr_baf(
            pat.probe_chrom, pat.probe_pos, pat.probe_logr, pat.probe_baf
        )
        assert len(segs) >= 5
        pp = estimate_purity_ploidy(segs)
        assert abs(pp.purity - pur) < 0.16
        assert pp.wgd_detected is wgd_flag
        assert 0.0 <= pp.wgd_major_ge2_fraction <= 1.0


def test_wgd_and_genomic_scars_chromothripsis() -> None:
    segs = [
        CopyNumberSegment("chr1", 1, 20_000_000, -0.3, 0.75, 30, 1, 0),
        CopyNumberSegment("chr1", 20_000_001, 40_000_000, 0.4, 0.65, 30, 3, 1),
        CopyNumberSegment("chr1", 40_000_001, 60_000_000, -0.3, 0.75, 30, 1, 0),
        CopyNumberSegment("chr1", 60_000_001, 80_000_000, 0.4, 0.65, 30, 3, 1),
        CopyNumberSegment("chr1", 80_000_001, 100_000_000, -0.3, 0.75, 30, 1, 0),
        CopyNumberSegment("chr2", 1, 80_000_000, 0.0, 0.5, 40, 1, 1),
    ]
    wgd, frac = classify_wgd_status(segs)
    assert not wgd
    assert 0.15 < frac < 0.40
    scars = compute_genomic_scars(segs, baseline_ploidy=2.0)
    assert scars.loh_count == 3
    assert scars.tai_count == 2
    assert scars.lst_count == 4
    assert scars.hrd_sum == scars.loh_count + scars.tai_count + scars.lst_count
    assert scars.cn_oscillation_runs == 5
    assert scars.chromothripsis_score > 0.25


def test_math_score_and_cn_timing() -> None:
    pat = simulate_patient_tumor(seed=21, n_mutations=240, purity=0.72, wgd=False)
    sid = pat.samples[0].sample_id
    math_s = compute_math_score(pat.mutations, sid)
    assert 5.0 < math_s < 120.0
    timing = estimate_copy_number_timing(pat.mutations, sid, purity=0.72, cn_major=2, cn_minor=1)
    assert 0.0 <= timing.ci_low <= timing.tau_mle <= timing.ci_high <= 1.0
    assert timing.n_pre_gain + timing.n_post_gain >= 1
