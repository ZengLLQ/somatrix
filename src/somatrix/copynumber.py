"""Allele-specific copy-number segmentation, purity/ploidy estimation, and scar scoring.

Implements:
- Joint logR / mirrored-BAF 1D Total Variation (fused-lasso) segmentation via ADMM.
- Robust Student-t ASCAT/FACETS-style grid-refined purity and ploidy MLE.
- Integer allele-specific state assignment ``(n_maj, n_min)`` with LOH/HD/AMP flags.
- Whole-genome doubling (WGD), HRD genomic scars (LOH/TAI/LST), chromothripsis
  oscillation/clustering statistics, MATH heterogeneity, and pre/post-gain timing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy import optimize, stats

from somatrix.catalog import CopyNumberSegment, SomaticMutation
from somatrix.simulator import expected_logr_baf


@dataclass(frozen=True)
class PurityPloidyResult:
    """Estimated tumor cellularity, mean ploidy, and allele-specific CN segments."""

    purity: float
    ploidy: float
    logr_offset: float
    neg_log_likelihood: float
    wgd_detected: bool
    wgd_major_ge2_fraction: float
    segments: list[CopyNumberSegment]
    grid_purity: np.ndarray
    grid_ploidy: np.ndarray
    grid_nll: np.ndarray


@dataclass(frozen=True)
class GenomicScarReport:
    """Composite chromosomal instability and homologous recombination deficiency scars."""

    loh_count: int
    tai_count: int
    lst_count: int
    hrd_sum: int
    chromothripsis_score: float
    breakpoint_chi2_p: float
    cn_oscillation_runs: int
    fraction_genome_altered: float


@dataclass(frozen=True)
class CopyNumberTimingResult:
    """Molecular timing estimate for clonal copy-number gain events."""

    tau_mle: float
    ci_low: float
    ci_high: float
    n_pre_gain: int
    n_post_gain: int
    cn_major: int
    cn_minor: int


def _soft_threshold(x: np.ndarray, kappa: float) -> np.ndarray:
    """Elementwise soft-thresholding shrinkage operator."""
    return np.sign(x) * np.maximum(np.abs(x) - kappa, 0.0)


def _solve_tridiagonal_spd(diag: float, off: float, rhs: np.ndarray) -> np.ndarray:
    """Solve ``(I + off * D^T D) x = rhs`` in O(n) via Thomas algorithm."""
    n = rhs.shape[0]
    if n == 1:
        return rhs.copy()
    main = np.full(n, 1.0 + 2.0 * off, dtype=np.float64)
    main[0] = 1.0 + off
    main[-1] = 1.0 + off
    sub = np.full(n - 1, -off, dtype=np.float64)

    c_prime = np.zeros(n - 1, dtype=np.float64)
    d_prime = np.zeros(n, dtype=np.float64)
    denom = main[0] + (diag - 1.0)
    c_prime[0] = sub[0] / denom
    d_prime[0] = rhs[0] / denom
    for i in range(1, n):
        m_i = main[i] + (diag - 1.0)
        denom = m_i - sub[i - 1] * c_prime[i - 1]
        if i < n - 1:
            c_prime[i] = sub[i] / denom
        d_prime[i] = (rhs[i] - sub[i - 1] * d_prime[i - 1]) / denom

    x = np.zeros(n, dtype=np.float64)
    x[-1] = d_prime[-1]
    for i in range(n - 2, -1, -1):
        x[i] = d_prime[i] - c_prime[i] * x[i + 1]
    return x


def tv1d_denoise_admm(
    y: np.ndarray,
    lam: float = 0.85,
    rho: float = 2.0,
    max_iter: int = 200,
    tol: float = 1e-5,
) -> np.ndarray:
    """Denoise a 1D probe signal with exact Total-Variation (fused lasso) ADMM.

    Minimizes ``0.5 * ||x - y||_2^2 + lam * ||D x||_1`` where ``D`` is the first
    finite-difference operator.
    """
    arr = np.asarray(y, dtype=np.float64).ravel()
    n = arr.shape[0]
    if n <= 2 or lam <= 0.0:
        return arr.copy()
    x = arr.copy()
    z = np.diff(x)
    u = np.zeros(n - 1, dtype=np.float64)
    inv_rho_lam = lam / rho

    for _ in range(max_iter):
        v = z - u
        # Compute D^T v
        dt_v = np.zeros(n, dtype=np.float64)
        dt_v[0] = -v[0]
        dt_v[-1] = v[-1]
        if n > 2:
            dt_v[1:-1] = v[:-1] - v[1:]
        rhs = arr + rho * dt_v
        x_new = _solve_tridiagonal_spd(1.0, rho, rhs)
        dx = np.diff(x_new)
        z_new = _soft_threshold(dx + u, inv_rho_lam)
        u = u + dx - z_new
        primal = float(np.linalg.norm(dx - z_new))
        dual = float(rho * np.linalg.norm(z_new - z))
        x, z = x_new, z_new
        if primal < tol and dual < tol:
            break
    return x


def segment_joint_logr_baf(
    chroms: Sequence[str] | np.ndarray,
    positions: np.ndarray,
    logr: np.ndarray,
    baf: np.ndarray,
    lam_logr: float = 0.75,
    lam_mbaf: float = 0.32,
    jump_threshold: float = 0.09,
    min_probes: int = 8,
) -> list[CopyNumberSegment]:
    """Jointly segment multi-chromosome logR and mirrored-BAF probe tracks.

    Applies per-chromosome 1D TV-ADMM denoising to both ``logR`` and mirrored
    BAF (``0.5 + |BAF - 0.5|``), merges candidate breakpoints where either denoised
    track jumps sharply, and summarizes each segment using robust medians.
    """
    ch_arr = np.asarray(chroms, dtype=object)
    pos_arr = np.asarray(positions, dtype=np.int64)
    lr_arr = np.asarray(logr, dtype=np.float64)
    bf_arr = np.asarray(baf, dtype=np.float64)
    if not (len(ch_arr) == len(pos_arr) == len(lr_arr) == len(bf_arr)):
        raise ValueError("All probe track arrays must share identical length")

    mbaf_arr = 0.5 + np.abs(bf_arr - 0.5)
    unique_chroms: list[str] = []
    seen: set[str] = set()
    for c in ch_arr:
        cs = str(c)
        if cs not in seen:
            seen.add(cs)
            unique_chroms.append(cs)

    segments: list[CopyNumberSegment] = []
    for chrom in unique_chroms:
        idx = np.where(ch_arr == chrom)[0]
        order = np.argsort(pos_arr[idx])
        idx = idx[order]
        c_pos = pos_arr[idx]
        c_lr = lr_arr[idx]
        c_mb = mbaf_arr[idx]
        n = len(idx)
        if n <= min_probes:
            segments.append(
                CopyNumberSegment(
                    chrom=chrom,
                    start=int(c_pos[0]),
                    end=int(c_pos[-1]),
                    logr=float(np.median(c_lr)),
                    baf=float(np.clip(np.median(c_mb), 0.5, 0.999)),
                    n_probes=n,
                )
            )
            continue

        d_lr = tv1d_denoise_admm(c_lr, lam=lam_logr)
        d_mb = tv1d_denoise_admm(c_mb, lam=lam_mbaf)
        score = np.abs(np.diff(d_lr)) + 2.2 * np.abs(np.diff(d_mb))
        cand_breaks = [i + 1 for i in range(len(score)) if score[i] >= jump_threshold]

        # Consolidate adjacent breakpoint indices and enforce min_probes per segment.
        merged: list[int] = []
        last = 0
        for bp in cand_breaks:
            if bp - last >= min_probes and (n - bp) >= min_probes:
                if merged and bp - merged[-1] < min_probes:
                    if score[bp - 1] > score[merged[-1] - 1]:
                        merged[-1] = bp
                else:
                    merged.append(bp)
                    last = bp

        bounds = [0] + merged + [n]
        # Iterative BIC-inspired merge check to avoid spurious flat splits.
        changed = True
        while changed and len(bounds) > 2:
            changed = False
            for k in range(1, len(bounds) - 1):
                s1, mid, e2 = bounds[k - 1], bounds[k], bounds[k + 1]
                lr_diff = abs(float(np.median(c_lr[s1:mid]) - np.median(c_lr[mid:e2])))
                mb_diff = abs(float(np.median(c_mb[s1:mid]) - np.median(c_mb[mid:e2])))
                if lr_diff < 0.085 and mb_diff < 0.032:
                    bounds.pop(k)
                    changed = True
                    break

        for a, b in zip(bounds[:-1], bounds[1:]):
            segments.append(
                CopyNumberSegment(
                    chrom=chrom,
                    start=int(c_pos[a]),
                    end=int(c_pos[b - 1]),
                    logr=float(np.median(c_lr[a:b])),
                    baf=float(np.clip(np.median(c_mb[a:b]), 0.5, 0.999)),
                    n_probes=int(b - a),
                )
            )
    return segments


def _candidate_cn_pairs(max_total_cn: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Enumerate all valid integer allele-specific states ``n_maj >= n_min >= 0``."""
    nmaj_list: list[int] = []
    nmin_list: list[int] = []
    for total in range(0, max_total_cn + 1):
        for nmin in range(0, total // 2 + 1):
            nmaj_list.append(total - nmin)
            nmin_list.append(nmin)
    return np.array(nmaj_list, dtype=np.float64), np.array(nmin_list, dtype=np.float64)


def _segment_profile_nll(
    seg_logr: np.ndarray,
    seg_baf: np.ndarray,
    seg_weights: np.ndarray,
    purity: float,
    ploidy: float,
    cn_maj_grid: np.ndarray,
    cn_min_grid: np.ndarray,
    sigma_logr: float = 0.075,
    sigma_baf: float = 0.032,
    nu: float = 5.0,
) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Evaluate robust Student-t negative log-likelihood and MAP integer states."""
    exp_lr, exp_baf = expected_logr_baf(cn_maj_grid, cn_min_grid, purity, ploidy)
    # Estimate optimal centering offset analytically by weighted median residual.
    diff_lr = seg_logr[:, None] - exp_lr[None, :]
    diff_baf = seg_baf[:, None] - exp_baf[None, :]
    # Subtle parsimony prior penalizing extreme copy-number states when degenerate.
    state_pen = 0.04 * (cn_maj_grid + cn_min_grid)
    cost = (
        0.5 * (nu + 1.0) * np.log1p((diff_lr / sigma_logr) ** 2 / nu)
        + 0.5 * (nu + 1.0) * np.log1p((diff_baf / sigma_baf) ** 2 / nu)
        + state_pen[None, :]
    )
    best_idx = np.argmin(cost, axis=1)
    best_lr = exp_lr[best_idx]
    offset = float(np.average(seg_logr - best_lr, weights=seg_weights))
    # Re-evaluate with offset applied.
    diff_lr = (seg_logr - offset)[:, None] - exp_lr[None, :]
    cost = (
        0.5 * (nu + 1.0) * np.log1p((diff_lr / sigma_logr) ** 2 / nu)
        + 0.5 * (nu + 1.0) * np.log1p((diff_baf / sigma_baf) ** 2 / nu)
        + state_pen[None, :]
    )
    best_idx = np.argmin(cost, axis=1)
    nll = float(np.sum(seg_weights * cost[np.arange(len(seg_logr)), best_idx]))
    # Penalize extreme divergence between implied weighted segment ploidy and target ploidy.
    implied_ploidy = float(
        np.average(cn_maj_grid[best_idx] + cn_min_grid[best_idx], weights=seg_weights)
    )
    nll += 1.5 * ((implied_ploidy - ploidy) ** 2)
    return nll, offset, cn_maj_grid[best_idx].astype(int), cn_min_grid[best_idx].astype(int)


def classify_wgd_status(segments: Sequence[CopyNumberSegment]) -> tuple[bool, float]:
    """Classify whole-genome doubling (WGD) status using allele-specific major CN.

    Follows the standard heuristic: WGD is called when at least 50% of the
    segmented autosomal span carries major allele copy number ``n_maj >= 2``.
    """
    total_bp = sum(max(1, s.length) for s in segments)
    if total_bp <= 0:
        return False, 0.0
    maj_ge2_bp = sum(max(1, s.length) for s in segments if s.cn_major >= 2)
    frac = float(maj_ge2_bp) / float(total_bp)
    return frac >= 0.50, frac


def estimate_purity_ploidy(
    segments: Sequence[CopyNumberSegment],
    purity_bounds: tuple[float, float] = (0.18, 0.98),
    ploidy_bounds: tuple[float, float] = (1.4, 5.6),
    n_purity: int = 28,
    n_ploidy: int = 26,
    max_total_cn: int = 8,
) -> PurityPloidyResult:
    """Infer tumor purity, ploidy, and integer ``(n_maj, n_min)`` states.

    Combines a coarse global 2D grid evaluation with Nelder-Mead local refinement
    under a robust Student-t observation model on segmented logR and mirrored BAF.
    """
    if not segments:
        raise ValueError("Cannot estimate purity/ploidy from empty segment list")
    seg_lr = np.array([s.logr for s in segments], dtype=np.float64)
    seg_bf = np.array([0.5 + abs(s.baf - 0.5) for s in segments], dtype=np.float64)
    seg_w = np.array([max(1.0, float(s.n_probes)) for s in segments], dtype=np.float64)
    seg_w = seg_w / float(np.sum(seg_w))

    cn_maj_grid, cn_min_grid = _candidate_cn_pairs(max_total_cn=max_total_cn)
    pur_grid = np.linspace(purity_bounds[0], purity_bounds[1], n_purity)
    pld_grid = np.linspace(ploidy_bounds[0], ploidy_bounds[1], n_ploidy)
    nll_mat = np.zeros((n_purity, n_ploidy), dtype=np.float64)

    for i, pur in enumerate(pur_grid):
        for j, pld in enumerate(pld_grid):
            nll, _, _, _ = _segment_profile_nll(
                seg_lr, seg_bf, seg_w, float(pur), float(pld), cn_maj_grid, cn_min_grid
            )
            nll_mat[i, j] = nll

    best_i, best_j = np.unravel_index(int(np.argmin(nll_mat)), nll_mat.shape)
    init_x = np.array([pur_grid[best_i], pld_grid[best_j]], dtype=np.float64)

    def _obj(params: np.ndarray) -> float:
        p = float(params[0])
        q = float(params[1])
        if p < purity_bounds[0] or p > purity_bounds[1]:
            return 1e6
        if q < ploidy_bounds[0] or q > ploidy_bounds[1]:
            return 1e6
        val, _, _, _ = _segment_profile_nll(
            seg_lr, seg_bf, seg_w, p, q, cn_maj_grid, cn_min_grid
        )
        return val

    res = optimize.minimize(
        _obj,
        init_x,
        method="Nelder-Mead",
        options={"xatol": 1e-3, "fatol": 1e-4, "maxiter": 160},
    )
    opt_pur = float(np.clip(res.x[0], purity_bounds[0], purity_bounds[1]))
    opt_pld = float(np.clip(res.x[1], ploidy_bounds[0], ploidy_bounds[1]))
    opt_nll, offset, maj_arr, min_arr = _segment_profile_nll(
        seg_lr, seg_bf, seg_w, opt_pur, opt_pld, cn_maj_grid, cn_min_grid
    )

    annotated: list[CopyNumberSegment] = []
    for seg, nm, nn in zip(segments, maj_arr.tolist(), min_arr.tolist()):
        annotated.append(
            CopyNumberSegment(
                chrom=seg.chrom,
                start=seg.start,
                end=seg.end,
                logr=seg.logr,
                baf=seg.baf,
                n_probes=seg.n_probes,
                cn_major=nm,
                cn_minor=nn,
                is_subclonal=seg.is_subclonal,
            )
        )
    wgd_flag, maj_ge2_frac = classify_wgd_status(annotated)
    implied_pld = float(np.average(maj_arr + min_arr, weights=seg_w))

    return PurityPloidyResult(
        purity=opt_pur,
        ploidy=implied_pld,
        logr_offset=offset,
        neg_log_likelihood=opt_nll,
        wgd_detected=wgd_flag,
        wgd_major_ge2_fraction=maj_ge2_frac,
        segments=annotated,
        grid_purity=pur_grid,
        grid_ploidy=pld_grid,
        grid_nll=nll_mat,
    )


def compute_genomic_scars(
    segments: Sequence[CopyNumberSegment],
    baseline_ploidy: float = 2.0,
) -> GenomicScarReport:
    """Compute HRD genomic scars (LOH, TAI, LST) and chromothripsis metrics.

    - **LOH**: segments >= 15 Mb with ``cn_minor == 0`` and ``total_cn > 0``.
    - **TAI**: telomeric allelic imbalance segments >= 11 Mb (chromosome ends)
      with ``cn_major != cn_minor`` and not spanning an entire chromosome.
    - **LST**: adjacent pairs of segments >= 10 Mb on the same chromosome with
      distinct total copy number separated by < 3 Mb.
    - **Chromothripsis score**: combines breakpoint clustering chi-square test
      and maximal run length of alternating 2-state copy-number oscillations.
    """
    if not segments:
        return GenomicScarReport(0, 0, 0, 0, 0.0, 1.0, 0, 0.0)

    by_chrom: dict[str, list[CopyNumberSegment]] = {}
    for seg in segments:
        by_chrom.setdefault(seg.chrom, []).append(seg)

    loh_count = 0
    tai_count = 0
    lst_count = 0
    altered_bp = 0
    total_bp = 0
    max_osc_run = 0
    bp_counts: list[int] = []
    chrom_lengths: list[int] = []

    rounded_pld = int(round(baseline_ploidy))
    for _chrom, c_segs in by_chrom.items():
        ordered = sorted(c_segs, key=lambda s: s.start)
        c_len = sum(max(1, s.length) for s in ordered)
        total_bp += c_len
        chrom_lengths.append(c_len)
        bp_counts.append(max(0, len(ordered) - 1))

        for s in ordered:
            if s.total_cn != rounded_pld or s.cn_minor == 0:
                altered_bp += max(1, s.length)
            if s.length >= 15_000_000 and s.cn_minor == 0 and s.total_cn > 0:
                loh_count += 1

        if len(ordered) >= 2:
            if ordered[0].length >= 11_000_000 and ordered[0].cn_major != ordered[0].cn_minor:
                tai_count += 1
            if ordered[-1].length >= 11_000_000 and ordered[-1].cn_major != ordered[-1].cn_minor:
                tai_count += 1
            for a, b in zip(ordered[:-1], ordered[1:]):
                gap = max(0, b.start - a.end)
                if (
                    a.length >= 10_000_000
                    and b.length >= 10_000_000
                    and gap < 3_000_000
                    and a.total_cn != b.total_cn
                ):
                    lst_count += 1

        # Alternating 2-state oscillation run length for chromothripsis screening.
        states = [s.total_cn for s in ordered]
        for i in range(len(states)):
            seen: set[int] = set()
            run = 0
            for j in range(i, len(states)):
                seen.add(states[j])
                if len(seen) <= 2:
                    run += 1
                else:
                    break
            if len(seen) == 2 and run > max_osc_run:
                max_osc_run = run

    tot_bps = sum(bp_counts)
    if tot_bps >= 3 and len(chrom_lengths) >= 2:
        expected = tot_bps * (np.array(chrom_lengths, dtype=np.float64) / float(sum(chrom_lengths)))
        chi2_stat = float(np.sum((np.array(bp_counts, dtype=np.float64) - expected) ** 2 / np.maximum(expected, 1e-6)))
        p_val = float(1.0 - stats.chi2.cdf(chi2_stat, df=len(chrom_lengths) - 1))
    else:
        p_val = 1.0

    # Composite chromothripsis heuristic in [0, 1].
    osc_term = min(1.0, max(0.0, (max_osc_run - 2.0) / 6.0))
    cluster_term = min(1.0, max(0.0, -np.log10(max(p_val, 1e-12)) / 5.0))
    ct_score = float(np.clip(0.55 * osc_term + 0.45 * cluster_term, 0.0, 1.0))
    fga = float(altered_bp) / float(max(1, total_bp))

    return GenomicScarReport(
        loh_count=loh_count,
        tai_count=tai_count,
        lst_count=lst_count,
        hrd_sum=loh_count + tai_count + lst_count,
        chromothripsis_score=ct_score,
        breakpoint_chi2_p=p_val,
        cn_oscillation_runs=max_osc_run,
        fraction_genome_altered=fga,
    )


def compute_math_score(
    mutations: Sequence[SomaticMutation],
    sample_id: str,
    min_depth: int = 20,
    min_vaf: float = 0.05,
) -> float:
    """Compute Mutant-Allele Tumor Heterogeneity (MATH) score.

    Defined by Mroz & Rocco as ``100 * (1.4826 * MAD(VAF)) / median(VAF)``.
    """
    vafs = [
        m.vaf(sample_id)
        for m in mutations
        if m.depth(sample_id) >= min_depth and m.vaf(sample_id) >= min_vaf
    ]
    if len(vafs) < 3:
        return 0.0
    arr = np.asarray(vafs, dtype=np.float64)
    med = float(np.median(arr))
    if med <= 1e-6:
        return 0.0
    mad = float(1.4826 * np.median(np.abs(arr - med)))
    return float(100.0 * mad / med)


def estimate_copy_number_timing(
    mutations: Sequence[SomaticMutation],
    sample_id: str,
    purity: float,
    cn_major: int = 2,
    cn_minor: int = 1,
) -> CopyNumberTimingResult:
    """Estimate molecular time ``tau in [0, 1]`` of a clonal copy-number gain.

    For a simple gain ``(1, 1) -> (cn_major, cn_minor)`` occurring at molecular
    time ``tau``:
    - Mutations before gain occur at multiplicity ``M = cn_major`` (rate ``tau``).
    - Mutations after gain on either allele copy occur at ``M = 1`` with rate
      ``cn_major * (1 - tau) + cn_minor``.

    Uses exact Binomial mixture profile likelihood to infer ``tau`` and its
    95% likelihood-ratio confidence interval (``delta logL = 1.92``).
    """
    if cn_major < 2:
        return CopyNumberTimingResult(0.5, 0.0, 1.0, 0, 0, cn_major, cn_minor)
    subset = [
        m for m in mutations
        if m.cn_major == cn_major and m.cn_minor == cn_minor and m.depth(sample_id) >= 20
    ]
    if not subset:
        return CopyNumberTimingResult(0.5, 0.0, 1.0, 0, 0, cn_major, cn_minor)

    denom = purity * (cn_major + cn_minor) + 2.0 * (1.0 - purity)
    p_pre = float(np.clip((purity * cn_major) / denom, 1e-4, 1.0 - 1e-4))
    p_post = float(np.clip((purity * 1.0) / denom, 1e-4, 1.0 - 1e-4))

    alts = np.array([m.alt_counts.get(sample_id, 0) for m in subset], dtype=np.int64)
    dps = np.array([m.depth(sample_id) for m in subset], dtype=np.int64)
    ll_pre = stats.binom.logpmf(alts, dps, p_pre)
    ll_post = stats.binom.logpmf(alts, dps, p_post)
    n_pre = int(np.sum(ll_pre > ll_post))
    n_post = int(len(subset) - n_pre)

    taus = np.linspace(0.01, 0.99, 197)
    lls = np.zeros_like(taus)
    for idx, tau in enumerate(taus):
        w_pre = tau / (tau + cn_major * (1.0 - tau) + cn_minor)
        w_post = 1.0 - w_pre
        lls[idx] = float(np.sum(np.logaddexp(np.log(w_pre) + ll_pre, np.log(w_post) + ll_post)))

    best_idx = int(np.argmax(lls))
    tau_mle = float(taus[best_idx])
    threshold = float(lls[best_idx]) - 1.9207
    valid = taus[lls >= threshold]
    ci_low = float(valid[0]) if len(valid) else tau_mle
    ci_high = float(valid[-1]) if len(valid) else tau_mle

    return CopyNumberTimingResult(
        tau_mle=tau_mle,
        ci_low=ci_low,
        ci_high=ci_high,
        n_pre_gain=n_pre,
        n_post_gain=n_post,
        cn_major=cn_major,
        cn_minor=cn_minor,
    )
