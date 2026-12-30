"""Mutational signature extraction, refitting, attribution, and kataegis analysis.

Implements:
- Exact SBS96, DBS78, and ID83 mutation count matrix construction and
  trinucleotide opportunity normalization.
- De novo Non-negative Matrix Factorization (NMF) under Poisson KL-divergence
  and Frobenius objectives with multi-start seeding and Brunet cophenetic
  consensus rank selection.
- Optimal Hungarian matching to reference signatures, sparsity-regularized NNLS
  and KL-EM refitting with multinomial bootstrap confidence intervals.
- Per-mutation posterior signature attribution for clonal-vs-subclonal shift
  tracking, APOBEC kataegis storm detection via inter-mutation distances (IMD)
  with Fisher exact tests, and composite TMB/MSI biomarkers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
from scipy import optimize, stats
from scipy.cluster import hierarchy
from scipy.spatial import distance

from somatrix.catalog import (
    DBS78_INDEX,
    ID83_INDEX,
    SBS96_CHANNELS,
    SBS96_INDEX,
    SomaticMutation,
    load_reference_sbs_signatures,
    signature_cosine_similarity,
)


@dataclass(frozen=True)
class NMFResult:
    """Result of de novo mutational signature factorization ``V ~= H @ W.T``."""

    w_basis: np.ndarray  # (n_channels, k), columns sum to 1
    h_exposures: np.ndarray  # (n_samples, k)
    rank: int
    objective: str
    kl_divergence: float
    frobenius_error: float
    rss_explained: float
    n_iter: int


@dataclass(frozen=True)
class RankSelectionResult:
    """Brunet consensus stability and Poisson information criteria across ranks."""

    ranks: list[int]
    cophenetic_scores: list[float]
    reconstruction_errors: list[float]
    aic_scores: list[float]
    bic_scores: list[float]
    recommended_rank: int


@dataclass(frozen=True)
class SignatureRefitResult:
    """Reference signature exposure estimates with bootstrap CIs and fit diagnostics."""

    signature_names: list[str]
    exposures: np.ndarray  # (n_samples, k)
    ci_low: np.ndarray
    ci_high: np.ndarray
    cosine_per_sample: np.ndarray
    mean_cosine: float


@dataclass(frozen=True)
class KataegisFocus:
    """Detected localized hypermutation storm (kataegis cluster)."""

    chrom: str
    start: int
    end: int
    n_mutations: int
    mean_imd_bp: float
    apobec_tcw_fraction: float
    fisher_p_value: float
    strand_bias_c_fraction: float


@dataclass(frozen=True)
class KataegisReport:
    """Genome-wide inter-mutation rainfall profile and kataegis foci summary."""

    foci: list[KataegisFocus]
    rainfall_chrom: list[str]
    rainfall_pos: np.ndarray
    rainfall_imd_bp: np.ndarray
    apobec_enrichment: float
    global_tmb_per_mb: float
    msi_indel_fraction: float


def build_channel_matrix(
    mutations_by_sample: Mapping[str, Sequence[SomaticMutation]],
    channel_index: Mapping[str, int],
    mut_type: str = "SBS",
) -> tuple[np.ndarray, list[str]]:
    """Build a ``(n_samples, n_channels)`` somatic mutation count matrix."""
    sample_ids = list(mutations_by_sample.keys())
    n_ch = len(channel_index)
    mat = np.zeros((len(sample_ids), n_ch), dtype=np.float64)
    target = mut_type.upper()
    for s_idx, sid in enumerate(sample_ids):
        for mut in mutations_by_sample[sid]:
            if mut.mut_type.upper() == target and mut.channel in channel_index:
                mat[s_idx, channel_index[mut.channel]] += 1.0
    return mat, sample_ids


def build_sbs96_matrix(
    mutations_by_sample: Mapping[str, Sequence[SomaticMutation]],
) -> tuple[np.ndarray, list[str]]:
    """Construct the ``(n_samples, 96)`` SBS96 mutation count matrix."""
    return build_channel_matrix(mutations_by_sample, SBS96_INDEX, mut_type="SBS")


def build_dbs78_matrix(
    mutations_by_sample: Mapping[str, Sequence[SomaticMutation]],
) -> tuple[np.ndarray, list[str]]:
    """Construct the ``(n_samples, 78)`` DBS78 mutation count matrix."""
    return build_channel_matrix(mutations_by_sample, DBS78_INDEX, mut_type="DBS")


def build_id83_matrix(
    mutations_by_sample: Mapping[str, Sequence[SomaticMutation]],
) -> tuple[np.ndarray, list[str]]:
    """Construct the ``(n_samples, 83)`` ID83 mutation count matrix."""
    return build_channel_matrix(mutations_by_sample, ID83_INDEX, mut_type="ID")


def normalize_by_trinuc_opportunity(
    counts: np.ndarray,
    opportunity_vector: np.ndarray,
    preserve_total: bool = True,
) -> np.ndarray:
    """Adjust SBS96 counts for panel/exome vs whole-genome trinucleotide frequency.

    Parameters
    ----------
    counts : np.ndarray
        Matrix of shape ``(n_samples, 96)``.
    opportunity_vector : np.ndarray
        Positive length-96 relative abundance weights (target / reference genome).
    preserve_total : bool
        If True, rescales each row to retain its original total mutation count.
    """
    arr = np.asarray(counts, dtype=np.float64)
    opp = np.maximum(np.asarray(opportunity_vector, dtype=np.float64), 1e-9)
    if arr.shape[1] != opp.shape[0]:
        raise ValueError("counts column count must match opportunity_vector length")
    adjusted = arr / opp[None, :]
    if preserve_total:
        orig_tot = np.sum(arr, axis=1, keepdims=True)
        adj_tot = np.maximum(np.sum(adjusted, axis=1, keepdims=True), 1e-12)
        adjusted = adjusted * (orig_tot / adj_tot)
    return adjusted


def _poisson_kl_divergence(v: np.ndarray, v_hat: np.ndarray, eps: float = 1e-12) -> float:
    """Compute generalized Kullback-Leibler divergence ``D_KL(V || V_hat)``."""
    v_pos = np.maximum(v, 0.0)
    vh = np.maximum(v_hat, eps)
    nz = v_pos > 0.0
    term = np.zeros_like(v_pos)
    term[nz] = v_pos[nz] * np.log(v_pos[nz] / vh[nz])
    return float(np.sum(term - v_pos + vh))


def _nndsvd_seed(v: np.ndarray, rank: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic SVD-based non-negative initialization with small jitter."""
    u, s, vt = np.linalg.svd(v, full_matrices=False)
    n_s, n_c = v.shape
    h = np.zeros((n_s, rank), dtype=np.float64)
    w = np.zeros((n_c, rank), dtype=np.float64)
    max_r = min(rank, len(s))
    for k in range(max_r):
        uu = u[:, k]
        vv = vt[k, :]
        u_pos = np.maximum(uu, 0.0)
        u_neg = np.maximum(-uu, 0.0)
        v_pos = np.maximum(vv, 0.0)
        v_neg = np.maximum(-vv, 0.0)
        p_norm = float(np.linalg.norm(u_pos) * np.linalg.norm(v_pos))
        n_norm = float(np.linalg.norm(u_neg) * np.linalg.norm(v_neg))
        if p_norm >= n_norm and p_norm > 1e-12:
            h[:, k] = np.sqrt(s[k] * p_norm) * u_pos / max(float(np.linalg.norm(u_pos)), 1e-12)
            w[:, k] = np.sqrt(s[k] * p_norm) * v_pos / max(float(np.linalg.norm(v_pos)), 1e-12)
        elif n_norm > 1e-12:
            h[:, k] = np.sqrt(s[k] * n_norm) * u_neg / max(float(np.linalg.norm(u_neg)), 1e-12)
            w[:, k] = np.sqrt(s[k] * n_norm) * v_neg / max(float(np.linalg.norm(v_neg)), 1e-12)
        else:
            h[:, k] = rng.uniform(0.1, 1.0, size=n_s)
            w[:, k] = rng.uniform(0.1, 1.0, size=n_c)
    if rank > max_r:
        h[:, max_r:] = rng.uniform(0.1, 1.0, size=(n_s, rank - max_r))
        w[:, max_r:] = rng.uniform(0.1, 1.0, size=(n_c, rank - max_r))
    scale = max(float(np.mean(v)), 1e-3)
    h = np.maximum(h, 1e-4 * scale) + rng.uniform(0.0, 0.02 * scale, size=h.shape)
    w = np.maximum(w, 1e-4) + rng.uniform(0.0, 0.01, size=w.shape)
    w_sum = np.maximum(np.sum(w, axis=0, keepdims=True), 1e-12)
    w = w / w_sum
    h = h * w_sum
    return h, w


def extract_signatures_nmf(
    counts: np.ndarray,
    rank: int,
    objective: str = "kl",
    n_restarts: int = 4,
    max_iter: int = 450,
    tol: float = 1e-5,
    seed: int = 42,
) -> NMFResult:
    """Extract ``rank`` de novo mutational signatures from non-negative counts.

    Parameters
    ----------
    counts : np.ndarray
        Non-negative count matrix of shape ``(n_samples, n_channels)``.
    rank : int
        Number of latent signatures ``K >= 1``.
    objective : str
        ``"kl"`` for Poisson generalized KL divergence (Lee-Seung multiplicative
        updates) or ``"frobenius"`` for Euclidean NMF.
    n_restarts : int
        Number of initializations; keeps the lowest-loss factorization.
    """
    v = np.maximum(np.asarray(counts, dtype=np.float64), 0.0)
    if v.ndim != 2 or rank < 1:
        raise ValueError("counts must be 2D and rank must be >= 1")
    if objective not in ("kl", "frobenius"):
        raise ValueError(f"Unsupported NMF objective: {objective!r}")

    eps = 1e-12
    rng = np.random.default_rng(seed)
    best_loss = float("inf")
    best_h = np.zeros((v.shape[0], rank), dtype=np.float64)
    best_w = np.zeros((v.shape[1], rank), dtype=np.float64)
    best_iter = 0
    ones = np.ones_like(v)

    for restart in range(max(1, n_restarts)):
        if restart == 0:
            h, w = _nndsvd_seed(v, rank, rng)
        else:
            h = rng.gamma(shape=1.5, scale=max(float(np.mean(v)) / rank, 0.1), size=(v.shape[0], rank))
            w = rng.dirichlet(np.ones(v.shape[1]), size=rank).T
        prev_loss = float("inf")
        iters_done = 0

        for it in range(1, max_iter + 1):
            iters_done = it
            v_hat = np.maximum(h @ w.T, eps)
            if objective == "kl":
                ratio = v / v_hat
                # Update H: H <- H * (ratio @ W) / (1 @ W)
                w_col_sum = np.maximum(ones @ w, eps)
                h = np.maximum(h * ((ratio @ w) / w_col_sum), eps)
                v_hat = np.maximum(h @ w.T, eps)
                ratio = v / v_hat
                # Update W: W <- W * (ratio.T @ H) / (1.T @ H)
                h_col_sum = np.maximum(ones.T @ h, eps)
                w = np.maximum(w * ((ratio.T @ h) / h_col_sum), eps)
            else:
                num_h = v @ w
                den_h = np.maximum(h @ (w.T @ w), eps)
                h = np.maximum(h * (num_h / den_h), eps)
                num_w = v.T @ h
                den_w = np.maximum(w @ (h.T @ h), eps)
                w = np.maximum(w * (num_w / den_w), eps)

            # Enforce L1 simplex columns on W and transfer scale cleanly to H.
            col_sums = np.maximum(np.sum(w, axis=0, keepdims=True), eps)
            w = w / col_sums
            h = h * col_sums

            if it % 25 == 0 or it == max_iter:
                v_hat = np.maximum(h @ w.T, eps)
                loss = (
                    _poisson_kl_divergence(v, v_hat, eps)
                    if objective == "kl"
                    else float(np.linalg.norm(v - v_hat, "fro") ** 2)
                )
                rel = abs(prev_loss - loss) / max(abs(prev_loss), 1.0)
                if rel < tol:
                    prev_loss = loss
                    break
                prev_loss = loss

        if prev_loss < best_loss:
            best_loss = prev_loss
            best_h = h.copy()
            best_w = w.copy()
            best_iter = iters_done

    v_hat_best = best_h @ best_w.T
    kl_val = _poisson_kl_divergence(v, v_hat_best, eps)
    frob = float(np.linalg.norm(v - v_hat_best, "fro"))
    v_norm = float(np.linalg.norm(v, "fro"))
    rss_exp = float(1.0 - (frob ** 2) / max(v_norm ** 2, eps))

    return NMFResult(
        w_basis=best_w,
        h_exposures=best_h,
        rank=rank,
        objective=objective,
        kl_divergence=kl_val,
        frobenius_error=frob,
        rss_explained=rss_exp,
        n_iter=best_iter,
    )


def compute_cophenetic_correlation(consensus: np.ndarray) -> float:
    """Compute Brunet's cophenetic correlation coefficient on a consensus matrix."""
    c = np.clip(np.asarray(consensus, dtype=np.float64), 0.0, 1.0)
    n = c.shape[0]
    if n < 3:
        return 1.0
    dist_mat = np.maximum(0.0, 1.0 - c)
    np.fill_diagonal(dist_mat, 0.0)
    condensed = distance.squareform(dist_mat, checks=False)
    if float(np.std(condensed)) < 1e-12:
        return 1.0
    linkage = hierarchy.linkage(condensed, method="average")
    coph_corr, _ = hierarchy.cophenet(linkage, condensed)
    if np.isnan(coph_corr):
        return 0.0
    return float(np.clip(coph_corr, 0.0, 1.0))


def select_signature_rank(
    counts: np.ndarray,
    ranks: Sequence[int] = (2, 3, 4, 5, 6),
    n_bootstrap: int = 8,
    max_iter: int = 240,
    seed: int = 42,
) -> RankSelectionResult:
    """Select optimal signature rank ``K`` via consensus stability and Poisson BIC."""
    v = np.maximum(np.asarray(counts, dtype=np.float64), 0.0)
    n_s, n_c = v.shape
    rng = np.random.default_rng(seed)
    coph_list: list[float] = []
    err_list: list[float] = []
    aic_list: list[float] = []
    bic_list: list[float] = []
    rank_list = [int(r) for r in ranks if 1 <= r <= min(n_s, n_c)]

    for r in rank_list:
        fit = extract_signatures_nmf(
            v, rank=r, objective="kl", n_restarts=2, max_iter=max_iter, seed=seed + r
        )
        err_list.append(fit.frobenius_error)
        # Poisson deviance = 2 * D_KL; effective free parameters = r * (n_s + n_c - 1).
        n_params = float(r * (n_s + n_c - 1))
        n_obs = float(n_s * n_c)
        dev = 2.0 * fit.kl_divergence
        aic_list.append(dev + 2.0 * n_params)
        bic_list.append(dev + np.log(max(n_obs, 2.0)) * n_params)

        consensus = np.zeros((n_s, n_s), dtype=np.float64)
        for b in range(max(2, n_bootstrap)):
            # Poisson resampling around empirical counts tests signature identifiability.
            v_boot = rng.poisson(np.maximum(v, 1e-6)).astype(np.float64)
            bf = extract_signatures_nmf(
                v_boot,
                rank=r,
                objective="kl",
                n_restarts=1,
                max_iter=max_iter // 2 + 40,
                seed=seed + 100 * r + b,
            )
            labels = np.argmax(bf.h_exposures, axis=1)
            conn = (labels[:, None] == labels[None, :]).astype(np.float64)
            consensus += conn
        consensus /= float(max(2, n_bootstrap))
        coph_list.append(compute_cophenetic_correlation(consensus))

    # Composite criterion: lowest BIC combined with strong cophenetic stability.
    bic_arr = np.array(bic_list, dtype=np.float64)
    bic_norm = (bic_arr - np.min(bic_arr)) / max(float(np.ptp(bic_arr)), 1.0)
    coph_arr = np.array(coph_list, dtype=np.float64)
    score = coph_arr - 0.85 * bic_norm
    rec_rank = rank_list[int(np.argmax(score))]

    return RankSelectionResult(
        ranks=rank_list,
        cophenetic_scores=coph_list,
        reconstruction_errors=err_list,
        aic_scores=aic_list,
        bic_scores=bic_list,
        recommended_rank=rec_rank,
    )


def match_signatures_to_catalog(
    w_basis: np.ndarray,
    catalog: Mapping[str, np.ndarray] | None = None,
) -> list[tuple[int, str, float]]:
    """Assign each extracted column of ``w_basis`` to its optimal catalog signature.

    Uses the Hungarian linear sum assignment algorithm maximizing total cosine
    similarity (1-to-1 matching without duplicate assignments).
    """
    ref_cat = catalog if catalog is not None else load_reference_sbs_signatures()
    ref_names = list(ref_cat.keys())
    k_ext = w_basis.shape[1]
    sim = np.zeros((k_ext, len(ref_names)), dtype=np.float64)
    for i in range(k_ext):
        for j, name in enumerate(ref_names):
            sim[i, j] = signature_cosine_similarity(w_basis[:, i], ref_cat[name])
    row_ind, col_ind = optimize.linear_sum_assignment(1.0 - sim)
    return [(int(r), ref_names[int(c)], float(sim[r, c])) for r, c in zip(row_ind, col_ind)]


def refit_signatures_nnls(
    counts: np.ndarray,
    catalog: Mapping[str, np.ndarray],
    min_fraction: float = 0.03,
    n_bootstrap: int = 80,
    seed: int = 42,
) -> SignatureRefitResult:
    """Refit mutational count spectra onto reference signatures with NNLS + pruning.

    Applies two-stage non-negative least squares per sample (pruning spurious
    signatures contributing below ``min_fraction`` of total burden) and computes
    stratified multinomial bootstrap 95% confidence intervals.
    """
    v = np.maximum(np.asarray(counts, dtype=np.float64), 0.0)
    if v.ndim == 1:
        v = v[None, :]
    sig_names = list(catalog.keys())
    w_ref = np.column_stack([catalog[n] for n in sig_names])  # (C, K)
    n_s, _n_c = v.shape
    k = len(sig_names)
    exposures = np.zeros((n_s, k), dtype=np.float64)

    def _fit_one(y: np.ndarray) -> np.ndarray:
        tot = float(np.sum(y))
        if tot <= 0.0:
            return np.zeros(k, dtype=np.float64)
        e, _ = optimize.nnls(w_ref, y)
        if min_fraction > 0.0 and float(np.sum(e)) > 0.0:
            keep = np.where((e / float(np.sum(e))) >= min_fraction)[0]
            if len(keep) > 0 and len(keep) < k:
                e_sub, _ = optimize.nnls(w_ref[:, keep], y)
                e = np.zeros(k, dtype=np.float64)
                e[keep] = e_sub
        return np.asarray(e, dtype=np.float64)

    cos_per_sample = np.zeros(n_s, dtype=np.float64)
    for i in range(n_s):
        exposures[i] = _fit_one(v[i])
        recon = w_ref @ exposures[i]
        cos_per_sample[i] = signature_cosine_similarity(v[i], recon)

    ci_low = exposures.copy()
    ci_high = exposures.copy()
    if n_bootstrap > 0:
        rng = np.random.default_rng(seed)
        boot_exp = np.zeros((n_bootstrap, n_s, k), dtype=np.float64)
        for i in range(n_s):
            tot = int(round(float(np.sum(v[i]))))
            if tot <= 0:
                continue
            probs = v[i] / float(np.sum(v[i]))
            draws = rng.multinomial(tot, probs, size=n_bootstrap).astype(np.float64)
            for b in range(n_bootstrap):
                boot_exp[b, i] = _fit_one(draws[b])
        ci_low = np.percentile(boot_exp, 2.5, axis=0)
        ci_high = np.percentile(boot_exp, 97.5, axis=0)

    return SignatureRefitResult(
        signature_names=sig_names,
        exposures=exposures,
        ci_low=ci_low,
        ci_high=ci_high,
        cosine_per_sample=cos_per_sample,
        mean_cosine=float(np.mean(cos_per_sample)),
    )


def refit_signatures_kl_em(
    sample_counts: np.ndarray,
    catalog: Mapping[str, np.ndarray],
    max_iter: int = 300,
    tol: float = 1e-7,
) -> dict[str, float]:
    """Refit a single sample count vector via exact Poisson KL-EM optimization."""
    y = np.maximum(np.asarray(sample_counts, dtype=np.float64).ravel(), 0.0)
    names = list(catalog.keys())
    w_ref = np.column_stack([catalog[n] for n in names])
    tot = float(np.sum(y))
    if tot <= 0.0:
        return {n: 0.0 for n in names}
    e = np.full(len(names), tot / len(names), dtype=np.float64)
    eps = 1e-12
    for _ in range(max_iter):
        v_hat = np.maximum(w_ref @ e, eps)
        e_new = e * (w_ref.T @ (y / v_hat))
        if np.linalg.norm(e_new - e, ord=1) < tol * max(tot, 1.0):
            e = e_new
            break
        e = e_new
    return {n: float(val) for n, val in zip(names, e)}


def attribute_mutation_signatures(
    mutations: Sequence[SomaticMutation],
    exposures: Mapping[str, float],
    catalog: Mapping[str, np.ndarray] | None = None,
) -> dict[str, dict[str, float]]:
    """Compute exact Bayesian posterior probability ``P(sig_k | mut_i, channel_i)``.

    Enables comparing mutational process activities between truncal clonal
    mutations and late subclonal branches.
    """
    ref_cat = catalog if catalog is not None else load_reference_sbs_signatures()
    active = [n for n, val in exposures.items() if val > 0.0 and n in ref_cat]
    if not active:
        return {}
    exp_vec = np.array([exposures[n] for n in active], dtype=np.float64)
    out: dict[str, dict[str, float]] = {}
    for m in mutations:
        if m.mut_type != "SBS" or m.channel not in SBS96_INDEX:
            continue
        ch_idx = SBS96_INDEX[m.channel]
        lik = np.array([ref_cat[n][ch_idx] for n in active], dtype=np.float64)
        post = exp_vec * lik
        denom = float(np.sum(post))
        if denom <= 0.0:
            post = np.full(len(active), 1.0 / len(active))
        else:
            post = post / denom
        out[m.mut_id] = {n: float(p) for n, p in zip(active, post)}
    return out


def compute_apobec_enrichment(mutations: Sequence[SomaticMutation]) -> float:
    """Compute Roberts-style APOBEC ``TCW`` enrichment ratio across SBS mutations."""
    sbs = [m for m in mutations if m.mut_type == "SBS" and m.channel in SBS96_INDEX]
    if not sbs:
        return 0.0
    tcw_muts = sum(1 for m in sbs if m.channel in ("T[C>T]A", "T[C>T]T", "T[C>G]A", "T[C>G]T"))
    c_muts = sum(1 for m in sbs if "[C>" in m.channel)
    if c_muts == 0:
        return 0.0
    # Background expectation: 2/16 (0.125) of C-context trinucleotides are TCA/TCT
    # and 2/3 of those are C>T or C>G changes.
    obs_frac = float(tcw_muts) / float(c_muts)
    exp_frac = 0.125 * (2.0 / 3.0)
    return float(obs_frac / max(exp_frac, 1e-6))


def detect_kataegis_foci(
    mutations: Sequence[SomaticMutation],
    max_mean_imd_bp: float = 1500.0,
    min_cluster_size: int = 6,
    exome_megabases: float = 35.0,
) -> KataegisReport:
    """Compute genome-wide inter-mutation distances (IMD) and call kataegis foci.

    Scans sorted per-chromosome SBS positions for contiguous runs of at least
    ``min_cluster_size`` mutations whose mean inter-mutation distance is at most
    ``max_mean_imd_bp``, testing each cluster for APOBEC ``TCW`` enrichment via
    a one-sided Fisher exact test against the genomic background.
    """
    sbs = [m for m in mutations if m.mut_type == "SBS" and m.channel in SBS96_INDEX]
    id_count = sum(1 for m in mutations if m.mut_type == "ID")
    msi_frac = float(id_count) / float(max(1, len(mutations)))
    tmb = float(len(mutations)) / max(exome_megabases, 1e-3)
    apobec_enr = compute_apobec_enrichment(sbs)

    if not sbs:
        return KataegisReport([], [], np.array([]), np.array([]), apobec_enr, tmb, msi_frac)

    tcw_channels = {"T[C>T]A", "T[C>T]T", "T[C>G]A", "T[C>G]T"}
    total_tcw = sum(1 for m in sbs if m.channel in tcw_channels)
    total_non_tcw = len(sbs) - total_tcw

    by_chrom: dict[str, list[SomaticMutation]] = {}
    for m in sbs:
        by_chrom.setdefault(m.chrom, []).append(m)

    rf_chrom: list[str] = []
    rf_pos: list[int] = []
    rf_imd: list[float] = []
    foci: list[KataegisFocus] = []

    for chrom in sorted(by_chrom.keys()):
        ordered = sorted(by_chrom[chrom], key=lambda m: m.pos)
        if len(ordered) < 2:
            rf_chrom.append(chrom)
            rf_pos.append(ordered[0].pos)
            rf_imd.append(1e6)
            continue
        positions = np.array([m.pos for m in ordered], dtype=np.int64)
        imds = np.maximum(1.0, np.diff(positions).astype(np.float64))
        for m, imd_val in zip(ordered[1:], imds.tolist()):
            rf_chrom.append(chrom)
            rf_pos.append(m.pos)
            rf_imd.append(imd_val)

        # Sliding dense-run detector merging overlapping high-density windows.
        dense = imds <= (max_mean_imd_bp * 1.4)
        i = 0
        while i < len(dense):
            if not dense[i]:
                i += 1
                continue
            j = i
            while j < len(dense) and dense[j]:
                j += 1
            cluster = ordered[i: j + 1]
            c_mean_imd = float(np.mean(imds[i:j]))
            if len(cluster) >= min_cluster_size and c_mean_imd <= max_mean_imd_bp:
                c_tcw = sum(1 for m in cluster if m.channel in tcw_channels)
                c_other = len(cluster) - c_tcw
                bg_tcw = max(0, total_tcw - c_tcw)
                bg_other = max(0, total_non_tcw - c_other)
                _, p_val = stats.fisher_exact(
                    [[c_tcw, c_other], [bg_tcw, bg_other]], alternative="greater"
                )
                c_strand = sum(1 for m in cluster if m.ref.upper() == "C")
                foci.append(
                    KataegisFocus(
                        chrom=chrom,
                        start=cluster[0].pos,
                        end=cluster[-1].pos,
                        n_mutations=len(cluster),
                        mean_imd_bp=c_mean_imd,
                        apobec_tcw_fraction=float(c_tcw) / float(len(cluster)),
                        fisher_p_value=float(p_val),
                        strand_bias_c_fraction=float(c_strand) / float(len(cluster)),
                    )
                )
            i = j + 1

    return KataegisReport(
        foci=foci,
        rainfall_chrom=rf_chrom,
        rainfall_pos=np.array(rf_pos, dtype=np.int64),
        rainfall_imd_bp=np.array(rf_imd, dtype=np.float64),
        apobec_enrichment=apobec_enr,
        global_tmb_per_mb=tmb,
        msi_indel_fraction=msi_frac,
    )


def summarize_signature_shift(
    mutations: Sequence[SomaticMutation],
    attributions: Mapping[str, Mapping[str, float]],
    early_clone: str = "C0",
) -> dict[str, dict[str, float]]:
    """Compare average posterior signature weights between truncal and subclonal sets."""
    trunk_sum: dict[str, float] = {}
    branch_sum: dict[str, float] = {}
    n_trunk = 0
    n_branch = 0
    for m in mutations:
        probs = attributions.get(m.mut_id)
        if not probs:
            continue
        if m.true_clone == early_clone:
            n_trunk += 1
            for k, p in probs.items():
                trunk_sum[k] = trunk_sum.get(k, 0.0) + p
        else:
            n_branch += 1
            for k, p in probs.items():
                branch_sum[k] = branch_sum.get(k, 0.0) + p
    return {
        "trunk": {k: v / max(1, n_trunk) for k, v in trunk_sum.items()},
        "subclonal": {k: v / max(1, n_branch) for k, v in branch_sum.items()},
    }


def sbs96_sub_group_totals(vector: np.ndarray) -> dict[str, float]:
    """Collapse a 96-channel vector into the 6 canonical substitution classes."""
    vec = np.asarray(vector, dtype=np.float64).ravel()
    if vec.shape[0] != 96:
        raise ValueError("Expected length-96 SBS vector")
    groups: dict[str, float] = {k: 0.0 for k in ("C>A", "C>G", "C>T", "T>A", "T>C", "T>G")}
    for idx, ch in enumerate(SBS96_CHANNELS):
        sub = ch.split("[")[1].split("]")[0]
        groups[sub] += float(vec[idx])
    return groups
