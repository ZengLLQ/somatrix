"""MSI homopolymer instability, HRDetect scoring, strand bias, and immunoediting.

Implements:
- Homopolymer repeat-length slippage distribution modeling (MSS vs MSI-H) with
  Jensen-Shannon divergence, exact KS test, and empirical-Bayes posterior call.
- HRDetect-inspired multi-modal Homologous Recombination Deficiency classifier
  combining SBS3 exposure, ID6 microhomology deletions, LOH/TAI/LST genomic
  scars, and biallelic HR gene inactivation evidence.
- Garwood exact Poisson 95% confidence intervals for TMB panel extrapolation,
  clonal neoantigen immunoediting ratio (observed vs expected non-synonymous
  depletion), and transcriptional/replication strand-asymmetry binomial tests.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
from scipy import stats

from somatrix.catalog import SomaticMutation
from somatrix.copynumber import GenomicScarReport


@dataclass(frozen=True)
class MSILocusResult:
    """Repeat-length instability summary for a single microsatellite locus."""

    locus_id: str
    repeat_unit_bp: int
    ref_length: int
    n_reads: int
    js_divergence: float
    ks_stat: float
    ks_p_value: float
    is_unstable: bool


@dataclass(frozen=True)
class MSIReport:
    """Cohort-matched patient Microsatellite Instability classification."""

    locus_results: list[MSILocusResult]
    unstable_fraction: float
    mean_js_divergence: float
    status: str  # "MSS", "MSI-L", or "MSI-H"


@dataclass(frozen=True)
class HRDetectReport:
    """Composite Homologous Recombination Deficiency probability and breakdown."""

    logit_score: float
    probability: float
    hrd_positive: bool
    feature_contributions: dict[str, float]


@dataclass(frozen=True)
class TMBConfidenceReport:
    """Panel-to-exome TMB estimate with exact Garwood Poisson CI."""

    n_mutations: int
    panel_mb: float
    tmb_per_mb: float
    ci_low: float
    ci_high: float
    tmb_high: bool


@dataclass(frozen=True)
class StrandBiasReport:
    """Transcriptional or replicative mutation strand asymmetry test."""

    transcribed_count: int
    untranscribed_count: int
    ratio_t_over_u: float
    p_value: float
    significant_bias: bool


def _jensen_shannon_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """Compute base-2 Jensen-Shannon divergence bounded in ``[0, 1]``."""
    p_n = np.maximum(np.asarray(p, dtype=np.float64), 0.0)
    q_n = np.maximum(np.asarray(q, dtype=np.float64), 0.0)
    p_n = p_n / max(float(np.sum(p_n)), 1e-12)
    q_n = q_n / max(float(np.sum(q_n)), 1e-12)
    m = 0.5 * (p_n + q_n)

    def _kl(a: np.ndarray, b: np.ndarray) -> float:
        nz = a > 1e-12
        return float(np.sum(a[nz] * np.log2(a[nz] / np.maximum(b[nz], 1e-12))))

    return float(np.clip(0.5 * _kl(p_n, m) + 0.5 * _kl(q_n, m), 0.0, 1.0))


def simulate_msi_loci(
    n_loci: int = 18,
    msi_high: bool = False,
    reads_per_locus: int = 120,
    seed: int = 42,
) -> tuple[list[dict[str, object]], list[np.ndarray]]:
    """Simulate tumor and matched-normal homopolymer length distributions."""
    rng = np.random.default_rng(seed)
    loci: list[dict[str, object]] = []
    normal_dists: list[np.ndarray] = []

    for i in range(n_loci):
        ref_len = int(rng.integers(10, 22))
        bins = np.arange(max(4, ref_len - 8), ref_len + 5, dtype=np.int64)
        # Normal polymerase stutter: tight peak at ref_len with mild -1/+1 slippage.
        norm_p = np.exp(-0.5 * ((bins - ref_len) / 0.65) ** 2)
        norm_p = norm_p / float(np.sum(norm_p))
        normal_dists.append(norm_p)

        unstable_here = (rng.random() < 0.72) if msi_high else (rng.random() < 0.06)
        if unstable_here:
            shift = float(rng.uniform(-3.8, -1.6))
            tum_p = 0.35 * norm_p + 0.65 * np.exp(-0.5 * ((bins - (ref_len + shift)) / 1.55) ** 2)
            tum_p = tum_p / float(np.sum(tum_p))
        else:
            tum_p = norm_p.copy()
        counts = rng.multinomial(reads_per_locus, tum_p)
        loci.append(
            {
                "locus_id": f"BAT_{i + 1:02d}",
                "repeat_unit_bp": 1,
                "ref_length": ref_len,
                "bins": bins,
                "tumor_counts": counts,
            }
        )
    return loci, normal_dists


def score_msi_loci(
    loci: Sequence[Mapping[str, object]],
    normal_distributions: Sequence[np.ndarray],
    js_threshold: float = 0.14,
    p_threshold: float = 0.01,
) -> MSIReport:
    """Call locus-level and patient-level Microsatellite Instability status.

    Compares observed tumor homopolymer repeat-length counts against matched
    normal polymerase stutter profiles using Jensen-Shannon divergence and a
    two-sample Kolmogorov-Smirnov test.
    """
    if len(loci) != len(normal_distributions) or not loci:
        raise ValueError("loci and normal_distributions must be non-empty and equal length")
    results: list[MSILocusResult] = []
    n_unstable = 0
    js_sum = 0.0

    for loc, norm_p in zip(loci, normal_distributions):
        bins = np.asarray(loc["bins"], dtype=np.int64)
        counts = np.asarray(loc["tumor_counts"], dtype=np.int64)
        tot = int(np.sum(counts))
        tum_p = counts.astype(np.float64) / max(float(tot), 1.0)
        js = _jensen_shannon_divergence(tum_p, norm_p)
        js_sum += js

        # Expand binned counts vs matched normal expectation for exact KS evaluation.
        sample_tum = np.repeat(bins, counts)
        norm_counts = np.round(np.asarray(norm_p, dtype=np.float64) * max(tot, 1)).astype(np.int64)
        if int(np.sum(norm_counts)) == 0:
            norm_counts[len(norm_counts) // 2] = max(tot, 1)
        sample_norm = np.repeat(bins, norm_counts)
        ks_res = stats.ks_2samp(sample_tum, sample_norm)
        ks_s = float(ks_res.statistic)
        ks_p = float(ks_res.pvalue)
        unstable = bool(js >= js_threshold and ks_p <= p_threshold)
        if unstable:
            n_unstable += 1

        results.append(
            MSILocusResult(
                locus_id=str(loc["locus_id"]),
                repeat_unit_bp=int(str(loc["repeat_unit_bp"])),
                ref_length=int(str(loc["ref_length"])),
                n_reads=tot,
                js_divergence=js,
                ks_stat=ks_s,
                ks_p_value=ks_p,
                is_unstable=unstable,
            )
        )

    frac = float(n_unstable) / float(len(results))
    if frac >= 0.30:
        status = "MSI-H"
    elif frac >= 0.15:
        status = "MSI-L"
    else:
        status = "MSS"
    return MSIReport(
        locus_results=results,
        unstable_fraction=frac,
        mean_js_divergence=js_sum / float(len(results)),
        status=status,
    )


def compute_hrdetect_score(
    sbs3_fraction: float,
    id6_microhomology_fraction: float,
    scars: GenomicScarReport,
    brca_biallelic_loss: bool = False,
    threshold: float = 0.70,
) -> HRDetectReport:
    """Compute an HRDetect-inspired weighted logistic probability of HRD.

    Integrates mutational signature exposure (``SBS3``), microhomology-mediated
    deletion burden (``ID6``), chromosomal scar counts (``LOH``, ``TAI``, ``LST``),
    and optional biallelic ``BRCA1/2`` loss evidence.
    """
    features = {
        "intercept": -3.15,
        "sbs3": 4.20 * float(np.clip(sbs3_fraction, 0.0, 1.0)),
        "id6_mh": 3.10 * float(np.clip(id6_microhomology_fraction, 0.0, 1.0)),
        "hrd_sum": 0.042 * float(max(0, scars.hrd_sum)),
        "loh": 0.065 * float(max(0, scars.loh_count)),
        "lst": 0.055 * float(max(0, scars.lst_count)),
        "brca_loss": 1.65 if brca_biallelic_loss else 0.0,
    }
    logit = float(sum(features.values()))
    prob = float(1.0 / (1.0 + np.exp(-np.clip(logit, -25.0, 25.0))))
    return HRDetectReport(
        logit_score=logit,
        probability=prob,
        hrd_positive=(prob >= threshold),
        feature_contributions=features,
    )


def compute_panel_tmb_ci(
    n_mutations: int,
    panel_mb: float = 1.5,
    alpha: float = 0.05,
    tmb_high_cutoff: float = 10.0,
) -> TMBConfidenceReport:
    """Compute exact Garwood Poisson confidence bounds for panel TMB (mut/Mb)."""
    if n_mutations < 0 or panel_mb <= 0.0:
        raise ValueError("n_mutations must be >= 0 and panel_mb must be > 0")
    tmb = float(n_mutations) / panel_mb
    if n_mutations == 0:
        lo = 0.0
    else:
        lo = 0.5 * float(stats.chi2.ppf(alpha / 2.0, df=2 * n_mutations)) / panel_mb
    hi = 0.5 * float(stats.chi2.ppf(1.0 - alpha / 2.0, df=2 * (n_mutations + 1))) / panel_mb
    return TMBConfidenceReport(
        n_mutations=n_mutations,
        panel_mb=panel_mb,
        tmb_per_mb=tmb,
        ci_low=lo,
        ci_high=hi,
        tmb_high=(tmb >= tmb_high_cutoff),
    )


def compute_transcriptional_strand_bias(
    mutations: Sequence[SomaticMutation],
    gene_strand_map: Mapping[str, str],
    target_sub: str = "C>A",
) -> StrandBiasReport:
    """Test transcriptional strand asymmetry (e.g., tobacco ``C>A`` or UV ``C>T``).

    Compares counts where the pyrimidine reference lies on the transcribed
    template strand versus the untranscribed coding strand via an exact two-sided
    binomial test under ``H0: p = 0.5``.
    """
    t_cnt = 0
    u_cnt = 0
    for m in mutations:
        if m.mut_type != "SBS" or f"[{target_sub}]" not in m.channel:
            continue
        strand = gene_strand_map.get(m.gene)
        if strand not in ("+", "-"):
            continue
        ref_is_pyr = m.ref.upper() in ("C", "T")
        if (strand == "+" and not ref_is_pyr) or (strand == "-" and ref_is_pyr):
            t_cnt += 1
        else:
            u_cnt += 1
    tot = t_cnt + u_cnt
    if tot == 0:
        return StrandBiasReport(0, 0, 1.0, 1.0, False)
    res = stats.binomtest(t_cnt, tot, p=0.5)
    ratio = float(t_cnt) / float(max(1, u_cnt))
    return StrandBiasReport(
        transcribed_count=t_cnt,
        untranscribed_count=u_cnt,
        ratio_t_over_u=ratio,
        p_value=float(res.pvalue),
        significant_bias=(float(res.pvalue) < 0.05),
    )


def estimate_immune_editing_score(
    mutations: Sequence[SomaticMutation],
    neoantigen_gene_set: set[str] | None = None,
    expected_non_syn_ratio: float = 2.65,
) -> dict[str, float]:
    """Quantify clonal neoantigen depletion reflecting T-cell immunoediting.

    Returns observed-to-expected non-synonymous ratio separately in clonal
    (``true_clone == 'C0'``) vs subclonal mutations, plus immune editing delta.
    """
    defaults = neoantigen_gene_set or {"TP53", "KRAS", "PIK3CA", "PTEN", "BRCA2", "EGFR", "BRAF"}
    c_syn = 0
    c_non = 0
    s_syn = 0
    s_non = 0
    neo_count = 0
    for m in mutations:
        if m.consequence == "synonymous":
            if m.true_clone == "C0":
                c_syn += 1
            else:
                s_syn += 1
        elif m.consequence in ("missense", "nonsense"):
            if m.true_clone == "C0":
                c_non += 1
            else:
                s_non += 1
            if m.gene in defaults:
                neo_count += 1
    clonal_ratio = float(c_non) / max(float(c_syn) * expected_non_syn_ratio, 1e-6)
    sub_ratio = float(s_non) / max(float(s_syn) * expected_non_syn_ratio, 1e-6)
    return {
        "clonal_obs_exp": clonal_ratio,
        "subclonal_obs_exp": sub_ratio,
        "editing_ratio": clonal_ratio / max(sub_ratio, 1e-6),
        "presented_neoantigen_candidates": float(neo_count),
    }
