"""Synthetic multi-region tumor, ctDNA fragmentomics, and clinical cohort simulator.

Generates internally consistent ground-truth benchmarks covering:
1. Allele-specific copy-number probe tracks with optional whole-genome doubling.
2. Multi-region clonal phylogenies obeying the infinite-sites sum rule with
   branch-specific mutational signature shifts and localized kataegis storms.
3. Cell-free DNA fragment size spectra exhibiting mononucleosomal shifting and
   10.4 bp periodic sub-nucleosomal oscillations, 4-mer end motifs, and WPS profiles.
4. Correlated right-censored clinical progression/death survival cohorts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from somatrix.catalog import (
    DBS78_CHANNELS,
    ID83_CHANNELS,
    SBS96_CHANNELS,
    ClinicalRecord,
    CopyNumberSegment,
    FragmentRecord,
    PatientCohort,
    SomaticMutation,
    TumorSample,
    load_reference_dbs_signatures,
    load_reference_id_signatures,
    load_reference_sbs_signatures,
)

# Canonical 4-mer 5' end-motif vocabularies reflecting DFFB vs DNASE1L3 cleavage.
NORMAL_END_MOTIFS: tuple[str, ...] = (
    "CCCA", "CCAG", "CCTG", "CCCG", "CCAA", "CCAT", "CCGG", "CCAC",
    "TCCA", "TCAG", "TCTG", "ACAA", "GCAG", "CCGA", "CCGC", "TCAA",
)
TUMOR_END_MOTIFS: tuple[str, ...] = (
    "AAAA", "AATA", "ATAA", "TTAA", "TATA", "AAAT", "GAAA", "CAAA",
    "CCCA", "CCAG", "AGAA", "TGAA", "TTTA", "ATTA", "AAGA", "ACAA",
)

DRIVER_GENE_POOL: tuple[str, ...] = (
    "TP53", "KRAS", "PIK3CA", "PTEN", "APC", "BRCA2", "ARID1A", "SMAD4",
    "EGFR", "BRAF", "CDKN2A", "ATM", "RB1", "FGFR3", "KMT2D", "MYC",
)


@dataclass
class SimulatedPatientData:
    """Complete ground-truth multi-region tumor dataset for validation."""

    patient_id: str
    samples: list[TumorSample]
    mutations: list[SomaticMutation]
    true_segments: list[CopyNumberSegment]
    probe_chrom: np.ndarray
    probe_pos: np.ndarray
    probe_logr: np.ndarray
    probe_baf: np.ndarray
    true_parent_map: dict[str, str | None]
    true_clone_ccf: dict[str, dict[str, float]]
    true_signatures: dict[str, dict[str, float]]
    true_wgd: bool
    true_purity: float
    true_ploidy: float
    fragments: FragmentRecord


def expected_logr_baf(
    cn_major: np.ndarray | float,
    cn_minor: np.ndarray | float,
    purity: float,
    ploidy: float,
    logr_offset: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute theoretical tumor logR and major BAF from allele-specific copy state.

    Parameters
    ----------
    cn_major : array-like or float
        Major allele integer copy number ``n_maj >= n_min``.
    cn_minor : array-like or float
        Minor allele integer copy number ``n_min >= 0``.
    purity : float
        Tumor cellularity ``rho`` in ``(0, 1]``.
    ploidy : float
        Mean tumor ploidy ``psi > 0``.
    logr_offset : float
        Global GC/library centering bias term.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Expected ``(logr, baf)`` arrays with numerical floor guarding HD states.
    """
    nmaj = np.asarray(cn_major, dtype=np.float64)
    nmin = np.asarray(cn_minor, dtype=np.float64)
    rho = float(np.clip(purity, 1e-3, 1.0))
    psi = float(max(ploidy, 0.5))
    d_tum = rho * (nmaj + nmin) + 2.0 * (1.0 - rho)
    d_mean = rho * psi + 2.0 * (1.0 - rho)
    logr = np.log2(np.maximum(d_tum, 1e-4) / max(d_mean, 1e-4)) + logr_offset
    baf = (rho * nmaj + (1.0 - rho)) / np.maximum(d_tum, 1e-4)
    return logr, np.clip(baf, 0.5, 0.999)


def _sample_beta_binomial(
    rng: np.random.Generator,
    n_trials: int,
    prob: float,
    concentration: float = 120.0,
) -> int:
    """Draw a Beta-Binomial alternate read count capturing PCR/mapping overdispersion."""
    p = float(np.clip(prob, 1e-6, 1.0 - 1e-6))
    a = max(1e-3, p * concentration)
    b = max(1e-3, (1.0 - p) * concentration)
    theta = float(rng.beta(a, b))
    return int(rng.binomial(n_trials, theta))


def simulate_copy_number_probes(
    rng: np.random.Generator,
    purity: float,
    wgd: bool = False,
    n_probes_per_seg: int = 38,
) -> tuple[list[CopyNumberSegment], np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Generate allele-specific copy-number segments and noisy probe tracks."""
    base_states: list[tuple[str, int, int, int, int]] = [
        ("chr1", 1_000_000, 45_000_000, 2, 2) if wgd else ("chr1", 1_000_000, 45_000_000, 1, 1),
        ("chr1", 45_000_001, 95_000_000, 3, 1) if wgd else ("chr1", 45_000_001, 95_000_000, 2, 1),
        ("chr2", 1_000_000, 50_000_000, 2, 0) if wgd else ("chr2", 1_000_000, 50_000_000, 1, 0),
        ("chr3", 1_000_000, 60_000_000, 4, 2) if wgd else ("chr3", 1_000_000, 60_000_000, 2, 1),
        ("chr5", 1_000_000, 55_000_000, 2, 1) if wgd else ("chr5", 1_000_000, 55_000_000, 1, 1),
        ("chr7", 1_000_000, 70_000_000, 5, 2) if wgd else ("chr7", 1_000_000, 70_000_000, 3, 1),
        ("chr8", 1_000_000, 50_000_000, 2, 2) if wgd else ("chr8", 1_000_000, 50_000_000, 1, 1),
        ("chr17", 1_000_000, 45_000_000, 2, 0) if wgd else ("chr17", 1_000_000, 45_000_000, 1, 0),
    ]
    total_len = sum(end - start for _, start, end, _, _ in base_states)
    true_ploidy = sum((nm + nn) * (end - start) for _, start, end, nm, nn in base_states) / total_len

    segments: list[CopyNumberSegment] = []
    chroms: list[str] = []
    positions: list[int] = []
    logrs: list[float] = []
    bafs: list[float] = []

    for chrom, start, end, nmaj, nmin in base_states:
        exp_lr, exp_baf = expected_logr_baf(nmaj, nmin, purity, true_ploidy)
        segments.append(
            CopyNumberSegment(
                chrom=chrom,
                start=start,
                end=end,
                logr=float(exp_lr),
                baf=float(exp_baf),
                n_probes=n_probes_per_seg,
                cn_major=nmaj,
                cn_minor=nmin,
            )
        )
        pos_grid = np.linspace(start, end, n_probes_per_seg, dtype=np.int64)
        noisy_lr = float(exp_lr) + rng.normal(0.0, 0.09, size=n_probes_per_seg)
        # Inject rare heavy-tailed probe outliers to test robust Student-t likelihood.
        outlier_idx = rng.random(n_probes_per_seg) < 0.03
        noisy_lr[outlier_idx] += rng.normal(0.0, 0.65, size=int(np.sum(outlier_idx)))
        signs = rng.choice([-1.0, 1.0], size=n_probes_per_seg)
        centered = 0.5 + signs * (float(exp_baf) - 0.5)
        noisy_baf = np.clip(centered + rng.normal(0.0, 0.035, size=n_probes_per_seg), 0.01, 0.99)
        chroms.extend([chrom] * n_probes_per_seg)
        positions.extend(pos_grid.tolist())
        logrs.extend(noisy_lr.tolist())
        bafs.extend(noisy_baf.tolist())

    return (
        segments,
        np.array(chroms, dtype=object),
        np.array(positions, dtype=np.int64),
        np.array(logrs, dtype=np.float64),
        np.array(bafs, dtype=np.float64),
        float(true_ploidy),
    )


def fragment_size_templates() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return physical insert-size bins (50..450 bp) and normal/tumor densities.

    Models mononucleosomal peak compaction (166 bp normal vs 143 bp tumor),
    dinucleosomal shoulder (328 bp vs 295 bp), and 10.4 bp helical cleavage
    ripples on the sub-nucleosomal left flank.
    """
    sizes = np.arange(50, 451, dtype=np.float64)
    ripple = 0.14 * np.exp(-np.maximum(0.0, sizes - 105.0) / 38.0) * (
        0.5 + 0.5 * np.cos(2.0 * np.pi * (sizes - 104.0) / 10.4)
    )
    normal = (
        0.82 * np.exp(-0.5 * ((sizes - 166.0) / 15.0) ** 2)
        + 0.11 * np.exp(-0.5 * ((sizes - 328.0) / 28.0) ** 2)
        + 0.06 * np.exp(-0.5 * ((sizes - 144.0) / 22.0) ** 2)
        + 0.03 * ripple
    )
    tumor = (
        0.64 * np.exp(-0.5 * ((sizes - 143.0) / 18.0) ** 2)
        + 0.20 * np.exp(-0.5 * ((sizes - 118.0) / 21.0) ** 2)
        + 0.09 * np.exp(-0.5 * ((sizes - 295.0) / 30.0) ** 2)
        + 0.18 * ripple
    )
    normal = normal / float(np.sum(normal))
    tumor = tumor / float(np.sum(tumor))
    return sizes, normal, tumor


def simulate_ctdna_fragments(
    seed: int = 42,
    tumor_fraction: float = 0.12,
    n_fragments: int = 25000,
    sample_id: str = "CFDNA_T0",
    time_day: float = 0.0,
) -> FragmentRecord:
    """Simulate plasma cell-free DNA fragment lengths, 4-mer motifs, and WPS."""
    rng = np.random.default_rng(seed)
    tf = float(np.clip(tumor_fraction, 0.0, 1.0))
    sizes, f_norm, f_tum = fragment_size_templates()
    mix_p = tf * f_tum + (1.0 - tf) * f_norm
    mix_p = mix_p / float(np.sum(mix_p))
    lengths = rng.choice(sizes.astype(np.int64), size=n_fragments, p=mix_p)

    # 4-mer 5' end motifs: DFFB CCCA-dominated normal vs diverse DNASE1L3-loss tumor.
    norm_weights = np.array([0.22, 0.14, 0.11, 0.09, 0.07, 0.06, 0.05, 0.04,
                             0.04, 0.04, 0.03, 0.03, 0.02, 0.02, 0.02, 0.02])
    tum_weights = np.full(len(TUMOR_END_MOTIFS), 1.0 / len(TUMOR_END_MOTIFS))
    n_tum = int(round(n_fragments * tf))
    n_norm = n_fragments - n_tum
    motifs_n = rng.choice(NORMAL_END_MOTIFS, size=min(n_norm, 4000), p=norm_weights)
    motifs_t = rng.choice(TUMOR_END_MOTIFS, size=min(n_tum, 4000), p=tum_weights)
    motifs = np.concatenate([motifs_n, motifs_t])
    rng.shuffle(motifs)

    # Synthetic Windowed Protection Score across -1000..+1000 bp relative to TSS/dyads.
    wps_pos = np.arange(-1000, 1001, 20, dtype=np.int64)
    # Normal cfDNA shows strong ~190 bp nucleosome phasing; tumor shifts/dampens near TSS.
    normal_wps = 0.65 * np.cos(2.0 * np.pi * wps_pos / 190.0) * np.exp(-np.abs(wps_pos) / 1400.0)
    tss_dip = -0.75 * np.exp(-0.5 * (wps_pos / 95.0) ** 2)
    tumor_wps = (
        0.40 * np.cos(2.0 * np.pi * (wps_pos - 22.0) / 178.0) * np.exp(-np.abs(wps_pos) / 1200.0)
        + 0.45 * tss_dip
    )
    wps_vals = (
        (1.0 - tf) * (normal_wps + tss_dip)
        + tf * tumor_wps
        + rng.normal(0.0, 0.08, size=len(wps_pos))
    )

    return FragmentRecord(
        sample_id=sample_id,
        lengths=lengths,
        end_motifs=tuple(str(m) for m in motifs.tolist()),
        wps_positions=wps_pos,
        wps_values=wps_vals,
        true_tumor_fraction=tf,
        time_day=time_day,
    )


def simulate_patient_tumor(
    patient_id: str = "PAT_001",
    seed: int = 42,
    n_regions: int = 3,
    n_mutations: int = 260,
    mean_depth: int = 160,
    purity: float = 0.72,
    wgd: bool = False,
    add_kataegis: bool = True,
    tumor_fraction: float = 0.14,
) -> SimulatedPatientData:
    """Generate a coherent multi-region tumor with phylogeny, CN, signatures, and ctDNA.

    The default 4-clone branching topology is ``C0 -> {C1, C2}`` and ``C1 -> C3``,
    with sample prevalence weights drawn to obey the infinite-sites sum rule
    strictly in every biopsy region.
    """
    rng = np.random.default_rng(seed)
    n_reg = max(2, n_regions)
    sample_ids = [f"R{i + 1}" for i in range(n_reg)]
    sbs_ref = load_reference_sbs_signatures()

    segs, p_chrom, p_pos, p_logr, p_baf, true_ploidy = simulate_copy_number_probes(
        rng, purity=purity, wgd=wgd
    )

    parent_map: dict[str, str | None] = {
        "C0": None,
        "C1": "C0",
        "C2": "C0",
        "C3": "C1",
    }
    # Sample clone prevalences obeying strict sum rule: C1 + C2 <= 1, C3 <= C1.
    true_ccf: dict[str, dict[str, float]] = {c: {} for c in parent_map}
    for s_idx, sid in enumerate(sample_ids):
        if s_idx == 0:
            c1, c2, c3 = 0.62, 0.26, 0.34
        elif s_idx == 1:
            c1, c2, c3 = 0.32, 0.56, 0.11
        else:
            c1 = float(rng.uniform(0.35, 0.55))
            c2 = float(rng.uniform(0.15, max(0.20, 0.90 - c1)))
            c3 = float(rng.uniform(0.08, c1 * 0.72))
        true_ccf["C0"][sid] = 1.0
        true_ccf["C1"][sid] = round(c1, 3)
        true_ccf["C2"][sid] = round(c2, 3)
        true_ccf["C3"][sid] = round(c3, 3)

    # Branch-specific signature shifts: aging trunk -> APOBEC / HRD subclones.
    clone_sigs: dict[str, dict[str, float]] = {
        "C0": {"SBS1": 0.45, "SBS5": 0.40, "SBS3": 0.15},
        "C1": {"SBS2": 0.48, "SBS13": 0.32, "SBS5": 0.20},
        "C2": {"SBS3": 0.55, "SBS1": 0.20, "SBS18": 0.25},
        "C3": {"SBS2": 0.40, "SBS13": 0.25, "SBS17b": 0.35},
    }
    clone_weights = np.array([0.42, 0.24, 0.20, 0.14])
    clone_names = ["C0", "C1", "C2", "C3"]
    clone_counts = rng.multinomial(n_mutations, clone_weights)

    mutations: list[SomaticMutation] = []
    mut_counter = 0
    for c_name, n_c in zip(clone_names, clone_counts):
        sig_mix = clone_sigs[c_name]
        sig_keys = list(sig_mix.keys())
        sig_probs = np.array([sig_mix[k] for k in sig_keys], dtype=np.float64)
        sig_probs = sig_probs / float(np.sum(sig_probs))

        for local_i in range(int(n_c)):
            mut_counter += 1
            chosen_sig = str(rng.choice(sig_keys, p=sig_probs))
            chan = str(rng.choice(SBS96_CHANNELS, p=sbs_ref[chosen_sig]))
            ref_b = chan[2]
            alt_b = chan[4]

            seg = segs[int(rng.integers(0, len(segs)))]
            pos = int(rng.integers(seg.start, seg.end))
            nmaj, nmin = seg.cn_major, seg.cn_minor
            mult = 1
            if c_name == "C0" and nmaj >= 2 and rng.random() < 0.55:
                mult = nmaj

            is_driver = local_i < 2 and c_name in ("C0", "C1", "C2")
            gene = DRIVER_GENE_POOL[(mut_counter - 1) % len(DRIVER_GENE_POOL)] if is_driver else (
                f"PASS{mut_counter % 40:02d}"
            )
            cons = "missense" if is_driver else str(
                rng.choice(["synonymous", "missense", "nonsense"], p=[0.48, 0.44, 0.08])
            )

            ref_c: dict[str, int] = {}
            alt_c: dict[str, int] = {}
            for sid in sample_ids:
                dp = max(40, int(rng.poisson(mean_depth)))
                phi = true_ccf[c_name][sid]
                denom = purity * (nmaj + nmin) + 2.0 * (1.0 - purity)
                exp_vaf = (purity * phi * mult) / denom
                # Small sequencing error floor for absent clones.
                exp_vaf = max(exp_vaf, 0.001)
                ac = _sample_beta_binomial(rng, dp, exp_vaf, concentration=140.0)
                ref_c[sid] = dp - ac
                alt_c[sid] = ac

            mutations.append(
                SomaticMutation(
                    mut_id=f"M{mut_counter:04d}",
                    chrom=seg.chrom,
                    pos=pos,
                    ref=ref_b,
                    alt=alt_b,
                    channel=chan,
                    mut_type="SBS",
                    gene=gene,
                    consequence=cons,
                    is_driver=is_driver,
                    ref_counts=ref_c,
                    alt_counts=alt_c,
                    cn_major=nmaj,
                    cn_minor=nmin,
                    multiplicity=mult,
                    true_clone=c_name,
                    true_signature=chosen_sig,
                )
            )

    # Inject a localized chr8 APOBEC kataegis storm (tightly clustered T[C>T]W / T[C>G]W).
    if add_kataegis:
        kata_start = 24_000_000
        for k_i in range(14):
            mut_counter += 1
            kata_start += int(rng.integers(120, 620))
            sig_name = "SBS2" if rng.random() < 0.6 else "SBS13"
            chan = "T[C>T]A" if sig_name == "SBS2" else "T[C>G]A"
            ref_c = {}
            alt_c = {}
            for sid in sample_ids:
                dp = max(40, int(rng.poisson(mean_depth)))
                phi = true_ccf["C1"][sid]
                exp_vaf = max(0.001, (purity * phi) / 2.0)
                ac = _sample_beta_binomial(rng, dp, exp_vaf, concentration=130.0)
                ref_c[sid] = dp - ac
                alt_c[sid] = ac
            mutations.append(
                SomaticMutation(
                    mut_id=f"K{k_i + 1:03d}",
                    chrom="chr8",
                    pos=kata_start,
                    ref="C",
                    alt=chan[4],
                    channel=chan,
                    mut_type="SBS",
                    gene="KAT_LOCUS",
                    consequence="synonymous",
                    is_driver=False,
                    ref_counts=ref_c,
                    alt_counts=alt_c,
                    cn_major=2 if wgd else 1,
                    cn_minor=2 if wgd else 1,
                    multiplicity=1,
                    true_clone="C1",
                    true_signature=sig_name,
                )
            )

    samples: list[TumorSample] = []
    for sid in sample_ids:
        agg_sig: dict[str, float] = {}
        for c_name, w in zip(clone_names, clone_weights):
            c_weight = w * true_ccf[c_name][sid]
            for s_name, s_frac in clone_sigs[c_name].items():
                agg_sig[s_name] = agg_sig.get(s_name, 0.0) + c_weight * s_frac
        tot_sig = sum(agg_sig.values()) or 1.0
        samples.append(
            TumorSample(
                sample_id=sid,
                purity=purity,
                ploidy=true_ploidy,
                clone_prevalences={c: true_ccf[c][sid] for c in clone_names},
                signature_exposures={k: v / tot_sig for k, v in agg_sig.items()},
            )
        )

    fragments = simulate_ctdna_fragments(
        seed=seed + 101,
        tumor_fraction=tumor_fraction,
        sample_id=f"{patient_id}_CFDNA",
    )

    return SimulatedPatientData(
        patient_id=patient_id,
        samples=samples,
        mutations=mutations,
        true_segments=segs,
        probe_chrom=p_chrom,
        probe_pos=p_pos,
        probe_logr=p_logr,
        probe_baf=p_baf,
        true_parent_map=parent_map,
        true_clone_ccf=true_ccf,
        true_signatures=clone_sigs,
        true_wgd=wgd,
        true_purity=purity,
        true_ploidy=true_ploidy,
        fragments=fragments,
    )


def simulate_signature_count_matrix(
    active_signatures: Sequence[str] = ("SBS1", "SBS2", "SBS3", "SBS5"),
    n_samples: int = 24,
    mean_mutations: int = 450,
    seed: int = 7,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Simulate an SBS96 sample-by-channel count matrix from known signatures.

    Returns ``(counts, true_exposures, sig_names)`` where ``counts`` has shape
    ``(n_samples, 96)`` and ``true_exposures`` has shape ``(n_samples, K)``.
    """
    rng = np.random.default_rng(seed)
    catalog = load_reference_sbs_signatures()
    sig_names = list(active_signatures)
    w_true = np.column_stack([catalog[name] for name in sig_names])  # (96, K)
    k = len(sig_names)
    alpha = np.full(k, 0.7, dtype=np.float64)
    props = rng.dirichlet(alpha, size=n_samples)
    totals = np.maximum(120, rng.poisson(mean_mutations, size=n_samples))
    exposures = props * totals[:, None]
    rates = exposures @ w_true.T
    counts = rng.poisson(rates)
    return counts.astype(np.float64), exposures, sig_names


def simulate_dbs_id_counts(
    n_samples: int = 12,
    seed: int = 13,
) -> tuple[np.ndarray, np.ndarray, tuple[str, ...], tuple[str, ...]]:
    """Simulate matched DBS78 and ID83 mutation count matrices."""
    rng = np.random.default_rng(seed)
    dbs_cat = load_reference_dbs_signatures()
    id_cat = load_reference_id_signatures()
    dbs_names = list(dbs_cat.keys())
    id_names = list(id_cat.keys())
    w_dbs = np.column_stack([dbs_cat[n] for n in dbs_names])
    w_id = np.column_stack([id_cat[n] for n in id_names])
    dbs_exp = rng.dirichlet(np.ones(len(dbs_names)), size=n_samples) * 45.0
    id_exp = rng.dirichlet(np.ones(len(id_names)), size=n_samples) * 65.0
    dbs_counts = rng.poisson(dbs_exp @ w_dbs.T).astype(np.float64)
    id_counts = rng.poisson(id_exp @ w_id.T).astype(np.float64)
    return dbs_counts, id_counts, DBS78_CHANNELS, ID83_CHANNELS


def simulate_clinical_cohort(
    n_patients: int = 240,
    seed: int = 42,
    max_follow_up: float = 48.0,
) -> PatientCohort:
    """Simulate a Weibull proportional-hazards oncology cohort with competing risks.

    Generates progression (``event_type=1``), non-cancer death (``event_type=2``),
    and independent right censoring (``event=0``) driven by ctDNA fraction, HRD,
    MATH heterogeneity, WGD status, TMB, age, and adaptive vs standard therapy.
    """
    rng = np.random.default_rng(seed)
    records: list[ClinicalRecord] = []
    # True log hazard ratios for cancer progression.
    betas = {
        "treatment_arm": -0.62,  # adaptive/ctDNA-guided therapy benefit
        "ctdna_tf": 3.40,
        "hrd_score": 0.015,
        "math_score": 1.10,
        "wgd_status": 0.45,
        "tmb": -0.020,
        "age_scaled": 0.18,
    }
    shape_k = 1.45
    scale_lam = 0.032

    for i in range(n_patients):
        arm = int(i % 2)
        ctdna_tf = float(np.clip(rng.beta(1.8, 12.0), 0.001, 0.55))
        tmb = float(np.clip(rng.lognormal(2.1, 0.65), 0.5, 65.0))
        hrd = float(np.clip(rng.normal(38.0, 18.0), 2.0, 95.0))
        math_s = float(np.clip(rng.normal(0.42, 0.15), 0.10, 0.90))
        wgd_s = int(rng.random() < 0.34)
        age_z = float(rng.normal(0.0, 1.0))

        eta = (
            betas["treatment_arm"] * arm
            + betas["ctdna_tf"] * ctdna_tf
            + betas["hrd_score"] * (hrd - 38.0)
            + betas["math_score"] * (math_s - 0.42)
            + betas["wgd_status"] * wgd_s
            + betas["tmb"] * (tmb - 8.0)
            + betas["age_scaled"] * age_z
        )
        u1 = max(1e-9, float(rng.random()))
        t_prog = ((-np.log(u1)) / (scale_lam * np.exp(eta))) ** (1.0 / shape_k)
        # Competing event: non-progression death hazard.
        t_comp = float(rng.exponential(scale=78.0))
        t_cens = float(rng.uniform(14.0, max_follow_up))
        t_obs = min(t_prog, t_comp, t_cens, max_follow_up)

        if t_obs == t_prog and t_prog <= max_follow_up:
            event, ev_type = 1, 1
        elif t_obs == t_comp and t_comp <= max_follow_up:
            event, ev_type = 1, 2
        else:
            event, ev_type = 0, 0

        records.append(
            ClinicalRecord(
                patient_id=f"ONC_{i + 1:04d}",
                time=round(float(max(0.1, t_obs)), 3),
                event=event,
                event_type=ev_type,
                treatment_arm=arm,
                ctdna_tf=round(ctdna_tf, 5),
                tmb=round(tmb, 3),
                hrd_score=round(hrd, 2),
                math_score=round(math_s, 4),
                wgd_status=wgd_s,
                age_scaled=round(age_z, 4),
            )
        )

    return PatientCohort(
        records=records,
        metadata={
            "true_beta_treatment": betas["treatment_arm"],
            "true_beta_ctdna_tf": betas["ctdna_tf"],
            "true_beta_wgd": betas["wgd_status"],
            "true_weibull_shape": shape_k,
        },
    )
