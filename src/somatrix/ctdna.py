"""Cell-free DNA fragmentomics, tumor-fraction deconvolution, PK shedding, and MRD.

Implements:
- DELFI-style short-to-long fragment ratio (90-150 / 151-220 bp), 10.4 bp
  helical periodicity FFT power, Windowed Protection Score (WPS) dyad-periodicity
  metrics, and 4-mer 5' end-motif Shannon entropy (Motif Diversity Score, MDS).
- Constrained NNLS insert-size deconvolution + motif likelihood tumor-fraction
  estimation.
- Coupled tumor-burden shedding and two-compartment plasma ctDNA PK ODE solver.
- Tumor-informed Minimal Residual Disease (MRD) exact Binomial log-likelihood
  ratio testing with profile-likelihood 95% confidence intervals, duplex vs
  standard LoD95 sensitivity curves, and longitudinal SPRT/EWMA molecular
  relapse lead-time detection.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy import integrate, optimize, stats

from somatrix.catalog import FragmentRecord
from somatrix.simulator import fragment_size_templates


@dataclass(frozen=True)
class FragmentomicsProfile:
    """Extracted cell-free DNA fragmentation, periodicity, motif, and WPS features."""

    sample_id: str
    short_to_long_ratio: float
    modal_length_bp: int
    sub_nucleosomal_fraction: float
    periodicity_10p4bp_power: float
    wps_periodicity_bp: float
    wps_tss_depth: float
    motif_diversity_score: float
    ccca_fraction: float
    size_bins: np.ndarray
    observed_density: np.ndarray
    estimated_tumor_fraction: float
    nnls_r2: float


@dataclass(frozen=True)
class MRDCallResult:
    """Tumor-informed liquid biopsy Minimal Residual Disease calling summary."""

    detected: bool
    llr_stat: float
    p_value: float
    tumor_fraction_mle: float
    ci_low: float
    ci_high: float
    total_alt_reads: int
    total_depth: int
    n_mutations_tracked: int
    error_rate: float


@dataclass(frozen=True)
class CtDNAPKResult:
    """Coupled tumor-volume shedding and plasma ctDNA clearance trajectory."""

    times_day: np.ndarray
    tumor_cells: np.ndarray
    plasma_ctdna_ng_ml: np.ndarray
    peripheral_ctdna_ng_ml: np.ndarray
    ctdna_vaf: np.ndarray
    molecular_relapse_day: float | None
    radiographic_relapse_day: float | None
    lead_time_days: float


@dataclass(frozen=True)
class RelapseAlertResult:
    """Sequential longitudinal molecular relapse test over serial ctDNA draws."""

    times_day: np.ndarray
    observed_tf: np.ndarray
    ewma_values: np.ndarray
    sprt_llr: np.ndarray
    alert_day: float | None
    alert_triggered: bool


def analyze_fragmentomics(record: FragmentRecord) -> FragmentomicsProfile:
    """Extract fragmentomic biomarkers and estimate tumor fraction via NNLS."""
    sizes, f_norm, f_tum = fragment_size_templates()
    edges = np.arange(49.5, 451.5, 1.0)
    hist, _ = np.histogram(record.lengths, bins=edges)
    tot = float(np.sum(hist))
    density = hist.astype(np.float64) / max(tot, 1.0)

    short_mask = (sizes >= 90.0) & (sizes <= 150.0)
    long_mask = (sizes >= 151.0) & (sizes <= 220.0)
    sub_mask = sizes <= 150.0
    short_sum = float(np.sum(density[short_mask]))
    long_sum = float(np.sum(density[long_mask]))
    s2l = short_sum / max(long_sum, 1e-9)
    sub_frac = float(np.sum(density[sub_mask]))
    modal_bp = int(sizes[int(np.argmax(density))])

    # 10.4 bp helical cleavage periodicity FFT over detrended 80..155 bp window.
    win_mask = (sizes >= 80.0) & (sizes <= 155.0)
    win = density[win_mask]
    x_w = np.arange(len(win), dtype=np.float64)
    poly = np.polyfit(x_w, win, deg=3)
    detrend = win - np.polyval(poly, x_w)
    fft_vals = np.abs(np.fft.rfft(detrend * np.hanning(len(detrend)))) ** 2
    freqs = np.fft.rfftfreq(len(detrend), d=1.0)
    # 10.4 bp corresponds to frequency ~0.0962 cycles/bp.
    band = (freqs >= 0.080) & (freqs <= 0.115)
    tot_pow = float(np.sum(fft_vals[1:])) + 1e-12
    p10p4 = float(np.sum(fft_vals[band]) / tot_pow) if np.any(band) else 0.0

    # WPS nucleosome spacing via autocorrelation peak between 150 and 230 bp.
    wps_v = np.asarray(record.wps_values, dtype=np.float64)
    wps_p = np.asarray(record.wps_positions, dtype=np.int64)
    step_bp = float(np.median(np.diff(wps_p))) if len(wps_p) > 1 else 20.0
    centered = wps_v - float(np.mean(wps_v))
    ac = np.correlate(centered, centered, mode="full")[len(centered) - 1:]
    min_lag = max(1, int(round(140.0 / max(step_bp, 1.0))))
    max_lag = min(len(ac) - 1, int(round(240.0 / max(step_bp, 1.0))))
    if max_lag > min_lag:
        best_lag = min_lag + int(np.argmax(ac[min_lag: max_lag + 1]))
        wps_period = float(best_lag * step_bp)
    else:
        wps_period = 190.0
    tss_mask = np.abs(wps_p) <= 100
    wps_tss_depth = float(np.mean(wps_v[tss_mask])) if np.any(tss_mask) else 0.0

    # 4-mer 5' end-motif diversity score (normalized Shannon entropy over 256 4-mers).
    motifs = record.end_motifs
    if motifs:
        counts: dict[str, int] = {}
        for m in motifs:
            counts[m] = counts.get(m, 0) + 1
        probs = np.array(list(counts.values()), dtype=np.float64) / float(len(motifs))
        mds = float(-np.sum(probs * np.log(np.maximum(probs, 1e-12))) / np.log(256.0))
        ccca_frac = float(counts.get("CCCA", 0)) / float(len(motifs))
    else:
        mds = 0.0
        ccca_frac = 0.0

    tf_est, nnls_r2 = estimate_ctdna_tumor_fraction(density, f_norm, f_tum)
    return FragmentomicsProfile(
        sample_id=record.sample_id,
        short_to_long_ratio=s2l,
        modal_length_bp=modal_bp,
        sub_nucleosomal_fraction=sub_frac,
        periodicity_10p4bp_power=p10p4,
        wps_periodicity_bp=wps_period,
        wps_tss_depth=wps_tss_depth,
        motif_diversity_score=mds,
        ccca_fraction=ccca_frac,
        size_bins=sizes,
        observed_density=density,
        estimated_tumor_fraction=tf_est,
        nnls_r2=nnls_r2,
    )


def estimate_ctdna_tumor_fraction(
    observed_density: np.ndarray,
    normal_template: np.ndarray | None = None,
    tumor_template: np.ndarray | None = None,
) -> tuple[float, float]:
    """Deconvolve observed insert-size density as ``theta * f_tum + (1-theta) * f_norm``.

    Solves constrained NNLS projected onto the 2-component simplex and reports
    ``(tumor_fraction, r_squared)``.
    """
    if normal_template is None or tumor_template is None:
        _, f_norm, f_tum = fragment_size_templates()
    else:
        f_norm = np.asarray(normal_template, dtype=np.float64)
        f_tum = np.asarray(tumor_template, dtype=np.float64)
    y = np.asarray(observed_density, dtype=np.float64).ravel()
    design = np.column_stack([f_tum, f_norm])
    coef, _ = optimize.nnls(design, y)
    tot = float(np.sum(coef))
    if tot <= 1e-12:
        return 0.0, 0.0
    theta = float(np.clip(coef[0] / tot, 0.0, 1.0))
    pred = theta * f_tum + (1.0 - theta) * f_norm
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - float(np.mean(y))) ** 2)) + 1e-12
    return theta, float(max(0.0, 1.0 - ss_res / ss_tot))


def evaluate_mrd_calling(
    alt_counts: Sequence[int] | np.ndarray,
    depths: Sequence[int] | np.ndarray,
    error_rate: float = 1e-4,
    alpha_sig: float = 0.005,
    clonal_ploidy_factor: float = 0.5,
) -> MRDCallResult:
    """Perform exact tumor-informed MRD log-likelihood ratio test across panel loci.

    Tests ``H0: theta = 0`` (sequencing error only ``p0 = error_rate``) against
    ``H1: theta > 0`` where expected locus frequency is
    ``p(theta) = error_rate * (1 - theta) + clonal_ploidy_factor * theta``
    with profile-likelihood 95% CI (``delta logL = 1.92``).
    """
    alts = np.asarray(alt_counts, dtype=np.int64)
    dps = np.asarray(depths, dtype=np.int64)
    if alts.shape != dps.shape or alts.size == 0:
        raise ValueError("alt_counts and depths must be non-empty arrays of identical shape")
    tot_alt = int(np.sum(alts))
    tot_dp = int(np.sum(dps))
    eps = float(np.clip(error_rate, 1e-7, 0.05))
    factor = float(np.clip(clonal_ploidy_factor, 0.05, 1.0))

    def _ll(theta: float) -> float:
        p = float(np.clip(eps + (factor - eps) * theta, 1e-8, 1.0 - 1e-8))
        return float(np.sum(stats.binom.logpmf(alts, dps, p)))

    ll_0 = _ll(0.0)
    res = optimize.minimize_scalar(
        lambda t: -_ll(float(t)), bounds=(0.0, 0.8), method="bounded"
    )
    theta_mle = float(np.clip(res.x, 0.0, 0.8))
    ll_1 = _ll(theta_mle)
    llr = max(0.0, 2.0 * (ll_1 - ll_0))
    # 50:50 boundary mixture chi2(0) + chi2(1) one-sided p-value.
    p_val = 0.5 * float(1.0 - stats.chi2.cdf(llr, df=1)) if llr > 0.0 else 1.0

    # Profile-likelihood 95% CI.
    grid = np.concatenate([
        np.array([0.0]),
        np.geomspace(1e-6, 0.5, 220),
    ])
    lls = np.array([_ll(float(t)) for t in grid], dtype=np.float64)
    ok = grid[lls >= (ll_1 - 1.9207)]
    ci_lo = float(ok[0]) if len(ok) else theta_mle
    ci_hi = float(ok[-1]) if len(ok) else theta_mle

    return MRDCallResult(
        detected=(p_val < alpha_sig),
        llr_stat=llr,
        p_value=p_val,
        tumor_fraction_mle=theta_mle,
        ci_low=ci_lo,
        ci_high=ci_hi,
        total_alt_reads=tot_alt,
        total_depth=tot_dp,
        n_mutations_tracked=int(alts.size),
        error_rate=eps,
    )


def compute_mrd_lod95(
    n_mutations: int,
    depth_per_locus: int,
    error_rate: float = 1e-4,
    alpha_sig: float = 0.005,
    clonal_ploidy_factor: float = 0.5,
) -> float:
    """Compute analytical Limit of Detection (95% sensitivity) tumor fraction.

    Uses the exact Poisson sum across ``M * D`` informative DNA molecules:
    finds the minimal calling threshold ``k_crit`` with false-positive rate
    ``<= alpha_sig``, then solves ``P(Pois(lam_1(theta)) >= k_crit) = 0.95``.
    """
    total_molecules = float(max(1, n_mutations) * max(1, depth_per_locus))
    lam_0 = total_molecules * max(error_rate, 1e-8)
    # Smallest integer k_crit with P(Pois(lam_0) >= k_crit) <= alpha_sig.
    k_crit = int(stats.poisson.isf(alpha_sig, lam_0)) + 1
    k_crit = max(1, k_crit)

    def _sensitivity(tf: float) -> float:
        p = max(error_rate, 1e-8) + clonal_ploidy_factor * tf
        return float(stats.poisson.sf(k_crit - 1, total_molecules * p))

    if _sensitivity(1e-6) >= 0.95:
        return 1e-6
    hi = 0.25
    while _sensitivity(hi) < 0.95 and hi < 0.95:
        hi = min(0.95, hi * 2.0)
    if _sensitivity(hi) < 0.95:
        return hi
    root = optimize.brentq(lambda t: _sensitivity(float(t)) - 0.95, 1e-7, hi, xtol=1e-7)
    return float(root)


def simulate_ctdna_pk(
    days: float = 360.0,
    n_points: int = 181,
    n0_cells: float = 1e7,
    net_growth_rate: float = 0.022,
    carrying_cap: float = 2e11,
    apoptosis_rate: float = 0.06,
    shed_pg_per_cell: float = 0.006,
    plasma_half_life_hr: float = 1.6,
    v_plasma_ml: float = 3000.0,
    normal_cfdna_ng_ml: float = 8.0,
    mol_detection_tf: float = 0.0008,
    rad_detection_cells: float = 1e9,
) -> CtDNAPKResult:
    """Simulate two-compartment plasma ctDNA shedding and clearance ODEs.

    Couples logistic tumor cell growth ``N(t)`` to apoptotic DNA shedding into
    plasma compartment ``C_p`` (ng/mL) with reversible tissue exchange ``C_t``
    and rapid renal/hepatic elimination (``t_1/2 ~ 1.6 hr``). Returns molecular
    vs radiographic relapse lead time in days.
    """
    t_eval = np.linspace(0.0, days, n_points)
    k_el = float(np.log(2.0) / max(plasma_half_life_hr / 24.0, 1e-3))  # 1/day
    k_12 = 1.4
    k_21 = 0.85

    def _rhs(_t: float, y: np.ndarray) -> np.ndarray:
        n_cell = max(0.0, y[0])
        c_p = max(0.0, y[1])
        c_t = max(0.0, y[2])
        d_n = net_growth_rate * n_cell * (1.0 - n_cell / carrying_cap)
        # ng/mL per day shed into plasma volume from dying tumor cells.
        shed_ng = apoptosis_rate * n_cell * (shed_pg_per_cell * 1e-3)
        r_in = shed_ng / v_plasma_ml
        d_cp = r_in - (k_el + k_12) * c_p + k_21 * c_t
        d_ct = k_12 * c_p - k_21 * c_t
        return np.array([d_n, d_cp, d_ct], dtype=np.float64)

    # Quasi-steady initial plasma/tissue ctDNA concentration at t = 0.
    r0 = apoptosis_rate * n0_cells * (shed_pg_per_cell * 1e-3) / v_plasma_ml
    cp0 = r0 / k_el
    ct0 = (k_12 / k_21) * cp0
    sol = integrate.solve_ivp(
        _rhs, (0.0, days), np.array([n0_cells, cp0, ct0]), t_eval=t_eval, method="Radau",
        rtol=1e-7, atol=1e-10,
    )
    n_arr = np.maximum(0.0, sol.y[0])
    cp_arr = np.maximum(0.0, sol.y[1])
    ct_arr = np.maximum(0.0, sol.y[2])
    tf_arr = cp_arr / (cp_arr + normal_cfdna_ng_ml)
    vaf_arr = 0.5 * tf_arr

    mol_idx = np.where(tf_arr >= mol_detection_tf)[0]
    rad_idx = np.where(n_arr >= rad_detection_cells)[0]
    mol_day = float(t_eval[mol_idx[0]]) if mol_idx.size > 0 else None
    rad_day = float(t_eval[rad_idx[0]]) if rad_idx.size > 0 else None
    lead = (rad_day - mol_day) if (mol_day is not None and rad_day is not None) else 0.0

    return CtDNAPKResult(
        times_day=t_eval,
        tumor_cells=n_arr,
        plasma_ctdna_ng_ml=cp_arr,
        peripheral_ctdna_ng_ml=ct_arr,
        ctdna_vaf=vaf_arr,
        molecular_relapse_day=mol_day,
        radiographic_relapse_day=rad_day,
        lead_time_days=float(lead),
    )


def detect_molecular_relapse(
    times_day: Sequence[float] | np.ndarray,
    observed_tf: Sequence[float] | np.ndarray,
    baseline_tf: float = 0.0004,
    relapse_tf: float = 0.0040,
    sigma_tf: float = 0.0012,
    ewma_lambda: float = 0.35,
    sprt_threshold: float = 3.5,
) -> RelapseAlertResult:
    """Detect longitudinal molecular relapse using EWMA and Gaussian SPRT.

    Combines an exponentially weighted moving average smoother with a one-sided
    Sequential Probability Ratio Test comparing ``H0: mu = baseline_tf`` against
    ``H1: mu = relapse_tf``.
    """
    t = np.asarray(times_day, dtype=np.float64)
    y = np.asarray(observed_tf, dtype=np.float64)
    n = len(y)
    ewma = np.zeros(n, dtype=np.float64)
    sprt = np.zeros(n, dtype=np.float64)
    var = max(sigma_tf ** 2, 1e-10)
    alert_day: float | None = None

    for i in range(n):
        prev_e = baseline_tf if i == 0 else ewma[i - 1]
        ewma[i] = ewma_lambda * y[i] + (1.0 - ewma_lambda) * prev_e
        step_llr = ((relapse_tf - baseline_tf) / var) * (
            y[i] - 0.5 * (relapse_tf + baseline_tf)
        )
        prev_s = 0.0 if i == 0 else sprt[i - 1]
        # Page's CUSUM/SPRT reflection at 0 preserves fast sensitivity after nadir.
        sprt[i] = max(0.0, prev_s + step_llr)
        if alert_day is None and sprt[i] >= sprt_threshold:
            alert_day = float(t[i])

    return RelapseAlertResult(
        times_day=t,
        observed_tf=y,
        ewma_values=ewma,
        sprt_llr=sprt,
        alert_day=alert_day,
        alert_triggered=(alert_day is not None),
    )
