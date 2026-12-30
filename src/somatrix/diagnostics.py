"""Mathematical conservation checks, numerical invariant audit, and benchmarks."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from somatrix.catalog import (
    DBS78_CHANNELS,
    ID83_CHANNELS,
    SBS96_CHANNELS,
    load_reference_dbs_signatures,
    load_reference_id_signatures,
    load_reference_sbs_signatures,
)
from somatrix.ctdna import compute_mrd_lod95
from somatrix.evolution import ClonalTherapyParams, integrate_clonal_ode
from somatrix.pipeline import run_end_to_end_pipeline
from somatrix.simulator import simulate_clinical_cohort
from somatrix.survival import cohort_design_matrix, compute_cumulative_incidence


@dataclass(frozen=True)
class InvariantCheckResult:
    """Boolean outcome and measured residual for one mathematical invariant."""

    name: str
    passed: bool
    residual: float
    detail: str


def run_invariant_audit(seed: int = 42) -> list[InvariantCheckResult]:
    """Verify conservation laws, simplex axioms, solver parity, and monotonicity."""
    checks: list[InvariantCheckResult] = []

    # 1. Signature catalogs are valid probability simplices of exact dimension.
    sbs = load_reference_sbs_signatures()
    dbs = load_reference_dbs_signatures()
    ids = load_reference_id_signatures()
    max_simplex_err = max(
        [abs(float(np.sum(v)) - 1.0) for v in list(sbs.values()) + list(dbs.values()) + list(ids.values())]
    )
    dim_ok = (len(SBS96_CHANNELS) == 96 and len(DBS78_CHANNELS) == 78 and len(ID83_CHANNELS) == 83)
    checks.append(
        InvariantCheckResult(
            name="signature_simplex_conservation",
            passed=(dim_ok and max_simplex_err < 1e-9),
            residual=max_simplex_err,
            detail=f"SBS={len(SBS96_CHANNELS)}, DBS={len(DBS78_CHANNELS)}, ID={len(ID83_CHANNELS)}",
        )
    )

    # 2. Custom Dormand-Prince RK45 vs SciPy Radau parity on clonal therapy ODE.
    p = ClonalTherapyParams()
    sim_rad = integrate_clonal_ode(p, regimen="mtd", days=100.0, dt_step=2.0, solver="radau")
    sim_rk = integrate_clonal_ode(p, regimen="mtd", days=100.0, dt_step=2.0, use_rk45=True)
    ode_err = float(np.max(np.abs(sim_rad.total_burden - sim_rk.total_burden)))
    checks.append(
        InvariantCheckResult(
            name="rk45_radau_solver_parity",
            passed=(ode_err < 1e-3),
            residual=ode_err,
            detail=f"max |Radau - RK45| over 100d = {ode_err:.3e}",
        )
    )

    # 3. Aalen-Johansen competing-risks conservation: S(t) + CIF1(t) + CIF2(t) == 1.
    cohort = simulate_clinical_cohort(n_patients=120, seed=seed)
    times, _events, _arms, _x, _fn = cohort_design_matrix(cohort.records)
    et = np.array([r.event_type for r in cohort.records], dtype=np.int64)
    cif = compute_cumulative_incidence(times, et)
    aj_err = float(np.max(np.abs(cif.overall_survival + cif.cif_event1 + cif.cif_event2 - 1.0)))
    checks.append(
        InvariantCheckResult(
            name="aalen_johansen_probability_conservation",
            passed=(aj_err < 1e-9),
            residual=aj_err,
            detail="S(t) + CIF_1(t) + CIF_2(t) == 1",
        )
    )

    # 4. MRD LoD95 strictly improves as tracked mutations or depth increases.
    lod_small = compute_mrd_lod95(n_mutations=8, depth_per_locus=2000, error_rate=1e-4)
    lod_large = compute_mrd_lod95(n_mutations=48, depth_per_locus=5000, error_rate=1e-4)
    checks.append(
        InvariantCheckResult(
            name="mrd_lod95_monotonicity",
            passed=(lod_large < lod_small),
            residual=float(lod_large - lod_small),
            detail=f"LoD95(8x2k)={lod_small:.5f} > LoD95(48x5k)={lod_large:.5f}",
        )
    )

    return checks


def run_performance_benchmarks(seed: int = 7) -> dict[str, float]:
    """Measure wall-clock execution latency of the end-to-end quick pipeline."""
    t0 = time.perf_counter()
    rep = run_end_to_end_pipeline(seed=seed, quick=True)
    elapsed = time.perf_counter() - t0
    return {
        "pipeline_quick_seconds": round(elapsed, 3),
        "nmf_rss_explained": round(rep.nmf_result.rss_explained, 4),
        "refit_mean_cosine": round(rep.refit_result.mean_cosine, 4),
        "tree_distance_to_truth": float(rep.tree_distance_to_truth),
        "cox_c_index": round(rep.cox_ph.concordance_index, 4),
    }
