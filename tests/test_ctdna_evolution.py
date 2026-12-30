"""Tests for ctDNA fragmentomics, MRD LoD95, PK shedding, and evolution ODE/SSA."""

from __future__ import annotations

import numpy as np

from somatrix.ctdna import (
    analyze_fragmentomics,
    compute_mrd_lod95,
    detect_molecular_relapse,
    evaluate_mrd_calling,
    simulate_ctdna_pk,
)
from somatrix.evolution import (
    ClonalTherapyParams,
    compare_therapy_regimens,
    integrate_clonal_ode,
    optimize_adaptive_regimen,
    simulate_resistance_ssa,
)
from somatrix.simulator import simulate_ctdna_fragments


def test_fragmentomics_separates_high_and_low_tumor_fraction() -> None:
    low = analyze_fragmentomics(simulate_ctdna_fragments(seed=5, tumor_fraction=0.01, n_fragments=18000))
    high = analyze_fragmentomics(simulate_ctdna_fragments(seed=6, tumor_fraction=0.35, n_fragments=18000))
    assert high.estimated_tumor_fraction > low.estimated_tumor_fraction + 0.18
    assert high.short_to_long_ratio > low.short_to_long_ratio
    assert high.motif_diversity_score > low.motif_diversity_score
    assert high.ccca_fraction < low.ccca_fraction
    assert high.nnls_r2 > 0.90


def test_mrd_calling_and_lod95_monotonicity() -> None:
    dps = np.full(32, 4000, dtype=np.int64)
    neg = evaluate_mrd_calling(np.zeros(32, dtype=np.int64), dps, error_rate=1e-4)
    assert not neg.detected
    rng = np.random.default_rng(8)
    alts = rng.binomial(dps, 0.0001 + 0.5 * 0.004)
    pos = evaluate_mrd_calling(alts, dps, error_rate=1e-4)
    assert pos.detected
    assert pos.ci_low <= pos.tumor_fraction_mle <= pos.ci_high

    lod_a = compute_mrd_lod95(12, 2000, error_rate=1e-4)
    lod_b = compute_mrd_lod95(48, 4000, error_rate=1e-4)
    lod_std = compute_mrd_lod95(48, 4000, error_rate=2e-3)
    assert lod_b < lod_a
    assert lod_b < lod_std


def test_ctdna_pk_lead_time_and_sprt_relapse() -> None:
    pk = simulate_ctdna_pk(days=360.0)
    assert pk.molecular_relapse_day is not None
    assert pk.radiographic_relapse_day is not None
    assert pk.lead_time_days > 20.0

    rel_neg = detect_molecular_relapse([0, 30, 60, 90], [0.0003, 0.0002, 0.0004, 0.0003])
    assert not rel_neg.alert_triggered
    rel_pos = detect_molecular_relapse([0, 30, 60, 90, 120], [0.0003, 0.0005, 0.0038, 0.0072, 0.014])
    assert rel_pos.alert_triggered
    assert rel_pos.alert_day is not None


def test_ode_rk45_vs_radau_and_adaptive_regimens() -> None:
    p = ClonalTherapyParams()
    sim_rad = integrate_clonal_ode(p, regimen="mtd", days=120.0, dt_step=2.0, use_rk45=False)
    sim_rk = integrate_clonal_ode(p, regimen="mtd", days=120.0, dt_step=2.0, use_rk45=True)
    assert float(np.max(np.abs(sim_rad.total_burden - sim_rk.total_burden))) < 1e-3

    regs = compare_therapy_regimens(p, days=280.0)
    assert set(regs.keys()) == {"mtd", "adaptive", "intermittent", "sequential_switch", "combination"}
    # Adaptive therapy must lower cumulative drug exposure compared to continuous MTD.
    assert regs["adaptive"].cumulative_dose < regs["mtd"].cumulative_dose
    assert regs["adaptive"].time_to_progression >= regs["mtd"].time_to_progression * 0.9


def test_gillespie_ssa_and_nsga2_pareto() -> None:
    ssa_low = simulate_resistance_ssa(mutation_rate=0.0, n0_resistant=0, n_trajectories=40, seed=10)
    assert ssa_low.escape_probability == 0.0
    assert ssa_low.extinction_probability > 0.50
    ssa_high = simulate_resistance_ssa(mutation_rate=0.008, n0_resistant=4, n_trajectories=50, seed=10)
    assert ssa_high.escape_probability > 0.40

    pareto = optimize_adaptive_regimen(pop_size=10, n_generations=2, days=220.0, seed=10)
    assert len(pareto) >= 1
    for pt in pareto:
        assert 0.25 <= pt.stop_fraction < pt.restart_fraction <= 1.15
