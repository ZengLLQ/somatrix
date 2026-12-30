"""Example 3: ctDNA fragmentomics, MRD LoD95, lead-time PK, and adaptive therapy."""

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
    compare_therapy_regimens,
    optimize_adaptive_regimen,
    simulate_resistance_ssa,
)
from somatrix.simulator import simulate_ctdna_fragments
from somatrix.visualize import render_evolution_trajectory, render_fragment_distribution


def main() -> None:
    rec = simulate_ctdna_fragments(seed=23, tumor_fraction=0.16, n_fragments=24000)
    prof = analyze_fragmentomics(rec)
    print(render_fragment_distribution(prof))
    print(
        f"Fragmentomics: true_TF={rec.true_tumor_fraction:.3f}, est_TF={prof.estimated_tumor_fraction:.3f}, "
        f"S/L={prof.short_to_long_ratio:.2f}, 10.4bp_FFT={prof.periodicity_10p4bp_power:.3f}, "
        f"MDS={prof.motif_diversity_score:.3f}"
    )

    print("MRD Duplex LoD95 grid (error_rate=1e-4):")
    for m_loci in (12, 32, 64):
        for dp in (2000, 5000):
            lod = compute_mrd_lod95(m_loci, dp, error_rate=1e-4)
            print(f"  M={m_loci:2d}, depth={dp:4d} -> LoD95 = {lod * 100.0:.4f}% TF")

    rng = np.random.default_rng(23)
    dps = np.full(32, 4000, dtype=np.int64)
    alts = rng.binomial(dps, 0.0001 + 0.5 * 0.0018)
    mrd = evaluate_mrd_calling(alts, dps, error_rate=1e-4)
    print(f"MRD call: detected={mrd.detected}, TF_mle={mrd.tumor_fraction_mle:.5f}, p={mrd.p_value:.3g}")

    pk = simulate_ctdna_pk(days=340.0)
    print(f"ctDNA shedding PK lead time over imaging: {pk.lead_time_days:.1f} days")

    rel = detect_molecular_relapse(
        [0, 30, 60, 90, 120, 150],
        [0.0002, 0.0004, 0.0011, 0.0039, 0.0085, 0.0160],
    )
    print(f"SPRT relapse detector: triggered={rel.alert_triggered}, day={rel.alert_day}")

    regs = compare_therapy_regimens(days=300.0)
    print("Regimen Comparison:")
    for name, sim in regs.items():
        print(
            f"  {name:<18} TTP={sim.time_to_progression:6.1f}d  Dose={sim.cumulative_dose:6.1f}  "
            f"ResAUC={sim.resistant_auc:6.2f}"
        )
    print(render_evolution_trajectory(regs["adaptive"]))

    ssa = simulate_resistance_ssa(n_trajectories=60, seed=23)
    print(f"Gillespie SSA rescue: P_escape={ssa.escape_probability:.3f}, median_day={ssa.median_escape_day}")

    pareto = optimize_adaptive_regimen(pop_size=12, n_generations=3, days=280.0, seed=23)
    print(f"NSGA-II Pareto frontier ({len(pareto)} solutions):")
    for pt in pareto[:5]:
        print(
            f"  stop={pt.stop_fraction:.2f}, restart={pt.restart_fraction:.2f} -> "
            f"TTP={pt.time_to_progression:.1f}d, dose={pt.cumulative_dose:.1f}"
        )


if __name__ == "__main__":
    main()
