"""Integration tests for CLI subcommands, end-to-end pipeline, and 7-bit ASCII purity."""

from __future__ import annotations

import json
from pathlib import Path

from somatrix.cli import main
from somatrix.pipeline import run_end_to_end_pipeline
from somatrix.visualize import (
    render_clone_tree,
    render_copy_number_track,
    render_evolution_trajectory,
    render_exposure_bars,
    render_fragment_distribution,
    render_kaplan_meier,
    render_rainfall_plot,
    render_signature_spectrum,
    render_sobol_tornado,
)


def _assert_pure_ascii(text: str) -> None:
    for ch in text:
        assert ord(ch) < 128, f"Non-ASCII char found: {ch!r} (U+{ord(ch):04X})"


def test_end_to_end_pipeline_and_all_visualizers_ascii(tmp_path: Path) -> None:
    rep = run_end_to_end_pipeline(seed=7, quick=True)
    summary = rep.to_summary_dict()
    assert summary["est_purity"] > 0.2
    assert summary["refit_mean_cosine"] > 0.70
    assert summary["cox_c_index"] > 0.60

    panels = [
        render_copy_number_track(
            rep.purity_ploidy.segments,
            rep.purity_ploidy.purity,
            rep.purity_ploidy.ploidy,
            rep.purity_ploidy.wgd_detected,
        ),
        render_signature_spectrum(rep.nmf_result.w_basis[:, 0]),
        render_exposure_bars({"SBS1": 100.0, "SBS2": 60.0}),
        render_rainfall_plot(rep.kataegis),
        render_clone_tree(rep.clone_tree, rep.tree_evolution),
        render_fragment_distribution(rep.fragmentomics),
        render_evolution_trajectory(rep.regimens["adaptive"]),
        render_kaplan_meier(rep.km_arm0, rep.km_arm1),
        render_sobol_tornado(rep.sobol),
    ]
    for panel in panels:
        _assert_pure_ascii(panel)

    out_json = tmp_path / "summary.json"
    rc = main(["demo", "--seed", "7", "--quick", "--output-json", str(out_json)])
    assert rc == 0
    data = json.loads(out_json.read_text(encoding="ascii"))
    assert data["patient_id"] == "PAT_001"


def test_all_cli_subcommands(tmp_path: Path) -> None:
    vcf_path = tmp_path / "sim.vcf"
    assert main(["simulate", "--seed", "7", "--n-mutations", "60", "--vcf-out", str(vcf_path)]) == 0
    assert vcf_path.exists()
    assert main(["signatures", "--seed", "7", "--n-samples", "10"]) == 0
    assert main(["phylogeny", "--seed", "7", "--n-regions", "3"]) == 0
    assert main(["ctdna", "--seed", "7"]) == 0
    assert main(["evolve", "--seed", "7", "--days", "160"]) == 0
    assert main(["cohort", "--seed", "7", "--n-patients", "120"]) == 0
    assert main(["biomarkers", "--seed", "7", "--msi-high"]) == 0
    assert main(["trial", "--seed", "7", "--n-patients", "160"]) == 0
