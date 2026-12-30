"""Pure 7-bit ASCII terminal visualizers for somatic genomics and oncology physics.

Every returned string is guaranteed strictly ASCII (code points 0..127) so
Windows cp1252 consoles and headless CI logs render cleanly without encoding errors.
"""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np

from somatrix.catalog import CopyNumberSegment
from somatrix.ctdna import FragmentomicsProfile
from somatrix.evolution import TherapySimulationResult
from somatrix.phylogeny import CloneTreeCandidate, TreeEvolutionSummary
from somatrix.signatures import KataegisReport, sbs96_sub_group_totals
from somatrix.simulator import fragment_size_templates
from somatrix.survival import KaplanMeierResult
from somatrix.uncertainty import SobolResult


def _ensure_ascii(text: str) -> str:
    """Replace any accidental non-ASCII byte defensively to guarantee safety."""
    return text.encode("ascii", errors="replace").decode("ascii")


def render_copy_number_track(
    segments: Sequence[CopyNumberSegment],
    purity: float,
    ploidy: float,
    wgd: bool,
) -> str:
    """Render ASCII dual-track allele-specific copy-number profile."""
    lines = [
        f"=== ALLELE-SPECIFIC COPY NUMBER PROFILE (purity={purity:.3f}, ploidy={ploidy:.2f}, WGD={wgd}) ===",
        "Chrom  Span(Mb)   logR    mBAF   State    TotalCN Bar",
        "-----  --------  ------  ------  -------  -----------",
    ]
    for seg in segments:
        span_mb = seg.length / 1_000_000.0
        state = f"({seg.cn_major},{seg.cn_minor})"
        tot = max(0, min(10, seg.total_cn))
        bar = "#" * tot + "." * (10 - tot)
        flag = " LOH" if seg.cn_minor == 0 and seg.total_cn > 0 else (" HD " if seg.total_cn == 0 else "    ")
        lines.append(
            f"{seg.chrom:<5}  {span_mb:8.1f}  {seg.logr:+6.3f}  {seg.baf:6.3f}  {state:<7}{flag} [{bar}] {seg.total_cn}"
        )
    return _ensure_ascii("\n".join(lines))


def render_signature_spectrum(
    sbs_vector: np.ndarray,
    title: str = "SBS96 SUBSTITUTION SPECTRUM",
    bar_width: int = 38,
) -> str:
    """Render grouped ASCII bar chart of the 6 canonical SBS substitution classes."""
    totals = sbs96_sub_group_totals(sbs_vector)
    max_val = max(max(totals.values()), 1e-9)
    lines = [f"=== {title} ==="]
    for sub in ("C>A", "C>G", "C>T", "T>A", "T>C", "T>G"):
        val = totals[sub]
        fill = int(round((val / max_val) * bar_width))
        lines.append(f"  {sub} | {'#' * fill}{'.' * (bar_width - fill)} | {val:7.2f}")
    return _ensure_ascii("\n".join(lines))


def render_exposure_bars(
    exposures: Mapping[str, float],
    title: str = "SIGNATURE EXPOSURES",
    bar_width: int = 32,
) -> str:
    """Render horizontal ASCII bar chart of mutational signature weights."""
    items = sorted(exposures.items(), key=lambda kv: -kv[1])
    tot = sum(max(0.0, v) for _, v in items) or 1.0
    lines = [f"=== {title} ==="]
    for name, val in items:
        if val <= 1e-6:
            continue
        frac = max(0.0, val) / tot
        fill = int(round(frac * bar_width))
        lines.append(f"  {name:<7} | {'=' * fill}{' ' * (bar_width - fill)} | {val:7.1f} ({100.0 * frac:5.1f}%)")
    return _ensure_ascii("\n".join(lines))


def render_rainfall_plot(
    report: KataegisReport,
    width: int = 58,
    height: int = 9,
) -> str:
    """Render ASCII rainfall plot of genomic mutation index vs log10(IMD bp)."""
    lines = [
        f"=== RAINFALL PLOT (foci={len(report.foci)}, "
        f"APOBEC={report.apobec_enrichment:.2f}x, TMB={report.global_tmb_per_mb:.2f}/Mb) ==="
    ]
    if report.rainfall_imd_bp.size == 0:
        lines.append("  (no inter-mutation distances available)")
        return _ensure_ascii("\n".join(lines))
    canvas = [[" " for _ in range(width)] for _ in range(height)]
    log_imd = np.log10(np.maximum(1.0, report.rainfall_imd_bp))
    lo, hi = 1.5, 6.5
    n = len(log_imd)
    for i, val in enumerate(log_imd):
        col = min(width - 1, int(i * width / max(1, n)))
        row_norm = (float(val) - lo) / (hi - lo)
        row = height - 1 - int(np.clip(round(row_norm * (height - 1)), 0, height - 1))
        canvas[row][col] = "*" if val <= 3.15 else "."
    for r in range(height):
        y_val = hi - r * (hi - lo) / max(1, height - 1)
        lines.append(f"  10^{y_val:3.1f} |{''.join(canvas[r])}|")
    lines.append("         +" + "-" * width + "+")
    lines.append("         (* = kataegis candidate IMD <= 1.4 kb, . = background)")
    return _ensure_ascii("\n".join(lines))


def render_clone_tree(
    tree: CloneTreeCandidate,
    evo: TreeEvolutionSummary | None = None,
) -> str:
    """Render hierarchical ASCII tumor clonal phylogeny with CCFs and drivers."""
    children: dict[str, list[str]] = {c: [] for c in tree.cluster_ids}
    root = tree.cluster_ids[0]
    for node, par in tree.parent_map.items():
        if par is None:
            root = node
        elif par in children:
            children[par].append(node)

    idx = {c: i for i, c in enumerate(tree.cluster_ids)}
    lines = [
        f"=== CLONAL PHYLOGENY TREE (viol={tree.sum_rule_violation:.3f}, SSE={tree.sse_loss:.4f}) ===",
        f"  Newick: {tree.newick}",
    ]

    def _walk(node: str, prefix: str, is_last: bool) -> None:
        conn = "\\-- " if is_last else "|-- "
        if node == root:
            conn = "[ROOT] "
        ccf_str = ", ".join(
            f"{sid}:{tree.fitted_ccf[idx[node], s]:.2f}"
            for s, sid in enumerate(tree.sample_ids)
        )
        sup = ""
        par = tree.parent_map.get(node)
        if par is not None:
            sup = f" sup={tree.edge_support.get((par, node), 0.0):.2f}"
        drv = ""
        if evo and evo.branch_drivers.get(node):
            drv = " drv=[" + ",".join(evo.branch_drivers[node]) + "]"
        lines.append(f"  {prefix}{conn}{node} ({ccf_str}){sup}{drv}")
        ch = sorted(children.get(node, []))
        child_prefix = prefix + ("    " if is_last or node == root else "|   ")
        for c_i, c_name in enumerate(ch):
            _walk(c_name, child_prefix, c_i == len(ch) - 1)

    _walk(root, "", True)
    return _ensure_ascii("\n".join(lines))


def render_fragment_distribution(profile: FragmentomicsProfile, width: int = 56, height: int = 9) -> str:
    """Render ASCII overlay of observed cfDNA length density vs normal/tumor templates."""
    sizes, f_norm, f_tum = fragment_size_templates()
    mask = (sizes >= 80) & (sizes <= 260)
    s_sub = sizes[mask]
    y_obs = profile.observed_density[mask]
    y_nor = f_norm[mask]
    y_tum = f_tum[mask]
    y_max = max(float(np.max(y_obs)), float(np.max(y_nor)), float(np.max(y_tum)), 1e-6)

    canvas = [[" " for _ in range(width)] for _ in range(height)]
    for col in range(width):
        idx = min(len(s_sub) - 1, int(col * len(s_sub) / width))
        for val, ch in ((y_nor[idx], "-"), (y_tum[idx], "."), (y_obs[idx], "#")):
            row = height - 1 - int(np.clip(round((val / y_max) * (height - 1)), 0, height - 1))
            canvas[row][col] = ch

    lines = [
        f"=== cfDNA FRAGMENTOMICS ({profile.sample_id}: S/L={profile.short_to_long_ratio:.2f}, "
        f"TF={profile.estimated_tumor_fraction:.3f}, R2={profile.nnls_r2:.3f}) ==="
    ]
    for r in range(height):
        pct = 100.0 * y_max * (height - 1 - r) / max(1, height - 1)
        lines.append(f"  {pct:4.1f}% |{''.join(canvas[r])}|")
    lines.append("        +" + "-" * width + "+")
    lines.append("        80bp                   170bp                  260bp")
    lines.append("        Legend: #=observed  -=normal(166bp)  .=tumor(143bp)")
    return _ensure_ascii("\n".join(lines))


def render_evolution_trajectory(
    sim: TherapySimulationResult,
    width: int = 58,
    height: int = 10,
) -> str:
    """Render ASCII clonal burden trajectory with active drug-dosing strip."""
    canvas = [[" " for _ in range(width)] for _ in range(height)]
    y_max = max(1.0, float(np.max(sim.total_burden)))
    n = len(sim.times_day)
    dose_strip: list[str] = []
    for col in range(width):
        idx = min(n - 1, int(col * n / width))
        for val, ch in (
            (float(sim.r1_burden[idx] + sim.r2_burden[idx]), "R"),
            (float(sim.s_burden[idx]), "S"),
            (float(sim.total_burden[idx]), "*"),
        ):
            row = height - 1 - int(np.clip(round((val / y_max) * (height - 1)), 0, height - 1))
            canvas[row][col] = ch
        if sim.dose_a_on[idx] > 0.1 and sim.dose_b_on[idx] > 0.1:
            dose_strip.append("X")
        elif sim.dose_a_on[idx] > 0.1:
            dose_strip.append("=")
        elif sim.dose_b_on[idx] > 0.1:
            dose_strip.append("B")
        else:
            dose_strip.append(".")

    lines = [
        f"=== EVOLUTION ({sim.regimen_name.upper()}: TTP={sim.time_to_progression:.0f}d, "
        f"Dose={sim.cumulative_dose:.1f}, Nadir={sim.nadir_burden:.2f}) ==="
    ]
    for r in range(height):
        val = y_max * (height - 1 - r) / max(1, height - 1)
        lines.append(f"  {val:4.2f} |{''.join(canvas[r])}|")
    lines.append("       +" + "-" * width + "+")
    lines.append("  Drug |" + "".join(dose_strip) + "|")
    lines.append("       Legend: *=total  S=sensitive  R=resistant  ==drugA  B=drugB  .=holiday")
    return _ensure_ascii("\n".join(lines))


def render_kaplan_meier(
    km_arm0: KaplanMeierResult,
    km_arm1: KaplanMeierResult,
    label0: str = "MTD",
    label1: str = "Adaptive",
    width: int = 56,
    height: int = 9,
) -> str:
    """Render two-arm stepped ASCII Kaplan-Meier survival curves."""
    t_max = max(float(np.max(km_arm0.times)), float(np.max(km_arm1.times)), 1.0)
    canvas = [[" " for _ in range(width)] for _ in range(height)]

    def _draw(km: KaplanMeierResult, ch: str) -> None:
        for col in range(width):
            t_cur = t_max * col / max(1, width - 1)
            idx = max(0, int(np.searchsorted(km.times, t_cur, side="right")) - 1)
            s_val = float(km.survival[idx])
            row = height - 1 - int(np.clip(round(s_val * (height - 1)), 0, height - 1))
            canvas[row][col] = "+" if (canvas[row][col] != " " and canvas[row][col] != ch) else ch

    _draw(km_arm0, "0")
    _draw(km_arm1, "1")
    lines = [f"=== KAPLAN-MEIER SURVIVAL (0={label0}, 1={label1}, +=overlap) ==="]
    for r in range(height):
        sv = 1.0 - r / max(1, height - 1)
        lines.append(f"  {sv:4.2f} |{''.join(canvas[r])}|")
    lines.append("       +" + "-" * width + "+")
    lines.append(f"       0.0 mo{' ' * (width - 14)}{t_max:5.1f} mo")
    return _ensure_ascii("\n".join(lines))


def render_sobol_tornado(sobol: SobolResult, bar_width: int = 30) -> str:
    """Render horizontal ASCII bar chart of Sobol S1 and ST sensitivity indices."""
    order = np.argsort(-sobol.st)
    lines = [
        f"=== SOBOL SENSITIVITY INDICES (N={sobol.n_base_samples}, "
        f"mean={sobol.output_mean:.1f}, sd={sobol.output_std:.1f}) ===",
        "  Param     S1     ST     [S1='#', ST='=']",
    ]
    for i in order:
        n1 = int(round(float(sobol.s1[i]) * bar_width))
        nt = int(round(float(sobol.st[i]) * bar_width))
        bar = "#" * n1 + "=" * max(0, nt - n1) + "." * max(0, bar_width - max(n1, nt))
        lines.append(f"  {sobol.param_names[i]:<8} {sobol.s1[i]:5.3f}  {sobol.st[i]:5.3f}  |{bar}|")
    return _ensure_ascii("\n".join(lines))
