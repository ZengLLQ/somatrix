# Somatrix

![CI](https://github.com/ZengLLQ/somatrix/actions/workflows/ci.yml/badge.svg)
![Version](https://img.shields.io/badge/version-0.1.0-0969da)
![License](https://img.shields.io/badge/license-MIT-2da44e)
![Domain](https://img.shields.io/badge/domain-computational_oncology-8250df)

**Somatic cancer genomics, mutational signature deconvolution, tumor clonal phylogeny reconstruction, cell-free DNA fragmentomics, and evolutionary therapy resistance simulator.**

Somatrix is a headless, modular computational oncology platform implemented exclusively with standard scientific computing libraries (`numpy`, `scipy`, and standard library components). It connects raw somatic mutation catalogs, allele-specific copy-number segmentation, mutational process deconvolution, driver selection, multi-region clonal phylogeny inference, liquid biopsy cfDNA fragmentomics and MRD detection, spatial tumor microenvironment diffusion PDEs, competitive resistance therapy modeling, survival regression, clinical trial design, and global sensitivity analysis into one cohesive research workflow rendered in strict 7-bit ASCII for headless terminals and cross-platform reproducibility.

---

## Table of Contents

1. [Executive Overview](#1-executive-overview)
2. [System Architecture & Diagrams](#2-system-architecture--diagrams)
3. [Mathematical Formulations & Governing Equations](#3-mathematical-formulations--governing-equations)
4. [Subsystem-by-Subsystem Breakdown](#4-subsystem-by-subsystem-breakdown)
5. [Installation & Verification](#5-installation--verification)
6. [CLI Reference & Python SDK Walkthrough](#6-cli-reference--python-sdk-walkthrough)
7. [Verified Quantitative Results & Conservation Audit](#7-verified-quantitative-results--conservation-audit)
8. [Sample 7-bit ASCII Visualizations](#8-sample-7-bit-ascii-visualizations)
9. [Architectural Trade-offs, Assumptions & Limitations](#9-architectural-trade-offs-assumptions--limitations)
10. [License & Research Disclaimer](#10-license--research-disclaimer)

---

## 1. Executive Overview

Modern translational oncology spans molecular timescales ranging from rapid cell-free DNA renal clearance ($\tau_{1/2} \approx 1.6\text{ hr}$) to multi-year somatic mutagenesis, clonal branching, whole-genome doubling (WGD), and therapeutic resistance evolution. Somatrix integrates **nine tightly coupled scientific subsystems** sharing typed immutable data structures (`SomaticMutation`, `CopyNumberSegment`, `FragmentRecord`, `TumorSample`, `ClinicalRecord`, `PatientCohort`):

- **Canonical Somatic Catalogs & VCFv4.2 I/O**: Exact strand-normalized pyrimidine `SBS96`, reverse-complement-collapsed `DBS78`, and COSMIC-style `ID83` channel indexing with built-in normalized reference simplices (`SBS1`, `SBS2`, `SBS13`, `SBS3`, `SBS4`, `SBS5`, `SBS6`, `SBS7a`, `SBS10a`, `SBS17b`, `SBS18`, `SBS40`, `DBS1/2/4/7/11`, `ID1/2/6/8`).
- **Allele-Specific Copy Number & Genomic Scars**: Joint logR/mBAF 1D Total Variation ADMM segmentation, robust Student-$t$ ASCAT/FACETS-style purity/ploidy MLE, WGD classification, HRD genomic scars (`LOH`, `TAI`, `LST`), chromothripsis oscillation scoring, `MATH` heterogeneity, and pre/post-gain molecular timing.
- **Mutational Signatures & Kataegis**: Poisson KL-divergence and Frobenius NMF with NNDSVD seeding, Brunet cophenetic consensus rank selection, Hungarian cosine matching, two-stage sparsity-pruned NNLS and exact KL-EM refitting with stratified multinomial bootstrap CIs, per-mutation Bayesian signature attribution for trunk-vs-branch shift tracking, and APOBEC kataegis storm detection via Fisher exact tests.
- **Driver Selection (`dN/dS`), CCF & Subclone Clustering**: Empirical-Bayes Negative-Binomial `dN/dS` selection with likelihood-ratio tests and Benjamini-Hochberg FDR, multiplicity-marginalized Beta-Binomial CCF posteriors, fast BIC-selected EM clustering, and a nonparametric Chinese Restaurant Process (CRP) collapsed Gibbs DPMM with Escobar-West concentration updates and Dahl least-squares consensus partitioning.
- **Exact Tumor Clonal Phylogeny**: Infinite-sites compatibility checks (Pigeonhole Principle, Sum Rule, Crossing Rule), branch-and-bound spanning arborescence enumeration, constrained active-set SLSQP clone-usage decomposition ($F \approx BU$), bootstrap edge support, Newick export, parent-child tree distance, and branch-level driver/signature mapping.
- **Liquid Biopsy ctDNA Fragmentomics & MRD**: Insert-size NNLS tumor-fraction deconvolution (166 bp normal vs 143 bp tumor mononucleosomal peaks), 10.4 bp helical periodicity FFT power, Windowed Protection Score (WPS) autocorrelation spacing, 4-mer 5' end-motif diversity score (MDS), two-compartment shedding-clearance PK ODEs with radiographic lead-time estimation, exact Binomial LLR MRD calling with profile-likelihood 95% CIs, duplex `LoD95` grids, and longitudinal EWMA/SPRT molecular relapse detection.
- **MSI, HRDetect, Immunoediting & Spatial Microenvironment**: Homopolymer repeat-length Jensen-Shannon/KS MSI calling, weighted logistic HRDetect classifier, exact Garwood Poisson TMB CIs, transcriptional strand asymmetry tests, clonal neoantigen immunoediting ratios, 2D steady-state SOR oxygen/drug diffusion PDEs, spatial Moran's $I$, biopsy illusion-of-clonality analysis, and Mantel permutation tests.
- **Evolutionary Therapy Dynamics & Clinical Trials**: Four-state competitive Lotka-Volterra tumor ecology (`S`, `R1`, `R2`, reversible tolerant persister `P`) with collateral sensitivity, three selectable ODE solvers (fast 4-substep RK4, adaptive Dormand-Prince RK45, stiff Radau IIA), event-driven Gillespie SSA stochastic escape/extinction probabilities, pure-NumPy NSGA-II adaptive threshold optimization, Schoenfeld power, Lan-DeMets O'Brien-Fleming/Pocock alpha spending, exact vectorized Simon Two-Stage Phase II enumeration, and virtual ctDNA-guided randomized trial simulation.
- **Survival Regression, Calibration & Global Sensitivity**: Kaplan-Meier with Greenwood log-log bands and RMST, Fleming-Harrington $G^\rho$/Log-Rank tests, damped Newton-Raphson Cox PH with Breslow and Efron tie handling, scaled Schoenfeld PH checks, Harrell's C-index, Aalen-Johansen competing risks CIF, survival Decision Curve Analysis (DCA), TRF nonlinear least-squares calibration with Fisher Information covariance, Raue 1D profile likelihoods, Morris screening, and Jansen-Saltelli Sobol `S1`/`ST` indices.

---

## 2. System Architecture & Diagrams

### 2.1 Module Dependency Architecture

```mermaid
flowchart TD
    CAT["catalog.py\nSBS96/DBS78/ID83 & VCFv4.2"] --> SIM["simulator.py\nMulti-Region & ctDNA Generator"]
    CAT --> CN["copynumber.py\nTV-ADMM, Purity/Ploidy & Scars"]
    CAT --> SIG["signatures.py\nKL-NMF, NNLS/EM & Kataegis"]
    CAT --> SUB["subclones.py\ndN/dS, CCF & CRP-DPMM"]
    CAT --> MSI["msi_hrd.py\nMSI JS/KS, HRDetect & TMB CI"]
    SIM --> CN
    SIM --> SIG
    SIM --> CTDNA["ctdna.py\nFragmentomics, PK & MRD LoD95"]
    CN --> MSI
    SUB --> PHY["phylogeny.py\nBranch-and-Bound & SLSQP Trees"]
    SIG --> PHY
    EVO["evolution.py\nRK4/RK45/Radau, SSA & NSGA-II"] --> UQ["uncertainty.py\nTRF/FIM, Profile, Morris & Sobol"]
    SURV["survival.py\nKM, Cox PH, CIF & DCA"] --> TRIAL["clinical_trial.py\nSchoenfeld, OBF & Simon II"]
    SPAT["spatial_niche.py\n2D SOR PDE, Moran's I & Mantel"]
    CN --> PIPE["pipeline.py\nUnified Workflow Orchestrator"]
    SIG --> PIPE
    PHY --> PIPE
    CTDNA --> PIPE
    EVO --> PIPE
    SURV --> PIPE
    UQ --> PIPE
    PIPE --> DIAG["diagnostics.py\nConservation Audit & Benchmarks"]
    PIPE --> VIS["visualize.py\n7-bit ASCII Terminal Renderers"]
    VIS --> CLI["cli.py\n9 Subcommands"]
    MSI --> CLI
    SPAT --> CLI
    TRIAL --> CLI
    DIAG --> CLI
```

### 2.2 End-to-End Translational Oncology Workflow

```mermaid
sequenceDiagram
    participant Bio as Multi-Region Biopsies & cfDNA
    participant CN as copynumber.py
    participant Sig as signatures.py
    participant Phy as subclones.py + phylogeny.py
    participant Liq as ctdna.py
    participant Evo as evolution.py + uncertainty.py
    participant Clin as survival.py + clinical_trial.py

    Bio->>CN: Probe logR / BAF tracks
    CN->>Phy: Purity rho, ploidy psi, integer (n_maj, n_min), WGD
    Bio->>Sig: SBS96 / DBS78 / ID83 somatic mutations
    Sig->>Phy: Posterior signature attributions P(s_k | m_i)
    Phy-->>Clin: Branching clone tree, driver timing, MATH, HRD scars
    Bio->>Liq: cfDNA lengths, 4-mer motifs, WPS, MRD loci
    Liq-->>Evo: Estimated tumor fraction & molecular relapse lead time
    Evo-->>Clin: Regimen TTP/dose, SSA escape risk, Sobol dominant drivers
    Clin-->>Bio: Cox PH hazard ratios, CIF, DCA, trial power & Simon design
```

---

## 3. Mathematical Formulations & Governing Equations

### 3.1 Allele-Specific Copy Number & Purity/Ploidy Likelihood

For a genomic segment with integer major/minor copy numbers $(n_{\text{maj}}, n_{\text{min}})$, tumor purity $\rho \in (0, 1]$, mean tumor ploidy $\psi > 0$, and centering bias $b_0$:

$$
D_{\text{tum}} = \rho (n_{\text{maj}} + n_{\text{min}}) + 2(1 - \rho), \qquad
\text{logR} = \log_2\!\left(\frac{D_{\text{tum}}}{\rho \psi + 2(1 - \rho)}\right) + b_0
$$

$$
\text{mBAF} = \frac{\rho n_{\text{maj}} + (1 - \rho)}{\rho (n_{\text{maj}} + n_{\text{min}}) + 2(1 - \rho)}
$$

Probe denoising solves the 1D fused-lasso Total Variation problem via exact Thomas tridiagonal ADMM updates:

$$
\min_{x \in \mathbb{R}^n} \; \frac{1}{2}\|x - y\|_2^2 + \lambda \|D x\|_1
$$

Purity and ploidy $(\hat{\rho}, \hat{\psi})$ minimize the weighted heavy-tailed Student-$t$ negative log-likelihood ($\nu = 5$) with a ploidy consistency regularizer:

$$
\mathcal{L}(\rho, \psi) = \sum_{j=1}^{M} w_j \frac{\nu + 1}{2}\left[\ln\!\left(1 + \frac{r_{j,\text{logR}}^2}{\nu \sigma_{\text{logR}}^2}\right) + \ln\!\left(1 + \frac{r_{j,\text{mBAF}}^2}{\nu \sigma_{\text{mBAF}}^2}\right)\right] + \gamma (\bar{\psi}_{\text{MAP}} - \psi)^2
$$

### 3.2 Clonal Copy-Number Gain Timing

For a clonal gain $(1, 1) \to (n_{\text{maj}}, n_{\text{min}})$ occurring at molecular time $\tau \in (0, 1)$, the mixture weight separating pre-gain mutations ($M = n_{\text{maj}}$) from post-gain mutations ($M = 1$) is:

$$
w_{\text{pre}}(\tau) = \frac{\tau}{\tau + n_{\text{maj}}(1 - \tau) + n_{\text{min}}}, \qquad
w_{\text{post}}(\tau) = 1 - w_{\text{pre}}(\tau)
$$

and the 95% confidence interval retains all $\tau$ with $\ell(\tau) \ge \ell(\hat{\tau}) - \tfrac{1}{2}\chi^2_{1,0.95} \approx \ell(\hat{\tau}) - 1.9207$.

### 3.3 Poisson KL-Divergence NMF & Signature Attribution

Given count matrix $V \in \mathbb{R}_{\ge 0}^{S \times C}$ ($C \in \{96, 78, 83\}$), NMF solves $V \approx H W^\top$ with column-stochastic basis signatures ($\sum_{c=1}^{C} W_{c,k} = 1$) by minimizing the generalized Kullback-Leibler divergence:

$$
D_{\text{KL}}(V \,\|\, \hat{V}) = \sum_{s,c} \left( V_{s,c}\ln\frac{V_{s,c}}{\hat{V}_{s,c}} - V_{s,c} + \hat{V}_{s,c} \right)
$$

via Lee-Seung multiplicative updates seeded deterministically by NNDSVD. Optimal 1-to-1 catalog assignment solves the Hungarian assignment maximizing cosine similarity, and mutation-level attribution follows Bayes' rule:

$$
P(s_k \mid m_i, c_i) = \frac{E_k W_{c_i, k}}{\sum_{j=1}^{K} E_j W_{c_i, j}}
$$

### 3.4 Multi-Region Beta-Binomial CCF & CRP Collapsed Gibbs DPMM

For mutation $i$ in biopsy $s$ with integer multiplicity $m \in \{1, \dots, n_{\text{maj}}\}$ and cancer cell fraction $\phi \in [0, 1]$, the expected alternate read frequency with sequencing error floor $\epsilon$ is:

$$
p(\phi, m) = (1 - \epsilon)\,p_0(\phi, m) + \epsilon\,(1 - p_0(\phi, m)), \qquad
p_0(\phi, m) = \frac{\rho_s \phi m}{\rho_s(n_{\text{maj}} + n_{\text{min}}) + 2(1 - \rho_s)}
$$

Collapsed Gibbs updates sample cluster assignment $z_i$ proportional to Chinese Restaurant Process occupancy $n_{-i, c}$ (or $\alpha$ for a new cluster) times the exact grid-marginalized Beta-Binomial predictive likelihood ratio, updating $\alpha$ with the Escobar-West Gamma auxiliary variable trick and extracting Dahl's consensus partition:

$$
\hat{z} = \arg\min_{z \in \mathcal{Z}} \sum_{i,j} \left(\mathbb{1}[z_i = z_j] - \mathrm{PSM}_{i,j}\right)^2
$$

### 3.5 Infinite-Sites Clonal Phylogeny & Usage Optimization

A rooted spanning arborescence $T$ with binary ancestry matrix $B \in \{0, 1\}^{K \times K}$ satisfies the multi-region sum rule $\phi_{p,s} \ge \sum_{c \in \text{ch}(p)} \phi_{c,s}$. For each candidate tree enumerated by branch-and-bound, Somatrix fits the column-stochastic clone usage matrix $U$:

$$
\min_{U \ge 0} \; \|B U - F\|_F^2 \quad \text{s.t.} \quad \sum_{k=1}^{K} U_{k,s} = 1 \;\; \forall s
$$

via SLSQP with exact analytical Jacobian.

### 3.6 cfDNA Fragmentomics, Shedding PK & Duplex MRD LoD95

Observed fragment-length density $y$ is deconvolved onto normal ($166\text{ bp}$) and tumor ($143\text{ bp}$) templates with 10.4 bp helical cleavage ripples via constrained NNLS: $y \approx \theta f_{\text{tum}} + (1 - \theta) f_{\text{norm}}$. Two-compartment shedding-clearance PK couples logistic tumor burden $N(t)$ to plasma concentration $C_p(t)$ and peripheral exchange $C_t(t)$:

$$
\frac{dC_p}{dt} = \frac{d_a N(t) s_{\text{pg}} \cdot 10^{-3}}{V_p} - (k_{\text{el}} + k_{12}) C_p + k_{21} C_t, \qquad
\frac{dC_t}{dt} = k_{12} C_p - k_{21} C_t
$$

where $k_{\text{el}} = \ln 2 / (\tau_{1/2} / 24)$. Analytical `LoD95` solves for the smallest $\theta$ such that $\Pr[\mathrm{Pois}(MD(\epsilon + f\theta)) \ge k_{\text{crit}}] = 0.95$ where $k_{\text{crit}}$ controls false positives at $\alpha_{\text{sig}}$.

### 3.7 Competitive Tumor Ecology, Persisters & Adaptive Therapy

With sensitive ($S$), drug-A-resistant ($R_1$), drug-B-resistant ($R_2$), and reversible drug-tolerant persister ($P$) states driven by Hill pharmacodynamics $E(C) = C^h / (EC_{50}^h + C^h)$:

$$
\frac{dS}{dt} = r_S S\!\left(1 - \frac{S + \alpha_{RS}(R_1 + R_2) + P}{K}\right) - \left(k_A E_A + k_B E_B\right)S - k_{SP} E_{\max} S + k_{PS}(1 - 0.85 E_{\max})P - (\mu_1 + \mu_2)S
$$

$$
\frac{dR_1}{dt} = r_{R_1} R_1\!\left(1 - \frac{\alpha_{SR} S + R_1 + R_2 + P}{K}\right) - (0.04 k_A E_A + \gamma k_B E_B)R_1 + \mu_1 S
$$

where $\gamma = 1.25$ encodes collateral sensitivity to drug B and $R_2$ obeys the symmetric rule. Small-population stochastic escape is simulated via exact Gillespie SSA event-driven branching transitions.

### 3.8 Cox PH, Aalen-Johansen Competing Risks & 2D Spatial Diffusion

Cox partial likelihood with Efron tie handling maximizes $\ell(\beta) = \sum_{t_i} \left[\sum_{j \in D_i} \eta_j - \sum_{\ell=0}^{d_i - 1} \ln\!\left(S_0(t_i) - \frac{\ell}{d_i} D_0(t_i)\right)\right] - \frac{\lambda}{2}\|\beta\|_2^2$ by damped Newton-Raphson. Competing-risks Aalen-Johansen preserves the exact identity $S(t) + \mathrm{CIF}_1(t) + \mathrm{CIF}_2(t) = 1$ at every event time. Spatial oxygenation solves $D \nabla^2 u - k(x,y) u = 0$ with vascular Dirichlet boundary $u = 1$ via Successive Over-Relaxation (SOR).

### 3.9 Jansen-Saltelli Sobol Global Sensitivity

From quasi-random scrambled Sobol design matrices $A, B \in \mathbb{R}^{N \times D}$ and cross-matrices $AB^{(i)}$:

$$
\hat{S}_{1,i} = 1 - \frac{\frac{1}{N}\sum_{n=1}^N \left(f(B_n) - f(AB^{(i)}_n)\right)^2}{2\,\mathrm{Var}(Y)}, \qquad
\hat{S}_{T,i} = \frac{\frac{1}{N}\sum_{n=1}^N \left(f(A_n) - f(AB^{(i)}_n)\right)^2}{2\,\mathrm{Var}(Y)}
$$

---

## 4. Subsystem-by-Subsystem Breakdown

| Module | Lines | Key Classes & Functions | Scientific Role & Invariants |
|---|---:|---|---|
| `src/somatrix/catalog.py` | 674 | `SomaticMutation`, `CopyNumberSegment`, `canonicalize_sbs`, `canonicalize_dbs`, `classify_indel_id83`, `format_somatic_vcf`, `parse_somatic_vcf` | Exact 96/78/83 channel bijections; strict probability-simplex reference signatures |
| `src/somatrix/simulator.py` | 598 | `SimulatedPatientData`, `expected_logr_baf`, `simulate_patient_tumor`, `simulate_ctdna_fragments`, `simulate_clinical_cohort` | Internally consistent multi-region ground truth with WGD, kataegis & censoring |
| `src/somatrix/copynumber.py` | 585 | `tv1d_denoise_admm`, `segment_joint_logr_baf`, `estimate_purity_ploidy`, `classify_wgd_status`, `compute_genomic_scars`, `estimate_copy_number_timing` | O(n) Thomas ADMM; robust Student-$t$ likelihood; LOH/TAI/LST & chromothripsis |
| `src/somatrix/signatures.py` | 697 | `extract_signatures_nmf`, `select_signature_rank`, `match_signatures_to_catalog`, `refit_signatures_nnls`, `refit_signatures_kl_em`, `detect_kataegis_foci` | KL/Frobenius NMF, Brunet cophenetic rank, Hungarian match, Fisher kataegis |
| `src/somatrix/subclones.py` | 641 | `compute_dndscv_selection`, `compute_ccf_posterior`, `cluster_subclones_em`, `cluster_subclones_dpmm` | Empirical-Bayes NB `dN/dS`; CRP Gibbs + Escobar-West + Dahl consensus |
| `src/somatrix/phylogeny.py` | 428 | `check_infinite_sites_rules`, `solve_clone_usage_qp`, `reconstruct_clone_trees`, `annotate_tree_evolution`, `tree_to_newick`, `clone_tree_distance` | Sum-rule branch-and-bound; SLSQP column-stochastic $U$; bootstrap edge support |
| `src/somatrix/ctdna.py` | 401 | `analyze_fragmentomics`, `estimate_ctdna_tumor_fraction`, `evaluate_mrd_calling`, `compute_mrd_lod95`, `simulate_ctdna_pk`, `detect_molecular_relapse` | 10.4 bp FFT, WPS autocorrelation, 4-mer MDS, duplex LoD95, SPRT relapse alert |
| `src/somatrix/evolution.py` | 538 | `rk45_dormand_prince`, `integrate_clonal_ode`, `compare_therapy_regimens`, `simulate_resistance_ssa`, `optimize_adaptive_regimen` | Selectable RK4/RK45/Radau ODE; Gillespie SSA rescue; NumPy NSGA-II Pareto |
| `src/somatrix/msi_hrd.py` | 335 | `simulate_msi_loci`, `score_msi_loci`, `compute_hrdetect_score`, `compute_panel_tmb_ci`, `compute_transcriptional_strand_bias`, `estimate_immune_editing_score` | JS/KS MSI calling; HRDetect logistic; exact Garwood Poisson TMB CI |
| `src/somatrix/spatial_niche.py` | 253 | `solve_spatial_oxygen_drug_pde`, `compute_morans_i`, `mantel_permutation_test`, `simulate_spatial_sampling_bias` | 2D SOR elliptic PDE; spatial Moran's $I$; biopsy illusion & Mantel test |
| `src/somatrix/survival.py` | 530 | `kaplan_meier`, `log_rank_test`, `harrell_c_index`, `fit_cox_ph`, `compute_cumulative_incidence`, `compute_survival_dca` | Greenwood log-log CIs; Breslow/Efron Cox PH; Aalen-Johansen conservation |
| `src/somatrix/clinical_trial.py` | 234 | `schoenfeld_required_events`, `schoenfeld_power`, `obrien_fleming_boundaries`, `simon_two_stage_design`, `simulate_virtual_trial` | Vectorized exact Simon Two-Stage enumeration; Lan-DeMets alpha spending |
| `src/somatrix/uncertainty.py` | 357 | `calibrate_evolution_parameters`, `compute_profile_likelihood`, `morris_sensitivity_screening`, `sobol_sensitivity_analysis` | TRF Gauss-Newton FIM; Raue 1D profile scan; Jansen-Saltelli Sobol `S1`/`ST` |
| `src/somatrix/diagnostics.py` | 111 | `run_invariant_audit`, `run_performance_benchmarks` | Automated simplex, solver-parity, CIF, and LoD95 monotonicity checks |
| `src/somatrix/pipeline.py` | 250 | `SomatrixReport`, `run_end_to_end_pipeline` | Integrated patient-to-clinic runner with JSON telemetry serialization |
| `src/somatrix/visualize.py` | 273 | `render_copy_number_track`, `render_signature_spectrum`, `render_rainfall_plot`, `render_clone_tree`, `render_fragment_distribution`, `render_evolution_trajectory`, `render_kaplan_meier`, `render_sobol_tornado` | Strictly enforced 7-bit ASCII (`ord(c) < 128`) console plots |
| `src/somatrix/cli.py` | 385 | `build_parser`, `main` | 9-subcommand headless CLI entry point (`somatrix`) |

---

## 5. Installation & Verification

```bash
git clone https://github.com/ZengLLQ/somatrix.git
cd somatrix
python -m pip install -e ".[dev]"

python -m compileall -q src
flake8 src tests examples --max-line-length=120 --extend-ignore=E203,W503
mypy src
pytest -v
```

Requires **Python >= 3.11** (CI matrix covers Ubuntu, macOS, and Windows across Python 3.11 and 3.12) with only `numpy>=1.24` and `scipy>=1.10` as runtime dependencies.

---

## 6. CLI Reference & Python SDK Walkthrough

### 6.1 CLI Subcommands

| Command | Description |
|---|---|
| `somatrix simulate --seed 42 --wgd --vcf-out sim.vcf` | Generate synthetic multi-region tumor dataset and export VCFv4.2 |
| `somatrix signatures --seed 42 --n-samples 16` | De novo KL-NMF extraction, Hungarian match, NNLS refit & rainfall kataegis |
| `somatrix phylogeny --seed 42 --n-regions 3 --wgd` | TV-ADMM CN profile, purity/ploidy, dN/dS, CRP-DPMM & clone tree |
| `somatrix ctdna --seed 42 --tumor-fraction 0.14` | cfDNA fragmentomics, 10.4 bp FFT, WPS, MDS, MRD LoD95 & shedding PK |
| `somatrix evolve --seed 42 --days 300` | Compare 5 therapy regimens, SSA escape, NSGA-II, TRF calibration & Sobol UQ |
| `somatrix cohort --seed 42 --n-patients 220` | Kaplan-Meier, Log-Rank, Cox PH, Aalen-Johansen CIF & DCA |
| `somatrix biomarkers --seed 42 --msi-high` | MSI slippage call, HRDetect logit, Garwood TMB CI & 2D spatial PDE/bias |
| `somatrix trial --seed 42 --hr 0.65` | Schoenfeld power, O'Brien-Fleming bounds, Simon II, virtual trial & audit |
| `somatrix demo --seed 42 --quick --output-json out.json` | Run complete integrated pipeline with all ASCII panels & JSON export |

### 6.2 Python SDK Example

```python
from somatrix import run_end_to_end_pipeline
from somatrix.visualize import render_clone_tree, render_copy_number_track

report = run_end_to_end_pipeline(seed=42, quick=True)
summary = report.to_summary_dict()
print(f"Purity={summary['est_purity']:.3f} (true={summary['true_purity']:.3f})")
print(f"cfDNA TF={summary['cfdna_est_tf']:.3f} (true={summary['cfdna_true_tf']:.3f})")
print(render_copy_number_track(
    report.purity_ploidy.segments,
    report.purity_ploidy.purity,
    report.purity_ploidy.ploidy,
    report.purity_ploidy.wgd_detected,
))
print(render_clone_tree(report.clone_tree, report.tree_evolution))
```

### 6.3 Standalone Runnable Examples

```bash
python examples/run_signatures_and_kataegis.py
python examples/run_clonal_phylogeny.py
python examples/run_ctdna_adaptive_therapy.py
python examples/run_survival_and_uq.py
```

---

## 7. Verified Quantitative Results & Conservation Audit

All values below are captured verbatim from live execution on the verification suite (`35/35` pytest tests passing, `flake8` and `mypy` clean):

### 7.1 Parameter Recovery & Scientific Validation

| Benchmark | Ground Truth / Reference | Somatrix Output |
|---|---|---|
| WGD Tumor Purity Recovery (`Ex. 2`) | `0.740` (`WGD=True`) | `0.739` (`WGD=True`, `ploidy=4.00`) |
| De Novo KL-NMF Variance Explained (`Ex. 1`) | 4 active SBS signatures | `RSS=0.9855` (`SBS2 cos=0.9994`, `SBS1 cos=0.9924`) |
| DBS78 / ID83 Reference Refit (`Ex. 1`) | Synthetic mixtures | `DBS78 cos=0.860`, `ID83 cos=0.967` |
| Kataegis Storm Detection (`Ex. 1`) | `chr8` APOBEC focus | `n=14`, `mean_IMD=327 bp`, `TCW=1.00`, `p=6.4e-10` |
| cfDNA NNLS Tumor Fraction (`Ex. 3`) | `0.160` | `0.162` (`R2=0.994`, `S/L=0.40`, `10.4bp FFT=0.214`) |
| Duplex MRD `LoD95` (`64 muts x 5000x`, $\epsilon=10^{-4}$) | Exact Poisson sum | `0.0175% TF` |
| ctDNA Shedding PK Lead Time (`Ex. 3`) | `1e9` cell imaging threshold | `26.4 days` ahead of imaging |
| Simon Two-Stage Optimal (`p0=0.20, p1=0.40`) | Textbook Table 1 (`3/13 -> 12/43`) | `3/13 -> 12/43` (`EN0=20.6`) |
| Adaptive vs MTD Cohort Survival (`Ex. 4`) | Protective hazard ratio | `Log-Rank chi2=18.98`, `p=1.32e-05`, `dRMST=+3.46 mo` |
| TRF Noisy Calibration (`sigma=0.015`, `Ex. 4`) | `r_s = 0.045` | `RMS=0.01069` |

### 7.2 Automated Conservation & Numerical Invariant Audit

| Invariant Check | Measured Residual | Status |
|---|---:|---|
| `signature_simplex_conservation` (SBS96 / DBS78 / ID83) | `4.44e-16` | PASS |
| `rk45_radau_solver_parity` (100-day clonal ODE) | `4.61e-08` | PASS |
| `aalen_johansen_probability_conservation` ($S + \mathrm{CIF}_1 + \mathrm{CIF}_2 = 1$) | `1.33e-15` | PASS |
| `mrd_lod95_monotonicity` (`8x2k` vs `48x5k`) | `-1.07e-03` | PASS |

### 7.3 Therapy Regimen Comparison (300-day horizon)

| Regimen | TTP (days) | Cumulative Dose | Resistant AUC |
|---|---:|---:|---:|
| `mtd` | 300.0 | 300.0 | 128.09 |
| `adaptive` | 300.0 | 210.0 | 112.20 |
| `intermittent` | 279.0 | 188.0 | 141.86 |
| `sequential_switch` | 300.0 | 300.0 | 17.98 |
| `combination` | 300.0 | 390.0 | 0.44 |

---

## 8. Sample 7-bit ASCII Visualizations

```text
=== ALLELE-SPECIFIC COPY NUMBER PROFILE (purity=0.739, ploidy=4.00, WGD=True) ===
Chrom  Span(Mb)   logR    mBAF   State    TotalCN Bar
-----  --------  ------  ------  -------  -----------
chr1       44.0  -0.091   0.530  (2,2)       [####......] 4
chr1       50.0  -0.054   0.716  (3,1)       [####......] 4
chr2       49.0  -0.862   0.873  (2,0)   LOH [##........] 2
chr3       59.0  +0.465   0.649  (4,2)       [######....] 6
chr5       54.0  -0.434   0.626  (2,1)       [###.......] 3
chr7       69.0  +0.648   0.695  (5,2)       [#######...] 7
chr8       49.0  -0.082   0.523  (2,2)       [####......] 4
chr17      44.0  -0.867   0.864  (2,0)   LOH [##........] 2
```

```text
=== RAINFALL PLOT (foci=1, APOBEC=3.93x, TMB=8.40/Mb) ===
  10^6.5 |.  ........ ... ... ... ......................... .  . ...|
  10^5.9 |......................... ........ ................  .....|
  10^5.2 | .. . .   ..  .. . .. . ......  ... .   . .. . ...   .. ..|
  10^4.6 |  .         . .          .      .    .   .       .   .    |
  10^4.0 |                      .   .                            .  |
  10^3.4 |                             .                            |
  10^2.8 |                                                  ***     |
  10^2.1 |                                                  ***     |
  10^1.5 |                                                          |
         +----------------------------------------------------------+
         (* = kataegis candidate IMD <= 1.4 kb, . = background)
```

```text
=== cfDNA FRAGMENTOMICS (CFDNA_T0: S/L=0.40, TF=0.162, R2=0.994) ===
   2.0% |                          ---                           |
   1.8% |                        #-###-                          |
   1.5% |                ...... - #   #-                         |
   1.3% |              ..      ##      #-                        |
   1.0% |            ..      ##  ..     #-                       |
   0.8% |          ..      ##-     .     ##                      |
   0.5% |       ...     ###--       ..     #-                    |
   0.3% | ......  ######---           ...   ###                  |
   0.0% |#########-----                  ......##################|
        +--------------------------------------------------------+
        80bp                   170bp                  260bp
        Legend: #=observed  -=normal(166bp)  .=tumor(143bp)
```

```text
=== EVOLUTION (ADAPTIVE: TTP=300d, Dose=210.0, Nadir=0.24) ===
  1.00 |                                                          |
  0.89 |                                                       ***|
  0.78 |                                          *************RRR|
  0.67 |                                    ******RRRRRRRR        |
  0.56 |*         **          **        ****RRRRR                 |
  0.44 | *      **SS*      ***  ********RRRR                      |
  0.33 | S*  ***SS  S*  ***   S    RRRR                           |
  0.22 |  S**SSS     S**   SSSRSRRR                               |
  0.11 |   SS    RRRRRSSSSSR    SS                                |
  0.00 |RRRRRRRRR                 SSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSS|
       +----------------------------------------------------------+
  Drug |===........===.........===================================|
       Legend: *=total  S=sensitive  R=resistant  ==drugA  B=drugB  .=holiday
```

```text
=== SOBOL SENSITIVITY INDICES (N=8, mean=62.7, sd=22.0) ===
  Param     S1     ST     [S1='#', ST='=']
  r_r1     0.935  1.000  |############################==|
  alpha_sr 0.000  0.070  |==............................|
  k_sp     0.000  0.026  |=.............................|
  r_s      0.000  0.024  |=.............................|
  k_kill_a 0.000  0.003  |..............................|
```

---

## 9. Architectural Trade-offs, Assumptions & Limitations

1. **Infinite-Sites Approximation**: Clonal phylogeny reconstruction assumes no back-mutations or recurrent identical SNVs across parallel lineages; subclonal copy-number losses overlapping tracked SNVs can violate the sum rule and require relaxed tolerance or post-hoc filtering.
2. **Built-in Reference Catalogs**: The COSMIC-like `SBS96`/`DBS78`/`ID83` profiles shipped in `catalog.py` are literature-grounded parametric approximations for deterministic standalone testing rather than verbatim redistributed COSMIC database files. Custom external matrices can be passed directly into every refitting, matching, and attribution function.
3. **Headless Zero-Extension Dependencies**: Avoiding C-extension bioinformatics wrappers (`pysam`, `cyvcf2`, `pymc`) guarantees fast cross-platform installs (`6/6` CI matrix) at the cost of lower throughput on whole-genome BAM/VCF files exceeding $10^6$ loci.
4. **Spatial PDE Homogeneity**: `solve_spatial_oxygen_drug_pde` assumes isotropic diffusivity and uniform capillary Dirichlet boundaries around a circular 2D tumor cross-section; irregular angiogenic sprouting and interstitial fluid pressure gradients are not modeled.
5. **DPMM Scaling**: Collapsed Gibbs sampling runs comfortably for targeted/exome mutation sets ($N \le 10^3$ variants, ~1-3 seconds after vectorized NumPy log-sum-exp optimization), whereas ultra-hypermutated WGS cohorts benefit from `cluster_subclones_em` or downsampled clonal markers.
6. **Non-Proportional Hazards & Frailty**: Cox PH reports scaled Schoenfeld correlation $p$-values to flag violations, and competing risks are summarized nonparametrically via Aalen-Johansen CIF rather than full Fine-Gray subdistribution hazard regression.

---

## 10. License & Research Disclaimer

Released under the **MIT License** (see [LICENSE](LICENSE)).

> **Research Software Notice**: Somatrix is a computational bioinformatics and mathematical modeling toolkit intended solely for academic research, algorithmic benchmarking, and educational exploration. It is **not** a clinically validated diagnostic device (IVD/LDT) and must not be used for patient diagnosis, prognosis, or treatment selection.
