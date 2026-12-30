"""Driver selection (dN/dS), copy-number-aware CCF inference, and DPMM clustering.

Implements:
- Context-aware Poisson-Gamma / Negative-Binomial ``dN/dS`` driver selection
  with likelihood-ratio tests and Benjamini-Hochberg FDR q-values.
- Exact copy-number and multiplicity marginalized cancer cell fraction (CCF)
  posteriors under Beta-Binomial sequencing noise across multi-region biopsies.
- Fast multi-region Binomial EM clustering with BIC model selection.
- Nonparametric Dirichlet Process Mixture Model (CRP collapsed Gibbs sampler)
  with Escobar-West Gamma concentration updates and Dahl least-squares consensus
  partitioning to eliminate MCMC label switching.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
from scipy import optimize, special, stats

from somatrix.catalog import SomaticMutation


@dataclass(frozen=True)
class DnDsGeneResult:
    """Positive/negative selection statistics for one gene."""

    gene: str
    n_syn: int
    n_mis: int
    n_non: int
    w_mis: float
    w_non: float
    lrt_stat: float
    p_value: float
    q_value: float


@dataclass(frozen=True)
class CCFPosterior:
    """Copy-number-aware cancer cell fraction posterior for one somatic mutation."""

    mut_id: str
    ccf_grid: np.ndarray
    posterior_by_sample: dict[str, np.ndarray]
    map_ccf: dict[str, float]
    mean_ccf: dict[str, float]
    prob_clonal: dict[str, float]
    expected_multiplicity: dict[str, float]


@dataclass(frozen=True)
class SubcloneClusterResult:
    """Consensus multi-region clonal cluster assignments and CCF centroids."""

    assignments: np.ndarray  # (n_mutations,)
    mut_ids: list[str]
    sample_ids: list[str]
    cluster_ids: list[str]
    cluster_ccf: dict[str, dict[str, float]]
    cluster_sizes: dict[str, int]
    cluster_ccf_draws: np.ndarray  # (n_draws, n_clusters, n_samples) for tree bootstrap
    alpha_mean: float
    log_likelihood: float
    method: str


def benjamini_hochberg(p_values: Sequence[float]) -> np.ndarray:
    """Compute Benjamini-Hochberg false discovery rate adjusted q-values."""
    p = np.asarray(p_values, dtype=np.float64)
    n = len(p)
    if n == 0:
        return np.array([], dtype=np.float64)
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * float(n) / np.arange(1, n + 1, dtype=np.float64)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    out = np.empty_like(q)
    out[order] = q
    return out


def compute_dndscv_selection(
    mutations: Sequence[SomaticMutation],
    syn_to_mis_ratio: float = 2.65,
    syn_to_non_ratio: float = 0.16,
    min_total_muts: int = 2,
) -> list[DnDsGeneResult]:
    """Compute context-calibrated Negative-Binomial ``dN/dS`` driver selection.

    Estimates global background mutation rate dispersion ``theta`` across genes
    from synonymous counts (Poisson-Gamma / NB MLE), then evaluates gene-level
    empirical-Bayes shrunken synonymous expectation ``E[n_syn]`` and computes
    exact Poisson likelihood-ratio tests for ``H0: w_mis = w_non = 1`` versus
    unconstrained ``(w_mis, w_non)`` per gene.
    """
    gene_counts: dict[str, list[int]] = {}
    for m in mutations:
        if m.gene in ("INTERGENIC", "KAT_LOCUS"):
            continue
        rec = gene_counts.setdefault(m.gene, [0, 0, 0])
        c = m.consequence.lower()
        if c == "synonymous":
            rec[0] += 1
        elif c == "missense":
            rec[1] += 1
        elif c in ("nonsense", "splice", "truncating"):
            rec[2] += 1

    eligible = {g: v for g, v in gene_counts.items() if sum(v) >= min_total_muts}
    if not eligible:
        return []

    syn_arr = np.array([v[0] for v in eligible.values()], dtype=np.float64)
    mean_syn = max(float(np.mean(syn_arr)), 0.35)

    def _nb_nll(log_alpha: float) -> float:
        a = float(np.exp(np.clip(log_alpha, -3.0, 5.0)))
        return float(
            -np.sum(
                special.gammaln(syn_arr + a)
                - special.gammaln(a)
                - special.gammaln(syn_arr + 1.0)
                + a * np.log(a / (a + mean_syn))
                + syn_arr * np.log(mean_syn / (a + mean_syn))
            )
        )

    res = optimize.minimize_scalar(_nb_nll, bounds=(-2.5, 4.5), method="bounded")
    alpha_mle = float(np.exp(res.x))

    # Empirical-Bayes Gamma posterior mean for each gene's baseline rate.
    beta_prior = alpha_mle / mean_syn
    results: list[DnDsGeneResult] = []
    raw_p: list[float] = []
    for gene, (n_syn, n_mis, n_non) in sorted(eligible.items()):
        # Posterior mean of neutral synonymous rate incorporating gene-specific n_syn.
        e_syn = (alpha_mle + n_syn) / (beta_prior + 1.0)
        e_mis = max(1e-4, e_syn * syn_to_mis_ratio)
        e_non = max(1e-4, e_syn * syn_to_non_ratio)
        w_mis = float(n_mis) / e_mis
        w_non = float(n_non) / e_non

        def _pois_ll(obs: int, lam: float) -> float:
            if obs == 0:
                return -lam
            return float(obs * np.log(max(lam, 1e-12)) - lam - special.gammaln(obs + 1.0))

        ll_null = _pois_ll(n_mis, e_mis) + _pois_ll(n_non, e_non)
        ll_alt = _pois_ll(n_mis, max(float(n_mis), 1e-6)) + _pois_ll(n_non, max(float(n_non), 1e-6))
        lrt = max(0.0, 2.0 * (ll_alt - ll_null))
        # One-sided excess enrichment test: downweight depletion-only genes.
        if w_mis <= 1.0 and w_non <= 1.0:
            p_val = 1.0
        else:
            p_val = float(1.0 - stats.chi2.cdf(lrt, df=2))
        raw_p.append(p_val)
        results.append(
            DnDsGeneResult(
                gene=gene,
                n_syn=n_syn,
                n_mis=n_mis,
                n_non=n_non,
                w_mis=w_mis,
                w_non=w_non,
                lrt_stat=lrt,
                p_value=p_val,
                q_value=1.0,
            )
        )

    q_vals = benjamini_hochberg(raw_p)
    enriched = [
        DnDsGeneResult(
            gene=r.gene,
            n_syn=r.n_syn,
            n_mis=r.n_mis,
            n_non=r.n_non,
            w_mis=r.w_mis,
            w_non=r.w_non,
            lrt_stat=r.lrt_stat,
            p_value=r.p_value,
            q_value=float(q),
        )
        for r, q in zip(results, q_vals.tolist())
    ]
    enriched.sort(key=lambda r: (r.q_value, -r.lrt_stat))
    return enriched


def _betabinom_logpmf(k: np.ndarray | int, n: np.ndarray | int, p: np.ndarray, conc: float = 120.0) -> np.ndarray:
    """Numerically stable Beta-Binomial log PMF vectorized over probability grid ``p``."""
    pc = np.clip(p, 1e-6, 1.0 - 1e-6)
    a = np.maximum(1e-4, pc * conc)
    b = np.maximum(1e-4, (1.0 - pc) * conc)
    res_log = (
        special.gammaln(n + 1.0)
        - special.gammaln(k + 1.0)
        - special.gammaln(n - k + 1.0)
        + special.gammaln(k + a)
        + special.gammaln(n - k + b)
        - special.gammaln(n + a + b)
        - special.gammaln(a)
        - special.gammaln(b)
        + special.gammaln(a + b)
    )
    return np.asarray(res_log, dtype=np.float64)


def compute_ccf_posterior(
    mutation: SomaticMutation,
    sample_ids: Sequence[str],
    purities: Mapping[str, float],
    n_grid: int = 101,
    conc: float = 120.0,
    error_rate: float = 0.002,
    use_true_multiplicity: bool = False,
) -> CCFPosterior:
    """Compute exact multiplicity-marginalized CCF posterior across tumor regions.

    For each valid integer multiplicity ``m in {1, ..., n_maj}`` and cancer cell
    fraction ``phi in [0.0, 1.0]``, the expected read frequency is:

        p(phi, m) = (rho * phi * m) / (rho * (n_maj + n_min) + 2 * (1 - rho))

    combined with sequencing error floor ``error_rate``. Multiplicity uncertainty
    is marginalized with a parsimony prior favoring ``m = 1`` for subclonal events.
    """
    grid = np.linspace(0.0, 1.0, n_grid)
    nmaj = max(1, mutation.cn_major)
    nmin = max(0, mutation.cn_minor)
    c_tot = nmaj + nmin
    if use_true_multiplicity:
        mults = [max(1, min(nmaj, mutation.multiplicity))]
    else:
        mults = list(range(1, nmaj + 1))

    post_map: dict[str, np.ndarray] = {}
    map_ccf: dict[str, float] = {}
    mean_ccf: dict[str, float] = {}
    prob_clonal: dict[str, float] = {}
    exp_mult: dict[str, float] = {}

    for sid in sample_ids:
        rho = float(np.clip(purities.get(sid, 0.7), 0.05, 1.0))
        ac = int(mutation.alt_counts.get(sid, 0))
        dp = int(mutation.depth(sid))
        if dp <= 0:
            uniform = np.full(n_grid, 1.0 / n_grid)
            post_map[sid] = uniform
            map_ccf[sid] = 0.5
            mean_ccf[sid] = 0.5
            prob_clonal[sid] = 0.1
            exp_mult[sid] = 1.0
            continue

        denom = rho * c_tot + 2.0 * (1.0 - rho)
        ll_stack = np.full((len(mults), n_grid), -np.inf, dtype=np.float64)
        for m_idx, m in enumerate(mults):
            p_raw = (rho * grid * float(m)) / denom
            p_eff = p_raw * (1.0 - error_rate) + (1.0 - p_raw) * error_rate
            # Mild parsimony prior: higher multiplicity is mainly feasible near clonality.
            if m == 1:
                prior = np.ones(n_grid, dtype=np.float64)
            else:
                prior = np.where(grid >= 0.75, 0.55 / float(m), 0.04 / float(m))
            ll_stack[m_idx] = _betabinom_logpmf(ac, dp, p_eff, conc=conc) + np.log(prior)

        marg_ll = special.logsumexp(ll_stack, axis=0)
        norm_ll = marg_ll - float(special.logsumexp(marg_ll))
        post = np.exp(norm_ll)
        post = post / max(float(np.sum(post)), 1e-12)

        # Posterior expected multiplicity at observed read count.
        m_logw = special.logsumexp(ll_stack, axis=1)
        m_prob = np.exp(m_logw - float(special.logsumexp(m_logw)))

        post_map[sid] = post
        map_ccf[sid] = float(grid[int(np.argmax(post))])
        mean_ccf[sid] = float(np.sum(grid * post))
        prob_clonal[sid] = float(np.sum(post[grid >= 0.88]))
        exp_mult[sid] = float(np.sum(np.array(mults, dtype=np.float64) * m_prob))

    return CCFPosterior(
        mut_id=mutation.mut_id,
        ccf_grid=grid,
        posterior_by_sample=post_map,
        map_ccf=map_ccf,
        mean_ccf=mean_ccf,
        prob_clonal=prob_clonal,
        expected_multiplicity=exp_mult,
    )


def _mutation_expected_vaf_factor(
    mut: SomaticMutation,
    rho: float,
) -> float:
    """Return ``rho * multiplicity / (rho * C_T + 2*(1-rho))`` mapping CCF -> VAF."""
    c_tot = max(1, mut.total_copy_number())
    denom = rho * c_tot + 2.0 * (1.0 - rho)
    mult = max(1, min(max(1, mut.cn_major), mut.multiplicity))
    return (rho * float(mult)) / max(denom, 1e-6)


def _cluster_ll_table(
    alts: np.ndarray,
    depths: np.ndarray,
    factors: np.ndarray,
    ccf_grid: np.ndarray,
    conc: float = 120.0,
) -> np.ndarray:
    """Precompute ``(n_muts, n_samples, n_grid)`` Beta-Binomial log-likelihoods."""
    n_m, n_s = alts.shape
    n_g = ccf_grid.shape[0]
    ll_tab = np.zeros((n_m, n_s, n_g), dtype=np.float64)
    for s in range(n_s):
        p_mat = np.clip(factors[:, s : s + 1] * ccf_grid[None, :], 1e-4, 0.999)
        ll_tab[:, s, :] = _betabinom_logpmf(
            alts[:, s : s + 1], depths[:, s : s + 1], p_mat, conc=conc
        )
    return ll_tab


def _dahl_consensus_partition(z_history: list[np.ndarray]) -> np.ndarray:
    """Select the MCMC partition minimizing squared distance to the PSM (Dahl 2006)."""
    n_draws = len(z_history)
    n_items = len(z_history[0])
    psm = np.zeros((n_items, n_items), dtype=np.float64)
    for z in z_history:
        psm += (z[:, None] == z[None, :]).astype(np.float64)
    psm /= float(n_draws)

    best_err = float("inf")
    best_z = z_history[-1]
    for z in z_history:
        co = (z[:, None] == z[None, :]).astype(np.float64)
        err = float(np.sum((co - psm) ** 2))
        if err < best_err:
            best_err = err
            best_z = z
    return best_z.copy()


def _relabel_clusters_by_ccf(
    assignments: np.ndarray,
    alts: np.ndarray,
    depths: np.ndarray,
    factors: np.ndarray,
    sample_ids: Sequence[str],
    min_cluster_size: int = 4,
) -> tuple[np.ndarray, list[str], dict[str, dict[str, float]], dict[str, int]]:
    """Relabel clusters in descending mean CCF order so truncal clone is ``C0``."""
    uniq, counts = np.unique(assignments, return_counts=True)
    # Keep clusters meeting minimum size; absorb tiny singleton noise into nearest valid cluster.
    valid = [int(u) for u, c in zip(uniq, counts) if c >= min_cluster_size]
    if not valid:
        valid = [int(uniq[int(np.argmax(counts))])]

    def _centroid(mask: np.ndarray) -> np.ndarray:
        vals = np.zeros(len(sample_ids), dtype=np.float64)
        for s in range(len(sample_ids)):
            dp_sum = float(np.sum(depths[mask, s] * factors[mask, s]))
            ac_sum = float(np.sum(alts[mask, s]))
            vals[s] = float(np.clip(ac_sum / max(dp_sum, 1e-6), 0.01, 1.0))
        return vals

    centroids = {cid: _centroid(assignments == cid) for cid in valid}
    relabeled = assignments.copy()
    for i in range(len(assignments)):
        if int(assignments[i]) not in centroids:
            obs = alts[i] / np.maximum(depths[i] * factors[i], 1e-6)
            best_cid = min(valid, key=lambda cid: float(np.sum((obs - centroids[cid]) ** 2)))
            relabeled[i] = best_cid

    # Recompute centroids and sort descending by mean CCF across regions.
    valid_sorted = sorted(
        valid,
        key=lambda cid: float(np.mean(_centroid(relabeled == cid))),
        reverse=True,
    )
    id_map = {old: new_i for new_i, old in enumerate(valid_sorted)}
    final_assign = np.array([id_map[int(v)] for v in relabeled], dtype=np.int64)
    cluster_ids = [f"C{i}" for i in range(len(valid_sorted))]
    cluster_ccf: dict[str, dict[str, float]] = {}
    cluster_sizes: dict[str, int] = {}
    for new_i, cname in enumerate(cluster_ids):
        mask = final_assign == new_i
        cent = _centroid(mask)
        cluster_ccf[cname] = {sid: float(cent[s]) for s, sid in enumerate(sample_ids)}
        cluster_sizes[cname] = int(np.sum(mask))

    # Snap highest-mean cluster to 1.0 when consistent with truncal clonality (>= 0.90).
    if cluster_ids:
        c0 = cluster_ccf[cluster_ids[0]]
        if min(c0.values()) >= 0.88:
            cluster_ccf[cluster_ids[0]] = {sid: 1.0 for sid in sample_ids}

    return final_assign, cluster_ids, cluster_ccf, cluster_sizes


def cluster_subclones_em(
    mutations: Sequence[SomaticMutation],
    sample_ids: Sequence[str],
    purities: Mapping[str, float],
    k_range: Sequence[int] = (2, 3, 4, 5),
    max_iter: int = 120,
    seed: int = 42,
) -> SubcloneClusterResult:
    """Cluster somatic mutations into subclones via multi-region EM with BIC."""
    n_m = len(mutations)
    n_s = len(sample_ids)
    alts = np.array([[m.alt_counts.get(sid, 0) for sid in sample_ids] for m in mutations], dtype=np.float64)
    depths = np.array([[max(1, m.depth(sid)) for sid in sample_ids] for m in mutations], dtype=np.float64)
    factors = np.array(
        [[_mutation_expected_vaf_factor(m, purities.get(sid, 0.7)) for sid in sample_ids] for m in mutations],
        dtype=np.float64,
    )

    rng = np.random.default_rng(seed)
    best_bic = float("inf")
    best_ll = -float("inf")
    best_assign = np.zeros(n_m, dtype=np.int64)
    best_centers = np.ones((1, n_s), dtype=np.float64)

    for k in k_range:
        if k < 1 or k > max(1, n_m // 4):
            continue
        for restart in range(3):
            centers = rng.uniform(0.12, 0.96, size=(k, n_s))
            centers[0] = 0.98
            weights = np.full(k, 1.0 / k, dtype=np.float64)
            prev_ll = -float("inf")
            for _ in range(max_iter):
                log_resp = np.zeros((n_m, k), dtype=np.float64)
                for c in range(k):
                    p_mat = np.clip(factors * centers[c : c + 1, :], 1e-4, 0.999)
                    log_resp[:, c] = np.log(max(weights[c], 1e-9)) + np.sum(
                        stats.binom.logpmf(alts, depths, p_mat), axis=1
                    )
                ll_i = special.logsumexp(log_resp, axis=1)
                ll_tot = float(np.sum(ll_i))
                resp = np.exp(log_resp - ll_i[:, None])
                nk = np.maximum(np.sum(resp, axis=0), 1e-6)
                weights = nk / float(n_m)
                for c in range(k):
                    num = np.sum(resp[:, c : c + 1] * alts, axis=0)
                    den = np.maximum(np.sum(resp[:, c : c + 1] * depths * factors, axis=0), 1e-6)
                    centers[c] = np.clip(num / den, 0.02, 1.0)
                if abs(ll_tot - prev_ll) < 1e-4:
                    prev_ll = ll_tot
                    break
                prev_ll = ll_tot

            n_params = k * n_s + (k - 1)
            bic = -2.0 * prev_ll + n_params * np.log(max(n_m * n_s, 2))
            if bic < best_bic:
                best_bic = bic
                best_ll = prev_ll
                best_assign = np.argmax(resp, axis=1).astype(np.int64)
                best_centers = centers.copy()

    final_assign, c_ids, c_ccf, c_sizes = _relabel_clusters_by_ccf(
        best_assign, alts, depths, factors, sample_ids
    )
    # Approximate Gaussian posterior draws around cluster centroids for tree bootstrapping.
    draws = np.zeros((25, len(c_ids), n_s), dtype=np.float64)
    for c_idx, cname in enumerate(c_ids):
        base = np.array([c_ccf[cname][sid] for sid in sample_ids], dtype=np.float64)
        se = 0.04 / np.sqrt(max(1, c_sizes[cname] / 12.0))
        draws[:, c_idx, :] = np.clip(rng.normal(base[None, :], se, size=(25, n_s)), 0.01, 1.0)

    _ = best_centers
    return SubcloneClusterResult(
        assignments=final_assign,
        mut_ids=[m.mut_id for m in mutations],
        sample_ids=list(sample_ids),
        cluster_ids=c_ids,
        cluster_ccf=c_ccf,
        cluster_sizes=c_sizes,
        cluster_ccf_draws=draws,
        alpha_mean=1.0,
        log_likelihood=best_ll,
        method="EM-BIC",
    )


def cluster_subclones_dpmm(
    mutations: Sequence[SomaticMutation],
    sample_ids: Sequence[str],
    purities: Mapping[str, float],
    n_iter: int = 90,
    burn_in: int = 35,
    max_clusters: int = 8,
    n_grid: int = 41,
    conc: float = 120.0,
    seed: int = 42,
) -> SubcloneClusterResult:
    """Cluster mutations with a nonparametric CRP collapsed Gibbs DPMM.

    Uses exact grid-marginalized Beta-Binomial cluster likelihoods across all
    biopsy regions, updates the Dirichlet Process concentration ``alpha`` via
    the Escobar-West Gamma auxiliary variable trick, and summarizes the MCMC
    trace with Dahl's least-squares consensus partition.
    """
    n_m = len(mutations)
    n_s = len(sample_ids)
    if n_m < 4:
        return cluster_subclones_em(mutations, sample_ids, purities, k_range=(1,), seed=seed)

    alts = np.array([[m.alt_counts.get(sid, 0) for sid in sample_ids] for m in mutations], dtype=np.float64)
    depths = np.array([[max(1, m.depth(sid)) for sid in sample_ids] for m in mutations], dtype=np.float64)
    factors = np.array(
        [[_mutation_expected_vaf_factor(m, purities.get(sid, 0.7)) for sid in sample_ids] for m in mutations],
        dtype=np.float64,
    )
    ccf_grid = np.linspace(0.02, 1.0, n_grid)
    log_g = np.log(float(n_grid))
    ll_tab = _cluster_ll_table(alts, depths, factors, ccf_grid, conc=conc)  # (N, S, G)

    rng = np.random.default_rng(seed)
    # Initialize from fast EM partition to accelerate chain mixing.
    init = cluster_subclones_em(mutations, sample_ids, purities, k_range=(3, 4), seed=seed)
    z = init.assignments.copy()
    alpha = 0.85

    # Maintain sufficient cluster log-likelihood sums: dict[cid] -> (S, G).
    cluster_sums: dict[int, np.ndarray] = {}
    cluster_counts: dict[int, int] = {}
    for i in range(n_m):
        cid = int(z[i])
        cluster_counts[cid] = cluster_counts.get(cid, 0) + 1
        if cid not in cluster_sums:
            cluster_sums[cid] = ll_tab[i].copy()
        else:
            cluster_sums[cid] += ll_tab[i]

    def _marg_ll(sum_sg: np.ndarray) -> float:
        row_max = np.max(sum_sg, axis=1)
        return float(np.sum(row_max + np.log(np.sum(np.exp(sum_sg - row_max[:, None]), axis=1)) - log_g))

    cluster_mll: dict[int, float] = {cid: _marg_ll(mat) for cid, mat in cluster_sums.items()}
    next_cid = max(cluster_counts.keys(), default=0) + 1
    z_history: list[np.ndarray] = []
    alpha_trace: list[float] = []

    for it in range(n_iter):
        order = rng.permutation(n_m)
        for i in order:
            old_c = int(z[i])
            cluster_counts[old_c] -= 1
            cluster_sums[old_c] -= ll_tab[i]
            if cluster_counts[old_c] <= 0:
                del cluster_counts[old_c]
                del cluster_sums[old_c]
                del cluster_mll[old_c]
            else:
                cluster_mll[old_c] = _marg_ll(cluster_sums[old_c])

            cids = list(cluster_counts.keys())
            allow_new = len(cids) < max_clusters
            n_opts = len(cids) + (1 if allow_new else 0)
            log_probs = np.empty(n_opts, dtype=np.float64)

            for idx, cid in enumerate(cids):
                new_mll = _marg_ll(cluster_sums[cid] + ll_tab[i])
                log_probs[idx] = np.log(float(cluster_counts[cid])) + (new_mll - cluster_mll[cid])
            if allow_new:
                log_probs[-1] = np.log(max(alpha, 1e-4)) + _marg_ll(ll_tab[i])

            log_probs -= float(special.logsumexp(log_probs))
            probs = np.exp(log_probs)
            chosen = int(rng.choice(n_opts, p=probs))
            if allow_new and chosen == len(cids):
                new_c = next_cid
                next_cid += 1
                z[i] = new_c
                cluster_counts[new_c] = 1
                cluster_sums[new_c] = ll_tab[i].copy()
                cluster_mll[new_c] = _marg_ll(cluster_sums[new_c])
            else:
                cid = cids[chosen]
                z[i] = cid
                cluster_counts[cid] += 1
                cluster_sums[cid] += ll_tab[i]
                cluster_mll[cid] = _marg_ll(cluster_sums[cid])

        # Escobar-West Gamma(a=1.5, b=1.0) concentration parameter update.
        k_curr = len(cluster_counts)
        eta = float(np.clip(rng.beta(alpha + 1.0, float(n_m)), 1e-6, 1.0 - 1e-6))
        a_p, b_p = 1.5, 1.0
        rate = b_p - np.log(eta)
        pi_eta = (a_p + k_curr - 1.0) / (a_p + k_curr - 1.0 + n_m * rate)
        if rng.random() < pi_eta:
            alpha = float(rng.gamma(a_p + k_curr, 1.0 / max(rate, 1e-3)))
        else:
            alpha = float(rng.gamma(a_p + k_curr - 1.0, 1.0 / max(rate, 1e-3)))
        alpha = float(np.clip(alpha, 0.08, 4.0))

        if it >= burn_in:
            z_history.append(z.copy())
            alpha_trace.append(alpha)

    consensus_z = _dahl_consensus_partition(z_history)
    final_assign, c_ids, c_ccf, c_sizes = _relabel_clusters_by_ccf(
        consensus_z, alts, depths, factors, sample_ids, min_cluster_size=6
    )

    # Sample exact conditional posterior CCF draws for each consensus cluster.
    n_draws = 40
    draws = np.zeros((n_draws, len(c_ids), n_s), dtype=np.float64)
    total_ll = 0.0
    for c_idx, cname in enumerate(c_ids):
        mask = final_assign == c_idx
        sg = np.sum(ll_tab[mask], axis=0)
        total_ll += _marg_ll(sg)
        for s in range(n_s):
            lw = sg[s] - float(special.logsumexp(sg[s]))
            p_g = np.exp(lw)
            draws[:, c_idx, s] = rng.choice(ccf_grid, size=n_draws, p=p_g)
        if c_idx == 0 and min(c_ccf[cname].values()) >= 0.88:
            draws[:, c_idx, :] = 1.0

    return SubcloneClusterResult(
        assignments=final_assign,
        mut_ids=[m.mut_id for m in mutations],
        sample_ids=list(sample_ids),
        cluster_ids=c_ids,
        cluster_ccf=c_ccf,
        cluster_sizes=c_sizes,
        cluster_ccf_draws=draws,
        alpha_mean=float(np.mean(alpha_trace)) if alpha_trace else alpha,
        log_likelihood=total_ll,
        method="DPMM-CRP-Gibbs",
    )
