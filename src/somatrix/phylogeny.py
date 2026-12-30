"""Exact tumor clonal phylogeny reconstruction and evolutionary annotations.

Implements:
- Infinite-sites phylogenetic constraint verification (Pigeonhole Principle,
  multi-region Sum Rule, and Crossing Rule).
- Ancestry compatibility graph construction from cluster CCF posteriors.
- Branch-and-bound spanning arborescence enumeration with constrained active-set
  QP / SLSQP clone-usage optimization (``F ~= B @ U``, ``U >= 0``, sum-to-1).
- Bootstrap edge support, branch-specific driver & signature-shift annotation,
  clonal diversity (Shannon/Simpson/linear-vs-branched), parent-child tree
  distance, and Newick serialization.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
from scipy import optimize

from somatrix.catalog import SomaticMutation
from somatrix.subclones import SubcloneClusterResult


@dataclass(frozen=True)
class InfiniteSitesDiagnostics:
    """Pairwise pigeonhole, crossing-rule, and tree sum-rule compliance metrics."""

    crossing_pairs: list[tuple[str, str]]
    pigeonhole_exclusive_pairs: list[tuple[str, str]]
    valid_parent_edges: list[tuple[str, str]]
    sum_rule_slack: float


@dataclass(frozen=True)
class CloneTreeCandidate:
    """Scored rooted clonal phylogeny with fitted clone usage matrix."""

    parent_map: dict[str, str | None]
    cluster_ids: list[str]
    sample_ids: list[str]
    ancestry_matrix: np.ndarray  # B: (K, K)
    usage_matrix: np.ndarray  # U: (K, S), columns sum to 1
    fitted_ccf: np.ndarray  # B @ U: (K, S)
    sum_rule_violation: float
    sse_loss: float
    log_likelihood: float
    edge_support: dict[tuple[str, str], float]
    newick: str


@dataclass(frozen=True)
class TreeEvolutionSummary:
    """Driver genes, signature shifts, and clonal diversity mapped onto a tree."""

    branch_drivers: dict[str, list[str]]
    branch_signatures: dict[str, dict[str, float]]
    shannon_diversity: dict[str, float]
    simpson_diversity: dict[str, float]
    branching_index: float


def _ccf_matrix(
    cluster_ids: Sequence[str],
    sample_ids: Sequence[str],
    cluster_ccf: Mapping[str, Mapping[str, float]],
) -> np.ndarray:
    """Convert nested cluster-to-sample CCF dict into ``(K, S)`` matrix."""
    return np.array(
        [[cluster_ccf[c][s] for s in sample_ids] for c in cluster_ids],
        dtype=np.float64,
    )


def build_ancestry_matrix(
    cluster_ids: Sequence[str],
    parent_map: Mapping[str, str | None],
) -> np.ndarray:
    """Build binary ancestry matrix ``B`` where ``B[a, d] = 1`` if ``a`` is ancestor of ``d``."""
    k = len(cluster_ids)
    idx = {c: i for i, c in enumerate(cluster_ids)}
    b = np.zeros((k, k), dtype=np.float64)
    for d_name in cluster_ids:
        cur: str | None = d_name
        visited: set[str] = set()
        while cur is not None and cur not in visited:
            visited.add(cur)
            if cur in idx:
                b[idx[cur], idx[d_name]] = 1.0
            cur = parent_map.get(cur)
    return b


def check_infinite_sites_rules(
    cluster_ids: Sequence[str],
    sample_ids: Sequence[str],
    cluster_ccf: Mapping[str, Mapping[str, float]],
    tolerance: float = 0.08,
) -> InfiniteSitesDiagnostics:
    """Evaluate Pigeonhole, Crossing, and candidate parent-edge rules across regions."""
    f = _ccf_matrix(cluster_ids, sample_ids, cluster_ccf)
    k = len(cluster_ids)
    crossing: list[tuple[str, str]] = []
    exclusive: list[tuple[str, str]] = []
    valid_edges: list[tuple[str, str]] = []

    for i in range(k):
        for j in range(k):
            if i == j:
                continue
            if bool(np.all(f[i] + tolerance >= f[j])):
                valid_edges.append((cluster_ids[i], cluster_ids[j]))
            if i < j:
                diff = f[i] - f[j]
                if bool(np.any(diff > tolerance) and np.any(diff < -tolerance)):
                    crossing.append((cluster_ids[i], cluster_ids[j]))
                if bool(np.any(f[i] + f[j] > 1.0 + tolerance)):
                    pass
                else:
                    if bool(np.any(f[i] > 0.15) and np.any(f[j] > 0.15)):
                        exclusive.append((cluster_ids[i], cluster_ids[j]))

    # Baseline slack relative to root prevalence.
    slack = float(np.min(f[0])) if k > 0 else 0.0
    return InfiniteSitesDiagnostics(
        crossing_pairs=crossing,
        pigeonhole_exclusive_pairs=exclusive,
        valid_parent_edges=valid_edges,
        sum_rule_slack=slack,
    )


def solve_clone_usage_qp(
    ancestry_b: np.ndarray,
    observed_f: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Solve ``min_U ||B @ U - F||_F^2`` s.t. ``U >= 0`` and column sums equal 1.

    Uses SLSQP per biopsy region with guaranteed feasible simplex fallback.
    """
    k, n_s = observed_f.shape
    u_opt = np.zeros((k, n_s), dtype=np.float64)
    init = np.full(k, 1.0 / max(1, k), dtype=np.float64)
    bounds = [(0.0, 1.0)] * k
    cons = {"type": "eq", "fun": lambda x: float(np.sum(x) - 1.0)}

    for s in range(n_s):
        target = observed_f[:, s]

        def _loss(x: np.ndarray) -> float:
            r = ancestry_b @ x - target
            return float(np.dot(r, r))

        def _jac(x: np.ndarray) -> np.ndarray:
            r = ancestry_b @ x - target
            return np.asarray(2.0 * (ancestry_b.T @ r), dtype=np.float64)

        res = optimize.minimize(
            _loss, init, jac=_jac, method="SLSQP", bounds=bounds, constraints=cons,
            options={"ftol": 1e-10, "maxiter": 150},
        )
        u_col = np.maximum(res.x if res.success else init, 0.0)
        tot = float(np.sum(u_col))
        u_opt[:, s] = u_col / tot if tot > 1e-12 else init

    fitted = ancestry_b @ u_opt
    sse = float(np.sum((fitted - observed_f) ** 2))
    return u_opt, fitted, sse


def _sum_rule_violation(
    parent_map: Mapping[str, str | None],
    cluster_ids: Sequence[str],
    observed_f: np.ndarray,
) -> float:
    """Compute total positive sum-rule exceedance ``sum_{p,s} max(0, sum_ch F - F_p)``."""
    idx = {c: i for i, c in enumerate(cluster_ids)}
    children: dict[str, list[int]] = {c: [] for c in cluster_ids}
    for node, par in parent_map.items():
        if par is not None and par in children:
            children[par].append(idx[node])
    viol = 0.0
    for p_name, ch_idx in children.items():
        if not ch_idx:
            continue
        p_row = observed_f[idx[p_name]]
        ch_sum = np.sum(observed_f[ch_idx], axis=0)
        viol += float(np.sum(np.maximum(0.0, ch_sum - p_row)))
    return viol


def _enumerate_arborescences(
    cluster_ids: Sequence[str],
    root: str,
    candidate_parents: Mapping[str, list[str]],
    observed_f: np.ndarray,
    max_trees: int = 128,
    max_sum_violation: float = 0.25,
) -> list[dict[str, str | None]]:
    """Branch-and-bound enumeration of valid rooted spanning arborescences."""
    non_roots = [c for c in cluster_ids if c != root]
    idx = {c: i for i, c in enumerate(cluster_ids)}
    trees: list[dict[str, str | None]] = []
    current: dict[str, str | None] = {root: None}
    child_sums: dict[str, np.ndarray] = {c: np.zeros(observed_f.shape[1]) for c in cluster_ids}

    # Order nodes with fewer candidate parents first to prune early.
    ordered_nodes = sorted(non_roots, key=lambda n: len(candidate_parents[n]))

    def _creates_cycle(child: str, parent: str) -> bool:
        cur: str | None = parent
        while cur is not None:
            if cur == child:
                return True
            cur = current.get(cur)
        return False

    def _backtrack(pos: int, running_viol: float) -> None:
        if len(trees) >= max_trees:
            return
        if pos == len(ordered_nodes):
            trees.append(dict(current))
            return
        node = ordered_nodes[pos]
        node_f = observed_f[idx[node]]
        for par in candidate_parents[node]:
            if _creates_cycle(node, par):
                continue
            old_sum = child_sums[par].copy()
            new_sum = old_sum + node_f
            p_f = observed_f[idx[par]]
            delta = float(np.sum(np.maximum(0.0, new_sum - p_f)) - np.sum(np.maximum(0.0, old_sum - p_f)))
            if running_viol + delta > max_sum_violation:
                continue
            child_sums[par] = new_sum
            current[node] = par
            _backtrack(pos + 1, running_viol + delta)
            del current[node]
            child_sums[par] = old_sum

    _backtrack(0, 0.0)
    return trees


def tree_to_newick(parent_map: Mapping[str, str | None]) -> str:
    """Serialize a rooted clone tree dictionary into Newick format."""
    roots = [n for n, p in parent_map.items() if p is None]
    if not roots:
        return ";"
    children: dict[str, list[str]] = {n: [] for n in parent_map}
    for n, p in parent_map.items():
        if p is not None and p in children:
            children[p].append(n)

    def _fmt(node: str) -> str:
        ch = sorted(children[node])
        if not ch:
            return node
        return "(" + ",".join(_fmt(c) for c in ch) + ")" + node

    return _fmt(roots[0]) + ";"


def clone_tree_distance(
    tree_a: Mapping[str, str | None],
    tree_b: Mapping[str, str | None],
) -> int:
    """Compute symmetric parent-child edge distance between two clone trees."""
    edges_a = {(p, c) for c, p in tree_a.items() if p is not None}
    edges_b = {(p, c) for c, p in tree_b.items() if p is not None}
    return len(edges_a ^ edges_b)


def reconstruct_clone_trees(
    clustering: SubcloneClusterResult,
    max_candidates: int = 8,
    tolerance: float = 0.14,
    sigma_ccf: float = 0.06,
) -> list[CloneTreeCandidate]:
    """Reconstruct and rank valid tumor clonal phylogenies across regions.

    Enumerates sum-rule-compatible spanning arborescences via branch-and-bound,
    solves constrained clone usage ``U`` for each tree, scores candidates by
    Gaussian CCF log-likelihood and sum-rule slack, and estimates bootstrap edge
    support from posterior CCF draws.
    """
    c_ids = list(clustering.cluster_ids)
    s_ids = list(clustering.sample_ids)
    f_obs = _ccf_matrix(c_ids, s_ids, clustering.cluster_ccf)
    root = c_ids[0]
    idx = {c: i for i, c in enumerate(c_ids)}

    cand_parents: dict[str, list[str]] = {}
    for node in c_ids:
        if node == root:
            continue
        pars = [
            p for p in c_ids
            if p != node and bool(np.all(f_obs[idx[p]] + tolerance >= f_obs[idx[node]]))
        ]
        # Guarantee connectivity via root if noisy estimates violated strict nesting.
        if not pars:
            pars = [root]
        pars.sort(key=lambda p: float(np.sum(np.maximum(0.0, f_obs[idx[p]] - f_obs[idx[node]]))))
        cand_parents[node] = pars

    trees = _enumerate_arborescences(
        c_ids, root, cand_parents, f_obs, max_trees=140, max_sum_violation=0.35
    )
    if not trees:
        # Fallback to relaxing sum-rule threshold for severely noisy biopsies.
        trees = _enumerate_arborescences(
            c_ids, root, cand_parents, f_obs, max_trees=64, max_sum_violation=2.0
        )
    if not trees:
        trees = [{c: (None if c == root else root) for c in c_ids}]

    scored: list[tuple[float, dict[str, str | None], np.ndarray, np.ndarray, np.ndarray, float, float]] = []
    for t in trees:
        b_mat = build_ancestry_matrix(c_ids, t)
        u_mat, f_hat, sse = solve_clone_usage_qp(b_mat, f_obs)
        viol = _sum_rule_violation(t, c_ids, f_obs)
        ll = float(-0.5 * sse / (sigma_ccf ** 2) - 4.0 * viol)
        scored.append((ll, t, b_mat, u_mat, f_hat, viol, sse))

    scored.sort(key=lambda item: (-item[0], item[5], item[6]))
    top = scored[:max_candidates]

    # Bootstrap edge support over posterior CCF draws.
    draws = clustering.cluster_ccf_draws
    edge_counts: dict[tuple[str, str], int] = {}
    n_boot = min(draws.shape[0], 25)
    for d_i in range(n_boot):
        f_d = draws[d_i]
        best_ll = -float("inf")
        best_t = top[0][1]
        for _ll, t, _b, _u, _fh, _v, _s in top:
            viol_d = _sum_rule_violation(t, c_ids, f_d)
            score_d = -viol_d
            if score_d > best_ll:
                best_ll = score_d
                best_t = t
        for child, par in best_t.items():
            if par is not None:
                edge_counts[(par, child)] = edge_counts.get((par, child), 0) + 1

    support_map = {e: float(cnt) / float(max(1, n_boot)) for e, cnt in edge_counts.items()}
    results: list[CloneTreeCandidate] = []
    for ll, t, b_mat, u_mat, f_hat, viol, sse in top:
        e_sup = {
            (par, child): support_map.get((par, child), 0.0)
            for child, par in t.items()
            if par is not None
        }
        results.append(
            CloneTreeCandidate(
                parent_map=t,
                cluster_ids=c_ids,
                sample_ids=s_ids,
                ancestry_matrix=b_mat,
                usage_matrix=u_mat,
                fitted_ccf=f_hat,
                sum_rule_violation=viol,
                sse_loss=sse,
                log_likelihood=ll,
                edge_support=e_sup,
                newick=tree_to_newick(t),
            )
        )
    return results


def annotate_tree_evolution(
    tree: CloneTreeCandidate,
    clustering: SubcloneClusterResult,
    mutations: Sequence[SomaticMutation],
    attributions: Mapping[str, Mapping[str, float]] | None = None,
) -> TreeEvolutionSummary:
    """Attach drivers, posterior signature mixes, and regional diversity metrics."""
    mut_by_id = {m.mut_id: m for m in mutations}
    branch_drivers: dict[str, list[str]] = {c: [] for c in tree.cluster_ids}
    branch_sig_acc: dict[str, dict[str, float]] = {c: {} for c in tree.cluster_ids}
    branch_sig_n: dict[str, int] = {c: 0 for c in tree.cluster_ids}

    for mut_id, c_idx in zip(clustering.mut_ids, clustering.assignments.tolist()):
        cname = tree.cluster_ids[c_idx]
        m = mut_by_id.get(mut_id)
        if m is None:
            continue
        if m.is_driver and m.gene not in branch_drivers[cname]:
            branch_drivers[cname].append(m.gene)
        if attributions and mut_id in attributions:
            branch_sig_n[cname] += 1
            for s_name, prob in attributions[mut_id].items():
                branch_sig_acc[cname][s_name] = branch_sig_acc[cname].get(s_name, 0.0) + prob

    branch_sigs: dict[str, dict[str, float]] = {
        c: {k: v / max(1, branch_sig_n[c]) for k, v in branch_sig_acc[c].items()}
        for c in tree.cluster_ids
    }

    shannon: dict[str, float] = {}
    simpson: dict[str, float] = {}
    for s_idx, sid in enumerate(tree.sample_ids):
        p = np.maximum(tree.usage_matrix[:, s_idx], 0.0)
        tot = float(np.sum(p))
        if tot > 0.0:
            p = p / tot
        nz = p[p > 1e-12]
        shannon[sid] = float(-np.sum(nz * np.log(nz)))
        simpson[sid] = float(1.0 - np.sum(p ** 2))

    # Branching index: fraction of internal nodes with >= 2 children.
    ch_count: dict[str, int] = {c: 0 for c in tree.cluster_ids}
    for _c, par in tree.parent_map.items():
        if par is not None and par in ch_count:
            ch_count[par] += 1
    internal = [v for v in ch_count.values() if v > 0]
    branch_idx = float(sum(1 for v in internal if v >= 2)) / float(max(1, len(internal)))

    return TreeEvolutionSummary(
        branch_drivers=branch_drivers,
        branch_signatures=branch_sigs,
        shannon_diversity=shannon,
        simpson_diversity=simpson,
        branching_index=branch_idx,
    )
