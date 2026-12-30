"""2D spatial tumor microenvironment PDE, biopsy sampling bias, and Moran's I.

Models diffusion-limited oxygen and therapeutic drug penetration inside a
2D solid tumor cross-section using an iterative Gauss-Seidel / SOR elliptic
reaction-diffusion solver, quantifying hypoxic rim and necrotic interior zones.
Also quantifies multi-region biopsy sampling bias (the illusion of clonality),
spatial mixing entropy, Moran's I autocorrelation, and a Mantel permutation test
linking physical biopsy distance to clonal phylogenetic divergence.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class SpatialPDEField:
    """Steady-state 2D oxygen and drug concentration maps inside a tumor slice."""

    grid_size: int
    domain_mm: float
    tumor_mask: np.ndarray
    oxygen_field: np.ndarray  # normalized [0, 1] relative to capillary blood
    drug_field: np.ndarray  # normalized [0, 1]
    proliferative_fraction: float
    hypoxic_fraction: float
    necrotic_fraction: float
    mean_drug_penetration: float


@dataclass(frozen=True)
class SpatialSamplingReport:
    """Assessment of single-biopsy illusion of clonality vs multi-region sampling."""

    n_biopsies: int
    true_global_clones: int
    mean_clones_detected_single: float
    illusion_of_clonality_rate: float
    morans_i: float
    morans_z: float
    mantel_r: float
    mantel_p: float
    mixing_entropy: float


def solve_spatial_oxygen_drug_pde(
    grid_size: int = 33,
    domain_mm: float = 10.0,
    tumor_radius_mm: float = 3.8,
    o2_consumption: float = 2.4,
    drug_uptake: float = 1.6,
    hypoxia_thresh: float = 0.25,
    necrosis_thresh: float = 0.08,
    omega_sor: float = 1.55,
    max_iter: int = 450,
    tol: float = 1e-4,
) -> SpatialPDEField:
    """Solve 2D steady-state screened-Poisson reaction-diffusion inside a tumor.

    Solves ``D * laplacian(u) - k(x, y) * u = 0`` with Dirichlet vascular rim
    boundary condition ``u = 1`` outside the tumor boundary using Successive
    Over-Relaxation (SOR) on a uniform finite-difference grid.
    """
    n = int(grid_size)
    coords = np.linspace(-domain_mm / 2.0, domain_mm / 2.0, n)
    xx, yy = np.meshgrid(coords, coords)
    rr = np.sqrt(xx ** 2 + yy ** 2)
    mask = rr <= tumor_radius_mm
    h = domain_mm / float(max(1, n - 1))
    h2 = h ** 2

    def _solve(decay: float) -> np.ndarray:
        u = np.ones((n, n), dtype=np.float64)
        k_field = np.where(mask, decay, 0.0)
        denom = 4.0 + h2 * k_field
        for _ in range(max_iter):
            max_diff = 0.0
            for i in range(1, n - 1):
                for j in range(1, n - 1):
                    if not mask[i, j]:
                        continue
                    nb = u[i - 1, j] + u[i + 1, j] + u[i, j - 1] + u[i, j + 1]
                    target = nb / denom[i, j]
                    new_val = (1.0 - omega_sor) * u[i, j] + omega_sor * target
                    new_val = max(0.0, min(1.0, new_val))
                    diff = abs(new_val - u[i, j])
                    if diff > max_diff:
                        max_diff = diff
                    u[i, j] = new_val
            if max_diff < tol:
                break
        return u

    o2 = _solve(o2_consumption)
    drug = _solve(drug_uptake)
    tum_o2 = o2[mask]
    n_tum = max(1, int(tum_o2.size))
    necrotic = float(np.sum(tum_o2 < necrosis_thresh)) / float(n_tum)
    hypoxic = float(np.sum((tum_o2 >= necrosis_thresh) & (tum_o2 < hypoxia_thresh))) / float(n_tum)
    prolif = float(np.sum(tum_o2 >= hypoxia_thresh)) / float(n_tum)
    mean_drug = float(np.mean(drug[mask])) if tum_o2.size else 1.0

    return SpatialPDEField(
        grid_size=n,
        domain_mm=domain_mm,
        tumor_mask=mask,
        oxygen_field=o2,
        drug_field=drug,
        proliferative_fraction=prolif,
        hypoxic_fraction=hypoxic,
        necrotic_fraction=necrotic,
        mean_drug_penetration=mean_drug,
    )


def compute_morans_i(
    coords: np.ndarray,
    values: np.ndarray,
    length_scale: float = 2.0,
) -> tuple[float, float]:
    """Compute spatial autocorrelation Moran's ``I`` and Gaussian-approx z-score."""
    xy = np.asarray(coords, dtype=np.float64)
    x = np.asarray(values, dtype=np.float64).ravel()
    n = x.shape[0]
    if n < 4:
        return 0.0, 0.0
    dx = xy[:, None, :] - xy[None, :, :]
    dist = np.sqrt(np.sum(dx ** 2, axis=2))
    w = np.exp(-0.5 * (dist / max(length_scale, 1e-6)) ** 2)
    np.fill_diagonal(w, 0.0)
    s0 = float(np.sum(w))
    if s0 <= 1e-12:
        return 0.0, 0.0
    xc = x - float(np.mean(x))
    denom = float(np.sum(xc ** 2))
    if denom <= 1e-12:
        return 0.0, 0.0
    num = float(xc @ w @ xc)
    moran_i = (float(n) / s0) * (num / denom)
    expected_i = -1.0 / float(n - 1)
    # Approximate randomization variance using row/column weight sums.
    s1 = 0.5 * float(np.sum((w + w.T) ** 2))
    s2 = float(np.sum((np.sum(w, axis=1) + np.sum(w, axis=0)) ** 2))
    n_f = float(n)
    var_i = (n_f * ((n_f ** 2 - 3.0 * n_f + 3.0) * s1 - n_f * s2 + 3.0 * (s0 ** 2))) / (
        (n_f - 1.0) * (n_f - 2.0) * (n_f - 3.0) * (s0 ** 2)
    ) - (expected_i ** 2)
    z = (moran_i - expected_i) / float(np.sqrt(max(var_i, 1e-10)))
    return float(moran_i), float(z)


def mantel_permutation_test(
    dist_a: np.ndarray,
    dist_b: np.ndarray,
    n_perm: int = 199,
    seed: int = 42,
) -> tuple[float, float]:
    """Compute Mantel Pearson correlation between two symmetric distance matrices."""
    a = np.asarray(dist_a, dtype=np.float64)
    b = np.asarray(dist_b, dtype=np.float64)
    n = a.shape[0]
    if n < 4:
        return 0.0, 1.0
    iu = np.triu_indices(n, k=1)
    va = a[iu]
    vb = b[iu]
    if float(np.std(va)) < 1e-12 or float(np.std(vb)) < 1e-12:
        return 0.0, 1.0
    r_obs = float(stats.pearsonr(va, vb).statistic)
    rng = np.random.default_rng(seed)
    ge_cnt = 1
    for _ in range(n_perm):
        perm = rng.permutation(n)
        bp = b[np.ix_(perm, perm)][iu]
        rp = float(stats.pearsonr(va, bp).statistic)
        if rp >= r_obs:
            ge_cnt += 1
    return r_obs, float(ge_cnt) / float(n_perm + 1)


def simulate_spatial_sampling_bias(
    n_cells: int = 360,
    n_biopsies: int = 8,
    seed: int = 42,
) -> SpatialSamplingReport:
    """Simulate a spatially segregated 4-clone tumor and quantify biopsy bias."""
    rng = np.random.default_rng(seed)
    centers = np.array(
        [
            [-1.6, -1.2],  # clone 0 (ancestral core-adjacent)
            [1.6, -1.0],   # clone 1
            [1.2, 1.7],    # clone 2
            [-1.5, 1.6],   # clone 3
        ],
        dtype=np.float64,
    )
    clone_ids = rng.integers(0, 4, size=n_cells)
    coords = centers[clone_ids] + rng.normal(0.0, 0.85, size=(n_cells, 2))
    moran_i, moran_z = compute_morans_i(coords, clone_ids.astype(np.float64), length_scale=1.6)

    # Spatial mixing entropy via k=8 nearest-neighbor clone labels.
    ent_sum = 0.0
    for i in range(n_cells):
        dists = np.sum((coords - coords[i]) ** 2, axis=1)
        nn = np.argsort(dists)[1:9]
        labs = clone_ids[nn]
        counts = np.bincount(labs, minlength=4).astype(np.float64)
        p = counts / max(float(np.sum(counts)), 1.0)
        nz = p[p > 1e-12]
        ent_sum += float(-np.sum(nz * np.log(nz)) / np.log(4.0))
    mix_ent = ent_sum / float(n_cells)

    # Place biopsies across sectors and compute clonal frequency vectors.
    biopsy_angles = np.linspace(0.0, 2.0 * np.pi, n_biopsies, endpoint=False)
    biopsy_xy = np.column_stack([2.1 * np.cos(biopsy_angles), 2.1 * np.sin(biopsy_angles)])
    freqs = np.zeros((n_biopsies, 4), dtype=np.float64)
    detected_counts: list[int] = []
    illusion_hits = 0

    for b_i in range(n_biopsies):
        d = np.sqrt(np.sum((coords - biopsy_xy[b_i]) ** 2, axis=1))
        in_core = d <= 1.45
        if int(np.sum(in_core)) < 8:
            in_core = np.zeros(n_cells, dtype=bool)
            in_core[np.argsort(d)[:12]] = True
        cnt = np.bincount(clone_ids[in_core], minlength=4).astype(np.float64)
        p = cnt / max(float(np.sum(cnt)), 1.0)
        freqs[b_i] = p
        det = int(np.sum(p >= 0.08))
        detected_counts.append(det)
        # Illusion of clonality: locally dominant (>70%) clone that is not globally clonal.
        if float(np.max(p)) >= 0.70:
            illusion_hits += 1

    phys_dist = np.sqrt(np.sum((biopsy_xy[:, None, :] - biopsy_xy[None, :, :]) ** 2, axis=2))
    gen_dist = np.sqrt(np.sum((freqs[:, None, :] - freqs[None, :, :]) ** 2, axis=2))
    mantel_r, mantel_p = mantel_permutation_test(phys_dist, gen_dist, n_perm=149, seed=seed)

    return SpatialSamplingReport(
        n_biopsies=n_biopsies,
        true_global_clones=4,
        mean_clones_detected_single=float(np.mean(detected_counts)),
        illusion_of_clonality_rate=float(illusion_hits) / float(n_biopsies),
        morans_i=moran_i,
        morans_z=moran_z,
        mantel_r=mantel_r,
        mantel_p=mantel_p,
        mixing_entropy=mix_ent,
    )
