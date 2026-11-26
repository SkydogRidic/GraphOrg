"""有约束 Louvain 社区发现（项目创新点二的离线聚类核）。

在社区规模上限 N_max 约束下最大化模块度（可带分辨率参数 γ）：
    移动 v 到社区 c 的收益（标准 Louvain 一阶形式）：
        gain(c) = k_v_in(c)/m - γ * Σ_tot(c) * k_v / (2 m^2)
    约束：|c| + 1 ≤ N_max。
N_max 由 GNN 层数 k 动态设定（申报书：N_max = 2^k × 128，可用 nmax_mult 做敏感性）。
"""
import numpy as np
import scipy.sparse as spsp  # noqa: F401  (保留以便扩展)

from prepartition.ecc import undirected_csr


def constrained_louvain(adj_coo, n_max, resolution=1.0, max_passes=10, seed=0):
    """返回 node -> community id（压缩后的连续 id）的 int64 数组。"""
    a = undirected_csr(adj_coo)
    n = a.shape[0]
    deg = np.diff(a.indptr).astype(np.float64)
    m = deg.sum() / 2.0
    if m <= 0:
        return np.zeros(n, np.int64)
    c2m = 2.0 * m * m

    comm = np.arange(n)
    sigma = deg.copy()          # 社区内度数总和（含自身）
    size = np.ones(n)           # 社区大小
    rng = np.random.RandomState(seed)

    for _ in range(max_passes):
        moved = 0
        for v in rng.permutation(n):
            kv = deg[v]
            if kv == 0:
                continue
            nbrs = a.indices[a.indptr[v]:a.indptr[v + 1]]
            cv = comm[v]
            cids, cnts = np.unique(comm[nbrs], return_counts=True)  # 比全域 bincount 快两个量级
            kv_in = cnts.astype(np.float64)

            own_pos = np.searchsorted(cids, cv)
            kv_in_own = kv_in[own_pos] if (own_pos < len(cids) and cids[own_pos] == cv) else 0.0

            sigma_c = sigma[cids].copy()
            size_c = size[cids].copy()
            in_own = cids == cv
            sigma_c[in_own] -= kv          # 移出 v 后的自身社区
            size_c[in_own] -= 1

            gain = kv_in / m - resolution * sigma_c * kv / c2m
            if in_own.any():
                gain_own = kv_in_own / m - resolution * sigma_c[in_own][0] * kv / c2m
            else:  # v 所在社区无邻接点（如单点社区）：留下收益仅含自身社区项
                gain_own = -resolution * (sigma[cv] - kv) * kv / c2m
            delta = gain - gain_own
            delta[in_own] = -1.0           # 留在原地不作为"移动"

            ok = (size_c + 1 <= n_max) & (delta > 0)
            if not ok.any():
                continue
            best = cids[np.argmax(np.where(ok, delta, -np.inf))]
            # 执行移动
            sigma[cv] -= kv
            size[cv] -= 1
            sigma[best] += kv
            size[best] += 1
            comm[v] = best
            moved += 1
        if moved == 0:
            break

    _, comm = np.unique(comm, return_inverse=True)
    return comm.astype(np.int64)
