"""共邻加权（边聚类系数 ECC）权重计算库 —— 项目创新点一的核心度量。

对无向图中的边 (i, j)：

    ECC(i, j) = z_ij / min(k_i - 1, k_j - 1)

其中 z_ij = |N(i) ∩ N(j)|（共同邻居数），k_i 为度数。ECC 越高说明该边越"社区内部"，
划分时应尽量不切断（作为 METIS 的边权重，最小化加权边切割）。

实现要点：
- 精确计算，分块稀疏矩阵乘（行块预算控内存），只保留落在边位置上的 (A A^T) 条目；
- 复杂度 O(Σ_i d_i^2) 的稀疏 flops、O(预算) 内存，离线一次性成本；
- 大图（reddit 级）若过慢，可用 --approx 抽样邻居估计 z_ij（牺牲精度换时间）。
"""
import numpy as np
import scipy.sparse as spsp


def undirected_csr(adj_coo):
    """有向 coo 邻接 -> 无向二值 CSR（去重、去自环）。"""
    n = adj_coo.shape[0]
    r = np.concatenate([adj_coo.row, adj_coo.col])
    c = np.concatenate([adj_coo.col, adj_coo.row])
    m = r != c
    r, c = r[m], c[m]
    a = spsp.coo_matrix((np.ones(len(r), np.int8), (r, c)), shape=(n, n))
    a.sum_duplicates()
    a.data[:] = 1
    return a.tocsr()


def _approx_common_neighbors(a, ei, ej, samples=64, seed=0):
    """MinHash 式抽样估计 |N(i)∩N(j)|：随机取 samples 个邻居做签名比对（大图退路）。"""
    rng = np.random.RandomState(seed)
    n = a.shape[0]
    deg = np.diff(a.indptr)
    z = np.zeros(len(ei), np.int64)
    for _ in range(samples):
        # 每个点随机选一个邻居作为签名分量
        sig = np.empty(n, np.int64)
        nz = deg > 0
        pick = (rng.random_sample(nz.sum()) * deg[nz]).astype(np.int64)
        sig[nz] = a.indices[a.indptr[:-1][nz] + pick]
        sig[~nz] = -1
        z += (sig[ei] == sig[ej]) & (sig[ei] >= 0)
    # E[z/samples] = |∩| / min? MinHash 相似度 = |∩|/|∪|；换算到 z：z ≈ sim * |∪|
    union = deg[ei] + deg[ej] - z  # 用当前估计自洽近似
    sim = z / float(samples)
    return np.round(sim * union).astype(np.int64)


def ecc_edge_weights(adj_coo, degree_budget=2_000_000, approx=0):
    """返回 (ei, ej, ecc)：无向每条边一次（ei < ej）及其 ECC 权重（float, [0,1]）。

    adj_coo: 数据集 adj.npz 读入的 coo（有向存储）。
    approx>0: 启用抽样估计（采样次数），否则精确分块 matmul。
    """
    a = undirected_csr(adj_coo)
    n = a.shape[0]
    deg = np.diff(a.indptr).astype(np.int64)
    # 无向边集（i < j）
    rows = np.repeat(np.arange(n), deg)
    cols = a.indices
    m = rows < cols
    ei, ej = rows[m], cols[m]

    if approx > 0:
        z = _approx_common_neighbors(a, ei, ej, samples=approx)
    else:
        z = np.zeros(len(ei), np.int64)
        # 边集按行号排序（rows 已递增）→ 按行块累积
        order = np.arange(len(ei))
        ptr = 0
        # 预建边查找：key = ei * n + ej
        keys = ei.astype(np.int64) * n + ej
        while ptr < n:
            d = deg[ptr:]
            cum = np.cumsum(d)
            take = np.searchsorted(cum, degree_budget) + 1
            blk = slice(ptr, min(ptr + max(int(take), 1), n))
            ptr = blk.stop
            if deg[blk].sum() == 0:
                continue
            w = a[blk].dot(a.T)              # 共同邻居计数（块行 × 全列）
            w = w.multiply(a[blk])           # 只保留边位置
            w = w.tocoo()
            if w.nnz == 0:
                continue
            wr, wc, wd = w.row, w.col, w.data.astype(np.int64)
            keep = wr < wc                    # 无向边只取一次
            wr, wc, wd = wr[keep], wc[keep], wd[keep]
            k = (wr + blk.start).astype(np.int64) * n + wc
            idx = np.searchsorted(keys, k)
            hit = (idx < len(keys)) & (keys[np.minimum(idx, len(keys) - 1)] == k)
            z[idx[hit]] = wd[hit]
    denom = np.minimum(np.maximum(deg[ei] - 1, 1), np.maximum(deg[ej] - 1, 1))
    ecc = z / denom
    return ei, ej, ecc


def ecc_to_metis_eweights(adj_coo, scale=1000, alpha=0.0, **kw):
    """把 ECC 转成 METIS 整数边权（≥1），按"有向邻接表条目"顺序返回。

    邻接表构造方式与 prepartition/metis.py 完全一致（tmp_dict[r].add(c) 的去重出邻接），
    保证加权版与基线版输入图同构、仅权重不同。
    alpha: 底权参数，w = max(1, round(scale*(ecc+alpha)/(1+alpha)))；alpha=0 为纯 ECC，
    alpha>0 给低 ECC 边（如 hub 星形臂）保留底权，避免被 METIS 当作"便宜边"优先切断。
    返回 (adjacency_list, eweights_nested, stats)：eweights_nested[i] 与 adjacency_list[i] 逐位对应。
    """
    n = adj_coo.shape[0]
    ei, ej, ecc = ecc_edge_weights(adj_coo, **kw)
    if alpha > 0:
        ecc = (ecc + alpha) / (1.0 + alpha)
    # 无向 ECC 查表（双向）
    keys = ei.astype(np.int64) * n + ej
    order = np.argsort(keys)
    keys_s, vals = keys[order], ecc[order]

    tmp = {k: set() for k in range(n)}
    for r, c in zip(adj_coo.row, adj_coo.col):
        tmp[r].add(c)
    adjacency_list, ew_nested = [], []
    miss = 0
    for i in range(n):
        nbrs = np.array(list(tmp[i]), dtype=np.int64)
        adjacency_list.append(nbrs)
        if len(nbrs) == 0:
            ew_nested.append(np.array([], np.int64))
            continue
        lo = np.minimum(i, nbrs).astype(np.int64) * n + np.maximum(i, nbrs)
        idx = np.searchsorted(keys_s, lo)
        ok = idx < len(keys_s)
        ok &= keys_s[np.minimum(idx, len(keys_s) - 1)] == lo
        w = np.where(ok, vals[np.minimum(idx, len(vals) - 1)], 0.0)
        miss += int((~ok).sum())
        ew_nested.append(np.maximum(1, np.round(w * scale)).astype(np.int64))
    stats = {'n_edges_undirected': len(ei), 'mean_ecc': float(ecc.mean()),
             'max_ecc': float(ecc.max()), 'lookup_miss': miss}
    return adjacency_list, ew_nested, stats


def cut_metrics(adj_coo, membership, ecc=None):
    """划分质量指标：无边切割数 + ECC 加权切割和（越小越好）。"""
    r, c = adj_coo.row, adj_coo.col
    cut = membership[r] != membership[c]
    out = {'edge_cut': int(cut.sum())}
    if ecc is not None:
        n = adj_coo.shape[0]
        # 有向边 (r,c) 的 ECC = 无向 ECC(r,c)
        ei, ej, e = ecc
        keys = ei.astype(np.int64) * n + ej
        order = np.argsort(keys)
        ks, vs = keys[order], e[order]
        lo = np.minimum(r, c).astype(np.int64) * n + np.maximum(r, c)
        idx = np.searchsorted(ks, lo)
        ok = (idx < len(ks)) & (ks[np.minimum(idx, len(ks) - 1)] == lo)
        w = np.where(ok, vs[np.minimum(idx, len(vs) - 1)], 0.0)
        out['ecc_cut'] = float(w[cut].sum())
    return out
