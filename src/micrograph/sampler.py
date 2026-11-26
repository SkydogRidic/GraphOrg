"""微图采样器：给定 seed 节点批，返回其社区微图（节点集 + 诱导边 + seed 位置）。

申报书设计：seed 不再做 k-hop 采样，而是定位其所属社区，将该社区全部节点及内部边
作为微图主体；可选纳入边界节点（跨社区邻居）以保持结构完整（--mg-border）。
微图静态复用：社区离线固定，训练期只做"查表 + 取诱导边"，无动态采样开销。
"""
import numpy as np

from prepartition.ecc import undirected_csr


class MicrographBatcher:
    def __init__(self, adj_coo, index, border=True):
        self.csr = undirected_csr(adj_coo)
        self.idx = index
        self.border = border

    def build(self, seeds):
        """seeds: 全局 nid 数组 -> dict(nodes, ei(2,E 局部), seeds_local, norm_w, n_nodes)。"""
        seeds = np.asarray(seeds, dtype=np.int64)
        cids = np.unique(self.idx.node2cid[seeds])
        nodes = self.idx.nodes_of(cids)
        indptr = self.csr.indptr

        def _nbrs(nd):
            cnt = np.diff(indptr)[nd]
            tot = int(cnt.sum())
            if tot == 0:
                return np.array([], np.int64)
            starts = indptr[nd]
            cc = np.arange(tot) - np.repeat(np.cumsum(cnt) - cnt, cnt)
            return self.csr.indices[np.repeat(starts, cnt) + cc]

        if self.border and len(nodes):
            nbr = _nbrs(nodes)
            ip = np.searchsorted(nodes, nbr)
            outside = ~((ip < len(nodes)) & (nodes[np.minimum(ip, len(nodes) - 1)] == nbr))
            nodes = np.union1d(nodes, nbr[outside])
        nodes = np.ascontiguousarray(nodes)
        n = len(nodes)

        cols = _nbrs(nodes)
        cnt = np.diff(indptr)[nodes]
        rows_g = np.repeat(nodes, cnt)
        ip = np.searchsorted(nodes, cols)
        ok = (ip < n) & (nodes[np.minimum(ip, n - 1)] == cols)
        src = np.searchsorted(nodes, rows_g[ok])
        dst = np.minimum(ip, n - 1)[ok]

        # 加自环 + 对称归一化权重 1/sqrt(d_i d_j)
        ei = np.stack([np.concatenate([src, np.arange(n)]),
                       np.concatenate([dst, np.arange(n)])])
        d = np.bincount(ei[0], minlength=n).astype(np.float64)
        norm_w = 1.0 / np.sqrt(d[ei[0]] * d[ei[1]])
        seeds_local = np.searchsorted(nodes, seeds)
        return {'nodes': nodes, 'ei': ei, 'seeds_local': seeds_local,
                'norm_w': norm_w.astype(np.float32), 'n_nodes': n}
