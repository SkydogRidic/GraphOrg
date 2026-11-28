"""社区索引与离线缓存：有约束 Louvain 结果按参数落盘，训练时直接复用（"一次生成、反复使用"）。"""
import os

import numpy as np
import scipy.sparse as spsp

from micrograph.louvain import constrained_louvain


def n_max_of(k_layers, nmax_mult=1):
    """申报书公式：N_max = 2^k × 128（nmax_mult 用于参数敏感性实验）。

    nmax_mult 支持小数（方案 2：降上限 512→256/128 即 mult=0.5/0.25）。
    注意历史 bug：旧实现 int(nmax_mult) 会把 0.5/0.25 截成 0 → 约束恒不满足，
    2026-11-27 修正为先乘后取整。
    """
    return max(1, int(round((2 ** k_layers) * 128 * float(nmax_mult))))


def community_path(dataset, k_layers, nmax_mult=1, resolution=1.0):
    return os.path.join(dataset, 'micrograph',
                        f'louvain_r{resolution}_nmax{n_max_of(k_layers, nmax_mult)}.npy')


def get_communities(dataset, k_layers, nmax_mult=1, resolution=1.0, adj_coo=None, rank=0,
                    wait_timeout=900):
    """读缓存；不存在则 rank0 计算并写盘，其余 rank **轮询等待**缓存落盘。

    历史 bug（2026-11-27 本地 C4 运行踩到）：旧实现非 rank0 遇缓存缺失直接 assert，
    与 rank0 的"计算+写盘"存在竞态（新参数组合首次运行必现）。集群流程靠预生成+rsync
    规避，本地新组合首跑则必踩；改为轮询等待（默认 15 分钟上限）。
    """
    path = community_path(dataset, k_layers, nmax_mult, resolution)
    if not os.path.exists(path):
        if rank == 0:
            assert adj_coo is not None, 'rank0 needs adj_coo to compute communities'
            comm = constrained_louvain(adj_coo, n_max_of(k_layers, nmax_mult), resolution=resolution)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            tmp = path + f'.tmp{os.getpid()}.npy'
            np.save(tmp, comm)
            os.replace(tmp, path)      # 原子落盘：peer 不会读到半写文件
            return comm
        import time as _t
        t0 = _t.time()
        while not os.path.exists(path):
            if _t.time() - t0 > wait_timeout:
                raise RuntimeError(f'community cache {path} not produced by rank0 in {wait_timeout}s')
            _t.sleep(2)
    return np.load(path)


class CommunityIndex:
    """node->cid 与 cid->members 的双向索引（members 内节点 id 升序）。"""

    def __init__(self, comm):
        self.node2cid = comm.astype(np.int64)
        self.n_comm = int(comm.max()) + 1
        order = np.argsort(comm, kind='stable')
        self._sorted_nodes = order
        self._sorted_cids = comm[order]
        bounds = np.searchsorted(self._sorted_cids, np.arange(self.n_comm + 1))
        self.members = [order[bounds[c]:bounds[c + 1]] for c in range(self.n_comm)]
        self.sizes = np.array([len(m) for m in self.members], np.int64)
        # 快速微图构建（sampler 方案 5）所需：社区首成员（定块基址）与节点在社区内的秩
        self.members_first = np.array(
            [self.members[c][0] if len(self.members[c]) else -1 for c in range(self.n_comm)],
            np.int64)
        self.node_rank = np.empty(len(comm), np.int64)
        starts = bounds[:-1]
        self.node_rank[order] = np.arange(len(comm)) - np.repeat(starts, self.sizes)

    def nodes_of(self, cids):
        """社区成员并集，**全局升序**（sampler 的 searchsorted 依赖有序性）。"""
        if not len(cids):
            return np.array([], np.int64)
        return np.sort(np.concatenate([self.members[c] for c in cids]))
