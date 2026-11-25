"""社区索引与离线缓存：有约束 Louvain 结果按参数落盘，训练时直接复用（"一次生成、反复使用"）。"""
import os

import numpy as np
import scipy.sparse as spsp

from micrograph.louvain import constrained_louvain


def n_max_of(k_layers, nmax_mult=1):
    """申报书公式：N_max = 2^k × 128（nmax_mult 用于参数敏感性实验）。"""
    return int(2 ** k_layers) * 128 * int(nmax_mult)


def community_path(dataset, k_layers, nmax_mult=1, resolution=1.0):
    return os.path.join(dataset, 'micrograph',
                        f'louvain_r{resolution}_nmax{n_max_of(k_layers, nmax_mult)}.npy')


def get_communities(dataset, k_layers, nmax_mult=1, resolution=1.0, adj_coo=None, rank=0):
    """读缓存；不存在则计算并写盘（调用方保证仅 rank0 计算 + barrier）。"""
    path = community_path(dataset, k_layers, nmax_mult, resolution)
    if os.path.exists(path):
        return np.load(path)
    assert adj_coo is not None and rank == 0, 'community cache missing and not rank0'
    comm = constrained_louvain(adj_coo, n_max_of(k_layers, nmax_mult), resolution=resolution)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.save(path, comm)
    return comm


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

    def nodes_of(self, cids):
        """社区成员并集，**全局升序**（sampler 的 searchsorted 依赖有序性）。"""
        if not len(cids):
            return np.array([], np.int64)
        return np.sort(np.concatenate([self.members[c] for c in cids]))
