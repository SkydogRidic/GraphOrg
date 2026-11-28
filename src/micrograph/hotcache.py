"""热社区缓存（2026-11-27 报告 §4.2 方案 5 的工程实现）。

背景：louvain 微图路径下，少量巨型社区（arxiv 上 41 个顶格社区贡献每批 union 的 ~39%）
每个 epoch 被重复拉取特征/重建诱导子图上千次。本模块提供两块正交的缓存：

1. ``CommunityFeatureCache``：客户端**社区级 LRU 特征缓存**（字节预算可控）。
   命中社区的特征直接从本地 pinned 内存取，未命中部分才走 gRPC；
   取回后按社区整块入库。静态微图下社区重复率极高 → 命中率接近 1，
   通信量（remote gather）在暖缓存后塌缩。LRU 保证内存有界（大图上不会退化为全量复制）。
2. ``PinnedStaging``：grow-only 的 pinned-memory 缓冲池，把每批 ei/norm_w/out_idx/feat
   的 H2D 从同步拷贝改为异步（``non_blocking=True``），消除每批的 HostToDevice 同步 stall。

两者均**不改变训练语义**（特征值、边集、归一化权重逐位不变），只改变数据来源与搬运方式。
"""
import collections

import numpy as np
import torch


class PinnedStaging:
    """按名字复用的 pinned 缓冲池（多槽轮转 + CUDA event 同步）。

    异步 H2D 的正确性坑：pinned 缓冲在上一次 ``non_blocking`` 拷贝尚未完成时被下一批
    覆写会损坏数据。故每个 (name, dtype) 维护 ``slots`` 个槽轮转，复用某槽前先等其
    记录的 event（通常早已完成，等待近乎免费）。
    """

    def __init__(self, device, slots=2):
        self.device = device
        self.slots = max(1, int(slots))
        self._pool = {}     # (name, dtype) -> [ {'buf': 1-D pinned tensor, 'ev': Event|None} ]
        self._rr = {}

    def _cuda(self):
        return self.device.type == 'cuda'

    def _slot_list(self, name, n, dtype):
        key = (name, dtype)
        lst = self._pool.get(key)
        if lst is None:
            lst = [{'buf': torch.empty(0, dtype=dtype, pin_memory=True), 'ev': None}
                   for _ in range(self.slots)]
            self._pool[key] = lst
            self._rr[key] = 0
        for s in lst:
            if s['buf'].shape[0] < n:
                s['buf'] = torch.empty(n, dtype=dtype, pin_memory=True)
                s['ev'] = None
        return lst, key

    def cpu_buf(self, name, n, dtype):
        """取一个可写的 pinned 1-D 视图；返回 (view, handle)，异步拷贝后调 mark(handle)。"""
        lst, key = self._slot_list(name, n, dtype)
        i = self._rr[key]
        self._rr[key] = (i + 1) % len(lst)
        s = lst[i]
        if s['ev'] is not None:
            s['ev'].synchronize()
            s['ev'] = None
        return s['buf'][:n], (lst, i)

    def mark(self, handle):
        """记录 event：标记该槽的异步 H2D 起点，供下次复用前等待。"""
        if not self._cuda():
            return
        lst, i = handle
        ev = torch.cuda.Event()
        ev.record()
        lst[i]['ev'] = ev

    def to_gpu(self, name, np_arr, dtype):
        """np_arr (任意形状) -> GPU tensor：拷入 pinned + 异步 H2D（形状还原）。"""
        flat = np.ascontiguousarray(np_arr).ravel()
        view, handle = self.cpu_buf(name, flat.shape[0], dtype)
        view.copy_(torch.from_numpy(flat))
        g = view.to(self.device, non_blocking=True)
        self.mark(handle)
        return g.reshape(np_arr.shape) if np_arr.ndim > 1 else g


class CommunityFeatureCache:
    """社区级 LRU 特征缓存。键 = 社区 id，值 = (members × featdim) 的 pinned float32 tensor。"""

    def __init__(self, n_comm, budget_bytes):
        self.n_comm = n_comm
        self.budget = int(budget_bytes)
        self._store = collections.OrderedDict()   # cid -> pinned tensor
        self._bytes = 0
        self.in_cache = np.zeros(n_comm, dtype=bool)
        self.hit_nodes = 0
        self.tot_nodes = 0

    def enabled(self):
        return self.budget > 0

    def get(self, cid):
        t = self._store.pop(cid)
        self._store[cid] = t          # 移到队尾 = 最近使用
        return t

    def put(self, cid, cpu_tensor):
        if cid in self._store:
            return
        t = torch.empty(cpu_tensor.shape, dtype=torch.float32, pin_memory=True)
        t.copy_(cpu_tensor)
        self._store[cid] = t
        self._bytes += t.element_size() * t.nelement()
        self.in_cache[cid] = True
        while self._bytes > self.budget and len(self._store) > 1:
            old_cid, old = self._store.popitem(last=False)
            self._bytes -= old.element_size() * old.nelement()
            self.in_cache[old_cid] = False

    def add_stats(self, hit, tot):
        self.hit_nodes += hit
        self.tot_nodes += tot

    def epoch_stats(self):
        """返回本 epoch 命中率字符串并复位计数器。"""
        p = 100.0 * self.hit_nodes / max(self.tot_nodes, 1)
        s = (f'hit={self.hit_nodes}/{self.tot_nodes} ({p:.1f}%) '
             f'cached_comm={len(self._store)} cached_mb={self._bytes / 1e6:.0f}')
        self.hit_nodes = 0
        self.tot_nodes = 0
        return s
