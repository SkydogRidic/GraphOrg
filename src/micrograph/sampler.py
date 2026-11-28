"""微图采样器：给定 seed 节点批，返回其社区微图（节点集 + 诱导边 + seed 位置）。

申报书设计：seed 不再做 k-hop 采样，而是定位其所属社区，将该社区全部节点及内部边
作为微图主体；可选纳入边界节点（跨社区邻居）以保持结构完整（--mg-border）。
微图静态复用：社区离线固定，训练期只做"查表 + 取诱导边"，无动态采样开销。

2026-11-27 方案 5（热社区缓存）之 build 侧：border=off 时改走**快速构建路径**——
每社区的内部边/外部边 lazily 预计算并常驻（``_struct``），批构建变为
"concat 内部边 + 外部边哈希过滤"，不再每批扫全 union 的 CSR 行 + 双 searchsorted。
快速路径与旧通用路径的边集/权重**逐位等价**（有等价性单测），border=on 仍走通用路径。
"""
import numpy as np

from prepartition.ecc import undirected_csr


class MicrographBatcher:
    def __init__(self, adj_coo, index, border=True, trim_k=0, trim_min=64):
        self.csr = undirected_csr(adj_coo)
        self.idx = index
        self.border = border
        self.trim_k = int(trim_k)          # >0：训练微图裁剪到 seed 社区内 k-hop（B1）
        self.trim_min = int(trim_min)      # 规模 ≤ 该值的社区不裁剪（BFS 开销大于收益）
        self._struct = {}          # cid -> dict(int_ei, ext_src, ext_dst, indptr, indices, int_nw)
        self.n_build_fast = 0
        self.n_build_generic = 0
        self.n_trim_nodes_saved = 0
        self._pos = None           # 全局 nid -> 批内位置 的复用 scratch
        self._test_local = {}      # comm 模式 eval：cid -> 测试种子局部秩

    def _struct_of(self, c):
        """社区 c 的内部边/外部边/内部 CSR/内部归一化权重，首次触达时计算并常驻。"""
        st = self._struct.get(c)
        if st is not None:
            return st
        m = self.idx.members[c]
        sz = len(m)
        ip = self.csr.indptr
        starts = ip[m]
        cnt = ip[m + 1] - starts
        tot = int(cnt.sum())
        rank = self.idx.node_rank
        if tot:
            cc = np.arange(tot) - np.repeat(np.cumsum(cnt) - cnt, cnt)
            cols = self.csr.indices[np.repeat(starts, cnt) + cc]
            src = np.repeat(rank[m], cnt)
            internal = self.idx.node2cid[cols] == c
            int_ei = np.stack([src[internal], rank[cols[internal]]]).astype(np.int32)
            ext_src = src[~internal].astype(np.int32)
            ext_dst = cols[~internal].astype(np.int64)
        else:
            int_ei = np.zeros((2, 0), np.int32)
            ext_src = np.zeros(0, np.int32)
            ext_dst = np.zeros(0, np.int64)
        # 内部 CSR（对称）供 k-hop BFS
        indptr = np.searchsorted(int_ei[0], np.arange(sz + 1)).astype(np.int32)
        indices = int_ei[1].astype(np.int32)
        # 内部归一化权重（含自环，仅内部度）——comm 模式 eval 与裁剪模式的社区内语义共用
        ei_sl = np.concatenate([int_ei, np.stack([np.arange(sz), np.arange(sz)])], axis=1)
        d = np.bincount(ei_sl[0], minlength=sz).astype(np.float64)
        int_nw = (1.0 / np.sqrt(d[ei_sl[0]] * d[ei_sl[1]])).astype(np.float32)
        st = {'int_ei': int_ei, 'ext_src': ext_src, 'ext_dst': ext_dst,
              'indptr': indptr, 'indices': indices, 'int_nw': int_nw, 'size': sz}
        self._struct[c] = st
        return st

    def _khop_mask(self, st, seeds_local):
        """社区内部从 seeds_local 出发 k_hop 可达节点的 bool mask（含 seed 自身）。"""
        sz = st['size']
        mask = np.zeros(sz, dtype=bool)
        mask[seeds_local] = True
        indptr, indices = st['indptr'], st['indices']
        frontier = np.asarray(seeds_local, np.int32)
        for _ in range(self.trim_k):
            if frontier.size == 0:
                break
            e0, e1 = indptr[frontier], indptr[frontier + 1]
            cnt = e1 - e0
            if cnt.sum() == 0:
                break
            nbr = indices[np.repeat(e0, cnt) + (np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt))]
            new = nbr[~mask[nbr]]
            if new.size == 0:
                break
            mask[new] = True
            frontier = np.unique(new)
        return mask

    def build(self, seeds):
        """seeds: 全局 nid 数组 -> dict(nodes, ei(2,E 局部), seeds_local, norm_w, n_nodes,
        cids, node_cid, comm_rows, layout)。comm_rows=[(cid, 批内目标行, 社区块内源行)]
        供热点特征缓存按社区块取行。trim_k>0 且 border=off 时走 k-hop 裁剪构建（B1）。"""
        seeds = np.asarray(seeds, dtype=np.int64)
        cids = np.unique(self.idx.node2cid[seeds])
        if self.border or len(cids) == 0:
            out = self._build_generic(seeds, cids)
            self.n_build_generic += 1
            return out
        if self.trim_k > 0:
            out = self._build_trim(seeds, cids)
            self.n_build_fast += 1
            return out
        out = self._build_fast(seeds, cids)
        self.n_build_fast += 1
        return out

    def _build_trim(self, seeds, cids):
        """B1：每个社区只保留 seed 在其内部 k-hop 可达的节点（k=GNN 层数）。
        远离 seed 的成员对 k 层输出无贡献（仅影响边界节点归一化常数，属声明过的近似）。
        节点按社区块拼接（不全局排序），跨社区边经全局->批内位置表过滤。"""
        idx = self.idx
        node2cid = idx.node2cid
        seed_cid = node2cid[seeds]
        blocks, comm_rows, offs, T_list, rp_list = [], [], [], [], []
        ei_src, ei_dst = [], []
        ext_list = []
        off = 0
        for c in cids:
            st = self._struct_of(c)
            if st['size'] <= self.trim_min:
                T = np.arange(st['size'], dtype=np.int32)
                rp = np.arange(st['size'], dtype=np.int32)
                szT = st['size']
                self.n_trim_nodes_saved += 0
            else:
                sl = np.sort(self.idx.node_rank[seeds[seed_cid == c]])
                T = np.nonzero(self._khop_mask(st, sl))[0].astype(np.int32)
                szT = len(T)
                rp = np.full(st['size'], -1, np.int32)
                rp[T] = np.arange(szT, dtype=np.int32)
                self.n_trim_nodes_saved += st['size'] - szT
            blocks.append(idx.members[c][T])
            comm_rows.append((c, np.arange(off, off + szT), T))
            offs.append(off)
            T_list.append(T)
            rp_list.append(rp)
            ie = st['int_ei']
            keep = (rp[ie[0]] >= 0) & (rp[ie[1]] >= 0)
            ei_src.append(rp[ie[0][keep]] + off)
            ei_dst.append(rp[ie[1][keep]] + off)
            es, ed = st['ext_src'], st['ext_dst']
            kext = rp[es] >= 0
            if kext.any():
                ext_list.append((rp[es[kext]] + off, ed[kext]))
            off += szT
        nodes = np.ascontiguousarray(np.concatenate(blocks)) if blocks else np.zeros(0, np.int64)
        n = len(nodes)
        if self._pos is None or self._pos.shape[0] < node2cid.shape[0]:
            self._pos = np.full(node2cid.shape[0], -1, np.int64)
        self._pos[nodes] = np.arange(n)
        cs, cd = [], []
        for src_pos, dst_g in ext_list:
            dpos = self._pos[dst_g]
            hit = dpos >= 0
            if hit.any():
                cs.append(src_pos[hit])
                cd.append(dpos[hit])
        self._pos[nodes] = -1
        ei = np.stack([np.concatenate(ei_src + cs + [np.arange(n)]),
                       np.concatenate(ei_dst + cd + [np.arange(n)])])
        d = np.bincount(ei[0], minlength=n).astype(np.float64)
        norm_w = 1.0 / np.sqrt(d[ei[0]] * d[ei[1]])
        seeds_local = np.empty(len(seeds), np.int64)
        for i, c in enumerate(cids):
            msk = seed_cid == c
            if msk.any():
                seeds_local[msk] = offs[i] + rp_list[i][self.idx.node_rank[seeds[msk]]]
        return {'nodes': nodes, 'ei': ei, 'seeds_local': seeds_local,
                'norm_w': norm_w.astype(np.float32), 'n_nodes': n,
                'cids': cids, 'node_cid': np.repeat(cids, [len(b) for b in blocks]),
                'comm_rows': comm_rows, 'layout': 'blocks'}

    def build_comm_group(self, group_cids):
        """comm 模式 eval：若干社区的不交并（只含各自内部边+自环），语义=每 seed 只看本社区。
        内部边/归一化权重直接取结构缓存，构建≈纯 concat。seed 行=各组内测试种子。"""
        idx = self.idx
        blocks, ei_s, ei_d, nw_s, seed_pos, seed_gid, comm_rows = [], [], [], [], [], [], []
        off = 0
        for c in group_cids:
            st = self._struct_of(c)
            sz = st['size']
            m = idx.members[c]
            blocks.append(m)
            ie = st['int_ei']
            ei_s.append(np.concatenate([ie[0], np.arange(sz)]) + off)
            ei_d.append(np.concatenate([ie[1], np.arange(sz)]) + off)
            nw_s.append(st['int_nw'])
            comm_rows.append((c, np.arange(off, off + sz), np.arange(sz)))
            test_local = self._test_local.get(c)
            if test_local is not None and len(test_local):
                seed_pos.append(test_local + off)
                seed_gid.append(m[test_local])
            off += sz
        nodes = np.ascontiguousarray(np.concatenate(blocks))
        ei = np.stack([np.concatenate(ei_s), np.concatenate(ei_d)])
        nw = np.concatenate(nw_s)
        sp = np.concatenate(seed_pos) if seed_pos else np.zeros(0, np.int64)
        sg = np.concatenate(seed_gid) if seed_gid else np.zeros(0, np.int64)
        return {'nodes': nodes, 'ei': ei, 'seeds_local': sp, 'norm_w': nw,
                'n_nodes': len(nodes), 'seed_gids': sg,
                'cids': np.asarray(group_cids, np.int64),
                'node_cid': np.repeat(np.asarray(group_cids, np.int64), [len(b) for b in blocks]),
                'comm_rows': comm_rows, 'layout': 'blocks'}

    def set_test_nodes(self, test_nid):
        """comm 模式 eval 前置：测试种子按社区分组（局部秩）。"""
        tc = self.idx.node2cid[test_nid]
        order = np.argsort(tc, kind='stable')
        stc = tc[order]
        bounds = np.searchsorted(stc, np.arange(self.idx.n_comm + 1))
        self._test_local = {}
        for c in range(self.idx.n_comm):
            if bounds[c + 1] > bounds[c]:
                self._test_local[c] = self.idx.node_rank[test_nid[order[bounds[c]:bounds[c + 1]]]]
        self._test_cids = np.unique(stc)

    def _build_fast(self, seeds, cids):
        idx = self.idx
        sizes = idx.sizes[cids]
        nodes = np.sort(np.concatenate([idx.members[c] for c in cids]))
        nodes = np.ascontiguousarray(nodes)
        n = len(nodes)
        # 注意：社区成员按 node id 在 union 中是**交错**的（非连续块），
        # 故局部坐标->批坐标需逐社区 searchsorted 成员位置（O(|c| log n)，仍省去每批 CSR 行扫描）
        ints, ext_src, ext_dst = [], [], []
        for c in cids:
            st = self._struct_of(c)
            ie, es, ed = st['int_ei'], st['ext_src'], st['ext_dst']
            if ie.shape[1] or es.size:
                pos_c = np.searchsorted(nodes, idx.members[c])
            if ie.shape[1]:
                ints.append(np.stack([pos_c[ie[0]], pos_c[ie[1]]]))
            if es.size:
                ext_src.append(pos_c[es].astype(np.int64))
                ext_dst.append(ed)
        if ints:
            int_ei = np.concatenate(ints, axis=1)
        else:
            int_ei = np.zeros((2, 0), np.int32)
        if ext_src:
            e_src = np.concatenate(ext_src)
            e_dst = np.concatenate(ext_dst)
            pos = np.searchsorted(nodes, e_dst)
            hit = (pos < n) & (nodes[np.minimum(pos, n - 1)] == e_dst)
            cross_src = e_src[hit].astype(np.int64)
            cross_dst = pos[hit].astype(np.int64)
        else:
            cross_src = np.zeros(0, np.int64)
            cross_dst = np.zeros(0, np.int64)

        # 加自环 + 对称归一化权重 1/sqrt(d_i d_j)
        ei = np.stack([np.concatenate([int_ei[0].astype(np.int64), cross_src, np.arange(n)]),
                       np.concatenate([int_ei[1].astype(np.int64), cross_dst, np.arange(n)])])
        d = np.bincount(ei[0], minlength=n).astype(np.float64)
        norm_w = 1.0 / np.sqrt(d[ei[0]] * d[ei[1]])
        return {'nodes': nodes, 'ei': ei,
                'seeds_local': np.searchsorted(nodes, seeds),
                'norm_w': norm_w.astype(np.float32), 'n_nodes': n,
                'cids': cids, 'node_cid': idx.node2cid[nodes],
                'comm_rows': [(c, np.searchsorted(nodes, idx.members[c]), np.arange(len(idx.members[c])))
                              for c in cids],
                'bases': None, 'sizes': sizes}

    def _build_generic(self, seeds, cids):
        """旧实现（border=on 或空批）：全 union 扫 CSR 行取诱导边。"""
        idx = self.idx
        indptr = self.csr.indptr

        def _nbrs(nd):
            cnt = np.diff(indptr)[nd]
            tot = int(cnt.sum())
            if tot == 0:
                return np.array([], np.int64)
            starts = indptr[nd]
            cc = np.arange(tot) - np.repeat(np.cumsum(cnt) - cnt, cnt)
            return self.csr.indices[np.repeat(starts, cnt) + cc]

        if len(cids):
            nodes = idx.nodes_of(cids)
            sizes = idx.sizes[cids]
        else:
            nodes = np.array([], np.int64)
            sizes = np.zeros(0, np.int64)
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
                'norm_w': norm_w.astype(np.float32), 'n_nodes': n,
                'cids': cids, 'node_cid': idx.node2cid[nodes] if n else np.zeros(0, np.int64),
                'comm_rows': [(c, np.searchsorted(nodes, idx.members[c]), np.arange(len(idx.members[c])))
                              for c in cids] if n else [],
                'bases': None, 'sizes': sizes}
