"""社区收缩 ECC-METIS 划分（创新点①的 S2 改型，2026-11-29）—— 独立 tag，不覆盖 wmetis/metis。

动机（集群 4-way 证据）：纯 ECC 加权（wmetis）优化的是"共邻密度"，而 miss 实际消费的是
"采样流量局部性"与"社区完整性"；4 分区平衡约束收紧后二者被 ECC 目标牺牲（seed_cross 符号
翻转、louvain 纯度 −2pp → A12 miss +21pp）。本改型把划分目标**直接对齐 union 拉取的消费量**：

  1. 取与训练微图同一份 louvain 社区（同 γ / N_max，读同一缓存文件）；
  2. 大于 N/P 的巨社区先递归二分（点权平衡可行性），其余社区**整体收缩为超节点** → 社区永不被切，
     union 纯度 ≈1 由构造保证；
  3. 超节点间边权 = 跨社区边的 **ECC 之和**（保留①的共邻血统；不用流量估计）；点权 = 社区大小；
  4. 点权平衡 METIS 划收缩图（超节点量级 ~10^4，秒级）；展开回原图。

收缩图上的 cut 目标 = 被切的跨社区边数 = union 拉取跨区量的直接代理 → 目标与消费首次对齐。

产物目录：dist_True/{N}_cmetis/（--tag 可改）。Go server / trainer 按 partition_type 字符串拼路径，
servers_start.py --partition_type cmetis 全链路生效，无需改 Go 代码。

用法：
    python src/prepartition/cmetis.py --dataset ./dist/repgnn_data/ogbn_arxiv0 --partition 4 \
        --resolution 2.0 --nmax-mult 0.5     # 与训练微图同参，保证社区先验一致
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import numpy as np
import pymetis
import scipy.sparse as spsp

from prepartition import ecc   # 包内导入：脚本直跑（src 在 sys.path）与模块导入两种方式均成立
from micrograph.community import get_communities, CommunityIndex


def split_giants(members, sizes, limit, adj_csr):
    """size > limit 的社区在诱导子图上递归 pymetis 二分，直到 ≤ limit。返回新社区列表。"""
    out = []
    for m in members:
        if len(m) <= limit:
            out.append(m)
            continue
        stack = [m]
        while stack:
            cur = stack.pop()
            if len(cur) <= limit:
                out.append(cur)
                continue
            sub = adj_csr[cur][:, cur].tocsr()
            xadj = [0]
            adjncy = []
            for s, e in zip(sub.indptr[:-1], sub.indptr[1:]):
                adjncy.extend(sub.indices[s:e].tolist())
                xadj.append(len(adjncy))
            _, mem = pymetis.part_graph(2, xadj=np.array(xadj, np.int64),
                                        adjncy=np.array(adjncy, np.int64))
            mem = np.asarray(mem)
            a, b = cur[mem == 0], cur[mem == 1]
            if len(a) == 0 or len(b) == 0:          # 二分失败保护：按序对半切
                h = len(cur) // 2
                a, b = cur[:h], cur[h:]
            stack.extend([a, b])
    return out


def main():
    p = argparse.ArgumentParser(description='Community-contracted ECC-METIS partition')
    p.add_argument("--dataset", type=str, required=True)
    p.add_argument("--partition", type=int, default=2)
    p.add_argument("--layers", type=int, default=2, help="GNN 层数 k（决定读哪份 louvain 缓存）")
    p.add_argument("--resolution", type=float, default=1.0)
    p.add_argument("--nmax-mult", type=float, default=1)
    p.add_argument("--scale", type=int, default=1000, help="收缩图 ECC 和 -> 整数权重放大倍数")
    p.add_argument("--tag", type=str, default="cmetis")
    args = p.parse_args()

    save_folder = os.path.join(args.dataset, f"dist_True/{args.partition}_{args.tag}")
    if os.path.exists(save_folder):
        print(f'-> Folder {save_folder} exists, exit (delete it to re-partition)')
        sys.exit(0)

    adj = spsp.load_npz(os.path.join(args.dataset, 'adj.npz'))
    n = adj.shape[0]
    a_csr = ecc.undirected_csr(adj)

    comm = get_communities(args.dataset, args.layers, args.nmax_mult, args.resolution,
                           adj_coo=adj, rank=0)
    idx = CommunityIndex(comm)
    limit = n // args.partition
    members = split_giants(idx.members, idx.sizes, limit, a_csr)
    n_split_extra = len(members) - idx.n_comm
    cid = np.empty(n, np.int64)
    for c, m in enumerate(members):
        cid[m] = c
    n_c = len(members)
    sizes = np.array([len(m) for m in members], np.int64)
    print(f'-> communities: {idx.n_comm} -> supernodes {n_c} (split giants +{n_split_extra}), '
          f'limit={limit}, max supernode={sizes.max()}')

    # 跨社区边的 ECC 之和 -> 收缩图边权
    ei, ej, e = ecc.ecc_edge_weights(adj, approx=0)
    cu, cv = cid[ei], cid[ej]
    cross = cu != cv
    coo = spsp.coo_matrix((e[cross], (cu[cross], cv[cross])), shape=(n_c, n_c))
    coo.sum_duplicates()
    coo = spsp.triu(coo, k=1)          # 无向化：取上三角
    print(f'-> contracted graph: {n_c} nodes, {coo.nnz} weighted edges '
          f'(from {int(cross.sum())} cross edges)')

    # pymetis xadj/adjncy/eweights/vweights：对称展开后按行稳定排序构建 CSR 三元组
    rows = np.concatenate([coo.row, coo.col])
    cols = np.concatenate([coo.col, coo.row])
    ws = np.concatenate([coo.data, coo.data])
    ord_ = np.argsort(rows, kind='stable')
    rows, cols, ws = rows[ord_], cols[ord_], ws[ord_]
    bound = np.searchsorted(rows, np.arange(n_c + 1))
    ew_int = np.maximum(1, np.round(ws * args.scale)).astype(np.int64)
    xadj = bound.astype(np.int64)
    adjncy = cols.astype(np.int64)
    eweights = ew_int
    vweights = sizes.astype(np.int64)

    n_cuts, mem_c = pymetis.part_graph(args.partition, xadj=xadj, adjncy=adjncy,
                                       eweights=eweights, vweights=vweights)
    mem_c = np.asarray(mem_c)
    membership = mem_c[cid]
    print(f'-> contracted metis done, reported cut={n_cuts}')
    counts = np.bincount(membership, minlength=args.partition)
    print(f'-> partition sizes: {counts.tolist()} (imbalance {counts.max()/counts.min():.3f})')

    # 质量对照：vs metis 基线；纯度 = 每个 louvain 社区落在多数分区的成员比例（成员加权）
    mine = ecc.cut_metrics(adj, membership, ecc=(ei, ej, e))
    print(f'-> cmetis metrics: {mine}')

    def purity(mem):
        tot = good = 0
        for m in idx.members:
            if len(m) == 0:
                continue
            vals, cnts = np.unique(mem[m], return_counts=True)
            tot += len(m)
            good += cnts.max()
        return good / tot
    print(f'-> louvain-community purity (member-weighted): cmetis={purity(membership):.4f}')
    base_dir = os.path.join(args.dataset, f"dist_True/{args.partition}_metis")
    if os.path.exists(base_dir):
        base_mem = np.zeros(n, np.int64) - 1
        for pid in range(args.partition):
            base_mem[np.load(os.path.join(base_dir, f'{pid}.npy'))] = pid
        base = ecc.cut_metrics(adj, base_mem, ecc=(ei, ej, e))
        print(f'-> baseline metis metrics: {base}')
        print(f'-> purity metis={purity(base_mem):.4f}')
        print(f'-> edge_cut: {base["edge_cut"]} -> {mine["edge_cut"]} '
              f'({100*(mine["edge_cut"]-base["edge_cut"])/max(base["edge_cut"],1):+.1f}%)')
        print(f'-> ecc_cut : {base["ecc_cut"]:.1f} -> {mine["ecc_cut"]:.1f} '
              f'({100*(mine["ecc_cut"]-base["ecc_cut"])/max(base["ecc_cut"],1e-9):+.1f}%)')

    deg = np.diff(a_csr.indptr)
    part_id = [[] for _ in range(args.partition)]
    for nid, pid in enumerate(membership):
        part_id[pid].append(nid)
    for lst in part_id:
        lst.sort(key=lambda x: deg[x], reverse=True)
    os.makedirs(save_folder, exist_ok=True)
    for i, partnid in enumerate(part_id):
        np.save(os.path.join(save_folder, f'{i}.npy'), partnid)
        print(f'write partition nid {save_folder}/{i}.npy done ({len(partnid)} nodes)')


if __name__ == '__main__':
    main()
