"""共邻加权 METIS 划分（项目创新点一）—— 原 metis.py 的加权版，不覆盖原文件/原分区。

与 prepartition/metis.py 的唯一算法差异：给每条边赋 ECC 权重
（C_ij = z_ij / min(k_i-1, k_j-1)，见 ecc.py），并让 METIS 最小化**加权**边切割，
使高内聚（共邻多）的边优先留在同一分区。

产物目录独立：dist_True/{N}_wmetis/（基线为 dist_True/{N}_metis/），
Go server 与 storage 层按 partition_type 字符串拼路径，故 -partition_type wmetis 全链路生效，
无需改 Go 代码、不影响基线实验。

用法：
    python prepartition/wmetis.py --dataset ./dist/repgnn_data/ogbn_arxiv0 --partition 4
    # 大图退路（抽样估计共邻数）：--approx 64
"""
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import argparse
import numpy as np
import pymetis
import scipy.sparse as spsp

import ecc


def main():
    parser = argparse.ArgumentParser(description='Common-neighbor-weighted METIS partition')
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--partition", type=int, default=2)
    parser.add_argument("--scale", type=int, default=1000, help="ECC->整数权重的放大倍数")
    parser.add_argument("--alpha", type=float, default=0.0,
                        help="底权参数：w=round(scale*(ecc+alpha)/(1+alpha))；>0 保 hub 星形臂底权")
    parser.add_argument("--tag", type=str, default="wmetis",
                        help="产物目录名后缀：dist_True/{N}_{tag}/（调参扫网格用）")
    parser.add_argument("--approx", type=int, default=0, help=">0 时抽样估计共邻数（采样次数）")
    args = parser.parse_args()

    save_folder = os.path.join(args.dataset, f"dist_True/{args.partition}_{args.tag}")
    if os.path.exists(save_folder):
        print(f'-> Folder {save_folder} exists, exit (delete it to re-partition)')
        sys.exit(0)

    adj = spsp.load_npz(os.path.join(args.dataset, 'adj.npz'))
    print('load full graph adj:', adj.shape, 'nnz:', adj.nnz)

    print('-> computing ECC edge weights ...')
    adjacency_list, ew_nested, stats = ecc.ecc_to_metis_eweights(
        adj, scale=args.scale, alpha=args.alpha, approx=args.approx)
    print(f'-> ECC stats: {stats}')

    # xadj/adjncy/eweights（pymetis 用 eweights 时要求 C-like 输入）
    xadj = [0]
    adjncy, eweights = [], []
    for nbrs, ws in zip(adjacency_list, ew_nested):
        adjncy.extend(nbrs.tolist())
        eweights.extend(ws.tolist())
        xadj.append(len(adjncy))
    xadj = np.array(xadj, dtype=np.int64)
    adjncy = np.array(adjncy, dtype=np.int64)
    eweights = np.array(eweights, dtype=np.int64)

    print('-> start weighted metis partition')
    n_cuts, membership = pymetis.part_graph(
        args.partition, xadj=xadj, adjncy=adjncy, eweights=eweights)
    membership = np.asarray(membership)
    print(f'-> weighted metis done, reported cut = {n_cuts}')

    # 质量对照：本划分 vs 基线 metis 划分（若存在），指标 = 无边切割 & ECC 加权和
    ei, ej, e = ecc.ecc_edge_weights(adj, approx=args.approx)
    mine = ecc.cut_metrics(adj, membership, ecc=(ei, ej, e))
    print(f'-> wmetis partition metrics: {mine}')
    base_dir = os.path.join(args.dataset, f"dist_True/{args.partition}_metis")
    if os.path.exists(base_dir):
        base_mem = np.zeros(adj.shape[0], np.int64) - 1
        for pid in range(args.partition):
            nids = np.load(os.path.join(base_dir, f'{pid}.npy'))
            base_mem[nids] = pid
        base = ecc.cut_metrics(adj, base_mem, ecc=(ei, ej, e))
        print(f'-> baseline metis metrics   : {base}')
        print(f'-> edge_cut 变化: {base["edge_cut"]} -> {mine["edge_cut"]} '
              f'({100*(mine["edge_cut"]-base["edge_cut"])/max(base["edge_cut"],1):+.1f}%)')
        print(f'-> ecc_cut  变化: {base["ecc_cut"]:.1f} -> {mine["ecc_cut"]:.1f} '
              f'({100*(mine["ecc_cut"]-base["ecc_cut"])/max(base["ecc_cut"],1e-9):+.1f}%)')

    part_id = [[] for _ in range(args.partition)]
    for nid, pid in enumerate(membership):
        part_id[pid].append(nid)
    for lst in part_id:
        lst.sort(key=lambda x: len(adjacency_list[x]), reverse=True)

    os.makedirs(save_folder, exist_ok=True)
    for i, partnid in enumerate(part_id):
        np.save(os.path.join(save_folder, f'{i}.npy'), partnid)
        print(f'write partition nid {save_folder}/{i}.npy done ({len(partnid)} nodes)')


if __name__ == '__main__':
    main()
