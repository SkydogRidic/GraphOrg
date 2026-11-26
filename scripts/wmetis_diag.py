"""划分诊断器：不跑训练，秒级评估一份分区对"k-hop 入边采样局部性"的影响。

指标（均为"越低 = 跨机取数越少"的方向）：
  seed_cross  : 训练种子节点的入邻居中跨区比例（按种子平均）——1 跳 miss 的直接代理
  hub_cross   : top-K 入度节点（hub）的入邻居跨区比例均值——hub 星形臂假设的检验量
  glob_cross  : 全图有向边跨区比例
  edge_cut / ecc_cut : 静态切割指标（ecc.cut_metrics）

用法：
  python scripts/wmetis_diag.py -d ./dist/repgnn_data/ogbn_arxiv0 -p 2 -t metis wmetis w_a05_s1000
"""
import sys
import os
import argparse

import numpy as np
import scipy.sparse as spsp

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'prepartition'))
import data  # noqa: E402
import ecc   # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('-d', '--dataset', required=True)
    ap.add_argument('-p', '--partition', type=int, default=2)
    ap.add_argument('-t', '--tags', nargs='+', default=['metis', 'wmetis'])
    ap.add_argument('--hubk', type=int, default=1000)
    args = ap.parse_args()

    adj = spsp.load_npz(os.path.join(args.dataset, 'adj.npz'))
    train_mask, _, _ = data.get_masks(args.dataset)
    train = np.nonzero(train_mask)[0]
    n = adj.shape[0]

    # 有向边数组 (src=row -> dst=col)；采样按入边扩展，故关注 dst 视角
    src, dst = adj.row.astype(np.int64), adj.col.astype(np.int64)
    deg_in = np.bincount(dst, minlength=n)
    ei, ej, e = ecc.ecc_edge_weights(adj)

    print(f'{"tag":<16}{"seed_cross":>11}{"hub_cross":>11}{"glob_cross":>11}'
          f'{"edge_cut":>10}{"ecc_cut":>10}')
    for tag in args.tags:
        pdir = os.path.join(args.dataset, f'dist_True/{args.partition}_{tag}')
        if not os.path.exists(pdir):
            print(f'{tag:<16}(missing)')
            continue
        part = np.zeros(n, np.int64) - 1
        for pid in range(args.partition):
            part[np.load(os.path.join(pdir, f'{pid}.npy'))] = pid
        cross = (part[src] != part[dst]).astype(np.float64)
        # seed_cross：每个训练种子的入邻居跨区比例，按种子平均
        per_v_cross = np.bincount(dst, weights=cross, minlength=n)
        has_in = deg_in > 0
        seed_cross = (per_v_cross[train][has_in[train]] / deg_in[train][has_in[train]]).mean()
        # hub_cross：top-K 入度节点
        hubs = np.argsort(deg_in)[::-1][:args.hubk]
        hub_cross = (per_v_cross[hubs] / np.maximum(deg_in[hubs], 1)).mean()
        glob_cross = cross.mean()
        cm = ecc.cut_metrics(adj, part, ecc=(ei, ej, e))
        print(f'{tag:<16}{seed_cross:>11.4f}{hub_cross:>11.4f}{glob_cross:>11.4f}'
              f'{cm["edge_cut"]:>10d}{cm["ecc_cut"]:>10.1f}')


if __name__ == '__main__':
    main()
