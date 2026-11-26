"""
LeapGNN 单机简化版训练脚本
===========================
单台机器、单张 GPU、无需分布式缓存服务器的训练脚本。

功能：
- 使用 LocalCacheClient 直接从本地 .npy 文件加载特征（绕过 Go gRPC 缓存服务器）
- 单进程运行（无需 PyTorch DDP）
- 支持 GCN / GAT / GraphSAGE / DeeperGCN / FiLM 模型
- 支持训练 + 可选评估
- 针对 8GB 显存做了保守默认值

用法：
    cd /path/to/LeapGNN-Advanced
    conda activate repgnn
    python scripts/local_single.py -d ./dist/repgnn_data/ogbn_arxiv0 -bs 256 -s 2-2 -ep 1 -hd 16 -mn gat
"""

import os
import sys
import random
import time
import argparse
import logging

import torch
import torch.nn.functional as F
import numpy as np
import dgl
from dgl import DGLGraph

# 确保能找到上层模块
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import data
from model import gcn, graphsage, gat as gat_model
from storage.storage_local import LocalCacheClient
from common.log import setup_primary_logging, setup_worker_logging


def parse_args():
    parser = argparse.ArgumentParser(description='LeapGNN 单机简化训练')
    parser.add_argument('-d', '--dataset', required=True,
                        type=str, help='数据集路径（指向包含 adj.npz, feat.npy 等文件的目录）')
    parser.add_argument('-s', '--sampling', default='2-2',
                        type=str, help='邻居采样参数，例如 "2-2" 表示两层各采样 2 个邻居')
    parser.add_argument('-hd', '--hidden-size', default=16,
                        type=int, help='隐藏层维度')
    parser.add_argument('-bs', '--batch-size', default=256,
                        type=int, help='每个 batch 的种子节点数')
    parser.add_argument('-dr', '--dropout', default=0.2,
                        type=float, help='Dropout 概率')
    parser.add_argument('-lr', '--lr', default=3e-2,
                        type=float, help='学习率')
    parser.add_argument('-wdy', '--weight-decay', default=0,
                        type=float, help='权重衰减')
    parser.add_argument('-mn', '--model-name', default='gcn',
                        choices=['gcn', 'gat', 'graphsage', 'deepergcn', 'film'],
                        type=str, help='GNN 模型类型')
    parser.add_argument('-ep', '--epoch', default=3,
                        type=int, help='训练轮数')
    parser.add_argument('-wkr', '--num-worker', default=1,
                        type=int, help='采样线程数')
    parser.add_argument('--seed', default=None, type=int,
                        help='随机种子')
    parser.add_argument('--eval', action='store_true',
                        help='启用每轮评估（会增加运行时间）')
    parser.add_argument('--no-cuda', action='store_true',
                        help='强制使用 CPU（默认自动选择 GPU）')

    # deepergcn 专用参数
    parser.add_argument('--mlp_layers', type=int, default=1)
    parser.add_argument('--block', default='res+', type=str)
    parser.add_argument('--conv', type=str, default='gen')
    parser.add_argument('--gcn_aggr', type=str, default='max')
    parser.add_argument('--norm', type=str, default='batch')
    parser.add_argument('--t', type=float, default=1.0)
    parser.add_argument('--p', type=float, default=1.0)
    parser.add_argument('--learn_t', action='store_true')
    parser.add_argument('--learn_p', action='store_true')
    parser.add_argument('--msg_norm', action='store_true')
    parser.add_argument('--learn_msg_scale', action='store_true')
    return parser.parse_args()


def infer_n_classes(dataset_path):
    """根据数据集路径推断类别数"""
    name = os.path.basename(os.path.normpath(dataset_path))
    if 'ogbn_arxiv' in name:
        return 40
    elif 'ogbn_products' in name:
        return 47
    elif 'citeseer' in name:
        return 6
    elif 'pubmed' in name:
        return 3
    elif 'reddit' in name:
        return 41
    elif name.startswith('in'):
        return 60
    elif name.startswith('uk'):
        return 60
    elif name.startswith('it'):
        return 60
    else:
        print(f'WARNING: 无法从 "{name}" 推断类别数，默认使用 60')
        return 60


def main():
    args = parse_args()
    dataset_path = os.path.abspath(args.dataset)

    # ---------- 设置日志 ----------
    log_dir = os.path.join(os.path.dirname(__file__), '..', 'artifacts', 'logs')
    os.makedirs(log_dir, exist_ok=True)

    dataset_short = os.path.basename(dataset_path)
    log_filename = os.path.join(
        log_dir,
        f'single_{args.model_name}_{dataset_short}_bs{args.batch_size}_sl{args.sampling}_ep{args.epoch}_hd{args.hidden_size}.log'
    )
    if os.path.exists(log_filename):
        os.remove(log_filename)

    # 单进程日志（直接使用 logging，无需 multiprocessing.Queue）
    logging.basicConfig(
        filename=log_filename,
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
    )
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    logging.getLogger().addHandler(console)
    logging.info(f'Args: {args}')

    # ---------- 设备选择 ----------
    if args.no_cuda or not torch.cuda.is_available():
        device = torch.device('cpu')
        gpu_id = -1
        logging.info('使用 CPU 训练')
    else:
        gpu_id = 0
        device = torch.device('cuda:0')
        torch.cuda.set_device(gpu_id)
        logging.info(f'使用 GPU: {torch.cuda.get_device_name(0)}')

    # ---------- 固定随机种子 ----------
    if args.seed is not None:
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(args.seed)

    # ---------- 加载图结构、标签、掩码 ----------
    logging.info('加载图数据...')
    fg_adj = data.get_struct(dataset_path)
    fg_labels = data.get_labels(dataset_path)
    fg_train_mask, fg_val_mask, fg_test_mask = data.get_masks(dataset_path)
    fg_train_nid = np.nonzero(fg_train_mask)[0].astype(np.int64)
    fg_labels = torch.from_numpy(fg_labels).type(torch.LongTensor)
    n_classes = infer_n_classes(dataset_path)
    args.n_classes = n_classes

    # 构建 DGLGraph
    fg = DGLGraph(fg_adj, readonly=True)
    logging.info(f'图节点数: {fg.number_of_nodes()}, 边数: {fg.number_of_edges()}')
    logging.info(f'训练节点数: {fg_train_nid.shape[0]}, 类别数: {n_classes}')

    # ---------- 创建 LocalCacheClient（直接从磁盘加载特征） ----------
    logging.info('初始化 LocalCacheClient...')
    # LocalCacheClient 会在需要时自动运行 metis 分区
    cache_client = LocalCacheClient(gpu_id, log=True, nodes=1, datasetpath=dataset_path)
    featdim = cache_client.feat_dim
    logging.info(f'特征维度: {featdim}')

    # ---------- 创建模型 ----------
    sampling_list = list(map(int, args.sampling.split('-')))
    logging.info(f'采样参数: {sampling_list}, 层数: {len(sampling_list)}')

    if args.model_name == 'gcn':
        model = gcn.GCNSampling(featdim, args.hidden_size, n_classes,
                                len(sampling_list), F.relu, args.dropout)
    elif args.model_name == 'graphsage':
        model = graphsage.GraphSageSampling(featdim, args.hidden_size, n_classes,
                                            len(sampling_list), F.relu, args.dropout)
    elif args.model_name == 'gat':
        heads = [2 for _ in range(len(sampling_list) + 1)]
        model = gat_model.GATSampling(featdim, args.hidden_size, n_classes,
                                      len(sampling_list), F.relu, heads, args.dropout, args.dropout)
    elif args.model_name == 'deepergcn':
        from model import deep  # 惰性导入，避免 gcn/gat 依赖 torch_geometric
        args.n_layers = len(sampling_list)
        args.in_feats = featdim
        model = deep.DeeperGCN(args)
    elif args.model_name == 'film':
        from model import deep  # 惰性导入，避免 gcn/gat 依赖 torch_geometric
        model = deep.GNNFiLM(featdim, args.hidden_size, n_classes,
                             len(sampling_list) + 1, args.dropout)
    else:
        raise ValueError(f'不支持的模型: {args.model_name}')

    loss_fn = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    model = model.cuda(gpu_id) if gpu_id >= 0 else model

    total_params = sum(p.numel() for p in model.parameters())
    logging.info(f'模型参数总量: {total_params}')

    # ---------- 训练循环 ----------
    best_acc = 0
    for epoch in range(args.epoch):
        np.random.seed(epoch)
        np.random.shuffle(fg_train_nid)
        train_lnid = fg_train_nid  # 单进程使用全部训练节点

        sampler = dgl.contrib.sampling.NeighborSampler(
            fg, args.batch_size,
            expand_factor=int(sampling_list[0]),
            num_hops=len(sampling_list) + 1,
            neighbor_type='in',
            shuffle=False,
            num_workers=args.num_worker,
            seed_nodes=train_lnid,
            prefetch=True,
            add_self_loop=True,
        )

        model.train()
        epoch_loss = []
        batch_count = 0
        iter_times = []
        t_start = time.time()
        for nf in sampler:
            t0 = time.time()
            iter_times.append(t0 - t_start)

            # ---- 提取特征 ----
            cache_client.fetch_data(nf)

            batch_nid = nf.layer_parent_nid(-1)
            labels = fg_labels[batch_nid]
            if gpu_id >= 0:
                labels = labels.cuda(gpu_id, non_blocking=True)

            # ---- 前向 ----
            pred = model(nf)
            loss = loss_fn(pred, labels)
            epoch_loss.append(loss.item())

            # ---- 反向 ----
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            batch_count += 1
            t_start = time.time()

        avg_loss = sum(epoch_loss) / len(epoch_loss) if epoch_loss else 0
        avg_iter_time = sum(iter_times) / len(iter_times) if iter_times else 0
        logging.info(
            f'Epoch {epoch:2d} | Loss: {avg_loss:.4f} | '
            f'Batches: {batch_count} | Avg batch time: {avg_iter_time:.3f}s'
        )

        # ---- 可选评估 ----
        if args.eval:
            test_nid = np.nonzero(fg_test_mask)[0].astype(np.int64)
            correct = 0
            total_test = 0
            model.eval()
            with torch.no_grad():
                for nf in dgl.contrib.sampling.NeighborSampler(
                    fg, len(test_nid),
                    expand_factor=int(sampling_list[0]),
                    neighbor_type='in',
                    num_workers=args.num_worker,
                    num_hops=len(sampling_list) + 1,
                    seed_nodes=test_nid,
                    prefetch=True,
                    add_self_loop=True,
                ):
                    cache_client.fetch_data(nf)
                    pred = model(nf)
                    batch_nids = nf.layer_parent_nid(-1)
                    batch_labels = fg_labels[batch_nids]
                    if gpu_id >= 0:
                        batch_labels = batch_labels.cuda(gpu_id)
                    correct += (pred.argmax(dim=1) == batch_labels).sum().cpu().item()
                    total_test += batch_nids.shape[0]

            acc = correct / total_test if total_test > 0 else 0
            best_acc = max(best_acc, acc)
            logging.info(f'Epoch {epoch:2d} | Test Accuracy: {acc:.4f} | Best: {best_acc:.4f}')

    # 打印 GPU 显存峰值
    if gpu_id >= 0 and torch.cuda.is_available():
        max_mem = torch.cuda.max_memory_allocated(gpu_id) / 1024**3
        logging.info(f'GPU 显存峰值: {max_mem:.2f} GB')

    logging.info('训练完成！')


if __name__ == '__main__':
    main()
