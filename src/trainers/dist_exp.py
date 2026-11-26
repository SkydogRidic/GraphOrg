import os
import sys

# 保证仓库根目录在 sys.path 中（本文件位于 trainers/ 下，可从任意工作目录启动）
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rpc_client import distcache_pb2_grpc  # noqa: F401
from rpc_client import distcache_pb2  # noqa: F401
import grpc  # noqa: F401
import torch.backends.cudnn as cudnn
import random
import argparse
import os, sys, time
import torch
import torch.multiprocessing as mp
import torch.nn.functional as F
import torch.distributed as dist
import dgl
import numpy as np
import data

from dgl import DGLGraph
from utils.help import Print  # noqa: F401
import storage  # noqa: F401
from model import gat, gcn, graphsage
from model.micrograph_nets import GCNMicrograph
from utils.ring_all_reduce_demo import allreduce  # noqa: F401
from multiprocessing import Process, Queue  # noqa: F401
from storage.storage_dist import DistCacheClient
from micrograph.community import get_communities, CommunityIndex
from micrograph.sampler import MicrographBatcher

import warnings
warnings.filterwarnings("ignore")

import logging
from common.log import setup_primary_logging, setup_worker_logging

import GPUtil
from threading import Thread
import time


class Monitor(Thread):
    def __init__(self, delay, gpuid):
        super(Monitor, self).__init__()
        self.stopped = False
        self.delay = delay
        self.gpuid = gpuid
        self.load = []
        self.start()

    def run(self):
        while not self.stopped:
            gpu = GPUtil.getGPUs()
            self.load.append(gpu[self.gpuid].load*100)
            time.sleep(self.delay)

    def stop(self):
        self.stopped = True


def main(ngpus_per_node):
    if args.seed is not None:
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        cudnn.deterministic = True
    cudnn.benchmark = False
    assert args.world_size > 1, 'This version only support distributed GNN training with multiple nodes'
    args.distributed = args.world_size > 1
    if args.distributed:
        args.world_size = ngpus_per_node * args.world_size
        mp.spawn(run, nprocs=ngpus_per_node, args=(ngpus_per_node, args, log_queue))
    else:
        sys.exit(-1)


def reverse_columns(arr, k):
    num_cols = arr.shape[1]
    return np.concatenate((arr[:, k:num_cols], arr[:, 0:k]), axis=1)


def run(gpuid, ngpus_per_node, args, log_queue):
    import faulthandler
    import signal as _sig
    faulthandler.register(_sig.SIGUSR1, all_threads=True)  # 调试：kill -USR1 打印栈
    args.gpu = gpuid
    if args.distributed:
        args.rank = args.rank * ngpus_per_node + gpuid
    setup_worker_logging(args.rank, log_queue)

    sampling = args.sampling.split('-')
    assert len(set(sampling)) == 1, 'Only Support the same number of neighbors for each layer'
    if gpuid == 0:
        logging.info(f'Client Args: {args}')

    args.gpu = gpuid
    if args.distributed:
        args.rank = args.rank * ngpus_per_node + gpuid
    world_size = args.world_size
    dist_init_method = args.dist_url
    if torch.cuda.device_count() < 1:
        device = torch.device('cpu')
        torch.distributed.init_process_group(
            backend='gloo', init_method=dist_init_method, world_size=world_size, rank=args.rank)
        logging.info(f'Using CPU for training...')
    else:
        torch.cuda.set_device(args.gpu)
        device = torch.device('cuda:' + str(args.gpu))
        torch.distributed.init_process_group(
            backend='gloo', init_method=dist_init_method, world_size=world_size, rank=args.rank)
        logging.info(f'Using {world_size} distributed GPUs in total...')

    fg_adj = data.get_struct(args.dataset)
    fg_labels = data.get_labels(args.dataset)
    fg_train_mask, fg_val_mask, fg_test_mask = data.get_masks(args.dataset)
    fg_train_nid = np.nonzero(fg_train_mask)[0].astype(np.int64)
    ntrain_per_gpu = int(fg_train_nid.shape[0] / world_size)
    test_nid = np.nonzero(fg_test_mask)[0].astype(np.int64)
    val_nid = np.nonzero(fg_val_mask)[0].astype(np.int64)
    fg_labels = torch.from_numpy(fg_labels).type(torch.FloatTensor if 'proteins' in args.dataset
                                                   else torch.LongTensor)
    fg = DGLGraph(fg_adj, readonly=True)
    torch.distributed.barrier()

    cache_client = DistCacheClient(args.grpc_port, args.gpu, args.log)
    cache_client.Reset()
    # 创新点一的开关：partition_type 决定 Nid2Pid 与分区目录（metis 基线 / wmetis 共邻加权）
    cache_client.ConstructNid2Pid(args.dataset, args.world_size, args.partition_type, len(fg_train_mask))
    featdim = cache_client.feat_dim

    if 'ogbn_arxiv' in args.dataset:
        args.n_classes = 40
    elif 'ogbn_products' in args.dataset:
        args.n_classes = 47
    elif 'citeseer' in args.dataset:
        args.n_classes = 6
    elif 'pubmed' in args.dataset:
        args.n_classes = 3
    elif 'reddit' in args.dataset:
        args.n_classes = 41
    elif 'proteins' in args.dataset:
        args.n_classes = 112      # 多标签二分类（BCE + micro-F1）；ogbn-proteins 官方 112 个 0/1 标签
                                  # （原硬编码 122 与数据不符，2026-11-27 依据 raw/node-label.csv.gz 实测修正）
    else:
        raise Exception("ERRO: Unsupported dataset.")
    multi = 'proteins' in args.dataset

    use_mg = (args.micrograph == 'louvain')
    if use_mg:
        # 创新点二：静态社区微图。rank0 离线聚类（有缓存则直接读），其余 rank 等 barrier 后读缓存
        comm = get_communities(args.dataset, len(sampling), args.nmax_mult,
                               args.louvain_resolution, adj_coo=fg_adj, rank=args.rank)
        torch.distributed.barrier()
        comm_idx = CommunityIndex(comm)
        batcher = MicrographBatcher(fg_adj, comm_idx, border=(args.mg_border == 'on'))
        if gpuid == 0:
            logging.info(f'[micrograph] n_comm={comm_idx.n_comm}, '
                         f'size p50/p90/max='
                         f'{np.percentile(comm_idx.sizes, [50, 90]).astype(int).tolist()}'
                         f'/{comm_idx.sizes.max()}, border={args.mg_border}')
        model = GCNMicrograph(featdim, args.hidden_size, args.n_classes, len(sampling), args.dropout)
    else:
        if args.model_name == 'gcn':
            model = gcn.GCNSampling(featdim, args.hidden_size, args.n_classes, len(
                sampling), F.relu, args.dropout)
        elif args.model_name == 'graphsage':
            model = graphsage.GraphSageSampling(featdim, args.hidden_size, args.n_classes, len(
                sampling), F.relu, args.dropout)
        elif args.model_name == 'gat':
            model = gat.GATSampling(featdim, args.hidden_size, args.n_classes, len(
                sampling), F.relu, [2 for _ in range(len(sampling) + 1)], args.dropout, args.dropout)
        else:
            raise Exception('khop path supports gcn/graphsage/gat')
    loss_fn = torch.nn.BCEWithLogitsLoss() if multi else torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, eps=1e-5)
    model.cuda(gpuid)
    model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[gpuid])
    max_acc = 0

    if args.gputil:
        monitor = Monitor(args.util_interval, args.gpu)

    max_train_nid = np.max(fg_train_nid)+1
    nid2pid = np.zeros(max_train_nid, dtype=np.int64)-1
    partition_name = args.partition_type
    if 'papers' in args.dataset and args.partition_type == 'metis':
        partition_name = 'pagraph'
    for pid in range(world_size):
        sorted_part_nid = data.get_partition_results(os.path.join(args.dataset, 'dist_True'), partition_name, world_size, pid)
        necessary_nid = sorted_part_nid[sorted_part_nid < max_train_nid]
        nid2pid[necessary_nid] = pid

    model_idx = args.rank  # noqa: F841

    def split_fn(a):
        if len(a) <= args.batch_size:
            return np.split(a, np.array([len(a)]))
        else:
            return np.split(a, np.arange(args.batch_size, len(a), args.batch_size))

    def feats_of(nids):
        raw = cache_client.get_feats_from_server(nids)   # protobuf bytes（float32 裸流）
        t = torch.frombuffer(raw, dtype=torch.float32).reshape(len(nids), featdim)
        return t.cuda(gpuid, non_blocking=True)

    with torch.autograd.profiler.profile(enabled=False, use_cuda=True) as prof:
        with torch.autograd.profiler.record_function('total epochs time'):
            for epoch in range(args.epoch):
                with torch.autograd.profiler.record_function('train data prepare'):
                    np.random.seed(epoch)
                    np.random.shuffle(fg_train_nid)
                    useful_fg_train_nid = fg_train_nid[:world_size*ntrain_per_gpu]
                    useful_fg_train_nid = useful_fg_train_nid.reshape(world_size, ntrain_per_gpu)
                    _rows = [split_fn(useful_fg_train_nid[_i]) for _i in range(useful_fg_train_nid.shape[0])]
                    useful_fg_train_nid = np.empty((len(_rows[0]), len(_rows)), dtype=object)
                    for _j, _r in enumerate(_rows):
                        for _i, _c in enumerate(_r):
                            useful_fg_train_nid[_i, _j] = _c

                    cache_partidx = cache_client.get_cache_partid()
                    sub_batch_nid = []
                    sub_batch_offsets = [0]
                    cur_offset = 0
                    useful_fg_train_nid = reverse_columns(useful_fg_train_nid, args.rank)
                    for row in useful_fg_train_nid:
                        for batch in row:
                            cur_gpu_nid_mask = (nid2pid[batch] == cache_partidx)
                            sub_batch = batch[cur_gpu_nid_mask]
                            sub_batch_nid.extend(sub_batch)
                            cur_offset += len(sub_batch)
                            sub_batch_offsets.append(cur_offset)
                sub_batch_nid = np.asarray(sub_batch_nid, dtype=np.int64)
                sub_batch_offsets = np.asarray(sub_batch_offsets, dtype=np.int64)

                if not use_mg:
                    with torch.autograd.profiler.record_function('create sampler'):
                        # 惰性迭代，避免把整 epoch 的 nodeflow 物化进内存
                        steps = dgl.contrib.sampling.NeighborSamplerWithDiffBatchSz(
                            fg, sub_batch_offsets, expand_factor=int(sampling[0]),
                            num_hops=len(sampling)+1, neighbor_type='in', shuffle=False,
                            num_workers=args.num_worker, seed_nodes=sub_batch_nid,
                            prefetch=True, add_self_loop=True)
                else:
                    steps = [(sub_batch_nid[sub_batch_offsets[s]:sub_batch_offsets[s+1]])
                             for s in range(len(sub_batch_offsets)-1)]

                model.train()
                n_sub_batches = len(sub_batch_offsets) - 1
                logging.info(f'n_sub_batches:{n_sub_batches}')

                sub_iter = 0
                wait_sampler = []
                st = time.time()
                for unit in steps:
                    wait_sampler.append(time.time()-st)
                    nonempty = (unit._node_mapping.tousertensor().shape[0] > 0) if not use_mg else (len(unit) > 0)
                    if nonempty:
                        with torch.autograd.profiler.record_function('fetch feat'):
                            if not use_mg:
                                cache_client.fetch_data(unit)
                                batch_nid = unit.layer_parent_nid(-1)
                                pred = model(unit)
                            else:
                                mg = batcher.build(unit)
                                feat = feats_of(mg['nodes'])
                                ei = torch.from_numpy(mg['ei']).cuda(gpuid)
                                nw = torch.from_numpy(mg['norm_w']).cuda(gpuid)
                                out_idx = torch.from_numpy(mg['seeds_local']).cuda(gpuid)
                                batch_nid = unit
                                pred = model(feat, ei, nw, out_idx)
                        with torch.autograd.profiler.record_function('fetch label'):
                            labels = fg_labels[batch_nid].cuda(gpuid, non_blocking=True)
                        with torch.autograd.profiler.record_function('gpu-compute'):
                            loss = loss_fn(pred, labels)
                        with torch.autograd.profiler.record_function('sync before compute'):
                            dist.barrier()
                        with torch.autograd.profiler.record_function('gpu-compute'):
                            loss.backward()

                    with torch.autograd.profiler.record_function('sync for each sub_iter'):
                        dist.barrier()
                    if (sub_iter+1) % world_size == 0:
                        with torch.autograd.profiler.record_function('gpu-compute'):
                            if args.jp == 'off':
                                # 消融：不做模型迁移，改为梯度 all-reduce（DDP 语义）
                                for p in model.parameters():
                                    if p.grad is not None:
                                        dist.all_reduce(p.grad)
                                        p.grad.div_(world_size)
                            optimizer.step()
                            optimizer.zero_grad()
                    else:
                        if args.jp == 'on':
                            with torch.autograd.profiler.record_function('model transfer'):
                                send_recv(model, args.gpu, args.rank, world_size)
                    sub_iter += 1
                    st = time.time()
                if cache_client.log:
                    miss_num, try_num, miss_rate = cache_client.get_miss_rate()
                    logging.info(f'Epoch miss rate ( miss_num/try_num ) for epoch {epoch} on rank {args.rank}: {miss_num} / {try_num} = {miss_rate}')
                    time_local, time_remote = cache_client.get_total_local_remote_feats_gather_time()
                    logging.info(f'Up to now, total_local_feats_gather_time = {time_local*0.001} s, total_remote_feats_gather_time = {time_remote*0.001} s')
                logging.info(f'=> cur_epoch {epoch} finished on rank {args.rank}')

                if args.gputil:
                    monitor.stop()

                if args.eval:
                    num_acc = 0
                    tp = fp = fn = 0.0
                    model.eval()

                    def _score(pred, batch_labels):
                        nonlocal tp, fp, fn, num_acc
                        if multi:
                            pb = (pred > 0).float()
                            tp += (pb * batch_labels).sum().item()
                            fp += (pb * (1 - batch_labels)).sum().item()
                            fn += ((1 - pb) * batch_labels).sum().item()
                        else:
                            num_acc += (pred.argmax(dim=1) == batch_labels).sum().cpu().item()

                    if not use_mg:
                        for nf in dgl.contrib.sampling.NeighborSampler(fg, len(test_nid),
                                                                      expand_factor=int(sampling[0]),
                                                                      neighbor_type='in',
                                                                      num_workers=args.num_worker,
                                                                      num_hops=len(sampling)+1,
                                                                      seed_nodes=test_nid,
                                                                      prefetch=True,
                                                                      add_self_loop=True):
                            with torch.no_grad():
                                cache_client.fetch_data(nf)
                                pred = model(nf)
                                batch_nids = nf.layer_parent_nid(-1)
                                batch_labels = fg_labels[batch_nids].cuda(args.gpu)
                                _score(pred, batch_labels)
                    else:
                        with torch.no_grad():
                            for s0 in range(0, len(test_nid), 1024):
                                chunk = test_nid[s0:s0+1024]
                                mg = batcher.build(chunk)
                                feat = feats_of(mg['nodes'])
                                ei = torch.from_numpy(mg['ei']).cuda(gpuid)
                                nw = torch.from_numpy(mg['norm_w']).cuda(gpuid)
                                out_idx = torch.from_numpy(mg['seeds_local']).cuda(gpuid)
                                pred = model(feat, ei, nw, out_idx)
                                batch_labels = fg_labels[chunk].cuda(args.gpu)
                                _score(pred, batch_labels)
                    score = (2 * tp / max(2 * tp + fp + fn, 1e-9)) if multi else num_acc / len(test_nid)
                    max_acc = max(score, max_acc)
                    logging.info(f'Epoch: {epoch}, Test Accuracy {score}')
    if args.eval:
        logging.info(f'Max acc:{max_acc}')
    if prof is not None:
        logging.info(prof.key_averages().table(sort_by='cuda_time_total'))
    logging.info(
        f'wait sampler total time: {sum(wait_sampler)}, total sub_iters: {len(wait_sampler)}, avg sub_iter time:{sum(wait_sampler)/max(len(wait_sampler),1)}')
    if args.gputil:
        logging.info(f'gpu util:{monitor.load}')


def parse_args_func(argv):
    parser = argparse.ArgumentParser(description='GNN Training (experiment composer)')
    parser.add_argument('-d', '--dataset', default="/data/cwj/pagraph/gendemo", type=str)
    parser.add_argument('-ngpu', '--num-gpu', default=1, type=int)
    parser.add_argument('-s', '--sampling', default="2-2-2", type=str)
    parser.add_argument('-hd', '--hidden-size', default=256, type=int)
    parser.add_argument('-ncls', '--n-classes', default=60, type=int)
    parser.add_argument('-bs', '--batch-size', default=2, type=int)
    parser.add_argument('-dr', '--dropout', default=0.2, type=float)
    parser.add_argument('-lr', '--lr', default=3e-2, type=float)
    parser.add_argument('-wdy', '--weight-decay', default=0, type=float)
    parser.add_argument('-mn', '--model-name', default='gcn', type=str,
                        choices=['deepergcn', 'gat', 'graphsage', 'gcn', 'film', 'demo'])
    parser.add_argument('-ep', '--epoch', default=3, type=int)
    parser.add_argument('-wkr', '--num-worker', default=1, type=int)
    parser.add_argument('-cs', '--cache-size', default=0, type=int)
    parser.add_argument('-ckpt', '--ckpt-path', default='/dev/shm', type=str)
    # ===== 模块开关（消融/对比/敏感性实验入口）=====
    parser.add_argument('-pt', '--partition-type', default='metis',
                        help='图划分模块：metis=基线 / wmetis=共邻加权 METIS（创新点一）/ '
                             '其它任意已存在的 dist_True/{N}_<tag> 目录名（调参网格用）')
    parser.add_argument('--micrograph', default='khop', choices=['khop', 'louvain'],
                        help='微图生成模块：khop=基线动态采样 / louvain=静态社区微图（创新点二）')
    parser.add_argument('--jp', default='on', choices=['on', 'off'],
                        help='模型迁移开关：on=JP-GNN 环式传模型 / off=梯度 all-reduce（消融）')
    parser.add_argument('--louvain-resolution', default=1.0, type=float,
                        help='Louvain 分辨率 γ（敏感性参数）')
    parser.add_argument('--nmax-mult', default=1, type=int,
                        help='N_max = 2^k*128 的倍数（社区规模上限敏感性参数）')
    parser.add_argument('--mg-border', default='on', choices=['on', 'off'],
                        help='微图是否纳入边界节点')
    # ===== 分布式/日志 =====
    parser.add_argument('--seed', default=None, type=int)
    parser.add_argument('--log', dest='log', action='store_true')
    parser.add_argument('--eval', action='store_true')
    parser.add_argument('--dist-url', default='tcp://127.0.0.1:23456', type=str)
    parser.add_argument('--world-size', default=1, type=int)
    parser.add_argument('--rank', default=0, type=int)
    parser.add_argument('--gpu', default=None, type=int)
    parser.add_argument('--grpc-port', default="10.5.30.43:18110", type=str)
    parser.add_argument('--gputil', action='store_true')
    parser.add_argument('--util-interval', type=float, default=0.1)
    return parser.parse_args(argv)


if __name__ == '__main__':
    torch.multiprocessing.set_start_method("spawn", force=True)
    args = parse_args_func(None)
    model_name = args.model_name
    datasetname = args.dataset.strip('/').split('/')[-1]

    log_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'artifacts', 'logs')
    if not os.path.exists(log_dir):
        os.makedirs(log_dir, exist_ok=True)
    tag = f'mg{args.micrograph}_pt{args.partition_type}_jp{args.jp}'
    if args.micrograph == 'louvain':
        tag += f'_r{args.louvain_resolution}_nm{args.nmax_mult}_b{args.mg_border}'
    log_filename = os.path.join(
        log_dir, f'dist_exp_{tag}_{model_name}_{datasetname}_trainer{args.world_size}'
                 f'_bs{args.batch_size}_sl{args.sampling}_ep{args.epoch}_hd{args.hidden_size}.log')
    while os.path.exists(log_filename):
        base, extension = os.path.splitext(log_filename)
        log_filename = f"{base}_1{extension}"
        print(f"new log_filename: {log_filename}")

    ngpus_per_node = 1
    logging.info(f"ngpus_per_node: {ngpus_per_node}")
    log_queue = setup_primary_logging(log_filename, "error.log")
    main(ngpus_per_node)


def send_recv(model, gpu, rank, world_size):
    for val in model.parameters():
        val_cpu = val.cpu()
        new_val = torch.zeros_like(val_cpu)
        if rank % 2:
            torch.distributed.send(val_cpu, dst=(rank-1+world_size) % world_size)
            torch.distributed.recv(new_val)
        else:
            torch.distributed.recv(new_val)
            torch.distributed.send(val_cpu, dst=(rank-1+world_size) % world_size)
        with torch.no_grad():
            val[:] = new_val.cuda(gpu)
