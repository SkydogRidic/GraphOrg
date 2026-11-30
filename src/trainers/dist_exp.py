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
from micrograph.hotcache import PinnedStaging, CommunityFeatureCache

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
    staging = None
    feat_cache = None
    if use_mg:
        # 创新点二：静态社区微图。rank0 离线聚类（有缓存则直接读），其余 rank 等 barrier 后读缓存
        comm = get_communities(args.dataset, len(sampling), args.nmax_mult,
                               args.louvain_resolution, adj_coo=fg_adj, rank=args.rank)
        torch.distributed.barrier()
        comm_idx = CommunityIndex(comm)
        batcher = MicrographBatcher(fg_adj, comm_idx, border=(args.mg_border == 'on'),
                                    trim_k=len(sampling) if args.mg_trim == 'on' else 0)
        if gpuid == 0:
            logging.info(f'[micrograph] n_comm={comm_idx.n_comm}, '
                         f'size p50/p90/max='
                         f'{np.percentile(comm_idx.sizes, [50, 90]).astype(int).tolist()}'
                         f'/{comm_idx.sizes.max()}, border={args.mg_border}')
        model = GCNMicrograph(featdim, args.hidden_size, args.n_classes, len(sampling), args.dropout)
        # 方案 5：pinned 异步 H2D 缓冲池 + 热社区特征 LRU 缓存（--mg-cache-mb 0 可关）
        staging = PinnedStaging(device)
        if args.mg_cache_mb > 0:
            feat_cache = CommunityFeatureCache(comm_idx.n_comm, args.mg_cache_mb * 1e6)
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
    if use_mg:
        # eval 工作单元预切分（E0 分片 + E1 社区单趟打包），全 rank 同序后按 rank 取片
        batcher.set_test_nodes(test_nid)
        if args.eval_mode == 'comm':
            groups, cur, cur_n = [], [], 0
            for c in sorted(batcher._test_cids, key=lambda c: -comm_idx.sizes[c]):
                sz = int(comm_idx.sizes[c])
                if cur and cur_n + sz > args.eval_cap:
                    groups.append(cur)
                    cur, cur_n = [], 0
                cur.append(c)
                cur_n += sz
            if cur:
                groups.append(cur)
            my_eval_units = groups[args.rank::world_size]
        else:
            n_chunks = (len(test_nid) + 1023) // 1024
            my_eval_units = list(range(args.rank, n_chunks, world_size))
    else:
        my_eval_units = None

    # 主指标 A 协议中立评估的全图张量（一次性；特征全量拉取计入 setup，不计入每 epoch 统计差分）
    full_g = None
    if args.eval_full:
        from prepartition.ecc import undirected_csr as _ucsr
        csr_f = _ucsr(fg_adj)
        N = csr_f.shape[0]
        rows = np.repeat(np.arange(N), np.diff(csr_f.indptr))
        cols = csr_f.indices
        ei_f = np.stack([np.concatenate([rows, np.arange(N)]),
                         np.concatenate([cols, np.arange(N)])])
        deg_f = np.bincount(ei_f[1], minlength=N).astype(np.float64)   # 含自环的度（对称图入=出）
        nw_f = (1.0 / np.sqrt(deg_f[ei_f[0]] * deg_f[ei_f[1]])).astype(np.float32)
        raw = cache_client.get_feats_from_server(np.arange(N, dtype=np.int64))
        full_g = {
            'ei': torch.from_numpy(np.ascontiguousarray(ei_f)).cuda(gpuid),
            'nw': torch.from_numpy(nw_f).cuda(gpuid),
            'deg': torch.from_numpy(deg_f).cuda(gpuid),
            'feat': torch.frombuffer(raw, dtype=torch.float32).reshape(N, featdim).cuda(gpuid),
            'idx': torch.from_numpy(test_nid).cuda(gpuid),
        }
        # 全图预取是一次性 setup 流量：Reset 清零，避免污染 server 侧 miss/try 累计统计
        # （2026-11-29 实测污染量 = 0.75×169343 = 127008，曾把 cmetis 的 0 miss 淹成 0.60）
        cache_client.Reset()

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

    def mg_feats(mg):
        """微图取特征（方案 5）：按社区块取行（comm_rows 给出批内目标行与社区块内源行）。
        热社区命中直接从本地 pinned 缓存读；未命中社区**整块**走 gRPC 并入库
        （trim 模式下批内只用其 k-hop 行，但入库整块供后续批复用）。
        缓存关闭时退化为整批走 gRPC；特征值逐位不变，只改数据来源。"""
        rows_spec = mg['comm_rows']
        n = mg['n_nodes']
        if feat_cache is None:
            if n == 0:
                return torch.zeros(0, featdim, device=device)
            raw = cache_client.get_feats_from_server(mg['nodes'])
            arr = torch.frombuffer(raw, dtype=torch.float32).reshape(n, featdim).numpy()
            return staging.to_gpu('feat', arr, torch.float32)
        miss_cids = [c for c, _, _ in rows_spec if not feat_cache.in_cache[c]]
        blocks = {}
        if miss_cids:
            miss_nodes = np.concatenate([comm_idx.members[c] for c in miss_cids])
            raw = cache_client.get_feats_from_server(miss_nodes)
            arr = torch.frombuffer(raw, dtype=torch.float32).reshape(len(miss_nodes), featdim)
            o = 0
            for c in miss_cids:
                sz = len(comm_idx.members[c])
                blocks[c] = arr[o:o + sz]
                o += sz
        flat, handle = staging.cpu_buf('feat', n * featdim, torch.float32)
        feat_cpu = flat.view(n, featdim)
        hit_n = 0
        for c, dst, src in rows_spec:
            if feat_cache.in_cache[c]:
                blk = feat_cache.get(c)
                hit_n += len(dst)
            else:
                blk = blocks[c]
                feat_cache.put(c, blk)
            feat_cpu[dst] = blk[src]
        feat_cache.add_stats(hit_n, n)
        g = feat_cpu.cuda(gpuid, non_blocking=True)
        staging.mark(handle)
        return g

    with torch.autograd.profiler.profile(enabled=False, use_cuda=True) as prof:
        with torch.autograd.profiler.record_function('total epochs time'):
            for epoch in range(args.epoch):
                t_prep0 = time.time()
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

                # 空批向量跨 rank 一次 all_gather（循环内不再插 collective）。
                # 仅微图路径：khop 的 steps 是惰性 sampler，提前遍历会物化整 epoch nodeflow。
                if use_mg:
                    _local_ne = torch.tensor([float(len(u) > 0) for u in steps])
                    _ne_mat = [torch.zeros_like(_local_ne) for _ in range(world_size)]
                    dist.all_gather(_ne_mat, _local_ne)
                    nonempty_any = (torch.stack(_ne_mat).sum(dim=0) > 0.5).tolist()
                else:
                    nonempty_any = None
                t_prep = time.time() - t_prep0

                model.train()
                n_sub_batches = len(sub_batch_offsets) - 1
                logging.info(f'n_sub_batches:{n_sub_batches}')

                sub_iter = 0
                wait_sampler = []
                mg_u_sum = 0
                mg_u_cnt = 0
                # 逐段计时（2026-11-27 加，供基线/改进逐段对比；不改变任何 collective 顺序）
                ph = {'wait': 0.0, 'build': 0.0, 'fetch': 0.0, 'fwd': 0.0,
                      'sync': 0.0, 'bwd': 0.0, 'step': 0.0}
                st = time.time()
                for unit in steps:
                    t_wait = time.time() - st
                    wait_sampler.append(t_wait)
                    ph['wait'] += t_wait
                    # 空批对称化（2026-11-27 修复老代码地雷，微图路径）：nonempty_any 在 epoch
                    # 开头由一次 all_gather 定好，任一 rank 子批非空则全体进前反向（空批 rank
                    # 走 0 行前向，梯度全 0，DDP/backward/barrier 全部对称）。旧代码各 rank 独立
                    # 跳过 → if 内 barrier 与 DDP allreduce 配对错位 → 死锁。khop 路径保持旧行为。
                    if use_mg:
                        nonempty = bool(nonempty_any[sub_iter])
                    else:
                        nonempty = unit._node_mapping.tousertensor().shape[0] > 0
                    t_build = t_fetch = t_fwd = t_sync = t_bwd = 0.0
                    if nonempty:
                        if not use_mg:
                            _t = time.time()
                            cache_client.fetch_data(unit)
                            t_fetch = time.time() - _t
                            batch_nid = unit.layer_parent_nid(-1)
                            _t = time.time()
                            pred = model(unit)
                            t_fwd = time.time() - _t
                        else:
                            _t = time.time()
                            mg = batcher.build(unit)
                            t_build = time.time() - _t
                            _t = time.time()
                            feat = mg_feats(mg)
                            ei = staging.to_gpu('ei', mg['ei'], torch.int64)
                            nw = staging.to_gpu('nw', mg['norm_w'], torch.float32)
                            out_idx = staging.to_gpu('idx', mg['seeds_local'], torch.int64)
                            t_fetch = time.time() - _t
                            batch_nid = unit
                            _t = time.time()
                            pred = model(feat, ei, nw, out_idx)
                            t_fwd = time.time() - _t
                            mg_u_sum += mg['n_nodes']
                            mg_u_cnt += 1
                        labels = fg_labels[batch_nid].cuda(gpuid, non_blocking=True)
                        _t = time.time()
                        loss = loss_fn(pred, labels)
                        t_fwd += time.time() - _t
                        _t = time.time()
                        dist.barrier()
                        t_sync = time.time() - _t
                        _t = time.time()
                        loss.backward()
                        t_bwd = time.time() - _t

                    _t = time.time()
                    dist.barrier()
                    t_sync += time.time() - _t
                    _t = time.time()
                    if (sub_iter+1) % world_size == 0:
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
                            send_recv(model, args.gpu, args.rank, world_size)
                    t_step = time.time() - _t
                    ph['build'] += t_build
                    ph['fetch'] += t_fetch
                    ph['fwd'] += t_fwd
                    ph['sync'] += t_sync
                    ph['bwd'] += t_bwd
                    ph['step'] += t_step
                    sub_iter += 1
                    st = time.time()
                if cache_client.log:
                    miss_num, try_num, miss_rate = cache_client.get_miss_rate()
                    logging.info(f'Epoch miss rate ( miss_num/try_num ) for epoch {epoch} on rank {args.rank}: {miss_num} / {try_num} = {miss_rate}')
                    time_local, time_remote = cache_client.get_total_local_remote_feats_gather_time()
                    logging.info(f'Up to now, total_local_feats_gather_time = {time_local*0.001} s, total_remote_feats_gather_time = {time_remote*0.001} s')
                if use_mg and args.rank == 0:
                    _cache_stat = f' cache {feat_cache.epoch_stats()}' if feat_cache is not None else ' cache off'
                    logging.info(f'[mg] meanU={mg_u_sum / max(mg_u_cnt, 1):.0f} batches={mg_u_cnt} '
                                 f'build_fast={batcher.n_build_fast} build_generic={batcher.n_build_generic} '
                                 f'trim_saved={batcher.n_trim_nodes_saved}'
                                 f'{_cache_stat}')
                logging.info(f'=> cur_epoch {epoch} finished on rank {args.rank}')

                if args.gputil:
                    monitor.stop()

                # eval 降频：每 --eval-interval 个 epoch 评一次 + 末 epoch 必评（跨族对比需同协议）
                do_eval = args.eval and ((epoch + 1) % args.eval_interval == 0
                                         or epoch == args.epoch - 1)
                t_eval = 0.0
                t_eval0 = time.time()
                if do_eval:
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
                            if args.eval_full:
                                # 协议中立：全图邻域推理。微图模型用自身约定（对称归一+自环）；
                                # khop 模型按其训练约定（邻均值+自环）做全图 scatter（权重映射加载）
                                if use_mg:
                                    pred = model(full_g['feat'], full_g['ei'], full_g['nw'], full_g['idx'])
                                else:
                                    wrap = GCNMicrograph(featdim, args.hidden_size, args.n_classes,
                                                         len(sampling), args.dropout)
                                    sd = wrap.state_dict()
                                    srcm = model.module.state_dict()
                                    for i in range(len(wrap.layers)):
                                        sd[f'layers.{i}.weight'] = srcm[f'layers.{i}.linear.weight']
                                        sd[f'layers.{i}.bias'] = srcm[f'layers.{i}.linear.bias']
                                    wrap.load_state_dict(sd)
                                    wrap.cuda(gpuid)
                                    wrap.eval()
                                    h = full_g['feat']
                                    for i, lin in enumerate(wrap.layers):
                                        msg = h[full_g['ei'][0]]
                                        agg = torch.zeros_like(h).index_add_(0, full_g['ei'][1], msg)
                                        agg = agg / full_g['deg'].unsqueeze(1)
                                        h = lin(agg)
                                        if i < len(wrap.layers) - 1:
                                            h = F.relu(h)
                                    pred = h[full_g['idx']]
                                _score(pred, fg_labels[test_nid].cuda(args.gpu))
                            elif args.eval_mode == 'comm':
                                # E1：按社区单趟 eval（不交并打包，语义=seed 只看本社区内部边）
                                for g in my_eval_units:
                                    mgc = batcher.build_comm_group(g)
                                    if len(mgc['seed_gids']) == 0:
                                        continue
                                    feat = mg_feats(mgc)
                                    ei = staging.to_gpu('ei', mgc['ei'], torch.int64)
                                    nw = staging.to_gpu('nw', mgc['norm_w'], torch.float32)
                                    out_idx = staging.to_gpu('idx', mgc['seeds_local'], torch.int64)
                                    pred = model(feat, ei, nw, out_idx)
                                    _score(pred, fg_labels[mgc['seed_gids']].cuda(args.gpu))
                            else:
                                # E0：union 协议也按 rank 分片 chunk
                                for s0 in my_eval_units:
                                    chunk = test_nid[s0*1024:(s0+1)*1024]
                                    mg = batcher.build(chunk)
                                    feat = mg_feats(mg)
                                    ei = staging.to_gpu('ei', mg['ei'], torch.int64)
                                    nw = staging.to_gpu('nw', mg['norm_w'], torch.float32)
                                    out_idx = staging.to_gpu('idx', mg['seeds_local'], torch.int64)
                                    pred = model(feat, ei, nw, out_idx)
                                    batch_labels = fg_labels[chunk].cuda(args.gpu)
                                    _score(pred, batch_labels)
                            if world_size > 1 and not args.eval_full:
                                # eval_full 时各 rank 冗余全量评，计数已全局，禁止再归约
                                _ct = torch.tensor([num_acc, tp, fp, fn], dtype=torch.float64)
                                dist.all_reduce(_ct)
                                num_acc, tp, fp, fn = _ct.tolist()
                    score = (2 * tp / max(2 * tp + fp + fn, 1e-9)) if multi else num_acc / len(test_nid)
                    max_acc = max(score, max_acc)
                    logging.info(f'Epoch: {epoch}, Test Accuracy {score}')
                    t_eval = time.time() - t_eval0
                if args.rank == 0:
                    logging.info(
                        f'[phase] ep{epoch} prep={t_prep:.2f} wait={ph["wait"]:.2f} '
                        f'build={ph["build"]:.2f} fetch={ph["fetch"]:.2f} fwd={ph["fwd"]:.2f} '
                        f'sync={ph["sync"]:.2f} bwd={ph["bwd"]:.2f} step={ph["step"]:.2f} '
                        f'eval={t_eval:.2f} total={t_prep + sum(ph.values()) + t_eval:.2f}')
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
                        help='Louvain 分辨率 γ（敏感性参数；方案 1：调大拆巨型社区）')
    parser.add_argument('--nmax-mult', default=1, type=float,
                        help='N_max = 2^k*128 的倍数（社区规模上限敏感性参数；支持小数，'
                             '方案 2：0.5/0.25 = 上限 256/128，只砍顶格巨社区）')
    parser.add_argument('--mg-border', default='on', choices=['on', 'off'],
                        help='微图是否纳入边界节点')
    parser.add_argument('--mg-cache-mb', default=2048, type=float,
                        help='热社区特征缓存字节预算 MB（方案 5；0=关闭）')
    parser.add_argument('--eval-interval', default=1, type=int,
                        help='eval 降频：每 N 个 epoch 评一次 + 末 epoch 必评（1=每 epoch，旧行为）')
    parser.add_argument('--eval-mode', default='union', choices=['union', 'comm'],
                        help='eval 协议：union=旧口径（seed chunk 社区并集，跨 epoch 可比）/ '
                             'comm=按社区单趟（E1，便宜一个量级，监控用；感受野=单社区内部边）')
    parser.add_argument('--eval-cap', default=8192, type=int,
                        help='comm 模式 eval 每组节点数上限（打包小社区摊销 kernel 启动）')
    parser.add_argument('--mg-trim', default='on', choices=['on', 'off'],
                        help='B1：训练微图裁剪到 seed 社区内 k-hop（k=层数；off=旧全社区并集）')
    parser.add_argument('--eval-full', action='store_true',
                        help='主指标 A 的协议中立评估：两法都在全图邻域上推理（消除采样子树/社区并集的'
                             '感受野混淆）；khop 模型按其训练约定（邻均值+自环）做全图 scatter，'
                             '微图模型按其约定（对称归一化+自环）；每 rank 冗余全量评（无需分片）')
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
        if args.mg_cache_mb > 0:
            tag += f'_fc{int(args.mg_cache_mb)}'
        if args.eval_interval > 1:
            tag += f'_ei{args.eval_interval}'
        if args.mg_trim != 'on':
            tag += f'_tr0'
    if args.eval_mode != 'union':
        tag += f'_ev{args.eval_mode}'
    if args.eval_full:
        tag += '_ef'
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
