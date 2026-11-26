#!/usr/bin/env python3
"""
LeapGNN 单机模拟分布式启动器 (方式二)
======================================
在单台机器上通过"IP 别名 + 多进程"模拟分布式 GNN 训练，运行真实的分布式代码路径：
  - N 个 Go gRPC 缓存服务器（每个绑定到不同的别名 IP，各自缓存一个 METIS 图分区）
  - N 个训练进程（torch.distributed DDP 做梯度同步 + gRPC 从缓存服务器取特征）
  - 服务器之间通过 gRPC 互相拉取远端分区的特征（PeerServerGet）

与 README 方式二的区别
----------------------
原方案（servers_start.py / clients_start.py）通过 SSH 登录到每个别名 IP，并让
Go server 通过扫描网卡自动探测"自己"的 IP。但单机上所有别名 IP 都挂在同一张
网卡 eth0 上，扫描结果对所有进程都一样，无法区分各自是哪个节点，因此：
  1. 给 Go server 增加了 `-nodeip` 参数（dist/common/nodeip.go），显式指定本节点 IP；
  2. 直接把 N 个 server + N 个 client 作为本地子进程启动，绕过 SSH 编排层。

用法
----
    conda activate repgnn
    python scripts/local_dist.py              # 4 节点 GCN 默认配置
    python scripts/local_dist.py --nodes 2    # 2 节点
    python scripts/local_dist.py --eval       # 额外做测试集评估（更慢）

结果
----
- 训练日志:  artifacts/logs/<trainerstem>_<model>_<dataset>_trainer<N>_bs<..>_sl<..>_ep<..>_hd<..>.log
  （trainerstem = --trainer 的文件名去掉 .py，如 dist_ddp / dist_jpgnn / dist_p3）
- server 日志: artifacts/logs/server_rank<r>.log
- client stdout: artifacts/logs/client_rank<r>.out
"""

import argparse
import glob
import os
import re
import shlex
import signal
import socket
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIST = os.path.join(REPO, 'dist')
LOGS = os.path.join(REPO, 'artifacts', 'logs')
PYTHON = '/root/miniconda3/envs/repgnn/bin/python'


def parse_args():
    p = argparse.ArgumentParser(description='LeapGNN single-machine simulated distributed launcher')
    p.add_argument('--nodes', type=int, default=4, help='number of simulated nodes')
    p.add_argument('--dataset', default='ogbn_arxiv0', help='dataset name under dist/repgnn_data/')
    p.add_argument('--model', default='gcn', choices=['gcn', 'gat', 'graphsage'])
    p.add_argument('--sampling', default='2-2', help='neighbor sampling fanout, e.g. 2-2')
    p.add_argument('--batch-size', type=int, default=512)
    p.add_argument('--hidden', type=int, default=16)
    p.add_argument('--epoch', type=int, default=3)
    p.add_argument('--lr', type=float, default=0.01)
    p.add_argument('--base-ip', default='12.12.12.1', help='first alias IP; node i uses <base-ip>+i')
    p.add_argument('--grpc-port', type=int, default=18113, help='gRPC port of cache servers')
    p.add_argument('--dist-port', type=int, default=23451, help='torch.distributed rendezvous port')
    p.add_argument('--eval', action='store_true', help='enable test-set evaluation each epoch')
    p.add_argument('--trainer', default='src/trainers/dist_ddp.py',
                   help='training entry script under repo root '
                        '(e.g. src/trainers/dist_ddp.py, src/trainers/dist_jpgnn.py, src/trainers/dist_exp.py)')
    p.add_argument('--keep-server', action='store_true', help='do not kill servers after run')
    p.add_argument('--partition-type', default='metis', type=str,
                   help='Go 缓存服务器使用的分区类型（须与训练入口 -pt 一致，如 wmetis）；'
                        '不一致会导致 server 缓存与 client nid2pid 错配、miss 虚高')
    p.add_argument('--extra', default='', type=str,
                   help='追加给训练入口的原始参数字符串，如 '
                        '"--micrograph louvain -pt wmetis --jp off"（实验模块开关透传）')
    return p.parse_args()


def node_ip(base_ip, i):
    parts = base_ip.split('.')
    parts[-1] = str(int(parts[-1]) + i)
    return '.'.join(parts)


def tcp_ready(ip, port, timeout=0.5):
    try:
        with socket.create_connection((ip, port), timeout=timeout):
            return True
    except OSError:
        return False


def wait_for_servers(ips, port, timeout=120):
    start = time.time()
    while time.time() - start < timeout:
        ready = [tcp_ready(ip, port) for ip in ips]
        if all(ready):
            return True
        time.sleep(1)
    return False


def summarize(log_path, wall_time):
    """解析训练日志，提取每个 rank 的最终 miss rate / local·remote 特征耗时 / 精度，打印汇总表。"""
    miss = {}       # rank -> 最终 miss rate（server 累计计数器，逐 epoch 递增）
    local_g = {}    # rank -> 累计 local gather (s)
    remote_g = {}   # rank -> 累计 remote gather (s)
    test_acc = {}   # rank -> (epoch, acc)
    max_acc = {}    # rank -> max acc
    with open(log_path) as fh:
        for line in fh:
            m = re.search(r'for epoch \d+ on rank (\d+):\s*\d+ / \d+ = ([\d.]+)', line)
            if m:
                miss[int(m.group(1))] = float(m.group(2))
            m = re.search(r'Rank (\d+) \| Up to now, total_local_feats_gather_time = ([\d.eE+-]+) s, '
                          r'total_remote_feats_gather_time = ([\d.eE+-]+) s', line)
            if m:
                r = int(m.group(1))
                local_g[r] = float(m.group(2))
                remote_g[r] = float(m.group(3))
            m = re.search(r'Rank (\d+) \| Epoch: (\d+), Test Accuracy ([\d.]+)', line)
            if m:
                test_acc[int(m.group(1))] = (int(m.group(2)), float(m.group(3)))
            m = re.search(r'Rank (\d+) \| Max acc:([\d.]+)', line)
            if m:
                max_acc[int(m.group(1))] = float(m.group(2))

    print(f'----- 关键指标汇总（wall time {wall_time:.1f} s）-----')
    print(f'{"rank":>4} {"miss_rate":>9} {"local(s)":>9} {"remote(s)":>9} {"test_acc":>9} {"max_acc":>9}')
    for r in sorted(miss):
        mr = miss.get(r, float('nan'))
        lg = local_g.get(r, float('nan'))
        rg = remote_g.get(r, float('nan'))
        ep, ta = test_acc.get(r, (float('nan'), float('nan')))
        ma = max_acc.get(r, float('nan'))
        print(f'{r:>4} {mr*100:>8.2f}% {lg:>9.2f} {rg:>9.2f} {ta*100:>8.2f}% {ma*100:>8.2f}%')


def main():
    args = parse_args()
    os.makedirs(LOGS, exist_ok=True)

    ips = [node_ip(args.base_ip, i) for i in range(args.nodes)]
    cache_group = ','.join(ips)  # 顺序即分区编号：ips[i] -> part i
    dataset_rel = f'./repgnn_data/{args.dataset}'
    dataset_abs = os.path.join(DIST, 'repgnn_data', args.dataset)
    if not os.path.exists(dataset_abs):
        print(f'ERROR: dataset not found at {dataset_abs}')
        sys.exit(1)

    # 确保 N 路 METIS 分区已存在
    part_dir = os.path.join(dataset_abs, f'dist_True/{args.nodes}_metis')
    if not os.path.exists(part_dir):
        print(f'=> generating {args.nodes}-way METIS partition ...')
        subprocess.run([PYTHON, os.path.join(REPO, 'src/prepartition/metis.py'),
                        '--partition', str(args.nodes), '--dataset', dataset_abs], check=True)
    else:
        print(f'=> partition already exists: {part_dir}')

    # 清理旧的 server / client 进程与 shm、以及 server_done.txt 遗留（否则多 server 抢同一 flag 文件会竞态退出）
    # 方括号模式避免 pkill 匹配到执行自己的 shell（否则第二条 pkill 与 rm 不会执行，
    # 留下孤儿 spawn_main 进程占用 23451 端口，导致后续运行 init_process_group EADDRINUSE）
    subprocess.run(f'pkill -f "dist/[s]erver" ; pkill -f "trainers/[d]ist_" ; '
                   f'pkill -f "spawn_[m]ain" ; rm -f /dev/shm/repgnn_shm* {DIST}/server_done.txt',
                   shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(1)

    # ---------- 1. 启动 N 个 Go 缓存服务器 ----------
    servers = []
    print(f'=> starting {args.nodes} Go cache servers ...')
    for i, ip in enumerate(ips):
        cmd = [os.path.join(DIST, 'server'),
               '-nodeip', ip,
               '-dataset', dataset_rel,
               '-cachegroup', cache_group,
               '-cachetype', 'static',
               '-partition_type', args.partition_type,
               '-rpcport', str(args.grpc_port),
               '-statistic']
        logf = open(os.path.join(LOGS, f'server_rank{i}.log'), 'w')
        p = subprocess.Popen(cmd, cwd=DIST, stdout=logf, stderr=subprocess.STDOUT)
        servers.append((i, ip, p))
        print(f'   rank {i}: {ip}:{args.grpc_port} (pid {p.pid})')

    if not wait_for_servers(ips, args.grpc_port):
        print('ERROR: servers did not become ready in time.')
        for _, _, p in servers:
            p.kill()
        sys.exit(1)
    # 给 server 之间建立 peer 连接留一点时间
    time.sleep(2)
    print('=> all cache servers are up.')

    # ---------- 2. 启动 N 个训练进程 ----------
    dist_url = f'tcp://{ips[0]}:{args.dist_port}'
    clients = []
    env = os.environ.copy()
    env['GLOO_SOCKET_IFNAME'] = 'eth0'
    env['CUDA_VISIBLE_DEVICES'] = '0'
    print(f'=> starting {args.nodes} training clients (dist_url={dist_url}) ...')
    for r, ip in enumerate(ips):
        cmd = [PYTHON, os.path.join(REPO, args.trainer),
               '-mn', args.model,
               '-bs', str(args.batch_size),
               '-s', args.sampling,
               '-ep', str(args.epoch),
               '-lr', str(args.lr),
               '--dist-url', dist_url,
               '--world-size', str(args.nodes),
               '--rank', str(r),
               '--grpc-port', f'{ip}:{args.grpc_port}',
               '-d', dataset_abs,
               '-hd', str(args.hidden),
               '-wkr', str(args.nodes),
               '--log']
        if args.eval:
            cmd.append('--eval')
        if args.extra:
            cmd.extend(shlex.split(args.extra))
        outf = open(os.path.join(LOGS, f'client_rank{r}.out'), 'w')
        p = subprocess.Popen(cmd, cwd=REPO, stdout=outf, stderr=subprocess.STDOUT, env=env)
        clients.append((r, ip, p))
        print(f'   rank {r}: client pid {p.pid} -> grpc {ip}:{args.grpc_port}')

    # ---------- 3. 等待训练结束 ----------
    print('=> training ... (Ctrl-C to stop)')
    train_start = time.time()
    try:
        exit_codes = [p.wait() for _, _, p in clients]
    except KeyboardInterrupt:
        print('\n=> interrupted, killing clients ...')
        for _, _, p in clients:
            p.kill()
        exit_codes = [1] * len(clients)
    train_wall = time.time() - train_start

    print(f'=> client exit codes: {exit_codes}')
    ok = all(c == 0 for c in exit_codes)

    # ---------- 4. 汇总日志 ----------
    log_dir = os.path.join(REPO, 'artifacts', 'logs')
    prefix = os.path.splitext(os.path.basename(args.trainer))[0].replace('dgl_', '')
    candidates = sorted(glob.glob(os.path.join(log_dir, f'{prefix}*.log')), key=os.path.getmtime)
    train_log = candidates[-1] if candidates else None
    if train_log:
        print(f'\n=> 训练日志: {train_log}')
        summarize(train_log, train_wall)
    else:
        print(f'\n=> 未找到训练日志（前缀 {prefix}_），请查看 artifacts/logs/ 目录')

    # ---------- 5. 清理 ----------
    if not args.keep_server:
        for _, _, p in servers:
            p.kill()
        subprocess.run('rm -f /dev/shm/repgnn_shm*', shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print('=> servers stopped.')

    print('\nDONE' if ok else '\nFINISHED WITH ERRORS (see logs/client_rank*.out)')


if __name__ == '__main__':
    main()
