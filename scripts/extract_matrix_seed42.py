#!/usr/bin/env python3
"""提取 seed42 矩阵 18 行 rank0 指标 → JSON + markdown 表片段（只用 stdlib，系统 python3 可跑）。
主指标 A：逐 epoch (累计训练墙钟[不含 eval], acc) 点列 + time-to-τ。
主指标 B：暖稳态（ep1+）每 epoch 远程特征字节 = Δmiss_num × dim(128) × 4B；请求数 = Δmiss_num。
解释层：[phase] 段均值、[mg] meanU/trim_saved/hit、driver 墙钟。
"""
import re, os, glob, json, datetime, sys

SEED = sys.argv[1] if len(sys.argv) > 1 else '42'
RUNDIR = sys.argv[2] if len(sys.argv) > 2 else 'artifacts/cluster_run_2026-11-28'
FAMILY = sys.argv[3] if len(sys.argv) > 3 else 'arxiv'   # arxiv | proteins
CHAINLOG = ('artifacts/matrix_chain_proteins_20261129.log' if FAMILY == 'proteins'
            else 'artifacts/matrix_chain_20261128.log')
DIM = 8 if FAMILY == 'proteins' else 128
FB = DIM * 4  # bytes/feature（arxiv 512B，proteins 32B）

if FAMILY == 'proteins':
    # proteins 无 L0_p（dist_ddp 无多标签分支）；"Test Accuracy" 实为 micro-F1（dist_exp.py:539）
    BASE = [
        ('L1_p',    'L1 khop基线',     'metis'),
        ('L2_p',    'L2 khop+jp',      'metis'),
        ('L125_p',  'L1+②⑤ louvain',  'metis'),
        ('L225_p',  'L2+②⑤ +jp',      'metis'),
        ('X1_p',    'X1 关缓存',       'metis'),
        ('X2_p',    'X2 关trim',       'metis'),
        ('L1w_p',   'L1w khop+①',     'wmetis'),
        ('L125w_p', 'L1+②⑤-w louvain','wmetis'),
    ]
    def _nm(b, bw):
        return (b.replace('_p', 'g_p') if bw == '1g' else b) + f'_s{SEED}'
else:
    BASE = [
        ('L0',    'L0 朴素DDP',      'metis'),
        ('L1',    'L1 khop基线',     'metis'),
        ('L2',    'L2 khop+jp',      'metis'),
        ('L125',  'L1+②⑤ louvain',  'metis'),
        ('L225',  'L2+②⑤ +jp',      'metis'),
        ('X1',    'X1 关缓存',       'metis'),
        ('X2',    'X2 关trim',       'metis'),
        ('L1w',   'L1w khop',        'wmetis'),
        ('L125w', 'L1+②⑤-w louvain','wmetis'),
    ]
    def _nm(b, bw):
        return f"{b}{'g' if bw == '1g' else ''}_s{SEED}"
ROWS = [(_nm(b, bw), lab, pt, bw) for b, lab, pt in BASE for bw in ('none', '1g')]

miss_re = re.compile(r'miss rate .* for epoch (\d+) on rank 0: (\d+) / (\d+) = ([\d.]+)')
acc_re = re.compile(r'Epoch: (\d+), Test Accuracy ([\d.]+)')
maxacc_re = re.compile(r'Max acc:([\d.]+)')
phase_re = re.compile(r'\[phase\] ep(\d+) prep=([\d.]+) wait=([\d.]+) build=([\d.]+) fetch=([\d.]+) '
                      r'fwd=([\d.]+) sync=([\d.]+) bwd=([\d.]+) step=([\d.]+) eval=([\d.]+) total=([\d.]+)')
mg_re = re.compile(r'\[mg\] meanU=(\d+) batches=(\d+) build_fast=(\d+) build_generic=(\d+) '
                   r'trim_saved=(\d+) cache hit=(\d+)/(\d+) \(([\d.]+)%\)')
ts_re = re.compile(r'^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d\d\d)')

def ts2s(line, t0):
    m = ts_re.match(line)
    if not m or t0 is None:
        return None
    t = datetime.datetime.strptime(m.group(1), '%Y-%m-%d %H:%M:%S,%f')
    return (t - t0).total_seconds()

def pick_log(d):
    logs = sorted(glob.glob(os.path.join(d, 'logs_rank0', 'dist_*.log')))
    return logs[-1] if logs else None  # 重试时 _1 后缀 = 有效 run（排序在后）

def driver_walls():
    walls = {}
    try:
        for line in open(CHAINLOG):
            m = re.match(r'(\S+) rc=(\d+) wall=(\d+)s', line)
            if m:
                walls[m.group(1)] = int(m.group(3))
    except FileNotFoundError:
        pass
    return walls

def parse(path):
    miss, acc, phase, mg = {}, {}, {}, {}
    maxacc, t0, acc_ts = None, None, {}
    for line in open(path, errors='replace'):
        if t0 is None:
            m0 = ts_re.match(line)
            if m0:
                t0 = datetime.datetime.strptime(m0.group(1), '%Y-%m-%d %H:%M:%S,%f')
        m = miss_re.search(line)
        if m:
            miss[int(m.group(1))] = (int(m.group(2)), int(m.group(3)))
            continue
        m = acc_re.search(line)
        if m:
            acc[int(m.group(1))] = float(m.group(2))
            acc_ts[int(m.group(1))] = ts2s(line, t0)
            continue
        m = maxacc_re.search(line)
        if m:
            maxacc = float(m.group(1)); continue
        m = phase_re.search(line)
        if m:
            g = list(map(float, m.groups()[1:]))
            phase[int(m.group(1))] = dict(zip(
                ['prep','wait','build','fetch','fwd','sync','bwd','step','eval','total'], g))
            continue
        m = mg_re.search(line)
        if m:
            # [mg] 行无 epoch 号，按出现顺序即 ep0,1,2...
            mg[len(mg)] = dict(meanU=int(m.group(1)), batches=int(m.group(2)),
                               trim_saved=int(m.group(5)),
                               hit_num=int(m.group(6)), hit_den=int(m.group(7)),
                               hit_pct=float(m.group(8)))
    return miss, acc, phase, mg, maxacc, acc_ts

out = {}
walls = driver_walls()
for name, label, pt, bw in ROWS:
    d = os.path.join(RUNDIR, name)
    log = pick_log(d)
    if not log:
        out[name] = {'error': 'no log'}
        continue
    miss, acc, phase, mg, maxacc, acc_ts = parse(log)
    eps = sorted(acc)
    # 主指标 B：Δmiss → 字节/请求（暖 = ep1+）
    b_warm, req_warm = [], []
    for e in eps:
        if e == 0:
            continue
        if e in miss and (e - 1) in miss:
            d_req = miss[e][0] - miss[e - 1][0]
            req_warm.append(d_req)
            b_warm.append(d_req * FB / 1e6)
    # 主指标 A：累计训练墙钟（phase 在位时 = Σ(total-eval)；否则用 acc 时间戳近似[含 eval]）
    a_points, has_phase = [], bool(phase)
    if has_phase:
        T = 0.0
        for e in sorted(phase):
            T += phase[e]['total'] - phase[e]['eval']
            if e in acc:
                a_points.append((round(T, 1), acc[e]))
    else:
        for e in eps:
            if acc_ts.get(e) is not None:
                a_points.append((round(acc_ts[e], 1), acc[e]))
    # phase 暖均值
    ph_warm = {}
    if has_phase:
        keys = phase[min(phase)].keys()
        warm = [phase[e] for e in sorted(phase) if e >= 1]
        ph_warm = {k: round(sum(p[k] for p in warm) / len(warm), 2) for k in keys} if warm else {}
    mg_last = mg[max(mg)] if mg else None
    out[name] = {
        'label': label, 'pt': pt, 'bw': bw, 'log': log,
        'driver_wall_s': walls.get(name),
        'max_acc': maxacc, 'acc_ep': {str(e): round(acc[e], 4) for e in eps},
        'a_points': a_points, 'a_wall_has_phase': has_phase,
        'train_wall_s': round(sum(p['total'] - p['eval'] for p in phase.values()), 1) if has_phase else None,
        'eval_wall_s': round(sum(p['eval'] for p in phase.values()), 1) if has_phase else None,
        'warm_MB_per_ep': round(sum(b_warm) / len(b_warm), 2) if b_warm else None,
        'warm_req_per_ep': int(sum(req_warm) / len(req_warm)) if req_warm else None,
        'cold_ep0_MB': round(miss[0][0] * FB / 1e6, 1) if 0 in miss else None,
        'miss_final': round(miss[max(miss)][0] / miss[max(miss)][1], 4) if miss else None,
        'phase_warm': ph_warm,
        'mg': ({'meanU': mg_last['meanU'], 'trim_saved': mg_last['trim_saved'],
                'hit_pct': mg_last['hit_pct']} if mg_last else None),
    }

os.makedirs('artifacts/analysis', exist_ok=True)
_jname = (f'proteins_seed{SEED}_metrics.json' if FAMILY == 'proteins'
          else f'seed{SEED}_metrics.json')
with open(f'artifacts/analysis/{_jname}', 'w') as f:
    json.dump(out, f, ensure_ascii=False, indent=1)

# ---- markdown 汇总表 ----
print('| 行 | 配置 | bw | max acc | ep9 acc | 训练墙钟Σs | eval墙钟Σs | driver墙钟s | 暖MB/ep | 暖请求/ep | meanU | hit% |')
print('|----|------|----|---------|---------|-----------|-----------|------------|---------|-----------|-------|------|')
for name, label, pt, bw in ROWS:
    r = out[name]
    if 'error' in r:
        print(f'| {name} | {label} | {bw} | — 无日志 — |'); continue
    e9 = r['acc_ep'].get('9', '—')
    mg = r['mg'] or {}
    print(f"| {name} | {label} ({pt}) | {bw} | {r['max_acc']:.4f} | {e9} | {r['train_wall_s'] if r['train_wall_s'] is not None else '—'} "
          f"| {r['eval_wall_s'] if r['eval_wall_s'] is not None else '—'} | {r['driver_wall_s'] or '—'} "
          f"| {r['warm_MB_per_ep'] if r['warm_MB_per_ep'] is not None else '—'} | {r['warm_req_per_ep'] if r['warm_req_per_ep'] is not None else '—'} "
          f"| {mg.get('meanU','—')} | {mg.get('hit_pct','—')} |")
print()
print('=== A 曲线点列 (累计训练墙钟s, acc) ===')
for name, label, pt, bw in ROWS:
    r = out[name]
    if 'error' not in r:
        tag = '' if r['a_wall_has_phase'] else '  [注: dist_ddp 无 phase，T 为含 eval 时间戳]'
        print(f"{name} ({bw}): {r['a_points']}{tag}")
print()
print('=== 暖 epoch phase 均值 (ep1-9) ===')
for name, label, pt, bw in ROWS:
    r = out[name]
    if 'error' not in r and r['phase_warm']:
        print(f"{name} ({bw}): {r['phase_warm']}")
print(f'\nJSON -> artifacts/analysis/seed{SEED}_metrics.json')
