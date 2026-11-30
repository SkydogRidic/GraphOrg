#!/usr/bin/env python3
"""11-30 批次（§4.1 空格 4 行 + 长程 2 条）指标提取与 n=6 聚合 → 直接可填 §4.1 总表。
用法: python3 scripts/extract_factorial_20261130.py [rundir]   （默认 artifacts/cluster_run_2026-11-30）
与 extract_matrix_seed42.py 的关键差异：
  1) rank0 日志按内容选（含 "Rank 0 |" 且 Test Accuracy 行最多；平手取排序靠后=重试版）——
     驱动假重试会在快照里留空壳 _1 文件，按文件名排序取 tail 会选错（11-29 §2.4 教训）。
  2) 解析 Client Args 做逐行配置断言（防旗标静默丢失，如 11-30 发现的 --util-interval 未透传）。
  3) 解析 gpu util 尾行（1g 行搭车诊断）。
输出: artifacts/analysis/factorial_20261130.json + markdown 聚合表（n=6: 3seed×2bw）。
"""
import re, os, glob, json, sys, datetime, statistics as st

RUNDIR = sys.argv[1] if len(sys.argv) > 1 else 'artifacts/cluster_run_2026-11-30'
CHAINLOG = 'artifacts/matrix_chain_20261130.log'
DIM, FB = 128, 128 * 4          # arxiv 特征 512B/节点
SEEDS = ['42', '43', '44']

# 行定义: (基名, 标签, 期望配置断言 dict)——断言键为 Client Args Namespace 字段
EXPECT_COMMON = {'eval_full': True}
ROWS = []
for S in SEEDS:
    ROWS += [
        (f'L15_s{S}',   'none', dict(micrograph='khop', partition_type='metis', jp='off',
                                     mg_cache_mb=2048.0, seed=int(S), **EXPECT_COMMON)),
        (f'L15g_s{S}',  '1g',   dict(micrograph='khop', partition_type='metis', jp='off',
                                     mg_cache_mb=2048.0, seed=int(S), gputil=True, **EXPECT_COMMON)),
        (f'L1c_s{S}',   'none', dict(micrograph='khop', partition_type='cmetis', jp='off',
                                     seed=int(S), **EXPECT_COMMON)),
        (f'L1cg_s{S}',  '1g',   dict(micrograph='khop', partition_type='cmetis', jp='off',
                                     seed=int(S), gputil=True, **EXPECT_COMMON)),
        (f'L12c_s{S}',  'none', dict(micrograph='louvain', partition_type='cmetis', jp='off',
                                     mg_border='off', nmax_mult=0.5, louvain_resolution=1.0,
                                     mg_cache_mb=0.0, seed=int(S), **EXPECT_COMMON)),
        (f'L12cg_s{S}', '1g',   dict(micrograph='louvain', partition_type='cmetis', jp='off',
                                     mg_border='off', nmax_mult=0.5, louvain_resolution=1.0,
                                     mg_cache_mb=0.0, seed=int(S), gputil=True, **EXPECT_COMMON)),
        (f'L125c_s{S}',  'none', dict(micrograph='louvain', partition_type='cmetis', jp='off',
                                      mg_border='off', nmax_mult=0.5, louvain_resolution=1.0,
                                      mg_cache_mb=2048.0, seed=int(S), **EXPECT_COMMON)),
        (f'L125cg_s{S}', '1g',   dict(micrograph='louvain', partition_type='cmetis', jp='off',
                                      mg_border='off', nmax_mult=0.5, louvain_resolution=1.0,
                                      mg_cache_mb=2048.0, seed=int(S), gputil=True, **EXPECT_COMMON)),
    ]
LONG_ROWS = [('L1_long', dict(micrograph='khop', partition_type='metis', jp='off', seed=42,
                              eval_interval=5, **EXPECT_COMMON)),
             ('L125c_long', dict(micrograph='louvain', partition_type='cmetis', jp='off',
                                 mg_border='off', nmax_mult=0.5, louvain_resolution=1.0,
                                 mg_cache_mb=2048.0, seed=42, eval_interval=5, **EXPECT_COMMON))]

miss_re = re.compile(r'miss rate .* for epoch (\d+) on rank 0: (\d+) / (\d+) = ([\d.]+)')
acc_re = re.compile(r'Epoch: (\d+), Test Accuracy ([\d.]+)')
maxacc_re = re.compile(r'Max acc:([\d.]+)')
phase_re = re.compile(r'\[phase\] ep(\d+) prep=([\d.]+) wait=([\d.]+) build=([\d.]+) fetch=([\d.]+) '
                      r'fwd=([\d.]+) sync=([\d.]+) bwd=([\d.]+) step=([\d.]+) eval=([\d.]+) total=([\d.]+)')
mg_re = re.compile(r'\[mg\] meanU=(\d+) batches=(\d+) build_fast=(\d+) build_generic=(\d+) '
                   r'trim_saved=(\d+)(?: cache hit=(\d+)/(\d+) \(([\d.]+)%\))?(.*)$')
util_re = re.compile(r'gpu util:\[([\d., ]+)\]')
args_re = re.compile(r'Client Args: Namespace\((.*)\)')
ts_re = re.compile(r'^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d\d\d)')


def ts2s(line, t0):
    m = ts_re.match(line)
    if not m or t0 is None:
        return None
    return (datetime.datetime.strptime(m.group(1), '%Y-%m-%d %H:%M:%S,%f') - t0).total_seconds()


def pick_log(d):
    """按内容选 rank0 有效日志：含 'Rank 0 |' 且 Test Accuracy 行最多；
    平手取排序靠前（=attempt1，无后缀）。11-30 教训：假重试的 attempt2（_1）在脏环境
    跑出的 acc 可严重劣化（L12c_s42: 0.434 vs attempt1 0.619），两份都完整时必须取 attempt1；
    真失败重试场景 attempt1 不满 epoch，按行数最多规则仍会正确选中 attempt2。"""
    best, best_n = None, -1
    for p in sorted(glob.glob(os.path.join(d, 'logs_rank0', 'dist_*.log'))):
        try:
            txt = open(p, errors='replace').read()
        except OSError:
            continue
        if 'Rank 0 |' not in txt:
            continue
        n = len(acc_re.findall(txt))
        if n > best_n:
            best, best_n = p, n
    return best


def parse_args_line(path):
    for line in open(path, errors='replace'):
        m = args_re.search(line)
        if m:
            out = {}
            for kv in re.finditer(r"(\w+)=('(?:[^']*)'|[\w.+-]+)", m.group(1)):
                k, v = kv.group(1), kv.group(2)
                out[k] = v.strip("'") if v.startswith("'") else v
            return out
    return {}


def check_cfg(name, got, expect):
    bad = []
    for k, v in expect.items():
        g = got.get(k)
        if g is None:
            bad.append(f'{k}: 缺失')
            continue
        try:
            gv = type(v)(g) if not isinstance(v, bool) else (g == 'True')
        except (ValueError, TypeError):
            gv = g
        if gv != v:
            bad.append(f'{k}: 期望{v} 实得{g}')
    return bad


def parse(path):
    miss, acc, phase, mg, acc_ts = {}, {}, {}, {}, {}
    maxacc, t0, util = None, None, None
    for line in open(path, errors='replace'):
        if t0 is None:
            m0 = ts_re.match(line)
            if m0:
                t0 = datetime.datetime.strptime(m0.group(1), '%Y-%m-%d %H:%M:%S,%f')
        m = miss_re.search(line)
        if m:
            miss[int(m.group(1))] = (int(m.group(2)), int(m.group(3))); continue
        m = acc_re.search(line)
        if m:
            acc[int(m.group(1))] = float(m.group(2))
            acc_ts[int(m.group(1))] = ts2s(line, t0); continue
        m = maxacc_re.search(line)
        if m:
            maxacc = float(m.group(1)); continue
        m = phase_re.search(line)
        if m:
            phase[int(m.group(1))] = dict(zip(
                ['prep','wait','build','fetch','fwd','sync','bwd','step','eval','total'],
                map(float, m.groups()[1:]))); continue
        m = mg_re.search(line)
        if m:
            g = m.groups()
            mg[len(mg)] = dict(meanU=int(g[0]), batches=int(g[1]), trim_saved=int(g[4]),
                               hit_pct=float(g[7]) if g[7] is not None else None,
                               cache_tail=(g[8] or '').strip()); continue
        m = util_re.search(line)
        if m:
            vals = [float(x) for x in m.group(1).split(',') if x.strip()]
            util = round(sum(vals) / len(vals), 3) if vals else None
    return miss, acc, phase, mg, maxacc, acc_ts, util


def driver_walls():
    walls = {}
    try:
        for line in open(CHAINLOG, errors='replace'):
            m = re.match(r'(\S+) rc=(\d+) wall=(\d+)s', line)
            if m:
                walls[m.group(1)] = (int(m.group(2)), int(m.group(3)))  # 末次(=重试后) rc/wall
    except FileNotFoundError:
        pass
    return walls


def metrics(name, expect, walls):
    d = os.path.join(RUNDIR, name)
    log = pick_log(d)
    if not log:
        return {'error': 'no rank0 log'}
    miss, acc, phase, mg, maxacc, acc_ts, util = parse(log)
    cfg = parse_args_line(log)
    cfg_bad = check_cfg(name, cfg, expect)
    n_acc = len(acc)
    eps = sorted(acc)
    b_warm, req_warm = [], []
    for e in eps:
        if e == 0:
            continue
        if e in miss and (e - 1) in miss:
            d_req = miss[e][0] - miss[e - 1][0]
            req_warm.append(d_req)
            b_warm.append(d_req * FB / 1e6)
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
    ph_warm = {}
    if has_phase:
        warm = [phase[e] for e in sorted(phase) if e >= 1]
        if warm:
            ph_warm = {k: round(sum(p[k] for p in warm) / len(warm), 2) for k in warm[0]}
    mg_last = mg[max(mg)] if mg else None
    rc_wall = walls.get(name)
    return {
        'log': log, 'n_acc_epochs': n_acc, 'cfg_mismatch': cfg_bad,
        'driver_rc': rc_wall[0] if rc_wall else None, 'driver_wall_s': rc_wall[1] if rc_wall else None,
        'max_acc': maxacc, 'acc_ep': {str(e): round(acc[e], 4) for e in eps},
        'a_points': a_points, 'a_wall_has_phase': has_phase,
        'train_wall_s': round(sum(p['total'] - p['eval'] for p in phase.values()), 1) if has_phase else None,
        'eval_wall_s': round(sum(p['eval'] for p in phase.values()), 1) if has_phase else None,
        'warm_MB_per_ep': round(sum(b_warm) / len(b_warm), 2) if b_warm else None,
        'warm_req_per_ep': int(sum(req_warm) / len(req_warm)) if req_warm else None,
        'cold_ep0_MB': round(miss[0][0] * FB / 1e6, 1) if 0 in miss else None,
        'cold_ep0_miss': round(miss[0][0] / miss[0][1], 4) if 0 in miss and miss[0][1] else None,
        'miss_final': round(miss[max(miss)][0] / miss[max(miss)][1], 4) if miss else None,
        'phase_warm': ph_warm, 'gpu_util_mean': util,
        'mg': ({'meanU': mg_last['meanU'], 'trim_saved': mg_last['trim_saved'],
                'hit_pct': mg_last['hit_pct']} if mg_last else None),
    }


walls = driver_walls()
out = {}
for name, bw, expect in ROWS:
    out[name] = dict(bw=bw, **metrics(name, expect, walls))
for name, expect in LONG_ROWS:
    out[name] = dict(bw='none', long=True, **metrics(name, expect, walls))

os.makedirs('artifacts/analysis', exist_ok=True)
with open('artifacts/analysis/factorial_20261130.json', 'w') as f:
    json.dump(out, f, ensure_ascii=False, indent=1)

# ---- n=6 聚合（§4.1 列口径）----
def agg(base):
    runs = [out.get(f'{base}{g}_s{s}') for s in SEEDS for g in ('', 'g')]
    runs = [r for r in runs if r and 'error' not in r]
    if not runs:
        return None
    def m(key, sub=None, subset=None):
        src = subset if subset is not None else runs
        vals = [ (r['mg'] or {}).get(sub) if sub else r[key] for r in src ]
        vals = [v for v in vals if v is not None]
        return round(sum(vals) / len(vals), 2) if vals else None
    accs = [r['max_acc'] * 100 for r in runs if r['max_acc'] is not None]
    # 1g 行带 --gputil（采样开销 ≈ +15% train 墙钟，11-30 实测 49.8 vs 43.2s），
    # 存档行 1g 无 gputil → 墙钟列同时给 none-only 口径供对齐比较
    none_runs = [out.get(f'{base}_s{s}') for s in SEEDS]
    none_runs = [r for r in none_runs if r and 'error' not in r]
    return {
        'n': len(runs),
        'acc_mean': round(sum(accs) / len(accs) / 100, 4) if accs else None,
        'acc_std_pp': round(st.stdev(accs), 2) if len(accs) > 1 else None,
        'acc_range_pp': round(max(accs) - min(accs), 1) if accs else None,
        'train_s': m('train_wall_s'), 'eval_s': m('eval_wall_s'),
        'train_s_none': m('train_wall_s', subset=none_runs),
        'eval_s_none': m('eval_wall_s', subset=none_runs),
        'warm_MB': m('warm_MB_per_ep'), 'warm_req': m('warm_req_per_ep'),
        'cold_MB': m('cold_ep0_MB'), 'meanU': m('mg', 'meanU'),
        'cfg_mismatch': [x for r in runs for x in r['cfg_mismatch']],
        'incomplete': [i for i, r in enumerate(runs) if r['n_acc_epochs'] < 10],
    }

print('| 配置 | acc 均值 | σ | 极差 | train墙钟Σs | (none口径) | eval墙钟Σs | 暖MB/ep | 暖请求/ep | 冷MB(ep0) | meanU | n |')
print('|------|---------|----|------|------------|-----------|-----------|---------|-----------|-----------|-------|---|')
for base, label in [('L15', 'L15 khop+⑤'), ('L1c', 'L1c khop+①′'),
                    ('L12c', 'L12c ②+①′无缓存'), ('L125c', 'L125c ②⑤+①′')]:
    a = agg(base)
    if not a:
        print(f'| {label} | — 无数据 — |'); continue
    print(f"| {label} | {a['acc_mean']} | {a['acc_std_pp']} | {a['acc_range_pp']}pp "
          f"| {a['train_s']} | {a['train_s_none']} | {a['eval_s']} | {a['warm_MB']} | {a['warm_req']} | {a['cold_MB']} "
          f"| {a['meanU']} | {a['n']} |")
    if a['cfg_mismatch']:
        print(f'|  ⚠ 配置断言异常: {sorted(set(a["cfg_mismatch"]))} |')
    if a['incomplete']:
        print(f'|  ⚠ 不满 10ep 的 run 序号: {a["incomplete"]} |')

print()
for name, _ in LONG_ROWS:
    r = out.get(name, {})
    if 'error' in r or not r.get('max_acc'):
        print(f'{name}: — 无数据 —'); continue
    curve = r['a_points']
    print(f"{name}: 终点acc={r['max_acc']:.4f} trainΣ={r['train_wall_s']}s "
          f"evalΣ={r['eval_wall_s']}s n_ep={r['n_acc_epochs']}")
    print(f'  曲线(T,acc): {curve}')
    if r['cfg_mismatch']:
        print(f'  ⚠ 配置断言异常: {r["cfg_mismatch"]}')

print('\n=== 1g 行 GPU util 均值（诊断） ===')
for name, bw, _ in ROWS:
    if bw == '1g' and out.get(name, {}).get('gpu_util_mean') is not None:
        print(f"{name}: {out[name]['gpu_util_mean']}")
print('\n=== 暖 epoch phase 均值（sync 税观察） ===')
for base in ('L15', 'L1c', 'L12c', 'L125c'):
    r = out.get(f'{base}_s42', {})
    if r.get('phase_warm'):
        print(f"{base}_s42: {r['phase_warm']}")
print('\nJSON -> artifacts/analysis/factorial_20261130.json')
