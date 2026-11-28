#!/usr/bin/env python3
"""合并多 seed 矩阵指标：每配置 n样本(=seed×bw) 的 acc 均值/极差、train墙钟、暖流量，
消融差值（合并均值差 + 逐对差），time-to-τ 分布。用法: python3 scripts/analyze_seeds.py 42 43 [44...]"""
import json, sys, statistics as st

seeds = sys.argv[1:] or ['42', '43']
data = {}
for s in seeds:
    with open(f'artifacts/analysis/seed{s}_metrics.json') as f:
        data[s] = json.load(f)

BASE = ['L0', 'L1', 'L2', 'L125', 'L225', 'X1', 'X2', 'L1w', 'L125w']
LABEL = {'L0': '朴素DDP', 'L1': 'khop基线', 'L2': 'khop+jp', 'L125': 'L1+②⑤',
         'L225': 'L2+②⑤', 'X1': '②⑤关缓存', 'X2': '②⑤关trim', 'L1w': 'khop+wmetis',
         'L125w': '②⑤+wmetis'}

def runs(b):
    out = []
    for s in seeds:
        for g in ('', 'g'):
            r = data[s].get(f'{b}{g}_s{s}')
            if r and 'error' not in r:
                out.append((f'{b}{g}_s{s}', r))
    return out

def ttt(pts, tau):
    """线性内插 time-to-τ；不可达返回 None"""
    for (t0, a0), (t1, a1) in zip(pts, pts[1:]):
        if a0 < tau <= a1:
            return t0 + (tau - a0) / (a1 - a0) * (t1 - t0)
    if pts and pts[0][1] >= tau:
        return pts[0][0]
    if pts and pts[-1][1] >= tau and all(a < tau for _, a in pts[:-1]):
        return pts[-1][0]
    return None

print(f"===== 合并 {len(seeds)} seed（每配置 {2*len(seeds)} 样本：seed×bw 重跑对）=====\n")
print('| 配置 | acc 样本 | 均值 | 极差 | 标准差 | train墙钟均值s | 暖MB/ep |')
print('|------|----------|------|------|--------|----------------|---------|')
stats = {}
for b in BASE:
    rs = runs(b)
    accs = [r['max_acc'] for _, r in rs]
    tws = [r['train_wall_s'] for _, r in rs if r['train_wall_s'] is not None]
    mbs = [r['warm_MB_per_ep'] for _, r in rs if r['warm_MB_per_ep'] is not None]
    stats[b] = dict(accs=accs, mean=st.mean(accs), spread=max(accs) - min(accs),
                    sd=st.pstdev(accs), tw=st.mean(tws) if tws else None,
                    mb=st.mean(mbs) if mbs else None, rs=rs)
    accstr = '/'.join(f'{a:.4f}' for a in accs)
    tw = f"{stats[b]['tw']:.1f}" if stats[b]['tw'] else '—'
    mb = f"{stats[b]['mb']:.1f}" if stats[b]['mb'] is not None else '—'
    print(f"| {b} {LABEL[b]} | {accstr} | **{stats[b]['mean']:.4f}** | {stats[b]['spread']*100:.1f}pp "
          f"| {stats[b]['sd']*100:.2f}pp | {tw} | {mb} |")

print('\n===== 消融差值（合并均值差；括号内=逐"重跑对"同 seed 差值）=====')
PAIRS = [('L125', 'L1', '②⑤全栈 vs 基线'), ('X1', 'L1', '②裸(无缓存) vs 基线'),
         ('L125', 'X1', '⑤缓存贡献'), ('X2', 'L125', 'trim代价(关-开)'),
         ('L225', 'L125', 'jp贡献(②⑤上)'), ('L2', 'L1', 'jp贡献(khop上)'),
         ('L1w', 'L1', '①wmetis(khop上)'), ('L125w', 'L125', '①wmetis(②⑤上)')]
for a, b, lab in PAIRS:
    d = stats[a]['mean'] - stats[b]['mean']
    # 同 seed 同 bw 的逐对差
    per = []
    for s in seeds:
        for g in ('', 'g'):
            ra = data[s].get(f'{a}{g}_s{s}'); rb = data[s].get(f'{b}{g}_s{s}')
            if ra and rb and 'error' not in ra and 'error' not in rb:
                per.append((ra['max_acc'] - rb['max_acc']) * 100)
    perstr = '/'.join(f'{x:+.1f}' for x in per)
    noise = max(stats[a]['sd'], stats[b]['sd']) * 100
    verdict = '在噪声带内' if abs(d) * 100 < 2 * noise else '超出噪声带'
    print(f"- {lab}: {a}−{b} = **{d*100:+.1f}pp**（逐对 {perstr} pp；两配置σ≈{noise:.1f}pp → {verdict}）")

print('\n===== time-to-τ（每样本内插，s；— = 10ep 内不可达）=====')
print('| 配置 | τ=0.45 | τ=0.50 | τ=0.55 | τ=0.60 |')
print('|------|--------|--------|--------|--------|')
for b in BASE:
    cells = []
    for tau in (0.45, 0.50, 0.55, 0.60):
        vals = [ttt(r['a_points'], tau) for _, r in stats[b]['rs']]
        got = [v for v in vals if v is not None]
        if not got:
            cells.append('—')
        elif len(got) == len(vals):
            cells.append(f'{min(got):.0f}–{max(got):.0f}')
        else:
            cells.append(f'{min(got):.0f}–{max(got):.0f} ({len(got)}/{len(vals)})')
    print(f"| {b} {LABEL[b]} | " + ' | '.join(cells) + ' |')

print('\n===== B 指标跨 seed 稳定性 =====')
for b in BASE:
    mbs = [r['warm_MB_per_ep'] for _, r in stats[b]['rs'] if r['warm_MB_per_ep'] is not None]
    if mbs:
        print(f"- {b}: 暖MB/ep 样本 {['%.1f' % m for m in mbs]}（极差 {max(mbs)-min(mbs):.2f}MB）")
