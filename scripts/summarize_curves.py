#!/usr/bin/env python3
"""arxiv 三 seed 聚合：每配置 6 样本的平均 A 轨迹（逐 epoch：均值累计训练墙钟, 均值 acc ± 半极差）
与暖 epoch phase 段聚合均值。用法: python3 scripts/summarize_curves.py [42 43 44]"""
import json, sys, statistics as st

seeds = sys.argv[1:] or ['42', '43', '44']
data = {}
for s in seeds:
    with open(f'artifacts/analysis/seed{s}_metrics.json') as f:
        data[s] = json.load(f)

BASE = [('L0', '朴素DDP*'), ('L1', 'khop基线'), ('L2', 'khop+jp'), ('L125', 'L1+②⑤'),
        ('L225', 'L2+②⑤+jp'), ('X1', '②无缓存'), ('X2', '②⑤关trim'),
        ('L1w', 'khop+①'), ('L125w', '②⑤+①')]
PHASES = ['build', 'fetch', 'fwd', 'sync', 'bwd', 'step', 'eval', 'total']

def runs(b):
    out = []
    for s in seeds:
        for g in ('', 'g'):
            r = data[s].get(f'{b}{g}_s{s}')
            if r and 'error' not in r:
                out.append(r)
    return out

print('=== 平均 A 轨迹（n=6；每 epoch: 累计训练墙钟s | acc均值±半极差pp）===')
print('* L0 为含 eval 时间戳口径\n')
for b, lab in BASE:
    rs = runs(b)
    print(f'--- {b} ({lab}) n={len(rs)}')
    n_ep = min(len(r['a_points']) for r in rs)
    for e in range(n_ep):
        ts = [r['a_points'][e][0] for r in rs]
        accs = [r['a_points'][e][1] for r in rs]
        print(f'  ep{e}: T={st.mean(ts):6.1f}s [{min(ts):.1f},{max(ts):.1f}]  '
              f'acc={st.mean(accs):.4f} ±{(max(accs)-min(accs))/2*100:.1f}pp')

print('\n=== 暖 epoch phase 段聚合均值（s/ep，6 样本）===')
print('| 配置 | ' + ' | '.join(PHASES) + ' |')
print('|------|' + '------|' * len(PHASES))
for b, lab in BASE:
    rs = [r for r in runs(b) if r.get('phase_warm')]
    if not rs:
        print(f'| {b} {lab} | ' + '— | ' * len(PHASES))
        continue
    cells = []
    for p in PHASES:
        vals = [r['phase_warm'][p] for r in rs if p in r['phase_warm']]
        cells.append(f'{st.mean(vals):.2f}' if vals else '—')
    print(f'| {b} {lab} | ' + ' | '.join(cells) + ' |')
