"""结题批次性能图（2026-11-30）：python scripts/report_figs_factorial.py -> docs/figs/
数据硬编码自 docs/docs/results/cluster_matrix_report_2026-11-29.md（§3.1 轨迹/§4 B/§5 phase/§6 CI）
与 docs/docs/results/cluster_factorial_results_2026-11-30.md（§1 总表/§3 判据/§4 长程）。
设计遵循 dataviz skill：单轴、2px 线、堆叠留表面间隙、文本用墨色、≥2 系列带图例+直接标注、
调色板 = 默认 categorical 7 色（validate_palette.js 全 PASS）。
"""
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'docs', 'figs')
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({
    'font.family': ['WenQuanYi Micro Hei', 'DejaVu Sans'],
    'font.size': 8.5, 'axes.grid': True, 'grid.alpha': 0.25, 'grid.linewidth': 0.6,
    'axes.linewidth': 0.8, 'figure.dpi': 150, 'savefig.bbox': 'tight',
    'axes.edgecolor': '#666666', 'text.color': '#1a1a1a',
    'axes.labelcolor': '#1a1a1a', 'xtick.color': '#444444', 'ytick.color': '#444444',
})
C = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2']
INK, INK2 = '#1a1a1a', '#555555'


def save(fig, name):
    fig.savefig(os.path.join(OUT, name))
    plt.close(fig)
    print('wrote', name)


# ---------------- 图 A：精度–训练墙钟曲线 ----------------
L1_T = [4.6, 8.8, 13.4, 17.6, 21.8, 26.0, 30.3, 34.5, 38.8, 43.0]
L1_A = [.3325, .4252, .4542, .4713, .4768, .4854, .4871, .4939, .4970, .4968]
L1_H = [3.5, 1.9, 1.1, 1.6, 1.7, 1.2, 1.4, 1.2, 1.2, 1.3]
L1L_T = [23.0, 45.0, 67.4, 89.6, 111.8, 134.5]
L1L_A = [.4901, .5125, .5175, .5181, .5171, .5185]
L125_T = [9.2, 16.4, 23.6, 30.9, 38.1, 45.4, 52.5, 59.7, 66.9, 74.0]
L125_A = [.3523, .5131, .5823, .6032, .6100, .6153, .6218, .6225, .6254, .6262]
L125_H = [4.9, 5.5, 2.4, 2.2, 2.1, 2.3, 2.3, 2.4, 2.5, 2.4]
X1_T = [11.6, 22.1, 32.6, 43.2, 53.8, 64.3, 74.9, 85.5, 96.0, 106.5]
X1_A = [.3549, .5125, .5805, .6021, .6116, .6184, .6245, .6255, .6300, .6306]
LC_T = [38.2, 75.3, 112.0, 148.2, 184.2, 220.3]
LC_A = [.5973, .6131, .6163, .6192, .6204, .6226]

fig, ax = plt.subplots(figsize=(6.6, 3.6))
ax.fill_between(L1_T, np.array(L1_A) - np.array(L1_H) / 100, np.array(L1_A) + np.array(L1_H) / 100,
                color=C[0], alpha=0.13, lw=0)
ax.fill_between(L125_T, np.array(L125_A) - np.array(L125_H) / 100, np.array(L125_A) + np.array(L125_H) / 100,
                color=C[1], alpha=0.13, lw=0)
ax.plot(L1_T + L1L_T[2:], L1_A + L1L_A[2:], '-o', color=C[0], lw=1.8, ms=3.6, label='L1 经典基线（10ep+30ep 长程）')
ax.plot(L125_T, L125_A, '-o', color=C[1], lw=1.8, ms=3.6, label='L125 微图+缓存')
ax.plot(LC_T, LC_A, '-s', color=C[2], lw=1.8, ms=3.6, label='L125c 全栈（30ep 长程）')
ax.plot(X1_T, X1_A, '--', color=C[3], lw=1.3, label='L12 微图无缓存')
for tau, note in [(0.50, 'τ=0.50'), (0.55, 'τ=0.55'), (0.60, 'τ=0.60')]:
    ax.axhline(tau, color=INK2, lw=0.7, ls=(0, (4, 3)))
    ax.text(232, tau, note, va='center', fontsize=7.5, color=INK2)
ax.text(46, 0.492, 'L1', fontsize=8.5, color=INK, weight='bold')
ax.text(76, 0.622, 'L125', fontsize=8.5, color=INK, weight='bold')
ax.text(222, 0.615, 'L125c', fontsize=8.5, color=INK, weight='bold')
ax.set_xlim(0, 230); ax.set_ylim(0.30, 0.68)
ax.set_xlabel('累计训练墙钟 T (s，不含 eval)')
ax.set_ylabel('测试精度（中立全图评估）')
ax.set_title('主指标 A：精度–墙钟曲线（n=6 均值，带=±半极差）', fontsize=9.5, loc='left')
ax.legend(frameon=False, fontsize=7.8, loc='lower right')
save(fig, 'fig_acc_wall.pdf')

# ---------------- 图 B：暖稳态流量 + 1G 兑现（两面板，单轴） ----------------
names = ['L125c', 'L125', 'L225', 'L12', 'L1', 'L1w', 'L0']
mb = [0, 0, 0, 111.2, 152.4, 164.1, 235.5]
fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.9), gridspec_kw={'width_ratios': [1.25, 1]})
ax = axes[0]
bars = ax.bar(range(len(names)), mb, color=[C[2] if m == 0 else C[0] for m in mb],
              width=0.62, edgecolor='white', lw=1.0)
for i, (b, m) in enumerate(zip(bars, mb)):
    if m == 0:
        ax.plot([i - 0.31, i + 0.31], [0, 0], color=C[2], lw=3.0, solid_capstyle='butt')
    ax.text(b.get_x() + b.get_width() / 2, m + 6, f'{m:.0f}', ha='center', fontsize=7.5, color=INK)
ax.set_xticks(range(len(names))); ax.set_xticklabels(names, fontsize=8)
ax.set_ylabel('暖稳态远程流量 (MB/ep)')
ax.set_ylim(0, 265)
ax.set_title('(a) 主指标 B：暖稳态字节/epoch', fontsize=9, loc='left')
ax = axes[1]
px = [0, 111.2, 152.4, 164.1, 235.5]
py = [1, 5, 10, 10, 12]
pl = ['带缓存组 (+0~2s)', 'X1 无缓存 (+4~6s)', None, 'khop 族 (+9~11s)', 'L0 DDP (+11~13s)']
ax.plot(px, py, '-o', color=C[1], lw=1.8, ms=5, mfc='white', mew=1.6)
for x, yy, t in zip(px, py, pl):
    if t:
        ax.annotate(t, (x, yy), textcoords='offset points', xytext=(5, 7), fontsize=7, color=INK)
ax.set_xlabel('暖稳态字节 (MB/ep)')
ax.set_ylabel('1G 限带宽墙钟惩罚 (s)')
ax.set_title('(b) 兑现：流量→带宽敏感度单调', fontsize=9, loc='left')
ax.set_xlim(-12, 258); ax.set_ylim(0, 14)
save(fig, 'fig_bytes_1g.pdf')

# ---------------- 图 C：消融森林图（三面板共享行） ----------------
rows = ['② 微图：L12−L1', '⑤ 缓存：L125−L12', "①′ cmetis：L1c−L1", "①′ cmetis：L12c−L12",
        "①′ cmetis：L125c−L125", 'trim 关−开：X2−L125', 'jp 环：L2−L1', 'jp 环(栈)：L225−L125',
        '旧① wmetis：L1w−L1', '旧① wmetis：L125w−L125']
dacc = [13.3, -0.5, -0.8, -0.5, -0.8, 1.0, -0.7, -1.0, -0.5, -0.8]
ci = [(12.1, 14.4), (-2.1, 1.1), (-2.6, 1.0), (-2.0, 1.0), (-2.8, 1.2), (-0.4, 2.4),
      (-2.0, 0.6), (-2.9, 0.9), (-1.4, 0.4), (-3.3, 1.7)]
dwall = [63.5, -32.5, 0.4, -6.8, 0.1, 23.7, 0.9, 0.6, 0.5, 4.6]
dmb = [-41.2, -111.2, -20.6, -111.2, 0.0, 0.0, 0.1, 0.0, 11.7, 0.0]
y = np.arange(len(rows))[::-1]
fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.4), gridspec_kw={'width_ratios': [1.5, 1, 1]})
ax = axes[0]
for yi, d, (lo, hi) in zip(y, dacc, ci):
    ax.plot([lo, hi], [yi, yi], color=INK2, lw=1.4, solid_capstyle='round')
    ax.plot(d, yi, 'o', color=C[0] if d > 0 else C[1], ms=5, mec='white', mew=1.0)
ax.axvline(0, color=INK, lw=0.9)
ax.set_yticks(y); ax.set_yticklabels(rows, fontsize=7.4)
ax.set_xlabel('Δ 精度 (pp，95% CI)')
ax.set_title('(a) 质量', fontsize=9, loc='left')
ax = axes[1]
ax.barh(y, dwall, color=[C[0] if v < 0 else C[1] for v in dwall], height=0.6, edgecolor='white', lw=1.0)
ax.axvline(0, color=INK, lw=0.9)
ax.set_xlim(-48, 88)
for yi, v in zip(y, dwall):
    if v < 0 and abs(v) >= 10:
        ax.text(v + 2, yi, f'{v:+.1f}', va='center', ha='left', fontsize=7, color='white', weight='bold')
    elif v < 0:
        ax.text(v - 1.5, yi, f'{v:+.1f}', va='center', ha='right', fontsize=7, color=INK)
    else:
        ax.text(v + 2, yi, f'{v:+.1f}', va='center', ha='left', fontsize=7, color=INK)
ax.set_xlabel('Δ train 墙钟 (s/10ep)')
ax.set_title('(b) 墙钟（负=更快）', fontsize=9, loc='left')
ax.set_yticks(y); ax.set_yticklabels([])
ax = axes[2]
ax.barh(y, dmb, color=[C[6] if v < 0 else C[1] for v in dmb], height=0.6, edgecolor='white', lw=1.0)
ax.axvline(0, color=INK, lw=0.9)
ax.set_xlim(-138, 32)
for yi, v in zip(y, dmb):
    if v < 0:
        ax.text(v + 4, yi, f'{v:+.0f}', va='center', ha='left', fontsize=7, color='white', weight='bold')
    elif v > 0:
        ax.text(v + 4, yi, f'{v:+.0f}', va='center', ha='left', fontsize=7, color=INK)
    else:
        ax.text(4, yi, '0', va='center', ha='left', fontsize=7, color=INK)
ax.set_xlabel('Δ 暖流量 (MB/ep)')
ax.set_title('(c) 通信（负=更省）', fontsize=9, loc='left')
ax.set_yticks(y); ax.set_yticklabels([])
fig.subplots_adjust(wspace=0.08)
save(fig, 'fig_ablation_forest.pdf')

# ---------------- 图 D：墙钟分段堆叠 ----------------
cfgs = ['L1 基线', 'L2 +迁移环', 'L12 微图无缓存', 'X2 关trim', 'L125 微图+缓存', 'L125w +旧①']
segs = ['build', 'fetch', 'fwd', 'sync', 'bwd', 'step', 'eval']
data = np.array([
    [0.00, 1.87, 1.00, 0.39, 0.56, 0.40, 2.04],
    [0.00, 1.87, 1.01, 0.41, 0.55, 0.46, 2.04],
    [2.85, 2.41, 0.22, 4.18, 0.59, 0.29, 0.01],
    [2.19, 0.94, 0.20, 5.32, 0.63, 0.29, 0.01],
    [2.73, 0.96, 0.17, 2.50, 0.55, 0.28, 0.01],
    [2.17, 0.94, 0.17, 3.53, 0.58, 0.28, 0.01],
])
fig, ax = plt.subplots(figsize=(6.6, 3.0))
bottom = np.zeros(len(cfgs))
for j, seg in enumerate(segs):
    ax.bar(range(len(cfgs)), data[:, j], bottom=bottom, color=C[j], width=0.6,
           edgecolor='white', lw=1.2, label=seg)
    bottom += data[:, j]
for i, tot in enumerate(bottom):
    ax.text(i, tot + 0.25, f'{tot:.1f}', ha='center', fontsize=8, color=INK, weight='bold')
ax.set_xticks(range(len(cfgs))); ax.set_xticklabels(cfgs, fontsize=7.6)
ax.set_ylabel('暖 epoch 墙钟 (s/ep)')
ax.set_title('墙钟分段分解（暖 epoch 均值；堆叠顺序=执行顺序）', fontsize=9.5, loc='left')
ax.legend(frameon=False, fontsize=7.4, ncol=7, loc='upper center', bbox_to_anchor=(0.5, 1.16))
ax.set_ylim(0, 13)
save(fig, 'fig_phase_stack.pdf')
print('all factorial figs done')
