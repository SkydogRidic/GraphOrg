"""中期报告插图生成脚本：python scripts/report_figs.py（产出 docs/figs/*.pdf）
数据硬编码自 docs/docs/reports/leapgnn_reproduction_report.md（集群 E1-E10）与本地验证运行（2026-11-23）。
"""
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'docs', 'figs')
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({'font.size': 9, 'axes.grid': True, 'grid.alpha': 0.3,
                     'figure.dpi': 150, 'savefig.bbox': 'tight'})
C_BASE, C_JP, C_W, C_L = '#4C72B0', '#DD8452', '#55A868', '#C44E52'


def save(fig, name):
    fig.savefig(os.path.join(OUT, name))
    plt.close(fig)
    print('wrote', name)


# ---------- 图1：分布式 GNN 训练与特征获取示意（2026-11-30 重设计：统一外框锚点/加宽间隙/中文标签） ----------
plt.rcParams['font.family'] = ['WenQuanYi Micro Hei', 'DejaVu Sans']
fig, ax = plt.subplots(figsize=(6.6, 3.4))
ax.set_xlim(0, 10); ax.set_ylim(0, 5.2); ax.axis('off'); ax.grid(False)

X0, X1, W = 0.5, 5.9, 3.6          # 外框：0.5-4.1 与 5.9-9.5，间隙 4.1-5.9（1.8 宽）
BY0, BY1 = 0.7, 4.3                # 外框纵向
TR0, TR1 = 0.9, 2.1                # trainer 内框
CA0, CA1 = 2.7, 3.9                # cache 内框（层间间隙 2.1-2.7 = 0.6）


def node_box(x, title):
    ax.add_patch(FancyBboxPatch((x, BY0), W, BY1 - BY0, boxstyle='round,pad=0.06',
                                fc='#EEF3FA', ec='#4C72B0', lw=1.2))
    ax.add_patch(Rectangle((x + 0.25, CA0), W - 0.5, CA1 - CA0, fc='#DCE6F5', ec='#4C72B0'))
    ax.text(x + W / 2, (CA0 + CA1) / 2, '缓存服务器\n（本分区特征）', ha='center', va='center', fontsize=8)
    ax.add_patch(Rectangle((x + 0.25, TR0), W - 0.5, TR1 - TR0, fc='#FDEBD8', ec='#DD8452'))
    ax.text(x + W / 2, (TR0 + TR1) / 2, '训练进程\n（采样 + 前向/反向）', ha='center', va='center', fontsize=8)
    ax.text(x + W / 2, 4.55, title, ha='center', va='center', fontsize=9.5, weight='bold')


node_box(X0, '节点 0（分区 0）')
node_box(X1, '节点 1（分区 1）')
# 层间：本地命中（间隙 2.1-2.7 内，标签在间隙右侧、框内空白处）
ax.add_patch(FancyArrowPatch((2.0, TR1), (2.0, CA0), arrowstyle='-|>', mutation_scale=12,
                             color='#55A868', lw=1.6))
ax.text(2.2, (TR1 + CA0) / 2, '本地命中', color='#2E7D32', fontsize=8, va='center')
# 跨机：cache 层双向 = miss 拉取（锚点=两外框边 4.1 / 5.9）
ax.add_patch(FancyArrowPatch((X0 + W, 3.3), (X1, 3.3), arrowstyle='<|-|>', mutation_scale=12,
                             color='#C44E52', lw=1.6))
ax.text((X0 + W + X1) / 2, 3.55, '跨机拉取（miss）', color='#C44E52', fontsize=8,
        ha='center', va='bottom')
# 跨机：trainer 层双向虚线 = 梯度同步/模型迁移（两行标签防溢出间隙）
ax.add_patch(FancyArrowPatch((X0 + W, 1.5), (X1, 1.5), arrowstyle='<|-|>', mutation_scale=12,
                             color='#4C72B0', lw=1.2, linestyle='--'))
ax.text((X0 + W + X1) / 2, 1.25, '梯度同步 /\n模型迁移', color='#4C72B0', fontsize=8,
        ha='center', va='top')
ax.text(5.0, 0.25, '图被 METIS 划分为分区；各节点缓存本分区特征，未命中经缓存服务器互联向 peer 拉取',
        ha='center', va='center', fontsize=7.5, style='italic')
save(fig, 'fig_arch.pdf')

# ---------- 图2：划分质量（创新点一离线指标） ----------
fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.5))
for ax, (name, base, wm) in zip(axes, [
        ('edge cut (#cut edges)', 161733, 139795),
        ('ECC-weighted cut', 36748.9, 30564.5)]):
    b = ax.bar(['METIS', 'w-METIS (ours)'], [base, wm], color=[C_BASE, C_W])
    ax.set_title(name, fontsize=9)
    ax.bar_label(b, fmt='%.0f', fontsize=7.5)
    ax.set_ylim(0, base * 1.2)
axes[1].text(0.5, 0.92, '-16.8%', transform=axes[1].transAxes, ha='center', color='#2E7D32', fontsize=9, weight='bold')
axes[0].text(0.5, 0.92, '-13.6%', transform=axes[0].transAxes, ha='center', color='#2E7D32', fontsize=9, weight='bold')
save(fig, 'fig_partition_quality.pdf')

# ---------- 图3：集群 miss rate（主张 A/B） ----------
fig, ax = plt.subplots(figsize=(4.6, 2.6))
labels = ['4 nodes', '2 nodes']
ddp = [74.38, 50.27]
jp = [42.04, 20.30]
x = np.arange(2)
b1 = ax.bar(x - 0.2, ddp, 0.38, label='DDP baseline', color=C_BASE)
b2 = ax.bar(x + 0.2, jp, 0.38, label='JP-GNN (model migration)', color=C_JP)
ax.bar_label(b1, fmt='%.1f%%', fontsize=7.5)
ax.bar_label(b2, fmt='%.1f%%', fontsize=7.5)
ax.set_xticks(x); ax.set_xticklabels(labels)
ax.set_ylim(0, 88)
ax.set_ylabel('cumulative miss rate')
ax.set_title('Feature cache miss rate on 4x RTX3090 cloud cluster', fontsize=9)
ax.legend(fontsize=7.5)
save(fig, 'fig_cluster_miss.pdf')

# ---------- 图4：带宽敏感性 remote gather（主张 D） ----------
fig, ax = plt.subplots(figsize=(4.9, 2.7))
bw = ['~3.1 Gbps', '10 Gbps cap', '1 Gbps cap']
ddp4 = [3.864, 3.848, 6.796]
jp4 = [4.078, 4.095, 5.753]
ddp2 = [3.679, np.nan, 7.167]
jp2 = [2.634, np.nan, 3.688]
ax.plot(bw, ddp4, 'o-', color=C_BASE, label='DDP, 4 nodes')
ax.plot(bw, jp4, 's-', color=C_JP, label='JP-GNN, 4 nodes')
ax.plot(bw, ddp2, 'o--', color=C_BASE, mfc='white', label='DDP, 2 nodes')
ax.plot(bw, jp2, 's--', color=C_JP, mfc='white', label='JP-GNN, 2 nodes')
ax.set_ylabel('cumulative remote gather time (s)')
ax.set_title('Remote feature fetching vs. bandwidth cap (3 epochs)', fontsize=9)
ax.legend(fontsize=7)
save(fig, 'fig_cluster_bw.pdf')

# ---------- 图5：集群墙钟（主张 C） ----------
fig, ax = plt.subplots(figsize=(5.2, 2.6))
groups = ['4n ~3.1G', '4n 1G', '2n ~3.1G', '2n 1G']
ddp_w = [32, 36, 53, 56]
jp_w = [22, 24, 20, 22]
x = np.arange(4)
b1 = ax.bar(x - 0.2, ddp_w, 0.38, label='DDP', color=C_BASE)
b2 = ax.bar(x + 0.2, jp_w, 0.38, label='JP-GNN', color=C_JP)
ax.bar_label(b1, fmt='%ds', fontsize=7.5)
ax.bar_label(b2, fmt='%ds', fontsize=7.5)
ax.set_xticks(x); ax.set_xticklabels(groups, fontsize=8)
ax.set_ylabel('training window (s, 3 epochs)')
ax.set_title('End-to-end training wall clock on real network', fontsize=9)
ax.legend(fontsize=7.5)
save(fig, 'fig_cluster_wall.pdf')

# ---------- 图6：社区规模分布（创新点二离线统计） ----------
import sys
sys.path.insert(0, os.path.dirname(OUT))
comm = np.load(os.path.join(os.path.dirname(OUT), '..', 'dist', 'repgnn_data',
                            'ogbn_arxiv0', 'micrograph', 'louvain_r1.0_nmax512.npy'))
sizes = np.bincount(comm)
node_w = sizes[comm]
fig, ax = plt.subplots(figsize=(4.8, 2.6))
ax.hist(sizes, bins=np.logspace(0, np.log10(560), 28), color=C_L, alpha=0.85)
ax.set_xscale('log'); ax.set_yscale('log')
ax.set_xlabel('community size (nodes)')
ax.set_ylabel('# communities')
ax.axvline(512, color='k', ls=':', lw=1)
ax.text(512, ax.get_ylim()[1] * 0.5, ' $N_{max}$=512', fontsize=8)
ax.set_title(f'Constrained Louvain on ogbn-arxiv: {len(sizes)} communities, '
             f'modularity Q=0.45\nnode-weighted median size={int(np.median(node_w))}',
             fontsize=8.5)
save(fig, 'fig_community.pdf')

# ---------- 图7：k-hop 星型采样 vs 社区微图 示意 ----------
fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.7))
rng = np.random.RandomState(7)
# left: star (k-hop sampled tree)
ax = axes[0]
ax.set_xlim(-2, 2); ax.set_ylim(-2, 2); ax.axis('off'); ax.grid(False)
ax.add_patch(plt.Circle((0, 0), 0.16, fc=C_JP, ec='k'))
ax.text(0, 0, 'r', ha='center', va='center', color='w', fontsize=8)
for i in range(7):
    a = i * 2 * np.pi / 7
    x, y = 1.4 * np.cos(a), 1.4 * np.sin(a)
    ax.plot([0, x], [0, y], '-', color='#888', lw=1)
    ax.add_patch(plt.Circle((x, y), 0.12, fc='#DDD', ec='k'))
ax.set_title('k-hop sampling: star tree,\nneighbor-neighbor edges lost', fontsize=8.5)
# right: community micrograph
ax = axes[1]
ax.set_xlim(-2, 2); ax.set_ylim(-2, 2); ax.axis('off'); ax.grid(False)
pts = [(0, 0)] + [(1.1 * np.cos(i * 2 * np.pi / 6), 1.1 * np.sin(i * 2 * np.pi / 6)) for i in range(6)]
for i in range(len(pts)):
    for j in range(i + 1, len(pts)):
        if rng.rand() < 0.75:
            ax.plot([pts[i][0], pts[j][0]], [pts[i][1], pts[j][1]], '-', color=C_W, lw=1, alpha=0.8)
for k, (x, y) in enumerate(pts):
    fc = C_JP if k == 0 else '#CFE8CF'
    ax.add_patch(plt.Circle((x, y), 0.13, fc=fc, ec='k'))
ax.text(0, 0, 'r', ha='center', va='center', color='w', fontsize=8)
bx, by = 1.8, -1.6
ax.add_patch(plt.Circle((bx, by), 0.12, fc='white', ec='k', ls='--'))
ax.plot([pts[5][0], bx], [pts[5][1], by], '--', color='k', lw=0.8)
ax.text(bx - 0.05, by - 0.32, 'border node', fontsize=7, ha='center')
ax.set_title('community micrograph: full internal\nconnectivity, static & reused', fontsize=8.5)
save(fig, 'fig_micrograph.pdf')

# ---------- 图8：本地四组合早期对比 ----------
fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.5))
comb = ['khop\n+METIS', 'khop\n+wMETIS', 'louvain\n+METIS', 'louvain\n+wMETIS']
acc = [41.5, 42.9, 42.1, 50.3]
wall = [10, 10, 69, 70]
cols = [C_BASE, C_W, C_L, '#8172B3']
b = axes[0].bar(comb, acc, color=cols)
axes[0].bar_label(b, fmt='%.1f', fontsize=7.5)
axes[0].set_ylabel('test acc @ 1 epoch (%)')
axes[0].set_ylim(0, 60)
axes[0].tick_params(axis='x', labelsize=7)
b = axes[1].bar(comb, wall, color=cols)
axes[1].bar_label(b, fmt='%ds', fontsize=7.5)
axes[1].set_yscale('log')
axes[1].set_ylabel('epoch wall (s, log)')
axes[1].tick_params(axis='x', labelsize=7)
fig.suptitle('Local 2-node simulated runs, ogbn-arxiv, 1 epoch (jp=on, border=off for louvain)',
             fontsize=8.5)
save(fig, 'fig_local_combos.pdf')
print('all figures done ->', OUT)
