"""静态社区微图模块（项目创新点二）：有约束 Louvain 聚类 + 微图采样器。

与基线 k-hop 动态采样（NeighborSampler）互为可替换模块，
由训练入口 src/trainers/dist_exp.py 的 --micrograph {khop,louvain} 选择。
"""
