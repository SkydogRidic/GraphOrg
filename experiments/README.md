# experiments/ —— 归档的实验代码

> **这里的代码不参与主线流程，不保证能跑，也不跟随主线维护。**
> 主线只保留三条链路：`scripts/local_single.py`（方式一）、
> `scripts/local_dist.py` + `trainers/dist_ddp.py`（方式二 DDP 基线）、
> `scripts/local_dist.py --trainer trainers/dist_jpgnn.py`（方式二·模型迁移）。
> 归档原因：多为上游 LeapGNN 仓库遗留的消融/对照变体，或已被主线文件取代的旧副本。

## trainers/ —— 训练入口变体（上游遗留消融实验）

| 文件 | 内容 |
|------|------|
| `dgl_single.py` | 上游单机训练入口，已被 `scripts/local_single.py`（自包含版）取代 |
| `dgl_default_avoid_oom.py` | DDP 基线的省内存版 |
| `dgl_default_debug.py` | DDP 基线的调试版 |
| `dgl_default_localshuffle.py` | DDP 基线 + 本地 shuffle |
| `dgl_default_partialremotegather.py` | 远端节点只聚合部分特征的对照版 |
| `dgl_get_nf.py` | 缓存节点获取实验 |
| `dgl_jpgnn_trans_avoid_oom.py` | JP-GNN 省内存版 |
| `dgl_jpgnn_trans_balance.py` | JP-GNN 负载均衡版 |
| `dgl_jpgnn_trans_lessjp.py` | JP-GNN 减少跳跃机器数 |
| `dgl_jpgnn_trans_lessjp_avoid_error.py` | lessjp + 容错修复 |
| `dgl_jpgnn_trans_multiplenfs.py` | JP-GNN 合并子树并去重 |
| `dgl_jpgnn_trans_multiplenfs_avoid_oom.py` | 上一项的省内存版 |
| `dgl_jpgnn_trans_random_lessjp.py` | 随机化 lessjp 对照 |
| `dgl_neutronstar_statistic.py` | NeutronStar 统计对照 |
| `dgl_p3_avoid_oom.py` | P3 缓存省内存版 |
| `dgl_trans_naive.py` | 朴素模型迁移（通信微基准） |
| `dgl_trans_naive_stop.py` | 朴素迁移 + 早停 |
| `load.py` | 负载测试客户端 |
| `get_cached_nodes.py` | 缓存节点获取实验 |

如需复活某个变体：把它移回仓库根目录或 `trainers/`，并参照 `trainers/dist_ddp.py`
补上文件头的 `sys.path` bootstrap 与 `log_dir` 修正（旧文件假设自己位于仓库根目录）。
部分文件顶部 `from model import deep` 会在未装 PyG 的环境直接报错，需改成惰性导入。

## 其它归档目录

| 目录 | 内容 |
|------|------|
| `multi/` | 上游"多 GPU"旧副本：带 `sys.path.append('..')`、顶部 import `model.deep`，均已过时且与根目录版本分叉 |
| `dissampler/` | 分布式采样器变体实验 |
| `simulate/` | 模拟/观测实验（layerwise sampling、batch size amplify、多 GPU 精度等） |
| `model_inter/` | 中间层模型变体（含一份独立的 deep/gcn_lib 实现） |
| `scripts/` | 一次性实验 shell 脚本（含上游 `test/figure*.sh` 复现脚本、`sosp/` 观测脚本） |
