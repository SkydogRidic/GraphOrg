# LeapGNN 复现进展报告

> 日期：2026-08-31
> 论文：LeapGNN — Accelerating Distributed GNN Training Leveraging Feature-Centric Model Migration（FAST'25）
> 复现环境：单机单卡 RTX 4060（8GB），WSL2（16GB 虚拟内存上限）

---

## 一、摘要

当前复现已完成**功能正确性验证**与**论文核心创新（模型迁移）的机制复现**，三条运行链路全部跑通，核心评估指标（miss rate）已按论文预期方向复现（50% → 22.5%）。

尚未完成的是论文的**性能/扩展性结论**（端到端墙钟加速）与**论文级精度**（~71%），这两点在单卡回环网络下**物理上无法体现**，需要真实多机环境，属于下一步工作。

---

## 二、复现目标与完成标准

| 目标 | 标准 | 状态 |
|------|------|------|
| 方式一（单机简化训练） | 跑通 | ✅ 完成 |
| 方式二（单机模拟分布式 DDP） | 跑通，指标可测 | ✅ 完成 |
| **模型迁移（JP-GNN，论文核心创新）** | **跑通且 miss rate 显著下降** | ✅ 完成 |
| 正确性 | 精度随训练上升收敛、loss 正常 | ✅ 完成 |
| 论文精度（~71%） | 非硬性要求（hidden=16 小模型） | ⏸ 单卡受显存限制，待多机 |
| 性能/扩展性加速 | 需真实多机 | ⏸ 待多机 |

---

## 三、复现环境

- 硬件：单张 RTX 4060（8GB 显存），WSL2 虚拟机（16GB 内存上限）
- 软件：torch 2.4.1+cu124、DGL 0.4.1、Go 1.19.3、Python 3.9（conda 环境 `repgnn`）
- 单机模拟分布式方式：给 eth0 叠加多个别名 IP（12.12.12.1~N），起 N 个 Go 缓存服务器 + N 个训练进程，通过 `torch.distributed`（GLOO）+ gRPC 跑真实分布式代码路径
- 启动器：`scripts/local_dist.py`（已扩展 `--trainer` 参数，可切换 `dgl_default.py` / `dgl_jpgnn_trans.py` 等入口）

---

## 四、已完成的工作（进展）

### 4.1 三条运行链路全部跑通

| 链路 | 启动命令 | 说明 |
|------|---------|------|
| 方式一（单机） | `scripts/local_single.py` | 直读 npy，无 Go server，最快验证正确性 |
| 方式二（模拟分布式 DDP） | `scripts/local_dist.py --nodes 2` | DDP 基线，miss ~50% |
| 模型迁移（JP-GNN） | `scripts/local_dist.py --nodes 2 --trainer dgl_jpgnn_trans.py` | 论文核心创新，miss ~22.5% |

### 4.2 修复的问题（关键贡献）

**三个正确性 bug（否则系统在"假学习"）**：
1. 共享内存写竞态（`writeShmFiles` 先零填充再拷贝，客户端会读到全零）→ 改为写 `.tmp` 后原子 rename。
2. 特征置换（`get_stream_feats_from_server_v2` 按分区重排 nids，客户端却按原序写回，loss 卡在 ~3.0）→ 改非流式 `get_feats_from_server`。
3. `server_done.txt` 多 server 竞态（TOCTOU 导致偶发起动即退）→ 幂等 `os.Remove`。

**三个模型迁移跑通所需修复**：
1. `model.deep` 惰性导入（避免拉未安装的 `torch_scatter`）。
2. 关闭 profiler（`enabled=False`）——这是首次 JP-GNN 训练完成后 WSL 崩溃的根因。
3. 给 `prof.key_averages()` 加 `None` 守卫。

### 4.3 核心指标复现结果（2 节点，GCN，bs512，采样 2-2，hidden=16，10 epoch，--eval）

| 指标 | DDP 基线 | JP-GNN 模型迁移 | 论文预期方向 |
|------|---------|----------------|-------------|
| **miss rate** | 50.2% | **22.5%**（减半） | ↓ 大幅降低 ✅ |
| local gather（10ep 累计） | ~0.67 s | ~0.99 s | — |
| remote gather（10ep 累计） | ~5.6 s | **~4.65 s** | ↓ 降低 ✅ |
| test accuracy（Max） | 51.6% | 48.9%（3 次 48.9~51.6%） | 不损失 ✅ |
| 10 epoch 纯训练 | ~35 s | ~36.5 s | 单机无加速 ⚠️ |
| 总 wall time | ~84 s（含 44s profiler） | ~41 s（profiler 已关） | — |

**结论**：miss rate 减半、remote gather 下降、精度不损失——模型迁移的核心机制在单卡上得到复现。`run_client_idx` 对照 `auto_test/test_config.yaml`，本次复现覆盖了 `dgl_default.py`（0）与 `dgl_jpgnn_trans.py`（1）两个最关键的入口。

### 4.4 文档产出

- `README-Chinese.md`：环境配置与运行方式。
- `README_单GPU复现测试.md`：原理详解（架构、代码结构、指标含义、bug 根因、模型迁移对比）。
- `report.md`：本报告。

---

## 五、当前进展的边界（单卡做不到的部分）

1. **端到端性能/扩展性加速**：单机上"远端取特征"走的是本地 gRPC 回环，没有真实跨机网络延迟，所以 miss rate 减半**不会**带来墙钟加速（纯训练 35s vs 36.5s 基本持平）。论文的加速结论需要真实多机网络才能复现。
2. **论文精度 ~71%**：论文用 `hidden=256` 大模型，受 8GB 显存限制本次只能用 `hidden=16`，收敛到 ~50% 属合理水平，不影响"系统在真正学习"的验证。

---

## 六、下一步：完整复现怎么办

"完整复现" = 复现论文的**性能/扩展性结论 + 论文级精度**，需要真实多机环境。

### 6.1 硬件与部署

- **前置条件**：≥2 台带 GPU、真实网络互通的机器（论文实验通常 2/4/8 节点）。
- **部署方式**：回到原始多机编排（仓库已内置，见 `scripts/test.sh`、`scripts/exp2.sh`）。核心是每台机器各自：
  1. 起本地 Go 缓存服务器（绑本机 IP，`-nodeip <本机IP>`）；
  2. 起训练进程，指定 `--rank <本机rank> --world-size N --dist-url tcp://<rank0_ip>:<port> --grpc-port <本机IP>:<port>`；
  3. 设置 `GLOO_SOCKET_IFNAME=<本机网卡名>`（各机网卡名不同，如 `eno3`/`ens5f0`）。
- 单机复现时的别名 IP + `local_dist.py` 只需换成"真实 IP + 多机各跑一段命令"即可，代码主体无需改动。

### 6.2 数据与配置对齐（对齐论文）

| 项 | 当前（单卡验证） | 完整复现目标 |
|----|----------------|-------------|
| 数据集 | ogbn_arxiv0（169343 节点） | ogbn-products（~240 万节点，论文主规模数据集，需下载）、ogbn-arxiv、Reddit |
| hidden | 16（受 8GB 显存） | 256（论文） |
| 超参 | lr=0.01, dr=0.2 | 按论文（如 products 用 lr=3e-2, dr=0.5, fanout 10-10，见 `scripts/test.sh`） |
| 节点数 | 2 | 2/4/8 扫规模 |

### 6.3 完整实验矩阵

仓库已内置全部变体入口（`auto_test/test_config.yaml` 列出 16 个），完整复现需至少覆盖：

| 入口 | 含义 | 作用 |
|------|------|------|
| `dgl_default.py` | DDP 基线 | 对照组 |
| `dgl_jpgnn_trans.py` | 模型迁移（核心） | ✅ 已复现，多机下验证加速 |
| `dgl_jpgnn_trans_multiplenfs.py` | 合并子树 + 去重（`--nodedup`） | 进一步降 miss |
| `dgl_jpgnn_trans_lessjp.py` | 减少"跳跃"机器数 | 关键优化变体 |
| `dgl_p3.py` | 特征按维度切分缓存（P3） | 另一种缓存策略 |
| `dgl_trans_naive.py` | 朴素迁移（通信微基准） | 消融对照 |

### 6.4 验收标准

完整复现达成判据（对应论文核心主张）：
1. **miss rate 显著下降**：JP-GNN（及其 lessjp/multiplenfs 变体）较 DDP 大幅降低——单卡已复现方向，多机下确认数值。
2. **端到端训练加速**：多机真实网络下，模型迁移的每 epoch 训练时间较 DDP 明显缩短——**这是单卡无法完成、多机才能验收的关键项**。
3. **精度不损失**：迁移变体精度与 DDP 基线相当（论文报告的水平）。
4. **可扩展性**：随节点数 N 增大，加速趋势符合论文曲线。

### 6.5 建议的实施顺序

1. 申请/搭建 2~4 台 GPU 机器（真实网络）；
2. 先按 `scripts/exp2.sh` 在两台机器上跑通 `dgl_default.py` + `dgl_jpgnn_trans.py`（ogbn-arxiv，hidden=256），核对 miss rate 与精度；
3. 下载 ogbn-products，跑完整变体矩阵（default / jpgnn_trans / multiplenfs / lessjp / p3）；
4. 扫节点数 N=2/4/8，记录每 epoch 训练时间与 miss rate，绘制加速曲线；
5. 与论文表格/图对比，形成完整复现结论。

---

## 七、风险与备注

- 多机部署需统一各机的代码版本、数据集、METIS 分区（分区文件需一致，否则 `Nid2Pid` 对不上）。
- 各机网卡名、IP 需在 `GLOO_SOCKET_IFNAME` 和 `--grpc-port`/`--dist-url` 中正确对应，否则 DDP 建连或 gRPC 拉特征会失败。
- 单卡复现成果已全部留档（`README_单GPU复现测试.md` 第 9 节记录了模型迁移机制与对比），多机复现可在此文档基础上补充性能曲线。
