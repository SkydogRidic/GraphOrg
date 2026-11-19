# LeapGNN 单 GPU 复现测试 —— 原理详解

> 本文档是 [README-Chinese.md](README-Chinese.md) 的**原理补充**。README-Chinese 讲"怎么跑"，本文讲"为什么这样跑、每一步背后的机制、项目的代码结构，以及核心评估指标的含义"。
>
> 目标读者：想理解 LeapGNN 分布式 GNN 训练代码运行机理、并在一张 RTX 4060 上复现其核心评估指标的人。

---

## 目录

1. [论文在解决什么问题](#1-论文在解决什么问题)
2. [系统总体架构](#2-系统总体架构)
3. [项目代码结构](#3-项目代码结构)
4. [一次训练 step 的完整数据流](#4-一次训练-step-的完整数据流)
5. [特征获取：本地缓存 vs 远端 PeerServerGet](#5-特征获取本地缓存-vs-远端-peerserverget)
6. [单机模拟分布式的三个架构性障碍](#6-单机模拟分布式的三个架构性障碍)
7. [核心评估指标的含义](#7-核心评估指标的含义)
8. [复现结果](#8-复现结果)
9. [模型迁移（论文核心创新）复现](#9-模型迁移论文核心创新复现)
10. [复现步骤速查](#10-复现步骤速查)
11. [关键代码位置索引](#11-关键代码位置索引)

---

## 1. 论文在解决什么问题

**LeapGNN: Accelerating Distributed GNN Training Leveraging Feature-Centric Model Migration**（FAST'25）针对的是**分布式 GNN 训练里"特征获取"这一主要瓶颈**。

在分布式 GNN 训练中：

- 图被 METIS 等算法切成 N 个分区，N 台机器各持有一个分区的拓扑与节点特征。
- 每台机器（worker）负责训练自己分区内的节点，用 **mini-batch 邻居采样（NeighborSampler）** 构造若干层的子图（NodeFlow）。
- 采样得到的邻域会**跨分区**：一个 worker 的一批 seed 节点，其多跳邻居可能落在其它机器的分区里，于是必须**向别的机器拉取这些节点的特征**。

关键观察是：**特征数据的体量远大于模型梯度与标签**（ogbn-arxiv 每个节点 128 维 float32，一层子图动辄数万节点）。因此"跨机拉特征"成为吞吐瓶颈。

LeapGNN 的核心思想是**特征为中心（feature-centric）**：

- 每台机器**在本地缓存自己分区的全部特征**（一次性读入内存）。
- 训练时，本地命中（local hit）直接读本地缓存；只有**未命中（miss）**的、落在别的分区上的节点，才走**远端 PeerServerGet** 拉取。
- 论文进一步提出"模型迁移"：当数据局部性差时，把**轻量的模型**搬到特征所在的位置计算，而不是搬运**重量的特征**。

因此论文的核心评估指标就是围绕"特征获取"展开的：**miss rate（本地未命中率）**、**local/remote 特征获取耗时**、以及**端到端训练精度**。本文档复现的正是这三个指标。

---

## 2. 系统总体架构

每个"节点"（一台机器）上同时跑两类进程：

```
┌────────────────────────────  节点 k  ────────────────────────────┐
│                                                                  │
│  ┌─────────────────────────────────────────────────────────┐    │
│  │  Go 缓存服务器  dist/server  (绑定 12.12.12.k:18113)      │    │
│  │   - 缓存本分区 (partition k) 的全部节点特征                │    │
│  │   - 维护 Nid2Pid 映射 (节点 -> 分区号)                     │    │
│  │   - 本地命中 -> 直接返回；未命中 -> PeerServerGet 拉远端   │    │
│  └─────────────────────────────────────────────────────────┘    │
│                    ▲ gRPC（unary + 流式）                          │
│                    │ /dev/shm 共享内存分块传输                     │
│  ┌─────────────────────────────────────────────────────────┐    │
│  │  PyTorch 训练进程  dgl_default.py (rank k)                │    │
│  │   - NeighborSampler 采样子图                               │    │
│  │   - DistCacheClient.fetch_data 拉取每层特征                │    │
│  │   - GNN 前向/反向，torch.distributed DDP 同步梯度          │    │
│  └─────────────────────────────────────────────────────────┘    │
│                                                                  │
└──────────────────────────────────────────────────────────────────┘
        ▲                                        ▲
        │ 各 worker 之间 DDP (GLOO) 梯度 all-reduce │ 各 server 之间 gRPC 互拉特征
```

- **Go 服务器**（`dist/server`，源码在 `dist/` 下）用 gRPC 对外服务。它负责缓存、按需跨机取特征、并做统计（miss rate、local/remote 耗时）。
- **Python 客户端**（`dgl_default.py` + `storage/storage_dist.py`）是训练主体，用 `torch.distributed`（GLOO 后端）做 DDP 梯度同步，通过 gRPC 向本地 Go server 请求特征。
- **缓存类型**：本项目跑的是 `static` 缓存（`-cachetype static`），即启动时一次性把本分区特征全部读入内存；另有 `p3` 缓存（特征按维度切分存储，`dist/services/p3_cache.go`）。

### 数据集与图分区

- 数据集 `ogbn_arxiv0`：**169343 节点，128 维特征，40 类**；划分 110072 train / 16934 val / 42337 test。
- 文件：`adj.npz`（邻接）、`feat.npy`（特征）、`labels.npy`（标签）、`train/val/test.npy`（0/1 掩码）。
- METIS 分区在 `dist/repgnn_data/ogbn_arxiv0/dist_True/4_metis/` 下，`0.npy`~`3.npy` 分别存每个分区的节点 id。客户端据此构造 **Nid2pid**（节点 id → 分区号）数组，server 据此知道自己该缓存哪些节点、哪些节点要问谁。

---

## 3. 项目代码结构

整个项目分**两层**：Go 写的分布式特征缓存服务端（`dist/`）与 Python 写的训练客户端（仓库根目录 + `storage/`/`model/`/`rpc_client/`）。训练时两者通过 gRPC 通信。

```
LeapGNN-Advanced/
├── dist/                     # ★ Go 缓存服务器（方式二的服务端）
│   ├── server.go             #   入口：解析参数、启动服务、写 server_done.txt 标志
│   ├── common/               #   参数解析(cmdparser.go)、配置(configmodel.go)、节点IP(nodeip.go)
│   ├── rpc/                  #   gRPC 服务实现(distcache_rpc_imple.go) + 共享内存写(distcache_rpc.go)
│   ├── services/             #   缓存实现：static_cache.go(整块静态) / p3_cache.go(按维度切分)
│   ├── peerclient/           #   peerclient.go：各 server 间的 gRPC 客户端(PeerServerGet)
│   ├── conf/                 #   yaml 配置
│   └── repgnn_data/          #   数据集 + METIS 分区(dist_True/N_metis/)
│
├── dgl_default.py            # ★ 训练主入口（方式二：DDP + gRPC 取特征）
├── dgl_single.py             #   单机训练入口（方式一：本地直读 npy）
├── dgl_p3.py                 #   P3 缓存变体入口
├── dgl_jpgnn_trans*.py       #   JP-GNN（特征/模型迁移）变体入口
├── dgl_*_avoid_oom.py        #   各变体的省内存版本
│
├── storage/                  # Python 客户端"取特征"抽象层
│   ├── storage_dist.py       #   DistCacheClient：gRPC 从 Go server 取特征（方式二核心）
│   ├── storage_local.py      #   LocalCacheClient：直接读 npy（方式一）
│   └── storage_naive.py      #   朴素实现
│
├── rpc_client/               # gRPC 协议定义 + 生成的 Python stub
│   ├── distcache.proto       #   服务/消息定义
│   └── distcache_pb2{,_grpc}.py
│
├── model/                    # GNN 模型定义
│   ├── gcn.py / gat.py / graphsage.py
│   ├── gcn_p3.py / gat_p3.py / graphsage_p3.py   # P3 缓存变体
│   ├── deep/                 #   DeeperGCN / GAT 变体
│   └── dgl_gat_nodeflow/
│
├── prepartition/             # 图分区预处理（metis.py 生成 N 路分区）
├── scripts/
│   ├── local_dist.py         #   ★ 方式二启动器（起 N server + N client）
│   ├── local_single.py       #   ★ 方式一启动器
│   ├── add_aliases.sh        #   幂等添加 12.12.12.1~N 别名
│   └── *.sh                  #   各种实验/复现脚本
│
├── utils/                    # 日志分析、绘图、计时等工具
├── common/                   # Python 通用（log.py）
├── dissampler/               # 分布式采样变体实验
└── simulate/                 # 各种模拟/观测实验
```

**两条运行链路的对应关系**：

| 链路 | 启动器 | 训练入口 | 取特征 | 服务端 |
|------|--------|----------|--------|--------|
| 方式一（单机简化） | `scripts/local_single.py` | `dgl_single.py` | `storage/storage_local.py`（直读 npy） | 无 |
| 方式二（模拟分布式） | `scripts/local_dist.py` | `dgl_default.py` | `storage/storage_dist.py`（gRPC） | `dist/server` |
| 方式二·模型迁移 | `scripts/local_dist.py --trainer dgl_jpgnn_trans.py` | `dgl_jpgnn_trans.py` | `storage/storage_dist.py`（gRPC，仅中间层） | `dist/server` |

核心数据流（方式二）：`dgl_default.py` 采样 → `storage_dist.py::DistCacheClient.fetch_data` 发起 gRPC → `dist/rpc/distcache_rpc_imple.go` 分发 → `dist/services/static_cache.go`（本地命中 / 远端 `PeerServerGet`）→ 特征送回客户端填入 `nodeflow._node_frames` → 模型前向。

---

## 4. 一次训练 step 的完整数据流

以 GCN、采样 `2-2`、batch_size 512 为例，一个 step 的执行顺序（对应 `dgl_default.py` 训练循环）：

1. **采样**：`NeighborSampler(fg, batch_size, num_hops=3, seed_nodes=train_lnid, ...)` 产出一个 `NodeFlow`。`num_hops = len(sampling)+1 = 3`，即 NodeFlow 有 4 层（layer 0 是最远邻居，layer -1 是 seed 输出层）。
2. **取特征**：`cache_client.fetch_data(nf)` 遍历 NodeFlow 的每一层，把该层所有节点的原始图 id（`nodeflow._node_mapping` 里存的是**全局图节点 id**）收集成 `tnid`，向 Go server 请求这些节点的特征，填回 `nodeflow._node_frames[i]`。
3. **前向**：`model(nf)` —— GCN 的 `block_compute(i)` 把 layer i 的特征经 `copy_src → mean → NodeUpdate` 传播到 layer i+1，最终在 layer -1（seed 层）得到 logits。
4. **损失与反向**：`CrossEntropyLoss(pred, labels)`，`loss.backward()`。
5. **DDP 梯度同步**：`torch.distributed.barrier()` + DDP 自动 all-reduce 各 rank 的梯度，保证 4 个 worker 的模型参数一致（复现中验证：4 个 rank 的权重 L2 范数逐 epoch 完全相等）。

### NodeFlow 层语义（DGL 0.4.1 约定）

- `layer_parent_nid(-1)` 返回 seed（输出）节点；`block_compute(i)` 让数据从 layer i 流向 layer i+1。
- layer 0 = 输入（最远邻层），layer -1 = seed/输出。
- GCN 模型 `model/gcn.py::GCNSampling`：`n_layers = len(sampling)`，`self.layers` 有 `n_layers+1` 个 `NodeUpdate` 层，`num_hops = len(sampling)+1`。

---

## 5. 特征获取：本地缓存 vs 远端 PeerServerGet

客户端发起一次 `get_stream_features_by_client` 请求后，Go server 的处理逻辑（`dist/rpc/distcache_rpc_imple.go` → `dist/services/static_cache.go::FastGet`）：

1. **按分区归类**：把请求的节点列表按 `Nid2Pid` 分成"属于本分区"和"属于各远端分区"。
2. **本地命中**：属于本分区的节点，直接从内存缓存 `static_cache.cache[nid]` 拷出来。
3. **远端未命中**：属于分区 j 的节点，用 `PeerServerGet` 通过 gRPC 向 `Ip_slice[j]` 对应的 peer server 发起 `get_features_by_peer_server` 请求，拿到对方缓存里的特征，拷回正确位置。
4. **返回**：把所有特征按请求顺序拼成一段字节流，分块写进 `/dev/shm/repgnn_shm_<ip>_<ckid>`，客户端 `mmap` 读走。

这就是"**本地缓存 + 按需远端拉取**"的特征获取机制，也是 miss rate 与 local/remote 耗时这两个指标的来源：

- **try_num**：本 worker 发给本地 server 的特征请求总数。
- **miss_num**：其中落在远端分区、需要 PeerServerGet 的节点数。
- **miss rate = miss_num / try_num**。
- **local_feats_gather_time**：从本地缓存读特征累计耗时。
- **remote_feats_gather_time**：从 peer 拉特征累计耗时。

对于 4 路 METIS 分区，每个 worker 本地只缓存约 1/4 的节点，因此采样邻域里约 **3/4 的节点在远端**，miss rate 理论接近 75%（实测 73%~76%）。

---

## 6. 单机模拟分布式的三个架构性障碍

原始代码假设"每台机器一个独立 IP、每机一个进程、Go server 扫描网卡自识别 IP"。把这些代码搬到**单机**上直接跑会撞上三个障碍，逐一解决后 `scripts/local_dist.py` 才跑通：

### 障碍 1：Go server 无法自识别"我是哪个节点"

原始 `GetCurrentNodeIP` 扫描网卡，取第一个以 `12.` 开头的 IPv4 作为本机 IP。但单机上 4 个别名 IP（12.12.12.1~4）都挂在同一张网卡 eth0 上，扫描结果对 4 个进程完全一样，无法区分各自是哪个节点。

**解决**：新增 `-nodeip` 参数（`dist/common/nodeip.go`），显式指定本节点 IP；`scripts/local_dist.py` 启动 server 时传 `-nodeip 12.12.12.k`。同时绕过原 SSH 编排层（`servers_start.py/clients_start.py`），直接把 N 个 server + N 个 client 作为本地子进程启动。

> 补充：这些别名 IP 用 `ip addr add` 叠加到 eth0，但 **WSL2 重启后会丢失**，需重新添加（`sudo bash scripts/add_aliases.sh --nodes 4`，幂等）。否则 server `bind` 失败，报 `bind: cannot assign requested address`，最终 client 超时打印 `servers did not become ready in time`——详见第 10 节。

### 障碍 2：训练进程 rank 收敛 / DDP 初始化

原始多机用 `torch.multiprocessing.spawn` + SSH 分发。单机直接 spawn 会遇到 rank/地址解析问题。

**解决**：`scripts/local_dist.py` 直接以 `--rank k --world-size N --dist-url tcp://12.12.12.1:23451` 启动 N 个 `dgl_default.py` 子进程，`GLOO_SOCKET_IFNAME=eth0` 指定走别名网卡，`CUDA_VISIBLE_DEVICES=0` 让 4 个进程共享同一张卡。

### 障碍 3：/dev/shm 文件名跨节点碰撞

流式特征传输用 `/dev/shm/repgnn_shm{cnt}` 作为分块文件名。单机上 4 个 server 同时写，`cnt` 各自从 0 递增，会互相覆盖同名文件，导致读到别人的特征甚至 `FileNotFoundError`。

**解决**：文件名加节点前缀 `repgnn_shm_<ip>_<ckid>`（server 侧 `dist/rpc/distcache_rpc.go` 的 `shmFilenameBase()`，client 侧 `storage/storage_dist.py` 的 `self.shm_base`），每个 server 写自己的命名空间。

---

## 7. 核心评估指标的含义

| 指标 | 含义 | 论文意义 |
|------|------|---------|
| **miss rate** | 本地未命中率 = miss_num/try_num，即请求里需要跨机拉特征的节点占比 | 越低说明缓存/分区局部性越好；LeapGNN 通过特征缓存+模型迁移压低它 |
| **local_feats_gather_time** | 从本地缓存读特征累计耗时 | 本地读极快（内存拷贝），是"命中"的收益 |
| **remote_feats_gather_time** | 从 peer server 拉特征累计耗时 | 通信瓶颈所在；local 与 remote 的差距量化了特征获取的开销 |
| **test accuracy** | 测试集分类精度 | 端到端正确性，证明系统真正在"学习" |

---

## 8. 复现结果

> **结论先行**：在这台 **16GB 的 WSL2 虚拟机**上，只有 **`--nodes 2`** 能稳定跑完；`--nodes 4` 会因进程数翻倍 + 全程开启的 profiler 把内存逼近 16GB 上限，在接近末尾时把虚拟机打爆、导致 VSCode 与 WSL 断联（详见 8.1 节）。因此**推荐的复现配置是 2 节点**，数据如下。

**配置**：2 节点模拟分布式，GCN，`bs=512`，采样 `2-2`，`hidden=16`，10 epoch，`--eval`。运行 `scripts/local_dist.py --nodes 2 --eval --epoch 10`。

**训练时间**（本次补录，此前缺失）：
```
单 epoch          ~3.5 s    （每 rank 每 epoch 108 个 batch，55036 个训练节点）
10 epoch 纯训练    ~35 s
总 wall time      ~84 s     （≈ 5 s 启动/建连 + 35 s 训练 + 44 s profiler 收尾）
```

**miss rate**（2 路 METIS，每个 worker 缓存约一半节点，故远端占比约 50%，各 epoch 稳定）：
```
rank0 0.5022   rank1 0.4983     （≈ 50%）
```

**特征获取耗时**（10 epoch 累计）：
```
local  ~0.67 s   （≈ 0.067 s/epoch）
remote ~5.5 s    （≈ 0.55 s/epoch，约为 local 的 8 倍）
```

**test accuracy**（逐 epoch 上升后小幅波动收敛，Max 51.55%）：
```
42.5% → 47.0% → 49.2% → 50.1% → 50.6% → 50.8% → 51.3% → 51.6% → 51.5% → 50.9%
```

> **关于精度绝对值**：本次用 `hidden=16`（小模型）是为了在 8GB 单卡上快速验证。论文里 GCN 用 `hidden=256`，ogbn-arxiv 精度约 71%。小 hidden 容量有限，收敛到 ~50% 属合理水平；**关键是精度随训练单调上升并收敛**，证明训练链路正确。

### 8.1 训练时间里的 "profiler 收尾" 是什么

`dgl_default.py` 用 `torch.autograd.profiler.profile(enabled=(args.gpu == 0), use_cuda=True)` **全程**包裹训练；又因为 `ngpus_per_node` 被硬编码为 1（`dgl_default.py` 末尾），4 个/2 个进程的 `args.gpu` 全是 0，所以 profiler 在**每个进程都开启**。它只在未开 `--eval` 时才打印算子耗时表，对复现**无用**，却在 `with prof` 退出时做 CUDA 事件聚合 + `synchronize`：2 节点耗时 ~44 s；4 节点正是这段收尾把内存打爆导致失联。若要更快，把该行的 `enabled=` 改成 `False` 即可。

<details>
<summary>附：4 节点参考数据（需先扩大 WSL2 内存）</summary>

| 指标 | 2 节点 | 4 节点 |
|------|--------|--------|
| miss rate | ~50% | ~74~76% |
| local gather（10 ep 累计） | ~0.67 s | ~0.27~0.29 s |
| remote gather（10 ep 累计） | ~5.6 s | ~7.19~7.34 s |
| test accuracy | 51.6% | 50.6% |

> 4 节点 miss rate 更高（~75%）是因为每个 worker 只缓存约 1/4 节点；但 4 节点在 16GB WSL2 上会 OOM 失联，需先在 Windows 的 `C:\Users\<you>\.wslconfig` 里写 `[wsl2] memory=24GB swap=8GB` 扩大内存（`wsl --shutdown` 重启生效），或直接改用 2 节点。
</details>

---

## 9. 模型迁移（论文核心创新）复现

第 8 节的 DDP 基线（`dgl_default.py`）是"常规分布式 GNN"：每个 worker 随机切分训练节点，采样邻域里约一半（2 节点）落在远端，必须跨机拉特征（miss ~50%）。论文的核心创新是**模型迁移**，对应入口 `dgl_jpgnn_trans.py`——把"搬特征"换成"搬模型"。

### 9.1 机制：从"搬特征"到"搬模型"

JP-GNN（模型迁移）改变了三件事：

1. **seed 层只训练本地分区**：每个 worker 只对 `nid2pid[batch] == cache_partidx`（本分区）的 seed 节点训练，因此 seed 层特征 100% 本地命中，彻底省掉"seed 层跨机拉特征"。
2. **模型环式迁移代替特征搬运**：每个 batch 结束时不再做 DDP 梯度 all-reduce，而是 `send_recv(model)` 把**轻量的模型权重**在 worker 之间按环传输（`torch.distributed.send/recv`：奇数 rank 先 send 后 recv，偶数 rank 先 recv 后 send）。模型"跑到"特征所在的分区去计算，而不是把重的特征搬回模型这边。
3. **按 world_size 同步一次**：`(sub_iter + 1) % world_size == 0` 时做 `optimizer.step()`，否则 `send_recv(model)` 把模型传给下一个 worker；配 `NeighborSamplerWithDiffBatchSz`（自定义的 DGL 0.4.1 C++ 采样器，支持变长 batch）。

效果：远端特征请求从"每层都跨机"降为"**仅中间层跨机**"（METIS 无法完全消除跨分区边）。关键代码在 `dgl_jpgnn_trans.py` 的 `send_recv()` 与训练循环。

### 9.2 复现结果与对比

**配置**：2 节点，GCN，`bs=512`，采样 `2-2`，`hidden=16`，10 epoch，`--eval`。运行 `python scripts/local_dist.py --nodes 2 --eval --epoch 10 --trainer dgl_jpgnn_trans.py`。

| 指标 | DDP 基线 `dgl_default.py` | JP-GNN 模型迁移 `dgl_jpgnn_trans.py` |
|------|---------------------------|---------------------------------------|
| **miss rate** | 50.2% | **22.5%**（累计，稳定边际 ~23%） |
| local gather（10 ep 累计） | ~0.67 s | ~0.99 s |
| remote gather（10 ep 累计） | ~5.6 s | **~4.65 s** |
| test accuracy（Max） | 51.6% | 48.9%（3 次 48.9%~51.6%） |
| 10 epoch 纯训练 | ~35 s | ~36.5 s |
| 总 wall time | ~84 s（含 44 s profiler 收尾） | ~41 s（profiler 已关） |

**结论**：miss rate 降低一半以上（50.2% → 22.5%），remote gather 同步下降（5.6s → 4.65s）；精度与训练时长则与 DDP 基线基本持平。核心创新"模型迁移"在 **miss rate** 这一指标上得到复现。

> **三点说明**：
> - **miss rate 是累计值**：日志里的 `miss_num/try_num` 用的是 server 端**不重置的累计计数器**，所以逐 epoch 从首 epoch 的 ~11% 爬到 ~22.5%。按增量算的**边际 miss rate** 从 epoch 1 起稳定在 ~23.4%。
> - **精度无显著差异**：代码未固定随机种子，DDP 基线 Max acc 51.6%，JP-GNN 3 次完整运行的 Max acc 分别是 51.6% / 49.3% / 48.9%，二者都在 ~48~52% 内波动——模型迁移**不改变精度**，只降低跨机特征请求。
> - **训练时长不变、remote 只降 ~17%**：单机上"远端取特征"走的是本地 gRPC 回环，没有真实跨机网络延迟可省，所以 miss rate 减半**不会**换来端到端墙钟加速（纯训练 35s vs 36.5s 基本持平；JP-GNN 总 wall 41s 更短，仅仅是因为关了 profiler，与模型迁移无关）。这正印证了 README-Chinese 第 5 节的结论：**单机只能验证功能正确性（miss rate 降了），不能评估性能/扩展性（真实多机下的加速在单机上体现不出来）**。

### 9.3 复现中修复的两个问题（避免 WSL 崩溃）

1. **`model.deep` 惰性导入**：`dgl_jpgnn_trans.py` 原本在文件顶部 `from model import gat, gcn, graphsage, deep`，而 `deep` 依赖未安装的 `torch_geometric/torch_scatter`，直接报 `ModuleNotFoundError: No module named 'torch_scatter'`。改成与 `dgl_default.py` 相同的惰性导入：顶部只 `from model import gat, gcn, graphsage`，仅在 deepergcn/film 分支内 `from model import deep`。

2. **关闭 profiler 避免 OOM（WSL 崩溃根因）**：与 8.1 节同源的问题——`torch.autograd.profiler.profile(enabled=(gpuid == 0), use_cuda=True, with_stack=True)` 全程包裹 10 个 epoch，`with prof` 退出时做 CUDA 事件聚合 + synchronize，把 16GB WSL2 内存打爆。首次跑 JP-GNN 时**训练其实已完整跑完 10 个 epoch**（日志里 epoch 9 的 accuracy 已打出），却在 profiler 收尾阶段被内核 OOM killer 杀掉（exit 137 / SIGKILL），连带 WSL 断联。修复：`enabled=False`，并对 `prof.key_averages()` 加 `if prof is not None` 守卫（`enabled=False` 时 `profile()` 返回 `None`）。修复后干净跑完、退出码 0，WSL 不再崩溃。

---

## 10. 复现步骤速查

```bash
conda activate repgnn
cd /root/LeapGNN-Advanced

# 方式一：单机简化（无需 Go server，最快验证正确性）
python scripts/local_single.py -d ./dist/repgnn_data/ogbn_arxiv0 -bs 256 -s 2-2 -ep 1 -hd 16 -mn gcn

# 方式二前置：给 eth0 加上 12.12.12.1~N 别名 IP（Go server 各绑一个）
#   ⚠️ WSL2 每次重启后别名会丢失，跑方式二前必须先重新执行（幂等，可反复跑）
#   ⚠️ 16GB WSL2 建议 --nodes 2；--nodes 4 会在接近末尾时内存不足导致失联（见第 8 节）
sudo bash scripts/add_aliases.sh --nodes 2

# 方式二：模拟分布式（Go server + 多进程 DDP，跑完整数据流）
python scripts/local_dist.py --nodes 2 --eval --epoch 10

# 方式二·模型迁移（论文核心创新，--trainer 指向 dgl_jpgnn_trans.py）
python scripts/local_dist.py --nodes 2 --eval --epoch 10 --trainer dgl_jpgnn_trans.py
```

方式二的关键日志：`logs/default_gcn_ogbn_arxiv0_trainer2_bs512_sl2-2_ep10_hd16_localFalse.log`；模型迁移日志：`logs/jpgnn_trans_gcn_ogbn_arxiv0_trainer2_bs512_sl2-2_ep10_hd16.log`。

> **为什么方式二前必须加别名**：`scripts/local_dist.py` 给每个 Go server 传 `-nodeip 12.12.12.k`，server 会 `bind 12.12.12.k:18113` 监听。如果 eth0 上没有这些别名地址，server 启动时报 `listen tcp 12.12.12.1:18113: bind: cannot assign requested address`，随后 client 的 `wait_for_servers` 超时，最终打印 `ERROR: servers did not become ready in time`。这**不是代码 bug**，而是 WSL2 里 `ip addr add` 的地址不持久化：每次重启（或 `wsl --shutdown`）后都要重跑 `sudo bash scripts/add_aliases.sh`。脚本默认自动探测默认路由网卡（通常 eth0），可用 `--iface` 覆盖。

---

## 11. 关键代码位置索引

| 模块 | 文件 | 作用 |
|------|------|------|
| 启动器 | `scripts/local_dist.py` | 起 N 个 Go server + N 个 client 子进程 |
| 启动器（方式一） | `scripts/local_single.py` | 单机单进程，`LocalCacheClient` 直接读 npy |
| 别名脚本 | `scripts/add_aliases.sh` | 幂等添加 12.12.12.1~N 别名（WSL2 重启后需重跑） |
| 训练主循环 | `dgl_default.py` | 采样、取特征、前向/反向、DDP、eval |
| 模型迁移训练 | `dgl_jpgnn_trans.py` | JP-GNN：`send_recv` 环式传模型而非特征，seed 层只训本分区 |
| 客户端取特征 | `storage/storage_dist.py` | `DistCacheClient`：`fetch_data`/`get_stream_feats_from_server_v2`/`get_feats_from_server` |
| 客户端本地缓存 | `storage/storage_local.py` | 方式一用，直接读 npy |
| Go server 主函数 | `dist/server.go` | 入口、参数解析 |
| Go 节点自识别 | `dist/common/nodeip.go` | `-nodeip` 显式指定本节点 IP |
| Go RPC 入口 | `dist/rpc/distcache_rpc_imple.go` | 各 `get_features_*` 操作分发 |
| Go 写共享内存 | `dist/rpc/distcache_rpc.go` | `writeShmFiles`（tmp + 原子 rename 写共享内存） |
| Go 静态缓存 | `dist/services/static_cache.go` | `Get`/`FastGet`/`PeerServerGet`、miss 统计 |
| Go P3 缓存 | `dist/services/p3_cache.go` | 特征按维度切分的另一种缓存 |

---

## 附：本文与 README-Chinese.md 的关系

- 环境配置、数据集生成、DGL/Go 编译步骤 → 见 [README-Chinese.md](README-Chinese.md)。
- 单机模拟 vs 多机部署的性能差异结论（**单机只能验证功能正确性，不能评估性能/扩展性**）→ 见 README-Chinese.md 第 5 节，结论不变。
- 本文新增的价值：**项目代码结构梳理** + miss rate / local vs remote gather time / accuracy 三项指标的实测值与含义。
