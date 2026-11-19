# LeapGNN 单机运行指南 (Chinese)

> 本项目是 **LeapGNN: Accelerating Distributed GNN Training Leveraging Feature-Centric Model Migration** (FAST'25) 的工件仓库。  
> 本文档指导你在 **单台机器、RTX 4060 8GB GPU** 上快速跑起来，理解代码运行流程。

---

## 目录

1. [环境配置](#1-环境配置)
2. [数据集准备](#2-数据集准备)
3. [运行方式一：简化单机模式（推荐）](#3-运行方式一简化单机模式推荐)
4. [运行方式二：模拟分布式模式（高级）](#4-运行方式二模拟分布式模式高级)
5. [单机模拟 vs 多机部署的区别](#5-单机模拟-vs-多机部署的区别)
6. [常见问题](#6-常见问题)

---

## 1. 环境配置

### 1.1 Conda 环境

```bash
conda create -n repgnn python=3.9 -y
conda activate repgnn
```

### 1.2 安装 Python 依赖

```bash
pip install torch torchvision
pip install psutil tqdm pymetis grpcio grpcio-tools ogb h5py numpy==1.23.4 netifaces PyYAML asyncio gputil GitPython openpyxl protobuf==3.20.3
```

**已知问题：** 如果遇到 `metadata-generation-failed` 报错，尝试降级 setuptools：
```bash
pip install setuptools==50.3.2
```

### 1.3 编译 DGL（关键步骤）

本项目基于 **DGL 0.4.1** 修改了底层 C++ 源码（添加了 `NeighborSamplerWithDiffBatchSz`），**必须从源码编译**。

```bash
# 初始化和更新 DGL 子模块
git submodule init
git submodule update
cd 3rdparties/dgl
git submodule init
git submodule update

# 编译 DGL（CUDA 版本）
rm -rf build && mkdir build && cd build
cmake -DUSE_CUDA=ON ..
make -j4
cd ../python && python setup.py install

# 回到项目根目录
cd ../../..
```

> **注意：** 如果 gcc 版本过高导致 cmake 报错，添加 `-DCMAKE_CXX_COMPILER=/usr/bin/gcc-4.8` 参数。  
> **注意：** 你的 `nvcc --version` 需要与 PyTorch 的 CUDA 版本兼容。本项目原用 CUDA 11.7，如果你的环境不同可能需要对应调整包版本。

**验证 DGL 安装成功：**
```bash
python -c "import dgl; print(dgl.__version__)"
# 应输出类似 0.4.1 的版本号，不报错
```

### 1.4 安装 Go 语言环境（仅模拟分布式模式需要）

```bash
# 如果不需要模拟分布式模式，可以跳过此步
wget https://go.dev/dl/go1.19.3.linux-amd64.tar.gz
sudo bash -c "rm -rf /usr/local/go && tar -C /usr/local -xzf go1.19.3.linux-amd64.tar.gz"
export PATH=/usr/local/go/bin:$PATH

# 配置 Go 模块
go env -w GO111MODULE=on
go env -w GOPROXY=https://goproxy.cn,direct  # 国内可选

# 安装 gRPC 工具
go install google.golang.org/protobuf/cmd/protoc-gen-go@v1.28
go install google.golang.org/grpc/cmd/protoc-gen-go-grpc@v1.2
```

---

## 2. 数据集准备

### 2.1 下载预处理好的数据（推荐，约 60GB）

从 [Zenodo](https://zenodo.org/records/14557307) 下载预处理好的数据集，解压到 `./dist/repgnn_data/` 目录。

### 2.2 自己生成 ogbn_arxiv 小数据集

如果你想快速生成一个可用于测试的小数据集（ogbn-arxiv，约 17 万节点）：

```bash
# 1. 修改 data/pre.sh 中的 SETPATH 和 NAME
cd data
# 修改 pre.sh：SETPATH="../dist/repgnn_data"  NAME="ogbn-arxiv"  LEN=0
chmod u+x pre.sh
./pre.sh
cd ..
```

这会生成 `dist/repgnn_data/ogbn_arxiv0/` 目录，包含 `adj.npz`、`feat.npy`、`labels.npy`、`train.npy`、`val.npy`、`test.npy` 等文件。

---

## 3. 运行方式一：简化单机模式（推荐）

这种方式**不需要启动 Go 缓存服务器**，使用 `LocalCacheClient` 直接从本地的 `.npy` 文件加载特征，适合单机学习和调试。

### 3.1 运行命令

项目已提供简化脚本 `scripts/local_single.py`，保守默认值适配 8GB 显存：

```bash
# 激活环境
conda activate repgnn

# 最小测试（大约 1-2 分钟）
python scripts/local_single.py \
    -d ./dist/repgnn_data/ogbn_arxiv0 \
    -bs 256 \
    -s 2-2 \
    -ep 1 \
    -hd 16 \
    -mn gcn

# 稍大一点的测试（GAT 模型 + 评估，约 5-10 分钟）
python scripts/local_single.py \
    -d ./dist/repgnn_data/ogbn_arxiv0 \
    -bs 1024 \
    -s 5-5 \
    -ep 3 \
    -hd 64 \
    -mn gat \
    --eval
```

### 3.2 参数说明

| 参数 | 说明 | 建议值（8GB显存） |
|------|------|------------------|
| `-d / --dataset` | 数据集路径（必需） | `./dist/repgnn_data/ogbn_arxiv0` |
| `-bs / --batch-size` | 每批种子节点数 | **256 ~ 1024**（越大越耗显存） |
| `-s / --sampling` | 采样扇出，如 "2-2" 表示两层各采2个邻居 | **2-2** 或 **3-3** |
| `-ep / --epoch` | 训练轮数 | 1~3（测试用，3 足够看趋势） |
| `-hd / --hidden-size` | 隐藏层维度 | **16 ~ 64**（越大越耗显存） |
| `-mn / --model-name` | 模型: gcn / gat / graphsage | gcn 最省，gat 略贵 |
| `--eval` | 启用测试集评估（选加） | 不加更快 |

### 3.3 显存安全参考

不同配置在 RTX 4060 8GB 上的大致显存占用：

| batch_size | sampling | hidden_size | 模型 | 显存占用 | 建议 |
|:----------:|:--------:|:-----------:|:----:|:--------:|:----:|
| 256 | 2-2 | 16 | GCN | ~1.5 GB | ✅ 安全 |
| 1024 | 3-3 | 64 | GAT | ~3 GB | ✅ 安全 |
| 2048 | 5-5 | 128 | GAT | ~5 GB | ⚠️ 注意 |
| 4096 | 10-10 | 256 | GAT | ~8+ GB | ❌ 可能 OOM |

---

## 4. 运行方式二：模拟分布式模式（高级）

如果你想体验完整的分布式流程（Go 缓存服务器 + 多进程训练），可以通过 **IP 别名** 的方式在单机上模拟 4 个节点。

### 4.1 原理

原项目每台机器有一个独立 IP，Go 服务器自动探测自己 IP 来确定负责哪个图分区。在单机上通过给同一网卡绑定多个 IP，让每个"节点"看起来不同。

### 4.2 设置 IP 别名

```bash
# 方式 A（推荐）：用仓库自带脚本一键添加（自动探测网卡，幂等可反复跑）
sudo bash scripts/add_aliases.sh --nodes 4

# 方式 B：手动逐条添加（先 ip addr show 查看网卡名，通常是 eth0 或 ens33）
sudo ip addr add 12.12.12.1/24 dev eth0
sudo ip addr add 12.12.12.2/24 dev eth0
sudo ip addr add 12.12.12.3/24 dev eth0
sudo ip addr add 12.12.12.4/24 dev eth0
```

> ⚠️ **WSL2 注意**：`ip addr add` 添加的别名地址**不持久化**，WSL2 每次重启（或 `wsl --shutdown`）后都会丢失。若重启后再跑方式二，报 `bind: cannot assign requested address` / `servers did not become ready in time`，只需重新执行上面的脚本或命令即可。

### 4.3 修改配置

编辑 `auto_test/test_config.yaml`，将 `cluster_servers` 改为你刚添加的 IP：

```yaml
cluster_servers:
  - "12.12.12.1"
  - "12.12.12.2"
  - "12.12.12.3"
  - "12.12.12.4"
batch_size: 1024          # 调小避免 OOM
sampling: "2-2"
n_epochs: 1                # 测试用 1 轮
hidden_size: 16
dataset: "ogbn_arxiv0"
```

> **重要：** 需要确保 4 个 Go 服务器不会端口冲突。默认 4 个进程都用 `grpc_port: 18113` 会失败。  
> 需要修改 `servers_start.py` 为不同节点分配不同端口，或者只启动 1 个 Go 服务器 + 1 个训练进程。

### 4.4 运行

```bash
# 确保本机 SSH 免密登录自己
ssh-copy-id 12.12.12.1  # 对每个 IP 都做一次
# 或修改 test_config.yaml 中的 ssh_pswd

cd auto_test
python script_auto_server_client.py --name hello
```

---

## 5. 单机模拟 vs 多机部署的区别

### 核心差异表

| 维度 | 单机简化模式 (方式一) | 单机模拟分布式 (方式二) | 真实多机部署 |
|------|:--------------------:|:---------------------:|:----------:|
| **特征获取** | 本地内存直接读取 (无网络) | 本地 gRPC + IPC 共享内存 | 远程 gRPC (真实网络) |
| **梯度同步** | 无 (单进程) | `torch.distributed` 走 localhost TCP | `torch.distributed` 走真实网络 |
| **图分区** | 不分，访问全图 | METIS 分区，每进程只加载自己分片 | METIS 分区，每机一个分片 |
| **GPU 共享** | 独享 GPU | 多进程争抢同一张 GPU | 每张 GPU 专用 |
| **Graph 拓扑** | 全图在内存中 | 全图在内存中 | 全图在内存中 |
| **Go 缓存服务器** | 不需要 | 需要（4 个同一台机器） | 需要（每台一个） |

### 对测试结果的影响

**功能正确性（Loss 收敛、准确率）：**
- ✅ **单机简化模式**：结果应该和分布式基本一致。因为特征获取和梯度同步只是速度快慢的问题，不影响数值计算路径。
- ✅ **单机模拟分布式**：同样道理，虽然通信走 localhost，但 DDP 的梯度聚合逻辑不变，训练结果理论相同。
- ⚠️ 唯一的细微差异：`np.random` 的 shuffle 顺序在单进程和多进程时可能不同，导致每次运行的数据划分有差异。但多次运行均值应收敛到同一水平。

**性能指标（训练时间、吞吐）：**
- ❌ **完全不具有参考价值**。原因如下：

| 指标 | 单机 vs 多机 | 原因 |
|-----|:-----------:|:----|
| **每轮训练时间** | 单机快得多 | 没有真实网络延迟（gRPC/DDP 走 localhost） |
| **通信开销占比** | 被低估 | localhost 带宽远大于实际 10Gbps 网络 |
| **显存/内存峰值** | 单机更高 | 多进程共享 GPU/内存，竞争资源 |
| **扩展性（scalability）** | 无法评估 | 4 个进程共享一张卡，不能代表 4 张独立卡 |

### 总结

> - **如果你想验证功能正确性（代码能跑、Loss 下降、准确率正常）** → 单机简化模式完全够用
> - **如果你想验证论文中的性能数据（加速比、通信开销、扩展性）** → 必须用真实多机集群，并且配置正确的网络带宽
> - **你不能用单机结果推断多机性能**，反之亦然

---

## 6. 常见问题

### Q1: `ModuleNotFoundError: No module named 'xxx'`

确保当前在 `repgnn` 环境，并且从项目根目录执行：
```bash
conda activate repgnn
cd /path/to/LeapGNN-Advanced
```

### Q2: DGL 编译报错

常见原因：
- gcc 版本过高 → 加 `-DCMAKE_CXX_COMPILER=/usr/bin/gcc-4.8`
- CUDA 版本不匹配 → 确认 `nvcc --version` 与 PyTorch 中 `torch.version.cuda` 一致
- 缺少 CMake → `apt install cmake`

### Q3: `CUDA error: out of memory`

降低以下参数：
- `--batch-size`（建议 256 ~ 1024）
- `--hidden-size`（建议 16 ~ 64）
- `--sampling` 扇出（建议 2-2 或 3-3）

### Q4: 进程被杀 / 无响应

如果出现程序意外中断，在重新运行前删除日志文件：
```bash
rm -f logs/*.log
```

如果运行了 Go 缓存服务器还需要清理：
```bash
cd auto_test
python servers_kill.py
python clients_kill.py
```

### Q5: `RuntimeError: address already in use`

Go 服务器端口冲突。在用方式二模拟多节点时，需要为不同的"节点"分配不同的 gRPC 端口，或先 `servers_kill.py` 清理旧进程。

---

## 参考文献

- **论文：** *LeapGNN: Accelerating Distributed GNN Training Leveraging Feature-Centric Model Migration* (FAST'25)
- **原项目仓库：** [https://github.com/ISCS-ZJU/LeapGNN-AE](https://github.com/ISCS-ZJU/LeapGNN-AE)
- **联系作者：** weijianchen@zju.edu.cn
