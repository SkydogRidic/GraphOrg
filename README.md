# LeapGNN-Advanced

**简体中文** | [English](README.en.md)

分布式 GNN 训练通信优化研究仓库。在 [LeapGNN](https://dl.acm.org/doi/10.1145/3694715.3695936)（FAST'25：特征中心通信 + JP-GNN 模型迁移）复现的基础上，研究两项面向图组织层的改进：

1. **共邻加权 METIS 图划分（wmetis）**：在划分阶段引入共邻权重，降低跨分区特征访问；
2. **有约束 Louvain 静态微图（micrograph）**：以静态社区作为训练计算单元，配合热社区特征缓存减少跨机流量。

当前已完成：单机复现、4 节点集群基线复现（E1–E10）、两项改进的实现及单机/集群实验矩阵验证。实验代码与结果归档在 `artifacts/`。

## 仓库结构

```
LeapGNN-Advanced/
├── src/                     # Python 源码
│   ├── trainers/            #   分布式训练入口
│   │   ├── dist_ddp.py      #     DDP 基线：每 worker 训本分区 seed + all-reduce 梯度
│   │   ├── dist_jpgnn.py    #     JP-GNN 模型迁移（搬模型不搬特征）
│   │   ├── dist_p3.py       #     P3 缓存变体（需 server -cachetype p3）
│   │   └── dist_exp.py      #     统一实验入口：--micrograph / --jp / -pt 等开关
│   ├── micrograph/          #   有约束 Louvain、静态社区采样、热缓存
│   ├── prepartition/        #   METIS / 共邻加权 wmetis / 权重库 / 划分工具
│   ├── storage/             #   特征读取抽象：gRPC 远端 / 本地直读 / naive
│   ├── rpc_client/          #   gRPC proto 与 Python stub
│   ├── model/               #   GCN / GAT / GraphSAGE 及 micrograph 模型
│   ├── data/                #   数据集格式化与预处理
│   ├── utils/               #   日志、计时、日志分析等工具
│   └── common/              #   通用模块
├── scripts/                 # 单机入口与实验辅助脚本
│   ├── local_single.py      #   方式一：单卡自包含训练（无 server）
│   ├── local_dist.py        #   方式二：单机模拟分布式（N 个 Go server + N 个训练进程）
│   ├── wmetis_diag.py       #   离线划分质量/跨区率诊断
│   ├── add_aliases.sh       #   添加 12.12.12.1~N 网卡别名
│   └── ...                  #   集群矩阵/汇总/绘图脚本
├── deploy/                  # 多节点编排：SSH 拉起各节点 server / client
│   ├── test_config.yaml     #   节点 IP、训练参数、入口选择
│   ├── servers_start.py     #   各节点分图并启动 Go 缓存服务器
│   ├── clients_start.py     #   各节点启动训练进程
│   └── *_kill.py            #   停止脚本
├── dist/                    # Go gRPC 缓存服务器：缓存本分区特征、PeerServerGet 互拉
├── exp_driver/              # 集群实验流水线 shell 脚本（分阶段编排）
├── experiments/             # 归档的上游/消融实验代码（不参与主线，不保证可运行）
├── artifacts/               # 运行日志、集群实验结果、参考日志与分析汇总
└── 3rdparties/              # DGL 0.4.1 源码（git submodule）与 protoc
```

## 环境要求

- **Python**：建议使用 `repgnn` conda 环境（Python 3.9）。
- **PyTorch**：`torch 2.4.1+cu124`（RTX 40 系 sm_89 需要该版本；国内可用清华 PyPI 镜像）。
- **DGL 0.4.1**：由 `3rdparties/dgl` 源码编译安装；`setup.py install` 后需手动将
  `3rdparties/dgl/build/libdgl.so` 复制到 `<site-packages>/dgl/libdgl.so`。
- **Python 依赖**：`grpcio ogb scipy psutil GPUtil pyyaml netifaces`（多节点编排另需头节点 `sshpass`）。
- **Go ≥ 1.19**：用于编译/运行 `dist/` 缓存服务器（`deploy/servers_start.py` 可 `go run`）。

## 数据准备（以 ogbn-arxiv 为例）

```bash
conda activate repgnn
python src/data/ogb_fmt.py -n ogbn-arxiv -p ./dist/repgnn_data -l 0
python src/data/preprocess.py --ppfile pp.txt --directed --gen-set \
       --dataset ./dist/repgnn_data/ogbn_arxiv0 --seed 2022
```

数据与分区文件位于 `dist/repgnn_data/`（不入 Git）。

## 快速开始

```bash
conda activate repgnn

# 方式一：单卡直训（无 server）
python scripts/local_single.py -d ./dist/repgnn_data/ogbn_arxiv0 \
       -bs 256 -s 2-2 -ep 1 -hd 16 -mn gcn --eval

# 方式二：单机模拟分布式（先添加网卡别名；WSL2 重启后需重新执行）
sudo bash scripts/add_aliases.sh --nodes 2
python scripts/local_dist.py --nodes 2 --epoch 10 --eval                       # DDP 基线
python scripts/local_dist.py --nodes 2 --epoch 10 --eval \
       --trainer src/trainers/dist_jpgnn.py                                    # JP-GNN 模型迁移
python scripts/local_dist.py --nodes 2 --epoch 1 --eval --partition-type wmetis \
       --trainer src/trainers/dist_exp.py \
       --extra "--micrograph louvain -pt wmetis --mg-border off"                # 改进组合
```

说明：

- 方式二日志位于 `artifacts/logs/`，启动器结束时会打印各 rank 的 miss rate、local/remote 取特征耗时与精度汇总。
- `--partition-type` 必须与训练入口 `-pt` 参数一致，否则 server 缓存与 client 分区映射错配会导致 miss 虚高。
- 16 GB 内存机器建议使用 `--nodes 2`（4 节点易 OOM）。

## 多节点部署

1. 修改 `deploy/test_config.yaml`：填写节点 IP、入口脚本（`client_files` / `run_client_idx`）、数据集、epoch、分区类型等。
2. 在各节点准备相同代码与数据；配置节点间免密登录（或设置 `ssh_pswd`）。
3. 运行 `deploy/servers_start.py` 完成分图并启动 Go 缓存服务器，再运行 `deploy/clients_start.py` 启动训练。
4. 集群实验的批量编排与汇总可参考 `exp_driver/` 与 `artifacts/` 下的记录。

## 评估指标与实验产物

- **miss rate**：需要跨机获取的特征比例；
- **local / remote feature gather time**：本地/远端特征读取耗时；
- **test accuracy**（`--eval`）：按 epoch 评估的测试精度；
- **wall time**：端到端训练耗时。

实验结果位于 `artifacts/`：

- `artifacts/cluster_run_2026-11-27/` ~ `2026-11-30/`：各轮集群实验的编排日志与配置；
- `artifacts/analysis/`：多 seed 指标汇总（`seed42/43/44_metrics.json`、`arxiv_3seed_summary.txt` 等）；
- `artifacts/reference_logs/`：上游 LeapGNN 参考日志。

## 致谢

本仓库复现与扩展自 [LeapGNN](https://dl.acm.org/doi/10.1145/3694715.3695936)，基于 [swordfate/dgl_jpgnn](https://github.com/swordfate/dgl_jpgnn) 的 DGL 分支构建。