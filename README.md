# LeapGNN-Advanced

分布式 GNN 训练通信优化研究仓库：在 [LeapGNN](https://dl.acm.org/doi/10.1145/3694715.3695936)（FAST'25，
"特征中心"通信 + 模型迁移）的复现基础上，研究**共邻加权 METIS 图划分**与**有约束 Louvain 静态微图**
两项改进（见 `docs/opening_report/` 申报书），并计划拓展到 HPC 任务调度预测。

当前进度：**单机复现 + 4 节点云集群基线复现（E1–E10）完成**，两项创新点已实现并在本地 2 节点
模拟完成首轮验证；集群已从镜像重建（2026-11-26），下一步跑创新点集群实验矩阵与多数据集
（见 [docs/guides/cluster_restart_guide.md](docs/guides/cluster_restart_guide.md)）。

---

## 仓库结构

```
LeapGNN-Advanced/
├── src/                    # 所有 Python 源码（11-26 重构：原顶层九个模块移入此处）
│   ├── trainers/           #   分布式训练入口（方式二），由 scripts/local_dist.py 或 deploy/ 拉起
│   │   ├── dist_ddp.py     #     DDP 基线：每 worker 训本分区 seed + all-reduce 梯度
│   │   ├── dist_jpgnn.py   #     JP-GNN 模型迁移（论文核心创新：搬模型不搬特征）
│   │   ├── dist_p3.py      #     P3 缓存变体（特征按维度切分，server 需 -cachetype p3）
│   │   └── dist_exp.py     #     ★ 实验组合入口：-pt/--micrograph/--jp 等开关做对比/消融/敏感性
│   ├── micrograph/         #   ★ 创新点二：有约束 Louvain + 静态社区微图采样器
│   ├── prepartition/       #   METIS 分区（metis 基线 / wmetis 共邻加权=创新点一 / ecc 权重库）
│   ├── storage/            #   取特征抽象层：storage_dist(gRPC) / storage_local(直读) / storage_naive
│   ├── rpc_client/         #   gRPC proto + Python stub
│   ├── model/              #   GCN / GAT / GraphSAGE（采样版）+ micrograph_nets；deep/ 需 PyG 惰性导入
│   ├── data/               #   数据集格式化、预处理（ogb_fmt / reddit_process / preprocess）
│   └── utils/  common/     #   日志、日志分析、计时等工具
├── scripts/                # 单机入口
│   ├── local_single.py     #   方式一：单卡直读 npy，无 server（自包含训练脚本）
│   ├── local_dist.py       #   方式二：单机模拟分布式（N 个 Go server + N 个训练进程）★
│   ├── wmetis_diag.py      #   离线跨区率诊断（不跑训练秒级评估划分质量）
│   └── add_aliases.sh      #   幂等添加 12.12.12.1~N 网卡别名（server 各 bind 一个）
├── deploy/                 # 真实多节点编排（SSH 拉起各节点 server/client）★ 集群用
│   ├── test_config.yaml    #   集群 IP / 训练参数 / client 文件 配置
│   ├── servers_start.py    #   各节点分图 + 起 Go 缓存服务器（已加 -nodeip）
│   ├── clients_start.py    #   各节点起训练进程（自动探测网卡设 GLOO_SOCKET_IFNAME）
│   └── servers_kill.py / clients_kill.py / ...
├── dist/                   # Go 缓存服务器（gRPC + /dev/shm）：缓存本分区特征、PeerServerGet 互拉
│   ├── server.go  common/  rpc/  services/  peerclient/  conf/
│   └── repgnn_data/        #   数据集 + METIS 分区（不入 git，见下文数据准备）
├── docs/                   # 文档（分 guides/reports/results/sessions/upstream 五子目录 + figs）
├── artifacts/              # 运行产物（不入 git 主体）：logs/ 运行日志、reference_logs/ 上游参考日志
├── experiments/            # 归档的消融/对照实验代码（不维护，见其 README）
└── 3rdparties/             # DGL 0.4.1 源码（git submodule）+ protoc
```

## 文档

| 文档 | 内容 |
|------|------|
| [guides/cluster_runbook.md](docs/guides/cluster_runbook.md) | **集群实验操作手册**：台账、矩阵行表、命令逐词注解 |
| [guides/cluster_restart_guide.md](docs/guides/cluster_restart_guide.md) | **集群重启/恢复指南**：从镜像重建流程、推代码、多数据集、故障速查 |
| [guides/single_gpu_reproduction.md](docs/guides/single_gpu_reproduction.md) | **单机复现主文档**：原理、数据流、指标含义、复现结果、代码索引 |
| [guides/multi_node_guide.md](docs/guides/multi_node_guide.md) | **多节点上云指南**：租节点配置建议、逐节点部署、限带宽、验收 |
| [reports/midterm_report.pdf](docs/reports/midterm_report.pdf) | **中期研究报告**（LaTeX 源码同目录） |
| [reports/improvements_2026-11-27.md](docs/reports/improvements_2026-11-27.md) | 降本改进本地验证（热缓存/裁剪/N_max/eval 降频/get/cmetis） |
| [reports/innovations.md](docs/reports/innovations.md) | 创新点模块地图、开关、实验矩阵与口径纪律 |
| [results/](docs/results/) | 集群实验结果（11-27 夜跑、11-28/29 seed、11-30 因子终版） |
| [upstream/](docs/upstream/) | 上游 LeapGNN 仓库原 README 与开发记录（存档） |

## 环境（repgnn conda env，Python 3.9）

要点（细节与坑见 [docs/guides/single_gpu_reproduction.md](docs/guides/single_gpu_reproduction.md)）：

- **torch 2.4.1+cu124**（RTX 40xx 为 sm_89，上游指定的 cu113 无内核）；pip 用清华镜像。
- **DGL 0.4.1** 由 `3rdparties/dgl` 源码编译；`setup.py install` 后需手动
  `cp 3rdparties/dgl/build/libdgl.so <site-packages>/dgl/libdgl.so`。
- 依赖：`grpcio ogb scipy psutil GPUtil pyyaml netifaces`（多节点编排另需头节点 `sshpass`）。
- **Go ≥ 1.19**（编译/运行 `dist/` 缓存服务器；`deploy/servers_start.py` 用 `go run`）。

## 数据准备（ogbn-arxiv 示例）

```bash
conda activate repgnn
python src/data/ogb_fmt.py -n ogbn-arxiv -p ./dist/repgnn_data -l 0
python src/data/preprocess.py --ppfile pp.txt --directed --gen-set \
       --dataset ./dist/repgnn_data/ogbn_arxiv0 --seed 2022
```

## 快速开始

```bash
conda activate repgnn

# 方式一：单卡直训（无 server）
python scripts/local_single.py -d ./dist/repgnn_data/ogbn_arxiv0 -bs 256 -s 2-2 -ep 1 -hd 16 -mn gcn --eval

# 方式二：单机模拟分布式（先加网卡别名；WSL2 重启后需重加）
sudo bash scripts/add_aliases.sh --nodes 2
python scripts/local_dist.py --nodes 2 --epoch 10 --eval                    # DDP 基线
python scripts/local_dist.py --nodes 2 --epoch 10 --eval \
       --trainer src/trainers/dist_jpgnn.py                                 # JP-GNN 模型迁移
python scripts/local_dist.py --nodes 2 --epoch 1 --eval --partition-type wmetis \
       --trainer src/trainers/dist_exp.py --extra "--micrograph louvain -pt wmetis --mg-border off"  # 创新点组合
```

方式二日志：`artifacts/logs/<trainerstem>_<model>_<dataset>_trainer<N>_...log`（如 `dist_ddp_gcn_...`），
启动器结束时会打印 miss rate / local·remote 取特征耗时 / 精度汇总表。
16GB 内存的机器建议 `--nodes 2`（4 节点会 OOM，见主文档）。

## 多节点

见 [docs/guides/multi_node_guide.md](docs/guides/multi_node_guide.md)：租节点配置与成本建议、逐节点部署清单、
`deploy/` 启动流程、tc 限带宽、与单机基线的验收对照。
