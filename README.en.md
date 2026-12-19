# LeapGNN-Advanced

[简体中文](README.md) | **English**

A research repository for communication optimization in distributed GNN training. Building on a reproduction of [LeapGNN](https://dl.acm.org/doi/10.1145/3694715.3695936) (FAST'25: feature-centric communication + JP-GNN model migration), this project investigates two graph-organization-layer optimizations:

1. **Co-neighbor weighted METIS partitioning (`wmetis`)**: incorporate common-neighbor weights into partitioning to reduce cross-partition feature accesses.
2. **Constrained Louvain static micrographs**: use static communities as training computation units, combined with a hot-community feature cache to cut remote feature traffic.

Completed so far: single-GPU reproduction, 4-node cluster baseline reproduction (E1–E10), implementation of both optimizations, and validation via local 2-node simulation and cluster experiment matrices. Experiment code and results are archived under `artifacts/`.

## Repository Layout

```
LeapGNN-Advanced/
├── src/                     # Python source code
│   ├── trainers/            #   Distributed training entry points
│   │   ├── dist_ddp.py      #     DDP baseline: per-partition seeds + all-reduce gradients
│   │   ├── dist_jpgnn.py    #     JP-GNN model migration (move models, not features)
│   │   ├── dist_p3.py       #     P3 cache variant (requires server -cachetype p3)
│   │   └── dist_exp.py      #     Unified experiment entry: --micrograph / --jp / -pt switches
│   ├── micrograph/          #   Constrained Louvain, static community sampler, hot cache
│   ├── prepartition/        #   METIS / co-neighbor weighted wmetis / weight libraries / tools
│   ├── storage/             #   Feature access abstraction: gRPC remote / local / naive
│   ├── rpc_client/          #   gRPC proto and Python stubs
│   ├── model/               #   GCN / GAT / GraphSAGE and micrograph models
│   ├── data/                #   Dataset formatting and preprocessing
│   ├── utils/               #   Logging, timing, log analysis utilities
│   └── common/              #   Shared modules
├── scripts/                 # Single-machine entry points and experiment helpers
│   ├── local_single.py      #   Mode 1: standalone single-GPU training (no server)
│   ├── local_dist.py        #   Mode 2: simulated distributed on one machine (N Go servers + N workers)
│   ├── wmetis_diag.py       #   Offline partition quality / cross-partition rate diagnostics
│   ├── add_aliases.sh       #   Add 12.12.12.1~N interface aliases
│   └── ...                  #   Cluster matrix / aggregation / plotting scripts
├── deploy/                  # Multi-node orchestration: launch servers/clients over SSH
│   ├── test_config.yaml     #   Node IPs, training parameters, entry selection
│   ├── servers_start.py     #   Partition graphs and start Go cache servers on each node
│   ├── clients_start.py     #   Start training processes on each node
│   └── *_kill.py            #   Stop scripts
├── dist/                    # Go gRPC cache servers: local feature cache + PeerServerGet
├── exp_driver/              # Cluster experiment pipeline shell scripts
├── experiments/             # Archived upstream/ablation code (not maintained, may not run)
├── artifacts/               # Runtime logs, cluster results, reference logs, analysis summaries
└── 3rdparties/              # DGL 0.4.1 source (git submodule) and protoc
```

## Requirements

- **Python**: `repgnn` conda environment recommended (Python 3.9).
- **PyTorch**: `torch 2.4.1+cu124` (needed for RTX 40-series sm_89; Tsinghua PyPI mirror works in China).
- **DGL 0.4.1**: build from `3rdparties/dgl`; after `setup.py install`, manually copy `3rdparties/dgl/build/libdgl.so` to `<site-packages>/dgl/libdgl.so`.
- **Python packages**: `grpcio ogb scipy psutil GPUtil pyyaml netifaces` (head node also needs `sshpass` for multi-node orchestration).
- **Go ≥ 1.19**: required to build/run the `dist/` cache servers (`deploy/servers_start.py` can use `go run`).

## Data Preparation (ogbn-arxiv example)

```bash
conda activate repgnn
python src/data/ogb_fmt.py -n ogbn-arxiv -p ./dist/repgnn_data -l 0
python src/data/preprocess.py --ppfile pp.txt --directed --gen-set \
       --dataset ./dist/repgnn_data/ogbn_arxiv0 --seed 2022
```

Datasets and partitions live under `dist/repgnn_data/` (not tracked by Git).

## Quick Start

```bash
conda activate repgnn

# Mode 1: standalone single-GPU training (no server)
python scripts/local_single.py -d ./dist/repgnn_data/ogbn_arxiv0 \
       -bs 256 -s 2-2 -ep 1 -hd 16 -mn gcn --eval

# Mode 2: simulated distributed on one machine (add aliases first; re-run after WSL2 reboot)
sudo bash scripts/add_aliases.sh --nodes 2
python scripts/local_dist.py --nodes 2 --epoch 10 --eval                       # DDP baseline
python scripts/local_dist.py --nodes 2 --epoch 10 --eval \
       --trainer src/trainers/dist_jpgnn.py                                    # JP-GNN model migration
python scripts/local_dist.py --nodes 2 --epoch 1 --eval --partition-type wmetis \
       --trainer src/trainers/dist_exp.py \
       --extra "--micrograph louvain -pt wmetis --mg-border off"                # combined optimizations
```

Notes:

- Mode 2 logs are written to `artifacts/logs/`; the launcher prints a summary table of miss rate, local/remote feature gather time, and accuracy per rank on exit.
- `--partition-type` must match the trainer's `-pt` flag; otherwise server cache and client partition mappings diverge and inflate miss rate.
- On a 16 GB RAM machine, prefer `--nodes 2` (4 nodes tends to OOM).

## Multi-node Deployment

1. Edit `deploy/test_config.yaml`: node IPs, entry script (`client_files` / `run_client_idx`), dataset, epochs, partition type, etc.
2. Prepare identical code and data on each node; configure passwordless SSH between nodes (or set `ssh_pswd`).
3. Run `deploy/servers_start.py` to partition graphs and start Go cache servers, then `deploy/clients_start.py` to launch training.
4. For batch orchestration and aggregation of cluster runs, see `exp_driver/` and records under `artifacts/`.

## Metrics and Artifacts

- **miss rate**: fraction of requested features that must be fetched remotely;
- **local / remote feature gather time**: time spent reading local/remote features;
- **test accuracy** (`--eval`): per-epoch evaluation accuracy;
- **wall time**: end-to-end training time.

Results are stored under `artifacts/`:

- `artifacts/cluster_run_2026-11-27/` ~ `2026-11-30/`: orchestration logs and configs for each cluster run;
- `artifacts/analysis/`: multi-seed metric summaries (`seed42/43/44_metrics.json`, `arxiv_3seed_summary.txt`, etc.);
- `artifacts/reference_logs/`: upstream LeapGNN reference logs.

## Acknowledgements

This repository reproduces and extends [LeapGNN](https://dl.acm.org/doi/10.1145/3694715.3695936), built on the [swordfate/dgl_jpgnn](https://github.com/swordfate/dgl_jpgnn) DGL fork.