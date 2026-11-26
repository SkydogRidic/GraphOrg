# 批量扫描实验（在 deploy/ 目录、集群已起 server 后执行）
# run_client_idx: 0=src/trainers/dist_ddp.py  1=src/trainers/dist_jpgnn.py  2=src/trainers/dist_p3.py  3=src/trainers/dist_exp.py
python3 clients_start.py --model_name gcn --sampling 2 --run_client_idx 0 --dataset ogbn_arxiv0 --n_epochs 100 --batch_size 1024
python3 clients_start.py --model_name gcn --sampling 2 --run_client_idx 0 --dataset ogbn_arxiv0 --n_epochs 100 --batch_size 2048
python3 clients_start.py --model_name gcn --sampling 2 --run_client_idx 0 --dataset ogbn_arxiv0 --n_epochs 100 --batch_size 4096
python3 clients_start.py --model_name gcn --sampling 2 --run_client_idx 1 --dataset ogbn_arxiv0 --n_epochs 100 --batch_size 4096
python3 clients_start.py --model_name gcn --sampling 2 --run_client_idx 0 --dataset reddit0 --n_epochs 100 --batch_size 1024
python3 clients_start.py --model_name gcn --sampling 2 --run_client_idx 0 --dataset reddit0 --n_epochs 100 --batch_size 4096
python3 clients_start.py --model_name gcn --sampling 2 --run_client_idx 1 --dataset reddit0 --n_epochs 100 --batch_size 4096
