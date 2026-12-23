# Collapse Hunter: Tackling the Dimensional Degeneration in Generative Ranking

[![NeurIPS 2026](https://img.shields.io/badge/NeurIPS-2026-4b44ce.svg)](https://neurips.cc/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)

Official implementation of **Collapse Hunter: Tackling the Dimensional Degeneration in Generative Ranking** (*NeurIPS 2026*).

## Repository Structure

```text
Collapse-Hunter/
├── main_ranking.py          # Hydra entry point for training and evaluation
├── trainer.py               # RankingTrainer (AUC / LogLoss, early stopping, embedding dump)
├── data_utils.py            # GenRankingDataset and 70/10/20 split
├── utils.py                 # Effective rank, candidate mask, early stopping, logging
├── models/
│   └── hstu.py              # HSTU backbone with SVAN (Selective Value Nonlinearity)
├── config/
│   ├── default.yaml         # Default ranking hyperparameters
│   ├── dataset/             # Dataset configs (ijcai, retail, kuaisar)
│   └── exp/                 # Method & ablation presets (svan, hstu, linear_v, v_i2i, ...)
├── analyze/
│   ├── effective_rank.py    # Layer-wise effective rank of item value representations
│   └── discriminability.py  # K-means mutual information MI(Q(h), a)
└── scripts/
    ├── run_svan.sh          # Reproduce SVAN & HSTU across all datasets and 3 seeds
    └── run_ablations.sh     # Run value-channel & attention-component ablations
```

## Installation

A CUDA-enabled GPU is required (for `fbgemm-gpu` jagged-tensor operations).

```bash
conda create -n collapse-hunter python=3.10 -y
conda activate collapse-hunter

# Install PyTorch matching your CUDA version, e.g. CUDA 11.8 / 12.1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Install fbgemm-gpu matching your PyTorch/CUDA version
# See https://pytorch.org/FBGEMM/ for exact wheel links
pip install fbgemm-gpu

# Install remaining dependencies
pip install -r requirements.txt
```

## Dataset Preparation

We evaluate on three public multi-behavior recommendation benchmarks under the 5-core setting, leaving out the last 5 behaviors per sequence as candidate targets. We partition user sequences into training, validation, and test sets in a **70%/10%/20%** ratio.

> **Preprocessed Datasets:** Download `dataset.tar.gz` (IJCAI, Retail, and KuaiSAR) from [Google Drive](https://drive.google.com/file/d/1Ah-yD7UptlDs2fWx-2FyoArvTxUpdbNy/view?usp=sharing), then extract it into `./data/`:
>
> ```bash
> # Optional: download via gdown (pip install gdown)
> gdown 1Ah-yD7UptlDs2fWx-2FyoArvTxUpdbNy -O dataset.tar.gz
> mkdir -p data && tar -xzf dataset.tar.gz -C data/
> ```

### Expected Directory Layout

Place each preprocessed dataset under `./data/<dataset_name>/` (or override `data_dir=/path/to/data` via CLI):

```text
data/
├── ijcai/
│   ├── seq_ratings_data.pkl
│   ├── items.csv
│   └── users.csv
├── retail/
│   ├── seq_ratings_data.pkl
│   ├── items.csv
│   └── users.csv
└── KuaiSAR/
    ├── seq_ratings_data.pkl
    ├── items.csv
    └── users.csv
```

### File Schema

- **`seq_ratings_data.pkl`**: A `pandas.DataFrame` where each row corresponds to a user interaction sequence sorted chronologically, containing:
  - `user_id` (`int`): 1-indexed user ID matching `users.csv`.
  - `item_ids` (`List[int]`): Chronological list of 1-indexed item IDs matching `items.csv`.
  - `timestamps` (`List[int]` or `List[str]`): Unix timestamps (or `"%Y-%m-%d %H:%M:%S"` strings).
  - `actions` (`List[List[int]]`): Per-interaction action vector of length `action_num` (one-hot for IJCAI/Retail; multi-hot for KuaiSAR).
- **`items.csv`**: CSV table with at least `item_id` (1-indexed contiguous integers `1..N_items`).
- **`users.csv`**: CSV table with at least `user_id` (1-indexed contiguous integers `1..N_users`).

## Usage

All experiments use [Hydra](https://hydra.cc/) for configuration. Use `+exp=<preset>` to apply a method or ablation preset from `config/exp/`.

### 1. Train SVAN (Proposed Method)

```bash
# IJCAI
python main_ranking.py dataset=ijcai +exp=svan seed=42 device=cuda:0

# Retail
python main_ranking.py dataset=retail +exp=svan seed=42 device=cuda:0

# KuaiSAR
python main_ranking.py dataset=kuaisar +exp=svan seed=42 device=cuda:0
```

### 2. Train Baseline HSTU

```bash
python main_ranking.py dataset=ijcai +exp=hstu seed=42 device=cuda:0
```

### 3. Run Ablation Experiments

Available presets in `config/exp/`:

| Preset (`+exp=...`) | Description |
| :--- | :--- |
| `svan` | **SVAN**: Selective value nonlinearity on `action -> item` only (SiLU) |
| `hstu` | Baseline **HSTU**: Nonlinear activation on all projections and channels (SiLU) |
| `linear_v` | **Linear V**: Fully linear value stream across all channels |
| `v_i2i` / `v_i2a` / `v_a2a` | Selective value activation on `I→I`, `I→A`, or `A→A` channel only |
| `svan_relu` / `svan_gelu` | SVAN with ReLU / GELU activation on `V` |
| `hstu_relu` / `hstu_gelu` | HSTU with ReLU / GELU activation on `V` |
| `linear_qk` | SVAN with linear `Q` and `K` projections |
| `no_gating` | SVAN without multiplicative gating term `U` (`dot_u=false`) |

You can also reproduce all main runs or ablations via the provided shell scripts:

```bash
bash scripts/run_svan.sh cuda:0
bash scripts/run_ablations.sh ijcai cuda:0 42
```

### 4. Evaluate a Saved Checkpoint & Enable W&B Logging

Checkpoints (`best_model.pt`) and logs (`train.log`) are saved to `log/<dataset_name>/ranking/<group>/<exp_name>/<seed>/`.

```bash
# Evaluate an existing checkpoint
python main_ranking.py dataset=ijcai +exp=svan \
    ckpt_path=./log/ijcai/ranking/default/svan/42/best_model.pt

# Enable Weights & Biases logging
python main_ranking.py dataset=ijcai +exp=svan wandb=true group=main_exp
```

## Representation Analysis (Section 5.3)

To reproduce the **Effective Rank** and **Representation Discriminability** analyses:

1. Dump intermediate value representations (`v_block_*.pt`) and candidate embeddings (`cand_output_embeddings.pt`, `supervision_ids.pt`) from a trained checkpoint:

```bash
for seed in 42 75 1989; do
  python main_ranking.py dataset=ijcai +exp=svan seed=${seed} \
      ckpt_path=./log/ijcai/ranking/default/svan/${seed}/best_model.pt \
      save_internal_emb=true
done
```

Embeddings are saved separately to `internal/validation/` and `internal/test/` to avoid overwriting.

2. Compute layer-wise **Effective Rank** of historical item value representations across checkpoints (training seeds):

```bash
python analyze/effective_rank.py \
    --internal_dirs \
        ./log/ijcai/ranking/default/svan/42/internal/validation \
        ./log/ijcai/ranking/default/svan/75/internal/validation \
        ./log/ijcai/ranking/default/svan/1989/internal/validation \
    --num_blocks 6
```

3. Compute **Representation Discriminability** $\mathrm{MI}(Q(h), a)$ across checkpoints (with training seeds and K-means clustering seed controlled separately):

```bash
python analyze/discriminability.py \
    --internal_dirs \
        ./log/ijcai/ranking/default/svan/42/internal/validation \
        ./log/ijcai/ranking/default/svan/75/internal/validation \
        ./log/ijcai/ranking/default/svan/1989/internal/validation \
    --label_mode auto \
    --kmeans_seed 0
```

## Citation

If you find this work useful in your research, please consider citing:

```bibtex
@inproceedings{xin2026collapse,
  title={Collapse Hunter: Tackling the Dimensional Degeneration in Generative Ranking},
  author={Xin, Haoran and Pan, Junwei and Zhou, Yongqi and Zhuang, Tianqu and Sun, Yilong and Feng, Zhixiang and Liu, Shoujun and Chen, Gong and Huang, Shudong and Gu, Haijie and Xiong, Hui},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS)},
  year={2026}
}
```

## License

This project is released under the [MIT License](LICENSE).
