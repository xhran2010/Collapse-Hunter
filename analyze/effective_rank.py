"""Compute layer-wise effective rank of item-token value representations.

Matches the original analysis notebook (`sample_collapse_official_amy.ipynb` & `analyze/utils.py`):
  - No mean-centering before SVD.
  - Normalized singular value distribution: p_i = sigma_i / sum_j sigma_j.
  - Historical item tokens only (`token_type == 2`).
  - Batch slice selection (`batch_size=256`, `batch_idx=10` by default).
  - Supports averaging across multiple checkpoints (training seeds).

Usage:
    # 1) Dump validation embeddings from trained checkpoints:
    python main_ranking.py dataset=ijcai +exp=svan seed=42 \
        ckpt_path=./log/ijcai/ranking/default/svan/42/best_model.pt \
        save_internal_emb=true

    # 2) Compute effective rank across layers (single or multiple seeds):
    python analyze/effective_rank.py \
        --internal_dirs \
            ./log/ijcai/ranking/default/svan/42/internal/validation \
            ./log/ijcai/ranking/default/svan/75/internal/validation \
            ./log/ijcai/ranking/default/svan/1989/internal/validation \
        --num_blocks 6
"""

import argparse
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import torch


def select_tokens(
    emb: torch.Tensor,
    token_type: torch.Tensor,
    target_type: int = 2,
    mode: str = "sample",
    batch_idx: int = 10,
    batch_size: int = 256,
) -> torch.Tensor:
    """Select token embeddings matching `target_type` (default: 2 = historical item).

    Args:
        emb: Padded sequence embeddings of shape [N_seq, L, D].
        token_type: Token type IDs of shape [N_seq, L].
        target_type: Token type ID to select (2=item, 3=action, 4=candidate_item).
        mode: "sample" (selects sequences [batch_idx*batch_size : (batch_idx+1)*batch_size]),
              "cat" (all sequences), or "mean" (per-sequence mean).
        batch_idx: Slice index when mode == "sample" (original notebook uses 10).
        batch_size: Number of sequences per slice when mode == "sample" (default: 256).
    """
    n_seq = emb.shape[0]
    if mode == "sample":
        start_idx = batch_idx * batch_size
        end_idx = start_idx + batch_size
        if start_idx >= n_seq:
            print(
                f"[WARN] batch_idx={batch_idx} (start={start_idx}) >= num_sequences={n_seq}; "
                f"falling back to sequences [0:{min(batch_size, n_seq)}]."
            )
            start_idx = 0
            end_idx = min(batch_size, n_seq)
        emb_slice = emb[start_idx:end_idx]
        tt_slice = token_type[start_idx:end_idx]
        selected = [emb_slice[i][tt_slice[i] == target_type] for i in range(emb_slice.shape[0])]
        return torch.cat(selected, dim=0)
    elif mode == "cat":
        selected = [emb[i][token_type[i] == target_type] for i in range(n_seq)]
        return torch.cat(selected, dim=0)
    elif mode == "mean":
        selected = [emb[i][token_type[i] == target_type].mean(dim=0) for i in range(n_seq)]
        return torch.stack(selected, dim=0)
    else:
        raise ValueError(f"Unsupported mode: {mode}")


def compute_effective_rank(A: torch.Tensor, device: str = "cpu") -> float:
    """Compute effective rank exp(-sum p_i log p_i) with p_i = sigma_i / sum(sigma), no centering."""
    A = A.float().to(device)
    singular_values = torch.linalg.svdvals(A)
    singular_values = singular_values[singular_values > 0]
    p = singular_values / singular_values.sum()
    entropy = -torch.sum(p * torch.log(p + 1e-12))
    return float(torch.exp(entropy).item())


def analyze_directories(
    internal_dirs: Sequence[str],
    num_blocks: int = 6,
    prefix: str = "v_block",
    target_type: int = 2,
    mode: str = "sample",
    batch_idx: int = 10,
    batch_size: int = 256,
    device: str = "cpu",
) -> Dict[int, Dict[str, float]]:
    per_layer_vals: Dict[int, List[float]] = {layer: [] for layer in range(1, num_blocks + 1)}

    for dir_str in internal_dirs:
        internal_path = Path(dir_str)
        token_type = torch.load(internal_path / "token_type.pt", map_location="cpu")

        for layer_idx in range(num_blocks):
            pt_file = internal_path / f"{prefix}_{layer_idx}.pt"
            if not pt_file.exists():
                raise FileNotFoundError(f"Missing {pt_file}")
            emb = torch.load(pt_file, map_location="cpu")
            item_emb = select_tokens(
                emb,
                token_type,
                target_type=target_type,
                mode=mode,
                batch_idx=batch_idx,
                batch_size=batch_size,
            )
            erank = compute_effective_rank(item_emb, device=device)
            per_layer_vals[layer_idx + 1].append(erank)

    summary: Dict[int, Dict[str, float]] = {}
    for layer in range(1, num_blocks + 1):
        vals = np.asarray(per_layer_vals[layer], dtype=float)
        summary[layer] = {
            "mean": float(vals.mean()),
            "std": float(vals.std()),
        }
        if len(vals) > 1:
            print(
                f"Layer {layer}: Effective Rank = {summary[layer]['mean']:.4f} "
                f"+/- {summary[layer]['std']:.4f} (n_runs={len(vals)})"
            )
        else:
            print(f"Layer {layer}: Effective Rank = {summary[layer]['mean']:.4f}")

    avg_over_layers = float(np.mean([summary[l]["mean"] for l in range(1, num_blocks + 1)]))
    print(f"Average Effective Rank across {num_blocks} layers: {avg_over_layers:.4f}")
    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Compute layer-wise effective rank of item value representations."
    )
    parser.add_argument(
        "--internal_dirs",
        type=str,
        nargs="+",
        required=True,
        help="One or more `internal/validation` directories (e.g., across 3 training seeds).",
    )
    parser.add_argument("--num_blocks", type=int, default=6)
    parser.add_argument(
        "--prefix",
        type=str,
        default="v_block",
        help="Tensor file prefix (e.g., v_block, u_block, input_emb_block).",
    )
    parser.add_argument(
        "--target_type",
        type=int,
        default=2,
        help="Token type ID to select (default: 2 = historical item).",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="sample",
        choices=["sample", "cat", "mean"],
        help="Token selection mode (default: sample).",
    )
    parser.add_argument(
        "--batch_idx",
        type=int,
        default=10,
        help="Batch slice index when mode=sample (default: 10, matching original notebook).",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=256,
        help="Number of sequences per slice when mode=sample (default: 256).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    args = parser.parse_args()
    analyze_directories(
        internal_dirs=args.internal_dirs,
        num_blocks=args.num_blocks,
        prefix=args.prefix,
        target_type=args.target_type,
        mode=args.mode,
        batch_idx=args.batch_idx,
        batch_size=args.batch_size,
        device=args.device,
    )


if __name__ == "__main__":
    main()
