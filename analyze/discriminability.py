"""Compute representation discriminability MI(Q(h), a) via K-means quantization.

Matches the original analysis notebook (`analyze/discrim.ipynb`):
  - Repeats are aggregated across multiple trained checkpoints (training seeds) via `--internal_dirs`.
  - K-means clustering random seed (`--kmeans_seed`, default 0) is controlled independently from training seeds.
  - For single-label datasets (IJCAI, Retail), converts one-hot labels to class indices.
  - For multi-label datasets (KuaiSAR), supports focusing on a single action label (`--single_label 0`,
    matching the original notebook) or joint multi-label encoding (`--single_label -1`).

Usage:
    # 1) Dump validation embeddings from trained checkpoints:
    python main_ranking.py dataset=ijcai +exp=svan seed=42 \
        ckpt_path=./log/ijcai/ranking/default/svan/42/best_model.pt \
        save_internal_emb=true

    # 2) Compute mutual information across multiple training seeds:
    python analyze/discriminability.py \
        --internal_dirs \
            ./log/ijcai/ranking/default/svan/42/internal/validation \
            ./log/ijcai/ranking/default/svan/75/internal/validation \
            ./log/ijcai/ranking/default/svan/1989/internal/validation \
        --label_mode auto
"""

import argparse
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.metrics import mutual_info_score


def _multilabel_to_joint_label(y: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """Map multi-label binary matrix [N, L] to discrete joint-label IDs [N]."""
    y_bin = (y >= threshold).astype(np.uint8)
    _, inverse = np.unique(y_bin, axis=0, return_inverse=True)
    return inverse


def _detect_label_mode(y: np.ndarray) -> str:
    """Detect whether labels are single-label (1D or one-hot) or multi-label."""
    if y.ndim == 1 or (y.ndim == 2 and y.shape[1] == 1):
        return "single"
    row_sum = y.sum(axis=1)
    if np.allclose(row_sum, 1.0, atol=1e-3):
        return "single"
    return "multilabel"


def _extract_discrete_labels(
    y_tensor: torch.Tensor,
    label_mode: str = "auto",
    single_label: Optional[int] = 0,
    multilabel_agg: str = "joint",
    threshold: float = 0.5,
) -> tuple:
    """Return (mode, y_array_or_list) for mutual information computation."""
    Y = y_tensor.detach().cpu().float().numpy()
    mode = _detect_label_mode(Y) if label_mode == "auto" else label_mode

    if mode == "single":
        if Y.ndim == 1 or (Y.ndim == 2 and Y.shape[1] == 1):
            return mode, Y.reshape(-1).astype(np.int64)
        return mode, Y.argmax(axis=1).astype(np.int64)

    if mode == "multilabel":
        if single_label is not None and single_label >= 0:
            return mode, (Y[:, single_label] >= threshold).astype(np.int64)
        if multilabel_agg == "joint":
            return mode, _multilabel_to_joint_label(Y, threshold=threshold)
        elif multilabel_agg in ("mean", "sum"):
            return f"multilabel_{multilabel_agg}", (Y >= threshold).astype(np.int64)
        else:
            raise ValueError(f"Unsupported multilabel_agg: {multilabel_agg}")

    raise ValueError(f"Unsupported label_mode: {mode}")


def _compute_mi_for_labels(mode: str, y_data: np.ndarray, z: np.ndarray) -> float:
    if mode == "multilabel_mean":
        return float(np.mean([mutual_info_score(y_data[:, j], z) for j in range(y_data.shape[1])]))
    elif mode == "multilabel_sum":
        return float(np.sum([mutual_info_score(y_data[:, j], z) for j in range(y_data.shape[1])]))
    return float(mutual_info_score(y_data, z))


def compute_discriminability_across_runs(
    internal_dirs: Sequence[str],
    cluster_sizes: Sequence[int] = (2, 4, 8, 16, 32, 64, 128, 256, 512, 1024),
    label_mode: str = "auto",
    single_label: Optional[int] = 0,
    multilabel_agg: str = "joint",
    kmeans_seed: int = 0,
    kmeans_repeats: int = 1,
    use_minibatch: bool = False,
    mi_unit: str = "nats",
) -> Dict[int, Dict[str, object]]:
    """Compute MI(Q(h), a) averaged across multiple trained checkpoints (training seeds).

    Training seeds are represented by separate directories in `internal_dirs`.
    Clustering randomness is controlled independently via `kmeans_seed` and `kmeans_repeats`.
    """
    scale = 1.0 / math.log(2.0) if mi_unit == "bits" else 1.0
    per_T_runs: Dict[int, List[float]] = {T: [] for T in cluster_sizes}

    for run_idx, dir_str in enumerate(internal_dirs):
        internal_path = Path(dir_str)
        feats = torch.load(internal_path / "cand_output_embeddings.pt", map_location="cpu")
        labels = torch.load(internal_path / "supervision_ids.pt", map_location="cpu")

        X = feats.detach().cpu().float().numpy()
        eff_mode, y_data = _extract_discrete_labels(
            labels,
            label_mode=label_mode,
            single_label=single_label,
            multilabel_agg=multilabel_agg,
        )

        for T in cluster_sizes:
            if T > len(X):
                continue
            km_mis = []
            for r in range(kmeans_repeats):
                rs = kmeans_seed + r
                if use_minibatch:
                    km = MiniBatchKMeans(
                        n_clusters=T,
                        random_state=rs,
                        n_init="auto",
                        batch_size=4096,
                    )
                else:
                    km = KMeans(n_clusters=T, random_state=rs, n_init="auto")
                z = km.fit_predict(X)
                mi = _compute_mi_for_labels(eff_mode, y_data, z) * scale
                km_mis.append(mi)
            per_T_runs[T].append(float(np.mean(km_mis)))

    results: Dict[int, Dict[str, object]] = {}
    for T in cluster_sizes:
        vals = per_T_runs[T]
        if len(vals) == 0:
            continue
        arr = np.asarray(vals, dtype=float)
        results[T] = {
            "mean": float(arr.mean()),
            "std": float(arr.std()),
            "runs": vals,
        }
        if len(vals) > 1:
            print(
                f"T={T:4d} | MI = {results[T]['mean']:.6f} +/- {results[T]['std']:.6f} "
                f"({mi_unit}, n_ckpts={len(vals)})"
            )
        else:
            print(f"T={T:4d} | MI = {results[T]['mean']:.6f} ({mi_unit})")

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Compute representation discriminability MI(Q(h), a) across checkpoints."
    )
    parser.add_argument(
        "--internal_dirs",
        type=str,
        nargs="+",
        required=True,
        help="One or more `internal/validation` directories (e.g., across 3 training seeds).",
    )
    parser.add_argument(
        "--label_mode",
        type=str,
        default="auto",
        choices=["auto", "single", "multilabel"],
    )
    parser.add_argument(
        "--single_label",
        type=int,
        default=0,
        help=(
            "For multi-label datasets (e.g., KuaiSAR), index of the action label to evaluate "
            "(default: 0, matching original notebook). Pass -1 to aggregate all labels."
        ),
    )
    parser.add_argument(
        "--multilabel_agg",
        type=str,
        default="joint",
        choices=["joint", "mean", "sum"],
        help="Aggregation mode when label_mode is multilabel and --single_label -1.",
    )
    parser.add_argument(
        "--kmeans_seed",
        type=int,
        default=0,
        help="Random state for K-means clustering (default: 0, independent of training seed).",
    )
    parser.add_argument(
        "--kmeans_repeats",
        type=int,
        default=1,
        help="Number of K-means repeats per checkpoint (default: 1, matching original notebook).",
    )
    parser.add_argument("--use_minibatch", action="store_true")
    parser.add_argument("--mi_unit", type=str, default="nats", choices=["nats", "bits"])
    args = parser.parse_args()

    single_label = None if args.single_label < 0 else args.single_label
    compute_discriminability_across_runs(
        internal_dirs=args.internal_dirs,
        label_mode=args.label_mode,
        single_label=single_label,
        multilabel_agg=args.multilabel_agg,
        kmeans_seed=args.kmeans_seed,
        kmeans_repeats=args.kmeans_repeats,
        use_minibatch=args.use_minibatch,
        mi_unit=args.mi_unit,
    )


if __name__ == "__main__":
    main()
