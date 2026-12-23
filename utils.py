import copy
import logging
import os
import random
import time
from datetime import timedelta
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_INTERNAL_EMB_BUFFER: Dict[str, List[torch.Tensor]] = {}


class SwiGLU(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.fc = nn.Linear(dim, 2 * dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = self.fc(x).chunk(2, dim=-1)
        return x1 * F.silu(x2)


def fetch_act_func(act_func: str, dim: int, device: torch.device) -> Callable:
    if act_func == "silu":
        return F.silu
    elif act_func == "relu":
        return F.relu
    elif act_func == "gelu":
        return F.gelu
    elif act_func == "swiglu":
        return SwiGLU(dim=dim).to(device)
    elif act_func == "none":
        return lambda x: x
    else:
        raise ValueError(f"Invalid activation function: {act_func}")


def compute_effective_rank(A: torch.Tensor) -> torch.Tensor:
    """Compute the Effective Rank (ERank) of a 2D matrix A.

    Args:
        A: Input matrix of shape (N, d) or (d, N).

    Returns:
        Scalar tensor representing the effective rank exp(H(p)),
        where p is the normalized singular value distribution.
    """
    singular_values = torch.linalg.svdvals(A.float())
    singular_values = singular_values[singular_values > 0]
    p = singular_values / singular_values.sum()
    entropy = -torch.sum(p * torch.log(p + 1e-12))
    return torch.exp(entropy)


# Alias kept for backward compatibility
compute_efficient_rank = compute_effective_rank


def save_internal_emb(save_name: str, emb: torch.Tensor) -> None:
    """Buffer per-batch tensors on CPU; flushed to disk by flush_internal_emb."""
    emb_cpu = emb.detach().to("cpu")
    if save_name not in _INTERNAL_EMB_BUFFER:
        _INTERNAL_EMB_BUFFER[save_name] = []
    _INTERNAL_EMB_BUFFER[save_name].append(emb_cpu)


def flush_internal_emb(
    save_dir: str,
    epoch: Optional[int] = None,
    subdir: Optional[str] = None,
    max_batches: int = 22,
) -> None:
    """Concatenate buffered tensors and save them to <save_dir>/internal/[subdir/]*.pt."""
    if not save_dir or save_dir == "none":
        return
    out_dir = Path(save_dir, "internal", subdir) if subdir else Path(save_dir, "internal")
    out_dir.mkdir(parents=True, exist_ok=True)
    for save_name in list(_INTERNAL_EMB_BUFFER.keys()):
        chunks = _INTERNAL_EMB_BUFFER.get(save_name, [])
        if len(chunks) == 0:
            continue
        if max_batches is not None:
            chunks = chunks[:max_batches]
        big_tensor = torch.cat(chunks, dim=0)
        filename = (
            f"{save_name}_epoch_{epoch}.pt" if epoch is not None else f"{save_name}.pt"
        )
        torch.save(big_tensor, out_dir / filename)
        del _INTERNAL_EMB_BUFFER[save_name]


class LogFormatter:
    def __init__(self):
        self.start_time = time.time()

    def format(self, record):
        elapsed_seconds = round(record.created - self.start_time)
        prefix = "%s - %s" % (
            time.strftime("%x %X"),
            timedelta(seconds=elapsed_seconds),
        )
        message = record.getMessage()
        message = message.replace("\n", "\n" + " " * (len(prefix) + 3))
        return "%s - %s" % (prefix, message)


def create_logger(filepath: str) -> logging.Logger:
    """Create a logger that writes to both file and stdout."""
    log_formatter = LogFormatter()

    file_handler = logging.FileHandler(filepath, "w")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(log_formatter)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(log_formatter)

    logger = logging.getLogger()
    logger.handlers = []
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    def reset_time():
        log_formatter.start_time = time.time()

    logger.reset_time = reset_time
    return logger


def create_candidate_mask(
    token_type: torch.Tensor, token_type_flag: Dict[str, int]
) -> torch.Tensor:
    """Build candidate attention mask that prevents candidate items from attending to each other."""
    B, S = token_type.shape

    mask_cand = (token_type == token_type_flag["candidate_item"]) | (
        token_type == token_type_flag["candidate_action"]
    )
    pair_id = torch.cumsum(
        (token_type == token_type_flag["candidate_item"]).to(torch.int64), dim=1
    )

    pid_i = pair_id.unsqueeze(2).expand(-1, -1, S)
    pid_j = pair_id.unsqueeze(1).expand(-1, S, -1)
    i_cand = mask_cand.unsqueeze(2).expand(-1, -1, S)
    j_cand = mask_cand.unsqueeze(1).expand(-1, S, -1)

    diff_pair = pid_i != pid_j
    valid_pairs = (pid_i > 0) & (pid_j > 0)

    cand_mask = torch.ones((B, S, S), device=token_type.device, dtype=token_type.dtype)
    cand_mask[i_cand & j_cand & valid_pairs & diff_pair] = 0.0
    return cand_mask


class EarlyStopping:
    """Early stops training if validation metric does not improve after `patience` epochs."""

    def __init__(
        self,
        checkpoint_path: str,
        label: str = "",
        patience: int = 3,
        verbose: bool = False,
        delta: float = 0.0,
    ):
        self.checkpoint_path = checkpoint_path
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.best_test = {}
        self.early_stop = False
        self.delta = delta
        self.best_model = None
        self.label = f"{label} " if label else ""

    def compare(self, score: float) -> bool:
        return score <= self.best_score + self.delta

    def __call__(self, score: float, model: nn.Module, test_score: dict):
        if self.best_score is None:
            self.best_score = score
            self.best_test = test_score
            self.save_checkpoint(score, model)
            self.best_model = copy.deepcopy(model.state_dict())
        elif self.compare(score):
            self.counter += 1
            logging.info(
                f"{self.label}EarlyStopping counter: {self.counter} / {self.patience}"
            )
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            logging.info(f"{self.label}EarlyStopping counter reset!")
            self.best_score = score
            self.best_model = copy.deepcopy(model.state_dict())
            self.best_test = test_score
            self.save_checkpoint(score, model)
            self.counter = 0

    def save_checkpoint(self, score: float, model: nn.Module):
        if self.verbose:
            logging.info(f"Validation score improved to {score:.6f}. Saving model...")
        torch.save(model.state_dict(), self.checkpoint_path)


def set_seed(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


def get_item_feature(
    item_feat_info: Dict[str, int],
    max_feat_field_num: int,
    item_feature_df,
    device: torch.device,
) -> torch.Tensor:
    cols = list(item_feat_info.keys())
    ids = torch.as_tensor(
        item_feature_df["item_id"].to_numpy(), dtype=torch.long, device=device
    )
    item_feat_tensor = torch.zeros(
        len(item_feature_df) + 1, max_feat_field_num, device=device
    ).long()
    if len(cols) > 0:
        feats = torch.as_tensor(item_feature_df[cols].to_numpy(), device=device)
        item_feat_tensor[ids, : len(cols)] = feats
    return item_feat_tensor
