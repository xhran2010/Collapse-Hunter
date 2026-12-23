import logging
from copy import deepcopy

import torch
import torch.nn.functional as F
from torchmetrics.classification import MulticlassAUROC, MultilabelAUROC
from tqdm import tqdm

try:
    import wandb
except ImportError:
    wandb = None

from utils import compute_effective_rank, flush_internal_emb, save_internal_emb


class RankingTrainer:
    """Trainer for Generative Ranking (HSTU & SVAN)."""

    def __init__(
        self,
        model,
        train_loader,
        valid_loader,
        test_loader,
        all_item_feature,
        seq_involve_user,
        lr,
        num_epochs,
        device,
        early_stopping,
        save_internal_emb,
        use_wandb,
        multi_label,
    ):
        self.model = model
        self.train_loader = train_loader
        self.valid_loader = valid_loader
        self.test_loader = test_loader
        self.all_item_feature = all_item_feature
        self.seq_involve_user = seq_involve_user
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.98))
        self.num_epochs = num_epochs
        self.device = device
        self.early_stopping = early_stopping
        self.save_internal_emb = save_internal_emb
        self.use_wandb = use_wandb and (wandb is not None)
        self.multi_label = multi_label

    def train(self):
        logging.info("Start training...")
        self.model.train()
        for epoch in range(1, self.num_epochs + 1):
            train_pbar = tqdm(
                enumerate(self.train_loader),
                total=len(self.train_loader),
                desc=f"Epoch {epoch}",
            )
            loss_sum = 0.0
            for step, batch in train_pbar:
                loss, eff_rank = self._train_step(batch)
                if self.use_wandb:
                    wandb.log({"loss": loss, "effective_rank": eff_rank})
                loss_sum += loss
                if step % 50 == 0:
                    logging.info(f"Epoch {epoch}, Step {step}, Loss: {loss:.6f}")
                train_pbar.set_postfix({"loss": f"{loss:.4f}"})

            if self.save_internal_emb:
                flush_internal_emb(self.save_internal_emb, epoch=epoch)

            logging.info(
                f"Epoch {epoch}, Average Loss: {loss_sum / len(self.train_loader):.6f}"
            )

            val_macro_auc, val_logloss = self.evaluate(mode="validation")
            test_macro_auc, test_logloss = self.evaluate(mode="test")
            self.model.train()

            logging.info(
                f"Epoch {epoch} Validation | Macro AUC: {val_macro_auc:.6f}, LogLoss: {val_logloss:.6f}"
            )
            logging.info(
                f"Epoch {epoch} Test       | Macro AUC: {test_macro_auc:.6f}, LogLoss: {test_logloss:.6f}"
            )

            self.early_stopping(
                val_macro_auc,
                self.model,
                {
                    "best_macro_AUC": test_macro_auc,
                    "best_logloss": test_logloss,
                },
            )
            if self.use_wandb:
                log_dict = {
                    "epoch": epoch,
                    "val_macro_auc": val_macro_auc,
                    "test_macro_auc": test_macro_auc,
                    "val_logloss": val_logloss,
                    "test_logloss": test_logloss,
                }
                log_dict.update(self.early_stopping.best_test)
                wandb.log(log_dict)

            if self.early_stopping.early_stop:
                logging.info(f"Early stopping at epoch {epoch}")
                break

        logging.info(
            f"Best Test Results | Macro AUC: {self.early_stopping.best_test.get('best_macro_AUC', 0.0):.6f}, "
            f"LogLoss: {self.early_stopping.best_test.get('best_logloss', 0.0):.6f}"
        )

    def _loss(self, output_embeddings, supervision_ids, token_type, offset):
        output_embeddings = torch.ops.fbgemm.dense_to_jagged(
            output_embeddings, [offset]
        )[0]
        token_type = (
            torch.ops.fbgemm.dense_to_jagged(
                token_type.unsqueeze(-1).float(), [offset]
            )[0]
            .squeeze(1)
            .long()
        )
        supervision_ids = torch.ops.fbgemm.dense_to_jagged(
            supervision_ids.float(), [offset]
        )[0].long()

        filter_mask = (token_type == self.model.token_type_flag["item"]) | (
            token_type == self.model.token_type_flag["candidate_item"]
        )
        output_embeddings = output_embeddings[filter_mask]
        supervision_ids = supervision_ids[filter_mask]

        logits = self.model.clsfier(output_embeddings)
        if not self.multi_label:
            targets = supervision_ids.argmax(dim=-1)
            loss = F.cross_entropy(logits, targets)
        else:
            loss = F.binary_cross_entropy_with_logits(logits, supervision_ids.float())
        return loss

    def _build_seq_feat(self, seq, user_feature):
        if self.seq_involve_user:
            seq_for_feat = deepcopy(seq)
            seq_for_feat[:, 0] = 0
            seq_feat = self.all_item_feature[seq_for_feat]
            seq_feat[:, 0] = user_feature
        else:
            seq_feat = self.all_item_feature[seq]
        return seq_feat

    def _train_step(self, batch):
        _, seq, act, ts, pos, token_type, user_feature, seq_len = [
            x.to(self.device) for x in batch
        ]
        seq_feat = self._build_seq_feat(seq, user_feature)

        self.optimizer.zero_grad()
        seq_embeddings = self.model(seq, act, ts, token_type, seq_feat, seq_len)
        offset = torch.ops.fbgemm.asynchronous_complete_cumsum(seq_len)
        loss = self._loss(seq_embeddings, pos, token_type, offset)
        loss.backward()
        self.optimizer.step()

        eff_rank = compute_effective_rank(self.model.item_emb.weight.data).item()
        return loss.item(), eff_rank

    def evaluate(self, mode: str):
        logging.info(f"Start {mode} evaluation...")
        self.model.eval()

        if mode == "validation":
            loader = self.valid_loader
        elif mode == "test":
            loader = self.test_loader
        else:
            raise ValueError(f"Invalid evaluation mode: {mode}")

        all_logits = []
        all_labels = []
        with torch.no_grad():
            for batch in tqdm(loader, total=len(loader), desc=f"Eval ({mode})"):
                logits, labels = self._evaluate_step(batch)
                all_logits.append(logits.detach().cpu())
                all_labels.append(labels.detach().cpu())

        all_logits = torch.cat(all_logits, dim=0)
        all_labels = torch.cat(all_labels, dim=0)

        action_num = self.model.action_num
        if not self.multi_label:
            probs = torch.softmax(all_logits, dim=-1)
            macro_auc = (
                MulticlassAUROC(num_classes=action_num, average="macro")
                .forward(probs, all_labels.long())
                .item()
            )
            logloss = F.cross_entropy(all_logits, all_labels.long()).item()
        else:
            probs = torch.sigmoid(all_logits)
            macro_auc = (
                MultilabelAUROC(num_labels=action_num)
                .forward(probs, all_labels.int())
                .item()
            )
            logloss = F.binary_cross_entropy(probs, all_labels.float()).item()

        if self.save_internal_emb and self.model.ckpt_path is not None:
            flush_internal_emb(self.save_internal_emb, subdir=mode)

        return macro_auc, logloss

    def _evaluate_step(self, batch):
        _, seq, act, ts, pos, token_type, user_feature, seq_len = [
            x.to(self.device) for x in batch
        ]
        seq_feat = self._build_seq_feat(seq, user_feature)

        seq_embeddings, _ = self.model.predict(
            seq, act, ts, token_type, seq_feat, seq_len
        )
        offset = torch.ops.fbgemm.asynchronous_complete_cumsum(seq_len)

        output_embeddings = torch.ops.fbgemm.dense_to_jagged(
            seq_embeddings, [offset]
        )[0]
        token_type = (
            torch.ops.fbgemm.dense_to_jagged(
                token_type.unsqueeze(-1).float(), [offset]
            )[0]
            .squeeze(1)
            .long()
        )
        supervision_ids = torch.ops.fbgemm.dense_to_jagged(pos.float(), [offset])[
            0
        ].long()

        filter_mask = token_type == self.model.token_type_flag["candidate_item"]
        output_embeddings = output_embeddings[filter_mask]
        supervision_ids = supervision_ids[filter_mask]

        if self.save_internal_emb and self.model.ckpt_path is not None:
            save_internal_emb("cand_output_embeddings", output_embeddings)
            save_internal_emb("supervision_ids", supervision_ids)

        raw_logits = self.model.clsfier(output_embeddings)
        if not self.multi_label:
            positive_labels = supervision_ids.argmax(dim=-1).long()
        else:
            positive_labels = supervision_ids.float()
        return raw_logits, positive_labels
