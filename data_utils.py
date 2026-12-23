import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader


def get_ranking_data(
    data_dir,
    maxlen,
    action_num,
    seq_involve_user,
    seq_involve_action,
    candidate_num,
    batch_size,
):
    """Load dataset and partition into 70% train / 10% valid / 20% test."""
    dataset = GenRankingDataset(
        data_dir=data_dir,
        maxlen=maxlen,
        candidate_num=candidate_num,
        action_num=action_num,
        seq_involve_user=seq_involve_user,
        seq_involve_action=seq_involve_action,
    )

    n_total = len(dataset)
    n_train = int(n_total * 0.7)
    n_valid = int(n_total * 0.1)

    train_dataset = torch.utils.data.Subset(dataset, list(range(0, n_train)))
    valid_dataset = torch.utils.data.Subset(
        dataset, list(range(n_train, n_train + n_valid))
    )
    test_dataset = torch.utils.data.Subset(
        dataset, list(range(n_train + n_valid, n_total))
    )

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=0
    )
    valid_loader = DataLoader(
        valid_dataset, batch_size=batch_size, shuffle=False, num_workers=0
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False, num_workers=0
    )

    logging.info(f"Train dataset size: {len(train_dataset)}")
    logging.info(f"Valid dataset size: {len(valid_dataset)}")
    logging.info(f"Test dataset size: {len(test_dataset)}")

    return (
        train_loader,
        valid_loader,
        test_loader,
        dataset.usernum,
        dataset.itemnum,
        dataset.user_feat_info,
        dataset.item_feat_info,
        dataset.max_feat_field_num,
        dataset.token_type_flag,
        dataset.item_feature,
    )


class GenRankingDataset(torch.utils.data.Dataset):
    """Sequential dataset for generative ranking with interleaved item and action tokens.

    Expected files under `data_dir`:
      - `seq_ratings_data.pkl`: DataFrame with columns ["user_id", "item_ids", "timestamps", "actions"]
      - `items.csv`: Item table containing at least `item_id` (1-indexed)
      - `users.csv`: User table containing at least `user_id` (1-indexed)
    """

    def __init__(
        self,
        data_dir,
        maxlen,
        candidate_num,
        action_num,
        seq_involve_user=False,
        seq_involve_action=True,
    ):
        super().__init__()
        self.data_dir = Path(data_dir)
        self.candidate_num = candidate_num
        self.maxlen = maxlen
        self.action_num = action_num
        self.seq_involve_user = seq_involve_user
        self.seq_involve_action = seq_involve_action

        self._load_data()
        self.itemnum = len(self.item_feature)
        self.usernum = len(self.user_feature)
        self._init_feat_info()

        self.token_type_flag = {
            "user": 1,
            "item": 2,
            "action": 3,
            "candidate_item": 4,
            "candidate_action": 5,
        }

    def _load_data(self):
        select_cols = ["user_id", "item_ids", "timestamps", "actions"]
        self.seq_data = pd.read_pickle(self.data_dir / "seq_ratings_data.pkl")
        self.seq_data = self.seq_data[select_cols]

        original_len = len(self.seq_data)
        self.seq_data = self.seq_data[
            self.seq_data["item_ids"].map(len) >= self.candidate_num
        ].reset_index(drop=True)
        logging.info(
            f"Filtered sequences < {self.candidate_num}. "
            f"Size changed from {original_len} to {len(self.seq_data)}"
        )

        self.item_feature = pd.read_csv(self.data_dir / "items.csv")
        self.user_feature = pd.read_csv(self.data_dir / "users.csv")

    def _init_feat_info(self):
        self.user_feat_info = {}
        self.item_feat_info = {}
        for col in self.user_feature.columns:
            if col != "user_id":
                self.user_feat_info[col] = int(self.user_feature[col].max())
        for col in self.item_feature.columns:
            if col not in ("item_id", "caption_reid"):
                self.item_feat_info[col] = int(self.item_feature[col].max())
        self.max_feat_field_num = max(
            len(self.user_feat_info), len(self.item_feat_info)
        )

    def _feat_formater(self, feat_series, token_type):
        feat_list = [0] * self.max_feat_field_num
        if token_type == self.token_type_flag["user"]:
            for feat_idx, feat_name in enumerate(self.user_feat_info.keys()):
                feat_list[feat_idx] = feat_series[feat_name].item()
        elif token_type == self.token_type_flag["item"]:
            for feat_idx, feat_name in enumerate(self.item_feat_info.keys()):
                feat_list[feat_idx] = feat_series[feat_name].item()
        return feat_list

    def _organize_seq_w_action(
        self, user_feat, user_id, item_seq, action_seq, all_timestamps
    ):
        ext_user_sequence = []
        user_feature = np.array(
            self._feat_formater(user_feat, self.token_type_flag["user"])
        )
        if self.seq_involve_user:
            ext_user_sequence.append((user_id, None, all_timestamps[0]))

        for item_id, action, timestamp in zip(item_seq, action_seq, all_timestamps):
            ext_user_sequence.append((item_id, action, timestamp))

        # Truncate to fit interleaved [item, action] tokens within maxlen
        if len(ext_user_sequence) > self.maxlen / 2:
            if self.seq_involve_user:
                trunc_point = int(-self.maxlen / 2) + 1
                ext_user_sequence = [ext_user_sequence[0]] + ext_user_sequence[
                    trunc_point:
                ]
            else:
                trunc_point = int(-self.maxlen / 2)
                ext_user_sequence = ext_user_sequence[trunc_point:]

        seq = np.zeros([self.maxlen], dtype=np.int32)
        pos = np.zeros([self.maxlen, self.action_num], dtype=np.int32)
        act = np.zeros([self.maxlen, self.action_num], dtype=np.int32)
        ts = np.zeros([self.maxlen], dtype=np.int32)
        token_type = np.zeros([self.maxlen], dtype=np.int32)

        if self.seq_involve_user:
            seq_len = (len(ext_user_sequence) - 1) * 2 + 1
        else:
            seq_len = len(ext_user_sequence) * 2

        # Right-padding: item at index (action_idx - 1), action at index action_idx
        cand_start_idx = len(ext_user_sequence) - self.candidate_num
        for i, (tok_id, action_id, timestamp) in enumerate(ext_user_sequence):
            if action_id is None and self.seq_involve_user:
                seq[0] = tok_id
                token_type[0] = self.token_type_flag["user"]
                ts[0] = timestamp
                continue

            action_idx = 2 * i if self.seq_involve_user else 2 * i + 1
            if action_idx >= self.maxlen:
                break

            act[action_idx] = action_id
            ts[action_idx] = timestamp
            seq[action_idx - 1] = tok_id
            ts[action_idx - 1] = timestamp

            if i < cand_start_idx:
                token_type[action_idx] = self.token_type_flag["action"]
                token_type[action_idx - 1] = self.token_type_flag["item"]
            else:
                token_type[action_idx] = self.token_type_flag["candidate_action"]
                token_type[action_idx - 1] = self.token_type_flag["candidate_item"]

            pos[action_idx - 1] = action_id

        return seq, act, ts, pos, token_type, user_feature, seq_len

    def _organize_seq_wo_action(
        self, user_feat, user_id, item_seq, action_seq, all_timestamps
    ):
        ext_user_sequence = []
        user_feature = np.array(
            self._feat_formater(user_feat, self.token_type_flag["user"])
        )
        if self.seq_involve_user:
            ext_user_sequence.append((user_id, None, all_timestamps[0]))

        for item_id, action, timestamp in zip(item_seq, action_seq, all_timestamps):
            ext_user_sequence.append((item_id, action, timestamp))

        if len(ext_user_sequence) > self.maxlen:
            if self.seq_involve_user:
                ext_user_sequence = [ext_user_sequence[0]] + ext_user_sequence[
                    -self.maxlen + 1 :
                ]
            else:
                ext_user_sequence = ext_user_sequence[-self.maxlen :]

        seq = np.zeros([self.maxlen], dtype=np.int32)
        pos = np.zeros([self.maxlen, self.action_num], dtype=np.int32)
        act = np.zeros([self.maxlen, self.action_num], dtype=np.int32)
        ts = np.zeros([self.maxlen], dtype=np.int32)
        token_type = np.zeros([self.maxlen], dtype=np.int32)

        seq_len = len(ext_user_sequence)
        cand_start_idx = len(ext_user_sequence) - self.candidate_num

        for i, (tok_id, action_id, timestamp) in enumerate(ext_user_sequence):
            seq[i] = tok_id
            ts[i] = timestamp

            if i == 0 and self.seq_involve_user:
                token_type[i] = self.token_type_flag["user"]
            else:
                if i < cand_start_idx:
                    token_type[i] = self.token_type_flag["item"]
                else:
                    token_type[i] = self.token_type_flag["candidate_item"]
                pos[i] = action_id

        return seq, act, ts, pos, token_type, user_feature, seq_len

    def __getitem__(self, uid):
        user_record = self.seq_data.iloc[uid]
        user_id = user_record["user_id"].item()
        user_feat = self.user_feature.iloc[user_id - 1]
        item_seq = user_record["item_ids"]
        action_seq = user_record["actions"]
        all_timestamps = user_record["timestamps"]
        if isinstance(all_timestamps[0], str):
            all_timestamps = [
                int(time.mktime(time.strptime(x, "%Y-%m-%d %H:%M:%S")))
                for x in all_timestamps
            ]

        if self.seq_involve_action:
            return (
                user_id,
                *self._organize_seq_w_action(
                    user_feat, user_id, item_seq, action_seq, all_timestamps
                ),
            )
        else:
            return (
                user_id,
                *self._organize_seq_wo_action(
                    user_feat, user_id, item_seq, action_seq, all_timestamps
                ),
            )

    def __len__(self):
        return len(self.seq_data)
