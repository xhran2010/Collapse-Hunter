import math
from typing import Callable, Dict, Optional

import torch
import torch.nn.functional as F

from utils import create_candidate_mask, fetch_act_func, save_internal_emb


class RelativeBucketedTimeAndPositionBasedBias(torch.nn.Module):
    """Bucketizes timespans based on ts(next-item) - ts(current-item) and relative positions."""

    def __init__(
        self,
        max_seq_len: int,
        num_buckets: int,
        bucketization_fn: Callable[[torch.Tensor], torch.Tensor],
    ) -> None:
        super().__init__()
        self._max_seq_len: int = max_seq_len
        self._ts_w = torch.nn.Parameter(
            torch.empty(num_buckets + 1).normal_(mean=0, std=0.02),
        )
        self._pos_w = torch.nn.Parameter(
            torch.empty(2 * max_seq_len - 1).normal_(mean=0, std=0.02),
        )
        self._num_buckets: int = num_buckets
        self._bucketization_fn: Callable[[torch.Tensor], torch.Tensor] = (
            bucketization_fn
        )

    def forward(self, all_timestamps: torch.Tensor) -> torch.Tensor:
        """
        Args:
            all_timestamps: (B, N).
        Returns:
            (B, N, N).
        """
        B = all_timestamps.size(0)
        N = self._max_seq_len
        t = F.pad(self._pos_w[: 2 * N - 1], [0, N]).repeat(N)
        t = t[..., :-N].reshape(1, N, 3 * N - 2)
        r = (2 * N - 1) // 2

        ext_timestamps = torch.cat(
            [all_timestamps, all_timestamps[:, N - 1 : N]], dim=1
        )
        bucketed_timestamps = torch.clamp(
            self._bucketization_fn(
                ext_timestamps[:, 1:].unsqueeze(2) - ext_timestamps[:, :-1].unsqueeze(1)
            ),
            min=0,
            max=self._num_buckets,
        ).detach()
        rel_pos_bias = t[:, :, r:-r]
        rel_ts_bias = torch.index_select(
            self._ts_w, dim=0, index=bucketed_timestamps.view(-1)
        ).view(B, N, N)
        return rel_pos_bias + rel_ts_bias


class SequentialTransductionUnit(torch.nn.Module):
    """HSTU block supporting Selective Value Nonlinearity (SVAN) across directional channels."""

    def __init__(
        self,
        embedding_dim: int,
        linear_hidden_dim: int,
        attention_dim: int,
        dropout_ratio: float,
        attn_dropout_ratio: float,
        num_heads: int,
        activation_config: Dict,
        dot_u: bool = True,
        pre_dot_u: bool = False,
        minimal_activation: bool = False,
        relative_attention_bias_module: Optional[
            RelativeBucketedTimeAndPositionBasedBias
        ] = None,
        normalization: str = "rel_bias",
        epsilon: float = 1e-6,
        save_internal_emb: str = "",
        ckpt_path: Optional[str] = None,
    ) -> None:
        super().__init__()
        self._embedding_dim: int = embedding_dim
        self._linear_dim: int = linear_hidden_dim
        self._attention_dim: int = attention_dim
        self._dropout_ratio: float = dropout_ratio
        self._attn_dropout_ratio: float = attn_dropout_ratio
        self._num_heads: int = num_heads
        self._rel_attn_bias = relative_attention_bias_module
        self._normalization: str = normalization
        self._minimal_activation: bool = minimal_activation
        self._uvqk: torch.nn.Parameter = torch.nn.Parameter(
            torch.empty(
                (
                    embedding_dim,
                    linear_hidden_dim * 2 * num_heads
                    + attention_dim * 2 * num_heads,
                )
            ).normal_(mean=0, std=0.02),
        )
        self._activation_config: Dict = activation_config
        self._dot_u = dot_u
        self._pre_dot_u = pre_dot_u
        self._o = torch.nn.Linear(
            in_features=linear_hidden_dim * num_heads,
            out_features=embedding_dim,
        )
        torch.nn.init.xavier_uniform_(self._o.weight)
        self._eps: float = epsilon
        self._save_internal_emb: str = save_internal_emb
        self._ckpt_path: Optional[str] = ckpt_path

    def _norm_input(self, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(x, normalized_shape=[self._embedding_dim], eps=self._eps)

    def _norm_attn_output(self, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(
            x, normalized_shape=[self._linear_dim * self._num_heads], eps=self._eps
        )

    def _svan_attention(
        self,
        num_heads: int,
        attention_dim: int,
        linear_dim: int,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        u: torch.Tensor,
        padded_token_type: torch.Tensor,
        x_offsets: torch.Tensor,
        all_timestamps: Optional[torch.Tensor],
        invalid_attn_mask: torch.Tensor,
        rel_attn_bias,
    ) -> torch.Tensor:
        """Attention with Selective Value Nonlinearity (SVAN) over directional channels:
        action->item (a2i), item->item (i2i), action->action (a2a), item->action (i2a).
        """
        B: int = x_offsets.size(0) - 1
        n: int = invalid_attn_mask.size(-1)
        device = q.device

        padded_q = torch.ops.fbgemm.jagged_to_padded_dense(
            values=q, offsets=[x_offsets], max_lengths=[n], padding_value=0.0
        ).view(B, n, num_heads, attention_dim)
        padded_k = torch.ops.fbgemm.jagged_to_padded_dense(
            values=k, offsets=[x_offsets], max_lengths=[n], padding_value=0.0
        ).view(B, n, num_heads, attention_dim)
        padded_v = torch.ops.fbgemm.jagged_to_padded_dense(
            values=v, offsets=[x_offsets], max_lengths=[n], padding_value=0.0
        ).view(B, n, num_heads, linear_dim)
        padded_u = torch.ops.fbgemm.jagged_to_padded_dense(
            values=u, offsets=[x_offsets], max_lengths=[n], padding_value=0.0
        ).view(B, n, num_heads, linear_dim)

        # Token type masks: item={2, 4 (candidate)}, action={3, 5 (candidate)}
        is_item = torch.logical_or(padded_token_type == 2, padded_token_type == 4)
        is_action = torch.logical_or(padded_token_type == 3, padded_token_type == 5)

        # Directional interaction channel masks of shape (B, 1, N, N)
        cond_q_a_kv_i = (
            (is_action.unsqueeze(2) & is_item.unsqueeze(1))
            .unsqueeze(1)
            .to(padded_v.dtype)
        )
        cond_q_i_kv_a = (
            (is_item.unsqueeze(2) & is_action.unsqueeze(1))
            .unsqueeze(1)
            .to(padded_v.dtype)
        )
        cond_q_a_kv_a = (
            (is_action.unsqueeze(2) & is_action.unsqueeze(1))
            .unsqueeze(1)
            .to(padded_v.dtype)
        )
        cond_q_i_kv_i = (
            (is_item.unsqueeze(2) & is_item.unsqueeze(1))
            .unsqueeze(1)
            .to(padded_v.dtype)
        )

        q_base, k_base, v_base, u_base = padded_q, padded_k, padded_v, padded_u
        qk_act_fn = fetch_act_func(
            self._activation_config["qk_act_func"], attention_dim, device
        )
        v_act_fn = fetch_act_func(
            self._activation_config["v_act_func"], linear_dim, device
        )
        q_act = qk_act_fn(q_base)
        k_act = qk_act_fn(k_base)
        v_act = v_act_fn(v_base)
        u_act = v_act_fn(u_base)

        if self._activation_config["keep_qk"] == "keep":
            qk_attn = torch.einsum("bnhd,bmhd->bhnm", q_act, k_act)
        elif self._activation_config["keep_qk"] == "freeze":
            qk_attn = torch.einsum("bnhd,bmhd->bhnm", q_base, k_base)
        else:
            raise ValueError(
                f"Invalid keep_qk setting: {self._activation_config['keep_qk']}"
            )

        if all_timestamps is not None and rel_attn_bias is not None:
            qk_attn = qk_attn + rel_attn_bias(all_timestamps).unsqueeze(1)

        if self._activation_config["attn_func"] != "softmax":
            qk_attn = (
                fetch_act_func(
                    self._activation_config["attn_func"], attention_dim, device
                )(qk_attn)
                / n
            )
        else:
            qk_attn = torch.where(invalid_attn_mask.unsqueeze(1).bool(), qk_attn, -1e9)
            qk_attn = F.softmax(qk_attn / math.sqrt(attention_dim), dim=-1)

        if invalid_attn_mask.dim() == 2:
            qk_attn = qk_attn * invalid_attn_mask.unsqueeze(0).unsqueeze(0)
        elif invalid_attn_mask.dim() == 3:
            qk_attn = qk_attn * invalid_attn_mask.unsqueeze(1)

        # Select which directional channels receive nonlinear value activation
        keep_v = self._activation_config.get("keep_v", "auto")
        if keep_v == "keep":
            v_act_strategy = torch.ones_like(cond_q_a_kv_i)
        elif keep_v == "freeze":
            v_act_strategy = torch.zeros_like(cond_q_a_kv_i)
        else:
            v_act_strategy = torch.zeros_like(cond_q_a_kv_i)
            if self._activation_config["v_a2i_channel"]:
                v_act_strategy = torch.maximum(v_act_strategy, cond_q_a_kv_i)
            if self._activation_config["v_i2i_channel"]:
                v_act_strategy = torch.maximum(v_act_strategy, cond_q_i_kv_i)
            if self._activation_config["v_a2a_channel"]:
                v_act_strategy = torch.maximum(v_act_strategy, cond_q_a_kv_a)
            if self._activation_config["v_i2a_channel"]:
                v_act_strategy = torch.maximum(v_act_strategy, cond_q_i_kv_a)

        if self._pre_dot_u and self._dot_u:
            term1 = torch.einsum("bhnm,bmhd->bnhd", qk_attn, v_base) * u_act
            term3 = (
                torch.einsum("bhnm,bmhd->bnhd", qk_attn * v_act_strategy, v_act - v_base)
                * u_act
            )
            attn_out_pad = term1 + term3
        else:
            base_out = torch.einsum("bhnm,bmhd->bnhd", qk_attn, v_base)
            corr_out = torch.einsum(
                "bhnm,bmhd->bnhd", qk_attn * v_act_strategy, v_act - v_base
            )
            attn_out_pad = base_out + corr_out

        attn_output = torch.ops.fbgemm.dense_to_jagged(
            attn_out_pad.reshape(B, n, num_heads * linear_dim),
            [x_offsets],
        )[0]
        return attn_output

    def _hstu_attention(
        self,
        num_heads: int,
        attention_dim: int,
        linear_dim: int,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        x_offsets: torch.Tensor,
        all_timestamps: Optional[torch.Tensor],
        invalid_attn_mask: torch.Tensor,
        rel_attn_bias,
    ) -> torch.Tensor:
        """Standard HSTU pointwise aggregated attention."""
        B: int = x_offsets.size(0) - 1
        n: int = invalid_attn_mask.size(-1)

        padded_q = torch.ops.fbgemm.jagged_to_padded_dense(
            values=q, offsets=[x_offsets], max_lengths=[n], padding_value=0.0
        )
        padded_k = torch.ops.fbgemm.jagged_to_padded_dense(
            values=k, offsets=[x_offsets], max_lengths=[n], padding_value=0.0
        )

        qk_attn = torch.einsum(
            "bnhd,bmhd->bhnm",
            padded_q.view(B, n, num_heads, attention_dim),
            padded_k.view(B, n, num_heads, attention_dim),
        )
        if all_timestamps is not None and rel_attn_bias is not None:
            qk_attn = qk_attn + rel_attn_bias(all_timestamps).unsqueeze(1)
        qk_attn = (
            F.silu(qk_attn) / n if self._activation_config["coef"] else qk_attn / n
        )
        if invalid_attn_mask.dim() == 2:
            invalid_attn_mask = invalid_attn_mask.unsqueeze(0).unsqueeze(0)
        elif invalid_attn_mask.dim() == 3:
            invalid_attn_mask = invalid_attn_mask.unsqueeze(1)
        qk_attn = qk_attn * invalid_attn_mask
        attn_output = torch.ops.fbgemm.dense_to_jagged(
            torch.einsum(
                "bhnm,bmhd->bnhd",
                qk_attn,
                torch.ops.fbgemm.jagged_to_padded_dense(v, [x_offsets], [n]).reshape(
                    B, n, num_heads, linear_dim
                ),
            ).reshape(B, n, num_heads * linear_dim),
            [x_offsets],
        )[0]
        return attn_output

    def _activation(
        self, x: torch.Tensor, token_type: torch.Tensor, key: str
    ) -> torch.Tensor:
        if self._activation_config[key]:
            if (
                self._activation_config["user"]
                and self._activation_config["item"]
                and self._activation_config["action"]
            ):
                x = F.silu(x)
            else:
                if self._activation_config["user"]:
                    x = torch.where(token_type.unsqueeze(1) == 1, F.silu(x), x)
                if self._activation_config["item"]:
                    x = torch.where(
                        (token_type.unsqueeze(1) == 2)
                        | (token_type.unsqueeze(1) == 4),
                        F.silu(x),
                        x,
                    )
                if self._activation_config["action"]:
                    x = torch.where(
                        (token_type.unsqueeze(1) == 3)
                        | (token_type.unsqueeze(1) == 5),
                        F.silu(x),
                        x,
                    )
        return x

    def forward(
        self,
        x: torch.Tensor,
        x_offsets: torch.Tensor,
        token_type: torch.Tensor,
        all_timestamps: Optional[torch.Tensor],
        invalid_attn_mask: torch.Tensor,
        block_idx: int,
    ) -> torch.Tensor:
        n: int = invalid_attn_mask.size(-1)
        normed_x = self._norm_input(x)
        batched_mm_output = torch.mm(normed_x, self._uvqk)

        u, v, q, k = torch.split(
            batched_mm_output,
            [
                self._linear_dim * self._num_heads,
                self._linear_dim * self._num_heads,
                self._attention_dim * self._num_heads,
                self._attention_dim * self._num_heads,
            ],
            dim=1,
        )

        if (
            (not self.training)
            and self._save_internal_emb
            and (self._ckpt_path is not None)
        ):
            save_internal_emb(
                f"v_block_{block_idx}",
                torch.ops.fbgemm.jagged_to_padded_dense(
                    values=v,
                    offsets=[x_offsets],
                    max_lengths=[n],
                    padding_value=0.0,
                ),
            )
            save_internal_emb(
                f"u_block_{block_idx}",
                torch.ops.fbgemm.jagged_to_padded_dense(
                    values=u,
                    offsets=[x_offsets],
                    max_lengths=[n],
                    padding_value=0.0,
                ),
            )

        if self._minimal_activation:
            padded_token_type = (
                torch.ops.fbgemm.jagged_to_padded_dense(
                    values=token_type.unsqueeze(1).float(),
                    offsets=[x_offsets],
                    max_lengths=[n],
                    padding_value=0.0,
                )
                .squeeze(-1)
                .long()
            )
            attn_output = self._svan_attention(
                num_heads=self._num_heads,
                attention_dim=self._attention_dim,
                linear_dim=self._linear_dim,
                q=q,
                k=k,
                v=v,
                u=u,
                padded_token_type=padded_token_type,
                x_offsets=x_offsets,
                all_timestamps=all_timestamps,
                invalid_attn_mask=invalid_attn_mask,
                rel_attn_bias=self._rel_attn_bias,
            )
        else:
            q = self._activation(q, token_type, "q")
            k = self._activation(k, token_type, "k")
            v = self._activation(v, token_type, "v")
            attn_output = self._hstu_attention(
                num_heads=self._num_heads,
                attention_dim=self._attention_dim,
                linear_dim=self._linear_dim,
                q=q,
                k=k,
                v=v,
                x_offsets=x_offsets,
                all_timestamps=all_timestamps,
                invalid_attn_mask=invalid_attn_mask,
                rel_attn_bias=self._rel_attn_bias,
            )

        u = self._activation(u, token_type, "u")

        if self._pre_dot_u or not self._dot_u:
            o_input = self._norm_attn_output(attn_output)
        else:
            o_input = u * self._norm_attn_output(attn_output)

        new_outputs = self._o(
            F.dropout(
                o_input,
                p=self._dropout_ratio,
                training=self.training,
            )
        )
        if self._activation_config["ffn"]:
            new_outputs = F.silu(new_outputs)

        new_outputs += x

        if (
            (not self.training)
            and self._save_internal_emb
            and (self._ckpt_path is not None)
        ):
            save_internal_emb(
                f"input_emb_block_{block_idx + 1}",
                torch.ops.fbgemm.jagged_to_padded_dense(
                    values=new_outputs,
                    offsets=[x_offsets],
                    max_lengths=[n],
                    padding_value=0.0,
                ),
            )

        return new_outputs


class HSTU(torch.nn.Module):
    """HSTU / SVAN backbone for Generative Ranking."""

    def __init__(
        self,
        user_num: int,
        item_num: int,
        action_num: int,
        user_feat_info: Dict[str, int],
        item_feat_info: Dict[str, int],
        token_type_flag: Dict[str, int],
        max_feat_field_num: int,
        args,
    ):
        super().__init__()
        self.user_num = user_num
        self.item_num = item_num
        self.action_num = action_num
        self.dev = args.device
        self.maxlen = args.maxlen
        self.hidden_units = args.hidden_units
        self.token_type_flag = token_type_flag
        self.max_feat_field_num = max_feat_field_num
        self.seq_involve_action = args.seq_involve_action
        self.seq_involve_user = args.seq_involve_user
        self.use_features = args.use_features
        self.user_embedding_norm = args.user_embedding_norm
        self._eps = 1e-6
        self.save_internal_emb = args.save_internal_emb
        self.ckpt_path = args.ckpt_path

        self.item_emb = torch.nn.Embedding(
            self.item_num + 1, args.hidden_units, padding_idx=0
        )
        self.user_emb = torch.nn.Embedding(
            self.user_num + 1, args.hidden_units, padding_idx=0
        )
        self.action_emb = torch.nn.Embedding(self.action_num, args.hidden_units)
        self.no_action_emb = torch.nn.Parameter(torch.zeros(1, args.hidden_units))
        self.pos_emb = torch.nn.Embedding(
            args.maxlen + 1, args.hidden_units, padding_idx=0
        )
        self.register_buffer(
            "_attn_mask",
            torch.triu(
                torch.ones((self.maxlen, self.maxlen), dtype=torch.bool),
                diagonal=1,
            ),
        )

        self.sparse_emb = torch.nn.ModuleDict()
        self.emb_dropout = torch.nn.Dropout(p=args.dropout_rate)

        self.user_feat_info = user_feat_info
        self.item_feat_info = item_feat_info
        self._init_feat_emb_table()

        self.userdnn = torch.nn.Linear(args.hidden_units, args.hidden_units)
        self.userdnn.bias.data.zero_()
        self.itemdnn = torch.nn.Linear(args.hidden_units, args.hidden_units)
        self.itemdnn.bias.data.zero_()

        self.clsfier = torch.nn.Sequential(
            torch.nn.Linear(args.hidden_units, args.hidden_units),
            torch.nn.ReLU(),
            torch.nn.Linear(args.hidden_units, self.action_num),
        )

        activation_config = {
            "user": args.user_qkv_linear_activation,
            "item": args.item_qkv_linear_activation,
            "action": args.action_qkv_linear_activation,
            "coef": args.coef_linear_activation,
            "ffn": args.ffn_linear_activation,
            "q": args.q_linear_activation,
            "k": args.k_linear_activation,
            "v": args.v_linear_activation,
            "u": args.u_linear_activation,
            "keep_v": args.keep_v_act,
            "keep_qk": args.keep_qk_act,
            "qk_act_func": args.qk_act_func,
            "v_act_func": args.v_act_func,
            "attn_func": args.attn_func,
            "v_a2i_channel": args.v_a2i_channel,
            "v_i2i_channel": args.v_i2i_channel,
            "v_a2a_channel": args.v_a2a_channel,
            "v_i2a_channel": args.v_i2a_channel,
        }

        self.hstu_units = torch.nn.ModuleList(
            [
                SequentialTransductionUnit(
                    embedding_dim=args.hidden_units,
                    linear_hidden_dim=args.hidden_units,
                    attention_dim=args.hidden_units,
                    activation_config=activation_config,
                    dot_u=args.dot_u,
                    pre_dot_u=args.pre_dot_u,
                    minimal_activation=args.minimal_activation,
                    num_heads=args.num_heads,
                    save_internal_emb=args.save_internal_emb,
                    ckpt_path=args.ckpt_path,
                    relative_attention_bias_module=(
                        RelativeBucketedTimeAndPositionBasedBias(
                            max_seq_len=args.maxlen,
                            num_buckets=128,
                            bucketization_fn=lambda x: (
                                torch.log(torch.abs(x).clamp(min=1)) / 0.301
                            ).long(),
                        )
                        if args.enable_relative_attention_bias
                        else None
                    ),
                    dropout_ratio=args.dropout_rate,
                    attn_dropout_ratio=args.dropout_rate,
                )
                for _ in range(args.num_blocks)
            ]
        )
        self._init_params()

    def _init_params(self):
        for _, param in self.named_parameters():
            try:
                torch.nn.init.xavier_normal_(param.data)
            except ValueError:
                pass

        self.pos_emb.weight.data[0, :] = 0
        self.item_emb.weight.data[0, :] = 0
        self.user_emb.weight.data[0, :] = 0
        for k in self.sparse_emb:
            self.sparse_emb[k].weight.data[0, :] = 0

    def _init_feat_emb_table(self):
        for feat_name, feat_num in self.user_feat_info.items():
            self.sparse_emb[feat_name] = torch.nn.Embedding(
                feat_num + 1, self.hidden_units, padding_idx=0
            )
        for feat_name, feat_num in self.item_feat_info.items():
            self.sparse_emb[feat_name] = torch.nn.Embedding(
                feat_num + 1, self.hidden_units, padding_idx=0
            )

    def select_feat(self, seq_feature, feat_idx, token_type, valid_token_type):
        mask = token_type == valid_token_type
        return seq_feature[:, :, feat_idx] * mask

    def fetch_token_emb(self, seq, act, token_type, feature_array):
        item_mask = (token_type == self.token_type_flag["item"]) | (
            token_type == self.token_type_flag["candidate_item"]
        )
        item_embedding = self.item_emb(torch.where(item_mask, seq, 0))
        if self.seq_involve_user:
            user_embedding = self.user_emb(
                torch.where(token_type == self.token_type_flag["user"], seq, 0)
            )

        if self.seq_involve_action:
            action_embedding = torch.matmul(act.float(), self.action_emb.weight)
            no_action_index = (token_type == self.token_type_flag["action"]) & (
                torch.sum(action_embedding, dim=2) == 0
            )
            action_embedding[no_action_index] = self.no_action_emb.squeeze(0)
            all_action_emb = action_embedding
        else:
            all_action_emb = torch.zeros_like(item_embedding)

        if self.use_features:
            item_feat_list = [item_embedding]
            for feat_idx, feat_name in enumerate(self.item_feat_info):
                item_feat = self.select_feat(
                    feature_array, feat_idx, token_type, self.token_type_flag["item"]
                ) + self.select_feat(
                    feature_array,
                    feat_idx,
                    token_type,
                    self.token_type_flag["candidate_item"],
                )
                item_feat_list.append(self.sparse_emb[feat_name](item_feat))
            all_item_emb = torch.relu(
                self.itemdnn(torch.stack(item_feat_list, dim=2).sum(dim=2))
            )

            if self.seq_involve_user:
                user_feat_list = [user_embedding]
                for feat_idx, feat_name in enumerate(self.user_feat_info):
                    user_feat_list.append(
                        self.sparse_emb[feat_name](
                            self.select_feat(
                                feature_array,
                                feat_idx,
                                token_type,
                                self.token_type_flag["user"],
                            )
                        )
                    )
                all_user_emb = torch.relu(
                    self.userdnn(torch.stack(user_feat_list, dim=2).sum(dim=2))
                )
            else:
                all_user_emb = torch.zeros_like(item_embedding)
        else:
            all_item_emb = item_embedding
            all_user_emb = (
                user_embedding
                if self.seq_involve_user
                else torch.zeros_like(item_embedding)
            )

        return all_item_emb + all_user_emb + all_action_emb

    def encode_seq(self, log_seqs, act_seq, ts_seq, token_type, seq_feature, seq_len):
        batch_size, maxlen = log_seqs.shape

        seq_emb = self.fetch_token_emb(log_seqs, act_seq, token_type, seq_feature)

        if (not self.training) and self.save_internal_emb:
            save_internal_emb("input_emb_block_0", seq_emb)

        seq_emb = seq_emb * (self.hidden_units**0.5) + self.pos_emb(
            torch.arange(maxlen, device=log_seqs.device)
            .unsqueeze(0)
            .repeat(batch_size, 1)
        )
        seq_emb = self.emb_dropout(seq_emb)

        valid_mask = (token_type != 0).unsqueeze(-1).float()
        seq_emb *= valid_mask

        x_offsets = torch.ops.fbgemm.asynchronous_complete_cumsum(seq_len)
        seq_emb = torch.ops.fbgemm.dense_to_jagged(seq_emb, [x_offsets])[0]
        jagged_token_type = (
            torch.ops.fbgemm.dense_to_jagged(
                token_type.unsqueeze(-1).float(), [x_offsets]
            )[0]
            .squeeze(1)
            .long()
        )

        causal_mask = 1.0 - self._attn_mask.to(seq_emb.dtype)
        cand_mask = create_candidate_mask(token_type, self.token_type_flag)
        attn_mask = causal_mask.unsqueeze(0) * cand_mask

        for layer_idx, layer in enumerate(self.hstu_units):
            seq_emb = layer(
                x=seq_emb,
                x_offsets=x_offsets,
                token_type=jagged_token_type,
                all_timestamps=ts_seq,
                invalid_attn_mask=attn_mask,
                block_idx=layer_idx,
            )

        seq_emb = torch.ops.fbgemm.jagged_to_padded_dense(
            values=seq_emb,
            offsets=[x_offsets],
            max_lengths=[maxlen],
            padding_value=0.0,
        )

        if self.training and self.save_internal_emb:
            save_internal_emb("token_type_train", token_type)

        if (not self.training) and self.save_internal_emb:
            save_internal_emb("output_emb", seq_emb)
            save_internal_emb("token_type", token_type)

        if self.user_embedding_norm == "l2_norm":
            seq_emb = seq_emb / torch.clamp(
                torch.linalg.norm(seq_emb, ord=None, dim=-1, keepdim=True),
                min=self._eps,
            )
        elif self.user_embedding_norm == "layer_norm":
            seq_emb = F.layer_norm(
                seq_emb,
                normalized_shape=(self.hidden_units,),
                eps=self._eps,
            )

        return seq_emb

    def get_current_embeddings(
        self,
        lengths: torch.Tensor,
        encoded_embeddings: torch.Tensor,
    ) -> torch.Tensor:
        B, N, D = encoded_embeddings.size()
        flattened_offsets = (lengths - 1) + torch.arange(
            start=0, end=B, step=1, dtype=lengths.dtype, device=lengths.device
        ) * N
        return encoded_embeddings.reshape(-1, D)[flattened_offsets, :].reshape(B, D)

    def forward(self, log_seqs, act_seq, ts_seq, token_type, seq_feature, seq_len):
        return self.encode_seq(
            log_seqs, act_seq, ts_seq, token_type, seq_feature, seq_len
        )

    def predict(self, log_seqs, act_seq, ts_seq, token_type, seq_feature, seq_len):
        seq_embeddings = self.encode_seq(
            log_seqs, act_seq, ts_seq, token_type, seq_feature, seq_len
        )
        current_embeddings = self.get_current_embeddings(seq_len, seq_embeddings)
        return seq_embeddings, current_embeddings
