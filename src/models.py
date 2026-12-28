from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import transformers
from peft import LoraConfig, get_peft_model
from transformers.modeling_outputs import TokenClassifierOutput
from utils import (
    TASK_CONFIG_BY_ID,
    TASK_HEAD_CONFIGS,
    VHH_TOKEN_START_INDEX,
    create_encoder,
    detect_lora_target_modules,
    BCEWithLogitsLossIgnore,
    ResidualBlock,
)


class UnifiedModel(nn.Module):
    """
    多任务 VHH encoder：
    - Task token (位置 1) -> task embedding（可选）
    - Antigen token (位置 2，可选) -> 抗原 embedding
    - VHH 区域从 VHH_TOKEN_START_INDEX 开始做 mean pooling
    - 每个 task_id 对应一个 head（sequence / token）
    """

    def __init__(
        self,
        palm_type: str,
        tokenizer: transformers.PreTrainedTokenizer,
        ag_dim: int = 1280,
        use_lora: bool = False,
        use_task_emb: bool = True,
        ag_pre: bool = True,
        use_dora: bool = True,
    ):
        super().__init__()

        self.accepts_loss_kwargs = False
        self.ag_dim = ag_dim
        self.use_task_emb = use_task_emb
        self.ag_pre = ag_pre

        self.palm, self.vhh_dim = create_encoder(palm_type)
        self.palm.resize_token_embeddings(len(tokenizer))
        for p in self.palm.parameters():
            p.requires_grad = False

        if use_lora:
            lora_config = LoraConfig(
                r=8,
                lora_alpha=16,
                lora_dropout=0.1,
                bias="none",
                task_type="FEATURE_EXTRACTION",
                target_modules=detect_lora_target_modules(self.palm),
                use_dora=use_dora,
            )
            self.palm = get_peft_model(self.palm, lora_config)
            # print
            print("Applied LoRA to model. Trainable parameters:")
            for name, param in self.palm.named_parameters():
                if param.requires_grad:
                    print(f"  {name}: {param.shape}")

        # 任务 embedding（只使用 task_id）
        self.num_tasks = max(c.task_id for c in TASK_HEAD_CONFIGS) + 1
        self.task_embed = nn.Embedding(self.num_tasks, self.vhh_dim)
        self.vhh_dim_ln = nn.LayerNorm(self.vhh_dim)

        seq_non_ag_dim = self.vhh_dim * (2 if use_task_emb else 1)
        seq_ag_dim = self.vhh_dim * (3 if use_task_emb else 2)

        # 抗原编码到与 VHH 同维度,如果输入是0， 输出也会是0
        self.ag_embed = nn.Sequential(
            nn.Linear(self.ag_dim, self.vhh_dim, bias=False),
            nn.GELU(),
            nn.Linear(self.vhh_dim, self.vhh_dim, bias=False),
        )

        self.seq_ag_mlp = nn.Sequential(
            nn.LayerNorm(seq_ag_dim),
            nn.Dropout(0.1),
            nn.Linear(seq_ag_dim, 1024),
            nn.GELU(),
        )
        self.seq_non_ag_mlp = nn.Sequential(
            nn.LayerNorm(seq_non_ag_dim),
            nn.Dropout(0.1),
            nn.Linear(seq_non_ag_dim, 1024),
            nn.GELU(),
        )

        # 各任务 head
        self.heads = nn.ModuleDict()
        self.task_output_dims: Dict[int, int] = {}

        self.vocab_size = len(tokenizer)
        for cfg in TASK_HEAD_CONFIGS:
            out_dim = self._infer_output_dim(cfg)
            self.task_output_dims[cfg.task_id] = out_dim

            if cfg.head_type == "sequence":
                self.heads[str(cfg.task_id)] = nn.Sequential(
                    nn.Dropout(0.1),
                    nn.Linear(1024, 512),
                    nn.GELU(),
                    nn.Dropout(0.1),
                    nn.Linear(512, out_dim),
                )
            else:
                token_in_dim = self.vhh_dim + (
                    self.vhh_dim if cfg.requires_antigen else 0
                )
                self.heads[str(cfg.task_id)] = nn.Sequential(
                    ResidualBlock(token_in_dim),
                    ResidualBlock(token_in_dim),
                    ResidualBlock(token_in_dim),
                    nn.Linear(token_in_dim, out_dim),
                )

        self.max_task_out_dim = max(self.task_output_dims.values())

        requires_antigen = [False] * self.num_tasks
        for cfg in TASK_HEAD_CONFIGS:
            requires_antigen[cfg.task_id] = cfg.requires_antigen
        self.register_buffer(
            "task_requires_antigen",
            torch.as_tensor(requires_antigen, dtype=torch.bool),
            persistent=False,
        )

        self.bce = BCEWithLogitsLossIgnore(ignore_index=-100)
        self.ce = nn.CrossEntropyLoss(ignore_index=-100)
        self.mse = nn.SmoothL1Loss(beta=1.0)
        self.loss_fns = {
            "binary": self.bce,
            "multiclass": self.ce,
            "mlm": self.ce,
            "regression": self.mse,
        }

    def _infer_output_dim(self, cfg) -> int:
        if cfg.problem_type == "mlm":
            return self.vocab_size
        if cfg.num_labels is None:
            raise ValueError(f"Task {cfg.name} needs num_labels for token-level head.")
        return cfg.num_labels

    def _build_inputs(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        task_ids: torch.Tensor,
        antigen_embeddings: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        attention_mask = attention_mask.clone()
        token_emb = self.palm.get_input_embeddings()(input_ids).clone()

        if self.use_task_emb:
            token_emb[:, 1, :] = self.vhh_dim_ln(self.task_embed(task_ids))
        else:
            token_emb[:, 1, :] = 0.0
            attention_mask[:, 1] = 0

        requires_antigen = self.task_requires_antigen[task_ids].to(
            device=input_ids.device
        )
        ag_vec = self.vhh_dim_ln(self.ag_embed(antigen_embeddings))
        if self.ag_pre:
            token_emb[:, 2, :] = ag_vec.masked_fill(~requires_antigen[:, None], 0.0)
            attention_mask[:, 2] = attention_mask[:, 2] * requires_antigen.long()
        else:
            token_emb[:, 2, :] = 0.0
            attention_mask[:, 2] = 0

        return attention_mask, token_emb, ag_vec

    def _pool_vhh(
        self, hidden: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        start = VHH_TOKEN_START_INDEX
        if hidden.size(1) <= start:
            raise ValueError("Sequence too short: no VHH region.")
        # With right padding, only residues have a valid successor before padding.
        vhh_hidden = hidden[:, start:-1, :]
        vhh_mask = attention_mask[:, start + 1:].float()
        denom = vhh_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        return (vhh_hidden * vhh_mask.unsqueeze(-1)).sum(dim=1) / denom

    def _compute_loss(
        self,
        cfg,
        logits: torch.Tensor,
        target: Optional[torch.Tensor],
        out_dim: int,
    ) -> Optional[torch.Tensor]:
        if target is None:
            return None
        if cfg.problem_type in {"binary", "regression"}:
            logits_view = logits.reshape(-1)
            target_view = target.reshape(-1).float()
            return self.loss_fns[cfg.problem_type](logits_view, target_view)
        if cfg.problem_type in {"multiclass", "mlm"}:
            logits_view = logits.reshape(-1, out_dim)
            target_view = target.reshape(-1).long()
            return self.loss_fns[cfg.problem_type](logits_view, target_view)
        raise ValueError(f"Unsupported problem type: {cfg.problem_type}")

    def _run_task_head(
        self,
        cfg,
        task_key: str,
        idxs: torch.Tensor,
        hidden: torch.Tensor,
        task_cls: Optional[torch.Tensor],
        antigen_cls: torch.Tensor,
        vhh_vec: torch.Tensor,
        labels: Optional[torch.Tensor],
        full_logits: torch.Tensor,
        out_dim: int,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if cfg.head_type == "token":
            labels_group = labels[idxs] if labels is not None else None
            hidden_group = hidden[idxs]
            if cfg.requires_antigen:
                pooled_ag = antigen_cls[idxs].unsqueeze(1).expand_as(hidden_group)
                token_features = torch.cat([hidden_group, pooled_ag], dim=-1)
            else:
                token_features = hidden_group
            logits = self.heads[task_key](token_features)
            full_logits[idxs, :, :out_dim] = logits.float()
            return logits, labels_group

        labels_group = labels[idxs, 0] if labels is not None else None
        feat_parts = []
        if self.use_task_emb:
            feat_parts.append(task_cls[idxs])
        if cfg.requires_antigen:
            feat_parts.append(antigen_cls[idxs])
        feat_parts.append(vhh_vec[idxs])
        feat = torch.cat(feat_parts, dim=-1)
        seq_mlp = self.seq_ag_mlp if cfg.requires_antigen else self.seq_non_ag_mlp
        seq_hidden = seq_mlp(feat)
        logits = self.heads[task_key](seq_hidden)
        full_logits[idxs, 0, :out_dim] = logits.float()
        return logits, labels_group

    def forward(
        self,
        input_ids: torch.Tensor = None,
        task_ids: Optional[Union[torch.Tensor, List[int]]] = None,
        attention_mask: Optional[torch.Tensor] = None,
        antigen_embeddings: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        if task_ids is None:
            raise ValueError("task_ids is required for UnifiedModel.")
        attention_mask, token_emb, ag_vec = self._build_inputs(
            input_ids=input_ids,
            attention_mask=attention_mask,
            task_ids=task_ids,
            antigen_embeddings=antigen_embeddings,
        )
        B, L = input_ids.shape
        hidden = self.palm(inputs_embeds=token_emb, attention_mask=attention_mask)
        hidden = hidden.last_hidden_state

        task_cls = hidden[:, 1, :] if self.use_task_emb else None
        antigen_cls = hidden[:, 2, :] if self.ag_pre else ag_vec

        vhh_vec = self._pool_vhh(hidden, attention_mask)

        full_logits = token_emb.new_zeros((B, L, self.max_task_out_dim)).float()
        total_loss = None
        for task_id in task_ids.unique():
            cfg = TASK_CONFIG_BY_ID[int(task_id)]
            out_dim = self.task_output_dims[int(task_id)]
            idxs = (task_ids == task_id).nonzero(as_tuple=True)[0]
            task_key = str(int(task_id))
            logits, labels_group = self._run_task_head(
                cfg=cfg,
                task_key=task_key,
                idxs=idxs,
                hidden=hidden,
                task_cls=task_cls,
                antigen_cls=antigen_cls,
                vhh_vec=vhh_vec,
                labels=labels,
                full_logits=full_logits,
                out_dim=out_dim,
            )
            loss = self._compute_loss(cfg, logits, labels_group, out_dim)
            # assert len(task_ids.unique()) == 1
            if len(task_ids.unique()) == 1:
                return TokenClassifierOutput(loss=loss, logits=full_logits)
            if loss is not None:
                task_weight = cfg.loss_weight if cfg.loss_weight is not None else 1.0
                weight = float(idxs.numel()) / float(B)
                weighted_loss = loss * weight * task_weight
                total_loss = (
                    weighted_loss if total_loss is None else total_loss + weighted_loss
                )

        return TokenClassifierOutput(loss=total_loss, logits=full_logits)
