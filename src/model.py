"""Model architecture, vertical-weighted loss, and fast span decoder."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel

from src.data_utils import decode_span_from_tokens
from src.metrics import NONE_LABEL


class ModernBertPriceExtractor(nn.Module):
    """Joint span-extraction (start/end) and has-price binary classifier on RuModernBERT."""

    def __init__(
        self,
        model_name: str,
        dropout_prob: float = 0.1,
        from_config_only: bool = False,
    ) -> None:
        super().__init__()
        self.model_name = model_name
        if from_config_only:
            config = AutoConfig.from_pretrained(model_name, local_files_only=True)
            if hasattr(config, "reference_compile"):
                config.reference_compile = False
            self.encoder = AutoModel.from_config(config)
        else:
            self.encoder = AutoModel.from_pretrained(
                model_name,
                reference_compile=False,
            )
            config = self.encoder.config

        hidden_size = int(config.hidden_size)
        self.dropout = nn.Dropout(dropout_prob)
        self.qa_head = nn.Linear(hidden_size, 2)
        self.cls_head = nn.Linear(hidden_size, 1)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        seq = self.dropout(outputs.last_hidden_state)
        qa_logits = self.qa_head(seq)
        start_logits = qa_logits[..., 0]
        end_logits = qa_logits[..., 1]

        neg_inf = torch.tensor(-1e4, dtype=start_logits.dtype, device=start_logits.device)
        mask_bool = attention_mask == 0
        start_logits = start_logits.masked_fill(mask_bool, neg_inf)
        end_logits = end_logits.masked_fill(mask_bool, neg_inf)

        cls_logit = self.cls_head(seq[:, 0, :]).squeeze(-1)
        return start_logits, end_logits, cls_logit


def compute_weighted_loss(
    start_logits: torch.Tensor,
    end_logits: torch.Tensor,
    cls_logit: torch.Tensor,
    start_pos: torch.Tensor,
    end_pos: torch.Tensor,
    has_price: torch.Tensor,
    sample_weights: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    """Compute vertical-weighted joint QA + CLS loss (equal weight for price & NONE per vertical)."""
    qa_ce = nn.CrossEntropyLoss(reduction="none", ignore_index=-100)
    qa_loss = 0.5 * (
        qa_ce(start_logits.float(), start_pos) + qa_ce(end_logits.float(), end_pos)
    )
    bce = nn.BCEWithLogitsLoss(reduction="none")
    cls_loss = bce(cls_logit.float(), has_price.float())

    weights = valid_mask.float() * sample_weights.float()
    total_loss = (qa_loss + cls_loss) * weights
    return total_loss.sum() / weights.sum().clamp(min=1.0)


def decode_best_span(
    start_logits: np.ndarray,
    end_logits: np.ndarray,
    cls_logit: float,
    formatted: dict[str, Any],
    offsets: list[tuple[int, int]],
    token_msg_ids: list[int],
    max_span_tokens: int = 16,
    top_k_candidates: int = 5,
) -> dict[str, Any]:
    """Decode highest-scoring single-message span and confidence score."""
    cls_val = float(cls_logit)
    seq_len = min(len(offsets), len(start_logits), len(token_msg_ids))

    if formatted["n_buyer"] == 0 or seq_len <= 1:
        return {
            "pred_span": NONE_LABEL,
            "qa_margin": -20.0,
            "cls_logit": cls_val,
            "score": -20.0,
            "p_has_price": 0.0,
        }

    s_np = start_logits[:seq_len].astype(np.float32, copy=False)
    e_np = end_logits[:seq_len].astype(np.float32, copy=False)
    msg_arr = np.asarray(token_msg_ids[:seq_len], dtype=np.int32)
    null_score = float(s_np[0] + e_np[0])

    # Collect valid single-message (i, j) span scores up to max_span_tokens
    cand_scores: list[np.ndarray] = []
    cand_i: list[np.ndarray] = []
    cand_j: list[np.ndarray] = []

    max_w = min(max_span_tokens, seq_len - 1)
    running_valid = msg_arr[1:] >= 0
    for width in range(max_w):
        if width > 0:
            running_valid = running_valid[:-1] & (msg_arr[1 + width :] == msg_arr[1 : seq_len - width])
        if not np.any(running_valid):
            break
        i_idx = np.arange(1, seq_len - width, dtype=np.int32)[running_valid]
        j_idx = i_idx + width
        sc = s_np[i_idx] + e_np[j_idx]
        cand_scores.append(sc)
        cand_i.append(i_idx)
        cand_j.append(j_idx)

    if not cand_scores:
        return {
            "pred_span": NONE_LABEL,
            "qa_margin": -20.0,
            "cls_logit": cls_val,
            "score": -20.0,
            "p_has_price": 0.0,
        }

    all_scores = np.concatenate(cand_scores)
    all_i = np.concatenate(cand_i)
    all_j = np.concatenate(cand_j)

    k = min(top_k_candidates, len(all_scores))
    if k == len(all_scores):
        order = np.argsort(-all_scores)
    else:
        part = np.argpartition(-all_scores, k - 1)[:k]
        order = part[np.argsort(-all_scores[part])]

    chosen_span = NONE_LABEL
    chosen_score = float(all_scores[order[0]])
    for idx in order:
        span_text = decode_span_from_tokens(formatted, offsets, int(all_i[idx]), int(all_j[idx]))
        if span_text != NONE_LABEL:
            chosen_span = span_text
            chosen_score = float(all_scores[idx])
            break

    if chosen_span == NONE_LABEL:
        return {
            "pred_span": NONE_LABEL,
            "qa_margin": -20.0,
            "cls_logit": cls_val,
            "score": -20.0,
            "p_has_price": 0.0,
        }

    qa_margin = chosen_score - null_score
    score = 0.5 * qa_margin + 0.5 * cls_val
    clipped = max(-50.0, min(50.0, score))
    p_has_price = 1.0 / (1.0 + math.exp(-clipped))

    return {
        "pred_span": chosen_span,
        "qa_margin": qa_margin,
        "cls_logit": cls_val,
        "score": score,
        "p_has_price": p_has_price,
    }
