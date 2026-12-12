"""Unit tests for deduplication, CV folds, emoji coordinate mapping, and tokenizer span alignment."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from transformers import AutoTokenizer

from src.data_utils import (
    align_target_to_tokens,
    create_stratified_group_folds,
    decode_span_from_tokens,
    deduplicate_train,
    format_dialogue_with_map,
    precompute_token_msg_ids,
)
from src.metrics import NONE_LABEL, VERTICALS, load_csv_strict

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


@pytest.fixture(scope="module")
def tokenizer():
    return AutoTokenizer.from_pretrained("deepvk/RuModernBERT-base")


def test_dedup_and_fold_balance() -> None:
    raw_df = load_csv_strict(DATA_DIR / "train.csv")
    dedup = deduplicate_train(raw_df)
    assert len(dedup) == 19863
    assert dedup["chat_id"].is_unique
    for conflict_id in ("14217036246", "28268150693", "37997838323"):
        assert conflict_id not in set(dedup["chat_id"])

    folded = create_stratified_group_folds(dedup, n_splits=5, seed=42, verbose=True)
    assert set(folded["fold"].unique()) == {0, 1, 2, 3, 4}

    fold_sizes = folded["fold"].value_counts()
    assert fold_sizes.max() - fold_sizes.min() < 200

    for vertical in VERTICALS:
        v_df = folded[folded["vertical"] == vertical]
        pos_per_fold = [
            int(((v_df["fold"] == f) & (v_df["target"] != NONE_LABEL)).sum())
            for f in range(5)
        ]
        assert min(pos_per_fold) > 0
        assert max(pos_per_fold) - min(pos_per_fold) <= 15


def test_emoji_and_russian_price_span_roundtrip(tokenizer) -> None:
    cases = [
        ("Goods", [{"side": False, "text": "За 12,5к заберу."}], "12,5к"),
        ("Goods", [{"side": False, "text": "Ну максимум 13 тысяч?"}], "13 тысяч"),
        ("Realty", [{"side": False, "text": "В пределах 2 000 000."}], "2 000 000"),
        ("Transport", [{"side": False, "text": "400\\uD83D\\uDE4F"}], "400"),
        ("Realty", [{"side": False, "text": "\\uD83E\\uDD1D2.2 заберу"}], "2.2"),
        ("Goods", [{"side": False, "text": "За 2000заберу"}], "2000"),
        ("Goods", [{"side": False, "text": "6т.р. или 25000р"}], "6т.р."),
        (
            "Services",
            [
                {"side": False, "text": "<IMAGE>"},
                {"side": False, "text": "<IMAGE>"},
                {"side": False, "text": "<IMAGE>"},
                {"side": True, "text": "7000 это максимум"},
            ],
            "7000",
        ),
    ]

    for vertical, msgs, target in cases:
        formatted = format_dialogue_with_map(json.dumps(msgs, ensure_ascii=False), vertical)
        enc = tokenizer(
            formatted["model_text"],
            return_offsets_mapping=True,
            truncation=True,
            max_length=1024,
        )
        offsets = enc["offset_mapping"]
        span = align_target_to_tokens(formatted, target, offsets)
        assert span is not None, f"Failed to align {target!r} in {formatted['model_text']!r}"
        decoded = decode_span_from_tokens(formatted, offsets, span[0], span[1])
        assert decoded == target

        msg_ids = precompute_token_msg_ids(formatted, offsets)
        assert msg_ids[span[0]] >= 0
        assert msg_ids[span[0]] == msg_ids[span[1]]


def test_no_buyer_forces_none(tokenizer) -> None:
    msgs = [{"side": True, "text": "Отдам за 5000"}]
    formatted = format_dialogue_with_map(json.dumps(msgs, ensure_ascii=False), "Goods")
    assert formatted["n_buyer"] == 0
    enc = tokenizer(formatted["model_text"], return_offsets_mapping=True, truncation=True, max_length=1024)
    assert decode_span_from_tokens(formatted, enc["offset_mapping"], 1, 2) == NONE_LABEL


def test_rejects_span_bridging_escaped_emoji(tokenizer) -> None:
    import numpy as np
    from src.model import decode_best_span

    msgs = [{"side": False, "text": "1.2\\uD83C\\uDF4B-1.3"}]
    formatted = format_dialogue_with_map(json.dumps(msgs, ensure_ascii=False), "Transport")
    enc = tokenizer(formatted["model_text"], return_offsets_mapping=True, truncation=True, max_length=1024)
    offsets = enc["offset_mapping"]
    msg_ids = precompute_token_msg_ids(formatted, offsets)

    # Locate tokens corresponding to '1.2' and '-1.3' around the escaped emoji token (-1)
    pos_tokens = [i for i, m in enumerate(msg_ids) if m == 0]
    assert len(pos_tokens) >= 2
    first_tok, last_tok = pos_tokens[0], pos_tokens[-1]
    assert any(m == -1 for m in msg_ids[first_tok : last_tok + 1])

    # Direct decode across synthetic emoji break must return NONE
    assert decode_span_from_tokens(formatted, offsets, first_tok, last_tok) == NONE_LABEL

    # Even if logits strongly favor first_tok start and last_tok end, decode_best_span must reject bridging
    seq_len = len(offsets)
    s_log = np.full(seq_len, -10.0, dtype=np.float32)
    e_log = np.full(seq_len, -10.0, dtype=np.float32)
    s_log[first_tok] = 10.0
    e_log[last_tok] = 10.0
    res = decode_best_span(s_log, e_log, 5.0, formatted, offsets, msg_ids)
    assert "\\u" not in res["pred_span"]
    assert "-" not in res["pred_span"]
    assert res["pred_span"] == "1"


def test_full_train_alignment_recovery(tokenizer) -> None:
    raw_df = load_csv_strict(DATA_DIR / "train.csv")
    dedup = deduplicate_train(raw_df)
    pos_df = dedup[dedup["target"] != NONE_LABEL]

    total = len(pos_df)
    aligned_exact = 0
    unaligned = 0

    texts = []
    formats = []
    targets = pos_df["target"].tolist()
    for vertical, payload_json in zip(pos_df["vertical"].tolist(), pos_df["payload"].tolist()):
        fmt = format_dialogue_with_map(payload_json, vertical)
        formats.append(fmt)
        texts.append(fmt["model_text"])

    encs = tokenizer(
        texts,
        return_offsets_mapping=True,
        truncation=True,
        max_length=1024,
    )

    for fmt, offsets, target in zip(formats, encs["offset_mapping"], targets):
        span = align_target_to_tokens(fmt, target, offsets)
        if span is None:
            unaligned += 1
            continue
        decoded = decode_span_from_tokens(fmt, offsets, span[0], span[1])
        if decoded == target:
            aligned_exact += 1

    recovery_rate = aligned_exact / total
    print(f"\nFull train round-trip exact recovery: {aligned_exact}/{total} ({recovery_rate:.4%}), unaligned={unaligned}")
    assert recovery_rate >= 0.995
