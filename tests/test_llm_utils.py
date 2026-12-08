"""Unit tests for LLM prompt formatting, Head+Tail truncation, and hallucination-safe postprocessing."""

from __future__ import annotations

import json

from src.llm_utils import (
    SYSTEM_PROMPT,
    decode_escaped_for_llm,
    format_dialogue_for_llm,
    postprocess_llm_output,
    truncate_text_head_tail,
)
from src.metrics import NONE_LABEL


class _DummyTok:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [ord(c) for c in text]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return "".join(chr(i) for i in ids)


def test_decode_and_image_collapse() -> None:
    assert "🙏" in decode_escaped_for_llm("400\\uD83D\\uDE4F")
    msgs = [
        {"side": False, "text": "<IMAGE>"},
        {"side": False, "text": "<IMAGE>"},
        {"side": False, "text": "<IMAGE>"},
        {"side": False, "text": "За 12,5к заберу?"},
        {"side": True, "text": "Могу 14"},
    ]
    formatted, n_buyer = format_dialogue_for_llm(json.dumps(msgs, ensure_ascii=False), "Goods")
    assert n_buyer == 4
    assert "<IMAGE> x3" in formatted
    assert "Категория: Goods" in formatted
    assert "NONE" in SYSTEM_PROMPT


def test_head_tail_truncation() -> None:
    tok = _DummyTok()
    long_text = "HEAD_" + ("a" * 500) + "_TAIL"
    out = truncate_text_head_tail(long_text, tok, max_tokens=200, head_tokens=60)
    assert out.startswith("HEAD_")
    assert out.endswith("_TAIL")
    assert "\n...\n" in out


def test_postprocess_exact_recovery_and_rejection() -> None:
    msgs = [
        {"side": False, "text": "За 12,5к\xa0заберу?"},
        {"side": True, "text": "Нет, 14 000"},
    ]
    pj = json.dumps(msgs, ensure_ascii=False)

    assert postprocess_llm_output("12,5к", pj) == ("12,5к", "exact_buyer")
    assert postprocess_llm_output("NONE", pj) == (NONE_LABEL, "none")
    assert postprocess_llm_output("none", pj) == (NONE_LABEL, "none")
    assert postprocess_llm_output("За 12,5к?", pj) == ("12,5к", "recovered_buyer")
    assert postprocess_llm_output("12500", pj) == (NONE_LABEL, "hallucination_rejected")
    assert postprocess_llm_output("15 000\nпояснение", pj) == (NONE_LABEL, "hallucination_rejected")

    no_buyer_pj = json.dumps([{"side": True, "text": "Отдам за 5000"}], ensure_ascii=False)
    assert postprocess_llm_output("5000", no_buyer_pj) == (NONE_LABEL, "no_buyer")


def test_postprocess_rejects_partial_number_match() -> None:
    pj_12000 = json.dumps([{"side": False, "text": "За 12000 руб возьму"}], ensure_ascii=False)
    assert postprocess_llm_output("2000", pj_12000) == (NONE_LABEL, "hallucination_rejected")
    assert postprocess_llm_output("2000 руб", pj_12000) == (NONE_LABEL, "hallucination_rejected")

    pj_50000 = json.dumps([{"side": False, "text": "За 50000 заберу"}], ensure_ascii=False)
    assert postprocess_llm_output("500", pj_50000) == (NONE_LABEL, "hallucination_rejected")

    pj_range = json.dumps([{"side": False, "text": "Готов за 10-12к"}], ensure_ascii=False)
    assert postprocess_llm_output("12к", pj_range) == ("12к", "exact_buyer")

    pj_curr = json.dumps([{"side": False, "text": "Отдам 15000р"}], ensure_ascii=False)
    assert postprocess_llm_output("15000р", pj_curr) == ("15000р", "exact_buyer")
    assert postprocess_llm_output("15000", pj_curr) == ("15000", "exact_buyer")


class _ChatDummyTok(_DummyTok):
    eos_token_id = 0

    def apply_chat_template(self, msgs, tokenize: bool = False, add_generation_prompt: bool = True, **kwargs) -> str:
        return "\n".join(m["content"] for m in msgs)


def test_prepare_sft_records_drops_lost_target_on_truncation() -> None:
    import pandas as pd
    from src.train_qwen_qlora import prepare_sft_records

    tok = _ChatDummyTok()
    filler = "блабла " * 150  # ~1050 chars -> forces truncation at max_input_tokens=450 with head=320
    # 1) Price target lost inside truncated middle -> dropped when drop_lost_targets=True
    pj_lost = json.dumps(
        [
            {"side": False, "text": filler + " готов за 77777 " + filler},
            {"side": True, "text": "Нет"},
        ],
        ensure_ascii=False,
    )
    # 2) Price target in tail -> kept
    pj_tail = json.dumps(
        [
            {"side": False, "text": filler + filler + " готов за 88888"},
        ],
        ensure_ascii=False,
    )
    # 3) NONE target even when truncated -> kept
    pj_none = json.dumps(
        [
            {"side": False, "text": filler + filler + " какая крайняя цена?"},
        ],
        ensure_ascii=False,
    )
    df = pd.DataFrame(
        [
            {"chat_id": "1", "vertical": "Goods", "payload": pj_lost, "target": "77777"},
            {"chat_id": "2", "vertical": "Goods", "payload": pj_tail, "target": "88888"},
            {"chat_id": "3", "vertical": "Goods", "payload": pj_none, "target": NONE_LABEL},
        ]
    )
    kept_all = prepare_sft_records(df, tok, max_input_tokens=450, with_targets=True, drop_lost_targets=False)
    assert [r["chat_id"] for r in kept_all] == ["1", "2", "3"]

    filtered = prepare_sft_records(df, tok, max_input_tokens=450, with_targets=True, drop_lost_targets=True)
    assert [r["chat_id"] for r in filtered] == ["2", "3"]
