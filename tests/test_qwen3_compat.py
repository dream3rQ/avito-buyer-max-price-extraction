"""Compatibility & anti-thinking verification tests for Qwen3-8B-unsloth-bnb-4bit."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from src.llm_utils import build_chat_messages
from src.train_qwen_qlora import get_none_first_token_ids, load_qwen_qlora_model

MODEL_DIR = Path(__file__).resolve().parents[1] / "models" / "base_qwen3_8b_4bit"


@pytest.mark.skipif(not MODEL_DIR.exists(), reason="Local Qwen3-8B weights not present")
def test_qwen3_none_tokenization_and_special_tokens() -> None:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    assert isinstance(tok.eos_token_id, int)
    assert tok.pad_token_id is not None

    none_ids = get_none_first_token_ids(tok)
    assert len(none_ids) == 3
    for word in ("NONE", "none", "None"):
        ids = tok.encode(word, add_special_tokens=False)
        assert len(ids) == 1, f"Expected single token for {word}, got {ids}"
        assert ids[0] in none_ids

    distractors = ("N", "NO", "Нет", "Number", "1000", "500к")
    distractor_first_ids = {tok.encode(d, add_special_tokens=False)[0] for d in distractors}
    assert set(none_ids).isdisjoint(distractor_first_ids), (
        f"Collision between NONE tokens {none_ids} and distractors {distractor_first_ids}"
    )


@pytest.mark.skipif(not MODEL_DIR.exists(), reason="Local Qwen3-8B weights not present")
def test_qwen3_disable_thinking_template_and_generation() -> None:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    msgs = build_chat_messages("[B] 5000 заберу сегодня\n[S] Хорошо")
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    assert prompt.endswith("</think>\n\n"), f"Expected closed </think> block at end of prompt, got: {prompt[-40:]!r}"

    if not torch.cuda.is_available():
        return

    model, _ = load_qwen_qlora_model(str(MODEL_DIR), adapter_dir=None)
    try:
        model.eval()
        inputs = tok(prompt, return_tensors="pt").to("cuda")
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out_ids = model.generate(
                **inputs,
                max_new_tokens=16,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )
        gen_tokens = out_ids[0, inputs["input_ids"].shape[1] :].tolist()
        decoded = tok.decode(gen_tokens, skip_special_tokens=False)
        assert "<think>" not in decoded and "</think>" not in decoded, f"Thinking tokens leaked: {decoded!r}"
    finally:
        del model
        torch.cuda.empty_cache()
