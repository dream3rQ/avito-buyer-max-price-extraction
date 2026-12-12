"""Prompt formatting, Head+Tail truncation, and exact-substring postprocessing for Qwen QLoRA."""

from __future__ import annotations

import json
import re
import unicodedata
from typing import Any

from src.metrics import NONE_LABEL

SYSTEM_PROMPT = (
    "Извлеки максимальную цену, которую покупатель [B] готов заплатить по диалогу на Авито "
    "(точный фрагмент текста без предлогов и ?, либо NONE). "
    "Если [B] назвал несколько цен — выбери максимум; для диапазона — верхнюю границу. "
    "Учитывай предложение [B], даже если [S] отказался. "
    "Игнорируй цену только от [S], скидки, доставку, доплату при обмене, залог/ЖКУ/комиссию, "
    "кредит/доход, пробег/площадь/дату и продажу своего товара скупщику."
)

_SURROGATE_RE = re.compile(r"\\u([dD][89abAB][0-9a-fA-F]{2})\\u([dD][c-fC-F][0-9a-fA-F]{2})")
_SINGLE_U_RE = re.compile(r"\\u([0-9a-fA-F]{4})")
_IMAGE_PLACEHOLDER = "<IMAGE>"
_LEADING_PREPOSITIONS = ("за ", "до ", "максимум ", "около ", "бюджет ", "по ")


def _is_ctrl_char(ch: str) -> bool:
    return ch in ("\n", "\r", "\x1d") or unicodedata.category(ch) == "Cc"


def _boundaries_ok(text: str, pos: int, end_pos: int, query: str) -> bool:
    """Prevent partial-number ('2000' in '12000') and partial-word ('сто' in 'настоящий') matches."""
    if pos > 0:
        prev_ch = text[pos - 1]
        if query[0].isdigit() and prev_ch.isdigit():
            return False
        if query[0].isalpha() and prev_ch.isalpha():
            return False
    if end_pos < len(text):
        next_ch = text[end_pos]
        if query[-1].isdigit() and next_ch.isdigit():
            return False
        if query[-1].isalpha() and next_ch.isalpha():
            return False
    return True


def decode_escaped_for_llm(text: str) -> str:
    """Decode escaped \\uXXXX emojis and normalize control characters for readable LLM input."""
    out: list[str] = []
    pos = 0
    n = len(text)
    while pos < n:
        m_surr = _SURROGATE_RE.match(text, pos)
        if m_surr:
            hi = int(m_surr.group(1), 16)
            lo = int(m_surr.group(2), 16)
            cp = 0x10000 + ((hi - 0xD800) << 10) + (lo - 0xDC00)
            out.append(f" {chr(cp)} ")
            pos = m_surr.end()
            continue

        m_u = _SINGLE_U_RE.match(text, pos)
        if m_u:
            code = int(m_u.group(1), 16)
            if 0xD800 <= code <= 0xDFFF:
                out.append(" ")
            else:
                ch_u = chr(code)
                out.append(" " if unicodedata.category(ch_u) == "Cc" else f" {ch_u} ")
            pos = m_u.end()
            continue

        ch = text[pos]
        if ch == "\n":
            out.append("\n")
        elif unicodedata.category(ch) == "Cc":
            out.append(" ")
        else:
            out.append(ch)
        pos += 1
    return "".join(out)


def format_dialogue_for_llm(payload_json: str, vertical: str) -> tuple[str, int]:
    """Format Avito JSON dialogue with collapsed <IMAGE> runs and decoded emojis."""
    msgs: list[dict[str, Any]] = json.loads(payload_json)
    n_buyer = sum(1 for m in msgs if not m["side"])

    lines: list[str] = [f"Категория: {vertical}"]
    n_msgs = len(msgs)
    idx = 0
    while idx < n_msgs:
        msg = msgs[idx]
        tag = "[B]" if not msg["side"] else "[S]"
        if msg["text"].strip() == _IMAGE_PLACEHOLDER:
            j = idx + 1
            while j < n_msgs and msgs[j]["side"] == msg["side"] and msgs[j]["text"].strip() == _IMAGE_PLACEHOLDER:
                j += 1
            cnt = j - idx
            if cnt >= 2:
                lines.append(f"{tag} {_IMAGE_PLACEHOLDER} x{cnt}")
                idx = j
                continue
        decoded = decode_escaped_for_llm(msg["text"]).strip()
        lines.append(f"{tag} {decoded}")
        idx += 1

    return "\n".join(lines), n_buyer


def truncate_text_head_tail(
    text: str,
    tokenizer: Any,
    max_tokens: int = 1280,
    head_tokens: int = 320,
) -> str:
    """Keep head (e.g. Services form) + tail (final offers) when dialogue exceeds max_tokens."""
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) <= max_tokens:
        return text
    tail_tokens = max(64, max_tokens - head_tokens - 6)
    head_text = tokenizer.decode(ids[:head_tokens], skip_special_tokens=True)
    tail_text = tokenizer.decode(ids[-tail_tokens:], skip_special_tokens=True)
    return f"{head_text}\n...\n{tail_text}"


def build_chat_messages(dialogue_text: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": dialogue_text},
    ]


def _find_case_ws_normalized_span(orig_text: str, query: str) -> str | None:
    """Safely recover exact original substring matching query modulo case and whitespace runs."""
    q_norm = " ".join(query.lower().split())
    if not q_norm:
        return None

    # Build normalized string with map back to original indices
    norm_chars: list[str] = []
    orig_positions: list[int] = []
    prev_space = True
    for idx, ch in enumerate(orig_text):
        if ch.isspace():
            if not prev_space:
                norm_chars.append(" ")
                orig_positions.append(idx)
            prev_space = True
        else:
            norm_chars.append(ch.lower())
            orig_positions.append(idx)
            prev_space = False

    norm_str = "".join(norm_chars).strip()
    if not norm_str:
        return None

    # Re-align stripping leading spaces from norm_chars if any
    start_trim = 0
    while start_trim < len(norm_chars) and norm_chars[start_trim] == " ":
        start_trim += 1
    norm_str = "".join(norm_chars[start_trim:]).rstrip()
    orig_positions = orig_positions[start_trim : start_trim + len(norm_str)]

    q_len = len(q_norm)
    pos = norm_str.find(q_norm)
    best_slice: str | None = None
    while pos != -1:
        end_pos = pos + q_len
        if _boundaries_ok(norm_str, pos, end_pos, q_norm):
            orig_s = orig_positions[pos]
            orig_e = orig_positions[end_pos - 1] + 1
            cand = orig_text[orig_s:orig_e].strip()
            if cand and not any(_is_ctrl_char(c) for c in cand):
                best_slice = cand
        pos = norm_str.find(q_norm, pos + 1)
    return best_slice


def _find_exact_span_digit_safe(msgs: list[dict[str, Any]], query: str) -> tuple[int, int, int] | None:
    """Find exact substring in messages while forbidding partial-number and partial-word matches."""
    if not query:
        return None
    for side_val in (False, True):
        best: tuple[int, int, int] | None = None
        for msg_idx, msg in enumerate(msgs):
            if bool(msg.get("side")) != side_val:
                continue
            text = str(msg.get("text", "") or "")
            pos = text.find(query)
            while pos != -1:
                end_pos = pos + len(query)
                if _boundaries_ok(text, pos, end_pos, query):
                    best = (msg_idx, pos, end_pos)
                pos = text.find(query, pos + 1)
        if best is not None:
            return best
    return None


def postprocess_llm_output(raw_pred: str, payload_json: str) -> tuple[str, str]:
    """Validate and ground raw LLM generation strictly to an exact message substring or 'NONE'."""
    msgs: list[dict[str, Any]] = json.loads(payload_json)
    n_buyer = sum(1 for m in msgs if not m["side"])
    if n_buyer == 0:
        return NONE_LABEL, "no_buyer"

    first_line = ""
    for line in raw_pred.splitlines():
        cleaned_line = "".join(c for c in line if not _is_ctrl_char(c)).strip()
        if cleaned_line:
            first_line = cleaned_line
            break

    if not first_line:
        return NONE_LABEL, "none"

    stripped_wrap = first_line.strip("\"'`«»").strip()
    if first_line.upper() == NONE_LABEL or stripped_wrap.upper() == NONE_LABEL:
        return NONE_LABEL, "none"

    # Strip accidental trailing '?' and stacked leading prepositions ("максимум до ", "за ", etc.)
    def _strip_rules(s: str) -> str:
        cur = s.rstrip("?").strip()
        changed = True
        while changed:
            changed = False
            low = cur.lower()
            for pref in _LEADING_PREPOSITIONS:
                if low.startswith(pref):
                    cur = cur[len(pref) :].strip()
                    changed = True
                    break
        return cur.rstrip("?").strip()

    cleaned_cands = [_strip_rules(first_line), _strip_rules(stripped_wrap), first_line, stripped_wrap]

    # 1. Exact substring check with digit + alpha boundary guard
    for cand in dict.fromkeys(c for c in cleaned_cands if c):
        hit = _find_exact_span_digit_safe(msgs, cand)
        if hit is not None:
            msg_idx, s, e = hit
            exact = msgs[msg_idx]["text"][s:e].strip()
            if exact and not any(_is_ctrl_char(c) for c in exact):
                was_cleaned = cand != first_line and cand != stripped_wrap
                side_tag = "buyer" if not msgs[msg_idx]["side"] else "seller"
                mode = f"{'recovered' if was_cleaned else 'exact'}_{side_tag}"
                return exact, mode

    # 2. Safe case/whitespace-normalized recovery
    for cand in dict.fromkeys(c for c in cleaned_cands if c):
        for side_val, mode_name in ((False, "recovered_buyer"), (True, "recovered_seller")):
            best_rec: str | None = None
            for msg in msgs:
                if msg["side"] != side_val:
                    continue
                rec = _find_case_ws_normalized_span(msg["text"], cand)
                if rec is not None:
                    best_rec = rec
            if best_rec is not None:
                return best_rec, mode_name

    return NONE_LABEL, "hallucination_rejected"
