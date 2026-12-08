"""Data preprocessing, deduplication, CV splitting, and exact char-to-token span mapping."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from typing import Any

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.metrics import NONE_LABEL, VERTICALS

_SURROGATE_RE = re.compile(r"\\u([dD][89abAB][0-9a-fA-F]{2})\\u([dD][c-fC-F][0-9a-fA-F]{2})")
_SINGLE_U_RE = re.compile(r"\\u([0-9a-fA-F]{4})")
_IMAGE_PLACEHOLDER = "<IMAGE>"


def _is_ctrl_char(ch: str) -> bool:
    return ch in ("\n", "\r", "\x1d") or unicodedata.category(ch) == "Cc"


def deduplicate_train(df: pd.DataFrame) -> pd.DataFrame:
    """Deduplicate train.csv: drop conflicting chat_ids entirely, keep 1 row for consistent duplicates."""
    target_nunique = df.groupby("chat_id")["target"].nunique()
    conflict_ids = set(target_nunique[target_nunique > 1].index.tolist())
    cleaned = df[~df["chat_id"].isin(conflict_ids)].copy()
    cleaned = cleaned.drop_duplicates(subset=["chat_id"], keep="first").reset_index(drop=True)
    if not cleaned["chat_id"].is_unique:
        raise ValueError("deduplicate_train failed to produce unique chat_id values")
    return cleaned


def _normalize_buyer_text(payload_json: str) -> str:
    msgs = json.loads(payload_json)
    buyer_parts = [m["text"] for m in msgs if not m["side"]]
    return " ".join(" ".join(buyer_parts).lower().split())


def create_stratified_group_folds(
    df: pd.DataFrame,
    n_splits: int = 5,
    seed: int = 42,
    short_len_thresh: int = 40,
    verbose: bool = True,
) -> pd.DataFrame:
    """Create balanced 5-fold StratifiedGroupKFold without merging short templates into huge groups."""
    out = df.copy().reset_index(drop=True)
    strat_labels = (out["vertical"] + "_" + (out["target"] != NONE_LABEL).astype(int).astype(str)).tolist()

    groups: list[str] = []
    for cid, payload_json in zip(out["chat_id"].tolist(), out["payload"].tolist()):
        norm_buyer = _normalize_buyer_text(payload_json)
        if len(norm_buyer) < short_len_thresh:
            groups.append(f"cid_{cid}")
        else:
            digest = hashlib.md5(norm_buyer.encode("utf-8")).hexdigest()
            groups.append(f"bhash_{digest}")

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=False)
    folds = [-1] * len(out)
    for fold_idx, (_, val_idx) in enumerate(sgkf.split(out, strat_labels, groups)):
        for i in val_idx:
            folds[i] = fold_idx

    if any(f < 0 for f in folds):
        raise RuntimeError("Some rows were not assigned a fold")
    out["fold"] = folds

    # Verify zero group leakage across folds
    group_fold_map: dict[str, set[int]] = {}
    for g, f in zip(groups, folds):
        group_fold_map.setdefault(g, set()).add(f)
    leaked_groups = [g for g, fs in group_fold_map.items() if len(fs) > 1]
    if leaked_groups:
        raise RuntimeError(f"Group leakage detected across folds: {len(leaked_groups)} groups")

    if verbose:
        print("=== 5-Fold StratifiedGroupKFold Balance ===")
        header = f"{'Fold':>4} | {'Total':>6} | " + " | ".join(f"{v:>12}" for v in VERTICALS)
        print(header)
        print("-" * len(header))
        for f in range(n_splits):
            sub = out[out["fold"] == f]
            parts = []
            for v in VERTICALS:
                vsub = sub[sub["vertical"] == v]
                pos = int((vsub["target"] != NONE_LABEL).sum())
                parts.append(f"{len(vsub):>4} ({pos:>3}+)")
            print(f"{f:>4} | {len(sub):>6} | " + " | ".join(parts))

    return out


def format_dialogue_with_map(payload_json: str, vertical: str) -> dict[str, Any]:
    """Format dialogue into model text with consecutive <IMAGE> collapse, emoji separation, and exact char map."""
    msgs: list[dict[str, Any]] = json.loads(payload_json)
    n_buyer = sum(1 for m in msgs if not m["side"])

    model_chars: list[str] = []
    char_map: list[tuple[int, int, int]] = []
    orig_to_model: dict[tuple[int, int], int] = {}

    def emit_synthetic(text: str) -> None:
        for ch in text:
            model_chars.append(ch)
            char_map.append((-1, -1, -1))

    emit_synthetic(f"Категория: {vertical}\n")

    n_msgs = len(msgs)
    idx = 0
    first_emitted = True
    while idx < n_msgs:
        msg = msgs[idx]
        side_tag = "[B]" if not msg["side"] else "[S]"

        # Collapse consecutive <IMAGE> messages from the same side
        if msg["text"].strip() == _IMAGE_PLACEHOLDER:
            j = idx + 1
            while j < n_msgs and msgs[j]["side"] == msg["side"] and msgs[j]["text"].strip() == _IMAGE_PLACEHOLDER:
                j += 1
            count = j - idx
            if count >= 2:
                if not first_emitted:
                    emit_synthetic("\n")
                first_emitted = False
                emit_synthetic(f"{side_tag} {_IMAGE_PLACEHOLDER} x{count}")
                idx = j
                continue

        if not first_emitted:
            emit_synthetic("\n")
        first_emitted = False
        emit_synthetic(f"{side_tag} ")

        text = msg["text"]
        pos = 0
        tlen = len(text)
        while pos < tlen:
            m_surr = _SURROGATE_RE.match(text, pos)
            if m_surr:
                hi = int(m_surr.group(1), 16)
                lo = int(m_surr.group(2), 16)
                cp = 0x10000 + ((hi - 0xD800) << 10) + (lo - 0xDC00)
                emit_synthetic(f" {chr(cp)} ")
                pos = m_surr.end()
                continue

            m_u = _SINGLE_U_RE.match(text, pos)
            if m_u:
                code = int(m_u.group(1), 16)
                if 0xD800 <= code <= 0xDFFF:
                    emit_synthetic(" ")
                else:
                    ch_u = chr(code)
                    if unicodedata.category(ch_u) == "Cc":
                        emit_synthetic(" ")
                    else:
                        emit_synthetic(f" {ch_u} ")
                pos = m_u.end()
                continue

            ch = text[pos]
            if ch == "\n":
                emit_synthetic("\n")
            elif unicodedata.category(ch) == "Cc":
                emit_synthetic(" ")
            else:
                model_pos = len(model_chars)
                model_chars.append(ch)
                char_map.append((idx, pos, pos + 1))
                orig_to_model[(idx, pos)] = model_pos
            pos += 1

        idx += 1

    return {
        "model_text": "".join(model_chars),
        "char_map": char_map,
        "orig_to_model": orig_to_model,
        "msgs": msgs,
        "n_buyer": n_buyer,
    }


def _find_matches_in_text(text: str, target: str, mode: str) -> list[tuple[int, int]]:
    hits: list[tuple[int, int]] = []
    start = 0
    tlen = len(target)
    if tlen == 0:
        return hits
    while True:
        idx = text.find(target, start)
        if idx == -1:
            break
        end = idx + tlen
        ok = True
        if mode == "alnum":
            if idx > 0 and target[0].isalnum() and text[idx - 1].isalnum():
                ok = False
            if end < len(text) and target[-1].isalnum() and text[end].isalnum():
                ok = False
        elif mode == "digit":
            if idx > 0 and target[0].isdigit() and text[idx - 1].isdigit():
                ok = False
            if end < len(text) and target[-1].isdigit() and text[end].isdigit():
                ok = False
        if ok:
            hits.append((idx, end))
        start = idx + 1
    return hits


def find_target_orig_span(msgs: list[dict[str, Any]], target: str) -> tuple[int, int, int] | None:
    """Locate target in messages using tiered boundary matching, preferring buyer and latest mention."""
    for side_val in (False, True):
        for mode in ("alnum", "digit", "any"):
            best_hit: tuple[int, int, int] | None = None
            for msg_idx, msg in enumerate(msgs):
                if msg["side"] != side_val:
                    continue
                for s, e in _find_matches_in_text(msg["text"], target, mode):
                    best_hit = (msg_idx, s, e)
            if best_hit is not None:
                return best_hit
    return None


def _trim_token_span(
    model_text: str,
    char_map: list[tuple[int, int, int]],
    ts: int,
    te: int,
) -> tuple[int, int]:
    while ts < te and (model_text[ts].isspace() or char_map[ts][0] == -1):
        ts += 1
    while te > ts and (model_text[te - 1].isspace() or char_map[te - 1][0] == -1):
        te -= 1
    return ts, te


def align_target_to_tokens(
    formatted: dict[str, Any],
    target: str,
    offsets: list[tuple[int, int]],
) -> tuple[int, int] | None:
    """Align ground-truth target string to (start_tok, end_tok) inclusive indices."""
    if target == NONE_LABEL:
        return (0, 0)

    hit = find_target_orig_span(formatted["msgs"], target)
    if hit is None:
        return None

    msg_idx, orig_s, orig_e = hit
    orig_to_model: dict[tuple[int, int], int] = formatted["orig_to_model"]
    m_positions = [orig_to_model[(msg_idx, p)] for p in range(orig_s, orig_e) if (msg_idx, p) in orig_to_model]
    if not m_positions:
        return None

    m_start = min(m_positions)
    m_end = max(m_positions) + 1

    model_text: str = formatted["model_text"]
    char_map: list[tuple[int, int, int]] = formatted["char_map"]

    start_tok: int | None = None
    end_tok: int | None = None

    for tok_idx in range(1, len(offsets)):
        raw_ts, raw_te = offsets[tok_idx]
        if raw_ts >= raw_te:
            continue
        ts, te = _trim_token_span(model_text, char_map, raw_ts, raw_te)
        if ts >= te:
            continue
        if ts < m_end and te > m_start:
            if start_tok is None and ts <= m_start < te:
                start_tok = tok_idx
            elif start_tok is None:
                start_tok = tok_idx
            if ts <= (m_end - 1) < te:
                end_tok = tok_idx
            elif end_tok is None or tok_idx > end_tok:
                end_tok = tok_idx

    if start_tok is None or end_tok is None or start_tok > end_tok:
        return None

    # Verify the last char of target is actually inside the non-truncated tokens
    last_te = _trim_token_span(model_text, char_map, offsets[end_tok][0], offsets[end_tok][1])[1]
    if last_te < m_end:
        return None

    return (start_tok, end_tok)


def precompute_token_msg_ids(
    formatted: dict[str, Any],
    offsets: list[tuple[int, int]],
) -> list[int]:
    """Return msg_idx >= 0 for each token belonging exclusively to a single original message, else -1."""
    model_text: str = formatted["model_text"]
    char_map: list[tuple[int, int, int]] = formatted["char_map"]
    token_msg_ids: list[int] = []
    for raw_ts, raw_te in offsets:
        if raw_ts >= raw_te:
            token_msg_ids.append(-1)
            continue
        ts, te = _trim_token_span(model_text, char_map, raw_ts, raw_te)
        if ts >= te:
            token_msg_ids.append(-1)
            continue
        msg_ids = {char_map[k][0] for k in range(ts, te) if char_map[k][0] >= 0}
        if len(msg_ids) == 1:
            token_msg_ids.append(next(iter(msg_ids)))
        else:
            token_msg_ids.append(-1)
    return token_msg_ids


def decode_span_from_tokens(
    formatted: dict[str, Any],
    offsets: list[tuple[int, int]],
    start_tok: int,
    end_tok: int,
) -> str:
    """Slice exact original text from msgs[msg_idx]['text'] given predicted (start_tok, end_tok)."""
    if start_tok <= 0 or end_tok <= 0 or end_tok < start_tok or formatted["n_buyer"] == 0:
        return NONE_LABEL
    if end_tok >= len(offsets):
        return NONE_LABEL

    raw_ts = offsets[start_tok][0]
    raw_te = offsets[end_tok][1]
    if raw_ts >= raw_te:
        return NONE_LABEL

    model_text: str = formatted["model_text"]
    char_map: list[tuple[int, int, int]] = formatted["char_map"]
    ts, te = _trim_token_span(model_text, char_map, raw_ts, raw_te)
    if ts >= te:
        return NONE_LABEL

    # Reject spans crossing synthetic breaks (e.g. escaped \uXXXX emojis, \n, [B]/[S] tags)
    if any(char_map[k][0] < 0 for k in range(ts, te)):
        return NONE_LABEL

    msg_ids = {char_map[k][0] for k in range(ts, te)}
    if len(msg_ids) != 1:
        return NONE_LABEL

    msg_idx = next(iter(msg_ids))
    orig_spans = [char_map[k] for k in range(ts, te) if char_map[k][0] == msg_idx]
    if not orig_spans:
        return NONE_LABEL

    orig_s = min(item[1] for item in orig_spans)
    orig_e = max(item[2] for item in orig_spans)
    extracted = formatted["msgs"][msg_idx]["text"][orig_s:orig_e].strip()
    if not extracted or any(_is_ctrl_char(ch) for ch in extracted):
        return NONE_LABEL
    return extracted
