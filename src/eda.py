"""Comprehensive, leakage-free EDA for Avito Buyer Max Price Extraction."""

from __future__ import annotations

import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.metrics import NONE_LABEL, VERTICALS, load_csv_strict

DATA_DIR = PROJECT_ROOT / "data"

RE_PLACEHOLDER = re.compile(r"<[A-Z0-9_#-]+>")
RE_PLACEHOLDER_NORM = re.compile(r"#\d+")
RE_LITERAL_U_ESCAPE = re.compile(r"\\u[0-9a-fA-F]{4}")
RE_NUM_CANDIDATE = re.compile(r"\d+(?:[.,\s\u00a0]\d+)*(?:\s*(?:тыс\.?|т\.?\s*р\.?|тр|тысяч[иа]?|млн\.?|м\.?\s*р\.?|лям[аов]*|кк|kk|[кk]|[рp]|руб(?:лей|ля|\.)?|₽|\$|€))?", re.IGNORECASE)
RE_ONLY_DIGITS = re.compile(r"^\d+$")
RE_DIGITS_SPACES = re.compile(r"^\d+(?:[\s\u00a0]+\d+)+$")
RE_DECIMAL = re.compile(r"\d+[.,]\d+")
RE_MULTIPLIER = re.compile(
    r"(?:\bтыс\b|тысяч|\bт\.?\s*р\.?|\bтр\b|\bмлн\b|лям|\bкк\b|\bkk\b|(?<=\d|\s)[кk](?:\b|$)|(?<=\d)\s*т\.?(?:\s|$)|(?<=\d)\s*м\.?\s*р)",
    re.IGNORECASE,
)
RE_CURRENCY = re.compile(r"(?:руб\w*|₽|\$|€|(?<=\d|\s)[рp](?:\.|$|\s)|т\.?\s*р|м\.?\s*р)", re.IGNORECASE)


def percentile_stats(values: list[float] | list[int]) -> dict[str, float]:
    """Compute summary percentiles for a list of numeric values."""
    if not values:
        return {"mean": 0.0, "median": 0.0, "p90": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0}
    arr = np.asarray(values, dtype=float)
    return {
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "p90": float(np.percentile(arr, 90)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "max": float(np.max(arr)),
    }


def parse_dialogs(df: pd.DataFrame) -> tuple[list[list[dict[str, Any]]], dict[str, int]]:
    """Parse payload JSON strictly and collect structural integrity stats."""
    parsed: list[list[dict[str, Any]]] = []
    stats = {
        "json_errors": 0,
        "non_list_payload": 0,
        "empty_msg_list": 0,
        "bad_msg_schema": 0,
        "non_bool_side": 0,
        "empty_text_msgs": 0,
        "total_msgs": 0,
        "consec_dup_chats": 0,
        "consec_dup_msgs": 0,
    }
    for raw in df["payload"]:
        try:
            msgs = json.loads(raw)
        except Exception:
            stats["json_errors"] += 1
            parsed.append([])
            continue
        if not isinstance(msgs, list):
            stats["non_list_payload"] += 1
            parsed.append([])
            continue
        if len(msgs) == 0:
            stats["empty_msg_list"] += 1
        prev_pair = None
        has_dup = False
        for m in msgs:
            stats["total_msgs"] += 1
            if not isinstance(m, dict) or "side" not in m or "text" not in m:
                stats["bad_msg_schema"] += 1
                continue
            if not isinstance(m["side"], bool):
                stats["non_bool_side"] += 1
            if not isinstance(m["text"], str) or m["text"] == "":
                stats["empty_text_msgs"] += 1
            cur_pair = (bool(m["side"]), str(m["text"]))
            if prev_pair == cur_pair:
                stats["consec_dup_msgs"] += 1
                has_dup = True
            prev_pair = cur_pair
        if has_dup:
            stats["consec_dup_chats"] += 1
        parsed.append(msgs)
    return parsed, stats


def section_1_integrity(
    dfs: dict[str, pd.DataFrame], parsed: dict[str, list[list[dict[str, Any]]]], parse_stats: dict[str, dict[str, int]]
) -> None:
    """Print Section 1: Data integrity, chat_id format, duplicates, cross-split overlaps."""
    print("=" * 80)
    print("1. DATA INTEGRITY & SPLIT OVERLAPS")
    print("=" * 80)

    for split, df in dfs.items():
        id_lens = df["chat_id"].str.len()
        leading_zero = int(df["chat_id"].str.startswith("0").sum())
        non_digit_id = int((~df["chat_id"].str.fullmatch(r"\d+")).sum())
        dup_id = int(df["chat_id"].duplicated().sum())
        dup_payload = int(df["payload"].duplicated().sum())
        empty_cols = {c: int((df[c] == "").sum()) for c in df.columns}
        na_like_target = {}
        if "target" in df.columns:
            low_t = df["target"].str.strip().str.lower()
            for tok in ("none", "na", "nan", "null", "n/a"):
                cnt = int((low_t == tok).sum())
                if tok == "none":
                    non_upper = int(((low_t == "none") & (df["target"] != NONE_LABEL)).sum())
                    na_like_target["none_non_upper"] = non_upper
                elif cnt > 0:
                    na_like_target[tok] = cnt

        print(f"\n[{split}] shape={df.shape}, cols={list(df.columns)}")
        print(f"  empty_cells={empty_cols}, unexpected_verticals={set(df['vertical']) - set(VERTICALS)}")
        if na_like_target:
            print(f"  na_like_target={na_like_target}")
        print(
            f"  chat_id: len_min={id_lens.min()}, len_max={id_lens.max()}, "
            f"len_dist={id_lens.value_counts().sort_index().to_dict()}, "
            f"leading_zeros={leading_zero}, non_digit={non_digit_id}, dup_chat_id={dup_id}"
        )
        print(f"  payload: dup_exact_within_split={dup_payload}, parse_stats={parse_stats[split]}")

    # Cross-split overlaps (chat_id, exact payload, buyer-only normalized text hash)
    print("\n--- Cross-split overlaps ---")
    splits = list(dfs.keys())
    id_sets = {s: set(dfs[s]["chat_id"]) for s in splits}
    payload_sets = {s: set(dfs[s]["payload"]) for s in splits}

    buyer_hashes: dict[str, set[str]] = {}
    for s, msgs_list in parsed.items():
        hs = set()
        for msgs in msgs_list:
            b_txt = "\n".join(m["text"].strip() for m in msgs if not m["side"])
            hs.add(hashlib.md5(b_txt.encode("utf-8")).hexdigest())
        buyer_hashes[s] = hs

    for i in range(len(splits)):
        for j in range(i + 1, len(splits)):
            a, b = splits[i], splits[j]
            id_ov = len(id_sets[a] & id_sets[b])
            pay_ov = len(payload_sets[a] & payload_sets[b])
            bh_ov = len(buyer_hashes[a] & buyer_hashes[b])
            print(f"  {a} vs {b}: chat_id_overlap={id_ov}, exact_payload_overlap={pay_ov}, buyer_text_hash_overlap={bh_ov}")

    # Check if duplicate payloads within train have conflicting targets
    train_df = dfs["train"]
    dup_mask = train_df["payload"].duplicated(keep=False)
    if dup_mask.any():
        grp = train_df[dup_mask].groupby("payload")["target"].nunique()
        conflict = int((grp > 1).sum())
        print(f"  train duplicate payloads: total_rows={int(dup_mask.sum())}, unique_payloads={len(grp)}, target_conflicts={conflict}")

    dup_cid_mask = train_df["chat_id"].duplicated(keep=False)
    if dup_cid_mask.any():
        grp_id = train_df[dup_cid_mask].groupby("chat_id")["target"].nunique()
        conflict_id = int((grp_id > 1).sum())
        print(f"  train duplicate chat_ids: total_rows={int(dup_cid_mask.sum())}, unique_chat_ids={len(grp_id)}, target_conflicts={conflict_id}")


def section_2_verticals_and_target(dfs: dict[str, pd.DataFrame]) -> None:
    """Print Section 2: Vertical counts, shares, price vs NONE counts and rates."""
    print("\n" + "=" * 80)
    print("2. VERTICALS & TARGET DISTRIBUTION")
    print("=" * 80)

    for split in ("train", "val", "test"):
        df = dfs[split]
        n = len(df)
        print(f"\n[{split}] total={n}")
        for v in list(VERTICALS) + ["ALL"]:
            sub = df if v == "ALL" else df[df["vertical"] == v]
            cnt = len(sub)
            share = 100.0 * cnt / n
            if "target" in sub.columns:
                n_price = int((sub["target"] != NONE_LABEL).sum())
                n_none = int((sub["target"] == NONE_LABEL).sum())
                price_pct = 100.0 * n_price / cnt if cnt else 0.0
                print(f"  {v:<10} count={cnt:>5} ({share:>5.2f}%) | price={n_price:>4} ({price_pct:>5.2f}%) | NONE={n_none:>5} ({100 - price_pct:>5.2f}%)")
            else:
                print(f"  {v:<10} count={cnt:>5} ({share:>5.2f}%)")


def section_3_structure_and_lengths(
    dfs: dict[str, pd.DataFrame], parsed: dict[str, list[list[dict[str, Any]]]]
) -> None:
    """Print Section 3: Message counts, missing sides, character and token lengths."""
    print("\n" + "=" * 80)
    print("3. DIALOG STRUCTURE & SEQUENCE LENGTHS")
    print("=" * 80)

    # Try local cached tokenizer if available without network access
    bge_tok = None
    try:
        from transformers import AutoTokenizer  # type: ignore

        bge_tok = AutoTokenizer.from_pretrained("BAAI/bge-m3", local_files_only=True)
        print("Loaded local cached tokenizer: BAAI/bge-m3 (for reference token length check)")
    except Exception as exc:
        print(f"No local HF tokenizer loaded ({type(exc).__name__}); using chars/3.5 and words*1.5")

    for split in ("train", "val", "test"):
        df = dfs[split]
        msgs_list = parsed[split]
        records = []
        for idx, msgs in enumerate(msgs_list):
            v = df.iloc[idx]["vertical"]
            has_target = None
            if "target" in df.columns:
                has_target = df.iloc[idx]["target"] != NONE_LABEL
            b_msgs = [m["text"] for m in msgs if not m["side"]]
            s_msgs = [m["text"] for m in msgs if m["side"]]
            # Format similar to encoder prompt: "[B] text\n[S] text"
            full_text = "\n".join(("[B] " if not m["side"] else "[S] ") + m["text"] for m in msgs)
            raw_chars = sum(len(m["text"]) for m in msgs)
            full_chars = len(full_text)
            words = len(full_text.split())
            b_chars = sum(len(t) for t in b_msgs)
            records.append(
                {
                    "vertical": v,
                    "has_target": has_target,
                    "n_msgs": len(msgs),
                    "n_buyer": len(b_msgs),
                    "n_seller": len(s_msgs),
                    "no_buyer": len(b_msgs) == 0,
                    "no_seller": len(s_msgs) == 0,
                    "raw_chars": raw_chars,
                    "full_chars": full_chars,
                    "buyer_chars": b_chars,
                    "est_tok_c35": full_chars / 3.5,
                    "est_tok_w15": words * 1.5,
                }
            )
        rdf = pd.DataFrame(records)
        print(f"\n[{split}] overall (n={len(rdf)}):")
        print(
            f"  no_buyer_msgs={int(rdf['no_buyer'].sum())} ({100*rdf['no_buyer'].mean():.2f}%), "
            f"no_seller_msgs={int(rdf['no_seller'].sum())} ({100*rdf['no_seller'].mean():.2f}%)"
        )
        if "target" in df.columns:
            nb_pos = int(rdf[rdf["no_buyer"] & (rdf["has_target"] == True)].shape[0])
            ns_pos = int(rdf[rdf["no_seller"] & (rdf["has_target"] == True)].shape[0])
            print(f"  no_buyer_with_price={nb_pos}, no_seller_with_price={ns_pos}")

        for col in ("n_msgs", "n_buyer", "n_seller", "raw_chars", "full_chars", "buyer_chars", "est_tok_c35", "est_tok_w15"):
            st = percentile_stats(rdf[col].tolist())
            print(
                f"  {col:<12}: mean={st['mean']:.1f}, med={st['median']:.1f}, "
                f"p90={st['p90']:.1f}, p95={st['p95']:.1f}, p99={st['p99']:.1f}, max={st['max']:.0f}"
            )

        print(f"  [{split}] by vertical (full_chars & est_tok_c35 & n_msgs):")
        for v in VERTICALS:
            sub = rdf[rdf["vertical"] == v]
            st_c = percentile_stats(sub["full_chars"].tolist())
            st_t = percentile_stats(sub["est_tok_c35"].tolist())
            st_m = percentile_stats(sub["n_msgs"].tolist())
            nb = int(sub["no_buyer"].sum())
            ns = int(sub["no_seller"].sum())
            print(
                f"    {v:<10}: msgs(med={st_m['median']:.0f}, p95={st_m['p95']:.0f}, max={st_m['max']:.0f}) | "
                f"chars(med={st_c['median']:.0f}, p90={st_c['p90']:.0f}, p95={st_c['p95']:.0f}, p99={st_c['p99']:.0f}, max={st_c['max']:.0f}) | "
                f"tok_c3.5(med={st_t['median']:.0f}, p95={st_t['p95']:.0f}, p99={st_t['p99']:.0f}, max={st_t['max']:.0f}) | "
                f"noB={nb}, noS={ns}"
            )

        if bge_tok is not None and split == "train":
            # Measure exact BPE token lengths on train (fast batched encoding)
            full_texts = [
                "\n".join(("[B] " if not m["side"] else "[S] ") + m["text"] for m in msgs)
                for msgs in msgs_list
            ]
            tok_lens = []
            batch_size = 512
            for start in range(0, len(full_texts), batch_size):
                enc = bge_tok(
                    full_texts[start : start + batch_size],
                    add_special_tokens=True,
                    truncation=False,
                )
                tok_lens.extend(len(ids) for ids in enc["input_ids"])
            st_bge = percentile_stats(tok_lens)
            over_512 = sum(1 for x in tok_lens if x > 512)
            over_1024 = sum(1 for x in tok_lens if x > 1024)
            over_2048 = sum(1 for x in tok_lens if x > 2048)
            print(
                f"  [train] bge-m3 BPE tokens: mean={st_bge['mean']:.1f}, med={st_bge['median']:.1f}, "
                f"p90={st_bge['p90']:.1f}, p95={st_bge['p95']:.1f}, p99={st_bge['p99']:.1f}, max={st_bge['max']:.0f} | "
                f">512={over_512} ({100*over_512/len(tok_lens):.2f}%), "
                f">1024={over_1024} ({100*over_1024/len(tok_lens):.2f}%), "
                f">2048={over_2048} ({100*over_2048/len(tok_lens):.2f}%)"
            )


def classify_nowhere_reason(target: str, msgs: list[dict[str, Any]]) -> str:
    """Classify why a target span does not match any single message verbatim."""
    all_text = "\n".join(m["text"] for m in msgs)
    if target.strip() in all_text and target != target.strip():
        return "trailing_or_leading_whitespace_ctrl"
    stripped = target.rstrip("\n\r\x1d\t ")
    if stripped != target and stripped in all_text:
        return "trailing_ctrl_char_before_emoji_or_newline"
    if "<ADDRESS_HOUSE-#" in all_text or "<ADDRESS_FLAT-#" in all_text or "<PHONE-#" in all_text:
        return "masked_by_anonymizer_placeholder"
    if target.lower() in all_text.lower():
        return "case_mismatch"
    if re.sub(r"\s+", "", target) in re.sub(r"\s+", "", all_text):
        return "whitespace_mismatch"
    return "other"


def classify_seller_only_reason(target: str, buyer_msgs: list[str], seller_msgs: list[str]) -> str:
    """Classify why target appears only in seller messages."""
    b_join = "\n".join(buyer_msgs).lower()
    t_low = target.lower()
    # Check if buyer expressed the number in words or shorthand (e.g. 'два' vs '2 500 000', 'шесть' vs '6')
    word_num_markers = (
        "тысяч", "миллион", "лям", "сотен", "сотк", "полтор", "полтин",
        "два", "две", "три", "четыр", "пять", "шесть", "семь", "восемь", "девять", "десять",
        "двадцать", "тридцать", "сорок", "пятьдесят", "шестьдесят", "семьдесят", "восемьдесят", "девяносто",
        "двести", "триста", "четыреста", "пятьсот", "шестьсот", "семьсот", "восемьсот", "девятьсот",
    )
    if any(w in b_join for w in word_num_markers):
        return "buyer_wrote_words_seller_echoed_digits"
    # Buyer wrote digits/shorthand (e.g. '6' vs '6000', '3р' vs '3 рубля', '200 т' vs '200к')
    digits_in_t = re.sub(r"\D", "", target)
    if digits_in_t:
        short_d = digits_in_t.rstrip("0") or digits_in_t
        if re.search(rf"\b{re.escape(short_d)}\b", b_join) or re.search(rf"\b{re.escape(digits_in_t)}\b", b_join):
            return "buyer_shorthand_seller_full_or_reformatted"
    return "seller_offer_or_role_reversal"


def section_4_span_analysis(
    dfs: dict[str, pd.DataFrame], parsed: dict[str, list[list[dict[str, Any]]]]
) -> None:
    """Print Section 4: Exact-match span locations, positions, and candidate counts."""
    print("\n" + "=" * 80)
    print("4. EXACT-MATCH SPAN ANALYSIS (target != NONE)")
    print("=" * 80)

    for split in ("train", "val"):
        df = dfs[split]
        msgs_list = parsed[split]
        print(f"\n--- [{split}] Span location by vertical ---")
        total_counts = Counter()
        nowhere_reasons = Counter()
        seller_only_reasons = Counter()

        pos_stats_by_v: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))

        for v in VERTICALS:
            loc_cnt = Counter()
            for idx in df.index[df["vertical"] == v]:
                target = df.at[idx, "target"]
                if target == NONE_LABEL:
                    continue
                msgs = msgs_list[idx]
                buyer_msgs = [m["text"] for m in msgs if not m["side"]]
                seller_msgs = [m["text"] for m in msgs if m["side"]]

                in_b = any(target in txt for txt in buyer_msgs)
                in_s = any(target in txt for txt in seller_msgs)

                if in_b and not in_s:
                    loc = "buyer_only"
                elif in_s and not in_b:
                    loc = "seller_only"
                elif in_b and in_s:
                    loc = "both"
                else:
                    loc = "nowhere"
                loc_cnt[loc] += 1
                total_counts[loc] += 1

                if loc == "nowhere":
                    nowhere_reasons[classify_nowhere_reason(target, msgs)] += 1
                elif loc == "seller_only":
                    seller_only_reasons[classify_seller_only_reason(target, buyer_msgs, seller_msgs)] += 1

                if in_b:
                    match_b_indices = [i for i, txt in enumerate(buyer_msgs) if target in txt]
                    match_all_indices = [i for i, m in enumerate(msgs) if (not m["side"]) and (target in m["text"])]
                    pos_stats_by_v[v]["n_buyer_msgs_with_span"].append(len(match_b_indices))
                    # Distance from end (0 = last message of dialog / last buyer message)
                    last_all_idx = match_all_indices[-1]
                    last_b_idx = match_b_indices[-1]
                    pos_stats_by_v[v]["dist_from_dialog_end"].append(len(msgs) - 1 - last_all_idx)
                    pos_stats_by_v[v]["dist_from_buyer_end"].append(len(buyer_msgs) - 1 - last_b_idx)
                    pos_stats_by_v[v]["is_in_last_buyer_msg"].append(1 if last_b_idx == len(buyer_msgs) - 1 else 0)
                    pos_stats_by_v[v]["is_in_first_buyer_msg"].append(1 if match_b_indices[0] == 0 else 0)

                    # Numeric/price candidates in buyer messages
                    b_cands = []
                    for txt in buyer_msgs:
                        b_cands.extend(RE_NUM_CANDIDATE.findall(txt))
                    pos_stats_by_v[v]["buyer_num_cands"].append(len(b_cands))
                    all_cands = []
                    for m in msgs:
                        all_cands.extend(RE_NUM_CANDIDATE.findall(m["text"]))
                    pos_stats_by_v[v]["all_num_cands"].append(len(all_cands))

            tot_v = sum(loc_cnt.values())
            print(
                f"  {v:<10} (T={tot_v:>4}): "
                + ", ".join(
                    f"{k}={loc_cnt[k]} ({100*loc_cnt[k]/tot_v:.2f}%)"
                    for k in ("buyer_only", "both", "seller_only", "nowhere")
                )
            )

        tot_all = sum(total_counts.values())
        print(
            f"  {'ALL':<10} (T={tot_all:>4}): "
            + ", ".join(
                f"{k}={total_counts[k]} ({100*total_counts[k]/tot_all:.2f}%)"
                for k in ("buyer_only", "both", "seller_only", "nowhere")
            )
        )
        print(f"  [{split}] nowhere_reasons={dict(nowhere_reasons)}")
        print(f"  [{split}] seller_only_reasons={dict(seller_only_reasons)}")

        print(f"\n  [{split}] Position & candidate statistics (when span in buyer_msgs):")
        for v in VERTICALS:
            ps = pos_stats_by_v[v]
            n_b = len(ps["n_buyer_msgs_with_span"])
            if n_b == 0:
                continue
            multi_msg = sum(1 for x in ps["n_buyer_msgs_with_span"] if x >= 2)
            in_last_b = sum(ps["is_in_last_buyer_msg"])
            in_first_b = sum(ps["is_in_first_buyer_msg"])
            st_de = percentile_stats(ps["dist_from_dialog_end"])
            st_bc = percentile_stats(ps["buyer_num_cands"])
            st_ac = percentile_stats(ps["all_num_cands"])
            print(
                f"    {v:<10} (n={n_b}): multi_buyer_msgs={multi_msg} ({100*multi_msg/n_b:.1f}%), "
                f"in_last_buyer={100*in_last_b/n_b:.1f}%, in_first_buyer={100*in_first_b/n_b:.1f}%, "
                f"dist_end(med={st_de['median']:.0f}, p90={st_de['p90']:.0f}), "
                f"buyer_cands(med={st_bc['median']:.0f}, p90={st_bc['p90']:.0f}, max={st_bc['max']:.0f}), "
                f"all_cands(med={st_ac['median']:.0f}, p90={st_ac['p90']:.0f}, max={st_ac['max']:.0f})"
            )


def classify_surface_form(t: str) -> str:
    """Assign a primary surface-form category to a target string."""
    if not any(c.isdigit() for c in t):
        return "words_no_digits"
    if RE_ONLY_DIGITS.fullmatch(t):
        return "digits_only"
    if RE_DIGITS_SPACES.fullmatch(t):
        return "digits_with_spaces"
    if RE_MULTIPLIER.search(t):
        return "digits_with_multiplier"
    if RE_CURRENCY.search(t):
        return "digits_with_currency_only"
    if RE_DECIMAL.search(t):
        return "decimal_no_unit"
    return "other_digits_mixed"


def section_5_surface_forms_and_artifacts(
    dfs: dict[str, pd.DataFrame], parsed: dict[str, list[list[dict[str, Any]]]]
) -> None:
    """Print Section 5: Target surface forms and special placeholders/encoding artifacts."""
    print("\n" + "=" * 80)
    print("5. SURFACE FORMS & ENCODING ARTIFACTS")
    print("=" * 80)

    for split in ("train", "val"):
        df = dfs[split]
        sub = df[df["target"] != NONE_LABEL]
        print(f"\n--- [{split}] Target surface forms (T={len(sub)}) ---")
        for v in list(VERTICALS) + ["ALL"]:
            vsub = sub if v == "ALL" else sub[sub["vertical"] == v]
            cats = Counter()
            flags = Counter()
            for t in vsub["target"]:
                cats[classify_surface_form(t)] += 1
                if "," in t:
                    flags["has_comma"] += 1
                if "." in t:
                    flags["has_dot"] += 1
                if "-" in t or "—" in t or "–" in t:
                    flags["has_hyphen_dash"] += 1
                if " " in t or "\u00a0" in t:
                    flags["has_space"] += 1
                if RE_MULTIPLIER.search(t):
                    flags["has_multiplier"] += 1
                if RE_CURRENCY.search(t):
                    flags["has_currency"] += 1
                if any(ord(c) < 32 for c in t) or t != t.strip() or t[-1] in ".,!?:;)-(" or t[0] in ".,!?:;)-(":
                    flags["has_edge_punct_or_ctrl"] += 1
            n = len(vsub)
            print(f"  {v:<10} (T={n}):")
            print("    primary: " + ", ".join(f"{k}={cats[k]} ({100*cats[k]/n:.1f}%)" for k, _ in cats.most_common()))
            print("    flags:   " + ", ".join(f"{k}={flags[k]} ({100*flags[k]/n:.1f}%)" for k in sorted(flags)))

    # Specific train-only surface examples for key categories
    train_pos = dfs["train"][dfs["train"]["target"] != NONE_LABEL]
    print("\n--- [train] Representative surface form examples ---")
    for cat in ("digits_only", "digits_with_spaces", "digits_with_multiplier", "digits_with_currency_only", "decimal_no_unit", "words_no_digits", "other_digits_mixed"):
        ex = [t for t in train_pos["target"] if classify_surface_form(t) == cat][:10]
        print(f"  {cat:<26}: {ex}")

    # Placeholders & encoding artifacts across splits (counts only)
    print("\n--- Placeholders & encoding artifacts across splits ---")
    for split in ("train", "val", "test"):
        msgs_list = parsed[split]
        ph_cnt = Counter()
        art_cnt = Counter()
        for msgs in msgs_list:
            chat_has_lit_u = False
            chat_has_raw_emoji = False
            chat_has_nbsp = False
            chat_has_cr = False
            chat_has_nl = False
            for m in msgs:
                txt = m["text"]
                for ph in RE_PLACEHOLDER.findall(txt):
                    ph_cnt[RE_PLACEHOLDER_NORM.sub("#N", ph)] += 1
                if RE_LITERAL_U_ESCAPE.search(txt):
                    chat_has_lit_u = True
                if any(ord(c) > 0x2600 for c in txt):
                    chat_has_raw_emoji = True
                if "\u00a0" in txt:
                    chat_has_nbsp = True
                if "\r" in txt:
                    chat_has_cr = True
                if "\n" in txt:
                    chat_has_nl = True
            if chat_has_lit_u:
                art_cnt["chats_with_literal_\\uXXXX"] += 1
            if chat_has_raw_emoji:
                art_cnt["chats_with_raw_unicode_emoji"] += 1
            if chat_has_nbsp:
                art_cnt["chats_with_nbsp_\\xa0"] += 1
            if chat_has_cr:
                art_cnt["chats_with_\\r"] += 1
            if chat_has_nl:
                art_cnt["chats_with_\\n"] += 1
        print(f"  [{split}] top12_placeholders={ph_cnt.most_common(12)}")
        print(f"  [{split}] artifacts={dict(art_cnt)}")


def section_6_services_and_realty_deep_dive(
    dfs: dict[str, pd.DataFrame], parsed: dict[str, list[list[dict[str, Any]]]]
) -> None:
    """Print Section 6: Quantitative domain breakdown & train-only examples for Services and Realty."""
    print("\n" + "=" * 80)
    print("6. DEEP DIVE: SERVICES & REALTY (TRAIN ONLY FOR EXAMPLES)")
    print("=" * 80)

    train_df = dfs["train"]
    train_msgs = parsed["train"]

    # Services sub-patterns (aggregated stats allowed on val too, examples ONLY on train)
    print("\n--- Services sub-types & domain traps (train & val aggregated) ---")
    for split in ("train", "val"):
        df = dfs[split]
        msgs_list = parsed[split]
        sub_idx = df.index[df["vertical"] == "Services"]
        stats = Counter()
        pos_stats = Counter()
        for idx in sub_idx:
            msgs = msgs_list[idx]
            has_p = df.at[idx, "target"] != NONE_LABEL
            b_txt = "\n".join(m["text"] for m in msgs if not m["side"]).lower()
            full_txt = "\n".join(m["text"] for m in msgs).lower()
            is_form = "задача составлена по" in b_txt or "бюджет на услугу" in b_txt
            is_buyback = bool(re.search(r"(?:за сколько|по\s*ч[её]м)\s+(?:купите|возьм[её]те|выкупите|забер[её]те|оцените|примете)", b_txt)) or "выкуп" in full_txt
            has_buyer_digits = bool(re.search(r"\d", b_txt))
            has_time_date = bool(re.search(r"\b\d{1,2}[:.]\d{2}\b|\b\d{1,2}\s*(?:января|февраля|марта|апреля|мая|июня|июля|августа|сентября|октября|ноября|декабря)", b_txt))
            has_rate_unit = bool(re.search(r"(?:в\s*час|за\s*час|/\s*час|за\s*м2|м²|кв\.?\s*м|за\s*занятие|за\s*урок|за\s*точку|за\s*штуку|за\s*км|/\s*км)", full_txt))
            if is_form:
                stats["anketa_form"] += 1
                if has_p:
                    pos_stats["anketa_form"] += 1
            if is_buyback:
                stats["buyback_skupka"] += 1
                if has_p:
                    pos_stats["buyback_skupka"] += 1
            if has_buyer_digits:
                stats["buyer_has_digits"] += 1
                if has_p:
                    pos_stats["buyer_has_digits"] += 1
            if has_time_date:
                stats["buyer_has_time_or_date"] += 1
                if has_p:
                    pos_stats["buyer_has_time_or_date"] += 1
            if has_rate_unit:
                stats["mentions_rate_per_unit"] += 1
                if has_p:
                    pos_stats["mentions_rate_per_unit"] += 1
        n_srv = len(sub_idx)
        n_pos = int((df.loc[sub_idx, "target"] != NONE_LABEL).sum())
        print(f"  [{split}] Services total={n_srv}, prices={n_pos}:")
        for k in ("anketa_form", "buyback_skupka", "buyer_has_digits", "buyer_has_time_or_date", "mentions_rate_per_unit"):
            p_k = pos_stats.get(k, 0)
            print(f"    {k:<25}: {stats[k]:>4} ({100*stats[k]/n_srv:>5.1f}%), with_price={p_k}")

    # Realty sub-patterns (train & val aggregated)
    print("\n--- Realty domain traps (train & val aggregated) ---")
    for split in ("train", "val"):
        df = dfs[split]
        msgs_list = parsed[split]
        sub_idx = df.index[df["vertical"] == "Realty"]
        stats = Counter()
        pos_stats = Counter()
        for idx in sub_idx:
            msgs = msgs_list[idx]
            has_p = df.at[idx, "target"] != NONE_LABEL
            b_txt = "\n".join(m["text"] for m in msgs if not m["side"]).lower()
            full_txt = "\n".join(m["text"] for m in msgs).lower()
            if re.search(r"(?:залог|депозит|комисси|жкх|жку|коммунал|сч[её]тчик)", full_txt):
                stats["deposit_comm_jku"] += 1
                if has_p:
                    pos_stats["deposit_comm_jku"] += 1
            if re.search(r"(?:сутк|посуточ|в\s*месяц|за\s*месяц|/\s*мес|помесячно|аренд|снять|сниму|сда[её]т)", full_txt):
                stats["rent_terms"] += 1
                if has_p:
                    pos_stats["rent_terms"] += 1
            if re.search(r"(?:м²|кв\.?\s*м|квадрат|сот(?:ок|ки)|этаж|комнат)", full_txt):
                stats["area_floor_rooms"] += 1
                if has_p:
                    pos_stats["area_floor_rooms"] += 1
            if re.search(r"\d", b_txt):
                stats["buyer_has_digits"] += 1
                if has_p:
                    pos_stats["buyer_has_digits"] += 1
        n_real = len(sub_idx)
        n_pos = int((df.loc[sub_idx, "target"] != NONE_LABEL).sum())
        print(f"  [{split}] Realty total={n_real}, prices={n_pos}:")
        for k in ("buyer_has_digits", "rent_terms", "deposit_comm_jku", "area_floor_rooms"):
            p_k = pos_stats.get(k, 0)
            print(f"    {k:<25}: {stats[k]:>4} ({100*stats[k]/n_real:>5.1f}%), with_price={p_k}")

    # Print curated train-only examples for Services & Realty (positives & tricky negatives)
    print("\n--- Curated TRAIN examples for Services (positives & tricky negatives) ---")
    srv_pos_examples = [
        ("anketa", lambda r, m: "бюджет на услугу" in "\n".join(x["text"] for x in m).lower()),
        ("buyback", lambda r, m: any(w in "\n".join(x["text"] for x in m).lower() for w in ("купите", "выкуп", "возьмете")) and not any("бюджет на услугу" in x["text"].lower() for x in m)),
        ("bargain_regular", lambda r, m: "бюджет на услугу" not in "\n".join(x["text"] for x in m).lower() and not any(w in "\n".join(x["text"] for x in m).lower() for w in ("купите", "выкуп", "возьмете"))),
    ]
    srv_df = train_df[train_df["vertical"] == "Services"]
    for label, pred_fn in srv_pos_examples:
        shown = 0
        for idx, r in srv_df[srv_df["target"] != NONE_LABEL].iterrows():
            msgs = train_msgs[idx]
            if pred_fn(r, msgs):
                print(f"  [Services POS:{label}] cid={r['chat_id']} target={r['target']!r}")
                for mi, m in enumerate(msgs[:10]):
                    print(f"    [{mi}] {'B' if not m['side'] else 'S'}: {m['text'][:180]!r}")
                shown += 1
                if shown >= 2:
                    break

    # Tricky negatives in Services: buyer has digits + price/seller quote
    shown = 0
    for idx, r in srv_df[srv_df["target"] == NONE_LABEL].iterrows():
        msgs = train_msgs[idx]
        b_txt = "\n".join(m["text"] for m in msgs if not m["side"])
        s_txt = "\n".join(m["text"] for m in msgs if m["side"])
        if re.search(r"\d", b_txt) and re.search(r"\d{3,}|тыс|руб|₽", s_txt.lower()):
            print(f"  [Services NEG:tricky] cid={r['chat_id']} target='NONE'")
            for mi, m in enumerate(msgs[:8]):
                print(f"    [{mi}] {'B' if not m['side'] else 'S'}: {m['text'][:180]!r}")
            shown += 1
            if shown >= 4:
                break

    print("\n--- Curated TRAIN examples for Realty (positives & tricky negatives) ---")
    real_df = train_df[train_df["vertical"] == "Realty"]
    for idx, r in real_df[real_df["target"] != NONE_LABEL].head(4).iterrows():
        msgs = train_msgs[idx]
        print(f"  [Realty POS] cid={r['chat_id']} target={r['target']!r}")
        for mi, m in enumerate(msgs[:8]):
            print(f"    [{mi}] {'B' if not m['side'] else 'S'}: {m['text'][:180]!r}")

    shown = 0
    for idx, r in real_df[real_df["target"] == NONE_LABEL].iterrows():
        msgs = train_msgs[idx]
        b_txt = "\n".join(m["text"] for m in msgs if not m["side"]).lower()
        s_txt = "\n".join(m["text"] for m in msgs if m["side"]).lower()
        if re.search(r"\d", b_txt) and any(k in (b_txt + s_txt) for k in ("залог", "комисси", "тыс", "млн", "сутки", "торг")):
            print(f"  [Realty NEG:tricky] cid={r['chat_id']} target='NONE'")
            for mi, m in enumerate(msgs[:8]):
                print(f"    [{mi}] {'B' if not m['side'] else 'S'}: {m['text'][:180]!r}")
            shown += 1
            if shown >= 4:
                break


def main() -> None:
    """Run full EDA pipeline across train, val, and test splits."""
    dfs = {split: load_csv_strict(DATA_DIR / f"{split}.csv") for split in ("train", "val", "test")}
    parsed: dict[str, list[list[dict[str, Any]]]] = {}
    parse_stats: dict[str, dict[str, int]] = {}
    for split, df in dfs.items():
        parsed[split], parse_stats[split] = parse_dialogs(df)

    section_1_integrity(dfs, parsed, parse_stats)
    section_2_verticals_and_target(dfs)
    section_3_structure_and_lengths(dfs, parsed)
    section_4_span_analysis(dfs, parsed)
    section_5_surface_forms_and_artifacts(dfs, parsed)
    section_6_services_and_realty_deep_dive(dfs, parsed)


if __name__ == "__main__":
    main()
