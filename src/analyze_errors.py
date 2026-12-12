"""Comprehensive Error Analysis for RuModernBERT-base 5-fold CV baseline.

Strict anti-leakage policy:
- Original data/ CSVs are read-only via src.metrics.load_csv_strict.
- For val.csv, ONLY aggregated counts/metrics/error-type tables are computed.
- All concrete dialogue examples and error cases are extracted ONLY from train.csv + OOF.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data_utils import deduplicate_train, format_dialogue_with_map
from src.metrics import NONE_LABEL, VERTICALS, compute_macro_f1, compute_vertical_f1, load_csv_strict
from src.train import apply_thresholds, compute_nested_oof_metrics, tune_thresholds_for_subset

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
PREDS_DIR = ROOT / "preds"
MODELS_DIR = ROOT / "models" / "rumodernbert_base_v1"

# Regex for extracting numeric core vs units/punct for boundary classification
_NUM_NORM_RE = re.compile(r"[^\w\s.,]", flags=re.UNICODE)


def _strip_punct_ws(s: str) -> str:
    return re.sub(r"[\s.,;:!?()\[\]\"'«»\-+₽ррубтыскмлн]+$", "", s.lower().strip())


def classify_error(target: str, pred: str) -> str:
    """Classify a single (target, pred) pair into OK, FP, FN, Boundary, or WrongPrice."""
    if target == pred:
        return "OK"
    if target == NONE_LABEL and pred != NONE_LABEL:
        return "FP"
    if target != NONE_LABEL and pred == NONE_LABEL:
        return "FN"

    # Both are non-NONE and unequal. Distinguish Boundary Mismatch vs Wrong Price / Value Mismatch.
    t_low = target.lower().strip()
    p_low = pred.lower().strip()

    # Check if one is substring/superstring WITH word/digit boundary awareness
    # e.g., "40" vs "40 тыс", "6т.р." vs "6т.р", "2 000 000" vs "000 000", "35-40" vs "40"
    # Avoid classifying "40" vs "400" or "5" vs "5000" as Boundary Mismatch!
    def _is_clean_boundary_sub(short: str, long: str) -> bool:
        idx = long.find(short)
        if idx == -1:
            return False
        before_ok = idx == 0 or not (short[0].isdigit() and long[idx - 1].isdigit())
        end = idx + len(short)
        after_ok = end == len(long) or not (short[-1].isdigit() and long[end].isdigit())
        return before_ok and after_ok

    if len(t_low) <= len(p_low) and _is_clean_boundary_sub(t_low, p_low):
        return "Boundary"
    if len(p_low) < len(t_low) and _is_clean_boundary_sub(p_low, t_low):
        return "Boundary"

    # Check punctuation/space differences (e.g. "2 500" vs "2500" or "6т.р." vs "6 т.р")
    t_alnum = re.sub(r"[\s.,!?\-]+", "", t_low)
    p_alnum = re.sub(r"[\s.,!?\-]+", "", p_low)
    if t_alnum == p_alnum and t_alnum != "":
        return "Boundary"

    # Check same leading digits + unit mismatch (e.g., "40т" vs "40 тыс", "150к" vs "150 тыс")
    t_nums = re.findall(r"\d+(?:[., ]\d+)*", t_low)
    p_nums = re.findall(r"\d+(?:[., ]\d+)*", p_low)
    if t_nums and p_nums:
        t_n0 = re.sub(r"[\s.,]", "", t_nums[0])
        p_n0 = re.sub(r"[\s.,]", "", p_nums[0])
        if t_n0 == p_n0 and len(t_nums) == 1 and len(p_nums) == 1:
            return "Boundary"

    return "WrongPrice"


def build_eval_table(df_true: pd.DataFrame, df_pred: pd.DataFrame, pred_col: str) -> pd.DataFrame:
    cols = ["chat_id", "pred_span", "target_price", "qa_margin", "cls_logit", "score", "p_has_price"]
    if "fold" in df_pred.columns:
        cols.append("fold")
    if pred_col not in cols:
        cols.append(pred_col)
    merged = pd.merge(
        df_true[["chat_id", "vertical", "target"]],
        df_pred[cols],
        on="chat_id",
        how="inner",
        validate="one_to_one",
    )
    merged["pred_used"] = merged[pred_col]
    merged["err_type"] = [classify_error(t, p) for t, p in zip(merged["target"], merged["pred_used"])]
    return merged


def summarize_errors(df: pd.DataFrame, name: str) -> pd.DataFrame:
    rows = []
    for vert in list(VERTICALS) + ["ALL"]:
        sub = df if vert == "ALL" else df[df["vertical"] == vert]
        n = len(sub)
        t_pos = int((sub["target"] != NONE_LABEL).sum())
        p_pos = int((sub["pred_used"] != NONE_LABEL).sum())
        c_ok = int(((sub["target"] != NONE_LABEL) & (sub["target"] == sub["pred_used"])).sum())
        f1 = (2.0 * c_ok / (p_pos + t_pos)) if (p_pos + t_pos) > 0 else 1.0
        prec = (c_ok / p_pos) if p_pos > 0 else 0.0
        rec = (c_ok / t_pos) if t_pos > 0 else 0.0

        fp = int((sub["err_type"] == "FP").sum())
        fn = int((sub["err_type"] == "FN").sum())
        bnd = int((sub["err_type"] == "Boundary").sum())
        wp = int((sub["err_type"] == "WrongPrice").sum())
        tot_err = fp + fn + bnd + wp

        rows.append({
            "split": name,
            "vertical": vert,
            "N": n,
            "T": t_pos,
            "P": p_pos,
            "C": c_ok,
            "F1": f1,
            "Prec": prec,
            "Rec": rec,
            "TotalErr": tot_err,
            "FP": fp,
            "FN": fn,
            "Boundary": bnd,
            "WrongPrice": wp,
        })
    res = pd.DataFrame(rows)
    # Macro F1 row adjustment for ALL
    macro = res[res["vertical"] != "ALL"]["F1"].mean()
    res.loc[res["vertical"] == "ALL", "F1"] = macro
    return res


def format_dialogue_short(payload_json: str, max_chars: int = 800) -> str:
    msgs = json.loads(payload_json)
    lines = []
    for i, m in enumerate(msgs):
        tag = "[B]" if not m["side"] else "[S]"
        txt = m["text"].replace("\n", "\\n")
        lines.append(f"{i}:{tag} {txt}")
    full = " | ".join(lines)
    if len(full) > max_chars:
        return full[:max_chars] + "... [TRUNCATED]"
    return full


def main() -> None:
    raw_train = load_csv_strict(DATA_DIR / "train.csv")
    train_df = deduplicate_train(raw_train)
    val_df = load_csv_strict(DATA_DIR / "val.csv")

    oof_df = load_csv_strict(PREDS_DIR / "rumodernbert_base_v1_oof.csv")
    val_pred_df = load_csv_strict(PREDS_DIR / "rumodernbert_base_v1_val.csv")
    thresholds = json.loads((MODELS_DIR / "thresholds.json").read_text(encoding="utf-8"))

    for df in (oof_df, val_pred_df):
        for col in ("qa_margin", "cls_logit", "score", "p_has_price"):
            df[col] = df[col].astype(float)
    oof_df["fold"] = oof_df["fold"].astype(int)

    # Construct tau=0.0 prediction column
    oof_df["pred_tau0"] = [
        sp if (sp != NONE_LABEL and sc > 0.0) else NONE_LABEL
        for sp, sc in zip(oof_df["pred_span"], oof_df["score"])
    ]
    val_pred_df["pred_tau0"] = [
        sp if (sp != NONE_LABEL and sc > 0.0) else NONE_LABEL
        for sp, sc in zip(val_pred_df["pred_span"], val_pred_df["score"])
    ]

    print("Thresholds:", thresholds)
    print("\n=== Official compute_macro_f1 checks ===")
    print("OOF tau=0.0:", compute_macro_f1(train_df, oof_df, pred_col="pred_tau0"))
    print("OOF tuned  :", compute_macro_f1(train_df, oof_df, pred_col="target_price"))
    print("Nested-OOF :", compute_nested_oof_metrics(oof_df))
    print("VAL tau=0.0:", compute_macro_f1(val_df, val_pred_df, pred_col="pred_tau0"))
    print("VAL tuned  :", compute_macro_f1(val_df, val_pred_df, pred_col="target_price"))

    oof_t0 = build_eval_table(train_df, oof_df, "pred_tau0")
    oof_tuned = build_eval_table(train_df, oof_df, "target_price")
    val_t0 = build_eval_table(val_df, val_pred_df, "pred_tau0")
    val_tuned = build_eval_table(val_df, val_pred_df, "target_price")

    print("\n=== Error Summary Tables ===")
    for name, tbl in [("OOF_tau0", oof_t0), ("OOF_tuned", oof_tuned), ("VAL_tau0", val_t0), ("VAL_tuned", val_tuned)]:
        s = summarize_errors(tbl, name)
        print(f"\n--- {name} ---")
        print(s.to_string(index=False))

    # Inspect Boundary vs WrongPrice examples in OOF tau=0.0 to verify classifier
    oof_full = pd.merge(oof_t0, train_df[["chat_id", "payload"]], on="chat_id", how="left")
    oof_tuned_full = pd.merge(oof_tuned, train_df[["chat_id", "payload"]], on="chat_id", how="left")

    print("\n=== Boundary Mismatch Breakdown (OOF tau=0.0) ===")
    bnd_df = oof_full[oof_full["err_type"] == "Boundary"]
    print(f"Total Boundary in OOF tau=0.0: {len(bnd_df)}")
    for v in VERTICALS:
        sub = bnd_df[bnd_df["vertical"] == v]
        pairs = list(zip(sub["target"], sub["pred_used"]))
        print(f"  {v} ({len(sub)}): {pairs[:15]}")

    print("\n=== WrongPrice Breakdown (OOF tau=0.0) ===")
    wp_df = oof_full[oof_full["err_type"] == "WrongPrice"]
    print(f"Total WrongPrice in OOF tau=0.0: {len(wp_df)}")
    for v in VERTICALS:
        sub = wp_df[wp_df["vertical"] == v]
        pairs = list(zip(sub["target"], sub["pred_used"]))
        print(f"  {v} ({len(sub)}): {pairs[:15]}")

    print("\n=== Deep Dive Services & Realty (OOF tau=0.0, train examples only) ===")
    for v in ("Services", "Realty"):
        sub = oof_full[(oof_full["vertical"] == v) & (oof_full["err_type"] != "OK")]
        print(f"\n--- {v}: total errors={len(sub)} ---")
        for et in ("FP", "FN", "Boundary", "WrongPrice"):
            esub = sub[sub["err_type"] == et].copy()
            if et == "FP":
                esub = esub.sort_values("score", ascending=False)
            elif et == "FN":
                esub = esub.sort_values("score", ascending=True)
            print(f"  [{v} - {et}] count={len(esub)}")
            for _, r in esub.head(10).iterrows():
                print(
                    f"    cid={r['chat_id']} target={r['target']!r} pred={r['pred_used']!r} "
                    f"pred_span={r['pred_span']!r} score={r['score']:.2f} (qa={r['qa_margin']:.2f}, cls={r['cls_logit']:.2f}) | "
                    f"{format_dialogue_short(r['payload'], 450)}"
                )

    print("\n=== Goods & Transport Top Errors (OOF tau=0.0, train examples only) ===")
    for v in ("Goods", "Transport"):
        sub = oof_full[(oof_full["vertical"] == v) & (oof_full["err_type"] != "OK")]
        print(f"\n--- {v}: total errors={len(sub)} ---")
        for et in ("FP", "FN", "Boundary", "WrongPrice"):
            esub = sub[sub["err_type"] == et].copy()
            print(f"  [{v} - {et}] count={len(esub)}")
            for _, r in esub.head(5).iterrows():
                print(
                    f"    cid={r['chat_id']} target={r['target']!r} pred={r['pred_used']!r} "
                    f"score={r['score']:.2f} | {format_dialogue_short(r['payload'], 320)}"
                )


if __name__ == "__main__":
    main()
