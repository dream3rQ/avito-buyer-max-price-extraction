"""Fast test of max_input_tokens=2048 ONLY on chats > 1024 tokens for existing 5-fold Qwen2.5-7B."""

from __future__ import annotations

import gc
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer

from src.data_utils import create_stratified_group_folds, deduplicate_train
from src.ensemble_stage3 import (
    _fmt,
    build_qwen_5fold_consensus,
    compute_oof_platt,
    extract_dialogue_features,
)
from src.llm_utils import format_dialogue_for_llm
from src.metrics import NONE_LABEL, VERTICALS, compute_macro_f1, load_csv_strict
from src.train_qwen_qlora import load_qwen_qlora_model, prepare_sft_records, run_qwen_inference


def find_long_mask(df: pd.DataFrame, tokenizer, threshold: int = 1024) -> np.ndarray:
    mask = np.zeros(len(df), dtype=bool)
    for i, (payload, vertical) in enumerate(zip(df["payload"], df["vertical"])):
        text, _ = format_dialogue_for_llm(payload, vertical)
        n_tok = len(tokenizer.encode(text, add_special_tokens=False))
        if n_tok > threshold:
            mask[i] = True
    return mask


def patch_predictions(orig_df: pd.DataFrame, patch_df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Patch matching chat_id rows into a copy of orig_df and count target_price changes."""
    out = orig_df.copy()
    patch_by_id = patch_df.set_index("chat_id")
    changed = 0
    common_cols = [c for c in patch_df.columns if c in out.columns and c != "chat_id"]
    for col in common_cols:
        out[col] = out[col].astype(object)
    for idx, cid in enumerate(out["chat_id"]):
        if cid in patch_by_id.index:
            old_price = str(out.at[idx, "target_price"])
            new_row = patch_by_id.loc[cid]
            new_price = str(new_row["target_price"])
            if old_price != new_price:
                changed += 1
            for col in common_cols:
                out.at[idx, col] = str(new_row[col])
    return out, changed


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    data_dir = root / "data"
    preds_dir = root / "preds"
    ctx_dir = preds_dir / "ctx2048"
    ctx_dir.mkdir(parents=True, exist_ok=True)
    base_model_dir = root / "models" / "base_qwen25_7b_4bit"
    qlora_dir = root / "models" / "qwen25_7b_qlora_v1"

    t_start = time.time()
    tokenizer = AutoTokenizer.from_pretrained(str(base_model_dir))

    raw_train = load_csv_strict(data_dir / "train.csv")
    train_df = create_stratified_group_folds(deduplicate_train(raw_train), n_splits=5, seed=42, verbose=False)
    val_df = load_csv_strict(data_dir / "val.csv")
    test_df = load_csv_strict(data_dir / "test.csv")

    train_long_mask = find_long_mask(train_df, tokenizer, 1024)
    val_long_mask = find_long_mask(val_df, tokenizer, 1024)
    test_long_mask = find_long_mask(test_df, tokenizer, 1024)

    train_long_df = train_df[train_long_mask].reset_index(drop=True)
    val_long_df = val_df[val_long_mask].reset_index(drop=True)
    test_long_df = test_df[test_long_mask].reset_index(drop=True)
    print(
        f"Long chats (>1024 tokens): train={len(train_long_df)}/{len(train_df)}, "
        f"val={len(val_long_df)}/{len(val_df)}, test={len(test_long_df)}/{len(test_df)}",
        flush=True,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    orig_oof_parts: list[pd.DataFrame] = []
    orig_val_parts: list[pd.DataFrame] = []
    orig_test_parts: list[pd.DataFrame] = []
    new_oof_parts: list[pd.DataFrame] = []
    new_val_parts: list[pd.DataFrame] = []
    new_test_parts: list[pd.DataFrame] = []

    total_oof_changed = 0
    for k in range(5):
        orig_oof_k = load_csv_strict(preds_dir / f"qwen25_7b_qlora_v1_fold{k}_oof.csv")
        orig_val_k = load_csv_strict(preds_dir / f"qwen25_7b_qlora_v1_fold{k}_val.csv")
        orig_test_k = load_csv_strict(preds_dir / f"qwen25_7b_qlora_v1_fold{k}_test.csv")
        orig_oof_parts.append(orig_oof_k)
        orig_val_parts.append(orig_val_k)
        orig_test_parts.append(orig_test_k)

        fold_long_oof = train_long_df[train_long_df["fold"] == k].reset_index(drop=True)
        print(f"\n--- Patching Fold {k} with max_input_tokens=2048 (oof={len(fold_long_oof)}, val={len(val_long_df)}, test={len(test_long_df)}) ---", flush=True)

        model, tok = load_qwen_qlora_model(str(base_model_dir), adapter_dir=qlora_dir / f"fold_{k}")
        try:
            if len(fold_long_oof) > 0:
                recs_oof = prepare_sft_records(fold_long_oof, tok, max_input_tokens=2048, with_targets=True)
                patch_oof, _ = run_qwen_inference(
                    model, recs_oof, tok, eval_batch_size=4, max_batch_tokens=4096, max_new_tokens=16, device=device
                )
                new_oof_k, ch_oof = patch_predictions(orig_oof_k, patch_oof)
            else:
                new_oof_k, ch_oof = orig_oof_k.copy(), 0

            recs_val = prepare_sft_records(val_long_df, tok, max_input_tokens=2048, with_targets=False)
            patch_val, _ = run_qwen_inference(
                model, recs_val, tok, eval_batch_size=4, max_batch_tokens=4096, max_new_tokens=16, device=device
            )
            new_val_k, ch_val = patch_predictions(orig_val_k, patch_val)

            recs_test = prepare_sft_records(test_long_df, tok, max_input_tokens=2048, with_targets=False)
            patch_test, _ = run_qwen_inference(
                model, recs_test, tok, eval_batch_size=4, max_batch_tokens=4096, max_new_tokens=16, device=device
            )
            new_test_k, ch_test = patch_predictions(orig_test_k, patch_test)

            total_oof_changed += ch_oof
            print(f"Fold {k} changed target_price counts: OOF={ch_oof}/{len(fold_long_oof)}, VAL={ch_val}/{len(val_long_df)}, TEST={ch_test}/{len(test_long_df)}", flush=True)

            new_oof_k.to_csv(ctx_dir / f"qwen25_7b_qlora_v1_fold{k}_oof.csv", index=False, encoding="utf-8", lineterminator="\n")
            new_val_k.to_csv(ctx_dir / f"qwen25_7b_qlora_v1_fold{k}_val.csv", index=False, encoding="utf-8", lineterminator="\n")
            new_test_k.to_csv(ctx_dir / f"qwen25_7b_qlora_v1_fold{k}_test.csv", index=False, encoding="utf-8", lineterminator="\n")

            new_oof_parts.append(new_oof_k)
            new_val_parts.append(new_val_k)
            new_test_parts.append(new_test_k)
        finally:
            del model, tok
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # Compare full 5-fold OOF
    orig_oof_all = train_df[["chat_id", "vertical", "target", "fold"]].merge(
        pd.concat(orig_oof_parts, ignore_index=True)[["chat_id", "target_price", "log_odds"]],
        on="chat_id",
        how="left",
        validate="one_to_one",
    )
    new_oof_all = train_df[["chat_id", "vertical", "target", "fold"]].merge(
        pd.concat(new_oof_parts, ignore_index=True)[["chat_id", "target_price", "log_odds"]],
        on="chat_id",
        how="left",
        validate="one_to_one",
    )

    m_oof_orig = compute_macro_f1(train_df[["chat_id", "vertical", "target"]], orig_oof_all[["chat_id", "target_price"]])
    m_oof_new = compute_macro_f1(train_df[["chat_id", "vertical", "target"]], new_oof_all[["chat_id", "target_price"]])
    long_orig_sub = orig_oof_all[orig_oof_all["chat_id"].isin(train_long_df["chat_id"])]
    long_new_sub = new_oof_all[new_oof_all["chat_id"].isin(train_long_df["chat_id"])]
    long_em_orig = float((long_orig_sub["target"] == long_orig_sub["target_price"]).mean())
    long_em_new = float((long_new_sub["target"] == long_new_sub["target_price"]).mean())

    print("\n=== OOF Comparison: ctx=1024 vs ctx=2048 ===")
    print(f"Total changed OOF predictions across {len(train_long_df)} long chats: {total_oof_changed}")
    print(f"Long OOF exact-match acc (N={len(train_long_df)}): 1024={long_em_orig:.4f} -> 2048={long_em_new:.4f}")
    if set(train_long_df["vertical"]) == set(VERTICALS):
        m_long_oof_orig = compute_macro_f1(train_long_df[["chat_id", "vertical", "target"]], long_orig_sub[["chat_id", "target_price"]])
        m_long_oof_new = compute_macro_f1(train_long_df[["chat_id", "vertical", "target"]], long_new_sub[["chat_id", "target_price"]])
        print(f"Long OOF Macro-F1 (N={len(train_long_df)}): 1024 -> {_fmt(m_long_oof_orig)} | 2048 -> {_fmt(m_long_oof_new)}")
    print(f"Full OOF (N={len(train_df)}): 1024 -> {_fmt(m_oof_orig)}")
    print(f"Full OOF (N={len(train_df)}): 2048 -> {_fmt(m_oof_new)}")

    # Compare 5-fold Consensus on VAL and TEST using OOF-fitted Platt scaling
    y_bin_oof = (train_df["target"].to_numpy() != NONE_LABEL).astype(np.int32)
    vert_oof = train_df["vertical"].to_numpy()
    folds_oof = train_df["fold"].astype(int).to_numpy()
    val_meta = extract_dialogue_features(val_df)
    test_meta = extract_dialogue_features(test_df)

    _, _, q_scalers_orig = compute_oof_platt(orig_oof_all["log_odds"].astype(np.float64).to_numpy(), y_bin_oof, vert_oof, folds_oof)
    _, _, q_scalers_new = compute_oof_platt(new_oof_all["log_odds"].astype(np.float64).to_numpy(), y_bin_oof, vert_oof, folds_oof)

    val_cons_orig = build_qwen_5fold_consensus(orig_val_parts, val_df, q_scalers_orig, val_meta["n_buyer"].to_numpy(), prob_threshold=0.50)
    val_cons_new = build_qwen_5fold_consensus(new_val_parts, val_df, q_scalers_new, val_meta["n_buyer"].to_numpy(), prob_threshold=0.50)
    test_cons_orig = build_qwen_5fold_consensus(orig_test_parts, test_df, q_scalers_orig, test_meta["n_buyer"].to_numpy(), prob_threshold=0.50)
    test_cons_new = build_qwen_5fold_consensus(new_test_parts, test_df, q_scalers_new, test_meta["n_buyer"].to_numpy(), prob_threshold=0.50)

    val_changed = int((val_cons_orig["target_price"] != val_cons_new["target_price"]).sum())
    test_changed = int((test_cons_orig["target_price"] != test_cons_new["target_price"]).sum())

    m_val_orig = compute_macro_f1(val_df[["chat_id", "vertical", "target"]], val_cons_orig[["chat_id", "target_price"]])
    m_val_new = compute_macro_f1(val_df[["chat_id", "vertical", "target"]], val_cons_new[["chat_id", "target_price"]])

    print("\n=== VAL/TEST 5-Fold Consensus Comparison: ctx=1024 vs ctx=2048 ===")
    print(f"5-fold Consensus changed predictions: VAL={val_changed}/{len(val_long_df)} long, TEST={test_changed}/{len(test_long_df)} long")
    print(f"VAL Consensus (N={len(val_df)}): 1024 -> {_fmt(m_val_orig)}")
    print(f"VAL Consensus (N={len(val_df)}): 2048 -> {_fmt(m_val_new)}")

    # Print exact delta rows on OOF & VAL consensus
    oof_diffs = orig_oof_all.merge(new_oof_all[["chat_id", "target_price"]], on="chat_id", suffixes=("_1024", "_2048"))
    oof_diffs = oof_diffs[oof_diffs["target_price_1024"] != oof_diffs["target_price_2048"]]
    if len(oof_diffs) > 0:
        print("\nOOF changed rows:")
        for _, r in oof_diffs.iterrows():
            print(f"  cid={r['chat_id']} ({r['vertical']}) T={r['target']!r} | 1024={r['target_price_1024']!r} -> 2048={r['target_price_2048']!r}")

    val_diffs = val_df[["chat_id", "vertical", "target"]].merge(
        val_cons_orig[["chat_id", "target_price"]].rename(columns={"target_price": "p1024"}), on="chat_id"
    ).merge(
        val_cons_new[["chat_id", "target_price"]].rename(columns={"target_price": "p2048"}), on="chat_id"
    )
    val_diffs = val_diffs[val_diffs["p1024"] != val_diffs["p2048"]]
    if len(val_diffs) > 0:
        print("\nVAL Consensus changed rows:")
        for _, r in val_diffs.iterrows():
            print(f"  cid={r['chat_id']} ({r['vertical']}) T={r['target']!r} | 1024={r['p1024']!r} -> 2048={r['p2048']!r}")

    print(f"\nDone in {time.time() - t_start:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
