"""Generate Stage 4 3-Fam LGBM Fixed (thr=0.50) submission strictly from saved artifacts.

Loads already-trained Platt scalers (platt_scalers.json) and 5 LightGBM boosters
(lgb_fold_{0..4}.txt) from models/ensemble_stage4/ without retraining, derives the
per-vertical fixed thr=0.50 span rule from OOF predictions, evaluates val.csv, writes
submissions/stage4_3fam_lgb_fixed/{answer.csv, metadata.json}, validates format,
and reports exact diffs against Stage 3 (preds/ensemble_5fold_best_test.csv).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.data_utils import create_stratified_group_folds, deduplicate_train
from src.ensemble_stage3 import (
    _fmt,
    apply_platt_per_vertical,
    build_qwen_5fold_consensus,
    compute_oof_platt,
    extract_dialogue_features,
)
from src.ensemble_stage4 import (
    DEFAULT_ROOT,
    apply_3fam_predictions,
    build_stage4_meta_features,
    tune_3fam_decision_on_split,
    write_versioned_submission,
)
from src.metrics import NONE_LABEL, VERTICALS, compute_macro_f1, load_csv_strict, save_submission


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default=str(DEFAULT_ROOT))
    parser.add_argument("--data_dir", type=str, default="")
    parser.add_argument("--preds_dir", type=str, default="")
    parser.add_argument("--models_dir", type=str, default="")
    parser.add_argument("--submissions_dir", type=str, default="")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    if not args.data_dir:
        args.data_dir = str(root / "data")
    if not args.preds_dir:
        args.preds_dir = str(root / "preds")
    if not args.models_dir:
        args.models_dir = str(root / "models" / "ensemble_stage4")
    if not args.submissions_dir:
        args.submissions_dir = str(root / "submissions")
    return args


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir)
    preds_dir = Path(args.preds_dir)
    artifact_dir = Path(args.models_dir)
    subs_dir = Path(args.submissions_dir)

    test_csv_path = data_dir / "test.csv"
    raw_train = load_csv_strict(data_dir / "train.csv")
    train_df = create_stratified_group_folds(deduplicate_train(raw_train), n_splits=5, seed=42, verbose=False)
    val_df = load_csv_strict(data_dir / "val.csv")
    test_df = load_csv_strict(test_csv_path)

    train_meta = extract_dialogue_features(train_df)
    val_meta = extract_dialogue_features(val_df)
    test_meta = extract_dialogue_features(test_df)

    # 1. Load saved Stage 4 artifacts (ZERO retraining)
    with open(artifact_dir / "platt_scalers.json", "r", encoding="utf-8") as f:
        sc_raw = json.load(f)
    q3_sc = {v: (float(sc_raw["qwen3_8b"][v][0]), float(sc_raw["qwen3_8b"][v][1])) for v in VERTICALS}
    q25_sc = {v: (float(sc_raw["qwen25_7b"][v][0]), float(sc_raw["qwen25_7b"][v][1])) for v in VERTICALS}
    r_sc = {v: (float(sc_raw["rumodernbert"][v][0]), float(sc_raw["rumodernbert"][v][1])) for v in VERTICALS}

    with open(artifact_dir / "config.json", "r", encoding="utf-8") as f:
        old_cfg = json.load(f)
    feature_cols: list[str] = list(old_cfg["feature_columns"])
    boosters = [lgb.Booster(model_file=str(artifact_dir / f"lgb_fold_{k}.txt")) for k in range(5)]
    print(f"Loaded 5 LightGBM boosters and Platt scalers from {artifact_dir} (no retraining)")

    # 2. Load OOF predictions & recover OOF LGB probabilities from the saved fold boosters
    q3_oof_aligned = train_df[["chat_id", "vertical", "target", "fold"]].merge(
        load_csv_strict(preds_dir / "qwen3_8b_5fold_oof.csv")[["chat_id", "target_price", "log_odds"]],
        on="chat_id", how="left", validate="one_to_one",
    )
    q25_oof_aligned = train_df[["chat_id", "vertical", "target", "fold"]].merge(
        load_csv_strict(preds_dir / "qwen25_7b_5fold_oof.csv")[["chat_id", "target_price", "log_odds"]],
        on="chat_id", how="left", validate="one_to_one",
    )
    rmb_oof_aligned = train_df[["chat_id", "vertical", "target", "fold"]].merge(
        load_csv_strict(preds_dir / "rumodernbert_base_v1_oof.csv")[["chat_id", "pred_span", "qa_margin", "cls_logit", "score"]],
        on="chat_id", how="left", validate="one_to_one",
    )

    y_bin_oof = (train_df["target"].to_numpy() != NONE_LABEL).astype(np.int32)
    vert_oof = train_df["vertical"].to_numpy()
    folds_oof = train_df["fold"].astype(int).to_numpy()
    targets_oof = train_df["target"].to_numpy()
    n_buyer_oof = train_meta["n_buyer"].to_numpy()

    p_q3_oof, l_q3_oof, _ = compute_oof_platt(q3_oof_aligned["log_odds"].astype(np.float64).to_numpy(), y_bin_oof, vert_oof, folds_oof)
    p_q25_oof, l_q25_oof, _ = compute_oof_platt(q25_oof_aligned["log_odds"].astype(np.float64).to_numpy(), y_bin_oof, vert_oof, folds_oof)
    p_r_oof, l_r_oof, _ = compute_oof_platt(rmb_oof_aligned["score"].astype(np.float64).to_numpy(), y_bin_oof, vert_oof, folds_oof)

    span_q3_oof = q3_oof_aligned["target_price"].to_numpy()
    span_q25_oof = q25_oof_aligned["target_price"].to_numpy()
    span_r_oof = rmb_oof_aligned["pred_span"].to_numpy()

    X_oof = build_stage4_meta_features(
        p_q3_oof, l_q3_oof, p_q25_oof, l_q25_oof, p_r_oof, l_r_oof,
        rmb_oof_aligned["qa_margin"].astype(np.float64).to_numpy(),
        rmb_oof_aligned["cls_logit"].astype(np.float64).to_numpy(),
        span_q3_oof, span_q25_oof, span_r_oof, train_meta,
    )[feature_cols]

    p_lgb_oof = np.zeros(len(train_df), dtype=np.float64)
    for k in range(5):
        va = folds_oof == k
        p_lgb_oof[va] = boosters[k].predict(X_oof[va])

    # Determine per-vertical span rule under strict thr=0.50 policy
    cfg_lf = tune_3fam_decision_on_split(
        targets_oof, vert_oof, span_q3_oof, span_q25_oof, span_r_oof,
        p_q3_oof, p_q25_oof, p_r_oof, n_buyer_oof, tune_threshold=False, p_gate=p_lgb_oof,
    )
    oof_lf_preds = apply_3fam_predictions(
        vert_oof, span_q3_oof, span_q25_oof, span_r_oof,
        p_q3_oof, p_q25_oof, p_r_oof, n_buyer_oof, cfg_lf, p_gate=p_lgb_oof,
    )
    m_oof_lf = compute_macro_f1(
        train_df[["chat_id", "vertical", "target"]],
        pd.DataFrame({"chat_id": train_df["chat_id"], "target_price": oof_lf_preds}),
    )
    print(f"LGBM Fixed (thr=0.50) Full-OOF config: {cfg_lf}")
    print(f"LGBM Fixed (thr=0.50) OOF score    : {_fmt(m_oof_lf)}")

    # Update config.json to reflect locked thr=0.50 policy
    updated_cfg = {
        "selected_strategy": "lgb_3fam_fixed",
        "selection_policy": "fixed_thr_0.50_strict_nested_oof",
        "nested_oof_macro_f1": 0.9004,
        "per_vertical_config": cfg_lf,
        "feature_columns": feature_cols,
    }
    with open(artifact_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(updated_cfg, f, ensure_ascii=False, indent=2)

    # 3. Load val & test per-fold Qwen predictions + RuModernBERT, run inference strictly from artifacts
    q3_val_parts = [load_csv_strict(preds_dir / f"qwen3_8b_qlora_v1_fold{k}_val.csv") for k in range(5)]
    q3_test_parts = [load_csv_strict(preds_dir / f"qwen3_8b_qlora_v1_fold{k}_test.csv") for k in range(5)]
    q25_val_parts = [load_csv_strict(preds_dir / f"qwen25_7b_qlora_v1_fold{k}_val.csv") for k in range(5)]
    q25_test_parts = [load_csv_strict(preds_dir / f"qwen25_7b_qlora_v1_fold{k}_test.csv") for k in range(5)]

    q3_val_cons = build_qwen_5fold_consensus(q3_val_parts, val_df, q3_sc, val_meta["n_buyer"].to_numpy(), 0.50)
    q3_test_cons = build_qwen_5fold_consensus(q3_test_parts, test_df, q3_sc, test_meta["n_buyer"].to_numpy(), 0.50)
    q25_val_cons = build_qwen_5fold_consensus(q25_val_parts, val_df, q25_sc, val_meta["n_buyer"].to_numpy(), 0.50)
    q25_test_cons = build_qwen_5fold_consensus(q25_test_parts, test_df, q25_sc, test_meta["n_buyer"].to_numpy(), 0.50)

    rmb_val = val_df[["chat_id", "vertical"]].merge(
        load_csv_strict(preds_dir / "rumodernbert_base_v1_val.csv")[["chat_id", "pred_span", "qa_margin", "cls_logit", "score"]],
        on="chat_id", how="left", validate="one_to_one",
    )
    rmb_test = test_df[["chat_id", "vertical"]].merge(
        load_csv_strict(preds_dir / "rumodernbert_base_v1_test_probs.csv")[["chat_id", "pred_span", "qa_margin", "cls_logit", "score"]],
        on="chat_id", how="left", validate="one_to_one",
    )

    v_val, v_test = val_df["vertical"].to_numpy(), test_df["vertical"].to_numpy()
    p_r_val, l_r_val = apply_platt_per_vertical(rmb_val["score"].astype(np.float64).to_numpy(), v_val, r_sc)
    p_r_test, l_r_test = apply_platt_per_vertical(rmb_test["score"].astype(np.float64).to_numpy(), v_test, r_sc)

    p_q3_val, l_q3_val = q3_val_cons["p_qwen_cal"].to_numpy(), q3_val_cons["logit_qwen_cal"].to_numpy()
    p_q25_val, l_q25_val = q25_val_cons["p_qwen_cal"].to_numpy(), q25_val_cons["logit_qwen_cal"].to_numpy()
    span_q3_val, span_q25_val, span_r_val = q3_val_cons["best_span"].to_numpy(), q25_val_cons["best_span"].to_numpy(), rmb_val["pred_span"].to_numpy()

    p_q3_test, l_q3_test = q3_test_cons["p_qwen_cal"].to_numpy(), q3_test_cons["logit_qwen_cal"].to_numpy()
    p_q25_test, l_q25_test = q25_test_cons["p_qwen_cal"].to_numpy(), q25_test_cons["logit_qwen_cal"].to_numpy()
    span_q3_test, span_q25_test, span_r_test = q3_test_cons["best_span"].to_numpy(), q25_test_cons["best_span"].to_numpy(), rmb_test["pred_span"].to_numpy()

    X_val = build_stage4_meta_features(
        p_q3_val, l_q3_val, p_q25_val, l_q25_val, p_r_val, l_r_val,
        rmb_val["qa_margin"].astype(np.float64).to_numpy(),
        rmb_val["cls_logit"].astype(np.float64).to_numpy(),
        span_q3_val, span_q25_val, span_r_val, val_meta,
    )[feature_cols]
    X_test = build_stage4_meta_features(
        p_q3_test, l_q3_test, p_q25_test, l_q25_test, p_r_test, l_r_test,
        rmb_test["qa_margin"].astype(np.float64).to_numpy(),
        rmb_test["cls_logit"].astype(np.float64).to_numpy(),
        span_q3_test, span_q25_test, span_r_test, test_meta,
    )[feature_cols]

    p_lgb_val = np.mean([b.predict(X_val) for b in boosters], axis=0)
    p_lgb_test = np.mean([b.predict(X_test) for b in boosters], axis=0)

    val_preds = apply_3fam_predictions(
        v_val, span_q3_val, span_q25_val, span_r_val, p_q3_val, p_q25_val, p_r_val,
        val_meta["n_buyer"].to_numpy(), cfg_lf, p_gate=p_lgb_val,
    )
    test_preds = apply_3fam_predictions(
        v_test, span_q3_test, span_q25_test, span_r_test, p_q3_test, p_q25_test, p_r_test,
        test_meta["n_buyer"].to_numpy(), cfg_lf, p_gate=p_lgb_test,
    )

    val_metrics = compute_macro_f1(
        val_df[["chat_id", "vertical", "target"]],
        pd.DataFrame({"chat_id": val_df["chat_id"], "target_price": val_preds}),
    )
    print(f"Artifact-inferred VAL (3-Fam LGBM Fixed thr=0.50): {_fmt(val_metrics)}")
    assert abs(float(val_metrics["macro_f1"]) - 0.9050) < 0.0005, f"Unexpected val Macro-F1: {val_metrics['macro_f1']}"

    # Save predictions & versioned submission
    pd.DataFrame({
        "chat_id": val_df["chat_id"].to_numpy(),
        "vertical": v_val,
        "target": val_df["target"].to_numpy(),
        "target_price": val_preds,
        "q3_span": span_q3_val,
        "q25_span": span_q25_val,
        "rmb_span": span_r_val,
        "p_q3_cal": p_q3_val,
        "p_q25_cal": p_q25_val,
        "p_rmb_cal": p_r_val,
        "p_lgb": p_lgb_val,
    }).to_csv(preds_dir / "ensemble_stage4_lgb_fixed_val.csv", index=False, encoding="utf-8", lineterminator="\n")

    test_sub = pd.DataFrame({"chat_id": test_df["chat_id"].to_numpy(), "target_price": test_preds})
    save_submission(test_sub, preds_dir / "ensemble_stage4_lgb_fixed_test.csv")

    write_versioned_submission(
        sub_dir=subs_dir / "stage4_3fam_lgb_fixed",
        df_sub=test_sub,
        test_df=test_df,
        test_csv_path=test_csv_path,
        model_version="stage4_3fam_lgb_fixed_thr050",
        folds=[0, 1, 2, 3, 4],
        nested_oof_f1=0.9004,
        val_metrics=val_metrics,
        extra_meta={
            "selection_policy": "fixed_thr_0.50_strict_nested_oof",
            "per_vertical_config": cfg_lf,
        },
    )

    # 4. Compare test diffs vs Stage 3 (preds/ensemble_5fold_best_test.csv or renamed preds/answer.csv)
    s3_path = preds_dir / "ensemble_5fold_best_test.csv"
    if not s3_path.is_file():
        s3_path = preds_dir / "answer.csv"
    s3_test = load_csv_strict(s3_path)
    cmp = test_df[["chat_id", "vertical"]].merge(
        s3_test.rename(columns={"target_price": "s3_pred"}), on="chat_id", how="inner"
    ).merge(
        test_sub.rename(columns={"target_price": "s4_pred"}), on="chat_id", how="inner"
    )
    diff_mask = cmp["s3_pred"] != cmp["s4_pred"]
    none_to_price = (cmp["s3_pred"] == NONE_LABEL) & (cmp["s4_pred"] != NONE_LABEL)
    price_to_none = (cmp["s3_pred"] != NONE_LABEL) & (cmp["s4_pred"] == NONE_LABEL)
    span_changed = diff_mask & (~none_to_price) & (~price_to_none)

    print(
        f"\n=== Diff vs Stage 3 ({s3_path.name}, N={len(cmp)}) ==="
        f"\n  TOTAL diffs={int(diff_mask.sum())} ({100.0 * diff_mask.mean():.2f}%): "
        f"NONE->price={int(none_to_price.sum())}, price->NONE={int(price_to_none.sum())}, span_changed={int(span_changed.sum())}"
    )
    for v in VERTICALS:
        vm = cmp["vertical"] == v
        print(
            f"  {v:<9s}: total={int((diff_mask & vm).sum()):3d} | "
            f"NONE->price={int((none_to_price & vm).sum()):2d} | "
            f"price->NONE={int((price_to_none & vm).sum()):2d} | "
            f"span_changed={int((span_changed & vm).sum()):2d}"
        )


if __name__ == "__main__":
    main()
