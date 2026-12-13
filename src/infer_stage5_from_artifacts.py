"""Standalone artifact-only inference for Stage 5 (4-Family Meta-Ensemble, Stepik 0.93542).

Loads saved Platt scalers, per-vertical configs, and 5 LightGBM boosters from
models/ensemble_stage5/ without retraining or reading train.csv, reproduces val.csv
metrics, and exports validated test submission -> submissions/stage5_<strategy>_repro/.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.ensemble_stage3 import (
    _fmt,
    apply_platt_per_vertical,
    build_qwen_5fold_consensus,
    extract_dialogue_features,
)
from src.ensemble_stage4 import sha256_file, write_versioned_submission
from src.ensemble_stage5 import (
    apply_nfamily_predictions,
    build_nfamily_meta_features,
    compute_linear_platt_probs,
    repostprocess_llm_df,
)
from src.metrics import VERTICALS, compute_macro_f1, load_csv_strict

DEFAULT_ROOT = Path(__file__).resolve().parents[1]

FAMILY_PRED_PREFIXES = {
    "avibe": "avibe_8b_qlora_v1",
    "q3": "qwen3_8b_qlora_v1",
    "q25": "qwen25_7b_qlora_v1",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default=str(DEFAULT_ROOT))
    parser.add_argument("--data_dir", type=str, default="")
    parser.add_argument("--preds_dir", type=str, default="")
    parser.add_argument("--models_dir", type=str, default="")
    parser.add_argument("--submissions_dir", type=str, default="")
    parser.add_argument("--strategy", type=str, choices=["lgb_4fam", "platt_4fam", "hybrid_4fam"], default="lgb_4fam")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    if not args.data_dir:
        args.data_dir = str(root / "data")
    if not args.preds_dir:
        args.preds_dir = str(root / "preds")
    if not args.models_dir:
        args.models_dir = str(root / "models" / "ensemble_stage5")
    if not args.submissions_dir:
        args.submissions_dir = str(root / "submissions")
    return args


def _load_val_test_parts(
    prefix: str,
    preds_dir: Path,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    repostprocess: bool,
) -> tuple[list[pd.DataFrame], list[pd.DataFrame]]:
    val_parts, test_parts = [], []
    for k in range(5):
        val_k = load_csv_strict(preds_dir / f"{prefix}_fold{k}_val.csv")
        test_k = load_csv_strict(preds_dir / f"{prefix}_fold{k}_test.csv")
        if repostprocess:
            val_k, _ = repostprocess_llm_df(val_k, val_df)
            test_k, _ = repostprocess_llm_df(test_k, test_df)
        assert len(val_k) == len(val_df), f"{prefix} Fold {k} val row mismatch"
        assert len(test_k) == len(test_df), f"{prefix} Fold {k} test row mismatch"
        val_parts.append(val_k)
        test_parts.append(test_k)
    return val_parts, test_parts


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir)
    preds_dir = Path(args.preds_dir)
    artifact_dir = Path(args.models_dir)
    subs_dir = Path(args.submissions_dir)

    with open(artifact_dir / "config.json", "r", encoding="utf-8") as f:
        cfg_raw = json.load(f)
    with open(artifact_dir / "platt_scalers.json", "r", encoding="utf-8") as f:
        sc_raw = json.load(f)

    fam_names: list[str] = list(cfg_raw["families"])
    feature_cols: list[str] = list(cfg_raw["feature_columns"])
    repostprocess = bool(cfg_raw.get("repostprocessed", True))
    scalers = {
        fam: {v: (float(sc_raw[fam][v][0]), float(sc_raw[fam][v][1])) for v in VERTICALS}
        for fam in fam_names
    }
    boosters = [lgb.Booster(model_file=str(artifact_dir / f"lgb_fold_{k}.txt")) for k in range(5)]
    print(f"Loaded Stage 5 artifacts from {artifact_dir} (strategy={args.strategy}, repostprocess={repostprocess})")

    test_csv_path = data_dir / "test.csv"
    val_df = load_csv_strict(data_dir / "val.csv")
    test_df = load_csv_strict(test_csv_path)
    val_meta = extract_dialogue_features(val_df)
    test_meta = extract_dialogue_features(test_df)
    v_val, v_test = val_df["vertical"].to_numpy(), test_df["vertical"].to_numpy()
    nb_val, nb_test = val_meta["n_buyer"].to_numpy(), test_meta["n_buyer"].to_numpy()

    probs_val: dict[str, np.ndarray] = {}
    logits_val: dict[str, np.ndarray] = {}
    spans_val: dict[str, np.ndarray] = {}
    probs_test: dict[str, np.ndarray] = {}
    logits_test: dict[str, np.ndarray] = {}
    spans_test: dict[str, np.ndarray] = {}

    for fam in fam_names:
        if fam == "rmb":
            rmb_val = val_df[["chat_id", "vertical"]].merge(
                load_csv_strict(preds_dir / "rumodernbert_base_v1_val.csv")[["chat_id", "pred_span", "qa_margin", "cls_logit", "score"]],
                on="chat_id", how="left", validate="one_to_one",
            )
            rmb_test = test_df[["chat_id", "vertical"]].merge(
                load_csv_strict(preds_dir / "rumodernbert_base_v1_test_probs.csv")[["chat_id", "pred_span", "qa_margin", "cls_logit", "score"]],
                on="chat_id", how="left", validate="one_to_one",
            )
            p_rv, l_rv = apply_platt_per_vertical(rmb_val["score"].astype(np.float64).to_numpy(), v_val, scalers["rmb"])
            p_rt, l_rt = apply_platt_per_vertical(rmb_test["score"].astype(np.float64).to_numpy(), v_test, scalers["rmb"])
            probs_val["rmb"], logits_val["rmb"], spans_val["rmb"] = p_rv, l_rv, rmb_val["pred_span"].to_numpy()
            probs_test["rmb"], logits_test["rmb"], spans_test["rmb"] = p_rt, l_rt, rmb_test["pred_span"].to_numpy()
            qa_margin_val = rmb_val["qa_margin"].astype(np.float64).to_numpy()
            cls_logit_val = rmb_val["cls_logit"].astype(np.float64).to_numpy()
            qa_margin_test = rmb_test["qa_margin"].astype(np.float64).to_numpy()
            cls_logit_test = rmb_test["cls_logit"].astype(np.float64).to_numpy()
        else:
            val_parts, test_parts = _load_val_test_parts(
                FAMILY_PRED_PREFIXES[fam], preds_dir, val_df, test_df, repostprocess=repostprocess
            )
            val_cons = build_qwen_5fold_consensus(val_parts, val_df, scalers[fam], nb_val, 0.50)
            test_cons = build_qwen_5fold_consensus(test_parts, test_df, scalers[fam], nb_test, 0.50)
            probs_val[fam] = val_cons["p_qwen_cal"].to_numpy()
            logits_val[fam] = val_cons["logit_qwen_cal"].to_numpy()
            spans_val[fam] = val_cons["best_span"].to_numpy()
            probs_test[fam] = test_cons["p_qwen_cal"].to_numpy()
            logits_test[fam] = test_cons["logit_qwen_cal"].to_numpy()
            spans_test[fam] = test_cons["best_span"].to_numpy()

    platt_cfg: dict[str, dict[str, Any]] = cfg_raw["platt_weights_4fam"]
    lgb_cfg: dict[str, dict[str, Any]] = cfg_raw["lgb_config_4fam"]
    hybrid_cfg: dict[str, dict[str, Any]] = cfg_raw["hybrid_config_4fam"]

    if args.strategy == "platt_4fam":
        active_cfg = platt_cfg
        gate_val, gate_test = None, None
    else:
        X_val = build_nfamily_meta_features(fam_names, probs_val, logits_val, spans_val, qa_margin_val, cls_logit_val, val_meta)[feature_cols]
        X_test = build_nfamily_meta_features(fam_names, probs_test, logits_test, spans_test, qa_margin_test, cls_logit_test, test_meta)[feature_cols]
        p_lgb_val = np.mean([b.predict(X_val) for b in boosters], axis=0)
        p_lgb_test = np.mean([b.predict(X_test) for b in boosters], axis=0)
        if args.strategy == "lgb_4fam":
            active_cfg = lgb_cfg
            gate_val, gate_test = p_lgb_val, p_lgb_test
        else:
            active_cfg = hybrid_cfg
            p_platt_val = compute_linear_platt_probs(fam_names, v_val, probs_val, platt_cfg)
            p_platt_test = compute_linear_platt_probs(fam_names, v_test, probs_test, platt_cfg)
            gate_val = 0.5 * p_lgb_val + 0.5 * p_platt_val
            gate_test = 0.5 * p_lgb_test + 0.5 * p_platt_test

    val_preds = apply_nfamily_predictions(fam_names, v_val, spans_val, probs_val, nb_val, active_cfg, gate_val)
    test_preds = apply_nfamily_predictions(fam_names, v_test, spans_test, probs_test, nb_test, active_cfg, gate_test)

    val_metrics = compute_macro_f1(
        val_df[["chat_id", "vertical", "target"]],
        pd.DataFrame({"chat_id": val_df["chat_id"], "target_price": val_preds}),
    )
    print(f"Artifact-inferred VAL ({args.strategy}): {_fmt(val_metrics)}")

    test_sub = pd.DataFrame({"chat_id": test_df["chat_id"].to_numpy(), "target_price": test_preds})
    out_dir = subs_dir / f"stage5_{args.strategy}_repro"
    meta = write_versioned_submission(
        sub_dir=out_dir,
        df_sub=test_sub,
        test_df=test_df,
        test_csv_path=test_csv_path,
        model_version=f"stage5_{args.strategy}_from_artifacts",
        folds=[0, 1, 2, 3, 4],
        nested_oof_f1=float(cfg_raw.get("nested_oof_macro_f1", 0.0)) if args.strategy == "platt_4fam" else None,
        val_metrics=val_metrics,
        extra_meta={"per_vertical_config": active_cfg},
    )

    orig_sub = subs_dir / f"stage5_{args.strategy}" / "answer.csv"
    if orig_sub.is_file():
        orig_sha = sha256_file(orig_sub)
        repro_sha = meta["output_answer_sha256"]
        print(f"SHA256 match vs {orig_sub}: {orig_sha == repro_sha} ({repro_sha})")


if __name__ == "__main__":
    main()
