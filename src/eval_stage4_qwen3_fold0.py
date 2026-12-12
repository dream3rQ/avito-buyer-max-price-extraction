"""Stage 4.1 evaluation: Qwen3-8B (Fold 0) vs Qwen2.5-7B (Fold 0) & first 3-family ensemble test.

All Platt scalers and blend weights are fitted STRICTLY on Fold 0 OOF (N=3,973)
via inner 5-fold StratifiedKFold without peeking at val.csv.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.model_selection import StratifiedKFold

from src.analyze_errors import classify_error, summarize_errors
from src.data_utils import create_stratified_group_folds, deduplicate_train
from src.ensemble_stage3 import (
    _fmt,
    _logit,
    _sigmoid,
    apply_platt_per_vertical,
    extract_dialogue_features,
    fit_platt_per_vertical,
    select_span_by_rule,
)
from src.metrics import NONE_LABEL, VERTICALS, compute_macro_f1, load_csv_strict


def inner_oof_platt_fold0(
    logits: np.ndarray,
    y_bin: np.ndarray,
    verticals: np.ndarray,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, dict[str, tuple[float, float]]]:
    """Fit per-vertical Platt scaling via inner 5-fold StratifiedKFold inside Fold 0 OOF."""
    strat_key = [f"{v}_{y}" for v, y in zip(verticals, y_bin)]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    p_oof = np.empty(len(logits), dtype=np.float64)
    l_oof = np.empty(len(logits), dtype=np.float64)
    for tr_idx, va_idx in skf.split(np.zeros(len(logits)), strat_key):
        scalers = fit_platt_per_vertical(logits[tr_idx], y_bin[tr_idx], verticals[tr_idx])
        p_va, l_va = apply_platt_per_vertical(logits[va_idx], verticals[va_idx], scalers)
        p_oof[va_idx] = p_va
        l_oof[va_idx] = l_va
    full_scalers = fit_platt_per_vertical(logits, y_bin, verticals)
    return p_oof, l_oof, full_scalers


def vote_span_3family(
    spans: list[str],
    probs: list[float],
    weights: list[float],
    n_buyer: int,
    p_final: float,
    thr: float = 0.50,
) -> str:
    if n_buyer == 0 or p_final < thr:
        return NONE_LABEL
    votes: dict[str, float] = {}
    for sp, p, w in zip(spans, probs, weights):
        if sp != NONE_LABEL and sp != "":
            votes[sp] = votes.get(sp, 0.0) + w * (0.5 + 0.5 * float(p))
    if not votes:
        return NONE_LABEL
    return max(votes.keys(), key=lambda s: votes[s])


def evaluate_weighted_ensemble(
    df_ref: pd.DataFrame,
    spans_list: list[np.ndarray],
    probs_list: list[np.ndarray],
    weights: list[float],
    n_buyer: np.ndarray,
    thr: float = 0.50,
) -> tuple[np.ndarray, dict]:
    n = len(df_ref)
    w_arr = np.asarray(weights, dtype=np.float64)
    w_arr = w_arr / w_arr.sum()
    p_blend = np.zeros(n, dtype=np.float64)
    for p_m, w in zip(probs_list, w_arr):
        p_blend += w * p_m

    preds = np.empty(n, dtype=object)
    for i in range(n):
        preds[i] = vote_span_3family(
            [str(sp[i]) for sp in spans_list],
            [float(pr[i]) for pr in probs_list],
            w_arr.tolist(),
            int(n_buyer[i]),
            float(p_blend[i]),
            thr=thr,
        )
    metrics = compute_macro_f1(
        df_ref[["chat_id", "vertical", "target"]],
        pd.DataFrame({"chat_id": df_ref["chat_id"], "target_price": preds}),
    )
    return preds, metrics


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    data_dir = root / "data"
    preds_dir = root / "preds"

    raw_train = load_csv_strict(data_dir / "train.csv")
    train_df = create_stratified_group_folds(deduplicate_train(raw_train), n_splits=5, seed=42, verbose=False)
    oof0_df = train_df[train_df["fold"] == 0].reset_index(drop=True)
    val_df = load_csv_strict(data_dir / "val.csv")

    oof0_meta = extract_dialogue_features(oof0_df)
    val_meta = extract_dialogue_features(val_df)
    nb_oof0 = oof0_meta["n_buyer"].to_numpy()
    nb_val = val_meta["n_buyer"].to_numpy()

    # Load Fold 0 OOF predictions for all 3 families
    q3_oof0 = oof0_df[["chat_id", "vertical", "target"]].merge(
        load_csv_strict(preds_dir / "qwen3_8b_qlora_v1_fold0_oof.csv")[["chat_id", "target_price", "p_has_price", "log_odds", "match_mode"]],
        on="chat_id", how="left", validate="one_to_one",
    )
    q25_oof0 = oof0_df[["chat_id", "vertical", "target"]].merge(
        load_csv_strict(preds_dir / "qwen25_7b_qlora_v1_fold0_oof.csv")[["chat_id", "target_price", "p_has_price", "log_odds", "match_mode"]],
        on="chat_id", how="left", validate="one_to_one",
    )
    rmb_oof_all = load_csv_strict(preds_dir / "rumodernbert_base_v1_oof.csv")
    rmb_oof0 = oof0_df[["chat_id", "vertical", "target"]].merge(
        rmb_oof_all[["chat_id", "pred_span", "target_price", "score", "p_has_price"]],
        on="chat_id", how="left", validate="one_to_one",
    )

    # Load val.csv predictions
    q3_val = val_df[["chat_id", "vertical", "target"]].merge(
        load_csv_strict(preds_dir / "qwen3_8b_qlora_v1_fold0_val.csv")[["chat_id", "target_price", "p_has_price", "log_odds", "match_mode"]],
        on="chat_id", how="left", validate="one_to_one",
    )
    q25_val = val_df[["chat_id", "vertical", "target"]].merge(
        load_csv_strict(preds_dir / "qwen25_7b_qlora_v1_fold0_val.csv")[["chat_id", "target_price", "p_has_price", "log_odds", "match_mode"]],
        on="chat_id", how="left", validate="one_to_one",
    )
    rmb_val = val_df[["chat_id", "vertical", "target"]].merge(
        load_csv_strict(preds_dir / "rumodernbert_base_v1_val.csv")[["chat_id", "pred_span", "target_price", "score", "p_has_price"]],
        on="chat_id", how="left", validate="one_to_one",
    )
    q25_5f_val = val_df[["chat_id", "vertical", "target"]].merge(
        load_csv_strict(preds_dir / "qwen25_7b_5fold_val.csv")[["chat_id", "best_span", "target_price", "p_qwen_cal", "n_qwen_agree"]],
        on="chat_id", how="left", validate="one_to_one",
    )
    ens_5f_val = val_df[["chat_id", "vertical", "target"]].merge(
        load_csv_strict(preds_dir / "ensemble_5fold_best_val.csv")[["chat_id", "target_price", "p_lgb", "qwen_span", "rmb_span"]],
        on="chat_id", how="left", validate="one_to_one",
    )

    print("=== 1. Single-Model Fold 0 Comparison (Fold 0 OOF N=3,973 & VAL N=3,621) ===")
    for name, df_o, df_v in [
        ("RuModernBERT (f0/5f)", rmb_oof0, rmb_val),
        ("Qwen2.5-7B (Fold 0)", q25_oof0, q25_val),
        ("Qwen3-8B   (Fold 0)", q3_oof0, q3_val),
    ]:
        mo = compute_macro_f1(oof0_df[["chat_id", "vertical", "target"]], df_o[["chat_id", "target_price"]])
        mv = compute_macro_f1(val_df[["chat_id", "vertical", "target"]], df_v[["chat_id", "target_price"]])
        print(f"  {name:<22s} | OOF0: {_fmt(mo)}")
        print(f"  {'':<22s} | VAL : {_fmt(mv)}")

    # 2. Inner 5-fold Platt scaling on Fold 0 OOF
    y0 = (oof0_df["target"].to_numpy() != NONE_LABEL).astype(np.int32)
    v0 = oof0_df["vertical"].to_numpy()
    p_q3_oof0, _, q3_scalers = inner_oof_platt_fold0(q3_oof0["log_odds"].astype(np.float64).to_numpy(), y0, v0)
    p_q25_oof0, _, q25_scalers = inner_oof_platt_fold0(q25_oof0["log_odds"].astype(np.float64).to_numpy(), y0, v0)
    p_r_oof0, _, r_scalers = inner_oof_platt_fold0(rmb_oof0["score"].astype(np.float64).to_numpy(), y0, v0)

    print("\n=== 2. Inner 5-Fold Platt Calibration on Fold 0 OOF ===")
    for name, raw_l, p_cal, sc in [
        ("Qwen3-8B", q3_oof0["log_odds"].astype(np.float64).to_numpy(), p_q3_oof0, q3_scalers),
        ("Qwen2.5-7B", q25_oof0["log_odds"].astype(np.float64).to_numpy(), p_q25_oof0, q25_scalers),
        ("RuModernBERT", rmb_oof0["score"].astype(np.float64).to_numpy(), p_r_oof0, r_scalers),
    ]:
        ll_raw = log_loss(y0, _sigmoid(raw_l))
        ll_cal = log_loss(y0, p_cal)
        br_cal = brier_score_loss(y0, p_cal)
        a_str = ", ".join(f"{v[0]}:{sc[v][0]:.2f}" for v in VERTICALS)
        print(f"  {name:<14s}: LogLoss {ll_raw:.4f} -> {ll_cal:.4f} | Brier={br_cal:.4f} | Platt_a=[{a_str}]")

    # 3. Head-to-Head Disagreement Analysis on Fold 0 OOF: Qwen3-8B vs Qwen2.5-7B
    t0 = oof0_df["target"].to_numpy()
    sp_q3_0 = q3_oof0["target_price"].to_numpy()
    sp_q25_0 = q25_oof0["target_price"].to_numpy()
    sp_r_0 = rmb_oof0["pred_span"].to_numpy()

    dis = sp_q3_0 != sp_q25_0
    q3_wins = (sp_q3_0 == t0) & (sp_q25_0 != t0)
    q25_wins = (sp_q25_0 == t0) & (sp_q3_0 != t0)
    both_wrong = dis & (sp_q3_0 != t0) & (sp_q25_0 != t0)
    print(f"\n=== 3. Head-to-Head Disagreement on Fold 0 OOF (total={int(dis.sum())}/{len(t0)}) ===")
    print(f"  Overall: Qwen3 wins={int(q3_wins.sum())}, Qwen2.5 wins={int(q25_wins.sum())}, both_wrong={int(both_wrong.sum())}")
    for v in VERTICALS:
        vm = v0 == v
        print(
            f"    {v:<9s}: dis={int((dis & vm).sum()):3d} | "
            f"Qwen3 wins={int((q3_wins & vm).sum()):2d} | Qwen2.5 wins={int((q25_wins & vm).sum()):2d} | both_wrong={int((both_wrong & vm).sum()):2d}"
        )

    for lbl, preds_arr in [("Qwen2.5_f0_OOF", sp_q25_0), ("Qwen3_f0_OOF", sp_q3_0)]:
        edf = pd.DataFrame({"vertical": v0, "target": t0, "pred_used": preds_arr})
        edf["err_type"] = [classify_error(t, p) for t, p in zip(t0, preds_arr)]
        print(f"\n--- {lbl} ---")
        print(summarize_errors(edf, lbl).to_string(index=False))

    # 4. Apples-to-apples 2-family vs 3-family on Fold 0 OOF (weights chosen strictly by Fold 0 OOF)
    print("\n=== 4. 2-Family vs 3-Family Ensemble on Fold 0 OOF (apples-to-apples Fold 0) ===")
    _, m_2f_oof0 = evaluate_weighted_ensemble(oof0_df, [sp_q25_0, sp_r_0], [p_q25_oof0, p_r_oof0], [0.7, 0.3], nb_oof0)
    print(f"  RMB_f0 + Qwen2.5_f0 (0.3/0.7)          -> {_fmt(m_2f_oof0)}")

    best_3f_w = (0.45, 0.35, 0.20)
    best_3f_f1 = -1.0
    for w_q3, w_q25, w_r in [
        (0.4, 0.4, 0.2),
        (0.45, 0.35, 0.20),
        (0.5, 0.3, 0.2),
        (0.35, 0.45, 0.20),
        (0.5, 0.4, 0.1),
        (0.4, 0.5, 0.1),
    ]:
        _, m_cand = evaluate_weighted_ensemble(
            oof0_df, [sp_q3_0, sp_q25_0, sp_r_0], [p_q3_oof0, p_q25_oof0, p_r_oof0], [w_q3, w_q25, w_r], nb_oof0
        )
        print(f"  RMB_f0 + Q25_f0 + Q3_f0 ({w_r:.2f}/{w_q25:.2f}/{w_q3:.2f}) -> {_fmt(m_cand)}")
        if float(m_cand["macro_f1"]) > best_3f_f1:
            best_3f_f1 = float(m_cand["macro_f1"])
            best_3f_w = (w_q3, w_q25, w_r)

    # 5. Honest val.csv evaluation using Fold-0-OOF-fitted Platt scalers & OOF weights
    v_val = val_df["vertical"].to_numpy()
    p_q3_val, _ = apply_platt_per_vertical(q3_val["log_odds"].astype(np.float64).to_numpy(), v_val, q3_scalers)
    p_q25_val, _ = apply_platt_per_vertical(q25_val["log_odds"].astype(np.float64).to_numpy(), v_val, q25_scalers)
    p_r_val, _ = apply_platt_per_vertical(rmb_val["score"].astype(np.float64).to_numpy(), v_val, r_scalers)

    sp_q3_val = q3_val["target_price"].to_numpy()
    sp_q25_val = q25_val["target_price"].to_numpy()
    sp_r_val = rmb_val["pred_span"].to_numpy()

    print("\n=== 5. Honest VAL.CSV Evaluation (zero tuning on val) ===")
    _, mv_2f_f0 = evaluate_weighted_ensemble(val_df, [sp_q25_val, sp_r_val], [p_q25_val, p_r_val], [0.7, 0.3], nb_val)
    _, mv_3f_f0 = evaluate_weighted_ensemble(
        val_df, [sp_q3_val, sp_q25_val, sp_r_val], [p_q3_val, p_q25_val, p_r_val], list(best_3f_w), nb_val
    )
    print(f"  (i)  RMB_5f + Qwen2.5_f0 (0.3/0.7)          -> {_fmt(mv_2f_f0)}")
    print(f"       RMB_5f + Q25_f0 + Q3_f0 {best_3f_w}   -> {_fmt(mv_3f_f0)}")

    # (ii) Qwen2.5_5f vs Qwen2.5_5f + Qwen3_f0
    p_q25_5f_val = q25_5f_val["p_qwen_cal"].astype(np.float64).to_numpy()
    sp_q25_5f_val = q25_5f_val["best_span"].to_numpy()
    mv_q25_5f = compute_macro_f1(val_df[["chat_id", "vertical", "target"]], q25_5f_val[["chat_id", "target_price"]])
    _, mv_q25_5f_plus_q3 = evaluate_weighted_ensemble(
        val_df,
        [sp_q25_5f_val, sp_q3_val],
        [p_q25_5f_val, p_q3_val],
        [0.75, 0.25],
        nb_val,
    )
    print(f"  (ii) Qwen2.5_5f baseline                    -> {_fmt(mv_q25_5f)}")
    print(f"       Qwen2.5_5f (0.75) + Qwen3_f0 (0.25)    -> {_fmt(mv_q25_5f_plus_q3)}")

    # (iii) LightGBM 5f (0.9066) vs adding Qwen3_f0 with a-priori 1/5 fold weight w_q3=0.20 (no val tuning)
    p_lgb_val = ens_5f_val["p_lgb"].astype(np.float64).to_numpy()
    sp_lgb_cand = np.where(ens_5f_val["qwen_span"].to_numpy() != NONE_LABEL, ens_5f_val["qwen_span"].to_numpy(), ens_5f_val["rmb_span"].to_numpy())
    mv_lgb = compute_macro_f1(val_df[["chat_id", "vertical", "target"]], ens_5f_val[["chat_id", "target_price"]])
    print(f"  (iii) LightGBM 5f (RMB_5f + Qwen2.5_5f)     -> {_fmt(mv_lgb)}")
    _, mv_lgb_q3 = evaluate_weighted_ensemble(
        val_df,
        [sp_lgb_cand, sp_q3_val],
        [p_lgb_val, p_q3_val],
        [0.80, 0.20],
        nb_val,
    )
    print(f"        LGB_5f (0.80) + Qwen3_f0 (0.20)       -> {_fmt(mv_lgb_q3)}")


if __name__ == "__main__":
    main()
