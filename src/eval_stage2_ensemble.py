"""Calibrated Stage 2 Ensemble & Disagreement Analysis: RuModernBERT vs Qwen2.5-7B QLoRA."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.model_selection import StratifiedKFold
from transformers import AutoTokenizer

from src.analyze_errors import classify_error, format_dialogue_short, summarize_errors
from src.data_utils import create_stratified_group_folds, deduplicate_train
from src.metrics import NONE_LABEL, VERTICALS, compute_macro_f1, compute_vertical_f1, load_csv_strict
from src.train import format_metrics_line

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
PREDS_DIR = ROOT / "preds"
BASE_QWEN_DIR = ROOT / "models" / "base_qwen25_7b_4bit"


def _rmb_tau0_pred(df: pd.DataFrame) -> list[str]:
    return [
        sp if (sp != NONE_LABEL and float(sc) > 0.0) else NONE_LABEL
        for sp, sc in zip(df["pred_span"].tolist(), df["score"].tolist())
    ]


def _prob_to_logit(p: np.ndarray) -> np.ndarray:
    pc = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(pc / (1.0 - pc))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-xc))


def verify_none_tokenization() -> None:
    """Verify Qwen2.5 tokenization of NONE variants vs unrelated words starting with N."""
    tok = AutoTokenizer.from_pretrained(str(BASE_QWEN_DIR), local_files_only=True)
    print("=== Qwen2.5 Tokenizer NONE Check ===")
    for word in ("NONE", "none", "None", "N", "NO", "Нет", "Number", "Новый", "Ниже"):
        ids = tok.encode(word, add_special_tokens=False)
        toks = tok.convert_ids_to_tokens(ids)
        print(f"  {word:8s} -> ids={ids} toks={toks}")


def fit_platt_inner_oof(
    logits: np.ndarray,
    y_true: np.ndarray,
    verticals: np.ndarray,
    n_splits: int = 5,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, LogisticRegression, dict[str, LogisticRegression]]:
    """Produce unbiased inner-OOF Platt-calibrated probabilities (global & per-vertical) inside Fold 0 OOF."""
    strat = np.array([f"{v}_{int(y)}" for v, y in zip(verticals, y_true)])
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    p_global_oof = np.zeros(len(logits), dtype=np.float64)
    p_vert_oof = np.zeros(len(logits), dtype=np.float64)

    for tr_idx, va_idx in skf.split(logits, strat):
        lr_g = LogisticRegression(C=1e4, max_iter=500)
        lr_g.fit(logits[tr_idx, None], y_true[tr_idx])
        p_global_oof[va_idx] = lr_g.predict_proba(logits[va_idx, None])[:, 1]

        for v in VERTICALS:
            tr_m = tr_idx[verticals[tr_idx] == v]
            va_m = va_idx[verticals[va_idx] == v]
            lr_v = LogisticRegression(C=1e4, max_iter=500)
            lr_v.fit(logits[tr_m, None], y_true[tr_m])
            p_vert_oof[va_m] = lr_v.predict_proba(logits[va_m, None])[:, 1]

    lr_full_g = LogisticRegression(C=1e4, max_iter=500)
    lr_full_g.fit(logits[:, None], y_true)
    lr_full_v: dict[str, LogisticRegression] = {}
    for v in VERTICALS:
        m = verticals == v
        lr_v = LogisticRegression(C=1e4, max_iter=500)
        lr_v.fit(logits[m, None], y_true[m])
        lr_full_v[v] = lr_v

    return p_global_oof, p_vert_oof, lr_full_g, lr_full_v


def apply_platt_scalers(
    logits: np.ndarray,
    verticals: np.ndarray,
    lr_global: LogisticRegression,
    lr_by_vert: dict[str, LogisticRegression],
    use_per_vertical: bool = False,
) -> np.ndarray:
    if not use_per_vertical:
        return lr_global.predict_proba(logits[:, None])[:, 1]
    out = np.zeros(len(logits), dtype=np.float64)
    for v in VERTICALS:
        m = verticals == v
        out[m] = lr_by_vert[v].predict_proba(logits[m, None])[:, 1]
    return out


def analyze_span_disagreements(merged_oof: pd.DataFrame) -> None:
    """Analyze Fold 0 OOF cases where both models predict non-NONE with different spans."""
    both_pos = merged_oof[
        (merged_oof["qwen_pred"] != NONE_LABEL)
        & (merged_oof["rmb_span"] != NONE_LABEL)
        & (merged_oof["qwen_pred"] != merged_oof["rmb_span"])
    ].copy()

    both_pos["disagree_type"] = [
        classify_error(q, r) for q, r in zip(both_pos["qwen_pred"], both_pos["rmb_span"])
    ]
    print(f"\n=== Fold 0 OOF Span Disagreements (both non-NONE, unequal): n={len(both_pos)} ===")
    for dtype in ("Boundary", "WrongPrice"):
        sub = both_pos[both_pos["disagree_type"] == dtype]
        q_ok = int((sub["qwen_pred"] == sub["target"]).sum())
        r_ok = int((sub["rmb_span"] == sub["target"]).sum())
        neither = len(sub) - q_ok - r_ok
        print(f"  {dtype:10s} (n={len(sub):3d}): Qwen right={q_ok:3d} ({q_ok/max(1,len(sub)):.1%}), RMB right={r_ok:3d} ({r_ok/max(1,len(sub)):.1%}), Neither={neither:3d}")
        for v in VERTICALS:
            vsub = sub[sub["vertical"] == v]
            if len(vsub) == 0:
                continue
            vq = int((vsub["qwen_pred"] == vsub["target"]).sum())
            vr = int((vsub["rmb_span"] == vsub["target"]).sum())
            print(f"    {v:10s} (n={len(vsub):2d}): Qwen={vq:2d}, RMB={vr:2d}")


def blend_calibrated(
    merged: pd.DataFrame,
    p_qwen_col: str,
    p_rmb_col: str,
    mode: str,
    weights_by_vert: dict[str, float],
    span_rule: str = "qwen",
) -> list[str]:
    """Blend calibrated probabilities or log-odds and pick span per specified rule."""
    out: list[str] = []
    for row in merged.itertuples(index=False):
        vert = row.vertical
        w_q = float(weights_by_vert.get(vert, 0.5))
        p_q = float(getattr(row, p_qwen_col))
        p_r = float(getattr(row, p_rmb_col))
        q_span = row.qwen_pred
        r_span = row.rmb_span

        if w_q >= 0.999:
            out.append(q_span)
            continue
        if w_q <= 0.001:
            out.append(row.rmb_pred)
            continue

        if mode == "prob":
            has_price = (w_q * p_q + (1.0 - w_q) * p_r) > 0.5
        elif mode == "logit":
            lq = math.log(max(1e-6, min(1.0 - 1e-6, p_q)) / (1.0 - max(1e-6, min(1.0 - 1e-6, p_q))))
            lr = math.log(max(1e-6, min(1.0 - 1e-6, p_r)) / (1.0 - max(1e-6, min(1.0 - 1e-6, p_r))))
            has_price = (w_q * lq + (1.0 - w_q) * lr) > 0.0
        else:
            raise ValueError(mode)

        if not has_price:
            out.append(NONE_LABEL)
            continue

        if q_span != NONE_LABEL and r_span != NONE_LABEL:
            if q_span == r_span:
                out.append(q_span)
            elif span_rule == "qwen":
                out.append(q_span)
            elif span_rule == "rmb":
                out.append(r_span)
            elif span_rule == "higher_conf":
                out.append(q_span if p_q >= p_r else r_span)
            elif span_rule == "hybrid_boundary_rmb":
                dtype = classify_error(q_span, r_span)
                out.append(r_span if dtype == "Boundary" else q_span)
            else:
                raise ValueError(span_rule)
        elif q_span != NONE_LABEL:
            out.append(q_span)
        elif r_span != NONE_LABEL:
            out.append(r_span)
        else:
            out.append(NONE_LABEL)
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--qwen_oof", type=str, default=str(PREDS_DIR / "qwen25_7b_qlora_v1_fold0_oof.csv"))
    parser.add_argument("--qwen_val", type=str, default=str(PREDS_DIR / "qwen25_7b_qlora_v1_fold0_val.csv"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    verify_none_tokenization()

    raw_train = load_csv_strict(DATA_DIR / "train.csv")
    folded = create_stratified_group_folds(deduplicate_train(raw_train), n_splits=5, seed=42, verbose=False)
    fold0_true = folded[folded["fold"] == 0].reset_index(drop=True)
    val_true = load_csv_strict(DATA_DIR / "val.csv")

    rmb_oof_all = load_csv_strict(PREDS_DIR / "rumodernbert_base_v1_oof.csv")
    rmb_oof0 = rmb_oof_all[rmb_oof_all["fold"] == "0"].reset_index(drop=True)
    rmb_val = load_csv_strict(PREDS_DIR / "rumodernbert_base_v1_val.csv")

    qwen_oof0 = load_csv_strict(args.qwen_oof)
    qwen_val = load_csv_strict(args.qwen_val)

    for df in (rmb_oof0, rmb_val):
        for col in ("score", "p_has_price"):
            df[col] = df[col].astype(float)
    for df in (qwen_oof0, qwen_val):
        for col in ("p_has_price", "log_odds"):
            df[col] = df[col].astype(float)

    rmb_oof0["target_price"] = _rmb_tau0_pred(rmb_oof0)
    rmb_val["target_price"] = _rmb_tau0_pred(rmb_val)

    print("\n=== Single Models (Fold 0 OOF, N=3973) ===")
    print("RuModernBERT Fold 0:", format_metrics_line(compute_macro_f1(fold0_true, rmb_oof0)))
    print("Qwen2.5-7B   Fold 0:", format_metrics_line(compute_macro_f1(fold0_true, qwen_oof0)))

    print("\n=== Single Models (Honest val.csv, N=3621) ===")
    print("RuModernBERT 5-fold:", format_metrics_line(compute_macro_f1(val_true, rmb_val)))
    print("Qwen2.5-7B   Fold 0:", format_metrics_line(compute_macro_f1(val_true, qwen_val)))

    # Merge Fold 0 OOF & Val tables
    m_oof = pd.merge(
        fold0_true[["chat_id", "vertical", "target"]],
        rmb_oof0[["chat_id", "pred_span", "score", "p_has_price", "target_price"]].rename(
            columns={"pred_span": "rmb_span", "score": "rmb_logit", "p_has_price": "rmb_prob_raw", "target_price": "rmb_pred"}
        ),
        on="chat_id",
        validate="one_to_one",
    )
    m_oof = pd.merge(
        m_oof,
        qwen_oof0[["chat_id", "target_price", "p_has_price", "log_odds"]].rename(
            columns={"target_price": "qwen_pred", "p_has_price": "qwen_prob_raw", "log_odds": "qwen_logit"}
        ),
        on="chat_id",
        validate="one_to_one",
    )

    m_val = pd.merge(
        val_true[["chat_id", "vertical", "target"]],
        rmb_val[["chat_id", "pred_span", "score", "p_has_price", "target_price"]].rename(
            columns={"pred_span": "rmb_span", "score": "rmb_logit", "p_has_price": "rmb_prob_raw", "target_price": "rmb_pred"}
        ),
        on="chat_id",
        validate="one_to_one",
    )
    m_val = pd.merge(
        m_val,
        qwen_val[["chat_id", "target_price", "p_has_price", "log_odds"]].rename(
            columns={"target_price": "qwen_pred", "p_has_price": "qwen_prob_raw", "log_odds": "qwen_logit"}
        ),
        on="chat_id",
        validate="one_to_one",
    )

    # 1. Platt Scaling inside Fold 0 OOF (5-fold inner CV)
    y_oof = (m_oof["target"] != NONE_LABEL).astype(int).to_numpy()
    verts_oof = m_oof["vertical"].to_numpy()

    p_rmb_g, p_rmb_v, lr_rmb_g, lr_rmb_v = fit_platt_inner_oof(m_oof["rmb_logit"].to_numpy(), y_oof, verts_oof)
    p_qwen_g, p_qwen_v, lr_qwen_g, lr_qwen_v = fit_platt_inner_oof(m_oof["qwen_logit"].to_numpy(), y_oof, verts_oof)

    m_oof["p_rmb_cal_g"] = p_rmb_g
    m_oof["p_qwen_cal_g"] = p_qwen_g
    m_oof["p_rmb_cal_v"] = p_rmb_v
    m_oof["p_qwen_cal_v"] = p_qwen_v

    print("\n=== Platt Calibration Quality on Unbiased Inner-OOF (Fold 0 OOF, N=3973) ===")
    for name, raw_p, cal_g, cal_v, lr_g in [
        ("RuModernBERT", m_oof["rmb_prob_raw"].to_numpy(), p_rmb_g, p_rmb_v, lr_rmb_g),
        ("Qwen2.5-7B  ", m_oof["qwen_prob_raw"].to_numpy(), p_qwen_g, p_qwen_v, lr_qwen_g),
    ]:
        ll_raw = log_loss(y_oof, np.clip(raw_p, 1e-6, 1 - 1e-6))
        ll_g = log_loss(y_oof, cal_g)
        ll_v = log_loss(y_oof, cal_v)
        br_raw = brier_score_loss(y_oof, raw_p)
        br_g = brier_score_loss(y_oof, cal_g)
        br_v = brier_score_loss(y_oof, cal_v)
        print(
            f"  {name}: LogLoss raw={ll_raw:.4f} -> global={ll_g:.4f}, per_vert={ll_v:.4f} | "
            f"Brier raw={br_raw:.4f} -> global={br_g:.4f}, per_vert={br_v:.4f} | "
            f"Platt(a={float(lr_g.coef_[0][0]):.4f}, b={float(lr_g.intercept_[0]):.4f})"
        )

    use_vert_platt = (
        log_loss(y_oof, p_rmb_v) + log_loss(y_oof, p_qwen_v)
        < log_loss(y_oof, p_rmb_g) + log_loss(y_oof, p_qwen_g)
    )
    print(f"Selected Platt mode on inner-OOF LogLoss: {'per_vertical' if use_vert_platt else 'global'}")
    p_rmb_oof_col = "p_rmb_cal_v" if use_vert_platt else "p_rmb_cal_g"
    p_qwen_oof_col = "p_qwen_cal_v" if use_vert_platt else "p_qwen_cal_g"

    # Transform val.csv strictly using Fold 0 OOF Platt scalers
    m_val["p_rmb_cal"] = apply_platt_scalers(
        m_val["rmb_logit"].to_numpy(), m_val["vertical"].to_numpy(), lr_rmb_g, lr_rmb_v, use_per_vertical=use_vert_platt
    )
    m_val["p_qwen_cal"] = apply_platt_scalers(
        m_val["qwen_logit"].to_numpy(), m_val["vertical"].to_numpy(), lr_qwen_g, lr_qwen_v, use_per_vertical=use_vert_platt
    )

    # 2. Span Disagreement Analysis on Fold 0 OOF
    analyze_span_disagreements(m_oof)

    print("\n=== Span Rule Comparison on Fold 0 OOF (calibrated 50/50 log-odds blend) ===")
    for rule in ("qwen", "rmb", "higher_conf", "hybrid_boundary_rmb"):
        preds = blend_calibrated(m_oof, p_qwen_oof_col, p_rmb_oof_col, "logit", {v: 0.5 for v in VERTICALS}, span_rule=rule)
        m_oof["tmp"] = preds
        res = compute_macro_f1(fold0_true, m_oof[["chat_id", "tmp"]].rename(columns={"tmp": "target_price"}))
        print(f"  span_rule={rule:20s}: " + format_metrics_line(res))

    # Pick best span rule on Fold 0 OOF
    best_rule = "qwen"
    best_rule_macro = -1.0
    for rule in ("qwen", "rmb", "higher_conf", "hybrid_boundary_rmb"):
        preds = blend_calibrated(m_oof, p_qwen_oof_col, p_rmb_oof_col, "logit", {v: 0.5 for v in VERTICALS}, span_rule=rule)
        m_oof["tmp"] = preds
        res = compute_macro_f1(fold0_true, m_oof[["chat_id", "tmp"]].rename(columns={"tmp": "target_price"}))
        if float(res["macro_f1"]) > best_rule_macro:
            best_rule_macro = float(res["macro_f1"])
            best_rule = rule
    print(f"Best OOF span_rule: {best_rule}")

    # 3. Calibrated Blend Comparison on Fold 0 OOF -> Apply cleanly to val.csv
    # Grid global w_q on Fold 0 OOF
    best_global_w = 0.5
    best_global_f1 = -1.0
    for w in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
        preds = blend_calibrated(m_oof, p_qwen_oof_col, p_rmb_oof_col, "logit", {v: w for v in VERTICALS}, span_rule=best_rule)
        m_oof["tmp"] = preds
        res = compute_macro_f1(fold0_true, m_oof[["chat_id", "tmp"]].rename(columns={"tmp": "target_price"}))
        if float(res["macro_f1"]) > best_global_f1:
            best_global_f1 = float(res["macro_f1"])
            best_global_w = w

    # Per-vertical w_q on Fold 0 OOF
    best_vert_w: dict[str, float] = {}
    for vert in VERTICALS:
        v_sub = m_oof[m_oof["vertical"] == vert]
        bw, bf = 0.5, -1.0
        for w in (0.4, 0.5, 0.6, 0.7, 0.8, 1.0):
            vp = blend_calibrated(v_sub, p_qwen_oof_col, p_rmb_oof_col, "logit", {vert: w}, span_rule=best_rule)
            vf1 = float(compute_vertical_f1(v_sub["target"].tolist(), vp)["f1"])
            if vf1 > bf:
                bf = vf1
                bw = w
        best_vert_w[vert] = bw

    print(f"\nOOF-selected global w_q={best_global_w:.2f}, per-vert w_q={best_vert_w}")
    configs = [
        ("Calibrated Prob 50/50", "prob", {v: 0.5 for v in VERTICALS}, best_rule),
        ("Calibrated Logit 50/50", "logit", {v: 0.5 for v in VERTICALS}, best_rule),
        (f"Calibrated Logit global w={best_global_w:.1f}", "logit", {v: best_global_w for v in VERTICALS}, best_rule),
        ("Calibrated Logit vert-w", "logit", best_vert_w, best_rule),
    ]

    print("\n=== Calibrated Ensemble Results on Fold 0 OOF (unbiased inner Platt) ===")
    for label, mode, w_map, srule in configs:
        preds = blend_calibrated(m_oof, p_qwen_oof_col, p_rmb_oof_col, mode, w_map, span_rule=srule)
        df_tmp = pd.DataFrame({"chat_id": m_oof["chat_id"], "target_price": preds})
        print(f"  {label:32s}: " + format_metrics_line(compute_macro_f1(fold0_true, df_tmp)))

    print("\n=== Calibrated Ensemble Results on Honest val.csv (0 peeking) ===")
    for label, mode, w_map, srule in configs:
        preds = blend_calibrated(m_val, "p_qwen_cal", "p_rmb_cal", mode, w_map, span_rule=srule)
        df_tmp = pd.DataFrame({"chat_id": m_val["chat_id"], "target_price": preds})
        res = compute_macro_f1(val_true, df_tmp)
        print(f"  {label:32s}: " + format_metrics_line(res))

    # Detailed val error summary for best calibrated 50/50 and global-w
    for label, mode, w_map in [
        ("VAL_Cal_Logit_50_50", "logit", {v: 0.5 for v in VERTICALS}),
        (f"VAL_Cal_Logit_w{best_global_w:.1f}", "logit", {v: best_global_w for v in VERTICALS}),
    ]:
        preds = blend_calibrated(m_val, "p_qwen_cal", "p_rmb_cal", mode, w_map, span_rule=best_rule)
        ev = m_val[["chat_id", "vertical", "target"]].copy()
        ev["pred_used"] = preds
        ev["err_type"] = [classify_error(t, p) for t, p in zip(ev["target"], ev["pred_used"])]
        print(f"\n--- {label} ---")
        print(summarize_errors(ev, label).to_string(index=False))


if __name__ == "__main__":
    main()
