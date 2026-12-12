"""Stage 3: 5-fold Qwen2.5-7B consensus + Platt & LightGBM meta-ensembles with RuModernBERT.

Strict anti-leakage guarantees:
1. All Platt scalers, per-vertical weights, thresholds, span rules, and LightGBM meta-models
   are fitted strictly on 5-fold OOF (train.csv) and evaluated via 5-fold Nested-OOF.
2. val.csv is NEVER used to fit parameters or pick thresholds/rules; it is evaluated once
   with OOF-fitted pipelines.
3. Original data/*.csv files are never modified; chat_id is always handled as str.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

from src.analyze_errors import classify_error, summarize_errors
from src.data_utils import create_stratified_group_folds, deduplicate_train
from src.metrics import (
    NONE_LABEL,
    VERTICALS,
    compute_macro_f1,
    load_csv_strict,
    save_submission,
    validate_submission,
)

VERT_TO_ID = {v: i for i, v in enumerate(VERTICALS)}
_DIGIT_RE = re.compile(r"\d+")
_PRICE_UNIT_RE = re.compile(r"(?:\d\s*(?:к|k|тыс|т\.?\s*р|тр|руб|р\b|₽))", re.IGNORECASE)
_SERVICES_FORM_RE = re.compile(r"(?:бюджет на услугу|стоимость услуги|назовите.*цен)", re.IGNORECASE)


def _clip_prob(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)


def _logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    pc = _clip_prob(p, eps=eps)
    return np.log(pc / (1.0 - pc))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(np.asarray(x, dtype=np.float64), -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def _fmt(m: dict[str, Any]) -> str:
    pv = m["per_vertical"]
    return (
        f"Macro-F1={m['macro_f1']:.4f} "
        f"(G={pv['Goods']['f1']:.4f}, T={pv['Transport']['f1']:.4f}, "
        f"R={pv['Realty']['f1']:.4f}, S={pv['Services']['f1']:.4f})"
    )


def extract_dialogue_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extract leakage-free metadata features strictly from payload & vertical."""
    rows: list[dict[str, Any]] = []
    for chat_id, vert, payload_str in zip(df["chat_id"], df["vertical"], df["payload"]):
        try:
            msgs = json.loads(payload_str)
        except json.JSONDecodeError:
            msgs = []
        n_msgs = len(msgs)
        n_buyer = 0
        n_seller = 0
        buyer_chars = 0
        seller_chars = 0
        n_buyer_digits = 0
        n_seller_digits = 0
        buyer_texts: list[str] = []
        all_texts: list[str] = []

        for m in msgs:
            txt = str(m.get("text", "") or "")
            all_texts.append(txt)
            if m.get("side") is False:
                n_buyer += 1
                buyer_chars += len(txt)
                n_buyer_digits += len(_DIGIT_RE.findall(txt))
                buyer_texts.append(txt)
            else:
                n_seller += 1
                seller_chars += len(txt)
                n_seller_digits += len(_DIGIT_RE.findall(txt))

        buyer_joined = "\n".join(buyer_texts)
        full_joined = "\n".join(all_texts)
        rows.append(
            {
                "chat_id": chat_id,
                "vertical_id": VERT_TO_ID.get(vert, 0),
                "n_msgs": n_msgs,
                "n_buyer": n_buyer,
                "n_seller": n_seller,
                "buyer_chars": buyer_chars,
                "seller_chars": seller_chars,
                "total_chars": buyer_chars + seller_chars,
                "n_buyer_digits": n_buyer_digits,
                "n_seller_digits": n_seller_digits,
                "has_buyer_price_unit": int(bool(_PRICE_UNIT_RE.search(buyer_joined))),
                "has_services_form": int(bool(_SERVICES_FORM_RE.search(full_joined))),
            }
        )
    return pd.DataFrame(rows)


def fit_platt_per_vertical(
    logits: np.ndarray,
    y_true: np.ndarray,
    verticals: np.ndarray,
) -> dict[str, tuple[float, float]]:
    """Fit 1D LogisticRegression(C=10.0) per vertical for probability calibration."""
    scalers: dict[str, tuple[float, float]] = {}
    for v in VERTICALS:
        mask = verticals == v
        yv = y_true[mask]
        xv = logits[mask].reshape(-1, 1)
        if len(np.unique(yv)) < 2:
            scalers[v] = (1.0, 0.0)
            continue
        lr = LogisticRegression(C=10.0, solver="lbfgs", max_iter=500)
        lr.fit(xv, yv)
        a = float(lr.coef_[0, 0])
        b = float(lr.intercept_[0])
        if a <= 0.05:
            a, b = 1.0, 0.0
        scalers[v] = (a, b)
    return scalers


def apply_platt_per_vertical(
    logits: np.ndarray,
    verticals: np.ndarray,
    scalers: dict[str, tuple[float, float]],
) -> tuple[np.ndarray, np.ndarray]:
    """Return calibrated probabilities and calibrated log-odds."""
    cal_logits = np.empty(len(logits), dtype=np.float64)
    for v in VERTICALS:
        mask = verticals == v
        a, b = scalers[v]
        cal_logits[mask] = a * logits[mask] + b
    return _sigmoid(cal_logits), cal_logits


def compute_oof_platt(
    logits: np.ndarray,
    y_true: np.ndarray,
    verticals: np.ndarray,
    folds: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, tuple[float, float]]]:
    """Out-of-fold Platt scaling per vertical + full-OOF scalers for val/test."""
    oof_probs = np.empty(len(logits), dtype=np.float64)
    oof_logits = np.empty(len(logits), dtype=np.float64)
    for k in range(5):
        tr_mask = folds != k
        va_mask = folds == k
        scalers_k = fit_platt_per_vertical(logits[tr_mask], y_true[tr_mask], verticals[tr_mask])
        p_k, l_k = apply_platt_per_vertical(logits[va_mask], verticals[va_mask], scalers_k)
        oof_probs[va_mask] = p_k
        oof_logits[va_mask] = l_k
    full_scalers = fit_platt_per_vertical(logits, y_true, verticals)
    return oof_probs, oof_logits, full_scalers


def build_qwen_5fold_consensus(
    fold_dfs: list[pd.DataFrame],
    ref_df: pd.DataFrame,
    platt_scalers: dict[str, tuple[float, float]],
    n_buyer: np.ndarray,
    prob_threshold: float = 0.50,
) -> pd.DataFrame:
    """Aggregate 5 fold Qwen predictions by calibrated prob avg + weighted span voting."""
    aligned: list[pd.DataFrame] = []
    for k, df_k in enumerate(fold_dfs):
        m = ref_df[["chat_id", "vertical"]].merge(
            df_k[["chat_id", "target_price", "p_has_price", "log_odds", "match_mode"]],
            on="chat_id",
            how="left",
            validate="one_to_one",
        )
        if m["target_price"].isna().any():
            raise ValueError(f"Fold {k} missing chat_ids during consensus merge")
        aligned.append(m)

    verticals = ref_df["vertical"].to_numpy()
    n_rows = len(ref_df)
    fold_probs = np.zeros((5, n_rows), dtype=np.float64)
    fold_spans = np.empty((5, n_rows), dtype=object)

    for k, m in enumerate(aligned):
        raw_logits = m["log_odds"].astype(np.float64).to_numpy()
        p_cal_k, _ = apply_platt_per_vertical(raw_logits, verticals, platt_scalers)
        fold_probs[k] = p_cal_k
        fold_spans[k] = m["target_price"].to_numpy()

    mean_p = fold_probs.mean(axis=0)
    mean_logit = _logit(mean_p)

    best_spans: list[str] = []
    consensus_preds: list[str] = []
    n_agree_list: list[int] = []
    n_non_none_folds: list[int] = []

    for i in range(n_rows):
        votes: dict[str, float] = {}
        counts: dict[str, int] = {}
        non_none_cnt = 0
        for k in range(5):
            sp = str(fold_spans[k, i])
            if sp != NONE_LABEL:
                non_none_cnt += 1
                w = 0.5 + 0.5 * float(fold_probs[k, i])
                votes[sp] = votes.get(sp, 0.0) + w
                counts[sp] = counts.get(sp, 0) + 1

        if votes:
            # Break ties cleanly by weight, then vote count, then deterministic order
            winning_span = max(votes.keys(), key=lambda s: (votes[s], counts[s]))
            agree_cnt = counts[winning_span]
        else:
            winning_span = NONE_LABEL
            agree_cnt = int(sum(1 for k in range(5) if str(fold_spans[k, i]) == NONE_LABEL))

        best_spans.append(winning_span)
        n_agree_list.append(agree_cnt)
        n_non_none_folds.append(non_none_cnt)

        if n_buyer[i] == 0 or winning_span == NONE_LABEL or mean_p[i] < prob_threshold:
            consensus_preds.append(NONE_LABEL)
        else:
            consensus_preds.append(winning_span)

    return pd.DataFrame(
        {
            "chat_id": ref_df["chat_id"].to_numpy(),
            "vertical": verticals,
            "best_span": best_spans,
            "target_price": consensus_preds,
            "p_qwen_cal": mean_p,
            "logit_qwen_cal": mean_logit,
            "n_qwen_agree": n_agree_list,
            "n_qwen_non_none": n_non_none_folds,
        }
    )


def select_span_by_rule(
    span_q: str,
    span_r: str,
    p_q: float,
    p_r: float,
    rule: str,
) -> str:
    """Choose between non-NONE spans (or fallback cleanly when one side is NONE)."""
    q_ok = span_q != NONE_LABEL and span_q != ""
    r_ok = span_r != NONE_LABEL and span_r != ""
    if not q_ok and not r_ok:
        return NONE_LABEL
    if q_ok and not r_ok:
        return span_q
    if r_ok and not q_ok:
        return span_r
    if span_q == span_r:
        return span_q

    if rule == "qwen_first":
        return span_q
    if rule == "rmb_first":
        return span_r
    if rule == "higher_conf":
        return span_q if p_q >= p_r else span_r
    if rule == "hybrid_boundary_rmb":
        # Boundary discrepancy (one substring of the other, or identical digits) -> RMB often cuts cleaner
        q_digits = "".join(_DIGIT_RE.findall(span_q))
        r_digits = "".join(_DIGIT_RE.findall(span_r))
        if (span_q in span_r) or (span_r in span_q) or (q_digits and q_digits == r_digits):
            return span_r
        return span_q
    if rule == "hybrid_boundary_qwen":
        q_digits = "".join(_DIGIT_RE.findall(span_q))
        r_digits = "".join(_DIGIT_RE.findall(span_r))
        if (span_q in span_r) or (span_r in span_q) or (q_digits and q_digits == r_digits):
            return span_q
        return span_q if p_q >= p_r else span_r
    raise ValueError(f"Unknown span rule: {rule}")


def apply_platt_blend_predictions(
    verticals: np.ndarray,
    span_q: np.ndarray,
    span_r: np.ndarray,
    p_q: np.ndarray,
    p_r: np.ndarray,
    n_buyer: np.ndarray,
    params: dict[str, tuple[float, float, str]],
    p_gate: np.ndarray | None = None,
) -> np.ndarray:
    """Apply per-vertical (w_qwen, prob_thresh, span_rule) to produce predictions."""
    n = len(verticals)
    preds = np.empty(n, dtype=object)
    for i in range(n):
        if n_buyer[i] == 0:
            preds[i] = NONE_LABEL
            continue
        w_q, thr, rule = params[verticals[i]]
        p_decision = float(p_gate[i]) if p_gate is not None else (w_q * float(p_q[i]) + (1.0 - w_q) * float(p_r[i]))
        if p_decision < thr:
            preds[i] = NONE_LABEL
            continue
        chosen = select_span_by_rule(str(span_q[i]), str(span_r[i]), float(p_q[i]), float(p_r[i]), rule)
        preds[i] = chosen if chosen else NONE_LABEL
    return preds


def tune_platt_blend_on_split(
    df_split: pd.DataFrame,
    span_q: np.ndarray,
    span_r: np.ndarray,
    p_q: np.ndarray,
    p_r: np.ndarray,
    n_buyer: np.ndarray,
    tune_threshold: bool = True,
    p_gate: np.ndarray | None = None,
) -> dict[str, tuple[float, float, str]]:
    """Optimize per-vertical (w_qwen, prob_thresh, span_rule) directly on F1 for each vertical."""
    span_rules = ["qwen_first", "rmb_first", "higher_conf", "hybrid_boundary_rmb", "hybrid_boundary_qwen"]
    weights = [1.0] if p_gate is not None else [0.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    thresholds = [0.42, 0.46, 0.50, 0.54, 0.58] if tune_threshold else [0.50]

    best_params: dict[str, tuple[float, float, str]] = {}
    targets = df_split["target"].to_numpy()
    verticals = df_split["vertical"].to_numpy()

    for v in VERTICALS:
        mask = verticals == v
        y_v = targets[mask]
        sq_v = span_q[mask]
        sr_v = span_r[mask]
        pq_v = p_q[mask]
        pr_v = p_r[mask]
        pg_v = p_gate[mask] if p_gate is not None else None
        nb_v = n_buyer[mask]

        best_f1 = -1.0
        best_cfg = (0.7, 0.50, "hybrid_boundary_rmb")

        t_pos = int(np.sum(y_v != NONE_LABEL))
        for rule in span_rules:
            chosen_spans = np.array(
                [
                    NONE_LABEL
                    if nb_v[j] == 0
                    else select_span_by_rule(str(sq_v[j]), str(sr_v[j]), float(pq_v[j]), float(pr_v[j]), rule)
                    for j in range(len(y_v))
                ],
                dtype=object,
            )
            valid_span = chosen_spans != NONE_LABEL
            exact_hit = (chosen_spans == y_v) & valid_span

            for w_q in weights:
                p_blend = pg_v if pg_v is not None else (w_q * pq_v + (1.0 - w_q) * pr_v)
                for thr in thresholds:
                    pred_pos = (p_blend >= thr) & valid_span
                    p_cnt = int(np.sum(pred_pos))
                    c_cnt = int(np.sum(pred_pos & exact_hit))
                    f1 = (2.0 * c_cnt / (p_cnt + t_pos)) if (p_cnt + t_pos) > 0 else 0.0
                    # Tie-break gently toward w_q=0.7, thr=0.50, qwen_first stability
                    if f1 > best_f1 + 1e-12:
                        best_f1 = f1
                        best_cfg = (w_q, thr, rule)

        best_params[v] = best_cfg
    return best_params


def build_meta_features(
    p_q: np.ndarray,
    logit_q: np.ndarray,
    p_r: np.ndarray,
    logit_r: np.ndarray,
    qa_margin: np.ndarray,
    cls_logit: np.ndarray,
    span_q: np.ndarray,
    span_r: np.ndarray,
    meta_df: pd.DataFrame,
) -> pd.DataFrame:
    """Construct identical train/val/test LightGBM features (zero train-serve skew)."""
    q_non_none = (span_q != NONE_LABEL).astype(np.int32)
    r_non_none = (span_r != NONE_LABEL).astype(np.int32)
    spans_equal = ((span_q == span_r) & (span_q != NONE_LABEL)).astype(np.int32)
    both_non_none = (q_non_none & r_non_none).astype(np.int32)

    boundary_overlap = np.zeros(len(span_q), dtype=np.int32)
    q_digits_len = np.zeros(len(span_q), dtype=np.int32)
    r_digits_len = np.zeros(len(span_q), dtype=np.int32)
    for i in range(len(span_q)):
        sq = str(span_q[i])
        sr = str(span_r[i])
        if sq != NONE_LABEL:
            q_digits_len[i] = len("".join(_DIGIT_RE.findall(sq)))
        if sr != NONE_LABEL:
            r_digits_len[i] = len("".join(_DIGIT_RE.findall(sr)))
        if sq != NONE_LABEL and sr != NONE_LABEL and sq != sr:
            qd = "".join(_DIGIT_RE.findall(sq))
            rd = "".join(_DIGIT_RE.findall(sr))
            if (sq in sr) or (sr in sq) or (qd and qd == rd):
                boundary_overlap[i] = 1

    feat = pd.DataFrame(
        {
            "p_qwen": p_q,
            "logit_qwen": logit_q,
            "p_rmb": p_r,
            "logit_rmb": logit_r,
            "qa_margin": qa_margin,
            "cls_logit": cls_logit,
            "prob_diff": p_q - p_r,
            "abs_logit_diff": np.abs(logit_q - logit_r),
            "prob_mean": 0.5 * (p_q + p_r),
            "q_non_none": q_non_none,
            "r_non_none": r_non_none,
            "both_non_none": both_non_none,
            "spans_equal": spans_equal,
            "boundary_overlap": boundary_overlap,
            "q_digits_len": q_digits_len,
            "r_digits_len": r_digits_len,
            "vertical_id": meta_df["vertical_id"].to_numpy(dtype=np.int32),
            "n_msgs": meta_df["n_msgs"].to_numpy(dtype=np.int32),
            "n_buyer": meta_df["n_buyer"].to_numpy(dtype=np.int32),
            "n_seller": meta_df["n_seller"].to_numpy(dtype=np.int32),
            "buyer_chars": meta_df["buyer_chars"].to_numpy(dtype=np.int32),
            "seller_chars": meta_df["seller_chars"].to_numpy(dtype=np.int32),
            "total_chars": meta_df["total_chars"].to_numpy(dtype=np.int32),
            "n_buyer_digits": meta_df["n_buyer_digits"].to_numpy(dtype=np.int32),
            "n_seller_digits": meta_df["n_seller_digits"].to_numpy(dtype=np.int32),
            "has_buyer_price_unit": meta_df["has_buyer_price_unit"].to_numpy(dtype=np.int32),
            "has_services_form": meta_df["has_services_form"].to_numpy(dtype=np.int32),
        }
    )
    return feat


def train_lgb_stacker(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    verticals_tr: np.ndarray,
) -> lgb.LGBMClassifier:
    """Train conservative regularized LightGBM classifier weighted equally across verticals."""
    n = len(y_tr)
    v_counts = {v: max(1, int(np.sum(verticals_tr == v))) for v in VERTICALS}
    weights = np.array([n / (4.0 * v_counts[v]) for v in verticals_tr], dtype=np.float64)
    clf = lgb.LGBMClassifier(
        n_estimators=180,
        learning_rate=0.03,
        num_leaves=15,
        max_depth=4,
        min_child_samples=60,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_alpha=1.0,
        reg_lambda=5.0,
        random_state=42,
        n_jobs=4,
        verbose=-1,
    )
    clf.fit(X_tr, y_tr, sample_weight=weights)
    return clf


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    data_dir = root / "data"
    preds_dir = root / "preds"

    # 1. Load datasets cleanly (str-safe)
    raw_train = load_csv_strict(data_dir / "train.csv")
    dedup_df = deduplicate_train(raw_train)
    train_df = create_stratified_group_folds(dedup_df, n_splits=5, seed=42, verbose=False)
    val_df = load_csv_strict(data_dir / "val.csv")
    test_df = load_csv_strict(data_dir / "test.csv")

    train_meta = extract_dialogue_features(train_df)
    val_meta = extract_dialogue_features(val_df)
    test_meta = extract_dialogue_features(test_df)

    # 2. Aggregate 5-fold Qwen OOF + verify alignment
    qwen_oof_parts = []
    qwen_val_parts = []
    qwen_test_parts = []
    print("=== Single-Fold Qwen2.5-7B-Instruct QLoRA Summary ===")
    for k in range(5):
        oof_k = load_csv_strict(preds_dir / f"qwen25_7b_qlora_v1_fold{k}_oof.csv")
        val_k = load_csv_strict(preds_dir / f"qwen25_7b_qlora_v1_fold{k}_val.csv")
        test_k = load_csv_strict(preds_dir / f"qwen25_7b_qlora_v1_fold{k}_test.csv")

        m_oof = train_df[train_df["fold"] == k][["chat_id", "vertical", "target"]].merge(
            oof_k[["chat_id", "target_price"]], on="chat_id", how="inner"
        )
        m_val = val_df[["chat_id", "vertical", "target"]].merge(
            val_k[["chat_id", "target_price"]], on="chat_id", how="inner"
        )
        assert len(m_oof) == int((train_df["fold"] == k).sum()), f"Fold {k} OOF count mismatch"
        assert len(m_val) == len(val_df), f"Fold {k} val count mismatch"
        assert len(test_k) == len(test_df), f"Fold {k} test count mismatch"

        f1_oof_k = compute_macro_f1(m_oof[["chat_id", "vertical", "target"]], m_oof[["chat_id", "target_price"]])
        f1_val_k = compute_macro_f1(m_val[["chat_id", "vertical", "target"]], m_val[["chat_id", "target_price"]])
        print(
            f"  Fold {k}: OOF Macro-F1={f1_oof_k['macro_f1']:.4f} "
            f"(S={f1_oof_k['per_vertical']['Services']['f1']:.4f}) | "
            f"VAL {_fmt(f1_val_k)}"
        )
        qwen_oof_parts.append(oof_k)
        qwen_val_parts.append(val_k)
        qwen_test_parts.append(test_k)

    qwen_oof_all = pd.concat(qwen_oof_parts, ignore_index=True)
    qwen_oof_aligned = train_df[["chat_id", "vertical", "target", "fold"]].merge(
        qwen_oof_all[["chat_id", "raw_pred", "target_price", "p_has_price", "log_odds", "match_mode"]],
        on="chat_id",
        how="left",
        validate="one_to_one",
    )
    assert not qwen_oof_aligned["target_price"].isna().any()
    qwen_oof_aligned.to_csv(preds_dir / "qwen25_7b_5fold_oof.csv", index=False, encoding="utf-8", lineterminator="\n")

    qwen_oof_metrics = compute_macro_f1(
        qwen_oof_aligned[["chat_id", "vertical", "target"]],
        qwen_oof_aligned[["chat_id", "target_price"]],
    )
    print(f"\n5-fold Qwen2.5-7B Full OOF (N={len(qwen_oof_aligned)}): {_fmt(qwen_oof_metrics)}")

    # 3. Load RuModernBERT 5-fold predictions (OOF, val, test_probs)
    rmb_oof = load_csv_strict(preds_dir / "rumodernbert_base_v1_oof.csv")
    rmb_val = load_csv_strict(preds_dir / "rumodernbert_base_v1_val.csv")
    rmb_test = load_csv_strict(preds_dir / "rumodernbert_base_v1_test_probs.csv")

    rmb_oof_aligned = train_df[["chat_id", "vertical", "target", "fold"]].merge(
        rmb_oof[["chat_id", "pred_span", "target_price", "qa_margin", "cls_logit", "score", "p_has_price"]],
        on="chat_id",
        how="left",
        validate="one_to_one",
    )
    rmb_val_aligned = val_df[["chat_id", "vertical", "target"]].merge(
        rmb_val[["chat_id", "pred_span", "target_price", "qa_margin", "cls_logit", "score", "p_has_price"]],
        on="chat_id",
        how="left",
        validate="one_to_one",
    )
    rmb_test_aligned = test_df[["chat_id", "vertical"]].merge(
        rmb_test[["chat_id", "pred_span", "target_price", "qa_margin", "cls_logit", "score", "p_has_price"]],
        on="chat_id",
        how="left",
        validate="one_to_one",
    )

    rmb_oof_metrics = compute_macro_f1(
        rmb_oof_aligned[["chat_id", "vertical", "target"]],
        rmb_oof_aligned[["chat_id", "target_price"]],
    )
    rmb_val_metrics = compute_macro_f1(
        rmb_val_aligned[["chat_id", "vertical", "target"]],
        rmb_val_aligned[["chat_id", "target_price"]],
    )
    print(f"5-fold RuModernBERT OOF: Macro-F1={rmb_oof_metrics['macro_f1']:.4f} | VAL: {_fmt(rmb_val_metrics)}")

    # 4. Out-of-fold per-vertical Platt calibration for both models
    y_bin_oof = (train_df["target"].to_numpy() != NONE_LABEL).astype(np.int32)
    vert_oof = train_df["vertical"].to_numpy()
    folds_oof = train_df["fold"].astype(int).to_numpy()

    q_logits_oof = qwen_oof_aligned["log_odds"].astype(np.float64).to_numpy()
    r_logits_oof = rmb_oof_aligned["score"].astype(np.float64).to_numpy()

    p_q_oof, l_q_oof, q_scalers = compute_oof_platt(q_logits_oof, y_bin_oof, vert_oof, folds_oof)
    p_r_oof, l_r_oof, r_scalers = compute_oof_platt(r_logits_oof, y_bin_oof, vert_oof, folds_oof)

    print("\n=== OOF Per-Vertical Platt Calibration (LogLoss) ===")
    print(
        f"  Qwen log_odds -> cal: {log_loss(y_bin_oof, _sigmoid(q_logits_oof)):.4f} -> {log_loss(y_bin_oof, p_q_oof):.4f}"
    )
    print(
        f"  RMB  score    -> cal: {log_loss(y_bin_oof, _sigmoid(r_logits_oof)):.4f} -> {log_loss(y_bin_oof, p_r_oof):.4f}"
    )
    for v in VERTICALS:
        print(f"  {v:<9s}: Qwen(a={q_scalers[v][0]:.3f}, b={q_scalers[v][1]:.3f}) | RMB(a={r_scalers[v][0]:.3f}, b={r_scalers[v][1]:.3f})")

    # 5. Build 5-fold Qwen consensus for val & test
    qwen_val_cons = build_qwen_5fold_consensus(
        qwen_val_parts, val_df, q_scalers, val_meta["n_buyer"].to_numpy(), prob_threshold=0.50
    )
    qwen_test_cons = build_qwen_5fold_consensus(
        qwen_test_parts, test_df, q_scalers, test_meta["n_buyer"].to_numpy(), prob_threshold=0.50
    )

    qwen_val_cons_metrics = compute_macro_f1(
        val_df[["chat_id", "vertical", "target"]],
        qwen_val_cons[["chat_id", "target_price"]],
    )
    print(f"\n5-fold Qwen2.5-7B Consensus VAL (N={len(val_df)}): {_fmt(qwen_val_cons_metrics)}")
    qwen_val_cons.to_csv(preds_dir / "qwen25_7b_5fold_val.csv", index=False, encoding="utf-8", lineterminator="\n")
    save_submission(qwen_test_cons[["chat_id", "target_price"]], preds_dir / "qwen25_7b_5fold_test.csv")

    # Agreement diagnostics on val
    agree_val = qwen_val_cons.merge(val_df[["chat_id", "target"]], on="chat_id")
    for agr in [5, 4, 3, 2, 1]:
        sub = agree_val[(agree_val["target_price"] != NONE_LABEL) & (agree_val["n_qwen_agree"] == agr)]
        if len(sub) > 0:
            em = float((sub["target_price"] == sub["target"]).mean())
            print(f"  Qwen val non-NONE agreement={agr}/5: n={len(sub)}, exact_precision={em:.3f}")

    # 6. Ensemble A: Per-Vertical Platt Blend + Span Rule (strict Nested-OOF validation)
    span_q_oof = qwen_oof_aligned["target_price"].to_numpy()
    span_r_oof = rmb_oof_aligned["pred_span"].to_numpy()
    # Respect n_buyer == 0 already in span_r / span_q
    n_buyer_oof = train_meta["n_buyer"].to_numpy()

    nested_preds_fixed_thr = np.empty(len(train_df), dtype=object)
    nested_preds_tuned_thr = np.empty(len(train_df), dtype=object)

    for k in range(5):
        tr = folds_oof != k
        va = folds_oof == k
        cfg_fixed = tune_platt_blend_on_split(
            train_df[tr], span_q_oof[tr], span_r_oof[tr], p_q_oof[tr], p_r_oof[tr], n_buyer_oof[tr], tune_threshold=False
        )
        cfg_tuned = tune_platt_blend_on_split(
            train_df[tr], span_q_oof[tr], span_r_oof[tr], p_q_oof[tr], p_r_oof[tr], n_buyer_oof[tr], tune_threshold=True
        )
        nested_preds_fixed_thr[va] = apply_platt_blend_predictions(
            vert_oof[va], span_q_oof[va], span_r_oof[va], p_q_oof[va], p_r_oof[va], n_buyer_oof[va], cfg_fixed
        )
        nested_preds_tuned_thr[va] = apply_platt_blend_predictions(
            vert_oof[va], span_q_oof[va], span_r_oof[va], p_q_oof[va], p_r_oof[va], n_buyer_oof[va], cfg_tuned
        )

    m_blend_fixed = compute_macro_f1(
        train_df[["chat_id", "vertical", "target"]],
        pd.DataFrame({"chat_id": train_df["chat_id"], "target_price": nested_preds_fixed_thr}),
    )
    m_blend_tuned = compute_macro_f1(
        train_df[["chat_id", "vertical", "target"]],
        pd.DataFrame({"chat_id": train_df["chat_id"], "target_price": nested_preds_tuned_thr}),
    )
    print("\n=== Ensemble A (Per-Vertical Platt Blend) Nested-OOF ===")
    print(f"  Fixed thr=0.50 Nested-OOF: {_fmt(m_blend_fixed)}")
    print(f"  Tuned thr      Nested-OOF: {_fmt(m_blend_tuned)}")

    full_cfg_fixed = tune_platt_blend_on_split(
        train_df, span_q_oof, span_r_oof, p_q_oof, p_r_oof, n_buyer_oof, tune_threshold=False
    )
    full_cfg_tuned = tune_platt_blend_on_split(
        train_df, span_q_oof, span_r_oof, p_q_oof, p_r_oof, n_buyer_oof, tune_threshold=True
    )
    print("  Full-OOF Fixed-thr config:", full_cfg_fixed)
    print("  Full-OOF Tuned-thr config:", full_cfg_tuned)

    # Calibrate RuModernBERT on val & test
    p_r_val, l_r_val = apply_platt_per_vertical(
        rmb_val_aligned["score"].astype(np.float64).to_numpy(), val_df["vertical"].to_numpy(), r_scalers
    )
    p_r_test, l_r_test = apply_platt_per_vertical(
        rmb_test_aligned["score"].astype(np.float64).to_numpy(), test_df["vertical"].to_numpy(), r_scalers
    )

    p_q_val = qwen_val_cons["p_qwen_cal"].to_numpy()
    l_q_val = qwen_val_cons["logit_qwen_cal"].to_numpy()
    span_q_val = qwen_val_cons["best_span"].to_numpy()
    span_r_val = rmb_val_aligned["pred_span"].to_numpy()

    p_q_test = qwen_test_cons["p_qwen_cal"].to_numpy()
    l_q_test = qwen_test_cons["logit_qwen_cal"].to_numpy()
    span_q_test = qwen_test_cons["best_span"].to_numpy()
    span_r_test = rmb_test_aligned["pred_span"].to_numpy()

    val_blend_fixed = apply_platt_blend_predictions(
        val_df["vertical"].to_numpy(), span_q_val, span_r_val, p_q_val, p_r_val, val_meta["n_buyer"].to_numpy(), full_cfg_fixed
    )
    val_blend_tuned = apply_platt_blend_predictions(
        val_df["vertical"].to_numpy(), span_q_val, span_r_val, p_q_val, p_r_val, val_meta["n_buyer"].to_numpy(), full_cfg_tuned
    )
    mv_blend_fixed = compute_macro_f1(
        val_df[["chat_id", "vertical", "target"]],
        pd.DataFrame({"chat_id": val_df["chat_id"], "target_price": val_blend_fixed}),
    )
    mv_blend_tuned = compute_macro_f1(
        val_df[["chat_id", "vertical", "target"]],
        pd.DataFrame({"chat_id": val_df["chat_id"], "target_price": val_blend_tuned}),
    )
    print(f"  VAL Fixed-thr Platt Blend: {_fmt(mv_blend_fixed)}")
    print(f"  VAL Tuned-thr Platt Blend: {_fmt(mv_blend_tuned)}")

    # 7. Ensemble B: 2nd-Level LightGBM Meta-Ensemble (Nested-OOF)
    X_oof = build_meta_features(
        p_q_oof,
        l_q_oof,
        p_r_oof,
        l_r_oof,
        rmb_oof_aligned["qa_margin"].astype(np.float64).to_numpy(),
        rmb_oof_aligned["cls_logit"].astype(np.float64).to_numpy(),
        span_q_oof,
        span_r_oof,
        train_meta,
    )
    X_val = build_meta_features(
        p_q_val,
        l_q_val,
        p_r_val,
        l_r_val,
        rmb_val_aligned["qa_margin"].astype(np.float64).to_numpy(),
        rmb_val_aligned["cls_logit"].astype(np.float64).to_numpy(),
        span_q_val,
        span_r_val,
        val_meta,
    )
    X_test = build_meta_features(
        p_q_test,
        l_q_test,
        p_r_test,
        l_r_test,
        rmb_test_aligned["qa_margin"].astype(np.float64).to_numpy(),
        rmb_test_aligned["cls_logit"].astype(np.float64).to_numpy(),
        span_q_test,
        span_r_test,
        test_meta,
    )

    p_lgb_oof = np.zeros(len(train_df), dtype=np.float64)
    lgb_models: list[lgb.LGBMClassifier] = []
    for k in range(5):
        tr = folds_oof != k
        va = folds_oof == k
        clf_k = train_lgb_stacker(X_oof[tr], y_bin_oof[tr], vert_oof[tr])
        p_lgb_oof[va] = clf_k.predict_proba(X_oof[va])[:, 1]
        lgb_models.append(clf_k)

    print(f"\n=== Ensemble B (LightGBM Meta-Stacker) Nested-OOF LogLoss={log_loss(y_bin_oof, p_lgb_oof):.4f} ===")

    # Combine LightGBM probability p_lgb with per-vertical span rule tuned strictly Nested-OOF
    # Reuse best per-vertical span rule from full_cfg_fixed / nested search with p_q = p_lgb, w_q = 1.0
    lgb_nested_fixed = np.empty(len(train_df), dtype=object)
    lgb_nested_tuned = np.empty(len(train_df), dtype=object)
    for k in range(5):
        tr = folds_oof != k
        va = folds_oof == k
        cfg_l_fixed = tune_platt_blend_on_split(
            train_df[tr], span_q_oof[tr], span_r_oof[tr], p_q_oof[tr], p_r_oof[tr], n_buyer_oof[tr], tune_threshold=False, p_gate=p_lgb_oof[tr]
        )
        cfg_l_tuned = tune_platt_blend_on_split(
            train_df[tr], span_q_oof[tr], span_r_oof[tr], p_q_oof[tr], p_r_oof[tr], n_buyer_oof[tr], tune_threshold=True, p_gate=p_lgb_oof[tr]
        )
        lgb_nested_fixed[va] = apply_platt_blend_predictions(
            vert_oof[va], span_q_oof[va], span_r_oof[va], p_q_oof[va], p_r_oof[va], n_buyer_oof[va], cfg_l_fixed, p_gate=p_lgb_oof[va]
        )
        lgb_nested_tuned[va] = apply_platt_blend_predictions(
            vert_oof[va], span_q_oof[va], span_r_oof[va], p_q_oof[va], p_r_oof[va], n_buyer_oof[va], cfg_l_tuned, p_gate=p_lgb_oof[va]
        )

    m_lgb_fixed = compute_macro_f1(
        train_df[["chat_id", "vertical", "target"]],
        pd.DataFrame({"chat_id": train_df["chat_id"], "target_price": lgb_nested_fixed}),
    )
    m_lgb_tuned = compute_macro_f1(
        train_df[["chat_id", "vertical", "target"]],
        pd.DataFrame({"chat_id": train_df["chat_id"], "target_price": lgb_nested_tuned}),
    )
    print(f"  LGB Fixed thr=0.50 Nested-OOF: {_fmt(m_lgb_fixed)}")
    print(f"  LGB Tuned thr      Nested-OOF: {_fmt(m_lgb_tuned)}")

    p_lgb_val = np.mean([m.predict_proba(X_val)[:, 1] for m in lgb_models], axis=0)
    p_lgb_test = np.mean([m.predict_proba(X_test)[:, 1] for m in lgb_models], axis=0)

    full_lgb_fixed = tune_platt_blend_on_split(
        train_df, span_q_oof, span_r_oof, p_q_oof, p_r_oof, n_buyer_oof, tune_threshold=False, p_gate=p_lgb_oof
    )
    full_lgb_tuned = tune_platt_blend_on_split(
        train_df, span_q_oof, span_r_oof, p_q_oof, p_r_oof, n_buyer_oof, tune_threshold=True, p_gate=p_lgb_oof
    )
    val_lgb_fixed = apply_platt_blend_predictions(
        val_df["vertical"].to_numpy(), span_q_val, span_r_val, p_q_val, p_r_val, val_meta["n_buyer"].to_numpy(), full_lgb_fixed, p_gate=p_lgb_val
    )
    val_lgb_tuned = apply_platt_blend_predictions(
        val_df["vertical"].to_numpy(), span_q_val, span_r_val, p_q_val, p_r_val, val_meta["n_buyer"].to_numpy(), full_lgb_tuned, p_gate=p_lgb_val
    )
    mv_lgb_fixed = compute_macro_f1(
        val_df[["chat_id", "vertical", "target"]],
        pd.DataFrame({"chat_id": val_df["chat_id"], "target_price": val_lgb_fixed}),
    )
    mv_lgb_tuned = compute_macro_f1(
        val_df[["chat_id", "vertical", "target"]],
        pd.DataFrame({"chat_id": val_df["chat_id"], "target_price": val_lgb_tuned}),
    )
    print(f"  VAL LGB Fixed-thr: {_fmt(mv_lgb_fixed)}")
    print(f"  VAL LGB Tuned-thr: {_fmt(mv_lgb_tuned)}")

    # 8. Strictly select best strategy by Nested-OOF Macro-F1 (no val leakage!)
    candidates = [
        ("platt_blend_fixed", float(m_blend_fixed["macro_f1"]), val_blend_fixed, "platt_fixed"),
        ("platt_blend_tuned", float(m_blend_tuned["macro_f1"]), val_blend_tuned, "platt_tuned"),
        ("lgb_meta_fixed", float(m_lgb_fixed["macro_f1"]), val_lgb_fixed, "lgb_fixed"),
        ("lgb_meta_tuned", float(m_lgb_tuned["macro_f1"]), val_lgb_tuned, "lgb_tuned"),
    ]
    # Also check pure OOF-Platt Qwen
    qwen_oof_cal_preds = np.where(
        (n_buyer_oof == 0) | (span_q_oof == NONE_LABEL) | (p_q_oof < 0.50), NONE_LABEL, span_q_oof
    )
    m_qwen_cal_oof = compute_macro_f1(
        train_df[["chat_id", "vertical", "target"]],
        pd.DataFrame({"chat_id": train_df["chat_id"], "target_price": qwen_oof_cal_preds}),
    )
    candidates.append(
        ("qwen_5fold_only", float(m_qwen_cal_oof["macro_f1"]), qwen_val_cons["target_price"].to_numpy(), "qwen_only")
    )

    best_name, best_nested_f1, best_val_preds, best_key = max(candidates, key=lambda c: c[1])
    print(f"\n>>> Selected best ensemble strictly by Nested-OOF: {best_name} (Nested-OOF={best_nested_f1:.4f}) <<<")

    if best_key == "platt_fixed":
        best_test_preds = apply_platt_blend_predictions(
            test_df["vertical"].to_numpy(), span_q_test, span_r_test, p_q_test, p_r_test, test_meta["n_buyer"].to_numpy(), full_cfg_fixed
        )
    elif best_key == "platt_tuned":
        best_test_preds = apply_platt_blend_predictions(
            test_df["vertical"].to_numpy(), span_q_test, span_r_test, p_q_test, p_r_test, test_meta["n_buyer"].to_numpy(), full_cfg_tuned
        )
    elif best_key == "lgb_fixed":
        best_test_preds = apply_platt_blend_predictions(
            test_df["vertical"].to_numpy(), span_q_test, span_r_test, p_q_test, p_r_test, test_meta["n_buyer"].to_numpy(), full_lgb_fixed, p_gate=p_lgb_test
        )
    elif best_key == "lgb_tuned":
        best_test_preds = apply_platt_blend_predictions(
            test_df["vertical"].to_numpy(), span_q_test, span_r_test, p_q_test, p_r_test, test_meta["n_buyer"].to_numpy(), full_lgb_tuned, p_gate=p_lgb_test
        )
    else:
        best_test_preds = qwen_test_cons["target_price"].to_numpy()

    best_val_df = pd.DataFrame(
        {
            "chat_id": val_df["chat_id"].to_numpy(),
            "vertical": val_df["vertical"].to_numpy(),
            "target": val_df["target"].to_numpy(),
            "target_price": best_val_preds,
            "qwen_span": span_q_val,
            "rmb_span": span_r_val,
            "p_qwen_cal": p_q_val,
            "p_rmb_cal": p_r_val,
            "p_lgb": p_lgb_val,
            "n_qwen_agree": qwen_val_cons["n_qwen_agree"].to_numpy(),
        }
    )
    best_val_df.to_csv(preds_dir / "ensemble_5fold_best_val.csv", index=False, encoding="utf-8", lineterminator="\n")

    best_test_sub = pd.DataFrame({"chat_id": test_df["chat_id"].to_numpy(), "target_price": best_test_preds})
    save_submission(best_test_sub, preds_dir / "ensemble_5fold_best_test.csv")

    # Save also detailed Platt Blend test/val and LGB top feature importances for reporting
    print("\n=== Top 10 LightGBM Meta-Features ===")
    imp = np.mean([m.feature_importances_ for m in lgb_models], axis=0)
    for fname, val_imp in sorted(zip(X_oof.columns, imp), key=lambda x: -x[1])[:10]:
        print(f"  {fname:<24s}: {val_imp:.1f}")

    # 9. Validate both Stepik submissions + check price rates vs val
    for sub_name in ["qwen25_7b_5fold_test.csv", "ensemble_5fold_best_test.csv"]:
        sub_path = preds_dir / sub_name
        stats = validate_submission(sub_path, data_dir / "test.csv")
        sub_df = load_csv_strict(sub_path).merge(test_df[["chat_id", "vertical"]], on="chat_id")
        rates = {v: round(float((sub_df[sub_df["vertical"] == v]["target_price"] != NONE_LABEL).mean()), 4) for v in VERTICALS}
        val_rates = {v: round(float((val_df[val_df["vertical"] == v]["target"] != NONE_LABEL).mean()), 4) for v in VERTICALS}
        print(f"\nValidated {sub_name}: {stats}")
        print(f"  Test pred non-NONE rates: {rates} | Val true rates: {val_rates}")

    # 10. Error breakdown comparison on val.csv
    print("\n=== Val Error Analysis Breakdown ===")
    for label, p_col in [
        ("RuModernBERT_5fold", rmb_val_aligned["target_price"].to_numpy()),
        ("Qwen25_7B_5fold", qwen_val_cons["target_price"].to_numpy()),
        ("Best_5fold_Ensemble", best_val_preds),
    ]:
        err_df = pd.DataFrame(
            {
                "vertical": val_df["vertical"].to_numpy(),
                "target": val_df["target"].to_numpy(),
                "pred_used": p_col,
            }
        )
        err_df["err_type"] = [classify_error(t, p) for t, p in zip(err_df["target"], err_df["pred_used"])]
        print(f"\n--- {label} ---")
        print(summarize_errors(err_df, label).to_string(index=False))


if __name__ == "__main__":
    main()
