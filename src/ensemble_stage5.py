"""Stage 5: 5-fold AvitoTech/avibe consensus + strictly nested 3-family & 4-family Meta-Ensemble.

Evaluates and compares under strictly nested 5-fold Outer CV (zero Platt leakage, zero train-serve skew):
1. 5-fold AvitoTech/avibe standalone consensus.
2. 3-Family Ensemble (Avibe-8B + Qwen2.5-7B + RuModernBERT): Platt, LightGBM, and 50/50 Hybrid.
3. 4-Family Ensemble (Avibe-8B + Qwen3-8B + Qwen2.5-7B + RuModernBERT): Platt, LightGBM, and 50/50 Hybrid.

Includes optional CPU re-postprocessing of saved LLM `raw_pred` with digit+alpha boundary guards,
strict Nested-OOF selection under fixed thr=0.50 policy, artifact persistence to models/ensemble_stage5/,
and versioned Stepik submission exports to submissions/stage5_{best,lgb_4fam,hybrid_4fam,avibe_5fold}/.
"""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

from src.analyze_errors import classify_error, summarize_errors
from src.data_utils import create_stratified_group_folds, deduplicate_train
from src.ensemble_stage3 import (
    _fmt,
    apply_platt_per_vertical,
    build_qwen_5fold_consensus,
    extract_dialogue_features,
    fit_platt_per_vertical,
    train_lgb_stacker,
)
from src.ensemble_stage4 import (
    _is_boundary_pair,
    _majority_vote_with_prob_tiebreak,
    fit_nested_platt_block,
    write_versioned_submission,
)
from src.llm_utils import postprocess_llm_output
from src.metrics import (
    NONE_LABEL,
    VERTICALS,
    compute_macro_f1,
    load_csv_strict,
    save_submission,
)

DEFAULT_ROOT = Path(__file__).resolve().parents[1]


def repostprocess_llm_df(
    pred_df: pd.DataFrame,
    source_df: pd.DataFrame,
) -> tuple[pd.DataFrame, int]:
    """Re-apply boundary-safe postprocess_llm_output to saved raw_pred column on CPU."""
    if "raw_pred" not in pred_df.columns:
        return pred_df, 0

    payload_map = dict(zip(source_df["chat_id"].astype(str), source_df["payload"].astype(str)))
    out = pred_df.copy()
    old_preds = out["target_price"].astype(str).tolist()
    raw_preds = out["raw_pred"].astype(str).tolist()
    chat_ids = out["chat_id"].astype(str).tolist()

    new_preds: list[str] = []
    new_modes: list[str] = []
    changed = 0
    for cid, raw, old_p in zip(chat_ids, raw_preds, old_preds):
        payload = payload_map.get(cid)
        if payload is None:
            new_preds.append(old_p)
            new_modes.append("unchanged")
            continue
        p_new, mode_new = postprocess_llm_output(raw, payload)
        if p_new != old_p:
            changed += 1
        new_preds.append(p_new)
        new_modes.append(mode_new)

    out["target_price"] = new_preds
    if "match_mode" in out.columns:
        out["match_mode"] = new_modes
    return out, changed


def select_span_nfamily(
    families_data: list[tuple[str, str, float]],
    rule: str = "primary_first",
    active_thr: float = 0.50,
) -> str:
    """Select final price span across N model families in priority order with zero train-serve skew.

    - Active voters: families with non-NONE span AND calibrated probability >= active_thr.
    - Majority vote among active voters (>=2 votes; ties broken by sum of calibrated probs).
    - If active voters disagree: tie-breaker rule decides (primary_first / higher_conf / hybrid_boundary).
    - If no family reaches active_thr (yet meta-gate passed): fallback to all non-NONE candidates
      via majority vote or highest individual probability.
    """
    all_cands = [(fam, sp, float(prob)) for fam, sp, prob in families_data if sp not in ("", NONE_LABEL)]
    if not all_cands:
        return NONE_LABEL

    active_cands = [c for c in all_cands if c[2] >= active_thr]
    if not active_cands:
        maj = _majority_vote_with_prob_tiebreak(all_cands)
        if maj is not None:
            return maj
        return max(all_cands, key=lambda item: item[2])[1]

    maj = _majority_vote_with_prob_tiebreak(active_cands)
    if maj is not None:
        return maj

    if len(active_cands) == 1:
        return active_cands[0][1]

    if rule == "primary_first":
        return active_cands[0][1]
    if rule == "higher_conf":
        return max(active_cands, key=lambda item: item[2])[1]
    if rule == "hybrid_boundary":
        has_boundary = any(
            _is_boundary_pair(active_cands[i][1], active_cands[j][1])
            for i in range(len(active_cands))
            for j in range(i + 1, len(active_cands))
        )
        if has_boundary:
            return max(active_cands, key=lambda item: item[2])[1]
        return active_cands[0][1]

    raise ValueError(f"Unknown N-family span rule: {rule}")


def build_nfamily_meta_features(
    fam_names: list[str],
    probs: dict[str, np.ndarray],
    logits: dict[str, np.ndarray],
    spans: dict[str, np.ndarray],
    qa_margin: np.ndarray,
    cls_logit: np.ndarray,
    meta_df: pd.DataFrame,
    active_thr: float = 0.50,
) -> pd.DataFrame:
    """Zero-skew symmetric meta-features across any ordered list of model families."""
    n = len(meta_df)
    feats: dict[str, Any] = {}

    prob_stack = np.vstack([probs[f] for f in fam_names])
    for f in fam_names:
        feats[f"p_{f}"] = probs[f]
        feats[f"logit_{f}"] = logits[f]

    feats["prob_mean"] = prob_stack.mean(axis=0)
    feats["prob_std"] = prob_stack.std(axis=0)
    feats["prob_max"] = prob_stack.max(axis=0)
    feats["prob_min"] = prob_stack.min(axis=0)

    for f1, f2 in combinations(fam_names, 2):
        feats[f"p_{f1}_minus_{f2}"] = probs[f1] - probs[f2]
        feats[f"abs_logit_{f1}_{f2}"] = np.abs(logits[f1] - logits[f2])

    feats["qa_margin"] = qa_margin
    feats["cls_logit"] = cls_logit

    # Gate spans symmetrically at p >= active_thr so 1-fold OOF and 5-fold val/test match
    eff_spans: dict[str, np.ndarray] = {}
    n_non_none = np.zeros(n, dtype=np.int32)
    for f in fam_names:
        eff = np.where((spans[f] != NONE_LABEL) & (probs[f] >= active_thr), spans[f], NONE_LABEL)
        eff_spans[f] = eff
        ok = (eff != NONE_LABEL).astype(np.int32)
        feats[f"{f}_non_none"] = ok
        n_non_none += ok
    feats["n_families_non_none"] = n_non_none

    # Pairwise exact agreement, boundary pairs, and max active agreement count
    for f1, f2 in combinations(fam_names, 2):
        eq_arr = np.zeros(n, dtype=np.int32)
        bnd_arr = np.zeros(n, dtype=np.int32)
        s1_arr = eff_spans[f1]
        s2_arr = eff_spans[f2]
        for i in range(n):
            a = str(s1_arr[i])
            b = str(s2_arr[i])
            if a != NONE_LABEL and a == b:
                eq_arr[i] = 1
            elif _is_boundary_pair(a, b):
                bnd_arr[i] = 1
        feats[f"{f1}_eq_{f2}"] = eq_arr
        feats[f"boundary_{f1}_{f2}"] = bnd_arr

    max_agree = np.zeros(n, dtype=np.int32)
    all_equal = np.zeros(n, dtype=np.int32)
    n_fam = len(fam_names)
    for i in range(n):
        cnts: dict[str, int] = {}
        for f in fam_names:
            sp = str(eff_spans[f][i])
            if sp != NONE_LABEL:
                cnts[sp] = cnts.get(sp, 0) + 1
        if cnts:
            mx = max(cnts.values())
            max_agree[i] = mx
            if mx == n_fam:
                all_equal[i] = 1
    feats["max_span_agreement"] = max_agree
    feats["all_families_equal"] = all_equal

    for col in (
        "vertical_id",
        "n_msgs",
        "n_buyer",
        "n_seller",
        "buyer_chars",
        "seller_chars",
        "total_chars",
        "n_buyer_digits",
        "n_seller_digits",
        "has_buyer_price_unit",
        "has_services_form",
    ):
        feats[col] = meta_df[col].to_numpy(dtype=np.int32)

    return pd.DataFrame(feats)


def _generate_weight_grid(n_families: int) -> list[tuple[float, ...]]:
    """Generate simplex grid for linear Platt blending."""
    if n_families == 3:
        grid = []
        for w0 in (0.3, 0.4, 0.5, 0.6, 0.7):
            for w1 in (0.2, 0.3, 0.4, 0.5):
                w2 = round(1.0 - w0 - w1, 2)
                if 0.0 <= w2 <= 0.4 + 1e-9:
                    grid.append((w0, w1, w2))
        return grid
    if n_families == 4:
        grid = []
        for w0 in (0.3, 0.4, 0.5, 0.6):
            for w1 in (0.1, 0.2, 0.3):
                for w2 in (0.1, 0.2, 0.3):
                    w3 = round(1.0 - w0 - w1 - w2, 2)
                    if 0.0 <= w3 <= 0.3 + 1e-9:
                        grid.append((w0, w1, w2, w3))
        return grid
    eq = round(1.0 / n_families, 4)
    return [tuple([eq] * n_families)]


def compute_linear_platt_probs(
    fam_names: list[str],
    verticals: np.ndarray,
    probs: dict[str, np.ndarray],
    cfg: dict[str, dict[str, Any]],
) -> np.ndarray:
    """Compute per-vertical weighted linear Platt probability vector."""
    out = np.zeros(len(verticals), dtype=np.float64)
    for v in VERTICALS:
        mask = verticals == v
        if not np.any(mask):
            continue
        weights = cfg[v]["weights"]
        p_v = np.zeros(int(mask.sum()), dtype=np.float64)
        for w, f in zip(weights, fam_names):
            p_v += float(w) * probs[f][mask]
        out[mask] = p_v
    return out


def tune_nfamily_decision_on_split(
    fam_names: list[str],
    targets: np.ndarray,
    verticals: np.ndarray,
    spans: dict[str, np.ndarray],
    probs: dict[str, np.ndarray],
    n_buyer: np.ndarray,
    tune_threshold: bool = False,
    p_gate: np.ndarray | None = None,
) -> dict[str, dict[str, Any]]:
    """Optimize per-vertical span tie-breaker rule (and blend weights if p_gate is None) on F1."""
    rules = ["primary_first", "higher_conf", "hybrid_boundary"]
    thresholds = [0.42, 0.46, 0.50, 0.54, 0.58] if tune_threshold else [0.50]
    weight_grid = [tuple([1.0] + [0.0] * (len(fam_names) - 1))] if p_gate is not None else _generate_weight_grid(len(fam_names))

    best_cfg: dict[str, dict[str, Any]] = {}
    for v in VERTICALS:
        mask = verticals == v
        y_v = targets[mask]
        nb_v = n_buyer[mask]
        pg_v = p_gate[mask] if p_gate is not None else None
        sp_v = {f: spans[f][mask] for f in fam_names}
        pr_v = {f: probs[f][mask] for f in fam_names}

        t_pos = int(np.sum(y_v != NONE_LABEL))
        best_f1 = -1.0
        best_v_cfg = {"rule": "primary_first", "thr": 0.50, "weights": list(weight_grid[0])}

        for rule in rules:
            chosen = np.array(
                [
                    NONE_LABEL
                    if nb_v[j] == 0
                    else select_span_nfamily(
                        [(f, str(sp_v[f][j]), float(pr_v[f][j])) for f in fam_names],
                        rule=rule,
                    )
                    for j in range(len(y_v))
                ],
                dtype=object,
            )
            valid_span = chosen != NONE_LABEL
            exact_hit = (chosen == y_v) & valid_span

            for weights in weight_grid:
                if pg_v is not None:
                    p_dec = pg_v
                else:
                    p_dec = sum(w * pr_v[f] for w, f in zip(weights, fam_names))
                for thr in thresholds:
                    pred_pos = (p_dec >= thr) & valid_span
                    p_cnt = int(np.sum(pred_pos))
                    c_cnt = int(np.sum(pred_pos & exact_hit))
                    f1 = (2.0 * c_cnt / (p_cnt + t_pos)) if (p_cnt + t_pos) > 0 else 0.0
                    if f1 > best_f1 + 1e-12:
                        best_f1 = f1
                        best_v_cfg = {"rule": rule, "thr": thr, "weights": list(weights)}
        best_cfg[v] = best_v_cfg
    return best_cfg


def apply_nfamily_predictions(
    fam_names: list[str],
    verticals: np.ndarray,
    spans: dict[str, np.ndarray],
    probs: dict[str, np.ndarray],
    n_buyer: np.ndarray,
    cfg: dict[str, dict[str, Any]],
    p_gate: np.ndarray | None = None,
) -> np.ndarray:
    """Predict final strings using binary gate (p_gate or linear blend) + N-family span selection."""
    n = len(verticals)
    preds = np.empty(n, dtype=object)
    for i in range(n):
        if n_buyer[i] == 0:
            preds[i] = NONE_LABEL
            continue
        vc = cfg[verticals[i]]
        if p_gate is not None:
            p_dec = float(p_gate[i])
        else:
            p_dec = sum(float(w) * float(probs[f][i]) for w, f in zip(vc["weights"], fam_names))
        if p_dec < float(vc["thr"]):
            preds[i] = NONE_LABEL
            continue
        chosen = select_span_nfamily(
            [(f, str(spans[f][i]), float(probs[f][i])) for f in fam_names],
            rule=str(vc["rule"]),
        )
        preds[i] = chosen if chosen else NONE_LABEL
    return preds


def evaluate_family_set_nested(
    set_label: str,
    fam_names: list[str],
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    train_meta: pd.DataFrame,
    val_meta: pd.DataFrame,
    test_meta: pd.DataFrame,
    raw_logits_oof: dict[str, np.ndarray],
    spans_oof: dict[str, np.ndarray],
    probs_val: dict[str, np.ndarray],
    logits_val: dict[str, np.ndarray],
    spans_val: dict[str, np.ndarray],
    probs_test: dict[str, np.ndarray],
    logits_test: dict[str, np.ndarray],
    spans_test: dict[str, np.ndarray],
    qa_margin_oof: np.ndarray,
    cls_logit_oof: np.ndarray,
    qa_margin_val: np.ndarray,
    cls_logit_val: np.ndarray,
    qa_margin_test: np.ndarray,
    cls_logit_test: np.ndarray,
) -> dict[str, Any]:
    """Run strictly nested 5-fold outer CV and evaluate Platt, LightGBM, and 50/50 Hybrid on val & test."""
    y_bin_oof = (train_df["target"].to_numpy() != NONE_LABEL).astype(np.int32)
    vert_oof = train_df["vertical"].to_numpy()
    folds_oof = train_df["fold"].astype(int).to_numpy()
    targets_oof = train_df["target"].to_numpy()
    n_buyer_oof = train_meta["n_buyer"].to_numpy()

    n_tr_all = len(train_df)
    nested_platt_fixed = np.empty(n_tr_all, dtype=object)
    nested_platt_tuned = np.empty(n_tr_all, dtype=object)
    nested_lgb_fixed = np.empty(n_tr_all, dtype=object)
    nested_lgb_tuned = np.empty(n_tr_all, dtype=object)
    nested_hybrid_fixed = np.empty(n_tr_all, dtype=object)
    nested_p_lgb = np.zeros(n_tr_all, dtype=np.float64)
    nested_p_hybrid = np.zeros(n_tr_all, dtype=np.float64)
    nested_probs_va: dict[str, np.ndarray] = {f: np.zeros(n_tr_all, dtype=np.float64) for f in fam_names}

    full_lgb_models: list[lgb.LGBMClassifier] = []
    feature_columns: list[str] = []

    for outer_k in range(5):
        tr = folds_oof != outer_k
        va = folds_oof == outer_k

        p_tr: dict[str, np.ndarray] = {}
        l_tr: dict[str, np.ndarray] = {}
        p_va: dict[str, np.ndarray] = {}
        l_va: dict[str, np.ndarray] = {}
        for f in fam_names:
            pf_tr, lf_tr, pf_va, lf_va = fit_nested_platt_block(
                raw_logits_oof[f], y_bin_oof, vert_oof, folds_oof, tr, va
            )
            p_tr[f], l_tr[f], p_va[f], l_va[f] = pf_tr, lf_tr, pf_va, lf_va
            nested_probs_va[f][va] = pf_va

        sp_tr = {f: spans_oof[f][tr] for f in fam_names}
        sp_va = {f: spans_oof[f][va] for f in fam_names}

        # (A) Platt linear blend strictly nested
        cfg_pf = tune_nfamily_decision_on_split(
            fam_names, targets_oof[tr], vert_oof[tr], sp_tr, p_tr, n_buyer_oof[tr], tune_threshold=False, p_gate=None
        )
        cfg_pt = tune_nfamily_decision_on_split(
            fam_names, targets_oof[tr], vert_oof[tr], sp_tr, p_tr, n_buyer_oof[tr], tune_threshold=True, p_gate=None
        )
        nested_platt_fixed[va] = apply_nfamily_predictions(
            fam_names, vert_oof[va], sp_va, p_va, n_buyer_oof[va], cfg_pf, p_gate=None
        )
        nested_platt_tuned[va] = apply_nfamily_predictions(
            fam_names, vert_oof[va], sp_va, p_va, n_buyer_oof[va], cfg_pt, p_gate=None
        )

        # (B) LightGBM meta-stacker strictly nested (outer model saved directly -> zero Platt leakage)
        X_tr = build_nfamily_meta_features(
            fam_names, p_tr, l_tr, sp_tr, qa_margin_oof[tr], cls_logit_oof[tr], train_meta[tr]
        )
        X_va = build_nfamily_meta_features(
            fam_names, p_va, l_va, sp_va, qa_margin_oof[va], cls_logit_oof[va], train_meta[va]
        )
        feature_columns = list(X_tr.columns)

        tr_folds_arr = folds_oof[tr]
        p_lgb_tr = np.zeros(int(tr.sum()), dtype=np.float64)
        for inner_f in sorted(int(f) for f in np.unique(tr_folds_arr)):
            in_tr = tr_folds_arr != inner_f
            in_va = tr_folds_arr == inner_f
            clf_in = train_lgb_stacker(X_tr[in_tr].reset_index(drop=True), y_bin_oof[tr][in_tr], vert_oof[tr][in_tr])
            p_lgb_tr[in_va] = clf_in.predict_proba(X_tr[in_va])[:, 1]

        clf_outer = train_lgb_stacker(X_tr.reset_index(drop=True), y_bin_oof[tr], vert_oof[tr])
        full_lgb_models.append(clf_outer)
        p_lgb_va = clf_outer.predict_proba(X_va)[:, 1]
        nested_p_lgb[va] = p_lgb_va

        cfg_lf = tune_nfamily_decision_on_split(
            fam_names, targets_oof[tr], vert_oof[tr], sp_tr, p_tr, n_buyer_oof[tr], tune_threshold=False, p_gate=p_lgb_tr
        )
        cfg_lt = tune_nfamily_decision_on_split(
            fam_names, targets_oof[tr], vert_oof[tr], sp_tr, p_tr, n_buyer_oof[tr], tune_threshold=True, p_gate=p_lgb_tr
        )
        nested_lgb_fixed[va] = apply_nfamily_predictions(
            fam_names, vert_oof[va], sp_va, p_va, n_buyer_oof[va], cfg_lf, p_gate=p_lgb_va
        )
        nested_lgb_tuned[va] = apply_nfamily_predictions(
            fam_names, vert_oof[va], sp_va, p_va, n_buyer_oof[va], cfg_lt, p_gate=p_lgb_va
        )

        # (C) 50% LGBM + 50% Linear Platt Hybrid strictly nested
        p_platt_tr = compute_linear_platt_probs(fam_names, vert_oof[tr], p_tr, cfg_pf)
        p_platt_va = compute_linear_platt_probs(fam_names, vert_oof[va], p_va, cfg_pf)
        p_hybrid_tr = 0.5 * p_lgb_tr + 0.5 * p_platt_tr
        p_hybrid_va = 0.5 * p_lgb_va + 0.5 * p_platt_va
        nested_p_hybrid[va] = p_hybrid_va

        cfg_hf = tune_nfamily_decision_on_split(
            fam_names, targets_oof[tr], vert_oof[tr], sp_tr, p_tr, n_buyer_oof[tr], tune_threshold=False, p_gate=p_hybrid_tr
        )
        nested_hybrid_fixed[va] = apply_nfamily_predictions(
            fam_names, vert_oof[va], sp_va, p_va, n_buyer_oof[va], cfg_hf, p_gate=p_hybrid_va
        )

    m_nest_pf = compute_macro_f1(train_df[["chat_id", "vertical", "target"]], pd.DataFrame({"chat_id": train_df["chat_id"], "target_price": nested_platt_fixed}))
    m_nest_pt = compute_macro_f1(train_df[["chat_id", "vertical", "target"]], pd.DataFrame({"chat_id": train_df["chat_id"], "target_price": nested_platt_tuned}))
    m_nest_lf = compute_macro_f1(train_df[["chat_id", "vertical", "target"]], pd.DataFrame({"chat_id": train_df["chat_id"], "target_price": nested_lgb_fixed}))
    m_nest_lt = compute_macro_f1(train_df[["chat_id", "vertical", "target"]], pd.DataFrame({"chat_id": train_df["chat_id"], "target_price": nested_lgb_tuned}))
    m_nest_hf = compute_macro_f1(train_df[["chat_id", "vertical", "target"]], pd.DataFrame({"chat_id": train_df["chat_id"], "target_price": nested_hybrid_fixed}))
    nested_ll = float(log_loss(y_bin_oof, nested_p_lgb))
    nested_ll_hybrid = float(log_loss(y_bin_oof, nested_p_hybrid))

    # Fit final decision configs on strictly leak-free nested OOF probabilities
    full_cfg_pf = tune_nfamily_decision_on_split(fam_names, targets_oof, vert_oof, spans_oof, nested_probs_va, n_buyer_oof, False, None)
    full_cfg_pt = tune_nfamily_decision_on_split(fam_names, targets_oof, vert_oof, spans_oof, nested_probs_va, n_buyer_oof, True, None)
    full_cfg_lf = tune_nfamily_decision_on_split(fam_names, targets_oof, vert_oof, spans_oof, nested_probs_va, n_buyer_oof, False, nested_p_lgb)
    full_cfg_lt = tune_nfamily_decision_on_split(fam_names, targets_oof, vert_oof, spans_oof, nested_probs_va, n_buyer_oof, True, nested_p_lgb)

    p_platt_full_oof = compute_linear_platt_probs(fam_names, vert_oof, nested_probs_va, full_cfg_pf)
    p_hybrid_full_oof = 0.5 * nested_p_lgb + 0.5 * p_platt_full_oof
    full_cfg_hf = tune_nfamily_decision_on_split(fam_names, targets_oof, vert_oof, spans_oof, nested_probs_va, n_buyer_oof, False, p_hybrid_full_oof)

    # Apply to val & test
    v_val = val_df["vertical"].to_numpy()
    v_test = test_df["vertical"].to_numpy()
    nb_val = val_meta["n_buyer"].to_numpy()
    nb_test = test_meta["n_buyer"].to_numpy()

    X_val = build_nfamily_meta_features(fam_names, probs_val, logits_val, spans_val, qa_margin_val, cls_logit_val, val_meta)
    X_test = build_nfamily_meta_features(fam_names, probs_test, logits_test, spans_test, qa_margin_test, cls_logit_test, test_meta)
    p_lgb_val = np.mean([m.predict_proba(X_val)[:, 1] for m in full_lgb_models], axis=0)
    p_lgb_test = np.mean([m.predict_proba(X_test)[:, 1] for m in full_lgb_models], axis=0)

    p_platt_val = compute_linear_platt_probs(fam_names, v_val, probs_val, full_cfg_pf)
    p_platt_test = compute_linear_platt_probs(fam_names, v_test, probs_test, full_cfg_pf)
    p_hybrid_val = 0.5 * p_lgb_val + 0.5 * p_platt_val
    p_hybrid_test = 0.5 * p_lgb_test + 0.5 * p_platt_test

    val_pf = apply_nfamily_predictions(fam_names, v_val, spans_val, probs_val, nb_val, full_cfg_pf, None)
    val_pt = apply_nfamily_predictions(fam_names, v_val, spans_val, probs_val, nb_val, full_cfg_pt, None)
    val_lf = apply_nfamily_predictions(fam_names, v_val, spans_val, probs_val, nb_val, full_cfg_lf, p_lgb_val)
    val_lt = apply_nfamily_predictions(fam_names, v_val, spans_val, probs_val, nb_val, full_cfg_lt, p_lgb_val)
    val_hf = apply_nfamily_predictions(fam_names, v_val, spans_val, probs_val, nb_val, full_cfg_hf, p_hybrid_val)

    test_pf = apply_nfamily_predictions(fam_names, v_test, spans_test, probs_test, nb_test, full_cfg_pf, None)
    test_lf = apply_nfamily_predictions(fam_names, v_test, spans_test, probs_test, nb_test, full_cfg_lf, p_lgb_test)
    test_hf = apply_nfamily_predictions(fam_names, v_test, spans_test, probs_test, nb_test, full_cfg_hf, p_hybrid_test)

    return {
        "set_label": set_label,
        "fam_names": fam_names,
        "feature_columns": feature_columns,
        "full_lgb_models": full_lgb_models,
        "nested_ll": nested_ll,
        "nested_ll_hybrid": nested_ll_hybrid,
        "m_nest_pf": m_nest_pf,
        "m_nest_pt": m_nest_pt,
        "m_nest_lf": m_nest_lf,
        "m_nest_lt": m_nest_lt,
        "m_nest_hf": m_nest_hf,
        "full_cfg_pf": full_cfg_pf,
        "full_cfg_lf": full_cfg_lf,
        "full_cfg_hf": full_cfg_hf,
        "val_pf": val_pf,
        "val_pt": val_pt,
        "val_lf": val_lf,
        "val_lt": val_lt,
        "val_hf": val_hf,
        "test_pf": test_pf,
        "test_lf": test_lf,
        "test_hf": test_hf,
        "p_lgb_val": p_lgb_val,
        "p_lgb_test": p_lgb_test,
        "p_hybrid_val": p_hybrid_val,
        "p_hybrid_test": p_hybrid_test,
        "nested_probs_va": nested_probs_va,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default=str(DEFAULT_ROOT))
    parser.add_argument("--data_dir", type=str, default="")
    parser.add_argument("--preds_dir", type=str, default="")
    parser.add_argument("--models_dir", type=str, default="")
    parser.add_argument("--submissions_dir", type=str, default="")
    parser.add_argument("--no_repostprocess", action="store_true", help="Disable CPU re-postprocessing of LLM raw_pred")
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


def _load_llm_family_5fold(
    prefix: str,
    family_label: str,
    preds_dir: Path,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    repostprocess: bool,
    fallback_oof_csv: Path | None = None,
) -> tuple[pd.DataFrame, list[pd.DataFrame], list[pd.DataFrame]]:
    """Load 5-fold OOF, val, and test predictions for an LLM family with optional CPU re-postprocessing."""
    oof_parts, val_parts, test_parts = [], [], []
    oof_changed = val_changed = test_changed = 0

    all_fold_oofs_exist = all((preds_dir / f"{prefix}_fold{k}_oof.csv").is_file() for k in range(5))
    for k in range(5):
        val_k = load_csv_strict(preds_dir / f"{prefix}_fold{k}_val.csv")
        test_k = load_csv_strict(preds_dir / f"{prefix}_fold{k}_test.csv")
        if repostprocess:
            val_k, cv = repostprocess_llm_df(val_k, val_df)
            test_k, ct = repostprocess_llm_df(test_k, test_df)
            val_changed += cv
            test_changed += ct
        assert len(val_k) == len(val_df), f"{family_label} Fold {k} val mismatch"
        assert len(test_k) == len(test_df), f"{family_label} Fold {k} test mismatch"
        val_parts.append(val_k)
        test_parts.append(test_k)

        if all_fold_oofs_exist:
            oof_k = load_csv_strict(preds_dir / f"{prefix}_fold{k}_oof.csv")
            if repostprocess:
                oof_k, co = repostprocess_llm_df(oof_k, train_df)
                oof_changed += co
            oof_parts.append(oof_k)

    if all_fold_oofs_exist:
        concat_oof = pd.concat(oof_parts, ignore_index=True)
        keep_cols = [c for c in ("chat_id", "raw_pred", "target_price", "p_has_price", "log_odds", "match_mode") if c in concat_oof.columns]
        oof_aligned = train_df[["chat_id", "vertical", "target", "fold"]].merge(
            concat_oof[keep_cols], on="chat_id", how="left", validate="one_to_one"
        )
    elif fallback_oof_csv is not None and fallback_oof_csv.is_file():
        fb = load_csv_strict(fallback_oof_csv)
        if repostprocess:
            fb, co = repostprocess_llm_df(fb, train_df)
            oof_changed += co
        keep_cols = [c for c in ("chat_id", "raw_pred", "target_price", "p_has_price", "log_odds", "match_mode") if c in fb.columns]
        oof_aligned = train_df[["chat_id", "vertical", "target", "fold"]].merge(
            fb[keep_cols], on="chat_id", how="left", validate="one_to_one"
        )
    else:
        raise FileNotFoundError(f"Missing 5-fold OOF CSVs for {family_label} ({prefix})")

    assert not oof_aligned["target_price"].isna().any(), f"{family_label} OOF has NaNs"
    if repostprocess:
        print(
            f"  [{family_label}] CPU re-postprocess changes: OOF={oof_changed}, VAL={val_changed}, TEST={test_changed}"
        )
    return oof_aligned, val_parts, test_parts


def _print_test_diffs(label_a: str, preds_a: np.ndarray, label_b: str, preds_b: np.ndarray, verticals: np.ndarray) -> None:
    diff_mask = preds_a != preds_b
    per_v = {v: int(np.sum(diff_mask & (verticals == v))) for v in VERTICALS}
    print(f"  Diff {label_a} vs {label_b}: total={int(diff_mask.sum())} | {per_v}")


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir)
    preds_dir = Path(args.preds_dir)
    artifact_dir = Path(args.models_dir)
    subs_dir = Path(args.submissions_dir)
    do_repost = not args.no_repostprocess

    test_csv_path = data_dir / "test.csv"
    raw_train = load_csv_strict(data_dir / "train.csv")
    train_df = create_stratified_group_folds(deduplicate_train(raw_train), n_splits=5, seed=42, verbose=False)
    val_df = load_csv_strict(data_dir / "val.csv")
    test_df = load_csv_strict(test_csv_path)

    train_meta = extract_dialogue_features(train_df)
    val_meta = extract_dialogue_features(val_df)
    test_meta = extract_dialogue_features(test_df)

    print(f"=== Loading 4 Model Families (CPU re-postprocessing={do_repost}) ===")
    av_oof, av_val_parts, av_test_parts = _load_llm_family_5fold(
        "avibe_8b_qlora_v1", "Avibe-8B", preds_dir, train_df, val_df, test_df, do_repost
    )
    q3_oof, q3_val_parts, q3_test_parts = _load_llm_family_5fold(
        "qwen3_8b_qlora_v1", "Qwen3-8B", preds_dir, train_df, val_df, test_df, do_repost,
        fallback_oof_csv=preds_dir / "qwen3_8b_5fold_oof.csv",
    )
    q25_oof, q25_val_parts, q25_test_parts = _load_llm_family_5fold(
        "qwen25_7b_qlora_v1", "Qwen2.5-7B", preds_dir, train_df, val_df, test_df, do_repost,
        fallback_oof_csv=preds_dir / "qwen25_7b_5fold_oof.csv",
    )

    rmb_oof = train_df[["chat_id", "vertical", "target", "fold"]].merge(
        load_csv_strict(preds_dir / "rumodernbert_base_v1_oof.csv")[["chat_id", "pred_span", "target_price", "qa_margin", "cls_logit", "score"]],
        on="chat_id", how="left", validate="one_to_one",
    )
    rmb_val = val_df[["chat_id", "vertical", "target"]].merge(
        load_csv_strict(preds_dir / "rumodernbert_base_v1_val.csv")[["chat_id", "pred_span", "target_price", "qa_margin", "cls_logit", "score"]],
        on="chat_id", how="left", validate="one_to_one",
    )
    rmb_test = test_df[["chat_id", "vertical"]].merge(
        load_csv_strict(preds_dir / "rumodernbert_base_v1_test_probs.csv")[["chat_id", "pred_span", "target_price", "qa_margin", "cls_logit", "score"]],
        on="chat_id", how="left", validate="one_to_one",
    )
    print(f"  [RuModernBERT-base] Loaded extractive predictions: OOF={len(rmb_oof)}, VAL={len(rmb_val)}, TEST={len(rmb_test)}")

    # Save 5-fold Avibe OOF + print single-family OOF summary
    av_oof.to_csv(preds_dir / "avibe_8b_5fold_oof.csv", index=False, encoding="utf-8", lineterminator="\n")
    av_oof_metrics = compute_macro_f1(av_oof[["chat_id", "vertical", "target"]], av_oof[["chat_id", "target_price"]])
    print(f"\n5-fold Avibe-8B Full OOF (N={len(av_oof)}): {_fmt(av_oof_metrics)}")

    # Full-OOF Platt scalers for transforming val & test cleanly
    y_bin_oof = (train_df["target"].to_numpy() != NONE_LABEL).astype(np.int32)
    vert_oof = train_df["vertical"].to_numpy()
    n_buyer_oof = train_meta["n_buyer"].to_numpy()

    raw_logits_oof = {
        "avibe": av_oof["log_odds"].astype(np.float64).to_numpy(),
        "q3": q3_oof["log_odds"].astype(np.float64).to_numpy(),
        "q25": q25_oof["log_odds"].astype(np.float64).to_numpy(),
        "rmb": rmb_oof["score"].astype(np.float64).to_numpy(),
    }
    spans_oof = {
        "avibe": av_oof["target_price"].to_numpy(),
        "q3": q3_oof["target_price"].to_numpy(),
        "q25": q25_oof["target_price"].to_numpy(),
        "rmb": rmb_oof["pred_span"].to_numpy(),
    }

    full_scalers = {
        f: fit_platt_per_vertical(raw_logits_oof[f], y_bin_oof, vert_oof) for f in ("avibe", "q3", "q25", "rmb")
    }

    v_val = val_df["vertical"].to_numpy()
    v_test = test_df["vertical"].to_numpy()
    nb_val = val_meta["n_buyer"].to_numpy()
    nb_test = test_meta["n_buyer"].to_numpy()

    av_val_cons = build_qwen_5fold_consensus(av_val_parts, val_df, full_scalers["avibe"], nb_val, 0.50)
    av_test_cons = build_qwen_5fold_consensus(av_test_parts, test_df, full_scalers["avibe"], nb_test, 0.50)
    av_val_cons.to_csv(preds_dir / "avibe_8b_5fold_val.csv", index=False, encoding="utf-8", lineterminator="\n")
    save_submission(av_test_cons[["chat_id", "target_price"]], preds_dir / "avibe_8b_5fold_test.csv")
    av_val_metrics = compute_macro_f1(val_df[["chat_id", "vertical", "target"]], av_val_cons[["chat_id", "target_price"]])
    print(f"5-fold Avibe-8B Consensus VAL (N={len(val_df)}): {_fmt(av_val_metrics)}")

    q3_val_cons = build_qwen_5fold_consensus(q3_val_parts, val_df, full_scalers["q3"], nb_val, 0.50)
    q3_test_cons = build_qwen_5fold_consensus(q3_test_parts, test_df, full_scalers["q3"], nb_test, 0.50)
    q25_val_cons = build_qwen_5fold_consensus(q25_val_parts, val_df, full_scalers["q25"], nb_val, 0.50)
    q25_test_cons = build_qwen_5fold_consensus(q25_test_parts, test_df, full_scalers["q25"], nb_test, 0.50)

    p_r_val, l_r_val = apply_platt_per_vertical(rmb_val["score"].astype(np.float64).to_numpy(), v_val, full_scalers["rmb"])
    p_r_test, l_r_test = apply_platt_per_vertical(rmb_test["score"].astype(np.float64).to_numpy(), v_test, full_scalers["rmb"])

    probs_val = {
        "avibe": av_val_cons["p_qwen_cal"].to_numpy(),
        "q3": q3_val_cons["p_qwen_cal"].to_numpy(),
        "q25": q25_val_cons["p_qwen_cal"].to_numpy(),
        "rmb": p_r_val,
    }
    logits_val = {
        "avibe": av_val_cons["logit_qwen_cal"].to_numpy(),
        "q3": q3_val_cons["logit_qwen_cal"].to_numpy(),
        "q25": q25_val_cons["logit_qwen_cal"].to_numpy(),
        "rmb": l_r_val,
    }
    spans_val = {
        "avibe": av_val_cons["best_span"].to_numpy(),
        "q3": q3_val_cons["best_span"].to_numpy(),
        "q25": q25_val_cons["best_span"].to_numpy(),
        "rmb": rmb_val["pred_span"].to_numpy(),
    }

    probs_test = {
        "avibe": av_test_cons["p_qwen_cal"].to_numpy(),
        "q3": q3_test_cons["p_qwen_cal"].to_numpy(),
        "q25": q25_test_cons["p_qwen_cal"].to_numpy(),
        "rmb": p_r_test,
    }
    logits_test = {
        "avibe": av_test_cons["logit_qwen_cal"].to_numpy(),
        "q3": q3_test_cons["logit_qwen_cal"].to_numpy(),
        "q25": q25_test_cons["logit_qwen_cal"].to_numpy(),
        "rmb": l_r_test,
    }
    spans_test = {
        "avibe": av_test_cons["best_span"].to_numpy(),
        "q3": q3_test_cons["best_span"].to_numpy(),
        "q25": q25_test_cons["best_span"].to_numpy(),
        "rmb": rmb_test["pred_span"].to_numpy(),
    }

    qa_margin_oof = rmb_oof["qa_margin"].astype(np.float64).to_numpy()
    cls_logit_oof = rmb_oof["cls_logit"].astype(np.float64).to_numpy()
    qa_margin_val = rmb_val["qa_margin"].astype(np.float64).to_numpy()
    cls_logit_val = rmb_val["cls_logit"].astype(np.float64).to_numpy()
    qa_margin_test = rmb_test["qa_margin"].astype(np.float64).to_numpy()
    cls_logit_test = rmb_test["cls_logit"].astype(np.float64).to_numpy()

    # Evaluate BOTH 3-Family (Avibe + Qwen2.5 + RMB) and 4-Family (Avibe + Qwen3 + Qwen2.5 + RMB)
    res_3fam = evaluate_family_set_nested(
        set_label="3fam_avibe",
        fam_names=["avibe", "q25", "rmb"],
        train_df=train_df, val_df=val_df, test_df=test_df,
        train_meta=train_meta, val_meta=val_meta, test_meta=test_meta,
        raw_logits_oof=raw_logits_oof, spans_oof=spans_oof,
        probs_val=probs_val, logits_val=logits_val, spans_val=spans_val,
        probs_test=probs_test, logits_test=logits_test, spans_test=spans_test,
        qa_margin_oof=qa_margin_oof, cls_logit_oof=cls_logit_oof,
        qa_margin_val=qa_margin_val, cls_logit_val=cls_logit_val,
        qa_margin_test=qa_margin_test, cls_logit_test=cls_logit_test,
    )
    res_4fam = evaluate_family_set_nested(
        set_label="4fam_all",
        fam_names=["avibe", "q3", "q25", "rmb"],
        train_df=train_df, val_df=val_df, test_df=test_df,
        train_meta=train_meta, val_meta=val_meta, test_meta=test_meta,
        raw_logits_oof=raw_logits_oof, spans_oof=spans_oof,
        probs_val=probs_val, logits_val=logits_val, spans_val=spans_val,
        probs_test=probs_test, logits_test=logits_test, spans_test=spans_test,
        qa_margin_oof=qa_margin_oof, cls_logit_oof=cls_logit_oof,
        qa_margin_val=qa_margin_val, cls_logit_val=cls_logit_val,
        qa_margin_test=qa_margin_test, cls_logit_test=cls_logit_test,
    )

    av_nest_preds = np.where(
        (n_buyer_oof == 0) | (spans_oof["avibe"] == NONE_LABEL) | (res_4fam["nested_probs_va"]["avibe"] < 0.50),
        NONE_LABEL,
        spans_oof["avibe"],
    )
    m_nest_av = compute_macro_f1(
        train_df[["chat_id", "vertical", "target"]],
        pd.DataFrame({"chat_id": train_df["chat_id"], "target_price": av_nest_preds}),
    )

    print("\n=== STRICTLY NESTED 5-Fold Outer CV (N=19,863, Zero Skew & Zero Leakage) ===")
    print(f"  Avibe-8B Platt-OOF (thr=0.50)                  : {_fmt(m_nest_av)}")
    print(f"  3-Fam (Avibe+Q25+RMB) Platt Fixed thr=0.50     : {_fmt(res_3fam['m_nest_pf'])}")
    print(f"  3-Fam (Avibe+Q25+RMB) LGBM  Fixed thr=0.50     : {_fmt(res_3fam['m_nest_lf'])} | LogLoss={res_3fam['nested_ll']:.4f}")
    print(f"  3-Fam (Avibe+Q25+RMB) Hybrid 50/50 Fixed 0.50  : {_fmt(res_3fam['m_nest_hf'])} | LogLoss={res_3fam['nested_ll_hybrid']:.4f}")
    print(f"  4-Fam (Avibe+Q3+Q25+RMB) Platt Fixed 0.50      : {_fmt(res_4fam['m_nest_pf'])}")
    print(f"  4-Fam (Avibe+Q3+Q25+RMB) LGBM  Fixed 0.50      : {_fmt(res_4fam['m_nest_lf'])} | LogLoss={res_4fam['nested_ll']:.4f}")
    print(f"  4-Fam (Avibe+Q3+Q25+RMB) Hybrid 50/50 Fixed    : {_fmt(res_4fam['m_nest_hf'])} | LogLoss={res_4fam['nested_ll_hybrid']:.4f}")

    print("\n=== Honest VAL.CSV Evaluation (N=3,621, zero peeking) ===")
    val_metrics_map: dict[str, dict[str, Any]] = {}
    for key, name, preds_v in [
        ("avibe_5f", "Avibe-8B 5-fold Consensus                  ", av_val_cons["target_price"].to_numpy()),
        ("platt_3fam", "3-Fam (Avibe+Q25+RMB) Platt Fixed thr=0.50 ", res_3fam["val_pf"]),
        ("lgb_3fam", "3-Fam (Avibe+Q25+RMB) LGBM  Fixed thr=0.50 ", res_3fam["val_lf"]),
        ("hybrid_3fam", "3-Fam (Avibe+Q25+RMB) Hybrid 50/50 Fixed   ", res_3fam["val_hf"]),
        ("platt_4fam", "4-Fam (Avibe+Q3+Q25+RMB) Platt Fixed 0.50  ", res_4fam["val_pf"]),
        ("lgb_4fam", "4-Fam (Avibe+Q3+Q25+RMB) LGBM  Fixed 0.50  ", res_4fam["val_lf"]),
        ("hybrid_4fam", "4-Fam (Avibe+Q3+Q25+RMB) Hybrid 50/50 Fixed", res_4fam["val_hf"]),
    ]:
        mv = compute_macro_f1(
            val_df[["chat_id", "vertical", "target"]],
            pd.DataFrame({"chat_id": val_df["chat_id"], "target_price": preds_v}),
        )
        val_metrics_map[key] = mv
        print(f"  {name}: {_fmt(mv)}")

    # Strict selection by Nested-OOF Macro-F1 under thr=0.50 policy
    candidates = [
        ("platt_3fam_avibe_fixed", float(res_3fam["m_nest_pf"]["macro_f1"]), res_3fam, res_3fam["full_cfg_pf"], res_3fam["val_pf"], res_3fam["test_pf"], False),
        ("lgb_3fam_avibe_fixed", float(res_3fam["m_nest_lf"]["macro_f1"]), res_3fam, res_3fam["full_cfg_lf"], res_3fam["val_lf"], res_3fam["test_lf"], True),
        ("hybrid_3fam_avibe_fixed", float(res_3fam["m_nest_hf"]["macro_f1"]), res_3fam, res_3fam["full_cfg_hf"], res_3fam["val_hf"], res_3fam["test_hf"], True),
        ("platt_4fam_fixed", float(res_4fam["m_nest_pf"]["macro_f1"]), res_4fam, res_4fam["full_cfg_pf"], res_4fam["val_pf"], res_4fam["test_pf"], False),
        ("lgb_4fam_fixed", float(res_4fam["m_nest_lf"]["macro_f1"]), res_4fam, res_4fam["full_cfg_lf"], res_4fam["val_lf"], res_4fam["test_lf"], True),
        ("hybrid_4fam_fixed", float(res_4fam["m_nest_hf"]["macro_f1"]), res_4fam, res_4fam["full_cfg_hf"], res_4fam["val_hf"], res_4fam["test_hf"], True),
    ]
    best_name, best_nested_f1, best_res, best_cfg, best_val_preds, best_test_preds, uses_lgb = max(
        candidates, key=lambda c: c[1]
    )
    print(f"\n>>> SELECTED STRICTLY BY NESTED-OOF (thr=0.50 policy): {best_name} (Nested-OOF={best_nested_f1:.4f}) <<<")
    print(f"  Families: {best_res['fam_names']}")
    print(f"  Full-OOF config: {best_cfg}")

    # Persist artifacts for winning strategy (always save 4-fam LGBM boosters too for reproducibility)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    with open(artifact_dir / "platt_scalers.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                fam: {v: list(full_scalers[fam][v]) for v in VERTICALS}
                for fam in best_res["fam_names"]
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    for k, clf_k in enumerate(best_res["full_lgb_models"]):
        clf_k.booster_.save_model(str(artifact_dir / f"lgb_fold_{k}.txt"))
    with open(artifact_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "selected_strategy": best_name,
                "families": best_res["fam_names"],
                "uses_lgb": uses_lgb,
                "repostprocessed": do_repost,
                "nested_oof_macro_f1": best_nested_f1,
                "per_vertical_config": best_cfg,
                "platt_weights_4fam": res_4fam["full_cfg_pf"],
                "lgb_config_4fam": res_4fam["full_cfg_lf"],
                "hybrid_config_4fam": res_4fam["full_cfg_hf"],
                "feature_columns": best_res["feature_columns"],
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    print(f"Saved trained Stage 5 artifacts to {artifact_dir}")

    # Save val & test ensemble predictions
    best_val_df = pd.DataFrame(
        {
            "chat_id": val_df["chat_id"].to_numpy(),
            "vertical": v_val,
            "target": val_df["target"].to_numpy(),
            "target_price": best_val_preds,
            "avibe_span": spans_val["avibe"],
            "q3_span": spans_val["q3"],
            "q25_span": spans_val["q25"],
            "rmb_span": spans_val["rmb"],
            "p_avibe_cal": probs_val["avibe"],
            "p_q3_cal": probs_val["q3"],
            "p_q25_cal": probs_val["q25"],
            "p_rmb_cal": probs_val["rmb"],
            "p_lgb": best_res["p_lgb_val"],
            "p_hybrid": best_res["p_hybrid_val"],
        }
    )
    best_val_df.to_csv(preds_dir / "ensemble_stage5_best_val.csv", index=False, encoding="utf-8", lineterminator="\n")
    best_test_sub = pd.DataFrame({"chat_id": test_df["chat_id"].to_numpy(), "target_price": best_test_preds})
    save_submission(best_test_sub, preds_dir / "ensemble_stage5_best_test.csv")

    lgb_4fam_sub = pd.DataFrame({"chat_id": test_df["chat_id"].to_numpy(), "target_price": res_4fam["test_lf"]})
    hybrid_4fam_sub = pd.DataFrame({"chat_id": test_df["chat_id"].to_numpy(), "target_price": res_4fam["test_hf"]})
    save_submission(lgb_4fam_sub, preds_dir / "ensemble_stage5_lgb_4fam_test.csv")
    save_submission(hybrid_4fam_sub, preds_dir / "ensemble_stage5_hybrid_4fam_test.csv")

    best_val_metrics = compute_macro_f1(
        val_df[["chat_id", "vertical", "target"]],
        best_val_df[["chat_id", "target_price"]],
    )

    # Versioned Stepik submissions
    write_versioned_submission(
        sub_dir=subs_dir / "stage5_avibe_5fold",
        df_sub=av_test_cons,
        test_df=test_df,
        test_csv_path=test_csv_path,
        model_version="avibe_8b_qlora_v1_5fold_consensus",
        folds=[0, 1, 2, 3, 4],
        nested_oof_f1=float(m_nest_av["macro_f1"]),
        val_metrics=av_val_metrics,
    )
    write_versioned_submission(
        sub_dir=subs_dir / "stage5_lgb_4fam",
        df_sub=lgb_4fam_sub,
        test_df=test_df,
        test_csv_path=test_csv_path,
        model_version="stage5_lgb_4fam_fixed",
        folds=[0, 1, 2, 3, 4],
        nested_oof_f1=float(res_4fam["m_nest_lf"]["macro_f1"]),
        val_metrics=val_metrics_map["lgb_4fam"],
        extra_meta={"families": res_4fam["fam_names"], "per_vertical_config": res_4fam["full_cfg_lf"]},
    )
    write_versioned_submission(
        sub_dir=subs_dir / "stage5_hybrid_4fam",
        df_sub=hybrid_4fam_sub,
        test_df=test_df,
        test_csv_path=test_csv_path,
        model_version="stage5_hybrid_4fam_fixed",
        folds=[0, 1, 2, 3, 4],
        nested_oof_f1=float(res_4fam["m_nest_hf"]["macro_f1"]),
        val_metrics=val_metrics_map["hybrid_4fam"],
        extra_meta={
            "families": res_4fam["fam_names"],
            "per_vertical_config": res_4fam["full_cfg_hf"],
            "platt_weights": res_4fam["full_cfg_pf"],
        },
    )
    write_versioned_submission(
        sub_dir=subs_dir / "stage5_best",
        df_sub=best_test_sub,
        test_df=test_df,
        test_csv_path=test_csv_path,
        model_version=f"stage5_{best_name}",
        folds=[0, 1, 2, 3, 4],
        nested_oof_f1=best_nested_f1,
        val_metrics=best_val_metrics,
        extra_meta={"families": best_res["fam_names"], "per_vertical_config": best_cfg},
    )

    # Test prediction diff diagnostics vs Stage 4 & Platt 4-Fam
    print("\n=== Test Prediction Diffs (3,349 rows) ===")
    _print_test_diffs("LGBM_4Fam", res_4fam["test_lf"], "Platt_4Fam", res_4fam["test_pf"], v_test)
    _print_test_diffs("Hybrid_4Fam", res_4fam["test_hf"], "Platt_4Fam", res_4fam["test_pf"], v_test)
    _print_test_diffs("Hybrid_4Fam", res_4fam["test_hf"], "LGBM_4Fam", res_4fam["test_lf"], v_test)
    s4_sub_path = subs_dir / "stage4_3fam_best" / "answer.csv"
    if s4_sub_path.is_file():
        s4_test_aligned = test_df[["chat_id"]].merge(load_csv_strict(s4_sub_path), on="chat_id", how="left")["target_price"].to_numpy()
        _print_test_diffs("LGBM_4Fam", res_4fam["test_lf"], "Stage4_3Fam", s4_test_aligned, v_test)
        _print_test_diffs("Hybrid_4Fam", res_4fam["test_hf"], "Stage4_3Fam", s4_test_aligned, v_test)

    # Diagnostics: Top features, Error breakdown, Fixed vs Broken vs Stage 4, Oracle
    print("\n=== Top 12 Stage 5 LightGBM Meta-Features ===")
    imp = np.mean([m.feature_importances_ for m in best_res["full_lgb_models"]], axis=0)
    for fname, val_imp in sorted(zip(best_res["feature_columns"], imp), key=lambda x: -x[1])[:12]:
        print(f"  {fname:<28s}: {val_imp:.1f}")

    t_val_arr = val_df["target"].to_numpy()
    edf = pd.DataFrame({"vertical": v_val, "target": t_val_arr, "pred_used": best_val_preds})
    edf["err_type"] = [classify_error(t, p) for t, p in zip(edf["target"], edf["pred_used"])]
    print("\n--- Stage5_Best Val Error Breakdown ---")
    print(summarize_errors(edf, "Stage5_Best").to_string(index=False))

    s4_val_path = preds_dir / "ensemble_stage4_best_val.csv"
    if s4_val_path.is_file():
        s4_arr = load_csv_strict(s4_val_path)["target_price"].to_numpy()
        print("\n=== Per-Vertical Fixed vs Broken (Stage 5 Best vs Stage 4 Best) ===")
        for v in VERTICALS:
            vm = v_val == v
            fix_s4 = int(np.sum(vm & (best_val_preds == t_val_arr) & (s4_arr != t_val_arr)))
            brk_s4 = int(np.sum(vm & (best_val_preds != t_val_arr) & (s4_arr == t_val_arr)))
            print(f"  {v:<9s}: vs Stage4 (+{fix_s4} / -{brk_s4} = {fix_s4 - brk_s4:+d})")

    rem_err = best_val_preds != t_val_arr
    oracle_hit = (
        (spans_val["avibe"] == t_val_arr)
        | (spans_val["q3"] == t_val_arr)
        | (spans_val["q25"] == t_val_arr)
        | (spans_val["rmb"] == t_val_arr)
        | (t_val_arr == NONE_LABEL)
    )
    print(f"\n=== Oracle Candidate Analysis on {int(rem_err.sum())} Remaining Val Errors ===")
    for v in VERTICALS:
        vm = rem_err & (v_val == v)
        n_e = int(vm.sum())
        n_or = int((vm & oracle_hit).sum())
        n_or_non_none = int((vm & oracle_hit & (t_val_arr != NONE_LABEL)).sum())
        print(f"  {v:<9s}: remaining_err={n_e:2d}, oracle_recoverable={n_or:2d} (price_oracle={n_or_non_none:2d})")


if __name__ == "__main__":
    main()
