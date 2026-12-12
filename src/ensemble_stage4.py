"""Stage 4: 5-fold Qwen3-8B consensus + strictly nested 3-family Meta-Ensemble.

Combines all 3 model families (5f Qwen3-8B + 5f Qwen2.5-7B + 5f RuModernBERT):
1. Strictly nested outer 5-fold CV: Platt scalers, LightGBM stacker, blend weights,
   and span tie-breakers are re-fitted inside each outer fold without any precomputed OOF leakage.
2. Zero train-serve skew: excludes n_folds_agree; gates span indicators at p >= 0.50 symmetrically
   across OOF, val, and test; and restricts active span voters to calibrated p >= 0.50.
3. Clean separation of binary probability gate (p_lgb) and real calibrated individual
   probabilities (p_q3, p_q25, p_rmb) for majority span voting & tie-breaking.
4. Persists leak-free stacker artifacts to models/ensemble_stage4/ and creates versioned
   Stepik submissions with SHA256 metadata.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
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
from src.metrics import (
    NONE_LABEL,
    VERTICALS,
    compute_macro_f1,
    load_csv_strict,
    save_submission,
    validate_submission,
)

DEFAULT_ROOT = Path(__file__).resolve().parents[1]
_DIGIT_RE = re.compile(r"\d+")


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _digits_of(span: str) -> str:
    return "".join(_DIGIT_RE.findall(span))


def _is_boundary_pair(a: str, b: str) -> bool:
    if a in ("", NONE_LABEL) or b in ("", NONE_LABEL) or a == b:
        return False
    da = _digits_of(a)
    db = _digits_of(b)
    return (a in b) or (b in a) or (bool(da) and da == db)


def _majority_vote_with_prob_tiebreak(cands: list[tuple[str, str, float]]) -> str | None:
    """Return majority span (>=2 votes), breaking ties by sum of calibrated probabilities."""
    vote_counts: dict[str, int] = {}
    vote_probs: dict[str, float] = {}
    for _, sp, prob in cands:
        vote_counts[sp] = vote_counts.get(sp, 0) + 1
        vote_probs[sp] = vote_probs.get(sp, 0.0) + prob
    best_cnt = max(vote_counts.values())
    if best_cnt < 2:
        return None
    top_spans = [sp for sp, cnt in vote_counts.items() if cnt == best_cnt]
    return max(top_spans, key=lambda sp: vote_probs[sp])


def select_span_3family(
    span_q3: str,
    span_q25: str,
    span_rmb: str,
    p_q3: float,
    p_q25: float,
    p_rmb: float,
    rule: str = "q3_first",
    active_thr: float = 0.50,
) -> str:
    """Select final price span across 3 model families with zero train-serve skew.

    - Active voters: families with non-NONE span AND calibrated probability >= active_thr.
      This prevents a low-confidence 1/5-fold best_span (p < 0.50) on val/test from
      overriding a confident consensus family via q3_first.
    - If >=2 active voters agree on the exact same string -> that string wins.
    - If active voters disagree -> tie-breaker rule decides using real individual probs.
    - If no family reaches active_thr (yet the meta-gate passed) -> fallback to all
      non-NONE candidates using majority vote or highest individual probability.
    """
    all_cands: list[tuple[str, str, float]] = []
    for fam, sp, prob in (
        ("q3", span_q3, float(p_q3)),
        ("q25", span_q25, float(p_q25)),
        ("rmb", span_rmb, float(p_rmb)),
    ):
        if sp not in ("", NONE_LABEL):
            all_cands.append((fam, sp, prob))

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

    if rule == "q3_first":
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

    raise ValueError(f"Unknown 3-family span rule: {rule}")


def fit_nested_platt_block(
    logits: np.ndarray,
    y_bin: np.ndarray,
    verticals: np.ndarray,
    folds: np.ndarray,
    tr_mask: np.ndarray,
    va_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit inner-OOF Platt strictly inside tr_mask, and full-tr Platt to transform va_mask."""
    tr_folds = sorted(int(f) for f in np.unique(folds[tr_mask]))
    p_tr = np.empty(int(tr_mask.sum()), dtype=np.float64)
    l_tr = np.empty(int(tr_mask.sum()), dtype=np.float64)

    tr_indices = np.where(tr_mask)[0]
    for inner_f in tr_folds:
        in_tr_mask = tr_mask & (folds != inner_f)
        in_va_local = folds[tr_indices] == inner_f
        in_va_global = tr_indices[in_va_local]
        sc_in = fit_platt_per_vertical(logits[in_tr_mask], y_bin[in_tr_mask], verticals[in_tr_mask])
        p_in, l_in = apply_platt_per_vertical(logits[in_va_global], verticals[in_va_global], sc_in)
        p_tr[in_va_local] = p_in
        l_tr[in_va_local] = l_in

    sc_full_tr = fit_platt_per_vertical(logits[tr_mask], y_bin[tr_mask], verticals[tr_mask])
    p_va, l_va = apply_platt_per_vertical(logits[va_mask], verticals[va_mask], sc_full_tr)
    return p_tr, l_tr, p_va, l_va


def build_stage4_meta_features(
    p_q3: np.ndarray,
    l_q3: np.ndarray,
    p_q25: np.ndarray,
    l_q25: np.ndarray,
    p_rmb: np.ndarray,
    l_rmb: np.ndarray,
    qa_margin: np.ndarray,
    cls_logit: np.ndarray,
    span_q3: np.ndarray,
    span_q25: np.ndarray,
    span_rmb: np.ndarray,
    meta_df: pd.DataFrame,
    active_thr: float = 0.50,
) -> pd.DataFrame:
    """Zero-skew symmetric meta-features across all 3 model families + dialogue features.

    Span presence and agreement features are gated symmetrically at p >= active_thr so
    1-fold OOF and 5-fold val/test consensus share the exact same feature semantics.
    """
    n = len(p_q3)
    eff_q3 = np.where((span_q3 != NONE_LABEL) & (p_q3 >= active_thr), span_q3, NONE_LABEL)
    eff_q25 = np.where((span_q25 != NONE_LABEL) & (p_q25 >= active_thr), span_q25, NONE_LABEL)
    eff_rmb = np.where((span_rmb != NONE_LABEL) & (p_rmb >= active_thr), span_rmb, NONE_LABEL)

    q3_ok = (eff_q3 != NONE_LABEL).astype(np.int32)
    q25_ok = (eff_q25 != NONE_LABEL).astype(np.int32)
    rmb_ok = (eff_rmb != NONE_LABEL).astype(np.int32)

    q3_eq_q25 = np.zeros(n, dtype=np.int32)
    q3_eq_rmb = np.zeros(n, dtype=np.int32)
    q25_eq_rmb = np.zeros(n, dtype=np.int32)
    all_3_equal = np.zeros(n, dtype=np.int32)
    bnd_q3_q25 = np.zeros(n, dtype=np.int32)
    bnd_q3_rmb = np.zeros(n, dtype=np.int32)
    bnd_q25_rmb = np.zeros(n, dtype=np.int32)

    for i in range(n):
        s3 = str(eff_q3[i])
        s25 = str(eff_q25[i])
        sr = str(eff_rmb[i])
        e325 = s3 != NONE_LABEL and s3 == s25
        e3r = s3 != NONE_LABEL and s3 == sr
        e25r = s25 != NONE_LABEL and s25 == sr
        q3_eq_q25[i] = int(e325)
        q3_eq_rmb[i] = int(e3r)
        q25_eq_rmb[i] = int(e25r)
        all_3_equal[i] = int(e325 and e3r)
        bnd_q3_q25[i] = int(_is_boundary_pair(s3, s25))
        bnd_q3_rmb[i] = int(_is_boundary_pair(s3, sr))
        bnd_q25_rmb[i] = int(_is_boundary_pair(s25, sr))

    prob_stack = np.vstack([p_q3, p_q25, p_rmb])
    return pd.DataFrame(
        {
            "p_q3": p_q3,
            "logit_q3": l_q3,
            "p_q25": p_q25,
            "logit_q25": l_q25,
            "p_rmb": p_rmb,
            "logit_rmb": l_rmb,
            "prob_mean_3": prob_stack.mean(axis=0),
            "prob_std_3": prob_stack.std(axis=0),
            "prob_max_3": prob_stack.max(axis=0),
            "prob_min_3": prob_stack.min(axis=0),
            "p_q3_minus_q25": p_q3 - p_q25,
            "p_q3_minus_rmb": p_q3 - p_rmb,
            "p_q25_minus_rmb": p_q25 - p_rmb,
            "abs_logit_q3_q25": np.abs(l_q3 - l_q25),
            "abs_logit_q3_rmb": np.abs(l_q3 - l_rmb),
            "qa_margin": qa_margin,
            "cls_logit": cls_logit,
            "q3_non_none": q3_ok,
            "q25_non_none": q25_ok,
            "rmb_non_none": rmb_ok,
            "n_families_non_none": q3_ok + q25_ok + rmb_ok,
            "q3_eq_q25": q3_eq_q25,
            "q3_eq_rmb": q3_eq_rmb,
            "q25_eq_rmb": q25_eq_rmb,
            "all_3_equal": all_3_equal,
            "boundary_q3_q25": bnd_q3_q25,
            "boundary_q3_rmb": bnd_q3_rmb,
            "boundary_q25_rmb": bnd_q25_rmb,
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


def tune_3fam_decision_on_split(
    targets: np.ndarray,
    verticals: np.ndarray,
    span_q3: np.ndarray,
    span_q25: np.ndarray,
    span_rmb: np.ndarray,
    p_q3: np.ndarray,
    p_q25: np.ndarray,
    p_rmb: np.ndarray,
    n_buyer: np.ndarray,
    tune_threshold: bool = False,
    p_gate: np.ndarray | None = None,
) -> dict[str, dict[str, Any]]:
    """Optimize per-vertical span tie-breaker rule (and blend weights if p_gate is None) on F1."""
    rules = ["q3_first", "higher_conf", "hybrid_boundary"]
    thresholds = [0.42, 0.46, 0.50, 0.54, 0.58] if tune_threshold else [0.50]

    if p_gate is not None:
        weight_triples = [(1.0, 0.0, 0.0)]
    else:
        weight_triples = []
        for w3 in (0.3, 0.4, 0.5, 0.6, 0.7):
            for w25 in (0.2, 0.3, 0.4, 0.5):
                wr = round(1.0 - w3 - w25, 2)
                if 0.0 <= wr <= 0.4 + 1e-9:
                    weight_triples.append((w3, w25, wr))

    best_cfg: dict[str, dict[str, Any]] = {}
    for v in VERTICALS:
        mask = verticals == v
        y_v = targets[mask]
        s3_v = span_q3[mask]
        s25_v = span_q25[mask]
        sr_v = span_rmb[mask]
        p3_v = p_q3[mask]
        p25_v = p_q25[mask]
        pr_v = p_rmb[mask]
        nb_v = n_buyer[mask]
        pg_v = p_gate[mask] if p_gate is not None else None

        t_pos = int(np.sum(y_v != NONE_LABEL))
        best_f1 = -1.0
        best_v_cfg = {"rule": "q3_first", "thr": 0.50, "weights": [0.5, 0.3, 0.2]}

        for rule in rules:
            chosen = np.array(
                [
                    NONE_LABEL
                    if nb_v[j] == 0
                    else select_span_3family(
                        str(s3_v[j]),
                        str(s25_v[j]),
                        str(sr_v[j]),
                        float(p3_v[j]),
                        float(p25_v[j]),
                        float(pr_v[j]),
                        rule=rule,
                    )
                    for j in range(len(y_v))
                ],
                dtype=object,
            )
            valid_span = chosen != NONE_LABEL
            exact_hit = (chosen == y_v) & valid_span

            for w3, w25, wr in weight_triples:
                p_dec = pg_v if pg_v is not None else (w3 * p3_v + w25 * p25_v + wr * pr_v)
                for thr in thresholds:
                    pred_pos = (p_dec >= thr) & valid_span
                    p_cnt = int(np.sum(pred_pos))
                    c_cnt = int(np.sum(pred_pos & exact_hit))
                    f1 = (2.0 * c_cnt / (p_cnt + t_pos)) if (p_cnt + t_pos) > 0 else 0.0
                    if f1 > best_f1 + 1e-12:
                        best_f1 = f1
                        best_v_cfg = {"rule": rule, "thr": thr, "weights": [w3, w25, wr]}
        best_cfg[v] = best_v_cfg
    return best_cfg


def apply_3fam_predictions(
    verticals: np.ndarray,
    span_q3: np.ndarray,
    span_q25: np.ndarray,
    span_rmb: np.ndarray,
    p_q3: np.ndarray,
    p_q25: np.ndarray,
    p_rmb: np.ndarray,
    n_buyer: np.ndarray,
    cfg: dict[str, dict[str, Any]],
    p_gate: np.ndarray | None = None,
) -> np.ndarray:
    """Predict final strings using binary gate (p_gate or linear blend) + 3-family span selection."""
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
            w3, w25, wr = vc["weights"]
            p_dec = w3 * float(p_q3[i]) + w25 * float(p_q25[i]) + wr * float(p_rmb[i])
        if p_dec < float(vc["thr"]):
            preds[i] = NONE_LABEL
            continue
        chosen = select_span_3family(
            str(span_q3[i]),
            str(span_q25[i]),
            str(span_rmb[i]),
            float(p_q3[i]),
            float(p_q25[i]),
            float(p_rmb[i]),
            rule=str(vc["rule"]),
        )
        preds[i] = chosen if chosen else NONE_LABEL
    return preds


def write_versioned_submission(
    sub_dir: Path,
    df_sub: pd.DataFrame,
    test_df: pd.DataFrame,
    test_csv_path: Path,
    model_version: str,
    folds: list[int],
    nested_oof_f1: float | None,
    val_metrics: dict[str, Any],
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    sub_dir.mkdir(parents=True, exist_ok=True)
    answer_path = sub_dir / "answer.csv"
    save_submission(df_sub[["chat_id", "target_price"]], answer_path)
    stats = validate_submission(answer_path, test_csv_path)

    merged = load_csv_strict(answer_path).merge(test_df[["chat_id", "vertical", "payload"]], on="chat_id")
    rates = {
        v: round(float((merged[merged["vertical"] == v]["target_price"] != NONE_LABEL).mean()), 4)
        for v in VERTICALS
    }

    bad_substr = 0
    bad_no_buyer = 0
    non_digit_preds: list[str] = []
    for _, row in merged.iterrows():
        p = str(row["target_price"])
        if p != NONE_LABEL:
            msgs = json.loads(row["payload"])
            if sum(1 for m in msgs if m.get("side") is False) == 0:
                bad_no_buyer += 1
            if not any(p in str(m.get("text", "")) for m in msgs):
                bad_substr += 1
            if not _DIGIT_RE.search(p):
                non_digit_preds.append(p)

    meta = {
        "model_version": model_version,
        "folds": folds,
        "input_test_file": str(test_csv_path.name),
        "input_test_sha256": sha256_file(test_csv_path),
        "output_answer_sha256": sha256_file(answer_path),
        "validation_stats": stats,
        "bad_substr": bad_substr,
        "bad_no_buyer": bad_no_buyer,
        "non_digit_preds": non_digit_preds,
        "per_vertical_test_price_rate": rates,
        "nested_oof_macro_f1": nested_oof_f1,
        "val_macro_f1": float(val_metrics["macro_f1"]),
        "val_per_vertical_f1": {
            v: round(float(val_metrics["per_vertical"][v]["f1"]), 6) for v in VERTICALS
        },
    }
    if extra_meta:
        meta.update(extra_meta)

    with open(sub_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"\nVersioned submission saved -> {answer_path}")
    print(f"  stats={stats}, bad_substr={bad_substr}, bad_no_buyer={bad_no_buyer}, non_digit_preds={non_digit_preds}")
    print(f"  test price rates={rates}")
    return meta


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

    # 1. Load & aggregate 5-fold Qwen3-8B predictions
    q3_oof_parts, q3_val_parts, q3_test_parts = [], [], []
    print("=== Single-Fold Qwen3-8B-unsloth-bnb-4bit Summary ===")
    for k in range(5):
        oof_k = load_csv_strict(preds_dir / f"qwen3_8b_qlora_v1_fold{k}_oof.csv")
        val_k = load_csv_strict(preds_dir / f"qwen3_8b_qlora_v1_fold{k}_val.csv")
        test_k = load_csv_strict(preds_dir / f"qwen3_8b_qlora_v1_fold{k}_test.csv")

        m_oof = train_df[train_df["fold"] == k][["chat_id", "vertical", "target"]].merge(
            oof_k[["chat_id", "target_price"]], on="chat_id", how="inner"
        )
        m_val = val_df[["chat_id", "vertical", "target"]].merge(
            val_k[["chat_id", "target_price"]], on="chat_id", how="inner"
        )
        assert len(m_oof) == int((train_df["fold"] == k).sum()), f"Qwen3 Fold {k} OOF mismatch"
        assert len(m_val) == len(val_df), f"Qwen3 Fold {k} val mismatch"
        assert len(test_k) == len(test_df), f"Qwen3 Fold {k} test mismatch"

        f1_o = compute_macro_f1(m_oof[["chat_id", "vertical", "target"]], m_oof[["chat_id", "target_price"]])
        f1_v = compute_macro_f1(m_val[["chat_id", "vertical", "target"]], m_val[["chat_id", "target_price"]])
        print(
            f"  Fold {k}: OOF Macro-F1={f1_o['macro_f1']:.4f} (S={f1_o['per_vertical']['Services']['f1']:.4f}) | "
            f"VAL {_fmt(f1_v)}"
        )
        q3_oof_parts.append(oof_k)
        q3_val_parts.append(val_k)
        q3_test_parts.append(test_k)

    q3_oof_aligned = train_df[["chat_id", "vertical", "target", "fold"]].merge(
        pd.concat(q3_oof_parts, ignore_index=True)[["chat_id", "raw_pred", "target_price", "p_has_price", "log_odds", "match_mode"]],
        on="chat_id", how="left", validate="one_to_one",
    )
    assert not q3_oof_aligned["target_price"].isna().any()
    q3_oof_aligned.to_csv(preds_dir / "qwen3_8b_5fold_oof.csv", index=False, encoding="utf-8", lineterminator="\n")

    q3_oof_metrics = compute_macro_f1(
        q3_oof_aligned[["chat_id", "vertical", "target"]],
        q3_oof_aligned[["chat_id", "target_price"]],
    )
    print(f"\n5-fold Qwen3-8B Full OOF (N={len(q3_oof_aligned)}): {_fmt(q3_oof_metrics)}")

    # 2. Load Qwen2.5-7B 5-fold and RuModernBERT 5-fold predictions
    q25_oof_aligned = train_df[["chat_id", "vertical", "target", "fold"]].merge(
        load_csv_strict(preds_dir / "qwen25_7b_5fold_oof.csv")[["chat_id", "target_price", "p_has_price", "log_odds"]],
        on="chat_id", how="left", validate="one_to_one",
    )
    q25_val_parts = [load_csv_strict(preds_dir / f"qwen25_7b_qlora_v1_fold{k}_val.csv") for k in range(5)]
    q25_test_parts = [load_csv_strict(preds_dir / f"qwen25_7b_qlora_v1_fold{k}_test.csv") for k in range(5)]

    rmb_oof_aligned = train_df[["chat_id", "vertical", "target", "fold"]].merge(
        load_csv_strict(preds_dir / "rumodernbert_base_v1_oof.csv")[["chat_id", "pred_span", "target_price", "qa_margin", "cls_logit", "score"]],
        on="chat_id", how="left", validate="one_to_one",
    )
    rmb_val_aligned = val_df[["chat_id", "vertical", "target"]].merge(
        load_csv_strict(preds_dir / "rumodernbert_base_v1_val.csv")[["chat_id", "pred_span", "target_price", "qa_margin", "cls_logit", "score"]],
        on="chat_id", how="left", validate="one_to_one",
    )
    rmb_test_aligned = test_df[["chat_id", "vertical"]].merge(
        load_csv_strict(preds_dir / "rumodernbert_base_v1_test_probs.csv")[["chat_id", "pred_span", "target_price", "qa_margin", "cls_logit", "score"]],
        on="chat_id", how="left", validate="one_to_one",
    )

    # 3. 5-fold Qwen3-8B consensus (full-OOF Platt for val/test transform only)
    y_bin_oof = (train_df["target"].to_numpy() != NONE_LABEL).astype(np.int32)
    vert_oof = train_df["vertical"].to_numpy()
    folds_oof = train_df["fold"].astype(int).to_numpy()
    targets_oof = train_df["target"].to_numpy()
    n_buyer_oof = train_meta["n_buyer"].to_numpy()

    l_q3_raw = q3_oof_aligned["log_odds"].astype(np.float64).to_numpy()
    l_q25_raw = q25_oof_aligned["log_odds"].astype(np.float64).to_numpy()
    l_rmb_raw = rmb_oof_aligned["score"].astype(np.float64).to_numpy()

    q3_sc = fit_platt_per_vertical(l_q3_raw, y_bin_oof, vert_oof)
    q25_sc = fit_platt_per_vertical(l_q25_raw, y_bin_oof, vert_oof)
    r_sc = fit_platt_per_vertical(l_rmb_raw, y_bin_oof, vert_oof)

    q3_val_cons = build_qwen_5fold_consensus(q3_val_parts, val_df, q3_sc, val_meta["n_buyer"].to_numpy(), 0.50)
    q3_test_cons = build_qwen_5fold_consensus(q3_test_parts, test_df, q3_sc, test_meta["n_buyer"].to_numpy(), 0.50)
    q3_val_cons.to_csv(preds_dir / "qwen3_8b_5fold_val.csv", index=False, encoding="utf-8", lineterminator="\n")
    save_submission(q3_test_cons[["chat_id", "target_price"]], preds_dir / "qwen3_8b_5fold_test.csv")

    q3_val_metrics = compute_macro_f1(val_df[["chat_id", "vertical", "target"]], q3_val_cons[["chat_id", "target_price"]])
    print(f"5-fold Qwen3-8B Consensus VAL (N={len(val_df)}): {_fmt(q3_val_metrics)}")

    q25_val_cons = build_qwen_5fold_consensus(q25_val_parts, val_df, q25_sc, val_meta["n_buyer"].to_numpy(), 0.50)
    q25_test_cons = build_qwen_5fold_consensus(q25_test_parts, test_df, q25_sc, test_meta["n_buyer"].to_numpy(), 0.50)

    # 4. STRICTLY NESTED 5-Fold Outer CV for 3-Family Ensembles (also yields leak-free stacker models)
    span_q3_oof = q3_oof_aligned["target_price"].to_numpy()
    span_q25_oof = q25_oof_aligned["target_price"].to_numpy()
    span_rmb_oof = rmb_oof_aligned["pred_span"].to_numpy()
    qa_margin_oof = rmb_oof_aligned["qa_margin"].astype(np.float64).to_numpy()
    cls_logit_oof = rmb_oof_aligned["cls_logit"].astype(np.float64).to_numpy()

    nested_platt_fixed = np.empty(len(train_df), dtype=object)
    nested_platt_tuned = np.empty(len(train_df), dtype=object)
    nested_lgb_fixed = np.empty(len(train_df), dtype=object)
    nested_lgb_tuned = np.empty(len(train_df), dtype=object)
    nested_p_lgb = np.zeros(len(train_df), dtype=np.float64)
    nested_p_q3_va = np.zeros(len(train_df), dtype=np.float64)
    nested_p_q25_va = np.zeros(len(train_df), dtype=np.float64)
    nested_p_rmb_va = np.zeros(len(train_df), dtype=np.float64)
    full_lgb_models: list[lgb.LGBMClassifier] = []
    feature_columns: list[str] = []

    for outer_k in range(5):
        tr = folds_oof != outer_k
        va = folds_oof == outer_k

        # Fit Platt strictly inside outer fold tr (inner 4-fold for tr features, full-tr for va)
        p_q3_tr, l_q3_tr, p_q3_va, l_q3_va = fit_nested_platt_block(l_q3_raw, y_bin_oof, vert_oof, folds_oof, tr, va)
        p_q25_tr, l_q25_tr, p_q25_va, l_q25_va = fit_nested_platt_block(l_q25_raw, y_bin_oof, vert_oof, folds_oof, tr, va)
        p_rmb_tr, l_rmb_tr, p_rmb_va, l_rmb_va = fit_nested_platt_block(l_rmb_raw, y_bin_oof, vert_oof, folds_oof, tr, va)
        nested_p_q3_va[va] = p_q3_va
        nested_p_q25_va[va] = p_q25_va
        nested_p_rmb_va[va] = p_rmb_va

        # (A) 3-Family Platt Linear Blend strictly nested
        cfg_pf = tune_3fam_decision_on_split(
            targets_oof[tr], vert_oof[tr], span_q3_oof[tr], span_q25_oof[tr], span_rmb_oof[tr],
            p_q3_tr, p_q25_tr, p_rmb_tr, n_buyer_oof[tr], tune_threshold=False, p_gate=None,
        )
        cfg_pt = tune_3fam_decision_on_split(
            targets_oof[tr], vert_oof[tr], span_q3_oof[tr], span_q25_oof[tr], span_rmb_oof[tr],
            p_q3_tr, p_q25_tr, p_rmb_tr, n_buyer_oof[tr], tune_threshold=True, p_gate=None,
        )
        nested_platt_fixed[va] = apply_3fam_predictions(
            vert_oof[va], span_q3_oof[va], span_q25_oof[va], span_rmb_oof[va],
            p_q3_va, p_q25_va, p_rmb_va, n_buyer_oof[va], cfg_pf, p_gate=None,
        )
        nested_platt_tuned[va] = apply_3fam_predictions(
            vert_oof[va], span_q3_oof[va], span_q25_oof[va], span_rmb_oof[va],
            p_q3_va, p_q25_va, p_rmb_va, n_buyer_oof[va], cfg_pt, p_gate=None,
        )

        # (B) 3-Family LightGBM Meta-Stacker strictly nested (saved directly for leak-free test inference)
        X_tr = build_stage4_meta_features(
            p_q3_tr, l_q3_tr, p_q25_tr, l_q25_tr, p_rmb_tr, l_rmb_tr,
            qa_margin_oof[tr], cls_logit_oof[tr],
            span_q3_oof[tr], span_q25_oof[tr], span_rmb_oof[tr],
            train_meta[tr],
        )
        X_va = build_stage4_meta_features(
            p_q3_va, l_q3_va, p_q25_va, l_q25_va, p_rmb_va, l_rmb_va,
            qa_margin_oof[va], cls_logit_oof[va],
            span_q3_oof[va], span_q25_oof[va], span_rmb_oof[va],
            train_meta[va],
        )
        feature_columns = list(X_tr.columns)

        # Inner 4-fold OOF LightGBM inside tr to fit rule/threshold without leakage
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

        cfg_lf = tune_3fam_decision_on_split(
            targets_oof[tr], vert_oof[tr], span_q3_oof[tr], span_q25_oof[tr], span_rmb_oof[tr],
            p_q3_tr, p_q25_tr, p_rmb_tr, n_buyer_oof[tr], tune_threshold=False, p_gate=p_lgb_tr,
        )
        cfg_lt = tune_3fam_decision_on_split(
            targets_oof[tr], vert_oof[tr], span_q3_oof[tr], span_q25_oof[tr], span_rmb_oof[tr],
            p_q3_tr, p_q25_tr, p_rmb_tr, n_buyer_oof[tr], tune_threshold=True, p_gate=p_lgb_tr,
        )
        nested_lgb_fixed[va] = apply_3fam_predictions(
            vert_oof[va], span_q3_oof[va], span_q25_oof[va], span_rmb_oof[va],
            p_q3_va, p_q25_va, p_rmb_va, n_buyer_oof[va], cfg_lf, p_gate=p_lgb_va,
        )
        nested_lgb_tuned[va] = apply_3fam_predictions(
            vert_oof[va], span_q3_oof[va], span_q25_oof[va], span_rmb_oof[va],
            p_q3_va, p_q25_va, p_rmb_va, n_buyer_oof[va], cfg_lt, p_gate=p_lgb_va,
        )

    m_nest_pf = compute_macro_f1(train_df[["chat_id", "vertical", "target"]], pd.DataFrame({"chat_id": train_df["chat_id"], "target_price": nested_platt_fixed}))
    m_nest_pt = compute_macro_f1(train_df[["chat_id", "vertical", "target"]], pd.DataFrame({"chat_id": train_df["chat_id"], "target_price": nested_platt_tuned}))
    m_nest_lf = compute_macro_f1(train_df[["chat_id", "vertical", "target"]], pd.DataFrame({"chat_id": train_df["chat_id"], "target_price": nested_lgb_fixed}))
    m_nest_lt = compute_macro_f1(train_df[["chat_id", "vertical", "target"]], pd.DataFrame({"chat_id": train_df["chat_id"], "target_price": nested_lgb_tuned}))

    q3_nest_preds = np.where((n_buyer_oof == 0) | (span_q3_oof == NONE_LABEL) | (nested_p_q3_va < 0.50), NONE_LABEL, span_q3_oof)
    m_nest_q3 = compute_macro_f1(train_df[["chat_id", "vertical", "target"]], pd.DataFrame({"chat_id": train_df["chat_id"], "target_price": q3_nest_preds}))

    print("\n=== STRICTLY NESTED 5-Fold Outer CV (N=19,863) ===")
    print(f"  Qwen3-8B Platt-OOF (thr=0.50) : {_fmt(m_nest_q3)}")
    print(f"  3-Family Platt Fixed thr=0.50 : {_fmt(m_nest_pf)}")
    print(f"  3-Family Platt Tuned thr      : {_fmt(m_nest_pt)}")
    print(f"  3-Family LGBM Fixed thr=0.50  : {_fmt(m_nest_lf)} | Nested LogLoss={log_loss(y_bin_oof, nested_p_lgb):.4f}")
    print(f"  3-Family LGBM Tuned thr       : {_fmt(m_nest_lt)}")

    # 5. Fit final decision rules on leak-free nested OOF probs and apply to val & test
    full_cfg_pf = tune_3fam_decision_on_split(targets_oof, vert_oof, span_q3_oof, span_q25_oof, span_rmb_oof, nested_p_q3_va, nested_p_q25_va, nested_p_rmb_va, n_buyer_oof, False, None)
    full_cfg_pt = tune_3fam_decision_on_split(targets_oof, vert_oof, span_q3_oof, span_q25_oof, span_rmb_oof, nested_p_q3_va, nested_p_q25_va, nested_p_rmb_va, n_buyer_oof, True, None)
    full_cfg_lf = tune_3fam_decision_on_split(targets_oof, vert_oof, span_q3_oof, span_q25_oof, span_rmb_oof, nested_p_q3_va, nested_p_q25_va, nested_p_rmb_va, n_buyer_oof, False, nested_p_lgb)
    full_cfg_lt = tune_3fam_decision_on_split(targets_oof, vert_oof, span_q3_oof, span_q25_oof, span_rmb_oof, nested_p_q3_va, nested_p_q25_va, nested_p_rmb_va, n_buyer_oof, True, nested_p_lgb)

    # Calibrate val/test features cleanly
    v_val = val_df["vertical"].to_numpy()
    v_test = test_df["vertical"].to_numpy()
    nb_val = val_meta["n_buyer"].to_numpy()
    nb_test = test_meta["n_buyer"].to_numpy()

    p_r_val, l_r_val = apply_platt_per_vertical(rmb_val_aligned["score"].astype(np.float64).to_numpy(), v_val, r_sc)
    p_r_test, l_r_test = apply_platt_per_vertical(rmb_test_aligned["score"].astype(np.float64).to_numpy(), v_test, r_sc)

    p_q3_val, l_q3_val = q3_val_cons["p_qwen_cal"].to_numpy(), q3_val_cons["logit_qwen_cal"].to_numpy()
    p_q25_val, l_q25_val = q25_val_cons["p_qwen_cal"].to_numpy(), q25_val_cons["logit_qwen_cal"].to_numpy()
    span_q3_val, span_q25_val, span_r_val = q3_val_cons["best_span"].to_numpy(), q25_val_cons["best_span"].to_numpy(), rmb_val_aligned["pred_span"].to_numpy()

    p_q3_test, l_q3_test = q3_test_cons["p_qwen_cal"].to_numpy(), q3_test_cons["logit_qwen_cal"].to_numpy()
    p_q25_test, l_q25_test = q25_test_cons["p_qwen_cal"].to_numpy(), q25_test_cons["logit_qwen_cal"].to_numpy()
    span_q3_test, span_q25_test, span_r_test = q3_test_cons["best_span"].to_numpy(), q25_test_cons["best_span"].to_numpy(), rmb_test_aligned["pred_span"].to_numpy()

    X_val = build_stage4_meta_features(
        p_q3_val, l_q3_val, p_q25_val, l_q25_val, p_r_val, l_r_val,
        rmb_val_aligned["qa_margin"].astype(np.float64).to_numpy(),
        rmb_val_aligned["cls_logit"].astype(np.float64).to_numpy(),
        span_q3_val, span_q25_val, span_r_val, val_meta,
    )
    X_test = build_stage4_meta_features(
        p_q3_test, l_q3_test, p_q25_test, l_q25_test, p_r_test, l_r_test,
        rmb_test_aligned["qa_margin"].astype(np.float64).to_numpy(),
        rmb_test_aligned["cls_logit"].astype(np.float64).to_numpy(),
        span_q3_test, span_q25_test, span_r_test, test_meta,
    )

    p_lgb_val = np.mean([m.predict_proba(X_val)[:, 1] for m in full_lgb_models], axis=0)
    p_lgb_test = np.mean([m.predict_proba(X_test)[:, 1] for m in full_lgb_models], axis=0)

    val_pf = apply_3fam_predictions(v_val, span_q3_val, span_q25_val, span_r_val, p_q3_val, p_q25_val, p_r_val, nb_val, full_cfg_pf, None)
    val_pt = apply_3fam_predictions(v_val, span_q3_val, span_q25_val, span_r_val, p_q3_val, p_q25_val, p_r_val, nb_val, full_cfg_pt, None)
    val_lf = apply_3fam_predictions(v_val, span_q3_val, span_q25_val, span_r_val, p_q3_val, p_q25_val, p_r_val, nb_val, full_cfg_lf, p_lgb_val)
    val_lt = apply_3fam_predictions(v_val, span_q3_val, span_q25_val, span_r_val, p_q3_val, p_q25_val, p_r_val, nb_val, full_cfg_lt, p_lgb_val)

    print("\n=== Honest VAL.CSV Evaluation (N=3,621, zero peeking) ===")
    for name, preds_v in [
        ("3-Fam Platt Fixed thr=0.50", val_pf),
        ("3-Fam Platt Tuned thr     ", val_pt),
        ("3-Fam LGBM Fixed thr=0.50 ", val_lf),
        ("3-Fam LGBM Tuned thr      ", val_lt),
    ]:
        mv = compute_macro_f1(val_df[["chat_id", "vertical", "target"]], pd.DataFrame({"chat_id": val_df["chat_id"], "target_price": preds_v}))
        print(f"  {name}: {_fmt(mv)}")

    # Select winning strategy STRICTLY by Nested-OOF Macro-F1 under fixed thr=0.50 policy
    candidates = [
        ("platt_3fam_fixed", float(m_nest_pf["macro_f1"]), val_pf, full_cfg_pf, None, None),
        ("lgb_3fam_fixed", float(m_nest_lf["macro_f1"]), val_lf, full_cfg_lf, p_lgb_val, p_lgb_test),
    ]
    best_name, best_nested_f1, best_val_preds, best_cfg, _, best_gate_test = max(candidates, key=lambda c: c[1])
    print(f"\n>>> SELECTED STRICTLY BY NESTED-OOF (thr=0.50 policy): {best_name} (Nested-OOF={best_nested_f1:.4f}) <<<")
    print(f"  Full-OOF config: {best_cfg}")

    best_test_preds = apply_3fam_predictions(
        v_test, span_q3_test, span_q25_test, span_r_test, p_q3_test, p_q25_test, p_r_test, nb_test, best_cfg, best_gate_test
    )

    # Persist artifacts (Platt + LightGBM + config)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    with open(artifact_dir / "platt_scalers.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "qwen3_8b": {v: list(q3_sc[v]) for v in VERTICALS},
                "qwen25_7b": {v: list(q25_sc[v]) for v in VERTICALS},
                "rumodernbert": {v: list(r_sc[v]) for v in VERTICALS},
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    for k, clf_k in enumerate(full_lgb_models):
        clf_k.booster_.save_model(str(artifact_dir / f"lgb_fold_{k}.txt"))
    with open(artifact_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "selected_strategy": best_name,
                "nested_oof_macro_f1": best_nested_f1,
                "per_vertical_config": best_cfg,
                "feature_columns": feature_columns,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    print(f"Saved trained Stage 4 stacker artifacts to {artifact_dir}")

    # Save val & test ensemble predictions
    best_val_df = pd.DataFrame(
        {
            "chat_id": val_df["chat_id"].to_numpy(),
            "vertical": v_val,
            "target": val_df["target"].to_numpy(),
            "target_price": best_val_preds,
            "q3_span": span_q3_val,
            "q25_span": span_q25_val,
            "rmb_span": span_r_val,
            "p_q3_cal": p_q3_val,
            "p_q25_cal": p_q25_val,
            "p_rmb_cal": p_r_val,
            "p_lgb": p_lgb_val,
        }
    )
    best_val_df.to_csv(preds_dir / "ensemble_stage4_best_val.csv", index=False, encoding="utf-8", lineterminator="\n")
    best_test_sub = pd.DataFrame({"chat_id": test_df["chat_id"].to_numpy(), "target_price": best_test_preds})
    save_submission(best_test_sub, preds_dir / "ensemble_stage4_best_test.csv")

    best_val_metrics = compute_macro_f1(
        val_df[["chat_id", "vertical", "target"]],
        best_val_df[["chat_id", "target_price"]],
    )

    # 6. Versioned Stepik submissions
    write_versioned_submission(
        sub_dir=subs_dir / "stage4_qwen3_5fold",
        df_sub=q3_test_cons,
        test_df=test_df,
        test_csv_path=test_csv_path,
        model_version="qwen3_8b_qlora_v1_5fold_consensus",
        folds=[0, 1, 2, 3, 4],
        nested_oof_f1=float(m_nest_q3["macro_f1"]),
        val_metrics=q3_val_metrics,
    )
    write_versioned_submission(
        sub_dir=subs_dir / "stage4_3fam_best",
        df_sub=best_test_sub,
        test_df=test_df,
        test_csv_path=test_csv_path,
        model_version=f"stage4_3fam_{best_name}",
        folds=[0, 1, 2, 3, 4],
        nested_oof_f1=best_nested_f1,
        val_metrics=best_val_metrics,
        extra_meta={"per_vertical_config": best_cfg},
    )

    # 7. Diagnostics: Top LGBM features, Val error breakdown, fixed vs broken, Oracle candidates
    print("\n=== Top 12 Stage 4 LightGBM Meta-Features ===")
    imp = np.mean([m.feature_importances_ for m in full_lgb_models], axis=0)
    for fname, val_imp in sorted(zip(feature_columns, imp), key=lambda x: -x[1])[:12]:
        print(f"  {fname:<24s}: {val_imp:.1f}")

    print("\n=== Val Error Analysis Breakdown ===")
    q25_s3_val = load_csv_strict(preds_dir / "qwen25_7b_5fold_val.csv")
    rmb_s3_val = rmb_val_aligned["target_price"].to_numpy()
    s3_ens_val = load_csv_strict(preds_dir / "ensemble_5fold_best_val.csv")

    for lbl, p_arr in [
        ("RuModernBERT_5f", rmb_s3_val),
        ("Qwen25_7B_5f", q25_s3_val["target_price"].to_numpy()),
        ("Qwen3_8B_5f", q3_val_cons["target_price"].to_numpy()),
        ("Stage3_2Fam_LGB", s3_ens_val["target_price"].to_numpy()),
        ("Stage4_3Fam_Best", best_val_preds),
    ]:
        edf = pd.DataFrame({"vertical": v_val, "target": val_df["target"].to_numpy(), "pred_used": p_arr})
        edf["err_type"] = [classify_error(t, p) for t, p in zip(edf["target"], edf["pred_used"])]
        print(f"\n--- {lbl} ---")
        print(summarize_errors(edf, lbl).to_string(index=False))

    t_val_arr = val_df["target"].to_numpy()
    s3_arr = s3_ens_val["target_price"].to_numpy()
    q3_arr = q3_val_cons["target_price"].to_numpy()
    print("\n=== Per-Vertical Fixed vs Broken (Stage 4 3-Fam vs Stage 3 2-Fam & Qwen3_5f) ===")
    for v in VERTICALS:
        vm = v_val == v
        fix_s3 = int(np.sum(vm & (best_val_preds == t_val_arr) & (s3_arr != t_val_arr)))
        brk_s3 = int(np.sum(vm & (best_val_preds != t_val_arr) & (s3_arr == t_val_arr)))
        fix_q3 = int(np.sum(vm & (best_val_preds == t_val_arr) & (q3_arr != t_val_arr)))
        brk_q3 = int(np.sum(vm & (best_val_preds != t_val_arr) & (q3_arr == t_val_arr)))
        print(f"  {v:<9s}: vs Stage3_2Fam (+{fix_s3} / -{brk_s3} = {fix_s3-brk_s3:+d}) | vs Qwen3_5f (+{fix_q3} / -{brk_q3} = {fix_q3-brk_q3:+d})")

    rem_err = best_val_preds != t_val_arr
    oracle_hit = (
        (span_q3_val == t_val_arr)
        | (span_q25_val == t_val_arr)
        | (span_r_val == t_val_arr)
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
