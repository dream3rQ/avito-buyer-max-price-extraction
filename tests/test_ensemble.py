"""Regression unit tests for ensemble probability gating, 3-family span selection, and SHA256 cache."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.ensemble_stage3 import apply_platt_blend_predictions
from src.ensemble_stage4 import select_span_3family
from src.ensemble_stage5 import repostprocess_llm_df, select_span_nfamily
from src.metrics import NONE_LABEL
from src.run_qwen3_5fold import is_cached_test_valid, write_test_cache_metadata


def test_higher_conf_uses_individual_probs_not_p_lgb() -> None:
    """When p_gate >= thr and both spans differ, higher_conf must compare p_q vs p_r (selecting BERT if p_r > p_q)."""
    preds = apply_platt_blend_predictions(
        verticals=np.array(["Goods"], dtype=object),
        span_q=np.array(["1000"], dtype=object),
        span_r=np.array(["2000"], dtype=object),
        p_q=np.array([0.62]),
        p_r=np.array([0.89]),
        n_buyer=np.array([2]),
        params={"Goods": (1.0, 0.50, "higher_conf")},
        p_gate=np.array([0.75]),
    )
    assert preds[0] == "2000"

    # Opposite case: p_q > p_r -> Qwen span wins
    preds_q = apply_platt_blend_predictions(
        verticals=np.array(["Goods"], dtype=object),
        span_q=np.array(["1000"], dtype=object),
        span_r=np.array(["2000"], dtype=object),
        p_q=np.array([0.92]),
        p_r=np.array([0.71]),
        n_buyer=np.array([2]),
        params={"Goods": (1.0, 0.50, "higher_conf")},
        p_gate=np.array([0.75]),
    )
    assert preds_q[0] == "1000"


def test_select_span_3family_majority_and_rules() -> None:
    # 2-of-3 majority when Q25 and RMB (with p_rmb >= 0.50) agree
    assert select_span_3family("500", "600", "600", 0.90, 0.70, 0.75, rule="q3_first") == "600"

    # RMB with p_rmb < 0.50 must NOT cast a majority vote against Q3
    assert select_span_3family("500", "NONE", "600", 0.70, 0.10, 0.40, rule="higher_conf") == "500"

    # Fallback to RMB span when both LLMs are NONE
    assert select_span_3family("NONE", "NONE", "600", 0.30, 0.25, 0.45, rule="q3_first") == "600"

    # All 3 different -> rule decides cleanly
    assert select_span_3family("500", "600", "700", 0.65, 0.70, 0.88, rule="q3_first") == "500"
    assert select_span_3family("500", "600", "700", 0.65, 0.70, 0.88, rule="higher_conf") == "700"

    # hybrid_boundary: boundary conflict uses higher_conf; price conflict uses q3_first
    assert select_span_3family("27", "35", "27+ ку", 0.80, 0.60, 0.92, rule="hybrid_boundary") == "27+ ку"
    assert select_span_3family("500", "600", "700", 0.65, 0.70, 0.88, rule="hybrid_boundary") == "500"

    # All NONE -> NONE
    assert select_span_3family("NONE", "NONE", "NONE", 0.1, 0.1, 0.1, rule="q3_first") == NONE_LABEL


def test_sha256_cache_validation(tmp_path: Path) -> None:
    in_csv = tmp_path / "test.csv"
    pred_csv = tmp_path / "pred_test.csv"
    in_csv.write_text("chat_id,vertical,payload\n1,Goods,[]\n", encoding="utf-8")
    pred_csv.write_text("chat_id,target_price\n1,NONE\n", encoding="utf-8")

    assert is_cached_test_valid(pred_csv, in_csv) is False
    write_test_cache_metadata(pred_csv, in_csv, {"fold": 0})
    assert is_cached_test_valid(pred_csv, in_csv) is True

    # Mutate input file -> cache must invalidate immediately
    in_csv.write_text("chat_id,vertical,payload\n2,Goods,[]\n", encoding="utf-8")
    assert is_cached_test_valid(pred_csv, in_csv) is False


def test_select_span_nfamily_4family_voting_and_rules() -> None:
    # 1. Active majority (2+ families >= 0.50 agreeing) beats single higher prob
    assert (
        select_span_nfamily(
            [("avibe", "500", 0.92), ("q3", "600", 0.65), ("q25", "600", 0.60), ("rmb", "700", 0.70)],
            rule="primary_first",
        )
        == "600"
    )

    # 2. 2-vs-2 tie -> broken by higher sum of calibrated probabilities
    assert (
        select_span_nfamily(
            [("avibe", "500", 0.60), ("q3", "500", 0.62), ("q25", "600", 0.85), ("rmb", "600", 0.80)],
            rule="primary_first",
        )
        == "600"
    )

    # 3. Family below active_thr=0.50 is ignored when at least one family >= 0.50
    assert (
        select_span_nfamily(
            [("avibe", "500", 0.70), ("q3", "600", 0.45), ("q25", "600", 0.40), ("rmb", "NONE", 0.20)],
            rule="primary_first",
        )
        == "500"
    )

    # 4. Fallback when meta-gate fired but NO family reached active_thr=0.50
    assert (
        select_span_nfamily(
            [("avibe", "500", 0.45), ("q3", "600", 0.40), ("q25", "600", 0.35), ("rmb", "NONE", 0.10)],
            rule="primary_first",
        )
        == "600"
    )

    # 5. All active candidates differ -> tie-breaker rule applies
    disjoint = [("avibe", "500", 0.62), ("q3", "600", 0.71), ("q25", "700", 0.91), ("rmb", "800", 0.65)]
    assert select_span_nfamily(disjoint, rule="primary_first") == "500"
    assert select_span_nfamily(disjoint, rule="higher_conf") == "700"
    assert select_span_nfamily(disjoint, rule="hybrid_boundary") == "500"

    # Boundary conflict -> hybrid_boundary delegates to higher_conf
    bnd = [("avibe", "27", 0.75), ("q3", "35", 0.60), ("q25", "NONE", 0.10), ("rmb", "27+ ку", 0.90)]
    assert select_span_nfamily(bnd, rule="hybrid_boundary") == "27+ ку"

    # 6. All NONE -> NONE
    assert (
        select_span_nfamily(
            [("avibe", "NONE", 0.1), ("q3", "NONE", 0.1), ("q25", "NONE", 0.1), ("rmb", "NONE", 0.1)],
            rule="primary_first",
        )
        == NONE_LABEL
    )


def test_repostprocess_llm_df_rejects_partial_number_and_preserves_valid() -> None:
    source_df = pd.DataFrame(
        [
            {"chat_id": "1", "payload": json.dumps([{"side": False, "text": "За 12000 руб возьму"}], ensure_ascii=False)},
            {"chat_id": "2", "payload": json.dumps([{"side": False, "text": "За 12,5к заберу?"}], ensure_ascii=False)},
        ]
    )
    pred_df = pd.DataFrame(
        [
            {"chat_id": "1", "raw_pred": "2000", "target_price": "2000", "match_mode": "exact_buyer"},
            {"chat_id": "2", "raw_pred": "12,5к", "target_price": "12,5к", "match_mode": "exact_buyer"},
        ]
    )
    cleaned, changed = repostprocess_llm_df(pred_df, source_df)
    assert changed == 1
    assert cleaned["target_price"].tolist() == [NONE_LABEL, "12,5к"]
    assert cleaned["match_mode"].tolist() == ["hallucination_rejected", "exact_buyer"]
