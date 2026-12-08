"""Regression unit tests for ensemble probability gating, 3-family span selection, and SHA256 cache."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.ensemble_stage3 import apply_platt_blend_predictions
from src.ensemble_stage4 import select_span_3family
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
