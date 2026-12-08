"""Unit tests for Stepik exact-match Macro-F1 metric and CSV submission utilities."""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
import pytest

from src.metrics import (
    compute_macro_f1,
    compute_vertical_f1,
    load_csv_strict,
    save_submission,
    validate_submission,
)


def test_screenshot_goods_example() -> None:
    """Exact Goods example from Stepik screenshot: T=3, P=3, C=1 -> F1 = 1/3."""
    y_true = ["13 тысяч", "NONE", "8.5к", "шесть сотен", "NONE"]
    y_pred = ["13 тысяч", "1 лям", "8к", "NONE", "NONE"]

    res = compute_vertical_f1(y_true, y_pred)
    assert res["T"] == 3
    assert res["P"] == 3
    assert res["C"] == 1
    assert math.isclose(res["f1"], 1.0 / 3.0, rel_tol=1e-12)
    assert math.isclose(res["precision"], 1.0 / 3.0, rel_tol=1e-12)
    assert math.isclose(res["recall"], 1.0 / 3.0, rel_tol=1e-12)


def test_screenshot_full_macro_f1_example_with_shuffled_ids() -> None:
    """Full 4-vertical example from Stepik screenshot -> (1/3 + 1 + 0.5 + 0.5)/4 = 7/12 ≈ 0.583."""
    rows_true = [
        # Goods: 1/3
        {"chat_id": "007", "vertical": "Goods", "target": "13 тысяч"},
        {"chat_id": "008", "vertical": "Goods", "target": "NONE"},
        {"chat_id": "009", "vertical": "Goods", "target": "8.5к"},
        {"chat_id": "010", "vertical": "Goods", "target": "шесть сотен"},
        {"chat_id": "011", "vertical": "Goods", "target": "NONE"},
        # Transport: 1.0 (T=1, P=1, C=1)
        {"chat_id": "101", "vertical": "Transport", "target": "500к"},
        {"chat_id": "102", "vertical": "Transport", "target": "NONE"},
        # Realty: 0.5 (T=1, P=3, C=1 -> 2*1/(3+1) = 0.5)
        {"chat_id": "201", "vertical": "Realty", "target": "2 000 000"},
        {"chat_id": "202", "vertical": "Realty", "target": "NONE"},
        {"chat_id": "203", "vertical": "Realty", "target": "NONE"},
        # Services: 0.5 (T=2, P=2, C=1 -> 2*1/(2+2) = 0.5)
        {"chat_id": "301", "vertical": "Services", "target": "1500"},
        {"chat_id": "302", "vertical": "Services", "target": "3000"},
    ]
    rows_pred = [
        # Intentionally shuffled order
        {"chat_id": "302", "target_price": "2500"},
        {"chat_id": "010", "target_price": "NONE"},
        {"chat_id": "201", "target_price": "2 000 000"},
        {"chat_id": "007", "target_price": "13 тысяч"},
        {"chat_id": "102", "target_price": "NONE"},
        {"chat_id": "203", "target_price": "40 000"},
        {"chat_id": "009", "target_price": "8к"},
        {"chat_id": "301", "target_price": "1500"},
        {"chat_id": "011", "target_price": "NONE"},
        {"chat_id": "101", "target_price": "500к"},
        {"chat_id": "008", "target_price": "1 лям"},
        {"chat_id": "202", "target_price": "30 000"},
    ]

    df_true = pd.DataFrame(rows_true)
    df_pred = pd.DataFrame(rows_pred)
    result = compute_macro_f1(df_true, df_pred)

    assert math.isclose(result["per_vertical"]["Goods"]["f1"], 1.0 / 3.0, rel_tol=1e-12)
    assert math.isclose(result["per_vertical"]["Transport"]["f1"], 1.0, rel_tol=1e-12)
    assert math.isclose(result["per_vertical"]["Realty"]["f1"], 0.5, rel_tol=1e-12)
    assert math.isclose(result["per_vertical"]["Services"]["f1"], 0.5, rel_tol=1e-12)
    assert math.isclose(result["macro_f1"], 7.0 / 12.0, rel_tol=1e-12)
    assert round(result["macro_f1"], 3) == 0.583


def test_exact_match_strictness() -> None:
    """Normalized value like 12500 must NOT match 12,5к."""
    res_wrong = compute_vertical_f1(["12,5к"], ["12500"])
    assert res_wrong["C"] == 0
    assert res_wrong["P"] == 1
    assert res_wrong["T"] == 1
    assert res_wrong["f1"] == 0.0

    res_right = compute_vertical_f1(["12,5к"], ["12,5к"])
    assert res_right["C"] == 1
    assert res_right["f1"] == 1.0

    res_all_none = compute_vertical_f1(["NONE", "NONE"], ["NONE", "NONE"])
    assert res_all_none["f1"] == 1.0


def test_csv_roundtrip_leading_zeros_commas_and_none(tmp_path: Path) -> None:
    """Verify 007 stays '007', 'NONE' stays 'NONE', and '12,5к' survives CSV roundtrip."""
    test_path = tmp_path / "test.csv"
    sub_path = tmp_path / "answer.csv"

    test_df = pd.DataFrame(
        [
            {"chat_id": "007", "vertical": "Goods", "payload": "[]"},
            {"chat_id": "008", "vertical": "Goods", "payload": "[]"},
            {"chat_id": "012", "vertical": "Goods", "payload": "[]"},
        ]
    )
    test_df.to_csv(test_path, index=False, encoding="utf-8", lineterminator="\n")

    pred_df = pd.DataFrame(
        [
            {"chat_id": "007", "target_price": "13 тысяч"},
            {"chat_id": "008", "target_price": "NONE"},
            {"chat_id": "012", "target_price": "12,5к"},
        ]
    )
    save_submission(pred_df, sub_path)

    raw_text = sub_path.read_text(encoding="utf-8")
    assert raw_text == 'chat_id,target_price\n007,13 тысяч\n008,NONE\n012,"12,5к"\n'

    summary = validate_submission(sub_path, test_path)
    assert summary["valid"] is True
    assert summary["total_rows"] == 3
    assert summary["price_count"] == 2
    assert summary["none_count"] == 1
    assert summary["warnings"] == []

    reloaded = load_csv_strict(sub_path)
    assert reloaded["chat_id"].tolist() == ["007", "008", "012"]
    assert reloaded["target_price"].tolist() == ["13 тысяч", "NONE", "12,5к"]


def test_validation_errors(tmp_path: Path) -> None:
    """Ensure empty fields, duplicate IDs, mismatched IDs, and bad headers raise ValueError."""
    with pytest.raises(ValueError):
        compute_vertical_f1(["100"], [""])

    test_path = tmp_path / "test.csv"
    pd.DataFrame([{"chat_id": "007", "vertical": "Goods", "payload": "[]"}]).to_csv(
        test_path, index=False, encoding="utf-8"
    )

    bad_header = tmp_path / "bad_header.csv"
    bad_header.write_text("chat_id,target\n007,NONE\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid header"):
        validate_submission(bad_header, test_path)

    empty_pred = tmp_path / "empty_pred.csv"
    empty_pred.write_text("chat_id,target_price\n007,\n", encoding="utf-8")
    with pytest.raises(ValueError, match="empty target_price"):
        validate_submission(empty_pred, test_path)

    wrong_id = tmp_path / "wrong_id.csv"
    wrong_id.write_text("chat_id,target_price\n7,NONE\n", encoding="utf-8")
    with pytest.raises(ValueError, match="chat_id mismatch"):
        validate_submission(wrong_id, test_path)


def test_control_chars_rejected(tmp_path: Path) -> None:
    """Verify newline, CR, and control chars (e.g. \\x1d) are rejected in save and validate."""
    test_path = tmp_path / "test.csv"
    pd.DataFrame([{"chat_id": "007", "vertical": "Goods", "payload": "[]"}]).to_csv(
        test_path, index=False, encoding="utf-8"
    )

    for bad_val in ["400\n", "400\r", "2500\x1d", "100\t200"]:
        bad_df = pd.DataFrame([{"chat_id": "007", "target_price": bad_val}])
        with pytest.raises(ValueError, match="control/newline"):
            save_submission(bad_df, tmp_path / "bad.csv")

        bad_csv = tmp_path / "bad_raw.csv"
        pd.DataFrame([{"chat_id": "007", "target_price": bad_val}]).to_csv(
            bad_csv, index=False, encoding="utf-8"
        )
        with pytest.raises(ValueError, match="control/newline"):
            validate_submission(bad_csv, test_path)
