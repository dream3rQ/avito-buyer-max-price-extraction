"""Exact Stepik evaluation metric, strict CSV I/O, and submission validation."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Sequence
import unicodedata

import pandas as pd

VERTICALS: tuple[str, ...] = ("Goods", "Transport", "Realty", "Services")
NONE_LABEL: str = "NONE"


def _has_control_chars(text: str) -> bool:
    """Return True if text contains newline, carriage return, GS, or any Unicode Cc control char."""
    for ch in text:
        if ch in ("\n", "\r", "\x1d") or unicodedata.category(ch) == "Cc":
            return True
    return False


def load_csv_strict(path: str | Path) -> pd.DataFrame:
    """Read a UTF-8 CSV keeping all values as raw strings (preserving leading zeros and 'NONE')."""
    return pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False,
        na_filter=False,
        encoding="utf-8",
    )


def save_submission(df: pd.DataFrame, output_path: str | Path) -> None:
    """Validate and save predictions in Stepik answer.csv format (chat_id,target_price)."""
    required_cols = ["chat_id", "target_price"]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns for submission: {missing}")

    out_df = df[required_cols].copy()
    if out_df["chat_id"].isna().any() or out_df["target_price"].isna().any():
        raise ValueError("Submission DataFrame contains NaN values.")

    out_df["chat_id"] = out_df["chat_id"].astype(str)
    out_df["target_price"] = out_df["target_price"].astype(str)

    if (out_df["chat_id"] == "").any():
        raise ValueError("Submission contains empty chat_id.")
    if (out_df["target_price"] == "").any():
        raise ValueError("Submission contains empty target_price (must be price span or 'NONE').")
    bad_ctrl = out_df[out_df["target_price"].map(_has_control_chars)]
    if not bad_ctrl.empty:
        first = bad_ctrl.iloc[0]
        raise ValueError(
            f"Submission contains control/newline characters in target_price for chat_id={first['chat_id']!r}: {first['target_price']!r}"
        )
    if out_df["chat_id"].duplicated().any():
        raise ValueError("Submission contains duplicate chat_id values.")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(
        output_path,
        index=False,
        encoding="utf-8",
        lineterminator="\n",
        quoting=csv.QUOTE_MINIMAL,
    )


def compute_vertical_f1(y_true: Sequence[str], y_pred: Sequence[str]) -> dict[str, float | int]:
    """Compute Exact-Match F1 = 2*C / (P + T) for a single vertical per Stepik spec."""
    if len(y_true) != len(y_pred):
        raise ValueError(f"Length mismatch: len(y_true)={len(y_true)} != len(y_pred)={len(y_pred)}")

    t_count = 0
    p_count = 0
    c_count = 0

    for idx, (true_val, pred_val) in enumerate(zip(y_true, y_pred)):
        if not isinstance(true_val, str) or not isinstance(pred_val, str):
            raise TypeError(f"All values must be str, got {type(true_val)} and {type(pred_val)} at idx {idx}")
        if pred_val == "":
            raise ValueError(f"Empty prediction at index {idx}; expected price span or '{NONE_LABEL}'.")
        if true_val == "":
            raise ValueError(f"Empty ground truth at index {idx}; expected price span or '{NONE_LABEL}'.")

        true_has_price = true_val != NONE_LABEL
        pred_has_price = pred_val != NONE_LABEL

        if true_has_price:
            t_count += 1
        if pred_has_price:
            p_count += 1
        if true_has_price and pred_val == true_val:
            c_count += 1

    if p_count + t_count == 0:
        f1 = 1.0
    else:
        f1 = (2.0 * c_count) / (p_count + t_count)

    if p_count > 0:
        precision = c_count / p_count
    else:
        precision = 1.0 if t_count == 0 else 0.0

    if t_count > 0:
        recall = c_count / t_count
    else:
        recall = 1.0 if p_count == 0 else 0.0

    return {
        "f1": f1,
        "precision": precision,
        "recall": recall,
        "C": c_count,
        "P": p_count,
        "T": t_count,
    }


def compute_macro_f1(
    df_true: pd.DataFrame,
    df_pred: pd.DataFrame,
    true_col: str = "target",
    pred_col: str = "target_price",
    id_col: str = "chat_id",
    vertical_col: str = "vertical",
    verticals: tuple[str, ...] = VERTICALS,
) -> dict[str, object]:
    """Compute per-vertical Exact-Match F1 and equal-weighted Macro-F1 joined by chat_id."""
    for col, name, frame in [
        (id_col, "df_true", df_true),
        (vertical_col, "df_true", df_true),
        (true_col, "df_true", df_true),
        (id_col, "df_pred", df_pred),
        (pred_col, "df_pred", df_pred),
    ]:
        if col not in frame.columns:
            raise ValueError(f"Column '{col}' missing in {name}")

    if df_true[id_col].duplicated().any():
        raise ValueError(f"Duplicate '{id_col}' values in df_true")
    if df_pred[id_col].duplicated().any():
        raise ValueError(f"Duplicate '{id_col}' values in df_pred")

    true_ids = set(df_true[id_col].astype(str))
    pred_ids = set(df_pred[id_col].astype(str))
    if true_ids != pred_ids:
        missing_ids = len(true_ids - pred_ids)
        extra_ids = len(pred_ids - true_ids)
        raise ValueError(
            f"chat_id mismatch between df_true and df_pred (missing={missing_ids}, extra={extra_ids})"
        )

    merged = pd.merge(
        df_true[[id_col, vertical_col, true_col]].astype(str),
        df_pred[[id_col, pred_col]].astype(str),
        on=id_col,
        how="inner",
        validate="one_to_one",
    )

    present_verticals = set(merged[vertical_col].unique())
    missing_verticals = [v for v in verticals if v not in present_verticals]
    if missing_verticals:
        raise ValueError(f"Missing expected verticals in data: {missing_verticals}")

    per_vertical: dict[str, dict[str, float | int]] = {}
    for vertical in verticals:
        sub = merged[merged[vertical_col] == vertical]
        per_vertical[vertical] = compute_vertical_f1(
            sub[true_col].tolist(),
            sub[pred_col].tolist(),
        )

    macro_f1 = sum(float(per_vertical[v]["f1"]) for v in verticals) / len(verticals)
    return {
        "macro_f1": macro_f1,
        "per_vertical": per_vertical,
    }


def validate_submission(submission_path: str | Path, test_path: str | Path) -> dict[str, object]:
    """Strictly validate answer.csv against test.csv using Python csv.reader."""
    sub_path = Path(submission_path)
    if not sub_path.is_file():
        raise FileNotFoundError(f"Submission file not found: {sub_path}")

    test_df = load_csv_strict(test_path)
    if "chat_id" not in test_df.columns:
        raise ValueError("test_path is missing 'chat_id' column")
    expected_ids = set(test_df["chat_id"].tolist())
    if len(expected_ids) != len(test_df):
        raise ValueError("test_path contains duplicate chat_id values")

    seen_ids: set[str] = set()
    none_count = 0
    price_count = 0
    warnings: list[str] = []

    with sub_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f, delimiter=",")
        try:
            header = next(reader)
        except StopIteration as exc:
            raise ValueError("Submission CSV is empty.") from exc

        if header != ["chat_id", "target_price"]:
            raise ValueError(f"Invalid header {header}; expected ['chat_id', 'target_price']")

        for line_num, row in enumerate(reader, start=2):
            if len(row) != 2:
                raise ValueError(f"Line {line_num}: expected 2 columns, got {len(row)} ({row!r})")
            chat_id, target_price = row
            if chat_id == "":
                raise ValueError(f"Line {line_num}: empty chat_id")
            if target_price == "":
                raise ValueError(f"Line {line_num}: empty target_price for chat_id={chat_id!r}")
            if chat_id in seen_ids:
                raise ValueError(f"Line {line_num}: duplicate chat_id={chat_id!r}")
            seen_ids.add(chat_id)

            if target_price == NONE_LABEL:
                none_count += 1
            else:
                if _has_control_chars(target_price):
                    raise ValueError(
                        f"Line {line_num}: control/newline character in target_price for chat_id={chat_id!r}: {target_price!r}"
                    )
                price_count += 1
                if target_price.strip().lower() == "none":
                    warnings.append(f"Line {line_num}: suspicious non-uppercase 'none' value {target_price!r}")
                if target_price != target_price.strip():
                    warnings.append(f"Line {line_num}: leading/trailing whitespace in {target_price!r}")

    if seen_ids != expected_ids:
        missing = sorted(expected_ids - seen_ids)[:5]
        extra = sorted(seen_ids - expected_ids)[:5]
        raise ValueError(
            f"chat_id mismatch with test.csv: missing={len(expected_ids - seen_ids)} (e.g. {missing}), "
            f"extra={len(seen_ids - expected_ids)} (e.g. {extra})"
        )

    return {
        "valid": True,
        "total_rows": len(seen_ids),
        "price_count": price_count,
        "none_count": none_count,
        "warnings": warnings,
    }
