"""Training, 5-fold CV, OOF threshold tuning, and honest val evaluation for RuModernBERT-base."""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, Sampler
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

from src.data_utils import (
    align_target_to_tokens,
    create_stratified_group_folds,
    deduplicate_train,
    format_dialogue_with_map,
    precompute_token_msg_ids,
)
from src.metrics import NONE_LABEL, VERTICALS, compute_macro_f1, compute_vertical_f1, load_csv_strict
from src.model import ModernBertPriceExtractor, compute_weighted_loss, decode_best_span


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class DialogueDataset(Dataset):
    def __init__(self, records: list[dict[str, Any]]) -> None:
        self.records = records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.records[idx]


class BucketBatchSampler(Sampler[list[int]]):
    """Length-bucketed batch sampler to minimize padding overhead during training."""

    def __init__(self, lengths: list[int], batch_size: int, shuffle: bool = True, seed: int = 42) -> None:
        self.lengths = lengths
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self):
        n = len(self.lengths)
        if not self.shuffle:
            indices = sorted(range(n), key=lambda i: self.lengths[i])
            for i in range(0, n, self.batch_size):
                yield indices[i : i + self.batch_size]
            return

        rng = random.Random(self.seed + self.epoch)
        indices = list(range(n))
        rng.shuffle(indices)
        megabatch_size = self.batch_size * 32
        batches: list[list[int]] = []
        for start in range(0, n, megabatch_size):
            chunk = indices[start : start + megabatch_size]
            chunk.sort(key=lambda i: self.lengths[i])
            for j in range(0, len(chunk), self.batch_size):
                batches.append(chunk[j : j + self.batch_size])
        rng.shuffle(batches)
        for b in batches:
            yield b

    def __len__(self) -> int:
        return (len(self.lengths) + self.batch_size - 1) // self.batch_size


def collate_batch(batch: list[dict[str, Any]], pad_token_id: int) -> dict[str, Any]:
    max_len = max(len(x["input_ids"]) for x in batch)
    max_len = ((max_len + 7) // 8) * 8

    bsz = len(batch)
    input_ids = torch.full((bsz, max_len), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)

    for i, item in enumerate(batch):
        seq = item["input_ids"]
        l = len(seq)
        input_ids[i, :l] = torch.tensor(seq, dtype=torch.long)
        attention_mask[i, :l] = 1

    out: dict[str, Any] = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "indices": [x["idx"] for x in batch],
    }
    if "start_pos" in batch[0]:
        out["start_pos"] = torch.tensor([x["start_pos"] for x in batch], dtype=torch.long)
        out["end_pos"] = torch.tensor([x["end_pos"] for x in batch], dtype=torch.long)
        out["has_price"] = torch.tensor([x["has_price"] for x in batch], dtype=torch.float32)
        out["valid_mask"] = torch.tensor([x["valid_mask"] for x in batch], dtype=torch.float32)
        out["sample_weight"] = torch.tensor([x.get("sample_weight", 1.0) for x in batch], dtype=torch.float32)
    return out


def prepare_records(
    df: pd.DataFrame,
    tokenizer: Any,
    max_length: int,
    with_targets: bool = True,
) -> list[dict[str, Any]]:
    formatted_list: list[dict[str, Any]] = []
    texts: list[str] = []
    for vertical, payload_json in zip(df["vertical"].tolist(), df["payload"].tolist()):
        fmt = format_dialogue_with_map(payload_json, vertical)
        formatted_list.append(fmt)
        texts.append(fmt["model_text"])

    encs = tokenizer(
        texts,
        return_offsets_mapping=True,
        truncation=True,
        max_length=max_length,
    )

    records: list[dict[str, Any]] = []
    unaligned_count = 0
    for idx in range(len(df)):
        row = df.iloc[idx]
        fmt = formatted_list[idx]
        input_ids = encs["input_ids"][idx]
        offsets = encs["offset_mapping"][idx]
        msg_ids = precompute_token_msg_ids(fmt, offsets)

        rec: dict[str, Any] = {
            "idx": idx,
            "chat_id": row["chat_id"],
            "vertical": row["vertical"],
            "input_ids": input_ids,
            "offsets": offsets,
            "formatted": fmt,
            "token_msg_ids": msg_ids,
        }
        if "fold" in df.columns:
            rec["fold"] = int(row["fold"])

        if with_targets:
            target = row["target"]
            rec["target"] = target
            if target == NONE_LABEL:
                rec["start_pos"] = 0
                rec["end_pos"] = 0
                rec["has_price"] = 0.0
                rec["valid_mask"] = 1.0
            else:
                span = align_target_to_tokens(fmt, target, offsets)
                if span is None:
                    unaligned_count += 1
                    rec["start_pos"] = -100
                    rec["end_pos"] = -100
                    rec["has_price"] = 1.0
                    rec["valid_mask"] = 0.0
                else:
                    rec["start_pos"] = span[0]
                    rec["end_pos"] = span[1]
                    rec["has_price"] = 1.0
                    rec["valid_mask"] = 1.0

        records.append(rec)

    if with_targets:
        print(f"Prepared {len(records)} records (unaligned/truncated positives masked: {unaligned_count})")
    return records


@torch.no_grad()
def predict_logits_for_records(
    model: ModernBertPriceExtractor,
    records: list[dict[str, Any]],
    pad_token_id: int,
    eval_batch_size: int,
    device: torch.device,
) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray]:
    """Run bf16 inference sorted by length and restore original record order."""
    model.eval()
    n = len(records)
    id_to_pos = {r["idx"]: i for i, r in enumerate(records)}
    lengths = [len(r["input_ids"]) for r in records]
    ds = DialogueDataset(records)
    sampler = BucketBatchSampler(lengths, batch_size=eval_batch_size, shuffle=False)
    loader = DataLoader(
        ds,
        batch_sampler=sampler,
        collate_fn=lambda b: collate_batch(b, pad_token_id),
    )

    start_list: list[np.ndarray | None] = [None] * n
    end_list: list[np.ndarray | None] = [None] * n
    cls_arr = np.zeros(n, dtype=np.float32)

    for batch in loader:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            s_log, e_log, c_log = model(input_ids, attention_mask)

        s_np = s_log.float().cpu().numpy()
        e_np = e_log.float().cpu().numpy()
        c_np = c_log.float().cpu().numpy()
        for b_i, rec_idx in enumerate(batch["indices"]):
            pos = id_to_pos[rec_idx]
            seq_l = len(records[pos]["input_ids"])
            start_list[pos] = s_np[b_i, :seq_l]
            end_list[pos] = e_np[b_i, :seq_l]
            cls_arr[pos] = float(c_np[b_i])

    return start_list, end_list, cls_arr  # type: ignore[return-value]


def decode_records_to_df(
    records: list[dict[str, Any]],
    start_list: list[np.ndarray],
    end_list: list[np.ndarray],
    cls_arr: np.ndarray,
    thresholds: dict[str, float] | None = None,
    max_span_tokens: int = 16,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for i, rec in enumerate(records):
        dec = decode_best_span(
            start_list[i],
            end_list[i],
            float(cls_arr[i]),
            rec["formatted"],
            rec["offsets"],
            rec["token_msg_ids"],
            max_span_tokens=max_span_tokens,
        )
        vert = rec["vertical"]
        tau = 0.0 if thresholds is None else float(thresholds.get(vert, 0.0))
        pred_price = dec["pred_span"] if (dec["pred_span"] != NONE_LABEL and dec["score"] > tau) else NONE_LABEL
        row: dict[str, Any] = {
            "chat_id": rec["chat_id"],
            "vertical": vert,
            "pred_span": dec["pred_span"],
            "target_price": pred_price,
            "qa_margin": dec["qa_margin"],
            "cls_logit": dec["cls_logit"],
            "score": dec["score"],
            "p_has_price": dec["p_has_price"],
        }
        if "target" in rec:
            row["target"] = rec["target"]
        if "fold" in rec:
            row["fold"] = rec["fold"]
        rows.append(row)
    return pd.DataFrame(rows)


def apply_thresholds(df_preds: pd.DataFrame, thresholds: dict[str, float]) -> pd.DataFrame:
    out = df_preds.copy()
    new_preds: list[str] = []
    for vert, span, score in zip(out["vertical"].tolist(), out["pred_span"].tolist(), out["score"].tolist()):
        tau = float(thresholds.get(vert, 0.0))
        if span != NONE_LABEL and float(score) > tau:
            new_preds.append(span)
        else:
            new_preds.append(NONE_LABEL)
    out["target_price"] = new_preds
    return out


def tune_thresholds_for_subset(df_sub: pd.DataFrame) -> dict[str, float]:
    """Tune per-vertical score thresholds maximizing Exact-Match F1 on OOF predictions."""
    thresholds: dict[str, float] = {}
    for vert in VERTICALS:
        v_df = df_sub[df_sub["vertical"] == vert]
        y_true = v_df["target"].tolist()
        spans = v_df["pred_span"].tolist()
        scores = v_df["score"].astype(float).tolist()

        valid_scores = sorted({sc for sp, sc in zip(spans, scores) if sp != NONE_LABEL})
        if not valid_scores:
            thresholds[vert] = 0.0
            continue

        candidates = [valid_scores[0] - 1.0]
        for a, b in zip(valid_scores[:-1], valid_scores[1:]):
            candidates.append(0.5 * (a + b))
        candidates.append(valid_scores[-1] + 1.0)
        candidates.append(0.0)

        best_tau = 0.0
        best_f1 = -1.0
        for tau in candidates:
            y_pred = [sp if (sp != NONE_LABEL and sc > tau) else NONE_LABEL for sp, sc in zip(spans, scores)]
            f1 = float(compute_vertical_f1(y_true, y_pred)["f1"])
            if f1 > best_f1 + 1e-12 or (abs(f1 - best_f1) <= 1e-12 and abs(tau) < abs(best_tau)):
                best_f1 = f1
                best_tau = float(tau)
        thresholds[vert] = best_tau
    return thresholds


def compute_nested_oof_metrics(oof_df: pd.DataFrame) -> dict[str, Any]:
    nested_parts: list[pd.DataFrame] = []
    for k in sorted(oof_df["fold"].unique()):
        train_part = oof_df[oof_df["fold"] != k]
        val_part = oof_df[oof_df["fold"] == k]
        taus = tune_thresholds_for_subset(train_part)
        nested_parts.append(apply_thresholds(val_part, taus))
    nested_df = pd.concat(nested_parts, ignore_index=True)
    return compute_macro_f1(
        oof_df[["chat_id", "vertical", "target"]],
        nested_df[["chat_id", "target_price"]],
    )


def format_metrics_line(metrics: dict[str, Any]) -> str:
    pv = metrics["per_vertical"]
    parts = [f"{v}={pv[v]['f1']:.4f} (C={pv[v]['C']}/P={pv[v]['P']}/T={pv[v]['T']})" for v in VERTICALS]
    return f"Macro-F1={metrics['macro_f1']:.4f} | " + " | ".join(parts)


def train_single_fold(
    fold: int,
    all_records: list[dict[str, Any]],
    args: argparse.Namespace,
    tokenizer: Any,
    device: torch.device,
) -> pd.DataFrame:
    print(f"\n========== Training Fold {fold} ==========")
    set_seed(args.seed + fold)

    train_recs = [dict(r) for r in all_records if r["fold"] != fold]
    val_recs = [r for r in all_records if r["fold"] == fold]

    # Compute vertical weights equally for BOTH price and NONE per vertical
    n_tr = len(train_recs)
    v_counts = {v: sum(1 for r in train_recs if r["vertical"] == v) for v in VERTICALS}
    v_weights = {v: n_tr / (4.0 * max(1, v_counts[v])) for v in VERTICALS}
    for r in train_recs:
        r["sample_weight"] = v_weights[r["vertical"]]
    print("Fold train vertical counts & weights:", {v: (v_counts[v], round(v_weights[v], 3)) for v in VERTICALS})

    train_lengths = [len(r["input_ids"]) for r in train_recs]
    train_ds = DialogueDataset(train_recs)
    sampler = BucketBatchSampler(train_lengths, batch_size=args.batch_size, shuffle=True, seed=args.seed + fold)
    train_loader = DataLoader(
        train_ds,
        batch_sampler=sampler,
        collate_fn=lambda b: collate_batch(b, tokenizer.pad_token_id),
    )

    model = ModernBertPriceExtractor(args.model_name).to(device)
    no_decay = ("bias", "LayerNorm.weight", "norm.weight")
    grouped_params = [
        {
            "params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
            "weight_decay": 0.01,
        },
        {
            "params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
            "weight_decay": 0.0,
        },
    ]
    optimizer = torch.optim.AdamW(grouped_params, lr=args.lr)
    steps_per_epoch = math.ceil(len(train_loader) / args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, int(0.1 * total_steps)),
        num_training_steps=total_steps,
    )

    val_true_df = pd.DataFrame([{"chat_id": r["chat_id"], "vertical": r["vertical"], "target": r["target"]} for r in val_recs])
    best_macro = -1.0
    best_oof_df: pd.DataFrame | None = None
    ckpt_path = Path(args.output_dir) / f"best_fold_{fold}.pt"
    oof_path = Path(args.output_dir) / f"oof_fold_{fold}.csv"

    torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        sampler.set_epoch(epoch)
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        n_batches = len(train_loader)

        for step_idx, batch in enumerate(train_loader, start=1):
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            start_pos = batch["start_pos"].to(device, non_blocking=True)
            end_pos = batch["end_pos"].to(device, non_blocking=True)
            has_price = batch["has_price"].to(device, non_blocking=True)
            valid_mask = batch["valid_mask"].to(device, non_blocking=True)
            sample_weight = batch["sample_weight"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                s_log, e_log, c_log = model(input_ids, attention_mask)
                loss = compute_weighted_loss(
                    s_log, e_log, c_log, start_pos, end_pos, has_price, sample_weight, valid_mask
                )
            (loss / args.grad_accum).backward()
            running_loss += float(loss.item())

            if step_idx % args.grad_accum == 0 or step_idx == n_batches:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        s_val, e_val, c_val = predict_logits_for_records(
            model, val_recs, tokenizer.pad_token_id, args.eval_batch_size, device
        )
        oof_df = decode_records_to_df(val_recs, s_val, e_val, c_val, thresholds=None, max_span_tokens=args.max_span_tokens)
        metrics = compute_macro_f1(val_true_df, oof_df[["chat_id", "target_price"]])
        ep_time = time.time() - t0
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
        print(
            f"Fold {fold} Ep {epoch}/{args.epochs} ({ep_time:.1f}s, loss={running_loss/n_batches:.4f}, peak_VRAM={peak_gb:.2f}GB) -> "
            + format_metrics_line(metrics),
            flush=True,
        )

        if metrics["macro_f1"] > best_macro:
            best_macro = float(metrics["macro_f1"])
            best_oof_df = oof_df
            torch.save(
                {
                    "model_state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                    "model_name": args.model_name,
                    "max_length": args.max_length,
                    "max_span_tokens": args.max_span_tokens,
                    "fold": fold,
                    "best_epoch": epoch,
                    "best_macro_f1": best_macro,
                },
                ckpt_path,
            )
            oof_df.to_csv(oof_path, index=False, encoding="utf-8", lineterminator="\n")

    del model, optimizer, scheduler
    gc.collect()
    torch.cuda.empty_cache()
    assert best_oof_df is not None
    return best_oof_df


@torch.no_grad()
def evaluate_ensemble_on_df(
    df: pd.DataFrame,
    fold_ckpts: list[Path],
    args: argparse.Namespace,
    tokenizer: Any,
    device: torch.device,
    thresholds: dict[str, float] | None,
    with_targets: bool = True,
) -> pd.DataFrame:
    records = prepare_records(df, tokenizer, args.max_length, with_targets=with_targets)
    n = len(records)
    sum_start: list[np.ndarray] = [np.zeros(len(r["input_ids"]), dtype=np.float32) for r in records]
    sum_end: list[np.ndarray] = [np.zeros(len(r["input_ids"]), dtype=np.float32) for r in records]
    sum_cls = np.zeros(n, dtype=np.float32)

    for ckpt_path in fold_ckpts:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        model = ModernBertPriceExtractor(args.model_name, from_config_only=True)
        model.load_state_dict(ckpt["model_state_dict"])
        model = model.to(device=device, dtype=torch.bfloat16)
        s_list, e_list, c_arr = predict_logits_for_records(
            model, records, tokenizer.pad_token_id, args.eval_batch_size, device
        )
        for i in range(n):
            sum_start[i] += s_list[i]
            sum_end[i] += e_list[i]
        sum_cls += c_arr
        del model, ckpt
        gc.collect()
        torch.cuda.empty_cache()

    k = float(len(fold_ckpts))
    avg_start = [arr / k for arr in sum_start]
    avg_end = [arr / k for arr in sum_end]
    avg_cls = sum_cls / k
    return decode_records_to_df(
        records, avg_start, avg_end, avg_cls, thresholds=thresholds, max_span_tokens=args.max_span_tokens
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="deepvk/RuModernBERT-base")
    parser.add_argument("--data_dir", type=str, default=str(Path(__file__).resolve().parents[1] / "data"))
    parser.add_argument("--output_dir", type=str, default=str(Path(__file__).resolve().parents[1] / "models" / "rumodernbert_base_v1"))
    parser.add_argument("--preds_dir", type=str, default=str(Path(__file__).resolve().parents[1] / "preds"))
    parser.add_argument("--folds", type=str, default="0,1,2,3,4")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--eval_batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--max_length", type=int, default=1024)
    parser.add_argument("--max_span_tokens", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run_eval", action="store_true", help="Run OOF tuning and honest val.csv evaluation if all 5 folds exist")
    return parser.parse_args()


def main() -> None:
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    args = parse_args()
    out_dir = Path(args.output_dir)
    preds_dir = Path(args.preds_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    preds_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    raw_train = load_csv_strict(Path(args.data_dir) / "train.csv")
    dedup_df = deduplicate_train(raw_train)
    folded_df = create_stratified_group_folds(dedup_df, n_splits=5, seed=args.seed, verbose=True)

    fold_ids = [int(x.strip()) for x in args.folds.split(",") if x.strip() != ""]
    all_records = prepare_records(folded_df, tokenizer, args.max_length, with_targets=True)

    for fold in fold_ids:
        train_single_fold(fold, all_records, args, tokenizer, device)

    oof_files = [out_dir / f"oof_fold_{k}.csv" for k in range(5)]
    ckpt_files = [out_dir / f"best_fold_{k}.pt" for k in range(5)]
    if args.run_eval and all(p.is_file() for p in oof_files) and all(p.is_file() for p in ckpt_files):
        print("\n========== Full 5-Fold OOF & Honest Val Evaluation ==========")
        oof_df = pd.concat([load_csv_strict(p) for p in oof_files], ignore_index=True)
        for col in ("qa_margin", "cls_logit", "score", "p_has_price"):
            oof_df[col] = oof_df[col].astype(float)
        oof_df["fold"] = oof_df["fold"].astype(int)

        oof_default_metrics = compute_macro_f1(
            folded_df[["chat_id", "vertical", "target"]],
            oof_df[["chat_id", "target_price"]],
        )
        print("OOF (default tau=0.0):   ", format_metrics_line(oof_default_metrics))

        thresholds = tune_thresholds_for_subset(oof_df)
        print("Tuned OOF thresholds:    ", {k: round(v, 4) for k, v in thresholds.items()})
        oof_tuned_df = apply_thresholds(oof_df, thresholds)
        oof_tuned_metrics = compute_macro_f1(
            folded_df[["chat_id", "vertical", "target"]],
            oof_tuned_df[["chat_id", "target_price"]],
        )
        print("OOF (tuned thresholds):  ", format_metrics_line(oof_tuned_metrics))

        nested_metrics = compute_nested_oof_metrics(oof_df)
        print("Nested-OOF (unbiased):   ", format_metrics_line(nested_metrics))

        (out_dir / "thresholds.json").write_text(json.dumps(thresholds, indent=2), encoding="utf-8")
        oof_tuned_df.to_csv(
            preds_dir / "rumodernbert_base_v1_oof.csv",
            index=False,
            encoding="utf-8",
            lineterminator="\n",
        )

        # Honest evaluation on val.csv (0 peeking)
        val_df = load_csv_strict(Path(args.data_dir) / "val.csv")
        t_val = time.time()
        val_raw_preds = evaluate_ensemble_on_df(
            val_df, ckpt_files, args, tokenizer, device, thresholds=None, with_targets=True
        )
        val_elapsed = time.time() - t_val
        val_default_metrics = compute_macro_f1(
            val_df[["chat_id", "vertical", "target"]],
            val_raw_preds[["chat_id", "target_price"]],
        )
        print(f"VAL (default tau=0.0, {val_elapsed:.1f}s): ", format_metrics_line(val_default_metrics))

        val_tuned_preds = apply_thresholds(val_raw_preds, thresholds)
        val_tuned_metrics = compute_macro_f1(
            val_df[["chat_id", "vertical", "target"]],
            val_tuned_preds[["chat_id", "target_price"]],
        )
        print(f"VAL (OOF-tuned tau):     ", format_metrics_line(val_tuned_metrics))

        val_tuned_preds.to_csv(
            preds_dir / "rumodernbert_base_v1_val.csv",
            index=False,
            encoding="utf-8",
            lineterminator="\n",
        )


if __name__ == "__main__":
    main()
