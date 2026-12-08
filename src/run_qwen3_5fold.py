"""Resilient 5-fold QLoRA training + OOF/val/test runner for Qwen3-8B-unsloth-bnb-4bit.

Preserves existing Fold 0 adapter & OOF/val CSVs untouched, generates Fold 0 test CSV
with SHA256 input verification, and trains + evaluates Folds 1..4 with drop_lost_targets=True,
enable_thinking=False, eval_max_input_tokens=2048, and checkpoint cleanup.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import shutil
import time
from pathlib import Path

import bitsandbytes as bnb
import torch
from peft import set_peft_model_state_dict
from safetensors.torch import load_file
from torch.utils.data import DataLoader
from transformers import get_cosine_schedule_with_warmup

from src.data_utils import create_stratified_group_folds, deduplicate_train
from src.metrics import NONE_LABEL, VERTICALS, compute_macro_f1, load_csv_strict
from src.train import BucketBatchSampler, format_metrics_line, set_seed
from src.train_qwen_qlora import (
    SFTDataset,
    collate_sft_train,
    compute_sft_weighted_loss_sliced,
    load_qwen_qlora_model,
    prepare_sft_records,
    run_qwen_inference,
)

DEFAULT_ROOT = Path(__file__).resolve().parents[1]


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def cache_sidecar_path(pred_csv: Path) -> Path:
    return pred_csv.with_suffix(pred_csv.suffix + ".sha256.json")


def write_test_cache_metadata(pred_csv: Path, input_csv: Path, extra: dict | None = None) -> None:
    meta = {
        "input_file": str(input_csv.name),
        "input_sha256": sha256_file(input_csv),
        "pred_file": str(pred_csv.name),
        "pred_sha256": sha256_file(pred_csv),
    }
    if extra:
        meta.update(extra)
    with open(cache_sidecar_path(pred_csv), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)


def is_cached_test_valid(pred_csv: Path, input_csv: Path) -> bool:
    """Return True only if pred_csv and its SHA256 sidecar exist and match input_csv's SHA256."""
    sidecar = cache_sidecar_path(pred_csv)
    if not pred_csv.is_file() or not sidecar.is_file():
        return False
    try:
        with open(sidecar, "r", encoding="utf-8") as f:
            meta = json.load(f)
        return meta.get("input_sha256") == sha256_file(input_csv)
    except Exception:
        return False


def log_disk_free(path: Path) -> None:
    usage = shutil.disk_usage(path)
    print(f"Disk free at {path}: {usage.free / (1024 ** 3):.2f} GB", flush=True)


def cleanup_stale_ckpts(output_dir: Path) -> None:
    if not output_dir.exists():
        return
    for sub in sorted(output_dir.iterdir()):
        if not sub.is_dir():
            continue
        ckpt = sub / "ckpt_latest"
        has_adapter = (sub / "adapter_model.safetensors").is_file() and (sub / "adapter_config.json").is_file()
        if ckpt.is_dir() and has_adapter:
            shutil.rmtree(ckpt, ignore_errors=True)
            print(f"Cleaned stale checkpoint dir: {ckpt}", flush=True)


def cleanup_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_inference_to_csv(
    model,
    tokenizer,
    df,
    out_csv: Path,
    max_input_tokens: int,
    eval_batch_size: int,
    max_batch_tokens: int,
    max_new_tokens: int,
    device: torch.device,
    disable_thinking: bool,
    with_targets: bool,
    label: str,
) -> None:
    recs = prepare_sft_records(
        df,
        tokenizer,
        max_input_tokens=max_input_tokens,
        with_targets=False,
        disable_thinking=disable_thinking,
    )
    preds_df, elapsed = run_qwen_inference(
        model,
        recs,
        tokenizer,
        eval_batch_size=eval_batch_size,
        max_batch_tokens=max_batch_tokens,
        max_new_tokens=max_new_tokens,
        device=device,
    )
    if with_targets:
        metrics = compute_macro_f1(df[["chat_id", "vertical", "target"]], preds_df[["chat_id", "target_price"]])
        print(f"{label} ({elapsed:.2f}s for {len(df)} rows) -> {format_metrics_line(metrics)}", flush=True)
    else:
        n_pos = int((preds_df["target_price"] != NONE_LABEL).sum())
        n_serv = int(((preds_df["vertical"] == "Services") & (preds_df["target_price"] != NONE_LABEL)).sum())
        print(
            f"{label} ({elapsed:.2f}s for {len(df)} rows) -> pred_non_none={n_pos}, Services_non_none={n_serv}",
            flush=True,
        )
    preds_df.to_csv(out_csv, index=False, encoding="utf-8", lineterminator="\n")
    print(f"Saved {out_csv} ({len(preds_df)} rows)", flush=True)


def process_fold_0(args: argparse.Namespace, test_df, test_csv_path: Path, device: torch.device) -> None:
    out_dir = Path(args.output_dir) / "fold_0"
    preds_dir = Path(args.preds_dir)
    test_out = preds_dir / "qwen3_8b_qlora_v1_fold0_test.csv"
    oof_out = preds_dir / "qwen3_8b_qlora_v1_fold0_oof.csv"
    val_out = preds_dir / "qwen3_8b_qlora_v1_fold0_val.csv"

    if not (out_dir / "adapter_model.safetensors").is_file():
        raise FileNotFoundError(f"Expected existing Qwen3 Fold 0 adapter at {out_dir}")
    if not (oof_out.is_file() and val_out.is_file()):
        raise FileNotFoundError(f"Expected existing Qwen3 Fold 0 OOF/val CSVs in {preds_dir}")

    if is_cached_test_valid(test_out, test_csv_path):
        print(f"Fold 0 test cache valid (SHA256 match): {test_out}", flush=True)
        return

    print("\n========== Qwen3-8B Fold 0: generating test predictions from existing adapter ==========", flush=True)
    model, tokenizer = load_qwen_qlora_model(args.model_name, adapter_dir=out_dir)
    try:
        run_inference_to_csv(
            model=model,
            tokenizer=tokenizer,
            df=test_df,
            out_csv=test_out,
            max_input_tokens=args.eval_max_input_tokens,
            eval_batch_size=args.eval_batch_size,
            max_batch_tokens=args.max_batch_tokens,
            max_new_tokens=args.max_new_tokens,
            device=device,
            disable_thinking=args.disable_thinking,
            with_targets=False,
            label="TEST (fold_0 Qwen3-8B QLoRA)",
        )
        write_test_cache_metadata(test_out, test_csv_path, {"fold": 0, "model": "qwen3_8b_qlora_v1"})
    finally:
        del model, tokenizer
        cleanup_cuda()
    log_disk_free(Path(args.output_dir))


def train_and_eval_fold(
    fold: int,
    args: argparse.Namespace,
    folded_df,
    val_df,
    test_df,
    test_csv_path: Path,
    device: torch.device,
) -> None:
    out_dir = Path(args.output_dir) / f"fold_{fold}"
    preds_dir = Path(args.preds_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    preds_dir.mkdir(parents=True, exist_ok=True)

    pred_tag = f"qwen3_8b_qlora_v1_fold{fold}"
    oof_out = preds_dir / f"{pred_tag}_oof.csv"
    val_out = preds_dir / f"{pred_tag}_val.csv"
    test_out = preds_dir / f"{pred_tag}_test.csv"

    adapter_ready = (out_dir / "adapter_model.safetensors").is_file() and (out_dir / "adapter_config.json").is_file()
    test_valid = is_cached_test_valid(test_out, test_csv_path)
    if adapter_ready and oof_out.is_file() and val_out.is_file() and test_valid:
        print(f"Fold {fold} completely finished (SHA256 verified). Skipping.", flush=True)
        return

    print(f"\n==================== Qwen3-8B Fold {fold} ====================", flush=True)
    log_disk_free(Path(args.output_dir))

    train_df = folded_df[folded_df["fold"] != fold].reset_index(drop=True)
    oof_df_true = folded_df[folded_df["fold"] == fold].reset_index(drop=True)

    model = None
    tokenizer = None

    try:
        if not adapter_ready:
            set_seed(args.seed + fold)
            model, tokenizer = load_qwen_qlora_model(
                args.model_name,
                lora_r=args.lora_r,
                lora_alpha=args.lora_alpha,
                lora_dropout=args.lora_dropout,
            )

            train_recs = prepare_sft_records(
                train_df,
                tokenizer,
                max_input_tokens=args.max_input_tokens,
                with_targets=True,
                disable_thinking=args.disable_thinking,
                drop_lost_targets=True,
            )
            n_tr = len(train_recs)
            v_counts = {v: sum(1 for r in train_recs if r["vertical"] == v) for v in VERTICALS}
            v_weights = {v: n_tr / (4.0 * max(1, v_counts[v])) for v in VERTICALS}
            for r in train_recs:
                r["sample_weight"] = v_weights[r["vertical"]]
            print(
                f"Fold {fold} train={n_tr}, vertical weights: "
                + str({v: round(v_weights[v], 3) for v in VERTICALS}),
                flush=True,
            )

            train_lengths = [len(r["input_ids"]) for r in train_recs]
            train_ds = SFTDataset(train_recs)
            sampler = BucketBatchSampler(
                train_lengths,
                batch_size=args.batch_size,
                shuffle=True,
                seed=args.seed + fold,
            )
            train_loader = DataLoader(
                train_ds,
                batch_sampler=sampler,
                collate_fn=lambda b: collate_sft_train(b, tokenizer.pad_token_id),
            )

            optimizer = bnb.optim.PagedAdamW8bit(model.parameters(), lr=args.lr, weight_decay=0.01)
            steps_per_epoch = math.ceil(len(train_loader) / args.grad_accum)
            total_steps = steps_per_epoch * args.epochs
            scheduler = get_cosine_schedule_with_warmup(
                optimizer,
                num_warmup_steps=max(1, int(0.05 * total_steps)),
                num_training_steps=total_steps,
            )

            ckpt_dir = out_dir / "ckpt_latest"
            resume_epoch = 1
            resume_step = 0
            resume_running_loss = 0.0
            if (
                args.resume
                and (ckpt_dir / "trainer_state.pt").is_file()
                and (ckpt_dir / "adapter_model.safetensors").is_file()
            ):
                st = torch.load(ckpt_dir / "trainer_state.pt", map_location="cpu", weights_only=False)
                raw_sd = load_file(str(ckpt_dir / "adapter_model.safetensors"), device="cpu")
                adapter_sd = {k: v.clone() for k, v in raw_sd.items()}
                del raw_sd
                set_peft_model_state_dict(model, adapter_sd)
                del adapter_sd
                optimizer.load_state_dict(st["optimizer"])
                scheduler.load_state_dict(st["scheduler"])
                resume_epoch = int(st["epoch"])
                resume_step = int(st["step_idx"])
                resume_running_loss = float(st["running_loss"])
                del st
                gc.collect()
                print(f"Resumed Fold {fold} from epoch={resume_epoch}, step={resume_step}", flush=True)

            base = model.get_base_model()
            backbone = base.model
            lm_head = base.lm_head
            torch.cuda.reset_peak_memory_stats(device)

            for epoch in range(resume_epoch, args.epochs + 1):
                t_ep = time.time()
                model.train()
                model.config.use_cache = False
                sampler.set_epoch(epoch)
                optimizer.zero_grad(set_to_none=True)
                running_loss = resume_running_loss if epoch == resume_epoch and resume_step > 0 else 0.0
                n_batches = len(train_loader)

                for step_idx, batch in enumerate(train_loader, start=1):
                    if epoch == resume_epoch and step_idx <= resume_step:
                        continue

                    input_ids = batch["input_ids"].to(device, non_blocking=True)
                    attention_mask = batch["attention_mask"].to(device, non_blocking=True)
                    labels = batch["labels"].to(device, non_blocking=True)
                    sample_weight = batch["sample_weight"].to(device, non_blocking=True)

                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        loss = compute_sft_weighted_loss_sliced(
                            backbone, lm_head, input_ids, attention_mask, labels, sample_weight
                        )

                    (loss / args.grad_accum).backward()
                    running_loss += float(loss.item())

                    if step_idx % args.grad_accum == 0 or step_idx == n_batches:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        optimizer.step()
                        scheduler.step()
                        optimizer.zero_grad(set_to_none=True)

                    if step_idx % 200 == 0 or step_idx == n_batches:
                        peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
                        print(
                            f"  Fold {fold} Ep {epoch} step {step_idx}/{n_batches} "
                            f"({time.time() - t_ep:.1f}s) avg_loss={running_loss / step_idx:.4f} peak_VRAM={peak_gb:.2f}GB",
                            flush=True,
                        )

                    if args.save_every > 0 and step_idx % args.save_every == 0 and step_idx < n_batches:
                        ckpt_tmp = out_dir / "ckpt_tmp"
                        shutil.rmtree(ckpt_tmp, ignore_errors=True)
                        ckpt_tmp.mkdir(parents=True, exist_ok=True)
                        model.save_pretrained(str(ckpt_tmp))
                        torch.save(
                            {
                                "epoch": epoch,
                                "step_idx": step_idx,
                                "running_loss": running_loss,
                                "optimizer": optimizer.state_dict(),
                                "scheduler": scheduler.state_dict(),
                            },
                            ckpt_tmp / "trainer_state.pt",
                        )
                        shutil.rmtree(ckpt_dir, ignore_errors=True)
                        if ckpt_dir.exists():
                            ckpt_dir.rename(out_dir / f"ckpt_old_{step_idx}")
                        ckpt_tmp.rename(ckpt_dir)
                        print(f"  Saved resume checkpoint at step {step_idx}", flush=True)

                print(f"Fold {fold} Ep {epoch}/{args.epochs} training finished in {time.time() - t_ep:.1f}s", flush=True)

            model.save_pretrained(str(out_dir))
            tokenizer.save_pretrained(str(out_dir))
            print(f"Saved Fold {fold} adapter to {out_dir}", flush=True)

            model.zero_grad(set_to_none=True)
            del optimizer, scheduler, train_loader, train_ds, train_recs, sampler, base, backbone, lm_head
            cleanup_cuda()
            if ckpt_dir.is_dir():
                shutil.rmtree(ckpt_dir, ignore_errors=True)
                print(f"Removed intermediate checkpoint dir: {ckpt_dir}", flush=True)
        else:
            ckpt_dir = out_dir / "ckpt_latest"
            if ckpt_dir.is_dir():
                shutil.rmtree(ckpt_dir, ignore_errors=True)
            model, tokenizer = load_qwen_qlora_model(args.model_name, adapter_dir=out_dir)

        if not oof_out.is_file():
            run_inference_to_csv(
                model=model,
                tokenizer=tokenizer,
                df=oof_df_true,
                out_csv=oof_out,
                max_input_tokens=args.eval_max_input_tokens,
                eval_batch_size=args.eval_batch_size,
                max_batch_tokens=args.max_batch_tokens,
                max_new_tokens=args.max_new_tokens,
                device=device,
                disable_thinking=args.disable_thinking,
                with_targets=True,
                label=f"OOF (fold_{fold} Qwen3-8B QLoRA)",
            )

        if not val_out.is_file():
            run_inference_to_csv(
                model=model,
                tokenizer=tokenizer,
                df=val_df,
                out_csv=val_out,
                max_input_tokens=args.eval_max_input_tokens,
                eval_batch_size=args.eval_batch_size,
                max_batch_tokens=args.max_batch_tokens,
                max_new_tokens=args.max_new_tokens,
                device=device,
                disable_thinking=args.disable_thinking,
                with_targets=True,
                label=f"VAL (fold_{fold} Qwen3-8B QLoRA)",
            )

        if not test_valid:
            run_inference_to_csv(
                model=model,
                tokenizer=tokenizer,
                df=test_df,
                out_csv=test_out,
                max_input_tokens=args.eval_max_input_tokens,
                eval_batch_size=args.eval_batch_size,
                max_batch_tokens=args.max_batch_tokens,
                max_new_tokens=args.max_new_tokens,
                device=device,
                disable_thinking=args.disable_thinking,
                with_targets=False,
                label=f"TEST (fold_{fold} Qwen3-8B QLoRA)",
            )
            write_test_cache_metadata(test_out, test_csv_path, {"fold": fold, "model": "qwen3_8b_qlora_v1"})
    finally:
        del model, tokenizer
        cleanup_cuda()
    log_disk_free(Path(args.output_dir))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default=str(DEFAULT_ROOT))
    parser.add_argument("--model_name", type=str, default="")
    parser.add_argument("--data_dir", type=str, default="")
    parser.add_argument("--output_dir", type=str, default="")
    parser.add_argument("--preds_dir", type=str, default="")
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--grad_accum", type=int, default=8)
    parser.add_argument("--eval_batch_size", type=int, default=16)
    parser.add_argument("--max_batch_tokens", type=int, default=4096)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max_input_tokens", type=int, default=1024)
    parser.add_argument("--eval_max_input_tokens", type=int, default=2048)
    parser.add_argument("--max_new_tokens", type=int, default=16)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save_every", type=int, default=400)
    parser.add_argument("--disable_thinking", action="store_true", default=True)
    parser.add_argument("--resume", action="store_true", default=True)
    args = parser.parse_args()
    root = Path(args.root).resolve()
    if not args.model_name:
        args.model_name = str(root / "models" / "base_qwen3_8b_4bit")
    if not args.data_dir:
        args.data_dir = str(root / "data")
    if not args.output_dir:
        args.output_dir = str(root / "models" / "qwen3_8b_qlora_v1")
    if not args.preds_dir:
        args.preds_dir = str(root / "preds")
    return args


def main() -> None:
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")
    args = parse_args()
    output_dir = Path(args.output_dir)
    cleanup_stale_ckpts(output_dir)
    log_disk_free(output_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = Path(args.data_dir)
    test_csv_path = data_dir / "test.csv"

    raw_train = load_csv_strict(data_dir / "train.csv")
    dedup_df = deduplicate_train(raw_train)
    folded_df = create_stratified_group_folds(dedup_df, n_splits=5, seed=args.seed, verbose=True)
    val_df = load_csv_strict(data_dir / "val.csv")
    test_df = load_csv_strict(test_csv_path)

    t_all = time.time()
    for fold in args.folds:
        if fold == 0:
            process_fold_0(args, test_df=test_df, test_csv_path=test_csv_path, device=device)
        else:
            train_and_eval_fold(
                fold=fold,
                args=args,
                folded_df=folded_df,
                val_df=val_df,
                test_df=test_df,
                test_csv_path=test_csv_path,
                device=device,
            )

    print(f"\nALL QWEN3-8B FOLDS FINISHED in {(time.time() - t_all) / 3600:.2f} hours.", flush=True)


if __name__ == "__main__":
    main()
