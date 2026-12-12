"""10-step worst-case VRAM micro-benchmark for Qwen3-8B-unsloth-bnb-4bit QLoRA."""

from __future__ import annotations

import gc
import time
from pathlib import Path

import bitsandbytes as bnb
import torch
from torch.utils.data import DataLoader

from src.data_utils import create_stratified_group_folds, deduplicate_train
from src.metrics import VERTICALS, load_csv_strict
from src.train_qwen_qlora import (
    SFTDataset,
    collate_sft_train,
    compute_sft_weighted_loss_sliced,
    load_qwen_qlora_model,
    prepare_sft_records,
    run_qwen_inference,
)


def bench_train_bsz(model_dir: str, train_recs: list[dict], batch_size: int, n_steps: int = 10) -> tuple[float, float]:
    """Run n_steps on the LONGEST training records to capture worst-case VRAM."""
    device = torch.device("cuda")
    model, tok = load_qwen_qlora_model(model_dir, lora_r=16, lora_alpha=32, lora_dropout=0.05)
    try:
        longest_recs = sorted(train_recs, key=lambda r: -len(r["input_ids"]))[: batch_size * n_steps]
        ds = SFTDataset(longest_recs)
        loader = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=lambda b: collate_sft_train(b, tok.pad_token_id),
        )
        optimizer = bnb.optim.PagedAdamW8bit(model.parameters(), lr=2e-4, weight_decay=0.01)
        base = model.get_base_model()
        backbone = base.model
        lm_head = base.lm_head

        model.train()
        model.config.use_cache = False
        torch.cuda.reset_peak_memory_stats(device)
        t0 = time.time()
        for step_idx, batch in enumerate(loader, start=1):
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            sample_weight = batch["sample_weight"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = compute_sft_weighted_loss_sliced(backbone, lm_head, input_ids, attention_mask, labels, sample_weight)
            (loss / 4.0).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if step_idx >= n_steps:
                break
        elapsed = time.time() - t0
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
        print(f"[Train Bench bsz={batch_size}] {n_steps} longest steps: {elapsed:.2f}s ({elapsed/n_steps:.2f}s/step), peak_VRAM={peak_gb:.2f} GB", flush=True)
        return peak_gb, elapsed / n_steps
    finally:
        del model, tok
        gc.collect()
        torch.cuda.empty_cache()


def bench_eval_ctx2048(model_dir: str, oof_recs_2048: list[dict], max_batch_tokens: int) -> tuple[float, float]:
    device = torch.device("cuda")
    model, tok = load_qwen_qlora_model(model_dir, lora_r=16, lora_alpha=32, lora_dropout=0.05)
    try:
        longest_eval = sorted(oof_recs_2048, key=lambda r: -len(r["prompt_ids"]))[:16]
        _, elapsed = run_qwen_inference(
            model,
            longest_eval,
            tok,
            eval_batch_size=16,
            max_batch_tokens=max_batch_tokens,
            max_new_tokens=16,
            device=device,
        )
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
        print(f"[Eval Bench ctx=2048 max_tokens={max_batch_tokens}] 16 longest rows: {elapsed:.2f}s, peak_VRAM={peak_gb:.2f} GB", flush=True)
        return peak_gb, elapsed
    finally:
        del model, tok
        gc.collect()
        torch.cuda.empty_cache()


def main() -> None:
    from transformers import AutoTokenizer

    model_dir = str(Path(__file__).resolve().parents[1] / "models" / "base_qwen3_8b_4bit")
    data_dir = Path(__file__).resolve().parents[1] / "data"

    tok = AutoTokenizer.from_pretrained(model_dir)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    raw_train = load_csv_strict(data_dir / "train.csv")
    folded_df = create_stratified_group_folds(deduplicate_train(raw_train), n_splits=5, seed=42, verbose=False)
    train_df = folded_df[folded_df["fold"] != 0].reset_index(drop=True)
    oof_df = folded_df[folded_df["fold"] == 0].reset_index(drop=True)

    train_recs = prepare_sft_records(
        train_df, tok, max_input_tokens=1024, with_targets=True, disable_thinking=True
    )
    for r in train_recs:
        r["sample_weight"] = 1.0
    oof_recs = prepare_sft_records(
        oof_df, tok, max_input_tokens=2048, with_targets=False, disable_thinking=True
    )

    for bsz in (8, 4):
        try:
            pk, sec = bench_train_bsz(model_dir, train_recs, batch_size=bsz, n_steps=10)
            if pk < 13.5:
                print(f"SAFE TRAIN CONFIG FOUND: batch_size={bsz}, grad_accum={32 // bsz} (peak_VRAM={pk:.2f} GB < 13.5 GB)", flush=True)
                break
        except RuntimeError as e:
            print(f"bsz={bsz} failed: {e}", flush=True)
            gc.collect()
            torch.cuda.empty_cache()

    for mbt in (4096, 3072):
        try:
            pk, _ = bench_eval_ctx2048(model_dir, oof_recs, max_batch_tokens=mbt)
            if pk < 13.0:
                print(f"SAFE EVAL CONFIG FOUND: max_batch_tokens={mbt} (peak_VRAM={pk:.2f} GB < 13.0 GB)", flush=True)
                break
        except RuntimeError as e:
            print(f"eval max_batch_tokens={mbt} failed: {e}", flush=True)
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
