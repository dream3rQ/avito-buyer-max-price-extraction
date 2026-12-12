"""QLoRA SFT training and fast batched inference for Qwen2.5-7B-Instruct-bnb-4bit."""

from __future__ import annotations

import argparse
import gc
import math
import os
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any

import bitsandbytes as bnb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model, set_peft_model_state_dict
from safetensors.torch import load_file
from torch.utils.data import DataLoader, Dataset, Sampler
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    get_cosine_schedule_with_warmup,
)

from src.data_utils import create_stratified_group_folds, deduplicate_train
from src.llm_utils import (
    build_chat_messages,
    decode_escaped_for_llm,
    format_dialogue_for_llm,
    postprocess_llm_output,
    truncate_text_head_tail,
)
from src.metrics import NONE_LABEL, VERTICALS, compute_macro_f1, load_csv_strict
from src.train import BucketBatchSampler, format_metrics_line, set_seed


class SFTDataset(Dataset):
    def __init__(self, records: list[dict[str, Any]]) -> None:
        self.records = records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.records[idx]


class TokenBudgetBatchSampler(Sampler[list[int]]):
    """Sort indices by length and pack batches under max_batch_size and max_batch_tokens."""

    def __init__(self, lengths: list[int], max_batch_size: int = 16, max_batch_tokens: int = 4096) -> None:
        self.batches: list[list[int]] = []
        order = sorted(range(len(lengths)), key=lambda i: lengths[i])
        cur: list[int] = []
        for idx in order:
            padded_len = ((lengths[idx] + 7) // 8) * 8
            next_cost = (len(cur) + 1) * padded_len
            if cur and (len(cur) >= max_batch_size or next_cost > max_batch_tokens):
                self.batches.append(cur)
                cur = [idx]
            else:
                cur.append(idx)
        if cur:
            self.batches.append(cur)

    def __iter__(self):
        return iter(self.batches)

    def __len__(self) -> int:
        return len(self.batches)


def collate_sft_train(batch: list[dict[str, Any]], pad_token_id: int) -> dict[str, torch.Tensor]:
    max_len = max(len(x["input_ids"]) for x in batch)
    max_len = ((max_len + 7) // 8) * 8
    bsz = len(batch)

    input_ids = torch.full((bsz, max_len), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
    labels = torch.full((bsz, max_len), -100, dtype=torch.long)

    for i, item in enumerate(batch):
        ids = item["input_ids"]
        lbls = item["labels"]
        l = len(ids)
        input_ids[i, :l] = torch.tensor(ids, dtype=torch.long)
        attention_mask[i, :l] = 1
        labels[i, :l] = torch.tensor(lbls, dtype=torch.long)

    weights = torch.tensor([float(x.get("sample_weight", 1.0)) for x in batch], dtype=torch.float32)
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "sample_weight": weights,
    }


def collate_sft_gen(batch: list[dict[str, Any]], pad_token_id: int) -> dict[str, Any]:
    max_len = max(len(x["prompt_ids"]) for x in batch)
    max_len = ((max_len + 7) // 8) * 8
    bsz = len(batch)

    input_ids = torch.full((bsz, max_len), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)

    for i, item in enumerate(batch):
        ids = item["prompt_ids"]
        l = len(ids)
        input_ids[i, max_len - l :] = torch.tensor(ids, dtype=torch.long)
        attention_mask[i, max_len - l :] = 1

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "indices": [x["idx"] for x in batch],
    }


def _is_target_visible_after_truncation(target: str, dialogue_text: str) -> bool:
    if target == NONE_LABEL:
        return True
    dec_target = decode_escaped_for_llm(target)
    norm_dlg = " ".join(dialogue_text.split())
    norm_tgt = " ".join(target.split())
    norm_dec = " ".join(dec_target.split())
    return (
        (target in dialogue_text)
        or (dec_target in dialogue_text)
        or (norm_tgt in norm_dlg)
        or (norm_dec in norm_dlg)
        or (norm_tgt.lower() in norm_dlg.lower())
    )


def prepare_sft_records(
    df: pd.DataFrame,
    tokenizer: Any,
    max_input_tokens: int = 1280,
    with_targets: bool = True,
    disable_thinking: bool = False,
    drop_lost_targets: bool = False,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    truncated_count = 0
    lost_target_count = 0
    dropped_count = 0
    for idx in range(len(df)):
        row = df.iloc[idx]
        dialogue_text, n_buyer = format_dialogue_for_llm(row["payload"], row["vertical"])
        raw_ids_len = len(tokenizer.encode(dialogue_text, add_special_tokens=False))
        was_truncated = raw_ids_len > max_input_tokens
        if was_truncated:
            truncated_count += 1
            dialogue_text = truncate_text_head_tail(
                dialogue_text, tokenizer, max_tokens=max_input_tokens, head_tokens=320
            )
            if with_targets and not _is_target_visible_after_truncation(str(row["target"]), dialogue_text):
                lost_target_count += 1
                if drop_lost_targets:
                    dropped_count += 1
                    continue

        msgs = build_chat_messages(dialogue_text)
        template_kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
        if disable_thinking:
            template_kwargs["enable_thinking"] = False
        prompt_text = tokenizer.apply_chat_template(msgs, **template_kwargs)
        prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)

        rec: dict[str, Any] = {
            "idx": idx,
            "chat_id": row["chat_id"],
            "vertical": row["vertical"],
            "payload": row["payload"],
            "n_buyer": n_buyer,
            "prompt_ids": prompt_ids,
        }
        if "fold" in df.columns:
            rec["fold"] = int(row["fold"])

        if with_targets:
            target = row["target"]
            rec["target"] = target
            resp_ids = tokenizer.encode(target, add_special_tokens=False) + [tokenizer.eos_token_id]
            rec["input_ids"] = prompt_ids + resp_ids
            rec["labels"] = ([-100] * len(prompt_ids)) + resp_ids

        records.append(rec)

    print(
        f"Prepared {len(records)} Qwen records (head+tail truncated: {truncated_count}/{len(df)}, "
        f"lost_targets_on_trunc: {lost_target_count}, dropped: {dropped_count})",
        flush=True,
    )
    return records


def compute_sft_weighted_loss_sliced(
    backbone: nn.Module,
    lm_head: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    labels: torch.Tensor,
    sample_weights: torch.Tensor,
) -> torch.Tensor:
    """Compute vertical-weighted CE loss running lm_head ONLY on valid completion tokens (labels != -100)."""
    hidden = backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state
    shift_h = hidden[:, :-1, :]
    shift_labels = labels[:, 1:]
    valid_mask = shift_labels != -100

    if not valid_mask.any():
        return hidden.sum() * 0.0

    valid_logits = lm_head(shift_h[valid_mask]).float()
    token_losses = F.cross_entropy(valid_logits, shift_labels[valid_mask], reduction="none")

    bsz = input_ids.shape[0]
    row_ids = torch.arange(bsz, device=input_ids.device).unsqueeze(1).expand_as(shift_labels)[valid_mask]
    per_sample_sum = torch.zeros(bsz, dtype=torch.float32, device=input_ids.device).scatter_add_(
        0, row_ids, token_losses
    )
    valid_counts = valid_mask.sum(dim=1).clamp(min=1).float()
    per_sample_loss = per_sample_sum / valid_counts

    w = sample_weights.to(per_sample_loss.device).float()
    return (per_sample_loss * w).sum() / w.sum().clamp(min=1e-6)


def get_none_first_token_ids(tokenizer: Any) -> list[int]:
    cands = set()
    for text in ("NONE", "none", "None"):
        ids = tokenizer.encode(text, add_special_tokens=False)
        if ids:
            cands.add(int(ids[0]))
    return sorted(cands)


@torch.no_grad()
def run_qwen_inference(
    model: Any,
    records: list[dict[str, Any]],
    tokenizer: Any,
    eval_batch_size: int = 16,
    max_batch_tokens: int = 4096,
    max_new_tokens: int = 16,
    device: torch.device | None = None,
) -> tuple[pd.DataFrame, float]:
    if device is None:
        device = next(model.parameters()).device

    t0 = time.time()
    torch.cuda.reset_peak_memory_stats(device)
    was_gc = getattr(model, "is_gradient_checkpointing", False)
    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    if hasattr(model, "config"):
        model.config.use_cache = True
    model.eval()

    base = model.get_base_model()
    backbone = base.model
    lm_head = base.lm_head
    eos_id = int(tokenizer.eos_token_id)

    n = len(records)
    id_to_pos = {r["idx"]: i for i, r in enumerate(records)}
    lengths = [len(r["prompt_ids"]) for r in records]
    ds = SFTDataset(records)
    sampler = TokenBudgetBatchSampler(
        lengths, max_batch_size=eval_batch_size, max_batch_tokens=max_batch_tokens
    )
    loader = DataLoader(
        ds,
        batch_sampler=sampler,
        collate_fn=lambda b: collate_sft_gen(b, tokenizer.pad_token_id),
    )

    none_tok_ids = get_none_first_token_ids(tokenizer)
    raw_preds: list[str] = [""] * n
    p_has_price = np.zeros(n, dtype=np.float32)

    for batch_idx, batch in enumerate(loader, start=1):
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        bsz = input_ids.shape[0]

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=True)
            pkv = out.past_key_values
            step0_logits = lm_head(out.last_hidden_state[:, -1, :])

        step0_probs = torch.softmax(step0_logits.float(), dim=-1)
        p_none_batch = step0_probs[:, none_tok_ids].sum(dim=-1).clamp(1e-6, 1.0 - 1e-6).cpu().numpy()

        nxt = step0_logits.argmax(dim=-1)
        finished = nxt == eos_id
        gen_cols: list[torch.Tensor] = [nxt.cpu()]

        for _ in range(max_new_tokens - 1):
            if finished.all():
                break
            attention_mask = torch.cat(
                [attention_mask, torch.ones((bsz, 1), dtype=torch.long, device=device)],
                dim=1,
            )
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = backbone(
                    input_ids=nxt.unsqueeze(1),
                    attention_mask=attention_mask,
                    past_key_values=pkv,
                    use_cache=True,
                )
                pkv = out.past_key_values
                step_logits = lm_head(out.last_hidden_state[:, -1, :])
            nxt = step_logits.argmax(dim=-1)
            gen_cols.append(nxt.cpu())
            finished = finished | (nxt == eos_id)

        gen_mat = torch.stack(gen_cols, dim=1).tolist()
        for b_i, rec_idx in enumerate(batch["indices"]):
            pos = id_to_pos[rec_idx]
            toks = gen_mat[b_i]
            if eos_id in toks:
                toks = toks[: toks.index(eos_id)]
            raw_text = tokenizer.decode(toks, skip_special_tokens=True).strip()
            raw_preds[pos] = raw_text
            p_has_price[pos] = float(1.0 - p_none_batch[b_i])

        if batch_idx % 50 == 0 or batch_idx == len(loader):
            pk_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
            print(
                f"  Inference batch {batch_idx}/{len(loader)} ({time.time() - t0:.1f}s) peak_VRAM={pk_gb:.2f}GB",
                flush=True,
            )
            torch.cuda.empty_cache()

    rows: list[dict[str, Any]] = []
    mode_counts: Counter[str] = Counter()
    for i, rec in enumerate(records):
        final_pred, mode = postprocess_llm_output(raw_preds[i], rec["payload"])
        mode_counts[mode] += 1
        prob = float(p_has_price[i]) if rec["n_buyer"] > 0 else 1e-6
        prob = max(1e-6, min(1.0 - 1e-6, prob))
        log_odds = math.log(prob / (1.0 - prob))
        row: dict[str, Any] = {
            "chat_id": rec["chat_id"],
            "vertical": rec["vertical"],
            "raw_pred": raw_preds[i].replace("\n", " ").replace("\r", " "),
            "target_price": final_pred,
            "p_has_price": prob,
            "log_odds": log_odds,
            "match_mode": mode,
        }
        if "target" in rec:
            row["target"] = rec["target"]
        if "fold" in rec:
            row["fold"] = rec["fold"]
        rows.append(row)

    elapsed = time.time() - t0
    peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    proj_3349 = elapsed * 3349.0 / max(1, n) / 60.0
    proj_1300 = elapsed * 1300.0 / max(1, n) / 60.0
    print(
        f"Inference {n} rows finished in {elapsed:.2f}s ({n/max(elapsed, 0.01):.2f} chats/s) | "
        f"peak_VRAM={peak_gb:.2f}GB | proj_3349={proj_3349:.2f}m | proj_1300={proj_1300:.2f}m | modes={dict(mode_counts)}",
        flush=True,
    )

    if was_gc and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(model, "config"):
        model.config.use_cache = False

    return pd.DataFrame(rows), elapsed


def load_qwen_qlora_model(
    model_name: str,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    adapter_dir: Path | None = None,
) -> tuple[Any, Any]:
    os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    cfg = AutoConfig.from_pretrained(model_name)
    load_kwargs: dict[str, Any] = {
        "dtype": torch.bfloat16,
        "device_map": {"": 0},
    }
    if getattr(cfg, "quantization_config", None) is None:
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )

    base_model = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs)

    if adapter_dir is not None:
        model = PeftModel.from_pretrained(base_model, str(adapter_dir))
        return model, tokenizer

    base_model.config.use_cache = False
    base_model.enable_input_require_grads()
    base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(base_model, lora_cfg)
    model.print_trainable_parameters()
    return model, tokenizer


def train_fold(fold: int, args: argparse.Namespace) -> None:
    set_seed(args.seed + fold + args.sampler_epoch_offset)
    subdir = args.out_subdir if args.out_subdir else f"fold_{fold}"
    pred_tag = args.pred_tag if args.pred_tag else f"qwen25_7b_qlora_v1_fold{fold}"
    out_dir = Path(args.output_dir) / subdir
    preds_dir = Path(args.preds_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    preds_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer = load_qwen_qlora_model(
        args.model_name,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
    )
    if args.init_adapter:
        init_path = Path(args.init_adapter) / "adapter_model.safetensors"
        if not init_path.is_file():
            raise FileNotFoundError(f"--init_adapter weights not found: {init_path}")
        init_sd = load_file(str(init_path))
        set_peft_model_state_dict(model, init_sd)
        print(f"Initialized LoRA weights (read-only) from {init_path}", flush=True)

    raw_train = load_csv_strict(Path(args.data_dir) / "train.csv")
    dedup_df = deduplicate_train(raw_train)
    folded_df = create_stratified_group_folds(dedup_df, n_splits=5, seed=args.seed, verbose=True)

    train_df = folded_df[folded_df["fold"] != fold].reset_index(drop=True)
    oof_df_true = folded_df[folded_df["fold"] == fold].reset_index(drop=True)
    eval_max_in = args.eval_max_input_tokens if args.eval_max_input_tokens > 0 else args.max_input_tokens

    train_recs = prepare_sft_records(
        train_df,
        tokenizer,
        max_input_tokens=args.max_input_tokens,
        with_targets=True,
        disable_thinking=args.disable_thinking,
        drop_lost_targets=True,
    )
    oof_recs = prepare_sft_records(
        oof_df_true,
        tokenizer,
        max_input_tokens=eval_max_in,
        with_targets=True,
        disable_thinking=args.disable_thinking,
    )

    n_tr = len(train_recs)
    v_counts = {v: sum(1 for r in train_recs if r["vertical"] == v) for v in VERTICALS}
    v_weights = {v: n_tr / (4.0 * max(1, v_counts[v])) for v in VERTICALS}
    for r in train_recs:
        r["sample_weight"] = v_weights[r["vertical"]]
    print("Fold train vertical weights (equal for price & NONE):", {v: round(v_weights[v], 3) for v in VERTICALS}, flush=True)

    train_lengths = [len(r["input_ids"]) for r in train_recs]
    train_ds = SFTDataset(train_recs)
    sampler = BucketBatchSampler(train_lengths, batch_size=args.batch_size, shuffle=True, seed=args.seed + fold)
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

    best_macro = -1.0
    best_oof_preds: pd.DataFrame | None = None
    ckpt_dir = out_dir / "ckpt_latest"
    resume_epoch = 1
    resume_step = 0
    resume_running_loss = 0.0
    if args.resume and (ckpt_dir / "trainer_state.pt").is_file() and (ckpt_dir / "adapter_model.safetensors").is_file():
        st = torch.load(ckpt_dir / "trainer_state.pt", map_location="cpu", weights_only=False)
        adapter_sd = load_file(str(ckpt_dir / "adapter_model.safetensors"))
        set_peft_model_state_dict(model, adapter_sd)
        optimizer.load_state_dict(st["optimizer"])
        scheduler.load_state_dict(st["scheduler"])
        resume_epoch = int(st["epoch"])
        resume_step = int(st["step_idx"])
        resume_running_loss = float(st["running_loss"])
        print(f"Resumed Fold {fold} from epoch={resume_epoch}, step={resume_step}", flush=True)

    base = model.get_base_model()
    backbone = base.model
    lm_head = base.lm_head
    torch.cuda.reset_peak_memory_stats(device)

    for epoch in range(resume_epoch, args.epochs + 1):
        t_ep = time.time()
        model.train()
        model.config.use_cache = False
        sampler.set_epoch(epoch + args.sampler_epoch_offset)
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
                ckpt_dir.mkdir(parents=True, exist_ok=True)
                model.save_pretrained(str(ckpt_dir))
                torch.save(
                    {
                        "epoch": epoch,
                        "step_idx": step_idx,
                        "running_loss": running_loss,
                        "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(),
                    },
                    ckpt_dir / "trainer_state.pt",
                )
                print(f"  Saved resume checkpoint at step {step_idx}", flush=True)

        train_elapsed = time.time() - t_ep
        if args.epochs == 1:
            # Save adapter immediately and free optimizer/scheduler before OOF & val inference
            model.save_pretrained(str(out_dir))
            tokenizer.save_pretrained(str(out_dir))
            model.zero_grad(set_to_none=True)
            del optimizer, scheduler, train_loader, train_ds, train_recs, sampler, base, backbone, lm_head
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if ckpt_dir.is_dir():
                import shutil
                shutil.rmtree(ckpt_dir, ignore_errors=True)
                print(f"Removed intermediate checkpoint dir: {ckpt_dir}", flush=True)

        oof_preds, inf_time = run_qwen_inference(
            model,
            oof_recs,
            tokenizer,
            eval_batch_size=args.eval_batch_size,
            max_batch_tokens=args.max_batch_tokens,
            max_new_tokens=args.max_new_tokens,
            device=device,
        )
        metrics = compute_macro_f1(oof_df_true[["chat_id", "vertical", "target"]], oof_preds[["chat_id", "target_price"]])
        print(
            f"Fold {fold} Ep {epoch}/{args.epochs} (train={train_elapsed:.1f}s, eval={inf_time:.1f}s) -> "
            + format_metrics_line(metrics),
            flush=True,
        )

        if float(metrics["macro_f1"]) > best_macro:
            best_macro = float(metrics["macro_f1"])
            best_oof_preds = oof_preds
            if args.epochs > 1:
                model.save_pretrained(str(out_dir))
                tokenizer.save_pretrained(str(out_dir))
            oof_preds.to_csv(
                preds_dir / f"{pred_tag}_oof.csv",
                index=False,
                encoding="utf-8",
                lineterminator="\n",
            )

    # Honest evaluation on val.csv using best Fold adapter
    if args.eval_val and best_oof_preds is not None:
        print(f"\n========== Evaluating best {subdir} QLoRA adapter on val.csv ==========", flush=True)
        if args.epochs > 1:
            del model, optimizer, scheduler
            gc.collect()
            torch.cuda.empty_cache()
            eval_model, eval_tok = load_qwen_qlora_model(args.model_name, adapter_dir=out_dir)
        else:
            eval_model, eval_tok = model, tokenizer
        val_df = load_csv_strict(Path(args.data_dir) / "val.csv")
        val_recs = prepare_sft_records(
            val_df,
            eval_tok,
            max_input_tokens=eval_max_in,
            with_targets=False,
            disable_thinking=args.disable_thinking,
        )
        val_preds, val_time = run_qwen_inference(
            eval_model,
            val_recs,
            eval_tok,
            eval_batch_size=args.eval_batch_size,
            max_batch_tokens=args.max_batch_tokens,
            max_new_tokens=args.max_new_tokens,
            device=device,
        )
        val_metrics = compute_macro_f1(val_df[["chat_id", "vertical", "target"]], val_preds[["chat_id", "target_price"]])
        print(f"VAL ({subdir} Qwen QLoRA, {val_time:.2f}s for {len(val_df)} rows): " + format_metrics_line(val_metrics), flush=True)
        val_preds.to_csv(
            preds_dir / f"{pred_tag}_val.csv",
            index=False,
            encoding="utf-8",
            lineterminator="\n",
        )


def evaluate_val_only(fold: int, args: argparse.Namespace) -> None:
    subdir = args.out_subdir if args.out_subdir else f"fold_{fold}"
    pred_tag = args.pred_tag if args.pred_tag else f"qwen25_7b_qlora_v1_fold{fold}"
    out_dir = Path(args.output_dir) / subdir
    preds_dir = Path(args.preds_dir)
    preds_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"\n========== Evaluating saved {subdir} QLoRA adapter on val.csv ==========", flush=True)
    eval_model, eval_tok = load_qwen_qlora_model(args.model_name, adapter_dir=out_dir)
    val_df = load_csv_strict(Path(args.data_dir) / "val.csv")
    eval_max_in = args.eval_max_input_tokens if args.eval_max_input_tokens > 0 else args.max_input_tokens
    val_recs = prepare_sft_records(
        val_df,
        eval_tok,
        max_input_tokens=eval_max_in,
        with_targets=False,
        disable_thinking=args.disable_thinking,
    )
    val_preds, val_time = run_qwen_inference(
        eval_model,
        val_recs,
        eval_tok,
        eval_batch_size=args.eval_batch_size,
        max_batch_tokens=args.max_batch_tokens,
        max_new_tokens=args.max_new_tokens,
        device=device,
    )
    val_metrics = compute_macro_f1(val_df[["chat_id", "vertical", "target"]], val_preds[["chat_id", "target_price"]])
    print(f"VAL ({subdir} Qwen QLoRA, {val_time:.2f}s for {len(val_df)} rows): " + format_metrics_line(val_metrics), flush=True)
    val_preds.to_csv(
        preds_dir / f"{pred_tag}_val.csv",
        index=False,
        encoding="utf-8",
        lineterminator="\n",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="AvitoTech/avibe")
    parser.add_argument("--data_dir", type=str, default=str(Path(__file__).resolve().parents[1] / "data"))
    parser.add_argument("--output_dir", type=str, default=str(Path(__file__).resolve().parents[1] / "models" / "avibe_8b_qlora_v1"))
    parser.add_argument("--preds_dir", type=str, default=str(Path(__file__).resolve().parents[1] / "preds"))
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--grad_accum", type=int, default=8)
    parser.add_argument("--eval_batch_size", type=int, default=16)
    parser.add_argument("--max_batch_tokens", type=int, default=4096)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max_input_tokens", type=int, default=1024)
    parser.add_argument("--eval_max_input_tokens", type=int, default=0)
    parser.add_argument("--max_new_tokens", type=int, default=16)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save_every", type=int, default=400)
    parser.add_argument("--init_adapter", type=str, default="")
    parser.add_argument("--out_subdir", type=str, default="")
    parser.add_argument("--pred_tag", type=str, default="")
    parser.add_argument("--sampler_epoch_offset", type=int, default=0)
    parser.add_argument("--disable_thinking", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--eval_val", action="store_true")
    parser.add_argument("--eval_only", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")
    args = parse_args()
    if args.eval_only:
        evaluate_val_only(args.fold, args)
    else:
        train_fold(args.fold, args)
