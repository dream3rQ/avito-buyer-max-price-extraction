"""Fast standalone Stepik inference script (target runtime 1-3 min on ~3,350 chats)."""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

from src.metrics import load_csv_strict, save_submission, validate_submission
from src.model import ModernBertPriceExtractor
from src.train import decode_records_to_df, predict_logits_for_records, prepare_records


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fast inference for Avito Buyer Max Price Extraction")
    parser.add_argument("--input", type=str, default="c:/Users/grish/ML/Avito_3/data/test.csv")
    parser.add_argument("--output", type=str, default="c:/Users/grish/ML/Avito_3/answer.csv")
    parser.add_argument("--model_dir", type=str, default="c:/Users/grish/ML/Avito_3/models/rumodernbert_base_v1")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--probs_out", type=str, default="", help="Optional path to save detailed predictions + probabilities")
    parser.add_argument("--use_default_threshold", action="store_true", help="Ignore thresholds.json and use 0.0")
    return parser.parse_args()


@torch.no_grad()
def main() -> None:
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    t_total = time.time()
    args = parse_args()
    model_dir = Path(args.model_dir)

    ckpt_paths = sorted(model_dir.glob("best_fold_*.pt"))
    if not ckpt_paths:
        raise FileNotFoundError(f"No checkpoints best_fold_*.pt found in {model_dir}")

    first_ckpt = torch.load(ckpt_paths[0], map_location="cpu", weights_only=True)
    model_name = str(first_ckpt["model_name"])
    max_length = int(first_ckpt.get("max_length", 1024))
    max_span_tokens = int(first_ckpt.get("max_span_tokens", 16))
    del first_ckpt

    thresholds: dict[str, float] | None = None
    thresh_path = model_dir / "thresholds.json"
    if not args.use_default_threshold and thresh_path.is_file():
        thresholds = json.loads(thresh_path.read_text(encoding="utf-8"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    test_df = load_csv_strict(args.input)

    t_prep = time.time()
    records = prepare_records(test_df, tokenizer, max_length=max_length, with_targets=False)
    print(f"Tokenized & mapped {len(records)} chats in {time.time() - t_prep:.2f}s")

    n = len(records)
    sum_start = [np.zeros(len(r["input_ids"]), dtype=np.float32) for r in records]
    sum_end = [np.zeros(len(r["input_ids"]), dtype=np.float32) for r in records]
    sum_cls = np.zeros(n, dtype=np.float32)

    for ckpt_path in ckpt_paths:
        t_f = time.time()
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        model = ModernBertPriceExtractor(model_name, from_config_only=True)
        model.load_state_dict(ckpt["model_state_dict"])
        model = model.to(device=device, dtype=torch.bfloat16)
        s_list, e_list, c_arr = predict_logits_for_records(
            model, records, tokenizer.pad_token_id, args.batch_size, device
        )
        for i in range(n):
            sum_start[i] += s_list[i]
            sum_end[i] += e_list[i]
        sum_cls += c_arr
        print(f"  {ckpt_path.name} inference done in {time.time() - t_f:.2f}s")
        del model, ckpt
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    k = float(len(ckpt_paths))
    avg_start = [arr / k for arr in sum_start]
    avg_end = [arr / k for arr in sum_end]
    avg_cls = sum_cls / k

    pred_df = decode_records_to_df(
        records,
        avg_start,
        avg_end,
        avg_cls,
        thresholds=thresholds,
        max_span_tokens=max_span_tokens,
    )

    save_submission(pred_df[["chat_id", "target_price"]], args.output)
    val_summary = validate_submission(args.output, args.input)

    if args.probs_out:
        Path(args.probs_out).parent.mkdir(parents=True, exist_ok=True)
        pred_df.to_csv(args.probs_out, index=False, encoding="utf-8", lineterminator="\n")

    elapsed = time.time() - t_total
    print(f"Saved & validated {args.output} in {elapsed:.2f}s | summary={val_summary}")


if __name__ == "__main__":
    main()
