"""Offline Qwen3.5 text-only training on generated arithmetic strings."""

import argparse
import csv
import gc
import math
from pathlib import Path
import random
import time

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoTokenizer, BitsAndBytesConfig, Qwen3_5ForCausalLM

from riemannion import _iter_lora_pairs, init_manifold_
from .common import METHODS, optimizer

MODEL = "unsloth/Qwen3.5-4B"
REVISION = "3764fa359b9082ea5a1e4a5e3ac3aaf6e9671636"
TARGETS = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "in_proj_qkv",
    "in_proj_z",
    "out_proj",
    "up_proj",
    "down_proj",
    "gate_proj",
]


def data(tokenizer, seed, rows, length=64):
    rng = random.Random(seed)
    text = ""
    for _ in range(rows * length):
        a, b = rng.randrange(100), rng.randrange(100)
        text += f"{a} + {b} = {a + b}\n"
    ids = tokenizer(text, add_special_tokens=False)["input_ids"][: rows * length]
    return torch.tensor(ids, device="cuda").view(rows, 1, length)


def load_model():
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    base, info = Qwen3_5ForCausalLM.from_pretrained(
        MODEL,
        revision=REVISION,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map={"": 0},
        quantization_config=quantization,
        output_loading_info=True,
    )
    for key in ("missing_keys", "mismatched_keys", "error_msgs"):
        if info.get(key):
            raise RuntimeError(f"Checkpoint load failed: {key}: {str(info[key])[:200]}")
    base.config.use_cache = False
    model = get_peft_model(
        base,
        LoraConfig(
            r=16,
            lora_alpha=16,
            lora_dropout=0,
            target_modules=TARGETS,
            task_type="CAUSAL_LM",
        ),
    )
    pairs = [(a, b) for _, a, b, _ in _iter_lora_pairs(model)]
    assert len(pairs) == 200 and all(p.dtype == torch.float32 for pair in pairs for p in pair)
    return model, pairs


def run(model, pairs, train, valid, method, seed, warmup):
    torch.manual_seed(seed)
    model.zero_grad(set_to_none=True)
    gc.collect()
    torch.cuda.empty_cache()
    with torch.no_grad():
        for a, b in pairs:
            a.normal_()
            init_manifold_(a, b)
    opt = optimizer(method, pairs, 1e-4)

    @torch.no_grad()
    def evaluate():
        model.eval()
        return torch.stack([model(input_ids=x, labels=x).loss for x in valid]).mean().item()

    initial = evaluate()
    model.train()
    times, losses = [], []
    for i, ids in enumerate(train):
        torch.cuda.synchronize()
        if i == warmup:
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        loss = model(input_ids=ids, labels=ids).loss
        loss.backward()
        opt.step()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        if not math.isfinite(loss.item()):
            raise RuntimeError(f"Non-finite loss: {method} step {i}")
        losses.append(round(loss.item(), 7))
        if i >= warmup:
            times.append(round(elapsed * 1000, 4))
    peak = torch.cuda.max_memory_allocated() / 2**20
    final = evaluate()
    if not math.isfinite(final):
        raise RuntimeError("Non-finite held-out loss")
    return dict(
        method=method,
        seed=seed,
        pairs=len(pairs),
        warmup=warmup,
        n=len(times),
        input_tokens_s=round(train[0].numel() * len(times) * 1000 / sum(times), 3),
        peak_mib=round(peak, 2),
        validation_before=round(initial, 7),
        validation_after=round(final, 7),
        train_loss=" ".join(map(str, losses)),
        samples_ms=" ".join(map(str, times)),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[7, 11, 19])
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=2)
    args = parser.parse_args()
    if args.steps < 1 or args.warmup < 1:
        parser.error("Use positive steps and warmup")
    args.out.mkdir(exist_ok=True, parents=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    model, pairs = load_model()
    with (args.out / "train.csv").open("x", encoding="utf-8", newline="") as file:
        writer = None
        for i, seed in enumerate(args.seeds):
            train = data(tokenizer, seed, args.steps + args.warmup)
            valid = data(tokenizer, seed + 100, 4)
            for method in args.methods[i:] + args.methods[:i]:
                row = run(model, pairs, train, valid, method, seed, args.warmup)
                print(row, flush=True)
                if writer is None:
                    writer = csv.DictWriter(file, fieldnames=row, lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
                file.flush()


if __name__ == "__main__":
    main()
