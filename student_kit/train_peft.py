"""Gemma 3 270M LoRA SFT：仅对 assistant SVG token 计算损失。"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

import torch
import yaml
from peft import LoraConfig, PeftModel, get_peft_model
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, get_scheduler
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


@dataclass
class EncodeStats:
    kept: int = 0
    skipped_too_long: int = 0
    skipped_no_assistant: int = 0


class AssistantOnlyDataset(Dataset):
    def __init__(
        self,
        rows: list[dict[str, Any]],
        tokenizer: Any,
        max_length: int,
    ) -> None:
        self.samples: list[dict[str, list[int]]] = []
        self.stats = EncodeStats()
        for row in rows:
            messages = row["messages"]
            prompt_text = tokenizer.apply_chat_template(
                messages[:2],
                tokenize=False,
                add_generation_prompt=True,
            )
            full_text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
            )
            prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
            input_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]

            if len(input_ids) > max_length:
                self.stats.skipped_too_long += 1
                continue

            prompt_len = min(len(prompt_ids), len(input_ids))
            labels = [-100] * prompt_len + input_ids[prompt_len:]
            if not any(x != -100 for x in labels):
                self.stats.skipped_no_assistant += 1
                continue

            self.samples.append({"input_ids": input_ids, "labels": labels})
            self.stats.kept += 1

        if not self.samples:
            raise ValueError(
                f"没有可用样本（max_length={max_length}）。"
                f" skipped_too_long={self.stats.skipped_too_long}"
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, list[int]]:
        return self.samples[idx]


class PadCollator:
    def __init__(self, pad_token_id: int) -> None:
        self.pad_token_id = pad_token_id

    def __call__(self, batch: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        width = max(len(x["input_ids"]) for x in batch)
        input_ids, labels, attention_mask = [], [], []
        for sample in batch:
            pad = width - len(sample["input_ids"])
            input_ids.append(sample["input_ids"] + [self.pad_token_id] * pad)
            labels.append(sample["labels"] + [-100] * pad)
            attention_mask.append([1] * len(sample["input_ids"]) + [0] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        }


def resolve_dtype(precision: str) -> torch.dtype:
    if precision == "bf16":
        return torch.bfloat16
    if precision == "fp16":
        return torch.float16
    if precision == "fp32":
        return torch.float32
    # auto
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    if torch.cuda.is_available():
        return torch.float16
    return torch.float32


def evaluate_loss(model: Any, loader: DataLoader, device: str, dtype: torch.dtype) -> float:
    model.eval()
    losses: list[float] = []
    amp = device == "cuda" and dtype in (torch.float16, torch.bfloat16)
    with torch.inference_mode():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            if amp:
                with torch.autocast(device_type="cuda", dtype=dtype):
                    loss = model(**batch).loss
            else:
                loss = model(**batch).loss
            losses.append(float(loss.detach().float().cpu()))
    model.train()
    return sum(losses) / max(1, len(losses))


def count_parameters(model: Any) -> tuple[int, int]:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def save_adapter(model: Any, path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    # 若已是 PeftModel，直接保存适配器
    model.save_pretrained(path, safe_serialization=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-path", type=str, default="./gemma3-270m")
    p.add_argument("--train-path", type=str, default="./train.jsonl")
    p.add_argument("--valid-path", type=str, default="./valid.jsonl")
    p.add_argument("--output-dir", type=str, default="./outputs/checkpoints")
    p.add_argument("--adapter-dir", type=str, default="./adapter")
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--learning-rate", type=float, default=1e-4)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--gradient-accumulation-steps", type=int, default=8)
    p.add_argument("--max-length", type=int, default=4096)
    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--precision", type=str, default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    p.add_argument("--gradient-checkpointing", action="store_true")
    p.add_argument("--warmup-ratio", type=float, default=0.05)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--max-train-samples", type=int, default=None, help="smoke test 时限制训练样本数")
    p.add_argument("--max-steps", type=int, default=None, help="smoke test 时限制步数")
    p.add_argument("--save-config-path", type=str, default="./train_config.yaml")
    p.add_argument(
        "--lora-targets",
        type=str,
        default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = resolve_dtype(args.precision)
    print(f"[train] device={device} dtype={dtype} model={args.model_path}")
    if device == "cpu":
        print("[train] WARNING: CPU 仅适合 smoke test，不建议正式训练")

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_rows = load_jsonl(Path(args.train_path))
    valid_rows = load_jsonl(Path(args.valid_path))
    if args.max_train_samples is not None:
        train_rows = train_rows[: args.max_train_samples]

    train_ds = AssistantOnlyDataset(train_rows, tokenizer, args.max_length)
    valid_ds = AssistantOnlyDataset(valid_rows, tokenizer, args.max_length)
    print(
        f"[train] train kept={train_ds.stats.kept} "
        f"skipped_too_long={train_ds.stats.skipped_too_long} "
        f"skipped_no_assistant={train_ds.stats.skipped_no_assistant}"
    )
    print(
        f"[train] valid kept={valid_ds.stats.kept} "
        f"skipped_too_long={valid_ds.stats.skipped_too_long}"
    )

    collator = PadCollator(tokenizer.pad_token_id)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collator,
    )
    valid_loader = DataLoader(
        valid_ds,
        batch_size=1,
        shuffle=False,
        collate_fn=collator,
    )

    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=dtype if device == "cuda" else torch.float32,
        trust_remote_code=True,
    )
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False

    target_modules = [x.strip() for x in args.lora_targets.split(",") if x.strip()]
    lora_cfg = LoraConfig(
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules,
    )
    model = get_peft_model(model, lora_cfg)
    model.to(device)
    trainable, total = count_parameters(model)
    print(f"[train] trainable params={trainable:,} / total={total:,} ({100 * trainable / total:.4f}%)")

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    steps_per_epoch = math.ceil(len(train_loader) / args.gradient_accumulation_steps)
    total_steps = steps_per_epoch * args.epochs
    if args.max_steps is not None:
        total_steps = min(total_steps, args.max_steps)
    warmup_steps = max(1, int(total_steps * args.warmup_ratio))
    scheduler = get_scheduler(
        "linear",
        optimizer=optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    best_val = float("inf")
    best_epoch = -1
    global_step = 0
    history: list[dict[str, Any]] = []

    model.train()
    amp = device == "cuda" and dtype in (torch.float16, torch.bfloat16)
    scaler = torch.cuda.amp.GradScaler(enabled=(dtype == torch.float16 and device == "cuda"))

    stop_early = False
    for epoch in range(1, args.epochs + 1):
        running = 0.0
        optimizer.zero_grad(set_to_none=True)
        pbar = tqdm(train_loader, desc=f"epoch {epoch}/{args.epochs}")
        for step, batch in enumerate(pbar, start=1):
            batch = {k: v.to(device) for k, v in batch.items()}
            if amp:
                with torch.autocast(device_type="cuda", dtype=dtype):
                    loss = model(**batch).loss / args.gradient_accumulation_steps
            else:
                loss = model(**batch).loss / args.gradient_accumulation_steps

            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()

            running += float(loss.detach().float().cpu()) * args.gradient_accumulation_steps

            if step % args.gradient_accumulation_steps == 0 or step == len(train_loader):
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                if scaler.is_enabled():
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                pbar.set_postfix(loss=f"{running / step:.4f}", lr=f"{scheduler.get_last_lr()[0]:.2e}")

                if args.max_steps is not None and global_step >= args.max_steps:
                    stop_early = True
                    break

        train_loss = running / max(1, len(train_loader))
        val_loss = evaluate_loss(model, valid_loader, device, dtype)
        ckpt_dir = output_dir / f"epoch-{epoch}"
        save_adapter(model, ckpt_dir)
        record = {
            "epoch": epoch,
            "global_step": global_step,
            "train_loss": train_loss,
            "validation_loss": val_loss,
            "learning_rate": scheduler.get_last_lr()[0],
            "checkpoint": str(ckpt_dir),
        }
        history.append(record)
        print(f"[train] epoch={epoch} train_loss={train_loss:.4f} val_loss={val_loss:.4f}")

        if val_loss < best_val:
            best_val = val_loss
            best_epoch = epoch
            save_adapter(model, Path(args.adapter_dir))
            print(f"[train] new best adapter -> {args.adapter_dir}")

        if stop_early:
            break

    # 若从未更新 best（极端情况），保存最后一次
    if best_epoch < 0:
        save_adapter(model, Path(args.adapter_dir))

    meta = {
        "best_epoch": best_epoch,
        "best_validation_loss": best_val,
        "skipped_too_long": train_ds.stats.skipped_too_long,
        "trainable_params": trainable,
        "total_params": total,
        "history": history,
        "args": vars(args),
    }
    (output_dir / "train_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    # 写入真实使用的 train_config.yaml
    config = {
        "project": {
            "name": "gemma3_270m_svg_logo_lora",
            "seed": args.seed,
        },
        "model": {
            "provider": "modelscope_or_local",
            "model_id": "google/gemma-3-270m-it",
            "local_path": args.model_path,
        },
        "framework": {
            "name": "transformers_peft",
            "training_type": "lora_sft",
            "reward_directly_backpropagated": False,
        },
        "data": {
            "train_path": args.train_path,
            "valid_path": args.valid_path,
            "train_samples": len(train_rows),
            "valid_samples": len(valid_rows),
            "train_kept": train_ds.stats.kept,
            "skipped_too_long": train_ds.stats.skipped_too_long,
            "assistant_only_loss": True,
            "max_length": args.max_length,
            "truncation_policy": "skip_incomplete_target",
        },
        "lora": {
            "rank": args.lora_rank,
            "alpha": args.lora_alpha,
            "dropout": args.lora_dropout,
            "target_modules": target_modules,
        },
        "training": {
            "epochs": args.epochs,
            "learning_rate": args.learning_rate,
            "batch_size": args.batch_size,
            "gradient_accumulation_steps": args.gradient_accumulation_steps,
            "warmup_ratio": args.warmup_ratio,
            "weight_decay": args.weight_decay,
            "max_grad_norm": args.max_grad_norm,
            "gradient_checkpointing": bool(args.gradient_checkpointing),
            "precision": str(dtype).replace("torch.", ""),
            "best_epoch": best_epoch,
            "best_validation_loss": best_val,
        },
        "generation": {
            "temperature": 0.0,
            "do_sample": False,
            "max_new_tokens": 2048,
            "repetition_penalty": 1.0,
        },
        "selection": {
            "primary_metric": "validation_proxy_reward",
            "secondary_metrics": [
                "valid_xml_rate",
                "closing_svg_rate",
                "visible_drawing_rate",
                "validation_loss",
            ],
            "note": "最终 adapter 先按 val_loss 保存，评测后再按 reward 确认",
        },
    }
    Path(args.save_config_path).write_text(
        yaml.safe_dump(config, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    print(f"[train] saved config -> {args.save_config_path}")
    print(f"[train] done. best_epoch={best_epoch} adapter={args.adapter_dir}")


if __name__ == "__main__":
    main()
