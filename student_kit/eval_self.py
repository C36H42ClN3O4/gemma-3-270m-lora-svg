"""在验证集上评测基座模型与 LoRA 适配器，并生成对比结果。"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from pathlib import Path
from typing import Any, Optional

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from student_kit.reward import evaluate_svg
from student_kit.svg_utils import extract_svg


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def get_messages(row: dict[str, Any]) -> tuple[list[dict[str, str]], str, str]:
    messages = row["messages"]
    prompt = ""
    reference = ""
    for msg in messages:
        if msg["role"] == "user":
            prompt = msg["content"]
        elif msg["role"] == "assistant":
            reference = msg["content"]
    return messages[:2], prompt, reference


def load_model(model_path: str, adapter_path: Optional[str], dtype: torch.dtype, device: str):
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=dtype if device == "cuda" else torch.float32,
        trust_remote_code=True,
    )
    if adapter_path:
        model = PeftModel.from_pretrained(model, adapter_path)
    model.to(device)
    model.eval()
    return tokenizer, model


def generate_one(
    model: Any,
    tokenizer: Any,
    messages: list[dict[str, str]],
    device: str,
    max_new_tokens: int,
    temperature: float,
    repetition_penalty: float,
) -> str:
    prompt_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    do_sample = temperature > 0
    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "repetition_penalty": repetition_penalty,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    if do_sample:
        gen_kwargs["temperature"] = temperature
    with torch.inference_mode():
        output_ids = model.generate(**inputs, **gen_kwargs)
    new_ids = output_ids[0, inputs["input_ids"].shape[-1] :]
    return tokenizer.decode(new_ids, skip_special_tokens=True)


def summarize(rewards: list[float], details_list: list[dict[str, Any]]) -> dict[str, float]:
    if not rewards:
        return {
            "mean_reward": 0.0,
            "median_reward": 0.0,
            "valid_xml_rate": 0.0,
            "closing_svg_rate": 0.0,
            "visible_drawing_rate": 0.0,
        }
    n = len(rewards)
    return {
        "mean_reward": round(statistics.fmean(rewards), 6),
        "median_reward": round(statistics.median(rewards), 6),
        "valid_xml_rate": round(sum(1 for d in details_list if d["valid_xml"]) / n, 6),
        "closing_svg_rate": round(sum(1 for d in details_list if d["has_closing_svg"]) / n, 6),
        "visible_drawing_rate": round(
            sum(1 for d in details_list if d["visible_elements"] > 0) / n, 6
        ),
    }


def run_eval(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        dtype = torch.bfloat16
    elif torch.cuda.is_available():
        dtype = torch.float16
    else:
        dtype = torch.float32

    print(
        f"[eval] device={device} dtype={dtype} model={args.model_path} "
        f"adapter={args.adapter_path or 'None'}"
    )
    tokenizer, model = load_model(args.model_path, args.adapter_path, dtype, device)
    rows = load_jsonl(Path(args.valid_path))
    if args.max_samples is not None:
        rows = rows[: args.max_samples]

    rewards: list[float] = []
    details_list: list[dict[str, Any]] = []
    generations: list[dict[str, Any]] = []
    sample_records: list[dict[str, Any]] = []

    for idx, row in enumerate(tqdm(rows, desc="eval")):
        messages, prompt, reference = get_messages(row)
        raw_output = generate_one(
            model,
            tokenizer,
            messages,
            device=device,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            repetition_penalty=args.repetition_penalty,
        )
        svg = extract_svg(raw_output)
        extracted = svg is not None
        truncated = ("<svg" in raw_output.lower()) and ("</svg>" not in raw_output.lower())
        scored_text = svg if svg is not None else raw_output
        details = evaluate_svg(prompt, scored_text)
        reward = details["reward"]
        rewards.append(reward)
        details_list.append(details)
        gen_row = {
            "index": idx,
            "prompt": prompt,
            "reference_svg": reference,
            "raw_output": raw_output,
            "extracted_svg": svg,
            "extracted": extracted,
            "truncated": truncated,
            "reward": reward,
            "details": details,
        }
        generations.append(gen_row)
        sample_records.append(
            {
                "index": idx,
                "prompt": prompt,
                "reference_svg": reference,
                "output": raw_output,
                "extracted_svg": svg,
                "reward": reward,
                "details": details,
            }
        )

    summary = summarize(rewards, details_list)
    result = {
        "schema_version": 1,
        "model_path": args.model_path,
        "adapter_path": args.adapter_path,
        "dataset": {
            "name": "logo-detailed-prompt",
            "split": "valid",
            "num_samples": len(rows),
        },
        "generation": {
            "temperature": args.temperature,
            "do_sample": args.temperature > 0,
            "max_new_tokens": args.max_new_tokens,
            "repetition_penalty": args.repetition_penalty,
            "seed": args.seed,
        },
        "metrics": summary,
        "samples": sample_records,
    }
    write_json(Path(args.output), result)
    if args.generations_path:
        out = Path(args.generations_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as f:
            for row in generations:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"[eval] wrote {args.output}")


def compare_results(args: argparse.Namespace) -> None:
    base = json.loads(Path(args.base_results).read_text(encoding="utf-8"))
    adapter = json.loads(Path(args.adapter_results).read_text(encoding="utf-8"))
    base_m = base["metrics"]
    ada_m = adapter["metrics"]

    base_by_idx = {s["index"]: s for s in base.get("samples", [])}
    ada_by_idx = {s["index"]: s for s in adapter.get("samples", [])}
    indices = sorted(set(base_by_idx) & set(ada_by_idx))
    samples = []
    for idx in indices:
        b = base_by_idx[idx]
        a = ada_by_idx[idx]
        samples.append(
            {
                "index": idx,
                "prompt": b.get("prompt", a.get("prompt", "")),
                "reference_svg": b.get("reference_svg", a.get("reference_svg", "")),
                "base_output": b.get("output", ""),
                "adapter_output": a.get("output", ""),
                "base_reward": b.get("reward", 0.0),
                "adapter_reward": a.get("reward", 0.0),
                "reward_delta": round(float(a.get("reward", 0.0)) - float(b.get("reward", 0.0)), 6),
                "base_details": b.get("details", {}),
                "adapter_details": a.get("details", {}),
            }
        )

    # 保存示例 SVG
    examples_dir = Path("outputs/examples")
    examples_dir.mkdir(parents=True, exist_ok=True)
    ranked = sorted(samples, key=lambda x: x["reward_delta"], reverse=True)
    for tag, subset in (("success", ranked[:3]), ("fail", list(reversed(ranked[-3:])))):
        for i, sample in enumerate(subset):
            prompt_path = examples_dir / f"{tag}_{i}_prompt.txt"
            prompt_path.write_text(sample["prompt"], encoding="utf-8")
            for kind, key in (("base", "base_output"), ("adapter", "adapter_output"), ("ref", "reference_svg")):
                svg = extract_svg(sample.get(key) or "") or (sample.get(key) or "")
                (examples_dir / f"{tag}_{i}_{kind}.svg").write_text(svg, encoding="utf-8")

    result = {
        "schema_version": 1,
        "dataset": base.get("dataset") or adapter.get("dataset"),
        "generation": base.get("generation") or adapter.get("generation"),
        "base": base_m,
        "adapter": ada_m,
        "delta": {
            "mean_reward": round(ada_m["mean_reward"] - base_m["mean_reward"], 6),
            "valid_xml_rate": round(ada_m["valid_xml_rate"] - base_m["valid_xml_rate"], 6),
            "closing_svg_rate": round(ada_m["closing_svg_rate"] - base_m["closing_svg_rate"], 6),
            "visible_drawing_rate": round(
                ada_m["visible_drawing_rate"] - base_m["visible_drawing_rate"], 6
            ),
        },
        "samples": samples,
    }
    write_json(Path(args.output), result)
    print(json.dumps({"base": base_m, "adapter": ada_m, "delta": result["delta"]}, indent=2))
    print(f"[compare] wrote {args.output}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-path", type=str, default="./gemma3-270m")
    p.add_argument("--adapter-path", type=str, default=None)
    p.add_argument("--valid-path", type=str, default="./valid.jsonl")
    p.add_argument("--output", type=str, default="./outputs/results_base.json")
    p.add_argument("--generations-path", type=str, default=None)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--max-new-tokens", type=int, default=2048)
    p.add_argument("--repetition-penalty", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-samples", type=int, default=None)
    p.add_argument("--compare", action="store_true")
    p.add_argument("--base-results", type=str, default="./outputs/results_base.json")
    p.add_argument("--adapter-results", type=str, default="./outputs/results_adapter.json")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.compare:
        compare_results(args)
    else:
        run_eval(args)


if __name__ == "__main__":
    main()
