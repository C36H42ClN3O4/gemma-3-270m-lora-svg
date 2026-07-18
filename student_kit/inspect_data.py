"""检查 train/valid JSONL 的结构与长度统计。"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any, Optional


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise SystemExit(f"{path}:{i} JSON 解析失败: {exc}") from exc
    return rows


def roles(messages: list[dict[str, str]]) -> list[str]:
    return [m.get("role", "") for m in messages]


def inspect_split(name: str, path: Path, tokenizer: Any = None) -> dict[str, Any]:
    rows = load_jsonl(path)
    char_lens: list[int] = []
    token_lens: list[int] = []
    missing_roles = 0
    incomplete_svg = 0
    max_idx = -1
    max_chars = -1

    for idx, row in enumerate(rows):
        messages = row.get("messages") or []
        role_list = roles(messages)
        if role_list != ["system", "user", "assistant"]:
            missing_roles += 1
        assistant = ""
        for msg in messages:
            if msg.get("role") == "assistant":
                assistant = msg.get("content") or ""
        if "<svg" not in assistant.lower() or "</svg>" not in assistant.lower():
            incomplete_svg += 1
        n_chars = len(assistant)
        char_lens.append(n_chars)
        if n_chars > max_chars:
            max_chars = n_chars
            max_idx = idx
        if tokenizer is not None:
            full = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
            token_lens.append(len(tokenizer(full, add_special_tokens=False)["input_ids"]))

    def summarize(values: list[int]) -> dict[str, float]:
        if not values:
            return {"count": 0}
        return {
            "count": len(values),
            "min": min(values),
            "max": max(values),
            "mean": round(statistics.fmean(values), 2),
            "median": statistics.median(values),
            "p90": sorted(values)[max(0, int(len(values) * 0.9) - 1)],
        }

    result = {
        "name": name,
        "path": str(path),
        "num_rows": len(rows),
        "missing_system_user_assistant": missing_roles,
        "incomplete_assistant_svg": incomplete_svg,
        "assistant_char_length": summarize(char_lens),
        "longest_assistant_index": max_idx,
        "longest_assistant_chars": max_chars,
    }
    if tokenizer is not None:
        result["full_chat_token_length"] = summarize(token_lens)
        for max_length in (2048, 3072, 3584, 4096, 5120):
            truncated = sum(1 for n in token_lens if n > max_length)
            result[f"would_exceed_{max_length}"] = truncated
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-path", type=Path, default=Path("train.jsonl"))
    parser.add_argument("--valid-path", type=Path, default=Path("valid.jsonl"))
    parser.add_argument("--model-path", type=Path, default=None, help="可选：用于统计 token 长度")
    args = parser.parse_args()

    tokenizer = None
    if args.model_path is not None:
        try:
            from transformers import AutoTokenizer
        except ImportError as exc:
            raise SystemExit("需要安装 transformers 才能统计 token 长度") from exc
        tokenizer = AutoTokenizer.from_pretrained(str(args.model_path), trust_remote_code=True)

    reports = []
    for name, path in (("train", args.train_path), ("valid", args.valid_path)):
        if not path.exists():
            print(f"[WARN] 缺少文件: {path}")
            continue
        report = inspect_split(name, path, tokenizer=tokenizer)
        reports.append(report)
        print(json.dumps(report, ensure_ascii=False, indent=2))

    if not reports:
        raise SystemExit("没有可检查的数据文件")


if __name__ == "__main__":
    main()
