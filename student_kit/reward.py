"""SVG Logo 代理奖励函数。

用作验证集评测与 checkpoint 选择的代理指标，不是可反向传播的训练损失。
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any, Optional

from . import svg_utils as su

WEIGHTS = {
    "validity": 0.25,
    "structure": 0.10,
    "canvas": 0.10,
    "visibility": 0.15,
    "prompt_alignment": 0.15,
    "color_alignment": 0.10,
    "safety": 0.10,
    "anti_degeneracy": 0.05,
}

COLOR_WORDS = {
    "black": {"black", "#000000", "#000"},
    "white": {"white", "#ffffff", "#fff"},
    "red": {"red", "#ff0000", "#f00"},
    "green": {"green", "#008000", "#00ff00", "#0f0"},
    "blue": {"blue", "#0000ff", "#00f", "#2563eb", "#1b3a5c", "#1f4e79"},
    "yellow": {"yellow", "#ffff00", "#ff0", "#f0c542"},
    "orange": {"orange", "#ffa500", "#f2994a", "#e8823a", "#f2a93b"},
    "purple": {"purple", "#800080"},
    "pink": {"pink", "#ffc0cb"},
    "gold": {"gold", "#ffd700", "#c9a24b", "#f6d67a"},
    "navy": {"navy", "#000080", "#1b3a5c", "#122347", "#0a1130"},
    "teal": {"teal", "#008080", "#5da88e", "#4fb3a9"},
    "coral": {"coral", "#e8724c", "#e8925f"},
    "cream": {"cream", "#fbf3e3", "#f7ecd8"},
    "brown": {"brown", "#6b4226", "#4a2c17"},
    "gray": {"gray", "grey", "#808080"},
    "grey": {"gray", "grey", "#808080"},
}

CN_COLOR_WORDS = {
    "黑": "black",
    "白": "white",
    "红": "red",
    "绿": "green",
    "蓝": "blue",
    "黄": "yellow",
    "橙": "orange",
    "紫": "purple",
    "粉": "pink",
    "金": "gold",
    "灰": "gray",
}

SHAPE_HINTS = {
    "circle": {"circle", "ellipse"},
    "round": {"circle", "ellipse"},
    "orb": {"circle", "ellipse"},
    "circular": {"circle", "ellipse"},
    "square": {"rect", "polygon", "path"},
    "box": {"rect", "polygon", "path"},
    "rectangle": {"rect"},
    "rect": {"rect"},
    "line": {"line", "polyline", "path"},
    "ray": {"line", "polyline", "path"},
    "triangle": {"polygon", "path"},
    "leaf": {"path", "ellipse"},
    "flame": {"path"},
    "wave": {"path"},
    "text": {"text", "path"},
    "letter": {"text", "path"},
    "monogram": {"text", "path"},
    "badge": {"circle", "rect", "path"},
    "ring": {"circle", "ellipse", "path"},
    "star": {"polygon", "path"},
    "shield": {"path", "polygon"},
    "house": {"path", "polygon", "rect"},
}


def _empty_result(reasons: list[str], reward: float = 0.0) -> dict[str, Any]:
    return {
        "reward": float(reward),
        "valid_xml": False,
        "has_svg_root": False,
        "has_closing_svg": False,
        "viewbox_ok": False,
        "drawing_elements": 0,
        "visible_elements": 0,
        "components": {k: 0.0 for k in WEIGHTS},
        "reasons": reasons,
    }


def evaluate_svg(prompt: str, svg_text: str) -> dict[str, Any]:
    """返回完整分项评分、错误原因和统计信息。"""
    if svg_text is None or not isinstance(svg_text, str):
        return _empty_result(["input is not a string"])
    if prompt is None:
        prompt = ""
    if not isinstance(prompt, str):
        prompt = str(prompt)

    raw = svg_text.strip()
    if not raw:
        return _empty_result(["empty output"])

    reasons: list[str] = []
    has_closing = bool(re.search(r"</svg\s*>", raw, re.I))
    extracted = su.extract_svg(raw)
    if extracted is None:
        if "<svg" in raw.lower() and not has_closing:
            reasons.append("missing closing </svg>")
        else:
            reasons.append("no complete <svg>...</svg> found")
        return _empty_result(reasons)

    if extracted != raw:
        reasons.append("extracted SVG from surrounding text")

    dangerous, danger_reasons = su.has_dangerous_content(extracted)
    if dangerous:
        result = _empty_result(danger_reasons, reward=0.0)
        result["has_closing_svg"] = True
        result["components"]["safety"] = 0.0
        return result

    root, parse_error = su.parse_svg_xml(extracted)
    valid_xml = root is not None
    has_svg_root = bool(valid_xml and su.local_name(root.tag) == "svg")
    viewbox_ok = bool(valid_xml and has_svg_root and su.viewbox_ok(root))

    if parse_error:
        reasons.append(f"xml parse error: {parse_error}")
    if valid_xml and not has_svg_root:
        reasons.append("root element is not svg")

    drawing_elements = 0
    visible_elements = 0
    tags: list[str] = []
    visible_elems: list = []

    if valid_xml and has_svg_root:
        for el, ancestors in su.iter_with_ancestors(root):
            tag = su.local_name(el.tag)
            tags.append(tag)
            if tag in su.DRAWING_TAGS and not any(a in su.NON_VISIBLE_ANCESTORS for a in ancestors):
                drawing_elements += 1
        visible_elems = su.collect_visible_drawing_elements(root)
        visible_elements = len(visible_elems)
        if visible_elements == 0:
            reasons.append("no visible drawing elements")
        if not viewbox_ok:
            reasons.append("viewBox is not 0 0 256 256")
        # 越界检查
        oob = sum(1 for el in visible_elems if su.severely_out_of_bounds(el))
        if oob:
            reasons.append(f"{oob} elements severely out of bounds")

    components = {
        "validity": _score_validity(valid_xml, has_closing, has_svg_root, reasons),
        "structure": _score_structure(valid_xml, has_svg_root, drawing_elements, tags),
        "canvas": 1.0 if viewbox_ok else 0.0,
        "visibility": _score_visibility(visible_elements, drawing_elements),
        "prompt_alignment": _score_prompt_alignment(prompt, tags, visible_elements),
        "color_alignment": _score_color_alignment(prompt, extracted),
        "safety": 1.0,
        "anti_degeneracy": _score_anti_degeneracy(extracted, visible_elems, tags, reasons),
    }

    # 硬门槛：无效 SVG 不能靠颜色/关键词拿高分
    hard_fail = (not valid_xml) or (not has_svg_root) or (not has_closing) or visible_elements == 0
    if hard_fail:
        for key in ("prompt_alignment", "color_alignment", "anti_degeneracy"):
            components[key] = min(components[key], 0.15)
        if not valid_xml or not has_svg_root or not has_closing:
            components["validity"] = min(components["validity"], 0.1)
            reward = min(0.15, sum(WEIGHTS[k] * components[k] for k in WEIGHTS))
        else:
            # 空图元但 XML 合法
            reward = min(0.35, sum(WEIGHTS[k] * components[k] for k in WEIGHTS))
    else:
        reward = sum(WEIGHTS[k] * components[k] for k in WEIGHTS)
        if any("out of bounds" in r for r in reasons):
            reward *= 0.7
            reasons.append("penalized for out-of-bounds geometry")

    reward = float(max(0.0, min(1.0, reward)))
    return {
        "reward": reward,
        "valid_xml": valid_xml,
        "has_svg_root": has_svg_root,
        "has_closing_svg": has_closing,
        "viewbox_ok": viewbox_ok,
        "drawing_elements": drawing_elements,
        "visible_elements": visible_elements,
        "components": {k: round(float(v), 6) for k, v in components.items()},
        "reasons": reasons,
    }


def compute_reward(
    prompt: str,
    svg_text: str,
    return_details: bool = False,
):
    """计算单条 SVG 输出的代理奖励。"""
    details = evaluate_svg(prompt, svg_text)
    if return_details:
        return details["reward"], details
    return details["reward"]


def _score_validity(valid_xml: bool, has_closing: bool, has_svg_root: bool, reasons: list[str]) -> float:
    if not has_closing:
        return 0.0
    if not valid_xml:
        return 0.1
    if not has_svg_root:
        return 0.2
    return 1.0


def _score_structure(valid_xml: bool, has_svg_root: bool, drawing_elements: int, tags: list[str]) -> float:
    if not valid_xml or not has_svg_root:
        return 0.0
    score = 0.4
    if drawing_elements >= 1:
        score += 0.4
    if "defs" in tags or drawing_elements >= 3:
        score += 0.2
    return min(1.0, score)


def _score_visibility(visible_elements: int, drawing_elements: int) -> float:
    if visible_elements <= 0:
        return 0.0
    if visible_elements == 1:
        return 0.6
    if visible_elements <= 4:
        return 0.85
    if visible_elements <= 40:
        return 1.0
    # 过多可能刷量
    return 0.7


def _score_prompt_alignment(prompt: str, tags: list[str], visible_elements: int) -> float:
    if visible_elements <= 0:
        return 0.0
    text = (prompt or "").lower()
    tag_set = set(tags)
    expected: set[str] = set()
    matched = 0
    total = 0
    for word, allowed in SHAPE_HINTS.items():
        if re.search(rf"\b{re.escape(word)}\b", text):
            total += 1
            expected |= allowed
            if tag_set & allowed:
                matched += 1
    if total == 0:
        # 无明确形状词时，有可见图元给中性分
        return 0.6
    return matched / total


def _score_color_alignment(prompt: str, svg_text: str) -> float:
    prompt_hex = su.extract_prompt_hex_colors(prompt)
    svg_colors = su.collect_colors(svg_text)
    prompt_lower = (prompt or "").lower()

    word_hits = []
    for word, aliases in COLOR_WORDS.items():
        if re.search(rf"\b{re.escape(word)}\b", prompt_lower):
            word_hits.append(word)
    for cn, en in CN_COLOR_WORDS.items():
        if cn in (prompt or ""):
            word_hits.append(en)

    checks = 0
    hits = 0
    for hex_color in prompt_hex:
        checks += 1
        if hex_color in svg_colors or any(hex_color == c for c in svg_colors):
            hits += 1
        else:
            # 宽松：比较前缀
            if any(c.startswith(hex_color[:4]) for c in svg_colors if c.startswith("#")):
                hits += 0.5

    for word in word_hits:
        checks += 1
        aliases = {su.normalize_hex(a) if a.startswith("#") else a for a in COLOR_WORDS.get(word, set())}
        aliases.add(word)
        if svg_colors & aliases:
            hits += 1
        elif any(a.lstrip("#")[:3] in "".join(svg_colors) for a in aliases if a.startswith("#") and len(a) >= 4):
            hits += 0.5

    if checks == 0:
        # 无颜色约束时，存在合理配色即可
        if len(svg_colors) == 0:
            return 0.4
        if len(svg_colors) > 25:
            return 0.3
        return 0.7

    ratio = hits / checks
    if len(svg_colors) > 30:
        ratio *= 0.7
    return float(max(0.0, min(1.0, ratio)))


def _score_anti_degeneracy(
    svg_text: str,
    visible_elems: list,
    tags: list[str],
    reasons: list[str],
) -> float:
    score = 1.0
    if len(svg_text) > 12000:
        score -= 0.4
        reasons.append("svg extremely long")
    if len(svg_text) < 40:
        score -= 0.3
        reasons.append("svg extremely short")

    if visible_elems:
        sigs = [su.element_signature(el) for el in visible_elems]
        counts = Counter(sigs)
        top = counts.most_common(1)[0][1] if counts else 0
        if top >= 20:
            score -= 0.6
            reasons.append("repeated identical elements")
        elif top >= 10:
            score -= 0.3
            reasons.append("many duplicated elements")

    # 仅一个与 prompt 无关的固定矩形：在 alignment 里处理；这里惩罚全相同
    if len(set(tags)) == 1 and tags and tags[0] == "rect" and len(visible_elems) == 1:
        score -= 0.1

    return float(max(0.0, min(1.0, score)))
