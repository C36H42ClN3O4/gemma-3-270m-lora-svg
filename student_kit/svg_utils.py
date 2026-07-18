"""SVG 提取与轻量解析工具。"""

from __future__ import annotations

import re
from typing import Optional
from xml.etree import ElementTree as ET

SVG_BLOCK_RE = re.compile(r"<svg\b[^>]*>.*?</svg\s*>", re.IGNORECASE | re.DOTALL)
HEX_COLOR_RE = re.compile(r"#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{6})\b")
STYLE_COLOR_RE = re.compile(
    r"(?:fill|stroke|stop-color)\s*:\s*([^;}\s]+)",
    re.IGNORECASE,
)
EVENT_ATTR_RE = re.compile(r"\bon\w+\s*=", re.IGNORECASE)
EXTERNAL_URL_RE = re.compile(r"(?:https?://|javascript:|data:)", re.IGNORECASE)

DRAWING_TAGS = {
    "path",
    "circle",
    "ellipse",
    "rect",
    "line",
    "polyline",
    "polygon",
    "text",
}
CONTAINER_TAGS = {"g", "svg", "a"}
NON_VISIBLE_ANCESTORS = {"defs", "clippath", "mask", "marker", "pattern", "symbol"}


def local_name(tag: str) -> str:
    if "}" in tag:
        return tag.rsplit("}", 1)[-1].lower()
    return tag.lower()


def extract_svg(text: str) -> Optional[str]:
    """提取第一个完整 <svg>...</svg>，不做自动修复。"""
    if not isinstance(text, str) or not text.strip():
        return None
    match = SVG_BLOCK_RE.search(text)
    if not match:
        return None
    return match.group(0).strip()


def parse_svg_xml(svg_text: str) -> tuple[Optional[ET.Element], Optional[str]]:
    """尝试解析 SVG XML，返回 (root, error)。"""
    try:
        root = ET.fromstring(svg_text)
        return root, None
    except ET.ParseError as exc:
        return None, str(exc)


def get_attr(element: ET.Element, *names: str) -> Optional[str]:
    attrs = {k.lower(): v for k, v in element.attrib.items()}
    for name in names:
        if name.lower() in attrs:
            return attrs[name.lower()]
    return None


def parse_viewbox(value: Optional[str]) -> Optional[tuple[float, float, float, float]]:
    if not value:
        return None
    parts = re.split(r"[\s,]+", value.strip())
    if len(parts) != 4:
        return None
    try:
        return tuple(float(p) for p in parts)  # type: ignore[return-value]
    except ValueError:
        return None


def viewbox_ok(root: ET.Element) -> bool:
    vb = parse_viewbox(get_attr(root, "viewBox", "viewbox"))
    if vb is None:
        return False
    min_x, min_y, width, height = vb
    return abs(min_x) < 1e-6 and abs(min_y) < 1e-6 and abs(width - 256) < 1e-3 and abs(height - 256) < 1e-3


def style_dict(style: Optional[str]) -> dict[str, str]:
    if not style:
        return {}
    out: dict[str, str] = {}
    for part in style.split(";"):
        if ":" not in part:
            continue
        key, value = part.split(":", 1)
        out[key.strip().lower()] = value.strip()
    return out


def is_hidden(element: ET.Element) -> bool:
    style = style_dict(get_attr(element, "style"))
    display = (get_attr(element, "display") or style.get("display") or "").lower()
    visibility = (get_attr(element, "visibility") or style.get("visibility") or "").lower()
    opacity_raw = get_attr(element, "opacity") or style.get("opacity") or "1"
    try:
        opacity = float(opacity_raw)
    except ValueError:
        opacity = 1.0
    return display == "none" or visibility == "hidden" or opacity <= 0.0


def has_visible_paint(element: ET.Element) -> bool:
    style = style_dict(get_attr(element, "style"))
    fill = (get_attr(element, "fill") or style.get("fill") or "#000000").strip().lower()
    stroke = (get_attr(element, "stroke") or style.get("stroke") or "none").strip().lower()
    stroke_width = get_attr(element, "stroke-width") or style.get("stroke-width") or "1"
    try:
        sw = float(re.findall(r"[-+]?\d*\.?\d+", stroke_width)[0]) if re.search(r"\d", stroke_width) else 1.0
    except (ValueError, IndexError):
        sw = 1.0
    fill_ok = fill not in {"none", "transparent"}
    stroke_ok = stroke not in {"none", "transparent"} and sw > 0
    return fill_ok or stroke_ok


def zero_geometry(element: ET.Element) -> bool:
    tag = local_name(element.tag)
    try:
        if tag in {"circle"}:
            return float(get_attr(element, "r") or "0") <= 0
        if tag == "ellipse":
            return float(get_attr(element, "rx") or "0") <= 0 or float(get_attr(element, "ry") or "0") <= 0
        if tag == "rect":
            return float(get_attr(element, "width") or "0") <= 0 or float(get_attr(element, "height") or "0") <= 0
        if tag == "line":
            x1 = float(get_attr(element, "x1") or "0")
            y1 = float(get_attr(element, "y1") or "0")
            x2 = float(get_attr(element, "x2") or "0")
            y2 = float(get_attr(element, "y2") or "0")
            return x1 == x2 and y1 == y2
    except ValueError:
        return False
    return False


def collect_numeric_attrs(element: ET.Element) -> list[float]:
    values: list[float] = []
    for key, raw in element.attrib.items():
        k = key.lower()
        if k in {
            "x",
            "y",
            "x1",
            "y1",
            "x2",
            "y2",
            "cx",
            "cy",
            "r",
            "rx",
            "ry",
            "width",
            "height",
        }:
            try:
                values.append(float(raw))
            except ValueError:
                continue
        if k == "points":
            for token in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", raw):
                values.append(float(token))
        if k == "d":
            for token in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", raw):
                values.append(float(token))
    return values


def severely_out_of_bounds(element: ET.Element) -> bool:
    nums = collect_numeric_attrs(element)
    if not nums:
        return False
    # 允许少量负坐标 / 超界装饰；极端越界判失败
    return any(abs(v) > 2000 for v in nums)


def iter_with_ancestors(root: ET.Element):
    stack: list[tuple[ET.Element, list[str]]] = [(root, [])]
    while stack:
        node, ancestors = stack.pop()
        yield node, ancestors
        child_ancestors = ancestors + [local_name(node.tag)]
        for child in list(node)[::-1]:
            stack.append((child, child_ancestors))


def collect_visible_drawing_elements(root: ET.Element) -> list[ET.Element]:
    visible: list[ET.Element] = []
    for element, ancestors in iter_with_ancestors(root):
        tag = local_name(element.tag)
        if tag not in DRAWING_TAGS:
            continue
        if any(a in NON_VISIBLE_ANCESTORS for a in ancestors):
            continue
        if is_hidden(element):
            continue
        if zero_geometry(element):
            continue
        if not has_visible_paint(element):
            continue
        visible.append(element)
    return visible


def collect_colors(text: str) -> set[str]:
    colors: set[str] = set()
    for match in HEX_COLOR_RE.findall(text or ""):
        colors.add(normalize_hex(match))
    for match in STYLE_COLOR_RE.findall(text or ""):
        value = match.strip().lower()
        if value.startswith("#"):
            colors.add(normalize_hex(value))
        elif value not in {"none", "transparent", "currentcolor"}:
            colors.add(value)
    # 常见命名色属性
    for name in (
        "black",
        "white",
        "red",
        "green",
        "blue",
        "yellow",
        "orange",
        "purple",
        "pink",
        "gray",
        "grey",
        "gold",
        "navy",
        "teal",
        "coral",
        "cream",
        "brown",
    ):
        if re.search(rf"(?:fill|stroke|stop-color)\s*=\s*[\"']?{name}\b", text or "", re.I):
            colors.add(name)
    return colors


def normalize_hex(color: str) -> str:
    c = color.strip().lower()
    if re.fullmatch(r"#[0-9a-f]{3}", c):
        return "#" + "".join(ch * 2 for ch in c[1:])
    return c


def extract_prompt_hex_colors(prompt: str) -> set[str]:
    return {normalize_hex(m) for m in HEX_COLOR_RE.findall(prompt or "")}


def has_dangerous_content(text: str) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    lower = (text or "").lower()
    if "<script" in lower:
        reasons.append("contains <script>")
    if "<foreignobject" in lower:
        reasons.append("contains <foreignObject>")
    if EVENT_ATTR_RE.search(text or ""):
        reasons.append("contains event handler attribute")
    if "javascript:" in lower:
        reasons.append("contains javascript: URL")
    # 外部资源：允许 url(#id)
    for match in re.finditer(r"(?:href|xlink:href|src)\s*=\s*[\"']([^\"']+)[\"']", text or "", re.I):
        href = match.group(1).strip()
        if href.startswith("#"):
            continue
        if EXTERNAL_URL_RE.search(href) or href.startswith("//"):
            reasons.append(f"external resource: {href[:80]}")
    for match in re.finditer(r"url\(\s*([^\)]+)\s*\)", text or "", re.I):
        target = match.group(1).strip().strip("'\"")
        if target.startswith("#"):
            continue
        if EXTERNAL_URL_RE.search(target):
            reasons.append(f"external url(): {target[:80]}")
    return bool(reasons), reasons


def element_signature(element: ET.Element) -> str:
    tag = local_name(element.tag)
    attrs = sorted((k.lower(), v) for k, v in element.attrib.items())
    return f"{tag}|{attrs}"
