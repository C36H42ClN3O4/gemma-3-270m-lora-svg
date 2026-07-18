"""reward.py 单元测试。"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from reward import compute_reward, evaluate_svg  # noqa: E402


VALID = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256">
  <circle cx="128" cy="128" r="80" fill="#2563EB"/>
  <rect x="96" y="96" width="64" height="64" fill="#FFFFFF"/>
</svg>"""


def test_valid_complete_svg_scores_high():
    details = evaluate_svg("a blue circular logo with a square", VALID)
    assert details["valid_xml"]
    assert details["has_closing_svg"]
    assert details["viewbox_ok"]
    assert details["visible_elements"] >= 1
    assert details["reward"] >= 0.7


def test_missing_closing_svg():
    broken = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256"><circle cx="10" cy="10" r="5" fill="blue">'
    details = evaluate_svg("circle", broken)
    assert details["reward"] <= 0.15
    assert any("closing" in r or "complete" in r for r in details["reasons"])


def test_unbalanced_xml():
    broken = '<svg viewBox="0 0 256 256"><rect></svg>'
    details = evaluate_svg("rect", broken)
    assert not details["valid_xml"]
    assert details["reward"] <= 0.2


def test_empty_svg():
    svg = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256"></svg>'
    details = evaluate_svg("logo", svg)
    assert details["visible_elements"] == 0
    assert details["reward"] <= 0.35


def test_valid_circle_icon():
    svg = '<svg viewBox="0 0 256 256"><circle cx="128" cy="128" r="60" fill="#0000FF"/></svg>'
    details = evaluate_svg("a round circle orb logo", svg)
    assert details["valid_xml"]
    assert details["visible_elements"] == 1
    assert details["reward"] >= 0.55


def test_blue_prompt_with_blue_svg():
    svg = '<svg viewBox="0 0 256 256"><circle cx="128" cy="128" r="50" fill="#2563EB"/></svg>'
    details = evaluate_svg("a blue circle logo using #2563EB", svg)
    assert details["components"]["color_alignment"] >= 0.8
    assert details["reward"] >= 0.6


def test_blue_prompt_without_blue_svg():
    svg = '<svg viewBox="0 0 256 256"><circle cx="128" cy="128" r="50" fill="#FF0000"/></svg>'
    details = evaluate_svg("a blue circle logo using #2563EB", svg)
    assert details["components"]["color_alignment"] <= 0.5


def test_script_rejected():
    svg = '<svg viewBox="0 0 256 256"><script>alert(1)</script><circle cx="1" cy="1" r="2" fill="red"/></svg>'
    details = evaluate_svg("circle", svg)
    assert details["reward"] == 0.0
    assert any("script" in r.lower() for r in details["reasons"])


def test_external_image_rejected():
    svg = '<svg viewBox="0 0 256 256"><image href="https://example.com/a.png"/></svg>'
    details = evaluate_svg("logo", svg)
    assert details["reward"] == 0.0


def test_repeated_elements_penalized():
    circles = "".join(f'<circle cx="10" cy="10" r="2" fill="red"/>' for _ in range(30))
    svg = f'<svg viewBox="0 0 256 256">{circles}</svg>'
    details = evaluate_svg("red dots", svg)
    assert details["components"]["anti_degeneracy"] < 0.7
    assert any("duplicated" in r or "repeated" in r for r in details["reasons"])


def test_markdown_fenced_svg():
    wrapped = f"```svg\n{VALID}\n```"
    reward = compute_reward("blue square circle", wrapped)
    assert reward >= 0.65


def test_prose_with_embedded_svg():
    wrapped = f"Sure, here is the logo:\n{VALID}\nHope you like it."
    details = evaluate_svg("blue circular logo", wrapped)
    assert details["valid_xml"]
    assert details["reward"] >= 0.65
    assert any("extracted" in r for r in details["reasons"])


def test_missing_viewbox():
    svg = '<svg xmlns="http://www.w3.org/2000/svg"><circle cx="128" cy="128" r="40" fill="blue"/></svg>'
    details = evaluate_svg("blue circle", svg)
    assert not details["viewbox_ok"]
    assert details["components"]["canvas"] == 0.0


def test_severe_out_of_bounds():
    svg = '<svg viewBox="0 0 256 256"><circle cx="9000" cy="9000" r="40" fill="blue"/></svg>'
    details = evaluate_svg("blue circle", svg)
    assert any("out of bounds" in r for r in details["reasons"])
    assert details["reward"] < evaluate_svg("blue circle", VALID)["reward"]


def test_internal_gradient_allowed():
    svg = """<svg viewBox="0 0 256 256">
      <defs><linearGradient id="g1"><stop offset="0" stop-color="#2563EB"/><stop offset="1" stop-color="#FFFFFF"/></linearGradient></defs>
      <circle cx="128" cy="128" r="60" fill="url(#g1)"/>
    </svg>"""
    details = evaluate_svg("blue circle with gradient", svg)
    assert details["components"]["safety"] == 1.0
    assert details["visible_elements"] >= 1
    assert details["reward"] >= 0.55


def test_none_and_empty_safe():
    assert compute_reward("x", None) == 0.0
    assert compute_reward("x", "") == 0.0
    assert compute_reward("x", 123) == 0.0  # type: ignore[arg-type]


def test_compute_reward_details_tuple():
    reward, details = compute_reward("blue circle", VALID, return_details=True)
    assert reward == details["reward"]
    assert "components" in details
