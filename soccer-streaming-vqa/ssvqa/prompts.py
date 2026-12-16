"""Prompt builders shared by the text-only and video answerers."""
from __future__ import annotations

from .data import Question

LETTERS = "ABCD"

SYSTEM = (
    "You are a soccer analyst answering multiple-choice questions about a match broadcast "
    "while it is being played. Answer with a single letter."
)


def fmt_clock(ms: int, half: int) -> str:
    s = ms // 1000
    return f"{'first' if half == 1 else 'second'} half, {s // 60:02d}:{s % 60:02d}"


def mc_block(q: Question) -> str:
    lines = [f"Current match time: {fmt_clock(q.position_ms, q.half)}", f"Question: {q.text}"]
    for letter, opt in zip(LETTERS, q.options):
        lines.append(f"{letter}. {opt['text']}")
    lines.append("Answer with the letter of the correct option.")
    return "\n".join(lines)
