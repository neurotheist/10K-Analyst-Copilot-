from __future__ import annotations

import math
from typing import Any


def safe_float(value: Any) -> float | None:
    """Return a normal Python float or None for NaN/missing values."""
    try:
        if value is None:
            return None
        f = float(value)
        if math.isnan(f) or math.isinf(f):
            return None
        return f
    except Exception:
        return None


def fmt_number(value: float | None, unit: str = "") -> str:
    if value is None:
        return "n/a"
    abs_v = abs(value)
    if abs_v >= 1_000_000:
        text = f"{value/1_000_000:.1f}T"
    elif abs_v >= 1_000:
        text = f"{value/1_000:.1f}B"
    else:
        text = f"{value:.1f}M"
    return f"{text}{unit}"


def fmt_pct(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value * 100:.1f}%"


def clean_sentence(text: str, max_len: int = 380) -> str:
    text = " ".join(str(text).split())
    if len(text) <= max_len:
        return text
    return text[: max_len - 1].rstrip() + "…"
