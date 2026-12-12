"""Typing numbers into the page.

Browsers give a native number box odd behaviour: the scroll wheel changes the
value, the caret jumps, and the box can grab the pointer. The app uses plain
text boxes instead and reads the numbers itself with the helpers here.
"""
from __future__ import annotations


def format_number(value: float, integer: bool = False) -> str:
    """Show a number the way a person would type it: 1,200,000 or 0.25."""
    if integer:
        return f"{int(round(value)):,}" if abs(value) >= 10_000 else str(int(round(value)))
    if float(value) == int(float(value)):
        return f"{int(value):,}"
    return f"{float(value):,.2f}"        # cents only when there are some


def parse_number(text: str, integer: bool = False, lo: float | None = None,
                 hi: float | None = None) -> tuple[float | int | None, str | None]:
    """Turn what was typed into a number. Returns (value, None) or (None, message)."""
    cleaned = str(text).strip().replace(",", "").replace("$", "").replace("%", "").replace(" ", "")
    if cleaned == "":
        return None, "Type a number."
    try:
        value = float(cleaned)
    except ValueError:
        return None, "That is not a number."
    if value != value or value in (float("inf"), float("-inf")):
        return None, "That is not a number."
    if integer:
        if value != int(value):
            return None, "Use a whole number."
        value = int(value)
    if lo is not None and value < lo:
        return None, f"Must be at least {format_number(lo, integer)}."
    if hi is not None and value > hi:
        return None, f"Must be at most {format_number(hi, integer)}."
    return value, None
