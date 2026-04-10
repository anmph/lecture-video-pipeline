"""Multi-stage agents for PDF slide deck → narrated lecture video pipeline."""

from __future__ import annotations

import json
import re
from typing import Any

try:
    from json_repair import repair_json as _json_repair
except ImportError:
    _json_repair = None

__all__ = ["parse_json_response"]


def _strip_markdown_fences(text: str) -> str:
    """Remove a leading/trailing ``` or ```json ... ``` wrapper if present."""
    t = text.strip()
    i = t.find("```")
    if i == -1:
        return t
    j = t.find("```", i + 3)
    if j == -1:
        return t
    inner = t[i + 3 : j]
    inner = inner.lstrip()
    if inner.lower().startswith("json"):
        inner = inner[4:].lstrip("\n\r \t")
    return inner.strip()


def _first_balanced_block(text: str, open_ch: str, close_ch: str) -> str | None:
    """Return the first balanced {...} or [...] substring, respecting strings and escapes."""
    start = text.find(open_ch)
    if start == -1:
        return None
    depth = 0
    i = start
    n = len(text)
    in_string = False
    string_quote: str | None = None
    escape = False
    while i < n:
        c = text[i]
        if in_string:
            if escape:
                escape = False
            elif c == "\\":
                escape = True
            elif c == string_quote:
                in_string = False
                string_quote = None
            i += 1
            continue
        if c in ('"', "'"):
            in_string = True
            string_quote = c
            i += 1
            continue
        if c == open_ch:
            depth += 1
        elif c == close_ch:
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
        i += 1
    return None


def _try_regex_object(text: str) -> str | None:
    """Fallback: first {...} via regex (non-ideal for nested edge cases)."""
    m = re.search(r"\{[\s\S]*\}", text)
    return m.group(0) if m else None


def parse_json_response(text: str) -> dict:
    """
    Parse a JSON object from a Claude text response: try raw text, fence-stripped text,
    then the first balanced ``{...}`` slice, then a regex ``{...}`` fallback.
    Does not use ``[...]`` extraction (avoids matching an inner array like ``filler_words``).
    On failure, raises ``ValueError`` including the first 500 characters for debugging.
    """
    raw = text if text is not None else ""
    preview = raw.strip()[:500]

    def _fail(exc: BaseException | None = None) -> None:
        msg = (
            "Could not parse JSON object from model response. "
            f"First 500 characters:\n{preview!r}"
        )
        if exc is not None:
            raise ValueError(msg) from exc
        raise ValueError(msg)

    candidates: list[str] = []
    seen: set[str] = set()

    def _add(s: str) -> None:
        s = (s or "").strip()
        if s and s not in seen:
            seen.add(s)
            candidates.append(s)

    t = raw.strip()
    _add(t)
    _add(_strip_markdown_fences(t))
    _add(_strip_markdown_fences(raw))

    for substr in (t, _strip_markdown_fences(t)):
        blk = _first_balanced_block(substr, "{", "}")
        if blk:
            _add(blk)

    rx = _try_regex_object(t)
    if rx:
        _add(rx)
    rx2 = _try_regex_object(_strip_markdown_fences(t))
    if rx2:
        _add(rx2)

    last_error: Exception | None = None
    for cand in candidates:
        try:
            parsed: Any = json.loads(cand)
        except json.JSONDecodeError as e:
            last_error = e
            continue
        if isinstance(parsed, dict):
            return parsed
        last_error = ValueError(
            f"Top-level JSON must be an object, got {type(parsed).__name__}"
        )

    if _json_repair is not None:
        for source in (t, _strip_markdown_fences(t), raw.strip()):
            if not source.strip():
                continue
            try:
                obj = _json_repair(source, return_objects=True, strict=False)
            except Exception:
                continue
            if isinstance(obj, dict):
                return obj
            blk = _first_balanced_block(source, "{", "}")
            if blk:
                try:
                    obj = _json_repair(blk, return_objects=True, strict=False)
                except Exception:
                    continue
                if isinstance(obj, dict):
                    return obj

    _fail(last_error)
