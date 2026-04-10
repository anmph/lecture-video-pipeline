"""Step 6: Generate per-slide spoken narration from style, premise, arc, descriptions, and slide images."""

from __future__ import annotations

import base64
import json
import logging
import os
from pathlib import Path

import anthropic
from dotenv import load_dotenv

from . import parse_json_response

logger = logging.getLogger(__name__)

MODEL = "claude-sonnet-4-20250514"

SYSTEM_PROMPT = (
    "You are a lecture narration writer. You write spoken narration scripts that an instructor "
    "would say while presenting each slide. You must match the instructor's speaking style "
    "exactly as described in the style profile. The narration should sound natural and spoken, "
    "not written — include filler words, casual phrasing, and the instructor's verbal tics as "
    "described in the style profile. Do NOT include stage directions, timestamps, or formatting — "
    "just the raw spoken words. "
    "Return ONLY valid JSON. Do not include markdown code fences, backticks, or any text before or after the JSON."
)

FALLBACK_NARRATION = "Let's move on to the next topic."

USER_PROMPT_TEMPLATE = """## Instructor style profile (style.json)

{style_json}

## Lecture premise (premise.json)

{premise_json}

## Lecture arc (arc.json)

{arc_json}

## All slide descriptions (slide_description.json)

{slide_descriptions_json}

## Narrations for previous slides (JSON array; empty if this is the first slide)

Each item has slide_number and narration (spoken words only).

{previous_narrations_json}

---

## Arc phase for THIS slide

{arc_phase_section}

## Current slide

- Slide number: {slide_num} of {total_slides}
- Title (from description): {slide_title}
- Content summary (from description): {content_summary}

{title_slide_instruction}

The attached image is the actual slide as shown to students. Use it together with the description.

Return a single JSON object with exactly these keys:
- slide_number (integer): {slide_num}
- narration (string): the full spoken narration for this slide only, matching the instructor style

Return only the JSON object, no markdown fences or other text."""

TITLE_SLIDE_INSTRUCTION = """
## Title slide (slide 1) requirement

This is the title slide. The narration MUST include the speaker introducing themselves as **Professor Tauhid Zaman** and giving a short summary of what the lecture topic is about (aligned with the premise and this slide).
"""


def _normalize_range_dashes(s: str) -> str:
    return (
        s.replace("\u2013", "-")
        .replace("\u2014", "-")
        .replace(" ", "")
        .strip()
    )


def _slide_in_range(slide_num: int, slide_range: str) -> bool:
    if not slide_range or not str(slide_range).strip():
        return False
    raw = _normalize_range_dashes(str(slide_range))
    if "-" in raw:
        parts = raw.split("-", 1)
        try:
            lo, hi = int(parts[0]), int(parts[1])
        except ValueError:
            return False
        return lo <= slide_num <= hi
    try:
        return slide_num == int(raw)
    except ValueError:
        return False


def _arc_phase_section_for_slide(arc: dict, slide_num: int) -> str:
    phases = arc.get("phases")
    if not isinstance(phases, list):
        phases = []
    matches: list[dict] = []
    for p in phases:
        if not isinstance(p, dict):
            continue
        sr = p.get("slide_range", "")
        if _slide_in_range(slide_num, str(sr)):
            matches.append(p)
    if not matches:
        return (
            "No arc phase explicitly covers this slide number in `slide_range` fields. "
            "Infer energy and purpose from `overall_flow`, `narrative_thread`, and the premise."
        )
    blocks = []
    for p in matches:
        name = p.get("phase_name", "(unnamed phase)")
        sr = p.get("slide_range", "")
        purpose = p.get("purpose", "")
        energy = p.get("energy_level", "")
        ideas = p.get("key_ideas", [])
        if not isinstance(ideas, list):
            ideas = []
        ideas_txt = "\n".join(f"- {x}" for x in ideas) if ideas else "(none listed)"
        blocks.append(
            f"**Phase:** {name}\n"
            f"**Slide range:** {sr}\n"
            f"**Purpose:** {purpose}\n"
            f"**Energy level:** {energy}\n"
            f"**Key ideas in this phase:**\n{ideas_txt}"
        )
    return "\n\n".join(blocks)


def _image_block_from_png(path: Path) -> dict:
    data = path.read_bytes()
    b64 = base64.b64encode(data).decode("utf-8")
    return {
        "type": "image",
        "source": {
            "type": "base64",
            "media_type": "image/png",
            "data": b64,
        },
    }


def generate_narrations(project_dir: str, style_path: str = "style.json") -> list[dict]:
    """
    Read style, premise, arc, and slide descriptions; for each slide call Claude (vision + context)
    to produce narration. Writes ``slide_description_narration.json`` under ``project_dir`` and
    returns that combined list (slide_number, title, description, narration per row).
    """
    load_dotenv()
    if not os.getenv("ANTHROPIC_API_KEY"):
        raise RuntimeError(
            "ANTHROPIC_API_KEY is not set. Add it to a .env file or the environment."
        )

    project = Path(project_dir)
    style_p = Path(style_path)
    premise_p = project / "premise.json"
    arc_p = project / "arc.json"
    slides_p = project / "slide_images"
    desc_p = project / "slide_description.json"
    out_p = project / "slide_description_narration.json"

    if not style_p.is_file():
        raise FileNotFoundError(f"Style file not found: {style_path}")
    if not premise_p.is_file():
        raise FileNotFoundError(f"Premise not found: {premise_p}")
    if not arc_p.is_file():
        raise FileNotFoundError(f"Arc not found: {arc_p}")
    if not desc_p.is_file():
        raise FileNotFoundError(f"Slide descriptions not found: {desc_p}")

    style_data = json.loads(style_p.read_text(encoding="utf-8", errors="replace"))
    premise_data = json.loads(premise_p.read_text(encoding="utf-8", errors="replace"))
    arc_data = json.loads(arc_p.read_text(encoding="utf-8", errors="replace"))
    slide_descriptions = json.loads(desc_p.read_text(encoding="utf-8", errors="replace"))
    if not isinstance(slide_descriptions, list) or not slide_descriptions:
        raise ValueError(f"Expected non-empty JSON array in {desc_p}")

    style_json = json.dumps(style_data, indent=2, ensure_ascii=False)
    premise_json = json.dumps(premise_data, indent=2, ensure_ascii=False)
    arc_json = json.dumps(arc_data, indent=2, ensure_ascii=False)
    slide_descriptions_json = json.dumps(slide_descriptions, indent=2, ensure_ascii=False)

    by_num: dict[int, dict] = {}
    for d in slide_descriptions:
        if not isinstance(d, dict):
            continue
        sn = d.get("slide_number")
        if isinstance(sn, int):
            by_num[sn] = d
    if not by_num:
        raise ValueError("No valid slide_number entries in slide descriptions")

    ordered_nums = sorted(by_num.keys())
    total_slides = max(ordered_nums)

    client = anthropic.Anthropic()
    narration_by_slide: dict[int, str] = {}

    for slide_num in ordered_nums:
        logger.info("Narrating slide %s/%s…", slide_num, total_slides)
        desc = by_num[slide_num]
        slide_title = (desc.get("title") or "") if isinstance(desc.get("title"), str) else ""
        content_summary = (
            (desc.get("content_summary") or "")
            if isinstance(desc.get("content_summary"), str)
            else ""
        )

        previous = [
            {"slide_number": sn, "narration": narration_by_slide[sn]}
            for sn in ordered_nums
            if sn < slide_num and sn in narration_by_slide
        ]
        previous_narrations_json = json.dumps(previous, indent=2, ensure_ascii=False)

        arc_phase_section = _arc_phase_section_for_slide(arc_data, slide_num)
        title_slide_instruction = (
            TITLE_SLIDE_INSTRUCTION.strip() if slide_num == 1 else ""
        )

        text_prompt = USER_PROMPT_TEMPLATE.format(
            style_json=style_json,
            premise_json=premise_json,
            arc_json=arc_json,
            slide_descriptions_json=slide_descriptions_json,
            previous_narrations_json=previous_narrations_json,
            arc_phase_section=arc_phase_section,
            slide_num=slide_num,
            total_slides=total_slides,
            slide_title=slide_title or "(none)",
            content_summary=content_summary or "(none)",
            title_slide_instruction=title_slide_instruction,
        )

        png_path = slides_p / f"slide_{slide_num:03d}.png"
        try:
            if not png_path.is_file():
                raise FileNotFoundError(f"Slide image not found: {png_path}")
            message = client.messages.create(
                model=MODEL,
                max_tokens=8192,
                system=SYSTEM_PROMPT,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            _image_block_from_png(png_path),
                            {"type": "text", "text": text_prompt},
                        ],
                    }
                ],
            )
            text_parts: list[str] = []
            for block in message.content:
                if block.type == "text":
                    text_parts.append(block.text)
            raw = "".join(text_parts)
            parsed = parse_json_response(raw)
            narr = parsed.get("narration")
            if not isinstance(narr, str) or not narr.strip():
                raise ValueError("Missing or empty narration in model response")
            narration_by_slide[slide_num] = narr.strip()
        except Exception as e:
            logger.error(
                "Narration failed for slide %s: %s", slide_num, e, exc_info=True
            )
            narration_by_slide[slide_num] = FALLBACK_NARRATION

    combined: list[dict] = []
    for slide_num in ordered_nums:
        d = by_num[slide_num]
        title = d.get("title") if isinstance(d.get("title"), str) else ""
        description = (
            d.get("content_summary") if isinstance(d.get("content_summary"), str) else ""
        )
        combined.append(
            {
                "slide_number": slide_num,
                "title": title or "",
                "description": description or "",
                "narration": narration_by_slide.get(slide_num, FALLBACK_NARRATION),
            }
        )

    out_p.write_text(
        json.dumps(combined, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    logger.info("Wrote %s narrations to %s", len(combined), out_p.resolve())

    return combined
