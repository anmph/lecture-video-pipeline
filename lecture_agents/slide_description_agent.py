"""Step 3: Rasterize PDF slides and describe each with Claude (vision + prior context)."""

from __future__ import annotations

import base64
import json
import logging
import os
from pathlib import Path

import glob as _glob

import anthropic
from dotenv import load_dotenv
from pdf2image import convert_from_path

from . import parse_json_response

logger = logging.getLogger(__name__)


def _find_poppler_path() -> str | None:
    """
    Return the Poppler ``bin`` directory, or None if it cannot be found.

    Resolution order:
    1. ``POPPLER_PATH`` environment variable (set by user or .env)
    2. Auto-detect: look for ``Release-*/poppler-*/Library/bin`` next to cwd
       (the Windows Poppler build shipped with this project).
    """
    env_val = os.getenv("POPPLER_PATH")
    if env_val:
        return env_val

    # Search relative to the current working directory (where the script is run from)
    for pattern in (
        "Release-*/poppler-*/Library/bin",
        "poppler*/bin",
        "poppler*/Library/bin",
    ):
        matches = sorted(_glob.glob(pattern))
        if matches:
            found = str(Path(matches[-1]).resolve())
            logger.info("Auto-detected Poppler bin: %s", found)
            return found

    return None


MODEL = "claude-sonnet-4-20250514"

SYSTEM_PROMPT = """You are an expert at analyzing lecture slides. For each slide, describe its content, key points, visual elements (diagrams, charts, images, bullet points), and how it connects to prior slides in the deck.

Return ONLY valid JSON. Do not include markdown code fences, backticks, or any text before or after the JSON."""

USER_INSTRUCTIONS = """You are analyzing slide {slide_num} of {total_slides}.

Below is a JSON array of descriptions for all PREVIOUS slides (empty array if this is the first slide). Use it to understand continuity and how this slide builds on earlier material.

Previous slide descriptions (JSON array):
{previous_json}

Describe ONLY the current slide image. Return a single JSON object with exactly these keys:
- slide_number (integer): {slide_num}
- title (string): visible slide title, or empty if none
- content_summary (string): what the slide covers
- key_points (array of strings): main takeaways
- visual_elements (string): diagrams, charts, images, layout notes
- connection_to_previous (string): how this slide relates to prior slides
- speaker_notes_hint (string): what the instructor likely says about this slide

Return only the JSON object."""


def _format_previous_context(previous: list[dict]) -> str:
    """Keep full JSON for typical decks; compress older slides when many prior descriptions."""
    if len(previous) < 30:
        return json.dumps(previous, indent=2, ensure_ascii=False)
    old = previous[:-20]
    recent = previous[-20:]
    summary_lines = []
    for d in old:
        sn = d.get("slide_number", "?")
        title = (d.get("title") or "(no title)")[:120]
        summ = (d.get("content_summary") or "")[:400]
        summary_lines.append(f"Slide {sn}: {title} — {summ}")
    summary_block = "Earlier slides (abbreviated):\n" + "\n".join(summary_lines)
    recent_block = "Recent slides (full JSON):\n" + json.dumps(
        recent, indent=2, ensure_ascii=False
    )
    return summary_block + "\n\n" + recent_block


def _placeholder_description(slide_number: int, error_msg: str) -> dict:
    return {
        "slide_number": slide_number,
        "title": "",
        "content_summary": f"[Description failed — {error_msg}]",
        "key_points": [],
        "visual_elements": "",
        "connection_to_previous": "",
        "speaker_notes_hint": "",
    }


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


def generate_slide_descriptions(pdf_path: str, project_dir: str) -> list[dict]:
    """
    Rasterize ``pdf_path`` into ``project_dir/slide_images/slide_XXX.png`` (200 DPI),
    then describe each slide with Claude using prior-slide context.
    Writes ``project_dir/slide_description.json`` and returns the list of dicts.
    """
    load_dotenv()
    if not os.getenv("ANTHROPIC_API_KEY"):
        raise RuntimeError(
            "ANTHROPIC_API_KEY is not set. Add it to a .env file or the environment."
        )

    project = Path(project_dir)
    slide_dir = project / "slide_images"
    slide_dir.mkdir(parents=True, exist_ok=True)

    pdf = Path(pdf_path)
    if not pdf.is_file():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    logger.info("Rasterizing PDF at 200 DPI: %s", pdf.resolve())
    poppler_path = _find_poppler_path()
    if poppler_path:
        logger.info("Using Poppler from: %s", poppler_path)
    else:
        logger.info("Poppler path not explicitly set — relying on system PATH.")
    try:
        images = convert_from_path(str(pdf), dpi=200, poppler_path=poppler_path)
    except Exception as e:
        logger.exception("pdf2image failed (is Poppler installed?): %s", e)
        raise

    total = len(images)
    if total == 0:
        raise ValueError(f"No pages rendered from PDF: {pdf_path}")

    for idx, pil_image in enumerate(images, start=1):
        out_path = slide_dir / f"slide_{idx:03d}.png"
        pil_image.save(out_path, "PNG")
    logger.info("Saved %s slide images under %s", total, slide_dir.resolve())

    client = anthropic.Anthropic()
    descriptions: list[dict] = []

    for slide_num in range(1, total + 1):
        logger.info("Processing slide %s/%s…", slide_num, total)
        png_path = slide_dir / f"slide_{slide_num:03d}.png"
        previous = descriptions.copy()
        previous_json = _format_previous_context(previous)
        text_prompt = USER_INSTRUCTIONS.format(
            slide_num=slide_num,
            total_slides=total,
            previous_json=previous_json,
        )

        try:
            message = client.messages.create(
                model=MODEL,
                max_tokens=4096,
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
            desc = parse_json_response(raw)
            desc.setdefault("slide_number", slide_num)
            descriptions.append(desc)
        except Exception as e:
            logger.error("Slide %s failed: %s", slide_num, e, exc_info=True)
            descriptions.append(_placeholder_description(slide_num, str(e)))

    out_file = project / "slide_description.json"
    out_file.write_text(
        json.dumps(descriptions, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    logger.info("Wrote %s slide descriptions to %s", len(descriptions), out_file.resolve())

    return descriptions
