"""Step 4: Extract lecture premise and learning objectives from slide descriptions (Claude → JSON)."""

from __future__ import annotations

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
    "You are an expert at analyzing lecture content and extracting the core premise "
    "and learning objectives. Return ONLY valid JSON."
)

USER_PROMPT_TEMPLATE = """Below is the full content of slide_description.json for a lecture deck (JSON array of per-slide descriptions).

---
{slide_descriptions_json}
---

Analyze this material and return a single JSON object with exactly these keys:

- thesis (string): the central argument or main point of the lecture
- scope (string): what the lecture covers and what it excludes
- learning_objectives (array of strings): what students should understand after the lecture
- target_audience (string): who this lecture is designed for
- prerequisites (array of strings): what students should already know
- key_themes (array of strings): the major themes threaded throughout
- topic_summary (string): a 2-3 sentence summary of the lecture topic

Return only the JSON object, with no markdown fences or other text."""


def generate_premise(slide_descriptions_path: str, project_dir: str) -> dict:
    """
    Read slide descriptions, call Claude for premise/learning goals, write ``premise.json``
    under ``project_dir``, and return the parsed dict.
    """
    load_dotenv()
    if not os.getenv("ANTHROPIC_API_KEY"):
        raise RuntimeError(
            "ANTHROPIC_API_KEY is not set. Add it to a .env file or the environment."
        )

    desc_path = Path(slide_descriptions_path)
    if not desc_path.is_file():
        raise FileNotFoundError(f"Slide descriptions not found: {slide_descriptions_path}")

    raw_slides = desc_path.read_text(encoding="utf-8", errors="replace")
    try:
        slides_data = json.loads(raw_slides)
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON in {slide_descriptions_path}: {e}") from e

    slide_descriptions_json = json.dumps(slides_data, indent=2, ensure_ascii=False)
    user_message = USER_PROMPT_TEMPLATE.format(
        slide_descriptions_json=slide_descriptions_json
    )

    client = anthropic.Anthropic()
    logger.info("Calling Claude (%s) for lecture premise…", MODEL)
    message = client.messages.create(
        model=MODEL,
        max_tokens=8192,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_message}],
    )

    text_parts: list[str] = []
    for block in message.content:
        if block.type == "text":
            text_parts.append(block.text)
    raw_response = "".join(text_parts)

    data = parse_json_response(raw_response)

    project = Path(project_dir)
    out_file = project / "premise.json"
    out_file.write_text(
        json.dumps(data, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    logger.info("Wrote premise to %s", out_file.resolve())

    return data
