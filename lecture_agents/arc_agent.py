"""Step 5: Plan narrative arc and phase structure from premise + slide descriptions (Claude → JSON)."""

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
    "You are an expert at analyzing the narrative structure and flow of lectures. "
    "You understand how great lecturers build ideas progressively, create tension, "
    "and deliver payoffs. "
    "Return ONLY valid JSON. Do not include markdown code fences, backticks, or any text before or after the JSON."
)

USER_PROMPT_TEMPLATE = """You are given the lecture premise (JSON) and the full slide descriptions (JSON array).

## premise.json

{premise_json}

## slide_description.json

{slide_descriptions_json}

Using both sources, return a single JSON object with exactly these keys:

- overall_flow (string): high-level description of how the lecture progresses
- phases (array of objects): each object must have:
  - phase_name (string): name of this phase (e.g. "Introduction", "Core Concept", "Deep Dive", "Application", "Wrap-up")
  - slide_range (string): which slides belong to this phase (e.g. "1-3")
  - purpose (string): what this phase accomplishes
  - key_ideas (array of strings): main ideas introduced in this phase
  - energy_level (string): the energy/intensity of this phase (e.g. "high", "building", "reflective")
- narrative_thread (string): the through-line that connects all phases
- climax_point (string): where the lecture reaches its most important or intense moment
- conclusion_strategy (string): how the lecture wraps up and what it leaves students with
- transitions (array of strings): how the instructor moves between phases

Return only the JSON object, with no markdown fences or other text outside it."""


def generate_arc(
    premise_path: str, slide_descriptions_path: str, project_dir: str
) -> dict:
    """
    Read premise and slide descriptions, call Claude for narrative arc, write ``arc.json``
    under ``project_dir``, and return the parsed dict.
    """
    load_dotenv()
    if not os.getenv("ANTHROPIC_API_KEY"):
        raise RuntimeError(
            "ANTHROPIC_API_KEY is not set. Add it to a .env file or the environment."
        )

    prem_path = Path(premise_path)
    if not prem_path.is_file():
        raise FileNotFoundError(f"Premise file not found: {premise_path}")

    desc_path = Path(slide_descriptions_path)
    if not desc_path.is_file():
        raise FileNotFoundError(f"Slide descriptions not found: {slide_descriptions_path}")

    premise_raw = prem_path.read_text(encoding="utf-8", errors="replace")
    slides_raw = desc_path.read_text(encoding="utf-8", errors="replace")
    try:
        premise_data = json.loads(premise_raw)
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON in {premise_path}: {e}") from e
    try:
        slides_data = json.loads(slides_raw)
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON in {slide_descriptions_path}: {e}") from e

    premise_json = json.dumps(premise_data, indent=2, ensure_ascii=False)
    slide_descriptions_json = json.dumps(slides_data, indent=2, ensure_ascii=False)
    user_message = USER_PROMPT_TEMPLATE.format(
        premise_json=premise_json,
        slide_descriptions_json=slide_descriptions_json,
    )

    client = anthropic.Anthropic()
    logger.info("Calling Claude (%s) for lecture arc…", MODEL)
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
    out_file = project / "arc.json"
    out_file.write_text(
        json.dumps(data, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    logger.info("Wrote arc to %s", out_file.resolve())

    return data
