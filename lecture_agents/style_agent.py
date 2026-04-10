"""Step 1: Infer instructor speaking style from a lecture transcript (Claude → JSON)."""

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

SYSTEM_PROMPT = """You analyze an instructor's speaking style from a lecture transcript.
Return ONLY valid JSON. Do not include markdown code fences, backticks, or any text before or after the JSON.
Inside every JSON string value, escape double quotes as \\" and do not use raw line breaks inside strings."""

USER_PROMPT_TEMPLATE = """Analyze the following lecture transcript and produce a single JSON object with exactly these keys (all string values except filler_words, which is an array of strings):

- tone: overall tone (e.g. this instructor is very casual, like a Twitch streamer mixed with a professor)
- pacing: how they pace their delivery (e.g. lots of tangents, digressions, circling back)
- filler_words: list of filler words/phrases they use (e.g. "like", "right?", "you know", "yo", "bro", "um", "uh", "okay", "cool")
- framing_style: how they introduce and frame ideas (e.g. uses real-world analogies, pop culture, relatable scenarios)
- vocabulary_level: complexity of language used
- humor_style: any humor patterns (e.g. self-deprecating, roasting students gently, absurd examples)
- transition_patterns: how they move between topics
- catchphrases: recurring phrases or verbal tics
- explanation_style: how they break down concepts (e.g. uses food analogies, simplified metaphors, "so basically...")
- audience_engagement: how they address/involve the audience (e.g. reads chat like Twitch, calls on people, jokes)
- personality_traits: overall personality that comes through (e.g. energetic, irreverent, encouraging)

Transcript:

---
{transcript}
---

Return only the JSON object."""


def generate_style(transcript_path: str, output_path: str = "style.json") -> dict:
    load_dotenv()

    path = Path(transcript_path)
    if not path.is_file():
        raise FileNotFoundError(f"Transcript not found: {transcript_path}")

    transcript = path.read_text(encoding="utf-8", errors="replace")
    if not transcript.strip():
        raise ValueError(f"Transcript is empty: {transcript_path}")

    if not os.getenv("ANTHROPIC_API_KEY"):
        raise RuntimeError(
            "ANTHROPIC_API_KEY is not set. Add it to a .env file or the environment."
        )

    client = anthropic.Anthropic()
    user_message = USER_PROMPT_TEMPLATE.format(transcript=transcript)

    logger.info("Calling Claude (%s) for style analysis…", MODEL)
    message = client.messages.create(
        model=MODEL,
        max_tokens=8192,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_message}],
    )

    text_parts = []
    for block in message.content:
        if block.type == "text":
            text_parts.append(block.text)
    raw_response = "".join(text_parts)

    data = parse_json_response(raw_response)

    out = Path(output_path)
    out.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Wrote style profile to %s", out.resolve())

    return data
