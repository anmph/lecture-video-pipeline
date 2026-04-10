"""Step 7: Synthesize slide narrations to MP3 via edge-tts (with chunk merge via pydub)."""

from __future__ import annotations

import asyncio
import json
import logging
import shutil
from pathlib import Path

import edge_tts
from pydub import AudioSegment

logger = logging.getLogger(__name__)

VOICE = "en-US-GuyNeural"
MAX_CHARS_PER_CHUNK = 2500
SILENT_PLACEHOLDER_MS = 800


def _chunk_text(text: str, max_chars: int = MAX_CHARS_PER_CHUNK) -> list[str]:
    text = (text or "").strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]
    chunks: list[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + max_chars, n)
        if end < n:
            slice_ = text[start:end]
            break_at = max(
                slice_.rfind(". "),
                slice_.rfind("? "),
                slice_.rfind("! "),
                slice_.rfind("\n"),
                slice_.rfind(" "),
            )
            if break_at >= max_chars // 3:
                end = start + break_at + 1
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        start = end
    return chunks


async def _synthesize_chunk(text: str, out_path: Path, voice: str) -> None:
    communicate = edge_tts.Communicate(text, voice)
    await communicate.save(str(out_path))


def _write_silent_mp3(path: Path, duration_ms: int = SILENT_PLACEHOLDER_MS) -> None:
    silent = AudioSegment.silent(duration=duration_ms)
    silent.export(str(path), format="mp3")


def _merge_mp3s(chunk_paths: list[Path], out_path: Path) -> None:
    combined = AudioSegment.empty()
    for p in chunk_paths:
        combined += AudioSegment.from_mp3(str(p))
    combined.export(str(out_path), format="mp3")


async def _synthesize_slide_to_mp3(
    narration: str,
    out_mp3: Path,
    audio_dir: Path,
    slide_num: int,
    voice: str,
) -> None:
    chunks = _chunk_text(narration)
    if not chunks:
        _write_silent_mp3(out_mp3)
        return

    tmp_files: list[Path] = []
    try:
        for i, ch in enumerate(chunks):
            tmp = audio_dir / f"_tmp_slide_{slide_num:03d}_chunk_{i}.mp3"
            await _synthesize_chunk(ch, tmp, voice)
            tmp_files.append(tmp)
        if len(tmp_files) == 1:
            if out_mp3.is_file():
                out_mp3.unlink()
            shutil.move(str(tmp_files[0]), str(out_mp3))
            tmp_files.clear()
        else:
            _merge_mp3s(tmp_files, out_mp3)
    finally:
        for p in tmp_files:
            if p.is_file():
                try:
                    p.unlink()
                except OSError:
                    pass


def generate_audio(project_dir: str, force: bool = False) -> list[str]:
    """
    Read ``slide_description_narration.json``, synthesize each ``narration`` to
    ``audio/slide_XXX.mp3`` using edge-tts. Long text is chunked, then merged with pydub.
    Skips slides whose MP3 already exists unless ``force`` is True.
    Returns paths to each slide's MP3 in slide order (as strings).
    """
    project = Path(project_dir)
    narr_path = project / "slide_description_narration.json"
    if not narr_path.is_file():
        raise FileNotFoundError(f"Narration file not found: {narr_path}")

    raw = narr_path.read_text(encoding="utf-8", errors="replace")
    items = json.loads(raw)
    if not isinstance(items, list) or not items:
        raise ValueError(f"Expected non-empty JSON array in {narr_path}")

    items = sorted(items, key=lambda x: int(x.get("slide_number", 0)))
    total = len(items)
    audio_dir = project / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    paths: list[str] = []

    for idx, row in enumerate(items, start=1):
        sn = row.get("slide_number")
        if not isinstance(sn, int):
            continue
        out_mp3 = audio_dir / f"slide_{sn:03d}.mp3"
        paths.append(str(out_mp3.resolve()))

        if out_mp3.is_file() and not force:
            logger.info(
                "Skipping audio for slide %s/%s (exists): %s",
                idx,
                total,
                out_mp3.name,
            )
            continue

        narration = row.get("narration")
        text = narration if isinstance(narration, str) else ""
        logger.info("Generating audio for slide %s/%s…", idx, total)

        try:
            asyncio.run(
                _synthesize_slide_to_mp3(text, out_mp3, audio_dir, sn, VOICE)
            )
        except Exception as e:
            logger.error(
                "Audio generation failed for slide %s: %s", sn, e, exc_info=True
            )
            try:
                _write_silent_mp3(out_mp3)
            except Exception as e2:
                logger.error(
                    "Could not write silent placeholder for slide %s: %s",
                    sn,
                    e2,
                    exc_info=True,
                )

    return paths
