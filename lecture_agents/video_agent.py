"""Step 8: Build per-slide video segments with ffmpeg and concat into one MP4."""

from __future__ import annotations

import json
import logging
import subprocess
from pathlib import Path

logger = logging.getLogger(__name__)


def _ffmpeg_on_path() -> bool:
    try:
        subprocess.run(
            ["ffmpeg", "-version"],
            capture_output=True,
            check=True,
            timeout=30,
        )
        subprocess.run(
            ["ffprobe", "-version"],
            capture_output=True,
            check=True,
            timeout=30,
        )
        return True
    except (FileNotFoundError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return False


def _require_ffmpeg() -> None:
    if not _ffmpeg_on_path():
        raise RuntimeError(
            "ffmpeg / ffprobe not found on PATH. Install ffmpeg and ensure it is available:\n"
            "  macOS:  brew install ffmpeg\n"
            "  Linux:  sudo apt-get update && sudo apt-get install -y ffmpeg\n"
            "  Windows: https://ffmpeg.org/download.html or winget install ffmpeg "
            "(or choco install ffmpeg)"
        )


def _ffprobe_duration_seconds(mp3_path: Path) -> float:
    r = subprocess.run(
        [
            "ffprobe",
            "-i",
            str(mp3_path),
            "-show_entries",
            "format=duration",
            "-v",
            "quiet",
            "-of",
            "csv=p=0",
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )
    line = (r.stdout or "").strip().splitlines()
    if not line:
        raise ValueError(f"No duration from ffprobe for {mp3_path}")
    return float(line[0].strip())


def _escape_concat_path(path: Path) -> str:
    # Concat demuxer: include a single quote in the path via '\'' inside the quoted path.
    return path.resolve().as_posix().replace("'", "'\\''")


def _run_ffmpeg_segment(
    png_path: Path,
    mp3_path: Path,
    duration: float,
    segment_out: Path,
) -> None:
    cmd = [
        "ffmpeg",
        "-y",
        "-loop",
        "1",
        "-i",
        str(png_path),
        "-i",
        str(mp3_path),
        "-c:v",
        "libx264",
        "-tune",
        "stillimage",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-pix_fmt",
        "yuv420p",
        "-shortest",
        "-t",
        f"{duration:.6f}",
        str(segment_out),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if r.returncode != 0:
        logger.error("ffmpeg segment stderr: %s", (r.stderr or "").strip() or "(empty)")
        raise RuntimeError(f"ffmpeg segment failed (exit {r.returncode})")


def _run_ffmpeg_concat(segments_txt: Path, final_out: Path) -> None:
    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(segments_txt),
        "-c",
        "copy",
        str(final_out),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
    if r.returncode != 0:
        logger.error("ffmpeg concat stderr: %s", (r.stderr or "").strip() or "(empty)")
        raise RuntimeError(f"ffmpeg concat failed (exit {r.returncode})")


def assemble_video(project_dir: str, pdf_path: str, force: bool = False) -> str:
    """
    For each slide, mux ``slide_images/slide_XXX.png`` with ``audio/slide_XXX.mp3`` into
    ``segment_XXX.mp4``, write ``segments.txt``, concat to ``<pdf_basename>.mp4`` in the
    project folder, then delete segment MP4s (keep ``segments.txt``).
    """
    _require_ffmpeg()

    project = Path(project_dir)
    narr_path = project / "slide_description_narration.json"
    if not narr_path.is_file():
        raise FileNotFoundError(f"Narration file not found: {narr_path}")

    stem = Path(pdf_path).stem
    final_out = project / f"{stem}.mp4"

    if final_out.is_file() and not force:
        logger.info(
            "Skipping Step 8: final video already exists (use --force to regenerate): %s",
            final_out,
        )
        return str(final_out.resolve())

    items = json.loads(narr_path.read_text(encoding="utf-8", errors="replace"))
    if not isinstance(items, list) or not items:
        raise ValueError(f"Expected non-empty JSON array in {narr_path}")
    items = sorted(items, key=lambda x: int(x.get("slide_number", 0)))
    total = len(items)

    slide_dir = project / "slide_images"
    audio_dir = project / "audio"
    segment_files: list[Path] = []

    for idx, row in enumerate(items, start=1):
        sn = row.get("slide_number")
        if not isinstance(sn, int):
            continue
        png = slide_dir / f"slide_{sn:03d}.png"
        mp3 = audio_dir / f"slide_{sn:03d}.mp3"
        seg = project / f"segment_{sn:03d}.mp4"
        logger.info("Creating video segment for slide %s/%s…", idx, total)

        if not png.is_file():
            logger.error("Missing slide image, skipping segment: %s", png)
            continue
        if not mp3.is_file():
            logger.error("Missing audio, skipping segment: %s", mp3)
            continue

        try:
            duration = _ffprobe_duration_seconds(mp3)
            if duration <= 0:
                raise ValueError(f"Invalid duration {duration}")
            _run_ffmpeg_segment(png, mp3, duration, seg)
            segment_files.append(seg)
        except Exception as e:
            logger.error(
                "Failed to create segment for slide %s: %s", sn, e, exc_info=True
            )
            if seg.is_file():
                try:
                    seg.unlink()
                except OSError:
                    pass

    if not segment_files:
        raise RuntimeError(
            "No video segments were created (check slide images, audio, and ffmpeg errors)."
        )

    lines = [f"file '{_escape_concat_path(p)}'" for p in segment_files]
    segments_txt = project / "segments.txt"
    segments_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")

    logger.info("Concatenating %s segments into %s…", len(segment_files), final_out.name)
    _run_ffmpeg_concat(segments_txt, final_out)

    for p in segment_files:
        if p.is_file():
            try:
                p.unlink()
            except OSError as e:
                logger.warning("Could not delete segment %s: %s", p, e)

    logger.info("Final video written to %s", final_out.resolve())
    return str(final_out.resolve())
