#!/usr/bin/env python3
"""
Main entrypoint: multi-stage pipeline from PDF slide deck → narrated lecture video.

Full pipeline: style → project folder → slide descriptions → premise → arc → narrations → audio → video.
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

from lecture_agents.arc_agent import generate_arc
from lecture_agents.audio_agent import generate_audio
from lecture_agents.narration_agent import generate_narrations
from lecture_agents.premise_agent import generate_premise
from lecture_agents.slide_description_agent import generate_slide_descriptions
from lecture_agents.style_agent import generate_style
from lecture_agents.video_agent import assemble_video

PROJECTS_DIR = Path("projects")
PROJECT_PREFIX = "project_"


def _configure_logging() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except OSError:
                pass
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
        stream=sys.stdout,
    )


def _list_project_dirs() -> list[Path]:
    if not PROJECTS_DIR.is_dir():
        return []
    dirs = [
        p
        for p in PROJECTS_DIR.iterdir()
        if p.is_dir() and p.name.startswith(PROJECT_PREFIX)
    ]
    return sorted(dirs, key=lambda p: p.name, reverse=True)


def _ensure_project_subdirs(project_dir: Path) -> None:
    (project_dir / "slide_images").mkdir(parents=True, exist_ok=True)
    (project_dir / "audio").mkdir(parents=True, exist_ok=True)


def setup_project_folder(force: bool, log: logging.Logger) -> Path:
    """
    Create ``projects/project_<YYYYMMDD_HHMMSS>/`` with ``slide_images/`` and ``audio/``,
    or reuse the latest existing project if the user chooses (when not ``force``).
    """
    PROJECTS_DIR.mkdir(parents=True, exist_ok=True)
    existing = _list_project_dirs()

    if existing and not force:
        latest = existing[0]
        log.info("Found existing project folder: %s", latest.resolve())
        print(
            f"\nReuse latest project folder?\n  Latest: {latest}\n"
            "  [r] Reuse latest   [n] Create new project\n",
            file=sys.stderr,
        )
        choice = ""
        while choice not in ("r", "n"):
            choice = input("Enter r or n (default: r): ").strip().lower()
            if choice == "":
                choice = "r"
        if choice == "r":
            project_dir = latest
            _ensure_project_subdirs(project_dir)
            log.info("Reusing project directory: %s", project_dir.resolve())
            return project_dir.resolve()

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    project_dir = PROJECTS_DIR / f"{PROJECT_PREFIX}{stamp}"
    project_dir.mkdir(parents=True, exist_ok=False)
    _ensure_project_subdirs(project_dir)
    log.info("Created project directory: %s", project_dir.resolve())
    return project_dir.resolve()


def main() -> int:
    load_dotenv()
    _configure_logging()
    log = logging.getLogger("run_lecture_pipeline")

    parser = argparse.ArgumentParser(
        description="Convert a PDF slide deck into a narrated lecture video."
    )
    parser.add_argument(
        "--pdf",
        default="Lecture_17_AI_screenplays.pdf",
        help="Path to input PDF (used in later steps).",
    )
    parser.add_argument(
        "--transcript",
        default="transcript.txt",
        help="Path to lecture transcript .txt for style analysis.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run steps even if outputs already exist.",
    )
    args = parser.parse_args()

    style_out = Path("style.json")

    log.info("PDF: %s", args.pdf)
    log.info("Transcript: %s", args.transcript)

    # Step 1: Style from transcript
    if style_out.is_file() and not args.force:
        log.info("Skipping Step 1: %s already exists (use --force to regenerate).", style_out)
    else:
        log.info("Step 1/8: Style agent — analyzing instructor voice from transcript…")
        generate_style(args.transcript, output_path=str(style_out))
        log.info("Step 1 complete.")

    # Step 2: Project folder (timestamped under projects/)
    log.info("Step 2/8: Project folder setup…")
    project_dir = setup_project_folder(force=args.force, log=log)
    log.info("Step 2 complete. Project dir: %s", project_dir)

    # Step 3: Slide descriptions (rasterize + Claude per slide)
    slide_desc_path = project_dir / "slide_description.json"
    if slide_desc_path.is_file() and not args.force:
        log.info(
            "Skipping Step 3: %s already exists (use --force to regenerate).",
            slide_desc_path,
        )
    else:
        log.info("Step 3/8: Slide description agent — PDF → images → vision analysis…")
        generate_slide_descriptions(args.pdf, str(project_dir))
        log.info("Step 3 complete.")

    # Step 4: Premise from slide descriptions
    premise_path = project_dir / "premise.json"
    if premise_path.is_file() and not args.force:
        log.info(
            "Skipping Step 4: %s already exists (use --force to regenerate).",
            premise_path,
        )
    else:
        log.info("Step 4/8: Generating lecture premise…")
        generate_premise(str(slide_desc_path), str(project_dir))
        log.info("Step 4 complete.")

    # Step 5: Narrative arc from premise + slides
    arc_path = project_dir / "arc.json"
    if arc_path.is_file() and not args.force:
        log.info(
            "Skipping Step 5: %s already exists (use --force to regenerate).",
            arc_path,
        )
    else:
        log.info("Step 5/8: Generating lecture arc…")
        generate_arc(str(premise_path), str(slide_desc_path), str(project_dir))
        log.info("Step 5 complete.")

    # Step 6: Slide narrations
    narration_path = project_dir / "slide_description_narration.json"
    if narration_path.is_file() and not args.force:
        log.info(
            "Skipping Step 6: %s already exists (use --force to regenerate).",
            narration_path,
        )
    else:
        log.info("Step 6/8: Generating slide narrations…")
        generate_narrations(str(project_dir), style_path=str(style_out))
        log.info("Step 6 complete.")

    # Step 7: TTS audio (edge-tts → MP3 per slide)
    log.info("Step 7/8: Generating audio…")
    audio_paths = generate_audio(str(project_dir), force=args.force)
    log.info("Step 7 complete (%s audio path(s)).", len(audio_paths))

    # Step 8: FFmpeg segments + concat
    log.info("Step 8/8: Assembling final video…")
    final_video = assemble_video(str(project_dir), args.pdf, force=args.force)
    log.info("Pipeline finished successfully. Final video: %s", final_video)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
