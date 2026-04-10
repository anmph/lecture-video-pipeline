# Lecture pipeline (PDF → narrated video)

Multi-stage agentic pipeline that turns a PDF slide deck into a narrated lecture video: instructor style from a transcript, Claude vision for slide understanding, premise and arc planning, narration scripts, **Microsoft Edge TTS** for audio, and **ffmpeg** for final assembly.

## System dependencies

These tools are **not** installed by `pip`; they must be on your system:

| Dependency | Used for |
|------------|----------|
| **Poppler** | `pdf2image` — rasterizing the PDF into slide PNGs |
| **ffmpeg** (includes **ffprobe**) | `pydub` (optional MP3 merge), per-slide video segments, concatenation |

### macOS (Homebrew)

```bash
brew install poppler ffmpeg
```

### Linux (Debian / Ubuntu)

```bash
sudo apt-get update
sudo apt-get install -y poppler-utils ffmpeg
```

### Windows

- **Poppler:** install a Windows build and add its `bin` folder to `PATH` (e.g. [poppler-windows releases](https://github.com/oschwartz10612/poppler-windows/releases/)).
- **ffmpeg:** install from [ffmpeg.org](https://ffmpeg.org/download.html), or `winget install ffmpeg`, or Chocolatey: `choco install ffmpeg`. Ensure `ffmpeg` and `ffprobe` are on `PATH`.

## Setup

1. Create a virtual environment and install dependencies:

   ```bash
   python -m venv venv
   venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. Create a `.env` file in the project root and set your Anthropic key:

   ```
   ANTHROPIC_API_KEY=sk-ant-...
   ```

3. Place a `transcript.txt` (or pass `--transcript`) with the instructor’s lecture text (for the style agent).

## Run the full pipeline

From the project root (with the venv activated):

```bash
python run_lecture_pipeline.py --transcript transcript.txt --pdf Lecture_17_AI_screenplays.pdf
```

Useful options:

- `--force` — regenerate outputs even when they already exist (style, project choice with new folder, slide JSON, premise, arc, narrations, audio per slide, final video).
- `--pdf` — input PDF (default: `Lecture_17_AI_screenplays.pdf`).
- `--transcript` — transcript path for the style agent (default: `transcript.txt`).

**Project folder (Step 2):** If `projects/project_*` folders already exist and you do **not** pass `--force`, the pipeline asks whether to **reuse the latest** folder or **create a new** timestamped one.

## What the pipeline produces

| Location | Contents |
|----------|----------|
| **`style.json`** (repo root) | Speaking-style profile from the transcript |
| **`projects/project_<YYYYMMDD_HHMMSS>/`** | All run-specific artifacts |
| `slide_images/slide_XXX.png` | Rasterized slides (200 DPI) |
| `slide_description.json` | Per-slide vision descriptions |
| `premise.json` | Thesis, objectives, themes |
| `arc.json` | Narrative phases and flow |
| `slide_description_narration.json` | Title, description, and **spoken narration** per slide |
| `audio/slide_XXX.mp3` | TTS audio (**edge-tts**, voice `en-US-GuyNeural`) |
| `segments.txt` | ffmpeg concat list (kept after build) |
| **`<PDF_basename>.mp4`** | Final lecture video (e.g. `Lecture_17_AI_screenplays.mp4` from `Lecture_17_AI_screenplays.pdf`) |

Per-slide `segment_XXX.mp4` files are removed after concatenation to save disk space.

## Layout

- `lecture_agents/` — one module per pipeline stage
- `projects/` — per-run folders with `slide_images/`, `audio/`, and JSON artifacts
- `run_lecture_pipeline.py` — main entrypoint

## Notes

- **TTS** uses **edge-tts** (no API key). Long narrations are split into chunks, synthesized, then merged with **pydub** (requires ffmpeg for MP3 I/O in typical setups).
- Generated media paths are ignored via `.gitignore` where applicable (`slide_images/`, `audio/`, `*.mp4`, `*.mp3`).
