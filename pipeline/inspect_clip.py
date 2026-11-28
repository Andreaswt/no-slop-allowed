# /// script
# requires-python = ">=3.11"
# dependencies = ["fal-client>=0.7", "python-dotenv>=1.0"]
# ///
"""Make a clip reviewable without watching it: a frame contact sheet + a timestamped transcript of its audio.

    uv run pipeline/inspect_clip.py outputs/02-nike/take-01.mp4 [--frames 12]

Writes <clip>.sheet.jpg next to the clip and prints the transcript as JSON. Needs ffmpeg on PATH.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path

import fal_client
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")
if "FAL_KEY" not in os.environ and os.environ.get("FAL_API_KEY"):
    os.environ["FAL_KEY"] = os.environ["FAL_API_KEY"]


def _duration(clip: Path) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(clip)],
                         capture_output=True, text=True, check=True).stdout
    return float(out.strip())


def contact_sheet(clip: Path, frames: int = 12, cols: int = 4) -> Path:
    rows = -(-frames // cols)
    out = clip.with_suffix(".sheet.jpg")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(clip), "-vf",
                    f"fps={frames}/{_duration(clip)},scale=400:-2,tile={cols}x{rows}", "-frames:v", "1", str(out)],
                   check=True)
    return out


def transcript(clip: Path) -> dict:
    with tempfile.TemporaryDirectory() as d:
        audio = Path(d) / "audio.mp3"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(clip), "-vn", "-ac", "1", "-b:a", "64k", str(audio)],
                       check=True)
        url = fal_client.upload_file(audio)
    r = fal_client.subscribe("fal-ai/whisper", arguments={"audio_url": url, "task": "transcribe", "chunk_level": "segment"})
    return {"text": r.get("text", "").strip(),
            "segments": [{"t": c.get("timestamp"), "text": c.get("text", "").strip()} for c in r.get("chunks", [])]}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("clip")
    p.add_argument("--frames", type=int, default=12)
    p.add_argument("--no-audio", action="store_true")
    a = p.parse_args()
    clip = Path(a.clip)
    info = {"clip": str(clip), "duration": _duration(clip), "sheet": str(contact_sheet(clip, a.frames))}
    if not a.no_audio:
        info["transcript"] = transcript(clip)
    print(json.dumps(info, indent=2))
