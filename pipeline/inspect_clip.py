# /// script
# requires-python = ">=3.11"
# dependencies = ["httpx>=0.27", "python-dotenv>=1.0", "pillow>=10.3", "fal-client>=0.7"]
# ///
"""Make a clip reviewable without watching it: a frame contact sheet + a timestamped transcript of its audio.

    uv run pipeline/inspect_clip.py outputs/02-nike/final.mp4 [--frames 12] [--no-audio]

Writes <clip>.sheet.jpg next to the clip and prints JSON. Needs ffmpeg on PATH and GROQ_API_KEY for the transcript.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from llm import transcribe  # noqa: E402


def duration(media: Path) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(media)],
                         capture_output=True, text=True, check=True).stdout
    return float(out.strip())


def contact_sheet(clip: Path, frames: int = 12, cols: int = 4, width: int = 480) -> Path:
    rows = -(-frames // cols)
    out = clip.with_suffix(".sheet.jpg")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(clip), "-vf",
                    f"fps={frames}/{duration(clip)},scale={width}:-2,tile={cols}x{rows}", "-frames:v", "1", str(out)],
                   check=True)
    return out


def transcript(clip: Path) -> dict:
    with tempfile.TemporaryDirectory() as d:
        audio = Path(d) / "audio.mp3"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(clip), "-vn", "-ac", "1", "-b:a", "64k", str(audio)],
                       check=True)
        return transcribe(audio)


def inspect(clip: Path, frames: int = 12, audio: bool = True) -> dict:
    info = {"clip": str(clip), "duration": duration(clip), "sheet": str(contact_sheet(clip, frames))}
    if audio:
        info["transcript"] = transcript(clip)
    return info


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("clip")
    p.add_argument("--frames", type=int, default=12)
    p.add_argument("--no-audio", action="store_true")
    a = p.parse_args()
    print(json.dumps(inspect(Path(a.clip), a.frames, not a.no_audio), indent=2))
