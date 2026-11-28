"""Download rights-cleared film files and prepare keyframes plus LLM context.

Use a direct video-file URL from a source you are authorized to download from.
Public-domain status can vary by country and by restoration/edition.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_GROQ_VISION_MODEL = "meta-llama/llama-4-scout-17b-16e-instruct"

PUBLIC_DOMAIN_CANDIDATES = [
	("A Trip to the Moon", 1902),
	("The Great Train Robbery", 1903),
	("The Cabinet of Dr. Caligari", 1920),
	("The Kid", 1921),
	("Nosferatu", 1922),
	("Sherlock Jr.", 1924),
	("The Gold Rush", 1925),
	("The Phantom of the Opera", 1925),
	("Battleship Potemkin", 1925),
	("Metropolis", 1927),
	("The General", 1926),
	("The Passion of Joan of Arc", 1928),
	("The Most Dangerous Game", 1932),
	("Reefer Madness", 1936),
	("His Girl Friday", 1940),
	("Detour", 1945),
	("D.O.A.", 1950),
	("The Little Shop of Horrors", 1960),
	("Night of the Living Dead", 1968),
	("The Last Man on Earth", 1964),
]


def load_env_file() -> None:
	env_file = REPOSITORY_ROOT / ".env"
	if not env_file.is_file():
		return

	for line_number, line in enumerate(env_file.read_text(encoding="utf-8").splitlines(), 1):
		line = line.strip()
		if not line or line.startswith("#"):
			continue
		name, separator, value = line.partition("=")
		if not separator or not name.strip():
			raise ValueError(f"Invalid .env entry on line {line_number}")
		value = value.strip()
		if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
			value = value[1:-1]
		os.environ.setdefault(name.strip(), value)


def safe_name(value: str) -> str:
	name = re.sub(r"[^A-Za-z0-9._ -]+", "", value).strip(" .")
	return name or "movie"


def require_tool(name: str) -> str:
	executable = shutil.which(name)
	if not executable:
		raise RuntimeError(f"Required command not found: {name}")
	return executable


def get_duration(ffprobe: str, source: Path) -> float:
	result = subprocess.run(
		[ffprobe, "-v", "error", "-show_entries", "format=duration", "-of", "json", str(source)],
		check=True,
		capture_output=True,
		text=True,
	)
	return float(json.loads(result.stdout)["format"]["duration"])


def download_source(url: str, destination: Path) -> Path:
	parsed_url = urllib.parse.urlparse(url)
	if parsed_url.scheme not in ("http", "https") or not parsed_url.netloc:
		raise ValueError("--source-url must be a direct HTTP(S) video-file URL")
	if parsed_url.hostname and parsed_url.hostname.lower() in ("youtube.com", "www.youtube.com", "youtu.be", "www.youtu.be"):
		raise ValueError("Use a direct download URL from a source that authorizes downloading; YouTube pages are not supported")

	request = urllib.request.Request(url, headers={"User-Agent": "MovieKeyframePrep/1.0"})
	with urllib.request.urlopen(request, timeout=60) as response:
		content_type = response.headers.get_content_type()
		if content_type == "text/html":
			raise ValueError("The URL returned a web page, not a direct video file URL")
		with destination.open("wb") as output_file:
			shutil.copyfileobj(response, output_file)
	return destination


def describe_image(image_path: Path, movie_title: str) -> str:
	api_key = os.environ.get("GROQ_API_KEY")
	if not api_key:
		raise RuntimeError("GROQ_API_KEY is missing; set it in the repository-root .env file or environment")

	image_data = base64.b64encode(image_path.read_bytes()).decode("ascii")
	payload = {
		"model": os.environ.get("GROQ_VISION_MODEL", DEFAULT_GROQ_VISION_MODEL),
		"messages": [{
			"role": "user",
			"content": [
				{"type": "text", "text": f"Describe this frame from {movie_title} for a video-editing context. Be concise; mention visible subjects, setting, composition, and notable visual details. Do not guess plot facts."},
				{"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_data}"}},
			],
		}],
		"max_tokens": 120,
	}
	request = urllib.request.Request(
		GROQ_API_URL,
		data=json.dumps(payload).encode("utf-8"),
		headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
		method="POST",
	)
	with urllib.request.urlopen(request, timeout=90) as response:
		result = json.load(response)
	return result["choices"][0]["message"]["content"].strip()


def prepare(source: Path, title: str, movie_description: str, output: Path, interval: int, use_llm: bool) -> None:
	if not source.is_file():
		raise FileNotFoundError(f"Input video not found: {source}")
	ffmpeg, ffprobe = require_tool("ffmpeg"), require_tool("ffprobe")
	duration = get_duration(ffprobe, source)
	movie_dir = output / safe_name(title)
	frames_dir = movie_dir / "keyframes"
	frames_dir.mkdir(parents=True, exist_ok=True)

	subprocess.run(
		[ffmpeg, "-hide_banner", "-loglevel", "error", "-i", str(source), "-vf", f"fps=1/{interval}", "-q:v", "2", str(frames_dir / "%06d.jpg")],
		check=True,
	)

	frame_files = sorted(frames_dir.glob("*.jpg"))
	lines = [f"# {title}", "", movie_description or "Movie description: add verified synopsis/context here.", "",
			 f"Source file: `{source.name}`", f"Duration: {duration:.1f} seconds", f"Keyframe interval: {interval} seconds", "",
			 "## Keyframes", ""]
	for index, frame in enumerate(frame_files):
		timestamp = index * interval
		description = describe_image(frame, title) if use_llm else "Description pending (rerun with --describe-frames)."
		lines.extend([f"### {frame.stem} — {timestamp // 60:02d}:{timestamp % 60:02d}", f"![{frame.stem}](keyframes/{frame.name})", "", description, ""])

	(movie_dir / "description.md").write_text("\n".join(lines), encoding="utf-8")
	print(f"Saved {len(frame_files)} keyframes and description.md to {movie_dir}")


def main() -> int:
	parser = argparse.ArgumentParser(description=__doc__)
	source_group = parser.add_mutually_exclusive_group()
	source_group.add_argument("--source", type=Path, help="Local video file you are authorized to use")
	source_group.add_argument("--source-url", help="Direct HTTP(S) video-file URL from a source that authorizes downloading")
	parser.add_argument("--title", help="Movie title used for the output directory")
	parser.add_argument("--movie-description", default="", help="Verified movie synopsis or context")
	parser.add_argument("--out", type=Path, default=Path("movies"), help="Output root (default: ./movies)")
	parser.add_argument("--interval", type=int, default=10, help="Seconds between extracted keyframes")
	parser.add_argument("--describe-frames", action="store_true", help="Use Groq vision to describe each frame (requires GROQ_API_KEY)")
	parser.add_argument("--suggest", action="store_true", help="Print 20 candidate movie titles; verify rights for the specific source")
	args = parser.parse_args()

	try:
		load_env_file()
	except (OSError, ValueError) as error:
		print(f"Error: {error}", file=sys.stderr)
		return 1

	if args.suggest:
		print("Candidate titles only; verify the status of the specific film edition in your jurisdiction:")
		for title, year in PUBLIC_DOMAIN_CANDIDATES:
			print(f"{year} — {title}")
		if not args.source and not args.source_url:
			return 0

	if not (args.source or args.source_url) or not args.title:
		parser.error("--source or --source-url and --title are required unless using --suggest alone")
	if args.interval < 1:
		parser.error("--interval must be at least 1 second")
	try:
		if args.source_url:
			with tempfile.TemporaryDirectory(prefix="movie-source-") as temp_dir:
				source = download_source(args.source_url, Path(temp_dir) / "downloaded-video")
				prepare(source, args.title, args.movie_description, args.out, args.interval, args.describe_frames)
		else:
			prepare(args.source.expanduser(), args.title, args.movie_description, args.out, args.interval, args.describe_frames)
	except (OSError, RuntimeError, subprocess.CalledProcessError, KeyError, ValueError, urllib.error.URLError) as error:
		print(f"Error: {error}", file=sys.stderr)
		return 1
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
