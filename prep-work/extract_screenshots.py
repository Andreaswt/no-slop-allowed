import base64, json, os, re, shutil, subprocess, sys
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq

load_dotenv()
client = Groq(api_key=os.environ["GROQ_API_KEY"])
TEXT_MODEL = "llama-3.3-70b-versatile"
VISION_MODEL = "meta-llama/llama-4-scout-17b-16e-instruct"  # check console.groq.com if this errors
ROOT = Path("movies")
FRAMES_PER_MOVIE = 12


def chat(model, messages, json_mode=False):
    kwargs = {"model": model, "messages": messages}
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    return client.chat.completions.create(**kwargs).choices[0].message.content


def parse_json(text):
    return json.loads(re.sub(r"```json|```", "", text).strip())


def list_movies(n):
    prompt = (f"List {n} nostalgic classic films that are in the public domain. "
              'Return JSON: {"movies": [{"title": str, "year": int, "description": str}]}. JSON only.')
    text = chat(TEXT_MODEL, [{"role": "user", "content": prompt}], json_mode=True)
    return parse_json(text)["movies"]


def download_clip(query, work):
    work.mkdir(parents=True, exist_ok=True)
    out = work / "clip.mp4"
    subprocess.run([
        "yt-dlp", f"ytsearch1:{query} clip",
        "-f", "mp4[height<=480]/best[height<=480]",
        "--download-sections", "*0-600",  # first 10 minutes only
        "--no-playlist", "-o", str(out),
    ], check=False)
    return out if out.exists() else None


def extract_frames(clip, frames_dir, n=FRAMES_PER_MOVIE):
    frames_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run([
        "ffmpeg", "-y", "-i", str(clip),
        "-vf", "select='eq(pict_type,I)'", "-vsync", "vfr",
        "-frames:v", str(n), "-q:v", "3",
        str(frames_dir / "%03d.jpg"),
    ], check=True)
    return sorted(frames_dir.glob("*.jpg"))


def describe_frame(path, movie_title):
    b64 = base64.b64encode(path.read_bytes()).decode()
    msg = [{"role": "user", "content": [
        {"type": "text", "text": f"This is a frame from the film '{movie_title}'. "
                                 "In 1-2 sentences describe the setting, people, action, mood and framing. Plain text only."},
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
    ]}]
    return chat(VISION_MODEL, msg).strip()


def process_movie(movie):
    slug = re.sub(r"[^a-z0-9]+", "-", movie["title"].lower()).strip("-")
    folder = ROOT / slug
    work = folder / "_work"
    clip = download_clip(f'{movie["title"]} {movie["year"]}', work)
    if not clip:
        print("No clip found for", movie["title"])
        return

    frames = extract_frames(clip, work / "frames")
    lines = [f"# {movie['title']} ({movie['year']})", "", movie["description"], "", "## Keyframes", ""]
    for i, frame in enumerate(frames, 1):
        fid = f"{i:03d}"
        shutil.copy(frame, folder / f"{fid}.jpg")
        lines.append(f"- **{fid}**: {describe_frame(frame, movie['title'])}")

    (folder / "description.md").write_text("\n".join(lines), encoding="utf-8")
    shutil.rmtree(work, ignore_errors=True)
    print("Saved", folder)


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    ROOT.mkdir(exist_ok=True)
    movies = list_movies(n)
    (ROOT / "movies.json").write_text(json.dumps(movies, indent=2), encoding="utf-8")
    for m in movies:
        try:
            process_movie(m)
        except Exception as e:
            print("Failed:", m["title"], e)