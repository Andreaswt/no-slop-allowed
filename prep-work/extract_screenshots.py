"""Build the movie frame library: movies/<slug>/<id>.jpg + description.md.

Usage:
    python prep-work/extract_screenshots.py                 # 20 movies x 25 frames = 500
    python prep-work/extract_screenshots.py --movies 20 --frames 25 --llm-list

Steps per movie:
  1. search YouTube (yt-dlp) for a full-length upload of the film
  2. seek straight into the stream with ffmpeg and grab evenly spaced frames
     (no full download), skipping black frames, title cards and near-duplicates
  3. describe each frame with a Groq vision model and write description.md

Re-running resumes: frames and descriptions already on disk are kept.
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
import time
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq, RateLimitError, APIStatusError
from PIL import Image, ImageStat

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "movies"
TEXT_MODEL = "openai/gpt-oss-120b"
VISION_MODEL = os.environ.get("GROQ_VISION_MODEL", "qwen/qwen3.8-27b")  # same as pipeline/llm.py
MIN_FILM_SECONDS = 40 * 60      # treat anything shorter as a clip/trailer, not the film
SHORT_FILM_SECONDS = 8 * 60     # silent shorts (A Trip to the Moon etc.)

# Films whose US public-domain status is well established (verify per edition/jurisdiction).
CURATED = [
    {"title": "A Trip to the Moon", "year": 1902, "short": True,
     "description": "Georges Méliès' fantasy in which astronomers fire a capsule from a cannon to the Moon, meet Selenites and escape back to Earth."},
    {"title": "The Great Train Robbery", "year": 1903, "short": True,
     "description": "Edwin S. Porter's early western: bandits hold up a steam train, rob the passengers and are pursued by a posse."},
    {"title": "The Cabinet of Dr. Caligari", "year": 1920,
     "description": "German Expressionist horror about a sinister showman and the somnambulist he uses to commit murders, set in painted, angular sets."},
    {"title": "The Kid", "year": 1921,
     "description": "Charlie Chaplin's Tramp raises an abandoned baby in the slums, mixing slapstick with sentiment."},
    {"title": "Nosferatu", "year": 1922,
     "description": "F. W. Murnau's silent vampire film: estate agent Hutter visits Count Orlok, who follows him home bringing plague."},
    {"title": "Safety Last!", "year": 1923,
     "description": "Harold Lloyd comedy about a department-store clerk who ends up climbing the outside of a skyscraper, famously hanging from a clock."},
    {"title": "Sherlock Jr.", "year": 1924,
     "description": "Buster Keaton plays a projectionist who dreams himself into the movie he is screening as a dashing detective."},
    {"title": "The Phantom of the Opera", "year": 1925,
     "description": "Lon Chaney as the disfigured Phantom haunting the Paris Opera House and obsessed with the singer Christine."},
    {"title": "Battleship Potemkin", "year": 1925,
     "description": "Sergei Eisenstein's dramatisation of the 1905 mutiny aboard a Russian battleship, including the Odessa Steps massacre."},
    {"title": "The Gold Rush", "year": 1925,
     "description": "Chaplin's Lone Prospector seeks fortune in the Klondike, battling cold, hunger and a rival prospector in a snowbound cabin."},
    {"title": "The General", "year": 1926,
     "description": "Buster Keaton as a Southern train engineer who chases Union spies who stole his locomotive during the Civil War."},
    {"title": "Metropolis", "year": 1927,
     "description": "Fritz Lang's sci-fi epic of a futuristic city split between wealthy planners and underground workers, with a robot double."},
    {"title": "Steamboat Bill, Jr.", "year": 1928,
     "description": "Buster Keaton comedy about a college boy helping his riverboat-captain father, ending in a town-wrecking cyclone."},
    {"title": "The Most Dangerous Game", "year": 1932,
     "description": "Shipwreck survivors on a remote island are hunted for sport by the aristocratic Count Zaroff."},
    {"title": "Reefer Madness", "year": 1936,
     "description": "Over-the-top anti-marijuana propaganda film following teenagers whose lives spiral after trying 'reefer'."},
    {"title": "His Girl Friday", "year": 1940,
     "description": "Fast-talking screwball comedy: editor Walter Burns tries to win back his ex-wife, star reporter Hildy Johnson, during a big story."},
    {"title": "Detour", "year": 1945,
     "description": "Low-budget film noir about a hitchhiking pianist whose trip to Los Angeles turns into a nightmare of chance and blackmail."},
    {"title": "D.O.A.", "year": 1950,
     "description": "Film noir in which a poisoned accountant has days to live and races to find out who murdered him."},
    {"title": "Plan 9 from Outer Space", "year": 1957,
     "description": "Ed Wood's infamous low-budget sci-fi: aliens resurrect the dead to stop humanity from building a doomsday weapon."},
    {"title": "Night of the Living Dead", "year": 1968,
     "description": "George A. Romero's black-and-white horror: strangers barricade themselves in a farmhouse against reanimated corpses."},
]


def log(*args):
    print(*args, flush=True)


# ---------- LLM ----------

def groq_client() -> Groq:
    load_dotenv(REPO / ".env")
    if not os.environ.get("GROQ_API_KEY"):
        sys.exit("GROQ_API_KEY missing (set it in .env)")
    return Groq(api_key=os.environ["GROQ_API_KEY"], max_retries=0)


def chat(client, model, messages, json_mode=False, max_tokens=None, attempts=8):
    kwargs = {"model": model, "messages": messages}
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    if max_tokens:
        kwargs["max_tokens"] = max_tokens
    if model == VISION_MODEL:
        kwargs["extra_body"] = {"reasoning_effort": "none"}  # free tier: ~1000 output tokens/min
    delay = 5
    for attempt in range(attempts):
        try:
            text = client.chat.completions.create(**kwargs).choices[0].message.content or ""
            return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
        except RateLimitError as e:
            wait = _retry_after(e) or delay
            if wait > 90 and model in FAL_FALLBACK:
                # free-tier daily cap: switch to the same fallback pipeline/llm.py uses (bills fal credits)
                return fal_chat(FAL_FALLBACK[model], messages, max_tokens)
            log(f"    rate limited, waiting {wait:.0f}s")
            time.sleep(wait)
            delay = min(delay * 2, 120)
        except APIStatusError as e:
            if e.status_code >= 500 and attempt < attempts - 1:
                time.sleep(delay)
                delay = min(delay * 2, 120)
                continue
            raise
    raise RuntimeError("Groq: too many rate-limit retries")


FAL_CHAT = "https://fal.run/openrouter/router/openai/v1/chat/completions"
FAL_FALLBACK = {VISION_MODEL: "google/gemini-3-flash-preview", TEXT_MODEL: "openai/gpt-oss-120b"}


def fal_chat(model, messages, max_tokens=None):
    import httpx
    key = os.environ.get("FAL_KEY") or os.environ.get("FAL_API_KEY")
    if not key:
        raise RuntimeError("Groq quota exhausted and no FAL_API_KEY for fallback")
    body = {"model": model, "messages": messages, "max_tokens": max_tokens or 2000}
    for attempt in range(4):
        r = httpx.post(FAL_CHAT, json=body, timeout=180, headers={"Authorization": f"Key {key}"})
        if r.status_code < 400:
            return (r.json()["choices"][0]["message"].get("content") or "").strip()
        if r.status_code not in (429, 500, 502, 503):
            break
        time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"fal chat {r.status_code}: {r.text[:300]}")


def _retry_after(err) -> float | None:
    try:
        value = err.response.headers.get("retry-after")
        return float(value) + 1 if value else None
    except Exception:
        return None


def list_movies_llm(client, n):
    prompt = (f"List {n} nostalgic classic films that are in the public domain in the United States "
              "(released before 1929, or later films whose copyright was never renewed, e.g. Night of the Living Dead). "
              "Only include films you are certain about. Prefer visually iconic films with full versions widely available online. "
              'Return JSON: {"movies": [{"title": str, "year": int, "description": str}]}. '
              "description = 1-2 factual sentences about the film. JSON only.")
    text = chat(client, TEXT_MODEL, [{"role": "user", "content": prompt}], json_mode=True)
    return json.loads(re.sub(r"```json|```", "", text).strip())["movies"][:n]


def describe_frame(client, path, movie):
    b64 = base64.b64encode(path.read_bytes()).decode()
    msg = [{"role": "user", "content": [
        {"type": "text", "text": f"This is a frame from the film '{movie['title']}' ({movie['year']}). "
                                 "In 1-2 sentences describe the setting, people, action, mood and framing (shot type), "
                                 "plus any empty surface or hand where a product could plausibly be placed. "
                                 "Do not guess plot facts or character names. Plain text only."},
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
    ]}]
    return " ".join(chat(client, VISION_MODEL, msg, max_tokens=160).split())


# ---------- video ----------

def slugify(title):
    return re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")


def find_source(movie):
    """Return the best YouTube upload of the full film as a dict from yt-dlp."""
    short = movie.get("short", False)
    query = f"ytsearch10:{movie['title']} {movie['year']} {'' if short else 'full movie'}"
    out = subprocess.run(["yt-dlp", "--flat-playlist", "-J", query],
                         capture_output=True, text=True, timeout=120)
    if out.returncode != 0:
        log("    search failed:", out.stderr.strip()[-300:])
        return None
    entries = [e for e in json.loads(out.stdout).get("entries", []) if e and e.get("duration")]
    min_len = SHORT_FILM_SECONDS if short else MIN_FILM_SECONDS
    bad = re.compile(r"trailer|review|reaction|explained|analysis|scene|clip|remake|colori[sz]ed|ai\b|edit\b|#shorts",
                     re.I)
    title_words = [w for w in re.findall(r"[a-z0-9]+", movie["title"].lower()) if len(w) > 2] or \
                  re.findall(r"[a-z0-9]+", movie["title"].lower())
    good = []
    for e in entries:
        name = (e.get("title") or "").lower()
        if e["duration"] < min_len or e["duration"] > 4 * 3600 or bad.search(name):
            continue
        if not all(w in name for w in title_words):
            continue
        good.append(e)
    if not good:
        return None
    # prefer results whose title mentions the year, then keep search ranking
    good.sort(key=lambda e: str(movie["year"]) not in (e.get("title") or ""))
    return good[0]


def download_video(video_url, work: Path) -> Path:
    """Download the film at <=480p (video only) into work/; seeking a remote YouTube
    stream with ffmpeg directly gets 403s, so a local copy is the reliable path."""
    work.mkdir(parents=True, exist_ok=True)
    subprocess.run(["yt-dlp", "-q", "--no-warnings", "--no-playlist", "-N", "8",
                    "-f", "bv*[height<=480][ext=mp4]/bv*[height<=480]/b[height<=480]/b",
                    "-o", str(work / "video.%(ext)s"), video_url],
                   capture_output=True, text=True, timeout=1800)
    files = [f for f in work.glob("video.*") if not f.name.endswith((".part", ".ytdl"))]
    if not files:
        raise RuntimeError("download failed")
    return files[0]


def grab_frame(url, t, dest):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{t:.2f}", "-i", url,
                    "-frames:v", "1", "-q:v", "3", str(dest)],
                   capture_output=True, timeout=90)
    return dest.exists() and dest.stat().st_size > 0


def frame_quality(path):
    """Return (ok, thumbnail) — rejects black/blank frames and flat title cards."""
    img = Image.open(path).convert("L")
    stat = ImageStat.Stat(img)
    mean, std = stat.mean[0], stat.stddev[0]
    # title cards / intertitles: mostly dark with a little bright text => few mid-tones
    hist = img.histogram()
    total = sum(hist)
    midtones = sum(hist[40:200]) / total
    ok = 25 < mean < 235 and std > 20 and midtones > 0.35
    return ok, img.resize((16, 16))


def too_similar(thumb, others, threshold=10):
    a = list(thumb.getdata())
    for o in others:
        b = list(o.getdata())
        if sum(abs(x - y) for x, y in zip(a, b)) / len(a) < threshold:
            return True
    return False


def extract_frames(movie, folder, n):
    existing = sorted(folder.glob("[0-9][0-9][0-9].jpg"))
    if len(existing) >= n:
        return existing[:n]
    src = find_source(movie)
    if not src:
        raise RuntimeError("no full-length upload found")
    video_url = src.get("url") or f"https://www.youtube.com/watch?v={src['id']}"
    log(f"    source: {src.get('title')} ({src['duration'] / 60:.0f} min) {video_url}")
    work = folder / "_work"
    url = str(download_video(video_url, work))
    duration = float(src["duration"])
    # skip opening credits / closing credits
    start, end = duration * 0.05, duration * 0.95
    thumbs = [frame_quality(p)[1] for p in existing]
    kept = list(existing)
    slots = n - len(kept)
    # try more timestamps than needed, interleaved so every part of the film is covered
    candidates = [start + (end - start) * (i + 0.5) / (n * 3) for i in range(n * 3)]
    order = candidates[1::3] + candidates[0::3] + candidates[2::3]
    tmp = folder / "_tmp.jpg"
    for t in order:
        if slots == 0:
            break
        tmp.unlink(missing_ok=True)
        if not grab_frame(url, t, tmp):
            continue
        ok, thumb = frame_quality(tmp)
        if not ok or too_similar(thumb, thumbs):
            continue
        thumbs.append(thumb)
        dest = folder / f"t{int(t):06d}.jpg"
        tmp.rename(dest)
        kept.append(dest)
        slots -= 1
    tmp.unlink(missing_ok=True)
    shutil.rmtree(work, ignore_errors=True)
    # renumber chronologically: 001.jpg ... (two-phase rename avoids collisions)
    meta_file = folder / "frames.json"
    meta = json.loads(meta_file.read_text()) if meta_file.exists() else {}
    timed = [(meta.get(p.stem, {}).get("t", 0), p) for p in existing] + \
            [(int(p.stem[1:]), p) for p in kept if p.name.startswith("t")]
    timed.sort(key=lambda x: x[0])
    staged = []
    for i, (t, p) in enumerate(timed, 1):
        s = folder / f"_stage{i:03d}.jpg"
        p.rename(s)
        staged.append((f"{i:03d}", t, s))
    new_meta = {"source": video_url, "source_title": src.get("title")}
    for fid, t, s in staged:
        s.rename(folder / f"{fid}.jpg")
        new_meta[fid] = {"t": t}
    meta_file.write_text(json.dumps(new_meta, indent=2))
    if existing:  # ids shifted, so old descriptions no longer line up
        (folder / "descriptions.json").unlink(missing_ok=True)
    return sorted(folder.glob("[0-9][0-9][0-9].jpg"))


def write_description(movie, folder, descriptions, meta):
    lines = [f"# {movie['title']} ({movie['year']})", "", movie["description"], "",
             f"Source: {meta.get('source', 'unknown')}", "", "## Keyframes", ""]
    for fid in sorted(descriptions):
        t = int(meta.get(fid, {}).get("t", 0))
        lines.append(f"- **{fid}** ({t // 60:02d}:{t % 60:02d}): {descriptions[fid]}")
    (folder / "description.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def process_movie(client, movie, n, describe=True):
    folder = ROOT / slugify(movie["title"])
    folder.mkdir(parents=True, exist_ok=True)
    frames = extract_frames(movie, folder, n)
    meta = json.loads((folder / "frames.json").read_text()) if (folder / "frames.json").exists() else {}
    desc_file = folder / "descriptions.json"
    descriptions = json.loads(desc_file.read_text()) if desc_file.exists() else {}
    if describe:
        for f in frames:
            if f.stem in descriptions:
                continue
            descriptions[f.stem] = describe_frame(client, f, movie)
            desc_file.write_text(json.dumps(descriptions, indent=2))
    write_description(movie, folder, descriptions, meta)
    log(f"    saved {len(frames)} frames, {len(descriptions)} descriptions -> {folder.relative_to(REPO)}")
    return len(frames)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--movies", type=int, default=20)
    ap.add_argument("--frames", type=int, default=25, help="frames per movie")
    ap.add_argument("--llm-list", action="store_true", help="ask the LLM for the movie list instead of the curated one")
    ap.add_argument("--no-describe", action="store_true", help="skip Groq frame descriptions")
    args = ap.parse_args()

    client = groq_client()
    ROOT.mkdir(exist_ok=True)
    list_file = ROOT / "movies.json"
    if args.llm_list:
        movies = list_movies_llm(client, args.movies)
    elif list_file.exists():
        movies = json.loads(list_file.read_text())
    else:
        movies = CURATED
    # backups beyond the requested count, used when a film can't be sourced
    pool = movies + [m for m in CURATED if m["title"] not in {x["title"] for x in movies}]

    done, total = [], 0
    for movie in pool:
        if len(done) >= args.movies:
            break
        log(f"[{len(done) + 1}/{args.movies}] {movie['title']} ({movie['year']})")
        try:
            count = process_movie(client, movie, args.frames, describe=not args.no_describe)
        except Exception as e:
            log("    FAILED:", e)
            continue
        if count < args.frames // 2:
            log("    too few usable frames, skipping")
            continue
        done.append(movie)
        total += count
    list_file.write_text(json.dumps(done, indent=2, ensure_ascii=False))
    log(f"Done: {len(done)} movies, {total} frames")


if __name__ == "__main__":
    main()
