"""Build the movie frame library: movies/<slug>/<id>.jpg + description.md.

Usage:
    python prep-work/extract_screenshots.py                  # 20 movies x 25 frames = 500
    python prep-work/extract_screenshots.py --movies 20 --frames 25 --llm-list
    python prep-work/extract_screenshots.py --no-describe    # frames only (no LLM calls)

Steps per movie:
  1. search YouTube (yt-dlp) for scene clips of the film
  2. download a few clips at <=480p and grab evenly spaced frames from each,
     skipping black frames, flat title cards and near-duplicates
  3. describe each frame with a Groq vision model (fal fallback) and write description.md

Re-running resumes: movies with enough frames are not re-downloaded, and
descriptions already in descriptions.json are kept.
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
from groq import APIStatusError, Groq, RateLimitError
from PIL import Image, ImageStat

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "movies"
TEXT_MODEL = "openai/gpt-oss-120b"
VISION_MODEL = os.environ.get("GROQ_VISION_MODEL", "qwen/qwen3.8-27b")  # same as pipeline/llm.py
CLIPS_PER_MOVIE = 4
CLIP_MIN_SECONDS, CLIP_MAX_SECONDS = 60, 20 * 60
SKIP_EXISTING = {"startrek"}  # hand-curated folders the script must not touch

# Colourful, nostalgic, instantly recognisable films (Star Trek is already in movies/startrek).
CURATED = [
    {"title": "Back to the Future", "year": 1985,
     "description": "Teenager Marty McFly is sent back to 1955 in Doc Brown's DeLorean time machine and must get his parents together."},
    {"title": "Ghostbusters", "year": 1984,
     "description": "Three parapsychologists start a ghost-catching business in New York City, with proton packs and the Ecto-1."},
    {"title": "E.T. the Extra-Terrestrial", "year": 1982,
     "description": "A boy named Elliott befriends a stranded alien and helps him get home, hiding him from the government."},
    {"title": "Jurassic Park", "year": 1993,
     "description": "Visitors to an island theme park of cloned dinosaurs fight to survive when the security systems fail."},
    {"title": "Home Alone", "year": 1990,
     "description": "Eight-year-old Kevin is accidentally left behind at Christmas and defends the family house from two burglars."},
    {"title": "The Goonies", "year": 1985,
     "description": "A group of kids follow a treasure map through booby-trapped caves to find a pirate's lost fortune."},
    {"title": "Top Gun", "year": 1986,
     "description": "Hotshot naval aviator Maverick trains at the elite Top Gun fighter-pilot school."},
    {"title": "Grease", "year": 1978,
     "description": "1950s high-school musical romance between greaser Danny and new girl Sandy."},
    {"title": "Star Wars", "year": 1977,
     "description": "Farm boy Luke Skywalker joins a princess, a smuggler and two droids to fight the Galactic Empire."},
    {"title": "Raiders of the Lost Ark", "year": 1981,
     "description": "Archaeologist Indiana Jones races the Nazis to find the Ark of the Covenant."},
    {"title": "Ferris Bueller's Day Off", "year": 1986,
     "description": "A charismatic high-schooler skips school for a day of adventures in Chicago with his friends."},
    {"title": "The Breakfast Club", "year": 1985,
     "description": "Five very different teenagers spend a Saturday detention together in the school library."},
    {"title": "Jaws", "year": 1975,
     "description": "A police chief, a marine biologist and a shark hunter go after a great white terrorising a beach town."},
    {"title": "The Karate Kid", "year": 1984,
     "description": "A bullied teenager learns karate and life lessons from handyman Mr. Miyagi."},
    {"title": "Dirty Dancing", "year": 1987,
     "description": "At a 1960s Catskills holiday resort, Baby falls for the resort's dance instructor Johnny."},
    {"title": "Gremlins", "year": 1984,
     "description": "A cute creature called a mogwai spawns destructive gremlins in a small town at Christmas."},
    {"title": "Beetlejuice", "year": 1988,
     "description": "A recently deceased couple hire a chaotic bio-exorcist to scare the new family out of their house."},
    {"title": "Mrs. Doubtfire", "year": 1993,
     "description": "A divorced father disguises himself as an elderly British nanny to spend time with his children."},
    {"title": "The Wizard of Oz", "year": 1939,
     "description": "Dorothy is swept from Kansas to the Technicolor land of Oz and follows the yellow brick road."},
    {"title": "Mary Poppins", "year": 1964,
     "description": "A magical nanny brings fun and order to the Banks family in Edwardian London."},
    # backups, used when one above can't be sourced
    {"title": "Ghostbusters II", "year": 1989,
     "description": "The Ghostbusters reunite to fight a river of slime under New York and an evil painting."},
    {"title": "Honey, I Shrunk the Kids", "year": 1989,
     "description": "An inventor accidentally shrinks his kids, who must cross the backyard jungle to get home."},
    {"title": "Big", "year": 1988,
     "description": "A boy wishes to be big and wakes up as an adult, landing a job at a toy company."},
    {"title": "Hook", "year": 1991,
     "description": "A grown-up Peter Pan returns to Neverland to rescue his children from Captain Hook."},
]


def log(*args):
    print(*args, flush=True)


# ---------- LLM ----------

def groq_client() -> Groq:
    load_dotenv(REPO / ".env")
    if not os.environ.get("GROQ_API_KEY"):
        sys.exit("GROQ_API_KEY missing (set it in .env)")
    return Groq(api_key=os.environ["GROQ_API_KEY"], max_retries=0)


FAL_CHAT = "https://fal.run/openrouter/router/openai/v1/chat/completions"
FAL_FALLBACK = {VISION_MODEL: "google/gemini-3-flash-preview", TEXT_MODEL: "openai/gpt-oss-120b"}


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


def fal_chat(model, messages, max_tokens=None):
    """Chat completion on fal through its queue (the sync host fal.run is not reachable from every network)."""
    import fal_client
    key = os.environ.get("FAL_KEY") or os.environ.get("FAL_API_KEY")
    if not key:
        raise RuntimeError("Groq quota exhausted and no FAL_API_KEY for fallback")
    os.environ.setdefault("FAL_KEY", key)
    body = {"model": model, "messages": messages, "max_tokens": max_tokens or 2000}
    for attempt in range(4):
        try:
            r = fal_client.subscribe("openrouter/router/openai/v1/chat/completions", arguments=body)
            return (r["choices"][0]["message"].get("content") or "").strip()
        except Exception as e:
            err = e
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"fal chat failed: {err}")


def _retry_after(err) -> float | None:
    try:
        value = err.response.headers.get("retry-after")
        return float(value) + 1 if value else None
    except Exception:
        return None


def list_movies_llm(client, n):
    prompt = (f"List {n} nostalgic, colourful, instantly recognisable classic films (1960s-1990s blockbusters and "
              "cult favourites, in the spirit of Star Trek; no black-and-white films, not Star Trek itself). "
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
                                 "If the frame is a title card, mostly text, black, very blurry, or an extreme "
                                 "close-up of a face, start your answer with 'UNUSABLE:'. Plain text only."},
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
    ]}]
    return " ".join(chat(client, VISION_MODEL, msg, max_tokens=160).split())


# ---------- video ----------

def slugify(title):
    return re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")


BAD_TITLE = re.compile(r"trailer|teaser|review|reaction|react|explained|analysis|breakdown|behind the scenes|"
                       r"interview|\bcast\b|then and now|honest|pitch meeting|cinemasins|everything wrong|ranking|"
                       r"top \d+|lego|remake|reboot|parody|fan ?made|\bai\b|\bgame\b|\btoys?\b|unboxing|#shorts|"
                       r"music video|lyrics|soundtrack|\bost\b|cover|piano|guitar|documentary|making of|deleted|"
                       r"podcast|4k vs|comparison", re.I)


def find_clips(movie, k=CLIPS_PER_MOVIE):
    """Return up to k YouTube scene clips of the film (yt-dlp flat search entries)."""
    title_words = [w for w in re.findall(r"[a-z0-9]+", movie["title"].lower()) if len(w) > 2 and w != "the"]
    seen, picked = set(), []
    for query in (f"{movie['title']} {movie['year']} movie scene", f"{movie['title']} movie clip"):
        out = subprocess.run(["yt-dlp", "--flat-playlist", "-J", f"ytsearch15:{query}"],
                             capture_output=True, text=True, timeout=180)
        if out.returncode != 0:
            log("    search failed:", out.stderr.strip()[-200:])
            continue
        for e in json.loads(out.stdout).get("entries", []):
            if not e or e["id"] in seen or not e.get("duration"):
                continue
            seen.add(e["id"])
            name = (e.get("title") or "").lower()
            if not CLIP_MIN_SECONDS <= e["duration"] <= CLIP_MAX_SECONDS or BAD_TITLE.search(name):
                continue
            if not all(w in name for w in title_words[:2]):
                continue
            picked.append(e)
            if len(picked) >= k:
                return picked
    return picked


def download_video(video_url, dest_stem: Path) -> Path | None:
    subprocess.run(["yt-dlp", "-q", "--no-warnings", "--no-playlist", "-N", "8",
                    "-f", "bv*[height<=480][ext=mp4]/bv*[height<=480]/b[height<=480]/b",
                    "-o", f"{dest_stem}.%(ext)s", video_url],
                   capture_output=True, text=True, timeout=900)
    files = [f for f in dest_stem.parent.glob(dest_stem.name + ".*") if not f.name.endswith((".part", ".ytdl"))]
    return files[0] if files else None


def grab_frame(video, t, dest):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{t:.2f}", "-i", str(video),
                    "-frames:v", "1", "-q:v", "3", str(dest)], capture_output=True, timeout=90)
    return dest.exists() and dest.stat().st_size > 0


def frame_quality(path):
    """Return (ok, thumbnail): rejects black/blank frames and flat title cards."""
    img = Image.open(path).convert("L")
    stat = ImageStat.Stat(img)
    mean, std = stat.mean[0], stat.stddev[0]
    hist = img.histogram()
    midtones = sum(hist[40:200]) / sum(hist)
    ok = 30 < mean < 230 and std > 25 and midtones > 0.4
    return ok, img.resize((16, 16))


def too_similar(thumb, others, threshold=12):
    a = thumb.tobytes()
    for o in others:
        b = o.tobytes()
        if sum(abs(x - y) for x, y in zip(a, b)) / len(a) < threshold:
            return True
    return False


def extract_frames(movie, folder, n):
    """Download clips and save n frames as 001.jpg... Writes frames.json with each frame's source."""
    meta_file = folder / "frames.json"
    existing = sorted(folder.glob("[0-9][0-9][0-9].jpg"))
    if len(existing) >= n and meta_file.exists():
        return existing[:n]
    for f in existing:
        f.unlink()
    (folder / "descriptions.json").unlink(missing_ok=True)

    clips = find_clips(movie, CLIPS_PER_MOVIE + 1)  # one reserve clip covers any shortfall
    if not clips:
        raise RuntimeError("no clips found")
    work = folder / "_work"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    kept, thumbs, meta = [], [], {}
    per_clip = -(-n // min(len(clips), CLIPS_PER_MOVIE))  # ceil
    try:
        for ci, clip in enumerate(clips):
            if len(kept) >= n:
                break
            url = clip.get("url") or f"https://www.youtube.com/watch?v={clip['id']}"
            video = download_video(url, work / f"clip{ci}")
            if not video:
                log(f"    download failed: {clip.get('title')}")
                continue
            log(f"    clip: {clip.get('title')} ({clip['duration']:.0f}s)")
            # this clip's share, plus whatever earlier clips fell short by
            want = min(n - len(kept), (ci + 1) * per_clip - len(kept))
            dur = float(clip["duration"])
            start, end = min(5.0, dur * 0.05), min(dur * 0.93, dur - 25)  # skip channel intros / end-card screens
            cands = [start + (end - start) * (i + 0.5) / (want * 3) for i in range(want * 3)]
            order = cands[1::3] + cands[0::3] + cands[2::3]  # spread first, then fill in
            got = []
            for t in order:
                if len(got) >= want:
                    break
                tmp = work / "tmp.jpg"
                tmp.unlink(missing_ok=True)
                if not grab_frame(video, t, tmp):
                    continue
                ok, thumb = frame_quality(tmp)
                if not ok or too_similar(thumb, thumbs):
                    continue
                thumbs.append(thumb)
                dest = work / f"c{ci}_{t:08.2f}.jpg"
                tmp.rename(dest)
                got.append((t, dest, url, clip.get("title")))
            kept.extend(sorted(got, key=lambda g: g[0]))
            video.unlink(missing_ok=True)
        for i, (t, path, url, title) in enumerate(kept[:n], 1):
            fid = f"{i:03d}"
            shutil.move(str(path), folder / f"{fid}.jpg")
            meta[fid] = {"source": url, "source_title": title, "t": round(t, 1)}
    finally:
        shutil.rmtree(work, ignore_errors=True)
    meta_file.write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    return sorted(folder.glob("[0-9][0-9][0-9].jpg"))


def write_description(movie, folder, descriptions, meta):
    lines = [f"# {movie['title']} ({movie['year']})", "", movie["description"], "", "## Keyframes", ""]
    for fid in sorted(meta):
        t = int(meta[fid].get("t", 0))
        desc = descriptions.get(fid, "Description pending (rerun without --no-describe).")
        lines.append(f"- **{fid}** ({meta[fid].get('source_title')} @ {t // 60}:{t % 60:02d}): {desc}")
    (folder / "description.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def process_movie(client, movie, n, describe=True):
    folder = ROOT / slugify(movie["title"])
    folder.mkdir(parents=True, exist_ok=True)
    frames = extract_frames(movie, folder, n)
    if len(frames) < n * 0.8:
        shutil.rmtree(folder, ignore_errors=True)
        raise RuntimeError(f"only {len(frames)} usable frames")
    meta = json.loads((folder / "frames.json").read_text())
    desc_file = folder / "descriptions.json"
    descriptions = json.loads(desc_file.read_text()) if desc_file.exists() else {}
    if describe:
        for f in frames:
            if f.stem not in descriptions:
                descriptions[f.stem] = describe_frame(client, f, movie)
                desc_file.write_text(json.dumps(descriptions, indent=2, ensure_ascii=False))
    write_description(movie, folder, descriptions, meta)
    log(f"    saved {len(frames)} frames, {len(descriptions)} descriptions -> {folder.relative_to(REPO)}")
    return len(frames)


def describe_existing(client):
    """Describe frames already on disk (no downloads): fills descriptions.json and rewrites description.md."""
    movies = json.loads((ROOT / "movies.json").read_text())
    for i, movie in enumerate(movies, 1):
        folder = ROOT / slugify(movie["title"])
        meta_file = folder / "frames.json"
        if not meta_file.exists():
            continue
        meta = json.loads(meta_file.read_text())
        desc_file = folder / "descriptions.json"
        descriptions = json.loads(desc_file.read_text()) if desc_file.exists() else {}
        frames = sorted(folder.glob("[0-9][0-9][0-9].jpg"))
        log(f"[{i}/{len(movies)}] {movie['title']}: {sum(f.stem not in descriptions for f in frames)} to describe")
        for f in frames:
            if f.stem in descriptions:
                continue
            try:
                descriptions[f.stem] = describe_frame(client, f, movie)
            except Exception as e:
                log(f"    {f.name} failed: {e}")
                continue
            desc_file.write_text(json.dumps(descriptions, indent=2, ensure_ascii=False))
        write_description(movie, folder, descriptions, meta)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--movies", type=int, default=20)
    ap.add_argument("--frames", type=int, default=25, help="frames per movie")
    ap.add_argument("--llm-list", action="store_true", help="ask the LLM for the movie list instead of the curated one")
    ap.add_argument("--no-describe", action="store_true", help="skip frame descriptions (no LLM calls)")
    ap.add_argument("--describe-only", action="store_true", help="only describe frames already downloaded")
    args = ap.parse_args()

    client = groq_client()
    if args.describe_only:
        return describe_existing(client)
    ROOT.mkdir(exist_ok=True)
    list_file = ROOT / "movies.json"
    if args.llm_list:
        movies = list_movies_llm(client, args.movies)
    elif list_file.exists():
        movies = json.loads(list_file.read_text())
    else:
        movies = CURATED
    pool = movies + [m for m in CURATED if m["title"] not in {x["title"] for x in movies}]
    pool = [m for m in pool if slugify(m["title"]) not in SKIP_EXISTING]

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
        done.append(movie)
        total += count
        list_file.write_text(json.dumps(done, indent=2, ensure_ascii=False))
    log(f"Done: {len(done)} movies, {total} frames")


if __name__ == "__main__":
    main()
