# /// script
# requires-python = ">=3.11"
# dependencies = ["fal-client>=0.7", "python-dotenv>=1.0", "httpx>=0.27", "pillow>=10.3", "google-genai>=1.0"]
# ///
"""Brief -> finished video. The harness: an LLM plans, a video model renders, a vision LLM judges and retries.

    uv run pipeline/run_brief.py briefs/02-nike.md
    uv run pipeline/run_brief.py briefs/my-brief/                 # folder: brief .md + any photos / audio in it
    uv run pipeline/run_brief.py briefs/02-nike.md --image shoe.jpg --audio voiceover.mp3
    uv run pipeline/run_brief.py briefs/02-nike.md --plan-only    # stop after planning (no video credits)

Brief media: photos and audio are picked up from the brief folder, from links/paths inside the markdown, or from
--image / --audio. Photos become the product reference; audio is transcribed, written around by the planner and
pinned as the clip's soundtrack.

Steps: load brief -> product reference (user photo, else the site's og:image, else a generated product shot)
-> plan (LLM writes 3 concepts across the movie scene catalogue, then a director pass picks and polishes one)
-> render (MiniMax H3 reference-to-video, vertical 9:16 at 480P, opening on the movie frame outpainted to 9:16)
-> judge (pipeline/judge.py: ffmpeg gate, then Gemini pass/fail checks on the whole clip; a must-pass failure
   re-renders, after a prompt rewrite if the failure is prompt-fixable; Qwen on frames as fallback)
-> outputs/<brief>/<run-id>/final.mp4 + traces.json (also copied to outputs/<brief>/ as the latest run).

Every run differs: a fresh random run seed drives the creative angles, scene order and video seed, and the
planner samples at temperature 1.0. Pass --seed to make those choices repeatable (the LLM still varies).
"""

from __future__ import annotations

import argparse
import json
import random
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).parent))
import llm  # noqa: E402
from animate import MODELS, ROOT, animate  # noqa: E402
from inspect_clip import duration as media_duration  # noqa: E402
from inspect_clip import inspect  # noqa: E402
from judge import judge_clip  # noqa: E402
from product_image import product_image  # noqa: E402

IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp"}
AUDIO_EXT = {".mp3", ".wav", ".m4a", ".aac", ".ogg", ".flac"}
VIDEO_MODEL = "seedance"  # Seedance 2.5 reference-to-video: up to 30 s, native lip-synced dialogue (AA I2V #2)
# Seedance's moderation can refuse real-actor movie frames ("Output video has sensitive content"). Then the take is
# condensed to 15 s and rendered on MiniMax H3, which accepts these frames.
FALLBACK_VIDEO_MODEL, FALLBACK_MAX_S = "h3-ref", 15
# Videos are vertical 9:16 for TikTok/Reels: the landscape movie frame is outpainted to 9:16 first, then rendered.
OUTPAINT_ENDPOINT = "bria/fibo-edit-1.5/expand"  # $0.04/image, cached per frame
VERTICAL_NOTE = ("\n\nFORMAT: the video is vertical 9:16 for TikTok/Reels. The original frame sits in the middle "
                 "of a taller canvas with extra set above and below, so open on the wide view and push the camera "
                 "in toward the action; favour medium shots and close-ups that fill a phone screen.")
PASS_SCORE = 7.5
# Hidden briefs must finish inside a 20-minute window: no new take starts if it would end past this.
TIME_BUDGET_S = 12 * 60

# Variance driver: each run pushes the planner toward a different comedic/creative direction.
CREATIVE_ANGLES = [
    "deadpan understatement: the characters treat the product with total seriousness",
    "slapstick escalation: one small action snowballs into chaos",
    "fish out of water: the product is wildly out of place in this era and nobody questions it",
    "heroic slow-motion moment: the product saves the day like a blockbuster climax",
    "rivalry: two characters compete over the product",
    "reverse expectation: the most sceptical character becomes the biggest fan",
    "mystery reveal: the product is hidden at first and revealed with a dramatic sting",
    "musical moment: rhythm, sound or music takes over the scene",
    "ridiculous ritual: the characters handle the product with ceremonial reverence",
    "calm in the storm: everything goes wrong except the person with the product",
    "the product as a plot device that solves the scene's original problem",
    "meta wink: a character briefly acknowledges the camera at the punchline",
]

PLANNER_SYSTEM = """You are the writers' room for a video ad series that hijacks scenes from classic movies.
A real movie frame (extended to vertical 9:16) is the starting image; a video model with native, lip-synced dialogue
and sound continues it into a ~30-second fake scene in which the brief's product appears naturally. It must look and
sound like a genuine clip from that film.

FIRST, FIT. Only build a concept on a frame where this product genuinely makes sense: the setting, era, mood or
characters must give the product a real reason to be there (a supercar belongs with speed, roads, garages, chases,
showing off; oat milk with coffee, kitchens, diners; a note-taking app with meetings, classrooms, offices). If a frame
needs a stretch to justify the product, do not use it. The brand must be proud of the result: the product looks
premium, does what it really does, and is never the butt of the joke.

Write for the video model:
- Beat 1 starts from the frame exactly as described: same characters, positions, set and era.
- The product is supplied as a reference image. Call it by its real name and describe its look.
- 25 to 30 seconds as 5 or 6 timed beats: "0-5s: ... 5-10s: ...". Tell a small story: the scene's situation ->
  a problem or tension -> the product enters and is used for what it really does -> a turn or escalation -> payoff.
- Real dialogue: 4 to 6 short spoken lines in double quotes, a back-and-forth between on-screen characters, each one
  tagged with who says it (by appearance). Keep lines short (under ~12 words), natural, in the film's voice.
- At least one clear, flattering shot of the product (close-up or hero shot).
- Refer to people ONLY by appearance (e.g. "the man in the gold shirt"). Never use actor or character names.
- No voice-over, no narrator, no on-screen text or captions.
- Keep it filmable: one location, few characters, clear physical actions.
- The product is a physical object in the scene that characters touch and use. Software runs on a device a character
  holds or uses (a tablet, a monitor, a phone) styled for the era; never floating holograms or overlays.
- End with a "Sound:" line (ambience, effects, score) matching the film's era.

The 3 concepts must be 3 clearly different ideas, on different frames where possible.

What makes it good (a short comedy scene, not an ad):
- The product changes the situation in a specific, visual way that shows what it actually does (from the brief).
- Play the original scene's mood straight (a chase stays a chase, bickering stays bickering) and let the product
  collide with it.
- The last line is a reaction or in-character punchline that only works because of what just happened. Never a
  slogan, a tagline or a character explaining the product's benefits."""

DIRECTOR_SYSTEM = """You are the creative director. Pick the concept that will make the best video and polish it
into the final prompt for the video model. Score every concept 1-10 on, in this order of importance:
(1) fit: does the product genuinely belong in this scene, and does it come out looking good? A forced fit loses;
(2) story: a clear setup -> tension -> product -> payoff, with dialogue that sounds like the film;
(3) fun and surprise; (4) feasibility for a video model (clear actions from the given frame, few characters,
no readable text needed). Pick the best, then sharpen it: tighten the dialogue, cut anything that sounds like
advertising copy, keep the product clearly and flatteringly shown. Brainstorm 5 alternative final lines (in
character, specific to what just happened, short) and use the best one.
Keep 25-30 seconds of timed beats, 4-6 quoted lines each tagged by speaker (described by appearance, no names), no
voice-over, and the closing "Sound:" line."""

JUDGE_SYSTEM = """You review a generated ad clip from a frame contact sheet and the transcript of its audio. The
sheet's frames are sampled evenly and are ALWAYS in correct chronological order (left to right, then top to bottom),
so judge what happens, never the ordering. Cuts between wide shots and close-ups are intended. The second image is the product reference. Score 1-10 each:
story (beats happen in order and read clearly), product (visible, recognisable, matches the reference),
fidelity (looks like the original film: consistent characters, set, era, no artefacts or melting),
fun (would people share it), dialogue (lines present, audible, correct). Be strict: 8+ only if genuinely good."""


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(msg: str) -> None:
    print(f"[harness] {msg}", file=sys.stderr, flush=True)


# ---------------------------------------------------------------- brief


def _download(url: str, dest_dir: Path) -> Path | None:
    try:
        r = httpx.get(url, follow_redirects=True, timeout=60, headers={"User-Agent": "Mozilla/5.0"})
        r.raise_for_status()
    except httpx.HTTPError as e:
        log(f"could not download {url}: {e}")
        return None
    name = re.sub(r"[^\w.-]", "_", Path(url.split("?")[0]).name) or "file"
    dest_dir.mkdir(parents=True, exist_ok=True)
    path = dest_dir / name
    path.write_bytes(r.content)
    return path


def _as_png(path: Path) -> Path:
    """Video/vision models and the judge want png/jpg; convert webp and friends."""
    if path.suffix.lower() in {".png", ".jpg", ".jpeg"}:
        return path
    out = path.with_suffix(".png")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(path), str(out)], check=True)
    return out


def load_brief(src: Path, images: list[str], audio: list[str], inputs_dir: Path) -> dict:
    if src.is_dir():
        md = sorted(src.glob("*.md"))
        if not md:
            raise SystemExit(f"no .md brief in {src}")
        md_path, base = md[0], src
        media = sorted(p for p in src.iterdir() if p.suffix.lower() in IMAGE_EXT | AUDIO_EXT)
    else:
        md_path, base, media = src, src.parent, []
    text = md_path.read_text()

    # Media referenced inside the markdown: ![](x.png), [voiceover](x.mp3), bare URLs or paths.
    refs = re.findall(r"\]\(([^)\s]+)\)", text) + re.findall(r"https?://\S+", text)
    for ref in dict.fromkeys(r.rstrip(").,>") for r in refs):
        ext = Path(ref.split("?")[0]).suffix.lower()
        if ext not in IMAGE_EXT | AUDIO_EXT:
            continue
        p = _download(ref, inputs_dir) if ref.startswith("http") else (base / ref)
        if p and p.exists():
            media.append(p)
    media += [Path(p) for p in images + audio]

    urls = [u for u in re.findall(r"https?://[^\s)>\]]+", text)
            if Path(u.split("?")[0]).suffix.lower() not in IMAGE_EXT | AUDIO_EXT]
    title = next((ln.lstrip("# ").strip() for ln in text.splitlines() if ln.startswith("#")), md_path.stem)
    imgs = [_as_png(p) for p in dict.fromkeys(media) if p.suffix.lower() in IMAGE_EXT]
    auds = [p for p in dict.fromkeys(media) if p.suffix.lower() in AUDIO_EXT]
    return {"path": str(md_path), "slug": (src if src.is_dir() else md_path).stem, "title": title, "text": text,
            "url": urls[0] if urls else None, "images": [str(p) for p in imgs], "audio": [str(p) for p in auds]}


# ---------------------------------------------------------------- scenes


def scene_catalog() -> list[dict]:
    """Every usable movie frame in the library. Two formats are read:
    - movies/<movie>/INSTRUCTIONS.md with '<id>: description' lines (hand-written, e.g. startrek)
    - movies/<movie>/description.md from prep-work/extract_screenshots.py with '- **<id>** (clip @ t): description'
      lines; frames whose description is still pending or starts with 'UNUSABLE' are skipped."""
    scenes = []
    for movie in sorted(p for p in (ROOT / "movies").iterdir() if p.is_dir()):
        def add(fid: str, desc: str, title: str = "") -> None:
            frame = next((f for f in movie.glob(f"{fid}.*") if f.suffix.lower() in IMAGE_EXT), None)
            desc = desc.strip()
            if frame and desc and not desc.lower().startswith(("unusable", "description pending")):
                scenes.append({"scene_id": f"{movie.name}/{fid}", "movie": movie.name, "frame": str(frame.relative_to(ROOT)),
                               "description": f"{title}: {desc}" if title else desc})

        if (movie / "INSTRUCTIONS.md").exists():
            for m in re.finditer(r"^\s*([\w-]+):\s*(.+)$", (movie / "INSTRUCTIONS.md").read_text(), flags=re.M):
                add(m.group(1), m.group(2))
        elif (movie / "description.md").exists():
            text = (movie / "description.md").read_text()
            title = next((ln.lstrip("# ").strip() for ln in text.splitlines() if ln.startswith("# ")), movie.name)
            # the clip label can contain brackets itself; it always ends with "@ m:ss)"
            for m in re.finditer(r"^- \*\*(\w+)\*\*(?: \(.*?@ \d+:\d\d\))?:\s*(.+)$", text, flags=re.M):
                add(m.group(1), m.group(2), title)
    if not scenes:
        raise SystemExit("no scenes found: run prep-work/extract_screenshots.py or add movies/<movie>/INSTRUCTIONS.md")
    return scenes


EMBED_CACHE = ROOT / "movies" / ".embeddings.json"  # scene description vectors, embedded once


def _scene_vectors(scenes: list[dict]) -> list[list[float]]:
    import hashlib

    key = lambda sc: hashlib.sha1(sc["description"].encode()).hexdigest()[:16]  # noqa: E731
    cache = json.loads(EMBED_CACHE.read_text()) if EMBED_CACHE.exists() else {}
    if cache.get("model") != llm.EMBED_MODEL:
        cache = {"model": llm.EMBED_MODEL, "vectors": {}}
    missing = [sc for sc in scenes if key(sc) not in cache["vectors"]]
    if missing:
        log(f"embedding {len(missing)} new scene descriptions")
        for sc, vec in zip(missing, llm.embed([sc["description"] for sc in missing])):
            cache["vectors"][key(sc)] = vec
        EMBED_CACHE.write_text(json.dumps(cache))
    return [cache["vectors"][key(sc)] for sc in scenes]


def offer_scenes(scenes: list[dict], rng: random.Random, query: str, n: int = 15, pool: int = 24,
                 per_movie: int = 4) -> list[dict]:
    """The scenes the planner gets to choose from: every scene in the library is ranked by how well its description
    fits the brief (embedding similarity); n are sampled from the best `pool`, weighted toward the top and with at most
    `per_movie` per film, so the offer is relevant but still differs between runs. Falls back to a random slice."""
    try:
        q = llm.embed([query])[0]
        ranked = sorted(((sum(a * b for a, b in zip(q, v)), sc) for v, sc in zip(_scene_vectors(scenes), scenes)),
                        key=lambda x: -x[0])
    except Exception as e:  # never block a run on ranking
        log(f"scene ranking failed ({e!r}); offering a random slice")
        ranked = [(0.0, sc) for sc in rng.sample(scenes, len(scenes))]
    top, per = [], {}
    for sim, sc in ranked:
        if per.get(sc["movie"], 0) < per_movie:
            per[sc["movie"]] = per.get(sc["movie"], 0) + 1
            top.append({**sc, "match": round(sim, 3)})
            if len(top) == pool:
                break
    # weighted sampling without replacement (Efraimidis-Spirakis): better-ranked scenes are more likely to be offered
    keyed = sorted(top, key=lambda sc: -(rng.random() ** (1 / (pool - top.index(sc)))))
    offer = keyed[:n]
    rng.shuffle(offer)  # don't let list order bias the planner
    return offer


# ---------------------------------------------------------------- product reference


def _site_images(url: str) -> list[str]:
    """Image URLs from the brand page: og/twitter share image first, then <img>/srcset images."""
    try:
        html = httpx.get(url, follow_redirects=True, timeout=30, headers={"User-Agent": "Mozilla/5.0"}).text
    except httpx.HTTPError as e:
        log(f"could not fetch {url}: {e}")
        return []
    found = []
    for prop in ("og:image", "twitter:image"):
        m = re.search(rf'<meta[^>]+(?:property|name)=["\']{prop}["\'][^>]*content=["\']([^"\']+)', html) or \
            re.search(rf'<meta[^>]+content=["\']([^"\']+)["\'][^>]*(?:property|name)=["\']{prop}["\']', html)
        if m:
            found.append(m.group(1))
    for m in re.finditer(r'(?:src|data-src|srcset)=["\']([^"\']+)["\']', html, flags=re.I):
        for part in m.group(1).split(","):
            u = part.strip().split(" ")[0]
            if re.search(r"\.(jpe?g|png|webp)(\?|$)", u, flags=re.I) and not re.search(
                    r"logo|icon|favicon|sprite|avatar|badge|flag", u, flags=re.I):
                found.append(u)
    return [str(httpx.URL(url).join(u)) for u in dict.fromkeys(found)]


def _candidate_grid(paths: list[Path], out: Path, cell: int = 360, cols: int = 4) -> Path:
    from PIL import Image, ImageDraw

    rows = -(-len(paths) // cols)
    grid = Image.new("RGB", (cols * cell, rows * cell), "white")
    draw = ImageDraw.Draw(grid)
    for i, p in enumerate(paths):
        im = Image.open(p).convert("RGB")
        im.thumbnail((cell - 8, cell - 8))
        x, y = (i % cols) * cell, (i // cols) * cell
        grid.paste(im, (x + (cell - im.width) // 2, y + (cell - im.height) // 2))
        draw.rectangle([x, y, x + 44, y + 34], fill="red")
        draw.text((x + 8, y + 4), str(i), fill="white", font_size=26)
    grid.save(out, quality=90)
    return out


def _usable_site_images(url: str, inputs: Path, limit: int = 12) -> list[Path]:
    from PIL import Image

    keep = []
    for u in _site_images(url)[:40]:
        p = _download(u, inputs / "site")
        if not p:
            continue
        try:
            with Image.open(p) as im:
                if min(im.size) < 300:
                    continue
                png = p.with_suffix(".png")
                im.convert("RGB").save(png)
        except Exception:
            continue
        keep.append(png)
        if len(keep) == limit:
            break
    return keep


def product_reference(brief: dict, run_dir: Path, steps: list) -> tuple[list[str], str]:
    """Returns (reference image paths, product description)."""
    inputs = run_dir / "inputs"
    if brief["images"]:
        refs = brief["images"][:3]
        v = llm.chat_json("describe_user_product_photo",
                          "You describe products for a video model. Reply as JSON.",
                          f"Brief:\n{brief['text']}\n\nDescribe the product in these photos in one or two sentences "
                          'focused on how it looks (shape, colours, logo, materials). JSON: {"description": "..."}',
                          images=refs[:1], temperature=0.2)
        steps.append(_llm_step("product_reference", note="user supplied photo(s)"))
        return refs, v["description"]

    candidates = _usable_site_images(brief["url"], inputs) if brief["url"] else []
    if candidates:
        grid = _candidate_grid(candidates, inputs / "site-candidates.jpg")
        v = llm.chat_json(
            "pick_site_image",
            "You prepare product references for a video ad. Reply as JSON.",
            f"Brief:\n{brief['text']}\n\nThese numbered images come from the brand's website. Pick the ONE that best "
            "shows the actual product large and clearly from its recognisable side, the way a customer sees it in "
            "use (the front with its controls/label, the shoe from the side, the app open on a screen). Hands or "
            "people are fine if the product dominates. Logos, back/underside views, packaging-only, banners, text "
            "and lifestyle shots where the product is small do NOT count; answer -1 if none qualifies.\n"
            "Also describe the product's real look in one or two sentences, and write a prompt for an image model "
            "to create a clean studio reference shot of the product on a plain light background (used only if "
            "you answer -1; for software show the app open on a laptop or phone screen).\n"
            'JSON: {"best_index": n, "why": "...", "description": "...", "product_shot_prompt": "..."}',
            images=[grid], temperature=0.2)
        steps.append(_llm_step("product_reference", note=f"{len(candidates)} site images",
                               candidates=[str(c) for c in candidates]))
        idx = v.get("best_index", -1)
        if isinstance(idx, int) and 0 <= idx < len(candidates):
            return [str(candidates[idx])], v["description"]
        # No usable photo: re-shoot, keeping the real branding from the share image (usually first).
        prompt, refs = v["product_shot_prompt"], [candidates[0]]
    else:
        v = llm.chat_json("write_product_shot_prompt", "You prepare product references for a video ad. Reply as JSON.",
                          f"Brief:\n{brief['text']}\n\nWrite a prompt for an image model to create a clean studio "
                          "reference photo of this product as it really looks, plain light background. "
                          'JSON: {"product_shot_prompt": "...", "description": "..."}', temperature=0.3)
        steps.append(_llm_step("product_reference", note="no photo or site image; generating from text"))
        prompt, refs = v["product_shot_prompt"], []

    out = inputs / "product.png"
    t = product_image(prompt, refs, out, web_search=True)
    steps.append({"id": "product_image", "name": "product_image", "model": t["endpoint"], "prompt": prompt,
                  "inputs": {"refs": [str(r) for r in refs]},
                  "tool_calls": [{"tool": "fal.subscribe", "arguments": t["arguments"], "result": t["output"]}],
                  "outputs": {"image": str(out), "est_cost_usd": t["est_cost_usd"]}})
    return [str(out)], v["description"]


# ---------------------------------------------------------------- planning


def _llm_step(name: str, **extra) -> dict:
    c = llm.CALLS[-1]
    return {"id": f"{name}-{len(llm.CALLS)}", "name": name, "model": c["model"],
            "inputs": {"images": c["images"], "temperature": c["temperature"], **extra},
            "prompt": {"system": c["system"], "user": c["user"]}, "tool_calls": [],
            "outputs": c["response"], "duration_ms": c["duration_ms"]}


def plan(brief: dict, scenes: list[dict], product_desc: str, soundtrack: dict | None, angles: list[str],
         steps: list) -> dict:
    # "Product slot" hints anchor every concept on the same gag, so the planner only sees the scene itself.
    catalogue = "\n".join(f"- {s['scene_id']}: {_scene_only(s['description'])}" for s in scenes)
    audio_note = ""
    if soundtrack:
        audio_note = (f"\n\nThe client supplied a soundtrack ({soundtrack['duration']:.1f}s) that will play over the "
                      f"video unchanged. Transcript: \"{soundtrack['text'] or '(no speech: music/sfx)'}\". Write the "
                      "beats so the action syncs with it; do NOT add any extra spoken lines, and if it contains "
                      "speech, have an on-screen character deliver it, quoting the transcript word for word in double quotes. "
                      "Make the video about as long as the track (max 30s).")
    audio_note += VERTICAL_NOTE  # shared with the director call below
    user = (f"BRIEF\n{brief['text']}\n\nPRODUCT LOOK\n{product_desc}\n\nAVAILABLE MOVIE FRAMES\n{catalogue}\n\n"
            f"CREATIVE ANGLES TO EXPLORE THIS TIME\n- " + "\n- ".join(angles) + audio_note +
            "\n\nWrite 3 distinct concepts, using different frames where possible. JSON: "
            '{"concepts": [{"scene_id": "...", "title": "...", "logline": "...", "why_it_works": "...", '
            '"duration": 25-30, "script": "0-5s: ... Sound: ..."}]}')
    ideas = llm.chat_json("concepts", PLANNER_SYSTEM, user, temperature=1.0, model=llm.CREATIVE_MODEL)
    steps.append(_llm_step("plan_concepts", angles=angles))

    valid = {s["scene_id"] for s in scenes}
    concepts = [c for c in ideas.get("concepts", []) if c.get("scene_id") in valid]
    if not concepts:
        raise RuntimeError(f"planner returned no usable concepts: {ideas}")
    for c in concepts:
        c.setdefault("title", "untitled")
        c.setdefault("logline", c.get("why_it_works", ""))
        c.setdefault("script", "")
    listing = "\n\n".join(f"[{i}] {c['title']} ({c['scene_id']}, {c.get('duration')}s)\n{c['logline']}\n{c['script']}"
                          for i, c in enumerate(concepts))
    scene_desc = "\n".join(f"- {s['scene_id']}: {_scene_only(s['description'])}" for s in scenes if s["scene_id"] in
                           {c["scene_id"] for c in concepts})
    pick = llm.chat_json("director", DIRECTOR_SYSTEM,
                         f"BRIEF\n{brief['text']}\n\nPRODUCT LOOK\n{product_desc}\n\nFRAMES\n{scene_desc}{audio_note}"
                         f"\n\nCONCEPTS\n{listing}\n\nJSON: {{\"scores\": [<1-10 per concept>], "
                         "\"chosen\": <index>, \"reason\": \"...\", \"punchline_options\": [\"...\"], "
                         '"duration": 25-30, "prompt": "the final timed-beat prompt for the video model"}',
                         temperature=0.7, model=llm.CREATIVE_MODEL)
    steps.append(_llm_step("plan_director"))
    pick["prompt"] = qa(pick["prompt"], soundtrack, steps)
    chosen = concepts[int(pick.get("chosen", 0)) % len(concepts)]
    dur = int(pick.get("duration") or chosen.get("duration") or 12)
    if soundtrack:
        dur = round(soundtrack["duration"])
    return {"scene_id": chosen["scene_id"], "title": chosen["title"], "logline": chosen["logline"],
            "duration": max(5 if soundtrack else 20, min(30, dur)), "prompt": pick["prompt"], "reason": pick.get("reason")}


def _scene_only(description: str) -> str:
    return re.sub(r"\s*Product slot:.*$", "", description, flags=re.S).strip()


def qa(prompt: str, soundtrack: dict | None, steps: list) -> str:
    """Rule check on the final video prompt; fixes violations with minimal edits."""
    speech = ("the supplied soundtrack's words are the only speech" if soundtrack
              else "spoken lines are in double quotes and said by on-screen characters (at most 6)")
    v = llm.chat_json("qa", "You check prompts for a video model against rules and fix violations with minimal "
                      "edits, keeping everything else word for word. Reply as JSON.",
                      f"RULES\n1. People are described only by appearance or role; no proper names of people "
                      f"(actor or character names) anywhere.\n2. No voice-over or narrator; {speech}.\n"
                      "3. Timed beats like '0-4s: ...' covering the whole clip, then a final 'Sound: ...' line.\n"
                      "4. The product is named and clearly visible in at least one beat.\n\n"
                      f"PROMPT\n{prompt}\n\n"
                      'JSON: {"violations": ["..."], "prompt": "the fixed prompt, or the original if no violations"}',
                      temperature=0.1, model=llm.CREATIVE_MODEL)
    steps.append(_llm_step("qa"))
    return v.get("prompt") or prompt


def vertical_frame(scene: dict, steps: list) -> Path:
    """The scene's frame outpainted to 9:16, cached in movies/<movie>/vertical/ (made once per frame)."""
    src = ROOT / scene["frame"]
    out = src.parent / "vertical" / f"{src.stem}.png"
    step = {"id": "vertical_frame", "name": "vertical_frame", "model": OUTPAINT_ENDPOINT, "prompt": None,
            "inputs": {"frame": scene["frame"]}, "tool_calls": [], "outputs": {"image": str(out.relative_to(ROOT))}}
    if out.exists():
        step["outputs"]["cached"] = True
    else:
        import fal_client

        args = {"image_url": fal_client.upload_file(src), "aspect_ratio": "9:16"}
        r = fal_client.subscribe(OUTPAINT_ENDPOINT, arguments=args)
        url = (r.get("images") or [r.get("image")])[0]["url"]
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(httpx.get(url, timeout=120).content)
        step["tool_calls"] = [{"tool": "fal.subscribe", "arguments": args, "result": {"image_url": url}}]
        step["outputs"]["est_cost_usd"] = 0.04
    steps.append(step)
    return out


# ---------------------------------------------------------------- judge / revise


def judge(insp: dict, product_ref: str, concept: dict, steps: list, take: str) -> dict:
    tr = insp.get("transcript", {})
    lines = "\n".join(f"{s['t']}: {s['text']}" for s in tr.get("segments", [])) or "(no speech detected)"
    v = llm.chat_json("judge", JUDGE_SYSTEM,
                      f"Intended script:\n{concept['prompt']}\n\nTranscript:\n{lines}\n\n"
                      'JSON: {"scores": {"story": n, "product": n, "fidelity": n, "fun": n, "dialogue": n}, '
                      '"overall": n, "what_works": "...", "issues": ["..."], "fix": "concrete prompt changes"}',
                      images=[insp["sheet"], product_ref], temperature=0.2)
    if not isinstance(v.get("overall"), (int, float)):
        s = v.get("scores", {})
        v["overall"] = round(sum(s.values()) / max(len(s), 1), 1) if s else 0
    steps.append(_llm_step("judge", take=take, transcript=tr.get("text")))
    return v


def judge_take(clip: Path, product_ref: str, concept: dict, brief: dict, steps: list, take: str) -> dict:
    """QC (pipeline/judge.py): ffmpeg gate, then pass/fail checks by Gemini watching the clip; if Gemini fails,
    the same checks by Qwen on 24 frames + transcript."""
    try:
        v = judge_clip(clip, product_ref, concept["prompt"], concept["duration"], brief["text"], backend="gemini")
    except Exception as e:
        log(f"Gemini judge failed ({e!r}); falling back to Qwen on frames")
        try:
            v = judge_clip(clip, product_ref, concept["prompt"], concept["duration"], brief["text"], backend="qwen")
        except Exception as e2:
            # Never lose a rendered take because the inspector is down: keep it, ranked below any judged take.
            log(f"Qwen judge failed too ({e2!r}); keeping {take} unjudged")
            v = {"judge": "none", "model": None, "gate": {}, "checks": {}, "passed": False, "must_pass_failed": [],
                 "fix_type": None, "fix": "", "issues": [f"no judge available: {e!r}; {e2!r}"],
                 "rank": (False, -1, 0), "prompt": None, "duration_ms": 0}
    steps.append({"id": f"judge-{take}", "name": "judge", "model": v["model"],
                  "inputs": {"take": take, "clip": str(clip), "product_ref": product_ref, "backend": v["judge"]},
                  "prompt": v.pop("prompt"), "tool_calls": [],
                  "outputs": {k: v[k] for k in v if k != "duration_ms"}, "duration_ms": v["duration_ms"]})
    return v


def condense(concept: dict, seconds: int, steps: list) -> str:
    """Shorten a script for the fallback video model, keeping the frame, the product moment and the punchline."""
    v = llm.chat_json("condense", PLANNER_SYSTEM,
                      f"This script is {concept['duration']}s long but must now fit {seconds}s for a shorter video "
                      f"model. Keep the same starting frame, the product moment and the punchline. Use 3 timed beats "
                      f"covering 0-{seconds}s and at most 3 short quoted lines.\n\nSCRIPT\n{concept['prompt']}\n\n"
                      'JSON: {"prompt": "..."}', temperature=0.4, model=llm.CREATIVE_MODEL)
    steps.append(_llm_step("condense"))
    return qa(v["prompt"], None, steps)


def _render_extra(video_model: str, rng: random.Random) -> dict:
    extra = {"aspect_ratio": "9:16", "seed": rng.randrange(2**31)}
    if video_model.startswith("h3"):
        extra["prompt_expansion_mode"] = "quality"
    return extra


def revise(concept: dict, verdict: dict, steps: list) -> str:
    v = llm.chat_json("revise", PLANNER_SYSTEM,
                      f"This prompt was rendered and reviewed.\n\nPROMPT\n{concept['prompt']}\n\nREVIEW\n"
                      f"{json.dumps(verdict)}\n\nRewrite the prompt to fix the issues while keeping what works and "
                      'the same starting frame. JSON: {"prompt": "..."}', temperature=0.6, model=llm.CREATIVE_MODEL)
    steps.append(_llm_step("revise"))
    return qa(v["prompt"], None, steps)


# ---------------------------------------------------------------- main


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("brief", help="brief .md file, or a folder with a brief .md plus photos/audio")
    p.add_argument("--image", action="append", default=[], help="product photo (repeatable)")
    p.add_argument("--audio", action="append", default=[], help="soundtrack / voiceover to use")
    p.add_argument("--max-takes", type=int, default=2, help="renders allowed if the judge is unhappy (cost control)")
    p.add_argument("--seed", type=int, help="run seed for the random choices (default: fresh each run)")
    p.add_argument("--plan-only", action="store_true", help="stop after planning; spends no video credits")
    p.add_argument("--hd", action="store_true", help="render at 768P instead of 480P")
    a = p.parse_args()

    seed = a.seed if a.seed is not None else random.SystemRandom().randrange(1_000_000)
    rng = random.Random(seed)
    src = Path(a.brief).resolve()
    slug = src.stem
    run_id = f"{datetime.now():%Y%m%d-%H%M%S}-s{seed}"
    run_dir = ROOT / "outputs" / slug / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    started, run_t0 = now(), time.time()
    steps: list[dict] = []
    traces = {"brief": str(src.relative_to(ROOT)) if src.is_relative_to(ROOT) else str(src), "run_id": run_id,
              "run_seed": seed, "output_video": None, "started_at": started, "finished_at": None, "steps": steps}

    def save() -> None:
        traces["est_total_cost_usd"] = round(sum(float(s.get("outputs", {}).get("est_cost_usd", 0) or 0)
                                                 for s in steps if isinstance(s.get("outputs"), dict)), 3)
        (run_dir / "traces.json").write_text(json.dumps(traces, indent=2))

    try:
        brief = load_brief(src, a.image, a.audio, run_dir / "inputs")
        traces["brief_media"] = {"images": brief["images"], "audio": brief["audio"]}
        log(f"brief '{brief['title']}' run {run_id}: {len(brief['images'])} photo(s), {len(brief['audio'])} audio")

        soundtrack = None
        if brief["audio"]:
            track = Path(brief["audio"][0])
            soundtrack = {"path": str(track), "duration": media_duration(track), **llm.transcribe(track)}
            steps.append({"id": "soundtrack", "name": "transcribe_soundtrack", "model": llm.WHISPER_MODEL,
                          "inputs": {"audio": str(track)}, "prompt": None, "tool_calls": [], "outputs": soundtrack})
            log(f"soundtrack {soundtrack['duration']:.1f}s: {soundtrack['text'][:80]!r}")

        refs, product_desc = product_reference(brief, run_dir, steps)
        log(f"product reference: {refs} ({product_desc[:80]})")
        save()

        library = scene_catalog()
        # the best-fitting scenes for this brief, with some randomness so runs differ
        scenes = offer_scenes(library, rng, f"{brief['text']}\n\nProduct: {product_desc}")
        traces["scenes_offered"] = [{"scene_id": s["scene_id"], "match": s.get("match")} for s in scenes]
        log(f"scenes: {len(scenes)} frames from {len({s['movie'] for s in scenes})} films "
            f"(best matches for the brief out of {len(library)} frames, {len({s['movie'] for s in library})} films)")
        angles = rng.sample(CREATIVE_ANGLES, 2)
        concept = plan(brief, scenes, product_desc, soundtrack, angles, steps)
        scene = next(s for s in scenes if s["scene_id"] == concept["scene_id"])
        traces["concept"] = concept
        log(f"concept: {concept['title']} @ {concept['scene_id']} ({concept['duration']}s): {concept['logline']}")
        save()
        if a.plan_only:
            print(json.dumps(concept, indent=2))
            return

        frame = vertical_frame(scene, steps)
        log(f"vertical frame: {frame.relative_to(ROOT)}")
        takes, video_model = [], VIDEO_MODEL
        audio = soundtrack["path"] if soundtrack else None
        for n in range(1, a.max_takes + 1):
            name, take_t0 = f"take-{n:02d}", time.time()
            try:
                t = animate(frame, concept["prompt"], refs, video_model, concept["duration"], a.hd, run_dir, name,
                            _render_extra(video_model, rng), audio)
            except Exception as e:
                if video_model == FALLBACK_VIDEO_MODEL:
                    raise
                refused = "content_policy" in str(e) or "sensitive" in str(e)
                log(f"{name}: {video_model} {'refused the content' if refused else 'failed'}; "
                    f"switching to {FALLBACK_VIDEO_MODEL} ({FALLBACK_MAX_S}s)")
                steps.append({"id": f"{name}-refused", "name": "render_refused", "model": MODELS[video_model].endpoint,
                              "inputs": {"refused": refused}, "prompt": concept["prompt"], "tool_calls": [],
                              "outputs": {"error": str(e)[:600]}})
                video_model = FALLBACK_VIDEO_MODEL  # stays on the fallback for the rest of this run
                if concept["duration"] > FALLBACK_MAX_S:
                    concept = {**concept, "prompt": condense(concept, FALLBACK_MAX_S, steps), "duration": FALLBACK_MAX_S}
                    traces["concept"] = concept
                t = animate(frame, concept["prompt"], refs, video_model, concept["duration"], a.hd, run_dir, name,
                            _render_extra(video_model, rng), audio)
            steps.append({"id": name, "name": "render", "model": t["endpoint"],
                          "inputs": {"scene": scene["frame"], **t["inputs"]}, "prompt": concept["prompt"],
                          "tool_calls": [{"tool": "fal.submit", "arguments": t["arguments"], "result": t["output"]}],
                          "outputs": {"video": f"{name}.mp4", "est_cost_usd": t["est_cost_usd"]},
                          "duration_ms": int(t["seconds"] * 1000)})
            log(f"{name} rendered in {t['seconds']}s (~${t['est_cost_usd']})")
            verdict = judge_take(Path(t["video_path"]), refs[0], concept, brief, steps, name)
            takes.append({"take": name, "path": t["video_path"], "passed": verdict["passed"],
                          "rank": verdict["rank"], "verdict": verdict, "prompt": concept["prompt"]})
            log(f"{name} judged {'PASS' if verdict['passed'] else 'FAIL'} ({verdict['judge']}): "
                f"{'; '.join(verdict.get('issues', [])[:2])}")
            save()
            if verdict["passed"] or n == a.max_takes or verdict["judge"] == "none":
                break
            if time.time() - run_t0 + (time.time() - take_t0) > TIME_BUDGET_S:
                log(f"time budget: another take would end past {TIME_BUDGET_S // 60} min; keeping the best take so far")
                break
            if verdict["fix_type"] == "prompt":  # seed-only failures re-render the same prompt with a new seed
                concept = {**concept, "prompt": revise(concept, verdict, steps)}
            save()

        best = max(takes, key=lambda t: t["rank"])
        final = run_dir / "final.mp4"
        shutil.copy(best["path"], final)
        traces.update(output_video=str(final.relative_to(ROOT)), chosen_take=best["take"],
                      takes=[{k: t[k] for k in ("take", "passed", "rank")} for t in takes])
        traces["finished_at"] = now()
        log(f"done: {final.relative_to(ROOT)} ({best['take']}, {'passed' if best['passed'] else 'best of failed takes'}, ~${traces['est_total_cost_usd']})")
    except Exception as e:
        traces["error"] = repr(e)
        raise
    finally:
        traces["llm_calls"] = len(llm.CALLS)
        save()
        if traces["output_video"]:  # latest finished run also lives at outputs/<brief>/ for the submission
            shutil.copy(run_dir / "final.mp4", run_dir.parent / "final.mp4")
            shutil.copy(run_dir / "traces.json", run_dir.parent / "traces.json")


if __name__ == "__main__":
    main()
