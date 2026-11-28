# /// script
# requires-python = ">=3.11"
# dependencies = ["google-genai>=1.0", "python-dotenv>=1.0", "httpx>=0.27", "pillow>=10.3", "fal-client>=0.7"]
# ///
"""QC station: judge one rendered clip against failure-modes.md (decisions D6, D8, D9).

1. Gate (ffmpeg, free): F1 broken clip, F2 black or frozen frames. A failed gate skips the judge.
2. Judge: one pass/fail per check, in one call. Backend "gemini" watches the whole clip; backend "qwen" (fallback)
   sees one 24-frame sheet plus the audio transcript, and answers only the must-pass checks. Both get the product
   reference.
3. Verdict: passes only if every must-pass check passes. Each failure says how to fix it:
   "seed" = re-render the same prompt, "prompt" = rewrite the prompt first.

    uv run pipeline/judge.py outputs/02-nike/final.mp4 --product assets/products/nike.png \
        --script "0-4s: ... Sound: ..." --duration 12

Needs GEMINI_API_KEY (gemini) or GROQ_API_KEY (qwen) in .env, and ffmpeg on PATH. Add --backend qwen to test
the fallback.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

# Tried in order when a model is busy or slow. Tested 2026-11-28: 3.8-flash was overloaded (503); these three
# accepted video. Cheaper, faster lite models first (3.5-flash-lite caught garbled text in a live run); full flash
# is the last resort.
GEMINI_MODELS = ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-3.5-flash"]
STEP_DOWN_CODES = (429, 500, 503, 504)
# Judging one clip took 95-130 s, so a 120 s timeout caused 504s. Few SDK retries: step down a model instead.
GEMINI_HTTP = types.HttpOptions(timeout=240_000, retry_options=types.HttpRetryOptions(attempts=2))
GEMINI_THINKING = types.ThinkingConfig(thinking_level="LOW")  # pass/fail checks need little deliberation; much faster
# qwen backend: one 24-frame sheet. Groq's free tier allows 7000 input tokens/min and charges a large, roughly fixed
# amount per image, so two images (sheet + product) fit where three (two sheets + product) did not.
SHEET_FRAMES = 24
SHEET_FRAME_WIDTH = 240
INLINE_LIMIT = 15 * 1024 * 1024  # bigger clips go through the Files API

# (id, name, question the judge answers, tier, fix). Mirrors failure-modes.md.
CHECKS = [
    ("F4", "product missing", "Is the product clearly visible for at least one full second?", "must", "prompt"),
    ("F5", "product wrong", "Does the product match the reference image (shape, colours, logo)?", "must", "prompt"),
    ("F6", "garbled text", "Is every piece of visible text, logo or caption readable and correct, with no "
                           "nonsense letters and no subtitles nobody asked for? (Pass if there is no text.)", "must",
     "prompt"),
    ("F7", "face drift", "Do the characters keep the same faces and identity from start to end?", "must", "seed"),
    ("F11", "dead air", "Does something meaningful happen throughout, with no stretch of 3+ seconds where nothing "
                        "moves or changes?", "must", "prompt"),
    ("F13", "product's point unclear", "Would a viewer understand what the product is or does from this clip, "
                                       "given the brief?", "must", "prompt"),
    ("F8", "style break", "Does every shot look like the same old film (grain, colour, lighting era), with no "
                          "glossy modern-ad look?", "info", "prompt"),
    ("F9", "continuity error", "Do objects stay consistent (nothing appears, vanishes or duplicates)?", "info", "seed"),
    ("F10", "anatomy or physics", "Are hands, bodies and physics natural (no extra fingers, melting, passing "
                                  "through objects)?", "info", "seed"),
    ("F12", "script not followed", "Do the beats of the intended script happen, in order?", "info", "prompt"),
    ("F14", "bad audio or dialogue", "Is the audio fitting, with any spoken lines clear and sensible?", "info",
     "prompt"),
    ("F16", "occlusion failure", "Where hair, clothes or objects overlap limbs, do they stay separate?", "info",
     "seed"),
    ("F17", "fine detail loss", "Do teeth, eyes and small details stay intact?", "info", "seed"),
    ("F18", "background drift", "Does the set stay stable (no warping, flicker or changing geometry)?", "info",
     "seed"),
    ("F19", "costume or prop drift", "Do costumes and props stay the same throughout?", "info", "seed"),
    ("F22", "morph or jump cut", "Is the clip free of unnatural morphs and jarring cuts within a shot?", "info",
     "seed"),
    ("F23", "unnatural motion", "Does movement look natural (not floaty, robotic or geometry-breaking)?", "info",
     "prompt"),
    ("F24", "lighting or colour drift", "Do lighting and colour stay consistent, with the product lit like the "
                                        "scene?", "info", "prompt"),
]
MUST = [c[0] for c in CHECKS if c[3] == "must"]
FIX = {c[0]: c[4] for c in CHECKS}
NAME = {c[0]: c[1] for c in CHECKS}

SYSTEM = """You are the quality-control judge for short video ads that place a product into a scene from a classic
movie. You receive the clip (either the video itself, or frame sheets in time order plus an audio transcript) and a
reference image of the product.
Answer every check strictly with true (pass) or false (fail). Give a short reason, pointing at what you saw and when
(e.g. "at 6s the man's face changes"), for every must-pass check (F4, F5, F6, F7, F11, F13) whether it passed or
failed, and for any other check that failed. Fail a check only for problems a normal viewer would notice.
Then write "fix": concrete changes to the video prompt that would fix the failed checks, phrased as positive
instructions (say what should happen, not what to avoid). Empty if nothing failed. Use this guidance, because some
problems cannot be fixed by asking the video model to try harder:
- F6 garbled text: video models cannot render readable text. Remove readable text from the shot: screens seen at an
  angle, from behind or slightly out of focus; show the result through a character's reaction, an icon or a colour
  change. Never ask for specific words on screen.
- F4 product missing: give the product its own beat of at least two seconds, large in frame.
- F5 product wrong: describe the product's real look from the reference (shape, colours, logo) and keep it large.
- F11 dead air: fill the quiet stretch with one clear physical action.
- F13 point unclear: show what the product does as a visible change in the scene, not as text."""


def _probe_duration(clip: Path) -> float | None:
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(clip)],
                       capture_output=True, text=True)
    try:
        return float(r.stdout.strip())
    except ValueError:
        return None


def gate(clip: Path, expected_s: float) -> dict:
    """F1 broken clip, F2 black or frozen frames. Free and objective, so it runs before the judge."""
    dur = _probe_duration(clip) if clip.exists() else None
    f1_ok = dur is not None and dur >= 0.6 * expected_s
    f1 = {"pass": f1_ok, "reason": f"duration {dur}s, expected ~{expected_s}s" if dur else "missing or unreadable"}
    if not f1_ok:
        return {"F1": f1, "F2": {"pass": False, "reason": "skipped: clip is broken"}}
    r = subprocess.run(["ffmpeg", "-v", "info", "-i", str(clip), "-vf",
                        "blackdetect=d=1:pix_th=0.10,freezedetect=d=3", "-an", "-f", "null", "-"],
                       capture_output=True, text=True)
    black = re.findall(r"black_start:([\d.]+)", r.stderr)
    frozen = re.findall(r"freeze_start: ([\d.]+)", r.stderr)
    f2_ok = not black and not frozen
    reason = "ok" if f2_ok else f"black from {black}s, frozen from {frozen}s"
    return {"F1": f1, "F2": {"pass": f2_ok, "reason": reason}}


def _video_part(client: genai.Client, clip: Path) -> types.Part:
    if clip.stat().st_size <= INLINE_LIMIT:
        return types.Part.from_bytes(data=clip.read_bytes(), mime_type="video/mp4")
    f = client.files.upload(file=clip)
    while f.state and f.state.name == "PROCESSING":
        time.sleep(2)
        f = client.files.get(name=f.name)
    return types.Part.from_uri(file_uri=f.uri, mime_type="video/mp4")


def _frame_sheet(clip: Path, dur: float) -> Path:
    """One contact sheet of SHEET_FRAMES evenly spaced frames, read left to right then top to bottom."""
    out = clip.with_name(f"{clip.stem}.judge-sheet.jpg")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(clip), "-vf",
                    f"fps={SHEET_FRAMES}/{dur:.2f},scale={SHEET_FRAME_WIDTH}:-2,tile=6x4", "-frames:v", "1", str(out)],
                   check=True)
    return out


def _ask_gemini(clip: Path, product: Path, user: str) -> tuple[dict, str]:
    client = genai.Client(http_options=GEMINI_HTTP)
    mime = "image/png" if product.suffix.lower() == ".png" else "image/jpeg"
    contents = [_video_part(client, clip), types.Part.from_bytes(data=product.read_bytes(), mime_type=mime), user]
    config = types.GenerateContentConfig(system_instruction=SYSTEM, temperature=0.2, thinking_config=GEMINI_THINKING,
                                         response_mime_type="application/json")
    for model in GEMINI_MODELS:
        try:
            resp = client.models.generate_content(model=model, contents=contents, config=config)
            return json.loads(resp.text), model
        except genai.errors.APIError as e:
            if e.code not in STEP_DOWN_CODES or model == GEMINI_MODELS[-1]:
                raise
    raise RuntimeError("unreachable")


def _ask_qwen(clip: Path, product: Path, user: str, dur: float) -> tuple[dict, str]:
    import llm  # the team's Groq client; it falls back to fal by itself when Groq's quota runs out
    from inspect_clip import transcript

    from PIL import Image

    sheet = _frame_sheet(clip, dur)
    small = clip.with_name(f"{clip.stem}.judge-product.jpg")  # downsized so the request fits Groq's token limit
    with Image.open(product) as im:
        im.convert("RGB").resize((512, round(512 * im.height / im.width))).save(small, quality=85)
    product = small
    tr = transcript(clip)
    lines = "\n".join(f"{s['t']}: {s['text']}" for s in tr.get("segments", [])) or "(no speech detected)"
    user = (f"Image 1 is a sheet of {SHEET_FRAMES} evenly spaced frames from the clip ({dur:.1f}s), in time order "
            "left to right then top to bottom. Image 2 is the product reference.\n"
            f"AUDIO TRANSCRIPT\n{lines}\n\n{user}")
    out = llm.chat_json("judge_checks", SYSTEM, user, images=[sheet, product], temperature=0.2)
    return out, llm.CALLS[-1]["model"]


def judge_clip(clip: str | Path, product_ref: str | Path, script: str, expected_s: float, brief: str = "",
               backend: str = "gemini") -> dict:
    """Verdict for one clip. Raises if the backend fails, so the caller can fall back to the other one."""
    clip, started = Path(clip), time.time()
    g = gate(clip, expected_s)
    if not all(v["pass"] for v in g.values()):
        failed = [k for k, v in g.items() if not v["pass"]]
        return {"judge": "gate", "model": None, "gate": g, "checks": {}, "passed": False,
                "must_pass_failed": failed, "fix_type": "seed", "fix": "",
                "issues": [f"{k}: {g[k]['reason']}" for k in failed], "rank": (False, 0, 0), "prompt": None,
                "duration_ms": int((time.time() - started) * 1000)}

    # The qwen fallback asks only the must-pass checks: the full list does not fit Groq's free token limit.
    asked = CHECKS if backend == "gemini" else [c for c in CHECKS if c[3] == "must"]
    checklist = "\n".join(f"- {cid} ({name}): {q}" for cid, name, q, _, _ in asked)
    user = (f"BRIEF\n{brief}\n\nINTENDED SCRIPT\n{script}\n\nCHECKS\n{checklist}\n\n"
            'Reply as JSON: {"pass": {"F4": true, ...every check id...}, '
            '"reasons": {"<every must-pass id, and any failed id>": "..."}, "fix": "..."}')
    if backend == "gemini":
        out, model = _ask_gemini(clip, Path(product_ref), user)
    else:
        out, model = _ask_qwen(clip, Path(product_ref), user, _probe_duration(clip))

    verdicts, reasons = out.get("pass", {}), out.get("reasons", {})
    # Anything not answered as a clear true counts as a fail: never pass a clip we did not inspect.
    checks = {cid: {"pass": verdicts.get(cid) is True,
                    "reason": reasons.get(cid, "" if verdicts.get(cid) is True else "judge gave no answer")}
              for cid, *_ in asked}
    failed = [c for c in MUST if not checks[c]["pass"]]
    info_failed = [c for c in checks if c not in MUST and not checks[c]["pass"]]
    # Any prompt-fixable failure means the prompt gets rewritten; only seed-fixable failures re-roll the same prompt.
    fix_type = None if not failed else ("prompt" if any(FIX[c] == "prompt" for c in failed) else "seed")
    return {"judge": backend, "model": model, "gate": g, "checks": checks, "passed": not failed,
            "must_pass_failed": failed, "info_failed": info_failed, "fix_type": fix_type, "fix": out.get("fix", ""),
            "issues": [f"{c} {NAME[c]}: {checks[c]['reason']}" for c in failed],
            # best take: passed first, then most must-pass checks passed, then fewest info failures
            "rank": (not failed, len(MUST) - len(failed), -len(info_failed)),
            "prompt": {"system": SYSTEM, "user": user}, "duration_ms": int((time.time() - started) * 1000)}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("clip")
    p.add_argument("--product", required=True, help="product reference image")
    p.add_argument("--script", default="", help="the intended video prompt")
    p.add_argument("--duration", type=float, default=10, help="expected clip length in seconds")
    p.add_argument("--backend", choices=["gemini", "qwen"], default="gemini")
    a = p.parse_args()
    v = judge_clip(a.clip, a.product, a.script, a.duration, backend=a.backend)
    v.pop("prompt")
    print(json.dumps(v, indent=2))
