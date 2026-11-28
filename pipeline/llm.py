"""LLM client used by the harness: text planning (gpt-oss), vision judging (qwen), audio transcription (whisper).

Groq is the primary provider. When its free-tier quota is exhausted (a 429 asking to wait more than a minute,
e.g. the daily token cap), calls fall back to the same kind of model on fal (OpenRouter router / fal whisper),
which bills fal credits. Every call is appended to CALLS so the harness can write it into traces.json.
"""

from __future__ import annotations

import base64
import json
import os
import re
import sys
import time
from pathlib import Path

import httpx
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

API = "https://api.groq.com/openai/v1"
TEXT_MODEL = "openai/gpt-oss-120b"
VISION_MODEL = "qwen/qwen3.8-27b"
WHISPER_MODEL = "whisper-large-v3-turbo"

FAL_CHAT_ENDPOINT = "openrouter/router/openai/v1/chat/completions"
# Writing (concepts, director, rewrites) uses a frontier model on fal; Groq's TEXT_MODEL is its fallback.
CREATIVE_MODEL = "anthropic/claude-opus-5.5"
FALLBACK = {TEXT_MODEL: "openai/gpt-oss-120b", VISION_MODEL: "google/gemini-3-flash-preview"}

CALLS: list[dict] = []


class QuotaExhausted(RuntimeError):
    """Groq wants us to wait longer than is reasonable mid-run."""


def _headers() -> dict:
    key = os.environ.get("GROQ_API_KEY")
    if not key:
        raise RuntimeError("GROQ_API_KEY is not set (add it to .env)")
    return {"Authorization": f"Bearer {key}"}


def _post(path: str, **kw) -> dict:
    for attempt in range(8):
        r = httpx.post(f"{API}{path}", headers=_headers(), timeout=180, **kw)
        if r.status_code in (429, 500, 502, 503) and attempt < 7 and "Request too large" not in r.text:
            # Free-tier rate limits are per minute; wait as long as Groq asks.
            m = re.search(r"try again in (?:(\d+)m)?([\d.]+)s", r.text)
            wait = (int(m.group(1) or 0) * 60 + float(m.group(2))) if m else 5 * (attempt + 1)
            if wait > 60:
                raise QuotaExhausted(f"Groq {path}: {r.text[:300]}")
            time.sleep(wait + 1)
            continue
        if r.status_code >= 400:
            raise RuntimeError(f"Groq {path} {r.status_code}: {r.text[:500]}")
        return r.json()
    raise RuntimeError("unreachable")


def _parse_json(text: str) -> dict:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        raise ValueError(f"no JSON object in LLM reply: {text[:300]}")
    return json.loads(m.group(0))


def _image_part(path: str | Path, max_side: int = 1600) -> dict:
    """Downscaled JPEG data URL: Groq rejects large request bodies (e.g. a 4096px product photo)."""
    from io import BytesIO

    from PIL import Image

    im = Image.open(path).convert("RGB")
    im.thumbnail((max_side, max_side))
    buf = BytesIO()
    im.save(buf, "JPEG", quality=85)
    data = base64.b64encode(buf.getvalue()).decode()
    return {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{data}"}}


def chat_json(purpose: str, system: str, user: str, images: list[str | Path] | None = None,
              temperature: float = 0.7, model: str | None = None) -> dict:
    """One chat call that must return a JSON object. Images switch it to the vision model."""
    model = model or (VISION_MODEL if images else TEXT_MODEL)
    if model == CREATIVE_MODEL:
        try:
            return _creative(purpose, system, user, temperature)
        except Exception as e:  # never block a run on the frontier model: fall back to Groq
            print(f"[llm] {CREATIVE_MODEL} failed ({e!r}); falling back to {TEXT_MODEL}", file=sys.stderr)
            model = TEXT_MODEL
    content: list | str = user
    if images:
        content = [{"type": "text", "text": user}] + [_image_part(p) for p in images]
    body = {"model": model, "temperature": temperature,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": content}]}
    if model == TEXT_MODEL:
        body.update(response_format={"type": "json_object"}, reasoning_effort="medium", max_completion_tokens=8000)
    else:
        # The vision model's free tier allows ~1000 output tokens/min: no hidden reasoning, short answers.
        body.update(reasoning_effort="none", max_completion_tokens=900)
    started = time.time()
    last_err = None
    provider = "groq"
    for attempt in range(3):  # retry on malformed JSON
        try:
            if provider == "groq":
                reply = _post("/chat/completions", json=body)
            else:
                reply = _fal_chat(body)
        except QuotaExhausted:
            provider, model = "fal", FALLBACK[model]
            body = {k: v for k, v in body.items() if k not in ("reasoning_effort", "max_completion_tokens")}
            body.update(model=model, max_tokens=8000)
            reply = _fal_chat(body)
        except RuntimeError as e:
            # Groq's JSON mode sometimes rejects its own output; retry, and finally without JSON mode.
            if "json_validate_failed" not in str(e) or attempt == 2:
                raise
            last_err = e
            if attempt == 1:
                body.pop("response_format", None)
            continue
        text = reply["choices"][0]["message"].get("content") or ""
        try:
            out = _parse_json(text)
            break
        except (ValueError, json.JSONDecodeError) as e:
            last_err = e
    else:
        raise RuntimeError(f"{purpose}: LLM never returned valid JSON ({last_err})")
    CALLS.append({"purpose": purpose, "model": model, "provider": provider, "temperature": temperature, "system": system, "user": user,
                  "images": [str(p) for p in images or []], "response": out, "usage": reply.get("usage"),
                  "duration_ms": int((time.time() - started) * 1000)})
    return out


def _fal_chat(body: dict) -> dict:
    """OpenAI-style chat completion on fal, through fal's queue (the same route video renders use; the sync host
    fal.run is not reachable from every network)."""
    import fal_client

    os.environ.setdefault("FAL_KEY", os.environ.get("FAL_API_KEY", ""))
    return fal_client.subscribe(FAL_CHAT_ENDPOINT, arguments=body)


EMBED_ENDPOINT = "openrouter/router/openai/v1/embeddings"
EMBED_MODEL = "openai/text-embedding-3-small"


def embed(texts: list[str], dims: int = 256) -> list[list[float]]:
    """Unit-length text embeddings via fal (OpenRouter), batched. Used to rank movie scenes against a brief."""
    import fal_client

    os.environ.setdefault("FAL_KEY", os.environ.get("FAL_API_KEY", ""))
    out: list[list[float]] = []
    for i in range(0, len(texts), 128):
        r = fal_client.subscribe(EMBED_ENDPOINT, arguments={"model": EMBED_MODEL, "input": texts[i:i + 128],
                                                            "dimensions": dims})
        out += [d["embedding"] for d in sorted(r["data"], key=lambda d: d.get("index", 0))]
    return out


def _fal_transcribe(audio_path: str | Path) -> dict:
    import fal_client

    os.environ.setdefault("FAL_KEY", os.environ.get("FAL_API_KEY", ""))
    r = fal_client.subscribe("fal-ai/whisper", arguments={"audio_url": fal_client.upload_file(Path(audio_path)),
                                                          "chunk_level": "segment"})
    return {"text": (r.get("text") or "").strip(),
            "segments": [{"t": [round(x, 1) for x in c["timestamp"]], "text": c["text"].strip()}
                         for c in r.get("chunks", []) if c.get("timestamp") and None not in c["timestamp"]]}


def _creative(purpose: str, system: str, user: str, temperature: float) -> dict:
    started = time.time()
    body = {"model": CREATIVE_MODEL, "temperature": temperature, "max_tokens": 8000,
            "messages": [{"role": "system", "content": system + "\n\nReply with one JSON object only."},
                         {"role": "user", "content": user}]}
    for attempt in range(2):
        reply = _fal_chat(body)
        try:
            out = _parse_json(reply["choices"][0]["message"].get("content") or "")
            break
        except (ValueError, json.JSONDecodeError):
            if attempt == 1:
                raise
    CALLS.append({"purpose": purpose, "model": CREATIVE_MODEL, "provider": "fal", "temperature": temperature,
                  "system": system, "user": user, "images": [], "response": out, "usage": reply.get("usage"),
                  "duration_ms": int((time.time() - started) * 1000)})
    return out


def transcribe(audio_path: str | Path) -> dict:
    """Timestamped transcript of an audio (or video) file via Groq Whisper (fal whisper if Groq is exhausted)."""
    try:
        with open(audio_path, "rb") as f:
            r = _post("/audio/transcriptions", data={"model": WHISPER_MODEL, "response_format": "verbose_json"},
                      files={"file": (Path(audio_path).name, f)})
    except QuotaExhausted:
        return _fal_transcribe(audio_path)
    return {"text": (r.get("text") or "").strip(),
            "segments": [{"t": [round(s["start"], 1), round(s["end"], 1)], "text": s["text"].strip()}
                         for s in r.get("segments", [])]}
