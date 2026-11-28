# /// script
# requires-python = ">=3.11"
# dependencies = ["fal-client>=0.7", "python-dotenv>=1.0", "httpx>=0.27"]
# ///
"""Step 2 of the video gen pipeline: keyframe image (+ optional product image) -> video clip via fal.

Renders at the model's lowest resolution by default to save credits; pass --hd for the higher tier.

CLI:
    uv run pipeline/animate.py --scene movies/startrek/2.png --prompt "Spock raises an eyebrow"
    uv run pipeline/animate.py --scene movies/startrek/4.png --product can.png \
        --prompt "The man in the sweater hands Scotty the can from Image 1"

Library:
    from animate import animate
    trace = animate("movies/startrek/2.png", "Spock raises an eyebrow")
    trace["video_path"]  # local mp4; the whole dict is meant to go into traces.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

import fal_client
import httpx
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")
# fal_client reads FAL_KEY; our .env names it FAL_API_KEY.
if "FAL_KEY" not in os.environ and os.environ.get("FAL_API_KEY"):
    os.environ["FAL_KEY"] = os.environ["FAL_API_KEY"]

DEFAULT_OUT_DIR = ROOT / "outputs" / "clips"


@dataclass(frozen=True)
class Model:
    endpoint: str
    res: tuple[str, str]  # (low, hd)
    usd_per_sec: tuple[float, float]  # fal list price at (low, hd), checked 2026-11-28
    build: Callable[[str, str | None, str, int, str], dict]  # (scene_url, product_url, prompt, duration, res)
    takes_product: bool = False
    note: str = ""


def _minimax_i2v(scene_url, product_url, prompt, duration, res):
    return {"image_url": scene_url, "prompt": prompt, "duration": duration, "resolution": res,
            "prompt_expansion_mode": "balanced"}


def _minimax_ref(scene_url, product_url, prompt, duration, res):
    # The scene is the exact first frame; the product is reference "Image 1".
    lead = ("Feature the product/brand shown in Image 1 exactly as it looks in Image 1. Keep the original set, "
            "characters, costumes, lighting and vintage film grain of the opening frame. ")
    return {"image_url": scene_url, "reference_image_urls": [product_url], "prompt": lead + prompt,
            "duration": duration, "resolution": res, "prompt_expansion_mode": "balanced"}


def _kling(scene_url, product_url, prompt, duration, res):
    return {"start_image_url": scene_url, "prompt": prompt, "duration": duration, "resolution": res}


def _seedance(scene_url, product_url, prompt, duration, res):
    lead = "Continue the exact scene of @Image1: same set, framing, characters, costumes, lighting and vintage film grain."
    if product_url:
        lead += " The product shown in @Image2 is physically present in the scene and looks exactly like @Image2."
    return {"prompt": f"{lead} {prompt}", "image_urls": [scene_url] + ([product_url] if product_url else []),
            "duration": str(duration), "resolution": "720p", "draft": res == "480p", "aspect_ratio": "auto",
            "generate_audio": True}


MODELS: dict[str, Model] = {
    # Cheapest: use for evaluator variants.
    "h3-turbo": Model("minimax/h3-max-turbo/image-to-video", ("480P", "768P"), (0.025, 0.04), _minimax_i2v,
                      note="H3 Max Turbo, unranked, half the price of H3"),
    # Best quality per dollar (Artificial Analysis I2V #7, Elo 1135).
    "h3": Model("minimax/h3/image-to-video", ("480P", "768P"), (0.05, 0.06), _minimax_i2v,
                note="MiniMax H3, AA #7"),
    "h3-max": Model("minimax/h3-max/image-to-video", ("480P", "768P"), (0.05, 0.08), _minimax_i2v,
                    note="fal post-trained H3, AA #13"),
    # Product placement: scene as first frame + product as a reference image.
    "h3-ref": Model("minimax/h3-max/reference-to-video", ("480P", "768P"), (0.05, 0.08), _minimax_ref,
                    takes_product=True, note="H3 Max reference-to-video"),
    # Premium options: higher ranked, much pricier.
    "kling": Model("kling/v4/image-to-video", ("720p", "1080p"), (0.157, 0.235), _kling,
                   note="Kling 4.0, AA #6, 720p minimum"),
    "seedance": Model("bytedance/seedance-2.5/us/reference-to-video", ("480p", "720p"), (0.2205, 0.473), _seedance,
                      takes_product=True, note="Seedance 2.5, AA #2, 480p = draft mode"),
}


def _upload(path: str | Path) -> str:
    if str(path).startswith(("http://", "https://")):
        return str(path)
    return fal_client.upload_file(Path(path))


def animate(
    scene: str | Path,
    prompt: str,
    product: str | Path | None = None,
    model: str | None = None,
    duration: int = 5,
    hd: bool = False,
    out_dir: str | Path = DEFAULT_OUT_DIR,
    name: str | None = None,
    extra: dict | None = None,
) -> dict:
    """Generate one clip and return a trace dict (inputs, fal request, local video path, est. cost)."""
    model = model or ("h3-ref" if product else "h3-turbo")
    if model not in MODELS:
        raise ValueError(f"unknown model {model!r}; choose from {sorted(MODELS)}")
    m = MODELS[model]
    if product and not m.takes_product:
        raise ValueError(f"{model} animates a single frame only; use --model h3-ref (or seedance) with --product.")
    if m.takes_product and model == "h3-ref" and not product:
        raise ValueError("h3-ref needs --product; use h3-turbo / h3 / h3-max for a plain scene.")

    tier = 1 if hd else 0
    res = m.res[tier]
    started = time.time()
    scene_url = _upload(scene)
    product_url = _upload(product) if product else None
    arguments = {**m.build(scene_url, product_url, prompt, duration, res), **(extra or {})}

    handle = fal_client.submit(m.endpoint, arguments=arguments)
    print(f"[animate] {model} @ {res} request {handle.request_id} queued", file=sys.stderr)
    for event in handle.iter_events(with_logs=True):
        if isinstance(event, fal_client.InProgress):
            for log in event.logs or []:
                print(f"[animate]   {log.get('message', '')}", file=sys.stderr)
    result = handle.get()

    video_url = result["video"]["url"]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = name or f"{datetime.now():%Y%m%d-%H%M%S}-{model}-{res.lower()}"
    video_path = out_dir / f"{stem}.mp4"
    with httpx.stream("GET", video_url, follow_redirects=True, timeout=300) as r:
        r.raise_for_status()
        with open(video_path, "wb") as f:
            for chunk in r.iter_bytes():
                f.write(chunk)

    trace = {
        "step": "animate",
        "model": model,
        "endpoint": m.endpoint,
        "request_id": handle.request_id,
        "inputs": {"scene": str(scene), "product": str(product) if product else None, "prompt": prompt,
                   "duration": duration, "resolution": res},
        "arguments": arguments,
        "output": {"video_url": video_url, "video_path": str(video_path),
                   **{k: result[k] for k in ("seed", "expanded_prompt", "draft_id") if result.get(k)}},
        "est_cost_usd": round(m.usd_per_sec[tier] * duration, 3),
        "seconds": round(time.time() - started, 1),
    }
    video_path.with_suffix(".json").write_text(json.dumps(trace, indent=2))
    trace["video_path"] = str(video_path)
    return trace


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog="models:\n" + "\n".join(
                                    f"  {k:9} {m.res[0]} ${m.usd_per_sec[0]}/s | hd {m.res[1]} ${m.usd_per_sec[1]}/s  {m.note}"
                                    for k, m in MODELS.items()))
    p.add_argument("--scene", required=True, help="keyframe image path or URL")
    p.add_argument("--prompt", required=True, help="what happens in the shot")
    p.add_argument("--product", help="product image path or URL (defaults the model to h3-ref)")
    p.add_argument("--model", choices=sorted(MODELS), help="default: h3-turbo, or h3-ref with --product")
    p.add_argument("--duration", type=int, default=5, help="seconds")
    p.add_argument("--hd", action="store_true", help="use the model's higher resolution tier")
    p.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    p.add_argument("--name", help="output file stem")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="override a raw model argument, e.g. --set prompt_expansion_mode=quality")
    a = p.parse_args()
    extra = {k: json.loads(v) if v[:1] in "0123456789[{tf\"" else v for k, v in (s.split("=", 1) for s in a.set)}
    trace = animate(a.scene, a.prompt, a.product, a.model, a.duration, a.hd, a.out_dir, a.name, extra)
    print(json.dumps(trace, indent=2))


if __name__ == "__main__":
    main()
