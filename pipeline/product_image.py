# /// script
# requires-python = ">=3.11"
# dependencies = ["fal-client>=0.7", "python-dotenv>=1.0", "httpx>=0.27"]
# ///
"""Make a clean product reference shot (for the video model) from brand references such as a logo or og:image.

    uv run pipeline/product_image.py --out assets/products/nike.png --ref assets/products/nike-og.jpg \
        --prompt "Studio product photo of a pair of Nike running sneakers with this swoosh"
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import fal_client
import httpx
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")
if "FAL_KEY" not in os.environ and os.environ.get("FAL_API_KEY"):
    os.environ["FAL_KEY"] = os.environ["FAL_API_KEY"]

ENDPOINT = "fal-ai/nano-banana-2/edit"  # $0.08/image at 1K
TEXT_ENDPOINT = "fal-ai/nano-banana-2"  # same price, no reference images


def product_image(prompt: str, refs: list, out: str | Path, web_search: bool = False) -> dict:
    urls = [str(r) if str(r).startswith("http") else fal_client.upload_file(Path(r)) for r in refs]
    arguments = {"prompt": prompt, "resolution": "1K", "aspect_ratio": "1:1", "enable_web_search": web_search}
    endpoint = ENDPOINT
    if urls:
        arguments["image_urls"] = urls
    else:
        endpoint = TEXT_ENDPOINT  # nothing to edit from: generate the product shot from the description alone
    result = fal_client.subscribe(endpoint, arguments=arguments)
    url = result["images"][0]["url"]
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_bytes(httpx.get(url, timeout=120).content)
    return {"step": "product_image", "endpoint": endpoint, "arguments": arguments,
            "output": {"image_url": url, "path": str(out)},
            "est_cost_usd": 0.08 + (0.015 if web_search else 0)}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--prompt", required=True)
    p.add_argument("--ref", action="append", default=[], help="reference image path/URL (repeatable)")
    p.add_argument("--out", required=True)
    p.add_argument("--web-search", action="store_true", help="let the model look up what the product looks like")
    a = p.parse_args()
    print(json.dumps(product_image(a.prompt, a.ref, a.out, a.web_search), indent=2))
