# /// script
# requires-python = ">=3.11"
# dependencies = ["fal-client>=0.7", "python-dotenv>=1.0", "httpx>=0.27"]
# ///
"""Render a concept (brief + movie frame + product + story prompt) into outputs/<brief>/.

A concept is the JSON the planning step produces (hand-written for now), e.g. pipeline/concepts/02-nike.json:
    {"brief": "briefs/02-nike.md", "scene": "movies/startrek/1.png", "product": "assets/products/nike.png",
     "model": "h3-ref", "duration": 15, "extra": {...}, "concept": "one-line idea", "prompt": "the shot script"}

    uv run pipeline/run_concept.py pipeline/concepts/02-nike.json        # renders a new take
    uv run pipeline/run_concept.py pipeline/concepts/02-nike.json --pick 2  # take-02 becomes final.mp4

Every take is appended to outputs/<brief>/traces.json, so the trace shows the whole search, not only the winner.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from animate import ROOT, animate  # noqa: E402


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("concept", help="concept JSON path")
    p.add_argument("--pick", type=int, help="mark take N as the final video instead of rendering")
    a = p.parse_args()

    concept_path = Path(a.concept)
    c = json.loads(concept_path.read_text())
    slug = Path(c["brief"]).stem
    out = ROOT / "outputs" / slug
    out.mkdir(parents=True, exist_ok=True)
    traces_path = out / "traces.json"
    traces = json.loads(traces_path.read_text()) if traces_path.exists() else {
        "brief": c["brief"], "output_video": None, "started_at": _now(), "finished_at": None, "steps": []}

    if a.pick:
        take = out / f"take-{a.pick:02d}.mp4"
        shutil.copy(take, out / "final.mp4")
        traces["output_video"] = str((out / "final.mp4").relative_to(ROOT))
        traces["chosen_take"] = take.name
        traces["finished_at"] = _now()
    else:
        n = sum(1 for s in traces["steps"] if s.get("name") == "animate") + 1
        t = animate(ROOT / c["scene"], c["prompt"], ROOT / c["product"] if c.get("product") else None,
                    c.get("model"), c.get("duration", 10), c.get("hd", False), out, f"take-{n:02d}", c.get("extra"))
        traces["steps"].append({
            "id": f"take-{n:02d}", "name": "animate", "model": t["endpoint"],
            "inputs": {"concept_file": str(concept_path), "concept": c.get("concept"), **t["inputs"]},
            "prompt": c["prompt"],
            "tool_calls": [{"tool": "fal.submit", "arguments": t["arguments"], "result": t["output"]}],
            "outputs": {"video": f"take-{n:02d}.mp4", "est_cost_usd": t["est_cost_usd"]},
            "duration_ms": int(t["seconds"] * 1000),
        })
        traces["est_total_cost_usd"] = round(sum(s["outputs"].get("est_cost_usd", 0) for s in traces["steps"]), 3)
        print(f"{slug}: take-{n:02d}.mp4  ~${t['est_cost_usd']}  {t['seconds']}s")
    traces_path.write_text(json.dumps(traces, indent=2))


if __name__ == "__main__":
    main()
