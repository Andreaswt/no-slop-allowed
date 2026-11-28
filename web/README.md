# No Slop Allowed: web UI

A single page on top of the harness (`pipeline/run_brief.py`). Type a brief, drop in photos, audio or video, and get the final vertical film plus every take the critic judged.

```bash
cd web
npm install
npm run dev        # http://localhost:3000
```

It needs the same setup as the pipeline: `uv`, `ffmpeg`, and `FAL_API_KEY` + `GROQ_API_KEY` in the repo-root `.env`, plus `GEMINI_API_KEY` so the judge watches the whole clip (without it the judge falls back to Qwen on frames).

How it works (the harness itself is not modified):
- `POST /api/runs` writes the brief and uploads to `web/.runs/<id>/` and runs `uv run pipeline/run_brief.py web/.runs/<id>`. A video upload is turned into a still (product photo) and its soundtrack, since the harness takes photos and audio.
- `GET /api/runs/<id>` reports progress parsed from the harness's `[harness]` log lines, and reads `traces.json` when the run ends. Finished runs are rebuilt from `outputs/<id>/` after a server restart.
- `GET /api/media?p=…` serves files from `outputs/`, `movies/` and the uploads.
