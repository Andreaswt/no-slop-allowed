# Decisions log

One entry per decision: what we chose, why, and what we passed on. Newest at the bottom.

## 2026-11-28

### D1. Movie frame library is built once, in advance
- **Chosen:** prepare the frames and descriptions today, before the hidden briefs drop. Each run only picks from the library.
- **Why:** downloading during the 20-minute hidden-brief window is slow and could fail.
- **Passed on:** downloading clips live for every brief.

### D2. Product goes into the scene via the prompt
- **Chosen:** the video model adds the product (the scene is the first frame, the product is a reference image; see `pipeline/animate.py`, model `h3-ref`).
- **Why:** simplest path, and it already works end to end.
- **Passed on:** editing the still image first, then animating it. Revisit if the product keeps coming out wrong.

### D3. No orchestration framework
- **Chosen:** plain Python scripts. No LangChain, LangGraph or LangSmith.
- **Why:** the flow is a straight line with one retry loop. We must write our own `traces.json` anyway.
- **Passed on:** LangGraph (worth it for heavily branching agent flows), LangSmith (duplicates our trace).

### D4. Judge watches the whole video with Gemini
- **Chosen:** send the full clip to a Gemini Flash model (free AI Studio key, `GEMINI_API_KEY` in `.env`).
- **Why:** catches motion problems that still frames miss.
- **Passed on:** still frames to an image LLM (cheaper, misses motion).
- **Watch out for:** free-tier rate limits; Google may use free-tier inputs for training.

### D5. Keys live only in each person's local `.env`
- **Chosen:** `.env` is gitignored. Keys are shared privately, never committed. Code reads keys by name.

### D6. Judge rubric: one pass/fail check per failure mode
- **Chosen:** one pass/fail check per failure mode. Each failed check names the station the clip goes back to. Winning take = passes the most checks.
- **Why:** per the `write-judge-prompt` skill, models score 1 to 5 inconsistently; named failures double as feedback.
- **Passed on:** 1 to 5 scores with a pass rule.

### D7. Eval skills installed at project level
- **Chosen:** `ai-evals-course/evals-skills@write-judge-prompt` and `@validate-evaluator`, installed into `.claude/skills/` (lock file `skills-lock.json`).
- **Why:** reputable source (1.8K GitHub stars), directly covers designing a judge and checking it against human labels.
- **Passed on:** `bytedance` videoeval (paid third-party service), `superpowers@ai-video-generation` (install count looks inflated).

### D8. Judge loop: one call, must-pass vs info checks, max 3 retries
- **Chosen:** code checks first (free). Then one Gemini call checks every failure mode in `failure-modes.md` and returns JSON (pass/fail + reason per check). About 5 checks are **must-pass** and decide retries; the rest are **info only**, logged in `traces.json`.
- **On a must-pass fail:** prompt-fixable failures → LLM rewrites the prompt as a positive instruction → regenerate; seed-fixable failures → same prompt, new seed.
- **Max 3 retries** (up to 4 takes per brief). If none passes, keep the take that passed the most must-pass checks.
- **Why:** checks everything cheaply in one call without every clip failing something. "Don't do X" prompts work poorly on video models, so feedback is rewritten positively.
- **Passed on:** one judge call per check (too many calls on the free tier); all checks must-pass (almost nothing would ever pass).
- **Budget (from current traces):** ~$0.75 and ~30 s per take with `h3-ref`, so worst case ~$3 and ~2 to 3 min of generation per brief, plus judge time.

### D9. Which checks are must-pass, gate or info
- **Gate (code, free):** F1 broken clip, F2 black or frozen frames. Fail = regenerate before judging.
- **Must-pass (judge):** F4 product missing or barely shown, F5 product wrong, F6 garbled text (includes F20 captions), F7 face drift, F11 dead air, F13 product's point unclear.
- **Info only:** all other failure modes; logged in `traces.json`, never trigger a retry.
- **Rule:** must-pass only if noticeable in one watch, breaks the ad or looks like slop, fixable by a retry, and seen in our own clips.
- **Promote later if they keep appearing:** F8 style break; F3/F14 if we rely on model audio; F21 once we stitch clips.
- **Passed on:** making anatomy (F10) or small consistency glitches blocking: too common, would burn every retry.

### D10. Video generation runs on fal
- **Chosen:** all video (and product image) generation goes through fal, using `FAL_API_KEY` in `.env`.

### D11. Render at the lowest resolution possible to save credits
- **Chosen:** generate at each model's lowest resolution, and pick the image-to-video model on quality per credit. After researching the options, we went with MiniMax H3 at 480P (about $0.05/s; `--hd` gives 768P).
- **Why:** fal credits are limited.
- **Passed on:** Seedance 2.5 as the default (about $0.22/s even at 480p).

### D12. What a good video looks like
- **Chosen:** the clip looks like a real scene from the movie, with the brief's product placed into it in a fun way. It runs 10 to 20 s and has a little storyline (currently 10 to 15 s in one render).
- **Starting frames are never face close-ups:** they don't make good scenes. Scene 2 (the Spock close-up) was removed from the library.
- **Evaluated on the starter briefs** in `briefs/`, while spending few credits.

### D13. The harness has a built-in LLM (Groq)
- **Chosen:** an LLM inside the pipeline, using `GROQ_API_KEY`, makes the creative decisions: it picks the scene, writes the concept and prompt, and judges the result. Nothing is picked by hand or hardcoded per brief.
- **Passed on:** hand-written concept files (`run_concept.py`, removed).
- **How:** `uv run pipeline/run_brief.py <brief>`.

### D14. Briefs can include a photo and/or audio
- **Chosen:** a user can add product photos and audio to a brief, either as files in a brief folder, as links in the markdown, or with `--image` / `--audio`.
- **How:** photos become the product reference. Audio is transcribed, written into the scene and used as the soundtrack.

### D15. Runs on the same brief must differ
- **Chosen:** running the pipeline twice on the same brief gives different videos.
- **How:** a random run seed picks the creative angles, the scene subset and order, and the video seed; the planner runs at temperature 1.0. Each run is saved in its own folder under `outputs/<brief>/`.

### D16. Judge results live inside traces.json
- **Chosen:** each judgement is a `judge` step in `outputs/<brief>/traces.json`, right after the take it judged. F4 product missing is its own must-pass check (split out of F5): no product means the ad is useless, and "missing" and "wrong" need different prompt fixes.
- **Why:** one place to look; the people judging the hackathon see the evaluation in the trace.
- **Passed on:** separate `take-NN.judge.json` files per take.

### D17. Videos are vertical 9:16, generated vertically
- **Chosen:** every video is vertical (9:16) for TikTok and Reels. The landscape movie frame is first outpainted to 9:16 on fal (`bria/fibo-edit-1.5/expand`, $0.04, cached in `movies/<movie>/vertical/`), then the video is generated with `aspect_ratio=9:16`. Vertical is not an option flag; it is always on.
- **Why:** in a side-by-side test (`outputs/vertical-compare/`) this was composed for a phone, with people filling the frame, at about half the total cost of reframing.
- **Passed on:** reframing a finished landscape video with `minimax/h3-max/reframe-video` (keeps the exact video, but in wide shots the action is small with empty space above and below, and it costs a second render), asking the video model for 9:16 directly from the landscape frame (it recomposed the scene and changed the characters), and cropping with ffmpeg.
- **Also:** keep command-line flags to a minimum.

### D18. Judge implementation: Gemini watches the clip, Qwen on frames as fallback
- **Chosen:** `pipeline/judge.py`. ffmpeg gate first (F1, F2), then one Gemini call answers every failure-mode check as pass/fail on the whole video plus the product reference. Models tried in order: `gemini-3.5-flash`, `gemini-3.5-flash-lite`, `gemini-3.1-flash-lite`, with retries capped so a busy model fails fast. If Gemini fails, the same checks go to Qwen on Groq with 24 frames (two time-ordered sheets) plus the audio transcript.
- **Tested 2026-11-28:** `gemini-3.8-flash` was overloaded (503) and `gemini-2.5-flash` is closed to new keys; the three above accepted video. On the existing Nike clip Gemini agreed with a manual frame-by-frame check on 17 of 18 checks; it missed a style break (F8, info only). Judging took ~115 s per clip.
- **Not yet tested:** the Qwen fallback, and a full `run_brief.py` run with the new judge.
- **Passed on:** OpenAI Decisions API (pass/fail with probabilities and cheap, but images only, no video); the old 1 to 10 score judge as fallback (an average can hide a fatal flaw).

### D19. Judge hardening after the first end-to-end runs
- **What broke (first full run):** a 120 s Gemini timeout caused a 504 on take-02, the Qwen fallback exceeded Groq's free 7000 input tokens/min, and with both judges down the run crashed with no `final.mp4`.
- **Fixes:** Gemini timeout 240 s and step down to the next model on 429/500/503/504; thinking level LOW (judging ~130 s → ~30-80 s); lite models first (`gemini-3.5-flash-lite`, `gemini-3.1-flash-lite`, then `gemini-3.5-flash`); Qwen fallback sends one 24-frame sheet and only the must-pass checks; if both judges fail the take is kept as "unjudged" (ranked last) and the run still finishes; a 12-minute time budget stops new takes so hidden briefs fit the 20-minute window.
- **Explainability:** the judge gives a reason for every must-pass check, passes included, and per-check fix guidance that works around model weaknesses (F6: remove readable text instead of asking for correct words).
- **Verified 2026-11-28:** full Granola run finished in 5.4 min for ~$1.40. Take-01 failed F6 (garbled tablet text), the prompt was rewritten, take-02 passed all must-pass checks and became `final.mp4`. Qwen fallback answered in ~2 s on a real clip.
- **Known limit:** the judge misses subtle identity changes (take-02 swapped the officer in blue from a man to a woman and still passed F7). A narrow frame-comparison check for F7 is the next improvement.
- **Run hidden briefs in parallel** (one terminal per brief); back to back they will not fit 20 minutes.
