# Failure modes

What can go wrong with a clip, how we detect it, and which station fixes it.
Draft from Mishara, 2026-11-28. Examples come from the first takes in `outputs/*/take-01.sheet.jpg`. Add to it.

**How to read this**
- **Check by:** `code` = free automatic check (ffmpeg); `judge` = Gemini watches the clip and answers pass/fail.
- **Sends back to:** the station that can fix it if the check fails.
  - `regen-seed`: same prompt, new random seed (cheapest)
  - `regen-prompt`: rewrite the prompt using the judge's reason
  - `re-pick`: choose a different movie frame or concept

## Tiers (see D9 in decisions.md)

- **gate** (code, before the judge; fail = regenerate): F1, F2
- **must-pass** (judge; fail = retry, max 3): F5 (includes F4), F6 (includes F20), F7, F11, F13
- **info** (logged in traces.json, never blocks): everything else

Rule for must-pass: noticeable in one watch, breaks the ad or looks like slop, a retry can fix it, and we have seen it in our own clips.

## A. Technical (code checks, run first)

| ID | Failure | What it looks like | Check by | Sends back to |
|---|---|---|---|---|
| F1 | Broken clip | File missing, unreadable, or wrong length | code | regen-seed |
| F2 | Black or frozen frames | Black screen, or the image stops moving | code | regen-seed |
| F3 | No audio | Silent track when sound was asked for | code | regen-seed |

## B. Product

| ID | Failure | What it looks like | Seen in | Check by | Sends back to |
|---|---|---|---|---|---|
| F4 | Product missing or barely shown | Product never appears, or only for a moment | | judge | regen-prompt |
| F5 | Product wrong | Shape, colour or logo does not match the reference image | | judge | regen-prompt |
| F6 | Garbled text | Nonsense letters on screens, labels or logos | Granola: the tablet's notes are gibberish | judge | regen-prompt |

## C. Film feel

| ID | Failure | What it looks like | Seen in | Check by | Sends back to |
|---|---|---|---|---|---|
| F7 | Character face drift | An actor turns into a different-looking person partway through | EP-133, Granola, Nike: faces change by the end | judge | regen-seed |
| F8 | Style break | Shots look glossy and modern, not like old film | Nike: product close-ups look like a modern ad | judge | regen-prompt |
| F9 | Continuity error | Objects appear, vanish or duplicate | Nike: a spare shoe is left on the floor while he wears both | judge | regen-seed |

## D. Motion

| ID | Failure | What it looks like | Seen in | Check by | Sends back to |
|---|---|---|---|---|---|
| F10 | Anatomy or physics glitch | Extra fingers, melting hands, bodies passing through things | | judge | regen-seed |
| F11 | Dead air | Nothing happens for several seconds | EP-133: the last ~5 seconds barely move | judge | regen-prompt |

## E. Story and brief

| ID | Failure | What it looks like | Seen in | Check by | Sends back to |
|---|---|---|---|---|---|
| F12 | Script not followed | Beats from the timed prompt are missing or out of order | | judge | regen-prompt |
| F13 | Product's point unclear | A viewer would not know what the product does | Granola: shows a tablet, not "AI meeting notes" | judge | re-pick |
| F14 | Bad audio or dialogue | Tagline mumbled, wrong words, sound does not fit | | judge (+ transcript) | regen-prompt |

## F. Across runs (checked per batch, not per clip)

| ID | Failure | What it looks like | Check by | Sends back to |
|---|---|---|---|---|
| F15 | Sameness | Same frame or concept as recent runs | code (compare with past concepts) | re-pick |

## G. Reported online, not yet seen in our clips

Source: a Grok summary of creator complaints on X about Sora, Kling, Runway, MiniMax/Hailuo, Seedance, Veo and Luma (2026-11-28). These are second-hand, so treat them as things to watch for, not confirmed failures in our own output.

**Already covered above** (the reports add detail):
- Extra or fused fingers, merging legs, bodies losing shape, floating or passing through objects → **F10**
- Faces, hair or body changing across frames → **F7**
- Plastic skin, CGI sheen, no grain → **F8**
- Warped text, jittering shapes → **F6**
- Real products, logos or cars never quite matching → **F5**
- Missing sound → **F3**
- Actions or camera moves mistimed → **F12**

**New:**

| ID | Failure | What it looks like | Check by | Sends back to |
|---|---|---|---|---|
| F16 | Occlusion failure | Hair, clothes or objects melt into hands or limbs where they overlap | judge | regen-seed |
| F17 | Fine detail loss | Teeth become a white bar, jewellery or small details smear | judge | regen-seed |
| F18 | Background drift | Set, walls or floor texture warp, flicker or change geometry | judge | regen-seed |
| F19 | Costume or prop drift | Clothing or accessories change or vanish partway through | judge | regen-seed |
| F20 | Hallucinated captions | Subtitles or text appear that nobody asked for | judge | regen-prompt |
| F21 | Format mismatch | Wrong resolution, aspect ratio, duration or extra audio streams, which breaks stitching later | code (ffprobe) | regen-seed |
| F22 | Morph or jump cut | Smooth unnatural morph between states, or a jarring cut inside one clip | judge | regen-seed |
| F23 | Unnatural motion | Floaty, uniform or robotic movement; geometry breaks on big camera moves | judge | regen-prompt |
| F24 | Lighting or colour drift | Lighting or colour grade shifts partway through, or the product is lit differently from the scene | judge | regen-prompt |

**Design notes from the same reports** (not per-clip checks; pipeline lessons):
- **High variance:** the same prompt gives very different results. This supports making several takes and letting the judge pick.
- **Complex scenes break more:** more characters, interactions and camera moves mean more failures. Keep each script to a few simple beats.
- **Separate look from motion:** creators often fix the image first (image model), then animate it (video model). This is the "edit the still first" option we passed on in D2; revisit if F5 keeps failing.
- **Multi-shot consistency is hard:** only matters if we stitch several clips; then F7, F19 and F24 need checking across clips, not just within one.
