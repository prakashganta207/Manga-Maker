# 3-minute demo script (interviews)

A walkthrough of Story to Manga that works on any laptop: **demo mode needs no GPU and no API key**
(it opens a finished, real two-chapter project). Times are rough targets.

## Before the call (2 minutes)
1. `python scripts/tasks.py install` (once), then `BACKEND_PORT=8300 FRONTEND_PORT=3300 python scripts/tasks.py dev`.
2. Open http://localhost:3300 and check the **System check** bar under the header: it says which LLM, image
   model and GPU are available. Without a GPU it shows mock images, which is fine for the demo.
3. Click **Open the demo** once so the project is loaded, then go back to the home page.

## 0:00 to 0:30 · The idea
- "You paste a short story; a team of AI agents turns it into black-and-white manga pages: script,
  storyboard, consistent characters, panels, lettering, PDF / CBZ / webtoon exports."
- Point at the **pipeline diagram** on the home page: Writer → Director → Character Designer → reference
  sheets → storyboard → panels with an Editor quality loop → Letterer → export.
- "Everything runs locally: an 8B vision LLM through Ollama and SDXL through ComfyUI on an 8 GB laptop GPU."

## 0:30 to 1:15 · The agents (open the demo, **Agent timeline** tab)
- **Writer**: beat sheet with an intensity curve (climax marked), then the page plan with panel sizes.
- **Director**: the layout thumbnails and shot / angle chips; mention the code-enforced rules
  ("establishing shot on a new setting, close-up on emotional peaks, no three identical shots in a row").
- Say why structured output matters: every agent answers JSON that is validated with Pydantic; invalid
  answers go back to the model with the validator's error (show a step with a retry).

## 1:15 to 2:00 · Consistency + the quality loop (**Cast** tab, then **Quality loop**)
- Cast: turnaround + expression sheets drawn from fixed seeds; reference crops found with a YOLO anime face
  detector; the optional character **LoRA** with its before/after consistency score.
- Quality loop: pick a panel with several attempts. "The Editor is a vision LLM that grades 10 criteria
  (including *no text drawn in the art*), CLIP measures likeness, code combines both against a threshold and
  applies the Editor's fix: new tags, negative tags, IP-Adapter weight, seed, or an inpaint of just the region
  with drawn text." Show attempt 1 vs the accepted attempt side by side.

## 2:00 to 2:40 · The editor (**✎ Edit** tab)
- Drag a speech bubble; double-click to edit text; save → page re-rendered in about a second.
- Mention lettering is code, not the image model ("diffusion models can't spell"), bubbles avoid detected
  faces, follow right-to-left reading order, never cross panel borders, and long captions split instead of "...".
- "Tell the director": e.g. *make her angrier* → a Panel Revision agent rewrites the panel spec → redraw.
- Undo / version history, panel lock.

## 2:40 to 3:00 · Engineering wrap-up
- 8 GB constraints: one model on the GPU at a time (the LLM and SDXL take turns), measured VRAM per workflow.
- Robustness: resumable agent graph (LangGraph, project.json after every step), jobs in SQLite survive a
  restart, cancel / resume, budgets for LLM calls / cost / GPU time.
- Tests: ~300 offline tests with mock providers (`python scripts/tasks.py test`).

## If they ask
- *Why not let the image model draw text?* It produces garbled pseudo-Japanese; measured 7 of 8 panels with
  drawn text before the prompt fix, 0 of 8 after.
- *How do you keep characters consistent?* Fixed bible tags + reference sheets + IP-Adapter (per-character
  regions for two-character panels) + optional LoRA, scored with CLIP, enforced by the Editor loop.
- *What would you do with more time?* See README → "What I learned" / Known issues.
