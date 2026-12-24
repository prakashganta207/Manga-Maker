# Plan

Manga Studio v2 turns a short story into black-and-white manga pages on one Windows laptop
(RTX 4060 Laptop, 8 GB VRAM, 16 GB RAM). Version 1 is archived at the git tag `v1-final`.

## Definition of success

The courier story (`stories/courier.txt`) produces one page containing all four panel types, each at least as
good as the v1 pages in `reference/v1/pages/`:

1. Process strip: one panel cut by slanted gutters into line art, draft and finished slices of the same angry face.
2. Extreme close-up of an angry face with a caption and a shout bubble.
3. Close-up of a shocked Kenji, recognisable by his hair and chain necklace, with a speech bubble.
4. Wide night shot of a glowing river between buildings, no people, fish-eye, with CLANK and BLINK.

## Architecture

    core/domain    Pydantic models: Series > Chapter > Page > Panel > Attempt / Bubble
    core/ports     interfaces: LLMPort, VisionPort, ImagePort, Storage (+ Likeness, FaceDetector, Renderer)
    core/pipeline  the stages and a hand-written state machine
    adapters/      Ollama, ComfyUI, files + SQLite, CLIP, YOLO faces, and a mock of every port
    render/        layout, screentone, lettering, export (Pillow, no AI)
    app/           settings, wiring and the `manga` command
    worker/ api/ web/ evals/ infra/   later stages

`core/` may import only the standard library, Pydantic and itself. `tests/test_architecture.py` enforces it.

Pipeline: Writer (beats) → Writer (pages) → Director → Character designer → reference sheets → cast approval →
Panel artist → Editor → Letterer → export. The tree is saved as `project.json` after every stage.

## Stages

| # | Stage | Done when | Status |
|---|---|---|---|
| 0 | Skeleton: folders, models, ports, mocks, import rule, pytest, CI | tests pass, CI runs | done |
| 1 | LLM: Ollama, retry with feedback, Writer × 2, Director + rule repair | valid script 5 runs out of 5 | done (5/5) |
| 2 | Images: ComfyUI, workflow templates, panel artist, ink + screentone | each shot type gives one clean panel, no drawn text | done (6/6) |
| 3 | Consistency: bible + contrast check, sheets, IP-Adapter, shot paths, CLIP score | same character > 0.80 across 4 panels; wide shots show full bodies | done (0.86-0.91) |
| 4 | Rendering MVP: templates, Letterer, PNG/PDF/CBZ, `manga run story.txt` | courier story → lettered 2-page PDF from one command | done (15 min) |
| — | **Stop and wait for the owner** | | **here now** |
| 5 | Orchestration: Redis + RQ worker, cancel, resume, approval over the queue | | not started |
| 6 | Editor (vision model + CLIP, max 3 attempts, best kept) and evals | | not started |
| 7 | OpenTelemetry tracing into Jaeger | | not started |
| 8 | API and web frontend with the bubble editor | | not started |
| 9 | Process-strip export and advanced techniques | | not started |

After each stage: tests, commit, PROGRESS.md, a LEARNING_LOG.md section with 5 quiz questions.
