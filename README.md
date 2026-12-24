# Manga Studio

Turns a short story into black-and-white manga pages: script, consistent characters, drawn panels, lettering,
and PNG/PDF/CBZ export. Everything runs locally on a laptop with an 8 GB GPU.

![Page 1 of the courier story](samples/courier/page_1.png)

This is version 2, rebuilt from scratch and in progress ([PLAN.md](PLAN.md), [PROGRESS.md](PROGRESS.md)).
Stages 0-4 of 9 are done: one command turns a story into finished pages.
Version 1 is complete and lives at the tag [`v1-final`](../../tree/v1-final).

## Use

    manga run stories/courier.txt            story in, lettered PDF and CBZ out
    manga run stories/courier.txt --review   stop after the reference sheets to check the cast
    manga approve courier                    accept the cast and draw the pages
    manga redo-sheet courier Kenji           new reference sheets for one character
    manga redo courier draw                  draw all panels again
    manga list

(`manga` is `.venv\Scripts\manga.exe`.) The command starts Ollama and ComfyUI itself and stops them afterwards. Results are in
`output/<project>/`. Running the same command after a crash continues where it stopped.

A story is a plain text file. Lines such as `@Kenji: short messy black hair, chain necklace` at the top fix how a character
looks.

## Develop

    python -m venv .venv
    .venv\Scripts\python -m pip install -e ".[dev,ai]"
    .venv\Scripts\python -m pytest

The tests use mock adapters: no GPU, no models, no network. The likeness score needs one model file in `models/`; its
download address is in [adapters/vision/clip.py](adapters/vision/clip.py).

## Documents

- [PLAN.md](PLAN.md): goal, architecture, stages
- [PROGRESS.md](PROGRESS.md): what works, what is next, measurements
- [DECISIONS.md](DECISIONS.md): choices and why
- [LEARNING_LOG.md](LEARNING_LOG.md): the concepts, explained for someone new to AI
