# Manga Studio

Turns a short story into black-and-white manga pages: script, consistent characters, drawn panels, lettering,
and PNG/PDF/CBZ export. Everything runs locally on a laptop with an 8 GB GPU.

This is version 2, rebuilt from scratch and in progress ([PLAN.md](PLAN.md), [PROGRESS.md](PROGRESS.md)).
Version 1 is complete and lives at the tag [`v1-final`](../../tree/v1-final).

## Develop

    python -m venv .venv
    .venv\Scripts\python -m pip install -e ".[dev,ai]"
    .venv\Scripts\python -m pytest

The tests use mock adapters: no GPU, no models, no network.

## Documents

- [PLAN.md](PLAN.md): goal, architecture, stages
- [PROGRESS.md](PROGRESS.md): what works, what is next, measurements
- [DECISIONS.md](DECISIONS.md): choices and why
- [LEARNING_LOG.md](LEARNING_LOG.md): the concepts, explained for someone new to AI
