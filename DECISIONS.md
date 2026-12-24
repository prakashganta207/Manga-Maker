# Decisions

Choices made without asking, each the simplest reasonable option. Change any of them freely.

## Archive and repository

1. **"Clean" v1 was missing a file.** `backend/app/tools/bench.py` was ignored by the `tools/` rule in
   `.gitignore`. It was committed as part of "v1: final state before rebuild" before tagging.
2. **More was kept than the brief listed.** The Ollama models, the Hugging Face cache and v1's untracked output
   (including trained LoRAs) existed only on this disk, so they were moved to `E:\manga-tools` instead of deleted.
3. **v2 is pushed to the branch `v2`, not `main`.** The portfolio links to the repository; pushing `main` would
   replace the v1 README with an unfinished project. Local `main` holds the v2 work. When v2 is ready:
   `git push origin main`.

## Stage 0

4. **An extra folder, `app/`**, holds what belongs to no layer: settings, wiring (which adapter goes into which
   port) and the command line. `core/` stays unaware of it.
5. **Three small ports were added** to the four in the brief: `Likeness` (CLIP score), `FaceDetector` (YOLO) and
   `Renderer`. The pipeline needs all three, and they use libraries that `core/` may not import.
6. **The import rule is an allowlist**: `core/` may import the standard library, Pydantic and `core`. That is
   stricter than banning named libraries. `render/` has the same test (Pillow and NumPy only).
7. **Images cross ports as PNG bytes**, so `core/` needs no imaging library.
8. **`Bubble` holds text first and geometry later.** The Writer creates it, the Letterer places it. One model
   instead of "dialogue line" + "bubble".
9. **Python 3.14**, the version ComfyUI and v1 already use here. CI tests on 3.13.
10. **SQLite is only an index.** `project.json` is the truth, and the index is rebuilt from the folders.
