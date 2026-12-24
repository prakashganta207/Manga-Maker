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

## Stage 1

11. **The courier story is v1's chapter 2, word for word** (`stories/courier.txt`). It contains the key that switches off
    every drone, the glowing river, Aya's anger and Kenji's answer, so it can produce all four target panels.
12. **The program starts Ollama and ComfyUI itself** when they are not running, and stops only what it started. That is
    what makes "one command" true.
13. **Retries keep the best attempt**, not the last one, and raise the temperature a little each time so the model does
    not repeat its mistake.
14. **Repairs in code after the last try**: forgotten beats get a panel, too many panels are merged, empty character
    lists are filled from the action, and panels about things lose their listed characters.
15. **At most two characters per panel.** A third voice comes from off-panel.
16. **Close shots show one face.** The other person speaks from off-panel. Two faces in a close-up is where v1 mixed up
    hair and clothes.
17. **An angry face at high intensity becomes the page's extreme close-up**, and views without people become fish-eye
    when the moment matters. This is the target look, so it is a rule and not left to the model.
18. **Captions that repeat the action are dropped** (more than half of the words are the same).
19. **Cloud adapters are plain HTTP calls**, without vendor SDKs. They are optional and rarely used.
