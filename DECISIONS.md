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

11. **The courier story is v1's chapter 2, word for word** (`stories/courier.txt`), with two lines of author's notes about
    looks added on top in stage 3. It contains the key that switches off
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

## Stage 2

20. **The final is the draft redrawn at full size (image to image, 50% change), not a ControlNet drawing.** Compared on
    three panels: ControlNet kept the lines but turned faces and paper grey, and took 32 s. Image to image kept the
    bright paper and took 23 s. ControlNet and DWPose stay installed in `E:\ComfyUI` for stage 9.
21. **Line art is extracted from the final**, so line art, draft and final line up exactly in a process strip.
22. **Prompts are short tags only.** v1 pasted story sentences into the prompt. The story text (`action`, `composition`)
    now stays in the script for people and for the Editor; the image model gets `action_tags` and `background_tags`.
23. **Close-ups replace the place with a manga backdrop** (speed lines, emphasis lines, white). "Night sky" behind a face
    made the face dark.
24. **Skin is paper.** The model paints skin grey in monochrome pictures. The inking step measures the largest face and
    makes that grey white. Skin darker than 50% grey keeps its tone.
25. **Screentone is added at the final page size**, after all resizing, to avoid moiré patterns.
26. **"kiss", "cleavage" and "midriff" are always in the negative prompt.** "Grabbing collar, face-to-face" drew an
    almost-kiss, which does not fit an all-ages action manga.

## Stage 3

27. **A story file may start with author's notes**, such as `@Kenji: short messy black hair, chain necklace`. The
    designer must use every word of them; code checks that and sends the design back if one is missing.
28. **Main characters must differ in hair tone, hair length and style, main garment and accessory.** Code checks it. After
    three failed tries code changes the later character itself.
29. **Every reference view and expression is its own picture**, ten per character. v1 asked for five expressions in one
    picture and got five different people. The front view is drawn first, and the others lean on it.
30. **References start late, after 20-30% of the drawing.** From the first step on, they copied their own plain backdrop
    and full-body pose into the panels. Now the prompt sets the scene first and the reference sets the person.
31. **Two people: a shared draft without references, then a redraw with one reference per side.** Side-by-side regions from
    the start merged both people into one. Two separately drawn halves kept a visible seam.
32. **Who stands where is read from the draft.** Faces are found with YOLO and matched by CLIP score plus hair brightness. CLIP
    alone swapped the two, because it notices "angry anime face" before hair colour. A draft of a pair must show two
    faces, and is drawn again up to three times.
33. **The likeness score compares heads, not whole panels** (whole figures in far shots). A background changes a whole-panel
    score more than a wrong haircut does. The eval also prints the score against the *wrong* character.
34. **CLIP runs in ONNX Runtime instead of PyTorch.** Windows Application Control blocks a file of the newest PyTorch in this
    project's environment. The policy was left alone. The same model in ONNX format works, and saves two large packages. The
    file is in `models/` (git-ignored); its download address is in `adapters/vision/clip.py`.

## Stage 4

35. **Pages are 1400 x 1976 pixels** and the PDF uses 200 dots per inch (about 18 x 25 cm, a manga magazine page).
36. **The gap between rows is wider than the gap inside a row**, as in printed manga: the eye crosses the small gap first
    and so finishes a row before it moves down.
37. **Bubbles are placed by a cost search.** Every position, size and line break gets a price: covering eyes or mouth is
    very expensive, breaking the reading order expensive, small text or a busy background a little. The cheapest wins.
    It needs no AI, is the same every time, and a new rule is one more line.
38. **When it is unclear who is speaking, the bubble gets no tail.** No tail is better than a tail to the wrong person.
39. **`manga run` approves the cast by itself**, because "one command" is the goal of this stage. `--review` stops at the
    approval gate; `manga approve` and `manga redo-sheet` continue from there.
40. **Running an unfinished story again continues it.** A finished or changed story gets a new project (`courier_2`), so no
    result is ever overwritten.
41. **The state machine saves after every drawing**, not only after every stage. A crash costs at most one panel.
42. **Text-heavy close-ups get a larger panel**, and there is a template that opens with one big panel (`strike`). In the
    first full run a shout covered Aya's eye, because her panel was too small for a face and two texts.
43. **The process strip waits for stage 9**, as planned. All three pictures it needs are already stored for every panel.
44. **An unsure face is better than none.** When the detector finds nothing, its best guess counts, and a close-up without any
    guess protects the middle of the picture. Missing a face costs a covered eye; guessing wrong costs almost nothing.
