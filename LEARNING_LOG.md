# Learning log

One section per stage: the ideas it used, and why each choice was made. Written for someone new to AI.

## Stage 0: the skeleton

**Ports and adapters.** The program has a centre (`core/`) that knows about manga: pages, panels, characters. Around
it are tools that change often: a language model, an image model, a disk. The centre never calls a tool directly.
It calls a *port*, a small abstract class such as `ImagePort` that says "give me an image for this request". An
*adapter* does the work, for example by talking to ComfyUI. Think of a wall socket: the lamp does not care which power
station is behind it.

*Why it matters here:* AI tools go out of date within months. Swapping Ollama for a cloud model should mean writing one
new adapter, not editing the Writer. It also makes testing cheap: a mock adapter answers instantly, so the whole
pipeline can be tested without a GPU.

**Enforcing a rule with a test.** Architecture rules decay when people are in a hurry. `tests/test_architecture.py`
reads the source code of `core/`, collects every import and fails if one is not on a short allowed list. It parses the
code (with Python's `ast` module) instead of searching text, so a comment that mentions a library is fine and an import
hidden inside a function is still found.

**Typed models (Pydantic).** A language model returns text. Before trusting it, we turn the text into an object with
known fields and types. `ShotType` is an *enum*, a closed list, so "super zoom" is rejected at the border instead of
causing a strange crash ten steps later. `Character.sex` and `Character.species` have no default because of a v1 lesson:
when they were missing, the image model drew the boy Kenji as a girl and a cat as a person.

**One state tree.** Everything about a job is one nested object saved as `project.json` after each stage. A crash loses
at most one stage, and a bug can be studied by opening one file. The save is *atomic*: write a temporary file, then rename
it over the old one. A rename happens completely or not at all, so you never get half a file.

**Mocks.** A mock is a stand-in with scripted answers. Real models are slow, need a GPU and answer differently every
time. Mocks let us test *our* code, including rare cases such as "the model returned rubbish twice, then a good answer".

### Quiz

1. Why does the Writer call `LLMPort` and not Ollama directly?
2. What would go wrong if the import rule were only written in a document?
3. Why is `ShotType` an enum instead of a plain string?
4. What does "atomic" mean for saving `project.json`, and what could happen without it?
5. Which kinds of problem can tests with mocks *not* find?

## Stage 1: the script

**What a language model does.** It predicts the next *token* (a piece of a word) again and again. It has no plan and no
checklist; it writes what is likely. So it can produce a lovely scene and forget a character in the same answer. The
design question is not "how do I get a perfect answer?" but "how do I notice and fix a wrong one?"

**Structured output.** We need data, not prose. The Pydantic model becomes a *JSON schema*, and Ollama turns that into a
*grammar*: at every step, tokens that would break the format are forbidden. The model cannot forget a bracket or invent
an emotion that is not in the enum. This guarantees the *shape* of the answer, never its *content*.

**The LLM proposes, code checks.** `ask()` runs our own rules on every answer ("beat 3 has no panel", "this spoken line is
missing"). Problems go back to the model as a list, and it tries again, up to three times. This is *error feedback*, and it
works because fixing a named mistake is far easier than avoiding every mistake. What is still wrong afterwards is
repaired in code. For example, forgotten beats get a simple panel, so the story never has a hole.

**Two small questions instead of one big one.** Pass 1 finds the moments (beats). Pass 2 turns them into panels with
dialogue. A small model asked to do everything at once drops half of it. It also gives us a checkpoint between the
two: pass 2 can be checked against the beats of pass 1.

**When a rule belongs in code.** "Never film full bodies from below" must *always* hold (v1 drew headless people that way).
A prompt makes it likely; `apply_shot_rules` makes it certain, for free. A good division: taste goes in the prompt, laws
go in code.

**Temperature** controls how adventurous the choice of the next token is: 0 always takes the likeliest, 1 varies a lot. We
start at 0.4 and raise it on each retry, because a model asked the same thing in the same way tends to fail the same way.

**Context window.** The model can only read a limited number of tokens at once. Ollama's default (4,096) silently cuts off
longer prompts, so we ask for 8,192. Bigger windows cost more GPU memory.

**Valid is not the same as good.** The first two real scripts passed every check, yet nearly every panel had a caption that
described its own picture. No test had failed. Reading the output showed it, and it became a new rule with its own test.

### Quiz

1. What does constrained decoding guarantee, and what does it not guarantee?
2. Why do we send the list of problems back instead of just asking again?
3. Why does the Writer work in two passes?
4. Give one rule that belongs in the prompt and one that belongs in code. Why?
5. The script passed all checks but read badly. What does that say about tests for AI systems?

## Stage 2: drawing panels

**How a diffusion model draws.** It starts from random noise and removes a little of it about 28 times. At each step it
asks: "if this were a noisy picture of *the prompt*, what would be under the noise?" The *seed* picks the starting noise,
so the same seed and prompt give the same picture. *CFG* says how strictly to follow the prompt; at 6 it listens well
without burning the contrast.

**Prompts are tags, not sentences.** Animagine XL was trained on pictures labelled with tags like `1boy, looking back, night
sky`. A sentence such as "Aya refuses the bun but takes one" contains nothing it can draw. So the Writer now writes two
versions of every moment: story words for people, and drawing tags for the model. This was the biggest improvement over
v1. Order counts too: earlier tags weigh more.

**Negative prompts** list what to move away from. Image models cannot spell, so everything that looks like writing is pushed
away in every single request, and all lettering is added later by code.

**Different shots need different recipes.** A close-up needs expression tags; in a wide shot the same tags pull the camera to
the face and cut off the legs. `paths.py` chooses the recipe from the shot type.

**Image to image.** Instead of pure noise, start from an existing picture with *some* noise added. With 50% change the
composition stays and the details are redrawn. We draw a small, quick draft first, then redraw it large. We compared
this with ControlNet, a helper network that forces the model to follow given lines. ControlNet is stronger, but here it made
the pictures darker. The lesson: test the simple option first, side by side, on your own pictures.

**VRAM.** Graphics memory is the tightest limit: the image model needs about 7 of our 8 GB, the language model about 5.6 GB.
They cannot be loaded together, so the whole script is written first and the drawing happens after.

**Halftone.** A printer has black ink only. Grey is made of small black dots; bigger dots look darker. `ink.py` compares every
pixel with a pattern of small hills: where the picture is darker than the hill, it prints ink. Two details made it look
right. Thin lines are removed before the dots are computed, otherwise every line gets a dotted fringe. And the dots are
made at the final size, because resizing dots creates wave patterns (*moiré*).

**Fix it where it is easy.** No prompt could stop the model from painting skin grey. But a face detector can find the face, and
"make this grey white" is one line of arithmetic. When the model resists, look for a step where ordinary code can do it.

### Quiz

1. What does the seed decide, and why do we store it with every attempt?
2. Why does the Writer produce both an `action` and `action_tags`?
3. What would happen if expression tags were used in a wide shot?
4. What does "50% change" mean in image to image?
5. Why are the screentone dots added last?

## Stage 3: the same person in every panel

**The problem.** An image model has no memory. Ask twice for "a boy with short black hair" and you get two different boys. A
manga needs the same boy forty times.

**First layer: words.** The Character designer fixes one short description per character, and every prompt repeats it
exactly. Code checks that the main characters differ in hair tone, hair shape, clothes and accessory. Black-and-white
pictures have no colour to tell people apart, so silhouette and tone must do it.

**Second layer: pictures.** *IP-Adapter* lets us show the model a picture next to the prompt. A vision model turns the
reference into numbers, and those are fed into the same *attention* layers that read the prompt. Attention is the part
where the model decides, for every spot of the drawing, which words matter there. So a reference works like a very long,
very exact prompt.

**Too much reference is also wrong.** Our first try scored 0.95 for likeness, and the panels were dull: the reference's empty
background had been copied too. A drawing is made from coarse to fine. The first steps decide where things are, the later ones
what they look like. So the prompt now decides the first 20-30% alone, and the reference joins after that.

**Two people in one panel.** Words in a prompt act on the whole picture, so "white hair" and "black hair" fight, and details
end up on the wrong person. A *mask* limits a prompt or a reference to a part of the picture. But masks alone merged our two
people into one. What worked: let the model draw any two people first, look where they are, and then redraw each side
with that person's own reference.

**Embeddings and CLIP.** CLIP turns a picture into a list of 512 numbers, an *embedding*. Similar pictures get lists that point
in a similar direction, and the *cosine similarity* measures that: 1.0 means the same direction. This gives us a number for
"does this look like Kenji?".

**A number needs a comparison.** Is 0.87 good? We also scored every panel against the *wrong* character and got up to 0.86. So
CLIP mostly sees "a manga face". The score is useful for ranking attempts, but useless as proof on its own. Always ask
what a bad result would score.

**Use the simplest tool that can see the difference.** CLIP mixed up our two characters although one has white and the other
black hair. The average brightness of the hair, one line of arithmetic, settled it.

### Quiz

1. Why is one fixed description per character not enough to keep them the same?
2. What does IP-Adapter add to the drawing process, and where does it act?
3. Why does the reference start only after the first 20-30% of the steps?
4. Kenji's panel scores 0.87 as Kenji and 0.82 as Aya. What do you conclude from each number, and from both together?
5. Why do we draw a panel with two people first without any references?

## Stage 4: from pictures to pages

**Not everything should be AI.** This whole stage contains one small neural network, the face detector. Panels, bubbles, text
and files are ordinary code. Code is exact, repeats itself perfectly, costs nothing to run and can be tested. AI is for
the parts where nobody can write down the rules.

**Finding faces.** *YOLO* ("you only look once") looks at the picture once and proposes thousands of boxes, each with a
confidence. We keep the confident ones, and when two overlap a lot, only the better one (*non-maximum suppression*).
This model was trained on anime faces; one trained on photos misses most drawn faces.

**Placing bubbles as a search.** "Where should this bubble go?" sounds like taste, but it can be written as a *cost
function*: a number that is high for bad places. Covering an eye costs 200, small text up to 3, a busy background up to 2.5. Then
the computer tries hundreds of places and keeps the cheapest. Many problems get easier once "good" is a number.

**Greedy choices and their limits.** The first version placed bubbles one after the other, each in its own best place. The
caption took the only free spot, and the shout landed on Aya's eye. Now three different orders are tried and the best *total*
wins. A choice that is best for one step can be bad for the whole.

**A state machine as orchestrator.** The pipeline is a fixed list of stages. After each one the whole state is saved, and a list
says which stages are done. After a crash the program reads the list and goes on. Agent frameworks offer the same with
more machinery; for a fixed order, 150 lines of plain code are easier to understand and to debug.

**Human in the loop.** The reference sheets decide what every later panel looks like, so a mistake there is the most
expensive one. That is why the approval gate is exactly there: one look at two sheets can save the drawing of all panels.

**Look at the output.** All tests passed while a bubble covered an eye. Nobody had thought of testing that, until we looked at a
real page. Now it is a test. For AI systems, looking at real results is part of testing, not something extra.

### Quiz

1. Name two parts of this stage that use no AI. Why is that better here?
2. What is a cost function? Give a new rule you would add for bubbles, and say how expensive it should be.
3. Why did placing the bubbles one by one lead to a covered eye?
4. The computer crashes while drawing panel 6 of 8. What happens when you run the same command again?
5. Why does the pipeline ask for approval after the reference sheets and not after the panels?
