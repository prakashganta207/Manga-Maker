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
