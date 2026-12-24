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
