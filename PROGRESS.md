# Progress

## Stage 1: script (done)

- **Done:** Ollama adapter (JSON schema as grammar), ask-check-retry loop, Writer in two passes, Director with camera
  rules in code, 12 page templates with slanted gutters, optional Gemini and Claude adapters.
- **Result:** the courier story gave a valid script in **5 of 5 runs**, each agent on its first try, with 5 of 5 spoken
  lines kept every time. Repeat with `python -m evals.script_runs stories/courier.txt --runs 5`; read a script with
  `python -m evals.show_script output/script_runs/run1.json`.
- **Time:** 75-106 s per script (Qwen3-VL 8B on the GPU), about 2,500 tokens written.
- **Next:** stage 2 (ComfyUI, panel artist, ink and screentone).
- **Known issues:**
  - Captions are the 8B model's weakest writing ("City-wide shutdown."). Code drops the ones that only describe the
    picture; the rest are kept as written.
  - The Gemini and Claude adapters are tested against a fake server only (no key on this machine).
  - Ollama's very first start can take over a minute (it checks the GPU), so the app waits up to 4 minutes.

## Stage 0: skeleton (done)

- **Done:** folders, domain models, ports, mock adapters, file + SQLite storage, import-rule test, CI workflow.
- **Next:** stage 1 (Ollama, Writer, Director).
- **Known issues:** none.
- **Tests:** 33 pass in 4 s with no GPU, models or network.

## Needs me

Nothing yet.
