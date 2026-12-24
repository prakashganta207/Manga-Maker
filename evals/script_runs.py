"""Stage 1 check: does one story give a valid script every time?

    python -m evals.script_runs stories/courier.txt --runs 5
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from adapters.llm.ollama import Ollama
from app.services import ollama_service
from app.settings import load_settings
from core.domain import Series
from core.pipeline.director import direct, rule_errors
from core.pipeline.story import read_story
from core.pipeline.text import covered, quotes
from core.pipeline.writer import write_beats, write_pages


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("story", type=Path)
    parser.add_argument("--runs", type=int, default=5)
    args = parser.parse_args()
    settings = load_settings()
    service = ollama_service(settings)
    service.start()
    llm = Ollama(settings.ollama_url, settings.ollama_model, settings.ollama_num_ctx)
    text, valid = args.story.read_text(encoding="utf-8"), 0
    folder = settings.output_path / "script_runs"
    folder.mkdir(parents=True, exist_ok=True)
    try:
        for run in range(1, args.runs + 1):
            series, started = Series(id=f"run{run}", chapters=[read_story(text)]), time.monotonic()
            for stage in (write_beats, write_pages, direct):
                stage(llm, series)
            pages = series.chapter.pages
            errors = rule_errors(pages)
            shown = {i for p in pages for q in p.panels for i in q.beat_ids}
            errors += [f"beat {b.id} has no panel" for b in series.chapter.beat_sheet.beats if b.id not in shown]
            spoken = " ".join(b.text for p in pages for q in p.panels for b in q.bubbles)
            lines = quotes(series.chapter.story)
            kept = sum(covered(q, spoken) >= 0.6 for q in lines)
            valid += not errors
            (folder / f"run{run}.json").write_text(series.model_dump_json(indent=1), encoding="utf-8")
            print(json.dumps({"run": run, "valid": not errors, "errors": errors, "title": series.title,
                              "panels": [len(p.panels) for p in pages], "layouts": [p.layout for p in pages],
                              "story lines kept": f"{kept}/{len(lines)}",
                              "tries": [s.attempts for s in series.steps],
                              "seconds": round(time.monotonic() - started),
                              "tokens out": sum(s.tokens_out for s in series.steps)}), flush=True)
        print(f"VALID {valid}/{args.runs}")
    finally:
        service.stop()


if __name__ == "__main__":
    main()
