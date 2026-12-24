"""Command line.

    manga run story.txt              story in, lettered PDF and CBZ out (continues after a crash)
    manga run story.txt --review     stops after the reference sheets, so you can check the cast first
    manga approve PROJECT [NAMES]    accept the cast and draw the pages
    manga redo-sheet PROJECT NAME    draw one character's reference sheets again with a new seed
    manga redo PROJECT STAGE         run this stage and everything after it again
    manga list
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

from app.services import gpu_status, on_battery
from app.settings import load_settings
from app.wiring import build_tools
from core.domain import Series, Stage
from core.pipeline.orchestrator import Tools, WaitingForApproval, approve, redo, run
from core.pipeline.sheets import regenerate_sheets
from core.pipeline.story import read_story
from core.ports import PortError, Storage

BUSY_MIB, BUSY_LOAD = 2500, 40           # a desktop uses far less than this


def machine_warnings() -> list[str]:
    warnings = []
    if on_battery():
        warnings.append("The laptop runs on battery: drawing will be about 5 times slower. Plug it in.")
    status = gpu_status()
    if status and (status[0] > BUSY_MIB or status[1] > BUSY_LOAD):
        warnings.append(f"The GPU is already in use ({status[0]} MiB, {status[1]}%). Close games or other AI tools.")
    return warnings


def find_or_create(storage: Storage, path: Path, pages: int, seed: int) -> Series:
    """The same story file continues its unfinished project; a finished or changed one gets a new project."""
    chapter = read_story(path.read_text(encoding="utf-8-sig"), pages)
    base = re.sub(r"[^a-z0-9]+", "_", path.stem.lower()).strip("_") or "story"
    number = 1
    while True:
        name = base if number == 1 else f"{base}_{number}"
        found = storage.load(name)
        if found is None:
            return Series(id=name, seed=seed, chapters=[chapter])
        old = found.chapter
        same = (old.story, old.cast_notes, old.max_pages, found.seed) == (chapter.story, chapter.cast_notes, pages, seed)
        if same and Stage.export not in found.done:
            return found
        number += 1


def finish(series: Series, tools: Tools, *, auto_approve: bool) -> int:
    started = time.monotonic()
    for warning in machine_warnings():
        print(f"! {warning}", flush=True)
    if series.done:
        print(f"Continuing '{series.id}' after stage '{series.done[-1].value}'.", flush=True)

    def report(stage: Stage, text: str) -> None:
        minutes, seconds = divmod(int(time.monotonic() - started), 60)
        print(f"[{minutes:3}:{seconds:02}] {stage.value:12} {text}", flush=True)

    tools.report = report
    storage = tools.storage
    try:
        run(series, tools, auto_approve=auto_approve)
    except WaitingForApproval as gate:
        folder = Path(storage.locate(series.id, "characters"))
        print(f"\nLook at the reference sheets in {folder}\nThen:  manga approve {series.id}\n"
              f"  or:  manga redo-sheet {series.id} {gate.names[0]}")
        return 0
    for step in series.steps:
        for note in step.notes:
            print(f"  note from {step.agent}: {note}")
    for kind, name in series.chapter.exports.items():
        print(f"{kind.upper()}: {storage.locate(series.id, name)}")
    return 0


def parser() -> argparse.ArgumentParser:
    main = argparse.ArgumentParser(prog="manga", description="Turns a short story into manga pages, locally.")
    commands = main.add_subparsers(dest="command", required=True)
    command = commands.add_parser("run", help="make a manga from a story file")
    command.add_argument("story", type=Path)
    command.add_argument("--pages", type=int, default=2, help="how many pages at most (default 2)")
    command.add_argument("--seed", type=int, default=11, help="another seed gives other drawings")
    command.add_argument("--review", action="store_true", help="stop after the reference sheets")
    command = commands.add_parser("approve", help="accept the cast and continue")
    command.add_argument("project")
    command.add_argument("names", nargs="*")
    command = commands.add_parser("redo-sheet", help="new reference sheets for one character")
    command.add_argument("project")
    command.add_argument("name")
    command = commands.add_parser("redo", help="run a stage and everything after it again")
    command.add_argument("project")
    command.add_argument("stage", choices=[s.value for s in Stage if s != Stage.approve])
    commands.add_parser("list", help="all projects")
    return main


def execute(args: argparse.Namespace, tools: Tools) -> int:
    storage = tools.storage
    if args.command == "list":
        for name in storage.list():
            series = storage.load(name)
            print(f"{name:24} {series.done[-1].value if series.done else 'new':12} {series.title}")
        return 0
    if args.command == "run":
        series = find_or_create(storage, args.story, args.pages, args.seed)
        return finish(series, tools, auto_approve=not args.review)
    series = storage.load(args.project)
    if series is None:
        raise ValueError(f"There is no project '{args.project}'. See: manga list")
    if args.command == "approve":
        approve(series, args.names)
        storage.save(series)
        return finish(series, tools, auto_approve=False)
    if args.command == "redo":
        redo(series, Stage(args.stage))
        storage.save(series)
        return finish(series, tools, auto_approve=True)
    try:
        regenerate_sheets(tools.images, storage, series, args.name)
    finally:
        tools.images.release()
    # Panels that were drawn with the old sheets no longer fit.
    redo(series, Stage.approve)
    storage.save(series)
    print(f"New sheets: {storage.locate(series.id, series.character(args.name).sheets.front)}\n"
          f"Then:  manga approve {series.id}")
    return 0


def main() -> int:
    args = parser().parse_args()
    try:
        return execute(args, build_tools(load_settings()))
    except (PortError, ValueError, OSError) as error:
        print(f"Stopped: {error}\nRun the same command again to continue.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
