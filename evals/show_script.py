"""Print a project.json as a readable script: python -m evals.show_script output/<id>/project.json"""

import sys
from pathlib import Path

from core.domain import Series


def show(series: Series) -> str:
    lines = [f"# {series.title}"]
    lines += [f"cast: {m.name} ({m.sex.value}, {m.species}, {m.importance.value})"
              for m in series.chapter.beat_sheet.cast]
    for page in series.chapter.pages:
        lines.append(f"\n== page {page.number} [{page.layout}]")
        for p in page.panels:
            lines.append(f" {p.number}. {p.shot.value} / {p.angle.value} / {p.emotion.value} {p.intensity} "
                         f"beats {p.beat_ids} {p.characters}\n    {p.action} | {p.composition}\n"
                         f"    tags: {p.action_tags} | {p.background_tags}")
            lines += [f"    {b.kind.value.upper()} {b.speaker}: {b.text}" for b in p.bubbles]
    lines.append("\nnotes:")
    lines += [f"  {s.agent}: {n}" for s in series.steps for n in s.notes]
    return "\n".join(lines)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    print(show(Series.model_validate_json(Path(sys.argv[1]).read_bytes())))
