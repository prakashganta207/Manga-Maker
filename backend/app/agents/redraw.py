"""The quality loop: draw a panel -> score it -> redraw with the Editor's fix -> keep the best.

    attempt 1: generate -> CLIP score -> Editor review -> combined score
        pass?            -> accepted, done
        fail?            -> apply the Editor's fix (prompt / negative / IP-Adapter weight / seed)
    attempt 2, 3: same
    limits hit (EDITOR_MAX_ATTEMPTS, or a job budget: LLM calls, LLM cost, GPU seconds)
                         -> keep the best-scoring attempt, mark the panel "needs_review"

Every attempt (image, prompt, seed, scores, Editor feedback) stays in the job state, so the
timeline can show them side by side. The same loop serves the first pipeline run and the
Phase 4 editor actions (instructions, inpainting), which start a new "round".
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from PIL import Image, ImageDraw

from ..geometry import Rect
from ..providers.base import ImageRequest
from .editor import review_panel
from .history import panel_target, record_panel
from .graph import Ctx
from .quality import QualityConfig, apply_fix, best_attempt, budget_problem, combine
from .runner import AgentFailed
from .prompt_builder import NO_FRAME_TAGS, NO_TEXT_TAGS
from .schemas import DirectedPanel, EditorFix, EditorReview, PlannedPanel, Region
from .state import MangaProject, PanelAttempt, PanelPrompt, PanelResult

log = logging.getLogger("manga.redraw")


@dataclass
class DrawSettings:
    """What the next attempt is drawn with (starts from the prompt builder's PanelPrompt)."""

    prompt: str
    negative_prompt: str
    seed: int
    ipadapter_weight: float | None
    fix_applied: EditorFix | None = None
    notes: list[str] = field(default_factory=list)

    @classmethod
    def from_spec(cls, spec: PanelPrompt) -> "DrawSettings":
        return cls(spec.prompt, spec.negative_prompt, spec.seed, spec.ipadapter_weight)


# Hook for the Phase 4/5 workflows (inpaint, ControlNet...): returns the PIL image + info for one attempt.
Generator = Callable[[DrawSettings, int], tuple[Image.Image, dict[str, Any]]]


def attempt_path(job_dir: Path, page: int, panel: int, attempt: int) -> Path:
    return job_dir / "panels" / f"p{page:02d}_{panel:02d}_a{attempt}.png"


def region_prompts(p: MangaProject, spec: PanelPrompt, prompt: str) -> list[str]:
    """Each referenced character's tag group exactly as it appears in the prompt ("(tags, expression)"
    without the brackets), in reference order (left, right). Regional prompting moves these groups out of
    the whole-panel prompt into each character's region. [] if a group can't be found."""
    from .prompt_builder import greyscale_tags

    groups = re.findall(r"\(([^()]*)\)", prompt)
    found = []
    for label in spec.reference_kinds:
        entry = p.character(label.split(":")[0].strip())
        tags = greyscale_tags(entry.tag_prompt()) if entry else None
        group = next((g for g in groups if tags and tags in g), None)
        if group is None:
            return []
        found.append(group)
    return found


def default_generator(p: MangaProject, ctx: Ctx, spec: PanelPrompt, planned: PlannedPanel,
                      directed: DirectedPanel) -> Generator:
    from .storyboard import control_for, region_split  # late import (storyboard imports graph/state only)

    def generate(draw: DrawSettings, attempt: int) -> tuple[Image.Image, dict[str, Any]]:
        control = control_for(p, ctx, spec.page, spec.panel)   # the storyboard's pose / line art, if any
        image = ctx.image.generate(ImageRequest(
            prompt=draw.prompt, negative_prompt=draw.negative_prompt, width=spec.width, height=spec.height,
            seed=draw.seed, kind="panel", reference_images=[ctx.job_dir / r for r in spec.references],
            ipadapter_weight=draw.ipadapter_weight, loras=list(spec.loras),
            region_prompts=region_prompts(p, spec, draw.prompt) if len(spec.references) >= 2 else [],
            region_split=region_split(p, spec.page, spec.panel),
            metadata={"page": spec.page, "panel": spec.panel, "shot": directed.shot, "angle": directed.angle,
                      "characters": list(planned.characters), "mood": planned.emotion, "attempt": attempt},
            **control,
        ))
        info = dict(getattr(ctx.image, "last_info", {}) or {})
        if control:
            info.update(control=Path(control["control_image"]).relative_to(ctx.job_dir).as_posix(),
                        control_type=control["control_type"], control_strength=control["control_strength"])
        return image, info
    return generate


def score_consistency(p: MangaProject, ctx: Ctx, image: Path, characters: list[str]) -> tuple[dict[str, float], str]:
    from .pipeline import character_references, scorer_for  # late import: pipeline imports this module

    scorer = scorer_for(ctx.settings)
    if scorer is None:
        return {}, "off"
    scores = {}
    for name in characters:
        score = scorer.score(image, character_references(p, name, ctx.job_dir))
        if score is not None:
            scores[name] = round(score, 3)
    return scores, scorer.method


def drawn_borders(image: Path) -> int:
    """How many panel borders the image model drew inside the art (0 = one clean picture)."""
    from .letterer import art_dividers   # late import (letterer imports pipeline helpers)

    try:
        with Image.open(image) as img:
            return len(art_dividers(img, Rect(0, 0, img.width, img.height)))
    except OSError:
        return 0


def flag_drawn_borders(review: EditorReview, count: int) -> EditorReview:
    """A code check the Editor sometimes misses: the model drew a page of mini panels ("split screen").
    That always fails (bubbles would cross the drawn gutters), and the fix is a new composition."""
    scores = review.scores.model_copy(update={"no_text": min(review.scores.no_text, 2)})
    fix = review.fix.model_copy(update={
        "negative_add": list(dict.fromkeys([*review.fix.negative_add, "multiple panels", "panel border",
                                            "split screen"]))[:8],
        "new_seed": True})
    problem = f"The art is split by {count} drawn panel border(s) (a page of small panels instead of one picture)."
    return review.model_copy(update={"scores": scores, "verdict": "fail", "fix": fix,
                                     "problems": [*review.problems, problem][:8]})


def text_cleanup_target(review: EditorReview, min_criterion: int) -> list[Region]:
    """Text regions to repaint with an inpaint pass, when drawn text is the ONLY serious problem
    (otherwise a full redraw with "no text" negatives fixes everything at once)."""
    if not review.fix.text_regions or review.scores.no_text > min_criterion:
        return []
    others = {k: v for k, v in review.scores.as_dict().items() if k not in ("no_text", "bubble_space")}
    return list(review.fix.text_regions) if all(v > min_criterion for v in others.values()) else []


def text_mask(size: tuple[int, int], regions: list[Region], grow: float = 0.04) -> Image.Image:
    """White boxes (grown a little, so the edges of the letters are inside) on black, at the panel's size."""
    mask = Image.new("L", size, 0)
    draw = ImageDraw.Draw(mask)
    w, h = size
    for r in regions:
        draw.rectangle((max(0, (r.x - grow) * w), max(0, (r.y - grow) * h),
                        min(w, (r.x + r.w + grow) * w), min(h, (r.y + r.h + grow) * h)), fill=255)
    return mask


def text_cleanup_generator(ctx: Ctx, spec: PanelPrompt, base: Path, regions: list[Region]) -> Generator:
    """Inpaint only the boxes around drawn text (same prompt, strong "no text" negative), keeping the rest
    of a good drawing pixel-identical."""
    def generate(draw: DrawSettings, attempt: int) -> tuple[Image.Image, dict[str, Any]]:
        with Image.open(base) as img:
            size = img.size
        mask_path = base.with_name(base.stem + "_textmask.png")
        text_mask(size, regions).save(mask_path)
        negative = draw.negative_prompt if "japanese text" in draw.negative_prompt else             f"{draw.negative_prompt}, {NO_TEXT_TAGS}"
        image = ctx.image.generate(ImageRequest(
            prompt=draw.prompt, negative_prompt=negative, width=size[0], height=size[1], seed=draw.seed,
            kind="inpaint", init_image=base, mask_image=mask_path, denoise=0.85,
            metadata={"page": spec.page, "panel": spec.panel, "region": "drawn text", "attempt": attempt}))
        info = dict(getattr(ctx.image, "last_info", {}) or {})
        info.setdefault("workflow", "inpaint")
        info.update(mask=mask_path.relative_to(ctx.job_dir).as_posix(), base=base.relative_to(ctx.job_dir).as_posix(),
                    region="drawn text cleanup", regions=[r.model_dump() for r in regions])
        return image, info
    return generate


def review_attempt(p: MangaProject, ctx: Ctx, attempt: PanelAttempt, spec: PanelPrompt, planned: PlannedPanel,
                   directed: DirectedPanel, cfg: QualityConfig) -> None:
    """Ask the Editor (unless disabled / out of budget) and compute the combined quality score."""
    if not ctx.settings.editor_enabled:
        attempt.status, attempt.note = "unreviewed", "Editor disabled (EDITOR_ENABLED=false)"
        return
    problem = budget_problem(p, ctx.settings)
    if problem:
        attempt.status, attempt.note = "unreviewed", problem
        p.budget.exhausted = p.budget.exhausted or problem
        return
    # A local LLM (Ollama) shares the 8 GB GPU with the image model: give it the whole card for the
    # review (unload SDXL), then unload the LLM so the next drawing gets the card back. Without this
    # swap one of them spills onto the CPU and runs several times slower.
    shares_gpu = hasattr(ctx.llm, "unload")
    if shares_gpu:
        ctx.image.free_memory()
    try:
        review, step = review_panel(project=p, spec=spec, planned=planned, directed=directed,
                                    image=ctx.job_dir / attempt.image, job_dir=ctx.job_dir, attempt=attempt.attempt,
                                    prompt=attempt.prompt, consistency=attempt.consistency, llm=ctx.llm,
                                    prices=ctx.prices, seed=attempt.seed)
    except AgentFailed as exc:  # a broken review must not sink the whole manga
        if shares_gpu:
            ctx.llm.unload()
        p.add_step(exc.step)
        attempt.status, attempt.note = "unreviewed", f"Editor failed: {exc}"
        p.warn("Some panels could not be reviewed by the Editor (see the Quality loop)")
        return
    if shares_gpu:
        ctx.llm.unload()
    p.add_step(step)
    borders = drawn_borders(ctx.job_dir / attempt.image)
    if borders:
        review = flag_drawn_borders(review, borders)
        step.notes.append(f"code check: {borders} panel border(s) drawn inside the art -> fail")
    attempt.review = review
    # Only real CLIP similarities vote: the "simple" pixel fallback measures layout, not likeness.
    clip = attempt.consistency if attempt.consistency_method == "clip" else {}
    attempt.quality = combine(review, clip, cfg)


def run_quality_loop(p: MangaProject, ctx: Ctx, spec: PanelPrompt, planned: PlannedPanel, directed: DirectedPanel,
                     *, start: DrawSettings | None = None, source: str = "auto", generator: Generator | None = None,
                     max_attempts: int | None = None, seed_locked: bool = False,
                     progress: Callable[[str], None] | None = None) -> PanelResult:
    """Draw (or redraw) one panel until it passes, a limit is hit, or attempts run out."""
    key = (spec.page, spec.panel)
    cfg = QualityConfig.from_settings(ctx.settings)
    generator = generator or default_generator(p, ctx, spec, planned, directed)
    max_attempts = max_attempts or ctx.settings.editor_max_attempts
    say = progress or (lambda message: None)
    (ctx.job_dir / "panels").mkdir(parents=True, exist_ok=True)

    result = p.panel_result(*key)
    if result is None:
        result = PanelResult(page=spec.page, panel=spec.panel, image="")
        p.panels.append(result)
    if result.chosen_attempt and (p.history is None or panel_target(*key) not in p.history.current):
        # Older project without history: the drawing we are about to replace becomes the baseline version.
        record_panel(p, spec.page, spec.panel, "generate", "Before your edits")
    if result.locked:
        max_attempts = 1   # locked panel: only your own action draws it, no automatic redraws
    # A character with a locked look: automatic fixes may not change its tags or reference strength.
    look_locked = any(c is not None and c.look_locked for c in (p.character(n) for n in planned.characters))
    round_no = (max((a.round for a in result.attempts), default=0) + 1) if result.attempts else 1
    result.status = "drawing"  # resume knows this panel isn't finished
    draw = start or DrawSettings.from_spec(spec)
    this_round: list[PanelAttempt] = []
    stop_reason = ""
    cleanup: Generator | None = None        # set when the next attempt only repaints drawn text

    for index in range(max_attempts):
        number = len(result.attempts) + 1
        say(f"page {spec.page} panel {spec.panel}: drawing attempt {index + 1}")
        started = time.monotonic()
        image, info = (cleanup or generator)(draw, number)
        cleanup = None
        seconds = round(time.monotonic() - started, 2)
        path = attempt_path(ctx.job_dir, spec.page, spec.panel, number)
        image.save(path)
        p.budget.gpu_seconds = round(p.budget.gpu_seconds + seconds, 2)
        p.budget.images += 1

        attempt = PanelAttempt(
            attempt=number, round=round_no, source=source if index == 0 else "redraw",
            image=path.relative_to(ctx.job_dir).as_posix(), prompt=draw.prompt, negative_prompt=draw.negative_prompt,
            seed=draw.seed, width=spec.width, height=spec.height, ipadapter_weight=draw.ipadapter_weight,
            workflow=info.pop("workflow", ctx.image.name), seconds=seconds, fix_applied=draw.fix_applied,
            note="; ".join(draw.notes), extra=info,
        )
        attempt.consistency, attempt.consistency_method = score_consistency(p, ctx, path, list(planned.characters))
        result.attempts.append(attempt)
        this_round.append(attempt)

        say(f"page {spec.page} panel {spec.panel}: Editor reviewing attempt {index + 1}")
        review_attempt(p, ctx, attempt, spec, planned, directed, cfg)
        p.save(ctx.job_dir)  # every attempt survives a crash

        if attempt.quality and attempt.quality.passed:
            break
        if attempt.review is None:          # unreviewed (disabled / budget / Editor error): nothing to fix
            stop_reason = attempt.note
            break
        if index == max_attempts - 1:
            stop_reason = f"still failing after {max_attempts} attempts"
            break
        problem = budget_problem(p, ctx.settings)
        if problem:
            p.budget.exhausted = p.budget.exhausted or problem
            stop_reason = problem
            break
        attempt.status = "rejected"
        fix = attempt.review.fix
        if look_locked:
            fix = fix.model_copy(update={"ipadapter_weight": None, "prompt_remove": []})
        regions = text_cleanup_target(attempt.review, cfg.min_criterion)
        if regions:
            # Only drawn text is wrong: repaint those boxes instead of throwing away a good drawing.
            cleanup = text_cleanup_generator(ctx, spec, ctx.job_dir / attempt.image, regions)
            fix = fix.model_copy(update={"new_seed": False})
        redraw = apply_fix(draw.prompt, draw.negative_prompt, draw.seed, draw.ipadapter_weight, fix,
                           attempt=number, seed_locked=seed_locked or bool(regions))
        draw = DrawSettings(redraw.prompt, redraw.negative_prompt, redraw.seed, redraw.ipadapter_weight,
                            fix_applied=fix, notes=redraw.notes + ([f"inpaint {len(regions)} drawn-text region(s)"]
                                                                   if regions else []))
        p.budget.redraws += 1
        log.info("redraw p%d·%d attempt %d: %s", spec.page, spec.panel, number + 1, redraw.notes)

    best = best_attempt(this_round)
    for attempt in this_round:
        if attempt is best:
            if attempt.quality and attempt.quality.passed:
                attempt.status = "accepted"
            elif attempt.review is None:
                attempt.status = "unreviewed"
            else:
                attempt.status = "needs_review"
        elif attempt.status in ("pending", "unreviewed"):
            attempt.status = "rejected"
    result.use_attempt(best)
    result.status = {"accepted": "accepted", "needs_review": "needs_review"}.get(best.status, "unreviewed")
    result.review_note = "" if result.status == "accepted" else (
        f"Kept attempt {best.attempt} (best score): {stop_reason}" if stop_reason else "")
    kind = "generate" if source == "auto" and round_no == 1 else source
    first_note = this_round[0].note.split(";")[0]          # e.g. "instruction: angrier" / "inpaint: a lamp"
    label = ({"generate": "First drawing", "auto": "Redrawn after a restart"}.get(kind)
             or (first_note[:1].upper() + first_note[1:]) or kind.title())
    record_panel(p, spec.page, spec.panel, kind, label[:120])
    p.save(ctx.job_dir)
    return result


__all__ = ["run_quality_loop", "DrawSettings", "attempt_path", "score_consistency"]
