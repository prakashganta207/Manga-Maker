"""Ask an LLM for a typed object, check it, and send the problems back until it is right.

"The LLM proposes, code checks." There are two kinds of mistake:
- the answer does not fit the schema (InvalidOutput) -> show the error, ask again;
- it fits, but breaks a rule of ours ("beat 3 has no panel") -> list the problems, ask again.
After the last try the attempt with the fewest problems is returned, and the caller repairs it in code.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Generic, TypeVar

from pydantic import BaseModel

from core.domain import AgentStep, Stage
from core.ports import InvalidOutput, LLMPort, Prompt

T = TypeVar("T", bound=BaseModel)


@dataclass
class Answer(Generic[T]):
    value: T
    step: AgentStep
    problems: list[str] = field(default_factory=list)     # what is still wrong


def ask(llm: LLMPort, prompt: Prompt, schema: type[T], *, stage: Stage, agent: str,
        check: Callable[[T], list[str]] = lambda _: [], tries: int = 3) -> Answer[T]:
    started = time.monotonic()
    step = AgentStep(stage=stage, agent=agent)
    best: tuple[int, T, list[str]] | None = None
    question = prompt
    for attempt in range(1, tries + 1):
        step.attempts = attempt
        try:
            result = llm.complete(question, schema)
        except InvalidOutput as error:
            step.notes = [*step.notes, f"try {attempt}: did not fit the schema"]
            feedback = f"Your last answer was not valid:\n{error}"
        else:
            step.model = result.model
            step.tokens_in += result.tokens_in
            step.tokens_out += result.tokens_out
            problems = check(result.value)
            if best is None or len(problems) < best[0]:
                best = (len(problems), result.value, problems)
            if not problems:
                break
            step.notes = [*step.notes, *(f"try {attempt}: {p}" for p in problems)]
            feedback = "Your last answer had these problems:\n" + "\n".join(f"- {p}" for p in problems)
        # A little more randomness each time, so the model does not repeat the same mistake.
        question = replace(prompt, user=f"{prompt.user}\n\n{feedback}\n\nWrite the complete answer again "
                                        "with these problems fixed.",
                           temperature=min(1.0, prompt.temperature + 0.15 * attempt))
    step.seconds = round(time.monotonic() - started, 1)
    if best is None:
        raise InvalidOutput(f"{agent}: no valid answer in {tries} tries. Last problem: {feedback}")
    return Answer(best[1], step, best[2])
