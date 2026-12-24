"""Scripted language models: you give the answers per schema, they play them back in order."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from pydantic import BaseModel, ValidationError

from core.ports import InvalidOutput, LLMPort, LLMResult, PortError, Prompt, VisionPort


class _Script:
    """`answers` maps a schema class to its answers. Each may be an object, a dict (validated like real
    model output, so a bad dict raises InvalidOutput), an exception, or a function of the prompt text.
    The last answer repeats."""

    def __init__(self, answers: dict[type[BaseModel], Any]):
        self.answers = {k: v if isinstance(v, list) else [v] for k, v in answers.items()}
        self.used: dict[type[BaseModel], int] = defaultdict(int)
        self.prompts: list[str] = []
        self.released = 0

    def play(self, text: str, schema: type[BaseModel]) -> LLMResult:
        self.prompts.append(text)
        if schema not in self.answers:
            raise PortError(f"The mock has no answer for {schema.__name__}")
        script = self.answers[schema]
        answer = script[min(self.used[schema], len(script) - 1)]
        self.used[schema] += 1
        if callable(answer) and not isinstance(answer, (type, BaseModel)):
            answer = answer(text)
        if isinstance(answer, Exception):
            raise answer
        if isinstance(answer, dict):
            try:
                answer = schema.model_validate(answer)
            except ValidationError as error:
                raise InvalidOutput(str(error), str(answer)) from error
        return LLMResult(answer.model_copy(deep=True), model="mock")


class MockLLM(_Script, LLMPort):
    def complete(self, prompt: Prompt, schema):
        return self.play(f"{prompt.system}\n\n{prompt.user}", schema)

    def release(self) -> None:
        self.released += 1


class MockVision(_Script, VisionPort):
    def review(self, images: list[bytes], question: str, schema):
        return self.play(question, schema)

    def release(self) -> None:
        self.released += 1
