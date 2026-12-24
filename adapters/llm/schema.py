"""Turn a Pydantic model into the simple JSON schema that language model servers accept."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ValidationError

from core.ports import InvalidOutput

KEEP = {"type", "properties", "items", "enum", "required", "description", "maxItems", "minItems", "anyOf"}


def simple_schema(model: type[BaseModel]) -> dict[str, Any]:
    """Pydantic puts nested models in "$defs" and points to them with "$ref". Small servers handle that
    badly, so every reference is replaced by the thing it points to. Every field is also marked required:
    a small model skips optional fields, and an explicit empty list is clearer than a missing one."""
    root = model.model_json_schema()
    definitions = root.get("$defs", {})

    def walk(node: Any) -> Any:
        if not isinstance(node, dict):
            return node
        if "$ref" in node:
            target = definitions[node["$ref"].rsplit("/", 1)[-1]]
            return walk({**target, **{k: v for k, v in node.items() if k != "$ref"}})
        out = {k: v for k, v in node.items() if k in KEEP}
        if "properties" in out:
            out["properties"] = {name: walk(child) for name, child in out["properties"].items()}
            out["required"] = list(out["properties"])
        if "items" in out:
            out["items"] = walk(out["items"])
        if "anyOf" in out:
            out["anyOf"] = [walk(child) for child in out["anyOf"]]
        return out

    return walk(root)


def parse(text: str, model: type[BaseModel]) -> BaseModel:
    """Validate the answer. The error text is short and names the field, because the model reads it."""
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`").removeprefix("json").strip()
    try:
        return model.model_validate_json(text)
    except ValidationError as error:
        lines = [f"- {'.'.join(map(str, e['loc'])) or 'answer'}: {e['msg']}" for e in error.errors()[:8]]
        raise InvalidOutput("\n".join(lines), text) from error
