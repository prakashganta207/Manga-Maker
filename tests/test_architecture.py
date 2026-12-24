"""The ports-and-adapters rule, enforced. An allowlist is stricter than a list of banned libraries:
a library nobody thought of banning fails too."""

import ast
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
BANNED = {"ollama", "httpx", "requests", "comfy", "fastapi", "redis", "rq", "torch", "transformers",
          "onnxruntime", "openai", "anthropic", "google", "langchain", "langgraph", "PIL", "cv2"}
STDLIB = set(sys.stdlib_module_names)
# Standard-library ways around the rule: load code by name, or talk to the network / another program.
BANNED_STDLIB = {"importlib", "urllib", "http", "socket", "subprocess"}


def imported(source: str) -> set[str]:
    """Top-level package names imported anywhere in the file, also inside functions."""
    names = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            names.add("." if node.level else node.module.split(".")[0])
        elif isinstance(node, ast.Call) and getattr(node.func, "id", "") == "__import__":
            names.add("__import__")
    return names


def violations(folder: str, allowed: set[str]) -> list[str]:
    ok = (STDLIB - BANNED_STDLIB) | allowed
    return [f"{path.relative_to(ROOT)} imports {name}"
            for path in sorted((ROOT / folder).rglob("*.py"))
            for name in sorted(imported(path.read_text(encoding="utf-8")) - ok)]


def test_core_imports_only_stdlib_pydantic_and_core():
    assert violations("core", {"core", "pydantic"}) == []


def test_domain_holds_models_only():
    bad = [f"{p.name}: {line.strip()}" for p in (ROOT / "core/domain").glob("*.py")
           for line in p.read_text(encoding="utf-8").splitlines()
           if line.startswith(("from core.", "import core.")) and not line.startswith("from core.domain")]
    assert bad == []


def test_render_has_no_ai():
    assert violations("render", {"render", "core", "PIL", "numpy"}) == []


@pytest.mark.parametrize("name", sorted(BANNED))
def test_the_scan_catches_banned_libraries(name):
    source = f"def f():\n    from {name}.sub import thing\n"
    assert imported(source) == {name}
    assert name not in (STDLIB - BANNED_STDLIB) | {"core", "pydantic"}
