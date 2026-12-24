"""Start Ollama and ComfyUI when they are not running yet, and stop only what we started.

Both want most of the 8 GB of VRAM and a large part of the 16 GB of RAM, so the pipeline runs them one
after the other: Ollama for the script, then ComfyUI for the drawings.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from pathlib import Path

import httpx

from app.settings import Settings
from core.ports import PortError


def answers(url: str) -> bool:
    try:
        return httpx.get(url, timeout=3).status_code == 200
    except httpx.HTTPError:
        return False


class Service:
    def __init__(self, name: str, health: str, command: list[str], cwd: Path, env: dict[str, str], log: Path,
                 wait: int):
        self.name, self.health, self.command, self.cwd = name, health, command, cwd
        self.env, self.log, self.wait = env, log, wait
        self.process: subprocess.Popen | None = None

    def start(self) -> None:
        """Does nothing when it already answers (then it also won't be stopped by us)."""
        if answers(self.health):
            return
        if not Path(self.command[0]).exists():
            raise PortError(f"{self.name} is not installed at {self.command[0]}")
        self.log.parent.mkdir(parents=True, exist_ok=True)
        with open(self.log, "ab") as log:
            self.process = subprocess.Popen(self.command, cwd=self.cwd, env={**os.environ, **self.env},
                                            stdout=log, stderr=subprocess.STDOUT)
        deadline = time.monotonic() + self.wait
        while time.monotonic() < deadline:
            if answers(self.health):
                return
            if self.process.poll() is not None:
                raise PortError(f"{self.name} stopped right after starting. See {self.log}")
            time.sleep(1)
        self.stop()
        raise PortError(f"{self.name} did not answer within {self.wait} s. See {self.log}")

    def stop(self) -> None:
        if self.process and self.process.poll() is None:
            # Ollama runs the model in a child process, so end the whole tree of *our* process.
            if os.name == "nt":
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(self.process.pid)], capture_output=True)
            else:
                self.process.terminate()
            self.process.wait(timeout=20)
        self.process = None


def ollama_service(s: Settings) -> Service:
    return Service(
        "Ollama", f"{s.ollama_url}/api/tags", [shutil.which("ollama") or "ollama", "serve"], Path.home(),
        # Flash attention and an 8-bit KV cache halve the memory for the context window, so the 8B model
        # and 8k tokens of context fit on the GPU together.
        {"OLLAMA_HOST": s.ollama_url.split("//")[-1], "OLLAMA_MODELS": s.ollama_models,
         "OLLAMA_FLASH_ATTENTION": "1", "OLLAMA_KV_CACHE_TYPE": "q8_0", "OLLAMA_MAX_LOADED_MODELS": "1",
         "OLLAMA_NUM_PARALLEL": "1"},
        s.output_path / "logs" / "ollama.log", wait=240)   # its first GPU check can take a minute


def comfyui_service(s: Settings) -> Service:
    home = Path(s.comfyui_dir)
    return Service(
        "ComfyUI", f"{s.comfyui_url}/system_stats",
        [str(home / ".venv/Scripts/python.exe"), "main.py", "--port", s.comfyui_url.rsplit(":", 1)[-1],
         "--disable-auto-launch"],
        home / "ComfyUI", {"PYTHONIOENCODING": "utf-8"}, s.output_path / "logs" / "comfyui.log", wait=600)   # its first start loads for minutes


def gpu_status() -> tuple[int, int] | None:
    """(used MiB, load %) from nvidia-smi, or None without an NVIDIA GPU."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout
        used, load = out.strip().splitlines()[0].split(",")
        return int(used), int(load)
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def on_battery() -> bool:
    """True when a laptop runs on battery (then the GPU is about 5 times slower)."""
    if os.name != "nt":
        return False
    import ctypes

    status = (ctypes.c_ubyte * 12)()          # SYSTEM_POWER_STATUS; byte 0 = 0 means no AC power
    ctypes.windll.kernel32.GetSystemPowerStatus(status)
    return status[0] == 0
