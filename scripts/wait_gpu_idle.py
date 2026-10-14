"""Block until the GPU is free (e.g. the user closed a game), so a long real run doesn't fight over it.

    python scripts/wait_gpu_idle.py [--util 20] [--minutes 3]

Checks nvidia-smi every 30 s; returns once utilisation stayed below --util % for --minutes in a row.
Our own ComfyUI / Ollama are idle between runs, so any sustained load is someone else's program.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time


def utilisation() -> int:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return 0
    out = subprocess.run([exe, "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, timeout=10).stdout.strip()
    try:
        return int(out.splitlines()[0])
    except (IndexError, ValueError):
        return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--util", type=int, default=20)
    parser.add_argument("--minutes", type=float, default=3)
    args = parser.parse_args()
    needed = max(1, int(args.minutes * 2))
    quiet, started = 0, time.time()
    while quiet < needed:
        u = utilisation()
        quiet = quiet + 1 if u < args.util else 0
        if quiet == 0:
            print(f"[{time.strftime('%H:%M:%S')}] GPU busy ({u}%), waiting...", flush=True)
        time.sleep(30)
    print(f"[{time.strftime('%H:%M:%S')}] GPU idle after {(time.time() - started) / 60:.0f} min", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
