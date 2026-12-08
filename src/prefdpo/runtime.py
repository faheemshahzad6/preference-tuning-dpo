"""Device, seeding, timing and memory bookkeeping shared by every stage."""

import json
import platform
import random
import resource
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path

import torch


def device() -> torch.device:
    return torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


class MemoryWatch:
    """Tracks the highest MPS driver allocation seen at the points we sample it."""

    def __init__(self) -> None:
        self.peak_bytes = 0

    def sample(self) -> None:
        if torch.backends.mps.is_available():
            self.peak_bytes = max(self.peak_bytes, torch.mps.driver_allocated_memory())

    def report(self) -> dict:
        # ru_maxrss is bytes on macOS.
        return {
            "peak_mps_driver_gb": round(self.peak_bytes / 1e9, 2),
            "peak_process_rss_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 2),
        }


@contextmanager
def timed(store: dict, key: str):
    start = time.perf_counter()
    yield
    store[key] = round(time.perf_counter() - start, 1)


def machine() -> dict:
    chip = subprocess.run(["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout
    return {
        "chip": chip.strip(),
        "os": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "device": str(device()),
    }


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())
