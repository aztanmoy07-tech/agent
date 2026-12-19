from __future__ import annotations

import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys


def get_system_info(workspace: Path) -> str:
    """Return read-only OS, disk, and NVIDIA GPU telemetry."""
    usage = shutil.disk_usage(str(workspace))
    free_gb = usage.free / (1024 ** 3)
    total_gb = usage.total / (1024 ** 3)

    lines = [
        f"OS: {platform.system()} {platform.release()} ({platform.machine()})",
        f"Python: {sys.version.split()[0]}",
        f"CPU Cores: {os.cpu_count() or 'unknown'}",
        f"Workspace: {workspace} ({free_gb:.1f} GB free / {total_gb:.1f} GB total)",
    ]

    try:
        gpu = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if gpu.returncode == 0 and gpu.stdout.strip():
            for idx, row in enumerate(gpu.stdout.strip().splitlines()):
                parts = [p.strip() for p in row.split(",")]
                if len(parts) == 5:
                    name, used, total, util, temp = parts
                    lines.append(
                        f"GPU {idx}: {name} | VRAM: {used}/{total} MiB | "
                        f"Util: {util}% | Temp: {temp}C"
                    )
                else:
                    lines.append(f"GPU {idx}: {row}")
        else:
            lines.append("GPU: nvidia-smi unavailable")
    except Exception:
        lines.append("GPU: nvidia-smi unavailable")

    return "\n".join(lines)
