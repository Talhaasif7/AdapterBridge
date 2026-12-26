"""Shared by the experiment scripts: the result file format and the plot style."""

import argparse
import json
import platform
import shlex
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

from adapterbridge.version import __version__

HERE = Path(__file__).resolve().parent
RESULTS, RUNS, DATA = HERE / "results", HERE / "runs", HERE / "data"
COLOURS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
START = time.time()


def parse_args(doc: str | None, **extra: dict[str, Any]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--smoke", action="store_true", help="a tiny run that only shows the script works")
    for name, options in extra.items():
        parser.add_argument(f"--{name.replace('_', '-')}", **options)
    return parser.parse_args()


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=HERE, capture_output=True, text=True, check=True).stdout.strip()


# Read when the run starts: the repository may move on while it is running.
COMMIT = _git("rev-parse", "HEAD")
UNCOMMITTED = bool(_git("status", "--porcelain", "--", ":/src", ":/experiments/*.py"))


def save(name: str, smoke: bool, config: dict[str, Any], results: Any) -> Path:
    """Write results/<name>.json with everything needed to repeat the run."""
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"{name}{'.smoke' if smoke else ''}.json"
    gpu = torch.cuda.get_device_name() if torch.cuda.is_available() else None
    record = {
        "command": shlex.join(["python", f"experiments/{Path(sys.argv[0]).name}", *sys.argv[1:]]),
        "commit": COMMIT,
        "uncommitted_changes": UNCOMMITTED,
        "finished": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "wall_seconds": round(time.time() - START, 1),
        "machine": {"cpu": platform.processor(), "gpu": gpu, "system": platform.system()},
        "versions": {
            "adapterbridge": __version__,
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
        },
        "config": config,
        "results": results,
    }
    path.write_text(json.dumps(record, indent=1), "utf-8")
    print("wrote", path)
    return path


def axes(columns: int, title: str) -> tuple[Any, Any]:
    """A figure with one row of panels, in the style shared by all plots."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 10, "text.color": "#191919", "axes.labelcolor": "#666666", "axes.edgecolor": "#cccccc",
            "xtick.color": "#666666", "ytick.color": "#666666", "axes.grid": True, "grid.color": "#eeeeee",
            "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2, "legend.frameon": False,
        }
    )  # fmt: skip
    figure, panels = plt.subplots(1, columns, figsize=(5 * columns, 3.8), squeeze=False)
    figure.suptitle(title, x=0.01, ha="left", fontsize=12)
    return figure, panels[0]


def save_figure(figure: Any, json_path: Path) -> None:
    figure.tight_layout()
    figure.savefig(json_path.with_suffix(".png"), dpi=150)
    print("wrote", json_path.with_suffix(".png"))
