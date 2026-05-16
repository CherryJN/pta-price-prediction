"""Run the daily PTA dashboard refresh pipeline.

The dashboard only needs a fresh daily average-price chart, so this pipeline
refreshes data and features, then regenerates the dedicated single-panel
Bollinger signal image. It intentionally does not run model training.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def ensure_project_dirs(project_root: Path = PROJECT_ROOT) -> None:
    for relative_path in [
        Path("data/raw"),
        Path("data/processed"),
        Path("outputs/predictions"),
    ]:
        (project_root / relative_path).mkdir(parents=True, exist_ok=True)


def build_refresh_commands(python_executable: str) -> list[list[str]]:
    return [
        [python_executable, "src/data_collection/fetch_pta_data.py"],
        [python_executable, "src/data_collection/fetch_related.py"],
        [python_executable, "src/data_collection/fetch_macro.py"],
        [python_executable, "src/data_collection/merge_data.py"],
        [python_executable, "src/preprocessing/feature_engineering.py"],
        [python_executable, "scripts/generate_dashboard_bollinger_chart.py"],
    ]


def run_commands(commands: Sequence[Sequence[str]]) -> None:
    for command in commands:
        print(f"\n[pta-dashboard-refresh] running: {' '.join(command)}", flush=True)
        subprocess.run(command, cwd=PROJECT_ROOT, check=True)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Refresh PTA dashboard chart once.")
    parser.add_argument(
        "--python",
        default=sys.executable,
        help="Python executable used to run each pipeline step.",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    ensure_project_dirs()
    run_commands(build_refresh_commands(args.python))


if __name__ == "__main__":
    main()
