from __future__ import annotations

import shutil
import subprocess
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = PROJECT_ROOT / "outputs" / "papers"
MARKDOWN_PATH = PAPER_DIR / "PTA期货价格预测论文初稿.md"
PROJECT_DOCX_PATH = PAPER_DIR / "PTA期货价格预测论文初稿.docx"
DESKTOP_DOCX_PATH = Path(r"C:\Users\22072\OneDrive\Desktop\PTA期货价格预测论文初稿.docx")


def require_pandoc() -> str:
    pandoc = shutil.which("pandoc")
    if pandoc is None:
        raise RuntimeError(
            "pandoc is required to sync the paper because Word formulas must be "
            "real OMML equation objects, not code-style LaTeX text."
        )
    return pandoc


def build_docx(pandoc: str, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            pandoc,
            str(MARKDOWN_PATH),
            "--from",
            "markdown+tex_math_dollars",
            "--to",
            "docx",
            "--output",
            str(output_path),
        ],
        cwd=PROJECT_ROOT,
        check=True,
    )


def main() -> None:
    pandoc = require_pandoc()
    build_docx(pandoc, PROJECT_DOCX_PATH)
    build_docx(pandoc, DESKTOP_DOCX_PATH)
    print(f"updated: {PROJECT_DOCX_PATH}")
    print(f"updated: {DESKTOP_DOCX_PATH}")


if __name__ == "__main__":
    main()
