"""Dynamic project path resolution utilities for BYOU-AI."""

import os
from pathlib import Path

# Project root resolved dynamically relative to this file (src/project_paths.py -> project root)
PROJECT_ROOT: Path = Path(
    os.environ.get("BYOU_AI_ROOT", Path(__file__).resolve().parent.parent)
).resolve()

SRC_DIR: Path = PROJECT_ROOT / "src"
DATASET_DIR: Path = PROJECT_ROOT / "dataset"
MANIFEST_DIR: Path = DATASET_DIR / "manifests"
MODELS_DIR: Path = PROJECT_ROOT / "models"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"


def project_path(*parts: str) -> Path:
    """Return an absolute Path anchored at PROJECT_ROOT."""
    return PROJECT_ROOT.joinpath(*parts)


def to_posix_relpath(path: os.PathLike | str) -> str:
    """Return a POSIX-formatted path relative to PROJECT_ROOT."""
    return Path(path).resolve().relative_to(PROJECT_ROOT).as_posix()
