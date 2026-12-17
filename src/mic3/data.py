"""Shared dataset path resolution across laptop, Google Colab, labcl, and Arrhenius."""

from __future__ import annotations

import os
from pathlib import Path


def resolve_data_dir(default_subdir: str = "data") -> Path:
    """Resolve the challenge data directory without hardcoding machine paths.

    Checks ``$MIC3_DATA_DIR`` first, then ``./data`` relative to cwd or repo root,
    falling back to ``/content/data`` when running in Google Colab.
    """
    env_dir = os.environ.get("MIC3_DATA_DIR")
    if env_dir:
        return Path(env_dir).expanduser().resolve()

    cwd_candidate = Path.cwd() / default_subdir
    if cwd_candidate.exists():
        return cwd_candidate.resolve()

    repo_candidate = Path(__file__).resolve().parents[2] / default_subdir
    if repo_candidate.exists():
        return repo_candidate.resolve()

    colab_candidate = Path("/content") / default_subdir
    if Path("/content").exists():
        colab_candidate.mkdir(parents=True, exist_ok=True)
        return colab_candidate

    cwd_candidate.mkdir(parents=True, exist_ok=True)
    return cwd_candidate.resolve()
