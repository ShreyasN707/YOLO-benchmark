"""
src/utils/config.py

Loads the YAML config and resolves all paths relative to the repo root.
Used by every script so they all share one consistent view of the config.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml


def load_config(config_path: str | Path) -> dict[str, Any]:
    """
    Load a YAML config file and resolve relative paths under `paths.*`
    to absolute paths anchored at the repository root.

    The repo root is defined as the directory that contains the
    config file's parent directory (i.e. two levels up from configs/).
    That way this works regardless of where the script is called from.

    Parameters
    ----------
    config_path : str or Path
        Path to the YAML config file (e.g. configs/base.yaml).

    Returns
    -------
    dict
        Fully resolved config dictionary.
    """
    config_path = Path(config_path).resolve()
    repo_root = config_path.parent.parent  # configs/ -> repo root

    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    # Resolve every entry under `paths` to an absolute path
    if "paths" in cfg:
        for key, rel_path in cfg["paths"].items():
            cfg["paths"][key] = str(repo_root / rel_path)

    cfg["_repo_root"] = str(repo_root)
    cfg["_config_path"] = str(config_path)
    return cfg


def ensure_dirs(cfg: dict[str, Any]) -> None:
    """Create all directories listed under cfg['paths'] if missing."""
    for path_str in cfg.get("paths", {}).values():
        Path(path_str).mkdir(parents=True, exist_ok=True)
