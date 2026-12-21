#!/usr/bin/env python3
"""Python reader for the path configuration (standard library only).

Bash sources ``config/paths.sh``; Python imports this module. Both read the same two files in the same order:

    1. the paths file: ``$GVAMP_PATHS`` if set, else ``config/paths.env``
    2. ``config/internal.env`` (locations inside the repository)

Usage from a script one level below the repository root::

    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "config"))
    from load_paths import PATHS

    phen_dir = PATHS["PHEN_FULL_DIR"]

Supported syntax, matching what bash does with the same file: blank lines, ``#`` comments, ``KEY=VALUE``, optional
surrounding quotes, and ``${KEY}`` / ``$KEY`` references to keys defined above (or, failing that, to the
environment). A plain assignment overwrites whatever the environment held, as in bash.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

CONFIG_DIR = Path(__file__).resolve().parent
REPO_ROOT = CONFIG_DIR.parent

_ASSIGN_RE = re.compile(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$")
_REF_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}|\$([A-Za-z_][A-Za-z0-9_]*)")


def _strip_quotes(value: str) -> str:
    value = value.strip()
    if value[:1] in ("'", '"'):
        end = value.find(value[0], 1)          # closing quote; anything after it (a comment) is dropped
        return value[1:end] if end > 0 else value[1:]
    return value.split(" #", 1)[0].rstrip()


def _expand(value: str, table: dict[str, str]) -> str:
    def sub(match: re.Match) -> str:
        name = match.group(1) or match.group(2)
        return table[name] if name in table else os.environ.get(name, "")

    return _REF_RE.sub(sub, value)


def _read_env_file(path: Path, table: dict[str, str]) -> None:
    with open(path, "r", encoding="utf-8") as handle:
        for raw in handle:
            line = raw.rstrip("\n")
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            assign = _ASSIGN_RE.match(line)
            if assign:
                table[assign.group(1)] = _expand(_strip_quotes(assign.group(2)), table)


def load() -> dict[str, str]:
    """Return the resolved KEY -> path table."""
    paths_file = Path(os.environ.get("GVAMP_PATHS") or CONFIG_DIR / "paths.env")
    if not paths_file.is_file():
        raise FileNotFoundError(f"paths file not found: {paths_file}")
    table: dict[str, str] = {
        "GVAMP_CONFIG_DIR": str(CONFIG_DIR),
        "GVAMP_REPO_ROOT": str(REPO_ROOT),
        "GVAMP_PATHS": str(paths_file),
    }
    _read_env_file(paths_file, table)
    _read_env_file(CONFIG_DIR / "internal.env", table)
    return table


PATHS = load()


if __name__ == "__main__":
    for _k in sorted(PATHS):
        print(f"{_k}={PATHS[_k]}")
