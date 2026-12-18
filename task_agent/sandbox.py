"""File-system sandbox: every path the agent touches must resolve inside DATA_DIR.

This enforces the two security rules of the service:
  * data outside DATA_DIR is never read or written (path traversal and symlinks are blocked);
  * nothing is ever deleted (no tool exposes deletion, and databases are opened read-only).
"""

from __future__ import annotations

from pathlib import Path

from .config import get_settings


class SandboxError(PermissionError):
    """Raised when a path escapes the data directory."""


def safe_path(path: str | Path, *, must_exist: bool = False) -> Path:
    """Resolve ``path`` and guarantee it lies inside the data directory.

    Relative paths are treated as relative to the data directory, so ``"dates.txt"``
    and ``"/data/dates.txt"`` both work.
    """
    root = get_settings().data_dir
    raw = Path(str(path).strip())
    candidate = raw if raw.is_absolute() else root / raw
    resolved = candidate.resolve()  # follows symlinks and collapses ".."
    if resolved != root and root not in resolved.parents:
        raise SandboxError(f"Access denied: {path} is outside the data directory {root}")
    if must_exist and not resolved.exists():
        raise FileNotFoundError(f"{path} does not exist")
    return resolved
