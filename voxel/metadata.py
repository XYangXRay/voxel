"""Loads ``metadata.toml``, the single source of app metadata and config defaults."""

import os
import tomllib
from pathlib import Path

with open(Path(__file__).with_name("metadata.toml"), "rb") as _f:
    META: dict = tomllib.load(_f)


def env_or(name: str, default):
    """Return env var ``name`` coerced to ``type(default)``, else ``default``."""
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    if isinstance(default, bool):
        return raw.strip().lower() in ("1", "true", "yes")
    return type(default)(raw)
