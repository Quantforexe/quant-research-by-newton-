"""Load YAML configuration from config/ with dot-path access."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml

CONFIG_DIR = Path(__file__).resolve().parents[2] / "config"


@lru_cache(maxsize=None)
def load(name: str) -> dict:
    """Load config/<name>.yaml once."""
    with open(CONFIG_DIR / f"{name}.yaml") as fh:
        return yaml.safe_load(fh)


def get(dotted: str, default=None):
    """get('qml.retest.tolerance_atr') -> 0.15"""
    node: object = load(dotted.split(".")[0])
    for key in dotted.split(".")[1:]:
        if not isinstance(node, dict) or key not in node:
            return default
        node = node[key]
    return node
