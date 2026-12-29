"""Event registry: persist detected events as JSONL (one JSON object per line)."""

from __future__ import annotations

import json
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parents[3] / "results" / "events"


def save_events(events: list, name: str = "qml_events") -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"{name}.jsonl"
    with open(path, "w") as fh:
        for ev in events:
            fh.write(json.dumps(ev.as_dict() if hasattr(ev, "as_dict") else ev) + "\n")
    return path
