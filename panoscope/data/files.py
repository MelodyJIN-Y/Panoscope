"""Files that hold what a person decided or paid for. They are written whole or not at all, and a damaged one is
named, never read as empty."""

from __future__ import annotations

import json
import os
import shutil
import threading
import uuid
from pathlib import Path
from typing import Any, Mapping

_ADDING = threading.Lock()


def write_whole(path: Path, text: str | bytes) -> None:
    """Replace a file in one step. After a crash or a full disk the old one is still there, as it was."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with tmp.open("xb") as f:
            f.write(text.encode("utf-8") if isinstance(text, str) else text)
            f.flush()
            os.fsync(f.fileno())
        if path.exists():
            shutil.copymode(path, tmp)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def read_json(path: Path) -> dict[str, Any]:
    """What a file of the lab's own work holds. Empty when there is none yet; a damaged one is said, not skipped."""
    if not path.is_file():
        return {}
    try:
        held = json.loads(path.read_text("utf-8"))
    except ValueError:
        held = None
    if not isinstance(held, dict):
        raise ValueError(f"{path} cannot be read. It holds what was decided here, so nothing writes over it")
    return held


def _whole(raw: bytes) -> bytes:
    """The rows that were written to their end. One that was cut short as it was written does not count."""
    before, _, last = raw.rpartition(b"\n")
    try:
        json.loads(last)
    except ValueError:
        return before + b"\n" if before else b""
    return raw + b"\n"


def rows(path: Path) -> list[dict[str, Any]]:
    """Every row of a file that is only ever added to. Only a line break ends a row, never another character that ends a line."""
    out = []
    for n, line in enumerate(_whole(path.read_bytes()).split(b"\n") if path.is_file() else (), 1):
        try:
            out.append(json.loads(line)) if line else None
        except ValueError:
            raise ValueError(f"line {n} of {path} cannot be read") from None
    return out


def add_row(path: Path, row: Mapping[str, Any]) -> None:
    """Add one row. What is left of one that was cut short goes first, or the two would become one damaged line."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with _ADDING, path.open("ab+") as f:
        f.seek(0)
        raw = f.read()
        whole = _whole(raw)
        if len(whole) < len(raw):
            f.truncate(len(whole))
        f.write(whole[len(raw):] + json.dumps(row, ensure_ascii=False, default=str).encode("utf-8") + b"\n")
