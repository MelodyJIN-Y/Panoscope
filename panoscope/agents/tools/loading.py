"""Loading: the Data Converter's four tools. They describe files; none returns a single cell."""

from __future__ import annotations

import json
from typing import Annotated

from panoscope.agents.desk import Desk
from panoscope.agents.tools import Refused, say, tool
from panoscope.convert import FormatMapping
from panoscope.convert import inspect_file as describe
from panoscope.convert import list_files as files
from panoscope.convert import try_conversion as attempt


@tool
def list_files(desk: Desk) -> str:
    """List the files in the study's folder, with their sizes and types."""
    got = files(desk.folder)
    return "\n".join(", ".join(f"{k}: {v}" for k, v in f.items()) for f in got) or "The folder is empty."


@tool
def inspect_file(
        desk: Desk,
        file: Annotated[str, say("a file, as list_files names it")],
) -> str:
    """Describe one file: its columns with their types, ranges and patterns. Single cells are never shown."""
    return json.dumps(describe(desk.folder, file), ensure_ascii=False, default=str)


@tool
def propose_mapping(
        desk: Desk,
        mapping: Annotated[FormatMapping, say("the file and column for each part, with your reason and any doubts")],
) -> str:
    """Record your mapping: which file and column holds each part. A part you leave out needs a reason."""
    desk.mapping, desk.tried = mapping, ()
    return "Recorded. Now try it."


@tool
def try_conversion(desk: Desk) -> str:
    """Try the mapping you recorded. Every check comes back as passed, as failed with the reason, or as not checked
    when the files cannot say. Ask a person about those; do not make up a value so that a check passes."""
    if desk.mapping is None:
        raise Refused("record a mapping with propose_mapping first")
    checks = attempt(desk.folder, desk.mapping)
    desk.tried = checks
    return "\n".join(f"{c.status}: {c.name}. {c.detail}" for c in checks)
