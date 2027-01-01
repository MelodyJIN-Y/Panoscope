"""The names a gene goes by, so that asking for HER2 finds ERBB2.

Names only: nothing here says what a gene does or where it is found. The table is the HGNC
complete set (genenames.org, CC0), cut to symbols and other names; its first lines say when.

ponytail: human names. A mouse symbol is found when it differs only in case (Erbb2). One that only the mouse
has is no gene here unless it is on the panel, so the panel-absence rule does not reach it, and a few are taken for a
human gene of a similar name. Add the MGI table when a mouse study needs the rest.
"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

TABLE = Path(__file__).with_name("gene_names.tsv")
GREEK = str.maketrans({"α": "A", "β": "B", "γ": "G", "δ": "D", "κ": "K"})


def _key(name: str) -> str:
    """KI67, Ki-67 and ki 67 are one name."""
    return re.sub(r"[^A-Z0-9]", "", name.translate(GREEK).upper())


@lru_cache(maxsize=1)
def _names() -> tuple[dict[str, str], dict[str, str], dict[str, set[str]]]:
    symbols: dict[str, str] = {}
    exact: dict[str, str] = {}
    loose: dict[str, set[str]] = {}
    for line in TABLE.read_text(encoding="utf-8").splitlines():
        if line.startswith(("#", "symbol\t")):
            continue
        symbol, _, more = line.partition("\t")
        symbols[_key(symbol)] = symbol
        for n in filter(None, more.split("|")):
            exact[n.upper()] = symbol
            loose.setdefault(_key(n), set()).add(symbol)
    return symbols, exact, loose


def symbol_for(name: str) -> str:
    """The official symbol of the one gene that goes by this name, or "" when none or several do."""
    symbols, exact, loose = _names()
    k = _key(name)
    owners = loose.get(k, set())
    return symbols.get(k) or exact.get(name.strip().upper()) or (next(iter(owners)) if len(owners) == 1 else "")
