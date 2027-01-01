"""What every platform adapter needs and must not reimplement: the file digest, how a name is
read out of a table, and §6.3's fourth blocker.

No base *class*: ``PlatformAdapter`` is a ``Protocol`` (``types/contracts.py``).

**``declared_clustering``** lives here so no adapter can get it wrong on its own.
An undeclared clustering mode blocks the study when, and only when, there is more
than one sample (``Conditions`` carries no sample count). With one sample
``"independent"`` is a tautology, not a default. An unrecognised mode string raises.
"""

from __future__ import annotations

import hashlib
import re
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal, Mapping, Sequence

from panoscope.types.contracts import UndeclaredClustering

if TYPE_CHECKING:
    import pandas as pd

ClusteringMode = Literal["joint", "independent", "integrated"]

CLUSTERING_MODES: Final[Mapping[str, str]] = {
    "joint": "all samples together", "independent": "each sample by itself",
    "integrated": "together, after correcting for differences between samples"}
"""The closed vocabulary ``PlatformAdapter.clustering_mode`` may return, and what each word means to a person."""

class UndeclaredSamples(UndeclaredClustering):
    """The same blocker, hit one level earlier: the sample LIST is undeclared.

    Per-sample inputs on disk with no samples named must not become "one sample,
    therefore independent". A subclass of ``UndeclaredClustering`` so every caller
    that renders the fourth blocker as a checklist line renders this one too.
    """


def digest(path: str | Path) -> str:
    """sha256 over the file's BYTES, for ``ReadingRecord.sha256``.

    Over the bytes, not the parsed table, so a parser upgrade cannot move it.
    Streamed, since a store's tables are not guaranteed small.
    """
    with open(path, "rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _plain(name: str) -> str:
    """7 for 7.0 and 100000 for 1e+05, or "" when this is no whole number that software wrote as a decimal."""
    if not re.fullmatch(r"-?\d+\.0+|\d(\.\d+)?e\+\d\d", name):
        return ""
    return str(int(n)) if (n := Decimal(name)) == n.to_integral_value() else ""


def as_text(names: pd.Series) -> pd.Series:
    """The known names in a column, as text: a cell, a sample or a cluster has a name, never a number, so 007 stays 007, and 1.1 is not
    1.10. Where all of them are whole numbers, a number has one name in every table: a gap in the column turns 7 into 7.0, and R writes
    100000 as 1e+05."""
    s = names.dropna().astype(str).str.strip()
    odd = s[~s.str.isdigit() & (s != "")]
    if odd.empty or not _plain(odd.iloc[0]):             # as nearly always, and quick for a large slide
        return s
    plain = {x: _plain(x) for x in odd.unique()}
    return s.map(lambda x: plain.get(x, x)).astype(str) if all(plain.values()) else s


def declared_clustering(samples: Sequence[str], declared: str | None,
                        where: str) -> ClusteringMode:
    """§6.3's fourth blocker, enforced once. Never guesses; never defaults.

    ``where`` names the store in the error, because the biologist's next action is
    to go and declare the mode in that specific manifest, and "undeclared clustering
    mode" with nothing to open is a traceback rather than a task.
    """
    if declared is not None:
        mode = str(declared).strip().lower()
        if mode not in CLUSTERING_MODES:
            raise UndeclaredClustering(
                f"{where} declares clustering mode {declared!r}, which is not one of "
                f"{', '.join(CLUSTERING_MODES)}. An unrecognised word is not a "
                "declaration; say which of the three it was."
            )
        return mode  # type: ignore[return-value]  # checked against the closed list

    if len(samples) > 1:
        raise UndeclaredClustering(
            f"{where} holds {len(samples)} samples ({', '.join(map(str, samples))}) "
            "and does not declare how they were clustered. Joint "
            "and independent clustering give the same cluster labels two different "
            "meanings, so this cannot be defaulted: declare "
            f"{' | '.join(CLUSTERING_MODES)}."
        )
    return "independent"
