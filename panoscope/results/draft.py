"""A package for a person who has only the method's table: what the study knows is filled in, and what nobody said is said to be missing.

Nothing is guessed. The draft is unsigned like any other package: it is checked by the same rules, a person signs it, and every gap is a
known problem that the signer and each later reader are shown.
"""

from __future__ import annotations

import json
import re
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path

import pandas as pd

from panoscope import analyses
from panoscope.analyses.spec import MethodSpec, recognises
from panoscope.data import layout
from panoscope.data.study import Study
from panoscope.platforms.base import digest
from panoscope.results.package import SIGNOFF, PackageRefused, _csv, _measured, _result_genes

NOT_SAID = "not recorded"
PER_CONDITION = "samples in each condition"          # a setting that the named conditions already give


def method_of(table: Path | str) -> MethodSpec:
    """The method whose table this is, by its columns."""
    rows = _csv(Path(table))
    fits = [s for s in analyses.SPECS.values() if recognises(s, rows)]
    if not fits:
        raise PackageRefused(f"{Path(table).name} has the columns of no method that Panoscope reads. It has {', '.join(map(str, rows.columns[:12]))}. "
                             "Give the table as the method wrote it")
    if len(fits) > 1:
        raise PackageRefused(f"{Path(table).name} could come from {' or '.join(s.package for s in fits)}. Ask who made it for a whole package")
    return fits[0]


def compares(spec: MethodSpec) -> bool:
    """Whether its table is a comparison of conditions. Who was in which condition is in no such table, so a person has to say it."""
    return analyses.ANALYSES[spec.analysis].needs_conditions


def contrast_of(table: Path | str) -> tuple[str, str]:
    """The two conditions as the table's own contrast column names them, where it says "a vs b" throughout."""
    rows = _csv(Path(table))
    said = set(rows["contrast"]) if "contrast" in rows else set()
    two = re.split(r"\s+vs\.?\s+", said.pop()) if len(said) == 1 else []
    return (two[0], two[1]) if len(two) == 2 else ("", "")


def samples_of(study: Study) -> list[str]:
    return list(_samples(study)["sample"])


def draft(study: Study, table: Path | str, *, version: str = "", seed: str = "", script: Path | str | None = None,
          settings: Mapping[str, str] | None = None, conditions: Mapping[str, Sequence[str]] | None = None, replicate: str = "") -> Path:
    """Write the package of ``table`` for ``study`` and return its folder. The table is copied as it is.

    ``conditions``: each condition and its samples, the one that was tested first. ``replicate``: what was counted as one
    observation. The package's own rules refuse a comparison that did not take donors."""
    table, spec = Path(table), method_of(table)
    if script and not Path(script).is_file():
        raise PackageRefused(f"there is no script at {script}")
    if other := sorted(set(settings or {}) - set(spec.settings_to_record)):
        raise PackageRefused(f"{spec.package} has no setting called {', '.join(other)}. It has: {'; '.join(spec.settings_to_record)}")
    samples = _samples(study)
    if compares(spec):
        samples = _in_conditions(samples, conditions or {}, spec)
        if not replicate.strip():
            raise PackageRefused("what counted as one observation is not said: each donor, or each cell. Ask the person who ran it, because a "
                                 "comparison that counts cells calls far too many genes changed")
    said = {s: str((settings or {}).get(s) or "").strip() for s in spec.settings_to_record}
    if PER_CONDITION in said and not said[PER_CONDITION]:
        said[PER_CONDITION] = ", ".join(f"{len(named)} {c}" for c, named in (conditions or {}).items())
    gaps = [*(["the package version"] if not version.strip() else []), *(["the random seed"] if not seed.strip() else []),
            *(["the script"] if not script else []), *(s for s, v in said.items() if not v)]
    problems = ["only the result table was given, so nothing shows which cells it was made from"]
    if gaps:
        problems.append(f"{NOT_SAID}: {', '.join(gaps)}. So this run cannot be repeated as it was")

    rows = _result_genes(spec, _csv(table))
    left = study.inputs / "left_out.csv"
    measured = sorted(_measured(study) | (set(_csv(left)["gene"]) if left.is_file() else set()))
    # A method that reports each gene it tests did not test one without a row. Of any other, nothing says whether it did.
    absent = "false" if spec.tests_everything else ""
    genes = pd.DataFrame([(g, "false", "true" if g in rows else absent) for g in measured], columns=["gene", "is_control", "tested"])

    sha = digest(table)
    folder = layout.user_data_root() / "packages" / f"{study.id}__{spec.name}__{sha[:8]}"
    folder.mkdir(parents=True, exist_ok=True)
    for old in (folder / SIGNOFF, *folder.glob("script.*")):     # a new draft is not what anybody signed
        old.unlink(missing_ok=True)
    shutil.copyfile(table, folder / "results.csv")
    genes.to_csv(folder / "genes.csv", index=False)
    samples.to_csv(folder / "groups.csv", index=False)
    name = f"script{Path(script).suffix or '.txt'}" if script else "script.txt"
    if script:
        shutil.copyfile(script, folder / name)
    else:
        (folder / name).write_text("No script came with this table.\n", encoding="utf-8")
    (folder / "package.json").write_text(json.dumps({
        "study": study.id, "analysis": spec.analysis, "method": spec.name, "contrast": list(conditions or {}) if compares(spec) else "",
        "package_versions": {spec.package: version.strip() or NOT_SAID}, "settings": {s: v or NOT_SAID for s, v in said.items()},
        "random_seed": seed.strip() or NOT_SAID, "script": name, "inputs": [{"name": table.name, "sha256": sha}],
        "genes_dropped": [], "replicate_unit": replicate.strip() if compares(spec) else "none", "published_comparison": "", "team_checks": "", "known_problems": problems,
    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return folder


def _in_conditions(samples: pd.DataFrame, conditions: Mapping[str, Sequence[str]], spec: MethodSpec) -> pd.DataFrame:
    """The samples that were compared, each with its condition. One that was in none was not part of the comparison."""
    if len(conditions) != 2 or not all(c.strip() and named for c, named in conditions.items()):
        raise PackageRefused(f"this {spec.package} table compares two conditions, and does not say which samples were in each. Say it for both")
    of = [(s, c) for c, named in conditions.items() for s in named]
    if strange := sorted({s for s, _ in of} - set(samples["sample"])):
        raise PackageRefused(f"there is no sample called {', '.join(strange)}. There are: {', '.join(samples['sample'])}")
    if len({s for s, _ in of}) < len(of):
        raise PackageRefused("a sample was put in both conditions")
    return samples.assign(condition=samples["sample"].map(dict(of))).dropna(subset="condition")


def _samples(study: Study) -> pd.DataFrame:
    """Which donor each sample is from, as it was confirmed when the study was loaded."""
    own = study.inputs / "samples.csv"
    if own.is_file():
        return _csv(own)[["sample", "donor"]]
    names = study.manifest.get("samples") or ["S1"]
    if len(names) > 1:
        raise PackageRefused(f"{study.id} does not say which donor each of its {len(names)} samples is from, so a table alone is not enough")
    return pd.DataFrame({"sample": names, "donor": ["D1"]})
