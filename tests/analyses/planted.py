"""A signed method result held in memory, and a book that holds it. Only :func:`written` touches the disk."""
import copy
import json
from pathlib import Path

import pandas as pd

from panoscope.analyses import SPECS
from panoscope.results import CHECKLIST, Package


def planted(method, rows, *, genes=(), groups=None, **info):
    """``rows`` name only the columns that matter and the rest stay blank. ``genes`` were all tested.
    Everything is text, as it is in a package that was loaded."""
    spec = SPECS[method]
    columns = dict.fromkeys([*spec.required, *(c for r in rows for c in r)])
    table = pd.DataFrame(rows, columns=list(columns)).astype(object)
    tested = pd.DataFrame({"gene": list(genes), "is_control": "false", "tested": "true"}, dtype=str)
    return Package(Path(method), {"contrast": "", "settings": {}, **info}, spec, table.where(table.notna(), "").astype(str),
                   tested, pd.DataFrame(groups if groups is not None else {}, dtype=str),
                   {"name": "R. Viewer", "files": {method: "0"}, "answers": dict.fromkeys(CHECKLIST, True)})


def holding(book, *packages):
    """The same book, as if the study also held these packages."""
    b = copy.copy(book)
    b.packages, b._added = packages, {}
    b.__dict__.pop("rows", None)
    return b


def written(folder, p, study):
    """The same package as the files a team would hand over, for a person to sign."""
    folder.mkdir(parents=True)
    for name in ("results", "genes", "groups"):
        getattr(p, name).to_csv(folder / f"{name}.csv", index=False)
    (folder / "script.R").write_text("run()")
    (folder / "package.json").write_text(json.dumps(dict(
        study=study, analysis=p.spec.analysis, method=p.spec.name, package_versions={p.spec.package: "0"}, random_seed=1,
        script="script.R", inputs=[{"name": "counts", "sha256": "0" * 64}], genes_dropped=[], replicate_unit="donor",
        published_comparison="invented", team_checks=["invented"], known_problems=[]) | p.info
        | {"settings": dict.fromkeys(p.spec.settings_to_record, "invented")}))
    return folder
