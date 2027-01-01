"""The cluster rail, rendered: what the biologist sees down the left side."""
from __future__ import annotations

import csv
import json
import re
import shutil

import pytest

from tests.conftest import DEMO_ID
from tests.ui.screen import open_app, run


def _rail(at_tree):
    from streamlit.testing.v1 import AppTest

    def _run() -> None:
        from panoscope.ui import cluster_rail, state

        state.init_state()
        cluster_rail.render_rail()

    at = AppTest.from_function(_run, default_timeout=60)
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    return {b.key.removeprefix("rail_"): b.label for b in at.button if b.key.startswith("rail_")}


@pytest.mark.req("SKM-3d-03", "UI-5.2-04")
def test_the_rail_flags_re_check_on_exactly_the_clusters_whose_record_says_verify(app_tree):
    """Expected from the build's verdicts.csv, not from the rail's own reader."""
    with (app_tree / DEMO_ID / "interp" / "verdicts.csv").open() as f:
        verify = {r["cluster"]: r["verify"] == "TRUE" for r in csv.DictReader(f)}
    assert set(verify.values()) == {True, False}          # the demo has both
    labels = _rail(app_tree)
    assert set(labels) == set(verify)
    assert {c: "⚑" in label for c, label in labels.items()} == verify


def test_a_cluster_that_only_the_open_study_has_can_be_chosen(app_tree):
    """A tap is handled before the page is drawn. It must know the open study then, and not the default one."""
    other = app_tree / "other"
    shutil.copytree(app_tree / "synthetic_multisample_fixture", other)
    for f in (*other.rglob("*.csv"), *other.rglob("*.json")):
        f.write_text(re.sub(r"\bc([123])\b", r"c1\1", f.read_text()))          # c11, c12 and c13: the demo stops at c9
    manifest = json.loads((other / "manifest.json").read_text())
    (other / "manifest.json").write_text(json.dumps(manifest | {"dataset_id": "other"}))
    at = open_app("markers", study=(str(app_tree.parent), "other"))
    assert at.session_state["selected_cluster"] is None and "c11" in at.query_params["cluster"]
    run(at.button(key="rail_c13").click())
    assert at.session_state["selected_cluster"] == "c13" and "c13" in at.query_params["cluster"]
