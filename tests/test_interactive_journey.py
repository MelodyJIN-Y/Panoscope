"""What a biologist does on the Markers page before deciding anything: pick a cluster, pin a
marker, read the rows that were never measured. Decisions and the report are in tests/journeys.

Keys are read off the running app, not written here: a renamed key fails loudly instead of
quietly testing nothing."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from panoscope.types.measured import MeasuredState

APP = str(Path(__file__).resolve().parents[1] / "panoscope" / "app.py")


def _at(page: str):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(APP, default_timeout=300)
    at.session_state["active_page"] = page
    at.run()
    return at


def _keys(at) -> dict:
    return {(w.key or ""): w for w in at.button}


def _text(at) -> str:
    return " ".join(m.value for m in at.markdown)


def _nums(t: str) -> set:
    return set(re.findall(r"\b\d{1,2}\.\d{2,4}\b", t))


# --------------------------------------------------------------------------- #
def test_the_rail_selects_a_unit_and_the_evidence_follows(app_tree) -> None:
    """The first thing a biologist does: pick a cluster."""
    at = _at("markers")
    rail = {k: v for k, v in _keys(at).items() if k.startswith("rail_")}
    assert len(rail) >= 2, f"the rail offers {len(rail)} unit(s)"

    before = _text(at)
    target = sorted(rail)[1]
    rail[target].click().run()
    after = _text(at)
    assert after != before, f"clicking {target} changed nothing on screen"
    assert target.split("_", 1)[1] in after


@pytest.mark.req("UI-5.3-02")
def test_pinning_a_marker_changes_the_view_and_no_value(app_tree) -> None:
    """A viewing control changes the picture, NEVER a number (CLAUDE.md).

    The strong half is the second assertion: every number that survives the click
    must be unchanged. A pin that silently rescaled or re-ranked a statistic would
    pass a "did the page change?" test while violating the rule the interface
    rests on.
    """
    at = _at("markers")
    pins = {k: v for k, v in _keys(at).items() if k.startswith("sfsel_")}
    if not pins:
        pytest.skip("this study's evidence table has no pinnable row")

    before = _text(at)
    nums_before = _nums(before)
    pins[sorted(pins)[0]].click().run()
    after = _text(at)
    nums_after = _nums(after)

    assert after != before, "pinning changed nothing"
    assert nums_before, "no number on screen before the pin; nothing to hold fixed"
    # EVERY number that was on screen must still be on screen. Not an intersection:
    # `nums_before & nums_after <= nums_before` holds for ANY two sets, which is what
    # this assertion used to say -- it could not fail, and a mutation doubling every
    # statistic on pin left the whole suite green. A pin may ADD numbers (the pinned
    # marker's own panel appears), so this is a superset check, not equality.
    moved = nums_before - nums_after
    assert not moved, (
        f"pinning moved {len(moved)} value(s) when only the view should have "
        f"changed: {sorted(moved)[:8]}"
    )


def test_the_rendered_page_names_the_genes_it_never_measured(app_tree) -> None:
    """End-to-end form of the rule: a hatched row is not an anonymous row.

    ``tests/test_surface_markers.py`` pins the renderer. This pins the PAGE, through
    the same ``render_surface`` path the biologist hits -- the path where the bug
    actually lived, and the one ``surface.table_html`` silently does not exercise.
    On the demo study 196 of c1's 280 rows are non-observed; every one of them must
    still say which gene it is talking about.
    """
    from panoscope.ui import evidence_table as et

    at = _at("markers")
    unit = {k: v for k, v in _keys(at).items() if k.startswith("rail_")}
    assert unit, "the rail offers no unit to read"
    cluster = sorted(unit)[0].split("_", 1)[1]

    built = et.unit_build(cluster)
    if built is None:
        pytest.skip(f"this study produces no record for {cluster}")
    hidden = [r for r in et.rows_for(cluster, built)
              if r.state is not MeasuredState.OBSERVED]
    if not hidden:
        pytest.skip(f"{cluster} has no non-observed row to check")

    page = _text(at)
    missing = [r.values["gene"] for r in hidden
               if str(r.values["gene"]) not in page]
    assert not missing, (
        f"{len(missing)} of {len(hidden)} non-observed rows render with no name "
        f"on {cluster}: {missing[:8]}"
    )
