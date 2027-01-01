"""The Markers / review screen, as the biologist sees it (plan Stage 5, 5.1-5.12, 5.28, 5.30).

Every expected value comes from the study's own input files or the spec, never from the
module that renders it.
"""
from __future__ import annotations

import csv
import json
import re
import shutil

import pandas as pd
import pytest

from tests.conftest import DEMO_ID, clear_all_caches
from tests.journeys.flow import ask
from tests.ui.screen import (evidence_rows, figure_values, open_app, plain, raw_markdown, run,
                             screen_text, widget_keys)


@pytest.fixture
def demo(app_tree):
    """The per-test copy of the demo study, and its committed input rows."""
    study = app_tree / DEMO_ID
    with (study / "inputs" / "markers_top.csv").open() as f:
        rows = list(csv.DictReader(f))
    with (study / "interp" / "verdicts.csv").open() as f:
        verdicts = {r["cluster"]: r for r in csv.DictReader(f)}
    with (study / "inputs" / "reference" / "lab_markers.csv").open() as f:
        types = sorted({r["cell_type"] for r in csv.DictReader(f)})
    return type("Demo", (), dict(dir=study, rows=rows, verdicts=verdicts, types=types))


def _record(study, unit):
    return json.loads((study / "interp" / "records" / "assignment" / f"{unit}.json").read_text())


def _frozen(study) -> dict:
    """The build's outputs a decision must never touch: band, verify, confidence_score."""
    return {p.name: p.read_bytes() for p in
            [study / "interp" / "verdicts.csv", *(study / "interp" / "records").rglob("*.json")]}


def _asked(cluster):
    """The page, once somebody has asked for the supplied call: what the call leads one to expect shows with it."""
    return run(open_app("markers", cluster=cluster).toggle(key=f"rv_reveal_{cluster}").set_value(True))


def _decisions() -> dict:
    from panoscope.pipeline import store

    return store.load_decisions(DEMO_ID)


# --------------------------------------------------------------------------- #
# 5.10  The four states, visibly distinct (and never a zero)
# --------------------------------------------------------------------------- #
_STATES = {  # state -> (glyph, word) from interface-design §2.3 / CLAUDE.md
    "observed": ("●", "observed"),
    "tested_absent": ("◐", "measured, not a marker here"),
    "never_measured": ("⊘", "never measured"),
}
NO_CLUSTER = "measured, given to no cluster"            # said of a gene on the panel, in the place of "never measured"


@pytest.mark.req("ARCH-13.4-01", "UI-2.3-01", "UI-2.3-02")
def test_each_state_row_carries_its_glyph_its_class_and_its_word_and_never_a_zero(demo):
    """c1: the reported genes are observed with a number; the NoSig genes were measured and
    given to no cluster; the off-panel canonical marker was never measured; the rest of the
    panel was tested and not reported here. Membership is read from markers_top.csv."""
    at = _asked("c1")
    rows = evidence_rows(at)
    reported = {r["gene"] for r in demo.rows if r["top_cluster"] == "c1"}
    nosig = {r["gene"] for r in demo.rows if r["top_cluster"] == "NoSig"}
    by_state: dict[str, set] = {s: set() for s in _STATES}
    for key, row in rows.items():
        gene = key.rsplit(":", 1)[1]
        state = next(s for s in _STATES if f"s-{s}" in row["html"])
        glyph, word = _STATES[state]
        word = NO_CLUSTER if gene in nosig else word                    # it is on the panel, so it was measured
        assert f"{glyph} {word}" in row["text"], (gene, row["text"])
        by_state[state].add(gene)
        if state == "observed":
            assert re.search(r"\d+\.\d\d", row["cells"][0]), (gene, row["cells"])
            continue
        # Not a number, not a blank, not a zero: a dash, or the hatch where nothing was measured, and the word beside it.
        assert ('class="pano-sf-hatch"' in row["html"]) == (state == "never_measured" and gene not in nosig), gene
        for cell in row["cells"]:
            assert cell and not re.fullmatch(r"0(\.0+)?|nan|None|NaN", cell), (gene, cell)
            assert not re.search(r"\d+\.\d+", cell), (gene, cell)
    assert by_state["observed"] == reported
    assert nosig < by_state["never_measured"]
    assert by_state["never_measured"] - nosig == {"KRT18"}      # canonical, off the panel
    assert by_state["tested_absent"] and not by_state["tested_absent"] & (reported | nosig)
    md = raw_markdown(at)
    assert f"MEASURED, GIVEN TO NO CLUSTER - {len(nosig)} on panel" in md
    assert "NEVER MEASURED - 1 off panel" in md


@pytest.mark.req("ARCH-13.4-01", "UI-2.3-07")
def test_an_off_panel_row_and_a_row_given_to_no_cluster_say_different_words_on_the_row(demo):
    """ADIPOQ (measured, and given to no cluster) and KRT18 (off the panel) both argue
    nothing, for different reasons. The reason is a visible word on the row,
    not only the block heading above it or a tooltip."""
    rows = evidence_rows(_asked("c1"))
    status = 3                                       # Gene, glm_coef, pearson, Status
    assert [rows[f"gene|g=gene:{g}"]["cells"][status] for g in ("KRT18", "ADIPOQ", "CD3E")] == [
        "⊘ never measured: not on the panel", f"⊘ {NO_CLUSTER}", "◐ measured, not a marker here: marks c5"]


@pytest.mark.req("UI-2.3-07")
def test_a_gene_that_the_analysis_left_out_is_not_called_unmeasured_in_the_table(demo):
    """The instrument read CD3D, and the results do not cover it. A typed name was told so, and the table above said
    "not on the panel" of the best known marker of the very call it stood under."""
    at = _asked("c5")
    row = evidence_rows(at)["gene|g=gene:CD3D"]
    assert row["cells"][3] == "⊘ left out of this analysis" and "never" not in row["text"]
    said = raw_markdown(at)
    assert "NEVER MEASURED, OR LEFT OUT OF THIS ANALYSIS - 1" in said and "off panel" not in said
    assert "1 left out of this analysis" in said                                  # the ribbon counts it under its own name
    assert re.search(r'title="left out of this analysis"[^>]*data-claim="gene\|g=gene:CD3D"', said)      # and the chip of the T cell


@pytest.mark.req("UI-2.3-01")
def test_only_a_gene_that_was_never_measured_is_hatched(demo):
    """The hatch means that no measurement exists here (interface-design §2.3). A gene that was measured must not wear
    the same texture, whether it peaks elsewhere or was given to no cluster."""
    rows = evidence_rows(_asked("c1")).items()
    hatched = {k.rsplit(":", 1)[1] for k, r in rows if "pano-sf-hatch" in r["html"]}
    assert hatched == {"KRT18"}, hatched                                    # the only row that is not on the panel


@pytest.mark.req("UI-5.3-01")
def test_what_a_hidden_call_leads_one_to_expect_is_hidden_with_it(demo):
    """TCL1A, LILRA4, SPIB and PLD4 marked "canonical", and CLEC4C and IRF7 listed as expected and not on the panel,
    say plasmacytoid dendritic cell to anyone who works with them, before they have looked for themselves. IL3RA is the seventh."""
    def given_away(at) -> tuple[int, set[str]]:
        rows = evidence_rows(at)
        return sum("canonical" in r["text"] for r in rows.values()), {"CLEC4C", "IRF7"} & {k.rsplit(":", 1)[1] for k in rows}

    at = open_app("markers", cluster="c8")
    assert given_away(at) == (0, set()) and "which markers it leads you to expect" in screen_text(at)
    assert given_away(run(at.toggle(key="rv_reveal_c8").set_value(True))) == (7, {"CLEC4C", "IRF7"})


# --------------------------------------------------------------------------- #
# 5.8 / 5.11  The bin control: default 50 µm, changes the picture, never a value
# --------------------------------------------------------------------------- #
@pytest.mark.req("UI-1.3-01")
def test_the_bin_control_opens_on_50_um(demo):
    at = open_app("markers", cluster="c1", markers="ERBB2")
    assert at.radio(key="bin_um_global").value == 50
    assert "pano_density_gene_ERBB2_50" in figure_values(at)
    assert "ERBB2 transcript detections, pre-segmentation - 50 um" in screen_text(at)


def _counts(trace) -> list:
    """The hover counts the density figure drew, absent bins dropped."""
    return sorted(c[0] for row in trace["customdata"] for c in row if c[0] == c[0])


def _frame_counts(demo, um: int) -> list:
    """The study's precomputed frame at ``um`` (viz/hexbin), read straight off the file."""
    import pandas as pd

    return sorted(pd.read_parquet(demo.dir / "viz" / "hexbin" / f"ERBB2_{um}um.parquet")
                  ["count"].astype(float))


@pytest.mark.req("UI-2.8-01", "CLAUDE-IF-01", "ARCH-13.2-02")
def test_changing_the_bin_changes_the_density_picture_and_no_value(demo):
    """The hexes must re-aggregate (a dead control would pass the invariance half);
    every other line on the screen and every other figure must stay identical."""
    at = open_app("markers", cluster="c1", markers="ERBB2")
    text0, figs0, rows0 = screen_text(at).splitlines(), figure_values(at), evidence_rows(at)
    run(at.radio(key="bin_um_global").set_value(100))
    text1, figs1 = screen_text(at).splitlines(), figure_values(at)

    assert "pano_density_gene_ERBB2_50" in figs0 and "pano_density_gene_ERBB2_100" in figs1
    d0, d1 = figs0.pop("pano_density_gene_ERBB2_50"), figs1.pop("pano_density_gene_ERBB2_100")
    # The figure draws the precomputed frame AT that bin: a loader stuck on 50 um and
    # merely regridded at 100 would still fill fewer cells, so compare the counts.
    assert _counts(d0[0]) == _frame_counts(demo, 50)
    assert _counts(d1[0]) == _frame_counts(demo, 100)
    assert figs1 == figs0                             # cell map, UMAPs, dot plot
    assert evidence_rows(at) == rows0
    # Only the density caption moved, and it names the new bin.
    changed = (set(text0) ^ set(text1))
    assert changed and all("um square bins" in ln for ln in changed), changed
    assert any("- 100 um square bins" in ln for ln in text1)


# --------------------------------------------------------------------------- #
# 5.12  Click-back
# --------------------------------------------------------------------------- #
@pytest.mark.req("ARCH-13.5-01")
def test_every_evidence_row_resolves_to_a_record_decision_that_names_its_frame(demo):
    """A row's ``data-claim`` lands on the record's own decision for that subject, and
    that decision states the conditions it was made under (the capability frame)."""
    at = _asked("c1")
    refs: dict[str, list] = {}
    for d in _record(demo.dir, "c1")["decisions"]:
        for r in d["refs"]:
            refs.setdefault(r, []).append(d)
    rows = evidence_rows(at)
    assert len(rows) == len(demo.rows) + 1           # the panel + the off-panel canonical
    for key in rows:
        assert key in refs, key
        assert any(d["rule"].startswith("measure:")
                   and re.search(r"\b(panel|detect):", " ".join(d["because"]))
                   for d in refs[key]), (key, refs[key])


@pytest.mark.req("ARCH-13.5-01")
def test_every_anchor_on_the_page_resolves_to_the_record(demo):
    """Or it names a gene of a reference list that this panel never measured. No record can hold a measurement of that."""
    from panoscope.ui import data_access as da

    at = open_app("markers", cluster="c1")
    refs = {r for d in _record(demo.dir, "c1")["decisions"] for r in d["refs"]}
    anchors = {a for a in re.findall(r'data-claim="([^"]*)"', raw_markdown(at))
               if not a.startswith("note:")}
    assert {a.removeprefix("gene|g=gene:") for a in anchors - refs}.isdisjoint(da.panel_names()), sorted(anchors - refs)


@pytest.mark.req("ARCH-13.5-01")
def test_every_row_opens_onto_its_evidence_and_what_it_was_measured_in(demo):
    """As a sentence does in the conversation, the case panel and the results page."""
    rows = evidence_rows(open_app("markers", cluster="c1"))
    assert all(re.search(rf"\b{re.escape(key.rsplit(':', 1)[1])}@c1 · .*\b(panel|detect):\S+", r["opens"]) for key, r in rows.items())
    said = rows["gene|g=gene:CD3E"]["opens"]
    assert "CD3E was measured but is not a marker of c1; it is a marker of c5. Its mean in the exported cells is" in said, said
    kit = evidence_rows(open_app("markers", cluster="c9"))["gene|g=gene:KIT"]                 # no marker of c9, and in nearly all its cells
    assert "marks c4, though more of it is here" in kit["text"] and "6.11 in c9 and 1.02 in c4" in kit["opens"], kit


@pytest.mark.req("UI-2.1-03", "UI-2.3-06")
def test_a_long_block_folds_so_that_the_decision_is_not_below_280_rows(demo):
    """c1 has 84 markers, 147 genes that mark another cluster and 49 given to no cluster. The headings count them all.
    What matters to the call stays in view, and is not marked as such while the call is hidden."""
    at = open_app("markers", cluster="c8")
    folds = [e.label for e in at.expander if re.match(r"\d+( more)?: ", e.label)]
    assert folds == ["227: ABCC11, ACTA2, ACTG2, ADAM9 …", "49: ADIPOQ, AKR1C1, AKR1C3, ALDH1A3 …"], folds
    inside = {k for e in at.expander for k in evidence_rows(e)}
    assert "MEASURED, NOT A MARKER HERE - 227 on panel" in raw_markdown(at) and "gene|g=gene:IL3RA" in inside
    run(at.toggle(key="rv_reveal_c8").set_value(True))
    inside = {k for e in at.expander for k in evidence_rows(e)}
    assert "gene|g=gene:IL3RA" not in inside and "gene|g=gene:TCL1A" not in inside and len(inside) == 226 + 49
    at = open_app("markers", cluster="c1", markers="ANKRD30A")                      # chosen, so in view although it is the 11th
    inside = {k for e in at.expander for k in evidence_rows(e)}
    assert [e.label for e in at.expander][:1] == ["73 more: FASN, MLPH, CDH1, SERPINA3 …"] or "gene|g=gene:ANKRD30A" not in inside


# --------------------------------------------------------------------------- #
# 5.30  The proposal names the runner-up and what separated them
# --------------------------------------------------------------------------- #
@pytest.mark.req("UI-2.5-01", "UI-2.1-02")
def test_the_proposal_header_names_the_runner_up_and_the_gene_with_its_number(demo):
    """c3: T cells' CD4 also peaks in c3 (markers_top.csv), so T cells is the rejected
    alternative and CD4's glm_coef is the number shown beside it."""
    cd4 = next(r for r in demo.rows if r["gene"] == "CD4")
    assert cd4["top_cluster"] == "c3"
    at = open_app("markers", cluster="c3")
    assert "rejected:" not in screen_text(at)          # hidden until tapped
    run(at.toggle(key="rv_reveal_c3").set_value(True))
    line = next(ln for ln in screen_text(at).splitlines() if "rejected:" in ln)
    assert "rejected: T Cells" in line
    assert f"CD4 (glm_coef {float(cd4['glm_coef']):.2f})" in line, line


# --------------------------------------------------------------------------- #
# 5.2-5.6  The commit bar
# --------------------------------------------------------------------------- #
def _flag(demo, flagged: bool) -> str:
    return next(c for c, v in demo.verdicts.items() if (v["verify"] == "TRUE") is flagged)


@pytest.mark.req("UI-5.2-04", "UI-5.6-01")
def test_an_unflagged_accept_is_one_tap_writes_no_note_and_leaves_the_band_alone(demo):
    from panoscope.agent import memory, tools

    c = _flag(demo, False)
    before = _frozen(demo.dir)
    at = open_app("markers", cluster=c)
    run(at.toggle(key=f"rv_reveal_{c}").set_value(True))
    run(at.button(key=f"rv_accept_{c}").click())
    got = _decisions()[c]
    assert (got["state"], got["label"]) == ("ACCEPTED", demo.verdicts[c]["cell_type"])
    assert memory.read_notes(tools.memory_base_dir()) == []
    assert "decision · accepted" in screen_text(at)
    assert _frozen(demo.dir) == before


@pytest.mark.req("UI-5.2-04")
def test_a_tap_on_a_page_from_before_a_build_signs_nothing(demo):
    """A colleague builds the study again while somebody reads. What they then accept is not what they saw. However often they tap,
    and also when a question of theirs is answered meanwhile, nothing is saved until they have looked at the new results."""
    from panoscope.data.study import Study
    from panoscope.ui import data_access as da
    from tests.test_ui_cache_keys import CHANGED, built_again
    from tests.ui.screen import late, looked

    at = _asked("c1")
    (asked := da.session()._asked).append("What marks c1?")
    assert "Looking at the evidence…" in screen_text(run(at))
    built_again(Study.open(DEMO_ID), 1.5)
    at = run(at.button(key="rv_accept_c1").click())
    assert "Looking at the evidence…" in screen_text(at)                     # it is still being answered
    asked.clear()
    for key in ("rv_accept_c1", "rv_defer_c1"):
        said = screen_text(at := late(at.button(key=key)))
        assert CHANGED in said and "decision · open" in said and not _decisions() and at.button(key=key).disabled
    said = screen_text(run(looked(at).button(key="rv_accept_c1").click()))
    assert "decision · accepted" in said and CHANGED not in said and _decisions()["c1"]["state"] == "ACCEPTED"


def test_what_was_typed_for_an_own_call_stays_when_a_build_ends_while_the_page_is_drawn(demo, monkeypatch):
    """The panel above the decision found the new results and drew the page again before the decision was drawn."""
    from panoscope.data.study import Study
    from panoscope.ui import review
    from tests.test_ui_cache_keys import CHANGED, built_again
    from tests.ui.screen import late, looked

    at = open_app("markers", cluster="c8")
    run(at.toggle(key="rv_calling_c8").set_value(True))
    run(at.text_input(key="rv_free_c8").input("Plasmablasts"))
    run(at.text_input(key="rv_words_c8").input("flow of the same block"))
    run(at.checkbox(key="rv_exclude_c8").check())
    drawn, real = [], review.render_review

    def while_it_is_drawn(cluster):
        if not drawn:
            built_again(Study.open(DEMO_ID), 1.5)
        drawn.append(cluster)
        real(cluster)

    monkeypatch.setattr(review, "render_review", while_it_is_drawn)
    at = run(at)
    assert len(drawn) == 2 and CHANGED in screen_text(at)
    assert (at.text_input(key="rv_free_c8").value, at.text_input(key="rv_words_c8").value) == ("Plasmablasts", "flow of the same block")
    assert at.checkbox(key="rv_exclude_c8").value
    assert not late(at.button(key="rv_save_c8")).exception and not _decisions()
    run(looked(at).button(key="rv_save_c8").click())
    assert _decisions()["c8"]["label"] == "Plasmablasts"


def test_accepting_a_flagged_call_takes_a_second_tap_and_keeps_what_was_checked(demo):
    """The first tap on a flagged call only asks what was checked. The second accepts it, and the answer is kept as a
    validation note, cross-checked against the papers held. A study that is built again in between is looked at first."""
    from panoscope.agent import memory, tools
    from panoscope.data.study import Study
    from tests.test_ui_cache_keys import built_again
    from tests.ui.screen import late, looked

    c = _flag(demo, True)
    before = _frozen(demo.dir)
    at = open_app("markers", cluster=c)
    run(at.toggle(key=f"rv_reveal_{c}").set_value(True))
    run(at.button(key=f"rv_accept_{c}").click())
    assert "This call is flagged for re-checking. What did you check?" in screen_text(at)
    assert c not in _decisions() and memory.read_notes(tools.memory_base_dir()) == []

    run(at.text_input(key=f"rv_words_sure_{c}").input("the tryptase stain on the next section"))
    built_again(Study.open(DEMO_ID), 1.5)
    at = late(run(at).button(key=f"rv_sure_save_{c}"))
    assert c not in _decisions()
    run(looked(at).button(key=f"rv_sure_save_{c}").click())
    got = _decisions()[c]
    assert (got["state"], got["label"]) == ("ACCEPTED", demo.verdicts[c]["cell_type"])
    [note] = memory.read_notes(tools.memory_base_dir())
    assert (note.type, note.scope, note.scope_ref.cluster, note.basis) == ("validation", "cluster", c, "own_validation")
    assert "the tryptase stain on the next section" in note.claim and note.tension.query
    assert _frozen(demo.dir) == before


@pytest.mark.req("UI-5.2-02")
def test_a_decided_cluster_reopens_in_one_tap_and_the_band_is_untouched(demo):
    from panoscope.agent import memory, tools

    c = _flag(demo, False)
    before = _frozen(demo.dir)
    at = open_app("markers", cluster=c)
    run(at.toggle(key=f"rv_reveal_{c}").set_value(True))
    run(at.button(key=f"rv_accept_{c}").click())
    reopen = [b for b in at.button if "reopen" in (b.label or "").lower()]
    assert reopen, "a decided cluster offers no Reopen"
    run(reopen[0].click())
    assert "decision · open" in screen_text(at)
    kinds = [e["kind"] for e in memory.read_decisions(tools.memory_base_dir())]
    assert kinds[-1] == "decision_reopened"
    assert _frozen(demo.dir) == before


@pytest.mark.req("UI-5.3-05")
def test_the_decision_bar_waits_while_a_draft_on_this_cluster_is_open_in_the_conversation(demo):
    """Saving or discarding the draft comes first, so a cluster never gets two decisions at once."""
    from panoscope.ui import data_access as da

    at = open_app("markers", cluster="c1")
    run(at.toggle(key="rv_reveal_c1").set_value(True))
    bar = [("button", "rv_accept_c1"), ("toggle", "rv_calling_c1"), ("button", "rv_defer_c1")]
    assert not any(getattr(at, kind)(key=k).disabled for kind, k in bar)
    da.session().emit(dict(card="decision", cluster="c1", action="override", label="Stromal", basis="our stain", against=[],
                           analysis="marker-analysis"))
    run(at)
    assert all(getattr(at, kind)(key=k).disabled for kind, k in bar)
    assert "Save or discard the draft in the conversation first." in screen_text(at)
    assert not open_app("markers", cluster="c2").button(key="rv_defer_c2").disabled      # only this cluster waits
    run(at.button(key="card1_drop").click())
    assert not any(getattr(at, kind)(key=k).disabled for kind, k in bar)

    # A draft about another analysis of this cluster is another decision. It has no supplied call.
    for action in ("accept", "override"):
        da.session().emit(dict(card="decision", cluster="c1", action=action, label="", basis="", against=[], analysis="gene-set-analysis"))
    seen = screen_text(run(at))
    assert "c1: agree with this result" in seen and "c1: your own reading" in seen and "Your reading" in seen
    assert not any(getattr(at, kind)(key=k).disabled for kind, k in bar)


def test_a_proposal_that_was_switched_off_stays_off(demo):
    at = open_app("markers", cluster="c1")
    run(at.toggle(key="rv_reveal_c1").set_value(True))
    run(at.toggle(key="rv_reveal_c1").set_value(False))
    at.session_state["selected_cluster"] = "c2"
    run(at)
    at.session_state["selected_cluster"] = "c1"
    assert not run(at).toggle(key="rv_reveal_c1").value


# --------------------------------------------------------------------------- #
# 5.1 / 5.7  What the reference may and may not do on the screen
# --------------------------------------------------------------------------- #
@pytest.mark.req("UI-5.3-09")
def test_the_picker_offers_the_intakes_expected_types_beside_the_candidates_never_as_rivals(demo):
    """The biologist told intake to expect plasma cells. The picker offers it beside the
    reference candidates; it never becomes a candidate row, a rival or the band."""
    man = demo.dir / "manifest.json"
    m = json.loads(man.read_text())
    m["background"] = {"expected_cell_types": [{"value": "Plasma_Cells", "provenance": "stated"}]}
    man.write_text(json.dumps(m))
    at = open_app("markers", cluster="c1")
    run(at.toggle(key="rv_reveal_c1").set_value(True))
    run(at.toggle(key="rv_calling_c1").set_value(True))
    options = at.selectbox(key="rv_pick_c1").options
    assert set(demo.types) <= set(options)
    assert "Plasma_Cells" in options
    md = raw_markdown(at)
    cand = md[md.index("reference canonical markers"):md.index("literature, per candidate")]
    assert "Plasma" not in cand
    assert "Plasma" not in "".join(ln for ln in screen_text(at).splitlines()
                                   if "rejected:" in ln or "confidence" in ln)


@pytest.mark.req("ARCH-6.4-02")
def test_what_the_biologist_expected_is_held_against_the_data_and_steers_nobody(demo):
    """Expected cell types are a claim to test: the Summary says what became of each, the Case Lead may speak of
    it, and an agent whose judgement has to be independent is not told."""
    from panoscope.agents import briefs
    from panoscope.pipeline import decisions as D
    from panoscope.ui import data_access as da

    man = demo.dir / "manifest.json"
    man.write_text(json.dumps(json.loads(man.read_text()) | {"background": {"expected_cell_types": [
        {"value": v, "provenance": "stated"} for v in ("Hepatocytes", "Mast cells", "pDC")]}}))
    text = screen_text(open_app("summary"))
    assert "Hepatocytes: no cluster whose call has been looked at is called that. There are no reference markers for it here, " \
           "so this study cannot say whether it is present." in text
    assert "Mast cells: no cluster whose call has been looked at is called that. Of its 6 reference markers, 4 gave a signal here: " \
           "CPA3, CTSG mark c9; KIT marks c4; TPSAB1 marks c3." in text
    assert "pDC: no cluster whose call has been looked at is called that. There are no reference markers for it here, " in text  # not Dendritic's
    s = da.session()
    assert "Hepatocytes" in briefs.turn(s.desk("case_lead"), "What next?")
    for role, brief in (("investigator", briefs.investigation), ("study_auditor", briefs.audit)):
        assert "epatocyte" not in brief(s.desk(role, unit="c9", analysis="marker-analysis")), role
    D.accept("c9", "Mast_Cells", by="tester", at="2026-11-09T00:00:00")
    D.accept("c8", "Dendritic", by="tester", at="2026-11-09T00:00:00")
    text = screen_text(open_app("summary"))
    assert "Mast cells: c9 is called Mast Cells." in text and "pDC: c8 is called Dendritic." in text


@pytest.mark.req("UI-7-01")
def test_what_a_reference_source_could_not_narrow_is_shown(demo):
    """Of a list that was read. One that is not on this computer is named as not read, and there is nothing to narrow."""
    from types import SimpleNamespace

    from panoscope.agent import config as cfg
    from panoscope.reference import view
    from panoscope.ui.review import sources_html

    real = view.for_study(cfg.current_study())
    assert any(s.startswith("panglaodb") for s in real.scope)            # the demo's PanglaoDB is not species-narrowed
    text = screen_text(open_app("markers", cluster="c1"))
    unread = real.graph.unavailable
    assert f"Not on this computer, so not read: {', '.join(unread)}." in text
    assert [s for s in real.scope if s in text] == [s for s in real.scope if not s.startswith(tuple(unread))]
    read = SimpleNamespace(releases=(("panglaodb:kidney", "2020"),), scope=("panglaodb:kidney: species Hs (read as human)",),
                           graph=SimpleNamespace(unavailable=()))
    assert read.scope[0] in sources_html(read)


def test_the_markers_of_a_supplied_call_without_a_list_are_not_said_to_drive_it(demo, monkeypatch):
    """Nothing shows that they are why it has that name, and the report does not say so either."""
    from panoscope.agents.evidence import Book

    monkeypatch.setattr(Book, "listed", lambda self, name: "")
    said = screen_text(_asked("c1"))
    assert "Its strongest markers: ERBB2" in said and "Driven by" not in said


@pytest.mark.req("ARCH-7.3-01")
def test_a_label_with_no_reference_node_never_reads_does_not_exist(demo):
    at = open_app("markers", cluster="c1")
    run(at.toggle(key="rv_calling_c1").set_value(True))
    run(at.text_input(key="rv_free_c1").input("Fooblast"))
    run(at.button(key="rv_save_c1").click())
    card = next(ln for ln in screen_text(at).splitlines() if "Your call" in ln)
    assert "Fooblast" in card and "reference data" in card, card
    assert "does not exist" not in screen_text(at)
    assert "There is no reference marker list for Fooblast here, so the rules cannot judge it: Low." in card and "verify" in card
    assert "No reference marker of this cell type is a marker here" not in screen_text(at)


@pytest.mark.req("UI-5.3-09")
def test_the_candidates_do_not_come_in_the_order_of_the_clusters(demo):
    """The lab's list was written in the order of the clusters. Shown like that, it said which call each cluster has while
    every call was still hidden. Most markers seen here comes first, then the name."""
    for cluster in ("c1", "c5", "c8"):
        at = open_app("markers", cluster=cluster)
        md = raw_markdown(at)
        shown = re.findall(r'<div class="pano-rv-cand"><b>([^<]+)</b> (.*?)</div>', md)
        seen = {name: genes.count("s-observed") for name, genes in shown}
        assert list(seen) == sorted(seen, key=lambda t: (-seen[t], t.casefold())) and len(seen) == len(demo.types), cluster
        run(at.toggle(key=f"rv_calling_{cluster}").set_value(True))
        assert at.selectbox(key=f"rv_pick_{cluster}").options == sorted(demo.types, key=str.casefold)


def test_two_sentences_on_one_page_do_not_contradict_each_other(demo):
    """49 genes were given to no cluster, so not every gene cleared the floor; and the UMAP holds cells that the cell map does not."""
    embedded = pd.read_csv(demo.dir / "viz" / "umap.csv", usecols=["cluster"])["cluster"]
    seen = screen_text(open_app("markers", cluster="c8"))
    assert "TOO LITTLE SIGNAL - 0\nno gene is below what the test needs\n" in seen and "cleared the floor" not in seen
    assert f"{len(embedded):,} embedded cells, {embedded.isna().sum():,} of them in no cluster" in seen and "the same cells" not in seen
    table = demo.dir / "inputs" / "markers_top.csv"
    table.write_text(table.read_text().replace(",c9,", ",NoSig,"))            # no marker names c9, and its cells are still in it
    clear_all_caches()
    assert f" {embedded.isna().sum():,} of them in no cluster" in screen_text(open_app("markers", cluster="c8"))


# --------------------------------------------------------------------------- #
# 5.9  Search lands on a never-measured row
# --------------------------------------------------------------------------- #
def _answer(at) -> str:
    """The newest answer in the conversation, as a reader sees it."""
    return plain(raw_markdown(at).split('<div class="turn a">')[-1].split("\n")[0])


@pytest.mark.req("UI-2.3-04")
def test_a_gene_that_was_never_measured_is_found_by_typing_its_name(demo):
    """Typed into the conversation, which needs no model for this. It gets its state and the reason, and no number."""
    said = _answer(ask(open_app("markers", cluster="c1"), "COL1A1"))
    assert "COL1A1 is not on this panel" in said and "COL1A1@c1 · never measured" in said, said


@pytest.mark.req("UI-2.3-04")
def test_a_gene_set_is_found_by_typing_its_name(demo):
    from panoscope.pipeline import decisions as D

    D.accept("c5", demo.verdicts["c5"]["cell_type"], by="tester", at="2026-11-09T00:00:00")
    at = open_app("pathways", cluster="c5")
    said = _answer(ask(at, "What about HALLMARK_OXIDATIVE_PHOSPHORYLATION?"))
    assert "Oxidative phosphorylation could not be tested in c5" in said and "strongest results" not in said, said
    run(at.text_input(key="ev_find_sets").set_value("oxidative"))
    assert set(evidence_rows(at)) == {"gene_set|set=gene_set:HALLMARK_OXIDATIVE_PHOSPHORYLATION"}
    assert "None of the 10 gene sets that the result lists for c5 goes by “spermatogenesis”" in screen_text(run(at.text_input(key="ev_find_sets").set_value("spermatogenesis")))


@pytest.mark.req("UI-2.3-04", "UI-2.3-02")
def test_the_box_above_the_table_finds_any_gene_and_says_why_it_has_no_number(demo):
    """Also one that the table has no row for, by any name, and without giving a hidden call away."""
    at = open_app("markers", cluster="c8")

    def found(name) -> dict[str, str]:
        rows = evidence_rows(run(at.text_input(key="ev_find_gene").set_value(name)))
        return {k.rsplit(":", 1)[1]: f"{r['text']} | {r['opens']}" for k, r in rows.items()}

    assert "⊘ never measured: not on the panel — | COL1A1 is not on this panel" in found("COL1A1")["COL1A1"]
    left_out = found("CD3D")["CD3D"]
    assert "never measured" not in left_out.split("|")[0] and "⊘ left out of this analysis — | CD3D was left out of this analysis, although the instrument measured it" in left_out
    assert "◐ measured, not a marker here: marks c1" in found("HER2")["ERBB2"]
    assert set(found("cd3")) == {"CD3E", "CD3G"}
    assert "canonical" not in str(evidence_rows(run(at.text_input(key="ev_find_gene").set_value("CLEC4C"))))        # c8 is still hidden
    assert found("zzz") == {} and "No single gene goes by “zzz”" in screen_text(at)


# --------------------------------------------------------------------------- #
# 5.28  A half-read study: degraded spec
# --------------------------------------------------------------------------- #
@pytest.fixture
def half_read(tmp_path, monkeypatch):
    """demo_mini whose method file has columns no registered method recognises."""
    from panoscope.data.study import Study

    root = tmp_path / "half_root"
    study = root / "studies" / "half"
    shutil.copytree(Study.open("demo_mini").dir, study)
    shutil.rmtree(study / "interp")
    p = study / "inputs" / "markers_top.csv"
    lines = p.read_text().splitlines()
    lines[0] = "feature,grp,score_x,r1,r2,r3,anno"
    p.write_text("\n".join(lines) + "\n")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    return (str(root), "half"), lines


@pytest.mark.req("IMPL-4-01")
def test_the_figures_of_the_page_are_the_ones_its_workflow_declares(app_tree, monkeypatch):
    """interface-design §3.2: each figure is declared with the function that builds the record of its conditions, and no
    other one is drawn."""
    from panoscope import workflows
    from panoscope.ui import conditionality as cnd

    from panoscope.pipeline import decisions as D

    drawn = set()
    for name in [n for n in vars(cnd) if n.endswith("_cond")]:
        monkeypatch.setattr(cnd, name, lambda *a, _f=getattr(cnd, name), _n=name, **k: drawn.add(_n) or _f(*a, **k))
    D.accept("c8", "Dendritic", by="tester", at="2026-11-09T00:00:00")
    for page, workflow, chosen in (("markers", "marker-interpretation", {"markers": "TCL1A"}),
                                   ("pathways", "enrichment-interpretation", {"selected_pathways": {"c8": ["HALLMARK_GLYCOLYSIS"]}})):
        drawn.clear()
        open_app(page, cluster="c8", **chosen)
        spec = workflows.get(workflow).uispec()
        assert {p.conditionality_builder for p in (spec.primary_plot, *spec.detail_plots)} == {f"{cnd.__name__}.{n}" for n in drawn}, page


@pytest.mark.req("UI-3.1-01")
@pytest.mark.parametrize("tab", ["markers", "summary"])
def test_a_half_read_study_says_what_is_missing_and_offers_nothing_to_decide(half_read, tab):
    """No plot, no pin, no decision, no report and no conversation about results nobody could read."""
    study, _ = half_read
    at = open_app(tab, study=study)
    text = screen_text(at)
    assert "This study cannot be reviewed or decided yet." in text
    assert "markers_top.csv: it is not a table of jazzPanda markers, because it has no column gene, top_cluster, glm_coef." in text
    assert not at.get("plotly_chart") and not at.get("download_button") and not at.chat_input
    assert not [k for k in widget_keys(at) if k.startswith(("sfsel_", "rv_", "sum_", "cp_"))]


@pytest.mark.req("UI-3.1-01")
def test_a_half_read_study_shows_its_columns_verbatim_with_no_status(half_read):
    """Degraded spec: a provenance-only header, then the file's own columns and values, unrounded."""
    study, lines = half_read
    at = open_app("markers", study=study)
    text, rows = screen_text(at), at.dataframe[0].value
    assert "status not declared for any row, no confidence and no interpretation" in text and "sha256 " in text
    assert [",".join(rows.columns), *(",".join(r) for r in rows.values.tolist())] == lines
