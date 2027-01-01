"""The UI read layer must never serve one study's values under another study.

``agent/data`` was keyed per study (``_per_study``); ``ui/data_access`` was not, so
its ``st.cache_data`` readers keyed the demo's 280-gene panel and the second study's
12-gene panel to the SAME cache entry. Whichever study was opened first won for the
life of the session:

    A: xenium_hbreast_sample1        panel 280   c1 "Tumor"
    B: synthetic_multisample_fixture panel 280   c1 "Tumor"      <- A's values

One session can open one study after another, so this is a measured value from the
wrong study under another study's plot. These tests fail if that ever comes back.

``test_study_plurality.py`` pins the same class of bug one layer down, for the pure
loaders; nothing pinned it for the cached UI readers the pages actually call.

The fixture is the second study in shape only -- a dozen synthetic genes and made-up
labels -- which is all that is needed here: its numbers differ from the demo's, and
that difference is the whole assertion.
"""

from __future__ import annotations

import json
import os

import pytest

from panoscope.agent import config as cfg
from panoscope.agent import data as agent_data
from panoscope.data.study import Study
from panoscope.ui import data_access as da


# Every AppTest here renders a real study and the app writes as it renders, so
# render a per-test copy (conftest ``app_tree``); the committed tree stays read-only.
pytestmark = pytest.mark.usefixtures("app_tree")

DEMO = "xenium_hbreast_sample1"
FIXTURE = "synthetic_multisample_fixture"


@pytest.fixture(scope="module", autouse=True)
def _studies_present() -> None:
    for sid in (DEMO, FIXTURE):
        if not Study.open(sid).exists:
            pytest.skip(f"study {sid!r} is not on disk")


def test_panel_and_markers_are_not_shared_across_studies() -> None:
    """The headline bug: B's panel scope must be B's, and A must still be A's after."""
    with cfg.use_study(DEMO):
        a_panel, a_markers = da.panel_names(), len(da.markers_df())
    with cfg.use_study(FIXTURE):
        b_panel, b_markers = da.panel_names(), len(da.markers_df())
        # ground truth is the uncached loader reading THIS study's files
        assert b_panel == sorted(agent_data.load_panel()["gene"].astype(str))
        assert b_markers == len(agent_data.load_markers())
    assert b_panel != a_panel and b_markers != a_markers
    # and the switch BACK is a cache hit on A's own entry, not B's leftovers
    with cfg.use_study(DEMO):
        assert da.panel_names() == a_panel and len(da.markers_df()) == a_markers


def test_verdict_for_is_not_keyed_on_the_cluster_id_alone() -> None:
    """``verdict_for("c1")`` was keyed on "c1" and nothing else, so the second study's
    c1 came back as the first study's call -- a cell-type label from another tissue."""
    with cfg.use_study(DEMO):
        a = da.verdict_for("c1").cell_type
    with cfg.use_study(FIXTURE):
        b = da.verdict_for("c1").cell_type
    assert a and b and a != b
    with cfg.use_study(DEMO):
        assert da.verdict_for("c1").cell_type == a


@pytest.mark.req("PLAN-P1.4-01")
def test_cache_shim_keys_on_the_study_tree_not_its_id(tmp_path) -> None:
    """The key is the study's DIRECTORY: two stores can hold the same study id under
    different data roots (the pipeline's own copy-to-tmp tests do exactly that), and
    keying on the id alone would merge them."""
    calls: list[str] = []

    @da._cache_data(show_spinner=False)
    def reader() -> str:
        calls.append(cfg.current_study().id)
        return str(cfg.current_study().dir)

    one = Study(id="same_id", data_root=tmp_path / "root_one")
    two = Study(id="same_id", data_root=tmp_path / "root_two")
    with cfg.use_study(one):
        first = reader()
    with cfg.use_study(two):
        second = reader()
    assert first != second
    assert len(calls) == 2  # a real miss on the second store, not a shared hit
    with cfg.use_study(one):
        assert reader() == first and len(calls) == 2  # still cached per store


def test_each_cached_reader_keeps_its_own_cache_namespace() -> None:
    """Streamlit derives a cache namespace from ``__module__``/``__qualname__`` plus the
    function source, so the shim's inner wrapper must carry the wrapped function's
    identity. Without that, every reader in ``data_access`` shares ONE namespace and
    ``panel_df()`` can return ``markers_df()``'s frame -- the same bug, one level worse."""

    @da._cache_data(show_spinner=False)
    def one() -> str:
        return "one"

    @da._cache_data(show_spinner=False)
    def two() -> str:
        return "two"

    assert (one(), two()) == ("one", "two")
    assert one.__name__ == "one" and two.__name__ == "two"


def test_unit_build_is_keyed_on_the_study_tree_not_its_id(tmp_path, monkeypatch) -> None:
    """What is kept of a study was once keyed on the study ID, so two
    stores holding the same id under different data roots shared ONE entry: the second
    tree's rows would render the first tree's builds, and a build is where every row's
    MEASUREMENT STATE comes from -- the difference between "tested and not reported,
    absence IS evidence here" and "below its floor, absence argues nothing". Keyed on
    the tree path, the two stores are two entries."""
    from panoscope.pipeline import records
    from panoscope.ui import evidence_table as et

    seen: list[str] = []

    def _fake_build_all(study):
        seen.append(str(study.dir))
        return {"c1": f"build from {study.dir}"}

    monkeypatch.setattr(records, "build_all", _fake_build_all)
    one = Study(id="same_id", data_root=tmp_path / "root_one")
    two = Study(id="same_id", data_root=tmp_path / "root_two")
    records.kept.cache_clear()
    try:
        with cfg.use_study(one):
            a = et.unit_build("c1")
        with cfg.use_study(two):
            b = et.unit_build("c1")
        assert a and b and a != b
        assert len(seen) == 2  # a real miss on the second store, not a shared hit
        with cfg.use_study(one):
            assert et.unit_build("c1") == a and len(seen) == 2  # still cached per store
    finally:
        records.kept.cache_clear()  # the cache is module-global; leave it as found


def test_the_pages_share_one_reading_of_a_study_and_read_it_again_after_a_build(app_tree, monkeypatch) -> None:
    """The Summary used to read all evidence twice on every draw, and three modules each kept their own: eleven seconds a
    click on a panel of 5,000 genes."""
    from panoscope.pipeline import records, v1_verdicts
    from tests.ui.screen import open_app, run

    read, build_all = [], records.build_all
    monkeypatch.setattr(records, "build_all", lambda s, *a: read.append(s.id) or build_all(s, *a))
    at = open_app("summary")
    for page in ("markers", "summary"):
        at.query_params["page"] = page
        run(at)
    assert v1_verdicts.verdict_for("c1").cluster == "c1" and read == [DEMO]

    manifest = Study.open(DEMO).dir / "manifest.json"
    os.utime(manifest, ns=(1, manifest.stat().st_mtime_ns + 1))
    run(at)
    assert read == [DEMO, DEMO]


CHANGED = "This study’s results have changed since they were shown here."


def built_again(study: Study, glm_coef: float) -> None:
    """TCL1A marks c8 with another number, and the manifest is written last, as a build does."""
    import pandas as pd

    table, manifest = study.inputs / "markers_top.csv", study.dir / "manifest.json"
    t = pd.read_csv(table)
    t.loc[t["gene"] == "TCL1A", "glm_coef"] = glm_coef
    t.to_csv(table, index=False)
    os.utime(manifest, ns=(1, manifest.stat().st_mtime_ns + 1))


def _read_as() -> set[float]:
    """The number that the session, the evidence table, the verdicts and the files give."""
    from panoscope.agents.evidence import Book
    from panoscope.pipeline import v1_verdicts
    from panoscope.ui import evidence_table as et

    study = Study.open(DEMO)
    with cfg.use_study(study):
        return {dict(da.session().book.get("TCL1A@c8").values)["glm_coef"], dict(Book(study).get("TCL1A@c8").values)["glm_coef"],
                next(i.statistic for i in et.unit_build("c8").evidence.items if i.subject.display() == "TCL1A"),
                next(e.glm_coef for e in v1_verdicts.verdict_for("c8").evidence if e.gene == "TCL1A")}


@pytest.mark.parametrize("found_first_by", ["this page", "another window"])
def test_a_build_that_ends_while_a_page_is_drawn_is_read_by_the_next_page(app_tree, monkeypatch, found_first_by) -> None:
    """The session was filed under the new build and filled with what had been read before it. The table then showed one number,
    and a signature stored another. Another window that found the build did the same: it moved this page along half-way. A page
    goes by one build to its last line, then finds that there is a newer one, is drawn again and says so."""
    import threading

    from panoscope.data import study as study_mod
    from tests.ui.screen import looked, open_app, run, screen_text

    study, drawn, verdicts = Study.open(DEMO), [], da.composed_verdicts
    at = open_app("summary")
    [before] = _read_as()
    assert before == pytest.approx(1.878, abs=1e-3) and CHANGED not in screen_text(at)

    def while_it_is_drawn():
        if not drawn:
            session = da.session()
            built_again(study, 1.5)
            assert da.session() is session                          # and not one more, half-way down the page
            if found_first_by == "another window":
                window = threading.Thread(target=study_mod.changed, args=(study,))
                window.start()
                window.join()
                assert study_mod.seen(study) != study.stamp         # what this page goes by has not moved
        drawn.append(1)
        return verdicts()

    monkeypatch.setattr(da, "composed_verdicts", while_it_is_drawn)
    said = screen_text(run(at))
    assert len(drawn) > 1 and _read_as() == {1.5} and CHANGED in said
    assert CHANGED in screen_text(run(at)) and CHANGED not in screen_text(looked(at))      # it stays until they have looked


@pytest.mark.parametrize("module, reader, shown_by", [
    ("panoscope.pipeline.records", "build_all", "panoscope.pipeline.v1_verdicts"), ("panoscope.pipeline.store", "load_verdict", "panoscope.ui.data_access")])
def test_what_one_window_was_still_reading_when_a_build_ended_is_not_kept(app_tree, monkeypatch, module, reader, shown_by) -> None:
    """Another window notices the build and forgets everything. The slow reading ends after that, and must not come back."""
    import importlib
    import threading

    from panoscope.data import study as study_mod

    study, real, ask = Study.open(DEMO), getattr(importlib.import_module(module), reader), importlib.import_module(shown_by).verdict_for
    started, go_on, read = threading.Event(), threading.Event(), []

    def reading(*a):
        got = real(*a)
        read.append(threading.current_thread().name)
        if read[-1] == "slow":
            started.set()
            go_on.wait(60)
        return got

    def first_window():
        with cfg.use_study(study):
            ask("c8")

    monkeypatch.setattr(f"{module}.{reader}", reading)
    study_mod.changed(study)
    window = threading.Thread(target=first_window, name="slow")
    window.start()
    assert started.wait(60)
    built_again(study, 1.5)
    assert study_mod.changed(study)                          # the second window
    go_on.set()
    window.join()
    with cfg.use_study(study):
        ask("c8")
    assert len(read) > 1 and read[0] == "slow" != read[-1]


def test_a_tap_on_the_notice_is_about_the_results_it_spoke_of(app_tree) -> None:
    """The results changed once more before the tap, and nobody has looked at those."""
    from tests.ui.screen import looked, open_app, run, screen_text

    at = open_app("summary")
    for glm_coef in (1.5, 1.4):
        built_again(Study.open(DEMO), glm_coef)
        at = run(at) if glm_coef == 1.5 else looked(at)
        assert CHANGED in screen_text(at)
    assert CHANGED not in screen_text(looked(at))


def test_a_session_of_an_older_build_is_let_go(app_tree) -> None:
    """It holds the genes of the cells that its tests read. For a large slide that is gigabytes, and eight sessions were kept."""
    import gc
    import weakref

    from tests.ui.screen import open_app, run

    at = open_app("markers", cluster="c8")
    with cfg.use_study(Study.open(DEMO)):
        old = weakref.ref(da.session())
    gc.collect()
    assert old() is not None
    built_again(Study.open(DEMO), 1.5)
    run(at)
    gc.collect()
    assert old() is None


def test_a_new_build_is_gone_by_only_when_the_old_one_is_forgotten(app_tree, monkeypatch) -> None:
    """The other way round, a second window could file what is still kept of the old build under the new one."""
    import threading

    from panoscope.data import study as study_mod

    study, went_by = Study.open(DEMO), []
    study_mod.changed(study)
    old = study.stamp

    def forget():
        window = threading.Thread(target=lambda: went_by.append(study_mod.seen(study)))
        window.start()
        window.join()

    monkeypatch.setattr(study_mod, "clear_cache", forget)
    built_again(study, 1.5)
    assert study_mod.changed(study) and went_by == [old] and study_mod.seen(study) == study.stamp != old


def test_text_typed_in_one_study_never_reaches_the_next(app_tree, monkeypatch) -> None:
    """The worst shape in this area, pinned on the REAL switch path.

    The Summary's text boxes once had the same keys in every study. After a switch inside
    one session the box still held study A's words, and they were saved into study B's
    tree as if its biologist had typed them: one study's prose in another study's record.

    So: type in A, open B from the page that opens a study, and read the same cluster
    there. The box holds what a fresh session on B shows, B's tree has no saved text, and
    A's words are still in A's.
    """
    from panoscope.ui import summary
    from tests.journeys.flow import go
    from tests.ui.screen import open_app, run, widget_keys

    a, b = Study.open(FIXTURE), Study.open(DEMO)

    def c1_box(at, study):
        at.session_state["sum_active_section"] = "c1"
        go(at, "summary")
        if "sum_show_c1" in widget_keys(at):        # the text names the call, so the call comes first
            run(at.button(key="sum_show_c1").click())
        with cfg.use_study(study):
            return at.text_area(key=summary._skey("ws_c1"))

    at = open_app("summary", study=(str(app_tree.parent), FIXTURE))
    run(c1_box(at, a).input("Typed in study A."))
    run(go(at, "upload").button(key="ob_analyze").click())
    there = c1_box(at, b).value
    assert "Typed in study A." not in there and there == c1_box(open_app("summary"), b).value
    assert not (b.interp / "summary_edits.json").exists()
    assert json.loads((a.interp / "summary_edits.json").read_text())["edits"] == {"c1": "Typed in study A."}


def test_a_plot_caption_never_carries_another_studys_conditionality() -> None:
    """The same bug one layer up, where it reaches pixels instead of a number.

    ``conditionality._manifest`` and ``._density_index`` were zero-argument
    ``lru_cache(maxsize=1)`` readers: one slot for every study. Draw a figure on the
    demo, switch, and the fixture's plots carried the DEMO's artifact digest and the
    demo's qv floor and control-probe exclusions -- for an artifact the fixture does
    not have and a density index it never produced. ``_panel_scope()`` stayed correct
    per study (12 vs 280), which made it worse rather than better: the caption read as
    internally consistent, so nothing in it invited doubt. CLAUDE.md: a plot with no
    conditionality record refuses to draw -- this one drew with someone else's.

    The order is the one that breaks it (demo first, fixture second) and the switch is
    the real one, with no cache cleared by hand: clearing by hand is precisely what
    production does not do.
    """
    from panoscope.ui import conditionality as cnd

    with cfg.use_study(DEMO):
        demo_sha = cnd._sha("viz/cells.csv")
        demo_excl = cnd._density_exclusions()
        demo_scope = cnd._panel_scope()
    # the demo really does carry both, or the switch below proves nothing
    assert "sha256" in demo_sha and "qv >=" in demo_excl

    with cfg.use_study(FIXTURE):
        assert cnd._panel_scope() != demo_scope
        # ground truth: the fixture's own manifest names no artifacts and its
        # viz/hexbin holds no _index.json, so both fragments must be empty
        assert cnd._sha("viz/cells.csv") == ""
        assert cnd._density_exclusions() == ""
        # and on the records the stages actually build, not just the fragments
        cell_map = cnd.cell_map_cond(
            cluster="c1", n_total=12, n_selected=4, n_bg_drawn=8, n_bg_total=8
        )
        density = cnd.gene_density_cond(gene="SYNG01", hb=None, bin_um=50)
        assert cell_map.provenance == "" and density.exclusions == ""
        assert demo_sha not in "\n".join(cell_map.caption())
        assert demo_excl not in "\n".join(density.caption())

    # and the switch back is the demo's own values, not the fixture's leftovers
    with cfg.use_study(DEMO):
        assert cnd._sha("viz/cells.csv") == demo_sha
        assert cnd._density_exclusions() == demo_excl
