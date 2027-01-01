"""What interface-design §1-§5 asks of the pages, read from the pages themselves (AppTest) and never
from the plots a workflow declares.

The pages are rendered once per module by whichever test asks first, inside that test's own tree, and
kept as plain strings; nothing later depends on the environment.
"""
from __future__ import annotations

import json
import re

import pytest

from tests.conftest import DEMO_ID
from tests.ui.screen import evidence_rows, figure_values, open_app, raw_markdown, run, screen_text, widget_keys

_SCREENS: dict[str, dict] = {}


#: A mark drawn beside a number, not only the number.
_DRAWN = re.compile(r'class="pano-sf-bar"[^>]*><b style="width:calc\(')


def _figures(at) -> str:
    return " ".join(c.proto.spec for c in at.get("plotly_chart"))


def _hovers(at) -> str:
    """What the captions of the figures say under the pointer: the full record of each."""
    return " ".join(re.findall(r'class="plegend" title="([^"]*)"', raw_markdown(at)))


def _capture(at) -> dict:
    rows = evidence_rows(at)
    return {"text": screen_text(at), "keys": widget_keys(at), "asks": [c.key for c in at.chat_input],
            "rows": len(rows), "html": [r["html"] for r in rows.values()], "figures": _figures(at),
            "charts": [c.key for c in at.get("plotly_chart")]}


@pytest.fixture
def screens(app_tree) -> dict[str, dict]:
    """markers c1 and pathways c1 (c1 accepted), the Summary, and the page of other results."""
    if not _SCREENS:
        from panoscope.pipeline import decisions as D
        from panoscope.ui import data_access as da

        D.accept("c1", da.verdict_for("c1").cell_type, by="tester", at="2026-11-09T00:00:00")
        _SCREENS["markers"] = _capture(open_app("markers", cluster="c1"))
        _SCREENS["pathways"] = _capture(open_app("pathways", cluster="c1"))
        _SCREENS["summary"] = _capture(open_app("summary"))
        _SCREENS["more"] = _capture(open_app("more", cluster="c1"))
        _SCREENS["contrasts"] = _capture(open_app("contrasts", cluster="c1"))              # the demo holds no such result
        _SCREENS["closed pathways"] = _capture(open_app("pathways", cluster="c2"))         # c2 has no call yet
        _SCREENS["manifest"] = json.loads((app_tree / DEMO_ID / "manifest.json").read_text())
    return _SCREENS


# --------------------------------------------------------------------------- #
# §2.1 R1  One shell, three fillings
# --------------------------------------------------------------------------- #
@pytest.mark.req("UI-2.1-01")
def test_markers_and_pathways_share_one_shell_rail_stage_and_argument_pane(screens) -> None:
    """Both workflows fill the same three regions: the unit rail (one button per
    cluster in the manifest), the evidence stage (rows), and the argument pane. The
    argument pane is the study's one conversation, so every page has the same ask box."""
    rail = {f"rail_{c}" for c in screens["manifest"]["clusters"]}
    assert len(rail) == 9
    for page in ("markers", "pathways"):
        s = screens[page]
        assert rail <= s["keys"], (page, sorted(rail - s["keys"]))
        assert s["rows"] > 0, page
    assert "Call this cluster first" in screens["closed pathways"]["text"]
    assert "No contrasts result for this study." in screens["contrasts"]["text"]
    for page in ("markers", "pathways", "summary", "more", "contrasts", "closed pathways"):
        assert screens[page]["asks"] == ["ask"], page


@pytest.mark.req("UI-5.3-06")
def test_a_cluster_opened_from_the_summary_has_the_same_decision_bar_over_one_record(app_tree) -> None:
    """What is decided there is decided on the cluster's own page."""
    bar = {"rv_accept_c9", "rv_calling_c9", "rv_defer_c9"}
    at = open_app("summary", sum_active_section="c9")
    assert bar <= widget_keys(at) and bar <= widget_keys(open_app("markers", cluster="c9"))
    run(at.button(key="rv_defer_c9").click())
    for page in (at, open_app("markers", cluster="c9")):
        assert "rv_reopen_c9" in widget_keys(page) and not bar & widget_keys(page)


# --------------------------------------------------------------------------- #
# Screen gaps
# --------------------------------------------------------------------------- #
@pytest.mark.req("UI-2.5-02")
def test_the_page_says_what_set_the_band_and_every_step_that_moved_it(app_tree) -> None:
    """The edges, what the band of c9 rests on, the two steps that moved it, and what each of the type's markers did.
    None of it before the call is asked for."""
    from panoscope.ui import data_access as da

    at = open_app("markers", cluster="c9")
    steps = ("Set by its strongest reference marker, glm_coef 1.9500 on CPA3: Medium.",
             "One step down, because that marker follows another cluster more closely: Low.",
             "Kept at Medium or above, because one of its few markers is a reference marker: Medium.",
             "Of 6 reference markers for Mast Cells, this panel holds 4; markers of c9: CPA3, CTSG; measured but not "
             "markers of c9: KIT, TPSAB1; never measured: MS4A2, TPSB2.")
    assert not any(s in screen_text(at) for s in steps)
    text, v = screen_text(run(at.toggle(key="rv_reveal_c9").set_value(True))), da.verdict_for("c9")
    assert "Medium: glm_coef >= 1" in text and len(v.demotions) == 2 and " ".join(steps) in text, text


@pytest.mark.req("UI-1.3-02")
def test_the_page_names_the_results_it_is_drawn_from(screens) -> None:
    """By the code that a report made from them prints (tests/ui/test_summary.py), on every page of evidence."""
    from panoscope.ui import data_access as da

    for page in ("markers", "pathways"):
        assert f"Drawn from evidence {da.session().book.fingerprint[:12]}." in screens[page]["text"]


@pytest.mark.req("UI-2.5-03")
def test_a_marker_row_draws_where_it_stands_between_the_band_edges(screens) -> None:
    """Beside the specificity pair, which is two numbers. A row without a number has no bar."""
    from panoscope.methods.jazzpanda import BAND_EDGES

    rows = screens["markers"]["html"]
    assert rows and all(bool(_DRAWN.search(h)) == ("s-observed" in h) for h in rows)
    edges = sorted(edge for _, edge in BAND_EDGES if edge)
    top = next(h for h in rows if _DRAWN.search(h))
    assert re.findall(r"left:calc\(([\d.]+) / ([\d.]+) ", top) == [(f"{e:g}", f"{edges[-1]:g}") for e in edges[:-1]]


@pytest.mark.req("UI-2.5-05")
def test_the_known_markers_of_the_call_and_of_its_alternative_are_drawn_in_every_cluster(app_tree) -> None:
    """c3 is called Macrophages, and CD4 points at T cells. Both lists stand by cluster, once the call was asked for: they
    name it. CSF1R was never measured and CD3D was left out: each keeps a hatched place that says so. A dot is what the build counted."""
    from panoscope.ui import data_access as da

    at = open_app("markers", cluster="c3")
    assert "pano_known_c3" not in figure_values(at) and "CSF1R" not in _figures(at)
    dots, places = figure_values(run(at.toggle(key="rv_reveal_c3").set_value(True)))["pano_known_c3"]
    assert list(dict.fromkeys(places["y"][0])) == ["Macrophages", "T Cells"]
    hatched = {name: said for name, said in zip(places["y"][1], places["text"]) if said}
    assert hatched == {"\u2298 CSF1R": "not on the panel", "\u2298 CD3D": "left out of this analysis"} and places["marker"]["pattern"]["shape"] == "/"
    assert not set(hatched) & set(dots["y"][1])
    assert "\u25cf CD4" in dots["y"][1] and "\u25d0 IL7R" in dots["y"][1]            # a marker of c3, and measured but not one
    drawn = {(name[2:], c): tuple(v[:2]) for name, c, v in zip(dots["y"][1], dots["x"], dots["customdata"])}
    built = da.dotplot_stats(("CD4",)).set_index("cluster")
    assert len(drawn) == 12 * 9 and drawn["CD4", "c3"] == pytest.approx((built.pct["c3"], built["mean"]["c3"]))


@pytest.mark.req("UI-2.5-05", "ARCH-9.5-04")
def test_a_known_marker_that_was_given_to_no_cluster_has_its_dots(app_tree, monkeypatch) -> None:
    """A hatch says that no measurement exists, and more than half of the cells of c7 hold PPARG. No reference marker of the
    breast study is such a gene, so PPARG is added to the list here."""
    from panoscope.ui import review

    states = review.gene_states
    monkeypatch.setattr(review, "gene_states", lambda built, genes: states(built, (*genes, "PPARG")))
    at = run(open_app("markers", cluster="c7", markers="PPARG").toggle(key="rv_reveal_c7").set_value(True))
    figures = figure_values(at)
    dots, places = figures["pano_known_c7"]
    share = {c: v[0] for name, c, v in zip(dots["y"][1], dots["x"], dots["customdata"]) if name == "\u2298 PPARG"}
    assert len(share) == 9 and max(share, key=share.get) == "c7" and share["c7"] > 50
    assert dict(zip(places["y"][1], places["text"]))["\u2298 PPARG"] == ""
    assert "\u2298 with dots: measured, given to no cluster" in screen_text(at)
    assert 'title="measured, given to no cluster" data-claim="gene|g=gene:PPARG"' in raw_markdown(at)       # in the list for each type
    assert any(k.startswith("pano_density_gene_PPARG") for k in figures)              # chosen in the table, its own map is drawn too


@pytest.mark.req("UI-2.8-04")
def test_the_map_and_the_umap_name_their_two_layers(app_tree) -> None:
    """A click on a name hides that layer. The other must stay where it was, so two unseen points hold the corners."""
    at = open_app("markers", cluster="c8")
    figures = figure_values(at)
    named = {c.key: json.loads(c.proto.spec)["layout"]["showlegend"] for c in at.get("plotly_chart")}
    for key in ("pano_cellmap_c8", "pano_umap_clusters_c8"):
        corners, others, here = figures[key]
        assert named[key] and (others["name"], here["name"]) == ("other clusters", "c8")
        for axis in ("x", "y"):
            drawn = [*others[axis], *here[axis]]
            assert corners[axis] == pytest.approx([min(drawn), max(drawn)])


@pytest.mark.req("UI-2.6-02")
def test_pathways_draw_k_of_n_as_a_bar(screens) -> None:
    rows = screens["pathways"]["html"]
    assert rows and all(_DRAWN.search(h) for h in rows)


@pytest.mark.req("UI-2.6-03")
def test_a_pathways_figure_shows_the_set_that_could_not_be_tested(screens) -> None:
    """The testability plane is the one plot on which a set below the gate has a place. Its score stays withheld."""
    untestable = "Fatty acid metabolism"                       # 2 of its 158 genes are on the panel
    assert untestable in screens["pathways"]["text"]
    figures = screens["pathways"]["figures"]
    assert "No number: Fatty acid metabolism (2 of 158 genes)" in figures and '"type":"bar"' not in figures
    assert "Androgen response: z 9.46, 6 of 100 genes" in figures and "5.06" not in figures


@pytest.mark.req("UI-2.6-04")
def test_one_page_shows_every_gene_set_that_recurs_across_clusters(app_tree) -> None:
    """Twelve sets recur, and Pathways shows each in every cluster. A cluster without a call stays out of it."""
    from panoscope.agents.evidence import pretty_set
    from panoscope.pipeline import decisions as D
    from panoscope.ui import data_access as da

    for i in range(1, 10):
        D.accept(f"c{i}", da.verdict_for(f"c{i}").cell_type, by="tester", at="2026-11-09T00:00:00")
    sets = [pretty_set(t.gene_set).lower() for t in da.pathway_themes().recurring]
    pages = [at for at in (open_app("pathways", cluster="c1"), open_app("summary"))
             if all(s in (screen_text(at) + _figures(at)).lower() for s in sets)]
    kinds = {t.get("type") for at in pages for traces in figure_values(at).values() for t in traces}
    assert len(sets) == 12 and pages and "heatmap" not in kinds, kinds               # a ramp makes "untestable" look like a low score
    row = next(x for x in raw_markdown(pages[0]).split("<tr>") if "Glycolysis" in x)
    assert row.count("<b>") == 4 and row.count("<td") == 10 and "&#9676;" in row, row          # c3, c4, c5 and c8
    da.session().reopen("c3")
    text = screen_text(open_app("pathways", cluster="c1"))
    assert "Left out until they have a call: c3." in text and "UV response down" in text


@pytest.mark.req("UI-2.8-02")
def test_the_density_panels_can_share_one_scale(app_tree) -> None:
    """Each has its own until somebody asks for one, and the caption says which it is."""
    at = open_app("markers", cluster="c1", markers="ERBB2,LUM")

    def tops() -> set[float]:
        return {traces[0]["zmax"] for key, traces in figure_values(at).items() if key.startswith("pano_density_gene_")}

    own = tops()
    assert len(own) == 2 and "panels are NOT comparable" in _hovers(at) and "shared scale" not in _hovers(at)
    run(at.toggle(key="density_one_scale").set_value(True))
    assert tops() == {max(own)} and "shared scale" in _hovers(at)


def test_small_print_can_be_read_on_every_background_it_stands_on() -> None:
    """4.5 to 1, the usual minimum for small text (WCAG 2.2, 1.4.3). The labels that say "never measured" are the smallest."""
    from panoscope.ui.theme import TOKENS as T

    def light(colour: str) -> float:
        parts = [int(colour[i:i + 2], 16) / 255 for i in (1, 3, 5)]
        r, g, b = (x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in parts)
        return 0.2126 * r + 0.7152 * g + 0.0722 * b

    def contrast(text: str, ground: str) -> float:
        low, high = sorted((light(text), light(ground)))
        return (high + 0.05) / (low + 0.05)

    pairs = {"ink": ("bg", "paper", "hair2", "c_mh", "c_m"), "muted": ("bg", "paper", "hair2", "offpanel_bg"), "faint": ("bg", "paper"),
             "accent": ("bg", "paper", "accent_soft"), "absent": ("bg", "paper", "hair2", "absent_bg"), "support": ("paper",),
             "paper": ("c_vh", "c_h"), "c_l_ink": ("c_l",)}
    pale = {f"{text} on {ground}": round(contrast(T[text], T[ground]), 2) for text, grounds in pairs.items() for ground in grounds
            if contrast(T[text], T[ground]) < 4.5}
    assert not pale, pale
