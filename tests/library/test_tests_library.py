"""The approved tests on small planted data: each outcome, determinism, and the panel-absence rule."""

from __future__ import annotations

import json
import re
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from evals.test_library.cases import GENERATORS, UNITS
from panoscope import tests_library as T
from panoscope.tests_library._spatial import nearest, pairs, shuffler
from panoscope.tests_library.base import CannotRun, Outcome, Rates, TestContext

EMPTY = TestContext(UNITS)
BARE = {                                                     # valid requests on a study with no tables
    "panel_capability": {"gene": "A0"}, "neighbour_bleed": {"gene": "A0", "unit": "c1"},
    "mixture": {"unit": "c1", "other": "c2"}, "rival_markers": {"unit": "c1", "rival": "Beta"},
    "same_cell": {"genes": "A0,A1"}, "replicate_agreement": {"unit": "c1", "gene": "A0"},
    "few_genes_drive_it": {"unit": "c1", "genes": "A0,A1"}, "set_overlap": {"gene_set": "S", "unit": "c1"},
    "replicate_driven": {"unit": "c1", "gene": "A0"}, "composition_shift": {"gene": "A0", "unit": "c1"},
    "shared_total": {"unit": "c1"}, "chance_adjacency": {"unit": "c1", "other": "c2"},
    "within_reach": {"source": "c1", "target": "c2"}, "label_sensitivity": {"unit": "c1"},
    "pattern_within_type": {"gene": "A0"}, "domain_or_cell_type": {"domain": "D1"},
}


def case(name, planted, level=0, seed=5):
    return GENERATORS[name](np.random.default_rng([seed, planted]), planted, level)


def quoted(summary):
    """Numbers in the text that are not part of a name such as c8 or S1."""
    return [float(x) for x in re.findall(r"(?<![\w.])-?\d+(?:\.\d+)?(?![\w]|\.\d)", summary)]


@pytest.mark.req("ARCH-9.7.3-01", "ARCH-9.6-01")
@pytest.mark.parametrize("name", list(T.TESTS))
@pytest.mark.parametrize("planted", [True, False])
def test_each_outcome_is_reached_and_repeatable(name, planted):
    ctx, params = case(name, planted, level=int(name == "same_cell"))      # its easy genes are in nearly every cell
    r = T.run(name, ctx, **params)
    assert r.outcome is (Outcome.SUPPORTS if planted else Outcome.ARGUES_AGAINST), r.summary
    assert r == T.run(name, ctx, **params)
    assert (r.test, r.version) == (name, T.get(name).CARD.version)
    assert not re.search(r"\b(certainly|definitely|correct|wrong|confident)\b", r.summary)
    ends_of_a_scale = {0.0, 1.0}
    have = {v for _, v in r.numbers} | ends_of_a_scale
    assert [x for x in quoted(r.summary) if x not in have] == [], r.summary


@pytest.mark.req("ARCH-9.6-01")
@pytest.mark.parametrize("name", list(T.TESTS))
def test_no_tables_means_cannot_tell_and_says_what_is_missing(name):
    ctx = replace(EMPTY, doubtful=frozenset({"c2"})) if name == "label_sensitivity" else EMPTY
    r = T.run(name, ctx, **BARE[name])
    assert r.outcome is Outcome.CANNOT_TELL and all(r.missing)


@pytest.mark.parametrize("name", [n for n, p in BARE.items() if {"unit", "source"} & set(p)])
def test_unknown_unit_is_refused(name):
    key = "unit" if "unit" in BARE[name] else "source"
    with pytest.raises(CannotRun):
        T.run(name, EMPTY, **BARE[name] | {key: "c99"})


def test_unknown_region_and_gene_set_are_refused():
    ctx, _ = case("domain_or_cell_type", True)
    with pytest.raises(CannotRun):
        T.run("domain_or_cell_type", ctx, domain="nowhere")
    ctx, _ = case("set_overlap", True)
    with pytest.raises(CannotRun):
        T.run("set_overlap", ctx, gene_set="nowhere", unit="c1")


@pytest.mark.parametrize("name", ["neighbour_bleed", "pattern_within_type"])
def test_a_gene_that_was_never_measured_settles_nothing(name):
    ctx, params = case(name, True)
    r = T.run(name, ctx, **params | {"gene": "NOTONPANEL"})
    assert r.outcome is Outcome.CANNOT_TELL and "not on the panel" in r.summary


@pytest.mark.parametrize("name,params", [
    ("same_cell", {"genes": "A0,A1,A2,A3"}), ("few_genes_drive_it", {"unit": "c1", "genes": "A0,A1,A2,A3,A4,A5"})])
def test_unmeasured_genes_change_nothing_but_the_count_asked(name, params):
    ctx, _ = case("neighbour_bleed", False)
    a = T.run(name, ctx, **params)
    b = T.run(name, ctx, **params | {"genes": params["genes"] + ",NOPE1,NOPE2"})
    listed = {"genes_asked", "genes_listed"}
    assert a.outcome is b.outcome
    assert [x for x in a.numbers if x[0] not in listed] == [x for x in b.numbers if x[0] not in listed]


def test_a_rivals_unmeasured_markers_are_not_counted_against_it():
    ctx, params = case("rival_markers", False)
    off = {"B0", "B1", "B2", "B3", "B4"}
    state, detail = ctx.state, ctx.detail
    blind = replace(ctx, state=lambda g, u: "never_measured" if g in off else state(g, u),
                    detail=lambda g: "off_panel" if g in off else detail(g))
    assert T.run("rival_markers", ctx, **params).outcome is Outcome.ARGUES_AGAINST
    r = T.run("rival_markers", blind, **params)
    assert r.outcome is Outcome.CANNOT_TELL and dict(r.numbers)["rival_usable"] == 1


@pytest.mark.parametrize("name", list(T.TESTS))
@pytest.mark.parametrize("planted", [True, False])
def test_no_result_names_or_leans_on_a_supplied_label(name, planted):
    """A label may be hidden from whoever reads the result, so it must not show, nor change the answer."""
    ctx, params = case(name, planted)
    a, b = (T.run(name, replace(ctx, labels=dict(zip(UNITS, x))), **params) for x in ("VWXYZ", "ZYXWV"))
    assert a == b and not re.search(r"\b[V-Z]\b", f"{a.subject} {a.summary} {a.missing}")


def test_a_cell_type_does_not_stand_in_for_its_cluster():
    ctx, _ = case("mixture", False)
    for name, asked in (("mixture", {"unit": "Alpha"}), ("mixture", {"unit": "c1", "other": "Beta"}),
                        ("rival_markers", {"unit": "c1", "rival": "c2"}), ("panel_capability", {"unit": "c1"})):
        with pytest.raises(CannotRun):
            T.run(name, ctx, **asked)


def moved(ctx, source, target, share):
    """The same tissue with some of one cluster's measured cells filed under another."""
    cells = ctx.cells.copy()
    seen = cells["cell_id"].isin(ctx.expression["cell_id"])
    k = int((seen & (cells["cluster"] == target)).sum() * share / (1 - share))
    cells.loc[cells.index[seen & (cells["cluster"] == source)][:k], "cluster"] = target
    return replace(ctx, cells=cells)


def test_mixture_answers_about_the_cluster_it_was_asked_about():
    ctx, _ = case("mixture", False)
    two = replace(ctx, cells=ctx.cells.assign(cluster=ctx.cells["cluster"].replace("c4", "c5")))
    r = T.run("mixture", two, unit="c5", other="c3")          # c5 holds two types; neither is c3
    assert r.outcome is Outcome.ARGUES_AGAINST and "Apart from that, c5 splits into two groups" in r.summary
    r = T.run("mixture", moved(ctx, "c3", "c1", 0.15), unit="c1", other="c3")
    assert r.outcome is Outcome.SUPPORTS and "splits" not in r.summary


def test_mixture_asked_about_a_cluster_alone_tries_every_other_cluster():
    ctx, _ = case("mixture", False)
    r = T.run("mixture", moved(ctx, "c3", "c1", 0.10), unit="c1")
    assert r.outcome is Outcome.SUPPORTS and "c3 cells" in r.summary
    r = T.run("mixture", ctx, unit="c1")
    assert r.outcome is Outcome.ARGUES_AGAINST and dict(r.numbers)["clusters_compared"] == 4
    twin = ctx.cells.copy()                                  # c1's own type again, under another name
    twin.loc[twin.index[twin["cluster"] == "c1"][::2], "cluster"] = "c2"
    r = T.run("mixture", replace(ctx, cells=twin[ctx.cells["cluster"] != "c2"]), unit="c1")
    assert r.outcome is Outcome.CANNOT_TELL and "c2" in r.missing[0]


def test_a_rival_must_fit_as_well_as_the_best_other_type():
    ctx, _ = case("rival_markers", False)
    assert T.run("rival_markers", ctx, unit="c1", rival="Alpha").outcome is Outcome.SUPPORTS     # c1's own type
    r = T.run("rival_markers", ctx, unit="c1", rival="beta")
    assert r.outcome is Outcome.ARGUES_AGAINST and "for Alpha, which fits best of the other types" in r.summary
    only = replace(ctx, canonical={"Alpha": ctx.canonical["Alpha"]})
    assert T.run("rival_markers", only, unit="c1", rival="Alpha").outcome is Outcome.CANNOT_TELL     # none to compare


def beside(gene, sources, far_level, near_level, n=400, source_level=50.0, cells_near=200):
    """c1 cells: some 8 um from a source cell, the rest far from all. ``near_level`` and ``far_level`` are the
    mean amounts of the gene in them. Every kind of source sits on its own line."""
    rng, rows, amount = np.random.default_rng(3), [], []
    for j, u in enumerate(sources):
        for i in range(n):
            rows.append((u, 100.0 * i, 2000.0 * j))
            amount.append(source_level)
        for i in range(cells_near):
            rows.append(("c1", 100.0 * i + 8, 2000.0 * j))
            amount.append(near_level[u])
    for i in range(1000):
        rows.append(("c1", 100.0 * i, -3000.0))
        amount.append(far_level)
    cells = pd.DataFrame(rows, columns=["cluster", "x", "y"]).assign(cell_id=range(len(rows)))
    e = pd.DataFrame({"cell_id": cells["cell_id"], gene: np.log1p(rng.poisson(amount))})
    return TestContext(UNITS, cells=cells, expression=e)


def test_a_fall_in_amount_is_bleed_too_when_nearly_every_cell_has_the_gene():
    r = T.run("neighbour_bleed", beside("G", ["c2"], 4.0, {"c2": 8.0}), gene="G", unit="c1")
    n = dict(r.numbers)
    assert n["near_pct"] > 95 and n["far_pct"] > 95 and r.outcome is Outcome.CANNOT_TELL and n["amount_kept_pct"] < 60
    r = T.run("neighbour_bleed", beside("G", ["c2"], 8.0, {"c2": 8.0}), gene="G", unit="c1")
    assert r.outcome is Outcome.ARGUES_AGAINST and "bleed from c2 does not explain it" in r.summary


def test_bleed_is_traced_to_every_cluster_with_more_of_the_gene():
    ctx = beside("G", ["c2", "c3"], 1.0, {"c2": 1.0, "c3": 9.0}, source_level=50.0)
    e = ctx.expression.copy()
    e.loc[(ctx.cells["cluster"] == "c2").to_numpy(), "G"] = np.log1p(200.0)         # c2 has most of it, and lends none
    r = T.run("neighbour_bleed", replace(ctx, expression=e), gene="G", unit="c1")
    assert r.outcome is Outcome.SUPPORTS and "away from c3" in r.summary and dict(r.numbers)["sources_tried"] == 2
    r = T.run("neighbour_bleed", replace(ctx, expression=e), gene="G", unit="c1", other="c2")
    assert r.outcome is not Outcome.SUPPORTS


def test_amounts_that_were_never_logged_do_not_clear_bleed():
    """Undoing a log that was never taken overflows. No cluster then has "more" of the gene, and bleed looked ruled out."""
    ctx, params = case("neighbour_bleed", True)
    assert T.run("neighbour_bleed", ctx, **params).outcome is Outcome.SUPPORTS
    e = ctx.expression.set_index("cell_id")
    r = T.run("neighbour_bleed", replace(ctx, expression=(2 * np.expm1(e)).reset_index()), **params)
    assert r.outcome is Outcome.CANNOT_TELL and "nan" not in r.summary
    # A gene with no value in one unrelated cluster says nothing about the scale of the others.
    gap = e.assign(**{params["gene"]: e[params["gene"]].where(ctx.cells.set_index("cell_id")["cluster"] != "c5")})
    assert T.run("neighbour_bleed", replace(ctx, expression=gap.reset_index()), **params).outcome is Outcome.SUPPORTS


@pytest.mark.parametrize("touching", [30, 60])
def test_real_bleed_seen_in_few_touching_cells_is_not_cleared(touching):
    cleared = 0
    for seed in range(60):
        ctx = beside("G", ["c2"], 0.0, {"c2": 0.0}, cells_near=touching)
        rng, near = np.random.default_rng(seed), ctx.cells["x"].mod(100).eq(8).to_numpy()
        far = (ctx.cells["cluster"].eq("c1")).to_numpy() & ~near
        e = ctx.expression.copy()
        e.loc[near, "G"], e.loc[far, "G"] = 1.0 * (rng.random(near.sum()) < 0.12), 1.0 * (rng.random(far.sum()) < 0.035)
        cleared += T.run("neighbour_bleed", replace(ctx, expression=e), gene="G", unit="c1").outcome == "argues_against"
    assert cleared <= 1


def test_a_source_that_is_nowhere_near_explains_nothing():
    r = T.run("neighbour_bleed", beside("G", ["c2"], 5.0, {"c2": 5.0}, cells_near=20), gene="G", unit="c1")
    assert r.outcome is Outcome.ARGUES_AGAINST and "within 40 um of a c2 cell" in r.summary


def test_adjacency_is_not_judged_where_every_other_cell_is_of_the_second_type():
    """The first type is held still. With only the second around it a shuffle changes nothing, not even in a checkerboard."""
    row, col = np.indices((40, 40)).reshape(2, -1)
    board = np.where(col >= 25, "c3", np.where((row + col) % 2, "c2", "c1"))

    def ask(cluster):
        cells = pd.DataFrame({"cell_id": range(1600), "cluster": cluster, "x": 12.0 * col, "y": 12.0 * row})
        return T.run("chance_adjacency", TestContext(UNITS, cells=cells), unit="c1", other="c2")
    r = ask(board)
    assert r.outcome is Outcome.CANNOT_TELL and "Nearly all the other cells there are c2" in r.summary
    # More of the first type elsewhere, among other cells, does not make a shuffle of the checkerboard possible.
    assert ask(np.where((col >= 30) & (row % 3 == 0), "c1", board)).outcome is Outcome.CANNOT_TELL
    # The same rows with other cells between them can be judged.
    assert ask(np.where(row % 4 == 0, board, "c3")).outcome is Outcome.ARGUES_AGAINST


def test_genes_in_nearly_every_cell_cannot_show_that_they_go_together():
    rng, linked = np.random.default_rng(1), np.random.default_rng(1).random(2000) < 0.93
    e = pd.DataFrame({"cell_id": range(2000), "A": 1.0 * linked, "B": 1.0 * linked,
                      **{f"H{i}": 1.0 * (rng.random(2000) < 0.5) for i in range(12)}})
    cells = pd.DataFrame({"cell_id": range(2000), "cluster": "c1", "x": 0.0, "y": 0.0})
    r = T.run("same_cell", TestContext(UNITS, cells=cells, expression=e), genes="A,B")
    assert r.outcome is Outcome.CANNOT_TELL and dict(r.numbers)["most_possible"] < 1.1


def test_mixture_finds_a_group_that_has_no_cluster_of_its_own():
    ctx, _ = case("mixture", False)
    cells = ctx.cells.copy()
    cells.loc[cells["cluster"] == "c4", "cluster"] = "c5"    # two whole types under one name
    r = T.run("mixture", replace(ctx, cells=cells), unit="c5")
    assert r.outcome is Outcome.SUPPORTS and "splits into two groups" in r.summary


def test_two_samples_of_a_condition_are_not_enough_to_blame_one():
    t = pd.DataFrame({"sample": list("abcd"), "condition": ["r", "r", "t", "t"], "unit": "c1", "gene": "G",
                      "value": [1.0, 1.1, 1.0, 9.0]})
    r = T.run("replicate_driven", TestContext(UNITS, by_sample=t), unit="c1", gene="G")
    assert r.outcome is Outcome.CANNOT_TELL and "samples" in r.missing[0]


def test_label_sensitivity_on_a_pair_and_on_a_gene():
    ctx, params = case("chance_adjacency", False)
    pair = {k: params[k] for k in ("unit", "other")}
    assert T.run("label_sensitivity", ctx, **pair).outcome is Outcome.ARGUES_AGAINST          # nothing in doubt
    r = T.run("label_sensitivity", replace(ctx, doubtful=frozenset({"c1"})), **pair)
    assert r.outcome is Outcome.SUPPORTS
    r = T.run("label_sensitivity", replace(ctx, doubtful=frozenset({"c3"})), **pair)
    assert dict(r.numbers)["relabellings_tried"] == 2                                          # c3 as either one
    # c2 falls while c1 rises and holds most cells, so calling c2 the same type reverses the change.
    rows = [(s, c, u, n, v) for s, c, up in (("a", "r", 0), ("b", "r", 0), ("d", "t", 1), ("e", "t", 1))
            for u, n, v in (("c1", 100, 1.0 + up), ("c2", 900, 5.0 - up))]
    t = pd.DataFrame(rows, columns=["sample", "condition", "unit", "n_cells", "value"]).assign(gene="G")
    r = T.run("label_sensitivity", TestContext(UNITS, by_sample=t, abundance=t, doubtful=frozenset({"c2"})),
              unit="c1", gene="G", condition="t")
    assert r.outcome is Outcome.SUPPORTS and "reverse" in r.summary


def test_cells_of_two_samples_are_never_neighbours():
    cells = pd.DataFrame({"cell_id": range(80), "sample": ["a"] * 40 + ["b"] * 40,
                          "cluster": ["c1"] * 40 + ["c2"] * 40, "x": 1.0, "y": 1.0})
    ask = {"source": "c1", "target": "c2"}
    assert T.run("within_reach", TestContext(UNITS, cells=cells), **ask).outcome is Outcome.SUPPORTS
    same = TestContext(UNITS, cells=cells.drop(columns="sample"))
    assert T.run("within_reach", same, **ask).outcome is Outcome.ARGUES_AGAINST


def test_grid_search_matches_brute_force_and_shuffles_stay_in_their_group():
    rng = np.random.default_rng(0)
    q, r = rng.uniform(-50, 50, (60, 2)), rng.uniform(-50, 50, (90, 2))
    d = np.sqrt(((q[:, None] - r[None]) ** 2).sum(2))
    i, j, _ = pairs(q, r, 12.0)
    assert set(zip(i, j)) == set(zip(*np.nonzero(d <= 12.0))) and len(i) == (d <= 12.0).sum()
    want = np.where(d.min(1) <= 12.0, d.min(1), np.inf)
    assert np.allclose(nearest(q, r, 12.0), want)
    g = rng.integers(0, 5, 200)
    p = shuffler(g, rng)()
    assert sorted(p) == list(range(200)) and (g[p] == g).all() and (p != np.arange(200)).any()


def test_cards_carry_exactly_the_measured_rates():
    path = Path(__file__).parents[2] / "evals/test_library/results.json"
    res = json.loads(path.read_text(encoding="utf-8"))
    assert set(res["tests"]) == set(T.TESTS)
    for name, r in res["tests"].items():
        want = Rates(*(r[k] for k in ("planted", "clean", "caught", "false_alarms", "unable")),
                     source=f"evals/test_library, seed {res['seed']}")
        assert T.get(name).CARD.rates == want, name
