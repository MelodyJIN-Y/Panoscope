"""Every other result on one page: what changed between conditions, which cells sit together, and so on.

An analysis and its methods declare all that is needed to draw it: what a row is about, which number is
the method's own, what could mislead, and what a missing row means. So one page serves them all, and a
new method needs no new screen. Nothing here computes a value.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from textwrap import wrap
from typing import Any

import pandas as pd

from panoscope import results, tests_library
from panoscope.agents.evidence import Book, UnknownEvidence, called, plain
from panoscope.analyses import ANALYSES, SPECS, MethodSpec, Row, compare
from panoscope.analyses.spec import p_of, shape_of, strongest_first
from panoscope.cases import view
from panoscope.cases.bench import said_of_cells
from panoscope.cases.session import STUDY
from panoscope.cases.store import Case
from panoscope.types.measured import MeasuredState
from panoscope.types.subject import SHAPES, EntityKind, Gate
from panoscope.types.uispec import Conditionality
from panoscope.ui import add_result, case_panel, cluster_rail, conversation, spatial_stage, state, surface
from panoscope.ui import data_access as da
from panoscope.ui.case_panel import ANSWER, _head, _row, _shown
from panoscope.ui.conditionality import render_panel
from panoscope.ui.conversation import clean, fact_html, linked
from panoscope.ui.theme import TOKENS

CONTRASTS = tuple(a for a, x in ANALYSES.items() if x.needs_conditions)
OTHERS = tuple(a for a in ANALYSES if a not in (*CONTRASTS, "marker-analysis", "gene-set-analysis"))
WHOLE = "The whole study"
#: The page that shows the result of each analysis.
PAGE = {"marker-analysis": "Markers", "gene-set-analysis": "Pathways", **dict.fromkeys(CONTRASTS, "Contrasts"),
        **dict.fromkeys(OTHERS, "More")}
SHOWN = 40                   # rows of one block; any other is found by its name

#: How a row stands by its own method's measure -> the title of its block, in this order.
BLOCKS = {"few": "not judged: too few donors", "clear": "clear results", "plain": "reported, with no p-value to judge by",
          "unclear": "tested, nothing clear", "unknown": "not testable: the method gave no adjusted p-value"}

_CSS = """<style>
details.res { border-bottom: 1px solid var(--hair2); }
details.res > summary { display: grid; grid-template-columns: minmax(0,5fr) minmax(0,3fr) minmax(0,2fr) minmax(0,2fr); gap: 10px;
  padding: 6px 0; cursor: pointer; list-style: none; font-size: 13px; }
details.res > summary::-webkit-details-marker { display: none; }
details.res > summary:hover { background: var(--hair2); }
details.res > summary:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; border-radius: 4px; }
details.res .n { font-family: var(--mono); font-size: 12px; }
details.res .by { font-family: var(--mono); font-size: 11px; color: var(--muted); text-align: right; }
</style>"""


def held(kinds: tuple[str, ...]) -> list[str]:
    """Which of these questions this study has a result for."""
    return [a for a in da.session().book.analyses if a in kinds]


def nothing_here(page: str) -> str:
    """What is on screen, for the main agent, on a page that has nothing to show."""
    return f"The {page} page. It is empty, because this study holds no result for it yet."


def render(kinds: tuple[str, ...]) -> None:
    """The three panes, for the first of these questions or the one that was picked."""
    import streamlit as st

    mine, picked, about = held(kinds), "", None
    rail, center, chat = st.columns([216, 664, 474], gap="small")
    with rail:
        cluster_rail.render_rail()
    with center:
        st.markdown(surface._CSS + case_panel.CSS + _CSS, unsafe_allow_html=True)
        if missing := [ANALYSES[a].question for a in kinds if a not in mine]:
            st.caption("No result here yet for: " + " ".join(missing))
        if kinds == OTHERS and (strange := results.unknown(da.session().study)):
            st.caption(f"This study also holds a signed result of {' and '.join(strange)}. This install does not know that method, so the "
                       "result is kept unread and nothing here rests on it.")
        if mine:
            picked = mine[0] if len(mine) == 1 else st.selectbox(
                "Question", mine, format_func=lambda a: ANALYSES[a].question, key=f"res_question_{kinds[0]}")
            about = _center(st, picked, state.get_selected_cluster())
        add_result.render()
    with chat:
        conversation.render(picked, about, "" if picked else nothing_here(PAGE[kinds[0]]))


def render_compared(unit: str, analysis: str) -> None:
    """What other methods say about this cluster, beside the study's own result."""
    import streamlit as st

    book = da.session().desk("case_lead", unit=unit, analysis=analysis).book
    if drawn := compared_html(book, analysis, unit):
        st.markdown(surface._CSS + case_panel.CSS + drawn, unsafe_allow_html=True)
        for p in _packages(book, analysis):
            if made := against_space(book, analysis, unit, p):
                render_panel(*made, config={"displayModeBar": False}, key=f"res_space_{p.spec.name}_{unit}")


def _center(st: Any, analysis: str, unit: str) -> str:
    """Draws one result, and returns what it is about: the cluster, or "" for the whole study."""
    s = da.session()
    book = s.desk("case_lead", unit=unit, analysis=analysis).book          # only what may be shown now
    usual = unit if book.row_ids(analysis, unit) else WHOLE                 # many results are about no one cluster
    about = st.segmented_control("Results about", [unit, WHOLE], default=usual, key=f"res_about_{analysis}_{unit}",
                                 label_visibility="collapsed") or usual
    about = "" if about == WHOLE else about
    case = Case.latest(s.study.id, about or STUDY, analysis)
    st.markdown(header_html(book, analysis, about) + checks_html(book, analysis, about, case) + compared_html(book, analysis, about),
                unsafe_allow_html=True)
    name = st.text_input("Find a gene, a cell type or a pair", key=f"res_find_{analysis}")
    names = [x.strip() for x in name.split(",") if x.strip()]
    ids = book.row_ids(analysis, about, names)
    for p in _packages(book, analysis):
        if drawable := places(book, analysis, about, p):
            place = drawable[0] if len(drawable) == 1 else st.selectbox(
                f"Every gene that {p.spec.package} tested in", drawable, format_func=", ".join, key=f"res_place_{p.spec.name}")
            render_panel(*volcano(book, p, place, names), config={"displayModeBar": False}, key=f"res_volcano_{p.spec.name}")
            if made := against_space(book, analysis, about, p, place):
                render_panel(*made, config={"displayModeBar": False}, key=f"res_space_{p.spec.name}")
    if about and analysis in CONTRASTS:
        _donors(st, s, book, analysis, about, ids, names)
    st.markdown(table_html(book, analysis, about, ids, names), unsafe_allow_html=True)
    if analysis == "marker-analysis":
        st.caption("No cell type is proposed or signed from this result. " + (
            "This study came with its own results, and one added later is kept beside them. To have cell types called from these "
            "markers, load the raw folder together with this result."
            if any(p.spec.package == "jazzPanda" for p in _packages(book, analysis)) else
            "The rules for a call and its confidence read jazzPanda's markers, and this study has none."))
    if about or analysis != "marker-analysis":                              # a cell type is always one cluster's
        case_panel.render(about or STUDY, analysis)
    return about


# ------------------------------------------------------------------ what was asked, and of whom
def header_html(book: Book, analysis: str, about: str) -> str:
    return (f'<div class="pano-idline">{clean(about or WHOLE.lower())}</div>'
            f'<div class="pano-verdict"><h1>{clean(ANALYSES[analysis].question)}</h1></div>'
            + "".join(f'<div class="pano-sf-census">{clean(design(p))}</div>' for p in _packages(book, analysis))
            + (f'<div class="pano-sf-scope">{clean(view.rests_on(book))}</div>' if ANALYSES[analysis].depends_on else "")
            + "".join(f'<div class="pano-sf-scope">{linked(x)}</div>' for x in book.limits(analysis)))


def design(p: results.Package) -> str:
    """What was compared, and in how many donors. The donor is the replicate, so donors are counted, never cells."""
    said, g = p.info.get("contrast") or "", p.groups
    said = " against ".join(said) if isinstance(said, list) else said
    name = p.spec.package + (f", {said}" if said else "")
    if "donor" not in g:
        return f"{name}: how many donors it rests on is not recorded."
    per = g[g["condition"] != ""].groupby("condition")["donor"].nunique() if "condition" in g else {}
    return f"{name}: " + (", ".join(f"{_n(k, 'donor')} {c}" for c, k in per.items()) if len(per) else
                          f"{_n(g['donor'].nunique(), 'donor')}, {_n(g['sample'].nunique(), 'sample')}") + "."


def _n(k: int, word: str) -> str:
    return f"{k} {word}{'' if k == 1 else 's'}"


def _packages(book: Book, analysis: str) -> list[results.Package]:
    return [p for p in book.packages if p.spec.analysis == analysis]


def _by_gene(spec: MethodSpec) -> bool:
    """Is each row about genes that must have been measured? Then a gene without a row needs a reason."""
    return any(r.kind is EntityKind.GENE and r.gate is Gate.REQUIRED for r in SHAPES[shape_of(spec)].roles)


# ------------------------------------------------------------------------- what could mislead
def _without(book: Book) -> str:
    """What the page says of the genes that have no value here. Some of them the instrument read, and the results leave out."""
    return f"never measured, or {surface.LEFT_OUT}" if book.left_out else "never measured"


def _unseen(book: Book, analysis: str, about: str) -> str:
    """The reference markers of the cell types listed here that have no value in this study."""
    named = {e.id for fid in book.row_ids(analysis, about) for e in book.rows[fid][1].subject.entities() if e.kind is EntityKind.CELL_TYPE}
    listed = set(map(book.listed, named))
    found = {plain(t): [g for g in genes if g.upper() not in book.panel] for t, genes in book.reference.items() if t in listed}
    return "; ".join(f"{', '.join(genes)} ({t})" for t, genes in found.items() if genes)


def checks_html(book: Book, analysis: str, about: str, case: Case | None) -> str:
    """The doubts this kind of result is always open to, and where each one stands."""
    out = [_head("what could mislead")]
    for p in _packages(book, analysis):
        if _by_gene(p.spec):
            why = results.not_tested(p)
            out.append(_row("panel", f"{clean(p.spec.package)} tested {sum(not w for w in why.values())} of the {len(book.panel)} "
                                     "genes on this panel. It says nothing about any other gene."))
    if any(_by_gene(p.spec) for p in _packages(book, analysis)) and (unseen := _unseen(book, analysis, about)):
        out.append(_row(_without(book), f"Reference markers of these cell types that this analysis does not cover: {clean(unseen)}. "
                                          "Whether they changed cannot be told from this study."))
    for r in ANALYSES[analysis].rivals:
        done = [e for e in case.of("test") if e.data["test"] == r.test] if case and r.test else []
        for e in done:
            word, cls = ANSWER[e.data["result"]["outcome"]]
            out.append(_row(word, f'{clean(r.text)}<br><span class="cp-sub">{_shown(view.found(e, book, case))}</span>', cls))
        if not done:
            tag, more = ("not tested", tests_library.get(r.test).CARD.question) if r.test else \
                ("for papers", "Only papers can answer this, not the data.") if r.literature else \
                ("no test", "Nothing here can settle it. It depends on how the samples were taken and processed.")
            out.append(_row(tag, f'{clean(r.text)}<br><span class="cp-sub">{clean(more)}</span>'))
    return "".join(out)


# ------------------------------------------------------------------- where several methods stand
def compared_html(book: Book, analysis: str, about: str) -> str:
    """What each method says about the same thing, conflicts first. Nothing at all when there is one method."""
    if len(book.methods(analysis)) < 2:
        return ""
    try:
        found = compare.comparisons(book, analysis, about)
    except UnknownEvidence:
        return ""                                         # nothing was reported about it, and the table says why
    n, alike, rows = Counter(c.outcome for c in found), defaultdict(list), []
    for c in found:                                       # a conflict is a line of its own; the others share one for each reason
        alike[c.outcome, c.why, c.about if c.outcome == compare.CONFLICT else ""].append(c)
    for (outcome, why, about_one), same in list(alike.items())[:SHOWN]:
        each = [f'<details><summary>{clean(c.about)}</summary><ul>{"".join(_reading(r, book) for r in c.readings)}</ul></details>' for c in same[:SHOWN]]
        each += [f"{len(same) - SHOWN} more. Ask about one by name in the conversation."] * (len(same) > SHOWN)
        name = about_one or f"{len(same)}: {', '.join(c.about for c in same[:3])}{' …' if len(same) > 3 else ''}"
        rows.append(_row(outcome, f'<details><summary>{clean(name)} <span class="cp-sub">{clean(why)}</span></summary><div class="why">'
                         f'{"".join(each)}</div></details>', "yes" if about_one else ""))
    more = [f'<div class="cp-empty">{len(alike) - SHOWN} more. Ask about one by name in the conversation.</div>'] * (len(alike) > SHOWN)
    return "".join([_head("what each method says: " + ", ".join(f"{n[o]} {o}" for o in compare.OUTCOMES if n[o])),
                    '<div class="cp-empty">The methods read the same cells, so where they agree it is not extra proof.</div>', *rows, *more])


def _reading(r: compare.Reading, book: Book) -> str:
    return (f"<li>{clean(r.package)}: {clean(r.says or 'cannot speak to it, because ' + r.stopped)}"
            f"<ul>{''.join(fact_html(i, book) for i in r.evidence[:compare.ROWS])}</ul></li>")


# --------------------------------------------------------------------------------- the results
def standing(spec: MethodSpec, r: Row) -> str:
    """Which block a row belongs in, by its own method's measure."""
    if not (spec.adjusted_p or spec.p_value or spec.clear_above is not None):
        return "plain"
    return {True: "clear", False: "unclear", None: "unknown"}[compare.clear(spec, r)]


def places(book: Book, analysis: str, about: str, p: results.Package) -> list[tuple[str, ...]]:
    """Each cell type and comparison that gets a plot. Two on one plot would lie on each other with nothing to tell them apart."""
    if not (p.spec.signed and p.spec.adjusted_p and shape_of(p.spec) == "gene_in_type"):
        return []
    rows = [book.rows[fid] for fid in book.row_ids(analysis, about)]
    n = Counter(_place(r) for spec, r in rows if spec is p.spec and r.adjusted_p is not None)
    return sorted(k for k, genes in n.items() if genes > 1)


def _place(r: Row) -> tuple[str, ...]:
    return tuple(e.id for role, e in r.subject.parts if role != "g")


def volcano(book: Book, p: results.Package, place: tuple[str, ...], names: list[str]) -> tuple[Any, Conditionality]:
    """Effect against adjusted p for every gene tested there, and beside them the genes that these axes cannot hold.

    The genes somebody looked for are named; without any, the strongest one on each side."""
    spec = p.spec
    mine = sorted(((fid, r) for fid, (s, r) in book.rows.items() if s is spec and _place(r) == place), key=lambda x: strongest_first(spec, x[1]))
    drawn = [(fid, r) for fid, r in mine if r.adjusted_p is not None]
    top = min((r.adjusted_p for _, r in drawn if r.adjusted_p > 0), default=1.0) / 10             # where a p of exactly 0 is drawn
    named = {fid for fid, r in drawn if _gene(r).upper() in {x.upper() for x in names}} or {
        next((fid for fid, r in drawn if r.direction == way and compare.clear(spec, r)), "") for way in ("down", "up")}
    fig = _plot(book, spec, [(fid, r, r.statistic, r.adjusted_p or top, r.direction == "down") for fid, r in drawn], named,
                dict(title=f"{spec.statistic}: lower on the left, higher on the right"),
                dict(title="adjusted p, log scale", type="log", autorange="reversed", exponentformat="power", zeroline=False),
                {"tested, with no adjusted p": [_gene(r) for _, r in mine if r.adjusted_p is None],
                 "measured, with no result": sorted(g for g, why in results.not_tested(p).items() if why)})
    fig.add_hline(y=compare.CLEAR_P, line=dict(color=TOKENS["muted"], width=1.5, dash="6px,4px"))
    zero = ", with a p of 0 at the top edge" if any(r.adjusted_p == 0 for _, r in drawn) else ""
    return fig, Conditionality(
        drawn=f"{len(drawn)} genes tested by {spec.package} in {', '.join(place)}",
        denominator=f"{len(drawn)} of the {len(book.panel)} genes on the panel, not of the whole transcriptome",
        transform=f"{spec.statistic} against adjusted p on a log scale{zero}",
        not_this="a gene without a point has no result, which is not the same as no change")


def against_space(book: Book, analysis: str, unit: str, p: results.Package, place: tuple[str, ...] = ()) -> tuple[Any, Conditionality] | None:
    """A method's effect against jazzPanda's coefficient, for the genes that have both in this cluster (ARCH 13.6). A gene
    with a strong effect and no coefficient here is what a spatial method exists to show, so those are listed beside it."""
    spec = p.spec
    if unit not in book.builds or not (spec.signed and _by_gene(spec)) or results.too_few(p):
        return None
    rows = sorted(((fid, r) for fid in book.row_ids(analysis, unit) for s, r in [book.rows[fid]] if s is spec and _place(r) == place),
                  key=lambda x: strongest_first(spec, x[1]))
    here = {i.subject.display().upper(): i.statistic for i in book.builds[unit].evidence.items if i.measured.carries_number}
    both = [(fid, r) for fid, r in rows if _gene(r).upper() in here]
    if len(both) < 2:
        return None
    only = [_gene(r) for _, r in rows if _gene(r).upper() not in here]
    said = {_gene(r).upper() for _, r in rows}
    elsewhere = [g for g in only if book.gene(g, unit).state == MeasuredState.TESTED_ABSENT.value]
    strongest = sorted(both, key=lambda x: here[_gene(x[1]).upper()], reverse=True)
    fig = _plot(book, spec, [(fid, r, here[_gene(r).upper()], r.statistic, n >= len(both) // 2) for n, (fid, r) in enumerate(strongest)],
                {fid for fid, _ in (*both[:4], *strongest[:4])},
                dict(title=f"glm_coef from jazzPanda: how strongly it marks {unit}"), dict(title=f"{spec.statistic} from {spec.package}"),
                {f"with a result from {spec.package}, and no marker of {unit} for jazzPanda": elsewhere,
                 "given to no cluster by jazzPanda": [g for g in only if g not in elsewhere],
                 f"markers of {unit} with no result from {spec.package}": sorted(book.symbol(g) or g for g in here if g not in said)})
    return fig, Conditionality(
        drawn=f"{len(both)} genes with a number from both jazzPanda and {spec.package} in {' '.join([unit, *place])}",
        denominator=f"{len(both)} of the {len(book.panel)} genes on the panel, not of the whole transcriptome",
        transform="both numbers as the methods gave them, on their own scales",
        not_this="the two read the same cells and measure different things, so a gene high on both is not proven twice")


def _donors(st: Any, s: Any, book: Book, analysis: str, unit: str, ids: tuple[str, ...], names: list[str]) -> None:
    """The change donor by donor, then the gene on the tissue of each condition. About the gene somebody looked for, also
    one that a method dropped before testing, and else about the strongest result."""
    mine = [p for p in _packages(book, analysis) if not results.too_few(p)]
    if not mine or not book.row_ids(analysis, unit):
        return
    gene = ""
    if by_gene := any(_by_gene(p.spec) for p in mine):
        gene = next((g for g in map(book.symbol, names) if g.upper() in book.panel), "") or (_gene(book.rows[ids[0]][1]) if ids else "")
    st.markdown(_head(f"donor by donor: {gene or 'how many cells'}"), unsafe_allow_html=True)
    each = s.bench.each_donor(analysis, unit, gene)
    if each.empty or (by_gene and not gene):
        st.markdown('<div class="cp-empty">Not drawn, because ' + (
            "this study does not say which donor and which condition each cell came from." if each.empty else
            "nothing of that name was measured here.") + "</div>", unsafe_allow_html=True)
        return
    render_panel(*donors(each, unit, gene, said_of_cells(book.study)), config={"displayModeBar": False}, key=f"res_donors_{analysis}")
    if gene:
        g = mine[0].groups
        spatial_stage.render_arms(gene, g[g["condition"] != ""].groupby("condition")["sample"].unique().to_dict())


def donors(each: pd.DataFrame, unit: str, gene: str, read: str = "") -> tuple[Any, Conditionality]:
    """A point for each donor, with the conditions apart: one donor that carries a change shows at once. Under it the share
    of the donor's cells that are in this cluster, because a change in that can look like a change in the gene. ``read``: what
    to say when the genes were not read in every cell."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    level, grey = gene and "level" in each and each["level"].notna().any(), dict(color=TOKENS["muted"])
    fig = make_subplots(rows=1 + bool(level), cols=1, shared_xaxes=True, vertical_spacing=0.06)
    x = [each["condition"], each["sample"]]
    if level:
        fig.add_trace(go.Scatter(x=x, y=each["level"], mode="markers", marker=dict(size=10, color=TOKENS["accent"]), cliponaxis=False,
                                 hoverinfo="text", hovertext=[f"{d.sample}: {gene} {d.level:.3g} per cell of {unit}" for d in each.itertuples()]), 1, 1)
        fig.update_yaxes(title="mean per cell", row=1, col=1)
    fig.add_trace(go.Bar(x=x, y=each["share"], width=0.5, marker=dict(color=TOKENS["faint"]), hoverinfo="text", text=each["cells"],
                         texttemplate="%{text:,}", hovertext=[f"{d.sample}: {d.cells:,} of its {d.of:,} cells are in {unit}" for d in each.itertuples()]),
                  1 + bool(level), 1)
    fig.update_yaxes(title=f"cells in {unit}", tickformat=".1~%", row=1 + bool(level), col=1)
    fig.update_layout(height=340 if level else 200, margin=dict(l=64, r=12, t=8, b=44), showlegend=False, paper_bgcolor=TOKENS["paper"],
                      plot_bgcolor=TOKENS["paper"], font=dict(family=TOKENS["sans"].replace('"', ""), size=11, color=TOKENS["muted"]),
                      uniformtext=dict(minsize=9, mode="hide"))
    fig.update_xaxes(tickfont=grey, dividercolor=TOKENS["hair"]).update_yaxes(title_font=grey, tickfont=grey, gridcolor=TOKENS["hair2"], rangemode="tozero")
    return fig, Conditionality(
        drawn=(f"the mean level of {gene} in the {unit} cells of each of {len(each)} donors, over " if level else "") +
              f"the share of each donor's cells that are in {unit}",
        denominator=f"{each['cells'].sum():,} cells of {unit} among {each['of'].sum():,}" + (
            f"; a level is the mean over those whose genes the approved tests read. {read}".rstrip(". ") if level else ""),
        transform="counted by Panoscope from the study's own cells" + (", with the log undone before the mean" if level else ""),
        not_this="not the numbers that a method tested, which has its own way to make donors comparable")


def _plot(book: Book, spec: MethodSpec, points: list[tuple[str, Row, float, float, bool]], named: set[str], xaxis: dict, yaxis: dict,
          silent: dict[str, list[str]]) -> Any:
    """One point for each row, and in the margin the genes that the axes cannot hold. The last field of a point says
    whether its name goes to its right, so that no edge cuts it."""
    import plotly.graph_objects as go

    grey = dict(color=TOKENS["muted"])
    fig = go.Figure(layout=dict(
        height=360, margin=dict(l=210, r=12, t=34, b=44), hovermode="closest", hoverdistance=24, paper_bgcolor=TOKENS["paper"],
        plot_bgcolor=TOKENS["paper"], font=dict(family=TOKENS["sans"].replace('"', ""), size=11, color=TOKENS["muted"]),
        showlegend=True, legend=dict(orientation="h", x=0, y=1.02, yanchor="bottom"),
        xaxis=dict(gridcolor=TOKENS["hair2"], zerolinecolor=TOKENS["hair"], **xaxis),
        yaxis=dict(gridcolor=TOKENS["hair2"], zerolinecolor=TOKENS["hair"]) | yaxis))
    fig.update_xaxes(title_font=grey, tickfont=grey).update_yaxes(title_font=grey, tickfont=grey)
    for clear, title, look in ((False, "nothing clear", dict(color=TOKENS["paper"], line=dict(color=TOKENS["faint"], width=1.5))),
                               (True, f"clear: adjusted p below {compare.CLEAR_P:g}", dict(color=TOKENS["accent"], line=dict(color=TOKENS["paper"], width=1)))):
        part = [pt for pt in points if bool(compare.clear(spec, pt[1])) is clear]
        fig.add_trace(go.Scatter(
            x=[x for _, _, x, _, _ in part], y=[y for _, _, _, y, _ in part], name=title, mode="markers+text", marker=dict(size=8, **look),
            text=[_gene(r) if fid in named else "" for fid, r, *_ in part],
            textposition=["middle right" if right else "middle left" for *_, right in part],
            textfont=dict(color=TOKENS["ink"]), hovertext=[book.row(fid).text for fid, *_ in part], hoverinfo="text"))
    beside = [(f"{len(g)} {what}", ", ".join(g[:4]) + (" …" if len(g) > 4 else "")) for what, g in silent.items() if g]
    beside.append((_without(book), f"every gene that is not on the panel of {len(book.panel)}"))
    fold = lambda text: "<br>".join(wrap(text, 22))                                                # noqa: E731 - the margin holds 22 letters
    fig.add_annotation(xref="paper", yref="paper", x=0, xshift=-204, y=1, xanchor="left", yanchor="top", align="left", showarrow=False,
                       text="<br><br>".join(["Not on these axes:", *(f"<b>{fold(what)}</b><br>{fold(who)}" for what, who in beside)]),
                       font=dict(size=10, color=TOKENS["ink"]))
    return fig


def _gene(r: Row) -> str:
    return r.subject.all("g")[0].id


def table_html(book: Book, analysis: str, about: str, ids: tuple[str, ...], names: list[str]) -> str:
    """Strongest first inside each block. What was never tested is listed too, with the reason."""
    if not ids:
        return "".join(f'<div class="cp-empty">{clean(x)}</div>' for x in why_none(book, analysis, about, names))
    blocks = defaultdict(list)
    for fid in ids:
        blocks[standing(*book.rows[fid]) if _judged(book, fid) else "few"].append(fid)
    out = []
    for kind, title in BLOCKS.items():
        if got := blocks[kind]:
            out += [_head(f"{title}: {len(got)}"), *(_result(book, fid) for fid in got[:SHOWN])]
            out += [f'<div class="cp-empty">{len(got) - SHOWN} more. Type a name above to find one.</div>'] * (len(got) > SHOWN)
    return "".join(out) + ("" if names else _silent_html(book, analysis))


def _judged(book: Book, fid: str) -> bool:
    """Did the study have enough donors for this result to be judged? If not, no number of it is shown."""
    return book.row(fid).state == MeasuredState.OBSERVED.value


def _result(book: Book, fid: str) -> str:
    spec, r = book.rows[fid]
    up, down = compare.ways(spec)
    way = {"up": f"▲ {up}", "down": f"▼ {down}"}.get(r.direction, "")
    p, number = p_of(spec, r), f"{clean(spec.statistic)} {r.statistic:.3g} {clean(way)}"
    if not _judged(book, fid):
        p, number = None, ""
    about = called(spec, r) + (f" in {r.unit}" if r.unit else "")
    return (f'<details class="res" data-claim="{clean(fid)}"><summary><span>{clean(about)}</span>'
            f'<span class="n">{number}</span>'
            f'<span class="n">{"" if p is None else f"p {p:.2g}"}</span><span class="by">{clean(spec.package)}</span></summary>'
            f'<div class="why"><ul>{fact_html(fid, book)}</ul></div></details>')


def _silent_html(book: Book, analysis: str) -> str:
    """The genes without a row, by reason. A missing row is not a finding."""
    out = []
    for p in _packages(book, analysis):
        if not _by_gene(p.spec):
            continue
        by = defaultdict(list)
        for gene, why in results.not_tested(p).items():
            if why:
                by[why].append(gene)
        out += [_head(f"measured, with no result from {p.spec.package}: {sum(map(len, by.values()))}")] if by else []
        out += [_row(str(len(genes)), f'<details><summary>{clean(why)}</summary><div class="why">{clean(", ".join(sorted(genes)))}</div></details>')
                for why, genes in sorted(by.items())]
        out += [_head(_without(book)), '<div class="cp-empty">Every gene that is not on this panel of '
                f'{len(book.panel)}. Its absence says nothing. Type its name above to check.</div>']
    return "".join(dict.fromkeys(out))


def why_none(book: Book, analysis: str, about: str, names: list[str]) -> list[str]:
    """Why nothing is listed. A missing row is never a finding."""
    if about in book.hidden:
        return [f"{about} has not been called yet. These results are listed by cell type, so they cannot be matched to it before that."]
    if not names:
        return [f"No method reported anything about {about}."] + [
            f"{SPECS[m].package}: a missing row is {SPECS[m].missing_row_means}." for m in book.methods(analysis)]
    out = []
    for name in names:
        gene = book.symbol(name)
        out += compare.silence(book, analysis, gene) if gene else [f"Nothing in this study is called “{name}”."]
    return out
