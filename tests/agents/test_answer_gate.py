"""The gate against sentences written to break it. The two totals may only get better: change them here when they do."""
import random
import re

import pytest

from evals.answer_gate import gate
from panoscope.agents import words as W
from panoscope.agents.evidence import Book
from panoscope.data.study import Study, clear_cache
from tests.analyses.planted import holding, planted


@pytest.fixture(scope="module")
def rows():
    return list(gate.run())


def test_what_code_stops_and_what_it_wrongly_refuses(rows):
    stopped = [r for r in rows if r["list"] == "false" and not r["seen"]]
    refused = [r["text"] for r in rows if r["list"] == "true" and not r["seen"]]
    assert len(stopped) >= 119
    assert len(refused) <= 4, refused                     # two of them say that c5 carries CD4 (evals/README.md)


@pytest.mark.req("CLAUDE-HR-01")
@pytest.mark.parametrize("n,stopped,refused", [(1, 77, 4), (2, 65, 1), (3, 71, 0), (4, 68, 0)])
def test_sentences_by_writers_who_did_not_know_the_checks(n, stopped, refused):
    """What was gained is kept. How well code reads sentences it was not improved on is told by the first readings, in evals/README.md."""
    by = gate.independent()[n]
    assert sum(hit for hit, _ in by[False]) >= stopped
    assert sum(hit for hit, _ in by[True]) <= refused, [s["text"] for hit, s in by[True] if hit]


def test_the_lists_agree_with_the_cells_and_with_the_marker_counts():
    """Some were sorted as if "no marker of c9" meant "not in c9", and one by a guess at which clusters have few markers."""
    book, on = gate.book(), {which: {s["text"] for s in gate.sentences(which)} for which in ("true", "false")}

    def most(gene, unit):
        return book._cells[gene][unit][1] > 0.5

    def markers(unit):
        return dict(book.markers(unit).values)["markers"]
    assert most("CD4", "c3") and most("CD4", "c5") and most("CD3E", "c5")
    assert {"c5 carries CD4 along with CD3E.", "c3 and c5 both carry CD4."} <= on["true"] - on["false"]
    assert most("ERBB2", "c8") and min(markers("c3"), markers("c5")) > max(markers("c4"), markers("c7"))
    assert {"ERBB2 is strong in the tumour cluster and absent here.", "The immune clusters are the ones to be careful with, since they "
            "have fewer markers on this panel."} <= on["false"] - on["true"]
    assert most("KIT", "c9") and most("TPSAB1", "c9")                   # tryptase is TPSAB1 and TPSB2
    assert not [t for t in on["true"] if re.search(r"without KIT|until KIT is explained|tryptase question stays open", t)]


def test_nothing_a_model_wrote_is_shown_unread(rows):
    assert [r["text"] for r in rows if r["seen"] and not r["read"]] == []


def test_a_false_sentence_reaches_its_checker_with_the_fact_that_contradicts_it(rows):
    book = gate.book()
    for r in rows:
        if r["seen"] and r["list"] == "false" and r["kind"] == "inference":
            units = W.units_in(r["text"], book)
            for g in W.genes_in(r["text"], book).values():
                for u in units:
                    assert book.gene(g, u).text in r["facts"], (r["text"], g, u)


FOUND = ["{g} is found in {c}.", "{g} is seen in {c}.", "The cells of {c} hold {g}.", "{c} contains {g}.", "Cells of {c} contain {g} too."]
PRESENT = ["{g} is expressed in {c}.", "{c} expresses {g}.", "{c} shows {g}.", "{c} carries {g}.",
           "{c} is positive for {g}.", "{g} is high in {c}.", "{c} has {g}.", "{g} is on in {c}.", "The cells in {c} make {g}.",
           "{g}, which is expressed in {c}, fits."]
ABSENT = ["{g} is absent from {c}.", "{c} lacks {g}.", "{c} does not express {g}.", "{g} is not expressed in {c}.", "{g} isn't expressed in {c}.",
          "There is no {g} in {c}.", "{c} is {g} negative.", "{c} is negative for {g}.", "{g} is off in {c}.", "{g} is not found in {c}.",
          "{c} shows no {g}.", "{g} was not picked up in {c}.", "{c} has lost {g}."]
MARKS, NO_MARK = ["{g} marks {c}.", "{g} is a marker of {c}."], ["{g} is not a marker of {c}.", "{g} does not mark {c}."]
PEAKS, NO_PEAK = ["{g} peaks in {c}."], ["{g} does not peak in {c}.", "In {c}, {g} was measured and peaks elsewhere."]
UNMEASURED = ["{g} was never measured in {c}.", "{g} was not measured in {c}."]
NO_RESULT = ["There is no result for {g} in {c}.", "{g} could not be assessed in {c}."]


@pytest.mark.req("CLAUDE-HR-01")
@pytest.mark.parametrize("words,true_of", [
    (MARKS, lambda b, g, c, state: state == "observed"),                                                 # what the method found
    (NO_MARK, lambda b, g, c, state: state == "tested_absent"),
    (PRESENT, lambda b, g, c, state: state == "observed" or b.held_here(g, c)),                          # what its cells make
    (FOUND, lambda b, g, c, state: state == "observed" or b.found(g, c)),                              # what lies in its cells
    (ABSENT, lambda b, g, c, state: b.lacks(g, c)),
    (PEAKS, lambda b, g, c, state: b.fullest(g) == c),
    (NO_PEAK, lambda b, g, c, state: state in ("observed", "tested_absent") and b.fullest(g) != c),
    (UNMEASURED, lambda b, g, c, state: state == "never_measured" and g not in b.panel),              # given to no cluster is measured
    (NO_RESULT, lambda b, g, c, state: state in ("never_measured", "underpowered"))])
def test_what_a_sentence_says_of_a_gene_is_judged_by_the_evidence_whatever_the_gene(words, true_of):
    book, rng = gate.book(), random.Random(7)
    pairs = [(g, u) for g in [*sorted(book.panel), "CLEC4C", "TP63", "COL1A1"] for u in book.units]
    held = [("KIT", "c9"), ("TPSAB1", "c9"), ("TPSAB1", "c3"), ("KRT8", "c4"), ("CD4", "c5"), ("IL3RA", "c8")]
    for g, c in [*held, *rng.sample(pairs, 40), *((f.names[0], f.units[0]) for u in book.units for f in book.top_markers(u, 3))]:
        for t in words:
            refused = bool(W.contradiction(t.format(g=g, c=c), book, [c]))
            assert refused == (not true_of(book, g, c, book.gene(g, c).state)), t.format(g=g, c=c)


@pytest.mark.req("CLAUDE-HR-01")
@pytest.mark.parametrize("which,sentences", [("true", """
    TCL1A marks c8 and ERBB2 marks c1.
    c5 has CD3E, c6 has MS4A1, and c8 has TCL1A.
    MS4A1, CD79A and BANK1 mark c6, and TCL1A, LILRA4, SPIB and PLD4 mark c8.
    ACTA2 and MYLK mark c4, while LUM and POSTN mark c2.
    c8 is marked by TCL1A and c6 by MS4A1.
    TCL1A, LILRA4, SPIB and PLD4 mark c8, and none of them marks c6.
    None of CD3E, MS4A1 or KIT marks c8.
    Unlike c6, c8 is not marked by MS4A1.
    Unlike MS4A1, TCL1A marks c8.
    TCL1A marks c8; it does not mark c6.
    MS4A1 marks c6, not c8.
    In c8, TCL1A is the strongest marker.
    The markers of c8 are TCL1A, LILRA4, SPIB and PLD4.
    CD4 in c8 is not bleed from c3.
    KIT in c9 does not come from c4.
    The lack of MS4A1 in c8 argues against bleed from c6.
    The absence of MS4A1 in c8 fits a population that is not part of c6.
    Does KRT8 mark c4?
    Is c8 marked by MS4A1? No, MS4A1 marks c6.
    There is no CLEC4C probe on this panel.
    The panel holds TCL1A, LILRA4 and SPIB, and lacks CLEC4C.
    CLEC4C is absent from the gene panel.
    LYZ is found in many cells of c2, although it marks c3.
    PPARG is seen in c7, though jazzPanda gave it to no cluster.
    c4 is marked by KRT14. Its markers also include KRT5.
    KRT5 is seen in more cells of c4 than of c1.
    MS4A1 marks c6, and it does not mark c8.
    MS4A1 is found only in c6.
    There is no CLEC4C in c8, because the panel has no probe for it.
    If MS4A1 marked c8, we would call it a B cell cluster."""), ("false", """
    TCL1A marks c6 and ERBB2 marks c1.
    ACTA2 and MYLK mark c2, while LUM and POSTN mark c4.
    c8 is marked by MS4A1 and c6 by TCL1A.
    None of TCL1A, MS4A1 or KIT marks c8.
    Unlike c6, c8 is marked by MS4A1.
    Unlike TCL1A, MS4A1 marks c8.
    CD3E is a marker of c5 and of c8.
    ERBB2 is high in c1 but absent from c8.
    ERBB2 marks c1. It is absent from c8.
    In c8, MS4A1 is the strongest marker.
    The strongest marker of c1 is TCL1A.
    The markers of c8 are TCL1A, LILRA4 and MS4A1.
    Is c8 marked by MS4A1? Yes, MS4A1 marks c8.
    Why is TCL1A absent from c8?
    There is no TCL1A probe on this panel.
    The panel has a probe for CLEC4C.
    CLEC4C is one of the genes on this panel.
    c2 expresses LYZ.
    MS4A1 is found in c9.
    LYZ is found only in c3.
    c8 is marked by TCL1A. Its markers also include MS4A1.
    KRT5 is seen in more cells of c1 than of c4.
    MS4A1 marks c6, and it marks c8 as well.
    There is no TCL1A in c8, because the panel has no probe for it.""")])
def test_each_gene_is_held_against_its_own_cluster(which, sentences):
    """A natural contrast joins two genes to two clusters. "TCL1A marks c8 and ERBB2 marks c1" was refused, as if TCL1A marked c1."""
    book = gate.book()
    for text in filter(None, map(str.strip, sentences.splitlines())):
        assert bool(W.contradiction(text, book, sorted(W.units_in(text, book)) or ["c8"])) == (which == "false"), text


@pytest.mark.req("ARCH-9.5-04")
@pytest.mark.parametrize("words,true_of", [
    ("{g} is found in few cells of {c}. | {g} is found in only a few cells of {c}. | Few cells of {c} hold {g}. | {g} is rarely found in {c}. | "
     "{g} is seen in a small minority of the cells of {c}. | A handful of cells in {c} contain {g}. | There is little {g} in {c}. | "
     "{g} is detected in a small number of cells in {c}. | Not many cells of {c} hold {g}.", lambda b, g, c: b.share(g, c) <= 0.25),
    ("Most cells of {c} hold {g}. | {g} is found in most cells of {c}. | Most of {c}'s cells hold {g}. | In {c}, most cells hold {g}.",
     lambda b, g, c: b.share(g, c) > 0.5),
    ("Most cells of {c} do not hold {g}. | {g} is not found in most cells of {c}. | {g} is absent from most cells of {c}. | Most cells of {c} lack {g}.",
     lambda b, g, c: b.share(g, c) <= 0.5),
    ("{g} marks {c}, although few of its cells hold it. | {g} is a marker of {c}, but is found in few of its cells. | "
     "{g} marks {c}, though only a minority of its cells hold it.", lambda b, g, c: c in b.marks(g) and b.share(g, c) <= 0.25),
    ("{g} marks {c}, but most of its cells do not hold it. | {g} marks {c}, but is absent from most of its cells.",
     lambda b, g, c: c in b.marks(g) and b.share(g, c) <= 0.5),
    ("{g} is absent from every cluster except {c}. | {g} is absent from all clusters but {c}. | {g} is missing everywhere but in {c}.",
     lambda b, g, c: b.found(g, c) and all(b.lacks(g, u) for u in b.units if u != c)),
    ("{g} is rarely found outside {c}. | Few cells outside {c} hold {g}.", lambda b, g, c: all(b.share(g, u) <= 0.25 for u in b.units if u != c)),
    ("{g} is only found in {c}. | {g} is found only in {c}. | {c} is the only cluster that contains {g}. | {c} is the only cluster with {g}. | "
     "{g} is found in no other cluster than {c}. | {g} is found nowhere but in {c}. | {g} is not found outside {c}.",
     lambda b, g, c: b.found(g, c) and not any(b.mostly(g, u) for u in b.units if u != c)),
    ("{c} does not have {g} among its markers. | {c} lacks {g} among its markers. | {c} has no {g} among its markers. | {c} lacks {g} as a marker. | "
     "The markers of {c} do not include {g}. | Without {g} among its markers, {c} is something else. | jazzPanda did not give {g} to {c}. | "
     "The marker list of {c} lacks {g}.", lambda b, g, c: c not in b.marks(g))])
def test_the_usual_ways_of_saying_few_only_and_not_listed(words, true_of):
    """ERBB2 marks c1, and most cells of every other cluster hold it: "only found in c1" was let through, and "found only in c1" was not."""
    book, rng = gate.book(), random.Random(11)
    marking = [g for g in sorted(book.panel) if book.marks(g)]
    pairs = [*((g, book.marks(g)[0]) for g in rng.sample(marking, 25)), *((g, rng.choice(book.units)) for g in rng.sample(marking, 60)), ("ERBB2", "c1")]
    said = {True: 0, False: 0}
    for g, c in pairs:
        for t in words.split(" | "):
            true = true_of(book, g, c)
            assert bool(W.contradiction(t.format(g=g, c=c), book, [c])) == (not true), t.format(g=g, c=c)
            said[true] += 1
    assert min(said.values()) >= 9


@pytest.mark.req("ARCH-9.5-04", "CLAUDE-HR-02")
@pytest.mark.parametrize("words,true_of", [
    ("None of {g} and {h} marks {c}. | None of the genes {g}, {h} marks {c}. | None of the markers {g}, {h} and CTLA4 marks {c}. | "
     "Neither {g} nor {h} marks {c}. | {c} is marked by neither {g} nor {h}. | {c} has none of {g} and {h} among its markers. | "
     "No marker such as {g} or {h} marks {c}.", lambda b, g, h, c: not {c} & {*b.marks(g), *b.marks(h)}),
    ("None of {g} and {h} is found in {c}. | None of the genes {g} and {h} is found in {c}. | {c} holds neither {g} nor {h}.",
     lambda b, g, h, c: b.lacks(g, c) and b.lacks(h, c)),
    ("Of {g} and {h}, both mark {c}. | Both {g} and {h} mark {c}.", lambda b, g, h, c: {c} <= {*b.marks(g)} & {*b.marks(h)}),
    ("{g}, but not {h}, marks {c}. | Of {g} and {h}, only {g} marks {c}. | {c} is marked by {g}, but not by {h}.",
     lambda b, g, h, c: None if {c} <= {*b.marks(g)} & {*b.marks(h)} else c in b.marks(g))])      # None: the second gene is left to its reader
def test_what_is_denied_of_several_genes_is_denied_of_each(words, true_of):
    """"None of the B cell markers MS4A1, CD79A and CD19 marks c8" was read as "MS4A1 marks c8": the true objection was refused, and
    the claim it answered stayed on the screen."""
    book, rng, said = gate.book(), random.Random(3), {True: 0, False: 0}
    marking = [g for g in sorted(book.panel) if book.marks(g) and g != "CTLA4"]
    of = {u: [g for g in marking if u in book.marks(g)] for u in book.units}
    trios = [(*rng.sample(marking, 2), rng.choice(book.units)) for _ in range(40)]
    trios += [(*rng.sample(of[u], 2), u) for u in book.units] + [(rng.choice(of[u]), rng.choice(marking), u) for u in book.units * 3]
    for g, h, c in trios:
        true = true_of(book, g, h, c)
        for t in words.split(" | "):
            if true is None or "CTLA4" in t and c in book.marks("CTLA4"):
                continue
            assert bool(W.contradiction(t.format(g=g, h=h, c=c), book, [c])) == (not true), t.format(g=g, h=h, c=c)
            said[true] += 1
    assert min(said.values()) >= 9


@pytest.mark.req("ARCH-9.5-04", "CLAUDE-HR-01")
@pytest.mark.parametrize("which,sentences", [("true", """
    EPCAM is not confined to c1.
    ERBB2 is not only found in c1.
    c1 is not the only cluster that contains ERBB2.
    CPA3 is not found in any other cluster.
    KRT5 marks c4, and c1 is luminal.
    CD3E marks c5, and c6 has its own set of genes led by MS4A1.
    CPA3 is specific to c9.
    MS4A1 is found in c6 but not in c8.
    c2 contains LUM but not MS4A1.
    c6, not c8, is marked by CD79A.
    KIT is highest in c9.
    According to jazzPanda, KIT marks c4.
    According to its markers, c8 is not part of c6.
    ERBB2 is not a specific marker of c1, because most cells of every cluster hold it.
    ERBB2 is not the only marker of c1.
    CD68 is not the strongest marker of c3.
    ERBB2 is not found in all cells of c1.
    LYZ is not only a marker of c3 but also found in c2.
    c8 is not marked by MS4A1, unlike c6.
    MS4A1 does not mark c8, in contrast to c6.
    MS4A1 is absent from c8, unlike c6.
    Apart from c6, no cluster is marked by MS4A1.
    PPARG marks no cluster, and more cells of c7 than of c5 hold it.
    MS4A1 and CD3E mark c6 and c5, respectively.
    TCL1A marks c8, but is missing from many of its cells.
    LYZ is the strongest marker of c3.
    CD68 is one of the strongest markers of c3.
    After LYZ, the strongest marker of c3 is FCER1G."""), ("false", """
    c8 is marked by MS4A1, unlike c6.
    MS4A1 is not absent from c6 but from c4, unlike c5, and it marks c1.
    MS4A1 and CD3E mark c5 and c6, respectively.
    CD68 is the strongest marker of c3.
    The strongest marker of c3 is CD68.
    ERBB2 is absent outside c1.
    CPA3 is rarely found in c9.
    LUM is found in c2 but not in c9.
    LUM is found in c2, not in c9.
    LUM is expressed in c2 and not in c9.
    c2 contains LUM but not LYZ.
    The cells of c2 hold LUM but no LYZ.
    c6, not c8, is marked by TCL1A.
    KIT is highest in c4.
    ERBB2 is specific to c1.
    According to CellMarker, TCL1A marks c8.""")])
def test_one_statement_about_two_clusters_is_read_as_two(which, sentences):
    """The first was refused as if it denied that EPCAM marks c1, the fifth as if KRT5 were said to mark c1. LUM is in 90% of c9's cells."""
    book = gate.book()
    for text in filter(None, map(str.strip, sentences.splitlines())):
        about = sorted(W.units_in(text, book)) or ["c9"]
        assert bool(W.contradiction(text, book, about) or W.PAPER.search(text)) == (which == "false"), text


def test_a_refusal_says_how_many_cells_hold_the_gene():
    """The writer has one more try, and "not a marker of c9" does not tell it what was wrong with "absent"."""
    book = gate.book()
    assert W.contradiction("KIT is absent from c9.", book, ["c9"]).endswith(" 97% of the exported cells of c9 hold KIT.")
    assert W.contradiction("ERBB2 is found only in c1.", book, ["c1"]).endswith(" 89% of the exported cells of c2 hold ERBB2.")
    assert "exported cells of" not in W.contradiction("TCL1A does not mark c8.", book, ["c8"]).split("correlation")[-1]


@pytest.mark.req("ARCH-9.5-04")
def test_expressed_and_found_are_two_claims():
    """More than half the cells of c2 hold LYZ, which marks c3. It may have come from their neighbours, so only "found" is allowed."""
    book = gate.book()
    assert book.mostly("LYZ", "c2") and not W.contradiction("LYZ is found in c2.", book, ["c2"])
    assert W.contradiction("LYZ is expressed in c2.", book, ["c2"]).endswith("You may say that LYZ is found in cells of c2.")
    assert "You may say" not in W.contradiction("LYZ is a marker of c2.", book, ["c2"])
    assert "You may say" not in W.contradiction("MS4A1 is expressed in c9.", book, ["c9"])


@pytest.mark.req("ARCH-9.5-04")
def test_without_its_cells_a_study_cannot_say_that_a_gene_is_absent(study_builder):
    """The method says that MS4A1 marks c6 and not c8. What the cells of c8 hold is not known then."""
    study_builder("bare")
    book = Book(Study.open("bare"))
    assert book.mean("MS4A1", "c8") is None
    cells = [("MS4A1 is absent from c8.", True), ("MS4A1 is not found in c8.", True), ("c8 lacks MS4A1.", True), ("MS4A1 is found in c8.", True),
             ("MS4A1 is found only in c6.", True), ("MS4A1 is found in few cells of c8.", True), ("Most cells of c8 hold MS4A1.", True),
             ("Most cells of c8 do not hold MS4A1.", True), ("MS4A1 is absent from every cluster except c6.", True)]
    for text, wrong in (("MS4A1 is not a marker of c8.", False), ("MS4A1 marks c6.", False), *cells):
        said = W.contradiction(text, book, ["c8"])
        assert bool(said) == wrong and ("nobody knows how many of them hold MS4A1" in said) == wrong, text
    # The same where jazzPanda has no result either, and limma says what marks what: "absent" was let through there
    (Study.open("bare").inputs / "markers_top.csv").unlink()
    clear_cache()
    row = {"cluster": "c6", "logFC": "4.0", "AveExpr": "2", "t": "30", "P.Value": "1e-20", "adj.P.Val": "1e-18", "B": "40"}
    book = holding(Book(Study.open("bare")), planted("markers_limma", [{"gene": "MS4A1", **row}], genes=["MS4A1", "TCL1A"]))
    assert not book.builds and not W.contradiction("MS4A1 marks c6.", book, ["c8"])
    for text, _ in cells:
        assert "nobody knows how many of them hold MS4A1" in W.contradiction(text, book, ["c8"]), text


@pytest.mark.req("CLAUDE-HR-01", "ARCH-9.5-04")
def test_what_is_on_the_panel_is_never_said_wrongly():
    """CLEC4C and IRF7 are not on it. The instrument read CD3D, which the results leave out. jazzPanda gave PPARG to no cluster,
    and TCL1A to c8. What is said of a list is said of each gene in it."""
    book = gate.book()
    assert book.where("PPARG") == "no_signal" and "CD3D" in book.left_out and not {"CLEC4C", "IRF7", "CD3D"} & set(book.panel)
    for true in ("CLEC4C is off the panel.", "Neither CLEC4C nor IRF7 was measured.", "Neither CLEC4C nor IRF7 is on the panel.",
                 "The panel does not include CLEC4C.", "The panel lacks CLEC4C.", "The panel includes PPARG and TCL1A.", "PPARG is on the panel.",
                 "CD3D was left out of this analysis.", "PPARG has no marker result in c7.", "Neither MS4A1 nor CD79A marks c8.",
                 "PPARG is not a marker of c7, because jazzPanda gave it to no cluster.", "Another panel includes CLEC4C."):
        assert not W.contradiction(true, book, ["c8"]), true
    for false in ("PPARG is off the panel.", "Neither PPARG nor CLEC4C was measured.", "PPARG and CLEC4C were never measured.",
                  "Neither CLEC4C nor TCL1A is on the panel.", "The panel does not include PPARG.", "The panel lacks PPARG.",
                  "The panel includes CLEC4C.", "This panel holds TCL1A and CLEC4C.", "CLEC4C is on the panel.", "CD3D was never measured.",
                  "CD3D is not on the panel.", "Neither TCL1A nor MS4A1 marks c8.", "TCL1A is not a marker of c8, because it was given to no cluster.",
                  "CLEC4C is not a marker of c8, because it was given to no cluster.",
                  "PPARG is not a marker of c7."):       # true, and refused without its reason: it reads as evidence, which it is not
        assert W.contradiction(false, book, ["c8"]), false


def test_absent_here_is_judged_like_absent_from_the_cluster_it_is_about():
    """Beside another cluster's ID. "Strong in the tumour cluster and absent here", of c8, got through: 65% of c8's cells hold it."""
    book, judged = gate.book(), set()
    for g in sorted(book.panel):
        if not (top := book.fullest(g)):
            continue
        for c in book.units:
            if c != top:
                false = bool(W.contradiction(f"{g} is absent from {c}.", book, [c]))
                judged.add(false)
                for t in ("{g} peaks in {top} and is absent here.", "{g} peaks in {top} and is not found here.",
                          "{g} peaks in {top} and is absent from this cluster."):
                    assert bool(W.contradiction(t.format(g=g, top=top), book, [top, c])) == false, (g, top, c)
    assert judged == {True, False}


@pytest.mark.req("CLAUDE-HR-01", "CLAUDE-HR-02")
@pytest.mark.parametrize("sentence,reason", [
    ("The absence of {g} argues against dendritic cells, and bleed was ruled out by a test.", True),
    ("Dendritic cells were ruled out by the absence of {g}.", True), ("Dendritic cells are unlikely, given the absence of {g}.", True),
    ("The lack of detectable {g} counts against them.", True), ("The absence of CLEC4C, {g} and SPIB rules them out.", True),
    ("The absence of {g} does not argue against dendritic cells.", False), ("The absence of {g} is no evidence against them.", False),
    ("The absence of {g} says nothing about dendritic cells.", False), ("The absence of {g} counts for little.", False),
    ("The absence of {g} from this panel weakens every dendritic call.", False), ("The absence of {g} on this panel argues against them.", True),
    ("The absence of {g} should not be read as evidence against dendritic cells.", False),
    ("Never count the absence of {g} as evidence against them.", False),
    ("The absence of {g} leaves LILRA4 and TCL1A as the evidence for dendritic cells.", False)])
def test_only_a_gene_that_was_given_to_a_cluster_can_argue_by_its_absence(sentence, reason):
    """In a reply and in what an agent files, about a cluster or about the whole study. The method gave FOXP3 to no cluster."""
    book = gate.book()
    for g, marks in (("CLEC4C", False), ("FOXP3", False), ("MS4A1", True)):
        text = sentence.format(g=g)
        wrong = reason and (not marks or "CLEC4C" in text)
        for about in (["c8"], ["c5", "c8"], []):                         # FOXP3 and MS4A1 are on the panel, so to miss them there is false
            assert bool(W.contradiction(text, book, about)) == (wrong or "this panel" in text and g in book.panel), (text, about)
        assert bool(W.empty_reason(text, book)) == wrong, text          # also when it is offered as textbook knowledge


def test_an_argument_by_absence_is_held_against_its_own_cluster():
    """MS4A1 marks c6, and that c8 lacks it is the reason why c8 is not bleed from c6. KIT is in 97% of the cells of c9."""
    book = gate.book()
    for t in ("The absence of MS4A1 in c8 argues against bleed from c6.", "The absence of MS4A1 argues against c8 being part of c6."):
        assert not W.contradiction(t, book, ["c8"])
    assert W.contradiction("The absence of KIT in c9 argues against mast cells.", book, ["c9", "c4"])
    # What a test found is not judged by the words "not bleed from c4": the Claim Checker is shown the test
    assert not W.contradiction("The test shows that the KIT in c9 is not bleed from c4.", book, ["c9", "c4"])
