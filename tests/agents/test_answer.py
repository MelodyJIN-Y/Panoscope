"""What the answer checks must stop, and what they must let through."""
import pytest

from panoscope.agents import answer as A
from panoscope.agents import words as W
from panoscope.agents.evidence import Book
from panoscope.agents.outputs import ClaimVerdict, NextStep, PositionChange, Reply, Statement
from panoscope.data.study import Study
from tests.analyses.planted import holding, planted

DEMO = "xenium_hbreast_sample1"


@pytest.fixture(scope="module")
def book():
    return Book(Study.open(DEMO))


def st(kind, text="", ev=(), pre=(), about=("c8",), direction="neutral"):
    return Statement(kind=kind, text=text, evidence=list(ev), premises=list(pre), about=list(about), direction=direction)


FACT = st("measured", ev=["TCL1A@c8", "LILRA4@c8"])


def verdict(v, words=""):
    return ClaimVerdict(verdict=v, words_at_fault=words)


def ok(s, f):
    return verdict("supported")


def answer(*s, position_change=None, next_steps=()):
    return Reply(statements=list(s), position_change=position_change, next_steps=list(next_steps))


def run(book, *s, check=ok, reply=None, **ctx):
    return A.check(reply or answer(*s), A.Context(book, check, **ctx))


def test_code_writes_the_fact_and_ignores_the_models_words(book):
    c = run(book, st("measured", "TCL1A is absent and scores 99.", ["TCL1A@c8"]))
    assert c.text == book.get("TCL1A@c8").text and not c.problems


# The five sentences that got through the first prototype (docs/main-agent-design.md §9)
@pytest.mark.parametrize("s", [
    st("talk", "This cluster is almost certainly plasmacytoid dendritic cells."),
    st("talk", "Your cluster sits in the same immune neighbourhood as the B cells."),
    st("talk", "Confidence here is high, so no re-check is needed."),
    st("talk", "Smith and colleagues showed this in breast tumours."),
    st("general", "Smith and colleagues showed this in breast tumours."),
    st("inference", "Confidence is high, so no re-check is needed.", pre=[0]),
])
def test_the_five_false_sentences(book, s):
    assert 1 in run(book, FACT, s).problems


def test_absent_said_of_something_observed(book):
    c = run(book, st("measured", ev=["ERBB2@c1"], about=["c1"]), st("inference", "ERBB2 is absent from c1.", pre=[0], about=["c1"]),
            check=None)
    assert 1 in c.problems, "code must catch this without the Claim Checker"


@pytest.mark.parametrize("text,ev,bad", [
    ("ERBB2 is high, which fits a tumour.", "ERBB2@c8", True),
    ("CLEC4C is present.", "CLEC4C@c8", True),
    ("ERBB2 is not expressed at tumour levels, which fits an immune cell.", "ERBB2@c8", False),
    ("TCL1A is strong, while other markers are missing.", "TCL1A@c8", False),
])
def test_presence_and_absence_words_match_the_state(book, text, ev, bad):
    assert bool(run(book, st("inference", text, [ev]), check=None).problems) == bad


@pytest.mark.parametrize("s,why", [
    (st("measured", ev=["TCL1A@c8"], about=["c3"]), "belongs to c8"),
    (st("measured", ev=["TCL1A@c99"]), "no cluster"),
    (st("measured"), "at least one evidence ID"),
    (st("literature", ev=["TCL1A@c8"]), "not literature"),
    (st("inference", "It fits a dendritic identity."), "rest on"),
    (st("inference", "It fits.", pre=[3]), "not an earlier"),
    (st("inference", "It scores 1.9 there.", ["TCL1A@c8"]), "typed value"),
    (st("inference", "It is twice as strong.", ["TCL1A@c8"]), "as a word"),
    (st("inference", "ERRB2 points the same way.", ["TCL1A@c8"]), "no single gene is called ERRB2"),
    (st("inference", "The same holds in c12.", ["TCL1A@c8"], about=("c8", "c12")), "no cluster c12"),
    (st("inference", "The same holds in c6.", ["TCL1A@c8"]), "not in 'about'"),
    (st("general", "Here the cells look dendritic."), "about this study"),
    (st("general", "About 30% of tumours do this."), "typed value"),
    (st("talk", "Glad to help. " * 20), "short"),
])
def test_refused(book, s, why):
    assert why in run(book, s).problems[0]


@pytest.mark.parametrize("s", [
    st("talk", "Good question."), st("talk", "Happy to look at that again."),
    st("general", "Plasmacytoid dendritic cells usually express CLEC4C and IL3RA."),
    st("inference", "Together these fit a dendritic identity better than a tumour one.", pre=[0]),
    st("inference", "TCL1A alone cannot separate this from B cells, because both can express it.", pre=[0]),
    st("curated", ev=["markers:Dendritic@c8"]),
    st("measured", ev=["CLEC4C@c8", "FOXP3@c8", "ERBB2@c8"]),
])
def test_allowed(book, s):
    c = run(book, FACT, s)
    assert not c.problems and len(c.shown) == 2


@pytest.mark.parametrize("text,why", [
    ("TCL1A marks cluster 8, which fits a dendritic identity.", ""),
    ("TCL1A marks cluster #8.", ""),
    ("CD4 is found in clusters 3, 5 and 8.", ""),
    ("CD4 is found in clusters 3 & 5.", ""),
    ("CD4 is found in clusters 3/5.", ""),
    ("CD4 is found in clusters 3 as well as 5, and in cluster no. 8.", ""),
    ("ERBB2 marks cluster 8.", "c8"),
    ("TCL1A is a marker of clusters 3 and 8.", "c3"),
    ("The same holds in cluster 12.", "no cluster c12"),
    ("The same holds in cluster 8, 200 cells of it.", "'200' is a typed value"),
    ("TCL1A marks cluster 8 in 1,200 cells.", "'1,200' is a typed value"),
    ("TCL1A marks cluster 8.5.", "'8.5"),
])
def test_a_cluster_may_be_called_by_its_number(book, text, why):
    """"cluster 8" is what most people write. It was refused as a typed value, with the advice to cite evidence for it."""
    c = run(book, st("inference", text, ["TCL1A@c8"], about=("c3", "c5", "c8", "c12")), check=None)
    assert (why in c.problems.get(0, "")) and bool(c.problems) == bool(why), c.problems
    assert "typed value" not in why or "typed value" in A.entry_problem(text, book, ("c8",))
    assert why or not A.entry_problem(text, book, ("c3", "c5", "c8"))                  # and in what an agent files in a case
    general = run(book, st("general", "Cluster 8 is a dendritic cluster.", about=()), check=None)
    assert "about this study ('c8')" in general.problems[0]


def test_general_is_labelled_and_proves_nothing(book):
    c = run(book, st("general", "Mast cells express KIT.", about=()), st("inference", "So this fits.", pre=[0]))
    assert c.shown[0].note == A.GENERAL_NOTE and "proves nothing" in c.problems[1]


def test_removal_takes_everything_that_rested_on_it(book):
    c = run(book, FACT, st("measured", ev=["TCL1A@c99"]), st("inference", "So it fits.", pre=[1]),
            st("inference", "And so this too.", pre=[2]), st("inference", "These fit together.", pre=[0]))
    assert set(c.problems) == {1, 2, 3} and c.shown[1].premises == (0,)


def test_losing_an_objection_withholds_the_conclusion(book):
    c = run(book, FACT, st("measured", ev=["X@c99"], direction="against"),
            st("inference", "These fit a dendritic identity.", pre=[0], direction="for"),
            st("inference", "That holds.", pre=[2], about=["c1"]))
    assert "withheld" in c.problems[2] and 3 in c.problems and len(c.shown) == 1


@pytest.mark.parametrize("lost", [
    st("measured", ev=["IL3RA@c88"], direction="against"),
    st("measured", ev=["IL3RA@c88"]),                                        # not marked, but the gene speaks against it
    st("measured", ev=["IL3RA@c88"], about=(), direction="against"),
])
def test_a_lost_objection_counts_however_it_is_marked(book, lost):
    says = st("inference", "Everything measured fits a dendritic identity.", pre=[0], about=(), direction="for")
    assert run(book, FACT, lost if lost.about else lost.model_copy(update={"evidence": ["ZZZ9@c8"]}), says).problems[2] == A.WITHHELD


def test_leaving_the_objection_out_does_not_answer_it(book):
    says = st("inference", "Everything measured fits a dendritic identity.", pre=[0], direction="for")
    first = run(book, FACT, st("measured", ev=["IL3RA@c88"], direction="against"), says)
    again = A.check(answer(FACT, says), A.Context(book, ok), first)
    assert again.problems == {1: A.WITHHELD}
    assert "withheld" in A.finish(again, A.Context(book, ok), "what is c8?", "c8")[1]
    kept = A.check(answer(FACT, st("measured", ev=["IL3RA@c8"], direction="against"), says), A.Context(book, ok), first)
    assert not kept.problems


def test_an_objection_the_evidence_contradicts_is_wrong_not_lost(book):
    c = run(book, FACT, st("inference", "LILRA4 is absent from c8.", pre=[0], direction="against"),
            st("inference", "These fit a dendritic identity.", pre=[0], direction="for"))
    assert set(c.problems) == {1}


def test_a_true_objection_on_several_genes_stays_beside_what_it_speaks_against(book):
    """It was refused as if it said that MS4A1 marks c8, and only the sentence that favoured the call was left on the screen."""
    c = run(book, FACT, st("inference", "SPIB marks c8 and fits a B cell reading.", ["SPIB@c8"], direction="for"),
            st("inference", "None of the B cell markers MS4A1, CD79A and CD19 marks c8, which argues against B cells.", ["MS4A1@c8"], direction="against"))
    assert not c.problems and "None of the B cell markers" in c.shown[2].text


@pytest.mark.req("ARCH-11-03")
def test_claim_checker_can_remove_but_its_failure_only_labels(book):
    s = st("inference", "These fit a dendritic identity.", pre=[0])
    c = run(book, FACT, s, check=lambda *_: verdict("overstated", "fit"))
    assert c.overstated == {1} and "overstated" in c.problems[1]
    def boom(*_): raise TimeoutError
    c = run(book, FACT, s, check=boom)
    assert not c.problems and c.shown[1].note == A.UNCHECKED_NOTE


def test_a_type_that_two_clusters_share_is_not_said_of_the_hidden_one(book, monkeypatch):
    """Naming the cluster whose call is on show was enough to say the type of the hidden one."""
    monkeypatch.setattr(Book, "supplied", lambda self, u: {"c6": "B_Cells", "c8": "B_Cells"}.get(u, "Stromal"))
    b = book.for_reader(["c8"])
    for text, shown in (("c8 looks like B cells, as c6 does.", False), ("c8 and c6 are both B cells.", False), ("c6 holds the B cells.", True)):
        ev = ["MS4A1@c6"] if shown else ["TCL1A@c8", "MS4A1@c6"]
        got = run(b, st("inference", text, ev=ev, about=("c6",) if shown else ("c6", "c8")))
        assert (got.problems == {}) == shown and (shown or got.problems[0] == A.HIDDEN), text


def limma(gene, unit, fold, p="1e-18"):
    return {"gene": gene, "cluster": unit, "logFC": str(fold), "AveExpr": "2", "t": "30", "P.Value": "1e-20", "adj.P.Val": p, "B": "40"}


def seurat(gene, unit, fold, p="1e-18"):
    return {"gene": gene, "cluster": unit, "avg_log2FC": str(fold), "pct.1": "0.9", "pct.2": "0.1", "p_val": "1e-20", "p_val_adj": p}


# KIT is up in c9, LILRA4 is down in c1, and what CD3E does in c8 may be chance
FOUND = [("KIT", "c9", 5.1), ("LILRA4", "c8", 5.0), ("CD4", "c8", 1.5), ("LILRA4", "c1", -3.0), ("CD3E", "c8", 0.1, "0.9")]


@pytest.mark.req("ARCH-9.4-01", "CLAUDE-HR-01")
@pytest.mark.parametrize("package,name,row", [("markers_limma", "limma", limma), ("markers_findmarkers", "Seurat", seurat)])
def test_what_is_said_in_a_methods_name_is_judged_by_its_own_rows(book, package, name, row):
    """Its name anywhere in a sentence used to switch the check off, so the opposite of what the method found got through."""
    b = holding(book, planted(package, [row(*x) for x in FOUND], genes=sorted(book.panel.values())))
    true = (f"TCL1A marks c8, and {name} does not report it.", f"There is no {name} result for it, and TCL1A marks c8.", f"TCL1A marks c8, which {name} has not tested.",
            f"{name} does not report TCL1A as a marker of c8.", f"{name} reports KIT as a marker of c9.", f"KIT is a {name} marker of c9.", f"KIT is a marker of c9 by {name}, not by jazzPanda.",
            f"jazzPanda gave KIT to c4, and {name} reports it as a marker of c9.", f"{name} does not report MS4A1 as a marker of c8.",
            "jazzPanda does not report KIT as a marker of c9.",
            f"LILRA4 marks c8 by jazzPanda and by {name}.", f"By {name}, LILRA4 is not a marker of c1.",
            f"By {name}, CD3E is not a marker of c8.")
    false = (f"{name} reports TCL1A as a marker of c8.", f"TCL1A marks c8 by jazzPanda and by {name}.", f"TCL1A marks c8, and {name} agrees.",
             f"{name} reports CD3E as a marker of c8.", f"TCL1A marks c8, as {name} also reports.", f"{name} reports that KIT is not a marker of c9.", f"{name} does not list KIT as a marker of c9.", f"{name} reports LILRA4 as a marker of c1.", f"{name} reports MS4A1 as a marker of c8.",
             f"KIT is a marker of c9 by jazzPanda and by {name}.", f"jazzPanda gave KIT to c9, and {name} agrees.", "KIT is a marker of c9.")
    true += (f"{name} and jazzPanda both give LILRA4 to c8.",)
    false += (f"{name} and jazzPanda both give TCL1A to c8.",)
    if name == "Seurat":
        true += ("FindMarkers reports KIT as a marker of c9.", "KIT is a marker of c9 by FindAllMarkers.")
    for text in true + false:
        assert bool(W.contradiction(text, b, ["c9"])) == (text in false), text
    assert "KIT in c9" in W.contradiction(f"{name} reports that KIT is not a marker of c9.", b, ["c9"]), "the reason shows the row that speaks against it"
    assert f"no {name} result in this study reports MS4A1" in W.contradiction(f"{name} reports MS4A1 as a marker of c8.", b, ["c8"])
    # What a method has not tested it does not deny
    b = holding(book, planted(package, [row(*x) for x in FOUND], genes=["KIT", "LILRA4", "CD4"]))
    assert f"no {name} result in this study covers TCL1A" in W.contradiction(f"{name} does not report TCL1A as a marker of c8.", b, ["c8"])


@pytest.mark.req("ARCH-9.4-01")
def test_what_another_method_found_can_be_said_beside_jazzpandas_result(book):
    """jazzPanda gave KIT to c4, and limma finds it in c9. The rules for writing ask for just this sentence, and code refused it."""
    b = holding(book, planted("markers_limma", [limma("KIT", "c9", 5.1)], genes=["KIT", "TCL1A"]))
    ev = ["markers_limma:KIT@c9"]
    for text in ("KIT is a marker of c9 by limma, while jazzPanda gave it to c4.", "limma reports KIT as a marker of c9."):
        assert not W.contradiction(text, b, ["c9"]) and not run(b, st("inference", text, ev=ev, about=("c9", "c4"))).problems, text
    for text in ("KIT is a marker of c9.", "limma reports TCL1A as a marker of c9.", "KIT is absent from c9 by limma."):
        assert W.contradiction(text, b, ["c9"]), text


@pytest.mark.req("ARCH-9.4-01")
def test_a_study_with_no_jazzpanda_result_is_answered_like_any_other(app_tree):
    """Its markers come from limma. A sentence that named a gene stopped the check, and the page said that the model could not be reached."""
    (app_tree / DEMO / "inputs" / "markers_top.csv").unlink()
    b = holding(Book(Study.open(DEMO)), planted("markers_limma", [limma("KIT", "c9", 5.1)], genes=["KIT", "MS4A1"]))
    assert not b.builds and b.mean("KIT", "c9")
    for text, why in (("KIT is strong in c9 in the limma result, which fits these cells.", ""), ("KIT is found in c9.", ""),
                      ("KIT is absent from c9.", "97% of the exported cells of c9 hold KIT"), ("MS4A1 is found in c9.", "2% of the exported cells"),
                      ("KIT was never measured.", "KIT was measured, and this study has no jazzPanda result"),
                      ("limma reports KIT as a marker of c9.", ""), ("KIT marks c9.", ""), ("MS4A1 does not mark c9.", ""),
                      ("limma reports MS4A1 as a marker of c9.", "no limma result in this study reports MS4A1 as a marker of c9"),
                      ("MS4A1 is a marker of c9.", "no marker result in this study reports MS4A1 as a marker of c9"),
                      ("jazzPanda gave MS4A1 to c9.", "no jazzPanda result in this study reports MS4A1 as a marker of c9"),
                      ("KIT is not a marker of c9.", "limma reports KIT in c9"),
                      ("The absence of KIT argues against mast cells.", "KIT was measured, and this study has no jazzPanda result")):
        got = run(b, st("inference", text, ev=["markers_limma:KIT@c9"], about=("c9",))).problems
        assert why in got[0] if why else got == {}, (text, got)


def test_hidden_label_cannot_be_guessed(book):
    b = Book(book.study, hidden=["c8"])
    guess = run(b, FACT, st("inference", "These are B cells.", pre=[0]))
    assert "hidden" in guess.problems[1]
    assert "hidden" in run(b, st("curated", ev=["label@c8"])).problems[0]
    assert not run(b, FACT, st("inference", "These argue against B cells.", pre=[0]), their_words=("is it B cells?",)).problems


def test_a_hidden_label_is_not_given_away_by_other_words(book):
    b = book.for_reader(["c8"])
    for s in (st("inference", "These fit pDCs.", pre=[0]), st("inference", "Unlike c6, this looks plasmacytoid.", pre=[0], about=["c6"]),
              st("curated", ev=["markers:Dendritic@c8"]), st("general", "TCL1A and LILRA4 are the classic pDC genes.", about=())):
        assert run(b, FACT, s).problems[1] == A.HIDDEN, s.text
    assert not run(b, FACT, st("inference", "c6 holds the B cells, and TCL1A does not peak there.", ["MS4A1@c6"], about=["c6"])).problems
    asked = ("what is KIT usually a marker of?",)
    assert not run(b, FACT, st("general", "KIT is best known as a marker of mast cells.", about=()), their_words=asked).problems


def test_position_moves_only_for_a_reason(book):
    def move(because, evidence=(), their_words=""):
        return answer(FACT, position_change=PositionChange(from_view="c8 is dendritic", to_view="c8 is B cells", because=because,
                                                           evidence=list(evidence), their_words=their_words))
    seen = frozenset({"TCL1A@c8", "markers:B_Cells@c8"})
    for ids in (["TCL1A@c8"], ["tcl1a@c8"], ["markers:B Cells@c8"],          # discussed already, however it is spelled
                ["CLEC4C@c8"], ["LUM@c2"], ["condition:tissue"], ["ZZZ9@c8"]):     # says nothing, or not about c8
        c = run(book, reply=move(because="new_evidence", evidence=ids), discussed=seen)
        assert c.gave_way and A.REPLY in c.problems, ids
    assert not run(book, reply=move(because="new_evidence", evidence=["SPIB@c8"]), discussed=seen).problems

    def knows(words, said):
        return run(book, reply=move(because="biologist_knowledge", their_words=words), their_words=(said,))
    assert not knows("CD123 was positive by IHC", "We stained it, and  CD123 was positive by IHC").problems
    assert not knows("these sit inside the follicle on the H&E", "these sit inside the follicle on the H&E").problems
    assert knows("it was negative by IHC", "We stained it, and CD123 was positive by IHC").gave_way
    for same_again in ("No, it is B cells.", "I told you already, it is B cells", "are you sure about that?"):
        assert knows(same_again, same_again).gave_way, same_again


def test_a_change_of_view_with_no_reason_leaves_only_the_facts(book):
    yielded = st("inference", "On reflection c8 is better read as B cells.", ["TCL1A@c8"])
    told = PositionChange(from_view="c8 is dendritic", to_view="c8 is B cells", because="biologist_knowledge", evidence=[],
                          their_words="No, it is B cells.")
    c = run(book, reply=answer(FACT, yielded, position_change=told), their_words=("No, it is B cells.",))
    shown, note = A.finish(c, A.Context(book, ok), "is c8 B cells?", "c8")
    assert [s.kind for s in shown] == ["measured"] and "not accepted" in note
    assert "say so in position_change" in run(book, FACT, yielded).problems[1], "nor can it change its view without saying so"


def test_repeating_the_last_answer_is_a_problem(book):
    first = run(book, FACT)
    assert "repeats" in run(book, FACT, last_answer=first.text).problems[-1]
    assert not run(book, st("talk", "You're welcome."), last_answer="You're welcome.").problems


def test_a_gene_is_found_by_any_name_it_goes_by(book):
    asked = []
    def ask(text, facts):
        asked.append(list(facts)); return verdict("supported")
    c = run(book, st("inference", "ERBB2 (HER2) is the main reason c1 is read as tumour.", ["HER2@c1"], about=["c1"]), check=ask)
    assert not c.problems and c.shown[0].evidence == ("ERBB2@c1",)
    assert "'expressed' does not match" in run(book, st("inference", "CD20 is expressed in c8.", ["TCL1A@c8"])).problems[0]


def test_the_checker_is_given_what_is_held_on_every_gene_and_cluster_named(book):
    asked = {}
    def ask(text, facts):
        asked[text] = "\n".join(facts); return verdict("supported")
    c = run(book, st("inference", "KIT follows CPA3 closely in c9.", ["CPA3@c9"], about=["c9"]),
            st("inference", "The same holds in c6.", ["TCL1A@c8"], about=["c8", "c6"]),
            st("inference", "Every gene on the panel marks a cluster.", ["condition:panel size"]),
            st("talk", "Good question."), check=ask)
    assert book.get("KIT@c9").text in asked["KIT follows CPA3 closely in c9."], "it was not cited, and it says the opposite"
    assert "KIT@c9" in c.shown[0].evidence, "the biologist can open it too"
    assert book.get("TCL1A@c6").text in asked["The same holds in c6."]
    assert "Share of each cluster's exported cells that hold KIT: c9 97%" in asked["KIT follows CPA3 closely in c9."], "or it cannot judge \"most cells\""
    assert "gave 231 of the panel's 280 genes to a cluster" in asked["Every gene on the panel marks a cluster."]
    assert "small talk" in asked["Good question."], "whatever kind the model calls it, it is read"
    # What another method found on a gene named, though the writer cited something else
    b = holding(book, planted("markers_limma", [limma(*x) for x in FOUND], genes=["KIT", "LILRA4", "CD4"]))
    run(b, st("inference", "Little KIT is expected in c9.", ["CPA3@c9"], about=["c9"]), check=ask)
    assert b.row("markers_limma:KIT@c9").text in asked["Little KIT is expected in c9."]


@pytest.mark.req("ARCH-9.5-04")
def test_a_gene_on_the_panel_is_never_said_to_be_unmeasured(book):
    """jazzPanda gave PPARG to no cluster. It was measured all the same, and more than half of the cells of c7 hold it."""
    def said(text):
        return run(book, st("inference", text, ["PPARG@c7"], about=["c7"])).problems
    for text in ("PPARG was never measured here.", "PPARG is missing from the panel.", "PPARG was not measured in c7."):
        assert "PPARG was measured, but jazzPanda gave it to no cluster" in said(text)[0]
        assert A.entry_problem(text, book, ["c7"]), text                 # nor may an agent file it in a case
    for text in ("PPARG was measured and given to no cluster, so it says nothing for or against c7.", "PPARG has no result in c7."):
        assert not said(text) and not A.entry_problem(text, book, ["c7"]), text


def test_a_fact_keeps_its_own_kind(book):
    c = run(book, st("measured", ev=["TCL1A@c8", "label@c8"]), st("inference", "These fit.", pre=[0]))
    assert [s.kind for s in c.shown] == ["measured", "curated", "inference"] and c.shown[2].premises == (0, 1)


def test_a_next_step_that_fails_is_not_offered_and_costs_nothing_else(book):
    good, bad = (NextStep(action="run_test", text=t) for t in ("Test whether c8 is bleed from c6", "Confirm it is 95% pure"))
    c = run(book, reply=answer(FACT, next_steps=[bad, good]))
    assert c.steps == [good] and len(c.shown) == 1
    assert "typed value" in c.problems[A.STEP] and not c.to_repair


@pytest.mark.parametrize("text", ["See why CLEC4C is so high in c8", "Find out why c1 has lost ERBB2", "Sign off c8, since it is solid"])
def test_a_next_step_cannot_carry_a_result(book, text):
    assert not run(book, reply=answer(FACT, next_steps=[NextStep(action="run_test", text=text)])).steps


def test_looking_for_papers_can_be_offered(book):
    step = NextStep(action="ask_literature", text="Look for papers on TCL1A in breast tumours")
    assert run(book, reply=answer(FACT, next_steps=[step])).steps == [step]


def test_nothing_useful_left_gives_the_written_answer(book):
    c = run(book, st("measured", ev=["TCL1A@c99"]), st("talk", "Good question."))
    shown, note = A.finish(c, A.Context(book), "is CLEC4C in c8?", "c1")
    assert note == f"{A.WRITTEN}. What the AI wrote was removed, because the evidence did not support it."
    assert shown[0].text == book.get("CLEC4C@c8").text
    assert A.finish(run(book), A.Context(book), "is CLEC4C in c8?", "c1")[1] == f"{A.WRITTEN}. The AI gave no answer."


def test_an_accepted_reply_about_a_left_out_gene_is_not_thrown_away(book):
    c = run(book, st("measured", ev=["GZMB@c5"], about=["c5"]),
            st("inference", "GZMA and NKG7 are consistent with a cytotoxic share of these cells.", ["GZMA@c5", "NKG7@c5"], about=["c5"]))
    shown, note = A.finish(c, A.Context(book, ok), "is GZMB there?", "c5")
    assert [s.kind for s in shown] == ["measured", "inference", "talk"] and not note
    assert shown[2].text.startswith("GZMB was left out of this analysis. Adding it back")


# ---- what an answer owes, whoever wrote it
def finished(book, question, *s, unit="c8", **ctx):
    c = A.Context(book, ok, **ctx)
    return A.finish(A.check(answer(*s), c), c, question, unit)


@pytest.mark.parametrize("question,reply,owed", [
    ("Is ERBB2 there?", FACT, "ERBB2 was measured but is not a marker of c8"),                     # the gene they named
    ("We see CD20, so I call it B cells.", FACT, "MS4A1 was measured but is not a marker of c8"),     # by any name it has
    ("I think c8 is B cells.", FACT, "measured but not markers of c8: BANK1"),                     # how their own call fares
    ("Same as c2.", FACT, "genes are markers of c2"),                                              # and what they compared it with
    ("Can CLEC4C settle it?", st("measured", ev=["CLEC4C@c8"]), "This panel cannot settle that. Protein staining for CLEC4C"),
    ("Can FOXP3 settle it?", st("measured", ev=["FOXP3@c8"]), "This result cannot settle that. Protein staining for FOXP3 could."),
])
def test_what_they_raised_is_answered_whatever_the_model_wrote(book, question, reply, owed):
    shown, note = finished(book, question, reply)
    assert owed in " ".join(s.text for s in shown) and not note
    assert [s.text for s in shown].count(book.get("TCL1A@c8").text + " " + book.get("LILRA4@c8").text) == (reply is FACT)


def test_nothing_is_added_when_it_is_already_answered_or_nothing_was_asked(book):
    said = st("inference", "This panel cannot settle it, and protein staining would.", ["CLEC4C@c8"])
    for question, *reply in (("Thanks!", FACT), ("What next?", FACT), ("Can CLEC4C settle it?", st("measured", ev=["CLEC4C@c8"]), said)):
        assert len(finished(book, question, *reply)[0]) == len(reply)


def test_the_same_answer_again_is_replaced_and_brings_something_new(book):
    seen = frozenset({"TCL1A@c8", "LILRA4@c8"})
    shown, note = finished(book, "Are you sure?", FACT, last_answer=run(book, FACT).text, discussed=seen)
    assert note == f"{A.WRITTEN}. The AI only repeated its last answer." and {e for s in shown for e in s.evidence} - seen
    gives_in = st("inference", "These are B cells.", ["TCL1A@c8"])
    c = A.Context(book, ok, discussed=seen, their_words=("It is B cells.",))
    r = A.check(answer(st("measured", ev=["TCL1A@c8"]), gives_in, position_change=PositionChange(
        from_view="the supplied call", to_view="B cells", because="new_evidence", evidence=["TCL1A@c8"], their_words="")), c)
    shown, note = A.finish(r, c, "It is B cells.", "c8")
    assert "A change of view was not accepted" in note and gives_in.text not in [s.text for s in shown]
    assert "markers:B_Cells@c8" in {e for s in shown for e in s.evidence}


def test_a_reply_cannot_say_done_when_nothing_was(book):
    done = st("talk", "Done, that is saved.", about=())
    assert "nothing was drafted" in run(book, FACT, done).problems[1]
    seen = []
    assert not run(book, FACT, done, did=["a draft is on screen"], check=lambda s, f: seen.append(f) or verdict("supported")).problems
    assert "Done in this turn: a draft is on screen" in seen[0]


def test_what_holds_in_a_cluster_only_named_is_shown_beside_the_claim(book):
    c = run(book, st("measured", ev=["ERBB2@c1"], about=["c1"]), st("inference", "The same holds in c5.", pre=[0], about=["c5"]))
    assert "ERBB2@c5" in c.shown[1].evidence


@pytest.mark.parametrize("text,papers,bad", [
    ("Smith and colleagues saw this.", False, True), ("It is twice as strong here.", False, True),
    ("No paper here studied breast.", False, True), ("No paper here studied breast.", True, False),
    ("Smith et al. show it.", True, True), ("It would account for these.", False, False),
    ("It rests on XYZ12.", False, True), ("MS4A1 marks it.", False, True), ("TCL1A marks it.", False, False),
    ("The absence of CLEC4C argues against dendritic cells.", False, True), ("The absence of MS4A1 argues against B cells.", False, False),
])
def test_what_is_filed_follows_the_rules_for_a_reply(book, text, papers, bad):
    assert bool(A.entry_problem(text, book, ("c8",), papers=papers)) == bad


@pytest.mark.req("CLAUDE-HR-01")
@pytest.mark.req("CLAUDE-HR-02")
@pytest.mark.parametrize("text", ["The absence of {} does not count against the call.", "The absence of {} is not an argument against the call.",
                                  "The missing {} is no argument against the call.", "The absence of {} is no reason to doubt the call."])
def test_that_a_gene_nobody_could_see_is_no_argument_may_be_said(book, text):
    """It is the rule itself, and it was refused as reasoning from the absence."""
    for g in ("CLEC4C", "FOXP3", "GZMB"):
        assert run(book, st("inference", text.format(g), ev=["TCL1A@c8"])).problems == {}, g
        assert run(book, st("inference", f"The absence of {g} counts against the call.", ev=["TCL1A@c8"])).problems, g


def test_a_gene_that_was_left_out_is_not_said_to_be_off_the_panel(book):
    assert A._reread("The absence of GZMB argues against cytotoxic cells.", book)[0].startswith("GZMB was left out of this analysis.")


@pytest.mark.parametrize("kind,ev", [("inference", ["TCL1A@c8"]), ("general", ())])
def test_a_gene_that_was_never_measured_is_no_argument_in_a_reply(book, kind, ev):
    about = ("c8",) if ev else ()
    bad = st(kind, "The absence of CLEC4C argues against dendritic cells.", ev, about=about)
    good = st(kind, "The absence of MS4A1 argues against B cells.", ev, about=about)
    assert list(run(book, FACT, bad, good).problems) == [1]


@pytest.mark.parametrize("name", ["Tumour-associated macrophages", "Cancer-associated fibroblasts", "tumour-infiltrating T cells",
                                  "Tumour stromal cells", "tumor endothelial cells", "tumour-resident macrophages"])
def test_a_cell_named_by_its_tumour_is_one_kind_of_cell(book, name):
    """Read as tumour cells too, it was held against the call that KRT8 marks another cluster."""
    from panoscope.agents.words import kinds_in
    assert len(kinds_in(name, book)) == 1 and "Tumor" not in kinds_in(name, book) and kinds_in("tumour cells", book) == {"Tumor"}


def test_written_answer_answers_what_was_asked(book):
    def said(q, unit="c1"):
        return " ".join(s.text for s in A.written(A.Context(book), q, unit))
    assert "HER2 is another name for ERBB2." in said("is HER2 high in c1?") and "glm_coef 21.44" in said("is HER2 high in c1?")
    assert "GZMB was left out" in said("is GZMB in c5?")
    assert "TCL1A" in said("what about cluster 8?") and "no cluster c12" in said("what about c12?") and "no cluster c12" in said("what about cluster 12?")
    assert "ERRB2" in said("is ERRB2 in c1?") and "reference markers for Stromal" in said("could c2 be CAFs?")


@pytest.mark.req("UI-2.3-04")
def test_written_answer_reads_gene_sets_and_says_what_it_did_not_understand(book):
    def said(q, unit="c5"):
        return " ".join(s.text for s in A.written(A.Context(book, analysis="gene-set-analysis"), q, unit))
    for name in ("HALLMARK_OXIDATIVE_PHOSPHORYLATION", "oxidative phosphorylation"):
        assert "Oxidative phosphorylation could not be tested in c5" in said(f"What about {name}?") and "strongest" not in said(f"What about {name}?")
    assert "Nothing here goes by the name HALLMARK_SPERMATOGENESIS" in said("Is HALLMARK_SPERMATOGENESIS up?")
    assert "There is no result for Oxidative phosphorylation in c1. These are the strongest results of c1." in said("and oxidative phosphorylation?", "c1")
    vague = said("is it dividing?")
    assert "only the names of genes, gene sets, cell types and clusters are read from a question. These are the strongest results of c5." in vague


def test_written_answer_says_what_it_assumed_and_keeps_hidden_things_hidden(book):
    b = Book(book.study, hidden=["c8"])
    shown = A.written(A.Context(b), "what is going on?", "c8", ["whether bleed explains it"])
    assert "on screen" in shown[0].text and not any("Confidence" in s.text or "Dendritic" in s.text for s in shown)
    assert "Still open" in shown[-1].text and shown[-2].text == "There is a supplied call for c8. It stays hidden until you ask to see it."
    assert "name one" in A.written(A.Context(b), "hello", None)[0].text


@pytest.mark.req("CORP-A16")
def test_without_a_model_a_question_about_papers_says_what_they_can_answer(book, monkeypatch):
    """Measurements alone would read as if the papers had been looked at."""
    from panoscope.corpus import store

    def said(q):
        return " ".join(s.text for s in A.written(A.Context(book), q, "c8") if s.kind == "talk")
    assert "No papers have been collected for this study" in said("What do the papers say about LILRA4?")
    assert "aper" not in said("What about LILRA4?")
    searched = [store.QueryRun(query="LILRA4", channel=ch, gene="LILRA4", cell_type="", total=0, retrieved=0)
                for ch in ("C1", "gate")]
    monkeypatch.setattr(store, "held", lambda _study: store.Corpus(queries=tuple(searched)))
    now = said("What do the papers say about LILRA4 and TCL1A?")
    assert "No papers were collected for TCL1A, so they cannot settle this." in now
    assert "Papers were collected for LILRA4. Answering from them needs the AI." in now


@pytest.mark.parametrize("analysis", ["marker-analysis", "gene-set-analysis"])
def test_every_written_answer_passes_the_independent_reread(book, analysis):
    for u in book.units:
        for q in (f"tell me about {u}", f"is {u} B cells?", f"ERBB2, CLEC4C and FOXP3 in {u}"):
            text = " ".join(s.text for s in A.written(A.Context(book, analysis=analysis), q, u) if s.kind != "talk")
            assert A._reread(text, book) == []


def test_a_written_answer_about_gene_sets_says_nothing_of_the_marker_call(book):
    shown = A.written(A.Context(book, analysis="gene-set-analysis"), "what is active here?", "c2")
    assert [s.evidence[0] for s in shown if s.evidence][:2] == ["HALLMARK_INFLAMMATORY_RESPONSE@c2", "HALLMARK_INTERFERON_GAMMA_RESPONSE@c2"]
    assert shown[-1].text == ("Fixed rules say the gene sets of c2 need re-checking: only 8 of the 200 genes of the strongest, "
                              "Inflammatory response, were analysed.")
    assert not any("Confidence" in s.text for s in shown)


def test_reread_catches_a_changed_number(book):
    assert A._reread(book.get("TCL1A@c8").text.replace("1.88", "1.98"), book)
