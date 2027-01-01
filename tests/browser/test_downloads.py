"""The report's files, through the browser's own download, opened as files.

A report needs a decision on every cluster, and one deliberate step (interface §5.2). The files
that leave the lab must carry each cluster's decision, who made it, and an override's tension."""
from __future__ import annotations

import csv
import re
import zlib
from io import BytesIO, StringIO

import pytest

from panoscope.agents.evidence import plain
from tests.browser.conftest import app_env, see, seed, serve, settle
from tests.conftest import DATASETS_ROOT, DEMO_ID

pytestmark = pytest.mark.browser

_CALLS = {r["cluster"]: plain(r["cell_type"]) for r in
          csv.DictReader((DATASETS_ROOT / DEMO_ID / "interp" / "verdicts.csv").open())}
_KINDS = ("Word", "PDF", "CSV")

#: Everything but c2, which the test overrides by mouse. Nobody looks at c9's supplied call.
_SEED = f"""
from panoscope.cases.session import Session
from panoscope.data.study import Study
s = Session(Study.open({DEMO_ID!r}), by='Ana')
for c in ('c1', 'c3', 'c4', 'c5', 'c6', 'c7', 'c8'):
    s.reveal(c)
    s.decide(c, 'accept')
s.decide('c9', 'defer')
"""


@pytest.fixture(scope="module")
def decided_server(tmp_path_factory):
    env = app_env(tmp_path_factory.mktemp("decided"))
    seed(env, _SEED)
    with serve(env) as base:
        yield base


def _download(page, label: str) -> bytes:
    with page.expect_download() as dl:
        page.get_by_role("button", name=label, exact=True).click()
    return open(dl.value.path(), "rb").read()


def _docx_text(data: bytes) -> str:
    import docx

    d = docx.Document(BytesIO(data))
    return "\n".join([p.text for p in d.paragraphs]
                     + [c.text for t in d.tables for r in t.rows for c in r.cells])


def _pdf_text(data: bytes) -> str:
    """The text-showing strings of every page stream (fpdf2 deflates them)."""
    out = []
    for raw in re.findall(rb"stream\r?\n(.*?)\r?\nendstream", data, re.DOTALL):
        try:
            raw = zlib.decompress(raw)
        except zlib.error:
            pass
        out += [s.decode("latin-1") for s in re.findall(rb"\(((?:\\.|[^\\)])*)\)\s*Tj", raw)]
    return " ".join(out)


@pytest.mark.req("UI-5.2-01")
def test_no_download_while_a_cluster_is_open(server, page) -> None:
    page.goto(f"{server}/?page=summary")
    see(page, "still open: c1, c2, c3, c4, c5, c6, c7, c8, c9")
    settle(page)
    assert page.get_by_text("Freeze the report").count() == 0
    assert not [k for k in _KINDS if page.get_by_role("button", name=k, exact=True).count()]


@pytest.mark.req("UI-5.5-02", "UI-5.2-01", "ARCH-13.8-01", "CLAUDE-MEM-01")
def test_the_downloaded_files_carry_every_decision_and_the_tension(decided_server, page) -> None:
    """Given c2 overridden to CAF by mouse, c9 put off unseen and the rest accepted, with no corpus built,
    When I freeze the report and download it as Word, PDF and CSV,
    Then nothing is offered before the freeze, each file opens and names every cluster's decision,
    And the override line carries my call and says that no paper was looked up."""
    page.goto(f"{decided_server}/?page=markers&cluster=c2")
    see(page, "Call it yourself")
    page.get_by_text("Call it yourself").click()
    own = page.get_by_label("or your own label")
    own.fill("CAF")
    own.press("Enter")
    settle(page)
    page.get_by_role("button", name="Save call").click()
    see(page, "decision · overridden")

    page.goto(f"{decided_server}/?page=summary")
    see(page, "9 of 9 clusters decided")
    settle(page)
    assert page.get_by_role("button", name="Word", exact=True).count() == 0
    page.get_by_text("Freeze the report").click()
    see(page, "This goes out with your name on it.*c9: not settled")
    page.get_by_role("button", name="Confirm and make the files").click()
    see(page, "Report r1, frozen .* by Ana")
    settle(page)
    word, pdf, table = (_download(page, k) for k in _KINDS)
    assert pdf[:5] == b"%PDF-", pdf[:16]

    for name, text in (("docx", _docx_text(word)), ("pdf", _pdf_text(pdf))):
        flat = " ".join(text.split())
        for c, proposal in _CALLS.items():
            says = {"c2": f"overridden [·-] proposal {proposal}", "c9": "deferred [·-] Nobody has asked to see the supplied call"
                    }.get(c, f"accepted [·-] proposal {proposal}")
            assert re.search(f"{c}: {says}", flat), (name, c, flat[:2000])
        c2 = flat.split("c2: overridden", 1)[1].split(" c3:", 1)[0]
        assert "your call CAF" in c2, (name, c2)
        # No corpus built: the line says no lookup happened, never that it is thin.
        assert "literature not checked" in c2 and "thin" not in c2, (name, c2)

    rows = {r["cluster"]: r for r in csv.DictReader(StringIO(table.decode()))}
    assert {c: r["decision"] for c, r in rows.items()} == {
        c: {"c2": "overridden", "c9": "deferred"}.get(c, "accepted") for c in _CALLS}
    assert {r["decided_by"] for r in rows.values()} == {"Ana"} and rows["c2"]["cell_type"] == "CAF"
    assert "Mast" in _CALLS["c9"] and "Mast" not in str(rows["c9"])        # put off unseen, so the call stays out of the file
