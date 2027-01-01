import pytest

from panoscope.agents.desk import Desk
from panoscope.agents.evidence import Book
from panoscope.cases.bench import Bench, now
from panoscope.cases.store import Case
from panoscope.data.study import Study


@pytest.fixture(scope="session")
def _shared():
    study = Study.open("xenium_hbreast_sample1")
    book = Book(study)
    return study, book, Bench(study, book)


@pytest.fixture
def desks(_shared, tmp_path, monkeypatch):
    """A maker of desks on the demo study, with cases kept in a temporary folder."""
    monkeypatch.setattr("panoscope.cases.store.context_dir", lambda: tmp_path)
    study, shared, bench = _shared
    shared._added.clear()

    def make(role, subject="c8", hidden=("c8",), case=True, analysis="marker-analysis", **kw):
        book = shared.for_reader(hidden)
        c = None
        if case and subject:
            c = Case.latest(study.id, subject, analysis) or Case.open_new(
                study.id, subject, analysis, evidence=book.fingerprint, at=now(), by="code")
        return Desk(role, study, book, _on(bench, book), analysis, subject, c, **kw)
    return make


def _on(bench, book):
    """The shared bench (its tables are slow to read), answering from this reader's book."""
    import copy
    b = copy.copy(bench)
    b.book = book
    return b
