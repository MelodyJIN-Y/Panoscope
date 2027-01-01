"""The prep stage: read-if-present, else the documented contract error."""
from __future__ import annotations

import pytest

from panoscope.pipeline.stages import prep


def test_noop_when_tidy_inputs_present(monkeypatch):
    # the bundled demo's tidy inputs exist -> no-op, no R invoked, no error
    def tripwire(*a, **k):
        raise AssertionError("R prep invoked although the tidy inputs are present")

    monkeypatch.setattr(prep.subprocess, "run", tripwire)
    monkeypatch.setattr(prep.shutil, "which", tripwire)
    assert prep.run_prep() is None


def test_contract_error_when_inputs_absent_and_no_r(monkeypatch):
    # a dataset with no tidy inputs and no Rscript on PATH -> explicit contract error
    monkeypatch.setattr(prep.shutil, "which", lambda _name: None)
    with pytest.raises(FileNotFoundError, match="an_unprepared_dataset_123 cannot be built yet") as said:
        prep.run_prep("an_unprepared_dataset_123")
    assert str(prep._inputs_dir("an_unprepared_dataset_123")) not in str(said.value) and "scripts/" not in str(said.value)
