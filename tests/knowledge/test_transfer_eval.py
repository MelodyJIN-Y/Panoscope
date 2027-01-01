"""The committed transfer result is what the harness gives, with nothing wrongly applied."""
from __future__ import annotations

import json

from evals.memory_transfer import harness


def test_the_transfer_result_is_current():
    got = harness.run()
    assert got == json.loads((harness.HERE / "results.json").read_text(encoding="utf-8"))
    assert got["counts"]["wrongly applied"] == 0
    for r in got["rows"]:                    # the pages go by the same rule: with what is different or missing, or not at all
        assert not r["on_pages"] if r["got"] == "does_not_apply" else r["on_pages"].endswith(r["reason"]) or r["got"] == "applies" \
            or r["differs"] == "tissue" and not r["on_pages"], r
    pairs = {(r["differs"], r["pair"]) for r in got["rows"]}
    for kind in ("tissue", "panel", "species", "fixation"):
        assert sum(d == kind for d, _p in pairs) >= 2
