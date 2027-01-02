"""The ``panoscope`` console script.

Four verbs, so four concerns worth a test: the study id resolves in the documented
order, ``explain`` prints the stored numbers and nothing else, ``doctor`` never leaks
a credential, and ``run`` launches *this* interpreter's Streamlit rather than
whatever is first on PATH. ``build`` is covered by ``test_pipeline.py``; the test
here only pins that the verb forwards its arguments.
"""

from __future__ import annotations

import json
import re
import shlex
import shutil
import sys
import tomllib
from pathlib import Path

import pandas as pd
import pytest

from panoscope import cli
from panoscope.data import layout
from tests.conftest import apart

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _run(*argv: str) -> int:
    return cli.main(list(argv))


# --------------------------------------------------------------------------- #
# packaging
# --------------------------------------------------------------------------- #
def test_console_script_points_at_this_module():
    """A typo here is only discovered by a user, after an install."""
    pyproject = tomllib.loads((PROJECT_ROOT / "pyproject.toml").read_text("utf-8"))
    assert pyproject["project"]["scripts"]["panoscope"] == "panoscope.cli:main"
    assert pyproject["project"]["requires-python"] == ">=3.11"  # types/ uses StrEnum


def test_runtime_package_data_is_inside_the_package():
    """skills/ and assets/ must live under panoscope/ or they vanish in site-packages.

    Name-agnostic on purpose: the invariant is that the runtime-read files sit inside
    the installed package, not what the skills happen to be called this week.
    """
    pkg = Path(cli.__file__).resolve().parent
    assert list(pkg.glob("skills/*/SKILL.md")), f"no SKILL.md under {pkg / 'skills'}"
    assert (pkg / "assets" / "panoscope_logo.png").is_file()


# --------------------------------------------------------------------------- #
# study resolution
# --------------------------------------------------------------------------- #
def test_study_id_prefers_the_flag_then_the_env(monkeypatch, demo_id, mini_id):
    monkeypatch.setenv(layout.ENV_STUDY, mini_id)
    assert cli._resolve_study_id(demo_id) == demo_id
    assert cli._resolve_study_id(None) == mini_id


def test_study_id_with_nothing_to_go_on_names_what_is_available(monkeypatch, tmp_path):
    monkeypatch.delenv(layout.ENV_STUDY, raising=False)
    monkeypatch.setenv(layout.ENV_DATA_ROOT, str(tmp_path))
    layout.clear_cache()
    with pytest.raises(SystemExit) as exc:
        cli._resolve_study_id(None)
    assert "--study" in str(exc.value)
    layout.clear_cache()


@pytest.fixture
def at_home(monkeypatch, tmp_path, datasets_root, mini_id):
    """A person's own study, "mine", where the app and ``panoscope load`` put it, seen from a folder that holds nothing."""
    shutil.copytree(datasets_root / mini_id, tmp_path / "home" / ".panoscope" / "data" / "studies" / "mine")
    (tmp_path / "work").mkdir()
    monkeypatch.chdir(tmp_path / "work")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    for name in (layout.ENV_DATA_ROOT, layout.ENV_STUDY, "PANOSCOPE_USER"):
        monkeypatch.setenv(name, "x")                # so that whatever the command sets is taken back afterwards
        monkeypatch.delenv(name)
    layout.clear_cache()
    yield tmp_path / "work"
    layout.clear_cache()


def test_every_verb_finds_a_study_where_it_was_loaded_to(at_home, monkeypatch, capsys):
    assert _run("explain", "c1", "--study", "mine") == 0
    assert _run("doctor") == 0
    assert re.search(r"^  mine +3 units", capsys.readouterr().out, re.M)
    seen = {}
    monkeypatch.setattr(cli.subprocess, "call", lambda cmd, env=None: seen.update(env=env) or 0)
    assert _run("run", "--study", "mine") == 0
    assert seen["env"][layout.ENV_STUDY] == "mine" and layout.ENV_DATA_ROOT not in seen["env"]
    with pytest.raises(SystemExit, match="No study called nope. There are: .*mine"):
        _run("run", "--study", "nope")
    assert layout.known_studies()[-1][1] == "mine" and layout.resolve_data_root() != layout.root_of("mine")   # nothing stays open


def test_the_env_file_of_the_folder_is_read_before_anything_else(at_home, monkeypatch, capsys):
    from panoscope.agent import config as cfg

    (at_home / ".env").write_text("PANOSCOPE_DATASET=mine\nPANOSCOPE_USER=R. Viewer\n")
    monkeypatch.setattr(sys, "argv", ["panoscope", "explain", "c1"])
    assert cli.main() == 0 and "c1" in capsys.readouterr().out
    assert cfg.actor() == "R. Viewer"


def test_a_build_that_is_refused_says_why_in_a_sentence(at_home):
    study = layout.root_of("mine") / "studies" / "mine"
    (study / "inputs" / "markers_top.csv").write_text("a,b\n1,2\n")
    with pytest.raises(SystemExit, match="mine was not built"):
        _run("build", "--study", "mine")


def test_the_readmes_steps_by_hand_give_a_study_that_builds(monkeypatch, tmp_path, datasets_root, demo_id):
    """They left out the manifest, so the build that they end with was refused."""
    readme = (PROJECT_ROOT / "README.md").read_text("utf-8")
    step = readme.partition("By hand, put the tables in")[2].partition("\n## ")[0]
    assert "`data/studies/<id>/manifest.json`" in step and "`panel.parquet` (a column `gene`)" in step
    study = tmp_path / "studies" / "mine"
    (study / "inputs").mkdir(parents=True)
    shutil.copyfile(datasets_root / demo_id / "inputs" / "markers_top.csv", study / "inputs" / "markers_top.csv")
    pd.read_parquet(datasets_root / demo_id / "inputs" / "panel.parquet")[["gene"]].to_parquet(study / "inputs" / "panel.parquet")
    (study / "manifest.json").write_text(re.search(r"```json\n(.+?)```", step, re.S)[1].replace("<id>", "mine"))
    monkeypatch.setenv(layout.ENV_DATA_ROOT, str(tmp_path))
    layout.clear_cache()
    assert _run(*shlex.split(re.search(r"`panoscope (build [^`]+)`", step)[1].replace("<id>", "mine"))) == 0
    assert (study / "interp" / "clusters" / "c1.json").is_file()
    layout.clear_cache()


# --------------------------------------------------------------------------- #
# explain
# --------------------------------------------------------------------------- #
def test_explain_prints_the_stored_numbers(capsys, demo_id, datasets_root):
    stored = json.loads(
        (datasets_root / demo_id / "interp" / "clusters" / "c9.json").read_text("utf-8")
    )
    assert _run("explain", "c9", "--study", demo_id, "--reveal") == 0
    out = capsys.readouterr().out

    assert stored["cell_type"] in out
    assert stored["confidence"] in out
    assert f"verify        {str(stored['verify']).upper()}" in out
    for ev in stored["evidence"]:
        assert ev["gene"] in out
        assert f"{ev['glm_coef']:.3f}" in out
    # The never-measured count is stated, never implied by a blank. It is the
    # RECORD's count and not the v1 file's: the v1 view carries only the panel-frame
    # refusals (core/compat.V1_UNREPRESENTABLE), so the two deliberately differ --
    # and every gene the v1 file DOES call off-panel must be named as such here.
    assert re.search(r"never measured \(\d+\) . absence is NOT evidence", out)
    for note in stored["offpanel_notes"]:
        assert f"- {note['gene']}: outside panel:" in out


def test_explain_does_not_call_a_gene_unmeasured_that_the_analysis_left_out(capsys, demo_id):
    """The instrument read CD3D, and the results supplied do not cover it."""
    assert _run("explain", "c5", "--study", demo_id, "--reveal") == 0
    out = capsys.readouterr().out
    left, never = out.split("measured, but left out of this analysis (1)")[1].split("never measured (0)")
    assert "- CD3D: outside panel:" in left and "- CD3D" not in never
    assert "never_measured is also the code of a gene given to no cluster or left out of this analysis" in out


def test_explain_json_is_the_record_verbatim(capsys, demo_id, datasets_root):
    assert _run("explain", "c1", "--study", demo_id, "--json", "--reveal") == 0
    emitted = json.loads(capsys.readouterr().out)
    stored = json.loads(
        (datasets_root / demo_id / "interp" / "clusters" / "c1.json").read_text("utf-8")
    )
    assert emitted == stored


@pytest.mark.req("ARCH-18-04")
def test_explain_gives_nothing_away_of_a_call_nobody_has_asked_to_see(capsys, demo_id, monkeypatch):
    """With the calls of two clusters swapped the text stays as it was, so nothing in it comes from the call. ``--reveal``
    is on record, as a tap on the page is."""
    from panoscope.cases.store import Case
    from panoscope.data import study as studies

    def told(*flags: str) -> str:
        assert _run("explain", "c8", "--study", demo_id, *flags) == 0
        return capsys.readouterr().out

    before = told()
    assert "Nobody has asked to see the supplied call" in before and "Add --reveal" in before
    assert "TCL1A      glm_coef=1.878" in before                    # what the method measured is still there
    labels = studies.Study.open(demo_id).unit_labels
    with monkeypatch.context() as m:
        m.setattr(studies, "_unit_labels", lambda _study: labels | {"c8": labels["c9"], "c9": labels["c8"]})
        assert told() == before
    for form in ("--json", "--record"):
        with pytest.raises(SystemExit, match="Nobody has asked to see .* c8.* --reveal"):
            told(form)
    assert not Case.all(demo_id)                                    # reading it this way is not asking

    shown = told("--reveal")
    assert "c8 \u2014 Dendritic" in shown and "band          Medium-High" in shown
    (asked,) = Case.latest(demo_id, "c8", "marker-analysis").of("revealed")
    assert asked.by == "biologist" and "panoscope explain --reveal" in asked.data["how"]
    assert told() == shown                                          # asked for once, it stays on show


def test_explain_says_so_when_a_study_cannot_keep_who_asked(monkeypatch, tmp_path, datasets_root, demo_id):
    """The Finder calls a copy "s copy", and no case can be kept under that name. This ended in a traceback."""
    shutil.copytree(datasets_root / demo_id, tmp_path / "studies" / "s copy")
    monkeypatch.setenv(layout.ENV_DATA_ROOT, str(tmp_path))
    layout.clear_cache()
    with pytest.raises(SystemExit, match="'s copy' needs another name"):
        _run("explain", "c1", "--study", "s copy")
    layout.clear_cache()


def test_explain_on_an_unknown_unit_lists_the_units_that_exist(demo_id):
    with pytest.raises(SystemExit) as exc:
        _run("explain", "c99", "--study", demo_id)
    message = str(exc.value)
    assert "c99" in message and "c1" in message


# --------------------------------------------------------------------------- #
# doctor
# --------------------------------------------------------------------------- #
@pytest.mark.req("CLAUDE-CMP-01")
def test_doctor_reports_presence_but_never_the_secret(tmp_path, capsys, monkeypatch):
    secret = "sk-ant-NOTAREALKEY-0123456789"
    monkeypatch.setenv("ANTHROPIC_API_KEY", secret)
    monkeypatch.delenv("NCBI_API_KEY", raising=False)
    # Run from a directory with no .env. ``doctor`` now loads one before reporting,
    # because the agent does -- it used to print "absent" for every key one line
    # above its own ".env in cwd: present", on a machine where the app would go
    # live. This test passed only because of that defect, so it has to stop
    # reading the developer's real .env to keep meaning what it says.
    monkeypatch.chdir(tmp_path)

    assert _run("doctor") == 0
    out = capsys.readouterr().out

    assert "ANTHROPIC_API_KEY    present" in out
    assert "NCBI_API_KEY         absent" in out
    # Not the value, and not a prefix of it either.
    assert secret not in out
    for n in range(4, len(secret)):
        assert secret[:n] not in out


def test_doctor_reports_resolved_paths_and_studies(capsys, demo_id):
    assert _run("doctor") == 0
    out = capsys.readouterr().out
    assert str(layout.resolve_data_root()) in out
    assert demo_id in out
    assert "pandas=" in out


# --------------------------------------------------------------------------- #
# run / build
# --------------------------------------------------------------------------- #
def test_run_launches_streamlit_in_this_interpreter(monkeypatch, demo_id):
    seen: dict = {}

    def fake_call(cmd, env=None):
        seen["cmd"] = cmd
        seen["env"] = env
        return 0

    monkeypatch.setattr(cli.subprocess, "call", fake_call)
    assert _run("run", "--study", demo_id) == 0

    cmd = seen["cmd"]
    assert cmd[:4] == [sys.executable, "-m", "streamlit", "run"]
    assert Path(cmd[4]) == Path(cli.__file__).resolve().parent / "app.py"
    assert seen["env"][layout.ENV_STUDY] == demo_id
    beside = tomllib.loads((Path(cmd[4]).parent / ".streamlit" / "config.toml").read_text(encoding="utf-8"))
    assert beside["server"]["showEmailPrompt"] is False      # or the first start waits in the terminal for an e-mail address


def test_build_forwards_the_study_and_the_notes_flag(monkeypatch, tmp_path, demo_id):
    import panoscope.pipeline.run as pipeline_run

    seen: dict = {}

    def fake_run(dataset_id=None, root=None, notes=False):
        seen.update(dataset_id=dataset_id, notes=notes)
        return tmp_path

    monkeypatch.setattr(pipeline_run, "run", fake_run)
    assert _run("build", "--study", demo_id, "--notes") == 0
    assert seen == {"dataset_id": demo_id, "notes": True}


def test_explain_refuses_a_store_with_no_capability_frame(tmp_path, demo_id) -> None:
    """``explain`` BUILDS the record, so a missing frame makes it smaller, not absent.

    With the panel removed, ``build`` refuses and names the file, while
    ``explain`` printed a complete-looking record -- "band Very High", "verify
    FALSE" -- and a frames line carrying detect/annotation/clusters and no panel
    at all. The panel-absence rule rests on that frame, and CLAUDE.md documents
    this command as the way to read the interpretation record.

    Run as a SUBPROCESS, which is how the command is invoked and the only way to
    get a clean read: in-process, first-party lru_caches hold the frame resolved
    by an earlier test in this file, so the same assertion passed in isolation
    and failed in file order.
    """
    import os
    import shutil
    import sys

    root = tmp_path / "data"
    shutil.copytree(layout.resolve_data_root(), root)
    removed = []
    for rel in (("studies", demo_id, "inputs", "panel.parquet"),
                ("panels", "panel.parquet")):
        panel = root.joinpath(*rel)
        if panel.is_file():
            panel.rename(panel.with_suffix(".parquet.bak"))
            removed.append(panel.name)
    assert removed, "the fixture store has no panel to remove"

    env = {**os.environ, "PANOSCOPE_DATA_ROOT": str(root)}
    done = apart([sys.executable, "-m", "panoscope.cli", "explain", "c1", "--study", demo_id, "--reveal"], env=env)
    output = done.stdout + done.stderr

    assert done.returncode != 0, f"explain rendered a record anyway:\n{output[:600]}"
    assert "panel.parquet" in output, output[:600]
    assert "band" not in done.stdout.lower(), (
        f"a band was printed for a store with no capability frame:\n{done.stdout[:400]}")

    # ...and the healthy store still renders.
    ok = apart([sys.executable, "-m", "panoscope.cli", "explain", "c1", "--study", demo_id, "--reveal"])
    assert ok.returncode == 0, ok.stdout + ok.stderr
    assert "band" in ok.stdout.lower()


# --------------------------------------------------------------------------- #
# case, audit
# --------------------------------------------------------------------------- #
def test_a_case_is_listed_shown_and_repeated_without_a_model(capsys, app_tree, demo_id, monkeypatch):
    from panoscope.agents.models import Models
    from panoscope.cases.session import Session
    from panoscope.data.study import Study

    s = Session(Study.open(demo_id), Models(lambda *a: pytest.fail("a model was asked for")), by="Ana")
    c = s.case("c8")
    c.explain("B cells", False, "x", ["TCL1A@c8"], "investigator", "2026-12-24T00:00:00+00:00")
    asked = {"unit": "c8", "rival": "B_Cells"}
    c.predict("e1", "rival_markers", asked, "supports", "investigator", "2026-12-24T00:00:00+00:00")
    s.bench.run(c, "rival_markers", asked, "code")
    assert _run("case", "list", "--study", demo_id) == 0 and c.id in capsys.readouterr().out
    assert _run("case", "list", "--study", "demo_mini") == 0 and "no case has been opened yet" in capsys.readouterr().out
    assert _run("case", "show", c.id, "--study", demo_id) == 0
    said = capsys.readouterr().out
    assert "e1 B cells" in said and "The supplied label for c8" not in said
    assert _run("case", "recheck", c.id, "--study", demo_id) == 0 and "came out the same" in capsys.readouterr().out
    c.path.write_text(c.path.read_text().replace("argues_against", "supports", 1))
    assert _run("case", "recheck", c.id, "--study", demo_id) == 1 and "was changed or taken out after it was written" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="no case"):
        _run("case", "show", "marker-analysis--c1--009", "--study", demo_id)

    c = s.decide("c5", "override", label="NK cells", basis="our stain")
    listed = app_tree / demo_id / "interp" / "review_state.json"
    listed.write_text(listed.read_text("utf-8").replace("NK cells", "T cells"), "utf-8")
    assert _run("case", "list", "--study", demo_id) == 0 and "c5: the decision in use is not the one that was signed" in capsys.readouterr().out
    assert _run("case", "recheck", c.id, "--study", demo_id) == 1 and "c5: the decision in use is not the one" in capsys.readouterr().out
    seals = c.path.with_name("signed.jsonl")
    seals.write_text('{"cut\n' + seals.read_text("utf-8"), "utf-8")
    with pytest.raises(SystemExit, match="line 1 of .*signed.jsonl cannot be read"):
        _run("case", "list", "--study", demo_id)


def test_a_package_can_be_written_from_its_help_and_the_plan(capsys, tmp_path):
    """A team without the source has these two: the format, printed from the one place that holds it, and an example."""
    from panoscope import results
    from panoscope.analyses import ANALYSES, SPECS
    from tests.analyses.planted import planted, written

    with pytest.raises(SystemExit) as done:
        cli.main(["results", "check", "--help"])
    help_ = capsys.readouterr().out
    assert done.value.code == 0 and results.package.__doc__ in help_
    assert not [x for x in (*results.package._REQUIRED, *ANALYSES, *SPECS) if x not in help_]

    plan = (Path(__file__).parents[1] / "docs" / "project-plan.md").read_text(encoding="utf-8")
    example = re.search(r"```json\n(.*?)```", plan, re.S)[1]
    made = planted("markers_findmarkers", [{"gene": "ERBB2", "cluster": "1", "avg_log2FC": 1.5}], genes=("ERBB2",),
                   groups=[{"sample": "s1", "donor": "d1"}])
    folder = written(tmp_path / "package", made, "")
    (folder / "package.json").write_text(example)
    assert results.check(folder) == ()


def test_audit_prints_what_the_panel_would_miss(capsys, demo_id):
    assert _run("audit", "--study", demo_id) == 0
    assert "280 genes" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="gene list with --panel"):
        _run("audit", "--tissue", "skin")


def test_the_readmes_audit_of_a_new_panel_also_speaks_of_programs(capsys, demo_id, tmp_path):
    """The study's own gene-set result covers its own panel only, so the command has to be given the gene sets."""
    line = re.search(r"^panoscope (audit --panel .+?) +#", (PROJECT_ROOT / "README.md").read_text("utf-8"), re.M)[1]
    (tmp_path / "genes.csv").write_text("EPCAM\nCD3E\nLYZ\nKRT8\n")
    (tmp_path / "sets.gmt").write_text("ADHESION\tna\tEPCAM\tCDH1\tKRT8\n")
    for given in ("genes.csv", "sets.gmt"):
        line = line.replace(given, str(tmp_path / given))
    assert _run(*shlex.split(line.replace("<id>", demo_id))) == 0
    out = capsys.readouterr().out
    assert "**ADHESION**: 2 of 3 genes usable; needs 1 more, from CDH1." in out and "No gene sets were given" not in out
    assert "`--gene-sets sets.gmt`" in (PROJECT_ROOT / "docs" / "analysis-skills.md").read_text("utf-8")
