"""The converter: planted mistakes it must catch. ``test_load.py`` compares it with the real demo study."""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

pytest.importorskip("scipy")
from panoscope.convert import (  # noqa: E402
    CannotInspect, Confirmed, ConversionRefused, FormatMapping, convert, inspect_file, list_files,
    save_mapping, saved_mappings, standard_mapping, try_conversion,
)

WHY = "test"
AT = "2026-12-24"


@pytest.fixture
def raw(tmp_path):
    """100 cells 10 um apart in a 200 by 50 um strip, 3 genes and a control, in one wide layout."""
    d = tmp_path / "raw"
    d.mkdir()
    ids = [f"cell-{i:03d}" for i in range(100)]
    x, y = np.arange(100) % 20 * 10.0 + 5, np.arange(100) // 20 * 10.0 + 5
    pd.DataFrame({"cell_id": ids, "A": range(100), "B": 1, "NEGR1": 2, "NegControlProbe_1": 1}).to_csv(d / "counts.csv", index=False)
    pd.DataFrame({"cell_id": ids, "center_x": x, "center_y": y}).to_csv(d / "cells.csv", index=False)
    corners = [(i, x[k] + dx, y[k] + dy) for k, i in enumerate(ids) for dx, dy in ((-4, -4), (4, -4), (4, 4), (-4, 4))]
    pd.DataFrame(corners, columns=["cell_id", "vx", "vy"]).to_csv(d / "edges.csv", index=False)
    return d


def mapping(**kw):
    base = dict(
        layout="wide", units="micrometre",
        cells=dict(file="counts.csv", column="cell_id", why=WHY), genes=dict(file="counts.csv", why=WHY),
        counts=dict(file="counts.csv", why=WHY),
        positions=dict(file="cells.csv", cell_id="cell_id", x="center_x", y="center_y", why=WHY),
        controls=dict(file="counts.csv", names=["NegControlProbe_1"], why=WHY),
        omitted={"outlines": "not needed", "samples": "one section"})
    return FormatMapping.model_validate({**base, **kw})


OUTLINES = dict(omitted={"samples": "one"}, outlines=dict(file="edges.csv", cell_id="cell_id", x="vx", y="vy", why=WHY))
OK = Confirmed(genes=3, controls=1, units="micrometre", donors={"s1": "d1"})


def failed(folder, m, status="failed", **kw):
    return {c.name: c.detail for c in try_conversion(folder, m, **kw) if c.status == status}


def edit(path, fn):
    fn(pd.read_csv(path)).to_csv(path, index=False)


def test_a_good_mapping_passes(raw):
    checks = {c.name: c for c in try_conversion(raw, mapping())}
    assert not failed(raw, mapping())
    assert checks["x and y"].status == "not checked"
    assert not failed(raw, mapping(**OUTLINES))
    assert {c.name: c.status for c in try_conversion(raw, mapping(**OUTLINES))}["x and y"] == "passed"


# ---- planted mistakes ---------------------------------------------------------- #
def test_swapped_x_and_y(raw):
    swapped = dict(file="cells.csv", cell_id="cell_id", x="center_y", y="center_x", why=WHY)
    assert "swapped" in failed(raw, mapping(positions=swapped))["x and y"]
    edit(raw / "cells.csv", lambda d: d.rename(columns={"center_x": "p", "center_y": "q"}))
    m = mapping(positions={**swapped, "x": "q", "y": "p"}, **OUTLINES)
    assert "do with x and y swapped" in failed(raw, m)["x and y"]


def test_swapped_against_the_image(raw):
    tifffile = pytest.importorskip("tifffile")
    tifffile.imwrite(raw / "image.tif", np.zeros((50, 200), dtype="uint8"))
    image = dict(image=dict(file="image.tif", why=WHY), um_per_pixel=1.0)
    assert not failed(raw, mapping(**image))
    edit(raw / "cells.csv", lambda d: d.set_axis(["cell_id", "center_y", "center_x"], axis=1))
    assert "fit with x and y swapped" in failed(raw, mapping(**image))["x and y"]


@pytest.mark.parametrize("um_per_pixel", [0.108, 0.12, 0.2125])
def test_pixels_labelled_as_micrometres(raw, um_per_pixel):
    edit(raw / "cells.csv", lambda d: d.assign(center_x=d.center_x / um_per_pixel, center_y=d.center_y / um_per_pixel))
    assert "micrometres?" in failed(raw, mapping())["positions fit the units"]
    assert not failed(raw, mapping(units="pixel", um_per_pixel=um_per_pixel))


def test_controls_among_the_genes(raw):
    m = mapping(controls=None, omitted={"outlines": "x", "samples": "x", "controls": "none seen"})
    text = failed(raw, m)["no control among the genes"]
    assert "NegControlProbe_1" in text and "NEGR1" not in text


def test_two_samples_from_one_donor(raw):
    edit(raw / "cells.csv", lambda d: d.assign(sample=np.repeat(["Ann_L", "Ann_R"], 50)))
    assert "does not mention" in failed(raw, mapping())["samples and donors"]
    m = mapping(omitted={"outlines": "x"}, samples=dict(file="cells.csv", cell_id="cell_id", column="sample", why=WHY))
    said = failed(raw, m, "not checked")["samples and donors"]       # a question for a person, not a fault to work around
    assert not failed(raw, m) and "nothing says which share a donor" in said and "Ann" not in said
    assert not failed(raw, m, donors={"Ann_L": "Ann", "Ann_R": "Ann"})
    assert failed(raw, m, donors={"Ann_L": "Ann"})
    text = next(c.detail for c in try_conversion(raw, m, donors={"Ann_L": "Ann", "Ann_R": "Ann"}) if "donors" in c.name)
    assert "from one donor: S1+S2" in text
    edit(raw / "cells.csv", lambda d: d.assign(patient=np.repeat(["Ann", "Bea"], 50)))
    assert "'patient'" in failed(raw, m)["samples and donors"]
    with_donor = mapping(omitted={"outlines": "x"}, samples=dict(
        file="cells.csv", cell_id="cell_id", column="sample", donor_column="patient", why=WHY))
    assert not failed(raw, with_donor)
    # What a person says is compared by who shares a donor. The names may differ, and a refusal gives none.
    assert not failed(raw, with_donor, donors={"Ann_L": "D1", "Ann_R": "D2"})
    said = failed(raw, with_donor, donors={"Ann_L": "D1", "Ann_R": "D1"})["samples and donors"]
    assert "in another way than the files do (cells.csv: patient)" in said and "Ann" not in said and "Bea" not in said


def test_a_missing_file_or_column(raw):
    (raw / "cells.csv").unlink()
    assert "cells.csv" in failed(raw, mapping())["files"]
    assert "no column nope" in failed(raw, mapping(positions=dict(
        file="counts.csv", cell_id="cell_id", x="nope", y="B", why=WHY)))["reading"]


@pytest.mark.parametrize("name", ["cells.csv", "counts.csv"])
def test_duplicated_cell_ids(raw, name):
    edit(raw / name, lambda d: pd.concat([d, d.iloc[:1]]))
    assert name in failed(raw, mapping())["each cell once"]


def test_cells_missing_from_one_file_need_a_reason(raw):
    edit(raw / "cells.csv", lambda d: d.iloc[:90])
    assert "10 counted cells" in failed(raw, mapping())["cell ids match"]
    m = mapping(omitted={"outlines": "x", "samples": "x", "unmatched_cells": "vendor filter"})
    assert not failed(raw, m)
    assert "10 cells and" in next(c.detail for c in try_conversion(raw, m) if c.name == "nothing lost")


def test_normalised_values_are_not_counts(raw):
    edit(raw / "counts.csv", lambda d: d.assign(A=d.A / 3))
    assert "not counts" in failed(raw, mapping())["the values are what the mapping says"]
    assert not failed(raw, mapping(values="normalised"))


@pytest.mark.parametrize("bad", [
    {"omitted": {"samples": "x"}}, {"omitted": {"outlines": " ", "samples": "x"}},
    {"controls": {"file": "counts.csv", "why": WHY}}, {"controls": {"file": "counts.csv", "starts_with": [" "], "why": WHY}},
    {"units": "feet"}, {"omitted": {"outlines": "x", "samples": "x", "genes": "x"}}, {"surprise": 1},
    {"um_per_pixel": -1}])
def test_an_incomplete_mapping_is_refused(bad):
    with pytest.raises(ValidationError):
        mapping(**bad)


# ---- layouts ------------------------------------------------------------------- #
def test_long_and_h5ad_give_the_same_totals(raw):
    wide = pd.read_csv(raw / "counts.csv")
    long = wide.melt("cell_id", var_name="gene", value_name="n")
    pd.concat([long, pd.DataFrame({"cell_id": ["none"], "gene": ["A"], "n": [7]})]).to_csv(raw / "long.csv", index=False)
    m = mapping(layout="long", cells=dict(file="cells.csv", column="cell_id", why=WHY),
                genes=dict(file="long.csv", column="gene", why=WHY), counts=dict(file="long.csv", column="n", why=WHY),
                controls=dict(file="long.csv", names=["NegControlProbe_1"], why=WHY))
    assert "7 counts belong to no listed cell" in failed(raw, m)["cell ids match"]
    assert not failed(raw, m.model_copy(update={"omitted": {**m.omitted, "unmatched_cells": "outside cells"}}))

    ad = pytest.importorskip("anndata")
    pos = pd.read_csv(raw / "cells.csv")
    a = ad.AnnData(X=wide.iloc[:, 1:].to_numpy(float) / 7, obs=pd.DataFrame(index=pd.Index(wide.cell_id.astype(object))),
                   var=pd.DataFrame(index=pd.Index(list(wide.columns[1:]), dtype=object)))
    a.layers["counts"], a.obsm["spatial"] = wide.iloc[:, 1:].to_numpy(float), pos.iloc[:, 1:].to_numpy()
    a.write_h5ad(raw / "a.h5ad")
    f = dict(file="a.h5ad", why=WHY)
    h = mapping(layout="h5ad", cells={**f, "column": "obs/_index"}, genes={**f, "column": "var/_index"},
                counts={**f, "column": "layers/counts"}, controls={**f, "names": ["NegControlProbe_1"]},
                positions={**f, "cell_id": "obs/_index", "x": "obsm/spatial/0", "y": "obsm/spatial/1"})
    assert not failed(raw, h)
    assert "not counts" in failed(raw, h.model_copy(update={"counts": h.counts.model_copy(update={"column": "X"})}))[
        "the values are what the mapping says"]
    seen = inspect_file(raw, "a.h5ad")
    assert [x["whole_numbers"] for x in seen["matrices"]] == [False, True] and "cell-0" not in json.dumps(seen)


# ---- converting ---------------------------------------------------------------- #
def test_convert_writes_the_study_and_leaves_the_originals(raw, tmp_path):
    before = {p.name: p.read_bytes() for p in raw.iterdir()}
    out = tmp_path / "study"
    done = convert(raw, mapping(**OUTLINES), out, confirmed=OK, confirmed_by="R. Viewer", at=AT)
    assert {p.name: p.read_bytes() for p in raw.iterdir()} == before
    assert list(pd.read_parquet(out / "inputs/panel.parquet").gene) == ["A", "B", "NEGR1"]
    counts = pd.read_parquet(out / "inputs/counts.parquet").set_index("cell_id")
    assert counts.shape == (100, 3) and counts.to_numpy().sum() == 4950 + 100 + 200
    log = pd.read_parquet(out / "viz/expr.parquet").set_index("cell_id")
    assert log.loc["cell-007", "A"] == pytest.approx(np.log1p(7 / 10 * 1e4), rel=1e-5)
    cells = pd.read_csv(out / "viz/cells.csv")
    assert list(cells.columns) == ["cell_id", "cluster", "x", "y", "sample"] and cells.cluster.isna().all()
    record = json.loads((out / "inputs/conversion.json").read_text())
    assert record["confirmed_by"] == "R. Viewer" and record["controls"] == ["NegControlProbe_1"]
    try:
        import spatialdata as sd
    except ImportError:
        assert "spatialdata" in done.notes[0].lower()
    else:
        s = sd.read_zarr(out / "spatial.zarr")
        assert s["table"].X.sum() == 5250 and len(s["cell_outlines"]) == 100 and s["table"].obsm["controls"].sum() == 100
    with pytest.raises(ConversionRefused, match="already holds"):
        convert(raw, mapping(), out, confirmed=OK, confirmed_by="R", at=AT)


def test_no_name_of_a_donor_is_written(raw, tmp_path):
    edit(raw / "cells.csv", lambda d: d.assign(piece=np.arange(100) // 9, patient=np.where(np.arange(100) < 45, "Silva Rui", "Ann Lee")))
    m = mapping(omitted={"outlines": "Silva Rui has none"}, doubts=["Is Ann Lee one patient?"], samples=dict(
        file="cells.csv", cell_id="cell_id", column="piece", donor_column="patient", why="Ann Lee has the last pieces"))
    in_files = {str(i): "Silva Rui" if i < 5 else "Ann Lee" for i in range(12)}
    typed = {s: {"Silva Rui": "Rui", "Ann Lee": "Ann"}[who] for s, who in in_files.items()}
    for i, donors in enumerate((in_files, typed)):
        done = convert(raw, m, tmp_path / str(i), confirmed=Confirmed(3, 1, "micrometre", donors), confirmed_by="R", at=AT)
        written = [p for p in done.out.rglob("*") if p.is_file()]
        assert written and not [p for p in written for w in (b"Silva", b"Rui", b"Ann", b"Lee") if w in p.read_bytes()]
        table = pd.read_csv(done.out / "inputs" / "samples.csv", dtype=str)
        # D01 and not D1, because there could be twelve donors, and D10 would sort before D2.
        assert dict(zip(table["sample"], table["donor"])) == {s: "D02" if who == "Silva Rui" else "D01" for s, who in in_files.items()}
        record = json.loads((done.out / "inputs" / "conversion.json").read_text())
        assert record["mapping"]["samples"]["why"] == "D01 has the last pieces" and record["mapping"]["doubts"] == ["Is D01 one patient?"]
        if (store := done.out / "spatial.zarr").exists():           # it is compressed, so it has to be read
            import spatialdata as sd
            assert set(sd.read_zarr(store)["table"].obs["donor"]) == {"D01", "D02"}


@pytest.mark.parametrize("confirmed, says", [
    (Confirmed(), "number of measured genes is not confirmed"),
    (Confirmed(genes=4, controls=1, units="micrometre", donors={"s": "d"}), "confirmed as 4, but the files give 3"),
    (Confirmed(genes=3, units="micrometre", donors={"s": "d"}), "number of controls is not"),
    (Confirmed(genes=3, controls=1, units="pixel", donors={"s": "d"}), "units was confirmed as pixel"),
    (Confirmed(genes=3, controls=1, units="micrometre"), "which donor"),
])
def test_convert_needs_all_four_confirmations(raw, tmp_path, confirmed, says):
    with pytest.raises(ConversionRefused, match=says):
        convert(raw, mapping(), tmp_path / "o", confirmed=confirmed, confirmed_by="R", at=AT)
    assert not (tmp_path / "o").exists()


def test_convert_refuses_a_failed_check_no_name_and_the_source_folder(raw, tmp_path):
    for m, out, who, says in ((mapping(units="pixel", um_per_pixel=0.1), tmp_path / "o", "R", "does not pass"),
                              (mapping(), tmp_path / "o", "", "person has to confirm"),
                              (mapping(), raw / "o", "R", "outside the original")):
        with pytest.raises(ConversionRefused, match=says):
            convert(raw, m, out, confirmed=OK, confirmed_by=who, at=AT)
    assert [p.name for p in tmp_path.iterdir()] == ["raw"]


def test_an_original_that_changes_meanwhile(raw, tmp_path, monkeypatch):
    write = convert.__globals__["_write"]

    def and_meddle(*a):
        edit(raw / "cells.csv", lambda d: d.assign(center_x=d.center_x + 1))
        return write(*a)
    monkeypatch.setitem(convert.__globals__, "_write", and_meddle)
    with pytest.raises(ConversionRefused, match="changed during the conversion"):
        convert(raw, mapping(), tmp_path / "o", confirmed=OK, confirmed_by="R", at=AT)
    assert [p.name for p in tmp_path.iterdir()] == ["raw"]


def test_what_was_written_is_read_back_before_it_is_kept(raw, tmp_path, monkeypatch):
    sd = pytest.importorskip("spatialdata")
    read, write, args = sd.read_zarr, convert.__globals__["_write_matrix"], dict(confirmed=OK, confirmed_by="R", at=AT)
    with monkeypatch.context() as mp:                                    # each time, one cell gets lost
        mp.setattr(sd, "read_zarr", lambda path: {"table": read(path)["table"][:-1]})
        with pytest.raises(ConversionRefused, match="SpatialData store does not hold what was read"):
            convert(raw, mapping(), tmp_path / "o", **args)
    monkeypatch.setitem(convert.__globals__, "_write_matrix", lambda path, ids, g, x, t: write(path, ids[:-1], g, x[:-1], t))
    with pytest.raises(ConversionRefused, match="counts.parquet does not hold what was read"):
        convert(raw, mapping(), tmp_path / "o", **args)
    assert [p.name for p in tmp_path.iterdir()] == ["raw"]


# ---- looking ------------------------------------------------------------------- #
def test_inspect_shows_no_cell_and_no_sample_name(raw):
    edit(raw / "cells.csv", lambda d: d.assign(patient=np.repeat(["Ann", "Bea"], 50), note=np.repeat(["Bea", "ok"], 50),
                                               fov=1, rare=["secret"] + ["common"] * 99))
    seen = inspect_file(raw, "cells.csv")
    cols, text = {c["name"]: c for c in seen["columns"]}, json.dumps(seen)
    assert seen["rows"] == 100 and cols["cell_id"]["shape"] == ["xxxx-###"]
    assert cols["patient"]["values"] == {"S1": 50, "S2": 50}
    assert "values" not in cols["note"] and "values" not in cols["rare"]     # any text column may hold a name
    assert cols["center_x"]["range"] == "5 to 200"            # 195, rounded
    assert not [w for w in ("Ann", "Bea", "secret", "cell-0") if w in text]


def test_nothing_outside_the_folder_and_no_links(raw, tmp_path):
    (tmp_path / "secret.csv").write_text("a\n1\n")
    (raw / "link.csv").symlink_to(tmp_path / "secret.csv")
    assert [f["bytes"] for f in list_files(raw) if f["kind"] == "link (not read)"] == [0]
    for name in ("../secret.csv", str(tmp_path / "secret.csv"), "link.csv", "", "nope.csv"):
        with pytest.raises(CannotInspect):
            inspect_file(raw, name)
    (raw / "x.pkl").write_bytes(b"x")
    with pytest.raises(CannotInspect, match="not read"):
        inspect_file(raw, "x.pkl")
    assert "link" in failed(raw, mapping(positions=dict(file="link.csv", cell_id="a", x="a", y="a", why=WHY)))["files"]


def test_a_saved_mapping_is_found_for_the_same_format_only(raw, tmp_path, monkeypatch):
    monkeypatch.setenv("PANOSCOPE_DATA_ROOT", str(tmp_path / "user"))
    assert saved_mappings(raw) == []
    one, other = mapping(), mapping(values="normalised")
    assert save_mapping("strip", raw, one) == save_mapping("strip", raw, one)          # the same one is kept once
    second = save_mapping("strip", raw, other)
    assert second.name == "strip-2.json"                                               # and nothing is replaced
    for when, order in ((2, ["normalised", "counts"]), (1, ["counts", "normalised"])):
        os.utime(second.with_name("strip.json"), (1.5, 1.5))
        os.utime(second, (when, when))
        assert [m.values for m in saved_mappings(raw)] == order                        # the newest first
    with pytest.raises(ConversionRefused, match="usable name"):
        save_mapping("../x", raw, one)
    edit(raw / "counts.csv", lambda d: d.rename(columns={"A": "another_gene"}))
    assert len(saved_mappings(raw)) == 2                                               # the next panel is the same format
    edit(raw / "cells.csv", lambda d: d.assign(extra=1))
    assert saved_mappings(raw) == [] and standard_mapping(raw) is None
