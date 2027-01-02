"""The guide tells people what to press and which columns to write, so it is held to the program."""
import html
import re
from pathlib import Path

from panoscope.analyses import SPECS
from panoscope.core.verdict import CONFIDENCE_BANDS
from panoscope.ui import guide

_SOURCE = Path(guide.__file__).with_suffix(".html").read_text(encoding="utf-8")
_UI = "\n".join(p.read_text(encoding="utf-8") for p in Path(guide.__file__).parents[1].rglob("*.py")).replace("’", "'")


def test_it_prints_the_columns_of_every_method() -> None:
    printed = {tuple(c.strip() for c in html.unescape(m).split(",")) for m in re.findall(r"<td><code>([^<]+,[^<]+)</code></td>", _SOURCE)}
    assert printed == {tuple(s.required) for s in SPECS.values()}


def test_it_prints_the_levels_of_confidence() -> None:
    edges = [v for k, v in CONFIDENCE_BANDS.items() if k != "Low"]
    assert [float(x) for x in re.findall(r"<td>([\d.]+) or more</td>", _SOURCE)] == edges


def test_every_button_it_names_is_in_the_app() -> None:
    named = {html.unescape(b) for b in re.findall(r'<b class="ui">([^<]+)</b>', _SOURCE)} - {"c1"}
    assert named and not {b for b in named if b.replace("’", "'").lower() not in _UI.lower()}


def test_links_and_pictures_are_there_and_one_file_needs_nothing_else() -> None:
    ids = set(re.findall(r'id="(\w+)"', _SOURCE))
    assert set(re.findall(r'href="#(\w+)"', _SOURCE)) <= ids
    page = guide.standalone()
    assert "app/static" not in page and not re.search(r'src="(?!data:)', page)
