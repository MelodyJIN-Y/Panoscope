"""What only a real browser can see: script errors, layout, and whether the whole page was drawn.

``test_ui_crawl.py`` drives widgets through ``AppTest``, which renders no HTML and runs no script.
The first run of this file found a scroll script with a stray brace, which had never once worked:
the failure was in the browser, so Python raised nothing.

Marker ``browser``, deselected by default; see tests/browser/conftest.py to run it.
Each server starts on a free port, so it never collides with one the biologist is already running.
"""

from __future__ import annotations

import pytest

from tests.browser.conftest import app_env
from tests.browser.conftest import settle as _settle, unfold

pytestmark = pytest.mark.browser
PAGES = ("summary", "markers", "pathways", "contrasts", "more")


# --------------------------------------------------------------------------- #
def test_no_javascript_errors_on_any_page(server, browser) -> None:
    """The invariant that caught a feature which had never worked.

    Inline scripts fail silently: Streamlit shows nothing, Python raises nothing,
    and the only witness is the browser console.
    """
    ctx = browser.new_context(viewport={"width": 1440, "height": 900})
    page = ctx.new_page()
    errors: list[str] = []
    page.on("console", lambda m: errors.append(f"{m.type}: {m.text}")
            if m.type == "error" else None)
    page.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))

    for p in PAGES:
        page.goto(f"{server}/?page={p}")
        _settle(page)

    real = [e for e in errors if "favicon" not in e.lower()]
    ctx.close()
    assert not real, "JavaScript errors:\n  " + "\n  ".join(real[:8])


@pytest.mark.parametrize("gene", ["CD8B", "NOTAGENE", "ADIPOQ", "ERBB2,CD8B,NOTAGENE"])
def test_a_gene_in_the_url_never_takes_the_page_down(server, browser, gene: str) -> None:
    """``?m=`` is restored from the URL with no validation, and one bad value used
    to abort the whole script.

    Streamlit derives a chart's element id from its params, and the feature UMAP's
    honest fallback re-drew the cluster UMAP with the SAME figure, layout, config
    and conditionality as Row 1. So any gene with no exported expression column
    raised StreamlitDuplicateElementId -- which stops the script, losing the dot
    plot and the entire conversation below it. The documented fallback had never once
    been able to execute.

    CD8B is off-panel, ADIPOQ is on-panel with no usable signal, NOTAGENE does not
    exist, and the list mixes a real gene with both.
    """
    ctx = browser.new_context(viewport={"width": 1440, "height": 1000})
    page = ctx.new_page()
    page.goto(f"{server}/?page=markers&cluster=c1&m={gene}")
    _settle(page)
    state = page.evaluate("""() => ({
      exc: [...document.querySelectorAll("[data-testid='stException']")]
             .map(e => e.innerText.split('\\n').slice(0, 2).join(' ')),
      charts: document.querySelectorAll('.js-plotly-plot').length,
      ask: !!document.querySelector("[data-testid='stChatInput']"),
    })""")
    ctx.close()

    assert not state["exc"], f"?m={gene} raised: {state['exc']}"
    assert state["charts"] > 0, f"?m={gene} rendered no figure at all"
    # The conversation is drawn last, so it is the thing an aborted script silently
    # removes -- and its absence is how this defect stayed invisible.
    assert state["ask"], f"?m={gene} lost the conversation: the script stopped early"


@pytest.mark.parametrize("width", [1440, 1024])
def test_the_column_headings_sit_over_their_columns(server, browser, width: int) -> None:
    """Measured geometry, because every cheaper check here has been wrong.

    Three attempts at this bug shipped. The first dropped the gene name from
    non-observed rows. The second gave the header one fewer track than the rows,
    putting GLM_COEF over the gene names. The third emitted matching track COUNTS
    whose identical declaration still resolved to different WIDTHS, because a bare
    ``1fr`` is ``minmax(auto, 1fr)`` and never shrinks below its own content -- so
    "observed" rendered under the SPATIAL SPECIFICITY heading with no overlap of
    its own, and the cited biology under CAVEATS.

    Each of those passed a test comparing the ``grid-template-columns`` STRING. The
    strings were identical every time; the pixels were not. Only a browser can tell
    the difference, so this asks one.

    Tolerance is 20px. A row in a fold is indented by the fold's own 17px; the pin-button
    row carries a structural 3-8px offset because ``st.columns`` gaps at 16px while
    the grid gaps at 10px. 20px admits both and still catches a one-column slip,
    which is never smaller than a whole track (~50px).
    """
    ctx = browser.new_context(viewport={"width": width, "height": 1000})
    page = ctx.new_page()
    page.goto(f"{server}/?page=markers")
    _settle(page)
    unfold(page)
    geom = page.evaluate("""() => {
      const head = document.querySelector('.pano-sf-head');
      if (!head) return {err: 'no column header rendered'};
      const n = head.children.length;
      const left = el => Math.round(el.getBoundingClientRect().left * 10) / 10;
      const labels = [...head.children].map(c => c.innerText.trim().split('\\n')[0]);
      const heads = [...head.children].map(left);
      const rows = [...document.querySelectorAll('.pano-sf-row')];
      // A sentence under a row spans every column, so it is not one of the cells.
      const cellsOf = r => [...r.children].filter(c => !c.classList.contains('pano-sf-below'));
      const full = rows.find(r => cellsOf(r).length === n);
      const inner = rows.find(r => cellsOf(r).length === n - 1);
      // Worst overflow per column, over the header and every full-width row.
      const box = el => ({w: Math.round(el.clientWidth), sw: Math.round(el.scrollWidth)});
      const cells = [...head.children].map(box);
      for (const r of rows) {
        if (cellsOf(r).length !== n) continue;
        cellsOf(r).forEach((c, i) => {
          const b = box(c);
          if (b.sw - b.w > cells[i].sw - cells[i].w) cells[i] = b;
        });
      }
      return {labels, heads, cells, nrows: rows.length,
              full: full ? cellsOf(full).map(left) : null,
              inner: inner ? cellsOf(inner).map(left) : null};
    }""")
    ctx.close()

    assert not geom.get("err"), geom.get("err")
    assert geom["nrows"] > 0, "the markers table rendered no rows"

    bad: list[str] = []
    if geom["full"]:
        for label, h, c in zip(geom["labels"], geom["heads"], geom["full"]):
            if abs(c - h) > 20:
                bad.append(f"{label!r}: heading at {h}, content at {c} ({c - h:+.1f}px)")
    if geom["inner"]:
        for label, h, c in zip(geom["labels"][1:], geom["heads"][1:], geom["inner"]):
            if abs(c - h) > 20:
                bad.append(f"{label!r} (pin row): heading {h}, content {c} ({c - h:+.1f}px)")

    assert not bad, (
        f"column content is not under its heading at {width}px:\n  " + "\n  ".join(bad)
    )

    # ...and no cell spills INTO the next column. Checking left edges alone was not
    # enough: the first alignment fix made every track honour its fraction, which
    # aligned the origins and then let the content overflow them -- headings drawn
    # on top of the next heading, measured at 13-36px. A column that starts in the
    # right place and paints over its neighbour is not a fixed column.
    spill = [f"{label!r}: content {c['sw']}px in a {c['w']}px track"
             for label, c in zip(geom["labels"], geom["cells"])
             if c["sw"] - c["w"] > 1]
    assert not spill, (
        f"cell content overflows its column at {width}px:\n  " + "\n  ".join(spill)
    )


@pytest.mark.parametrize("width", [1440, 1024])
def test_no_horizontal_overflow(server, browser, width: int, tmp_path) -> None:
    """A page that scrolls sideways is broken in a way no assertion on text sees."""
    ctx = browser.new_context(viewport={"width": width, "height": 900})
    page = ctx.new_page()
    bad: list[str] = []
    for p in PAGES:
        page.goto(f"{server}/?page={p}")
        _settle(page)
        scroll, client = page.evaluate(
            "() => [document.documentElement.scrollWidth,"
            " document.documentElement.clientWidth]")
        page.screenshot(path=str(tmp_path / f"{p}_{width}.png"), full_page=True)
        if scroll > client + 2:
            bad.append(f"{p}: content {scroll}px > viewport {client}px")
    ctx.close()
    assert not bad, f"horizontal overflow at {width}px:\n  " + "\n  ".join(bad)


@pytest.mark.parametrize("width", [1440, 1024])
def test_no_inline_element_paints_outside_its_cell(server, browser, width: int) -> None:
    """The overflow the cell itself cannot report.

    ``test_the_column_headings_sit_over_their_columns`` checks each cell's
    ``scrollWidth`` against its ``clientWidth``, which is how the hatch pill was
    caught. It does not catch the same defect one column over: an inline-block
    whose max-content width exceeds the track PAINTS past the cell without
    extending its scroll box, so the cell reports no overflow at all and the
    cheaper check passes. ``.pano-sf-chip`` spilled "low spatial specificity"
    7.5px out of a 64px CAVEATS cell at 1024 while every existing geometry
    assertion stayed green.

    So this measures the CHILD against its cell, not the cell against itself.
    """
    ctx = browser.new_context(viewport={"width": width, "height": 1000})
    page = ctx.new_page()
    page.goto(f"{server}/?page=markers")
    _settle(page)
    spill = page.evaluate("""() => {
      const bad = [];
      const sels = ['.pano-sf-chip', '.pano-sf-prose', '.pano-sf-hatch',
                    '.pano-sf-cite', '.pano-sf-num', '.pano-sf-text',
                    '.pano-sf-dir', '.pano-sf-glyph'];
      for (const sel of sels) {
        for (const el of document.querySelectorAll(sel)) {
          const cell = el.closest('.pano-sf-cell');
          if (!cell) continue;
          const e = el.getBoundingClientRect(), c = cell.getBoundingClientRect();
          const over = Math.round((e.right - c.right) * 10) / 10;
          if (over > 0.5) bad.push(
            `${sel} +${over}px past a ${Math.round(c.width)}px cell: `
            + JSON.stringify(el.innerText.slice(0, 32)));
        }
      }
      return [...new Set(bad)];
    }""")
    ctx.close()
    assert not spill, (
        f"{len(spill)} element(s) paint outside their cell at {width}px:\n  "
        + "\n  ".join(spill))


def test_a_no_key_server_really_has_no_model_key(tmp_path) -> None:
    """The repo's .env must not hand a "no model key" server the real key."""
    import subprocess
    import sys

    from tests.conftest import PROJECT_ROOT

    out = subprocess.run(
        [sys.executable, "-c", "from panoscope.agent import loop; from panoscope.agents.models import Models;"
                               "print(loop.has_model_key(), Models().why_not()[:12])"],
        env=app_env(tmp_path), cwd=PROJECT_ROOT, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False no model key", out.stdout + out.stderr
