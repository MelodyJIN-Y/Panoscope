"""Landing + upload front door (demo onboarding).

A two-step gate the app shows before the dashboard:

1. **Landing** — brand, one-line pitch, the three things that make Panoscope
   different, and a "Get started" call to action.
2. **Upload** — a folder path box. Panoscope links a results folder's files into
   a study under the user data root, recognises each through the method registry,
   shows the §6.4 intake checklist, asks only what is missing, and builds the study
   deterministically (``pipeline.run``) for this session. A folder of raw data is
   converted first (``raw_folder``) and then goes the same way. "Explore the demo"
   opens the bundled precomputed study instead.
"""
from __future__ import annotations

import base64
import csv
import hashlib
import json
import re
import shutil
from pathlib import Path

import pandas as pd
import streamlit as st

from panoscope import methods, panel_audit, platforms
from panoscope.agent import config as cfg
from panoscope.agent import intake
from panoscope.agent import loop as agent_loop
from panoscope.convert.load import called, name_clusters
from panoscope.data import layout
from panoscope.data import study as study_mod
from panoscope.data.study import Study
from panoscope.platforms.base import CLUSTERING_MODES
from panoscope.platforms.xenium import UnreadableStoreFile, is_control_probe
from panoscope.reference import sources as ref_sources
from panoscope.reference import view as ref_view
from panoscope.reference.gene_names import symbol_for
from panoscope.types.contracts import UndeclaredClustering

from panoscope.agent import profile as agent_profile
from panoscope.ui import guide, nav, papers, raw_folder, state


# --------------------------------------------------------------------------- #
# Navigation — each onboarding screen has its own dedicated ?page= name
# --------------------------------------------------------------------------- #
def _nav(page: str) -> None:
    """Navigate to a named page (session + URL, as app.py does) and rerun."""
    nav.set_page(page)
    st.rerun()


# --------------------------------------------------------------------------- #
# Styles
# --------------------------------------------------------------------------- #
def _css() -> None:
    st.markdown(
        """
<style>
/* hide Streamlit chrome + heading anchor links on the onboarding screens */
header[data-testid="stHeader"], #MainMenu, footer { display:none !important; }
.pano-ob h1 a, .pano-ob h2 a, [data-testid="stHeaderActionElements"],
h1 a.anchor-link, h2 a.anchor-link { display:none !important; }
.stApp [data-testid="stAppViewContainer"]{ background: var(--bg); }
.block-container{ max-width: 1060px !important; padding-top: 2.6rem !important; }

.pano-ob-atmos{
  position:fixed; inset:0; z-index:0; pointer-events:none;
  background:
    radial-gradient(1100px 520px at 50% -8%, var(--accent-soft) 0%, rgba(235,245,246,0) 60%),
    radial-gradient(700px 380px at 88% 12%, rgba(15,123,135,.06) 0%, rgba(15,123,135,0) 70%);
}
.pano-ob{ position:relative; z-index:1; }

/* ---- hero ---- */
.pano-ob-brand{ display:flex; align-items:center; gap:.6rem; margin-bottom:2.2rem; }
.pano-ob-brand img{ height:30px; width:auto; }
.pano-ob-brand .nm{ font-family:var(--sans); font-weight:700; letter-spacing:-.01em; font-size:1.05rem; color:var(--ink); }
.pano-ob-kicker{
  display:inline-flex; align-items:center; gap:.5rem; font-family:var(--mono);
  font-size:.72rem; letter-spacing:.12em; text-transform:uppercase; color:var(--accent);
  background:var(--accent-soft); border:1px solid rgba(15,123,135,.18);
  padding:.34rem .7rem; border-radius:999px; margin-bottom:1.1rem;
}
.pano-ob-h1{
  font-family:var(--sans); font-weight:760; color:var(--ink); letter-spacing:-.025em;
  font-size:clamp(2rem, 1.1rem + 2.3vw, 2.85rem); line-height:1.06; margin:.15rem 0 .9rem 0; max-width:15ch;
  text-wrap:balance;
}
.pano-ob-h1 .accent{ color:var(--accent); }
.pano-ob-lead{
  font-family:var(--sans); color:var(--muted); font-size:1rem; line-height:1.55;
  max-width:48ch; margin:0 0 1.6rem 0; text-wrap:pretty;
}
.pano-ob-feats{ display:flex; flex-direction:column; gap:.5rem; margin:0 0 1.9rem 0; max-width:430px; align-items:flex-start; }
.pano-ob-feat{
  font-family:var(--sans); font-size:.82rem; color:var(--ink);
  background:var(--paper); border:1px solid var(--hair); border-radius:10px;
  padding:.5rem .8rem; box-shadow:0 1px 2px rgba(22,27,32,.04);
}
.pano-ob-feat b{ color:var(--accent); font-weight:650; }

/* ---- hero visual (right column): cell-map panel + floating example card ---- */
.pano-hero-vis{ position:relative; width:100%; max-width:396px; margin:0 0 1rem auto; }
.pano-hero-svg{
  width:100%; height:auto; display:block; border:1px solid var(--hair); border-radius:20px;
  background:var(--paper); box-shadow:0 26px 60px rgba(15,123,135,.12), 0 4px 16px rgba(22,27,32,.05);
}
.pano-hero-card{
  position:absolute; right:-10px; bottom:-18px; width:236px; background:var(--paper);
  border:1px solid var(--hair); border-radius:14px; padding:.8rem .9rem;
  box-shadow:0 18px 40px rgba(22,27,32,.14); font-variant-numeric:tabular-nums;
}
.pano-hc-top{ display:flex; align-items:center; justify-content:space-between; margin-bottom:.6rem; }
.pano-hc-id{ font-family:var(--sans); font-weight:700; color:var(--ink); font-size:.92rem; letter-spacing:-.01em; }
.pano-hc-id b{ color:var(--accent); }
.pano-hc-band{
  font-family:var(--sans); font-weight:650; font-size:.64rem; color:#fff; background:var(--accent);
  padding:.18rem .5rem; border-radius:999px; letter-spacing:.02em;
}
.pano-hc-row{
  display:flex; align-items:center; justify-content:space-between;
  font-family:var(--mono); font-size:.72rem; padding:.17rem 0;
}
.pano-hc-row .g{ color:var(--muted); } .pano-hc-row .v{ color:var(--ink); }
.pano-hc-row.off .v{ color:var(--absent); }
.pano-hc-cite{
  margin-top:.5rem; padding-top:.46rem; border-top:1px solid var(--hair2);
  font-family:var(--mono); font-size:.68rem; color:var(--accent);
}

/* ---- upload heading ---- */
.pano-ob-step{ font-family:var(--mono); font-size:.72rem; letter-spacing:.14em; text-transform:uppercase; color:var(--faint); margin-bottom:.5rem; }
.pano-ob-h2{ font-family:var(--sans); font-weight:720; color:var(--ink); letter-spacing:-.02em; font-size:1.7rem; margin:0 0 .5rem 0; }
.pano-ob-sub{ font-family:var(--sans); color:var(--muted); font-size:.96rem; margin:0 0 1.6rem 0; }
.pano-ob-card-h{ font-family:var(--sans); font-weight:650; color:var(--ink); font-size:.9rem; margin:.2rem 0 .15rem 0; min-height:1.3em; }
.pano-ob-card-d{ font-family:var(--sans); color:var(--faint); font-size:.78rem; line-height:1.4; margin:0 0 .55rem 0; min-height:2.6em; }

/* research-focus input styled to match the dropzone cards (onboarding CSS only
   loads on these screens, so a broad stTextArea selector is safe here) */
[data-testid="stTextArea"] > div{
  background:var(--paper) !important; border:1.5px solid var(--hair) !important; border-radius:12px !important;
}
[data-testid="stTextArea"] > div:focus-within{
  border-color:var(--accent) !important; box-shadow:0 0 0 3px var(--accent-soft) !important;
}
[data-testid="stTextArea"] textarea{
  background:transparent !important; font-family:var(--sans) !important; color:var(--ink) !important;
  font-size:.9rem !important; resize:none !important; padding:.15rem .35rem !important;
}
[data-testid="stTextArea"] textarea::placeholder{ color:var(--faint) !important; }

.pano-ob-note{ font-family:var(--sans); color:var(--faint); font-size:.78rem; margin-top:1.1rem; }
.pano-ob-note b{ color:var(--muted); }

/* CTA buttons within the onboarding wrapper */
.st-key-pano_ob_cta .stButton>button, .st-key-pano_ob_go .stButton>button{
  background:var(--accent); color:#fff; border:none; border-radius:12px;
  font-family:var(--sans); font-weight:650; font-size:.98rem; padding:.72rem 1.4rem;
  box-shadow:0 6px 16px rgba(15,123,135,.22);
  transition:transform .2s cubic-bezier(.16,1,.3,1), box-shadow .2s ease;
}
.st-key-pano_ob_cta .stButton>button:hover, .st-key-pano_ob_go .stButton>button:hover{
  transform:translateY(-1px); box-shadow:0 12px 26px rgba(15,123,135,.30);
}
.st-key-pano_ob_cta .stButton>button:active, .st-key-pano_ob_go .stButton>button:active{
  transform:translateY(0) scale(.985); box-shadow:0 4px 12px rgba(15,123,135,.24);
}
.st-key-pano_ob_cta .stButton>button:focus-visible, .st-key-pano_ob_go .stButton>button:focus-visible{
  outline:none; box-shadow:0 0 0 3px var(--accent-soft), 0 0 0 4px var(--accent);
}
.st-key-pano_ob_skip .stButton>button{
  background:transparent; color:var(--faint); border:none; font-family:var(--sans);
  font-size:.82rem; padding:.4rem .2rem; box-shadow:none; transition:color .2s ease;
}
.st-key-pano_ob_skip .stButton>button:hover{ color:var(--accent); }

/* honor reduced-motion (taste-skill requirement) */
@media (prefers-reduced-motion: reduce){
  .st-key-pano_ob_cta .stButton>button, .st-key-pano_ob_go .stButton>button,
  .st-key-pano_ob_skip .stButton>button{ transition:none !important; }
  .st-key-pano_ob_cta .stButton>button:hover, .st-key-pano_ob_go .stButton>button:hover{ transform:none !important; }
}
</style>
""",
        unsafe_allow_html=True,
    )


# --------------------------------------------------------------------------- #
# Screens
# --------------------------------------------------------------------------- #
_HERO_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 360 360">'
    '<defs>'
    '<pattern id="pc" width="15" height="15" patternUnits="userSpaceOnUse">'
    '<circle cx="3" cy="3" r="1.3" fill="#DDE3E5"/></pattern>'
    '<radialGradient id="pg" cx="50%" cy="50%" r="50%">'
    '<stop offset="0%" stop-color="#0F7B87" stop-opacity="0.18"/>'
    '<stop offset="100%" stop-color="#0F7B87" stop-opacity="0"/></radialGradient>'
    '</defs>'
    '<rect width="360" height="360" rx="22" fill="#FFFFFF"/>'
    '<rect width="360" height="360" rx="22" fill="url(#pc)" opacity="0.55"/>'
    '<circle cx="258" cy="118" r="50" fill="#5FA7AE" opacity="0.13"/>'
    '<circle cx="252" cy="268" r="58" fill="#2E8C97" opacity="0.11"/>'
    '<circle cx="126" cy="160" r="94" fill="url(#pg)"/>'
    '<g fill="#0F7B87">'
    '<circle cx="100" cy="130" r="4"/><circle cx="120" cy="120" r="4.4"/><circle cx="140" cy="132" r="4"/>'
    '<circle cx="112" cy="150" r="4.6"/><circle cx="132" cy="158" r="5"/><circle cx="152" cy="150" r="4.2"/>'
    '<circle cx="98" cy="162" r="4"/><circle cx="118" cy="178" r="4.4"/><circle cx="142" cy="182" r="4"/>'
    '<circle cx="160" cy="168" r="4"/><circle cx="128" cy="140" r="4.2"/><circle cx="150" cy="128" r="3.8"/>'
    '<circle cx="106" cy="182" r="3.8"/><circle cx="134" cy="196" r="4"/><circle cx="90" cy="146" r="3.6"/>'
    '<circle cx="166" cy="146" r="3.8"/></g>'
    '<circle cx="128" cy="158" r="62" fill="none" stroke="#0F7B87" stroke-width="1.4" '
    'stroke-dasharray="5 5" opacity="0.7"/>'
    '<text x="128" y="86" text-anchor="middle" font-family="ui-monospace, monospace" '
    'font-size="12" font-weight="700" fill="#0F7B87">cluster X</text>'
    '</svg>'
)


def _hero_visual_html() -> str:
    """Cell-map panel (SVG as a data-URI img, sanitizer-proof) + a floating card. Both are invented: a real
    cluster here would give away a call that the app hides."""
    uri = "data:image/svg+xml;base64," + base64.b64encode(_HERO_SVG.encode("utf-8")).decode()
    return f"""
<div class="pano-hero-vis">
  <img class="pano-hero-svg" src="{uri}" alt="An invented map of cells"/>
  <div class="pano-hero-card">
    <div class="pano-hc-top">
      <div class="pano-hc-id">Cluster <b>X</b></div>
      <div class="pano-hc-band">Invented example</div>
    </div>
    <div class="pano-hc-row"><span class="g">gene A</span><span class="v">observed</span></div>
    <div class="pano-hc-row"><span class="g">gene B</span><span class="v">measured, not a marker here</span></div>
    <div class="pano-hc-row off"><span class="g">gene C</span><span class="v">never measured</span></div>
    <div class="pano-hc-cite">gene C says nothing either way</div>
  </div>
</div>
"""

_HERO_TEXT = """
<div class="pano-ob">
  <span class="pano-ob-kicker">● interpretation layer</span>
  <h1 class="pano-ob-h1">Judge a result you did not make, and <span class="accent">keep the reasons</span>.</h1>
  <p class="pano-ob-lead">Panoscope reads the results of several methods for spatial data, and never runs one. It shows
  what a result supports and what was never measured, tests other explanations, and keeps a record of how each call was
  argued. The call is yours.</p>
  <div class="pano-ob-feats">
    <span class="pano-ob-feat"><b>Grounded</b> · every number traces to source</span>
    <span class="pano-ob-feat"><b>Panel-absence catch</b> · off-panel ≠ absent</span>
    <span class="pano-ob-feat"><b>Real citations</b> · looked up, never from memory</span>
  </div>
</div>
"""


_SHIPPED = (cfg.BUNDLED_DEMO_ID, "demo_mini", "synthetic_multisample_fixture")    # the demo, and what the tests use


def _go_back() -> None:
    """A study built before opens again as it was left. One that was only loaded holds nothing but the names that came with it."""
    mine = [s for s in (Study(i, root) for root, i in layout.known_studies())
            if s.id not in _SHIPPED and {p.name for p in s.interp.glob("*")} - {"annotation.json"}]
    if not mine:
        return
    chosen = st.selectbox("Or go back to one of your studies", mine, key="ob_mine",
                          format_func=lambda s: " · ".join(filter(None, (s.id, s.tissue, s.platform))))
    if st.button("Open it", key="ob_open"):
        state.open_study(chosen)
        _nav(nav.SUMMARY_PAGE)


def render_landing() -> None:
    """Landing page (?page=welcome)."""
    _css()
    logo = nav.logo_data_uri("panoscope_logo.png")
    mark = f'<img src="{logo}" alt=""/>' if logo else ""
    with st.container(key="pano_ob_landing"):
        st.markdown('<div class="pano-ob-atmos"></div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="pano-ob"><div class="pano-ob-brand">{mark}'
            '<span class="nm">Panoscope</span></div></div>',
            unsafe_allow_html=True,
        )
        left, right = st.columns([1.04, 0.96], vertical_alignment="center")
        with left:
            st.markdown(_HERO_TEXT, unsafe_allow_html=True)
            cta, _sp = st.columns([1, 1.3], vertical_alignment="center")
            with cta:
                with st.container(key="pano_ob_cta"):
                    if st.button("Get started  →", width="stretch", key="ob_start"):
                        _nav("upload")
            _sp.markdown(guide.LINK.format("Step-by-step guide"), unsafe_allow_html=True)
            _go_back()
        with right:
            st.markdown(_hero_visual_html(), unsafe_allow_html=True)


_KEY_OF = {"assay": "platform"}  # checklist field -> manifest key, where they differ


def _stage(folder: Path) -> Study:
    """Link the folder's files (and its ``samples/`` subfolder) into a study under the user root,
    and copy its ``reference/lab_markers.csv`` (the lab list is the study's own release).

    The id carries a hash of the resolved path, so two folders sharing a name never share
    a study. A folder may have any name, and the files of its cases can not.
    """
    folder = folder.resolve()
    own, said = folder / "manifest.json", {}
    if own.is_file():
        try:
            said = dict(json.loads(own.read_text(encoding="utf-8")))
        except (ValueError, TypeError):
            raise ValueError(f"{own} cannot be read. Repair it, or take it out of the folder") from None
    name = re.sub(r"[^A-Za-z0-9_.-]+", "-", folder.name).lstrip("-._") or "study"
    sid = f"{name}-{hashlib.sha1(str(folder).encode()).hexdigest()[:8]}"
    store = Study(id=sid, data_root=layout.user_data_root())
    store.inputs.mkdir(parents=True, exist_ok=True)

    def dated(at: Path) -> dict[Path, int]:
        return {f.relative_to(at): f.stat().st_mtime_ns for f in (at, *at.rglob("*")) if f.is_file()}
    for p in (store.inputs / n for n in (store.manifest.get("copied", ()) if store.exists else ())):
        if not p.is_symlink() and dated(p) != dated(folder / p.name):         # their table was replaced since, by whatever date, or is gone
            shutil.rmtree(p) if p.is_dir() else p.unlink(missing_ok=True)
    for p in folder.iterdir():
        dst = store.inputs / p.name
        wanted = (p.is_file() and p.name != "manifest.json") or (p.is_dir() and p.name == "samples")
        if wanted and not (dst.is_symlink() or dst.exists()):
            dst.symlink_to(p.resolve())
    lab = folder / "reference" / "lab_markers.csv"
    if lab.is_file():
        (store.dir / ref_view.LAB_FILE).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(lab, store.dir / ref_view.LAB_FILE)
    if not store.exists:
        man = {**said, "dataset_id": store.id}
        if (folder / "samples").is_dir() and "samples" not in man:  # read off the folder names
            man["samples"] = sorted(d.name for d in (folder / "samples").iterdir() if d.is_dir())
        _write_manifest(store, man)
    return store


def _tested(folder: Path) -> dict[str, str]:
    """The genes in jazzPanda's marker table, which has a row for each one that it tested, by the name that they have there and by
    their official symbol. Empty without such a table."""
    try:
        genes = pd.read_csv(folder / "markers_top.csv", usecols=["gene"])["gene"].astype(str)
    except (ValueError, OSError):
        return {}
    genes = [g for g in genes if not is_control_probe(g)]
    return {symbol_for(g): g for g in genes} | {g.upper(): g for g in genes}


def _there(gene: str, tested: dict[str, str]) -> str | None:
    """The marker table's name for a gene of the list, which may call it by another: HER2 is ERBB2. None when it has no row."""
    return tested.get(gene.upper()) or tested.get(symbol_for(gene) or gene.upper())


def _gene_lists(folder: Path, found: dict) -> dict[Path, str]:
    """The files that could say which genes were measured, and what each holds, when the folder has no panel.parquet.
    Which of them does is for the biologist to say: a list of favourite genes looks the same."""
    out: dict[Path, str] = {}
    if (folder / "panel.parquet").is_file():
        return out
    tested = _tested(folder)
    for p in (p for p, m in found.items() if m is None and p.stat().st_size < 5_000_000):      # not a table of cells
        try:
            text = p.read_text(encoding="utf-8-sig")
            genes, listed = panel_audit.read_genes(text), {_there(g, tested) for g in panel_audit.read_panel(text)["gene"]} - {None}
        except (ValueError, OSError, csv.Error):
            continue
        if (listed if tested else any(map(symbol_for, genes))):
            out[p] = f"{p.name}: {len(genes)} genes"
            if without := sorted({*tested.values()} - listed):
                out[p] += (f", but {len(without)} of the genes in markers_top.csv {'is' if len(without) == 1 else 'are'} not among them, "
                           f"such as {without[0]}")
    return out


def _set_panel(store: Study, file: Path, said: str) -> None:
    """The list that the biologist chose becomes the study's panel, and the manifest keeps what was said. A gene goes by its name
    in the results. One that jazzPanda has no row for was left out of the analysis: to say that it gave no signal would be false."""
    text, tested = file.read_text(encoding="utf-8-sig"), _tested(store.inputs)
    panel, there = panel_audit.read_panel(text), {g: _there(g, tested) for g in panel_audit.read_genes(text) if tested}
    out = panel["gene"].isin([g for g, name in there.items() if not name])
    panel["gene"] = [there.get(g) or g for g in panel["gene"]]
    for name in ("panel.parquet", "left_out.csv"):
        (store.inputs / name).unlink(missing_ok=True)          # never through a link into the biologist's own folder
    panel[~out].drop_duplicates("gene").to_parquet(store.inputs / "panel.parquet", index=False)
    if out.any():
        panel[out].assign(why="was measured, but has no row in markers_top.csv").to_csv(store.inputs / "left_out.csv", index=False)
    _write_manifest(store, _state(store.manifest, {intake.MEASURED_SET: said}))


def _write_manifest(store: Study, man: dict) -> None:
    layout.manifest_json(store.id, store.data_root).write_text(json.dumps(man, indent=2) + "\n")
    study_mod.clear_cache()


def _state(man: dict, fields: dict[str, str]) -> dict:
    """``man`` with the biologist's answers set and named in ``stated``, so they read back STATED."""
    keys = {_KEY_OF.get(f, f): v for f, v in fields.items()}
    return {**man, **keys, "stated": sorted({*(man.get("stated") or ()), *keys})}


def _apply(store: Study, draft: intake.Draft, answers: dict[str, str]) -> list[str]:
    """The biologist's answers, validated by the draft, written to the staged manifest. Gives why one was not taken."""
    stated, unsaid, refused = {}, set(), []
    for field, value in answers.items():
        many = field in ("papers_of_interest", "expected_cell_types")      # a convention is a sentence, commas and all
        try:
            for v in (value.split(",") if many else [value]):
                if v.strip():
                    draft = draft.stated(field, v)
        except (ValueError, UndeclaredClustering) as exc:
            refused.append(f"{field}: {exc}")
            continue
        if value.strip() and field not in intake.BACKGROUND:
            if (said := draft.condition(field)).known:
                stated[field] = said.value
            else:                          # "unknown" was typed, and takes back what was said before
                unsaid.add(_KEY_OF.get(field, field))
    man = {k: v for k, v in store.manifest.items() if k not in unsaid} | {"background": draft.background.to_manifest()}
    man["stated"] = [k for k in man.get("stated") or () if k not in unsaid]
    if "tissue" in stated:                 # a re-stated tissue drops the old ontology id
        gone = ("tissue_id", "tissue_label")
        man = {k: v for k, v in man.items() if k not in gone}
        man["stated"] = [k for k in man.get("stated") or () if k not in gone]
    _write_manifest(store, _state(man, stated))
    if said := answers.get("lab_conventions", "").strip():
        refused += _keep_convention(store, said)
    return refused


def _keep_convention(store: Study, said: str) -> list[str]:
    """A convention of the lab is a lab note of this study too: recalled where it applies, and a person can widen it."""
    from panoscope.agent import memory
    from panoscope.agent.tools import memory_base_dir
    from panoscope.knowledge.levels import draft_memory

    base = memory_base_dir()
    if any(n.claim == said for n in memory.notes_in_study(store.id, base)):
        return []
    try:
        new = draft_memory(said, study=store, base_dir=base).draft
    except ValueError as exc:
        return [f"lab_conventions: {exc}"]
    memory.save_draft(new, attributed_to=cfg.actor(), trigger="manual_add", base_dir=base)
    return []


def _render_tissue_id(store: Study) -> None:
    """Optional: pin the stated tissue to a UBERON id, which keys the organ-scoped sources.
    Looked up live in EBI OLS4 on a click; without one the view is the lab list and CL."""
    if tid := store.manifest.get("tissue_id"):
        st.caption(f"Tissue ontology id: {tid} ({store.manifest.get('tissue_label', '')}), stated")
        return
    q = st.text_input("Tissue ontology id (optional): tissue words or a UBERON id",
                      key="ob_uberon_q", placeholder=store.tissue or "")
    if st.button("Look up UBERON", key="ob_uberon_find"):
        try:
            st.session_state["ob_uberon"] = ref_sources.uberon_candidates(q or store.tissue or "")
        except ref_sources.SourceUnavailable as exc:
            st.warning(str(exc))
    found = st.session_state.get("ob_uberon")
    if found == []:
        st.caption("No UBERON term matched; the study keeps its tissue words.")
    if not found:
        return
    pick = st.selectbox("UBERON term", found, index=None, key="ob_uberon_pick",
                        format_func=lambda c: f"{c[1]} ({c[0]})")
    if pick and st.button("Use this tissue id", key="ob_uberon_use"):
        _write_manifest(store, _state(store.manifest,
                                      {"tissue_id": pick[0], "tissue_label": pick[1]}))
        st.session_state.pop("ob_uberon", None)
        st.rerun()


def _build(store: Study, fetch: tuple = ()) -> None:
    """Build into the user data root, then open the study for this session. A list that cannot be downloaded does not stop it."""
    from panoscope.pipeline import run as pipeline_run

    for s in fetch:
        try:
            with st.spinner(f"Downloading {type(s).__name__}…"):
                s.fetch()
        except ref_sources.SourceUnavailable as exc:
            st.toast(f"{type(s).__name__} could not be downloaded, so the study is built without it. {exc}")
    layout.set_session_root(store.data_root)
    try:
        with st.spinner("Building the interpretation…"):
            pipeline_run.run(store.id)
    except Exception as exc:  # noqa: BLE001 - a blocked build is shown, never a traceback
        state.apply_session_study()
        st.error(raw_folder.coded(store, str(exc)))
        return
    study_mod.clear_cache()
    st.cache_data.clear()                      # the pages may have shown this study before it had its results
    state.open_study(store)
    st.session_state["ob_corpus"] = store.id   # next: offer the literature corpus
    st.rerun()


def _render_proposal_step(store: Study) -> None:
    """After Build: the model's cell-type proposal, asked for by name (a build never
    calls a model). Each proposal stays one tap behind the evidence on Markers."""
    if not agent_loop.has_model_key():
        return
    if st.button("Propose cell types with the model", key="ob_propose"):
        from panoscope.agents.models import OverBudget
        from panoscope.pipeline.stages import annotate

        with st.spinner("Proposing cell types…"):
            try:
                st.session_state["ob_proposed"] = len(annotate.propose(store.id))
            except OverBudget as exc:
                st.error(f"Stopped: {exc}")
        study_mod.clear_cache()
    if (n := st.session_state.get("ob_proposed")) is not None:
        st.caption(f"Clusters with a proposal: {n}. Each is yours to accept or replace.")


def _render_corpus_step() -> None:
    """After Build: offer the study's papers. Skipped, notes read "cannot settle"."""
    running = papers.render(cfg.current_study())
    st.caption("You can start annotating now. The Summary keeps this page, under Papers."
               + (" A running build keeps going." if running else ""))
    _render_proposal_step(cfg.current_study())
    if st.button("Start annotation  →", key="ob_corpus_skip"):
        st.session_state.pop("ob_corpus", None)
        st.session_state.pop("ob_proposed", None)
        study_mod.clear_cache()
        st.cache_data.clear()
        _nav(nav.SUMMARY_PAGE)


def _render_folder_intake() -> None:
    """§6.4: read the folder. Raw data is converted first; results are linked as they are."""
    if st.session_state.get("ob_corpus") == cfg.current_study().id:      # not after another study was opened
        _render_corpus_step()
        return
    path = st.text_input("Results folder, or a folder of raw data", key="ob_folder",
                         placeholder="/path/to/your/results")
    folder = Path(path).expanduser() if path.strip() else None
    if folder is not None and not folder.is_dir():
        st.error(f"{folder} is not a folder.")
        return
    if folder is None or raw_folder.is_raw(folder):
        if store := raw_folder.render(folder):
            _finish(store)
        return
    found = methods.recognise_inputs(folder)
    lists = _gene_lists(folder, found)
    for p, m in sorted(found.items()):
        first = m and methods.for_workflow(m.workflow)[0]
        st.markdown(f"- `{p.name}`: " + (f"{m.display_name} ({m.workflow})" if m
                                         else "not recognised by any registered method" + ", but it lists genes" * (p in lists))
                    + (f". **Not used by the build**, which reads {first.display_name}’s table for this. Once a person has checked and signed "
                       "it, it can be added on the More page." if m != first else ""))
    try:
        store = _stage(folder)
        notes = name_clusters(store)
    except ValueError as exc:
        st.error(str(exc))
        return
    for said in filter(None, (called(store.cluster_names), *notes)):
        st.caption(said)
    if platforms.id_of(store.platform or "") not in platforms.names():
        title = {n: platforms.get(n).title for n in platforms.names()}
        if store.platform:
            st.warning(f"This study is said to come from “{store.platform}”. Finished tables are read for RNA that was measured with "
                       f"{', '.join(title.values())}. If it was one of these, choose it here. If not, load the folder of raw data first, "
                       "then add this result to that study.")
        choice = st.selectbox("Platform (blocks the study until declared)", title, index=None, key="ob_platform", format_func=title.get,
                              help="Not in the list? Load the folder of raw data first, then add this result to that study.")
        if choice:
            _write_manifest(store, _state(store.manifest, {"assay": title[choice]}))
            st.rerun()
        return
    _finish(store, lists)


#: How the form asks for each field, with an example.
_ASK = {
    "assay": ("Instrument", "Xenium"), "tissue": ("Tissue", "human breast cancer"),
    "clustering_mode": ("How were the samples clustered?", "Choose one"),
    "modality": ("What was measured", "RNA, in place"), "method": ("How the clusters were made", "Leiden, resolution 0.5"),
    "segmentation": ("How the cells were outlined", "Xenium default, or Cellpose"), "fixation": ("How the tissue was kept", "FFPE, or fresh frozen"),
    "disease_state": ("Disease, or normal", "invasive ductal carcinoma"), "disease_subtype": ("Disease subtype", "HER2-positive"),
    "disease_treatment": ("Treated?", "naive, or treated"), "disease_stage": ("Disease stage", "II"),
    "research_background": ("What the study is about", "why some tumours keep immune cells out"),
    "papers_of_interest": ("Papers that matter here", "pmid:12345678, or doi:10.…"),
    "lab_conventions": ("How your lab names or calls things", "we call LILRA4+ cells pDC"),
    "expected_cell_types": ("Cell types you expect to see", "tumour, T cells, fibroblasts"),
}


def _finish(store: Study, lists: dict[Path, str] | None = None) -> None:
    """Show the checklist, ask only what is missing, build. Both kinds of folder end here."""
    try:
        draft = intake.derive(platforms.for_study(store), store)
    except UnreadableStoreFile as exc:
        st.error(f"{exc} Replace it in your folder, then open the folder again.")
        return
    with st.expander("What was read from your files, and what is still unknown"):
        st.code(raw_folder.coded(store, draft.checklist().render()), language=None, wrap_lines=True)      # what to add must not run off the edge
    if lists and (left := store.left_out):
        st.caption(f"{len(left)} of the genes that were measured {'has' if len(left) == 1 else 'have'} no row in markers_top.csv, so "
                   f"{'it counts' if len(left) == 1 else 'they count'} as left out of the analysis.")

    for said in st.session_state.pop("ob_refused", ()):
        st.error(said)
    with st.form("ob_intake", clear_on_submit=True):
        panel = st.selectbox("Which file lists every gene that was measured?", lists, index=None, key="ob_panel",
                             format_func=lists.get, placeholder=draft.measured_from or "Choose a file") if lists else None
        answers = {f: (st.selectbox(_ASK[f][0], CLUSTERING_MODES, None, lambda m: CLUSTERING_MODES[m].capitalize(), key=f"ob_f_{f}",
                                    placeholder=_ASK[f][1]) or "") if f == intake.CLUSTERING else
                   st.text_input(_ASK[f][0], key=f"ob_f_{f}", placeholder=_ASK[f][1])
                   for f in intake.ITEMS[1:] if draft.status(f) is not intake.Status.KNOWN}
        answers |= {f: st.text_input(f"{_ASK[f][0]} (optional)", key=f"ob_f_{f}", placeholder=_ASK[f][1])
                    for f in intake.BACKGROUND}
        if st.form_submit_button("Apply", key="ob_apply"):
            if panel:
                _set_panel(store, panel, lists[panel])
            st.session_state["ob_refused"] = _apply(store, draft, answers)
            st.rerun()                                     # also when one was refused: the others were taken, and have to show it
    if store.tissue:
        _render_tissue_id(store)
    if not agent_loop.has_model_key():
        st.caption("no proposal: no model key." + (" Every cluster opens not yet called, yours to call." if not store.unit_labels else ""))
    if draft.missing:
        st.warning("It cannot be built before you say this: " + "; ".join(_ASK[f][0] if f in _ASK else f.replace("_", " ") for f in draft.missing))
    else:
        need = ref_view.not_downloaded(store)
        fetch = need and st.checkbox("Download the public marker lists first", value=True, key="ob_fetch",
                                     help="Without them most cell types have no marker list, so a call gets no confidence and has no rivals. "
                                          "Nothing about your study is sent. " + "; ".join(f"{type(s).__name__}, {s.url}" for s in need))
        if st.button("Build  →", key="ob_build", type="primary"):
            _build(store, need if fetch else ())


def render_upload() -> None:
    """Load-your-data page (?page=upload)."""
    _css()
    with st.container(key="pano_ob_upload"):
        st.markdown('<div class="pano-ob-atmos"></div>', unsafe_allow_html=True)
        st.markdown(
            """
<div class="pano-ob">
  <h2 class="pano-ob-h2">Bring your own results</h2>
  <p class="pano-ob-sub">Point Panoscope at the folder holding your method results and the list of the genes that were
  measured (the panel file from 10x, or one gene a line), or at a folder of raw data from any platform. It reads what
  is there, asks only about what is missing, and builds the interpretation; you review it.</p>
</div>
""",
            unsafe_allow_html=True,
        )
        _render_folder_intake()

        # Optional personal sub-focus — sharpens WHICH real paper is cited, saved locally.
        st.markdown(
            '<div class="pano-ob-card-h" style="margin-top:1.2rem;">Anything more specific? '
            '<span style="color:var(--faint);font-weight:400;">· optional</span></div>'
            '<div class="pano-ob-card-d">One line about your angle — a subtype, a program, a marker you '
            "care about. It sharpens which real paper gets cited. <b>Saved on this machine. It is sent to a model only "
            "when you ask one to propose cell types or to write notes.</b></div>",
            unsafe_allow_html=True,
        )
        with st.container(key="pano_ob_profile"):
            st.text_area(
                "research focus",
                value=agent_profile.load(),
                key="ob_profile",
                on_change=lambda: agent_profile.save(st.session_state["ob_profile"]),
                label_visibility="collapsed",
                placeholder="e.g. CAF heterogeneity, HER2+ subtypes, spatial immunology",
                height=72,
            )

        st.markdown(
            '<div class="pano-ob-note"><b>No method is run here.</b> Panoscope reads results that were made '
            "elsewhere, so every number on screen has a checkable source.</div>",
            unsafe_allow_html=True,
        )

        analyze, demo = False, layout.root_of(cfg.BUNDLED_DEMO_ID)
        if demo:
            col, _sp = st.columns([1, 2])
            with col, st.container(key="pano_ob_cta"):
                analyze = st.button("Explore the demo  →", width="stretch", key="ob_analyze")
        else:
            st.caption("The demo study is not on this computer. It comes with the source code, not with the installed package.")
        with st.container(key="pano_ob_skip"):
            skip = st.button("← back", key="ob_back")

        if skip:
            _nav("welcome")
        if analyze:
            state.open_study(Study(cfg.BUNDLED_DEMO_ID, demo))
            _nav("summary")   # enter the dashboard
