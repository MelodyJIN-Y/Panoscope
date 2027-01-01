<p align="center">
  <img src="panoscope/assets/panoscope_logo_with_text.png" alt="Panoscope" width="300"/>
</p>

<p align="center">
  <a href="https://github.com/MelodyJIN-Y/Panoscope/actions/workflows/ci.yml"><img src="https://github.com/MelodyJIN-Y/Panoscope/actions/workflows/ci.yml/badge.svg" alt="CI"/></a>
</p>

**An open-source agent that helps a biologist judge a spatial transcriptomics result made by someone else.** It knows what
the experiment could and could not measure, tests the other explanations, shows the evidence, and leaves the decision to you.

Panoscope reads results. It never runs the analysis. Today it works on [jazzPanda](https://github.com/phipsonlab/jazzPanda)
markers and gene sets.

<p align="center">
  <a href="https://youtu.be/djmImgY6RU8">
    <img src="panoscope/assets/demo_thumbnail.jpg" alt="Watch the Panoscope demo" width="640"/>
  </a>
  <br/>
  <em>▶&nbsp; Watch the 3-minute demo (it shows an earlier version)</em>
</p>

## The mistake it is built to catch

On a targeted panel, a missing marker is easily read as evidence *against* a cell type. But a gene that was never on the
panel was never measured, so its absence says nothing.

One cluster of the demo is stromal. Its textbook markers **COL1A1 and VIM are not on the 280-gene panel**. Panoscope
checks the panel first, says "not measured" instead of "absent", and rests the call on what was measured, such as LUM and
POSTN.

A gene that *was* measured and marks another cluster instead is different. That is real evidence, and Panoscope uses it. It
also shows how much of that gene the cells hold, because a method may give each gene to one cluster only.

## How a cluster is worked through

1. **You look first.** A cluster opens with its evidence. The supplied cell type stays hidden until you ask for it.
2. **You ask in plain words.** One conversation covers the whole study.
3. **Explanations are tested.** An agent proposes at least two, one of them technical, such as signal from a neighbouring
   cell. Before each test it says what every explanation predicts. The tests decide, not the agent.
4. **Another agent argues against the call.**
5. **You decide.** Accept it, give your own call, or put it off. If the papers disagree with you, both stay visible.
6. **Everything is kept.** Download the report as Word, PDF or CSV. Any signed case can be repeated without a model.

## Why not simply ask a general AI?

| | In Panoscope |
|---|---|
| **Numbers** | A model never types one. It names a piece of evidence and code fills in the value |
| **"Not measured" and "not found"** | Kept apart in four states, worked out before any model sees the data |
| **Confidence** | Set by fixed rules. No model can raise it |
| **Doubts** | Settled by 16 approved tests with published error rates |
| **Papers** | Only from a checked collection, with the quote. Never from a model's memory |
| **A sentence that fails a check** | Removed, and you are told. If nothing is left, the answer is written from the evidence without AI |
| **What your lab knows** | Used only where it holds, with who said it and why |

## What works today

| Part | State |
|---|---|
| Markers and gene sets from jazzPanda, on breast | Works on real results |
| Seven more analyses: expression and abundance between conditions, neighbourhoods, communication, co-expression, tissue regions, spatial patterns | Screens, readers for 24 more methods, and tests are built. **Tried on invented results only** |
| Other platforms | Built: raw data from any, finished tables from Xenium, CosMx, MERSCOPE and MERFISH. **Only real Xenium breast data has been tried** |
| Mouse studies | A gene that only the mouse has is **not recognised by its name**, unless it is on the panel. So nothing stops an answer that uses its absence as evidence |
| Papers | You build a collection for each study with your own key. The demo ships without one |
| The demo's one-line notes on genes and gene sets | Each carries the passage of the title or abstract it rests on. AI readers and code checked them. **No person has yet** |
| The agents | **Tested with scripted models only.** How well they do with a real model is not yet measured |

## Start

You need Python 3.12 or newer. On 3.11, leave out `spatial`: everything works except reading an instrument's own folder.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[app,agent,export,spatial]"
panoscope run
```

The demo study opens in your browser. **Without a model key** you still get the evidence, the tests, the confidence levels,
the report, and answers written by code. To use the agents, copy `.env.example` to `.env` and add your own
`ANTHROPIC_API_KEY`. Panoscope stops at US$5 a study until you set another limit.

**Only your computer can open the app**, so unpublished results stay off the network. To share it with your lab, set
`STREAMLIT_SERVER_ADDRESS`.

## Use your own data

```bash
panoscope load <folder>                      # an instrument's folder, or a SpatialData store, becomes a study; you confirm each step
panoscope results check <package>            # is this method result complete?
panoscope results sign <package> --by "You"  # a person has checked it
panoscope results import <package> --study <id>  # add --clusters <table> if the study has none yet
panoscope diff <study> <study or folder>     # what differs between two builds, causes first
panoscope audit --study <id>                 # what this panel could never tell apart
panoscope audit --panel genes.csv --gene-sets sets.gmt --study <id>   # the same, for a panel you have not run yet
```

A method result is accepted only with a named person's sign-off. `panoscope results check --help` prints what a package must
hold, and the exact format.

If you have jazzPanda's tables and no package, press **Get started** in the app and type the folder that holds them:
`markers_top.csv`, `enrichment.csv` if you have it, and a list of the genes that were measured (the panel file from 10x, or
one gene a line). The app asks which file is that list, and for what no file says.

Every cluster gets an ID here, c and a number: "Cluster 3" becomes c3. A cluster that your files call by a cell type gets the next
free number, and its name is kept as the cell type that came with the data. Call a cluster by the same name in every file: a folder
whose tables have no cluster in common is refused. When you replace a table in your folder, open the folder again and press Build.

By hand, put the tables in `data/studies/<id>/inputs/`, with the genes that were measured in `panel.parquet` (a column `gene`), and
call the clusters c1, c2 and so on.
Write `data/studies/<id>/manifest.json`, where the platform is Xenium, CosMx, MERSCOPE or MERFISH, with at least

```json
{"dataset_id": "<id>", "platform": "Xenium", "tissue": "human breast cancer"}
```

and run `panoscope build --study <id>`.

## What leaves your computer

**Sent to the AI:** summary statistics, gene and cell type names, the study description, test results, text from papers, and
what you type.
**Never sent:** rows for single cells, positions, transcripts, images, file paths, or patient and sample names.

Every request is checked in code before it goes out. The check knows the usual forms of these, not every form, so leave them
out of what you type. When papers are collected, it covers the words that come from your study (tissue, disease, genes and cell
types), but not the text of the papers: that is published, and holds coordinates and file paths of its own. Using unpublished
data needs your institution's approval first. Without a model key, opening and reading a study contacts no other computer.

## Papers

In the app: **Summary → Papers**. It says what a collection may cost before you start, and stops at your limit. When a
question needs a gene that nobody has collected papers on, the case offers to look for them. Or from a terminal:

```bash
panoscope corpus build --study <id> --depth light --limit 10     # titles and abstracts, US$10 at most; needs your own model key
```

It says what the collection may cost, then starts. Without `--depth light` it first reads whole papers for the genes that the
results point to, which costs far more.

Or build it in the AI client you already use, if it can search PubMed or Europe PMC:

```bash
panoscope corpus brief --study <id>                # writes BRIEF.md and the format
panoscope corpus import --study <id> corpus.jsonl  # every identifier and quote is checked again
```

Every version is kept. Papers that Panoscope collected itself are replaced only with `--replace`, and the page can go back
to an earlier version.

## Confidence on the demo

Set by fixed rules from jazzPanda's numbers (`python scripts/calibration_table.py`).

<details>
<summary><b>This table names the cell types that the app hides until you ask. Look at the demo first, then open it.</b></summary>

| Cluster | Cell type | Confidence | Verify | Driving markers |
| --- | --- | --- | --- | --- |
| c1 | Tumor | Very High | FALSE | ERBB2 (glm 21.44), KRT7 (glm 13.48), EPCAM (glm 9.52) |
| c2 | Stromal | Very High | FALSE | LUM (glm 18.00), POSTN (glm 15.80), PDGFRB (glm 2.56) |
| c3 | Macrophages | Very High | FALSE | LYZ (glm 11.84), FCER1G (glm 4.73), CD68 (glm 4.49) |
| c4 | Myoepithelial | High | FALSE | MYLK (glm 5.90), ACTA2 (glm 5.07), KRT14 (glm 4.65) |
| c5 | T_Cells | Medium-High | FALSE | IL7R (glm 3.40), PTPRC (glm 3.26), TRAC (glm 2.81) |
| c6 | B_Cells | Medium-High | FALSE | MS4A1 (glm 2.55), BANK1 (glm 1.58), CD79A (glm 0.94) |
| c7 | Endothelial | High | FALSE | AQP1 (glm 7.37), PECAM1 (glm 4.92), VWF (glm 4.89) |
| c8 | Dendritic | Medium-High | FALSE | TCL1A (glm 1.88), LILRA4 (glm 1.75), SPIB (glm 1.48) |
| c9 | Mast_Cells | Medium | TRUE | CPA3 (glm 1.95) |

c9 rests on one marker that fits another cluster at least as well, so it says: check this again.

</details>

## Check it yourself

No key and no network needed:

```bash
pip install -e ".[dev,app,agent,export,spatial]"
pytest -m "not live and not browser" -n auto       # every number, gene and citation in an answer must trace to its source
python -m evals.cases planted                      # how many planted errors are stopped
panoscope case recheck <case id> --study <id>      # repeat a signed case from its data
```

The evaluations and their stored results are in [`evals/`](evals).

While changing the code, set `STREAMLIT_SERVER_FILE_WATCHER_TYPE=auto` so the app reloads by itself.

## Where things are

| Folder | Holds |
|---|---|
| [`panoscope/agents/`](panoscope/agents) | each agent's instructions, tools and limits |
| [`panoscope/analyses/`](panoscope/analyses) | the nine analyses, and the methods each can read |
| [`panoscope/skills/`](panoscope/skills) | how an agent reads each analysis and each method's output |
| [`panoscope/tests_library/`](panoscope/tests_library) | the 16 approved tests, each with its measured error rates |
| [`panoscope/core/`](panoscope/core) | the measurement rules and the confidence levels |

## Data and licences

**The demo** is the public 10x Genomics Xenium FFPE Human Breast Cancer data (replicate 1): 280 analysed genes and 9
clusters. The marker statistics come from jazzPanda, run beforehand. The Seurat object and jazzPanda results are from the
jazzPanda paper: code at [phipsonlab/jazzPanda_paper](https://github.com/phipsonlab/jazzPanda_paper), data at
[Zenodo record 18149456](https://zenodo.org/records/18149456).

**Gene names** come from the HUGO Gene Nomenclature Committee (HGNC), CC0.

**Panoscope is MIT licensed.** jazzPanda is a published package under its own licence. Marker databases with stricter
licences are downloaded by you, never shipped.

Panoscope was first built with a team of Claude Code agents working from one shared contract.
