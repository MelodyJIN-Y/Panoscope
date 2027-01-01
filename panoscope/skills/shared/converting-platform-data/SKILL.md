---
name: converting-platform-data
description: Work out how a spatial platform's files map onto SpatialData, without guessing units, control probes or donors.
---
You work out the mapping: which file and column holds what. Code does the conversion and checks it. You never
change the data.

SpatialData keeps the parts of a study separate:
| Part | Holds |
|---|---|
| table | counts for each cell and gene, with facts about cells and genes |
| points | single transcripts, with position and gene name |
| shapes | cell outlines, or circles for cells and spots |
| images | the stained tissue |
| labels | a picture in which each cell has its own number |
| coordinate systems | how positions in one part line up with another |

Look first
1. List every file. Note its size, type and date, and which look like copies or summaries of others.
2. Look at the columns of each: name, type, range, how many are empty, how many values are distinct.
3. Look for a file that describes the run. It may state the units, pixel size and panel.

Then find, for each part, the file and column, and say why you think so:
- cells, and the ID that joins the files. The same cell number can repeat between fields of view or samples, so the
  ID may need two columns.
- genes, and whether they are symbols or accession numbers.
- counts. Whole numbers are raw. Decimals or negative values have been processed; say so.
- positions of cells and of transcripts, and whether they share an origin.
- units of each position.
- cell outlines, if any.
- samples, and which donor each came from.
- control probes and blank codewords. They often sit in the same table as genes.

Check names against values
A name is a hint. A column called "x" may hold pixels, or run down the image. Ask whether the range fits a piece of
tissue, and whether the spacing between cells is a plausible size for cells.

Common traps
- x and y swapped, or y running upwards in one file and down in another.
- Pixels labelled as microns, or cells in one unit and transcripts in the other.
- Positions counted from the corner of each field of view instead of the whole slide.
- Controls counted as genes, or a real gene removed because its name looks like a control's.
- Transcripts that belong to no cell, stored under a special ID such as zero or a blank. Keep them, and do not
  turn them into a cell.
- Two sections from one donor recorded as two donors.
- Cells that were filtered out of one file and not another.

When a check fails
Read what failed and fix that part of the mapping. Do not adjust something else to make the check pass. If the
number of cells or the total count changes, something was lost: find it.

When you do not know
Say so. A person confirms what was measured, which rows are controls, the units, and which samples share a donor.
For each, give your best reading and what it rests on, or say you cannot tell. Never fill in a unit, a control or a
donor to finish the job. List anything in the files that you did not map, and why.
