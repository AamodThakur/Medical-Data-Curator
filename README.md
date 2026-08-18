# PDF -> cancer dataset

Takes **any** PDF and produces the long-format cancer-statistics dataset described
in `../Cancer_Dataset_Generation/info.txt`. There is no source list, no journal
special-casing, no scraping and no API key anywhere in this project: the input is
a PDF path (or a URL to download one), and the two models are OpenAI-compatible
endpoints that default to the local vLLM servers.

One command does the whole job — layout detection, crop rendering, narrative text,
tables, figures, merge. There are no stage switches: if a model server is
unreachable the run stops immediately with the reason rather than quietly writing
a partial dataset.

## Quick start

```bash
PY=/fsx/aamod.thakur/Software/pip_env/bin/python
cd /fsx/aamod.thakur/Work_Notebook_1/Project_9_Medical/PDF_To_Dataset

# 1. models: text on 8101, vision on 8102 (~6 min cold start)
../Cancer_Dataset_Generation/serve_local.sh start
../Cancer_Dataset_Generation/serve_local.sh status     # both must say UP

# 2. get a PDF (already done for the IJMR paper)
$PY fetch_pdf.py "https://ijmr.org.in/content/175/2022/156/4-5/pdf/IJMR-156-598.pdf"

# 3. PDF -> dataset
$PY pdf2dataset.py pdfs/IJMR-156-598.pdf

# 4. when finished, free the GPUs
../Cancer_Dataset_Generation/serve_local.sh stop
```

Result: `out/dataset/cancer_dataset.csv`.

| Command | What it does |
|---|---|
| `pdf2dataset.py pdfs/*.pdf` | several PDFs into one dataset |
| `pdf2dataset.py <url>` | downloads first (article page or direct PDF link) |
| `--pages 4-8` | restrict to a page range |
| `--url ... --title ...` | override what goes in `source_url` / `source_title` |
| `--out DIR --name NAME` | output root and dataset basename |
| `--keep-refs` | keep everything after the References heading |
| `--text-url/--text-model/--vision-url/--vision-model` | point at different servers |
| `PDF2DS_REDO_VISION=1` | ignore cached transcriptions |

Every knob in `settings.py` is also an env var (`PDF2DS_*`).

## How the code fits together

Eight files. Two of them are leaves that everything reads (`settings.py`,
`schema.py`), one is the orchestrator (`pdf2dataset.py`), and the rest are stages
that never call each other except for one deliberate edge: `vlm.py` reuses
`records.py` rather than duplicating its chunking and retry logic.

```
                              pdf2dataset.py
                 (CLI: args, health checks, per-PDF loop, merge)
                                     |
      +---------------+--------------+--------------+---------------+
      v               v              v              v               v
 fetch_pdf.py    pdf_layout.py    records.py <---- vlm.py       dataset.py
 URL -> PDF      PDF -> text +    text/markdown    crop ->       records ->
 (lazy import)   region crops     -> records       transcription  CSV/JSON
      |               |                |           -> records         |
      |            pymupdf         text model       vision model       |
      |                              :8101             :8102           |
      +---------------+----------------+----------------+--------------+
                                     |
                          settings.py      schema.py
                         (all the knobs)  (fields + prompts)
                     leaves: they import nothing from the project
```

Nothing imports `pdf2dataset.py`, so every stage is usable on its own from a
Python shell — which is how the layout pass gets checked without touching a GPU.

### File by file

| File | Role | Imports from the project | Entry points |
|---|---|---|---|
| `settings.py` | every tunable, each backed by a `PDF2DS_*` env var: endpoints, token budgets, chunk sizes, render DPI band, layout thresholds | *(none)* | module-level constants |
| `schema.py` | the dataset definition **and every prompt** — the only domain-specific file | *(none)* | `FIELDS`, `CSV_COLUMNS`, `SYSTEM`, `*_PROMPT`, `METRIC_ALIASES`, `SEX_ALIASES` |
| `pdf_layout.py` | PDF → narrative text + region crops. Pure geometry; no model ever called | `settings` | `load()`, `text_chunks()`, `slug()`, `Region`, `Document` |
| `vlm.py` | one region crop → verbatim transcription → records | `settings`, `schema`, `records` | `read_region()`, `transcribe()`, `fragments()`, `health()` |
| `records.py` | text or transcribed markdown → schema records, with the chunking and retry logic | `settings`, `schema` | `extract()`, `extract_rows()`, `numeric_cells()`, `clean()`, `short_rows()`, `health()` |
| `dataset.py` | normalise, dedupe, write CSV/JSON/report | `schema` | `write()`, `normalise()`, `dedupe()` |
| `fetch_pdf.py` | standalone downloader; validates `%PDF` magic bytes, not the status code | *(none)* | `download()`, `main()` |
| `pdf2dataset.py` | CLI: resolves inputs, checks the servers, drives every stage, merges | all of the above | `main()`, `process()` |

### End-to-end call trace

`pdf2dataset.main()`

1. parses args, then writes any `--text-url/--text-model/--vision-url/--vision-model`
   override **onto the `settings` module itself**, so every stage picks it up
   without being passed anything;
2. resolves each input — anything starting `http` goes through
   `fetch_pdf.download()` (imported lazily, so a PDF-only run never needs
   `requests`), everything else must exist on disk;
3. calls `records.health()` and `vlm.health()` and stops with exit 1 if either
   server is down. This is deliberately *before* any PDF work — the layout pass
   is cheap but a 12-page render is still wasted if the run cannot finish.

`pdf2dataset.process()` per PDF

4. **`pdf_layout.load()`** → a `Document` holding `text` and a list of `Region`s,
   and on disk `text.txt`, `regions/<id>.png`, `regions/<id>_pymupdf.csv`.
   Internally: `_blocks()` reads text blocks → `_caption_blocks()` finds the
   captions → `_claims()` decides which region each caption owns (side-aware) →
   `_merge_boxes()` unions overlapping detections → `_grow_to_text()` extends a
   region over its own axis labels → `_text_rotation()` spots sideways typesetting
   → `_render()` writes the crop upright at a per-region DPI →
   `_dump_table_csv()`/`_unmerge()` write the model-free CSV → `_reading_order()`
   assembles the narrative text with a two-column gutter test.
5. **narrative text** — `pdf_layout.text_chunks()` splits `doc.text` on blank
   lines into ~5000-char chunks, and each chunk goes to `records.extract()` with
   `schema.TEXT_PROMPT`.
6. **each region** — `vlm.read_region()`:
   `vlm.transcribe()` returns the crop's markdown (reusing
   `regions/<id>_transcription.md` while it is newer than the PNG), then either
     * *small region* → one more vision call, parsed by `records._parse()` and
       coerced by `records.clean()`, or
     * *dense region* → `vlm.fragments()` cuts the transcription by **numeric
       cells** (using `records.numeric_cells()`), and each fragment goes to
       `records.extract_rows()` on the **text** model, which has the bigger output
       budget and the split/repair logic;
   finally `vlm._stamp()` writes the provenance note and the APPROXIMATE flag —
   never the model.
7. writes `records.json` (raw) and `report.json` (accounting + `regions_detail`).

`pdf2dataset.main()` again

8. **`dataset.write()`** → `normalise()` (numbers to numbers, whitespace) →
   `dedupe()` (identity = source + site + icd10 + sex + metric + value + year +
   region + registry + scope) → `cancer_dataset.csv` / `.json` /
   `run_report.json`.

### Why `vlm.py` depends on `records.py`

The hard part of extraction is not reading the image, it is getting *all* the
numbers out of a big table without the model quietly stopping early. That logic —
size a chunk by numeric cells, detect truncation from `finish_reason`, halve and
retry, then re-ask individual short rows — lives once, in
`records.extract_rows()`, and figures reuse it by handing over their
transcription as rows of text. The alternative (a second copy inside `vlm.py`)
was tried first and is exactly how the silent row-dropping bug in finding 9
survived as long as it did.

### The two seams

* **Retarget the domain** → edit `schema.py` only. `FIELDS`/`CSV_COLUMNS` define
  the table, `SYSTEM` and the `*_PROMPT`s define the instructions,
  `METRIC_ALIASES`/`SEX_ALIASES` define the normalisation. No other file mentions
  cancer.
* **Retarget the models or tune cost** → `settings.py` (or the matching
  `PDF2DS_*` env var, or a CLI override). Any OpenAI-compatible server works;
  `TOKENS_PER_MIN > 0` turns on the sliding-window rate limiter for a metered
  cloud endpoint.

## Output — what every file in `out/` is for

    out/
      <pdf_stem>/                  one directory per input PDF
        text.txt
        regions/<id>.png
        regions/<id>_transcription.md
        regions/<id>_pymupdf.csv
        records.json
        report.json
      dataset/                     everything merged - the deliverable
        cancer_dataset.csv
        cancer_dataset.json
        run_report.json

`<id>` is `p<page>_<slugified label>`, e.g. `p004_table_i`,
`p005_table_i_contd`, `p006_fig_2`.

### Per PDF

**`text.txt`** — the narrative text, page-tagged (`[page 3]`), with table/figure
regions and captions removed and the reference list dropped. This is what the
text model reads, and it is an extraction source in its own right: on the IJMR
paper 91 of 937 records come from it, including 11 metrics that appear nowhere in
the tables (`population_coverage`, the `attributable_risk_*_dalys` values,
`percent_change`, `daly`). Read it to see exactly what the model was given.

**`regions/<id>.png`** — the rendered crop of one table or figure, at the DPI
that puts it near 2000px wide. **Open these first when a new PDF gives poor
results**: a clipped axis label or a missing panel is visible in a second here and
invisible everywhere else. The crops are written during the layout pass, before
any model call, so they are already on disk even if a run is interrupted.

**`regions/<id>_transcription.md`** — the VLM's verbatim markdown transcription
of that crop, and the intermediate every figure/table record is derived from. Two
jobs: (1) **cache** — it is reused whenever it is newer than its PNG, which is
why re-runs skip the expensive vision pass (`PDF2DS_REDO_VISION=1` forces a
re-read); (2) **audit trail** — a record's `source_ref` names the transcription
line range it came from, so any suspicious number can be checked against what the
model actually saw before blaming the extraction.

**`regions/<id>_pymupdf.csv`** — PyMuPDF's own cell-by-cell read of a ruled
table, written before any model runs. It is a **model-free fallback**: if the
servers are down, or a transcription looks wrong, the numbers are still on disk.
Three repairs are applied first (findings 14 and 15): **merged cells are
repeated** across every column they span (`Site,Male,Male,Male,Male,Female,...`,
because CSV has no merged cells), the all-empty rows and columns that ruling
lines produce are dropped, and a sideways table is re-read with the page rotated
upright. A cell merged across the *whole* row (a table title, a footnote) is
written once in the first column instead of repeated. Still a safety net rather
than the primary path — the VLM transcription is what the records come from.

**`records.json`** — this PDF's records exactly as the models produced them,
**before** normalisation, metric aliasing and dedup (956 raw here vs 937 in the
dataset). It is the audit copy of what the models actually returned for this PDF:
compare it against `cancer_dataset.csv` to see exactly what normalisation,
aliasing and dedup changed.

**`report.json`** — what happened on this PDF. Run accounting (`records`,
`calls`, `tokens`, `seconds`, `text_chars`) plus `source_id` / `title` / `url` /
the absolute `pdf` path, so any dataset row traces back to the file that produced
it and what it cost. Then `regions_detail`: per region its `page`, `kind`,
`label`, full `caption`, rendered `px` size, and **which detectors fired**
(`["drawing","table"]` = both `find_tables` and `cluster_drawings` found it).
That last field is the layout-debugging tool: a region found only by `drawing`
with an empty `label` means its caption pattern was missed, and a `px` width well
under ~1500 means the crop was too small for the VLM to read.

### Merged

**`dataset/cancer_dataset.csv`** — the deliverable, in the schema below.
**`dataset/cancer_dataset.json`** — the same rows as JSON.
**`dataset/run_report.json`** — the aggregate report: raw vs unique counts, the
metric histogram, site count, sex breakdown, records per `source_ref` (i.e. per
table/figure — a table sitting at 0 there is the first sign of a problem), and
the per-source stats from each `report.json`.

Everything under `out/<pdf_stem>/` is regenerated by the next run; the crops and
transcriptions are the expensive part, and a transcription is reused while it is
newer than its crop, so deleting them means paying the vision pass again.

## Dataset schema (long / tidy: one row per published number)

    source_id, source_title, source_url, source_ref,
    region, registry, year, cancer_site, icd10, sex,
    metric, value, unit, population_scope, notes

`metric` is normalised snake_case (`cases`, `crude_rate`, `aar`,
`cumulative_risk`, `percent_of_all_cancers`, `projected_cases`, ...) —
`schema.METRIC_ALIASES` collapses the synonyms independent calls invent.
`source_ref` names the table/figure and the transcription line range a value came
from, so every number is traceable back into the PDF. All four `source_*` columns
are set by the pipeline, never by a model.

## Result on the IJMR paper (2026-08-16)

    8 regions detected (5 tables incl. 2 supplementary, 1 table continuation, 2 figures)
    937 unique records, 83 cancer sites, 17 metrics, 27 calls, 162k tokens, 756s
    every one of the 90 numeric rows in Tables I/I-contd./II/III fully recovered
    64 records (all from Fig. 2, a chart with no printed values) flagged APPROXIMATE

Spot-checked against the PDF: Table I "All sites" cases 712,176 / 749,251 /
1,461,427 and Table III breast 180,252 / 205,424 / 232,832 match exactly, and all
20 printed values in Fig. 1 came through.

## Findings on this PDF (and things that will matter on the next one)

1. **A PDF is a better input than the publisher's HTML.** The web version of this
   paper needed a browser UA, per-host throttling, an image-URL pattern hunt, and
   a Europe PMC XML mirror to get its tables. The PDF has everything in one file,
   including the two supplementary tables the HTML page does not show.

2. **Figures here are vector drawings, not images.** `page.get_images()` returns
   exactly one image in the whole PDF (the journal's QR code). Both charts exist
   only as paths, so any pipeline that looks for embedded images finds no figures
   at all. `cluster_drawings()` is what finds them.

3. **Nearest-caption-wins is wrong.** On page 6, Fig. 2's chart is 22pt below
   Fig. 1's caption and 39pt above its own — distance alone merged both figures
   into one region and labelled it "Fig. 1". Journals put figure captions under
   the figure and table captions over the table; using that convention fixes it,
   and the fallback to the other side keeps journals that do the opposite working.

4. **Detected boxes clip their own labels.** A cluster bbox stops at the axis
   line, so the first crop of Fig. 1 read "ung 10.6" instead of "Lung 10.6" and
   cut the "28.8" off the Breast bar. Growing each region over text blocks within
   ~26pt fixes it. This is invisible unless you actually look at the crops —
   worth checking on any new PDF: the crops are on disk before the first model
   call, so `out/*/regions/*.png` can be eyeballed while the run is still going.

5. **`find_tables` mislabels, so kind must come from the caption.** It reported
   Fig. 2 (a gridded chart) as a table, and PyMuPDF's cell extraction reported
   35 columns for a 12-column table because it splits on every ruling. Its CSV
   dump is kept as a model-free fallback, not as the primary path.

6. **Tables that span pages need the continuation rule.** Table I runs onto page
   5 with no caption there; without inheriting "Table I (contd.)" those 27 rows
   would be filed under "Page 5 region 1" and lose their identity.

7. **Charts with no printed data labels are not extractable, and that is the
   correct answer.** Fig. 1 prints its values (fully recovered). Fig. 2 prints
   none — every value is a bar height — so the VLM either declines or marks the
   value `~123`, which becomes `notes="... APPROXIMATE, estimated from chart
   geometry, not printed"`. Do not silently treat those as published numbers.

8. **Chunk by numeric cells, not rows** (carried over from the previous project,
   and still the single most important correctness rule). A chunk's cost is how
   many records must come *out* of it. `records.extract()` reports
   `finish_reason` as a status and `extract_rows()` halves the fragment on
   truncation — retrying the same prompt cannot fix an overflowed response, and
   an overflowed response otherwise looks exactly like "this table had no data".

9. **Truncation detection is not sufficient — count the numbers.** The worst
   failure mode found here is a call that returns *valid, complete-looking JSON
   that silently stops early*: `finish_reason: "stop"`, no error, no truncation.
   The first good run lost 10 consecutive rows of Table I ("Soft tissue" through
   "Vulva") and 8 of Table I contd. ("Thyroid" through "Leukaemia") exactly this
   way, and nothing in the log hinted at it. `extract_rows()` now counts the
   numeric cells in the fragment before the call and treats a response that
   recovers less than `MIN_COVERAGE` (0.9) of them as incomplete — split and
   retry. **Any pipeline like this needs a coverage check, not just an error
   check.** ("~90 numbers" in the log is that expectation.)

   A coverage bar alone is still not enough: a fragment can clear 90% while
   individual cells go missing (Pharynx came back with 7 of its 9 numbers — the
   whole "Both sexes" group dropped). So after a passing call, `short_rows()`
   attributes records back to rows *by value* — the model rewrites labels
   ("Lung (C33-34)" becomes `cancer_site=Lung, icd10=C33-34`) but copies numbers
   verbatim, so the value is the only reliable key — and the rows that are still
   short are re-asked on their own. Cumulative effect on this paper:
   716 → 860 → 937 records, and zero of the 90 numeric table rows left short.

10. **Prose has no such expectation, so keep prose chunks small.** The narrative
    pass returned 74 records from a 20k-char chunk on one run and 49 on the next,
    with identical input and `temperature=0` (batched serving is not
    bit-deterministic). Nothing in prose says how many numbers it contains, so
    the coverage check cannot apply — `TEXT_CHARS_PER_CHUNK` is therefore 5000,
    small enough that a call does not lose interest halfway. Narrative numbers
    are nearly all repeats of table values anyway; the tables are the source of
    record.

11. **Supplementary Table I and II correctly yield 0 records.** One is a
    state → registry mapping and the other compares estimation methods; neither
    contains a statistic. The prompt says to return an empty list rather than
    invent something, and it does. Do not "fix" that.

12. **Transcriptions are cached against the image mtime**, and crops are only
   rewritten when their bytes change — otherwise every re-run throws away the
   cache and re-spends GPU minutes.

13. **Scanned PDFs are handled by the same path**: a page with almost no text
    layer and no detected regions becomes one full-page region and goes to the
    VLM whole. Untested here — this PDF has a good text layer.

14. **Wide tables are typeset sideways, and everything downstream breaks quietly
    if you do not notice.** Pages 4 and 5 — Table I and its continuation — are
    rotated 90° (every text line reports `dir == (0,-1)`). Consequences:
    PyMuPDF's `find_tables` walks the grid along the wrong axis, so
    `p004_table_i_pymupdf.csv` came out transposed with a blank row between every
    real one, and the crop reached the VLM lying on its side. `_text_rotation()`
    now reads the dominant line direction inside each region; `_render()`
    prerotates the clip upright (and picks its DPI from the page-space *height*,
    or the crop comes out at the wrong scale), and `_dump_table_csv()` re-reads
    the table with `page.set_rotation(...)` so `find_tables` works in upright
    space — better than transposing the extracted grid, because merge
    information only runs left-to-right and is meaningless on the wrong axis.
    The VLM did read the sideways crop correctly — the values were verified —
    but nothing about that was guaranteed, and the CSV fallback was unusable.

15. **Merged cells are recoverable — `extract()` just discards them.**
    `table.rows[i].cells[c] is None` is PyMuPDF's marker for "this column is
    swallowed by the merged cell to my left", and `extract()` renders those as
    `""`. So a header reading "Males" across four columns arrives as one label
    and three blanks, which is unusable in a CSV. `_unmerge()` walks
    `cells`/`extract()` together and repeats the owner's text into every column
    it covers. Two details matter: the hairline padding columns between ruled
    columns must be identified from the ORIGINAL values and dropped *after*
    filling (drop-last, or they come back full of repeats), and a cell merged
    across the whole row is a title, not a column group, so it is written once.

## Environment

- Use `/fsx/aamod.thakur/Software/pip_env/bin/python`; bare `pip` on PATH belongs
  to a different interpreter.
- Needs `pymupdf`, `openai`, `pillow`, `requests` (all already installed).
- The models are served by `../Cancer_Dataset_Generation/serve_local.sh`
  (`openai/gpt-oss-120b` on 8101, `Qwen/Qwen3-VL-32B-Instruct` on 8102, weights
  on `/opt/dlami/nvme/hf_models`).
