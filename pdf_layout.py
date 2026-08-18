"""PDF -> (narrative text, region crops) for any PDF, with no per-paper rules.

Everything here is geometry and generic layout heuristics:

  regions   candidate rectangles come from three independent detectors, because
            no single one is enough: PyMuPDF's find_tables (ruled tables),
            cluster_drawings (charts drawn as vector paths - which is how most
            journals ship figures, so get_images finds nothing), and image rects
            (scanned or raster figures). Overlapping candidates are merged.
  captions  a nearby text block starting "Table 2", "Fig. 1", "Supplementary
            Table I", ... names the region, and its number is what ends up in
            source_ref. Assignment is caption-driven and side-aware: a figure
            caption claims what is ABOVE it, a table caption what is BELOW or
            AROUND it. Nearest-block-wins is not enough - on a page with a chart
            between two figure captions it hands the chart to the wrong one.
            Every region a caption claims on its side becomes one region, which
            is what makes a multi-panel figure come out as a single image.
  kind      taken from the caption word, NOT from the detector. This matters:
            find_tables happily reports a gridded chart as a table, and a table
            with no ruling lines only shows up as a drawing cluster.
  contd.    a captionless region at the top of a page inherits the previous
            page's label with "(contd.)", so the tail of a table that spans
            pages keeps the identity of its head instead of becoming "Page 5
            region 1".
  text      blocks that are not inside a region and are not captions, in reading
            order (with a gutter test so two-column papers do not interleave).
  scans     a page with almost no text layer and no regions becomes one
            full-page region, so an image-only PDF still goes through the VLM.

Crops are rendered at a DPI computed per region so the PNG lands near
settings.RENDER_TARGET_WIDTH: a 500pt-wide table and a 120pt-wide inset must not
be rendered at the same DPI, or one of them is unreadable.
"""

import csv
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf

import settings

# "Table 2", "Table II.", "Fig 3", "Fig. 1a", "Figure 4:", "Chart 2",
# "Supplementary Table I", "Appendix Table 3", "eTable 2", "Exhibit 1"
CAPTION_RE = re.compile(
    r"^\s*(?P<prefix>(?:supplementary|supplemental|suppl|appendix|annexure|annex|"
    r"online|web|extended\s+data|e)\s*)?"
    r"(?P<word>table|tab|fig(?:ure)?|chart|graph|exhibit|plate|scheme|box)"
    r"\.?\s*(?P<num>[0-9]{1,3}[a-z]?|[IVXLC]{1,6}[a-z]?)\s*[.:)–—-]?\s+(?P<rest>\S.*)?$",
    re.I)
FIGURE_WORDS = {"fig", "figure", "chart", "graph", "plate", "scheme"}
REFS_RE = re.compile(r"^\s*(references|bibliography|literature cited)\s*:?\s*$", re.I)


@dataclass
class Region:
    """One table / figure / scanned page, as an image plus what we know about it."""
    id: str
    page: int                 # 1-based
    kind: str                 # "table" | "figure" | "page"
    label: str                # "Table II", "Fig. 1", "Page 7" ...
    caption: str
    bbox: tuple
    detectors: tuple = ()
    rotation: int = 0         # 0 | 90 | 270: how the region's own text is set
    image_path: Path = None
    width_px: int = 0
    height_px: int = 0
    csv_path: Path = None     # PyMuPDF's own table read, when it found one


@dataclass
class Document:
    path: Path
    source_id: str
    title: str
    url: str
    page_count: int
    text: str
    regions: list = field(default_factory=list)
    scanned: bool = False


# ------------------------------------------------------------------ geometry
def _area(r):
    return max(0.0, r[2] - r[0]) * max(0.0, r[3] - r[1])


def _union(a, b):
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


def _intersects(a, b, pad=0.0):
    return not (a[2] + pad < b[0] or b[2] + pad < a[0]
                or a[3] + pad < b[1] or b[3] + pad < a[1])


def _contained(inner, outer, frac=0.6):
    """True if `frac` of inner's area falls inside outer."""
    ix = max(0.0, min(inner[2], outer[2]) - max(inner[0], outer[0]))
    iy = max(0.0, min(inner[3], outer[3]) - max(inner[1], outer[1]))
    a = _area(inner)
    return a > 0 and (ix * iy) / a >= frac


def _merge_boxes(boxes, gap):
    """Union-merge boxes that touch or nearly touch. Keeps each box's tags."""
    items = [(b, set(t)) for b, t in boxes]
    changed = True
    while changed:
        changed = False
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                if _intersects(items[i][0], items[j][0], gap):
                    items[i] = (_union(items[i][0], items[j][0]),
                                items[i][1] | items[j][1])
                    items.pop(j)
                    changed = True
                    break
            if changed:
                break
    return items


def _x_overlap(a, b):
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0]))


def _inflate(b, pad):
    return (b[0] - pad, b[1] - pad, b[2] + pad, b[3] + pad)


def _grow_to_text(bbox, blocks, page_rect, pad=None):
    """Grow a region to include the text that belongs to it.

    Detectors return the ink: a chart's cluster stops at the axis line, so tick
    labels, axis titles and data labels - all of which are text - fall outside
    it and get cropped off. Two passes, because the first pass' growth can bring
    a further label within reach.
    """
    pad = settings.REGION_TEXT_PAD if pad is None else pad
    for _ in range(2):
        grown = bbox
        for tbox, _text in blocks:
            if _contained(tbox, _inflate(bbox, pad), 0.6):
                grown = _union(grown, tbox)
        if grown == bbox:
            break
        bbox = grown
    return (max(bbox[0], page_rect[0]), max(bbox[1], page_rect[1]),
            min(bbox[2], page_rect[2]), min(bbox[3], page_rect[3]))


# ------------------------------------------------------------------- captions
def _blocks(page):
    """Text blocks as (bbox, text), dropping empties and pure page furniture."""
    out = []
    for x0, y0, x1, y1, text, _no, btype in page.get_text("blocks"):
        if btype != 0:
            continue
        text = text.strip()
        if text:
            out.append(((x0, y0, x1, y1), text))
    return out


def _caption_blocks(blocks):
    """Blocks that open with a caption marker, as (bbox, label, kind, text)."""
    out = []
    for bbox, text in blocks:
        first = text.split("\n", 1)[0]
        m = CAPTION_RE.match(first)
        if not m:
            continue
        word, num = m.group("word"), m.group("num")
        # A body sentence like "Table I presents the estimated ..." is not a
        # caption; a real caption's first line names the thing being shown.
        rest = (m.group("rest") or "")
        if re.match(r"^(presents|shows|gives|provides|lists|summari[sz]es|reports|"
                    r"describes|indicates|depicts|illustrates|contains|and |or |is |are )",
                    rest, re.I):
            continue
        prefix = (m.group("prefix") or "").strip()
        label = " ".join(x for x in (
            prefix.title(), word.title().rstrip("."),
            num.upper() if num.isalpha() else num) if x)
        kind = "figure" if word.lower().rstrip(".") in FIGURE_WORDS else "table"
        out.append((bbox, label, kind, " ".join(text.split())))
    return out


def _claims(cbox, kind, bbox, tol=4.0):
    """Does a caption at `cbox` own the region at `bbox`? -> gap, or None.

    Side matters, and it is the caption's word that decides which side: journals
    put a figure caption under its figure and a table caption over its table.
    Distance alone mis-assigns a chart that sits between two figure captions.
    """
    if _x_overlap(cbox, bbox) < 0.25 * min(cbox[2] - cbox[0], bbox[2] - bbox[0]):
        return None
    above = cbox[1] - bbox[3]          # region sits above the caption
    below = bbox[1] - cbox[3]          # region sits below the caption
    inside = _contained(cbox, bbox, 0.5)
    if kind == "figure":
        gap = above
    else:
        gap = -1.0 if inside else below
    return gap if -tol <= gap <= settings.CAPTION_MAX_GAP else None


# -------------------------------------------------------------- reading order
def _gutter(blocks, page_rect):
    """x of a blank vertical gutter near the middle, or None for one column."""
    if len(blocks) < 4:
        return None
    mid_lo, mid_hi = page_rect[2] * 0.40, page_rect[2] * 0.60
    for x in [page_rect[2] * f for f in (0.46, 0.48, 0.50, 0.52, 0.54)]:
        if not (mid_lo <= x <= mid_hi):
            continue
        crossing = [b for b, _ in blocks if b[0] < x - 2 < x + 2 < b[2]]
        # A table or a full-width figure legitimately spans the gutter; only the
        # body text decides the column count.
        if len(crossing) <= max(1, len(blocks) // 8):
            return x
    return None


def _reading_order(blocks, page_rect):
    gut = _gutter(blocks, page_rect)
    if gut is None:
        return sorted(blocks, key=lambda kv: (round(kv[0][1], 1), kv[0][0]))
    left = [kv for kv in blocks if kv[0][2] <= gut + 2]
    right = [kv for kv in blocks if kv[0][0] >= gut - 2]
    wide = [kv for kv in blocks if kv not in left and kv not in right]
    key = lambda kv: (round(kv[0][1], 1), kv[0][0])  # noqa: E731
    return sorted(wide, key=key) + sorted(left, key=key) + sorted(right, key=key)


# ------------------------------------------------------------------ rendering
def _text_rotation(page, bbox):
    """0 / 90 / 270 - how the text inside this region is set on the page.

    Wide tables are routinely typeset sideways (Table I here fills a portrait
    page rotated 90 degrees). Two things then go wrong unless it is detected:
    the crop reaches the VLM lying on its side, and PyMuPDF's table grid comes
    out transposed with a blank row between every real one.
    """
    dirs = {}
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            lb = line["bbox"]
            if not _contained(lb, bbox, 0.6):
                continue
            d = tuple(round(x) for x in line["dir"])
            dirs[d] = dirs.get(d, 0) + 1
    if not dirs:
        return 0
    dom = max(dirs, key=dirs.get)
    return {(0, -1): 90, (0, 1): 270}.get(dom, 0)


def _render(page, bbox, out_path, rotation=0):
    """Render a clip so its (upright) width lands near RENDER_TARGET_WIDTH.

    Writes only when the bytes change: transcriptions are cached against the
    image's mtime, and rewriting an identical PNG would throw that cache away.
    """
    # For sideways text the page-space height becomes the upright width, so the
    # DPI must be picked from that or the crop comes out at the wrong scale.
    w_pt = max(1.0, (bbox[3] - bbox[1]) if rotation else (bbox[2] - bbox[0]))
    dpi = int(settings.RENDER_TARGET_WIDTH / (w_pt / 72.0))
    dpi = max(settings.RENDER_MIN_DPI, min(settings.RENDER_MAX_DPI, dpi))
    if w_pt / 72.0 * dpi > settings.RENDER_MAX_WIDTH:
        dpi = int(settings.RENDER_MAX_WIDTH / (w_pt / 72.0))
    # prerotate turns the clip upright inside the pixmap itself, so the PNG on
    # disk reads left-to-right like any other crop.
    mat = pymupdf.Matrix(dpi / 72.0, dpi / 72.0)
    if rotation:
        mat = mat.prerotate(rotation)
    pix = page.get_pixmap(clip=pymupdf.Rect(bbox), matrix=mat)
    data = pix.tobytes("png")
    if not (out_path.exists() and out_path.read_bytes() == data):
        out_path.write_bytes(data)
    return pix.width, pix.height


def _trim_grid(rows):
    """Drop rows and columns that are entirely empty."""
    rows = [r for r in rows if any(str(c).strip() for c in r)]
    if not rows:
        return []
    width = max(len(r) for r in rows)
    rows = [list(r) + [""] * (width - len(r)) for r in rows]
    keep = [i for i in range(width) if any(str(r[i]).strip() for r in rows)]
    return [[r[i] for i in keep] for r in rows]


def _unmerge(table):
    """Table -> rows of text with merged cells repeated across every column.

    PyMuPDF marks a merged cell by giving the columns it swallows `cells[c] is
    None`, and `extract()` renders those as "" - so a header that reads
    "Males" over four columns arrives as one "Males" and three blanks, and the
    column meaning is lost. CSV has no merged cells, so the honest
    representation is to repeat the label: Males,Males,Males,Males.

    Padding columns (the hairline gaps between ruled columns, empty in every
    row) are identified from the ORIGINAL values and dropped afterwards -
    filling first and dropping later would resurrect them full of repeats.
    """
    values = [["" if c is None else str(c).replace("\n", " ").strip()
               for c in row] for row in table.extract()]
    present = [[c is not None for c in row.cells] for row in table.rows]
    width = max((len(r) for r in values), default=0)
    if not width:
        return []
    values = [r + [""] * (width - len(r)) for r in values]
    present = [r + [True] * (width - len(r)) for r in present]
    present += [[True] * width] * (len(values) - len(present))

    empty_cols = {ci for ci in range(width)
                  if not any(str(r[ci]).strip() for r in values)}

    out = []
    for vrow, prow in zip(values, present):
        row, owner = list(vrow), ""
        for ci in range(width):
            if prow[ci]:
                owner = row[ci]
            elif owner:
                row[ci] = owner          # continuation of a merged cell
        row = [v for ci, v in enumerate(row) if ci not in empty_cols]
        # A cell merged across the WHOLE row is a title or a footnote, not a
        # column group; repeating it in every column is just noise.
        filled = [v for v in row if str(v).strip()]
        if len(row) > 1 and len(filled) == len(row) and len(set(filled)) == 1:
            row = [row[0]] + [""] * (len(row) - 1)
        out.append(row)
    return out


def _dump_table_csv(page, region, tables, out_path):
    """PyMuPDF's own read of any ruled table inside this region.

    Kept because it needs no model at all: if the VLM is unavailable or wrong,
    the numbers are still on disk. Three repairs make it actually readable:
    merged cells are repeated (see _unmerge), empty rows/columns from the ruling
    lines are dropped, and a sideways table is re-read with the page rotated
    upright - which is both simpler and better than transposing the grid, since
    merge information only runs left-to-right and is meaningless on the wrong
    axis.
    """
    rot = region.rotation
    if rot:
        page.set_rotation(rot)
        try:
            tables = page.find_tables().tables
            clip = pymupdf.Rect(region.bbox) * page.rotation_matrix
            rows = [r for t in tables if _contained(tuple(t.bbox), tuple(clip), 0.5)
                    for r in _unmerge(t)]
        finally:
            page.set_rotation(0)
    else:
        rows = [r for t in tables if _contained(tuple(t.bbox), region.bbox, 0.5)
                for r in _unmerge(t)]
    rows = _trim_grid(rows)
    if not rows:
        return None
    with out_path.open("w", newline="") as fh:
        csv.writer(fh).writerows(rows)
    return out_path


# ---------------------------------------------------------------------- title
def _title(doc, page0):
    """PDF metadata title, else the largest-font line on page 1."""
    meta = (doc.metadata or {}).get("title", "") or ""
    meta = " ".join(meta.split())
    # Typesetting templates leave junk in this field ("TX_1~AT/TX_2~AT"), so a
    # metadata title has to look like prose before it is trusted.
    if (len(meta) > 15 and meta.count(" ") >= 2
            and not re.search(r"[~_|]{1,}|\.(pdf|doc|docx|qxd|indd)$", meta, re.I)):
        return meta
    # Largest-font run on page 1. A title usually wraps over two or three lines,
    # so keep every consecutive line set in the same size, not just the first.
    lines = []
    for block in page0.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            text = " ".join(s["text"] for s in line["spans"]).strip()
            size = max((s["size"] for s in line["spans"]), default=0.0)
            if text:
                lines.append((size, text))
    if not lines:
        return ""
    best_size = max(size for size, text in lines if len(text) >= 15)
    run, out = [], []
    for size, text in lines:
        if abs(size - best_size) < 0.6:
            run.append(text)
        elif run:
            out = out or run
            run = []
    return " ".join(out or run)


def slug(text):
    text = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_") or "document"


# ----------------------------------------------------------------------- load
def load(pdf_path, out_dir, pages=None, url="", title=None, keep_refs=False):
    """Parse a PDF into a Document. Writes text.txt and regions/*.png under out_dir."""
    pdf_path = Path(pdf_path)
    out_dir = Path(out_dir)
    reg_dir = out_dir / "regions"
    reg_dir.mkdir(parents=True, exist_ok=True)

    doc = pymupdf.open(pdf_path)
    wanted = set(pages) if pages else set(range(1, doc.page_count + 1))
    source_id = slug(pdf_path.stem)
    title = title or _title(doc, doc[0]) or pdf_path.stem

    regions, text_parts = [], []
    refs_started = False
    total_text = 0
    carry = None        # (label, caption, kind) of the last captioned region

    for pno in range(doc.page_count):
        if pno + 1 not in wanted:
            continue
        page = doc[pno]
        blocks = _blocks(page)
        captions = _caption_blocks(blocks)
        total_text += sum(len(t) for _, t in blocks)

        # -- candidate regions from three independent detectors ---------------
        try:
            tables = page.find_tables().tables
        except Exception:                                    # noqa: BLE001
            tables = []
        cands = [(tuple(t.bbox), {"table"}) for t in tables]
        try:
            cands += [(tuple(c), {"drawing"}) for c in page.cluster_drawings()]
        except Exception:                                    # noqa: BLE001
            pass
        for xref in {im[0] for im in page.get_images(full=True)}:
            for r in page.get_image_rects(xref):
                cands.append((tuple(r), {"image"}))
        cands = [(b, t) for b, t in cands
                 if _area(b) >= settings.MIN_REGION_AREA and _intersects(b, tuple(page.rect))]
        merged = _merge_boxes(cands, settings.REGION_MERGE_GAP)

        # -- caption-driven assignment: each caption claims its own side -------
        # Captions are taken nearest-first so that when two captions can both
        # claim a region, the closer one wins and the other keeps looking.
        free = [[bbox, set(tags)] for bbox, tags in merged]
        page_regions = []
        pairs = sorted(
            ((gap, ci, ri) for ci, c in enumerate(captions) for ri, r in enumerate(free)
             for gap in [_claims(c[0], c[2], r[0])] if gap is not None),
            key=lambda p: p[0])
        claimed_by = {}
        for _gap, ci, ri in pairs:
            claimed_by.setdefault(ri, ci)      # first (nearest) caption wins
        for ci, (cbox, label, kind, ctext) in enumerate(captions):
            mine = [ri for ri, owner in claimed_by.items() if owner == ci]
            if not mine:
                continue
            bbox = cbox                        # keep the caption in the crop
            tags = set()
            for ri in mine:
                bbox = _union(bbox, free[ri][0])
                tags |= free[ri][1]
            page_regions.append(Region(id="", page=pno + 1, kind=kind, label=label,
                                       caption=ctext, bbox=bbox,
                                       detectors=tuple(sorted(tags))))
        for ri, (bbox, tags) in enumerate(free):
            if ri in claimed_by:
                continue
            page_regions.append(Region(
                id="", page=pno + 1, kind=("table" if "table" in tags else "figure"),
                label="", caption="", bbox=bbox, detectors=tuple(sorted(tags))))

        # -- an image-only page: send the whole page ---------------------------
        page_chars = sum(len(t) for _, t in blocks)
        if not page_regions and page_chars < settings.SCANNED_PAGE_MAX_CHARS:
            page_regions.append(Region(id="", page=pno + 1, kind="page",
                                       label=f"Page {pno + 1}", caption="",
                                       bbox=tuple(page.rect), detectors=("page",)))

        # -- grow each region over its own labels (never over a caption) -------
        cap_boxes = {tuple(c[0]) for c in captions}
        body = [(b, t) for b, t in blocks if tuple(b) not in cap_boxes]
        for r in page_regions:
            if r.kind != "page":
                r.bbox = _grow_to_text(r.bbox, body, tuple(page.rect))

        page_regions.sort(key=lambda r: (r.bbox[1], r.bbox[0]))
        # A captionless region at the top of the page is the tail of the previous
        # page's table; give it that identity instead of "Page 5 region 1".
        top_margin = page.rect[1] + 0.2 * (page.rect[3] - page.rect[1])
        for r in page_regions:
            if not r.label and carry and r.bbox[1] <= top_margin:
                r.label = f"{carry[0]} (contd.)"
                r.caption, r.kind = carry[1], carry[2]
                break
        labelled = [r for r in page_regions if r.label and "(contd.)" not in r.label]
        carry = ((labelled[-1].label, labelled[-1].caption, labelled[-1].kind)
                 if labelled else carry)
        for i, r in enumerate(page_regions, 1):
            r.label = r.label or f"Page {r.page} region {i}"
            r.id = f"p{r.page:03d}_{slug(r.label)}"
            r.rotation = _text_rotation(page, r.bbox)
            r.image_path = reg_dir / f"{r.id}.png"
            r.width_px, r.height_px = _render(page, r.bbox, r.image_path, r.rotation)
            if "table" in r.detectors:
                r.csv_path = _dump_table_csv(page, r, tables,
                                             reg_dir / f"{r.id}_pymupdf.csv")
        regions += page_regions

        # -- narrative text: not in a region, not a caption --------------------
        keep = []
        for bbox, text in _reading_order(blocks, tuple(page.rect)):
            if any(_contained(bbox, r.bbox) for r in page_regions):
                continue
            if tuple(bbox) in cap_boxes:
                continue
            if REFS_RE.match(text.split("\n", 1)[0]) and not keep_refs:
                refs_started = True
            if refs_started and not keep_refs:
                continue
            keep.append(" ".join(text.split()))
        if keep:
            text_parts.append(f"[page {pno + 1}]\n" + "\n\n".join(keep))

    text = "\n\n".join(text_parts)
    (out_dir / "text.txt").write_text(text)
    scanned = total_text < settings.SCANNED_PAGE_MAX_CHARS * max(1, len(wanted))
    doc.close()
    return Document(path=pdf_path, source_id=source_id, title=" ".join(title.split()),
                    url=url, page_count=len(wanted), text=text, regions=regions,
                    scanned=scanned)


def text_chunks(text, max_chars=None):
    """Split narrative text on blank lines into call-sized chunks."""
    max_chars = max_chars or settings.TEXT_CHARS_PER_CHUNK
    chunks, cur = [], ""
    for para in text.split("\n\n"):
        if cur and len(cur) + len(para) + 2 > max_chars:
            chunks.append(cur)
            cur = para
        else:
            cur = f"{cur}\n\n{para}" if cur else para
    if cur.strip():
        chunks.append(cur)
    return chunks
