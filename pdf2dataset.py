"""PDF -> dataset. Works on any PDF; nothing about a specific paper is hardcoded.

    python pdf2dataset.py pdfs/paper.pdf
    python pdf2dataset.py pdfs/*.pdf --out out
    python pdf2dataset.py https://example.org/article/     # downloads the PDF first

One pass does everything: layout detection and crop rendering, the narrative text,
the tables and figures, then the merge. Per PDF it writes
out/<source_id>/{text.txt, regions/*.png, regions/*_transcription.md,
regions/*_pymupdf.csv, records.json, report.json}; the merged deliverable is
out/dataset/cancer_dataset.csv.

Re-runs are cheap where it counts: a figure/table transcription is reused while it
is newer than its crop (PDF2DS_REDO_VISION=1 forces a re-read).
"""

import argparse
import json
import sys
import time
from pathlib import Path

import dataset
import pdf_layout
import records
import settings
import vlm
from schema import TEXT_PROMPT


def _fmt(n):
    return f"{n:,}"


def process(pdf, out_root, args):
    """Run one PDF end to end. Returns (records, stats)."""
    t0 = time.time()
    src_dir = Path(out_root) / pdf_layout.slug(Path(pdf).stem)
    doc = pdf_layout.load(pdf, src_dir, pages=args.pages, url=args.url or "",
                          title=args.title, keep_refs=args.keep_refs)

    print(f"\n=== {doc.source_id}  ({doc.page_count} pages)")
    print(f"    title: {doc.title[:100]}")
    print(f"    text : {_fmt(len(doc.text))} chars"
          + ("   [no text layer - treating as a scan]" if doc.scanned else ""))
    print(f"    regions: {len(doc.regions)}")
    for r in doc.regions:
        print(f"      {r.id:<34} {r.kind:<7} {r.width_px}x{r.height_px}px "
              f"p{r.page} {'+csv' if r.csv_path else '   '} {r.caption[:58]}")

    defaults = {"source_id": doc.source_id, "source_title": doc.title,
                "source_url": doc.url}
    out, tokens, calls = [], 0, 0

    # ------------------------------------------------------------ narrative text
    if doc.text.strip():
        chunks = pdf_layout.text_chunks(doc.text)
        print(f"    [text] {len(chunks)} chunk(s)")
        for i, chunk in enumerate(chunks, 1):
            ref = f"body text chunk {i}/{len(chunks)}"
            recs, used, status = records.extract(
                TEXT_PROMPT.format(title=doc.title, ref=ref, text=chunk),
                {**defaults, "source_ref": ref})
            tokens += used
            calls += 1
            out += recs
            print(f"      chunk {i}/{len(chunks)}: {len(recs):4d} records  {status}")

    # ------------------------------------------------- tables, figures, scans
    for r in doc.regions:
        recs, transcription, used, n = vlm.read_region(
            r.image_path, label=r.label, caption=r.caption, title=doc.title,
            kind=r.kind,
            defaults={**defaults, "source_ref": f"{r.label} (p{r.page}, {r.kind})"})
        tokens += used
        calls += n
        out += recs
        print(f"      {r.label:<16} {len(recs):4d} records  "
              f"({len(transcription)}ch transcription, {n} call(s))")

    stats = {"regions": len(doc.regions), "text_chars": len(doc.text),
             "records": len(out), "tokens": tokens, "calls": calls,
             "seconds": round(time.time() - t0, 1)}
    (src_dir / "records.json").write_text(json.dumps(out, indent=1, default=str))
    (src_dir / "report.json").write_text(json.dumps(
        {"source_id": doc.source_id, "title": doc.title, "url": doc.url,
         "pdf": str(Path(pdf).resolve()), **stats,
         "regions_detail": [{"id": r.id, "page": r.page, "kind": r.kind,
                             "label": r.label, "caption": r.caption,
                             "detectors": list(r.detectors),
                             "rotation": r.rotation,
                             "px": [r.width_px, r.height_px]} for r in doc.regions]},
        indent=1))
    print(f"    -> {_fmt(len(out))} records, {calls} calls, {_fmt(tokens)} tokens, "
          f"{stats['seconds']}s")
    return out, stats


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help="PDF paths, or URLs to download first")
    ap.add_argument("--out", default="out", help="output root (default: out)")
    ap.add_argument("--pdf-dir", default="pdfs", help="where downloaded PDFs land")
    ap.add_argument("--pages", help="page range, e.g. 4-8 or 1,4,6-7")
    ap.add_argument("--url", default="", help="source_url recorded for the dataset")
    ap.add_argument("--title", help="override the detected paper title")
    ap.add_argument("--name", default="cancer_dataset", help="output dataset basename")
    ap.add_argument("--keep-refs", action="store_true",
                    help="do not drop everything after the References heading")
    ap.add_argument("--text-url"), ap.add_argument("--text-model")
    ap.add_argument("--vision-url"), ap.add_argument("--vision-model")
    args = ap.parse_args(argv)

    for flag, key in (("text_url", "TEXT_URL"), ("text_model", "TEXT_MODEL"),
                      ("vision_url", "VISION_URL"), ("vision_model", "VISION_MODEL")):
        if getattr(args, flag):
            setattr(settings, key, getattr(args, flag))

    if args.pages:
        pages = set()
        for part in args.pages.split(","):
            if "-" in part:
                a, b = part.split("-")
                pages |= set(range(int(a), int(b) + 1))
            else:
                pages.add(int(part))
        args.pages = sorted(pages)

    out_root = Path(args.out)
    ds_dir = out_root / "dataset"

    pdfs = []
    for item in args.inputs:
        if item.startswith(("http://", "https://")):
            import fetch_pdf  # noqa: PLC0415
            pdfs.append(fetch_pdf.download(item, args.pdf_dir))
        else:
            p = Path(item)
            if not p.exists():
                ap.error(f"no such file: {p}")
            pdfs.append(p)

    # Fail fast on a server that is not up, rather than after the layout pass.
    for name, check in (("text  ", records.health), ("vision", vlm.health)):
        ok, msg = check()
        print(f"{name}: {'OK' if ok else 'DOWN'}  {msg}")
        if not ok:
            return (f"{name.strip()} model unreachable: {msg}\n"
                    f"  start the servers first: serve_local.sh start")

    allrecs, stats = [], {}
    for pdf in pdfs:
        recs, st = process(pdf, out_root, args)
        allrecs += recs
        stats[pdf_layout.slug(pdf.stem)] = st

    report = dataset.write(allrecs, ds_dir, args.name, stats)
    print(f"\n=== dataset: {_fmt(report['records_raw'])} raw -> "
          f"{_fmt(report['records_unique'])} unique records, "
          f"{report['sites']} sites, {len(report['metrics'])} metrics")
    print(f"    {ds_dir / (args.name + '.csv')}")
    for metric, n in list(report["metrics"].items())[:12]:
        print(f"      {metric:<28} {n}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
