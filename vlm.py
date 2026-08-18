"""Read a region crop with a vision model, in two passes.

  pass 1  transcribe the image verbatim to markdown. Cached next to the image,
          useful on its own, and it makes any wrong record traceable to what the
          model actually saw.
  pass 2  records JSON from that transcription. A small region goes back to the
          VLM with the image still attached so it can check itself; a dense one
          (a 40x10 table transcribes to tens of thousands of characters and
          hundreds of records) is fragmented and sent to the text model, which
          has the bigger output budget and the halve-and-retry path.

One-shot "image -> JSON" is deliberately not the default: on dense tables it
drops rows silently, and a dropped row looks exactly like a table with no data.
"""

import base64
import io
import re
from pathlib import Path

import records
import settings
from schema import (TRANSCRIBE_SYSTEM, TRANSCRIBE_USER, VLM_EXTRACT_USER,
                    FRAGMENT_PROMPT, SYSTEM)

_client = None


def client():
    global _client
    if _client is None:
        from openai import OpenAI  # noqa: PLC0415
        _client = OpenAI(base_url=settings.VISION_URL, api_key=settings.VISION_API_KEY,
                         timeout=settings.REQUEST_TIMEOUT)
    return _client


def health():
    try:
        ids = {m.id for m in client().models.list().data}
    except Exception as exc:                                  # noqa: BLE001
        return False, f"{type(exc).__name__}: {str(exc)[:140]}"
    if settings.VISION_MODEL not in ids:
        return False, f"{settings.VISION_MODEL} not served; available: {sorted(ids)[:6]}"
    return True, f"{settings.VISION_MODEL} @ {settings.VISION_URL}"


# ------------------------------------------------------------------ image prep
def encode(path):
    """data: URI for the crop, downscaled only if it exceeds the render cap.

    pdf_layout renders each region at a DPI that already targets the readable
    band, so there is normally nothing to do here - this is the guard for images
    handed in from elsewhere.
    """
    from PIL import Image  # noqa: PLC0415
    with Image.open(path) as im:
        im = im.convert("RGB")
        w, h = im.size
        if w > settings.RENDER_MAX_WIDTH:
            scale = settings.RENDER_MAX_WIDTH / w
            im = im.resize((int(w * scale), max(1, int(h * scale))), Image.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        dims = im.size
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode(), dims


def _call(messages, system, max_tokens):
    resp = client().chat.completions.create(
        model=settings.VISION_MODEL,
        messages=[{"role": "system", "content": system}] + messages,
        temperature=0,
        max_tokens=max_tokens,
    )
    msg = resp.choices[0].message
    text = (msg.content or "") or (getattr(msg, "reasoning_content", None) or "")
    text = re.sub(r"^.*?</think>", "", text, flags=re.S).strip()
    return text, getattr(resp.usage, "total_tokens", 0), resp.choices[0].finish_reason


def _image_msg(text, data_uri):
    return {"role": "user", "content": [
        {"type": "text", "text": text},
        {"type": "image_url", "image_url": {"url": data_uri}},
    ]}


def transcription_path(image_path):
    p = Path(image_path)
    return p.with_name(f"{p.stem}_transcription.md")


def transcribe(image_path, label="", caption="", title="", cache=True):
    """Pass 1. Returns (transcription, tokens, calls, data_uri).

    The cache is keyed on mtime: a transcription newer than its image is reused.
    pdf_layout only rewrites a PNG when its bytes change, so re-running the
    pipeline does not silently invalidate every cached transcription.
    """
    cache_path = transcription_path(image_path)
    if (cache and not settings.REDO_VISION and cache_path.exists()
            and cache_path.stat().st_mtime >= Path(image_path).stat().st_mtime):
        return cache_path.read_text(), 0, 0, None

    data_uri, _dims = encode(image_path)
    text, tokens, _fin = _call(
        [_image_msg(TRANSCRIBE_USER.format(title=title, label=label or "Region",
                                           caption=caption[:1200] or "(none)"),
                    data_uri)],
        TRANSCRIBE_SYSTEM, settings.VISION_MAX_OUTPUT_TOKENS)
    if cache:
        cache_path.write_text(text)
    return text, tokens, 1, data_uri


# ------------------------------------------------------- transcription chunking
_ROW = re.compile(r"^\s*\|.*\|\s*$")
_SEP = re.compile(r"^\s*\|[\s:|-]+\|\s*$")


def _blocks(transcription):
    """Split into ("table", [rows]) and ("prose", text) blocks."""
    out, table, prose = [], [], []

    def flush_prose():
        text = "\n".join(prose).strip()
        if text:
            out.append(("prose", text))
        prose.clear()

    def flush_table():
        if table:
            out.append(("table", list(table)))
        table.clear()

    for line in transcription.splitlines():
        if _ROW.match(line):
            if _SEP.match(line):          # markdown's |---| ruler carries no data
                continue
            flush_prose()
            table.append(line.rstrip())
        else:
            flush_table()
            prose.append(line)
    flush_table()
    flush_prose()
    return out


def fragments(transcription):
    """Yield (kind, prefix_lines, [(line_no, line)]) call-sized fragments.

    Lines are numbered against the stored transcription so a record's source_ref
    points back at it, and so records.extract_rows can halve a fragment.
    `prefix_lines` repeats the markdown header in every fragment - without it a
    fragment's columns have no meaning.
    """
    n = 0
    for kind, block in _blocks(transcription):
        if kind == "table":
            if len(block) < 2:
                continue
            # Stacked headers survive transcription ("| Site | Male | | | |" over
            # "| | Cases | CR | AAR |"), and repeating only the first row strips
            # every fragment of its column meaning. Header depth = the leading
            # rows that hold no number, capped at 3 and only when a numeric row
            # follows - a table that is text all the way down (a state ->
            # registry mapping) must not have its data swallowed into a header.
            depth = 1
            if any(records.numeric_cells(r.split("|")) for r in block[1:]):
                while (depth < min(3, len(block) - 1)
                       and not records.numeric_cells(block[depth].split("|"))):
                    depth += 1
            header, body = block[:depth], block[depth:]
            prefix = header + ["|" + "---|" * max(1, header[-1].count("|") - 1)]
        else:
            body = [ln for ln in block.splitlines() if ln.strip()]
            prefix = []
        rows, cells = [], 0
        for line in body:
            n += 1
            want = max(1, records.numeric_cells(line.split("|")))
            if rows and (cells + want > settings.CELLS_PER_CHUNK
                         or len(rows) >= settings.ROWS_PER_CHUNK):
                yield (kind, prefix, rows)
                rows, cells = [], 0
            rows.append((n, line))
            cells += want
        if rows:
            yield (kind, prefix, rows)


def _stamp(recs, label, kind, fragment):
    """Provenance note set here, never by the model. "~123" means read by eye."""
    base = f"read from {label} by vision model - verify against the {kind}"
    approx = " - APPROXIMATE, estimated from chart geometry, not printed"
    for r in recs:
        note = base + (approx if f"~{r['value']}" in fragment else "")
        own = str(r.get("notes", "")).strip()
        r["notes"] = f"{note}; {own}" if own and own.lower() not in note.lower() else note
    return recs


# ----------------------------------------------------------------------- entry
def read_region(image_path, label="", caption="", title="", kind="figure",
                defaults=None, transcription=None):
    """Both passes for one region. -> (records, transcription, tokens, calls)."""
    defaults = dict(defaults or {})
    tokens, calls, data_uri = 0, 0, None

    if transcription is None:
        transcription, t, c, data_uri = transcribe(image_path, label, caption, title)
        tokens += t
        calls += c
    if not transcription or transcription.strip().upper() in ("UNREADABLE", "NONE", ""):
        return [], transcription or "", tokens, calls

    ref = defaults.get("source_ref") or f"{label} ({kind}, vision model)"
    cap = caption[:1200] or "(none)"

    # One shot is only worth trying when the answer can physically fit in one
    # response. A 27x12 table implies ~330 records; asking for them in one call
    # burns a full output budget to produce truncated JSON every time.
    cells = sum(records.numeric_cells(ln.split("|")) for ln in transcription.splitlines())
    if (len(transcription) <= settings.VLM_ONESHOT_MAX_CHARS
            and cells <= settings.CELLS_PER_CHUNK):
        if data_uri is None:
            data_uri, _ = encode(image_path)
        raw, t, _fin = _call(
            [_image_msg(VLM_EXTRACT_USER.format(title=title, label=label or "Region",
                                                caption=cap, transcription=transcription),
                        data_uri)],
            SYSTEM, settings.MAX_OUTPUT_TOKENS)
        tokens += t
        calls += 1
        recs = records._parse(raw)
        if recs is not None:
            got = records.clean(recs, {**defaults, "source_ref": ref})
            return _stamp(got, label, kind, transcription), transcription, tokens, calls
        # Usually the JSON was cut off; retrying the same prompt cannot fix that.
        print(f"    [vlm] {label}: single-pass JSON unusable -> fragmenting")

    out = []
    frags = list(fragments(transcription))
    print(f"    [vlm] {label}: {len(transcription)}ch transcription "
          f"-> {len(frags)} text-model call(s)")
    for frag_kind, prefix, rows in frags:
        def build_prompt(lines, frag_kind=frag_kind, prefix=prefix):
            return FRAGMENT_PROMPT.format(
                title=title, label=label or "Region", caption=cap, kind=kind,
                fragment="\n".join(prefix + list(lines)))

        def build_ref(a, b):
            return f"{ref}, transcription lines {a}-{b}"

        got, used, n = records.extract_rows(rows, build_prompt, build_ref, defaults)
        tokens += used
        calls += n
        out += _stamp(got, label, kind, "\n".join(ln for _, ln in rows))
    return out, transcription, tokens, calls
