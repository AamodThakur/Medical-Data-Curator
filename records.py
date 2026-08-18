"""Turn text / transcribed markdown into schema records with the text model.

Two hard-won behaviours live here and are the reason this is not a one-liner
around the API:

  size a chunk by NUMERIC CELLS, not by rows. A chunk's cost is how many records
  must come OUT of it: 40 rows x 10 numeric columns is 400 records and overflows
  any output budget, while 40 rows of a text-only mapping table is nearly free.

  a truncated response cannot be fixed by retrying the same prompt. extract()
  reports finish_reason as a status and extract_rows() halves the fragment and
  retries. Without this, an overflowing chunk returns unparseable JSON and gets
  silently counted as "no records in this table".
"""

import json
import re
import threading
import time

import settings
from schema import (EMPTY_VALUES, FIELDS, METRIC_ALIASES, RECORD_FIELDS,
                    SEX_ALIASES, SYSTEM)

_client = None


def client():
    global _client
    if _client is None:
        from openai import OpenAI  # noqa: PLC0415
        _client = OpenAI(base_url=settings.TEXT_URL, api_key=settings.TEXT_API_KEY,
                         timeout=settings.REQUEST_TIMEOUT)
    return _client


def describe():
    return f"{settings.TEXT_MODEL} @ {settings.TEXT_URL}"


def health():
    """(ok, message). Catches 'forgot to start the server' before any work."""
    try:
        ids = {m.id for m in client().models.list().data}
    except Exception as exc:                                  # noqa: BLE001
        return False, f"{type(exc).__name__}: {str(exc)[:140]}"
    if settings.TEXT_MODEL not in ids:
        return False, f"{settings.TEXT_MODEL} not served; available: {sorted(ids)[:6]}"
    return True, describe()


def _extra_body():
    if "gpt-oss" in settings.TEXT_MODEL:
        return {"reasoning_effort": settings.TEXT_REASONING}
    return {}


# ---------------------------------------------------------------- rate limiter
class TokenBudget:
    """Sliding 60s window over prompt+completion tokens; tpm<=0 disables it."""

    def __init__(self, tpm):
        self.tpm = tpm
        self.events = []
        self.lock = threading.Lock()

    def reserve(self, tokens):
        if self.tpm <= 0:
            return
        while True:
            with self.lock:
                now = time.time()
                self.events = [(t, n) for t, n in self.events if now - t < 60]
                used = sum(n for _, n in self.events)
                if used + tokens <= self.tpm or not self.events:
                    self.events.append((now, tokens))
                    return
                wait = 60 - (now - self.events[0][0]) + 0.5
            print(f"    [rate-limit] {used}/{self.tpm} tok in window, sleeping {wait:.0f}s")
            time.sleep(max(wait, 1))

    def record(self, actual, estimated):
        if self.tpm <= 0:
            return
        with self.lock:
            if self.events:
                t, _ = self.events[-1]
                self.events[-1] = (t, max(actual, estimated))


BUDGET = TokenBudget(settings.TOKENS_PER_MIN)


def est_tokens(text):
    return max(1, len(text) // 3)          # deliberately pessimistic


# --------------------------------------------------------------------- parsing
_NUM = re.compile(r"^[-+]?(\d{1,3}(,\d{3})+|\d+)(\.\d+)?\s*(%|per\s*100\s*000)?$")


def numeric_cells(cells):
    """How many of these cells are numbers - i.e. how many records they imply."""
    n = 0
    for c in cells:
        c = str(c).strip().strip("*†‡")
        c = re.sub(r"\((?:95%\s*)?(?:CI)?[^)]*\)", "", c).strip()
        if c and c.lower() not in EMPTY_VALUES and _NUM.match(c):
            n += 1
    return n


def _parse(raw):
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", raw, re.S)
        if not m:
            return None
        try:
            data = json.loads(m.group(0))
        except json.JSONDecodeError:
            return None
    if isinstance(data, list):
        data = {"records": data}
    recs = data.get("records", data.get("data", []))
    return recs if isinstance(recs, list) else None


def clean(recs, defaults):
    """Coerce model output into the schema. Provenance always wins over the model."""
    out = []
    for r in recs:
        if not isinstance(r, dict):
            continue
        rec = dict.fromkeys(FIELDS, "")
        for k, v in r.items():
            key = str(k).strip().lower()
            if key in RECORD_FIELDS and v is not None:
                rec[key] = v if isinstance(v, (int, float)) else str(v).strip()
        rec.update(defaults)                    # source_* set by the pipeline
        if str(rec["value"]).strip().lower() in EMPTY_VALUES:
            continue
        sex = str(rec["sex"]).strip().lower()
        rec["sex"] = SEX_ALIASES.get(sex, sex)
        metric = re.sub(r"[^a-z0-9]+", "_", str(rec["metric"]).strip().lower()).strip("_")
        rec["metric"] = METRIC_ALIASES.get(metric, metric)
        out.append(rec)
    return out


def _content(resp):
    """Final answer text, with a reasoning model's scratchpad stripped."""
    msg = resp.choices[0].message
    text = (msg.content or "") or (getattr(msg, "reasoning_content", None) or "")
    return re.sub(r"^.*?</think>", "", text, flags=re.S).strip()


# --------------------------------------------------------------------- calling
def extract(prompt, defaults, max_retries=3, system=SYSTEM):
    """One extraction call -> (records, tokens, status).

    status: "ok" | "truncated" | "unparseable" | "failed". Anything but "ok"
    means the caller should retry on less input.
    """
    reserve = est_tokens(system + prompt) + 1600
    for attempt in range(max_retries):
        BUDGET.reserve(reserve)
        try:
            resp = client().chat.completions.create(
                model=settings.TEXT_MODEL,
                messages=[{"role": "system", "content": system},
                          {"role": "user", "content": prompt}],
                response_format={"type": "json_object"},
                temperature=0,
                max_tokens=settings.MAX_OUTPUT_TOKENS,
                extra_body=_extra_body() or None,
            )
        except Exception as exc:                              # noqa: BLE001
            msg = str(exc)
            if "rate_limit" in msg or "429" in msg:
                wait = 20.0
                m = re.search(r"try again in ([\d.]+)s", msg)
                if m:
                    wait = float(m.group(1)) + 1
                print(f"    [429] sleeping {wait:.0f}s")
                time.sleep(wait)
                continue
            if attempt == max_retries - 1:
                print(f"    [llm] giving up: {msg[:160]}")
                return [], 0, "failed"
            time.sleep(3)
            continue

        used = getattr(resp.usage, "total_tokens", reserve)
        BUDGET.record(used, reserve)
        truncated = resp.choices[0].finish_reason == "length"
        recs = _parse(_content(resp))
        if recs is None:
            if truncated:
                return [], used, "truncated"
            if attempt == max_retries - 1:
                return [], used, "unparseable"
            continue
        return clean(recs, defaults), used, ("truncated" if truncated else "ok")
    return [], 0, "failed"


def short_rows(rows, recs):
    """Rows whose numbers are not all present in `recs`.

    A record is attributed to a row by its VALUE rather than by its site name:
    the model normalises labels ("Lung (C33-34)" -> cancer_site "Lung", icd10
    "C33-34") but it copies numbers verbatim, so the value is the only field that
    can be matched back to a printed cell. Thousands separators are stripped on
    both sides before comparing.
    """
    out = []
    for lineno, line in rows:
        want = numeric_cells(line.split("|"))
        if want == 0:
            continue
        flat = line.replace(",", "")
        have = sum(1 for r in recs
                   if str(r.get("value", "")).replace(",", "") in flat)
        if have < want:
            out.append((lineno, line))
    return out


def extract_rows(rows, build_prompt, build_ref, defaults, min_rows=1,
                 min_coverage=None, repairs=2):
    """Extract numbered rows, retrying whatever the model left behind.

    `rows` is [(line_no, line_text), ...]; the returned records carry a
    source_ref naming the line range they came from. -> (records, tokens, calls)

    Truncation is not the only way a call loses data. A model handed ~20 wide
    rows will sometimes return perfectly valid JSON that simply stops after the
    first dozen - finish_reason "stop", no error, and the missing rows look
    exactly like a table that had no numbers in them. Two guards:

      coverage  the fragment's numeric cells are counted up front; a response
                recovering less than min_coverage of them is treated like a
                truncated one and the fragment is halved.
      repair    even a response that clears the bar drops the odd cell (a row's
                "Both sexes" columns, one sex's cumulative risk). Those rows are
                identified by value and re-asked on their own, which is far
                cheaper than splitting the whole fragment down to single rows.
    """
    min_coverage = settings.MIN_COVERAGE if min_coverage is None else min_coverage
    ref = build_ref(rows[0][0], rows[-1][0])
    recs, used, status = extract(build_prompt([r for _, r in rows]),
                                 {**defaults, "source_ref": ref})
    expected = sum(numeric_cells(line.split("|")) for _, line in rows)
    if status == "ok" and expected >= 4 and len(recs) < min_coverage * expected:
        status = f"incomplete ({len(recs)} records for ~{expected} numbers)"

    if status.startswith("ok") or status == "failed" or len(rows) <= min_rows:
        if not (status.startswith("ok") or status == "failed"):
            print(f"    [llm] {ref}: {status} and cannot split further")
        calls = 1
        # Targeted repair of the rows that came back with cells missing.
        missing = short_rows(rows, recs) if status.startswith("ok") and repairs else []
        if missing and len(missing) < len(rows):
            print(f"    [llm] {ref}: {len(missing)} of {len(rows)} rows incomplete "
                  f"-> re-asking those rows")
            extra, t, c = extract_rows(missing, build_prompt, build_ref, defaults,
                                       min_rows, min_coverage, repairs - 1)
            recs += extra
            used += t
            calls += c
        return recs, used, calls

    mid = len(rows) // 2
    print(f"    [llm] {ref}: {status} -> splitting into {mid} + {len(rows) - mid} rows")
    left, t_l, c_l = extract_rows(rows[:mid], build_prompt, build_ref, defaults,
                                  min_rows, min_coverage, repairs)
    right, t_r, c_r = extract_rows(rows[mid:], build_prompt, build_ref, defaults,
                                   min_rows, min_coverage, repairs)
    return left + right, used + t_l + t_r, 1 + c_l + c_r
