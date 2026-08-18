"""Knobs. Nothing here is specific to a paper, a journal or a link.

Every value can be overridden by an environment variable, and the ones that
matter per-run are also CLI flags on pdf2dataset.py. There is no source list and
no API key in this project: the input is whatever PDF path you pass in, and the
models are two OpenAI-compatible endpoints (locally served vLLM by default).
"""

import os

# ----------------------------------------------------------------- endpoints
# Any OpenAI-compatible server works (vLLM, llama.cpp, SGLang, a cloud API).
TEXT_URL = os.environ.get("PDF2DS_TEXT_URL", "http://127.0.0.1:8101/v1")
TEXT_MODEL = os.environ.get("PDF2DS_TEXT_MODEL", "openai/gpt-oss-120b")
TEXT_API_KEY = os.environ.get("PDF2DS_TEXT_API_KEY", "EMPTY")
# gpt-oss exposes a reasoning-effort knob. Extraction is transcription, not
# problem solving, so "low" is both faster and less prone to the model
# "improving" a printed number.
TEXT_REASONING = os.environ.get("PDF2DS_TEXT_REASONING", "low")

VISION_URL = os.environ.get("PDF2DS_VISION_URL", "http://127.0.0.1:8102/v1")
VISION_MODEL = os.environ.get("PDF2DS_VISION_MODEL", "Qwen/Qwen3-VL-32B-Instruct")
VISION_API_KEY = os.environ.get("PDF2DS_VISION_API_KEY", "EMPTY")

REQUEST_TIMEOUT = float(os.environ.get("PDF2DS_TIMEOUT", "900"))

# ------------------------------------------------------------------- budgets
# Output budget, not input: extraction emits one JSON object per number, so a
# wide table needs a lot of output tokens and a small cap truncates the JSON
# mid-record (see README, "chunk by numeric cells").
MAX_OUTPUT_TOKENS = int(os.environ.get("PDF2DS_MAX_OUTPUT_TOKENS", "24000"))
VISION_MAX_OUTPUT_TOKENS = int(os.environ.get("PDF2DS_VISION_MAX_OUTPUT_TOKENS", "12000"))
# Sliding-60s token budget for rate-limited endpoints. 0 = no limit (local).
TOKENS_PER_MIN = int(os.environ.get("PDF2DS_TPM", "0"))

# ------------------------------------------------------------------ chunking
# A chunk is sized by how many NUMERIC CELLS it contains, because that - not the
# row count - decides how many records must come out of the call.
CELLS_PER_CHUNK = int(os.environ.get("PDF2DS_CELLS_PER_CHUNK", "90"))
ROWS_PER_CHUNK = int(os.environ.get("PDF2DS_ROWS_PER_CHUNK", "40"))
# Narrative prose per call. Kept well below what the context could hold: a
# 20k-char chunk comes back with a different subset of its numbers on every run,
# because nothing about prose tells the model how many records to expect.
TEXT_CHARS_PER_CHUNK = int(os.environ.get("PDF2DS_TEXT_CHARS_PER_CHUNK", "5000"))
# A fragment whose response recovers less than this share of the numbers it
# contains is treated as incomplete and split - see README finding 9. Raise it
# towards 1.0 for more thorough (and more expensive) extraction.
MIN_COVERAGE = float(os.environ.get("PDF2DS_MIN_COVERAGE", "0.9"))
# Above this transcription length, records are extracted by the text model in
# fragments instead of by the VLM in one shot.
VLM_ONESHOT_MAX_CHARS = int(os.environ.get("PDF2DS_VLM_ONESHOT_MAX_CHARS", "6000"))

# -------------------------------------------------------------------- render
# Crops are rendered so their width lands in this band: below ~1500px, tick
# labels and dense grid cells are unreadable to any VLM; above ~2400px the image
# tokens stop paying for themselves.
RENDER_TARGET_WIDTH = int(os.environ.get("PDF2DS_RENDER_TARGET_WIDTH", "2000"))
RENDER_MAX_WIDTH = int(os.environ.get("PDF2DS_RENDER_MAX_WIDTH", "2400"))
RENDER_MIN_DPI = int(os.environ.get("PDF2DS_RENDER_MIN_DPI", "150"))
RENDER_MAX_DPI = int(os.environ.get("PDF2DS_RENDER_MAX_DPI", "600"))

# ------------------------------------------------------------------- layout
# A drawing cluster / image smaller than this (square points, 72pt = 1 inch) is
# a rule, a logo or an icon, not a table or a chart.
MIN_REGION_AREA = float(os.environ.get("PDF2DS_MIN_REGION_AREA", "18000"))
# Regions closer than this are treated as one (multi-panel figures, a table
# whose header rules are a separate drawing cluster).
REGION_MERGE_GAP = float(os.environ.get("PDF2DS_REGION_MERGE_GAP", "12"))
# A detected region covers the drawing only. Axis labels, tick labels and data
# labels are text and sit just outside it, so the box is grown to swallow text
# blocks within this many points - without it, crops arrive with "ung" instead
# of "Lung" and a bar's value label cut in half.
REGION_TEXT_PAD = float(os.environ.get("PDF2DS_REGION_TEXT_PAD", "26"))
# A page with less text than this and no regions is assumed to be a scan, and is
# sent to the VLM whole.
SCANNED_PAGE_MAX_CHARS = int(os.environ.get("PDF2DS_SCANNED_PAGE_MAX_CHARS", "200"))
# How far above/below a region to look for its caption.
CAPTION_MAX_GAP = float(os.environ.get("PDF2DS_CAPTION_MAX_GAP", "90"))

# Set to 1 to re-transcribe images that already have a cached transcription.
REDO_VISION = os.environ.get("PDF2DS_REDO_VISION", "") not in ("", "0", "false")
