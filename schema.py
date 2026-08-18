"""The dataset definition and every prompt, in one file.

This is the only domain-specific file in the project. Retargeting the pipeline at
a different kind of paper (drug trials, agricultural yields, ...) means editing
FIELDS, SYSTEM and METRIC_ALIASES here - the PDF layout, vision, chunking and
merge code below never mentions cancer.
"""

# Long / tidy format: one row per single published number. The three provenance
# columns are filled in by the pipeline, never by the model.
PROVENANCE_FIELDS = ["source_id", "source_title", "source_url", "source_ref"]
RECORD_FIELDS = [
    "region", "registry", "year", "cancer_site", "icd10", "sex",
    "metric", "value", "unit", "population_scope", "notes",
]
FIELDS = PROVENANCE_FIELDS + RECORD_FIELDS

# Order of columns in the written CSV (matches the schema documented in info.txt).
CSV_COLUMNS = [
    "source_id", "source_title", "source_url", "source_ref",
    "region", "registry", "year", "cancer_site", "icd10", "sex",
    "metric", "value", "unit", "population_scope", "notes",
]

SYSTEM = """You extract epidemiology statistics from cancer research papers into a normalised long-format dataset.

Return ONLY JSON of the form:
{"records": [{"cancer_site": str, "icd10": str, "sex": str, "region": str, "registry": str, "year": str, "metric": str, "value": number|str, "unit": str, "population_scope": str, "notes": str}]}

One record per single number. Rules:
- Copy numbers EXACTLY as printed (keep decimals; drop thousands separators; keep a value like "1 in 68" as a string).
- sex: one of "male", "female", "both", "" (unknown).
- metric: short snake_case name of what the number measures, e.g. cases, deaths, crude_rate, aar (age-adjusted rate), asr, cumulative_risk, percent_of_all_cancers, proportion, yll, yld, daly, mi_ratio, projected_cases, population, median_age.
- unit: e.g. "count", "per_100000", "percent", "years", "ratio", "".
- region: geography the number refers to (e.g. "India", "North East", "Delhi"); "" if not stated.
- registry: registry / data source name if the row names one, else "".
- year: the year(s) the number refers to as printed (e.g. "2022", "2015-2019"); "" if not stated.
- population_scope: qualifier such as "all sites", "all ages", "0-14 years", "males 15-44" if given.
- notes: only for a caveat that changes interpretation; otherwise "".
- NEVER invent, average, round or infer a number that is not printed. If a cell is empty, "-", "NR" or "NA", skip it.
- Skip reference lists, author affiliations, funding, ethics statements and page furniture.
- If the input contains no extractable statistic, return {"records": []}."""

# ------------------------------------------------------------------- prompts
TEXT_PROMPT = """Paper: {title}
Section of the article body ({ref}). Extract only statistics that are stated as numbers in this text.

{text}"""

TABLE_PROMPT = """Paper: {title}
{label}: {caption}

Extract every numeric cell of this table fragment as records. The first row is the header; a header like "Males | Cases" means sex=male, metric=cases.

{fragment}"""

FRAGMENT_PROMPT = """Paper: {title}
{label}: {caption}
This is a fragment of a transcription of {label} (a {kind}) from the PDF.

Turn every number below into a record.
- A value written "~123" was read off chart geometry rather than printed; put the bare number 123 in value.
- Skip anything marked UNREADABLE.

{fragment}"""

# ------------------------------------------------------------ vision prompts
TRANSCRIBE_SYSTEM = """You are a careful transcriber of tables and figures from research papers.

Transcribe what is printed in the image. Do not summarise, do not interpret, do not compute.

- If the image is a TABLE: reproduce it as a markdown table with every row and column, keeping the exact printed values. Emit exactly ONE header row: if the table has stacked headers, combine each column's labels into a single cell, e.g. "Males / Cases", "Males / AAR". Do not emit empty spacer columns - every column in the header must line up with the data below it.
- If the image is a BAR / LINE / PIE CHART: list every series and every category with its value. Give a value ONLY if it is printed on the chart (data label, axis annotation, inset table). If a value can only be read off the axis by eye, write it as "~<estimate>" and it will be recorded as approximate.
- If the image is a MAP or COLOUR-CODED MATRIX: transcribe the axis labels, the legend, and each cell's category or rank as printed.
- Transcribe axis titles, units, legend entries and footnote text verbatim.
- Write "UNREADABLE" for any label or cell you genuinely cannot make out. Never guess a number.

Output the transcription only - no preamble, no closing commentary."""

TRANSCRIBE_USER = """Paper: {title}
{label} caption: {caption}

Transcribe this image."""

VLM_EXTRACT_USER = """Paper: {title}
{label} caption: {caption}

Transcription of the image (produced from the same image, attached again so you can check it):
--- BEGIN TRANSCRIPTION ---
{transcription}
--- END TRANSCRIPTION ---

Turn every number in the transcription into a record.
- A value written "~123" is an estimate read off the chart; put the bare number 123 in value.
- Skip anything marked UNREADABLE."""

# --------------------------------------------------------------- normalising
# Independent calls invent different names for the same measure and fragment any
# group-by. Collapse them deterministically at merge time - cheaper and more
# reliable than another prompt round.
METRIC_ALIASES = {
    "number_of_cases": "cases", "number": "cases", "n": "cases", "count": "cases",
    "incident_cases": "cases", "estimated_cases": "cases", "case_count": "cases",
    "number_of_deaths": "deaths", "death_count": "deaths", "mortality": "deaths",
    "cr": "crude_rate", "crude_incidence_rate": "crude_rate", "cir": "crude_rate",
    "crude_rate_per_100000": "crude_rate",
    "aar": "aar", "age_adjusted_rate": "aar", "age_adjusted_incidence_rate": "aar",
    "aair": "aar", "asr": "aar", "age_standardised_rate": "aar",
    "age_standardized_rate": "aar", "asir": "aar",
    "cumulative_risk_one_in": "cumulative_risk", "cum_risk": "cumulative_risk",
    "percent": "percent_of_all_cancers", "percentage": "percent_of_all_cancers",
    "proportion_percent": "proportion", "percentage_of_total": "proportion",
    "dalys": "daly", "daly_rate": "daly_asr", "dalys_asr": "daly_asr",
    "ylls": "yll", "ylds": "yld", "yll_rate": "yll_asr",
    "projected_number_of_cases": "projected_cases", "projection": "projected_cases",
    "mi_ratio_percent": "mi_ratio", "m_i_ratio": "mi_ratio",
}

SEX_ALIASES = {
    "m": "male", "males": "male", "man": "male", "men": "male", "boys": "male",
    "f": "female", "females": "female", "woman": "female", "women": "female",
    "girls": "female",
    "total": "both", "both sexes": "both", "all": "both", "persons": "both",
    "combined": "both", "overall": "both", "t": "both",
}

# Values that mean "no data" and must not become rows.
EMPTY_VALUES = {"", "-", "--", "–", "—", "na", "n/a", "nr", "ns", "none", "null", "nil", "."}
