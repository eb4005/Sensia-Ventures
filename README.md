# Direct-mail campaign decision dashboard + AI assistant

**Quick start:** see **[RUN_INSTRUCTIONS.md](RUN_INSTRUCTIONS.md)**.

Full documentation covering architecture, metric definitions, data checks, findings and limitations is in **[DOCUMENTATION.md](DOCUMENTATION.md)**.

One Streamlit app with three tabs:

- **Dashboard**: volume mailed, actual Net P/L and Net P/L per 1,000 mailed; month comparison; segment and list-source performance; order-channel view; brand/category filters; and scale/pause/evidence actions with both rate and volume.
- **Assistant**: chat over the same metrics using Groq (`openai/gpt-oss-120b`, falling back to `qwen/qwen3.8-27b` and `openai/gpt-oss-20b`) with tool calling. Every answer shows the tool call, its parameters and the returned data. Filters carry forward across follow-ups.
- **Data quality & definitions**: every check run on load, plus the metric definitions.

## Run

```bash
pip install -r requirements.txt
cp .env.example .env              # then put your GROQ_API_KEY in .env
# put the three workbooks in data/raw/  (not committed):
#   Campaign Results.xlsx · Offer Catalog.xlsx · Campaign Response.xlsx
streamlit run app.py
```

Other entry points:

```bash
python -m src.load                # validate the workbooks, print the DQ report, save a snapshot
python -m src.cli                 # terminal version of the assistant (/refresh, /clear, /quit)
python -m pytest -q               # metric-rule tests
```

## Deploy (Streamlit Community Cloud)

1. At share.streamlit.io choose **Create app**, then pick this repo, branch `main` and main file `app.py`. Under *Advanced settings*, choose Python 3.12.
2. In *Secrets*, add `GROQ_API_KEY = "gsk_..."`.
3. The workbooks are not in the repo. On first open, the app shows an upload screen for the three files.
   - Uploads are kept in a temporary folder private to that browser session.
   - They are never written to the shared app disk, and other visitors cannot see them.

## Refreshing data (demo workflow)

Either **upload** the replacement workbook(s) under *Sidebar → Refresh from replacement workbook → Load uploads*, or **overwrite** the file in `data/raw/` and click *Reload data/raw*.

The previous load is kept as a snapshot (`data/snapshots/`). The chat gets a "data refreshed" marker, and the assistant's `what_changed` tool diffs old against new: records added, removed or changed, monthly totals, biggest movers, new labels and data-quality changes. Ask in the same chat: *"What changed, what deserves attention, and what should I do first?"*

## Architecture

```
data/raw/*.xlsx ──► src/load.py ──► fact table (1 row per record_id) + DQ report + snapshot
                                        │
                              src/metrics.py   ◄── single metric layer (read-only)
                               │            │
                         app.py dashboard   src/assistant.py ── Groq LLM (tool calling)
```

The LLM never computes numbers. It chooses a read-only tool (`query_metrics`, `compare_months`, `recommend_actions`, `list_values`, `data_status`, `what_changed`). Those tools run the same functions the dashboard uses.

## Metric definitions

| Metric | Definition |
|---|---|
| Month | Calendar month of `mail_date` |
| Mailed | `SUM(mailed)` |
| Net P/L | `SUM(net_pl)`: reported actual P/L. `predicted_pl` is never used as actual |
| Net P/L per 1,000 | `SUM(net_pl) / SUM(mailed) × 1000`: ratio of sums, never an average of row rates |
| Net orders per 1,000 | `SUM(net_orders) / SUM(mailed with response data) × 1000`, with `response_coverage` shown |
| Channel mix | mail / phone / web / unknown orders as reported; Unknown is a source bucket |

**Rules:**
- **Segment rankings:** named segments only (label trimmed of whitespace; blank = unnamed), at least **10,000 mailed after filters**, applied **separately within each month**, including the comparison month.
- **Unfiltered totals:** keep every row, including rows whose `offer_code` has no catalog match. Brand/category filters exclude those rows, and the UI says how many.
- **External lists:** `list_source == "External"` exactly.
- **Actions:**
  - **SCALE:** highest Net P/L per 1,000 among groups ≥ 10,000 mailed with positive P/L.
  - **PAUSE:** lowest Net P/L per 1,000 among groups ≥ 10,000 mailed with negative P/L.
  - **GATHER EVIDENCE:** strongest rate among groups with 2,000 to 10,000 mailed.

## How the data was checked (`src/load.py`, shown in the app)

- **Keys:** `record_id` is unique in Results and Response, and the Response join is one-to-one. The catalog `offer_code` is unique, and the catalog join is checked as many-to-one, so the join can never multiply rows.
- **Reconciliation:** row count, mailed and Net P/L after the joins must equal the source Results workbook.
- **Catalog:** offer codes without a match are reported. In the supplied data that is `HAR-M-ML118`: 32 rows, 42,204 mailed, P/L 16,839.46. It is kept in totals and not guessed to be `HAR-M-MG118`. Brand labels that differ only by case are merged (*House Of Man / House of Man / House of man*).
- **Segments:**
  - Whitespace is trimmed.
  - Labels that differ only by case stay separate, as the brief specifies, and are reported.
  - The 224 unlabelled rows (tiny "No category" seed rows) are kept in totals and excluded from rankings.
- **Response:**
  - 188 rows where the channels don't sum to `gross_orders` (mostly Unknown counted on top).
  - 13 rows where gross − refunds ≠ net orders.
  - Net orders are used as reported.
  - Records missing response data are excluded from order rates and the coverage is reported.
