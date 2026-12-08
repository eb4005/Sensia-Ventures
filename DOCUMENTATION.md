# Campaign Decision Dashboard & AI Assistant: Documentation

**Purpose:** help a marketing lead decide which direct-mail campaigns to **scale**, which to **pause**, and where to **gather more evidence**. An AI assistant answers questions from the same metrics.

**Stack:** Python 3.12 · pandas · Streamlit · Plotly · Groq (`openai/gpt-oss-120b`) with tool calling.

---

## 1. Running it

```bash
pip install -r requirements.txt
# put your Groq key in .env (copy .env.example):  GROQ_API_KEY=gsk_...
# put the three workbooks in data/raw/:
#   Campaign Results.xlsx · Offer Catalog.xlsx · Campaign Response.xlsx
streamlit run app.py              # opens http://localhost:8501
```

| Command | What it does |
|---|---|
| `python -m src.load` | Validates the workbooks and prints the data-quality report |
| `python -m src.cli` | Terminal version of the assistant |
| `python -m pytest -q` | Tests of the metric rules |

When hosted on Streamlit Cloud, the key goes in the app's Secrets (`GROQ_API_KEY = "gsk_..."`). The workbooks are uploaded on first open and stay private to that browser session.

---

## 2. Architecture

```
data/raw/*.xlsx ─► src/load.py ─► fact table (1 row per record_id) + data-quality report + snapshot
                                          │
                                 src/metrics.py  ◄── the only place metrics are defined (read-only)
                                   │            │
                        app.py (dashboard)    src/assistant.py ─► Groq LLM chooses a tool,
                                                                  we run it, it explains the result
```

| File | Role |
|---|---|
| `src/load.py` | Reads, cleans and joins the three workbooks; runs every data check; saves snapshots |
| `src/metrics.py` | Metric definitions, filters, segment ranking, month comparison, action rules, refresh diff |
| `src/store.py` | Holds the current and previous data versions so a refresh can be explained |
| `src/assistant.py` | LLM orchestration: tool schemas, filter carry-forward, rate-limit handling |
| `app.py` | Streamlit interface: Dashboard, AI Assistant, Data quality tabs |
| `tests/test_metrics.py` | Checks the rules in the brief |

**Key design choice:** the dashboard and the assistant call the same functions in `metrics.py`, so their numbers cannot disagree. The language model never calculates. It only chooses a tool and explains what the tool returned.

---

## 3. Metric definitions

| Metric | Definition |
|---|---|
| Month | Calendar month of `mail_date` |
| Volume mailed | `Σ mailed` |
| Actual Net P/L | `Σ net_pl` (reported actual P/L, source units). `predicted_pl` is an estimate and is never used as actual |
| **Net P/L per 1,000 mailed** | `Σ net_pl ÷ Σ mailed × 1,000`: a ratio of sums, never an average of row rates. Otherwise small cells would distort the result |
| Net orders per 1,000 | `Σ net_orders ÷ Σ mailed with response data × 1,000`. Response coverage is shown when incomplete |
| Order channels | Mail / phone / web / unknown orders as reported. "Unknown" is a source bucket |

**Rules from the brief:**
- **Segment rankings:** named segments only (label trimmed of whitespace), **≥ 10,000 mailed after filters**, with the threshold applied **separately within each month**, including the comparison month.
- **Unfiltered totals:** keep every row, including rows whose `offer_code` has no catalog match. Brand and category filters exclude those rows, and the app says how many.
- **External lists:** `list_source == "External"` exactly.

**Action rules (deterministic, not chosen by the LLM):**
- **SCALE:** highest Net P/L per 1,000 among groups with ≥ 10,000 mailed and positive P/L in the month.
- **PAUSE:** lowest Net P/L per 1,000 among groups with ≥ 10,000 mailed and negative P/L.
- **GATHER EVIDENCE:** strongest rate among groups with 2,000–10,000 mailed. Promising, but too small to trust.
- **First action after a refresh:** the list-source PAUSE. It stops a measured loss, whereas scaling assumes the rate holds at higher volume.

---

## 4. Data checks and decisions

Every check runs on load and is shown in the **Data quality** tab.

| Check | Finding in the supplied data | Decision |
|---|---|---|
| `record_id` unique (Results, Response) | 3,835 rows, one-to-one match | Joins are checked as many-to-one (catalog) and one-to-one (response), so they cannot multiply rows |
| Reconciliation | Rows, mailed (3,328,348) and Net P/L (605,678.12) are identical before and after the joins | Recorded as a check |
| Catalog key | 717 unique `offer_code`s | Used as-is; a conflicting duplicate would be excluded and flagged |
| Unmatched offer codes | `HAR-M-ML118`: 32 rows, 42,204 mailed, P/L 16,839.46 | Kept in totals. **Not** guessed to be the similar `HAR-M-MG118` |
| Brand label case | "House Of Man" / "House of Man" / "House of man" | Merged into one filter value |
| Segment label case | 17 groups differ only by capitalisation | Kept separate: the brief says group by label after trimming whitespace only |
| Missing segment | 224 rows, all tiny "No category" seed rows | Kept in totals, excluded from rankings |
| Channels vs gross orders | 188 rows where mail + phone + web + unknown ≠ gross orders | Channels shown as reported; headline uses `net_orders` |
| Gross − refunds vs net orders | 13 rows inconsistent | `net_orders` used as reported |
| `predicted_pl` | 444 blank, 1,043 zero | Never mixed into actual P/L |

---

## 5. What the dashboard shows

- **Headline cards:** mailed, actual Net P/L, Net P/L per 1,000 and orders per 1,000 for the focus month, with the change against the comparison month and a five-month trend line.
- **Recommended actions:** SCALE / PAUSE / GATHER EVIDENCE cards with rate, volume, Net P/L and the prior month. They can be switched between list source and segment.
- **Month by month:** volume bars with the Net P/L per 1,000 line, plus a list source × month heatmap showing rate and volume in each cell.
- **Segment map:** each named segment plotted by volume against Net P/L per 1,000, with the 10,000-mailed line marking which segments can be ranked.
- **Order channels:** orders per 1,000 mailed by channel for each list source. This is the response-side explanation of P/L.
- **Segment ranking table:** focus month against comparison month, each thresholded separately. Click a row to drill down to the segment's monthly trend and list sources, or to send it to the assistant.
- **Filters:** focus and comparison month; catalog brand and category (the category list narrows to the chosen brands); list source.

## 6. What the assistant does

- **Read-only tools:**
  - `query_metrics`: grouped, filtered metrics with coverage notes
  - `compare_months`
  - `recommend_actions`
  - `list_values`: exact labels, so filters match
  - `data_status`
  - `what_changed`
- **Transparency:** every answer shows the tool call, its parameters and the returned data, and ends with a *Basis* line giving the period, filters and tool.
- **Follow-ups:** filters carry forward, and only filters that matched real labels are kept. If a value is put in the wrong field (for example "Potency" as a brand), the tool says where it does exist and the model retries.
- **Insufficient coverage:** reported instead of ranked.
- **Refresh:** upload a replacement workbook in the sidebar, then ask in the same chat. The assistant explains what changed (records, months, biggest movers, new labels, data-quality changes), the first action with its rate and volume, and what still needs checking.

---

## 7. Findings on the supplied data (April to August 2026)

**Overall trend:** volume grew 61% (542,958 mailed in April to 872,834 in August), while Net P/L per 1,000 fell from **295.6 to 30.9**.

**August vs July, by list source:**

| List source | Mailed Jul → Aug | Net P/L per 1,000, Jul → Aug | Orders per 1,000, Aug |
|---|---|---|---|
| Internal | 387,121 → 301,234 | 447.9 → **547.0** | 13.17 |
| External | 171,351 → 186,867 | −164.3 → −133.0 | 8.44 |
| Multis | 52,626 → 151,301 | −106.2 → −221.7 | 4.50 |
| Coops | 103,096 → 233,188 | −151.8 → **−339.5** | 3.55 |

**Actions (August):**
1. **Pause Coops:** −339.5 per 1,000 on 233,188 mailed (Net P/L −79,170). Volume more than doubled while response fell to 3.55 orders per 1,000.
2. **Scale Internal:** +547.0 per 1,000 on 301,234 mailed (Net P/L +164,784), even though its volume was cut.
3. **Gather evidence:** "60-Day Select", at 3,245.1 per 1,000 but only 6,621 mailed. Test it at larger volume before scaling.

At segment level, the "Prostalife Model" tiers 1–4 lose 509 to 587 per 1,000 on about 20,000 mailed each.

---

## 8. Limitations and next steps

- **Speed:** the Groq free tier allows 8,000 tokens per minute, so back-to-back questions can wait 30–60 seconds. The app waits, then falls back to another model, and shows a status message while it does. A paid tier removes this.
- **Language model:** it can occasionally mis-copy a digit. Every answer displays the tool's returned data next to it for verification.
- **Deliberately conservative rules:**
  - Actions are rule-based on one month.
  - A next step would be to require consistency across two months and to add confidence intervals on response rates.
- **Data issues to raise with the source owners:**
  - The unmatched offer code.
  - Channel totals that don't add up.
  - Segment labels that differ only by case. Should they be merged?
