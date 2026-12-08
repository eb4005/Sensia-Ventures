# Run instructions

**Requirements:** Python 3.12 or newer and a Groq API key (free at https://console.groq.com).

## 1. Install
```bash
cd Sensia-Ventures
pip install -r requirements.txt
```

## 2. Add the API key
Create a file named `.env` in the `Sensia-Ventures` folder, next to `app.py`. It needs one line:
```
GROQ_API_KEY=gsk_your_key_here
```
`.env.example` shows the format. The dashboard works without a key; only the AI Assistant tab needs it.

## 3. Data
The three workbooks are already included in `data/raw/`:
`Campaign Results.xlsx`, `Offer Catalog.xlsx`, `Campaign Response.xlsx`.

## 4. Start the app
```bash
streamlit run app.py
```
It opens at **http://localhost:8501** with three tabs: **Dashboard**, **AI Assistant** and **Data quality & definitions**.

## 5. Refresh with a replacement workbook
Use either way:
- **Upload:** in the sidebar, open **Refresh from replacement workbook**, upload the new file(s), then click **Load uploads**.
- **Replace the file:** overwrite the file in `data/raw/`, then click **Reload data/raw**.

Then, in the same chat, ask: *"What changed, what deserves attention, and what should I do first?"*

## Optional
| Command | Purpose |
|---|---|
| `python -m pytest -q` | Run the metric-rule tests (5 tests) |
| `python -m src.load` | Print the data-quality report for the workbooks in `data/raw/` |
| `python -m src.cli` | Terminal version of the assistant |

## Model access and data handling
- **Model:** Groq `openai/gpt-oss-120b`, falling back to `qwen/qwen3.8-27b` and `openai/gpt-oss-20b`. To use a different model available to your key, set `GROQ_MODEL=...` in `.env`.
- **What reaches the model:** only the user's question and the aggregated results of the read-only tools (totals, rates and labels). The raw workbook rows are never sent to it.
- **Who calculates:** all numbers come from the local metric layer (`src/metrics.py`); the model only chooses tools and explains their results.

## Troubleshooting
| Symptom | Fix |
|---|---|
| "No Groq API key found" | Check that `.env` sits next to `app.py` with `GROQ_API_KEY=...`, then restart the app |
| The assistant shows "waiting Ns" | The Groq free tier allows 8,000 tokens per minute; the app waits and retries automatically |
| `streamlit` not recognised | Run `python -m streamlit run app.py` instead |
