"""AI assistant: Groq LLM + read-only tools over src.metrics.

The model never computes numbers. It decides which read-only tool to call, we run the
tool against the same metric layer the dashboard uses, and the model explains the
returned data. Every tool call, its parameters and its result are kept in a trace
that the UI displays.
"""
from __future__ import annotations

import json
import os
import re
import time
from typing import Any

from dotenv import load_dotenv

from . import metrics as M
from .store import DataStore

load_dotenv()
MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
FALLBACK_MODELS = [m for m in os.getenv("GROQ_FALLBACK_MODELS", "qwen/qwen3.8-27b,openai/gpt-oss-20b").split(",") if m]
MAX_TOOL_CHARS = 14000
FILTER_DIMS = ["month", "brand", "category", "product_family", "segment", "list_source",
               "campaign_group", "mailing_code", "offer_code"]

_filters_schema = {
    "type": "object",
    "description": "Filters; each value is a list of exact labels. Use month as 'YYYY-MM'. "
                   "Omit a key for no filter. Use list_values to find exact labels.",
    "properties": {d: {"type": "array", "items": {"type": "string"}} for d in FILTER_DIMS},
    "additionalProperties": False,
}

TOOLS = [
    {"type": "function", "function": {
        "name": "query_metrics",
        "description": "Read-only metric query. Returns mailed, net_pl, pl_per_k (Net P/L per 1,000 mailed), "
                       "net_orders, orders_per_k, optional channel order counts, grouped and filtered, with coverage notes. "
                       "Grouping by segment automatically applies the 10,000-mailed threshold and excludes unnamed segments; "
                       "include 'month' in group_by to apply the threshold separately per month.",
        "parameters": {"type": "object", "properties": {
            "group_by": {"type": "array", "items": {"type": "string", "enum": M.DIMENSIONS},
                         "description": "Dimensions to group by. Empty for totals."},
            "filters": _filters_schema,
            "metrics": {"type": "array", "items": {"type": "string", "enum": M.METRICS + ["net_sales", "gross_orders"]},
                        "description": "Columns to return. Default: records, mailed, net_pl, pl_per_k, net_orders, orders_per_k. "
                                       "Add mail_orders, phone_orders, web_orders, unknown_orders for channels."},
            "min_mailed": {"type": "number", "description": "Hide groups below this mailed volume. Default 10000 for segment."},
            "sort_by": {"type": "string", "description": "Column to sort by (default pl_per_k)."},
            "ascending": {"type": "boolean"},
            "limit": {"type": "integer", "description": "Max rows (default 15)."},
        }, "required": []}}},
    {"type": "function", "function": {
        "name": "compare_months",
        "description": "Compare two months side by side for one dimension. The 10,000-mailed threshold for segments "
                       "is applied separately in each month.",
        "parameters": {"type": "object", "properties": {
            "month_a": {"type": "string", "description": "Earlier month YYYY-MM"},
            "month_b": {"type": "string", "description": "Later month YYYY-MM"},
            "by": {"type": "string", "enum": M.DIMENSIONS},
            "filters": _filters_schema,
        }, "required": ["month_a", "month_b", "by"]}}},
    {"type": "function", "function": {
        "name": "recommend_actions",
        "description": "Rule-based SCALE / PAUSE / GATHER EVIDENCE recommendations for one month (default latest) "
                       "on segment or list_source, using the dashboard's rules and threshold.",
        "parameters": {"type": "object", "properties": {
            "month": {"type": "string"},
            "by": {"type": "string", "enum": ["segment", "list_source"]},
            "filters": _filters_schema,
        }, "required": []}}},
    {"type": "function", "function": {
        "name": "list_values",
        "description": "List the exact labels available for a dimension (with mailed volume) so filters can be exact. "
                       "Use before filtering on a segment, brand, category or list source the user named loosely.",
        "parameters": {"type": "object", "properties": {
            "dimension": {"type": "string", "enum": M.DIMENSIONS},
            "contains": {"type": "string", "description": "Optional case-insensitive substring"},
        }, "required": ["dimension"]}}},
    {"type": "function", "function": {
        "name": "data_status",
        "description": "Current data version, months covered, load time, and data-quality checks (unmatched catalog "
                       "codes, channel mismatches, missing segments).",
        "parameters": {"type": "object", "properties": {}, "required": []}}},
    {"type": "function", "function": {
        "name": "what_changed",
        "description": "After a data refresh: compare the previous load with the current one (records added/removed/"
                       "changed, monthly totals, biggest movers by list_source/segment/brand, new labels, data-quality changes).",
        "parameters": {"type": "object", "properties": {}, "required": []}}},
]

SYSTEM = """You are the campaign analytics assistant for a direct-mail marketing lead (health-supplement catalogs).
Data: Campaign Results joined to Offer Catalog (offer_code) and Campaign Response (record_id), {period}. Money is in source units.

RULES
- Never invent or compute numbers yourself. Every number must come from a tool result in this conversation. If you need a number, call a tool.
- Metric definitions (same as the dashboard): mailed = sum of mailed; Net P/L = sum of actual net_pl; Net P/L per 1,000 = Net P/L / mailed * 1000 (pl_per_k);
  orders_per_k = net_orders per 1,000 mailed. Month = month of mail_date. predicted_pl is an estimate, never actual P/L.
- Segment rankings: named segments only, >= 10,000 mailed after filters, applied separately per month.
- When quoting a rate always give its mailing volume too (e.g. "-339.5 per 1,000 on 233,188 mailed").
- "External lists" means list_source exactly "External". Brand/category filters exclude rows with no catalog match; say so when relevant.
- FOLLOW-UPS: the active filter context is below. Carry it forward into tool calls for follow-up questions unless the user changes or clears it.
  If the user adds a filter, keep the existing ones and add it.
- If coverage_notes say volume is below threshold or no rows match, say coverage is insufficient and what is missing - do not rank or recommend on it.
- Money is in source units: never add a currency symbol.
- Channels: when asked about order channels, request mail_orders, phone_orders, web_orders, unknown_orders, gross_orders and net_orders
  in one call and quote them as returned. Channel counts are reported against gross orders and may not sum exactly to net orders; say so rather than
  computing a remainder. Unknown is a source channel bucket.
- Do not do arithmetic beyond simple comparisons of returned numbers; if a derived number is needed, call a tool that returns it.
- Write the answer once. Be concise: 2-6 sentences or a short table, then a final line exactly in this form:
  **Basis:** period <...> · filters <...> · tool <name>
- When the user names a specific segment, list source, brand, category or offer, put it in the filters (use list_values first if unsure of
  the exact label). "Rank X" for a single named X means report X's own metrics and whether it meets the threshold - never rank other groups instead.
- If a tool result says a filter value is not a label for that dimension but exists in another, immediately retry with the corrected filter.
- Every number you quote must come from a tool call whose filters match the scope you describe. list_values volumes are unfiltered,
  all-months label lookups - never present them as the figure for a filtered question. If the filtered query returned no rows, say exactly that.
- Quote numbers exactly as returned, with the field they came from (pl_per_k is per 1,000 mailed; net_pl_change is money, not a rate).
- After a data refresh, call what_changed (it includes suggested_first_action, recommended_actions_now and still_open_data_checks) to explain what changed, what deserves attention, which single action to take first
  (use suggested_first_action and its rule; always give its pl_per_k AND its mailed volume), and what still needs checking (data-quality items).

ACTIVE FILTER CONTEXT: {context}
DATA VERSION: {version}"""


class Assistant:
    def __init__(self, store: DataStore, api_key: str | None = None, model: str | None = None):
        from groq import Groq
        self.store = store
        self.client = Groq(api_key=api_key or os.getenv("GROQ_API_KEY"))
        self.model = model or MODEL
        self.messages: list[dict] = []          # user / assistant / tool messages (no system)
        self.context: dict[str, list[str]] = {} # carried-forward filters

    # ------------------------------------------------------------ tools
    def run_tool(self, name: str, args: dict) -> dict:
        f = self.store.current.fact
        filters = args.get("filters") or {}
        if name == "query_metrics":
            return M.query(f, group_by=args.get("group_by"), filters=filters, metrics=args.get("metrics"),
                           min_mailed=args.get("min_mailed"), sort_by=args.get("sort_by") or "pl_per_k",
                           ascending=bool(args.get("ascending", False)), limit=args.get("limit") or 15)
        if name == "compare_months":
            df = M.compare_months(f, args["month_a"], args["month_b"], args.get("by", "segment"), filters)
            notes = []
            if args.get("by", "segment") == "segment":
                notes.append("Threshold 10,000 mailed applied separately in each month; 'only <month>' = below threshold or absent in the other month.")
            return {"month_a": args["month_a"], "month_b": args["month_b"], "by": args.get("by"),
                    "filters_applied": M.apply_filters(f, filters)[1]["applied"],
                    "rows": [M._clean(r) for r in df.head(15).to_dict("records")], "rows_total": len(df), "notes": notes}
        if name == "recommend_actions":
            return M.recommend_actions(f, filters=filters, month=args.get("month"), by=args.get("by") or "segment")
        if name == "list_values":
            dim = args["dimension"]
            g = f.groupby(dim).mailed.sum().sort_values(ascending=False)
            if args.get("contains"):
                g = g[g.index.astype(str).str.contains(args["contains"], case=False, regex=False)]
            return {"dimension": dim, "count": len(g),
                    "scope_note": "mailed here is ALL months with NO filters - a label lookup, not a metric for the current question. "
                                  "Do not quote it as a filtered figure.",
                    "values": [{"label": k, "mailed": int(v)} for k, v in g.head(40).items()]}
        if name == "data_status":
            cur = self.store.current
            strip = lambda m: {k: v for k, v in m.items() if k != "files"} if m else None
            return {"version": strip(cur.meta), "previous_version": strip(self.store.previous.meta if self.store.previous else None),
                    "history": self.store.history,
                    "data_quality": [d for d in cur.dq if d["status"] in ("warn", "error", "fixed", "info")]}
        if name == "what_changed":
            if not self.store.previous:
                return {"error": "No refresh has happened yet in this session - only one data version is loaded."}
            d = M.diff_datasets(self.store.previous.fact, self.store.current.fact)
            old_dq = {x["check"]: x["detail"] for x in self.store.previous.dq}
            d["data_quality_changes"] = [{"check": x["check"], "status": x["status"], "now": x["detail"], "before": old_dq.get(x["check"])}
                                         for x in self.store.current.dq if old_dq.get(x["check"]) != x["detail"]]
            d["versions"] = {"previous": self.store.previous.meta.get("snapshot_id"), "current": self.store.current.meta.get("snapshot_id")}
            # the dashboard's action rules on the refreshed data, so "what to do first" is backed by the same metrics
            d["recommended_actions_now"] = {by: M.recommend_actions(f, by=by) for by in ("list_source", "segment")}
            ls = d["recommended_actions_now"]["list_source"]
            pause = next((x for x in ls["actions"] if x["type"] == "PAUSE"), None)
            top = pause or next(iter(ls["actions"]), None)
            d["suggested_first_action"] = top and {
                **{k: top[k] for k in ("type", "dimension", "label", "month", "mailed", "net_pl", "pl_per_k")},
                "rule": "First action = PAUSE the list source with the lowest Net P/L per 1,000 (>= 10,000 mailed) in the latest month "
                        "with complete response data: it stops a measured loss now, whereas a SCALE assumes the rate holds at higher "
                        "volume, which is unproven. If no list source is loss-making, the top SCALE is suggested instead."}
            d["period"] = f"{min(self.store.current.meta['months'])} to {max(self.store.current.meta['months'])}"
            d["still_open_data_checks"] = [f"{x['check']}: {x['detail'][:220]}" for x in self.store.current.dq
                                           if x["status"] in ("warn", "error")]
            return d
        return {"error": f"unknown tool {name}"}

    # ------------------------------------------------------------ chat loop
    def _system(self) -> dict:
        meta = self.store.current.meta
        ctx = json.dumps(self.context) if self.context else "none (all data)"
        return {"role": "system", "content": SYSTEM.format(period=f"mail dates {meta['mail_date_range'][0]} to {meta['mail_date_range'][1]}",
                                                          context=ctx, version=meta.get("snapshot_id"))}

    def note_refresh(self, info: dict) -> None:
        """Tell the conversation the data changed (shown to the model as a system message)."""
        self.messages.append({"role": "system", "content": f"DATA REFRESHED: previous version {info.get('previous')} -> "
                                                           f"current {info.get('current')}. Earlier numbers in this chat are from the previous version."})

    def _trimmed_history(self) -> list[dict]:
        """Token budget for the free tier (8k tokens/min): keep full tool detail only for the last
        two user turns; for older turns keep just the questions and final answers (which already
        state their period, filters and numbers)."""
        user_idx = [i for i, m in enumerate(self.messages) if m["role"] == "user"]
        cut = user_idx[-2] if len(user_idx) >= 2 else 0
        old = [m for m in self.messages[:cut]
               if m["role"] in ("user", "system") or (m["role"] == "assistant" and not m.get("tool_calls"))]
        return old[-12:] + self.messages[cut:]

    def _complete(self, msgs: list[dict]):
        """Call Groq. On a rate limit, wait if Groq says it resets soon (<= 30 s), otherwise use the
        next model (each model has its own token bucket). Malformed tool calls are retried once."""
        models = [self.model] + [m for m in FALLBACK_MODELS if m != self.model]
        last = None
        for model in models:
            for attempt in range(3):
                try:
                    return self.client.chat.completions.create(model=model, messages=msgs, tools=TOOLS, tool_choice="auto",
                                                               temperature=0.1, max_tokens=1200), model
                except Exception as e:
                    last, msg = e, str(e)
                    if "model_not_found" in msg or "404" in msg:
                        break
                    if "rate_limit" in msg or "429" in msg:
                        m = re.search(r"try again in (?:(\d+)m)?([\d.]+)s", msg)
                        wait = (int(m.group(1) or 0) * 60 + float(m.group(2))) if m else 99
                        if wait <= 30 and attempt < 2:
                            self.status(f"Groq free-tier rate limit: waiting {wait:.0f}s…")
                            time.sleep(wait + 0.5)
                            continue
                        break
                    if "tool_use_failed" in msg or "400" in msg:
                        time.sleep(0.5)
                        continue
                    raise
        raise RuntimeError(f"Groq request failed on all models: {last}")

    def status(self, text: str) -> None:
        """Hook for the UI to show progress (replaced by the Streamlit app)."""
        print(text)

    def ask(self, question: str) -> dict:
        """Returns {"answer": str, "trace": [{"tool", "args", "result"}], "context": dict, "model": str}."""
        self.messages.append({"role": "user", "content": question})
        trace, model_used = [], self.model
        for _ in range(6):
            resp, model_used = self._complete([self._system()] + self._trimmed_history())
            msg = resp.choices[0].message
            calls = msg.tool_calls or []
            if not calls:
                answer = msg.content or ""
                self.messages.append({"role": "assistant", "content": answer})
                return {"answer": answer, "trace": trace, "context": dict(self.context), "model": model_used}
            self.messages.append({"role": "assistant", "content": msg.content or "",
                                  "tool_calls": [{"id": c.id, "type": "function",
                                                  "function": {"name": c.function.name, "arguments": c.function.arguments}}
                                                 for c in calls]})
            for c in calls:
                try:
                    args = json.loads(c.function.arguments or "{}") or {}
                except json.JSONDecodeError:
                    args = {}
                try:
                    result = self.run_tool(c.function.name, args)
                except Exception as e:
                    result = {"error": f"{type(e).__name__}: {e}"}
                # carry forward only filters that actually resolved to real labels
                if isinstance(result, dict) and "filters_applied" in result and not result.get("unresolved_filters"):
                    self.context = {k: v for k, v in result["filters_applied"].items() if v}
                trace.append({"tool": c.function.name, "args": args, "result": result})
                payload = json.dumps(result, default=str)
                if len(payload) > MAX_TOOL_CHARS:
                    payload = (payload[:MAX_TOOL_CHARS] + " ...[TRUNCATED: do not quote numbers that are not shown above; "
                               "call a narrower tool query instead]")
                self.messages.append({"role": "tool", "tool_call_id": c.id, "content": payload})
        answer = "I could not finish within the tool-call limit; see the tool trace."
        self.messages.append({"role": "assistant", "content": answer})
        return {"answer": answer, "trace": trace, "context": dict(self.context), "model": model_used}

    def clear_context(self) -> None:
        self.context = {}
        self.messages.append({"role": "system", "content": "The user cleared the active filters. Use no filters unless asked."})
