"""The single metric layer. The dashboard and the AI assistant both call these
functions, so a number shown in a chart and a number quoted in chat come from
the same code path.

Definitions (all computed from summed totals, never averaged row rates):
  mailed            = SUM(mailed)
  net_pl            = SUM(net_pl)                      actual reported P/L, source units
  pl_per_k          = SUM(net_pl) / SUM(mailed) * 1000  actual Net P/L per 1,000 mailed
  net_orders        = SUM(net_orders)
  orders_per_k      = SUM(net_orders) / SUM(mailed) * 1000   (response rate)
  net_sales         = SUM(net_sales)
  refund_rate       = SUM(refund_orders) / SUM(gross_orders)
  <channel>_orders  = SUM of channel order counts as reported (Unknown is a source bucket)
Month = calendar month of mail_date (YYYY-MM).
Segment rankings: named segments only (label trimmed), >= 10,000 mailed AFTER filters,
threshold applied separately within each month.
Unfiltered totals keep every row, including rows without a catalog match.
"""
from __future__ import annotations

import math
from typing import Any

import pandas as pd

from .load import CHANNELS, UNMATCHED

MIN_SEGMENT_MAILED = 10_000
DIMENSIONS = ["month", "brand", "category", "product_family", "segment", "list_source",
              "campaign_group", "mailing_code", "offer_code", "source_code"]
CATALOG_DIMS = {"brand", "category", "product_family"}
SUM_COLS = ["mailed", "resp_mailed", "net_pl", "net_orders", "gross_orders", "refund_orders", *CHANNELS,
            "gross_sales", "refund_amount", "net_sales"]
METRICS = ["records", "mailed", "net_pl", "pl_per_k", "net_orders", "orders_per_k", "response_coverage", "net_sales",
           "refund_rate", *CHANNELS]


# ---------------------------------------------------------------- filters
def resolve_values(fact: pd.DataFrame, dim: str, values) -> tuple[list[str], list[str]]:
    """Map requested values onto labels that exist. Exact match first; if a value has no
    exact match, fall back to case-insensitive matches (all of them, reported)."""
    if values is None:
        return [], []
    vals = [values] if isinstance(values, (str, int, float)) else list(values)
    have = pd.Series(fact[dim].dropna().unique()).astype(str)
    out, unresolved, self_notes = [], [], []
    for v in vals:
        v = str(v).strip()
        if (have == v).any():
            out.append(v)
            continue
        ci = have[have.str.lower() == v.lower()].tolist()
        if ci:
            out.extend(ci)
            if len(ci) > 1:
                self_notes.append(f"'{v}' has no exact {dim} label; matched case variants {ci}, which are separate labels - combined here.")
        else:
            unresolved.append(v)
    resolve_values.notes = self_notes
    return sorted(set(out)), unresolved


def apply_filters(fact: pd.DataFrame, filters: dict | None) -> tuple[pd.DataFrame, dict]:
    """Return filtered rows plus a description of what was applied / unresolved."""
    filters = {k: v for k, v in (filters or {}).items() if v not in (None, [], "", "All")}
    applied, unresolved, notes = {}, {}, []
    mask = pd.Series(True, index=fact.index)
    for dim, vals in filters.items():
        if dim not in DIMENSIONS:
            unresolved[dim] = f"unknown dimension (valid: {DIMENSIONS})"
            continue
        ok, bad = resolve_values(fact, dim, vals)
        notes += resolve_values.notes
        if bad:
            unresolved[dim] = bad
        if ok:
            applied[dim] = ok
            mask &= fact[dim].astype(str).isin(ok)
        elif bad:  # nothing resolved -> filter matches nothing rather than silently everything
            applied[dim] = []
            mask &= False
        for v in bad:
            hits = {d: sorted(set(fact.loc[fact[d].astype(str).str.lower() == v.lower(), d].astype(str)))
                    for d in DIMENSIONS if d != dim and d in fact.columns}
            hits = {d: h for d, h in hits.items() if h}
            notes.append(f"'{v}' is not a {dim} label." + (f" It exists as {hits} - retry with that filter instead." if hits
                         else " Use list_values to find the exact label."))
    return fact[mask], {"applied": applied, "unresolved": unresolved, "notes": notes}


# ---------------------------------------------------------------- aggregation
def _finish(g: pd.DataFrame) -> pd.DataFrame:
    g["pl_per_k"] = g.net_pl / g.mailed * 1000
    # response metrics only over mail that has a response row; coverage says how much that is
    g["orders_per_k"] = (g.net_orders / g.resp_mailed * 1000).where(g.resp_mailed > 0)
    g["response_coverage"] = g.resp_mailed / g.mailed
    g["refund_rate"] = (g.refund_orders / g.gross_orders).where(g.gross_orders > 0)
    return g


def aggregate(df: pd.DataFrame, group_by: list[str] | None = None) -> pd.DataFrame:
    group_by = [g for g in (group_by or []) if g]
    if "resp_mailed" not in df.columns:
        df = df.assign(resp_mailed=df.mailed.where(df.has_response, 0) if "has_response" in df.columns else df.mailed)
    if not group_by:
        g = df[SUM_COLS].sum().to_frame().T
        g.insert(0, "records", len(df))
        return _finish(g)
    g = df.groupby(group_by, dropna=False).agg(records=("record_id", "size"), **{c: (c, "sum") for c in SUM_COLS})
    return _finish(g.reset_index())


def totals(df: pd.DataFrame) -> dict:
    return _clean(aggregate(df).iloc[0].to_dict())


# ---------------------------------------------------------------- main query (used by the assistant tool)
def query(fact: pd.DataFrame, group_by: list[str] | None = None, filters: dict | None = None,
          min_mailed: float | None = None, named_segments_only: bool | None = None,
          sort_by: str = "pl_per_k", ascending: bool = False, limit: int | None = 25,
          metrics: list[str] | None = None) -> dict:
    """Read-only metric query. Returns rows plus period, filters and coverage notes."""
    group_by = [g for g in (group_by or []) if g in DIMENSIONS]
    df, finfo = apply_filters(fact, filters)
    if named_segments_only is None:
        named_segments_only = "segment" in group_by
    if "segment" in group_by and min_mailed is None:
        min_mailed = MIN_SEGMENT_MAILED

    coverage = list(finfo["notes"])
    if set(finfo["applied"]) & CATALOG_DIMS:
        # unmatched rows that the OTHER filters would have kept -> what the catalog filter actually drops
        others, _ = apply_filters(fact, {k: v for k, v in (filters or {}).items() if k not in CATALOG_DIMS})
        um = others[~others.catalog_match]
        if len(um):
            coverage.append(f"Brand/category filter excludes {len(um)} rows without a catalog match "
                            f"({um.mailed.sum():,.0f} mailed, P/L {um.net_pl.sum():,.2f}) that the other filters include.")
    scope = df
    if named_segments_only:
        unnamed = df[df.segment.isna()]
        if len(unnamed):
            coverage.append(f"{len(unnamed)} rows without a segment label ({unnamed.mailed.sum():,.0f} mailed) "
                            "excluded from segment view.")
        df = df[df.segment.notna()]

    agg = aggregate(df, group_by)
    in_scope_total = totals(scope) if len(scope) else {}
    below = pd.DataFrame()
    if group_by and min_mailed:
        below = agg[agg.mailed < min_mailed]
        agg = agg[agg.mailed >= min_mailed]
        if len(below):
            coverage.append(f"{len(below)} groups below {min_mailed:,.0f} mailed hidden "
                            f"({below.mailed.sum():,.0f} mailed, P/L {below.net_pl.sum():,.2f}) - insufficient volume to rank.")
    if group_by and sort_by in agg.columns:
        agg = agg.sort_values(sort_by, ascending=ascending)
    n_groups = len(agg)
    if limit:
        agg = agg.head(limit)
    if len(scope) and "has_response" in scope.columns and not scope.has_response.all():
        nr = scope[~scope.has_response]
        coverage.append(f"{len(nr)} rows ({nr.mailed.sum():,.0f} mailed, months {sorted(nr.month.dropna().unique())}) have no "
                        "Campaign Response data: order metrics cover only the rest (see response_coverage).")
    if len(scope) == 0:
        coverage.append("No rows match these filters.")
    elif group_by and n_groups == 0:
        coverage.append("No group meets the volume threshold - coverage insufficient for a ranking.")

    cols = group_by + (metrics or ["records", "mailed", "net_pl", "pl_per_k", "net_orders", "orders_per_k"])
    cols = [c for c in dict.fromkeys(cols) if c in agg.columns]
    months = sorted(scope.month.dropna().unique().tolist()) if len(scope) else []
    return {
        "period": f"{months[0]} to {months[-1]}" if months else "none",
        "months_in_scope": months,
        "filters_applied": finfo["applied"],
        "unresolved_filters": finfo["unresolved"],
        "group_by": group_by,
        "min_mailed": min_mailed,
        "totals_in_scope": {k: in_scope_total.get(k) for k in ["records", "mailed", "net_pl", "pl_per_k", "net_orders",
                                                                "orders_per_k", "response_coverage"]} if in_scope_total else {},
        "groups_returned": len(agg),
        "groups_total": n_groups,
        "rows": [_clean(r) for r in agg[cols].to_dict("records")],
        "coverage_notes": coverage,
    }


# ---------------------------------------------------------------- month comparison
def compare_months(fact: pd.DataFrame, month_a: str, month_b: str, by: str = "segment",
                   filters: dict | None = None, min_mailed: float | None = None) -> pd.DataFrame:
    """Side by side per group. The threshold is applied separately inside each month."""
    if min_mailed is None:
        min_mailed = MIN_SEGMENT_MAILED if by == "segment" else 0
    df, _ = apply_filters(fact, {k: v for k, v in (filters or {}).items() if k != "month"})
    if by == "segment":
        df = df[df.segment.notna()]
    out = []
    for m, tag in [(month_a, "a"), (month_b, "b")]:
        g = aggregate(df[df.month == m], [by])
        g = g[g.mailed >= min_mailed][[by, "mailed", "net_pl", "pl_per_k", "orders_per_k"]]
        out.append(g.rename(columns={c: f"{c}_{tag}" for c in g.columns if c != by}))
    m = out[0].merge(out[1], on=by, how="outer")
    m["pl_per_k_change"] = m.pl_per_k_b - m.pl_per_k_a
    m["status"] = m.apply(lambda r: "both" if pd.notna(r.mailed_a) and pd.notna(r.mailed_b)
                          else (f"only {month_a}" if pd.notna(r.mailed_a) else f"only {month_b}"), axis=1)
    return m.sort_values("pl_per_k_b", ascending=False, na_position="last")


# ---------------------------------------------------------------- actions
def recommend_actions(fact: pd.DataFrame, filters: dict | None = None, month: str | None = None,
                      min_mailed: float = MIN_SEGMENT_MAILED, by: str = "segment") -> dict:
    """Rule-based scale / pause / gather-evidence calls on one dimension (segment or list_source) for one month.

    scale  : highest Net P/L per 1,000 among segments >= threshold, positive in the month
             (bonus evidence: also >= threshold and positive in the prior month)
    pause  : lowest Net P/L per 1,000 among segments >= threshold with negative Net P/L
             (largest absolute loss shown alongside)
    evidence: segments below threshold with the strongest rate - promising but too small to trust
    """
    filters = {k: v for k, v in (filters or {}).items() if k != "month"}
    df, finfo = apply_filters(fact, filters)
    months = sorted(df.month.dropna().unique())
    if not months:
        return {"month": None, "actions": [], "notes": ["No data for these filters."]}
    skipped = []
    if not month:
        cov = df.groupby("month").apply(lambda g: g.resp_mailed.sum() / g.mailed.sum() if "resp_mailed" in g else 1.0)
        complete = [m for m in months if cov.get(m, 1.0) >= 0.95]
        month = complete[-1] if complete else months[-1]
        skipped = [m for m in months if m > month]
    prev = months[months.index(month) - 1] if month in months and months.index(month) > 0 else None
    named = df[df[by].notna()]
    cur = aggregate(named[named.month == month], [by]).rename(columns={by: "segment"})
    big = cur[cur.mailed >= min_mailed]
    prior = aggregate(named[named.month == prev], [by]).set_index(by) if prev else pd.DataFrame()

    def ctx(row):
        d = {"dimension": by, "label": row.segment, "month": month, "mailed": int(row.mailed), "net_pl": float(round(row.net_pl, 2)),
             "pl_per_k": float(round(row.pl_per_k, 1)), "orders_per_k": float(round(row.orders_per_k, 2))}
        if prev and row.segment in prior.index:
            p = prior.loc[row.segment]
            d["prior_month"] = {"month": prev, "mailed": int(p.mailed), "pl_per_k": float(round(p.pl_per_k, 1)),
                                "meets_threshold": bool(p.mailed >= min_mailed)}
        return d

    actions, notes = [], list(finfo["notes"])
    pos = big[big.net_pl > 0].sort_values("pl_per_k", ascending=False)
    if len(pos):
        s = ctx(pos.iloc[0])
        actions.append({"type": "SCALE", **s,
                        "why": f"Highest Net P/L per 1,000 ({s['pl_per_k']:,.1f}) among {by} groups with "
                               f">= {min_mailed:,.0f} mailed in {month} ({s['mailed']:,} mailed, Net P/L {s['net_pl']:,.2f})."})
    neg = big[big.net_pl < 0].sort_values("pl_per_k")
    if len(neg):
        p = ctx(neg.iloc[0])
        actions.append({"type": "PAUSE", **p,
                        "why": f"Lowest Net P/L per 1,000 ({p['pl_per_k']:,.1f}) among {by} groups with "
                               f">= {min_mailed:,.0f} mailed in {month}; lost {abs(p['net_pl']):,.2f} on {p['mailed']:,} mailed."})
        worst_abs = neg.sort_values("net_pl").iloc[0]
        if worst_abs.segment != neg.iloc[0].segment:
            notes.append(f"Largest absolute loss: '{worst_abs.segment}' {worst_abs.net_pl:,.2f} on "
                         f"{worst_abs.mailed:,.0f} mailed ({worst_abs.pl_per_k:,.1f} per 1,000).")
    small = cur[(cur.mailed < min_mailed) & (cur.mailed >= 2_000) & (cur.net_pl > 0)].sort_values("pl_per_k", ascending=False)
    if len(small):
        e = ctx(small.iloc[0])
        actions.append({"type": "GATHER EVIDENCE", **e,
                        "why": f"Strong rate ({e['pl_per_k']:,.1f} per 1,000) but only {e['mailed']:,} mailed in {month} - "
                               f"below the {min_mailed:,.0f} threshold; test at larger volume before scaling."})
    if skipped:
        notes.append(f"Later month(s) {skipped} not used by default: Campaign Response data covers under 95% of their mailed volume.")
    mrows = df[df.month == month]
    if len(mrows):
        notes.append(f"{month} covers mail dates {mrows.mail_date.min():%Y-%m-%d} to {mrows.mail_date.max():%Y-%m-%d}.")
        if "has_response" in mrows.columns and not mrows.has_response.all():
            notes.append(f"Response data missing for {mrows[~mrows.has_response].mailed.sum():,.0f} of "
                         f"{mrows.mailed.sum():,.0f} mailed in {month}; order metrics are incomplete.")
    if not len(big):
        notes.append(f"No {by} group reaches {min_mailed:,.0f} mailed in {month} under these filters - coverage insufficient.")
    return {"month": month, "prior_month": prev, "filters_applied": finfo["applied"], "dimension": by, "groups_meeting_threshold": len(big),
            "actions": actions, "notes": notes}


# ---------------------------------------------------------------- refresh diff
def diff_datasets(old: pd.DataFrame, new: pd.DataFrame, by: list[str] | None = None) -> dict:
    """What changed between two loads: record-level changes, monthly totals, and biggest movers."""
    by = by or ["list_source", "segment", "brand"]
    o, n = old.set_index("record_id"), new.set_index("record_id")
    added, removed = n.index.difference(o.index), o.index.difference(n.index)
    common = n.index.intersection(o.index)
    cmp_cols = ["mailed", "net_pl", "segment", "list_source", "offer_code", "month", "net_orders"]
    changed = {}
    for c in cmp_cols:
        a, b = o.loc[common, c], n.loc[common, c]
        diff = ~((a == b) | (a.isna() & b.isna()))
        if c in ("net_pl",):
            diff = (a.fillna(0) - b.fillna(0)).abs() > 0.005
        if diff.any():
            changed[c] = int(diff.sum())

    def side_by_side(dim, df_old, df_new, top=None):
        cols = ["mailed", "net_pl", "pl_per_k"]
        a = aggregate(df_old[df_old[dim].notna()], [dim]).set_index(dim)[cols]
        b = aggregate(df_new[df_new[dim].notna()], [dim]).set_index(dim)[cols]
        j = a.join(b, lsuffix="_old", rsuffix="_new", how="outer")
        j["net_pl_change"] = j.net_pl_new.fillna(0) - j.net_pl_old.fillna(0)
        j = j[(j.net_pl_change.abs() > 0.005) | (j.mailed_old.fillna(-1) != j.mailed_new.fillna(-1))]
        if top:
            j = j.reindex(j.net_pl_change.abs().sort_values(ascending=False).index).head(top)
        return [_clean({dim: k, **v}) for k, v in j.to_dict("index").items()]

    latest = sorted(set(old.month.dropna()) & set(new.month.dropna()))[-1:]
    lo, ln = old[old.month.isin(latest)], new[new.month.isin(latest)]
    return {
        "field_guide": "*_old = before refresh, *_new = after. mailed = pieces; net_pl = actual Net P/L (source units); "
                       "pl_per_k = Net P/L per 1,000 mailed; net_pl_change = net_pl_new - net_pl_old.",
        "records": {"old": len(old), "new": len(new), "added": len(added), "removed": len(removed),
                    "changed_fields_on_common_records": changed},
        "totals": {"old": {k: totals(old)[k] for k in ("mailed", "net_pl", "pl_per_k")},
                   "new": {k: totals(new)[k] for k in ("mailed", "net_pl", "pl_per_k")}},
        "months_changed": side_by_side("month", old, new),
        "biggest_movers_all_months": {d: side_by_side(d, old, new, top=4) for d in by},
        "biggest_movers_in_latest_common_month": {"month": latest[0] if latest else None,
                                                  **{d: side_by_side(d, lo, ln, top=4) for d in ["list_source", "segment"]}},
        "new_labels": {d: sorted(set(new[d].dropna()) - set(old[d].dropna()))[:15] for d in ["list_source", "segment", "brand", "category"]},
        "unmatched_offer_codes": {"old": sorted(old.loc[~old.catalog_match, "offer_code"].unique()),
                                  "new": sorted(new.loc[~new.catalog_match, "offer_code"].unique())},
    }


_COUNT_COLS = {"records", "mailed", "resp_mailed", "net_orders", "gross_orders", "refund_orders", *CHANNELS}
for _sfx in ("_a", "_b", "_old", "_new", "_change"):
    _COUNT_COLS |= {c + _sfx for c in ("records", "mailed", "net_orders")}


def _clean(d: dict) -> dict:
    """JSON-safe, rounded values for display and for the LLM."""
    out = {}
    for k, v in d.items():
        if isinstance(v, float) or hasattr(v, "item"):
            try:
                v = v.item()
            except Exception:
                pass
        if isinstance(v, float):
            v = None if math.isnan(v) else round(v, 4 if abs(v) < 1 else 2)
            if v is not None and k in _COUNT_COLS and float(v).is_integer():
                v = int(v)
        out[k] = v
    return out
