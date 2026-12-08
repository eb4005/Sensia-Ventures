"""Load, validate and join the three source workbooks into one fact table.

One output row per Campaign Results record_id. Joins never add or drop rows:
the catalog join is many-to-one and the response join is one-to-one, and both
are checked. Every data-quality decision is recorded in the DQ report so the
dashboard and the assistant can show it.

CLI:  python -m src.load [data_dir]     -> prints the DQ report and saves a snapshot
"""
from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
SNAP_DIR = ROOT / "data" / "snapshots"

FILES = {
    "results": "Campaign Results.xlsx",
    "catalog": "Offer Catalog.xlsx",
    "response": "Campaign Response.xlsx",
}
RESULT_COLS = ["record_id", "mail_date", "campaign_group", "mailing_code", "offer_code",
               "source_code", "segment", "list_source", "mailed", "net_pl", "predicted_pl"]
CATALOG_COLS = ["offer_code", "brand", "category", "product_family"]
CHANNELS = ["mail_orders", "phone_orders", "web_orders", "unknown_orders"]
RESPONSE_COLS = ["record_id", *CHANNELS, "gross_orders", "net_orders", "refund_orders",
                 "gross_sales", "refund_amount", "net_sales"]
UNMATCHED = "(Unmatched offer)"


@dataclass
class Dataset:
    fact: pd.DataFrame
    dq: list[dict]
    meta: dict = field(default_factory=dict)


def _strip(s: pd.Series) -> pd.Series:
    """Trim whitespace on string values; blank strings become NA."""
    out = s.astype("string").str.strip()
    return out.mask(out == "")


def _canonical_case(s: pd.Series) -> tuple[pd.Series, dict]:
    """Merge labels that differ only by case into their most frequent spelling."""
    key = s.str.lower()
    canon = s.groupby(key).agg(lambda v: v.value_counts().idxmax())
    merged = {k: sorted(set(s[key == k].dropna())) for k in canon.index
              if s[key == k].nunique() > 1}
    return key.map(canon), merged


def _read(path: Path, cols: list[str], name: str) -> pd.DataFrame:
    df = pd.read_excel(path)
    df.columns = [str(c).strip().lower() for c in df.columns]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"{name}: missing columns {missing} (found {list(df.columns)})")
    return df[cols].copy()


def _file_hash(paths: list[Path]) -> str:
    h = hashlib.sha256()
    for p in paths:
        h.update(p.read_bytes())
    return h.hexdigest()[:10]


def build(data_dir: Path | str = RAW_DIR, files: dict | None = None) -> Dataset:
    data_dir = Path(data_dir)
    paths = {k: Path(files[k]) if files and k in files else data_dir / v for k, v in FILES.items()}
    dq: list[dict] = []

    def note(check, status, detail, **nums):
        dq.append({"check": check, "status": status, "detail": detail, **nums})

    # ---------------- Campaign Results ----------------
    r = _read(paths["results"], RESULT_COLS, "Campaign Results")
    raw_rows, raw_mailed, raw_pl = len(r), float(pd.to_numeric(r.mailed).sum()), float(pd.to_numeric(r.net_pl).sum())
    for c in ["campaign_group", "mailing_code", "offer_code", "source_code", "segment", "list_source"]:
        before = r[c].astype("string")
        r[c] = _strip(r[c])
        changed = int(((before != r[c]) & before.notna()).sum())
        if changed:
            note(f"Trimmed whitespace: {c}", "fixed", f"{changed} values had leading/trailing spaces or were blank", rows=changed)
    r["record_id"] = pd.to_numeric(r.record_id, errors="raise").astype("int64")
    r["mail_date"] = pd.to_datetime(r.mail_date, errors="coerce")
    r["mailed"] = pd.to_numeric(r.mailed, errors="coerce")
    r["net_pl"] = pd.to_numeric(r.net_pl, errors="coerce")
    r["predicted_pl"] = pd.to_numeric(r.predicted_pl, errors="coerce")

    bad_date = int(r.mail_date.isna().sum())
    note("mail_date parses", "ok" if not bad_date else "warn", f"{bad_date} rows with unparseable mail_date", rows=bad_date)
    for c in ["mailed", "net_pl"]:
        n = int(r[c].isna().sum())
        note(f"{c} numeric & present", "ok" if not n else "warn", f"{n} blank/non-numeric {c}", rows=n)
    nonpos = int((r.mailed <= 0).sum())
    note("mailed > 0", "ok" if not nonpos else "warn", f"{nonpos} rows with mailed <= 0", rows=nonpos)

    dup = r.record_id.duplicated(keep=False)
    if dup.any():
        exact = r.duplicated(keep="first")
        r = r[~exact]
        still = r.record_id.duplicated(keep=False)
        note("record_id unique (results)", "error" if still.any() else "fixed",
             f"{int(exact.sum())} exact duplicate rows removed; {int(still.sum())} rows still share a record_id "
             "(kept as-is, totals include them)", rows=int(dup.sum()))
    else:
        note("record_id unique (results)", "ok", f"{len(r):,} rows, one per record_id", rows=len(r))

    r["month"] = r.mail_date.dt.strftime("%Y-%m")
    seg_blank = int(r.segment.isna().sum())
    note("Named segment present", "info",
         f"{seg_blank} rows have no segment label (list sources: "
         f"{r[r.segment.isna()].list_source.value_counts().to_dict()}). Kept in totals, excluded from segment rankings.",
         rows=seg_blank, mailed=float(r[r.segment.isna()].mailed.sum()))
    seg_case = r.segment.dropna().groupby(r.segment.dropna().str.lower()).nunique()
    n_case = int((seg_case > 1).sum())
    if n_case:
        note("Segment labels differing only by case", "info",
             f"{n_case} label groups differ only by capitalisation (e.g. '0-3 Month Mono' vs '0-3 MONTH Mono'). "
             "Per the brief, segments are grouped by supplied label after trimming whitespace, so they stay separate.",
             rows=n_case)
    ls = r.list_source.value_counts(dropna=False).to_dict()
    note("list_source values", "info", f"{ {str(k): int(v) for k, v in ls.items()} }")

    # ---------------- Offer Catalog ----------------
    c = _read(paths["catalog"], CATALOG_COLS, "Offer Catalog")
    for col in CATALOG_COLS:
        c[col] = _strip(c[col])
    c = c.dropna(subset=["offer_code"])
    c["key"] = c.offer_code.str.upper()
    exact_dup = c.duplicated(subset=["key", "brand", "category", "product_family"], keep="first")
    if exact_dup.any():
        note("Catalog duplicate rows", "fixed", f"{int(exact_dup.sum())} identical duplicate catalog rows dropped",
             rows=int(exact_dup.sum()))
    c = c[~exact_dup]
    conflict = c.key.duplicated(keep=False)
    if conflict.any():
        bad_keys = sorted(c[conflict].offer_code.unique())
        note("Catalog key unique", "error",
             f"{len(bad_keys)} offer_codes map to conflicting brand/category rows: {bad_keys[:10]}. "
             "They are NOT joined (treated as unmatched) to avoid duplicating mailed/P&L.", rows=int(conflict.sum()))
        c = c[~conflict]
    else:
        note("Catalog key unique", "ok", f"{len(c):,} unique offer_codes")
    c["brand"], merged_brand = _canonical_case(c.brand)
    c["category"], merged_cat = _canonical_case(c.category)
    if merged_brand or merged_cat:
        note("Catalog label case variants merged", "fixed",
             f"brand: {merged_brand or 'none'}; category: {merged_cat or 'none'}")

    r["key"] = r.offer_code.str.upper()
    case_only = int((~r.offer_code.isin(c.offer_code) & r.key.isin(c.key)).sum())
    fact = r.merge(c[["key", "brand", "category", "product_family"]], on="key", how="left", validate="many_to_one")
    unmatched = fact.brand.isna()
    fact["catalog_match"] = ~unmatched
    for col in ["brand", "category", "product_family"]:
        fact[col] = fact[col].fillna(UNMATCHED)
    um = fact[unmatched]
    detail = (f"{int(unmatched.sum())} rows / {um.offer_code.nunique()} offer_codes not in catalog: "
              + ", ".join(f"{k} ({v['rows']} rows, {v['mailed']:,.0f} mailed, P/L {v['net_pl']:,.2f})"
                          for k, v in um.groupby("offer_code").agg(rows=("record_id", "size"), mailed=("mailed", "sum"),
                                                                   net_pl=("net_pl", "sum")).to_dict("index").items())
              + ". Kept in unfiltered totals; excluded when a brand/category filter is applied.")
    if case_only:
        detail += f" {case_only} rows matched only after case-insensitive comparison."
    note("Catalog match (offer_code)", "warn" if unmatched.any() else "ok", detail,
         rows=int(unmatched.sum()), mailed=float(um.mailed.sum()), net_pl=float(um.net_pl.sum()))

    # ---------------- Campaign Response ----------------
    x = _read(paths["response"], RESPONSE_COLS, "Campaign Response")
    x["record_id"] = pd.to_numeric(x.record_id, errors="raise").astype("int64")
    for col in RESPONSE_COLS[1:]:
        x[col] = pd.to_numeric(x[col], errors="coerce")
    xd = x.record_id.duplicated(keep=False)
    if xd.any():
        exact = x.duplicated(keep="first")
        x = x[~exact]
        still = x.record_id.duplicated(keep="first")
        note("record_id unique (response)", "error" if still.any() else "fixed",
             f"{int(exact.sum())} exact duplicates removed; {int(still.sum())} conflicting duplicates – first kept",
             rows=int(xd.sum()))
        x = x[~still]
    else:
        note("record_id unique (response)", "ok", f"{len(x):,} rows, one per record_id")
    fact = fact.merge(x, on="record_id", how="left", validate="one_to_one", indicator="_resp")
    no_resp = fact._resp.eq("left_only")
    fact["has_response"] = ~no_resp
    fact["resp_mailed"] = fact.mailed.where(fact.has_response, 0)
    fact = fact.drop(columns=["_resp", "key"])
    orphan = int((~x.record_id.isin(r.record_id)).sum())
    note("Response coverage", "ok" if not no_resp.any() and not orphan else "warn",
         f"{int(no_resp.sum())} results rows without a response row ({fact[no_resp].mailed.sum():,.0f} mailed); "
         f"{orphan} response rows with no matching result (ignored)",
         rows=int(no_resp.sum()), mailed=float(fact[no_resp].mailed.sum()))

    chsum = fact[CHANNELS].sum(axis=1, min_count=1)
    fact["channel_gap"] = chsum - fact.gross_orders
    mis = fact.has_response & fact.channel_gap.ne(0)
    note("Channels sum to gross_orders", "warn" if mis.any() else "ok",
         f"{int(mis.sum())} rows where mail+phone+web+unknown != gross_orders "
         f"(net excess {fact.loc[mis, 'channel_gap'].sum():+,.0f} orders; most look like Unknown counted on top). "
         "Channel views show channels as reported; headline orders use net_orders.",
         rows=int(mis.sum()))
    rn = fact.has_response & (fact.gross_orders - fact.refund_orders).ne(fact.net_orders)
    note("gross_orders - refund_orders = net_orders", "warn" if rn.any() else "ok",
         f"{int(rn.sum())} rows inconsistent; net_orders used as reported", rows=int(rn.sum()))
    sn = fact.has_response & (fact.gross_sales - fact.refund_amount - fact.net_sales).abs().gt(0.01)
    note("gross_sales - refund_amount = net_sales", "warn" if sn.any() else "ok", f"{int(sn.sum())} rows inconsistent",
         rows=int(sn.sum()))

    # ---------------- Reconciliation ----------------
    ok = len(fact) == len(r) and abs(fact.mailed.sum() - r.mailed.sum()) < 0.5 and abs(fact.net_pl.sum() - r.net_pl.sum()) < 0.01
    note("Reconciliation: fact == source", "ok" if ok else "error",
         f"source {raw_rows:,} rows / {raw_mailed:,.0f} mailed / P/L {raw_pl:,.2f}; "
         f"fact {len(fact):,} rows / {fact.mailed.sum():,.0f} mailed / P/L {fact.net_pl.sum():,.2f}",
         rows=len(fact), mailed=float(fact.mailed.sum()), net_pl=float(fact.net_pl.sum()))
    pp = fact.predicted_pl
    note("predicted_pl", "info", f"{int(pp.isna().sum())} blank, {int((pp == 0).sum())} zero. Source estimate only; "
                                 "never mixed into actual Net P/L.")

    meta = {
        "source_hash": _file_hash(list(paths.values())),
        "files": {k: str(p) for k, p in paths.items()},
        "loaded_at": datetime.now().isoformat(timespec="seconds"),
        "rows": len(fact),
        "months": sorted(fact.month.dropna().unique().tolist()),
        "mail_date_range": [str(fact.mail_date.min().date()), str(fact.mail_date.max().date())],
    }
    return Dataset(fact=fact, dq=dq, meta=meta)


# ---------------- Snapshots (for "what changed" after a refresh) ----------------
def save_snapshot(ds: Dataset, label: str | None = None) -> str:
    """Persist a dataset; returns snapshot id. Same source files -> same id (no duplicate).
    Data loaded from outside data/raw (a per-session upload) is not written to shared disk."""
    if not all(Path(f).resolve().is_relative_to(ROOT.resolve()) for f in ds.meta["files"].values()):
        return f"session_{ds.meta['source_hash']}"
    SNAP_DIR.mkdir(parents=True, exist_ok=True)
    existing = [p for p in SNAP_DIR.iterdir() if p.is_dir() and p.name.endswith(ds.meta["source_hash"])]
    if existing:
        return existing[0].name
    sid = f"{datetime.now():%Y%m%d-%H%M%S}_{ds.meta['source_hash']}"
    d = SNAP_DIR / sid
    d.mkdir()
    ds.fact.to_parquet(d / "fact.parquet", index=False)
    (d / "meta.json").write_text(json.dumps({**ds.meta, "label": label, "snapshot_id": sid}, indent=2))
    (d / "dq.json").write_text(json.dumps(ds.dq, indent=2, default=str))
    return sid


def list_snapshots() -> list[dict]:
    if not SNAP_DIR.exists():
        return []
    out = []
    for d in sorted(SNAP_DIR.iterdir()):
        if (d / "meta.json").exists():
            out.append(json.loads((d / "meta.json").read_text()))
    return out


def load_snapshot(sid: str) -> Dataset:
    d = SNAP_DIR / sid
    return Dataset(fact=pd.read_parquet(d / "fact.parquet"),
                   dq=json.loads((d / "dq.json").read_text()),
                   meta=json.loads((d / "meta.json").read_text()))


def print_dq(dq: list[dict]) -> None:
    icon = {"ok": "OK  ", "info": "INFO", "fixed": "FIX ", "warn": "WARN", "error": "ERR "}
    for d in dq:
        print(f"[{icon.get(d['status'], d['status'])}] {d['check']}: {d['detail']}")


if __name__ == "__main__":
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else RAW_DIR
    ds = build(src)
    print_dq(ds.dq)
    print("\nsnapshot:", save_snapshot(ds))
