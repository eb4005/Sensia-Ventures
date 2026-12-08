"""Checks that the metric definitions in the brief hold. Run: python -m pytest -q"""
from pathlib import Path

import pandas as pd
import pytest

from src import metrics as M
from src.load import RAW_DIR, build


def _fact(rows):
    """Tiny synthetic fact table in the loader's output shape."""
    base = {"brand": "B", "category": "C", "product_family": "F", "catalog_match": True, "net_orders": 0,
            "gross_orders": 0, "refund_orders": 0, "mail_orders": 0, "phone_orders": 0, "web_orders": 0,
            "unknown_orders": 0, "gross_sales": 0.0, "refund_amount": 0.0, "net_sales": 0.0,
            "campaign_group": "G", "mailing_code": "G", "offer_code": "O", "source_code": "S"}
    df = pd.DataFrame([{**base, "record_id": i, **r} for i, r in enumerate(rows)])
    return df


def test_rate_is_ratio_of_sums_not_mean_of_rates():
    f = _fact([{"month": "2026-08", "segment": "A", "list_source": "Internal", "mailed": 1000, "net_pl": 1000},
               {"month": "2026-08", "segment": "A", "list_source": "Internal", "mailed": 9000, "net_pl": -900}])
    t = M.totals(f)
    assert t["pl_per_k"] == pytest.approx(10.0)        # (1000-900)/10000*1000, not mean(1000,-100)=450


def test_segment_threshold_applies_after_filters_and_per_month():
    f = _fact([{"month": "2026-07", "segment": "A", "list_source": "Internal", "mailed": 12000, "net_pl": 100},
               {"month": "2026-08", "segment": "A", "list_source": "Internal", "mailed": 6000, "net_pl": 100},
               {"month": "2026-08", "segment": "A", "list_source": "External", "mailed": 6000, "net_pl": 100}])
    # all of Aug: 12,000 -> qualifies
    assert [r["segment"] for r in M.query(f, ["segment"], {"month": ["2026-08"]})["rows"]] == ["A"]
    # after filter to Internal: 6,000 -> hidden, coverage note explains it
    q = M.query(f, ["segment"], {"month": ["2026-08"], "list_source": ["Internal"]})
    assert q["rows"] == [] and any("below" in n for n in q["coverage_notes"])
    # comparison: threshold separately per month
    c = M.compare_months(f, "2026-07", "2026-08", "segment", {"list_source": ["Internal"]})
    assert c.iloc[0].status == "only 2026-07"


def test_unnamed_segments_in_totals_not_in_rankings():
    f = _fact([{"month": "2026-08", "segment": "A", "list_source": "Internal", "mailed": 20000, "net_pl": 50},
               {"month": "2026-08", "segment": None, "list_source": "No category", "mailed": 5, "net_pl": -3}])
    assert M.totals(f)["mailed"] == 20005
    assert [r["segment"] for r in M.query(f, ["segment"])["rows"]] == ["A"]


def test_external_is_exact_label():
    f = _fact([{"month": "2026-08", "segment": "A", "list_source": "External", "mailed": 100, "net_pl": 1},
               {"month": "2026-08", "segment": "A", "list_source": "External Coop", "mailed": 100, "net_pl": 1}])
    assert M.query(f, filters={"list_source": ["External"]})["totals_in_scope"]["mailed"] == 100


@pytest.mark.skipif(not (RAW_DIR / "Campaign Results.xlsx").exists(), reason="workbooks not present")
def test_real_data_reconciles_and_keeps_unmatched():
    ds = build()
    raw = pd.read_excel(RAW_DIR / "Campaign Results.xlsx")
    f = ds.fact
    assert len(f) == len(raw) and f.record_id.is_unique
    assert f.mailed.sum() == raw.mailed.sum()
    assert f.net_pl.sum() == pytest.approx(raw.net_pl.sum())
    assert (~f.catalog_match).sum() > 0                                  # unmatched rows still present
    branded = M.query(f, filters={"brand": sorted(set(f.brand) - {"(Unmatched offer)"})})
    assert branded["totals_in_scope"]["mailed"] == f[f.catalog_match].mailed.sum()
    assert all(s == s.strip() for s in f.segment.dropna())
    for d in ds.dq:
        assert d["status"] != "error", d
