"""Direct-mail campaign decision dashboard + AI assistant.

Run:  streamlit run app.py
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

from src import metrics as M
from src.load import CHANNELS, FILES, RAW_DIR, UNMATCHED
from src.store import DataStore

load_dotenv()
st.set_page_config(page_title="Campaign Decisions", page_icon="📬", layout="wide")
def groq_key() -> str | None:
    """Key from .env locally, or from Streamlit Secrets when hosted. Accepts GROQ_API_KEY at the top
    level, any-case variants, or inside a [groq] section (api_key / GROQ_API_KEY)."""
    if os.getenv("GROQ_API_KEY"):
        return os.getenv("GROQ_API_KEY").strip()
    try:
        sec = {str(k).lower(): v for k, v in st.secrets.to_dict().items()}
    except Exception:
        return None
    val = sec.get("groq_api_key")
    if isinstance(sec.get("groq"), dict):
        g = {str(k).lower(): v for k, v in sec["groq"].items()}
        val = val or g.get("api_key") or g.get("groq_api_key")
    if isinstance(val, str) and val.strip():
        os.environ["GROQ_API_KEY"] = val.strip().strip('"')
        return os.environ["GROQ_API_KEY"]
    return None

# ------------------------------------------------------------------ look & feel
POS, NEG, INK, MUTED, ACCENT, GRID = "#16a34a", "#dc2626", "#101828", "#667085", "#1d4ed8", "#eef0f5"
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stMarkdown, .stDataFrame, button, input {font-family: 'Inter', 'Segoe UI', sans-serif !important;}
header[data-testid="stHeader"] {background: transparent; height: 2.6rem;}
.block-container {padding-top: 3.6rem; padding-bottom: 2rem; max-width: 1500px;}
h1, h2, h3 {letter-spacing: -.01em;}
.hero {background: linear-gradient(120deg,#0b1220 0%,#132447 60%,#1d3a6e 100%); color:#fff; border-radius:14px;
       padding:20px 26px; margin-bottom:16px; box-shadow:0 6px 18px rgba(11,18,32,.18); border-left:5px solid #3b82f6;}
.hero h1 {color:#fff; font-size:1.65rem; margin:0 0 4px 0; padding:0;}
.hero .sub {opacity:.85; font-size:.92rem;}
.hero .chips {margin-top:10px;}
.chip {display:inline-block; background:rgba(255,255,255,.14); border:1px solid rgba(255,255,255,.22); color:#fff;
       padding:3px 11px; border-radius:999px; font-size:.78rem; margin:0 6px 6px 0;}
.chip.warn {background:rgba(251,191,36,.22); border-color:rgba(251,191,36,.5);}
.kpi {background:#fff; border:1px solid #e4e7ec; border-radius:12px; padding:14px 16px 10px; height:100%;
      box-shadow:0 1px 3px rgba(16,24,40,.05);}
.kpi .label {font-size:.74rem; color:#667085; text-transform:uppercase; letter-spacing:.06em; font-weight:600;}
.kpi .value {font-size:1.75rem; font-weight:750; color:#101828; line-height:1.25; margin-top:2px;}
.kpi .delta {font-size:.82rem; font-weight:600;}
.kpi .up {color:#067647;} .kpi .down {color:#b42318;} .kpi .flat {color:#667085;}
.kpi .foot {font-size:.72rem; color:#98a2b3; margin-top:2px;}
.act {border-radius:12px; border-left-width:5px !important; padding:14px 16px; border:1px solid; height:100%;}
.act.SCALE {background:#ecfdf3; border-color:#abefc6;} .act.PAUSE {background:#fef3f2; border-color:#fecdca;}
.act.EVIDENCE {background:#fffaeb; border-color:#fedf89;}
.act .tag {font-size:.72rem; font-weight:800; letter-spacing:.08em;}
.act.SCALE .tag {color:#067647;} .act.PAUSE .tag {color:#b42318;} .act.EVIDENCE .tag {color:#b54708;}
.act .name {font-size:1.08rem; font-weight:700; color:#101828; margin:2px 0 6px;}
.act .big {font-size:1.45rem; font-weight:800; color:#101828;}
.act .small {font-size:.8rem; color:#475467;}
.section {font-size:1.02rem; font-weight:700; color:#0b1220; margin:22px 0 2px; padding-left:10px; border-left:3px solid #3b82f6;}
button[data-baseweb="tab"] p {font-weight:600; font-size:.95rem;}
.hint {font-size:.8rem; color:#667085; margin-bottom:6px;}
div[data-testid="stExpander"] details {border-radius:12px;}
</style>
""", unsafe_allow_html=True)


def layout(fig, h=330, **kw):
    fig.update_layout(height=h, margin=dict(l=8, r=8, t=30, b=8), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#fff",
                      font=dict(family="Inter, Segoe UI, sans-serif", size=12, color="#344054"),
                      legend=dict(orientation="h", y=1.1, x=0, bgcolor="rgba(0,0,0,0)"),
                      hoverlabel=dict(bgcolor="#101828", font_color="#fff", bordercolor="#101828"), **kw)
    fig.update_xaxes(gridcolor=GRID, zeroline=False)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    return fig


def n0(v):  return "–" if v is None or pd.isna(v) else f"{v:,.0f}"
def n1(v):  return "–" if v is None or pd.isna(v) else f"{v:,.1f}"
def n2(v):  return "–" if v is None or pd.isna(v) else f"{v:,.2f}"


def spark(values, highlight=None, color=ACCENT, w=220, h=38):
    v = [0 if x is None or pd.isna(x) else float(x) for x in values]
    if len(v) < 2:
        return ""
    lo, hi = min(v + [0]), max(v + [0])
    rng = (hi - lo) or 1
    xs = [i * (w - 8) / (len(v) - 1) + 4 for i in range(len(v))]
    ys = [h - 4 - (x - lo) / rng * (h - 8) for x in v]
    pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys))
    zero = h - 4 - (0 - lo) / rng * (h - 8)
    dots = "".join(f'<circle cx="{xs[i]:.1f}" cy="{ys[i]:.1f}" r="{3.6 if i == highlight else 2}" '
                   f'fill="{color if i == highlight else "#c7cbe0"}"/>' for i in range(len(v)))
    return (f'<svg width="100%" height="{h}" viewBox="0 0 {w} {h}" preserveAspectRatio="none">'
            f'<line x1="0" x2="{w}" y1="{zero:.1f}" y2="{zero:.1f}" stroke="#eaecf0" stroke-dasharray="3,3"/>'
            f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2.2" stroke-linejoin="round"/>{dots}</svg>')


def kpi(col, label, value, delta, delta_fmt, series, idx, foot, good_up=True):
    if delta is None or pd.isna(delta):
        d = '<span class="delta flat">no comparison</span>'
    else:
        cls = "flat" if abs(delta) < 1e-9 else ("up" if (delta > 0) == good_up else "down")
        arrow = "▲" if delta > 0 else ("▼" if delta < 0 else "•")
        d = f'<span class="delta {cls}">{arrow} {delta_fmt(delta)}</span>'
    col.markdown(f'<div class="kpi"><div class="label">{label}</div><div class="value">{value}</div>{d}'
                 f'{spark(series, idx)}<div class="foot">{foot}</div></div>', unsafe_allow_html=True)


# ------------------------------------------------------------------ state
def _have_data() -> bool:
    return all((RAW_DIR / f).exists() for f in FILES.values())


if "store" not in st.session_state and not _have_data():
    st.markdown('<div class="hero"><h1>Direct-mail campaign decisions</h1><div class="sub">Load the three source workbooks '
                'to start. They are validated, joined and checked on load; nothing is stored outside this app.</div></div>',
                unsafe_allow_html=True)
    ups = {k: st.file_uploader(FILES[k], type="xlsx", key=f"init_{k}") for k in FILES}
    if st.button("Load workbooks", type="primary", disabled=not all(ups.values())):
        # private to this browser session: a temp folder, never the shared data/raw
        sess_dir = Path(tempfile.mkdtemp(prefix="campaign_"))
        for k, u in ups.items():
            (sess_dir / FILES[k]).write_bytes(u.getvalue())
        st.session_state.store = DataStore(sess_dir)
        st.session_state.chat, st.session_state.assistant = [], None
        st.rerun()
    st.stop()

if "store" not in st.session_state:
    st.session_state.store = DataStore()
    st.session_state.chat = []
    st.session_state.assistant = None
store: DataStore = st.session_state.store
fact = store.current.fact
meta = store.current.meta
dq_open = [d for d in store.current.dq if d["status"] in ("warn", "error")]

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown("### Campaign Decisions")
    st.caption("Direct-mail performance · decision support")
    months = sorted(fact.month.dropna().unique())
    focus = st.selectbox("Focus month", months, index=len(months) - 1, format_func=lambda m: pd.Period(m).strftime("%B %Y"))
    cmp_opts = [m for m in months if m != focus]
    default_cmp = max([m for m in cmp_opts if m < focus], default=cmp_opts[0]) if cmp_opts else None
    compare = st.selectbox("Compare with", cmp_opts, index=cmp_opts.index(default_cmp) if default_cmp else 0,
                           format_func=lambda m: pd.Period(m).strftime("%B %Y"))
    st.markdown("**Filters**")
    f_brand = st.multiselect("Catalog brand", sorted(b for b in fact.brand.unique() if b != UNMATCHED), placeholder="All brands")
    cat_pool = fact[fact.brand.isin(f_brand)] if f_brand else fact
    f_cat = st.multiselect("Catalog category", sorted(c for c in cat_pool.category.unique() if c != UNMATCHED),
                           placeholder="All categories")
    f_list = st.multiselect("List source", sorted(fact.list_source.dropna().unique()), placeholder="All list sources")
    filters = {k: v for k, v in {"brand": f_brand, "category": f_cat, "list_source": f_list}.items() if v}
    if f_brand or f_cat:
        um = fact[~fact.catalog_match]
        st.caption(f"ℹ️ Brand/category filters exclude {len(um)} rows with no catalog match ({um.mailed.sum():,.0f} mailed). "
                   "They stay in unfiltered totals.")

    st.divider()
    st.markdown("**Data**")
    st.caption(f"Version `{meta.get('snapshot_id')}`  \nLoaded {meta['loaded_at'].replace('T', ' ')}  \n"
               f"{meta['rows']:,} rows · {meta['mail_date_range'][0]} → {meta['mail_date_range'][1]}")
    with st.expander("Refresh from replacement workbook"):
        st.caption("Upload replacement workbook(s); missing ones come from data/raw. "
                   "Or overwrite files in data/raw and click Reload.")
        ups = {k: st.file_uploader(FILES[k], type="xlsx", key=f"up_{k}") for k in FILES}
        c1, c2 = st.columns(2)
        do_upload = c1.button("Load uploads", disabled=not any(ups.values()), use_container_width=True, type="primary")
        do_reload = c2.button("Reload data/raw", use_container_width=True)
        if do_upload or do_reload:
            try:
                info = store.refresh({k: u.getvalue() for k, u in ups.items() if u} if do_upload else None)
            except Exception as e:
                st.error(f"Refresh failed, current data kept: {e}")
            else:
                if info["changed"]:
                    if st.session_state.assistant:
                        st.session_state.assistant.note_refresh(info)
                    st.session_state.chat.append({"role": "system", "content":
                                                  f"🔄 Data refreshed: `{info['previous']}` → `{info['current']}`."})
                    st.toast("Data refreshed – ask the assistant what changed.", icon="🔄")
                    st.rerun()
                else:
                    st.info(info["detail"])

# ------------------------------------------------------------------ hero
filt, _ = M.apply_filters(fact, filters)
allt = M.totals(fact)
fdesc = " · ".join(f"{k.replace('_', ' ')}: {', '.join(v)}" for k, v in filters.items()) or "No filters"
st.markdown(f"""
<div class="hero"><h1>Direct-mail campaign decisions</h1>
<div class="sub">What to scale, what to pause, where to gather more evidence · month of mail_date · money in source units</div>
<div class="chips"><span class="chip">{pd.Period(focus).strftime('%b %Y')} vs {pd.Period(compare).strftime('%b %Y')}</span>
<span class="chip">{fdesc}</span>
<span class="chip">All data: {allt['mailed']:,.0f} mailed · Net P/L {allt['net_pl']:,.0f} · {allt['pl_per_k']:,.1f} per 1,000</span>
<span class="chip {'warn' if dq_open else ''}">{str(len(dq_open)) + ' data checks to review' if dq_open else 'All data checks passed'}</span></div>
</div>""", unsafe_allow_html=True)

dash, chat_tab, dq_tab = st.tabs(["Dashboard", "AI Assistant", "Data quality & definitions"])

# ================================================================== DASHBOARD
with dash:
    mt = M.aggregate(filt, ["month"]).set_index("month").reindex(months)
    fm, cm = mt.loc[focus], mt.loc[compare]
    idx = months.index(focus)
    k = st.columns(4)
    kpi(k[0], "Volume mailed", n0(fm.mailed), fm.mailed - cm.mailed, lambda d: f"{d:+,.0f} vs {compare}",
        mt.mailed.tolist(), idx, "pieces mailed in focus month")
    kpi(k[1], "Actual Net P/L", n0(fm.net_pl), fm.net_pl - cm.net_pl, lambda d: f"{d:+,.0f} vs {compare}",
        mt.net_pl.tolist(), idx, "reported net_pl, source units")
    kpi(k[2], "Net P/L per 1,000 mailed", n1(fm.pl_per_k), fm.pl_per_k - cm.pl_per_k, lambda d: f"{d:+,.1f} vs {compare}",
        mt.pl_per_k.tolist(), idx, "Σ net_pl ÷ Σ mailed × 1,000")
    kpi(k[3], "Net orders per 1,000", n2(fm.orders_per_k) if pd.notna(fm.orders_per_k) else "no response data",
        fm.orders_per_k - cm.orders_per_k, lambda d: f"{d:+,.2f} vs {compare}", mt.orders_per_k.tolist(), idx,
        f"response coverage {fm.response_coverage:.0%}" if pd.notna(fm.response_coverage) else "")
    if pd.notna(fm.response_coverage) and fm.response_coverage < 0.999:
        st.warning(f"Only {fm.response_coverage:.0%} of {focus} mailed volume has Campaign Response data – order metrics are incomplete.")

    # --- actions
    st.markdown('<div class="section">Recommended actions</div>', unsafe_allow_html=True)
    by = st.segmented_control("Decide by", ["list_source", "segment"], default="list_source", label_visibility="collapsed",
                              format_func=lambda x: "By list source" if x == "list_source" else "By segment (≥ 10,000 mailed)")
    by = by or "list_source"
    rec = M.recommend_actions(fact, filters, month=focus, by=by)
    acols = st.columns(3)
    for c, a in zip(acols, rec["actions"]):
        cls = "EVIDENCE" if a["type"] == "GATHER EVIDENCE" else a["type"]
        icon = {"SCALE": "▲", "PAUSE": "■", "EVIDENCE": "●"}[cls]
        prior = ""
        if a.get("prior_month"):
            p = a["prior_month"]
            prior = (f'<div class="small">{p["month"]}: {p["pl_per_k"]:,.1f} per 1,000 on {p["mailed"]:,} mailed'
                     f'{"" if p["meets_threshold"] else " (below threshold)"}</div>')
        c.markdown(f'''<div class="act {cls}"><div class="tag">{icon} {a["type"]}</div>
<div class="name">{a["label"]}</div>
<div><span class="big">{a["pl_per_k"]:,.1f}</span> <span class="small">Net P/L per 1,000</span></div>
<div class="small">on <b>{a["mailed"]:,}</b> mailed · Net P/L <b>{a["net_pl"]:,.0f}</b> · {a["orders_per_k"]:.2f} orders / 1,000 · {a["month"]}</div>
{prior}<div class="small" style="margin-top:6px">{a["why"]}</div></div>''', unsafe_allow_html=True)
    if not rec["actions"]:
        st.warning("No group meets the volume threshold under these filters – coverage insufficient for a recommendation.")
    for n in rec["notes"]:
        st.caption("ℹ️ " + n)

    # --- row: trend + heatmap
    st.markdown('<div class="section">Month by month</div>', unsafe_allow_html=True)
    c1, c2 = st.columns([1.1, 1])
    with c1:
        st.markdown('<div class="hint">Bars = volume mailed (focus & comparison months highlighted) · line = Net P/L per 1,000</div>',
                    unsafe_allow_html=True)
        colors = [ACCENT if m == focus else ("#93c5fd" if m == compare else "#dfe3ee") for m in months]
        fig = go.Figure()
        fig.add_bar(x=months, y=mt.mailed, name="Mailed", marker_color=colors, yaxis="y",
                    customdata=np.stack([mt.net_pl, mt.pl_per_k], axis=-1),
                    hovertemplate="<b>%{x}</b><br>Mailed %{y:,.0f}<br>Net P/L %{customdata[0]:,.0f}<br>"
                                  "Per 1,000 %{customdata[1]:,.1f}<extra></extra>")
        fig.add_scatter(x=months, y=mt.pl_per_k, name="Net P/L per 1,000", mode="lines+markers+text", yaxis="y2",
                        text=[n0(v) for v in mt.pl_per_k], textposition="top center", line=dict(color="#111827", width=3),
                        marker=dict(size=9, color=[POS if (v or 0) >= 0 else NEG for v in mt.pl_per_k.fillna(0)]),
                        hovertemplate="%{x}: %{y:,.1f} per 1,000<extra></extra>")
        layout(fig, 330, yaxis=dict(title="Mailed", gridcolor=GRID),
               yaxis2=dict(title="Net P/L per 1,000", overlaying="y", side="right", showgrid=False, zeroline=True,
                           zerolinecolor="#fca5a5"))
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    with c2:
        st.markdown('<div class="hint">List source × month · colour = Net P/L per 1,000 · text = rate and volume mailed</div>',
                    unsafe_allow_html=True)
        hm = M.aggregate(filt, ["list_source", "month"])
        order = hm.groupby("list_source").mailed.sum().sort_values(ascending=False).index.tolist()
        rate = hm.pivot(index="list_source", columns="month", values="pl_per_k").reindex(index=order, columns=months)
        vol = hm.pivot(index="list_source", columns="month", values="mailed").reindex(index=order, columns=months)
        txt = [[(f"{r:,.0f} · {v / 1000:,.0f}k" if pd.notna(r) else "")
                for r, v in zip(rr, vv)] for rr, vv in zip(rate.values, vol.values)]
        fig = go.Figure(go.Heatmap(z=rate.clip(-600, 600).values, x=months, y=order, text=txt, texttemplate="%{text}",
                                   colorscale=[[0, "#b91c1c"], [0.5, "#f8fafc"], [1, "#15803d"]], zmid=0, zmin=-600, zmax=600,
                                   customdata=np.dstack([rate.values, vol.values]),
                                   hovertemplate="<b>%{y}</b> · %{x}<br>%{customdata[0]:,.1f} per 1,000<br>"
                                                 "%{customdata[1]:,.0f} mailed<extra></extra>",
                                   colorbar=dict(title="per 1k", thickness=10)))
        layout(fig, 330)
        fig.update_xaxes(showgrid=False)
        fig.update_yaxes(showgrid=False, autorange="reversed")
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    # --- row: segment map + channels
    c1, c2 = st.columns([1.1, 1])
    with c1:
        st.markdown(f'<div class="section">Segment map · {focus}</div>', unsafe_allow_html=True)
        st.markdown('<div class="hint">Each bubble is a named segment (after filters). Right of the dashed line = ≥ 10,000 mailed, '
                    'eligible for ranking. Upper-right → scale · lower-right → pause · upper-left → gather evidence.</div>',
                    unsafe_allow_html=True)
        sg = M.aggregate(filt[(filt.month == focus) & filt.segment.notna()], ["segment"])
        sg = sg[sg.mailed >= 500]
        if sg.empty:
            st.info("No named segments with volume under these filters.")
        else:
            elig = sg.mailed >= M.MIN_SEGMENT_MAILED
            fig = go.Figure()
            for mask, name, op in [(~elig, "below 10,000 mailed", 0.35), (elig, "≥ 10,000 mailed", 0.9)]:
                d = sg[mask]
                fig.add_scatter(x=d.mailed, y=d.pl_per_k, mode="markers", name=name, text=d.segment,
                                marker=dict(size=np.clip(np.sqrt(d.mailed) / 6, 6, 40), opacity=op,
                                            color=[POS if v >= 0 else NEG for v in d.pl_per_k],
                                            line=dict(width=1, color="#fff")),
                                customdata=np.stack([d.net_pl, d.orders_per_k], axis=-1),
                                hovertemplate="<b>%{text}</b><br>%{x:,.0f} mailed<br>%{y:,.1f} per 1,000<br>"
                                              "Net P/L %{customdata[0]:,.0f}<br>%{customdata[1]:.2f} orders / 1,000<extra></extra>")
            lab = pd.concat([sg[elig].nlargest(2, "pl_per_k"), sg[elig].nsmallest(2, "pl_per_k")]).drop_duplicates("segment")
            for i, (_, r) in enumerate(lab.iterrows()):
                fig.add_annotation(x=np.log10(r.mailed), y=r.pl_per_k, text=r.segment[:26], showarrow=True, arrowhead=0,
                                   arrowcolor="#98a2b3", ax=-60 if i % 2 else 50, ay=-28 if r.pl_per_k >= 0 else 28,
                                   font=dict(size=10, color="#344054"), bgcolor="rgba(255,255,255,.85)")
            fig.add_vline(x=M.MIN_SEGMENT_MAILED, line_dash="dash", line_color="#98a2b3")
            fig.add_hline(y=0, line_color="#fca5a5")
            layout(fig, 380, xaxis=dict(type="log", title="Mailed (log scale)"), yaxis=dict(title="Net P/L per 1,000"))
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    with c2:
        st.markdown(f'<div class="section">Order channels · {focus}</div>', unsafe_allow_html=True)
        st.markdown('<div class="hint">Why list sources differ: orders per 1,000 mailed by channel (as reported; Unknown is a '
                    'source bucket). Weak response explains most negative Net P/L.</div>', unsafe_allow_html=True)
        ch = M.aggregate(filt[filt.month == focus], ["list_source"])
        ch = ch[(ch.mailed >= 1000) & (ch.resp_mailed > 0)].sort_values("orders_per_k")
        if ch.empty:
            st.info("No response data for this month/filters.")
        else:
            fig = go.Figure()
            for col, colr in zip(CHANNELS, ["#1d4ed8", "#f59e0b", "#10b981", "#cbd5e1"]):
                fig.add_bar(y=ch.list_source, x=ch[col] / ch.resp_mailed * 1000, orientation="h",
                            name=col.replace("_orders", "").title(), marker_color=colr,
                            customdata=ch[col], hovertemplate="%{y} · " + col.replace("_orders", "") +
                            ": %{customdata:,.0f} orders (%{x:.2f} per 1,000)<extra></extra>")
            for _, r in ch.iterrows():
                fig.add_annotation(y=r.list_source, x=(r[CHANNELS].sum() / r.resp_mailed * 1000), xanchor="left",
                                   text=f"  P/L {r.pl_per_k:,.0f}/1k", showarrow=False,
                                   font=dict(size=11, color=POS if r.pl_per_k >= 0 else NEG))
            layout(fig, 380, barmode="stack", xaxis=dict(title="Orders per 1,000 mailed"))
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    # --- segment ranking table with drill-down
    st.markdown(f'<div class="section">Segment ranking · {focus} vs {compare}</div>', unsafe_allow_html=True)
    st.markdown('<div class="hint">Named segments with ≥ 10,000 mailed after filters, threshold applied separately in each month. '
                '<b>Click a row</b> to drill into that segment.</div>', unsafe_allow_html=True)
    sc = M.compare_months(fact, compare, focus, "segment", filters)
    seg_q = M.query(fact, ["segment"], filters={**filters, "month": [focus]}, limit=None)
    for n in seg_q["coverage_notes"]:
        st.caption("ℹ️ " + n)
    if sc.empty:
        st.warning("No named segment reaches 10,000 mailed in either month under these filters – insufficient coverage.")
    else:
        show = sc[["segment", "mailed_b", "net_pl_b", "pl_per_k_b", "orders_per_k_b", "mailed_a", "pl_per_k_a",
                   "pl_per_k_change", "status"]].reset_index(drop=True)
        show.columns = ["Segment", f"Mailed {focus}", f"Net P/L {focus}", f"Per 1k {focus}", f"Orders/1k {focus}",
                        f"Mailed {compare}", f"Per 1k {compare}", "Δ per 1k", "Meets threshold in"]
        show["Meets threshold in"] = show["Meets threshold in"].replace({"both": "both months"})
        fmt = {f"Mailed {focus}": "{:,.0f}", f"Net P/L {focus}": "{:,.0f}", f"Per 1k {focus}": "{:,.1f}",
               f"Orders/1k {focus}": "{:,.2f}", f"Mailed {compare}": "{:,.0f}", f"Per 1k {compare}": "{:,.1f}", "Δ per 1k": "{:+,.1f}"}
        # comparison-month cells are blank when the segment is below 10k mailed in that month: show "—", not None
        for col in [f"Mailed {compare}", f"Per 1k {compare}", "Δ per 1k"]:
            show[col] = [("—" if pd.isna(v) else fmt[col].format(v)) for v in show[col]]
        styled = (show.style.format({k: v for k, v in fmt.items() if k in show.columns and pd.api.types.is_numeric_dtype(show[k])})
                  .background_gradient(subset=[f"Per 1k {focus}"], cmap="RdYlGn", vmin=-600, vmax=600)
                  .map(lambda v: "color:#98a2b3" if v == "—" else "", subset=[f"Mailed {compare}", f"Per 1k {compare}", "Δ per 1k"]))
        ev = st.dataframe(styled, hide_index=True, use_container_width=True, height=360, on_select="rerun",
                          selection_mode="single-row", key="segtable")
        sel = ev.selection.rows if ev and hasattr(ev, "selection") else []
        if sel:
            seg = show.iloc[sel[0]]["Segment"]
            sd = filt[filt.segment == seg]
            st.markdown(f"#### 🔍 {seg}")
            d1, d2 = st.columns([1.2, 1])
            sm = M.aggregate(sd, ["month"]).set_index("month").reindex(months)
            fig = go.Figure()
            fig.add_bar(x=months, y=sm.mailed, name="Mailed", marker_color=["#1d4ed8" if (v or 0) >= M.MIN_SEGMENT_MAILED
                                                                            else "#c7d2fe" for v in sm.mailed.fillna(0)])
            fig.add_scatter(x=months, y=sm.pl_per_k, name="Per 1,000", yaxis="y2", mode="lines+markers",
                            line=dict(color="#111827", width=3))
            fig.add_hline(y=M.MIN_SEGMENT_MAILED, line_dash="dot", line_color="#98a2b3",
                          annotation_text="10k threshold", annotation_position="top left")
            layout(fig, 280, yaxis=dict(title="Mailed"), yaxis2=dict(title="Per 1,000", overlaying="y", side="right",
                                                                    showgrid=False))
            d1.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
            bl = M.aggregate(sd[sd.month == focus], ["list_source"])[["list_source", "mailed", "net_pl", "pl_per_k", "orders_per_k"]]
            d2.markdown(f"**{focus} by list source**")
            d2.dataframe(bl.style.format({"mailed": "{:,.0f}", "net_pl": "{:,.0f}", "pl_per_k": "{:,.1f}", "orders_per_k": "{:,.2f}"}),
                         hide_index=True, use_container_width=True)
            if d2.button(f"💬 Ask the assistant about this segment", use_container_width=True):
                st.session_state.pending_q = (f"How did the segment '{seg}' perform in {focus} vs {compare}, "
                                              f"with orders by channel?")
                st.toast("Question queued – open the Assistant tab.", icon="💬")

    with st.expander("List-source table"):
        lc = M.compare_months(fact, compare, focus, "list_source", filters, min_mailed=0).sort_values("mailed_b", ascending=False)
        lc.columns = [c.replace("_a", f" {compare}").replace("_b", f" {focus}") for c in lc.columns]
        st.dataframe(lc.style.format(precision=1, thousands=","), hide_index=True, use_container_width=True)

# ================================================================== ASSISTANT
SUGGESTIONS = [
    "How did External lists do in August?",
    "Only Potency – split those orders by channel",
    "Which segments should I scale and pause?",
    "Compare July and August by list source",
    "What changed after the refresh, and what should I do first?",
    "Which data-quality issues should I know about?",
]
with chat_tab:
    key = groq_key()
    if not key:
        st.warning("**No Groq API key found.**\n\n"
                   "- **Hosted on Streamlit Cloud:** *Manage app → ⋮ → Settings → Secrets*, add the line below, "
                   "click Save, then reload the page:\n\n"
                   "  `GROQ_API_KEY = \"gsk_...\"`\n"
                   "- **Running locally:** put `GROQ_API_KEY=gsk_...` in a `.env` file next to app.py and restart.")
    else:
        if st.session_state.assistant is None:
            from src.assistant import Assistant
            st.session_state.assistant = Assistant(store)
        asst = st.session_state.assistant

        top = st.columns([2.6, 1.5, 1, 1])
        ctx = asst.context
        top[0].markdown("**Active filters in chat:** " + (" ".join(f"`{k}: {', '.join(v)}`" for k, v in ctx.items()) if ctx
                                                         else "`none – all data`"))
        if top[1].button("⤵️ Use dashboard filters", use_container_width=True,
                         help="Copy the sidebar filters and focus month into the chat context"):
            asst.context = {**filters, "month": [focus]}
            asst.messages.append({"role": "system", "content": f"The user applied dashboard filters: {json.dumps(asst.context)}"})
            st.rerun()
        if top[2].button("🧹 Clear filters", use_container_width=True):
            asst.clear_context()
            st.rerun()
        if top[3].button("🗑️ New chat", use_container_width=True):
            asst.messages, asst.context, st.session_state.chat = [], {}, []
            st.rerun()
        st.caption(f"Model `{asst.model}` via Groq · numbers come only from read-only tools over the dashboard's metric layer.")

        def render_trace(trace):
            for t in trace:
                args = ", ".join(f"{k}={json.dumps(v)}" for k, v in t["args"].items())
                with st.expander(f"🔧 **{t['tool']}**({args[:120]}{'…' if len(args) > 120 else ''})"):
                    a, b = st.columns([1, 2])
                    a.markdown("**Parameters**")
                    a.code(json.dumps(t["args"], indent=1), language="json")
                    b.markdown("**Returned data**")
                    res = t["result"]
                    rows = res.get("rows") if isinstance(res, dict) else None
                    if rows:
                        b.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
                    if isinstance(res, dict):
                        for n in res.get("coverage_notes", []) + res.get("notes", []):
                            b.caption("ℹ️ " + n)
                    b.json({k: v for k, v in res.items() if k != "rows"} if isinstance(res, dict) else res, expanded=False)

        if not st.session_state.chat:
            st.markdown("##### 👋 Ask about volume, Net P/L, segments, list sources, orders and channels")
        for m in st.session_state.chat:
            if m["role"] == "system":
                st.info(m["content"] + "  Ask: *what changed and what should I do first?*")
                continue
            with st.chat_message(m["role"], avatar="🧑‍💼" if m["role"] == "user" else "📊"):
                if m.get("trace"):
                    render_trace(m["trace"])
                st.markdown(m["content"])

        picked = st.pills("Try:", SUGGESTIONS, key=f"pill_{len(st.session_state.chat)}", label_visibility="collapsed")
        q = st.chat_input("Ask about mailed volume, Net P/L, segments, list sources, orders, channels…")
        q = q or picked or st.session_state.pop("pending_q", None)
        if q:
            st.session_state.chat.append({"role": "user", "content": q})
            with st.chat_message("user", avatar="🧑‍💼"):
                st.markdown(q)
            with st.chat_message("assistant", avatar="📊"):
                note = st.empty()
                asst.status = lambda t: note.caption("⏳ " + t)
                with st.spinner("Querying the metric layer…"):
                    try:
                        out = asst.ask(q)
                    except Exception as e:
                        out = {"answer": f"⚠️ {e}", "trace": [], "context": asst.context}
            st.session_state.chat.append({"role": "assistant", "content": out["answer"], "trace": out["trace"]})
            st.rerun()

# ================================================================== DATA QUALITY
with dq_tab:
    dq = pd.DataFrame(store.current.dq)
    counts = dq.status.value_counts()
    cc = st.columns(5)
    for c, (s, lbl) in zip(cc, [("ok", "✅ Passed"), ("fixed", "🛠️ Fixed on load"), ("info", "ℹ️ Info"),
                                ("warn", "⚠️ Review"), ("error", "❌ Errors")]):
        c.metric(lbl, int(counts.get(s, 0)))
    icon = {"ok": "✅", "info": "ℹ️", "fixed": "🛠️", "warn": "⚠️", "error": "❌"}
    dq.insert(0, "", dq.status.map(icon))
    order = {"error": 0, "warn": 1, "fixed": 2, "info": 3, "ok": 4}
    dq = dq.sort_values("status", key=lambda s: s.map(order))
    st.dataframe(dq[["", "check", "detail", "rows", "mailed", "net_pl"]], hide_index=True, use_container_width=True,
                 column_config={"detail": st.column_config.TextColumn(width="large")})
    st.markdown("#### Metric definitions")
    st.markdown("""
| Metric | Definition |
|---|---|
| Month | Calendar month of `mail_date` |
| Volume mailed | `Σ mailed` |
| Actual Net P/L | `Σ net_pl` (reported actual; `predicted_pl` never used) |
| Net P/L per 1,000 mailed | `Σ net_pl ÷ Σ mailed × 1,000` – ratio of sums, never an average of row rates |
| Net orders per 1,000 | `Σ net_orders ÷ Σ mailed with response data × 1,000` (coverage shown) |
| Channel views | mail / phone / web / unknown orders as reported; Unknown is a source bucket |
| Segment rankings | named segments (trimmed label), ≥ 10,000 mailed **after filters**, threshold applied **separately per month** |
| Unfiltered totals | all rows, including rows with no catalog match |
| External lists | `list_source == "External"` exactly |
""")
    st.markdown("#### Load history")
    st.dataframe(pd.DataFrame(store.history), hide_index=True, use_container_width=True)
