"""Website Conversion A/B Testing Dashboard (Streamlit)."""
import io
import datetime as dt

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from data_generator import generate_dataset, REQUIRED_COLUMNS
from stats_utils import (
    group_summary, lift_metrics, two_proportion_test, required_sample_size,
    validate_experiment, segment_table, bootstrap_revenue_ci,
)

st.set_page_config(page_title="Website Experimentation Analytics", page_icon="📊",
                   layout="wide", initial_sidebar_state="expanded")

NAVY, BLUE, LIGHT_BLUE, GRAY = "#0F1F3D", "#2563EB", "#93C5FD", "#94A3B8"
COLORS = {"A": GRAY, "B": BLUE}
PAGES = ["Overview", "Experiment Setup", "Conversion Analysis", "Statistical Testing",
         "Sample Size Calculator", "Segment Analysis", "Data Explorer",
         "Experiment Conclusion", "Export Report"]

# ----------------------------------------------------------------------------- CSS
st.markdown(f"""
<style>
.stApp {{ background: #F5F7FA; color: {NAVY}; }}
h1, h2, h3, h4, p, label, span, div {{ font-family: 'Inter', 'Segoe UI', sans-serif; }}
h1, h2, h3, h4 {{ color: {NAVY}; }}
section[data-testid="stSidebar"] {{ background: #FFFFFF; border-right: 1px solid #E2E8F0; }}
section[data-testid="stSidebar"] .stRadio label {{
    padding: 8px 12px; border-radius: 8px; width: 100%; transition: background .15s;
}}
section[data-testid="stSidebar"] .stRadio label:hover {{ background: #EFF6FF; }}
.app-header {{ background: #FFFFFF; border-radius: 14px; padding: 22px 28px; margin-bottom: 18px;
    box-shadow: 0 1px 3px rgba(15,31,61,.08); border-left: 5px solid {BLUE}; }}
.app-header h1 {{ margin: 0; font-size: 1.7rem; font-weight: 700; }}
.app-header p {{ margin: 4px 0 0 0; color: #64748B; font-size: .98rem; }}
.kpi {{ background: #FFFFFF; border-radius: 14px; padding: 16px 18px; margin-bottom: 14px;
    box-shadow: 0 1px 3px rgba(15,31,61,.08); transition: box-shadow .2s, transform .2s; min-height: 108px; }}
.kpi:hover {{ box-shadow: 0 6px 16px rgba(37,99,235,.15); transform: translateY(-1px); }}
.kpi .label {{ font-size: .78rem; color: #64748B; text-transform: uppercase; letter-spacing: .04em; }}
.kpi .value {{ font-size: 1.65rem; font-weight: 700; color: {NAVY}; margin-top: 4px; }}
.kpi .sub {{ font-size: .8rem; color: #64748B; margin-top: 2px; }}
.kpi .pos {{ color: #059669; }} .kpi .neg {{ color: #DC2626; }} .kpi .neu {{ color: #D97706; }}
.card {{ background: #FFFFFF; border-radius: 14px; padding: 18px 22px; margin-bottom: 14px;
    box-shadow: 0 1px 3px rgba(15,31,61,.08); }}
.pill {{ display:inline-block; padding: 3px 10px; border-radius: 999px; font-size: .78rem; font-weight: 600; }}
.pill.ok {{ background:#DCFCE7; color:#166534; }} .pill.warn {{ background:#FEF3C7; color:#92400E; }}
.pill.fail {{ background:#FEE2E2; color:#991B1B; }}
.check {{ display:flex; gap:12px; align-items:flex-start; padding:10px 0; border-bottom:1px solid #F1F5F9; }}
.check:last-child {{ border-bottom:none; }}
.conf-row {{ display:flex; justify-content:space-between; padding:8px 0; border-bottom:1px solid #F1F5F9; }}
.conf-row span:first-child {{ color:#64748B; }} .conf-row span:last-child {{ font-weight:600; }}
.note {{ background:#EFF6FF; border-left:4px solid {BLUE}; padding:10px 14px; border-radius:8px; font-size:.9rem; }}
#MainMenu, footer {{ visibility: hidden; }}
@media (max-width: 768px) {{
  .app-header {{ padding: 16px; }} .app-header h1 {{ font-size: 1.25rem; }}
  .kpi .value {{ font-size: 1.3rem; }}
}}
</style>
""", unsafe_allow_html=True)


# ----------------------------------------------------------------------------- helpers
def kpi(label, value, sub="", tone=""):
    st.markdown(f"""<div class="kpi"><div class="label">{label}</div>
    <div class="value">{value}</div><div class="sub {tone}">{sub}</div></div>""",
                unsafe_allow_html=True)


def style_fig(fig, height=340):
    fig.update_layout(template="plotly_white", height=height, margin=dict(l=10, r=10, t=40, b=10),
                      font=dict(color=NAVY), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", legend_title_text="",
                      title_font=dict(size=15, color=NAVY))
    return fig


def fmt_p(p):
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return "n/a"
    return "< 0.0001" if p < 0.0001 else f"{p:.4f}"


def default_config():
    today = dt.date.today()
    return {
        "name": "Website Signup Optimization", "id": "EXP-001",
        "objective": "Increase signup conversion rate by redesigning the signup page.",
        "control": "Original website signup page",
        "treatment": "Redesigned signup page with improved CTA button and layout",
        "primary": "Signup Conversion Rate",
        "secondary": ["Revenue per Visitor", "Bounce Rate", "Average Session Duration"],
        "start": today - dt.timedelta(days=14), "end": today,
        "alloc_a": 50, "alpha": 5, "power": 80, "mde": 10.0,
    }


def load_new_dataset(n=10000):
    cfg = st.session_state["cfg"]
    st.session_state["df"] = generate_dataset(n=n, experiment_id=cfg["id"])
    st.session_state["source"] = "Synthetic"


def prepare_uploaded(df):
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        return None, missing
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    return df, []


# ----------------------------------------------------------------------------- state
if "cfg" not in st.session_state:
    st.session_state["cfg"] = default_config()
if "df" not in st.session_state:
    load_new_dataset()

cfg = st.session_state["cfg"]
alpha = cfg["alpha"] / 100
power = cfg["power"] / 100
mde = cfg["mde"] / 100

# ----------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown(f"### 📊 Experiment Analytics")
    page = st.radio("Navigation", PAGES, label_visibility="collapsed")
    st.markdown("---")
    st.markdown("**Data**")
    n_rows = st.number_input("Visitors to generate", 1000, 200000, 10000, step=1000)
    if st.button("🔄 Generate fresh dataset", width="stretch"):
        load_new_dataset(int(n_rows))
        st.rerun()
    up = st.file_uploader("Or upload a CSV", type="csv")
    if up is not None and st.session_state.get("uploaded_name") != up.name:
        try:
            parsed, missing = prepare_uploaded(pd.read_csv(up))
            if missing:
                st.error("Missing columns: " + ", ".join(missing))
            else:
                st.session_state["df"] = parsed
                st.session_state["source"] = f"Uploaded: {up.name}"
                st.session_state["uploaded_name"] = up.name
                st.rerun()
        except Exception as e:  # noqa: BLE001
            st.error(f"Could not read file: {e}")
    st.caption(f"Source: {st.session_state.get('source', 'Synthetic')}")

raw_df = st.session_state["df"]

# Filters (apply to all analysis pages)
with st.sidebar:
    st.markdown("---")
    st.markdown("**Filters**")
    ts_valid = pd.to_datetime(raw_df["timestamp"], errors="coerce")
    fdf = raw_df.copy()
    fdf["timestamp"] = ts_valid
    if ts_valid.notna().any():
        dmin, dmax = ts_valid.min().date(), ts_valid.max().date()
        drange = st.date_input("Date range", (dmin, dmax), min_value=dmin, max_value=dmax)
        if isinstance(drange, tuple) and len(drange) == 2:
            fdf = fdf[(fdf["timestamp"].dt.date >= drange[0]) & (fdf["timestamp"].dt.date <= drange[1])]
    for col, label in [("device", "Device"), ("traffic_source", "Traffic source"), ("country", "Country")]:
        if col in fdf.columns:
            opts = sorted(raw_df[col].dropna().unique())
            sel = st.multiselect(label, opts, default=opts)
            fdf = fdf[fdf[col].isin(sel)]
    st.caption(f"{len(fdf):,} of {len(raw_df):,} visitors selected")

# ----------------------------------------------------------------------------- header
st.markdown("""<div class="app-header"><h1>Website Experimentation Analytics</h1>
<p>Analyze, compare and optimize website conversions through statistical experimentation.</p></div>""",
            unsafe_allow_html=True)

# ----------------------------------------------------------------------------- calculations
S = group_summary(fdf)
sa, sb = S["A"], S["B"]
abs_pp, rel_lift = lift_metrics(sa, sb)
T = two_proportion_test(sa["conversions"], sa["visitors"], sb["conversions"], sb["visitors"], alpha)
have_data = T.get("valid", False)

if len(fdf) == 0 or not have_data:
    st.warning("No data for the selected filters (both groups need at least one visitor).")
    st.stop()


def sig_status():
    if T["significant"]:
        return ("Significant", "pos") if T["pb"] > T["pa"] else ("Significant (B worse)", "neg")
    return "Not significant", "neu"


# ============================================================================ OVERVIEW
if page == "Overview":
    status, tone = sig_status()
    c = st.columns(4)
    with c[0]: kpi("Total Visitors", f"{len(fdf):,}", f"A: {sa['visitors']:,} · B: {sb['visitors']:,}")
    with c[1]: kpi("Total Conversions", f"{sa['conversions'] + sb['conversions']:,}",
                   f"A: {sa['conversions']:,} · B: {sb['conversions']:,}")
    with c[2]: kpi("Control Conversion Rate", f"{sa['rate']*100:.2f}%", "Version A")
    with c[3]: kpi("Treatment Conversion Rate", f"{sb['rate']*100:.2f}%", "Version B")
    c = st.columns(4)
    with c[0]: kpi("Conversion Lift", f"{rel_lift:+.1f}%", "relative change vs control",
                   "pos" if rel_lift > 0 else "neg")
    with c[1]: kpi("Absolute Difference", f"{abs_pp:+.2f} pp", "percentage points",
                   "pos" if abs_pp > 0 else "neg")
    with c[2]: kpi("Total Revenue", f"${sa['revenue'] + sb['revenue']:,.0f}",
                   f"A: ${sa['revenue']:,.0f} · B: ${sb['revenue']:,.0f}")
    with c[3]: kpi("Statistical Significance", status, f"p = {fmt_p(T['p_value'])} (α = {alpha:.0%})", tone)

    r1 = st.columns(2)
    with r1[0]:
        d = pd.DataFrame({"Group": ["Control (A)", "Treatment (B)"],
                          "Rate": [sa["rate"] * 100, sb["rate"] * 100],
                          "lo": [(sa["rate"] - T["ci_a"][0]) * 100, (sb["rate"] - T["ci_b"][0]) * 100],
                          "hi": [(T["ci_a"][1] - sa["rate"]) * 100, (T["ci_b"][1] - sb["rate"]) * 100]})
        fig = go.Figure(go.Bar(x=d["Group"], y=d["Rate"], marker_color=[GRAY, BLUE],
                               error_y=dict(type="data", symmetric=False, array=d["hi"], arrayminus=d["lo"]),
                               text=d["Rate"].round(2).astype(str) + "%", textposition="outside"))
        fig.update_layout(title="Conversion Rate Comparison (with 95% CI)", yaxis_title="Conversion rate (%)")
        st.plotly_chart(style_fig(fig), width="stretch")
    with r1[1]:
        d = pd.DataFrame({"Group": ["Control (A)", "Treatment (B)"], "Visitors": [sa["visitors"], sb["visitors"]]})
        fig = px.bar(d, x="Group", y="Visitors", color="Group", text="Visitors",
                     color_discrete_sequence=[GRAY, BLUE], title="Control vs Treatment Visitors")
        fig.update_layout(showlegend=False)
        st.plotly_chart(style_fig(fig), width="stretch")

    r2 = st.columns(2)
    with r2[0]:
        daily = fdf.assign(date=fdf["timestamp"].dt.date).groupby(["date", "group"]).agg(
            v=("user_id", "count"), c=("converted", "sum")).reset_index()
        daily["rate"] = daily["c"] / daily["v"] * 100
        fig = px.line(daily, x="date", y="rate", color="group", markers=True,
                      color_discrete_map=COLORS, title="Conversion Trend Over Time",
                      labels={"rate": "Conversion rate (%)", "date": ""})
        st.plotly_chart(style_fig(fig), width="stretch")
    with r2[1]:
        d = pd.DataFrame({"Group": ["Control (A)", "Treatment (B)"],
                          "Total revenue": [sa["revenue"], sb["revenue"]],
                          "Revenue per visitor": [sa["rpv"], sb["rpv"]]})
        fig = px.bar(d, x="Group", y="Total revenue", color="Group", text_auto=".3s",
                     color_discrete_sequence=[GRAY, BLUE], title="Revenue Comparison")
        fig.update_layout(showlegend=False, yaxis_title="Revenue ($)")
        st.plotly_chart(style_fig(fig), width="stretch")

    r3 = st.columns(2)
    with r3[0]:
        d = fdf.groupby(["device", "group"]).size().reset_index(name="visitors")
        fig = px.bar(d, x="device", y="visitors", color="group", barmode="group",
                     color_discrete_map=COLORS, title="Device Distribution", labels={"device": ""})
        st.plotly_chart(style_fig(fig), width="stretch")
    with r3[1]:
        d = fdf.groupby("traffic_source").size().reset_index(name="visitors")
        fig = px.pie(d, names="traffic_source", values="visitors", hole=0.55,
                     color_discrete_sequence=[BLUE, LIGHT_BLUE, GRAY, "#1E3A8A"],
                     title="Traffic Source Distribution")
        st.plotly_chart(style_fig(fig), width="stretch")

# ============================================================================ SETUP
elif page == "Experiment Setup":
    left, right = st.columns([3, 2])
    with left:
        st.markdown("#### Define experiment")
        with st.form("setup"):
            name = st.text_input("Experiment name", cfg["name"])
            eid = st.text_input("Experiment ID", cfg["id"])
            obj = st.text_area("Experiment objective", cfg["objective"])
            ctrl = st.text_area("Control description", cfg["control"], height=70)
            trt = st.text_area("Treatment description", cfg["treatment"], height=70)
            primary = st.selectbox("Primary metric",
                                   ["Signup Conversion Rate", "Purchase Conversion Rate", "Revenue per Visitor"],
                                   index=0 if cfg["primary"] == "Signup Conversion Rate" else 0)
            secondary = st.multiselect("Secondary metrics",
                                       ["Revenue per Visitor", "Bounce Rate", "Average Session Duration",
                                        "Pages per Session"], default=cfg["secondary"])
            c1, c2 = st.columns(2)
            start = c1.date_input("Start date", cfg["start"])
            end = c2.date_input("End date", cfg["end"])
            c3, c4, c5, c6 = st.columns(4)
            alloc = c3.slider("Traffic to A (%)", 10, 90, int(cfg["alloc_a"]))
            a_in = c4.selectbox("Significance level (%)", [1, 5, 10], index=[1, 5, 10].index(cfg["alpha"]))
            p_in = c5.selectbox("Power (%)", [70, 80, 90, 95], index=[70, 80, 90, 95].index(cfg["power"]))
            m_in = c6.number_input("MDE (% relative)", 1.0, 100.0, float(cfg["mde"]), step=1.0)
            if st.form_submit_button("Save configuration", width="stretch"):
                if end < start:
                    st.error("End date must be on or after start date.")
                else:
                    st.session_state["cfg"] = {
                        "name": name, "id": eid, "objective": obj, "control": ctrl, "treatment": trt,
                        "primary": primary, "secondary": secondary, "start": start, "end": end,
                        "alloc_a": alloc, "alpha": a_in, "power": p_in, "mde": m_in}
                    st.success("Configuration saved.")
                    st.rerun()
    with right:
        st.markdown("#### Configuration panel")
        rows = [("Experiment", cfg["name"]), ("ID", cfg["id"]), ("Objective", cfg["objective"]),
                ("Control", cfg["control"]), ("Treatment", cfg["treatment"]),
                ("Primary metric", cfg["primary"]), ("Secondary", ", ".join(cfg["secondary"]) or "-"),
                ("Dates", f"{cfg['start']} → {cfg['end']}"),
                ("Allocation", f"{cfg['alloc_a']}% A / {100 - cfg['alloc_a']}% B"),
                ("Significance level", f"{cfg['alpha']}%"), ("Power", f"{cfg['power']}%"),
                ("MDE", f"{cfg['mde']}% relative")]
        html = "".join(f'<div class="conf-row"><span>{k}</span><span>{v}</span></div>' for k, v in rows)
        st.markdown(f'<div class="card">{html}</div>', unsafe_allow_html=True)
        st.markdown('<div class="note">The configured allocation is used for the sample ratio mismatch '
                    'check. Significance level, power and MDE drive the tests and sample size checks.</div>',
                    unsafe_allow_html=True)

    st.markdown("#### Data quality validation")
    checks = validate_experiment(fdf, alpha, power, mde, cfg["alloc_a"] / 100, cfg["start"], cfg["end"])
    n_bad = sum(1 for s, _, _ in checks if s != "ok")
    if n_bad:
        st.warning(f"{n_bad} data quality issue(s) detected. Review before trusting results.")
    else:
        st.success("All validation checks passed.")
    html = ""
    for sev, title, msg in checks:
        label = {"ok": "PASS", "warn": "WARN", "fail": "FAIL"}[sev]
        html += (f'<div class="check"><span class="pill {sev}">{label}</span>'
                 f'<div><b>{title}</b><br><span style="color:#64748B">{msg}</span></div></div>')
    st.markdown(f'<div class="card">{html}</div>', unsafe_allow_html=True)

# ============================================================================ CONVERSION
elif page == "Conversion Analysis":
    c = st.columns(4)
    with c[0]: kpi("Control Rate", f"{sa['rate']*100:.2f}%", f"{sa['conversions']:,} / {sa['visitors']:,}")
    with c[1]: kpi("Treatment Rate", f"{sb['rate']*100:.2f}%", f"{sb['conversions']:,} / {sb['visitors']:,}")
    with c[2]: kpi("Absolute Difference", f"{abs_pp:+.2f} pp", "percentage points (B − A)")
    with c[3]: kpi("Relative Lift", f"{rel_lift:+.1f}%", "(B − A) / A × 100")
    st.markdown('<div class="note"><b>Percentage points vs percent:</b> going from 12% to 16% is a '
                '<b>+4 percentage point</b> absolute difference, but a <b>+33% relative lift</b>.</div>',
                unsafe_allow_html=True)
    st.write("")
    tbl = pd.DataFrame({
        "Group": ["Control (A)", "Treatment (B)"],
        "Total visitors": [sa["visitors"], sb["visitors"]],
        "Converted": [sa["conversions"], sb["conversions"]],
        "Not converted": [sa["non_converted"], sb["non_converted"]],
        "Conversion rate (%)": [sa["rate"] * 100, sb["rate"] * 100],
        "Revenue ($)": [sa["revenue"], sb["revenue"]],
        "Revenue / visitor ($)": [sa["rpv"], sb["rpv"]],
        "Bounce rate (%)": [sa["bounce_rate"] * 100, sb["bounce_rate"] * 100],
        "Avg pages": [sa["avg_pages"], sb["avg_pages"]],
        "Avg duration (s)": [sa["avg_duration"], sb["avg_duration"]],
    })
    st.dataframe(tbl.style.format({c: "{:,.2f}" for c in tbl.columns[4:]} |
                                  {c: "{:,}" for c in tbl.columns[1:4]}),
                 width="stretch", hide_index=True)
    c1, c2 = st.columns(2)
    with c1:
        d = pd.DataFrame({"Group": ["A", "A", "B", "B"], "Outcome": ["Converted", "Not converted"] * 2,
                          "Users": [sa["conversions"], sa["non_converted"], sb["conversions"], sb["non_converted"]]})
        fig = px.bar(d, x="Group", y="Users", color="Outcome", barmode="stack",
                     color_discrete_sequence=[BLUE, "#CBD5E1"], title="Converted vs Not Converted")
        st.plotly_chart(style_fig(fig), width="stretch")
    with c2:
        fig = go.Figure()
        for g, s, ci in [("A", sa, T["ci_a"]), ("B", sb, T["ci_b"])]:
            fig.add_trace(go.Scatter(x=[s["rate"] * 100], y=[g], mode="markers",
                                     marker=dict(size=12, color=COLORS[g]),
                                     error_x=dict(type="data", symmetric=False,
                                                  array=[(ci[1] - s["rate"]) * 100],
                                                  arrayminus=[(s["rate"] - ci[0]) * 100], color=COLORS[g]),
                                     name=g))
        fig.update_layout(title="Conversion Rate with 95% Confidence Intervals",
                          xaxis_title="Conversion rate (%)", showlegend=False)
        st.plotly_chart(style_fig(fig), width="stretch")
    cum = fdf.sort_values("timestamp").copy()
    cum["n"] = cum.groupby("group").cumcount() + 1
    cum["cum_rate"] = cum.groupby("group")["converted"].cumsum() / cum["n"] * 100
    step = max(1, len(cum) // 1500)
    fig = px.line(cum.iloc[::step], x="timestamp", y="cum_rate", color="group",
                  color_discrete_map=COLORS, title="Cumulative Conversion Rate Over Time",
                  labels={"cum_rate": "Cumulative rate (%)", "timestamp": ""})
    st.plotly_chart(style_fig(fig), width="stretch")
    st.caption("Cumulative rates settle over time. Repeatedly checking for significance while a test runs "
               "inflates false positives, so decide the sample size in advance.")

# ============================================================================ STATS TESTING
elif page == "Statistical Testing":
    status, tone = sig_status()
    c = st.columns(4)
    with c[0]: kpi("Z-statistic", f"{T['z']:.3f}", "two-proportion z-test")
    with c[1]: kpi("P-value", fmt_p(T["p_value"]), f"two-sided, α = {alpha:.0%}", tone)
    with c[2]: kpi("Decision", status, "H0: rates are equal", tone)
    with c[3]: kpi("Observed Power", f"{T['observed_power']*100:.1f}%", "at the observed effect")
    st.markdown("#### Hypotheses")
    st.markdown("""<div class="card">
    <b>H0:</b> the conversion rate of Treatment B equals that of Control A.<br>
    <b>H1:</b> the conversion rates differ (two-sided test).</div>""", unsafe_allow_html=True)

    cl = 1 - alpha
    ci_lo, ci_hi = T["diff_ci"]
    rl, rh = T["rel_lift_ci"]
    st.markdown("#### Test results")
    res = pd.DataFrame([
        ["Two-proportion z-test (pooled)", f"z = {T['z']:.3f}", fmt_p(T["p_value"])],
        ["Chi-square test of independence", f"χ² = {T['chi2']:.3f}", fmt_p(T["chi2_p"])],
        ["Fisher's exact test", "-", fmt_p(T["fisher_p"])],
    ], columns=["Test", "Statistic", "p-value"])
    st.dataframe(res, width="stretch", hide_index=True)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f"""<div class="card"><b>{cl:.0%} confidence intervals</b>
        <div class="conf-row"><span>Control rate</span><span>{T['ci_a'][0]*100:.2f}% – {T['ci_a'][1]*100:.2f}%</span></div>
        <div class="conf-row"><span>Treatment rate</span><span>{T['ci_b'][0]*100:.2f}% – {T['ci_b'][1]*100:.2f}%</span></div>
        <div class="conf-row"><span>Difference (B − A), pp</span><span>{ci_lo*100:+.2f} to {ci_hi*100:+.2f}</span></div>
        <div class="conf-row"><span>Relative lift</span><span>{rl:+.1f}% to {rh:+.1f}%</span></div>
        <div class="conf-row"><span>Cohen's h (effect size)</span><span>{T['cohens_h']:.3f}</span></div>
        </div>""", unsafe_allow_html=True)
    with c2:
        fig = go.Figure(go.Scatter(x=[abs_pp], y=["B − A"], mode="markers",
                                   marker=dict(size=13, color=BLUE),
                                   error_x=dict(type="data", symmetric=False,
                                                array=[ci_hi * 100 - abs_pp], arrayminus=[abs_pp - ci_lo * 100],
                                                color=BLUE)))
        fig.add_vline(x=0, line_dash="dash", line_color="#DC2626")
        fig.update_layout(title=f"Difference in conversion rate ({cl:.0%} CI)", xaxis_title="Percentage points")
        st.plotly_chart(style_fig(fig, 220), width="stretch")

    # Sampling distribution of the difference under H0
    se0 = np.sqrt(((sa["conversions"] + sb["conversions"]) / (sa["visitors"] + sb["visitors"])) *
                  (1 - (sa["conversions"] + sb["conversions"]) / (sa["visitors"] + sb["visitors"])) *
                  (1 / sa["visitors"] + 1 / sb["visitors"])) * 100
    xs = np.linspace(-4 * se0, max(4 * se0, abs(abs_pp) * 1.3), 400)
    ys = np.exp(-0.5 * (xs / se0) ** 2) / (se0 * np.sqrt(2 * np.pi))
    fig = go.Figure(go.Scatter(x=xs, y=ys, fill="tozeroy", line=dict(color=GRAY), name="Distribution under H0"))
    fig.add_vline(x=abs_pp, line_color=BLUE, line_width=3, annotation_text="Observed difference")
    fig.update_layout(title="Observed difference vs distribution expected if there were no true effect",
                      xaxis_title="Difference in rate (pp)", yaxis_visible=False, showlegend=False)
    st.plotly_chart(style_fig(fig, 300), width="stretch")

    st.markdown("#### Revenue per visitor")
    rv = bootstrap_revenue_ci(fdf, alpha)
    if rv:
        st.markdown(f"""<div class="card">Difference in revenue per visitor (B − A): <b>${rv['diff']:+.3f}</b>
        &nbsp;|&nbsp; bootstrap {cl:.0%} CI: ${rv['ci'][0]:+.3f} to ${rv['ci'][1]:+.3f}
        &nbsp;|&nbsp; Welch t-test p = {fmt_p(rv['welch_p'])}</div>""", unsafe_allow_html=True)
    st.caption("A statistically significant result is not automatically a practically important one. "
               "Compare the confidence interval with the smallest effect that matters to the business.")

# ============================================================================ SAMPLE SIZE
elif page == "Sample Size Calculator":
    st.markdown("#### Required sample size")
    c = st.columns(4)
    base_default = float(sa["rate"] * 100) if sa["rate"] > 0 else 12.0
    base = c[0].number_input("Baseline conversion (%)", 0.1, 99.0, round(base_default, 2), step=0.5)
    mtype = c[1].selectbox("MDE type", ["Relative (%)", "Absolute (pp)"])
    mval = c[2].number_input("Minimum detectable effect", 0.1, 100.0,
                             float(cfg["mde"]) if mtype.startswith("Rel") else 2.0, step=0.5)
    split = c[3].slider("Traffic to A (%)", 10, 90, int(cfg["alloc_a"]))
    c = st.columns(2)
    a_pct = c[0].selectbox("Significance level (%)", [1, 5, 10], index=[1, 5, 10].index(cfg["alpha"]))
    pw = c[1].selectbox("Power (%)", [70, 80, 90, 95], index=[70, 80, 90, 95].index(cfg["power"]))
    daily = max(1, len(fdf) / max(1, (fdf["timestamp"].max() - fdf["timestamp"].min()).days + 1))
    req = required_sample_size(base / 100, mval / 100, a_pct / 100, pw / 100,
                               "relative" if mtype.startswith("Rel") else "absolute", 1 - split / 100)
    if not req:
        st.error("Invalid inputs: the target conversion rate must be between 0% and 100% and differ from baseline.")
    else:
        total = req["n_control"] + req["n_treatment"]
        c = st.columns(4)
        with c[0]: kpi("Control sample", f"{req['n_control']:,}", "visitors needed")
        with c[1]: kpi("Treatment sample", f"{req['n_treatment']:,}", "visitors needed")
        with c[2]: kpi("Total sample", f"{total:,}", f"target rate {req['target_rate']*100:.2f}%")
        with c[3]: kpi("Estimated duration", f"{np.ceil(total / daily):.0f} days",
                       f"at ~{daily:,.0f} visitors/day in current data")
        # Curve: sample size vs MDE
        mdes = np.linspace(0.05, 0.5, 30)
        ns = []
        for m in mdes:
            r = required_sample_size(base / 100, m, a_pct / 100, pw / 100, "relative", 1 - split / 100)
            ns.append(r["n_control"] + r["n_treatment"] if r else np.nan)
        fig = px.line(x=mdes * 100, y=ns, markers=True, title="Total sample size vs relative MDE",
                      labels={"x": "Relative MDE (%)", "y": "Total visitors"})
        fig.update_traces(line_color=BLUE)
        st.plotly_chart(style_fig(fig), width="stretch")
        cur_a, cur_b = sa["visitors"], sb["visitors"]
        ok = cur_a >= req["n_control"] and cur_b >= req["n_treatment"]
        st.markdown(f'<div class="note">Current data: A = {cur_a:,}, B = {cur_b:,}. '
                    + ("This meets the requirement." if ok else "This is below the requirement.") + "</div>",
                    unsafe_allow_html=True)

# ============================================================================ SEGMENTS
elif page == "Segment Analysis":
    seg_col = st.selectbox("Segment by", ["device", "traffic_source", "country"],
                           format_func=lambda x: x.replace("_", " ").title())
    seg = segment_table(fdf, seg_col, alpha)
    if seg.empty:
        st.info("Not enough data in segments.")
    else:
        d = seg.melt(id_vars=seg_col, value_vars=["Rate A (%)", "Rate B (%)"], var_name="Group", value_name="Rate")
        d["Group"] = d["Group"].map({"Rate A (%)": "A", "Rate B (%)": "B"})
        c1, c2 = st.columns(2)
        with c1:
            fig = px.bar(d, x=seg_col, y="Rate", color="Group", barmode="group",
                         color_discrete_map=COLORS, title="Conversion rate by segment",
                         labels={"Rate": "Conversion rate (%)", seg_col: ""})
            st.plotly_chart(style_fig(fig), width="stretch")
        with c2:
            fig = go.Figure(go.Bar(x=seg[seg_col], y=seg["Lift (%)"], marker_color=BLUE,
                                   text=seg["Lift (%)"].round(1).astype(str) + "%", textposition="outside"))
            fig.update_layout(title="Relative lift by segment", yaxis_title="Lift (%)")
            st.plotly_chart(style_fig(fig), width="stretch")
        st.dataframe(seg.style.format({"Rate A (%)": "{:.2f}", "Rate B (%)": "{:.2f}", "Diff (pp)": "{:+.2f}",
                                       "Lift (%)": "{:+.1f}", "p-value": "{:.4f}", "CI low (pp)": "{:+.2f}",
                                       "CI high (pp)": "{:+.2f}", "p-value (Bonferroni)": "{:.4f}"}),
                     width="stretch", hide_index=True)
        st.markdown('<div class="note">Segment results are exploratory. Testing several segments raises the '
                    'chance of false positives, so Bonferroni-adjusted p-values are shown. Small segments '
                    'have wide intervals.</div>', unsafe_allow_html=True)

# ============================================================================ DATA EXPLORER
elif page == "Data Explorer":
    c = st.columns(3)
    with c[0]: kpi("Rows (filtered)", f"{len(fdf):,}", f"of {len(raw_df):,} total")
    with c[1]: kpi("Columns", f"{fdf.shape[1]}", "")
    with c[2]: kpi("Unique users", f"{fdf['user_id'].nunique():,}", "")
    tab1, tab2, tab3 = st.tabs(["Data", "Summary statistics", "Distributions"])
    with tab1:
        q = st.text_input("Search user ID")
        view = fdf[fdf["user_id"].astype(str).str.contains(q, case=False)] if q else fdf
        st.dataframe(view.head(5000), width="stretch", hide_index=True)
        if len(view) > 5000:
            st.caption("Showing the first 5,000 rows. Use Export Report for the full filtered file.")
    with tab2:
        st.dataframe(fdf.describe(include="all").T, width="stretch")
    with tab3:
        col = st.selectbox("Column", ["page_views", "session_duration", "revenue", "converted", "bounce"])
        data = fdf[fdf["revenue"] > 0] if col == "revenue" else fdf
        fig = px.histogram(data, x=col, color="group", barmode="overlay", opacity=0.7,
                           color_discrete_map=COLORS, nbins=40, title=f"Distribution of {col}")
        st.plotly_chart(style_fig(fig), width="stretch")

# ============================================================================ CONCLUSION
elif page == "Experiment Conclusion":
    checks = validate_experiment(fdf, alpha, power, mde, cfg["alloc_a"] / 100, cfg["start"], cfg["end"])
    fails = [m for s, t, m in checks if s == "fail"]
    warns = [(t, m) for s, t, m in checks if s == "warn"]
    ci_lo, ci_hi = T["diff_ci"]
    min_effect_pp = sa["rate"] * mde * 100

    if fails:
        verdict, cls = "Do not trust this result", "fail"
        why = "Critical data quality problems were found: " + " ".join(fails)
    elif T["significant"] and abs_pp > 0:
        if ci_lo * 100 >= min_effect_pp:
            verdict, cls = "Ship Treatment B", "ok"
            why = "B beats A with statistical significance, and even the lower bound of the interval exceeds the minimum effect you care about."
        else:
            verdict, cls = "Likely ship, with caution", "warn"
            why = ("B is significantly better than A, but the interval is wide enough that the true effect could be "
                   "smaller than your minimum detectable effect.")
    elif T["significant"] and abs_pp < 0:
        verdict, cls = "Keep Control A", "fail"
        why = "Treatment B performs significantly worse than the control."
    else:
        verdict, cls = "Inconclusive", "warn"
        why = ("No statistically significant difference was detected. This does not prove the versions are equal; "
               "the test may be underpowered, or the true effect may be small.")
    st.markdown(f"""<div class="card"><span class="pill {cls}">{verdict}</span>
    <h3 style="margin-top:12px">{cfg['name']}</h3><p>{why}</p></div>""", unsafe_allow_html=True)

    st.markdown("#### Key findings")
    st.markdown(f"""<div class="card">
    <div class="conf-row"><span>Control conversion</span><span>{sa['rate']*100:.2f}% ({sa['conversions']:,}/{sa['visitors']:,})</span></div>
    <div class="conf-row"><span>Treatment conversion</span><span>{sb['rate']*100:.2f}% ({sb['conversions']:,}/{sb['visitors']:,})</span></div>
    <div class="conf-row"><span>Absolute difference</span><span>{abs_pp:+.2f} percentage points</span></div>
    <div class="conf-row"><span>Relative lift</span><span>{rel_lift:+.1f}%</span></div>
    <div class="conf-row"><span>{1-alpha:.0%} CI for difference</span><span>{ci_lo*100:+.2f} to {ci_hi*100:+.2f} pp</span></div>
    <div class="conf-row"><span>P-value</span><span>{fmt_p(T['p_value'])}</span></div>
    <div class="conf-row"><span>Minimum effect of interest</span><span>{min_effect_pp:.2f} pp ({cfg['mde']}% relative)</span></div>
    <div class="conf-row"><span>Revenue per visitor (A / B)</span><span>${sa['rpv']:.2f} / ${sb['rpv']:.2f}</span></div>
    </div>""", unsafe_allow_html=True)
    if warns:
        st.markdown("#### Caveats")
        for t, m in warns:
            st.warning(f"**{t}:** {m}")
    st.markdown("#### Recommended next steps")
    st.markdown("- Confirm the data quality checks on the Experiment Setup page.\n"
                "- Check segments for consistent direction (exploratory only).\n"
                "- Monitor the metric after rollout to confirm the lift holds.\n"
                "- Document the decision and learnings for future experiments.")

# ============================================================================ EXPORT
elif page == "Export Report":
    status, _ = sig_status()
    checks = validate_experiment(fdf, alpha, power, mde, cfg["alloc_a"] / 100, cfg["start"], cfg["end"])
    ci_lo, ci_hi = T["diff_ci"]
    summary = pd.DataFrame([
        ["Experiment", cfg["name"]], ["Experiment ID", cfg["id"]],
        ["Visitors A", sa["visitors"]], ["Visitors B", sb["visitors"]],
        ["Conversions A", sa["conversions"]], ["Conversions B", sb["conversions"]],
        ["Conversion rate A (%)", round(sa["rate"] * 100, 4)], ["Conversion rate B (%)", round(sb["rate"] * 100, 4)],
        ["Absolute difference (pp)", round(abs_pp, 4)], ["Relative lift (%)", round(rel_lift, 4)],
        ["Z statistic", round(T["z"], 4)], ["P-value", T["p_value"]],
        ["Significance level", alpha], [f"CI low (pp)", round(ci_lo * 100, 4)], ["CI high (pp)", round(ci_hi * 100, 4)],
        ["Significant", T["significant"]], ["Revenue A", round(sa["revenue"], 2)], ["Revenue B", round(sb["revenue"], 2)],
    ], columns=["Metric", "Value"]).astype({"Value": str})

    lines = [f"WEBSITE A/B TEST REPORT: {cfg['name']} ({cfg['id']})",
             f"Generated: {dt.datetime.now():%Y-%m-%d %H:%M}", "",
             f"Objective: {cfg['objective']}", f"Control: {cfg['control']}", f"Treatment: {cfg['treatment']}",
             f"Primary metric: {cfg['primary']}", "",
             f"Visitors: A={sa['visitors']:,}, B={sb['visitors']:,}",
             f"Conversion rate: A={sa['rate']*100:.2f}%, B={sb['rate']*100:.2f}%",
             f"Absolute difference: {abs_pp:+.2f} pp | Relative lift: {rel_lift:+.1f}%",
             f"{1-alpha:.0%} CI for difference: {ci_lo*100:+.2f} to {ci_hi*100:+.2f} pp",
             f"Z = {T['z']:.3f}, p = {fmt_p(T['p_value'])} -> {status}", "", "Data quality checks:"]
    lines += [f"  [{s.upper()}] {t}: {m}" for s, t, m in checks]
    report_txt = "\n".join(lines)

    st.markdown("#### Download")
    c = st.columns(3)
    c[0].download_button("⬇ Summary (CSV)", summary.to_csv(index=False).encode(), "ab_test_summary.csv",
                         "text/csv", width="stretch")
    c[1].download_button("⬇ Filtered data (CSV)", fdf.to_csv(index=False).encode(), "ab_test_data.csv",
                         "text/csv", width="stretch")
    c[2].download_button("⬇ Full report (TXT)", report_txt.encode(), "ab_test_report.txt",
                         "text/plain", width="stretch")
    st.markdown("#### Report preview")
    st.code(report_txt, language=None)
    st.dataframe(summary, width="stretch", hide_index=True)
