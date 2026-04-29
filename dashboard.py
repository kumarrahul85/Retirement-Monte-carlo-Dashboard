import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

st.set_page_config(page_title="Investment Dashboard", layout="wide", page_icon="📈")
st.title("Investment Portfolio Dashboard")


# ── HELPERS ───────────────────────────────────────────────────────────────────
def fmt(val):
    if abs(val) >= 1e7:
        return f"Rs {val / 1e7:.2f} Cr"
    elif abs(val) >= 1e5:
        return f"Rs {val / 1e5:.2f} L"
    return f"Rs {val:,.0f}"


def colored_metric(col, label, value_str, color):
    col.markdown(
        f"""
        <div style="background:#f0f2f6;border-radius:8px;padding:14px;text-align:center;margin:4px 0">
            <div style="font-size:13px;color:#555;margin-bottom:6px">{label}</div>
            <div style="font-size:20px;font-weight:700;color:{color}">{value_str}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ── SETTINGS (TOP) ────────────────────────────────────────────────────────────
with st.expander("⚙️  Settings", expanded=True):
    c1, c2, c3, c4, c5 = st.columns(5)

    with c1:
        st.markdown("**Investment & Retirement**")
        lumpsum = st.number_input("Lump Sum (Rs)", min_value=0, value=500000, step=10000, format="%d")
        st.caption(fmt(lumpsum))

        yearly_sip = st.number_input("Yearly SIP (Rs)", min_value=0, value=120000, step=5000, format="%d")
        st.caption(fmt(yearly_sip))

        sip_stepup = st.slider("SIP Step-up (%/yr)", min_value=0.0, max_value=20.0, value=5.0, step=0.5,
                               help="SIP increases by this % each year during accumulation")

        years           = st.slider("Total Horizon (Years)", min_value=1, max_value=60, value=30)
        retirement_year = st.slider("Retire at Year", min_value=0, max_value=years, value=min(20, years))

        annual_spend_today = st.number_input(
            "Annual Expense Today (Rs)",
            min_value=0, value=600000, step=10000, format="%d",
            help="Your spending in today's money. We'll inflate it to retirement year automatically."
        )
        st.caption(fmt(annual_spend_today))

    with c2:
        st.markdown("**Asset Allocation**")
        equity_pct = st.slider("Equity (%)", 0, 100, 60)
        debt_pct   = st.slider("Debt (%)",   0, 100 - equity_pct, min(30, 100 - equity_pct))
        gold_pct   = 100 - equity_pct - debt_pct
        st.info(f"Gold: **{gold_pct}%** (auto)")

    with c3:
        st.markdown("**Expected Returns (%/yr)**")
        equity_return = st.slider("Equity",  1.0, 30.0, 12.0, 0.5)
        debt_return   = st.slider("Debt",    1.0, 20.0,  7.0, 0.5)
        gold_return   = st.slider("Gold",    1.0, 20.0,  8.0, 0.5)

    with c4:
        st.markdown("**Volatility / Risk (%)**")
        st.caption("Higher = wider MC spread")
        equity_vol = st.slider("Equity vol",  5.0, 40.0, 18.0, 1.0)
        debt_vol   = st.slider("Debt vol",    1.0, 15.0,  4.0, 0.5)
        gold_vol   = st.slider("Gold vol",    5.0, 30.0, 15.0, 1.0)

    with c5:
        st.markdown("**Macro & Simulation**")
        inflation       = st.slider("Inflation (%/yr)", 1.0, 15.0, 6.0, 0.5)
        num_simulations = st.select_slider(
            "MC Simulations",
            options=[100, 500, 1000, 2000, 5000],
            value=1000
        )

# Inflate today's expense to Year-1 of retirement
annual_spend = annual_spend_today * ((1 + inflation / 100) ** retirement_year)
st.caption(
    f"Today's expense {fmt(annual_spend_today)} inflated at {inflation:.1f}%/yr "
    f"over {retirement_year} years → **Year-1 retirement spend: {fmt(annual_spend)}**"
)

# ── CORE CALCULATIONS ─────────────────────────────────────────────────────────
weights        = np.array([equity_pct, debt_pct, gold_pct]) / 100.0
exp_returns    = np.array([equity_return, debt_return, gold_return]) / 100.0
vols           = np.array([equity_vol, debt_vol, gold_vol]) / 100.0
blended_return = float(np.dot(weights, exp_returns))
real_return    = blended_return - inflation / 100.0
withdrawal_yrs = years - retirement_year
infl_r         = inflation / 100.0

sip_stepup_r = sip_stepup / 100.0
if sip_stepup_r == 0 or retirement_year == 0:
    total_sip_invested = yearly_sip * retirement_year
else:
    total_sip_invested = yearly_sip * ((1 + sip_stepup_r) ** retirement_year - 1) / sip_stepup_r
total_invested = lumpsum + total_sip_invested

# Log-normal parameters (used by both MC and SWR)
eq_mu   = np.log(1 + equity_return / 100) - 0.5 * (equity_vol / 100) ** 2
de_mu   = np.log(1 + debt_return   / 100) - 0.5 * (debt_vol   / 100) ** 2
gold_mu = np.log(1 + gold_return   / 100) - 0.5 * (gold_vol   / 100) ** 2


def grow_retire(start, sip, stepup_r, annual_r, n, ret_yr, spend_yr1, infl):
    """Two-phase portfolio: accumulate with step-up SIP, then draw down with inflation-adjusted spend."""
    v = np.zeros(n + 1)
    v[0] = float(start)
    for y in range(1, n + 1):
        if y <= ret_yr:
            current_sip = sip * ((1 + stepup_r) ** (y - 1))
            v[y] = v[y - 1] * (1 + annual_r) + current_sip
        else:
            spend = spend_yr1 * ((1 + infl) ** (y - ret_yr - 1))
            v[y] = max(0.0, v[y - 1] * (1 + annual_r) - spend)
    return v


nominal_values = grow_retire(lumpsum, yearly_sip, sip_stepup_r, blended_return, years,
                              retirement_year, annual_spend, infl_r)
real_values    = grow_retire(lumpsum, yearly_sip, sip_stepup_r, real_return, years,
                              retirement_year, annual_spend, 0.0)
year_axis      = list(range(years + 1))

corpus_at_retirement = nominal_values[retirement_year]

# ── SUMMARY METRICS ───────────────────────────────────────────────────────────
st.subheader("Portfolio Summary")
s1, s2, s3, s4, s5, s6 = st.columns(6)
s1.metric("Total Invested",        fmt(total_invested))
s2.metric("Corpus at Retirement",  fmt(corpus_at_retirement))
s3.metric("Blended Return",        f"{blended_return * 100:.1f}%")
s4.metric("Real Return",           f"{real_return * 100:.1f}%")
s5.metric("Inflation",             f"{inflation:.1f}%")
s6.metric("Yr-1 Retirement Spend", fmt(annual_spend))

# ── REQUIRED SIP CALCULATOR ───────────────────────────────────────────────────
with st.expander("🧮  Required SIP Calculator — find the SIP needed to hit a target corpus"):
    rq1, rq2, rq3 = st.columns([2, 1, 2])

    with rq1:
        target_corpus = st.number_input(
            "Target Corpus at Retirement (Rs)",
            min_value=0, value=int(round(corpus_at_retirement / 1e5) * 1e5),
            step=500000, format="%d", key="req_target"
        )
        st.caption(fmt(target_corpus))
        req_stepup = st.slider(
            "Step-up % for this calc", 0.0, 20.0, sip_stepup, 0.5, key="req_stepup",
            help="Uses your main settings for lump sum, years, and blended return"
        )

    # Closed-form: FV_factor = ((1+g)^n - (1+r)^n) / (g-r) when g≠r, else n*(1+r)^(n-1)
    r = blended_return
    g = req_stepup / 100.0
    n = retirement_year
    fv_lumpsum = lumpsum * (1 + r) ** n if n > 0 else float(lumpsum)
    shortfall  = max(0.0, target_corpus - fv_lumpsum)

    if n <= 0:
        req_sip, fv_factor = 0.0, 0.0
    elif abs(g - r) < 1e-9:
        fv_factor = float(n * (1 + r) ** (n - 1))
        req_sip   = shortfall / fv_factor if fv_factor > 0 else 0.0
    else:
        fv_factor = ((1 + g) ** n - (1 + r) ** n) / (g - r)
        req_sip   = shortfall / fv_factor if fv_factor > 0 else 0.0

    final_req_sip = req_sip * (1 + g) ** max(n - 1, 0)

    with rq2:
        st.markdown("&nbsp;")  # spacer

    with rq3:
        st.markdown("**Results**")
        ra, rb = st.columns(2)
        ra.metric("Required Year-1 SIP", fmt(req_sip))
        rb.metric(f"Required Year-{n} SIP", fmt(final_req_sip))
        rc, rd = st.columns(2)
        rc.metric("Lump Sum grows to",    fmt(fv_lumpsum))
        rd.metric("SIP must cover",        fmt(shortfall))

        if req_sip > 0 and yearly_sip > 0:
            diff = req_sip - yearly_sip
            if diff > 50:
                st.warning(f"Increase your SIP by **{fmt(diff)}/yr** (current: {fmt(yearly_sip)}/yr)")
            elif diff < -50:
                st.success(f"Your SIP already exceeds target by **{fmt(-diff)}/yr** — you're ahead!")
            else:
                st.success("Your current SIP is right on target.")

# ── SWR CALCULATOR ────────────────────────────────────────────────────────────
with st.expander("💰  Safe Withdrawal Rate (SWR) Calculator — max spend your corpus can sustain"):
    sw1, sw2 = st.columns([1, 2])
    with sw1:
        swr_corpus = st.number_input(
            "Corpus at Retirement (Rs)",
            min_value=0, value=int(round(corpus_at_retirement / 1e5) * 1e5),
            step=500000, format="%d", key="swr_corpus"
        )
        st.caption(fmt(swr_corpus))
        swr_target_pct = st.slider(
            "Target success rate (%)", 70, 99, 90, 1, key="swr_target",
            help="SWR will be the max spend where at least this % of simulations survive"
        )
        swr_sims = st.select_slider("Simulations", options=[500, 1000, 2000], value=1000, key="swr_sims")

    with sw2:
        if st.button("▶️  Find Safe Withdrawal Rate", type="primary"):
            with st.spinner("Running binary search across scenarios..."):

                def find_swr(corpus, wdrl_yrs, w, e_mu, d_mu, g_mu,
                             e_vol, d_vol, g_vol, inf_r, n_s, tgt):
                    if wdrl_yrs <= 0 or corpus <= 0:
                        return 0.0
                    rng2 = np.random.default_rng(42)
                    eq_r_all   = np.exp(rng2.normal(e_mu, e_vol, (wdrl_yrs, n_s))) - 1
                    de_r_all   = np.exp(rng2.normal(d_mu, d_vol, (wdrl_yrs, n_s))) - 1
                    go_r_all   = np.exp(rng2.normal(g_mu, g_vol, (wdrl_yrs, n_s))) - 1
                    blend_all  = w[0]*eq_r_all + w[1]*de_r_all + w[2]*go_r_all

                    def success(spend_yr1):
                        p = np.full(n_s, float(corpus))
                        ruined = np.zeros(n_s, dtype=bool)
                        for yi in range(wdrl_yrs):
                            p = p * (1 + blend_all[yi]) - spend_yr1 * (1 + inf_r) ** yi
                            p = np.maximum(p, 0.0)
                            ruined |= (p <= 0)
                        return float(np.mean(~ruined))

                    lo2, hi2 = 0.0, float(corpus) * 0.25
                    for _ in range(30):
                        mid = (lo2 + hi2) / 2
                        if success(mid) >= tgt:
                            lo2 = mid
                        else:
                            hi2 = mid
                    return lo2

                swr_spend_retirement = find_swr(
                    swr_corpus, withdrawal_yrs, weights,
                    eq_mu, de_mu, gold_mu,
                    equity_vol / 100, debt_vol / 100, gold_vol / 100,
                    infl_r, swr_sims, swr_target_pct / 100
                )

                # Convert back to today's money
                swr_spend_today   = swr_spend_retirement / ((1 + infl_r) ** retirement_year) if retirement_year > 0 else swr_spend_retirement
                swr_monthly_today = swr_spend_today / 12
                swr_rate_pct      = (swr_spend_retirement / swr_corpus * 100) if swr_corpus > 0 else 0

                v1, v2, v3, v4 = st.columns(4)
                v1.metric("Max Annual Spend (Today's Rs)", fmt(swr_spend_today))
                v2.metric("Max Monthly (Today's Rs)",      fmt(swr_monthly_today))
                v3.metric("Year-1 Retirement Spend",       fmt(swr_spend_retirement))
                v4.metric("SWR Rate",                      f"{swr_rate_pct:.2f}%")

                if annual_spend_today > 0 and swr_spend_today > 0:
                    ratio = swr_spend_today / annual_spend_today
                    if ratio >= 1.0:
                        st.success(
                            f"Your corpus can sustain **{ratio:.1f}x** your planned expense of {fmt(annual_spend_today)}/yr "
                            f"with {swr_target_pct}% confidence."
                        )
                    else:
                        st.warning(
                            f"Your corpus can only sustain **{ratio:.0%}** of your planned expense of {fmt(annual_spend_today)}/yr. "
                            f"Consider a larger corpus or lower spending."
                        )

# ── TRAJECTORY CHART ──────────────────────────────────────────────────────────
st.subheader("Portfolio Trajectory — Accumulation → Withdrawal")
fig_growth = go.Figure()
fig_growth.add_trace(go.Scatter(
    x=year_axis, y=nominal_values.tolist(),
    name="Nominal Value", line=dict(color="#2196F3", width=2.5)
))
fig_growth.add_trace(go.Scatter(
    x=year_axis, y=real_values.tolist(),
    name="Real Value (inflation-adjusted)",
    line=dict(color="#4CAF50", width=2.5, dash="dash")
))
fig_growth.add_vline(
    x=retirement_year, line_dash="dash", line_color="#FF9800", line_width=2,
    annotation_text=f"  Retire (Yr {retirement_year})", annotation_position="top right"
)
fig_growth.update_layout(
    xaxis_title="Year", yaxis_title="Portfolio Value (Rs)",
    hovermode="x unified",
    legend=dict(orientation="h", yanchor="bottom", y=1.02),
    height=450
)
st.plotly_chart(fig_growth, use_container_width=True)

# ── ASSET ALLOCATION ──────────────────────────────────────────────────────────
col_pie, col_table = st.columns(2)
with col_pie:
    st.subheader("Asset Allocation")
    pie_fig = px.pie(
        values=[equity_pct, debt_pct, gold_pct],
        names=["Equity", "Debt", "Gold"],
        color_discrete_map={"Equity": "#2196F3", "Debt": "#4CAF50", "Gold": "#FFD700"},
        hole=0.35
    )
    pie_fig.update_traces(textposition="inside", textinfo="percent+label")
    st.plotly_chart(pie_fig, use_container_width=True)

with col_table:
    st.subheader("Asset Details")
    df = pd.DataFrame({
        "Asset":               ["Equity", "Debt", "Gold"],
        "Allocation (%)":      [equity_pct, debt_pct, gold_pct],
        "Expected Return (%)": [equity_return, debt_return, gold_return],
        "Volatility (%)":      [equity_vol, debt_vol, gold_vol],
    })
    st.dataframe(df, use_container_width=True, hide_index=True)

# ── MONTE CARLO ───────────────────────────────────────────────────────────────
st.subheader("Monte Carlo Simulation")
st.markdown(
    f"Each simulation builds the corpus over **{retirement_year} accumulation years** "
    f"(SIP starting at {fmt(yearly_sip)}/yr, stepping up {sip_stepup:.1f}%/yr), then draws "
    f"**{fmt(annual_spend)}/yr** (growing at **{inflation:.1f}%/yr**) over **{withdrawal_yrs} retirement years**. "
    f"Success = portfolio never hits zero."
)

if st.button("▶️  Run Monte Carlo Simulation", type="primary"):
    with st.spinner(f"Running {num_simulations:,} simulations..."):
        rng         = np.random.default_rng()
        simulations = np.zeros((num_simulations, years + 1))
        simulations[:, 0] = float(lumpsum)

        for y in range(1, years + 1):
            eq_r = np.exp(rng.normal(eq_mu, equity_vol / 100, num_simulations)) - 1
            de_r = np.exp(rng.normal(de_mu, debt_vol   / 100, num_simulations)) - 1
            go_r = np.exp(rng.normal(gold_mu, gold_vol / 100, num_simulations)) - 1
            blended_r = weights[0]*eq_r + weights[1]*de_r + weights[2]*go_r

            if y <= retirement_year:
                current_sip = yearly_sip * ((1 + sip_stepup_r) ** (y - 1))
                simulations[:, y] = simulations[:, y - 1] * (1 + blended_r) + current_sip
            else:
                spend             = annual_spend * ((1 + infl_r) ** (y - retirement_year - 1))
                simulations[:, y] = simulations[:, y - 1] * (1 + blended_r) - spend
                simulations[:, y] = np.maximum(simulations[:, y], 0.0)

        # ── SUCCESS RATE ──────────────────────────────────────────────────────
        if withdrawal_yrs > 0 and annual_spend > 0:
            withdrawal_phase = simulations[:, retirement_year + 1:]
            ruined           = np.any(withdrawal_phase <= 0, axis=1)
            success_rate     = float(np.mean(~ruined) * 100)
            n_ruined         = int(np.sum(ruined))
        else:
            ruined       = np.zeros(num_simulations, dtype=bool)
            success_rate = 100.0
            n_ruined     = 0

        # ── MC CHART ──────────────────────────────────────────────────────────
        p10 = np.percentile(simulations, 10, axis=0).tolist()
        p25 = np.percentile(simulations, 25, axis=0).tolist()
        p50 = np.percentile(simulations, 50, axis=0).tolist()
        p75 = np.percentile(simulations, 75, axis=0).tolist()
        p90 = np.percentile(simulations, 90, axis=0).tolist()

        fig_mc = go.Figure()
        fig_mc.add_trace(go.Scatter(
            x=year_axis + year_axis[::-1], y=p50 + p10[::-1],
            fill="toself", fillcolor="rgba(244,67,54,0.12)",
            line=dict(color="rgba(0,0,0,0)"),
            name="10th–50th (bad outcomes)", showlegend=True
        ))
        fig_mc.add_trace(go.Scatter(
            x=year_axis + year_axis[::-1], y=p90 + p50[::-1],
            fill="toself", fillcolor="rgba(76,175,80,0.12)",
            line=dict(color="rgba(0,0,0,0)"),
            name="50th–90th (good outcomes)", showlegend=True
        ))
        fig_mc.add_trace(go.Scatter(x=year_axis, y=p10, line=dict(color="#EF5350", width=1.5, dash="dash"), name="10th %ile"))
        fig_mc.add_trace(go.Scatter(x=year_axis, y=p25, line=dict(color="#FF8A65", width=1.5, dash="dash"), name="25th %ile"))
        fig_mc.add_trace(go.Scatter(x=year_axis, y=p50, line=dict(color="#1565C0", width=3),               name="Median"))
        fig_mc.add_trace(go.Scatter(x=year_axis, y=p75, line=dict(color="#66BB6A", width=1.5),             name="75th %ile"))
        fig_mc.add_trace(go.Scatter(x=year_axis, y=p90, line=dict(color="#2E7D32", width=1.5),             name="90th %ile"))
        fig_mc.add_vline(
            x=retirement_year, line_dash="dash", line_color="#FF9800", line_width=2,
            annotation_text=f"  Retire (Yr {retirement_year})", annotation_position="top right"
        )
        fig_mc.update_layout(
            title=f"Monte Carlo — {num_simulations:,} simulations  |  Retire Yr {retirement_year}  |  Spend {fmt(annual_spend)}/yr",
            xaxis_title="Year", yaxis_title="Portfolio Value (Rs)",
            hovermode="x unified", height=540
        )
        st.plotly_chart(fig_mc, use_container_width=True)

        # ── RETIREMENT SUCCESS VERDICT ────────────────────────────────────────
        st.subheader("Retirement Verdict")
        if success_rate >= 90:
            v_color, v_bg, v_icon, v_text = "#1B5E20", "#E8F5E9", "✅", "Plan looks solid"
        elif success_rate >= 70:
            v_color, v_bg, v_icon, v_text = "#E65100", "#FFF3E0", "⚠️", "Moderate risk — consider adjustments"
        else:
            v_color, v_bg, v_icon, v_text = "#B71C1C", "#FFEBEE", "❌", "High risk of running out of money"

        st.markdown(
            f"""
            <div style="background:{v_bg};border-radius:10px;padding:24px;text-align:center;margin-bottom:16px">
                <div style="font-size:15px;color:#666;margin-bottom:8px">Retirement Success Rate</div>
                <div style="font-size:56px;font-weight:800;color:{v_color};line-height:1.1">{success_rate:.1f}%</div>
                <div style="font-size:18px;color:{v_color};margin-top:10px">{v_icon}&nbsp;{v_text}</div>
                <div style="font-size:13px;color:#888;margin-top:8px">
                    {num_simulations - n_ruined:,} of {num_simulations:,} simulations
                    sustained spending for all {withdrawal_yrs} retirement years
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # ── FINAL VALUE BREAKDOWN ─────────────────────────────────────────────
        final_vals = simulations[:, -1]
        st.markdown(f"**Remaining corpus at Year {years} across simulations:**")
        m1, m2, m3, m4, m5 = st.columns(5)
        colored_metric(m1, "Pessimistic (10th)",  fmt(np.percentile(final_vals, 10)), "#C62828")
        colored_metric(m2, "Conservative (25th)", fmt(np.percentile(final_vals, 25)), "#E64A19")
        colored_metric(m3, "Median (50th)",        fmt(np.percentile(final_vals, 50)), "#1565C0")
        colored_metric(m4, "Optimistic (75th)",    fmt(np.percentile(final_vals, 75)), "#2E7D32")
        colored_metric(m5, "Best Case (90th)",     fmt(np.percentile(final_vals, 90)), "#1B5E20")

        final_spend = annual_spend * ((1 + infl_r) ** (withdrawal_yrs - 1))
        st.caption(
            f"Today's expense: {fmt(annual_spend_today)}  →  "
            f"Year-1 retirement spend: {fmt(annual_spend)}  →  "
            f"Year-{years} spend (inflation-adjusted): {fmt(final_spend)}"
        )

        # ── YEAR-BY-YEAR TABLE ────────────────────────────────────────────────
        with st.expander("📋  Year-by-Year Portfolio Table"):
            df_display = pd.DataFrame({
                "Year":          year_axis,
                "Deterministic": [fmt(v) for v in nominal_values.tolist()],
                "10th %ile":     [fmt(v) for v in p10],
                "25th %ile":     [fmt(v) for v in p25],
                "Median":        [fmt(v) for v in p50],
                "75th %ile":     [fmt(v) for v in p75],
                "90th %ile":     [fmt(v) for v in p90],
            })
            st.dataframe(df_display, use_container_width=True, hide_index=True, height=400)

            csv_raw = pd.DataFrame({
                "Year":          year_axis,
                "Deterministic": nominal_values.tolist(),
                "P10":  p10, "P25": p25, "P50": p50, "P75": p75, "P90": p90,
            })
            st.download_button(
                "⬇️  Download as CSV", csv_raw.to_csv(index=False),
                file_name="portfolio_projection.csv", mime="text/csv"
            )
