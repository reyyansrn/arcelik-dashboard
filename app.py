# app.py
# Dashboard'un kendisi. Çalıştırmak için terminale:  streamlit run app.py

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Türkiye Campaign & Instalment Optimiser", layout="wide")

# Kategori renkleri (her kategori hep aynı renkte kalsın)
COLORS = {
    "Refrigerator": "#2a78d6", "Washing machine": "#eb6834", "Dishwasher": "#1baf7a",
    "Oven": "#eda100", "Air conditioner": "#e87ba4", "TV": "#008300",
}


# ---------------------------------------------------------------
# 1) Veriyi oku
# ---------------------------------------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("kampanyalar.csv")
    df["uplift_pct"] = (df["units"] / df["baseline_units"] - 1) * 100
    df["margin_pct"] = df["gross_margin"] / df["revenue"] * 100
    return df


df = load_data()

# ---------------------------------------------------------------
# 2) Kenar çubuğu: filtreler ve uyarı eşikleri
# ---------------------------------------------------------------
st.sidebar.header("Filters")
months = sorted(df["month"].unique())
start_m, end_m = st.sidebar.select_slider("Period", options=months, value=(months[0], months[-1]))
brands = st.sidebar.multiselect("Brand", sorted(df["brand"].unique()), default=sorted(df["brand"].unique()))
cats = st.sidebar.multiselect("Category", sorted(df["category"].unique()), default=sorted(df["category"].unique()))
chans = st.sidebar.multiselect("Channel", sorted(df["channel"].unique()), default=sorted(df["channel"].unique()))
mechs = st.sidebar.multiselect("Mechanic", sorted(df["mechanic"].unique()), default=sorted(df["mechanic"].unique()))
insts = st.sidebar.multiselect("Instalments", sorted(df["instalments"].unique()), default=sorted(df["instalments"].unique()))

st.sidebar.header("Flag thresholds")
min_uplift = st.sidebar.number_input("Weak uplift: units vs baseline below (%)", value=10)
min_margin = st.sidebar.number_input("Thin margin: gross margin below (% of revenue)", value=12)

f = df[
    df["month"].between(start_m, end_m)
    & df["brand"].isin(brands) & df["category"].isin(cats) & df["channel"].isin(chans)
    & df["mechanic"].isin(mechs) & df["instalments"].isin(insts)
].copy()

if f.empty:
    st.warning("No campaigns match these filters. Widen the filters on the left.")
    st.stop()

# ---------------------------------------------------------------
# 3) Kural tabanlı uyarılar (flag)
# ---------------------------------------------------------------
f["flag_financing"] = (f["instalments"] > 0) & (f["financing_cost"] > f["extra_margin"])
f["flag_negative"] = f["extra_margin"] < 0
f["flag_uplift"] = f["uplift_pct"] < min_uplift
f["flag_margin"] = f["margin_pct"] < min_margin


def flag_text(r):
    t = []
    if r["flag_financing"]: t.append("Financing > extra margin")
    if r["flag_negative"]: t.append("Negative extra margin")
    if r["flag_uplift"]: t.append("Weak uplift")
    if r["flag_margin"]: t.append("Thin margin")
    return ", ".join(t)


f["flags"] = f.apply(flag_text, axis=1)


def tl(x):  # 12345678 -> "₺12.3M"
    return f"₺{x / 1e9:.2f}B" if abs(x) >= 1e9 else f"₺{x / 1e6:.1f}M"


st.title("Türkiye campaign & instalment optimiser")
st.caption(f"{len(f)} campaigns · {start_m} to {end_m} · dummy data, TCMB policy rates")

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["1 · Overview", "2 · Instalments", "3 · Financing vs margin", "4 · Campaign list", "5 · Data & method"])

# ---------------------------------------------------------------
# SAYFA 1: Genel bakış
# ---------------------------------------------------------------
with tab1:
    st.info("**How to read this:** the cards sum every campaign in the filters; "
            "the line chart shows month by month whether campaigns earned more extra margin than they paid in financing.")
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Campaigns", len(f))
    c2.metric("Revenue", tl(f["revenue"].sum()))
    c3.metric("Units sold", f"{f['units'].sum():,}")
    c4.metric("Gross margin %", f"{f['gross_margin'].sum() / f['revenue'].sum() * 100:.1f}%")
    c5.metric("Net extra margin", tl(f["net_extra_margin"].sum()),
              help="Extra margin minus financing cost, summed")
    c6.metric("Financing > extra margin", f"{f['flag_financing'].sum()}",
              help="Number of campaigns where financing cost exceeded extra margin")

    monthly = f.groupby("month")[["extra_margin", "financing_cost"]].sum().reset_index()
    monthly = monthly.rename(columns={"extra_margin": "Extra margin", "financing_cost": "Financing cost"})
    long = monthly.melt("month", var_name="Measure", value_name="TRY")
    fig = px.line(long, x="month", y="TRY", color="Measure", markers=True,
                  color_discrete_map={"Extra margin": "#2a78d6", "Financing cost": "#eb6834"},
                  title="Trend: extra margin vs financing cost by month (TRY)")
    fig.add_hline(y=0, line_color="#c3c2b7")
    st.plotly_chart(fig, width="stretch")

    rates = df.groupby("month")["policy_rate"].first().reset_index()
    fig = px.line(rates, x="month", y="policy_rate", markers=True, line_shape="hv",
                  title="TCMB policy rate at the start of each month (%)")
    fig.update_traces(line_color="#52514e")
    st.plotly_chart(fig, width="stretch")

    by_mech = f.groupby("mechanic")[["revenue", "net_extra_margin"]].sum().reset_index()
    fig = px.bar(by_mech.sort_values("net_extra_margin"), x="net_extra_margin", y="mechanic", orientation="h",
                 title="Breakdown: net extra margin by campaign mechanic (TRY)",
                 labels={"net_extra_margin": "Net extra margin (TRY)", "mechanic": ""})
    fig.update_traces(marker_color="#2a78d6")
    st.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------
# SAYFA 2: Taksit sayısı x kategori
# ---------------------------------------------------------------
with tab2:
    st.info("**How to read this:** each bar group is an instalment count (0 = cash); "
            "the table below shows gross margin % for every category and instalment count.")
    g = f.groupby(["instalments", "category"]).agg(units=("units", "sum"), revenue=("revenue", "sum"),
                                                     gross_margin=("gross_margin", "sum")).reset_index()
    g["inst_label"] = g["instalments"].astype(str) + " inst."
    fig = px.bar(g, x="inst_label", y="units", color="category", barmode="group",
                 color_discrete_map=COLORS, title="Units sold by instalment count and category",
                 labels={"inst_label": "Instalments", "units": "Units"})
    st.plotly_chart(fig, width="stretch")

    g["margin_pct"] = g["gross_margin"] / g["revenue"] * 100
    pivot = g.pivot(index="category", columns="instalments", values="margin_pct")
    pivot.columns = [f"{c} inst." for c in pivot.columns]
    st.subheader("Gross margin % by category and instalment count")
    st.dataframe(pivot.style.format("{:.1f}%").background_gradient(cmap="Blues"), width="stretch")

# ---------------------------------------------------------------
# SAYFA 3: Finansman maliyeti vs ek marj
# ---------------------------------------------------------------
with tab3:
    st.info("**How to read this:** every dot is a campaign with instalments. "
            "Dots above the grey line paid more in financing than they earned in extra margin (flagged).")
    inst_f = f[f["instalments"] > 0].copy()
    if inst_f.empty:
        st.write("No instalment campaigns in the current filters.")
    else:
        inst_f["Status"] = inst_f["flag_financing"].map({True: "Flagged", False: "OK"})
        fig = px.scatter(inst_f, x="extra_margin", y="financing_cost", color="Status",
                         color_discrete_map={"Flagged": "#d03b3b", "OK": "#2a78d6"},
                         hover_data=["campaign_id", "campaign_name", "instalments", "policy_rate"],
                         title="Financing cost vs extra margin per campaign (TRY)",
                         labels={"extra_margin": "Extra margin (TRY)", "financing_cost": "Financing cost (TRY)"})
        lo = min(inst_f["extra_margin"].min(), 0)
        hi = max(inst_f["extra_margin"].max(), inst_f["financing_cost"].max())
        fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", name="Financing = extra margin",
                                 line=dict(color="#898781", dash="dash")))
        st.plotly_chart(fig, width="stretch")

        inst_f["gap"] = inst_f["financing_cost"] - inst_f["extra_margin"]
        top = inst_f[inst_f["flag_financing"]].nlargest(15, "gap")
        st.subheader("Needs attention: biggest gap between financing cost and extra margin")
        fig = px.bar(top.sort_values("gap"), x="gap", y="campaign_id", orientation="h",
                     hover_data=["campaign_name", "instalments", "policy_rate"],
                     labels={"gap": "Financing cost − extra margin (TRY)", "campaign_id": ""})
        fig.update_traces(marker_color="#d03b3b")
        st.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------
# SAYFA 4: Kampanya listesi + tıklayınca detay
# ---------------------------------------------------------------
with tab4:
    st.info("**How to read this:** click a column header to sort, type in the search box to filter, "
            "and tick a row to open that campaign's detail below.")
    q = st.text_input("Search (ID, name, brand, category…)")
    cols = ["campaign_id", "campaign_name", "month", "brand", "category", "channel", "mechanic",
            "discount_pct", "instalments", "units", "revenue", "extra_margin", "financing_cost",
            "net_extra_margin", "flags"]
    table = f[cols]
    if q:
        mask = table.astype(str).apply(lambda col: col.str.contains(q, case=False)).any(axis=1)
        table = table[mask]
    if st.checkbox("Show flagged campaigns only"):
        table = table[table["flags"] != ""]

    event = st.dataframe(table, width="stretch", hide_index=True,
                         on_select="rerun", selection_mode="single-row")

    rows = event.selection.rows
    if rows:
        r = f[f["campaign_id"] == table.iloc[rows[0]]["campaign_id"]].iloc[0]
        st.subheader(f"{r['campaign_id']} · {r['campaign_name']}")
        d1, d2, d3, d4 = st.columns(4)
        d1.metric("Units (baseline)", f"{r['units']:,}", f"{r['uplift_pct']:.0f}% vs {r['baseline_units']:,}")
        d2.metric("Revenue", tl(r["revenue"]))
        d3.metric("Gross margin %", f"{r['margin_pct']:.1f}%")
        d4.metric("Policy rate at start", f"{r['policy_rate']:.1f}%")
        st.write(f"**Flags:** {r['flags'] or 'none'}")
        fig = go.Figure(go.Waterfall(
            x=["Baseline margin", "Extra margin", "Financing cost", "Campaign margin after financing"],
            measure=["absolute", "relative", "relative", "total"],
            y=[r["baseline_margin"], r["extra_margin"], -r["financing_cost"], 0],
        ))
        fig.update_layout(title="From baseline margin to margin after financing (TRY)")
        st.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------
# SAYFA 5: Veri ve yöntem
# ---------------------------------------------------------------
with tab5:
    st.info("**How to read this:** this page says how every number on the other pages is computed.")
    st.markdown("""
| Number | How it is computed |
|---|---|
| Revenue | units × net price (list price × (1 − discount)) |
| Gross margin | units × (net price − unit cost) − trade-in bonus − bundle gift cost |
| Baseline margin | baseline units × (list price − unit cost): what we would have earned without the campaign |
| Extra margin | gross margin − baseline margin |
| Financing cost | revenue × financed share × (financing rate ÷ 12) × (instalments + 1) ÷ 2 × Arçelik's share |
| Financing rate | TCMB policy rate at the start of the month + 5 points |
| Net extra margin | extra margin − financing cost |

**Flags**
- *Financing > extra margin*: instalments > 0 and financing cost > extra margin
- *Negative extra margin*: extra margin < 0
- *Weak uplift*: units vs baseline below the threshold in the sidebar (default 10%)
- *Thin margin*: gross margin below the threshold in the sidebar (default 12% of revenue)

**Data:** dummy campaigns, Nov 2024 – Oct 2026; policy rates from tcmb.gov.tr.
""")
    st.download_button("Download filtered data (CSV)", f.to_csv(index=False), "campaigns_filtered.csv")
