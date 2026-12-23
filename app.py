# app.py
# Dashboard'un kendisi. Çalıştırmak için terminale:  streamlit run app.py

import json

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from model_egit import FEATURES, add_result_columns, fit_models, predict

st.set_page_config(page_title="Türkiye Campaign & Instalment Optimiser", layout="wide")


def secret(name, default=None):
    # API anahtarı ve şifre SUNUCUDA durur: yerelde .streamlit/secrets.toml, Streamlit Cloud'da App settings > Secrets.
    # GitHub'a ve tarayıcı koduna asla girmez.
    try:
        return st.secrets.get(name, default)
    except Exception:
        return default


# Faz 3: basit giriş ekranı (API bütçesini korumak için). Şifre secrets içinde tanımlı değilse açık kalır.
if secret("APP_PASSWORD") and not st.session_state.get("ok"):
    st.title("Türkiye campaign & instalment optimiser")
    with st.form("login"):
        u = st.text_input("Username")
        p = st.text_input("Password", type="password")
        if st.form_submit_button("Log in"):
            if u == secret("APP_USERNAME", "doga") and p == secret("APP_PASSWORD"):
                st.session_state["ok"] = True
                st.rerun()
            else:
                st.error("Wrong username or password.")
    st.stop()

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
    # Faz 2: model_egit.py'nin yazdığı dosya (tahminler + segmentler eklenmiş hali)
    return add_result_columns(pd.read_csv("kampanyalar_ml.csv"))


@st.cache_data
def load_results():
    with open("model_sonuclari.json") as fh:
        return json.load(fh)


@st.cache_resource
def final_models(data):
    # What-if kutusu için: test değerlendirmesinden SONRA, tüm veriyle eğitilen son model
    return fit_models(data)


df = load_data()
res = load_results()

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
min_uplift = st.sidebar.number_input("Weak uplift: units vs baseline below (%)", value=30)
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
    if r["flag_pred"]: t.append("Model: loss after financing")
    return ", ".join(t)


f["flags"] = f.apply(flag_text, axis=1)


def tl(x):  # 12345678 -> "₺12.3M"
    return f"₺{x / 1e9:.2f}B" if abs(x) >= 1e9 else f"₺{x / 1e6:.1f}M"


st.title("Türkiye campaign & instalment optimiser")
st.caption(f"{len(f)} campaigns · {start_m} to {end_m} · dummy data, TCMB policy rates")

tab1, tab2, tab3, tab4, tab6, tab7, tab8, tab5, tab9 = st.tabs(
    ["1 · Overview", "2 · Instalments", "3 · Financing vs margin", "4 · Campaign list",
     "5 · What-if", "6 · Segments", "7 · Model", "8 · Data & method", "9 · Ask the data (AI)"])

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
    c6.metric("Financing > extra margin", f"{f['flag_financing'].sum()} · model {f['flag_pred'].sum()}",
              help="Campaigns where financing cost exceeded extra margin: phase 1 rule (actual results) · "
                   "model prediction made before the campaign")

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

        st.subheader("Rule vs model: would the model have warned us before launch?")
        st.caption("Rule = phase 1 flag from actual results. Model = predicted margin after financing, made only from "
                   "campaigns before that month. Blank = first 6 months, not enough history to predict.")
        rank = inst_f.sort_values("gap", ascending=False)[
            ["campaign_id", "campaign_name", "month", "instalments", "gap", "flag_financing",
             "pred_net", "flag_pred"]].rename(columns={
                "gap": "Actual financing − extra margin", "flag_financing": "Rule flag",
                "pred_net": "Predicted margin after financing", "flag_pred": "Model flag"})
        st.dataframe(rank, width="stretch", hide_index=True)

# ---------------------------------------------------------------
# SAYFA 4: Kampanya listesi + tıklayınca detay
# ---------------------------------------------------------------
with tab4:
    st.info("**How to read this:** click a column header to sort, type in the search box to filter, "
            "and tick a row to open that campaign's detail below.")
    q = st.text_input("Search (ID, name, brand, category…)")
    cols = ["campaign_id", "campaign_name", "month", "brand", "category", "channel", "mechanic",
            "discount_pct", "instalments", "units", "revenue", "extra_margin", "financing_cost",
            "net_extra_margin", "pred_units", "pred_net", "segment_name", "flags"]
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
        st.write(f"**Segment:** {r['segment_name']}")
        if pd.notna(r["pred_units"]):
            p1, p2 = st.columns(2)
            p1.metric("Predicted units (before launch)", f"{r['pred_units']:,.0f}", f"actual {r['units']:,}",
                      delta_color="off")
            p2.metric("Predicted margin after financing", tl(r["pred_net"]), f"actual {tl(r['net_extra_margin'])}",
                      delta_color="off")
        fig = go.Figure(go.Waterfall(
            x=["Baseline margin", "Extra margin", "Financing cost", "Campaign margin after financing"],
            measure=["absolute", "relative", "relative", "total"],
            y=[r["baseline_margin"], r["extra_margin"], -r["financing_cost"], 0],
        ))
        fig.update_layout(title="From baseline margin to margin after financing (TRY)")
        st.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------
# SAYFA 5: What-if (ya şöyle yapsaydık?)
# ---------------------------------------------------------------
with tab6:
    st.info("**How to read this:** describe a campaign you are planning; the model predicts its units and "
            "extra margin, and the chart shows the margin left after financing for each instalment count.")
    units_model, margin_model = final_models(df)
    w1, w2, w3 = st.columns(3)
    w_cat = w1.selectbox("Category", sorted(df["category"].unique()))
    w_brand = w1.selectbox("Brand", sorted(df["brand"].unique()))
    w_chan = w1.selectbox("Channel", sorted(df["channel"].unique()))
    w_mech = w2.selectbox("Extra mechanic", ["None", "Trade-in", "Bundle"])
    w_disc = w2.slider("Discount (%)", 0, 15, 3)
    w_month = w2.selectbox("Calendar month", list(range(1, 13)), index=11)
    w_rate = w3.slider("TCMB policy rate (%)", 30.0, 50.0, 37.0, 0.5)
    last = df[(df["category"] == w_cat) & (df["brand"] == w_brand)]
    w_price = w3.number_input("List price (TRY)", value=int(last.loc[last["month"] == last["month"].max(),
                                                                    "list_price"].mean()), step=500)
    w_inst = w3.select_slider("Instalments", options=[0, 3, 6, 9, 12], value=6)

    def scenario(n):
        return dict(discount_pct=w_disc, instalments=n, tradein=int(w_mech == "Trade-in"),
                    bundle=int(w_mech == "Bundle"), policy_rate=w_rate, cal_month=w_month,
                    category=w_cat, brand=w_brand, channel=w_chan, list_price=w_price)

    grid = pd.DataFrame([scenario(n) for n in [0, 3, 6, 9, 12]])
    pu, pm, pf, pn = predict(units_model, margin_model, grid)
    grid = grid.assign(pred_units=pu, pred_extra_margin=pm, pred_financing=pf, pred_net=pn)
    now = grid[grid["instalments"] == w_inst].iloc[0]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Predicted units", f"{now['pred_units']:,.0f}")
    m2.metric("Predicted extra margin", tl(now["pred_extra_margin"]))
    m3.metric("Expected financing cost", tl(now["pred_financing"]))
    m4.metric("Margin after financing", tl(now["pred_net"]))
    if w_inst > 0 and now["pred_net"] < 0:
        st.error("⚠ Flag: predicted financing cost is higher than the extra margin. Try fewer instalments.")
    best = grid.loc[grid["pred_net"].idxmax()]
    st.write(f"**Best instalment count for this campaign:** {int(best['instalments'])} "
             f"(margin after financing {tl(best['pred_net'])}).")
    long = grid.melt("instalments", ["pred_extra_margin", "pred_financing", "pred_net"], "Measure", "TRY")
    long["Measure"] = long["Measure"].map({"pred_extra_margin": "Predicted extra margin",
                                           "pred_financing": "Expected financing cost",
                                           "pred_net": "Margin after financing"})
    fig = px.line(long, x="instalments", y="TRY", color="Measure", markers=True,
                  color_discrete_map={"Predicted extra margin": "#2a78d6", "Expected financing cost": "#eb6834",
                                      "Margin after financing": "#0b0b0b"},
                  title="Predicted margin by instalment count (TRY)")
    fig.add_hline(y=0, line_color="#c3c2b7")
    fig.update_xaxes(tickvals=[0, 3, 6, 9, 12])
    st.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------
# SAYFA 6: Segmentler (denetimsiz model)
# ---------------------------------------------------------------
with tab7:
    st.info("**How to read this:** K-means grouped all past campaigns by their mechanics and results into four types. "
            "Value = net extra margin (after financing) summed over the segment.")
    seg = pd.DataFrame(res["segments"])
    cols = st.columns(len(seg))
    for c, (_, r) in zip(cols, seg.iterrows()):
        c.markdown(f"#### {r['segment_name']}")
        c.metric("Campaigns", int(r["campaigns"]))
        c.metric("Value (net extra margin)", f"₺{r['net_extra_margin_TRY_M']:,.0f}M")
        c.caption(f"Avg discount {r['avg_discount_pct']}% · {r['avg_instalments']} instalments · "
                  f"gift/trade-in cost {r['avg_promo_pct']}% of revenue · uplift {r['avg_uplift_pct']}%")
        c.success(f"**Action:** {r['action']}")
    fig = px.scatter(df, x="instalments", y="net_margin_pct", color="segment_name",
                     hover_data=["campaign_id", "campaign_name", "discount_pct"],
                     title="Each campaign: instalments vs margin after financing (% of revenue)",
                     labels={"net_margin_pct": "Margin after financing (% of revenue)", "segment_name": "Segment"},
                     color_discrete_sequence=["#2a78d6", "#eb6834", "#1baf7a", "#6250d6"])
    fig.add_hline(y=0, line_color="#c3c2b7")
    st.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------
# SAYFA 7: Model sayfası
# ---------------------------------------------------------------
with tab8:
    t = res["test"]
    st.info(f"**How to read this:** the model was trained on {t['n_train']} campaigns ({t['train_months']}) and "
            f"tested once on the {t['n_test']} most recent campaigns ({t['test_months']}), which it never saw. "
            "Lower error is better; higher % correct is better.")
    st.subheader("Model vs simple baseline on held-out data")
    st.caption("Baseline = average of past campaigns with the same category, mechanic and instalment count.")
    st.dataframe(pd.DataFrame(t["rows"]).drop(columns="unit").round(1), width="stretch", hide_index=True)

    st.subheader("Main drivers")
    st.caption("How much worse the model gets on test data when one column is shuffled (permutation importance). "
               "The policy rate shows 0 here only because it was 37% in every test month.")
    drv = pd.DataFrame(res["drivers"]).melt("Feature", var_name="Model", value_name="Importance")
    drv["Importance"] = drv.groupby("Model")["Importance"].transform(lambda x: x.clip(lower=0) / x.clip(lower=0).sum() * 100)
    fig = px.bar(drv, x="Importance", y="Feature", color="Model", barmode="group", orientation="h",
                 labels={"Importance": "Share of importance (%)", "Feature": ""},
                 color_discrete_sequence=["#2a78d6", "#eb6834"])
    fig.update_yaxes(categoryorder="total ascending")
    st.plotly_chart(fig, width="stretch")

    st.subheader("Did the model find the relationships built into the data?")
    st.caption("Average predicted units for every past campaign, re-scored with each instalment count at a 37% "
               "and a 50% policy rate. Built into the data: instalments raise sales, more so when rates are high, "
               "and high rates lower demand.")
    um, mm = final_models(df)
    rows = []
    sample = df[FEATURES + ["list_price"]].copy()
    base_units = {}
    for rate in [37.0, 50.0]:
        for n in [0, 3, 6, 9, 12]:
            x = sample.assign(instalments=n, policy_rate=rate)
            u = np.exp(um.predict(x[FEATURES])).mean()
            base_units.setdefault(rate, u)
            rows.append({"Policy rate": f"{rate:.0f}%", "Instalments": n, "Avg predicted units": u})
    fig = px.line(pd.DataFrame(rows), x="Instalments", y="Avg predicted units", color="Policy rate", markers=True,
                  color_discrete_sequence=["#2a78d6", "#eb6834"])
    fig.update_xaxes(tickvals=[0, 3, 6, 9, 12])
    st.plotly_chart(fig, width="stretch")
    pdp = pd.DataFrame(rows).set_index(["Policy rate", "Instalments"])["Avg predicted units"]
    lift37, lift50 = pdp["37%", 12] / pdp["37%", 0] - 1, pdp["50%", 12] / pdp["50%", 0] - 1
    st.write(f"12 instalments lift predicted units by **{lift37:.0%}** over cash at a 37% rate and by "
             f"**{lift50:.0%}** at 50%, and the 50% line sits lower overall. The model found all three relationships, "
             "but it under-states how much more instalments help when rates are high.")

    st.subheader("Where it gets things wrong (test data)")
    e1, e2 = st.columns(2)
    e1.dataframe(pd.DataFrame(res["errors_by"]["mechanic"]), hide_index=True, width="stretch")
    e2.dataframe(pd.DataFrame(res["errors_by"]["category"]), hide_index=True, width="stretch")
    st.caption("Biggest misses on extra margin (TRY):")
    st.dataframe(pd.DataFrame(res["worst"]), hide_index=True, width="stretch")

    st.subheader("How many segments? Elbow and silhouette")
    k = pd.DataFrame(res["k_choice"])
    k1, k2 = st.columns(2)
    k1.plotly_chart(px.line(k, x="k", y="inertia", markers=True, title="Elbow: inertia by k")
                    .update_traces(line_color="#2a78d6"), width="stretch")
    k2.plotly_chart(px.line(k, x="k", y="silhouette", markers=True, title="Silhouette by k (higher = cleaner)")
                    .update_traces(line_color="#2a78d6"), width="stretch")
    st.caption("k = 4: the elbow bends at 4, silhouette is still high (0.38), and each of the 4 groups needs a "
               "different action. k = 3 scores slightly higher but puts long (9–12) and short instalment campaigns "
               "in one group, although only the short ones make money after financing.")

# ---------------------------------------------------------------
# SAYFA 8: Veri ve yöntem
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
- *Weak uplift*: units vs baseline below the threshold in the sidebar (default 30%)
- *Thin margin*: gross margin below the threshold in the sidebar (default 12% of revenue)
- *Model: loss after financing*: instalments > 0 and predicted margin after financing < 0 (break-even: acting on a
  campaign that would lose money saves that loss; flagging one that would earn costs that margin)

**Data:** dummy campaigns, Nov 2024 – Oct 2026; policy rates from tcmb.gov.tr.
""")
    st.download_button("Download filtered data (CSV)", f.to_csv(index=False), "campaigns_filtered.csv")


# ---------------------------------------------------------------
# SAYFA 9: AI ajanı (faz 3)
# ---------------------------------------------------------------
with tab9:
    st.info("**How to read this:** ask a question in plain language. The assistant does not answer from memory: it calls "
            "tools that read this dashboard's data and run the phase 2 models, and every answer ends with its source. "
            "Open 'Where the numbers come from' under an answer to see each tool call. It works on all data, not on "
            "the sidebar filters.")
    key = secret("ANTHROPIC_API_KEY")
    if not key:
        st.warning("The AI assistant is off: no API key is set on the server (ANTHROPIC_API_KEY in Secrets).")
    else:
        import anthropic

        import ajan

        if "chat_msgs" not in st.session_state:
            st.session_state["chat_msgs"], st.session_state["chat_view"] = [], []
        examples = ["What margin after financing do we get with 9 instead of 6 instalments on refrigerators?",
                    "Which campaign type worked best last quarter, and why?",
                    "Which planned campaigns lose money at the current interest rate?"]
        cols = st.columns(len(examples) + 1)
        clicked = None
        for c, q in zip(cols, examples):
            if c.button(q, use_container_width=True):
                clicked = q
        if cols[-1].button("Clear chat", use_container_width=True):
            st.session_state["chat_msgs"], st.session_state["chat_view"] = [], []
        box = st.container(height=520)
        for m in st.session_state["chat_view"]:
            with box.chat_message(m["role"]):
                st.markdown(m["text"])
                if m.get("used"):
                    with st.expander("Where the numbers come from"):
                        for u in m["used"]:
                            st.markdown(f"**{u['tool']}** · {u['source']}")
                            st.caption(f"input: {u['input']}")
        q = st.chat_input("Ask about campaigns, instalments, financing cost, planned campaigns…") or clicked
        if q:
            st.session_state["chat_view"].append({"role": "user", "text": q})
            with box.chat_message("user"):
                st.markdown(q)
            with box.chat_message("assistant"):
                with st.spinner("Looking at the data…"):
                    try:
                        client = anthropic.Anthropic(api_key=key)
                        msgs = st.session_state["chat_msgs"] + [{"role": "user", "content": q}]
                        text, used, msgs = ajan.ask(client, msgs, model=secret("ANTHROPIC_MODEL", "claude-sonnet-5-5"))
                        st.session_state["chat_msgs"] = msgs
                    except Exception as e:
                        text, used = f"The assistant could not answer ({type(e).__name__}). Please try again.", []
                st.markdown(text)
                if used:
                    with st.expander("Where the numbers come from"):
                        for u in used:
                            st.markdown(f"**{u['tool']}** · {u['source']}")
                            st.caption(f"input: {u['input']}")
            st.session_state["chat_view"].append({"role": "assistant", "text": text, "used": used})
