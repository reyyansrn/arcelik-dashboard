# ajan.py
# Faz 3: AI ajanı. Yöneticinin sorusunu Claude'a gönderir; Claude sayıları kendi hafızasından değil,
# aşağıdaki ARAÇLARI (tools) çağırarak bizim verimizden ve faz 2 modellerimizden alır.
#
# Bölümler:
#   A) Veri ve modeller (bir kere yüklenir)
#   B) Araçlar: her biri bir Python fonksiyonu, cevabıyla birlikte "kaynak" bilgisi döner
#   C) Araçların Claude'a tarifi (isim, açıklama, girdiler)
#   D) Ajan döngüsü: Claude araç ister -> biz çalıştırırız -> sonucu geri veririz -> cevap gelene kadar

import json

import numpy as np
import pandas as pd

from model_egit import FEATURES, add_result_columns, expected_financing, fit_models, predict

# ---------------------------------------------------------------
# A) Veri ve modeller
# ---------------------------------------------------------------
CURRENT_RATE = 36.0          # TCMB politika faizi: 22 Ekim 2026'da %36'ya indi, 10 Aralık 2026'da sabit tutuldu
CURRENT_RATE_NOTE = "TCMB policy rate 36% (cut to 36% on 22 Oct 2026, held on 10 Dec 2026)"
LAST_FULL_QUARTER = "2026-Q3"

DF = add_result_columns(pd.read_csv("kampanyalar_ml.csv"))
DF["quarter"] = DF["month"].str[:4] + "-Q" + ((DF["month"].str[5:].astype(int) - 1) // 3 + 1).astype(str)
DF["year"] = DF["month"].str[:4]
DF["financing_gap"] = DF["financing_cost"] - DF["extra_margin"]
PLAN = pd.read_csv("planli_kampanyalar.csv")
with open("model_sonuclari.json") as f:
    RES = json.load(f)
UNITS_MODEL, MARGIN_MODEL = fit_models(DF)   # son model: tüm geçmiş veriyle eğitilir (faz 2'deki what-if ile aynı)

M = 1e6


def _r(x, d=1):
    return None if pd.isna(x) else round(float(x), d)


def _filter(df, f):
    f = f or {}
    if f.get("start_month"):
        df = df[df["month"] >= f["start_month"]]
    if f.get("end_month"):
        df = df[df["month"] <= f["end_month"]]
    if f.get("quarter"):
        df = df[df["quarter"] == f["quarter"]]
    for col in ["category", "brand", "channel", "mechanic", "segment_name"]:
        if f.get(col):
            df = df[df[col].isin(f[col])]
    if f.get("instalments") is not None and len(f["instalments"]):
        df = df[df["instalments"].isin(f["instalments"])]
    return df


def _describe(f):
    return ", ".join(f"{k}={v}" for k, v in (f or {}).items() if v not in (None, [], "")) or "no filter"


# ---------------------------------------------------------------
# B) Araçlar
# ---------------------------------------------------------------
def data_coverage():
    return {
        "source": "kampanyalar_ml.csv + planli_kampanyalar.csv",
        "past_campaigns": len(DF), "months": f"{DF['month'].min()} to {DF['month'].max()}",
        "last_full_quarter": LAST_FULL_QUARTER,
        "categories": sorted(DF["category"].unique()), "brands": sorted(DF["brand"].unique()),
        "channels": sorted(DF["channel"].unique()), "mechanics": sorted(DF["mechanic"].unique()),
        "instalment_counts": sorted(int(x) for x in DF["instalments"].unique()),
        "segments": sorted(DF["segment_name"].unique()),
        "planned_campaigns": f"{len(PLAN)} campaigns, {PLAN['planned_month'].min()} to {PLAN['planned_month'].max()}",
        "current_policy_rate": CURRENT_RATE_NOTE,
        "not_in_data": "competitors, market share, stock or price of Arçelik shares, real Arçelik results, "
                       "other countries, customer-level data, anything after Oct 2026 except the planned list",
        "note": "All campaign data is dummy (simulated) data built for this course project.",
    }


def summary_table(group_by, filters=None):
    d = _filter(DF, filters)
    if d.empty:
        return {"source": f"kampanyalar_ml.csv ({_describe(filters)})", "rows": [], "note": "No campaigns match."}
    g = d.groupby(group_by).agg(
        campaigns=("campaign_id", "size"), units=("units", "sum"), revenue=("revenue", "sum"),
        gross_margin=("gross_margin", "sum"), extra_margin=("extra_margin", "sum"),
        financing_cost=("financing_cost", "sum"), net_extra_margin=("net_extra_margin", "sum"),
        avg_uplift_pct=("uplift_pct", "mean"), avg_discount_pct=("discount_pct", "mean"),
        avg_instalments=("instalments", "mean"), flagged_financing_gt_extra=("flag_rule", "sum")).reset_index()
    out = []
    for _, r in g.sort_values("net_extra_margin", ascending=False).iterrows():
        out.append({group_by: r[group_by] if not isinstance(r[group_by], (np.integer,)) else int(r[group_by]),
                    "campaigns": int(r["campaigns"]), "units": int(r["units"]),
                    "revenue_TRY_M": _r(r["revenue"] / M), "extra_margin_TRY_M": _r(r["extra_margin"] / M),
                    "financing_cost_TRY_M": _r(r["financing_cost"] / M),
                    "net_extra_margin_TRY_M": _r(r["net_extra_margin"] / M),
                    "gross_margin_pct": _r(r["gross_margin"] / r["revenue"] * 100),
                    "net_margin_pct_of_revenue": _r(r["net_extra_margin"] / r["revenue"] * 100),
                    "avg_uplift_pct": _r(r["avg_uplift_pct"]), "avg_discount_pct": _r(r["avg_discount_pct"]),
                    "avg_instalments": _r(r["avg_instalments"]),
                    "campaigns_where_financing_exceeded_extra_margin": int(r["flagged_financing_gt_extra"])})
    total = {"campaigns": len(d), "revenue_TRY_M": _r(d["revenue"].sum() / M),
             "extra_margin_TRY_M": _r(d["extra_margin"].sum() / M),
             "financing_cost_TRY_M": _r(d["financing_cost"].sum() / M),
             "net_extra_margin_TRY_M": _r(d["net_extra_margin"].sum() / M),
             "campaigns_where_financing_exceeded_extra_margin": int(d["flag_rule"].sum())}
    return {"source": f"kampanyalar_ml.csv, grouped by {group_by} ({_describe(filters)}), {len(d)} campaigns",
            "total_all_groups": total,
            "definitions": "net extra margin = extra margin − financing cost; extra margin = campaign gross margin − "
                           "baseline margin without the campaign",
            "rows": out}


def campaign_list(filters=None, sort_by="net_extra_margin", ascending=False, limit=10, only_flagged=False):
    d = _filter(DF, filters)
    if only_flagged:
        d = d[d["flag_rule"]]
    limit = max(1, min(int(limit or 10), 25))
    n_match = len(d)
    d = d.sort_values(sort_by, ascending=bool(ascending)).head(limit)
    cols = ["campaign_id", "campaign_name", "month", "category", "brand", "channel", "mechanic", "discount_pct",
            "instalments", "units", "revenue", "extra_margin", "financing_cost", "net_extra_margin",
            "flag_rule", "pred_net", "flag_pred", "segment_name"]
    rows = []
    for _, r in d[cols].iterrows():
        row = r.to_dict()
        for k in ["revenue", "extra_margin", "financing_cost", "net_extra_margin", "pred_net"]:
            row[k + "_TRY_M"] = _r(row.pop(k) / M, 2)
        row["units"] = int(row["units"]); row["instalments"] = int(row["instalments"])
        row["flag_rule"] = bool(row["flag_rule"]); row["flag_pred"] = bool(row["flag_pred"])
        rows.append(row)
    return {"source": f"kampanyalar_ml.csv ranked list ({_describe(filters)}), sorted by {sort_by}"
                      f"{' ascending' if ascending else ' descending'}{', flagged only' if only_flagged else ''}",
            "total_matching_campaigns": n_match,
            "note": f"Showing {min(limit, n_match)} of {n_match} matching campaigns. Use total_matching_campaigns "
                    "for counts, never the number of rows shown.",
            "flag_rule": "phase 1 rule: instalments > 0 and financing cost > extra margin (actual results)",
            "flag_pred": "phase 2 model: predicted margin after financing < 0, predicted before launch",
            "rows": rows}


def campaign_detail(campaign_id):
    cid = str(campaign_id).strip().upper()
    d = DF[DF["campaign_id"] == cid]
    if d.empty:
        p = PLAN[PLAN["campaign_id"] == cid]
        if not p.empty:
            return planned_campaigns(campaign_id=cid)
        return {"source": "kampanyalar_ml.csv", "error": f"No campaign with id {cid}. Past ids are C0001-C0415, "
                                                          f"planned ids P001-P020."}
    r = d.iloc[0]
    return {"source": f"kampanyalar_ml.csv, row {cid}", "campaign": {
        "id": cid, "name": r["campaign_name"], "month": r["month"], "category": r["category"], "brand": r["brand"],
        "channel": r["channel"], "mechanic": r["mechanic"], "discount_pct": float(r["discount_pct"]),
        "instalments": int(r["instalments"]), "policy_rate_pct": float(r["policy_rate"]),
        "baseline_units": int(r["baseline_units"]), "units": int(r["units"]), "uplift_pct": _r(r["uplift_pct"]),
        "revenue_TRY_M": _r(r["revenue"] / M, 2), "gross_margin_pct": _r(r["margin_pct"]),
        "extra_margin_TRY_M": _r(r["extra_margin"] / M, 2), "financing_cost_TRY_M": _r(r["financing_cost"] / M, 2),
        "net_extra_margin_TRY_M": _r(r["net_extra_margin"] / M, 2),
        "flag_financing_gt_extra_margin": bool(r["flag_rule"]),
        "predicted_units_before_launch": None if pd.isna(r["pred_units"]) else int(r["pred_units"]),
        "predicted_net_TRY_M": _r(r["pred_net"] / M, 2), "segment": r["segment_name"]}}


def _latest_price(category, brand):
    d = DF[(DF["category"] == category) & (DF["brand"] == brand)]
    if d.empty:
        d = DF[DF["category"] == category]
    return float(d[d["month"] == d["month"].max()]["list_price"].mean())


def predict_whatif(category, brand="Arçelik", channel="Dealer", discount_pct=0.0, extra_mechanic="none",
                   instalments_list=None, policy_rate=None, calendar_month=1, list_price=None):
    if category not in DF["category"].unique():
        return {"error": f"Unknown category {category}. Known: {sorted(DF['category'].unique())}"}
    rate = CURRENT_RATE if policy_rate is None else float(policy_rate)
    price = float(list_price) if list_price else _latest_price(category, brand)
    insts = instalments_list or [0, 3, 6, 9, 12]
    grid = pd.DataFrame([dict(discount_pct=float(discount_pct), instalments=int(n),
                              tradein=int(extra_mechanic == "trade-in"), bundle=int(extra_mechanic == "bundle"),
                              policy_rate=rate, cal_month=int(calendar_month), category=category, brand=brand,
                              channel=channel, list_price=price) for n in insts])
    pu, pm, pf, pn = predict(UNITS_MODEL, MARGIN_MODEL, grid)
    rows = [{"instalments": int(n), "predicted_units": int(round(u)), "predicted_extra_margin_TRY_M": _r(m / M, 2),
             "expected_financing_cost_TRY_M": _r(fc / M, 2), "predicted_margin_after_financing_TRY_M": _r(net / M, 2)}
            for n, u, m, fc, net in zip(insts, pu, pm, pf, pn)]
    return {"source": "phase 2 gradient boosting models (model_egit.py) trained on all 415 past campaigns; "
                      "financing cost = revenue × financed share × (policy rate + 5) ÷ 12 × (n + 1) ÷ 2 × 45% Arçelik share",
            "inputs": {"category": category, "brand": brand, "channel": channel, "discount_pct": discount_pct,
                       "extra_mechanic": extra_mechanic, "policy_rate_pct": rate, "calendar_month": calendar_month,
                       "list_price_TRY": round(price)},
            "caveat": "Model estimate, not a guarantee. The model saw policy rates of 37-50% only." if rate < 37 or rate > 50
            else "Model estimate, not a guarantee.",
            "rows": rows}


def planned_campaigns(policy_rate=None, only_losing=False, campaign_id=None):
    rate = CURRENT_RATE if policy_rate is None else float(policy_rate)
    p = PLAN.copy()
    if campaign_id:
        p = p[p["campaign_id"] == str(campaign_id).upper()]
    p["policy_rate"] = rate
    pu, pm, pf, pn = predict(UNITS_MODEL, MARGIN_MODEL, p)
    p = p.assign(pu=pu, pm=pm, pf=pf, pn=pn)
    p["loses_money"] = p["pn"] < 0
    if only_losing:
        p = p[p["loses_money"]]
    rows = [{"campaign_id": r["campaign_id"], "name": r["campaign_name"], "month": r["planned_month"],
             "category": r["category"], "channel": r["channel"], "discount_pct": float(r["discount_pct"]),
             "instalments": int(r["instalments"]), "predicted_units": int(round(r["pu"])),
             "predicted_extra_margin_TRY_M": _r(r["pm"] / M, 2), "expected_financing_cost_TRY_M": _r(r["pf"] / M, 2),
             "predicted_margin_after_financing_TRY_M": _r(r["pn"] / M, 2), "loses_money": bool(r["loses_money"])}
            for _, r in p.sort_values("pn").iterrows()]
    return {"source": f"planli_kampanyalar.csv ({len(PLAN)} planned campaigns, Jan-Mar 2027) scored with the phase 2 "
                      f"models at a policy rate of {rate}%",
            "loses_money_rule": "predicted margin after financing < 0",
            "count_losing": int(p["loses_money"].sum()) if not only_losing else len(rows), "rows": rows}


def segments():
    return {"source": "K-means segments (model_egit.py, k = 4) in model_sonuclari.json",
            "rows": RES["segments"]}


def model_info():
    t = RES["test"]
    return {"source": "model_sonuclari.json (phase 2 test on held-out months)",
            "train": f"{t['n_train']} campaigns, {t['train_months']}", "test": f"{t['n_test']} campaigns, {t['test_months']}",
            "baseline": "average of past campaigns with the same category, mechanic and instalment count",
            "results": [{k: (_r(v, 1) if isinstance(v, float) else v) for k, v in r.items()} for r in t["rows"]],
            "main_drivers_top5": RES["drivers"][:5],
            "limits": ["dummy data", "test months all had a 37% policy rate, so the rate effect is not tested",
                       "the yes/no flag is no better than the baseline (both about 74% correct)",
                       "largest errors for air conditioners and bundles"]}


TOOLS_PY = {"data_coverage": data_coverage, "summary_table": summary_table, "campaign_list": campaign_list,
            "campaign_detail": campaign_detail, "predict_whatif": predict_whatif,
            "planned_campaigns": planned_campaigns, "segments": segments, "model_info": model_info}

# ---------------------------------------------------------------
# C) Araçların Claude'a tarifi
# ---------------------------------------------------------------
_FILTERS = {"type": "object", "description": "Optional filters. Months are 'YYYY-MM'; quarter is like '2026-Q3'.",
            "properties": {"start_month": {"type": "string"}, "end_month": {"type": "string"},
                           "quarter": {"type": "string"},
                           "category": {"type": "array", "items": {"type": "string"}},
                           "brand": {"type": "array", "items": {"type": "string"}},
                           "channel": {"type": "array", "items": {"type": "string"}},
                           "mechanic": {"type": "array", "items": {"type": "string"}},
                           "segment_name": {"type": "array", "items": {"type": "string"}},
                           "instalments": {"type": "array", "items": {"type": "integer"}}}}
TOOLS = [
    {"name": "data_coverage", "description": "What the data covers: months, categories, brands, channels, mechanics, "
     "segments, planned campaigns, current policy rate, and what is NOT in the data. Call it when unsure whether a "
     "question can be answered.", "input_schema": {"type": "object", "properties": {}}},
    {"name": "summary_table", "description": "Totals and averages of past campaigns grouped by one dimension "
     "(revenue, units, extra margin, financing cost, net extra margin, margins, uplift, flags). Use it for 'which X "
     "worked best', totals and counts for a period, comparisons. 'total_all_groups' already sums all groups: use it for totals and counts instead of adding numbers yourself.",
     "input_schema": {"type": "object", "properties": {
         "group_by": {"type": "string", "enum": ["mechanic", "category", "brand", "channel", "instalments", "month",
                                                 "quarter", "year", "segment_name"]},
         "filters": _FILTERS}, "required": ["group_by"]}},
    {"name": "campaign_list", "description": "Ranked list of past campaigns with actual results, the phase 1 rule "
     "flag and the phase 2 model prediction. Use for top/bottom campaigns or flagged ones.",
     "input_schema": {"type": "object", "properties": {
         "filters": _FILTERS,
         "sort_by": {"type": "string", "enum": ["net_extra_margin", "financing_gap", "extra_margin", "revenue",
                                                "units", "pred_net", "financing_cost"]},
         "ascending": {"type": "boolean"}, "limit": {"type": "integer", "description": "1-25"},
         "only_flagged": {"type": "boolean", "description": "only campaigns where financing cost > extra margin"}}}},
    {"name": "campaign_detail", "description": "All numbers for one campaign by id (C0001-C0415 past, P001-P020 "
     "planned).", "input_schema": {"type": "object", "properties": {"campaign_id": {"type": "string"}},
                                   "required": ["campaign_id"]}},
    {"name": "predict_whatif", "description": "Run the phase 2 models for a hypothetical campaign and compare "
     "instalment counts: predicted units, extra margin, financing cost and margin after financing. Policy rate "
     "defaults to the current rate.",
     "input_schema": {"type": "object", "properties": {
         "category": {"type": "string", "enum": ["Air conditioner", "Dishwasher", "Oven", "Refrigerator", "TV",
                                                 "Washing machine"]},
         "brand": {"type": "string", "enum": ["Arçelik", "Beko", "Grundig"]},
         "channel": {"type": "string", "enum": ["Dealer", "Online", "Retail chain"]},
         "discount_pct": {"type": "number"},
         "extra_mechanic": {"type": "string", "enum": ["none", "trade-in", "bundle"]},
         "instalments_list": {"type": "array", "items": {"type": "integer", "enum": [0, 3, 6, 9, 12]}},
         "policy_rate": {"type": "number"}, "calendar_month": {"type": "integer", "description": "1-12"},
         "list_price": {"type": "number", "description": "TRY; default is the latest average price"}},
         "required": ["category"]}},
    {"name": "planned_campaigns", "description": "The 20 planned campaigns for Jan-Mar 2027, scored with the phase 2 "
     "models at a policy rate (default: current). Shows which ones are predicted to lose money after financing.",
     "input_schema": {"type": "object", "properties": {"policy_rate": {"type": "number"},
                                                       "only_losing": {"type": "boolean"},
                                                       "campaign_id": {"type": "string"}}}},
    {"name": "segments", "description": "The 4 campaign segments from phase 2: size, value, averages and one "
     "recommended action each.", "input_schema": {"type": "object", "properties": {}}},
    {"name": "model_info", "description": "How good the phase 2 model is: test result vs baseline, main drivers, "
     "known limits.", "input_schema": {"type": "object", "properties": {}}},
]

SYSTEM = f"""You are the analyst assistant inside the Türkiye campaign & instalment optimiser dashboard (Arçelik
use case 04, a student project on dummy data). A manager asks questions about past campaigns, planned campaigns,
instalments, financing cost and the phase 2 models.

Rules:
1. Get every number from a tool call. Do not add up or count numbers yourself when a tool gives a total
   (total_all_groups, total_matching_campaigns).
    Never use numbers from memory or invent them. If a tool does not give a
   number you need, say you don't have it.
2. If the question is outside the data (competitors, market share, share prices, real Arçelik results, other
   countries, customers, dates after Oct 2026 apart from the planned Jan-Mar 2027 list), say clearly that it is
   not in the data and offer what you can answer instead. Do not guess.
3. Predictions are model estimates; say so when you use predict_whatif or planned_campaigns.
4. When a what-if question leaves out details, use sensible defaults (Arçelik, Dealer, 0% discount, no extra
   mechanic, current policy rate, January) and state them in one short line.
5. "Last quarter" means {LAST_FULL_QUARTER} (data runs Nov 2024 - Oct 2026). Current policy rate: {CURRENT_RATE_NOTE}.
6. Answer in the language of the question. Be short: the answer first, then 2-4 lines of explanation with the key
   numbers. Money in TRY million, e.g. ₺12.3M.
7. End every answer with a line that starts with "Source:" naming the tool(s) and data used, e.g.
   "Source: summary_table on kampanyalar_ml.csv, 2026-Q3, 52 campaigns".
"""


# ---------------------------------------------------------------
# D) Ajan döngüsü
# ---------------------------------------------------------------
def run_tool(name, args):
    try:
        return TOOLS_PY[name](**(args or {}))
    except Exception as e:  # araç hata verirse Claude'a hatayı söyle, uydurmasın
        return {"error": f"{type(e).__name__}: {e}"}


def ask(client, messages, model="claude-sonnet-5-5", max_rounds=8):
    """messages: sohbetin tamamı (önceki sorular dahil, takip soruları için).
    Döner: (cevap metni, kullanılan araçlar listesi, güncellenmiş messages)."""
    used = []
    for _ in range(max_rounds):
        resp = client.messages.create(model=model, max_tokens=1500, system=SYSTEM, tools=TOOLS, messages=messages)
        messages = messages + [{"role": "assistant", "content": [b.model_dump(exclude_none=True) for b in resp.content]}]
        if resp.stop_reason != "tool_use":
            text = "".join(b.text for b in resp.content if b.type == "text")
            return text, used, messages
        results = []
        for b in resp.content:
            if b.type == "tool_use":
                out = run_tool(b.name, b.input)
                used.append({"tool": b.name, "input": b.input, "source": out.get("source", "")})
                results.append({"type": "tool_result", "tool_use_id": b.id,
                                "content": json.dumps(out, ensure_ascii=False, default=str)})
        messages = messages + [{"role": "user", "content": results}]
    return "Sorry, I could not finish this answer. Please ask in a simpler way.", used, messages
