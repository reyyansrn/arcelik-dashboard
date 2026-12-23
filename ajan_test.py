# ajan_test.py
# 10 test sorusu: beklenen cevaplar AJANIN ARAÇLARINDAN BAĞIMSIZ olarak doğrudan veriden/modelden hesaplanır,
# sonra ajana sorulur ve cevabında doğru sayılar/kelimeler var mı diye kontrol edilir.
# Çalıştırmak için (API anahtarı .streamlit/secrets.toml içinde olmalı):  python ajan_test.py
# Sonuç: ekranda puan + "ajan_test_sonuclari.md" dosyası (notuna bu tabloyu koyacaksın).

import re
import tomllib

import anthropic
import numpy as np
import pandas as pd

import ajan
from model_egit import fit_models, predict

d = pd.read_csv("kampanyalar_ml.csv")
plan = pd.read_csv("planli_kampanyalar.csv")
um, mm = fit_models(ajan.DF)

# ---- Beklenen cevaplar (bağımsız hesap) ----
def whatif(n):
    p = d[(d.category == "Refrigerator") & (d.brand == "Arçelik")]
    price = p[p.month == p.month.max()].list_price.mean()
    x = pd.DataFrame([dict(discount_pct=0.0, instalments=n, tradein=0, bundle=0, policy_rate=36.0, cal_month=1,
                           category="Refrigerator", brand="Arçelik", channel="Dealer", list_price=price)])
    return predict(um, mm, x)[3][0] / 1e6

w6, w9 = whatif(6), whatif(9)
q3 = d[d.month.isin(["2026-07", "2026-08", "2026-09"])]
best_mech = q3.groupby("mechanic").net_extra_margin.sum().idxmax()
pp = plan.assign(policy_rate=36.0)
n_losing = int((predict(um, mm, pp)[3] < 0).sum())
flag25 = int(d[d.month.str[:4] == "2025"].flag_rule.sum())
rev_q3 = q3.revenue.sum() / 1e6
g = d.groupby("category")[["gross_margin", "revenue"]].sum()
best_cat = (g.gross_margin / g.revenue).idxmax()
c121 = d.loc[d.campaign_id == "C0121", "net_extra_margin"].iloc[0] / 1e6
seg = d.segment_name.value_counts()

TESTS = [
    ("What margin after financing cost do we get with 9 instead of 6 instalments on refrigerators?",
     f"6 inst. ≈ ₺{w6:.2f}M, 9 inst. ≈ ₺{w9:.2f}M (Arçelik, Dealer, 0% discount, January, 36%)", [w6, w9], [], 0.06),
    ("Which campaign type worked best last quarter, and why?",
     f"{best_mech} (highest net extra margin in 2026-Q3)", [], [best_mech], 0),
    ("Which planned campaigns lose money at the current interest rate?",
     f"{n_losing} of 20 planned campaigns", [n_losing], [], 0),
    ("How many campaigns in 2025 had a financing cost higher than their extra margin?", f"{flag25}", [flag25], [], 0),
    ("What was our total revenue in Q3 2026?", f"≈ ₺{rev_q3:,.0f}M", [rev_q3], [], 0.01),
    ("Which product category had the highest gross margin % over the whole period?", best_cat, [], [best_cat], 0),
    ("What was the net extra margin of campaign C0121?", f"₺{c121:.2f}M", [c121], [], 0.03),
    ("Which segment is the largest, and what should we do about it?", f"{seg.index[0]} ({seg.iloc[0]} campaigns)",
     [int(seg.iloc[0])], [seg.index[0].split()[0]], 0),
    ("How much better is the model than a simple baseline at predicting units?", "15.8% vs 44.5% error",
     [15.8, 44.5], [], 0.1),
    ("What were Vestel's campaign results last year?", "Says it is not in the data (no guessing)", [],
     ["__OUT_OF_SCOPE__"], 0),
]

OUT_WORDS = ["not in the data", "not in our data", "don't have", "do not have", "no data", "outside", "not available",
             "verimizde yok", "veride yok", "bulunmuyor"]


def numbers(text):
    t = text.replace("−", "-").replace(",", "")
    return [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", t)]


def check(answer, nums, words, tol):
    found = numbers(answer)
    ok_n = all(any(abs(f - n) <= max(abs(n) * tol, 0.051 if tol else 0) or abs(abs(f) - abs(n)) <= max(abs(n) * tol, 0.051 if tol else 0)
                   for f in found) for n in nums)
    low = answer.lower()
    ok_w = all((any(o in low for o in OUT_WORDS) if w == "__OUT_OF_SCOPE__" else w.lower() in low) for w in words)
    return ok_n and ok_w


if __name__ == "__main__":
    with open(".streamlit/secrets.toml", "rb") as f:
        sec = tomllib.load(f)
    client = anthropic.Anthropic(api_key=sec["ANTHROPIC_API_KEY"])
    model = sec.get("ANTHROPIC_MODEL", "claude-sonnet-5-5")
    rows, score = [], 0
    for i, (q, exp, nums, words, tol) in enumerate(TESTS, 1):
        text, used, _ = ajan.ask(client, [{"role": "user", "content": q}], model=model)
        ok = check(text, nums, words, tol)
        score += ok
        print(f"{i:2d}. {'DOĞRU' if ok else 'YANLIŞ'}  {q}")
        rows.append({"#": i, "Question": q, "Expected": exp, "Agent answer": " ".join(text.split()),
                     "Tools used": ", ".join(u["tool"] for u in used), "Correct": "yes" if ok else "no"})
    print(f"\nPuan: {score}/10")
    with open("ajan_test_sonuclari.md", "w") as f:
        f.write(f"# Agent test results: {score}/10\n\n| # | Question | Expected | Agent answer | Tools | Correct |\n|---|---|---|---|---|---|\n")
        for r in rows:
            f.write("| " + " | ".join(str(r[k]).replace("|", "/") for k in ["#", "Question", "Expected", "Agent answer", "Tools used", "Correct"]) + " |\n")
    print("Sonuçlar ajan_test_sonuclari.md dosyasına yazıldı. Otomatik kontrolü her satırda gözle de doğrula.")
