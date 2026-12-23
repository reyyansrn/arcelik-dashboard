# veri_olustur.py
# Bu dosya sahte (dummy) kampanya verisini üretir ve "kampanyalar.csv" olarak kaydeder.
# Sadece bir kere çalıştırman yeterli:  python veri_olustur.py

import numpy as np
import pandas as pd

rng = np.random.default_rng(42)  # 42 = sabit tohum, her çalıştırmada aynı veri çıkar

# ---------------------------------------------------------------
# 1) TCMB politika faizi (bir haftalık repo), her ayın BAŞINDA geçerli olan oran, %
#    Kaynak: tcmb.gov.tr > Para Politikası > Merkez Bankası Faiz Oranları
# ---------------------------------------------------------------
policy_rate = {
    "2024-11": 50.0, "2024-12": 50.0, "2025-01": 47.5, "2025-02": 45.0,
    "2025-03": 45.0, "2025-04": 42.5, "2025-05": 46.0, "2025-06": 46.0,
    "2025-07": 46.0, "2025-08": 43.0, "2025-09": 43.0, "2025-10": 40.5,
    "2025-11": 39.5, "2025-12": 39.5, "2026-01": 38.0, "2026-02": 37.0,
    "2026-03": 37.0, "2026-04": 37.0, "2026-05": 37.0, "2026-06": 37.0,
    "2026-07": 37.0, "2026-08": 37.0, "2026-09": 37.0, "2026-10": 37.0,
}
months = list(policy_rate.keys())

# ---------------------------------------------------------------
# 2) Varsayımlar
# ---------------------------------------------------------------
BANK_SPREAD = 5.0  # finansman faizi = politika faizi + 5 puan
categories = {  # kategori: (Kasım 2024 liste fiyatı TL, baz adet)
    "Refrigerator": (35000, 4000), "Washing machine": (22000, 4500),
    "Dishwasher": (20000, 3000), "Oven": (15000, 2500),
    "Air conditioner": (28000, 3000), "TV": (25000, 3500),
}
brands = {"Arçelik": (1.00, 1.0), "Beko": (0.85, 0.9), "Grundig": (0.95, 0.4)}  # (fiyat, adet katsayısı)
channels = {"Dealer": 1.0, "Retail chain": 0.6, "Online": 0.4}
MONTHLY_INFLATION = 0.023  # fiyatlar her ay ~%2,3 artıyor

rows = []
cid = 0
for m_idx, month in enumerate(months):
    n_campaigns = rng.integers(14, 21)  # her ay 14-20 kampanya
    for _ in range(n_campaigns):
        cid += 1
        cat = rng.choice(list(categories))
        brand = rng.choice(list(brands), p=[0.5, 0.35, 0.15])
        channel = rng.choice(list(channels), p=[0.5, 0.3, 0.2])
        mechanic = rng.choice(["Instalment", "Trade-in", "Bundle", "Discount"], p=[0.4, 0.2, 0.15, 0.25])

        # Mekaniğe göre indirim, taksit, takas bonusu, hediye maliyeti
        if mechanic == "Instalment":
            discount = rng.choice([0, 0.02, 0.03, 0.05]); inst = int(rng.choice([6, 9, 12]))
        elif mechanic == "Trade-in":
            discount = rng.choice([0.03, 0.05, 0.08]); inst = int(rng.choice([0, 3, 6]))
        elif mechanic == "Bundle":
            discount = rng.choice([0.05, 0.08, 0.10]); inst = int(rng.choice([0, 3]))
        else:
            discount = rng.choice([0.05, 0.10, 0.12, 0.15]); inst = int(rng.choice([0, 3]))

        base_price, base_units = categories[cat]
        price_k, units_k = brands[brand]
        list_price = round(base_price * price_k * (1 + MONTHLY_INFLATION) ** m_idx * rng.uniform(0.9, 1.1), -1)
        unit_cost = round(list_price * rng.uniform(0.70, 0.78), -1)
        net_price = round(list_price * (1 - discount), -1)
        tradein_bonus = round(list_price * rng.uniform(0.05, 0.10), -1) if mechanic == "Trade-in" else 0
        bundle_cost = round(list_price * rng.uniform(0.04, 0.07), -1) if mechanic == "Bundle" else 0

        # Mevsimsellik: klima yazın, Kasım'da "Efsane Cuma"
        cal_month = int(month[5:])
        season = 1.0
        if cat == "Air conditioner":
            season = 2.0 if cal_month in (5, 6, 7, 8) else 0.5
        if cal_month == 11:
            season *= 1.3

        p_rate = policy_rate[month]

        # GERÇEK İLİŞKİLER (model bunları bulmalı):
        # (a) faiz yüksekken talep düşer: politika faizi %37'nin her 1 puan üstü baz talebi %1 azaltır
        rate_factor = 1 - 0.01 * (p_rate - 37)
        baseline_units = int(base_units * units_k * channels[channel] * season * rate_factor * rng.uniform(0.85, 1.15))
        # (b) indirim satışı artırır (her 1 puan indirim ~%3,5 artış)
        # (c) taksit satışı artırır ve faiz yüksekken daha çok işe yarar (vade farksız taksit daha değerli)
        # (d) takas (trade-in) +%18, hediye paketi (bundle) +%12
        lift = 3.5 * discount + 0.05 * inst * (p_rate / 40) + (0.18 if mechanic == "Trade-in" else 0) \
            + (0.12 if mechanic == "Bundle" else 0) + rng.normal(0, 0.05)
        lift = max(lift, -0.05)
        units = int(baseline_units * (1 + lift))

        revenue = units * net_price
        promo_cost = units * (tradein_bonus + bundle_cost)
        gross_margin = units * (net_price - unit_cost) - promo_cost
        baseline_margin = baseline_units * (list_price - unit_cost)
        extra_margin = gross_margin - baseline_margin

        fin_rate = p_rate + BANK_SPREAD
        financed_share = 0.0 if inst == 0 else min(0.9, 0.5 + 0.03 * inst + rng.normal(0, 0.03))
        arcelik_share = 0.0 if inst == 0 else rng.uniform(0.3, 0.6)  # finansman maliyetinin Arçelik'in üstlendiği kısmı
        financing_cost = revenue * financed_share * (fin_rate / 100 / 12) * (inst + 1) / 2 * arcelik_share

        day = int(rng.integers(1, 20))
        start = pd.Timestamp(f"{month}-{day:02d}")
        end = start + pd.Timedelta(days=int(rng.choice([7, 10, 14, 21])))
        name = f"{brand} {cat} – " + {
            "Instalment": f"{inst} interest-free instalments",
            "Trade-in": "Trade in your old one",
            "Bundle": "Buy & get a gift",
            "Discount": f"{int(discount * 100)}% off",
        }[mechanic]

        rows.append(dict(
            campaign_id=f"C{cid:04d}", campaign_name=name, start_date=start.date(), end_date=end.date(),
            month=month, cal_month=cal_month, brand=brand, category=cat, channel=channel, mechanic=mechanic,
            tradein=int(mechanic == "Trade-in"), bundle=int(mechanic == "Bundle"), discount_pct=round(discount * 100, 1), instalments=inst, list_price=list_price,
            net_price=net_price, unit_cost=unit_cost, tradein_bonus=tradein_bonus, bundle_cost=bundle_cost,
            baseline_units=baseline_units, units=units, revenue=round(revenue),
            promo_cost=round(promo_cost), gross_margin=round(gross_margin),
            baseline_margin=round(baseline_margin), extra_margin=round(extra_margin),
            policy_rate=p_rate, financing_rate=fin_rate, financed_share=round(financed_share, 2),
            arcelik_share=round(arcelik_share, 2), financing_cost=round(financing_cost),
            net_extra_margin=round(extra_margin - financing_cost),
        ))

df = pd.DataFrame(rows)
df.to_csv("kampanyalar.csv", index=False)
print(f"Hazır! {len(df)} kampanya 'kampanyalar.csv' dosyasına yazıldı.")

# ---------------------------------------------------------------
# 3) Faz 3: PLANLANAN kampanyalar (Ocak-Mart 2027). Sonuçları henüz yok;
#    ajan bunları faz 2 modeliyle tahmin edip "para kaybeder mi?" sorusunu cevaplıyor.
#    Ayrı bir tohum kullanıyoruz, böylece kampanyalar.csv aynen kalıyor.
# ---------------------------------------------------------------
prng = np.random.default_rng(2027)
plan = []
for i, month in enumerate(["2027-01"] * 7 + ["2027-02"] * 7 + ["2027-03"] * 6):
    m_idx = len(months) + int(month[5:]) + 1          # Kasım 2024'ten bu yana kaçıncı ay
    cat = prng.choice(list(categories)); brand = prng.choice(list(brands), p=[0.5, 0.35, 0.15])
    channel = prng.choice(list(channels), p=[0.5, 0.3, 0.2])
    mechanic = prng.choice(["Instalment", "Trade-in", "Bundle", "Discount"], p=[0.45, 0.2, 0.15, 0.2])
    if mechanic == "Instalment":
        discount = prng.choice([0, 0.02, 0.03, 0.05]); inst = int(prng.choice([6, 9, 12]))
    elif mechanic == "Trade-in":
        discount = prng.choice([0.03, 0.05]); inst = int(prng.choice([0, 3, 6]))
    elif mechanic == "Bundle":
        discount = prng.choice([0.05, 0.08]); inst = int(prng.choice([0, 3]))
    else:
        discount = prng.choice([0.05, 0.10, 0.12]); inst = int(prng.choice([0, 3]))
    base_price, _ = categories[cat]
    list_price = round(base_price * brands[brand][0] * (1 + MONTHLY_INFLATION) ** m_idx * prng.uniform(0.95, 1.05), -1)
    name = f"{brand} {cat} – " + {"Instalment": f"{inst} interest-free instalments", "Trade-in": "Trade in your old one",
                                  "Bundle": "Buy & get a gift", "Discount": f"{int(discount * 100)}% off"}[mechanic]
    plan.append(dict(campaign_id=f"P{i + 1:03d}", campaign_name=name, planned_month=month, cal_month=int(month[5:]),
                     brand=brand, category=cat, channel=channel, mechanic=mechanic,
                     tradein=int(mechanic == "Trade-in"), bundle=int(mechanic == "Bundle"),
                     discount_pct=round(discount * 100, 1), instalments=inst, list_price=list_price))
pd.DataFrame(plan).to_csv("planli_kampanyalar.csv", index=False)
print(f"Hazır! {len(plan)} planlanan kampanya 'planli_kampanyalar.csv' dosyasına yazıldı.")
