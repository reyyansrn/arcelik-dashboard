# model_egit.py
# Faz 2: makine öğrenmesi modelleri.
# Çalıştırmak için:  python model_egit.py
# Ne yapar:
#   1) Denetimli model: bir kampanyanın satış adedini ve ek marjını tahmin eder
#   2) Denetimsiz model: geçmiş kampanyaları segmentlere (kümelere) ayırır
#   3) Sonuçları "kampanyalar_ml.csv" ve "model_sonuclari.json" dosyalarına yazar (dashboard bunları okur)

import json

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ---------------------------------------------------------------
# A) Ortak parçalar (dashboard da bunları kullanıyor)
# ---------------------------------------------------------------
# Sadece kampanya BAŞLAMADAN önce bilinen sütunlar. Satış adedi, gelir, marj, finansman maliyeti
# gibi sonradan öğrenilen sütunlar burada YOK (kural 3: sonucu sızdıran sütun kullanma).
NUM_FEATURES = ["discount_pct", "instalments", "tradein", "bundle", "policy_rate", "cal_month"]
CAT_FEATURES = ["category", "brand", "channel"]
FEATURES = NUM_FEATURES + CAT_FEATURES

TEST_MONTHS = ["2026-07", "2026-08", "2026-09", "2026-10"]  # en son 4 ay: test verisi, en başta ayrılır
BANK_SPREAD = 5.0
AVG_ARCELIK_SHARE = 0.45  # finansman maliyetinin Arçelik'e düşen ortalama payı (veride %30-60)


def build_model():
    """Gradient boosting: çok sayıda küçük karar ağacının toplamı."""
    prep = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), CAT_FEATURES)],
                             remainder="passthrough")
    gbm = GradientBoostingRegressor(n_estimators=300, max_depth=3, learning_rate=0.05,
                                    subsample=0.8, random_state=0)
    return Pipeline([("prep", prep), ("gbm", gbm)])


def fit_models(train):
    """İki model: biri adet (log ölçeğinde), biri ek marj için.
    Fiyatlar enflasyonla her ay arttığı için ek marjı "liste fiyatı başına" tahmin ediyoruz
    (ek marj ÷ liste fiyatı), sonra liste fiyatıyla geri çarpıyoruz. Böylece model geçmişte
    görmediği fiyat seviyelerinde de çalışır."""
    units_model = build_model().fit(train[FEATURES], np.log(train["units"]))
    margin_model = build_model().fit(train[FEATURES], train["extra_margin"] / train["list_price"])
    return units_model, margin_model


def expected_financing(units, list_price, discount_pct, instalments, policy_rate):
    """Tahmini adet ile beklenen finansman maliyeti (faz 1 formülü, ortalama paylarla)."""
    units, list_price = np.asarray(units, float), np.asarray(list_price, float)
    inst, rate = np.asarray(instalments, float), np.asarray(policy_rate, float)
    revenue = units * list_price * (1 - np.asarray(discount_pct, float) / 100)
    financed_share = np.where(inst > 0, np.minimum(0.9, 0.5 + 0.03 * inst), 0)
    return revenue * financed_share * (rate + BANK_SPREAD) / 100 / 12 * (inst + 1) / 2 * AVG_ARCELIK_SHARE


def predict(units_model, margin_model, X):
    """Tahminler: adet, ek marj, finansman maliyeti ve finansman sonrası marj."""
    p_units = np.exp(units_model.predict(X[FEATURES]))
    p_margin = margin_model.predict(X[FEATURES]) * X["list_price"].values
    p_fin = expected_financing(p_units, X["list_price"], X["discount_pct"], X["instalments"], X["policy_rate"])
    return p_units, p_margin, p_fin, p_margin - p_fin


# Segmentleme için kullanılan sütunlar: kampanyanın mekaniği + sonuçları
SEG_FEATURES = ["discount_pct", "instalments", "promo_pct", "uplift_pct", "margin_pct", "net_margin_pct"]


def add_result_columns(df):
    df["uplift_pct"] = (df["units"] / df["baseline_units"] - 1) * 100
    df["margin_pct"] = df["gross_margin"] / df["revenue"] * 100
    df["net_margin_pct"] = df["net_extra_margin"] / df["revenue"] * 100
    df["promo_pct"] = df["promo_cost"] / df["revenue"] * 100  # takas bonusu + hediye maliyeti, gelirin %'si
    return df


# ---------------------------------------------------------------
# B) Ana program
# ---------------------------------------------------------------
if __name__ == "__main__":
    df = add_result_columns(pd.read_csv("kampanyalar.csv"))
    df["flag_rule"] = (df["instalments"] > 0) & (df["financing_cost"] > df["extra_margin"])
    results = {}

    # 1) Test verisini EN BAŞTA ayır: son 4 ay. Karıştırma (shuffle) yok.
    train = df[~df["month"].isin(TEST_MONTHS)]
    test = df[df["month"].isin(TEST_MONTHS)]
    print(f"Eğitim: {len(train)} kampanya ({train['month'].min()} - {train['month'].max()})")
    print(f"Test:   {len(test)} kampanya ({test['month'].min()} - {test['month'].max()})")

    # 2) Basit baseline: eğitim verisinde aynı kategori + mekanik + taksit grubunun ortalaması
    keys = ["category", "mechanic", "instalments"]
    avg = train.groupby(keys)[["units", "extra_margin"]].mean()
    cat_avg = train.groupby("category")[["units", "extra_margin"]].mean()
    base = test[keys].join(avg, on=keys)
    for col in ["units", "extra_margin"]:
        base[col] = base[col].fillna(test["category"].map(cat_avg[col]))
    base_fin = expected_financing(base["units"], test["list_price"], test["discount_pct"],
                                  test["instalments"], test["policy_rate"])
    base_net = base["extra_margin"] - base_fin

    # 3) Modeli SADECE eğitim verisiyle eğit, test verisinde BİR KEZ değerlendir
    units_model, margin_model = fit_models(train)
    p_units, p_margin, p_fin, p_net = predict(units_model, margin_model, test)

    inst = test["instalments"] > 0
    actual_flag = test["flag_rule"]

    def mape(a, p):
        return float(np.mean(np.abs(a - p) / a) * 100)

    results["test"] = {
        "train_months": f"{train['month'].min()} to {train['month'].max()}", "n_train": len(train),
        "test_months": f"{test['month'].min()} to {test['month'].max()}", "n_test": len(test),
        "rows": [
            {"Measure": "Units: mean absolute % error", "Baseline": mape(test["units"], base["units"]),
             "Model": mape(test["units"], p_units), "unit": "%"},
            {"Measure": "Extra margin: mean absolute error (TRY M)",
             "Baseline": mean_absolute_error(test["extra_margin"], base["extra_margin"]) / 1e6,
             "Model": mean_absolute_error(test["extra_margin"], p_margin) / 1e6, "unit": "M"},
            {"Measure": "Flag 'financing > extra margin': % correct (instalment campaigns)",
             "Baseline": float(((base_net[inst] < 0) == actual_flag[inst]).mean() * 100),
             "Model": float(((p_net[inst.values] < 0) == actual_flag[inst]).mean() * 100), "unit": "%"},
        ],
    }
    for r in results["test"]["rows"]:
        print(f"{r['Measure']}: baseline {r['Baseline']:.1f} -> model {r['Model']:.1f}")

    # 4) Ana etkenler: bir sütunu karıştırınca hata ne kadar artıyor? (permutation importance, test verisi)
    imp = permutation_importance(margin_model, test[FEATURES], test["extra_margin"] / test["list_price"],
                                 n_repeats=10, random_state=0, scoring="neg_mean_absolute_error")
    imp_u = permutation_importance(units_model, test[FEATURES], np.log(test["units"]),
                                   n_repeats=10, random_state=0, scoring="neg_mean_absolute_error")
    results["drivers"] = sorted(
        [{"Feature": f, "Extra margin model": float(imp.importances_mean[i]),
          "Units model": float(imp_u.importances_mean[i] * 100)} for i, f in enumerate(FEATURES)],
        key=lambda r: -r["Extra margin model"])

    # 5) Nerede yanılıyor? Test hatası kategori ve mekaniğe göre
    t = test.assign(pred_units=p_units, pred_extra_margin=p_margin,
                    abs_err=np.abs(test["extra_margin"] - p_margin) / 1e6,
                    units_err_pct=np.abs(test["units"] - p_units) / test["units"] * 100)
    results["errors_by"] = {
        g: t.groupby(g).agg(campaigns=("abs_err", "size"), margin_error_TRY_M=("abs_err", "mean"),
                            units_error_pct=("units_err_pct", "mean")).round(2).reset_index().to_dict("records")
        for g in ["category", "mechanic", "channel"]}
    results["worst"] = t.nlargest(10, "abs_err")[
        ["campaign_id", "campaign_name", "month", "extra_margin", "pred_extra_margin", "abs_err"]
    ].round(0).to_dict("records")

    # 6) Dashboard için tahminler: her kampanya, SADECE kendi ayından önceki kampanyalarla eğitilen
    #    modelle tahmin edilir (geçmişe bakarak tahmin, geleceği görmez). İlk 6 ay tahminsiz kalır.
    months = sorted(df["month"].unique())
    for col in ["pred_units", "pred_extra_margin", "pred_financing_cost", "pred_net"]:
        df[col] = np.nan
    for m in months[6:]:
        past, now = df[df["month"] < m], df["month"] == m
        um, mm = fit_models(past)
        pu, pm, pf, pn = predict(um, mm, df[now])
        df.loc[now, "pred_units"], df.loc[now, "pred_extra_margin"] = pu.round(), pm.round()
        df.loc[now, "pred_financing_cost"], df.loc[now, "pred_net"] = pf.round(), pn.round()
    df["flag_pred"] = (df["instalments"] > 0) & (df["pred_net"] < 0)
    print("Dashboard tahminleri hazır.")

    # 7) Denetimsiz model: K-means ile segmentler. Önce sütunları aynı ölçeğe getir.
    Xs = StandardScaler().fit_transform(df[SEG_FEATURES])
    results["k_choice"] = []
    for k in range(2, 9):
        km = KMeans(n_clusters=k, n_init=20, random_state=0).fit(Xs)
        results["k_choice"].append({"k": k, "inertia": float(km.inertia_),
                                    "silhouette": float(silhouette_score(Xs, km.labels_))})
    # K = 4: silhouette 2 ve 3'te biraz daha yüksek ama elbow 4'te kırılıyor ve 4 segmentin her biri
    # farklı bir aksiyona karşılık geliyor (iş mantığı). Bkz. dashboard'daki Model sayfası.
    K = 4
    df["segment"] = KMeans(n_clusters=K, n_init=20, random_state=0).fit_predict(Xs)

    # Segmentlere isim ver (ortalamalarına bakarak, kurala göre)
    prof = df.groupby("segment")[SEG_FEATURES].mean()
    names = {}
    names[prof["promo_pct"].idxmax()] = "Gift & trade-in"
    names[prof.drop(list(names))["discount_pct"].idxmax()] = "Deep discount"
    rest = prof.drop(list(names))
    names[rest["instalments"].idxmax()] = "Long instalments"
    names[rest["instalments"].idxmin()] = "Short instalments, light discount"
    df["segment_name"] = df["segment"].map(names)
    actions = {
        "Gift & trade-in": "Cap the trade-in bonus and gift cost (e.g. max 5% of price); use only to clear stock or win switchers.",
        "Deep discount": "Cap discounts at about 8% and offer 3-6 interest-free instalments instead.",
        "Long instalments": "Run 9-12 instalments only when the what-if shows a positive margin after financing, or ask the bank to carry more of the cost.",
        "Short instalments, light discount": "Make this the default campaign template and give it more of the budget.",
    }
    seg = df.groupby("segment_name").agg(
        campaigns=("campaign_id", "size"), revenue_TRY_M=("revenue", lambda x: x.sum() / 1e6),
        net_extra_margin_TRY_M=("net_extra_margin", lambda x: x.sum() / 1e6),
        avg_discount_pct=("discount_pct", "mean"), avg_instalments=("instalments", "mean"),
        avg_promo_pct=("promo_pct", "mean"), avg_uplift_pct=("uplift_pct", "mean"),
        avg_net_margin_pct=("net_margin_pct", "mean")).round(1).reset_index()
    seg["action"] = seg["segment_name"].map(actions)
    results["segments"] = seg.sort_values("net_extra_margin_TRY_M", ascending=False).to_dict("records")
    print(seg.drop(columns="action"))

    df.to_csv("kampanyalar_ml.csv", index=False)
    with open("model_sonuclari.json", "w") as f:
        json.dump(results, f, indent=2, default=float)
    print("Bitti! kampanyalar_ml.csv ve model_sonuclari.json yazıldı.")
