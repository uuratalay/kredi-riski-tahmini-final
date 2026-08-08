"""
Kredi Riski Tahmini - Uctan Uca Makine Ogrenmesi Projesi
==========================================================

Problem Turu: SINIFLANDIRMA (ikili siniflandirma)

Amac:
    Bir bankanin kredi basvurusu verilerine dayanarak, bir musterinin
    kredisini geri odemede temerrude dusup dusmeyecegini (default)
    tahmin eden uctan uca bir makine ogrenmesi projesi gelistirmek.
    Akis: veri inceleme -> eksik deger / aykiri deger analizi ->
    encoding -> olcekleme -> ozellik muhendisligi (2+) -> ozellik
    secimi -> train/validation/test bolme -> 3+ model egitimi ->
    validation karsilastirmasi -> GridSearch ile hiperparametre
    ayarlama -> test degerlendirmesi -> yorum + feature importance
    (bonus aciklanabilirlik).

Veri Seti:
    Ders kapsaminda paylasilan hazir bir veri seti bulunmadigi icin,
    gercekci varsayimlara dayanan 600 satirlik SENTETIK bir kredi
    basvurusu veri seti uretilmistir (create_dataset fonksiyonu).
    Sutunlar: yas, aylik_gelir, kredi_notu, calisma_yili,
    mevcut_borc, kredi_tutari, egitim_durumu, medeni_durum,
    ev_sahipligi, default (hedef degisken: 0 = odedi, 1 = temerrut)

Kullanilan kutuphaneler:
    - pandas, numpy       : veri olusturma / manipulasyon
    - scikit-learn          : on isleme, modelleme, GridSearchCV, metrikler

Calistirma adimlari:
    1. (Opsiyonel) Sanal ortam: python -m venv venv && source venv/bin/activate
    2. Bagimliliklari kur:      pip install -r requirements.txt
    3. Scripti calistir:        python credit_risk_prediction.py
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

RANDOM_STATE = 42


# ---------------------------------------------------------------------------
# 1) Veri setinin olusturulmasi
# ---------------------------------------------------------------------------
def create_dataset(n=600, seed=RANDOM_STATE):
    """600 satirlik sentetik kredi basvurusu veri seti uretir.

    default (temerrut) olasiligi; dusuk kredi notu, yuksek mevcut borc,
    yuksek kredi_tutari/gelir orani ile pozitif iliskili olacak sekilde
    kurgulanmistir. Boylece modellerin ogrenebilecegi anlamli bir sinyal
    ve gercekci bir siniflandirma problemi olusur.
    """
    rng = np.random.default_rng(seed)

    yas = rng.integers(21, 65, size=n)
    aylik_gelir = rng.normal(loc=18000, scale=7000, size=n).clip(3000, 60000).round(0)
    kredi_notu = rng.normal(loc=650, scale=90, size=n).clip(300, 900).round(0)
    calisma_yili = rng.integers(0, 35, size=n)
    mevcut_borc = rng.exponential(scale=8000, size=n).round(0)
    kredi_tutari = rng.normal(loc=40000, scale=20000, size=n).clip(2000, 150000).round(0)
    egitim_durumu = rng.choice(["Lise", "Lisans", "Yuksek Lisans", "Doktora"],
                                size=n, p=[0.3, 0.45, 0.2, 0.05])
    medeni_durum = rng.choice(["Bekar", "Evli", "Bosanmis"], size=n, p=[0.45, 0.45, 0.1])
    ev_sahipligi = rng.choice(["Kira", "Ev Sahibi", "Aile Yaninda"], size=n, p=[0.4, 0.4, 0.2])

    # Eksik deger simulasyonu (aylik_gelir ve kredi_notu sutunlarinda)
    missing_idx_gelir = rng.choice(n, size=int(n * 0.05), replace=False)
    aylik_gelir[missing_idx_gelir] = np.nan
    missing_idx_kn = rng.choice(n, size=int(n * 0.03), replace=False)
    kredi_notu[missing_idx_kn] = np.nan

    # Aykiri deger simulasyonu (birkac asiri yuksek kredi_tutari degeri)
    outlier_idx = rng.choice(n, size=5, replace=False)
    kredi_tutari[outlier_idx] = rng.uniform(300000, 500000, size=5).round(0)

    # borc_gelir_orani (default olasiligini hesaplamak icin yardimci)
    borc_gelir_orani_tmp = mevcut_borc / np.nan_to_num(aylik_gelir, nan=18000)
    kredi_gelir_orani_tmp = kredi_tutari / np.nan_to_num(aylik_gelir, nan=18000)

    skor = (
        -0.010 * (np.nan_to_num(kredi_notu, nan=650) - 650)
        + 0.9 * borc_gelir_orani_tmp
        + 0.15 * kredi_gelir_orani_tmp
        - 0.03 * calisma_yili
        + rng.normal(0, 1.2, size=n)
    )
    default_prob = 1 / (1 + np.exp(-skor + 1.0))
    default = (rng.random(n) < default_prob).astype(int)

    df = pd.DataFrame({
        "yas": yas,
        "aylik_gelir": aylik_gelir,
        "kredi_notu": kredi_notu,
        "calisma_yili": calisma_yili,
        "mevcut_borc": mevcut_borc,
        "kredi_tutari": kredi_tutari,
        "egitim_durumu": egitim_durumu,
        "medeni_durum": medeni_durum,
        "ev_sahipligi": ev_sahipligi,
        "default": default,
    })
    return df


# ---------------------------------------------------------------------------
# 2) Veri inceleme
# ---------------------------------------------------------------------------
def explore_data(df):
    print("=" * 70)
    print("PROBLEM TURU: Ikili Siniflandirma (default: 0 = odedi, 1 = temerrut)")
    print("=" * 70)

    print("\nVeri seti ilk 5 satir:")
    print(df.head())

    print("\nSatir/Sutun sayisi:", df.shape)

    print("\nVeri tipleri:")
    print(df.dtypes)

    print("\nTemel istatistikler (sayisal sutunlar):")
    print(df.describe())

    print("\nHedef degisken (default) dagilimi:")
    print(df["default"].value_counts())
    print(df["default"].value_counts(normalize=True).round(3))

    print("\nEksik deger sayilari:")
    print(df.isna().sum())


# ---------------------------------------------------------------------------
# 3) Eksik deger doldurma
# ---------------------------------------------------------------------------
def handle_missing_values(df):
    df = df.copy()
    # Sayisal sutunlardaki eksikler medyan ile dolduruluyor
    # (aykiri degerlere karsi ortalamadan daha dayanikli)
    for col in ["aylik_gelir", "kredi_notu"]:
        medyan = df[col].median()
        df[col] = df[col].fillna(medyan)
    return df


# ---------------------------------------------------------------------------
# 4) Aykiri deger analizi
# ---------------------------------------------------------------------------
def handle_outliers(df):
    """kredi_tutari sutunundaki asiri aykiri degerleri IQR yontemiyle sinirlar (capping).

    Silme yerine sinirlama tercih edildi; boylece bu ornekler bilgi
    kaybina yol acmadan veri setinde kalmaya devam ediyor.
    """
    df = df.copy()
    q1 = df["kredi_tutari"].quantile(0.25)
    q3 = df["kredi_tutari"].quantile(0.75)
    iqr = q3 - q1
    ust_sinir = q3 + 1.5 * iqr

    n_aykiri = (df["kredi_tutari"] > ust_sinir).sum()
    print(f"\nIQR yontemiyle tespit edilen aykiri deger sayisi (kredi_tutari): {n_aykiri}")
    print(f"Ust sinir: {ust_sinir:.0f} -> bu sinirin uzerindeki degerler sinirlandirilacak (capping)")

    df["kredi_tutari"] = df["kredi_tutari"].clip(upper=ust_sinir)
    return df


# ---------------------------------------------------------------------------
# 5) Ozellik muhendisligi
# ---------------------------------------------------------------------------
def engineer_features(df):
    df = df.copy()

    # borc_gelir_orani: mevcut borcun aylik gelire orani (klasik kredi riski ozniteligi)
    df["borc_gelir_orani"] = (df["mevcut_borc"] / df["aylik_gelir"]).round(3)

    # kredi_gelir_orani: talep edilen kredi tutarinin aylik gelire orani
    df["kredi_gelir_orani"] = (df["kredi_tutari"] / df["aylik_gelir"]).round(3)

    # kredi_notu_grubu: kredi notuna gore kategorik risk grubu
    df["kredi_notu_grubu"] = pd.cut(
        df["kredi_notu"],
        bins=[0, 580, 670, 740, 900],
        labels=["zayif", "orta", "iyi", "cok_iyi"],
    )

    return df


# ---------------------------------------------------------------------------
# 6) Kategorik kodlama + hedef/oznitelik ayrimi
# ---------------------------------------------------------------------------
def preprocess_features(df):
    df = df.copy()

    kategorik_kolonlar = ["egitim_durumu", "medeni_durum", "ev_sahipligi", "kredi_notu_grubu"]
    df = pd.get_dummies(df, columns=kategorik_kolonlar, drop_first=True)

    y = df["default"]
    X = df.drop(columns=["default"])
    return X, y


# ---------------------------------------------------------------------------
# 7) Ozellik secimi (korelasyon tabanli)
# ---------------------------------------------------------------------------
def select_features(X, y, top_k=10):
    """Hedef degiskenle mutlak korelasyonu en yuksek top_k ozniteligi secer.

    Basit ve yorumlanabilir bir yaklasim olan korelasyon tabanli secim
    kullanildi; boylece modele gurultu yaratabilecek dusuk iliskili
    degiskenler elenmis olur.
    """
    corr = X.corrwith(y).abs().sort_values(ascending=False)
    print("\nOznitelik - hedef degisken korelasyonlari (mutlak deger, buyukten kucuge):")
    print(corr.round(3))

    secilen = corr.head(top_k).index.tolist()
    print(f"\nSecilen {len(secilen)} oznitelik: {secilen}")
    return X[secilen]


# ---------------------------------------------------------------------------
# 8) Ana akis
# ---------------------------------------------------------------------------
def main():
    df = create_dataset()
    explore_data(df)

    df = handle_missing_values(df)
    df = handle_outliers(df)
    df = engineer_features(df)

    print("\nOn isleme + ozellik muhendisligi sonrasi ilk 5 satir:")
    print(df.head())

    X_full, y = preprocess_features(df)
    X = select_features(X_full, y, top_k=10)

    # --- train / validation / test bolme (stratify ile) ---
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.4, stratify=y, random_state=RANDOM_STATE
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=RANDOM_STATE
    )

    print(f"\nTrain: {X_train.shape[0]} satir | "
          f"Validation: {X_val.shape[0]} satir | "
          f"Test: {X_test.shape[0]} satir")

    # --- olcekleme ---
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    # --- modeller (en az 3) ---
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "KNN": KNeighborsClassifier(n_neighbors=9),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=6, random_state=RANDOM_STATE),
        "SVM (RBF)": SVC(kernel="rbf", probability=False, random_state=RANDOM_STATE),
    }

    print("\n" + "=" * 70)
    print("VALIDATION PERFORMANS KARSILASTIRMASI")
    print("=" * 70)

    val_scores = {}
    for name, model in models.items():
        model.fit(X_train_scaled, y_train)
        y_val_pred = model.predict(X_val_scaled)

        acc = accuracy_score(y_val, y_val_pred)
        prec = precision_score(y_val, y_val_pred, zero_division=0)
        rec = recall_score(y_val, y_val_pred, zero_division=0)
        f1 = f1_score(y_val, y_val_pred, zero_division=0)

        val_scores[name] = {"model": model, "f1": f1, "accuracy": acc}

        print(f"\n{name}")
        print(f"  Accuracy : {acc:.3f}")
        print(f"  Precision: {prec:.3f}")
        print(f"  Recall   : {rec:.3f}")
        print(f"  F1-score : {f1:.3f}")

    # --- en iyi modeli F1-score'a gore sec ---
    best_name = max(val_scores, key=lambda k: val_scores[k]["f1"])
    print("\n" + "=" * 70)
    print(f"HIPERPARAMETRE AYARLAMASI ICIN SECILEN MODEL: {best_name}")
    print("=" * 70)

    # --- hiperparametre ayarlama (GridSearchCV) ---
    param_grids = {
        "Logistic Regression": {"C": [0.01, 0.1, 1, 10]},
        "KNN": {"n_neighbors": [3, 5, 7, 9, 11, 15]},
        "Decision Tree": {"max_depth": [3, 4, 5, 6, 8, None],
                           "min_samples_leaf": [1, 3, 5]},
        "Random Forest": {"n_estimators": [100, 200, 300],
                           "max_depth": [4, 6, 8, None]},
        "SVM (RBF)": {"C": [0.1, 1, 10], "gamma": ["scale", "auto"]},
    }
    base_model = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "KNN": KNeighborsClassifier(),
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(random_state=RANDOM_STATE),
        "SVM (RBF)": SVC(kernel="rbf", random_state=RANDOM_STATE),
    }[best_name]

    grid = GridSearchCV(base_model, param_grids[best_name], scoring="f1", cv=5, n_jobs=-1)
    grid.fit(X_train_scaled, y_train)

    print(f"\nEn iyi hiperparametreler: {grid.best_params_}")
    print(f"CV F1-score (train uzerinde 5-fold): {grid.best_score_:.3f}")

    best_model = grid.best_estimator_

    # Ayarlanmis modelin validation seti uzerinde tekrar dogrulanmasi
    y_val_pred_tuned = best_model.predict(X_val_scaled)
    print(f"Ayarlanmis model - validation F1-score: {f1_score(y_val, y_val_pred_tuned, zero_division=0):.3f}")

    # --- test seti degerlendirmesi ---
    y_test_pred = best_model.predict(X_test_scaled)

    acc = accuracy_score(y_test, y_test_pred)
    prec = precision_score(y_test, y_test_pred, zero_division=0)
    rec = recall_score(y_test, y_test_pred, zero_division=0)
    f1 = f1_score(y_test, y_test_pred, zero_division=0)
    cm = confusion_matrix(y_test, y_test_pred)

    print("\n" + "=" * 70)
    print(f"TEST SETI SONUCLARI ({best_name}, ayarlanmis hiperparametrelerle)")
    print("=" * 70)
    print(f"Test Accuracy : {acc:.3f}")
    print(f"Test Precision: {prec:.3f}")
    print(f"Test Recall   : {rec:.3f}")
    print(f"Test F1-score : {f1:.3f}")
    print("\nConfusion Matrix (satir: gercek, sutun: tahmin):")
    print(cm)

    # --- bonus: aciklanabilirlik (feature importance / katsayi yorumu) ---
    print("\n" + "=" * 70)
    print("BONUS - ACIKLANABILIRLIK")
    print("=" * 70)
    if hasattr(best_model, "feature_importances_"):
        importances = pd.Series(best_model.feature_importances_, index=X.columns)
        importances = importances.sort_values(ascending=False)
        print("Feature importance (buyukten kucuge):")
        print(importances.round(3))
    elif hasattr(best_model, "coef_"):
        katsayilar = pd.Series(best_model.coef_[0], index=X.columns)
        katsayilar = katsayilar.sort_values(key=np.abs, ascending=False)
        print("Katsayilar (mutlak buyuklukten kucuge - pozitif katsayi default riskini artirir):")
        print(katsayilar.round(3))
    else:
        print(f"{best_name} icin dogrudan bir feature importance / katsayi ciktisi yoktur "
              f"(orn. KNN, SVM-RBF); model karari komsuluk/kernel uzayinda verilir.")

    # --- kisa yorum ---
    print("\n" + "=" * 70)
    print("SONUC YORUMU")
    print("=" * 70)
    sorted_models = sorted(val_scores.items(), key=lambda kv: kv[1]["f1"], reverse=True)
    ranking = ", ".join(f"{name} (F1={info['f1']:.3f})" for name, info in sorted_models)
    print(f"Validation F1-score siralamasi (ayarlama oncesi): {ranking}")
    print(
        f"\nEn iyi performansi (hiperparametre ayarlamasi sonrasi) '{best_name}' "
        f"gosterdi ve test setinde F1-score={f1:.3f}, accuracy={acc:.3f} elde etti. "
        f"borc_gelir_orani ve kredi_gelir_orani gibi turetilmis oranlar ile "
        f"kredi_notu, default riskini aciklamada onemli degiskenler olarak one "
        f"cikti (yukaridaki feature importance / katsayi ciktisina bakiniz). "
        f"Modelin sinirliliklari: veri sentetik oldugu icin gercek dunya "
        f"kredi verisindeki daha karmasik, dogrusal olmayan iliskileri ve "
        f"nadir-ama-kritik dolandiricilik oruntulerini tam yansitmiyor "
        f"olabilir; ayrica siniflar dengesiz oldugundan (default oram "
        f"~%{y.mean()*100:.0f}) accuracy tek basina yaniltici olabilecegi "
        f"icin model secimi F1-score uzerinden yapilmistir."
    )


if __name__ == "__main__":
    main()
