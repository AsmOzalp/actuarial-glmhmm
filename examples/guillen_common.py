"""Guillen panel örnekleri için ortak veri hazırlama ve değerlendirme yardımcıları."""

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.optimize import minimize
from scipy.special import expit, logsumexp
from scipy.stats import poisson
from sklearn.metrics import average_precision_score, roc_auc_score


STATIC = ["Age_client", "age_of_car_M", "Car_power_M",
          "Client_Seniority", "appartment"]
BASE_TERMS = STATIC + ["NClaims1_lag1", "np.log1p(Claims1_lag1)"]


def load_panel(path):
    df = pd.read_csv(path)
    required = {"PolID", "year", "Retention", "NClaims1", "Claims1", *STATIC}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV'de eksik sütunlar: {sorted(missing)}")

    if df["PolID"].isna().any():
        raise ValueError("PolID eksik değer içeriyor.")
    for col in ["year", "Retention", "NClaims1", "Claims1", *STATIC]:
        df[col] = pd.to_numeric(df[col], errors="raise")

    if not df["Retention"].isin([0, 1]).all():
        raise ValueError("Retention yalnızca 0/1 değerlerinden oluşmalı.")
    if (df["NClaims1"] < 0).any() or (df["Claims1"] < 0).any():
        raise ValueError("Hasar sayısı/tutarı negatif olamaz.")
    if not np.allclose(df["NClaims1"], np.round(df["NClaims1"])):
        raise ValueError("NClaims1 tam sayı sayım değişkeni olmalı.")
    if df.duplicated(["PolID", "year"]).any():
        raise ValueError("PolID-yıl için yinelenen satır var; önce çözümleyin.")

    df = df.sort_values(["PolID", "year"]).reset_index(drop=True)
    by_policy = df.groupby("PolID", sort=False)
    df["prev_year"] = by_policy["year"].shift(1)
    df["prev_retention"] = by_policy["Retention"].shift(1)
    df["NClaims1_lag1"] = by_policy["NClaims1"].shift(1)
    df["Claims1_lag1"] = by_policy["Claims1"].shift(1)

    # Yalnızca t-1'de kayıtlı ve poliçesi yenilenmiş olanlar t döneminde riskte.
    contiguous = df["year"].eq(df["prev_year"] + 1)
    df["at_risk"] = contiguous & df["prev_retention"].eq(1)
    df["Lapse"] = 1 - df["Retention"]
    return df


def temporal_split(df):
    years = np.sort(df["year"].unique())
    if len(years) < 2:
        raise ValueError("Zamansal eğitim/test ayrımı için en az iki yıl gerekli.")
    test_year = years[-1]
    train = df.loc[df["at_risk"] & (df["year"] < test_year)].copy()
    test = df.loc[df["at_risk"] & (df["year"] == test_year)].copy()
    if train.empty or test.empty:
        raise ValueError("Eğitim veya test risk kümesi boş.")
    if train["Lapse"].nunique() < 2:
        raise ValueError("Eğitim risk kümesinde hem lapse hem yenileme olmalı.")
    if test["Lapse"].nunique() < 2:
        raise ValueError("Test yılında AUC hesaplamak için iki sonuç sınıfı gerekli.")
    return train, test, test_year


def fit_logit(train, extra_terms=()):
    terms = BASE_TERMS + list(extra_terms)
    formula = "Lapse ~ " + " + ".join(terms)
    # Eksik kovaryatları sessizce doldurmak yerine modelden açıkça çıkar.
    needed = ["Lapse", *STATIC, "NClaims1_lag1", "Claims1_lag1", *extra_terms]
    fit_data = train.dropna(subset=needed)
    if fit_data.empty or fit_data["Lapse"].nunique() < 2:
        raise ValueError("Logit eğitimi için eksiksiz, iki sınıflı veri kalmadı.")
    result = smf.logit(formula=formula, data=fit_data).fit(disp=False, maxiter=300)
    return result


def evaluate(model, test, *, label):
    needed = ["Lapse", *STATIC, "NClaims1_lag1", "Claims1_lag1"]
    # Modelin ek terimi varsa patsy predict eksik değerleri kendi ele alır.
    prediction = model.predict(test)
    valid = prediction.notna() & test["Lapse"].notna()
    y = test.loc[valid, "Lapse"].astype(int)
    p = prediction.loc[valid]
    if y.nunique() < 2:
        raise ValueError("Değerlendirme kümesinde iki sonuç sınıfı bulunmalı.")
    print(f"{label}: n={len(y):,}, lapse={int(y.sum()):,}, "
          f"olay oranı={y.mean():.4f}, PR-AUC={average_precision_score(y, p):.4f}, "
          f"ROC-AUC={roc_auc_score(y, p):.4f}")


def _unpack(theta):
    pi0 = expit(theta[0])
    a00, a11 = expit(theta[1]), expit(theta[2])
    low = np.exp(theta[3])
    high = low + np.exp(theta[4])  # durum etiketlerini düşük/yüksek oranla sabitler
    pi = np.array([pi0, 1 - pi0])
    trans = np.array([[a00, 1 - a00], [1 - a11, a11]])
    return pi, trans, low, high


def _sequence_nll(theta, sequences):
    pi, trans, low, high = _unpack(theta)
    log_pi, log_trans = np.log(pi), np.log(trans)
    total = 0.0
    for seq in sequences:
        emission = np.column_stack([
            poisson.logpmf(seq, low),
            poisson.logpmf(seq, high),
        ])
        alpha = log_pi + emission[0]
        for t in range(1, len(seq)):
            alpha = emission[t] + logsumexp(alpha[:, None] + log_trans, axis=0)
        total -= logsumexp(alpha)
    return float(total)


def fit_poisson_hmm(train):
    sequences = [
        group["NClaims1"].to_numpy(dtype=int)
        for _, group in train.groupby("PolID", sort=False)
        if len(group)
    ]
    if not sequences:
        raise ValueError("HMM eğitimi için hasar dizisi bulunamadı.")

    start = np.array([0.0, 1.0, 1.0, np.log(0.05), np.log(0.2)])
    bounds = [(-8, 8), (-8, 8), (-8, 8), (-8, 5), (-8, 5)]
    result = minimize(_sequence_nll, start, args=(sequences,), method="L-BFGS-B",
                      bounds=bounds, options={"maxiter": 500, "ftol": 1e-9})
    if not np.isfinite(result.fun):
        raise RuntimeError(f"HMM optimizasyonu başarısız: {result.message}")
    if not result.success:
        print(f"Uyarı: HMM optimizasyonu yakınsama bildirmedi: {result.message}")

    return _unpack(result.x)


def add_filtered_hmm_lag(df, params):
    """t-1'deki filtrelenmiş yüksek-rejim posteriorunu ekler; smoothing kullanmaz."""
    pi, trans, low, high = params
    log_pi, log_trans = np.log(pi), np.log(trans)
    result = df.copy()
    filtered = np.full(len(result), np.nan)

    for _, group in result.groupby("PolID", sort=False):
        idx = group.index.to_numpy()
        seq = group["NClaims1"].to_numpy(dtype=int)
        alpha = log_pi.copy()
        for pos, count in enumerate(seq):
            emission = np.array([poisson.logpmf(count, low),
                                 poisson.logpmf(count, high)])
            if pos == 0:
                alpha = alpha + emission
            else:
                alpha = emission + logsumexp(alpha[:, None] + log_trans, axis=0)
            alpha = alpha - logsumexp(alpha)
            filtered[idx[pos]] = np.exp(alpha[1])

    result["HighRiskProb"] = filtered
    result["HighRiskProb_lag1"] = result.groupby("PolID", sort=False)["HighRiskProb"].shift(1)
    return result
