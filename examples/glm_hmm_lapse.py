import numpy as np
from scipy.stats import poisson
import statsmodels.formula.api as smf
from sklearn.metrics import roc_auc_score, roc_curve
import matplotlib.pyplot as plt

# Sayısal taşmayı önlemek için log uzayına geçilmiş parametreler
log_pi = np.log(np.clip(opt_pi, 1e-15, 1.0))
log_A = np.log(np.clip(opt_A, 1e-15, 1.0))

print("Tüm müşteriler için Latent Risk Skorları hesaplanıyor (Bu işlem birkaç saniye sürebilir)...")

# Tüm veriyi sıralayalım
df_sorted = df.sort_values(['PolID', 'year']).copy()

# Hızlı hesaplama için vektörel/liste bazlı işlemler
pol_ids = df_sorted['PolID'].values
claims = df_sorted['NClaims1'].values

# Müşterilerin veri başlangıç indekslerini bulalım
_, idx = np.unique(pol_ids, return_index=True)
# Hasarları müşteri müşteri bölelim
splits = np.split(claims, idx[1:])

high_risk_probs = []

# Tüm sekanslar üzerinde İleri-Geri algoritmasını koşturalım
for seq in splits:
    T = len(seq)
    log_B = np.zeros((T, 2))
    for t in range(T):
        log_B[t, 0] = poisson.logpmf(seq[t], opt_lambda_0)
        log_B[t, 1] = poisson.logpmf(seq[t], opt_lambda_1)
        
    result = forward_backward(log_pi, log_A, log_B)
    # Yüksek risk (State 1) posterior olasılıklarını listeye ekleyelim
    high_risk_probs.extend(result.state_probabilities[:, 1])
    
# Hesaplanan olasılıkları veri setine ekleyelim
df_sorted['High_Risk_Prob'] = high_risk_probs

# Geçmiş risk skorunu (lag1) elde edelim (Geleceği tahmin için)
df_sorted['High_Risk_Prob_lag1'] = df_sorted.groupby('PolID')['High_Risk_Prob'].shift(1).fillna(0)

# GLM modeli için kullanılacak alt kümeyi seçelim (year > 1)
df_hmm_model = df_sorted[df_sorted['year'] > 1].copy()

print("Entegre GLM-HMM Ayrılma (Lapse) Modeli eğitiliyor...")

# Sadece geçmiş hasarlar değil, HMM'in ürettiği 'Latent Risk Skoru' da modele ekleniyor.
hmm_formula = "Retention ~ Age_client + age_of_car_M + Car_power_M + Client_Seniority + appartment + High_Risk_Prob_lag1 + NClaims1_lag1 + np.log1p(Claims1_lag1)"
hmm_model = smf.logit(formula=hmm_formula, data=df_hmm_model).fit(disp=0)

print("\n--- GLM-HMM Entegre Model Sonuçları ---")
print(hmm_model.summary())

# Tahminleri alalım ve AUC hesaplayalım
hmm_preds = hmm_model.predict(df_hmm_model)
hmm_auc = roc_auc_score(df_hmm_model['Retention'], hmm_preds)

print(f"Önceki Dinamik Model AUC: {dyn_auc:.4f}")
print(f"Yeni GLM-HMM Model AUC: {hmm_auc:.4f}")

# --- Görselleştirme ---
plt.figure(figsize=(12, 5))

# ROC Eğrisi Karşılaştırması
plt.subplot(1, 2, 1)
fpr_dyn, tpr_dyn, _ = roc_curve(df_model['Retention'], dyn_preds) # df_model ve df_hmm_model aynı indeks sırasına sahiptir
fpr_hmm, tpr_hmm, _ = roc_curve(df_hmm_model['Retention'], hmm_preds)

plt.plot(fpr_dyn, tpr_dyn, label=f'Salt GLM (AUC = {dyn_auc:.4f})', linestyle='--')
plt.plot(fpr_hmm, tpr_hmm, label=f'GLM-HMM (AUC = {hmm_auc:.4f})', linewidth=2, color='darkorange')
plt.plot([0, 1], [0, 1], 'k--', alpha=0.5)
plt.title('Lapse Tahmini: GLM vs GLM-HMM ROC Eğrileri')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.legend()

# Odds Oranları (Katsayıların Etkisi)
plt.subplot(1, 2, 2)
odds_ratios_hmm = np.exp(hmm_model.params).drop('Intercept')
odds_ratios_hmm.sort_values().plot(kind='barh', color='darkorange')
plt.axvline(1.0, color='red', linestyle='--')
plt.title('GLM-HMM: Odds Oranları (1\'den küçükse ayrılma riski artar)')
plt.xlabel('Odds Ratio')

plt.tight_layout()
plt.show()
