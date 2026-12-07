import sys
import time
import numpy as np
import pandas as pd
from scipy.stats import poisson
from scipy.optimize import minimize
from scipy.special import logsumexp, expit
import statsmodels.formula.api as smf
from sklearn.metrics import roc_auc_score, roc_curve
import matplotlib.pyplot as plt

# Paket yolunu ekleyelim (Kendi ortamınıza göre güncelleyebilirsiniz)
sys.path.append('../../src')
from actuarial_glmhmm.hmm import forward_backward

def unpack_params(theta):
    pi_0 = expit(theta[0])
    pi = np.array([pi_0, 1 - pi_0])
    A_00 = expit(theta[1])
    A_11 = expit(theta[2])
    A = np.array([[A_00, 1 - A_00], [1 - A_11, A_11]])
    lambda_0 = np.exp(theta[3])
    lambda_1 = lambda_0 + np.exp(theta[4])
    return pi, A, lambda_0, lambda_1

def forward_log_likelihood(theta, sequences):
    pi, A, lambda_0, lambda_1 = unpack_params(theta)
    log_pi = np.log(np.clip(pi, 1e-15, 1.0))
    log_A = np.log(np.clip(A, 1e-15, 1.0))
    total_log_likelihood = 0.0
    for seq in sequences:
        T = len(seq)
        log_B = np.zeros((T, 2))
        for t in range(T):
            log_B[t, 0] = poisson.logpmf(seq[t], lambda_0)
            log_B[t, 1] = poisson.logpmf(seq[t], lambda_1)
        log_alpha = np.zeros((T, 2))
        log_alpha[0] = log_pi + log_B[0]
        for t in range(1, T):
            for j in range(2):
                log_alpha[t, j] = logsumexp(log_alpha[t-1] + log_A[:, j]) + log_B[t, j]
        total_log_likelihood += logsumexp(log_alpha[-1])
    return -total_log_likelihood

def run_integrated_lapse_model(data_path):
    print('Veri yükleniyor...')
    df = pd.read_csv(data_path)
    df = df.sort_values(by=['PolID', 'year'])
    
    # Temel özellik mühendisliği (Feature Engineering)
    df['NClaims1_lag1'] = df.groupby('PolID')['NClaims1'].shift(1).fillna(0)
    df['Claims1_lag1'] = df.groupby('PolID')['Claims1'].shift(1).fillna(0)
    
    # 1. HMM Parametre Optimizasyonu
    print('
HMM Optimizasyonu için veri hazırlanıyor...')
    np.random.seed(42)
    unique_pols = df['PolID'].unique()
    # Hızlı çalışması için 1000 poliçe seçiyoruz (veri seti boyutuna göre artırılabilir)
    sample_pols_em = np.random.choice(unique_pols, size=1000, replace=False)
    df_em = df[df['PolID'].isin(sample_pols_em)].sort_values(['PolID', 'year'])
    sequences = df_em.groupby('PolID')['NClaims1'].apply(list).values
    
    initial_theta = np.array([0.0, 1.0, 1.0, np.log(0.05), np.log(0.2)])
    print('L-BFGS-B Optimizasyonu başlıyor (Bu işlem biraz sürebilir)...')
    res = minimize(
        forward_log_likelihood, 
        initial_theta, 
        args=(sequences,),
        method='L-BFGS-B',
        options={'disp': False, 'ftol': 1e-6}
    )
    opt_pi, opt_A, opt_lambda_0, opt_lambda_1 = unpack_params(res.x)
    print(f"Optimizasyon Başarılı: {res.success}")
    
    # 2. Tüm veri üzerinde Latent Risk Skorlarının Çıkarımı
    print('
Tüm müşteriler için Latent Risk Skorları hesaplanıyor...')
    log_pi = np.log(np.clip(opt_pi, 1e-15, 1.0))
    log_A = np.log(np.clip(opt_A, 1e-15, 1.0))
    
    pol_ids = df['PolID'].values
    claims = df['NClaims1'].values
    _, idx = np.unique(pol_ids, return_index=True)
    splits = np.split(claims, idx[1:])
    
    high_risk_probs = []
    for seq in splits:
        T = len(seq)
        log_B = np.zeros((T, 2))
        for t in range(T):
            log_B[t, 0] = poisson.logpmf(seq[t], opt_lambda_0)
            log_B[t, 1] = poisson.logpmf(seq[t], opt_lambda_1)
        result = forward_backward(log_pi, log_A, log_B)
        high_risk_probs.extend(result.state_probabilities[:, 1])
        
    df['High_Risk_Prob'] = high_risk_probs
    df['High_Risk_Prob_lag1'] = df.groupby('PolID')['High_Risk_Prob'].shift(1).fillna(0)
    
    # 3. Ayrılma (Lapse) Modellemesi
    df_hmm_model = df[df['year'] > 1].copy()
    print('
GLM-HMM Entegre Modeli eğitiliyor...')
    
    dyn_formula = "Retention ~ Age_client + age_of_car_M + Car_power_M + Client_Seniority + appartment + NClaims1_lag1 + np.log1p(Claims1_lag1)"
    dyn_model = smf.logit(formula=dyn_formula, data=df_hmm_model).fit(disp=0)
    
    hmm_formula = "Retention ~ Age_client + age_of_car_M + Car_power_M + Client_Seniority + appartment + High_Risk_Prob_lag1 + NClaims1_lag1 + np.log1p(Claims1_lag1)"
    hmm_model = smf.logit(formula=hmm_formula, data=df_hmm_model).fit(disp=0)
    
    dyn_preds = dyn_model.predict(df_hmm_model)
    hmm_preds = hmm_model.predict(df_hmm_model)
    
    dyn_auc = roc_auc_score(df_hmm_model['Retention'], dyn_preds)
    hmm_auc = roc_auc_score(df_hmm_model['Retention'], hmm_preds)
    
    print(f"
Salt GLM Model AUC: {dyn_auc:.4f}")
    print(f"GLM-HMM Model AUC: {hmm_auc:.4f}")
    print("
GLM-HMM Katsayıları (Odds Ratios):")
    print(np.exp(hmm_model.params).drop('Intercept').sort_values())

if __name__ == '__main__':
    data_file = '../../data_ex.csv'
    if os.path.exists(data_file):
        run_integrated_lapse_model(data_file)
    else:
        print('Lütfen data_ex.csv dosyasını kontrol edin.')
