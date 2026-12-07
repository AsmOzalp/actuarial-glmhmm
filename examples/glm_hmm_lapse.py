"""Guillen örneği: baseline lapse GLM ile gecikmeli HMM skoru karşılaştırması.

HMM parametreleri yalnızca eğitim yıllarında fit edilir. Test yılındaki lapse
tahminine, t-1'e kadar filtrelenmiş yüksek-rejim olasılığı eklenir.
"""

import argparse
from pathlib import Path

from guillen_common import (
    add_filtered_hmm_lag,
    evaluate,
    fit_logit,
    fit_poisson_hmm,
    load_panel,
    temporal_split,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path,
                        default=Path(__file__).resolve().parents[1] / "data_ex.csv")
    args = parser.parse_args()

    df = load_panel(args.data)
    train, test, test_year = temporal_split(df)

    print(f"Test yılı: {test_year}; HMM yalnızca önceki yıllarla fit ediliyor.")
    hmm_params = fit_poisson_hmm(train)
    df = add_filtered_hmm_lag(df, hmm_params)

    train_hmm, test_hmm, _ = temporal_split(df)
    baseline = fit_logit(train_hmm)
    hmm_model = fit_logit(train_hmm, extra_terms=["HighRiskProb_lag1"])

    print("\nÖrneklem-dışı karşılaştırma (test yılı):")
    evaluate(baseline, test_hmm, label="Baseline — statik X + t-1 maliyet")
    evaluate(hmm_model, test_hmm, label="HMM — baseline + t-1 filtrelenmiş rejim olasılığı")

    print("\nHMM parametreleri (eğitim verisinden tahmin):")
    pi, trans, low, high = hmm_params
    print(f"initial={pi}")
    print(f"transition=\\n{trans}")
    print(f"Poisson oranları: low={low:.6g}, high={high:.6g}")
    print("\nHMM modelindeki odds oranları:")
    print(hmm_model.params.map(__import__("math").exp).sort_values())


if __name__ == "__main__":
    main()
