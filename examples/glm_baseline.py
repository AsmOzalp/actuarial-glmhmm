"""Guillen verisi: yalnızca gecikmeli maliyet ve statik kovaryatlı lapse GLM."""

import argparse
from pathlib import Path

from guillen_common import evaluate, fit_logit, load_panel, temporal_split


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path,
                        default=Path(__file__).resolve().parents[1] / "data_ex.csv")
    args = parser.parse_args()

    df = load_panel(args.data)
    train, test, test_year = temporal_split(df)
    model = fit_logit(train)

    print(f"Test yılı: {test_year}; eğitim risk kümesi n={len(train):,}; "
          f"test risk kümesi n={len(test):,}")
    evaluate(model, test, label="Baseline — statik X + t-1 gerçekleşmiş maliyet")
    print("\nOdds oranları (eğitim modeli):")
    print(model.params.map(__import__("math").exp).sort_values())


if __name__ == "__main__":
    main()
