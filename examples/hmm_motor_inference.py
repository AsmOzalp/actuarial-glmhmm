"""Guillen panelinde sabit parametreli, keşif amaçlı HMM görselleştirmesi.

Bu script HMM parametrelerini veriden tahmin etmez. Üretilen olasılıklar,
aşağıda açıkça belirtilen örnek parametrelere koşulludur.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Codespaces/başsız ortamda grafik dosyaya kaydedilsin
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.stats import poisson

from actuarial_glmhmm.hmm import forward_backward


def load_and_validate(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)

    required = {"PolID", "year", "NClaims1"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Eksik gerekli sütun(lar): {sorted(missing)}")

    df = df.loc[:, ["PolID", "year", "NClaims1"]].copy()
    if df[["PolID", "year", "NClaims1"]].isna().any().any():
        raise ValueError("PolID, year ve NClaims1 sütunlarında eksik değer var.")

    df["NClaims1"] = pd.to_numeric(df["NClaims1"], errors="raise")
    if not np.isfinite(df["NClaims1"]).all() or (df["NClaims1"] < 0).any():
        raise ValueError("NClaims1 sonlu ve negatif olmayan değerlerden oluşmalı.")
    if not np.allclose(df["NClaims1"], np.round(df["NClaims1"])):
        raise ValueError("Poisson sayım modeli için NClaims1 tam sayı olmalı.")
    df["NClaims1"] = df["NClaims1"].astype(int)

    if df.duplicated(["PolID", "year"]).any():
        raise ValueError("Aynı PolID-yıl için birden fazla satır var; önce çözümleyin.")

    return df.sort_values(["PolID", "year"]).reset_index(drop=True)


def select_complete_policies(
    df: pd.DataFrame, *, n_policies: int, n_periods: int
) -> tuple[list[object], np.ndarray]:
    years = np.sort(df["year"].unique())
    if len(years) < n_periods:
        raise ValueError(f"Veride {n_periods} dönem seçmek için yeterli yıl yok.")

    # Veri içindeki son n_periods yılı esas al. Bunlar ardışık değilse dur;
    # eksik yılları sessizce tam panel gibi ele alma.
    selected_years = years[-n_periods:]
    if not np.all(np.diff(selected_years) == 1):
        raise ValueError(
            f"Son {n_periods} gözlenen yıl ardışık değil: {selected_years.tolist()}"
        )

    candidates = []
    for policy_id, group in df.groupby("PolID", sort=False):
        group = group.set_index("year")
        if selected_years.tolist() == group.index.intersection(selected_years).tolist():
            candidates.append((policy_id, group.loc[selected_years, "NClaims1"].to_numpy()))

    # HMM görselleştirmesi için hasar içeren poliçeler arasından deterministik
    # seçim: gözlenen hasar toplamı yüksek olanları öne al. Bu seçim örneklem
    # temsili veya performans değerlendirmesi değildir.
    candidates = [(pid, counts) for pid, counts in candidates if counts.sum() > 0]
    candidates.sort(key=lambda item: (-int(item[1].sum()), str(item[0])))

    if not candidates:
        raise ValueError(
            "Seçilen ardışık yıllarda tam paneli ve en az bir hasarı olan poliçe bulunamadı."
        )

    chosen = candidates[:n_policies]
    return [pid for pid, _ in chosen], selected_years


def filtered_state_probabilities(counts: np.ndarray) -> np.ndarray:
    """P(S_t | Y_1,...,Y_t): yalnızca t'ye kadar olan gözlemleri kullanır."""
    # Bunlar örnek parametrelerdir; veri üzerinden tahmin edilmemiştir.
    rate_low, rate_high = 0.02, 0.50
    initial = np.log([0.90, 0.10])
    transition = np.log([[0.80, 0.20], [0.40, 0.60]])

    log_emissions = np.column_stack(
        [
            poisson.logpmf(counts, rate_low),
            poisson.logpmf(counts, rate_high),
        ]
    )
    result = forward_backward(initial, transition, log_emissions)

    # log_forward[t] = log P(S_t, Y_1,...,Y_t).
    # Her satır normalize edilince ileri filtreleme posterioru elde edilir.
    return np.exp(result.log_forward - logsumexp(result.log_forward, axis=1, keepdims=True))


def run(data_path: Path, output_path: Path, n_policies: int = 3) -> None:
    df = load_and_validate(data_path)
    policy_ids, years = select_complete_policies(
        df, n_policies=n_policies, n_periods=5
    )

    fig, axes = plt.subplots(
        len(policy_ids), 1, figsize=(10, 3.2 * len(policy_ids)), squeeze=False
    )

    print(f"CSV boyutu: {len(df):,} satır; {df['PolID'].nunique():,} müşteri/poliçe")
    print(f"Görselleştirilen yıllar: {years.tolist()}")
    print(
        "Not: HMM parametreleri örnek amaçlı sabittir; "
        "bu çıktı tahmin edilmiş model sonucu değildir."
    )

    for ax, policy_id in zip(axes[:, 0], policy_ids):
        panel = df.loc[df["PolID"].eq(policy_id)].set_index("year").loc[years]
        counts = panel["NClaims1"].to_numpy()
        filtered = filtered_state_probabilities(counts)[:, 1]

        ax.bar(years, counts, color="grey", alpha=0.35, label="NClaims1")
        ax.set_ylabel("Hasar sayısı")
        ax.set_xticks(years)

        prob_ax = ax.twinx()
        prob_ax.plot(
            years, filtered, marker="o", color="firebrick",
            label="Filtrelenmiş yüksek-rejim olasılığı"
        )
        prob_ax.set_ylim(0, 1)
        prob_ax.set_ylabel("Filtrelenmiş olasılık")

        ax.set_title(f"Poliçe/müşteri: {policy_id}")
        handles1, labels1 = ax.get_legend_handles_labels()
        handles2, labels2 = prob_ax.get_legend_handles_labels()
        ax.legend(handles1 + handles2, labels1 + labels2, loc="upper left")

    fig.suptitle("Sabit parametreli HMM gösterimi — keşif amaçlı")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Grafik kaydedildi: {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data_ex.csv",
        help="Guillen CSV dosyasının yolu",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/hmm_motor_inference.png"),
        help="Çıktı grafik yolu",
    )
    parser.add_argument("--n-policies", type=int, default=3)
    args = parser.parse_args()

    if args.n_policies < 1:
        parser.error("--n-policies en az 1 olmalı.")
    if not args.data.is_file():
        parser.error(f"Veri dosyası bulunamadı: {args.data}")

    run(args.data, args.output, args.n_policies)


if __name__ == "__main__":
    main()