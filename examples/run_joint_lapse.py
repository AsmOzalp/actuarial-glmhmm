"""Run the motor-only joint panel model on data_ex.csv.

The script uses Retention directly: lapse = 1 - Retention.  The last
observed year is held out.  NClaims1 and Claims1 are included in the lapse
features because they are available when the renewal decision is made; they
are not used as frequency-model predictors.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from actuarial_glmhmm.joint_panel import JointPanelGLMHMM


MOTOR_COVARIATES = [
    "Age_client",
    "age_of_car_M",
    "Car_power_M",
    "Car_2ndDriver_M",
    "Policy_PaymentMethodA",
    "Client_Seniority",
]


def load_motor_panel(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"PolID", "year", "Retention", "NClaims1", "Claims1", *MOTOR_COVARIATES}
    missing = sorted(required.difference(df.columns))
    if missing:
        raise ValueError(f"CSV'de eksik sütunlar: {missing}")

    numeric = ["year", "Retention", "NClaims1", "Claims1", *MOTOR_COVARIATES]
    for col in numeric:
        df[col] = pd.to_numeric(df[col], errors="raise")
    if df[["PolID", *numeric]].isna().any().any():
        raise ValueError("Motor panelinde eksik değer var.")
    if not df["Retention"].isin([0, 1]).all():
        raise ValueError("Retention yalnızca 0/1 olabilir.")
    if (df["NClaims1"] < 0).any() or (df["Claims1"] < 0).any():
        raise ValueError("NClaims1 ve Claims1 negatif olamaz.")
    if not np.allclose(df["NClaims1"], np.round(df["NClaims1"])):
        raise ValueError("NClaims1 tam sayı olmalı.")
    if df.duplicated(["PolID", "year"]).any():
        raise ValueError("PolID-year tekrar ediyor.")

    df = df.sort_values(["PolID", "year"]).reset_index(drop=True)
    grouped = df.groupby("PolID", sort=False)
    df["previous_year"] = grouped["year"].shift(1)
    df["previous_retention"] = grouped["Retention"].shift(1)
    df["contiguous"] = df["year"].eq(df["previous_year"] + 1)
    # A row is at risk only when the previous policy year was renewed.
    df["at_risk"] = df["contiguous"] & df["previous_retention"].eq(1)
    df["lapse"] = 1.0 - df["Retention"]
    return df


def make_tensors(df: pd.DataFrame, train_year: int | None = None):
    """Convert a sorted panel to padded tensors.

    If train_year is supplied, all rows are retained for filtering but only
    rows before train_year are marked valid for fitting.  Lapse targets in the
    held-out year remain masked, preventing target leakage.
    """
    policies = df["PolID"].drop_duplicates().tolist()
    policy_index = {policy_id: i for i, policy_id in enumerate(policies)}
    years = sorted(df["year"].unique())
    year_index = {year: i for i, year in enumerate(years)}
    n, t = len(policies), len(years)

    x_cols = ["Age_client", "age_of_car_M", "Car_power_M", "Car_2ndDriver_M", "Policy_PaymentMethodA", "Client_Seniority"]
    z_cols = x_cols + ["NClaims1", "Claims1"]
    X = np.zeros((n, t, 1 + len(x_cols)))
    Z = np.zeros((n, t, 1 + len(z_cols)))
    claims = np.zeros((n, t))
    lapse = np.zeros((n, t))
    valid = np.zeros((n, t), dtype=bool)
    lapse_mask = np.zeros((n, t), dtype=bool)

    for row in df.itertuples(index=False):
        i, j = policy_index[row.PolID], year_index[row.year]
        X[i, j] = [1.0, *(getattr(row, col) for col in x_cols)]
        Z[i, j] = [1.0, *(getattr(row, col) for col in z_cols)]
        claims[i, j] = row.NClaims1
        lapse[i, j] = row.lapse
        valid[i, j] = train_year is None or row.year <= train_year
        lapse_mask[i, j] = valid[i, j] and bool(row.at_risk)

    return X, claims, Z, lapse, valid, lapse_mask, policies, years


def evaluate(df: pd.DataFrame, model: JointPanelGLMHMM, tensors, test_year: int) -> None:
    X, claims, Z, lapse, valid, lapse_mask, policies, years = tensors
    # Include the test period as an observed-claim period, but never its lapse
    # target.  This matches the stated renewal-decision timing.
    filter_valid = np.zeros_like(valid)
    filter_lapse_mask = np.zeros_like(lapse_mask)
    for row in df.itertuples(index=False):
        i, j = policies.index(row.PolID), years.index(row.year)
        filter_valid[i, j] = True
        filter_lapse_mask[i, j] = bool(row.at_risk and row.year < test_year)

    posterior = model.filter_posteriors(
        X, claims, Z, lapse, filter_valid, filter_lapse_mask
    )
    test = df.loc[df["year"].eq(test_year) & df["at_risk"]].copy()
    indices = [(policies.index(row.PolID), years.index(test_year)) for row in test.itertuples(index=False)]
    state_posterior = np.asarray([posterior[i, j] for i, j in indices])
    z_test = test[["__dummy__"]].to_numpy() if False else np.asarray([
        [1.0, *(getattr(row, col) for col in [*MOTOR_COVARIATES, "NClaims1", "Claims1"])]
        for row in test.itertuples(index=False)
    ])
    probabilities = model.predict_lapse_joint(state_posterior, z_test)
    y = test["lapse"].to_numpy(dtype=int)
    print(f"Test yılı: {test_year}; risk kümesi: {len(test):,}; lapse oranı: {y.mean():.4f}")
    if np.unique(y).size == 2:
        print(f"ROC-AUC: {roc_auc_score(y, probabilities):.4f}")
        print(f"PR-AUC: {average_precision_score(y, probabilities):.4f}")
    print(f"Brier: {brier_score_loss(y, probabilities):.4f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parents[1] / "data_ex.csv")
    args = parser.parse_args()
    df = load_motor_panel(args.data)
    test_year = int(df["year"].max())
    train_year = test_year - 1
    tensors = make_tensors(df, train_year=train_year)
    X, claims, Z, lapse, valid, lapse_mask, *_ = tensors
    model = JointPanelGLMHMM(n_states=2, max_iter=25, random_state=7)
    model.fit(X, claims, Z, lapse, valid, lapse_mask)
    evaluate(df, model, tensors, test_year)


if __name__ == "__main__":
    main()
