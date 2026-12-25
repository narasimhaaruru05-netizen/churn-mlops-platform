from __future__ import annotations

import pandas as pd
from scipy.stats import ks_2samp


NUMERIC_COLUMNS = ["tenure", "MonthlyCharges", "TotalCharges"]


def detect_drift(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    p_value_threshold: float = 0.05,
) -> dict[str, object]:
    """Run two-sample KS drift tests across numeric churn features."""
    results: dict[str, dict[str, float | bool]] = {}
    drifted_features: list[str] = []

    for col in NUMERIC_COLUMNS:
        if col not in reference_df.columns or col not in current_df.columns:
            continue

        ref_series = pd.to_numeric(reference_df[col], errors="coerce").dropna()
        cur_series = pd.to_numeric(current_df[col], errors="coerce").dropna()

        if ref_series.empty or cur_series.empty:
            continue

        stat, p_value = ks_2samp(ref_series, cur_series)
        is_drifted = bool(p_value < p_value_threshold)
        results[col] = {
            "statistic": float(stat),
            "p_value": float(p_value),
            "drifted": is_drifted,
        }
        if is_drifted:
            drifted_features.append(col)

    return {
        "drift_detected": len(drifted_features) > 0,
        "drifted_features": drifted_features,
        "threshold": p_value_threshold,
        "features": results,
    }