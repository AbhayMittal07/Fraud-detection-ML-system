# drift_detection.py
import pandas as pd
import numpy as np
from scipy import stats
import joblib
import os


def detect_drift(reference_df, new_df, threshold=0.05, scaler_path=None):
    """
    Detects drift between reference and new dataset.

    - Numerical: KS Test
    - Categorical: Chi-Square Test
    """

    results = {}
    drift_detected = False

    # Optional: Apply same scaler used in training
    if scaler_path and os.path.exists(scaler_path):
        scaler = joblib.load(scaler_path)
        num_cols = reference_df.select_dtypes(include=np.number).columns
        reference_df[num_cols] = scaler.transform(reference_df[num_cols])
        new_df[num_cols] = scaler.transform(new_df[num_cols])

    for col in reference_df.columns:

        # Skip target column
        if col == 'Class':
            continue

        # Skip if column missing in new data
        if col not in new_df.columns:
            print(f"Skipping {col}: Not found in new data")
            continue

        ref_col = reference_df[col].dropna()
        new_col = new_df[col].dropna()

        # Sample size check
        if len(ref_col) < 30 or len(new_col) < 30:
            print(f"Warning: Low sample size for {col}")
            continue

        try:
            # Numerical features → KS Test
            if np.issubdtype(ref_col.dtype, np.number):
                stat, p_value = stats.ks_2samp(ref_col, new_col)

            # Categorical features → Chi-square Test
            else:
                ref_counts = ref_col.value_counts()
                new_counts = new_col.value_counts()

                all_categories = set(ref_counts.index).union(set(new_counts.index))

                ref_freq = np.array([ref_counts.get(cat, 0) for cat in all_categories])
                new_freq = np.array([new_counts.get(cat, 0) for cat in all_categories])

                stat, p_value = stats.chisquare(ref_freq, new_freq)

            drifted = p_value < threshold

            if drifted:
                drift_detected = True

            results[col] = {
                'statistic': round(stat, 4),
                'p_value': round(p_value, 4),
                'drift_detected': drifted
            }

        except Exception as e:
            print(f"Error processing column {col}: {e}")
            continue

    report_df = pd.DataFrame(results).T
    return drift_detected, report_df


def run_drift_report(reference_df, new_df, scaler_path=None):
    print("\n--- Drift Detection Report ---")

    drift_found, report = detect_drift(reference_df, new_df, scaler_path=scaler_path)

    drifted_cols = report[report['drift_detected'] == True]

    if drift_found:
        print(f"\n⚠️ Drift detected in {len(drifted_cols)} feature(s):")
        print(drifted_cols[['statistic', 'p_value']])
    else:
        print("\n✅ No significant drift detected. Model is stable.")

    # Save report
    os.makedirs("logs", exist_ok=True)
    report.to_csv("logs/drift_report.csv", index=True)

    print("\n📁 Drift report saved to logs/drift_report.csv")

    return drift_found, report