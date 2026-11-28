import numpy as np
import pandas as pd


def create_dirty_dataset() -> pd.DataFrame:
    """Create a sample dirty sensor dataset containing strategic NaN gaps."""
    data = {
        "timestamp": pd.date_range(start="2026-11-01 08:00", periods=10, freq="h"),
        "temperature_c": [np.nan, 22.4, 23.1, np.nan, np.nan, 25.0, 24.8, np.nan, 23.9, np.nan],
        "humidity_pct": [55.0, np.nan, 58.2, 60.1, np.nan, np.nan, 62.5, 61.0, np.nan, np.nan],
        "pressure_hpa": [1012.5, 1012.8, np.nan, 1013.2, 1013.0, np.nan, 1012.7, 1012.4, 1012.1, 1011.9],
    }
    return pd.DataFrame(data)


def examine_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Return a summary table of missing counts, percentages, and baseline std dev."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    summary = pd.DataFrame({
        "missing_count": df[numeric_cols].isna().sum(),
        "missing_pct": (df[numeric_cols].isna().mean() * 100).round(2),
        "std_before": df[numeric_cols].std().round(4),
    })
    return summary


def apply_ffill_bfill(df: pd.DataFrame) -> pd.DataFrame:
    """Execute forward fill followed by backward fill to handle all edge gaps."""
    cleaned_df = df.copy()
    numeric_cols = cleaned_df.select_dtypes(include=[np.number]).columns

    # Forward fill propagates last valid observation forward;
    # Backward fill resolves any leading NaNs at index 0.
    cleaned_df[numeric_cols] = cleaned_df[numeric_cols].ffill().bfill()
    return cleaned_df


if __name__ == "__main__":
    # 1. Load / generate dirty dataset
    dirty_df = create_dirty_dataset()
    print("=== 1. Dirty Dataset ===")
    print(dirty_df.to_string(index=False))

    # 2. Examine missing values & baseline standard deviation
    audit_df = examine_missing_values(dirty_df)

    # 3. Execute forward/backward fill strategy
    clean_df = apply_ffill_bfill(dirty_df)

    # 4. Evaluate post-imputation standard deviation
    numeric_cols = clean_df.select_dtypes(include=[np.number]).columns
    audit_df["std_after"] = clean_df[numeric_cols].std().round(4)
    audit_df["std_diff"] = (audit_df["std_after"] - audit_df["std_before"]).round(4)
    audit_df["remaining_nulls"] = clean_df[numeric_cols].isna().sum()

    print("\n=== 2. Missing Value & Standard Deviation Evaluation ===")
    print(audit_df)

    print("\n=== 3. Imputed Dataset (After ffill + bfill) ===")
    print(clean_df.to_string(index=False))

    # 5. Export cleaned dataset
    output_path = "cleaned_sensor_data.csv"
    clean_df.to_csv(output_path, index=False)
    print(f"\nSaved imputed dataset to '{output_path}'.")