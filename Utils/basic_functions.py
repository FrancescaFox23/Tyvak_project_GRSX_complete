import os
import numpy as np
import pandas as pd
from pathlib import Path
from Utils.columns import *

def load_dataset(csv_file):
            df = pd.read_csv(csv_file)
            return df

def Save_cleaned_file(output_file, df_final):

    output_path = Path(output_file)

    # Create output directory if necessary
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df_final.to_csv(output_path,index=False)

def Print_database_info(df):

    print("\nDATABASE INFORMATION")
    print("--------------------")

    df.info()

    print("\nFirst rows:")
    print(df.head())

    print("\nMissing values per column:")
    print(df.isna().sum())

    print("\nNumber of rows:", len(df))
    print("Number of columns:", len(df.columns))
    

# continuous number of hour left to the next anomaly cycles
# 0 for all timestam when we are in an anomaly cycle -> anomaly_col==1
def Construct_target_variable(df):

    df = df.copy()

    # Convert timestamp to datetime
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    # Initialize target
    df[TARGET_COL] = np.nan

    # Sort chronologically for the calculation
    df_sorted = df.sort_values("timestamp")

    # Identify anomalous timestamps
    anomaly_mask = df_sorted["anomaly_label"].eq(1)

    # Identify the beginning of each anomalous interval
    anomaly_start_mask = (
        anomaly_mask
        & ~anomaly_mask.shift(1, fill_value=False)
    )

    anomaly_starts = (
        df_sorted.loc[anomaly_start_mask, "timestamp"]
        .to_numpy()
    )

    # Calculate hours to the next anomaly
    timestamps = df_sorted["timestamp"].to_numpy()

    # Find the first anomaly start at or after each timestamp
    next_anomaly_idx = np.searchsorted(
        anomaly_starts,
        timestamps,
        side="left"
    )

    # Keep only timestamps with a future anomaly
    valid_mask = next_anomaly_idx < len(anomaly_starts)

    # Calculate time difference in hours
    target_values = np.full(len(df_sorted), np.nan)

    target_values[valid_mask] = (
        anomaly_starts[next_anomaly_idx[valid_mask]]
        - timestamps[valid_mask]
    ) / np.timedelta64(1, "h")

    # Set target to 0 inside anomalous intervals
    target_values[anomaly_mask.to_numpy()] = 0.0

    # Assign the target back to the sorted DataFrame
    df_sorted[TARGET_COL] = target_values

    # Restore original row order
    df[TARGET_COL] = df_sorted[TARGET_COL].reindex(df.index)

    return df