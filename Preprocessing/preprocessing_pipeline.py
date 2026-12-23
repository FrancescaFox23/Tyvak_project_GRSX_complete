
from Utils.columns import*
def run(input_file=None, output_file=None,flag=0):

    import os
    import pandas as pd
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    from pathlib import Path
    from Utils.config_loader import load_config
    


    config=load_config()

    TEMP_COLS = [
        CPU_TEMP_COL,
        GPU_TEMP_COL,
    ]

    MISSING_INDICATOR_COLS = [
        CPU_TEMP_COL,
        GPU_TEMP_COL,
        CPU_USAGE_COL,
        CURRENT_4V_COL,
        CURRENT_5V_COL,
        *ADC_TEMP_COLS,
        *GNC_COLS,
        SNAPSHOT_COL,
        MEM_AVAILABLE_COL,

    ]

    SENTINEL_VALUES = {
        CPU_TEMP_COL: config["sentinels"]["cpu_temp"],
        GPU_TEMP_COL: config["sentinels"]["gpu_temp"],
        SNAPSHOT_COL: config["sentinels"]["snapshots"],
        CPU_USAGE_COL: config["sentinels"]["cpu_usage"],
        CURRENT_4V_COL:config["sentinels"]["current"],
        CURRENT_5V_COL:config["sentinels"]["current"],
        MEM_AVAILABLE_COL:config["sentinels"]["cpu_mem_available"]

    }

    MAX_MEM_AVAILABLE=config["max_mem_available"]

    for adc_col in ADC_TEMP_COLS:
        SENTINEL_VALUES[adc_col] = (
            config["sentinels"]["adc_temp"]
        )
    for gnc_col in GNC_COLS:
        SENTINEL_VALUES[gnc_col]=(config["sentinels"]["gnc"])

    MAX_GAP = config["cleaning"]["max_interpolation_gap"]
    PLOT_DIR = config["paths"]["plots_dir"]

    LAUNCH_DAY = pd.Timestamp(config["cleaning"]["launch_day_to_remove"])



    def Load_Data(input_file):

        df = pd.read_csv(input_file)

        # Convert timestamp
        df[TIMESTAMP_COL] = pd.to_datetime(
            df[TIMESTAMP_COL],
            errors="coerce"
        )

        # Check invalid timestamps
        if df[TIMESTAMP_COL].isna().any():
            raise ValueError(
                "Some timestamps are invalid or missing."
            )

        # Remove duplicates
        df = df.drop_duplicates(
        subset=[TIMESTAMP_COL],
        keep="first"
    )

        # Remove the first launch day
        df = df[
            df[TIMESTAMP_COL].dt.date
            != pd.Timestamp(LAUNCH_DAY).date()
        ]
        # Remove memory columns
        df = df.drop(
            columns=MEM_TOT_COL,
            errors="ignore"
        )

        # Remove dispaly temp columns
        df = df.drop(
            columns=DISPLAY_TEMP_COL,
            errors="ignore"
        )
        # Sort by timestamp
        df = df.sort_values(
            TIMESTAMP_COL
        ).reset_index(drop=True)
        return df


    def Create_Missing_Indicators(df):

        df = df.copy()

        for col in MISSING_INDICATOR_COLS:

            if col not in df.columns:
                continue

            indicator_col = col + "_missing"

            # Missing values and sentinel values
            if col in SENTINEL_VALUES:

                sentinel = SENTINEL_VALUES[col]
                missing_mask = df[col].isna() | df[col].eq(sentinel)

            else:

                missing_mask = df[col].isna()

            df[indicator_col] = missing_mask.astype(int)

        return df



    def fill_numeric_by_time(df,col,max_gap=MAX_GAP,fallback="previous"):

        df = df.copy()

        # Ensure numeric values
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

        timestamps = df[TIMESTAMP_COL]

        # Positions containing valid values
        valid_mask = df[col].notna()
        valid_positions = np.where(valid_mask)[0]

        # If no valid values are available, leave NaN
        if len(valid_positions) == 0:
            return df

        valid_times = (
            timestamps.iloc[valid_positions]
            .astype("int64")
            .to_numpy()
        )

        valid_values = (
            df[col].iloc[valid_positions]
            .to_numpy()
        )

        max_gap_ns = pd.Timedelta(max_gap).value

        missing_positions = np.where(~valid_mask)[0]

        for pos in missing_positions:

            current_time = timestamps.iloc[pos].value

            # Find previous and next valid observations
            next_idx = np.searchsorted(
                valid_times,
                current_time,
                side="right"
            )

            prev_idx = next_idx - 1

            previous_exists = prev_idx >= 0
            next_exists = next_idx < len(valid_positions)

            previous_value = None
            next_value = None

            previous_time = None
            next_time = None

            if previous_exists:

                previous_value = valid_values[prev_idx]
                previous_time = valid_times[prev_idx]

            if next_exists:

                next_value = valid_values[next_idx]
                next_time = valid_times[next_idx]

            # Only one valid observation available
            if not previous_exists:

                df.loc[pos, col] = next_value
                continue

            if not next_exists:

                df.loc[pos, col] = previous_value
                continue

            # Both previous and next observations are available
            time_gap = next_time - previous_time

            # Interpolation when the gap is sufficiently small
            if 0 < time_gap <= max_gap_ns:

                weight = (current_time - previous_time) / time_gap

                interpolated_value =previous_value +weight * (next_value - previous_value)

                df.loc[pos, col] = interpolated_value

            else:

                # Gap too large: use the selected fallback
                if fallback == "previous":

                    df.loc[pos, col] = previous_value

                elif fallback == "nearest":

                    distance_previous = (
                        current_time - previous_time
                    )

                    distance_next = (
                        next_time - current_time
                    )

                    # In case of a tie, use previous value
                    if distance_previous <= distance_next:

                        df.loc[pos, col] = previous_value

                    else:

                        df.loc[pos, col] = next_value

                else:

                    raise ValueError(
                        "fallback must be 'previous' or 'nearest'"
                    )

        return df

    # disply gpu and cpu temp
    def Handle_missing_temperatures(df):

        df = df.copy()

        for col in TEMP_COLS:

            if col not in df.columns:
                continue

            if col in SENTINEL_VALUES:

                df[col] = df[col].replace(
                    SENTINEL_VALUES[col],
                    np.nan
                )

            # Replace missing temperatures with zero
            df[col] = df[col].fillna(0)

        return df


    def Handle_missing_adc_temperatures(df):

        df = df.copy()

        for col in ADC_TEMP_COLS:

            if col not in df.columns:
                continue

            # Replace sentinel values with NaN
            df[col] = df[col].replace(
                SENTINEL_VALUES[col],
                np.nan
            )

            df = fill_numeric_by_time(
                df,
                col,
                max_gap=MAX_GAP,
                fallback="previous"
            )

        return df


    # anche cpu usage ala stessa maniera
    def Handle_missing_cpu_usage_current_4v(df):

        df = df.copy()

        cols = [
            CPU_USAGE_COL,
            CURRENT_4V_COL
        ]

        for col in cols:

            if col not in df.columns:
                continue

            df[col] = pd.to_numeric(
                df[col],
                errors="coerce"
            )
            if col in SENTINEL_VALUES:
            
                        df[col] = df[col].replace(
                            SENTINEL_VALUES[col],
                            np.nan
                        )

            df[col] = df[col].fillna(0)

        return df

    def Handle_missing_current_5v(df):

        df = df.copy()

        if CURRENT_5V_COL in df.columns:
            if CURRENT_5V_COL in SENTINEL_VALUES:
            
                        df[CURRENT_5V_COL] = df[CURRENT_5V_COL].replace(
                            SENTINEL_VALUES[CURRENT_5V_COL],
                            np.nan
                        )

            df = fill_numeric_by_time(
                df,
                CURRENT_5V_COL,
                max_gap=MAX_GAP,
                fallback="nearest"
            )

        return df


    def Handle_missing_gnc(df):

        df = df.copy()

        for col in GNC_COLS:

            if col not in df.columns:
                continue

            df[col] =pd.to_numeric(df[col],errors="coerce")

            if col in SENTINEL_VALUES:
            
                # Replace sentinel values with NaN
                df[col] = df[col].replace(SENTINEL_VALUES[col],np.nan)

            # Preserve the original values and data type
            valid_mask = df[col].notna()
            valid_positions = np.where(valid_mask)[0]

            if len(valid_positions) == 0:
                continue

            valid_times = (
                df[TIMESTAMP_COL]
                .iloc[valid_positions]
                .astype("int64")
                .to_numpy()
            )

            valid_values = (
                df[col]
                .iloc[valid_positions]
                .to_numpy()
            )

            missing_positions = np.where(~valid_mask)[0]

            for pos in missing_positions:

                current_time = df[TIMESTAMP_COL].iloc[pos].value

                next_idx = np.searchsorted(
                    valid_times,
                    current_time,
                    side="left"
                )

                prev_idx = next_idx - 1

                # Only next observation available
                if prev_idx < 0:
                    df.at[pos, col] = valid_values[next_idx]
                    continue

                # Only previous observation available
                if next_idx >= len(valid_positions):
                    df.at[pos, col] = valid_values[prev_idx]
                    continue

                distance_previous = current_time - valid_times[prev_idx]

                distance_next = (
                    valid_times[next_idx] - current_time
                )

                # Nearest observation; tie goes to previous
                if distance_previous <= distance_next:
                    df.at[pos, col] = valid_values[prev_idx]

                else:
                    df.at[pos, col] = valid_values[next_idx]

        return df




    def Handle_missing_snapshot(df):

        df = df.copy()

        if SNAPSHOT_COL not in df.columns:
            return df

        # Convert to numeric
        df[SNAPSHOT_COL] = pd.to_numeric(
            df[SNAPSHOT_COL],
            errors="coerce"
        )

        if SNAPSHOT_COL in SENTINEL_VALUES:
            # Replace sentinel values with NaN
            df[SNAPSHOT_COL] = df[SNAPSHOT_COL].replace(SENTINEL_VALUES[SNAPSHOT_COL],np.nan)

        # Interpolate only between two positive values
        # Do not interpolate across a zero (end of acquisition)
        values = df[SNAPSHOT_COL].to_numpy(copy=True)

        missing_positions = np.where(np.isnan(values))[0]
        valid_positions = np.where(~np.isnan(values))[0]

        for pos in missing_positions:

            previous_positions = valid_positions[valid_positions < pos]
            next_positions = valid_positions[valid_positions > pos]

            # If one endpoint is missing, use zero
            if (
                len(previous_positions) == 0 or
                len(next_positions) == 0
            ):

                values[pos] = 0
                continue

            previous_pos = previous_positions[-1]
            next_pos = next_positions[0]

            previous_value = values[previous_pos]
            next_value = values[next_pos]

            # If an endpoint is zero, preserve the inactive state
            if previous_value == 0 or next_value == 0:
                values[pos] = 0

            else:

                # Interpolate between positive values
                weight = (pos - previous_pos) / (next_pos - previous_pos)
                values[pos] = previous_value +weight * (next_value - previous_value)

        df[SNAPSHOT_COL] = values
        return df
    

    def Handle_missing_mem_available(df):
        df = df.copy()
        df[MEM_AVAILABLE_COL] = pd.to_numeric(df[MEM_AVAILABLE_COL],errors="coerce")

        if MEM_AVAILABLE_COL in SENTINEL_VALUES:
                    
            df[MEM_AVAILABLE_COL] = df[MEM_AVAILABLE_COL].replace(SENTINEL_VALUES[MEM_AVAILABLE_COL],np.nan)

        df[MEM_AVAILABLE_COL]=df[MEM_AVAILABLE_COL].fillna(MAX_MEM_AVAILABLE)
        return df


    def Preprocess_Common(df):

        df = df.copy()

        # Create missing indicators BEFORE imputing values
        df = Create_Missing_Indicators(df)
        print("Missing indicators created\n")

        # Temperature variables
        print("start handling missing temperatures")
        df = Handle_missing_temperatures(df)

        # ADC temperatures
        print("start handling missing ADC temperatures")
        df = Handle_missing_adc_temperatures(df)

        # CPU usage and current 4V
        print("start handling missing current 4v")
        df = Handle_missing_cpu_usage_current_4v(df)

        # Current 5V
        print("start handling missing current 5v")
        df = Handle_missing_current_5v(df)

        # GNC variables
        print("start handling missing gnc")
        df = Handle_missing_gnc(df)

        # Snapshots
        print("start handling missing snapshot")
        df = Handle_missing_snapshot(df)

        # Mem_tot_available
        print("start handling missing mem available")
        df = Handle_missing_mem_available(df)

        # Keep operating state as a categorical variable
        if STATE_COL in df.columns:

            df[STATE_COL] = df[STATE_COL].astype("category")

        # GNC variables are categorical as well
        for col in GNC_COLS:
            if col in df.columns:
                df[col] = df[col].astype("category")

        return df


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


    def Save_cleaned_file(output_file, df_final):
        output_path = Path(output_file)
        # Create output directory if necessary
        output_path.parent.mkdir(parents=True,exist_ok=True)
        df_final.to_csv(output_path,index=False)
        print("\nDataset saved to:", output_path)


    # CORRELATION MATRIX
    def Plot_correlations(df):

        # Select only numerical variables, excluding missing indicators
        df_numeric = df.select_dtypes(include="number")
        df_numeric = df_numeric.loc[:, ~df_numeric.columns.str.contains("missing", case=False)]

        # Compute correlation matrix
        correlation_matrix = df_numeric.corr(method="pearson")

        # Plot heatmap
        plt.figure(figsize=(12, 8))

        sns.heatmap(
            correlation_matrix,
            annot=True,
            cmap="coolwarm",
            fmt=".2f",
            vmin=-1,
            vmax=1,
            center=0,
            linewidths=0.5
        )

        plt.title("Correlation Matrix")
        plt.tight_layout()
            
        plt.savefig(
                os.path.join(
                    PLOT_DIR,
                    "correlation_matrix.png"
                )
            )
        
        plt.close()



    #MAIN
    if flag==0:#training file
        INPUT_FILE = input_file or config["paths"]["training_input_file"]
        OUTPUT_FILE = output_file or config["paths"]["training_cleaned_file"]
    else:#inference file
        INPUT_FILE = input_file or config["paths"]["inference_input_file"]
        OUTPUT_FILE = output_file or config["paths"]["inference_cleaned_file"]

    #Load original dataset
    print("\nLoading original dataset...")
    df = Load_Data(INPUT_FILE)
    if flag==0:#training 
        print("\nOriginal dataset information:")
        Print_database_info(df)

    #Common preprocessing
    print("\nStarting preprocessing...")
    df_cleaned = Preprocess_Common(df)

    if flag==0:#training 
        #Print final information
        print("\nPreprocessed dataset information:")
        Print_database_info(df_cleaned)

    #Save cleaned dataset
    Save_cleaned_file(OUTPUT_FILE,df_cleaned)

    if flag==0:#training 
        #Plot correlation matrix
        Plot_correlations(df_cleaned)
    

    print("\nPreprocessing completed!")
    return df_cleaned
