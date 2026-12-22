#Input cleaned file
#Remove redundant columns
#Create features for aggregation
#Output cycle file
def run(cleaned_file=None,aggragated_file=None,flag=0):
    import numpy as np
    import pandas as pd
    from Utils import basic_functions as bf
    from Utils.config_loader import load_config
    from Utils import columns
    from scipy.stats import linregress

    trapz = getattr(np, "trapezoid", None) or np.trapz

    config = load_config()
    if flag==0:#training file
        CLEANED_DATASET = cleaned_file or config["paths"]["training_cleaned_file"]
        OUTPUT_FILE=aggragated_file or config["paths"]["training_aggregated_cycles"]
    else:#inference file
        CLEANED_DATASET = cleaned_file or config["paths"]["inference_cleaned_file"]
        OUTPUT_FILE=aggragated_file or config["paths"]["inference_aggregated_cycles"]
    REDUNDANT_COLUMNS=columns.REDUNDANT_COLUMNS
    STATE_COL=columns.STATE_COL
    TIMESTAMP_COL=columns.TIMESTAMP_COL
    FEATURES_TO_AGGREGATE=columns.FEATURE_TO_AGGREGATE
    DISCHARGE_ID = config["cycle_detection"]["discharge_state"]

    def extract_discharge_cycles(df,discharge_state):
        mask = (df[STATE_COL]== discharge_state)
        df = df.copy()
        df["cycle_id"] = (mask.ne(mask.shift()).cumsum())
        return df[mask].copy()


    # FEATURE EXTRACTION
    #I want that for each row I have the representative information of a cycle so the aggregated statistics of tlementry_cols
    #I also want some other feature like cycle_id, start_time, end:time, duration_sec, n_samples, mean_sampling_period, gnc_state (most frequent), gnc_submode (most_frequent) and all the missing columns
    def extract_cycle_features(cycle,telemetry_cols):
        feat = {}
        feat["cycle_id"] = (cycle["cycle_id"].iloc[0])
        feat["start_time"] = (cycle[TIMESTAMP_COL].min())
        feat["end_time"] = (cycle[TIMESTAMP_COL].max())
        t = (cycle[TIMESTAMP_COL]- cycle[TIMESTAMP_COL].min()).dt.total_seconds()
        duration = t.max()
        feat["duration_sec"] = duration
        feat["n_samples"] = len(cycle)

        feat["mean_sampling_period"] = (

            np.mean(np.diff(t))

            if len(t) > 1

            else 0

        )
        feat["gnc_state_mode"] = cycle["gnc_tlm_out.state_machine.gnc_state"].mode().iloc[0]
        feat["gnc_submode_mode"] = cycle["gnc_tlm_out.guidance.gnc_submode"].mode().iloc[0]
        feat["gnc_submode_missing_ratio"] = cycle["gnc_tlm_out.guidance.gnc_submode_missing"].mean()

        for col in telemetry_cols:
            if col not in cycle.columns:
                continue

            x = cycle[col].dropna()

            tt = t.loc[x.index]
            feat[f"{col}_mean"] = x.mean()
            feat[f"{col}_std"] = x.std()
            feat[f"{col}_min"] = x.min()
            feat[f"{col}_max"] = x.max()
            feat[f"{col}_median"] = x.median()
            feat[f"{col}_range"] = (x.max() - x.min())
            feat[f"{col}_delta"] = (x.iloc[-1] - x.iloc[0])

            try:
                slope = linregress(tt,x).slope

            except Exception:
                slope = 0

            feat[f"{col}_slope"] = slope

            if duration > 0:
                feat[f"{col}_auc"] = (trapz(x, tt)/ duration)

            else:
                feat[f"{col}_auc"] = (x.mean())

            miss_col = (col + "_missing")

            if miss_col in cycle.columns:
                feat[f"{col}_missing_ratio"] = (cycle[miss_col].mean())

        return feat

    # FEATURE TABLE
    def build_feature_table(cycles):
        telemetry_cols = FEATURES_TO_AGGREGATE
        features = []

        for _, cycle in cycles.groupby("cycle_id"):
            feat = extract_cycle_features(cycle,telemetry_cols)
            features.append(feat)

        return pd.DataFrame(features)


    #MAIN
    df_initial=bf.load_dataset(CLEANED_DATASET)
    if flag==0: #check for training
        print("Checking redundant columns, if 0 they are redundant")
        a = df_initial["display_ssc_tlm_1_pixel_cpu_temp_missing"]
        print("display_ssc_tlm_1_pixel_gpu_temp_missing", (df_initial["display_ssc_tlm_1_pixel_gpu_temp_missing"] != a).sum())
        b = df_initial["display_ssc_tlm_1_pixel_cpu_usage_missing"]
        for c in ["display_ssc_tlm_1_current_4v_missing",
                "display_ssc_tlm_1_current_5v_missing"]:
            print(c, (df_initial[c] != b).sum())
        d=df_initial["lcm_ssc_tlm_0_adc_therm_15_missing"]
        print("lcm_ssc_tlm_0_adc_therm_14_missing",(df_initial["lcm_ssc_tlm_0_adc_therm_14_missing"]!=d).sum())
        

    
    #Also gpu_temp is redundant cause its value and behavior is approximatly very similar to cpu_temp cause the two modules and sensor in the satellites are very close
    df_initial=df_initial.drop(columns=REDUNDANT_COLUMNS)
    # Convert timestamp from string to datetime
    df_initial[TIMESTAMP_COL] = pd.to_datetime(df_initial[TIMESTAMP_COL])
    print("start extracting features")
    cycles = extract_discharge_cycles(df_initial,discharge_state=DISCHARGE_ID)
    cycle_features = build_feature_table(cycles)
    if flag==0:
            bf.Print_database_info(cycle_features)
    bad = cycle_features[cycle_features.isna().any(axis=1)]
    print(bad[["cycle_id", "start_time", "duration_sec", "n_samples"]])
    #drop it
    cycle_features = cycle_features.dropna().reset_index(drop=True)
    cycle_features.to_csv(OUTPUT_FILE,index=False)
    return cycle_features

    

