def run():
    import numpy as np
    import pandas as pd
    from Utils import basic_functions as bf
    from Utils.config_loader import load_config
    from Utils import columns
    

    config = load_config()
    INITIAL_DATASET = config["paths"]["training_aggregated_cycles"]
    GROUND_TRUTH=config["paths"]["ground_truth_broken"]
    OUTPUTFILE_SMALL=config["paths"]["classification_anomaly_label_only_truth"]
    OUTPUT_FILE_COMPLETE=config["paths"]["classification_anomaly_label_partially_truth"]
    TIMESTAMP_COL=columns.TIMESTAMP_COL
    MIN_CYCLES_LENGTH=20
    


    def complete_missing_labels(df,min_cycle_length):
        """
        Complete target after ground truth matching.

        Rules:
        
        - already labeled cycles -> keep existing label
        - unlabeled cycles:
            * cycle length < min_cycle_length -> label = 2
            * otherwise -> label = 0
        """

        print("completing missing target\n")
        df = df.copy()

        missing_mask = df["target"].isna()
        df.loc[missing_mask & (df["n_samples"] < min_cycle_length), "target"] = 2
        df.loc[missing_mask & (df["n_samples"] >= min_cycle_length), "target"] = 0

        print(f"Already labeled cycles: {(~missing_mask).sum()}")
        print(f"Cycles labeled 100: {(missing_mask & (df['n_samples'] < min_cycle_length)).sum()}")
        print(f"Cycles labeled 0: {(missing_mask & (df['n_samples'] >= min_cycle_length)).sum()}")
        return df

    def extract_training_window(df, df_ground_truth, timestamp_col, margin_cycles=0):
        """
        Return only the cycles between the first and the last cycle matched
        to the ground truth (both included).

        The first/last cycle is the one whose start_time is nearest to the
        min/max ground-truth timestamp, consistently with the labeling step.

        Parameters
        ----------
        margin_cycles : int, optional
            Number of extra cycles to keep before the first and after the last one.
        """
        df = df.copy()
        df["start_time"] = pd.to_datetime(df["start_time"])
        df = df.sort_values("start_time").reset_index(drop=True)

        gt_times = pd.to_datetime(df_ground_truth[timestamp_col])
        gt_first, gt_last = gt_times.min(), gt_times.max()

        # Ciclo con start_time più vicino al primo e all'ultimo timestamp GT
        first_idx = (df["start_time"] - gt_first).abs().idxmin()
        last_idx = (df["start_time"] - gt_last).abs().idxmin()

        first_idx = max(first_idx - margin_cycles, 0)
        last_idx = min(last_idx + margin_cycles, len(df) - 1)

        df_window = df.loc[first_idx:last_idx].reset_index(drop=True)

        print(f"GT window: {gt_first} -> {gt_last}")
        print(f"Cycle window: {df.loc[first_idx, 'start_time']} -> {df.loc[last_idx, 'start_time']}")
        print(f"Cycles kept: {len(df_window)} / {len(df)}")
        print(f"Target distribution:\n{df_window['target'].value_counts(dropna=False)}")
        return df_window
                

    # MAIN
    df_initial=bf.load_dataset(INITIAL_DATASET)
    df_ground_truth=bf.load_dataset(GROUND_TRUTH)
    df_ground_truth[TIMESTAMP_COL] = pd.to_datetime(df_ground_truth[TIMESTAMP_COL])
    df_initial["start_time"] = pd.to_datetime(df_initial["start_time"])
    df_initial = df_initial.sort_values("start_time").reset_index(drop=True)
    df_ground_truth = df_ground_truth.sort_values(TIMESTAMP_COL).reset_index(drop=True)
    df_initial["target"] = pd.Series(pd.NA, index=df_initial.index, dtype="Int64")

    # take two dataframe input, the otput is a merge of them based on the timestamp column, adding target with respect to broken column lefting Nan to all other timestamp 
    #If there is not a directly correspondance look for the timestamp in the aggregated_cycles datset and take the one that is the nearest
    matched = pd.merge_asof(
        df_ground_truth,
        df_initial[["cycle_id", "start_time"]].reset_index(),
        left_on=TIMESTAMP_COL,
        right_on="start_time",
        direction="nearest",
    )
    matched["delta"] = (matched[TIMESTAMP_COL] - matched["start_time"]).abs()

    # GT che finiscono sullo stesso ciclo
    dup_mask = matched.duplicated("cycle_id", keep=False)
    if dup_mask.any():
        print("GT associati allo stesso ciclo:\n")
        print(matched.loc[dup_mask, [TIMESTAMP_COL, "cycle_id", "broken", "start_time", "delta"]]
                    .sort_values("cycle_id"))
        conflicts = matched[dup_mask].groupby("cycle_id")["broken"].nunique()
        print("Cicli con label in conflitto:", (conflicts > 1).sum())

    # Tengo per ogni ciclo il GT più vicino
    matched = matched.sort_values("delta").drop_duplicates(subset="cycle_id", keep="first")

    #target =0 if broken in [0,10], target=1 if broken in[11,30], target=2 if broken in [31,100]
    target_values = pd.cut(
        matched["broken"],
        bins=[0, 10, 30, 100],
        labels=[0, 1, 2],
        include_lowest=True
    ).astype("Int64")


    df_initial.loc[matched["index"].values,"target"]= target_values.values
    
    # there are some cycle in the ground truth that are labeled however in graphana and in the original file this cycle are associated with state 11 so in that moment the
    # satellite should not do anythings or using pixels
    # this cycles in the file are associated to CPR status?

    df_completed=complete_missing_labels(df_initial,MIN_CYCLES_LENGTH)
    print("Info for completed dataset\n")
    bf.Print_database_info(df_completed)
    bf.Save_cleaned_file(OUTPUT_FILE_COMPLETE,df_completed)


    df_only_truth = extract_training_window(df_completed,df_ground_truth,TIMESTAMP_COL)
    #df_only_truth=bf.Construct_target_variable(df_only_truth)
    print("Info for only ground truth dataset\n")
    bf.Print_database_info(df_only_truth)
    bf.Save_cleaned_file(OUTPUTFILE_SMALL,df_only_truth)
    print("\nONLY TRUTH DISTRIBUTION")
    print(df_only_truth["target"].value_counts(dropna=False))
    return