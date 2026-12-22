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