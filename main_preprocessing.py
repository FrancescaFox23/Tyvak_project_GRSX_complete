from Preprocessing.preprocessing_pipeline import run as run_cleaning_file
from Preprocessing.aggregate_cycle_features import run as run_aggregate_cycles

#This preprocessing procedure has to be applied to the initial file both for training and inference
#Then in training we will proceed with adding target and train the model
#In inference we wil proceed with the prediction with the choosen model and its parameters

def main():
    import time
    #Fai partire il cronometro
    start = time.perf_counter()

    #df_cleaned=run_cleaning_file()
    df_cycles_aggregated=run_aggregate_cycles()

    end=time.perf_counter()
    total_time=end-start
    print()
    print(f"Tutto il preprocessing del dataset ci ha impiegato: {total_time:.6f} secondi.") #con il dataset iniziale dal 1 settembre al 26 novembre ci impiega 5.6 minuti




if __name__ == "__main__":
    main()