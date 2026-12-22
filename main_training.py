from Preprocessing.preprocessing_pipeline import run as run_cleaning_file
from Preprocessing.aggregate_cycle_features import run as run_aggregate_cycles
from Preprocessing.adding_target import run as run_add_target
from Models.classification_pipeline import run as run_classification
def main():
    import time
    #Fai partire il cronometro
    start = time.perf_counter()

    #clean the file in input
    df_cleaned=run_cleaning_file()
    #aggregate the discharge cycles of the cleaned file
    df_cycles_aggregated=run_aggregate_cycles()
    #add target for training (classification objective target =(0,1,2)  threshods (10,30,100))
    run_add_target()
    run_classification()


    end=time.perf_counter()
    total_time=end-start
    print()
    print(f"Tutto il preprocessing + training del dataset ci ha impiegato: {total_time:.6f} secondi.")




if __name__ == "__main__":
    main()