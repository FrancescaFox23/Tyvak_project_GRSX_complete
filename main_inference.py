#file input throught .yaml in Config or passed as parameters
from Utils.config_loader import load_config
from pathlib import Path
import time
from Preprocessing.preprocessing_pipeline import run as run_cleaning_file
from Preprocessing.aggregate_cycle_features import run as run_aggregate_cycles
import numpy as np
import pandas as pd
from Utils import columns
import joblib
import argparse
REDUNDANT_COL=columns.REDUNDANT_AGGREGATION
CATEGORICAL_COL=columns.CATEGORICAL_COL


def main():
    config = load_config()
    inizio = time.perf_counter()
    OUTPUT_FILE = Path(config["paths"]["predictions_file"])
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    PREPROCESSOR_SAVED=config["inference"]["preprocessor_path"]
    MODEL_SAVED=config["inference"]["model_path"]
    parser = argparse.ArgumentParser(description="Inference pipeline")
    parser.add_argument("--input_file",type=str,default=None,help="Path del file di input da preprocessare")
    args = parser.parse_args()
    
    df_cleaned=run_cleaning_file(flag=1,input_file=args.input_file)
    df_cycles_aggregated=run_aggregate_cycles(flag=1)
    df_cycles_aggregated=df_cycles_aggregated.dropna()
    cycle_ids=df_cycles_aggregated["cycle_id"].copy()
    start_time=df_cycles_aggregated["start_time"].copy()
    end_time=df_cycles_aggregated["end_time"].copy()
    df_cycles_aggregated=df_cycles_aggregated.drop(columns=REDUNDANT_COL)

    df_to_normalize=df_cycles_aggregated.copy()
    preprocessor = joblib.load(PREPROCESSOR_SAVED)
    model = joblib.load(MODEL_SAVED)

    print("Checking missing values...")
    print(df_to_normalize.isna().sum(), flush=True)
    print("Checking infinite values...")
    print(np.isinf(df_to_normalize.select_dtypes(include=np.number)).sum(),flush=True)

    for col in CATEGORICAL_COL:
        if col in df_to_normalize.columns:
            df_to_normalize[col] = df_to_normalize[col].astype("category")
    print("\nApplying trained preprocessing...")
    df_normalized=preprocessor.transform(df_to_normalize)

    print("\nGenerating predictions...")
    predictions = model.predict(df_normalized)
    # Probability associated with each class
    probabilities = model.predict_proba(df_normalized)
    # Get class labels in the correct order
    classes = model.classes_
    

    """
    #con modello SVM a volte succede che la predizione != classe più probabile (è una proprietà/limite di SVM a livello teorico, non è un bug del codice)
    #atri modelli invece hanno probabilità e predizione che corrispondono sempre
    #Il seguente codice individua le differenze

    #Classe con probabilità maggiore
    predictions_proba = classes[np.argmax(probabilities, axis=1)]
    
    different_indices = np.where(predictions != predictions_proba)[0]

    print("\nPREDICTION COMPARISON")

    print(f"Total cycles: {len(predictions)}")
    print(f"Different predictions: {len(different_indices)}")

    for i in different_indices:
        print(
            f"\nCycle ID: {cycle_ids.iloc[i]}"
            f"\nSVM prediction: {predictions[i]}"
            f"\nProbability prediction: {predictions_proba[i]}"
            f"\nProbabilities: {probabilities[i]}"
        )
    """
    
    
    # Create output dataframe
    df_predictions = pd.DataFrame({
        "cycle_id": cycle_ids.values,
        "start_time": start_time.values,
        "end_time": end_time.values,
        "target": predictions
    }, index=df_to_normalize.index)

    # Add probability for each class
    for i, class_label in enumerate(classes):
        df_predictions[f"probability_class_{class_label}"] = probabilities[:, i]

    # Add maximum probability (confidence of predicted class)
    df_predictions["confidence"] = probabilities.max(axis=1)

    # Crea e salva il file CSV nella cartella
    df_predictions.to_csv(OUTPUT_FILE, index=False)
    print("\nInference completed!")

    n_cycle=0
    for i, (_, row) in enumerate(df_predictions.iterrows()):
        n_cycle=n_cycle+1
        cycle_id = row["cycle_id"]
        start_time = row["start_time"]
        end_time = row["end_time"]
        target = row["target"]
        confidence = row["confidence"]

        # Classificazione del livello di anomalia
        if target == 2:
            stato = "FORTEMENTE ANOMALO"
        elif target == 1:
            stato = "MEDIAMENTE ANOMALO"
        elif target == 0:
            stato = "ASSENZA DI ANOMALIA O BASSA ANOMALIA"
        else:
            stato = "CLASSE SCONOSCIUTA"

        # Controllo della confidence
        if confidence < 0.7:

            # Probabilità del ciclo corrente
            cycle_probabilities = probabilities[i]

            # Ordina le classi per probabilità decrescente
            sorted_indices = np.argsort(cycle_probabilities)[::-1]

            # Seconda classe più probabile
            second_target = classes[sorted_indices[1]]
            second_probability = cycle_probabilities[sorted_indices[1]]

            # Controllo manuale se le due classi sono 0 e 2 oppure 1-0
            if ((target == 2 and second_target == 0) or (target == 0 and second_target == 2) or (target==1 and second_target==0)) and ((confidence-second_probability)<=0.40):

                stato += " - ATTENZIONE NECESSARIO CONTROLLO MANUALE"

            stato += (
                f" (secondo target={second_target}, "
                f"probabilità={second_probability:.2%}) "
                f"(target={target}, confidence={confidence:.2%})"
            )

        print(f"Il ciclo n_{n_cycle} che inizia {start_time} e finisce {end_time} è un batch {stato} ")


    fine= time.perf_counter()
    tempo_impiegato=fine-inizio
    print()
    print(f"Tutta l'inference ci ha impiegato: {tempo_impiegato:.6f} secondi.")
    


if __name__ == "__main__":
    main()

"""
MIGLIORE MODELLO:
    TARGET                  MODEL    TEST SIZE    train_accuracy   test_accuracy   train_f1     cv_f1      cv_std     test_f1     f1_gap      best parameters
    Classification 0,1,2 ->  SVM         0.2           0.875          0.826923     0.843722    0.736255    0.052676   0.742801    0.100921    {'C': 1, 'gamma': 0.01}
"""