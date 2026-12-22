# Classificazione delle anomalie nei cicli di scarica da telemetria satellitare

Pipeline Python che, partendo dalla telemetria di un satellite (una riga per timestamp), pulisce i dati, li aggrega per **ciclo di scarica** e classifica ogni ciclo in base al livello di anomalia.

| Classe | Significato | Percentuale di broken (%) nel ciclo|
|---|---|---|
| 0 | Assenza di anomalia o bassa anomalia | 0–10% |
| 1 | Mediamente anomalo | da 11% fino a 30% |
| 2 | Fortemente anomalo | da 31% fino a 100% |

## Flusso di lavoro

```
CSV grezzo ─► pulizia ─► aggregazione per ciclo ─┬─► etichettatura ─► training ─► modello salvato
                                                 └─► inferenza (con il modello salvato) ─► predizioni
```

1. **Pulizia**: rimuove i duplicati e il giorno di lancio, trasforma i valori sentinella in Nan, crea gli indicatori `*_missing`, gestisce Nan tramite regole ad hoc per ogni feature.
2. **Aggregazione**: seleziona i timestamp con stato di scarica (`executive_tlm_current_state_id == 20`) e produce una riga per ogni ciclo.
3. **Etichettatura** (solo training): associa il taget ai cicli.
4. **Training**: confronta Random Forest, XGBoost e SVM.
5. **Inferenza**: predice la classe di ogni nuovo ciclo.

## Struttura del progetto

```
.
├── main_preprocessing.py           # pulizia + aggregazione
├── main_training.py                # preprocessing + etichette + training
├── main_inference.py               # predizione su nuovi dati
├── main_features_correlation.py    # analisi delle correlazioni
├── Config/config.yaml              # percorsi e parametri
├── Preprocessing/
│   ├── preprocessing_pipeline.py
│   ├── aggregate_cycle_features.py
│   ├── adding_target.py
│   └── feature_correlation_analysis.py
├── Models/
│   ├── classification_pipeline.py
│   └── Best_savings/               # best_model.pkl, preprocessor.pkl, feature_names.pkl
├── Utils/                          # config, nomi delle colonne, funzioni comuni
├── Data/                           # Original/, Cleaned/, Training/
├── Plots/                          # grafici e analisi
└── Results/                        # predizioni
```

## Installazione

Richiede Python 3.10.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

I file `.pkl` inclusi sono stati salvati con scikit-learn 1.7.2: usa la stessa versione per caricarli.


### Colonne richieste nella telemetria

Se i nomi cambiano, aggiorna `Utils/columns.py` (alcuni sono scritti direttamente anche in `aggregate_cycle_features.py`, riguardanti gnc, colonne ridondanti).

## IMPORTANTE
per evitare problemi di compatibiità, mantenere sempre lo stesso nome e ordine delle feature estratte:
 
- executive_tlm_current_state_id
- gnc_tlm_out.state_machine.gnc_state
- gnc_tlm_out.guidance.gnc_submode
- acquisition_manager_tlm_snapshots_taken
- display_ssc_tlm_1_pixel_cpu_temp
- display_ssc_tlm_1_pixel_gpu_temp
- display_ssc_tlm_1_pixel_display_temp
- display_ssc_tlm_1_pixel_cpu_usage
- display_ssc_tlm_1_current_4v
- display_ssc_tlm_1_current_5v
- display_ssc_tlm_1_pixel_mem_available
- display_ssc_tlm_1_pixel_mem_total
- lcm_ssc_tlm_0_adc_therm_14
- lcm_ssc_tlm_0_adc_therm_15
 
Merging ASOF
Tolerance: 15s

## Utilizzo

Tutti i comandi vanno lanciati **dalla radice del progetto**, perché i percorsi nel file di configurazione sono relativi.

### Solo preprocessing

```bash
python main_preprocessing.py
```

Genera il dataset pulito e quello aggregato in `Data/Cleaned/`.

### Training

```bash
python main_training.py
```

Esegue preprocessing, etichettatura e training. Salva modello e preprocessor in `Models/Best_savings/` (**sovrascrivendo** quelli presenti, quindi per eventuali prove di training è meglio cambiare nome nel .yaml) e i grafici in `Plots/`.

### Inferenza

```bash
python main_inference.py
```

Salva il risultato in `Results/{nome_file}.csv` con le colonne `cycle_id`, `start_time`, `end_time`, `target`, `probability_class_0/1/2`, `confidence`.

A terminale stampa lo stato di ogni batch. Se `confidence` è sotto il 70% mostra anche la seconda classe più probabile, e richiede un **controllo manuale** quando lo scarto è al massimo di 40 punti e la coppia (predetta, seconda) è (2, 0), (0, 2) o (1, 0).

### Analisi delle correlazioni

```bash
python main_features_correlation.py
```

Richiede il dataset aggregato e quello etichettato, quindi va eseguito dopo almeno un training (commentare ultime due righe che utilizzano il file con il target e cambiare .yaml). Produce heatmap, VIF, mutual information e suggerimenti sulle feature ridondanti in `Plots/Correlation/`. 

## Feature

Per temperatura CPU, utilizzo CPU, ADC 15, snapshot, correnti 4V e 5V e memoria disponibile vengono calcolate per ciclo: media, deviazione standard, minimo, massimo, mediana, range, delta, pendenza, AUC normalizzata sulla durata e, dove disponibile, frazione di valori mancanti.

A queste si aggiungono durata, numero di campioni, periodo medio di campionamento, moda di stato e sottomodo GNC e frazione di sottomodo mancante.

## Etichettatura

Ogni riga della ground truth viene associata al ciclo con l'inizio più vicino nel tempo. Ai cicli senza corrispondenza viene assegnata un'etichetta con una regola:

- meno di 20 campioni → classe 2
- almeno 20 campioni → classe 0

Il file `classification_anomaly_label_only_truth.csv`, usato per il training, contiene i cicli compresi tra la prima e l'ultima data della ground truth, **inclusi quelli etichettati con la regola** (cambiare questa regola se è necessario).

## Risultati

Dati dal 15 ottobre al 5 novembre 2026, 260 cicli, split 80/20 stratificato, cross-validation a 5 fold.

| Modello | Train accuracy | Test accuracy | Train F1 | CV F1 | Test F1 |
|---|---|---|---|---|---|
| **SVM** (`C=1`, `gamma=0.01`) | 0.875 | 0.827 | 0.844 | 0.736 | **0.743** |
| Random Forest | 0.986 | 0.788 | 0.982 | 0.801 | 0.668 |
| XGBoost | 1.000 | 0.769 | 1.000 | 0.789 | 0.648 |

L'F1 è la media macro. La SVM ha il miglior risultato sul test e il minor divario tra train e test.

## Limiti noti

- Il modello vincente è scelto in base all'F1 sul test set e minore gap tra train e test, per evitare overfitting. Il test set contiene solo 52 cicli. Valutare di trainare di nuovo in futuro, con più dati, riprovando test size e parametri diversi e salvando il nuovo modello miglire
- `n_samples` è sia una feature sia il criterio per etichettare i cicli senza ground truth: per quei cicli il modello può imparare la regola invece dell'anomalia. (probabilmente comunque vero guardando da grafana)
- Con la SVM, `target` (da `predict`) può differire dalla classe con probabilità massima. In quel caso `confidence` si riferisce a quest'ultima e non a `target`.

## Configurazione

In `Config/config.yaml` si modificano percorsi, valori sentinella, gap massimo di interpolazione, giorno di lancio da escludere, stato di scarica, quota di test (`validation_split`), seed e percorsi del modello per l'inferenza. Le griglie degli iperparametri sono invece definiti in `classification_pipeline.py`.


## OLD FILES
Nella cartella Old_files c'è tutto il progetto completo che ha portato alla scelta del target e del modello adatto.
