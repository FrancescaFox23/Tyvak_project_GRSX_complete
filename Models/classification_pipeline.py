#input file: final dataset
#columns not neeed for the training: cycle_id, start_time,end_time,
#not needed cause constant acquisition_manager_tlm_snapshots_taken_min
#target can be 0,1,2 where 0 means no anomaly, 1 means anomaly in [11,30] and 2 means anomaly in [31,100]

def run():
    import os
    import numpy as np
    import pandas as pd
    import matplotlib
    import joblib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from datetime import datetime
    def log(message):
        print(
            f"[{datetime.now().strftime('%H:%M:%S')}] {message}",
            flush=True
        )
    from Utils.config_loader import load_config
    from sklearn.model_selection import (train_test_split,GridSearchCV)
    from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix,ConfusionMatrixDisplay
    from sklearn.ensemble import RandomForestClassifier
    from xgboost import XGBClassifier
    from sklearn.svm import SVC
    from sklearn.pipeline import Pipeline
    from Utils import columns
    from pathlib import Path
    from sklearn.preprocessing import StandardScaler
    from sklearn.preprocessing import OneHotEncoder
    from sklearn.compose import ColumnTransformer
    from sklearn.model_selection import StratifiedKFold
    from sklearn.inspection import permutation_importance

    config = load_config()
    INPUT_FILE = config["paths"]["final_dataset"]
    TARGET_COL=config["training"]["target_column"]
    CATEGORICAL_COL=columns.CATEGORICAL_COL
    REDUNDANT_COL=columns.REDUNDANT_AGGREGATION
    TEST_SIZE=config["training"]["validation_split"]
    PLOT_DIR=config["plots"]["classification"]
    Path(PLOT_DIR).mkdir(
                parents=True,
                exist_ok=True
            )
    print("PLOT_DIR =", PLOT_DIR)
    print(type(PLOT_DIR))

    MODEL_DIR = config["paths"]["model_savings"]
    Path(MODEL_DIR).mkdir(parents=True, exist_ok=True)

    def Classification_models_Training(df_cleaned, target_name):
        log("Starting classification training procedure...")
        df = df_cleaned.copy()
        excluded_cols = [
            target_name,
        ]

        feature_names = [
            c for c in df.columns
            if c not in excluded_cols
        ]

        #trasformare le colonne in categorical colum come tipo categorico e applicarci onehotencoding
        #applicare Standard scaler a tutte le altre feature in feture_names

        log("Creating X and y...")
        X = df[feature_names].copy()
        y = df[target_name]

        """
        #remove correlated features
        corr = X.corr().abs()
        upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
        to_drop = [
            c for c in upper.columns
            if any(upper[c] > 0.95)
        ]
        log(f"Highly correlated columns removed: {len(to_drop)}")
        print(to_drop)

        X = X.drop(columns=to_drop)
        feature_names = X.columns.tolist()
    
        """
        
        
        # Identify categorical and numerical features
        categorical_features = [
            col for col in CATEGORICAL_COL
            if col in feature_names
        ]

        numerical_features = [
            col for col in feature_names
            if col not in categorical_features
        ]

        log(f"Categorical features: {categorical_features}")
        log(f"Numerical features: {numerical_features}")

        # Convert categorical columns to category dtype
        for col in categorical_features:
            X[col] = X[col].astype("category")
        

        log(f"Dataset shape: {df.shape}")
        log(f"X shape: {X.shape}")
        log(f"y shape: {y.shape}")
        log(f"Number of features: {len(feature_names)}")

        log("Checking missing values...")
        print(X.isna().sum(), flush=True)

        log("Checking infinite values...")
        print(np.isinf(X.select_dtypes(include=np.number)).sum(),flush=True)

        log("Checking target...")
        print(y.describe(), flush=True)

        log("Starting train/test split...")
        X_train_cv, X_test, y_train_cv, y_test = train_test_split(X, y, shuffle=True, test_size=TEST_SIZE, random_state=42, stratify=y)

        log("Creating preprocessing pipeline...")
        
        transformers = []

        # One-Hot Encoding for categorical features
        if categorical_features:
            transformers.append(
                ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
            )

        # Standard Scaling for numerical features
        if numerical_features:
            transformers.append(
                ("num", StandardScaler(), numerical_features)
            )

        preprocessor = ColumnTransformer(
            transformers=transformers,
            remainder="drop"
        )
        log("Fitting preprocessing on training data...")
        X_train_cv = preprocessor.fit_transform(X_train_cv)

        log("Transforming test data...")
        X_test = preprocessor.transform(X_test)

        log(f"Preprocessed X_train_cv shape: {X_train_cv.shape}")
        log(f"Preprocessed X_test shape: {X_test.shape}")
        plt.figure(figsize=(10, 5))
        plt.hist(y, bins=100)
        plt.xlabel("Anomaly label")
        plt.ylabel("Frequency")
        plt.title("Target distribution")
        plt.savefig(
                    os.path.join(
                        PLOT_DIR,
                        "target_distribution.png"
                    )
                )
            
        plt.close()

        log(f"Training samples: {len(X_train_cv)}")
        log(f"Test samples: {len(X_test)}")
        print("TRAIN TARGET")
        print(y_train_cv.describe())
        print("\nTEST TARGET")
        print(y_test.describe())


        log("Initializing models...")
        
        param_grids = {
            "RandomForest": {
                "model": RandomForestClassifier(
                        random_state=42,
                        n_jobs=-1,
                        class_weight="balanced"
                    ),
                    "params": {
                        "n_estimators": [100, 300, 500],
                        "max_depth": [5, 10, 20, None],
                        "min_samples_split": [2, 5, 10],
                        "min_samples_leaf": [1, 2, 5]
                    }
            },

            "XGBoost": {
                "model": XGBClassifier(
                        objective="multi:softmax",
                        num_class=3,
                        random_state=42,
                        eval_metric="mlogloss"
                    ),
                    "params": {
                        "n_estimators": [100, 300],
                        "max_depth": [3, 5, 7],
                        "learning_rate": [0.01, 0.05, 0.1],
                        "subsample": [0.8, 1.0],
                        "colsample_bytree": [0.8, 1.0]
                    }
            },

            "SVM": {
                "model": SVC(class_weight="balanced",probability=True,random_state=42),
                    "params": {
                        "C": [0.1, 1, 10],
                        "gamma": ["scale", 0.1, 0.01]
                    }
            }
        }

        cv = StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
        results_cv = {}
        optimized_models = {}

        for model_name, model_config in param_grids.items():
            log(f"Training {model_name}")
            grid = GridSearchCV(
                estimator=model_config["model"],
                param_grid=model_config["params"],
                cv=cv,
                scoring="f1_macro",
                n_jobs=-1,
                verbose=1
            )

            grid.fit(X_train_cv, y_train_cv)
            best_model = grid.best_estimator_
            optimized_models[model_name] = best_model
            log(f"Best parameters: {grid.best_params_}")
            log(f"Best CV score: {grid.best_score_:.4f}")


            # TRAIN METRICS
            train_pred = best_model.predict(X_train_cv)
            train_acc = accuracy_score(y_train_cv,train_pred)
            train_f1 = f1_score(y_train_cv,train_pred,average="macro")

            # TEST METRICS
            y_pred = best_model.predict(X_test)
            test_acc = accuracy_score(y_test,y_pred)
            test_f1 = f1_score(y_test,y_pred,average="macro")
            f1_gap = train_f1 - test_f1
            cv_mean = grid.cv_results_["mean_test_score"][grid.best_index_]
            cv_std = grid.cv_results_["std_test_score"][grid.best_index_]

            print("\n")
            print(f"MODEL: {model_name}")
            print(f"Train Accuracy : {train_acc:.4f}")
            print(f"Test Accuracy  : {test_acc:.4f}")
            print(f"Train F1       : {train_f1:.4f}")
            print(f"CV F1          : {cv_mean:.4f}")
            print(f"CV Std         : {cv_std:.4f}")
            print(f"Test F1        : {test_f1:.4f}")
            print(f"F1 Gap         : {f1_gap:.4f}")

            if f1_gap > 0.15:
                print("WARNING: Strong overfitting detected")

            elif f1_gap > 0.08:
                print("WARNING: Moderate overfitting detected")

            else:
                print("Generalization looks good")

            print("\nClassification Report")
            print(classification_report(y_test,y_pred))

            cm = confusion_matrix(y_test,y_pred)
            print("\nConfusion Matrix")
            print(cm)

            disp = ConfusionMatrixDisplay(
                confusion_matrix=cm,
                display_labels=["Healthy","Partial","Broken"]
            )

            disp.plot()

            plt.savefig(
                os.path.join(
                    PLOT_DIR,
                    f"{model_name}_confusion_matrix.png"
                )
            )

            plt.close()

            results_cv[model_name] = {
                "train_accuracy": train_acc,
                "test_accuracy": test_acc,
                "train_f1": train_f1,
                "cv_f1": cv_mean,
                "cv_std": cv_std,
                "test_f1": test_f1,
                "f1_gap": f1_gap,
                "best_params": str(grid.best_params_)
            }


        # RESULTS TABLE
        results_df = (
            pd.DataFrame(results_cv)
            .T
            .sort_values(
                "test_f1",
                ascending=False
            )
        )

        print("\n")
        print("FINAL RESULTS")
        print(results_df)
        results_df.to_csv(
            os.path.join(
                PLOT_DIR,
                "binary_classification_results.csv"
            )
        )

        # WINNER MODEL
        best_model_name = max(
            results_cv,
            key=lambda x: results_cv[x]["test_f1"]
        )
        best_model = optimized_models[best_model_name]

        log(f"Winner model: {best_model_name}")
        # Predizioni originali del modello
        pred_original = best_model.predict(X_test)

        # Predizioni basate sulla probabilità massima
        probabilities = best_model.predict_proba(X_test)

        classes = best_model.classes_
        pred_proba = classes[np.argmax(probabilities, axis=1)]

        print("\n========== PREDICTION COMPARISON ==========")

        print("\nORIGINAL PREDICTIONS")
        print(classification_report(y_test, pred_original))

        print("\nPROBABILITY-BASED PREDICTIONS")
        print(classification_report(y_test, pred_proba))

        print("\nNumber of different predictions:")
        print(np.sum(pred_original != pred_proba))
        
        predictions = best_model.predict(X_test)
        accuracy = accuracy_score(y_test,predictions)
        f1 = f1_score(y_test,predictions,average="macro")

        print("\n========== FINAL TEST RESULTS ==========")

        print(f"Winner Model : {best_model_name}")
        print(f"Winner Parameters : {results_cv[best_model_name]['best_params']}")
        print(f"Accuracy     : {accuracy:.4f}")
        print(f"F1-score_macro    : {f1:.4f}")

        ConfusionMatrixDisplay.from_predictions(y_test,predictions)
        plt.savefig(
            os.path.join(
                PLOT_DIR,
                "best_model_confusion_matrix.png"
            )
        )
        plt.close()
        

        feature_names_transformed = (preprocessor.get_feature_names_out())
        return (best_model,predictions,accuracy,f1,X_test,y_test.values,X,y,feature_names_transformed,preprocessor,feature_names)


    #MAIN
    df_initial=pd.read_csv(INPUT_FILE)
    df_initial=df_initial.dropna()
    df_initial=df_initial.drop(columns=REDUNDANT_COL)
    print(df_initial.info())
    best_model,predictions,accuracy,f1,X_test,y_test,X,y,feature_names_transformed,preprocessor,feature_names = Classification_models_Training(df_initial,TARGET_COL)
    # SAVE TRAINED MODEL AND PREPROCESSOR

    joblib.dump(best_model, os.path.join(MODEL_DIR, "best_model.pkl"))

    joblib.dump(preprocessor, os.path.join(MODEL_DIR, "preprocessor.pkl"))

    joblib.dump(feature_names, os.path.join(MODEL_DIR, "feature_names.pkl"))

    print("\nModel and preprocessing objects saved successfully!")

    if hasattr(best_model, "feature_importances_"):

        importances = best_model.feature_importances_
        importance_df = pd.DataFrame({
            "feature": feature_names_transformed,
            "importance": importances
        })

    else:

        result = permutation_importance(best_model,X_test,y_test,n_repeats=20,random_state=42,scoring="f1_macro")

        importance_df = pd.DataFrame({
            "feature": feature_names_transformed,
            "importance": result.importances_mean
        })

    importance_df = importance_df.sort_values("importance", ascending=False)

    print("\nTOP 20 FEATURES")
    print(importance_df.head(20))



"""
DATASET DAL 15 OTTOBRE al 5 NOVEMBRE 2026

FOR TEST SIZE=0.2
[14:51:56] Training samples: 208
[14:51:56] Test samples: 52
TRAIN TARGET
count    208.000000
mean       0.634615
std        0.851911
min        0.000000
25%        0.000000
50%        0.000000
75%        1.000000
max        2.000000
Name: target, dtype: float64

TEST TARGET
count    52.000000
mean      0.634615
std       0.863846
min       0.000000
25%       0.000000
50%       0.000000
75%       1.250000
max       2.000000
Name: target, dtype: float64
[14:51:56] Initializing models...
[14:51:56] Training RandomForest
Fitting 5 folds for each of 108 candidates, totalling 540 fits
[14:53:06] Best parameters: {'max_depth': 10, 'min_samples_leaf': 2, 'min_samples_split': 2, 'n_estimators': 500}
[14:53:06] Best CV score: 0.8011


MODEL: RandomForest
Train Accuracy : 0.9856
Test Accuracy  : 0.7885
Train F1       : 0.9817
CV F1          : 0.8011
CV Std         : 0.0598
Test F1        : 0.6681
F1 Gap         : 0.3136
WARNING: Strong overfitting detected

Classification Report
              precision    recall  f1-score   support

           0       0.89      0.97      0.93        32
           1       0.50      0.57      0.53         7
           2       0.67      0.46      0.55        13

    accuracy                           0.79        52
   macro avg       0.68      0.67      0.67        52
weighted avg       0.78      0.79      0.78        52


Confusion Matrix
[[31  1  0]
 [ 0  4  3]
 [ 4  3  6]]
[14:53:07] Training XGBoost
Fitting 5 folds for each of 72 candidates, totalling 360 fits
[14:53:46] Best parameters: {'colsample_bytree': 1.0, 'learning_rate': 0.05, 'max_depth': 7, 'n_estimators': 100, 'subsample': 0.8}
[14:53:46] Best CV score: 0.7889


MODEL: XGBoost
Train Accuracy : 1.0000
Test Accuracy  : 0.7692
Train F1       : 1.0000
CV F1          : 0.7889
CV Std         : 0.0598
Test F1        : 0.6482
F1 Gap         : 0.3518
WARNING: Strong overfitting detected

Classification Report
              precision    recall  f1-score   support

           0       0.82      0.97      0.89        32
           1       0.60      0.86      0.71         7
           2       0.75      0.23      0.35        13

    accuracy                           0.77        52
   macro avg       0.72      0.69      0.65        52
weighted avg       0.77      0.77      0.73        52


Confusion Matrix
[[31  1  0]
 [ 0  6  1]
 [ 7  3  3]]
[14:53:46] Training SVM
Fitting 5 folds for each of 9 candidates, totalling 45 fits
[14:53:46] Best parameters: {'C': 1, 'gamma': 0.01}
[14:53:46] Best CV score: 0.7363


MODEL: SVM
Train Accuracy : 0.8750
Test Accuracy  : 0.8269
Train F1       : 0.8437
CV F1          : 0.7363
CV Std         : 0.0527
Test F1        : 0.7428
F1 Gap         : 0.1009
WARNING: Moderate overfitting detected

Classification Report
              precision    recall  f1-score   support

           0       0.89      0.97      0.93        32
           1       0.62      0.71      0.67         7
           2       0.78      0.54      0.64        13

    accuracy                           0.83        52
   macro avg       0.76      0.74      0.74        52
weighted avg       0.82      0.83      0.82        52


Confusion Matrix
[[31  1  0]
 [ 0  5  2]
 [ 4  2  7]]


FINAL RESULTS
             train_accuracy test_accuracy  train_f1     cv_f1    cv_std   test_f1    f1_gap                                        best_params
SVM                   0.875      0.826923  0.843722  0.736255  0.052676  0.742801  0.100921                            {'C': 1, 'gamma': 0.01}
RandomForest       0.985577      0.788462  0.981667  0.801124  0.059818  0.668054  0.313613  {'max_depth': 10, 'min_samples_leaf': 2, 'min_...
XGBoost                 1.0      0.769231       1.0  0.788904  0.059843  0.648179  0.351821  {'colsample_bytree': 1.0, 'learning_rate': 0.0...
[14:53:46] Winner model: SVM

========== FINAL TEST RESULTS ==========
Winner Model : SVM
Accuracy     : 0.8269
F1-score_macro    : 0.7428

TOP 20 FEATURES
                                              feature  importance
22       num__display_ssc_tlm_1_pixel_cpu_usage_delta    0.043150
41  num__acquisition_manager_tlm_snapshots_taken_d...    0.028155
42  num__acquisition_manager_tlm_snapshots_taken_s...    0.024970
35      num__lcm_ssc_tlm_0_adc_therm_15_missing_ratio    0.016295
52            num__display_ssc_tlm_1_current_4v_slope    0.004097
18         num__display_ssc_tlm_1_pixel_cpu_usage_min    0.000976
0                           cat__gnc_submode_mode_2.0    0.000000
1                             cat__gnc_state_mode_5.0    0.000000
65     num__display_ssc_tlm_1_pixel_mem_available_min    0.000000
64     num__display_ssc_tlm_1_pixel_mem_available_std    0.000000
59            num__display_ssc_tlm_1_current_5v_range    0.000000
55              num__display_ssc_tlm_1_current_5v_std    0.000000
49           num__display_ssc_tlm_1_current_4v_median    0.000000
54             num__display_ssc_tlm_1_current_5v_mean    0.000000
28                num__lcm_ssc_tlm_0_adc_therm_15_min    0.000000
15  num__display_ssc_tlm_1_pixel_cpu_temp_missing_...    0.000000
39  num__acquisition_manager_tlm_snapshots_taken_m...    0.000000
33              num__lcm_ssc_tlm_0_adc_therm_15_slope    0.000000
66     num__display_ssc_tlm_1_pixel_mem_available_max    0.000000
62              num__display_ssc_tlm_1_current_5v_auc    0.000000

Tutto il training sul modello di classificazione ci ha impiegato: 113.626666 secondi.

For test size=0.1
[14:58:40] Training samples: 234
[14:58:40] Test samples: 26
TRAIN TARGET
count    234.000000
mean       0.636752
std        0.854486
min        0.000000
25%        0.000000
50%        0.000000
75%        1.000000
max        2.000000
Name: target, dtype: float64

TEST TARGET
count    26.000000
mean      0.615385
std       0.852147
min       0.000000
25%       0.000000
50%       0.000000
75%       1.000000
max       2.000000
Name: target, dtype: float64
[14:58:40] Initializing models...
[14:58:40] Training RandomForest
Fitting 5 folds for each of 108 candidates, totalling 540 fits
[14:59:54] Best parameters: {'max_depth': 5, 'min_samples_leaf': 1, 'min_samples_split': 5, 'n_estimators': 500}
[14:59:54] Best CV score: 0.7973


MODEL: RandomForest
Train Accuracy : 0.9530
Test Accuracy  : 0.7692
Train F1       : 0.9494
CV F1          : 0.7973
CV Std         : 0.0583
Test F1        : 0.6476
F1 Gap         : 0.3018
WARNING: Strong overfitting detected

Classification Report
              precision    recall  f1-score   support

           0       0.79      0.94      0.86        16
           1       0.67      1.00      0.80         4
           2       1.00      0.17      0.29         6

    accuracy                           0.77        26
   macro avg       0.82      0.70      0.65        26
weighted avg       0.82      0.77      0.72        26


Confusion Matrix
[[15  1  0]
 [ 0  4  0]
 [ 4  1  1]]
[14:59:54] Training XGBoost
Fitting 5 folds for each of 72 candidates, totalling 360 fits
[15:00:41] Best parameters: {'colsample_bytree': 0.8, 'learning_rate': 0.05, 'max_depth': 7, 'n_estimators': 100, 'subsample': 1.0}
[15:00:41] Best CV score: 0.8001


MODEL: XGBoost
Train Accuracy : 1.0000
Test Accuracy  : 0.6923
Train F1       : 1.0000
CV F1          : 0.8001
CV Std         : 0.0427
Test F1        : 0.5265
F1 Gap         : 0.4735
WARNING: Strong overfitting detected

Classification Report
              precision    recall  f1-score   support

           0       0.79      0.94      0.86        16
           1       0.50      0.50      0.50         4
           2       0.33      0.17      0.22         6

    accuracy                           0.69        26
   macro avg       0.54      0.53      0.53        26
weighted avg       0.64      0.69      0.66        26


Confusion Matrix
[[15  1  0]
 [ 0  2  2]
 [ 4  1  1]]
[15:00:41] Training SVM
Fitting 5 folds for each of 9 candidates, totalling 45 fits
[15:00:41] Best parameters: {'C': 10, 'gamma': 0.01}
[15:00:41] Best CV score: 0.7559


MODEL: SVM
Train Accuracy : 0.9530
Test Accuracy  : 0.8077
Train F1       : 0.9516
CV F1          : 0.7559
CV Std         : 0.0307
Test F1        : 0.7617
F1 Gap         : 0.1899
WARNING: Strong overfitting detected

Classification Report
              precision    recall  f1-score   support

           0       0.83      0.94      0.88        16
           1       1.00      0.75      0.86         4
           2       0.60      0.50      0.55         6

    accuracy                           0.81        26
   macro avg       0.81      0.73      0.76        26
weighted avg       0.81      0.81      0.80        26


Confusion Matrix
[[15  0  1]
 [ 0  3  1]
 [ 3  0  3]]


FINAL RESULTS
             train_accuracy test_accuracy  train_f1     cv_f1    cv_std   test_f1    f1_gap                                        best_params
SVM                0.952991      0.807692  0.951578  0.755882  0.030652   0.76165  0.189928                           {'C': 10, 'gamma': 0.01}
RandomForest       0.952991      0.769231  0.949432  0.797259  0.058343  0.647619  0.301813  {'max_depth': 5, 'min_samples_leaf': 1, 'min_s...
XGBoost                 1.0      0.692308       1.0  0.800107  0.042737  0.526455  0.473545  {'colsample_bytree': 0.8, 'learning_rate': 0.0...
[15:00:41] Winner model: SVM

========== FINAL TEST RESULTS ==========
Winner Model : SVM
Accuracy     : 0.8077
F1-score_macro    : 0.7617

TOP 20 FEATURES
                                              feature  importance
22       num__display_ssc_tlm_1_pixel_cpu_usage_delta    0.091290
12        num__display_ssc_tlm_1_pixel_cpu_temp_delta    0.087531
41  num__acquisition_manager_tlm_snapshots_taken_d...    0.073922
5                      num__gnc_submode_missing_ratio    0.064638
60            num__display_ssc_tlm_1_current_5v_delta    0.050462
61            num__display_ssc_tlm_1_current_5v_slope    0.044510
35      num__lcm_ssc_tlm_0_adc_therm_15_missing_ratio    0.028400
20      num__display_ssc_tlm_1_pixel_cpu_usage_median    0.027842
52            num__display_ssc_tlm_1_current_4v_slope    0.010977
17         num__display_ssc_tlm_1_pixel_cpu_usage_std    0.009254
7           num__display_ssc_tlm_1_pixel_cpu_temp_std    0.007864
11        num__display_ssc_tlm_1_pixel_cpu_temp_range    0.006372
9           num__display_ssc_tlm_1_pixel_cpu_temp_max    0.006372
29                num__lcm_ssc_tlm_0_adc_therm_15_max    0.004210
4                           num__mean_sampling_period    0.003932
3                                      num__n_samples    0.003932
56              num__display_ssc_tlm_1_current_5v_min    0.002844
69   num__display_ssc_tlm_1_pixel_mem_available_delta    0.002844
67  num__display_ssc_tlm_1_pixel_mem_available_median    0.002644
2                                   num__duration_sec    0.000000

Tutto il training sul modello di classificazione ci ha impiegato: 124.616984 secondi.

FOR TEST SIZE=0.05
[15:04:08] Checking target...
count    260.000000
mean       0.634615
std        0.852633
min        0.000000
25%        0.000000
50%        0.000000
75%        1.000000
max        2.000000
Name: target, dtype: float64
[15:04:08] Starting train/test split...
[15:04:08] Creating preprocessing pipeline...
[15:04:08] Fitting preprocessing on training data...
[15:04:08] Transforming test data...
[15:04:08] Preprocessed X_train_cv shape: (247, 72)
[15:04:08] Preprocessed X_test shape: (13, 72)
[15:04:08] Training samples: 247
[15:04:08] Test samples: 13
TRAIN TARGET
count    247.000000
mean       0.635628
std        0.853511
min        0.000000
25%        0.000000
50%        0.000000
75%        1.000000
max        2.000000
Name: target, dtype: float64

TEST TARGET
count    13.000000
mean      0.615385
std       0.869718
min       0.000000
25%       0.000000
50%       0.000000
75%       1.000000
max       2.000000
Name: target, dtype: float64
[15:04:08] Initializing models...
[15:04:08] Training RandomForest
Fitting 5 folds for each of 108 candidates, totalling 540 fits
[15:05:25] Best parameters: {'max_depth': 10, 'min_samples_leaf': 1, 'min_samples_split': 5, 'n_estimators': 100}
[15:05:25] Best CV score: 0.7813


MODEL: RandomForest
Train Accuracy : 0.9879
Test Accuracy  : 0.6923
Train F1       : 0.9864
CV F1          : 0.7813
CV Std         : 0.0783
Test F1        : 0.5745
F1 Gap         : 0.4119
WARNING: Strong overfitting detected

Classification Report
              precision    recall  f1-score   support

           0       0.78      0.88      0.82         8
           1       0.50      0.50      0.50         2
           2       0.50      0.33      0.40         3

    accuracy                           0.69        13
   macro avg       0.59      0.57      0.57        13
weighted avg       0.67      0.69      0.68        13


Confusion Matrix
[[7 1 0]
 [0 1 1]
 [2 0 1]]
[15:05:25] Training XGBoost
Fitting 5 folds for each of 72 candidates, totalling 360 fits
[15:06:17] Best parameters: {'colsample_bytree': 0.8, 'learning_rate': 0.01, 'max_depth': 5, 'n_estimators': 300, 'subsample': 0.8}
[15:06:17] Best CV score: 0.7783


MODEL: XGBoost
Train Accuracy : 0.9879
Test Accuracy  : 0.6154
Train F1       : 0.9863
CV F1          : 0.7783
CV Std         : 0.0675
Test F1        : 0.4259
F1 Gap         : 0.5604
WARNING: Strong overfitting detected

Classification Report
              precision    recall  f1-score   support

           0       0.70      0.88      0.78         8
           1       0.50      0.50      0.50         2
           2       0.00      0.00      0.00         3

    accuracy                           0.62        13
   macro avg       0.40      0.46      0.43        13
weighted avg       0.51      0.62      0.56        13


Confusion Matrix
[[7 1 0]
 [0 1 1]
 [3 0 0]]
[15:06:17] Training SVM
Fitting 5 folds for each of 9 candidates, totalling 45 fits
[15:06:17] Best parameters: {'C': 10, 'gamma': 'scale'}
[15:06:17] Best CV score: 0.7767


MODEL: SVM
Train Accuracy : 0.9676
Test Accuracy  : 0.7692
Train F1       : 0.9663
CV F1          : 0.7767
CV Std         : 0.0414
Test F1        : 0.7044
F1 Gap         : 0.2619
WARNING: Strong overfitting detected

Classification Report
              precision    recall  f1-score   support

           0       0.88      0.88      0.88         8
           1       1.00      0.50      0.67         2
           2       0.50      0.67      0.57         3

    accuracy                           0.77        13
   macro avg       0.79      0.68      0.70        13
weighted avg       0.81      0.77      0.77        13


Confusion Matrix
[[7 0 1]
 [0 1 1]
 [1 0 2]]


FINAL RESULTS
             train_accuracy test_accuracy  train_f1     cv_f1    cv_std   test_f1    f1_gap                                        best_params
SVM                0.967611      0.769231  0.966277  0.776655   0.04141  0.704365  0.261912                        {'C': 10, 'gamma': 'scale'}
RandomForest       0.987854      0.692308  0.986449  0.781334  0.078329   0.57451  0.411939  {'max_depth': 10, 'min_samples_leaf': 1, 'min_...
XGBoost            0.987854      0.615385  0.986335  0.778292  0.067518  0.425926  0.560409  {'colsample_bytree': 0.8, 'learning_rate': 0.0...
[15:06:17] Winner model: SVM

========== FINAL TEST RESULTS ==========
Winner Model : SVM
Accuracy     : 0.7692
F1-score_macro    : 0.7044

TOP 20 FEATURES
                                              feature  importance
41  num__acquisition_manager_tlm_snapshots_taken_d...    0.107061
35      num__lcm_ssc_tlm_0_adc_therm_15_missing_ratio    0.032937
62              num__display_ssc_tlm_1_current_5v_auc    0.012302
54             num__display_ssc_tlm_1_current_5v_mean    0.012302
58           num__display_ssc_tlm_1_current_5v_median    0.012302
5                      num__gnc_submode_missing_ratio    0.010777
2                                   num__duration_sec    0.000000
0                           cat__gnc_submode_mode_2.0    0.000000
7           num__display_ssc_tlm_1_pixel_cpu_temp_std    0.000000
6          num__display_ssc_tlm_1_pixel_cpu_temp_mean    0.000000
4                           num__mean_sampling_period    0.000000
3                                      num__n_samples    0.000000
1                             cat__gnc_state_mode_5.0    0.000000
8           num__display_ssc_tlm_1_pixel_cpu_temp_min    0.000000
13        num__display_ssc_tlm_1_pixel_cpu_temp_slope    0.000000
10       num__display_ssc_tlm_1_pixel_cpu_temp_median    0.000000
23       num__display_ssc_tlm_1_pixel_cpu_usage_slope    0.000000
21       num__display_ssc_tlm_1_pixel_cpu_usage_range    0.000000
19         num__display_ssc_tlm_1_pixel_cpu_usage_max    0.000000
20      num__display_ssc_tlm_1_pixel_cpu_usage_median    0.000000

Tutto il training sul modello di classificazione ci ha impiegato: 132.118084 secondi.


MIGLIORE MODELLO:
TARGET                  MODEL    TEST SIZE    train_accuracy   test_accuracy   train_f1     cv_f1      cv_std     test_f1     f1_gap      best parameters
Classification 0,1,2 ->  SVM         0.2           0.875          0.826923     0.843722    0.736255    0.052676   0.742801    0.100921    {'C': 1, 'gamma': 0.01}


RISULTATI DAL 15 ottobre al 17 novembre però buco di qualche settimana quindi solo 6 giorni in più

TEST SIZE=0.2
[15:31:30] Checking target...
count    329.000000
mean       0.699088
std        0.835949
min        0.000000
25%        0.000000
50%        0.000000
75%        1.000000
max        2.000000
Name: target, dtype: float64
[15:31:30] Starting train/test split...
[15:31:30] Creating preprocessing pipeline...
[15:31:30] Fitting preprocessing on training data...
[15:31:30] Transforming test data...
[15:31:30] Preprocessed X_train_cv shape: (263, 74)
[15:31:30] Preprocessed X_test shape: (66, 74)
[15:31:30] Training samples: 263
[15:31:30] Test samples: 66
TRAIN TARGET
count    263.000000
mean       0.699620
std        0.836363
min        0.000000
25%        0.000000
50%        0.000000
75%        1.000000
max        2.000000
Name: target, dtype: float64

TEST TARGET
count    66.00000
mean      0.69697
std       0.84069
min       0.00000
25%       0.00000
50%       0.00000
75%       1.00000
max       2.00000
Name: target, dtype: float64
[15:31:30] Initializing models...
[15:31:30] Training RandomForest
Fitting 5 folds for each of 108 candidates, totalling 540 fits
[15:32:43] Best parameters: {'max_depth': 10, 'min_samples_leaf': 1, 'min_samples_split': 2, 'n_estimators': 300}
[15:32:43] Best CV score: 0.7663


MODEL: RandomForest
Train Accuracy : 1.0000
Test Accuracy  : 0.7879
Train F1       : 1.0000
CV F1          : 0.7663
CV Std         : 0.0682
Test F1        : 0.7559
F1 Gap         : 0.2441
WARNING: Strong overfitting detected

Classification Report
              precision    recall  f1-score   support

           0       0.84      0.86      0.85        36
           1       0.81      0.93      0.87        14
           2       0.62      0.50      0.55        16

    accuracy                           0.79        66
   macro avg       0.76      0.76      0.76        66
weighted avg       0.78      0.79      0.78        66


Confusion Matrix
[[31  1  4]
 [ 0 13  1]
 [ 6  2  8]]
[15:32:43] Training XGBoost
Fitting 5 folds for each of 72 candidates, totalling 360 fits
[15:33:41] Best parameters: {'colsample_bytree': 0.8, 'learning_rate': 0.1, 'max_depth': 7, 'n_estimators': 300, 'subsample': 1.0}
[15:33:41] Best CV score: 0.7793


MODEL: XGBoost
Train Accuracy : 1.0000
Test Accuracy  : 0.8030
Train F1       : 1.0000
CV F1          : 0.7793
CV Std         : 0.0474
Test F1        : 0.7649
F1 Gap         : 0.2351
WARNING: Strong overfitting detected

Classification Report
              precision    recall  f1-score   support

           0       0.85      0.92      0.88        36
           1       0.85      0.79      0.81        14
           2       0.64      0.56      0.60        16

    accuracy                           0.80        66
   macro avg       0.78      0.75      0.76        66
weighted avg       0.80      0.80      0.80        66


Confusion Matrix
[[33  1  2]
 [ 0 11  3]
 [ 6  1  9]]
[15:33:41] Training SVM
Fitting 5 folds for each of 9 candidates, totalling 45 fits
[15:33:42] Best parameters: {'C': 10, 'gamma': 0.01}
[15:33:42] Best CV score: 0.7691


MODEL: SVM
Train Accuracy : 0.9582
Test Accuracy  : 0.7424
Train F1       : 0.9481
CV F1          : 0.7691
CV Std         : 0.0813
Test F1        : 0.7000
F1 Gap         : 0.2481
WARNING: Strong overfitting detected

Classification Report
              precision    recall  f1-score   support

           0       0.83      0.83      0.83        36
           1       0.75      0.86      0.80        14
           2       0.50      0.44      0.47        16

    accuracy                           0.74        66
   macro avg       0.69      0.71      0.70        66
weighted avg       0.73      0.74      0.74        66


Confusion Matrix
[[30  1  5]
 [ 0 12  2]
 [ 6  3  7]]


FINAL RESULTS
             train_accuracy test_accuracy  train_f1     cv_f1    cv_std   test_f1    f1_gap                                        best_params
XGBoost                 1.0       0.80303       1.0  0.779267  0.047371  0.764938  0.235062  {'colsample_bytree': 0.8, 'learning_rate': 0.1...
RandomForest            1.0      0.787879       1.0  0.766347  0.068198  0.755902  0.244098  {'max_depth': 10, 'min_samples_leaf': 1, 'min_...
SVM                0.958175      0.742424  0.948084  0.769095  0.081267       0.7  0.248084                           {'C': 10, 'gamma': 0.01}
[15:33:42] Winner model: XGBoost

========== FINAL TEST RESULTS ==========
Winner Model : XGBoost
Winner Parameters : {'colsample_bytree': 0.8, 'learning_rate': 0.1, 'max_depth': 7, 'n_estimators': 300, 'subsample': 1.0}
Accuracy     : 0.8030
F1-score_macro    : 0.7649

TOP 20 FEATURES
                                              feature  importance
11          num__display_ssc_tlm_1_pixel_cpu_temp_max    0.176716
22      num__display_ssc_tlm_1_pixel_cpu_usage_median    0.074211
8          num__display_ssc_tlm_1_pixel_cpu_temp_mean    0.067574
4                                   num__duration_sec    0.046550
47             num__display_ssc_tlm_1_current_4v_mean    0.034724
5                                      num__n_samples    0.031414
16          num__display_ssc_tlm_1_pixel_cpu_temp_auc    0.029642
71   num__display_ssc_tlm_1_pixel_mem_available_delta    0.021818
56             num__display_ssc_tlm_1_current_5v_mean    0.020766
19         num__display_ssc_tlm_1_pixel_cpu_usage_std    0.020531
13        num__display_ssc_tlm_1_pixel_cpu_temp_range    0.020519
58              num__display_ssc_tlm_1_current_5v_min    0.019082
48              num__display_ssc_tlm_1_current_4v_std    0.018670
32             num__lcm_ssc_tlm_0_adc_therm_15_median    0.018374
18        num__display_ssc_tlm_1_pixel_cpu_usage_mean    0.017197
55              num__display_ssc_tlm_1_current_4v_auc    0.017156
29                num__lcm_ssc_tlm_0_adc_therm_15_std    0.016407
38  num__acquisition_manager_tlm_snapshots_taken_mean    0.015745
62            num__display_ssc_tlm_1_current_5v_delta    0.015502
44  num__acquisition_manager_tlm_snapshots_taken_s...    0.013238


TEST SIZE=0.1

[15:34:41] Checking target...
count    329.000000
mean       0.699088
std        0.835949
min        0.000000
25%        0.000000
50%        0.000000
75%        1.000000
max        2.000000
Name: target, dtype: float64
[15:34:41] Starting train/test split...
[15:34:41] Creating preprocessing pipeline...
[15:34:41] Fitting preprocessing on training data...
[15:34:41] Transforming test data...
[15:34:41] Preprocessed X_train_cv shape: (296, 74)
[15:34:41] Preprocessed X_test shape: (33, 74)
[15:34:41] Training samples: 296
[15:34:41] Test samples: 33
TRAIN TARGET
count    296.000000
mean       0.699324
std        0.836133
min        0.000000
25%        0.000000
50%        0.000000
75%        1.000000
max        2.000000
Name: target, dtype: float64

TEST TARGET
count    33.000000
mean      0.696970
std       0.847233
min       0.000000
25%       0.000000
50%       0.000000
75%       1.000000
max       2.000000
Name: target, dtype: float64
[15:34:41] Initializing models...
[15:34:41] Training RandomForest
Fitting 5 folds for each of 108 candidates, totalling 540 fits
[15:35:53] Best parameters: {'max_depth': 10, 'min_samples_leaf': 1, 'min_samples_split': 2, 'n_estimators': 300}
[15:35:53] Best CV score: 0.7867


MODEL: RandomForest
Train Accuracy : 1.0000
Test Accuracy  : 0.7879
Train F1       : 1.0000
CV F1          : 0.7867
CV Std         : 0.0328
Test F1        : 0.7338
F1 Gap         : 0.2662
WARNING: Strong overfitting detected

Classification Report
              precision    recall  f1-score   support

           0       0.84      0.89      0.86        18
           1       0.78      1.00      0.88         7
           2       0.60      0.38      0.46         8

    accuracy                           0.79        33
   macro avg       0.74      0.75      0.73        33
weighted avg       0.77      0.79      0.77        33


Confusion Matrix
[[16  0  2]
 [ 0  7  0]
 [ 3  2  3]]
[15:35:53] Training XGBoost
Fitting 5 folds for each of 72 candidates, totalling 360 fits
[15:37:03] Best parameters: {'colsample_bytree': 1.0, 'learning_rate': 0.1, 'max_depth': 3, 'n_estimators': 100, 'subsample': 0.8}
[15:37:03] Best CV score: 0.7975


MODEL: XGBoost
Train Accuracy : 1.0000
Test Accuracy  : 0.7879
Train F1       : 1.0000
CV F1          : 0.7975
CV Std         : 0.0500
Test F1        : 0.7338
F1 Gap         : 0.2662
WARNING: Strong overfitting detected

Classification Report
              precision    recall  f1-score   support

           0       0.84      0.89      0.86        18
           1       0.78      1.00      0.88         7
           2       0.60      0.38      0.46         8

    accuracy                           0.79        33
   macro avg       0.74      0.75      0.73        33
weighted avg       0.77      0.79      0.77        33


Confusion Matrix
[[16  0  2]
 [ 0  7  0]
 [ 3  2  3]]
[15:37:03] Training SVM
Fitting 5 folds for each of 9 candidates, totalling 45 fits
[15:37:03] Best parameters: {'C': 10, 'gamma': 'scale'}
[15:37:03] Best CV score: 0.7519


MODEL: SVM
Train Accuracy : 0.9595
Test Accuracy  : 0.6970
Train F1       : 0.9518
CV F1          : 0.7519
CV Std         : 0.0292
Test F1        : 0.6409
F1 Gap         : 0.3109
WARNING: Strong overfitting detected

Classification Report
              precision    recall  f1-score   support

           0       0.83      0.83      0.83        18
           1       0.71      0.71      0.71         7
           2       0.38      0.38      0.38         8

    accuracy                           0.70        33
   macro avg       0.64      0.64      0.64        33
weighted avg       0.70      0.70      0.70        33


Confusion Matrix
[[15  0  3]
 [ 0  5  2]
 [ 3  2  3]]


FINAL RESULTS
             train_accuracy test_accuracy train_f1     cv_f1    cv_std   test_f1    f1_gap                                        best_params
RandomForest            1.0      0.787879      1.0  0.786694  0.032819  0.733801  0.266199  {'max_depth': 10, 'min_samples_leaf': 1, 'min_...
XGBoost                 1.0      0.787879      1.0  0.797502  0.050039  0.733801  0.266199  {'colsample_bytree': 1.0, 'learning_rate': 0.1...
SVM                0.959459       0.69697  0.95179  0.751916  0.029218  0.640873  0.310917                        {'C': 10, 'gamma': 'scale'}
[15:37:03] Winner model: RandomForest

========== FINAL TEST RESULTS ==========
Winner Model : RandomForest
Winner Parameters : {'max_depth': 10, 'min_samples_leaf': 1, 'min_samples_split': 2, 'n_estimators': 300}
Accuracy     : 0.7879
F1-score_macro    : 0.7338

TOP 20 FEATURES
                                          feature  importance
16      num__display_ssc_tlm_1_pixel_cpu_temp_auc    0.060952
9       num__display_ssc_tlm_1_pixel_cpu_temp_std    0.050499
8      num__display_ssc_tlm_1_pixel_cpu_temp_mean    0.043222
11      num__display_ssc_tlm_1_pixel_cpu_temp_max    0.038661
12   num__display_ssc_tlm_1_pixel_cpu_temp_median    0.038136
26     num__display_ssc_tlm_1_pixel_cpu_usage_auc    0.037426
22  num__display_ssc_tlm_1_pixel_cpu_usage_median    0.037070
13    num__display_ssc_tlm_1_pixel_cpu_temp_range    0.035002
18    num__display_ssc_tlm_1_pixel_cpu_usage_mean    0.031469
19     num__display_ssc_tlm_1_pixel_cpu_usage_std    0.030280
55          num__display_ssc_tlm_1_current_4v_auc    0.023468
62        num__display_ssc_tlm_1_current_5v_delta    0.021134
21     num__display_ssc_tlm_1_pixel_cpu_usage_max    0.020952
48          num__display_ssc_tlm_1_current_4v_std    0.020716
51       num__display_ssc_tlm_1_current_4v_median    0.020575
50          num__display_ssc_tlm_1_current_4v_max    0.018640
47         num__display_ssc_tlm_1_current_4v_mean    0.017361
28           num__lcm_ssc_tlm_0_adc_therm_15_mean    0.016557
14    num__display_ssc_tlm_1_pixel_cpu_temp_delta    0.016243
25   num__display_ssc_tlm_1_pixel_cpu_usage_slope    0.016127

TEST SIZE=0.05
[15:39:36] Checking target...
count    329.000000
mean       0.699088
std        0.835949
min        0.000000
25%        0.000000
50%        0.000000
75%        1.000000
max        2.000000
Name: target, dtype: float64
[15:39:36] Starting train/test split...
[15:39:36] Creating preprocessing pipeline...
[15:39:36] Fitting preprocessing on training data...
[15:39:36] Transforming test data...
[15:39:36] Preprocessed X_train_cv shape: (312, 74)
[15:39:36] Preprocessed X_test shape: (17, 74)
[15:39:36] Training samples: 312
[15:39:36] Test samples: 17
TRAIN TARGET
count    312.000000
mean       0.698718
std        0.836621
min        0.000000
25%        0.000000
50%        0.000000
75%        1.000000
max        2.000000
Name: target, dtype: float64

TEST TARGET
count    17.000000
mean      0.705882
std       0.848875
min       0.000000
25%       0.000000
50%       0.000000
75%       1.000000
max       2.000000
Name: target, dtype: float64
[15:39:36] Initializing models...
[15:39:36] Training RandomForest
Fitting 5 folds for each of 108 candidates, totalling 540 fits
[15:40:50] Best parameters: {'max_depth': 10, 'min_samples_leaf': 1, 'min_samples_split': 5, 'n_estimators': 100}
[15:40:50] Best CV score: 0.7592


MODEL: RandomForest
Train Accuracy : 0.9936
Test Accuracy  : 0.7059
Train F1       : 0.9933
CV F1          : 0.7592
CV Std         : 0.0432
Test F1        : 0.6370
F1 Gap         : 0.3563
WARNING: Strong overfitting detected

Classification Report
              precision    recall  f1-score   support

           0       0.78      0.78      0.78         9
           1       0.67      1.00      0.80         4
           2       0.50      0.25      0.33         4

    accuracy                           0.71        17
   macro avg       0.65      0.68      0.64        17
weighted avg       0.69      0.71      0.68        17


Confusion Matrix
[[7 1 1]
 [0 4 0]
 [2 1 1]]
[15:40:50] Training XGBoost
Fitting 5 folds for each of 72 candidates, totalling 360 fits
[15:42:05] Best parameters: {'colsample_bytree': 0.8, 'learning_rate': 0.1, 'max_depth': 3, 'n_estimators': 300, 'subsample': 1.0}
[15:42:05] Best CV score: 0.7744


MODEL: XGBoost
Train Accuracy : 1.0000
Test Accuracy  : 0.7647
Train F1       : 1.0000
CV F1          : 0.7744
CV Std         : 0.0682
Test F1        : 0.7593
F1 Gap         : 0.2407
WARNING: Strong overfitting detected

Classification Report
              precision    recall  f1-score   support

           0       0.78      0.78      0.78         9
           1       1.00      1.00      1.00         4
           2       0.50      0.50      0.50         4

    accuracy                           0.76        17
   macro avg       0.76      0.76      0.76        17
weighted avg       0.76      0.76      0.76        17


Confusion Matrix
[[7 0 2]
 [0 4 0]
 [2 0 2]]
[15:42:05] Training SVM
Fitting 5 folds for each of 9 candidates, totalling 45 fits
[15:42:05] Best parameters: {'C': 10, 'gamma': 0.01}
[15:42:05] Best CV score: 0.7513


MODEL: SVM
Train Accuracy : 0.9487
Test Accuracy  : 0.7059
Train F1       : 0.9377
CV F1          : 0.7513
CV Std         : 0.0299
Test F1        : 0.6931
F1 Gap         : 0.2446
WARNING: Strong overfitting detected

Classification Report
              precision    recall  f1-score   support

           0       0.78      0.78      0.78         9
           1       1.00      0.75      0.86         4
           2       0.40      0.50      0.44         4

    accuracy                           0.71        17
   macro avg       0.73      0.68      0.69        17
weighted avg       0.74      0.71      0.72        17


Confusion Matrix
[[7 0 2]
 [0 3 1]
 [2 0 2]]


FINAL RESULTS
             train_accuracy test_accuracy  train_f1     cv_f1    cv_std   test_f1    f1_gap                                        best_params
XGBoost                 1.0      0.764706       1.0  0.774358  0.068225  0.759259  0.240741  {'colsample_bytree': 0.8, 'learning_rate': 0.1...
SVM                0.948718      0.705882  0.937677  0.751297  0.029863  0.693122  0.244555                           {'C': 10, 'gamma': 0.01}
RandomForest        0.99359      0.705882  0.993299  0.759227  0.043164  0.637037  0.356262  {'max_depth': 10, 'min_samples_leaf': 1, 'min_...
[15:42:05] Winner model: XGBoost

========== FINAL TEST RESULTS ==========
Winner Model : XGBoost
Winner Parameters : {'colsample_bytree': 0.8, 'learning_rate': 0.1, 'max_depth': 3, 'n_estimators': 300, 'subsample': 1.0}
Accuracy     : 0.7647
F1-score_macro    : 0.7593

TOP 20 FEATURES
                                              feature  importance
11          num__display_ssc_tlm_1_pixel_cpu_temp_max    0.173123
8          num__display_ssc_tlm_1_pixel_cpu_temp_mean    0.094672
22      num__display_ssc_tlm_1_pixel_cpu_usage_median    0.041999
36                num__lcm_ssc_tlm_0_adc_therm_15_auc    0.034232
4                                   num__duration_sec    0.032489
5                                      num__n_samples    0.030756
16          num__display_ssc_tlm_1_pixel_cpu_temp_auc    0.030697
44  num__acquisition_manager_tlm_snapshots_taken_s...    0.025578
48              num__display_ssc_tlm_1_current_4v_std    0.023584
9           num__display_ssc_tlm_1_pixel_cpu_temp_std    0.021926
28               num__lcm_ssc_tlm_0_adc_therm_15_mean    0.021207
18        num__display_ssc_tlm_1_pixel_cpu_usage_mean    0.020455
29                num__lcm_ssc_tlm_0_adc_therm_15_std    0.019395
62            num__display_ssc_tlm_1_current_5v_delta    0.018390
10          num__display_ssc_tlm_1_pixel_cpu_temp_min    0.016854
19         num__display_ssc_tlm_1_pixel_cpu_usage_std    0.015717
57              num__display_ssc_tlm_1_current_5v_std    0.015445
58              num__display_ssc_tlm_1_current_5v_min    0.015348
6                           num__mean_sampling_period    0.015041
51           num__display_ssc_tlm_1_current_4v_median    0.014093

MIGLIORE MODELLO:
TARGET                  MODEL    TEST SIZE    train_accuracy   test_accuracy   train_f1     cv_f1      cv_std     test_f1     f1_gap      best parameters
Classification 0,1,2 -> XGBoost      0.2          1.0             0.80303       1.0        0.779267   0.047371    0.764938   0.235062    {'colsample_bytree': 0.8, 'learning_rate': 0.1, 'max_depth': 7, 'n_estimators': 300, 'subsample': 1.0}



"""