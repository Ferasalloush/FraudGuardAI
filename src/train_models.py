
import time
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import ParameterGrid

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    precision_recall_curve
)

from xgboost import XGBClassifier

from config import (
    FEATURES,
    TARGET_COLUMN,
    TIME_COLUMN,
    RANDOM_STATE,
    PROCESSED_DIR,
    MODELS_DIR,
    RESULTS_DIR
)

from src.preprocessing import (
    create_preprocessor,
    get_time_series_cv
)


# Sonuç dizinleri
TRAINING_DIR = RESULTS_DIR / "training"

TRAINING_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def load_training_data():
    """Yalnızca geliştirme verisini yükler."""

    path = PROCESSED_DIR / "train_data.csv"

    df = pd.read_csv(path, low_memory=False)

    df = df.sort_values(
        TIME_COLUMN,
        kind="stable"
    ).reset_index(drop=True)

    X = df[FEATURES].copy()
    y = df[TARGET_COLUMN].astype(int)

    return X, y


def get_model_configs():
    """Model ve hiperparametre seçenekleri."""

    return {
        "baseline": [{}],

        "logistic_regression": list(
            ParameterGrid({
                "C": [0.1, 1.0]
            })
        ),

        "decision_tree": list(
            ParameterGrid({
                "max_depth": [8, 15],
                "min_samples_leaf": [20]
            })
        ),

        "random_forest": list(
            ParameterGrid({
                "n_estimators": [100],
                "max_depth": [12, 20],
                "min_samples_leaf": [5]
            })
        ),

        "xgboost": list(
            ParameterGrid({
                "n_estimators": [150],
                "max_depth": [4, 6],
                "learning_rate": [0.1]
            })
        )
    }


def create_model(model_name, params, y_train):
    """Belirtilen sınıflandırma modelini oluşturur."""

    if model_name == "baseline":

        return DummyClassifier(
            strategy="most_frequent"
        )

    if model_name == "logistic_regression":

        return LogisticRegression(
            **params,
            class_weight="balanced",
            max_iter=2000,
            random_state=RANDOM_STATE
        )

    if model_name == "decision_tree":

        return DecisionTreeClassifier(
            **params,
            class_weight="balanced",
            random_state=RANDOM_STATE
        )

    if model_name == "random_forest":

        return RandomForestClassifier(
            **params,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1
        )

    if model_name == "xgboost":

        negative = int((y_train == 0).sum())
        positive = int((y_train == 1).sum())

        scale_pos_weight = negative / max(positive, 1)

        return XGBClassifier(
            **params,
            objective="binary:logistic",
            eval_metric="aucpr",
            scale_pos_weight=scale_pos_weight,
            tree_method="hist",
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=RANDOM_STATE,
            n_jobs=-1
        )

    raise ValueError(
        f"Bilinmeyen model: {model_name}"
    )


def create_pipeline(model_name, params, y_train):
    """Ön işleme ve modeli tek pipeline içinde birleştirir."""

    preprocessor = create_preprocessor(
        scale_numeric=(
            model_name == "logistic_regression"
        )
    )

    model = create_model(
        model_name,
        params,
        y_train
    )

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])


def calculate_metrics(y_true, probabilities, threshold=0.5):
    """Sınıflandırma metriklerini hesaplar."""

    predictions = (
        probabilities >= threshold
    ).astype(int)

    return {
        "Accuracy": accuracy_score(
            y_true, predictions
        ),

        "Precision": precision_score(
            y_true, predictions, zero_division=0
        ),

        "Recall": recall_score(
            y_true, predictions, zero_division=0
        ),

        "F1": f1_score(
            y_true, predictions, zero_division=0
        ),

        "ROC_AUC": roc_auc_score(
            y_true, probabilities
        ),

        "PR_AUC_AP": average_precision_score(
            y_true, probabilities
        )
    }


def find_best_threshold(y_true, probabilities):
    """Validation verisinde F1 skoruna göre eşik seçer."""

    precision, recall, thresholds = (
        precision_recall_curve(
            y_true,
            probabilities
        )
    )

    if len(thresholds) == 0:
        return 0.5

    precision = precision[:-1]
    recall = recall[:-1]

    f1_scores = (
        2 * precision * recall
        / (precision + recall + 1e-12)
    )

    best_index = np.argmax(f1_scores)

    return float(thresholds[best_index])


def cross_validate_model(model_name, params, X, y):
    """Zaman sıralı dört katlı doğrulama uygular."""

    cv = get_time_series_cv()

    fold_results = []
    validation_targets = []
    validation_probabilities = []

    for fold, (train_idx, val_idx) in enumerate(
        cv.split(X), start=1
    ):

        start_time = time.perf_counter()

        X_train = X.iloc[train_idx]
        y_train = y.iloc[train_idx]

        X_val = X.iloc[val_idx]
        y_val = y.iloc[val_idx]

        pipeline = create_pipeline(
            model_name,
            params,
            y_train
        )

        pipeline.fit(X_train, y_train)

        probabilities = pipeline.predict_proba(
            X_val
        )[:, 1]

        metrics = calculate_metrics(
            y_val,
            probabilities
        )

        duration = time.perf_counter() - start_time

        metrics["Fold"] = fold
        metrics["Training_Time"] = duration

        fold_results.append(metrics)

        validation_targets.extend(
            y_val.to_numpy()
        )

        validation_probabilities.extend(
            probabilities
        )

        print(
            f"Fold {fold} | "
            f"PR-AUC(AP): {metrics['PR_AUC_AP']:.4f} | "
            f"F1: {metrics['F1']:.4f} | "
            f"Süre: {duration:.1f} sn",
            flush=True
        )

    return (
        pd.DataFrame(fold_results),
        np.array(validation_targets),
        np.array(validation_probabilities)
    )


def train_single_model(model_name, configurations, X, y):
    """En iyi ayarları seçer ve nihai modeli eğitir."""

    print("\n" + "=" * 60)
    print(f"MODEL: {model_name.upper()}")
    print("=" * 60)

    best_score = -np.inf
    best_params = None
    best_results = None
    best_targets = None
    best_probabilities = None

    search_results = []

    for index, params in enumerate(
        configurations, start=1
    ):

        print(
            f"\nDeneme {index}/{len(configurations)}"
        )
        print(f"Parametreler: {params}")

        results, targets, probabilities = (
            cross_validate_model(
                model_name,
                params,
                X,
                y
            )
        )

        mean_score = results["PR_AUC_AP"].mean()
        std_score = results["PR_AUC_AP"].std()

        search_results.append({
            "Parameters": json.dumps(params),
            "PR_AUC_Mean": mean_score,
            "PR_AUC_Std": std_score
        })

        print(
            f"Ortalama PR-AUC(AP): "
            f"{mean_score:.4f} ± {std_score:.4f}"
        )

        if mean_score > best_score:

            best_score = mean_score
            best_params = params.copy()
            best_results = results.copy()
            best_targets = targets
            best_probabilities = probabilities

    # Eşik yalnızca validation tahminleriyle seçilir
    if model_name == "baseline":
        threshold = 0.5
    else:
        threshold = find_best_threshold(
            best_targets,
            best_probabilities
        )

    print(f"\nEn iyi parametreler: {best_params}")
    print(f"Seçilen karar eşiği: {threshold:.6f}")

    # En iyi model tüm geliştirme verisiyle eğitilir
    final_pipeline = create_pipeline(
        model_name,
        best_params,
        y
    )

    print("Nihai model eğitiliyor...", flush=True)

    final_pipeline.fit(X, y)

    model_path = MODELS_DIR / f"{model_name}.joblib"

    joblib.dump(
        {
            "pipeline": final_pipeline,
            "threshold": threshold,
            "features": FEATURES,
            "parameters": best_params,
            "model_name": model_name
        },
        model_path,
        compress=3
    )

    best_results.to_csv(
        TRAINING_DIR / f"{model_name}_cv.csv",
        index=False
    )

    pd.DataFrame(search_results).to_csv(
        TRAINING_DIR / f"{model_name}_search.csv",
        index=False
    )

    # Validation tahminleri daha sonraki analizler için
    pd.DataFrame({
        "Actual": best_targets,
        "Probability": best_probabilities
    }).to_csv(
        TRAINING_DIR / f"{model_name}_validation.csv",
        index=False
    )

    summary = {
        "Model": model_name,
        "Threshold": threshold,
        "Best_Parameters": json.dumps(best_params)
    }

    metric_names = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1",
        "ROC_AUC",
        "PR_AUC_AP"
    ]

    for metric in metric_names:

        summary[f"{metric}_Mean"] = float(
            best_results[metric].mean()
        )

        summary[f"{metric}_Std"] = float(
            best_results[metric].std()
        )

    summary["Validation_F1_Selected_Threshold"] = (
        f1_score(
            best_targets,
            (best_probabilities >= threshold).astype(int),
            zero_division=0
        )
    )

    print(f"Model kaydedildi: {model_path.name}")

    return summary


def run_training():

    start_time = time.perf_counter()

    print("\nFRAUDGUARD AI - MODEL EĞİTİMİ")
    print("=" * 60)

    X, y = load_training_data()

    print(f"Geliştirme işlemleri: {len(X):,}")
    print(f"Öznitelik sayısı: {X.shape[1]}")
    print("Nihai test verisi kullanılmayacaktır.")

    model_configs = get_model_configs()

    all_results = []

    for model_name, configurations in model_configs.items():

        summary = train_single_model(
            model_name,
            configurations,
            X,
            y
        )

        all_results.append(summary)

        # Her modelden sonra sonuçları kaydet
        pd.DataFrame(all_results).to_csv(
            TRAINING_DIR / "model_comparison.csv",
            index=False
        )

    comparison = pd.DataFrame(all_results)

    comparison = comparison.sort_values(
        "PR_AUC_AP_Mean",
        ascending=False
    )

    comparison.to_csv(
        TRAINING_DIR / "model_comparison.csv",
        index=False
    )

    best_model = comparison.iloc[0]["Model"]

    with open(
        TRAINING_DIR / "best_model.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            {
                "best_model": best_model,
                "selection_metric": "Average Precision"
            },
            file,
            indent=4
        )

    print("\n" + "=" * 60)
    print("MODEL KARŞILAŞTIRMASI")
    print("=" * 60)

    print(
        comparison[
            [
                "Model",
                "PR_AUC_AP_Mean",
                "PR_AUC_AP_Std",
                "F1_Mean",
                "ROC_AUC_Mean",
                "Threshold"
            ]
        ].to_string(index=False)
    )

    print(f"\nEn iyi model: {best_model}")

    duration = time.perf_counter() - start_time

    print(f"Toplam süre: {duration / 60:.2f} dakika")

    print("\nModel eğitimi başarıyla tamamlandı.")


if __name__ == "__main__":
    run_training()
