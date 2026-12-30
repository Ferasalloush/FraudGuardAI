
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    precision_recall_curve
)

from src.explainability import SHAP_IMPORTANCE_FILENAME, calculate_development_importance

from config import (
    TARGET_COLUMN,
    TIME_COLUMN,
    PROCESSED_DIR,
    MODELS_DIR,
    RESULTS_DIR
)


EVALUATION_DIR = RESULTS_DIR / "evaluation"

EVALUATION_DIR.mkdir(
    parents=True,
    exist_ok=True
)

MODEL_NAMES = {
    "baseline": "Baseline",
    "logistic_regression": "Logistic Regression",
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost"
}

sns.set_theme(style="whitegrid")


def load_test_data():
    """Nihai test verisini yükler."""

    path = PROCESSED_DIR / "test_data.csv"

    df = pd.read_csv(
        path,
        low_memory=False
    )

    df = df.sort_values(
        TIME_COLUMN,
        kind="stable"
    ).reset_index(drop=True)

    return df


def save_figure(filename):
    """Grafiği kaydeder."""

    plt.tight_layout()

    plt.savefig(
        EVALUATION_DIR / filename,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()

    print(f"Grafik kaydedildi: {filename}")


def plot_confusion_matrix(y, predictions, model_name):

    cm = confusion_matrix(
        y,
        predictions,
        labels=[0, 1]
    )

    plt.figure(figsize=(7, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Normal", "Dolandırıcılık"],
        yticklabels=["Normal", "Dolandırıcılık"]
    )

    plt.title(
        f"{MODEL_NAMES[model_name]} - Karışıklık Matrisi"
    )

    plt.xlabel("Tahmin Edilen Sınıf")
    plt.ylabel("Gerçek Sınıf")

    save_figure(
        f"{model_name}_confusion_matrix.png"
    )


def evaluate_model(model_name, df):

    print("\n" + "=" * 60)
    print(f"MODEL: {MODEL_NAMES[model_name]}")
    print("=" * 60)

    model_path = MODELS_DIR / f"{model_name}.joblib"

    artifact = joblib.load(model_path)

    pipeline = artifact["pipeline"]
    threshold = artifact["threshold"]
    features = artifact["features"]

    X = df[features].copy()
    y = df[TARGET_COLUMN].astype(int)

    probabilities = pipeline.predict_proba(X)[:, 1]

    predictions = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y,
        predictions,
        labels=[0, 1]
    ).ravel()

    metrics = {
        "Model": model_name,
        "Threshold": float(threshold),

        "Accuracy": accuracy_score(
            y, predictions
        ),

        "Precision": precision_score(
            y, predictions, zero_division=0
        ),

        "Recall": recall_score(
            y, predictions, zero_division=0
        ),

        "F1": f1_score(
            y, predictions, zero_division=0
        ),

        "ROC_AUC": roc_auc_score(
            y, probabilities
        ),

        "PR_AUC_AP": average_precision_score(
            y, probabilities
        ),

        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp)
    }

    for key, value in metrics.items():

        if isinstance(value, float):
            print(f"{key}: {value:.6f}")
        else:
            print(f"{key}: {value}")

    report = classification_report(
        y,
        predictions,
        labels=[0, 1],
        target_names=[
            "Normal",
            "Dolandırıcılık"
        ],
        zero_division=0
    )

    print("\nSınıflandırma Raporu:")
    print(report)

    report_path = (
        EVALUATION_DIR
        / f"{model_name}_report.txt"
    )

    report_path.write_text(
        report,
        encoding="utf-8"
    )

    plot_confusion_matrix(
        y,
        predictions,
        model_name
    )

    prediction_df = pd.DataFrame({
        "Actual": y.to_numpy(),
        "Predicted": predictions,
        "Risk_Score": probabilities
    })

    if "TransactionID" in df.columns:

        prediction_df.insert(
            0,
            "TransactionID",
            df["TransactionID"].to_numpy()
        )

    prediction_df.to_csv(
        EVALUATION_DIR
        / f"{model_name}_predictions.csv",
        index=False
    )

    return metrics, probabilities


def plot_roc_curves(y, model_probabilities):

    plt.figure(figsize=(9, 6))

    for model_name, probabilities in (
        model_probabilities.items()
    ):

        fpr, tpr, _ = roc_curve(
            y,
            probabilities
        )

        auc_score = roc_auc_score(
            y,
            probabilities
        )

        plt.plot(
            fpr,
            tpr,
            linewidth=2,
            label=(
                f"{MODEL_NAMES[model_name]} "
                f"({auc_score:.3f})"
            )
        )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="gray"
    )

    plt.title("ROC Eğrisi Karşılaştırması")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend()

    save_figure("roc_curves.png")


def plot_pr_curves(y, model_probabilities):

    plt.figure(figsize=(9, 6))

    for model_name, probabilities in (
        model_probabilities.items()
    ):

        precision, recall, _ = (
            precision_recall_curve(
                y,
                probabilities
            )
        )

        ap = average_precision_score(
            y,
            probabilities
        )

        plt.step(
            recall,
            precision,
            where="post",
            linewidth=2,
            label=(
                f"{MODEL_NAMES[model_name]} "
                f"(AP={ap:.3f})"
            )
        )

    fraud_rate = float(y.mean())

    plt.axhline(
        fraud_rate,
        linestyle="--",
        color="gray",
        label=f"Temel oran: {fraud_rate:.3f}"
    )

    plt.title("Precision-Recall Eğrileri")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.legend()

    save_figure("precision_recall_curves.png")


def plot_model_comparison(results):

    metrics = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1",
        "ROC_AUC",
        "PR_AUC_AP"
    ]

    plot_df = results.copy()

    plot_df["Model"] = (
        plot_df["Model"].map(MODEL_NAMES)
    )

    plot_df = plot_df.melt(
        id_vars="Model",
        value_vars=metrics,
        var_name="Metric",
        value_name="Score"
    )

    plt.figure(figsize=(14, 7))

    sns.barplot(
        data=plot_df,
        x="Metric",
        y="Score",
        hue="Model"
    )

    plt.ylim(0, 1.05)
    plt.title("Nihai Test - Model Performansları")
    plt.xlabel("Değerlendirme Metriği")
    plt.ylabel("Skor")
    plt.legend(title="Model")

    save_figure("model_comparison.png")


def plot_risk_distribution(y, probabilities):

    risk_df = pd.DataFrame({
        "Risk_Score": probabilities,
        "Class": np.where(
            y.to_numpy() == 1,
            "Dolandırıcılık",
            "Normal"
        )
    })

    plt.figure(figsize=(10, 6))

    sns.histplot(
        data=risk_df,
        x="Risk_Score",
        hue="Class",
        bins=40,
        stat="density",
        common_norm=False,
        element="step"
    )

    plt.title("Seçilen Model - Risk Skoru Dağılımı")
    plt.xlabel("Risk Skoru")
    plt.ylabel("Yoğunluk")

    save_figure("risk_distribution.png")


def run_evaluation():

    print("\nFRAUDGUARD AI - NİHAİ TEST")
    print("=" * 60)

    df = load_test_data()

    y = df[TARGET_COLUMN].astype(int)

    print(f"Test işlemleri: {len(df):,}")
    print(f"Normal işlem: {(y == 0).sum():,}")
    print(f"Dolandırıcılık: {(y == 1).sum():,}")
    print(f"Dolandırıcılık oranı: %{y.mean() * 100:.2f}")

    # En iyi model testten önce belirlenmiştir.
    selection_path = (
        RESULTS_DIR
        / "training"
        / "best_model.json"
    )

    with open(
        selection_path,
        encoding="utf-8"
    ) as file:

        selected_model = json.load(file)["best_model"]

    print(f"Önceden seçilen model: {selected_model}")

    all_results = []
    model_probabilities = {}

    for model_name in MODEL_NAMES:

        metrics, probabilities = evaluate_model(
            model_name,
            df
        )

        all_results.append(metrics)

        model_probabilities[model_name] = probabilities

    results = pd.DataFrame(all_results)

    results.to_csv(
        EVALUATION_DIR / "test_results.csv",
        index=False
    )

    plot_roc_curves(
        y,
        model_probabilities
    )

    plot_pr_curves(
        y,
        model_probabilities
    )

    plot_model_comparison(results)

    plot_risk_distribution(
        y,
        model_probabilities[selected_model]
    )

    selected_results = results.loc[
        results["Model"] == selected_model
    ].iloc[0].to_dict()

    baseline_ap = float(
        results.loc[
            results["Model"] == "baseline",
            "PR_AUC_AP"
        ].iloc[0]
    )

    summary = {
        "selected_model": selected_model,
        "test_transactions": len(df),
        "fraud_rate": float(y.mean()),
        "baseline_ap": baseline_ap,
        "selected_model_metrics": selected_results,
        "success_criterion_met": bool(
            selected_results["PR_AUC_AP"] > baseline_ap
        )
    }

    with open(
        EVALUATION_DIR / "evaluation_summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
            ensure_ascii=False
        )

    calculate_development_importance().to_csv(
        EVALUATION_DIR / SHAP_IMPORTANCE_FILENAME,
        index=False,
        encoding="utf-8-sig",
    )

    print("\n" + "=" * 60)
    print("NİHAİ TEST SONUÇLARI")
    print("=" * 60)

    print(
        results[
            [
                "Model",
                "Accuracy",
                "Precision",
                "Recall",
                "F1",
                "ROC_AUC",
                "PR_AUC_AP"
            ]
        ].round(4).to_string(index=False)
    )

    print(f"\nSeçilen model: {selected_model}")

    print(
        "Başarı kriteri karşılandı:",
        "EVET" if summary["success_criterion_met"]
        else "HAYIR"
    )

    print("\nNihai test başarıyla tamamlandı.")
    print(f"Sonuç dizini: {EVALUATION_DIR}")


if __name__ == "__main__":
    run_evaluation()
