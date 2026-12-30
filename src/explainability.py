import joblib
import numpy as np
import pandas as pd
import shap

from config import MODELS_DIR, PROCESSED_DIR, RANDOM_STATE

SHAP_MODEL_PATH = MODELS_DIR / "xgboost.joblib"
SHAP_DATA_PATH = PROCESSED_DIR / "train_data.csv"
SHAP_IMPORTANCE_FILENAME = "shap_feature_importance.csv"
SHAP_SAMPLE_SIZE = 500


def transformed_feature_names(preprocessor):
    return [
        str(name).split("__", 1)[-1]
        for name in preprocessor.get_feature_names_out()
    ]


def explain_transactions(pipeline, transactions):
    preprocessor = pipeline.named_steps["preprocessor"]
    transformed = preprocessor.transform(transactions)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()

    transformed = pd.DataFrame(
        np.asarray(transformed, dtype=float),
        columns=transformed_feature_names(preprocessor),
    )
    explainer = shap.TreeExplainer(pipeline.named_steps["model"], model_output="raw")
    return transformed, explainer(transformed)


def summarize_importance(explanation, feature_names):
    importance = pd.DataFrame({
        "Öznitelik": feature_names,
        "Ortalama Mutlak SHAP": np.abs(explanation.values).mean(axis=0),
    }).sort_values("Ortalama Mutlak SHAP", ascending=False, ignore_index=True)

    values = importance["Ortalama Mutlak SHAP"]
    total = values.sum()
    importance["Göreli Önem (%)"] = values / total * 100 if total > 0 else 0.0
    return importance


def calculate_development_importance(model_path=SHAP_MODEL_PATH, data_path=SHAP_DATA_PATH):
    artifact = joblib.load(model_path)
    features = artifact["features"]
    development = pd.read_csv(data_path, usecols=features, low_memory=False)
    if development.empty:
        raise ValueError("Geliştirme veri dosyası boş.")

    sample = development.sample(
        n=min(SHAP_SAMPLE_SIZE, len(development)), random_state=RANDOM_STATE
    )
    transformed, explanation = explain_transactions(artifact["pipeline"], sample[features])
    return summarize_importance(explanation, transformed.columns)
