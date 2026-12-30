
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest


# Proje dizinleri
BASE_DIR = Path(__file__).resolve().parents[1]

MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data" / "processed"
RESULTS_DIR = BASE_DIR / "results" / "evaluation"
REPORTS_DIR = BASE_DIR / "reports"

MODEL_NAMES = [
    "baseline",
    "logistic_regression",
    "decision_tree",
    "random_forest",
    "xgboost",
]


@pytest.fixture(scope="session")
def test_data():
    return pd.read_csv(
        DATA_DIR / "test_data.csv",
        nrows=100
    )


@pytest.fixture(scope="session")
def xgb_artifact():
    return joblib.load(
        MODELS_DIR / "xgboost.joblib"
    )


@pytest.fixture(scope="session")
def xgb_pipeline(xgb_artifact):
    return xgb_artifact["pipeline"]


# 1. Model dosyalarının kontrolü
@pytest.mark.parametrize("name", MODEL_NAMES)
def test_model_file_exists(name):
    path = MODELS_DIR / f"{name}.joblib"

    assert path.exists()
    assert path.stat().st_size > 0


# 2. Modellerin yüklenebilirliği
@pytest.mark.parametrize("name", MODEL_NAMES)
def test_model_loading(name):
    artifact = joblib.load(
        MODELS_DIR / f"{name}.joblib"
    )

    assert artifact is not None


# 3. Veri dosyalarının kontrolü
@pytest.mark.parametrize(
    "filename",
    ["train_data.csv", "test_data.csv"]
)
def test_dataset_exists(filename):
    path = DATA_DIR / filename

    assert path.exists()
    assert path.stat().st_size > 0


# 4. Test veri setinin kontrolü
def test_dataset_not_empty(test_data):
    assert not test_data.empty


def test_target_column(test_data):
    assert "isFraud" in test_data.columns


def test_target_values(test_data):
    assert test_data["isFraud"].notna().all()
    assert set(
        test_data["isFraud"].unique()
    ).issubset({0, 1})


# 5. XGBoost pipeline kontrolü
def test_pipeline_structure(xgb_pipeline):
    assert "preprocessor" in xgb_pipeline.named_steps
    assert "model" in xgb_pipeline.named_steps


# 6. Tahmin olasılıklarının kontrolü
def test_prediction_probabilities(
    xgb_pipeline, test_data
):
    features = list(
        xgb_pipeline.feature_names_in_
    )

    X = test_data[features]

    probabilities = xgb_pipeline.predict_proba(X)

    assert probabilities.shape == (len(X), 2)
    assert np.isfinite(probabilities).all()
    assert np.all(probabilities >= 0)
    assert np.all(probabilities <= 1)

    assert np.allclose(
        probabilities.sum(axis=1), 1
    )


# 7. Karar eşiği kontrolü
def test_decision_threshold(
    xgb_pipeline, test_data
):
    features = list(
        xgb_pipeline.feature_names_in_
    )

    X = test_data[features]

    classes = list(xgb_pipeline.classes_)
    fraud_index = classes.index(1)

    probabilities = xgb_pipeline.predict_proba(
        X
    )[:, fraud_index]

    threshold = 0.8334

    predictions = (
        probabilities >= threshold
    ).astype(int)

    assert 0 < threshold < 1
    assert len(predictions) == len(X)
    assert set(predictions).issubset({0, 1})


# 8. SHAP sonuçlarının kontrolü
def test_shap_results():
    path = (
        RESULTS_DIR /
        "shap_feature_importance.csv"
    )

    assert path.exists()

    df = pd.read_csv(path)

    assert not df.empty
    assert "Öznitelik" in df.columns
    assert "Ortalama Mutlak SHAP" in df.columns

    values = pd.to_numeric(
        df["Ortalama Mutlak SHAP"],
        errors="raise"
    )

    assert np.isfinite(values).all()
    assert (values >= 0).all()


# 9. Model değerlendirme sonuçları
def test_evaluation_results():
    path = RESULTS_DIR / "test_results.csv"

    assert path.exists()

    df = pd.read_csv(path)

    assert len(df) == len(MODEL_NAMES)


# 10. Grafik dosyalarının kontrolü
@pytest.mark.parametrize(
    "filename",
    [
        "model_comparison.png",
        "roc_curves.png",
        "precision_recall_curves.png",
        "xgboost_confusion_matrix.png",
        "risk_distribution.png",
    ]
)
def test_evaluation_graphs(filename):
    path = RESULTS_DIR / filename

    assert path.exists()
    assert path.stat().st_size > 0


# 11. PDF raporlarının kontrolü
def test_pdf_reports():
    reports = list(
        REPORTS_DIR.glob("*.pdf")
    )

    assert len(reports) > 0

    for report in reports:
        assert report.stat().st_size > 0

        with report.open("rb") as file:
            assert file.read(5) == b"%PDF-"
