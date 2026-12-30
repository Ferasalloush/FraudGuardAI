
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder
)
from sklearn.pipeline import Pipeline
from sklearn.model_selection import TimeSeriesSplit
from sklearn.utils.class_weight import compute_class_weight

from config import (
    FEATURES,
    NUMERICAL_FEATURES,
    CATEGORICAL_FEATURES,
    BINARY_FEATURES,
    TARGET_COLUMN,
    TIME_COLUMN,
    TEST_SIZE,
    CV_SPLITS,
    PROCESSED_DIR
)

from src.data_loader import load_data


def split_data(df):
    """Verileri zaman sırasına göre böler."""

    df = df.sort_values(
        TIME_COLUMN,
        kind="stable"
    ).reset_index(drop=True)

    split_index = int(
        len(df) * (1 - TEST_SIZE)
    )

    train_df = df.iloc[:split_index].copy()
    test_df = df.iloc[split_index:].copy()

    X_train = train_df[FEATURES].copy()
    y_train = train_df[TARGET_COLUMN].copy()

    X_test = test_df[FEATURES].copy()
    y_test = test_df[TARGET_COLUMN].copy()

    return X_train, X_test, y_train, y_test


def create_preprocessor(scale_numeric=False):
    """Model için ön işleme pipeline oluşturur."""

    # Sayısal eksik değerleri medyan ile doldur
    numerical_steps = [
        (
            "imputer",
            SimpleImputer(
                strategy="median",
                keep_empty_features=True
            )
        )
    ]

    # Ölçekleme yalnızca gerekli modellerde
    if scale_numeric:
        numerical_steps.append(
            ("scaler", StandardScaler())
        )

    numerical_pipeline = Pipeline(
        steps=numerical_steps
    )

    # Kategorik ve ikili değişkenler
    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    missing_values=np.nan,
                    strategy="constant",
                    fill_value="Missing"
                )
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False
                )
            )
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numerical",
                numerical_pipeline,
                NUMERICAL_FEATURES
            ),
            (
                "categorical",
                categorical_pipeline,
                CATEGORICAL_FEATURES
                + BINARY_FEATURES
            )
        ],
        remainder="drop"
    )

    return preprocessor


def get_class_weights(y_train):
    """Eğitim verisine göre sınıf ağırlıklarını hesaplar."""

    classes = np.array([0, 1])

    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=y_train
    )

    return {
        int(label): float(weight)
        for label, weight in zip(classes, weights)
    }


def get_time_series_cv():
    """Dört katlı zaman sıralı çapraz doğrulama."""

    return TimeSeriesSplit(
        n_splits=CV_SPLITS
    )


def save_split_data(df):
    """Ham geliştirme ve test verilerini kaydeder."""

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    df = df.sort_values(
        TIME_COLUMN,
        kind="stable"
    ).reset_index(drop=True)

    split_index = int(
        len(df) * (1 - TEST_SIZE)
    )

    columns = FEATURES + [
        TARGET_COLUMN,
        TIME_COLUMN
    ]

    train_df = df.iloc[:split_index][columns]
    test_df = df.iloc[split_index:][columns]

    train_df.to_csv(
        PROCESSED_DIR / "train_data.csv",
        index=False
    )

    test_df.to_csv(
        PROCESSED_DIR / "test_data.csv",
        index=False
    )

    print("\nVeri dosyaları kaydedildi.")
    print("train_data.csv")
    print("test_data.csv")


def run_preprocessing_test():

    print("\n" + "=" * 55)
    print("FRAUDGUARD AI - VERİ ÖN İŞLEME")
    print("=" * 55)

    df = load_data()

    X_train, X_test, y_train, y_test = split_data(df)

    print(f"\nToplam işlem: {len(df):,}")
    print(f"Geliştirme verisi: {len(X_train):,}")
    print(f"Test verisi: {len(X_test):,}")
    print(f"Model öznitelik sayısı: {X_train.shape[1]}")

    print("\nGeliştirme sınıf dağılımı:")
    print(y_train.value_counts())

    print("\nSınıf ağırlıkları:")
    print(get_class_weights(y_train))

    # Pipeline yalnızca ilk eğitim katında denenir
    cv = get_time_series_cv()

    print("\nZaman sıralı çapraz doğrulama:")

    for fold, (train_idx, val_idx) in enumerate(
        cv.split(X_train),
        start=1
    ):
        print(
            f"Fold {fold}: "
            f"Eğitim = {len(train_idx):,}, "
            f"Validation = {len(val_idx):,}"
        )

    train_idx, val_idx = next(
        cv.split(X_train)
    )

    X_fold_train = X_train.iloc[train_idx]
    X_fold_val = X_train.iloc[val_idx]

    for model_name, scale in [
        ("Logistic Regression", True),
        ("Tree Models", False)
    ]:

        preprocessor = create_preprocessor(
            scale_numeric=scale
        )

        X_transformed = preprocessor.fit_transform(
            X_fold_train
        )

        X_val_transformed = preprocessor.transform(
            X_fold_val
        )

        print(f"\n{model_name}")
        print(f"Eğitim boyutu: {X_transformed.shape}")
        print(f"Validation boyutu: {X_val_transformed.shape}")

        missing_count = np.isnan(
            X_transformed
        ).sum()

        print(f"Kalan eksik değer: {missing_count}")

        if not np.isfinite(X_transformed).all():
            raise ValueError(
                "Geçersiz eğitim değerleri bulundu."
            )

        if not np.isfinite(X_val_transformed).all():
            raise ValueError(
                "Geçersiz validation değerleri bulundu."
            )

        print("Pipeline testi başarılı.")

    save_split_data(df)

    print("\nVeri ön işleme testi başarıyla tamamlandı.")
    print("Nihai test verisi model seçiminde kullanılmadı.")


if __name__ == "__main__":
    run_preprocessing_test()
