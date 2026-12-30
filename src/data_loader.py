
import pandas as pd

from config import (
    DATASET_PATH,
    PROCESSED_DIR,
    REQUIRED_COLUMNS,
    TARGET_COLUMN,
    TIME_COLUMN,
    ID_COLUMN,
    FEATURES,
    TEST_SIZE,
)


def development_data_path():
    if DATASET_PATH.is_file():
        return DATASET_PATH
    return PROCESSED_DIR / "train_data.csv"


def load_development_data(path, columns):
    """Load development rows and include transaction IDs when available."""
    columns = [*columns, TIME_COLUMN, ID_COLUMN]
    if path != DATASET_PATH:
        return pd.read_csv(path, usecols=lambda name: name in columns, low_memory=False)

    data = pd.read_csv(path, usecols=columns, low_memory=False)
    data = data.sort_values(TIME_COLUMN, kind="stable", ignore_index=True)
    split_index = int(len(data) * (1 - TEST_SIZE))
    return data.iloc[:split_index].copy()


def load_data():
    """Proje veri setini yükler."""

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Veri seti bulunamadı: {DATASET_PATH}"
        )

    print("Veri seti yükleniyor...")

    # Orijinal sütun sayısını kontrol et
    original_columns = pd.read_csv(
        DATASET_PATH,
        nrows=0
    ).columns

    print(f"Orijinal sütun sayısı: {len(original_columns)}")

    # Gerekli sütunları kontrol et
    missing_columns = [
        col for col in REQUIRED_COLUMNS
        if col not in original_columns
    ]

    if missing_columns:
        raise ValueError(
            f"Eksik sütunlar: {missing_columns}"
        )

    # Yalnızca proje kapsamında gerekli sütunları yükle
    df = pd.read_csv(
        DATASET_PATH,
        usecols=REQUIRED_COLUMNS,
        low_memory=False
    )

    # Verileri zaman sırasına göre düzenle
    df = df.sort_values(
        TIME_COLUMN,
        kind="stable"
    ).reset_index(drop=True)

    print("Veri seti başarıyla yüklendi.")

    return df


def inspect_data(df):
    """Veri setinin temel bilgilerini gösterir."""

    print("\n" + "=" * 50)
    print("FRAUDGUARD AI - VERİ SETİ ANALİZİ")
    print("=" * 50)

    print(f"Toplam işlem: {len(df):,}")
    print(f"Yüklenen sütun sayısı: {df.shape[1]}")
    print(f"Model öznitelik sayısı: {len(FEATURES)}")

    normal_count = (df[TARGET_COLUMN] == 0).sum()
    fraud_count = (df[TARGET_COLUMN] == 1).sum()

    fraud_ratio = fraud_count / len(df) * 100

    print(f"\nNormal işlem: {normal_count:,}")
    print(f"Dolandırıcılık: {fraud_count:,}")
    print(f"Dolandırıcılık oranı: %{fraud_ratio:.2f}")

    print("\nEksik değer sayıları:")
    print(df.isnull().sum())

    print("\nVeri türleri:")
    print(df.dtypes)

    print("\nİlk 5 işlem:")
    print(df.head())

    print("\nVeri kontrolü tamamlandı.")


if __name__ == "__main__":
    data = load_data()
    inspect_data(data)
