
from pathlib import Path

# Proje bilgileri
PROJECT_NAME = "FraudGuard AI"
COURSE_CODE = "FET445"
RANDOM_STATE = 42

# Proje dizinleri
BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"
REPORTS_DIR = BASE_DIR / "reports"

DATASET_PATH = RAW_DIR / "train_transaction.csv"

# Hedef, zaman ve kimlik değişkenleri
TARGET_COLUMN = "isFraud"
TIME_COLUMN = "TransactionDT"
ID_COLUMN = "TransactionID"

# Sayısal öznitelikler (20)
NUMERICAL_FEATURES = (
    ["TransactionAmt"]
    + [f"C{i}" for i in range(1, 15)]
    + [f"D{i}" for i in range(1, 6)]
)

# Kategorik öznitelikler (3)
CATEGORICAL_FEATURES = [
    "ProductCD",
    "card4",
    "card6"
]

# İkili öznitelikler (2)
BINARY_FEATURES = [
    "M1",
    "M2"
]

# Toplam 25 model özniteliği
FEATURES = (
    NUMERICAL_FEATURES
    + CATEGORICAL_FEATURES
    + BINARY_FEATURES
)

# Veri yükleme sütunları
REQUIRED_COLUMNS = FEATURES + [
    TARGET_COLUMN,
    TIME_COLUMN,
    ID_COLUMN
]

# Eğitim ve değerlendirme ayarları
TEST_SIZE = 0.20
CV_SPLITS = 4

# Sınıf etiketleri
CLASS_LABELS = {
    0: "Normal İşlem",
    1: "Dolandırıcılık"
}
