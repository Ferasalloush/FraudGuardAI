
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# Proje dizini
BASE_DIR = Path(__file__).resolve().parents[1]

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from config import (
    MODELS_DIR,
    NUMERICAL_FEATURES,
    CATEGORICAL_FEATURES,
    BINARY_FEATURES,
    FEATURES,
    ID_COLUMN,
    RANDOM_STATE,
)
from src.data_loader import development_data_path, load_development_data
from src.validation import validate_transaction_amount

# Sayfa ayarları
st.set_page_config(
    page_title="Toplu Analiz | FraudGuard AI",
    page_icon="📂",
    layout="wide"
)

# Arayüz tasarımı
st.markdown("""
<style>
html, body, .stApp {
    direction: ltr !important;
}

.block-container {
    padding-top: 2.5rem;
    padding-bottom: 2rem;
}

.hero {
    background: linear-gradient(
        110deg, #172554, #111827, #164e63
    );
    padding: 35px;
    border-radius: 18px;
    border: 1px solid #334155;
    margin-bottom: 24px;
}

.hero h1 {
    color: #f8fafc;
    font-size: 34px;
    margin-bottom: 15px;
}

.hero p {
    color: #cbd5e1;
    font-size: 15px;
}

div[data-testid="stMetric"] {
    background-color: #1e293b;
    border: 1px solid #334155;
    padding: 20px;
    border-radius: 14px;
}

div[data-testid="stMetricValue"] {
    color: #38bdf8;
    font-weight: 700;
}

.stButton > button,
.stDownloadButton > button {
    border-radius: 9px;
}

</style>
""", unsafe_allow_html=True)


# Model dosyaları
MODEL_FILES = {
    "XGBoost": "xgboost.joblib",
    "Random Forest": "random_forest.joblib",
    "Decision Tree": "decision_tree.joblib",
    "Logistic Regression": "logistic_regression.joblib",
    "Baseline": "baseline.joblib"
}


@st.cache_resource
def load_model(model_name):
    model_path = MODELS_DIR / MODEL_FILES[model_name]
    return joblib.load(model_path)


@st.cache_data
def load_sample_data(path, modified_time):
    development = load_development_data(path, FEATURES)

    sample = development.sample(
        n=min(1000, len(development)),
        random_state=RANDOM_STATE
    )

    columns = [ID_COLUMN, *FEATURES] if ID_COLUMN in sample else FEATURES
    return sample[columns].reset_index(drop=True)


def prepare_input(df, model_features):
    missing_columns = [
        col for col in model_features
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            "Eksik sütunlar: "
            + ", ".join(missing_columns)
        )

    prepared = df[model_features].copy()

    # Sayısal sütunları doğrula
    for col in NUMERICAL_FEATURES:
        if col in prepared.columns:
            original = prepared[col]

            converted = pd.to_numeric(
                original,
                errors="coerce"
            )

            invalid = (
                original.notna()
                & converted.isna()
            )

            if invalid.any():
                raise ValueError(
                    f"{col}: Geçersiz sayısal değer bulundu."
                )

            if col == "TransactionAmt":
                validate_transaction_amount(converted)

            prepared[col] = converted.replace(
                [np.inf, -np.inf],
                np.nan
            )

    # Kategorik ve ikili sütunlar
    for col in (
        CATEGORICAL_FEATURES + BINARY_FEATURES
    ):
        if col in prepared.columns:
            prepared[col] = prepared[col].map(
                lambda value: (
                    str(value).strip()
                    if pd.notna(value)
                    else np.nan
                )
            )

            prepared[col] = prepared[col].replace(
                "", np.nan
            )

    return prepared


def analyze_transactions(df, model_bundle):
    pipeline = model_bundle["pipeline"]

    threshold = float(
        model_bundle["threshold"]
    )

    model_features = list(
        model_bundle["features"]
    )

    X = prepare_input(
        df,
        model_features
    )

    classes = list(pipeline.classes_)

    if 1 not in classes:
        raise ValueError(
            "Modelde dolandırıcılık sınıfı bulunamadı."
        )

    fraud_index = classes.index(1)

    # Eğitilmiş pipeline ile tahmin
    scores = pipeline.predict_proba(X)[
        :, fraud_index
    ]

    predictions = (
        scores >= threshold
    ).astype(int)

    results = df.copy()

    results["Risk_Skoru"] = scores

    results["Risk_Yuzdesi"] = np.round(
        scores * 100,
        2
    )

    results["Karar_Esigi"] = threshold

    results["Tahmin"] = predictions

    results["Tahmin_Sinifi"] = np.where(
        predictions == 1,
        "Dolandırıcılık",
        "Normal"
    )

    return results


# Kenar menüsü
with st.sidebar:
    st.title("🛡️ FraudGuard AI")

    st.caption("Toplu İşlem Analizi")

    st.divider()

    selected_model = st.selectbox(
        "Model Seçimi",
        list(MODEL_FILES.keys())
    )

    try:
        model_bundle = load_model(
            selected_model
        )

    except Exception as error:
        st.error(
            f"Model yüklenemedi: {error}"
        )
        st.stop()

    threshold = float(
        model_bundle["threshold"]
    )

    model_features = list(
        model_bundle["features"]
    )

    st.success(
        f"Aktif Model: {selected_model}"
    )

    st.metric(
        "Karar Eşiği",
        f"{threshold:.4f}"
    )

    st.metric(
        "Öznitelik Sayısı",
        len(model_features)
    )

    st.divider()

    st.page_link(
        "app.py",
        label="Ana Sayfaya Dön",
        icon="🏠"
    )


# Başlık
st.markdown("""
<div class="hero">
    <h1>📂 Toplu İşlem Analizi</h1>
    <p>
        CSV dosyalarındaki finansal işlemleri
        makine öğrenmesi ile toplu olarak analiz edin
        ve şüpheli işlemleri belirleyin.
    </p>
</div>
""", unsafe_allow_html=True)

st.info(
    "Analiz, daha önce eğitilmiş model ve "
    "geliştirme verisinde belirlenen karar "
    "eşiği kullanılarak gerçekleştirilir."
)

col1, col2, col3 = st.columns(3)

col1.metric(
    "Aktif Model",
    selected_model
)

col2.metric(
    "Öznitelik Sayısı",
    len(model_features)
)

col3.metric(
    "Karar Eşiği",
    f"%{threshold * 100:.2f}"
)

st.divider()


# Örnek CSV
st.subheader("📥 Örnek CSV Dosyası")

st.write(
    "Sistemi test etmek için geliştirme veri "
    "setinden seçilen 1.000 örnek işlemi indirin."
)

if st.button(
    "Örnek CSV Hazırla",
    key="prepare_sample"
):
    try:
        with st.spinner(
            "Örnek dosya hazırlanıyor..."
        ):
            path = development_data_path()
            st.session_state["batch_sample"] = (
                load_sample_data(path, path.stat().st_mtime_ns)
            )

    except Exception as error:
        st.error(
            f"Örnek veri hazırlanamadı: {error}"
        )

if "batch_sample" in st.session_state:
    sample_df = st.session_state[
        "batch_sample"
    ]

    st.download_button(
        label="📥 Örnek CSV İndir",
        data=sample_df.to_csv(
            index=False
        ).encode("utf-8-sig"),
        file_name="fraudguard_ornek_1000.csv",
        mime="text/csv"
    )

# Boş CSV şablonu
template = pd.DataFrame(
    columns=["TransactionID"] + model_features
)

st.download_button(
    label="📄 Boş CSV Şablonu İndir",
    data=template.to_csv(
        index=False
    ).encode("utf-8-sig"),
    file_name="fraudguard_csv_sablonu.csv",
    mime="text/csv"
)

with st.expander("Gerekli CSV Sütunları"):
    st.code(
        ", ".join(model_features),
        language="text"
    )

st.divider()


# Dosya yükleme
st.subheader("📤 CSV Dosyası Yükle")

uploaded_file = st.file_uploader(
    "Analiz edilecek CSV dosyasını seçin",
    type=["csv"]
)

if uploaded_file is None:
    st.info(
        "Analize başlamak için bir CSV dosyası yükleyin."
    )
    st.stop()

try:
    df = pd.read_csv(
        uploaded_file,
        encoding="utf-8-sig"
    )

    df.columns = df.columns.str.strip()

except Exception as error:
    st.error(
        f"CSV dosyası okunamadı: {error}"
    )
    st.stop()

if df.empty:
    st.warning("Yüklenen dosya boş.")
    st.stop()

if len(df) > 100000:
    st.error(
        "Tek analizde en fazla 100.000 işlem yüklenebilir."
    )
    st.stop()

missing_columns = [
    col for col in model_features
    if col not in df.columns
]

if missing_columns:
    st.error(
        "CSV dosyasında gerekli sütunlar eksik."
    )

    st.write(missing_columns)
    st.stop()

st.success(
    f"Dosya başarıyla yüklendi: "
    f"{len(df):,} işlem"
)

if "isFraud" in df.columns:
    st.info(
        "Gerçek sınıf etiketi tahmin girdisi "
        "olarak kullanılmayacaktır."
    )

# Dosya bilgileri
col1, col2, col3 = st.columns(3)

col1.metric(
    "İşlem Sayısı",
    f"{len(df):,}"
)

col2.metric(
    "Sütun Sayısı",
    len(df.columns)
)

col3.metric(
    "Eksik Değer",
    f"{df[model_features].isna().sum().sum():,}"
)

with st.expander(
    "Yüklenen Veriyi Önizle",
    expanded=True
):
    st.dataframe(
        df.head(20),
        use_container_width=True,
        hide_index=True
    )

st.divider()


# Analiz durumu
import hashlib

file_hash = hashlib.sha256(
    uploaded_file.getvalue()
).hexdigest()

analysis_key = (
    file_hash,
    selected_model,
    threshold
)

if st.session_state.get(
    "batch_analysis_key"
) != analysis_key:
    st.session_state.pop(
        "batch_results",
        None
    )

# Analizi başlat
if st.button(
    "🔍 Tüm İşlemleri Analiz Et",
    type="primary",
    use_container_width=True
):
    try:
        with st.spinner(
            "Finansal işlemler analiz ediliyor..."
        ):
            results = analyze_transactions(
                df,
                model_bundle
            )

            st.session_state[
                "batch_results"
            ] = results

            st.session_state[
                "batch_analysis_key"
            ] = analysis_key

        st.success(
            "Toplu analiz başarıyla tamamlandı."
        )

    except Exception as error:
        st.session_state.pop(
            "batch_results",
            None
        )

        st.error(
            f"Analiz sırasında hata oluştu: {error}"
        )

if "batch_results" not in st.session_state:
    st.stop()

results = st.session_state[
    "batch_results"
]

st.divider()


# Analiz sonuçları
st.header("📊 Toplu Analiz Sonuçları")

total = len(results)

fraud_count = int(
    results["Tahmin"].sum()
)

normal_count = total - fraud_count

fraud_rate = (
    fraud_count / total * 100
)

average_risk = (
    results["Risk_Skoru"].mean() * 100
)

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Toplam İşlem",
    f"{total:,}"
)

col2.metric(
    "Normal İşlem",
    f"{normal_count:,}"
)

col3.metric(
    "Şüpheli İşlem",
    f"{fraud_count:,}"
)

col4.metric(
    "Şüpheli İşlem Oranı",
    f"%{fraud_rate:.2f}"
)

st.metric(
    "Ortalama Risk Skoru",
    f"%{average_risk:.2f}"
)

if fraud_count > 0:
    st.warning(
        f"{fraud_count:,} işlem model tarafından "
        "şüpheli olarak sınıflandırıldı."
    )

else:
    st.success(
        "Karar eşiğini aşan işlem bulunamadı."
    )

st.divider()


# Grafikler
st.subheader("📈 Sonuç Grafikleri")

chart_col1, chart_col2 = st.columns(2)

with chart_col1:
    st.markdown("#### Tahmin Dağılımı")

    distribution = pd.DataFrame({
        "Sınıf": [
            "Normal",
            "Dolandırıcılık"
        ],
        "İşlem Sayısı": [
            normal_count,
            fraud_count
        ]
    })

    st.bar_chart(
        distribution.set_index("Sınıf"),
        color="#38bdf8"
    )

with chart_col2:
    st.markdown("#### Risk Skoru Dağılımı")

    risk_bins = pd.cut(
        results["Risk_Skoru"],
        bins=np.linspace(0, 1, 11),
        include_lowest=True
    )

    risk_distribution = (
        risk_bins.value_counts()
        .sort_index()
    )

    risk_distribution.index = [
        f"%{i * 10} - %{(i + 1) * 10}"
        for i in range(10)
    ]

    st.bar_chart(
        risk_distribution,
        color="#f59e0b"
    )

st.divider()


# Sonuç tablosu
st.subheader("📋 İşlem Sonuçları")

filter_col1, filter_col2 = st.columns(2)

with filter_col1:
    selected_filter = st.selectbox(
        "İşlem Türü",
        [
            "Tüm İşlemler",
            "Normal İşlemler",
            "Şüpheli İşlemler"
        ]
    )

with filter_col2:
    min_risk = st.slider(
        "Minimum Risk Skoru (%)",
        min_value=0,
        max_value=100,
        value=0
    )

filtered = results.copy()

if selected_filter == "Normal İşlemler":
    filtered = filtered[
        filtered["Tahmin"] == 0
    ]

elif selected_filter == "Şüpheli İşlemler":
    filtered = filtered[
        filtered["Tahmin"] == 1
    ]

filtered = filtered[
    filtered["Risk_Skoru"] * 100 >= min_risk
]

filtered = filtered.sort_values(
    "Risk_Skoru",
    ascending=False
)

st.caption(
    f"Gösterilen işlem sayısı: {len(filtered):,}"
)

display_columns = [
    col for col in [
        "TransactionID",
        "TransactionAmt",
        "ProductCD",
        "card4",
        "card6",
        "Risk_Yuzdesi",
        "Tahmin_Sinifi"
    ]
    if col in filtered.columns
]

st.dataframe(
    filtered[display_columns],
    use_container_width=True,
    hide_index=True,
    column_config={
        "Risk_Yuzdesi": st.column_config.ProgressColumn(
            "Risk Skoru (%)",
            min_value=0,
            max_value=100,
            format="%.2f%%"
        ),
        "Tahmin_Sinifi": "Tahmin Sonucu",
        "TransactionAmt": "İşlem Tutarı"
    }
)

st.divider()


# En riskli işlemler
st.subheader("🚨 En Yüksek Risk Skoruna Sahip 10 İşlem")

top_risk = results.sort_values(
    "Risk_Skoru",
    ascending=False
).head(10)

st.dataframe(
    top_risk[display_columns],
    use_container_width=True,
    hide_index=True
)

st.divider()


# CSV dışa aktarma
st.subheader("📥 Analiz Sonuçlarını İndir")

export_col1, export_col2, export_col3 = (
    st.columns(3)
)

with export_col1:
    st.download_button(
        label="Tüm Sonuçları İndir",
        data=results.to_csv(
            index=False
        ).encode("utf-8-sig"),
        file_name="fraudguard_toplu_sonuclar.csv",
        mime="text/csv",
        use_container_width=True
    )

with export_col2:
    suspicious = results[
        results["Tahmin"] == 1
    ]

    st.download_button(
        label="Şüpheli İşlemleri İndir",
        data=suspicious.to_csv(
            index=False
        ).encode("utf-8-sig"),
        file_name="fraudguard_supheli_islemler.csv",
        mime="text/csv",
        use_container_width=True
    )

with export_col3:
    st.download_button(
        label="Filtrelenen Sonuçları İndir",
        data=filtered.to_csv(
            index=False
        ).encode("utf-8-sig"),
        file_name="fraudguard_filtrelenen_sonuclar.csv",
        mime="text/csv",
        use_container_width=True
    )

st.divider()

st.info(
    "Bu sistem akademik amaçlarla geliştirilmiştir. "
    "Risk skorları kalibre edilmiş finansal "
    "olasılıklar değildir. Şüpheli işlem tahmini "
    "kesin dolandırıcılık kanıtı değildir."
)

st.caption(
    "FraudGuard AI | Toplu İşlem Analizi | "
    "Veri Madenciliği Final Projesi"
)
