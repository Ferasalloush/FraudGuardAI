from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from config import (
    MODELS_DIR,
    PROCESSED_DIR,
    NUMERICAL_FEATURES,
    CATEGORICAL_FEATURES,
    BINARY_FEATURES,
    FEATURES,
    TARGET_COLUMN,
)
from src.validation import validate_transaction_amount

# Sayfa ayarları
st.set_page_config(
    page_title="İşlem Analizi | FraudGuard AI",
    page_icon="🔍",
    layout="wide",
)

# Arayüz tasarımı
st.markdown("""
<style>

    .hero {
        background: linear-gradient(
            110deg, #182554, #102033, #124657
        );
        padding: 40px;
        border-radius: 20px;
        margin-bottom: 25px;
        border: 1px solid #334155;
    }

    .hero h1 {
        color: #f8fafc;
        font-size: 38px;
        margin-bottom: 12px;
    }

    .hero p {
        color: #cbd5e1;
        font-size: 16px;
    }

    .metric-card {
        background: #1e293b;
        border: 1px solid #334155;
        border-radius: 16px;
        padding: 22px;
        margin-bottom: 12px;
    }

    .metric-label {
        color: #cbd5e1;
        font-size: 14px;
    }

    .metric-value {
        color: #38bdf8;
        font-size: 30px;
        font-weight: 750;
        margin-top: 8px;
    }

    .result-normal {
        background: #052e25;
        border: 1px solid #22c55e;
        padding: 30px;
        border-radius: 18px;
        color: #86efac;
        text-align: center;
    }

    .result-fraud {
        background: #450a0a;
        border: 1px solid #ef4444;
        padding: 30px;
        border-radius: 18px;
        color: #fca5a5;
        text-align: center;
    }

    .stButton > button {
        border-radius: 10px;
        font-weight: 600;
    }

</style>
""", unsafe_allow_html=True)


# Model seçenekleri
MODEL_OPTIONS = {
    "XGBoost": "xgboost.joblib",
    "Random Forest": "random_forest.joblib",
    "Decision Tree": "decision_tree.joblib",
    "Logistic Regression": "logistic_regression.joblib",
    "Baseline": "baseline.joblib",
}


# Model yükleme
@st.cache_resource
def load_model(filename):

    model_path = MODELS_DIR / filename

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model bulunamadı: {model_path}"
        )

    return joblib.load(model_path)


# Geliştirme verisini yükleme
@st.cache_data
def load_sample_data():

    path = PROCESSED_DIR / "train_data.csv"

    if not path.exists():
        return pd.DataFrame()

    return pd.read_csv(
        path,
        usecols=FEATURES + [TARGET_COLUMN],
        low_memory=False,
    )


# Metrik kartı
def metric_card(label, value):

    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">
                {label}
            </div>
            <div class="metric-value">
                {value}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# Varsayılan işlem bilgileri
def default_values():

    values = {
        feature: np.nan
        for feature in FEATURES
    }

    values["TransactionAmt"] = 100.0
    values["ProductCD"] = "W"
    values["card4"] = "visa"
    values["card6"] = "debit"

    return values


# Oturum bilgileri
if "transaction_values" not in st.session_state:
    st.session_state.transaction_values = (
        default_values()
    )

if "transaction_result" not in st.session_state:
    st.session_state.transaction_result = None

if "transaction_version" not in st.session_state:
    st.session_state.transaction_version = 0

if "sample_label" not in st.session_state:
    st.session_state.sample_label = None


# Örnek işlem yükleme
def set_transaction(values, label=None):

    st.session_state.transaction_values = values
    st.session_state.transaction_result = None
    st.session_state.sample_label = label
    st.session_state.transaction_version += 1


def load_example(target):

    data = load_sample_data()

    if data.empty:
        st.warning(
            "Geliştirme veri dosyası bulunamadı."
        )
        return

    examples = data[
        data[TARGET_COLUMN] == target
    ]

    if examples.empty:
        st.warning("Uygun örnek bulunamadı.")
        return

    sample = examples.sample(1).iloc[0]

    values = {
        feature: sample[feature]
        for feature in FEATURES
    }

    set_transaction(values, target)


# Kenar menüsü
with st.sidebar:

    st.title("🛡️ FraudGuard AI")

    st.caption("Tekil İşlem Analizi")

    st.divider()

    selected_model = st.selectbox(
        "Model Seçimi",
        list(MODEL_OPTIONS.keys()),
        key="transaction_model",
    )

    try:
        bundle = load_model(
            MODEL_OPTIONS[selected_model]
        )

        pipeline = bundle["pipeline"]
        threshold = float(bundle["threshold"])
        model_features = list(bundle["features"])

    except Exception as error:

        st.error(f"Model yükleme hatası: {error}")
        st.stop()

    st.success(f"Aktif Model: {selected_model}")

    st.metric(
        "Karar Eşiği",
        f"{threshold:.4f}"
    )

    st.divider()

    st.page_link(
        "app.py",
        label="Ana Sayfaya Dön",
        icon="🏠",
    )


# Sayfa başlığı
st.markdown("""
<div class="hero">
    <h1>🔍 Tekil İşlem Analizi</h1>
    <p>
        Finansal işlem özelliklerini kullanarak
        makine öğrenmesi tabanlı dolandırıcılık
        risk değerlendirmesi gerçekleştirin.
    </p>
</div>
""", unsafe_allow_html=True)

st.info(
    "Analiz, daha önce eğitilmiş model ve "
    "geliştirme verisinde belirlenen karar "
    "eşiği kullanılarak gerçekleştirilir."
)


# Model bilgileri
col1, col2, col3 = st.columns(3)

with col1:
    metric_card("Aktif Model", selected_model)

with col2:
    metric_card(
        "Öznitelik Sayısı",
        len(model_features)
    )

with col3:
    metric_card(
        "Karar Eşiği",
        f"%{threshold * 100:.2f}"
    )

st.divider()


# Örnek işlem seçenekleri
st.subheader("Örnek İşlem Yükle")

st.caption(
    "Örnek işlemler geliştirme veri setinden "
    "rastgele seçilmektedir."
)

col1, col2, col3 = st.columns(3)

with col1:

    if st.button(
        "🟢 Normal İşlem Yükle",
        use_container_width=True,
    ):
        load_example(0)

with col2:

    if st.button(
        "🔴 Dolandırıcılık Örneği Yükle",
        use_container_width=True,
    ):
        load_example(1)

with col3:

    if st.button(
        "🔄 Formu Sıfırla",
        use_container_width=True,
    ):
        set_transaction(default_values())


# İşlem bilgileri
st.divider()

st.subheader("İşlem Bilgileri")

values = st.session_state.transaction_values

version = st.session_state.transaction_version

input_data = {}


# Kategorik giriş fonksiyonu
def category_input(feature, label, options):

    current = values.get(feature, np.nan)

    choices = list(options)

    if pd.notna(current) and current not in choices:
        choices.append(current)

    choices.append("Bilinmiyor")

    index = (
        choices.index(current)
        if pd.notna(current)
        else len(choices) - 1
    )

    selected = st.selectbox(
        label,
        choices,
        index=index,
        key=f"{feature}_{version}",
    )

    return (
        np.nan
        if selected == "Bilinmiyor"
        else selected
    )


# Sayısal giriş fonksiyonu
def numeric_input(feature, label):

    current = values.get(feature, np.nan)

    initial = (
        ""
        if pd.isna(current)
        else str(float(current))
    )

    return st.text_input(
        label,
        value=initial,
        placeholder="Eksik değer için boş bırakın",
        key=f"{feature}_{version}",
    )


with st.form("transaction_form"):

    col1, col2 = st.columns(2)

    with col1:

        input_data["TransactionAmt"] = numeric_input(
            "TransactionAmt",
            "İşlem Tutarı (TransactionAmt)",
        )

        input_data["ProductCD"] = category_input(
            "ProductCD",
            "Ürün Kodu (ProductCD)",
            ["W", "H", "C", "S", "R"],
        )

    with col2:

        input_data["card4"] = category_input(
            "card4",
            "Kart Markası",
            [
                "visa",
                "mastercard",
                "american express",
                "discover",
            ],
        )

        input_data["card6"] = category_input(
            "card6",
            "Kart Türü",
            [
                "debit",
                "credit",
                "debit or credit",
                "charge card",
            ],
        )

    # C özellikleri
    with st.expander(
        "📊 Sayım Özellikleri (C1 – C14)"
    ):

        st.caption(
            "Veri setindeki anonimleştirilmiş "
            "sayım değişkenleri."
        )

        columns = st.columns(4)

        for i in range(1, 15):

            feature = f"C{i}"

            with columns[(i - 1) % 4]:

                input_data[feature] = numeric_input(
                    feature,
                    feature,
                )

    # D özellikleri
    with st.expander(
        "⏱️ Zaman Özellikleri (D1 – D5)"
    ):

        st.caption(
            "Veri setindeki anonimleştirilmiş "
            "zaman değişkenleri."
        )

        columns = st.columns(3)

        for i in range(1, 6):

            feature = f"D{i}"

            with columns[(i - 1) % 3]:

                input_data[feature] = numeric_input(
                    feature,
                    feature,
                )

    # İkili özellikler
    with st.expander(
        "🔗 Eşleşme Özellikleri (M1 – M2)"
    ):

        col1, col2 = st.columns(2)

        with col1:

            input_data["M1"] = category_input(
                "M1",
                "M1 Eşleşme Durumu",
                ["T", "F"],
            )

        with col2:

            input_data["M2"] = category_input(
                "M2",
                "M2 Eşleşme Durumu",
                ["T", "F"],
            )

    submitted = st.form_submit_button(
        "🔍 İşlemi Analiz Et",
        type="primary",
        use_container_width=True,
    )


# Tahmin işlemi
if submitted:

    st.session_state.transaction_result = None
    sample_label = st.session_state.sample_label
    st.session_state.sample_label = None

    try:

        for feature in NUMERICAL_FEATURES:

            raw_value = input_data[feature].strip()

            input_data[feature] = (
                float(raw_value.replace(",", "."))
                if raw_value
                else np.nan
            )

            value = input_data[feature]

            if (
                feature != "TransactionAmt"
                and pd.notna(value)
                and not np.isfinite(value)
            ):
                raise ValueError(
                    f"{feature}: Geçersiz sayısal değer."
                )

        # Eğitimdeki sütun sırası korunur
        transaction = pd.DataFrame(
            [input_data],
            columns=model_features,
        )
        validate_transaction_amount(transaction["TransactionAmt"])

        # Pozitif sınıfın sütununu belirle
        classes = list(pipeline.classes_)

        fraud_index = classes.index(1)

        # Risk skoru
        score = float(
            pipeline.predict_proba(
                transaction
            )[0][fraud_index]
        )

        prediction = int(score >= threshold)

        st.session_state.transaction_result = {
            "model": selected_model,
            "score": score,
            "threshold": threshold,
            "prediction": prediction,
            "data": input_data.copy(),
        }

        st.session_state.transaction_values = (
            input_data.copy()
        )
        if sample_label is not None:
            original = pd.Series(values, index=FEATURES, dtype=object)
            analyzed = pd.Series(input_data, index=FEATURES, dtype=object)
            if original.equals(analyzed):
                st.session_state.sample_label = sample_label

    except Exception as error:

        st.error(f"Analiz hatası: {error}")


if st.session_state.sample_label is not None:
    st.caption(
        "Yüklenen örneğin gerçek sınıfı: "
        + (
            "Normal İşlem"
            if st.session_state.sample_label == 0
            else "Dolandırıcılık"
        )
    )


# Analiz sonucu
result = st.session_state.transaction_result

if result is not None:

    if result["model"] != selected_model:

        st.info(
            "Model değiştirildi. Yeni sonuç için "
            "işlemi tekrar analiz edin."
        )

    else:

        st.divider()

        st.subheader("Analiz Sonucu")

        score = result["score"]

        prediction = result["prediction"]

        decision_threshold = result["threshold"]

        if prediction == 1:

            st.markdown("""
            <div class="result-fraud">
                <h2>⚠️ Şüpheli İşlem</h2>
                <p>
                    İşlem, modelin karar eşiğine
                    göre dolandırıcılık açısından
                    şüpheli olarak sınıflandırıldı.
                </p>
            </div>
            """, unsafe_allow_html=True)

        else:

            st.markdown("""
            <div class="result-normal">
                <h2>✓ Normal İşlem</h2>
                <p>
                    İşlem, modelin karar eşiğine
                    göre normal olarak
                    sınıflandırıldı.
                </p>
            </div>
            """, unsafe_allow_html=True)

        st.write("")

        col1, col2, col3 = st.columns(3)

        with col1:

            metric_card(
                "Risk Skoru",
                f"%{score * 100:.2f}",
            )

        with col2:

            metric_card(
                "Karar Eşiği",
                f"%{decision_threshold * 100:.2f}",
            )

        with col3:

            metric_card(
                "Tahmin Sınıfı",
                "Şüpheli" if prediction else "Normal",
            )

        # Risk göstergesi
        st.subheader("Risk Göstergesi")

        st.progress(
            float(np.clip(score, 0, 1)),
            text=f"Risk Skoru: %{score * 100:.2f}",
        )

        st.caption(
            f"Karar eşiği: "
            f"%{decision_threshold * 100:.2f}"
        )

        # Karar açıklaması
        if prediction:

            st.warning(
                "Risk skoru karar eşiğine eşit "
                "veya karar eşiğinden yüksektir."
            )

        else:

            st.success(
                "Risk skoru karar eşiğinin "
                "altındadır."
            )

        # Analiz detayları
        with st.expander("İşlem Detayları"):

            detail_df = pd.DataFrame(
                [result["data"]]
            )

            st.dataframe(
                detail_df,
                use_container_width=True,
            )

        # CSV raporu
        report = {
            **result["data"],
            "Model": result["model"],
            "RiskScore": score,
            "Threshold": decision_threshold,
            "Prediction": prediction,
            "Result": (
                "Supheli Islem"
                if prediction
                else "Normal Islem"
            ),
        }

        report_df = pd.DataFrame([report])

        st.download_button(
            label="📥 Analiz Sonucunu CSV Olarak İndir",
            data=report_df.to_csv(
                index=False
            ).encode("utf-8-sig"),
            file_name="fraudguard_islem_analizi.csv",
            mime="text/csv",
            use_container_width=True,
        )


# Akademik uyarı
st.divider()

st.info(
    "Bu sistem akademik amaçlarla geliştirilmiştir. "
    "Risk skorları kalibre edilmiş finansal "
    "olasılıklar değildir. Normal işlem tahmini, "
    "dolandırıcılık olmadığını garanti etmez."
)

st.caption(
    "FraudGuard AI | Tekil İşlem Analizi | "
    "Veri Madenciliği Final Projesi"
)
