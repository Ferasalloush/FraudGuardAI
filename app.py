
import json
from pathlib import Path

import pandas as pd
import streamlit as st


# ==================================================
# PROJE AYARLARI
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

RESULTS_DIR = BASE_DIR / "results"
EVALUATION_DIR = RESULTS_DIR / "evaluation"
TRAINING_DIR = RESULTS_DIR / "training"
EDA_DIR = RESULTS_DIR / "eda"

MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data" / "processed"


st.set_page_config(
    page_title="FraudGuard AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==================================================
# ARAYÜZ TASARIMI
# ==================================================

st.markdown("""
<style>

html, body, .stApp {
    direction: ltr !important;
}

[data-testid="stAppViewContainer"] {
    direction: ltr !important;
}

[data-testid="stSidebar"] {
    direction: ltr !important;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1500px;
}

[data-testid="stMetric"] {
    background-color: #1E293B;
    border: 1px solid #334155;
    padding: 20px;
    border-radius: 14px;
}

[data-testid="stMetricValue"] {
    color: #38BDF8;
    font-size: 30px;
    font-weight: 700;
}

.hero {
    background: linear-gradient(
        120deg,
        #172554,
        #0F172A,
        #164E63
    );
    border: 1px solid #334155;
    padding: 32px;
    border-radius: 18px;
    margin-bottom: 25px;
}

.hero h1 {
    color: #F8FAFC;
    font-size: 42px;
    margin: 0;
}

.hero p {
    color: #CBD5E1;
    font-size: 17px;
    margin-top: 12px;
}

.section-title {
    color: #38BDF8;
    font-size: 23px;
    font-weight: 700;
    margin-top: 20px;
    margin-bottom: 15px;
}

.info-card {
    background: #1E293B;
    border: 1px solid #334155;
    border-radius: 14px;
    padding: 20px;
    min-height: 155px;
}

.info-card h3 {
    color: #38BDF8;
    font-size: 18px;
}

.info-card p {
    color: #CBD5E1;
    font-size: 14px;
}

.footer {
    text-align: center;
    color: #94A3B8;
    font-size: 13px;
    padding: 25px;
    margin-top: 30px;
    border-top: 1px solid #334155;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# VERİ YÜKLEME FONKSİYONLARI
# ==================================================

@st.cache_data
def load_json(path, modified_time):

    with open(path, encoding="utf-8") as file:
        return json.load(file)


@st.cache_data
def load_csv(path, modified_time):

    return pd.read_csv(path, low_memory=False)


@st.cache_data
def get_dataset_statistics(train_path, test_path,
                           train_modified, test_modified):

    train = pd.read_csv(
        train_path,
        usecols=["isFraud"]
    )

    test = pd.read_csv(
        test_path,
        usecols=["isFraud"]
    )

    target = pd.concat(
        [train["isFraud"], test["isFraud"]],
        ignore_index=True
    )

    return {
        "total": int(len(target)),
        "normal": int((target == 0).sum()),
        "fraud": int((target == 1).sum()),
        "fraud_rate": float(target.mean() * 100),
        "train_size": len(train),
        "test_size": len(test)
    }


def format_number(value):

    return f"{int(value):,}".replace(",", ".")


def format_percent(value):

    return f"%{value * 100:.2f}".replace(".", ",")


def show_image(path):

    if path.exists():
        st.image(str(path), width="stretch")
    else:
        st.warning(f"Grafik bulunamadı: {path.name}")


# ==================================================
# GEREKLİ DOSYALAR
# ==================================================

summary_path = EVALUATION_DIR / "evaluation_summary.json"
results_path = EVALUATION_DIR / "test_results.csv"

train_path = DATA_DIR / "train_data.csv"
test_path = DATA_DIR / "test_data.csv"

required_files = [
    summary_path,
    results_path,
    train_path,
    test_path
]

missing_files = [
    path for path in required_files
    if not path.exists()
]

if missing_files:

    st.error("Gerekli proje dosyaları bulunamadı.")

    for path in missing_files:
        st.write(str(path))

    st.stop()


summary = load_json(
    summary_path,
    summary_path.stat().st_mtime_ns
)

results = load_csv(
    results_path,
    results_path.stat().st_mtime_ns
)

statistics = get_dataset_statistics(
    train_path,
    test_path,
    train_path.stat().st_mtime_ns,
    test_path.stat().st_mtime_ns
)

selected_model = summary["selected_model"]
metrics = summary["selected_model_metrics"]


MODEL_NAMES = {
    "baseline": "Baseline",
    "logistic_regression": "Logistic Regression",
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost"
}

best_model_name = MODEL_NAMES.get(
    selected_model,
    selected_model
)


# ==================================================
# SIDEBAR
# ==================================================

with st.sidebar:

    st.title("🛡️ FraudGuard AI")

    st.caption(
        "Yapay Zekâ Destekli Dolandırıcılık "
        "Tespit Sistemi"
    )

    st.divider()

    st.markdown("### Proje Bilgileri")

    st.write("**Ders:** Veri Madenciliği")
    st.write("**Proje:** Final Projesi")
    st.write("**Veri Seti:** IEEE-CIS Fraud Detection")
    st.write("**Problem:** Sınıflandırma")

    st.divider()

    st.markdown("### Aktif Model")

    st.success(best_model_name)

    st.metric(
        "Average Precision",
        format_percent(metrics["PR_AUC_AP"])
    )

    st.metric(
        "ROC-AUC",
        format_percent(metrics["ROC_AUC"])
    )

    st.divider()

    st.caption("FraudGuard AI | v1.0.0")
    st.caption("İstanbul Topkapı Üniversitesi")


# ==================================================
# ANA SAYFA
# ==================================================

st.markdown("""
<div class="hero">
    <h1>🛡️ FraudGuard AI</h1>
    <p>
        Makine öğrenmesi tabanlı finansal işlem analizi
        ve akıllı dolandırıcılık tespit sistemi.
    </p>
</div>
""", unsafe_allow_html=True)


st.markdown(
    '<div class="section-title">Genel Bakış</div>',
    unsafe_allow_html=True
)

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Toplam İşlem",
    format_number(statistics["total"])
)

col2.metric(
    "Normal İşlem",
    format_number(statistics["normal"])
)

col3.metric(
    "Dolandırıcılık",
    format_number(statistics["fraud"])
)

col4.metric(
    "Dolandırıcılık Oranı",
    f"%{statistics['fraud_rate']:.2f}"
)


st.markdown(
    '<div class="section-title">'
    'Nihai Test Performansı'
    '</div>',
    unsafe_allow_html=True
)

st.caption(
    f"Seçilen model: {best_model_name} | "
    f"Test işlemleri: "
    f"{format_number(statistics['test_size'])}"
)

m1, m2, m3 = st.columns(3)

m1.metric(
    "Accuracy",
    format_percent(metrics["Accuracy"])
)

m2.metric(
    "Precision",
    format_percent(metrics["Precision"])
)

m3.metric(
    "Recall",
    format_percent(metrics["Recall"])
)

m4, m5, m6 = st.columns(3)

m4.metric(
    "F1-Score",
    format_percent(metrics["F1"])
)

m5.metric(
    "ROC-AUC",
    format_percent(metrics["ROC_AUC"])
)

m6.metric(
    "Average Precision",
    format_percent(metrics["PR_AUC_AP"])
)


# ==================================================
# MODEL KARŞILAŞTIRMASI
# ==================================================

st.divider()

st.markdown(
    '<div class="section-title">'
    'Model Performans Karşılaştırması'
    '</div>',
    unsafe_allow_html=True
)

comparison = results.copy()

comparison["Model"] = (
    comparison["Model"].map(MODEL_NAMES)
)

comparison = comparison.sort_values(
    "PR_AUC_AP",
    ascending=False
)

left, right = st.columns([1, 1])

with left:

    st.subheader("Average Precision")

    chart_data = comparison.set_index(
        "Model"
    )[["PR_AUC_AP"]]

    st.bar_chart(
        chart_data,
        color="#38BDF8",
        height=350
    )

with right:

    st.subheader("ROC-AUC")

    chart_data = comparison.set_index(
        "Model"
    )[["ROC_AUC"]]

    st.bar_chart(
        chart_data,
        color="#22C55E",
        height=350
    )


display_columns = [
    "Model",
    "Accuracy",
    "Precision",
    "Recall",
    "F1",
    "ROC_AUC",
    "PR_AUC_AP"
]

st.dataframe(
    comparison[display_columns].round(4),
    width="stretch",
    hide_index=True
)


# ==================================================
# DOLANDIRICILIK TESPİT SONUÇLARI
# ==================================================

st.divider()

st.markdown(
    '<div class="section-title">'
    'Dolandırıcılık Tespit Sonuçları'
    '</div>',
    unsafe_allow_html=True
)

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Doğru Tespit (TP)",
    format_number(metrics["TP"])
)

c2.metric(
    "Kaçırılan İşlem (FN)",
    format_number(metrics["FN"])
)

c3.metric(
    "Yanlış Alarm (FP)",
    format_number(metrics["FP"])
)

c4.metric(
    "Doğru Normal (TN)",
    format_number(metrics["TN"])
)


graph1, graph2 = st.columns(2)

with graph1:

    st.subheader("Karışıklık Matrisi")

    show_image(
        EVALUATION_DIR
        / f"{selected_model}_confusion_matrix.png"
    )

with graph2:

    st.subheader("Risk Skoru Dağılımı")

    show_image(
        EVALUATION_DIR / "risk_distribution.png"
    )


# ==================================================
# ROC VE PRECISION-RECALL
# ==================================================

st.divider()

curve1, curve2 = st.columns(2)

with curve1:

    st.subheader("ROC Eğrileri")

    show_image(
        EVALUATION_DIR / "roc_curves.png"
    )

with curve2:

    st.subheader("Precision-Recall Eğrileri")

    show_image(
        EVALUATION_DIR / "precision_recall_curves.png"
    )


# ==================================================
# PROJE MODÜLLERİ
# ==================================================

st.markdown(
    '<div class="section-title">'
    'Proje Modülleri'
    '</div>',
    unsafe_allow_html=True
)

modules = [
    (
        "📊 Veri Analizi",
        "Veri dağılımları, eksik değerler, "
        "aykırı değerler ve korelasyon analizi."
    ),
    (
        "🤖 Makine Öğrenmesi",
        "Beş modelin zaman sıralı çapraz "
        "doğrulama ile karşılaştırılması."
    ),
    (
        "🔍 İşlem Analizi",
        "Finansal işlemlerin risk skoruna "
        "göre değerlendirilmesi."
    ),
    (
        "📁 Toplu Analiz",
        "CSV dosyalarındaki işlemlerin "
        "toplu olarak analiz edilmesi."
    ),
    (
        "📈 Performans Raporları",
        "Model metrikleri ve sınıflandırma "
        "sonuçlarının raporlanması."
    ),
    (
        "🛡️ Risk Değerlendirmesi",
        "Şüpheli işlemlerin belirlenmesi "
        "ve karar eşiği analizi."
    )
]

for start in range(0, len(modules), 3):

    columns = st.columns(3)

    for column, module in zip(
        columns,
        modules[start:start + 3]
    ):

        title, description = module

        with column:

            st.markdown(
                f"""
                <div class="info-card">
                    <h3>{title}</h3>
                    <p>{description}</p>
                </div>
                """,
                unsafe_allow_html=True
            )


# ==================================================
# PROJE DURUMU
# ==================================================

st.divider()

st.subheader("Sistem Durumu")

if summary["success_criterion_met"]:

    st.success(
        "Seçilen model, Average Precision "
        "metriğinde temel modeli geçmiştir."
    )

else:

    st.warning(
        "Belirlenen başarı kriteri karşılanmamıştır."
    )

st.info(
    "Bu sistem akademik amaçlı geliştirilmiştir. "
    "Risk skorları kalibre edilmiş finansal "
    "olasılıklar değildir. Gerçek finansal "
    "kararlar için doğrudan kullanılmamalıdır."
)


# ==================================================
# FOOTER
# ==================================================

st.markdown("""
<div class="footer">
    <strong>FraudGuard AI</strong><br>
    İstanbul Topkapı Üniversitesi<br>
    Bilgisayar Mühendisliği |
    Veri Madenciliği Final Projesi<br>
    2026 - 2027
</div>
""", unsafe_allow_html=True)
