
import json
from pathlib import Path

import pandas as pd
import streamlit as st


# ==================================================
# PROJE AYARLARI
# ==================================================

BASE_DIR = Path(__file__).resolve().parents[1]
EVALUATION_DIR = BASE_DIR / "results" / "evaluation"

st.set_page_config(
    page_title="Model Karşılaştırması | FraudGuard AI",
    page_icon="🤖",
    layout="wide"
)


# ==================================================
# ARAYÜZ TASARIMI
# ==================================================

st.markdown("""
<style>

html, body, .stApp {
    direction: ltr !important;
}

.block-container {
    padding-top: 2rem;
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
    font-weight: 700;
}

.hero {
    background: linear-gradient(
        120deg, #172554, #0F172A, #164E63
    );
    border: 1px solid #334155;
    padding: 30px;
    border-radius: 18px;
    margin-bottom: 25px;
}

.hero h1 {
    color: #F8FAFC;
    margin: 0;
}

.hero p {
    color: #CBD5E1;
    margin-top: 12px;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# MODEL SONUÇLARINI YÜKLE
# ==================================================

REQUIRED_COLUMNS = {
    "Model",
    "Accuracy",
    "Precision",
    "Recall",
    "F1",
    "ROC_AUC",
    "PR_AUC_AP"
}


@st.cache_data
def load_results(directory, file_versions):

    for path in sorted(directory.glob("*.csv")):

        try:

            df = pd.read_csv(path)

            if REQUIRED_COLUMNS.issubset(df.columns):

                return df, path.name

        except Exception:

            continue

    return None, None


file_versions = tuple(
    (p.name, p.stat().st_mtime_ns)
    for p in sorted(EVALUATION_DIR.glob("*.csv"))
)

df, source_file = load_results(
    EVALUATION_DIR,
    file_versions
)

if df is None:

    st.error(
        "Model değerlendirme sonuçları bulunamadı."
    )

    st.write(
        "results/evaluation klasörünü kontrol ediniz."
    )

    st.stop()


# ==================================================
# MODEL İSİMLERİ
# ==================================================

MODEL_NAMES = {
    "baseline": "Baseline",
    "logistic_regression": "Logistic Regression",
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost"
}

df["Model"] = df["Model"].apply(
    lambda name: MODEL_NAMES.get(
        str(name).lower(),
        name
    )
)

df = df.sort_values(
    "PR_AUC_AP",
    ascending=False
).reset_index(drop=True)

try:
    with (EVALUATION_DIR / "evaluation_summary.json").open(encoding="utf-8") as file:
        selected_model = json.load(file)["selected_model"]
    selected_name = MODEL_NAMES[selected_model]
except (OSError, ValueError, KeyError, TypeError) as error:
    st.error(f"Seçilen model bilgisi okunamadı: {error}")
    st.stop()

selected = df[df["Model"] == selected_name]

if selected.empty:

    st.error(f"{selected_name} sonuçları bulunamadı.")
    st.stop()

best = selected.iloc[0]

baseline = df[
    df["Model"] == "Baseline"
]

baseline_ap = (
    float(baseline.iloc[0]["PR_AUC_AP"])
    if not baseline.empty
    else None
)


# ==================================================
# SIDEBAR
# ==================================================

with st.sidebar:

    st.title("🛡️ FraudGuard AI")

    st.caption("Model Performans Analizi")

    st.divider()

    st.write("**Model Sayısı:**", len(df))

    st.write(f"**Seçilen Model:** {selected_name}")

    st.write(
        "**Model Seçim Metriği:** Average Precision"
    )

    st.divider()

    st.page_link(
        "app.py",
        label="Ana Sayfaya Dön",
        icon="🏠"
    )


# ==================================================
# SAYFA BAŞLIĞI
# ==================================================

st.markdown("""
<div class="hero">
    <h1>🤖 Model Karşılaştırması</h1>
    <p>
        Makine öğrenmesi algoritmalarının
        performans analizi, karşılaştırılması
        ve seçilen modelin değerlendirilmesi.
    </p>
</div>
""", unsafe_allow_html=True)


st.info(
    "Model seçimi geliştirme verisindeki zaman "
    "sıralı çapraz doğrulama sonuçlarına göre "
    "yapılmıştır. Bu sayfada bağımsız nihai "
    "test sonuçları gösterilmektedir."
)


# ==================================================
# PERFORMANS KARTLARI
# ==================================================

def percent(value):

    return f"%{value * 100:.2f}".replace(".", ",")


c1, c2, c3 = st.columns(3)

c1.metric(
    "Seçilen Model",
    selected_name
)

c2.metric(
    "Average Precision",
    percent(best["PR_AUC_AP"])
)

c3.metric(
    "ROC-AUC",
    percent(best["ROC_AUC"])
)

c4, c5, c6 = st.columns(3)

c4.metric(
    "Precision",
    percent(best["Precision"])
)

c5.metric(
    "Recall",
    percent(best["Recall"])
)

c6.metric(
    "F1 Skoru",
    percent(best["F1"])
)


# ==================================================
# GRAFİK FONKSİYONU
# ==================================================

def show_graph(filename, title):

    st.subheader(title)

    path = EVALUATION_DIR / filename

    if path.exists():

        st.image(
            str(path),
            width="stretch"
        )

        st.download_button(
            "Grafiği İndir",
            data=path.read_bytes(),
            file_name=filename,
            mime="image/png",
            key=filename
        )

    else:

        st.warning(
            f"Grafik bulunamadı: {filename}"
        )


# ==================================================
# ANALİZ SEKMELERİ
# ==================================================

st.divider()

tabs = st.tabs([
    "Model Performansı",
    "ROC ve PR Eğrileri",
    "Karışıklık Matrisi",
    "Model Bilgileri",
    "Metrik Açıklamaları"
])


# ==================================================
# 1. MODEL PERFORMANSI
# ==================================================

with tabs[0]:

    st.subheader(
        "Nihai Test Sonuçları"
    )

    st.dataframe(
        df.round(4),
        hide_index=True,
        width="stretch"
    )

    metric_names = {
        "Average Precision": "PR_AUC_AP",
        "ROC-AUC": "ROC_AUC",
        "Accuracy": "Accuracy",
        "Precision": "Precision",
        "Recall": "Recall",
        "F1 Skoru": "F1"
    }

    metric_label = st.selectbox(
        "Karşılaştırılacak metrik",
        list(metric_names.keys())
    )

    metric = metric_names[metric_label]

    chart_data = df[
        ["Model", metric]
    ].set_index("Model")

    st.bar_chart(
        chart_data,
        color="#38BDF8"
    )

    show_graph(
        "model_comparison.png",
        "Genel Model Karşılaştırması"
    )

    if baseline_ap is not None and baseline_ap > 0:

        improvement = (
            best["PR_AUC_AP"] / baseline_ap
        )

        st.success(
            f"{selected_name} modelinin Average Precision "
            f"değeri temel modelin "
            f"{improvement:.2f} katıdır."
        )

    st.download_button(
        "Model Sonuçlarını CSV Olarak İndir",
        data=df.to_csv(
            index=False
        ).encode("utf-8-sig"),
        file_name="model_karsilastirmasi.csv",
        mime="text/csv"
    )

    st.caption(
        f"Sonuç dosyası: {source_file}"
    )


# ==================================================
# 2. ROC VE PR EĞRİLERİ
# ==================================================

with tabs[1]:

    left, right = st.columns(2)

    with left:

        show_graph(
            "roc_curves.png",
            "ROC Eğrileri"
        )

        st.info(
            "ROC-AUC, modelin pozitif ve negatif "
            "sınıfları ayırt etme performansını "
            "farklı karar eşiklerinde değerlendirir."
        )

    with right:

        show_graph(
            "precision_recall_curves.png",
            "Precision-Recall Eğrileri"
        )

        st.info(
            "Precision-Recall eğrileri özellikle "
            "dengesiz veri setlerinde pozitif "
            "sınıfın değerlendirilmesi için önemlidir."
        )


# ==================================================
# 3. KARIŞIKLIK MATRİSİ
# ==================================================

with tabs[2]:

    left, right = st.columns(2)

    with left:

        show_graph(
            f"{selected_model}_confusion_matrix.png",
            f"{selected_name} Karışıklık Matrisi"
        )

    with right:

        show_graph(
            "risk_distribution.png",
            "Risk Skoru Dağılımı"
        )

    st.markdown("""
    ### Karışıklık Matrisi Açıklaması

    - **TP:** Doğru tespit edilen dolandırıcılık.
    - **TN:** Doğru tespit edilen normal işlem.
    - **FP:** Yanlış dolandırıcılık alarmı.
    - **FN:** Tespit edilemeyen dolandırıcılık.
    """)

    st.warning(
        "Finansal dolandırıcılık tespitinde "
        "kaçırılan işlemler ve yanlış alarmlar "
        "birlikte değerlendirilmelidir."
    )


# ==================================================
# 4. MODEL BİLGİLERİ
# ==================================================

with tabs[3]:

    models = {
        "Baseline": (
            "Karşılaştırma için kullanılan "
            "temel referans modelidir."
        ),

        "Logistic Regression": (
            "Doğrusal sınıflandırma algoritmasıdır. "
            "Yorumlanabilir ve hesaplama maliyeti düşüktür."
        ),

        "Decision Tree": (
            "Karar kuralları oluşturarak "
            "sınıflandırma yapan ağaç tabanlı modeldir."
        ),

        "Random Forest": (
            "Birden fazla karar ağacının "
            "tahminlerini birleştiren topluluk modelidir."
        ),

        "XGBoost": (
            "Ağaç tabanlı gradient boosting "
            "algoritmasıdır. Modellerin hatalarını "
            "ardışık olarak azaltmayı hedefler."
        )
    }

    for name, description in models.items():

        with st.expander(name):

            st.write(description)

            result = df[df["Model"] == name]

            if not result.empty:

                st.dataframe(
                    result.round(4),
                    hide_index=True,
                    width="stretch"
                )

    st.success(
        f"{selected_name}, geliştirme aşamasındaki "
        "Average Precision sonuçlarına göre "
        "nihai model olarak seçilmiştir."
    )


# ==================================================
# 5. METRİK AÇIKLAMALARI
# ==================================================

with tabs[4]:

    metrics = [
        (
            "Accuracy",
            "Doğru tahminlerin tüm işlemlere oranı.",
            "Accuracy = (TP + TN) / (TP + TN + FP + FN)"
        ),
        (
            "Precision",
            "Dolandırıcılık olarak tahmin edilen "
            "işlemlerin ne kadarının gerçekten "
            "dolandırıcılık olduğunu gösterir.",
            "Precision = TP / (TP + FP)"
        ),
        (
            "Recall",
            "Gerçek dolandırıcılık işlemlerinin "
            "ne kadarının tespit edildiğini gösterir.",
            "Recall = TP / (TP + FN)"
        ),
        (
            "F1 Skoru",
            "Precision ve Recall değerlerinin "
            "harmonik ortalamasıdır.",
            "F1 = 2 × Precision × Recall / "
            "(Precision + Recall)"
        ),
        (
            "ROC-AUC",
            "Modelin sınıfları ayırt etme "
            "performansını ölçer.",
            "Değer aralığı: 0–1"
        ),
        (
            "Average Precision",
            "Farklı karar eşiklerinde Precision "
            "değerlerini Recall artışlarına göre "
            "ağırlıklandırarak özetler.",
            "AP = Σ (Recall_n - Recall_n-1) × Precision_n"
        )
    ]

    for name, description, formula in metrics:

        with st.expander(name):

            st.write(description)

            st.code(formula, language="text")

    st.warning(
        "Dengesiz veri setlerinde yüksek Accuracy "
        "tek başına başarılı dolandırıcılık tespiti "
        "anlamına gelmez."
    )


# ==================================================
# FOOTER
# ==================================================

st.divider()

st.caption(
    "FraudGuard AI | Model Karşılaştırması | "
    "Veri Madenciliği Final Projesi"
)
