import sys
from pathlib import Path
from io import BytesIO

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import shap

# Proje dizini
BASE_DIR = Path(__file__).resolve().parents[1]

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from config import (
    FEATURES,
    TARGET_COLUMN,
    ID_COLUMN,
    RANDOM_STATE
)
from src.data_loader import development_data_path, load_development_data
from src.explainability import (
    SHAP_MODEL_PATH,
    SHAP_SAMPLE_SIZE,
    explain_transactions,
    summarize_importance,
    transformed_feature_names,
)

st.set_page_config(
    page_title="Model Açıklanabilirliği | FraudGuard AI",
    page_icon="🧠",
    layout="wide"
)

# Arayüz tasarımı
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(
            110deg, #172554, #111827, #164e63
        );
        padding: 35px;
        border-radius: 16px;
        margin-bottom: 24px;
        border: 1px solid #334155;
    }

    .main-header h1 {
        color: #f8fafc;
        font-size: 36px;
        margin-bottom: 15px;
    }

    .main-header p {
        color: #cbd5e1;
        font-size: 16px;
    }

    div[data-testid="stMetric"] {
        background-color: #1e293b;
        border: 1px solid #334155;
        padding: 20px;
        border-radius: 14px;
    }

    div[data-testid="stMetricValue"] {
        color: #38bdf8;
    }

    .stButton > button {
        border-radius: 9px;
    }

    .stDownloadButton > button {
        border-radius: 9px;
    }
</style>
""", unsafe_allow_html=True)


# Model yükleme
@st.cache_resource
def load_model(path, modified_time):
    return joblib.load(path)


# Geliştirme verisini yükleme
@st.cache_data
def load_sample_source(path, modified_time):
    return load_development_data(path, FEATURES + [TARGET_COLUMN])


# Grafik indirme
def show_plot(fig, filename, key):
    buffer = BytesIO()

    fig.savefig(
        buffer,
        format="png",
        dpi=200,
        bbox_inches="tight",
        facecolor="white"
    )

    st.pyplot(fig)

    st.download_button(
        label="📥 Grafiği İndir",
        data=buffer.getvalue(),
        file_name=filename,
        mime="image/png",
        key=key
    )

    plt.close(fig)


# Model ve veri kontrolü
try:
    model_version = SHAP_MODEL_PATH.stat().st_mtime_ns
    artifact = load_model(SHAP_MODEL_PATH, model_version)
    pipeline = artifact["pipeline"]
    data_path = development_data_path()
    data_version = data_path.stat().st_mtime_ns
    development = load_sample_source(data_path, data_version)
    if development.empty:
        raise ValueError("Geliştirme veri dosyası boş.")

    model_features = list(
        artifact["features"]
    )

    threshold = float(
        artifact["threshold"]
    )

    feature_names = transformed_feature_names(pipeline.named_steps["preprocessor"])

except Exception as error:
    st.error(
        f"Model veya veri yüklenemedi: {error}"
    )
    st.stop()


# SHAP hesaplama
@st.cache_data(show_spinner=False)
def calculate_shap(sample_size, model_version, data_path, data_version):

    sample = development.sample(
        n=min(sample_size, len(development)),
        random_state=RANDOM_STATE
    ).reset_index(drop=True)

    X = sample[model_features].copy()

    transformed_df, explanation = explain_transactions(pipeline, X)

    classes = np.asarray(pipeline.classes_)

    positive_index = int(
        np.where(classes == 1)[0][0]
    )

    scores = pipeline.predict_proba(
        X
    )[:, positive_index]

    predictions = (
        scores >= threshold
    ).astype(int)

    return (
        sample,
        transformed_df,
        explanation,
        scores,
        predictions
    )


# Sol menü
with st.sidebar:

    st.markdown("## 🛡️ FraudGuard AI")
    st.caption("Model Açıklanabilirliği")

    st.divider()

    st.success("Aktif Model: XGBoost")

    st.metric(
        "Karar Eşiği",
        f"{threshold:.4f}"
    )

    st.metric(
        "Orijinal Öznitelik Sayısı",
        len(model_features)
    )

    st.metric(
        "Dönüştürülmüş Öznitelik Sayısı",
        len(feature_names)
    )

    st.divider()

    sample_sizes = [100, 250, 500, 1000]
    sample_size = st.selectbox(
        "SHAP Örneklem Büyüklüğü",
        sample_sizes,
        index=sample_sizes.index(SHAP_SAMPLE_SIZE)
    )

    max_display = st.slider(
        "Gösterilecek Öznitelik Sayısı",
        min_value=5,
        max_value=min(30, len(feature_names)),
        value=15
    )

    st.divider()

    st.page_link(
        "app.py",
        label="Ana Sayfaya Dön",
        icon="🏠"
    )


# Sayfa başlığı
st.markdown("""
<div class="main-header">
    <h1>🧠 Model Açıklanabilirliği</h1>
    <p>
        SHAP yöntemi ile makine öğrenmesi
        modelinin kararlarını inceleyin ve
        dolandırıcılık risk skorunu etkileyen
        öznitelikleri keşfedin.
    </p>
</div>
""", unsafe_allow_html=True)

st.info(
    "Bu sayfada yalnızca geliştirme verisinden "
    "alınan örnekler kullanılmaktadır. "
    "Nihai test verisi açıklama analizine "
    "dahil edilmemektedir."
)

# Üst metrikler
col1, col2, col3, col4 = st.columns(4)

col1.metric("Aktif Model", "XGBoost")
col2.metric("Açıklama Yöntemi", "SHAP")
col3.metric("Öznitelik Sayısı", len(model_features))
col4.metric("Örneklem", sample_size)

st.divider()

# SHAP değerlerini hesapla
try:
    with st.spinner(
        "SHAP değerleri hesaplanıyor..."
    ):
        (
            sample,
            transformed_df,
            explanation,
            scores,
            predictions
        ) = calculate_shap(sample_size, model_version, data_path, data_version)

except Exception as error:
    st.error(
        f"SHAP hesaplama hatası: {error}"
    )
    st.stop()


# Global önem tablosu
importance = summarize_importance(explanation, feature_names)


# Sekmeler
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Öznitelik Önemi",
    "🐝 SHAP Beeswarm",
    "🔍 Tekil İşlem Açıklaması",
    "📋 SHAP Değerleri",
    "ℹ️ Yöntem Bilgileri"
])


# TAB 1 - Global Feature Importance
with tab1:

    st.subheader(
        "Global Öznitelik Önemi"
    )

    st.write(
        "Modelin tahminlerini genel olarak "
        "en fazla etkileyen öznitelikler."
    )

    c1, c2 = st.columns(2)

    c1.metric(
        "En Etkili Öznitelik",
        importance.iloc[0]["Öznitelik"]
    )

    c2.metric(
        "Ortalama Mutlak SHAP",
        f"{importance.iloc[0]['Ortalama Mutlak SHAP']:.4f}"
    )

    top = importance.head(
        max_display
    ).sort_values(
        "Ortalama Mutlak SHAP"
    )

    fig, ax = plt.subplots(
        figsize=(11, 7)
    )

    ax.barh(
        top["Öznitelik"],
        top["Ortalama Mutlak SHAP"],
        color="#0284c7"
    )

    ax.set_title(
        "Global SHAP Öznitelik Önemi"
    )

    ax.set_xlabel(
        "Ortalama |SHAP Değeri|"
    )

    ax.grid(
        axis="x",
        alpha=0.2
    )

    fig.tight_layout()

    show_plot(
        fig,
        "global_shap_importance.png",
        "global_plot"
    )

    st.dataframe(
        importance,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "📥 Öznitelik Önemlerini CSV İndir",
        importance.to_csv(
            index=False
        ).encode("utf-8-sig"),
        file_name="shap_feature_importance.csv",
        mime="text/csv"
    )

    st.info(
        "Ortalama mutlak SHAP değeri, "
        "özniteliğin model üzerindeki genel "
        "etki büyüklüğünü gösterir. Etkinin "
        "yönünü tek başına göstermez."
    )


# TAB 2 - Beeswarm
with tab2:

    st.subheader("SHAP Beeswarm Grafiği")

    st.write(
        "Öznitelik değerlerinin model "
        "çıktısını hangi yönde ve ne kadar "
        "etkilediğini gösterir."
    )

    plt.figure(figsize=(11, 8))

    shap.plots.beeswarm(
        explanation,
        max_display=max_display,
        show=False
    )

    fig = plt.gcf()

    show_plot(
        fig,
        "shap_beeswarm.png",
        "beeswarm_plot"
    )

    st.markdown("""
    **Grafik Nasıl Yorumlanır?**

    - Kırmızı noktalar: Yüksek öznitelik değerleri.
    - Mavi noktalar: Düşük öznitelik değerleri.
    - Pozitif SHAP: Dolandırıcılık yönünde etki.
    - Negatif SHAP: Normal işlem yönünde etki.
    - Sıfıra yakın değer: Düşük model etkisi.
    """)

    st.caption(
        "Kategorik öznitelikler One-Hot Encoding "
        "sonrasındaki değerleriyle gösterilir."
    )


# TAB 3 - Local explanation
with tab3:

    st.subheader("Tekil İşlem Açıklaması")

    st.write(
        "Bir işlem seçerek modelin kararına "
        "katkı sağlayan öznitelikleri inceleyin."
    )

    selection = st.radio(
        "İşlem Grubu",
        [
            "Tüm İşlemler",
            "Normal Tahminler",
            "Şüpheli Tahminler"
        ],
        horizontal=True
    )

    if selection == "Normal Tahminler":
        available = np.where(
            predictions == 0
        )[0]

    elif selection == "Şüpheli Tahminler":
        available = np.where(
            predictions == 1
        )[0]

    else:
        available = np.arange(len(sample))

    if len(available) == 0:

        st.warning(
            "Seçilen grupta işlem bulunamadı. "
            "Örneklem büyüklüğünü artırabilirsiniz."
        )

    else:

        transaction_labels = (
            sample[ID_COLUMN].map("ID: {}".format).tolist()
            if ID_COLUMN in sample
            else [f"Örnek {index + 1}" for index in range(len(sample))]
        )
        selected = st.selectbox(
            "İşlem Seçiniz",
            available.tolist(),
            format_func=lambda i: (
                f"{transaction_labels[i]} "
                f"| Risk: %{scores[i] * 100:.2f}"
            )
        )

        score = float(scores[selected])
        prediction = int(predictions[selected])

        actual = int(
            sample.iloc[selected][TARGET_COLUMN]
        )

        if prediction == 1:
            st.error("⚠️ Şüpheli İşlem")
        else:
            st.success("✓ Normal İşlem")

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Risk Skoru",
            f"%{score * 100:.2f}"
        )

        c2.metric(
            "Karar Eşiği",
            f"%{threshold * 100:.2f}"
        )

        c3.metric(
            "Model Tahmini",
            "Şüpheli" if prediction else "Normal"
        )

        c4.metric(
            "Gerçek Sınıf",
            "Dolandırıcılık" if actual else "Normal"
        )

        st.progress(
            float(np.clip(score, 0, 1))
        )

        st.divider()

        st.subheader("SHAP Waterfall Grafiği")

        plt.figure(figsize=(11, 8))

        shap.plots.waterfall(
            explanation[selected],
            max_display=max_display,
            show=False
        )

        fig = plt.gcf()

        show_plot(
            fig,
            "shap_waterfall.png",
            "waterfall_plot"
        )

        local = pd.DataFrame({
            "Öznitelik": feature_names,
            "Değer": transformed_df.iloc[
                selected
            ].to_numpy(),
            "SHAP Değeri": explanation.values[
                selected
            ]
        })

        positive = local[
            local["SHAP Değeri"] > 0
        ].sort_values(
            "SHAP Değeri",
            ascending=False
        )

        negative = local[
            local["SHAP Değeri"] < 0
        ].sort_values(
            "SHAP Değeri",
            ascending=True
        )

        c1, c2 = st.columns(2)

        with c1:
            st.markdown(
                "### 🔴 Risk Artıran Öznitelikler"
            )

            st.dataframe(
                positive.head(10),
                hide_index=True,
                use_container_width=True
            )

        with c2:
            st.markdown(
                "### 🟢 Risk Azaltan Öznitelikler"
            )

            st.dataframe(
                negative.head(10),
                hide_index=True,
                use_container_width=True
            )

        st.download_button(
            "📥 İşlem Açıklamasını CSV İndir",
            local.to_csv(
                index=False
            ).encode("utf-8-sig"),
            file_name="shap_islem_aciklamasi.csv",
            mime="text/csv"
        )

        with st.expander(
            "Orijinal İşlem Bilgileri"
        ):
            st.dataframe(
                sample.iloc[[selected]],
                use_container_width=True,
                hide_index=True
            )

        st.info(
            "Waterfall grafiğindeki SHAP değerleri "
            "olasılık yüzdesi değil, modelin ham "
            "çıktısına (log-odds) yapılan katkılardır."
        )


# TAB 4 - SHAP values
with tab4:

    st.subheader("SHAP Değerleri Tablosu")

    shap_df = pd.DataFrame(
        explanation.values,
        columns=feature_names
    )

    shap_df.insert(0, "Gerçek Sınıf", sample[TARGET_COLUMN].to_numpy())
    shap_df.insert(0, "Tahmin", predictions)
    shap_df.insert(0, "Risk Skoru", scores)
    if ID_COLUMN in sample:
        shap_df.insert(0, ID_COLUMN, sample[ID_COLUMN].to_numpy())

    st.dataframe(
        shap_df,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "📥 Tüm SHAP Değerlerini CSV İndir",
        shap_df.to_csv(
            index=False
        ).encode("utf-8-sig"),
        file_name="shap_values.csv",
        mime="text/csv"
    )


# TAB 5 - Method information
with tab5:

    st.subheader(
        "Açıklanabilir Yapay Zekâ (XAI)"
    )

    st.markdown("""
    ### SHAP Nedir?

    SHAP (SHapley Additive exPlanations),
    oyun teorisindeki Shapley değerlerine
    dayanan bir model açıklama yöntemidir.

    Her özniteliğin model çıktısına yaptığı
    katkıyı hesaplar.

    ### Kullanılan Yöntem

    - Model: XGBoost
    - Açıklama algoritması: TreeExplainer
    - Veri: IEEE-CIS geliştirme veri seti
    - Global açıklama: Ortalama mutlak SHAP
    - Yerel açıklama: Waterfall grafiği
    - Görselleştirme: Beeswarm grafiği

    ### Neden SHAP Kullanıldı?

    - Model kararlarının yorumlanabilmesi
    - Öznitelik etkilerinin belirlenmesi
    - Şüpheli işlemlerin incelenmesi
    - Model şeffaflığının artırılması

    ### Sınırlamalar

    - SHAP değerleri nedensellik kanıtlamaz.
    - Model tahminleri kesin sonuç değildir.
    - Global sonuçlar seçilen örnekleme bağlıdır.
    - Risk skorları kalibre edilmiş finansal
      olasılıklar değildir.
    """)

    st.latex(
        r"f(x)=\phi_0+\sum_{i=1}^{M}\phi_i"
    )

    st.caption(
        "Bu formülde f(x) modelin ham çıktısını, "
        "φ₀ temel değeri ve φᵢ öznitelik "
        "katkılarını ifade eder."
    )

    st.markdown(
        "[SHAP Resmî Dokümantasyonu]"
        "(https://shap.readthedocs.io/en/latest/)"
    )

st.divider()

st.caption(
    "FraudGuard AI | Model Açıklanabilirliği | "
    "Veri Madenciliği Final Projesi"
)
