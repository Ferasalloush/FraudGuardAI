
from pathlib import Path

import pandas as pd
import streamlit as st


# ==================================================
# PROJE AYARLARI
# ==================================================

BASE_DIR = Path(__file__).resolve().parents[1]

EDA_DIR = BASE_DIR / "results" / "eda"

TRAIN_PATH = (
    BASE_DIR / "data" / "processed" / "train_data.csv"
)

st.set_page_config(
    page_title="Veri Analizi | FraudGuard AI",
    page_icon="📊",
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

[data-testid="stSidebar"] {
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
# VERİ YÜKLEME
# ==================================================

@st.cache_data
def load_data(path, modified_time):

    return pd.read_csv(
        path,
        low_memory=False
    )


if not TRAIN_PATH.exists():

    st.error("Geliştirme veri dosyası bulunamadı.")
    st.stop()


df = load_data(
    TRAIN_PATH,
    TRAIN_PATH.stat().st_mtime_ns
)


# ==================================================
# GRAFİK GÖSTERME
# ==================================================

def show_graph(filename, title, description):

    st.subheader(title)

    path = EDA_DIR / filename

    if path.exists():

        st.image(
            str(path),
            width="stretch"
        )

        st.download_button(
            label="Grafiği İndir",
            data=path.read_bytes(),
            file_name=filename,
            mime="image/png",
            key=filename
        )

    else:

        st.warning(
            f"Grafik bulunamadı: {filename}"
        )

    st.info(description)


# ==================================================
# SIDEBAR
# ==================================================

with st.sidebar:

    st.title("🛡️ FraudGuard AI")

    st.caption(
        "Keşifsel Veri Analizi"
    )

    st.divider()

    st.write("**Veri Seti:** IEEE-CIS")
    st.write("**Analiz Türü:** EDA")
    st.write("**Hedef Değişken:** isFraud")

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
    <h1>📊 Keşifsel Veri Analizi</h1>
    <p>
        Finansal işlemlerin istatistiksel özellikleri,
        sınıf dağılımları, eksik değerleri ve
        dolandırıcılık örüntülerinin incelenmesi.
    </p>
</div>
""", unsafe_allow_html=True)


st.info(
    "Bu sayfada geliştirme verisi kullanılmaktadır. "
    "Nihai test verisi model geliştirme analizlerine "
    "dahil edilmemiştir."
)


# ==================================================
# GENEL İSTATİSTİKLER
# ==================================================

total = len(df)

normal = int(
    (df["isFraud"] == 0).sum()
)

fraud = int(
    (df["isFraud"] == 1).sum()
)

fraud_rate = fraud / total * 100


def format_number(value):

    return f"{int(value):,}".replace(",", ".")


c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Geliştirme Verisi",
    format_number(total)
)

c2.metric(
    "Normal İşlem",
    format_number(normal)
)

c3.metric(
    "Dolandırıcılık",
    format_number(fraud)
)

c4.metric(
    "Dolandırıcılık Oranı",
    f"%{fraud_rate:.2f}".replace(".", ",")
)


# ==================================================
# ANALİZ SEKMELERİ
# ==================================================

st.divider()

tabs = st.tabs([
    "Sınıf Dağılımı",
    "Eksik Değerler",
    "İşlem Tutarları",
    "Korelasyon",
    "Kategori Analizi",
    "İstatistikler",
    "Veri Önizleme"
])


# ==================================================
# 1. SINIF DAĞILIMI
# ==================================================

with tabs[0]:

    show_graph(
        "01_class_distribution.png",
        "Sınıf Dağılımı",
        "Veri setinde normal işlemler çoğunluktadır. "
        "Bu nedenle yalnızca Accuracy metriği "
        "model başarısını değerlendirmek için "
        "yeterli değildir."
    )

    class_table = pd.DataFrame({
        "Sınıf": [
            "Normal",
            "Dolandırıcılık"
        ],
        "İşlem Sayısı": [
            normal,
            fraud
        ],
        "Oran (%)": [
            normal / total * 100,
            fraud_rate
        ]
    })

    st.dataframe(
        class_table.round(2),
        hide_index=True,
        width="stretch"
    )

    st.warning(
        "Dengesiz veri problemi nedeniyle model "
        "seçiminde Average Precision metriği "
        "öncelikli olarak kullanılmıştır."
    )


# ==================================================
# 2. EKSİK DEĞERLER
# ==================================================

with tabs[1]:

    show_graph(
        "02_missing_values.png",
        "Eksik Değer Analizi",
        "Eksik değerlerin dağılımı, veri ön işleme "
        "stratejilerinin belirlenmesine yardımcı olur."
    )

    missing = pd.DataFrame({
        "Öznitelik": df.columns,
        "Eksik Değer": df.isna().sum().values,
        "Eksik Oranı (%)": (
            df.isna().mean().values * 100
        )
    })

    missing = missing.sort_values(
        "Eksik Oranı (%)",
        ascending=False
    )

    st.dataframe(
        missing.round(2),
        hide_index=True,
        width="stretch"
    )

    st.download_button(
        "Eksik Değer Raporunu İndir",
        data=missing.to_csv(
            index=False
        ).encode("utf-8-sig"),
        file_name="eksik_deger_analizi.csv",
        mime="text/csv"
    )


# ==================================================
# 3. İŞLEM TUTARLARI
# ==================================================

with tabs[2]:

    left, right = st.columns(2)

    with left:

        show_graph(
            "03_transaction_amount.png",
            "İşlem Tutarı Dağılımı",
            "Histogram, finansal işlem tutarlarının "
            "dağılımını ve yoğunluğunu gösterir."
        )

    with right:

        show_graph(
            "04_transaction_boxplot.png",
            "Kutu Grafiği",
            "Boxplot, medyanı, çeyrekleri ve "
            "potansiyel aykırı değerleri gösterir."
        )

    if "TransactionAmt" in df.columns:

        amounts = df["TransactionAmt"]

        a1, a2, a3, a4 = st.columns(4)

        a1.metric(
            "Ortalama",
            f"{amounts.mean():.2f}"
        )

        a2.metric(
            "Medyan",
            f"{amounts.median():.2f}"
        )

        a3.metric(
            "Minimum",
            f"{amounts.min():.2f}"
        )

        a4.metric(
            "Maksimum",
            f"{amounts.max():.2f}"
        )

    st.caption(
        "Aykırı değerler her zaman hatalı veri "
        "veya dolandırıcılık anlamına gelmez."
    )


# ==================================================
# 4. KORELASYON ANALİZİ
# ==================================================

with tabs[3]:

    show_graph(
        "05_correlation_heatmap.png",
        "Korelasyon Isı Haritası",
        "Sayısal değişkenler arasındaki doğrusal "
        "ilişkilerin yönünü ve gücünü gösterir."
    )

    st.warning(
        "Korelasyon nedensellik anlamına gelmez."
    )


# ==================================================
# 5. KATEGORİ ANALİZİ
# ==================================================

with tabs[4]:

    category = st.selectbox(
        "İncelenecek kategorik değişken",
        ["ProductCD", "card4", "card6"]
    )

    show_graph(
        f"06_{category}_fraud_rate.png",
        f"{category} - Dolandırıcılık Oranı",
        "Kategorilere göre dolandırıcılık oranlarının "
        "karşılaştırılması risk örüntülerinin "
        "incelenmesine yardımcı olur."
    )

    if category in df.columns:

        category_stats = (
            df.groupby(
                category,
                dropna=False
            )["isFraud"]
            .agg(["count", "sum", "mean"])
            .reset_index()
        )

        category_stats.columns = [
            "Kategori",
            "Toplam İşlem",
            "Dolandırıcılık",
            "Dolandırıcılık Oranı"
        ]

        category_stats[
            "Dolandırıcılık Oranı"
        ] *= 100

        category_stats = (
            category_stats.sort_values(
                "Dolandırıcılık Oranı",
                ascending=False
            )
        )

        st.dataframe(
            category_stats.round(2),
            hide_index=True,
            width="stretch"
        )

        st.caption(
            "Dolandırıcılık oranları yüzde olarak "
            "gösterilmektedir. Küçük örneklemli "
            "kategoriler dikkatle yorumlanmalıdır."
        )


# ==================================================
# 6. TANIMLAYICI İSTATİSTİKLER
# ==================================================

with tabs[5]:

    st.subheader(
        "Tanımlayıcı İstatistikler"
    )

    numeric_data = df.select_dtypes(
        include="number"
    )

    statistics = (
        numeric_data.describe()
        .transpose()
        .round(4)
    )

    st.dataframe(
        statistics,
        width="stretch"
    )

    st.download_button(
        "İstatistik Raporunu İndir",
        data=statistics.to_csv().encode(
            "utf-8-sig"
        ),
        file_name="tanimlayici_istatistikler.csv",
        mime="text/csv"
    )


# ==================================================
# 7. VERİ ÖNİZLEME
# ==================================================

with tabs[6]:

    st.subheader(
        "Etkileşimli Veri Önizleme"
    )

    filter_type = st.selectbox(
        "İşlem Türü",
        [
            "Tüm İşlemler",
            "Normal İşlemler",
            "Dolandırıcılık İşlemleri"
        ]
    )

    row_count = st.slider(
        "Gösterilecek satır sayısı",
        min_value=10,
        max_value=1000,
        value=100,
        step=10
    )

    if filter_type == "Normal İşlemler":

        filtered = df[df["isFraud"] == 0]

    elif filter_type == "Dolandırıcılık İşlemleri":

        filtered = df[df["isFraud"] == 1]

    else:

        filtered = df

    selected_columns = st.multiselect(
        "Gösterilecek sütunlar",
        options=df.columns.tolist(),
        default=df.columns.tolist()[:10]
    )

    st.metric(
        "Filtrelenen İşlem Sayısı",
        format_number(len(filtered))
    )

    if selected_columns:

        preview = filtered[
            selected_columns
        ].head(row_count)

        st.dataframe(
            preview,
            hide_index=True,
            width="stretch"
        )

        st.download_button(
            "Görüntülenen Verileri İndir",
            data=preview.to_csv(
                index=False
            ).encode("utf-8-sig"),
            file_name="veri_onizleme.csv",
            mime="text/csv"
        )

    else:

        st.warning(
            "En az bir sütun seçiniz."
        )


# ==================================================
# FOOTER
# ==================================================

st.divider()

st.caption(
    "FraudGuard AI | Keşifsel Veri Analizi | "
    "Veri Madenciliği Final Projesi"
)
