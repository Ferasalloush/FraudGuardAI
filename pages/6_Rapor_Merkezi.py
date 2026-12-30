import io
from pathlib import Path
from datetime import datetime
from xml.sax.saxutils import escape

import streamlit as st
import pandas as pd

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Image,
    PageBreak,
    KeepTogether,
)

from src.explainability import (
    SHAP_DATA_PATH,
    SHAP_IMPORTANCE_FILENAME,
    SHAP_MODEL_PATH,
    calculate_development_importance,
)

# =========================================================
# SAYFA AYARLARI
# =========================================================

st.set_page_config(
    page_title="Rapor Merkezi | FraudGuard AI",
    page_icon="📑",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parents[1]

RESULTS_DIR = BASE_DIR / "results"
EDA_DIR = RESULTS_DIR / "eda"
EVALUATION_DIR = RESULTS_DIR / "evaluation"
TRAINING_DIR = RESULTS_DIR / "training"
REPORTS_DIR = BASE_DIR / "reports"
MODELS_DIR = BASE_DIR / "models"

REPORTS_DIR.mkdir(parents=True, exist_ok=True)

TEST_RESULTS = EVALUATION_DIR / "test_results.csv"
TRAINING_RESULTS = TRAINING_DIR / "model_comparison.csv"

# =========================================================
# ARAYÜZ TASARIMI
# =========================================================

st.markdown("""
<style>

html, body, .stApp {
    direction: ltr !important;
}

.report-header {
    padding: 42px;
    border-radius: 18px;
    background: linear-gradient(
        110deg,
        #172554,
        #111827,
        #164e63
    );
    border: 1px solid #334155;
    margin-bottom: 24px;
}

.report-header h1 {
    color: #ffffff;
    font-size: 34px;
    margin-bottom: 12px;
}

.report-header p {
    color: #cbd5e1;
    font-size: 16px;
}

[data-testid="stMetric"] {
    background: #1e293b;
    border: 1px solid #334155;
    border-radius: 14px;
    padding: 20px;
}

[data-testid="stMetricValue"] {
    color: #38bdf8;
}

.stDownloadButton > button {
    width: 100%;
    border-radius: 8px;
}

.stButton > button {
    width: 100%;
    border-radius: 8px;
}

</style>
""", unsafe_allow_html=True)

# =========================================================
# YARDIMCI FONKSİYONLAR
# =========================================================

def read_csv_file(path):
    if not path.exists():
        return pd.DataFrame()

    try:
        return pd.read_csv(
            path,
            encoding="utf-8-sig"
        )
    except Exception as error:
        st.warning(
            f"{path.name} okunamadı: {error}"
        )
        return pd.DataFrame()


@st.cache_data(show_spinner=False)
def load_shap_importance(model_path, data_path, model_version, data_version):
    return calculate_development_importance(model_path, data_path)


def download_file(path, label, key):
    if path.exists():
        mime = (
            "text/csv"
            if path.suffix.lower() == ".csv"
            else "image/png"
            if path.suffix.lower() == ".png"
            else "text/plain"
        )

        st.download_button(
            label=label,
            data=path.read_bytes(),
            file_name=path.name,
            mime=mime,
            key=key,
            use_container_width=True
        )
    else:
        st.warning(
            f"Dosya bulunamadı: {path.name}"
        )


def show_graph(path, title):
    if path.exists():
        st.subheader(title)

        st.image(
            str(path),
            use_container_width=True
        )

        download_file(
            path,
            "📥 Grafiği İndir",
            f"graph_{path.stem}"
        )


def format_value(value):
    if pd.isna(value):
        return "-"

    if isinstance(value, float):
        return f"{value:.4f}"

    return str(value)


# =========================================================
# TÜRKÇE PDF YAZI TİPİ
# =========================================================

def register_fonts():
    regular_font = Path(
        "C:/Windows/Fonts/arial.ttf"
    )

    bold_font = Path(
        "C:/Windows/Fonts/arialbd.ttf"
    )

    if not regular_font.exists():
        raise FileNotFoundError(
            "Arial yazı tipi bulunamadı."
        )

    pdfmetrics.registerFont(
        TTFont(
            "FraudArial",
            str(regular_font)
        )
    )

    if bold_font.exists():
        pdfmetrics.registerFont(
            TTFont(
                "FraudArialBold",
                str(bold_font)
            )
        )
    else:
        pdfmetrics.registerFont(
            TTFont(
                "FraudArialBold",
                str(regular_font)
            )
        )


# =========================================================
# PDF RAPOR OLUŞTURMA
# =========================================================

def create_pdf(
    report_type,
    students,
    include_graphs,
    shap_df,
):
    register_fonts()

    buffer = io.BytesIO()

    page_width, page_height = landscape(A4)

    document = SimpleDocTemplate(
        buffer,
        pagesize=landscape(A4),
        rightMargin=36,
        leftMargin=36,
        topMargin=40,
        bottomMargin=40,
        title=f"FraudGuard AI - {report_type}",
        author="; ".join(name for name, number in students)
    )

    styles = getSampleStyleSheet()

    styles.add(
        ParagraphStyle(
            name="FraudTitle",
            fontName="FraudArialBold",
            fontSize=30,
            leading=38,
            textColor=colors.HexColor("#0f172a"),
            alignment=1,
            spaceAfter=20
        )
    )

    styles.add(
        ParagraphStyle(
            name="FraudHeading",
            fontName="FraudArialBold",
            fontSize=17,
            leading=23,
            textColor=colors.HexColor("#0369a1"),
            keepWithNext=True,
            spaceBefore=15,
            spaceAfter=12
        )
    )

    styles.add(
        ParagraphStyle(
            name="FraudBody",
            fontName="FraudArial",
            fontSize=10,
            leading=16,
            spaceAfter=8
        )
    )

    styles.add(
        ParagraphStyle(
            name="FraudCell",
            fontName="FraudArial",
            fontSize=8,
            leading=11,
            wordWrap="CJK"
        )
    )

    styles.add(
        ParagraphStyle(
            name="FraudCellHeader",
            fontName="FraudArialBold",
            fontSize=8,
            leading=11,
            textColor=colors.white,
            wordWrap="CJK"
        )
    )

    story = []

    content_width = page_width - 84

    def add_text(text):
        story.append(
            Paragraph(
                escape(str(text)),
                styles["FraudBody"]
            )
        )

    def add_heading(text):
        story.append(
            Paragraph(
                escape(str(text)),
                styles["FraudHeading"]
            )
        )

    def add_table(df, max_rows=30):
        if df.empty:
            add_text("Tablo verisi bulunamadı.")
            return

        df = df.head(max_rows)

        # Geniş tabloları sütun gruplarına ayır.
        for start in range(0, len(df.columns), 8):

            part = df.iloc[:, start:start + 8]

            if len(df.columns) > 8:
                add_text(
                    f"Sütunlar: {start + 1} - "
                    f"{start + len(part.columns)}"
                )

            table_data = [[
                Paragraph(
                    escape(str(column)),
                    styles["FraudCellHeader"]
                )
                for column in part.columns
            ]]

            for row in part.itertuples(
                index=False,
                name=None
            ):
                table_data.append([
                    Paragraph(
                        escape(format_value(value)),
                        styles["FraudCell"]
                    )
                    for value in row
                ])

            table = Table(
                table_data,
                colWidths=[
                    content_width / len(part.columns)
                ] * len(part.columns),
                repeatRows=1
            )

            table.setStyle(
                TableStyle([
                    (
                        "BACKGROUND",
                        (0, 0), (-1, 0),
                        colors.HexColor("#0f172a")
                    ),
                    (
                        "ROWBACKGROUNDS",
                        (0, 1), (-1, -1),
                        [
                            colors.white,
                            colors.HexColor("#f1f5f9")
                        ]
                    ),
                    (
                        "GRID",
                        (0, 0), (-1, -1),
                        0.4,
                        colors.HexColor("#cbd5e1")
                    ),
                    (
                        "VALIGN",
                        (0, 0), (-1, -1),
                        "TOP"
                    ),
                    (
                        "TOPPADDING",
                        (0, 0), (-1, -1),
                        7
                    ),
                    (
                        "BOTTOMPADDING",
                        (0, 0), (-1, -1),
                        7
                    )
                ])
            )

            story.append(table)
            story.append(Spacer(1, 16))

    def add_graph(path, title):
        if not include_graphs:
            return

        if not path.exists():
            add_text(
                f"Grafik bulunamadı: {path.name}"
            )
            return


        reader = ImageReader(str(path))
        width, height = reader.getSize()

        scale = min(
            content_width / width,
            330 / height
        )

        story.append(KeepTogether([
            Paragraph(escape(title), styles["FraudHeading"]),
            Image(str(path), width=width * scale, height=height * scale),
            Spacer(1, 10),
        ]))


    # -----------------------------------------------------
    # KAPAK
    # -----------------------------------------------------

    story.append(Spacer(1, 35))

    story.append(
        Paragraph(
            "FraudGuard AI",
            styles["FraudTitle"]
        )
    )

    story.append(
        Paragraph(
            escape(report_type),
            styles["FraudTitle"]
        )
    )

    add_text(
        "İstanbul Topkapı Üniversitesi"
    )

    add_text(
        "Bilgisayar Mühendisliği"
    )

    add_text(
        "FET445 - Veri Madenciliği Final Projesi"
    )

    add_heading("Hazırlayan Öğrenciler")
    for name, number in students:
        add_text(f"{name} - {number}")
    add_text("2026 - 2027 Akademik Yılı")

    add_text(
        "Rapor Tarihi: "
        + datetime.now().strftime("%d.%m.%Y %H:%M")
    )

    story.append(PageBreak())

    # -----------------------------------------------------
    # PROJE BİLGİLERİ
    # -----------------------------------------------------

    add_heading("1. Proje Bilgileri")

    add_text(
        "FraudGuard AI, finansal işlemlerde "
        "dolandırıcılık riskini değerlendirmek "
        "amacıyla geliştirilmiş makine öğrenmesi "
        "tabanlı bir karar destek sistemidir."
    )

    add_text(
        "Veri seti: IEEE-CIS Fraud Detection."
    )

    add_text(
        "Sistem; veri analizi, model karşılaştırması, "
        "tekil işlem analizi, toplu işlem analizi "
        "ve açıklanabilir yapay zekâ modüllerini "
        "içermektedir."
    )

    add_text(
        "Kullanılan modeller: Baseline, "
        "Logistic Regression, Decision Tree, "
        "Random Forest ve XGBoost."
    )

    add_text(
        "Model seçim metriği: Average Precision."
    )

    # -----------------------------------------------------
    # VERİ ANALİZİ
    # -----------------------------------------------------

    if report_type in [
        "Genel Proje Raporu",
        "Veri Analizi Raporu"
    ]:
        add_heading("2. Keşifsel Veri Analizi")

        add_text(
            "Veri analizi kapsamında sınıf dağılımı, "
            "eksik değerler, işlem tutarları, "
            "aykırı değerler ve öznitelikler "
            "arasındaki ilişkiler incelenmiştir."
        )

        eda_graphs = [
            (
                "01_class_distribution.png",
                "Sınıf Dağılımı"
            ),
            (
                "02_missing_values.png",
                "Eksik Değer Analizi"
            ),
            (
                "03_transaction_amount.png",
                "İşlem Tutarı Dağılımı"
            ),
            (
                "04_transaction_boxplot.png",
                "İşlem Tutarı Kutu Grafiği"
            ),
            (
                "05_correlation_heatmap.png",
                "Korelasyon Matrisi"
            ),
            (
                "06_card4_fraud_rate.png",
                "Kart Markasına Göre Dolandırıcılık"
            ),
            (
                "06_card6_fraud_rate.png",
                "Kart Türüne Göre Dolandırıcılık"
            ),
            (
                "06_ProductCD_fraud_rate.png",
                "Ürün Koduna Göre Dolandırıcılık"
            )
        ]

        for filename, title in eda_graphs:
            add_graph(
                EDA_DIR / filename,
                title
            )

    # -----------------------------------------------------
    # MODEL PERFORMANSI
    # -----------------------------------------------------

    if report_type in [
        "Genel Proje Raporu",
        "Model Performans Raporu"
    ]:

        add_heading("3. Model Performans Analizi")

        add_text(
            "Modeller Accuracy, Precision, Recall, "
            "F1, ROC-AUC ve Average Precision "
            "metrikleri kullanılarak değerlendirilmiştir."
        )

        add_text(
            "Dengesiz sınıf dağılımı nedeniyle "
            "Accuracy tek başına yeterli bir "
            "başarı ölçütü değildir."
        )

        add_text("Precision, dolandırıcılık olarak işaretlenen işlemlerin ne kadarının gerçekten dolandırıcılık olduğunu; Recall ise gerçek dolandırıcılıkların ne kadarının tespit edildiğini gösterir. F1 bu iki metriğin harmonik ortalamasıdır. Average Precision, farklı karar eşiklerindeki precision-recall performansını özetler.")

        add_heading("Nihai Test Sonuçları")

        add_table(
            read_csv_file(TEST_RESULTS)
        )

        evaluation_graphs = [
            (
                "model_comparison.png",
                "Model Performans Karşılaştırması"
            ),
            (
                "roc_curves.png",
                "ROC Eğrileri"
            ),
            (
                "precision_recall_curves.png",
                "Precision-Recall Eğrileri"
            ),
            (
                "xgboost_confusion_matrix.png",
                "XGBoost Confusion Matrix"
            ),
            (
                "risk_distribution.png",
                "Risk Skoru Dağılımı"
            )
        ]

        for filename, title in evaluation_graphs:
            add_graph(
                EVALUATION_DIR / filename,
                title
            )

    # -----------------------------------------------------
    # SHAP ANALİZİ
    # -----------------------------------------------------

    if report_type in [
        "Genel Proje Raporu",
        "SHAP Analiz Raporu"
    ]:

        add_heading(
            "4. Açıklanabilir Yapay Zekâ (XAI)"
        )

        add_text(
            "XGBoost modelinin kararlarını "
            "açıklamak için SHAP yöntemi "
            "kullanılmıştır."
        )

        add_text(
            "Global öznitelik önemi, ortalama "
            "mutlak SHAP değerleri kullanılarak "
            "hesaplanmıştır."
        )

        add_text(
            "Açıklama analizinde geliştirme "
            "verisinden alınan örnekler kullanılmıştır."
        )

        add_heading("SHAP Öznitelik Önemleri")

        add_table(
            shap_df,
            max_rows=15
        )

        if not shap_df.empty:
            top_feature = shap_df.iloc[0, 0]

            add_text(
                "SHAP tablosundaki "
                f"ilk öznitelik: {top_feature}."
            )

        add_text(
            "SHAP değerleri modelin kararlarını "
            "açıklamaya yardımcı olur ancak "
            "nedensellik kanıtlamaz."
        )

    # -----------------------------------------------------
    # SONUÇ VE SINIRLAMALAR
    # -----------------------------------------------------

    add_heading("Sonuç ve Sınırlamalar")

    add_text(
        "FraudGuard AI, finansal işlemlerin "
        "makine öğrenmesi yöntemleriyle "
        "incelenmesini ve model kararlarının "
        "yorumlanmasını sağlayan akademik "
        "bir prototiptir."
    )

    add_text(
        "Model tahminleri kesin dolandırıcılık "
        "kanıtı değildir. Risk skorları kalibre "
        "edilmiş finansal olasılıklar olarak "
        "yorumlanmamalıdır."
    )

    add_heading("Kaynaklar")

    add_text(
        "IEEE-CIS Fraud Detection: "
        "https://www.kaggle.com/c/ieee-fraud-detection"
    )

    add_text(
        "Scikit-learn: https://scikit-learn.org/"
    )

    add_text(
        "XGBoost: https://xgboost.readthedocs.io/"
    )

    add_text(
        "SHAP: https://shap.readthedocs.io/"
    )

    # -----------------------------------------------------
    # SAYFA NUMARALARI
    # -----------------------------------------------------

    def page_footer(canvas, doc):
        canvas.saveState()

        canvas.setStrokeColor(
            colors.HexColor("#cbd5e1")
        )

        canvas.line(
            36, 30,
            page_width - 36, 30
        )

        canvas.setFont("FraudArial", 8)

        canvas.setFillColor(
            colors.HexColor("#64748b")
        )

        canvas.drawString(
            36, 18,
            "FraudGuard AI | Veri Madenciliği"
        )

        canvas.drawRightString(
            page_width - 36,
            18,
            f"Sayfa {doc.page}"
        )

        canvas.restoreState()

    document.build(
        story,
        onFirstPage=page_footer,
        onLaterPages=page_footer
    )

    buffer.seek(0)

    return buffer.getvalue()


# =========================================================
# VERİLERİ YÜKLE
# =========================================================

test_df = read_csv_file(TEST_RESULTS)
try:
    shap_df = load_shap_importance(
        SHAP_MODEL_PATH,
        SHAP_DATA_PATH,
        SHAP_MODEL_PATH.stat().st_mtime_ns,
        SHAP_DATA_PATH.stat().st_mtime_ns,
    )
    shap_error = None
except Exception as error:
    shap_df = pd.DataFrame()
    shap_error = str(error)
training_df = read_csv_file(TRAINING_RESULTS)

model_files = sorted(
    MODELS_DIR.glob("*.joblib")
)

graph_files = sorted(
    RESULTS_DIR.rglob("*.png")
)

report_files = sorted(
    REPORTS_DIR.glob("*.pdf"),
    reverse=True
)

# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    st.markdown("---")

    st.title("🛡️ FraudGuard AI")

    st.caption("Rapor Merkezi")
    st.caption("FERAS ALLOUSH | 23040101001")
    st.caption("ABDULKADER SABBAGH | 23040101078")

    st.markdown("---")

    st.success("Raporlama Modülü")

    st.metric(
        "Kayıtlı Model",
        len(model_files)
    )

    st.metric(
        "Hazır Grafik",
        len(graph_files)
    )

    st.metric(
        "PDF Rapor",
        len(report_files)
    )

    st.markdown("---")

    st.page_link(
        "app.py",
        label="🏠 Ana Sayfaya Dön"
    )

# =========================================================
# ANA BAŞLIK
# =========================================================

st.markdown("""
<div class="report-header">
    <h1>📑 Rapor Merkezi</h1>
    <p>
        Veri analizi, model performansı ve SHAP
        sonuçlarını inceleyin. Akademik PDF
        raporları oluşturun ve sonuçları indirin.
    </p>
</div>
""", unsafe_allow_html=True)

st.info(
    "Raporlar, daha önce kaydedilmiş analiz "
    "ve değerlendirme sonuçlarından oluşturulur. "
    "Modeller yeniden eğitilmez."
)

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Model Sayısı",
    len(model_files)
)

c2.metric(
    "Grafik Sayısı",
    len(graph_files)
)

c3.metric(
    "SHAP Öznitelikleri",
    len(shap_df)
)

c4.metric(
    "Oluşturulan Rapor",
    len(report_files)
)

st.divider()

# =========================================================
# SEKMELER
# =========================================================

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📄 PDF Rapor Oluştur",
    "📊 Model Sonuçları",
    "🧠 SHAP Sonuçları",
    "📈 Grafik Arşivi",
    "📁 Rapor Arşivi"
])

# =========================================================
# PDF RAPOR OLUŞTUR
# =========================================================

with tab1:

    st.subheader("Akademik PDF Raporu")

    st.write(
        "Rapor türünü seçerek proje sonuçlarını "
        "PDF formatında dışa aktarabilirsiniz."
    )

    report_type = st.selectbox(
        "Rapor Türü",
        [
            "Genel Proje Raporu",
            "Veri Analizi Raporu",
            "Model Performans Raporu",
            "SHAP Analiz Raporu"
        ],
        key="report_center_type"
    )

    st.subheader("Proje Ekibi")
    col1, col2 = st.columns(2)
    with col1:
        student_name = st.text_input("1. Öğrenci Ad Soyad", value="FERAS ALLOUSH")
        student_number = st.text_input("1. Öğrenci Numarası", value="23040101001")
    with col2:
        student_name_2 = st.text_input("2. Öğrenci Ad Soyad", value="ABDULKADER SABBAGH")
        student_number_2 = st.text_input("2. Öğrenci Numarası", value="23040101078")
    students = [(student_name.strip(), student_number.strip()),
                (student_name_2.strip(), student_number_2.strip())]

    include_graphs = st.checkbox(
        "Grafikleri rapora dahil et",
        key="report_center_include_graphs",
        value=True
    )

    st.divider()

    st.subheader("Dosya Kontrolü")

    required_files = []

    if report_type in [
        "Genel Proje Raporu",
        "Model Performans Raporu"
    ]:
        required_files.append(TEST_RESULTS)

    requires_shap = report_type in [
        "Genel Proje Raporu",
        "SHAP Analiz Raporu"
    ]
    if requires_shap:
        if shap_error is None:
            st.success("✓ SHAP öznitelik önemleri")
        else:
            st.error(f"SHAP öznitelik önemleri hesaplanamadı: {shap_error}")

    if report_type in [
        "Genel Proje Raporu",
        "Veri Analizi Raporu"
    ] and include_graphs:
        required_files.append(
            EDA_DIR / "01_class_distribution.png"
        )

    for path in required_files:
        if path.exists():
            st.success(f"✓ {path.name}")
        else:
            st.error(f"Eksik dosya: {path.name}")

    missing_files = [
        path for path in required_files
        if not path.exists()
    ]

    if st.button(
        "📄 PDF Rapor Oluştur",
        type="primary",
        key="report_center_generate",
        use_container_width=True,
        disabled=bool(missing_files) or (requires_shap and shap_error is not None)
    ):

        if any(not name or not number for name, number in students):
            st.error("Her iki öğrencinin adı ve numarası doldurulmalıdır.")
        elif students[0][1] == students[1][1]:
            st.error("Öğrenci numaraları farklı olmalıdır.")
        else:
            try:
                with st.spinner(
                    "PDF raporu hazırlanıyor..."
                ):

                    pdf_data = create_pdf(
                        report_type,
                        students,
                        include_graphs,
                        shap_df,
                    )

                    timestamp = datetime.now().strftime(
                        "%Y%m%d_%H%M%S_%f"
                    )

                    file_name = (
                        f"FraudGuardAI_Rapor_{timestamp}.pdf"
                    )

                    output_path = (
                        REPORTS_DIR / file_name
                    )

                    output_path.write_bytes(
                        pdf_data
                    )

                    st.session_state[
                        "fraudguard_pdf"
                    ] = pdf_data

                    st.session_state[
                        "fraudguard_pdf_name"
                    ] = file_name

                st.success(
                    "PDF raporu başarıyla oluşturuldu."
                )

            except Exception as error:
                st.error(
                    f"Rapor oluşturma hatası: {error}"
                )

    if "fraudguard_pdf" in st.session_state:

        st.download_button(
            "📥 Oluşturulan PDF Raporunu İndir",
            data=st.session_state[
                "fraudguard_pdf"
            ],
            file_name=st.session_state[
                "fraudguard_pdf_name"
            ],
            mime="application/pdf",
            key="report_center_download_latest",
            use_container_width=True
        )

        st.caption(
            "Rapor aynı zamanda reports "
            "klasörüne kaydedilmiştir."
        )

# =========================================================
# MODEL SONUÇLARI
# =========================================================

with tab2:

    st.subheader("Nihai Test Sonuçları")

    if not test_df.empty:

        st.dataframe(
            test_df,
            use_container_width=True,
            hide_index=True
        )

        download_file(
            TEST_RESULTS,
            "📥 Test Sonuçlarını CSV İndir",
            "download_test_results"
        )

    else:
        st.warning(
            "Test sonuçları bulunamadı."
        )

    st.divider()

    st.subheader("Geliştirme ve Eğitim Sonuçları")

    if not training_df.empty:

        st.dataframe(
            training_df,
            use_container_width=True,
            hide_index=True
        )

        download_file(
            TRAINING_RESULTS,
            "📥 Eğitim Sonuçlarını CSV İndir",
            "download_training_results"
        )

    show_graph(
        EVALUATION_DIR / "model_comparison.png",
        "Model Karşılaştırma Grafiği"
    )

# =========================================================
# SHAP SONUÇLARI
# =========================================================

with tab3:

    st.subheader("SHAP Öznitelik Önemleri")

    if not shap_df.empty:

        col1, col2 = st.columns(2)

        col1.metric(
            "En Etkili Öznitelik",
            str(shap_df.iloc[0, 0])
        )

        col2.metric(
            "Dönüştürülmüş Öznitelik",
            len(shap_df)
        )

        st.dataframe(
            shap_df,
            use_container_width=True,
            hide_index=True
        )

        if len(shap_df.columns) >= 2:

            chart_df = shap_df.iloc[:15, :2].copy()

            chart_df.columns = [
                "Öznitelik",
                "SHAP"
            ]

            chart_df["SHAP"] = pd.to_numeric(
                chart_df["SHAP"],
                errors="coerce"
            )

            st.bar_chart(
                chart_df.set_index("Öznitelik")
            )

        st.download_button(
            "📥 SHAP Sonuçlarını CSV İndir",
            data=shap_df.to_csv(index=False).encode("utf-8-sig"),
            file_name=SHAP_IMPORTANCE_FILENAME,
            mime="text/csv",
            key="download_shap_results",
            use_container_width=True,
        )

        st.info(
            "Ortalama mutlak SHAP değeri, "
            "özniteliğin model üzerindeki "
            "genel etki büyüklüğünü gösterir."
        )

    else:
        st.warning(
            f"SHAP öznitelik önemleri hesaplanamadı: {shap_error}"
        )

# =========================================================
# GRAFİK ARŞİVİ
# =========================================================

with tab4:

    st.subheader("Analiz Grafikleri")

    graph_category = st.radio(
        "Grafik Kategorisi",
        [
            "Tüm Grafikler",
            "Veri Analizi",
            "Model Performansı"
        ],
        horizontal=True
    )

    if graph_category == "Veri Analizi":
        selected_graphs = sorted(
            EDA_DIR.glob("*.png")
        )

    elif graph_category == "Model Performansı":
        selected_graphs = sorted(
            EVALUATION_DIR.glob("*.png")
        )

    else:
        selected_graphs = graph_files

    if selected_graphs:

        selected_graph = st.selectbox(
            "Grafik Seçiniz",
            selected_graphs,
            key="report_center_graph",
            format_func=lambda path: path.name
        )

        st.image(
            str(selected_graph),
            use_container_width=True
        )

        download_file(
            selected_graph,
            "📥 Seçilen Grafiği İndir",
            "archive_graph_download"
        )

    else:
        st.warning(
            "Bu kategoride grafik bulunamadı."
        )

# =========================================================
# RAPOR ARŞİVİ
# =========================================================

with tab5:

    st.subheader("Oluşturulan PDF Raporları")

    current_reports = sorted(
        REPORTS_DIR.glob("*.pdf"),
        key=lambda path: path.stat().st_mtime,
        reverse=True
    )

    if current_reports:

        st.success(
            f"{len(current_reports)} PDF raporu bulundu."
        )

        for index, path in enumerate(
            current_reports
        ):

            with st.container(border=True):

                left, right = st.columns([3, 1])

                with left:

                    st.markdown(
                        f"**📄 {path.name}**"
                    )

                    size = (
                        path.stat().st_size / 1024
                    )

                    created_at = datetime.fromtimestamp(
                        path.stat().st_mtime
                    ).strftime("%d.%m.%Y %H:%M")

                    st.caption(
                        f"{size:.2f} KB | {created_at}"
                    )

                with right:

                    st.download_button(
                        "📥 İndir",
                        data=path.read_bytes(),
                        file_name=path.name,
                        mime="application/pdf",
                        key=f"report_archive_{index}",
                        use_container_width=True
                    )

    else:
        st.info(
            "Henüz PDF raporu oluşturulmadı."
        )

# =========================================================
# ALT BİLGİ
# =========================================================

st.divider()

st.info(
    "Bu sistem akademik amaçlarla geliştirilmiştir. "
    "Model tahminleri kesin dolandırıcılık kanıtı "
    "olarak değerlendirilmemelidir."
)

st.caption(
    "FraudGuard AI | Rapor Merkezi | "
    "Veri Madenciliği Final Projesi"
)
