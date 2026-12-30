
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from config import (
    RESULTS_DIR,
    TARGET_COLUMN,
    NUMERICAL_FEATURES,
    FEATURES,
    TEST_SIZE
)

from src.data_loader import load_data


# Grafiklerin kaydedileceği dizin
EDA_DIR = RESULTS_DIR / "eda"
EDA_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")


def save_plot(filename):
    """Grafiği PNG formatında kaydeder."""

    plt.tight_layout()
    plt.savefig(
        EDA_DIR / filename,
        dpi=150,
        bbox_inches="tight"
    )
    plt.close()

    print(f"Grafik kaydedildi: {filename}")


def class_distribution(df):
    """Sınıf dağılımını analiz eder."""

    counts = df[TARGET_COLUMN].value_counts().reindex(
        [0, 1], fill_value=0
    )

    plt.figure(figsize=(8, 5))

    ax = sns.barplot(
        x=["Normal", "Dolandırıcılık"],
        y=counts.values,
        hue=["Normal", "Dolandırıcılık"],
        palette=["#16a34a", "#dc2626"],
        legend=False
    )

    ax.bar_label(ax.containers[0], fmt="%.0f")
    ax.bar_label(ax.containers[1], fmt="%.0f")

    plt.title("Sınıf Dağılımı")
    plt.xlabel("İşlem Türü")
    plt.ylabel("İşlem Sayısı")

    save_plot("01_class_distribution.png")


def missing_values_analysis(df):
    """Eksik değer oranlarını analiz eder."""

    missing = (
        df[FEATURES].isnull().mean() * 100
    ).sort_values(ascending=False)

    missing = missing[missing > 0]

    missing.to_csv(
        EDA_DIR / "missing_values.csv",
        header=["Missing_Percentage"]
    )

    plt.figure(figsize=(10, 6))

    sns.barplot(
        x=missing.values,
        y=missing.index,
        color="#f59e0b"
    )

    plt.title("Eksik Değer Oranları")
    plt.xlabel("Eksik Değer (%)")
    plt.ylabel("Öznitelik")

    save_plot("02_missing_values.png")


def transaction_amount_analysis(df):
    """İşlem tutarlarının dağılımını inceler."""

    plot_df = df[
        ["TransactionAmt", TARGET_COLUMN]
    ].copy()

    # Çarpık dağılım için logaritmik gösterim
    plot_df["LogAmount"] = np.log1p(
        plot_df["TransactionAmt"]
    )

    plt.figure(figsize=(10, 6))

    sns.histplot(
        data=plot_df,
        x="LogAmount",
        hue=TARGET_COLUMN,
        bins=50,
        stat="density",
        common_norm=False,
        element="step",
        palette={0: "#16a34a", 1: "#dc2626"}
    )

    plt.title("İşlem Tutarı Dağılımı")
    plt.xlabel("Log(1 + TransactionAmt)")
    plt.ylabel("Yoğunluk")

    save_plot("03_transaction_amount.png")


def transaction_boxplot(df):
    """Normal ve şüpheli işlem tutarlarını karşılaştırır."""

    plt.figure(figsize=(9, 6))

    sns.boxplot(
        data=df,
        x=TARGET_COLUMN,
        y="TransactionAmt",
        hue=TARGET_COLUMN,
        palette={0: "#16a34a", 1: "#dc2626"},
        legend=False,
        showfliers=False
    )

    plt.xticks([0, 1], ["Normal", "Dolandırıcılık"])
    plt.title("Sınıflara Göre İşlem Tutarı")
    plt.xlabel("İşlem Türü")
    plt.ylabel("İşlem Tutarı")

    save_plot("04_transaction_boxplot.png")


def correlation_analysis(df):
    """Sayısal değişkenlerin korelasyonunu inceler."""

    columns = NUMERICAL_FEATURES + [TARGET_COLUMN]

    correlation = df[columns].corr()

    correlation.to_csv(
        EDA_DIR / "correlation_matrix.csv"
    )

    plt.figure(figsize=(15, 12))

    sns.heatmap(
        correlation,
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1,
        square=True
    )

    plt.title("Korelasyon Matrisi")

    save_plot("05_correlation_heatmap.png")


def categorical_analysis(df):
    """Kategorilere göre dolandırıcılık oranını inceler."""

    for column in ["ProductCD", "card4", "card6"]:

        temp = df[[column, TARGET_COLUMN]].copy()

        temp[column] = temp[column].fillna("Missing")

        summary = temp.groupby(column)[TARGET_COLUMN].agg(
            ["count", "sum", "mean"]
        )

        summary.columns = [
            "Transaction_Count",
            "Fraud_Count",
            "Fraud_Rate"
        ]

        summary["Fraud_Rate"] *= 100

        summary = summary.sort_values(
            "Fraud_Rate",
            ascending=False
        )

        summary.to_csv(
            EDA_DIR / f"{column}_summary.csv"
        )

        plt.figure(figsize=(10, 6))

        sns.barplot(
            x=summary.index,
            y=summary["Fraud_Rate"],
            color="#2563eb"
        )

        plt.title(f"{column} - Dolandırıcılık Oranı")
        plt.xlabel(column)
        plt.ylabel("Dolandırıcılık Oranı (%)")
        plt.xticks(rotation=30)

        save_plot(f"06_{column}_fraud_rate.png")


def descriptive_statistics(df):
    """Tanımlayıcı istatistikleri kaydeder."""

    statistics = df[NUMERICAL_FEATURES].describe().T

    statistics.to_csv(
        EDA_DIR / "descriptive_statistics.csv"
    )

    print("Tanımlayıcı istatistikler kaydedildi.")


def outlier_analysis(df):
    """IQR yöntemiyle aykırı değerleri inceler."""

    data = df[NUMERICAL_FEATURES]

    q1 = data.quantile(0.25)
    q3 = data.quantile(0.75)

    iqr = q3 - q1

    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    outliers = (
        (data < lower) | (data > upper)
    ).sum()

    summary = pd.DataFrame({
        "Q1": q1,
        "Q3": q3,
        "IQR": iqr,
        "Lower_Bound": lower,
        "Upper_Bound": upper,
        "Outlier_Count": outliers
    })

    summary.to_csv(
        EDA_DIR / "outlier_analysis.csv"
    )

    print("Aykırı değer analizi tamamlandı.")


def run_eda():

    print("\nFRAUDGUARD AI - EDA BAŞLATILDI\n")

    df = load_data()

    # Son %20 nihai test için ayrılır.
    # EDA yalnızca geliştirme verisinde yapılır.
    split_index = int(len(df) * (1 - TEST_SIZE))
    df = df.iloc[:split_index].copy()

    print(f"EDA işlem sayısı: {len(df):,}")

    class_distribution(df)
    missing_values_analysis(df)
    transaction_amount_analysis(df)
    transaction_boxplot(df)
    correlation_analysis(df)
    categorical_analysis(df)
    descriptive_statistics(df)
    outlier_analysis(df)

    print("\nEDA başarıyla tamamlandı.")
    print(f"Sonuç dizini: {EDA_DIR}")


if __name__ == "__main__":
    run_eda()
