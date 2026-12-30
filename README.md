# FraudGuard AI

## Yapay Zekâ Destekli Finansal Dolandırıcılık Tespit Sistemi

**Ders:** Veri Madenciliği – FET445 | Final Projesi  
**Üniversite:** İstanbul Topkapı Üniversitesi  
**Bölüm:** Bilgisayar Mühendisliği

| Öğrenci | Öğrenci Numarası |
|---|---|
| FERAS ALLOUSH | 23040101001 |
| ABDULKADER SABBAGH | 23040101078 |

## 1. Projenin Amacı

FraudGuard AI, finansal işlemlerde olası dolandırıcılık örüntülerini makine öğrenmesi yöntemleriyle tespit etmek, modellerin performansını karşılaştırmak ve tahminleri açıklanabilir hâle getirmek amacıyla geliştirilmiş akademik bir web uygulamasıdır. Sistem, tekil ve toplu işlem analizi ile sonuçların görselleştirilmesini ve raporlanmasını destekler.

## 2. Kullanılan Teknolojiler

| Teknoloji | Kullanım amacı |
|---|---|
| Python 3.12 | Uygulama geliştirme |
| Streamlit | Web arayüzü |
| Pandas, NumPy | Veri işleme |
| Scikit-learn | Makine öğrenmesi ve değerlendirme |
| XGBoost | Sınıflandırma |
| Matplotlib, Seaborn | Veri görselleştirme |
| SHAP | Model açıklanabilirliği |
| Joblib | Model saklama ve yükleme |
| ReportLab | PDF raporlama |
| Pytest | Otomatik testler |

Kesin bağımlılık sürümleri `requirements.txt` dosyasında bulunmaktadır.

## 3. Veri Madenciliği Süreci

1. Veri yükleme ve keşifsel veri analizi (EDA).
2. Veri ön işleme ve eğitim/test verilerinin hazırlanması.
3. Sınıflandırma modellerinin eğitilmesi ve doğrulama sonuçlarının karşılaştırılması.
4. Test verileri üzerinde performans değerlendirmesi.
5. İşlem riskinin tahmin edilmesi ve SHAP ile açıklanması.
6. Grafiklerin ve sonuçların raporlanması.

Veri seti [Kaggle IEEE-CIS Fraud Detection](https://www.kaggle.com/competitions/ieee-fraud-detection/data?select=train_transaction.csv) yarışmasından alınmıştır. Ham veriden sonuçları yeniden üretmek için yarışma koşullarını kabul edip `train_transaction.csv` dosyasını `data/raw/train_transaction.csv` konumuna yerleştirin. İşlenmiş eğitim ve test dosyaları `data/processed/` klasöründedir.

## 4. Kullanılan Modeller

| Model | Açıklama |
|---|---|
| Baseline | Referans performans modeli |
| Logistic Regression | Doğrusal sınıflandırma modeli |
| Decision Tree | Karar ağacı tabanlı sınıflandırma |
| Random Forest | Birden fazla karar ağacından oluşan topluluk modeli |
| XGBoost | Gradyan artırma tabanlı sınıflandırma |

Model karşılaştırmasında Accuracy, Precision, Recall, F1, ROC-AUC ve Average Precision (AP) metrikleri kullanılmaktadır. Dengesiz sınıflarda yalnızca Accuracy değerine dayanmak yanıltıcı olabileceğinden Average Precision da dikkate alınmaktadır.

Uygulama seçilen modeli değerlendirme özetinden okur. Mevcut sonuçlarda Average Precision ölçütüne göre seçilen XGBoost modelinin AP değeri temel modelin 13,45 katıdır. Ayrıntılı sayısal sonuçlar `results/evaluation/test_results.csv` dosyasından incelenebilir. Bu oran doğruluk oranı değildir.

## 5. Uygulama Modülleri

| Sayfa | İşlev |
|---|---|
| Ana Sayfa | Uygulamanın genel görünümü |
| Veri Analizi | Veri dağılımları, eksik değerler ve keşifsel grafikler |
| Model Karşılaştırması | Model metrikleri ve performans grafikleri |
| İşlem Analizi | Tekil finansal işlemin risk analizi |
| Toplu Analiz | Birden fazla işlemin analizi |
| Model Açıklanabilirliği | SHAP tabanlı öznitelik öneminin incelenmesi |
| Rapor Merkezi | PDF raporları, model sonuçları, SHAP sonuçları ve grafik arşivi |

## 6. Model Açıklanabilirliği

SHAP, model tahminlerine özniteliklerin katkısını açıklamak için kullanılmaktadır. Ortalama mutlak SHAP değerleri, özniteliklerin incelenen örnekler üzerindeki genel önemini gösterir. Bu değerler tek başına nedensellik veya bir özniteliğin her işlemde riski artırdığı anlamına gelmez.

Rapor Merkezi, mevcut XGBoost modeli ve geliştirme verisinden 500 işlem kullanarak SHAP önem tablosunu hesaplar. Değerlendirme komutu aynı tabloyu `results/evaluation/shap_feature_importance.csv` dosyasına kaydeder.

## 7. Proje Yapısı

```text
FraudGuardAI/
├── .streamlit/
│   └── config.toml
├── assets/
├── data/
│   ├── raw/
│   │   └── train_transaction.csv
│   └── processed/
│       ├── train_data.csv
│       └── test_data.csv
├── models/
│   ├── baseline.joblib
│   ├── logistic_regression.joblib
│   ├── decision_tree.joblib
│   ├── random_forest.joblib
│   └── xgboost.joblib
├── pages/
│   ├── 1_Veri_Analizi.py
│   ├── 2_Model_Karsilastirmasi.py
│   ├── 3_Islem_Analizi.py
│   ├── 4_Toplu_Analiz.py
│   ├── 5_Model_Aciklanabilirligi.py
│   └── 6_Rapor_Merkezi.py
├── reports/
├── results/
│   ├── eda/
│   ├── evaluation/
│   └── training/
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── eda.py
│   ├── evaluation.py
│   ├── explainability.py
│   ├── preprocessing.py
│   ├── train_models.py
│   └── validation.py
├── tests/
│   ├── test_system.py
│   └── test_transaction_pages.py
├── app.py
├── config.py
├── requirements.txt
└── README.md
```

## 8. Kurulum ve Çalıştırma (Windows)

Python 3.12 kurulu olmalıdır. Terminali proje klasöründe açın. Yeni bir ortam oluşturmak için:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Tarayıcıda Streamlit tarafından bildirilen yerel adresi açın (genellikle `http://localhost:8501`). Hazır modeller, işlenmiş veriler ve sonuç dosyaları ilgili klasörlerde bulunmalıdır. Yalnızca güvenilir kaynaklardan alınan Joblib dosyaları yüklenmelidir.

Hazır dosyalarla uygulamayı çalıştırırken ham CSV isteğe bağlıdır. Ham dosya yoksa Toplu Analiz örneği ve SHAP sayfası `data/processed/train_data.csv` dosyasını kullanır. Bu dosya `TransactionID` içermediğinden toplu örnek kimlik sütunu olmadan indirilir ve SHAP sayfasında örnek numaraları gösterilir.

Ham dosya yerindeyken veri bölmelerini, grafikleri, modelleri ve değerlendirme sonuçlarını yeniden üretmek için aşağıdaki komutları sırasıyla çalıştırın. Komutlar mevcut çıktıları günceller.

```powershell
.\.venv\Scripts\python.exe -m src.preprocessing
.\.venv\Scripts\python.exe -m src.eda
.\.venv\Scripts\python.exe -m src.train_models
.\.venv\Scripts\python.exe -m src.evaluation
```

## 9. Sistem Testleri

```powershell
.\.venv\Scripts\python.exe -m pytest tests -v
```

Son gerçekleştirilen yerel test çalıştırması:

```text
28 passed
```

Testler model dosyalarını, model yüklemeyi, veri dosyalarını, hedef değişkeni, pipeline yapısını, tahmin olasılıklarını, karar eşiğini, SHAP sonuçlarını, değerlendirme grafiklerini, mevcut PDF dosyalarını ve işlem analizi formlarındaki tutar doğrulama ile örnek etiketi davranışını kapsamaktadır.

Bağımlılık kontrolü sonucu: `No broken requirements found.`

Bu sonuçlar mevcut otomatik testlerin tamamının başarılı olduğunu gösterir; modelin yüzde 100 doğrulukla çalıştığı veya tüm kullanıcı arayüzü senaryolarının test edildiği anlamına gelmez. Temiz bir ortamda kurulum ayrıca doğrulanmalıdır.

## 10. Sınırlılıklar

- Model performansı kullanılan veri setine ve veri dağılımına bağlıdır.
- Yanlış pozitif ve yanlış negatif tahminler oluşabilir.
- Risk tahmini kesin dolandırıcılık kanıtı değildir.
- Sistem akademik amaçlıdır; gerçek finansal kararlar için tek başına kullanılmamalıdır.

## 11. Kaynaklar

- [Python](https://docs.python.org/3/)
- [Streamlit](https://docs.streamlit.io/)
- [Scikit-learn](https://scikit-learn.org/stable/)
- [XGBoost](https://xgboost.readthedocs.io/)
- [SHAP](https://shap.readthedocs.io/)
- [ReportLab](https://docs.reportlab.com/)
- [Pytest](https://docs.pytest.org/)
- Lundberg, S. M. ve Lee, S.-I. (2017). [A Unified Approach to Interpreting Model Predictions](https://arxiv.org/abs/1705.07874).

## 🎥 Proje Sunum Videosu

[YouTube - FraudGuardAI Proje Sunumu](https://youtu.be/WeR3hyqNYDo)

## 📊 PowerPoint Sunumu

[FraudGuardAI - FET445 Final Sunumu](./FraudGuardAI_FET445_Sunum.pptx)
