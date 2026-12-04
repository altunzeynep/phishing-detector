# 🛡️ Oltalama (Phishing) Web Sitesi Tespit Sistemi

Bu proje, web sitelerinin URL (adres) ve sayfa yapısal özelliklerini analiz ederek bir bağlantının **güvenli (`legitimate`)** mi yoksa **oltalama tuzağı (`phishing`)** mı olduğunu makine öğrenmesi ile sınıflandıran uçtan uca bir veri bilimi web uygulamasıdır.

🔗 **Canlı Uygulama (Streamlit Cloud):** [https://zeynep-phishing-detector.streamlit.app](https://zeynep-phishing-detector.streamlit.app)

---

## 📊 Veri Seti ve Problem Tanımı

* **Kaynak:** [Kaggle - Web Page Phishing Detection Dataset (Hannousse & Yahiouche)](https://www.kaggle.com/datasets/shashwatwork/web-page-phishing-detection-dataset)
* **Kayıt Sayısı:** 11.430 web sayfası (5.715 `legitimate`, 5.715 `phishing` — tamamen dengeli sınıf dağılımı)
* **Hedef Değişken (`status`):** `legitimate` / `phishing`
* **Tahmin Edici Değişkenler (10 Öznitelik):** `length_url`, `length_hostname`, `nb_dots`, `nb_hyphens`, `nb_at`, `nb_qm`, `nb_subdomains`, `https_token`, `nb_hyperlinks`, `page_rank`

---

## 🗂️ Uygulama Mimarisi (6 Sekme)

1. **Data Overview:** Problem tanımı, veri önizlemesi, özet istatistikler (`describe`), veri tipleri ve sınıf dağılımı.
2. **Data Visualization:** Etkileşimli **Box Plot**, **Histogram** ve **Scatter Plot** grafikleri ile grafik yorumları.
3. **Data Pre-processing:** Eksik veri kontrolü, Pearson Korelasyon Isı Haritası ve veri sızıntısız `StandardScaler` karşılaştırması.
4. **Feature Importance:** Yalnızca eğitim seti (`X_train`) üzerinde eğitilmiş Random Forest öznitelik önem sıralaması.
5. **Classification Model:** `%80 Train / %20 Test` ayrımı, Scikit-Learn `Pipeline` mimarisi, Karmaşıklık Matrisi (Confusion Matrix), **%92.83 Test Doğruluğu (Accuracy)** ve **%7.17 Hata Oranı (Error Rate)**.
6. **Make a Prediction:** Kullanıcının canlı bir URL yapıştırıp özellikleri otomatik çıkartabildiği ve anlık olasılık tahmini alabildiği etkileşimli arayüz.

---

## ⚙️ Yerel Kurulum ve Çalıştırma

```bash
git clone [https://github.com/altunzeynep/phishing-detector.git](https://github.com/altunzeynep/phishing-detector.git)
cd phishing-detector
pip install -r requirements.txt
streamlit run app.py
