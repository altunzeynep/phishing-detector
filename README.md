# Oltalama (Phishing) Web Sitesi Tespit Uygulaması

**Ad Soyad:** zeynep altun
**Öğrenci Numarası:** 0515230016

**Canlı Uygulama:** https://zeynep-phishing-detector.streamlit.app/

## Problem
Oltalama siteleri, güvenilir hizmetleri taklit ederek kullanıcı
bilgilerini çalmayı amaçlar. Bu uygulama bir web sayfasını URL ve
sayfa özelliklerine göre `legitimate` (güvenli) veya `phishing`
(oltalama) olarak sınıflandırır. Ders projesidir, güvenlik aracı değildir.

## Veri Seti
- **Ad:** Web Page Phishing Detection
- **Hazırlayanlar:** Abdelhakim Hannousse ve Salima Yahiouche
- **Kaynak:** https://data.mendeley.com/datasets/c2gw7fy2j4/3
- **Kaggle kopyası:** https://www.kaggle.com/datasets/shashwatwork/web-page-phishing-detection-dataset
- **Lisans:** CC BY 4.0
- **Boyut:** 11.430 satır, 89 sütun, dengeli sınıflar
- **Kullanılan:** 10 tahmin edici değişken, hedef değişken `status`

## Model
Random Forest (150 ağaç), tabakalı %80 eğitim / %20 test ayrımı,
`random_state=42`. Test doğruluğu: %92.83, hata oranı: %7.17.

## Yerelde Çalıştırma
```bash
git clone https://github.com/altunzeynep/phishing-detector.git
cd phishing-detector
pip install -r requirements.txt
streamlit run app.py
```

## Kaynakça (References)
- Streamlit dokümantasyonu: https://docs.streamlit.io
- scikit-learn dokümantasyonu: https://scikit-learn.org/stable/
- seaborn dokümantasyonu: https://seaborn.pydata.org

## Yapay Zekâ Kullanım Beyanı (AI Use Statement)
Claude (Anthropic) aracını projemi incelemek, app.py dosyasını
düzenlemek (URL'den özellik çıkarma, hatalı girdi kontrolü, grafik ve
sonuç yorumları) ve bu README'nin taslağını hazırlamak için kullandım.
Çıktıyı şu şekilde kontrol ettim: Uygulamayı yerelde çalıştırarak tahmin arayüzünü ve model sonuçlarını test ettim. Ayrıca ChatGPT ile veri setini, model performansını ve teslim şartlarını kontrol ettim.

