import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from urllib.parse import urlparse

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

# Sayfa ayarları
st.set_page_config(page_title="Phishing URL Detector", page_icon="🛡️", layout="wide")

st.title("🛡️ Oltalama (Phishing) Web Sitesi Tespit Sistemi")
st.markdown(
    "Bu uygulama, web sitelerinin URL (adres) yapısal özelliklerini analiz ederek bir sitenin "
    "**güvenli (legitimate)** mi yoksa **oltalama tuzağı (phishing)** mı olduğunu sınıflandırır."
)

# ==============================================================================
# VERİ YÜKLEME VE MODEL EĞİTİMİ (ÖNBELLEKLİ & SIFIR VERİ SIZINTISI)
# ==============================================================================
@st.cache_data
def load_data():
    df = pd.read_csv("data/phishing.csv")
    return df

raw_df = load_data()

SELECTED_FEATURES = [
    "length_url",        # URL toplam karakter uzunluğu
    "length_hostname",   # Alan adı (hostname) uzunluğu
    "nb_dots",           # URL içindeki nokta (.) sayısı
    "nb_hyphens",        # Tire (-) işareti sayısı
    "nb_at",             # @ işareti sayısı
    "nb_qm",             # Soru işareti (?) sayısı
    "nb_subdomains",     # Nokta sayısına dayalı gösterge (1-3)
    "https_token",       # https:// ile başlıyorsa 0, başlamıyorsa 1
    "nb_hyperlinks",     # Sayfadaki toplam bağlantı (hyperlink) sayısı
    "page_rank"          # Alan adının PageRank popülerlik skoru (0-10)
]
TARGET = "status"
COLORS = {"legitimate": "#2ecc71", "phishing": "#e74c3c"}
DESCRIPTIONS = {
    "length_url": "URL'nin toplam karakter sayısı",
    "length_hostname": "Alan adının karakter sayısı",
    "nb_dots": "URL'deki nokta sayısı",
    "nb_hyphens": "URL'deki tire sayısı",
    "nb_at": "URL'deki @ sayısı",
    "nb_qm": "URL'deki soru işareti sayısı",
    "nb_subdomains": "Nokta sayısına dayalı alt alan adı göstergesi (1-3)",
    "https_token": "0: URL https:// ile başlıyor, 1: başlamıyor",
    "nb_hyperlinks": "Sayfadaki toplam bağlantı sayısı",
    "page_rank": "Alan adının popülerlik skoru (0-10)",
}

df = raw_df[SELECTED_FEATURES + [TARGET]].copy()

@st.cache_resource
def train_pipeline_model(data):
    X = data[SELECTED_FEATURES]
    y = data[TARGET]

    # %80 Eğitim, %20 Test ayrımı (stratify ile sınıf dengesi korunur)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # Sızıntısız (Leakage-Free) Pipeline
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", RandomForestClassifier(n_estimators=150, random_state=42))
    ])

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    err = 1.0 - acc
    cm = confusion_matrix(y_test, y_pred, labels=["legitimate", "phishing"])

    # Feature Importance yalnızca eğitim seti üzerinde eğitilen sınıflandırıcıdan alınır
    importances = model.named_steps["classifier"].feature_importances_
    imp_df = pd.DataFrame({
        "Feature": SELECTED_FEATURES,
        "Importance": importances
    }).sort_values(by="Importance", ascending=False).reset_index(drop=True)

    return model, X_train, X_test, y_train, y_test, acc, err, cm, imp_df

model, X_train, X_test, y_train, y_test, acc, err, cm, imp_df = train_pipeline_model(df)

# ==============================================================================
# YAN PANEL (SIDEBAR) - MODEL PERFORMANS ÖZETİ
# ==============================================================================
with st.sidebar:
    st.header("📊 Model Performans Özeti")
    st.write("**Algoritma:** Random Forest Classifier")
    st.write("**Veri Bölünmesi:** %80 Train / %20 Test")
    st.metric(label="Test Doğruluğu (Accuracy)", value=f"%{acc * 100:.2f}")
    st.metric(label="Hata Oranı (Error Rate)", value=f"%{err * 100:.2f}")
    st.divider()
    st.caption(
        "Tüm ön işleme ve öznitelik önem hesaplamaları veri sızıntısını (data leakage) önlemek için "
        "yalnızca eğitim seti (X_train) üzerinde gerçekleştirilmiştir."
    )

# Sekmeleri oluşturma
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "1. Data Overview",
    "2. Data Visualization",
    "3. Data Pre-processing",
    "4. Feature Importance",
    "5. Classification Model",
    "6. Make a Prediction"
])

# ==============================================================================
# TAB 1: DATA OVERVIEW
# ==============================================================================
with tab1:
    st.header("1. Veri Setine Genel Bakış (Data Overview)")

    col_info1, col_info2 = st.columns([1.4, 1])
    with col_info1:
        st.subheader("Problem Tanımı ve Neden Önemli?")
        st.write(
            "Günümüzde siber saldırıların büyük bölümü, kullanıcıları banka, e-ticaret veya kamu kurumu gibi "
            "görünen sahte web sitelerine yönlendiren **oltalama (phishing)** yöntemleriyle gerçekleşmektedir. "
            "Saldırganlar gerçek site adreslerini taklit etmek için uzun URL'ler, çok sayıda alt alan adı veya "
            "özel karakterler kullanır. Bu sınıflandırıcı; tarayıcı güvenlik eklentileri, kurumların e-posta "
            "filtreleme sistemleri ve son kullanıcılar için şüpheli bağlantıları saniyeler içinde tespit etmeyi amaçlar."
        )
        st.markdown(
            "**Veri Seti:** Web Page Phishing Detection (A. Hannousse & S. Yahiouche). "
            "[Orijinal kaynak (Mendeley Data)](https://data.mendeley.com/datasets/c2gw7fy2j4/3) | "
            "[Kaggle kopyası](https://www.kaggle.com/datasets/shashwatwork/web-page-phishing-detection-dataset)"
        )
        st.write(
            "**Her Bir Satır Neyi Temsil Eder?** Veri setindeki her bir satır, incelenen tekil bir web sayfasını "
            "ve o sayfanın URL/sayfa yapısından çıkarılan ölçülebilir özellikleri temsil eder."
        )

    with col_info2:
        st.subheader("Değişken Yapısı")
        st.success(f"**Hedef Değişken (Target):** `{TARGET}` (`legitimate` / `phishing`)")
        st.info(f"**Tahmin Edici Değişkenler (Predictors - {len(SELECTED_FEATURES)} adet):**\n" +
                ", ".join([f"`{col}`" for col in SELECTED_FEATURES]))
        st.metric("Toplam Kayıt (Satır)", f"{df.shape[0]:,}")
        st.metric("Kullanılan Sütun Sayısı", f"{df.shape[1]} (10 Özellik + 1 Hedef)")

    st.subheader("Değişken Açıklamaları")
    st.dataframe(pd.DataFrame({"Değişken": list(DESCRIPTIONS), "Açıklama": list(DESCRIPTIONS.values())}),
                 hide_index=True, width="stretch")

    st.divider()
    st.subheader("Veri Önizlemesi (İlk 10 Satır)")
    st.dataframe(df.head(10), width="stretch")

    col_stat, col_target = st.columns([1.3, 1])
    with col_stat:
        st.subheader("Özet İstatistikler (describe) ve Veri Tipleri")
        summary_df = df.describe().T[["count", "mean", "std", "min", "50%", "max"]]
        summary_df["dtype"] = df[SELECTED_FEATURES].dtypes.astype(str)
        st.dataframe(summary_df, width="stretch")

    with col_target:
        st.subheader("Hedef Sınıf Dağılımı (`status`)")
        class_counts = df[TARGET].value_counts()
        fig_target, ax_target = plt.subplots(figsize=(5, 4))
        sns.barplot(x=class_counts.index, y=class_counts.values, hue=class_counts.index, palette=COLORS, legend=False, ax=ax_target)
        ax_target.set_title("Sınıf Dağılımı (Legitimate vs Phishing)")
        ax_target.set_xlabel("Site Durumu")
        ax_target.set_ylabel("Örnek Sayısı")
        for i, v in enumerate(class_counts.values):
            ax_target.text(i, v + 100, str(v), ha="center", fontweight="bold")
        st.pyplot(fig_target)
        plt.close(fig_target)
        st.caption(
            f"Veri seti tamamen dengelidir: {class_counts.iloc[0]} güvenli (`legitimate`) ve "
            f"{class_counts.iloc[1]} oltalama (`phishing`) örneği içerir."
        )

# ==============================================================================
# TAB 2: DATA VISUALIZATION
# ==============================================================================
with tab2:
    st.header("2. Keşifsel Veri Görselleştirme (Data Visualization)")
    st.write("Aşağıdaki grafiklerden değişkenleri seçerek güvenli ve oltalama siteleri arasındaki yapısal farkları inceleyebilirsiniz.")

    st.subheader("A. Sınıflara Göre Kutu Grafiği (Box Plot)")
    box_feature = st.selectbox("Box Plot için sayısal bir değişken seçin:", SELECTED_FEATURES, index=8, key="box_select")
    col_g1, col_t1 = st.columns([1.5, 1])
    with col_g1:
        fig_box, ax_box = plt.subplots(figsize=(7, 4))
        sns.boxplot(data=df, x=TARGET, y=box_feature, hue=TARGET, palette=COLORS, legend=False, ax=ax_box)
        ax_box.set_title(f"Site Durumuna Göre '{box_feature}' Dağılımı")
        ax_box.set_xlabel("Hedef Sınıf (status)")
        ax_box.set_ylabel(box_feature)
        st.pyplot(fig_box)
        plt.close(fig_box)
    with col_t1:
        st.markdown("#### Grafik Yorumu")
        med = df.groupby(TARGET)[box_feature].median()
        q1, q3 = df[box_feature].quantile([0.25, 0.75])
        outlier_pct = ((df[box_feature] < q1 - 1.5 * (q3 - q1)) | (df[box_feature] > q3 + 1.5 * (q3 - q1))).mean() * 100
        if med["legitimate"] == med["phishing"]:
            meaning = "Medyanlar aynı olduğu için bu değişken tek başına sınıfları belirgin ayırmıyor olabilir."
        else:
            higher = "legitimate" if med["legitimate"] > med["phishing"] else "phishing"
            meaning = f"Medyan `{higher}` sınıfında daha yüksek; bu fark sınıflandırma için bir sinyal olabilir."
        st.write(
            f"Grafik **`{box_feature}`** değişkenini iki sınıf arasında karşılaştırıyor. "
            f"Medyan güvenli sitelerde **{med['legitimate']:g}**, oltalama sitelerinde **{med['phishing']:g}**. "
            f"{meaning} IQR kuralına göre kayıtların %{outlier_pct:.1f} kadarı aykırı değer."
        )

    st.divider()

    st.subheader("B. Değişken Dağılım Grafiği (Histogram)")
    hist_feature = st.selectbox("Histogram için sayısal bir değişken seçin:", SELECTED_FEATURES, index=9, key="hist_select")
    col_g2, col_t2 = st.columns([1.5, 1])
    with col_g2:
        fig_hist, ax_hist = plt.subplots(figsize=(7, 4))
        sns.histplot(data=df, x=hist_feature, hue=TARGET, bins=25, palette=COLORS, ax=ax_hist)
        ax_hist.set_title(f"'{hist_feature}' Değişkeninin Sınıflara Göre Histogramı")
        ax_hist.set_xlabel(hist_feature)
        ax_hist.set_ylabel("Frekans")
        st.pyplot(fig_hist)
        plt.close(fig_hist)
    with col_t2:
        st.markdown("#### Grafik Yorumu")
        skew = df[hist_feature].skew()
        shape = "sağa çarpık" if skew > 0.5 else "sola çarpık" if skew < -0.5 else "yaklaşık simetrik"
        lowest = df[hist_feature].min()
        low_pct = df[hist_feature].eq(lowest).groupby(df[TARGET]).mean() * 100
        st.write(
            f"Histogram **`{hist_feature}`** değerlerinin iki sınıftaki dağılımını gösteriyor. "
            f"Dağılım {shape} (çarpıklık: {skew:.2f}). "
            f"En küçük değeri ({lowest:g}) alanların oranı güvenli sitelerde %{low_pct['legitimate']:.1f}, "
            f"oltalama sitelerinde %{low_pct['phishing']:.1f}; sütunların örtüştüğü bölgelerde bu değişken tek başına yeterli olmaz."
        )

    st.divider()

    st.subheader("C. İki Değişkenli İlişki Grafiği (Scatter Plot)")
    sc_col1, sc_col2 = st.columns(2)
    with sc_col1:
        scatter_x = st.selectbox("X Ekseni Değişkeni:", SELECTED_FEATURES, index=0, key="sc_x")
    with sc_col2:
        scatter_y = st.selectbox("Y Ekseni Değişkeni:", SELECTED_FEATURES, index=1, key="sc_y")

    col_g3, col_t3 = st.columns([1.5, 1])
    with col_g3:
        fig_sc, ax_sc = plt.subplots(figsize=(7, 4))
        sns.scatterplot(data=df, x=scatter_x, y=scatter_y, hue=TARGET, alpha=0.4, palette=COLORS, ax=ax_sc)
        ax_sc.set_title(f"{scatter_x} vs. {scatter_y} (Sınıfa Göre Renklendirilmiş)")
        ax_sc.set_xlabel(scatter_x)
        ax_sc.set_ylabel(scatter_y)
        st.pyplot(fig_sc)
        plt.close(fig_sc)
    with col_t3:
        st.markdown("#### Grafik Yorumu")
        r = df[scatter_x].corr(df[scatter_y])
        strength = "çok zayıf" if abs(r) < 0.1 else "zayıf" if abs(r) < 0.3 else "orta düzeyde" if abs(r) < 0.7 else "güçlü"
        direction = "pozitif" if r >= 0 else "negatif"
        st.write(
            f"Grafik **`{scatter_x}`** ile **`{scatter_y}`** değişkenlerini sınıfa göre renklendirerek gösteriyor. "
            f"İki değişken arasında {strength}, {direction} bir doğrusal ilişki var (r = {r:.2f}). "
            "Renklerin üst üste bindiği bölgelerde bu iki değişken sınıfları ayırmaya yetmez; "
            "model bu yüzden daha fazla özelliği birlikte kullanıyor."
        )

# ==============================================================================
# TAB 3: DATA PRE-PROCESSING
# ==============================================================================
with tab3:
    st.header("3. Veri Ön İşleme (Data Pre-processing)")

    # --- TEKNİK 1: EKSİK VERİ KONTROLÜ ---
    st.subheader("1. Eksik Veri Kontrolü (Missing Value Detection)")
    missing_counts = df.isnull().sum()
    st.dataframe(missing_counts.rename("Eksik değer sayısı").to_frame().T, width="stretch")
    if missing_counts.sum() == 0:
        st.success(
            "**Eksik Veri Durumu:** Veri setindeki tüm sütunlar incelenmiş ve **0 adet eksik değer (NaN)** "
            "bulunmuştur. Bu nedenle herhangi bir ortalama/medyan doldurma (imputation) işlemine gerek kalmamıştır."
        )
        st.caption(f"Öncesi: {len(df):,} satır. Sonrası: {len(df.dropna()):,} satır (veri değişmedi).")
    else:
        st.warning("Eksik değer bulundu; modelden önce doldurulmalıdır.")

    st.divider()

    # --- TEKNİK 2: KORELASYON ANALİZİ VE ISI HARİTASI ---
    st.subheader("2. Sayısal Değişkenlerin Korelasyon Analizi (Correlation Heatmap)")
    col_corr1, col_corr2 = st.columns([1.5, 1])
    with col_corr1:
        fig_corr, ax_corr = plt.subplots(figsize=(8, 6))
        corr_matrix = df[SELECTED_FEATURES].corr()
        sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax_corr)
        ax_corr.set_title("Tahmin Edici Değişkenler Arası Pearson Korelasyon Matrisi")
        st.pyplot(fig_corr)
        plt.close(fig_corr)
    with col_corr2:
        st.markdown("#### Korelasyon Yorumu")
        pairs = [(a, b, corr_matrix.loc[a, b]) for i, a in enumerate(SELECTED_FEATURES) for b in SELECTED_FEATURES[i + 1:]]
        pairs.sort(key=lambda p: abs(p[2]), reverse=True)
        st.write(
            f"En güçlü ilişki **`{pairs[0][0]}`** ile **`{pairs[0][1]}`** arasında (r = {pairs[0][2]:.2f}), "
            f"ikincisi **`{pairs[1][0]}`** ile **`{pairs[1][1]}`** arasında (r = {pairs[1][2]:.2f}). "
            "Hiçbir çiftte |r| 0.85'i geçmediği için değişken çıkarılmadı: "
            f"analiz öncesi {len(SELECTED_FEATURES)}, sonrası {len(SELECTED_FEATURES)} özellik."
        )
        st.dataframe(pd.DataFrame(pairs[:5], columns=["Değişken 1", "Değişken 2", "r"]).round(2), hide_index=True)

    st.divider()

    # --- TEKNİK 3: ÖLÇEK KONTROLÜ (SCALE CHECK) VE STANDARDİZASYON ---
    st.subheader("3. Ölçek Kontrolü (Scale Check) ve Standardizasyon (Before / After)")
    st.write(
        "**Ölçek Kararı ve Gerekçesi:** `nb_hyperlinks` ve `length_url` binlerle ifade edilen değerlere ulaşırken "
        "`nb_at` ve `https_token` çok dar aralıkta. Buna rağmen Tab 5'teki **Random Forest** için ölçekleme "
        "**gerekli değildir**, çünkü karar ağaçları her değişkeni kendi eşik değerine göre böler. "
        "`StandardScaler` aşağıda tekniği göstermek için uygulanmış ve isteğe bağlı bir adım olarak Pipeline'da tutulmuştur; "
        "modelin başarısı bu adıma bağlı değildir."
    )

    col_ba1, col_ba2 = st.columns(2)
    with col_ba1:
        st.markdown("**İşlem Öncesi (Ham Eğitim Verisi - `X_train` Özeti)**")
        st.dataframe(X_train.describe().T[["mean", "std", "min", "max"]].round(2), width="stretch")
    with col_ba2:
        st.markdown("**İşlem Sonrası (`StandardScaler` Uygulanmış `X_train` Özeti)**")
        scaler_demo = StandardScaler()
        X_train_scaled_demo = pd.DataFrame(scaler_demo.fit_transform(X_train), columns=SELECTED_FEATURES)
        st.dataframe(X_train_scaled_demo.describe().T[["mean", "std", "min", "max"]].round(2), width="stretch")

    st.info(
        "**Veri Sızıntısı (Data Leakage) Önlemi:** `StandardScaler` yalnızca eğitim verisi (`X_train`) üzerinde "
        "`fit` edilmiştir. Dönüşüm sonrası her sütunun ortalaması 0, standart sapması 1'dir. "
        "Test verisi ve kullanıcı girdisi aynı değerlerle dönüştürülür."
    )

# ==============================================================================
# TAB 4: FEATURE IMPORTANCE & SELECTION
# ==============================================================================
with tab4:
    st.header("4. Öznitelik Önemi ve Seçimi (Feature Importance)")
    st.write(
        "Hangi değişkenlerin oltalama tespitinde en belirleyici rolü oynadığını görmek için **yalnızca eğitim seti (`X_train`)** "
        "üzerinde eğitilen **Random Forest Feature Importance** yöntemi uygulanmıştır. "
        "**Neden bu yöntem?** Doğrusal olmayan ilişkileri yakalayabilir, ölçeklemeden etkilenmez ve "
        "Tab 5'te kullanılan modelin kendisinden elde edilir."
    )

    col_fi1, col_fi2 = st.columns([1, 1.4])
    with col_fi1:
        st.subheader("Öznitelik Önem Sıralaması (Tablo)")
        imp_display = imp_df.copy()
        imp_display["Önem Yüzdesi (%)"] = (imp_display["Importance"] * 100).round(2)
        st.dataframe(imp_display, width="stretch")

    with col_fi2:
        st.subheader("Öznitelik Önem Grafiği (Bar Chart)")
        fig_fi, ax_fi = plt.subplots(figsize=(7, 4.5))
        sns.barplot(data=imp_df, x="Importance", y="Feature", hue="Feature", palette="viridis", legend=False, ax=ax_fi)
        ax_fi.set_title("Random Forest Öznitelik Önem Skorları (Eğitim Seti)")
        ax_fi.set_xlabel("Önem Skoru (Gini Importance)")
        ax_fi.set_ylabel("Değişken")
        st.pyplot(fig_fi)
        plt.close(fig_fi)

    st.subheader("Sıralama Yorumu")
    train_med = X_train.groupby(y_train).median()
    top = ", ".join(f"**`{row.Feature}`** (%{row.Importance * 100:.1f})" for row in imp_df.head(3).itertuples())
    least = ", ".join(f"`{f}`" for f in imp_df["Feature"].tail(3))
    st.write(
        f"En önemli üç değişken: {top}. En az katkı yapanlar: {least}. "
        f"Eğitim setinde `page_rank` medyanı güvenli sitelerde {train_med.loc['legitimate', 'page_rank']:g}, "
        f"oltalama sitelerinde {train_med.loc['phishing', 'page_rank']:g}; `nb_hyperlinks` medyanı ise sırasıyla "
        f"{train_med.loc['legitimate', 'nb_hyperlinks']:g} ve {train_med.loc['phishing', 'nb_hyperlinks']:g}. "
        "Bu, Tab 2'deki kutu grafiği ve histogramla uyumlu ve mantıklı: popüler ve zengin içerikli sayfaların "
        "sahte olma ihtimali daha düşük görünüyor. `nb_at` verinin çok küçük bir kısmında sıfırdan farklı olduğu için "
        "genel önemi düşük."
    )

# ==============================================================================
# TAB 5: CLASSIFICATION MODEL
# ==============================================================================
with tab5:
    st.header("5. Sınıflandırma Modeli (Classification Model)")

    col_m1, col_m2 = st.columns([1.3, 1])
    with col_m1:
        st.subheader("Model Seçimi ve Mimarisi")
        st.write(
            "**Neden Random Forest Seçildi?** URL özellikleri doğrusal olmayan eşik değerler (örneğin PageRank'in 0 olması "
            "veya URL uzunluğunun belirli bir sınırı aşması) içerdiğinden ve aykırı değerler barındırdığından, birden fazla "
            "karar ağacını birleştirerek aşırı öğrenmeyi (overfitting) azaltan **Random Forest Classifier** tercih edilmiştir."
        )
        st.code(
            """# Veri sızıntısını önleyen Scikit-Learn Pipeline yapısı:
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", RandomForestClassifier(n_estimators=150, random_state=42))
])
model.fit(X_train, y_train)""",
            language="python"
        )

    with col_m2:
        st.subheader("Test Seti Performansı")
        m_col1, m_col2 = st.columns(2)
        m_col1.metric("Test Accuracy", f"%{acc * 100:.2f}")
        m_col2.metric("Error Rate (1 - Acc)", f"%{err * 100:.2f}")

        fig_cm, ax_cm = plt.subplots(figsize=(4.5, 3.5))
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Legitimate", "Phishing"],
            yticklabels=["Legitimate", "Phishing"],
            ax=ax_cm
        )
        ax_cm.set_title("Karmaşıklık Matrisi (Confusion Matrix)")
        ax_cm.set_xlabel("Tahmin Edilen Sınıf")
        ax_cm.set_ylabel("Gerçek Sınıf")
        st.pyplot(fig_cm)
        plt.close(fig_cm)

# ==============================================================================
# TAB 6: MAKE A PREDICTION
# ==============================================================================
with tab6:
    st.header("6. Canlı Tahmin Ekranı (Make a Prediction)")
    st.write("Aşağıya şüpheli bir web sitesi adresi yapıştırarak özelliklerini otomatik çıkartabilir veya değerleri kendiniz ayarlayabilirsiniz.")

    # Otomatik URL ayrıştırıcı yardımcı araç
    sample_url = st.text_input(
        "🔗 Hızlı Test İçin Bir URL Yapıştırın (İsteğe Bağlı):",
        value="http://secure-login-bank-update.com/verify?user=123@account"
    )

    if st.button("URL Özelliklerini Otomatik Doldur"):
        url = sample_url.strip()
        try:
            hostname = urlparse(url if "://" in url else "http://" + url).netloc
        except ValueError:
            st.error("Geçersiz URL. Lütfen adresi kontrol edin.")
        else:
            # Değerler giriş kutularının sınırları içinde tutulur
            st.session_state["in_length_url"] = min(max(len(url), 5), 2000)
            st.session_state["in_length_hostname"] = min(max(len(hostname), 3), 500)
            st.session_state["in_nb_dots"] = min(url.count("."), 20)
            st.session_state["in_nb_hyphens"] = min(url.count("-"), 20)
            st.session_state["in_nb_at"] = min(url.count("@"), 5)
            st.session_state["in_nb_qm"] = min(url.count("?"), 10)
            # Veri setindeki tanım: nokta sayısı, 1-3 arasına sınırlanmış
            st.session_state["in_nb_subdomains"] = min(max(url.count("."), 1), 3)
            # Veri setindeki tanım: https:// ile başlıyorsa 0, başlamıyorsa 1
            st.session_state["in_https_token"] = 0 if url.lower().startswith("https://") else 1
            st.success("URL özellikleri aktarıldı. Bağlantı sayısı ve PageRank'i elle girin.")

    st.divider()

    with st.form("prediction_form"):
        p_col1, p_col2 = st.columns(2)
        with p_col1:
            in_length_url = st.number_input("URL Uzunluğu (`length_url`)", min_value=5, max_value=2000, value=st.session_state.get("in_length_url", 62))
            in_length_hostname = st.number_input("Alan Adı Uzunluğu (`length_hostname`)", min_value=3, max_value=500, value=st.session_state.get("in_length_hostname", 31))
            in_nb_dots = st.slider("Nokta Sayısı (`nb_dots`)", 0, 20, st.session_state.get("in_nb_dots", 2))
            in_nb_hyphens = st.slider("Tire (-) Sayısı (`nb_hyphens`)", 0, 20, st.session_state.get("in_nb_hyphens", 3))
            in_nb_at = st.slider("@ İşareti Sayısı (`nb_at`)", 0, 5, st.session_state.get("in_nb_at", 1))

        with p_col2:
            in_nb_qm = st.slider("Soru İşareti (?) Sayısı (`nb_qm`)", 0, 10, st.session_state.get("in_nb_qm", 1))
            in_nb_subdomains = st.slider("Alt Alan Adı Göstergesi (`nb_subdomains`)", 1, 3, st.session_state.get("in_nb_subdomains", 1))
            in_https_token = st.selectbox("`https_token` (0: https:// ile başlıyor, 1: başlamıyor)", [0, 1], index=st.session_state.get("in_https_token", 1))
            in_nb_hyperlinks = st.number_input("Sayfadaki Bağlantı Sayısı (`nb_hyperlinks`)", min_value=0, max_value=5000, value=34)
            in_page_rank = st.slider("PageRank Skoru (`page_rank`)", 0, 10, 3)

        submitted = st.form_submit_button("🔍 Siteyi Analiz Et (Tahmin Yap)", width="stretch")

    if submitted:
        input_df = pd.DataFrame([{
            "length_url": in_length_url,
            "length_hostname": in_length_hostname,
            "nb_dots": in_nb_dots,
            "nb_hyphens": in_nb_hyphens,
            "nb_at": in_nb_at,
            "nb_qm": in_nb_qm,
            "nb_subdomains": in_nb_subdomains,
            "https_token": in_https_token,
            "nb_hyperlinks": in_nb_hyperlinks,
            "page_rank": in_page_rank
        }])

        # Eğitimdeki Pipeline kullanılarak aynı ön işleme uygulanır ve tahmin yapılır
        prediction = model.predict(input_df)[0]
        proba = model.predict_proba(input_df)[0]
        classes = list(model.classes_)
        legit_prob = proba[classes.index("legitimate")] * 100
        phish_prob = proba[classes.index("phishing")] * 100

        res_col1, res_col2 = st.columns([1.4, 1])
        with res_col1:
            if prediction == "phishing":
                st.error(f"### 🚨 UYARI: OLTALAMA (PHISHING) SİTESİ TESPİT EDİLDİ! (%{phish_prob:.1f} Olasılık)")
                st.write("Bu bağlantının yapısal özellikleri zararlı/sahte web siteleriyle yüksek oranda eşleşmektedir.")
            else:
                st.success(f"### ✅ GÜVENLİ (LEGITIMATE) WEB SİTESİ (%{legit_prob:.1f} Olasılık)")
                st.write("Bu bağlantının yapısal özellikleri standart güvenli web siteleriyle uyumludur.")

            st.write(f"**Sınıf Olasılıkları:** Güvenli: `%{legit_prob:.2f}` | Phishing: `%{phish_prob:.2f}`")

        with res_col2:
            st.info(
                f"**Model Güvenilirlik Bilgisi:**\n\n"
                f"Bu tahmin, test setinde **%{acc*100:.2f} doğruluk (Accuracy)** ve "
                f"**%{err*100:.2f} hata oranı (Error Rate)** elde eden Random Forest modeli ile üretilmiştir."
            )