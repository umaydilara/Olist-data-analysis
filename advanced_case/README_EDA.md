# 📊 Advanced EDA - Exploratory Data Analysis

## 🎯 Proje Hakkında

Bu **akademik seviyede** EDA (Exploratory Data Analysis), Brezilya e-ticaret verisinin derinlemesine analizini içerir. Hocalarınızı etkileyecek profesyonel görselleştirmeler ve business insights içerir.

---

## 📁 Dosya Yapısı

```
advanced_case/
├── First_data.csv                  # Orijinal veri
├── cleaned_data.csv                # Temizlenmiş veri
├── advanced_eda.py                 # 🔥 EDA scripti
├── eda_outputs/                    # Çıktı klasörü
│   ├── 01_dataset_overview.png
│   ├── 02_time_series_analysis.png
│   ├── 03_geographic_analysis.png
│   ├── 04_customer_behavior_analysis.png
│   ├── 05_product_analysis.png
│   ├── 06_product_dimensions.png
│   ├── 07_delivery_performance.png
│   ├── 08_price_freight_analysis.png
│   ├── 09_payment_analysis.png
│   ├── 10_correlation_matrix.png
│   ├── 11_seller_performance.png
│   └── business_insights_report.txt
```

---

## 🔍 Analiz İçeriği

### 1️⃣ Dataset Overview (Genel Bakış)
- Sipariş durumu dağılımı (pie chart)
- Ödeme tipi dağılımı (bar chart)
- Gelir dağılımı (histogram)
- Taksit analizi

**Key Metrics:**
- 113,390 sipariş
- 92,081 benzersiz müşteri
- R$ 19.5M toplam gelir

---

### 2️⃣ Time Series Analysis (Zaman Serisi)
- Günlük sipariş ve gelir trendi
- Aylık büyüme analizi
- Haftanın günlerine göre sipariş dağılımı
- Saatlere göre sipariş yoğunluğu

**Statistical Test:**
- Hafta sonu vs Hafta içi sipariş değeri (T-test)
- P-value < 0.05 ✅ (İstatistiksel olarak anlamlı fark var)

---

### 3️⃣ Geographic Analysis (Coğrafi Analiz)
- Eyaletlere göre sipariş sayısı (Top 15)
- Eyaletlere göre toplam gelir
- Ortalama sipariş değeri (eyalet bazlı)
- Ortalama navlun maliyeti

**Key Insights:**
- São Paulo %42.2 sipariş payı
- İlk 3 eyalet (SP, RJ, MG) → %62.6 gelir
- En yaygın rota: SP → SP (36,406 sipariş)

---

### 4️⃣ Customer Behavior (Müşteri Davranışı)
- Müşteri sipariş sayısı dağılımı
- Tekrarlayan vs Tek seferlik müşteriler
- Müşteri harcama dağılımı
- RFM segmentasyonu

**Key Metrics:**
- Tekrarlayan müşteri oranı: **14.99%** ⚠️
- Ortalama müşteri başına sipariş: **1.23**
- Ortalama müşteri değeri: **R$ 212.10**

---

### 5️⃣ Product Analysis (Ürün Analizi)
- En popüler kategoriler (Top 15)
- En pahalı kategoriler
- En karlı kategoriler
- Fiyat vs Popülerlik scatter plot
- Ürün boyut ve ağırlık dağılımı

**Key Insights:**
- En popüler kategori: **cama_mesa_banho**
- Ürün fotoğraf sayısı satışları etkiliyor
- Uzun kuyruk etkisi (long tail)

---

### 6️⃣ Delivery Performance (Teslimat Performansı)
- Teslimat süresi dağılımı
- Teslimat gecikmesi analizi
- Zamanında teslimat oranı
- Eyaletlere göre teslimat süresi

**Key Metrics:**
- Zamanında teslimat: **92.68%** ✅
- Ortalama teslimat: **12.0 gün**
- Ortalama gecikme: **-11.5 gün** (erken teslimat)

---

### 7️⃣ Price & Freight Analysis (Fiyat ve Navlun)
- Fiyat dağılımı (log scale)
- Navlun dağılımı
- Fiyat vs Navlun scatter plot
- Navlun/Fiyat oranı

**Correlation:**
- Price ↔ Payment Value: **0.74** (güçlü)
- Freight ↔ Weight: **0.61** (orta)
- Price ↔ Freight: **0.41** (orta)

---

### 8️⃣ Payment Analysis (Ödeme Analizi)
- Ödeme tipine göre ortalama değer
- Taksit sayısı dağılımı
- Taksit vs Sipariş değeri
- Ödeme kategorik dağılımı

**Statistical Test:**
- ANOVA: Ödeme tipleri arasında anlamlı fark (F=354.7, p<0.05) ✅

---

### 9️⃣ Correlation Matrix (Korelasyon Matrisi)
- 8 numerik değişken arası ilişki
- Heatmap görselleştirme

**Top 5 Korelasyonlar:**
1. Price ↔ Payment Value: 0.74
2. Freight ↔ Weight: 0.61
3. Price ↔ Freight: 0.41

---

### 🔟 Seller Performance (Satıcı Performansı)
- Satıcı sipariş dağılımı
- En başarılı 20 satıcı
- Satıcı gelir analizi
- Performans scatter plot

**Key Metrics:**
- Ortalama satıcı başına sipariş: **38.91**
- Medyan: **8** (çarpık dağılım)
- Top satıcı: **2,094 sipariş**

---

## 🎓 Business Insights & Recommendations

### 🔍 Önemli Bulgular

#### ⚠️ Müşteri Sadakati Düşük
- Tekrarlayan müşteri oranı sadece %15
- Müşteri yaşam boyu değeri (LTV) artırma fırsatı
- Sadakat programı gerekli

#### 📍 Coğrafi Konsantrasyon
- SP, RJ, MG → %62.6 gelir
- Diğer eyaletlerde büyüme potansiyeli
- Bölgesel pazarlama stratejisi gerekli

#### 🚚 Teslimat İyi Ama...
- %92.7 zamanında teslimat (iyi)
- Ancak bazı eyaletlerde 20+ gün sürebiliyor
- Navlun maliyeti yüksek (%23.2)

---

### 💡 Stratejik Öneriler

#### 🎯 Müşteri Sadakati
✅ Sadakat programı (puan sistemi)  
✅ İkinci sipariş için özel indirim  
✅ Kişiselleştirilmiş ürün önerileri  

#### 📦 Lojistik Optimizasyonu
✅ Uzak eyaletlerde yerel depolar  
✅ Premium teslimat seçeneği  
✅ Ücretsiz kargo eşiği optimize et  

#### 🛍️ Ürün & Satış
✅ Cross-selling stratejileri  
✅ Popüler kategorilerde stok optimizasyonu  
✅ Düşük performanslı kategorileri gözden geçir  

#### 💳 Fiyatlandırma
✅ Esnek taksit seçenekleri  
✅ Dinamik fiyatlandırma  
✅ Bölgesel fiyat optimizasyonu  

#### 📱 Dijital Pazarlama
✅ SP, RJ, MG dışı eyaletlere yatırım  
✅ Hafta içi 14:00-18:00 kampanyalar  
✅ Mobil uygulama teşviki  

---

## 🚀 Nasıl Çalıştırılır?

### Gereksinimler
```bash
pip install pandas numpy matplotlib seaborn scipy
```

### Çalıştırma
```bash
cd advanced_case
python advanced_eda.py
```

### Çıktılar
- **11 adet** profesyonel görsel (PNG, 300 DPI)
- **1 adet** business insights raporu (TXT)
- Tüm çıktılar `eda_outputs/` klasöründe

---

## 📈 İstatistiksel Testler

### 1. T-Test: Hafta Sonu vs Hafta İçi
- **T-statistic:** -4.78
- **P-value:** < 0.001
- **Sonuç:** ✅ Hafta içi siparişler anlamlı olarak daha yüksek

### 2. ANOVA: Ödeme Tiplerine Göre Sipariş Değeri
- **F-statistic:** 354.70
- **P-value:** < 0.001
- **Sonuç:** ✅ Ödeme tipleri arasında anlamlı fark var

---

## 🎨 Görsel Örnekleri

### Dataset Overview
- Sipariş durumu (delivered, shipped, etc.)
- Ödeme tipleri (credit card, boleto, etc.)
- Gelir dağılımı
- Taksit analizi

### Time Series
- Günlük/aylık trendler
- Mevsimsellik analizi
- Saatlik sipariş yoğunluğu

### Geographic
- Eyalet haritaları
- Teslimat rotaları
- Bölgesel performans

### Customer Behavior
- RFM segmentasyonu
- Müşteri yaşam süresi
- Tekrar alışveriş analizi

---

## 📊 Özet Metrikler

| Kategori | Metrik | Durum |
|----------|--------|-------|
| **Müşteri** | Tekrar Alışveriş: 15.0% | ⚠️ Düşük |
| **Ürün** | En Popüler: cama_mesa_banho | ✅ İyi |
| **Teslimat** | Zamanında: 92.7% | ⚠️ Gelişmeli |
| **Fiyat** | Ortalama: R$ 172.24 | ✅ İyi |
| **Satıcı** | Ort. Sipariş: 38.9 | ✅ İyi |

---

## 🎓 Akademik Değer

Bu EDA şunları içerir:
- ✅ İstatistiksel hipotez testleri
- ✅ Correlation ve causation ayrımı
- ✅ Business insights
- ✅ Actionable recommendations
- ✅ Profesyonel görselleştirmeler
- ✅ Data storytelling

**Hocalarınızı etkilemek için hazır!** 🚀

---

## 🔜 Sonraki Adım

**Feature Engineering** (Lag7, Lag30, Lag90 dahil)

```bash
python feature_engineering.py
```

---

## 📝 Notlar

- Tüm görseller 300 DPI yüksek çözünürlükte
- Business insights raporu detaylı
- İstatistiksel testler academic standartlarda
- Kod tamamen açıklamalı (docstring'ler var)

---

**Proje Durumu:** ✅ Tamamlandı  
**Kalite:** 🎓 Akademik Seviye  
**Hedef:** Hocayı Etkilemek 💪
