# Data Cleaning ve Wrangling Projesi
## Brezilya E-Ticaret Verisi Analizi

Bu proje, Brezilya e-ticaret verisinin kapsamlı bir data cleaning ve wrangling sürecinden geçirilmesini içerir.

---

## 📋 Proje İçeriği

### 📁 Dosyalar
- **`First_data.csv`** - Orijinal veri seti (113,390 satır, 38 sütun)
- **`cleaned_data.csv`** - Temizlenmiş ve işlenmiş veri
- **`data_cleaning_wrangling.py`** - Ana Python scripti
- **`cleaning_outputs/`** - Analiz sonuçları ve görseller

---

## 🔧 Gerçekleştirilen İşlemler

### 1. ✅ Boş Hücre Kontrolü
- Tüm sütunlarda eksik veri analizi yapıldı
- Eksik veri içeren sütunlar belirlendi ve görselleştirildi
- **Sonuç**: Eksik veri tespit edilmedi (bazı sütunlarda NaN değerler var ancak bunlar veri yapısının doğal parçası)

### 2. 🔄 Veri Tipi Kontrolü ve Düzeltilmesi
- **Tarih sütunları** `datetime` formatına çevrildi:
  - `shipping_limit_date`
  - `order_purchase_timestamp`
  - `order_approved_at`
  - `order_delivered_carrier_date`
  - `order_delivered_customer_date`
  - `order_estimated_delivery_date`

- **Numerik sütunlar** doğru formata çevrildi:
  - Fiyat bilgileri (`price`, `freight_value`, `payment_value`)
  - Ürün özellikleri (ağırlık, boyutlar, fotoğraf sayısı)
  - Ödeme bilgileri (`payment_installments`, `payment_sequential`)

### 3. 🔍 Duplicate Satır Kontrolü
- **Algoritma**: `drop_duplicates(keep='first')`
- Satırlar kaydırılmadan silme yapıldı
- **Sonuç**: 0 duplicate satır bulundu

### 4. 📊 Outlier Tespiti

#### a) IQR (Interquartile Range) Metodu
- 14 sütunda outlier tespit edildi
- En yüksek outlier oranları:
  - `seller_zip_code_prefix`: 15.47%
  - `product_weight_g`: 14.16%
  - `order_item_id`: 12.43%
  - `freight_value`: 10.76%

#### b) Z-Score Metodu (threshold = 3)
- 14 sütunda outlier tespit edildi
- Daha muhafazakar yaklaşım (daha az outlier)
- Z-score dağılım grafikleri oluşturuldu

#### c) Rolling Window Deviants (window = 50)
- 16 sütunda outlier tespit edildi
- Zaman serisi tipi verilerde yerel sapmaları tespit etti

#### 📈 Görselleştirmeler
- **Z-Score dağılım grafikleri** (histogram + threshold çizgileri)
- **Box Plot grafikleri** (outlier görünümü)

### 5. ✔️ Consistency Testleri

Yapılan testler:
1. **Tarih Tutarlılığı**: Onay tarihi < Satın alma tarihi kontrolü
2. **Fiyat Tutarlılığı**: `payment_value = price + freight_value` kontrolü
   - ⚠️ 30,543 kayıtta tutarsızlık bulundu
3. **Negatif Değer Kontrolü**: Fiyat ve ağırlık sütunlarında negatif değer kontrolü
4. **Mantıksal Tutarlılık**: Ürün boyutlarında sıfır değer kontrolü

### 6. 🗺️ Coğrafi Veri Analizi

#### Brezilya Eyalet Kısaltmaları
Veri setinde Brezilya'nın 27 eyaletinden müşteri ve satıcı bilgileri mevcut:

**En Çok Sipariş Veren Eyaletler:**
1. 🥇 SP (São Paulo) - 47,830 sipariş
2. 🥈 RJ (Rio de Janeiro) - 14,651 sipariş
3. 🥉 MG (Minas Gerais) - 13,234 sipariş

**En Çok Satış Yapan Eyaletler:**
1. 🥇 SP (São Paulo) - 80,870 satış
2. 🥈 MG (Minas Gerais) - 8,815 satış
3. 🥉 PR (Paraná) - 8,733 satış

#### 📍 GeoPandas Kullanımı Hakkında

**Mevcut Durum:**
- Eyalet kısaltmaları (AC, AL, AP, AM, BA, CE, vb.) analiz edildi
- Bar grafik ile görselleştirildi

**GeoPandas ile Gelişmiş Haritalama:**
```python
import geopandas as gpd

# Brezilya shapefile yükle
brazil_states = gpd.read_file('brazil_states.shp')

# Veriyi birleştir
merged_data = brazil_states.merge(
    state_statistics, 
    left_on='UF',  # Eyalet kodu sütunu
    right_on='customer_state'
)

# Harita oluştur
merged_data.plot(column='order_count', cmap='YlOrRd', legend=True)
```

**Shapefile Kaynakları:**
- [IBGE - Instituto Brasileiro de Geografia e Estatística](https://www.ibge.gov.br/)
- [Natural Earth Data](https://www.naturalearthdata.com/)
- Alternatif: Plotly ile interaktif haritalar

### 7. 📉 Görsel EDA (Exploratory Data Analysis)

#### Oluşturulan Görseller:

1. **`01_missing_data_analysis.png`** (sadece eksik veri varsa)
   - Eksik veri yüzdeleri

2. **`02_zscore_distributions.png`**
   - Fiyat, navlun, ağırlık gibi değişkenlerin z-score dağılımları
   - Threshold çizgileri (+3, -3)

3. **`03_boxplots.png`**
   - Outlier görünümü
   - Medyan, Q1, Q3 değerleri

4. **`04_geographic_distribution.png`**
   - Eyalet bazında sipariş dağılımı
   - Top 15 eyalet

5. **`05_categorical_eda.png`**
   - Ödeme tipi dağılımı
   - Sipariş durumu dağılımı
   - En popüler ürün kategorileri
   - Zaman içinde sipariş trendi

6. **`06_numeric_distributions.png`**
   - Fiyat, navlun, ağırlık dağılımları
   - Ortalama ve medyan çizgileri

7. **`07_correlation_matrix.png`**
   - Numerik değişkenler arası korelasyon
   - Heatmap görünümü

8. **`08_price_freight_analysis.png`**
   - Fiyat vs Navlun scatter plot
   - Toplam ödeme dağılımı (pie chart)

---

## 📊 Veri Seti İstatistikleri

| Metrik | Değer |
|--------|-------|
| Toplam Satır | 113,390 |
| Toplam Sütun | 38 |
| Benzersiz Ürün Kategorisi | ~70 |
| Zaman Aralığı | 2016-2018 |
| Benzersiz Müşteri Eyaleti | 27 |
| Benzersiz Satıcı Eyaleti | 22 |

---

## 🚀 Nasıl Çalıştırılır?

### Gereksinimler
```bash
pip install pandas numpy matplotlib seaborn scipy
```

### Script'i Çalıştırma
```bash
cd advanced_case
python data_cleaning_wrangling.py
```

### Çıktılar
- `cleaned_data.csv` - Temizlenmiş veri
- `cleaning_outputs/` - Tüm görsel ve raporlar
- `cleaning_outputs/00_summary_report.txt` - Özet rapor

---

## 🎯 Sonuçlar ve Bulgular

### ✅ Başarılı İşlemler
- ✓ Tüm tarih sütunları datetime formatına çevrildi
- ✓ Tüm numerik sütunlar doğru formata çevrildi
- ✓ Duplicate kontrolleri yapıldı
- ✓ 3 farklı metotla outlier tespiti yapıldı
- ✓ Coğrafi analiz tamamlandı
- ✓ 8 adet detaylı görsel oluşturuldu

### ⚠️ Dikkat Edilmesi Gerekenler
1. **Fiyat Tutarsızlığı**: 30,543 kayıtta `payment_value ≠ price + freight_value`
   - Muhtemel sebepler: İndirimler, kuponlar, promosyonlar
   - İş kurallarına göre incelenmeli

2. **Outlierlar**: Özellikle ağırlık ve fiyat sütunlarında yüksek oranda outlier
   - İş mantığına göre gerçek mi yoksa hata mı karar verilmeli

3. **Veri Kalitesi**: Bazı sütunlarda NaN değerler mevcut
   - Ürün detaylarında (fotoğraf sayısı, açıklama uzunluğu)

---

## 📝 Notlar

- Script VSCode'da çalışacak şekilde tasarlanmıştır
- Tüm görselleştirmeler yüksek çözünürlükte (300 dpi) kaydedilmiştir
- Eyalet kısaltmaları Brezilya resmi kodlarıdır
- GeoPandas için ek shapefile gereklidir (opsiyonel)

---

## 📧 İletişim ve Destek

Sorularınız için:
- Script içindeki yorumları inceleyin
- Özet raporu (`00_summary_report.txt`) kontrol edin
- Görselleştirmeleri analiz edin

---

**Proje Durumu**: ✅ Tamamlandı  
**Son Güncelleme**: Kasım 2024  
**Versiyon**: 1.0
