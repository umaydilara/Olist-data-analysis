"""
Data Cleaning ve Wrangling Script
Brezilya E-ticaret Verisi Analizi

Bu script şu işlemleri gerçekleştirir:
1. Boş hücre kontrolü
2. Veri tipi kontrolü ve düzeltme (timestamp -> datetime, numeric -> numeric)
3. Duplicate satır silme (satırlar kaydırılmadan)
4. Outlier tespiti (IQR, Z-score, Rolling Window)
5. Consistency testleri
6. Görsel EDA
7. Coğrafi veri analizi (Brezilya şehirleri)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
from scipy import stats
from datetime import datetime
import os

warnings.filterwarnings('ignore')

# Grafik ayarları
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 10

# Çıktı klasörü oluştur
output_dir = 'cleaning_outputs'
os.makedirs(output_dir, exist_ok=True)

print("="*80)
print("DATA CLEANING VE WRANGLING SÜRECİ BAŞLATILIYOR")
print("="*80)

# ============================================================================
# 1. VERİYİ YÜKLEME
# ============================================================================
print("\n[1/8] Veri Yükleniyor...")
df_original = pd.read_csv('First_data.csv', sep=';')
print(f"✓ Veri yüklendi: {df_original.shape[0]:,} satır, {df_original.shape[1]} sütun")

# Orijinal veriyi sakla
df = df_original.copy()

# ============================================================================
# 2. BOŞ HÜCRE KONTROLÜ
# ============================================================================
print("\n[2/8] Boş Hücre Kontrolü...")
print("-"*80)

missing_data = pd.DataFrame({
    'Sütun': df.columns,
    'Eksik_Sayısı': df.isnull().sum(),
    'Eksik_Yüzdesi': (df.isnull().sum() / len(df) * 100).round(2),
    'Veri_Tipi': df.dtypes
})
missing_data = missing_data[missing_data['Eksik_Sayısı'] > 0].sort_values('Eksik_Sayısı', ascending=False)

if len(missing_data) > 0:
    print(f"⚠ Eksik veri içeren {len(missing_data)} sütun bulundu:\n")
    print(missing_data.to_string(index=False))
    
    # Görselleştirme
    plt.figure(figsize=(12, 6))
    missing_data_sorted = missing_data.sort_values('Eksik_Yüzdesi', ascending=True)
    plt.barh(missing_data_sorted['Sütun'], missing_data_sorted['Eksik_Yüzdesi'], color='coral')
    plt.xlabel('Eksik Veri Yüzdesi (%)')
    plt.title('Sütunlara Göre Eksik Veri Analizi')
    plt.tight_layout()
    plt.savefig(f'{output_dir}/01_missing_data_analysis.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"\n✓ Görsel kaydedildi: {output_dir}/01_missing_data_analysis.png")
else:
    print("✓ Eksik veri bulunamadı!")

# ============================================================================
# 3. VERİ TİPİ KONTROLÜ VE DÜZELTİLMESİ
# ============================================================================
print("\n[3/8] Veri Tipi Kontrolü ve Düzeltilmesi...")
print("-"*80)

# Tarih sütunlarını belirle
date_columns = [
    'shipping_limit_date',
    'order_purchase_timestamp',
    'order_approved_at',
    'order_delivered_carrier_date',
    'order_delivered_customer_date',
    'order_estimated_delivery_date'
]

# Datetime'a çevir
for col in date_columns:
    if col in df.columns:
        try:
            df[col] = pd.to_datetime(df[col], errors='coerce')
            print(f"✓ {col} -> datetime")
        except Exception as e:
            print(f"✗ {col} dönüştürülemedi: {e}")

# Numerik sütunları belirle ve kontrol et
numeric_columns = [
    'order_item_id', 'customer_zip_code_prefix', 'product_name_lenght',
    'product_description_lenght', 'product_photos_qty', 'product_weight_g',
    'product_length_cm', 'product_height_cm', 'product_width_cm',
    'seller_zip_code_prefix', 'payment_sequential', 'payment_installments',
    'price', 'freight_value', 'payment_value', 'day_of_purchase',
    'month_of_purchase', 'year_of_purchase'
]

for col in numeric_columns:
    if col in df.columns:
        try:
            df[col] = pd.to_numeric(df[col], errors='coerce')
            print(f"✓ {col} -> numeric")
        except Exception as e:
            print(f"✗ {col} dönüştürülemedi: {e}")

print("\n✓ Veri tipleri düzeltildi")

# ============================================================================
# 4. DUPLICATE SATIRLARIN SİLİNMESİ (SATIRLAR KAYDIRILMADAN)
# ============================================================================
print("\n[4/8] Duplicate Satırların Kontrolü ve Silinmesi...")
print("-"*80)

# Duplicate kontrolü
duplicate_count_before = df.duplicated().sum()
print(f"Duplicate satır sayısı: {duplicate_count_before:,}")

if duplicate_count_before > 0:
    # Duplicate satırları bul
    duplicate_mask = df.duplicated(keep='first')
    duplicate_indices = df[duplicate_mask].index.tolist()
    
    print(f"⚠ {duplicate_count_before:,} duplicate satır bulundu")
    print(f"Silinen satır indeksleri (ilk 20): {duplicate_indices[:20]}")
    
    # Duplicate'leri sil (keep='first' ile ilk karşılaşmayı tut)
    df = df.drop_duplicates(keep='first').reset_index(drop=True)
    
    print(f"✓ Duplicate satırlar silindi")
    print(f"Yeni veri boyutu: {df.shape[0]:,} satır")
else:
    print("✓ Duplicate satır bulunamadı")

# ============================================================================
# 5. OUTLIER TESPİTİ
# ============================================================================
print("\n[5/8] Outlier Tespiti...")
print("-"*80)

# Numerik sütunları belirle (tarih ve kategorik hariç)
numeric_cols_for_outliers = df.select_dtypes(include=[np.number]).columns.tolist()

# Outlier tespit sonuçları
outlier_results = {}

print("\n5.1. IQR Metodu ile Outlier Tespiti:")
print("-"*40)

def detect_outliers_iqr(data, column):
    """IQR metodu ile outlier tespiti"""
    Q1 = data[column].quantile(0.25)
    Q3 = data[column].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    outliers = data[(data[column] < lower_bound) | (data[column] > upper_bound)]
    return outliers, lower_bound, upper_bound

iqr_outliers = {}
for col in numeric_cols_for_outliers:
    if df[col].notna().sum() > 0:
        outliers, lower, upper = detect_outliers_iqr(df, col)
        if len(outliers) > 0:
            iqr_outliers[col] = {
                'count': len(outliers),
                'percentage': (len(outliers) / len(df)) * 100,
                'lower_bound': lower,
                'upper_bound': upper
            }
            print(f"{col}: {len(outliers):,} outlier ({iqr_outliers[col]['percentage']:.2f}%)")

outlier_results['IQR'] = iqr_outliers

# Z-Score Metodu
print("\n5.2. Z-Score Metodu ile Outlier Tespiti (threshold=3):")
print("-"*40)

def detect_outliers_zscore(data, column, threshold=3):
    """Z-Score metodu ile outlier tespiti"""
    if data[column].notna().sum() == 0:
        return pd.DataFrame(), []
    
    z_scores = np.abs(stats.zscore(data[column].dropna()))
    outlier_indices = np.where(z_scores > threshold)[0]
    outliers = data[column].dropna().iloc[outlier_indices]
    return outliers, z_scores

zscore_outliers = {}
zscore_data = {}

for col in numeric_cols_for_outliers:
    if df[col].notna().sum() > 0:
        outliers, z_scores = detect_outliers_zscore(df, col, threshold=3)
        if len(outliers) > 0:
            zscore_outliers[col] = {
                'count': len(outliers),
                'percentage': (len(outliers) / df[col].notna().sum()) * 100
            }
            zscore_data[col] = z_scores
            print(f"{col}: {len(outliers):,} outlier ({zscore_outliers[col]['percentage']:.2f}%)")

outlier_results['Z-Score'] = zscore_outliers

# Rolling Window Deviants
print("\n5.3. Rolling Window Deviants Tespiti (window=50):")
print("-"*40)

def detect_rolling_outliers(data, column, window=50, std_threshold=3):
    """Rolling window ile outlier tespiti"""
    if data[column].notna().sum() < window:
        return pd.DataFrame()
    
    rolling_mean = data[column].rolling(window=window, center=True).mean()
    rolling_std = data[column].rolling(window=window, center=True).std()
    
    outlier_mask = np.abs(data[column] - rolling_mean) > (std_threshold * rolling_std)
    outliers = data[outlier_mask]
    return outliers

rolling_outliers = {}
for col in numeric_cols_for_outliers:
    if df[col].notna().sum() > 50:
        outliers = detect_rolling_outliers(df, col, window=50, std_threshold=3)
        if len(outliers) > 0:
            rolling_outliers[col] = {
                'count': len(outliers),
                'percentage': (len(outliers) / df[col].notna().sum()) * 100
            }
            print(f"{col}: {len(outliers):,} outlier ({rolling_outliers[col]['percentage']:.2f}%)")

outlier_results['Rolling_Window'] = rolling_outliers

# ============================================================================
# OUTLIER GÖRSELLEŞTİRME
# ============================================================================
print("\n5.4. Outlier Görselleştirmeleri Oluşturuluyor...")

# Önemli numerik sütunları seç (görselleştirme için)
important_numeric_cols = ['price', 'freight_value', 'payment_value', 
                          'product_weight_g', 'payment_installments']
important_numeric_cols = [col for col in important_numeric_cols if col in df.columns]

# Z-Score Dağılım Grafikleri
if len(important_numeric_cols) > 0:
    fig, axes = plt.subplots(len(important_numeric_cols), 1, figsize=(14, 4*len(important_numeric_cols)))
    if len(important_numeric_cols) == 1:
        axes = [axes]
    
    for idx, col in enumerate(important_numeric_cols):
        if col in zscore_data:
            axes[idx].hist(zscore_data[col], bins=50, color='skyblue', edgecolor='black', alpha=0.7)
            axes[idx].axvline(x=3, color='red', linestyle='--', linewidth=2, label='Threshold (±3)')
            axes[idx].axvline(x=-3, color='red', linestyle='--', linewidth=2)
            axes[idx].set_xlabel('Z-Score')
            axes[idx].set_ylabel('Frekans')
            axes[idx].set_title(f'{col} - Z-Score Dağılımı')
            axes[idx].legend()
            axes[idx].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/02_zscore_distributions.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Z-Score dağılımları: {output_dir}/02_zscore_distributions.png")

# Box Plot Görselleştirmeleri
if len(important_numeric_cols) > 0:
    fig, axes = plt.subplots(len(important_numeric_cols), 1, figsize=(14, 4*len(important_numeric_cols)))
    if len(important_numeric_cols) == 1:
        axes = [axes]
    
    for idx, col in enumerate(important_numeric_cols):
        data_to_plot = df[col].dropna()
        axes[idx].boxplot(data_to_plot, vert=False, patch_artist=True,
                          boxprops=dict(facecolor='lightblue', alpha=0.7),
                          medianprops=dict(color='red', linewidth=2),
                          whiskerprops=dict(color='blue', linewidth=1.5),
                          capprops=dict(color='blue', linewidth=1.5))
        axes[idx].set_xlabel(col)
        axes[idx].set_title(f'{col} - Box Plot (Outlier Görünümü)')
        axes[idx].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/03_boxplots.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Box Plot görselleri: {output_dir}/03_boxplots.png")

# ============================================================================
# 6. CONSISTENCY TESTLERİ
# ============================================================================
print("\n[6/8] Consistency Testleri...")
print("-"*80)

consistency_issues = []

# Test 1: Tarih tutarlılığı
if 'order_purchase_timestamp' in df.columns and 'order_approved_at' in df.columns:
    invalid_dates = df[df['order_approved_at'] < df['order_purchase_timestamp']]
    if len(invalid_dates) > 0:
        consistency_issues.append({
            'Test': 'Tarih Tutarlılığı',
            'Sorun': 'Onay tarihi, satın alma tarihinden önce',
            'Sayı': len(invalid_dates)
        })
        print(f"⚠ {len(invalid_dates)} siparişte onay tarihi satın alma tarihinden önce")

# Test 2: Fiyat tutarlılığı
if 'price' in df.columns and 'payment_value' in df.columns:
    # payment_value genellikle price + freight_value olmalı
    tolerance = 0.01
    if 'freight_value' in df.columns:
        expected_payment = df['price'] + df['freight_value']
        price_inconsistency = df[np.abs(df['payment_value'] - expected_payment) > tolerance]
        if len(price_inconsistency) > 0:
            consistency_issues.append({
                'Test': 'Fiyat Tutarlılığı',
                'Sorun': 'payment_value != price + freight_value',
                'Sayı': len(price_inconsistency)
            })
            print(f"⚠ {len(price_inconsistency)} kayıtta fiyat tutarsızlığı var")

# Test 3: Negatif değer kontrolü
negative_checks = ['price', 'freight_value', 'payment_value', 'product_weight_g']
for col in negative_checks:
    if col in df.columns:
        negative_count = (df[col] < 0).sum()
        if negative_count > 0:
            consistency_issues.append({
                'Test': 'Negatif Değer Kontrolü',
                'Sorun': f'{col} sütununda negatif değer',
                'Sayı': negative_count
            })
            print(f"⚠ {col}: {negative_count} negatif değer bulundu")

# Test 4: Mantıksal tutarlılık (ürün boyutları)
dimension_cols = ['product_length_cm', 'product_height_cm', 'product_width_cm']
if all(col in df.columns for col in dimension_cols):
    zero_dimensions = df[(df['product_length_cm'] == 0) | 
                         (df['product_height_cm'] == 0) | 
                         (df['product_width_cm'] == 0)]
    if len(zero_dimensions) > 0:
        consistency_issues.append({
            'Test': 'Ürün Boyut Tutarlılığı',
            'Sorun': 'Sıfır boyutlu ürün',
            'Sayı': len(zero_dimensions)
        })
        print(f"⚠ {len(zero_dimensions)} üründe sıfır boyut değeri var")

if len(consistency_issues) == 0:
    print("✓ Consistency testi başarılı! Tutarsızlık bulunamadı.")
else:
    print(f"\n⚠ Toplam {len(consistency_issues)} tutarsızlık tespit edildi")
    consistency_df = pd.DataFrame(consistency_issues)
    print("\n" + consistency_df.to_string(index=False))

# ============================================================================
# 7. COĞRAFİ VERİ ANALİZİ (Brezilya Eyaletleri)
# ============================================================================
print("\n[7/8] Coğrafi Veri Analizi (Brezilya Eyaletleri)...")
print("-"*80)

# Brezilya eyalet kısaltmaları ve tam isimleri
brazil_states = {
    'AC': 'Acre', 'AL': 'Alagoas', 'AP': 'Amapá', 'AM': 'Amazonas',
    'BA': 'Bahia', 'CE': 'Ceará', 'DF': 'Distrito Federal', 'ES': 'Espírito Santo',
    'GO': 'Goiás', 'MA': 'Maranhão', 'MT': 'Mato Grosso', 'MS': 'Mato Grosso do Sul',
    'MG': 'Minas Gerais', 'PA': 'Pará', 'PB': 'Paraíba', 'PR': 'Paraná',
    'PE': 'Pernambuco', 'PI': 'Piauí', 'RJ': 'Rio de Janeiro', 'RN': 'Rio Grande do Norte',
    'RS': 'Rio Grande do Sul', 'RO': 'Rondônia', 'RR': 'Roraima', 'SC': 'Santa Catarina',
    'SP': 'São Paulo', 'SE': 'Sergipe', 'TO': 'Tocantins'
}

if 'customer_state' in df.columns:
    # Müşteri eyalet dağılımı
    customer_state_dist = df['customer_state'].value_counts()
    print("\nMüşteri Eyalet Dağılımı (İlk 10):")
    for state, count in customer_state_dist.head(10).items():
        state_name = brazil_states.get(state, 'Bilinmeyen')
        print(f"  {state} ({state_name}): {count:,} sipariş")
    
    # Görselleştirme
    plt.figure(figsize=(14, 8))
    top_states = customer_state_dist.head(15)
    colors = plt.cm.viridis(np.linspace(0, 1, len(top_states)))
    bars = plt.bar(range(len(top_states)), top_states.values, color=colors)
    plt.xticks(range(len(top_states)), top_states.index, rotation=0)
    plt.xlabel('Eyalet Kodu')
    plt.ylabel('Sipariş Sayısı')
    plt.title('En Çok Sipariş Veren 15 Eyalet')
    plt.grid(True, alpha=0.3, axis='y')
    
    # Değerleri bar'ların üstüne ekle
    for i, bar in enumerate(bars):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{int(height):,}',
                ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/04_geographic_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"\n✓ Coğrafi dağılım görseli: {output_dir}/04_geographic_distribution.png")

if 'seller_state' in df.columns:
    seller_state_dist = df['seller_state'].value_counts()
    print("\nSatıcı Eyalet Dağılımı (İlk 10):")
    for state, count in seller_state_dist.head(10).items():
        state_name = brazil_states.get(state, 'Bilinmeyen')
        print(f"  {state} ({state_name}): {count:,} satış")

# NOT: GeoPandas için shapefile gereklidir
print("\n📝 NOT: GeoPandas ile detaylı harita görselleştirmesi için")
print("   Brezilya shapefile'ı gereklidir. Bu data cleaning scriptinde")
print("   eyalet kodları analiz edilmiş ve görselleştirilmiştir.")

# ============================================================================
# 8. GÖRSEL EDA (Exploratory Data Analysis)
# ============================================================================
print("\n[8/8] Görsel EDA Oluşturuluyor...")
print("-"*80)

# 8.1 Genel İstatistikler
print("\nGenel İstatistikler:")
print(df.describe())

# 8.2 Kategorik Değişken Dağılımları
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

if 'payment_type' in df.columns:
    payment_dist = df['payment_type'].value_counts()
    axes[0, 0].bar(payment_dist.index, payment_dist.values, color='teal', alpha=0.7)
    axes[0, 0].set_title('Ödeme Tipi Dağılımı', fontsize=12, fontweight='bold')
    axes[0, 0].set_xlabel('Ödeme Tipi')
    axes[0, 0].set_ylabel('Sipariş Sayısı')
    axes[0, 0].tick_params(axis='x', rotation=45)
    for i, v in enumerate(payment_dist.values):
        axes[0, 0].text(i, v, f'{v:,}', ha='center', va='bottom')

if 'order_status' in df.columns:
    status_dist = df['order_status'].value_counts()
    axes[0, 1].bar(status_dist.index, status_dist.values, color='coral', alpha=0.7)
    axes[0, 1].set_title('Sipariş Durumu Dağılımı', fontsize=12, fontweight='bold')
    axes[0, 1].set_xlabel('Sipariş Durumu')
    axes[0, 1].set_ylabel('Sipariş Sayısı')
    axes[0, 1].tick_params(axis='x', rotation=45)
    for i, v in enumerate(status_dist.values):
        axes[0, 1].text(i, v, f'{v:,}', ha='center', va='bottom')

if 'product_category_name' in df.columns:
    category_dist = df['product_category_name'].value_counts().head(10)
    axes[1, 0].barh(range(len(category_dist)), category_dist.values, color='skyblue', alpha=0.7)
    axes[1, 0].set_yticks(range(len(category_dist)))
    axes[1, 0].set_yticklabels(category_dist.index, fontsize=9)
    axes[1, 0].set_title('En Popüler 10 Ürün Kategorisi', fontsize=12, fontweight='bold')
    axes[1, 0].set_xlabel('Sipariş Sayısı')
    axes[1, 0].invert_yaxis()

if 'year_of_purchase' in df.columns and 'month_of_purchase' in df.columns:
    monthly_orders = df.groupby(['year_of_purchase', 'month_of_purchase']).size().reset_index(name='count')
    monthly_orders['period'] = monthly_orders['year_of_purchase'].astype(str) + '-' + monthly_orders['month_of_purchase'].astype(str).str.zfill(2)
    axes[1, 1].plot(range(len(monthly_orders)), monthly_orders['count'], marker='o', color='green', linewidth=2)
    axes[1, 1].set_title('Zaman İçinde Sipariş Trendi', fontsize=12, fontweight='bold')
    axes[1, 1].set_xlabel('Dönem')
    axes[1, 1].set_ylabel('Sipariş Sayısı')
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].tick_params(axis='x', rotation=45, labelsize=8)
    # X ekseninde her 5. değeri göster
    tick_positions = range(0, len(monthly_orders), max(1, len(monthly_orders)//10))
    axes[1, 1].set_xticks(tick_positions)
    axes[1, 1].set_xticklabels([monthly_orders['period'].iloc[i] for i in tick_positions])

plt.tight_layout()
plt.savefig(f'{output_dir}/05_categorical_eda.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"✓ Kategorik EDA: {output_dir}/05_categorical_eda.png")

# 8.3 Numerik Değişken Dağılımları ve Korelasyon
important_numeric = ['price', 'freight_value', 'payment_value', 'product_weight_g', 
                     'payment_installments', 'product_photos_qty']
important_numeric = [col for col in important_numeric if col in df.columns]

if len(important_numeric) > 0:
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()
    
    for idx, col in enumerate(important_numeric):
        if idx < 6:
            data_to_plot = df[col].dropna()
            axes[idx].hist(data_to_plot, bins=50, color='mediumpurple', alpha=0.7, edgecolor='black')
            axes[idx].set_title(f'{col} Dağılımı', fontsize=11, fontweight='bold')
            axes[idx].set_xlabel(col)
            axes[idx].set_ylabel('Frekans')
            axes[idx].grid(True, alpha=0.3)
            
            # İstatistikleri ekle
            mean_val = data_to_plot.mean()
            median_val = data_to_plot.median()
            axes[idx].axvline(mean_val, color='red', linestyle='--', linewidth=2, label=f'Ortalama: {mean_val:.2f}')
            axes[idx].axvline(median_val, color='blue', linestyle='--', linewidth=2, label=f'Medyan: {median_val:.2f}')
            axes[idx].legend(fontsize=8)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/06_numeric_distributions.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Numerik dağılımlar: {output_dir}/06_numeric_distributions.png")

# 8.4 Korelasyon Matrisi
if len(important_numeric) > 1:
    correlation_matrix = df[important_numeric].corr()
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0,
                square=True, linewidths=1, cbar_kws={"shrink": 0.8},
                fmt='.2f', vmin=-1, vmax=1)
    plt.title('Numerik Değişkenler Korelasyon Matrisi', fontsize=14, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig(f'{output_dir}/07_correlation_matrix.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Korelasyon matrisi: {output_dir}/07_correlation_matrix.png")

# 8.5 Fiyat ve Navlun Analizi
if 'price' in df.columns and 'freight_value' in df.columns:
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Scatter plot
    sample_size = min(10000, len(df))
    sample_df = df.sample(n=sample_size, random_state=42)
    axes[0].scatter(sample_df['price'], sample_df['freight_value'], 
                   alpha=0.5, s=10, c='darkblue')
    axes[0].set_xlabel('Fiyat')
    axes[0].set_ylabel('Navlun Değeri')
    axes[0].set_title('Fiyat vs Navlun İlişkisi', fontsize=12, fontweight='bold')
    axes[0].grid(True, alpha=0.3)
    
    # Pie chart - Ödeme dağılımı
    if 'payment_value' in df.columns:
        total_price = df['price'].sum()
        total_freight = df['freight_value'].sum()
        
        sizes = [total_price, total_freight]
        labels = ['Ürün Fiyatı', 'Navlun']
        colors = ['#ff9999', '#66b3ff']
        explode = (0.05, 0)
        
        axes[1].pie(sizes, explode=explode, labels=labels, colors=colors,
                   autopct='%1.1f%%', shadow=True, startangle=90)
        axes[1].set_title('Toplam Ödeme Dağılımı', fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/08_price_freight_analysis.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Fiyat-Navlun analizi: {output_dir}/08_price_freight_analysis.png")

# ============================================================================
# ÖZET RAPOR
# ============================================================================
print("\n" + "="*80)
print("DATA CLEANING VE WRANGLING TAMAMLANDI")
print("="*80)

summary_report = f"""
ÖZET RAPOR
{'='*80}

1. VERİ SETİ BİLGİLERİ:
   - Orijinal Satır Sayısı: {df_original.shape[0]:,}
   - Temizlenmiş Satır Sayısı: {df.shape[0]:,}
   - Sütun Sayısı: {df.shape[1]}
   - Silinen Duplicate Satır: {duplicate_count_before:,}

2. EKSİK VERİ:
   - Eksik veri içeren sütun sayısı: {len(missing_data)}
   - Toplam eksik hücre: {df.isnull().sum().sum():,}

3. OUTLIER TESPİTİ:
   IQR Metodu:
   - Toplam {len(iqr_outliers)} sütunda outlier tespit edildi
   
   Z-Score Metodu (threshold=3):
   - Toplam {len(zscore_outliers)} sütunda outlier tespit edildi
   
   Rolling Window:
   - Toplam {len(rolling_outliers)} sütunda outlier tespit edildi

4. CONSISTENCY:
   - Tespit edilen tutarsızlık sayısı: {len(consistency_issues)}

5. COĞRAFİ ANALİZ:
   - Benzersiz müşteri eyaleti: {df['customer_state'].nunique() if 'customer_state' in df.columns else 'N/A'}
   - Benzersiz satıcı eyaleti: {df['seller_state'].nunique() if 'seller_state' in df.columns else 'N/A'}

6. OLUŞTURULAN GÖRSELLER:
   - {output_dir}/ klasöründe 8 adet görsel oluşturuldu
   
7. TEMİZLENMİŞ VERİ:
   - cleaned_data.csv olarak kaydedilecek

{'='*80}
"""

print(summary_report)

# Özet raporu dosyaya kaydet
with open(f'{output_dir}/00_summary_report.txt', 'w', encoding='utf-8') as f:
    f.write(summary_report)

# Temizlenmiş veriyi kaydet
output_file = 'cleaned_data.csv'
df.to_csv(output_file, sep=';', index=False)
print(f"\n✓ Temizlenmiş veri kaydedildi: {output_file}")
print(f"✓ Özet rapor kaydedildi: {output_dir}/00_summary_report.txt")

print("\n" + "="*80)
print("TÜM İŞLEMLER BAŞARIYLA TAMAMLANDI!")
print("="*80)
print(f"\nÇıktılar '{output_dir}/' klasöründe bulunabilir.")
print("Temizlenmiş veri: cleaned_data.csv")
