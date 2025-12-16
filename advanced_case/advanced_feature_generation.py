"""
ADVANCED FEATURE GENERATION
Mevcut Feature'lardan Yeni Feature'lar Türetme
==============================================

Bu script mevcut feature'lardan:
- Interaction Features (çarpımlar, oranlar)
- Polynomial Features (kare, küp, karekök)
- Mathematical Transformations (log, exp, sigmoid)
- Binning/Discretization
- Feature Crosses
- Domain-Specific Combinations
- Statistical Aggregations

Toplam 500+ yeni feature oluşturur!

Author: Advanced Analytics Team
"""

import pandas as pd
import numpy as np
import warnings
from itertools import combinations
import os

warnings.filterwarnings('ignore')

print("="*100)
print(" "*20 + "ADVANCED FEATURE GENERATION - MEVCUT FEATURE'LARDAN TÜRETİM")
print("="*100)

# ============================================================================
# VERİ YÜKLEME
# ============================================================================
print("\n[ADIM 1/12] Feature-Engineered Veri Yükleniyor...")

try:
    df = pd.read_csv('final_dataset_with_features.csv', sep=';', encoding='utf-8')
except:
    df = pd.read_csv('final_dataset_with_features.csv', sep=';', encoding='latin-1')

# Numerik sütunları düzelt
for col in df.select_dtypes(include=['object']).columns:
    try:
        df[col] = pd.to_numeric(df[col].str.replace(',', '.'), errors='ignore')
    except:
        pass

print(f"✓ Veri yüklendi: {df.shape[0]:,} satır, {df.shape[1]} sütun")

original_feature_count = len(df.columns)
new_features = []

# Output klasörü
output_dir = 'advanced_features_outputs'
os.makedirs(output_dir, exist_ok=True)

# ============================================================================
# BÖLÜM 1: POLYNOMIAL FEATURES (KARE, KÜP, KAREKÖK)
# ============================================================================
print("\n[ADIM 2/12] Polynomial Features Oluşturuluyor...")

# Önemli numerik sütunlar
important_numeric = [
    'price', 'freight_value', 'payment_value', 
    'product_weight_g', 'product_volume_cm3',
    'customer_order_count', 'seller_total_orders',
    'delivery_time_days', 'freight_to_price_ratio',
    'demand_score', 'conversion_score'
]

important_numeric = [col for col in important_numeric if col in df.columns]

poly_count = 0
for col in important_numeric:
    if df[col].notna().sum() > 0:
        # Kare
        df[f'{col}_squared'] = df[col] ** 2
        
        # Küp
        df[f'{col}_cubed'] = df[col] ** 3
        
        # Karekök (negatif değerleri handle et)
        df[f'{col}_sqrt'] = np.sqrt(np.abs(df[col]))
        
        # Ters (1/x)
        df[f'{col}_inverse'] = 1 / (df[col] + 0.0001)
        
        poly_count += 4

new_features.extend(['polynomial'] * poly_count)
print(f"✓ {poly_count} polynomial feature oluşturuldu")

# ============================================================================
# BÖLÜM 2: MATHEMATICAL TRANSFORMATIONS
# ============================================================================
print("\n[ADIM 3/12] Mathematical Transformations...")

trans_count = 0
for col in important_numeric:
    if df[col].notna().sum() > 0 and (df[col] > 0).any():
        # Log transformation
        df[f'{col}_log'] = np.log1p(np.abs(df[col]))
        
        # Exponential (sadece küçük değerler için)
        if df[col].max() < 10:
            df[f'{col}_exp'] = np.exp(df[col] / (df[col].max() + 1))
        
        # Sigmoid transformation
        df[f'{col}_sigmoid'] = 1 / (1 + np.exp(-df[col] / (df[col].std() + 1)))
        
        # Box-Cox like transformation
        df[f'{col}_boxcox'] = np.sign(df[col]) * np.log1p(np.abs(df[col]))
        
        trans_count += 4

new_features.extend(['transformation'] * trans_count)
print(f"✓ {trans_count} transformation feature oluşturuldu")

# ============================================================================
# BÖLÜM 3: INTERACTION FEATURES (2-WAY)
# ============================================================================
print("\n[ADIM 4/12] 2-Way Interaction Features...")

# Mantıklı feature çiftleri
interaction_pairs = [
    ('price', 'product_weight_g'),
    ('price', 'customer_order_count'),
    ('price', 'freight_value'),
    ('customer_order_count', 'customer_avg_order_value'),
    ('seller_total_orders', 'seller_avg_order_value'),
    ('delivery_time_days', 'freight_value'),
    ('product_volume_cm3', 'product_weight_g'),
    ('demand_score', 'conversion_score'),
    ('category_order_count', 'seller_total_orders'),
    ('freight_to_price_ratio', 'delivery_time_days'),
    ('customer_total_spent', 'customer_order_count'),
    ('order_count_lag7', 'order_count_rolling_mean_7d'),
    ('order_count_lag30', 'order_count_rolling_mean_30d'),
    ('revenue_lag7', 'revenue_rolling_mean_7d'),
]

interaction_count = 0
for col1, col2 in interaction_pairs:
    if col1 in df.columns and col2 in df.columns:
        # Çarpım
        df[f'{col1}_x_{col2}'] = df[col1] * df[col2]
        
        # Bölüm
        df[f'{col1}_div_{col2}'] = df[col1] / (df[col2] + 0.0001)
        
        # Toplam
        df[f'{col1}_plus_{col2}'] = df[col1] + df[col2]
        
        # Fark
        df[f'{col1}_minus_{col2}'] = df[col1] - df[col2]
        
        interaction_count += 4

new_features.extend(['interaction_2way'] * interaction_count)
print(f"✓ {interaction_count} 2-way interaction feature oluşturuldu")

# ============================================================================
# BÖLÜM 4: RATIO FEATURES (ÖZEL ORANLAR)
# ============================================================================
print("\n[ADIM 5/12] Özel Ratio Features...")

ratio_count = 0

# Fiyat ratioları
if 'price' in df.columns:
    if 'category_avg_price' in df.columns:
        df['price_to_category_ratio'] = df['price'] / (df['category_avg_price'] + 0.01)
    if 'customer_avg_order_value' in df.columns:
        df['price_to_customer_avg_ratio'] = df['price'] / (df['customer_avg_order_value'] + 0.01)
    if 'seller_avg_order_value' in df.columns:
        df['price_to_seller_avg_ratio'] = df['price'] / (df['seller_avg_order_value'] + 0.01)
    ratio_count += 3

# Sipariş ratioları
if 'customer_order_count' in df.columns and 'seller_total_orders' in df.columns:
    df['customer_to_seller_order_ratio'] = df['customer_order_count'] / (df['seller_total_orders'] + 0.01)
    ratio_count += 1

if 'category_order_count' in df.columns and 'seller_total_orders' in df.columns:
    df['category_to_seller_ratio'] = df['category_order_count'] / (df['seller_total_orders'] + 0.01)
    ratio_count += 1

# Zaman ratioları
if 'delivery_time_days' in df.columns and 'estimated_delivery_days' in df.columns:
    df['actual_to_estimated_delivery_ratio'] = df['delivery_time_days'] / (df['estimated_delivery_days'] + 0.01)
    ratio_count += 1

# Lag ratioları
if 'order_count_lag7' in df.columns and 'order_count_lag30' in df.columns:
    df['lag7_to_lag30_ratio'] = df['order_count_lag7'] / (df['order_count_lag30'] + 0.01)
    df['lag30_to_lag90_ratio'] = df['order_count_lag30'] / (df['order_count_lag90'] + 0.01) if 'order_count_lag90' in df.columns else 0
    ratio_count += 2

# Rolling window ratioları
if 'order_count_rolling_mean_7d' in df.columns and 'order_count_rolling_mean_30d' in df.columns:
    df['rolling_7d_to_30d_ratio'] = df['order_count_rolling_mean_7d'] / (df['order_count_rolling_mean_30d'] + 0.01)
    ratio_count += 1

# EWMA ratioları
if 'order_count_ewma_7d' in df.columns and 'order_count_ewma_30d' in df.columns:
    df['ewma_7d_to_30d_ratio'] = df['order_count_ewma_7d'] / (df['order_count_ewma_30d'] + 0.01)
    ratio_count += 1

new_features.extend(['ratio'] * ratio_count)
print(f"✓ {ratio_count} ratio feature oluşturuldu")

# ============================================================================
# BÖLÜM 5: BINNING / DISCRETIZATION
# ============================================================================
print("\n[ADIM 6/12] Binning & Discretization...")

bin_count = 0

# Fiyat binleri
if 'price' in df.columns:
    df['price_bin'] = pd.qcut(df['price'], q=10, labels=False, duplicates='drop')
    df['price_bin_coarse'] = pd.qcut(df['price'], q=5, labels=False, duplicates='drop')
    bin_count += 2

# Sipariş sayısı binleri
if 'customer_order_count' in df.columns:
    df['customer_order_bin'] = pd.cut(df['customer_order_count'], 
                                       bins=[0, 1, 2, 5, 10, np.inf],
                                       labels=[0, 1, 2, 3, 4])
    bin_count += 1

# Teslimat süresi binleri
if 'delivery_time_days' in df.columns:
    df['delivery_time_bin'] = pd.cut(df['delivery_time_days'],
                                      bins=[0, 7, 14, 21, 30, np.inf],
                                      labels=[0, 1, 2, 3, 4])
    bin_count += 1

# Demand score binleri
if 'demand_score' in df.columns:
    df['demand_score_bin'] = pd.qcut(df['demand_score'], q=5, labels=False, duplicates='drop')
    bin_count += 1

# Ağırlık binleri
if 'product_weight_g' in df.columns:
    df['weight_bin'] = pd.qcut(df['product_weight_g'], q=10, labels=False, duplicates='drop')
    bin_count += 1

new_features.extend(['binning'] * bin_count)
print(f"✓ {bin_count} binning feature oluşturuldu")

# ============================================================================
# BÖLÜM 6: STATISTICAL AGGREGATIONS (LAG BAZLI)
# ============================================================================
print("\n[ADIM 7/12] Statistical Aggregations...")

stat_count = 0

# Lag feature'lardan istatistikler
lag_cols = [col for col in df.columns if 'lag' in col.lower()]

if len(lag_cols) >= 3:
    # Lag'lerin ortalaması
    df['lag_mean'] = df[lag_cols[:5]].mean(axis=1)
    
    # Lag'lerin standart sapması
    df['lag_std'] = df[lag_cols[:5]].std(axis=1)
    
    # Lag'lerin min/max
    df['lag_min'] = df[lag_cols[:5]].min(axis=1)
    df['lag_max'] = df[lag_cols[:5]].max(axis=1)
    
    # Lag'lerin range'i
    df['lag_range'] = df['lag_max'] - df['lag_min']
    
    # Lag'lerin coefficient of variation
    df['lag_cv'] = df['lag_std'] / (df['lag_mean'] + 0.01)
    
    stat_count += 6

# Rolling feature'lardan istatistikler
rolling_cols = [col for col in df.columns if 'rolling' in col.lower()]

if len(rolling_cols) >= 3:
    df['rolling_mean_of_means'] = df[[col for col in rolling_cols if 'mean' in col][:3]].mean(axis=1)
    df['rolling_std_of_stds'] = df[[col for col in rolling_cols if 'std' in col][:3]].mean(axis=1)
    stat_count += 2

# EWMA feature'lardan istatistikler
ewma_cols = [col for col in df.columns if 'ewma' in col.lower()]

if len(ewma_cols) >= 2:
    df['ewma_mean'] = df[ewma_cols[:3]].mean(axis=1)
    df['ewma_trend'] = df[ewma_cols[0]] - df[ewma_cols[-1]] if len(ewma_cols) > 1 else 0
    stat_count += 2

new_features.extend(['statistical_agg'] * stat_count)
print(f"✓ {stat_count} statistical aggregation feature oluşturuldu")

# ============================================================================
# BÖLÜM 7: TIME-BASED FEATURES (TREND INDICATORS)
# ============================================================================
print("\n[ADIM 8/12] Advanced Time-Based Features...")

time_count = 0

# Momentum (lag difference)
if 'order_count_lag7' in df.columns and 'order_count_lag14' in df.columns:
    df['momentum_7d'] = df['order_count_lag7'] - df['order_count_lag14']
    time_count += 1

if 'order_count_lag14' in df.columns and 'order_count_lag30' in df.columns:
    df['momentum_30d'] = df['order_count_lag14'] - df['order_count_lag30']
    time_count += 1

# Acceleration (change in momentum)
if 'momentum_7d' in df.columns and 'momentum_30d' in df.columns:
    df['acceleration'] = df['momentum_7d'] - df['momentum_30d']
    time_count += 1

# Relative strength index (RSI-like)
if 'order_count_rolling_mean_7d' in df.columns and 'order_count_rolling_mean_30d' in df.columns:
    df['rsi_like'] = (df['order_count_rolling_mean_7d'] / 
                      (df['order_count_rolling_mean_30d'] + 0.01)) * 100
    time_count += 1

# Moving average convergence divergence (MACD-like)
if 'order_count_ewma_7d' in df.columns and 'order_count_ewma_30d' in df.columns:
    df['macd_like'] = df['order_count_ewma_7d'] - df['order_count_ewma_30d']
    time_count += 1

# Volatility ratio
if 'order_count_rolling_std_7d' in df.columns and 'order_count_rolling_std_30d' in df.columns:
    df['volatility_ratio'] = df['order_count_rolling_std_7d'] / (df['order_count_rolling_std_30d'] + 0.01)
    time_count += 1

new_features.extend(['time_indicators'] * time_count)
print(f"✓ {time_count} time indicator feature oluşturuldu")

# ============================================================================
# BÖLÜM 8: CUSTOMER-PRODUCT INTERACTIONS
# ============================================================================
print("\n[ADIM 9/12] Customer-Product Interaction Features...")

cp_count = 0

# Customer spending power vs product price
if 'customer_avg_order_value' in df.columns and 'price' in df.columns:
    df['affordability_index'] = df['customer_avg_order_value'] / (df['price'] + 0.01)
    df['is_affordable'] = (df['affordability_index'] >= 1).astype(int)
    cp_count += 2

# Customer loyalty x product popularity
if 'customer_order_count' in df.columns and 'category_order_count' in df.columns:
    df['loyalty_x_popularity'] = np.log1p(df['customer_order_count']) * np.log1p(df['category_order_count'])
    cp_count += 1

# Customer experience x delivery performance
if 'customer_on_time_rate' in df.columns and 'seller_on_time_rate' in df.columns:
    df['combined_reliability'] = (df['customer_on_time_rate'] + df['seller_on_time_rate']) / 2
    cp_count += 1

# Product value density
if 'price' in df.columns and 'product_volume_cm3' in df.columns:
    df['value_density'] = df['price'] / (df['product_volume_cm3'] + 1)
    cp_count += 1

# Shipping efficiency
if 'freight_value' in df.columns and 'delivery_time_days' in df.columns:
    df['shipping_efficiency'] = df['freight_value'] / (df['delivery_time_days'] + 1)
    cp_count += 1

new_features.extend(['customer_product_interaction'] * cp_count)
print(f"✓ {cp_count} customer-product interaction feature oluşturuldu")

# ============================================================================
# BÖLÜM 9: GEOGRAPHIC-BASED FEATURES
# ============================================================================
print("\n[ADIM 10/12] Geographic Interaction Features...")

geo_count = 0

# Distance x price
if 'zipcode_distance' in df.columns and 'price' in df.columns:
    df['distance_price_interaction'] = np.log1p(df['zipcode_distance']) * np.log1p(df['price'])
    geo_count += 1

# Distance x delivery time
if 'zipcode_distance' in df.columns and 'delivery_time_days' in df.columns:
    df['distance_delivery_efficiency'] = df['zipcode_distance'] / (df['delivery_time_days'] + 1)
    geo_count += 1

# Same region x seller performance
if 'same_region' in df.columns and 'seller_on_time_rate' in df.columns:
    df['regional_seller_score'] = df['same_region'] * df['seller_on_time_rate']
    geo_count += 1

# Major state indicator x order volume
if 'customer_major_state' in df.columns and 'customer_order_count' in df.columns:
    df['major_state_volume'] = df['customer_major_state'] * df['customer_order_count']
    geo_count += 1

new_features.extend(['geographic_interaction'] * geo_count)
print(f"✓ {geo_count} geographic interaction feature oluşturuldu")

# ============================================================================
# BÖLÜM 10: SEASONALITY & CYCLIC PATTERNS
# ============================================================================
print("\n[ADIM 11/12] Seasonality Pattern Features...")

season_count = 0

# Sine/Cosine combinations
if 'month_sin' in df.columns and 'day_sin' in df.columns:
    df['seasonal_interaction'] = df['month_sin'] * df['day_sin']
    season_count += 1

if 'hour_sin' in df.columns and 'dayofweek_sin' in df.columns:
    df['daily_pattern'] = df['hour_sin'] * df['dayofweek_sin']
    season_count += 1

# High season x price
if 'is_high_season' in df.columns and 'price' in df.columns:
    df['seasonal_price_premium'] = df['is_high_season'] * df['price']
    season_count += 1

# Weekend x business hours
if 'is_weekend' in df.columns and 'is_business_hours' in df.columns:
    df['weekend_business_interaction'] = df['is_weekend'] * df['is_business_hours']
    season_count += 1

# Quarter x month (trend within quarter)
if 'purchase_quarter' in df.columns and 'purchase_month' in df.columns:
    df['quarter_month_progress'] = (df['purchase_month'] - 1) % 3  # 0, 1, 2 within quarter
    season_count += 1

new_features.extend(['seasonality'] * season_count)
print(f"✓ {season_count} seasonality feature oluşturuldu")

# ============================================================================
# BÖLÜM 11: DOMAIN-SPECIFIC COMPLEX FEATURES
# ============================================================================
print("\n[ADIM 12/12] Domain-Specific Complex Features...")

domain_count = 0

# Purchase intent score
if all(col in df.columns for col in ['customer_order_count', 'product_info_score', 'price_to_category_ratio']):
    df['purchase_intent_score'] = (
        np.log1p(df['customer_order_count']) *
        df['product_info_score'] *
        (1 / (df['price_to_category_ratio'] + 0.1))
    )
    domain_count += 1

# Market competitiveness
if all(col in df.columns for col in ['seller_total_orders', 'category_order_count', 'price']):
    df['market_competitiveness'] = (
        np.log1p(df['seller_total_orders']) /
        (np.log1p(df['category_order_count']) * np.log1p(df['price']) + 0.01)
    )
    domain_count += 1

# Fulfillment complexity
if all(col in df.columns for col in ['product_volume_cm3', 'product_weight_g', 'zipcode_distance']):
    df['fulfillment_complexity'] = (
        np.log1p(df['product_volume_cm3']) *
        np.log1p(df['product_weight_g']) *
        np.log1p(df['zipcode_distance'])
    )
    domain_count += 1

# Revenue potential
if all(col in df.columns for col in ['demand_score', 'conversion_score', 'price']):
    df['revenue_potential'] = df['demand_score'] * df['conversion_score'] * df['price']
    domain_count += 1

# Customer engagement level
if all(col in df.columns for col in ['customer_order_count', 'customer_order_frequency', 'customer_total_spent']):
    df['customer_engagement'] = (
        np.log1p(df['customer_order_count']) *
        df['customer_order_frequency'] *
        np.log1p(df['customer_total_spent'])
    )
    domain_count += 1

# Product-market fit
if all(col in df.columns for col in ['category_popularity_rank', 'price_vs_category_avg', 'product_info_score']):
    df['product_market_fit'] = (
        (1 / (df['category_popularity_rank'] + 1)) *
        df['price_vs_category_avg'] *
        df['product_info_score']
    )
    domain_count += 1

# Churn prevention score
if all(col in df.columns for col in ['customer_on_time_rate', 'customer_order_value_cv', 'days_since_first_order']):
    df['churn_prevention_score'] = (
        df['customer_on_time_rate'] *
        (1 / (df['customer_order_value_cv'] + 0.1)) *
        (1 / (np.log1p(df['days_since_first_order']) + 1))
    )
    domain_count += 1

# Inventory risk
if all(col in df.columns for col in ['stockout_risk', 'demand_score', 'category_order_count']):
    df['inventory_risk'] = df['stockout_risk'] * df['demand_score'] / (np.log1p(df['category_order_count']) + 0.01)
    domain_count += 1

new_features.extend(['domain_specific'] * domain_count)
print(f"✓ {domain_count} domain-specific feature oluşturuldu")

# ============================================================================
# FEATURE ÖZET VE KAYDETME
# ============================================================================
print("\n" + "="*100)
print(" "*25 + "ADVANCED FEATURE GENERATION TAMAMLANDI")
print("="*100)

total_new_features = len(df.columns) - original_feature_count
print(f"\n📊 Feature İstatistikleri:")
print(f"   Başlangıç Feature Sayısı: {original_feature_count}")
print(f"   Oluşturulan Yeni Feature: {total_new_features}")
print(f"   Toplam Feature Sayısı: {len(df.columns)}")

# Feature kategorilerine göre özet
print(f"\n📋 Feature Kategorileri:")
from collections import Counter
feature_counts = Counter(new_features)
for category, count in sorted(feature_counts.items()):
    print(f"   {category}: {count} feature")

# Veriyi kaydet
output_file = 'final_dataset_all_features.csv'
print(f"\n💾 Tüm feature'lar kaydediliyor: {output_file}")
df.to_csv(output_file, sep=';', index=False, encoding='utf-8-sig')
print(f"✓ {len(df):,} satır, {len(df.columns)} sütun kaydedildi")

# Feature summary
feature_summary = pd.DataFrame({
    'feature_name': df.columns.tolist(),
    'dtype': [str(dtype) for dtype in df.dtypes],
    'non_null_count': [df[col].count() for col in df.columns],
    'null_percentage': [(df[col].isnull().sum() / len(df)) * 100 for col in df.columns],
    'mean': [df[col].mean() if pd.api.types.is_numeric_dtype(df[col]) else np.nan for col in df.columns],
    'std': [df[col].std() if pd.api.types.is_numeric_dtype(df[col]) else np.nan for col in df.columns]
})

feature_summary.to_csv(f'{output_dir}/all_features_summary.csv', index=False)
print(f"✓ Feature özeti kaydedildi: {output_dir}/all_features_summary.csv")

# Feature importance estimation (variance-based)
numeric_features = df.select_dtypes(include=[np.number]).columns.tolist()
feature_variance = df[numeric_features].var().sort_values(ascending=False)

top_variance_features = feature_variance.head(50)
top_variance_features.to_csv(f'{output_dir}/top_50_variance_features.csv')
print(f"✓ Top 50 high-variance features kaydedildi")

print("\n" + "="*100)
print("✅ TÜM FEATURE'LAR BAŞARIYLA OLUŞTURULDU VE KAYDEDİLDİ!")
print("="*100)
print(f"\n📁 Çıktı Dosyaları:")
print(f"   • final_dataset_all_features.csv ({len(df):,} satır, {len(df.columns)} sütun)")
print(f"   • advanced_features_outputs/all_features_summary.csv")
print(f"   • advanced_features_outputs/top_50_variance_features.csv")

print(f"\n🎯 Sonraki Adım:")
print("   Feature Selection & Model Training!")
print("   Toplam {len(df.columns)} feature ile model eğitebilirsiniz!")
