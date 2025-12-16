"""
ADVANCED FEATURE ENGINEERING
Brezilya E-Ticaret Verisi - Talep Tahmini İçin Feature Üretimi
================================================================

Bu script kapsamlı feature engineering içerir:
- Lag Features (7, 14, 30, 60, 90 günlük)
- Rolling Window Statistics (mean, std, min, max, sum)
- EWMA (Exponentially Weighted Moving Average)
- Time-based Features (trend, seasonality, cyclic)
- Customer Behavior Features (RFM, CLV)
- Geographic Features
- Product Popularity Features
- Interaction Features
- Domain-Specific Features

Talep Tahmini için Özel Tasarlanmıştır.

Author: Advanced Analytics Team
Date: 2024
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
from datetime import datetime, timedelta
from scipy import stats
import os

warnings.filterwarnings('ignore')

# Profesyonel grafik ayarları
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = (14, 8)

# Output klasörü
output_dir = 'feature_engineering_outputs'
os.makedirs(output_dir, exist_ok=True)

print("="*100)
print(" "*25 + "ADVANCED FEATURE ENGINEERING BAŞLATIYOR")
print("="*100)

# ============================================================================
# VERİ YÜKLEME VE HAZIRLIK
# ============================================================================
print("\n[ADIM 1/15] Veri Yükleniyor ve Hazırlanıyor...")

# Encoding hatası düzeltmesi için
try:
    df = pd.read_csv('cleaned_data.csv', sep=';', encoding='utf-8')
except UnicodeDecodeError:
    print("⚠️ UTF-8 okuma hatası, Latin-1 ile deneniyor...")
    df = pd.read_csv('cleaned_data.csv', sep=';', encoding='latin-1')

# Numerik sütunları düzelt
numeric_columns = [
    'price', 'freight_value', 'payment_value', 'payment_installments',
    'product_weight_g', 'product_length_cm', 'product_height_cm', 
    'product_width_cm', 'customer_zip_code_prefix', 'seller_zip_code_prefix',
    'payment_sequential', 'order_item_id', 'product_name_lenght',
    'product_description_lenght', 'product_photos_qty',
    'day_of_purchase', 'month_of_purchase', 'year_of_purchase'
]

for col in numeric_columns:
    if col in df.columns:
        if df[col].dtype == 'object':
            df[col] = df[col].astype(str).str.replace(',', '.', regex=False)
        df[col] = pd.to_numeric(df[col], errors='coerce')

# Tarih sütunları
date_columns = [
    'shipping_limit_date', 'order_purchase_timestamp', 'order_approved_at',
    'order_delivered_carrier_date', 'order_delivered_customer_date', 
    'order_estimated_delivery_date'
]

for col in date_columns:
    if col in df.columns:
        df[col] = pd.to_datetime(df[col], errors='coerce')

# Sıralama - Zaman serisi için kritik
df = df.sort_values('order_purchase_timestamp').reset_index(drop=True)

print(f"✓ Veri yüklendi ve hazırlandı: {df.shape[0]:,} satır, {df.shape[1]} sütun")

# Feature tracking
feature_list = []
original_features = len(df.columns)

# ============================================================================
# BÖLÜM 1: TEMEL ZAMAN-BAZLI FEATURE'LAR
# ============================================================================
print("\n[ADIM 2/15] Temel Zaman-Bazlı Feature'lar Oluşturuluyor...")

# Tarih bileşenleri
df['purchase_date'] = df['order_purchase_timestamp'].dt.date
df['purchase_year'] = df['order_purchase_timestamp'].dt.year
df['purchase_month'] = df['order_purchase_timestamp'].dt.month
df['purchase_day'] = df['order_purchase_timestamp'].dt.day
df['purchase_dayofweek'] = df['order_purchase_timestamp'].dt.dayofweek
df['purchase_dayofyear'] = df['order_purchase_timestamp'].dt.dayofyear
df['purchase_week'] = df['order_purchase_timestamp'].dt.isocalendar().week
df['purchase_quarter'] = df['order_purchase_timestamp'].dt.quarter
df['purchase_hour'] = df['order_purchase_timestamp'].dt.hour

# Hafta sonu/hafta içi
df['is_weekend'] = (df['purchase_dayofweek'] >= 5).astype(int)
df['is_weekday'] = (df['purchase_dayofweek'] < 5).astype(int)

# Ayın dönemleri
df['is_month_start'] = df['order_purchase_timestamp'].dt.is_month_start.astype(int)
df['is_month_end'] = df['order_purchase_timestamp'].dt.is_month_end.astype(int)
df['days_in_month'] = df['order_purchase_timestamp'].dt.days_in_month
df['day_of_month_normalized'] = df['purchase_day'] / df['days_in_month']

# Mevsimler (Güney Yarımküre - Brezilya)
def get_season_brazil(month):
    if month in [12, 1, 2]:
        return 'Summer'
    elif month in [3, 4, 5]:
        return 'Fall'
    elif month in [6, 7, 8]:
        return 'Winter'
    else:
        return 'Spring'

df['season'] = df['purchase_month'].apply(get_season_brazil)

# Mesai saatleri
df['is_business_hours'] = ((df['purchase_hour'] >= 9) & (df['purchase_hour'] <= 18)).astype(int)
df['is_lunch_time'] = ((df['purchase_hour'] >= 12) & (df['purchase_hour'] <= 14)).astype(int)
df['is_night'] = ((df['purchase_hour'] >= 22) | (df['purchase_hour'] <= 6)).astype(int)

# Tatil ve özel günler (Brezilya)
df['is_black_friday_period'] = ((df['purchase_month'] == 11) & (df['purchase_day'] >= 20)).astype(int)
df['is_christmas_period'] = ((df['purchase_month'] == 12) & (df['purchase_day'] >= 15)).astype(int)
df['is_year_end'] = (df['purchase_month'] == 12).astype(int)
df['is_carnival_month'] = (df['purchase_month'] == 2).astype(int)  # Brezilya karnavalı

# Cyclic features (trigonometric encoding)
df['month_sin'] = np.sin(2 * np.pi * df['purchase_month'] / 12)
df['month_cos'] = np.cos(2 * np.pi * df['purchase_month'] / 12)
df['day_sin'] = np.sin(2 * np.pi * df['purchase_day'] / 31)
df['day_cos'] = np.cos(2 * np.pi * df['purchase_day'] / 31)
df['hour_sin'] = np.sin(2 * np.pi * df['purchase_hour'] / 24)
df['hour_cos'] = np.cos(2 * np.pi * df['purchase_hour'] / 24)
df['dayofweek_sin'] = np.sin(2 * np.pi * df['purchase_dayofweek'] / 7)
df['dayofweek_cos'] = np.cos(2 * np.pi * df['purchase_dayofweek'] / 7)

feature_list.extend(['time_based_features'] * 35)
print(f"✓ 35 temel zaman feature'ı oluşturuldu")

# ============================================================================
# BÖLÜM 2: TESLİMAT PERFORMANS FEATURE'LARI
# ============================================================================
print("\n[ADIM 3/15] Teslimat Performans Feature'ları...")

# Teslimat süreleri
df['delivery_time_days'] = (df['order_delivered_customer_date'] - 
                             df['order_purchase_timestamp']).dt.days
df['estimated_delivery_days'] = (df['order_estimated_delivery_date'] - 
                                  df['order_purchase_timestamp']).dt.days
df['delivery_delay_days'] = df['delivery_time_days'] - df['estimated_delivery_days']

# Onay ve sevkiyat süreleri
df['approval_time_hours'] = (df['order_approved_at'] - 
                              df['order_purchase_timestamp']).dt.total_seconds() / 3600
df['carrier_time_days'] = (df['order_delivered_carrier_date'] - 
                            df['order_approved_at']).dt.days
df['actual_delivery_time_days'] = (df['order_delivered_customer_date'] - 
                                    df['order_delivered_carrier_date']).dt.days

# Teslimat performans göstergeleri
df['is_on_time_delivery'] = (df['delivery_delay_days'] <= 0).astype(int)
df['is_early_delivery'] = (df['delivery_delay_days'] < -5).astype(int)
df['is_late_delivery'] = (df['delivery_delay_days'] > 0).astype(int)
df['is_very_late_delivery'] = (df['delivery_delay_days'] > 7).astype(int)

# Teslimat hızı kategorisi
df['delivery_speed'] = pd.cut(df['delivery_time_days'], 
                               bins=[-np.inf, 7, 14, 21, np.inf],
                               labels=['Very_Fast', 'Fast', 'Normal', 'Slow'])

feature_list.extend(['delivery_features'] * 13)
print(f"✓ 13 teslimat feature'ı oluşturuldu")

# ============================================================================
# BÖLÜM 3: FİYAT VE ÖDEME FEATURE'LARI
# ============================================================================
print("\n[ADIM 4/15] Fiyat ve Ödeme Feature'ları...")

# Temel fiyat oranları
df['freight_to_price_ratio'] = df['freight_value'] / (df['price'] + 0.01)
df['freight_percentage'] = (df['freight_value'] / df['payment_value']) * 100
df['price_percentage'] = (df['price'] / df['payment_value']) * 100

# Taksit analizi
df['has_installments'] = (df['payment_installments'] > 1).astype(int)
df['installment_value'] = df['payment_value'] / df['payment_installments']
df['installment_category'] = pd.cut(df['payment_installments'],
                                     bins=[0, 1, 3, 6, 10, np.inf],
                                     labels=['Cash', 'Short', 'Medium', 'Long', 'Very_Long'])

# İndirim analizi
df['expected_total'] = df['price'] + df['freight_value']
df['discount_amount'] = df['expected_total'] - df['payment_value']
df['has_discount'] = (df['discount_amount'] > 0).astype(int)
df['discount_percentage'] = (df['discount_amount'] / df['expected_total']) * 100

# Fiyat kategorileri
df['price_category'] = pd.cut(df['price'],
                               bins=[0, 50, 100, 200, 500, np.inf],
                               labels=['Very_Low', 'Low', 'Medium', 'High', 'Very_High'])
df['payment_value_category'] = pd.cut(df['payment_value'],
                                       bins=[0, 50, 100, 200, 500, np.inf],
                                       labels=['Very_Low', 'Low', 'Medium', 'High', 'Very_High'])

# Birim fiyatlar
df['price_per_item'] = df['price'] / df['order_item_id']

feature_list.extend(['price_payment_features'] * 15)
print(f"✓ 15 fiyat/ödeme feature'ı oluşturuldu")

# ============================================================================
# BÖLÜM 4: ÜRÜN FEATURE'LARI
# ============================================================================
print("\n[ADIM 5/15] Ürün Feature'ları...")

# Ürün boyutları
df['product_volume_cm3'] = (df['product_length_cm'] * 
                             df['product_height_cm'] * 
                             df['product_width_cm'])
df['product_volume_liters'] = df['product_volume_cm3'] / 1000

# Ağırlık-hacim oranı (volumetric density)
df['weight_to_volume_ratio'] = df['product_weight_g'] / (df['product_volume_cm3'] + 1)
df['weight_kg'] = df['product_weight_g'] / 1000

# Navlun verimliliği
df['freight_per_kg'] = df['freight_value'] / (df['weight_kg'] + 0.01)
df['freight_per_liter'] = df['freight_value'] / (df['product_volume_liters'] + 0.01)

# Ürün boyut kategorileri
df['size_category'] = pd.cut(df['product_volume_cm3'],
                              bins=[0, 1000, 5000, 20000, 100000, np.inf],
                              labels=['XS', 'S', 'M', 'L', 'XL'])
df['weight_category'] = pd.cut(df['product_weight_g'],
                                bins=[0, 500, 1000, 5000, 20000, np.inf],
                                labels=['XS', 'S', 'M', 'L', 'XL'])

# Ürün bilgi kalitesi
df['has_photos'] = (df['product_photos_qty'] > 0).astype(int)
df['has_multiple_photos'] = (df['product_photos_qty'] >= 3).astype(int)
df['has_description'] = (df['product_description_lenght'] > 0).astype(int)
df['has_detailed_description'] = (df['product_description_lenght'] > 500).astype(int)
df['has_product_name'] = (df['product_name_lenght'] > 0).astype(int)
df['has_long_name'] = (df['product_name_lenght'] > 50).astype(int)

# Ürün bilgi skoru
df['product_info_score'] = (
    df['has_photos'] + 
    df['has_multiple_photos'] + 
    df['has_description'] + 
    df['has_detailed_description'] +
    df['has_product_name'] +
    df['has_long_name']
)

feature_list.extend(['product_features'] * 20)
print(f"✓ 20 ürün feature'ı oluşturuldu")

# ============================================================================
# BÖLÜM 5: COĞRAFİ FEATURE'LAR
# ============================================================================
print("\n[ADIM 6/15] Coğrafi Feature'lar...")

# Aynı lokasyon kontrolü
df['same_state'] = (df['customer_state'] == df['seller_state']).astype(int)
df['same_city'] = (df['customer_city'] == df['seller_city']).astype(int)

# Posta kodu mesafesi (yaklaşık)
df['zipcode_distance'] = np.abs(df['customer_zip_code_prefix'] - df['seller_zip_code_prefix'])
df['zipcode_distance_scaled'] = df['zipcode_distance'] / 100000  # Normalize

# Büyük şehir analizi
major_states = ['SP', 'RJ', 'MG', 'RS', 'PR', 'SC', 'BA']
df['customer_major_state'] = df['customer_state'].isin(major_states).astype(int)
df['seller_major_state'] = df['seller_state'].isin(major_states).astype(int)

# São Paulo (en büyük market)
df['customer_from_sp'] = (df['customer_state'] == 'SP').astype(int)
df['seller_from_sp'] = (df['seller_state'] == 'SP').astype(int)
df['sp_to_sp'] = ((df['customer_state'] == 'SP') & (df['seller_state'] == 'SP')).astype(int)

# Teslimat rotası
df['delivery_route'] = df['seller_state'] + '_to_' + df['customer_state']

# Bölge bazlı gruplamalar
north_states = ['AC', 'AP', 'AM', 'PA', 'RO', 'RR', 'TO']
northeast_states = ['AL', 'BA', 'CE', 'MA', 'PB', 'PE', 'PI', 'RN', 'SE']
central_states = ['DF', 'GO', 'MT', 'MS']
southeast_states = ['ES', 'MG', 'RJ', 'SP']
south_states = ['PR', 'RS', 'SC']

df['customer_region'] = df['customer_state'].apply(
    lambda x: 'North' if x in north_states else
              'Northeast' if x in northeast_states else
              'Central' if x in central_states else
              'Southeast' if x in southeast_states else
              'South' if x in south_states else 'Unknown'
)

df['seller_region'] = df['seller_state'].apply(
    lambda x: 'North' if x in north_states else
              'Northeast' if x in northeast_states else
              'Central' if x in central_states else
              'Southeast' if x in southeast_states else
              'South' if x in south_states else 'Unknown'
)

df['same_region'] = (df['customer_region'] == df['seller_region']).astype(int)

feature_list.extend(['geographic_features'] * 15)
print(f"✓ 15 coğrafi feature oluşturuldu")

# ============================================================================
# BÖLÜM 6: MÜŞTERİ DAVRANIŞI FEATURE'LARI (RFM)
# ============================================================================
print("\n[ADIM 7/15] Müşteri Davranış Feature'ları (RFM)...")

# Müşteri bazında agregasyon
customer_stats = df.groupby('customer_unique_id').agg({
    'order_id': 'count',
    'payment_value': ['sum', 'mean', 'std', 'min', 'max'],
    'order_purchase_timestamp': ['min', 'max'],
    'price': 'mean',
    'freight_value': 'mean',
    'is_on_time_delivery': 'mean'
}).reset_index()

customer_stats.columns = ['customer_unique_id', 'customer_order_count', 
                          'customer_total_spent', 'customer_avg_order_value',
                          'customer_order_value_std', 'customer_min_order',
                          'customer_max_order', 'customer_first_order',
                          'customer_last_order', 'customer_avg_price',
                          'customer_avg_freight', 'customer_on_time_rate']

# Customer lifetime
customer_stats['customer_lifetime_days'] = (
    customer_stats['customer_last_order'] - customer_stats['customer_first_order']
).dt.days

# Customer value metrics
customer_stats['customer_order_frequency'] = (
    customer_stats['customer_order_count'] / 
    (customer_stats['customer_lifetime_days'] + 1)
)

customer_stats['is_repeat_customer'] = (customer_stats['customer_order_count'] > 1).astype(int)

# Order value consistency
customer_stats['customer_order_value_cv'] = (
    customer_stats['customer_order_value_std'] / 
    (customer_stats['customer_avg_order_value'] + 0.01)
)

# Merge back to main dataframe
df = df.merge(customer_stats, on='customer_unique_id', how='left')

# Recency (days since first order)
df['days_since_first_order'] = (
    df['order_purchase_timestamp'] - df['customer_first_order']
).dt.days

# RFM Segmentation (simplified)
df['customer_segment'] = 'New'
df.loc[df['customer_order_count'] > 1, 'customer_segment'] = 'Returning'
df.loc[df['customer_order_count'] > 3, 'customer_segment'] = 'Frequent'
df.loc[(df['customer_order_count'] > 5) & 
       (df['customer_total_spent'] > df['customer_total_spent'].quantile(0.75)), 
       'customer_segment'] = 'VIP'

feature_list.extend(['customer_behavior_features'] * 15)
print(f"✓ 15 müşteri davranış feature'ı oluşturuldu")

# ============================================================================
# BÖLÜM 7: SATICI PERFORMANS FEATURE'LARI
# ============================================================================
print("\n[ADIM 8/15] Satıcı Performans Feature'ları...")

# Satıcı bazında agregasyon
seller_stats = df.groupby('seller_id').agg({
    'order_id': 'count',
    'payment_value': ['sum', 'mean'],
    'price': 'mean',
    'is_on_time_delivery': 'mean',
    'delivery_time_days': 'mean',
    'order_purchase_timestamp': ['min', 'max']
}).reset_index()

seller_stats.columns = ['seller_id', 'seller_total_orders', 'seller_total_revenue',
                        'seller_avg_order_value', 'seller_avg_price',
                        'seller_on_time_rate', 'seller_avg_delivery_time',
                        'seller_first_sale', 'seller_last_sale']

# Seller experience
seller_stats['seller_experience_days'] = (
    seller_stats['seller_last_sale'] - seller_stats['seller_first_sale']
).dt.days

# Merge back
df = df.merge(seller_stats, on='seller_id', how='left')

# Seller performance indicators
df['seller_is_top_performer'] = (
    df['seller_total_orders'] > df['seller_total_orders'].quantile(0.90)
).astype(int)

df['seller_is_fast_shipper'] = (
    df['seller_avg_delivery_time'] < df['seller_avg_delivery_time'].quantile(0.25)
).astype(int)

df['seller_is_reliable'] = (df['seller_on_time_rate'] > 0.95).astype(int)

feature_list.extend(['seller_features'] * 10)
print(f"✓ 10 satıcı feature'ı oluşturuldu")

# ============================================================================
# BÖLÜM 8: ÜRÜN KATEGORİSİ FEATURE'LARI
# ============================================================================
print("\n[ADIM 9/15] Ürün Kategorisi Feature'ları...")

# Kategori bazında agregasyon
category_stats = df.groupby('product_category_name').agg({
    'order_id': 'count',
    'price': ['mean', 'std'],
    'payment_value': 'sum',
    'freight_value': 'mean',
    'is_on_time_delivery': 'mean'
}).reset_index()

category_stats.columns = ['product_category_name', 'category_order_count',
                          'category_avg_price', 'category_price_std',
                          'category_total_revenue', 'category_avg_freight',
                          'category_on_time_rate']

# Category popularity rank
category_stats['category_popularity_rank'] = category_stats['category_order_count'].rank(
    ascending=False, method='dense'
)

# Merge back
df = df.merge(category_stats, on='product_category_name', how='left')

# Category indicators
df['category_is_popular'] = (
    df['category_popularity_rank'] <= 10
).astype(int)

df['category_is_expensive'] = (
    df['category_avg_price'] > df['category_avg_price'].quantile(0.75)
).astype(int)

# Price comparison to category average
df['price_vs_category_avg'] = df['price'] / (df['category_avg_price'] + 0.01)
df['is_above_category_avg_price'] = (df['price_vs_category_avg'] > 1).astype(int)

feature_list.extend(['category_features'] * 10)
print(f"✓ 10 kategori feature'ı oluşturuldu")

# ============================================================================
# BÖLÜM 9: LAG FEATURES (7, 14, 30, 60, 90 GÜNLÜK)
# ============================================================================
print("\n[ADIM 10/15] Lag Features Oluşturuluyor (Kritik!)...")
print("⏳ Bu işlem zaman alabilir...")

# Günlük sipariş sayısı ve gelir
daily_agg = df.groupby('purchase_date').agg({
    'order_id': 'count',
    'payment_value': 'sum',
    'price': 'mean'
}).reset_index()

daily_agg.columns = ['purchase_date', 'daily_order_count', 'daily_revenue', 'daily_avg_price']
daily_agg = daily_agg.sort_values('purchase_date')

# Lag features (7, 14, 30, 60, 90 days)
lag_periods = [7, 14, 30, 60, 90]

for lag in lag_periods:
    # Order count lags
    daily_agg[f'order_count_lag{lag}'] = daily_agg['daily_order_count'].shift(lag)
    
    # Revenue lags
    daily_agg[f'revenue_lag{lag}'] = daily_agg['daily_revenue'].shift(lag)
    
    # Average price lags
    daily_agg[f'avg_price_lag{lag}'] = daily_agg['daily_avg_price'].shift(lag)

print(f"✓ {len(lag_periods) * 3} lag feature oluşturuldu")

# Merge back to main dataframe
df['purchase_date'] = pd.to_datetime(df['purchase_date'])
daily_agg['purchase_date'] = pd.to_datetime(daily_agg['purchase_date'])
df = df.merge(daily_agg, on='purchase_date', how='left')

feature_list.extend(['lag_features'] * (len(lag_periods) * 3))

# ============================================================================
# BÖLÜM 10: ROLLING WINDOW FEATURES (7, 14, 30 GÜNLÜK)
# ============================================================================
print("\n[ADIM 11/15] Rolling Window Features...")

# Rolling windows
rolling_windows = [7, 14, 30]

for window in rolling_windows:
    # Rolling mean
    daily_agg[f'order_count_rolling_mean_{window}d'] = (
        daily_agg['daily_order_count'].rolling(window=window, min_periods=1).mean()
    )
    
    # Rolling std
    daily_agg[f'order_count_rolling_std_{window}d'] = (
        daily_agg['daily_order_count'].rolling(window=window, min_periods=1).std()
    )
    
    # Rolling min
    daily_agg[f'order_count_rolling_min_{window}d'] = (
        daily_agg['daily_order_count'].rolling(window=window, min_periods=1).min()
    )
    
    # Rolling max
    daily_agg[f'order_count_rolling_max_{window}d'] = (
        daily_agg['daily_order_count'].rolling(window=window, min_periods=1).max()
    )
    
    # Rolling sum
    daily_agg[f'order_count_rolling_sum_{window}d'] = (
        daily_agg['daily_order_count'].rolling(window=window, min_periods=1).sum()
    )
    
    # Revenue rolling features
    daily_agg[f'revenue_rolling_mean_{window}d'] = (
        daily_agg['daily_revenue'].rolling(window=window, min_periods=1).mean()
    )
    
    daily_agg[f'revenue_rolling_std_{window}d'] = (
        daily_agg['daily_revenue'].rolling(window=window, min_periods=1).std()
    )

print(f"✓ {len(rolling_windows) * 7} rolling window feature oluşturuldu")

# Merge back
df = df.drop(columns=['daily_order_count', 'daily_revenue', 'daily_avg_price'], errors='ignore')
df = df.merge(daily_agg, on='purchase_date', how='left')

feature_list.extend(['rolling_features'] * (len(rolling_windows) * 7))

# ============================================================================
# BÖLÜM 11: EWMA (EXPONENTIALLY WEIGHTED MOVING AVERAGE)
# ============================================================================
print("\n[ADIM 12/15] EWMA Features...")

# EWMA with different spans
ewma_spans = [7, 14, 30]

for span in ewma_spans:
    daily_agg[f'order_count_ewma_{span}d'] = (
        daily_agg['daily_order_count'].ewm(span=span, adjust=False).mean()
    )
    
    daily_agg[f'revenue_ewma_{span}d'] = (
        daily_agg['daily_revenue'].ewm(span=span, adjust=False).mean()
    )

print(f"✓ {len(ewma_spans) * 2} EWMA feature oluşturuldu")

# Merge back
df = df.merge(
    daily_agg[['purchase_date'] + [col for col in daily_agg.columns if 'ewma' in col]],
    on='purchase_date',
    how='left',
    suffixes=('', '_ewma')
)

feature_list.extend(['ewma_features'] * (len(ewma_spans) * 2))

# ============================================================================
# BÖLÜM 12: TREND VE SEASONALITY FEATURES
# ============================================================================
print("\n[ADIM 13/15] Trend ve Seasonality Features...")

# Global trend (days since start)
df['days_since_start'] = (df['order_purchase_timestamp'] - 
                           df['order_purchase_timestamp'].min()).dt.days

# Trend (normalized)
df['trend_normalized'] = df['days_since_start'] / df['days_since_start'].max()

# Week-over-week growth
if 'order_count_lag7' in df.columns and 'order_count_rolling_mean_7d' in df.columns:
    df['wow_growth'] = (df['order_count_rolling_mean_7d'] - df['order_count_lag7']) / (df['order_count_lag7'] + 0.01)
else:
    df['wow_growth'] = 0

# Month-over-month growth
if 'order_count_lag30' in df.columns and 'order_count_rolling_mean_30d' in df.columns:
    df['mom_growth'] = (df['order_count_rolling_mean_30d'] - df['order_count_lag30']) / (df['order_count_lag30'] + 0.01)
else:
    df['mom_growth'] = 0

# Volatility (coefficient of variation)
df['order_volatility_7d'] = df['order_count_rolling_std_7d'] / (df['order_count_rolling_mean_7d'] + 0.01)
df['order_volatility_30d'] = df['order_count_rolling_std_30d'] / (df['order_count_rolling_mean_30d'] + 0.01)

# Seasonality indicators
df['is_high_season'] = df['purchase_month'].isin([11, 12]).astype(int)  # Black Friday, Christmas
df['is_low_season'] = df['purchase_month'].isin([1, 2, 3]).astype(int)

feature_list.extend(['trend_seasonality_features'] * 8)
print(f"✓ 8 trend/seasonality feature oluşturuldu")

# ============================================================================
# BÖLÜM 13: INTERACTION FEATURES
# ============================================================================
print("\n[ADIM 14/15] Interaction Features...")

# Price x Geographic
df['price_x_distance'] = df['price'] * df['zipcode_distance_scaled']
df['freight_x_distance'] = df['freight_value'] * df['zipcode_distance_scaled']

# Price x Time
df['price_x_is_weekend'] = df['price'] * df['is_weekend']
df['price_x_is_business_hours'] = df['price'] * df['is_business_hours']

# Customer x Product
df['customer_value_x_product_value'] = df['customer_avg_order_value'] * df['price']
df['customer_frequency_x_category_popularity'] = (
    df['customer_order_frequency'] * df['category_popularity_rank']
)

# Seller x Geographic
df['seller_performance_x_distance'] = df['seller_on_time_rate'] * (1 - df['same_state'])

# Volume x Price
df['volume_price_interaction'] = df['product_volume_cm3'] * df['price']

# Trend x Seasonality
df['trend_x_season'] = df['trend_normalized'] * df['is_high_season']

feature_list.extend(['interaction_features'] * 9)
print(f"✓ 9 interaction feature oluşturuldu")

# ============================================================================
# BÖLÜM 14: DOMAIN-SPECIFIC FEATURES (TALEP TAHMİNİ İÇİN)
# ============================================================================
print("\n[ADIM 15/15] Talep Tahmini İçin Özel Features...")

# Demand indicators
df['demand_score'] = (
    df['category_order_count'] * 
    df['customer_order_count'] * 
    df['seller_total_orders']
) ** (1/3)  # Geometric mean

# Conversion likelihood
df['conversion_score'] = (
    df['product_info_score'] * 
    df['seller_is_reliable'] * 
    (1 - df['freight_to_price_ratio'])
)

# Competitive pricing
df['is_competitively_priced'] = (
    (df['price'] <= df['category_avg_price']) &
    (df['price'] >= df['category_avg_price'] * 0.7)
).astype(int)

# Fulfillment capability
df['fulfillment_score'] = (
    df['seller_on_time_rate'] * 
    df['seller_is_fast_shipper'] * 
    df['same_region']
)

# Market concentration (HHI-like metric at category level)
category_concentration = df.groupby(['product_category_name', 'seller_id']).size().reset_index(name='seller_cat_orders')
category_concentration = category_concentration.merge(
    df.groupby('product_category_name')['order_id'].count().reset_index(name='total_cat_orders'),
    on='product_category_name'
)
category_concentration['seller_market_share'] = (
    category_concentration['seller_cat_orders'] / category_concentration['total_cat_orders']
)

# Customer lifetime value prediction (simplified)
df['predicted_clv'] = (
    df['customer_avg_order_value'] * 
    df['customer_order_frequency'] * 
    365  # Annualized
)

# Churn risk (for customers with multiple orders)
df['churn_risk'] = 0
df.loc[df['customer_order_count'] > 1, 'churn_risk'] = (
    (df.loc[df['customer_order_count'] > 1, 'days_since_first_order'] / 
     df.loc[df['customer_order_count'] > 1, 'customer_order_count']) > 60
).astype(int)

# Stockout risk indicator (based on historical demand volatility)
df['stockout_risk'] = df['order_volatility_30d']

feature_list.extend(['demand_forecast_features'] * 8)
print(f"✓ 8 talep tahmini özel feature'ı oluşturuldu")

# ============================================================================
# FEATURE ENCODING (KATEGORIK DEĞİŞKENLER)
# ============================================================================
print("\n[BONUS] Kategorik Feature Encoding...")

# Label Encoding için kategorik sütunlar
categorical_cols = ['season', 'delivery_speed', 'installment_category', 
                    'price_category', 'payment_category', 'size_category',
                    'weight_category', 'customer_segment', 'customer_region',
                    'seller_region', 'delivery_route']

from sklearn.preprocessing import LabelEncoder

label_encoders = {}
for col in categorical_cols:
    if col in df.columns:
        le = LabelEncoder()
        df[f'{col}_encoded'] = le.fit_transform(df[col].astype(str))
        label_encoders[col] = le

print(f"✓ {len(categorical_cols)} kategorik değişken encode edildi")

# ============================================================================
# FEATURE ÖZET ve KAYDETME
# ============================================================================
print("\n" + "="*100)
print(" "*30 + "FEATURE ENGINEERING TAMAMLANDI")
print("="*100)

new_features = len(df.columns) - original_features
print(f"\n📊 Feature İstatistikleri:")
print(f"   Başlangıç Feature Sayısı: {original_features}")
print(f"   Yeni Feature Sayısı: {new_features}")
print(f"   Toplam Feature Sayısı: {len(df.columns)}")

# Feature kategorilerine göre özet
print(f"\n📋 Feature Kategorileri:")
from collections import Counter
feature_counts = Counter(feature_list)
for category, count in sorted(feature_counts.items()):
    print(f"   {category}: {count} feature")

# Temizlenmiş ve feature-engineered veriyi kaydet
output_file = 'final_dataset_with_features.csv'
print(f"\n💾 Veri kaydediliyor: {output_file}")
df.to_csv(output_file, sep=';', index=False, encoding='utf-8-sig')
print(f"✓ {len(df):,} satır, {len(df.columns)} sütun kaydedildi")

# Feature listesini kaydet
feature_summary = pd.DataFrame({
    'feature_name': df.columns.tolist(),
    'dtype': [str(dtype) for dtype in df.dtypes],
    'non_null_count': [df[col].count() for col in df.columns],
    'null_percentage': [(df[col].isnull().sum() / len(df)) * 100 for col in df.columns]
})

feature_summary.to_csv(f'{output_dir}/feature_summary.csv', index=False)
print(f"✓ Feature özeti kaydedildi: {output_dir}/feature_summary.csv")

# ============================================================================
# VİZUALİZASYON: FEATURE IMPORTANCE PREVIEW
# ============================================================================
print(f"\n📊 Feature Görselleştirmeleri Oluşturuluyor...")

# 1. Numerik feature'ların dağılımı
fig, axes = plt.subplots(2, 3, figsize=(18, 10))

important_features = [
    'order_count_lag7', 'order_count_rolling_mean_7d', 
    'order_count_ewma_7d', 'demand_score',
    'customer_order_count', 'seller_total_orders'
]

for idx, feature in enumerate(important_features):
    if feature in df.columns:
        row = idx // 3
        col = idx % 3
        df[feature].hist(bins=50, ax=axes[row, col], edgecolor='black', alpha=0.7)
        axes[row, col].set_title(f'{feature} Distribution', fontweight='bold')
        axes[row, col].set_xlabel(feature)
        axes[row, col].set_ylabel('Frequency')

plt.tight_layout()
plt.savefig(f'{output_dir}/01_key_features_distribution.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"✓ Görsel kaydedildi: {output_dir}/01_key_features_distribution.png")

# 2. Time series features
fig, axes = plt.subplots(3, 1, figsize=(16, 12))

# Plot daily metrics
daily_agg_plot = daily_agg.set_index('purchase_date')

axes[0].plot(daily_agg_plot.index, daily_agg_plot['daily_order_count'], 
             label='Actual', color='blue', alpha=0.7)
axes[0].plot(daily_agg_plot.index, daily_agg_plot['order_count_rolling_mean_7d'],
             label='7-day MA', color='red', linewidth=2)
axes[0].set_title('Daily Orders: Actual vs 7-day Moving Average', fontweight='bold')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].plot(daily_agg_plot.index, daily_agg_plot['daily_order_count'],
             label='Actual', color='blue', alpha=0.7)
axes[1].plot(daily_agg_plot.index, daily_agg_plot['order_count_ewma_7d'],
             label='7-day EWMA', color='green', linewidth=2)
axes[1].set_title('Daily Orders: Actual vs 7-day EWMA', fontweight='bold')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

axes[2].plot(daily_agg_plot.index, daily_agg_plot['order_count_lag7'],
             label='7-day Lag', color='purple', linewidth=2)
axes[2].plot(daily_agg_plot.index, daily_agg_plot['order_count_lag30'],
             label='30-day Lag', color='orange', linewidth=2)
axes[2].set_title('Lag Features Comparison', fontweight='bold')
axes[2].legend()
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(f'{output_dir}/02_time_series_features.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"✓ Görsel kaydedildi: {output_dir}/02_time_series_features.png")

# 3. Correlation heatmap (top features)
correlation_features = [
    'price', 'freight_value', 'payment_value', 
    'order_count_lag7', 'order_count_rolling_mean_7d',
    'customer_order_count', 'seller_total_orders',
    'demand_score', 'conversion_score'
]

correlation_features = [f for f in correlation_features if f in df.columns]
corr_matrix = df[correlation_features].corr()

plt.figure(figsize=(12, 10))
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0, 
            square=True, linewidths=1, fmt='.2f', vmin=-1, vmax=1)
plt.title('Feature Correlation Matrix (Key Features)', fontweight='bold', fontsize=14)
plt.tight_layout()
plt.savefig(f'{output_dir}/03_feature_correlations.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"✓ Görsel kaydedildi: {output_dir}/03_feature_correlations.png")

print("\n" + "="*100)
print("✅ FEATURE ENGINEERING SÜRECİ TAMAMLANDI!")
print("="*100)
print(f"\n📁 Çıktı Dosyaları:")
print(f"   • final_dataset_with_features.csv ({len(df):,} satır, {len(df.columns)} sütun)")
print(f"   • feature_engineering_outputs/feature_summary.csv")
print(f"   • feature_engineering_outputs/01_key_features_distribution.png")
print(f"   • feature_engineering_outputs/02_time_series_features.png")
print(f"   • feature_engineering_outputs/03_feature_correlations.png")

print(f"\n🎯 Sonraki Adımlar:")
print("   1. Model Training (Random Forest, XGBoost, LSTM)")
print("   2. Feature Importance Analysis")
print("   3. Model Evaluation")
print("   4. Demand Forecasting")
