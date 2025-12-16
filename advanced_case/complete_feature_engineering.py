"""
COMPLETE FEATURE ENGINEERING
Cleaned Data'dan Final Dataset'e Tek Adımda
==========================================

Bu script:
1. Cleaned data'yı yükler
2. Meaningful features oluşturur (holidays, delays, etc.)
3. Demand forecasting features ekler (lag7, lag30, lag90, rolling, EWMA)
4. Final dataset oluşturur

TEK SCRIPT - HER ŞEY BURADA!
"""

import pandas as pd
import numpy as np
import warnings
from datetime import datetime, timedelta

warnings.filterwarnings('ignore')

print("="*100)
print(" "*20 + "COMPLETE FEATURE ENGINEERING - TEK ADIMDA")
print("="*100)

# ============================================================================
# VERİ YÜKLEME
# ============================================================================
print("\n[ADIM 1/12] Cleaned Data Yükleniyor...")

try:
    df = pd.read_csv('cleaned_data.csv', sep=';', encoding='utf-8')
except:
    print("⚠️ UTF-8 hatası, Latin-1 deneniyor...")
    df = pd.read_csv('cleaned_data.csv', sep=';', encoding='latin-1')

# Numerik düzeltme
numeric_cols = ['price', 'freight_value', 'payment_value', 'product_weight_g',
                'product_length_cm', 'product_height_cm', 'product_width_cm']

for col in numeric_cols:
    if col in df.columns and df[col].dtype == 'object':
        df[col] = pd.to_numeric(df[col].astype(str).str.replace(',', '.'), errors='coerce')

# Tarih düzeltme
date_columns = [
    'order_purchase_timestamp', 'order_approved_at',
    'order_delivered_carrier_date', 'order_delivered_customer_date',
    'order_estimated_delivery_date'
]

for col in date_columns:
    if col in df.columns:
        df[col] = pd.to_datetime(df[col], errors='coerce')

df = df.sort_values('order_purchase_timestamp').reset_index(drop=True)

print(f"✓ Veri yüklendi: {df.shape[0]:,} satır, {df.shape[1]} sütun")

original_cols = len(df.columns)

# ============================================================================
# BÖLÜM 1: HOLIDAY FEATURES
# ============================================================================
print("\n[ADIM 2/12] Holiday Features...")

def is_brazilian_holiday(date):
    if pd.isna(date):
        return 0
    month, day = date.month, date.day
    fixed_holidays = [(1,1), (4,21), (5,1), (9,7), (10,12), (11,2), (11,15), (12,25)]
    return 1 if (month, day) in fixed_holidays else 0

df['is_holiday'] = df['order_purchase_timestamp'].apply(is_brazilian_holiday)
df['is_carnival_period'] = ((df['order_purchase_timestamp'].dt.month == 2) | 
                             ((df['order_purchase_timestamp'].dt.month == 3) & 
                              (df['order_purchase_timestamp'].dt.day <= 10))).astype(int)
df['is_black_friday_week'] = ((df['order_purchase_timestamp'].dt.month == 11) & 
                                (df['order_purchase_timestamp'].dt.day >= 20)).astype(int)
df['is_christmas_shopping'] = ((df['order_purchase_timestamp'].dt.month == 12) & 
                                 (df['order_purchase_timestamp'].dt.day <= 24)).astype(int)
df['is_high_shopping_season'] = (df['is_black_friday_week'] | df['is_christmas_shopping']).astype(int)

print(f"✓ 5 holiday feature oluşturuldu")

# ============================================================================
# BÖLÜM 2: TRANSPORTATION DELAY FEATURES
# ============================================================================
print("\n[ADIM 3/12] Transportation Delay Features...")

df['delivery_delay_days'] = (df['order_delivered_customer_date'] - 
                               df['order_estimated_delivery_date']).dt.days
df['has_delay'] = (df['delivery_delay_days'] > 0).astype(int)
df['is_significantly_delayed'] = (df['delivery_delay_days'] > 5).astype(int)
df['approval_delay_hours'] = (df['order_approved_at'] - 
                                df['order_purchase_timestamp']).dt.total_seconds() / 3600

print(f"✓ 4 transportation delay feature oluşturuldu")

# ============================================================================
# BÖLÜM 3: CUSTOMER BEHAVIOR (RFM)
# ============================================================================
print("\n[ADIM 4/12] Customer Behavior Features...")

customer_stats = df.groupby('customer_unique_id').agg({
    'order_id': 'count',
    'payment_value': ['sum', 'mean'],
    'order_purchase_timestamp': ['min', 'max']
}).reset_index()

customer_stats.columns = ['customer_unique_id', 'total_orders', 
                          'total_spent', 'avg_order_value',
                          'first_purchase', 'last_purchase']

customer_stats['customer_lifetime_days'] = (customer_stats['last_purchase'] - 
                                              customer_stats['first_purchase']).dt.days
customer_stats['recency_days'] = (df['order_purchase_timestamp'].max() - 
                                   customer_stats['last_purchase']).dt.days
customer_stats['is_new_customer'] = (customer_stats['total_orders'] == 1).astype(int)
customer_stats['is_returning_customer'] = (customer_stats['total_orders'] > 1).astype(int)
customer_stats['is_vip_customer'] = ((customer_stats['total_orders'] >= 5) & 
                                      (customer_stats['total_spent'] > customer_stats['total_spent'].quantile(0.75))).astype(int)

df = df.merge(customer_stats, on='customer_unique_id', how='left')

print(f"✓ 8 customer behavior feature oluşturuldu")

# ============================================================================
# BÖLÜM 4: SELLER PERFORMANCE
# ============================================================================
print("\n[ADIM 5/12] Seller Performance Features...")

seller_stats = df.groupby('seller_id').agg({
    'order_id': 'count',
    'payment_value': 'mean',
    'has_delay': 'mean'
}).reset_index()

seller_stats.columns = ['seller_id', 'seller_total_sales', 
                        'seller_avg_order_value', 'seller_delay_rate']

seller_stats['is_top_seller'] = (seller_stats['seller_total_sales'] > 
                                  seller_stats['seller_total_sales'].quantile(0.90)).astype(int)
seller_stats['is_reliable_seller'] = (seller_stats['seller_delay_rate'] < 0.10).astype(int)

df = df.merge(seller_stats, on='seller_id', how='left')

print(f"✓ 5 seller performance feature oluşturuldu")

# ============================================================================
# BÖLÜM 5: GEOGRAPHIC FEATURES
# ============================================================================
print("\n[ADIM 6/12] Geographic Features...")

df['same_state_delivery'] = (df['customer_state'] == df['seller_state']).astype(int)
df['zipcode_distance'] = np.abs(df['customer_zip_code_prefix'] - df['seller_zip_code_prefix'])
df['from_sp'] = (df['seller_state'] == 'SP').astype(int)
df['to_sp'] = (df['customer_state'] == 'SP').astype(int)

remote_states = ['AC', 'RR', 'AP', 'RO', 'TO']
df['is_remote_delivery'] = df['customer_state'].isin(remote_states).astype(int)

print(f"✓ 5 geographic feature oluşturuldu")

# ============================================================================
# BÖLÜM 6: PRODUCT FEATURES
# ============================================================================
print("\n[ADIM 7/12] Product Features...")

category_stats = df.groupby('product_category_name').agg({
    'order_id': 'count',
    'price': 'mean'
}).reset_index()

category_stats.columns = ['product_category_name', 'category_total_orders', 'category_avg_price']
category_stats['category_popularity_rank'] = category_stats['category_total_orders'].rank(ascending=False)
category_stats['is_popular_category'] = (category_stats['category_popularity_rank'] <= 10).astype(int)

df = df.merge(category_stats, on='product_category_name', how='left')

df['price_vs_category_avg'] = df['price'] / (df['category_avg_price'] + 0.01)
df['is_premium_product'] = (df['price_vs_category_avg'] > 1.5).astype(int)
df['freight_to_price_ratio'] = df['freight_value'] / (df['price'] + 0.01)

print(f"✓ 6 product feature oluşturuldu")

# ============================================================================
# BÖLÜM 7: PAYMENT FEATURES
# ============================================================================
print("\n[ADIM 8/12] Payment Features...")

df['uses_installments'] = (df['payment_installments'] > 1).astype(int)
df['expected_payment'] = df['price'] + df['freight_value']
df['has_discount'] = (df['payment_value'] < df['expected_payment']).astype(int)

print(f"✓ 3 payment feature oluşturuldu")

# ============================================================================
# BÖLÜM 8: GÜNLÜK AGREGASYONlar
# ============================================================================
print("\n[ADIM 9/12] Günlük Agregasyonlar...")

daily_df = df.groupby(df['order_purchase_timestamp'].dt.date).agg({
    'order_id': 'count',
    'payment_value': ['sum', 'mean']
}).reset_index()

daily_df.columns = ['date', 'daily_orders', 'daily_revenue', 'daily_avg_order_value']
daily_df = daily_df.sort_values('date').reset_index(drop=True)

print(f"✓ {len(daily_df)} gün verisi oluşturuldu")

# ============================================================================
# BÖLÜM 9: LAG FEATURES (7, 14, 30, 60, 90)
# ============================================================================
print("\n[ADIM 10/12] Lag Features (7, 14, 30, 60, 90 gün)...")

lag_periods = [7, 14, 30, 60, 90]

for lag in lag_periods:
    daily_df[f'orders_lag_{lag}d'] = daily_df['daily_orders'].shift(lag)
    daily_df[f'revenue_lag_{lag}d'] = daily_df['daily_revenue'].shift(lag)

print(f"✓ {len(lag_periods) * 2} lag feature oluşturuldu")

# Lag değişim oranları
daily_df['lag_7d_vs_30d_change'] = ((daily_df['orders_lag_7d'] - daily_df['orders_lag_30d']) / 
                                     (daily_df['orders_lag_30d'] + 1)) * 100
daily_df['lag_30d_vs_90d_change'] = ((daily_df['orders_lag_30d'] - daily_df['orders_lag_90d']) / 
                                      (daily_df['orders_lag_90d'] + 1)) * 100

print(f"✓ 2 lag ratio feature oluşturuldu")

# ============================================================================
# BÖLÜM 10: ROLLING WINDOW FEATURES
# ============================================================================
print("\n[ADIM 11/12] Rolling Window Features (7, 14, 30 gün)...")

rolling_windows = [7, 14, 30]

for window in rolling_windows:
    daily_df[f'orders_rolling_mean_{window}d'] = daily_df['daily_orders'].rolling(
        window=window, min_periods=1).mean()
    daily_df[f'orders_rolling_std_{window}d'] = daily_df['daily_orders'].rolling(
        window=window, min_periods=1).std()
    daily_df[f'orders_rolling_sum_{window}d'] = daily_df['daily_orders'].rolling(
        window=window, min_periods=1).sum()
    daily_df[f'revenue_rolling_mean_{window}d'] = daily_df['daily_revenue'].rolling(
        window=window, min_periods=1).mean()

print(f"✓ {len(rolling_windows) * 4} rolling window feature oluşturuldu")

# Volatility
daily_df['orders_volatility_7d'] = daily_df['orders_rolling_std_7d'] / (daily_df['orders_rolling_mean_7d'] + 1)
daily_df['orders_volatility_30d'] = daily_df['orders_rolling_std_30d'] / (daily_df['orders_rolling_mean_30d'] + 1)

print(f"✓ 2 volatility feature oluşturuldu")

# ============================================================================
# BÖLÜM 11: EWMA FEATURES
# ============================================================================
print("\n[ADIM 12/12] EWMA Features (7, 14, 30 gün)...")

ewma_spans = [7, 14, 30]

for span in ewma_spans:
    daily_df[f'orders_ewma_{span}d'] = daily_df['daily_orders'].ewm(span=span, adjust=False).mean()
    daily_df[f'revenue_ewma_{span}d'] = daily_df['daily_revenue'].ewm(span=span, adjust=False).mean()

print(f"✓ {len(ewma_spans) * 2} EWMA feature oluşturuldu")

# EWMA trend
daily_df['ewma_trend'] = daily_df['orders_ewma_7d'] - daily_df['orders_ewma_30d']

# Trend indicators
daily_df['wow_change_pct'] = ((daily_df['daily_orders'] - daily_df['orders_lag_7d']) / 
                               (daily_df['orders_lag_7d'] + 1)) * 100
daily_df['mom_change_pct'] = ((daily_df['daily_orders'] - daily_df['orders_lag_30d']) / 
                               (daily_df['orders_lag_30d'] + 1)) * 100
daily_df['is_upward_trend'] = (daily_df['orders_rolling_mean_7d'] > 
                                daily_df['orders_rolling_mean_30d']).astype(int)

print(f"✓ 4 trend feature oluşturuldu")

# Seasonality
daily_df['dayofweek'] = pd.to_datetime(daily_df['date']).dt.dayofweek
daily_df['month'] = pd.to_datetime(daily_df['date']).dt.month
daily_df['is_weekend'] = (daily_df['dayofweek'] >= 5).astype(int)

# Cyclic encoding
daily_df['dayofweek_sin'] = np.sin(2 * np.pi * daily_df['dayofweek'] / 7)
daily_df['dayofweek_cos'] = np.cos(2 * np.pi * daily_df['dayofweek'] / 7)
daily_df['month_sin'] = np.sin(2 * np.pi * daily_df['month'] / 12)
daily_df['month_cos'] = np.cos(2 * np.pi * daily_df['month'] / 12)

print(f"✓ 7 seasonality/cyclic feature oluşturuldu")

# ============================================================================
# MERGE TO MAIN DATAFRAME
# ============================================================================
print("\n📊 Günlük Feature'ları Ana Veri Setine Ekleniyor...")

df['order_date'] = df['order_purchase_timestamp'].dt.date
daily_df['date'] = pd.to_datetime(daily_df['date']).dt.date

df = df.merge(daily_df, left_on='order_date', right_on='date', how='left')
df = df.drop(columns=['date', 'order_date'])

# ============================================================================
# FEATURE ÖZET
# ============================================================================
print("\n" + "="*100)
print(" "*25 + "COMPLETE FEATURE ENGINEERING TAMAMLANDI")
print("="*100)

new_features = len(df.columns) - original_cols
print(f"\n📊 Feature İstatistikleri:")
print(f"   Başlangıç: {original_cols} sütun")
print(f"   Eklenen: {new_features} feature")
print(f"   Toplam: {len(df.columns)} sütun")

print(f"\n📋 Feature Grupları:")
print(f"   1. Holiday Features: 5")
print(f"   2. Transportation Delays: 4")
print(f"   3. Customer Behavior (RFM): 8")
print(f"   4. Seller Performance: 5")
print(f"   5. Geographic: 5")
print(f"   6. Product Market: 6")
print(f"   7. Payment: 3")
print(f"   8. LAG Features (7,14,30,60,90d): 10 ⭐")
print(f"   9. Rolling Windows (7,14,30d): 12 ⭐")
print(f"   10. EWMA (7,14,30d): 6 ⭐")
print(f"   11. Trend & Momentum: 4 ⭐")
print(f"   12. Seasonality & Cyclic: 7 ⭐")
print(f"   13. Daily Metrics: 3")
print(f"   14. Volatility: 2")
print(f"   15. Lag Ratios: 2")

print(f"\n🎯 KRİTİK LAG FEATURES:")
critical_lags = ['orders_lag_7d', 'orders_lag_14d', 'orders_lag_30d', 
                 'orders_lag_60d', 'orders_lag_90d',
                 'revenue_lag_7d', 'revenue_lag_30d', 'revenue_lag_90d']
for lag in critical_lags:
    if lag in df.columns:
        print(f"   ✓ {lag}")

print(f"\n📈 KRİTİK ROLLING FEATURES:")
critical_rolling = ['orders_rolling_mean_7d', 'orders_rolling_mean_14d', 
                    'orders_rolling_mean_30d', 'orders_rolling_std_7d',
                    'revenue_rolling_mean_7d', 'revenue_rolling_mean_30d']
for roll in critical_rolling:
    if roll in df.columns:
        print(f"   ✓ {roll}")

print(f"\n🌊 KRİTİK EWMA FEATURES:")
critical_ewma = ['orders_ewma_7d', 'orders_ewma_14d', 'orders_ewma_30d',
                 'revenue_ewma_7d', 'revenue_ewma_30d']
for ewma in critical_ewma:
    if ewma in df.columns:
        print(f"   ✓ {ewma}")

# Veriyi kaydet
output_file = 'FINAL_DATASET.csv'
print(f"\n💾 Final Dataset Kaydediliyor: {output_file}")
df.to_csv(output_file, sep=';', index=False, encoding='utf-8-sig')
print(f"✓ {len(df):,} satır, {len(df.columns)} sütun kaydedildi")

# Feature listesi
important_features = {
    'LAG_FEATURES': ['orders_lag_7d', 'orders_lag_30d', 'orders_lag_90d', 
                     'revenue_lag_7d', 'revenue_lag_30d'],
    'ROLLING_FEATURES': ['orders_rolling_mean_7d', 'orders_rolling_mean_30d',
                         'orders_rolling_std_7d', 'revenue_rolling_mean_7d'],
    'EWMA_FEATURES': ['orders_ewma_7d', 'orders_ewma_30d', 'revenue_ewma_7d'],
    'TREND_FEATURES': ['wow_change_pct', 'mom_change_pct', 'is_upward_trend'],
    'SEASONALITY': ['dayofweek_sin', 'dayofweek_cos', 'month_sin', 'month_cos', 'is_weekend'],
    'BUSINESS_EVENTS': ['is_holiday', 'is_black_friday_week', 'is_christmas_shopping'],
    'DELAYS': ['delivery_delay_days', 'has_delay', 'is_significantly_delayed'],
    'CUSTOMER': ['is_new_customer', 'is_vip_customer', 'total_orders', 'recency_days'],
    'GEOGRAPHIC': ['same_state_delivery', 'from_sp', 'to_sp', 'is_remote_delivery'],
    'SELLER': ['is_top_seller', 'is_reliable_seller', 'seller_delay_rate'],
    'PRODUCT': ['is_popular_category', 'is_premium_product', 'freight_to_price_ratio']
}

import json
with open('FINAL_FEATURE_LIST.json', 'w', encoding='utf-8') as f:
    json.dump(important_features, f, indent=2, ensure_ascii=False)

print(f"✓ Feature listesi kaydedildi: FINAL_FEATURE_LIST.json")

print("\n" + "="*100)
print("✅ COMPLETE FEATURE ENGINEERING BAŞARIYLA TAMAMLANDI!")
print("="*100)
print(f"\n📁 Çıktı Dosyaları:")
print(f"   • FINAL_DATASET.csv ({len(df.columns)} sütun)")
print(f"   • FINAL_FEATURE_LIST.json (önemli feature'lar)")
print(f"\n🚀 Artık modelleme yapabilirsiniz!")
