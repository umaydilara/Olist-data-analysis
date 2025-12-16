"""
DEMAND FORECASTING FEATURES
Talep Tahmini İçin Özel Feature Engineering
==========================================

Bu script talep tahmini için kritik feature'lar oluşturur:
- Lag Features (7, 14, 30, 60, 90 gün)
- Rolling Windows (7, 14, 30 gün)
- EWMA (Exponentially Weighted Moving Average)
- Trend & Seasonality
- Holiday Effects
- Geographic Demand Patterns
"""

import pandas as pd
import numpy as np
import warnings
from datetime import datetime, timedelta

warnings.filterwarnings('ignore')

print("="*100)
print(" "*25 + "DEMAND FORECASTING FEATURES")
print("="*100)

# ============================================================================
# VERİ YÜKLEME
# ============================================================================
print("\n[ADIM 1/8] Anlamlı Feature'lı Veri Yükleniyor...")

try:
    df = pd.read_csv('dataset_meaningful_features.csv', sep=';', encoding='utf-8')
except:
    df = pd.read_csv('dataset_meaningful_features.csv', sep=';', encoding='latin-1')

# Numerik düzeltme
for col in df.select_dtypes(include=['object']).columns:
    try:
        if col in ['price', 'freight_value', 'payment_value', 'product_weight_g']:
            df[col] = pd.to_numeric(df[col].astype(str).str.replace(',', '.'), errors='coerce')
    except:
        pass

# Tarih düzeltme
df['order_purchase_timestamp'] = pd.to_datetime(df['order_purchase_timestamp'], errors='coerce')
df = df.sort_values('order_purchase_timestamp').reset_index(drop=True)

print(f"✓ Veri yüklendi: {df.shape[0]:,} satır, {df.shape[1]} sütun")

original_cols = len(df.columns)

# ============================================================================
# BÖLÜM 1: GÜNLÜK AGREGASYONlar (TEMEL)
# ============================================================================
print("\n[ADIM 2/8] Günlük Agregasyonlar Hazırlanıyor...")

# Günlük bazda sipariş metrikleri
daily_df = df.groupby(df['order_purchase_timestamp'].dt.date).agg({
    'order_id': 'count',
    'payment_value': ['sum', 'mean'],
    'price': 'mean',
    'freight_value': 'mean',
    'customer_unique_id': 'nunique',
    'product_category_name': 'nunique'
}).reset_index()

daily_df.columns = ['date', 'daily_orders', 'daily_revenue', 'daily_avg_order_value',
                    'daily_avg_price', 'daily_avg_freight', 
                    'daily_unique_customers', 'daily_unique_categories']

daily_df = daily_df.sort_values('date').reset_index(drop=True)

print(f"✓ {len(daily_df)} gün verisi oluşturuldu")
print(f"✓ Tarih aralığı: {daily_df['date'].min()} - {daily_df['date'].max()}")

# ============================================================================
# BÖLÜM 2: LAG FEATURES (7, 14, 30, 60, 90 GÜN)
# ============================================================================
print("\n[ADIM 3/8] Lag Features Oluşturuluyor (7, 14, 30, 60, 90 gün)...")

lag_periods = [7, 14, 30, 60, 90]

for lag in lag_periods:
    # Sipariş sayısı lag'leri
    daily_df[f'orders_lag_{lag}d'] = daily_df['daily_orders'].shift(lag)
    
    # Gelir lag'leri
    daily_df[f'revenue_lag_{lag}d'] = daily_df['daily_revenue'].shift(lag)
    
    # Ortalama sipariş değeri lag'leri
    daily_df[f'avg_order_value_lag_{lag}d'] = daily_df['daily_avg_order_value'].shift(lag)

print(f"✓ {len(lag_periods) * 3} lag feature oluşturuldu")

# Lag ratios (değişim oranları)
daily_df['orders_change_7d_vs_14d'] = (daily_df['orders_lag_7d'] - daily_df['orders_lag_14d']) / (daily_df['orders_lag_14d'] + 1)
daily_df['orders_change_7d_vs_30d'] = (daily_df['orders_lag_7d'] - daily_df['orders_lag_30d']) / (daily_df['orders_lag_30d'] + 1)
daily_df['orders_change_30d_vs_90d'] = (daily_df['orders_lag_30d'] - daily_df['orders_lag_90d']) / (daily_df['orders_lag_90d'] + 1)

print(f"✓ 3 lag ratio feature oluşturuldu")

# ============================================================================
# BÖLÜM 3: ROLLING WINDOW FEATURES (7, 14, 30 GÜN)
# ============================================================================
print("\n[ADIM 4/8] Rolling Window Features...")

rolling_windows = [7, 14, 30]

for window in rolling_windows:
    # Rolling mean
    daily_df[f'orders_rolling_mean_{window}d'] = daily_df['daily_orders'].rolling(
        window=window, min_periods=1
    ).mean()
    
    # Rolling std
    daily_df[f'orders_rolling_std_{window}d'] = daily_df['daily_orders'].rolling(
        window=window, min_periods=1
    ).std()
    
    # Rolling min
    daily_df[f'orders_rolling_min_{window}d'] = daily_df['daily_orders'].rolling(
        window=window, min_periods=1
    ).min()
    
    # Rolling max
    daily_df[f'orders_rolling_max_{window}d'] = daily_df['daily_orders'].rolling(
        window=window, min_periods=1
    ).max()
    
    # Rolling sum
    daily_df[f'orders_rolling_sum_{window}d'] = daily_df['daily_orders'].rolling(
        window=window, min_periods=1
    ).sum()
    
    # Revenue rolling mean
    daily_df[f'revenue_rolling_mean_{window}d'] = daily_df['daily_revenue'].rolling(
        window=window, min_periods=1
    ).mean()

print(f"✓ {len(rolling_windows) * 6} rolling window feature oluşturuldu")

# Volatility (Coefficient of Variation)
daily_df['orders_volatility_7d'] = daily_df['orders_rolling_std_7d'] / (daily_df['orders_rolling_mean_7d'] + 1)
daily_df['orders_volatility_30d'] = daily_df['orders_rolling_std_30d'] / (daily_df['orders_rolling_mean_30d'] + 1)

print(f"✓ 2 volatility feature oluşturuldu")

# ============================================================================
# BÖLÜM 4: EWMA (EXPONENTIALLY WEIGHTED MOVING AVERAGE)
# ============================================================================
print("\n[ADIM 5/8] EWMA Features...")

ewma_spans = [7, 14, 30]

for span in ewma_spans:
    # Orders EWMA
    daily_df[f'orders_ewma_{span}d'] = daily_df['daily_orders'].ewm(
        span=span, adjust=False
    ).mean()
    
    # Revenue EWMA
    daily_df[f'revenue_ewma_{span}d'] = daily_df['daily_revenue'].ewm(
        span=span, adjust=False
    ).mean()

print(f"✓ {len(ewma_spans) * 2} EWMA feature oluşturuldu")

# EWMA ratios
daily_df['ewma_7d_vs_30d_ratio'] = daily_df['orders_ewma_7d'] / (daily_df['orders_ewma_30d'] + 1)

print(f"✓ 1 EWMA ratio feature oluşturuldu")

# ============================================================================
# BÖLÜM 5: TREND & MOMENTUM INDICATORS
# ============================================================================
print("\n[ADIM 6/8] Trend & Momentum Features...")

# Linear trend (basit - günlük indeks)
daily_df['time_index'] = range(len(daily_df))
daily_df['trend_index_normalized'] = daily_df['time_index'] / len(daily_df)

# Week-over-week change
daily_df['wow_change'] = daily_df['daily_orders'] - daily_df['orders_lag_7d']
daily_df['wow_change_pct'] = (daily_df['wow_change'] / (daily_df['orders_lag_7d'] + 1)) * 100

# Month-over-month change
daily_df['mom_change'] = daily_df['daily_orders'] - daily_df['orders_lag_30d']
daily_df['mom_change_pct'] = (daily_df['mom_change'] / (daily_df['orders_lag_30d'] + 1)) * 100

# Momentum (7d vs 14d change)
daily_df['momentum_7d'] = daily_df['orders_lag_7d'] - daily_df['orders_lag_14d']
daily_df['momentum_14d'] = daily_df['orders_lag_14d'] - daily_df['orders_lag_30d']

# Acceleration (change in momentum)
daily_df['acceleration'] = daily_df['momentum_7d'] - daily_df['momentum_14d']

# Trend direction
daily_df['is_upward_trend'] = (daily_df['orders_rolling_mean_7d'] > daily_df['orders_rolling_mean_30d']).astype(int)
daily_df['is_downward_trend'] = (daily_df['orders_rolling_mean_7d'] < daily_df['orders_rolling_mean_30d']).astype(int)

# RSI-like indicator
daily_df['rsi_like_indicator'] = (daily_df['orders_rolling_mean_7d'] / (daily_df['orders_rolling_mean_30d'] + 1)) * 100

print(f"✓ 11 trend/momentum feature oluşturuldu")

# ============================================================================
# BÖLÜM 6: SEASONALITY & CYCLIC PATTERNS
# ============================================================================
print("\n[ADIM 7/8] Seasonality Features...")

# Tarih bileşenleri ekle
daily_df['dayofweek'] = pd.to_datetime(daily_df['date']).dt.dayofweek
daily_df['day'] = pd.to_datetime(daily_df['date']).dt.day
daily_df['month'] = pd.to_datetime(daily_df['date']).dt.month
daily_df['quarter'] = pd.to_datetime(daily_df['date']).dt.quarter
daily_df['dayofyear'] = pd.to_datetime(daily_df['date']).dt.dayofyear
daily_df['weekofyear'] = pd.to_datetime(daily_df['date']).dt.isocalendar().week

# Weekend effect
daily_df['is_weekend'] = (daily_df['dayofweek'] >= 5).astype(int)

# Cyclic encoding (sin/cos transformations)
daily_df['dayofweek_sin'] = np.sin(2 * np.pi * daily_df['dayofweek'] / 7)
daily_df['dayofweek_cos'] = np.cos(2 * np.pi * daily_df['dayofweek'] / 7)
daily_df['month_sin'] = np.sin(2 * np.pi * daily_df['month'] / 12)
daily_df['month_cos'] = np.cos(2 * np.pi * daily_df['month'] / 12)
daily_df['dayofyear_sin'] = np.sin(2 * np.pi * daily_df['dayofyear'] / 365)
daily_df['dayofyear_cos'] = np.cos(2 * np.pi * daily_df['dayofyear'] / 365)

# Seasonal patterns
daily_df['is_month_start'] = (daily_df['day'] <= 5).astype(int)
daily_df['is_month_end'] = (daily_df['day'] >= 25).astype(int)

# Black Friday / Christmas season
daily_df['is_black_friday_month'] = (daily_df['month'] == 11).astype(int)
daily_df['is_christmas_month'] = (daily_df['month'] == 12).astype(int)

print(f"✓ 16 seasonality feature oluşturuldu")

# ============================================================================
# BÖLÜM 7: CATEGORY & GEOGRAPHIC AGGREGATIONS
# ============================================================================
print("\n[ADIM 8/8] Category & Geographic Demand Features...")

# Top kategoriler için günlük siparişler
top_categories = df['product_category_name'].value_counts().head(5).index.tolist()

for i, category in enumerate(top_categories):
    category_daily = df[df['product_category_name'] == category].groupby(
        df['order_purchase_timestamp'].dt.date
    ).size().reset_index(name=f'category_{i+1}_orders')
    
    daily_df = daily_df.merge(category_daily, left_on='date', right_on='order_purchase_timestamp', how='left')
    daily_df = daily_df.drop(columns=['order_purchase_timestamp'])
    daily_df[f'category_{i+1}_orders'] = daily_df[f'category_{i+1}_orders'].fillna(0)
    
    # Lag for top category
    daily_df[f'category_{i+1}_orders_lag7'] = daily_df[f'category_{i+1}_orders'].shift(7)

print(f"✓ {len(top_categories) * 2} category demand feature oluşturuldu")

# Top eyaletler için günlük siparişler
top_states = df['customer_state'].value_counts().head(3).index.tolist()

for i, state in enumerate(top_states):
    state_daily = df[df['customer_state'] == state].groupby(
        df['order_purchase_timestamp'].dt.date
    ).size().reset_index(name=f'state_{state}_orders')
    
    daily_df = daily_df.merge(state_daily, left_on='date', right_on='order_purchase_timestamp', how='left')
    daily_df = daily_df.drop(columns=['order_purchase_timestamp'])
    daily_df[f'state_{state}_orders'] = daily_df[f'state_{state}_orders'].fillna(0)
    
    # Lag for top state
    daily_df[f'state_{state}_orders_lag7'] = daily_df[f'state_{state}_orders'].shift(7)

print(f"✓ {len(top_states) * 2} geographic demand feature oluşturuldu")

# ============================================================================
# MERGE BACK TO MAIN DATAFRAME
# ============================================================================
print("\n📊 Günlük Feature'ları Ana Veri Setine Ekleniyor...")

# Ana veri setine günlük feature'ları ekle
df['order_date'] = df['order_purchase_timestamp'].dt.date
df = df.merge(daily_df, left_on='order_date', right_on='date', how='left')
df = df.drop(columns=['date'])

# ============================================================================
# FEATURE ÖZET
# ============================================================================
print("\n" + "="*100)
print(" "*25 + "DEMAND FORECASTING FEATURES TAMAMLANDI")
print("="*100)

new_features = len(df.columns) - original_cols
print(f"\n📊 Feature İstatistikleri:")
print(f"   Başlangıç: {original_cols} sütun")
print(f"   Eklenen: {new_features} feature")
print(f"   Toplam: {len(df.columns)} sütun")

print(f"\n📋 Talep Tahmini Feature Grupları:")
print(f"   1. Lag Features (7, 14, 30, 60, 90d): 15 feature")
print(f"   2. Lag Ratios: 3 feature")
print(f"   3. Rolling Windows (7, 14, 30d): 18 feature")
print(f"   4. Volatility: 2 feature")
print(f"   5. EWMA (7, 14, 30d): 6 feature")
print(f"   6. EWMA Ratios: 1 feature")
print(f"   7. Trend & Momentum: 11 feature")
print(f"   8. Seasonality & Cyclic: 16 feature")
print(f"   9. Category Demand (Top 5): 10 feature")
print(f"   10. Geographic Demand (Top 3): 6 feature")
print(f"   11. Daily Metrics: 8 feature")
print(f"   {'─'*50}")
print(f"   TOPLAM: 96 talep tahmini feature")

# Kritik feature'ları listele
print(f"\n🎯 KRİTİK LAG FEATURES:")
print(f"   • orders_lag_7d, orders_lag_14d, orders_lag_30d, orders_lag_60d, orders_lag_90d")
print(f"   • revenue_lag_7d, revenue_lag_30d, revenue_lag_90d")
print(f"   • avg_order_value_lag_7d, avg_order_value_lag_30d")

print(f"\n📈 KRİTİK TREND FEATURES:")
print(f"   • orders_rolling_mean_7d, orders_rolling_mean_30d")
print(f"   • orders_ewma_7d, orders_ewma_30d")
print(f"   • wow_change_pct, mom_change_pct")
print(f"   • is_upward_trend, momentum_7d")

print(f"\n🔄 KRİTİK SEASONALITY FEATURES:")
print(f"   • dayofweek_sin, dayofweek_cos")
print(f"   • month_sin, month_cos")
print(f"   • is_weekend, is_black_friday_month, is_christmas_month")

# Veriyi kaydet
output_file = 'final_demand_forecasting_dataset.csv'
print(f"\n💾 Final Dataset Kaydediliyor: {output_file}")
df.to_csv(output_file, sep=';', index=False, encoding='utf-8-sig')
print(f"✓ {len(df):,} satır, {len(df.columns)} sütun kaydedildi")

# Feature summary
important_features = [
    'orders_lag_7d', 'orders_lag_14d', 'orders_lag_30d', 'orders_lag_60d', 'orders_lag_90d',
    'revenue_lag_7d', 'revenue_lag_30d', 'revenue_lag_90d',
    'orders_rolling_mean_7d', 'orders_rolling_mean_14d', 'orders_rolling_mean_30d',
    'orders_rolling_std_7d', 'orders_rolling_std_30d',
    'orders_ewma_7d', 'orders_ewma_14d', 'orders_ewma_30d',
    'wow_change_pct', 'mom_change_pct',
    'momentum_7d', 'acceleration',
    'is_upward_trend', 'orders_volatility_7d',
    'dayofweek_sin', 'dayofweek_cos', 'month_sin', 'month_cos',
    'is_weekend', 'is_black_friday_month', 'is_christmas_month'
]

feature_importance_df = pd.DataFrame({
    'feature': important_features,
    'category': ['lag']*8 + ['rolling']*5 + ['ewma']*3 + ['trend']*4 + 
                ['seasonality']*9
})

feature_importance_df.to_csv('feature_engineering_outputs/demand_forecasting_features.csv', index=False)
print(f"✓ Feature listesi kaydedildi: demand_forecasting_features.csv")

print("\n" + "="*100)
print("✅ TALEP TAHMİNİ FEATURE'LARI BAŞARIYLA OLUŞTURULDU!")
print("="*100)
print(f"\n🚀 Sonraki Adım: Feature Selection & Model Training")
print(f"   • Correlation analysis")
print(f"   • Feature importance (Random Forest / XGBoost)")
print(f"   • Model: ARIMA, Prophet, LSTM, XGBoost")
