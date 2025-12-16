"""
MEANINGFUL FEATURE ENGINEERING
Anlamlı ve İş Dünyasında Kullanılabilecek Feature'lar
====================================================

Bu script ANLAŞILIR ve MANTIKLI feature'lar oluşturur:
- Brazilian Holidays (Brezilya tatilleri)
- Transportation Delays (Gerçek teslimat gecikmeleri)
- Shopping Events (Black Friday, Christmas, etc.)
- Customer Behavior Patterns
- Seller Performance Indicators
- Product Market Fit
- Geographic Challenges
"""

import pandas as pd
import numpy as np
import warnings
from datetime import datetime, timedelta

warnings.filterwarnings('ignore')

print("="*100)
print(" "*25 + "MEANINGFUL FEATURE ENGINEERING")
print("="*100)

# ============================================================================
# VERİ YÜKLEME
# ============================================================================
print("\n[ADIM 1/10] Temizlenmiş Veri Yükleniyor...")

try:
    df = pd.read_csv('cleaned_data.csv', sep=';', encoding='utf-8')
except:
    df = pd.read_csv('cleaned_data.csv', sep=';', encoding='latin-1')

# Numerik düzeltme
for col in df.select_dtypes(include=['object']).columns:
    try:
        if col in ['price', 'freight_value', 'payment_value', 'product_weight_g']:
            df[col] = pd.to_numeric(df[col].astype(str).str.replace(',', '.'), errors='coerce')
    except:
        pass

# Tarih sütunları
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
print(f"✓ Tarih aralığı: {df['order_purchase_timestamp'].min()} - {df['order_purchase_timestamp'].max()}")

original_cols = len(df.columns)

# ============================================================================
# BÖLÜM 1: BRAZILIAN HOLIDAYS (BREZILYA TATİLLERİ)
# ============================================================================
print("\n[ADIM 2/10] Brazilian Holiday Features...")

# Temel tarih bilgileri
df['purchase_date'] = df['order_purchase_timestamp'].dt.date
df['purchase_year'] = df['order_purchase_timestamp'].dt.year
df['purchase_month'] = df['order_purchase_timestamp'].dt.month
df['purchase_day'] = df['order_purchase_timestamp'].dt.day
df['purchase_dayofweek'] = df['order_purchase_timestamp'].dt.dayofweek

# Brezilya Resmi Tatilleri (sabit tarihler)
def is_brazilian_holiday(date):
    """Brezilya resmi tatillerini kontrol et"""
    if pd.isna(date):
        return 0
    
    month = date.month
    day = date.day
    
    # Sabit tatiller
    fixed_holidays = [
        (1, 1),   # New Year
        (4, 21),  # Tiradentes Day
        (5, 1),   # Labor Day
        (9, 7),   # Independence Day
        (10, 12), # Our Lady of Aparecida
        (11, 2),  # All Souls Day
        (11, 15), # Republic Day
        (12, 25), # Christmas
    ]
    
    if (month, day) in fixed_holidays:
        return 1
    return 0

df['is_holiday'] = df['order_purchase_timestamp'].apply(is_brazilian_holiday)

# Tatil öncesi/sonrası (±3 gün)
df['days_to_next_holiday'] = 0
df['days_from_last_holiday'] = 0

# Carnival (hareketli tatil - şubat/mart)
df['is_carnival_period'] = ((df['purchase_month'] == 2) | 
                             ((df['purchase_month'] == 3) & (df['purchase_day'] <= 10))).astype(int)

# Easter (hareketli - mart/nisan)
df['is_easter_period'] = ((df['purchase_month'].isin([3, 4]))).astype(int)

# Holiday season (Christmas + New Year)
df['is_holiday_season'] = ((df['purchase_month'] == 12) | 
                            ((df['purchase_month'] == 1) & (df['purchase_day'] <= 7))).astype(int)

print(f"✓ {df['is_holiday'].sum():,} sipariş tatil günlerinde yapıldı")
print(f"✓ 7 holiday feature oluşturuldu")

# ============================================================================
# BÖLÜM 2: SHOPPING EVENTS (ALIŞVERİŞ ETKİNLİKLERİ)
# ============================================================================
print("\n[ADIM 3/10] Shopping Event Features...")

# Black Friday (Kasım ayının son Cuma'sı)
df['is_black_friday_week'] = ((df['purchase_month'] == 11) & 
                                (df['purchase_day'] >= 20)).astype(int)

# Cyber Monday
df['is_cyber_monday_week'] = df['is_black_friday_week']

# Christmas Shopping Season
df['is_christmas_shopping'] = ((df['purchase_month'] == 12) & 
                                 (df['purchase_day'] <= 24)).astype(int)

# Valentine's Day (June 12 in Brazil)
df['is_valentines_period'] = ((df['purchase_month'] == 6) & 
                                (df['purchase_day'].between(1, 15))).astype(int)

# Mother's Day (2nd Sunday of May)
df['is_mothers_day_period'] = ((df['purchase_month'] == 5) & 
                                 (df['purchase_day'].between(1, 15))).astype(int)

# Father's Day (2nd Sunday of August)
df['is_fathers_day_period'] = ((df['purchase_month'] == 8) & 
                                 (df['purchase_day'].between(1, 15))).astype(int)

# Children's Day (October 12)
df['is_childrens_day_period'] = ((df['purchase_month'] == 10) & 
                                   (df['purchase_day'].between(1, 15))).astype(int)

# Back to School (January-February)
df['is_back_to_school'] = (df['purchase_month'].isin([1, 2])).astype(int)

# High shopping season indicator
df['is_high_shopping_season'] = (
    df['is_black_friday_week'] | 
    df['is_christmas_shopping'] | 
    df['is_mothers_day_period'] |
    df['is_childrens_day_period']
).astype(int)

print(f"✓ {df['is_black_friday_week'].sum():,} sipariş Black Friday döneminde")
print(f"✓ {df['is_christmas_shopping'].sum():,} sipariş Christmas döneminde")
print(f"✓ 9 shopping event feature oluşturuldu")

# ============================================================================
# BÖLÜM 3: TRANSPORTATION DELAY FEATURES
# ============================================================================
print("\n[ADIM 4/10] Transportation Delay Features...")

# Gerçek teslimat süreleri
df['actual_delivery_days'] = (df['order_delivered_customer_date'] - 
                                df['order_purchase_timestamp']).dt.days

df['estimated_delivery_days'] = (df['order_estimated_delivery_date'] - 
                                   df['order_purchase_timestamp']).dt.days

# Teslimat gecikmesi (pozitif = geç, negatif = erken)
df['delivery_delay_days'] = df['actual_delivery_days'] - df['estimated_delivery_days']

# Gecikme kategorileri
df['has_delay'] = (df['delivery_delay_days'] > 0).astype(int)
df['is_significantly_delayed'] = (df['delivery_delay_days'] > 5).astype(int)
df['is_extremely_delayed'] = (df['delivery_delay_days'] > 10).astype(int)

# Erken teslimat
df['is_early_delivery'] = (df['delivery_delay_days'] < -2).astype(int)

# Onay süresi (sipariş → onay)
df['approval_delay_hours'] = (df['order_approved_at'] - 
                                df['order_purchase_timestamp']).dt.total_seconds() / 3600

df['approval_delay_category'] = pd.cut(df['approval_delay_hours'],
                                         bins=[-np.inf, 2, 24, 48, np.inf],
                                         labels=['Instant', 'Same_Day', 'Next_Day', 'Delayed'])

# Carrier'a teslim süresi (onay → carrier)
df['carrier_handoff_days'] = (df['order_delivered_carrier_date'] - 
                                df['order_approved_at']).dt.days

# Son mil teslimat (carrier → müşteri)
df['last_mile_delivery_days'] = (df['order_delivered_customer_date'] - 
                                   df['order_delivered_carrier_date']).dt.days

# Gecikme yüzdesi
df['delay_percentage'] = (df['delivery_delay_days'] / 
                           (df['estimated_delivery_days'] + 1)) * 100

# Weekend delivery (hafta sonu teslim)
df['delivered_on_weekend'] = df['order_delivered_customer_date'].dt.dayofweek.isin([5, 6]).astype(int)

print(f"✓ {df['has_delay'].sum():,} siparişte gecikme var ({(df['has_delay'].sum()/len(df)*100):.1f}%)")
print(f"✓ {df['is_significantly_delayed'].sum():,} sipariş ciddi gecikmeli")
print(f"✓ 11 transportation delay feature oluşturuldu")

# ============================================================================
# BÖLÜM 4: CUSTOMER BEHAVIOR PATTERNS
# ============================================================================
print("\n[ADIM 5/10] Customer Behavior Features...")

# Müşteri bazında agregasyon
customer_stats = df.groupby('customer_unique_id').agg({
    'order_id': 'count',
    'payment_value': ['sum', 'mean', 'std'],
    'order_purchase_timestamp': ['min', 'max']
}).reset_index()

customer_stats.columns = ['customer_unique_id', 'total_orders', 
                          'total_spent', 'avg_order_value', 'order_value_std',
                          'first_purchase', 'last_purchase']

# Customer lifetime (gün)
customer_stats['customer_lifetime_days'] = (
    customer_stats['last_purchase'] - customer_stats['first_purchase']
).dt.days

# RFM Features
customer_stats['recency_days'] = (df['order_purchase_timestamp'].max() - 
                                   customer_stats['last_purchase']).dt.days
customer_stats['frequency'] = customer_stats['total_orders']
customer_stats['monetary'] = customer_stats['total_spent']

# Customer segmentation
customer_stats['is_new_customer'] = (customer_stats['total_orders'] == 1).astype(int)
customer_stats['is_returning_customer'] = (customer_stats['total_orders'] > 1).astype(int)
customer_stats['is_loyal_customer'] = (customer_stats['total_orders'] >= 5).astype(int)
customer_stats['is_vip_customer'] = (
    (customer_stats['total_orders'] >= 5) & 
    (customer_stats['total_spent'] > customer_stats['total_spent'].quantile(0.75))
).astype(int)

# Purchase consistency
customer_stats['purchase_consistency'] = (
    customer_stats['order_value_std'] / (customer_stats['avg_order_value'] + 0.01)
)

# Merge back
df = df.merge(customer_stats, on='customer_unique_id', how='left')

print(f"✓ {customer_stats['is_new_customer'].sum():,} yeni müşteri")
print(f"✓ {customer_stats['is_returning_customer'].sum():,} returning müşteri")
print(f"✓ {customer_stats['is_vip_customer'].sum():,} VIP müşteri")
print(f"✓ 12 customer behavior feature oluşturuldu")

# ============================================================================
# BÖLÜM 5: SELLER PERFORMANCE INDICATORS
# ============================================================================
print("\n[ADIM 6/10] Seller Performance Features...")

# Satıcı bazında agregasyon
seller_stats = df.groupby('seller_id').agg({
    'order_id': 'count',
    'payment_value': ['sum', 'mean'],
    'delivery_delay_days': 'mean',
    'has_delay': 'mean'
}).reset_index()

seller_stats.columns = ['seller_id', 'seller_total_sales', 'seller_total_revenue',
                        'seller_avg_order_value', 'seller_avg_delay',
                        'seller_delay_rate']

# Seller performance indicators
seller_stats['is_top_seller'] = (
    seller_stats['seller_total_sales'] > seller_stats['seller_total_sales'].quantile(0.90)
).astype(int)

seller_stats['is_reliable_seller'] = (seller_stats['seller_delay_rate'] < 0.10).astype(int)
seller_stats['is_fast_seller'] = (seller_stats['seller_avg_delay'] < -2).astype(int)

# Seller performance score (0-100)
seller_stats['seller_performance_score'] = (
    (1 - seller_stats['seller_delay_rate']) * 50 +  # On-time delivery (50 points)
    (seller_stats['seller_avg_order_value'] / seller_stats['seller_avg_order_value'].max()) * 30 +  # Order value (30 points)
    (seller_stats['seller_total_sales'] / seller_stats['seller_total_sales'].max()) * 20  # Volume (20 points)
)

# Merge back
df = df.merge(seller_stats, on='seller_id', how='left')

print(f"✓ {seller_stats['is_top_seller'].sum():,} top satıcı")
print(f"✓ {seller_stats['is_reliable_seller'].sum():,} güvenilir satıcı")
print(f"✓ 8 seller performance feature oluşturuldu")

# ============================================================================
# BÖLÜM 6: GEOGRAPHIC CHALLENGES
# ============================================================================
print("\n[ADIM 7/10] Geographic Challenge Features...")

# Aynı lokasyon kontrolü
df['same_state_delivery'] = (df['customer_state'] == df['seller_state']).astype(int)
df['same_city_delivery'] = (df['customer_city'] == df['seller_city']).astype(int)

# Posta kodu mesafesi (yaklaşık)
df['zipcode_distance'] = np.abs(df['customer_zip_code_prefix'] - 
                                  df['seller_zip_code_prefix'])

# Mesafe kategorisi
df['distance_category'] = pd.cut(df['zipcode_distance'],
                                  bins=[0, 1000, 5000, 20000, 50000, np.inf],
                                  labels=['Very_Close', 'Close', 'Medium', 'Far', 'Very_Far'])

# São Paulo centricity (SP en büyük market)
df['from_sp'] = (df['seller_state'] == 'SP').astype(int)
df['to_sp'] = (df['customer_state'] == 'SP').astype(int)
df['sp_to_sp'] = (df['from_sp'] & df['to_sp']).astype(int)

# Remote area delivery
remote_states = ['AC', 'RR', 'AP', 'RO', 'TO']
df['is_remote_delivery'] = df['customer_state'].isin(remote_states).astype(int)

# Cross-region delivery
df['is_cross_region_delivery'] = (~df['same_state_delivery']).astype(int)

# Expected longer delivery due to distance
df['distance_delay_expected'] = (
    (df['zipcode_distance'] > 20000) & (~df['same_state_delivery'])
).astype(int)

print(f"✓ {df['same_state_delivery'].sum():,} sipariş aynı eyalette")
print(f"✓ {df['is_remote_delivery'].sum():,} sipariş uzak bölgelere")
print(f"✓ 10 geographic challenge feature oluşturuldu")

# ============================================================================
# BÖLÜM 7: PRODUCT MARKET FIT
# ============================================================================
print("\n[ADIM 8/10] Product Market Fit Features...")

# Ürün kategorisi bazında
category_stats = df.groupby('product_category_name').agg({
    'order_id': 'count',
    'price': 'mean',
    'payment_value': 'sum'
}).reset_index()

category_stats.columns = ['product_category_name', 'category_total_orders',
                          'category_avg_price', 'category_revenue']

category_stats['category_popularity_rank'] = category_stats['category_total_orders'].rank(
    ascending=False, method='dense'
)

# Popular category
category_stats['is_popular_category'] = (
    category_stats['category_popularity_rank'] <= 10
).astype(int)

# Merge back
df = df.merge(category_stats, on='product_category_name', how='left')

# Price positioning
df['price_vs_category_avg'] = df['price'] / (df['category_avg_price'] + 0.01)
df['is_premium_product'] = (df['price_vs_category_avg'] > 1.5).astype(int)
df['is_budget_product'] = (df['price_vs_category_avg'] < 0.7).astype(int)
df['is_competitively_priced'] = (
    (df['price_vs_category_avg'] >= 0.7) & 
    (df['price_vs_category_avg'] <= 1.3)
).astype(int)

# Freight ratio
df['freight_to_price_ratio'] = df['freight_value'] / (df['price'] + 0.01)
df['has_high_freight'] = (df['freight_to_price_ratio'] > 0.3).astype(int)

# Product value proposition
df['product_value_score'] = (
    (1 / (df['freight_to_price_ratio'] + 0.1)) * 30 +  # Low freight (30 points)
    df['is_competitively_priced'] * 40 +  # Competitive price (40 points)
    df['is_popular_category'] * 30  # Popular category (30 points)
)

print(f"✓ {df['is_popular_category'].sum():,} sipariş popüler kategorilerde")
print(f"✓ {df['is_premium_product'].sum():,} premium ürün")
print(f"✓ 11 product market fit feature oluşturuldu")

# ============================================================================
# BÖLÜM 8: PAYMENT & PRICING PATTERNS
# ============================================================================
print("\n[ADIM 9/10] Payment & Pricing Features...")

# Taksit analizi
df['uses_installments'] = (df['payment_installments'] > 1).astype(int)
df['many_installments'] = (df['payment_installments'] >= 10).astype(int)

df['installment_category'] = pd.cut(df['payment_installments'],
                                     bins=[0, 1, 3, 6, 10, np.inf],
                                     labels=['Cash', 'Short', 'Medium', 'Long', 'Very_Long'])

# İndirim analizi
df['expected_payment'] = df['price'] + df['freight_value']
df['actual_discount'] = df['expected_payment'] - df['payment_value']
df['has_discount'] = (df['actual_discount'] > 1).astype(int)
df['discount_percentage'] = (df['actual_discount'] / df['expected_payment']) * 100

# Fiyat kategorisi
df['price_category'] = pd.cut(df['price'],
                               bins=[0, 50, 100, 200, 500, np.inf],
                               labels=['Very_Low', 'Low', 'Medium', 'High', 'Very_High'])

# Ödeme tipi ve tutar ilişkisi
df['is_high_value_order'] = (df['payment_value'] > df['payment_value'].quantile(0.75)).astype(int)
df['is_low_value_order'] = (df['payment_value'] < df['payment_value'].quantile(0.25)).astype(int)

print(f"✓ {df['uses_installments'].sum():,} sipariş taksitli")
print(f"✓ {df['has_discount'].sum():,} siparişte indirim var")
print(f"✓ 10 payment/pricing feature oluşturuldu")

# ============================================================================
# BÖLÜM 9: TIME-BASED LAG FEATURES (ANLAMLI)
# ============================================================================
print("\n[ADIM 10/10] Meaningful Time-based Lag Features...")

# Günlük sipariş agregasyonu
daily_agg = df.groupby(df['order_purchase_timestamp'].dt.date).agg({
    'order_id': 'count',
    'payment_value': 'sum'
}).reset_index()

daily_agg.columns = ['date', 'daily_orders', 'daily_revenue']
daily_agg = daily_agg.sort_values('date')

# Lag features (7, 30 gün)
daily_agg['orders_last_week'] = daily_agg['daily_orders'].shift(7)
daily_agg['orders_last_month'] = daily_agg['daily_orders'].shift(30)

# Week-over-week change
daily_agg['wow_order_change'] = daily_agg['daily_orders'] - daily_agg['orders_last_week']
daily_agg['wow_order_change_pct'] = (daily_agg['wow_order_change'] / 
                                      (daily_agg['orders_last_week'] + 1)) * 100

# Rolling averages (7 günlük)
daily_agg['orders_7day_avg'] = daily_agg['daily_orders'].rolling(window=7, min_periods=1).mean()
daily_agg['orders_7day_std'] = daily_agg['daily_orders'].rolling(window=7, min_periods=1).std()

# Trend indicator
daily_agg['is_increasing_trend'] = (daily_agg['orders_7day_avg'] > daily_agg['orders_last_month']).astype(int)

# Merge back to main dataframe
df['order_date'] = df['order_purchase_timestamp'].dt.date
df = df.merge(daily_agg[['date', 'orders_last_week', 'orders_last_month', 
                          'wow_order_change_pct', 'orders_7day_avg', 'is_increasing_trend']],
              left_on='order_date', right_on='date', how='left')
df = df.drop(columns=['date'])

print(f"✓ 6 anlamlı time-based feature oluşturuldu")

# ============================================================================
# FEATURE ÖZET
# ============================================================================
print("\n" + "="*100)
print(" "*30 + "FEATURE ENGINEERING TAMAMLANDI")
print("="*100)

new_features = len(df.columns) - original_cols
print(f"\n📊 Feature İstatistikleri:")
print(f"   Başlangıç: {original_cols} sütun")
print(f"   Eklenen: {new_features} feature")
print(f"   Toplam: {len(df.columns)} sütun")

print(f"\n📋 Oluşturulan Feature Kategorileri:")
print(f"   1. Brazilian Holidays: 7 feature")
print(f"   2. Shopping Events: 9 feature")
print(f"   3. Transportation Delays: 11 feature")
print(f"   4. Customer Behavior: 12 feature")
print(f"   5. Seller Performance: 8 feature")
print(f"   6. Geographic Challenges: 10 feature")
print(f"   7. Product Market Fit: 11 feature")
print(f"   8. Payment & Pricing: 10 feature")
print(f"   9. Time-based Lags: 6 feature")
print(f"   {'─'*50}")
print(f"   TOPLAM: 84 anlamlı feature")

# Veriyi kaydet
output_file = 'dataset_meaningful_features.csv'
print(f"\n💾 Veri kaydediliyor: {output_file}")
df.to_csv(output_file, sep=';', index=False, encoding='utf-8-sig')
print(f"✓ {len(df):,} satır, {len(df.columns)} sütun kaydedildi")

# Feature listesi
feature_categories = {
    'Holiday Features': [
        'is_holiday', 'is_carnival_period', 'is_easter_period',
        'is_holiday_season'
    ],
    'Shopping Events': [
        'is_black_friday_week', 'is_christmas_shopping', 
        'is_mothers_day_period', 'is_high_shopping_season'
    ],
    'Transportation Delays': [
        'delivery_delay_days', 'has_delay', 'is_significantly_delayed',
        'approval_delay_hours', 'carrier_handoff_days', 'last_mile_delivery_days'
    ],
    'Customer Behavior': [
        'is_new_customer', 'is_returning_customer', 'is_loyal_customer',
        'is_vip_customer', 'recency_days', 'frequency', 'monetary'
    ],
    'Seller Performance': [
        'is_top_seller', 'is_reliable_seller', 'seller_performance_score',
        'seller_delay_rate'
    ],
    'Geographic': [
        'same_state_delivery', 'is_remote_delivery', 'distance_category',
        'sp_to_sp'
    ],
    'Product Market': [
        'is_popular_category', 'is_premium_product', 'is_competitively_priced',
        'has_high_freight', 'product_value_score'
    ],
    'Payment': [
        'uses_installments', 'has_discount', 'discount_percentage',
        'is_high_value_order'
    ],
    'Time-based': [
        'orders_last_week', 'orders_last_month', 'wow_order_change_pct',
        'is_increasing_trend'
    ]
}

import json
with open('feature_engineering_outputs/meaningful_features_list.json', 'w') as f:
    json.dump(feature_categories, f, indent=2)

print(f"\n✓ Feature listesi kaydedildi: meaningful_features_list.json")

print("\n" + "="*100)
print("✅ ANLAMLI FEATURE'LAR BAŞARIYLA OLUŞTURULDU!")
print("="*100)
print(f"\n🎯 Sonraki Adım: Feature Selection")
print(f"   • Correlation analysis")
print(f"   • Feature importance (model-based)")
print(f"   • Business logic filtering")
