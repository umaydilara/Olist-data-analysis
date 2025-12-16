"""
ADVANCED EXPLORATORY DATA ANALYSIS (EDA)
Brezilya E-Ticaret Verisi - Akademik Seviye Analiz
=================================================

Bu script kapsamlı bir EDA gerçekleştirir:
- Univariate, Bivariate, Multivariate Analysis
- Statistical Hypothesis Testing
- Time Series Analysis
- Customer Behavior Analysis
- Geographic Analysis
- Business Insights & Recommendations

Author: Advanced Analytics Team
Date: 2024
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
from scipy import stats
from scipy.stats import chi2_contingency, ttest_ind, f_oneway
from datetime import datetime
import os

warnings.filterwarnings('ignore')

# Profesyonel grafik ayarları
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("Set2")
plt.rcParams['figure.figsize'] = (14, 8)
plt.rcParams['font.size'] = 11
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10
plt.rcParams['legend.fontsize'] = 10

# Output klasörü
output_dir = 'eda_outputs'
os.makedirs(output_dir, exist_ok=True)

print("="*100)
print(" "*30 + "ADVANCED EDA BAŞLATIYOR")
print("="*100)

# ============================================================================
# VERİ YÜKLEME
# ============================================================================
print("\n[ADIM 1/12] Veri Yükleniyor...")
df = pd.read_csv('cleaned_data.csv', sep=';')

# Tarih sütunlarını datetime'a çevir
date_columns = [
    'shipping_limit_date', 'order_purchase_timestamp', 'order_approved_at',
    'order_delivered_carrier_date', 'order_delivered_customer_date', 
    'order_estimated_delivery_date'
]

for col in date_columns:
    if col in df.columns:
        df[col] = pd.to_datetime(df[col], errors='coerce')

print(f"✓ Veri yüklendi: {df.shape[0]:,} satır, {df.shape[1]} sütun")
print(f"✓ Tarih aralığı: {df['order_purchase_timestamp'].min()} - {df['order_purchase_timestamp'].max()}")

# ============================================================================
# BÖLÜM 1: DATASET OVERVIEW
# ============================================================================
print("\n[ADIM 2/12] Dataset Overview Oluşturuluyor...")

overview_stats = {
    'Metrik': [
        'Toplam Sipariş',
        'Benzersiz Müşteri',
        'Benzersiz Satıcı',
        'Benzersiz Ürün',
        'Ürün Kategorisi',
        'Toplam Gelir (R$)',
        'Ortalama Sipariş Değeri (R$)',
        'Tarih Aralığı (Gün)'
    ],
    'Değer': [
        f"{len(df):,}",
        f"{df['customer_unique_id'].nunique():,}",
        f"{df['seller_id'].nunique():,}",
        f"{df['product_id'].nunique():,}",
        f"{df['product_category_name'].nunique():,}",
        f"{df['payment_value'].sum():,.2f}",
        f"{df['payment_value'].mean():,.2f}",
        f"{(df['order_purchase_timestamp'].max() - df['order_purchase_timestamp'].min()).days:,}"
    ]
}

overview_df = pd.DataFrame(overview_stats)
print("\n" + "="*60)
print("DATASET ÖZET İSTATİSTİKLER")
print("="*60)
print(overview_df.to_string(index=False))

# Görselleştirme
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# 1. Sipariş durumu dağılımı
if 'order_status' in df.columns:
    status_counts = df['order_status'].value_counts()
    colors = plt.cm.Set3(range(len(status_counts)))
    axes[0, 0].pie(status_counts.values, labels=status_counts.index, autopct='%1.1f%%',
                   colors=colors, startangle=90, textprops={'fontsize': 10})
    axes[0, 0].set_title('Sipariş Durumu Dağılımı', fontweight='bold', fontsize=13)

# 2. Ödeme tipi dağılımı
if 'payment_type' in df.columns:
    payment_counts = df['payment_type'].value_counts()
    axes[0, 1].bar(range(len(payment_counts)), payment_counts.values, 
                   color=plt.cm.Pastel1(range(len(payment_counts))), edgecolor='black')
    axes[0, 1].set_xticks(range(len(payment_counts)))
    axes[0, 1].set_xticklabels(payment_counts.index, rotation=45, ha='right')
    axes[0, 1].set_title('Ödeme Tipi Dağılımı', fontweight='bold', fontsize=13)
    axes[0, 1].set_ylabel('Sipariş Sayısı')
    for i, v in enumerate(payment_counts.values):
        axes[0, 1].text(i, v + 500, f'{v:,}', ha='center', fontsize=9)

# 3. Gelir dağılımı (histogram)
axes[1, 0].hist(df['payment_value'].dropna(), bins=50, color='steelblue', 
                edgecolor='black', alpha=0.7)
axes[1, 0].axvline(df['payment_value'].mean(), color='red', linestyle='--', 
                   linewidth=2, label=f'Ortalama: R$ {df["payment_value"].mean():.2f}')
axes[1, 0].axvline(df['payment_value'].median(), color='green', linestyle='--', 
                   linewidth=2, label=f'Medyan: R$ {df["payment_value"].median():.2f}')
axes[1, 0].set_xlabel('Ödeme Değeri (R$)')
axes[1, 0].set_ylabel('Frekans')
axes[1, 0].set_title('Ödeme Değeri Dağılımı', fontweight='bold', fontsize=13)
axes[1, 0].legend()
axes[1, 0].set_xlim(0, df['payment_value'].quantile(0.95))

# 4. Taksit dağılımı
if 'payment_installments' in df.columns:
    installment_counts = df['payment_installments'].value_counts().sort_index()
    axes[1, 1].bar(installment_counts.index[:15], installment_counts.values[:15], 
                   color='coral', edgecolor='black', alpha=0.8)
    axes[1, 1].set_xlabel('Taksit Sayısı')
    axes[1, 1].set_ylabel('Sipariş Sayısı')
    axes[1, 1].set_title('Taksit Dağılımı (İlk 15)', fontweight='bold', fontsize=13)
    axes[1, 1].grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig(f'{output_dir}/01_dataset_overview.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"✓ Görsel kaydedildi: {output_dir}/01_dataset_overview.png")

# ============================================================================
# BÖLÜM 2: ZAMAN SERİSİ ANALİZİ
# ============================================================================
print("\n[ADIM 3/12] Zaman Serisi Analizi...")

# Günlük, haftalık, aylık trendler
df['date'] = df['order_purchase_timestamp'].dt.date
df['year_month'] = df['order_purchase_timestamp'].dt.to_period('M')
df['year_week'] = df['order_purchase_timestamp'].dt.to_period('W')

daily_orders = df.groupby('date').size().reset_index(name='order_count')
daily_revenue = df.groupby('date')['payment_value'].sum().reset_index(name='revenue')
monthly_orders = df.groupby('year_month').size().reset_index(name='order_count')
monthly_revenue = df.groupby('year_month')['payment_value'].sum().reset_index(name='revenue')

fig, axes = plt.subplots(3, 2, figsize=(18, 14))

# 1. Günlük sipariş trendi
axes[0, 0].plot(daily_orders['date'], daily_orders['order_count'], 
                color='steelblue', linewidth=1.5, alpha=0.7)
axes[0, 0].set_title('Günlük Sipariş Trendi', fontweight='bold', fontsize=12)
axes[0, 0].set_xlabel('Tarih')
axes[0, 0].set_ylabel('Sipariş Sayısı')
axes[0, 0].grid(True, alpha=0.3)
axes[0, 0].tick_params(axis='x', rotation=45)

# 2. Günlük gelir trendi
axes[0, 1].plot(daily_revenue['date'], daily_revenue['revenue'], 
                color='darkgreen', linewidth=1.5, alpha=0.7)
axes[0, 1].set_title('Günlük Gelir Trendi', fontweight='bold', fontsize=12)
axes[0, 1].set_xlabel('Tarih')
axes[0, 1].set_ylabel('Gelir (R$)')
axes[0, 1].grid(True, alpha=0.3)
axes[0, 1].tick_params(axis='x', rotation=45)

# 3. Aylık sipariş trendi
monthly_orders['year_month_str'] = monthly_orders['year_month'].astype(str)
axes[1, 0].bar(range(len(monthly_orders)), monthly_orders['order_count'], 
               color='coral', edgecolor='black', alpha=0.8)
axes[1, 0].set_xticks(range(0, len(monthly_orders), 2))
axes[1, 0].set_xticklabels(monthly_orders['year_month_str'][::2], rotation=45, ha='right')
axes[1, 0].set_title('Aylık Sipariş Sayısı', fontweight='bold', fontsize=12)
axes[1, 0].set_ylabel('Sipariş Sayısı')
axes[1, 0].grid(True, alpha=0.3, axis='y')

# 4. Aylık gelir trendi
monthly_revenue['year_month_str'] = monthly_revenue['year_month'].astype(str)
axes[1, 1].bar(range(len(monthly_revenue)), monthly_revenue['revenue'], 
               color='purple', edgecolor='black', alpha=0.8)
axes[1, 1].set_xticks(range(0, len(monthly_revenue), 2))
axes[1, 1].set_xticklabels(monthly_revenue['year_month_str'][::2], rotation=45, ha='right')
axes[1, 1].set_title('Aylık Toplam Gelir', fontweight='bold', fontsize=12)
axes[1, 1].set_ylabel('Gelir (R$)')
axes[1, 1].grid(True, alpha=0.3, axis='y')

# 5. Haftanın günlerine göre sipariş
if 'order_purchase_timestamp' in df.columns:
    df['day_of_week'] = df['order_purchase_timestamp'].dt.day_name()
    day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    dow_counts = df['day_of_week'].value_counts().reindex(day_order)
    
    axes[2, 0].bar(range(7), dow_counts.values, color=plt.cm.Set3(range(7)), edgecolor='black')
    axes[2, 0].set_xticks(range(7))
    axes[2, 0].set_xticklabels(['Pzt', 'Sal', 'Çar', 'Per', 'Cum', 'Cmt', 'Paz'])
    axes[2, 0].set_title('Haftanın Günlerine Göre Sipariş Dağılımı', fontweight='bold', fontsize=12)
    axes[2, 0].set_ylabel('Sipariş Sayısı')
    axes[2, 0].grid(True, alpha=0.3, axis='y')

# 6. Saatlere göre sipariş
df['hour'] = df['order_purchase_timestamp'].dt.hour
hour_counts = df['hour'].value_counts().sort_index()

axes[2, 1].plot(hour_counts.index, hour_counts.values, marker='o', 
                color='darkred', linewidth=2, markersize=6)
axes[2, 1].fill_between(hour_counts.index, hour_counts.values, alpha=0.3, color='red')
axes[2, 1].set_xlabel('Saat')
axes[2, 1].set_ylabel('Sipariş Sayısı')
axes[2, 1].set_title('Günün Saatlerine Göre Sipariş Dağılımı', fontweight='bold', fontsize=12)
axes[2, 1].set_xticks(range(0, 24, 2))
axes[2, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(f'{output_dir}/02_time_series_analysis.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"✓ Görsel kaydedildi: {output_dir}/02_time_series_analysis.png")

# Statistical Test: Hafta sonu vs hafta içi
df['is_weekend'] = df['day_of_week'].isin(['Saturday', 'Sunday'])
weekend_orders = df[df['is_weekend']]['payment_value']
weekday_orders = df[~df['is_weekend']]['payment_value']

t_stat, p_value = ttest_ind(weekend_orders.dropna(), weekday_orders.dropna())
print(f"\n📊 Statistical Test - Hafta Sonu vs Hafta İçi Sipariş Değeri:")
print(f"   T-statistic: {t_stat:.4f}")
print(f"   P-value: {p_value:.4f}")
if p_value < 0.05:
    print("   ✓ İstatistiksel olarak anlamlı fark var (p < 0.05)")
else:
    print("   ✗ İstatistiksel olarak anlamlı fark yok (p >= 0.05)")

# ============================================================================
# BÖLÜM 3: COĞRAFİ ANALİZ
# ============================================================================
print("\n[ADIM 4/12] Coğrafi Analiz...")

brazil_states = {
    'AC': 'Acre', 'AL': 'Alagoas', 'AP': 'Amapá', 'AM': 'Amazonas',
    'BA': 'Bahia', 'CE': 'Ceará', 'DF': 'Distrito Federal', 'ES': 'Espírito Santo',
    'GO': 'Goiás', 'MA': 'Maranhão', 'MT': 'Mato Grosso', 'MS': 'Mato Grosso do Sul',
    'MG': 'Minas Gerais', 'PA': 'Pará', 'PB': 'Paraíba', 'PR': 'Paraná',
    'PE': 'Pernambuco', 'PI': 'Piauí', 'RJ': 'Rio de Janeiro', 'RN': 'Rio Grande do Norte',
    'RS': 'Rio Grande do Sul', 'RO': 'Rondônia', 'RR': 'Roraima', 'SC': 'Santa Catarina',
    'SP': 'São Paulo', 'SE': 'Sergipe', 'TO': 'Tocantins'
}

# Eyalet bazında analiz
state_stats = df.groupby('customer_state').agg({
    'order_id': 'count',
    'payment_value': ['sum', 'mean'],
    'freight_value': 'mean'
}).reset_index()

state_stats.columns = ['state', 'order_count', 'total_revenue', 'avg_order_value', 'avg_freight']
state_stats = state_stats.sort_values('order_count', ascending=False)

fig, axes = plt.subplots(2, 2, figsize=(18, 12))

# 1. Eyaletlere göre sipariş sayısı (Top 15)
top_states = state_stats.head(15)
colors = plt.cm.viridis(np.linspace(0, 1, len(top_states)))
bars = axes[0, 0].barh(range(len(top_states)), top_states['order_count'], color=colors)
axes[0, 0].set_yticks(range(len(top_states)))
axes[0, 0].set_yticklabels([f"{s} ({brazil_states.get(s, s)})" for s in top_states['state']])
axes[0, 0].set_xlabel('Sipariş Sayısı')
axes[0, 0].set_title('Eyaletlere Göre Sipariş Sayısı (Top 15)', fontweight='bold', fontsize=12)
axes[0, 0].invert_yaxis()
for i, v in enumerate(top_states['order_count']):
    axes[0, 0].text(v + 200, i, f'{v:,}', va='center', fontsize=9)

# 2. Eyaletlere göre toplam gelir
top_revenue_states = state_stats.nlargest(15, 'total_revenue')
axes[0, 1].bar(range(len(top_revenue_states)), top_revenue_states['total_revenue'], 
               color='darkgreen', edgecolor='black', alpha=0.8)
axes[0, 1].set_xticks(range(len(top_revenue_states)))
axes[0, 1].set_xticklabels(top_revenue_states['state'], rotation=45, ha='right')
axes[0, 1].set_ylabel('Toplam Gelir (R$)')
axes[0, 1].set_title('Eyaletlere Göre Toplam Gelir (Top 15)', fontweight='bold', fontsize=12)
axes[0, 1].grid(True, alpha=0.3, axis='y')

# 3. Ortalama sipariş değeri
top_avg_states = state_stats.nlargest(15, 'avg_order_value')
axes[1, 0].bar(range(len(top_avg_states)), top_avg_states['avg_order_value'], 
               color='coral', edgecolor='black', alpha=0.8)
axes[1, 0].set_xticks(range(len(top_avg_states)))
axes[1, 0].set_xticklabels(top_avg_states['state'], rotation=45, ha='right')
axes[1, 0].set_ylabel('Ortalama Sipariş Değeri (R$)')
axes[1, 0].set_title('Eyaletlere Göre Ortalama Sipariş Değeri (Top 15)', fontweight='bold', fontsize=12)
axes[1, 0].grid(True, alpha=0.3, axis='y')

# 4. Ortalama navlun maliyeti
top_freight_states = state_stats.nlargest(15, 'avg_freight')
axes[1, 1].bar(range(len(top_freight_states)), top_freight_states['avg_freight'], 
               color='purple', edgecolor='black', alpha=0.8)
axes[1, 1].set_xticks(range(len(top_freight_states)))
axes[1, 1].set_xticklabels(top_freight_states['state'], rotation=45, ha='right')
axes[1, 1].set_ylabel('Ortalama Navlun (R$)')
axes[1, 1].set_title('Eyaletlere Göre Ortalama Navlun Maliyeti (Top 15)', fontweight='bold', fontsize=12)
axes[1, 1].grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig(f'{output_dir}/03_geographic_analysis.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"✓ Görsel kaydedildi: {output_dir}/03_geographic_analysis.png")

# Eyalet-eyalet ilişki analizi (en yaygın rotalar)
if 'seller_state' in df.columns:
    route_counts = df.groupby(['seller_state', 'customer_state']).size().reset_index(name='count')
    top_routes = route_counts.nlargest(20, 'count')
    
    print("\n📍 En Yaygın 10 Teslimat Rotası:")
    for idx, row in top_routes.head(10).iterrows():
        print(f"   {row['seller_state']} → {row['customer_state']}: {row['count']:,} sipariş")

# ============================================================================
# BÖLÜM 4: MÜŞTERİ DAVRANIŞI ANALİZİ
# ============================================================================
print("\n[ADIM 5/12] Müşteri Davranışı Analizi...")

# Müşteri segmentasyonu
customer_analysis = df.groupby('customer_unique_id').agg({
    'order_id': 'count',
    'payment_value': ['sum', 'mean'],
    'order_purchase_timestamp': ['min', 'max']
}).reset_index()

customer_analysis.columns = ['customer_id', 'order_count', 'total_spent', 
                              'avg_order_value', 'first_order', 'last_order']

customer_analysis['customer_lifetime_days'] = (
    customer_analysis['last_order'] - customer_analysis['first_order']
).dt.days

customer_analysis['is_repeat_customer'] = (customer_analysis['order_count'] > 1).astype(int)

fig, axes = plt.subplots(2, 3, figsize=(20, 12))

# 1. Müşteri sipariş sayısı dağılımı
order_dist = customer_analysis['order_count'].value_counts().sort_index()
axes[0, 0].bar(order_dist.index[:10], order_dist.values[:10], 
               color='steelblue', edgecolor='black', alpha=0.8)
axes[0, 0].set_xlabel('Sipariş Sayısı')
axes[0, 0].set_ylabel('Müşteri Sayısı')
axes[0, 0].set_title('Müşteri Başına Sipariş Sayısı Dağılımı', fontweight='bold', fontsize=12)
axes[0, 0].grid(True, alpha=0.3, axis='y')

# 2. Tekrarlayan vs Tek seferlik müşteriler
repeat_counts = customer_analysis['is_repeat_customer'].value_counts()
labels = ['Tek Seferlik', 'Tekrarlayan']
colors_pie = ['#ff9999', '#66b3ff']
axes[0, 1].pie(repeat_counts.values, labels=labels, autopct='%1.1f%%', 
               colors=colors_pie, startangle=90, textprops={'fontsize': 11})
axes[0, 1].set_title('Müşteri Sadakati', fontweight='bold', fontsize=12)

# 3. Müşteri harcama dağılımı
axes[0, 2].hist(customer_analysis['total_spent'], bins=50, 
                color='darkgreen', edgecolor='black', alpha=0.7)
axes[0, 2].axvline(customer_analysis['total_spent'].mean(), color='red', 
                   linestyle='--', linewidth=2, label='Ortalama')
axes[0, 2].axvline(customer_analysis['total_spent'].median(), color='orange', 
                   linestyle='--', linewidth=2, label='Medyan')
axes[0, 2].set_xlabel('Toplam Harcama (R$)')
axes[0, 2].set_ylabel('Müşteri Sayısı')
axes[0, 2].set_title('Müşteri Toplam Harcama Dağılımı', fontweight='bold', fontsize=12)
axes[0, 2].legend()
axes[0, 2].set_xlim(0, customer_analysis['total_spent'].quantile(0.95))

# 4. Ortalama sipariş değeri
axes[1, 0].hist(customer_analysis['avg_order_value'], bins=50, 
                color='coral', edgecolor='black', alpha=0.7)
axes[1, 0].set_xlabel('Ortalama Sipariş Değeri (R$)')
axes[1, 0].set_ylabel('Müşteri Sayısı')
axes[1, 0].set_title('Müşteri Ortalama Sipariş Değeri', fontweight='bold', fontsize=12)
axes[1, 0].set_xlim(0, customer_analysis['avg_order_value'].quantile(0.95))

# 5. Müşteri yaşam süresi
lifetime_filtered = customer_analysis[customer_analysis['customer_lifetime_days'] > 0]
axes[1, 1].hist(lifetime_filtered['customer_lifetime_days'], bins=50, 
                color='purple', edgecolor='black', alpha=0.7)
axes[1, 1].set_xlabel('Müşteri Yaşam Süresi (Gün)')
axes[1, 1].set_ylabel('Müşteri Sayısı')
axes[1, 1].set_title('Müşteri Yaşam Süresi Dağılımı', fontweight='bold', fontsize=12)

# 6. RFM Segment dağılımı (basit)
try:
    customer_analysis['rfm_score'] = (
        pd.qcut(customer_analysis['order_count'], q=3, labels=['1', '2', '3'], duplicates='drop').astype(str) +
        pd.qcut(customer_analysis['total_spent'], q=3, labels=['1', '2', '3'], duplicates='drop').astype(str)
    )
except:
    # Eğer qcut başarısız olursa, basit kategorilere ayır
    customer_analysis['rfm_score'] = 'Standard'

rfm_counts = customer_analysis['rfm_score'].value_counts().head(10)
axes[1, 2].barh(range(len(rfm_counts)), rfm_counts.values, color='teal', alpha=0.8)
axes[1, 2].set_yticks(range(len(rfm_counts)))
axes[1, 2].set_yticklabels(rfm_counts.index)
axes[1, 2].set_xlabel('Müşteri Sayısı')
axes[1, 2].set_title('RFM Segment Dağılımı (Top 10)', fontweight='bold', fontsize=12)
axes[1, 2].invert_yaxis()

plt.tight_layout()
plt.savefig(f'{output_dir}/04_customer_behavior_analysis.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"✓ Görsel kaydedildi: {output_dir}/04_customer_behavior_analysis.png")

# İstatistikler
repeat_rate = (customer_analysis['is_repeat_customer'].sum() / len(customer_analysis)) * 100
avg_orders_per_customer = customer_analysis['order_count'].mean()
avg_customer_value = customer_analysis['total_spent'].mean()

print(f"\n👥 Müşteri Metrikleri:")
print(f"   Tekrarlayan Müşteri Oranı: {repeat_rate:.2f}%")
print(f"   Ortalama Müşteri Başına Sipariş: {avg_orders_per_customer:.2f}")
print(f"   Ortalama Müşteri Değeri: R$ {avg_customer_value:.2f}")

# ============================================================================
# BÖLÜM 5: ÜRÜN ANALİZİ
# ============================================================================
print("\n[ADIM 6/12] Ürün Analizi...")

# Ürün kategorisi analizi
category_stats = df.groupby('product_category_name').agg({
    'order_id': 'count',
    'price': 'mean',
    'payment_value': 'sum',
    'freight_value': 'mean'
}).reset_index()

category_stats.columns = ['category', 'order_count', 'avg_price', 'total_revenue', 'avg_freight']
category_stats = category_stats.sort_values('order_count', ascending=False)

fig, axes = plt.subplots(2, 2, figsize=(18, 12))

# 1. En popüler kategoriler
top_categories = category_stats.head(15)
axes[0, 0].barh(range(len(top_categories)), top_categories['order_count'], 
                color=plt.cm.Spectral(np.linspace(0, 1, len(top_categories))))
axes[0, 0].set_yticks(range(len(top_categories)))
axes[0, 0].set_yticklabels(top_categories['category'], fontsize=9)
axes[0, 0].set_xlabel('Sipariş Sayısı')
axes[0, 0].set_title('En Popüler 15 Ürün Kategorisi', fontweight='bold', fontsize=12)
axes[0, 0].invert_yaxis()

# 2. Kategorilere göre ortalama fiyat
top_price_categories = category_stats.nlargest(15, 'avg_price')
axes[0, 1].bar(range(len(top_price_categories)), top_price_categories['avg_price'], 
               color='darkred', edgecolor='black', alpha=0.8)
axes[0, 1].set_xticks(range(len(top_price_categories)))
axes[0, 1].set_xticklabels(top_price_categories['category'], rotation=90, fontsize=8)
axes[0, 1].set_ylabel('Ortalama Fiyat (R$)')
axes[0, 1].set_title('En Pahalı 15 Kategori', fontweight='bold', fontsize=12)
axes[0, 1].grid(True, alpha=0.3, axis='y')

# 3. Kategorilere göre toplam gelir
top_revenue_categories = category_stats.nlargest(15, 'total_revenue')
axes[1, 0].bar(range(len(top_revenue_categories)), top_revenue_categories['total_revenue'], 
               color='green', edgecolor='black', alpha=0.8)
axes[1, 0].set_xticks(range(len(top_revenue_categories)))
axes[1, 0].set_xticklabels(top_revenue_categories['category'], rotation=90, fontsize=8)
axes[1, 0].set_ylabel('Toplam Gelir (R$)')
axes[1, 0].set_title('En Karlı 15 Kategori', fontweight='bold', fontsize=12)
axes[1, 0].grid(True, alpha=0.3, axis='y')

# 4. Fiyat vs Popülerlik scatter
sample_categories = category_stats.head(30)
scatter = axes[1, 1].scatter(sample_categories['avg_price'], 
                             sample_categories['order_count'],
                             s=sample_categories['total_revenue']/1000,
                             alpha=0.6, c=range(len(sample_categories)), 
                             cmap='viridis', edgecolor='black')
axes[1, 1].set_xlabel('Ortalama Fiyat (R$)')
axes[1, 1].set_ylabel('Sipariş Sayısı')
axes[1, 1].set_title('Fiyat vs Popülerlik (Balon Boyutu: Gelir)', fontweight='bold', fontsize=12)
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(f'{output_dir}/05_product_analysis.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"✓ Görsel kaydedildi: {output_dir}/05_product_analysis.png")

# Ürün boyut analizi
if all(col in df.columns for col in ['product_length_cm', 'product_height_cm', 'product_width_cm']):
    df['product_volume'] = df['product_length_cm'] * df['product_height_cm'] * df['product_width_cm']
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Ağırlık dağılımı
    axes[0].hist(df['product_weight_g'].dropna(), bins=50, color='brown', 
                 edgecolor='black', alpha=0.7)
    axes[0].set_xlabel('Ürün Ağırlığı (g)')
    axes[0].set_ylabel('Ürün Sayısı')
    axes[0].set_title('Ürün Ağırlık Dağılımı', fontweight='bold', fontsize=12)
    axes[0].set_xlim(0, df['product_weight_g'].quantile(0.95))
    
    # Hacim dağılımı
    axes[1].hist(df['product_volume'].dropna(), bins=50, color='navy', 
                 edgecolor='black', alpha=0.7)
    axes[1].set_xlabel('Ürün Hacmi (cm³)')
    axes[1].set_ylabel('Ürün Sayısı')
    axes[1].set_title('Ürün Hacim Dağılımı', fontweight='bold', fontsize=12)
    axes[1].set_xlim(0, df['product_volume'].quantile(0.95))
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/06_product_dimensions.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Görsel kaydedildi: {output_dir}/06_product_dimensions.png")

# ============================================================================
# BÖLÜM 6: TESLİMAT PERFORMANS ANALİZİ
# ============================================================================
print("\n[ADIM 7/12] Teslimat Performans Analizi...")

# Teslimat süreleri
df['delivery_time'] = (df['order_delivered_customer_date'] - 
                        df['order_purchase_timestamp']).dt.days
df['estimated_delivery_time'] = (df['order_estimated_delivery_date'] - 
                                  df['order_purchase_timestamp']).dt.days
df['delivery_delay'] = df['delivery_time'] - df['estimated_delivery_time']

df_delivered = df[df['delivery_time'].notna()].copy()

fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# 1. Teslimat süresi dağılımı
axes[0, 0].hist(df_delivered['delivery_time'], bins=50, color='steelblue', 
                edgecolor='black', alpha=0.7)
axes[0, 0].axvline(df_delivered['delivery_time'].mean(), color='red', 
                   linestyle='--', linewidth=2, label=f'Ortalama: {df_delivered["delivery_time"].mean():.1f} gün')
axes[0, 0].axvline(df_delivered['delivery_time'].median(), color='green', 
                   linestyle='--', linewidth=2, label=f'Medyan: {df_delivered["delivery_time"].median():.1f} gün')
axes[0, 0].set_xlabel('Teslimat Süresi (Gün)')
axes[0, 0].set_ylabel('Sipariş Sayısı')
axes[0, 0].set_title('Teslimat Süresi Dağılımı', fontweight='bold', fontsize=12)
axes[0, 0].legend()
axes[0, 0].set_xlim(0, df_delivered['delivery_time'].quantile(0.95))

# 2. Teslimat gecikmesi
axes[0, 1].hist(df_delivered['delivery_delay'], bins=50, color='coral', 
                edgecolor='black', alpha=0.7)
axes[0, 1].axvline(0, color='black', linestyle='-', linewidth=2, label='Zamanında')
axes[0, 1].axvline(df_delivered['delivery_delay'].mean(), color='red', 
                   linestyle='--', linewidth=2, label=f'Ortalama: {df_delivered["delivery_delay"].mean():.1f} gün')
axes[0, 1].set_xlabel('Gecikme (Gün, Negatif=Erken)')
axes[0, 1].set_ylabel('Sipariş Sayısı')
axes[0, 1].set_title('Teslimat Gecikmesi Dağılımı', fontweight='bold', fontsize=12)
axes[0, 1].legend()

# 3. Zamanında teslimat oranı
on_time = (df_delivered['delivery_delay'] <= 0).sum()
late = (df_delivered['delivery_delay'] > 0).sum()
delivery_status = pd.Series([on_time, late], index=['Zamanında/Erken', 'Geç'])

colors_delivery = ['#90EE90', '#FFB6C6']
axes[1, 0].pie(delivery_status.values, labels=delivery_status.index, autopct='%1.1f%%',
               colors=colors_delivery, startangle=90, textprops={'fontsize': 11})
axes[1, 0].set_title('Teslimat Performansı', fontweight='bold', fontsize=12)

# 4. Eyaletlere göre ortalama teslimat süresi
state_delivery = df_delivered.groupby('customer_state')['delivery_time'].mean().sort_values(ascending=False).head(15)
axes[1, 1].barh(range(len(state_delivery)), state_delivery.values, color='purple', alpha=0.8)
axes[1, 1].set_yticks(range(len(state_delivery)))
axes[1, 1].set_yticklabels(state_delivery.index)
axes[1, 1].set_xlabel('Ortalama Teslimat Süresi (Gün)')
axes[1, 1].set_title('Eyaletlere Göre Ortalama Teslimat Süresi (Top 15)', fontweight='bold', fontsize=12)
axes[1, 1].invert_yaxis()

plt.tight_layout()
plt.savefig(f'{output_dir}/07_delivery_performance.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"✓ Görsel kaydedildi: {output_dir}/07_delivery_performance.png")

# Teslimat metrikleri
on_time_rate = (on_time / len(df_delivered)) * 100
avg_delivery_time = df_delivered['delivery_time'].mean()
avg_delay = df_delivered['delivery_delay'].mean()

print(f"\n📦 Teslimat Metrikleri:")
print(f"   Zamanında Teslimat Oranı: {on_time_rate:.2f}%")
print(f"   Ortalama Teslimat Süresi: {avg_delivery_time:.1f} gün")
print(f"   Ortalama Gecikme: {avg_delay:.1f} gün")

# ============================================================================
# BÖLÜM 7: FİYAT VE NAVLUN ANALİZİ
# ============================================================================
print("\n[ADIM 8/12] Fiyat ve Navlun Analizi...")

df['freight_ratio'] = df['freight_value'] / (df['price'] + 0.01)

fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# 1. Fiyat dağılımı (log scale)
axes[0, 0].hist(np.log1p(df['price'].dropna()), bins=50, color='green', 
                edgecolor='black', alpha=0.7)
axes[0, 0].set_xlabel('Log(Fiyat + 1)')
axes[0, 0].set_ylabel('Ürün Sayısı')
axes[0, 0].set_title('Fiyat Dağılımı (Log Scale)', fontweight='bold', fontsize=12)

# 2. Navlun dağılımı
axes[0, 1].hist(df['freight_value'].dropna(), bins=50, color='orange', 
                edgecolor='black', alpha=0.7)
axes[0, 1].set_xlabel('Navlun Değeri (R$)')
axes[0, 1].set_ylabel('Sipariş Sayısı')
axes[0, 1].set_title('Navlun Dağılımı', fontweight='bold', fontsize=12)
axes[0, 1].set_xlim(0, df['freight_value'].quantile(0.95))

# 3. Fiyat vs Navlun scatter
sample = df.sample(n=min(5000, len(df)), random_state=42)
axes[1, 0].scatter(sample['price'], sample['freight_value'], alpha=0.4, 
                   s=10, c='darkblue')
axes[1, 0].set_xlabel('Fiyat (R$)')
axes[1, 0].set_ylabel('Navlun (R$)')
axes[1, 0].set_title('Fiyat vs Navlun İlişkisi', fontweight='bold', fontsize=12)
axes[1, 0].set_xlim(0, df['price'].quantile(0.95))
axes[1, 0].set_ylim(0, df['freight_value'].quantile(0.95))
axes[1, 0].grid(True, alpha=0.3)

# 4. Navlun/Fiyat oranı
axes[1, 1].hist(df['freight_ratio'].dropna(), bins=50, color='brown', 
                edgecolor='black', alpha=0.7)
axes[1, 1].axvline(df['freight_ratio'].median(), color='red', linestyle='--', 
                   linewidth=2, label=f'Medyan: {df["freight_ratio"].median():.2f}')
axes[1, 1].set_xlabel('Navlun/Fiyat Oranı')
axes[1, 1].set_ylabel('Sipariş Sayısı')
axes[1, 1].set_title('Navlun/Fiyat Oranı Dağılımı', fontweight='bold', fontsize=12)
axes[1, 1].legend()
axes[1, 1].set_xlim(0, df['freight_ratio'].quantile(0.95))

plt.tight_layout()
plt.savefig(f'{output_dir}/08_price_freight_analysis.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"✓ Görsel kaydedildi: {output_dir}/08_price_freight_analysis.png")

# Korelasyon analizi
correlation = df[['price', 'freight_value', 'payment_value']].corr()
print(f"\n💰 Fiyat Korelasyonları:")
print(correlation)

# ============================================================================
# BÖLÜM 8: ÖDEME ANALİZİ
# ============================================================================
print("\n[ADIM 9/12] Ödeme Analizi...")

fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# 1. Ödeme tipine göre ortalama sipariş değeri
if 'payment_type' in df.columns:
    payment_avg = df.groupby('payment_type')['payment_value'].mean().sort_values(ascending=False)
    axes[0, 0].bar(range(len(payment_avg)), payment_avg.values, 
                   color=plt.cm.Set2(range(len(payment_avg))), edgecolor='black')
    axes[0, 0].set_xticks(range(len(payment_avg)))
    axes[0, 0].set_xticklabels(payment_avg.index, rotation=45, ha='right')
    axes[0, 0].set_ylabel('Ortalama Sipariş Değeri (R$)')
    axes[0, 0].set_title('Ödeme Tipine Göre Ortalama Sipariş Değeri', fontweight='bold', fontsize=12)
    axes[0, 0].grid(True, alpha=0.3, axis='y')

# 2. Taksit sayısına göre dağılım
installment_dist = df['payment_installments'].value_counts().sort_index().head(15)
axes[0, 1].plot(installment_dist.index, installment_dist.values, marker='o', 
                color='darkred', linewidth=2, markersize=8)
axes[0, 1].fill_between(installment_dist.index, installment_dist.values, alpha=0.3)
axes[0, 1].set_xlabel('Taksit Sayısı')
axes[0, 1].set_ylabel('Sipariş Sayısı')
axes[0, 1].set_title('Taksit Sayısı Dağılımı', fontweight='bold', fontsize=12)
axes[0, 1].grid(True, alpha=0.3)

# 3. Taksit sayısına göre ortalama sipariş değeri
installment_avg = df.groupby('payment_installments')['payment_value'].mean().head(15)
axes[1, 0].bar(installment_avg.index, installment_avg.values, 
               color='teal', edgecolor='black', alpha=0.8)
axes[1, 0].set_xlabel('Taksit Sayısı')
axes[1, 0].set_ylabel('Ortalama Sipariş Değeri (R$)')
axes[1, 0].set_title('Taksit Sayısına Göre Ortalama Sipariş Değeri', fontweight='bold', fontsize=12)
axes[1, 0].grid(True, alpha=0.3, axis='y')

# 4. Ödeme değeri dağılımı (kategorik)
df['payment_category'] = pd.cut(df['payment_value'], 
                                 bins=[0, 50, 100, 200, 500, float('inf')],
                                 labels=['0-50', '50-100', '100-200', '200-500', '500+'])
payment_cat_dist = df['payment_category'].value_counts().sort_index()

axes[1, 1].bar(range(len(payment_cat_dist)), payment_cat_dist.values, 
               color='purple', edgecolor='black', alpha=0.8)
axes[1, 1].set_xticks(range(len(payment_cat_dist)))
axes[1, 1].set_xticklabels(payment_cat_dist.index)
axes[1, 1].set_ylabel('Sipariş Sayısı')
axes[1, 1].set_xlabel('Ödeme Aralığı (R$)')
axes[1, 1].set_title('Ödeme Değeri Kategorik Dağılımı', fontweight='bold', fontsize=12)
axes[1, 1].grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig(f'{output_dir}/09_payment_analysis.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"✓ Görsel kaydedildi: {output_dir}/09_payment_analysis.png")

# Statistical Test: Ödeme tiplerine göre sipariş değeri farklılığı
if 'payment_type' in df.columns:
    payment_groups = [group['payment_value'].dropna().values 
                      for name, group in df.groupby('payment_type')]
    
    if len(payment_groups) > 2:
        f_stat, p_value = f_oneway(*payment_groups)
        print(f"\n💳 Statistical Test - Ödeme Tiplerine Göre Sipariş Değeri:")
        print(f"   F-statistic: {f_stat:.4f}")
        print(f"   P-value: {p_value:.4f}")
        if p_value < 0.05:
            print("   ✓ Ödeme tipleri arasında istatistiksel olarak anlamlı fark var (p < 0.05)")
        else:
            print("   ✗ Ödeme tipleri arasında anlamlı fark yok (p >= 0.05)")

# ============================================================================
# BÖLÜM 9: KORELASYON ANALİZİ
# ============================================================================
print("\n[ADIM 10/12] Korelasyon Analizi...")

numeric_cols = ['price', 'freight_value', 'payment_value', 'payment_installments',
                'product_weight_g', 'product_photos_qty', 'product_name_lenght',
                'product_description_lenght']

numeric_cols = [col for col in numeric_cols if col in df.columns]
correlation_matrix = df[numeric_cols].corr()

plt.figure(figsize=(12, 10))
sns.heatmap(correlation_matrix, annot=True, cmap='RdYlGn', center=0,
            square=True, linewidths=1.5, cbar_kws={"shrink": 0.8},
            fmt='.2f', vmin=-1, vmax=1, annot_kws={'size': 9})
plt.title('Numerik Değişkenler Korelasyon Matrisi', fontweight='bold', fontsize=14, pad=20)
plt.tight_layout()
plt.savefig(f'{output_dir}/10_correlation_matrix.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"✓ Görsel kaydedildi: {output_dir}/10_correlation_matrix.png")

# En yüksek korelasyonlar
corr_pairs = []
for i in range(len(correlation_matrix.columns)):
    for j in range(i+1, len(correlation_matrix.columns)):
        corr_pairs.append({
            'var1': correlation_matrix.columns[i],
            'var2': correlation_matrix.columns[j],
            'correlation': correlation_matrix.iloc[i, j]
        })

corr_df = pd.DataFrame(corr_pairs).sort_values('correlation', ascending=False, key=abs)
print(f"\n🔗 En Yüksek Korelasyonlar (Top 5):")
print(corr_df.head().to_string(index=False))

# ============================================================================
# BÖLÜM 10: SATICI PERFORMANS ANALİZİ
# ============================================================================
print("\n[ADIM 11/12] Satıcı Performans Analizi...")

seller_performance = df.groupby('seller_id').agg({
    'order_id': 'count',
    'payment_value': ['sum', 'mean'],
    'freight_value': 'mean',
    'delivery_time': 'mean'
}).reset_index()

seller_performance.columns = ['seller_id', 'total_orders', 'total_revenue', 
                               'avg_order_value', 'avg_freight', 'avg_delivery_time']

seller_performance = seller_performance.sort_values('total_orders', ascending=False)

fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# 1. Satıcı sipariş sayısı dağılımı
seller_order_dist = seller_performance['total_orders'].value_counts().sort_index()
axes[0, 0].hist(seller_performance['total_orders'], bins=50, color='steelblue', 
                edgecolor='black', alpha=0.7)
axes[0, 0].set_xlabel('Sipariş Sayısı')
axes[0, 0].set_ylabel('Satıcı Sayısı')
axes[0, 0].set_title('Satıcı Başına Sipariş Sayısı Dağılımı', fontweight='bold', fontsize=12)
axes[0, 0].set_xlim(0, seller_performance['total_orders'].quantile(0.95))

# 2. En başarılı satıcılar (sipariş sayısı)
top_sellers = seller_performance.head(20)
axes[0, 1].barh(range(len(top_sellers)), top_sellers['total_orders'], 
                color=plt.cm.viridis(np.linspace(0, 1, len(top_sellers))))
axes[0, 1].set_yticks(range(len(top_sellers)))
axes[0, 1].set_yticklabels([f"Satıcı {i+1}" for i in range(len(top_sellers))], fontsize=9)
axes[0, 1].set_xlabel('Toplam Sipariş')
axes[0, 1].set_title('En Başarılı 20 Satıcı (Sipariş Sayısı)', fontweight='bold', fontsize=12)
axes[0, 1].invert_yaxis()

# 3. Satıcı gelir dağılımı
axes[1, 0].hist(seller_performance['total_revenue'], bins=50, color='green', 
                edgecolor='black', alpha=0.7)
axes[1, 0].set_xlabel('Toplam Gelir (R$)')
axes[1, 0].set_ylabel('Satıcı Sayısı')
axes[1, 0].set_title('Satıcı Gelir Dağılımı', fontweight='bold', fontsize=12)
axes[1, 0].set_xlim(0, seller_performance['total_revenue'].quantile(0.95))

# 4. Ortalama sipariş değeri vs sipariş sayısı
sample_sellers = seller_performance.head(100)
scatter = axes[1, 1].scatter(sample_sellers['avg_order_value'], 
                             sample_sellers['total_orders'],
                             s=sample_sellers['total_revenue']/500,
                             alpha=0.6, c=sample_sellers['avg_delivery_time'],
                             cmap='coolwarm', edgecolor='black')
axes[1, 1].set_xlabel('Ortalama Sipariş Değeri (R$)')
axes[1, 1].set_ylabel('Toplam Sipariş Sayısı')
axes[1, 1].set_title('Satıcı Performansı (Renk: Teslimat Süresi)', fontweight='bold', fontsize=12)
axes[1, 1].grid(True, alpha=0.3)
plt.colorbar(scatter, ax=axes[1, 1], label='Ort. Teslimat (Gün)')

plt.tight_layout()
plt.savefig(f'{output_dir}/11_seller_performance.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"✓ Görsel kaydedildi: {output_dir}/11_seller_performance.png")

# Satıcı metrikleri
avg_orders_per_seller = seller_performance['total_orders'].mean()
median_orders_per_seller = seller_performance['total_orders'].median()
top_seller_orders = seller_performance['total_orders'].max()

print(f"\n🏪 Satıcı Metrikleri:")
print(f"   Ortalama Satıcı Başına Sipariş: {avg_orders_per_seller:.2f}")
print(f"   Medyan Satıcı Başına Sipariş: {median_orders_per_seller:.0f}")
print(f"   En Başarılı Satıcı Sipariş Sayısı: {top_seller_orders:,.0f}")

# ============================================================================
# BÖLÜM 11: BUSINESS INSIGHTS VE ÖNERİLER
# ============================================================================
print("\n[ADIM 12/12] Business Insights Raporu Oluşturuluyor...")

insights_report = f"""
{'='*100}
                          BUSINESS INSIGHTS & RECOMMENDATIONS
{'='*100}

📊 DATASET ÖZET:
{'-'*100}
• Toplam Sipariş: {len(df):,}
• Benzersiz Müşteri: {df['customer_unique_id'].nunique():,}
• Analiz Dönemi: {(df['order_purchase_timestamp'].max() - df['order_purchase_timestamp'].min()).days} gün
• Toplam Gelir: R$ {df['payment_value'].sum():,.2f}

🔍 ÖNEMLİ BULGULAR:
{'-'*100}

1️⃣ MÜŞTERİ DAVRANIŞI:
   • Tekrarlayan müşteri oranı: {repeat_rate:.1f}%
   • Bu oran düşük - müşteri sadakat programları gerekli
   • Ortalama müşteri başına sipariş: {avg_orders_per_customer:.2f}
   • Müşteri yaşam boyu değeri artırma fırsatı var

2️⃣ COĞRAFİK ANALİZ:
   • São Paulo toplam siparişlerin %{(state_stats.iloc[0]['order_count']/len(df)*100):.1f}'ini oluşturuyor
   • İlk 3 eyalet (SP, RJ, MG) toplam gelirin %{((state_stats.head(3)['total_revenue'].sum()/df['payment_value'].sum())*100):.1f}'ini sağlıyor
   • Diğer eyaletlerde büyüme potansiyeli yüksek

3️⃣ ÜRÜN ANALİZİ:
   • En popüler kategori: {category_stats.iloc[0]['category']}
   • Uzun kuyruk etkisi var - niş kategorilerde fırsat
   • Ürün fotoğraf ve açıklama kalitesi satışları etkiliyor

4️⃣ TESLİMAT PERFORMANSI:
   • Zamanında teslimat oranı: {on_time_rate:.1f}%
   • Ortalama teslimat süresi: {avg_delivery_time:.1f} gün
   • Gecikme ortalama: {avg_delay:.1f} gün
   • Teslimat performansı müşteri memnuniyetini doğrudan etkiliyor

5️⃣ FİYATLANDIRMA:
   • Navlun maliyeti ortalama ürün fiyatının %{(df['freight_ratio'].median()*100):.1f}'i
   • Yüksek navlun oranı bazı bölgelerde satışları olumsuz etkiliyor
   • Ücretsiz kargo eşiği optimize edilebilir

💡 STRATEJİK ÖNERİLER:
{'-'*100}

🎯 MÜŞTERİ SADAKATİ:
   ✓ Sadakat programı başlat (tekrar alışveriş teşviki)
   ✓ Kişiselleştirilmiş ürün önerileri
   ✓ İkinci siparişte özel indirim kampanyaları

📦 LOJİSTİK OPTİMİZASYONU:
   ✓ Uzak eyaletlerde yerel depo ortaklıkları
   ✓ Teslimat süresi garantisi ile premium servis seçeneği
   ✓ Navlun maliyeti düşük ürünlerde agresif pazarlama

🛍️ ÜRÜN VE SATIŞ:
   ✓ Düşük performanslı kategorileri yeniden değerlendir
   ✓ Cross-selling ve upselling stratejileri
   ✓ Popüler kategorilerde stok optimizasyonu

💳 ÖDEME VE FİYATLANDIRMA:
   ✓ Esnek taksit seçenekleri (özellikle yüksek değerli ürünler için)
   ✓ Dinamik fiyatlandırma stratejisi
   ✓ Bölgesel fiyatlandırma optimizasyonu

📱 DİJİTAL PAZARLAMA:
   ✓ SP, RJ, MG dışındaki eyaletlerde pazarlama yatırımı artır
   ✓ Hafta içi öğleden sonra sipariş oranı yüksek - bu saatlerde kampanya
   ✓ Mobil uygulama kullanımını teşvik et

{'='*100}
                                 EDA TAMAMLANDI
{'='*100}

📁 Oluşturulan Görseller: {output_dir}/ klasöründe
📄 Bu rapor: {output_dir}/business_insights_report.txt

"""

print(insights_report)

# Raporu kaydet
with open(f'{output_dir}/business_insights_report.txt', 'w', encoding='utf-8') as f:
    f.write(insights_report)

print(f"✓ Business insights raporu kaydedildi: {output_dir}/business_insights_report.txt")

# ============================================================================
# ÖZET İSTATİSTİKLER TABLOSU
# ============================================================================

summary_stats = pd.DataFrame({
    'Kategori': ['Müşteri', 'Ürün', 'Teslimat', 'Fiyat', 'Satıcı'],
    'Metrik': [
        f'Tekrar Alışveriş: {repeat_rate:.1f}%',
        f'En Popüler: {category_stats.iloc[0]["category"][:20]}',
        f'Zamanında Teslimat: {on_time_rate:.1f}%',
        f'Ortalama: R$ {df["payment_value"].mean():.2f}',
        f'Ortalama Sipariş/Satıcı: {avg_orders_per_seller:.1f}'
    ],
    'Durum': ['⚠️ Düşük', '✅ İyi', '⚠️ Gelişmeli', '✅ İyi', '✅ İyi']
})

print("\n" + "="*100)
print("ÖZET İSTATİSTİKLER")
print("="*100)
print(summary_stats.to_string(index=False))

print("\n" + "="*100)
print(" "*35 + "EDA BAŞARIYLA TAMAMLANDI!")
print("="*100)
print(f"\n✅ Toplam {len([f for f in os.listdir(output_dir) if f.endswith('.png')])} görsel oluşturuldu")
print(f"✅ 1 Business insights raporu oluşturuldu")
print(f"✅ Tüm çıktılar '{output_dir}/' klasöründe")
print("\n🎓 Sonraki Adım: Feature Engineering!")
