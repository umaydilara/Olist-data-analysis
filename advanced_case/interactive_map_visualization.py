"""
INTERACTIVE MAP VISUALIZATION
Brezilya E-Ticaret Coğrafi Görselleştirme
=========================================

Plotly ile interaktif harita oluşturur
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

print("="*100)
print(" "*25 + "INTERACTIVE MAP VISUALIZATION")
print("="*100)

# Plotly kontrolü
try:
    import plotly.express as px
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    print("✓ Plotly yüklü")
except ImportError:
    print("⚠️ Plotly yüklü değil. Yükleniyor...")
    import subprocess
    subprocess.check_call(['pip', 'install', 'plotly', '-q'])
    import plotly.express as px
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    print("✓ Plotly yüklendi")

print("\n[1/3] Veri yükleniyor...")
try:
    df = pd.read_csv('cleaned_data.csv', sep=';', encoding='utf-8')
except:
    df = pd.read_csv('cleaned_data.csv', sep=';', encoding='latin-1')

# Numerik düzeltme
for col in ['payment_value', 'freight_value', 'price']:
    if col in df.columns and df[col].dtype == 'object':
        df[col] = pd.to_numeric(df[col].astype(str).str.replace(',', '.'), errors='coerce')

print(f"✓ Veri yüklendi: {len(df):,} satır")

# Brezilya eyalet koordinatları
brazil_coords = {
    'AC': {'lat': -9.0238, 'lon': -70.812, 'name': 'Acre'},
    'AL': {'lat': -9.5713, 'lon': -36.782, 'name': 'Alagoas'},
    'AP': {'lat': 0.9019, 'lon': -52.003, 'name': 'Amapá'},
    'AM': {'lat': -3.4168, 'lon': -65.856, 'name': 'Amazonas'},
    'BA': {'lat': -12.5797, 'lon': -41.700, 'name': 'Bahia'},
    'CE': {'lat': -5.4984, 'lon': -39.320, 'name': 'Ceará'},
    'DF': {'lat': -15.7801, 'lon': -47.930, 'name': 'Distrito Federal'},
    'ES': {'lat': -19.1834, 'lon': -40.309, 'name': 'Espírito Santo'},
    'GO': {'lat': -15.8270, 'lon': -49.838, 'name': 'Goiás'},
    'MA': {'lat': -4.9609, 'lon': -45.274, 'name': 'Maranhão'},
    'MT': {'lat': -12.6819, 'lon': -56.921, 'name': 'Mato Grosso'},
    'MS': {'lat': -20.7722, 'lon': -54.785, 'name': 'Mato Grosso do Sul'},
    'MG': {'lat': -18.5122, 'lon': -44.555, 'name': 'Minas Gerais'},
    'PA': {'lat': -1.9981, 'lon': -54.930, 'name': 'Pará'},
    'PB': {'lat': -7.2400, 'lon': -36.782, 'name': 'Paraíba'},
    'PR': {'lat': -25.2521, 'lon': -52.021, 'name': 'Paraná'},
    'PE': {'lat': -8.8137, 'lon': -36.954, 'name': 'Pernambuco'},
    'PI': {'lat': -7.7183, 'lon': -42.728, 'name': 'Piauí'},
    'RJ': {'lat': -22.9068, 'lon': -43.172, 'name': 'Rio de Janeiro'},
    'RN': {'lat': -5.4026, 'lon': -36.954, 'name': 'Rio Grande do Norte'},
    'RS': {'lat': -30.0346, 'lon': -51.217, 'name': 'Rio Grande do Sul'},
    'RO': {'lat': -10.8312, 'lon': -63.345, 'name': 'Rondônia'},
    'RR': {'lat': 2.7376, 'lon': -62.076, 'name': 'Roraima'},
    'SC': {'lat': -27.2423, 'lon': -50.218, 'name': 'Santa Catarina'},
    'SP': {'lat': -23.5505, 'lon': -46.633, 'name': 'São Paulo'},
    'SE': {'lat': -10.5741, 'lon': -37.386, 'name': 'Sergipe'},
    'TO': {'lat': -10.1753, 'lon': -48.296, 'name': 'Tocantins'}
}

print("\n[2/3] Eyalet istatistikleri hazırlanıyor...")

# Müşteri eyalet istatistikleri
customer_stats = df.groupby('customer_state').agg({
    'order_id': 'count',
    'payment_value': ['sum', 'mean'],
    'freight_value': 'mean',
    'price': 'mean'
}).reset_index()

customer_stats.columns = ['state', 'order_count', 'total_revenue', 
                          'avg_order_value', 'avg_freight', 'avg_price']

# Koordinat ekle
customer_stats['lat'] = customer_stats['state'].map(lambda x: brazil_coords.get(x, {}).get('lat', 0))
customer_stats['lon'] = customer_stats['state'].map(lambda x: brazil_coords.get(x, {}).get('lon', 0))
customer_stats['state_name'] = customer_stats['state'].map(lambda x: brazil_coords.get(x, {}).get('name', x))

# Temizle
customer_stats = customer_stats[customer_stats['lat'] != 0]

print(f"✓ {len(customer_stats)} eyalet verisi hazırlandı")

print("\n[3/3] İnteraktif haritalar oluşturuluyor...")

# =========================================================================
# HAR İTA 1: Sipariş Sayısı (Scatter Map)
# =========================================================================
fig1 = px.scatter_geo(
    customer_stats,
    lat='lat',
    lon='lon',
    size='order_count',
    color='order_count',
    hover_name='state_name',
    hover_data={
        'state': True,
        'order_count': ':,',
        'total_revenue': ':,.2f',
        'avg_order_value': ':,.2f',
        'lat': False,
        'lon': False
    },
    color_continuous_scale='Viridis',
    size_max=50,
    title='Brezilya Eyaletleri - Sipariş Sayısı Dağılımı',
    labels={'order_count': 'Sipariş Sayısı', 'total_revenue': 'Toplam Gelir (R$)'}
)

fig1.update_geos(
    showcountries=True,
    countrycolor="lightgray",
    showcoastlines=True,
    coastlinecolor="darkgray",
    projection_type="natural earth",
    center=dict(lat=-14, lon=-55),
    lataxis_range=[-35, 5],
    lonaxis_range=[-75, -30]
)

fig1.update_layout(
    height=700,
    margin=dict(l=0, r=0, t=50, b=0),
    font=dict(size=12)
)

fig1.write_html('advanced_features_outputs/01_interactive_map_orders.html')
print("✓ Harita 1 kaydedildi: 01_interactive_map_orders.html")

# =========================================================================
# HARİTA 2: Toplam Gelir (Choropleth-like with bubbles)
# =========================================================================
fig2 = px.scatter_geo(
    customer_stats,
    lat='lat',
    lon='lon',
    size='total_revenue',
    color='total_revenue',
    hover_name='state_name',
    hover_data={
        'state': True,
        'order_count': ':,',
        'total_revenue': ':,.0f',
        'avg_order_value': ':,.2f',
        'lat': False,
        'lon': False
    },
    color_continuous_scale='YlOrRd',
    size_max=55,
    title='Brezilya Eyaletleri - Toplam Gelir Dağılımı',
    labels={'total_revenue': 'Toplam Gelir (R$)'}
)

fig2.update_geos(
    showcountries=True,
    countrycolor="lightgray",
    showcoastlines=True,
    coastlinecolor="darkgray",
    projection_type="natural earth",
    center=dict(lat=-14, lon=-55),
    lataxis_range=[-35, 5],
    lonaxis_range=[-75, -30]
)

fig2.update_layout(
    height=700,
    margin=dict(l=0, r=0, t=50, b=0),
    font=dict(size=12)
)

fig2.write_html('advanced_features_outputs/02_interactive_map_revenue.html')
print("✓ Harita 2 kaydedildi: 02_interactive_map_revenue.html")

# =========================================================================
# HARİTA 3: Ortalama Sipariş Değeri
# =========================================================================
fig3 = px.scatter_geo(
    customer_stats,
    lat='lat',
    lon='lon',
    size='order_count',
    color='avg_order_value',
    hover_name='state_name',
    hover_data={
        'state': True,
        'order_count': ':,',
        'avg_order_value': ':,.2f',
        'avg_freight': ':,.2f',
        'avg_price': ':,.2f',
        'lat': False,
        'lon': False
    },
    color_continuous_scale='Blues',
    size_max=50,
    title='Brezilya Eyaletleri - Ortalama Sipariş Değeri',
    labels={'avg_order_value': 'Ort. Sipariş Değeri (R$)'}
)

fig3.update_geos(
    showcountries=True,
    countrycolor="lightgray",
    showcoastlines=True,
    coastlinecolor="darkgray",
    projection_type="natural earth",
    center=dict(lat=-14, lon=-55),
    lataxis_range=[-35, 5],
    lonaxis_range=[-75, -30]
)

fig3.update_layout(
    height=700,
    margin=dict(l=0, r=0, t=50, b=0),
    font=dict(size=12)
)

fig3.write_html('advanced_features_outputs/03_interactive_map_avg_value.html')
print("✓ Harita 3 kaydedildi: 03_interactive_map_avg_value.html")

# =========================================================================
# HARİTA 4: Multi-metric Dashboard
# =========================================================================
fig4 = make_subplots(
    rows=2, cols=2,
    subplot_titles=('Sipariş Sayısı', 'Toplam Gelir', 
                    'Ortalama Sipariş Değeri', 'Ortalama Navlun'),
    specs=[[{'type': 'geo'}, {'type': 'geo'}],
           [{'type': 'geo'}, {'type': 'geo'}]],
    vertical_spacing=0.05,
    horizontal_spacing=0.02
)

# Subplot 1: Orders
fig4.add_trace(
    go.Scattergeo(
        lat=customer_stats['lat'],
        lon=customer_stats['lon'],
        mode='markers',
        marker=dict(
            size=customer_stats['order_count']/500,
            color=customer_stats['order_count'],
            colorscale='Viridis',
            showscale=False,
            line_width=0.5,
            line_color='white'
        ),
        text=customer_stats['state_name'],
        hovertemplate='<b>%{text}</b><br>Sipariş: %{marker.color:,}<extra></extra>'
    ),
    row=1, col=1
)

# Subplot 2: Revenue
fig4.add_trace(
    go.Scattergeo(
        lat=customer_stats['lat'],
        lon=customer_stats['lon'],
        mode='markers',
        marker=dict(
            size=customer_stats['total_revenue']/50000,
            color=customer_stats['total_revenue'],
            colorscale='YlOrRd',
            showscale=False,
            line_width=0.5,
            line_color='white'
        ),
        text=customer_stats['state_name'],
        hovertemplate='<b>%{text}</b><br>Gelir: R$ %{marker.color:,.0f}<extra></extra>'
    ),
    row=1, col=2
)

# Subplot 3: Avg Order Value
fig4.add_trace(
    go.Scattergeo(
        lat=customer_stats['lat'],
        lon=customer_stats['lon'],
        mode='markers',
        marker=dict(
            size=customer_stats['order_count']/500,
            color=customer_stats['avg_order_value'],
            colorscale='Blues',
            showscale=False,
            line_width=0.5,
            line_color='white'
        ),
        text=customer_stats['state_name'],
        hovertemplate='<b>%{text}</b><br>Ort. Değer: R$ %{marker.color:.2f}<extra></extra>'
    ),
    row=2, col=1
)

# Subplot 4: Avg Freight
fig4.add_trace(
    go.Scattergeo(
        lat=customer_stats['lat'],
        lon=customer_stats['lon'],
        mode='markers',
        marker=dict(
            size=customer_stats['order_count']/500,
            color=customer_stats['avg_freight'],
            colorscale='Reds',
            showscale=False,
            line_width=0.5,
            line_color='white'
        ),
        text=customer_stats['state_name'],
        hovertemplate='<b>%{text}</b><br>Ort. Navlun: R$ %{marker.color:.2f}<extra></extra>'
    ),
    row=2, col=2
)

# Update all subplots
for i in range(1, 5):
    row = (i-1) // 2 + 1
    col = (i-1) % 2 + 1
    fig4.update_geos(
        showcountries=True,
        countrycolor="lightgray",
        showcoastlines=True,
        coastlinecolor="darkgray",
        projection_type="natural earth",
        center=dict(lat=-14, lon=-55),
        lataxis_range=[-35, 5],
        lonaxis_range=[-75, -30],
        row=row, col=col
    )

fig4.update_layout(
    title_text='Brezilya E-Ticaret - Multi-Metric Coğrafi Analiz',
    title_x=0.5,
    height=900,
    showlegend=False,
    font=dict(size=10)
)

fig4.write_html('advanced_features_outputs/04_interactive_map_dashboard.html')
print("✓ Harita 4 (Dashboard) kaydedildi: 04_interactive_map_dashboard.html")

print("\n" + "="*100)
print("✅ INTERACTIVE MAP VISUALIZATION TAMAMLANDI!")
print("="*100)
print(f"\n📁 Oluşturulan Dosyalar:")
print(f"   ✓ 01_interactive_map_orders.html")
print(f"   ✓ 02_interactive_map_revenue.html")
print(f"   ✓ 03_interactive_map_avg_value.html")
print(f"   ✓ 04_interactive_map_dashboard.html (Multi-metric)")
print(f"\n🌐 Haritaları açmak için: Dosyaya çift tıklayın (tarayıcıda açılır)")
print("="*100)
