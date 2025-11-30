"""
BONUS: GeoPandas ile Brezilya Harita Görselleştirmesi
======================================================

Bu script, GeoPandas kullanarak Brezilya eyaletlerinin coğrafi haritasını
sipariş verilerine göre görselleştirir.

ÖNEMLİ: Bu script çalışması için şunlar gereklidir:
1. geopandas kütüphanesi: pip install geopandas
2. Brezilya shapefile dosyası

Shapefile'ı şu kaynaklardan edinebilirsiniz:
- IBGE (Instituto Brasileiro de Geografia e Estatística)
- Natural Earth Data (https://www.naturalearthdata.com/)
- https://github.com/thegisnetwork/Brazil_Shapefiles

Bu dosyada kodu hazır halde bulacaksınız, sadece shapefile yolunu 
güncellemeniz yeterlidir.
"""

import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np

# ============================================================================
# 1. VERİYİ YÜKLE
# ============================================================================
print("Veri yükleniyor...")
df = pd.read_csv('cleaned_data.csv', sep=';')
print(f"✓ {len(df):,} satır yüklendi")

# ============================================================================
# 2. EYALET İSTATİSTİKLERİNİ HESAPLA
# ============================================================================
print("\nEyalet istatistikleri hesaplanıyor...")

# Müşteri eyalet istatistikleri
customer_stats = df.groupby('customer_state').agg({
    'order_id': 'count',
    'payment_value': 'sum',
    'price': 'mean'
}).reset_index()

customer_stats.columns = ['state_code', 'order_count', 'total_revenue', 'avg_price']
print(f"✓ {len(customer_stats)} eyalet için müşteri istatistikleri hesaplandı")

# Satıcı eyalet istatistikleri
seller_stats = df.groupby('seller_state').agg({
    'order_id': 'count',
    'payment_value': 'sum'
}).reset_index()

seller_stats.columns = ['state_code', 'sales_count', 'sales_revenue']
print(f"✓ {len(seller_stats)} eyalet için satıcı istatistikleri hesaplandı")

# ============================================================================
# 3. GEOPANDAS İLE HARİTA GÖRSELLEŞTİRMESİ
# ============================================================================

def visualize_with_geopandas(shapefile_path):
    """
    GeoPandas kullanarak harita görselleştirmesi
    
    Parametreler:
    -------------
    shapefile_path : str
        Brezilya eyaletleri shapefile dosyasının yolu
        Örnek: 'brazil_states/brazil_states.shp'
    """
    
    print(f"\nShapefile yükleniyor: {shapefile_path}")
    
    try:
        # Shapefile'ı yükle
        brazil_map = gpd.read_file(shapefile_path)
        print(f"✓ Shapefile yüklendi: {len(brazil_map)} eyalet")
        
        # Sütun isimlerini kontrol et
        print(f"Shapefile sütunları: {brazil_map.columns.tolist()}")
        
        # Eyalet kodu sütununu bul (genellikle 'SIGLA', 'UF', 'STATE' gibi isimler kullanılır)
        state_code_column = None
        for col in ['SIGLA', 'UF', 'STATE', 'state', 'sigla', 'uf']:
            if col in brazil_map.columns:
                state_code_column = col
                break
        
        if state_code_column is None:
            print("⚠️ Eyalet kodu sütunu bulunamadı. Lütfen shapefile sütunlarını kontrol edin.")
            return
        
        # Verileri birleştir
        brazil_with_data = brazil_map.merge(
            customer_stats,
            left_on=state_code_column,
            right_on='state_code',
            how='left'
        )
        
        # ========================================================================
        # VİZUALİZASYON 1: Sipariş Sayısı Haritası
        # ========================================================================
        fig, ax = plt.subplots(1, 1, figsize=(15, 12))
        
        brazil_with_data.plot(
            column='order_count',
            cmap='YlOrRd',
            legend=True,
            ax=ax,
            legend_kwds={
                'label': "Sipariş Sayısı",
                'orientation': "horizontal",
                'shrink': 0.7
            },
            missing_kwds={
                "color": "lightgrey",
                "label": "Veri Yok"
            }
        )
        
        ax.set_title('Brezilya Eyaletleri - Sipariş Sayısı Dağılımı', 
                     fontsize=16, fontweight='bold', pad=20)
        ax.axis('off')
        
        plt.tight_layout()
        plt.savefig('cleaning_outputs/09_brazil_order_map.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("✓ Sipariş haritası kaydedildi: cleaning_outputs/09_brazil_order_map.png")
        
        # ========================================================================
        # VİZUALİZASYON 2: Toplam Gelir Haritası
        # ========================================================================
        fig, ax = plt.subplots(1, 1, figsize=(15, 12))
        
        brazil_with_data.plot(
            column='total_revenue',
            cmap='Greens',
            legend=True,
            ax=ax,
            legend_kwds={
                'label': "Toplam Gelir (R$)",
                'orientation': "horizontal",
                'shrink': 0.7
            },
            missing_kwds={
                "color": "lightgrey",
                "label": "Veri Yok"
            }
        )
        
        ax.set_title('Brezilya Eyaletleri - Toplam Gelir Dağılımı', 
                     fontsize=16, fontweight='bold', pad=20)
        ax.axis('off')
        
        plt.tight_layout()
        plt.savefig('cleaning_outputs/10_brazil_revenue_map.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("✓ Gelir haritası kaydedildi: cleaning_outputs/10_brazil_revenue_map.png")
        
        # ========================================================================
        # VİZUALİZASYON 3: Ortalama Fiyat Haritası
        # ========================================================================
        fig, ax = plt.subplots(1, 1, figsize=(15, 12))
        
        brazil_with_data.plot(
            column='avg_price',
            cmap='Blues',
            legend=True,
            ax=ax,
            legend_kwds={
                'label': "Ortalama Sipariş Fiyatı (R$)",
                'orientation': "horizontal",
                'shrink': 0.7
            },
            missing_kwds={
                "color": "lightgrey",
                "label": "Veri Yok"
            }
        )
        
        ax.set_title('Brezilya Eyaletleri - Ortalama Sipariş Fiyatı', 
                     fontsize=16, fontweight='bold', pad=20)
        ax.axis('off')
        
        plt.tight_layout()
        plt.savefig('cleaning_outputs/11_brazil_avg_price_map.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("✓ Ortalama fiyat haritası kaydedildi: cleaning_outputs/11_brazil_avg_price_map.png")
        
        # ========================================================================
        # VİZUALİZASYON 4: Çoklu Harita (Facet Grid)
        # ========================================================================
        fig, axes = plt.subplots(2, 2, figsize=(20, 16))
        
        # Sipariş sayısı
        brazil_with_data.plot(
            column='order_count',
            cmap='YlOrRd',
            legend=True,
            ax=axes[0, 0],
            legend_kwds={'shrink': 0.5}
        )
        axes[0, 0].set_title('Sipariş Sayısı', fontsize=12, fontweight='bold')
        axes[0, 0].axis('off')
        
        # Toplam gelir
        brazil_with_data.plot(
            column='total_revenue',
            cmap='Greens',
            legend=True,
            ax=axes[0, 1],
            legend_kwds={'shrink': 0.5}
        )
        axes[0, 1].set_title('Toplam Gelir', fontsize=12, fontweight='bold')
        axes[0, 1].axis('off')
        
        # Ortalama fiyat
        brazil_with_data.plot(
            column='avg_price',
            cmap='Blues',
            legend=True,
            ax=axes[1, 0],
            legend_kwds={'shrink': 0.5}
        )
        axes[1, 0].set_title('Ortalama Fiyat', fontsize=12, fontweight='bold')
        axes[1, 0].axis('off')
        
        # Yoğunluk (sipariş / alan)
        # Not: Alan hesabı için shapefile'da alan bilgisi olmalı
        axes[1, 1].axis('off')
        brazil_with_data.plot(
            ax=axes[1, 1],
            color='lightblue',
            edgecolor='black'
        )
        axes[1, 1].set_title('Tüm Eyaletler', fontsize=12, fontweight='bold')
        
        plt.suptitle('Brezilya E-Ticaret Analizi - Coğrafi Görünüm', 
                     fontsize=18, fontweight='bold', y=0.98)
        plt.tight_layout()
        plt.savefig('cleaning_outputs/12_brazil_combined_maps.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("✓ Birleşik harita kaydedildi: cleaning_outputs/12_brazil_combined_maps.png")
        
        print("\n" + "="*70)
        print("GeoPandas görselleştirmesi tamamlandı!")
        print("="*70)
        
    except FileNotFoundError:
        print(f"\n❌ HATA: Shapefile bulunamadı!")
        print(f"Yol: {shapefile_path}")
        print("\nShapefile edinmek için:")
        print("1. https://www.naturalearthdata.com/")
        print("2. https://github.com/thegisnetwork/Brazil_Shapefiles")
        print("3. IBGE resmi websitesi")
        
    except Exception as e:
        print(f"\n❌ HATA: {str(e)}")
        print("Shapefile yolunu ve formatını kontrol edin.")


# ============================================================================
# ALTERNATİF: PLOTLY İLE İNTERAKTİF HARİTA
# ============================================================================

def visualize_with_plotly():
    """
    Plotly kullanarak interaktif harita görselleştirmesi
    
    Not: Bu metot shapefile gerektirmez, built-in Brazil haritası kullanır
    """
    
    try:
        import plotly.express as px
        
        print("\nPlotly ile interaktif harita oluşturuluyor...")
        
        # Plotly için veri hazırla
        fig = px.choropleth(
            customer_stats,
            locations='state_code',
            locationmode='country names',  # veya 'ISO-3' Brezilya için
            color='order_count',
            hover_name='state_code',
            hover_data={
                'order_count': ':,',
                'total_revenue': ':,.2f',
                'avg_price': ':,.2f'
            },
            color_continuous_scale='YlOrRd',
            title='Brezilya Eyaletleri - Sipariş Dağılımı (İnteraktif)'
        )
        
        fig.update_geos(
            fitbounds="locations",
            visible=False
        )
        
        fig.write_html('cleaning_outputs/13_brazil_interactive_map.html')
        print("✓ İnteraktif harita kaydedildi: cleaning_outputs/13_brazil_interactive_map.html")
        
    except ImportError:
        print("⚠️ Plotly yüklü değil. Yüklemek için: pip install plotly")
    except Exception as e:
        print(f"⚠️ İnteraktif harita oluşturulamadı: {str(e)}")


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    print("="*70)
    print("GEOPANDAS BONUS: Brezilya Harita Görselleştirmesi")
    print("="*70)
    
    # Eyalet istatistiklerini göster
    print("\n📊 Top 10 Eyalet (Sipariş Sayısına Göre):")
    print(customer_stats.sort_values('order_count', ascending=False).head(10).to_string(index=False))
    
    print("\n" + "="*70)
    print("SHAPEFILE KULLANIMI")
    print("="*70)
    print("\n📝 Bu scripti çalıştırmak için:")
    print("1. Brezilya shapefile'ını indirin")
    print("2. Aşağıdaki satırı uncomment edin ve shapefile yolunu güncelleyin:")
    print("   # visualize_with_geopandas('path/to/brazil_states.shp')")
    print("\nÖrnek:")
    print("   visualize_with_geopandas('brazil_geo/BR_UF_2020.shp')")
    
    # Shapefile yoksa uncomment edip çalıştırın
    # visualize_with_geopandas('brazil_states.shp')
    
    # Plotly alternatifi
    print("\n" + "="*70)
    print("PLOTLY ALTERNATİFİ (Shapefile gerektirmez)")
    print("="*70)
    # visualize_with_plotly()
    
    print("\n✅ Script hazır! Shapefile yolunu güncelleyip fonksiyonu çağırın.")
