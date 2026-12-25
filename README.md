# Proje 3: Tıbbi Görüntülerde Sınıf Dengesizliğini Gidermeye Yönelik Ön İşleme ve Veri Artırma Analizi

## 1. Projenin Amacı
Veri setinde 1000 sağlıklı (çoğunluk) ve 100 hasta (azınlık) görüntü bulunduğundan **sınıf dengesizliği (class imbalance)** sorunu vardır. Bu dengesizlikle eğitilen bir yapay zeka modeli çoğu zaman "sağlıklı" tahminine yönelebilir. Bu projede sağlıklı görüntülere dokunulmadan, yalnızca 100 hasta görüntüsü iki farklı Python/OpenCV hattı (pipeline) ile işlenip **1000'er adet** görüntüye çoğaltılmıştır.

## 2. Pipeline Karşılaştırması

| Özellik | Pipeline 1 (Basit Hat) | Pipeline 2 (Gelişmiş Hat) |
| :--- | :--- | :--- |
| **Ön İşleme** | Gri Tonlama + Hafif Gauss Bulanıklığı (`3x3`) | Gri Tonlama + Bilateral Filtre + CLAHE (`clipLimit=2.0`, `8x8`) |
| **Veri Artırma** | Yatay Yansıtma + Sabit Döndürme (`-5°` ile `+5°`) | Rastgele Yatay Yansıtma + Rastgele Döndürme (`±15°`) + Hafif Kaydırma (`±%6`) + Parlaklık Değişimi (`±%15`) |
| **Çıktı Sayısı** | 1000 Hasta Görüntüsü | 1000 Hasta Görüntüsü |

## 3. Mühendislik Kararları ve Gerekçeler
* **Neden Bilateral Filtre + CLAHE?** Gauss bulanıklığı görüntüdeki her yeri eşit yumuşattığı için ince kenarları ve küçük lezyon sınırlarını bulanıklaştırabilir. **Bilateral Filtre** düz alanlardaki gürültüyü temizlerken kenarları korur. **CLAHE** ise görüntüyü `8x8` küçük kutucuklara bölerek yerel kontrastı artırır ve düşük kontrastlı tıbbi detayları belirginleştirir.
* **Tıbbi Hassasiyet Nasıl Korundu?** Normal dokuyu hastalık gibi gösterebilecek veya lezyon şeklini bozabilecek elastik deformasyondan kaçınıldı. Döndürme `±15°`, kaydırma `±%6` ve parlaklık değişimi `±%15` ile sınırlandırıldı.
* **Hangi Pipeline Daha Başarılı Olur?** **Pipeline 2** daha başarılı olacaktır. Pipeline 1 birbirine çok benzeyen görüntüler ürettiği için ezberleme (*overfitting*) riski taşır; Pipeline 2 ise hem dokuları belirginleştirir hem de gerçekçi çeşitlilik sağlar.

## 4. Dosya Yapısı
* `proje3.py`: İki pipeline'ı çalıştıran, grafiği ve özet tabloyu üreten ana kod.
* `karsilastirma_analizi.png`: Orijinal, Pipeline 1 ve Pipeline 2 görüntülerinin yan yana karşılaştırması.
* `pipeline_1_cikti/`: Basit hat ile üretilen 1000 hasta görüntüsü.
* `pipeline_2_cikti/`: Gelişmiş hat ile üretilen 1000 hasta görüntüsü.
* `requirements.txt`: Gerekli Python kütüphaneleri.
* `.gitignore`: Git dışı bırakılacak veri ve geçici dosyalar.

## 5. Çalıştırma
```bash
pip install -r requirements.txt
python proje3.py