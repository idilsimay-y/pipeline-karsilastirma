import os
import random
import cv2
import numpy as np
import matplotlib.pyplot as plt

random.seed(42)
np.random.seed(42)

GIRDI_KLASORU = os.path.join("veri_seti", "hasta")
CIKTI_P1 = "pipeline_1_cikti"
CIKTI_P2 = "pipeline_2_cikti"

os.makedirs(CIKTI_P1, exist_ok=True)
os.makedirs(CIKTI_P2, exist_ok=True)

HEDEF_SAYI = 1000
DESTEKLENEN_UZANTILAR = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")

# --- PIPELINE 1: BASİT HAT ---

def p1_gri_tonlama(goruntu):
    if len(goruntu.shape) == 3:
        return cv2.cvtColor(goruntu, cv2.COLOR_BGR2GRAY)
    return goruntu

def p1_gauss_bulanikligi(goruntu):
    return cv2.GaussianBlur(goruntu, (3, 3), 0)

def p1_yatay_yansitma(goruntu):
    return cv2.flip(goruntu, 1)

def p1_sabit_dondurme(goruntu, aci):
    h, w = goruntu.shape[:2]
    matris = cv2.getRotationMatrix2D((w// 2, h // 2), aci, 1.0)
    return cv2.warpAffine(goruntu, matris, (w,h), borderMode=cv2.BORDER_REFLECT)


# --- PIPELINE 2: GELİŞMİŞ TIBBİ HAT ---

def p2_bilateral_filtre(goruntu):
    return cv2.bilateralFilter(goruntu, d=5, sigmaColor=50, sigmaSpace=50)
# kenarları koruyarak düz alanlardaki gürültüyü temizler

def p2_clahe_uygula(goruntu):
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(goruntu)
#görüntüyü 8x8 küçük karelere bölüp yerel konstratı arttırır

def p2_rastgele_dondurme(goruntu, max_aci=15):
    aci = random.uniform(-max_aci, max_aci)
    h, w = goruntu.shape[:2]
    matris = cv2.getRotationMatrix2D((w // 2, h // 2), aci, 1.0)
    return cv2.warpAffine(goruntu, matris, (w, h), borderMode=cv2.BORDER_REFLECT)

def p2_rastgele_kaydirma(goruntu, max_oran=0.06):
    h, w = goruntu.shape[:2]
    tx = random.uniform(-max_oran, max_oran) * w
    ty = random.uniform(-max_oran, max_oran) * h
    matris = np.float32([[1, 0, tx], [0, 1, ty]])
    return cv2.warpAffine(goruntu, matris, (w, h), borderMode=cv2.BORDER_REFLECT)

def p2_parlaklik_jitter(goruntu, aralik=0.15):
    carpan = random.uniform(1.0 - aralik, 1.0 + aralik)
    yeni = np.clip(goruntu.astype(np.float32) * carpan, 0, 255)
    return yeni.astype(np.uint8)


def goruntuleri_oku(klasor):
    dosyalar = []
    if not os.path.exists(klasor):
        return dosyalar
    for ad in sorted(os.listdir(klasor)):
        if ad.lower().endswith(DESTEKLENEN_UZANTILAR):
            img = cv2.imread(os.path.join(klasor, ad))
            if img is not None:
                dosyalar.append((ad, img))
    return dosyalar

def karsilastirma_grafigi_olustur(ornek_img, p1_img, p2_img, kayit_adi="karsilastirma_analizi.png"):
    orijinal_goster = cv2.cvtColor(ornek_img, cv2.COLOR_BGR2GRAY) if len(ornek_img.shape) == 3 else ornek_img

    fig, eksenler = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Tıbbi Görüntü Ön İşleme ve Artırma Karşılaştırması", fontsize=14, fontweight="bold")

    eksenler[0].imshow(orijinal_goster, cmap="gray")
    eksenler[0].set_title("Orijinal Hasta Görüntüsü")
    eksenler[0].axis("off")

    eksenler[1].imshow(p1_img, cmap="gray")
    eksenler[1].set_title("Pipeline 1\n(Gri + Gauss + Yansıtma +-5 derece)")
    eksenler[1].axis("off")

    eksenler[2].imshow(p2_img, cmap="gray")
    eksenler[2].set_title("Pipeline 2\n(Bilateral + CLAHE + Rastgele Artırma)")
    eksenler[2].axis("off")

    plt.tight_layout()
    plt.savefig(kayit_adi, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Grafik kaydedildi: {kayit_adi}")

def ozet_tablo_yazdir(orijinal_sayi, p1_sayi, p2_sayi):
    print("\n" + "=" * 62)
    print(f"{'Aşama / Sınıf':<32} | {'Görüntü Sayısı':>12} | {'Durum':<10}")
    print("-" * 62)
    print(f"{'Orijinal Hasta (Azınlık)':<32} | {orijinal_sayi:>12} | {'Ham Veri':<10}")
    print(f"{'Pipeline 1 Çıktısı (Basit)':<32} | {p1_sayi:>12} | {'Tamamlandı':<10}")
    print(f"{'Pipeline 2 Çıktısı (Gelişmiş)':<32} | {p2_sayi:>12} | {'Tamamlandı':<10}")
    print("=" * 62 + "\n")

def main():
    hasta_verileri = goruntuleri_oku(GIRDI_KLASORU)
    if not hasta_verileri:
        print(f"Hata: '{GIRDI_KLASORU}' klasöründe okunabilir görüntü bulunamadı!")
        return
    
    print(f"Toplam {len(hasta_verileri)} hasta görüntü okundu.")


    # pipeline 1 üretimi
    sabit_acilar = [-5, -3, -2, 0, 2, 3, 5]
    p1_sayac = 0
    while p1_sayac < HEDEF_SAYI:
        for _, img in hasta_verileri:
            if p1_sayac >= HEDEF_SAYI:
                break
            islenmis = p1_gauss_bulanikligi(p1_gri_tonlama(img))
            if p1_sayac % 2 == 1:
                islenmis = p1_yatay_yansitma(islenmis)
            islenmis = p1_sabit_dondurme(islenmis, sabit_acilar[p1_sayac % len (sabit_acilar)])
            cv2.imwrite(os.path.join(CIKTI_P1, f"p1_{p1_sayac:04d}.png"), islenmis)
            p1_sayac += 1


    # pipeline 2 üretimi
    p2_sayac = 0
    while p2_sayac < HEDEF_SAYI:
        for _, img in hasta_verileri:
            if p2_sayac >= HEDEF_SAYI:
                break
            islenmis = p2_clahe_uygula(p2_bilateral_filtre(p1_gri_tonlama(img)))
            if random.random() < 0.5:
                islenmis = p1_yatay_yansitma(islenmis)
            islenmis = p2_parlaklik_jitter(p2_rastgele_kaydirma(p2_rastgele_dondurme(islenmis)))
            cv2.imwrite(os.path.join(CIKTI_P2, f"p2_{p2_sayac:04d}.png"), islenmis)
            p2_sayac += 1

    # örnek png grafiği ve özet tablo
    _, ornek = hasta_verileri[0]
    ornek_gri = p1_gri_tonlama(ornek)
    ornek_p1 = p1_sabit_dondurme(p1_gauss_bulanikligi(ornek_gri), 5)
    ornek_p2 = p2_parlaklik_jitter(p2_rastgele_kaydirma(p2_rastgele_dondurme(p2_clahe_uygula(p2_bilateral_filtre(ornek_gri)))))

    karsilastirma_grafigi_olustur(ornek, ornek_p1, ornek_p2)
    ozet_tablo_yazdir(len(hasta_verileri), p1_sayac, p2_sayac)

if __name__ == "__main__":
    main()