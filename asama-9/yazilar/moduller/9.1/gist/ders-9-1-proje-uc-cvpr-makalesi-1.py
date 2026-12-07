"""Ders 0004 — Proje: üç CVPR makalesini Keshav yöntemiyle okumak.

Bu betik okuma projesinin sayısal kısmını denetler:
  1. Okuma süresi günlüğü (örnek kayıt) ve Keshav süre aralıkları.
  2. İkinci geçiş: tablo sayılarından metindeki iddiaları yeniden hesaplama.
  3. Üçüncü geçiş: OC-SORT Denklem 4 ve Denklem 6'yı sanal olarak yeniden kurma.
  4. Yeniden üretme planı: hesap bütçesi (GPU saati).
  5. Üç makalenin karşılaştırma tablosu (Markdown).
Yalnız CPU; tohum sabit; birkaç saniye sürer.
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")                      # ekran yok; PNG'ye çiz
import matplotlib.pyplot as plt

sys.stdout.reconfigure(encoding="utf-8")   # Windows konsolunda Türkçe harfler
CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
rng = np.random.default_rng(4)             # tek tohum: bütün rastgele sayılar buradan


def md_tablo(basliklar, satirlar):
    """Satır listesini Markdown tablosuna çevirir (tabulate paketine gerek yok)."""
    cizgi = "| " + " | ".join(basliklar) + " |"
    ayrac = "|" + "|".join("---" for _ in basliklar) + "|"
    govde = ["| " + " | ".join(str(h) for h in s) + " |" for s in satirlar]
    return "\n".join([cizgi, ayrac] + govde)


# ---------------------------------------------------------------- 1
print("=== 1. Okuma süresi günlüğü (ÖRNEK kayıt, gerçek ölçüm değil) ===")
# Keshav (2007), Bölüm 2.1-2.3: 1. geçiş 5-10 dk, 2. geçiş en çok 60 dk,
# 3. geçiş deneyimli okurda ~60 dk, yeni başlayanda 240-300 dk.
ARALIK = {1: (5, 10), 2: (0, 60), 3: (60, 300)}
gunluk = {                                  # dakika: (1. geçiş, 2. geçiş, 3. geçiş)
    "ConvNeXt": (9, 55, 150),
    "RT-DETR": (12, 70, 210),
    "OC-SORT": (8, 50, 240),
}
genel = 0
for ad, sureler in gunluk.items():
    toplam = sum(sureler)
    genel += toplam
    uyarilar = []
    for gecis, dk in enumerate(sureler, start=1):
        alt, ust = ARALIK[gecis]
        if not alt <= dk <= ust:
            uyarilar.append(f"{gecis}. geçiş {dk} dk, aralık {alt}-{ust}")
    durum = "aralıkta" if not uyarilar else "; ".join(uyarilar)
    print(f"{ad:9s} geçişler={sureler} toplam={toplam} dk ({toplam / 60:.2f} sa)  -> {durum}")
print(f"üç makale toplamı: {genel} dk = {genel / 60:.2f} saat")

fig, ax = plt.subplots(figsize=(7.5, 3.6))
renk = ["#4C72B0", "#DD8452", "#55A868"]
adlar = list(gunluk)
sol = np.zeros(len(adlar))
for g in range(3):
    deger = np.array([gunluk[a][g] for a in adlar])
    ax.barh(adlar, deger, left=sol, height=0.6, color=renk[g], label=f"{g + 1}. geçiş")
    for i, (x0, d) in enumerate(zip(sol, deger)):
        if d >= 15:                         # geniş çubuk: etiket çubuğun içinde
            ax.text(x0 + d / 2, i, str(d), ha="center", va="center", color="white", fontsize=9)
        else:                               # dar çubuk: etiket çubuğun üstünde
            ax.text(x0 + d / 2, i + 0.33, str(d), ha="center", va="bottom", fontsize=8)
    sol += deger
ax.axvline(10 + 60 + 300, color="gray", ls="--", lw=1)
ax.text(365, 2.85, "Keshav üst sınırı\n(yeni okur) 370 dk", ha="right", va="top", fontsize=8)
ax.set_ylim(-0.6, 2.9)
ax.set_xlabel("dakika (örnek kayıt)")
ax.set_title("Makale başına okuma süresi, geçişlere göre")
ax.legend(loc="lower right", fontsize=8)
fig.tight_layout()
fig.savefig(CIKTI / "0004_okuma_suresi.png", dpi=120)
plt.close(fig)

# ---------------------------------------------------------------- 2
print("\n=== 2. İkinci geçiş: tablodan iddia denetimi ===")
print("-- RT-DETR Tablo 3 (AP %, parametre M, gecikme ms) ile Bölüm 5.2 metni --")
t3 = {"A": (43.0, 31, 7.2), "B": (44.9, 32, 11.1), "C": (45.6, 32, 13.3),
      "D": (46.4, 35, 12.2), "DS5": (46.8, 35, 7.9), "E": (47.9, 42, 9.3)}
# (yeni, eski, metindeki AP farkı, metindeki gecikme değişimi %)
# eşik: metin AP'yi 0,1'e, gecikmeyi tam sayıya yuvarlar; tam sayıya yuvarlamanın payı 0,5
iddialar = [("B", "A", 1.9, +54), ("C", "B", 0.7, +20), ("D", "C", 0.8, -8),
            ("DS5", "D", 0.4, -35), ("E", "D", 1.5, -24)]
hepsi_tamam = True
for yeni, eski, ap_metin, gec_metin in iddialar:
    d_ap = t3[yeni][0] - t3[eski][0]
    d_gec = 100 * (t3[yeni][2] / t3[eski][2] - 1)
    tamam = abs(d_ap - ap_metin) < 0.05 and abs(d_gec - gec_metin) < 0.5
    hepsi_tamam &= tamam
    print(f"{yeni:3s} - {eski:3s}: dAP={d_ap:+.1f} (metin {ap_metin:+.1f})  "
          f"gecikme {d_gec:+.1f}% (metin {gec_metin:+d}%)  {'uyuyor' if tamam else 'UYMUYOR'}")
print("E/D parametre artışı: %.1f%% (metin +20%%)" % (100 * (t3["E"][1] / t3["D"][1] - 1)))
print(f"bütün iddialar (eşik: AP 0.05, gecikme 0.5 puan): {'uyuyor' if hepsi_tamam else 'uymuyor'}")
d_ap = t3["E"][0] - t3["DS5"][0]
d_gec = 100 * (t3["E"][2] / t3["DS5"][2] - 1)
print(f"metnin seçmediği karşılaştırma E - DS5: dAP={d_ap:+.1f}  gecikme {d_gec:+.1f}%")

print("-- RT-DETR Tablo 4: oranlar ve metindeki yüzdeler --")
prop_cls = (0.35, 0.82)   # (vanilla, belirsizlik-en-az); başlık (%) der ama değerler 0-1 oranı
prop_both = (0.30, 0.67)
print(f"Prop_cls artışı: {100 * (prop_cls[1] / prop_cls[0] - 1):.0f}%  "
      f"Prop_both artışı: {100 * (prop_both[1] / prop_both[0] - 1):.0f}%  (Şekil 6 metni: 138% ve 120%)")
# tablo iki ondalığa yuvarlar: gerçek değer ±0,005 içindedir; artışın alabileceği aralık
for ad, (a, b) in (("Prop_cls", prop_cls), ("Prop_both", prop_both)):
    alt = 100 * ((b - 0.005) / (a + 0.005) - 1)
    ust = 100 * ((b + 0.005) / (a - 0.005) - 1)
    print(f"{ad} artışı yuvarlama aralığı: {alt:.0f}% - {ust:.0f}%")

print("-- OC-SORT Tablo 5: bileşen başına HOTA farkı --")
t5 = [("temel", 64.9, 47.8), ("+ORU", 66.3, 48.5), ("+OCM", 66.4, 52.1), ("+OCR", 66.5, 52.1)]
for (ad0, m0, d0), (ad1, m1, d1) in zip(t5, t5[1:]):
    print(f"{ad1:5s}: MOT17-val {m1 - m0:+.1f}   DanceTrack-val {d1 - d0:+.1f}")

print("-- ConvNeXt Tablo 10 (ResNet-50 rejimi, 3 tohum ortalama ± std) --")
# (adım, doğruluk, std, ebeveyn adım): ebeveyn = karşılaştırılan önceki model
t10 = [
    ("enhanced recipe", 78.82, 0.07, None),
    ("stage ratio", 79.36, 0.07, "enhanced recipe"),
    ("patchify stem", 79.51, 0.18, "stage ratio"),
    ("depthwise conv", 78.28, 0.08, "patchify stem"),
    ("increase width", 80.50, 0.02, "depthwise conv"),
    ("inverting dims", 80.64, 0.03, "increase width"),
    ("move up dw conv", 79.92, 0.08, "inverting dims"),
    ("kernel 5", 80.35, 0.08, "move up dw conv"),
    ("kernel 7", 80.57, 0.14, "kernel 5"),
    ("kernel 9", 80.57, 0.06, "kernel 7"),
    ("kernel 11", 80.47, 0.11, "kernel 9"),
    ("ReLU->GELU", 80.62, 0.14, "kernel 7"),
    ("fewer activations", 81.27, 0.06, "ReLU->GELU"),
    ("fewer norms", 81.41, 0.09, "fewer activations"),
    ("BN->LN", 81.47, 0.09, "fewer norms"),
    ("separate d.s. conv", 81.97, 0.06, "BN->LN"),
]
tablo = {ad: (acc, s) for ad, acc, s, _ in t10}
n_tohum = 3
cubuk = []
for ad, acc, s, eb in t10[1:]:
    acc0, s0 = tablo[eb]
    fark = acc - acc0
    se = np.sqrt((s ** 2 + s0 ** 2) / n_tohum)      # iki ortalamanın farkının standart hatası
    karar = "belirgin" if abs(fark) >= 2 * se else "gürültü içinde"
    cubuk.append((ad, fark, 2 * se, karar))
    print(f"{ad:19s} fark={fark:+.2f}  2*SE={2 * se:.3f}  -> {karar}")
toplam = tablo["separate d.s. conv"][0] - tablo["enhanced recipe"][0]
print(f"reçeteden ConvNeXt-T'ye toplam: {toplam:+.2f} puan; reçetenin katkısı: {78.82 - 76.13:+.2f} puan")

fig, ax = plt.subplots(figsize=(7.5, 4.2))
y = np.arange(len(cubuk))
farklar = np.array([c[1] for c in cubuk])
hata = np.array([c[2] for c in cubuk])
renkler = ["#55A868" if c[3] == "belirgin" else "#C44E52" for c in cubuk]
ax.barh(y, farklar, xerr=hata, color=renkler, capsize=3)
ax.set_yticks(y, [c[0] for c in cubuk], fontsize=8)
ax.invert_yaxis()
ax.axvline(0, color="black", lw=0.8)
ax.set_xlabel("top-1 farkı (puan), hata çubuğu = 2·SE (3 tohum)")
ax.set_title("ConvNeXt yol haritası: her adımın katkısı (yeşil belirgin, kırmızı gürültü içinde)", fontsize=9)
fig.tight_layout()
fig.savefig(CIKTI / "0004_convnext_adimlar.png", dpi=120)
plt.close(fig)

# ---------------------------------------------------------------- 3
print("\n=== 3. Üçüncü geçiş: OC-SORT'u sanal olarak yeniden kurma ===")
sigma, n = 1.0, 200_000                     # konum gürültüsü 1 piksel
for dt in (1, 3):
    u0 = 100 + rng.normal(0, sigma, n)      # gerçek konum 100, iki bağımsız ölçüm
    u1 = 100 + 2 * dt + rng.normal(0, sigma, n)   # gerçek hız 2 piksel/kare
    hiz = (u1 - u0) / dt                    # Denklem 4
    kuram = np.sqrt(2) * sigma / dt
    goreli = abs(hiz.std() - kuram) / kuram
    print(f"dt={dt}: ölçülen std={hiz.std():.4f}  kuram sqrt(2)*sigma/dt={kuram:.4f}  "
          f"göreli hata={100 * goreli:.2f}%  {'geçti' if goreli < 0.01 else 'KALDI'} (eşik 1%)")

t1, t2 = 10, 13
z1, z2 = np.array([100.0, 50.0]), np.array([130.0, 62.0])
for t in range(t1 + 1, t2):
    z = z1 + (t - t1) / (t2 - t1) * (z2 - z1)   # sabit hız varsayımıyla sanal gözlem
    print(f"sanal gözlem t={t}: {z}")

# ---------------------------------------------------------------- 4
print("\n=== 4. Hesap bütçesi: GPU saati = E * N / (v * 3600) ===")
print("v (saniyede görüntü) VARSAYIMDIR; ilk deneyde ölçülüp yerine konur.")
planlar = [
    # (iş, epoch E, görüntü N, varsayılan v)
    ("RT-DETR-R50 6x (72 epoch)", 72, 118_000, 25),
    ("RT-DETR-R50 1x (12 epoch)", 12, 118_000, 25),
    ("RT-DETR-R50 değerlendirme", 1, 5_000, 50),
    ("ConvNeXt-T 300 epoch", 300, 1_200_000, 400),
    ("ConvNeXt-T değerlendirme", 1, 50_000, 1000),
    # DanceTrack-val: 25 video x 52,9 sn x 20 FPS ~ 26 450 kare (DanceTrack, Tablo 1; tahmin)
    ("OC-SORT YOLOX tespiti (val)", 1, 26_450, 25),
    ("MOTIP değerlendirme (val)", 1, 26_450, 20),
]
for is_adi, E, N, v in planlar:
    saat = E * N / (v * 3600)
    print(f"{is_adi:27s} E={E:3d} N={N:>9,d} v={v:4d}  ->  {saat:8.2f} GPU saati")
print(f"OC-SORT izleyici: eğitim yok; CPU'da 700 FPS ile {26_450 / 700:.0f} saniye (tespit hariç).")

# ---------------------------------------------------------------- 5
print("\n=== 5. Karşılaştırma tablosu (Markdown) ===")
satirlar = [
    ["ConvNeXt", "CVPR 2022", "omurga, sınıflama", "ImageNet-1K top-1",
     "82,1 (T)", "var / var", "ölçüm ve tasarım taraması"],
    ["RT-DETR", "CVPR 2024", "gerçek zamanlı tespit", "COCO val2017 AP",
     "53,1 (R50)", "var / var", "yeni sistem"],
    ["OC-SORT", "CVPR 2023", "çoklu nesne takibi", "DanceTrack HOTA",
     "54,6 (test)", "var / ByteTrack YOLOX", "çözümleme + yöntem"],
]
print(md_tablo(["makale", "yer", "görev", "ana ölçüt", "hedef sayı", "kod / ağırlık", "kategori"],
               satirlar))
print("\nPNG: 0004_okuma_suresi.png, 0004_convnext_adimlar.png")
