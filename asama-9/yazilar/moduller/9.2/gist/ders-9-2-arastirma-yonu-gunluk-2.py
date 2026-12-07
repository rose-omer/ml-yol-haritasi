"""Ders 0005: araştırma sorusu, hızlı deney modeli ve araştırma günlüğü.

Bölümler:
1. Ölçek hesapları (Hamming yüzde 10, Karpathy 10 400 saat, Schulman keşif günü)
2. Soru biçimi denetimi: "X koşulunda Y yöntemi Z metriğini ne kadar değiştirir?"
3. Hızlı deney modeli: P(en az bir başarı) = 1 - (1 - s)^n, gereken deney sayısı, Monte Carlo
4. Araştırma günlüğü (örnek veri): şablon denetimi ve haftalık gözden geçirme
5. Yön değiştirme ölçütü: tohum gürültüsü eşiği ve karar
Yalnız CPU; tohum sabit; birkaç saniyede biter.
"""
import importlib
import math
import os
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # ekran yok; PNG'ye çiz
import matplotlib.pyplot as plt
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")   # Windows konsolunda Türkçe harfler
CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
TOHUM = 0


def tohum_sabitle(tohum, deterministik=False):
    """Aşama 3, Ders 0030'daki fonksiyon: bütün rastgelelik kaynaklarını tek tohumdan kur."""
    os.environ["PYTHONHASHSEED"] = str(tohum)
    random.seed(tohum)
    np.random.seed(tohum)
    try:
        torch = importlib.import_module("torch")
    except ImportError:
        return None                        # bu ortamda torch yok: burada biter
    torch.manual_seed(tohum)
    torch.cuda.manual_seed_all(tohum)
    if deterministik:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":16:8")
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)
    return torch


def denetle(ad, kosul):
    print(f"  [{'GEÇTİ' if kosul else 'KALDI'}] {ad}")
    return kosul


tohum_sabitle(TOHUM)
rng = np.random.default_rng(TOHUM)
sonuclar = []

# ---------------------------------------------------------------- 1
print("=== 1. Ölçek hesapları ===")
hafta, cuma = 40, 4                        # 40 saatlik hafta, Cuma öğleden sonra 4 saat (örnek)
print(f"Hamming 'büyük düşünce zamanı': {cuma} / {hafta} saat = {cuma / hafta:.2f}")
sonuclar.append(denetle("Cuma öğleden sonrası haftanın 0.10'u (Hamming: %10)", cuma / hafta == 0.10))
uzman = 5 * 260 * 8
print(f"Karpathy: 5 yıl x 260 iş günü x 8 saat = {uzman} saat")
sonuclar.append(denetle("Karpathy çarpımı 10400 saat", uzman == 10400))
eps = 1 / 5
print(f"Schulman: haftada 1 gün keşif / 5 iş günü = {eps:.2f}")
for zorluk in (2, 3):
    print(f"Karpathy: 10 kat önem, {zorluk} kat zorluk -> birim emek başına değer {10 / zorluk:.2f} kat")

# ---------------------------------------------------------------- 2
print("\n=== 2. Soru biçimi denetimi ===")
ALANLAR = ("kosul", "yontem", "metrik", "temel", "beklenen", "butce")


def soru_denetle(soru):
    """Eksik alanların listesini döndürür; boş liste soru tamam demektir."""
    eksik = [a for a in ALANLAR if not str(soru.get(a, "")).strip()]
    beklenen = str(soru.get("beklenen", ""))
    if beklenen.strip() and not any(ch.isdigit() for ch in beklenen):
        eksik.append("beklenen (sayı yok)")
    return eksik


def soru_cumlesi(s):
    return (f"{s['kosul']} koşulunda {s['yontem']} yöntemi, {s['temel']} temel çizgisine göre "
            f"{s['metrik']} metriğini ne kadar değiştirir? "
            f"Beklenti: {s['beklenen']}. Bütçe: {s['butce']}.")


iyi = {"kosul": "gece IR görüntüsü", "yontem": "sensör gürültüsü artırması",
       "metrik": "doğrulama AP50", "temel": "artırmasız ince ayar",
       "beklenen": "+2 puan ya da daha çok", "butce": "2 hafta, 20 GPU saati"}
kotu = {"yontem": "gürültü artırması", "beklenen": "işe yarar"}
print("iyi soru :", soru_cumlesi(iyi))
print("eksik    :", soru_denetle(iyi))
print("kötü soru: 'Gürültü artırması işe yarar mı?'")
print("eksik    :", soru_denetle(kotu))
sonuclar.append(denetle("iyi soruda eksik alan yok", soru_denetle(iyi) == []))
sonuclar.append(denetle("kötü soruda 5 eksik (4 boş alan + sayısız beklenti)", len(soru_denetle(kotu)) == 5))

# ---------------------------------------------------------------- 3
print("\n=== 3. Hızlı deney modeli ===")


def en_az_bir(s, n):
    """n bağımsız denemede en az bir başarı olasılığı."""
    return 1 - (1 - s) ** n


def gereken_n(s, g):
    """P(en az bir) >= g için en küçük n."""
    return math.ceil(math.log(1 - g) / math.log(1 - s))


T, s = 20.0, 0.1                           # haftalık deney saati, deneme başına başarı olasılığı
print(f"T = {T} saat/hafta, s = {s}")
p_hafta = {}
for c in (8.0, 0.5):
    n = int(T // c)
    p_hafta[c] = en_az_bir(s, n)
    print(f"c = {c:>4} saat: n = {n:>2}, P(en az bir) = {p_hafta[c]:.6f}, "
          f"beklenen süre c/s = {c / s:.1f} saat")
sonuclar.append(denetle("c = 8: P = 0.19", abs(p_hafta[8.0] - 0.19) < 1e-12))
sonuclar.append(denetle("c = 0.5: P = 0.985219 (elle hesap)", abs(p_hafta[0.5] - 0.985219) < 5e-7))
n90 = gereken_n(s, 0.9)
print(f"g = 0.9 için gereken n = ceil({math.log(0.1):.6f} / {math.log(0.9):.7f}) = "
      f"ceil({math.log(0.1) / math.log(0.9):.3f}) = {n90}")
print(f"  süre: c = 0.5 -> {n90 * 0.5:.1f} saat; c = 8 -> {n90 * 8:.0f} saat = {n90 * 8 / T:.1f} hafta")
sonuclar.append(denetle("gereken n = 22", n90 == 22))
a = 0.5                                    # küçük deneyin büyük ölçeğe aktarım payı (varsayım)
p_kucuk = en_az_bir(a * s, 40)
print(f"aktarım a = {a}: s_k = {a * s}, n = 40 -> P = {p_kucuk:.6f}")
sonuclar.append(denetle("aktarımlı P = 0.871488 (elle hesap)", abs(p_kucuk - 0.871488) < 5e-7))

N = 200_000                                # benzetilen hafta sayısı
en_buyuk = 0.0
for c in (8.0, 0.5):
    n = int(T // c)
    basari = rng.random((N, n)) < s        # her satır bir hafta, her sütun bir deney
    mc = basari.any(axis=1).mean()
    en_buyuk = max(en_buyuk, abs(mc - en_az_bir(s, n)))
    print(f"Monte Carlo c = {c:>4}: {mc:.4f} (analitik {en_az_bir(s, n):.4f})")
sonuclar.append(denetle(f"MC ile analitik farkı < 0.005 (en büyük {en_buyuk:.4f})", en_buyuk < 0.005))
geo = rng.geometric(s, size=N)             # ilk başarıya kadar deneme sayısı
print(f"ilk başarıya kadar deneme: MC ortalama {geo.mean():.3f}, kuram 1/s = {1 / s:.1f}")
sonuclar.append(denetle("geometrik ortalama 10 ± 0.1", abs(geo.mean() - 10) < 0.1))

# ---------------------------------------------------------------- 4
print("\n=== 4. Araştırma günlüğü (örnek veri) ===")
GUNLUK = """
## 2026-11-16 | P1 | 4 saat | e01
- Soru: Gece IR koşulunda sensör gürültüsü artırması AP50'yi ne kadar değiştirir?
- Deney: d01 temel; 2000 görüntülük alt küme, 3 epoch, artırma yok, tohum 0
- Sonuç: temel AP50 41.2; boru hattı uçtan uca çalışıyor
- Ölçüm: temel=41.2
- Sonraki adım: d02 zayıf gürültü artırması (sigma 0.05), aynı ayar
- Kapatır: -
- Durum: sürüyor

## 2026-11-17 | P1 | 4 saat | e02
- Soru: aynı (P1)
- Deney: d02 zayıf artırma, tohum 0
- Sonuç: AP50 42.0; tek tohumla fark küçük, gürültü bilinmiyor
- Ölçüm: zayif=42.0
- Sonraki adım: temel için 2 tohum daha (tohum gürültüsünü ölç)
- Kapatır: e01
- Durum: sürüyor

## 2026-11-18 | P1 | 3 saat | e03
- Soru: aynı (P1)
- Deney: d03 temel, tohum 1 ve 2
- Sonuç: 40.6 ve 41.5; temel üç tohumda yayılıyor
- Ölçüm: temel=40.6, temel=41.5
- Sonraki adım: d04 güçlü artırma (sigma 0.10 + bulanıklık), 3 tohum
- Kapatır: e02
- Durum: sürüyor

## 2026-11-19 | P2 | 4 saat | e04
- Soru: Gece IR koşulunda sıcaklık ölçekleme ECE'yi ne kadar düşürür?
- Deney: d05 doğrulama kümesinde sıcaklık ayarı
- Sonuç: ECE 0.081 -> 0.074
- Ölçüm: -
- Sonraki adım: eşik başına yanlış alarm/saat ölç
- Kapatır: -
- Durum: sürüyor

## 2026-11-20 | P3 | 3 saat | e05
- Soru: SAM maskeleri gece etiketlemesini hızlandırır mı? (keşif günü)
- Deney: d06 50 görüntüye göz ile bakış
- Sonuç: gündüz maskeleri iyi, gece maskeleri zayıf (göz kararı)
- Ölçüm: -
- Sonraki adım: 50 görüntüde maske IoU ölç
- Kapatır: -
- Durum: keşif

## 2026-11-23 | P1 | 4 saat | e06
- Soru: aynı (P1)
- Deney: d04 güçlü artırma, tohum 0
- Sonuç: AP50 43.9
- Ölçüm: guclu=43.9
- Sonraki adım: güçlü artırma, tohum 1 ve 2
- Kapatır: e03
- Durum: sürüyor

## 2026-11-24 | P2 | 2 saat | e07
- Soru: aynı (P2)
- Deney: d07 eşik başına yanlış alarm/saat, yarıda kesildi
- Sonuç: sonuç yok; P1 öncelikli
- Ölçüm: -
- Sonraki adım: -
- Kapatır: e04
- Durum: bırakıldı

## 2026-11-25 | P1 | 4 saat | e08
- Soru: aynı (P1)
- Deney: d08 güçlü artırma, tohum 1 ve 2
- Sonuç: 43.5 ve 44.2
- Ölçüm: guclu=43.5, guclu=44.2
- Sonraki adım: tam veride tek koşu (d09) hazırla
- Kapatır: e06
- Durum: sürüyor

## 2026-11-26 | P1 | 3 saat | e09
- Soru: aynı (P1)
- Deney: d09 hazırlığı; tam veri yapılandırması ve veri yükleme denetimi
- Sonuç: yükleme hızı yeterli; koşu hafta sonu
- Ölçüm: -
- Sonraki adım: d09 tam veri koşusu
- Kapatır: e08
- Durum: sürüyor

## 2026-11-27 | P3 | 3 saat | e10
- Soru: Düşük ışık iyileştirme ön işlemi tespite yardım eder mi? (keşif günü)
- Deney: d10 bir makalenin birinci geçişi
- Sonuç: yöntem ağır; kenar cihazda pahalı
- Ölçüm: -
- Sonraki adım: -
- Kapatır: -
- Durum: keşif
"""
ZORUNLU = ("tarih", "Soru", "Deney", "Sonuç", "Sonraki adım")   # müfredattaki şablon


def gunluk_oku(metin):
    """'## tarih | proje | saat | kimlik' başlıklı kayıtları sözlük listesine çevirir."""
    kayitlar = []
    for blok in metin.strip().split("\n## ")[0:]:
        satirlar = blok.strip().lstrip("# ").splitlines()
        tarih, proje, saat, kimlik = [x.strip() for x in satirlar[0].split("|")]
        k = {"tarih": tarih, "proje": proje, "saat": float(saat.split()[0]), "kimlik": kimlik}
        for satir in satirlar[1:]:
            ad, _, deger = satir.lstrip("- ").partition(": ")
            k[ad] = deger.strip()
        k["olcum"] = [(kol, float(v)) for kol, v in re.findall(r"(\w+)=([\d.]+)", k.get("Ölçüm", ""))]
        kayitlar.append(k)
    return kayitlar


kayitlar = gunluk_oku(GUNLUK)
eksikli = [k["kimlik"] for k in kayitlar if any(not k.get(a, "").strip() for a in ZORUNLU)]
print(f"kayıt sayısı: {len(kayitlar)}, zorunlu alanı eksik kayıt: {eksikli}")
sonuclar.append(denetle("10 kaydın hepsinde beş zorunlu alan dolu", len(kayitlar) == 10 and not eksikli))

hafta_no = lambda t: 1 if t <= "2026-11-22" else 2           # 16-20 Kasım: hafta 1
saat = defaultdict(float)                                    # (hafta, proje) -> saat
for k in kayitlar:
    saat[(hafta_no(k["tarih"]), k["proje"])] += k["saat"]
projeler = sorted({k["proje"] for k in kayitlar})
print(f"{'proje':<6}{'hafta 1':>9}{'hafta 2':>9}{'toplam':>8}{'pay':>8}")
toplam = sum(saat.values())
pay = {}
for p in projeler:
    h1, h2 = saat[(1, p)], saat[(2, p)]
    pay[p] = (h1 + h2) / toplam
    print(f"{p:<6}{h1:>9.1f}{h2:>9.1f}{h1 + h2:>8.1f}{pay[p]:>8.4f}")
print(f"{'toplam':<6}{sum(saat[(1, p)] for p in projeler):>9.1f}{sum(saat[(2, p)] for p in projeler):>9.1f}{toplam:>8.1f}")
sonuclar.append(denetle("toplam 34 saat (elle hesap)", toplam == 34))

durum = {k["proje"]: k["Durum"] for k in kayitlar}            # her projenin son durumu
yarim = sum(k["saat"] for k in kayitlar if durum[k["proje"]] == "bırakıldı") / toplam
kesif = sum(k["saat"] for k in kayitlar if durum[k["proje"]] == "keşif") / toplam
print(f"yarım bırakılan projeye giden pay pi_yarim = {yarim:.4f} (eşik 0.25)")
print(f"keşif payı pi_kesif = {kesif:.4f} (Schulman örneği: 1 gün / 5 = {eps:.2f})")
sonuclar.append(denetle("pi_yarim = 6/34", abs(yarim - 6 / 34) < 1e-12))

gg_hafta = 2                                                 # gözden geçirme: hafta 2 sonu
kapanan = {k["Kapatır"] for k in kayitlar
           if k["Kapatır"] != "-" and hafta_no(k["tarih"]) <= gg_hafta}   # o güne kadar kapananlar
h1_adim = [k["kimlik"] for k in kayitlar if hafta_no(k["tarih"]) == 1 and k["Sonraki adım"] != "-"]
takip = sum(i in kapanan for i in h1_adim) / len(h1_adim)
acik_h1 = [i for i in h1_adim if i not in kapanan]
print(f"hafta 1'in sonraki adımları: {h1_adim}; kapanan oran F = {takip:.2f}; açık: {acik_h1}")
sonuclar.append(denetle("takip oranı F = 4/5 = 0.80", abs(takip - 0.8) < 1e-12))

print("\n--- Haftalık gözden geçirme taslağı (hafta 2, Markdown) ---")
print("# Hafta 2 gözden geçirme (2026-11-23 / 2026-11-27)")
print("## Deney bulguları")
for k in kayitlar:
    if hafta_no(k["tarih"]) == 2:
        print(f"- {k['kimlik']} [{k['proje']}] {k['Sonuç']}")
print("## İçgörüler\n- (elle yaz)")
print("## Kod ilerlemesi\n- (elle yaz)")
print("## Sonraki adımlar")
for k in kayitlar:
    if k["Sonraki adım"] != "-" and k["kimlik"] not in kapanan:
        print(f"- [ ] {k['Sonraki adım']} ({k['kimlik']})")
print(f"## Ölçütler\n- saat: {toplam:.0f}; pi_yarim = {yarim:.2f}; pi_kesif = {kesif:.2f}; F (hafta 1) = {takip:.2f}")

# ---------------------------------------------------------------- 5
print("\n=== 5. Yön değiştirme ölçütü (P1) ===")
kol = defaultdict(list)
for k in kayitlar:
    for ad, v in k["olcum"]:
        kol[ad].append(v)
for ad in ("temel", "zayif", "guclu"):
    print(f"{ad:<6} {kol[ad]}")
temel = np.array(kol["temel"])
sigma = temel.std(ddof=1)                  # tohum std'si (örneklem, n-1)
print(f"temel ortalama = {temel.mean():.4f}, tohum std sigma = {sigma:.6f}")
sonuclar.append(denetle("sigma = sqrt(0.21) (elle hesap)", abs(sigma - math.sqrt(0.21)) < 1e-12))


def esik(sigma, k1, k2, kappa=2.0):
    """İki kolun ortalama farkı için kaba gürültü eşiği: kappa * sigma * sqrt(1/k1 + 1/k2)."""
    return kappa * sigma * math.sqrt(1 / k1 + 1 / k2)


def yon_karari(delta, e, butce_bitti):
    if abs(delta) > e:
        return "devam: sinyal var, deneyi büyüt"
    if not butce_bitti:
        return "devam: sinyal yok ama bütçe sürüyor; deney ayrıntısını denetle"
    return "yeniden çerçevele ya da yön değiştir"


d1 = np.mean(kol["zayif"]) - temel.mean()
e1 = esik(sigma, len(kol["zayif"]), len(temel))
print(f"hafta 1: zayıf - temel = {d1:.4f}, eşik (k1=1, k2=3) = {e1:.4f} -> {yon_karari(d1, e1, False)}")
d2 = np.mean(kol["guclu"]) - temel.mean()
e2 = esik(sigma, len(kol["guclu"]), len(temel))
print(f"hafta 2: güçlü - temel = {d2:.4f}, eşik (k1=3, k2=3) = {e2:.4f} -> {yon_karari(d2, e2, False)}")
sonuclar.append(denetle("hafta 1 eşiği 1.0583 (elle hesap)", abs(e1 - 1.0583) < 5e-5))
sonuclar.append(denetle("hafta 2 eşiği 0.7483 (elle hesap)", abs(e2 - 0.7483) < 5e-5))
sonuclar.append(denetle("hafta 1 sinyal yok, hafta 2 sinyal var", abs(d1) <= e1 and abs(d2) > e2))
print(f"aynı fark, bütçe bitmiş ve sinyal yok: {yon_karari(0.5, e2, True)}")

# ---------------------------------------------------------------- şekiller
virgul = lambda v, _: f"{v:g}".replace(".", ",")              # eksende ondalık virgül
cler = np.geomspace(0.25, 20, 200)                           # uçlar tam: son değer 20.0
fig, ax = plt.subplots(figsize=(7, 4.2), dpi=120)
for ss, renk in ((0.05, "#c2571a"), (0.1, "#1f5fbf"), (0.2, "#1a7f37")):
    ax.plot(cler, [en_az_bir(ss, int(T // c)) for c in cler], color=renk, lw=2,
            label=f"s = {ss:g}".replace(".", ","))
ax.axhline(0.9, color="gray", ls=":", lw=1)
ax.plot([0.5, 8.0], [p_hafta[0.5], p_hafta[8.0]], "ko")
ax.set_xscale("log")
ax.set_xticks([0.25, 0.5, 1, 2, 4, 8, 16])
ax.xaxis.set_major_formatter(virgul)
ax.yaxis.set_major_formatter(virgul)
ax.set_xlabel("deney döngüsü c (saat, log ölçek)")
ax.set_ylabel("haftada en az bir başarı olasılığı")
ax.set_title("T = 20 saat/hafta: döngü kısaldıkça başarı olasılığı")
ax.grid(alpha=0.3)
ax.legend(loc="upper right", fontsize=9)
fig.tight_layout()
fig.savefig(CIKTI / "0005_hizli_deney.png")
plt.close(fig)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.8), dpi=120)
renkler = {"P1": "#1f5fbf", "P2": "#c2571a", "P3": "#1a7f37"}
adlar = {"P1": "P1 ana proje", "P2": "P2 (bırakıldı)", "P3": "P3 keşif"}
alt = np.zeros(2)
for p in projeler:
    h = np.array([saat[(1, p)], saat[(2, p)]])
    ax1.bar(["hafta 1", "hafta 2"], h, bottom=alt, color=renkler[p], label=adlar[p])
    alt += h
ax1.yaxis.set_major_formatter(virgul)
ax1.set_ylabel("saat")
ax1.set_title("Günlükten zaman dağılımı")
ax1.set_ylim(0, 27)                                          # göstergeye çubuk üstünde yer
ax1.legend(fontsize=8, loc="upper right")
ax2.axhspan(temel.mean() - e2, temel.mean() + e2, color="gray", alpha=0.2, label="temel ± eşik (k1=k2=3)")
ax2.plot([1, 1], [temel.mean(), temel.mean() + e1], "--", color="#c2571a", marker="_", ms=14,
         label="eşik (k1=1, k2=3)")
ax2.axhline(temel.mean(), color="gray", lw=1)
for i, (ad, renk) in enumerate((("temel", "gray"), ("zayif", "#c2571a"), ("guclu", "#1f5fbf"))):
    ax2.plot([i] * len(kol[ad]), kol[ad], "o", color=renk)
ax2.set_xticks([0, 1, 2])
ax2.set_xticklabels(["temel", "zayıf", "güçlü"])
ax2.yaxis.set_major_formatter(virgul)
ax2.set_ylabel("AP50 (alt küme)")
ax2.set_title("P1 kolları ve gürültü eşiği")
ax2.legend(fontsize=8, loc="upper left")
fig.tight_layout()
fig.savefig(CIKTI / "0005_gunluk_ozet.png")
plt.close(fig)
print("\nşekiller: 0005_hizli_deney.png, 0005_gunluk_ozet.png")
print(f"\nSONUÇ: {sum(sonuclar)} / {len(sonuclar)} denetim geçti")
