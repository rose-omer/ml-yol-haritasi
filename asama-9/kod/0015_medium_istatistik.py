"""Ders 0015: Medium istatistiklerinden haftalık okunma oranı ve kaydetme grafiği.

Bölümler:
1. Elle örnek: üç günlük küçük tablo (ağırlıklı oran, standart hata, güven aralığı)
2. Örnek CSV üretimi (ÖRNEK VERİ: gerçek Medium sayısı değil; kod üretir)
3. CSV okuma ve elle giriş denetimi
4. Yayın düzeni ve dizi planı denetimi
5. Haftalık okunma oranı, kaydetme oranı ve güven aralığı
6. Ölçülebilir hedef: 3 ayda okunma oranı
7. Yazı bazında tablo ve çift dil karşılaştırması
8. Şekiller
Yalnız CPU; tohum sabit; birkaç saniyede biter.
"""
import importlib
import math
import os
import random
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # ekran yok; PNG'ye çiz
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")   # Windows konsolunda Türkçe harfler
CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
TOHUM = 0
Z = 1.96                                   # yüzde 95 için normal dağılım çeyreği


def tohum_sabitle(tohum):
    """Aşama 3, Ders 0030'daki fonksiyonun kısaltılmış sürümü (deterministik CUDA dalı yok)."""
    os.environ["PYTHONHASHSEED"] = str(tohum)
    random.seed(tohum)
    np.random.seed(tohum)
    try:
        torch = importlib.import_module("torch")
    except ImportError:
        return None                        # bu ortamda torch yok: burada biter
    torch.manual_seed(tohum)
    torch.cuda.manual_seed_all(tohum)
    return torch


def denetle(ad, kosul):
    print(f"  [{'GEÇTİ' if kosul else 'KALDI'}] {ad}")
    return bool(kosul)


def oran_ve_aralik(okunma, goruntulenme):
    """Toplam okunma / toplam görüntülenme, standart hata ve yüzde 95 Wald aralığı."""
    p = okunma / goruntulenme
    se = math.sqrt(p * (1 - p) / goruntulenme)
    return p, se, p - Z * se, p + Z * se


def gereken_goruntulenme(p, h):
    """Yarı genişliği en çok h olan aralık için n >= z^2 p (1-p) / h^2."""
    return math.ceil(Z**2 * p * (1 - p) / h**2)


tohum_sabitle(TOHUM)
rng = np.random.default_rng(TOHUM)
sonuclar = []

# ---------------------------------------------------------------- 1
print("=== 1. Elle örnek: bir yazının üç günü ===")
v = np.array([120, 80, 40])                # görüntülenme
r = np.array([54, 28, 10])                 # okunma
k = 6                                      # üç günde toplam kaydetme
gunluk = r / v
print("günlük oranlar:", gunluk)
ort_gunluk = gunluk.mean()
p, se, alt, ust = oran_ve_aralik(r.sum(), v.sum())
agirlik = v / v.sum()
print(f"günlük oranların düz ortalaması = {ort_gunluk:.4f}")
print(f"toplam oran = {r.sum()}/{v.sum()} = {p:.4f}")
print(f"ağırlıklar = {np.round(agirlik, 4)}; ağırlıklı ortalama = {(agirlik * gunluk).sum():.4f}")
print(f"SE = {se:.6f}; yüzde 95 aralık = [{alt:.4f}, {ust:.4f}]")
print(f"kaydetme / 100 okunma = {100 * k / r.sum():.2f}")
n_gerek = gereken_goruntulenme(0.40, 0.03)
print(f"p=0.40, h=0.03 için gereken görüntülenme = {n_gerek}")
sonuclar.append(denetle("toplam oran 92/240 = 0.3833", abs(p - 92 / 240) < 1e-12))
sonuclar.append(denetle("ağırlıklı ortalama = toplam oran", abs((agirlik * gunluk).sum() - p) < 1e-12))
sonuclar.append(denetle("düz ortalama 0.35 toplam orandan farklı", abs(ort_gunluk - 0.35) < 1e-12 and abs(ort_gunluk - p) > 0.03))
sonuclar.append(denetle("SE 0.031384 (elle hesap, 1e-6)", abs(se - 0.031384) < 1e-6))
sonuclar.append(denetle("aralık [0.3218, 0.4448] (elle hesap, 1e-4)", abs(alt - 0.3218) < 1e-4 and abs(ust - 0.4448) < 1e-4))
sonuclar.append(denetle("gereken görüntülenme 1025", n_gerek == 1025))

# ---------------------------------------------------------------- 2
print("\n=== 2. Örnek CSV üretimi (ÖRNEK VERİ, gerçek değil) ===")
BASLANGIC = pd.Timestamp("2026-01-04")     # Pazar (README haftalık düzeni); örnek tarih
GUN = 84                                   # 12 hafta
yazilar = []                               # (kimlik, dil, yayın günü, çekim A, okunma olasılığı)
for i in range(12):                        # haftada bir Türkçe yazı, Pazar
    A = rng.uniform(40, 90)                # yazının ilk gün çekimi (görüntülenme ölçeği)
    p_oku = 0.33 + 0.01 * i + rng.normal(0, 0.015)   # yazdıkça okunma oranı artıyor (varsayım)
    yazilar.append((f"T{i + 1:02d}", "tr", 7 * i, A, p_oku))
yazilar[2] = ("T03", "tr", 14, 160.0, yazilar[2][4])  # bir yazı arama teriminde tutar (varsayım)


def gunluk_satirlar(kimlik, dil, yayin, A, p_oku):
    satirlar = []
    for gun in range(yayin, GUN):
        yas = gun - yayin
        lam = A * (math.exp(-yas / 3) + 0.08)   # ilk günler akış, sonra arama kuyruğu
        g = int(rng.poisson(lam))
        o = int(rng.binomial(g, p_oku))
        kay = int(rng.binomial(o, 0.06))
        yor = int(rng.binomial(o, 0.01))
        tarih = (BASLANGIC + pd.Timedelta(days=gun)).date().isoformat()
        satirlar.append((tarih, kimlik, dil, g, o, kay, yor))
    return satirlar


satir = []
for y in yazilar:
    satir += gunluk_satirlar(*y)
tr = pd.DataFrame(satir, columns=["tarih", "yazi", "dil", "goruntulenme", "okunma", "kaydetme", "yorum"])
# çift dil kuralı: 8. haftanın sonunda en çok okunan Türkçe yazı İngilizceye çevrilir
ilk8 = tr[tr["tarih"] < (BASLANGIC + pd.Timedelta(days=56)).date().isoformat()]
en_cok = ilk8.groupby("yazi")["okunma"].sum().idxmax()
print(f"ilk 8 haftada en çok okunan Türkçe yazı: {en_cok}")
satir += gunluk_satirlar(f"E-{en_cok}", "en", 56, 260.0, 0.30)   # daha büyük ama daha seçici kitle (varsayım)
ham = pd.DataFrame(satir, columns=tr.columns).sort_values(["tarih", "yazi"])
csv_yolu = CIKTI / "0015_medium_ornek.csv"
ham.to_csv(csv_yolu, index=False)
print(f"yazıldı: {csv_yolu.name}, {len(ham)} satır")

# ---------------------------------------------------------------- 3
print("\n=== 3. CSV okuma ve elle giriş denetimi ===")
df = pd.read_csv(csv_yolu, parse_dates=["tarih"])
print(df.head(3).to_string(index=False))
SAYI = ["goruntulenme", "okunma", "kaydetme", "yorum"]


def giris_hatalari(d):
    """Elle girilen tabloda mantık hatalarını sayar."""
    return {
        "eksik değer": int(d[SAYI].isna().sum().sum()),
        "negatif": int((d[SAYI] < 0).sum().sum()),
        "okunma > görüntülenme": int((d["okunma"] > d["goruntulenme"]).sum()),
        "kaydetme > okunma": int((d["kaydetme"] > d["okunma"]).sum()),
        "yinelenen (tarih, yazı)": int(d.duplicated(["tarih", "yazi"]).sum()),
    }


hata = giris_hatalari(df)
print("örnek CSV:", hata)
sonuclar.append(denetle("örnek CSV'de giriş hatası 0", sum(hata.values()) == 0))
bozuk = pd.concat([df.head(2), df.head(1)], ignore_index=True)
bozuk.loc[1, "okunma"] = bozuk.loc[1, "goruntulenme"] + 5   # sütun kayması gibi bir yazım hatası
hata_b = giris_hatalari(bozuk)
print("bozuk tablo:", hata_b)
sonuclar.append(denetle("bozuk tabloda 1 kayma + 1 yineleme yakalandı",
                        hata_b["okunma > görüntülenme"] == 1 and hata_b["yinelenen (tarih, yazı)"] == 1))

# ---------------------------------------------------------------- 4
print("\n=== 4. Yayın düzeni ve dizi planı ===")
yayin = df.groupby("yazi")["tarih"].min().sort_values()
tr_yayin = yayin[[y.startswith("T") for y in yayin.index]]
araliklar = tr_yayin.diff().dropna().dt.days.to_numpy()
print("Türkçe yayın aralıkları (gün):", araliklar.tolist())
sonuclar.append(denetle("haftada bir yazı: bütün aralıklar 7 gün", (araliklar == 7).all()))
sonuclar.append(denetle("yayın günü hep aynı (Pazar)", set(tr_yayin.dt.day_of_week) == {6}))
plan = [{"no": i, "soru": f"Soru {i}?", "ozet": i % 10 == 0} for i in range(1, 13)]
plan[9]["soru"] = "Dizinin ilk 9 yazısı nasıl bağlanır?"      # 10. yazı özet yazısıdır
for i, y in enumerate(plan):                                   # dizi içi bağlantılar
    y["onceki"] = plan[i - 1]["no"] if i > 0 else None
    y["sonraki"] = plan[i + 1]["no"] if i + 1 < len(plan) else None


def plan_denetle(plan):
    """Üç dizi kuralı: tek soru, iki yönlü bağlantı, özet yalnız 10. sırada."""
    tek_soru = all(y["soru"].count("?") == 1 for y in plan)
    baglanti = all(plan[i]["sonraki"] == plan[i + 1]["no"] and plan[i + 1]["onceki"] == plan[i]["no"]
                   for i in range(len(plan) - 1))
    ozet_yerleri = [y["no"] for y in plan if y["ozet"]]
    return tek_soru, baglanti, ozet_yerleri


tek_soru, baglanti, ozet_yerleri = plan_denetle(plan)
print(f"özet yazısı sırası: {ozet_yerleri}")
sonuclar.append(denetle("her yazıda tek soru, bağlantılar iki yönlü, 10. yazı özet",
                        tek_soru and baglanti and ozet_yerleri == [10]))
bozuk_plan = [dict(y) for y in plan]
bozuk_plan[4]["sonraki"] = None                                # 5 → 6 bağlantısı koptu
bozuk_plan[6]["soru"] = "Neden yavaş? Nasıl hızlanır?"         # iki soru
bozuk_plan[9]["ozet"], bozuk_plan[8]["ozet"] = False, True     # özet 9. sıraya kaydı
tek_soru_b, baglanti_b, ozet_b = plan_denetle(bozuk_plan)
print(f"bozuk plan: tek soru {tek_soru_b}, bağlantı {baglanti_b}, özet sırası {ozet_b}")
sonuclar.append(denetle("bozuk planda üç hata yakalandı",
                        not tek_soru_b and not baglanti_b and ozet_b != [10]))

# ---------------------------------------------------------------- 5
print("\n=== 5. Haftalık okunma oranı ve kaydetme ===")
d_tr = df[df["dil"] == "tr"].copy()
d_tr["hafta"] = (d_tr["tarih"] - BASLANGIC).dt.days // 7 + 1
h = d_tr.groupby("hafta")[SAYI].sum()
h["oran"] = h["okunma"] / h["goruntulenme"]
h["se"] = np.sqrt(h["oran"] * (1 - h["oran"]) / h["goruntulenme"])
h["alt"] = h["oran"] - Z * h["se"]
h["ust"] = h["oran"] + Z * h["se"]
h["kay100"] = 100 * h["kaydetme"] / h["okunma"]
d_tr["gunluk_oran"] = d_tr["okunma"] / d_tr["goruntulenme"].where(d_tr["goruntulenme"] > 0)
h["duz_ort"] = d_tr.groupby("hafta")["gunluk_oran"].mean()
pd.set_option("display.width", 120)
print(h[["goruntulenme", "okunma", "kaydetme", "yorum", "oran", "alt", "ust", "kay100", "duz_ort"]]
      .round(4).to_string())
h1 = d_tr[d_tr["hafta"] == 1]
sonuclar.append(denetle("hafta 1 oranı = toplam okunma / toplam görüntülenme",
                        abs(h.loc[1, "oran"] - h1["okunma"].sum() / h1["goruntulenme"].sum()) < 1e-12))
sonuclar.append(denetle("12 hafta, her hafta görüntülenme > 0", len(h) == 12 and (h["goruntulenme"] > 0).all()))
fark = (h["duz_ort"] - h["oran"]).abs().max()
print(f"düz ortalama ile toplam oran arasındaki en büyük fark = {fark:.4f}")

# ---------------------------------------------------------------- 6
print("\n=== 6. Ölçülebilir hedef: 12 haftada okunma oranı ===")
bas = h.loc[1:4, ["okunma", "goruntulenme"]].sum()
son = h.loc[9:12, ["okunma", "goruntulenme"]].sum()
p0, se0, _, _ = oran_ve_aralik(bas["okunma"], bas["goruntulenme"])
p1, se1, _, _ = oran_ve_aralik(son["okunma"], son["goruntulenme"])
hedef = p0 + 0.05                          # hedef: ilk 4 haftaya göre +5 puan
fark_se = math.sqrt(se0**2 + se1**2)
fark_alt, fark_ust = (p1 - p0) - Z * fark_se, (p1 - p0) + Z * fark_se
print(f"hafta 1-4: {int(bas['okunma'])}/{int(bas['goruntulenme'])} = {p0:.4f}")
print(f"hafta 9-12: {int(son['okunma'])}/{int(son['goruntulenme'])} = {p1:.4f}")
print(f"hedef = {hedef:.4f}; fark = {p1 - p0:.4f}; farkın yüzde 95 aralığı = [{fark_alt:.4f}, {fark_ust:.4f}]")
print(f"hedefe ulaşıldı mı: {'evet' if p1 >= hedef else 'hayır'}; "
      f"iyileşme gürültüden ayrılıyor mu: {'evet' if fark_alt > 0 else 'hayır'}")
n_hafta = gereken_goruntulenme(p0, 0.02)
print(f"haftalık oranı ±0.02 ile ölçmek için gereken görüntülenme = {n_hafta}; "
      f"haftalık ortanca görüntülenme = {h['goruntulenme'].median():.0f}")
sonuclar.append(denetle("farkın SE'si = sqrt(se0^2 + se1^2)", abs(fark_se - math.hypot(se0, se1)) < 1e-15))

# ---------------------------------------------------------------- 7
print("\n=== 7. Yazı bazında tablo ve çift dil ===")
y = df.groupby(["yazi", "dil"])[SAYI].sum().reset_index()
y["oran"] = y["okunma"] / y["goruntulenme"]
y["kay100"] = 100 * y["kaydetme"] / y["okunma"]
print(y.sort_values("okunma", ascending=False).head(5).round(4).to_string(index=False))
asil = y[y["yazi"] == en_cok].iloc[0]
cev = y[y["yazi"] == f"E-{en_cok}"].iloc[0]
asil_son = df[(df["yazi"] == en_cok) & (df["tarih"] >= BASLANGIC + pd.Timedelta(days=56))][SAYI].sum()
print(f"aynı 28 gün: {en_cok} (tr) görüntülenme {int(asil_son['goruntulenme'])}, "
      f"okunma oranı {asil_son['okunma'] / asil_son['goruntulenme']:.4f}; "
      f"E-{en_cok} (en) görüntülenme {int(cev['goruntulenme'])}, okunma oranı {cev['oran']:.4f}")
sonuclar.append(denetle("çevrilen yazı ilk 8 haftanın en çok okunanı", en_cok == "T03"))

# ---------------------------------------------------------------- 8
print("\n=== 8. Şekiller ===")
virgul = FuncFormatter(lambda x, _: f"{x:g}".replace(".", ","))
fig, (a1, a2) = plt.subplots(2, 1, figsize=(8, 6.4), sharex=True, dpi=175)   # 8 inç × 175 dpi = 1400 piksel
a1.fill_between(h.index, h["alt"], h["ust"], color="#1f5fbf", alpha=0.18, label="yüzde 95 aralık")
a1.plot(h.index, h["oran"], "o-", color="#1f5fbf", label="toplam okunma / toplam görüntülenme")
a1.plot(h.index, h["duz_ort"], "x--", color="#c2571a", lw=1, label="günlük oranların düz ortalaması")
a1.axhline(p0, color="gray", lw=1, ls=":", label="başlangıç (hafta 1-4)")
a1.axhline(hedef, color="#1a7f37", lw=1.2, ls="--", label="hedef (+0,05)")
a1.set_ylabel("okunma oranı")
a1.yaxis.set_major_formatter(virgul)
a1.legend(fontsize=7.5, loc="lower right")
a1.set_title("Örnek veri: Türkçe yazıların haftalık okunma oranı")
a2.bar(h.index, h["kay100"], color="#1a7f37", alpha=0.8)
a2.set_ylabel("kaydetme / 100 okunma")
a2.set_xlabel("hafta")
a2.set_xticks(h.index)
a2.yaxis.set_major_formatter(virgul)
fig.tight_layout()
fig.savefig(CIKTI / "0015_haftalik_oran.png")
plt.close(fig)

ys = y.sort_values("yazi")
fig, ax = plt.subplots(figsize=(8, 3.6), dpi=175)
renk = ["#c2571a" if d == "en" else "#1f5fbf" for d in ys["dil"]]
ax.bar(ys["yazi"], ys["oran"], color=renk)
for xi, (o, g) in enumerate(zip(ys["oran"], ys["goruntulenme"])):
    ax.text(xi, o + 0.01, f"{g}", ha="center", fontsize=7)
ax.set_ylim(0, ys["oran"].max() * 1.12)
ax.set_ylabel("okunma oranı (yazı ömrü)")
ax.yaxis.set_major_formatter(virgul)
ax.set_title("Örnek veri: yazı bazında okunma oranı (sayı: toplam görüntülenme; turuncu: İngilizce)")
ax.title.set_fontsize(9)
plt.setp(ax.get_xticklabels(), rotation=45, fontsize=8)
fig.tight_layout()
fig.savefig(CIKTI / "0015_yazi_oranlari.png")
plt.close(fig)
print("şekiller: 0015_haftalik_oran.png, 0015_yazi_oranlari.png")

print(f"\nSONUÇ: {sum(sonuclar)} / {len(sonuclar)} denetim geçti")
