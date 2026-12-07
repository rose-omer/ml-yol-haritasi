"""Ders 0012 - Teknik yazı ve Distill tarzı anlatım: sayısal denetimler.

1. Yorum emeği modeli: C(N) = E + N*U, iki yazım sürümü, başabaş okur sayısı N*.
2. Ölçüm sunumu: elle örnekteki beş gecikme değerinden ort, s, SE ve rapor satırı.
3. Gerçek ölçüm: n = 512 matris çarpımı, float32 ve float64; tablo + donanım ve sürüm satırı.
4. Gözden geçirme listesi: kötü ve iyi taslakta sekiz denetim.
Çıktı: kod/cikti/0012_yorum_emegi.png, kod/cikti/0012_cumle_uzunlugu.png
"""
import os
# BLAS iş parçacığı sayısını 1'e sabitle: paylaşılan makinede ölçüm daha kararlı olur.
# numpy içe aktarılmadan önce ayarlanmalı.
for _d in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_d, "1")
import platform
import re
import time
from math import sqrt
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CIKTI = Path(__file__).resolve().parent / "cikti"
TOHUM = 12


# ---------------------------------------------------------------- 1. yorum emeği
def yorum_emegi():
    print("=== 1. Yorum emeği: C(N) = E + N*U (dakika) ===")
    E_A, U_A = 240, 30           # A: hızlı yazılmış taslak
    E_B, U_B = 360, 24           # B: şekil + ara adım eklenmiş sürüm
    N_yildiz = (E_B - E_A) / (U_A - U_B)
    print(f"A: E = {E_A}, U = {U_A}   B: E = {E_B}, U = {U_B}")
    print(f"başabaş N* = (E_B - E_A) / (U_A - U_B) = {E_B - E_A} / {U_A - U_B} = {N_yildiz:.1f} okur")
    for N in (10, 20, 500):
        cA, cB = E_A + N * U_A, E_B + N * U_B
        print(f"N = {N:>3}: C_A = {cA:>6}  C_B = {cB:>6}  fark C_A - C_B = {cA - cB:>5}")
    return E_A, U_A, E_B, U_B, N_yildiz


# ---------------------------------------------------------------- 2. ölçüm sunumu
def yuvarla_rapor(x, s):
    """s'yi 1 anlamlı basamağa (ilk basamak 1 ise 2'ye) yuvarla; ortalamayı aynı basamağa."""
    us = int(np.floor(np.log10(s)))           # s'nin ilk anlamlı basamağının konumu
    ilk = int(s / 10 ** us)                   # ilk anlamlı basamak (1-9)
    basamak = -us + (1 if ilk == 1 else 0)    # virgülden sonra kaç basamak
    basamak = max(basamak, 0)
    return f"{x:.{basamak}f} ± {s:.{basamak}f}"


def olcum_sunumu():
    print("\n=== 2. Elle örnek: beş gecikme ölçümü (ms) ===")
    t = np.array([12.4, 12.9, 12.6, 13.1, 12.5])
    n = t.size
    ort = t.mean()
    sap = t - ort
    print("sapmalar:", np.round(sap, 2).tolist())
    print("kareler :", np.round(sap ** 2, 4).tolist(), " toplam =", round(float((sap ** 2).sum()), 4))
    s = t.std(ddof=1)
    se = s / sqrt(n)
    print(f"ort = {ort:.4f}  s (n-1) = {s:.4f}  SE = s/sqrt(5) = {se:.4f}")
    print("rapor satırı:", yuvarla_rapor(ort, s), f"ms (ort ± s, n = {n})")
    # s'nin kendi göreli belirsizliği: delta yöntemi 1/sqrt(2(n-1)); normal veride benzetim
    rng = np.random.default_rng(TOHUM)
    for m in (5, 15):
        s_ben = rng.standard_normal((200_000, m)).std(axis=1, ddof=1)   # sigma = 1
        teori = 1 / sqrt(2 * (m - 1))
        print(f"n = {m:>2}: std(s)/sigma benzetim = {s_ben.std():.4f}  delta yöntemi = {teori:.4f}  "
              f"|fark| < 0.03 -> {abs(s_ben.std() - teori) < 0.03}")


# ---------------------------------------------------------------- 3. gerçek ölçüm
def matmul_olc(dtype, n=512, ic=10, tekrar=15):
    rng = np.random.default_rng(TOHUM)
    a = rng.standard_normal((n, n)).astype(dtype)
    b = rng.standard_normal((n, n)).astype(dtype)
    for _ in range(3):                         # ısınma: ilk çağrıları sayma
        a @ b
    sureler = []
    for _ in range(tekrar):
        t0 = time.perf_counter()
        for _ in range(ic):
            a @ b
        sureler.append((time.perf_counter() - t0) / ic * 1e3)   # ms / çarpım
    return np.array(sureler)


def gercek_olcum():
    print("\n=== 3. Ölçüm: n = 512 kare matris çarpımı (15 tekrar x 10 çağrı, 1 iş parçacığı) ===")
    n = 512
    F = 2 * n ** 3                             # işlem sayısı
    satir = {}
    print("| Tür | ort ± s (ms) | medyan (ms) | en küçük (ms) | verim, en küçükten (GFLOP/s) |")
    print("|---|---|---|---|---|")
    for ad, dt in (("float32", np.float32), ("float64", np.float64)):
        s = matmul_olc(dt, n)
        satir[ad] = s
        print(f"| {ad} | {yuvarla_rapor(s.mean(), s.std(ddof=1))} | {np.median(s):.3f} | "
              f"{s.min():.3f} | {F / (s.min() / 1e3) / 1e9:.1f} |")
    oran_min = satir["float64"].min() / satir["float32"].min()
    oran_med = np.median(satir["float64"]) / np.median(satir["float32"])
    donanim = (f"{platform.machine()}, {os.cpu_count()} mantıksal çekirdek, yalnız CPU, "
               f"BLAS {os.environ['OPENBLAS_NUM_THREADS']} iş parçacığı")
    surum = f"Python {platform.python_version()}, NumPy {np.__version__}"
    print("Donanım:", donanim)
    print("Sürüm:", surum)
    print(f"oran (en küçük) = {oran_min:.2f}   oran (medyan) = {oran_med:.2f}   "
          f"s / ort: float32 = {satir['float32'].std(ddof=1) / satir['float32'].mean():.2f}, "
          f"float64 = {satir['float64'].std(ddof=1) / satir['float64'].mean():.2f}")
    return oran_min, donanim, surum


# ---------------------------------------------------------------- 4. gözden geçirme
BELIRSIZ_TAM = {"çok", "iyi", "kötü", "bazı", "bazen", "biraz", "epey", "makul"}
BELIRSIZ_KOK = ("oldukça", "genellikle", "önemli", "neredeyse", "kabaca", "verimli")
IDDIA = ("daha hızlı", "daha yavaş", "daha iyi", "daha verimli", "kat hızlı",
         "kat yavaş", "kazanç", "kazancı", "üstün", "en iyi", "her zaman")
KANIT = re.compile(r"(Tablo|Şekil) \d|\[\d+\]")
SABLON = ("Sorun", "Sezgi", "Matematik", "Kod", "Ölçüm", "Sınırlar", "Kaynaklar")
KUNYE = ("Donanım:", "Sürüm:", "Simgeler:")   # künye satırları cümle denetimine girmez
YASAK_GOSTERIM = {r"\log": r"\ln (asama-3/NOTES.md)"}
ESIK_KELIME = 20


def cumleler(metin):
    out = []
    for satir in metin.splitlines():
        satir = satir.strip()
        if not satir or satir.startswith("#") or satir.startswith(KUNYE):
            continue
        out += [c for c in re.split(r"(?<=[.!?])\s+", satir) if c]
    return out


def simgeler(formul):
    f = re.sub(r"\\[A-Za-z]+", " ", formul)       # \log, \frac gibi komutları at
    return set(re.findall(r"(?<![A-Za-z])[A-Za-z](?![A-Za-z])", f))


def denetle(metin):
    b = {k: [] for k in ("uzun cümle", "belirsiz kelime", "kanıtsız iddia", "tanımsız kısaltma",
                         "tanımsız simge", "gösterim", "eksik şablon başlığı", "eksik künye satırı")}
    cs = cumleler(metin)
    for c in cs:
        kel = c.split()
        if len(kel) > ESIK_KELIME:
            b["uzun cümle"].append(f"{len(kel)} kelime: {c[:40]}...")
        for w in kel:
            w = re.sub(r"[^\wçğıöşüÇĞİÖŞÜ]", "", w).lower()
            if w in BELIRSIZ_TAM or w.startswith(BELIRSIZ_KOK):
                b["belirsiz kelime"].append(w)
        dusuk = c.lower()
        if any(i in dusuk for i in IDDIA) and not KANIT.search(c):
            b["kanıtsız iddia"].append(c[:50])
    # kısaltma: ilk geçişinden hemen sonra "(" ile açılım gelmeli
    govde = "\n".join(s for s in metin.splitlines() if not s.strip().startswith(KUNYE))
    for k in dict.fromkeys(re.findall(r"\b[A-Z][A-Z0-9]{1,}\b", govde)):
        m = re.search(r"\b%s\b" % k, govde)
        if not govde[m.end():].startswith(" ("):
            b["tanımsız kısaltma"].append(k)
    # simge: formülde geçen her harf "Simgeler:" satırında tanımlı olmalı
    formuller = re.findall(r"\$([^$]+)\$", metin)
    kullanilan = set().union(*[simgeler(f) for f in formuller]) if formuller else set()
    tanim = set()
    for satir in metin.splitlines():
        if satir.strip().startswith("Simgeler:"):
            tanim |= set(re.findall(r"(?:^|;)\s*(?:Simgeler:\s*)?([A-Za-z])\s*=", satir.strip()))
    b["tanımsız simge"] = sorted(kullanilan - tanim)
    for f in formuller:
        for yasak, dogru in YASAK_GOSTERIM.items():
            if yasak in f:
                b["gösterim"].append(f"{yasak} -> {dogru}")
    basliklar = re.findall(r"^##\s+(.+)$", metin, flags=re.M)
    b["eksik şablon başlığı"] = [s for s in SABLON if s not in basliklar]
    b["eksik künye satırı"] = [k for k in KUNYE[:2] if not re.search(r"^" + k, metin, flags=re.M)]
    return cs, b


KOTU = r"""# Matris çarpımında float32 hızı
Bu yazıda matris çarpımının hızını inceliyoruz ve float32 kullanmanın genellikle oldukça önemli bir hız kazancı sağladığını, bunun da özellikle büyük modellerde eğitimi ve çıkarımı çok daha verimli hâle getirdiğini gösteriyoruz.
float32 her zaman float64'ten daha hızlıdır.
GEMM işlemi BLAS kütüphanesinde yapılır.
Süre $T = \log(F) / v$ ile kabaca tahmin edilir.
Sonuçlar iyi çıktı.
"""

IYI = r"""# float32 matris çarpımı float64'ten kaç kat hızlı?
## Sorun
Kare matris çarpımında float32 ile float64 arasındaki süre farkını ölçüyoruz.
## Sezgi
float32 bir sayıyı 4 baytta, float64 ise 8 baytta tutar.
Aynı bellek bant genişliğiyle iki kat sayı taşınır.
## Matematik
Çarpımın kayan nokta işlem sayısı $F = 2 n^3$ olur.
Ölçülen verim $v = F / t$ olur.
Simgeler: n = matris kenarı; F = işlem sayısı; t = süre (s); v = verim (işlem/s).
## Kod
NumPy çarpımı BLAS (Basic Linear Algebra Subprograms) kütüphanesine yaptırır.
Ölçüm betiği depoda: kod/0012_gozden_gecirme.py.
## Ölçüm
n = 512 için float32, float64'ten {oran} kat hızlı çıktı (Tablo 1).
Donanım: {donanim}
Sürüm: {surum}
## Sınırlar
Ölçüm tek makinede ve tek matris boyutunda yapıldı.
Oran başka işlemcide ve başka boyutta değişir.
## Kaynaklar
NumPy belgesi: numpy.matmul.
"""


def gozden_gecir(oran, donanim, surum):
    print("\n=== 4. Gözden geçirme listesi (eşik: cümle > %d kelime) ===" % ESIK_KELIME)
    iyi = IYI.replace("{oran}", f"{oran:.1f}".replace(".", ","))
    iyi = iyi.replace("{donanim}", donanim).replace("{surum}", surum)
    sonuc = {}
    for ad, metin in (("kötü taslak", KOTU), ("iyi taslak", iyi)):
        cs, b = denetle(metin)
        uz = [len(c.split()) for c in cs]
        sonuc[ad] = (uz, b)
        print(f"-- {ad}: {len(cs)} cümle, kelime sayıları {uz}, ortalama {np.mean(uz):.2f}")
        for k, v in b.items():
            print(f"   {k:<22}: {len(v)}  {v if v else ''}")
    kotu_b, iyi_b = sonuc["kötü taslak"][1], sonuc["iyi taslak"][1]
    print("denetim: kötü taslakta her kategoride >= 1 bulgu ->", all(len(v) >= 1 for v in kotu_b.values()))
    print("denetim: iyi taslakta toplam bulgu = 0 ->", sum(len(v) for v in iyi_b.values()) == 0)
    return sonuc


# ---------------------------------------------------------------- şekiller
def ciz(E_A, U_A, E_B, U_B, N_yildiz, sonuc):
    CIKTI.mkdir(exist_ok=True)
    N = np.arange(0, 61)
    fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=150)
    ax.plot(N, E_A + N * U_A, color="#c2571a", lw=2, label=f"A: E = {E_A}, U = {U_A}")
    ax.plot(N, E_B + N * U_B, color="#1f5fbf", lw=2, label=f"B: E = {E_B}, U = {U_B}")
    ax.axvline(N_yildiz, color="0.4", ls="--", lw=1)
    ax.annotate(f"N* = {N_yildiz:.0f}", (N_yildiz, E_A + N_yildiz * U_A), xytext=(N_yildiz + 3, 700),
                arrowprops=dict(arrowstyle="->", color="0.3"))
    ax.set_xlabel("okur sayısı N")
    ax.set_ylabel("toplam emek C(N) (dakika)")
    ax.set_title("Yorum emeği: yazar bir kez, okur N kez öder")
    ax.legend(frameon=False)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(CIKTI / "0012_yorum_emegi.png")
    plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.2), dpi=150, sharey=True)
    for ax, (ad, (uz, _)), renk in zip(axs, sonuc.items(), ("#c2571a", "#1f5fbf")):
        ax.bar(range(1, len(uz) + 1), uz, color=renk)
        ax.axhline(ESIK_KELIME, color="0.3", ls="--", lw=1)
        ax.set_title(f"{ad} ({len(uz)} cümle)")
        ax.set_xlabel("cümle sırası")
        ax.set_xticks(range(1, len(uz) + 1))
    axs[0].set_ylabel("kelime sayısı")
    axs[0].text(0.98, ESIK_KELIME + 1, f"eşik {ESIK_KELIME}", fontsize=8, color="0.3", ha="right",
                 transform=axs[0].get_yaxis_transform())
    fig.tight_layout()
    fig.savefig(CIKTI / "0012_cumle_uzunlugu.png")
    plt.close(fig)
    print("\nkaydedildi: kod/cikti/0012_yorum_emegi.png, kod/cikti/0012_cumle_uzunlugu.png")


if __name__ == "__main__":
    ya = yorum_emegi()
    olcum_sunumu()
    oran, donanim, surum = gercek_olcum()
    sonuc = gozden_gecir(oran, donanim, surum)
    ciz(*ya, sonuc)
