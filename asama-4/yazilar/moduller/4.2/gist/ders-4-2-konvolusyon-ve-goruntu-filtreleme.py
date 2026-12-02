"""Ders 0005 — Konvolüsyon ve görüntü filtreleme.

Bölümler:
  1. Elle örnek: 4x4 görüntü, 3x3 çekirdek; korelasyon ve konvolüsyon; dürtü yanıtı; üç sınır modu
  2. Doğrusallık ve kaydırmaya değişmezlik (sayısal denetim)
  3. NumPy ile 2B konvolüsyon: döngülü ve vektörleştirilmiş; cv2.filter2D ile karşılaştırma
  4. Sınır işleme: sıfır, yansıtma, tekrar; kenardaki fark
  5. Kutu filtresi ve integral görüntü: cv2.integral ve cv2.blur ile karşılaştırma; süre
  6. Gauss çekirdeği: getGaussianKernel formülü, ksize=(0,0) kuralı, 6 sigma kuralı
  7. Ayrılabilir çekirdek: SVD rütbesi, işlem sayısı k^2 -> 2k, süre; cv2.GaussianBlur ile karşılaştırma
  8. İki Gauss'un konvolüsyonu: sigma^2 toplamı
  9. Gürültü modelleri ve filtreler: Gauss ve tuz-biber; kutu, Gauss, medyan, bilateral; PSNR
 10. Kenar korunumu: gürültülü basamakta kenar genişliği ve düz bölge gürültüsü
 11. Bilateral filtre: SZ (3.34)-(3.37) NumPy ile; cv2.bilateralFilter ile karşılaştırma
 12. Morfoloji: SZ (3.42) sayım yoluyla aşındırma/genişletme; elle örnek; cv2 ile karşılaştırma
 13. Sabit kamerada arka plan çıkarma (vtest.avi) ve maskenin morfolojiyle temizlenmesi
 14. Sabit filtre ve evrişim katmanı: torch conv2d de çapraz korelasyondur
Kamera yok: OpenCV örnek görüntüleri kullanılır (asama-4/veri/opencv/). Yalnız CPU. Tohum sabit.
"""
import math
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")                      # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np
import torch

KOK = Path(__file__).resolve().parent
VERI = KOK.parent / "veri" / "opencv"
CIKTI = KOK / "cikti"
CIKTI.mkdir(exist_ok=True)
np.set_printoptions(precision=4, suppress=True)
rng = np.random.default_rng(0)
cv2.setRNGSeed(0)
cv2.setNumThreads(1)                       # süre ölçümü tek iş parçacığında: karşılaştırma adil olsun
torch.manual_seed(0)


def oku(ad, bayrak=cv2.IMREAD_GRAYSCALE):
    """Örnek görüntüyü oku; yoksa indirme adresini yazdır."""
    yol = VERI / ad
    if not yol.exists():
        raise SystemExit(f"{yol} yok. İndir: https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/{ad}")
    return cv2.imread(str(yol), bayrak)


def baslik(s):
    print(f"\n=== {s} ===")


def sure(fn, tekrar=20, isinma=2):
    """Isınma + tekrar; medyan ve p95 (ms)."""
    for _ in range(isinma):
        fn()
    t = []
    for _ in range(tekrar):
        t0 = time.perf_counter()
        fn()
        t.append((time.perf_counter() - t0) * 1e3)
    return float(np.median(t)), float(np.percentile(t, 95))


# np.pad modu <-> OpenCV sınır sabiti
PAD = {"sifir": "constant", "yansit101": "reflect", "yansit": "symmetric", "tekrar": "edge", "sar": "wrap"}
CV_SINIR = {"sifir": cv2.BORDER_CONSTANT, "yansit101": cv2.BORDER_REFLECT_101,
            "yansit": cv2.BORDER_REFLECT, "tekrar": cv2.BORDER_REPLICATE}


def genislet(f, ry, rx, sinir):
    """Görüntüyü üstten/alttan ry, soldan/sağdan rx piksel genişlet."""
    return np.pad(f, ((ry, ry), (rx, rx)), mode=PAD[sinir])


def konv_dongulu(f, h, sinir="yansit101"):
    """SZ (3.14): g(i,j) = sum_{k,l} f(i-k, j-l) h(k,l). Dört iç içe döngü; yalnız öğretim için."""
    H, W = f.shape
    kh, kw = h.shape
    ry, rx = kh // 2, kw // 2
    fp = genislet(f.astype(np.float64), ry, rx, sinir)
    g = np.zeros((H, W))
    for i in range(H):
        for j in range(W):
            s = 0.0
            for k in range(-ry, ry + 1):
                for l in range(-rx, rx + 1):
                    # f(i-k, j-l): genişletilmiş dizide indis (i-k+ry, j-l+rx)
                    s += fp[i - k + ry, j - l + rx] * h[k + ry, l + rx]
            g[i, j] = s
    return g


def kor_vektor(f, h, sinir="yansit101"):
    """SZ (3.12): g(i,j) = sum_{k,l} f(i+k, j+l) h(k,l). Piksel döngüsü yok: k*l kaydırılmış dilim toplanır."""
    H, W = f.shape
    kh, kw = h.shape
    ry, rx = kh // 2, kw // 2
    fp = genislet(f.astype(np.float64), ry, rx, sinir)
    g = np.zeros((H, W))
    for u in range(kh):                    # u = k + ry
        for v in range(kw):                # v = l + rx
            if h[u, v] != 0:
                g += h[u, v] * fp[u:u + H, v:v + W]
    return g


def konv_vektor(f, h, sinir="yansit101"):
    """Konvolüsyon = çevrilmiş çekirdekle korelasyon."""
    return kor_vektor(f, h[::-1, ::-1], sinir)


def ayrik_konv(f, v, hy, sinir="yansit101"):
    """Ayrılabilir: önce yatay 1B (hy), sonra dikey 1B (v). K = v hy^T (SZ 3.20). Simetrik çekirdek varsayılır."""
    H, W = f.shape
    r = len(hy) // 2
    fp = genislet(f.astype(np.float64), r, r, sinir)
    ara = np.zeros((H + 2 * r, W))
    for l in range(len(hy)):               # yatay geçiş: k çarpma
        ara += hy[l] * fp[:, l:l + W]
    g = np.zeros((H, W))
    for k in range(len(v)):                # dikey geçiş: k çarpma
        g += v[k] * ara[k:k + H, :]
    return g


def gauss_1b(sigma, k):
    """Örneklenmiş, toplamı 1 olan 1B Gauss: G_i = a exp(-(i-(k-1)/2)^2 / (2 sigma^2))."""
    x = np.arange(k) - (k - 1) / 2
    g = np.exp(-x ** 2 / (2 * sigma ** 2))
    return g / g.sum()


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return 10 * math.log10(255 ** 2 / mse)


# ================================================================ 1. Elle örnek
baslik("1. Elle örnek: 4x4 görüntü, 3x3 köşegen çekirdek")
f = np.array([[1, 2, 0, 1],
              [3, 1, 2, 0],
              [0, 2, 1, 3],
              [1, 0, 2, 1]], dtype=np.float64)
h = np.array([[1, 0, 0],
              [0, 2, 0],
              [0, 0, 3]], dtype=np.float64)      # h(-1,-1)=1, h(0,0)=2, h(1,1)=3
print("f =\n", f)
print("h =\n", h)
print("çevrilmiş h =\n", h[::-1, ::-1])
kor = kor_vektor(f, h, "sifir")
kon = konv_vektor(f, h, "sifir")
print("korelasyon (sıfır dolgu) =\n", kor)
print("konvolüsyon (sıfır dolgu) =\n", kon)
print("(1,2) pikselinde: korelasyon", kor[1, 2], ", konvolüsyon", kon[1, 2])
ocv_kor = cv2.filter2D(f, -1, h, borderType=cv2.BORDER_CONSTANT)
ocv_kon = cv2.filter2D(f, -1, h[::-1, ::-1].copy(), borderType=cv2.BORDER_CONSTANT)
print("cv2.filter2D(h) - korelasyon: en büyük fark", np.abs(ocv_kor - kor).max())
print("cv2.filter2D(çevrilmiş h) - konvolüsyon: en büyük fark", np.abs(ocv_kon - kon).max())
print("cv2.filter2D(h) - konvolüsyon: en büyük fark", np.abs(ocv_kor - kon).max(), "(filter2D konvolüsyon yapmaz)")
d = np.zeros((5, 5)); d[2, 2] = 1.0              # dürtü (impulse)
print("dürtünün korelasyonu (orta 3x3):\n", kor_vektor(d, h, "sifir")[1:4, 1:4])
print("dürtünün konvolüsyonu (orta 3x3):\n", konv_vektor(d, h, "sifir")[1:4, 1:4])
print("(0,1) pikselinde korelasyon, sınır moduna göre:")
for s in ["sifir", "yansit101", "tekrar"]:
    fp = genislet(f, 1, 1, s)
    print(f"  {s:10s} f(-1,0)={fp[0, 1]:.0f}  g(0,1)={kor_vektor(f, h, s)[0, 1]:.0f}"
          f"  cv2={cv2.filter2D(f, -1, h, borderType=CV_SINIR[s])[0, 1]:.0f}")

# ================================================================ 2. Doğrusallık, kaydırma
baslik("2. Doğrusallık ve kaydırmaya değişmezlik")
f0 = rng.random((64, 64)); f1 = rng.random((64, 64)); a, b = 2.5, -1.3
hk = rng.standard_normal((5, 5))
sol = konv_vektor(a * f0 + b * f1, hk)
sag = a * konv_vektor(f0, hk) + b * konv_vektor(f1, hk)
print(f"doğrusallık: en büyük |h*(a f0 + b f1) - (a h*f0 + b h*f1)| = {np.abs(sol - sag).max():.2e}")
kay = (3, -5)
g_sonra = np.roll(konv_vektor(f0, hk, "sar"), kay, axis=(0, 1))
g_once = konv_vektor(np.roll(f0, kay, axis=(0, 1)), hk, "sar")
print(f"kaydırma (dairesel sınır): en büyük fark = {np.abs(g_sonra - g_once).max():.2e}")
g_sonra = np.roll(konv_vektor(f0, hk, "yansit101"), kay, axis=(0, 1))
g_once = konv_vektor(np.roll(f0, kay, axis=(0, 1)), hk, "yansit101")
fark = np.abs(g_sonra - g_once)
print(f"kaydırma (yansıtma sınırı): tüm görüntüde en büyük fark = {fark.max():.3f}; "
      f"kenardan 8 piksel içeride = {fark[8:-8, 8:-8].max():.2e}")

# ================================================================ 3. Döngülü ve vektörleştirilmiş
baslik("3. NumPy 2B konvolüsyon: döngülü, vektörleştirilmiş, cv2.filter2D")
img = oku("building.jpg").astype(np.float64)
print("building.jpg gri:", img.shape)
parca = img[100:164, 200:264]                    # 64x64 parça: döngülü sürüm yavaş
h5 = rng.standard_normal((5, 5))
g_d = konv_dongulu(parca, h5)
g_v = konv_vektor(parca, h5)
g_c = cv2.filter2D(parca, -1, h5[::-1, ::-1].copy())    # varsayılan sınır BORDER_REFLECT_101
print(f"64x64, 5x5: döngülü - vektör en büyük fark {np.abs(g_d - g_v).max():.2e}; "
      f"vektör - cv2.filter2D(çevrilmiş) {np.abs(g_v - g_c).max():.2e}")
md, p9 = sure(lambda: konv_dongulu(parca, h5))
print(f"süre 64x64 döngülü:  medyan {md:8.2f} ms  p95 {p9:8.2f} ms")
md, p9 = sure(lambda: konv_vektor(parca, h5))
print(f"süre 64x64 vektör:   medyan {md:8.3f} ms  p95 {p9:8.3f} ms")
md, p9 = sure(lambda: cv2.filter2D(parca, -1, h5))
print(f"süre 64x64 filter2D: medyan {md:8.3f} ms  p95 {p9:8.3f} ms")
g_v = konv_vektor(img, h5)
g_c = cv2.filter2D(img, -1, h5[::-1, ::-1].copy())
print(f"tam görüntü {img.shape}: vektör - filter2D en büyük fark {np.abs(g_v - g_c).max():.2e}")
h15 = rng.standard_normal((15, 15))             # büyük çekirdekte filter2D DFT yoluna geçer
g_v = konv_vektor(img, h15)
g_c = cv2.filter2D(img, -1, h15[::-1, ::-1].copy())
print(f"15x15 çekirdek: vektör - filter2D en büyük fark {np.abs(g_v - g_c).max():.2e} "
      f"(çıktı ölçeği {np.abs(g_v).max():.0f})")

# ================================================================ 4. Sınır işleme
baslik("4. Sınır işleme: 15x15 kutu, sabit 100 görüntü")
sabit = np.full((40, 40), 100.0)
kutu15 = np.ones((15, 15)) / 225
for s in ["sifir", "yansit101", "tekrar"]:
    g = cv2.filter2D(sabit, -1, kutu15, borderType=CV_SINIR[s])
    print(f"  {s:10s} köşe {g[0, 0]:7.3f}  kenar ortası {g[0, 20]:7.3f}  merkez {g[20, 20]:7.3f}")
print("  kuram (sıfır): köşe 100*64/225 =", f"{100 * 64 / 225:.3f}", "; kenar 100*120/225 =", f"{100 * 120 / 225:.3f}")
sonuc = {s: cv2.filter2D(img, -1, kutu15, borderType=CV_SINIR[s]) for s in ["sifir", "yansit101", "tekrar"]}
for s in ["sifir", "tekrar"]:
    fk = np.abs(sonuc[s] - sonuc["yansit101"])
    print(f"  building {s:7s} - yansıt101: ilk 7 satır/sütunda en büyük fark {fk.max():6.1f}; "
          f"7 piksel içeride {fk[7:-7, 7:-7].max():.2e}")

# ================================================================ 5. Kutu ve integral görüntü
baslik("5. Kutu filtresi ve integral görüntü")
f6 = np.arange(1, 17, dtype=np.float64).reshape(4, 4)
s6 = np.zeros((5, 5)); s6[1:, 1:] = f6.cumsum(0).cumsum(1)
print("f =\n", f6)
print("integral (başa sıfır satır/sütun) =\n", s6)
print("cv2.integral aynı mı:", np.array_equal(s6, cv2.integral(f6, sdepth=cv2.CV_64F)))
i0, i1, j0, j1 = 1, 2, 1, 3
S = s6[i1 + 1, j1 + 1] - s6[i0, j1 + 1] - s6[i1 + 1, j0] + s6[i0, j0]
print(f"satır {i0}-{i1}, sütun {j0}-{j1} toplamı: integralden {S:.0f}, doğrudan {f6[i0:i1 + 1, j0:j1 + 1].sum():.0f}")


def kutu_integral(f, k, sinir="yansit101"):
    """k x k ortalama: genişlet, integral al, her pikselde 4 okuma (SZ 3.32). Maliyet k'dan bağımsız."""
    r = k // 2
    H, W = f.shape
    fp = genislet(f, r, r, sinir)
    s = np.zeros((H + 2 * r + 1, W + 2 * r + 1))
    s[1:, 1:] = fp.cumsum(0).cumsum(1)
    return (s[k:k + H, k:k + W] - s[0:H, k:k + W] - s[k:k + H, 0:W] + s[0:H, 0:W]) / (k * k)


for k in [3, 15, 63]:
    print(f"k={k:2d}: integral - cv2.blur en büyük fark {np.abs(kutu_integral(img, k) - cv2.blur(img, (k, k))).max():.2e}")
kucuk = img[::2, ::2].copy()                     # 300x434: doğrudan yöntem büyük k'da yavaş
print(f"süre ({kucuk.shape[0]}x{kucuk.shape[1]}, float64, tek iş parçacığı; ısınma 2, 20 tekrar, medyan ms):")
print("   k   doğrudan k^2   ayrılabilir 2k   integral   cv2.blur")
sureler = {"dogrudan": [], "ayrik": [], "integral": [], "blur": []}
k_list = [3, 7, 15, 31, 63]
for k in k_list:
    kut = np.ones((k, k)) / (k * k); kb = np.ones(k) / k
    t_d = sure(lambda: kor_vektor(kucuk, kut))[0]
    t_a = sure(lambda: ayrik_konv(kucuk, kb, kb))[0]
    t_i = sure(lambda: kutu_integral(kucuk, k))[0]
    t_b = sure(lambda: cv2.blur(kucuk, (k, k)))[0]
    for ad, t in zip(sureler, [t_d, t_a, t_i, t_b]):
        sureler[ad].append(t)
    print(f"  {k:2d}   {t_d:10.2f}   {t_a:12.2f}   {t_i:9.2f}   {t_b:8.3f}")

# ================================================================ 6. Gauss çekirdeği
baslik("6. Gauss çekirdeği")
for k, s in [(5, 1.0), (7, 1.5), (9, 2.0)]:
    print(f"k={k}, sigma={s}: kendi - getGaussianKernel en büyük fark "
          f"{np.abs(gauss_1b(s, k) - cv2.getGaussianKernel(k, s).ravel()).max():.2e}")
print("k=5, sigma=1:", gauss_1b(1.0, 5))
for k in [3, 5, 7, 9]:
    s_form = 0.3 * ((k - 1) * 0.5 - 1) + 0.8
    ocv = cv2.getGaussianKernel(k, 0).ravel()
    print(f"sigma<=0, k={k}: formül sigma={s_form:.2f}; OpenCV {ocv}; formülle örnekleme farkı "
          f"{np.abs(ocv - gauss_1b(s_form, k)).max():.4f}")
print("1B Gauss kütlesi |x| <= 3 sigma:", f"{math.erf(3 / math.sqrt(2)):.5f}",
      "; dışarıda kalan:", f"{1 - math.erf(3 / math.sqrt(2)):.5f}")
print("2B kare pencere [-3s,3s]^2 kütlesi:", f"{math.erf(3 / math.sqrt(2)) ** 2:.5f}")
for m in [1, 2, 3, 4]:
    print(f"  pencere +-{m} sigma: 1B kütle {math.erf(m / math.sqrt(2)):.5f}")
# ksize=(0,0) iken OpenCV hangi k'yı seçiyor? Aday k'larla birebir eşleşmeyi ara.
img8 = oku("building.jpg")
img32 = img8.astype(np.float32)
print("GaussianBlur(ksize=(0,0)): hangi açık k aynı çıktıyı veriyor?")
for s in [0.8, 1.0, 1.5, 2.0, 3.3]:
    sec = {}
    for ad, im in [("uint8", img8), ("float32", img32)]:
        ref = cv2.GaussianBlur(im, (0, 0), s)
        sec[ad] = [k for k in range(1, 41, 2) if np.array_equal(cv2.GaussianBlur(im, (k, k), s), ref)]
    k8 = int(round(s * 3 * 2 + 1)) | 1; k32 = int(round(s * 4 * 2 + 1)) | 1
    print(f"  sigma={s}: float32 eşleşen {sec['float32']}, kural round(8s+1)|1 = {k32};"
          f" uint8 eşleşen k >= {sec['uint8'][0]} (hepsi aynı), kural round(6s+1)|1 = {k8} listede: {k8 in sec['uint8']}")

# ================================================================ 7. Ayrılabilirlik
baslik("7. Ayrılabilir çekirdek")
g1 = gauss_1b(1.5, 9)
K = np.outer(g1, g1)                            # K = v h^T (SZ 3.20)
sv = np.linalg.svd(K, compute_uv=False)
print("9x9 Gauss tekil değerleri (ilk 3):", sv[:3])
U, Sv, Vt = np.linalg.svd(K)
v_ = np.sqrt(Sv[0]) * U[:, 0]; h_ = np.sqrt(Sv[0]) * Vt[0]
print(f"sqrt(s0) u0 ile g farkı: {np.abs(np.abs(v_) - g1).max():.2e} (işaret serbest)")
disk = (np.add.outer(np.arange(-4, 5) ** 2, np.arange(-4, 5) ** 2) <= 16).astype(float)
print("9x9 disk tekil değerleri (ilk 4):", np.linalg.svd(disk, compute_uv=False)[:4],
      "; rütbe", np.linalg.matrix_rank(disk))
print(f"ayrılabilir - 2B: en büyük fark {np.abs(ayrik_konv(img, g1, g1) - konv_vektor(img, K)).max():.2e}")
print("piksel başına çarpma: k^2 ve 2k")
for k in [3, 5, 9, 15, 31]:
    print(f"  k={k:2d}: {k * k:4d} / {2 * k:3d}  oran {k * k / (2 * k):5.1f}")
g_cv = cv2.GaussianBlur(img32, (9, 9), 1.5)
g_np = ayrik_konv(img32, g1, g1)
print(f"float32 GaussianBlur(9x9, 1.5) - NumPy ayrılabilir: en büyük fark {np.abs(g_cv - g_np).max():.2e}")
g_cv8 = cv2.GaussianBlur(img8, (9, 9), 1.5)
fark8 = np.abs(g_cv8.astype(int) - np.round(g_np).astype(int))
print(f"uint8 GaussianBlur - round(NumPy): en büyük fark {fark8.max()} DN; "
      f"farklı piksel oranı {np.mean(fark8 > 0) * 100:.2f}%")
print(f"sepFilter2D - NumPy ayrılabilir (float32): "
      f"{np.abs(cv2.sepFilter2D(img32, -1, g1, g1) - g_np).max():.2e}")

# ================================================================ 8. Gauss * Gauss
baslik("8. İki Gauss'un konvolüsyonu")
s1, s2 = 2.0, 3.0
x = np.arange(-40, 41)
G1 = np.exp(-x ** 2 / (2 * s1 ** 2)); G1 /= G1.sum()
G2 = np.exp(-x ** 2 / (2 * s2 ** 2)); G2 /= G2.sum()
G12 = np.convolve(G1, G2)                       # uzunluk 161, merkez 80
x12 = np.arange(-80, 81)
var = lambda p, xx: float((p * xx ** 2).sum() - (p * xx).sum() ** 2)
print(f"ayrık varyans: G1 {var(G1, x):.6f}, G2 {var(G2, x):.6f}, G1*G2 {var(G12, x12):.6f}, "
      f"toplam {var(G1, x) + var(G2, x):.6f}")
s3 = math.sqrt(s1 ** 2 + s2 ** 2)
G3 = np.exp(-x12 ** 2 / (2 * s3 ** 2)); G3 /= G3.sum()
print(f"sqrt(4+9) = {s3:.4f}; G1*G2 - G(sqrt 13) en büyük fark {np.abs(G12 - G3).max():.2e} (tepe {G3.max():.4f})")
iki = cv2.GaussianBlur(cv2.GaussianBlur(img32, (0, 0), s1), (0, 0), s2)
tek = cv2.GaussianBlur(img32, (0, 0), s3)
print(f"building: blur(2) sonra blur(3) - blur(sqrt 13): içeride en büyük fark "
      f"{np.abs(iki - tek)[40:-40, 40:-40].max():.3f} DN")

# ================================================================ 9. Gürültü ve filtreler
baslik("9. Gürültü modelleri ve filtreler (building.jpg gri, PSNR dB)")
temiz = img8
gauss_g = np.clip(np.round(temiz + rng.normal(0, 20, temiz.shape)), 0, 255).astype(np.uint8)
tb = temiz.copy()
u = rng.random(temiz.shape)
tb[u < 0.025] = 0; tb[(u >= 0.025) & (u < 0.05)] = 255     # %5 tuz-biber
print(f"tuz-biber piksel oranı: {np.mean((tb != temiz) & ((tb == 0) | (tb == 255))) * 100:.2f}% "
      f"(seçilen %5; bir kısmı zaten 0/255)")
filtreler = {
    "kutu 5x5": lambda z: cv2.blur(z, (5, 5)),
    "Gauss s=1.5": lambda z: cv2.GaussianBlur(z, (0, 0), 1.5),
    "medyan 3x3": lambda z: cv2.medianBlur(z, 3),
    "medyan 5x5": lambda z: cv2.medianBlur(z, 5),
    "bilateral d=9": lambda z: cv2.bilateralFilter(z, 9, 50, 3),
}
print(f"  {'filtre':16s} {'Gauss s=20':>11s} {'tuz-biber':>10s}")
print(f"  {'(filtresiz)':16s} {psnr(gauss_g, temiz):11.2f} {psnr(tb, temiz):10.2f}")
filtreli = {}
for ad, fn in filtreler.items():
    filtreli[ad] = (fn(gauss_g), fn(tb))
    print(f"  {ad:16s} {psnr(filtreli[ad][0], temiz):11.2f} {psnr(filtreli[ad][1], temiz):10.2f}")
print(f"  {'(temiz, Gauss)':16s} {psnr(cv2.GaussianBlur(temiz, (0, 0), 1.5), temiz):11.2f}  "
      "<- filtrenin temiz görüntüye verdiği kayıp")

# ================================================================ 10. Kenar korunumu
baslik("10. Kenar korunumu: gürültülü basamak 50 -> 200, sigma 10")
basamak = np.full((200, 200), 50.0); basamak[:, 100:] = 200.0
bas_g = np.clip(np.round(basamak + rng.normal(0, 10, basamak.shape)), 0, 255).astype(np.uint8)


def kenar_genisligi(z):
    """Ortalama satır profilinde %10-%90 yükseliş genişliği (piksel, doğrusal ara değerleme)."""
    p = z[20:-20].astype(np.float64).mean(0)
    lo, hi = 50 + 0.1 * 150, 50 + 0.9 * 150
    xs = np.arange(len(p))
    a_ = np.interp(lo, p[80:120], xs[80:120]); b_ = np.interp(hi, p[80:120], xs[80:120])
    return b_ - a_


print(f"  {'filtre':16s} {'kenar %10-90 (px)':>18s} {'düz bölge std':>14s}")
print(f"  {'(gürültülü)':16s} {kenar_genisligi(bas_g):18.2f} {bas_g[20:-20, 20:80].std():14.2f}")
profiller = {"gürültülü": bas_g[20:-20].mean(0)}
for ad, fn in filtreler.items():
    z = fn(bas_g)
    profiller[ad] = z[20:-20].astype(np.float64).mean(0)
    print(f"  {ad:16s} {kenar_genisligi(z):18.2f} {z[20:-20, 20:80].astype(np.float64).std():14.2f}")

# ================================================================ 11. Bilateral
baslik("11. Bilateral filtre: NumPy (SZ 3.34-3.37) ve cv2.bilateralFilter")


def bilateral(f8, d, sigma_r, sigma_d):
    """f8 uint8 gri. Pencere: yarıçap d//2 içindeki daire (OpenCV ile aynı). Sınır: yansıt101."""
    r = d // 2
    f = f8.astype(np.float64)
    H, W = f.shape
    fp = genislet(f, r, r, "yansit101")
    pay = np.zeros((H, W)); payda = np.zeros((H, W))
    for k in range(-r, r + 1):
        for l in range(-r, r + 1):
            if k * k + l * l > r * r:
                continue                   # dairenin dışı
            komsu = fp[r + k:r + k + H, r + l:r + l + W]
            w = np.exp(-(k * k + l * l) / (2 * sigma_d ** 2)          # tanım çekirdeği (3.35)
                       - (komsu - f) ** 2 / (2 * sigma_r ** 2))       # değer çekirdeği (3.36)
            pay += w * komsu                                          # (3.34) pay
            payda += w                                                # (3.34) payda
    return pay / payda


parca8 = gauss_g[200:328, 300:428].copy()
b_np = bilateral(parca8, 9, 50, 3)
b_cv = cv2.bilateralFilter(parca8, 9, 50, 3)
fk = np.abs(np.round(b_np) - b_cv.astype(np.float64))
print(f"128x128, d=9, sigma_r=50, sigma_d=3: en büyük fark {fk.max():.0f} DN; "
      f"farklı piksel {np.mean(fk > 0) * 100:.2f}%; ortalama |fark| {np.abs(b_np - b_cv).mean():.3f}")
b_np = bilateral(parca8, 5, 1e6, 1.0)          # sigma_r çok büyük: değer çekirdeği ~1
r2 = np.add.outer(np.arange(-2, 3) ** 2, np.arange(-2, 3) ** 2)
wd = np.where(r2 <= 4, np.exp(-r2 / 2.0), 0.0)  # aynı dairesel pencerede tanım çekirdeği
wd /= wd.sum()
print(f"sigma_r=1e6: bilateral - aynı pencereli Gauss en büyük fark "
      f"{np.abs(b_np - konv_vektor(parca8.astype(float), wd)).max():.2e}")
# Basamakta tek piksel ağırlıkları: kenarın hemen solundaki piksel
y0, x0 = 100, 99
w_d = math.exp(-1 / (2 * 3 ** 2)); w_r = math.exp(-150 ** 2 / (2 * 50 ** 2))
print(f"basamak (50|200), sigma_d=3, sigma_r=50: sağ komşu ağırlığı tanım {w_d:.4f} x değer {w_r:.4f} = {w_d * w_r:.5f}")

# ================================================================ 12. Morfoloji
baslik("12. Morfoloji")
B = np.zeros((11, 11), np.uint8)
B[2:6, 2:6] = 1; B[3, 3] = 0; B[8, 8] = 1      # 4x4 nesne, içinde delik, ayrıca tek piksel leke
SE = np.ones((3, 3), np.uint8)


def yaz(ad, z):
    print(ad)
    for satir in z:
        print("  " + " ".join(str(int(v)) for v in satir))


yaz("B =", B)
c = kor_vektor(B.astype(float), SE.astype(float), "sifir").astype(int)
print("c = B (x) s, 3x3 sayım (SZ 3.42), sıfır dolgu; satır 1-6, sütun 1-6:")
for satir in c[1:7, 1:7]:
    print("  " + " ".join(f"{v:d}" for v in satir))


def asindir(b, s):
    """erode = theta(c, S): pencerenin hepsi 1. Dış: 1 (OpenCV varsayılanı gibi sınır aşındırmaz)."""
    r = s.shape[0] // 2
    bp = np.pad(b, r, constant_values=1)
    cc = kor_vektor(bp.astype(float), s.astype(float), "sifir")[r:-r, r:-r]
    return (cc >= s.sum()).astype(np.uint8)


def genislet_m(b, s):
    """dilate = theta(c, 1): pencerede en az bir 1. Dış: 0."""
    cc = kor_vektor(b.astype(float), s.astype(float), "sifir")
    return (cc >= 1).astype(np.uint8)


ac = lambda b, s: genislet_m(asindir(b, s), s)
kapa = lambda b, s: asindir(genislet_m(b, s), s)
yaz("aşındırma =", asindir(B, SE))
yaz("genişletme =", genislet_m(B, SE))
yaz("açma =", ac(B, SE))
yaz("kapama =", kapa(B, SE))
yaz("önce kapama sonra açma =", ac(kapa(B, SE), SE))
print("önce açma sonra kapama: 1 sayısı", int(kapa(ac(B, SE), SE).sum()))
print("cv2 ile aynı mı (elle örnek):",
      np.array_equal(asindir(B, SE), cv2.erode(B, SE)), np.array_equal(genislet_m(B, SE), cv2.dilate(B, SE)),
      np.array_equal(ac(kapa(B, SE), SE),
                     cv2.morphologyEx(cv2.morphologyEx(B, cv2.MORPH_CLOSE, SE), cv2.MORPH_OPEN, SE)))
ikili = (img8 > 128).astype(np.uint8)
for ad, s in [("3x3 kare", np.ones((3, 3), np.uint8)),
              ("5x5 elips", cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))]:
    e = np.array_equal(asindir(ikili, s), cv2.erode(ikili, s))
    dd = np.array_equal(genislet_m(ikili, s), cv2.dilate(ikili, s))
    o = np.array_equal(ac(ikili, s), cv2.morphologyEx(ikili, cv2.MORPH_OPEN, s))
    k_ = np.array_equal(kapa(ikili, s), cv2.morphologyEx(ikili, cv2.MORPH_CLOSE, s))
    print(f"building>128, {ad}: erode {e}, dilate {dd}, open {o}, close {k_} (birebir eşit mi)")
# İkilik: aşındırma = tümleyenin genişletmesinin tümleyeni (simetrik s için)
s5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
ic = (slice(5, -5), slice(5, -5))
print("ikilik erode(b) = 1 - dilate(1-b), iç bölgede:",
      np.array_equal(asindir(ikili, s5)[ic], (1 - genislet_m(1 - ikili, s5))[ic]))
gri_e = cv2.erode(img8, np.ones((3, 3), np.uint8))
print("gri aşındırma = 3x3 en küçük değer:",
      np.array_equal(gri_e[1:-1, 1:-1],
                     np.lib.stride_tricks.sliding_window_view(img8, (3, 3)).min(axis=(2, 3))))

# ================================================================ 13. Arka plan çıkarma
baslik("13. Sabit kamerada arka plan çıkarma (vtest.avi) ve morfolojik temizlik")
yol = VERI / "vtest.avi"
if not yol.exists():
    raise SystemExit(f"{yol} yok. İndir: https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/vtest.avi")
cap = cv2.VideoCapture(str(yol))
mog = cv2.createBackgroundSubtractorMOG2(history=200, varThreshold=16, detectShadows=True)
k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
k7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
istat = {"ham": [], "temiz": [], "ham_kucuk": [], "temiz_kucuk": [], "ham_px": [], "temiz_px": []}
t_temiz = []
ornek = None
n = 0
while True:
    ok, kare = cap.read()
    if not ok:
        break
    m = mog.apply(kare)                    # 255 ön plan, 127 gölge, 0 arka plan
    n += 1
    if n <= 200:                           # model ısınıyor: ilk 200 kareyi sayma
        continue
    on = np.where(m == 255, 255, 0).astype(np.uint8)      # gölgeyi at
    t0 = time.perf_counter()
    tz = cv2.morphologyEx(on, cv2.MORPH_OPEN, k3)         # küçük lekeleri sil
    tz = cv2.morphologyEx(tz, cv2.MORPH_CLOSE, k7)        # kişi içindeki delikleri kapat
    t_temiz.append((time.perf_counter() - t0) * 1e3)
    for ad, z in [("ham", on), ("temiz", tz)]:
        nb, _, st, _ = cv2.connectedComponentsWithStats(z, connectivity=8)
        alan = st[1:, cv2.CC_STAT_AREA]
        istat[ad].append(nb - 1)
        istat[ad + "_kucuk"].append(int((alan < 50).sum()))
        istat[ad + "_px"].append(int((z > 0).sum()))
    if n == 400:
        ornek = (kare.copy(), m.copy(), on.copy(), tz.copy())
cap.release()
print(f"kare sayısı {n}; sayılan {n - 200} (ilk 200 ısınma); boyut {ornek[0].shape[1]}x{ornek[0].shape[0]}")
print(f"  {'':6s} {'bileşen/kare':>13s} {'<50 px bileşen/kare':>20s} {'ön plan px/kare':>16s}")
for ad in ["ham", "temiz"]:
    print(f"  {ad:6s} {np.mean(istat[ad]):13.1f} {np.mean(istat[ad + '_kucuk']):20.1f} "
          f"{np.mean(istat[ad + '_px']):16.0f}")
print(f"temizlik süresi (açma 3x3 + kapama 7x7, {len(t_temiz)} kare): medyan {np.median(t_temiz):.3f} ms, "
      f"p95 {np.percentile(t_temiz, 95):.3f} ms")

# ================================================================ 14. Evrişim katmanı
baslik("14. Sabit filtre ve evrişim katmanı (torch)")
x_t = torch.from_numpy(img[None, None].astype(np.float32))
w_t = torch.from_numpy(h5[None, None].astype(np.float32))
y_t = torch.nn.functional.conv2d(x_t, w_t, padding=2)[0, 0].numpy()
y_kor = cv2.filter2D(img.astype(np.float32), -1, h5.astype(np.float32), borderType=cv2.BORDER_CONSTANT)
y_kon = cv2.filter2D(img.astype(np.float32), -1, h5[::-1, ::-1].astype(np.float32).copy(),
                     borderType=cv2.BORDER_CONSTANT)
print(f"torch conv2d - filter2D (korelasyon, sıfır dolgu): göreli en büyük fark "
      f"{np.abs(y_t - y_kor).max() / np.abs(y_kor).max():.2e}")
print(f"torch conv2d - gerçek konvolüsyon: göreli en büyük fark "
      f"{np.abs(y_t - y_kon).max() / np.abs(y_kon).max():.2e}")

# ================================================================ Şekiller
# Şekil A: sınır modları
fig, ax = plt.subplots(1, 4, figsize=(12, 3.4))
kesit = (slice(0, 60), slice(-90, None))     # sağ üst köşe: aydınlık, sıfır dolgunun kararttığı görünür
ax[0].imshow(img8[kesit], cmap="gray", vmin=0, vmax=255); ax[0].set_title("girdi (sağ üst köşe, 60x90)", fontsize=9)
for a_, s in zip(ax[1:], ["sifir", "yansit101", "tekrar"]):
    a_.imshow(sonuc[s][kesit], cmap="gray", vmin=0, vmax=255)
    a_.set_title({"sifir": "sıfır dolgu", "yansit101": "yansıtma (REFLECT_101)", "tekrar": "tekrar (REPLICATE)"}[s]
                 + ", kutu 15x15", fontsize=9)
for a_ in ax:
    a_.axis("off")
fig.tight_layout(); fig.savefig(CIKTI / "0005_sinir_modlari.png", dpi=110); plt.close(fig)

# Şekil B: gürültü ve filtreler
fig, ax = plt.subplots(2, 5, figsize=(15, 6.4))
kesit = (slice(250, 370), slice(330, 490))
for r, (ad0, gir) in enumerate([("Gauss gürültü s=20", gauss_g), ("tuz-biber %5", tb)]):
    ax[r, 0].imshow(gir[kesit], cmap="gray", vmin=0, vmax=255)
    ax[r, 0].set_title(f"{ad0}\nPSNR {psnr(gir, temiz):.1f} dB", fontsize=9)
    for cc, ad in enumerate(["kutu 5x5", "Gauss s=1.5", "medyan 5x5", "bilateral d=9"]):
        z = filtreli[ad][r]
        ax[r, cc + 1].imshow(z[kesit], cmap="gray", vmin=0, vmax=255)
        ax[r, cc + 1].set_title(f"{ad}\nPSNR {psnr(z, temiz):.1f} dB", fontsize=9)
for a_ in ax.ravel():
    a_.axis("off")
fig.tight_layout(); fig.savefig(CIKTI / "0005_gurultu_filtreler.png", dpi=100); plt.close(fig)

# Şekil C: kenar profili ve süre
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
xs = np.arange(200)
for ad, p in profiller.items():
    if ad in ["gürültülü", "kutu 5x5", "Gauss s=1.5", "medyan 5x5", "bilateral d=9"]:
        ax[0].plot(xs[85:115], p[85:115], marker=".", label=ad)
ax[0].set_xlabel("sütun"); ax[0].set_ylabel("ortalama değer (160 satır)")
ax[0].set_title("Basamak kenarı: doğrusal filtre yayar, medyan ve bilateral korur", fontsize=9)
ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3)
for ad, et in [("dogrudan", "doğrudan k² (NumPy)"), ("ayrik", "ayrılabilir 2k (NumPy)"),
               ("integral", "integral görüntü (NumPy)"), ("blur", "cv2.blur")]:
    ax[1].plot(k_list, sureler[ad], marker="o", label=et)
ax[1].set_xscale("log"); ax[1].set_yscale("log")
ax[1].set_xticks(k_list); ax[1].set_xticklabels([str(k) for k in k_list]); ax[1].minorticks_off()
ax[1].set_xlabel("çekirdek boyu k"); ax[1].set_ylabel("medyan süre (ms)")
ax[1].set_title(f"Kutu filtresi süresi, {kucuk.shape[0]}x{kucuk.shape[1]} float64, tek iş parçacığı", fontsize=9)
ax[1].legend(fontsize=8); ax[1].grid(alpha=0.3, which="both")
fig.tight_layout(); fig.savefig(CIKTI / "0005_kenar_ve_sure.png", dpi=110); plt.close(fig)

# Şekil D: arka plan maskesi
kare, m, on, tz = ornek
fig, ax = plt.subplots(1, 4, figsize=(15, 3.4))
ax[0].imshow(kare[..., ::-1]); ax[0].set_title("vtest.avi, kare 400", fontsize=9)
ax[1].imshow(m, cmap="gray"); ax[1].set_title("MOG2 çıktısı (gri: gölge)", fontsize=9)
ax[2].imshow(on, cmap="gray"); ax[2].set_title("ön plan (gölge atıldı)", fontsize=9)
ax[3].imshow(tz, cmap="gray"); ax[3].set_title("açma 3x3 + kapama 7x7", fontsize=9)
for a_ in ax:
    a_.axis("off")
fig.tight_layout(); fig.savefig(CIKTI / "0005_arka_plan.png", dpi=100); plt.close(fig)

print("\nPNG:", ", ".join(p.name for p in sorted(CIKTI.glob("0005_*.png"))))
