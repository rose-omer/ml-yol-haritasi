"""Ders 0006 — Görüntü gradyanı, kenar ve köşe tespiti.

Bölümler:
  1. Elle örnek: 8x8 kare görüntüde Sobel, yapı tensörü, Harris, Shi-Tomasi, Laplace sıfır geçişi, FAST
  2. Sobel ve Scharr: dış çarpım çekirdekleri, cv2.Sobel / cv2.Scharr ile karşılaştırma,
     düzgünleştirme ağırlığı p'ye göre yön hatası (çözümleme ve sentetik dalga)
  3. Gradyan büyüklüğü ve yönü: L1 / L2 oranı
  4. Gauss'un türevi ve ölçek: gürültü std'si, SNR = 2 h sigma / sigma_n, konum saçılımı, iki kenarın birleşmesi
  5. Laplace, LoG ve sıfır geçişi: cv2.Laplacian, LoG çekirdeği, alt piksel sıfır geçişi
  6. Canny: NumPy ile dört adım ve cv2.Canny ile piksel piksel karşılaştırma
  7. Yapı tensörü: Taylor yaklaşımı denetimi, özdeğer sınıfları, cv2.cornerHarris ve
     cv2.cornerMinEigenVal ile oran, NMS, dönme / ışık / ölçek değişmezliği
  8. FAST: NumPy ile 16 piksellik çember testi, skor ve NMS; cv2.FastFeatureDetector ile karşılaştırma
  9. Kamera karesi yerine vtest.avi'nin ilk karesi: köşe sayısı ve süre (ısınma + tekrar, medyan, p95)
Bu derste kamera karesi yerine OpenCV örnek görüntüleri (building.jpg, vtest.avi) ve sentetik veri kullanılır.
Yalnız CPU, yaklaşık 30 saniye. Tohum sabit.
"""
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")                      # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage

KOK = Path(__file__).resolve().parent
CIKTI = KOK / "cikti"
CIKTI.mkdir(exist_ok=True)
VERI = KOK.parent / "veri" / "opencv"
rng = np.random.default_rng(0)             # tohum sabit
np.set_printoptions(precision=4, suppress=True, linewidth=120)


def oku(ad):
    yol = VERI / ad
    if not yol.exists():
        raise SystemExit(f"{yol} yok. İndir: https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/{ad}")
    return yol


def baslik(s):
    print(f"\n=== {s} ===")


# ---------------------------------------------------------------- temel işlevler
def korelasyon(img, k, kenar="reflect"):
    """2B çapraz korelasyon (çekirdek çevrilmez; cv2.filter2D gibi).
    kenar="reflect" -> BORDER_REFLECT_101, "edge" -> BORDER_REPLICATE.
    Döngü çekirdek elemanları üzerindedir; piksel döngüsü yoktur."""
    kh, kw = k.shape
    ry, rx = kh // 2, kw // 2
    p = np.pad(img.astype(np.float64), ((ry, ry), (rx, rx)), mode=kenar)
    h, w = img.shape
    out = np.zeros((h, w))
    for dy in range(kh):
        for dx in range(kw):
            if k[dy, dx] != 0:
                out += k[dy, dx] * p[dy:dy + h, dx:dx + w]
    return out


def ayrilabilir(img, kx, ky, kenar="reflect"):
    """Ayrılabilir korelasyon: önce satır boyunca kx, sonra sütun boyunca ky."""
    a = korelasyon(img, kx[None, :], kenar)
    return korelasyon(a, ky[:, None], kenar)


TUREV = np.array([-1.0, 0.0, 1.0])          # merkezî fark (x 2)
DUZ_SOBEL = np.array([1.0, 2.0, 1.0])       # üçgen düzgünleştirme (x 4)
DUZ_SCHARR = np.array([3.0, 10.0, 3.0])     # Scharr düzgünleştirme (x 16)
SOBEL_X = np.outer(DUZ_SOBEL, TUREV)        # 3x3, ölçeksiz (OpenCV ile aynı)
SCHARR_X = np.outer(DUZ_SCHARR, TUREV)


def sobel(img, kenar="reflect"):
    """Ölçeksiz Sobel: gx = [1,2,1]^T [-1,0,1]; gy onun devriği."""
    return korelasyon(img, SOBEL_X, kenar), korelasyon(img, SOBEL_X.T, kenar)


def gauss_cekirdek(s, r=None):
    """Örneklenmiş ve toplamı 1'e normalleştirilmiş 1B Gauss; yarıçap 3 sigma."""
    r = int(np.ceil(3 * s)) if r is None else r
    x = np.arange(-r, r + 1, dtype=np.float64)
    g = np.exp(-x ** 2 / (2 * s ** 2))
    return x, g / g.sum()


def gauss_turev_cekirdek(s):
    """dG/dx = -x / s^2 * G (örneklenmiş). Korelasyon için işaret: d/dx'in
    korelasyon çekirdeği -dG/dx(-x) = dG/dx(x)'in tersidir; bu yüzden -(dG/dx) değil,
    x / s^2 * G kullanılır (sağdaki piksel artı ağırlık alır)."""
    x, g = gauss_cekirdek(s)
    d = x / s ** 2 * g
    return d, g


def gauss_gradyan(img, s):
    d, g = gauss_turev_cekirdek(s)
    return ayrilabilir(img, d, g), ayrilabilir(img, g, d)


def yapi_tensoru(Ix, Iy, pencere):
    """M'nin üç elemanı (Ixx, Ixy, Iyy). pencere=("kutu", b) toplam; ("gauss", s) ağırlıklı toplam."""
    tur, deger = pencere
    if tur == "kutu":
        k = np.ones(deger)
    else:
        k = gauss_cekirdek(deger)[1]
    return [ayrilabilir(a, k, k) for a in (Ix * Ix, Ix * Iy, Iy * Iy)]


def harris(Sxx, Sxy, Syy, k=0.05):
    return Sxx * Syy - Sxy ** 2 - k * (Sxx + Syy) ** 2


def shi_tomasi(Sxx, Sxy, Syy):
    """2x2 simetrik matrisin küçük özdeğeri: tr/2 - sqrt((a-c)^2/4 + b^2)."""
    return (Sxx + Syy) / 2 - np.sqrt(((Sxx - Syy) / 2) ** 2 + Sxy ** 2)


def nms_koseler(R, esik, r=1):
    """(2r+1)x(2r+1) komşulukta en büyük ve esik'ten büyük pikseller -> (N,2) [x, y]."""
    tepe = ndimage.maximum_filter(R, size=2 * r + 1, mode="nearest")
    y, x = np.nonzero((R == tepe) & (R > esik))
    return np.stack([x, y], axis=1), R[y, x]


def en_guclu(noktalar, skor, n):
    i = np.argsort(-skor)[:n]
    return noktalar[i]


def ms_olc(f, isinma=3, tekrar=30):
    """Isınma + tekrar; medyan ve p95 (ms)."""
    for _ in range(isinma):
        f()
    t = []
    for _ in range(tekrar):
        t0 = time.perf_counter()
        f()
        t.append((time.perf_counter() - t0) * 1e3)
    return np.median(t), np.percentile(t, 95)


# ---------------------------------------------------------------- Canny (NumPy)
TG22 = np.tan(np.deg2rad(22.5))


def canny_numpy(img_u8, dusuk, yuksek, L2=False, adimlar=False):
    """cv2.Canny ile aynı kurallar: Sobel 3x3 (kenar tekrar), büyüklük L1 ya da L2 (karesi),
    dört yönlü NMS (bir yönde >, öbür yönde >=; çaprazda iki yönde >), 8-komşu histerezis.
    Düzgünleştirme bu işlevin dışında yapılır (cv2.Canny de yapmaz)."""
    gx, gy = sobel(img_u8, kenar="edge")
    if L2:
        m = gx ** 2 + gy ** 2
        dusuk, yuksek = np.floor(dusuk) ** 2, np.floor(yuksek) ** 2
    else:
        m = np.abs(gx) + np.abs(gy)
        dusuk, yuksek = np.floor(dusuk), np.floor(yuksek)
    h, w = m.shape
    p = np.pad(m, 1, mode="constant")           # görüntü dışı büyüklük 0
    def kom(dy, dx):
        return p[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
    ax, ay = np.abs(gx), np.abs(gy)
    yatay = ay < TG22 * ax                          # gradyan yataya yakın: sol-sağ komşu
    dikey = ay > (TG22 + 2) * ax                    # tan 67,5 = tan 22,5 + 2
    capraz = ~(yatay | dikey)
    s = np.where(gx * gy < 0, -1, 1)                # işaretler farklıysa sağ üst - sol alt
    tepe = np.zeros_like(yatay)
    tepe |= yatay & (m > kom(0, -1)) & (m >= kom(0, 1))
    tepe |= dikey & (m > kom(-1, 0)) & (m >= kom(1, 0))
    c1 = (m > kom(-1, -1)) & (m > kom(1, 1))        # s = +1: sol üst ve sağ alt
    c2 = (m > kom(-1, 1)) & (m > kom(1, -1))        # s = -1: sağ üst ve sol alt
    tepe |= capraz & np.where(s > 0, c1, c2)
    aday = tepe & (m > dusuk)
    guclu = aday & (m > yuksek)
    etiket, n = ndimage.label(aday, structure=np.ones((3, 3)))   # 8-komşu bileşenler
    tut = np.zeros(n + 1, bool)
    tut[np.unique(etiket[guclu])] = True
    tut[0] = False
    kenar = tut[etiket]
    if adimlar:
        return kenar, dict(m=m, tepe=tepe, aday=aday, guclu=guclu)
    return kenar


# ---------------------------------------------------------------- FAST (NumPy)
# OpenCV'nin çember sırası (dx, dy): saat yönünde, yarıçap 3, 16 piksel
CEMBER = [(0, 3), (1, 3), (2, 2), (3, 1), (3, 0), (3, -1), (2, -2), (1, -3),
          (0, -3), (-1, -3), (-2, -2), (-3, -1), (-3, 0), (-3, 1), (-2, 2), (-1, 3)]


def cember_farklari(img):
    """d_k = I_k - I_p, (16, H-6, W-6) int; kenardan 3 piksel içerdeki pikseller."""
    I = img.astype(np.int32)
    h, w = I.shape
    p = I[3:h - 3, 3:w - 3]
    return np.stack([I[3 + dy:h - 3 + dy, 3 + dx:w - 3 + dx] - p for dx, dy in CEMBER])


def ardisik_en_az(b, n=9):
    """b: (16, ...) bool. Çemberde (sarmalı) en az n ardışık True var mı?"""
    e = np.concatenate([b, b[:n - 1]], axis=0).astype(np.int32)
    cs = np.concatenate([np.zeros((1,) + b.shape[1:], np.int32), np.cumsum(e, axis=0)])
    pencere = cs[n:n + 16] - cs[:16]               # 16 başlangıçlı n uzunluklu yaylar
    return (pencere == n).any(axis=0)


def yay_min_maks(d, n=9):
    """max over 16 yay (min over yay d): en zayıf halkanın en iyi yayı."""
    e = np.concatenate([d, d[:n - 1]], axis=0)
    en = None
    for s in range(16):
        v = e[s:s + n].min(axis=0)
        en = v if en is None else np.maximum(en, v)
    return en


def fast_numpy(img, t, nms=True):
    d = cember_farklari(img)
    parlak = ardisik_en_az(d > t)
    karanlik = ardisik_en_az(d < -t)
    kose = parlak | karanlik
    skor = np.zeros(d.shape[1:], np.int32)
    A = yay_min_maks(-d)                            # karanlık yay: min(I_p - I_k)
    B = yay_min_maks(d)                             # parlak yay: min(I_k - I_p)
    skor[kose] = np.maximum(np.maximum(A, B), t)[kose] - 1   # OpenCV cornerScore
    if nms:
        p = np.pad(skor, 1, mode="constant")
        h, w = skor.shape
        tepe = np.ones_like(kose)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy or dx:
                    tepe &= skor > p[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
        kose = kose & tepe
    y, x = np.nonzero(kose)
    return np.stack([x + 3, y + 3], axis=1), skor[y, x]


def cv_fast(img, t, nms=True):
    f = cv2.FastFeatureDetector_create(threshold=t, nonmaxSuppression=nms,
                                       type=cv2.FAST_FEATURE_DETECTOR_TYPE_9_16)
    kp = f.detect(img)
    return np.array([[round(k.pt[0]), round(k.pt[1])] for k in kp], dtype=int).reshape(-1, 2), kp


def kume(noktalar):
    return set(map(tuple, np.asarray(noktalar).tolist()))


# ================================================================ 1. Elle örnek
baslik("1. Elle örnek: 8x8 görüntü, sol üst 0, sağ alt 4x4 kare 8")
I8 = np.zeros((8, 8))
I8[4:, 4:] = 8
gx_ham, gy_ham = sobel(I8)
print("ölçeksiz Sobel (4,4): gx =", gx_ham[4, 4], " gy =", gy_ham[4, 4])
print(f"büyüklük L2 = {np.hypot(gx_ham[4, 4], gy_ham[4, 4]):.4f}, L1 = {abs(gx_ham[4, 4]) + abs(gy_ham[4, 4]):.0f}, "
      f"yön = {np.degrees(np.arctan2(gy_ham[4, 4], gx_ham[4, 4])):.1f} derece")
cvx = cv2.Sobel(I8, cv2.CV_64F, 1, 0, ksize=3)
cvy = cv2.Sobel(I8, cv2.CV_64F, 0, 1, ksize=3)
print("cv2.Sobel ile en büyük fark:", np.abs(cvx - gx_ham).max(), np.abs(cvy - gy_ham).max())
Ix8, Iy8 = gx_ham / 8, gy_ham / 8               # birim: gri düzey / piksel
print("Ix = Sobel_x / 8:\n", Ix8)
print("Iy = Sobel_y / 8:\n", Iy8)
Sxx8, Sxy8, Syy8 = yapi_tensoru(Ix8, Iy8, ("kutu", 3))
for ad, (y, x) in [("düz (1,1)", (1, 1)), ("kenar (6,4)", (6, 4)), ("köşe (4,4)", (4, 4))]:
    M = np.array([[Sxx8[y, x], Sxy8[y, x]], [Sxy8[y, x], Syy8[y, x]]])
    lam = np.linalg.eigvalsh(M)
    print(f"{ad:12s} M = {M.ravel()}  özdeğer = {lam}  det = {np.linalg.det(M):.1f}  "
          f"iz = {np.trace(M):.0f}  Harris(k=0.05) = {harris(*M.ravel()[[0, 1, 3]]):.1f}  "
          f"min özdeğer = {shi_tomasi(*M.ravel()[[0, 1, 3]]):.1f}")
satir = I8[6]
lap1 = satir[:-2] - 2 * satir[1:-1] + satir[2:]
print("satır 6:", satir, " ikinci fark (x=1..6):", lap1)
xi, xj = 3, 4
Si, Sj = lap1[xi - 1], lap1[xj - 1]
print(f"sıfır geçişi (SZ 4.25): x_z = ({xi}*{Sj:.0f} - {xj}*{Si:.0f}) / ({Sj:.0f} - {Si:.0f}) = {(xi * Sj - xj * Si) / (Sj - Si):.2f}")
lap8 = cv2.Laplacian(I8, cv2.CV_64F, ksize=1)
print("cv2.Laplacian (ksize=1) satır 6:", lap8[6])
# FAST elle: 7x7 yama, merkez 100, t = 20
yama = np.full((13, 13), 100, np.uint8)
cember_deg = [150, 150, 150, 150, 150, 150, 150, 150, 150, 100, 60, 100, 100, 100, 130, 100]
for (dx, dy), v in zip(CEMBER, cember_deg):
    yama[6 + dy, 6 + dx] = v
d = np.array(cember_deg) - 100
print("FAST elle: d_k = I_k - I_p =", d.tolist())
print("  parlak (d > 20):", (d > 20).astype(int).tolist(), " en uzun ardışık yay:",
      max(len(s) for s in "".join(map(str, (d > 20).astype(int).tolist() * 2)).split("0")))
noktalar, kp = cv_fast(yama, 20, nms=True)
print("  cv2 FAST (t=20, NMS var) köşeler:", sorted(kume(noktalar)),
      " merkez skoru:", [k.response for k in kp if (round(k.pt[0]), round(k.pt[1])) == (6, 6)])
nn, sk = fast_numpy(yama, 20, nms=True)
print("  NumPy FAST merkez köşe mi?:", (6, 6) in kume(nn), " skor:",
      [int(s) for p_, s in zip(nn.tolist(), sk) if tuple(p_) == (6, 6)])
# Canny elle: NMS yön sınıfı ve histerezis
gx0, gy0 = 30.0, 5.0
print(f"NMS: gx={gx0}, gy={gy0}: |gy| < tan22.5 |gx| ? {abs(gy0)} < {TG22 * abs(gx0):.3f} -> "
      f"{'yatay sınıf, sol-sağ komşu' if abs(gy0) < TG22 * abs(gx0) else 'başka sınıf'}; "
      f"m=90, sol 70, sağ 85: 90 > 70 ve 90 >= 85 -> {90 > 70 and 90 >= 85}")
zincir = np.array([200, 120, 60, 40, 90, 30, 160])
aday_z = zincir > 50
guclu_z = zincir > 150
et, n_et = ndimage.label(aday_z)
tut_z = np.isin(et, np.unique(et[guclu_z])) & aday_z
print("histerezis zinciri:", zincir.tolist(), " aday (>50):", aday_z.astype(int).tolist(),
      " güçlü (>150):", guclu_z.astype(int).tolist(), " bileşen:", et.tolist(), " kalan:", tut_z.astype(int).tolist())

# ================================================================ 2. Sobel ve Scharr
baslik("2. Sobel ve Scharr: türev x düzgünleştirme")
print("Sobel_x = [1,2,1]^T [-1,0,1]:\n", SOBEL_X)
print("Scharr_x = [3,10,3]^T [-1,0,1]:\n", SCHARR_X)
bina = cv2.imread(str(oku("building.jpg")), cv2.IMREAD_GRAYSCALE)
bf = bina.astype(np.float64)
for ad, k, cvf in [("Sobel", SOBEL_X, lambda a, dx, dy: cv2.Sobel(a, cv2.CV_64F, dx, dy, ksize=3)),
                   ("Scharr", SCHARR_X, lambda a, dx, dy: cv2.Scharr(a, cv2.CV_64F, dx, dy))]:
    ex = np.abs(korelasyon(bf, k) - cvf(bf, 1, 0)).max()
    ey = np.abs(korelasyon(bf, k.T) - cvf(bf, 0, 1)).max()
    print(f"{ad:6s} NumPy - cv2 en büyük fark (building.jpg, {bina.shape}): x {ex:.2e}, y {ey:.2e}")


def yon_hatasi(p, w, teta):
    """Düzlem dalga exp(i w (x cos t + y sin t)). Türev [-1,0,1]/2 x düzgünleştirme [p,1-2p,p].
    gx ~ sin(u) S(v), gy ~ sin(v) S(u), S(a) = 1 - 2p + 2p cos a. Hata derece."""
    u, v = w * np.cos(teta), w * np.sin(teta)
    S = lambda a: 1 - 2 * p + 2 * p * np.cos(a)
    kest = np.arctan2(np.sin(v) * S(u), np.sin(u) * S(v))
    return np.degrees(kest - teta)


teta = np.linspace(0, np.pi / 2, 721)
P = {"merkezî fark (p=0)": 0.0, "p=1/6 ([1,4,1]/6)": 1 / 6, "Scharr (p=3/16)": 3 / 16, "Sobel (p=1/4)": 0.25}
print("en büyük |yön hatası| (derece), teta 0-90:")
print(f"  {'çekirdek':22s}" + "".join(f"  w={w:<5}" for w in (0.5, 1.0, 1.5, 2.0)))
for ad, p in P.items():
    print(f"  {ad:22s}" + "".join(f"  {np.abs(yon_hatasi(p, w, teta)).max():7.3f}" for w in (0.5, 1.0, 1.5, 2.0)))
pler = np.linspace(0, 0.3, 3001)
for w in (0.5, 1.0, 1.5, 2.0):
    hata = [np.abs(yon_hatasi(p, w, teta)).max() for p in pler]
    print(f"  w={w}: hatayı en küçükleyen p = {pler[int(np.argmin(hata))]:.4f}")
# sentetik dalga ile doğrulama (w = 1.0, teta = 30 derece)
w0, t0 = 1.0, np.radians(30)
yy, xx = np.mgrid[0:64, 0:64].astype(np.float64)
dalga = 100 + 50 * np.sin(w0 * (xx * np.cos(t0) + yy * np.sin(t0)))
for ad, k in [("merkezî fark", np.outer([0, 1, 0], TUREV)), ("Sobel", SOBEL_X), ("Scharr", SCHARR_X)]:
    gx_, gy_ = korelasyon(dalga, k), korelasyon(dalga, k.T)
    ic = (slice(8, -8), slice(8, -8))
    buyuk = np.hypot(gx_, gy_)[ic] > 0.5 * np.hypot(gx_, gy_)[ic].max()   # sıfıra yakın gradyanı atla
    aci = np.degrees(np.arctan2(gy_[ic], gx_[ic]))[buyuk]
    aci = np.where(aci < -90, aci + 180, np.where(aci > 90, aci - 180, aci))
    p_ = {"merkezî fark": 0, "Sobel": 0.25, "Scharr": 3 / 16}[ad]
    print(f"  sentetik dalga w=1, teta=30: {ad:12s} ölçülen yön = {np.median(aci):.3f}, "
          f"çözümleme = {30 + yon_hatasi(p_, w0, t0):.3f}")

# ================================================================ 3. Büyüklük ve yön
baslik("3. Gradyan büyüklüğü ve yönü (building.jpg, Sobel / 8)")
gxb, gyb = sobel(bf)
gxb, gyb = gxb / 8, gyb / 8
L2b = np.hypot(gxb, gyb)
L1b = np.abs(gxb) + np.abs(gyb)
mask = L2b > 1
oran = L1b[mask] / L2b[mask]
print(f"L1 / L2 oranı: en küçük {oran.min():.4f}, en büyük {oran.max():.4f} (kuram 1 ve sqrt2 = {np.sqrt(2):.4f}), "
      f"ortalama {oran.mean():.4f}")
yon = np.degrees(np.arctan2(gyb, gxb))[L2b > 20]
h, _ = np.histogram(np.mod(yon, 180), bins=[0, 22.5, 67.5, 112.5, 157.5, 180])
print("güçlü gradyan (> 20) yön dağılımı, 0-180 derece: yatay", h[0] + h[4], " çapraz /", h[1],
      " dikey", h[2], " çapraz \\", h[3])

# ================================================================ 4. Gauss'un türevi ve ölçek
baslik("4. Gauss'un türevi ve ölçek: gürültülü basamak kenarı")
H_, W_ = 256, 256
hbas, sn = 20.0, 10.0
basamak = np.zeros((H_, W_))
basamak[:, 128:] = hbas
gurultulu = basamak + rng.normal(0, sn, (H_, W_))
yalniz_gurultu = rng.normal(0, sn, (H_, W_))
print(f"basamak yüksekliği h = {hbas}, gürültü std = {sn}; kenar x = 127.5")
sigmalar = [1.0, 2.0, 4.0]
snr_tablo = []
for s in sigmalar:
    d, g = gauss_turev_cekirdek(s)
    # sürekli çekirdekle aynı ölçek: dG/dx'in tam katsayısı (normalleştirilmiş Gauss'un türevi)
    gx_g = ayrilabilir(gurultulu, d, g)
    gx_n = ayrilabilir(yalniz_gurultu, d, g)
    gx_temiz = ayrilabilir(basamak, d, g)
    ic = (slice(20, -20), slice(20, -20))
    std_olc = gx_n[ic].std()
    std_kur = sn * np.sqrt((d ** 2).sum() * (g ** 2).sum())        # ayrık: sigma_n * ||k||
    std_sur = sn / (np.sqrt(8 * np.pi) * s ** 2)                     # sürekli yaklaşım
    tepe = gx_temiz[128, 127:129].mean()
    tepe_sur = hbas / (np.sqrt(2 * np.pi) * s)
    # her satırda tepe konumu (parabol ile alt piksel), arama 110-146
    sat = gx_g[20:-20, 110:146]
    j = np.argmax(sat, axis=1)
    j = np.clip(j, 1, sat.shape[1] - 2)
    r_ = np.arange(sat.shape[0])
    a_, b_, c_ = sat[r_, j - 1], sat[r_, j], sat[r_, j + 1]
    konum = 110 + j + 0.5 * (a_ - c_) / (a_ - 2 * b_ + c_)
    snr_tablo.append((s, tepe / std_olc, 2 * hbas * s / sn))
    print(f"sigma={s}: gürültü std ölçülen {std_olc:.4f}, ayrık kuram {std_kur:.4f}, sürekli kuram {std_sur:.4f} | "
          f"tepe {tepe:.4f} (sürekli {tepe_sur:.4f}) | SNR ölçülen {tepe / std_olc:.2f}, kuram 2hs/sn = {2 * hbas * s / sn:.2f} | "
          f"konum ort {konum.mean():.3f}, std {konum.std():.3f} (kuram sqrt6 sn/(4h) = {np.sqrt(6) * sn / (4 * hbas):.3f})")
# iki kenar arası 4 piksel: ince çizgi
cizgi = np.zeros((64, 64))
cizgi[:, 30:34] = 20.0
for s in sigmalar:
    d, g = gauss_turev_cekirdek(s)
    prof = np.abs(ayrilabilir(cizgi, d, g)[32])
    tepeler = [x for x in range(1, 63) if prof[x] > prof[x - 1] and prof[x] >= prof[x + 1] and prof[x] > 0.1 * prof.max()]
    print(f"4 piksel genişlikte çizgi, sigma={s}: |gx| tepeleri x = {tepeler}")

# ================================================================ 5. Laplace, LoG, sıfır geçişi
baslik("5. Laplace, LoG ve sıfır geçişi")
LAP5 = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], np.float64)
print("5 noktalı Laplace NumPy - cv2.Laplacian(ksize=1) en büyük fark:",
      np.abs(korelasyon(bf, LAP5) - cv2.Laplacian(bf, cv2.CV_64F, ksize=1)).max())


def log_cekirdek(s):
    """SZ (3.26): ((x^2+y^2)/s^4 - 2/s^2) G(x,y;s), G toplamı 1; ortalaması çıkarılır (toplam 0)."""
    r = int(np.ceil(4 * s))
    y, x = np.mgrid[-r:r + 1, -r:r + 1].astype(np.float64)
    G = np.exp(-(x ** 2 + y ** 2) / (2 * s ** 2)) / (2 * np.pi * s ** 2)
    k = ((x ** 2 + y ** 2) / s ** 4 - 2 / s ** 2) * G
    return k, k.sum()


for s in (1.0, 2.0):
    k, toplam = log_cekirdek(s)
    k0 = k - k.mean()
    # LoG * I  ile  Laplace( G * I ) karşılaştırması (sürekli eşitlik; ayrıkta yaklaşık)
    xg, gg = gauss_cekirdek(s, r=int(np.ceil(4 * s)))
    lap_g = korelasyon(ayrilabilir(bf, gg, gg), LAP5)
    log_i = korelasyon(bf, k0)
    ic = (slice(20, -20), slice(20, -20))
    kor = np.corrcoef(lap_g[ic].ravel(), log_i[ic].ravel())[0, 1]
    print(f"LoG sigma={s}: boyut {k.shape}, ham toplam {toplam:.2e}, merkez {k[k.shape[0] // 2, k.shape[1] // 2]:.4f} "
          f"(kuram -1/(pi s^4) = {-1 / (np.pi * s ** 4):.4f}); Laplace(G*I) ile korelasyon {kor:.5f}")
# alt piksel sıfır geçişi: bulanık basamak, kenar x0 = 20.3
x0 = 20.3
xs = np.arange(48, dtype=np.float64)
from math import erf
prof = np.array([10 * (1 + erf((x - x0) / (np.sqrt(2) * 1.5))) for x in xs])
lap = prof[:-2] - 2 * prof[1:-1] + prof[2:]            # x = 1..46
xg_ = xs[1:-1]
i = np.nonzero((lap[:-1] > 0) & (lap[1:] <= 0))[0][0]
xi, xj, Si, Sj = xg_[i], xg_[i + 1], lap[i], lap[i + 1]
xz = (xi * Sj - xj * Si) / (Sj - Si)
print(f"bulanık basamak (sigma 1.5) gerçek kenar {x0}: işaret değişimi {xi:.0f}-{xj:.0f}, S = {Si:.4f}, {Sj:.4f}, "
      f"x_z = {xz:.4f}, hata {xz - x0:+.4f}")
# building.jpg'de LoG sıfır geçişleri
k, _ = log_cekirdek(2.0)
S = korelasyon(bf, k - k.mean())
isaret = S > 0
zc = np.zeros_like(isaret)
zc[:, :-1] |= isaret[:, :-1] != isaret[:, 1:]
zc[:-1, :] |= isaret[:-1, :] != isaret[1:, :]
egim = np.hypot(*gauss_gradyan(bf, 2.0))
zc_guclu = zc & (egim > 4.0)
print(f"LoG(sigma=2) sıfır geçişi pikseli: hepsi {zc.sum()} (%{100 * zc.mean():.1f}), "
      f"gradyan > 4 olanlar {zc_guclu.sum()} (%{100 * zc_guclu.mean():.1f})")

# ================================================================ 6. Canny
baslik("6. Canny: NumPy ve cv2.Canny")
bul = cv2.GaussianBlur(bina, (0, 0), 1.4)                # 1. adım: düzgünleştirme (uint8)
print("1. adım: cv2.GaussianBlur(sigma=1.4) -> uint8; her iki sürüm aynı girdiyi alır")
for L2 in (False, True):
    for (lo, hi) in [(50, 150), (100, 200)]:
        e_np, ara = canny_numpy(bul, lo, hi, L2=L2, adimlar=True)
        e_cv = cv2.Canny(bul, lo, hi, apertureSize=3, L2gradient=L2) > 0
        ic = (slice(2, -2), slice(2, -2))
        fark = (e_np[ic] != e_cv[ic]).sum()
        print(f"L2gradient={L2!s:5s} eşik ({lo},{hi}): NMS sonrası tepe {ara['tepe'].sum()}, aday {ara['aday'].sum()}, "
              f"güçlü {ara['guclu'].sum()}, kenar NumPy {e_np.sum()}, cv2 {e_cv.sum()}, iç bölgede farklı piksel {fark}")
e_np = canny_numpy(bul, 50, 150)
e_cv = cv2.Canny(bul, 50, 150) > 0
dt = ndimage.distance_transform_edt(~e_cv)
print(f"1 piksel toleransla NumPy kenarlarının cv2 kenarına yakınlığı: %{100 * (dt[e_np] <= 1).mean():.2f}")
# histerezisin etkisi: tek eşik
tek_yuksek = canny_numpy(bul, 150, 150)
tek_dusuk = canny_numpy(bul, 50, 50)
lab_h, nh = ndimage.label(e_np, structure=np.ones((3, 3)))
lab_d, nd = ndimage.label(tek_dusuk, structure=np.ones((3, 3)))
lab_y, ny = ndimage.label(tek_yuksek, structure=np.ones((3, 3)))
print(f"tek eşik 150: {tek_yuksek.sum()} piksel, {ny} parça | histerezis (50,150): {e_np.sum()} piksel, {nh} parça | "
      f"tek eşik 50: {tek_dusuk.sum()} piksel, {nd} parça")
# düzgünleştirmesiz Canny: gürültüye etki
gur_bina = np.clip(bf + rng.normal(0, 8, bf.shape), 0, 255).astype(np.uint8)
e_ham = canny_numpy(gur_bina, 50, 150)
e_duz = canny_numpy(cv2.GaussianBlur(gur_bina, (0, 0), 1.4), 50, 150)
print(f"gürültü std 8 eklenmiş: düzgünleştirmesiz {e_ham.sum()} kenar pikseli, sigma 1.4 ile {e_duz.sum()}")

# ================================================================ 7. Yapı tensörü, Harris, Shi-Tomasi
baslik("7a. Taylor yaklaşımı: E(du) = sum w [I(x+du) - I(x)]^2  ile  du^T M du")
# pürüzsüz analitik görüntü: Gauss ile bulanıklaştırılmış kare köşesi, köşe (40, 40), bulanıklık 3 piksel
# I(x, y) = 100 Phi((x-40)/3) Phi((y-40)/3); Phi standart normal birikimli dağılım. Kaydırma ve gradyan tam hesaplanır.
from scipy.special import ndtr


def analitik(x, y):
    return 100.0 * ndtr((x - 40) / 3) * ndtr((y - 40) / 3)


def analitik_grad(x, y):
    phi = lambda u: np.exp(-u ** 2 / 2) / np.sqrt(2 * np.pi)
    ux, uy = (x - 40) / 3, (y - 40) / 3
    return 100.0 * phi(ux) / 3 * ndtr(uy), 100.0 * ndtr(ux) * phi(uy) / 3


yy, xx = np.mgrid[35:46, 35:46].astype(np.float64)    # 11x11 kutu pencere, w = 1
I0 = analitik(xx, yy)
gxa, gya = analitik_grad(xx, yy)
Ms = np.array([[np.sum(gxa ** 2), np.sum(gxa * gya)], [np.sum(gxa * gya), np.sum(gya ** 2)]])
print("M (köşe, 11x11 pencere, analitik gradyan):\n", Ms)
print("M özdeğerleri:", np.linalg.eigvalsh(Ms))
for du in [(0.1, 0.0), (0.25, 0.0), (0.5, 0.0), (0.5, 0.5), (0.5, -0.5), (1.0, 0.0), (2.0, 0.0), (4.0, 0.0)]:
    E = np.sum((analitik(xx + du[0], yy + du[1]) - I0) ** 2)
    q = np.array(du) @ Ms @ np.array(du)
    print(f"  du = {du}: E gerçek {E:10.3f}, ikinci derece du^T M du {q:10.3f}, oran {q / E:.4f}")

baslik("7b. Özdeğerlerle düz, kenar, köşe (sentetik kare, Sobel/8, 5x5 kutu)")
kare = np.full((64, 64), 50.0)
kare[20:44, 20:44] = 150.0
Ixk, Iyk = sobel(kare)
Sk = yapi_tensoru(Ixk / 8, Iyk / 8, ("kutu", 5))
for ad, (y, x) in [("düz (8,8)", (8, 8)), ("düz (32,32)", (32, 32)), ("kenar (32,20)", (32, 20)),
                   ("kenar (20,32)", (20, 32)), ("köşe (20,20)", (20, 20)), ("köşe (43,43)", (43, 43))]:
    M = np.array([[Sk[0][y, x], Sk[1][y, x]], [Sk[1][y, x], Sk[2][y, x]]])
    l1, l2 = np.linalg.eigvalsh(M)[::-1]
    print(f"  {ad:14s} lambda1 = {l1:9.1f}  lambda2 = {l2:9.1f}  Harris = {harris(M[0, 0], M[0, 1], M[1, 1]):12.1f}  "
          f"Shi-Tomasi = {shi_tomasi(M[0, 0], M[0, 1], M[1, 1]):8.1f}")

baslik("7c. Harris: NumPy ile cv2.cornerHarris oranı (building.jpg, float32, blockSize=3, ksize=3, k=0.05)")
b32 = bina.astype(np.float32)
Ixb, Iyb = sobel(bf)
Sb = yapi_tensoru(Ixb / 8, Iyb / 8, ("kutu", 3))
R_np = harris(*Sb, k=0.05)
R_cv = cv2.cornerHarris(b32, blockSize=3, ksize=3, k=0.05).astype(np.float64)
ic = (slice(3, -3), slice(3, -3))
buyuk = np.abs(R_np[ic]) > 1e-3 * np.abs(R_np).max()
oran = R_cv[ic][buyuk] / R_np[ic][buyuk]
print(f"oran R_cv / R_numpy: medyan {np.median(oran):.6f}, en küçük {oran.min():.6f}, en büyük {oran.max():.6f}; "
      f"kuram (2/blockSize)^4 = {(2 / 3) ** 4:.6f}")
print(f"tüm görüntüde |R_cv - oran*R_np| / max|R_cv| = {np.abs(R_cv - (2 / 3) ** 4 * R_np).max() / np.abs(R_cv).max():.2e}")
R_cv8 = cv2.cornerHarris(bina, 3, 3, 0.05).astype(np.float64)
print(f"uint8 girdide ek ölçek: R_cv(uint8) / R_cv(float32) medyan = {np.median(R_cv8[ic][buyuk] / R_cv[ic][buyuk]):.4e}, "
      f"kuram 1/255^4 = {255.0 ** -4:.4e}")
ST_np = shi_tomasi(*Sb)
ST_cv = cv2.cornerMinEigenVal(b32, blockSize=3, ksize=3).astype(np.float64)
print(f"Shi-Tomasi: ST_cv / ST_numpy medyan = {np.median(ST_cv[ic][ST_np[ic] > 1] / ST_np[ic][ST_np[ic] > 1]):.6f}; "
      f"kuram (2/blockSize)^2 = {(2 / 3) ** 2:.6f}")

baslik("7d. NMS ile köşe seçimi (building.jpg)")
esik = 0.01 * R_np.max()
ham = (R_np > esik).sum()
k3, _ = nms_koseler(R_np, esik, r=1)
k5, _ = nms_koseler(R_np, esik, r=2)
print(f"R > 0.01 max: {ham} piksel | 3x3 NMS sonrası {len(k3)} köşe | 5x5 NMS sonrası {len(k5)} köşe")
tepe_cv = (R_cv == ndimage.maximum_filter(R_cv, 3, mode="nearest")) & (R_cv > 0.01 * R_cv.max())
print(f"aynı kural cv2.cornerHarris yanıtında: {tepe_cv.sum()} köşe; NumPy ile ortak {len(kume(k3) & kume(np.argwhere(tepe_cv)[:, ::-1]))}")

baslik("7e. Değişmezlik: tekrarlanabilirlik (SZ: 1.5 piksel içinde bulunma oranı)")


def harris_noktalari(img, n=300, sd=1.0, si=2.0, k=0.05):
    Ix, Iy = gauss_gradyan(img, sd)
    R = harris(*yapi_tensoru(Ix, Iy, ("gauss", si)), k=k)
    R[:12, :] = R[-12:, :] = R[:, :12] = R[:, -12:] = -np.inf     # kenar şeridini at
    nok, skor = nms_koseler(R, 0.0, r=2)
    return en_guclu(nok, skor, n), R


def tekrarlanabilirlik(nA, nB, donustur, sekilB, tol=1.5, pay=15):
    """A noktalarını B'ye taşı; B içinde kalanlardan B noktasına tol içinde olanların oranı."""
    p = donustur(nA.astype(np.float64))
    hB, wB = sekilB
    icte = (p[:, 0] > pay) & (p[:, 0] < wB - pay) & (p[:, 1] > pay) & (p[:, 1] < hB - pay)
    p = p[icte]
    if len(p) == 0:
        return 0.0, 0
    d = np.sqrt(((p[:, None, :] - nB[None, :, :].astype(np.float64)) ** 2).sum(-1)).min(1)
    return (d <= tol).mean(), len(p)


A = bf
nA, RA = harris_noktalari(A)
hA, wA = A.shape
# dönme 90 derece: (x, y) -> (y, W-1-x)  [np.rot90 saat yönünün tersine]
B = np.rot90(A).copy()
nB, _ = harris_noktalari(B)
r, n = tekrarlanabilirlik(nA, nB, lambda p: np.stack([p[:, 1], wA - 1 - p[:, 0]], 1), B.shape)
print(f"dönme 90 derece:            tekrarlanabilirlik {r:.3f} ({n} nokta)")
for aci in (30.0, 45.0):
    Mr = cv2.getRotationMatrix2D(((wA - 1) / 2, (hA - 1) / 2), aci, 1.0)
    B = cv2.warpAffine(A.astype(np.float32), Mr, (wA, hA), flags=cv2.INTER_CUBIC).astype(np.float64)
    nB, _ = harris_noktalari(B)
    gecerli = cv2.warpAffine(np.ones_like(A, np.float32), Mr, (wA, hA), flags=cv2.INTER_NEAREST) > 0
    gecerli = ndimage.binary_erosion(gecerli, iterations=15)
    nB = nB[gecerli[nB[:, 1], nB[:, 0]]]
    tA = lambda p, Mr=Mr: p @ Mr[:, :2].T + Mr[:, 2]
    pA = tA(nA.astype(np.float64))
    xi_, yi_ = np.round(pA).astype(int).T
    ok = (xi_ >= 0) & (xi_ < wA) & (yi_ >= 0) & (yi_ < hA)
    ok[ok] = gecerli[yi_[ok], xi_[ok]]
    r, n = tekrarlanabilirlik(nA[ok], nB, tA, B.shape)
    print(f"dönme {aci:.0f} derece:            tekrarlanabilirlik {r:.3f} ({n} nokta)")
# ışık: afin a I + b
a_, b_ = 0.6, 30.0
B = a_ * A + b_
nB, RB = harris_noktalari(B)
r, n = tekrarlanabilirlik(nA, nB, lambda p: p, B.shape)
ic = (slice(12, -12), slice(12, -12))
sec = np.abs(RA[ic]) > 1e-3 * np.abs(RA[ic]).max()
print(f"ışık 0.6 I + 30:            tekrarlanabilirlik {r:.3f}; R_B / R_A medyan {np.median(RB[ic][sec] / RA[ic][sec]):.6f} "
      f"(kuram a^4 = {a_ ** 4:.6f})")
T_mutlak = 0.01 * RA[ic].max()
print(f"  mutlak eşik (0.01 max R_A) ile köşe sayısı: A {len(nms_koseler(RA, T_mutlak, 2)[0])}, "
      f"B {len(nms_koseler(RB, T_mutlak, 2)[0])}; göreli eşik (0.01 max R_B) ile B {len(nms_koseler(RB, 0.01 * RB[ic].max(), 2)[0])}")
B = 255.0 * (A / 255.0) ** 0.5
nB, _ = harris_noktalari(B)
r, n = tekrarlanabilirlik(nA, nB, lambda p: p, B.shape)
print(f"ışık gama 0.5 (doğrusal değil): tekrarlanabilirlik {r:.3f}")
for olcek in (0.5, 0.75, 1.5):
    B = cv2.resize(A.astype(np.float32), None, fx=olcek, fy=olcek,
                   interpolation=cv2.INTER_AREA if olcek < 1 else cv2.INTER_CUBIC).astype(np.float64)
    nB, _ = harris_noktalari(B)                     # iki görüntüde aynı N = 300
    r, n = tekrarlanabilirlik(nA, nB, lambda p, o=olcek: (p + 0.5) * o - 0.5, B.shape)
    print(f"ölçek {olcek} (aynı sigma):      tekrarlanabilirlik {r:.3f} ({n} nokta)")
for olcek in (0.5, 0.75, 1.5):
    B = cv2.resize(A.astype(np.float32), None, fx=olcek, fy=olcek,
                   interpolation=cv2.INTER_AREA if olcek < 1 else cv2.INTER_CUBIC).astype(np.float64)
    nB, _ = harris_noktalari(B, sd=1.0 * olcek, si=2.0 * olcek)
    r, n = tekrarlanabilirlik(nA, nB, lambda p, o=olcek: (p + 0.5) * o - 0.5, B.shape)
    print(f"ölçek {olcek} (sigma da ölçekli): tekrarlanabilirlik {r:.3f} ({n} nokta)")

# ================================================================ 8. FAST
baslik("8. FAST: NumPy ile 16 piksellik çember testi, cv2.FastFeatureDetector ile karşılaştırma")
for t in (10, 20, 40):
    n_np, _ = fast_numpy(bina, t, nms=False)
    n_cv, _ = cv_fast(bina, t, nms=False)
    m_np, _ = fast_numpy(bina, t, nms=True)
    m_cv, _ = cv_fast(bina, t, nms=True)
    print(f"t={t}: NMS yok -> NumPy {len(n_np)}, cv2 {len(n_cv)}, ortak {len(kume(n_np) & kume(n_cv))} | "
          f"NMS var -> NumPy {len(m_np)}, cv2 {len(m_cv)}, ortak {len(kume(m_np) & kume(m_cv))}")
_, kp = cv_fast(bina, 20, nms=True)
m_np, sk_np = fast_numpy(bina, 20, nms=True)
skor_np = {tuple(p): s for p, s in zip(m_np.tolist(), sk_np.tolist())}
esit = sum(1 for k in kp if skor_np.get((round(k.pt[0]), round(k.pt[1]))) == int(k.response))
print(f"t=20 NMS: skor eşitliği {esit} / {len(kp)}")
# hızlı ön test: pusula pikselleri 0, 4, 8, 12 (1, 5, 9, 13 numaralı)
d = cember_farklari(bina)
t = 20
pus = d[[0, 4, 8, 12]]
on_gecer = ((pus > t).sum(0) >= 2) | ((pus < -t).sum(0) >= 2)
kose = ardisik_en_az(d > t) | ardisik_en_az(d < -t)
print(f"ön test (4 pusula pikselinden en az 2'si aynı yönde): geçen %{100 * on_gecer.mean():.1f}, "
      f"köşe olup ön testi geçemeyen {int((kose & ~on_gecer).sum())}")
on12 = ((pus > t).sum(0) >= 3) | ((pus < -t).sum(0) >= 3)
kose12 = ardisik_en_az(d > t, 12) | ardisik_en_az(d < -t, 12)
print(f"n=12 için ön test (en az 3'ü): geçen %{100 * on12.mean():.1f}, FAST-12 köşesi {int(kose12.sum())}, "
      f"ön testi geçemeyen köşe {int((kose12 & ~on12).sum())}")
# dönme altında FAST: 90 derece
nA_f, _ = fast_numpy(bina, 20)
nB_f, _ = fast_numpy(np.rot90(bina).copy(), 20)
r, n = tekrarlanabilirlik(nA_f, nB_f, lambda p: np.stack([p[:, 1], wA - 1 - p[:, 0]], 1), (wA, hA))
print(f"FAST t=20, dönme 90 derece: tekrarlanabilirlik {r:.3f} ({n} nokta)")

# ================================================================ 9. Kamera karesi: sayı ve süre
baslik("9. Kamera karesi yerine vtest.avi ilk karesi: köşe sayısı ve süre")
cap = cv2.VideoCapture(str(oku("vtest.avi")))
ok, kare_bgr = cap.read()
cap.release()
gri = cv2.cvtColor(kare_bgr, cv2.COLOR_BGR2GRAY)
gri32 = gri.astype(np.float32)
print(f"kare {gri.shape}, cv2 iş parçacığı {cv2.getNumThreads()}, ölçüm: 3 ısınma + 30 tekrar (NumPy: 2 + 20), medyan / p95")
fast_det = cv2.FastFeatureDetector_create(20, True, cv2.FAST_FEATURE_DETECTOR_TYPE_9_16)


def harris_cv_sec():
    R = cv2.cornerHarris(gri32, 3, 3, 0.05)
    return nms_koseler(R, 0.01 * R.max(), 1)[0]


def harris_np_sec():
    Ix, Iy = sobel(gri)
    R = harris(*yapi_tensoru(Ix / 8, Iy / 8, ("kutu", 3)), 0.05)
    return nms_koseler(R, 0.01 * R.max(), 1)[0]


islemler = [
    ("cv2.Sobel x ve y", lambda: (cv2.Sobel(gri, cv2.CV_16S, 1, 0), cv2.Sobel(gri, cv2.CV_16S, 0, 1)), None, True),
    ("cv2.Canny (50,150)", lambda: cv2.Canny(gri, 50, 150), lambda r: int((r > 0).sum()), True),
    ("cv2.cornerHarris (yanıt)", lambda: cv2.cornerHarris(gri32, 3, 3, 0.05), None, True),
    ("cv2.cornerHarris + NMS", harris_cv_sec, len, True),
    ("cv2.goodFeaturesToTrack", lambda: cv2.goodFeaturesToTrack(gri, 0, 0.01, 1), len, True),
    ("cv2.FAST t=20 NMS", lambda: fast_det.detect(gri), len, True),
    ("NumPy Sobel x ve y", lambda: sobel(gri), None, False),
    ("NumPy Canny (50,150)", lambda: canny_numpy(gri, 50, 150), lambda r: int(r.sum()), False),
    ("NumPy Harris + NMS", harris_np_sec, len, False),
    ("NumPy FAST t=20 NMS", lambda: fast_numpy(gri, 20)[0], len, False),
]
sureler = {}
for ad, f, say, hizli in islemler:
    med, p95 = ms_olc(f, *((3, 30) if hizli else (2, 20)))
    sureler[ad] = med
    sonuc = f()
    s = "" if say is None else f"{say(sonuc):6d}"
    print(f"  {ad:26s} medyan {med:8.2f} ms   p95 {p95:8.2f} ms   sayı {s}")
print(f"25 FPS kare bütçesi 40 ms; cv2.FAST bütçenin %{100 * sureler['cv2.FAST t=20 NMS'] / 40:.2f}'i, "
      f"cv2.cornerHarris + NMS %{100 * sureler['cv2.cornerHarris + NMS'] / 40:.1f}'i")

# ================================================================ şekiller
kesit = (slice(60, 360), slice(250, 650))
gxs_, gys_ = sobel(bf)
fig, ax = plt.subplots(2, 3, figsize=(13, 6.6))
for a in ax.ravel():
    a.axis("off")
ax[0, 0].imshow(bina[kesit], cmap="gray"); ax[0, 0].set_title("building.jpg (kesit)")
ax[0, 1].imshow(np.hypot(gxs_, gys_)[kesit] / 8, cmap="magma"); ax[0, 1].set_title("|∇I| (Sobel / 8)")
ax[0, 2].imshow(zc_guclu[kesit], cmap="gray_r"); ax[0, 2].set_title("LoG σ=2 sıfır geçişi (gradyan > 4)")
ax[1, 0].imshow(e_np[kesit], cmap="gray_r"); ax[1, 0].set_title("Canny NumPy (σ=1,4; 50/150)")
ax[1, 1].imshow(e_cv[kesit], cmap="gray_r"); ax[1, 1].set_title("cv2.Canny (aynı girdi)")
ax[1, 2].imshow(tek_yuksek[kesit], cmap="gray_r"); ax[1, 2].set_title("tek eşik 150 (histerezis yok)")
plt.tight_layout()
plt.savefig(CIKTI / "0006_kenarlar.png", dpi=90)
plt.close()

fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
for ad, p in P.items():
    ax[0].plot(np.degrees(teta), yon_hatasi(p, 1.5, teta), label=ad)
ax[0].axhline(0, color="gray", lw=0.6)
ax[0].set_xlabel("gerçek yön θ (derece)"); ax[0].set_ylabel("yön hatası (derece)")
ax[0].set_title("Düzlem dalga, ω = 1,5 rad/piksel"); ax[0].legend(fontsize=8)
ss = np.array([r[0] for r in snr_tablo])
ax[1].plot(ss, [r[1] for r in snr_tablo], "o", label="ölçülen")
sg = np.linspace(0.8, 4.2, 50)
ax[1].plot(sg, 2 * hbas * sg / sn, "-", label="kuram 2hσ/σₙ")
ax[1].set_xlabel("σ (piksel)"); ax[1].set_ylabel("SNR"); ax[1].set_title("Gauss türevi: SNR σ ile doğrusal artar")
ax[1].legend()
plt.tight_layout()
plt.savefig(CIKTI / "0006_yon_ve_olcek.png", dpi=90)
plt.close()

Ixg, Iyg = sobel(gri)
Sg = yapi_tensoru(Ixg / 8, Iyg / 8, ("kutu", 3))
Rg = harris(*Sg, 0.05)
kh = nms_koseler(Rg, 0.01 * Rg.max(), 1)[0]
st = cv2.goodFeaturesToTrack(gri, 300, 0.01, 7).reshape(-1, 2)
kf = fast_det.detect(gri)
fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
for a in ax:
    a.imshow(gri, cmap="gray"); a.axis("off")
ax[0].plot(kh[:, 0], kh[:, 1], "r+", ms=5); ax[0].set_title(f"Harris NumPy + 3×3 NMS: {len(kh)}")
ax[1].plot(st[:, 0], st[:, 1], "c+", ms=5); ax[1].set_title(f"Shi-Tomasi (goodFeaturesToTrack, en çok 300): {len(st)}")
pf = np.array([k.pt for k in kf])
ax[2].plot(pf[:, 0], pf[:, 1], "y.", ms=2); ax[2].set_title(f"FAST-9 t=20 NMS: {len(kf)}")
plt.tight_layout()
plt.savefig(CIKTI / "0006_koseler.png", dpi=80)
plt.close()
print("\nPNG:", ", ".join(p.name for p in sorted(CIKTI.glob("0006_*.png"))))
