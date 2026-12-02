"""Ders 0012 — Homografi, DLT ve düzlem tabanlı eşleme.

Bölümler:
  1. Elle örnek: 4 nokta, A matrisi, SVD ile DLT, Hartley normalleştirmesi
  2. Homografinin iki geçerli durumu: düzlem sahne H = K(R - t n^T/d)K^-1 ve saf dönme H = K R K^-1;
     düzlem dışı noktada paralaks hatası
  3. Normalleştirme ve koşul sayısı: ham ve normalleştirilmiş DLT, cebirsel / geometrik /
     simetrik aktarım hatası, doğrusal olmayan iyileştirme, cv2.findHomography ile karşılaştırma
  4. Dejenere durum: üçü doğrusal dört nokta
  5. RANSAC + DLT: box.png -> box_in_scene.png (SIFT), iç değerlerle yeniden kestirim,
     cv2.findHomography (RANSAC, USAC_MAGSAC) ile karşılaştırma
  6. warpPerspective: NumPy ile ters eşleme, cv2 ile karşılaştırma, ileri eşlemede delikler
  7. Zemin düzlemi: left01.jpg satranç tahtasında pikselden metreye ve kuşbakışı
  8. Araç hızı ölçümü (sentetik trafik kamerası) ve tavan noktasının yanıltması
  9. Panorama: saf dönme ile sentetik görünümler, homografi zinciri ve hata birikimi
Bu derste kamera karesi yerine OpenCV örnek görüntüleri (box, box_in_scene, left01, building) ve
sentetik veri kullanılır. Yalnız CPU, birkaç saniye. Tohum sabit.
"""
import math
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")                      # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
from scipy.optimize import least_squares

KOK = Path(__file__).resolve().parent
CIKTI = KOK / "cikti"
CIKTI.mkdir(exist_ok=True)
VERI = KOK.parent / "veri" / "opencv"
rng = np.random.default_rng(0)             # tohum sabit
cv2.setRNGSeed(0)                          # OpenCV RANSAC örneklemesi için
np.set_printoptions(precision=6, suppress=True, linewidth=120)
T0 = time.perf_counter()


def oku(ad, renk=cv2.IMREAD_COLOR):
    yol = VERI / ad
    if not yol.exists():
        raise SystemExit(f"{yol} yok. İndir: https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/{ad}")
    return cv2.imread(str(yol), renk)


def baslik(s):
    print(f"\n=== {s} ===")


def denetle(ad, deger, esik):
    """Sayısal denetim: deger < esik ise GEÇTİ."""
    print(f"  denetim: {ad} = {deger:.3e}  eşik {esik:.0e}  -> {'GEÇTİ' if deger < esik else 'KALDI'}")


# ---------------------------------------------------------------- temel işlevler
def homojen(p):
    """(N, 2) -> (N, 3): sona 1 ekle."""
    return np.hstack([p, np.ones((len(p), 1))])


def uygula(H, p):
    """x' ~ H x; (N, 2) noktaya uygula ve son bileşene böl."""
    q = homojen(p) @ H.T                   # satır vektörlerinde H x = x^T H^T
    return q[:, :2] / q[:, 2:3]


def dlt_matrisi(x, xp):
    """Her eşleşme için iki satır (ders, Bölüm 4):
       [x y 1 0 0 0 -u x -u y -u] h = 0
       [0 0 0 x y 1 -v x -v y -v] h = 0"""
    N = len(x)
    A = np.zeros((2 * N, 9))
    X, Y = x[:, 0], x[:, 1]
    u, v = xp[:, 0], xp[:, 1]
    A[0::2, 0], A[0::2, 1], A[0::2, 2] = X, Y, 1
    A[0::2, 6], A[0::2, 7], A[0::2, 8] = -u * X, -u * Y, -u
    A[1::2, 3], A[1::2, 4], A[1::2, 5] = X, Y, 1
    A[1::2, 6], A[1::2, 7], A[1::2, 8] = -v * X, -v * Y, -v
    return A


def dlt(x, xp):
    """Ham DLT: ||h|| = 1 altında ||A h|| en küçük -> V'nin son sütunu."""
    A = dlt_matrisi(x, xp)
    _, s, Vt = np.linalg.svd(A)
    H = Vt[-1].reshape(3, 3)
    return H / H[2, 2], s


def hartley_T(p):
    """Ağırlık merkezi orijine, ortalama uzaklık sqrt(2)."""
    m = p.mean(axis=0)
    d = np.sqrt(((p - m) ** 2).sum(axis=1)).mean()
    s = math.sqrt(2) / d
    return np.array([[s, 0, -s * m[0]], [0, s, -s * m[1]], [0, 0, 1.0]])


def dlt_norm(x, xp):
    """Normalleştirilmiş DLT: H = T'^-1 Ĥ T."""
    T, Tp = hartley_T(x), hartley_T(xp)
    Hh, s = dlt(uygula(T, x), uygula(Tp, xp))
    H = np.linalg.inv(Tp) @ Hh @ T
    return H / H[2, 2], s


def hata_cebirsel(H, x, xp):
    """||A h||, ||h|| = 1 ölçeğinde (cebirsel hata)."""
    h = H.ravel() / np.linalg.norm(H)
    return np.linalg.norm(dlt_matrisi(x, xp) @ h)


def hata_aktarim(H, x, xp):
    """Tek yönlü aktarım hatası: her nokta için d(x', Hx)^2."""
    return ((uygula(H, x) - xp) ** 2).sum(axis=1)


def hata_simetrik(H, x, xp):
    """Simetrik aktarım hatası: d(x, H^-1 x')^2 + d(x', H x)^2."""
    return hata_aktarim(np.linalg.inv(H), xp, x) + hata_aktarim(H, x, xp)


def iyilestir(H0, x, xp):
    """Simetrik aktarım hatasını Levenberg-Marquardt ile en küçükle (8 parametre, h33 = 1)."""
    def artik(h8):
        H = np.append(h8, 1.0).reshape(3, 3)
        return np.concatenate([(uygula(H, x) - xp).ravel(),
                               (uygula(np.linalg.inv(H), xp) - x).ravel()])
    r = least_squares(artik, (H0 / H0[2, 2]).ravel()[:8], method="lm")
    return np.append(r.x, 1.0).reshape(3, 3)


def kose_farki(H1, H2, w, h):
    """Görüntünün dört köşesinin iki H altındaki görüntüleri arasındaki en büyük fark (piksel)."""
    k = np.array([[0, 0], [w, 0], [w, h], [0, h]], float)
    return np.abs(uygula(H1, k) - uygula(H2, k)).max()


def dejenere(p, esik=1e-2):
    """Dört noktadan herhangi üçü (neredeyse) doğrusal mı?
    |a x b| = |a| |b| sin(açı); sin(açı) <= esik ise (yaklaşık 0,57 derece) doğrusal say."""
    for i, j, k in [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)]:
        a, b = p[j] - p[i], p[k] - p[i]
        if abs(a[0] * b[1] - a[1] * b[0]) <= esik * np.linalg.norm(a) * np.linalg.norm(b):
            return True
    return False


def ransac_H(x, xp, esik=3.0, p=0.999, maks=2000, rng=rng):
    """4 noktalı RANSAC + normalleştirilmiş DLT; uyarlamalı yineleme; iç değerlerle yeniden kestirim."""
    N = len(x)
    en_iyi, en_say, gerek, i, atlanan = None, 0, maks, 0, 0
    while i < gerek:
        i += 1
        idx = rng.choice(N, 4, replace=False)
        if dejenere(x[idx]) or dejenere(xp[idx]):
            atlanan += 1
            continue
        H, _ = dlt_norm(x[idx], xp[idx])
        ic = hata_aktarim(H, x, xp) < esik ** 2
        if ic.sum() > en_say:
            en_iyi, en_say = ic, ic.sum()
            w = en_say / N
            gerek = min(maks, math.ceil(math.log(1 - p) / math.log(1 - w ** 4))) if w < 1 else 1
    H, _ = dlt_norm(x[en_iyi], xp[en_iyi])        # iç değerlerle yeniden kestirim
    ic2 = hata_aktarim(H, x, xp) < esik ** 2       # yeni H ile iç değerleri yeniden say
    H, _ = dlt_norm(x[ic2], xp[ic2])
    return H, ic2, i, atlanan, en_say


def kamera_dondur(yaw=0.0, pitch=0.0, roll=0.0):
    """Ry(yaw) Rx(pitch) Rz(roll), derece."""
    a, b, c = np.deg2rad([yaw, pitch, roll])
    Ry = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
    Rx = np.array([[1, 0, 0], [0, math.cos(b), -math.sin(b)], [0, math.sin(b), math.cos(b)]])
    Rz = np.array([[math.cos(c), -math.sin(c), 0], [math.sin(c), math.cos(c), 0], [0, 0, 1]])
    return Ry @ Rx @ Rz


def izdusum(K, R, t, X):
    Xc = X @ R.T + t
    q = Xc @ K.T
    return q[:, :2] / q[:, 2:3], Xc[:, 2]


def sift_eslesme(g1, g2, oran=0.75):
    sift = cv2.SIFT_create()
    k1, d1 = sift.detectAndCompute(g1, None)
    k2, d2 = sift.detectAndCompute(g2, None)
    es = cv2.BFMatcher(cv2.NORM_L2).knnMatch(d1, d2, k=2)
    iyi = [m for m, n in es if m.distance < oran * n.distance]
    x = np.float64([k1[m.queryIdx].pt for m in iyi])
    xp = np.float64([k2[m.trainIdx].pt for m in iyi])
    return x, xp, len(k1), len(k2), len(es)


# ================================================================ 1. Elle örnek
baslik("1. Elle örnek: dört nokta ve DLT")
H_gercek = np.array([[2.0, 0, 1], [0, 2, 0], [1, 0, 1]])
x4 = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
xp4 = uygula(H_gercek, x4)
print("x  =", x4.tolist())
print("x' = H x =", xp4.tolist())
A4 = dlt_matrisi(x4, xp4)
print("A (8x9) =\n", A4 + 0.0)                # + 0.0: -0 yazımını 0 yapar
h_g = H_gercek.ravel()
print("A h (gerçek h ile) =", A4 @ h_g)
H_dlt, s4 = dlt(x4, xp4)
print("tekil değerler =", s4)
print("V'nin son sütunu (||h|| = 1) =", np.round(np.linalg.svd(A4)[2][-1], 12) + 0.0)
print("h33'e bölünmüş H =\n", np.round(H_dlt, 12) + 0.0)
print("beşinci nokta (0.5, 0.5) ->", uygula(H_dlt, np.array([[0.5, 0.5]]))[0])
# çapraz çarpım biçimi: üç denklemden üçüncüsü ilk ikisinin birleşimi
xh, xph = np.array([1.0, 1, 1]), np.array([1.5, 1, 1])
Hx = H_gercek @ xh
print("H (1,1,1) =", Hx, " x' x Hx =", np.cross(xph, Hx))
T, Tp = hartley_T(x4), hartley_T(xp4)
print("T =\n", T)
print("T x =", uygula(T, x4).tolist())
print("x' ağırlık merkezi =", xp4.mean(0), " uzaklıklar =", np.sqrt(((xp4 - xp4.mean(0)) ** 2).sum(1)))
print("T' =\n", Tp)
print("T' x' =\n", uygula(Tp, xp4))
H_n, s4n = dlt_norm(x4, xp4)
print("normalleştirilmiş DLT H =\n", np.round(H_n, 12) + 0.0)
print("|H_norm - H_gerçek| max =", np.abs(H_n - H_gercek).max())
denetle("|H_dlt - H_gerçek| ve |H_norm - H_gerçek| büyüğü",
        max(np.abs(H_dlt - H_gercek).max(), np.abs(H_n - H_gercek).max()), 1e-9)
# gürültülü bir nokta için hatalar
x5 = np.array([[0.5, 0.5]]); xp5 = np.array([[1.4, 0.6]])
print("gürültülü çift (0.5,0.5)->(1.4,0.6): aktarım d^2 =", hata_aktarim(H_gercek, x5, xp5),
      " simetrik =", hata_simetrik(H_gercek, x5, xp5))
print("H^-1 (1.4, 0.6) =", uygula(np.linalg.inv(H_gercek), xp5)[0])
r5 = dlt_matrisi(x5, xp5) @ h_g
print("cebirsel artık (h33 = 1 ölçeğinde) =", r5, " w = h3^T x =", H_gercek[2] @ [0.5, 0.5, 1])

# ================================================================ 2. İki geçerli durum
baslik("2. Düzlem sahne ve saf dönme")
K = np.array([[800.0, 0, 640], [0, 800, 360], [0, 0, 1]])
R = kamera_dondur(yaw=10, pitch=-5, roll=2)
t = np.array([-1.0, 0.2, 0.3])
n = np.array([0.0, -0.6, -0.8]); n /= np.linalg.norm(n)   # düzlem: n^T X + d = 0 (kamera 1 koordinatı)
d = 5.0
H_duz = K @ (R - np.outer(t, n) / d) @ np.linalg.inv(K)
# düzlem üstünde rastgele noktalar: X = X0 + a e1 + b e2, n^T X0 = -d
X0 = -d * n
e1 = np.cross(n, [1.0, 0, 0]); e1 /= np.linalg.norm(e1)
e2 = np.cross(n, e1)
ab = rng.uniform(-2, 2, (200, 2))
Xp = X0 + ab[:, :1] * e1 + ab[:, 1:] * e2
print("düzlem denklemi artığı max |n^T X + d| =", np.abs(Xp @ n + d).max())
x1, z1 = izdusum(K, np.eye(3), np.zeros(3), Xp)
x2, z2 = izdusum(K, R, t, Xp)
print("bütün noktalar iki kameranın önünde:", bool((z1 > 0).all() and (z2 > 0).all()))
print("düzlem: max |H x1 - x2| =", np.abs(uygula(H_duz, x1) - x2).max(), "piksel")
H_yanlis = K @ (R + np.outer(t, n) / d) @ np.linalg.inv(K)
print("işaret ters (R + t n^T/d): max hata =", np.abs(uygula(H_yanlis, x1) - x2).max(), "piksel")
# saf dönme: herhangi derinlik
Xr = np.column_stack([rng.uniform(-3, 3, 200), rng.uniform(-2, 2, 200), rng.uniform(2, 50, 200)])
x1r, _ = izdusum(K, np.eye(3), np.zeros(3), Xr)
x2r, zr = izdusum(K, R, np.zeros(3), Xr)
H_don = K @ R @ np.linalg.inv(K)
print("saf dönme (derinlik 2-50 m): max |K R K^-1 x1 - x2| =", np.abs(uygula(H_don, x1r) - x2r).max(), "piksel")
denetle("düzlem ve saf dönme aktarımının büyüğü (piksel)",
        max(np.abs(uygula(H_duz, x1) - x2).max(), np.abs(uygula(H_don, x1r) - x2r).max()), 1e-9)
# öteleme varken düzlem dışı nokta: paralaks
print("düzlemden yükseklik (m) -> aktarım hatası (piksel), öteleme |t| = %.3f m" % np.linalg.norm(t))
for yuk in [0.0, 0.05, 0.2, 0.5, 1.0]:
    Xy = Xp + yuk * n                       # n düzlemden kameraya doğru gösterir: n^T 0 + d = d > 0
    a1, _ = izdusum(K, np.eye(3), np.zeros(3), Xy)
    a2, _ = izdusum(K, R, t, Xy)
    e = np.sqrt(hata_aktarim(H_duz, a1, a2))
    print(f"  yükseklik {yuk:4.2f}: ortalama {e.mean():8.3f}  en büyük {e.max():8.3f}")
print("aynı noktalarda t -> t/10 (küçük taban çizgisi), yükseklik 0.5 m:")
H_k = K @ (R - np.outer(t / 10, n) / d) @ np.linalg.inv(K)
Xy = Xp + 0.5 * n
a1, _ = izdusum(K, np.eye(3), np.zeros(3), Xy)
a2, _ = izdusum(K, R, t / 10, Xy)
print("  ortalama hata =", np.sqrt(hata_aktarim(H_k, a1, a2)).mean(), "piksel")

# ================================================================ 3. Normalleştirme ve koşul sayısı
baslik("3. Normalleştirme, koşul sayısı ve hata türleri")
H_s = np.array([[0.9, 0.05, 30], [-0.08, 1.1, 20], [2e-4, 1e-4, 1.0]])
izgara = np.stack(np.meshgrid(np.linspace(0, 1280, 9), np.linspace(0, 720, 6)), -1).reshape(-1, 2)
sonuc = {"ham": [], "norm": [], "norm+LM": [], "cv2 (0)": []}
kosul = {"ham": [], "norm": []}
cebir = {"ham": [], "norm": []}
NS = 300
sigma = 1.0
for deneme in range(NS):
    xa = rng.uniform([0, 0], [1280, 720], (20, 2))
    xb = uygula(H_s, xa) + rng.normal(0, sigma, (20, 2))
    Hh, sh = dlt(xa, xb)
    Hn, sn = dlt_norm(xa, xb)
    T_, Tp_ = hartley_T(xa), hartley_T(xb)
    sn_hat = np.linalg.svd(dlt_matrisi(uygula(T_, xa), uygula(Tp_, xb)), compute_uv=False)
    kosul["ham"].append(sh[0] / sh[-2]); kosul["norm"].append(sn_hat[0] / sn_hat[-2])
    Hl = iyilestir(Hn, xa, xb)
    Hc, _ = cv2.findHomography(xa, xb, 0)
    for ad, H_ in [("ham", Hh), ("norm", Hn), ("norm+LM", Hl), ("cv2 (0)", Hc)]:
        sonuc[ad].append(np.sqrt(hata_aktarim(H_, izgara, uygula(H_s, izgara)).mean()))
    if deneme == 0:
        print("ilk deneme, aynı 20 eşleşmede (ölçüm verisi) hatalar:")
        print(f"  {'yöntem':8s} {'cebirsel':>12s} {'aktarım RMS':>12s} {'simetrik RMS':>13s}")
        for ad, H_ in [("ham", Hh), ("norm", Hn), ("norm+LM", Hl), ("cv2 (0)", Hc)]:
            print(f"  {ad:8s} {hata_cebirsel(H_, xa, xb):12.6f} "
                  f"{np.sqrt(hata_aktarim(H_, xa, xb).mean()):12.4f} {np.sqrt(hata_simetrik(H_, xa, xb).mean()):13.4f}")
print(f"{NS} deneme, 20 nokta, gürültü sigma = {sigma} piksel, 1280x720:")
print("  koşul sayısı s1/s8 (A):  ham medyan %.3e   normalleştirilmiş medyan %.1f" %
      (np.median(kosul["ham"]), np.median(kosul["norm"])))
for ad in sonuc:
    e = np.array(sonuc[ad])
    print(f"  {ad:8s} gerçek H'ye göre ızgara RMS: medyan {np.median(e):.4f}  ortalama {e.mean():.4f}  en büyük {e.max():.4f} piksel")
print("  ham / norm medyan oranı = %.2f" % (np.median(sonuc["ham"]) / np.median(sonuc["norm"])))
# gürültü düzeyine göre (grafik için)
sig_list = [0.25, 0.5, 1, 2, 4]
graf = {"ham": [], "norm": [], "norm+LM": []}
for sg in sig_list:
    tmp = {k: [] for k in graf}
    for _ in range(100):
        xa = rng.uniform([0, 0], [1280, 720], (20, 2))
        xb = uygula(H_s, xa) + rng.normal(0, sg, (20, 2))
        Hn = dlt_norm(xa, xb)[0]
        for ad, H_ in [("ham", dlt(xa, xb)[0]), ("norm", Hn), ("norm+LM", iyilestir(Hn, xa, xb))]:
            tmp[ad].append(np.sqrt(hata_aktarim(H_, izgara, uygula(H_s, izgara)).mean()))
    for k in graf:
        graf[k].append(np.median(tmp[k]))
print("gürültüye göre medyan ızgara RMS (piksel):")
for i, sg in enumerate(sig_list):
    print(f"  sigma {sg:4.2f}: ham {graf['ham'][i]:.4f}  norm {graf['norm'][i]:.4f}  norm+LM {graf['norm+LM'][i]:.4f}")

# ================================================================ 4. Dejenere durum
baslik("4. Dejenere durum: üçü doğrusal dört nokta")
xd = np.array([[0, 0], [1, 0], [2, 0], [0, 1]], float)   # ilk üçü y = 0 doğrusunda
xpd = uygula(H_gercek, xd)
sd = np.linalg.svd(dlt_matrisi(xd, xpd), compute_uv=False)
print("x =", xd.tolist(), " x' =", xpd.tolist())
print("tekil değerler =", sd)
print("rütbe (eşik 1e-10 * s1) =", int((sd > 1e-10 * sd[0]).sum()), " (iyi durumda 8)")
print("dejenere() testi:", dejenere(xd), " iyi dörtlü için:", dejenere(x4))
Hcd, _ = cv2.findHomography(xd, xpd, 0)
print("cv2.findHomography sonucu:", None if Hcd is None else Hcd.round(4).tolist())
# 4 noktadaki hata 0 olsa da başka noktada yanlış olabilir
if Hcd is not None:
    print("cv2 sonucu 4 noktada max hata =", np.abs(uygula(Hcd, xd) - xpd).max(),
          " (0.5, 0.5) noktasında gerçek =", uygula(H_gercek, np.array([[0.5, 0.5]]))[0],
          " cv2 =", uygula(Hcd, np.array([[0.5, 0.5]]))[0])

# ================================================================ 5. RANSAC + DLT
baslik("5. RANSAC + DLT: box.png -> box_in_scene.png")
g1 = oku("box.png", cv2.IMREAD_GRAYSCALE)
g2 = oku("box_in_scene.png", cv2.IMREAD_GRAYSCALE)
x, xp, n1, n2, nes = sift_eslesme(g1, g2)
print(f"SIFT nokta: {n1} / {n2}; oran testi (0.75) sonrası eşleşme: {len(x)}")
t1 = time.perf_counter()
H_r, ic, yineleme, atlanan, ilk_say = ransac_H(x, xp, esik=3.0, rng=np.random.default_rng(1))
t_r = time.perf_counter() - t1
print(f"bizim RANSAC: yineleme {yineleme}, dejenere atlanan {atlanan}, en iyi örnekte iç değer {ilk_say}, "
      f"yeniden kestirim sonrası iç değer {ic.sum()} / {len(x)}  ({1000 * t_r:.1f} ms)")
w = ic.sum() / len(x)
print(f"iç değer oranı w = {w:.3f}; N = ln(0.001)/ln(1-w^4) = {math.log(0.001) / math.log(1 - w ** 4):.1f}")
H_cv, m_cv = cv2.findHomography(x, xp, cv2.RANSAC, 3.0)
H_mg, m_mg = cv2.findHomography(x, xp, cv2.USAC_MAGSAC, 3.0)
m_cv, m_mg = m_cv.ravel().astype(bool), m_mg.ravel().astype(bool)
print("cv2 RANSAC iç değer:", m_cv.sum(), "  USAC_MAGSAC iç değer:", m_mg.sum())
print("iç değer kümesi ortaklığı (bizim ve cv2 RANSAC): ortak", (ic & m_cv).sum(),
      " yalnız bizde", (ic & ~m_cv).sum(), " yalnız cv2'de", (~ic & m_cv).sum())
h1, w1 = g1.shape
print("kutu köşelerinde en büyük fark: bizim-cv2 RANSAC = %.3f px, bizim-MAGSAC = %.3f px"
      % (kose_farki(H_r, H_cv, w1, h1), kose_farki(H_r, H_mg, w1, h1)))
denetle("bizim - cv2 RANSAC köşe farkı (piksel)", kose_farki(H_r, H_cv, w1, h1), 1.0)
for ad, H_, m_ in [("bizim", H_r, ic), ("cv2 RANSAC", H_cv, m_cv), ("MAGSAC", H_mg, m_mg)]:
    e = np.sqrt(hata_aktarim(H_, x[m_], xp[m_]))
    es = np.sqrt(hata_simetrik(H_, x[m_], xp[m_]))
    print(f"  {ad:10s} iç değerlerde aktarım RMS {np.sqrt((e ** 2).mean()):.3f} px, simetrik RMS {np.sqrt((es ** 2).mean()):.3f} px")
H_tum, _ = dlt_norm(x, xp)
print("RANSAC'sız (bütün eşleşmelerle) DLT ile köşe farkı (bizim RANSAC'a göre) = %.1f px" % kose_farki(H_tum, H_r, w1, h1))
print("H (bizim, h33 = 1) =\n", H_r)
# zor durum: oran testi yok (her noktanın en yakın komşusu), aykırı değer çok
xz, xpz, *_ = sift_eslesme(g1, g2, oran=1.01)
Hz_cv, mz_cv = cv2.findHomography(xz, xpz, cv2.RANSAC, 3.0)
print(f"oran testi yok: eşleşme {len(xz)}; cv2 RANSAC iç değer {int(mz_cv.sum())}, "
      f"köşe farkı (oran testli bizim H'ye göre) {kose_farki(Hz_cv, H_r, w1, h1):.3f} px")
for maks in [2000, 50000]:
    t1 = time.perf_counter()
    Hz_r, icz, yz, az, _ = ransac_H(xz, xpz, esik=3.0, maks=maks, rng=np.random.default_rng(2))
    wz = icz.sum() / len(xz)
    print(f"  bizim, maks {maks}: iç değer {icz.sum()} (w = {wz:.3f}), yineleme {yz}, dejenere atlanan {az}, "
          f"formül N = {math.log(0.001) / math.log(1 - wz ** 4):.0f}, köşe farkı {kose_farki(Hz_r, H_r, w1, h1):.3f} px, "
          f"{time.perf_counter() - t1:.2f} s")

# ================================================================ 6. warpPerspective
baslik("6. warpPerspective ve ters eşleme")
kutu = oku("box.png", cv2.IMREAD_GRAYSCALE).astype(np.float64)
Hw, Ww = g2.shape


def ters_carpit(img, H, w, h):
    """Her hedef piksel x' için kaynak x = H^-1 x'; iki doğrusal örnekleme; dışarısı 0."""
    uu, vv = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    q = np.stack([uu.ravel(), vv.ravel(), np.ones(uu.size)], 1) @ np.linalg.inv(H).T
    xs, ys = q[:, 0] / q[:, 2], q[:, 1] / q[:, 2]
    x0, y0 = np.floor(xs).astype(int), np.floor(ys).astype(int)
    ax, ay = xs - x0, ys - y0
    hh, ww = img.shape
    def al(yy, xx):
        ok = (xx >= 0) & (xx < ww) & (yy >= 0) & (yy < hh)
        out = np.zeros(xx.shape)
        out[ok] = img[yy[ok], xx[ok]]
        return out
    out = ((1 - ax) * (1 - ay) * al(y0, x0) + ax * (1 - ay) * al(y0, x0 + 1)
           + (1 - ax) * ay * al(y0 + 1, x0) + ax * ay * al(y0 + 1, x0 + 1))
    return out.reshape(h, w)


t1 = time.perf_counter()
bizim = ters_carpit(kutu, H_r, Ww, Hw)
t_np = time.perf_counter() - t1
t1 = time.perf_counter()
cvw = cv2.warpPerspective(kutu, H_r, (Ww, Hw), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
t_cv = time.perf_counter() - t1
ic_maske = cv2.warpPerspective(np.ones_like(kutu), H_r, (Ww, Hw), flags=cv2.INTER_NEAREST) > 0
ic_maske = cv2.erode(ic_maske.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0   # kenardan 2 piksel uzak
fark = np.abs(bizim - cvw)[ic_maske]
print(f"NumPy ters eşleme ile cv2.warpPerspective (iç bölge, {ic_maske.sum()} piksel): "
      f"ortalama |fark| {fark.mean():.4f}, en büyük {fark.max():.4f} gri düzey")
print(f"süre: NumPy {1000 * t_np:.1f} ms, cv2 {1000 * t_cv:.2f} ms (tek çalıştırma, kaba)")
cv_ters = cv2.warpPerspective(kutu, np.linalg.inv(H_r), (Ww, Hw), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
print("WARP_INVERSE_MAP ile H^-1 verme, H vermeyle aynı mı:", np.array_equal(cv_ters, cvw))
# ileri eşleme: büyütmede delik
S = np.diag([2.5, 2.5, 1.0])
hh, ww = kutu.shape
uu, vv = np.meshgrid(np.arange(ww), np.arange(hh))
hedef = np.rint(uygula(S @ H_r, np.stack([uu.ravel(), vv.ravel()], 1).astype(float))).astype(int)
Wb, Hb = int(Ww * 2.5), int(Hw * 2.5)
dolu = np.zeros((Hb, Wb), bool)
ok = (hedef[:, 0] >= 0) & (hedef[:, 0] < Wb) & (hedef[:, 1] >= 0) & (hedef[:, 1] < Hb)
dolu[hedef[ok, 1], hedef[ok, 0]] = True
bolge = cv2.warpPerspective(np.ones_like(kutu), S @ H_r, (Wb, Hb), flags=cv2.INTER_NEAREST) > 0
bolge = cv2.erode(bolge.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
print(f"ileri eşleme (2.5 kat büyütme): bölgedeki {bolge.sum()} pikselden {(bolge & ~dolu).sum()} tanesi boş "
      f"(%{100 * (bolge & ~dolu).sum() / bolge.sum():.1f}); ters eşlemede boş piksel 0")

# ---- şekil: eşleşme ve çarpıtma
img1 = oku("box.png"); img2 = oku("box_in_scene.png")
fig, ax = plt.subplots(1, 2, figsize=(12, 5))
birlesik = np.zeros((max(img1.shape[0], img2.shape[0]), img1.shape[1] + img2.shape[1], 3), np.uint8)
birlesik[:img1.shape[0], :img1.shape[1]] = img1
birlesik[:img2.shape[0], img1.shape[1]:] = img2
ax[0].imshow(cv2.cvtColor(birlesik, cv2.COLOR_BGR2RGB))
for (a, b), m_ in zip(zip(x, xp), ic):
    if not m_:
        ax[0].plot([a[0], b[0] + img1.shape[1]], [a[1], b[1]], color="tab:red", lw=0.5, alpha=0.5)
for (a, b), m_ in zip(zip(x, xp), ic):
    if m_:
        ax[0].plot([a[0], b[0] + img1.shape[1]], [a[1], b[1]], color="tab:green", lw=0.6)
k = uygula(H_r, np.array([[0, 0], [w1, 0], [w1, h1], [0, h1], [0, 0]], float))
ax[0].plot(k[:, 0] + img1.shape[1], k[:, 1], color="tab:blue", lw=2)
ax[0].set_title(f"SIFT eşleşmeleri: yeşil iç değer ({ic.sum()}), kırmızı aykırı ({(~ic).sum()})")
ax[0].axis("off")
kar = cv2.cvtColor(img2, cv2.COLOR_BGR2RGB).astype(float) * 0.5
kar[..., 0] += 0.5 * np.clip(bizim, 0, 255)
ax[1].imshow(kar.astype(np.uint8))
ax[1].set_title("box.png, H ile sahneye ters eşlendi (kırmızı)")
ax[1].axis("off")
fig.tight_layout()
fig.savefig(CIKTI / "0012_ransac_kutu.png", dpi=100)
plt.close(fig)
print("yazıldı: 0012_ransac_kutu.png")

# ================================================================ 7. Zemin düzlemi: left01.jpg
baslik("7. Zemin düzlemi: satranç tahtasında pikselden metreye")
fs = cv2.FileStorage(str(VERI / "left_intrinsics.yml"), cv2.FILE_STORAGE_READ)
Kc = fs.getNode("camera_matrix").mat(); dist = fs.getNode("distortion_coefficients").mat()
kare = fs.getNode("square_size").real()
fs.release()
print("left_intrinsics.yml: kare boyu =", kare, "m; bozulma =", dist.ravel())
sol = oku("left01.jpg")
gri = cv2.cvtColor(sol, cv2.COLOR_BGR2GRAY)
bulundu, kos = cv2.findChessboardCorners(gri, (9, 6))
kos = cv2.cornerSubPix(gri, kos, (11, 11), (-1, -1),
                       (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)).reshape(-1, 2).astype(np.float64)
duz = np.array([[i * kare, j * kare] for j in range(6) for i in range(9)])    # metre, köşe sırası satır satır
print("köşe bulundu:", bulundu, len(kos))
dort = [0, 8, 53, 45]
H4, _ = dlt_norm(kos[dort], duz[dort])                         # piksel -> metre, yalnız 4 köşe
H54, _ = dlt_norm(kos, duz)                                    # bütün 54 köşe
for ad, H_ in [("4 dış köşe", H4), ("54 köşe   ", H54)]:
    e = np.sqrt(hata_aktarim(H_, kos, duz))
    print(f"  {ad}: piksel -> metre hata RMS {1000 * np.sqrt((e ** 2).mean()):.3f} mm, en büyük {1000 * e.max():.3f} mm")
# bozulmayı giderip yeniden
kos_d = cv2.undistortPoints(kos.reshape(-1, 1, 2), Kc, dist, P=Kc).reshape(-1, 2)
H54d, _ = dlt_norm(kos_d, duz)
e = np.sqrt(hata_aktarim(H54d, kos_d, duz))
print(f"  54 köşe, bozulma giderilmiş: RMS {1000 * np.sqrt((e ** 2).mean()):.3f} mm, en büyük {1000 * e.max():.3f} mm")
Hc54, _ = cv2.findHomography(kos_d, duz, 0)
print("  cv2.findHomography ile aynı veri, 54 köşede en büyük fark = %.2e m"
      % np.abs(uygula(Hc54, kos_d) - uygula(H54d, kos_d)).max())
denetle("bizim - cv2 zemin noktası farkı (m)", np.abs(uygula(Hc54, kos_d) - uygula(H54d, kos_d)).max(), 1e-3)
# iki köşe arası uzaklık ölçümü (pikselden metreye)
p_a, p_b = kos_d[0], kos_d[53]
m_ab = uygula(H54d, np.array([p_a, p_b]))
print("  ilk ve son köşe arası: ölçülen %.4f m, gerçek %.4f m" %
      (np.linalg.norm(m_ab[1] - m_ab[0]), math.hypot(8 * kare, 5 * kare)))
# kuşbakışı: metre -> kuşbakışı piksel (1 kare = 40 piksel, kenar payı 3 kare)
olcek, pay = 40 / kare, 3 * kare
M = np.array([[olcek, 0, olcek * pay], [0, olcek, olcek * pay], [0, 0, 1]])
sol_d = cv2.undistort(sol, Kc, dist)
kus = cv2.warpPerspective(sol_d, M @ H54d, (40 * 14, 40 * 11))
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
ax[0].imshow(cv2.cvtColor(sol_d, cv2.COLOR_BGR2RGB))
ax[0].plot(kos_d[dort + [0], 0], kos_d[dort + [0], 1], "-o", color="tab:orange", ms=4)
ax[0].set_title("left01.jpg (bozulma giderildi), 4 dış köşe")
ax[0].axis("off")
ax[1].imshow(cv2.cvtColor(kus, cv2.COLOR_BGR2RGB))
ax[1].set_title("kuşbakışı: 1 kare (25 mm) = 40 piksel")
ax[1].axis("off")
fig.tight_layout()
fig.savefig(CIKTI / "0012_kusbakisi.png", dpi=100)
plt.close(fig)
print("yazıldı: 0012_kusbakisi.png")

# ================================================================ 8. Araç hızı
baslik("8. Araç hızı: sentetik trafik kamerası")
Kt = np.array([[1000.0, 0, 640], [0, 1000, 360], [0, 0, 1]])
h_kam, egim = 6.0, 20.0
sf, cf = math.sin(math.radians(egim)), math.cos(math.radians(egim))
Rt = np.array([[1, 0, 0], [0, -sf, -cf], [0, cf, -sf]])     # Ders 0001'deki tavan kamerası kuralı
Ct = np.array([0, 0, h_kam]); tt = -Rt @ Ct
serit = np.array([[-1.75, 10, 0], [1.75, 10, 0], [1.75, 30, 0], [-1.75, 30, 0]])   # şerit işaretleri (m)
px_serit, _ = izdusum(Kt, Rt, tt, serit)
px_tik = px_serit + rng.normal(0, 0.5, px_serit.shape)          # elle tıklama gürültüsü
Hz, _ = dlt_norm(px_tik, serit[:, :2])                           # piksel -> zemin (m)
print("şerit köşeleri (piksel):\n", px_serit)
Hz_gercek = np.linalg.inv(Kt @ np.column_stack([Rt[:, 0], Rt[:, 1], tt]))  # Z = 0 için H = K [r1 r2 t]
Hz_gercek /= Hz_gercek[2, 2]
zg = np.c_[rng.uniform(-2, 2, (200, 1)), rng.uniform(10, 30, (200, 1)), np.zeros((200, 1))]
pg, _ = izdusum(Kt, Rt, tt, zg)
print("gerçek H = (K[r1 r2 t])^-1 ile pikselden zemine fark: %.2e m (gürültüsüz)"
      % np.abs(uygula(Hz_gercek, pg) - zg[:, :2]).max())
eg = np.linalg.norm(uygula(Hz, pg) - zg[:, :2], axis=1)
print("4 tıklamadan (0,5 px gürültü) kestirilen H: şeritte 200 noktada ortalama %.1f cm, en büyük %.1f cm"
      % (100 * eg.mean(), 100 * eg.max()))
hiz = 50 / 3.6                                              # m/s
fps, nk = 25, 26
tz = np.arange(nk) / fps
for ad, yuk in [("tekerlek temas noktası", 0.0), ("tavan noktası (1,5 m)", 1.5)]:
    yol = np.column_stack([np.full(nk, 0.8), 12 + hiz * tz, np.full(nk, yuk)])
    px, _ = izdusum(Kt, Rt, tt, yol)
    px_g = px + rng.normal(0, 0.5, px.shape)                # izleyici gürültüsü 0,5 piksel
    zem = uygula(Hz, px_g)
    v_egim = np.polyfit(tz, zem[:, 1], 1)[0]                # Y(t) doğrusunun eğimi
    print(f"  {ad}: kestirilen hız {3.6 * v_egim:.2f} km/h (gerçek 50.00); "
          f"beklenen oran h/(h - z) = {h_kam / (h_kam - yuk):.4f}, ölçülen oran {v_egim / hiz:.4f}")
    denetle("ölçülen oran - beklenen oran", abs(v_egim / hiz - h_kam / (h_kam - yuk)), 1e-2)
for Y in [10, 20, 30]:
    p0 = izdusum(Kt, Rt, tt, np.array([[0, Y, 0.0]]))[0]
    m1 = uygula(Hz_gercek, p0 + [0, 1])[0] - uygula(Hz_gercek, p0)[0]
    print(f"  Y = {Y} m: 1 piksel dikey kayma zeminde {100 * np.linalg.norm(m1):.2f} cm")

# ================================================================ 9. Panorama ve zincir
baslik("9. Panorama: saf dönme ve homografi zinciri")
bina = oku("building.jpg")
hb, wb = bina.shape[:2]
f_v, Wv, Hv = 520.0, 400, 400
Kv = np.array([[f_v, 0, Wv / 2], [0, f_v, Hv / 2], [0, 0, 1]])
K0 = np.array([[f_v, 0, wb / 2], [0, f_v, hb / 2], [0, 0, 1]])
acilar = [-24, -12, 0, 12, 24]
Rlar = [kamera_dondur(yaw=a) for a in acilar]
gorunum = [cv2.warpPerspective(bina, Kv @ Ri @ np.linalg.inv(K0), (Wv, Hv)) for Ri in Rlar]
Hgercek = lambda i, j: Kv @ Rlar[j] @ Rlar[i].T @ np.linalg.inv(Kv)   # i -> j
Hkom = {}
for i in range(4):
    a, b, *_ = sift_eslesme(cv2.cvtColor(gorunum[i], cv2.COLOR_BGR2GRAY), cv2.cvtColor(gorunum[i + 1], cv2.COLOR_BGR2GRAY))
    H_, m_ = cv2.findHomography(a, b, cv2.RANSAC, 2.0)
    Hkom[(i, i + 1)] = H_
    Rk = np.linalg.inv(Kv) @ H_ @ Kv
    Rk /= np.cbrt(np.linalg.det(Rk))
    aci = math.degrees(math.atan2(Rk[0, 2], Rk[2, 2]))
    print(f"  {i}->{i + 1}: eşleşme {len(a)}, iç değer {int(m_.sum())}, köşe hatası (gerçeğe göre) "
          f"{kose_farki(H_, Hgercek(i, i + 1), Wv, Hv):.3f} px, |R^T R - I| {np.abs(Rk.T @ Rk - np.eye(3)).max():.4f}, yaw {aci:.3f} derece")
# zincir: 0 -> 4
Hz04 = np.eye(3)
for i in range(4):
    Hz04 = Hkom[(i, i + 1)] @ Hz04
    print(f"  zincir 0->{i + 1}: köşe hatası {kose_farki(Hz04, Hgercek(0, i + 1), Wv, Hv):.3f} px")
a, b, *_ = sift_eslesme(cv2.cvtColor(gorunum[0], cv2.COLOR_BGR2GRAY), cv2.cvtColor(gorunum[2], cv2.COLOR_BGR2GRAY))
Hd02, _ = cv2.findHomography(a, b, cv2.RANSAC, 2.0)
print(f"  doğrudan 0->2 kestirimi: köşe hatası {kose_farki(Hd02, Hgercek(0, 2), Wv, Hv):.3f} px; "
      f"zincir 0->1->2: {kose_farki(Hkom[(1, 2)] @ Hkom[(0, 1)], Hgercek(0, 2), Wv, Hv):.3f} px")
# mozaik: her görünümü orta görünüme (2) taşı
Hk2 = {2: np.eye(3), 1: Hkom[(1, 2)], 0: Hkom[(1, 2)] @ Hkom[(0, 1)],
       3: np.linalg.inv(Hkom[(2, 3)]), 4: np.linalg.inv(Hkom[(2, 3)]) @ np.linalg.inv(Hkom[(3, 4)])}
kos_hep = np.vstack([uygula(Hk2[i], np.array([[0, 0], [Wv, 0], [Wv, Hv], [0, Hv]], float)) for i in range(5)])
mn, mx = np.floor(kos_hep.min(0)), np.ceil(kos_hep.max(0))
Tk = np.array([[1, 0, -mn[0]], [0, 1, -mn[1]], [0, 0, 1]])
Wm, Hm = int(mx[0] - mn[0]), int(mx[1] - mn[1])
top = np.zeros((Hm, Wm, 3)); say = np.zeros((Hm, Wm, 1))
for i in range(5):
    g = cv2.warpPerspective(gorunum[i].astype(np.float64), Tk @ Hk2[i], (Wm, Hm))
    m = cv2.warpPerspective((gorunum[i].sum(2) > 0).astype(np.float64), Tk @ Hk2[i], (Wm, Hm))[..., None]
    top += g * m; say += m
mozaik = (top / np.maximum(say, 1)).astype(np.uint8)
print(f"  mozaik boyutu {Wm}x{Hm}")
fig = plt.figure(figsize=(12, 6.2))
for i in range(5):
    a_ = fig.add_subplot(2, 5, i + 1)
    a_.imshow(cv2.cvtColor(gorunum[i], cv2.COLOR_BGR2RGB)); a_.set_title(f"görünüm {i} (yaw {acilar[i]}°)", fontsize=9)
    a_.axis("off")
a_ = fig.add_subplot(2, 1, 2)
a_.imshow(cv2.cvtColor(mozaik, cv2.COLOR_BGR2RGB)); a_.set_title("orta görünüme (2) göre mozaik; kenarlar saf dönme homografisinin yamuk biçimini gösterir")
a_.axis("off")
fig.tight_layout()
fig.savefig(CIKTI / "0012_panorama.png", dpi=100)
plt.close(fig)
print("yazıldı: 0012_panorama.png")

# ---- şekil: normalleştirme etkisi
fig, ax = plt.subplots(figsize=(6.4, 4))
for ad, st in [("ham", "o-"), ("norm", "s-"), ("norm+LM", "^-")]:
    ax.loglog(sig_list, graf[ad], st, label={"ham": "ham DLT", "norm": "normalleştirilmiş DLT",
                                             "norm+LM": "normalleştirilmiş + LM"}[ad])
ax.set_xticks(sig_list, ["0,25", "0,5", "1", "2", "4"])
ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_xlabel("nokta gürültüsü sigma (piksel)")
ax.set_ylabel("ızgarada RMS aktarım hatası (piksel)")
ax.set_title("20 nokta, 1280x720, 100 deneme medyanı")
ax.grid(True, which="both", alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(CIKTI / "0012_normallestirme.png", dpi=100)
plt.close(fig)
print("yazıldı: 0012_normallestirme.png")
print(f"\ntoplam süre: {time.perf_counter() - T0:.1f} s")
