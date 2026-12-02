"""Ders 0002 — Lens bozulması modelleri.

Bölümler:
  1. Elle örnek: bir noktanın Brown-Conrady ile bozulması; cv2.projectPoints ile karşılaştırma
  2. Model ve katsayı sırası: rastgele 3B noktalarda NumPy bozma ile cv2.projectPoints; p1/p2 yer değişimi
  3. Ters: sabit nokta yinelemesi; cv2.undistortPoints (varsayılan 5 yineleme ve yakınsayana kadar)
  4. Daralma oranı: kuramsal L ile ölçülen hata oranı; katlanma yarıçapı
  5. Düz çizgi testi (OpenCV örnek satranç görüntüleri): bozulmuş ve düzeltilmiş köşeler; çekül doğrusu ile k1
  6. DLT (homografi) bozulmayı soğuramaz: ham ve düzeltilmiş köşelerde artık hata
  7. Bozulma giderme haritası: NumPy harita ile cv2.initUndistortRectifyMap; getOptimalNewCameraMatrix ve alpha
  8. Kare başına süre: harita her karede ve harita bir kez
  9. Balıkgözü (Kannala-Brandt): NumPy ile cv2.fisheye; tan(theta) açılımı; sentetik balıkgözü görüntüsü
Bu derste kamera karesi yerine OpenCV örnek görüntüleri kullanılır (asama-4/veri/opencv).
Yalnız CPU, yaklaşık 20-30 saniye. Tohum sabit.
"""
import sys
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")                      # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")   # Windows konsolunda Türkçe harf
KOK = Path(__file__).resolve().parent.parent
VERI = KOK / "veri" / "opencv"
CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
rng = np.random.default_rng(0)             # tohum sabit
np.set_printoptions(precision=6, suppress=True)
ADRES = "https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/"


def veri_yolu(ad):
    """Örnek dosyanın yolunu döndürür; yoksa indirme adresini yazar ve çıkar."""
    yol = VERI / ad
    if not yol.exists():
        print(f"{yol} yok. İndir: {ADRES}{ad}")
        sys.exit(1)
    return yol


# ---------------------------------------------------------------- model
def bozma(x, y, D):
    """Brown-Conrady (OpenCV 5 katsayı): normalleştirilmiş (x, y) -> bozulmuş (xd, yd).
    D = (k1, k2, p1, p2, k3)."""
    k1, k2, p1, p2, k3 = D
    r2 = x * x + y * y
    radyal = 1 + k1 * r2 + k2 * r2**2 + k3 * r2**3
    xd = x * radyal + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    yd = y * radyal + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    return xd, yd


def piksele(x, y, K):
    """Normalleştirilmiş koordinat -> piksel (çarpıklık dahil)."""
    return K[0, 0] * x + K[0, 1] * y + K[0, 2], K[1, 1] * y + K[1, 2]


def normale(u, v, K):
    """Piksel -> normalleştirilmiş koordinat (çarpıklık 0 varsayılır)."""
    return (u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1]


def ters_bozma(xd, yd, D, n_yineleme, gecmis=False):
    """Sabit nokta yinelemesi (OpenCV undistortPoints ile aynı adım):
    x <- (xd - teğetsel(x)) / radyal(x). İlk tahmin x = xd."""
    k1, k2, p1, p2, k3 = D
    x, y = xd.copy(), yd.copy()
    iz = [(x.copy(), y.copy())]
    for _ in range(n_yineleme):
        r2 = x * x + y * y
        radyal = 1 + k1 * r2 + k2 * r2**2 + k3 * r2**3
        dx = 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
        dy = p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
        x = (xd - dx) / radyal
        y = (yd - dy) / radyal
        iz.append((x.copy(), y.copy()))
    return (x, y, iz) if gecmis else (x, y)


def ters_newton(xd, yd, D, n_yineleme=20):
    """Aynı denklemin Newton çözümü (karşılaştırma için 'doğru' değer). Jacobian sayısal değil, kapalı."""
    k1, k2, p1, p2, k3 = D
    x, y = xd.copy(), yd.copy()
    for _ in range(n_yineleme):
        r2 = x * x + y * y
        g = 1 + k1 * r2 + k2 * r2**2 + k3 * r2**3
        dg = k1 + 2 * k2 * r2 + 3 * k3 * r2**2              # dg = d g / d(r2); d g / dx = 2 x dg
        fx, fy = bozma(x, y, D)
        fx, fy = fx - xd, fy - yd
        # Jacobian J = d(xd, yd) / d(x, y)
        a = g + x * dg * 2 * x + 2 * p1 * y + p2 * 6 * x
        b = x * dg * 2 * y + 2 * p1 * x + p2 * 2 * y
        c = y * dg * 2 * x + p1 * 2 * x + 2 * p2 * y
        d = g + y * dg * 2 * y + p1 * 6 * y + 2 * p2 * x
        det = a * d - b * c
        x = x - (d * fx - b * fy) / det
        y = y - (-c * fx + a * fy) / det
    return x, y


def kb_bozma(x, y, k):
    """Kannala-Brandt (cv2.fisheye): normalleştirilmiş ideal (x, y) -> bozulmuş (xd, yd)."""
    r = np.hypot(x, y)
    th = np.arctan(r)
    th2 = th * th
    thd = th * (1 + k[0] * th2 + k[1] * th2**2 + k[2] * th2**3 + k[3] * th2**4)
    olcek = np.where(r > 1e-12, thd / np.maximum(r, 1e-12), 1.0)
    return x * olcek, y * olcek


def kb_theta(thd, k, n_yineleme=20):
    """theta_d = theta (1 + k1 theta^2 + ...) denklemini Newton ile theta için çözer."""
    th = thd.copy()
    for _ in range(n_yineleme):
        t2 = th * th
        f = th * (1 + k[0] * t2 + k[1] * t2**2 + k[2] * t2**3 + k[3] * t2**4) - thd
        df = 1 + 3 * k[0] * t2 + 5 * k[1] * t2**2 + 7 * k[2] * t2**3 + 9 * k[3] * t2**4
        th = th - f / df
    return th


def rms_duzluk(nokta_gruplari):
    """Her nokta grubuna toplam en küçük kareler doğrusu (SVD) uydurur; dik uzaklıkların RMS ve en büyüğü."""
    e = []
    for L in nokta_gruplari:
        m = L.mean(0)
        _, _, vt = np.linalg.svd(L - m)
        e.append((L - m) @ vt[1])              # doğrunun normali = en küçük tekil vektör
    e = np.concatenate(e)
    return np.sqrt(np.mean(e**2)), np.abs(e).max()


def satir_sutun(c):
    """6x9 köşe dizisinden 6 satır ve 9 sütun doğrusu."""
    return list(c) + list(c.transpose(1, 0, 2))


def sure_olc(f, tekrar=100, isinma=5):
    """Isınma + tekrar + medyan (ms)."""
    for _ in range(isinma):
        f()
    t = []
    for _ in range(tekrar):
        t0 = time.perf_counter()
        f()
        t.append((time.perf_counter() - t0) * 1e3)
    return float(np.median(t))


print(f"OpenCV {cv2.__version__}, NumPy {np.__version__}, iş parçacığı {cv2.getNumThreads()}")

# ================================================================ 1
print("\n=== 1. Elle örnek: bir noktanın bozulması ===")
K0 = np.array([[800.0, 0, 320], [0, 800, 240], [0, 0, 1]])
D0 = np.array([-0.2, 0.05, 0.001, -0.002, 0.0])     # k1, k2, p1, p2, k3
X0 = np.array([[1.0, 0.5, 2.0]])
x, y = X0[0, 0] / X0[0, 2], X0[0, 1] / X0[0, 2]
r2 = x * x + y * y
radyal = 1 + D0[0] * r2 + D0[1] * r2**2
print(f"x = {x}, y = {y}, r^2 = {r2}, r^4 = {r2**2}")
print(f"radyal çarpan = {radyal:.10f}")
print(f"radyal: x*c = {x*radyal:.10f}, y*c = {y*radyal:.10f}")
dx = 2 * D0[2] * x * y + D0[3] * (r2 + 2 * x * x)
dy = D0[2] * (r2 + 2 * y * y) + 2 * D0[3] * x * y
print(f"teğetsel: dx = {dx:.10f}, dy = {dy:.10f}")
xd, yd = bozma(np.array([x]), np.array([y]), D0)
u, v = piksele(xd, yd, K0)
print(f"xd = {xd[0]:.10f}, yd = {yd[0]:.10f}")
print(f"piksel (NumPy)        u = {u[0]:.6f}, v = {v[0]:.6f}")
ideal = piksele(x, y, K0)
print(f"ideal piksel (bozulmasız) u = {ideal[0]:.6f}, v = {ideal[1]:.6f}")
uv_cv, _ = cv2.projectPoints(X0, np.zeros(3), np.zeros(3), K0, D0)
print(f"piksel (projectPoints) u = {uv_cv[0,0,0]:.6f}, v = {uv_cv[0,0,1]:.6f}")
print(f"fark = {np.abs(uv_cv[0,0] - [u[0], v[0]]).max():.2e} px")

# ================================================================ 2
print("\n=== 2. Model ve OpenCV katsayı sırası (rastgele 1000 nokta) ===")
fs = cv2.FileStorage(str(veri_yolu("left_intrinsics.yml")), cv2.FILE_STORAGE_READ)
K = fs.getNode("camera_matrix").mat()
D = fs.getNode("distortion_coefficients").mat().ravel()
fs.release()
print("left_intrinsics.yml  K =\n", K)
print("D (k1, k2, p1, p2, k3) =", D)
Xr = np.column_stack([rng.uniform(-1, 1, 1000), rng.uniform(-0.7, 0.7, 1000), rng.uniform(1.5, 3, 1000)])
xn, yn = Xr[:, 0] / Xr[:, 2], Xr[:, 1] / Xr[:, 2]
u, v = piksele(*bozma(xn, yn, D), K)
uv_cv, _ = cv2.projectPoints(Xr, np.zeros(3), np.zeros(3), K, D)
fark = np.abs(uv_cv.reshape(-1, 2) - np.column_stack([u, v])).max()
print(f"NumPy bozma ile projectPoints en büyük fark = {fark:.2e} px  (eşik 1e-6: {'GEÇTİ' if fark < 1e-6 else 'KALDI'})")
Dtakas = D[[0, 1, 3, 2, 4]]
u2, v2 = piksele(*bozma(xn, yn, Dtakas), K)
print(f"p1 ile p2 yer değişirse en büyük fark = {np.abs(uv_cv.reshape(-1, 2) - np.column_stack([u2, v2])).max():.3f} px")

# ================================================================ 3
print("\n=== 3. Ters: sabit nokta yinelemesi ve cv2.undistortPoints ===")
# Elle örneğin tersi: (xd, yd) -> (x, y)
xd1, yd1 = bozma(np.array([0.5]), np.array([0.25]), D0)
_, _, iz = ters_bozma(xd1, yd1, D0, 6, gecmis=True)
for i, (a, b) in enumerate(iz):
    print(f"  yineleme {i}: x = {a[0]:.10f}, y = {b[0]:.10f}, hata = {np.hypot(a[0]-0.5, b[0]-0.25):.3e}")
# Görüntünün her yerinden ızgara: bozulmuş pikseller
W, H = 640, 480
gu, gv = np.meshgrid(np.linspace(0, W - 1, 33), np.linspace(0, H - 1, 25))
pd = np.column_stack([gu.ravel(), gv.ravel()])
xdg, ydg = normale(pd[:, 0], pd[:, 1], K)
xt, yt = ters_newton(xdg, ydg, D, 50)                       # Newton: kalıntı ~ 1e-16
kal = np.hypot(*(np.array(bozma(xt, yt, D)) - [xdg, ydg])).max()
print(f"Newton çözümünün kalıntısı (bozma(x) - xd) en büyük = {kal:.2e}")
for n in (1, 2, 3, 5, 10, 20):
    xa, ya = ters_bozma(xdg, ydg, D, n)
    e = np.hypot(xa - xt, ya - yt) * K[0, 0]
    print(f"  NumPy {n:2d} yineleme: en büyük hata = {e.max():.2e} px, medyan = {np.median(e):.2e} px")
cv_var = cv2.undistortPoints(pd.reshape(-1, 1, 2), K, D).reshape(-1, 2)
x5, y5 = ters_bozma(xdg, ydg, D, 5)
print(f"undistortPoints (varsayılan) ile NumPy 5 yineleme farkı = {np.abs(cv_var - np.column_stack([x5, y5])).max():.2e}")
e_var = np.hypot(cv_var[:, 0] - xt, cv_var[:, 1] - yt) * K[0, 0]
print(f"undistortPoints (varsayılan) gerçek çözümden en büyük sapma = {e_var.max():.4f} px")
olcut = (cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 20, 1e-6)
cv_20 = cv2.undistortPoints(pd.reshape(-1, 1, 2), K, D, None, None, None, olcut).reshape(-1, 2)
e_20 = np.hypot(cv_20[:, 0] - xt, cv_20[:, 1] - yt) * K[0, 0]
print(f"undistortPoints (COUNT+EPS, 20, 1e-6) en büyük sapma = {e_20.max():.2e} px  (eşik 0.01 px: {'GEÇTİ' if e_20.max() < 0.01 else 'KALDI'})")
cv_P = cv2.undistortPoints(pd.reshape(-1, 1, 2), K, D, None, None, K, olcut).reshape(-1, 2)
print(f"P=K verilince çıktı piksel: ilk nokta {pd[0]} -> {cv_P[0]}")

# ================================================================ 4
print("\n=== 4. Daralma oranı ve katlanma yarıçapı ===")
# Köşe noktasında (0, 0) pikseli: radyal yalnız 1B model ile kuramsal oran
i0 = 0                                                      # ızgaranın ilk noktası = (0, 0) pikseli
rs = np.hypot(xt[i0], yt[i0])
k1, k2, p1, p2, k3 = D
g = 1 + k1 * rs**2 + k2 * rs**4 + k3 * rs**6
gp = 2 * k1 * rs + 4 * k2 * rs**3 + 6 * k3 * rs**5
L = abs(rs * gp / g)
print(f"(0,0) pikselinin ideal yarıçapı r* = {rs:.4f}; g(r*) = {g:.4f}; L = |r g'/g| = {L:.4f}")
_, _, iz = ters_bozma(np.array([xdg[i0]]), np.array([ydg[i0]]), D, 8, gecmis=True)
hatalar = [np.hypot(a[0] - xt[i0], b[0] - yt[i0]) for a, b in iz]
oranlar = [hatalar[i + 1] / hatalar[i] for i in range(len(hatalar) - 1)]
print("  ölçülen oran e_{n+1}/e_n:", " ".join(f"{o:.4f}" for o in oranlar))
r_g = np.linspace(0, 1.5, 150001)
turev = 1 + 3 * k1 * r_g**2 + 5 * k2 * r_g**4 + 7 * k3 * r_g**6
print(f"dr_d/dr en küçük değeri [0, 1.5] aralığında = {turev.min():.4f} (r = {r_g[turev.argmin()]:.3f}); sıfır yok -> katlanma yok")
D_tek = np.array([-0.266, 0, 0, 0, 0])
print(f"yalnız k1 = -0.266 olsaydı katlanma yarıçapı 1/sqrt(-3 k1) = {1/np.sqrt(3*0.266):.4f}; görüntü köşesi r* = {rs:.4f}")

# ================================================================ 5
print("\n=== 5. Düz çizgi testi (satranç köşeleri, 9x6) ===")
desen = (9, 6)
objp = np.zeros((54, 3), np.float32)
objp[:, :2] = np.mgrid[0:9, 0:6].T.reshape(-1, 2)
koseler, adlar = [], []
for i in (1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14):
    ad = f"left{i:02d}.jpg"
    g8 = cv2.imread(str(veri_yolu(ad)), cv2.IMREAD_GRAYSCALE)
    ok, c = cv2.findChessboardCorners(g8, desen)
    c = cv2.cornerSubPix(g8, c, (11, 11), (-1, -1), (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 30, 1e-3))
    koseler.append(c.reshape(6, 9, 2).astype(np.float64))
    adlar.append(ad)
onc, son = [], []
for ad, c in zip(adlar, koseler):
    cu = cv2.undistortPoints(c.reshape(-1, 1, 2), K, D, None, None, K, olcut).reshape(6, 9, 2)
    a, b = rms_duzluk(satir_sutun(c)), rms_duzluk(satir_sutun(cu))
    onc.append(a[0]); son.append(b[0])
    print(f"  {ad}: önce RMS {a[0]:.3f} px (en büyük {a[1]:.2f}), sonra RMS {b[0]:.3f} px (en büyük {b[1]:.2f})")
tum_once = rms_duzluk([L for c in koseler for L in satir_sutun(c)])
tum_sonra = rms_duzluk([L for c in koseler for L in satir_sutun(
    cv2.undistortPoints(c.reshape(-1, 1, 2), K, D, None, None, K, olcut).reshape(6, 9, 2))])
print(f"Toplam (13 görüntü, 195 doğru): önce {tum_once[0]:.3f} px, sonra {tum_sonra[0]:.3f} px, oran {tum_once[0]/tum_sonra[0]:.1f}")
print(f"Eşik: sonra < 0.2 px ve oran > 4: {'GEÇTİ' if tum_sonra[0] < 0.2 and tum_once[0] / tum_sonra[0] > 4 else 'KALDI'}")

# Çekül doğrusu: yalnız k1 bilinmiyor (K biliniyor); düzlüğü en küçükleyen k1
from scipy.optimize import minimize_scalar


def duzluk_k1(k1v):
    Dk = np.array([k1v, 0, 0, 0, 0])
    gr = []
    for c in koseler:
        xd_, yd_ = normale(c[..., 0], c[..., 1], K)
        xa, ya = ters_bozma(xd_, yd_, Dk, 30)
        gr += satir_sutun(np.stack(piksele(xa, ya, K), -1))
    return rms_duzluk(gr)[0]


sonuc = minimize_scalar(duzluk_k1, bounds=(-0.6, 0.2), method="bounded", options={"xatol": 1e-5})
print(f"Çekül doğrusu: k1 = {sonuc.x:.4f}, RMS = {sonuc.fun:.3f} px (k1 = 0 iken {duzluk_k1(0.0):.3f} px)")
# Kalibrasyondaki (k1, k2, k3) ile aynı radyal eğriye en yakın tek k1 (r <= 0.8 aralığında)
rr = np.linspace(0, 0.8, 801)
f_tam = k1 * rr**2 + k2 * rr**4 + k3 * rr**6
k1_esd = np.sum(f_tam * rr**2) / np.sum(rr**4)
print(f"Kalibrasyon eğrisine (r<=0.8) en küçük kareler ile en yakın tek k1 = {k1_esd:.4f}")
# Koşullanma: aynı aralıkta r^2, r^4, r^6 sütunları ne kadar benzer?
A_r = np.stack([rr**2, rr**4, rr**6], 1)
print(f"[r^2, r^4, r^6] sütunlarının koşul sayısı (r<=0.8) = {np.linalg.cond(A_r):.0f}; D^T D için = {np.linalg.cond(A_r.T @ A_r):.0f}")

# ================================================================ 6
print("\n=== 6. Doğrusal (DLT) model bozulmayı soğuramaz: homografi artık hatası ===")
h_once, h_sonra = [], []
for c in koseler:
    cu = cv2.undistortPoints(c.reshape(-1, 1, 2), K, D, None, None, K, olcut).reshape(-1, 2)
    for nok, liste in ((c.reshape(-1, 2), h_once), (cu, h_sonra)):
        Hm, _ = cv2.findHomography(objp[:, :2].astype(np.float64), nok, 0)   # 0: tüm noktalarla en küçük kareler
        pr = cv2.perspectiveTransform(objp[:, :2].reshape(-1, 1, 2).astype(np.float64), Hm).reshape(-1, 2)
        liste.append(np.sqrt(np.mean(np.sum((pr - nok) ** 2, 1))))
print(f"Homografi RMS artığı: ham köşe ortalama {np.mean(h_once):.3f} px (en büyük {np.max(h_once):.3f}), "
      f"düzeltilmiş köşe ortalama {np.mean(h_sonra):.3f} px (en büyük {np.max(h_sonra):.3f})")

# ================================================================ 7
print("\n=== 7. Bozulma giderme haritası ve alpha ===")
img = cv2.imread(str(veri_yolu("left12.jpg")))
H, W = img.shape[:2]


def numpy_harita(K, D, Kyeni, boyut):
    """Çıktı pikseli (u', v') -> kaynak pikseli (u, v): ters eşleme (backward warping)."""
    Wb, Hb = boyut
    uu, vv = np.meshgrid(np.arange(Wb, dtype=np.float64), np.arange(Hb, dtype=np.float64))
    x_, y_ = normale(uu, vv, Kyeni)                         # ideal ışın (yeni kamerada)
    xd_, yd_ = bozma(x_, y_, D)                             # gerçek lensin bozduğu yer
    mx, my = piksele(xd_, yd_, K)                           # kaynak görüntüde piksel
    return mx.astype(np.float32), my.astype(np.float32)


for alpha in (0.0, 1.0):
    Kyeni, roi = cv2.getOptimalNewCameraMatrix(K, D, (W, H), alpha, (W, H))
    mx_cv, my_cv = cv2.initUndistortRectifyMap(K, D, None, Kyeni, (W, H), cv2.CV_32FC1)
    mx_np, my_np = numpy_harita(K, D, Kyeni, (W, H))
    hf = max(np.abs(mx_cv - mx_np).max(), np.abs(my_cv - my_np).max())
    disari = ((mx_np < 0) | (mx_np > W - 1) | (my_np < 0) | (my_np > H - 1)).mean()
    # Kaynak piksellerin ne kadarı çıktıda görünür: kaynak ızgarayı tersine çevir
    xs, ys = normale(*np.meshgrid(np.arange(0, W, 4.0), np.arange(0, H, 4.0)), K)
    xi, yi = ters_newton(xs, ys, D, 30)
    ui, vi = piksele(xi, yi, Kyeni)
    gorunur = ((ui >= 0) & (ui <= W - 1) & (vi >= 0) & (vi <= H - 1)).mean()
    print(f"alpha = {alpha}: fx' = {Kyeni[0,0]:.2f}, cx' = {Kyeni[0,2]:.2f}, cy' = {Kyeni[1,2]:.2f}, roi = {roi}")
    print(f"   NumPy harita ile initUndistortRectifyMap en büyük fark = {hf:.2e} px  (eşik 1e-3: {'GEÇTİ' if hf < 1e-3 else 'KALDI'})")
    print(f"   kaynağın dışına düşen (siyah) çıktı pikseli = %{100*disari:.2f}; çıktıda görünen kaynak pikseli = %{100*gorunur:.2f}")
    if alpha == 0.0:
        Ka0, harita0 = Kyeni, (mx_cv, my_cv)
    else:
        Ka1, harita1 = Kyeni, (mx_cv, my_cv)

# getOptimalNewCameraMatrix'in yöntemini NumPy ile yeniden kur: kenar ızgarası, iç ve dış dikdörtgen
N = 9
gx, gy = np.meshgrid(np.arange(N) * (W - 1) / (N - 1), np.arange(N) * (H - 1) / (N - 1))
nk = cv2.undistortPoints(np.column_stack([gx.ravel(), gy.ravel()]).reshape(-1, 1, 2).astype(np.float64), K, D).reshape(N, N, 2)
dis = (nk[..., 0].min(), nk[..., 1].min(), nk[..., 0].max(), nk[..., 1].max())
ic = (nk[:, 0, 0].max(), nk[0, :, 1].max(), nk[:, -1, 0].min(), nk[-1, :, 1].min())
for alpha, Kref in ((0.0, Ka0), (1.0, Ka1)):
    def tasi(r):
        fxx = (W - 1) / (r[2] - r[0]); fyy = (H - 1) / (r[3] - r[1])
        return fxx, fyy, -fxx * r[0], -fyy * r[1]
    a0, a1 = np.array(tasi(ic)), np.array(tasi(dis))
    fxx, fyy, cxx, cyy = a0 * (1 - alpha) + a1 * alpha
    print(f"NumPy yeniden kurulum alpha={alpha}: fx'={fxx:.4f} fy'={fyy:.4f} cx'={cxx:.4f} cy'={cyy:.4f}; "
          f"OpenCV ile en büyük fark = {np.abs([fxx - Kref[0,0], fyy - Kref[1,1], cxx - Kref[0,2], cyy - Kref[1,2]]).max():.2e}")

d0 = cv2.remap(img, *harita0, cv2.INTER_LINEAR)
d1 = cv2.remap(img, *harita1, cv2.INTER_LINEAR)
c12 = koseler[adlar.index("left12.jpg")]
fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
for a_, im, bas in ((ax[0], img, "Ham kare (left12.jpg)"), (ax[1], d0, "Düzeltilmiş, alpha = 0 (kırpılmış)"),
                    (ax[2], d1, "Düzeltilmiş, alpha = 1 (siyah kenar)")):
    a_.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)); a_.set_title(bas); a_.axis("off")
for L in satir_sutun(c12)[:6]:                            # ham karede satır uçlarını birleştiren düz doğru
    ax[0].plot([L[0, 0], L[-1, 0]], [L[0, 1], L[-1, 1]], "c-", lw=1)
    ax[0].plot(L[:, 0], L[:, 1], "r.", ms=3)
fig.tight_layout(); fig.savefig(CIKTI / "0002_duzeltme_alpha.png", dpi=110); plt.close(fig)

# ================================================================ 8
print("\n=== 8. Kare başına süre (ms, medyan) ===")
buyuk = cv2.resize(img, (1920, 1080), interpolation=cv2.INTER_LINEAR)
Kb = K.copy(); Kb[0] *= 1920 / 640; Kb[1] *= 1080 / 480
for ad_, kare, Kk in (("640x480", img, K), ("1920x1080", buyuk, Kb)):
    hh, ww = kare.shape[:2]
    Kn, _ = cv2.getOptimalNewCameraMatrix(Kk, D, (ww, hh), 0.0)
    m1, m2 = cv2.initUndistortRectifyMap(Kk, D, None, Kn, (ww, hh), cv2.CV_32FC1)
    s1, s2 = cv2.initUndistortRectifyMap(Kk, D, None, Kn, (ww, hh), cv2.CV_16SC2)
    t_und = sure_olc(lambda: cv2.undistort(kare, Kk, D, None, Kn))
    t_her = sure_olc(lambda: cv2.remap(kare, *cv2.initUndistortRectifyMap(Kk, D, None, Kn, (ww, hh), cv2.CV_32FC1), cv2.INTER_LINEAR))
    t_har = sure_olc(lambda: cv2.initUndistortRectifyMap(Kk, D, None, Kn, (ww, hh), cv2.CV_32FC1))
    t_npm = sure_olc(lambda: numpy_harita(Kk, D, Kn, (ww, hh)), tekrar=10)
    t_r32 = sure_olc(lambda: cv2.remap(kare, m1, m2, cv2.INTER_LINEAR))
    t_r16 = sure_olc(lambda: cv2.remap(kare, s1, s2, cv2.INTER_LINEAR))
    fark16 = np.abs(cv2.remap(kare, m1, m2, cv2.INTER_LINEAR).astype(int) - cv2.remap(kare, s1, s2, cv2.INTER_LINEAR).astype(int)).max()
    print(f"{ad_}: undistort {t_und:.2f} | yalnız harita {t_har:.2f} | harita+remap her karede {t_her:.2f} | NumPy harita {t_npm:.1f}")
    print(f"   remap (32F harita) {t_r32:.2f} | remap (16SC2 harita) {t_r16:.2f} | undistort/remap = {t_und/t_r32:.1f}x, "
          f"(harita+remap)/remap = {t_her/t_r32:.1f}x | 32F ile 16SC2 en büyük fark {fark16} gri düzey")

# ================================================================ 9
print("\n=== 9. Balıkgözü: Kannala-Brandt ve cv2.fisheye ===")
Kf = np.array([[300.0, 0, 400], [0, 300, 400], [0, 0, 1]])
kf = np.array([0.03, -0.006, 0.001, -0.0002])
th = np.deg2rad(rng.uniform(0, 85, 500)); ph = rng.uniform(0, 2 * np.pi, 500)
xi, yi = np.tan(th) * np.cos(ph), np.tan(th) * np.sin(ph)                  # ideal normalleştirilmiş
xb, yb = kb_bozma(xi, yi, kf)
ub, vb = piksele(xb, yb, Kf)
cvb = cv2.fisheye.distortPoints(np.column_stack([xi, yi]).reshape(-1, 1, 2), Kf, kf).reshape(-1, 2)
print(f"NumPy KB ile fisheye.distortPoints en büyük fark = {np.abs(cvb - np.column_stack([ub, vb])).max():.2e} px")
thd = np.hypot(xb, yb)
th_g = kb_theta(thd, kf)
geri = np.column_stack([xb, yb]) * (np.tan(th_g) / thd)[:, None]
cvu = cv2.fisheye.undistortPoints(cvb.reshape(-1, 1, 2), Kf, kf).reshape(-1, 2)
print(f"NumPy ters (Newton) theta hatası en büyük = {np.abs(th_g - th).max():.2e} rad")
print(f"fisheye.undistortPoints ile NumPy ters: açı farkı en büyük = "
      f"{np.abs(np.arctan(np.hypot(*cvu.T)) - th).max():.2e} rad")
# Delikli kamera r = tan(theta): KB açılımı k = (1/3, 2/15, 17/315, 62/2835)
k_tan = np.array([1 / 3, 2 / 15, 17 / 315, 62 / 2835])
for der in (20, 40, 60, 75, 85):
    t = np.deg2rad(der)
    kbv = t * (1 + k_tan[0] * t**2 + k_tan[1] * t**4 + k_tan[2] * t**6 + k_tan[3] * t**8)
    print(f"  theta = {der:2d} derece: tan = {np.tan(t):8.4f}, KB(tan açılımı) = {kbv:8.4f}, eşit uzaklık (theta) = {t:.4f}")

# Sentetik balıkgözü: building.jpg'yi yatay 120 derece görüşlü delikli kamera say; KB ile balıkgözü kare üret
src = cv2.imread(str(veri_yolu("building.jpg")))
hs, ws = src.shape[:2]
fs_ = (ws / 2) / np.tan(np.deg2rad(60))
Ks = np.array([[fs_, 0, ws / 2], [0, fs_, hs / 2], [0, 0, 1]])
uu, vv = np.meshgrid(np.arange(800.0), np.arange(800.0))
xd_, yd_ = normale(uu, vv, Kf)
thd_ = np.hypot(xd_, yd_)
th_ = kb_theta(thd_, kf)
gecerli = th_ < np.deg2rad(89)
olcek = np.where(gecerli, np.tan(np.minimum(th_, np.deg2rad(89))) / np.maximum(thd_, 1e-12), 0)
mx_f, my_f = piksele(xd_ * olcek, yd_ * olcek, Ks)
mx_f[~gecerli] = -1; my_f[~gecerli] = -1
balik = cv2.remap(src, mx_f.astype(np.float32), my_f.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
fm1, fm2 = cv2.fisheye.initUndistortRectifyMap(Kf, kf, np.eye(3), Ks, (ws, hs), cv2.CV_32FC1)
us_, vs_ = np.meshgrid(np.arange(float(ws)), np.arange(float(hs)))
nm1, nm2 = piksele(*kb_bozma(*normale(us_, vs_, Ks), kf), Kf)
print(f"NumPy balıkgözü haritası ile fisheye.initUndistortRectifyMap en büyük fark = "
      f"{max(np.abs(fm1 - nm1).max(), np.abs(fm2 - nm2).max()):.2e} px")
geri_img = cv2.remap(balik, fm1, fm2, cv2.INTER_LINEAR)
ic_ = (slice(20, hs - 20), slice(20, ws - 20))
mse = np.mean((geri_img[ic_].astype(float) - src[ic_].astype(float)) ** 2)
print(f"balıkgözü -> delikli geri dönüş PSNR (kenar 20 px hariç) = {10*np.log10(255**2/mse):.2f} dB")
# Delikli görüş alanı ile balıkgözü görüş alanı: aynı 800 px genişlik, aynı f = 300
print(f"aynı f = 300, yarı genişlik 400 px: delikli yarı açı = {np.degrees(np.arctan(400/300)):.1f} derece, "
      f"eşit uzaklık yarı açı = {np.degrees(400/300):.1f} derece")

fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
tt = np.linspace(0, np.deg2rad(89), 300)
ax[0].plot(np.degrees(tt), np.tan(tt), label="delikli: r = tan θ")
ax[0].plot(np.degrees(tt), tt, label="eşit uzaklık: r = θ")
ax[0].plot(np.degrees(tt), tt * (1 + kf[0]*tt**2 + kf[1]*tt**4 + kf[2]*tt**6 + kf[3]*tt**8), "--", label="KB (bu dersin k)")
ax[0].set_ylim(0, 4); ax[0].set_xlabel("θ (derece)"); ax[0].set_ylabel("r (f = 1)"); ax[0].legend(); ax[0].grid(alpha=.3)
ax[0].set_title("Izdüşüm eğrileri")
ax[1].imshow(cv2.cvtColor(balik, cv2.COLOR_BGR2RGB)); ax[1].set_title("Sentetik balıkgözü (KB)"); ax[1].axis("off")
ax[2].imshow(cv2.cvtColor(geri_img, cv2.COLOR_BGR2RGB)); ax[2].set_title("fisheye.initUndistortRectifyMap + remap"); ax[2].axis("off")
fig.tight_layout(); fig.savefig(CIKTI / "0002_balikgozu.png", dpi=110); plt.close(fig)

# Bozulma ızgarası şekli: fıçı, yastık, teğetsel
fig, ax = plt.subplots(1, 3, figsize=(13, 4.4))
dogrular = np.linspace(-0.6, 0.6, 9)
s = np.linspace(-0.6, 0.6, 200)
for a_, Dg, bas in ((ax[0], (-0.3, 0, 0, 0, 0), "Fıçı: k1 = -0,3"), (ax[1], (0.3, 0, 0, 0, 0), "Yastık: k1 = +0,3"),
                    (ax[2], (0, 0, 0.03, 0.03, 0), "Teğetsel: p1 = p2 = 0,03")):
    for c in dogrular:
        for xx, yy in ((s, np.full_like(s, c)), (np.full_like(s, c), s)):
            a_.plot(xx, yy, color="0.8", lw=0.8)
            a_.plot(*bozma(xx, yy, Dg), color="C0", lw=1.2)
    a_.set_aspect("equal"); a_.set_xlim(-0.8, 0.8); a_.set_ylim(-0.8, 0.8); a_.set_title(bas)
fig.tight_layout(); fig.savefig(CIKTI / "0002_bozulma_izgarasi.png", dpi=110); plt.close(fig)
print("\nPNG: 0002_duzeltme_alpha.png, 0002_balikgozu.png, 0002_bozulma_izgarasi.png")
