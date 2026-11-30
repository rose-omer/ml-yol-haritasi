"""Ders 0015 — Sekiz nokta algoritması.

Bölümler:
  1. Elle örnek: bir eşleşmenin satırı, Hartley T, rank 2 zorlaması, yedi nokta kübiği, Sampson uzaklığı
  2. Sentetik sahne: gürültüsüz veride 8 nokta F'yi buluyor mu? Koşul sayısı ve alt sınır
  3. Gürültü deneyi: normalleştirmesiz, normalleştirmeli ve cv2.FM_8POINT (sigma ve N taraması)
  4. Yedi nokta algoritması: kübik, üç kök, cv2.FM_7POINT ile karşılaştırma
  5. RANSAC + Sampson eşiği: kendi döngümüz ve cv2.findFundamentalMat yöntemleri
  6. Altın standart: yeniden projeksiyon hatasının Levenberg-Marquardt ile en küçüklenmesi
  7. Dejenere yapılandırma: düzlem sahne (sentetik ve gerçek satranç tahtası)
  8. Gerçek çift: aloeL/R (düzeltilmiş çift), SIFT + RANSAC, yatay epipolar doğrular
Bu derste kamera karesi yerine OpenCV örnek görüntüleri kullanılır (asama-4/veri/opencv).
Yalnız CPU, yaklaşık 15 saniye. Tohum sabit.
"""
import sys
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")                      # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares
from scipy.stats import chi2

sys.stdout.reconfigure(encoding="utf-8")   # Windows konsolunda Türkçe harf
KOK = Path(__file__).resolve().parent.parent
VERI = KOK / "veri" / "opencv"
CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
np.set_printoptions(precision=5, suppress=True)
rng = np.random.default_rng(0)             # tohum sabit
cv2.setRNGSeed(0)                          # OpenCV RANSAC örneklemesi de sabit
ADRES = "https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/"


def veri_yolu(ad):
    """Örnek dosyanın yolunu döndürür; yoksa indirme adresini yazar ve çıkar."""
    yol = VERI / ad
    if not yol.exists():
        print(f"{yol} yok. İndir: {ADRES}{ad}")
        sys.exit(1)
    return yol


# ---------------------------------------------------------------- temel araçlar
def capraz(v):
    """[v]_x: capraz(v) @ w == np.cross(v, w)."""
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def hom(p):
    """(N, 2) -> (N, 3): sona 1 ekle."""
    return np.c_[p, np.ones(len(p))]


def satirlar(x1, x2):
    """A matrisi: her eşleşme bir satır. f = F.ravel() (satır sırası) ile x2^T F x1 = A f."""
    x, y = x1[:, 0], x1[:, 1]
    u, v = x2[:, 0], x2[:, 1]
    one = np.ones(len(x1))
    return np.c_[u * x, u * y, u, v * x, v * y, v, x, y, one]


def normallestirme(p):
    """Hartley: ağırlık merkezi orijine, ortalama uzaklık sqrt(2). 3x3 T döner."""
    m = p.mean(axis=0)
    s = np.sqrt(2) / np.mean(np.linalg.norm(p - m, axis=1))
    return np.array([[s, 0, -s * m[0]], [0, s, -s * m[1]], [0, 0, 1]])


def uygula(T, p):
    """T ile dönüştür ve homojen olmayan koordinata dön."""
    q = (T @ hom(p).T).T
    return q[:, :2] / q[:, 2:]


def rank2(F):
    """En küçük tekil değeri sıfırla: Frobenius normunda en yakın rank 2 matris."""
    U, s, Vt = np.linalg.svd(F)
    return U @ np.diag([s[0], s[1], 0.0]) @ Vt


def birim(F):
    """Ölçek ve işaret belirsizliğini kaldır: ||F||_F = 1, en büyük mutlak eleman pozitif."""
    F = F / np.linalg.norm(F)
    return F * np.sign(F.flat[np.argmax(np.abs(F))])


def fark(F, G):
    """İki F arasındaki uzaklık (ölçek ve işaretten bağımsız)."""
    F, G = F / np.linalg.norm(F), G / np.linalg.norm(G)
    return min(np.linalg.norm(F - G), np.linalg.norm(F + G))


def sekiz_nokta(x1, x2, normalize=True):
    """(Normalleştirilmiş) 8 nokta: x2^T F x1 = 0. N >= 8."""
    if normalize:
        T1, T2 = normallestirme(x1), normallestirme(x2)
        a, b = uygula(T1, x1), uygula(T2, x2)
    else:
        T1 = T2 = np.eye(3)
        a, b = x1, x2
    A = satirlar(a, b)
    _, _, Vt = np.linalg.svd(A)
    Fh = rank2(Vt[-1].reshape(3, 3))        # en küçük tekil değerin sağ tekil vektörü
    return birim(T2.T @ Fh @ T1)            # geri dönüşüm F = T'^T F^ T


def kubik_katsayi(F1, F2):
    """det(a F1 + (1-a) F2) = c3 a^3 + c2 a^2 + c1 a + c0; dört noktada değerlendirip çözer."""
    a = np.array([0.0, 1.0, -1.0, 2.0])
    d = [np.linalg.det(t * F1 + (1 - t) * F2) for t in a]
    V = np.vander(a, 4)                     # sütunlar: a^3, a^2, a, 1
    return np.linalg.solve(V, d)


def yedi_nokta(x1, x2):
    """Yedi nokta: 1 ya da 3 çözüm döner (liste)."""
    T1, T2 = normallestirme(x1), normallestirme(x2)
    A = satirlar(uygula(T1, x1), uygula(T2, x2))      # 7 x 9
    _, _, Vt = np.linalg.svd(A)
    F1, F2 = Vt[-1].reshape(3, 3), Vt[-2].reshape(3, 3)  # sıfır uzayının iki tabanı
    kok = np.roots(kubik_katsayi(F1, F2))
    gercek = kok[np.abs(kok.imag) < 1e-8].real
    return [birim(T2.T @ (t * F1 + (1 - t) * F2) @ T1) for t in gercek]


def sampson(F, x1, x2):
    """Sampson uzaklığı (piksel). x2^T F x1 / sqrt((Fx1)1^2+(Fx1)2^2+(F^T x2)1^2+(F^T x2)2^2)."""
    a, b = hom(x1), hom(x2)
    Fx1 = a @ F.T                            # her satır F x1
    Ftx2 = b @ F                             # her satır F^T x2
    e = np.sum(b * Fx1, axis=1)
    pay = Fx1[:, 0]**2 + Fx1[:, 1]**2 + Ftx2[:, 0]**2 + Ftx2[:, 1]**2
    return np.abs(e) / np.sqrt(pay)


def epi_hata(F, x1, x2):
    """Simetrik epipolar uzaklık RMS (piksel): x2'nin Fx1 doğrusuna, x1'in F^T x2 doğrusuna uzaklığı."""
    a, b = hom(x1), hom(x2)
    Fx1, Ftx2 = a @ F.T, b @ F
    e = np.sum(b * Fx1, axis=1)
    d2 = e / np.hypot(Fx1[:, 0], Fx1[:, 1])
    d1 = e / np.hypot(Ftx2[:, 0], Ftx2[:, 1])
    return np.sqrt(np.mean((d1**2 + d2**2) / 2))


# ---------------------------------------------------------------- sentetik iki kamera
K = np.array([[800.0, 0, 640], [0, 800.0, 360], [0, 0, 1]])
GEN, YUK = 1280, 720
R = cv2.Rodrigues(np.deg2rad(np.array([3.0, -8.0, 2.0])))[0]   # X2 = R X1 + t
t = np.array([-1.0, 0.1, 0.15])
Ki = np.linalg.inv(K)
F_GT = birim(Ki.T @ capraz(t) @ R @ Ki)     # Ders 0014: F = K'^-T [t]x R K^-1


def izdusur(X, P_R, P_t):
    Xc = X @ P_R.T + P_t
    p = Xc @ K.T
    return p[:, :2] / p[:, 2:], Xc[:, 2]


def sahne(n, duzlem=None):
    """Görüntü içinde ve iki kameranın önünde n nokta. duzlem=(n, d): n^T X = d."""
    x1s, x2s = [], []
    while sum(len(a) for a in x1s) < n:
        X = rng.uniform([-4, -2.5, 5], [4, 2.5, 12], size=(4 * n, 3))
        if duzlem is not None:
            nv, d = duzlem                   # Z'yi düzlemden çöz
            X[:, 2] = (d - nv[0] * X[:, 0] - nv[1] * X[:, 1]) / nv[2]
        p1, z1 = izdusur(X, np.eye(3), np.zeros(3))
        p2, z2 = izdusur(X, R, t)
        ic = (z1 > 0) & (z2 > 0) & np.all((p1 >= 0) & (p1 < [GEN, YUK]), 1) \
            & np.all((p2 >= 0) & (p2 < [GEN, YUK]), 1)
        x1s.append(p1[ic])
        x2s.append(p2[ic])
    return np.vstack(x1s)[:n], np.vstack(x2s)[:n]


X1_TEST, X2_TEST = sahne(1000)              # F'yi ölçmek için gürültüsüz test noktaları


def hata_px(F):
    return epi_hata(F, X1_TEST, X2_TEST)


def cv_F(x1, x2, yontem, *arg):
    F, m = cv2.findFundamentalMat(x1.astype(np.float64), x2.astype(np.float64), yontem, *arg)
    return F, (None if m is None else m.ravel().astype(bool))


# ================================================================ 1. Elle örnek
print("=== 1. Elle örnek ===")
xa, xb = np.array([[2.0, 1.0]]), np.array([[3.0, -1.0]])
satir = satirlar(xa, xb)[0]
F_D = np.array([[0.0, 0, 0], [0, 0, -1], [0, 1, 0]])          # düzeltilmiş çiftin F'si
print("satır [x'x x'y x' y'x y'y y' x y 1]:", satir)
print("satır . f =", satir @ F_D.ravel(), "  x'^T F x =", (hom(xb) @ F_D @ hom(xa).T).item())
pk = np.array([[640.0, 360.0]]), np.array([[600.0, 380.0]])
sk = satirlar(*pk)[0]
print("piksel satırı:", sk, " en büyük/en küçük =", sk.max() / sk.min())
P4 = np.array([[0.0, 0], [4, 0], [4, 2], [0, 2]])
T4 = normallestirme(P4)
print("T (4 nokta):\n", T4)
print("normalleştirilmiş noktalar:\n", uygula(T4, P4), " uzaklıklar:", np.linalg.norm(uygula(T4, P4), axis=1))
Fs = np.array([[0.2, 0, 0], [0, 0, -1], [0, 1, 0]])
print("F^ tekil değerleri:", np.linalg.svd(Fs, compute_uv=False))
F2r = rank2(Fs)
print("rank 2 F:\n", F2r, "\n||F^ - F||_F =", np.linalg.norm(Fs - F2r))
print("F'nin sağ sıfır vektörü (epipol e):", np.linalg.svd(F2r)[2][-1])
F1d, F2d = np.diag([2.0, -1, 1]), np.diag([-1.0, 1, 0])
c = kubik_katsayi(F1d, F2d)
print("kübik katsayılar [a^3 a^2 a 1]:", c, " kökler:", np.sort(np.roots(c).real))
for a_ in np.sort(np.roots(c).real):
    print(f"  a = {a_:.6f}: diag = {np.diag(a_ * F1d + (1 - a_) * F2d)}")
print("Sampson d_S =", sampson(F_D, xa, xb)[0], "  epipolar uzaklık (2. görüntü) =",
      abs(satir @ F_D.ravel()) / np.hypot(*(F_D @ hom(xa)[0])[:2]))
w_, p_ = np.array([0.5, 0.7]), 0.99
for s_ in (7, 8):
    print(f"RANSAC yineleme s={s_}:", np.ceil(np.log(1 - p_) / np.log(1 - w_**s_)).astype(int), "(w = 0,5 ve 0,7)")
print("chi2_1 %95 =", chi2.ppf(0.95, 1), " karekök =", np.sqrt(chi2.ppf(0.95, 1)))
# 8 düzeltilmiş eşleşme: y' = y, x' = x - d (d derinliğe göre değişir)
x8 = np.array([[1.0, 0], [3, 1], [0, 2], [2, 3], [4, 4], [1, 5], [5, 1], [3, 6]])
d8 = np.array([1.0, 2, 1, 3, 2, 1, 4, 2])
F8 = sekiz_nokta(x8, x8 - np.c_[d8, np.zeros(8)], normalize=False)
print("8 düzeltilmiş eşleşmeden F:\n", F8, "\nF_D ile fark:", fark(F8, F_D))
print("A'nın rütbesi:", np.linalg.matrix_rank(satirlar(x8, x8 - np.c_[d8, np.zeros(8)])))

# ================================================================ 2. Gürültüsüz sahne ve koşul sayısı
print("\n=== 2. Gürültüsüz sahne, koşul sayısı ===")
print("F_gerçek (birim):\n", F_GT)
x1, x2 = sahne(50)
for ad, nm in (("normalleştirmesiz", False), ("normalleştirmeli", True)):
    F = sekiz_nokta(x1, x2, nm)
    print(f"{ad:18s} fark = {fark(F, F_GT):.2e}  max|x'^T F x| = {np.abs(np.sum(hom(x2) @ F * hom(x1), 1)).max():.2e}"
          f"  test hatası = {hata_px(F):.2e} px")
x1n = x1 + rng.normal(0, 1.0, x1.shape)
x2n = x2 + rng.normal(0, 1.0, x2.shape)
for ad, (a, b) in (("ham piksel", (x1n, x2n)),
                   ("Hartley", (uygula(normallestirme(x1n), x1n), uygula(normallestirme(x2n), x2n)))):
    A = satirlar(a, b)
    s = np.linalg.svd(A, compute_uv=False)
    kol = np.sort(np.linalg.norm(A, axis=0))
    alt = kol[-1] / np.hypot(kol[0], kol[1])
    print(f"{ad:10s} sigma1 = {s[0]:.3e} sigma8 = {s[7]:.3e} sigma9 = {s[8]:.3e} "
          f"kappa = sigma1/sigma8 = {s[0] / s[7]:.3e}  alt sınır = {alt:.3e}")
    print(f"{'':10s} sütun normları (küçükten büyüğe): {kol}")

# ================================================================ 3. Gürültü deneyi
print("\n=== 3. Gürültü deneyi (medyan test hatası, px; 200 deneme) ===")
SIG = [0.1, 0.25, 0.5, 1.0, 2.0, 4.0]
NS = [8, 12, 20, 50, 100, 200]
DENEME = 200


def deney(n, sig):
    h = np.zeros((DENEME, 3))
    f64 = f32 = 0.0
    for k in range(DENEME):
        a, b = sahne(n)
        a = a + rng.normal(0, sig, a.shape)
        b = b + rng.normal(0, sig, b.shape)
        Fr, Fn = sekiz_nokta(a, b, False), sekiz_nokta(a, b, True)
        Fc, _ = cv_F(a, b, cv2.FM_8POINT)
        h[k] = hata_px(Fr), hata_px(Fn), hata_px(Fc)
        f64 = max(f64, fark(Fn, Fc))
        a32, b32 = a.astype(np.float32).astype(float), b.astype(np.float32).astype(float)
        f32 = max(f32, fark(sekiz_nokta(a32, b32), Fc))    # OpenCV noktaları float32'ye çevirir
    return np.median(h, axis=0), np.array([f64, f32])


t0 = time.perf_counter()
sig_tab, n_tab, en_fark = [], [], np.zeros(2)
print(" sigma  N  | ham       Hartley   cv2.FM_8POINT")
for sig in SIG:
    m, f_ = deney(50, sig)
    sig_tab.append(m)
    en_fark = np.maximum(en_fark, f_)
    print(f" {sig:5.2f} 50  | {m[0]:8.3f}  {m[1]:8.3f}  {m[2]:8.3f}")
for n in NS:
    m, f_ = deney(n, 1.0)
    n_tab.append(m)
    en_fark = np.maximum(en_fark, f_)
    print(f"  1.00 {n:3d} | {m[0]:8.3f}  {m[1]:8.3f}  {m[2]:8.3f}")
sig_tab, n_tab = np.array(sig_tab), np.array(n_tab)
print(f"kendi Hartley ile cv2.FM_8POINT en büyük fark: float64 girdi = {en_fark[0]:.2e}, "
      f"float32'ye yuvarlanmış girdi = {en_fark[1]:.2e} (eşik 1e-6)")
print(f"oran ham/Hartley (sigma=1, N=50) = {sig_tab[3, 0] / sig_tab[3, 1]:.1f}")
print(f"süre: {time.perf_counter() - t0:.1f} s")

fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
for j, (ad, st) in enumerate((("ham piksel", "o-"), ("Hartley", "s-"), ("cv2.FM_8POINT", "x--"))):
    ax[0].loglog(SIG, sig_tab[:, j], st, label=ad)
    ax[1].loglog(NS, n_tab[:, j], st, label=ad)
ax[0].set_xlabel("gürültü σ (piksel)")
ax[0].set_ylabel("medyan epipolar hata (piksel)")
ax[0].set_title("N = 50 eşleşme")
ax[1].set_xlabel("eşleşme sayısı N")
ax[1].set_title("σ = 1 piksel")
for a in ax:
    a.grid(True, which="both", alpha=0.3)
    a.legend()
fig.tight_layout()
fig.savefig(CIKTI / "0015_gurultu_hata.png", dpi=120)
plt.close(fig)

# ================================================================ 4. Yedi nokta
print("\n=== 4. Yedi nokta ===")
a7, b7 = sahne(7)
F7 = yedi_nokta(a7, b7)
print("gerçek kök sayısı:", len(F7))
for i, F in enumerate(F7):
    print(f"  çözüm {i}: det = {np.linalg.det(F):.1e}  max|x'^T F x| = "
          f"{np.abs(np.sum(hom(b7) @ F * hom(a7), 1)).max():.1e}  F_gerçek ile fark = {fark(F, F_GT):.2e}")
Fc7, _ = cv_F(a7, b7, cv2.FM_7POINT)
Fc7 = Fc7.reshape(-1, 3, 3)
print("cv2.FM_7POINT çözüm sayısı:", len(Fc7), " eşleşme farkları:",
      [f"{min(fark(F, G) for G in Fc7):.1e}" for F in F7])
say = np.zeros(4, int)
for _ in range(1000):
    say[len(yedi_nokta(*sahne(7)))] += 1
print("1000 rastgele 7'li örnekte gerçek kök sayısı dağılımı (0,1,2,3):", say)

# ================================================================ 5. RANSAC
print("\n=== 5. RANSAC + Sampson eşiği ===")
SIGMA = 1.0
ESIK = np.sqrt(chi2.ppf(0.95, 1)) * SIGMA             # Sampson eşiği (piksel)


def ransac_F(x1, x2, esik, p=0.99, maks=10000):
    """8 noktalık en küçük örnek, Sampson eşiği, uyarlamalı yineleme sayısı."""
    n = len(x1)
    en_iyi = np.zeros(n, bool)
    gerek, i = maks, 0
    while i < min(gerek, maks):
        i += 1
        o = rng.choice(n, 8, replace=False)
        F = sekiz_nokta(x1[o], x2[o])
        ic = sampson(F, x1, x2) < esik
        if ic.sum() > en_iyi.sum():
            en_iyi = ic
            w = ic.mean()
            gerek = int(np.ceil(np.log(1 - p) / np.log(1 - w**8))) if w < 1 else 1
    F = sekiz_nokta(x1[en_iyi], x2[en_iyi])           # iç değerlerle yeniden kestirim
    ic = sampson(F, x1, x2) < esik                    # son maske
    return F, ic, i


n_ic, n_dis = 200, 100
a, b = sahne(n_ic)
gercek_ic = np.r_[np.ones(n_ic, bool), np.zeros(n_dis, bool)]
x1r = np.vstack([a + rng.normal(0, SIGMA, a.shape), rng.uniform([0, 0], [GEN, YUK], (n_dis, 2))])
x2r = np.vstack([b + rng.normal(0, SIGMA, b.shape), rng.uniform([0, 0], [GEN, YUK], (n_dis, 2))])
print(f"{n_ic} iç + {n_dis} aykırı (w = {n_ic / (n_ic + n_dis):.3f}), sigma = {SIGMA}, "
      f"Sampson eşiği = {ESIK:.3f} px, epipolar eşik = {ESIK * np.sqrt(2):.3f} px")


def rapor(ad, F, m, sure):
    if m is None:
        print(f"{ad:22s} test hatası = {hata_px(F):8.3f} px  ({sure * 1e3:.1f} ms)")
        return
    tp = (m & gercek_ic).sum()
    print(f"{ad:22s} iç = {m.sum():3d}  kesinlik = {tp / max(m.sum(), 1):.3f}  duyarlılık = {tp / n_ic:.3f}"
          f"  test hatası = {hata_px(F):7.3f} px  ({sure * 1e3:.1f} ms)")


t0 = time.perf_counter()
F_hepsi = sekiz_nokta(x1r, x2r)
rapor("8 nokta (hepsi)", F_hepsi, None, time.perf_counter() - t0)
t0 = time.perf_counter()
F_r, ic_r, yin = ransac_F(x1r, x2r, ESIK)
rapor(f"kendi RANSAC ({yin} yin.)", F_r, ic_r, time.perf_counter() - t0)
for ad, yontem, arg in (("cv2.FM_RANSAC", cv2.FM_RANSAC, (ESIK * np.sqrt(2), 0.99)),
                        ("cv2.FM_LMEDS", cv2.FM_LMEDS, (ESIK * np.sqrt(2), 0.99)),
                        ("cv2.USAC_DEFAULT", cv2.USAC_DEFAULT, (ESIK * np.sqrt(2), 0.99)),
                        ("cv2.USAC_ACCURATE", cv2.USAC_ACCURATE, (ESIK * np.sqrt(2), 0.99)),
                        ("cv2.USAC_MAGSAC", cv2.USAC_MAGSAC, (ESIK * np.sqrt(2), 0.99))):
    t0 = time.perf_counter()
    F, m = cv_F(x1r, x2r, yontem, *arg)
    rapor(ad, F, m, time.perf_counter() - t0)
    if ad == "cv2.FM_RANSAC":
        print(f"{'':22s} kendi RANSAC ile F farkı = {fark(F, F_r):.2e}")
dS = sampson(F_r, x1r[gercek_ic], x2r[gercek_ic])
print(f"gerçek iç değerlerde Sampson^2/sigma^2 ortalaması = {np.mean(dS**2) / SIGMA**2:.3f} (kuram ~1), "
      f"eşiği aşan oran = {np.mean(dS > ESIK):.3f} (kuram ~0,05)")

# ================================================================ 6. Altın standart
print("\n=== 6. Altın standart (gold standard) ===")


def altin_standart(F0, x1, x2):
    """P = [I|0], P' = [M|t'], X_i: 4N yeniden projeksiyon artığını LM ile küçült.
    Hesap Hartley koordinatlarında, artık pikselde."""
    T1, T2 = normallestirme(x1), normallestirme(x2)
    T1i, T2i = np.linalg.inv(T1), np.linalg.inv(T2)
    Fn = np.linalg.inv(T2).T @ F0 @ T1i              # F^ = T'^-T F T^-1
    e2 = np.linalg.svd(Fn)[0][:, 2]                  # F^T e' = 0: sol sıfır vektörü
    P2 = np.c_[capraz(e2) @ Fn, e2]                  # P' = [[e']x F | e']
    P1 = np.c_[np.eye(3), np.zeros(3)]
    Xh = cv2.triangulatePoints(P1, P2, uygula(T1, x1).T, uygula(T2, x2).T)   # Ders 0017
    X = (Xh[:3] / Xh[3]).T

    def artik(p):
        P = p[:12].reshape(3, 4)
        Xs = p[12:].reshape(-1, 3)
        q1 = Xs @ T1i.T                              # piksel = T^-1 [I|0] X
        q2 = (np.c_[Xs, np.ones(len(Xs))] @ P.T) @ T2i.T
        return np.r_[(q1[:, :2] / q1[:, 2:] - x1).ravel(), (q2[:, :2] / q2[:, 2:] - x2).ravel()]

    p0 = np.r_[P2.ravel(), X.ravel()]
    r0 = artik(p0)
    sonuc = least_squares(artik, p0, method="lm", x_scale="jac")
    P = sonuc.x[:12].reshape(3, 4)
    F = birim(T2.T @ capraz(P[:, 3]) @ P[:, :3] @ T1)   # F = [t']x M, geri dönüşüm
    return F, r0, sonuc


xi1, xi2 = x1r[ic_r], x2r[ic_r]
t0 = time.perf_counter()
F_gs, r0, sonuc = altin_standart(F_r, xi1, xi2)
Ni = len(xi1)
print(f"iç değer sayısı N = {Ni}, parametre = 12 + 3N = {12 + 3 * Ni}, artık = 4N = {4 * Ni}")
print(f"başlangıç RMS (koordinat başına) = {np.sqrt(np.mean(r0**2)):.4f} px")
print(f"LM sonu   RMS (koordinat başına) = {np.sqrt(np.mean(sonuc.fun**2)):.4f} px "
      f"(kuram sigma*sqrt((N-7)/(4N)) = {SIGMA * np.sqrt((Ni - 7) / (4 * Ni)):.4f}); "
      f"değerlendirme = {sonuc.nfev}, süre = {time.perf_counter() - t0:.2f} s")
print(f"test hatası: 8 nokta (RANSAC iç) = {hata_px(F_r):.4f} px -> altın standart = {hata_px(F_gs):.4f} px")
print(f"altın standart F rütbesi: tekil değerler = {np.linalg.svd(F_gs, compute_uv=False)}")
iyi, top = 0, 30
gs_h, en_h, rms_h = [], [], []
for _ in range(top):                                  # tek örnek şans olmasın: 30 tekrar
    a, b = sahne(100)
    a, b = a + rng.normal(0, SIGMA, a.shape), b + rng.normal(0, SIGMA, b.shape)
    Fe = sekiz_nokta(a, b)
    Fg, _, so = altin_standart(Fe, a, b)
    rms_h.append(np.sqrt(np.mean(so.fun**2)))
    en_h.append(hata_px(Fe))
    gs_h.append(hata_px(Fg))
    iyi += hata_px(Fg) < hata_px(Fe)
print(f"30 tekrar (N=100, sigma=1): medyan test hatası 8 nokta = {np.median(en_h):.4f}, "
      f"altın standart = {np.median(gs_h):.4f}; altın standart daha iyi: {iyi}/{top}")
print(f"30 tekrarda LM sonu RMS medyanı = {np.median(rms_h):.4f} px "
      f"(kuram sqrt(93/400) = {np.sqrt(93 / 400):.4f})")

# ================================================================ 7. Dejenere: düzlem sahne
print("\n=== 7. Dejenere yapılandırma: düzlem sahne ===")
nv, dd = np.array([0.3, -0.2, 1.0]), 8.0              # düzlem: n^T X = d (kamera 1 çerçevesi)
pa, pb = sahne(50, duzlem=(nv, dd))
s = np.linalg.svd(satirlar(uygula(normallestirme(pa), pa), uygula(normallestirme(pb), pb)),
                  compute_uv=False)
print("düzlem, gürültüsüz: sigma_i/sigma_1 =", s / s[0])
print("sıfır sayılan tekil değer (< 1e-10):", int(np.sum(s / s[0] < 1e-10)))
Fp = sekiz_nokta(pa, pb)
print(f"8 nokta: düzlem noktalarında max Sampson = {sampson(Fp, pa, pb).max():.1e} px, "
      f"genel test hatası = {hata_px(Fp):.1f} px, F_gerçek ile fark = {fark(Fp, F_GT):.3f}")
H = K @ (R + np.outer(t, nv) / dd) @ Ki               # x' ~ H x (düzlem homografisi)
for k in range(3):
    v = rng.normal(size=3)
    Fv = capraz(v) @ H
    print(f"  rastgele v{k}: F = [v]x H için max|x'^T F x| / ||F|| = "
          f"{np.abs(np.sum(hom(pb) @ Fv * hom(pa), 1)).max() / np.linalg.norm(Fv):.1e}")
gl = cv2.imread(str(veri_yolu("left01.jpg")), cv2.IMREAD_GRAYSCALE)
gr = cv2.imread(str(veri_yolu("right01.jpg")), cv2.IMREAD_GRAYSCALE)
kr = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)
okl, cl = cv2.findChessboardCorners(gl, (9, 6))
okr, cr = cv2.findChessboardCorners(gr, (9, 6))
cl = cv2.cornerSubPix(gl, cl, (11, 11), (-1, -1), kr).reshape(-1, 2).astype(np.float64)
cr = cv2.cornerSubPix(gr, cr, (11, 11), (-1, -1), kr).reshape(-1, 2).astype(np.float64)
s = np.linalg.svd(satirlar(uygula(normallestirme(cl), cl), uygula(normallestirme(cr), cr)),
                  compute_uv=False)
print(f"satranç tahtası left01/right01 ({len(cl)} köşe): sigma_i/sigma_1 =", s / s[0])
s_gen = np.linalg.svd(satirlar(uygula(normallestirme(x1n), x1n), uygula(normallestirme(x2n), x2n)),
                      compute_uv=False)
print("karşılaştırma, genel 3B sahne (sigma=1, N=50): sigma_i/sigma_1 =", s_gen / s_gen[0])
s_plan = s
fig, ax = plt.subplots(figsize=(6.5, 3.6))
ss = np.linalg.svd(satirlar(uygula(normallestirme(pa), pa), uygula(normallestirme(pb), pb)), compute_uv=False)
for ad, v_, st in (("genel 3B sahne, σ=1", s_gen, "o-"), ("düzlem, gürültüsüz", ss, "s-"),
                   ("satranç tahtası (gerçek)", s_plan, "^-")):
    ax.semilogy(np.arange(1, 10), np.maximum(v_ / v_[0], 1e-17), st, label=ad)
ax.set_xlabel("tekil değer sırası i")
ax.set_ylabel(r"$\sigma_i/\sigma_1$")
ax.set_title("Normalleştirilmiş A'nın tekil değerleri")
ax.grid(True, which="both", alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(CIKTI / "0015_tekil_degerler.png", dpi=120)
plt.close(fig)

# ================================================================ 8. Gerçek çift: aloe
print("\n=== 8. Gerçek çift: aloeL / aloeR ===")
L = cv2.imread(str(veri_yolu("aloeL.jpg")))
Rr = cv2.imread(str(veri_yolu("aloeR.jpg")))
print("boyut:", L.shape)
sift = cv2.SIFT_create(nfeatures=3000)
kl, dl = sift.detectAndCompute(cv2.cvtColor(L, cv2.COLOR_BGR2GRAY), None)
kr_, dr = sift.detectAndCompute(cv2.cvtColor(Rr, cv2.COLOR_BGR2GRAY), None)
es = cv2.BFMatcher(cv2.NORM_L2).knnMatch(dl, dr, k=2)
iyi_es = [m for m, n in es if m.distance < 0.75 * n.distance]      # Lowe oran testi (Ders 0009)
pl = np.array([kl[m.queryIdx].pt for m in iyi_es], np.float64)
pr = np.array([kr_[m.trainIdx].pt for m in iyi_es], np.float64)
print("SIFT anahtar nokta:", len(kl), len(kr_), " oran testinden geçen eşleşme:", len(pl))
t0 = time.perf_counter()
Fa, ica, yin = ransac_F(pl, pr, ESIK)
sure = time.perf_counter() - t0
Fm, mm = cv_F(pl, pr, cv2.USAC_MAGSAC, ESIK * np.sqrt(2), 0.999)
print(f"kendi RANSAC: iç = {ica.sum()}/{len(pl)}, yineleme = {yin}, süre = {sure * 1e3:.0f} ms")
print(f"cv2.USAC_MAGSAC: iç = {mm.sum()}/{len(pl)}, iki maskenin ortak iç sayısı = {(mm & ica).sum()}")
print("kendi F (birim):\n", Fa)
print(f"iki kestirim arası fark (kendi, MAGSAC) = {fark(Fa, Fm):.4f}")
for ad, F in (("kendi F", Fa), ("MAGSAC F", Fm), ("F_D (y' = y)", F_D)):
    d_ = sampson(F, pl, pr)
    print(f"{ad:13s} Sampson RMS (kendi iç değerler) = {np.sqrt(np.mean(d_[ica]**2)):.3f} px, "
          f"eşik altı eşleşme = {(d_ < ESIK).sum()}")
U_, _, Vt_ = np.linalg.svd(Fa)
e1, e2 = Vt_[-1], U_[:, 2]                          # F e = 0, F^T e' = 0
print(f"epipoller (piksel): e = ({e1[0] / e1[2]:.0f}, {e1[1] / e1[2]:.0f}), "
      f"e' = ({e2[0] / e2[2]:.0f}, {e2[1] / e2[2]:.0f})  görüntü genişliği = {L.shape[1]}")
dy = pr[ica, 1] - pl[ica, 1]
print("iç değerlerde y' - y yüzdelikleri (1, 5, 50, 95, 99):", np.percentile(dy, [1, 5, 50, 95, 99]))
print("iç değerlerde disparite x - x' yüzdelikleri (5, 50, 95):",
      np.percentile(pl[ica, 0] - pr[ica, 0], [5, 50, 95]))
s = np.linalg.svd(satirlar(uygula(normallestirme(pl[ica]), pl[ica]),
                           uygula(normallestirme(pr[ica]), pr[ica])), compute_uv=False)
print("normalleştirilmiş A (iç değerler): sigma_7..9 / sigma_1 =", s[6:] / s[0])

fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
ax[0].imshow(cv2.cvtColor(L, cv2.COLOR_BGR2RGB))
ax[1].imshow(cv2.cvtColor(Rr, cv2.COLOR_BGR2RGB))
sec = np.flatnonzero(ica)[np.linspace(0, ica.sum() - 1, 12).astype(int)]
renk = plt.cm.tab20(np.linspace(0, 1, len(sec)))
W = L.shape[1]
for j, k in enumerate(sec):
    ax[0].plot(*pl[k], "o", color=renk[j], ms=6, mec="k")
    a_, b_, c_ = Fa @ np.r_[pl[k], 1]
    ax[1].plot([0, W - 1], [-c_ / b_, -(a_ * (W - 1) + c_) / b_], "-", color=renk[j], lw=1.2)
    ax[1].plot(*pr[k], "o", color=renk[j], ms=6, mec="k")
ax[0].set_title("aloeL: 12 iç değer")
ax[1].set_title("aloeR: epipolar doğrular l' = F x")
for a in ax:
    a.set_axis_off()
fig.tight_layout()
fig.savefig(CIKTI / "0015_aloe_epipolar.png", dpi=100)
plt.close(fig)
print("\nPNG:", "0015_gurultu_hata.png", "0015_tekil_degerler.png", "0015_aloe_epipolar.png")
