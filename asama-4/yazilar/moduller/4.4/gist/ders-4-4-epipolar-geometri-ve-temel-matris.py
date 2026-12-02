"""Ders 0014 — Epipolar geometri ve temel matris.

Bölümler:
  1. Elle örnek: [t]x, E = [t]x R, F = K'^-T E K^-1, kısıt, epipolar doğrular, epipoller,
     doğruya uzaklık ve Sampson uzaklığı (cv2.sampsonDistance ile karşılaştırma)
  2. Çapraz çarpım matrisi: özellikler ve (Ma)x(Mb) = det(M) M^-T (a x b) özdeşliği
  3. Sentetik iki kamera: F'yi K, K', R, t'den kurma; kısıt, epipol, rütbe, F = [e']x H_inf;
     karşıt yön: rütbe-2 matristen K', R, t kurma
  4. Gürültü: epipolar uzaklık, Sampson ve kesin geometrik hata (cv2.correctMatches)
  5. Arama daralması: 2B aramadan 1B şeride
  6. Saf dönme: F = 0, homografi ve (7.13) sisteminin 3 boyutlu sıfır uzayı
  7. Gerçek kare çifti (OpenCV örneği left/right): stereoCalibrate, F'yi K, R, t'den kurma,
     epipolar doğru çizimi
Bu derste kamera karesi yerine OpenCV örnek görüntüleri kullanılır (asama-4/veri/opencv).
Yalnız CPU, birkaç saniye. Tohum sabit.
"""
import sys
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
np.set_printoptions(precision=6, suppress=True)
rng = np.random.default_rng(14)
ADRES = "https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/"
DESEN = (9, 6)                             # iç köşe sayısı (sütun, satır)
ESIK = 1e-9                                # sayısal eşitlik eşiği


def veri_yolu(ad):
    """Örnek dosyanın yolunu döndürür; yoksa indirme adresini yazar ve çıkar."""
    yol = VERI / ad
    if not yol.exists():
        print(f"{yol} yok. İndir: {ADRES}{ad}")
        sys.exit(1)
    return yol


def capraz(t):
    """[t]x: capraz(t) @ a == np.cross(t, a). SZ (2.32)."""
    return np.array([[0, -t[2], t[1]],
                     [t[2], 0, -t[0]],
                     [-t[1], t[0], 0]], dtype=float)


def temel_matris(K1, K2, R, t):
    """F = K2^-T [t]x R K1^-1. X2 = R X1 + t (1. kameradan 2. kameraya)."""
    return np.linalg.inv(K2).T @ capraz(t) @ R @ np.linalg.inv(K1)


def homojen(p):
    """(N, 2) noktalara 1 sütunu ekler: (N, 3)."""
    return np.c_[p, np.ones(len(p))]


def izdusum(K, R, t, X):
    """(N, 3) noktaları K[R|t] ile piksele götürür; derinliği de döndürür."""
    Xc = X @ R.T + t
    u = Xc @ K.T
    return u[:, :2] / u[:, 2:], Xc[:, 2]


def dogruya_uzaklik(F, x1, x2):
    """x2'nin l' = F x1 doğrusuna dik uzaklığı (piksel). x1, x2: (N, 2)."""
    l2 = homojen(x1) @ F.T                 # her satır F x1
    pay = np.abs(np.sum(homojen(x2) * l2, axis=1))
    return pay / np.hypot(l2[:, 0], l2[:, 1])


def sampson(F, x1, x2):
    """Sampson uzaklığı (karesi değil). Payda: (Fx)_1^2+(Fx)_2^2+(F^T x')_1^2+(F^T x')_2^2."""
    h1, h2 = homojen(x1), homojen(x2)
    Fx = h1 @ F.T                          # F x
    Ftx = h2 @ F                           # F^T x'
    eps = np.sum(h2 * Fx, axis=1)          # x'^T F x
    payda = Fx[:, 0]**2 + Fx[:, 1]**2 + Ftx[:, 0]**2 + Ftx[:, 1]**2
    return np.abs(eps) / np.sqrt(payda)


def bos_uzay(A):
    """A v = 0 için birim v: SVD'nin son sağ tekil vektörü (Aşama 1, Ders 0002)."""
    return np.linalg.svd(A)[2][-1]


def isaretli_normal(F):
    """F / ||F||_F; en büyük mutlak eleman pozitif olacak biçimde işaret seçilir."""
    G = F / np.linalg.norm(F)
    return G * np.sign(G.flat[np.argmax(np.abs(G))])


def rodrigues(w):
    return cv2.Rodrigues(np.asarray(w, dtype=float))[0]


# ======================================================================== 1. Elle örnek
print("=== 1. Elle örnek ===")
K = np.array([[100., 0, 50], [0, 100, 50], [0, 0, 1]])
R = np.array([[0.8, 0, 0.6], [0, 1, 0], [-0.6, 0, 0.8]])
C2 = np.array([3., 0, 1])                  # 2. kameranın merkezi (1. kamera koordinatında)
t = -R @ C2
print("det R =", round(np.linalg.det(R), 12), " R^T R = I:", np.allclose(R.T @ R, np.eye(3)))
print("t = -R C' =", t)
print("[t]x =\n", capraz(t))
E = capraz(t) @ R
print("E = [t]x R =\n", E)
F = temel_matris(K, K, R, t)
print("F =\n", F)
Fs = F * 1e4
print("F x 10^4 =\n", Fs)
print("det F =", np.linalg.det(Fs))
X = np.array([[0., 0, 5], [1, 1, 5]])
x1, _ = izdusum(K, np.eye(3), np.zeros(3), X)
x2, Z2 = izdusum(K, R, t, X)
print("x  =", x1.tolist())
print("x' =", x2.round(4).tolist(), " Z' =", Z2)
for i in range(2):
    l2 = Fs @ np.r_[x1[i], 1]
    print(f"nokta {i}: l' = F x = {l2}, x'^T F x = {np.r_[x2[i], 1] @ l2:.3e}")
e1 = K @ C2                                # 1. kameranın gördüğü 2. merkez
e2 = K @ t                                 # 2. kameranın gördüğü 1. merkez (C = 0)
print("e  = K C' =", e1, " F e =", Fs @ e1)
print("e' = K' t =", e2, " e'^T F =", e2 @ Fs)
print("SVD ile e  =", (bos_uzay(Fs) / bos_uzay(Fs)[2]).round(6))
print("SVD ile e' =", (bos_uzay(Fs.T) / bos_uzay(Fs.T)[2]).round(6))
xo = np.array([[69., 72.]])                # ölçülen (gürültülü) x'
d = dogruya_uzaklik(Fs, x1[1:], xo)[0]
s = sampson(Fs, x1[1:], xo)[0]
eps = np.r_[xo[0], 1] @ Fs @ np.r_[x1[1], 1]
print(f"x'=(69,72): x'^T F x = {eps:.4f}, doğruya uzaklık = {d:.6f}, Sampson = {s:.6f}, "
      f"Sampson^2 = {s*s:.6f}")
s_cv = cv2.sampsonDistance(np.r_[x1[1], 1].reshape(3, 1), np.r_[xo[0], 1].reshape(3, 1), Fs)
print(f"cv2.sampsonDistance = {s_cv:.6f}  (karesini döndürür)")
print("ölçek değişmezliği: Sampson(F) - Sampson(1000 F) =",
      f"{sampson(Fs, x1[1:], xo)[0] - sampson(1000 * Fs, x1[1:], xo)[0]:.1e}")
ln = cv2.computeCorrespondEpilines(x1[1:].reshape(-1, 1, 2), 1, Fs).reshape(3)
print("computeCorrespondEpilines (a^2+b^2=1):", ln, " bizim:", (Fs @ np.r_[x1[1], 1])
      / np.hypot(*(Fs @ np.r_[x1[1], 1])[:2]))
isin = np.array([[z * 0.2, z * 0.2, z] for z in (4.0, 5.0, 6.0)])  # x=(70,70) ışını, Z = 4, 5, 6
uc, _ = izdusum(K, R, t, isin)
print("ışın parçası Z=4,5,6 -> x' =", uc.round(4).tolist(),
      " doğruya uzaklık:", dogruya_uzaklik(Fs, np.repeat(x1[1:], 3, 0), uc).max().round(12))
hinf = K @ R @ np.linalg.inv(K) @ np.r_[x1[1], 1]
print("Z -> sonsuz: x'_inf = H_inf x =", (hinf[:2] / hinf[2]).round(4),
      f" parça boyu (Z=4..6) = {np.linalg.norm(uc[2] - uc[0]):.4f} px")
x3, x3p = np.array([[50., 50.]]), np.array([[50., 51.]])          # Alıştırma 3
print(f"Alıştırma 3: doğruya uzaklık = {dogruya_uzaklik(Fs, x3, x3p)[0]:.6f}, "
      f"Sampson = {sampson(Fs, x3, x3p)[0]:.6f}")
elle_F = np.array([[0., -1, 50], [-1, 0, 350], [50, -250, -5000]])  # Adım 3-7'deki elle değerler
hata1 = max(np.abs(Fs - elle_F).max(), abs(d - 220 / np.sqrt(78800)),
            abs(s - 220 / np.sqrt(181045)), abs(s_cv - s * s))
print("GEÇTİ" if hata1 < ESIK else "KALDI",
      f"(eşik {ESIK:g}: 10^4 F, d, d_S elle değerle; sampsonDistance = d_S^2)")

# ======================================================================== 2. [t]x özellikleri
print("\n=== 2. Çapraz çarpım matrisi ===")
hata = [0.0] * 5
for _ in range(1000):
    a, b, tt = rng.normal(size=(3, 3))
    M = rng.normal(size=(3, 3))
    T = capraz(tt)
    hata[0] = max(hata[0], np.abs(T @ a - np.cross(tt, a)).max())
    hata[1] = max(hata[1], np.abs(T + T.T).max())
    hata[2] = max(hata[2], abs(a @ T @ a), np.abs(T @ tt).max())
    sol = np.cross(M @ a, M @ b)
    sag = np.linalg.det(M) * np.linalg.inv(M).T @ np.cross(a, b)
    hata[3] = max(hata[3], np.abs(sol - sag).max() / np.abs(sol).max())
    hata[4] = max(hata[4], np.linalg.svd(T, compute_uv=False)[2])
print(f"max |[t]x a - t x a|            = {hata[0]:.1e}")
print(f"max |[t]x + [t]x^T|             = {hata[1]:.1e}")
print(f"max |a^T [t]x a|, |[t]x t|      = {hata[2]:.1e}")
print(f"max göreli |(Ma)x(Mb) - det M M^-T (a x b)| = {hata[3]:.1e}")
print(f"max 3. tekil değer ([t]x rütbe 2) = {hata[4]:.1e}")
tt = np.array([1., 2, 2])
print("t = (1,2,2) için [t]x tekil değerleri:", np.linalg.svd(capraz(tt), compute_uv=False),
      " ||t|| =", np.linalg.norm(tt))
print("GEÇTİ" if max(hata) < ESIK else "KALDI", f"(eşik {ESIK:g})")

# ======================================================================== 3. Sentetik iki kamera
print("\n=== 3. Sentetik iki kamera ===")
K1 = np.array([[900., 0, 640], [0, 900, 360], [0, 0, 1]])           # IP kamera 1, 1280x720
K2 = np.array([[1150., 0, 960], [0, 1150, 540], [0, 0, 1]])         # IP kamera 2, 1920x1080
R2 = rodrigues([0.05, -0.35, 0.02])
C2s = np.array([2.0, 0.3, 0.4])            # metre; 1. kamera koordinatında
t2 = -R2 @ C2s
N = 500
X = np.c_[rng.uniform(-3, 3, N), rng.uniform(-2, 2, N), rng.uniform(4, 12, N)]
x1, Z1 = izdusum(K1, np.eye(3), np.zeros(3), X)
x2, Z2s = izdusum(K2, R2, t2, X)
print(f"{N} nokta; iki kamerada da önde: {np.all(Z1 > 0) and np.all(Z2s > 0)}")
F = temel_matris(K1, K2, R2, t2)
Fn = F / np.linalg.norm(F)
artik = np.abs(np.sum(homojen(x2) * (homojen(x1) @ Fn.T), axis=1))
print(f"max |x'^T F x| (||F||=1)       = {artik.max():.2e}")
print(f"max doğruya uzaklık (px)        = {dogruya_uzaklik(F, x1, x2).max():.2e}")
print(f"max Sampson (px)                = {sampson(F, x1, x2).max():.2e}")
sv = np.linalg.svd(Fn, compute_uv=False)
print("F tekil değerleri:", sv, f" s3/s1 = {sv[2]/sv[0]:.1e}, det F = {np.linalg.det(Fn):.1e}")
e1 = K1 @ C2s; e1 = e1 / e1[2]
e2 = K2 @ t2; e2 = e2 / e2[2]
e1s = bos_uzay(Fn); e1s = e1s / e1s[2]
e2s = bos_uzay(Fn.T); e2s = e2s / e2s[2]
print("e  = K C'  =", e1[:2], " SVD:", e1s[:2])
print("e' = K' t  =", e2[:2], " SVD:", e2s[:2])
l2 = homojen(x1) @ Fn.T
print(f"max |e'^T (F x)| / ||F x||      = {np.max(np.abs(l2 @ e2) / np.linalg.norm(l2, axis=1)):.2e}"
      "  (bütün l' doğruları e' noktasından geçer)")
Hinf = K2 @ R2 @ np.linalg.inv(K1)
F_alt = capraz(K2 @ t2) @ Hinf / np.linalg.det(K2)
print(f"max |[e']x H_inf / det K' - F|  = {np.abs(F_alt - F).max() / np.abs(F).max():.1e} (göreli)")
F_cv, _ = cv2.findFundamentalMat(x1, x2, cv2.FM_8POINT)
print(f"cv2.findFundamentalMat (8 nokta, gürültüsüz) ile fark = "
      f"{np.abs(isaretli_normal(F_cv) - isaretli_normal(F)).max():.1e}  (Ders 15)")
# Karşıt yön: herhangi bir rütbe-2 matris bir kamera çiftinin F'sidir (K = I, K', R, t geri kurulur)
U_, s_, Vt_ = np.linalg.svd(np.array([[1., 2, 3], [4, 5, 6], [7, 8, 10]]))
Fr = U_ @ np.diag([s_[0], s_[1], 0]) @ Vt_                  # sabit, rütbesi 2
er = bos_uzay(Fr.T)                                         # e': sol sıfır uzayı
Hg = -capraz(er) @ Fr / (er @ er) + np.outer(er, bos_uzay(Fr))   # v = e: H tersinir
Hg = Hg * np.sign(np.linalg.det(Hg))                        # det H > 0 (F'nin işareti önemsiz)
Kg, Rg = cv2.RQDecomp3x3(Hg)[1:3]                         # H = K' R
D = np.diag(np.sign(np.diag(Kg)))
Kg, Rg = Kg @ D, D @ Rg                                     # K' köşegeni pozitif
tg = np.linalg.solve(Kg, er)                                # e' = K' t
fark_g = np.abs(isaretli_normal(temel_matris(np.eye(3), Kg, Rg, tg)) - isaretli_normal(Fr)).max()
print(f"karşıt yön: K' üst üçgen {np.allclose(np.tril(Kg, -1), 0)}, det R = {np.linalg.det(Rg):.6f}, "
      f"geri kurulan F farkı = {fark_g:.1e}")
gecti = (artik.max() < ESIK and sv[2] / sv[0] < 1e-12 and np.abs(e1s - e1).max() < 1e-6
         and fark_g < ESIK)
print("GEÇTİ" if gecti else "KALDI",
      "(eşik: artık < 1e-9, s3/s1 < 1e-12, epipol farkı < 1e-6 px, karşıt yön farkı < 1e-9)")

# ======================================================================== 4. Gürültü
print("\n=== 4. Gürültü: uzaklık ölçüleri ===")
sigma = 0.5
x2g = x2 + rng.normal(0, sigma, x2.shape)
d1 = dogruya_uzaklik(F, x1, x2g)
print(f"yalnız x' gürültülü (sigma={sigma}): ortalama d^2 / sigma^2 = {np.mean(d1**2)/sigma**2:.3f}"
      "  (beklenen 1: tek serbestlikli ki-kare)")
x1g = x1 + rng.normal(0, sigma, x1.shape)
ds = sampson(F, x1g, x2g)
dd = dogruya_uzaklik(F, x1g, x2g)
dsim = dogruya_uzaklik(F.T, x2g, x1g)
n1, n2 = cv2.correctMatches(F, x1g.reshape(1, -1, 2), x2g.reshape(1, -1, 2))
dgeo = np.sqrt(np.sum((n1.reshape(-1, 2) - x1g)**2, 1) + np.sum((n2.reshape(-1, 2) - x2g)**2, 1))
print(f"iki görüntü de gürültülü: ortalama Sampson^2 / sigma^2 = {np.mean(ds**2)/sigma**2:.3f}")
print(f"ortalama |Sampson - geometrik| = {np.mean(np.abs(ds - dgeo)):.2e} px, "
      f"max göreli fark = {np.max(np.abs(ds - dgeo) / dgeo):.2e}")
print(f"ortalama tek yönlü d(x', Fx) = {dd.mean():.4f}, d(x, F^T x') = {dsim.mean():.4f}, "
      f"Sampson = {ds.mean():.4f}, geometrik = {dgeo.mean():.4f}")
oran = np.mean(ds**2) / sigma**2
print("GEÇTİ" if abs(oran - 1) < 0.15 and np.max(np.abs(ds - dgeo) / dgeo) < 1e-3 else "KALDI",
      "(eşik: |oran - 1| < 0,15; Sampson ile geometrik göreli fark < 1e-3)")

# ======================================================================== 5. Arama daralması
print("\n=== 5. Arama daralması ===")
W, H = 1920, 1080
kosegen = np.hypot(W, H)
print(f"{W}x{H}: 2B aday = {W*H}, 1B doğru boyu <= {kosegen:.0f} px, oran >= {W*H/kosegen:.0f}")
bant = 2.0
uz = np.abs(homojen(x2g) @ (homojen(x1g) @ F.T).T)        # uz[j, i] = |x'_j^T F x_i|
uz = uz / np.linalg.norm((homojen(x1g) @ F.T)[:, :2], axis=1)[None, :]
aday = (uz < bant).sum(axis=0)
print(f"{N} aday içinden {bant} px şeritte kalan: ortalama {aday.mean():.1f}, "
      f"en çok {aday.max()}; doğru eşleşme şeritte: {np.mean(np.diag(uz) < bant):.3f}")
gecti = (int(W * H / kosegen) >= 941 and aday.mean() < 0.02 * N
         and np.mean(np.diag(uz) < bant) > 0.9)
print("GEÇTİ" if gecti else "KALDI",
      "(eşik: oran >= 941; ortalama aday < %2 N; doğru eşleşmenin > %90'ı şeritte)")

# ======================================================================== 6. Saf dönme
print("\n=== 6. Saf dönme ===")
x2r, _ = izdusum(K2, R2, np.zeros(3), X)
F0 = temel_matris(K1, K2, R2, np.zeros(3))
print("t = 0: ||F|| =", np.linalg.norm(F0))
Hr = K2 @ R2 @ np.linalg.inv(K1)
p = homojen(x1) @ Hr.T
print(f"H = K' R K^-1 ile max aktarım hatası = {np.abs(p[:, :2]/p[:, 2:] - x2r).max():.1e} px")
art = 0.0
for _ in range(100):
    G = capraz(rng.normal(size=3)) @ Hr
    G = G / np.linalg.norm(G)
    art = max(art, np.abs(np.sum(homojen(x2r) * (homojen(x1) @ G.T), axis=1)).max())
print(f"100 rastgele v için [v]x H kısıtı sağlar: max |x'^T [v]x H x| = {art:.1e}")


def a_matrisi(xa, xb):
    """SZ (7.13): her eşleşme için z = vec(x' x^T) (satır sırası); A f = 0."""
    ha, hb = homojen(xa), homojen(xb)
    return np.einsum("ni,nj->nij", hb, ha).reshape(len(xa), 9)


def koordinat_olcekle(x, Kx):
    """Koşulu iyileştirmek için K^-1 ile normalleştirilmiş koordinat (yalnız sayım için)."""
    return (homojen(x) @ np.linalg.inv(Kx).T)[:, :2]


sifir = {}
for ad, xb in [("t != 0", x2), ("t = 0 ", x2r)]:
    s_A = np.linalg.svd(a_matrisi(koordinat_olcekle(x1, K1), koordinat_olcekle(xb, K2)),
                        compute_uv=False)
    print(f"{ad}: A'nın en küçük 4 tekil değeri / en büyük = {(s_A[-4:] / s_A[0])}")
    sifir[ad.strip()] = int(np.sum(s_A / s_A[0] < 1e-12))
print("sıfır tekil değer sayısı:", sifir)
print("GEÇTİ" if np.linalg.norm(F0) == 0 and sifir == {"t != 0": 1, "t = 0": 3} else "KALDI",
      "(eşik: ||F|| = 0; s/s1 < 1e-12 olan tekil değer: t != 0 iken 1, t = 0 iken 3)")

# ======================================================================== 7. Gerçek kare çifti
print("\n=== 7. Gerçek kare çifti (OpenCV left/right) ===")
nesne = np.zeros((DESEN[0] * DESEN[1], 3), np.float32)
nesne[:, :2] = np.mgrid[0:DESEN[0], 0:DESEN[1]].T.reshape(-1, 2)   # kare kenarı = 1 birim
kriter = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)
op, ip1, ip2, adlar = [], [], [], []
for i in range(1, 15):
    yol1, yol2 = VERI / f"left{i:02d}.jpg", VERI / f"right{i:02d}.jpg"
    if not yol1.exists() or not yol2.exists():
        continue
    g1 = cv2.imread(str(yol1), cv2.IMREAD_GRAYSCALE)
    g2 = cv2.imread(str(yol2), cv2.IMREAD_GRAYSCALE)
    b1, k1 = cv2.findChessboardCorners(g1, DESEN)
    b2, k2 = cv2.findChessboardCorners(g2, DESEN)
    if not (b1 and b2):
        continue
    op.append(nesne)
    ip1.append(cv2.cornerSubPix(g1, k1, (11, 11), (-1, -1), kriter))
    ip2.append(cv2.cornerSubPix(g2, k2, (11, 11), (-1, -1), kriter))
    adlar.append(i)
if not adlar:
    veri_yolu("left01.jpg")
boy = g1.shape[::-1]
print("kullanılan çiftler:", adlar)
r1, Kl, dl, _, _ = cv2.calibrateCamera(op, ip1, boy, None, None)
r2, Kr, dr, _, _ = cv2.calibrateCamera(op, ip2, boy, None, None)
rs, Kl, dl, Kr, dr, Rs, Ts, Es, Fs_cv = cv2.stereoCalibrate(
    op, ip1, ip2, Kl, dl, Kr, dr, boy, flags=cv2.CALIB_FIX_INTRINSIC)
print(f"tek kamera RMS: sol {r1:.4f}, sağ {r2:.4f} px; stereo RMS {rs:.4f} px")
print("K sol =\n", Kl, "\nK sağ =\n", Kr)
print("R =\n", Rs, "\nt =", Ts.ravel(), " (kare kenarı birimi)  |t| =", np.linalg.norm(Ts))
F_biz = temel_matris(Kl, Kr, Rs, Ts.ravel())
print(f"bizim F ile stereoCalibrate F farkı = "
      f"{np.abs(isaretli_normal(F_biz) - isaretli_normal(Fs_cv)).max():.1e}")
print(f"bizim E ile stereoCalibrate E farkı = "
      f"{np.abs(isaretli_normal(capraz(Ts.ravel()) @ Rs) - isaretli_normal(Es)).max():.1e}")
sv = np.linalg.svd(F_biz / np.linalg.norm(F_biz), compute_uv=False)
print("F tekil değerleri (||F||=1):", sv)
eL = bos_uzay(F_biz); eR = bos_uzay(F_biz.T)
print("epipol sol =", (eL / eL[2])[:2], " sağ =", (eR / eR[2])[:2])
for ad, j in [("left01/right01", 0)]:
    ham1, ham2 = ip1[j].reshape(-1, 2), ip2[j].reshape(-1, 2)
    duz1 = cv2.undistortPoints(ip1[j], Kl, dl, P=Kl).reshape(-1, 2)
    duz2 = cv2.undistortPoints(ip2[j], Kr, dr, P=Kr).reshape(-1, 2)
    dh = dogruya_uzaklik(F_biz, ham1, ham2)
    du = dogruya_uzaklik(F_biz, duz1, duz2)
    su = sampson(F_biz, duz1, duz2)
    print(f"{ad}, 54 köşe: bozulma düzeltmesiz doğruya uzaklık ort {dh.mean():.3f}, "
          f"max {dh.max():.3f} px")
    print(f"{ad}, 54 köşe: bozulma düzeltmeli  doğruya uzaklık ort {du.mean():.3f}, "
          f"max {du.max():.3f} px; Sampson ort {su.mean():.3f} px")
tum = np.concatenate([sampson(F_biz, cv2.undistortPoints(a, Kl, dl, P=Kl).reshape(-1, 2),
                              cv2.undistortPoints(b, Kr, dr, P=Kr).reshape(-1, 2))
                      for a, b in zip(ip1, ip2)])
print(f"bütün çiftler ({len(tum)} köşe): Sampson ortanca {np.median(tum):.3f}, "
      f"%95 {np.percentile(tum, 95):.3f} px")
print("GEÇTİ" if np.percentile(tum, 95) < 1.0 else "KALDI", "(eşik: %95 Sampson < 1 px)")

# ---------------------------------------------------------------- şekil 1: sentetik
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
sec = rng.choice(N, 8, replace=False)
renk = plt.cm.tab10(np.arange(8))
for k, i in enumerate(sec):
    ax[0].plot(*x1[i], "o", color=renk[k])
    ax[1].plot(*x2[i], "o", color=renk[k])
    a, b, c = F @ np.r_[x1[i], 1]          # sağda l' = F x
    xs = np.array([0, 1920.])
    ax[1].plot(xs, -(a * xs + c) / b, color=renk[k], lw=1)
    a, b, c = F.T @ np.r_[x2[i], 1]        # solda l = F^T x'
    xs = np.array([0, 1280.])
    ax[0].plot(xs, -(a * xs + c) / b, color=renk[k], lw=1)
ax[0].set_xlim(0, 1280); ax[0].set_ylim(720, 0)
ax[1].set_xlim(0, 1920); ax[1].set_ylim(1080, 0)
ax[0].set_title(f"Kamera 1 (1280x720): l = F^T x'; epipol ({e1[0]:.0f}, {e1[1]:.0f}) dışarıda")
ax[1].set_title(f"Kamera 2 (1920x1080): l' = F x; epipol ({e2[0]:.0f}, {e2[1]:.0f})")
for a_ in ax:
    a_.set_aspect("equal")
fig.tight_layout()
fig.savefig(CIKTI / "0014_sentetik_epipolar.png", dpi=100)
plt.close(fig)

# ---------------------------------------------------------------- şekil 2: gürültü dağılımı
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
ax[0].hist(ds**2 / sigma**2, bins=40, range=(0, 8), density=True, alpha=0.7, label="Sampson$^2/\\sigma^2$")
z = np.linspace(0.02, 8, 300)
ax[0].plot(z, np.exp(-z / 2) / np.sqrt(2 * np.pi * z), "k", label="ki-kare, 1 serbestlik")
ax[0].set_ylim(0, 1.2); ax[0].legend(); ax[0].set_title("Gürültü σ = 0,5 px, 500 eşleşme")
ax[1].plot(dgeo, ds, ".", ms=3)
ax[1].plot([0, dgeo.max()], [0, dgeo.max()], "k", lw=0.8)
ax[1].set_xlabel("kesin geometrik hata (correctMatches), px"); ax[1].set_ylabel("Sampson, px")
ax[1].set_title("Sampson birinci mertebe yaklaşımı")
fig.tight_layout()
fig.savefig(CIKTI / "0014_sampson.png", dpi=100)
plt.close(fig)

# ---------------------------------------------------------------- şekil 3: gerçek çift
j = 0
img1 = cv2.undistort(cv2.imread(str(VERI / f"left{adlar[j]:02d}.jpg")), Kl, dl)
img2 = cv2.undistort(cv2.imread(str(VERI / f"right{adlar[j]:02d}.jpg")), Kr, dr)
duz1 = cv2.undistortPoints(ip1[j], Kl, dl, P=Kl).reshape(-1, 2)
duz2 = cv2.undistortPoints(ip2[j], Kr, dr, P=Kr).reshape(-1, 2)
fig, ax = plt.subplots(1, 2, figsize=(12, 5.0))
ax[0].imshow(img1[..., ::-1]); ax[1].imshow(img2[..., ::-1])
for k, i in enumerate([0, 8, 22, 31, 45, 53]):
    c = plt.cm.tab10(k)
    ax[0].plot(*duz1[i], "o", color=c, ms=6)
    ax[1].plot(*duz2[i], "o", color=c, ms=6)
    a, b, cc = F_biz @ np.r_[duz1[i], 1]
    xs = np.array([0, boy[0] - 1.])
    ax[1].plot(xs, -(a * xs + cc) / b, color=c, lw=1.2)
    a, b, cc = F_biz.T @ np.r_[duz2[i], 1]
    ax[0].plot(xs, -(a * xs + cc) / b, color=c, lw=1.2)
for a_ in ax:
    a_.set_xlim(0, boy[0]); a_.set_ylim(boy[1], 0); a_.axis("off")
ax[0].set_title(f"left{adlar[j]:02d} (bozulması düzeltilmiş): l = F^T x'", fontsize=11)
ax[1].set_title(f"right{adlar[j]:02d}: l' = F x, F = K'^-T [t]x R K^-1", fontsize=11)
fig.tight_layout()
fig.savefig(CIKTI / "0014_gercek_epipolar.png", dpi=100)
plt.close(fig)
print("\nyazıldı: 0014_sentetik_epipolar.png, 0014_sampson.png, 0014_gercek_epipolar.png")
