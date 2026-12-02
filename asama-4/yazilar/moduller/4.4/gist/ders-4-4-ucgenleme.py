"""Ders 0017 — Üçgenleme ile 3B nokta kestirimi.

Bölümler:
  1. Elle örnek: orta nokta, homojen olmayan (W=1) ve homojen DLT, düzeltilmiş çiftte optimal çözüm
  2. Gürültüde ışınlar kesişmez: ışınlar arası en kısa uzaklık
  3. Rastgele sahnede DLT, orta nokta, Hartley-Sturm (kendi kodumuz ve cv2.correctMatches), doğrusal olmayan EKK
  4. Homojen ve homojen olmayan çözüm: uzak noktalar ve sonsuzdaki nokta
  5. Üçgenleme açısı ve derinlik hatası: deney ve formül; taban çizgisi/derinlik oranı; koşul sayısı
  6. Çok görüntülü üçgenleme: görüntü sayısı ve uzaklığı farklı kameralar
  7. Kiralite denetimi ve sonsuzdaki noktalar
  8. cv2.triangulatePoints: girdi biçimi, homojen çıktı, kendi DLT'miz ile karşılaştırma
  9. İki IP kamera: odadaki bir kişinin başının 3B konumu (sentetik, lens bozulmalı)
 10. Gerçek stereo çift (OpenCV örneği left/right): satranç tahtası köşelerinin üçgenlemesi
Bu derste kamera karesi yerine sentetik sahne ve OpenCV örnek görüntüleri kullanılır.
Yalnız CPU, yaklaşık yarım dakika ile bir dakika arası (makine yüküne bağlı). Tohum sabit.
"""
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")                      # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares

sys.stdout.reconfigure(encoding="utf-8")   # Windows konsolunda Türkçe harf
KOK = Path(__file__).resolve().parent.parent
VERI = KOK / "veri" / "opencv"
CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
np.set_printoptions(precision=6, suppress=True)
ADRES = "https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/"


def veri_yolu(ad):
    """Örnek dosyanın yolunu döndürür; yoksa indirme adresini yazar ve çıkar."""
    yol = VERI / ad
    if not yol.exists():
        print(f"{yol} yok. İndir: {ADRES}{ad}")
        sys.exit(1)
    return yol


# ---------------------------------------------------------------- kamera araçları (Ders 0001)
def bakis(C, hedef, yukari=(0.0, 0.0, 1.0)):
    """C'deki kamera hedefe baksın. Dünyadan kameraya R ve t = -R C döner.
    Kamera ekseni: z ileri, x sağa, y aşağı (OpenCV kuralı)."""
    C = np.asarray(C, float)
    z = np.asarray(hedef, float) - C
    z /= np.linalg.norm(z)
    x = np.cross(z, yukari)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.vstack([x, y, z])
    return R, -R @ C


def izdusum_matrisi(K, R, t):
    return K @ np.hstack([R, t.reshape(3, 1)])


def izdus(P, X):
    """X: (N, 3) -> (N, 2) piksel."""
    h = np.c_[X, np.ones(len(X))] @ P.T
    return h[:, :2] / h[:, 2:]


# ---------------------------------------------------------------- üçgenleme yöntemleri
def dlt_satirlari(P, x):
    """x~ × (P X) = 0 denkleminin bağımsız iki satırı: x p3 - p1, y p3 - p2."""
    return np.vstack([x[0] * P[2] - P[0], x[1] * P[2] - P[1]])


def dlt(Pler, xler):
    """Homojen DLT: A X = 0, ||X|| = 1. SVD'de V'nin son sütunu. 4 bileşenli X döner."""
    A = np.vstack([dlt_satirlari(P, x) for P, x in zip(Pler, xler)])
    return np.linalg.svd(A)[2][-1]


def dlt_homojen_olmayan(Pler, xler):
    """W = 1 koyup 3 bilinmeyenli doğrusal en küçük kareler: A[:, :3] X = -A[:, 3]."""
    A = np.vstack([dlt_satirlari(P, x) for P, x in zip(Pler, xler)])
    X, *_ = np.linalg.lstsq(A[:, :3], -A[:, 3], rcond=None)
    return X


def isin(K, R, t, x):
    """Pikselin ışını: merkez C = -R^T t, birim yön v = N(R^T K^-1 x~) (SZ §7.1)."""
    v = R.T @ np.linalg.solve(K, np.array([x[0], x[1], 1.0]))
    return -R.T @ t, v / np.linalg.norm(v)


def orta_nokta(merkezler, yonler):
    """SZ (7.4): p = (Σ (I - v v^T))^-1 Σ (I - v v^T) c."""
    A = np.zeros((3, 3))
    b = np.zeros(3)
    for c, v in zip(merkezler, yonler):
        M = np.eye(3) - np.outer(v, v)
        A += M
        b += M @ c
    return np.linalg.solve(A, b)


def yeniden_izdusum_artiklari(X, Pler, xler):
    return np.concatenate([izdus(P, X[None])[0] - x for P, x in zip(Pler, xler)])


def dogrusal_olmayan(X0, Pler, xler):
    """SZ (7.5)-(7.6) artıklarını Levenberg-Marquardt ile en küçükle."""
    r = least_squares(yeniden_izdusum_artiklari, X0, args=(Pler, xler),
                      method="lm", xtol=1e-15, ftol=1e-15, gtol=1e-15)
    return r.x


def temel_matris(K1, R1, t1, K2, R2, t2):
    """İki kameranın F'si: göreli poz R = R2 R1^T, t = t2 - R t1; E = [t]x R; F = K2^-T E K1^-1."""
    R = R2 @ R1.T
    t = t2 - R @ t1
    tx = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])
    F = np.linalg.inv(K2).T @ tx @ R @ np.linalg.inv(K1)
    return F / np.linalg.norm(F)


def hartley_sturm(F, x1, x2):
    """Optimal üçgenleme düzeltmesi (Hartley-Sturm 1997): 6. derece polinom.
    x2^T F x1 = 0 koşulunda d(x1, x1')^2 + d(x2, x2')^2'yi en küçükler. Düzeltilmiş çifti döner."""
    T1 = np.array([[1, 0, -x1[0]], [0, 1, -x1[1]], [0, 0, 1.0]])
    T2 = np.array([[1, 0, -x2[0]], [0, 1, -x2[1]], [0, 0, 1.0]])
    F1 = np.linalg.inv(T2).T @ F @ np.linalg.inv(T1)          # iki nokta orijinde
    e1 = np.linalg.svd(F1)[2][-1]                            # F1 e1 = 0
    e2 = np.linalg.svd(F1.T)[2][-1]                          # F1^T e2 = 0
    e1 = e1 / np.hypot(e1[0], e1[1])
    e2 = e2 / np.hypot(e2[0], e2[1])
    R1 = np.array([[e1[0], e1[1], 0], [-e1[1], e1[0], 0], [0, 0, 1.0]])
    R2 = np.array([[e2[0], e2[1], 0], [-e2[1], e2[0], 0], [0, 0, 1.0]])
    F2 = R2 @ F1 @ R1.T                                      # epipoller (1, 0, f)
    f1, f2 = e1[2], e2[2]
    a, b, c, d = F2[1, 1], F2[1, 2], F2[2, 1], F2[2, 2]
    P = np.polynomial.Polynomial
    t = P([0, 1])
    g = t * ((a * t + b) ** 2 + f2 ** 2 * (c * t + d) ** 2) ** 2 \
        - (a * d - b * c) * (1 + f1 ** 2 * t ** 2) ** 2 * (a * t + b) * (c * t + d)
    adaylar = np.real(g.roots())

    def maliyet(tt):
        return tt ** 2 / (1 + f1 ** 2 * tt ** 2) + \
            (c * tt + d) ** 2 / ((a * tt + b) ** 2 + f2 ** 2 * (c * tt + d) ** 2)

    s = [maliyet(tt) for tt in adaylar]
    s_sonsuz = 1 / f1 ** 2 + c ** 2 / (a ** 2 + f2 ** 2 * c ** 2) if f1 != 0 else np.inf
    if s_sonsuz < min(s):
        l1 = np.array([f1, 0, -1.0])
        l2 = np.array([-f2 * c, a, c])
    else:
        tm = adaylar[int(np.argmin(s))]
        l1 = np.array([tm * f1, 1, -tm])
        l2 = np.array([-f2 * (c * tm + d), a * tm + b, c * tm + d])

    def orijine_en_yakin(l):
        return np.array([-l[0] * l[2], -l[1] * l[2], l[0] ** 2 + l[1] ** 2])

    y1 = np.linalg.inv(T1) @ R1.T @ orijine_en_yakin(l1)
    y2 = np.linalg.inv(T2) @ R2.T @ orijine_en_yakin(l2)
    return y1[:2] / y1[2], y2[:2] / y2[2], g.degree(), F2


def oklid(Xh):
    return Xh[:3] / Xh[3]


# ===================================================================== 1. Elle örnek
print("=== 1. Elle örnek ===")
K0 = np.diag([100.0, 100.0, 1.0])                          # f = 100, ana nokta orijinde
R0, t0a = np.eye(3), np.zeros(3)
t0b = np.array([-1.0, 0, 0])                              # ikinci kamera C2 = (1, 0, 0)
P1 = izdusum_matrisi(K0, R0, t0a)
P2 = izdusum_matrisi(K0, R0, t0b)
print("P2 =\n", P2)
Xg = np.array([0.5, 0.25, 5.0])
print("gürültüsüz x1, x2 =", izdus(P1, Xg[None])[0], izdus(P2, Xg[None])[0])
x1 = np.array([10.0, 5.0])
x2 = np.array([-10.0, 6.0])                                # y'de 1 piksel hata
A = np.vstack([dlt_satirlari(P1, x1), dlt_satirlari(P2, x2)])
print("A =\n", A)
# orta nokta (iki ışın, ölçeklenmemiş yönlerle)
c1, c2 = np.zeros(3), np.array([1.0, 0, 0])
v1 = np.linalg.solve(K0, np.r_[x1, 1])
v2 = np.linalg.solve(K0, np.r_[x2, 1])
w0 = c1 - c2
a_, b_, c_, d_, e_ = v1 @ v1, v1 @ v2, v2 @ v2, v1 @ w0, v2 @ w0
pay = a_ * c_ - b_ ** 2
s = (b_ * e_ - c_ * d_) / pay
tt = (a_ * e_ - b_ * d_) / pay
q1, q2 = c1 + s * v1, c2 + tt * v2
print(f"a={a_:.6f} b={b_:.6f} c={c_:.6f} d={d_:.6f} e={e_:.6f} ac-b^2={pay:.6f}")
print(f"s={s:.6f} t={tt:.6f}")
print("q1 =", q1, " q2 =", q2)
print(f"ışınlar arası en kısa uzaklık |q1-q2| = {np.linalg.norm(q1 - q2):.6f}")
p_orta = (q1 + q2) / 2
p_74 = orta_nokta([c1, c2], [v1 / np.linalg.norm(v1), v2 / np.linalg.norm(v2)])
print("orta nokta (q1+q2)/2 =", p_orta, " SZ (7.4) =", p_74,
      f" fark {np.linalg.norm(p_orta - p_74):.1e}")
# homojen olmayan
A3 = A[:, :3]
print("A3^T A3 =\n", A3.T @ A3, "\nA3^T b =", A3.T @ (-A[:, 3]))
X_ho = dlt_homojen_olmayan([P1, P2], [x1, x2])
print("homojen olmayan (W=1) X =", X_ho)
# homojen DLT
U, S, Vt = np.linalg.svd(A)
print("A'nın tekil değerleri =", S)
print("V'nin son sütunu =", Vt[-1], " -> X =", oklid(Vt[-1]))
print(f"||A X~|| = {S[-1]:.6f} (en küçük tekil değer)")
# düzeltilmiş çiftte optimal çözüm: epipolar doğrular yatay, y'ler ortalanır
y_ort = (x1[1] + x2[1]) / 2
X_opt = dlt([P1, P2], [np.array([x1[0], y_ort]), np.array([x2[0], y_ort])])
print("optimal: ortak y =", y_ort, " X =", oklid(X_opt))
F0 = temel_matris(K0, R0, t0a, K0, R0, t0b)
h1, h2, derece, F2 = hartley_sturm(F0, x1, x2)
print("F =\n", F0, "\ndönüştürülmüş F2 =\n", F2)
print("Hartley-Sturm düzeltmesi:", h1, h2, " polinom derecesi", derece)
c1m, c2m = cv2.correctMatches(F0, x1.reshape(1, 1, 2), x2.reshape(1, 1, 2))
print("cv2.correctMatches     :", c1m.ravel(), c2m.ravel())
for ad, X in [("orta nokta", p_orta), ("W=1", X_ho), ("homojen DLT", oklid(Vt[-1])),
              ("optimal", oklid(X_opt))]:
    r = yeniden_izdusum_artiklari(X, [P1, P2], [x1, x2]).reshape(2, 2)
    print(f"{ad:12s}: artıklar kamera1 {r[0]}, kamera2 {r[1]}, "
          f"toplam kare {np.sum(r ** 2):.6f}, 3B hata {np.linalg.norm(X - Xg):.6f}")
X_lm = dogrusal_olmayan(oklid(Vt[-1]), [P1, P2], [x1, x2])
print("LM (SZ 7.5-7.6) X =", X_lm)

# ===================================================================== 2. Işınlar kesişmez
print("\n=== 2. Gürültüde ışınlar kesişmez ===")
rng = np.random.default_rng(0)
Kc = np.array([[1000.0, 0, 640], [0, 1000, 360], [0, 0, 1]])
Ra, ta = bakis([-1, -8, 1.5], [0, 0, 1])
Rb, tb = bakis([1, -8, 1.5], [0, 0, 1])
Pa, Pb = izdusum_matrisi(Kc, Ra, ta), izdusum_matrisi(Kc, Rb, tb)
X2 = rng.uniform([-2, -2, 0], [2, 2, 2], size=(1000, 3))
for sigma in [0.0, 0.5, 2.0]:
    ua = izdus(Pa, X2) + rng.normal(0, sigma, (1000, 2))
    ub = izdus(Pb, X2) + rng.normal(0, sigma, (1000, 2))
    uz = []
    for i in range(1000):
        ca, va = isin(Kc, Ra, ta, ua[i])
        cb, vb = isin(Kc, Rb, tb, ub[i])
        n = np.cross(va, vb)
        uz.append(abs((cb - ca) @ n) / np.linalg.norm(n))   # iki doğru arası uzaklık
    print(f"sigma={sigma:.1f} px: ışınlar arası uzaklık medyan {np.median(uz) * 1000:.3f} mm, "
          f"en büyük {np.max(uz) * 1000:.3f} mm")

# ===================================================================== 3. Yöntemlerin karşılaştırması
print("\n=== 3. DLT, orta nokta, Hartley-Sturm, LM (1000 nokta, sigma = 1 px) ===")
Fab = temel_matris(Kc, Ra, ta, Kc, Rb, tb)
ua = izdus(Pa, X2) + rng.normal(0, 1.0, (1000, 2))
ub = izdus(Pb, X2) + rng.normal(0, 1.0, (1000, 2))
sonuc = {k: [] for k in ["orta nokta", "DLT (piksel)", "DLT (normalleştirilmiş)", "Hartley-Sturm", "LM"]}
maliyet = {k: [] for k in sonuc}
hs_cv_fark, hs_lm_fark, epi = [], [], []
Kinv = np.linalg.inv(Kc)
Pa_n, Pb_n = np.hstack([Ra, ta[:, None]]), np.hstack([Rb, tb[:, None]])
cv_a, cv_b = cv2.correctMatches(Fab, ua.reshape(1, -1, 2), ub.reshape(1, -1, 2))
cv_a, cv_b = cv_a.reshape(-1, 2), cv_b.reshape(-1, 2)
for i in range(1000):
    xa, xb = ua[i], ub[i]
    ca, va = isin(Kc, Ra, ta, xa)
    cb, vb = isin(Kc, Rb, tb, xb)
    Xs = {"orta nokta": orta_nokta([ca, cb], [va, vb]),
          "DLT (piksel)": oklid(dlt([Pa, Pb], [xa, xb]))}
    na = (Kinv @ np.r_[xa, 1])[:2]
    nb = (Kinv @ np.r_[xb, 1])[:2]
    Xs["DLT (normalleştirilmiş)"] = oklid(dlt([Pa_n, Pb_n], [na, nb]))
    ha, hb, _, _ = hartley_sturm(Fab, xa, xb)
    hs_cv_fark.append(max(np.abs(ha - cv_a[i]).max(), np.abs(hb - cv_b[i]).max()))
    l2 = Fab @ np.r_[ha, 1]                               # ikinci görüntüdeki epipolar doğru
    epi.append(abs(np.r_[hb, 1] @ l2) / np.hypot(l2[0], l2[1]))
    Xs["Hartley-Sturm"] = oklid(dlt([Pa, Pb], [ha, hb]))
    Xs["LM"] = dogrusal_olmayan(Xs["DLT (piksel)"], [Pa, Pb], [xa, xb])
    hs_lm_fark.append(np.linalg.norm(Xs["Hartley-Sturm"] - Xs["LM"]))
    for k, X in Xs.items():
        sonuc[k].append(np.linalg.norm(X - X2[i]))
        maliyet[k].append(np.sum(yeniden_izdusum_artiklari(X, [Pa, Pb], [xa, xb]) ** 2))
for k in sonuc:
    print(f"{k:24s}: 3B hata ortalama {np.mean(sonuc[k]) * 1000:7.3f} mm, "
          f"yeniden izdüşüm kare toplamı ortalama {np.mean(maliyet[k]):.6f} px^2")
print(f"kendi Hartley-Sturm ile cv2.correctMatches en büyük fark: {max(hs_cv_fark):.2e} px "
      f"(eşik 1e-6) -> {'GEÇTİ' if max(hs_cv_fark) < 1e-6 else 'KALDI'}")
print(f"düzeltilmiş çiftin epipolar uzaklığı en büyük: {max(epi):.2e} px")
print(f"Hartley-Sturm ile LM noktası en büyük fark: {max(hs_lm_fark) * 1000:.2e} mm "
      f"(eşik 1e-3 mm) -> {'GEÇTİ' if max(hs_lm_fark) * 1000 < 1e-3 else 'KALDI'}")
fark_hs = np.array(maliyet["Hartley-Sturm"]) - np.array(maliyet["DLT (piksel)"])
print(f"Hartley-Sturm maliyeti <= DLT maliyeti: {np.mean(fark_hs <= 1e-9) * 100:.1f}% nokta")

# ===================================================================== 4. Homojen ve homojen olmayan
print("\n=== 4. Homojen ve homojen olmayan çözüm: uzak noktalar ===")
yon = np.array([0.1, 1.0, 0.05])
yon /= np.linalg.norm(yon)
Cort = (-(Ra.T @ ta) - (Rb.T @ tb)) / 2
print(" uzaklık   | homojen: yön hatası (derece), W/||X~|| | W=1: cond(A3), ||X||, yön hatası (derece)")
for D in [10, 1e3, 1e5, 1e7, np.inf]:
    if np.isinf(D):
        Xh = np.r_[yon, 0.0]                              # sonsuzdaki nokta: W = 0
    else:
        Xh = np.r_[Cort + D * yon, 1.0]
    xa = (Pa @ Xh)[:2] / (Pa @ Xh)[2]
    xb = (Pb @ Xh)[:2] / (Pb @ Xh)[2]
    Xd = dlt([Pa, Pb], [xa, xb])
    Xd = Xd * np.sign(Xd[3]) if abs(Xd[3]) > 1e-12 else Xd
    yon_h = Xd[:3] - (Xd[3] * Cort)
    yon_h /= np.linalg.norm(yon_h)
    hata_h = np.degrees(np.arccos(np.clip(abs(yon_h @ yon), -1, 1)))
    Ah = np.vstack([dlt_satirlari(Pa, xa), dlt_satirlari(Pb, xb)])
    kos = np.linalg.cond(Ah[:, :3])
    Xi = dlt_homojen_olmayan([Pa, Pb], [xa, xb])
    yon_i = (Xi - Cort) / np.linalg.norm(Xi - Cort)
    hata_i = np.degrees(np.arccos(np.clip(yon_i @ yon, -1, 1)))
    print(f" {D:9.0e} | {hata_h:9.2e}, {abs(Xd[3]) / np.linalg.norm(Xd):9.2e}        | "
          f"{kos:9.2e}, {np.linalg.norm(Xi):9.2e}, {hata_i:9.2e}")

# ===================================================================== 5. Açı ve derinlik hatası
print("\n=== 5. Üçgenleme açısı ve derinlik belirsizliği (R = 10 m, f = 1000 px, sigma = 0.5 px) ===")
Rm, fpx, sig, DENEME = 10.0, 1000.0, 0.5, 4000
Kk = np.array([[fpx, 0, 640], [0, fpx, 360], [0, 0, 1]])
acilar = [1, 2, 5, 10, 20, 40, 60, 90, 120, 150]
tablo = []
print(" açı(°)  B/Z     ölçülen sz(mm)  orta n. sz(mm)  formül sz(mm)  ölçülen sx(mm)  formül sx(mm)  s3/s1 (A, norm.)")
for th in acilar:
    yarim = np.radians(th) / 2
    Ca = Rm * np.array([-np.sin(yarim), -np.cos(yarim), 0])
    Cb = Rm * np.array([np.sin(yarim), -np.cos(yarim), 0])
    R1_, t1_ = bakis(Ca, [0, 0, 0])
    R2_, t2_ = bakis(Cb, [0, 0, 0])
    Q1, Q2 = izdusum_matrisi(Kk, R1_, t1_), izdusum_matrisi(Kk, R2_, t2_)
    u1 = izdus(Q1, np.zeros((1, 3)))[0] + rng.normal(0, sig, (DENEME, 2))
    u2 = izdus(Q2, np.zeros((1, 3)))[0] + rng.normal(0, sig, (DENEME, 2))
    E = np.array([oklid(dlt([Q1, Q2], [u1[k], u2[k]])) for k in range(DENEME)])
    sz, sx = E[:, 1].std(), E[:, 0].std()                  # y ekseni = açıortay (derinlik)
    M = np.array([orta_nokta(*zip(isin(Kk, R1_, t1_, u1[k]), isin(Kk, R2_, t2_, u2[k])))
                  for k in range(DENEME)])
    sz_o = M[:, 1].std()                                   # aynı gürültüde orta nokta
    sz_f = Rm * sig / fpx / (np.sqrt(2) * np.sin(yarim))
    sx_f = Rm * sig / fpx / (np.sqrt(2) * np.cos(yarim))
    B, Z = 2 * Rm * np.sin(yarim), Rm * np.cos(yarim)
    An = np.vstack([dlt_satirlari(np.hstack([R1_, t1_[:, None]]), [0, 0]),
                    dlt_satirlari(np.hstack([R2_, t2_[:, None]]), [0, 0])])
    sv = np.linalg.svd(An / np.linalg.norm(An, axis=1, keepdims=True), compute_uv=False)
    tablo.append((th, sz * 1000, sz_f * 1000, sx * 1000, sx_f * 1000, sz_o * 1000))
    print(f" {th:5d}  {B / Z:6.3f}  {sz * 1000:12.2f}  {sz_o * 1000:14.2f}  {sz_f * 1000:12.2f}  "
          f"{sx * 1000:12.2f}  {sx_f * 1000:12.2f}     {sv[2] / sv[0]:.4f}")
oran = [abs(r[1] / r[2] - 1) for r in tablo if r[0] >= 5]
print(f"açı >= 5°: ölçülen/formül sz göreli farkı en büyük {max(oran) * 100:.1f}% (eşik 10%) -> "
      f"{'GEÇTİ' if max(oran) < 0.10 else 'KALDI'}")
# 1°'de DLT neden formülden sapar: gürültüyü yönüne göre ayır. Ayrı üreteç; ana akış değişmez.
# Görüntü x'i epipolar düzlemin (dünya z = 0) içinde, görüntü y'si ona diktir.
yarim = np.radians(1) / 2
R1_, t1_ = bakis(Rm * np.array([-np.sin(yarim), -np.cos(yarim), 0]), [0, 0, 0])
R2_, t2_ = bakis(Rm * np.array([np.sin(yarim), -np.cos(yarim), 0]), [0, 0, 0])
Q1, Q2 = izdusum_matrisi(Kk, R1_, t1_), izdusum_matrisi(Kk, R2_, t2_)
x01, x02 = izdus(Q1, np.zeros((1, 3)))[0], izdus(Q2, np.zeros((1, 3)))[0]
print("1°, gürültü yönüne göre (4000 deneme; MAD = 1,4826·medyan mutlak sapma):")
print("  gürültü                 tohum  DLT sz(mm)  DLT MAD(mm)  orta n. sz(mm)")
for ad, maske, tohumlar in [("tam", (1, 1), (170, 171, 172)), ("yalnız x (düzlem içi)", (1, 0), (170,)),
                            ("yalnız y (düzleme dik)", (0, 1), (170,))]:
    for tohum in tohumlar:
        g = np.random.default_rng(tohum)
        e1 = g.normal(0, sig, (DENEME, 2)) * maske
        e2 = g.normal(0, sig, (DENEME, 2)) * maske
        Ez = np.array([oklid(dlt([Q1, Q2], [x01 + e1[k], x02 + e2[k]]))[1] for k in range(DENEME)])
        Mz = np.array([orta_nokta(*zip(isin(Kk, R1_, t1_, x01 + e1[k]), isin(Kk, R2_, t2_, x02 + e2[k])))[1]
                       for k in range(DENEME)])
        mad = 1.4826 * np.median(np.abs(Ez - np.median(Ez)))
        print(f"  {ad:22s}  {tohum:5d}  {Ez.std() * 1000:10.1f}  {mad * 1000:11.1f}  {Mz.std() * 1000:14.1f}")
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
T = np.array(tablo)
ax[0].loglog(T[:, 0], T[:, 1], "o", label="ölçülen σ_derinlik (DLT)")
ax[0].loglog(T[:, 0], T[:, 5], "x", label="ölçülen σ_derinlik (orta nokta)")
ax[0].loglog(T[:, 0], T[:, 2], "-", label="formül Rσ/(f√2 sin(θ/2))")
ax[0].loglog(T[:, 0], T[:, 3], "s", label="ölçülen σ_yanal")
ax[0].loglog(T[:, 0], T[:, 4], "--", label="formül Rσ/(f√2 cos(θ/2))")
ax[0].set_xlabel("üçgenleme açısı θ (derece)")
ax[0].set_ylabel("standart sapma (mm)")
ax[0].set_title("R = 10 m, f = 1000 px, σ = 0,5 px")
ax[0].grid(True, which="both", alpha=0.3)
ax[0].legend(fontsize=8)
# sağ: 2B dağılım iki açı için
for th, renk in [(5, "C0"), (40, "C1")]:
    yarim = np.radians(th) / 2
    Ca = Rm * np.array([-np.sin(yarim), -np.cos(yarim), 0])
    Cb = Rm * np.array([np.sin(yarim), -np.cos(yarim), 0])
    R1_, t1_ = bakis(Ca, [0, 0, 0])
    R2_, t2_ = bakis(Cb, [0, 0, 0])
    Q1, Q2 = izdusum_matrisi(Kk, R1_, t1_), izdusum_matrisi(Kk, R2_, t2_)
    u1 = izdus(Q1, np.zeros((1, 3)))[0] + rng.normal(0, sig, (800, 2))
    u2 = izdus(Q2, np.zeros((1, 3)))[0] + rng.normal(0, sig, (800, 2))
    E = np.array([oklid(dlt([Q1, Q2], [u1[k], u2[k]])) for k in range(800)])
    ax[1].plot(E[:, 0] * 1000, E[:, 1] * 1000, ".", ms=2, color=renk, label=f"θ = {th}°")
ax[1].set_xlim(-350, 350); ax[1].set_ylim(-350, 350); ax[1].set_aspect("equal")
ax[1].set_xlabel("yanal hata x (mm)")
ax[1].set_ylabel("derinlik hatası (mm, açıortay)")
ax[1].set_title("Kestirim bulutu: küçük açıda derinlik boyunca uzar")
ax[1].legend(markerscale=4, fontsize=8)
ax[1].grid(alpha=0.3)
fig.tight_layout()
fig.savefig(CIKTI / "0017_aci_hata.png", dpi=110)
plt.close(fig)
print("yazıldı: 0017_aci_hata.png")

# ===================================================================== 6. Çok görüntülü üçgenleme
print("\n=== 6. Çok görüntülü üçgenleme (sigma = 1 px, 500 deneme) ===")
Xh6 = np.array([0.3, -0.2, 1.2])


def kamera_halkasi(n, uzakliklar, rng_):
    kam = []
    for j in range(n):
        aci = np.radians(-40 + 80 * j / max(n - 1, 1))
        C = Xh6 + uzakliklar[j] * np.array([np.sin(aci), -np.cos(aci), 0.15])
        R_, t_ = bakis(C, Xh6 + rng_.normal(0, 0.05, 3))
        kam.append((R_, t_))
    return kam


rng6 = np.random.default_rng(6)
print(" görüntü sayısı | RMSE (mm): orta nokta, DLT, LM")
cok_tablo = []
for n in [2, 3, 5, 10, 20]:
    kam = kamera_halkasi(n, [6.0] * n, rng6)
    Pler = [izdusum_matrisi(Kc, R_, t_) for R_, t_ in kam]
    hata = {"orta": [], "dlt": [], "lm": []}
    for _ in range(500):
        xler = [izdus(P, Xh6[None])[0] + rng6.normal(0, 1.0, 2) for P in Pler]
        ray = [isin(Kc, R_, t_, x) for (R_, t_), x in zip(kam, xler)]
        Xo = orta_nokta([r[0] for r in ray], [r[1] for r in ray])
        Xd = oklid(dlt(Pler, xler))
        Xl = dogrusal_olmayan(Xd, Pler, xler)
        for k, X in zip(["orta", "dlt", "lm"], [Xo, Xd, Xl]):
            hata[k].append(np.sum((X - Xh6) ** 2))
    r = [np.sqrt(np.mean(hata[k])) * 1000 for k in ["orta", "dlt", "lm"]]
    cok_tablo.append((n, *r))
    print(f" {n:14d} | {r[0]:8.3f} {r[1]:8.3f} {r[2]:8.3f}")
print(" uzaklığı farklı iki kamera (2 m ve 20 m, aralarında 80°):")
kam = kamera_halkasi(2, [2.0, 20.0], rng6)
Pler = [izdusum_matrisi(Kc, R_, t_) for R_, t_ in kam]
hata = {"orta": [], "dlt": [], "lm": []}
for _ in range(2000):
    xler = [izdus(P, Xh6[None])[0] + rng6.normal(0, 1.0, 2) for P in Pler]
    ray = [isin(Kc, R_, t_, x) for (R_, t_), x in zip(kam, xler)]
    Xo = orta_nokta([r[0] for r in ray], [r[1] for r in ray])
    Xd = oklid(dlt(Pler, xler))
    Xl = dogrusal_olmayan(Xd, Pler, xler)
    for k, X in zip(["orta", "dlt", "lm"], [Xo, Xd, Xl]):
        hata[k].append(np.sum((X - Xh6) ** 2))
r = [np.sqrt(np.mean(hata[k])) * 1000 for k in ["orta", "dlt", "lm"]]
print(f"   RMSE (mm): orta nokta {r[0]:.3f}, DLT {r[1]:.3f}, LM {r[2]:.3f}")
fig, ax = plt.subplots(figsize=(6, 4))
C6 = np.array(cok_tablo)
for j, ad in enumerate(["orta nokta (7.4)", "DLT", "LM (7.5-7.6)"]):
    ax.loglog(C6[:, 0], C6[:, j + 1], "o-", label=ad)
ax.loglog(C6[:, 0], C6[0, 3] * np.sqrt(2 / C6[:, 0]), "k:", label="1/√n eğimi")
ax.set_xticks([2, 3, 5, 10, 20], ["2", "3", "5", "10", "20"]); ax.minorticks_off()
ax.set_yticks([3, 4, 5, 6, 8, 10], ["3", "4", "5", "6", "8", "10"])
ax.set_xlabel("görüntü sayısı n")
ax.set_ylabel("3B RMSE (mm)")
ax.set_title("Çok görüntülü üçgenleme, uzaklık 6 m, σ = 1 px")
ax.grid(True, which="both", alpha=0.3)
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(CIKTI / "0017_cok_goruntu.png", dpi=110)
plt.close(fig)
print("yazıldı: 0017_cok_goruntu.png")

# ===================================================================== 7. Kiralite
print("\n=== 7. Kiralite ve sonsuzdaki noktalar ===")


def derinlik_isareti(P, Xh):
    """Nokta kameranın önündeyse +. (P X~)_3 * W * sign(det M): X~'nın işaretinden bağımsız."""
    return np.sign((P @ Xh)[2] * Xh[3] * np.linalg.det(P[:, :3]))


Xu = Cort + 2000 * yon                                     # 2000 m uzakta, taban çizgisi 2 m
arkada, yon_hata, ileri_yon_hata = 0, [], []
rng7 = np.random.default_rng(7)
for _ in range(2000):
    xa = izdus(Pa, Xu[None])[0] + rng7.normal(0, 1.0, 2)
    xb = izdus(Pb, Xu[None])[0] + rng7.normal(0, 1.0, 2)
    Xd = dlt([Pa, Pb], [xa, xb])
    isaret = [derinlik_isareti(Pa, Xd), derinlik_isareti(Pb, Xd)]
    if isaret[0] < 0 and isaret[1] < 0:
        arkada += 1
        # SZ §7.1 sezgisi: ıraksayan ışınlar -> W = 0 (sonsuzdaki düzlem)
        va = isin(Kc, Ra, ta, xa)[1]
        vb = isin(Kc, Rb, tb, xb)[1]
        d_ = (va + vb) / np.linalg.norm(va + vb)
        yon_hata.append(np.degrees(np.arccos(np.clip(d_ @ yon, -1, 1))))
        Xd_ileri = Xd * np.sign(Xd[3])
        g = oklid(Xd_ileri) - Cort
        ileri_yon_hata.append(np.degrees(np.arccos(np.clip(g @ yon / np.linalg.norm(g), -1, 1))))
print(f"2000 m uzaktaki nokta, sigma = 1 px: {arkada}/2000 kestirim iki kameranın da arkasında")
print(f"bu noktalarda W=0 yönünün hatası medyan {np.median(yon_hata):.4f}°, "
      f"arkadaki noktanın yönü medyan {np.median(ileri_yon_hata):.1f}°")
Xon = np.array([0.0, 0.0, 1.0])
Xd = dlt([Pa, Pb], [izdus(Pa, Xon[None])[0], izdus(Pb, Xon[None])[0]])
print("SVD işareti keyfi: X~ =", Xd, " -X~ ile işaret testi:",
      derinlik_isareti(Pa, Xd), derinlik_isareti(Pa, -Xd))

# ===================================================================== 8. cv2.triangulatePoints
print("\n=== 8. cv2.triangulatePoints ===")
ua = izdus(Pa, X2) + rng.normal(0, 1.0, (1000, 2))
ub = izdus(Pb, X2) + rng.normal(0, 1.0, (1000, 2))
X4 = cv2.triangulatePoints(Pa, Pb, ua.T.astype(np.float64), ub.T.astype(np.float64))
print("girdi biçimi", ua.T.shape, "çıktı biçimi", X4.shape, "dtype", X4.dtype)
Xcv = (X4[:3] / X4[3]).T
Xbiz = np.array([oklid(dlt([Pa, Pb], [ua[i], ub[i]])) for i in range(1000)])
fark = np.abs(Xcv - Xbiz).max()
print(f"cv2 ile kendi DLT'miz en büyük fark: {fark:.2e} m (eşik 1e-9) -> "
      f"{'GEÇTİ' if fark < 1e-9 else 'KALDI'}")
print("bölmeden önce ilk sütun:", X4[:, 0], " bölünce:", Xcv[0], " gerçek:", X2[0])
X4f = cv2.triangulatePoints(Pa.astype(np.float32), Pb.astype(np.float32),
                            ua.T.astype(np.float32), ub.T.astype(np.float32))
print(f"float32 girdi: en büyük fark {np.abs((X4f[:3] / X4f[3]).T - Xbiz).max():.2e} m")
yanlis = cv2.triangulatePoints(Pa, Pb, ua[:5].astype(np.float64), ub[:5].astype(np.float64))
print("Nx2 (5x2) girdi verilirse çıktı biçimi:", yanlis.shape, "(hata yok, sonuç anlamsız)")
# normalleştirilmiş koordinatlarla: P = [R|t], noktalar undistortPoints çıktısı
na = cv2.undistortPoints(ua.reshape(-1, 1, 2), Kc, None).reshape(-1, 2)
nb = cv2.undistortPoints(ub.reshape(-1, 1, 2), Kc, None).reshape(-1, 2)
X4n = cv2.triangulatePoints(Pa_n, Pb_n, na.T, nb.T)
fark_n = np.abs((X4n[:3] / X4n[3]).T - Xbiz).max()
print(f"normalleştirilmiş koordinat + [R|t] ile piksel + K[R|t] farkı: {fark_n:.2e} m")
print(f"ortalama 3B hata: {np.mean(np.linalg.norm(Xcv - X2, axis=1)) * 1000:.3f} mm")

# ===================================================================== 9. İki IP kamera
print("\n=== 9. İki IP kamera: kişinin başı ===")
Kip = np.array([[1100.0, 0, 960], [0, 1100, 540], [0, 0, 1]])
dist = np.array([-0.30, 0.09, 0.0, 0.0, 0.0])              # geniş açı lens, fıçı bozulması
CA, CB = np.array([0.0, 0.0, 2.8]), np.array([6.0, 0.0, 2.8])
RA, tA = bakis(CA, [3.0, 4.0, 1.0])
RB, tB = bakis(CB, [3.0, 4.0, 1.0])
PA, PB = izdusum_matrisi(Kip, RA, tA), izdusum_matrisi(Kip, RB, tB)
bas = np.array([2.5, 4.0, 1.75])
pA = cv2.projectPoints(bas[None], cv2.Rodrigues(RA)[0], tA, Kip, dist)[0].reshape(2)
pB = cv2.projectPoints(bas[None], cv2.Rodrigues(RB)[0], tB, Kip, dist)[0].reshape(2)
print("baş pikseli A:", pA, " B:", pB)
vA = bas - CA
vB = bas - CB
print(f"taban çizgisi 6 m; A'ya uzaklık {np.linalg.norm(vA):.3f} m, B'ye {np.linalg.norm(vB):.3f} m; "
      f"üçgenleme açısı {np.degrees(np.arccos(vA @ vB / np.linalg.norm(vA) / np.linalg.norm(vB))):.2f}°")
# bozulmayı gidermeden (yanlış) ve giderip (doğru) üçgenle
X_yanlis = cv2.triangulatePoints(PA, PB, pA.reshape(2, 1), pB.reshape(2, 1))
qA = cv2.undistortPoints(pA.reshape(1, 1, 2), Kip, dist, P=Kip).reshape(2)
qB = cv2.undistortPoints(pB.reshape(1, 1, 2), Kip, dist, P=Kip).reshape(2)
X_dogru = cv2.triangulatePoints(PA, PB, qA.reshape(2, 1), qB.reshape(2, 1))
print("bozulma giderilmeden:", (X_yanlis[:3] / X_yanlis[3]).ravel(),
      f"hata {np.linalg.norm((X_yanlis[:3] / X_yanlis[3]).ravel() - bas) * 100:.1f} cm")
print("bozulma giderilince :", (X_dogru[:3] / X_dogru[3]).ravel(),
      f"hata {np.linalg.norm((X_dogru[:3] / X_dogru[3]).ravel() - bas) * 1000:.4f} mm")
bas2 = np.array([5.0, 1.8, 1.7])                           # B'nin altında, A'da görüntü kenarına yakın
p2A = cv2.projectPoints(bas2[None], cv2.Rodrigues(RA)[0], tA, Kip, dist)[0].reshape(2, 1)
p2B = cv2.projectPoints(bas2[None], cv2.Rodrigues(RB)[0], tB, Kip, dist)[0].reshape(2, 1)
X2y = cv2.triangulatePoints(PA, PB, p2A, p2B)
print("kenardaki ikinci kişi: piksel A", p2A.ravel(), " B", p2B.ravel(),
      f"; bozulma giderilmeden hata {np.linalg.norm((X2y[:3] / X2y[3]).ravel() - bas2) * 100:.1f} cm")
rng9 = np.random.default_rng(9)
E9 = []
for _ in range(2000):
    a_ = (pA + rng9.normal(0, 2.0, 2)).reshape(1, 1, 2)    # baş tespitinde 2 px gürültü
    b_ = (pB + rng9.normal(0, 2.0, 2)).reshape(1, 1, 2)
    qa = cv2.undistortPoints(a_, Kip, dist, P=Kip).reshape(2, 1)
    qb = cv2.undistortPoints(b_, Kip, dist, P=Kip).reshape(2, 1)
    Xh = cv2.triangulatePoints(PA, PB, qa, qb)
    E9.append((Xh[:3] / Xh[3]).ravel() - bas)
E9 = np.array(E9)
print("2 px gürültüde standart sapma (cm) X, Y, Z:", E9.std(axis=0) * 100)

# ===================================================================== 10. Gerçek stereo çift
print("\n=== 10. Gerçek stereo çift: OpenCV left/right satranç tahtası ===")
DESEN = (9, 6)
nesne = np.zeros((DESEN[0] * DESEN[1], 3), np.float32)
nesne[:, :2] = np.mgrid[0:DESEN[0], 0:DESEN[1]].T.reshape(-1, 2)   # kare kenarı = 1 birim
kriter = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)
nler, sol, sag = [], [], []
for no in [1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14]:
    gl = cv2.imread(str(veri_yolu(f"left{no:02d}.jpg")), cv2.IMREAD_GRAYSCALE)
    gr = cv2.imread(str(veri_yolu(f"right{no:02d}.jpg")), cv2.IMREAD_GRAYSCALE)
    okl, kl = cv2.findChessboardCorners(gl, DESEN)
    okr, kr = cv2.findChessboardCorners(gr, DESEN)
    if okl and okr:
        sol.append(cv2.cornerSubPix(gl, kl, (11, 11), (-1, -1), kriter))
        sag.append(cv2.cornerSubPix(gr, kr, (11, 11), (-1, -1), kriter))
        nler.append(nesne)
boyut = gl.shape[::-1]
print(f"iki görüntüde de bulunan çift: {len(sol)}")
rmsL, KL, dL, _, _ = cv2.calibrateCamera(nler, sol, boyut, None, None)
rmsR, KR, dR, _, _ = cv2.calibrateCamera(nler, sag, boyut, None, None)
rmsS, _, _, _, _, Rst, Tst, _, _ = cv2.stereoCalibrate(
    nler, sol, sag, KL, dL, KR, dR, boyut, flags=cv2.CALIB_FIX_INTRINSIC)
print(f"RMS sol {rmsL:.3f}, sağ {rmsR:.3f}, stereo {rmsS:.3f} px; "
      f"taban çizgisi |T| = {np.linalg.norm(Tst):.3f} kare")
PL = np.hstack([np.eye(3), np.zeros((3, 1))])
PR = np.hstack([Rst, Tst.reshape(3, 1)])
kenar_dogru, kenar_ham, duzlem, ilk3b = [], [], [], None
for j in range(len(sol)):
    nL = cv2.undistortPoints(sol[j], KL, dL).reshape(-1, 2)
    nR = cv2.undistortPoints(sag[j], KR, dR).reshape(-1, 2)
    Xs = cv2.triangulatePoints(PL, PR, nL.T, nR.T)
    Xs = (Xs[:3] / Xs[3]).T.reshape(DESEN[1], DESEN[0], 3)
    kenar = np.r_[np.linalg.norm(np.diff(Xs, axis=1), axis=2).ravel(),
                  np.linalg.norm(np.diff(Xs, axis=0), axis=2).ravel()]
    kenar_dogru.append(kenar)
    Y = Xs.reshape(-1, 3)
    duzlem.append(np.linalg.svd(Y - Y.mean(0), compute_uv=False)[2] / np.sqrt(len(Y)))
    if j == 0:
        ilk3b = Xs
        derinlik = Xs[..., 2]
    # bozulma giderilmeden, K'li P ile
    Xh = cv2.triangulatePoints(KL @ PL, KR @ PR, sol[j].reshape(-1, 2).T, sag[j].reshape(-1, 2).T)
    Xh = (Xh[:3] / Xh[3]).T.reshape(DESEN[1], DESEN[0], 3)
    kenar_ham.append(np.r_[np.linalg.norm(np.diff(Xh, axis=1), axis=2).ravel(),
                           np.linalg.norm(np.diff(Xh, axis=0), axis=2).ravel()])
kd, kh = np.concatenate(kenar_dogru), np.concatenate(kenar_ham)
print(f"komşu köşe uzaklığı (bozulma giderilmiş): ortalama {kd.mean():.4f}, "
      f"std {kd.std():.4f} kare (gerçek 1)")
print(f"komşu köşe uzaklığı (bozulma giderilmeden): ortalama {kh.mean():.4f}, std {kh.std():.4f} kare")
print(f"düzlemden sapma RMS ortalaması: {np.mean(duzlem):.4f} kare")
print(f"çift 1: derinlik aralığı {derinlik.min():.2f} - {derinlik.max():.2f} kare")
print(f"göreli kenar hatası |ort-1| = {abs(kd.mean() - 1) * 100:.2f}% (eşik 2%) -> "
      f"{'GEÇTİ' if abs(kd.mean() - 1) < 0.02 else 'KALDI'}")
fig = plt.figure(figsize=(10, 4))
a1 = fig.add_subplot(1, 2, 1, projection="3d")
Y = ilk3b.reshape(-1, 3)
a1.scatter(Y[:, 0], Y[:, 2], -Y[:, 1], c=Y[:, 2], cmap="viridis", s=12)
CR = (-Rst.T @ Tst).ravel()                                # sağ kameranın merkezi
a1.scatter([0, CR[0]], [0, CR[2]], [0, -CR[1]], c="r", marker="^", s=40)
a1.set_xlabel("X (kare)")
a1.set_ylabel("Z (derinlik)")
a1.set_zlabel("−Y")
a1.set_title("left01/right01: üçgenlenen 54 köşe\n(kırmızı: kamera merkezleri)")
a2 = fig.add_subplot(1, 2, 2)
a2.hist(kd, bins=40, alpha=0.7, label="bozulma giderilmiş")
a2.hist(kh, bins=40, alpha=0.7, label="bozulma giderilmeden")
a2.axvline(1.0, color="k", ls=":")
a2.set_xlabel("komşu köşe uzaklığı (kare)")
a2.set_ylabel("sayı")
a2.set_title(f"{len(sol)} çift, {len(kd)} kenar")
a2.legend(fontsize=8)
fig.tight_layout()
fig.savefig(CIKTI / "0017_satranc_3b.png", dpi=110)
plt.close(fig)
print("yazıldı: 0017_satranc_3b.png")
