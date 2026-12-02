"""Ders 0013 — Kamera kalibrasyonu: Zhang yöntemi.

Bölümler:
  1. Elle örnek: H = K[r1 r2 t], v12 ve v11-v22, B'den K, R ve t; tek değişkenli LM adımı
  2. Sentetik veri: bilinen K ve bozulma, 10 poz; normalleştirilmiş DLT ile homografi
  3. Zhang kapalı çözümü: Vb = 0, Ek B ile K; koşul sayısı; en yakın dönme matrisi (SVD)
  4. Bozulma için doğrusal en küçük kareler (ZH denklem 13)
  5. Levenberg-Marquardt sıfırdan: adım tablosu; lambda ile GN-gradyan geçişi; GN ve gradyan inişi; cv2.calibrateCamera
  6. Poz çeşitliliği: eğim açısı, görüntü sayısı, paralel düzlemler, görüntü kapsaması
  7. Kalibrasyon hedefleri: sentetik satranç tahtasında cornerSubPix doğruluğu; ChArUco; nokta ızgarası
  8. Gerçek görüntü (OpenCV örneği left01..14): kendi zincirimiz ve cv2.calibrateCameraExtended; k3 ve dışarıda bırakma
  9. Doğrulama: düz çizgi testi, bilinen uzunluk testi, odak değişiminin etkisi
Bu derste kamera karesi yerine OpenCV örnek görüntüleri kullanılır (asama-4/veri/opencv).
Yalnız CPU, yaklaşık 40 saniye. Tohum sabit.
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
np.set_printoptions(precision=6, suppress=True)
cv2.setRNGSeed(0)
ADRES = "https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/"
DESEN = (9, 6)                             # iç köşe sayısı (sütun, satır)


def veri_yolu(ad):
    """Örnek dosyanın yolunu döndürür; yoksa indirme adresini yazar ve çıkar."""
    yol = VERI / ad
    if not yol.exists():
        print(f"{yol} yok. İndir: {ADRES}{ad}")
        sys.exit(1)
    return yol


# ---------------------------------------------------------------- homografi (Ders 0012)
def normallestirme(p):
    """Hartley: ağırlık merkezi orijine, ortalama uzaklık sqrt(2). 3x3 T döner."""
    m = p.mean(axis=0)
    s = np.sqrt(2) / np.mean(np.linalg.norm(p - m, axis=1))
    return np.array([[s, 0, -s * m[0]], [0, s, -s * m[1]], [0, 0, 1]])


def homografi_dlt(src, dst):
    """Normalleştirilmiş DLT: dst ~ H src. src, dst: (N, 2)."""
    Ts, Td = normallestirme(src), normallestirme(dst)
    s = (Ts @ np.c_[src, np.ones(len(src))].T).T
    d = (Td @ np.c_[dst, np.ones(len(dst))].T).T
    satir = []
    for (x, y, _), (u, v, _) in zip(s, d):
        satir.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        satir.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    _, _, Vt = np.linalg.svd(np.array(satir))
    Hn = Vt[-1].reshape(3, 3)
    H = np.linalg.inv(Td) @ Hn @ Ts
    return H / H[2, 2]


# ---------------------------------------------------------------- Zhang kapalı çözümü
def v_ij(H, i, j):
    """ZH (7): h_i^T B h_j = v_ij^T b, b = (B11, B12, B22, B13, B23, B33)."""
    a, c = H[:, i], H[:, j]
    return np.array([a[0] * c[0], a[0] * c[1] + a[1] * c[0], a[1] * c[1],
                     a[2] * c[0] + a[0] * c[2], a[2] * c[1] + a[1] * c[2], a[2] * c[2]])


def V_kur(Hler, carpiklik_sifir=False):
    """ZH (8)-(9): her homografi iki satır. İsteğe bağlı gamma = 0 satırı (n = 2 için)."""
    satir = []
    for H in Hler:
        satir += [v_ij(H, 0, 1), v_ij(H, 0, 0) - v_ij(H, 1, 1)]
    if carpiklik_sifir:
        satir.append(np.array([0, 1, 0, 0, 0, 0.0]))
    return np.array(satir)


def K_from_b(b):
    """ZH Ek B: b'den (ölçek nu keyfi) alpha, beta, gamma, u0, v0."""
    if b[0] < 0:                            # B pozitif tanımlı olmalı: işareti düzelt
        b = -b
    B11, B12, B22, B13, B23, B33 = b
    v0 = (B12 * B13 - B11 * B23) / (B11 * B22 - B12**2)
    nu = B33 - (B13**2 + v0 * (B12 * B13 - B11 * B23)) / B11
    alfa = np.sqrt(nu / B11)
    beta = np.sqrt(nu * B11 / (B11 * B22 - B12**2))
    gama = -B12 * alfa**2 * beta / nu
    u0 = gama * v0 / beta - B13 * alfa**2 / nu
    return np.array([[alfa, gama, u0], [0, beta, v0], [0, 0, 1]])


def zhang_kapali(Hler, boyut=None, carpiklik_sifir=False, bilgi=False):
    """Kapalı çözüm. boyut verilirse piksel koordinatı önce T ile normalleştirilir:
    T H = (T K)[r1 r2 t] ve T K hâlâ üst üçgendir; sonra K = T^-1 (T K)."""
    if boyut is not None:
        w, h = boyut
        s = 2.0 / (w + h)
        T = np.array([[s, 0, -s * w / 2], [0, s, -s * h / 2], [0, 0, 1]])
    else:
        T = np.eye(3)
    V = V_kur([T @ H for H in Hler], carpiklik_sifir)
    _, S, Vt = np.linalg.svd(V)
    K = np.linalg.inv(T) @ K_from_b(Vt[-1])
    K = K / K[2, 2]
    if bilgi:
        return K, S
    return K


def en_yakin_donme(Q):
    """ZH Ek C: min ||R - Q||_F, R^T R = I. Ek olarak det(R) = +1 zorlanır."""
    U, _, Vt = np.linalg.svd(Q)
    d = np.sign(np.linalg.det(U @ Vt))
    return U @ np.diag([1, 1, d]) @ Vt


def dis_parametre(K, H):
    """ZH §3.1: mu = ||K^-1 h1||; r1 = K^-1 h1 / mu, r2 = K^-1 h2 / mu, r3 = r1 x r2, t = K^-1 h3 / mu."""
    Ki = np.linalg.inv(K)
    n1, n2 = np.linalg.norm(Ki @ H[:, 0]), np.linalg.norm(Ki @ H[:, 1])
    mu_ters = 1.0 / n1
    r1, r2, t = mu_ters * Ki @ H[:, 0], mu_ters * Ki @ H[:, 1], mu_ters * Ki @ H[:, 2]
    if t[2] < 0:                            # düzlem kameranın önünde olmalı
        r1, r2, t = -r1, -r2, -t
    Q = np.c_[r1, r2, np.cross(r1, r2)]
    return Q, en_yakin_donme(Q), t, n1 / n2


# ---------------------------------------------------------------- izdüşüm modeli
def bozma(x, y, D):
    """Brown-Conrady, OpenCV sırası D = (k1, k2, p1, p2, k3) (Ders 0002)."""
    k1, k2, p1, p2, k3 = D
    r2 = x * x + y * y
    g = 1 + k1 * r2 + k2 * r2**2 + k3 * r2**3
    return (x * g + 2 * p1 * x * y + p2 * (r2 + 2 * x * x),
            y * g + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y)


def proje(p, nesne, n):
    """p = (fx, fy, cx, cy, k1, k2, p1, p2, k3, rvec_1, tvec_1, ..., rvec_n, tvec_n).
    Çarpıklık 0 (OpenCV gibi). Dönüş: (n, M, 2) piksel."""
    fx, fy, cx, cy = p[:4]
    D = p[4:9]
    cikti = np.empty((n, len(nesne), 2))
    for i in range(n):
        R = cv2.Rodrigues(p[9 + 6 * i: 12 + 6 * i])[0]
        Xc = nesne @ R.T + p[12 + 6 * i: 15 + 6 * i]
        xd, yd = bozma(Xc[:, 0] / Xc[:, 2], Xc[:, 1] / Xc[:, 2], D)
        cikti[i, :, 0] = fx * xd + cx
        cikti[i, :, 1] = fy * yd + cy
    return cikti


def jacobian(f, p, h_bagil=1e-6):
    """Merkezî fark ile J = dr/dp (sütun sütun)."""
    r0 = f(p)
    J = np.empty((len(r0), len(p)))
    for j in range(len(p)):
        h = h_bagil * max(1.0, abs(p[j]))
        e = np.zeros_like(p)
        e[j] = h
        J[:, j] = (f(p + e) - f(p - e)) / (2 * h)
    return J


def lm(f, p0, maks=100, lam0=1e-3, yontem="lm", eta=None, kayit=None, yazdir=False):
    """Levenberg-Marquardt (SZ A.48-A.50, Marquardt ölçeklemesi diag(J^T J)).
    yontem: 'lm' | 'gn' (lambda = 0, her adım kabul) | 'gd' (ölçekli gradyan, geri izlemeli adım).
    Maliyet F = 0.5 ||r||^2. Kabul: rho > 0. Uyarlama: kabulde lambda/10, rette lambda*10."""
    p = p0.copy()
    r = f(p)
    F = 0.5 * r @ r
    lam = lam0
    for k in range(maks):
        J = jacobian(f, p)
        A, g = J.T @ J, J.T @ r
        Dg = np.diag(A).copy()
        ret = 0
        while True:
            if yontem == "gd":
                delta = -eta * g / Dg
            else:
                delta = np.linalg.solve(A + lam * np.diag(Dg), -g)
            r_yeni = f(p + delta)
            F_yeni = 0.5 * r_yeni @ r_yeni
            tahmin = -(g @ delta + 0.5 * delta @ A @ delta)   # L(0) - L(delta)
            rho = (F - F_yeni) / tahmin
            if yontem == "gn" or (yontem == "lm" and rho > 0) or (yontem == "gd" and F_yeni < F):
                break
            if yontem == "gd":
                eta *= 0.5
            else:
                lam *= 10
            ret += 1
        if yazdir:
            print(f"  {k + 1:3d}  RMS={np.sqrt(2 * F_yeni / (len(r) / 2)):.6f} px  "
                  f"lambda={lam:.1e}  rho={rho:7.4f}  ret={ret}  |delta|={np.linalg.norm(delta):.2e}")
        p, r, F_eski, F = p + delta, r_yeni, F, F_yeni
        if yontem == "lm":
            lam = max(lam / 10, 1e-12)
        if kayit is not None:
            kayit.append(np.sqrt(2 * F / (len(r) / 2)))
        if np.linalg.norm(delta) < 1e-10 * (np.linalg.norm(p) + 1e-10) or abs(F_eski - F) < 1e-14 * F_eski:
            break
    return p, k + 1


def kisitla(f, p_tam, serbest):
    """Yalnız serbest indisli parametreleri değiştiren alt problem (ör. k3 = 0 sabit)."""
    def birlestir(q):
        p = p_tam.copy()
        p[serbest] = q
        return p
    return (lambda q: f(birlestir(q))), p_tam[serbest].copy(), birlestir


def rms(r):
    """Nokta başına RMS yeniden projeksiyon hatası: sqrt(sum |e|^2 / nokta sayısı)."""
    return np.sqrt(np.sum(r**2) / (len(r) / 2))


# ---------------------------------------------------------------- sentetik sahne
def rastgele_poz(rng, aci_der, nesne, K, boyut, derinlik=(450, 650)):
    """Rastgele eksen etrafında aci_der derece döndürülmüş, görüntüye sığan düzlem pozu."""
    w, h = boyut
    merkez = nesne.mean(axis=0)
    for _ in range(1000):
        eks = rng.normal(size=3)
        eks /= np.linalg.norm(eks)
        rv = np.deg2rad(aci_der) * eks
        R = cv2.Rodrigues(rv)[0]
        Z = rng.uniform(*derinlik)
        ofs = rng.uniform(-0.2, 0.2, 2) * Z
        t = np.array([ofs[0], ofs[1], Z]) - R @ merkez
        Xc = nesne @ R.T + t
        u = Xc[:, 0] / Xc[:, 2] * K[0, 0] + K[0, 2]
        v = Xc[:, 1] / Xc[:, 2] * K[1, 1] + K[1, 2]
        if Xc[:, 2].min() > 0 and u.min() > 10 and u.max() < w - 10 and v.min() > 10 and v.max() < h - 10:
            return rv, t
    raise RuntimeError("poz bulunamadı")


def gozlem(K, D, pozlar, nesne, rng, sigma):
    p = np.r_[K[0, 0], K[1, 1], K[0, 2], K[1, 2], D, np.concatenate([np.r_[rv, t] for rv, t in pozlar])]
    m = proje(p, nesne, len(pozlar))
    return m + rng.normal(scale=sigma, size=m.shape), p


def zincir(nesne, goruntu, boyut, yazdir=False):
    """Zhang zinciri: homografi -> kapalı çözüm -> dış parametre -> doğrusal k1,k2 -> başlangıç p."""
    n = len(goruntu)
    Hler = [homografi_dlt(nesne[:, :2], g) for g in goruntu]
    K = zhang_kapali(Hler, boyut)
    poz = []
    for H in Hler:
        _, R, t, _ = dis_parametre(K, H)
        poz.append(np.r_[cv2.Rodrigues(R)[0].ravel(), t])
    p = np.r_[K[0, 0], K[1, 1], K[0, 2], K[1, 2], np.zeros(5), np.concatenate(poz)]
    p[4:6] = dogrusal_k(p, nesne, goruntu)
    return p, K, Hler


def dogrusal_k(p, nesne, goruntu):
    """ZH (11)-(13): ideal pikseller (u, v) ve gözlem farkından k = (D^T D)^-1 D^T d."""
    q = p.copy()
    q[4:9] = 0
    ideal = proje(q, nesne, len(goruntu))
    fx, fy, cx, cy = p[:4]
    Dsat, dsat = [], []
    for i in range(len(goruntu)):
        u, v = ideal[i, :, 0], ideal[i, :, 1]
        x, y = (u - cx) / fx, (v - cy) / fy
        r2 = x * x + y * y
        Dsat += [np.c_[(u - cx) * r2, (u - cx) * r2**2], np.c_[(v - cy) * r2, (v - cy) * r2**2]]
        dsat += [goruntu[i][:, 0] - u, goruntu[i][:, 1] - v]
    Dm, dv = np.vstack(Dsat), np.concatenate(dsat)
    return np.linalg.solve(Dm.T @ Dm, Dm.T @ dv)


# ================================================================== 1
print(f"OpenCV {cv2.__version__}, NumPy {np.__version__}")
print("\n=== 1. Elle örnek ===")
K0 = np.array([[200.0, 0, 100], [0, 200, 80], [0, 0, 1]])
r1, r2, t0 = np.array([1.0, 0, 0]), np.array([0, 0.8, 0.6]), np.array([-1.0, -0.5, 5])
H0 = K0 @ np.c_[r1, r2, t0]
print("H = K[r1 r2 t] =\n", H0)
Hs = H0 / H0[2, 2]
print("H / H33 =\n", Hs)
b_dogru = np.array([1, 0, 1, -100, -80, 56400.0])    # 40000 * B
print("v12 =", v_ij(Hs, 0, 1), f" v12.b = {v_ij(Hs, 0, 1) @ b_dogru:.1e}")
print("v11 - v22 =", v_ij(Hs, 0, 0) - v_ij(Hs, 1, 1),
      f" (v11-v22).b = {(v_ij(Hs, 0, 0) - v_ij(Hs, 1, 1)) @ b_dogru:.1e}")
print("Ek B ile b'den K =\n", K_from_b(b_dogru))
Q, R, t, oran = dis_parametre(K0, Hs)
print("1/mu = 1/||K^-1 h1|| =", 1 / np.linalg.norm(np.linalg.inv(K0) @ Hs[:, 0]))
print("R =\n", R, "\nt =", t)
Qg = np.array([[1, -0.1, 0], [0.1, 1, 0], [0, 0, 1.0]])
print("Q (ölçekli dönme) için en yakın dönme =\n", en_yakin_donme(Qg))
# tek değişkenli LM: r(p) = p^2 - 2, p0 = 1
p_, r_, J_ = 1.0, 1.0**2 - 2, 2.0
for ad, d_ in (("GN", -J_ * r_ / J_**2), ("LM lambda=1", -J_ * r_ / (J_**2 + 1 * J_**2))):
    rn = (p_ + d_)**2 - 2
    tah = 0.5 * r_**2 - 0.5 * (r_ + J_ * d_)**2
    print(f"{ad}: delta = {d_:.4f}, F: {0.5 * r_**2:.5f} -> {0.5 * rn**2:.5f}, tahmin edilen azalma {tah:.5f}, "
          f"rho = {(0.5 * r_**2 - 0.5 * rn**2) / tah:.4f}")

# ================================================================== 2
print("\n=== 2. Sentetik veri ve homografi ===")
rng = np.random.default_rng(0)
BOYUT = (640, 480)
K_dogru = np.array([[820.0, 0, 330], [0, 810, 245], [0, 0, 1]])
D_dogru = np.array([-0.28, 0.10, 0.001, -0.0005, 0.0])
gx, gy = np.meshgrid(np.arange(DESEN[0]), np.arange(DESEN[1]))
NESNE = np.c_[gx.ravel() * 25.0, gy.ravel() * 25.0, np.zeros(gx.size)]   # mm, Z = 0
pozlar = [rastgele_poz(rng, rng.uniform(20, 45), NESNE, K_dogru, BOYUT) for _ in range(10)]
gozlem_temiz, p_dogru = gozlem(K_dogru, np.zeros(5), pozlar, NESNE, rng, 0.0)
H1 = homografi_dlt(NESNE[:, :2], gozlem_temiz[0])
Rg = cv2.Rodrigues(pozlar[0][0])[0]
H1_dogru = K_dogru @ np.c_[Rg[:, 0], Rg[:, 1], pozlar[0][1]]
print("görüntü 1: |H_DLT - H_doğru| / |H| =",
      f"{np.linalg.norm(H1 - H1_dogru / H1_dogru[2, 2]) / np.linalg.norm(H1):.2e}  (gürültüsüz, bozulmasız)")

# ================================================================== 3
print("\n=== 3. Zhang kapalı çözümü ===")
Hler = [homografi_dlt(NESNE[:, :2], g) for g in gozlem_temiz]
Kz, S = zhang_kapali(Hler, BOYUT, bilgi=True)
print("gürültüsüz, bozulmasız: K =\n", Kz)
print(f"en büyük bağıl hata {np.abs(Kz - K_dogru).max() / 820:.2e}; V tekil değerleri (normalleştirilmiş) {S}")
_, S_ham = zhang_kapali(Hler, None, bilgi=True)
print(f"V koşul sayısı s1/s5: ham piksel {S_ham[0] / S_ham[4]:.2e}, normalleştirilmiş {S[0] / S[4]:.2e}")
gozlem_gurultu, _ = gozlem(K_dogru, np.zeros(5), pozlar, NESNE, rng, 0.5)
Hn = [homografi_dlt(NESNE[:, :2], g) for g in gozlem_gurultu]
Kn = zhang_kapali(Hn, BOYUT)
Kh = zhang_kapali(Hn, None)
print("sigma = 0.5 px: K (normalleştirilmiş) =\n", Kn)
print("sigma = 0.5 px: K (ham piksel) =\n", Kh)
Q, R, t, oran = dis_parametre(Kn, Hn[0])
print(f"görüntü 1: ||Q^T Q - I||_F = {np.linalg.norm(Q.T @ Q - np.eye(3)):.2e}, det Q = {np.linalg.det(Q):.6f}, "
      f"||K^-1 h1|| / ||K^-1 h2|| = {oran:.6f}")
print(f"           ||R^T R - I||_F = {np.linalg.norm(R.T @ R - np.eye(3)):.2e}, det R = {np.linalg.det(R):.6f}, "
      f"açı farkı R ile doğru = {np.rad2deg(np.linalg.norm(cv2.Rodrigues(R @ Rg.T)[0])):.4f} derece")
print(f"           t = {t}, doğru t = {pozlar[0][1]}")

# ================================================================== 4
print("\n=== 4. Bozulma: doğrusal en küçük kareler ===")
gozlem_boz, p_dogru = gozlem(K_dogru, D_dogru, pozlar, NESNE, rng, 0.3)
f_boz = lambda p: (proje(p, NESNE, 10) - gozlem_boz).ravel()
p_bas0 = zincir(NESNE, gozlem_boz, BOYUT)[0].copy()
p_bas0[4:6] = 0
p_bas, K_bas, _ = zincir(NESNE, gozlem_boz, BOYUT)
print("bozulmalı veride kapalı çözüm K =\n", K_bas)
print(f"doğrusal k1, k2 = {p_bas[4]:.5f}, {p_bas[5]:.5f}  (doğru {D_dogru[0]}, {D_dogru[1]})")
print(f"RMS: kapalı çözüm (k = 0) {rms(f_boz(p_bas0)):.3f} px, k eklenince {rms(f_boz(p_bas)):.3f} px")
print("aynı formül doğru K ve doğru pozlarla: k1, k2 =", dogrusal_k(p_dogru, NESNE, gozlem_boz))

# ================================================================== 5
print("\n=== 5. Levenberg-Marquardt ===")
SERBEST = np.r_[0:8, 9:len(p_bas)]          # k3 (indis 8) sıfırda sabit; 8 iç + 60 dış parametre
f5, q_bas, birlestir = kisitla(f_boz, p_bas, SERBEST)
r0 = f5(q_bas)
J0 = jacobian(f5, q_bas)
A0, g0 = J0.T @ J0, J0.T @ r0
d_gn = np.linalg.solve(A0, -g0)
d_gd = -g0 / np.diag(A0)
cos = lambda a, b: a @ b / np.linalg.norm(a) / np.linalg.norm(b)
print(f"J boyutu {J0.shape}, cond(J^T J) = {np.linalg.cond(A0):.2e}")
print(" lambda     cos(GN)   cos(-D^-1 g)   |delta|")
for lam in (1e-6, 1e-3, 1e-1, 1e1, 1e3, 1e6):
    d = np.linalg.solve(A0 + lam * np.diag(np.diag(A0)), -g0)
    print(f" {lam:7.0e}   {cos(d, d_gn):7.4f}   {cos(d, d_gd):10.4f}    {np.linalg.norm(d):.3e}")
print("LM adımları:")
iz_lm, iz_gn, iz_gd = [rms(r0)], [rms(r0)], [rms(r0)]
t0_ = time.perf_counter()
q_lm, n_lm = lm(f5, q_bas, kayit=iz_lm, yazdir=True)
p_lm = birlestir(q_lm)
print(f"LM: {n_lm} adım, {time.perf_counter() - t0_:.2f} s, RMS {iz_lm[-1]:.6f} px")
q_gn, n_gn = lm(f5, q_bas, yontem="gn", maks=50, kayit=iz_gn)
print(f"GN (lambda = 0): {n_gn} adım, RMS {iz_gn[-1]:.6f} px")
q_gd, n_gd = lm(f5, q_bas, maks=200, yontem="gd", eta=1.0, kayit=iz_gd)
print(f"ölçekli gradyan inişi: {n_gd} adım, RMS {iz_gd[-1]:.6f} px")
# kötü başlangıç: f = 400, ana nokta merkez, k = 0
q_kotu = q_bas.copy()
q_kotu[:8] = [400, 400, 320, 240, 0, 0, 0, 0]
iz_lm2, iz_gn2 = [rms(f5(q_kotu))], [rms(f5(q_kotu))]
q_lm2, n_lm2 = lm(f5, q_kotu, kayit=iz_lm2)
q_gn2, n_gn2 = lm(f5, q_kotu, yontem="gn", maks=30, kayit=iz_gn2)
print(f"kötü başlangıç (f = 400, k = 0), RMS {iz_lm2[0]:.1f} px: LM {n_lm2} adım RMS {iz_lm2[-1]:.6f}; "
      f"GN {n_gn2} adım RMS {iz_gn2[-1]:.6g}, en büyük ara RMS {max(iz_gn2):.3g}")
nesneler = [NESNE.astype(np.float32)] * 10
goruntuler = [g.astype(np.float32).reshape(-1, 1, 2) for g in gozlem_boz]
rms_cv, K_cv, D_cv, _, _ = cv2.calibrateCamera(nesneler, goruntuler, BOYUT, None, None, flags=cv2.CALIB_FIX_K3)
rms_cv5, K_cv5, D_cv5, _, _ = cv2.calibrateCamera(nesneler, goruntuler, BOYUT, None, None)
p_lm5, _ = lm(f_boz, p_lm)
print(f"cv2.calibrateCamera (k3 sabit) RMS = {rms_cv:.6f} px; NumPy LM RMS = {iz_lm[-1]:.6f} px")
print("             fx        fy        cx        cy        k1        k2        p1         p2         k3")
for ad, q in (("doğru", p_dogru[:9]), ("NumPy LM", p_lm[:9]),
              ("OpenCV", np.r_[K_cv[0, 0], K_cv[1, 1], K_cv[0, 2], K_cv[1, 2], D_cv.ravel()]),
              ("LM, k3 de", p_lm5[:9]),
              ("OpenCV 5k", np.r_[K_cv5[0, 0], K_cv5[1, 1], K_cv5[0, 2], K_cv5[1, 2], D_cv5.ravel()])):
    print(f"{ad:9s}" + "".join(f"{v:10.4f}" for v in q[:4]) + "".join(f"{v:10.5f}" for v in q[4:]))
print(f"k3 serbest: NumPy LM RMS {rms(f_boz(p_lm5)):.6f} px, OpenCV RMS {rms_cv5:.6f} px")
print("OpenCV initCameraMatrix2D başlangıcı =\n", cv2.initCameraMatrix2D(nesneler, goruntuler, BOYUT))

fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
ax[0].semilogy(iz_lm, "o-", label="LM")
ax[0].semilogy(iz_gn, "s--", label="Gauss-Newton")
ax[0].semilogy(iz_gd, "-", label="ölçekli gradyan inişi")
ax[0].axhline(0.3 * np.sqrt(2 * (len(r0) - len(q_bas)) / len(r0)), color="0.6", lw=0.8, ls=":")   # sigma sqrt(2(M-P)/M)
ax[0].set_xlim(0, 60); ax[0].set_xlabel("adım"); ax[0].set_ylabel("RMS (px)")
ax[0].set_title("Zhang başlangıcından"); ax[0].legend()
ax[1].semilogy(iz_lm2, "o-", label="LM")
ax[1].semilogy(iz_gn2, "s--", label="Gauss-Newton")
ax[1].set_xlabel("adım"); ax[1].set_title("kötü başlangıç (f = 400, k = 0)"); ax[1].legend()
fig.tight_layout(); fig.savefig(CIKTI / "0013_lm_yakinsama.png", dpi=110); plt.close(fig)


# ================================================================== 6
print("\n=== 6. Poz çeşitliliği ve dejenere durum ===")
BAYRAK0 = (cv2.CALIB_FIX_K1 | cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3 | cv2.CALIB_ZERO_TANGENT_DIST)


def deneme(rng, n, aci, sigma=0.5, deneme_sayisi=50):
    """Bozulmasız kamera; kapalı çözüm ve OpenCV iyileştirmesinde fx bağıl hata (%) ve cx hatası."""
    hk, hl, cxk, cxl, basarisiz = [], [], [], [], 0
    for _ in range(deneme_sayisi):
        pz = [rastgele_poz(rng, aci, NESNE, K_dogru, BOYUT) for _ in range(n)]
        g, _ = gozlem(K_dogru, np.zeros(5), pz, NESNE, rng, sigma)
        Hl = [homografi_dlt(NESNE[:, :2], x) for x in g]
        with np.errstate(invalid="ignore"):
            K = zhang_kapali(Hl, BOYUT, carpiklik_sifir=(n == 2))
        if not np.all(np.isfinite(K)) or not (0 < K[0, 2] < BOYUT[0] and 0 < K[1, 2] < BOYUT[1]):
            basarisiz += 1                  # B pozitif tanımlı değil ya da ana nokta görüntü dışında
            continue
        K[0, 1] = 0                         # OpenCV çarpıklık kestirmez
        _, Kc, _, _, _ = cv2.calibrateCamera([NESNE.astype(np.float32)] * n,
                                             [x.astype(np.float32).reshape(-1, 1, 2) for x in g], BOYUT,
                                             K.copy(), np.zeros(5), flags=BAYRAK0 | cv2.CALIB_USE_INTRINSIC_GUESS)
        hk.append(abs(K[0, 0] - 820) / 820 * 100); hl.append(abs(Kc[0, 0] - 820) / 820 * 100)
        cxk.append(abs(K[0, 2] - 330)); cxl.append(abs(Kc[0, 2] - 330))
    return np.mean(hk), np.mean(hl), np.mean(cxk), np.mean(cxl), basarisiz


rng6 = np.random.default_rng(1)
acilar = [5, 15, 30, 45, 60, 75]
print("3 görüntü, sigma = 0.5 px, 50 deneme. açı: fx bağıl hata % (kapalı / LM), |cx hata| px (kapalı / LM), başarısız")
sonuc_aci = []
for a in acilar:
    s = deneme(rng6, 3, a)
    sonuc_aci.append(s)
    print(f"  {a:2d}°: {s[0]:7.3f} / {s[1]:6.3f}   {s[2]:7.2f} / {s[3]:6.2f}   {s[4]}")
print("45°, görüntü sayısı (n = 2'de gamma = 0 satırı eklenir):")
sayilar = [2, 3, 5, 10, 15]
sonuc_n = []
for n in sayilar:
    s = deneme(rng6, n, 45)
    sonuc_n.append(s)
    print(f"  n = {n:2d}: {s[0]:7.3f} / {s[1]:6.3f}   {s[2]:7.2f} / {s[3]:6.2f}   {s[4]}")
# paralel düzlemler: yalnız z ekseni etrafında dönme (ZH Önerme 1)
R1 = cv2.Rodrigues(np.deg2rad(np.array([30.0, 10, 0])))[0]
Hp = []
for i, th in enumerate((0, 40, 80)):
    Rz = cv2.Rodrigues(np.array([0, 0, np.deg2rad(th)]))[0]
    R = R1 @ Rz
    t = np.array([-100.0 + 20 * i, -60, 550]) - R @ NESNE.mean(axis=0) + np.array([0, 0, 0])
    Hp.append(K_dogru @ np.c_[R[:, 0], R[:, 1], t])
with np.errstate(invalid="ignore"):         # dejenere: B'den K çıkmaz (karekök negatif)
    _, Sp = zhang_kapali(Hp, BOYUT, bilgi=True)
BILIMSEL = {"float": "{:.2e}".format}
print("paralel 3 düzlem, gürültüsüz: V'nin tekil değerleri =", np.array2string(Sp, formatter=BILIMSEL))
_, Sg = zhang_kapali(Hler[:3], BOYUT, bilgi=True)
print("farklı yönlü 3 düzlem, gürültüsüz: V'nin tekil değerleri =", np.array2string(Sg, formatter=BILIMSEL))

# kapsama: tahta yalnız merkezde (uzak) ile her yerde
print("kapsama (10 görüntü, sigma = 0.3 px, 20 deneme): sol üst köşe pikselinde bozulma hatası (px)")
rng6b = np.random.default_rng(2)
for ad, der, ofs_k in (("merkez", (1100, 1300), 0.0), ("yayılmış", (450, 650), 1.0)):
    hata5, hata4 = [], []
    for _ in range(20):
        pz = []
        while len(pz) < 10:
            rv, t = rastgele_poz(rng6b, rng6b.uniform(20, 45), NESNE, K_dogru, BOYUT, der)
            if ofs_k == 0.0:
                t = t - np.r_[t[:2] + (cv2.Rodrigues(rv)[0] @ NESNE.mean(axis=0))[:2], 0]   # merkeze çek
            pz.append((rv, t))
        g, _ = gozlem(K_dogru, D_dogru, pz, NESNE, rng6b, 0.3)
        nesn = [NESNE.astype(np.float32)] * 10
        gor = [x.astype(np.float32).reshape(-1, 1, 2) for x in g]
        kose = np.array([[[0.0, 0.0]]])
        dogru_ideal = cv2.undistortPoints(kose, K_dogru, D_dogru, P=K_dogru,
                                          criteria=(cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 100, 1e-12))
        for bay, liste in ((0, hata5), (cv2.CALIB_FIX_K3, hata4)):
            _, Kc, Dc, _, _ = cv2.calibrateCamera(nesn, gor, BOYUT, None, None, flags=bay)
            ide = cv2.undistortPoints(kose, Kc, Dc, P=Kc,
                                      criteria=(cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 100, 1e-12))
            # aynı ideal ışın, doğru K ile piksele: K farkından bağımsız karşılaştırma
            x_ = (ide[0, 0] - Kc[[0, 1], [2, 2]]) / Kc[[0, 1], [0, 1]]
            x_d = (dogru_ideal[0, 0] - K_dogru[[0, 1], [2, 2]]) / K_dogru[[0, 1], [0, 1]]
            liste.append(np.linalg.norm((x_ - x_d) * 815))
    gor_r = np.hypot(*(np.array(g).reshape(-1, 2) - [330, 245]).T).max()
    print(f"  {ad:8s}: köşelerin en uzak yarıçapı {gor_r:5.0f} px (görüntü köşesi 410 px); "
          f"hata 5 katsayı {np.median(hata5):7.2f} px, k3 sabit {np.median(hata4):6.2f} px (medyan)")

fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
sa = np.array(sonuc_aci); sn = np.array(sonuc_n)
ax[0].semilogy(acilar, sa[:, 0], "o-", label="kapalı çözüm"); ax[0].semilogy(acilar, sa[:, 1], "s-", label="LM sonrası")
ax[0].set_xlabel("düzlemin eğim açısı (derece)"); ax[0].set_ylabel("fx bağıl hata (%)")
ax[0].set_title("3 görüntü, σ = 0,5 px"); ax[0].legend()
ax[1].semilogy(sayilar, sn[:, 0], "o-", label="kapalı çözüm"); ax[1].semilogy(sayilar, sn[:, 1], "s-", label="LM sonrası")
ax[1].set_xlabel("görüntü sayısı"); ax[1].set_title("45°, σ = 0,5 px"); ax[1].legend()
fig.tight_layout(); fig.savefig(CIKTI / "0013_poz_cesitliligi.png", dpi=110); plt.close(fig)


# ================================================================== 7
print("\n=== 7. Kalibrasyon hedefleri (sentetik görüntü, bilinen köşe) ===")


def isle(desen, Hs, boyut=BOYUT, ss=8, arka=150):
    """desen piksel koordinatından (merkez kuralı) sahne pikseline Hs ile, 8x süper örnekleme."""
    S8 = np.array([[ss, 0, (ss - 1) / 2], [0, ss, (ss - 1) / 2], [0, 0, 1.0]])
    buyuk = cv2.warpPerspective(desen, S8 @ Hs, (boyut[0] * ss, boyut[1] * ss),
                                flags=cv2.INTER_LINEAR, borderValue=arka)
    return cv2.resize(buyuk, boyut, interpolation=cv2.INTER_AREA)


def gurultu_ekle(img, rng):
    img = cv2.GaussianBlur(img.astype(np.float32), (0, 0), 0.7)
    return np.clip(img + rng.normal(0, 2.0, img.shape), 0, 255).astype(np.uint8)


def eslesme_hatasi(tespit, dogru):
    d = np.linalg.norm(tespit[:, None, :] - dogru[None, :, :], axis=2)
    return d.min(axis=1)


rng7 = np.random.default_rng(3)
KARE, KENAR = 60, 60
desen = np.full((7 * KARE + 2 * KENAR, 10 * KARE + 2 * KENAR), 255, np.uint8)
for j in range(7):
    for i in range(10):
        if (i + j) % 2 == 0:
            desen[KENAR + j * KARE: KENAR + (j + 1) * KARE, KENAR + i * KARE: KENAR + (i + 1) * KARE] = 0
kose_desen = np.array([[KENAR + (i + 1) * KARE - 0.5, KENAR + (j + 1) * KARE - 0.5]
                       for j in range(6) for i in range(9)])
mm = 25.0 / KARE
M = np.array([[mm, 0, -(KENAR + KARE - 0.5) * mm], [0, mm, -(KENAR + KARE - 0.5) * mm], [0, 0, 1]])
on_hata, son_hata = [], []
for k in range(10):
    rv, t = pozlar[k]
    R = cv2.Rodrigues(rv)[0]
    Hs = K_dogru @ np.c_[R[:, 0], R[:, 1], t] @ M
    img = gurultu_ekle(isle(desen, Hs), rng7)
    dogru = cv2.perspectiveTransform(kose_desen.reshape(-1, 1, 2), Hs).reshape(-1, 2)
    ok, c = cv2.findChessboardCorners(img, DESEN)
    if not ok:
        continue
    on_hata.append(eslesme_hatasi(c.reshape(-1, 2), dogru))
    c2 = cv2.cornerSubPix(img, c.copy(), (11, 11), (-1, -1),
                          (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 30, 1e-3))
    son_hata.append(eslesme_hatasi(c2.reshape(-1, 2), dogru))
    if k == 0:
        ornek_img, ornek_c = img, c2
on_hata, son_hata = np.concatenate(on_hata), np.concatenate(son_hata)
print(f"satranç: {len(on_hata) // 54}/10 görüntüde bulundu. Köşe hatası (px): findChessboardCorners "
      f"ortalama {on_hata.mean():.3f}, en büyük {on_hata.max():.3f}; cornerSubPix sonrası ortalama "
      f"{son_hata.mean():.3f}, en büyük {son_hata.max():.3f}")
# yarısı örtülü satranç ve ChArUco
aru = cv2.aruco
sozluk = aru.getPredefinedDictionary(aru.DICT_4X4_50)
pano = aru.CharucoBoard((10, 7), 0.025, 0.018, sozluk)
ch_desen = pano.generateImage((10 * KARE + 2 * KENAR, 7 * KARE + 2 * KENAR), marginSize=KENAR)
ch_dogru_desen = pano.getChessboardCorners()[:, :2] / 0.025 * KARE + KENAR - 0.5
dedektor = aru.CharucoDetector(pano)
rv, t = pozlar[1]
R = cv2.Rodrigues(rv)[0]
Hs = K_dogru @ np.c_[R[:, 0], R[:, 1], t] @ M
for ad, ortu in (("tam", False), ("sağ yarısı örtülü", True)):
    img_s = gurultu_ekle(isle(desen, Hs), rng7)
    img_c = gurultu_ekle(isle(ch_desen, Hs), rng7)
    if ortu:
        img_s[:, 330:] = 150
        img_c[:, 330:] = 150
    ok, _ = cv2.findChessboardCorners(img_s, DESEN)
    cc, ci, _, _ = dedektor.detectBoard(img_c)
    n_c = 0 if ci is None else len(ci)
    if n_c:
        dogru = cv2.perspectiveTransform(ch_dogru_desen[ci.ravel()].reshape(-1, 1, 2), Hs).reshape(-1, 2)
        h = np.linalg.norm(cc.reshape(-1, 2) - dogru, axis=1)
        print(f"{ad:18s}: satranç bulundu = {ok}; ChArUco {n_c}/54 köşe, kimlikle eşleşmiş hata "
              f"ortalama {h.mean():.3f} px, en büyük {h.max():.3f} px")
    else:
        print(f"{ad:18s}: satranç bulundu = {ok}; ChArUco 0 köşe")
# simetrik nokta ızgarası: görünen merkez ile izdüşen merkez farkı
YAR = 18
nokta_desen = np.full((5 * KARE + 2 * KENAR, 7 * KARE + 2 * KENAR), 255, np.uint8)
merkezler = np.array([[KENAR + KARE / 2 + i * KARE - 0.5, KENAR + KARE / 2 + j * KARE - 0.5]
                      for j in range(5) for i in range(7)])
for (x, y) in merkezler:
    cv2.circle(nokta_desen, (int(round(x * 16)), int(round(y * 16))), YAR * 16, 0, -1, cv2.LINE_AA, shift=4)
for ad, aci in (("paralel (0°)", 0.0), ("eğik (45°)", 45.0)):
    R = cv2.Rodrigues(np.array([np.deg2rad(aci), 0, 0]))[0]
    t = np.array([0, 0, 500.0]) - R @ np.array([4 * 25.0, 3 * 25.0, 0])
    Hs = K_dogru @ np.c_[R[:, 0], R[:, 1], t] @ M
    img = gurultu_ekle(isle(nokta_desen, Hs, arka=255), rng7)
    ok, c = cv2.findCirclesGrid(img, (7, 5), flags=cv2.CALIB_CB_SYMMETRIC_GRID)
    dogru = cv2.perspectiveTransform(merkezler.reshape(-1, 1, 2), Hs).reshape(-1, 2)
    if ok:
        h = eslesme_hatasi(c.reshape(-1, 2), dogru)
        print(f"nokta ızgarası {ad}: bulundu, merkez hatası ortalama {h.mean():.3f} px, en büyük {h.max():.3f} px")
    else:
        print(f"nokta ızgarası {ad}: bulunamadı")


# ================================================================== 8
print("\n=== 8. Gerçek görüntü: OpenCV örneği left01..14 ===")
adlar = [f"left{i:02d}.jpg" for i in range(1, 15) if i != 10]
gri_ler, ham_koseler = [], []
for ad in adlar:
    g = cv2.imread(str(veri_yolu(ad)), cv2.IMREAD_GRAYSCALE)
    ok, c = cv2.findChessboardCorners(g, DESEN)
    if not ok:
        print(ad, "köşe bulunamadı")
        continue
    gri_ler.append(g); ham_koseler.append(c)
n_r = len(ham_koseler)
BOYUT_R = gri_ler[0].shape[::-1]
NESNE_R = np.c_[gx.ravel(), gy.ravel(), np.zeros(gx.size)]          # birim kare (kare boyu bilinmiyor)
en_kucuk_kare = min(min(np.linalg.norm(np.diff(c.reshape(6, 9, 2), axis=a), axis=2).min() for a in (0, 1))
                    for c in ham_koseler)
print(f"{n_r} görüntü, {BOYUT_R[0]}x{BOYUT_R[1]}; en küçük kare kenarı görüntüde {en_kucuk_kare:.1f} px")
KRITER_SP = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 30, 1e-3)
for yari in (11, 5):
    kos = [cv2.cornerSubPix(g, c.copy(), (yari, yari), (-1, -1), KRITER_SP) for g, c in zip(gri_ler, ham_koseler)]
    kayma = np.concatenate([np.linalg.norm((a - b).reshape(-1, 2), axis=1) for a, b in zip(kos, ham_koseler)])
    rm, _, _, _, _, _, _, pve = cv2.calibrateCameraExtended([NESNE_R.astype(np.float32)] * n_r, kos, BOYUT_R,
                                                             None, None, flags=cv2.CALIB_FIX_K3)
    print(f"cornerSubPix winSize=({yari},{yari}) (pencere {2 * yari + 1} px): kayma ortalama {kayma.mean():.3f}, "
          f"en büyük {kayma.max():.3f} px; RMS (k3 sabit) {rm:.4f} px; left02 {pve[1, 0]:.3f}, left13 {pve[11, 0]:.3f}")
koseler = [k.reshape(-1, 2).astype(np.float64) for k in kos]       # winSize=(5,5) ile devam
p0_r, K0_r, _ = zincir(NESNE_R, koseler, BOYUT_R)
f_r = lambda p: (proje(p, NESNE_R, n_r) - np.array(koseler)).ravel()
print("kapalı çözüm K =\n", K0_r)
print(f"doğrusal k1, k2 = {p0_r[4]:.4f}, {p0_r[5]:.4f}; başlangıç RMS {rms(f_r(p0_r)):.4f} px")
t0_ = time.perf_counter()
p_r, n_it = lm(f_r, p0_r)
print(f"NumPy LM: {n_it} adım, {time.perf_counter() - t0_:.2f} s, RMS {rms(f_r(p_r)):.6f} px")
nes_r = [NESNE_R.astype(np.float32)] * n_r
gor_r = [k.astype(np.float32).reshape(-1, 1, 2) for k in koseler]
sonuc = {}
for ad, bay in (("5 katsayı", 0), ("k3 sabit", cv2.CALIB_FIX_K3), ("en-boy sabit", cv2.CALIB_FIX_ASPECT_RATIO)):
    out = cv2.calibrateCameraExtended(nes_r, gor_r, BOYUT_R, None, None, flags=bay)
    sonuc[ad] = out
    rmsv, K, D, _, _, sdi, _, pve = out
    print(f"{ad:12s}: RMS {rmsv:.6f} px; fx {K[0, 0]:.3f} ± {sdi[0, 0]:.3f}, fy {K[1, 1]:.3f} ± {sdi[1, 0]:.3f}, "
          f"cx {K[0, 2]:.3f} ± {sdi[2, 0]:.3f}, cy {K[1, 2]:.3f} ± {sdi[3, 0]:.3f}")
    print(f"              D = {D.ravel()}; std = {sdi[4:9, 0]}")
rmsv, K_r, D_r, rv_r, tv_r, _, _, pve = sonuc["5 katsayı"]
print("NumPy LM - OpenCV (5 katsayı):", (p_r[:9] - np.r_[K_r[0, 0], K_r[1, 1], K_r[0, 2], K_r[1, 2], D_r.ravel()]))
# belirsizlik: Cov = s^2 (J^T J)^-1, s^2 = ||r||^2 / (M - P)
J_r, r_r = jacobian(f_r, p_r), f_r(p_r)
s2 = r_r @ r_r / (len(r_r) - len(p_r))
std_r = np.sqrt(s2 * np.diag(np.linalg.inv(J_r.T @ J_r)))
print(f"M = {len(r_r)}, P = {len(p_r)}, sigma_hat = {np.sqrt(s2):.4f} px; NumPy std (fx fy cx cy k1 k2 p1 p2 k3) =",
      std_r[:9])
C_r = np.linalg.inv(J_r.T @ J_r)
print(f"korelasyon: k2-k3 {C_r[5, 8] / np.sqrt(C_r[5, 5] * C_r[8, 8]):.4f}, k1-k2 "
      f"{C_r[4, 5] / np.sqrt(C_r[4, 4] * C_r[5, 5]):.4f}, fx-fy {C_r[0, 1] / np.sqrt(C_r[0, 0] * C_r[1, 1]):.4f}")
print("görünüm başına RMS:", " ".join(f"{a[4:6]}:{e:.3f}" for a, e in zip(adlar, pve.ravel())))
fs = cv2.FileStorage(str(veri_yolu("left_intrinsics.yml")), cv2.FILE_STORAGE_READ)
K_yml = fs.getNode("camera_matrix").mat()
print(f"left_intrinsics.yml: fx = fy = {K_yml[0, 0]:.3f}, RMS {fs.getNode('avg_reprojection_error').real():.4f}, "
      f"kare {fs.getNode('square_size').real():.4f} m, flags {int(fs.getNode('flags').real())}")
# dışarıda bırakma: k3 serbest ve sabit
print("birini dışarıda bırak (12 görüntüyle kalibre et, 13.'yü solvePnP ile yerleştirip RMS ölç):")
for ad, bay in (("5 katsayı", 0), ("k3 sabit", cv2.CALIB_FIX_K3), ("yalnız k1", cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3 | cv2.CALIB_ZERO_TANGENT_DIST)):
    egit, test, k3ler = [], [], []
    for i in range(n_r):
        idx = [j for j in range(n_r) if j != i]
        rm, K, D, _, _ = cv2.calibrateCamera([nes_r[j] for j in idx], [gor_r[j] for j in idx], BOYUT_R, None, None, flags=bay)
        ok, rv, tv = cv2.solvePnP(nes_r[i], gor_r[i], K, D)
        ok, rv, tv = cv2.solvePnP(nes_r[i], gor_r[i], K, D, rv, tv, True, cv2.SOLVEPNP_ITERATIVE)
        pr, _ = cv2.projectPoints(nes_r[i], rv, tv, K, D)
        egit.append(rm); test.append(np.sqrt(np.mean(np.sum((pr - gor_r[i]).reshape(-1, 2)**2, axis=1))))
        k3ler.append(D.ravel()[4])
    print(f"  {ad:10s}: eğitim RMS ort. {np.mean(egit):.4f}, dışarıdaki RMS ort. {np.mean(test):.4f}, "
          f"en kötü {np.max(test):.4f} px; k3 aralığı [{min(k3ler):.3f}, {max(k3ler):.3f}]")
# görüntü sayısı
rng8 = np.random.default_rng(4)
print("rastgele alt kümeler (her boyut 20 kez, k3 sabit): fx ortalama ± std")
for m in (3, 5, 8, 13):
    fxs = []
    for _ in range(20 if m < 13 else 1):
        idx = rng8.choice(n_r, m, replace=False)
        _, K, _, _, _ = cv2.calibrateCamera([nes_r[j] for j in idx], [gor_r[j] for j in idx], BOYUT_R, None, None,
                                            flags=cv2.CALIB_FIX_K3)
        fxs.append(K[0, 0])
    print(f"  {m:2d} görüntü: fx = {np.mean(fxs):.2f} ± {np.std(fxs):.2f}")

# şekil: tespit edilen köşeler ve artık vektörleri
fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
ciz = cv2.cvtColor(gri_ler[0], cv2.COLOR_GRAY2RGB)
cv2.drawChessboardCorners(ciz, DESEN, gor_r[0], True)
ax[0].imshow(ciz); ax[0].set_title(f"{adlar[0]}: 54 köşe (cornerSubPix)"); ax[0].axis("off")
artik = (proje(p_r, NESNE_R, n_r) - np.array(koseler))
tum = np.array(koseler).reshape(-1, 2); a = artik.reshape(-1, 2)
ax[1].quiver(tum[:, 0], tum[:, 1], a[:, 0], a[:, 1], angles="xy", scale_units="xy", scale=1 / 100, width=0.003)
ax[1].set_xlim(0, 640); ax[1].set_ylim(480, 0); ax[1].set_aspect("equal")
ax[1].set_title(f"13 görüntünün artıkları (100 kat büyütülmüş), RMS {rms(artik.ravel()):.3f} px")
fig.tight_layout(); fig.savefig(CIKTI / "0013_gercek_kalibrasyon.png", dpi=110); plt.close(fig)


# ================================================================== 9
print("\n=== 9. Doğrulama ===")


def duzluk(nok):
    """Her satır (9 nokta) ve sütuna (6 nokta) doğru uydur; dik uzaklık RMS."""
    nok = nok.reshape(6, 9, 2)
    e = []
    for grup in list(nok) + list(nok.transpose(1, 0, 2)):
        m = grup - grup.mean(axis=0)
        _, _, Vt = np.linalg.svd(m)
        e.append(m @ Vt[1])
    return np.sqrt(np.mean(np.concatenate(e)**2))


kriter = (cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 50, 1e-10)
ham, duz = [], []
for k in koseler:
    ham.append(duzluk(k))
    duz.append(duzluk(cv2.undistortPoints(k.reshape(-1, 1, 2), K_r, D_r, P=K_r, criteria=kriter).reshape(-1, 2)))
print(f"düz çizgi testi (satır ve sütunlara doğru): ham köşe RMS {np.mean(ham):.3f} px, "
      f"düzeltilmiş {np.mean(duz):.3f} px; en kötü görüntü {np.max(duz):.3f} px")

# bilinen uzunluk: 4 dış köşeden poz, iç köşeleri düzleme geri izdüşür, kare kenarını ölç
dis4 = [0, 8, 45, 53]


def uzunluk_testi(K, D):
    kenar, konum = [], []
    for k in koseler:
        ok, rv, tv = cv2.solvePnP(NESNE_R[dis4].astype(np.float32), k[dis4].astype(np.float32), K, D,
                                  flags=cv2.SOLVEPNP_IPPE)
        R = cv2.Rodrigues(rv)[0]
        xn = cv2.undistortPoints(k.reshape(-1, 1, 2), K, D, criteria=kriter).reshape(-1, 2)
        isin = np.c_[xn, np.ones(len(xn))]                   # kamera ışınları
        # düzlem: n . X = n . t,  n = R e3 ; ışın X = s * isin
        nrm = R[:, 2]
        s = (nrm @ tv.ravel()) / (isin @ nrm)
        Xc = isin * s[:, None]
        Xd = (Xc - tv.ravel()) @ R                            # tahta koordinatı (birim kare)
        konum.append(np.linalg.norm(Xd[:, :2] - NESNE_R[:, :2], axis=1))
        g = Xd[:, :2].reshape(6, 9, 2)
        kenar += list(np.linalg.norm(np.diff(g, axis=1), axis=2).ravel())
        kenar += list(np.linalg.norm(np.diff(g, axis=0), axis=2).ravel())
    return np.array(kenar), np.concatenate(konum)


for ad, (K, D) in (("kalibre K, D", (K_r, D_r)), ("bozulma yok sayılırsa", (K_r, np.zeros(5)))):
    kenar, konum = uzunluk_testi(K, D)
    print(f"bilinen uzunluk ({ad:22s}): kare kenarı {kenar.mean():.4f} ± {kenar.std():.4f} kare "
          f"(25 mm ise {25 * kenar.mean():.2f} ± {25 * kenar.std():.2f} mm); konum hatası RMS "
          f"{np.sqrt(np.mean(konum**2)):.4f} kare")
# odak değişimi: gerçek odak değişti, eski K ile çalışıyoruz (otomatik odak / zoom)
tz0 = None
for olcek in (1.0, 1.005, 1.01, 1.02):
    K2 = K_r.copy(); K2[0, 0] *= olcek; K2[1, 1] *= olcek
    e, tz = [], []
    for i in range(n_r):
        ok, rv, tv = cv2.solvePnP(nes_r[i], gor_r[i], K2, D_r)
        pr, _ = cv2.projectPoints(nes_r[i], rv, tv, K2, D_r)
        e.append(np.sum((pr - gor_r[i]).reshape(-1, 2)**2, axis=1)); tz.append(tv[2, 0])
    tz0 = np.array(tz) if tz0 is None else tz0
    print(f"odak x{olcek:.3f}: poz yeniden kestirilince RMS {np.sqrt(np.mean(np.concatenate(e))):.4f} px; "
          f"kestirilen uzaklık oranı {np.mean(np.array(tz) / tz0):.4f}; poz sabit olsaydı 300 px uzaktaki nokta "
          f"{300 * (olcek - 1):.1f} px kayardı")

# ================================================================== özet
print("\n=== Doğrulama özeti (eşikler) ===")
std_cv = sonuc["5 katsayı"][5][:9, 0]
denetim = [
    ("Zhang kapalı çözüm, gürültüsüz: max |K - K_doğru| / fx", np.abs(Kz - K_dogru).max() / 820, 1e-9),
    ("Elle örnek: max |K_EkB - K|", np.abs(K_from_b(b_dogru) - K0).max(), 1e-9),
    ("Sentetik: |RMS_NumPyLM - RMS_OpenCV| (px)", abs(iz_lm[-1] - rms_cv), 1e-5),
    ("Sentetik: max |fx, fy, cx, cy farkı| NumPy LM - OpenCV (px)",
     np.abs(p_lm[:4] - np.r_[K_cv[0, 0], K_cv[1, 1], K_cv[0, 2], K_cv[1, 2]]).max(), 1e-2),
    ("Gerçek: RMS yeniden projeksiyon (px)", sonuc["5 katsayı"][0], 0.5),
    ("Gerçek: max |K farkı| NumPy LM - OpenCV (px)",
     np.abs(p_r[:4] - np.r_[K_r[0, 0], K_r[1, 1], K_r[0, 2], K_r[1, 2]]).max(), 1e-2),
    ("Gerçek: max bağıl std farkı NumPy - OpenCV", np.max(np.abs(std_r[:9] - std_cv) / std_cv), 1e-2),
]
for ad, deger, esik in denetim:
    print(f"{ad}: {deger:.2e} < {esik:.0e}  {'GEÇTİ' if deger < esik else 'KALDI'}")
print("\nPNG: 0013_lm_yakinsama.png, 0013_poz_cesitliligi.png, 0013_gercek_kalibrasyon.png")
