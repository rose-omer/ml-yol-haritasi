"""Ders 0021 — Klasik optik akış: Lucas-Kanade ve Horn-Schunck.

Bölümler:
  1. Elle örnek: 5 pikselde LK, açıklık, HS tek adım, 1B yinelemeli LK, Farnebäck 1B, EPE ve açısal hata
  2. Sentetik öteleme: NumPy LK (tek adım, yinelemeli, piramitli), HS, cv2 Farnebäck, EPE tablosu
  3. Büyük hareket: kayma boyuna göre EPE (tek seviye / piramit)
  4. Açıklık sorunu: tek yönlü doku; λmin ≈ 0 ve normal akış
  5. Çözülebilirlik: building.jpg ötelemesi; λmin dilimine göre EPE
  6. Seyrek LK ve KLT: NumPy piramitli seyrek LK ile cv2.calcOpticalFlowPyrLK; ileri-geri denetimi
  7. Horn-Schunck: Jacobi yakınsaması, Euler-Lagrange artığı, α² taraması, dokusuz bölgenin dolması
  8. Renk çarkı: iki hareketli sahnede gerçek akış, LK, HS, Farnebäck
  9. Parlaklık değişimi: hareket yokken optik akış (hareket alanı ≠ optik akış)
 10. KLT, TUM fr1_xyz ilk 30 kare (hareketli kamera)
 11. Sabit kamerada hareket tespiti: vtest.avi, Farnebäck büyüklüğü eşiği
Yalnız CPU. Tohum sabit. Akış kuralı: I1(x + u, y + v) = I0(x, y).
"""
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")                      # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np

KOK = Path(__file__).resolve().parent
VERI = KOK.parent / "veri"
CIKTI = KOK / "cikti"
CIKTI.mkdir(exist_ok=True)
np.set_printoptions(precision=4, suppress=True)
cv2.setRNGSeed(0)
cv2.setNumThreads(1)                       # süre ve sonuç her çalıştırmada aynı olsun


def baslik(s):
    print(f"\n=== {s} ===")


def denetim(ad, kosul):
    print(f"  [{'GEÇTİ' if kosul else 'KALDI'}] {ad}")


# ---------------------------------------------------------------- temel araçlar
def bilinear(I, x, y):
    """I'yi (x, y) gerçel konumlarında iki doğrusal ara değerle örnekle; kenar tekrarı."""
    H, W = I.shape
    x = np.clip(x, 0, W - 1)
    y = np.clip(y, 0, H - 1)
    x0 = np.minimum(np.floor(x).astype(int), W - 2)
    y0 = np.minimum(np.floor(y).astype(int), H - 2)
    fx, fy = x - x0, y - y0
    a = I[y0, x0] * (1 - fx) + I[y0, x0 + 1] * fx
    b = I[y0 + 1, x0] * (1 - fx) + I[y0 + 1, x0 + 1] * fx
    return a * (1 - fy) + b * fy


def gradyan(I):
    """Merkezî fark: Ix = (I[x+1] - I[x-1]) / 2; kenarda tek yönlü fark."""
    Ix = np.empty_like(I)
    Iy = np.empty_like(I)
    Ix[:, 1:-1] = (I[:, 2:] - I[:, :-2]) / 2
    Ix[:, 0], Ix[:, -1] = I[:, 1] - I[:, 0], I[:, -1] - I[:, -2]
    Iy[1:-1] = (I[2:] - I[:-2]) / 2
    Iy[0], Iy[-1] = I[1] - I[0], I[-1] - I[-2]
    return Ix, Iy


def kutu_toplam(a, r):
    """(2r+1)x(2r+1) pencere toplamı; integral görüntü (Ders 0005), kenar tekrarı."""
    k = 2 * r + 1
    p = np.pad(a, r, mode="edge")
    c = np.zeros((p.shape[0] + 1, p.shape[1] + 1))
    c[1:, 1:] = p.cumsum(0).cumsum(1)
    return c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]


def piramit(I, n):
    """Gauss piramidi (Ders 0007): 5 dokunuşlu ikiterimli süzgeç [1 4 6 4 1]/16, sonra [::2, ::2]."""
    g = np.array([1, 4, 6, 4, 1]) / 16
    seviyeler = [I]
    for _ in range(n - 1):
        a = np.pad(seviyeler[-1], 2, mode="reflect")
        a = sum(g[i] * a[:, i:i + a.shape[1] - 4] for i in range(5))       # yatay
        a = sum(g[i] * a[i:i + a.shape[0] - 4] for i in range(5))          # dikey
        seviyeler.append(a[::2, ::2])
    return seviyeler


def ozdeger_min(a, b, c):
    """[[a, b], [b, c]] simetrik matrisin küçük özdeğeri (Ders 0006, Bölüm 8)."""
    return (a + c) / 2 - np.sqrt(((a - c) / 2) ** 2 + b ** 2)


def epe(u, v, ug, vg, m):
    """Uç nokta hatası: |(u, v) - (ug, vg)|, maske m içinde ortalama."""
    return float(np.sqrt((u - ug) ** 2 + (v - vg) ** 2)[m].mean())


def acisal(u, v, ug, vg, m):
    """Açısal hata (derece): (u, v, 1) ile (ug, vg, 1) arasındaki açı, maske içinde ortalama."""
    c = (u * ug + v * vg + 1) / np.sqrt((u * u + v * v + 1) * (ug * ug + vg * vg + 1))
    return float(np.degrees(np.arccos(np.clip(c, -1, 1)))[m].mean())


# ---------------------------------------------------------------- Lucas-Kanade (yoğun)
def lk_yogun(I0, I1, r=7, n_seviye=4, n_yineleme=10, tau=0.5, naif=False):
    """Her piksel için piramitli, yinelemeli LK. Gradyan şablondan (I0) alınır: SZ (8.43).
    tau: λmin / N eşiği (N = pencere piksel sayısı); altında güncelleme yapılmaz.
    naif=True: komşu pikselin kendi akışıyla bükülmüş artığı doğrudan toplanır (yanlış; ders Matematik 6. bölüm)."""
    P0, P1 = piramit(I0, n_seviye), piramit(I1, n_seviye)
    N = (2 * r + 1) ** 2
    u = v = None
    for s in range(n_seviye - 1, -1, -1):                 # kabadan inceye
        A, B = P0[s], P1[s]
        H, W = A.shape
        Y, X = np.mgrid[0:H, 0:W].astype(float)
        if u is None:
            u, v = np.zeros((H, W)), np.zeros((H, W))
        else:                                             # u_s(x) = 2 u_{s+1}(x / 2)
            u, v = 2 * bilinear(u, X / 2, Y / 2), 2 * bilinear(v, X / 2, Y / 2)
        Ix, Iy = gradyan(A)
        xx, xy, yy = Ix * Ix, Ix * Iy, Iy * Iy
        a, b, c = kutu_toplam(xx, r), kutu_toplam(xy, r), kutu_toplam(yy, r)   # yapı tensörü M (SZ 8.42)
        gecerli = ozdeger_min(a, b, c) / N > tau
        det = np.where(gecerli, a * c - b * b, 1.0)
        for _ in range(n_yineleme):
            xw, yw = X + u, Y + v
            icte = (xw >= 0) & (xw <= W - 1) & (yw >= 0) & (yw <= H - 1)
            e = np.where(icte, bilinear(B, xw, yw) - A, 0.0)   # e_j = I1(x_j + u_j) - I0(x_j): SZ (8.37)
            if naif:                                      # u_i + M_i^-1 (-Σ_j J_j e_j)
                rx = a * u + b * v - kutu_toplam(Ix * e, r)
                ry = b * u + c * v - kutu_toplam(Iy * e, r)
            else:                                         # e_j(u_i) ≈ e_j(u_j) + J_j·(u_i - u_j)
                rx = kutu_toplam(xx * u + xy * v - Ix * e, r)
                ry = kutu_toplam(xy * u + yy * v - Iy * e, r)
            u = np.where(gecerli, (c * rx - b * ry) / det, u)   # u_i ← M_i^-1 r_i, 2x2 kapalı biçim
            v = np.where(gecerli, (a * ry - b * rx) / det, v)
    return u, v, gecerli


# ---------------------------------------------------------------- Lucas-Kanade (seyrek, Bouguet düzeni)
def lk_seyrek(I0, I1, p, r=7, n_seviye=4, n_yineleme=30, eps=0.01):
    """p: (N, 2) nokta (x, y). Her seviyede g tahmini, d artımı; g_{s-1} = 2 (g_s + d_s)."""
    P0, P1 = piramit(I0, n_seviye), piramit(I1, n_seviye)
    oy, ox = np.mgrid[-r:r + 1, -r:r + 1]
    ox, oy = ox.ravel()[None, :].astype(float), oy.ravel()[None, :].astype(float)
    g = np.zeros_like(p, dtype=float)
    for s in range(n_seviye - 1, -1, -1):
        A, B = P0[s], P1[s]
        Gx, Gy = gradyan(A)
        q = p / 2 ** s                                    # noktanın bu seviyedeki konumu
        X, Y = q[:, :1] + ox, q[:, 1:] + oy               # (N, (2r+1)^2) pencere koordinatı
        T = bilinear(A, X, Y)                             # şablon yaması
        jx, jy = bilinear(Gx, X, Y), bilinear(Gy, X, Y)
        a, b, c = (jx * jx).sum(1), (jx * jy).sum(1), (jy * jy).sum(1)
        det = a * c - b * b
        lmin = ozdeger_min(a, b, c) / X.shape[1]
        d = np.zeros_like(g)
        aktif = det > 1e-9
        for _ in range(n_yineleme):
            e = bilinear(B, X + (g + d)[:, :1], Y + (g + d)[:, 1:]) - T
            bx, by = -(jx * e).sum(1), -(jy * e).sum(1)
            dd = np.stack([(c * bx - b * by), (a * by - b * bx)], 1) / np.where(det > 1e-9, det, 1)[:, None]
            dd[~aktif] = 0
            d += dd
            aktif &= np.hypot(dd[:, 0], dd[:, 1]) >= eps  # durma ölçütü |Δd| < eps (SZ §8.1.3)
            if not aktif.any():
                break
        g = 2 * (g + d) if s > 0 else g + d
    return g, lmin


# ---------------------------------------------------------------- Horn-Schunck
LAP = np.array([[1 / 12, 1 / 6, 1 / 12], [1 / 6, 0, 1 / 6], [1 / 12, 1 / 6, 1 / 12]])   # HS §8, Şekil 3


def hs_turev(E0, E1):
    """HS §7: Ex, Ey, Et, 2x2x2 küpün dört paralel kenarındaki farkların ortalaması.
    Sonuç küp merkezindedir ((H-1)x(W-1)); son satır ve sütun tekrar edilerek HxW yapılır."""
    def kup(E, di, dj):
        return E[di:E.shape[0] - 1 + di, dj:E.shape[1] - 1 + dj]
    Ex = 0.25 * sum(kup(E, i, 1) - kup(E, i, 0) for E in (E0, E1) for i in (0, 1))
    Ey = 0.25 * sum(kup(E, 1, j) - kup(E, 0, j) for E in (E0, E1) for j in (0, 1))
    Et = 0.25 * sum(kup(E1, i, j) - kup(E0, i, j) for i in (0, 1) for j in (0, 1))
    tam = lambda a: np.pad(a, ((0, 1), (0, 1)), mode="edge")
    return tam(Ex), tam(Ey), tam(Et)


def ortalama(u):
    """HS §8: ū = komşuların ağırlıklı ortalaması (yanlar 1/6, köşeler 1/12); kenarda tekrar (∂u/∂n = 0)."""
    p = np.pad(u, 1, mode="edge")
    H, W = u.shape
    return sum(LAP[i, j] * p[i:i + H, j:j + W] for i in range(3) for j in range(3))


def hs_jacobi(Ex, Ey, Et, alfa2, n_yineleme, u0=None, v0=None, kayit=None):
    """HS §12: u^{n+1} = ū^n - Ex (Ex ū^n + Ey v̄^n + Et) / (α² + Ex² + Ey²).
    u0, v0: doğrusallaştırma noktası (piramitte önceki akış); Et yerine Et - Ex u0 - Ey v0 konur."""
    u = np.zeros_like(Ex) if u0 is None else u0.copy()
    v = np.zeros_like(Ex) if v0 is None else v0.copy()
    Et_ = Et if u0 is None else Et - Ex * u0 - Ey * v0
    payda = alfa2 + Ex ** 2 + Ey ** 2
    for k in range(1, n_yineleme + 1):
        ub, vb = ortalama(u), ortalama(v)
        r = (Ex * ub + Ey * vb + Et_) / payda
        u, v = ub - Ex * r, vb - Ey * r
        if kayit is not None and k in kayit:
            ub, vb = ortalama(u), ortalama(v)               # HS §9 doğrusal sisteminin artığı
            Ru = (alfa2 + Ex ** 2) * u + Ex * Ey * v - (alfa2 * ub - Ex * Et_)
            Rv = Ex * Ey * u + (alfa2 + Ey ** 2) * v - (alfa2 * vb - Ey * Et_)
            kayit[k] = float(np.sqrt(Ru ** 2 + Rv ** 2).mean())
    return u, v


def hs_piramit(I0, I1, alfa2, n_seviye=4, n_yineleme=300):
    """Kabadan inceye HS: her seviyede I1 önceki akışla bükülür, toplam akış düzgünleştirilir."""
    P0, P1 = piramit(I0, n_seviye), piramit(I1, n_seviye)
    u = v = None
    for s in range(n_seviye - 1, -1, -1):
        A, B = P0[s], P1[s]
        H, W = A.shape
        Y, X = np.mgrid[0:H, 0:W].astype(float)
        if u is None:
            u, v = np.zeros((H, W)), np.zeros((H, W))
        else:
            u, v = 2 * bilinear(u, X / 2, Y / 2), 2 * bilinear(v, X / 2, Y / 2)
        Bw = bilinear(B, X + u, Y + v)                     # I1(x + u0)
        Ex, Ey, Et = hs_turev(A, Bw)
        u, v = hs_jacobi(Ex, Ey, Et, alfa2, n_yineleme, u, v)
    return u, v


# ---------------------------------------------------------------- sentetik görüntü
def doku(H, W, sigma, tohum):
    """Periyodik, bant sınırlı doku: beyaz gürültü Fourier alanında Gauss ile süzülür."""
    rng = np.random.default_rng(tohum)
    F = np.fft.fft2(rng.standard_normal((H, W)))
    fy, fx = np.fft.fftfreq(H)[:, None], np.fft.fftfreq(W)[None, :]
    T = np.real(np.fft.ifft2(F * np.exp(-2 * np.pi ** 2 * sigma ** 2 * (fx ** 2 + fy ** 2))))
    return 128 + 40 * (T - T.mean()) / T.std()


def fourier_kaydir(T, u, v):
    """Tam alt piksel öteleme: sonuç(x) = T(x - u, y - v). Periyodik bant sınırlı dokuda kesindir."""
    H, W = T.shape
    fy, fx = np.fft.fftfreq(H)[:, None], np.fft.fftfreq(W)[None, :]
    return np.real(np.fft.ifft2(np.fft.fft2(T) * np.exp(-2j * np.pi * (fx * u + fy * v))))


def u8(I):
    """Gerçek kamerada olduğu gibi 8 bite nicemle (±0,5 DN hata), sonra float."""
    return np.clip(np.round(I), 0, 255).astype(np.uint8)


def iki_hareket(H=240, W=320, ub=(3.2, 1.1), uf=(-4.1, 2.6)):
    """Arka plan ub ile, disk biçimli ön plan uf ile kayar. Arka planda dokusuz kare var."""
    Y, X = np.mgrid[0:H, 0:W].astype(float)
    w = np.ones((H, W))
    w[40:90, 30:80] = 0                                    # dokusuz kare (50x50)
    w = cv2.GaussianBlur(w, (0, 0), 3)                     # kenarı yumuşat: Fourier kaymada halka olmasın
    Tb = 128 + (doku(H, W, 2.0, 1) - 128) * w
    Tf = doku(H, W, 1.5, 2)
    cx, cy, R = 200.0, 130.0, 50.0
    disk = lambda dx, dy: np.clip(R - np.hypot(X - cx - dx, Y - cy - dy) + 0.5, 0, 1)
    m0, m1 = disk(0, 0), disk(*uf)
    I0 = Tb * (1 - m0) + Tf * m0
    I1 = fourier_kaydir(Tb, *ub) * (1 - m1) + fourier_kaydir(Tf, *uf) * m1
    on = m0 > 0.5
    ug, vg = np.where(on, uf[0], ub[0]), np.where(on, uf[1], ub[1])
    ortulu = (~on) & (disk(*uf)[np.clip(np.round(Y + ub[1]).astype(int), 0, H - 1),
                                np.clip(np.round(X + ub[0]).astype(int), 0, W - 1)] > 0.5)
    sinir = np.abs(np.hypot(X - cx, Y - cy) - R) <= 6
    duz = np.zeros((H, W), bool)
    duz[48:82, 38:72] = True                               # dokusuz karenin içi (kenardan 8 px içeride)
    kenar = np.zeros((H, W), bool)
    kenar[16:-16, 16:-16] = True                           # görüntü kenarından 16 px payı değerlendirme dışı
    bolge = {"ic": kenar & ~sinir & ~duz & ~ortulu, "sinir": kenar & sinir & ~ortulu,
             "duz": duz, "ortulu": kenar & ortulu}
    return u8(I0), u8(I1), ug, vg, bolge


def akis_renk(u, v, umax):
    """Renk çarkı: ton = yön (atan2), doygunluk = |akış| / umax, parlaklık 255."""
    aci = (np.degrees(np.arctan2(v, u)) % 360) / 2           # OpenCV tonu 0-180
    doy = np.clip(np.hypot(u, v) / umax, 0, 1) * 255
    hsv = np.stack([aci, doy, np.full_like(aci, 255)], -1).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


def farneback(I0, I1):
    f = cv2.calcOpticalFlowFarneback(I0, I1, None, pyr_scale=0.5, levels=4, winsize=15,
                                     iterations=3, poly_n=5, poly_sigma=1.1, flags=0)
    return f[..., 0].astype(float), f[..., 1].astype(float)


# ================================================================ 1. Elle örnek
baslik("1. Elle örnek")
G = np.array([[1, 0], [0, 1], [1, 1], [2, -1], [1, 2]], float)        # (Ix, Iy) beş piksel
u_g = np.array([1.0, -0.5])
It = -(G @ u_g) + 0.0                                                      # parlaklık sabitliği tam sağlansın
print("1a. It =", It)
M = G.T @ G
b = -G.T @ It
print("    M =", M.ravel(), " b =", b, " det =", np.linalg.det(M).round(4))
print("    (u, v) = M^-1 b =", np.linalg.solve(M, b), " özdeğerler =", np.linalg.eigvalsh(M))
Ga = np.array([[1, 1], [2, 2], [-1, -1]], float)
Ita = np.array([-1.0, -2.0, 1.0])
Ma = Ga.T @ Ga
print("1b. açıklık: M =", Ma.ravel(), " det =", np.linalg.det(Ma).round(4), " özdeğerler =", np.linalg.eigvalsh(Ma))
print("    sözde ters (en küçük normlu) çözüm =", np.linalg.pinv(Ma) @ (-Ga.T @ Ita))
Ex_, Ey_, Et_, ub_, vb_ = 2.0, 1.0, -3.0, 0.5, 0.0
for a2 in (1.0, 0.0):
    r = (Ex_ * ub_ + Ey_ * vb_ + Et_) / (a2 + Ex_ ** 2 + Ey_ ** 2)
    u1, v1 = ub_ - Ex_ * r, vb_ - Ey_ * r
    print(f"1c. HS tek adım α²={a2:.0f}: r={r:.4f} u={u1:.4f} v={v1:.4f} kısıt artığı={Ex_*u1+Ey_*v1+Et_:.4f}")
f0 = lambda x: x ** 2
f1 = lambda x: (x - 1.0) ** 2                                          # gerçek kayma 1
x0, uk = 2.0, 0.0
for k in range(1, 5):
    e = f1(x0 + uk) - f0(x0)
    uk = uk - e / (2 * x0)                                             # Δu = -e / I0'(x0): SZ (8.43)
    print(f"1d. 1B LK yineleme {k}: e={e:.6f} u={uk:.6f}")
xs = np.arange(-3, 4, dtype=float)
p1 = np.polyfit(xs, 2 * xs ** 2 + 3 * xs + 1, 2)
p2 = np.polyfit(xs, 2 * (xs - 1.5) ** 2 + 3 * (xs - 1.5) + 1, 2)
print("1e. Farnebäck 1B: f1 katsayı", p1.round(4), " f2 katsayı", p2.round(4),
      " d = -(b2-b1)/(2a) =", round(-(p2[1] - p1[1]) / (2 * p1[0]), 4))
m1 = np.ones((1, 1), bool)
print(f"1f. EPE={epe(np.array([[1.1]]), np.array([[-0.4]]), np.array([[1.0]]), np.array([[-0.5]]), m1):.4f}"
      f"  açısal={acisal(np.array([[1.1]]), np.array([[-0.4]]), np.array([[1.0]]), np.array([[-0.5]]), m1):.4f}°")

# ================================================================ 2. Sentetik öteleme
baslik("2. Sentetik öteleme: EPE (piksel) / açısal hata (derece), kenardan 16 px içeride")
H, W = 240, 320
T0 = doku(H, W, 2.0, 0)
ic = np.zeros((H, W), bool)
ic[16:-16, 16:-16] = True
kaymalar = [(0.4, -0.3), (2.6, 1.7), (7.3, -4.6)]
yontemler = {
    "LK 1 seviye, 1 adım": lambda A, B: lk_yogun(A, B, 7, 1, 1)[:2],
    "LK 1 seviye, 10 adım": lambda A, B: lk_yogun(A, B, 7, 1, 10)[:2],
    "LK 4 seviye, 10 adım": lambda A, B: lk_yogun(A, B, 7, 4, 10)[:2],
    "LK 1 seviye, 10 adım, naif": lambda A, B: lk_yogun(A, B, 7, 1, 10, naif=True)[:2],
    "HS 1 seviye (α²=100)": lambda A, B: hs_jacobi(*hs_turev(A, B), 100.0, 500),
    "HS 4 seviye (α²=100)": lambda A, B: hs_piramit(A, B, 100.0),
    "cv2 Farnebäck": lambda A, B: farneback(A.astype(np.uint8), B.astype(np.uint8)),
}
sonuc2 = {}
print(f"  {'yöntem':24s}" + "".join(f"{f'({a}, {b})':>18s}" for a, b in kaymalar))
for ad, fn in yontemler.items():
    satir = []
    for (a, b) in kaymalar:
        A, B = u8(T0).astype(float), u8(fourier_kaydir(T0, a, b)).astype(float)
        t0 = time.perf_counter()
        u, v = fn(A, B)
        sonuc2[(ad, a)] = (epe(u, v, a, b, ic), time.perf_counter() - t0)
        satir.append(f"{epe(u, v, a, b, ic):8.4f} /{acisal(u, v, a, b, ic):7.3f}")
    print(f"  {ad:24s}" + "".join(f"{s:>18s}" for s in satir))
denetim("LK 4 seviye: üç kaymada EPE < 0.05", all(sonuc2[("LK 4 seviye, 10 adım", a)][0] < 0.05 for a, _ in kaymalar))
denetim("HS 4 seviye: üç kaymada EPE < 0.15", all(sonuc2[("HS 4 seviye (α²=100)", a)][0] < 0.15 for a, _ in kaymalar))
denetim("Farnebäck: üç kaymada EPE < 0.1", all(sonuc2[("cv2 Farnebäck", a)][0] < 0.1 for a, _ in kaymalar))
denetim("tek seviye LK (10 adım): (7.3, -4.6) kaymasında EPE > 1", sonuc2[("LK 1 seviye, 10 adım", 7.3)][0] > 1)
denetim("naif yoğun LK: (0.4, -0.3) kaymasında 1 adımdan kötü",
        sonuc2[("LK 1 seviye, 10 adım, naif", 0.4)][0] > sonuc2[("LK 1 seviye, 1 adım", 0.4)][0])
print(f"  süre (s), (2.6, 1.7): " + ", ".join(f"{ad}: {sonuc2[(ad, 2.6)][1]:.2f}" for ad in yontemler))
Yg, Xg = np.mgrid[0:H, 0:W].astype(float)
Tk = fourier_kaydir(T0, 2.6, 1.7)
print(f"  iki doğrusal ara değer hatası: |I1(x + u) - I0(x)| ortalaması "
      f"{np.abs(bilinear(Tk, Xg + 2.6, Yg + 1.7) - T0)[ic].mean():.3f} DN (gerçek u ile, nicemleme yok)")

# ================================================================ 3. Büyük hareket
baslik("3. Kayma boyuna göre EPE (yön 30°)")
boylar = [0.25, 0.5, 1, 2, 3, 4, 6, 8, 12, 16]
egriler = {"1 seviye, 1 adım": (1, 1), "1 seviye, 10 adım": (1, 10), "4 seviye, 10 adım": (4, 10)}
egri_deger = {k: [] for k in egriler}
for s in boylar:
    a, b = s * np.cos(np.radians(30)), s * np.sin(np.radians(30))
    A, B = u8(T0).astype(float), u8(fourier_kaydir(T0, a, b)).astype(float)
    for k, (ns, ny) in egriler.items():
        u, v, _ = lk_yogun(A, B, 7, ns, ny)
        egri_deger[k].append(epe(u, v, a, b, ic))
print("  boy      " + "".join(f"{s:>8}" for s in boylar))
for k in egriler:
    print(f"  {k:18s}" + "".join(f"{e:8.3f}" for e in egri_deger[k]))
denetim("1 seviye 10 adım: kayma 1 px'te EPE < 0.05", egri_deger["1 seviye, 10 adım"][2] < 0.05)
denetim("4 seviye: kayma 16 px'e kadar EPE < 0.05", max(egri_deger["4 seviye, 10 adım"]) < 0.05)
fig, ax = plt.subplots(figsize=(6.4, 3.6))
for k in egriler:
    ax.semilogy(boylar, egri_deger[k], "o-", label=k)
ax.axhline(0.05, color="gray", ls="--", lw=0.8)
ax.set_xlabel("gerçek kayma boyu (piksel)")
ax.set_ylabel("ortalama EPE (piksel)")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(CIKTI / "0021_buyuk_hareket.png", dpi=110)
plt.close(fig)

# ================================================================ 4. Açıklık
baslik("4. Açıklık sorunu: tek yönlü doku")
Y, X = np.mgrid[0:H, 0:W].astype(float)
n_ = np.array([np.cos(np.radians(30)), np.sin(np.radians(30))])       # gradyan yönü
cizgi = lambda dx, dy: 128 + 60 * np.sin(2 * np.pi * ((X - dx) * n_[0] + (Y - dy) * n_[1]) / 24)
gu = np.array([0.6, -0.5])                                            # gerçek kayma
A, B = cizgi(0, 0), cizgi(*gu)
Ix, Iy = gradyan(A)
sl = (slice(113, 128), slice(153, 168))                               # 15x15 pencere
Mw = np.array([[(Ix * Ix)[sl].sum(), (Ix * Iy)[sl].sum()], [(Ix * Iy)[sl].sum(), (Iy * Iy)[sl].sum()]])
bw = -np.array([(Ix * (B - A))[sl].sum(), (Iy * (B - A))[sl].sum()])
oz = np.linalg.eigvalsh(Mw)
print(f"  özdeğerler: {oz.round(3)}  oran λmin/λmax = {oz[0] / oz[1]:.2e}")
print(f"  gerçek akış {gu}, normal bileşen (u·n) n = {(gu @ n_) * n_}")
print(f"  sözde ters çözüm = {np.linalg.pinv(Mw, rcond=1e-6) @ bw}")
uA, vA, gA = lk_yogun(A, B, 7, 1, 1)
print(f"  lk_yogun geçerli piksel oranı (λmin/N > 0.5): {gA[ic].mean():.4f}")
denetim("λmin/λmax < 1e-3", oz[0] / oz[1] < 1e-3)

# ================================================================ 5. Çözülebilirlik
baslik("5. Çözülebilirlik: building.jpg, kayma (1.3, 0.7), gürültü σn = 2 DN; λmin dilimlerine göre hata")
yol = VERI / "opencv" / "building.jpg"
if not yol.exists():
    raise SystemExit(f"{yol} yok. İndir: https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/building.jpg")
Bg = cv2.imread(str(yol), cv2.IMREAD_GRAYSCALE).astype(float)
Bg = cv2.resize(Bg, (Bg.shape[1] // 2, Bg.shape[0] // 2), interpolation=cv2.INTER_AREA)
Hb, Wb = Bg.shape
Bk = cv2.warpAffine(Bg, np.float64([[1, 0, 1.3], [0, 1, 0.7]]), (Wb, Hb), flags=cv2.INTER_CUBIC,
                    borderMode=cv2.BORDER_REFLECT)                    # Bk(x) = Bg(x - (1.3, 0.7))
rng = np.random.default_rng(0)
sn = 2.0
A = u8(Bg + sn * rng.standard_normal(Bg.shape)).astype(float)
B = u8(Bk + sn * rng.standard_normal(Bg.shape)).astype(float)
u, v, _ = lk_yogun(A, B, 7, 1, 10, tau=1e-3)                         # tek seviye; eşik çok düşük
Ix, Iy = gradyan(A)
a, b, c = kutu_toplam(Ix * Ix, 7), kutu_toplam(Ix * Iy, 7), kutu_toplam(Iy * Iy, 7)
lm = ozdeger_min(a, b, c) / 225
iz_Minv = (a + c) / np.maximum(a * c - b * b, 1e-9)                  # tr(M^-1)
tahmin = np.sqrt(2 * sn ** 2 * iz_Minv)                              # SZ (8.44): Σ = σ² M^-1; iki karede gürültü → 2σ²
mb = np.zeros_like(A, bool)
mb[20:-20, 20:-20] = True
hata = np.hypot(u - 1.3, v - 0.7)
q = np.quantile(lm[mb], [0, 0.1, 0.3, 0.5, 0.7, 0.9, 1])
print(f"  {Wb}x{Hb}; λmin/N dilim sınırları: {q.round(2)}")
print(f"  {'dilim':>8s}{'ortanca EPE':>13s}{'%90 EPE':>10s}{'RMS hata':>10s}{'(8.44) tahmini':>16s}")
dilimler = []
for i in range(6):
    m_ = mb & (lm >= q[i]) & (lm <= q[i + 1])
    rms = np.sqrt((hata[m_] ** 2).mean())
    dilimler.append((np.median(hata[m_]), np.quantile(hata[m_], .9)))
    print(f"  {['%0-10', '%10-30', '%30-50', '%50-70', '%70-90', '%90-100'][i]:>8s}{dilimler[-1][0]:13.4f}"
          f"{dilimler[-1][1]:10.4f}{rms:10.4f}{np.median(tahmin[m_]):16.4f}")
u0_, v0_, _ = lk_yogun(u8(Bg).astype(float), u8(Bk).astype(float), 7, 1, 10, tau=1e-3)
h0 = np.hypot(u0_ - 1.3, v0_ - 0.7)
ust = mb & (lm >= q[5])
print(f"  gürültüsüz taban (aynı pikseller, %90-100): RMS {np.sqrt((h0[ust] ** 2).mean()):.4f}")
denetim("%90 EPE: en yüksek dilim en düşüğün 1/3'ünden küçük", dilimler[-1][1] < dilimler[0][1] / 3)

# ================================================================ 6. Seyrek LK, KLT ve ileri-geri
baslik("6. Seyrek LK: NumPy ve cv2.calcOpticalFlowPyrLK; ileri-geri denetimi (iki hareketli sahne)")
I0, I1, ug, vg, bolge = iki_hareket()
kenar_maske = np.zeros_like(I0)
kenar_maske[16:-16, 16:-16] = 255                          # pencere görüntü dışına taşmasın
p0 = cv2.goodFeaturesToTrack(I0, maxCorners=400, qualityLevel=0.01, minDistance=7, blockSize=7, mask=kenar_maske)
print(f"  Shi-Tomasi noktası: {len(p0)}")
kr = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01)
p1, st, err = cv2.calcOpticalFlowPyrLK(I0, I1, p0, None, winSize=(15, 15), maxLevel=3, criteria=kr)
p0r, st2, _ = cv2.calcOpticalFlowPyrLK(I1, I0, p1, None, winSize=(15, 15), maxLevel=3, criteria=kr)
P = p0.reshape(-1, 2).astype(float)
akis_cv = p1.reshape(-1, 2) - P
fb = np.hypot(*(p0r.reshape(-1, 2) - P).T)
akis_np, lmin_np = lk_seyrek(I0.astype(float), I1.astype(float), P, 7, 4, 30, 0.01)
ix, iy = np.round(P[:, 0]).astype(int), np.round(P[:, 1]).astype(int)
gercek = np.stack([ug[iy, ix], vg[iy, ix]], 1)
e_cv = np.hypot(*(akis_cv - gercek).T)
e_np = np.hypot(*(akis_np - gercek).T)
ok = st.ravel() == 1
fark = np.hypot(*(akis_np - akis_cv).T)[ok]
print(f"  durum=1 olan: {ok.sum()} / {len(ok)}")
print(f"  NumPy - cv2 farkı: ortanca {np.median(fark):.4f}, %90'lık {np.quantile(fark, .9):.4f} piksel")
print(f"  ortanca hata: cv2 {np.median(e_cv[ok]):.4f}, NumPy {np.median(e_np[ok]):.4f}")
kotu = e_cv > 1.0
red = (fb > 1.0) | ~ok | (st2.ravel() == 0)
print(f"  gerçek hatası > 1 px olan nokta: {kotu.sum()}; ileri-geri > 1 px ile reddedilen: {red.sum()}")
print(f"  reddedilenlerin kötü olma oranı (kesinlik): {(kotu & red).sum() / max(red.sum(), 1):.3f}; "
      f"kötülerin yakalanma oranı (duyarlık): {(kotu & red).sum() / max(kotu.sum(), 1):.3f}")
print(f"  kabul edilen noktalarda ortanca hata {np.median(e_cv[~red]):.4f}, en büyük {e_cv[~red].max():.4f}")
denetim("NumPy ile cv2 ortanca farkı < 0.05 px", np.median(fark) < 0.05)
denetim("ileri-geri denetimi kötülerin > %80'ini yakalar", (kotu & red).sum() / max(kotu.sum(), 1) > 0.8)

# ================================================================ 7. Horn-Schunck
baslik("7. Horn-Schunck: Jacobi yakınsaması (tek seviye, kayma (0.4, -0.3))")
A, B = u8(T0).astype(float), u8(fourier_kaydir(T0, 0.4, -0.3)).astype(float)
Ex, Ey, Et = hs_turev(A, B)
print(f"  |∇I|² ortancası: {np.median(Ex ** 2 + Ey ** 2):.2f}")
kayit = dict.fromkeys([1, 10, 100, 1000, 5000])
u, v = hs_jacobi(Ex, Ey, Et, 100.0, 5000, kayit=kayit)
for k, r in kayit.items():
    print(f"  yineleme {k:5d}: ortalama |artık| = {r:.3e}")
denetim("artık 5000. yinelemede 1. yinelemenin 1e-3'ünden küçük", kayit[5000] < 1e-3 * kayit[1])

print("\n  α² taraması: iki hareketli sahne, HS 4 seviye, 300 yineleme/seviye (EPE)")
alfalar = [1, 10, 100, 1000, 10000]
tablo = {k: [] for k in ("ic", "sinir", "duz")}
print(f"  {'α²':>8s}{'iç':>9s}{'sınır':>9s}{'dokusuz':>9s}")
hs_akis = {}
for a2 in alfalar:
    u, v = hs_piramit(I0.astype(float), I1.astype(float), float(a2))
    hs_akis[a2] = (u, v)
    d = {k: epe(u, v, ug, vg, bolge[k]) for k in tablo}
    for k in tablo:
        tablo[k].append(d[k])
    print(f"  {a2:8d}{d['ic']:9.4f}{d['sinir']:9.4f}{d['duz']:9.4f}")
uL, vL, gL = lk_yogun(I0.astype(float), I1.astype(float), 7, 4, 10)
print(f"  LK 4 seviye: iç {epe(uL, vL, ug, vg, bolge['ic']):.4f}, sınır {epe(uL, vL, ug, vg, bolge['sinir']):.4f}, "
      f"dokusuz bölgede geçerli piksel oranı {gL[bolge['duz']].mean():.3f}")
en_iyi = alfalar[int(np.argmin(tablo["ic"]))]
denetim("dokusuz bölgede HS (α²=1000) EPE < 0.5", tablo["duz"][3] < 0.5)
denetim("α² = 10000 sınırda α² = 100'den kötü", tablo["sinir"][4] > tablo["sinir"][2])
fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.4))
ax[0].loglog(list(kayit), list(kayit.values()), "o-")
ax[0].set_xlabel("Jacobi yinelemesi")
ax[0].set_ylabel("ortalama |artık|")
ax[0].set_title("HS §9 sisteminin artığı")
ax[0].grid(alpha=0.3)
for k, et in (("ic", "iç"), ("sinir", "sınır"), ("duz", "dokusuz")):
    ax[1].semilogx(alfalar, tablo[k], "o-", label=et)
ax[1].set_xlabel("α²")
ax[1].set_ylabel("ortalama EPE (piksel)")
ax[1].set_title("düzgünlük ağırlığının etkisi")
ax[1].legend()
ax[1].grid(alpha=0.3)
fig.tight_layout()
fig.savefig(CIKTI / "0021_hs_alfa.png", dpi=110)
plt.close(fig)

# ================================================================ 8. Renk çarkı
baslik("8. Renk çarkı ve yöntem karşılaştırması (iki hareketli sahne)")
uF, vF = farneback(I0, I1)
uH, vH = hs_akis[100]
umax = 6.0
for ad, (u, v) in {"LK 4 seviye": (uL, vL), "HS 4 seviye α²=100": (uH, vH), "cv2 Farnebäck": (uF, vF)}.items():
    print(f"  {ad:20s} EPE iç {epe(u, v, ug, vg, bolge['ic']):.4f}  sınır {epe(u, v, ug, vg, bolge['sinir']):.4f}  "
          f"dokusuz {epe(u, v, ug, vg, bolge['duz']):.4f}  örtülü {epe(u, v, ug, vg, bolge['ortulu']):.4f}  "
          f"açısal iç {acisal(u, v, ug, vg, bolge['ic']):.3f}°")
yy, xx = np.mgrid[-60:61, -60:61].astype(float)
carki = akis_renk(xx / 60 * umax, yy / 60 * umax, umax)
carki[np.hypot(xx, yy) > 60] = 255
fig, ax = plt.subplots(2, 3, figsize=(10.5, 5.6))
paneller = [("I0", None), ("gerçek akış", (ug, vg)), ("LK 4 seviye", (uL, vL)),
            ("HS 4 seviye, α²=100", (uH, vH)), ("cv2 Farnebäck", (uF, vF)), ("renk çarkı (|u| ≤ 6)", None)]
for a_, (ad, uv) in zip(ax.ravel(), paneller):
    if ad == "I0":
        a_.imshow(I0, cmap="gray")
    elif uv is None:
        a_.imshow(carki)
    else:
        a_.imshow(akis_renk(uv[0], uv[1], umax))
    a_.set_title(ad, fontsize=10)
    a_.axis("off")
fig.tight_layout()
fig.savefig(CIKTI / "0021_akis_renk.png", dpi=100)
plt.close(fig)

# ================================================================ 9. Parlaklık değişimi
baslik("9. Hareket yok, parlaklık %10 artar: I1 = 1.1 I0")
A = u8(T0).astype(float)
B = u8(1.1 * T0).astype(float)
u, v, _ = lk_yogun(A, B, 7, 4, 10)
mag = np.hypot(u, v)[ic]
print(f"  hareket alanı 0; LK akışı: ortalama |akış| {mag.mean():.4f}, %95'lik {np.quantile(mag, .95):.4f}, "
      f"en büyük {mag.max():.4f} piksel")
denetim("ortalama sahte akış > 0.1 px", mag.mean() > 0.1)

# ================================================================ 10. KLT, TUM fr1_xyz
baslik("10. KLT: TUM fr1_xyz ilk 30 kare, ileri-geri eşiği 1 px")
tum = VERI / "tum" / "rgbd_dataset_freiburg1_xyz" / "rgb"
if not tum.exists():
    raise SystemExit(f"{tum} yok. İndir: https://cvg.cit.tum.de/data/datasets/rgbd-dataset/download (freiburg1_xyz)")
kareler = sorted(tum.glob("*.png"))[:31]
gri = [cv2.imread(str(k), cv2.IMREAD_GRAYSCALE) for k in kareler]
pts = cv2.goodFeaturesToTrack(gri[0], maxCorners=300, qualityLevel=0.01, minDistance=7, blockSize=7)
yas = np.zeros(len(pts), int)
izler = [[p.ravel().copy()] for p in pts]
toplam_red, toplam_iz, yeni = 0, 0, 0
for t in range(30):
    a_, b_ = gri[t], gri[t + 1]
    q1, s1, _ = cv2.calcOpticalFlowPyrLK(a_, b_, pts, None, winSize=(15, 15), maxLevel=3, criteria=kr)
    q0, s0, _ = cv2.calcOpticalFlowPyrLK(b_, a_, q1, None, winSize=(15, 15), maxLevel=3, criteria=kr)
    fbt = np.hypot(*(q0 - pts).reshape(-1, 2).T)
    iyi = (s1.ravel() == 1) & (s0.ravel() == 1) & (fbt < 1.0)
    toplam_iz += len(iyi)
    toplam_red += (~iyi).sum()
    for i in np.flatnonzero(iyi):
        izler[i].append(q1[i].ravel().copy())
    pts, yas = q1[iyi], yas[iyi] + 1
    izler = [iz for iz, k in zip(izler, iyi) if k]
    if len(pts) < 150:                                     # az kaldıysa yeni nokta ekle (uzak olanları)
        maske = np.full(b_.shape, 255, np.uint8)
        for p in pts.reshape(-1, 2):
            cv2.circle(maske, (int(p[0]), int(p[1])), 7, 0, -1)
        ek = cv2.goodFeaturesToTrack(b_, maxCorners=300 - len(pts), qualityLevel=0.01, minDistance=7,
                                     blockSize=7, mask=maske)
        if ek is not None:
            yeni += len(ek)
            pts = np.vstack([pts, ek])
            yas = np.concatenate([yas, np.zeros(len(ek), int)])
            izler += [[p.ravel().copy()] for p in ek]
print(f"  kare boyu {gri[0].shape[1]}x{gri[0].shape[0]}; 30 kare çiftinde izlenen nokta-adım {toplam_iz}, "
      f"reddedilen {toplam_red} ({toplam_red / toplam_iz:.3%})")
print(f"  eklenen yeni nokta {yeni}; son karede nokta {len(pts)}, 30 kare boyunca yaşayan {(yas == 30).sum()}")
fig, ax = plt.subplots(figsize=(6.4, 4.8))
ax.imshow(gri[30], cmap="gray")
for iz in izler:
    iz = np.array(iz)
    ax.plot(iz[:, 0], iz[:, 1], "-", lw=0.8, color="yellow" if len(iz) > 20 else "cyan")
ax.axis("off")
ax.set_title("KLT izleri, 30 kare (sarı: > 20 kare)", fontsize=10)
fig.tight_layout()
fig.savefig(CIKTI / "0021_klt_tum.png", dpi=100)
plt.close(fig)

# ================================================================ 11. Hareket tespiti
baslik("11. Sabit kamera: vtest.avi, Farnebäck büyüklüğü > τ")
yol = VERI / "opencv" / "vtest.avi"
if not yol.exists():
    raise SystemExit(f"{yol} yok. İndir: https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/vtest.avi")
cap = cv2.VideoCapture(str(yol))
vk = []
for i in range(201):
    ok_, fr = cap.read()
    if not ok_:
        break
    if i % 20 in (0, 1):                                   # her 20 karede bir ardışık çift
        vk.append(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY))
cap.release()
ciftler = [(vk[2 * i], vk[2 * i + 1]) for i in range(len(vk) // 2)]
ark_buyuk, ort_iou, sureler, oranlar, lekeler = [], [], [], [], []
cek = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
for i, (a_, b_) in enumerate(ciftler):
    t0 = time.perf_counter()
    u, v = farneback(a_, b_)
    sureler.append((time.perf_counter() - t0) * 1e3)
    mag = np.hypot(u, v)
    ark_buyuk.append(np.median(mag))
    m = (mag > 1.0).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cek)
    n_, _, stats, _ = cv2.connectedComponentsWithStats(m)
    lekeler.append(int((stats[1:, cv2.CC_STAT_AREA] >= 150).sum()))
    oranlar.append(m.mean())
    fd = (cv2.absdiff(a_, b_) > 20).astype(np.uint8)
    fd = cv2.morphologyEx(fd, cv2.MORPH_OPEN, cek)
    ort_iou.append((m & fd).sum() / max((m | fd).sum(), 1))
    if i == 5:
        goster = (b_, u, v, m, stats)
print(f"  {len(ciftler)} çift, {a_.shape[1]}x{a_.shape[0]}; |akış| ortancası (çoğu arka plan): "
      f"{np.median(ark_buyuk):.4f} piksel")
print(f"  τ = 1.0 px: hareketli piksel oranı ortalama {np.mean(oranlar):.3%}; leke sayısı (alan ≥ 150) "
      f"{lekeler}")
print(f"  kare farkı (> 20 DN) maskesiyle IoU ortalaması {np.mean(ort_iou):.3f}")
print(f"  Farnebäck süresi: ortanca {np.median(sureler):.1f} ms/kare (1 iş parçacığı)")
denetim("arka plan |akış| ortancası < τ / 10", np.median(ark_buyuk) < 0.1)
b_, u, v, m, stats = goster
fig, ax = plt.subplots(1, 3, figsize=(12, 3.4))
ax[0].imshow(b_, cmap="gray")
for s in stats[1:]:
    if s[cv2.CC_STAT_AREA] >= 150:
        x, y, w, h = s[:4]
        ax[0].add_patch(plt.Rectangle((x, y), w, h, fill=False, color="red", lw=1.2))
ax[0].set_title("kare ve hareketli lekeler", fontsize=10)
ax[1].imshow(akis_renk(u, v, 4.0))
ax[1].set_title("Farnebäck akışı (renk çarkı, |u| ≤ 4)", fontsize=10)
ax[2].imshow(m, cmap="gray")
ax[2].set_title("|akış| > 1 px, açma (5x5)", fontsize=10)
for a_ in ax:
    a_.axis("off")
fig.tight_layout()
fig.savefig(CIKTI / "0021_hareket_tespiti.png", dpi=100)
plt.close(fig)

print("\nPNG:", ", ".join(p.name for p in sorted(CIKTI.glob("0021_*.png"))))
