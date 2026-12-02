"""Ders 0019 — Stereo eşleme: blok eşleme ve SGM.

Bölümler:
  1. Elle örnek: 1x3 pencerede SAD, SSD, NCC, census; ışık değişimi; parabol; 4 piksellik SGM yolu
  2. Sentetik stereo çift: bilinen disparite, örtülme, dokusuz bölge, tekrarlı desen, yansıma
  3. Maliyet hacmi ve WTA: SAD, SSD, NCC, census; ışık değişimine dayanım
  4. Pencere boyu ödünleşimi: dokulu iç bölge ve süreksizlik bandı
  5. Alt piksel disparite: parabol uydurma; tamsayı WTA ile karşılaştırma
  6. Hata kaynakları: bölge bölge kötü piksel oranı
  7. SGM: yol yinelemesi (13), kaba kuvvetle denetim, (12)-(13) eşdeğerliği; 1, 2, 4, 8 yön; P1, P2
  8. Sol-sağ tutarlılık denetimi
  9. Benzersizlik oranı, benek filtresi (kendi ve cv2.filterSpeckles), boşluk doldurma
 10. OpenCV StereoBM ve StereoSGBM (+ WLS) sentetik çiftte
 11. aloeL/R: NumPy SGM ile StereoSGBM; kayıp bölge oranı; WLS
 12. StereoBM ve StereoSGBM parametrelerinin süreye (FPS) etkisi
Kamera yok: OpenCV örnek görüntüleri kullanılır (asama-4/veri/opencv/). Yalnız CPU. Tohum sabit.
"""
import itertools
import time
from collections import deque
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")                      # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np

KOK = Path(__file__).resolve().parent
VERI = KOK.parent / "veri" / "opencv"
CIKTI = KOK / "cikti"
CIKTI.mkdir(exist_ok=True)
np.set_printoptions(precision=3, suppress=True)
rng = np.random.default_rng(0)
cv2.setRNGSeed(0)
BUYUK = np.float32(1e4)                    # geçersiz (x - d < 0) maliyet


def oku(ad, bayrak=cv2.IMREAD_GRAYSCALE):
    """Örnek görüntüyü oku; yoksa indirme adresini yazdır."""
    yol = VERI / ad
    if not yol.exists():
        raise SystemExit(f"{yol} yok. İndir: https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/{ad}")
    return cv2.imread(str(yol), bayrak)


def baslik(s):
    print(f"\n=== {s} ===")


def denetim(ad, kosul):
    print(f"  [{'GEÇTİ' if kosul else 'KALDI'}] {ad}")


def sure(fn, tekrar=5, isinma=1):
    """Isınma + tekrar; medyan (ms)."""
    for _ in range(isinma):
        fn()
    t = []
    for _ in range(tekrar):
        t0 = time.perf_counter()
        fn()
        t.append((time.perf_counter() - t0) * 1e3)
    return float(np.median(t))


# ---------------------------------------------------------------- maliyetler
def kutu_ort(a, r):
    """(2r+1)x(2r+1) kutu ortalaması; integral görüntü (cumsum), kenar tekrarı. a: (H,W) ya da (H,W,D)."""
    pad = ((r, r), (r, r)) + ((0, 0),) * (a.ndim - 2)
    p = np.pad(a.astype(np.float64), pad, mode="edge")
    s = p.cumsum(0).cumsum(1)
    s = np.pad(s, ((1, 0), (1, 0)) + ((0, 0),) * (a.ndim - 2))
    k = 2 * r + 1
    H, W = a.shape[:2]
    t = s[k:k + H, k:k + W] - s[:H, k:k + W] - s[k:k + H, :W] + s[:H, :W]
    return (t / k ** 2).astype(np.float32)


def kaydir(R, d):
    """R'yi d piksel sağa kaydır: sonuç[x] = R[x - d]; x < d geçersiz (nan)."""
    out = np.full_like(R, np.nan, dtype=np.float32)
    out[:, d:] = R[:, :R.shape[1] - d]
    return out


def hacim_fark(L, R, D, r, kare=False):
    """SAD (kare=False) ya da SSD maliyet hacmi C[y,x,d]: pencere ortalaması."""
    H, W = L.shape
    C = np.empty((H, W, D), np.float32)
    for d in range(D):
        Rk = kaydir(R, d)
        e = np.abs(L - Rk) if not kare else (L - Rk) ** 2
        e = np.nan_to_num(e, nan=BUYUK)
        C[:, :, d] = kutu_ort(e, r)
        C[:, :d, d] = BUYUK
    return C


def hacim_ncc(L, R, D, r):
    """1 - NCC maliyet hacmi (SZ 8.11): pencere içinde ortalama çıkarılır, std'ye bölünür."""
    H, W = L.shape
    mL = kutu_ort(L, r)
    sL = np.sqrt(np.maximum(kutu_ort(L * L, r) - mL ** 2, 0)) + 1e-3
    mR = kutu_ort(R, r)
    sR = np.sqrt(np.maximum(kutu_ort(R * R, r) - mR ** 2, 0)) + 1e-3
    C = np.empty((H, W, D), np.float32)
    for d in range(D):
        Rk = np.nan_to_num(kaydir(R, d))
        mLR = kutu_ort(L * Rk, r)
        mRk = np.nan_to_num(kaydir(mR, d))
        sRk = np.nan_to_num(kaydir(sR, d), nan=1.0)
        C[:, :, d] = 1.0 - (mLR - mL * mRk) / (sL * sRk)
        C[:, :d, d] = BUYUK
    return C


def census(I, r=2):
    """(2r+1)^2 - 1 bitlik census: bit = 1 eğer komşu < merkez (Zabih-Woodfill). uint32 paket."""
    H, W = I.shape
    P = np.pad(I, r, mode="edge")
    kod = np.zeros((H, W), np.uint32)
    bit = 0
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dy == 0 and dx == 0:
                continue
            komsu = P[r + dy:r + dy + H, r + dx:r + dx + W]
            kod |= (komsu < I).astype(np.uint32) << np.uint32(bit)
            bit += 1
    return kod


def hacim_census(L, R, D, r_pencere, r_census=2):
    """Census Hamming uzaklığı; r_pencere > 0 ise kutu ortalamasıyla toplanır."""
    cL, cR = census(L, r_census), census(R, r_census)
    H, W = L.shape
    C = np.empty((H, W, D), np.float32)
    for d in range(D):
        h = np.full((H, W), 24, np.float32)
        h[:, d:] = np.bitwise_count(cL[:, d:] ^ cR[:, :W - d])
        C[:, :, d] = kutu_ort(h, r_pencere) if r_pencere > 0 else h
        C[:, :d, d] = BUYUK
    return C


def wta(C):
    return C.argmin(axis=2).astype(np.float32)


def parabol(C, dint):
    """Parabol uydurma: d* = d + (C- - C+) / (2 (C- + C+ - 2 C0))."""
    H, W, D = C.shape
    d = dint.astype(np.int64)
    ic = (d > 0) & (d < D - 1)
    dm = np.clip(d - 1, 0, D - 1)
    dp = np.clip(d + 1, 0, D - 1)
    yy, xx = np.mgrid[:H, :W]
    c0 = C[yy, xx, d]
    cm = C[yy, xx, dm]
    cp = C[yy, xx, dp]
    pay = cm - cp
    payda = 2 * (cm + cp - 2 * c0)
    ofs = np.where(ic & (payda > 1e-9) & (cm < BUYUK) & (cp < BUYUK), pay / np.maximum(payda, 1e-9), 0.0)
    return dint + np.clip(ofs, -0.5, 0.5).astype(np.float32)


# ---------------------------------------------------------------- SGM
def yol_adimi(Cp, Lprev, P1, P2):
    """Hirschmüller (13): L(p,d) = C(p,d) + min(L(p-r,d), L(p-r,d±1)+P1, min_i L(p-r,i)+P2) - min_k L(p-r,k).
    Cp, Lprev: (N, D)."""
    m = Lprev.min(axis=1, keepdims=True)
    aday = Lprev.copy()
    aday[:, 1:] = np.minimum(aday[:, 1:], Lprev[:, :-1] + P1)     # d-1 komşusu
    aday[:, :-1] = np.minimum(aday[:, :-1], Lprev[:, 1:] + P1)    # d+1 komşusu
    aday = np.minimum(aday, m + P2)
    return Cp + aday - m


def yol_yatay(C, P1, P2):
    """Soldan sağa yön r = (0, 1): her satır bağımsız bir yol."""
    L = np.empty_like(C)
    L[:, 0] = C[:, 0]
    for x in range(1, C.shape[1]):
        L[:, x] = yol_adimi(C[:, x], L[:, x - 1], P1, P2)
    return L


def yol_kosegen(C, P1, P2):
    """Sol üstten sağ alta yön r = (1, 1): L[y,x] öncülü L[y-1,x-1]."""
    L = np.empty_like(C)
    L[:, 0] = C[:, 0]
    for x in range(1, C.shape[1]):
        L[0, x] = C[0, x]                                           # üst kenar: yol yeni başlar
        L[1:, x] = yol_adimi(C[1:, x], L[:-1, x - 1], P1, P2)
    return L


def yon_L(C, yon, P1, P2):
    """8 yönün her biri: çevirme / devriğe alma ile iki temel yöne indirgenir. yon = (dy, dx)."""
    dy, dx = yon
    if dy == 0:                                    # yatay
        return yol_yatay(C, P1, P2) if dx == 1 else yol_yatay(C[:, ::-1], P1, P2)[:, ::-1]
    if dx == 0:                                    # dikey: devriğe al, yatay yap
        Ct = C.transpose(1, 0, 2)
        Lt = yol_yatay(Ct, P1, P2) if dy == 1 else yol_yatay(Ct[:, ::-1], P1, P2)[:, ::-1]
        return Lt.transpose(1, 0, 2)
    Cc = C[::dy, ::dx]                             # köşegen: (1,1)'e çevir
    return yol_kosegen(Cc, P1, P2)[::dy, ::dx]


YONLER = {1: [(0, 1)], 2: [(0, 1), (0, -1)], 4: [(0, 1), (0, -1), (1, 0), (-1, 0)],
          8: [(0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)]}


def sgm(C, P1, P2, n_yon=8):
    """S(p,d) = sum_r L_r(p,d)   (Hirschmüller 14)."""
    C = np.ascontiguousarray(C, dtype=np.float32)
    S = np.zeros_like(C)
    for yon in YONLER[n_yon]:
        S += yon_L(C, yon, P1, P2)
    return S


def sag_disparite(fn, L, R):
    """Sağ görüntü taban: görüntüler yatay çevrilip yer değiştirince aynı eşleme işlevi kullanılır."""
    return fn(R[:, ::-1].copy(), L[:, ::-1].copy())[:, ::-1]


def sol_sag(DL, DR, esik=1.0):
    """Hirschmüller (15): |D_b(p) - D_m(q)| <= 1, q = p - D_b(p); değilse geçersiz."""
    H, W = DL.shape
    xx = np.arange(W)[None, :] - np.round(DL).astype(np.int64)
    gecerli = (xx >= 0) & np.isfinite(DL)
    xr = np.clip(xx, 0, W - 1)
    DRq = np.take_along_axis(DR, xr, axis=1)
    return gecerli & (np.abs(DL - DRq) <= esik)


def benzersiz(C, u):
    """OpenCV kuralı: en iyi d dışında (|d - d*| > 1) her d için S(d)(100-u) >= S(d*)·100 olmalı."""
    d0 = C.argmin(axis=2)
    smin = C.min(axis=2)
    D = C.shape[2]
    dd = np.arange(D)[None, None, :]
    uzak = np.abs(dd - d0[..., None]) > 1
    ikinci = np.where(uzak, C, np.inf).min(axis=2)
    return ikinci * (100 - u) >= smin * 100


def benek_filtresi(Dm, yeni, max_boy, max_fark):
    """4-komşulukta |fark| <= max_fark ile bağlı bölgeler; boyu <= max_boy olanlar 'yeni' olur."""
    H, W = Dm.shape
    out = Dm.copy()
    etiket = np.zeros((H, W), bool)
    for y0 in range(H):
        for x0 in range(W):
            if etiket[y0, x0] or Dm[y0, x0] == yeni:
                continue
            q = deque([(y0, x0)])
            etiket[y0, x0] = True
            bolge = []
            while q:
                y, x = q.popleft()
                bolge.append((y, x))
                for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                    if 0 <= ny < H and 0 <= nx < W and not etiket[ny, nx] and Dm[ny, nx] != yeni \
                            and abs(int(Dm[ny, nx]) - int(Dm[y, x])) <= max_fark:
                        etiket[ny, nx] = True
                        q.append((ny, nx))
            if len(bolge) <= max_boy:
                for y, x in bolge:
                    out[y, x] = yeni
    return out


def bosluk_doldur(Dm, gecerli):
    """Satır boyunca en yakın geçerli sol ve sağ değerden küçüğü (arka plan) yazılır."""
    H, W = Dm.shape
    out = Dm.copy()
    idx = np.where(gecerli, np.arange(W)[None, :], -1)
    sol = np.maximum.accumulate(idx, axis=1)
    idx2 = np.where(gecerli, np.arange(W)[None, :], W)
    sag = np.minimum.accumulate(idx2[:, ::-1], axis=1)[:, ::-1]
    yy = np.arange(H)[:, None].repeat(W, 1)
    vs = np.where(sol >= 0, Dm[yy, np.clip(sol, 0, W - 1)], np.inf)
    vg = np.where(sag < W, Dm[yy, np.clip(sag, 0, W - 1)], np.inf)
    dolgu = np.minimum(vs, vg)
    out[~gecerli] = dolgu[~gecerli]
    return out


# =========================================================== 1. Elle örnek
baslik("1. Elle örnek: tek satır, 1x3 pencere, x = 4")
Lr = np.array([10, 20, 60, 30, 20, 50, 40, 10, 30, 70], np.float64)
Rr = np.concatenate([Lr[2:], [20, 60]])            # R(x) = L(x + 2): gerçek disparite 2
print("L =", Lr.astype(int), "\nR =", Rr.astype(int))
x0 = 4
wL = Lr[x0 - 1:x0 + 2]


def elle_maliyet(Rrow, ad):
    print(f"  {ad}: d | R penceresi | SAD | SSD | NCC | census(L) census(R) Hamming")
    for d in range(4):
        wR = Rrow[x0 - d - 1:x0 - d + 2]
        sad = np.abs(wL - wR).sum()
        ssd = ((wL - wR) ** 2).sum()
        a, b = wL - wL.mean(), wR - wR.mean()
        ncc = (a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum())
        cL = [int(wL[0] < wL[1]), int(wL[2] < wL[1])]
        cR = [int(wR[0] < wR[1]), int(wR[2] < wR[1])]
        ham = sum(i != j for i, j in zip(cL, cR))
        print(f"     {d} | {wR.astype(int)} | {sad:5.0f} | {ssd:6.0f} | {ncc:+.4f} | {cL} {cR} {ham}")


elle_maliyet(Rr, "aynı ışık")
Rr2 = 0.5 * Rr                                       # sağ kamera yarım pozlama: kazanç 0,5
print("R' = 0.5 R =", Rr2.astype(int))
elle_maliyet(Rr2, "ışık değişimi")

baslik("1b. Parabol ile alt piksel")
cm, c0, cp = 9.0, 2.0, 5.0
ofs = (cm - cp) / (2 * (cm + cp - 2 * c0))
print(f"C(d-1)={cm}, C(d)={c0}, C(d+1)={cp} -> ofset = {ofs:.4f}")
a = (cm + cp - 2 * c0) / 2
b = (cp - cm) / 2
print(f"parabol: a = {a}, b = {b}, c = {c0}; tepe -b/(2a) = {-b / (2 * a):.4f}")

baslik("1c. SGM yolu: 4 piksel, D = 3, P1 = 2, P2 = 5")
Ce = np.array([[2, 5, 6], [5, 2, 6], [6, 4, 3], [4, 2, 7]], np.float64)
P1e, P2e = 2.0, 5.0
Le = [Ce[0]]
for i in range(1, 4):
    Le.append(yol_adimi(Ce[i][None], Le[-1][None], P1e, P2e)[0])
Le = np.array(Le)
print("C =\n", Ce)
print("L (13) =\n", Le)
print("WTA(C) =", Ce.argmin(1), " WTA(L) =", Le.argmin(1))
# (12): normalleştirmesiz
Lu = [Ce[0]]
for i in range(1, 4):
    p = Lu[-1]
    m = p.min()
    v = []
    for d in range(3):
        aday = [p[d], m + P2e]
        if d > 0:
            aday.append(p[d - 1] + P1e)
        if d < 2:
            aday.append(p[d + 1] + P1e)
        v.append(Ce[i, d] + min(aday))
    Lu.append(np.array(v))
Lu = np.array(Lu)
print("L' (12) =\n", Lu)
print("L' - L (her satırda sabit olmalı) =\n", Lu - Le)
# kaba kuvvet: sona d ile biten bütün diziler
kk = np.full(3, np.inf)
for dizi in itertools.product(range(3), repeat=4):
    E = sum(Ce[i, dizi[i]] for i in range(4))
    for i in range(1, 4):
        fark = abs(dizi[i] - dizi[i - 1])
        E += P1e if fark == 1 else (P2e if fark > 1 else 0)
    kk[dizi[-1]] = min(kk[dizi[-1]], E)
print("kaba kuvvet min E (son d'ye göre) =", kk, " L'(p3) =", Lu[-1])
denetim("L'(p3, d) = kaba kuvvet en küçük enerji (81 dizi)", np.allclose(kk, Lu[-1]))

baslik("1d. Sol-sağ denetimi: 12 piksellik satır")
DLe = np.array([[2, 2, 2, 3, 2, 5, 5, 5, 2, 2, 2, 2]], np.float32)
DRe = np.array([[5, 5, 5, 2, 2, 2, 2, 2, 2, 2, 2, 2]], np.float32)
print("D_L =", DLe[0].astype(int))
print("D_R =", DRe[0].astype(int))
print("q = x - D_L =", (np.arange(12) - DLe[0]).astype(int))
print("geçerli    =", sol_sag(DLe, DRe, 1.0)[0].astype(int))

baslik("1e. Benzersizlik oranı: S = [9, 7, 3, 3.2, 8, 3.3]")
Se = np.array([[[9, 7, 3, 3.2, 8, 3.3]]], np.float32)
for u in (5, 10):
    print(f"  u = {u}: ikinci (|d - d*| > 1) = 3.3; 3.3*(100-{u}) = {3.3 * (100 - u):.1f} >= 3*100 = 300 ? "
          f"-> {'geçerli' if benzersiz(Se, u)[0, 0] else 'geçersiz'}")

# =========================================================== 2. Sentetik çift
baslik("2. Sentetik stereo çift (bilinen disparite)")
H, W, D = 200, 320, 48
aG, bG = 12.0, 8.0 / W                              # arka plan düzlemi: d = 12 + 8 x / W
dF, fy0, fy1, fx0, fx1 = 36, 50, 150, 140, 220      # ön plan dikdörtgeni (sol görüntüde)


def doku(h, w, s, tohum):
    g = np.random.default_rng(tohum).uniform(0, 1, (h, w)).astype(np.float32)
    g = cv2.GaussianBlur(g, (0, 0), s)
    g = (g - g.min()) / (g.max() - g.min())
    return 40 + 175 * g


B = doku(H, W + 80, 1.2, 1)                          # arka plan dokusu (sol x koordinatında)
Fd = doku(H, fx1 - fx0, 1.2, 2)                      # ön plan dokusu
bolge_dokusuz = (slice(110, 190), slice(20, 100))
bolge_tekrar = (slice(10, 45), slice(225, 315))
B[bolge_dokusuz] = 128.0
xs = np.arange(W + 80)[None, :]
serit = 128 + 70 * np.sign(np.sin(2 * np.pi * xs / 10.0))      # 10 piksel periyotlu şerit
B[bolge_tekrar[0], 225:315] = serit[:, 225:315]

Lg = np.empty((H, W), np.float32)
Rg = np.empty((H, W), np.float32)
x = np.arange(W, dtype=np.float32)
for yy in range(H):
    Lg[yy] = B[yy, :W]
    xl = (x + aG) / (1 - bG)                                     # xr = xl - d(xl)  ->  xl
    Rg[yy] = np.interp(xl, np.arange(W + 80), B[yy])
    if fy0 <= yy < fy1:
        Lg[yy, fx0:fx1] = Fd[yy]
        Rg[yy, fx0 - dF:fx1 - dF] = Fd[yy]
# yansıma: iki görüntüde aynı yerde parlak leke (sonsuzdaki ışık kaynağı, d = 0)
yy_, xx_ = np.mgrid[:H, :W]
leke = 120 * np.exp(-((yy_ - 70) ** 2 + (xx_ - 70) ** 2) / (2 * 7.0 ** 2))
Lg += leke
Rg += leke
gt = np.where((yy_ >= fy0) & (yy_ < fy1) & (xx_ >= fx0) & (xx_ < fx1), float(dF), aG + bG * xx_)
on = (yy_ >= fy0) & (yy_ < fy1) & (xx_ >= fx0) & (xx_ < fx1)
xr_gt = xx_ - gt
ortulu = (~on) & (yy_ >= fy0) & (yy_ < fy1) & (xr_gt >= fx0 - dF) & (xr_gt < fx1 - dF)
disarida = xr_gt < 0
Lg = np.clip(Lg + rng.normal(0, 2.0, Lg.shape), 0, 255).astype(np.float32)
Rg = np.clip(Rg + rng.normal(0, 2.0, Rg.shape), 0, 255).astype(np.float32)

# bölgeler (değerlendirme maskeleri)
dokusuz = np.zeros((H, W), bool); dokusuz[bolge_dokusuz] = True
tekrar = np.zeros((H, W), bool); tekrar[bolge_tekrar[0], 225:315] = True
yansima = leke > 20
kenar_mesafe = cv2.distanceTransform((~(cv2.morphologyEx(on.astype(np.uint8), cv2.MORPH_GRADIENT,
                                      np.ones((3, 3), np.uint8)) > 0)).astype(np.uint8), cv2.DIST_L2, 3)
kenar = (kenar_mesafe <= 6) & ~ortulu & ~disarida
gecerli_gt = ~ortulu & ~disarida & (xx_ >= 10) & (xx_ < W - 10) & (yy_ >= 10) & (yy_ < H - 10)
dokulu = gecerli_gt & ~dokusuz & ~tekrar & ~yansima & ~kenar
BOLGELER = {"dokulu": dokulu, "kenar": kenar & gecerli_gt, "dokusuz": dokusuz & gecerli_gt,
            "tekrarli": tekrar & gecerli_gt, "yansima": yansima & gecerli_gt}
for ad, m in BOLGELER.items():
    print(f"  {ad:9s}: {m.sum():6d} piksel")
print(f"  örtülü   : {ortulu.sum():6d} piksel;  görüş dışı (x - d < 0): {disarida.sum()} piksel")
print(f"  disparite: arka plan {gt[~on].min():.2f}-{gt[~on].max():.2f}, ön plan {dF}; arama aralığı D = {D}")


def kotu(Dm, m, esik=1.0):
    """Kötü piksel oranı (%): |d - gt| > esik; geçersiz (nan) piksel kötü sayılır."""
    e = np.abs(Dm[m] - gt[m])
    return 100.0 * np.mean(~(e <= esik))


def satir(ad, Dm):
    return f"  {ad:22s}" + "".join(f"{kotu(Dm, m):8.2f}" for m in BOLGELER.values())


BAS = "  " + " " * 22 + "".join(f"{k:>8s}" for k in BOLGELER)

# =========================================================== 3. Maliyetler
baslik("3. Maliyet hacmi + WTA: dört maliyet, 7x7 pencere (kötü piksel %, |d - gt| > 1)")
Rg_isik = np.clip(1.25 * Rg - 15, 0, 255).astype(np.float32)    # kazanç 1,25, kayma -15
t0 = time.perf_counter()
C_sad = hacim_fark(Lg, Rg, D, 3)
print(f"  SAD hacmi {C_sad.shape}, {C_sad.nbytes / 1e6:.1f} MB, {1e3 * (time.perf_counter() - t0):.0f} ms")
sonuc3 = {}
print(BAS)
for isik, Rk in (("aynı ışık", Rg), ("ışık değişti", Rg_isik)):
    for ad, fn in (("SAD", lambda R_: hacim_fark(Lg, R_, D, 3)),
                   ("SSD", lambda R_: hacim_fark(Lg, R_, D, 3, kare=True)),
                   ("NCC", lambda R_: hacim_ncc(Lg, R_, D, 3)),
                   ("census", lambda R_: hacim_census(Lg, R_, D, 3))):
        Dm = wta(fn(Rk))
        sonuc3[(isik, ad)] = Dm
        print(satir(f"{ad} ({isik})", Dm))
denetim("ışık değişince dokulu bölgede SAD kötü % > 30, NCC ve census < 5",
        kotu(sonuc3[("ışık değişti", "SAD")], dokulu) > 30
        and kotu(sonuc3[("ışık değişti", "NCC")], dokulu) < 5
        and kotu(sonuc3[("ışık değişti", "census")], dokulu) < 5)

# =========================================================== 4. Pencere boyu
baslik("4. Pencere boyu ödünleşimi (SAD, aynı ışık)")
print(BAS + "   şişme")
pencere = {}
yakin = cv2.dilate(on.astype(np.uint8), np.ones((51, 51), np.uint8)) > 0
sisme_m = yakin & ~on & ~ortulu & ~disarida        # ön planın 25 piksel çevresindeki görünür arka plan
for k in (1, 3, 5, 9, 15, 21):
    Dm = wta(hacim_fark(Lg, Rg, D, k // 2))
    pencere[k] = Dm
    sisme = int((sisme_m & (np.abs(Dm - dF) <= 1)).sum())
    print(satir(f"SAD {k}x{k}", Dm) + f"{sisme:8d}")
print("  şişme: ön plan çevresindeki görünür arka planda ön plan disparitesi (36 ± 1) alan piksel sayısı")

# =========================================================== 5. Alt piksel
baslik("5. Alt piksel: parabol uydurma (SSD 7x7, dokulu bölge)")
C_ssd = hacim_fark(Lg, Rg, D, 3, kare=True)
Di = wta(C_ssd)
Dp = parabol(C_ssd, Di)
Di_sad = wta(C_sad)
m5 = dokulu & (np.abs(Di - gt) <= 1) & (np.abs(Di_sad - gt) <= 1)     # iki maliyette de tamsayı doğru
rms_i = np.sqrt(np.mean((Di[m5] - gt[m5]) ** 2))
rms_p = np.sqrt(np.mean((Dp[m5] - gt[m5]) ** 2))
print(f"  tamsayı WTA RMS hata : {rms_i:.4f} piksel (kuram, düzgün nicemleme: 1/sqrt(12) = {1 / np.sqrt(12):.4f})")
print(f"  parabol RMS hata     : {rms_p:.4f} piksel")
kesir = Dp[m5] - np.floor(Dp[m5])
hist, _ = np.histogram(kesir, bins=10, range=(0, 1))
print("  parabol kesirli kısım histogramı (10 kutu):", hist)
Dp_sad = parabol(C_sad, Di_sad)
rms_sad_i = np.sqrt(np.mean((Di_sad[m5] - gt[m5]) ** 2))
rms_sad = np.sqrt(np.mean((Dp_sad[m5] - gt[m5]) ** 2))
print(f"  SAD 7x7: tamsayı RMS {rms_sad_i:.4f}, parabol RMS {rms_sad:.4f} piksel")
hist_s, _ = np.histogram(Dp_sad[m5] - np.floor(Dp_sad[m5]), bins=10, range=(0, 1))
print("  SAD + parabol kesirli kısım histogramı:", hist_s)
denetim("parabol RMS < 0.5 x tamsayı RMS", rms_p < 0.5 * rms_i)

# =========================================================== 6. Hata kaynakları
baslik("6. Hata kaynakları: census 7x7 WTA, bölge bölge")
Dc = sonuc3[("aynı ışık", "census")]
for ad, m in BOLGELER.items():
    e = Dc[m] - gt[m]
    print(f"  {ad:9s}: kötü {kotu(Dc, m):6.2f}%   ortanca |hata| {np.median(np.abs(e)):6.2f}")
mt = tekrar & gecerli_gt
fark_t = np.round(Dc[mt] - gt[mt])
deg, say = np.unique(fark_t, return_counts=True)
en = np.argsort(-say)[:4]
print("  tekrarlı bölgede (d - gt) en sık değerler:", {int(deg[i]): int(say[i]) for i in en})
my = yansima & gecerli_gt & (leke > 80)
print(f"  leke merkezinde (leke > 80) WTA ortanca d = {np.median(Dc[my]):.1f} (gerçek {np.median(gt[my]):.1f})")

# =========================================================== 7. SGM
baslik("7. SGM: census (5x5, piksel bazlı) maliyet, P1 = 2, P2 = 24")
C_cen = hacim_census(Lg, Rg, D, 0)
P1, P2 = 2.0, 24.0
print(BAS)
print(satir("census piksel WTA", wta(C_cen)))
sgm_D = {}
for n in (1, 2, 4, 8):
    t0 = time.perf_counter()
    S = sgm(C_cen, P1, P2, n)
    ms = 1e3 * (time.perf_counter() - t0)
    sgm_D[n] = wta(S)
    print(satir(f"SGM {n} yön ({ms:.0f} ms)", sgm_D[n]))
L1 = yon_L(C_cen, (0, 1), P1, P2)
print(f"  sınır (13): L <= Cmax + P2 = {24 + P2:.0f};  gözlenen max L (x >= D, tek yön) = {L1[:, D:].max():.0f}")
denetim("L <= Cmax + P2", L1[:, D:].max() <= 24 + P2)
denetim("SGM 8 yön: dokulu kötü % < piksel WTA; kenar kötü % < census 7x7 WTA",
        kotu(sgm_D[8], dokulu) < kotu(wta(C_cen), dokulu)
        and kotu(sgm_D[8], BOLGELER["kenar"]) < kotu(Dc, BOLGELER["kenar"]))
denetim("SGM 8 yön dokusuz kötü % < 1 yön dokusuz kötü %",
        kotu(sgm_D[8], dokusuz & gecerli_gt) < kotu(sgm_D[1], dokusuz & gecerli_gt))
print("  P1, P2 taraması (8 yön): dokulu / kenar / dokusuz kötü %")
for p1, p2 in ((0, 0), (2, 8), (2, 24), (2, 64), (8, 24), (24, 24)):
    Dm = wta(sgm(C_cen, p1, p2, 8)) if (p1, p2) != (2, 24) else sgm_D[8]
    print(f"    P1={p1:3d} P2={p2:3d}: {kotu(Dm, dokulu):6.2f} {kotu(Dm, BOLGELER['kenar']):6.2f} "
          f"{kotu(Dm, BOLGELER['dokusuz']):6.2f}")
# satır denetimi: yatay tek yön = (12) kaba DP ile aynı argmin
y_t = 100
Lrow = yol_yatay(C_cen[y_t:y_t + 1], P1, P2)[0]
Lp = C_cen[y_t, 0].astype(np.float64)
ayni = True
for xx in range(1, W):
    m = Lp.min()
    a1 = np.minimum.reduce([Lp, np.r_[np.inf, Lp[:-1]] + P1, np.r_[Lp[1:], np.inf] + P1, np.full(D, m + P2)])
    Lp = C_cen[y_t, xx] + a1
    ayni &= Lrow[xx].argmin() == Lp.argmin()
denetim(f"satır {y_t}: (12) ve (13) her pikselde aynı argmin", bool(ayni))

# =========================================================== 8. Sol-sağ
baslik("8. Sol-sağ tutarlılık denetimi (SGM 8 yön)")
fn_sgm = lambda A, Bm: wta(sgm(hacim_census(A, Bm, D, 0), P1, P2, 8))
DL = sgm_D[8]
DR = sag_disparite(fn_sgm, Lg, Rg)
lr = sol_sag(DL, DR, 1.0)
ic = (xx_ >= 10) & (xx_ < W - 10) & (yy_ >= 10) & (yy_ < H - 10)
print(f"  geçersiz oranı: örtülü bölgede {100 * np.mean(~lr[ortulu & ic]):.1f}%, "
      f"görüş dışında {100 * np.mean(~lr[disarida & ic]):.1f}%, geçerli-gt bölgede {100 * np.mean(~lr[gecerli_gt]):.1f}%")
yanlis = gecerli_gt & (np.abs(DL - gt) > 1)
print(f"  geçerli-gt bölgede yanlış piksellerin {100 * np.mean(~lr[yanlis]):.1f}%'i, "
      f"doğru piksellerin {100 * np.mean(~lr[gecerli_gt & ~yanlis]):.2f}%'i elendi")
DLlr = np.where(lr, DL, np.nan)
print(f"  denetimden sonra kalan piksellerde kötü oranı (dokulu/kenar/dokusuz/tekrarli/yansima):")
print("   ", " ".join(f"{100 * np.mean(np.abs(DLlr[m & lr] - gt[m & lr]) > 1):.2f}" for m in BOLGELER.values()))
denetim("örtülü piksellerin > %80'i geçersiz", np.mean(~lr[ortulu & ic]) > 0.8)

# =========================================================== 9. Sonradan işleme
baslik("9. Benzersizlik oranı, benek filtresi, boşluk doldurma")
print("  SAD 7x7 WTA, benzersizlik oranı u: kalan oranı / kalanlarda kötü %")
for u in (0, 5, 10, 15, 25):
    ok = benzersiz(C_sad, u) & gecerli_gt
    Dm = wta(C_sad)
    print(f"    u={u:2d}: kalan {100 * ok.sum() / gecerli_gt.sum():6.2f}%   kötü {100 * np.mean(np.abs(Dm[ok] - gt[ok]) > 1):6.2f}%")
D16 = np.where(lr, DL * 16, -16).astype(np.int16)
t0 = time.perf_counter()
kendi = benek_filtresi(D16, -16, 50, 16)
t_kendi = 1e3 * (time.perf_counter() - t0)
ocv = D16.copy()
cv2.filterSpeckles(ocv, -16, 50, 16)
print(f"  benek filtresi (en çok 50 piksel, fark <= 1 disparite): kendi {t_kendi:.0f} ms; "
      f"silinen kendi {(kendi != D16).sum()}, OpenCV {(ocv != D16).sum()}; farklı piksel {(kendi != ocv).sum()}")
denetim("kendi benek filtresi = cv2.filterSpeckles", (kendi != ocv).sum() == 0)
gec = kendi != -16
dol = bosluk_doldur(kendi.astype(np.float32) / 16, gec)
print(f"  boşluk doldurma: geçersiz {100 * np.mean(~gec):.1f}%  ->  {100 * np.mean(np.isnan(dol)):.1f}%")
dol_max = -bosluk_doldur(-kendi.astype(np.float32) / 16, gec)      # karşılaştırma: büyüğü (ön plan) seçmek
print(f"  örtülü bölgede: min (arka plan) ile kötü {kotu(dol, ortulu & ic):.2f}%, max (ön plan) ile kötü {kotu(dol_max, ortulu & ic):.2f}%")
print(satir("SGM8 + LR + benek + dolgu", dol))

# =========================================================== 10. OpenCV
baslik("10. OpenCV StereoBM ve StereoSGBM (sentetik çift)")
L8, R8 = Lg.round().astype(np.uint8), Rg.round().astype(np.uint8)
for m in ("MODE_SGBM", "MODE_HH", "MODE_SGBM_3WAY", "MODE_HH4"):
    print(f"  cv2.STEREO_SGBM_{m} = {getattr(cv2, 'STEREO_SGBM_' + m)}")
bm = cv2.StereoBM_create(numDisparities=D, blockSize=9)
bm.setUniquenessRatio(10)
bm.setSpeckleWindowSize(50)
bm.setSpeckleRange(2)
d_bm = bm.compute(L8, R8)
print(f"  StereoBM çıktı türü {d_bm.dtype}, en küçük {d_bm.min()} (geçersiz = (minDisparity-1)*16)")
blok = 5
sg = cv2.StereoSGBM_create(minDisparity=0, numDisparities=D, blockSize=blok, P1=8 * blok ** 2, P2=32 * blok ** 2,
                           disp12MaxDiff=1, uniquenessRatio=10, speckleWindowSize=50, speckleRange=2,
                           mode=cv2.STEREO_SGBM_MODE_HH)
d_sg = sg.compute(L8, R8)
sag_es = cv2.ximgproc.createRightMatcher(sg)
d_sg_R = sag_es.compute(R8, L8)
wls = cv2.ximgproc.createDisparityWLSFilter(sg)
wls.setLambda(8000.0)
wls.setSigmaColor(1.5)
d_wls = wls.filter(d_sg, L8, disparity_map_right=d_sg_R)


def cvd(d16):
    return np.where(d16 >= 0, d16.astype(np.float32) / 16.0, np.nan)


sagD = xx_ >= D                                     # OpenCV x < numDisparities sütunlarını hep geçersiz verir
print("  değerlendirme yalnız x >= D sütunlarında (adil karşılaştırma); geçersiz piksel kötü sayılır")
print(BAS)
for ad, Dm in (("StereoBM 9x9", cvd(d_bm)), ("StereoSGBM HH 5x5", cvd(d_sg)), ("SGBM + WLS", cvd(d_wls)),
               ("NumPy SGM8 + LR + dolgu", dol)):
    print(f"  {ad:22s}" + "".join(f"{kotu(Dm, m & sagD):8.2f}" for m in BOLGELER.values()))
print("  yalnız geçerli piksellerde kötü %:")
for ad, Dm in (("StereoBM 9x9", cvd(d_bm)), ("StereoSGBM HH 5x5", cvd(d_sg))):
    print(f"  {ad:22s}" + "".join(f"{100 * np.mean(np.abs(Dm[m & sagD & np.isfinite(Dm)] - gt[m & sagD & np.isfinite(Dm)]) > 1):8.2f}"
                                for m in BOLGELER.values()))
icD = ic & sagD
print(f"  geçersiz oranı (x >= D): BM {100 * np.mean(d_bm[icD] < 0):.1f}%, SGBM {100 * np.mean(d_sg[icD] < 0):.1f}%, "
      f"WLS {100 * np.mean(d_wls[icD] < 0):.1f}%")
ok = (d_sg >= 0) & gecerli_gt & dokulu
rms_sg = np.sqrt(np.mean((d_sg[ok] / 16 - gt[ok]) ** 2))
print(f"  SGBM dokulu bölgede RMS (geçerli piksel, 1/16 adım) = {rms_sg:.4f}")

# =========================================================== 11. aloe
baslik("11. aloeL/R (yarı çözünürlük): NumPy SGM ile StereoSGBM")
aL = oku("aloeL.jpg")
aR = oku("aloeR.jpg")
aL = cv2.resize(aL, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
aR = cv2.resize(aR, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
Da = 80
print(f"  boyut {aL.shape}, D = {Da}")
t0 = time.perf_counter()
Ca = hacim_census(aL.astype(np.float32), aR.astype(np.float32), Da, 1)
Sa = sgm(Ca, 2.0, 24.0, 8)
DaL = parabol(Sa, wta(Sa))
t_np = time.perf_counter() - t0
del Sa
fn_a = lambda A, Bm: wta(sgm(hacim_census(A, Bm, Da, 1), 2.0, 24.0, 8))
DaR = sag_disparite(fn_a, aL.astype(np.float32), aR.astype(np.float32))
lr_a = sol_sag(DaL, DaR, 1.0)
del Ca
sga = cv2.StereoSGBM_create(minDisparity=0, numDisparities=Da, blockSize=5, P1=8 * 25, P2=32 * 25,
                            disp12MaxDiff=1, uniquenessRatio=10, speckleWindowSize=100, speckleRange=2,
                            mode=cv2.STEREO_SGBM_MODE_HH)
da_sg = sga.compute(aL, aR)
da_sgR = cv2.ximgproc.createRightMatcher(sga).compute(aR, aL)
wa = cv2.ximgproc.createDisparityWLSFilter(sga)
wa.setLambda(8000.0)
wa.setSigmaColor(1.5)
da_wls = wa.filter(da_sg, aL, disparity_map_right=da_sgR)
ica = np.zeros(aL.shape, bool)
ica[:, Da:] = True                                   # sol şerit (x < D) iki yöntemde de eşleşemez
k_np = 100 * np.mean(~lr_a[ica])
k_sg = 100 * np.mean(da_sg[ica] < 0)
k_wl = 100 * np.mean(da_wls[ica] < 0)
print(f"  NumPy SGM (census 5x5 + 3x3, 8 yön, parabol, LR): {t_np:.1f} s (sol görüntü), kayıp bölge {k_np:.1f}%")
print(f"  StereoSGBM HH 5x5 (uniq 10, speckle 100/2, disp12 1): kayıp bölge {k_sg:.1f}%")
print(f"  SGBM + WLS: kayıp bölge {k_wl:.1f}%")
ikisi = ica & lr_a & (da_sg >= 0)
fark = np.abs(DaL[ikisi] - da_sg[ikisi] / 16.0)
print(f"  ikisinin de geçerli olduğu {100 * ikisi.sum() / ica.sum():.1f}% pikselde |fark| <= 1: "
      f"{100 * np.mean(fark <= 1):.1f}%, ortanca |fark| {np.median(fark):.3f}")
print(f"  SGBM disparite aralığı (geçerli): {da_sg[da_sg >= 0].min() / 16:.2f}-{da_sg.max() / 16:.2f}")
denetim("ortak geçerli piksellerin > %90'ında |NumPy SGM - SGBM| <= 1", np.mean(fark <= 1) > 0.9)

# =========================================================== 12. FPS
baslik("12. Parametrelerin süreye etkisi (aloe yarı çözünürlük 555x641, medyan)")
cv2.setNumThreads(1)
print(f"  tek iş parçacığı (cv2.setNumThreads(1)); BM 20 tekrar, SGBM 5 tekrar")
print(f"  {'yöntem':34s} {'ms':>8s} {'FPS':>7s}")
satirlar = []
for nd in (64, 128):
    for bs in (9, 21):
        e = cv2.StereoBM_create(numDisparities=nd, blockSize=bs)
        satirlar.append((f"StereoBM D={nd} blok={bs}", sure(lambda: e.compute(aL, aR), tekrar=20)))
for nd in (64, 128):
    for mod in ("SGBM_3WAY", "SGBM", "HH4", "HH"):
        e = cv2.StereoSGBM_create(0, nd, 5, P1=200, P2=800, mode=getattr(cv2, "STEREO_SGBM_MODE_" + mod))
        satirlar.append((f"StereoSGBM D={nd} {mod}", sure(lambda: e.compute(aL, aR))))
e = cv2.StereoSGBM_create(0, 64, 11, P1=8 * 121, P2=32 * 121, mode=cv2.STEREO_SGBM_MODE_SGBM)
satirlar.append(("StereoSGBM D=64 SGBM blok=11", sure(lambda: e.compute(aL, aR))))
satirlar.append(("WLS filtresi (yalnız süzme)", sure(lambda: wa.filter(da_sg, aL, disparity_map_right=da_sgR))))
for ad, ms in satirlar:
    print(f"  {ad:34s} {ms:8.1f} {1000 / ms:7.1f}")
cv2.setNumThreads(-1)
print(f"  çok iş parçacığı ({cv2.getNumThreads()}):")
for ad, e, t in (("StereoBM D=64 blok=9", cv2.StereoBM_create(numDisparities=64, blockSize=9), 20),
                 ("StereoSGBM D=64 SGBM", cv2.StereoSGBM_create(0, 64, 5, P1=200, P2=800), 5),
                 ("StereoSGBM D=64 HH", cv2.StereoSGBM_create(0, 64, 5, P1=200, P2=800, mode=cv2.STEREO_SGBM_MODE_HH), 5)):
    ms = sure(lambda: e.compute(aL, aR), tekrar=t)
    print(f"  {ad:34s} {ms:8.1f} {1000 / ms:7.1f}")

# =========================================================== şekiller
v = dict(cmap="viridis", vmin=0, vmax=D)
fig, ax = plt.subplots(2, 3, figsize=(13, 6))
ax[0, 0].imshow(Lg, cmap="gray"); ax[0, 0].set_title("sol (sentetik)")
ax[0, 1].imshow(Rg, cmap="gray"); ax[0, 1].set_title("sağ")
ax[0, 2].imshow(gt, **v); ax[0, 2].set_title("gerçek disparite")
etk = np.full((H, W, 3), 0.35)    # koyu gri: değerlendirme dışı 10 piksellik kenar payı
etk[dokulu] = (0.85, 0.85, 0.85)
etk[BOLGELER["kenar"]] = (1, 0.6, 0)
etk[BOLGELER["dokusuz"]] = (0.3, 0.5, 1)
etk[BOLGELER["tekrarli"]] = (0.6, 0.2, 0.8)
etk[BOLGELER["yansima"]] = (1, 1, 0.2)
etk[ortulu] = (1, 0, 0)
etk[disarida] = (0, 0, 0)
ax[1, 0].imshow(etk); ax[1, 0].set_title("bölgeler: gri dokulu, turuncu kenar, mavi dokusuz,\nmor tekrarlı, sarı yansıma, kırmızı örtülü, siyah görüş dışı, koyu gri kenar payı", fontsize=8)
ax[1, 1].imshow(Dc, **v); ax[1, 1].set_title("census 7x7 WTA")
ax[1, 2].imshow(np.where(lr, DL, np.nan), **v); ax[1, 2].set_title("SGM 8 yön + sol-sağ (beyaz: geçersiz)")
for a_ in ax.ravel():
    a_.axis("off")
fig.tight_layout(); fig.savefig(CIKTI / "0019_sentetik.png", dpi=90); plt.close(fig)

fig, ax = plt.subplots(2, 4, figsize=(15, 5.6))
for j, ad in enumerate(("SAD", "SSD", "NCC", "census")):
    for i, isik in enumerate(("aynı ışık", "ışık değişti")):
        ax[i, j].imshow(sonuc3[(isik, ad)], **v)
        ax[i, j].set_title(f"{ad}, {isik}: dokulu kötü {kotu(sonuc3[(isik, ad)], dokulu):.1f}%", fontsize=9)
        ax[i, j].axis("off")
fig.tight_layout(); fig.savefig(CIKTI / "0019_maliyetler.png", dpi=90); plt.close(fig)

fig, ax = plt.subplots(1, 4, figsize=(15, 3.2))
for j, k in enumerate((3, 9, 21)):
    ax[j].imshow(pencere[k], **v); ax[j].set_title(f"SAD {k}x{k}"); ax[j].axis("off")
ks = sorted(pencere)
ax[3].plot(ks, [kotu(pencere[k], dokulu) for k in ks], "o-", label="dokulu")
ax[3].plot(ks, [kotu(pencere[k], BOLGELER["kenar"]) for k in ks], "s-", label="kenar bandı")
ax[3].plot(ks, [kotu(pencere[k], BOLGELER["dokusuz"]) for k in ks], "^-", label="dokusuz")
ax[3].set_xlabel("pencere kenarı (piksel)"); ax[3].set_ylabel("kötü piksel %"); ax[3].legend(fontsize=8)
ax[3].grid(alpha=0.3)
fig.tight_layout(); fig.savefig(CIKTI / "0019_pencere.png", dpi=90); plt.close(fig)

fig, ax = plt.subplots(1, 4, figsize=(15, 3.2))
for j, n in enumerate((1, 2, 4, 8)):
    ax[j].imshow(sgm_D[n], **v)
    ax[j].set_title(f"SGM {n} yön: dokusuz kötü {kotu(sgm_D[n], BOLGELER['dokusuz']):.1f}%", fontsize=9)
    ax[j].axis("off")
fig.tight_layout(); fig.savefig(CIKTI / "0019_sgm_yonler.png", dpi=90); plt.close(fig)

fig, ax = plt.subplots(1, 4, figsize=(16, 3.8))
ax[0].imshow(aL, cmap="gray"); ax[0].set_title("aloeL (yarı çözünürlük)")
va = dict(cmap="viridis", vmin=0, vmax=Da)
ax[1].imshow(np.where(lr_a, DaL, np.nan), **va); ax[1].set_title(f"NumPy SGM + LR: kayıp {k_np:.1f}%")
ax[2].imshow(cvd(da_sg), **va); ax[2].set_title(f"StereoSGBM: kayıp {k_sg:.1f}%")
ax[3].imshow(cvd(da_wls), **va); ax[3].set_title(f"SGBM + WLS: kayıp {k_wl:.1f}%")
for a_ in ax:
    a_.axis("off")
fig.tight_layout(); fig.savefig(CIKTI / "0019_aloe.png", dpi=90); plt.close(fig)

print("\nPNG:", ", ".join(p.name for p in sorted(CIKTI.glob("0019_*.png"))))
