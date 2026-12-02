"""Ders 0018 — Stereo düzeltme ve disparite.

Bölümler:
  1. Elle örnek: içe dönük (toe-in) sentetik çift; Bouguet dönmeleri, düzeltilmiş pikseller, Z = fB/d, ΔZ
  2. Gerçek çift (OpenCV örneği left/right01..14): köşeler, tek tek kalibrasyon, stereoCalibrate; RMS'in yeniden hesabı
  3. Bouguet düzeltmesi sıfırdan: R1, R2, P1, P2, Q; cv2.stereoRectify ile karşılaştırma; alpha ve ROI
  4. remap hattı: haritayı bir kez kur, her karede remap; süre; epipolar doğruların eğimi
  5. Satır hizalaması denetimi: düzeltilmiş görüntülerde köşe bul, |Δy|; dönme hatasına duyarlılık
  6. Q ile 3B: komşu köşe uzaklığı (bilinen 25 mm) ve Z = fB/d karşılaştırması
  7. Derinlik hatası tablosu: taban çizgisi, Z, Δd; Monte Carlo denetimi; en büyük disparite
  8. Eş zamanlama: zaman farkının derinliğe etkisi; IP kamera kare eşleme benzetimi
  9. Kalibrasyonsuz düzeltme (Hartley, stereoRectifyUncalibrated); aloeL/R satır denetimi
Bu derste kamera karesi yerine OpenCV örnek görüntüleri kullanılır (asama-4/veri/opencv).
Yalnız CPU, yaklaşık 5-15 saniye (makineye bağlı). Tohum sabit.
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
rng = np.random.default_rng(0)
ADRES = "https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/"
DESEN = (9, 6)                             # iç köşe sayısı (sütun, satır)
KARE = 25.0                                # kare kenarı, mm (left_intrinsics.yml: 0.025 m)
CIFTLER = ["01", "02", "03", "04", "05", "06", "07", "08", "09", "11", "12", "13", "14"]


def veri_yolu(ad):
    """Örnek dosyanın yolunu döndürür; yoksa indirme adresini yazar ve çıkar."""
    yol = VERI / ad
    if not yol.exists():
        print(f"{yol} yok. İndir: {ADRES}{ad}")
        sys.exit(1)
    return yol


# ---------------------------------------------------------------- dönme yardımcıları (SZ 2.34)
def capraz(n):
    """[n]_x: çapraz çarpım matrisi (SZ 2.32)."""
    return np.array([[0, -n[2], n[1]], [n[2], 0, -n[0]], [-n[1], n[0], 0]])


def rodrigues(w):
    """Eksen-açı vektöründen dönme matrisi: R = I + sinθ[n]x + (1-cosθ)[n]x^2."""
    th = np.linalg.norm(w)
    if th < 1e-15:
        return np.eye(3)
    N = capraz(w / th)
    return np.eye(3) + np.sin(th) * N + (1 - np.cos(th)) * N @ N


def log_R(R):
    """Dönme matrisinden eksen-açı vektörü (θ < π için)."""
    th = np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))
    if th < 1e-15:
        return np.zeros(3)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return th * v / (2 * np.sin(th))


def roty(c, s):
    """y ekseni çevresinde dönme; cos ve sin doğrudan verilir."""
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def izdus(K, X):
    """3B nokta (kamera koordinatı) -> piksel."""
    p = K @ X
    return p[:2] / p[2]


# ---------------------------------------------------------------- Bouguet düzeltmesi (sıfırdan)
def bouguet(K1, D1, K2, D2, boyut, R, T):
    """cv2.stereoRectify'ın varsayılanı (STEREO_ZERO_DISPARITY, alpha = -1) sıfırdan.

    Adım 1: R'yi iki yarıya böl: r_r = exp(-log(R)/2). Kamera 1'e r_r^T, kamera 2'ye r_r.
    Adım 2: ortak dönmeden sonra taban çizgisi t = r_r T. t'yi x eksenine çeviren en küçük dönme wR.
    Adım 3: R1 = wR r_r^T, R2 = wR r_r. Yeni odak: iki fy'nin ortalaması.
    Adım 4: ana nokta: dört köşenin düzeltilmiş görüntüsünün ortası, iki kamera için ortalama.
    """
    w, h = boyut
    om = log_R(R)
    r_r = rodrigues(-0.5 * om)
    t = r_r @ T
    idx = 0 if abs(t[0]) > abs(t[1]) else 1          # yatay mı dikey mi stereo
    c = t[idx]
    uu = np.zeros(3)
    uu[idx] = 1.0 if c > 0 else -1.0
    ww = np.cross(t, uu)
    nw = np.linalg.norm(ww)
    if nw > 0:
        ww *= np.arccos(abs(c) / np.linalg.norm(t)) / nw
    wR = rodrigues(ww)
    R1 = wR @ r_r.T
    R2 = wR @ r_r
    t_yeni = R2 @ T
    fc = (K1[idx ^ 1, idx ^ 1] + K2[idx ^ 1, idx ^ 1]) / 2
    koseler = np.array([[0, 0], [w - 1, 0], [0, h - 1], [w - 1, h - 1]], np.float64)
    cc = []
    for K, D, Rk in ((K1, D1, R1), (K2, D2, R2)):
        xn = cv2.undistortPoints(koseler.reshape(-1, 1, 2), K, D).reshape(-1, 2)
        X = Rk @ np.c_[xn, np.ones(4)].T                 # düzeltilmiş ışınlar
        uv = fc * X[:2] / X[2]                           # ana nokta 0 iken piksel
        ort = uv.mean(axis=1)
        cc.append(np.array([(w - 1) / 2 - ort[0], (h - 1) / 2 - ort[1]]))
    cx, cy = (cc[0] + cc[1]) / 2                         # STEREO_ZERO_DISPARITY
    P1 = np.array([[fc, 0, cx, 0], [0, fc, cy, 0], [0, 0, 1, 0]])
    P2 = P1.copy()
    P2[idx, 3] = t_yeni[idx] * fc
    Tx = t_yeni[0]
    Q = np.array([[1, 0, 0, -cx], [0, 1, 0, -cy], [0, 0, 0, fc], [0, 0, -1 / Tx, 0]])
    return dict(R1=R1, R2=R2, P1=P1, P2=P2, Q=Q, r_r=r_r, t=t, ww=ww, wR=wR, t_yeni=t_yeni)


# ================================================================ 1. Elle örnek
print(f"OpenCV {cv2.__version__}, NumPy {np.__version__}")
print("\n=== 1. Elle örnek: içe dönük (toe-in) sentetik çift ===")
f0, B0 = 500.0, 0.2
K0 = np.array([[f0, 0, 320], [0, f0, 240], [0, 0, 1]])
c, s = 0.96, 0.28                                     # alfa = atan(0.28/0.96)
print(f"alfa = {np.degrees(np.arctan2(s, c)):.4f} derece; yakınsama açısı 2*alfa = {2*np.degrees(np.arctan2(s, c)):.4f}")
Rl = roty(c, -s)                                      # dünya -> sol kamera (ekseni +x'e döner)
Rr = roty(c, s)                                       # dünya -> sağ kamera (ekseni -x'e döner)
Cr = np.array([B0, 0, 0])
R0 = Rr @ Rl.T
T0 = -Rr @ Cr
print("R = Rr Rl^T =\n", R0)
print("T = -Rr C_r =", T0)
Xw = np.array([0.5, 0.3, 2.0])
X1 = Rl @ Xw
X2 = Rr @ (Xw - Cr)
print("X1 (sol kamera) =", X1, " X2 (sağ kamera) =", X2)
u1, u2 = izdus(K0, X1), izdus(K0, X2)
print(f"ham pikseller: sol ({u1[0]:.4f}, {u1[1]:.4f}), sağ ({u2[0]:.4f}, {u2[1]:.4f}); dikey fark {u2[1]-u1[1]:.4f} px")
om0 = log_R(R0)
print("log(R) =", om0, f"(açı {np.degrees(np.linalg.norm(om0)):.4f} derece)")
b0 = bouguet(K0, np.zeros(5), K0, np.zeros(5), (640, 480), R0, T0)
print("r_r =\n", b0["r_r"])
print("t = r_r T =", b0["t"] + 0.0, " ww =", b0["ww"] + 0.0)
print("R1 =\n", b0["R1"], "\nR2 =\n", b0["R2"])
H1 = K0 @ b0["R1"] @ np.linalg.inv(K0)
H2 = K0 @ b0["R2"] @ np.linalg.inv(K0)
p1 = H1 @ np.r_[u1, 1]
p2 = H2 @ np.r_[u2, 1]
p1, p2 = p1[:2] / p1[2], p2[:2] / p2[2]
print(f"H = K R_i K^-1 ile düzeltilmiş: sol ({p1[0]:.4f}, {p1[1]:.4f}), sağ ({p2[0]:.4f}, {p2[1]:.4f})")
d0 = p1[0] - p2[0]
print(f"disparite d = {d0:.4f} px; Z = fB/d = {f0*B0/d0:.4f} m (gerçek Z = {Xw[2]})")
dd = 0.25
print(f"Δd = {dd}: ΔZ ≈ Z^2 Δd/(fB) = {Xw[2]**2*dd/(f0*B0):.5f} m; tam: fB/(d-Δd) - Z = {f0*B0/(d0-dd)-Xw[2]:.5f} m")
R1c, R2c, P1c, P2c, Qc, _, _ = cv2.stereoRectify(K0, np.zeros(5), K0, np.zeros(5), (640, 480), R0, T0.reshape(3, 1))
print(f"cv2.stereoRectify ile fark: R1 {np.abs(R1c-b0['R1']).max():.2e}, R2 {np.abs(R2c-b0['R2']).max():.2e}, "
      f"P1 {np.abs(P1c-b0['P1']).max():.2e}, P2 {np.abs(P2c-b0['P2']).max():.2e}")
print("cv2 P1 =\n", P1c, "\ncv2 P2[0,3] =", P2c[0, 3], " (= -fB)")

# ================================================================ 2. Gerçek çift, stereo kalibrasyon
print("\n=== 2. Gerçek çift: köşeler, tek tek kalibrasyon, stereoCalibrate ===")
obj = np.zeros((DESEN[0] * DESEN[1], 3), np.float32)
obj[:, :2] = np.mgrid[0:DESEN[0], 0:DESEN[1]].T.reshape(-1, 2) * KARE
ol, il, ir, gl, gr = [], [], [], [], []
kriter = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)
for k in CIFTLER:
    a = cv2.imread(str(veri_yolu(f"left{k}.jpg")), cv2.IMREAD_GRAYSCALE)
    b = cv2.imread(str(veri_yolu(f"right{k}.jpg")), cv2.IMREAD_GRAYSCALE)
    oka, ca = cv2.findChessboardCorners(a, DESEN)
    okb, cb = cv2.findChessboardCorners(b, DESEN)
    if not (oka and okb):
        print(f"  çift {k}: köşe bulunamadı, atlandı")
        continue
    ca = cv2.cornerSubPix(a, ca, (11, 11), (-1, -1), kriter)
    cb = cv2.cornerSubPix(b, cb, (11, 11), (-1, -1), kriter)
    ol.append(obj); il.append(ca); ir.append(cb); gl.append(a); gr.append(b)
boyut = (gl[0].shape[1], gl[0].shape[0])
print(f"{len(ol)} çift kullanıldı, görüntü {boyut[0]}x{boyut[1]}, çift başına {len(obj)} köşe")
rms1, K1, D1, _, _ = cv2.calibrateCamera(ol, il, boyut, None, None)
rms2, K2, D2, _, _ = cv2.calibrateCamera(ol, ir, boyut, None, None)
print(f"tek tek RMS: sol {rms1:.4f} px, sağ {rms2:.4f} px")
print(f"K1: fx {K1[0,0]:.2f}, fy {K1[1,1]:.2f}, cx {K1[0,2]:.2f}, cy {K1[1,2]:.2f}")
print(f"K2: fx {K2[0,0]:.2f}, fy {K2[1,1]:.2f}, cx {K2[0,2]:.2f}, cy {K2[1,2]:.2f}")
skr = (cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 100, 1e-6)
sabit = cv2.stereoCalibrateExtended(ol, il, ir, K1, D1, K2, D2, boyut, np.eye(3), np.zeros(3),
                                    flags=cv2.CALIB_FIX_INTRINSIC, criteria=skr)
rmsS, _, _, _, _, R, T, E, F, rv, tv, pve = sabit
T = T.ravel()
print(f"stereoCalibrate (CALIB_FIX_INTRINSIC): RMS {rmsS:.4f} px")
print(f"  R açısı {np.degrees(np.linalg.norm(log_R(R))):.4f} derece, eksen-açı {log_R(R)}")
print(f"  T = {T} mm, taban çizgisi |T| = {np.linalg.norm(T):.3f} mm")
# RMS'i elle yeniden hesapla: sağ kameranın pozu (R R_i, R t_i + T)
top, n = 0.0, 0
for i in range(len(ol)):
    Ri = cv2.Rodrigues(rv[i])[0]
    pl = cv2.projectPoints(ol[i], rv[i], tv[i], K1, D1)[0]
    pr = cv2.projectPoints(ol[i], cv2.Rodrigues(R @ Ri)[0], R @ tv[i] + T.reshape(3, 1), K2, D2)[0]
    top += np.sum((pl.reshape(-1, 2) - il[i].reshape(-1, 2)) ** 2)   # OpenCV 5: köşeler (54, 2)
    top += np.sum((pr.reshape(-1, 2) - ir[i].reshape(-1, 2)) ** 2)
    n += 2 * len(ol[i])
print(f"  elle RMS = sqrt(toplam kare / (2 x {n//2} nokta)) = {np.sqrt(top / n):.4f} px")
print(f"  çift başına RMS (sol, sağ) en büyük: {pve.max(axis=0)}")
ortak = cv2.stereoCalibrate(ol, il, ir, K1.copy(), D1.copy(), K2.copy(), D2.copy(), boyut,
                            flags=cv2.CALIB_USE_INTRINSIC_GUESS, criteria=skr)
print(f"stereoCalibrate (ortak, CALIB_USE_INTRINSIC_GUESS): RMS {ortak[0]:.4f} px, "
      f"|T| = {np.linalg.norm(ortak[6]):.3f} mm, fx1 {ortak[1][0,0]:.2f}")
# E ve F'nin tanımı: E = [T]x R, F = K2^-T E K1^-1 (SZ 7.11, 7.29)
E_el = capraz(T) @ R
F_el = np.linalg.inv(K2).T @ E_el @ np.linalg.inv(K1)
print(f"E = [T]x R farkı {np.abs(E_el/np.linalg.norm(E_el) - E/np.linalg.norm(E)).max():.2e}; "
      f"F farkı {np.abs(F_el/F_el[2,2] - F/F[2,2]).max():.2e}")

# ================================================================ 3. Bouguet sıfırdan, alpha ve ROI
print("\n=== 3. Bouguet düzeltmesi: sıfırdan ve cv2.stereoRectify ===")
bg = bouguet(K1, D1, K2, D2, boyut, R, T)
R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(K1, D1, K2, D2, boyut, R, T.reshape(3, 1))
print(f"ortak dönme r_r açısı {np.degrees(np.linalg.norm(log_R(bg['r_r']))):.4f} derece; t = r_r T = {bg['t']}")
print(f"ek dönme wR açısı {np.degrees(np.linalg.norm(bg['ww'])):.4f} derece; t_yeni = R2 T = {bg['t_yeni']}")
for ad in ("R1", "R2", "P1", "P2", "Q"):
    print(f"  {ad} farkı (sıfırdan - OpenCV): {np.abs(bg[ad] - locals()[ad]).max():.2e}")
print("P1 =\n", P1, "\nP2 =\n", P2, "\nQ =\n", Q)
f, Bm = P1[0, 0], -P2[0, 3] / P1[0, 0]
print(f"düzeltilmiş odak f = {f:.3f} px, taban çizgisi B = -P2[0,3]/f = {Bm:.3f} mm")
for al in (-1, 0, 1):
    _, _, Pa, _, _, ra, rb = cv2.stereoRectify(K1, D1, K2, D2, boyut, R, T.reshape(3, 1), alpha=al)
    print(f"  alpha = {al:>2}: f = {Pa[0,0]:7.2f}, ROI1 = {ra}, ROI2 = {rb}, "
          f"ROI1 alanı %{100*ra[2]*ra[3]/(boyut[0]*boyut[1]):.1f}")

# ================================================================ 4. remap hattı ve epipolar doğrular
print("\n=== 4. remap hattı: haritayı bir kez kur, her karede remap ===")
t0 = time.perf_counter()
m1x, m1y = cv2.initUndistortRectifyMap(K1, D1, R1, P1, boyut, cv2.CV_16SC2)
m2x, m2y = cv2.initUndistortRectifyMap(K2, D2, R2, P2, boyut, cv2.CV_16SC2)
t_harita = (time.perf_counter() - t0) * 1e3
sureler = []
for i in range(60):
    t0 = time.perf_counter()
    dl = cv2.remap(gl[0], m1x, m1y, cv2.INTER_LINEAR)
    dr = cv2.remap(gr[0], m2x, m2y, cv2.INTER_LINEAR)
    if i >= 10:                                       # ilk 10 ısınma
        sureler.append((time.perf_counter() - t0) * 1e3)
print(f"iki harita kurulumu {t_harita:.1f} ms (bir kez); iki remap medyan {np.median(sureler):.3f} ms/çift")
# Ham çiftte epipolar doğruların eğimi: l2 = F x1
x1 = np.vstack([c.reshape(-1, 2) for c in il])
l2 = (F @ np.c_[x1, np.ones(len(x1))].T).T
aci = np.degrees(np.arctan(-l2[:, 0] / l2[:, 1]))    # ax + by + c = 0 doğrusunun yataya açısı
print(f"ham çift: epipolar doğrunun yataya açısı {aci.min():+.2f} .. {aci.max():+.2f} derece")
# Düzeltilmiş kameraların F'si: F = [e2]x P2 P1^+
e2 = P2 @ np.array([0, 0, 0, 1.0])                    # kamera 1 merkezinin görüntü 2'deki izdüşümü
Fd = capraz(e2) @ P2 @ np.linalg.pinv(P1)
Fd = Fd / np.abs(Fd).max()
print("düzeltilmiş F (en büyük elemana bölünmüş) =\n", Fd)
print("epipol e2 =", e2, "(üçüncü bileşen 0: sonsuzdaki nokta, x yönünde)")

# ================================================================ 5. satır hizalaması denetimi
print("\n=== 5. Satır hizalaması: düzeltilmiş görüntülerde köşe bul, |Δy| ===")


def satir_hatasi(Ra, Rb, Pa, Pb):
    """Her çifti remap ile düzelt, köşeleri yeniden bul; sağ-sol y farklarını döndür."""
    ma = cv2.initUndistortRectifyMap(K1, D1, Ra, Pa, boyut, cv2.CV_16SC2)
    mb = cv2.initUndistortRectifyMap(K2, D2, Rb, Pb, boyut, cv2.CV_16SC2)
    farklar = []
    for a, b in zip(gl, gr):
        ra_ = cv2.remap(a, *ma, cv2.INTER_LINEAR)
        rb_ = cv2.remap(b, *mb, cv2.INTER_LINEAR)
        oka, ca = cv2.findChessboardCorners(ra_, DESEN)
        okb, cb = cv2.findChessboardCorners(rb_, DESEN)
        if oka and okb:
            ca = cv2.cornerSubPix(ra_, ca, (11, 11), (-1, -1), kriter).reshape(-1, 2)
            cb = cv2.cornerSubPix(rb_, cb, (11, 11), (-1, -1), kriter).reshape(-1, 2)
            farklar.append(cb[:, 1] - ca[:, 1])
    return np.concatenate(farklar), len(farklar)


ham = np.concatenate([b.reshape(-1, 2)[:, 1] - a.reshape(-1, 2)[:, 1] for a, b in zip(il, ir)])
dy, nc = satir_hatasi(R1, R2, P1, P2)
print(f"ham çift:        ortalama |Δy| {np.abs(ham).mean():7.3f} px, en büyük {np.abs(ham).max():7.3f} px")
print(f"düzeltilmiş ({nc} çift): ortalama |Δy| {np.abs(dy).mean():.3f} px, RMS {np.sqrt(np.mean(dy**2)):.3f} px, "
      f"en büyük {np.abs(dy).max():.3f} px, ortalama Δy {dy.mean():+.3f} px")
print(f"eşik: RMS < 0.5 px -> {'GEÇTİ' if np.sqrt(np.mean(dy**2)) < 0.5 else 'KALDI'}")
# Aynı denetim görüntüsüz: ham köşeleri undistortPoints(R=R_i, P=P_i) ile doğrudan taşı
dyn = np.concatenate([cv2.undistortPoints(b, K2, D2, R=R2, P=P2).reshape(-1, 2)[:, 1]
                      - cv2.undistortPoints(a, K1, D1, R=R1, P=P1).reshape(-1, 2)[:, 1] for a, b in zip(il, ir)])
print(f"noktalarla (remap'siz): ortalama |Δy| {np.abs(dyn).mean():.3f} px, RMS {np.sqrt(np.mean(dyn**2)):.3f} px, "
      f"en büyük {np.abs(dyn).max():.3f} px")
# Duyarlılık: R'ye x ekseni çevresinde 0.1 derece hata ekle, düzeltmeyi yeniden kur
dyler = {}
for derece in (0.1, 0.5):
    Rh = rodrigues(np.array([np.radians(derece), 0, 0])) @ R
    Ra, Rb, Pa, Pb, _, _, _ = cv2.stereoRectify(K1, D1, K2, D2, boyut, Rh, T.reshape(3, 1))
    dyh, _ = satir_hatasi(Ra, Rb, Pa, Pb)
    dyler[derece] = dyh
    print(f"R'de x çevresinde {derece} derece hata: ortalama Δy {dyh.mean():+.3f} px, "
          f"RMS {np.sqrt(np.mean(dyh**2)):.3f} px; kuramsal f*θ = {f*np.radians(derece):.3f} px")

# ================================================================ 6. Q ile 3B ve bilinen uzaklık
print("\n=== 6. Q ile 3B: bilinen 25 mm kare kenarı ===")
aralik, zfark = [], []
for a, b in zip(il, ir):
    pa = cv2.undistortPoints(a, K1, D1, R=R1, P=P1).reshape(-1, 2)
    pb = cv2.undistortPoints(b, K2, D2, R=R2, P=P2).reshape(-1, 2)
    d = pa[:, 0] - pb[:, 0]
    X4 = (Q @ np.c_[pa, d, np.ones(len(d))].T).T
    X3 = X4[:, :3] / X4[:, 3:]
    zfark.append(X3[:, 2] - f * Bm / d)
    G = X3.reshape(DESEN[1], DESEN[0], 3)
    aralik.append(np.linalg.norm(np.diff(G, axis=1), axis=2).ravel())
    aralik.append(np.linalg.norm(np.diff(G, axis=0), axis=2).ravel())
aralik = np.concatenate(aralik)
print(f"komşu köşe uzaklığı: ortalama {aralik.mean():.3f} mm, std {aralik.std():.3f} mm (bilinen {KARE} mm); "
      f"bağıl hata %{100*abs(aralik.mean()-KARE)/KARE:.2f}")
print(f"Q ile Z ve fB/d farkı en çok {np.abs(np.concatenate(zfark)).max():.2e} mm")
pa = cv2.undistortPoints(il[0], K1, D1, R=R1, P=P1).reshape(-1, 2)
pb = cv2.undistortPoints(ir[0], K2, D2, R=R2, P=P2).reshape(-1, 2)
d1 = pa[:, 0] - pb[:, 0]
print(f"çift 01: disparite {d1.min():.2f} .. {d1.max():.2f} px, Z {f*Bm/d1.max():.1f} .. {f*Bm/d1.min():.1f} mm")
# reprojectImageTo3D ile aynı Q: tek pikselli disparite görüntüsünde dene
dimg = np.zeros((480, 640), np.float32)
x0, y0 = int(round(pa[0, 0])), int(round(pa[0, 1]))
dimg[y0, x0] = d1[0]
X_r3 = cv2.reprojectImageTo3D(dimg, Q)[y0, x0]
X_q = Q @ np.array([x0, y0, d1[0], 1.0])
print(f"reprojectImageTo3D ({x0},{y0}) = {X_r3}, elle Q = {X_q[:3]/X_q[3]}")

# ================================================================ 7. derinlik hatası ve arama aralığı
print("\n=== 7. Derinlik hatası: ΔZ ≈ Z^2 Δd / (f B) ===")
dd = 0.25
print(f"f = {f:.1f} px, Δd = {dd} px. Tablo: ΔZ (cm)")
B_lis = [50, 120, 200, 300]
Z_lis = [1, 2, 5, 10, 20]
print("  B (mm) | " + " | ".join(f"Z={z:>2} m" for z in Z_lis))
tablo = np.zeros((len(B_lis), len(Z_lis)))
for i, Bb in enumerate(B_lis):
    for j, Z in enumerate(Z_lis):
        tablo[i, j] = (Z * 1000) ** 2 * dd / (f * Bb) / 10
    print(f"  {Bb:>6} | " + " | ".join(f"{v:7.2f}" for v in tablo[i]))
# yaklaşık formül ile tam formül, ve Monte Carlo
Bb, Z = 120.0, 5000.0
d_ = f * Bb / Z
tam = f * Bb / (d_ - dd) - Z
print(f"B = 120 mm, Z = 5 m: d = {d_:.3f} px, yaklaşık ΔZ {Z**2*dd/(f*Bb):.1f} mm, tam (d-Δd) {tam:.1f} mm")
gur = rng.normal(0, dd, 200000)
Zs = f * Bb / (d_ + gur)
print(f"Monte Carlo (σ_d = {dd} px, 200000 örnek): std(Z) {Zs.std():.1f} mm, formül {Z**2*dd/(f*Bb):.1f} mm; "
      f"ortalama Z {Zs.mean():.1f} mm (yanlılık {Zs.mean()-Z:+.1f} mm)")
print("En büyük disparite ve numDisparities (16'nın katı):")
for Bb in B_lis:
    for Zmin in (0.5, 1.0):
        dmax = f * Bb / (Zmin * 1000)
        nd = int(np.ceil(dmax / 16) * 16)
        print(f"  B = {Bb:>3} mm, Z_min = {Zmin} m: d_max = {dmax:6.1f} px -> numDisparities = {nd}")

# ================================================================ 8. eş zamanlama
print("\n=== 8. Eş zamanlama: zaman farkı -> disparite ve derinlik hatası ===")
Bb, Z, v, vy = 120.0, 5000.0, 1500.0, 500.0           # mm, mm, mm/s yatay, mm/s dikey
d_ = f * Bb / Z
print(f"B = {Bb:.0f} mm, Z = {Z/1000:.0f} m, d = {d_:.3f} px; nesne yatay {v/1000} m/s, dikey {vy/1000} m/s")
for dt_ms in (0, 1, 5, 10, 20, 40):
    dt = dt_ms / 1000
    Dd = f * v * dt / Z                              # sağ kare dt geç: nesne +x'e kaydı
    dm = d_ - Dd
    Zm = f * Bb / dm if dm > 0 else np.inf
    print(f"  Δt = {dt_ms:>2} ms: Δd = {Dd:6.3f} px, Δy = {f*vy*dt/Z:5.3f} px, Z ölçülen {Zm/1000:7.3f} m, "
          f"bağıl hata %{100*(Zm-Z)/Z:6.1f} (doğrusal yaklaşık %{100*v*dt/Bb:5.1f})")
# IP kamera: iki 25 FPS akış, B kamerası 13 ms faz farkıyla çeker, ağ gecikmesi titrer, B 1 kare düşürür
N, per = 400, 40.0
ta = np.arange(N) * per
tb = 13.0 + np.arange(N) * per
tb = np.delete(tb, 150)                              # B akışında 150. kare kayboldu
var_a = ta + 60 + rng.exponential(15, len(ta))        # varış zamanı (ms): taban gecikme + titreşim
var_b = tb + 60 + rng.exponential(15, len(tb))
var_a, var_b = np.maximum.accumulate(var_a), np.maximum.accumulate(var_b)   # akış sırası korunur
m = min(len(ta), len(tb))
sira = np.abs(ta[:m] - tb[:m])                       # strateji 1: sıra numarasıyla eşle
j = np.abs(var_b[None, :] - var_a[:, None]).argmin(axis=1)
varis = np.abs(ta - tb[j])                           # strateji 2: en yakın varış zamanı
j = np.abs(tb[None, :] - ta[:, None]).argmin(axis=1)
damga = np.abs(ta - tb[j])                           # strateji 3: en yakın çekim zaman damgası
kabul = damga <= 20
for ad, x in (("sıra numarası", sira), ("varış zamanı", varis), ("zaman damgası", damga)):
    print(f"  {ad:>14}: ortalama |Δt| {x.mean():6.2f} ms, |Δt| > 20 ms olan çift %{100*np.mean(x>20):5.1f}")
print(f"  zaman damgası + 20 ms eşiği: {kabul.sum()}/{N} çift kabul, kabul edilenlerde en büyük |Δt| {damga[kabul].max():.1f} ms")

# ================================================================ 9. kalibrasyonsuz düzeltme
print("\n=== 9. Kalibrasyonsuz düzeltme: Hartley, stereoRectifyUncalibrated ===")
x1 = np.vstack([c.reshape(-1, 2) for c in il]).astype(np.float64)
x2 = np.vstack([c.reshape(-1, 2) for c in ir]).astype(np.float64)
x1u = cv2.undistortPoints(x1.reshape(-1, 1, 2), K1, D1, P=K1).reshape(-1, 2)
x2u = cv2.undistortPoints(x2.reshape(-1, 1, 2), K2, D2, P=K2).reshape(-1, 2)
sonuc_h = {}
for ad, a, b in (("ham noktalar", x1, x2), ("bozulması giderilmiş", x1u, x2u)):
    Fh, _ = cv2.findFundamentalMat(a, b, cv2.FM_8POINT)
    ok, Ha, Hb = cv2.stereoRectifyUncalibrated(a, b, Fh, boyut)
    ya = cv2.perspectiveTransform(a.reshape(-1, 1, 2), Ha).reshape(-1, 2)
    yb = cv2.perspectiveTransform(b.reshape(-1, 1, 2), Hb).reshape(-1, 2)
    fark = yb[:, 1] - ya[:, 1]
    sonuc_h[ad] = (Ha, Hb, fark)
    # epipolar uzaklık: x2'nin l2 = F x1 doğrusuna uzaklığı (piksel)
    l = (Fh @ np.c_[a, np.ones(len(a))].T).T
    art = np.abs(np.sum(l * np.c_[b, np.ones(len(b))], axis=1)) / np.hypot(l[:, 0], l[:, 1])
    print(f"  {ad}: epipolar uzaklık ortalama {art.mean():.3f} px; düzeltme sonrası ortalama |Δy| "
          f"{np.abs(fark).mean():.3f} px, RMS {np.sqrt(np.mean(fark**2)):.3f} px, en büyük {np.abs(fark).max():.3f} px")
Ha, Hb, _ = sonuc_h["bozulması giderilmiş"]
print("  H1 =\n", Ha / Ha[2, 2], "\n  H2 =\n", Hb / Hb[2, 2])
# H'nin düzeltilmiş görüntüde x yönünde ölçeği: sol üst ve sağ üst köşe arası
kos = np.array([[[0, 0]], [[639, 0]], [[0, 479]], [[639, 479]]], np.float64)
ka = cv2.perspectiveTransform(kos, Ha).reshape(-1, 2)
print(f"  H1 köşe görüntüleri (x, y): {np.round(ka, 1).tolist()}")
# aloeL/R: zaten düzeltilmiş çift; SIFT eşleşmelerinde Δy
al = cv2.imread(str(veri_yolu("aloeL.jpg")), cv2.IMREAD_GRAYSCALE)
ar = cv2.imread(str(veri_yolu("aloeR.jpg")), cv2.IMREAD_GRAYSCALE)
sift = cv2.SIFT_create(2000)
ka_, da_ = sift.detectAndCompute(al, None)
kb_, db_ = sift.detectAndCompute(ar, None)
es = cv2.BFMatcher().knnMatch(da_, db_, k=2)
for oran in (0.7, 0.5):                               # yaprak dokusu tekrarlı: oran testi sıkı olmalı
    iyi = [m for m, n in es if m.distance < oran * n.distance]
    pa_ = np.array([ka_[m.queryIdx].pt for m in iyi])
    pb_ = np.array([kb_[m.trainIdx].pt for m in iyi])
    dya = pb_[:, 1] - pa_[:, 1]
    dxa = pa_[:, 0] - pb_[:, 0]
    sat = np.abs(dya) < 1                             # satır kısıtını sağlayan eşleşmeler
    print(f"aloe {al.shape[1]}x{al.shape[0]}, oran {oran}: {len(iyi)} eşleşme, Δy medyan {np.median(dya):+.3f} px, "
          f"|Δy| < 1 px olan %{100*sat.mean():.1f}; bunlarda disparite %5-%95: "
          f"{np.percentile(dxa[sat],5):.1f} .. {np.percentile(dxa[sat],95):.1f} px, d < 0 olan {np.sum(dxa[sat]<0)}")

# ================================================================ şekiller
dl = cv2.remap(gl[0], m1x, m1y, cv2.INTER_LINEAR)
dr = cv2.remap(gr[0], m2x, m2y, cv2.INTER_LINEAR)
ul = cv2.warpPerspective(cv2.undistort(gl[0], K1, D1), Ha, boyut)
ur = cv2.warpPerspective(cv2.undistort(gr[0], K2, D2), Hb, boyut)
fig, ax = plt.subplots(3, 2, figsize=(10, 11))
for a_, im, bas in ((ax[0, 0], gl[0], "ham sol"), (ax[0, 1], gr[0], "ham sağ"),
                    (ax[1, 0], dl, "Bouguet düzeltilmiş sol"), (ax[1, 1], dr, "Bouguet düzeltilmiş sağ"),
                    (ax[2, 0], ul, "Hartley (kalibrasyonsuz) sol"), (ax[2, 1], ur, "Hartley (kalibrasyonsuz) sağ")):
    a_.imshow(im, cmap="gray")
    for yy in range(40, 480, 40):
        a_.axhline(yy, color="C1", lw=0.7)
    a_.set_title(bas); a_.axis("off")
x, y, w_, h_ = roi1
ax[1, 0].add_patch(plt.Rectangle((x, y), w_, h_, fill=False, ec="C2", lw=1.2))
x, y, w_, h_ = roi2
ax[1, 1].add_patch(plt.Rectangle((x, y), w_, h_, fill=False, ec="C2", lw=1.2))
fig.tight_layout(); fig.savefig(CIKTI / "0018_duzeltme.png", dpi=90); plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
ax[0].hist(ham, bins=60, color="0.6", label="ham")
ax[0].set_xlabel("Δy = y_sağ - y_sol (px)"); ax[0].set_ylabel("köşe sayısı"); ax[0].set_title("ham çift")
kut = np.linspace(-2, 2, 81)
ax[1].hist(dy, bins=kut, alpha=0.8, label="Bouguet")
ax[1].hist(dyler[0.1], bins=kut, alpha=0.6, label="R'de 0,1° hata")
ax[1].hist(sonuc_h["bozulması giderilmiş"][2], bins=kut, alpha=0.6, label="Hartley")
ax[1].set_xlabel("Δy (px)"); ax[1].set_title("düzeltilmiş"); ax[1].legend()
fig.tight_layout(); fig.savefig(CIKTI / "0018_satir_hatasi.png", dpi=100); plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
Zg = np.linspace(0.5, 20, 200)
for Bb in B_lis:
    ax[0].plot(Zg, (Zg * 1000) ** 2 * 0.25 / (f * Bb) / 10, label=f"B = {Bb} mm")
ax[0].set_xscale("log"); ax[0].set_yscale("log"); ax[0].set_xlabel("Z (m), log"); ax[0].set_ylabel("ΔZ (cm), Δd = 0,25 px")
ax[0].grid(alpha=0.3); ax[0].legend(); ax[0].set_title("derinlik hatası")
dtg = np.linspace(0, 60, 200)
for Bb in (60, 120, 300):
    dm = f * Bb / 5000 - f * 1500 * dtg / 1000 / 5000
    ax[1].plot(dtg, np.where(dm > 0, 100 * (f * Bb / np.maximum(dm, 1e-9) - 5000) / 5000, np.nan),
               label=f"B = {Bb} mm")
ax[1].set_ylim(0, 200); ax[1].set_xlabel("Δt (ms)"); ax[1].set_ylabel("bağıl derinlik hatası (%)")
ax[1].set_title("eş zamanlama: Z = 5 m, 1,5 m/s yatay"); ax[1].grid(alpha=0.3); ax[1].legend()
fig.tight_layout(); fig.savefig(CIKTI / "0018_derinlik_hatasi.png", dpi=100); plt.close(fig)
print("\nPNG: 0018_duzeltme.png, 0018_satir_hatasi.png, 0018_derinlik_hatasi.png")
