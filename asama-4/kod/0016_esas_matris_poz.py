"""Ders 0016 — Esas matris ve göreli poz.

Bölümler:
  1. Elle örnek: E = [t]x R, tekil değerler, E'nin SVD'si, W ile dört (R, t), kiralite; E = K'^T F K
  2. Özellikler: (|t|, |t|, 0) tekil değerleri, kübik kısıt, ölçek belirsizliği
  3. NumPy ile E ayrıştırması: det düzeltmesi, dört çözüm, kiralite ile seçim; OpenCV ile karşılaştırma
  4. Beş nokta ve RANSAC: aday sayısı, yineleme sayısı, findEssentialMat + recoverPose (gürültü + aykırı değer)
  5. Eşik: piksel eşiği ve normalleştirilmiş koordinatlarda eşik (1/f)
  6. Küçük taban çizgisi: dönme-öteleme karışması (iki görüş alanı)
  7. Tek kameralı video (sentetik yörünge): ardışık karelerden poz, ölçek belirsizliği;
     vtest.avi denetimi (sabit kamera: t = 0, E tanımsız)
  8. Gerçek kare dizisi (left01..14): düzlem sahne uyarısı
Bu derste kamera videosu yerine sentetik yörünge ve OpenCV örnek görüntüleri kullanılır.
OpenCV örnek videosu vtest.avi sabit kamerayla çekilmiştir; 7. bölüm bunu ölçer.
Yalnız CPU, yaklaşık 20 saniye. Tohum sabit.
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
np.set_printoptions(precision=4, suppress=True)
cv2.setRNGSeed(0)                          # güvence için; klasik RANSAC ve LMEDS zaten belirlenimci
ADRES = "https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/"
W = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])   # z çevresinde +90 derece dönme


def baslik(metin):
    print(f"\n=== {metin} ===")


def veri_yolu(ad):
    """Örnek dosyanın yolunu döndürür; yoksa indirme adresini yazar ve çıkar."""
    yol = VERI / ad
    if not yol.exists():
        print(f"{yol} yok. İndir: {ADRES}{ad}")
        sys.exit(1)
    return str(yol)


# ---------------------------------------------------------------- temel araçlar
def capraz(t):
    """[t]x: capraz(t) @ v = t x v (SZ (2.32))."""
    return np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])


def rodrigues(w):
    """Eksen-açı vektöründen dönme matrisi (SZ (2.34))."""
    return cv2.Rodrigues(np.asarray(w, float).reshape(3, 1))[0]


def aci_R(Ra, Rb):
    """İki dönme arasındaki açı (derece): Ra Rb^T'nin dönme açısı."""
    c = (np.trace(Ra @ Rb.T) - 1) / 2
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def aci_t(a, b):
    """İki yön arasındaki açı (derece)."""
    c = a @ b / np.linalg.norm(a) / np.linalg.norm(b)
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def homojen(x):
    """N x 2 -> N x 3 (son bileşen 1)."""
    return np.c_[x, np.ones(len(x))]


def esas_ayristir(E):
    """E -> dört (R, t) adayı. det(U) ve det(V) +1 yapılır; t = ±u3 (birim)."""
    U, s, Vt = np.linalg.svd(E)
    if np.linalg.det(U) < 0:               # üçüncü sütunu çevir: E değişmez (s3 = 0)
        U[:, 2] *= -1
    if np.linalg.det(Vt) < 0:
        Vt[2, :] *= -1
    Ra, Rb = U @ W @ Vt, U @ W.T @ Vt
    u3 = U[:, 2]
    return [(Ra, u3), (Ra, -u3), (Rb, u3), (Rb, -u3)]


def derinlikler(R, t, x1, x2):
    """d2 x2 = d1 R x1 + t eşitliğinden iki derinlik (x1, x2 homojen, N x 3).
    x2 ile çapraz çarpım d2'yi, R x1 ile çapraz çarpım d1'i yok eder."""
    Rx1 = x1 @ R.T
    a = np.cross(x2, Rx1)                  # d1 (x2 x R x1) = -(x2 x t)
    b = np.cross(x2, t)
    d1 = -np.sum(a * b, 1) / np.sum(a * a, 1)
    c = np.cross(Rx1, x2)                  # d2 (R x1 x x2) = R x1 x t
    e = np.cross(Rx1, t)
    d2 = np.sum(c * e, 1) / np.sum(c * c, 1)
    return d1, d2


def kiralite_sec(E, x1, x2):
    """Dört adaydan iki kameranın önünde en çok nokta bırakanı seçer."""
    adaylar = esas_ayristir(E)
    sayim = []
    for R, t in adaylar:
        d1, d2 = derinlikler(R, t, x1, x2)
        sayim.append(int(np.sum((d1 > 0) & (d2 > 0))))
    k = int(np.argmax(sayim))
    return adaylar[k][0], adaylar[k][1], sayim, k


def goreli_poz(a1, a2, Kx, esik=1.0, yontem=cv2.USAC_MAGSAC, uzak=50.0):
    """findEssentialMat -> recoverPose. a1, a2: piksel (N x 2); esik piksel cinsinden.
    uzak: recoverPose'un distanceThresh'i (|t| = 1 biriminde; varsayılanı 50).
    Dönüş: R, birim t, RANSAC iç değer maskesi, kiraliteyi geçen nokta sayısı."""
    E, mk = cv2.findEssentialMat(a1, a2, Kx, yontem, 0.999, esik)
    E = E[:3]                              # tam 5 noktada çözücünün bütün kökleri alt alta döner; yalnız ilki alınır
    n, R, t, _, _ = cv2.recoverPose(E, a1, a2, Kx, distanceThresh=uzak, mask=mk.copy())
    return R, t.ravel(), mk.ravel().astype(bool), n


def yineleme_sayisi(p, w, s):
    """N = ln(1-p) / ln(1-w^s), yukarı yuvarlanır (Ders 0011; SZ (6.30))."""
    return int(np.ceil(np.log(1 - p) / np.log(1 - w ** s)))


def sahne(rng, n, zmin=4.0, zmax=8.0, gx=2.0, gy=1.5):
    """Kamera 1 koordinatlarında rastgele 3B noktalar."""
    return np.c_[rng.uniform(-gx, gx, n), rng.uniform(-gy, gy, n), rng.uniform(zmin, zmax, n)]


def izdus(K, X):
    """3B noktaları piksele izdüşür (N x 2)."""
    x = X @ K.T
    return x[:, :2] / x[:, 2:]


# K: OpenCV örneği left_intrinsics.yml (640 x 480) ile aynı değerler
K = np.array([[535.9157, 0, 342.2832], [0, 535.9157, 235.5708], [0, 0, 1]])

# =====================================================================
baslik("1. Elle örnek")
c, s = 0.8, 0.6
R0 = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])    # y çevresinde dönme, cos = 0,8
t0 = np.array([1.0, 0, 0])
E0 = capraz(t0) @ R0
print("[t]x =\n", capraz(t0) + 0.0)       # + 0.0: "-0." yazımını önler
print("E = [t]x R =\n", E0)
print("E E^T =\n", E0 @ E0.T)
print("tekil değerler:", np.linalg.svd(E0, compute_uv=False))
U0 = np.array([[0.0, 0, 1], [1, 0, 0], [0, 1, 0]])   # [e2 e3 e1]
r2, r3 = E0[1], E0[2]                                # E'nin 2. ve 3. satırı
V0 = np.c_[r2, r3, np.cross(r2, r3)]                 # v3 = r2 x r3
print("elle U =\n", U0, "\nelle V =\n", V0 + 0.0, "\ndet U =", np.linalg.det(U0), " det V =", np.linalg.det(V0))
print("U diag(1,1,0) V^T - E = ", np.abs(U0 @ np.diag([1, 1, 0]) @ V0.T - E0).max())
Ra0, Rb0 = U0 @ W @ V0.T, U0 @ W.T @ V0.T
print("R_a = U W V^T =\n", Ra0, "\nR_b = U W^T V^T =\n", Rb0)
X0 = np.array([0.0, 0, 5])
x1_0 = X0 / X0[2]
X0b = R0 @ X0 + t0
x2_0 = X0b / X0b[2]
print("X =", X0, " x =", x1_0, " X' = R X + t =", X0b, " x' =", x2_0)
print("x'^T E x =", x2_0 @ E0 @ x1_0)
for ad, (R, t) in zip(["(R_a, +u3)", "(R_a, -u3)", "(R_b, +u3)", "(R_b, -u3)"],
                      [(Ra0, U0[:, 2]), (Ra0, -U0[:, 2]), (Rb0, U0[:, 2]), (Rb0, -U0[:, 2])]):
    d1, d2 = derinlikler(R, t, x1_0[None], x2_0[None])
    print(f"  {ad}: d = {d1[0]: .4f}, d' = {d2[0]: .4f}")
Kk = np.array([[2.0, 0, 1], [0, 2, 1], [0, 0, 1]])
F0 = np.linalg.inv(Kk).T @ E0 @ np.linalg.inv(Kk)
p1, p2 = Kk @ x1_0, Kk @ x2_0
print("K =\n", Kk, "\nF = K'^-T E K^-1 =\n", F0)
print("piksel: x =", p1, " x' =", p2, " x'^T F x =", p2 @ F0 @ p1)
print("K'^T F K - E =", np.abs(Kk.T @ F0 @ Kk - E0).max())

# =====================================================================
baslik("2. Özellikler: tekil değerler, kübik kısıt, ölçek")
rng = np.random.default_rng(0)
for i in range(3):
    R = rodrigues(rng.normal(size=3))
    t = rng.normal(size=3) * rng.uniform(0.5, 3)
    E = capraz(t) @ R
    sv = np.linalg.svd(E, compute_uv=False)
    kub = 2 * E @ E.T @ E - np.trace(E @ E.T) * E
    print(f"|t| = {np.linalg.norm(t):.4f}  tekil = {sv}  det E = {np.linalg.det(E):.1e}  "
          f"max|2EE^TE - iz(EE^T)E| = {np.abs(kub).max():.1e}")
X = sahne(rng, 8)
R = rodrigues([0.05, -0.2, 0.03])
t = np.array([-1.0, 0.1, 0.2])
for k in [1.0, 2.0, 10.0]:                 # sahne ve öteleme aynı oranda büyür
    Xk, tk = k * X, k * t
    x1 = Xk[:, :2] / Xk[:, 2:]
    X2 = Xk @ R.T + tk
    x2 = X2[:, :2] / X2[:, 2:]
    print(f"ölçek {k:4.1f}: x1[0] = {x1[0]}, x2[0] = {x2[0]}")
print("sonuç: görüntüler ölçekten bağımsız; t yalnız yönüyle bulunur (5 serbestlik = 3 + 3 - 1)")

# =====================================================================
baslik("3. NumPy ile ayrıştırma ve kiralite (sentetik, 100 nokta, gürültüsüz)")
rng = np.random.default_rng(1)
Xg = sahne(rng, 100)
Rg = rodrigues([0.1, -0.25, 0.05])
cg = np.array([1.2, -0.2, 0.4])            # kamera 2 merkezi (kamera 1 koordinatında)
tg = -Rg @ cg                              # X2 = R X1 + t
x1 = homojen(Xg[:, :2] / Xg[:, 2:])
X2 = Xg @ Rg.T + tg
x2 = homojen(X2[:, :2] / X2[:, 2:])
Eg = capraz(tg / np.linalg.norm(tg)) @ Rg
print("gerçek t yönü:", tg / np.linalg.norm(tg))
print("max |x2^T E x1| =", np.abs(np.sum(x2 * (x1 @ Eg.T), 1)).max())
# det düzeltmesi: u3 -> -u3 ile SVD hâlâ geçerli, ama U W V^T yansıma olur
U, s, Vt = np.linalg.svd(-Eg)
U2 = U.copy()
U2[:, 2] *= -1
print(f"SVD(-E): det U = {np.linalg.det(U):+.0f}, det V = {np.linalg.det(Vt):+.0f}; u3 çevrilince "
      f"det U = {np.linalg.det(U2):+.0f}, max|U diag(s) V^T + E| = {np.abs(U2 @ np.diag(s) @ Vt + Eg).max():.1e}, "
      f"det(U W V^T) = {np.linalg.det(U2 @ W @ Vt):+.0f}")
Rs, ts, sayim, k = kiralite_sec(-Eg, x1, x2)
for j, (R, t) in enumerate(esas_ayristir(-Eg)):
    print(f"  aday {j}: det R = {np.linalg.det(R):+.4f}, t = {t}, R hatası = {aci_R(R, Rg):7.2f} der, "
          f"t hatası = {aci_t(t, tg):6.2f} der, önde = {sayim[j]}/100")
print(f"seçilen aday {k}: R hatası {aci_R(Rs, Rg):.2e} der, t hatası {aci_t(ts, tg):.2e} der")
R1c, R2c, tc = cv2.decomposeEssentialMat(-Eg)
print("cv2.decomposeEssentialMat R1, R2 bizim adaylarla aynı mı:",
      min(aci_R(R1c, Rs), aci_R(R2c, Rs)) < 1e-6, "| t =", tc.ravel())
n_cv, Rcv, tcv, _ = cv2.recoverPose(-Eg, x1[:, :2], x2[:, :2], np.eye(3))
print(f"cv2.recoverPose: önde {n_cv}, R farkı {aci_R(Rcv, Rs):.2e} der, t = {tcv.ravel()}")
# recoverPose'un uzaklık sınırı: küçük taban çizgisinde bütün noktalar "uzak" sayılır
tk_ = np.array([-0.01, 0, 0])                         # taban çizgisi 0,01; derinlik 4-8
x2k = homojen((Xg + tk_)[:, :2] / (Xg + tk_)[:, 2:])
Ek = capraz(tk_ / 0.01)
for d in [50.0, 1e3]:
    n_k, _, t_k, _, _ = cv2.recoverPose(Ek, x1[:, :2], x2k[:, :2], np.eye(3), distanceThresh=d)
    print(f"taban 0.01, distanceThresh = {d:6.0f}: önde sayılan {n_k:3d}/100, t = {t_k.ravel()}")
# Saf dönme: t = 0 iken E = 0
print("saf dönme (t = 0): E = [0]x R, max|E| =", np.abs(capraz(np.zeros(3)) @ Rg).max())

# =====================================================================
baslik("4. Beş nokta ve RANSAC")
xb1, xb2 = x1[:5, :2], x2[:5, :2]
Ec, _ = cv2.findEssentialMat(xb1, xb2, np.eye(3), cv2.RANSAC, 0.999, 1e-3)
adaylar = Ec.reshape(-1, 3, 3)
print(f"5 noktadan {len(adaylar)} aday E (en çok 10)")
for j, Ea in enumerate(adaylar):
    r = np.abs(np.sum(x2 * (x1 @ Ea.T), 1))
    Ra, ta, sy, _ = kiralite_sec(Ea, x1, x2)
    print(f"  aday {j}: 5 noktada max|x2^T E x1| = {r[:5].max():.1e}, öteki 95 noktada medyan = "
          f"{np.median(r[5:]):.1e}, R hatası = {aci_R(Ra, Rg):6.2f} der")
for w in [0.9, 0.7, 0.5, 0.3]:
    print(f"p = 0.99, w = {w}: N(s=5) = {yineleme_sayisi(0.99, w, 5):6d}, "
          f"N(s=7) = {yineleme_sayisi(0.99, w, 7):6d}, N(s=8) = {yineleme_sayisi(0.99, w, 8):7d}")
# Piksel uzayında gürültü + aykırı değer
rng = np.random.default_rng(2)
Xs = sahne(rng, 300)
u1 = izdus(K, Xs) + rng.normal(0, 0.5, (300, 2))
u2 = izdus(K, Xs @ Rg.T + tg) + rng.normal(0, 0.5, (300, 2))
aykiri = rng.choice(300, 90, replace=False)            # %30 aykırı değer
u2[aykiri] = rng.uniform([0, 0], [640, 480], (90, 2))
iyi = np.ones(300, bool)
iyi[aykiri] = False                        # gerçek iç değerler: 210
for ad, yontem in [("RANSAC", cv2.RANSAC), ("LMEDS", cv2.LMEDS), ("USAC_MAGSAC", cv2.USAC_MAGSAC)]:
    cv2.setRNGSeed(0)
    R, t, mk, n_cv = goreli_poz(u1, u2, K, yontem=yontem)
    print(f"{ad:11s}: iç değer {mk.sum()}/300, yanlış kabul {np.sum(mk & ~iyi)}, yanlış ret {np.sum(~mk & iyi)}, "
          f"kiralite {n_cv}, R hatası {aci_R(R, Rg):.3f} der, t hatası {aci_t(t, tg):.3f} der")

# =====================================================================
baslik("5. Eşik: piksel ve normalleştirilmiş koordinat")
f = (K[0, 0] + K[1, 1]) / 2
n1 = cv2.undistortPoints(u1.reshape(-1, 1, 2), K, None).reshape(-1, 2)   # K^-1 x
n2 = cv2.undistortPoints(u2.reshape(-1, 1, 2), K, None).reshape(-1, 2)
print(f"f = {f:.4f}; 1 px -> {1 / f:.6f} normalleştirilmiş birim")
for ad, a1, a2, KK, esik in [("piksel, K ile, 1 px", u1, u2, K, 1.0),
                             ("normal., I ile, 1/f", n1, n2, np.eye(3), 1 / f),
                             ("normal., I ile, 1.0 (YANLIŞ)", n1, n2, np.eye(3), 1.0),
                             ("piksel, K ile, 3 px", u1, u2, K, 3.0),
                             ("piksel, K ile, 0.1 px", u1, u2, K, 0.1)]:
    cv2.setRNGSeed(0)
    R2, t2, mk, _ = goreli_poz(a1, a2, KK, esik=esik, yontem=cv2.RANSAC)
    print(f"{ad:30s}: iç değer {mk.sum():3d}, yanlış kabul {np.sum(mk & ~iyi):3d}, "
          f"R hatası {aci_R(R2, Rg):7.3f} der, t hatası {aci_t(t2, tg):7.3f} der")
print(f"ki-kare (1 sd) %95: eşik = 1.96 sigma = {1.96 * 0.5:.2f} px (sigma = 0.5 px)")

# =====================================================================
baslik("6. Küçük taban çizgisi: dönme-öteleme karışması")
tabanlar = np.logspace(-2.5, 0, 11)        # 0,0032 ... 1 (sahne derinliği 4-8)
Ry = rodrigues([0, np.radians(2.0), 0])
ters_z = np.log(2) / 4                     # Z ~ U(4, 8) için E[1/Z] = ln 2 / 4
sonuc = {}
for f_ad, fx in [("dar (f=1600)", 1600.0), ("geniş (f=536)", 535.9157)]:
    Kf = K.copy()
    Kf[0, 0] = Kf[1, 1] = fx
    satir = []
    for b in tabanlar:
        rng = np.random.default_rng(3)
        tb = -Ry @ np.array([b, 0, 0])     # kamera 2 merkezi x yönünde b kadar: t_x ~ -b
        eR, et, dw, dtx, sayi = [], [], [], [], []
        for _ in range(40):
            Xs = sahne(rng, 200)
            if fx > 1000:                  # dar görüş alanı: x, y'yi 536/1600 ~ 1/3 oranında daralt
                Xs[:, :2] *= 0.33
            a1 = izdus(Kf, Xs) + rng.normal(0, 0.5, (200, 2))
            a2 = izdus(Kf, Xs @ Ry.T + tb) + rng.normal(0, 0.5, (200, 2))
            R, t, _, n_cv = goreli_poz(a1, a2, Kf, uzak=1e4)     # uzak sınırını kaldır (Bölüm 3)
            sayi.append(goreli_poz(a1, a2, Kf)[3])                # varsayılan 50 ile sayım
            eR.append(aci_R(R, Ry))
            et.append(aci_t(t, tb))
            dw.append(cv2.Rodrigues(R @ Ry.T)[0].ravel()[1])          # y çevresinde dönme hatası (rad)
            dtx.append((t * np.linalg.norm(tb) - tb)[0])             # x ötelemesi hatası
        satir.append((b, np.median(eR), np.median(et)))
        print(f"{f_ad:14s} b = {b:.4f}: R hatası {np.median(eR):6.3f}, t hatası "
              f"{np.median(et):6.2f}, medyan dw_y {np.degrees(np.median(dw)):+.3f}, "
              f"-E[1/Z] medyan dt_x {np.degrees(-ters_z * np.median(dtx)):+.3f} (der), "
              f"uzak=50 ile kiralite sayımı {np.median(sayi):5.1f}/200")
    sonuc[f_ad] = satir

sek, eks = plt.subplots(1, 2, figsize=(11, 4.2))
for f_ad, renk in [("dar (f=1600)", "C1"), ("geniş (f=536)", "C0")]:
    v = sonuc[f_ad]
    eks[0].semilogx([q[0] for q in v], [q[2] for q in v], "o-", color=renk, label=f_ad)
    eks[1].loglog([q[0] for q in v], [q[1] for q in v], "s-", color=renk, label=f_ad)
eks[0].set_xlabel("taban çizgisi b (sahne derinliği 4-8)")
eks[0].set_ylabel("medyan t yön hatası (derece)")
eks[0].set_title("Küçük b: t yönü kaybolur (~90 derece)")
eks[0].legend(fontsize=8)
eks[0].grid(True, which="both", alpha=0.3)
eks[1].loglog(tabanlar, np.degrees(tabanlar * ters_z), "k--", label="kuram: b E[1/Z] (öteleme dönmeye kaçar)")
eks[1].set_xlabel("taban çizgisi b")
eks[1].set_ylabel("medyan R hatası (derece)")
eks[1].set_title("Kaybolan öteleme dönme hatasına dönüşür")
eks[1].legend(fontsize=8)
eks[1].grid(True, which="both", alpha=0.3)
sek.tight_layout()
sek.savefig(CIKTI / "0016_kucuk_taban.png", dpi=110)
plt.close(sek)

# =====================================================================
baslik("7. Tek kameralı video (sentetik yörünge, 20 kare)")
rng = np.random.default_rng(4)
# Dünya: geniş bir alana dağılmış noktalar ve zemin; kamera z yönünde ilerler, sağa döner.
nd = 4000
Xw = np.c_[rng.uniform(-10, 14, nd), rng.uniform(-2.0, 1.5, nd), rng.uniform(2, 22, nd)]
zemin = np.c_[rng.uniform(-10, 14, 1000), np.full(1000, 1.5), rng.uniform(2, 22, 1000)]
Xw = np.r_[Xw, zemin]
adim = 0.1 + 0.5 * (np.sin(np.arange(19) * 0.7) + 1) / 2     # 0,1-0,6 birim, değişken
sapma = np.radians(3.0)                                       # kare başına sağa dönme
Rk, tk, merkez = [np.eye(3)], [np.zeros(3)], [np.zeros(3)]
yon = 0.0
for i in range(19):
    yon += sapma
    c_yeni = merkez[-1] + adim[i] * np.array([np.sin(yon), 0, np.cos(yon)])
    R_yeni = rodrigues([0, -yon, 0])                         # dünya -> kamera
    merkez.append(c_yeni)
    Rk.append(R_yeni)
    tk.append(-R_yeni @ c_yeni)
eR, et, n_ic, n_gor = [], [], [], []
R_b, t_b = np.eye(3), np.zeros(3)                            # zincir: gerçek ölçekli
R_u, t_u = np.eye(3), np.zeros(3)                            # zincir: birim ölçekli
yol_b, yol_u = [np.zeros(3)], [np.zeros(3)]
for i in range(19):
    Xa = Xw @ Rk[i].T + tk[i]
    Xb = Xw @ Rk[i + 1].T + tk[i + 1]
    a1, a2 = izdus(K, Xa), izdus(K, Xb)
    gor = (Xa[:, 2] > 0.5) & (Xb[:, 2] > 0.5) & np.all((a1 > 0) & (a1 < [640, 480]), 1) \
        & np.all((a2 > 0) & (a2 < [640, 480]), 1)
    a1 = a1[gor] + rng.normal(0, 0.5, (gor.sum(), 2))
    a2 = a2[gor] + rng.normal(0, 0.5, (gor.sum(), 2))
    ay = rng.random(len(a2)) < 0.1                           # %10 yanlış eşleşme
    a2[ay] = rng.uniform([0, 0], [640, 480], (ay.sum(), 2))
    R, t, mk, n_cv = goreli_poz(a1, a2, K)
    Rg_i = Rk[i + 1] @ Rk[i].T                               # gerçek göreli poz
    tg_i = tk[i + 1] - Rg_i @ tk[i]
    eR.append(aci_R(R, Rg_i))
    et.append(aci_t(t, tg_i))
    n_ic.append(n_cv)
    n_gor.append(int(gor.sum()))
    R_b, t_b = R @ R_b, R @ t_b + np.linalg.norm(tg_i) * t
    R_u, t_u = R @ R_u, R @ t_u + t
    yol_b.append(-R_b.T @ t_b)
    yol_u.append(-R_u.T @ t_u)
print(f"kare çifti başına görünen nokta (medyan) {int(np.median(n_gor))}, kiraliteyi geçen (medyan) {int(np.median(n_ic))}")
print(f"kare çifti başına R hatası: medyan {np.median(eR):.3f} der, en çok {np.max(eR):.3f} der")
print(f"kare çifti başına t yön hatası: medyan {np.median(et):.3f} der, en çok {np.max(et):.3f} der")
merkez = np.array(merkez)
yol_b, yol_u = np.array(yol_b), np.array(yol_u)
print(f"gerçek adımlar {adim.min():.3f}-{adim.max():.3f}, yol uzunluğu {np.sum(adim):.3f}; birim zincirde her adım 1")
print(f"son konum hatası: gerçek ölçekli zincir {np.linalg.norm(yol_b[-1] - merkez[-1]):.4f}, "
      f"birim ölçekli zincir {np.linalg.norm(yol_u[-1] - merkez[-1]):.4f}")
s_tek = np.sum(merkez[-1] * yol_u[-1]) / np.sum(yol_u[-1] ** 2)
print(f"birim zinciri tek ölçekle büyütünce (s = {s_tek:.4f}) son konum hatası "
      f"{np.linalg.norm(s_tek * yol_u[-1] - merkez[-1]):.4f}")

sek, eks = plt.subplots(1, 2, figsize=(11, 4.2))
eks[0].plot(merkez[:, 0], merkez[:, 2], "k-o", ms=3, label="gerçek")
eks[0].plot(yol_b[:, 0], yol_b[:, 2], "C0--s", ms=3, label="E + recoverPose, gerçek |t| ile")
eks[0].plot(s_tek * yol_u[:, 0], s_tek * yol_u[:, 2], "C1:^", ms=3, label=f"birim |t|, tek ölçek s = {s_tek:.2f}")
eks[0].set_xlabel("x")
eks[0].set_ylabel("z (ileri)")
eks[0].set_title("Kamera yörüngesi (kuşbakışı)")
eks[0].axis("equal")
eks[0].legend(fontsize=8)
eks[0].grid(True, alpha=0.3)
eks[1].plot(range(1, 20), eR, "C0-o", ms=3, label="R hatası")
eks[1].plot(range(1, 20), et, "C1-s", ms=3, label="t yön hatası")
eks[1].set_xticks(range(1, 20, 2))         # kare çifti indisi tam sayı
eks[1].set_xlabel("kare çifti (i, i+1)")
eks[1].set_ylabel("derece")
eks[1].set_title("Ardışık karelerde göreli poz hatası")
eks[1].legend(fontsize=8)
eks[1].grid(True, alpha=0.3)
sek.tight_layout()
sek.savefig(CIKTI / "0016_video_yorunge.png", dpi=110)
plt.close(sek)

# OpenCV örnek videosu vtest.avi: kamera sabit mi? ORB eşleşmelerinin piksel kayması.
video = cv2.VideoCapture(veri_yolu("vtest.avi"))
kareler = {}
for i in range(701):
    ok, kare = video.read()
    if not ok:
        break
    if i in (0, 10, 100, 300, 700):
        kareler[i] = cv2.cvtColor(kare, cv2.COLOR_BGR2GRAY)
video.release()
orb = cv2.ORB_create(2000)
k0, d0 = orb.detectAndCompute(kareler[0], None)
eslestir = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
for i in (10, 100, 300, 700):
    k1, d1 = orb.detectAndCompute(kareler[i], None)
    es = eslestir.match(d0, d1)
    kayma = np.linalg.norm(np.float32([k1[m.trainIdx].pt for m in es])
                           - np.float32([k0[m.queryIdx].pt for m in es]), axis=1)
    print(f"vtest.avi kare 0 -> {i:3d}: {len(es)} ORB eşleşmesi, medyan kayma {np.median(kayma):.2f} px, "
          f"kayma < 1 px oranı {np.mean(kayma < 1.0):.2f}")

# =====================================================================
baslik("8. Gerçek kare dizisi left01..14 (satranç tahtası: düzlem sahne)")
fs = cv2.FileStorage(veri_yolu("left_intrinsics.yml"), cv2.FILE_STORAGE_READ)
Kr = fs.getNode("camera_matrix").mat()
Dr = fs.getNode("distortion_coefficients").mat()
fs.release()
nesne = np.zeros((54, 3), np.float32)
nesne[:, :2] = np.mgrid[0:9, 0:6].T.reshape(-1, 2) * 0.025
adlar = [f"left{i:02d}.jpg" for i in [1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14]]
koseler, pozlar = [], []
for ad in adlar:
    g = cv2.imread(veri_yolu(ad), cv2.IMREAD_GRAYSCALE)
    ok, kc = cv2.findChessboardCorners(g, (9, 6))
    kc = cv2.cornerSubPix(g, kc, (11, 11), (-1, -1),
                          (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3))
    _, rv, tv = cv2.solvePnP(nesne, kc, Kr, Dr)               # referans poz (tahta -> kamera)
    koseler.append(cv2.undistortPoints(kc, Kr, Dr).reshape(-1, 2))   # bozulmasız, normalleştirilmiş
    pozlar.append((rodrigues(rv.ravel()), tv.ravel()))
fr = (Kr[0, 0] + Kr[1, 1]) / 2
dogru_say = 0
for i in range(len(adlar) - 1):
    (R1, t1), (R2, t2) = pozlar[i], pozlar[i + 1]
    Rgr = R2 @ R1.T
    tgr = t2 - Rgr @ t1
    q1, q2 = koseler[i], koseler[i + 1]
    cv2.setRNGSeed(0)
    R, t, mk, n_cv = goreli_poz(q1, q2, np.eye(3), esik=1.0 / fr)   # normalleştirilmiş: K = I, eşik 1/f
    H, mh = cv2.findHomography(q1, q2, cv2.RANSAC, 1.0 / fr)
    eRr, etr = aci_R(R, Rgr), aci_t(t, tgr)
    dogru_say += eRr < 5
    print(f"{adlar[i]} -> {adlar[i + 1]}: iç değer {int(mk.sum())}/54, "
          f"H iç değer {int(mh.sum())}/54, kiralite {n_cv:2d}, R hatası {eRr:6.2f} der, t hatası {etr:6.2f} der")
print(f"R hatası 5 derecenin altında: {dogru_say}/{len(adlar) - 1} çift")
print("PNG: cikti/0016_kucuk_taban.png, cikti/0016_video_yorunge.png")
