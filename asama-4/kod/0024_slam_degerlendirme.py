"""Ders 0024 — Görsel SLAM ve ORB-SLAM3: Umeyama hizalaması, ATE ve RPE.

Bölümler:
  1. Elle örnek: Umeyama adımları; kare örneğinde ATE; doğru üzerinde ATE ve RPE
  2. Umeyama doğrulaması: rastgele Sim(3), gürültü, yansıma; pycolmap ve OpenCV ile karşılaştırma
  3. Sentetik kayma: öteleme ve yön gürültüsünde ATE ve RPE'nin uzunlukla büyümesi
  4. Sentetik döngü kapatma: ölçek kayması; SE(3) ve Sim(3) poz grafı
  5. TUM fr1_xyz: ilk 200 kare, yer gerçeği ve derinlik zaman eşlemesi
  6. Görsel odometri (ORB + esas matris + PnP): tek kamera ve RGB-D; sabit hız modeli; ana kare
  7. Değerlendirme: Sim(3) / SE(3) hizalama, ATE, RPE, pencere ölçeği (ölçek kayması)
  8. Kelime torbası ile yer tanıma (küçük, düz sözlük; DBoW2 fikri)
  9. ORB-SLAM3 çıktısı (TUM biçimi) verilirse aynı ölçüm: python 0024_slam_degerlendirme.py <yorunge.txt> [mono|rgbd]
ORB-SLAM3 bu makinede çalıştırılmadı (Windows paketi yok); yerine 6. bölümdeki OpenCV görsel odometrisi ölçülür.
Yalnız CPU. Tohum sabit.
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
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation

sys.stdout.reconfigure(encoding="utf-8")   # Windows konsolunda Türkçe harf
KOK = Path(__file__).resolve().parent.parent
TUM = KOK / "veri" / "tum" / "rgbd_dataset_freiburg1_xyz"
CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
np.set_printoptions(precision=4, suppress=True)
cv2.setRNGSeed(0)
TUM_ADRES = "https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_xyz.tgz"

# TUM fr1 RGB kamerası (TUM file_formats sayfası)
K = np.array([[517.3, 0, 318.6], [0, 516.5, 255.3], [0, 0, 1]])
DIST = np.array([0.2624, -0.9531, -0.0054, 0.0026, 1.1633])
DERINLIK_OLCEK = 5000.0                    # TUM: derinlik PNG değeri / 5000 = metre


def baslik(metin):
    print(f"\n=== {metin} ===")


# ---------------------------------------------------------------- hizalama ve hata
def umeyama(P, Q, olcek=True):
    """Q ~ s R P + t. P: tahmin (n x 3), Q: yer gerçeği (n x 3).
    Dönüş: s, R, t ve ara sonuçlar (Sigma'nın tekil değerleri d, S)."""
    n = len(P)
    mp, mq = P.mean(0), Q.mean(0)
    Pc, Qc = P - mp, Q - mq
    sp2 = (Pc ** 2).sum() / n                          # sigma_p^2
    Sigma = Qc.T @ Pc / n                              # (1/n) sum q~ p~^T
    U, d, Vt = np.linalg.svd(Sigma)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:       # yansımayı önle
        S[2, 2] = -1
    R = U @ S @ Vt
    s = np.trace(np.diag(d) @ S) / sp2 if olcek else 1.0
    t = mq - s * R @ mp
    return s, R, t, dict(mp=mp, mq=mq, sp2=sp2, sq2=(Qc ** 2).sum() / n, Sigma=Sigma, U=U, d=d, Vt=Vt, S=S)


def ate(P, Q, olcek=True):
    """Mutlak yörünge hatası (RMSE) ve hizalama."""
    s, R, t, _ = umeyama(P, Q, olcek)
    artik = Q - (s * P @ R.T + t)
    return np.sqrt((artik ** 2).sum(1).mean()), s, R, t, np.linalg.norm(artik, axis=1)


def rpe(Tq, Tp, adim, s=1.0):
    """Göreli poz hatası. Tq, Tp: (n, 4, 4) kameradan dünyaya pozlar (yer gerçeği, tahmin).
    Tahminin öteleme kısmı s ile ölçeklenir. Dönüş: öteleme RMSE ve ortalama dönme hatası (derece)."""
    Tp = Tp.copy()
    Tp[:, :3, 3] *= s
    et, er = [], []
    for i in range(len(Tq) - adim):
        dq = np.linalg.inv(Tq[i]) @ Tq[i + adim]
        dp = np.linalg.inv(Tp[i]) @ Tp[i + adim]
        E = np.linalg.inv(dq) @ dp
        et.append(np.linalg.norm(E[:3, 3]))
        er.append(np.degrees(np.arccos(np.clip((np.trace(E[:3, :3]) - 1) / 2, -1, 1))))
    et, er = np.array(et), np.array(er)
    return np.sqrt((et ** 2).mean()), er.mean(), et


def poz(R, t):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T


def aci(Ra, Rb):
    """İki dönme arasındaki açı (derece). arccos yerine eksen-açı büyüklüğü: küçük açıda da doğru."""
    return np.degrees(Rotation.from_matrix(Ra @ Rb.T).magnitude())


# ================================================================ 1. elle örnek
baslik("1. Elle örnek")
Rz90 = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])
P = np.array([[0.0, 0, 0], [2, 0, 0], [0, 2, 0], [2, 2, 0]])
Q = 2 * P @ Rz90.T + np.array([1.0, 2, 3])
s, R, t, a = umeyama(P, Q)
print("1a) Q = 2 Rz90 P + (1, 2, 3)")
print("Q =\n", Q)
print("mu_p =", a["mp"], " mu_q =", a["mq"], " sigma_p^2 =", a["sp2"], " sigma_q^2 =", a["sq2"])
print("Sigma =\n", a["Sigma"])
print("tekil değerler d =", a["d"], " det(U) det(V) =", round(np.linalg.det(a["U"]) * np.linalg.det(a["Vt"]), 6))
print("S = diag", np.diag(a["S"]))
print("R =\n", R)
print(f"s = {s:.6f}   t = {t}")

print("\n1b) Kare: gerçek = tahmin, köşegen noktalar 1,1 ve 0,9 kat uzakta")
Pk = np.array([[1.0, 1, 0], [1, -1, 0], [-1, -1, 0], [-1, 1, 0]])
Qk = Pk * np.array([[1.1], [0.9], [1.1], [0.9]])
hata, s, R, t, artik = ate(Pk, Qk)
_, _, _, a = umeyama(Pk, Qk)
print("Sigma =\n", a["Sigma"])
print("d =", a["d"], " sigma_p^2 =", a["sp2"], f" sigma_q^2 = {a['sq2']:.4f}")
print(f"s = {s:.6f}   R = I mi: {np.allclose(R, np.eye(3))}   t = {t}")
print("nokta artıkları =", artik)
e2 = a["sq2"] - np.trace(np.diag(a["d"]) @ a["S"]) ** 2 / a["sp2"]
print(f"ATE = {hata:.6f}   formül sqrt(sigma_q^2 - tr(DS)^2/sigma_p^2) = {np.sqrt(e2):.6f}")

print("\n1c) Doğru üzerinde yürüyüş: gerçek adımlar 1, 1, 1; tahmin adımları 1, 1,2, 1")
xq = np.array([0.0, 1, 2, 3])
xp = np.array([0.0, 1, 2.2, 3.2])
Pl = np.c_[xp, 0 * xp, 0 * xp]
Ql = np.c_[xq, 0 * xq, 0 * xq]
Tq = np.array([poz(np.eye(3), q) for q in Ql])
Tp = np.array([poz(np.eye(3), p) for p in Pl])
r_t, r_r, et = rpe(Tq, Tp, 1)
print("RPE (adım 1) öteleme hataları =", et, f" RMSE = {r_t:.4f}")
h3, s3, R3, t3, art3 = ate(Pl, Ql, olcek=False)
print(f"ATE SE(3) = {h3:.4f}  artıklar = {art3}")
h7, s7, R7, t7, art7 = ate(Pl, Ql, olcek=True)
print(f"ATE Sim(3) = {h7:.4f}  s = {s7:.5f}  artıklar = {art7}")
print("Sigma'nın tekil değerleri:", umeyama(Pl, Ql, False)[3]["d"], "-> rank 1; R doğru çevresinde belirsiz; det R =",
      round(np.linalg.det(R3), 6))

# ================================================================ 2. doğrulama
baslik("2. Umeyama doğrulaması ve karşılaştırma")
rng = np.random.default_rng(0)
n = 100
P = rng.normal(size=(n, 3)) * np.array([3, 2, 1])
R_g = Rotation.random(random_state=0).as_matrix()
s_g, t_g = 0.7, np.array([1.0, -2, 0.5])
Q = s_g * P @ R_g.T + t_g
s, R, t, _ = umeyama(P, Q)
es, er, et_ = abs(s - s_g), aci(R, R_g), np.linalg.norm(t - t_g)
print(f"gürültüsüz: |s - s_g| = {es:.2e}, dönme hatası = {er:.2e} derece, |t - t_g| = {et_:.2e}")
print("eşikler 1e-9 (s, t), 1e-6 derece (R):", es < 1e-9 and er < 1e-6 and et_ < 1e-9)

Qn = Q + rng.normal(0, 0.01, Q.shape)
hata, s, R, t, _ = ate(P, Qn)
print(f"gürültü sigma = 0.01: s = {s:.5f}, dönme hatası = {aci(R, R_g):.4f} derece, "
      f"ATE = {hata:.5f} (beklenen yaklaşık sigma*sqrt(3*(n-7)/n) = {0.01 * np.sqrt(3 * (n - 7) / n):.5f})")

A_biz = np.c_[s * R, t]
sim = __import__("pycolmap").estimate_sim3d(P, Qn)
A_pc = sim.matrix()
A_cv, s_cv = cv2.estimateAffine3D(P, Qn, force_rotation=True)
A_cv = np.c_[s_cv * A_cv[:, :3], A_cv[:, 3]]
print(f"pycolmap.estimate_sim3d farkı (en büyük eleman) = {np.abs(A_biz - A_pc).max():.2e}")
print(f"cv2.estimateAffine3D(force_rotation=True) farkı = {np.abs(A_biz - A_cv).max():.2e}")
print("eşik 1e-9 altında:", np.abs(A_biz - A_pc).max() < 1e-9 and np.abs(A_biz - A_cv).max() < 1e-9)

# yansıma durumu: Q, P'nin ayna görüntüsü
M = np.diag([1.0, 1, -1])
Qy = 0.7 * P @ (R_g @ M).T + t_g + rng.normal(0, 0.01, P.shape)
_, _, _, a = umeyama(P, Qy)
R_naif = a["U"] @ a["Vt"]
print(f"yansıma: det(U)det(V) = {np.linalg.det(a['U']) * np.linalg.det(a['Vt']):+.0f}; "
      f"naif R = U V^T için det = {np.linalg.det(R_naif):+.3f}")
s, R, t, _ = umeyama(P, Qy)
print(f"S düzeltmeli R: det = {np.linalg.det(R):+.3f}, ATE = {ate(P, Qy)[0]:.4f}  (dönmeyle aynayı açıklayamaz)")

# asimetri
Qn2 = Q + rng.normal(0, 0.3, Q.shape)
s_pq = umeyama(P, Qn2)[0]
s_qp = umeyama(Qn2, P)[0]
print(f"yön asimetrisi (gürültü 0,3): s(P->Q) = {s_pq:.4f}, 1/s(Q->P) = {1 / s_qp:.4f}, çarpım = {s_pq * s_qp:.4f}")

# ================================================================ 3. sentetik kayma
baslik("3. Sentetik kayma: ATE ve RPE")


def sentetik_yorunge(n, rng, sig_t=0.0, sig_r=0.0, olcek_kayma=0.0):
    """Düz ilerleyen gerçek yörünge (adım 0,05 m, x yönü, hafif dalga) ve gürültülü odometri zinciri.
    sig_t: adım başına öteleme gürültüsü (m), sig_r: adım başına dönme gürültüsü (derece),
    olcek_kayma: adım başına log-ölçek rastgele yürüyüş std."""
    Tg = [np.eye(4)]
    for k in range(n - 1):
        d = poz(Rotation.from_rotvec([0, 0, 0.02 * np.sin(k / 15)]).as_matrix(), [0.05, 0, 0])
        Tg.append(Tg[-1] @ d)
    Tg = np.array(Tg)
    Te = [np.eye(4)]
    lam = 1.0
    for k in range(n - 1):
        d = np.linalg.inv(Tg[k]) @ Tg[k + 1]
        lam *= np.exp(rng.normal(0, olcek_kayma)) if olcek_kayma else 1.0
        dn = d.copy()
        dn[:3, :3] = Rotation.from_rotvec(np.radians(rng.normal(0, sig_r, 3))).as_matrix() @ d[:3, :3]
        dn[:3, 3] = lam * d[:3, 3] + rng.normal(0, sig_t, 3)
        Te.append(Te[-1] @ dn)
    return Tg, np.array(Te)


print("öteleme gürültüsü 2 mm/adım, dönme gürültüsü 0,1 derece/adım; 20 tekrarın ortalaması")
print(f"{'uzunluk':>8s} {'ATE SE(3) m':>12s} {'RPE(1) m':>10s} {'RPE(1) derece':>14s}")
kayma_tablo = []
for n_ in (50, 100, 200, 400, 800):
    a_l, r_l, rr_l = [], [], []
    for tekrar in range(20):
        Tg, Te = sentetik_yorunge(n_, np.random.default_rng(100 + tekrar), 0.002, 0.1)
        a_l.append(ate(Te[:, :3, 3], Tg[:, :3, 3], olcek=False)[0])
        r_t, r_r, _ = rpe(Tg, Te, 1)
        r_l.append(r_t)
        rr_l.append(r_r)
    kayma_tablo.append((n_, np.mean(a_l), np.mean(r_l)))
    print(f"{n_:8d} {np.mean(a_l):12.4f} {np.mean(r_l):10.4f} {np.mean(rr_l):14.4f}")
kt = np.array(kayma_tablo)
egim = np.polyfit(np.log(kt[:, 0]), np.log(kt[:, 1]), 1)[0]
print(f"log ATE - log uzunluk eğimi = {egim:.2f} (yalnız öteleme gürültüsünde 0,5; yön gürültüsü baskınsa 1,5'e yaklaşır)")

Tg, Te = sentetik_yorunge(400, np.random.default_rng(7), 0.0, 0.0, olcek_kayma=0.01)
h_se3 = ate(Te[:, :3, 3], Tg[:, :3, 3], olcek=False)[0]
h_sim3, s_sim3 = ate(Te[:, :3, 3], Tg[:, :3, 3], olcek=True)[:2]
print(f"yalnız ölçek kayması (log-ölçek std 0,01/adım, 400 adım): ATE SE(3) = {h_se3:.3f} m, "
      f"ATE Sim(3) = {h_sim3:.3f} m (s = {s_sim3:.3f}); tek ölçek kaymayı silmez")
sentetik_sk = (Tg, Te)

# ================================================================ 4. döngü kapatma
baslik("4. Sentetik döngü kapatma: SE(3) ve Sim(3) poz grafı")


def sim_carp(a, b):
    """(s, R, t) benzerlikleri: a b. x -> s R x + t."""
    return (a[0] * b[0], a[1] @ b[1], a[0] * a[1] @ b[2] + a[2])


def sim_ters(a):
    return (1 / a[0], a[1].T, -(a[1].T @ a[2]) / a[0])


N_D = 80
aci_d = np.linspace(0, 2 * np.pi, N_D, endpoint=False)
gercek = [(1.0, Rotation.from_rotvec([0, 0, f + np.pi / 2]).as_matrix(),
           np.array([2 * np.cos(f), 2 * np.sin(f), 0.0])) for f in aci_d]
lam = np.exp(-0.006 * np.arange(N_D))                 # yerel ölçek düzenli küçülüyor (son düğümde 0,62)
rng = np.random.default_rng(3)
olcum = []                                            # (i, j, Z_ij)
for i in range(N_D - 1):
    Z = sim_carp(sim_ters(gercek[i]), gercek[i + 1])  # gerçek göreli hareket (s = 1)
    Rn = Rotation.from_rotvec(np.radians(rng.normal(0, 0.3, 3))).as_matrix()
    olcum.append((i, i + 1, (1.0, Rn @ Z[1], lam[i] * Z[2])))   # tek kamera: öteleme yerel ölçekte, s = 1 sanılır
# döngü: son düğümden ilk düğüme; 3B-3B eşleşmeden gelen Sim(3) (ölçek oranı gözlenir)
Zl = sim_carp(sim_ters(gercek[-1]), gercek[0])
olcum.append((N_D - 1, 0, (lam[-1] / lam[0], Zl[1], lam[-1] * Zl[2])))

# ölü hesap (yalnız odometri)
olu = [gercek[0]]
for i, j, Z in olcum[:-1]:
    olu.append(sim_carp(olu[-1], Z))


def paket_ac(x):
    x = x.reshape(-1, 7)
    return [(np.exp(v[6]), Rotation.from_rotvec(v[:3]).as_matrix(), v[3:6]) for v in x]


def artiklar(x, sim3):
    dugum = [gercek[0]] + paket_ac(x)                 # düğüm 0 sabit (ayar serbestliği)
    r = []
    for i, j, Z in olcum:
        if not sim3:
            Z = (1.0, Z[1], Z[2])                     # SE(3): ölçek oranı yok sayılır
        E = sim_carp(sim_ters(Z), sim_carp(sim_ters(dugum[i]), dugum[j]))
        r.append(np.r_[Rotation.from_matrix(E[1]).as_rotvec(), E[2], np.log(E[0]) * (1 if sim3 else 0)])
    return np.concatenate(r)


def baslangic(dugumler, sim3):
    return np.concatenate([np.r_[Rotation.from_matrix(d[1]).as_rotvec(), d[2], 0.0 if not sim3 else np.log(d[0])]
                           for d in dugumler[1:]])


def seyreklik():
    A = lil_matrix((7 * len(olcum), 7 * (N_D - 1)), dtype=int)
    for e, (i, j, _) in enumerate(olcum):
        for k in (i, j):
            if k > 0:
                A[7 * e:7 * e + 7, 7 * (k - 1):7 * k] = 1
    return A


sonuc = {}
for ad, sim3 in (("SE(3)", False), ("Sim(3)", True)):
    x0 = baslangic(olu, sim3)
    t0 = time.perf_counter()
    if sim3:
        r = least_squares(artiklar, x0, args=(True,), jac_sparsity=seyreklik(), method="trf", x_scale="jac")
    else:
        # SE(3): ölçek değişkeni log s = 0'da sabit; yalnız 6 bileşen optimize edilir
        def art6(y):
            return artiklar(np.c_[y.reshape(-1, 6), np.zeros(N_D - 1)].ravel(), False)
        A6 = seyreklik().tocsr()[:, [c for c in range(7 * (N_D - 1)) if c % 7 != 6]]
        r = least_squares(art6, x0.reshape(-1, 7)[:, :6].ravel(), jac_sparsity=A6, method="trf", x_scale="jac")
        r.x = np.c_[r.x.reshape(-1, 6), np.zeros(N_D - 1)].ravel()
    sonuc[ad] = [gercek[0]] + paket_ac(r.x)
    print(f"{ad} poz grafı: {r.nfev} değerlendirme, {time.perf_counter() - t0:.2f} s")
Pg = np.array([g[2] for g in gercek])
for ad, d in (("ölü hesap", olu), ("SE(3) grafı", sonuc["SE(3)"]), ("Sim(3) grafı", sonuc["Sim(3)"])):
    Pe = np.array([v[2] for v in d])
    print(f"{ad:13s}: doğrudan konum RMSE = {np.sqrt(((Pe - Pg) ** 2).sum(1).mean()):.3f} m, "
          f"ATE Sim(3) = {ate(Pe, Pg)[0]:.3f} m, son-ilk açıklık = {np.linalg.norm(Pe[-1] - Pe[0]):.3f} m")
s_kestirim = np.array([v[0] for v in sonuc["Sim(3)"]])
print(f"Sim(3) grafının düğüm ölçekleri: ilk {s_kestirim[0]:.3f}, orta {s_kestirim[N_D // 2]:.3f}, "
      f"son {s_kestirim[-1]:.3f} (gerçek 1/lambda: {1 / lam[N_D // 2]:.3f}, {1 / lam[-1]:.3f})")
dongu = (Pg, np.array([v[2] for v in olu]), np.array([v[2] for v in sonuc["SE(3)"]]),
         np.array([v[2] for v in sonuc["Sim(3)"]]))

# ================================================================ 5. TUM verisi
baslik("5. TUM fr1_xyz: ilk 200 kare")
if not (TUM / "rgb.txt").exists():
    print(f"{TUM} yok. İndir ve aç: {TUM_ADRES}")
    sys.exit(1)


def oku_liste(yol):
    satir = [l.split() for l in open(yol, encoding="utf-8") if not l.startswith("#") and l.strip()]
    return np.array([float(s[0]) for s in satir]), [s[1:] for s in satir]


def eslestir(ta, tb, esik=0.02):
    """ta'daki her zamana tb'deki en yakını; |fark| < esik değilse -1."""
    j = np.clip(np.searchsorted(tb, ta), 1, len(tb) - 1)
    j = np.where(np.abs(tb[j - 1] - ta) < np.abs(tb[j] - ta), j - 1, j)
    return np.where(np.abs(tb[j] - ta) < esik, j, -1)


t_rgb, rgb_ad = oku_liste(TUM / "rgb.txt")
t_der, der_ad = oku_liste(TUM / "depth.txt")
t_gt, gt_deg = oku_liste(TUM / "groundtruth.txt")
gt_deg = np.array(gt_deg, float)
N_KARE = 200
t_rgb, rgb_ad = t_rgb[:N_KARE], rgb_ad[:N_KARE]
j_gt = eslestir(t_rgb, t_gt)
j_der = eslestir(t_rgb, t_der)
print(f"kare: {N_KARE}, süre {t_rgb[-1] - t_rgb[0]:.2f} s, yer gerçeği eşleşen {np.sum(j_gt >= 0)}, "
      f"derinlik eşleşen {np.sum(j_der >= 0)}")
print(f"en büyük zaman farkı: yer gerçeği {np.max(np.abs(t_gt[j_gt] - t_rgb)) * 1000:.1f} ms, "
      f"derinlik {np.max(np.abs(t_der[j_der] - t_rgb)) * 1000:.1f} ms")
T_gt = np.array([poz(Rotation.from_quat(g[3:7]).as_matrix(), g[:3]) for g in gt_deg[j_gt]])  # TUM: qx qy qz qw
yol_uzun = np.linalg.norm(np.diff(T_gt[:, :3, 3], axis=0), axis=1).sum()
print(f"yer gerçeği yol uzunluğu {yol_uzun:.3f} m, toplam dönme "
      f"{aci(T_gt[0, :3, :3], T_gt[-1, :3, :3]):.2f} derece (ilk-son)")

# ================================================================ 6. görsel odometri
baslik("6. Görsel odometri: ORB + esas matris + PnP")
orb_genis = cv2.ORB_create(3000, scaleFactor=1.2, nlevels=8, fastThreshold=12)


def izgara_orb(img, N=1000, sut=8, sat=6):
    """Izgara: her hücreden en güçlü ceil(N/48) nokta (Ders 0010'daki ORB-SLAM yaklaşımı)."""
    kp = orb_genis.detect(img, None)
    h, w = img.shape
    hucre = np.array([min(int(k.pt[1] * sat / h), sat - 1) * sut + min(int(k.pt[0] * sut / w), sut - 1) for k in kp])
    yanit = np.array([k.response for k in kp])
    kota = -(-N // (sut * sat))
    tut = []
    for h_ in np.unique(hucre):
        idx = np.where(hucre == h_)[0]
        tut += list(idx[np.argsort(-yanit[idx])][:kota])
    tut = sorted(tut, key=lambda i: -yanit[i])[:N]
    kp, des = orb_genis.compute(img, [kp[i] for i in tut])
    return kp, des


def hucre_doluluk(kp, sut=8, sat=6, h=480, w=640):
    return len({min(int(k.pt[1] * sat / h), sat - 1) * sut + min(int(k.pt[0] * sut / w), sut - 1) for k in kp})


t0 = time.perf_counter()
kareler = []
for i in range(N_KARE):
    img = cv2.imread(str(TUM / rgb_ad[i][0]), cv2.IMREAD_GRAYSCALE)
    kp, des = izgara_orb(img)
    ham = np.array([k.pt for k in kp], np.float32)
    duz = cv2.undistortPoints(ham.reshape(-1, 1, 2), K, DIST, P=K).reshape(-1, 2)
    der = cv2.imread(str(TUM / der_ad[j_der[i]][0]), cv2.IMREAD_UNCHANGED).astype(np.float64) / DERINLIK_OLCEK
    z = der[np.clip(np.round(ham[:, 1]).astype(int), 0, 479), np.clip(np.round(ham[:, 0]).astype(int), 0, 639)]
    kareler.append(dict(kp=duz, des=des, z=z, seviye=np.array([k.octave for k in kp])))
sure_orb = (time.perf_counter() - t0) / N_KARE * 1000
kp_v = cv2.ORB_create(1000).detect(cv2.imread(str(TUM / rgb_ad[0][0]), cv2.IMREAD_GRAYSCALE), None)
kp_g, _ = izgara_orb(cv2.imread(str(TUM / rgb_ad[0][0]), cv2.IMREAD_GRAYSCALE))
print(f"kare 0: varsayılan ORB(1000) dolu hücre {hucre_doluluk(kp_v)}/48; ızgaralı ORB dolu hücre {hucre_doluluk(kp_g)}/48")
print(f"okuma + ORB + bozulma giderme: kare başına {sure_orb:.1f} ms; ortalama nokta {np.mean([len(k['kp']) for k in kareler]):.0f}; "
      f"geçerli derinlikli oran {np.mean([np.mean(k['z'] > 0) for k in kareler]):.3f}")

bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)


def hamming_matris(A, B):
    a64 = np.ascontiguousarray(A).view(np.uint64)
    b64 = np.ascontiguousarray(B).view(np.uint64)
    return np.bitwise_count(a64[:, None, :] ^ b64[None, :, :]).sum(-1)


def izdus(T_cw, X):
    Xc = X @ T_cw[:3, :3].T + T_cw[:3, 3]
    u = Xc @ K.T
    return u[:, :2] / u[:, 2:3], Xc[:, 2]


def yonlendirilmis_arama(T_tahmin, harita_X, harita_des, kare, yaricap, esik_ham=60):
    """Sabit hız tahminiyle harita noktalarını izdüşür; yarıçap içindeki en yakın Hamming eşleşme."""
    u, z = izdus(T_tahmin, harita_X)
    gor = (z > 0.05) & (u[:, 0] >= 0) & (u[:, 0] < 640) & (u[:, 1] >= 0) & (u[:, 1] < 480)
    gi = np.where(gor)[0]
    if len(gi) == 0:
        return np.zeros(0, int), np.zeros(0, int), gor
    D = hamming_matris(harita_des[gi], kare["des"]).astype(float)
    uz = np.linalg.norm(u[gi][:, None, :] - kare["kp"][None, :, :], axis=2)
    D[uz > yaricap] = np.inf
    j = D.argmin(1)
    iyi = D[np.arange(len(gi)), j] <= esik_ham
    hi, kj, dd = gi[iyi], j[iyi], D[np.arange(len(gi)), j][iyi]
    sira = np.argsort(dd)                                  # bir kare noktası bir kez kullanılır
    _, ilk = np.unique(kj[sira], return_index=True)
    sec = sira[ilk]
    return hi[sec], kj[sec], gor


def pnp(T_tahmin, X, u):
    rv, _ = cv2.Rodrigues(T_tahmin[:3, :3])
    ok, rv, tv, ic = cv2.solvePnPRansac(X, u, K, None, rv.copy(), T_tahmin[:3, 3].reshape(3, 1).copy(),
                                        useExtrinsicGuess=True, iterationsCount=200, reprojectionError=3.0,
                                        confidence=0.999, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok or ic is None or len(ic) < 15:
        return None, np.zeros(0, int)
    ic = ic.ravel()
    rv, tv = cv2.solvePnPRefineLM(X[ic], u[ic], K, None, rv, tv)
    return poz(cv2.Rodrigues(rv)[0], tv.ravel()), ic


def ucgenle(T1, T2, u1, u2):
    P1, P2 = K @ T1[:3], K @ T2[:3]
    Xh = cv2.triangulatePoints(P1, P2, u1.T.astype(float), u2.T.astype(float))
    X = (Xh[:3] / Xh[3]).T
    v1, z1 = izdus(T1, X)
    v2, z2 = izdus(T2, X)
    c1, c2 = -T1[:3, :3].T @ T1[:3, 3], -T2[:3, :3].T @ T2[:3, 3]
    r1, r2 = X - c1, X - c2
    cos_a = np.sum(r1 * r2, 1) / (np.linalg.norm(r1, axis=1) * np.linalg.norm(r2, axis=1) + 1e-12)
    iyi = ((z1 > 0) & (z2 > 0) & (np.linalg.norm(v1 - u1, axis=1) < 2.0) & (np.linalg.norm(v2 - u2, axis=1) < 2.0)
           & (cos_a < np.cos(np.radians(1.0))))           # paralaks açısı > 1 derece
    return X, iyi


def odometri(kip):
    """kip: 'mono' ya da 'rgbd'. Dönüş: T_cw listesi (kare başına), ana kare indisleri, istatistik."""
    T = [None] * N_KARE
    ist = dict(ic=[], sure=[], kayip=0, genis=0)
    if kip == "rgbd":
        k0 = kareler[0]
        g = (k0["z"] > 0.1) & (k0["z"] < 5)
        Xn = cv2.undistortPoints(k0["kp"][g].reshape(-1, 1, 2), K, None).reshape(-1, 2)  # K^-1 u
        harita_X = np.c_[Xn, np.ones(len(Xn))] * k0["z"][g][:, None]
        harita_des = k0["des"][g]
        T[0] = np.eye(4)
        bas = 1
        ana = [0]
    else:
        k0 = kareler[0]
        for j in range(5, 60):                           # başlangıç: yeterli paralaks
            m = bf.match(k0["des"], kareler[j]["des"])
            i1 = np.array([x.queryIdx for x in m])
            i2 = np.array([x.trainIdx for x in m])
            u1, u2 = k0["kp"][i1], kareler[j]["kp"][i2]
            if np.median(np.linalg.norm(u1 - u2, axis=1)) < 20:
                continue
            E, mk = cv2.findEssentialMat(u1, u2, K, cv2.RANSAC, 0.999, 1.0)
            _, R, t, mk = cv2.recoverPose(E, u1, u2, K, mask=mk)
            mk = mk.ravel() > 0
            T1, T2 = np.eye(4), poz(R, t.ravel())
            X, iyi = ucgenle(T1, T2, u1[mk], u2[mk])
            if iyi.sum() >= 100:
                break
        print(f"  tek kamera başlangıcı: kare 0 ve kare {j}; medyan kayma "
              f"{np.median(np.linalg.norm(u1 - u2, axis=1)):.1f} px; E iç değer {mk.sum()}, üçgenlenen {iyi.sum()}")
        harita_X = X[iyi]
        harita_des = kareler[j]["des"][i2[mk][iyi]]
        T[0], T[j] = T1, T2
        # aradaki kareler PnP ile
        for i in range(1, j):
            hi, kj, _ = yonlendirilmis_arama(T[i - 1], harita_X, harita_des, kareler[i], 80)
            Ti, ic = pnp(T[i - 1], harita_X[hi], kareler[i]["kp"][kj].astype(float))
            T[i] = Ti if Ti is not None else T[i - 1]
        bas = j + 1
        ana = [0, j]
    gorulen = np.zeros(len(harita_X))
    bulunan = np.zeros(len(harita_X))
    dogum = np.full(len(harita_X), len(ana))
    ref_ic = None
    son_ana = ana[-1]
    for i in range(bas, N_KARE):
        t0 = time.perf_counter()
        V = T[i - 1] @ np.linalg.inv(T[i - 2]) if i >= 2 and T[i - 2] is not None else np.eye(4)
        T_tah = V @ T[i - 1]                              # sabit hız modeli
        hi, kj, gor = yonlendirilmis_arama(T_tah, harita_X, harita_des, kareler[i], 15)
        if len(hi) < 50:                                  # az eşleşme: pencereyi büyüt
            hi, kj, gor = yonlendirilmis_arama(T_tah, harita_X, harita_des, kareler[i], 60)
            ist["genis"] += 1
        Ti, ic = pnp(T_tah, harita_X[hi], kareler[i]["kp"][kj].astype(float))
        if Ti is None:
            ist["kayip"] += 1
            T[i] = T_tah
            ist["ic"].append(0)
            continue
        T[i] = Ti
        gorulen[gor] += 1
        bulunan[hi[ic]] += 1
        harita_des[hi[ic]] = kareler[i]["des"][kj[ic]]    # tanımlayıcıyı son gözlemle güncelle
        n_ic = len(ic)
        ist["ic"].append(n_ic)
        if ref_ic is None:
            ref_ic = n_ic
        # ana kare kararı: referansın %90'ından az nokta ya da 20 kare geçti
        if n_ic < 0.9 * ref_ic or i - son_ana >= 20:
            kullanilan = np.zeros(len(kareler[i]["kp"]), bool)
            kullanilan[kj[ic]] = True
            if kip == "rgbd":
                k = kareler[i]
                g = (~kullanilan) & (k["z"] > 0.1) & (k["z"] < 5)
                Xn = cv2.undistortPoints(k["kp"][g].reshape(-1, 1, 2), K, None).reshape(-1, 2)
                Xc = np.c_[Xn, np.ones(len(Xn))] * k["z"][g][:, None]
                Twc = np.linalg.inv(Ti)
                yeni_X = Xc @ Twc[:3, :3].T + Twc[:3, 3]
                yeni_des = k["des"][g]
            else:
                ka = kareler[son_ana]
                m = bf.match(ka["des"], kareler[i]["des"][~kullanilan])
                bos = np.where(~kullanilan)[0]
                i1 = np.array([x.queryIdx for x in m if x.distance < 50], int)
                i2 = bos[np.array([x.trainIdx for x in m if x.distance < 50], int)]
                X, iyi = ucgenle(T[son_ana], Ti, ka["kp"][i1], kareler[i]["kp"][i2])
                yeni_X, yeni_des = X[iyi], kareler[i]["des"][i2[iyi]]
            # yeni noktaları ekle; yakın zamanda doğmuş ve az bulunan noktaları sil
            sil = (dogum <= len(ana) - 2) & (gorulen > 0) & (bulunan / np.maximum(gorulen, 1) < 0.25)
            harita_X = np.r_[harita_X[~sil], yeni_X]
            harita_des = np.r_[harita_des[~sil], yeni_des]
            gorulen = np.r_[gorulen[~sil], np.zeros(len(yeni_X))]
            bulunan = np.r_[bulunan[~sil], np.zeros(len(yeni_X))]
            dogum = np.r_[dogum[~sil], np.full(len(yeni_X), len(ana) + 1)]
            ana.append(i)
            son_ana = i
            ref_ic = None
        ist["sure"].append((time.perf_counter() - t0) * 1000)
    ist["harita"] = len(harita_X)
    return np.array(T), ana, ist


sonuc_vo = {}
for kip in ("mono", "rgbd"):
    t0 = time.perf_counter()
    T_cw, ana, ist = odometri(kip)
    T_wc = np.array([np.linalg.inv(x) for x in T_cw])
    sonuc_vo[kip] = (T_wc, ana)
    print(f"  {kip}: ana kare {len(ana)}, harita noktası {ist['harita']}, kayıp kare {ist['kayip']}, "
          f"geniş arama {ist['genis']}, medyan PnP iç değer {np.median(ist['ic']):.0f}, "
          f"izleme medyan {np.median(ist['sure']):.1f} ms/kare, toplam {time.perf_counter() - t0:.1f} s")
    with open(CIKTI / f"0024_vo_{kip}.txt", "w", encoding="utf-8") as f:   # TUM biçimi: t tx ty tz qx qy qz qw
        for ts, Tw in zip(t_rgb, T_wc):
            q = Rotation.from_matrix(Tw[:3, :3]).as_quat()
            f.write(f"{ts:.6f} " + " ".join(f"{v:.6f}" for v in (*Tw[:3, 3], *q)) + "\n")

# ================================================================ 7. değerlendirme
baslik("7. Değerlendirme: ATE ve RPE")


def degerlendir(ad, t_est, T_est, olcek, yaz=True):
    """t_est: zaman damgaları, T_est: (n, 4, 4) kameradan dünyaya. Yer gerçeğiyle zaman eşlemesi yapılır."""
    j = eslestir(t_est, t_gt)
    g = j >= 0
    Tq = np.array([poz(Rotation.from_quat(x[3:7]).as_matrix(), x[:3]) for x in gt_deg[j[g]]])
    Tp = T_est[g]
    h, s, R, t, art = ate(Tp[:, :3, 3], Tq[:, :3, 3], olcek)
    # RPE: tahmini hizalama ölçeğiyle ölçekle (dönme ve öteleme göreli olduğu için R, t gerekmez)
    adim_1s = max(1, int(round(1.0 / np.median(np.diff(t_est[g])))))
    r1 = rpe(Tq, Tp, 1, s)
    rs = rpe(Tq, Tp, adim_1s, s)
    if yaz:
        print(f"{ad:22s}: n = {g.sum():3d}, hizalama {'Sim(3)' if olcek else 'SE(3)'}, s = {s:.4f}, "
              f"ATE RMSE = {h * 100:.2f} cm (medyan {np.median(art) * 100:.2f}, en çok {art.max() * 100:.2f}); "
              f"RPE(1 kare) = {r1[0] * 100:.2f} cm / {r1[1]:.3f} derece; "
              f"RPE({adim_1s} kare = 1 s) = {rs[0] * 100:.2f} cm / {rs[1]:.3f} derece")
    return h, s, art, Tq, Tp


T_mono, ana_mono = sonuc_vo["mono"]
T_rgbd, ana_rgbd = sonuc_vo["rgbd"]
h_m, s_m, art_m, Tq_m, Tp_m = degerlendir("tek kamera", t_rgb, T_mono, True)
degerlendir("tek kamera (SE(3), yanlış)", t_rgb, T_mono, False)
h_r, s_r, art_r, Tq_r, Tp_r = degerlendir("RGB-D", t_rgb, T_rgbd, False)
s_r7 = degerlendir("RGB-D (Sim(3))", t_rgb, T_rgbd, True)[1]
degerlendir("tek kamera, ana kareler", t_rgb[ana_mono], T_mono[ana_mono], True)
print(f"RGB-D ölçek hatası |1 - s| = {abs(1 - s_r7):.4f}; tek kamerada s, VO birimini metreye çevirir (1 birim = {s_m * 100:.2f} cm)")
# dosyadan okuyarak aynı ölçüm (ORB-SLAM3 çıktısı da bu biçimde)


def oku_tum(yol):
    t_, d_ = oku_liste(yol)
    d_ = np.array(d_, float)
    return t_, np.array([poz(Rotation.from_quat(x[3:7]).as_matrix(), x[:3]) for x in d_])


t_dosya, T_dosya = oku_tum(CIKTI / "0024_vo_rgbd.txt")
h_dosya = degerlendir("RGB-D (dosyadan)", t_dosya, T_dosya, False, yaz=False)[0]
print(f"dosyadan okunan RGB-D yörüngesi ATE = {h_dosya * 100:.2f} cm (bellekteki ile fark {abs(h_dosya - h_r) * 100:.4f} cm)")

# pencere ölçeği: 40 karelik pencerelerde ayrı Sim(3)
print("40 karelik pencerelerde Sim(3) ölçeği (ölçek kayması):")
pencere = []
for b in range(0, N_KARE - 40 + 1, 20):
    sm = umeyama(Tp_m[b:b + 40, :3, 3], Tq_m[b:b + 40, :3, 3])[0]
    sr = umeyama(Tp_r[b:b + 40, :3, 3], Tq_r[b:b + 40, :3, 3])[0]
    pencere.append((b, sm, sr))
pencere = np.array(pencere)
print("  başlangıç kare :", " ".join(f"{int(b):6d}" for b in pencere[:, 0]))
print("  tek kamera s   :", " ".join(f"{v:6.3f}" for v in pencere[:, 1]))
print("  RGB-D s        :", " ".join(f"{v:6.3f}" for v in pencere[:, 2]))
print(f"  tek kamera s oranı en büyük/en küçük = {pencere[:, 1].max() / pencere[:, 1].min():.3f}; "
      f"RGB-D = {pencere[:, 2].max() / pencere[:, 2].min():.3f}")

# ================================================================ 8. yer tanıma
baslik("8. Kelime torbası ile yer tanıma")
rng = np.random.default_rng(0)
tum_des = np.concatenate([k["des"][rng.choice(len(k["des"]), 200, replace=False)] for k in kareler[::2]])
K_SOZ = 256


def k_cogunluk(D, k, yineleme, rng):
    """İkili k-ortanca (k-majority): atama Hamming ile, merkez bit çoğunluğu ile."""
    bit = np.unpackbits(D, axis=1)
    merkez = bit[rng.choice(len(bit), k, replace=False)]
    for _ in range(yineleme):
        etiket = hamming_matris(D, np.packbits(merkez, axis=1)).argmin(1)
        for w in range(k):
            uye = bit[etiket == w]
            if len(uye):
                merkez[w] = (uye.mean(0) > 0.5).astype(np.uint8)
    return np.packbits(merkez, axis=1)


t0 = time.perf_counter()
sozluk = k_cogunluk(tum_des, K_SOZ, 8, rng)
print(f"sözlük: {len(tum_des)} tanımlayıcı, {K_SOZ} kelime, {time.perf_counter() - t0:.1f} s")
sayim = np.zeros((N_KARE, K_SOZ))
for i, k in enumerate(kareler):
    w = hamming_matris(k["des"], sozluk).argmin(1)
    sayim[i] = np.bincount(w, minlength=K_SOZ)
n_w = (sayim > 0).sum(0)
idf = np.log(N_KARE / np.maximum(n_w, 1))
v = sayim / sayim.sum(1, keepdims=True) * idf          # tf-idf
v = v / np.abs(v).sum(1, keepdims=True)                # L1 normalleştirme
skor = 1 - 0.5 * np.abs(v[:, None, :] - v[None, :, :]).sum(2)
print(f"idf aralığı: {idf.min():.3f} - {idf.max():.3f}; hiç görülmeyen kelime {np.sum(n_w == 0)}")
konum = Tq_r[:, :3, 3]
uzak = np.linalg.norm(konum[:, None] - konum[None], axis=2)
bakis = np.array([[aci(Tq_r[a, :3, :3], Tq_r[b, :3, :3]) for b in range(N_KARE)] for a in range(N_KARE)])
dogru, toplam, uz_sec, uz_rast = 0, 0, [], []
for q in range(60, N_KARE):
    aday = np.arange(0, q - 30)                         # yakın zamanlı (kovizibl) kareler dışlanır
    b = aday[np.argmax(skor[q, aday])]
    toplam += 1
    dogru += (uzak[q, b] < 0.10) and (bakis[q, b] < 10)
    uz_sec.append(uzak[q, b])
    uz_rast.append(np.median(uzak[q, aday]))
print(f"sorgu kare 60-199, adaylar en az 30 kare eski: doğru yer (< 10 cm ve < 10 derece) {dogru}/{toplam}")
print(f"seçilen karenin medyan uzaklığı {np.median(uz_sec) * 100:.1f} cm; adayların medyan uzaklığı {np.median(uz_rast) * 100:.1f} cm")
print(f"skor: ardışık kareler medyan {np.median(np.diag(skor, 1)):.3f}; bütün çiftler medyan {np.median(skor):.3f}")

# ================================================================ 9. ORB-SLAM3 çıktısı
baslik("9. ORB-SLAM3 yörüngesi")
if len(sys.argv) > 1:
    t_o, T_o = oku_tum(sys.argv[1])
    kip = sys.argv[2] if len(sys.argv) > 2 else "mono"
    degerlendir(f"ORB-SLAM3 ({kip})", t_o, T_o, kip == "mono")
else:
    print("Dosya verilmedi. ORB-SLAM3 bu makinede çalıştırılmadı (Windows paketi yok).")
    print("Linux'ta üretilen CameraTrajectory.txt / KeyFrameTrajectory.txt ile: "
          "python 0024_slam_degerlendirme.py KeyFrameTrajectory.txt mono")

# ================================================================ şekiller
fig, ax = plt.subplots(1, 2, figsize=(12, 4.8))
s_m_, R_m_, t_m_ = umeyama(Tp_m[:, :3, 3], Tq_m[:, :3, 3])[:3]
_, R_r_, t_r_ = umeyama(Tp_r[:, :3, 3], Tq_r[:, :3, 3], olcek=False)[:3]
hm = s_m_ * Tp_m[:, :3, 3] @ R_m_.T + t_m_
hr = Tp_r[:, :3, 3] @ R_r_.T + t_r_
g = Tq_m[:, :3, 3]
ax[0].plot(g[:, 0], g[:, 1], "k-", lw=2, label="yer gerçeği")
ax[0].plot(hr[:, 0], hr[:, 1], "-", color="tab:blue", label=f"RGB-D VO, SE(3) (ATE {h_r * 100:.1f} cm)")
ax[0].plot(hm[:, 0], hm[:, 1], "-", color="tab:orange", label=f"tek kamera VO, Sim(3) (ATE {h_m * 100:.1f} cm)")
ax[0].set_xlabel("x (m)"); ax[0].set_ylabel("y (m)"); ax[0].axis("equal"); ax[0].legend(fontsize=8)
ax[0].set_title("TUM fr1_xyz, ilk 200 kare (kuşbakışı)")
ax[1].plot(t_rgb - t_rgb[0], art_r * 100, color="tab:blue", label="RGB-D")
ax[1].plot(t_rgb - t_rgb[0], art_m * 100, color="tab:orange", label="tek kamera")
ax[1].set_xlabel("zaman (s)"); ax[1].set_ylabel("hizalama sonrası konum hatası (cm)")
ax[1].legend(); ax[1].set_title("Kare başına mutlak hata")
fig.tight_layout(); fig.savefig(CIKTI / "0024_yorunge.png", dpi=110); plt.close(fig)

fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
ax[0].plot(pencere[:, 0], pencere[:, 1] / pencere[0, 1], "o-", color="tab:orange", label="tek kamera (ilk pencereye göre)")
ax[0].plot(pencere[:, 0], pencere[:, 2], "s-", color="tab:blue", label="RGB-D")
ax[0].axhline(1, color="gray", lw=0.8); ax[0].set_xlabel("pencere başlangıç karesi")
ax[0].set_ylabel("pencere Sim(3) ölçeği"); ax[0].legend(fontsize=8); ax[0].set_title("Ölçek kayması (TUM)")
ax[1].loglog(kt[:, 0], kt[:, 1], "o-", label="ATE SE(3)")
ax[1].loglog(kt[:, 0], kt[:, 2], "s-", label="RPE (1 adım)")
ax[1].set_xticks(kt[:, 0], [str(int(v)) for v in kt[:, 0]]); ax[1].minorticks_off()
ax[1].set_xlabel("yörünge uzunluğu (adım)"); ax[1].set_ylabel("m"); ax[1].legend()
ax[1].set_title(f"Sentetik kayma: ATE eğimi {egim:.2f}")
Pg_, Po_, Pse_, Psi_ = dongu
ax[2].plot(Pg_[:, 0], Pg_[:, 1], "k-", lw=2, label="gerçek")
ax[2].plot(Po_[:, 0], Po_[:, 1], "--", color="gray", label="ölü hesap")
ax[2].plot(Pse_[:, 0], Pse_[:, 1], "-", color="tab:red", label="SE(3) grafı")
ax[2].plot(Psi_[:, 0], Psi_[:, 1], "-", color="tab:green", label="Sim(3) grafı")
ax[2].axis("equal"); ax[2].legend(fontsize=8); ax[2].set_title("Döngü kapatma, ölçek kayması")
fig.tight_layout(); fig.savefig(CIKTI / "0024_kayma.png", dpi=110); plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
im = ax[0].imshow(skor, cmap="viridis"); fig.colorbar(im, ax=ax[0], fraction=0.046)
ax[0].set_title("Kelime torbası skoru (L1)"); ax[0].set_xlabel("kare"); ax[0].set_ylabel("kare")
im = ax[1].imshow(uzak * 100, cmap="magma_r"); fig.colorbar(im, ax=ax[1], fraction=0.046)
ax[1].set_title("Yer gerçeği kamera uzaklığı (cm)"); ax[1].set_xlabel("kare")
fig.tight_layout(); fig.savefig(CIKTI / "0024_yer_tanima.png", dpi=110); plt.close(fig)
print("\nŞekiller: 0024_yorunge.png, 0024_kayma.png, 0024_yer_tanima.png")
