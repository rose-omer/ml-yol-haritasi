"""Ders 0023 — Hareketten yapı ve COLMAP.

Bölümler:
  1. Elle örnek: P3P kosinüs yasası, başlangıç çifti oranı, üçgenleme açısı,
     yeniden izdüşüm hatası, RANSAC yineleme sayısı, sonraki en iyi görüntü puanı, kayma
  2. EPnP (NumPy) ve OpenCV: gürültüsüz/gürültülü sentetik veri, solvePnPRansac ile aykırı değer
  3. Video kare seçimi: bulanıklık (Laplace varyansı) ve örtüşme oranı (TUM fr1_xyz, ilk 200 kare -> 50)
  4. Küçük artımlı SfM (NumPy + OpenCV): başlangıç çifti, üçüncü görüntü PnP, üçgenleme süzgeci
  5. Artımlı SfM'in tamamı: demet ayarı sıklığı ve birikimli kayma (yer gerçeğiyle)
  6. COLMAP (pycolmap): öznitelik, ardışık eşleme, veritabanı, mapper, çıktı dosyaları
  7. COLMAP: tam eşleme süresi, küresel SfM (GLOMAP), bozulma parametresi tuzağı
Veri: TUM RGB-D freiburg1_xyz (asama-4/veri/tum/). Yalnız CPU, birkaç dakika. Tohum sabit.
"""
import shutil
import sqlite3
import sys
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")   # Windows konsolunda Türkçe harf

KOK = Path(__file__).resolve().parent.parent          # asama-4
TUM = KOK / "veri/tum/rgbd_dataset_freiburg1_xyz"
CIKTI = KOK / "kod/cikti"
CALISMA = KOK / ".denetim/0023_colmap"               # COLMAP ara dosyaları (yalnız bu ders)
CIKTI.mkdir(parents=True, exist_ok=True)
np.set_printoptions(precision=4, suppress=True)
RNG = np.random.default_rng(23)
cv2.setRNGSeed(23)

# TUM fr1 renk kamerası (https://cvg.cit.tum.de/data/datasets/rgbd-dataset/file_formats)
K = np.array([[517.3, 0, 318.6], [0, 516.5, 255.3], [0, 0, 1.0]])
DIST = np.array([0.2624, -0.9531, -0.0054, 0.0026, 1.1633])   # k1 k2 p1 p2 k3


def baslik(s):
    print("\n" + "=" * 70 + "\n" + s + "\n" + "=" * 70)


# ---------------------------------------------------------------- ortak geometri
def rodrigues(r):
    """N x 3 dönme vektöründen N x 3 x 3 dönme matrisi (SZ (2.34))."""
    r = np.atleast_2d(r)
    th = np.linalg.norm(r, axis=1)[:, None, None]
    k = np.where(th > 1e-12, r[:, :, None] / np.maximum(th, 1e-12), 0)[:, :, 0]
    Kx = np.zeros((len(r), 3, 3))
    Kx[:, 0, 1], Kx[:, 0, 2], Kx[:, 1, 2] = -k[:, 2], k[:, 1], -k[:, 0]
    Kx[:, 1, 0], Kx[:, 2, 0], Kx[:, 2, 1] = k[:, 2], -k[:, 1], k[:, 0]
    return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx


def izdusur(R, t, X, Kmat=K):
    """X (N x 3) -> piksel (N x 2) ve derinlik (N,)."""
    Xc = X @ R.T + t
    uv = Xc @ Kmat.T
    return uv[:, :2] / uv[:, 2:3], Xc[:, 2]


def ucgen_acisi(c1, c2, X):
    """COLMAP (3): iki kamera merkezinden noktaya ışınlar arası açı (derece)."""
    a = c1 - X
    b = c2 - X
    cosa = np.sum(a * b, axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    return np.degrees(np.arccos(np.clip(cosa, -1, 1)))


def ransac_yineleme(p, w, s):
    return int(np.ceil(np.log(1 - p) / np.log(1 - w ** s)))


def procrustes(A, B):
    """B ~ R A + t (SZ §6.1.5, (6.32)): ağırlık merkezi + SVD, det düzeltmesi."""
    ca, cb = A.mean(0), B.mean(0)
    C = (B - cb).T @ (A - ca)
    U, _, Vt = np.linalg.svd(C)
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    return R, cb - R @ ca


def aci_farki(Ra, Rb):
    c = (np.trace(Ra.T @ Rb) - 1) / 2
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


# ---------------------------------------------------------------- 1. elle örnek
def elle_ornek():
    baslik("1. Elle örnek")
    print("-- 1a. P3P: kosinüs yasası (SZ (6.36)-(6.40))")
    P = np.array([[0, 0, 2.0], [2, 0, 4], [0, 2, 4]])
    d = np.linalg.norm(P, axis=1)
    xh = P / d[:, None]
    print("birim yönler x̂_i:\n", xh)
    print("d_i (gerçek):", d)
    for i, j in [(0, 1), (0, 2), (1, 2)]:
        cij = xh[i] @ xh[j]
        dij2 = np.sum((P[i] - P[j]) ** 2)
        f = d[i] ** 2 + d[j] ** 2 - 2 * d[i] * d[j] * cij - dij2
        print(f"  ({i+1},{j+1}): c_ij = {cij:.4f}  d_ij^2 = {dij2:.1f}  f_ij = {f:.2e}")
    # cv2.solveP3P: K = I, piksel = normalleştirilmiş koordinat
    uv = P[:, :2] / P[:, 2:3]
    n, rv, tv = cv2.solveP3P(P, uv, np.eye(3), None, cv2.SOLVEPNP_P3P)
    print(f"cv2.solveP3P çözüm sayısı: {n}")
    for k in range(n):
        R = cv2.Rodrigues(rv[k])[0]
        print(f"  çözüm {k}: dönme açısı = {np.degrees(np.linalg.norm(rv[k])):.3f}°, t = {tv[k].ravel()}, "
              f"derinlikler = {(P @ R.T + tv[k].ravel())[:, 2]}")
    # dördüncü nokta ile ayırt etme
    n2 = cv2.solveP3P(P, uv, np.eye(3), None, cv2.SOLVEPNP_AP3P)[0]
    print(f"cv2.solveP3P (AP3P) çözüm sayısı: {n2}")
    P4 = np.array([1.0, 1.0, 3.0])
    for k in range(n):
        R = cv2.Rodrigues(rv[k])[0]
        q, _ = izdusur(R, tv[k].ravel(), P4[None], np.eye(3))
        print(f"  4. nokta (1, 1, 3) çözüm {k} ile: izdüşüm {q[0]}  (ölçülen {P4[:2]/P4[2]})")

    print("\n-- 1b. Başlangıç çifti: N_H/N_E oranı (COLMAP §4.1, eşik 0,8)")
    for NE, NH in [(420, 380), (400, 200)]:
        r = NH / NE
        print(f"  N_E = {NE}, N_H = {NH}: oran = {r:.3f} -> {'RED (düzlem/dönme)' if r >= 0.8 else 'kabul'}")
    print("\n-- 1c. Üçgenleme açısı, COLMAP (3)")
    ta, tb, X = np.array([0, 0, 0.0]), np.array([0.2, 0, 0]), np.array([0.1, 0, 1.0])
    a, b = ta - X, tb - X
    cosa = a @ b / (np.linalg.norm(a) * np.linalg.norm(b))
    print(f"  a = {a}, b = {b}, a·b = {a @ b:.4f}, |a||b| = {np.linalg.norm(a)*np.linalg.norm(b):.4f}, "
          f"cos α = {cosa:.4f}, α = {np.degrees(np.arccos(cosa)):.2f}°")
    print("\n-- 1d. Derinlik ve yeniden izdüşüm hatası, COLMAP (4)-(5)")
    Pm = np.hstack([np.eye(3), np.zeros((3, 1))])
    Xh = np.array([0.1, 0.2, 2.0, 1.0])
    xyz = Pm @ Xh
    xbar = np.array([0.052, 0.099])
    e = np.linalg.norm(xbar - xyz[:2] / xyz[2])
    print(f"  derinlik d = {xyz[2]:.1f}, izdüşüm = {xyz[:2]/xyz[2]}, ölçüm = {xbar}, "
          f"e = {e:.6f} (normalleştirilmiş), f = 500 ile {500*e:.3f} px")
    print("\n-- 1e. RANSAC yineleme sayısı N = ln(1-p)/ln(1-w^s), p = 0,99, w = 0,5")
    for s, ad in [(3, "P3P"), (4, "P3P + 1 ayırt edici"), (5, "beş nokta E"), (6, "DLT PnP"), (8, "sekiz nokta F")]:
        print(f"  s = {s} ({ad}): N = {ransac_yineleme(0.99, 0.5, s)}")
    print("\n-- 1f. Sonraki en iyi görüntü puanı (COLMAP §4.2), N_L = 2, G_l = 2^l, w_l = G_l^2")
    for ad, pts in [("toplu", np.array([[0.1, 0.1], [0.2, 0.15], [0.3, 0.3], [0.15, 0.4]])),
                    ("dağınık", np.array([[0.1, 0.1], [0.9, 0.15], [0.2, 0.8], [0.7, 0.7]]))]:
        print(f"  {ad}: puan = {nbv_puan(pts, 2, ayrinti=True)}")
    print("\n-- 1g. Kayma: her adımda %1 ölçek hatası, 49 adım")
    print(f"  1,01^49 = {1.01**49:.4f}")
    print("\n-- 1h. Dönme ortalaması (chordal, spektral): 3 kamera")
    Rs = [np.eye(3), rodrigues(np.array([0, 0, np.pi / 2]))[0], rodrigues(np.array([np.pi / 2, 0, 0]))[0]]
    G = np.zeros((9, 9))
    for i in range(3):
        for j in range(3):
            G[3 * i:3 * i + 3, 3 * j:3 * j + 3] = Rs[i] @ Rs[j].T       # R_i R_j^T (göreli ölçümler)
    w, V = np.linalg.eigh(G)
    print(f"  G özdeğerleri: {np.abs(w).round(6)}")
    Y = V[:, -3:] * np.sqrt(3)
    Rh = []
    for i in range(3):
        U, _, Wt = np.linalg.svd(Y[3 * i:3 * i + 3])
        B = U @ Wt
        Rh.append(B * np.sign(np.linalg.det(B)))
    Q = Rh[0].T                                     # ayar: ilk kamerayı I yap
    print("  kurtarılan R_i Q ile gerçeğin farkı, Frobenius normu: " +
          ", ".join(f"{np.linalg.norm(Rh[i] @ Q - Rs[i]):.2e}" for i in range(3)))

    print("\n-- 1i. Öteleme ortalaması (doğrusal, izdüşüm kısıtı): 4 kamera, 6 çift")
    c = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0.5]])
    Rs = [np.eye(3), rodrigues(np.radians([0, 0, 30]))[0], rodrigues(np.radians([20, 0, 0]))[0],
          rodrigues(np.radians([0, -15, 0]))[0]]
    ciftler = [(i, j) for i in range(4) for j in range(i + 1, 4)]
    A = np.zeros((3 * len(ciftler), 12))
    for k, (i, j) in enumerate(ciftler):
        tij = Rs[j] @ (c[i] - c[j])                   # X^j = R_ij X^i + t_ij (Ders 16)
        tij /= np.linalg.norm(tij)                    # yalnız yön bilinir
        v = -Rs[j].T @ tij                            # c_i -> c_j yönü, dünya çerçevesinde
        if (i, j) == (0, 1):
            u = c[j] - c[i]
            print(f"  çift (1,2): R_j^T t̂_ij · (c_i - c_j)/|.| = {(Rs[j].T @ tij) @ -u / np.linalg.norm(u):.4f}; "
                  f"R_i^T t̂_ij ile = {(Rs[i].T @ tij) @ -u / np.linalg.norm(u):.4f}")
        Pv = np.eye(3) - np.outer(v, v)               # v'ye dik bileşeni ölçer
        A[3 * k:3 * k + 3, 3 * j:3 * j + 3] = Pv
        A[3 * k:3 * k + 3, 3 * i:3 * i + 3] = -Pv
    _, sv, Vt = np.linalg.svd(A[:, 3:])               # ayar: c_1 = 0; ölçek: |x| = 1
    x = Vt[-1].reshape(3, 3)
    ch = np.vstack([np.zeros(3), x])
    if sum((ch[j] - ch[i]) @ (c[j] - c[i]) for i, j in ciftler) < 0:   # işaret: yönlerle aynı
        ch = -ch
    print(f"  A boyutu {A.shape} (c_1 atılınca {A[:, 3:].shape}); en küçük iki tekil değer: {sv[-2:]}")
    ch *= np.linalg.norm(c[1]) / np.linalg.norm(ch[1])    # ölçeği |c_2 - c_1| ile karşılaştır
    print("  kurtarılan merkezler (|c_2 - c_1| = 1 ölçeğinde):\n", ch)
    print(f"  gerçekle en büyük fark: {np.abs(ch - c).max():.2e}")


def nbv_puan(pts01, L, ayrinti=False):
    """pts01: [0,1)^2 içinde görünen noktalar. Her düzeyde dolu hücre sayısı x G_l^2."""
    S = 0
    for l in range(1, L + 1):
        Kl = 2 ** l
        hucre = np.unique(np.floor(np.clip(pts01, 0, 1 - 1e-9) * Kl).astype(int), axis=0)
        if ayrinti:
            print(f"    düzey {l}: G = {Kl}, dolu hücre = {len(hucre)}, katkı = {len(hucre)} x {Kl*Kl} = {len(hucre)*Kl*Kl}")
        S += len(hucre) * Kl * Kl
    return S


# ---------------------------------------------------------------- 2. EPnP
def epnp(Xw, uv, Kmat):
    """EPnP, tek boş uzay vektörlü (N = 1) durum. Döner: R, t."""
    n = len(Xw)
    c1 = Xw.mean(0)
    U, S, Vt = np.linalg.svd(Xw - c1, full_matrices=False)
    C = np.vstack([c1, c1 + (S[:, None] / np.sqrt(n)) * Vt])    # 4 x 3 denetim noktası
    Ch = np.vstack([C.T, np.ones(4)])                             # 4 x 4
    alfa = np.linalg.solve(Ch, np.vstack([Xw.T, np.ones(n)])).T   # n x 4, satır toplamı 1
    fu, fv, uc, vc = Kmat[0, 0], Kmat[1, 1], Kmat[0, 2], Kmat[1, 2]
    M = np.zeros((2 * n, 12))
    for j in range(4):
        M[0::2, 3 * j] = alfa[:, j] * fu
        M[0::2, 3 * j + 2] = alfa[:, j] * (uc - uv[:, 0])
        M[1::2, 3 * j + 1] = alfa[:, j] * fv
        M[1::2, 3 * j + 2] = alfa[:, j] * (vc - uv[:, 1])
    v = np.linalg.svd(M)[2][-1].reshape(4, 3)                    # kamera çerçevesinde denetim noktaları (ölçeksiz)
    dv, dw = [], []
    for i in range(4):
        for j in range(i + 1, 4):
            dv.append(np.linalg.norm(v[i] - v[j]))
            dw.append(np.linalg.norm(C[i] - C[j]))
    dv, dw = np.array(dv), np.array(dw)
    beta = dv @ dw / (dv @ dv)
    Cc = beta * v
    Xc = alfa @ Cc
    if np.median(Xc[:, 2]) < 0:                                   # derinlik pozitif olmalı
        Xc = -Xc
    R, t = procrustes(Xw, Xc)
    return R, t, M


def bolum_epnp():
    baslik("2. EPnP (NumPy) ve OpenCV")
    n = 60
    Rg = rodrigues(np.array([0.1, -0.2, 0.05]))[0]
    tg = np.array([0.2, -0.1, 4.0])
    Xw = RNG.uniform([-1.5, -1.0, -1.0], [1.5, 1.0, 1.0], (n, 3))
    uv0, z = izdusur(Rg, tg, Xw)
    print(f"{n} nokta, derinlik aralığı {z.min():.2f}-{z.max():.2f} m, K = TUM fr1")
    R, t, M = epnp(Xw, uv0, K)
    sv = np.linalg.svd(M, compute_uv=False)
    print(f"M boyutu {M.shape}; en küçük üç tekil değer: {sv[-3:]}")
    e_R, e_t = aci_farki(R, Rg), np.linalg.norm(t - tg)
    print(f"gürültüsüz NumPy EPnP: dönme hatası {e_R:.2e}°, öteleme hatası {e_t:.2e} m "
          f"-> eşik 1e-6: {'GEÇTİ' if e_R < 1e-6 and e_t < 1e-6 else 'KALDI'}")
    print(f"{'σ (px)':>7} {'NumPy dönme°':>13} {'NumPy öt. mm':>13} {'cv2 EPnP°':>10} {'cv2 öt. mm':>11} {'cv2+LM°':>8} {'cv2+LM mm':>10}")
    tablo = []
    for s in [0.5, 1.0, 2.0, 4.0]:
        a = []
        for _ in range(200):
            uv = uv0 + RNG.normal(0, s, uv0.shape)
            R1, t1, _ = epnp(Xw, uv, K)
            ok, rv, tv = cv2.solvePnP(Xw, uv, K, None, flags=cv2.SOLVEPNP_EPNP)
            R2 = cv2.Rodrigues(rv)[0]
            rv3, tv3 = cv2.solvePnPRefineLM(Xw, uv, K, None, rv.copy(), tv.copy())
            R3 = cv2.Rodrigues(rv3)[0]
            a.append([aci_farki(R1, Rg), 1e3 * np.linalg.norm(t1 - tg), aci_farki(R2, Rg),
                      1e3 * np.linalg.norm(tv.ravel() - tg), aci_farki(R3, Rg), 1e3 * np.linalg.norm(tv3.ravel() - tg)])
        m = np.median(a, axis=0)
        tablo.append([s, *m])
        print(f"{s:7.1f} {m[0]:13.3f} {m[1]:13.1f} {m[2]:10.3f} {m[3]:11.1f} {m[4]:8.3f} {m[5]:10.1f}")
    print("(200 deneme medyanı)")
    # aykırı değerler: %30 rastgele piksel
    uv = uv0 + RNG.normal(0, 1.0, uv0.shape)
    kotu = RNG.choice(n, 18, replace=False)
    uv[kotu] = RNG.uniform([0, 0], [640, 480], (18, 2))
    ok, rv, tv = cv2.solvePnP(Xw, uv, K, None, flags=cv2.SOLVEPNP_EPNP)
    print(f"\n%30 aykırı değer (18/60), σ = 1 px:")
    print(f"  solvePnP (EPnP, RANSAC yok): dönme hatası {aci_farki(cv2.Rodrigues(rv)[0], Rg):.2f}°, "
          f"öteleme hatası {1e3*np.linalg.norm(tv.ravel()-tg):.0f} mm")
    ok, rv, tv, inl = cv2.solvePnPRansac(Xw, uv, K, None, iterationsCount=1000, reprojectionError=4.0,
                                         confidence=0.999, flags=cv2.SOLVEPNP_AP3P)
    inl = inl.ravel()
    dogru = len(set(inl) & set(np.setdiff1d(np.arange(n), kotu)))
    print(f"  solvePnPRansac (AP3P örnek, EPnP son): iç değer {len(inl)}, bunların {dogru}'i gerçek iç değer; "
          f"dönme hatası {aci_farki(cv2.Rodrigues(rv)[0], Rg):.3f}°, öteleme hatası {1e3*np.linalg.norm(tv.ravel()-tg):.1f} mm")
    return np.array(tablo)


# ---------------------------------------------------------------- 3. veri ve kare seçimi
def tum_oku():
    adlar = [l.split()[1] for l in open(TUM / "rgb.txt") if not l.startswith("#")]
    gt = np.loadtxt(TUM / "groundtruth.txt")
    return adlar, gt


def gt_poz(gt, ts):
    """En yakın zaman damgasındaki yer gerçeği: dünya<-kamera dönmesi ve kamera merkezi."""
    i = np.argmin(np.abs(gt[:, 0] - ts))
    q = gt[i, 4:8] / np.linalg.norm(gt[i, 4:8])      # dosyada 4 basamak: birim yap
    qx, qy, qz, qw = q
    R = np.array([[1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
                  [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
                  [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)]])
    return R, gt[i, 1:4], abs(gt[i, 0] - ts)


def kare_sec(adlar, N=200, grup=4):
    baslik("3. Video kare seçimi (ilk 200 kare -> 50)")
    keskin = np.array([cv2.Laplacian(cv2.imread(str(TUM / a), cv2.IMREAD_GRAYSCALE), cv2.CV_64F).var()
                       for a in adlar[:N]])
    sec = [g * grup + int(np.argmax(keskin[g * grup:(g + 1) * grup])) for g in range(N // grup)]
    print(f"Laplace varyansı: en küçük {keskin.min():.1f}, medyan {np.median(keskin):.1f}, en büyük {keskin.max():.1f}")
    esik = np.percentile(keskin, 20)
    print(f"alt %20 eşiği {esik:.1f}: {np.sum(keskin < esik)} kare bulanık sayılır; seçilenlerden "
          f"{np.sum(keskin[sec] < esik)} tanesi bu eşiğin altında")
    print(f"seçilen 50 karenin ortalama keskinliği {keskin[sec].mean():.1f}, her 4. kare kuralının {keskin[::grup].mean():.1f}")
    print(f"seçilen kare sırası (ilk 10): {sec[:10]}")
    return np.array(sec), keskin


# ---------------------------------------------------------------- 4-5. artımlı SfM
class Goruntu:
    def __init__(self, ad, gri):
        self.ad = ad
        kp, self.des = SIFT.detectAndCompute(gri, None)
        xy = np.array([k.pt for k in kp], np.float64)
        self.xy = cv2.undistortPoints(xy[:, None], K, DIST, P=K)[:, 0]   # bozulmasız piksel
        self.p3 = -np.ones(len(xy), int)                                   # her öznitelik için 3B nokta kimliği


SIFT = cv2.SIFT_create(nfeatures=2000)
MIN_ACI_ILK = 8.0     # COLMAP: 16°, bulamazsa yarıya indirir (16 -> 8)
ESLESTIR = cv2.BFMatcher(cv2.NORM_L2)


def esle_dogrula(a, b):
    """Oran testi + esas matris RANSAC (geometrik doğrulama) + homografi iç değer sayısı."""
    m = ESLESTIR.knnMatch(a.des, b.des, k=2)
    m = [x[0] for x in m if len(x) == 2 and x[0].distance < 0.8 * x[1].distance]
    if len(m) < 30:
        return None
    ia = np.array([x.queryIdx for x in m])
    ib = np.array([x.trainIdx for x in m])
    try:
        E, me = cv2.findEssentialMat(a.xy[ia], b.xy[ib], K, cv2.RANSAC, 0.999, 1.0)
    except cv2.error:                       # beş nokta polinomu bozuk örnekte hata verebilir
        return None
    if E is None or E.shape != (3, 3):
        return None
    me = me.ravel().astype(bool)
    H, mh = cv2.findHomography(a.xy[ia], b.xy[ib], cv2.RANSAC, 1.0)   # E ile aynı eşik
    nh = int(mh.sum()) if mh is not None else 0
    return dict(ia=ia[me], ib=ib[me], E=E, NE=int(me.sum()), NH=nh, ham=len(m))


def ortusme(G, E, i, j):
    """Örtüşme oranı: doğrulanmış eşleşme (E iç değeri) / öznitelik sayısı; doğrulanmamış çiftte 0."""
    return E[(i, j)]["NE"] / min(len(G[i].xy), len(G[j].xy)) if (i, j) in E else 0.0


def ortusme_ile_sec(G, E, esik=0.25, pencere=10):
    """Kare aralığı seçimi: her adımda örtüşmesi eşiği geçen en uzak kareye atla.

    Yakın kare: oran yüksek ama paralaks az. Uzak kare: paralaks çok ama eşleşme kopabilir.
    En uzak uygun kare ikisini dengeler. Uygun kare yoksa bir sonraki kare alınır.
    """
    secim = [0]
    while secim[-1] < len(G) - 1:
        i = secim[-1]
        uygun = [j for j in range(i + 1, min(i + pencere, len(G) - 1) + 1) if ortusme(G, E, i, j) >= esik]
        secim.append(max(uygun) if uygun else i + 1)
    return np.array(secim)


def poz_ve_aci(a, b, d):
    """recoverPose + medyan üçgenleme açısı (a kamerası orijinde)."""
    _, R, t, mp = cv2.recoverPose(d["E"], a.xy[d["ia"]], b.xy[d["ib"]], K)
    t = t.ravel()
    P0 = K @ np.hstack([np.eye(3), np.zeros((3, 1))])
    P1 = K @ np.hstack([R, t[:, None]])
    X4 = cv2.triangulatePoints(P0, P1, a.xy[d["ia"]].T, b.xy[d["ib"]].T)
    X = (X4[:3] / X4[3]).T
    aci = ucgen_acisi(np.zeros(3), -R.T @ t, X)
    return R, t, float(np.median(aci))


class Model:
    def __init__(self, G):
        self.G = G
        self.poz = {}                      # i -> (R, t) kamera<-dünya
        self.X = np.zeros((0, 3))
        self.gozlem = []                   # (i, öznitelik, nokta)

    def merkez(self, i):
        R, t = self.poz[i]
        return -R.T @ t

    def gozlem_ekle(self, i, f, p):
        self.G[i].p3[f] = p
        self.gozlem.append((i, f, p))

    def ucgenle(self, i, j, d, min_aci=1.5, max_hata=4.0):
        """i ile j arasında yeni noktalar: kiralite, yeniden izdüşüm ve açı süzgeci."""
        a, b = self.G[i], self.G[j]
        if i > j:
            ia, ib = d["ib"], d["ia"]
        else:
            ia, ib = d["ia"], d["ib"]
        yeni = (a.p3[ia] < 0) & (b.p3[ib] < 0)
        ia, ib = ia[yeni], ib[yeni]
        if len(ia) == 0:
            return 0, {}
        Ra, ta = self.poz[i]
        Rb, tb = self.poz[j]
        X4 = cv2.triangulatePoints(K @ np.hstack([Ra, ta[:, None]]), K @ np.hstack([Rb, tb[:, None]]),
                                   a.xy[ia].T, b.xy[ib].T)
        X = (X4[:3] / X4[3]).T
        qa, za = izdusur(Ra, ta, X)
        qb, zb = izdusur(Rb, tb, X)
        ea = np.linalg.norm(qa - a.xy[ia], axis=1)
        eb = np.linalg.norm(qb - b.xy[ib], axis=1)
        aci = ucgen_acisi(self.merkez(i), self.merkez(j), X)
        k_kir = (za > 0) & (zb > 0)
        k_hata = (ea < max_hata) & (eb < max_hata)
        k_aci = aci >= min_aci
        iyi = k_kir & k_hata & k_aci
        p0 = len(self.X)
        self.X = np.vstack([self.X, X[iyi]])
        for n, (fa, fb) in enumerate(zip(ia[iyi], ib[iyi])):
            self.gozlem_ekle(i, fa, p0 + n)
            self.gozlem_ekle(j, fb, p0 + n)
        return int(iyi.sum()), dict(aday=len(X), kiralite=int((~k_kir).sum()), hata=int((k_kir & ~k_hata).sum()),
                                    aci=int((k_kir & k_hata & ~k_aci).sum()), medyan_aci=float(np.median(aci)))

    def kaydet(self, n, eslesmeler, ayrinti=False):
        """2B-3B eşleşmeleri topla, solvePnPRansac (AP3P) + LM iyileştirme."""
        g = self.G[n]
        f2, p3 = [], []
        for m, d in eslesmeler.items():
            if m not in self.poz:
                continue
            fn, fm = (d["ia"], d["ib"]) if n < m else (d["ib"], d["ia"])
            k = self.G[m].p3[fm] >= 0
            f2.extend(fn[k])
            p3.extend(self.G[m].p3[fm][k])
        f2, ind = np.unique(np.array(f2, int), return_index=True)
        p3 = np.array(p3, int)[ind]
        if len(f2) < 30:
            return None
        ok, rv, tv, inl = cv2.solvePnPRansac(self.X[p3], g.xy[f2], K, None, iterationsCount=2000,
                                             reprojectionError=4.0, confidence=0.999, flags=cv2.SOLVEPNP_AP3P)
        if not ok or inl is None or len(inl) < 30:
            return None
        inl = inl.ravel()
        rv, tv = cv2.solvePnPRefineLM(self.X[p3[inl]], g.xy[f2[inl]], K, None, rv, tv)
        R, t = cv2.Rodrigues(rv)[0], tv.ravel()
        self.poz[n] = (R, t)
        for f, p in zip(f2[inl], p3[inl]):
            self.gozlem_ekle(n, f, p)
        q, _ = izdusur(R, t, self.X[p3[inl]])
        hata = np.linalg.norm(q - g.xy[f2[inl]], axis=1)
        return dict(n23=len(f2), inl=len(inl), hata=float(np.mean(hata)))

    def yeniden_izdusum(self):
        o = np.array(self.gozlem)
        e = []
        for i in np.unique(o[:, 0]):
            s = o[o[:, 0] == i]
            q, _ = izdusur(*self.poz[i], self.X[s[:, 2]])
            e.append(np.linalg.norm(q - self.G[i].xy[s[:, 1]], axis=1))
        return float(np.mean(np.concatenate(e)))

    def demet_ayari(self, degisken, sabit_olcek=None, max_iter=10):
        """Seyrek demet ayarı (Ders 22): LM + Schur tümleyeni, Cauchy kaybı (IRLS ağırlığı).

        degisken: pozu ayarlanacak görüntüler; onların gördüğü noktalar da ayarlanır,
        bu noktaları gören öteki görüntüler sabit kalır. sabit_olcek = (görüntü, öteleme bileşeni):
        ölçek ayar serbestliğini sabitler.
        """
        o = np.array(self.gozlem)
        degisken = [i for i in degisken if i in self.poz]
        noktalar = np.unique(o[np.isin(o[:, 0], degisken), 2])
        o = o[np.isin(o[:, 2], noktalar)]
        ci = {c: k for k, c in enumerate(degisken)}
        pi = {p: k for k, p in enumerate(noktalar)}
        oc = np.array([ci.get(c, -1) for c in o[:, 0]])           # -1: sabit kamera
        op = np.array([pi[p] for p in o[:, 2]])
        uv = np.array([self.G[c].xy[f] for c, f in o[:, :2]])
        Rall = np.array([self.poz[c][0] for c in o[:, 0]])
        tall = np.array([self.poz[c][1] for c in o[:, 0]])
        nc, npn, no = len(degisken), len(noktalar), len(o)
        X = self.X[noktalar].copy()
        Rv = np.array([self.poz[c][0] for c in degisken])
        tv = np.array([self.poz[c][1] for c in degisken])
        dg = oc >= 0
        sabit_k = None
        if sabit_olcek is not None and sabit_olcek[0] in ci:
            sabit_k = 6 * ci[sabit_olcek[0]] + 3 + sabit_olcek[1]

        def kur(Rv, tv, X):
            R = Rall.copy(); t = tall.copy()
            R[dg] = Rv[oc[dg]]; t[dg] = tv[oc[dg]]
            Xc = np.einsum("nij,nj->ni", R, X[op]) + t
            q = Xc @ K.T
            return R, Xc, q[:, :2] / q[:, 2:3] - uv

        def maliyet(r):                                            # Cauchy: c^2 log(1 + s/c^2), c = 1 px
            return float(np.sum(np.log1p(np.sum(r * r, axis=1))))

        R, Xc, r = kur(Rv, tv, X)
        c0 = maliyet(r)
        lam = 1e-3
        for it in range(max_iter):
            w = 1.0 / (1.0 + np.sum(r * r, axis=1))                # IRLS ağırlığı rho'(s)
            x, y, z = Xc[:, 0], Xc[:, 1], Xc[:, 2]
            Jx = np.zeros((no, 2, 3))                              # d(piksel)/d(Xc)
            Jx[:, 0, 0] = K[0, 0] / z; Jx[:, 0, 2] = -K[0, 0] * x / z ** 2
            Jx[:, 1, 1] = K[1, 1] / z; Jx[:, 1, 2] = -K[1, 1] * y / z ** 2
            Jp = Jx @ R                                            # d/dX = Jx R
            RX = Xc - np.where(dg[:, None], tv[np.maximum(oc, 0)], tall)  # R X
            S = np.zeros((no, 3, 3))                               # -[RX]x : sol küçük dönme
            S[:, 0, 1], S[:, 0, 2], S[:, 1, 2] = RX[:, 2], -RX[:, 1], RX[:, 0]
            S[:, 1, 0], S[:, 2, 0], S[:, 2, 1] = -RX[:, 2], RX[:, 1], -RX[:, 0]
            Jc = np.concatenate([Jx @ S, Jx], axis=2)              # 2 x 6: [dönme | öteleme]
            wr = w[:, None] * r
            U = np.zeros((nc, 6, 6)); bc = np.zeros((nc, 6))
            np.add.at(U, oc[dg], np.einsum("nki,n,nkj->nij", Jc[dg], w[dg], Jc[dg]))
            np.add.at(bc, oc[dg], -np.einsum("nki,nk->ni", Jc[dg], wr[dg]))
            V = np.zeros((npn, 3, 3)); bp = np.zeros((npn, 3))
            np.add.at(V, op, np.einsum("nki,n,nkj->nij", Jp, w, Jp))
            np.add.at(bp, op, -np.einsum("nki,nk->ni", Jp, wr))
            Wn = np.einsum("nki,n,nkj->nij", Jc[dg], w[dg], Jp[dg])   # gözlem başına 6 x 3
            while True:
                Ud = U + lam * np.einsum("nii->ni", U)[:, :, None] * np.eye(6)
                Vd = V + lam * np.einsum("nii->ni", V)[:, :, None] * np.eye(3)
                Vi = np.linalg.inv(Vd + 1e-12 * np.eye(3))
                # Schur: S = U - sum W V^-1 W^T, sağ taraf bc - sum W V^-1 bp
                Sm = np.zeros((6 * nc, 6 * nc))
                for k in range(nc):
                    Sm[6 * k:6 * k + 6, 6 * k:6 * k + 6] = Ud[k]
                rhs = bc.ravel().copy()
                WVi = np.einsum("nij,njk->nik", Wn, Vi[op[dg]])
                np.add.at(rhs.reshape(nc, 6), oc[dg], -np.einsum("nij,nj->ni", WVi, bp[op[dg]]))
                # aynı noktayı gören değişken kamera çiftleri (a, b): S[a, b] -= W_a V^-1 W_b^T
                gi = np.argsort(op[dg], kind="stable")             # Wn sırasında indeksler, noktaya göre
                pts = op[dg][gi]
                bas = np.r_[0, np.nonzero(np.diff(pts))[0] + 1]
                boy = np.diff(np.r_[bas, len(pts)])
                grup = np.repeat(np.arange(len(bas)), boy)
                m = boy[grup]
                a_ = np.repeat(np.arange(len(pts)), m)
                k_ = np.arange(m.sum()) - np.repeat(np.cumsum(m) - m, m)
                b_ = bas[grup[a_]] + k_
                ia, ib = gi[a_], gi[b_]
                B = np.einsum("nij,nmj->nim", WVi[ia], Wn[ib])
                ca, cb = oc[dg][ia], oc[dg][ib]
                Sflat = np.zeros((nc * nc, 6, 6))
                np.add.at(Sflat, ca * nc + cb, B)
                Sm -= Sflat.reshape(nc, nc, 6, 6).transpose(0, 2, 1, 3).reshape(6 * nc, 6 * nc)
                if sabit_k is not None:
                    Sm[sabit_k, :] = 0; Sm[:, sabit_k] = 0; Sm[sabit_k, sabit_k] = 1; rhs[sabit_k] = 0
                dc = np.linalg.solve(Sm, rhs).reshape(nc, 6)
                tmp = bp.copy()
                np.add.at(tmp, op[dg], -np.einsum("nji,nj->ni", Wn, dc[oc[dg]]))
                dp = np.einsum("nij,nj->ni", Vi, tmp)
                Rv2 = np.array([cv2.Rodrigues(dc[k, :3])[0] @ Rv[k] for k in range(nc)])
                tv2 = tv + dc[:, 3:]
                X2 = X + dp
                R2, Xc2, r2 = kur(Rv2, tv2, X2)
                if maliyet(r2) < maliyet(r):
                    Rv, tv, X, R, Xc, r = Rv2, tv2, X2, R2, Xc2, r2
                    lam = max(lam / 10, 1e-7)
                    break
                lam *= 10
                if lam > 1e6:
                    break
            if lam > 1e6:
                break
        for k, c in enumerate(degisken):
            self.poz[c] = (Rv[k], tv[k])
        self.X[noktalar] = X
        self.son_ba = (c0, maliyet(r), it + 1)
        # süzgeç: büyük yeniden izdüşüm hatalı gözlemleri at (COLMAP filter_max_reproj_error = 4 px)
        e = np.linalg.norm(r, axis=1)
        kotu = set(map(tuple, o[e > 4.0]))
        if kotu:
            for (c, f, p) in kotu:
                self.G[c].p3[f] = -1
            self.gozlem = [g for g in self.gozlem if tuple(g) not in kotu]
        return len(o), len(kotu)


def yer_gercegi_hata(model, sec, adlar, gt, hizalama="ilk_cift", ilk=None):
    """Kamera merkezi hataları (m). ilk_cift: ilk çiftin GT pozu ve taban çizgisiyle; sim3: tüm merkezlerle."""
    ids = sorted(model.poz)
    C = np.array([model.merkez(i) for i in ids])
    G = []
    for i in ids:
        Rg, cg, dt = gt_poz(gt, float(Path(adlar[sec[i]]).stem))
        G.append((Rg, cg))
    Cg = np.array([g[1] for g in G])
    if hizalama == "ilk_cift":
        a, b = ilk
        Ra = model.poz[a][0]
        ca = model.merkez(a)
        Rga, cga = G[ids.index(a)]
        s = np.linalg.norm(Cg[ids.index(b)] - cga) / np.linalg.norm(model.merkez(b) - ca)
        # model dünyası -> a kamerası -> GT dünyası
        Ch = (s * (C - ca) @ Ra.T) @ Rga.T + cga
    else:
        import pycolmap
        T = pycolmap.estimate_sim3d(C, Cg)
        Ch = np.array([T * c for c in C])
    return np.array(ids), np.linalg.norm(Ch - Cg, axis=1), Ch, Cg


def artimli_sfm(sec, adlar, gt):
    baslik("4. Küçük artımlı SfM: başlangıç çifti, üçüncü görüntü PnP, üçgenleme")
    t0 = time.perf_counter()
    G = [Goruntu(adlar[i], cv2.imread(str(TUM / adlar[i]), cv2.IMREAD_GRAYSCALE)) for i in sec]
    t1 = time.perf_counter()
    E = {}
    for i in range(len(G)):
        komsu = list(range(i + 1, min(i + 11, len(G)))) + [i + 16, i + 32]   # pencere 10 + iki uzak kare
        for j in [j for j in komsu if j < len(G)]:
            d = esle_dogrula(G[i], G[j])
            if d is not None and d["NE"] >= 30:
                E[(i, j)] = d
    t2 = time.perf_counter()
    print(f"SIFT (2000/kare) 50 kare: {t1-t0:.1f} s; ardışık eşleme (pencere 10 + i+16, i+32) {len(E)} doğrulanmış çift: {t2-t1:.1f} s")
    ort = [E[(i, i + 1)]["NE"] / min(len(G[i].xy), len(G[i + 1].xy)) for i in range(len(G) - 1) if (i, i + 1) in E]
    ort10 = [E[(i, i + 10)]["NE"] / min(len(G[i].xy), len(G[i + 10].xy)) for i in range(len(G) - 10) if (i, i + 10) in E]
    print(f"örtüşme oranı (E iç değeri / öznitelik): komşu karelerde medyan {np.median(ort):.3f} (en küçük {min(ort):.3f}); "
          f"10 kare arayla medyan {np.median(ort10):.3f} ({len(ort10)} çift)")
    print("aralık k için medyan örtüşme oranı: " + ", ".join(
        f"{k}: {np.median([ortusme(G, E, i, i + k) for i in range(len(G) - k)]):.3f}" for k in range(1, 11)))
    anahtar = ortusme_ile_sec(G, E)
    print(f"örtüşmeyle kare aralığı seçimi (oran ≥ 0,25 olan en uzak kare, pencere 10): {len(anahtar)} anahtar kare; "
          f"aralıklar {np.diff(anahtar).tolist()}; videoda ortalama aralık {np.diff(sec[anahtar]).mean():.1f} kare")

    # başlangıç çifti tablosu
    print("\nBaşlangıç çifti adayları (bütün doğrulanmış çiftler; N_E'ye göre ilk 5 ve açıya göre ilk 5):")
    print(f"{'çift':>8} {'N_E':>5} {'N_H':>5} {'N_H/N_E':>8} {'medyan açı°':>11}  karar")
    aday = []
    for (i, j), d in E.items():
        R, t, aci = poz_ve_aci(G[i], G[j], d)
        aday.append((i, j, d["NE"], d["NH"], d["NH"] / d["NE"], aci, R, t))
    aday.sort(key=lambda x: -x[2])
    goster = aday[:5] + sorted(aday, key=lambda x: -x[5])[:5]
    for i, j, ne, nh, r, aci, _, _ in goster:
        print(f"{i:3d}-{j:<4d} {ne:5d} {nh:5d} {r:8.3f} {aci:11.2f}  "
              f"{'uygun' if (r < 0.8 and aci >= MIN_ACI_ILK and ne >= 100) else 'red'}")
    uygun = [a for a in aday if a[4] < 0.8 and a[5] >= MIN_ACI_ILK and a[2] >= 100]
    print(f"uygun aday sayısı {len(uygun)} / {len(aday)} (koşul: N_E ≥ 100, N_H/N_E < 0,8, medyan açı ≥ {MIN_ACI_ILK:.0f}°)")
    i0, j0, ne, nh, r, aci, R, t = max(uygun, key=lambda x: x[2])
    print(f"seçilen çift: {i0}-{j0} (N_E = {ne}, oran {r:.3f}, açı {aci:.2f}°); ölçüt: uygunlar içinde en büyük N_E")

    M = Model(G)
    M.poz[i0] = (np.eye(3), np.zeros(3))
    M.poz[j0] = (R, t)
    n, s = M.ucgenle(i0, j0, E[(i0, j0)])
    print(f"ilk üçgenleme: aday {s['aday']}, kiralite ile atılan {s['kiralite']}, hata > 4 px {s['hata']}, "
          f"açı < 1,5° {s['aci']}, kalan {n}; medyan açı {s['medyan_aci']:.2f}°")
    Rg0, cg0, _ = gt_poz(gt, float(Path(adlar[sec[i0]]).stem))
    Rg1, cg1, _ = gt_poz(gt, float(Path(adlar[sec[j0]]).stem))
    R_gt = Rg1.T @ Rg0                                # kamera1 <- kamera0
    t_gt = Rg1.T @ (cg0 - cg1)
    print(f"göreli poz yer gerçeğiyle: dönme farkı {aci_farki(R, R_gt):.3f}°, öteleme yönü farkı "
          f"{np.degrees(np.arccos(np.clip(t @ t_gt / np.linalg.norm(t_gt), -1, 1))):.2f}°, gerçek taban çizgisi "
          f"{1000*np.linalg.norm(cg1-cg0):.1f} mm")
    nb, nk = M.demet_ayari([j0], sabit_olcek=(j0, int(np.argmax(np.abs(t)))))
    print(f"iki görüntülü demet ayarı: {nb} gözlem, süzülen {nk}; ortalama yeniden izdüşüm {M.yeniden_izdusum():.3f} px")

    # üçüncü görüntü
    adaylar = [k for k in range(len(G)) if k not in M.poz]

    def eslesmeler(k):
        return {m: E[(min(k, m), max(k, m))] for m in M.poz if (min(k, m), max(k, m)) in E}

    def puan(k):
        es = eslesmeler(k)
        xy = []
        for m, d in es.items():
            fk, fm = (d["ia"], d["ib"]) if k < m else (d["ib"], d["ia"])
            xy.append(G[k].xy[fk[G[m].p3[fm] >= 0]])
        if not xy:
            return 0, 0
        xy = np.unique(np.vstack(xy), axis=0)
        return nbv_puan(xy / [640, 480], 6), len(xy)

    p = sorted(((puan(k), k) for k in adaylar), reverse=True)
    print("\nSonraki en iyi görüntü (N_L = 6 piramit puanı), ilk 4 aday: " +
          ", ".join(f"kare {k}: puan {s} ({nv} görünür nokta)" for (s, nv), k in p[:4]))
    k3 = p[0][1]
    r3 = M.kaydet(k3, eslesmeler(k3))
    Rk, tk = M.poz[k3]
    Rgk, cgk, _ = gt_poz(gt, float(Path(adlar[sec[k3]]).stem))
    print(f"üçüncü görüntü {k3}: 2B-3B eşleşme {r3['n23']}, RANSAC iç değer {r3['inl']}, "
          f"ortalama yeniden izdüşüm {r3['hata']:.3f} px")
    print(f"  dönme (kamera {k3} <- kamera {i0}) yer gerçeğiyle farkı {aci_farki(Rk, Rgk.T @ Rg0):.3f}°")
    eklenen = 0
    for m in list(M.poz):
        if m != k3 and (min(k3, m), max(k3, m)) in E:
            n, s = M.ucgenle(min(k3, m), max(k3, m), E[(min(k3, m), max(k3, m))])
            eklenen += n
    print(f"  yeni üçgenlenen nokta {eklenen}; toplam nokta {len(M.X)}, gözlem {len(M.gozlem)}")
    return G, E, (i0, j0), (R, t)


def tam_artimli(G, E, ilk, Rt, sec, adlar, gt, strateji):
    """strateji: 'yok' | 'yerel' | 'yerel+kuresel'."""
    i0, j0 = ilk
    M = Model(G)
    for g in G:
        g.p3[:] = -1
    M.poz[i0] = (np.eye(3), np.zeros(3))
    M.poz[j0] = Rt
    M.ucgenle(i0, j0, E[(i0, j0)])
    olcek = (j0, int(np.argmax(np.abs(Rt[1]))))
    if strateji != "yok":
        M.demet_ayari([j0], sabit_olcek=olcek)
    son_kuresel = len(M.poz)
    sira, n_kuresel, sure_ba = [], 0, 0.0
    t0 = time.perf_counter()
    while True:
        ad = [k for k in range(len(G)) if k not in M.poz]
        if not ad:
            break
        en, kbest = -1, None
        for k in ad:
            es = {m: E[(min(k, m), max(k, m))] for m in M.poz if (min(k, m), max(k, m)) in E}
            xy = []
            for m, d in es.items():
                fk, fm = (d["ia"], d["ib"]) if k < m else (d["ib"], d["ia"])
                xy.append(G[k].xy[fk[G[m].p3[fm] >= 0]])
            if xy:
                s = nbv_puan(np.unique(np.vstack(xy), axis=0) / [640, 480], 6)
                if s > en:
                    en, kbest = s, k
        if kbest is None:
            break
        es = {m: E[(min(kbest, m), max(kbest, m))] for m in M.poz if (min(kbest, m), max(kbest, m)) in E}
        r = M.kaydet(kbest, es)
        if r is None:
            break
        sira.append(kbest)
        for m in list(M.poz):
            if m != kbest and (min(kbest, m), max(kbest, m)) in E:
                M.ucgenle(min(kbest, m), max(kbest, m), E[(min(kbest, m), max(kbest, m))])
        tb = time.perf_counter()
        if strateji in ("yerel", "yerel+kuresel"):
            # yerel: yeni görüntü + onunla en çok nokta paylaşan 5 görüntü (COLMAP ba_local_num_images = 6)
            o = np.array(M.gozlem)
            pts = o[o[:, 0] == kbest, 2]
            ort = o[np.isin(o[:, 2], pts) & (o[:, 0] != kbest), 0]
            kom = [c for c, _ in sorted(zip(*np.unique(ort, return_counts=True)), key=lambda x: -x[1])][:5]
            yerel = [c for c in [kbest, *kom] if c != i0]
            M.demet_ayari(yerel, sabit_olcek=olcek if j0 in yerel else None, max_iter=5)
        if strateji == "yerel+kuresel" and len(M.poz) >= 1.1 * son_kuresel:
            M.demet_ayari([c for c in M.poz if c != i0], sabit_olcek=olcek, max_iter=5)
            son_kuresel = len(M.poz)
            n_kuresel += 1
        sure_ba += time.perf_counter() - tb
    if strateji == "yerel+kuresel":
        M.demet_ayari([c for c in M.poz if c != i0], sabit_olcek=olcek, max_iter=15)
        n_kuresel += 1
    sure = time.perf_counter() - t0
    return M, sira, n_kuresel, sure, sure_ba


def bolum_kayma(G, E, ilk, Rt, sec, adlar, gt):
    baslik("5. Artımlı SfM'in tamamı: demet ayarı sıklığı ve kayma")
    sonuc = {}
    print(f"{'strateji':>14} {'kayıtlı':>8} {'nokta':>6} {'yeniden izd. px':>15} {'küresel BA':>10} "
          f"{'süre s':>7} {'BA s':>6} {'ATE ilk çift mm':>15} {'son kare mm':>11} {'ATE Sim3 mm':>11}")
    for st in ["yok", "yerel", "yerel+kuresel"]:
        M, sira, nk, sure, sba = tam_artimli(G, E, ilk, Rt, sec, adlar, gt, st)
        ids, e1, Ch, Cg = yer_gercegi_hata(M, sec, adlar, gt, "ilk_cift", ilk)
        _, e2, Ch2, _ = yer_gercegi_hata(M, sec, adlar, gt, "sim3")
        sonuc[st] = (ids, e1, Ch, Cg, e2, Ch2)
        print(f"{st:>14} {len(M.poz):8d} {len(M.X):6d} {M.yeniden_izdusum():15.3f} {nk:10d} {sure:7.1f} {sba:6.1f} "
              f"{1000*np.sqrt(np.mean(e1**2)):15.1f} {1000*e1[np.argmax(ids)]:11.1f} {1000*np.sqrt(np.mean(e2**2)):11.1f}")
        a, b = ilk
        Ga, Gb = (gt_poz(gt, float(Path(adlar[sec[k]]).stem))[0] for k in (a, b))
        print(f"   ilk çiftin ({a}-{b}) göreli dönmesi, yer gerçeğiyle fark: "
              f"{aci_farki(M.poz[b][0] @ M.poz[a][0].T, Gb.T @ Ga):.3f}°")
        if st == "yok":
            print(f"   kayıt sırası (ilk 12): {sira[:12]}")
    return sonuc


# ---------------------------------------------------------------- 6-7. COLMAP
def colmap_hazirla(sec, adlar, bozuk=False):
    klasor = CALISMA / ("goruntu_bozuk" if bozuk else "goruntu")
    shutil.rmtree(klasor, ignore_errors=True)
    klasor.mkdir(parents=True)
    for i in sec:
        img = cv2.imread(str(TUM / adlar[i]))
        if not bozuk:
            img = cv2.undistort(img, K, DIST)          # yeni K = eski K
        cv2.imwrite(str(klasor / Path(adlar[i]).name), img)
    return klasor


def bolum_colmap(sec, adlar, gt):
    import pycolmap
    baslik("6. COLMAP (pycolmap) ile 50 karelik video")
    print(f"pycolmap {pycolmap.__version__}, COLMAP {pycolmap.COLMAP_version}, CUDA: {pycolmap.has_cuda}")
    pycolmap.set_random_seed(0)
    shutil.rmtree(CALISMA, ignore_errors=True)
    CALISMA.mkdir(parents=True)
    img = colmap_hazirla(sec, adlar)
    db = CALISMA / "database.db"
    ro = pycolmap.ImageReaderOptions()
    ro.camera_model = "PINHOLE"
    ro.camera_params = "517.3,516.5,318.6,255.3"
    # tek iş parçacığı: image_id'ler ad sırasıyla verilir, RANSAC sırası sabit kalır; çıktı tekrar üretilir
    eo = pycolmap.FeatureExtractionOptions()
    eo.num_threads = 1
    mo = pycolmap.FeatureMatchingOptions()
    mo.num_threads = 1
    sure = {}
    t = time.perf_counter()
    pycolmap.extract_features(db, img, camera_mode=pycolmap.CameraMode.SINGLE, reader_options=ro,
                              extraction_options=eo, device=pycolmap.Device.cpu)
    sure["öznitelik"] = time.perf_counter() - t
    shutil.copy(db, CALISMA / "database_tam.db")      # tam eşleme için aynı öznitelikler
    t = time.perf_counter()
    pycolmap.match_sequential(db, matching_options=mo, pairing_options=pycolmap.SequentialPairingOptions(overlap=10),
                              device=pycolmap.Device.cpu)
    sure["ardışık eşleme"] = time.perf_counter() - t

    con = sqlite3.connect(db)
    tablolar = [r[0] for r in con.execute("select name from sqlite_master where type='table' order by name")]
    print("veritabanı tabloları:", ", ".join(tablolar))
    for tb in ["cameras", "images", "keypoints", "descriptors", "matches", "two_view_geometries"]:
        print(f"  {tb}: {con.execute(f'select count(*) from {tb}').fetchone()[0]} satır")
    print("  cameras satırı:", con.execute("select camera_id, model, width, height from cameras").fetchone())
    kp = con.execute("select image_id, rows, cols from keypoints order by image_id limit 3").fetchall()
    print("  keypoints (image_id, rows, cols) ilk 3:", kp)
    ds = con.execute("select rows, cols, length(data) from descriptors limit 1").fetchone()
    print(f"  descriptors: {ds[0]} x {ds[1]} uint8, {ds[2]} bayt")
    pid = con.execute("select pair_id, rows from two_view_geometries order by pair_id limit 1").fetchone()
    print(f"  ilk çift pair_id = {pid[0]}: görüntü {pycolmap.pair_id_to_image_pair(pid[0])}, iç değer {pid[1]}")
    print(f"  pair_id formülü: 2147483647 * 1 + 2 = {2147483647 * 1 + 2}")
    adlar_cfg = {0: "UNDEFINED", 1: "DEGENERATE", 2: "CALIBRATED", 3: "UNCALIBRATED", 4: "PLANAR",
                 5: "PANORAMIC", 6: "PLANAR_OR_PANORAMIC", 7: "WATERMARK", 8: "MULTIPLE"}
    cfg = con.execute("select config, count(*), avg(rows) from two_view_geometries group by config").fetchall()
    print("  iki görüntü geometrisi türleri: " + ", ".join(f"{adlar_cfg[c]}: {n} çift (ort. {a:.0f} iç değer)"
                                                          for c, n, a in cfg))
    con.close()

    opt = pycolmap.IncrementalPipelineOptions()
    opt.ba_refine_focal_length = False
    opt.ba_refine_principal_point = False
    opt.ba_refine_extra_params = False
    opt.random_seed = 0
    opt.num_threads = 1
    m = opt.mapper
    print(f"mapper eşikleri: init_min_num_inliers={m.init_min_num_inliers}, init_min_tri_angle={m.init_min_tri_angle}°, "
          f"abs_pose_max_error={m.abs_pose_max_error} px, abs_pose_min_num_inliers={m.abs_pose_min_num_inliers}, "
          f"filter_max_reproj_error={m.filter_max_reproj_error} px, filter_min_tri_angle={m.filter_min_tri_angle}°, "
          f"ba_local_num_images={m.ba_local_num_images}, ba_global_frames_ratio={opt.ba_global_frames_ratio}")
    t = time.perf_counter()
    rec = pycolmap.incremental_mapping(db, img, CALISMA / "sparse", options=opt)
    sure["mapper"] = time.perf_counter() - t
    r = rec[0]
    print(f"\nartımlı mapper: {len(rec)} model; kayıtlı görüntü {r.num_reg_images()}/50, 3B nokta {r.num_points3D()}, "
          f"ortalama iz uzunluğu {r.compute_mean_track_length():.2f}, ortalama yeniden izdüşüm hatası "
          f"{r.compute_mean_reprojection_error():.3f} px, görüntü başına gözlem {r.compute_mean_observations_per_reg_image():.1f}")
    metin = CALISMA / "sparse_metin"
    metin.mkdir(exist_ok=True)
    r.write_text(metin)
    for ad in ["cameras.txt", "images.txt", "points3D.txt"]:
        satirlar = (metin / ad).read_text().splitlines()
        print(f"--- {ad} ({len(satirlar)} satır), ilk satırlar:")
        for s in satirlar[:6]:
            print("   ", s[:150])
    print("süreler (s): " + ", ".join(f"{k} {v:.1f}" for k, v in sure.items()))

    def gt_karsilastir(r, etiket):
        C, Cg = [], []
        for im in sorted(r.images.values(), key=lambda im: im.name):
            if not im.has_pose:
                continue
            C.append(im.projection_center())
            Cg.append(gt_poz(gt, float(Path(im.name).stem))[1])
        C, Cg = np.array(C), np.array(Cg)
        T = pycolmap.estimate_sim3d(C, Cg)
        Ch = np.array([T * c for c in C])
        e = np.linalg.norm(Ch - Cg, axis=1)
        print(f"{etiket}: Sim(3) hizalı kamera merkezi RMSE {1000*np.sqrt(np.mean(e**2)):.1f} mm, "
              f"en büyük {1000*e.max():.1f} mm, ölçek {float(T.scale() if callable(T.scale) else T.scale):.4f}")
        return Ch, Cg, e

    sonuc = {"artımlı": gt_karsilastir(r, "artımlı COLMAP")}
    noktalar = np.array([p.xyz for p in r.points3D.values()])
    hatalar = np.array([p.error for p in r.points3D.values()])
    izler = np.array([p.track.length() for p in r.points3D.values()])
    print(f"points3D hata alanı: medyan {np.median(hatalar):.3f} px, %95 {np.percentile(hatalar,95):.3f} px; "
          f"iz uzunluğu medyan {np.median(izler):.0f}, en büyük {izler.max()}")

    baslik("7. COLMAP: tam eşleme, küresel SfM (GLOMAP) ve bozulma tuzağı")
    db2 = CALISMA / "database_tam.db"
    t = time.perf_counter()
    pycolmap.match_exhaustive(db2, matching_options=mo, device=pycolmap.Device.cpu)
    s_tam = time.perf_counter() - t
    con = sqlite3.connect(db2)
    n_tam = con.execute("select count(*) from two_view_geometries where rows > 0").fetchone()[0]
    con.close()
    con = sqlite3.connect(db)
    n_ard = con.execute("select count(*) from two_view_geometries where rows > 0").fetchone()[0]
    con.close()
    print(f"ardışık eşleme: {sure['ardışık eşleme']:.1f} s, doğrulanmış çift {n_ard}; "
          f"tam eşleme (50·49/2 = 1225 çift): {s_tam:.1f} s, doğrulanmış çift {n_tam}")
    t = time.perf_counter()
    rec2 = pycolmap.incremental_mapping(db2, img, CALISMA / "sparse_tam", options=opt)
    s2 = time.perf_counter() - t
    r2 = rec2[0]
    print(f"tam eşlemeyle artımlı mapper: {s2:.1f} s, kayıtlı {r2.num_reg_images()}, nokta {r2.num_points3D()}, "
          f"iz uzunluğu {r2.compute_mean_track_length():.2f}, hata {r2.compute_mean_reprojection_error():.3f} px")
    sonuc["artımlı (tam eşleme)"] = gt_karsilastir(r2, "artımlı COLMAP, tam eşleme")

    go = pycolmap.GlobalPipelineOptions()
    go.random_seed = 0
    go.num_threads = 1
    go.mapper.bundle_adjustment.refine_focal_length = False
    go.mapper.bundle_adjustment.refine_extra_params = False
    go.mapper.global_positioning.use_gpu = False
    go.mapper.bundle_adjustment.ceres.use_gpu = False
    t = time.perf_counter()
    rec3 = pycolmap.global_mapping(db, img, CALISMA / "sparse_kuresel", options=go)
    s3 = time.perf_counter() - t
    r3 = rec3[0]
    print(f"küresel SfM (GLOMAP, ardışık eşleme): {s3:.1f} s, kayıtlı {r3.num_reg_images()}, nokta {r3.num_points3D()}, "
          f"iz uzunluğu {r3.compute_mean_track_length():.2f}, hata {r3.compute_mean_reprojection_error():.3f} px")
    sonuc["küresel (GLOMAP)"] = gt_karsilastir(r3, "küresel SfM")

    # tuzak: bozulmalı görüntü + FULL_OPENCV, k3 = 1,1633 > max_extra_param = 1
    imgb = colmap_hazirla(sec, adlar, bozuk=True)
    dbb = CALISMA / "database_bozuk.db"
    rob = pycolmap.ImageReaderOptions()
    rob.camera_model = "FULL_OPENCV"
    rob.camera_params = "517.3,516.5,318.6,255.3,0.2624,-0.9531,-0.0054,0.0026,1.1633,0,0,0"
    pycolmap.extract_features(dbb, imgb, camera_mode=pycolmap.CameraMode.SINGLE, reader_options=rob,
                              extraction_options=eo, device=pycolmap.Device.cpu)
    pycolmap.match_sequential(dbb, matching_options=mo, device=pycolmap.Device.cpu)
    rb = pycolmap.incremental_mapping(dbb, imgb, CALISMA / "sparse_bozuk", options=opt)
    print(f"\nFULL_OPENCV, varsayılan max_extra_param = {opt.mapper.max_extra_param}: model sayısı {len(rb)}")
    opt.max_extra_param = 2.0
    opt.mapper.max_extra_param = 2.0
    opt.triangulation.max_extra_param = 2.0
    rb = pycolmap.incremental_mapping(dbb, imgb, CALISMA / "sparse_bozuk2", options=opt)
    print(f"max_extra_param = 2,0 ile: model sayısı {len(rb)}, kayıtlı {rb[0].num_reg_images()}, "
          f"nokta {rb[0].num_points3D()}, hata {rb[0].compute_mean_reprojection_error():.3f} px")
    return sonuc, noktalar


# ---------------------------------------------------------------- şekiller
def sekil_kare(keskin, sec):
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.plot(np.arange(len(keskin)), keskin, color="#999", lw=1, label="Laplace varyansı (200 kare)")
    ax.plot(sec, keskin[sec], "o", ms=4, color="#1f77b4", label="seçilen 50 kare (4'lü grupta en keskin)")
    ax.axhline(np.percentile(keskin, 20), ls="--", color="#d62728", lw=1, label="alt %20 eşiği")
    ax.set_xlabel("kare no")
    ax.set_ylabel("keskinlik")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3)
    ax.set_title("Kare seçimi: bulanık kareler grupta elenir")
    fig.tight_layout()
    fig.savefig(CIKTI / "0023_kare_secimi.png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    print("yazıldı: 0023_kare_secimi.png")


def sekil_kayma(sonuc):
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    renk = {"yok": "#d62728", "yerel": "#ff7f0e", "yerel+kuresel": "#1f77b4"}
    ids, e1, Ch, Cg, e2, Ch2 = sonuc["yok"]
    o = np.argsort(ids)
    axs[0].plot(Cg[o, 0], Cg[o, 1], "k-", lw=2, label="yer gerçeği")
    for st, (ids, e1, Ch, Cg, e2, Ch2) in sonuc.items():
        o = np.argsort(ids)
        axs[0].plot(Ch[o, 0], Ch[o, 1], ".-", color=renk[st], ms=3, lw=1, label=f"BA: {st}")
        axs[1].plot(ids[o], 1000 * e1[o], ".-", color=renk[st], ms=3, label=f"BA: {st}")
    axs[0].set_aspect("equal")
    axs[0].set_xlabel("x (m)")
    axs[0].set_ylabel("y (m)")
    axs[0].set_title("Kamera merkezleri (ilk çiftle hizalı, üstten)")
    axs[0].legend(fontsize=8)
    axs[1].set_xlabel("seçilen kare no")
    axs[1].set_ylabel("konum hatası (mm)")
    axs[1].set_title("Birikimli kayma: hata kare no ile")
    axs[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(CIKTI / "0023_kayma.png", dpi=110)
    plt.close(fig)
    print("yazıldı: 0023_kayma.png")


def sekil_colmap(sonuc, noktalar):
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    renk = {"artımlı": "#1f77b4", "artımlı (tam eşleme)": "#2ca02c", "küresel (GLOMAP)": "#ff7f0e"}
    Ch, Cg, e = sonuc["artımlı"]
    axs[0].plot(Cg[:, 0], Cg[:, 1], "k-", lw=2, label="yer gerçeği")
    for k, (Ch, Cg, e) in sonuc.items():
        axs[0].plot(Ch[:, 0], Ch[:, 1], ".", color=renk[k], ms=4, label=f"{k}: RMSE {1000*np.sqrt(np.mean(e**2)):.1f} mm")
    axs[0].set_aspect("equal")
    axs[0].set_xlabel("x (m)")
    axs[0].set_ylabel("y (m)")
    axs[0].set_title("COLMAP kamera merkezleri (Sim(3) hizalı)")
    axs[0].legend(fontsize=8)
    z = noktalar[:, 2]
    k = (z > np.percentile(z, 2)) & (z < np.percentile(z, 98))
    axs[1].scatter(noktalar[k, 0], noktalar[k, 2], s=0.5, c=noktalar[k, 1], cmap="viridis")
    axs[1].set_xlabel("x (COLMAP birimi)")
    axs[1].set_ylabel("z (COLMAP birimi)")
    axs[1].set_title(f"Seyrek nokta bulutu, üstten ({k.sum()} nokta)")
    axs[1].set_aspect("equal")
    fig.tight_layout()
    fig.savefig(CIKTI / "0023_colmap.png", dpi=110)
    plt.close(fig)
    print("yazıldı: 0023_colmap.png")


def main():
    if not (TUM / "rgb.txt").exists():
        print("Veri yok. İndir: https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_xyz.tgz "
              f"ve {TUM.parent} altına aç.")
        sys.exit(1)
    T0 = time.perf_counter()
    elle_ornek()
    bolum_epnp()
    adlar, gt = tum_oku()
    sec, keskin = kare_sec(adlar)
    sekil_kare(keskin, sec)
    G, E, ilk, Rt = artimli_sfm(sec, adlar, gt)
    sonuc = bolum_kayma(G, E, ilk, Rt, sec, adlar, gt)
    sekil_kayma(sonuc)
    if "--colmapsiz" not in sys.argv:
        sc, nok = bolum_colmap(sec, adlar, gt)
        sekil_colmap(sc, nok)
    print(f"\ntoplam süre: {time.perf_counter()-T0:.0f} s")


if __name__ == "__main__":
    main()
