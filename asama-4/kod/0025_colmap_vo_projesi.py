"""Ders 0025 — Proje: 200 karelik videoda COLMAP ve ORB-SLAM3.

Bölümler:
  1. Elle örnek: şerit görüntüde Laplace varyansı, pencere seçimi, çift sayısı, Umeyama, paralaks.
  2. Laplace varyansının Fourier (Parseval) karşılığı ve bulanıklıkla tekdüze düşüşü.
  3. Kare çıkarma ve seçme: video denemesi, 798 karede keskinlik, 200 pencere, bulanık eleme,
     bozulma giderme, ORB-SLAM3 girdisi (rgb.txt).
  4. COLMAP (pycolmap): öznitelik, ardışık eşleme, artımlı mapper; aşama süreleri;
     kaydedilen kare oranı; ortalama yeniden projeksiyon hatasının elle hesabı.
  5. Görsel odometri (ORB + esas matris + PnP): ORB-SLAM3'ün yerine, kare başına ms.
  6. Hizalama ve hata: Umeyama Sim(3) (pycolmap ile karşılaştırma), ATE RMSE ve RPE;
     başvuru COLMAP; yer gerçeği (TUM groundtruth) ile tekrar; ORB-SLAM3 çıktısı varsa o da.
  7. Süre tablosu (Markdown).
  8. Başarısızlık çözümlemesi: kötü ilk değer, izleme kaybı (örtme), sabit adım ile seçim.
  9. Şekiller.

Çalıştırma: asama-4\\.venv\\Scripts\\python.exe asama-4\\kod\\0025_colmap_vo_projesi.py
Kendi videon için: ... 0025_colmap_vo_projesi.py --video yol.mp4 (bu makinede kamera yok; çalıştırılmadı).
"""
import platform
import shutil
import sys
import time
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pycolmap
import scipy
from scipy.spatial.transform import Rotation

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

KOK = Path(__file__).resolve().parents[1]               # asama-4
VERI = KOK / "veri" / "tum" / "rgbd_dataset_freiburg1_xyz"
CIKTI = KOK / "kod" / "cikti"
ARA = KOK / ".denetim" / "0025_ara"                      # yalnız bu dersin ara dosyaları
TUM_ADRES = "https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_xyz.tgz"

# TUM fr1 RGB kamerası (cvg.cit.tum.de, file_formats sayfası): fx fy cx cy, d0..d4 = k1 k2 p1 p2 k3
K = np.array([[517.3, 0.0, 318.6], [0.0, 516.5, 255.3], [0.0, 0.0, 1.0]])
DIST = np.array([0.2624, -0.9531, -0.0054, 0.0026, 1.1633])
N_PENCERE = 200          # hedef kare sayısı = pencere sayısı
GAMMA_BULANIK = 0.5      # pencerenin en iyisi yerel medyanın %50'sinin altındaysa ele
YEREL_YARICAP = 5        # yerel medyan: ±5 pencere
YEREL_KARE = 5           # görsel odometride yerel harita: son 5 iyi kare
OVERLAP = 10             # ardışık eşlemede komşu sayısı
np.set_printoptions(precision=4, suppress=True)


# ---------------------------------------------------------------- yardımcılar
def laplace_varyansi(gri):
    """4-komşu Laplace (ksize=1: [0 1 0; 1 -4 1; 0 1 0]) çıktısının varyansı."""
    return float(cv2.Laplacian(gri, cv2.CV_64F, ksize=1).var())


def laplace_periyodik(a):
    """Aynı çekirdek, kenarda sarmalı (periyodik) sınırla; Fourier denetimi için."""
    return (np.roll(a, 1, 0) + np.roll(a, -1, 0) + np.roll(a, 1, 1) + np.roll(a, -1, 1) - 4 * a)


def tum_listesi(kok=VERI):
    """rgb.txt: (zaman damgası, göreli yol) listesi."""
    if not (kok / "rgb.txt").exists():
        sys.exit(f"Veri yok: {kok}\nİndir ve aç: {TUM_ADRES}")
    return [(float(t), f) for t, f in
            (s.split() for s in open(kok / "rgb.txt") if not s.startswith("#"))]


def video_kareleri(yol):
    """Videodan kare çıkarma: (zaman_s, BGR kare). Kendi videon için kullanılır."""
    cap = cv2.VideoCapture(str(yol))
    if not cap.isOpened():
        raise IOError(f"açılamadı: {yol}")
    while True:
        ok, kare = cap.read()
        if not ok:
            break
        yield cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0, kare
    cap.release()


def pencere_sec(s, n_pencere=N_PENCERE, gamma=GAMMA_BULANIK, r=YEREL_YARICAP):
    """Her pencerenin en keskin karesi; yerel medyanın gamma katından düşükse elenir."""
    pencereler = np.array_split(np.arange(len(s)), n_pencere)
    en_iyi = np.array([p[np.argmax(s[p])] for p in pencereler])
    ilk = np.array([p[0] for p in pencereler])
    b = s[en_iyi]
    yerel = np.array([np.median(b[max(0, k - r):k + r + 1]) for k in range(len(b))])
    tut = b >= gamma * yerel
    return en_iyi, ilk, yerel, tut


def ardisik_cift_sayisi(n, o):
    """Her i için i+1..i+o (dizinin içinde kalanlar): sum_i min(o, n-1-i)."""
    return int(sum(min(o, n - 1 - i) for i in range(n)))


def umeyama(P, Q):
    """Q ≈ s R P + t için kapalı çözüm (Bölüm 6). P, Q: (n, 3)."""
    n = len(P)
    mp, mq = P.mean(0), Q.mean(0)
    Pc, Qc = P - mp, Q - mq
    sp2 = (Pc ** 2).sum() / n                      # sigma_p^2
    S = Qc.T @ Pc / n                              # Sigma = (1/n) sum q' p'^T
    U, D, Vt = np.linalg.svd(S)
    W = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:   # yansımayı engelle
        W[2, 2] = -1.0
    R = U @ W @ Vt
    s = float((D * np.diag(W)).sum() / sp2)
    t = mq - s * R @ mp
    return s, R, t


def ate_rmse(P, Q):
    """Sim(3) hizalı mutlak yörünge hatası: sqrt(mean ||q - (sRp+t)||^2)."""
    s, R, t = umeyama(P, Q)
    e = np.linalg.norm(Q - (s * (R @ P.T).T + t), axis=1)
    return float(np.sqrt((e ** 2).mean())), e, (s, R, t)


def rpe(Rq, Cq, Rp, Cp, s, h):
    """Göreli poz hatası. R*: dünyadan-kameraya değil, kameradan-dünyaya dönme (R_wc); C*: merkez.
    Tahminin ötelemesi s ile ölçeklenir. h: ortak dizide indis farkı (kayıp karelerin iki yanı
    ardışık sayılır). Dönüş: öteleme RMSE, ortalama açı (derece)."""
    et, ea = [], []
    for i in range(len(Cq) - h):
        j = i + h
        dRq, dtq = Rq[i].T @ Rq[j], Rq[i].T @ (Cq[j] - Cq[i])
        dRp, dtp = Rp[i].T @ Rp[j], Rp[i].T @ (Cp[j] - Cp[i]) * s
        RE = dRq.T @ dRp
        et.append(np.linalg.norm(dRq.T @ (dtp - dtq)))
        ea.append(np.degrees(np.arccos(np.clip((np.trace(RE) - 1) / 2, -1, 1))))
    et = np.array(et)
    return float(np.sqrt((et ** 2).mean())), float(np.mean(ea))


def tum_yorunge_oku(yol):
    """TUM biçimi: t tx ty tz qx qy qz qw -> zaman, R_wc, C."""
    a = np.loadtxt(yol, comments="#")
    return a[:, 0], Rotation.from_quat(a[:, 4:8]).as_matrix(), a[:, 1:4]


def iliskilendir(t_ara, t_ref, en_cok=0.02):
    """Her t_ara için en yakın t_ref; fark en_cok saniyeden küçükse (TUM associate kuralı)."""
    j = np.clip(np.searchsorted(t_ref, t_ara), 1, len(t_ref) - 1)
    j = np.where(np.abs(t_ref[j - 1] - t_ara) < np.abs(t_ref[j] - t_ara), j - 1, j)
    return j, np.abs(t_ref[j] - t_ara) < en_cok


def ozet(ms):
    ms = np.asarray(ms)
    return float(np.median(ms)), float(np.percentile(ms, 95))


# ---------------------------------------------------------------- görsel odometri
ORB = cv2.ORB_create(nfeatures=2000, scaleFactor=1.2, nlevels=8, fastThreshold=20)
BF = cv2.BFMatcher(cv2.NORM_HAMMING)


def eslestir(d_sorgu, d_hedef, oran=0.8):
    """knn (k=2) + oran testi; (sorgu_idx, hedef_idx) dizisi."""
    if d_sorgu is None or d_hedef is None or len(d_sorgu) < 2 or len(d_hedef) < 2:
        return np.empty((0, 2), int)
    m = [(a.queryIdx, a.trainIdx) for x in BF.knnMatch(d_sorgu, d_hedef, k=2)
         if len(x) == 2 for a, b in [x] if a.distance < oran * b.distance]
    return np.array(m, int).reshape(-1, 2)


def izdusum(R, t, X):
    x = (K @ (R @ X.T + t.reshape(3, 1))).T
    return x[:, :2] / x[:, 2:3]


def ucgenle(R1, t1, R2, t2, x1, x2, min_aci):
    """İki pozdan DLT üçgenleme (Ders 0017) + süzgeç: iki kamerada pozitif derinlik,
    yeniden projeksiyon < 2 px, üçgenleme açısı > min_aci derece."""
    P1 = K @ np.hstack([R1, t1.reshape(3, 1)])
    P2 = K @ np.hstack([R2, t2.reshape(3, 1)])
    Xh = cv2.triangulatePoints(P1, P2, x1.T.astype(np.float64), x2.T.astype(np.float64))
    X = (Xh[:3] / Xh[3]).T
    z1 = (R1 @ X.T + t1.reshape(3, 1))[2]
    z2 = (R2 @ X.T + t2.reshape(3, 1))[2]
    e1 = np.linalg.norm(izdusum(R1, t1, X) - x1, axis=1)
    e2 = np.linalg.norm(izdusum(R2, t2, X) - x2, axis=1)
    C1, C2 = -R1.T @ t1, -R2.T @ t2
    a, b = X - C1, X - C2
    cosa = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)
    aci = np.degrees(np.arccos(np.clip(cosa, -1, 1)))
    iyi = (z1 > 0) & (z2 > 0) & (e1 < 2) & (e2 < 2) & (aci > min_aci) & np.isfinite(X).all(1)
    return X, iyi, aci


def gorsel_odometri(kareler, ilk_paralaks=20.0, ilk_min_aci=1.0, min_aci=1.0, min_ic=30,
                    kayip_sinir=10, tohum=0):
    """İz (track) tabanlı monoküler görsel odometri. kareler: gri görüntü listesi.
    Her ORB noktası bir ize bağlanır. İz ilk görüldüğü karenin pozunu ve pikselini saklar.
    Açı yeterince büyüyünce iz, ilk gözlem ile şimdiki kare arasında üçgenlenir (3B nokta).
    Poz: bir önceki iyi karenin 3B'li izleriyle PnP. Dönüş: (R_cw, t_cw) ya da None,
    kesim (segment) no, aşama süreleri, kare başına toplam ms, olaylar."""
    cv2.setRNGSeed(tohum)                        # OpenCV RNG tohumu: koşu tekrarlanabilir olsun
    n = len(kareler)
    poz, kesim = [None] * n, np.full(n, -1)
    sure = {k: np.zeros(n) for k in ("öznitelik", "eşleme", "poz", "üçgenleme")}
    olay = dict(ilk=[], kayip=[], yeniden_baslat=[], ilk_aci=[], ilk_nokta=[], ilk_poz=[],
                yeniden_proj=[], iz=[])
    durum, ref, onceki, seg, ardisik_kayip = "bos", None, None, -1, 0
    son_kareler = []
    iz_kare, iz_px, iz_X = [], [], []           # her iz: ilk kare, ilk piksel, 3B (ya da nan)

    def yeni_iz(kare_no, p):
        bas = len(iz_kare)
        iz_kare.extend([kare_no] * len(p))
        iz_px.extend(list(p))
        iz_X.extend([np.full(3, np.nan)] * len(p))
        return np.arange(bas, bas + len(p))

    for i, g in enumerate(kareler):
        t0 = time.perf_counter()
        kp, des = ORB.detectAndCompute(g, None)
        pts = np.float32([k.pt for k in kp]).reshape(-1, 2)
        t1 = time.perf_counter()
        sure["öznitelik"][i] = (t1 - t0) * 1e3
        if durum == "bos":                       # başlatmanın referans karesi
            if len(kp) >= 200:
                ref = dict(i=i, pts=pts, des=des)
                durum = "ilk"
            continue
        if durum == "ilk":                       # iki görüntüden başlatma (Ders 0016-0017)
            m = eslestir(des, ref["des"])
            t2 = time.perf_counter()
            sure["eşleme"][i] = (t2 - t1) * 1e3
            if len(m) < 100:
                if len(kp) >= 200 and len(m) < 30:      # referans işe yaramıyor: yenile
                    ref = dict(i=i, pts=pts, des=des)
                continue
            x1, x2 = ref["pts"][m[:, 1]], pts[m[:, 0]]
            if np.median(np.linalg.norm(x2 - x1, axis=1)) < ilk_paralaks:
                continue                         # paralaks yetersiz: bekle
            E, mk = cv2.findEssentialMat(x1, x2, K, cv2.RANSAC, 0.999, 1.0)
            if E is None or E.shape != (3, 3):
                continue
            _, R, t, mk = cv2.recoverPose(E, x1, x2, K, mask=mk)
            ic = mk.ravel() > 0
            X, iyi, aci = ucgenle(np.eye(3), np.zeros(3), R, t.ravel(), x1[ic], x2[ic], ilk_min_aci)
            if iyi.sum() < 50:
                continue
            seg += 1
            iz_kare.clear(); iz_px.clear(); iz_X.clear()
            poz[ref["i"]], kesim[ref["i"]] = (np.eye(3), np.zeros(3)), seg
            poz[i], kesim[i] = (R, t.ravel()), seg
            izler = yeni_iz(i, pts)
            for q, Xq in zip(m[ic][iyi, 0], X[iyi]):
                iz_X[izler[q]] = Xq
            olay["ilk"].append((ref["i"], i))
            olay["ilk_aci"].append(float(np.median(aci[iyi])))
            olay["ilk_nokta"].append(int(iyi.sum()))
            olay["ilk_poz"].append((R, t.ravel()))
            onceki = dict(i=i, pts=pts, des=des, iz=izler,
                          uc3=np.array([np.isfinite(iz_X[k][0]) for k in izler], bool))
            son_kareler = [onceki]
            durum = "izle"
            sure["poz"][i] = (time.perf_counter() - t2) * 1e3
            continue
        # ---- izleme: yerel harita (son YEREL_KARE iyi karenin 3B'li izleri) ile PnP (Ders 0023)
        yerel = {}
        for fr in son_kareler:                   # eskiden yeniye: aynı izde en yeni tanımlayıcı kalır
            yerel.update(zip(fr["iz"][fr["uc3"]].tolist(), fr["des"][fr["uc3"]]))
        y_iz = np.array(list(yerel.keys()), int)
        y_des = np.array(list(yerel.values()), np.uint8).reshape(-1, 32)
        m3 = eslestir(des, y_des)
        m = eslestir(des, onceki["des"])         # 3B'siz izlerin devamı için önceki kare
        t2 = time.perf_counter()
        sure["eşleme"][i] = (t2 - t1) * 1e3
        basarili, n_ic = False, 0
        if len(m3) >= min_ic:
            obj = np.array([iz_X[k] for k in y_iz[m3[:, 1]]])
            img = pts[m3[:, 0]].astype(np.float64)
            ok, rv, tv, inl = cv2.solvePnPRansac(obj, img, K, None, iterationsCount=100,
                                                 reprojectionError=2.0, confidence=0.999,
                                                 flags=cv2.SOLVEPNP_EPNP)
            n_ic = 0 if inl is None else len(inl)
            if ok and n_ic >= min_ic:
                inl = inl.ravel()
                rv, tv = cv2.solvePnPRefineLM(obj[inl], img[inl], K, None, rv, tv)
                R, t = cv2.Rodrigues(rv)[0], tv.ravel()
                e = np.linalg.norm(izdusum(R, t, obj[inl]) - img[inl], axis=1)
                olay["yeniden_proj"].append(e)
                poz[i], kesim[i] = (R, t), seg
                basarili = True
        olay["iz"].append((i, len(m3), n_ic))
        t3 = time.perf_counter()
        sure["poz"][i] = (t3 - t2) * 1e3
        if not basarili:
            olay["kayip"].append(i)
            ardisik_kayip += 1
            if ardisik_kayip > kayip_sinir and len(kp) >= 200:   # uzun kayıp: yeni harita
                olay["yeniden_baslat"].append(i)
                ref = dict(i=i, pts=pts, des=des)
                durum, ardisik_kayip = "ilk", 0
            continue
        ardisik_kayip = 0
        # ---- iz devamı: PnP iç noktaları 3B izini; önceki kareyle 3B'siz eşleşmeler izini sürdürür
        izler = yeni_iz(i, pts)
        tid = onceki["iz"][m[:, 1]] if len(m) else np.zeros(0, int)
        uc = np.array([not np.isfinite(iz_X[k][0]) for k in tid], bool)
        izler[m[uc, 0]] = tid[uc]
        izler[m3[inl, 0]] = y_iz[m3[inl, 1]]
        aday = m[uc, 0]
        aday = aday[izler[aday] == tid[uc]]      # 3B izine geçen nokta aday olmaz
        # ---- üçgenleme: 3B'siz izler, ilk gözlem karesine göre gruplanır
        ilk_k = np.array([iz_kare[izler[q]] for q in aday], int)
        for f in np.unique(ilk_k):
            if poz[f] is None or f == i:
                continue
            qq = aday[ilk_k == f]
            x1 = np.array([iz_px[izler[q]] for q in qq], np.float64)
            X, iyi, _ = ucgenle(poz[f][0], poz[f][1], R, t, x1, pts[qq].astype(np.float64), min_aci)
            for q, Xq in zip(qq[iyi], X[iyi]):
                iz_X[izler[q]] = Xq
        sure["üçgenleme"][i] = (time.perf_counter() - t3) * 1e3
        onceki = dict(i=i, pts=pts, des=des, iz=izler,
                      uc3=np.array([np.isfinite(iz_X[k][0]) for k in izler], bool))
        son_kareler = (son_kareler + [onceki])[-YEREL_KARE:]
    toplam = sum(sure.values())
    return poz, kesim, sure, toplam, olay


def merkez_ve_donme(poz_listesi):
    """(R_cw, t_cw) -> (R_wc, C = -R_cw^T t_cw)."""
    return (np.array([R.T for R, t in poz_listesi]),
            np.array([-R.T @ t for R, t in poz_listesi]))


# ---------------------------------------------------------------- ana akış
def main():
    t_bas = time.perf_counter()
    ARA.mkdir(parents=True, exist_ok=True)
    CIKTI.mkdir(parents=True, exist_ok=True)
    cv2.setRNGSeed(0)
    pycolmap.set_random_seed(0)
    print(f"Python {platform.python_version()}, NumPy {np.__version__}, SciPy {scipy.__version__}, "
          f"OpenCV {cv2.__version__}, pycolmap {pycolmap.__version__}, "
          f"OpenCV iş parçacığı {cv2.getNumThreads()}")

    # ============================================================ 1. Elle örnek
    print("\n== 1. Elle örnek ==")
    serit = np.tile(np.array([0, 0, 4, 4], float), (4, 1))
    lap = laplace_periyodik(serit)
    bul = (np.roll(serit, 1, 1) + 2 * serit + np.roll(serit, -1, 1)) / 4
    lapb = laplace_periyodik(bul)
    print(f"şerit satırı {serit[0]} -> Laplace {lap[0]}, varyans {lap.var():.1f}")
    print(f"[1 2 1]/4 bulanık {bul[0]} -> Laplace {lapb[0]}, varyans {lapb.var():.1f}, "
          f"oran {lapb.var() / lap.var():.4f}; |H_G(1/4)|^2 = {((1 + np.cos(np.pi / 2)) / 2) ** 2:.4f}")
    pen = np.array([120.0, 95.0, 140.0, 60.0])
    print(f"pencere {pen}: seçilen indis {int(np.argmax(pen))}, değer {pen.max():.0f}; "
          f"yerel medyan 300 ise eşik {GAMMA_BULANIK * 300:.0f} -> "
          f"{'tut' if pen.max() >= GAMMA_BULANIK * 300 else 'ele'}")
    print(f"çift sayısı N=200, o=10: ardışık {ardisik_cift_sayisi(200, 10)} "
          f"(formül 10N-55 = {10 * 200 - 55}); kapsamlı {200 * 199 // 2}")
    p = np.array([[0, 0, 0], [2, 0, 0], [0, 2, 0]], float)
    Rz = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], float)
    q = (2 * (Rz @ p.T)).T + np.array([1, 1, 0])
    s_, R_, t_ = umeyama(p, q)
    Pc = p - p.mean(0)
    print(f"Umeyama: q = {q.tolist()}; mu_p {p.mean(0)}, mu_q {q.mean(0)}; "
          f"sigma_p^2 = {(Pc ** 2).sum() / 3:.4f}")
    Sig = (q - q.mean(0)).T @ Pc / 3
    print(f"Sigma =\n{Sig}\ntekil değerler {np.linalg.svd(Sig)[1]}")
    print(f"s = {s_:.4f}, R =\n{R_}\nt = {t_}")
    e = np.array([0.03, 0.04, 0.05, 0.0])
    print(f"ATE örnek: artıklar {e} -> RMSE {np.sqrt((e ** 2).mean()):.4f}, ortalama {e.mean():.4f}")
    for b in (0.01, 0.1):
        nu = K[0, 0] * b / 1.0
        print(f"paralaks: f=517.3, Z=1 m, b={b} m -> disparite nu = {nu:.2f} px; 1 px hata -> "
              f"göreli derinlik hatası {1 / nu:.4f}; açı {np.degrees(2 * np.arctan(b / 2)):.3f} derece")

    # ============================================================ 2. Laplace varyansı ve Fourier
    print("\n== 2. Laplace varyansı: Parseval denetimi ve bulanıklık ==")
    liste = tum_listesi()
    g0 = cv2.imread(str(VERI / liste[0][1]), cv2.IMREAD_GRAYSCALE).astype(np.float64)
    L = laplace_periyodik(g0)
    H, W = g0.shape
    u = np.fft.fftfreq(W)[None, :]
    v = np.fft.fftfreq(H)[:, None]
    HL = 2 * np.cos(2 * np.pi * u) + 2 * np.cos(2 * np.pi * v) - 4
    F = np.fft.fft2(g0)
    var_fourier = (np.abs(HL * F) ** 2).sum() / (H * W) ** 2
    print(f"ilk kare: periyodik Laplace varyansı {L.var():.4f}; Fourier toplamı {var_fourier:.4f}; "
          f"göreli fark {abs(L.var() - var_fourier) / L.var():.2e} (eşik 1e-9)")
    print(f"ilk kare: cv2.Laplacian (yansımalı kenar) varyansı {laplace_varyansi(g0.astype(np.uint8)):.4f}")
    onceki = np.inf
    tekduze = True
    for sg in (0.0, 0.5, 1.0, 1.5, 2.0, 3.0):
        b = g0 if sg == 0 else cv2.GaussianBlur(g0, (0, 0), sg)
        vv = laplace_varyansi(b)
        tekduze &= vv < onceki
        onceki = vv
        print(f"  Gauss sigma = {sg:.1f}: Laplace varyansı {vv:9.3f}")
    print(f"sigma arttıkça tekdüze azalıyor mu: {tekduze}")

    # ============================================================ 3. Kare çıkarma ve seçme
    print("\n== 3. Kare çıkarma ve seçme ==")
    deneme = ARA / "0025_deneme.avi"
    vw = cv2.VideoWriter(str(deneme), cv2.VideoWriter_fourcc(*"MJPG"), 30, (640, 480))
    for _, f in liste[:30]:
        vw.write(cv2.imread(str(VERI / f)))
    vw.release()
    vk = list(video_kareleri(deneme))
    print(f"video denemesi: 30 kare yazıldı, {len(vk)} kare okundu; son zaman {vk[-1][0]:.4f} s; "
          f"ilk kare keskinliği PNG {laplace_varyansi(cv2.cvtColor(cv2.imread(str(VERI / liste[0][1])), cv2.COLOR_BGR2GRAY)):.1f}, "
          f"MJPG {laplace_varyansi(cv2.cvtColor(vk[0][1], cv2.COLOR_BGR2GRAY)):.1f}")
    zaman = np.array([t for t, _ in liste])
    t_k0 = time.perf_counter()
    s = np.array([laplace_varyansi(cv2.imread(str(VERI / f), cv2.IMREAD_GRAYSCALE)) for _, f in liste])
    t_k1 = time.perf_counter()
    print(f"{len(liste)} kare, süre {zaman[-1] - zaman[0]:.2f} s, ortalama hız "
          f"{(len(liste) - 1) / (zaman[-1] - zaman[0]):.2f} Hz; keskinlik süresi {(t_k1 - t_k0):.2f} s "
          f"({(t_k1 - t_k0) / len(liste) * 1e3:.2f} ms/kare)")
    print(f"keskinlik yüzdelikleri (0, 5, 50, 95, 100): {np.percentile(s, [0, 5, 50, 95, 100]).round(1)}")
    en_iyi, ilk, yerel, tut = pencere_sec(s)
    secim = en_iyi[tut]
    print(f"{N_PENCERE} pencere (uzunluk {min(len(p) for p in np.array_split(np.arange(len(s)), N_PENCERE))}-"
          f"{max(len(p) for p in np.array_split(np.arange(len(s)), N_PENCERE))}); elenen pencere {int((~tut).sum())}: "
          f"{np.where(~tut)[0].tolist()}; seçilen kare {len(secim)}")
    print(f"seçilen karelerin keskinlik medyanı {np.median(s[secim]):.1f}; her pencerenin ilk karesi "
          f"(sabit adım) medyanı {np.median(s[ilk]):.1f}; sabit adımda eşik altı {int((s[ilk] < GAMMA_BULANIK * yerel).sum())}")
    kdir = ARA / "kareler"
    if kdir.exists():
        shutil.rmtree(kdir)
    kdir.mkdir(parents=True)
    adlar, gri_kareler, ts = [], [], []
    for j, k in enumerate(secim):
        bgr = cv2.undistort(cv2.imread(str(VERI / liste[k][1])), K, DIST)   # yeni K = K
        ad = f"{j:03d}_{liste[k][0]:.6f}.png"
        cv2.imwrite(str(kdir / ad), bgr)
        adlar.append(ad)
        gri_kareler.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
        ts.append(liste[k][0])
    ts = np.array(ts)
    xy = np.array([[0, 0], [639, 0], [0, 479], [639, 479]], np.float64).reshape(-1, 1, 2)
    duz = cv2.undistortPoints(xy, K, DIST, P=K).reshape(-1, 2)
    print(f"bozulma giderme: köşe pikselleri {xy.reshape(-1, 2).tolist()} -> {duz.round(2).tolist()}")
    odir = ARA / "orbslam3"
    odir.mkdir(exist_ok=True)
    with open(odir / "rgb.txt", "w") as fh:
        fh.write("# 0025: seçilen kareler (bozulmalı özgün PNG; TUM1.yaml ile)\n# timestamp filename\n")
        for k in secim:
            fh.write(f"{liste[k][0]:.6f} {liste[k][1]}\n")
    print(f"ORB-SLAM3 girdisi yazıldı: {odir / 'rgb.txt'} ({len(secim)} satır)")

    # ============================================================ 4. COLMAP
    print("\n== 4. COLMAP (pycolmap) ==")
    cdir = ARA / "colmap"
    if cdir.exists():
        shutil.rmtree(cdir)
    (cdir / "sparse").mkdir(parents=True)
    db = cdir / "database.db"
    oku = pycolmap.ImageReaderOptions()
    oku.camera_model = "PINHOLE"
    oku.camera_params = f"{K[0, 0]},{K[1, 1]},{K[0, 2]},{K[1, 2]}"
    cik = pycolmap.FeatureExtractionOptions()
    cik.num_threads = -1
    tc0 = time.perf_counter()
    pycolmap.extract_features(db, kdir, image_names=adlar, camera_mode=pycolmap.CameraMode.SINGLE,
                              reader_options=oku, extraction_options=cik, device=pycolmap.Device.cpu)
    tc1 = time.perf_counter()
    eo = pycolmap.SequentialPairingOptions()
    eo.overlap = OVERLAP
    eo.quadratic_overlap = False
    eo.loop_detection = False
    pycolmap.match_sequential(db, pairing_options=eo, device=pycolmap.Device.cpu)
    tc2 = time.perf_counter()
    mo = pycolmap.IncrementalPipelineOptions()
    mo.ba_refine_focal_length = False
    mo.ba_refine_principal_point = False
    mo.ba_refine_extra_params = False
    mo.mapper.abs_pose_refine_focal_length = False
    mo.mapper.abs_pose_refine_extra_params = False
    mo.random_seed = 0
    modeller = pycolmap.incremental_mapping(db, kdir, cdir / "sparse", options=mo)
    tc3 = time.perf_counter()
    vt = pycolmap.Database.open(db)
    n_kp = [vt.num_keypoints_for_image(im.image_id) for im in vt.read_all_images()]
    n_cift, n_dog = vt.num_matched_image_pairs(), vt.num_verified_image_pairs()
    vt.close()
    colmap_sure = {"öznitelik": tc1 - tc0, "eşleme": tc2 - tc1, "mapper": tc3 - tc2}
    print(f"öznitelik: {len(n_kp)} görüntü, nokta medyanı {int(np.median(n_kp))}, süre {tc1 - tc0:.2f} s")
    print(f"eşleme: eşlenen çift {n_cift} (formül {ardisik_cift_sayisi(len(adlar), OVERLAP)}), "
          f"geometrik doğrulanmış {n_dog}; süre {tc2 - tc1:.2f} s")
    print(f"mapper: {len(modeller)} model, boyutlar {[m.num_reg_images() for m in modeller.values()]}; "
          f"süre {tc3 - tc2:.2f} s")
    rec = max(modeller.values(), key=lambda m: m.num_reg_images())
    rec.update_point_3d_errors()
    n_reg = rec.num_reg_images()
    print(f"kaydedilen kare oranı: {n_reg}/{len(adlar)} = {n_reg / len(adlar):.4f}; 3B nokta "
          f"{rec.num_points3D()}, ortalama iz uzunluğu {rec.compute_mean_track_length():.2f}")
    hatalar, nokta_ort = [], []
    for pid, P3 in rec.points3D.items():
        ee = []
        for el in P3.track.elements:
            im = rec.images[el.image_id]
            pr = im.project_point(P3.xyz)
            ee.append(np.linalg.norm(pr - im.points2D[el.point2D_idx].xy))
        hatalar += ee
        nokta_ort.append(np.mean(ee))
    print(f"ortalama yeniden projeksiyon hatası: COLMAP {rec.compute_mean_reprojection_error():.4f} px; "
          f"elle nokta başına ortalamaların ortalaması {np.mean(nokta_ort):.4f}; gözlem başına "
          f"{np.mean(hatalar):.4f} (gözlem {len(hatalar)}); RMS {np.sqrt(np.mean(np.square(hatalar))):.4f}")
    c_ad, c_R, c_C = [], [], []
    for im in rec.images.values():
        if im.has_pose:
            T = im.cam_from_world()
            Rcw = T.rotation.matrix()
            c_ad.append(im.name)
            c_R.append(Rcw.T)
            c_C.append(-Rcw.T @ T.translation)
    sira = np.argsort(c_ad)
    c_ad = [c_ad[k] for k in sira]
    c_R, c_C = np.array(c_R)[sira], np.array(c_C)[sira]
    c_idx = np.array([adlar.index(a) for a in c_ad])
    print(f"kaydedilmeyen kareler (indis): {sorted(set(range(len(adlar))) - set(c_idx.tolist()))}")

    # ============================================================ 5. Görsel odometri
    print("\n== 5. Görsel odometri (ORB + E + PnP), ORB-SLAM3 yerine ==")
    for _ in range(3):                                         # ısınma
        ORB.detectAndCompute(gri_kareler[0], None)
    kosular = [gorsel_odometri(gri_kareler) for _ in range(3)]  # süre: 3 tekrarın kare başına medyanı
    poz, kesim, _, _, olay = kosular[0]
    sure = {k: np.median([kz[2][k] for kz in kosular], axis=0) for k in kosular[0][2]}
    toplam = np.median([kz[3] for kz in kosular], axis=0)
    maske = [np.array([p is not None for p in kz[0]]) for kz in kosular]
    fark = [np.abs(merkez_ve_donme([p for p in kz[0] if p is not None])[1]
                   - merkez_ve_donme([p for p in poz if p is not None])[1]).max()
            if (mk == maske[0]).all() else np.inf for kz, mk in zip(kosular, maske)]
    print(f"3 tekrar: kaydedilen kare {[int(mk.sum()) for mk in maske]}; ilk tekrara göre en büyük "
          f"merkez farkı {max(fark):.2e}")
    izli = np.array([p is not None for p in poz])
    print(f"başlatma çifti {olay['ilk']}, ilk üçgenleme açısı medyanı {olay['ilk_aci'][0]:.2f} derece, "
          f"nokta {olay['ilk_nokta'][0]}")
    print(f"kaydedilen (pozu olan) kare oranı {izli.sum()}/{len(poz)} = {izli.mean():.4f}; kayıp kare "
          f"{len(olay['kayip'])}; yeniden başlatma {len(olay['yeniden_baslat'])}; kesim {kesim.max() + 1}")
    rp = np.concatenate(olay["yeniden_proj"])
    print(f"ortalama yeniden projeksiyon hatası (PnP iç noktaları) {rp.mean():.4f} px, gözlem {len(rp)}")
    vo_ms = ozet(toplam[1:])
    for k, v in sure.items():
        a = v[1:]
        print(f"  {k:9s}: medyan {np.median(a):7.3f} ms, p95 {np.percentile(a, 95):7.3f} ms, "
              f"toplam {a.sum() / 1e3:6.3f} s")
    print(f"kare başına toplam: medyan {vo_ms[0]:.3f} ms, p95 {vo_ms[1]:.3f} ms; bütün dizi "
          f"{toplam.sum() / 1e3:.3f} s")

    # ============================================================ 6. Hizalama ve hata
    print("\n== 6. Hizalama ve hata ==")
    rng = np.random.default_rng(0)
    A = rng.normal(size=(50, 3))
    Rg = Rotation.from_rotvec([0.3, -0.5, 0.8]).as_matrix()
    B = 2.5 * (Rg @ A.T).T + np.array([1.0, -2.0, 0.5]) + rng.normal(scale=0.01, size=(50, 3))
    s1, R1, t1 = umeyama(A, B)
    sim = pycolmap.estimate_sim3d(A, B)
    print(f"sentetik: gerçek s = 2.5; Umeyama s = {s1:.6f}; pycolmap s = {sim.scale:.6f}; "
          f"|R farkı| = {np.abs(R1 - sim.rotation.matrix()).max():.2e}; "
          f"|t farkı| = {np.abs(t1 - sim.translation).max():.2e} (eşik 1e-6)")
    Ar = A.copy()
    Ar[:, 2] *= -1                                           # aynalı küme: det kontrolü gerekir
    sR = umeyama(Ar, B)[1]
    print(f"aynalı girdide det(R) = {np.linalg.det(sR):+.4f} (yansıma engellendi)")

    gt_t, gt_R, gt_C = tum_yorunge_oku(VERI / "groundtruth.txt")
    j, ok = iliskilendir(ts, gt_t)
    print(f"yer gerçeği eşleşmesi: {ok.sum()}/{len(ts)} kare, en büyük zaman farkı "
          f"{np.abs(gt_t[j] - ts)[ok].max() * 1e3:.2f} ms")
    v_idx = np.where(izli & (kesim == np.bincount(kesim[kesim >= 0]).argmax()))[0]
    v_R, v_C = merkez_ve_donme([poz[k] for k in v_idx])
    sonuc = {}

    def degerlendir(ad, idx_e, Re, Ce, idx_r, Rr, Cr):
        ortak = np.intersect1d(idx_e, idx_r)
        ie = np.searchsorted(idx_e, ortak)
        ir = np.searchsorted(idx_r, ortak)
        ate, e, (s, Ral, tal) = ate_rmse(Ce[ie], Cr[ir])
        r1 = rpe(Rr[ir], Cr[ir], Re[ie], Ce[ie], s, 1)
        r8 = rpe(Rr[ir], Cr[ir], Re[ie], Ce[ie], s, 8)
        yol = np.linalg.norm(np.diff(Cr[ir], axis=0), axis=1).sum()
        sonuc[ad] = dict(n=len(ortak), ate=ate, s=s, r1=r1, r8=r8, e=e, ortak=ortak,
                         hiz=(s * (Ral @ Ce[ie].T).T + tal), ref=Cr[ir], yol=yol)
        print(f"{ad:22s}: ortak {len(ortak):3d}; ATE RMSE {ate:.4f}; ölçek s {s:.4f}; "
              f"RPE(1) {r1[0]:.4f} / {r1[1]:.3f} der; RPE(8) {r8[0]:.4f} / {r8[1]:.3f} der; "
              f"başvuru yol uzunluğu {yol:.4f}; en büyük artık {e.max():.4f} (kare {ortak[np.argmax(e)]})")

    g_idx = np.where(ok)[0]
    g_R, g_C = gt_R[j[ok]], gt_C[j[ok]]
    print("(birimler: COLMAP başvuru iken COLMAP birimi; yer gerçeği başvuru iken metre)")
    degerlendir("VO -> COLMAP", v_idx, v_R, v_C, c_idx, c_R, c_C)
    degerlendir("COLMAP -> yer gerçeği", c_idx, c_R, c_C, g_idx, g_R, g_C)
    degerlendir("VO -> yer gerçeği", v_idx, v_R, v_C, g_idx, g_R, g_C)
    ck = np.isin(c_idx, v_idx)                               # iki yöntemin ortak kareleri
    degerlendir("COLMAP -> yer gerçeği, VO kareleri", c_idx[ck], c_R[ck], c_C[ck], g_idx, g_R, g_C)
    orb = odir / "KeyFrameTrajectory.txt"
    if orb.exists():
        o_t, o_R, o_C = tum_yorunge_oku(orb)
        jj, okk = iliskilendir(o_t, ts, 0.001)
        degerlendir("ORB-SLAM3 -> COLMAP", jj[okk], o_R[okk], o_C[okk], c_idx, c_R, c_C)
        degerlendir("ORB-SLAM3 -> yer gerçeği", jj[okk], o_R[okk], o_C[okk], g_idx, g_R, g_C)
    else:
        print(f"ORB-SLAM3 çıktısı yok ({orb.name}): ORB-SLAM3 sütunu boş kalır")
    yuzde = 100 * sonuc["COLMAP -> yer gerçeği"]["ate"] / sonuc["COLMAP -> yer gerçeği"]["yol"]
    print(f"COLMAP ATE / yol uzunluğu = %{yuzde:.3f}")

    # ============================================================ 7. Süre tablosu
    print("\n== 7. Süre tablosu ==")
    n = len(adlar)
    ct = sum(colmap_sure.values())
    satir = [
        "| Yöntem | Aşama | Toplam s | Kare başına ms |",
        "|---|---|---|---|",
        *[f"| COLMAP | {k} | {v:.2f} | {v / n * 1e3:.1f} |" for k, v in colmap_sure.items()],
        f"| COLMAP | toplam | {ct:.2f} | {ct / n * 1e3:.1f} |",
        *[f"| Görsel odometri | {k} | {v[1:].sum() / 1e3:.3f} | {np.median(v[1:]):.2f} (medyan) |"
          for k, v in sure.items()],
        f"| Görsel odometri | toplam | {toplam.sum() / 1e3:.3f} | {vo_ms[0]:.2f} (medyan), {vo_ms[1]:.2f} (p95) |",
        "| ORB-SLAM3 | izleme | — | — (bu makinede çalıştırılmadı) |",
    ]
    tablo2 = [
        "",
        "| Karşılaştırma | Ortak kare | ATE RMSE | RPE(1) öteleme | RPE(1) dönme der | RPE(8) öteleme | Kaydedilen oran |",
        "|---|---|---|---|---|---|---|",
    ]
    oran = {"VO": izli.mean(), "COLMAP": n_reg / n}
    for ad, r in sonuc.items():
        tablo2.append(f"| {ad} | {r['n']} | {r['ate']:.4f} | {r['r1'][0]:.4f} | {r['r1'][1]:.3f} | "
                      f"{r['r8'][0]:.4f} | {oran.get(ad.split(' ')[0], float('nan')):.3f} |")
    metin = "\n".join(satir + tablo2)
    (CIKTI / "0025_olcum_tablosu.md").write_text(metin + "\n", encoding="utf-8")
    print(metin)

    # ============================================================ 8. Başarısızlık çözümlemesi
    print("\n== 8. Başarısızlık çözümlemesi ==")

    def kosu(ad, kareler, zamanlar, **kw):
        """VO'yu çalıştır; ana kesimi yer gerçeğine Sim(3) ile hizala."""
        pz, ks, _, tp, ol = gorsel_odometri(kareler, **kw)
        iz = np.array([p is not None for p in pz])
        ana = np.bincount(ks[ks >= 0]).argmax() if (ks >= 0).any() else 0
        idx = np.where(iz & (ks == ana))[0]
        R_, C_ = merkez_ve_donme([pz[k] for k in idx])
        jg, okg = iliskilendir(np.asarray(zamanlar)[idx], gt_t)
        ate = ate_rmse(C_[okg], gt_C[jg[okg]])[0]
        a0, a1 = ol["ilk"][0]
        (ja, jb), _ = iliskilendir(np.asarray(zamanlar)[[a0, a1]], gt_t)
        Rr, tr = ol["ilk_poz"][0]
        yon_gt = gt_R[ja].T @ (gt_C[jb] - gt_C[ja])           # kamera 0 çerçevesinde C1
        yon_e = -Rr.T @ tr
        yon_hata = np.degrees(np.arccos(np.clip(yon_gt @ yon_e / np.linalg.norm(yon_gt) / np.linalg.norm(yon_e), -1, 1)))
        R_gt = gt_R[jb].T @ gt_R[ja]
        don_hata = np.degrees(Rotation.from_matrix(R_gt.T @ Rr).magnitude())
        print(f"{ad:30s}: başlatma {ol['ilk'][:3]}, ilk açı medyanı "
              f"{(ol['ilk_aci'][0] if ol['ilk_aci'] else float('nan')):.3f} der, ilk nokta "
              f"{(ol['ilk_nokta'][0] if ol['ilk_nokta'] else 0)}; kayıtlı {iz.mean():.3f}; kayıp "
              f"{len(ol['kayip'])}; yeniden başlatma {len(ol['yeniden_baslat'])}; ana kesim "
              f"{len(idx)} kare; ATE (m) {ate:.4f}")
        print(f"{'':30s}  ilk çift: yer gerçeği taban {np.linalg.norm(yon_gt) * 1000:.2f} mm; "
              f"öteleme yönü hatası {yon_hata:.2f} der; dönme hatası {don_hata:.3f} der")
        return dict(idx=idx, C=C_, ate=ate, kayip=ol["kayip"], olay=ol)

    b_iyi = kosu("varsayılan (20 px, 1 der)", gri_kareler, ts)
    # kötü ilk değer: kameranın en yavaş olduğu ardışık iki ham kareden başla (ilk çeyrek)
    gz, gok = iliskilendir(zaman, gt_t)
    taban = np.linalg.norm(np.diff(gt_C[gz], axis=0), axis=1)
    taban[~(gok[:-1] & gok[1:])] = np.inf
    k0 = int(np.argmin(taban[:len(zaman) // 4]))
    def ham_gri(k):
        return cv2.cvtColor(cv2.undistort(cv2.imread(str(VERI / liste[k][1])), K, DIST), cv2.COLOR_BGR2GRAY)
    sonra = np.where(secim > k0 + 1)[0]
    kotu_kare = [ham_gri(k0), ham_gri(k0 + 1)] + [gri_kareler[k] for k in sonra]
    kotu_zaman = np.concatenate([zaman[[k0, k0 + 1]], ts[sonra]])
    print(f"kötü ilk değer: ilk çift ham kare {k0} ve {k0 + 1} ({(zaman[k0 + 1] - zaman[k0]) * 1e3:.1f} ms); "
          f"yer gerçeğinde taban çizgisi {taban[k0] * 1000:.2f} mm (ham karelerde medyan "
          f"{np.median(taban[np.isfinite(taban)]) * 1000:.2f} mm); ardından {len(sonra)} seçilmiş kare")
    b_kotu = kosu("kötü ilk değer (0 px, 0 der)", kotu_kare, kotu_zaman, ilk_paralaks=0.0, ilk_min_aci=0.0)
    b_kotu2 = kosu("aynı dizi, varsayılan süzgeç", kotu_kare, kotu_zaman)
    ortu = [g if not (90 <= k < 100) else np.full_like(g, 128) for k, g in enumerate(gri_kareler)]
    b_ortu = kosu("örtme: kare 90-99 gri", ortu, ts)
    ortu2 = [g if not (90 <= k < 125) else np.full_like(g, 128) for k, g in enumerate(gri_kareler)]
    b_ortu2 = kosu("örtme: kare 90-124 gri", ortu2, ts)
    sinir = []                                               # sınırdaki durum: ±1 gri düzeyi gürültü
    for th in range(1, 6):
        gr = np.random.default_rng(th)
        oy = [np.clip(g.astype(np.int16) + gr.integers(-1, 2, g.shape), 0, 255).astype(np.uint8)
              for g in ortu]
        pz, ks, _, _, ol = gorsel_odometri(oy)
        sinir.append(len(ol["yeniden_baslat"]))
        print(f"örtme 90-99 + ±1 gürültü (tohum {th}): kayıp {len(ol['kayip'])}, yeniden başlatma "
              f"{ol['yeniden_baslat']}, ana kesim {int(np.bincount(ks[ks >= 0]).max())} kare")
    sabit = [cv2.cvtColor(cv2.undistort(cv2.imread(str(VERI / liste[k][1])), K, DIST),
                          cv2.COLOR_BGR2GRAY) for k in ilk[tut]]
    b_sabit = kosu("sabit adım (pencere ilk karesi)", sabit, zaman[ilk[tut]])
    print(f"sabit adım keskinlik medyanı {np.median(s[ilk[tut]]):.1f}, en keskin seçim {np.median(s[secim]):.1f}")
    # izleme kaybının nedeni: kayıp karelerde hareket hızı ve yerel harita eşleşmesi
    gj, _ = iliskilendir(ts, gt_t)
    dt = np.diff(ts)
    v_hiz = np.linalg.norm(np.diff(gt_C[gj], axis=0), axis=1) / dt
    w_hiz = np.array([np.degrees(Rotation.from_matrix(gt_R[gj[k]].T @ gt_R[gj[k + 1]]).magnitude())
                      for k in range(len(gj) - 1)]) / dt
    kay = np.array(b_iyi["kayip"])
    eslesme = {r[0]: r[1] for r in b_iyi["olay"]["iz"]}
    print(f"hız (k-1 -> k): bütün kareler medyan {np.median(v_hiz):.3f} m/s, {np.median(w_hiz):.1f} der/s; "
          f"kayıp karelerde medyan {np.median(v_hiz[kay - 1]):.3f} m/s, {np.median(w_hiz[kay - 1]):.1f} der/s")
    print(f"kayıp kareler {kay.tolist()}; yerel harita eşleşmesi medyanı: kayıp {np.median([eslesme[k] for k in kay]):.0f}, "
          f"izlenen {np.median([v for k, v in eslesme.items() if k not in set(kay.tolist())]):.0f}; "
          f"keskinlik medyanı: kayıp {np.median(s[secim[kay]]):.1f}, bütün seçim {np.median(s[secim]):.1f}")

    # ============================================================ 9. Şekiller
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2), gridspec_kw=dict(width_ratios=[2.2, 1, 1]))
    ax[0].plot(np.arange(len(s)), s, color="0.7", lw=0.8, label="bütün kareler")
    ax[0].plot(en_iyi, GAMMA_BULANIK * yerel, "--", color="tab:red", lw=1, label=f"eşik {GAMMA_BULANIK} × yerel medyan")
    ax[0].plot(secim, s[secim], ".", color="tab:blue", ms=4, label=f"seçilen ({len(secim)})")
    ax[0].plot(en_iyi[~tut], s[en_iyi[~tut]], "x", color="tab:red", ms=8, label=f"elenen ({(~tut).sum()})")
    ax[0].set_xlabel("kare no (30 Hz)")
    ax[0].set_ylabel("Laplace varyansı")
    ax[0].legend(fontsize=8)
    ax[0].set_title("Keskinlik ve pencere seçimi")
    kes = int(np.argmax(s))
    bulk = int(np.argmin(s))
    for a, k, ad in ((ax[1], kes, "en keskin"), (ax[2], bulk, "en bulanık")):
        im = cv2.imread(str(VERI / liste[k][1]))[150:330, 220:460, ::-1]
        a.imshow(im)
        a.set_title(f"{ad}: kare {k}, {s[k]:.0f}")
        a.axis("off")
    fig.tight_layout()
    fig.savefig(CIKTI / "0025_keskinlik.png", dpi=110)
    plt.close(fig)

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
    rg = sonuc["COLMAP -> yer gerçeği"]
    rv = sonuc["VO -> yer gerçeği"]
    for a, (i0, i1, gor, ad) in zip(ax[:2], ((0, 1, "üstten", "x-y (m)"), (0, 2, "yandan", "x-z (m)"))):
        a.plot(rg["ref"][:, i0], rg["ref"][:, i1], "k-", lw=2, label="yer gerçeği")
        a.plot(rg["hiz"][:, i0], rg["hiz"][:, i1], "-", color="tab:blue", lw=1, label="COLMAP (Sim(3))")
        a.plot(rv["hiz"][:, i0], rv["hiz"][:, i1], "-", color="tab:orange", lw=1, label="VO (Sim(3))")
        a.set_title(f"Yörünge, {gor}: {ad}")
        a.axis("equal")
        a.legend(fontsize=8)
    ax[2].plot(rg["ortak"], rg["e"] * 100, color="tab:blue", label=f"COLMAP, ATE {rg['ate'] * 100:.2f} cm")
    ax[2].plot(rv["ortak"], rv["e"] * 100, color="tab:orange", label=f"VO, ATE {rv['ate'] * 100:.2f} cm")
    ax[2].set_xlabel("seçilen kare no")
    ax[2].set_ylabel("hizalama sonrası konum hatası (cm)")
    ax[2].legend(fontsize=8)
    ax[2].set_title("Kare başına hata")
    fig.tight_layout()
    fig.savefig(CIKTI / "0025_yorunge.png", dpi=110)
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
    ad_ = list(colmap_sure)
    ax[0].barh(ad_, [colmap_sure[k] for k in ad_], color="tab:blue")
    for k, v in enumerate(colmap_sure.values()):
        ax[0].text(v, k, f" {v:.1f} s", va="center")
    ax[0].set_xlabel("saniye")
    ax[0].set_title(f"COLMAP aşamaları ({n} kare, toplam {ct:.1f} s)")
    ax[0].set_xlim(0, max(colmap_sure.values()) * 1.25)
    alt = np.zeros(n - 1)
    for k, v in sure.items():
        ax[1].bar(np.arange(1, n), v[1:], bottom=alt, width=1.0, label=k)
        alt += v[1:]
    ax[1].axhline(1000 / 30, color="k", ls="--", lw=1, label="30 FPS bütçesi (33,3 ms)")
    ax[1].set_xlabel("seçilen kare no")
    ax[1].set_ylabel("ms")
    ax[1].set_title(f"Görsel odometri: kare başına ms (medyan {vo_ms[0]:.1f})")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(CIKTI / "0025_sureler.png", dpi=110)
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
    for b, ad, renk in ((b_iyi, "varsayılan", "tab:green"), (dict(b_kotu, idx=b_kotu["idx"] - 2 + sonra[0]), "kötü ilk değer", "tab:red"),
                        (b_ortu, "örtme 90-99", "tab:purple"), (b_ortu2, "örtme 90-124", "tab:brown")):
        ax[0].plot(b["idx"], np.full(len(b["idx"]), ad), "|", color=renk, ms=10)
    ax[0].axvspan(90, 99.5, color="0.85")
    ax[0].axvspan(99.5, 124.5, color="0.93")
    ax[0].set_xlabel("seçilen kare no")
    ax[0].set_title("Ana kesimde pozu olan kareler")
    ad2 = ["varsayılan", "kötü ilk\ndeğer", "örtme\n90-99", "örtme\n90-124", "sabit\nadım"]
    deg = [b_iyi["ate"], b_kotu["ate"], b_ortu["ate"], b_ortu2["ate"], b_sabit["ate"]]
    ax[1].bar(ad2, np.array(deg) * 100, color=["tab:green", "tab:red", "tab:purple", "tab:brown", "tab:gray"])
    for k, v in enumerate(deg):
        ax[1].text(k, v * 100, f"{v * 100:.2f}", ha="center", va="bottom")
    ax[1].set_ylabel("ATE RMSE (cm), yer gerçeğine göre")
    ax[1].set_title("Başarısızlık deneyleri")
    fig.tight_layout()
    fig.savefig(CIKTI / "0025_basarisizlik.png", dpi=110)
    plt.close(fig)
    print(f"\nşekiller: 0025_keskinlik.png, 0025_yorunge.png, 0025_sureler.png, 0025_basarisizlik.png")
    print(f"toplam çalışma süresi {time.perf_counter() - t_bas:.1f} s")


if __name__ == "__main__":
    if "--video" in sys.argv:          # kendi videon: kare çıkar, keskinlik ve seçim (çalıştırılmadı)
        yol = sys.argv[sys.argv.index("--video") + 1]
        t_s, kar = zip(*video_kareleri(yol))
        sk = np.array([laplace_varyansi(cv2.cvtColor(k, cv2.COLOR_BGR2GRAY)) for k in kar])
        eb, _, _, tt = pencere_sec(sk, min(N_PENCERE, len(sk)))
        hedef = ARA / "video_kareleri"
        hedef.mkdir(parents=True, exist_ok=True)
        for j, k in enumerate(eb[tt]):
            cv2.imwrite(str(hedef / f"{j:03d}_{t_s[k]:.6f}.png"), cv2.undistort(kar[k], K, DIST))
        print(f"{len(sk)} kare okundu, {int(tt.sum())} kare yazıldı: {hedef}")
    else:
        main()
