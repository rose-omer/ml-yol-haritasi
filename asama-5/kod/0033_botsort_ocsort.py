"""Ders 0033 — BoT-SORT ve OC-SORT.

Bölümler:
  1. Çekirdek denetimi: benzerlik dönüşümü en küçük kareler çözümü, RANSAC, seyrek akış ve ECC (bilinen dönüşümle)
  2. Kamera hareketi telafisi: yedi MOT17 dizisinde tahmin; GT ile doğrulama (kutu IoU'su, telafili ve telafisiz)
  3. Elle örnek A: telafinin Kalman durumuna ve kovaryansa uygulanması (M~, T~, P')
  4. Elle örnek B: IoU-ReID birleşimi (denklem 12-13)
  5. Örtülmede hata birikimi (Monte Carlo) ve yön gürültüsünün zaman farkıyla azalması
  6. Elle örnek C: ORU (tek boyutlu), Monte Carlo ile doğrulama
  7. Elle örnek D: OCM ve OCR
  8. Sentetik "dans": doğrusal olmayan hareket ve örtülme (DanceTrack yerine geçen oyuncak)
  9. MOT17: ByteTrack, BoT-SORT (ReID'siz), OC-SORT ve bileşen ablasyonu (statik ve hareketli kamera)
 10. Ek ablasyonlar: ECC, OC-SORT eşik taraması
Çalıştırma (GPU için zorunlu sarmalayıcı):
  asama-5/.venv-gpu/Scripts/python.exe araclar/gpu_calistir.py asama-5/.venv-gpu/Scripts/python.exe -X utf8 asama-5/kod/0033_botsort_ocsort.py > asama-5/kod/cikti/0033_cikti.txt
Tohum sabit. Veri: asama-5/veri/MOT17/train. Önceki derslerin işlevleri (Ders 0018, 0028, 0029, 0032) AST ile çekilir.
Tespit ve kamera matrisleri kod/_0033_gecici/ altına önbelleğe yazılır (silinirse yeniden hesaplanır).
"""
import ast
import math
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import chi2

sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
KOD = Path(__file__).resolve().parent
KOK = KOD.parent
VERI = KOK / "veri" / "MOT17" / "train"
CIKTI = KOD / "cikti"
GECICI = KOD / "_0033_gecici"
CIKTI.mkdir(exist_ok=True)
GECICI.mkdir(exist_ok=True)
AGIRLIK = KOK / "agirlik" / "ultralytics" / "yolo11n.pt"
np.set_printoptions(precision=4, suppress=True, linewidth=130)
T_BAS = time.time()
plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})


def baslik(s):
    print("\n=== " + s + " ===")


# --------------------------------------------------------------------------
# Önceki derslerden içe aktarma (AST): yalnız işlev, sınıf ve sabit tanımları
# --------------------------------------------------------------------------
def hedefler(n):
    if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
        return {n.name}
    if isinstance(n, ast.Assign):
        ts = n.targets
    elif isinstance(n, ast.AugAssign):
        ts = [n.target]
    else:
        return set()
    out = set()

    def gez(t):
        if isinstance(t, ast.Name):
            out.add(t.id)
        elif isinstance(t, (ast.Tuple, ast.List)):
            for e in t.elts:
                gez(e)
        elif isinstance(t, (ast.Subscript, ast.Attribute)):
            gez(t.value)
    for t in ts:
        gez(t)
    return out


NS = dict(np=np, math=math, cv2=cv2, time=time, KOD=KOD, VERI=VERI, MOT=VERI, deque=deque, chi2=chi2,
          linear_sum_assignment=linear_sum_assignment)


def cek(dosya, adlar):
    agac = ast.parse(Path(dosya).read_text(encoding="utf-8"))
    secim = [n for n in agac.body if hedefler(n) & set(adlar)]
    exec(compile(ast.Module(secim, []), str(dosya), "exec"), NS)
    eksik = [a for a in adlar if a not in NS]
    assert not eksik, eksik


cek(KOD / "0018_macar_atama.py", ["macar_n3"])
cek(KOD / "0028_kalman_filtresi.py", ["tahmin", "guncelle", "kutu_to_z", "x_to_kutu"])
cek(KOD / "0029_sort_takip_metrikleri.py",
    ["EPS", "F7", "H7", "R7", "Q7", "P7", "iou_matris", "iliskilendir", "Iz", "Sort", "seq_uzunluk", "kare_listesi",
     "oku_gt", "DISTRAKTOR", "hazirla", "clear", "clear_son", "kimlik", "kimlik_son", "ALFA", "hota", "hota_son",
     "degerlendir", "birlestir", "satir"])
cek(KOD / "0032_deepsort_bytetrack.py",
    ["WP", "WV", "F8", "H8", "KAPI", "z_ds", "kutu_ds", "Q_ds", "R_ds", "P0_ds", "mahalanobis_kare", "kosinus_uzaklik",
     "IzDS", "BIG", "ata", "ByteTrack"])
macar_n3, tahmin, guncelle = NS["macar_n3"], NS["tahmin"], NS["guncelle"]
kutu_to_z, x_to_kutu = NS["kutu_to_z"], NS["x_to_kutu"]
F7, H7, R7, Q7, P7 = NS["F7"], NS["H7"], NS["R7"], NS["Q7"], NS["P7"]
iou_matris, iliskilendir = NS["iou_matris"], NS["iliskilendir"]
oku_gt, degerlendir, birlestir = NS["oku_gt"], NS["degerlendir"], NS["birlestir"]
seq_uzunluk = NS["seq_uzunluk"]
ByteTrack = NS["ByteTrack"]


# --------------------------------------------------------------------------
# Kamera hareketi telafisi (BoT-SORT §3.2): k-1 -> k afin dönüşümü
# --------------------------------------------------------------------------
I23 = np.array([[1.0, 0, 0], [0, 1.0, 0]])


def gri_kucuk(im, olcek):
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    if olcek > 1:
        g = cv2.resize(g, (g.shape[1] // olcek, g.shape[0] // olcek), interpolation=cv2.INTER_AREA)
    return g


def kamera_seyrek(g0, g1, kutu0, olcek):
    """Seyrek optik akış + RANSAC benzerlik dönüşümü. g0, g1: küçültülmüş gri kareler; kutu0: önceki karedeki
    tespit kutuları (tam çözünürlük, arka plan dışı sayılıp maskelenir). Dönüş: 2x3, tam çözünürlük pikseli."""
    maske = np.full(g0.shape, 255, np.uint8)
    for x1, y1, x2, y2 in np.asarray(kutu0).reshape(-1, 4) / olcek:
        maske[max(int(y1), 0):int(y2) + 1, max(int(x1), 0):int(x2) + 1] = 0
    kenar = max(2, int(0.02 * min(g0.shape)))
    maske[:kenar] = 0; maske[-kenar:] = 0; maske[:, :kenar] = 0; maske[:, -kenar:] = 0
    p0 = cv2.goodFeaturesToTrack(g0, maxCorners=1000, qualityLevel=0.01, minDistance=1, blockSize=3, mask=maske)
    if p0 is None or len(p0) < 10:
        return I23.copy()
    p1, st, _ = cv2.calcOpticalFlowPyrLK(g0, g1, p0, None)
    ok = st.ravel() == 1
    if ok.sum() < 10:
        return I23.copy()
    A, _ = cv2.estimateAffinePartial2D(p0[ok], p1[ok], method=cv2.RANSAC, ransacReprojThreshold=3.0)
    if A is None:
        return I23.copy()
    A = A.astype(float); A[:, 2] *= olcek
    return A


def kamera_ecc(g0, g1, olcek):
    """ECC (enhanced correlation coefficient) ile Öklid (dönme + öteleme) dönüşümü; g0 şablon, g1 girdi:
    W, g0 koordinatını g1 koordinatına götürür (k-1 -> k)."""
    W = np.eye(2, 3, dtype=np.float32)
    try:
        _, W = cv2.findTransformECC(g0, g1, W, cv2.MOTION_EUCLIDEAN,
                                    (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-6), None, 5)
    except cv2.error:
        return I23.copy()
    W = W.astype(float); W[:, 2] *= olcek
    return W


def en_kucuk_kareler_benzerlik(P0, P1):
    """x' = a x - b y + tx ; y' = b x + a y + ty : (a, b, tx, ty) dogrusal en küçük kareler. Dönüş 2x3."""
    n = len(P0)
    M = np.zeros((2 * n, 4)); r = np.zeros(2 * n)
    M[0::2] = np.c_[P0[:, 0], -P0[:, 1], np.ones(n), np.zeros(n)]
    M[1::2] = np.c_[P0[:, 1], P0[:, 0], np.zeros(n), np.ones(n)]
    r[0::2], r[1::2] = P1[:, 0], P1[:, 1]
    a, b, tx, ty = np.linalg.lstsq(M, r, rcond=None)[0]
    return np.array([[a, -b, tx], [b, a, ty]])


# --------------------------------------------------------------------------
# BoT-SORT: Kalman durumu (xc, yc, w, h, vx, vy, vw, vh), denklem (1)-(4); CMC denklem (5)-(9)
# --------------------------------------------------------------------------
SP, SV, SM = 0.05, 0.00625, 0.05
F8W = np.eye(8); F8W[:4, 4:] = np.eye(4)
H8W = np.eye(4, 8)


def xyxy_xywh(k):
    w, h = k[2] - k[0], k[3] - k[1]
    return np.array([k[0] + w / 2, k[1] + h / 2, w, h])


def xywh_xyxy(x):
    return np.array([x[0] - x[2] / 2, x[1] - x[3] / 2, x[0] + x[2] / 2, x[1] + x[3] / 2])


def Q_bot(w, h):
    return np.diag(np.array([SP * w, SP * h, SP * w, SP * h, SV * w, SV * h, SV * w, SV * h]) ** 2)


def R_bot(w, h):
    return np.diag(np.array([SM * w, SM * h, SM * w, SM * h]) ** 2)


def P0_bot(w, h):
    return np.diag(np.array([2 * SP * w, 2 * SP * h, 2 * SP * w, 2 * SP * h,
                             10 * SV * w, 10 * SV * h, 10 * SV * w, 10 * SV * h]) ** 2)


def kamera_uygula(x, P, A):
    """Denklem (6)-(8): x' = M~ x + T~ ; P' = M~ P M~^T ; M~ = blokköşegen(M, M, M, M), T~ = (a13, a23, 0, ..., 0)."""
    M = A[:, :2]
    Mt = np.kron(np.eye(4), M)
    Tt = np.r_[A[:, 2], np.zeros(6)]
    return Mt @ x + Tt, Mt @ P @ Mt.T


class IzBot:
    def __init__(self, kutu, kimlik):
        z = xyxy_xywh(kutu)
        self.x = np.r_[z, np.zeros(4)]
        self.P = P0_bot(z[2], z[3])
        self.id = kimlik
        self.a = 0                       # son güncellemeden beri kare
        self.hits = 1
        self.onayli = False

    def tahmin_et(self):
        if self.a > 0:                   # kayıpta şekil bozulmasın: genişlik ve yükseklik hızı sıfırlanır
            self.x[6:] = 0
        self.x, self.P = tahmin(self.x, self.P, F8W, Q_bot(self.x[2], self.x[3]))
        self.x[2:4] = np.maximum(self.x[2:4], 1.0)
        self.a += 1

    def kamera(self, A):
        self.x, self.P = kamera_uygula(self.x, self.P, A)

    def guncelle(self, kutu):
        self.x, self.P = guncelle(self.x, self.P, xyxy_xywh(kutu), H8W, R_bot(self.x[2], self.x[3]))[:2]
        self.a = 0
        self.hits += 1

    def kutu(self):
        return xywh_xyxy(self.x)


class BoTSort:
    """ByteTrack iskeleti (iki aşamalı eşleme) + (x, y, w, h) Kalman durumu + isteğe bağlı kamera hareketi telafisi.
    ReID kullanılmaz (Ultralytics varsayılanı gibi); IoU-ReID birleşimi ayrıca gösterilir (birlesik_maliyet)."""

    def __init__(self, cmc=True, yuksek=0.6, dusuk=0.1, iou1=0.2, iou2=0.2, A_max=30, n_init=2):
        self.cmc, self.yuksek, self.dusuk = cmc, yuksek, dusuk
        self.iou1, self.iou2, self.A_max, self.n_init = iou1, iou2, A_max, n_init
        self.izler, self.sayac = [], 0

    def adim(self, kutu, skor, A):
        kutu = np.asarray(kutu, float).reshape(-1, 4); skor = np.asarray(skor, float)
        for iz in self.izler:
            iz.tahmin_et()
            if self.cmc:
                iz.kamera(A)
        yuk = np.where(skor >= self.yuksek)[0]
        dus = np.where((skor >= self.dusuk) & (skor < self.yuksek))[0]
        onayli = [i for i, iz in enumerate(self.izler) if iz.onayli]
        gecici = [i for i, iz in enumerate(self.izler) if not iz.onayli]
        esles = []
        bos_iz, bos_y = list(onayli), list(yuk)
        if len(onayli) and len(yuk):                                       # 1. aşama
            tah = np.array([self.izler[i].kutu() for i in onayli])
            cift, _, _ = iliskilendir(tah, kutu[yuk], self.iou1)
            esles += [(onayli[i], yuk[j]) for i, j in cift]
            ki = {onayli[i] for i, _ in cift}; kj = {yuk[j] for _, j in cift}
            bos_iz = [i for i in onayli if i not in ki]; bos_y = [j for j in yuk if j not in kj]
        if len(gecici) and len(bos_y):                                     # onaysız izler x kalan yüksek
            tah = np.array([self.izler[i].kutu() for i in gecici])
            cift, _, _ = iliskilendir(tah, kutu[bos_y], self.iou1)
            esles += [(gecici[i], bos_y[j]) for i, j in cift]
            kj = {bos_y[j] for _, j in cift}
            bos_y = [j for j in bos_y if j not in kj]
        if len(bos_iz) and len(dus):                                       # 2. aşama
            tah = np.array([self.izler[i].kutu() for i in bos_iz])
            cift, _, _ = iliskilendir(tah, kutu[dus], self.iou2)
            esles += [(bos_iz[i], dus[j]) for i, j in cift]
        eslenen = set()
        for i, j in esles:
            iz = self.izler[i]
            iz.guncelle(kutu[j])
            if not iz.onayli and iz.hits >= self.n_init:
                iz.onayli = True
            eslenen.add(i)
        self.izler = [iz for k, iz in enumerate(self.izler) if (k in eslenen) or (iz.onayli and iz.a <= self.A_max)]
        for j in bos_y:
            self.sayac += 1
            self.izler.append(IzBot(kutu[j], self.sayac))
        return np.array([[*iz.kutu(), iz.id] for iz in self.izler if iz.onayli and iz.a == 0]).reshape(-1, 5)


def birlesik_maliyet(d_iou, d_cos, th_emb=0.25, th_iou=0.5):
    """BoT-SORT denklem (12)-(13): d^_cos = 0,5 d_cos (d_cos < th_emb ve d_iou < th_iou), değilse 1; C = min(d_iou, d^_cos)."""
    d_sapka = np.where((d_cos < th_emb) & (d_iou < th_iou), 0.5 * d_cos, 1.0)
    return np.minimum(d_iou, d_sapka)


# --------------------------------------------------------------------------
# OC-SORT: SORT Kalman durumu (u, v, s, r, du, dv, ds); ORU, OCM, OCR (makale §4)
# --------------------------------------------------------------------------
def aci_fark(a, b):
    """İki yönün (radyan) en küçük mutlak farkı, [0, pi]."""
    return np.abs((a - b + np.pi) % (2 * np.pi) - np.pi)


def merkez(k):
    k = np.asarray(k, float)
    return np.array([(k[..., 0] + k[..., 2]) / 2, (k[..., 1] + k[..., 3]) / 2])


def tahmin_sort(x, P):
    x = x.copy()
    if x[6] + x[2] <= 0:                  # alan negatife gitmesin (Ders 0028, Hata 4)
        x[6] = 0.0
    return tahmin(x, P, F7, Q7)


class IzOC:
    def __init__(self, kutu, kimlik, t):
        self.x = np.r_[kutu_to_z(kutu), 0.0, 0.0, 0.0]
        self.P = P7.copy()
        self.id = kimlik
        self.gecen = 0                       # son güncellemeden beri kare
        self.isabet = 1
        self.son_t = t                       # son gözlemin kare numarası
        self.son_kutu = np.asarray(kutu, float).copy()
        self.x_son, self.P_son = self.x.copy(), self.P.copy()     # son gözlemdeki sonsal durum (ORU geri sarma noktası)
        self.gozlem = {t: np.asarray(kutu, float).copy()}

    def tahmin_et(self):
        self.x, self.P = tahmin_sort(self.x, self.P)
        self.gecen += 1
        return x_to_kutu(self.x)

    def yon(self, delta_t):
        """Son gözlemden delta_t kare önceki gözlem (yoksa daha yakın olan) ve yön teta_iz; yoksa (None, None)."""
        for k in range(delta_t, 0, -1):
            if self.son_t - k in self.gozlem:
                onceki = self.gozlem[self.son_t - k]
                d = merkez(self.son_kutu) - merkez(onceki)
                return onceki, math.atan2(d[1], d[0])
        return None, None

    def guncelle(self, kutu, t, oru=True):
        kutu = np.asarray(kutu, float)
        if oru and self.gecen > 1:           # ORU: son gözleme dön, sanal yörünge boyunca yeniden güncelle
            z1, z2 = kutu_to_z(self.son_kutu), kutu_to_z(kutu)
            n = t - self.son_t
            x, P = self.x_son.copy(), self.P_son.copy()
            for k in range(1, n):
                x, P = tahmin_sort(x, P)
                x, P = guncelle(x, P, z1 + (z2 - z1) * k / n, H7, R7)[:2]
            self.x, self.P = tahmin_sort(x, P)
        self.x, self.P = guncelle(self.x, self.P, kutu_to_z(kutu), H7, R7)[:2]
        self.gecen = 0
        self.isabet += 1
        self.son_t, self.son_kutu = t, kutu.copy()
        self.x_son, self.P_son = self.x.copy(), self.P.copy()
        self.gozlem[t] = kutu.copy()
        for eski in [k for k in self.gozlem if k < t - 12]:
            del self.gozlem[eski]


class OCSort:
    """Makale §4, Algoritma 1. oru/ocm/ocr bayrakları kapalıyken SORT'tur (aynı yaşam döngüsüyle).
    lam: denklem (8) ağırlığı; delta_t: OCM yönü için gözlemler arası kare; tau: tespit eşiği; min_hits: çıktı için toplam isabet."""

    def __init__(self, oru=True, ocm=True, ocr=True, tau=0.5, iou_esik=0.3, lam=0.2, delta_t=3, max_age=30, min_hits=3,
                 ocm_min_piksel=0.0):
        self.oru, self.ocm, self.ocr, self.tau, self.iou_esik = oru, ocm, ocr, tau, iou_esik
        self.lam, self.delta_t, self.max_age, self.min_hits = lam, delta_t, max_age, min_hits
        self.ocm_min = ocm_min_piksel
        self.izler, self.sayac, self.t = [], 0, 0

    def maliyet(self, tah, kutu):
        """Denklem (8): C = -IoU + lambda * C_v, C_v: iz yönü ile niyet yönü arasındaki açı farkı (radyan)."""
        C = -iou_matris(tah, kutu)
        if self.ocm and len(self.izler) and len(kutu):
            cm = merkez(kutu).T                                          # (m, 2)
            for i, iz in enumerate(self.izler):
                onceki, teta_iz = iz.yon(self.delta_t)
                if onceki is None:
                    continue
                if np.hypot(*(merkez(iz.son_kutu) - merkez(onceki))) < self.ocm_min:
                    continue
                d = cm - merkez(onceki)
                teta_niyet = np.arctan2(d[:, 1], d[:, 0])
                C[i] += self.lam * aci_fark(teta_iz, teta_niyet)
        return C

    def adim(self, kutu, skor, A=None):
        self.t += 1
        kutu = np.asarray(kutu, float).reshape(-1, 4); skor = np.asarray(skor, float)
        kutu = kutu[skor >= self.tau]
        tah = np.array([iz.tahmin_et() for iz in self.izler]).reshape(-1, 4)
        gecerli = np.isfinite(tah).all(1)
        self.izler = [iz for iz, g in zip(self.izler, gecerli) if g]; tah = tah[gecerli]
        n, m = len(self.izler), len(kutu)
        eslesen, bos_i, bos_j = [], list(range(n)), list(range(m))
        if n and m:
            C = self.maliyet(tah, kutu)
            es = macar_n3(C + 1.0)[0]
            iou = iou_matris(tah, kutu)
            eslesen = [(i, int(es[i])) for i in range(n) if es[i] >= 0 and iou[i, es[i]] >= self.iou_esik]
            ki = {i for i, _ in eslesen}; kj = {j for _, j in eslesen}
            bos_i = [i for i in range(n) if i not in ki]; bos_j = [j for j in range(m) if j not in kj]
        if self.ocr and len(bos_i) and len(bos_j):               # OCR: son gözlem kutusu x kalan tespitler
            son = np.array([self.izler[i].son_kutu for i in bos_i])
            cift, _, _ = iliskilendir(son, kutu[bos_j], self.iou_esik)
            yeni = [(bos_i[a], bos_j[b]) for a, b in cift]
            eslesen += yeni
            ki = {i for i, _ in yeni}; kj = {j for _, j in yeni}
            bos_i = [i for i in bos_i if i not in ki]; bos_j = [j for j in bos_j if j not in kj]
        for i, j in eslesen:
            self.izler[i].guncelle(kutu[j], self.t, self.oru)
        for j in bos_j:
            self.sayac += 1
            self.izler.append(IzOC(kutu[j], self.sayac, self.t))
        cikis = [[*x_to_kutu(iz.x), iz.id] for iz in self.izler if iz.gecen == 0 and iz.isabet >= self.min_hits]
        self.izler = [iz for iz in self.izler if iz.gecen <= self.max_age]
        return np.array(cikis).reshape(-1, 5)


class ByteSarmal:
    """Ders 0032 ByteTrack; öznitelik yerine boş dizi verilir (ByteTrack görünüm kullanmaz)."""

    def __init__(self):
        self.b = ByteTrack()

    def adim(self, kutu, skor, A=None):
        return self.b.adim(kutu, skor, np.zeros((len(skor), 1)))


# ==========================================================================
# Tespit + kamera matrisleri (önbellekli)
# ==========================================================================
STATIK = ["MOT17-02-FRCNN", "MOT17-04-FRCNN", "MOT17-09-FRCNN"]
HAREKETLI = ["MOT17-05-FRCNN", "MOT17-10-FRCNN", "MOT17-11-FRCNN", "MOT17-13-FRCNN"]
SEQ = STATIK + HAREKETLI
DET, CMC, ECC = {}, {}, {}
sure = dict(yolo=0.0, seyrek=0.0, ecc=0.0, kare=0, kare_ecc=0)
onbellek = GECICI / "tespit_cmc.npz"


def nesne_dizisi(liste):
    a = np.empty(len(liste), dtype=object)
    for i, v in enumerate(liste):
        a[i] = v
    return a


def oku(yol):
    return cv2.imread(str(yol))


def tespit_ve_kamera_hesapla():
    import torch
    from ultralytics import YOLO
    cihaz = 0 if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.benchmark = False
    yolo = YOLO(str(AGIRLIK))
    havuz = ThreadPoolExecutor(4)
    out = {}
    for s in SEQ:
        T = seq_uzunluk(s)
        genislik = oku(VERI / s / "img1" / "000001.jpg").shape[1]
        olcek = 2 if genislik >= 1280 else 1
        olcek_ecc = 4 if genislik >= 1280 else 1
        hareketli = s in HAREKETLI
        kutular, skorlar = [], []
        A_s, A_e = [I23.copy()], [I23.copy()]
        g_onceki = e_onceki = None
        for b0 in range(1, T + 1, 16):
            ims = list(havuz.map(oku, [VERI / s / "img1" / f"{t:06d}.jpg" for t in range(b0, min(b0 + 16, T + 1))]))
            t0 = time.time()
            res = yolo.predict(ims, imgsz=1280, conf=0.1, classes=[0], verbose=False, device=cihaz)
            if cihaz != "cpu":
                torch.cuda.synchronize()
            sure["yolo"] += time.time() - t0
            for im, r in zip(ims, res):
                bx = r.boxes.xyxy.cpu().numpy().astype(float); cf = r.boxes.conf.cpu().numpy().astype(float)
                t0 = time.perf_counter()
                g = gri_kucuk(im, olcek)
                if g_onceki is not None:
                    A_s.append(kamera_seyrek(g_onceki, g, kutular[-1][cf_onceki >= 0.3] if len(kutular[-1]) else kutular[-1], olcek))
                sure["seyrek"] += time.perf_counter() - t0
                if hareketli:
                    t0 = time.perf_counter()
                    e = gri_kucuk(im, olcek_ecc)
                    if e_onceki is not None:
                        A_e.append(kamera_ecc(e_onceki, e, olcek_ecc))
                    sure["ecc"] += time.perf_counter() - t0
                    sure["kare_ecc"] += 1
                    e_onceki = e
                g_onceki = g; cf_onceki = cf
                kutular.append(bx); skorlar.append(cf)
                sure["kare"] += 1
        out[s + "_kutu"] = nesne_dizisi(kutular)
        out[s + "_skor"] = nesne_dizisi(skorlar)
        out[s + "_A"] = np.array(A_s)
        out[s + "_E"] = np.array(A_e)
    out["sure"] = np.array([sure["yolo"], sure["seyrek"], sure["ecc"], sure["kare"], sure["kare_ecc"]])
    np.savez(onbellek, **out)
    return out


def tespit_yukle():
    if onbellek.exists():
        veri = np.load(onbellek, allow_pickle=True)
        print("(tespit ve kamera matrisleri önbellekten okundu: kod/_0033_gecici/tespit_cmc.npz)")
    else:
        veri = tespit_ve_kamera_hesapla()
    y, sy, ec, k, ke = [float(v) for v in veri["sure"]]
    sure.update(yolo=y, seyrek=sy, ecc=ec, kare=int(k), kare_ecc=int(ke))
    for s in SEQ:
        DET[s] = [(b, c) for b, c in zip(veri[s + "_kutu"], veri[s + "_skor"])]
        CMC[s] = np.asarray(veri[s + "_A"], float)
        ECC[s] = np.asarray(veri[s + "_E"], float)


# ==========================================================================
# 1. Çekirdek denetimi
# ==========================================================================
baslik("1. Çekirdek denetimi")
rg = np.random.default_rng(0)
A_gercek = np.array([[1.012, -0.021, 14.0], [0.021, 1.012, -6.5]])
P0_ = rg.uniform(0, 600, (400, 2))
P1_ = P0_ @ A_gercek[:, :2].T + A_gercek[:, 2] + rg.normal(0, 0.3, (400, 2))
A_ek = en_kucuk_kareler_benzerlik(P0_, P1_)
print("benzerlik dönüşümü, en küçük kareler (400 nokta, gürültü 0,3 piksel): gerçek =", A_gercek.ravel(), "\n  bulunan =", A_ek.ravel(),
      " ; en büyük fark = %.4f" % np.abs(A_ek - A_gercek).max())
P1_k = P1_.copy(); P1_k[:120] = rg.uniform(0, 600, (120, 2))          # %30 aykırı değer (hareketli nesneler)
A_tek = en_kucuk_kareler_benzerlik(P0_, P1_k)
A_ran, ic = cv2.estimateAffinePartial2D(P0_.astype(np.float32), P1_k.astype(np.float32), method=cv2.RANSAC, ransacReprojThreshold=3.0)
print("%%30 aykırı değerde: tek seferlik en küçük kareler hatası = %.4f ; RANSAC (cv2.estimateAffinePartial2D) hatası = %.4f ; RANSAC iç nokta = %d / 400" % (
    np.abs(A_tek - A_gercek).max(), np.abs(A_ran - A_gercek).max(), int(ic.sum())))
# bir gerçek kare üzerinde bilinen dönüşüm: seyrek akış ve ECC
im0 = cv2.imread(str(VERI / "MOT17-13-FRCNN" / "img1" / "000100.jpg"))
H_, W_ = im0.shape[:2]
th_b = 0.012
A_b = np.array([[math.cos(th_b), -math.sin(th_b), 9.0], [math.sin(th_b), math.cos(th_b), -5.0]])      # Öklid: dönme + öteleme
im1 = cv2.warpAffine(im0, A_b, (W_, H_), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
A_s_ = kamera_seyrek(gri_kucuk(im0, 2), gri_kucuk(im1, 2), np.zeros((0, 4)), 2)
A_e_ = kamera_ecc(gri_kucuk(im0, 4), gri_kucuk(im1, 4), 4)
print("MOT17-13 kare 100, cv2.warpAffine ile bilinen dönüşüm (dönme %.3f rad, tx=%.1f, ty=%.1f):" % (th_b, A_b[0, 2], A_b[1, 2]))
print("  seyrek akış + RANSAC: %s ; en büyük fark %.3f" % (A_s_.ravel().round(3), np.abs(A_s_ - A_b).max()))
print("  ECC (1/4 çözünürlük) : %s ; en büyük fark %.3f" % (A_e_.ravel().round(3), np.abs(A_e_ - A_b).max()))

# ==========================================================================
baslik("2. Tespit ve kamera hareketi telafisi (yedi MOT17 dizisi)")
tespit_yukle()
print("YOLO11n (imgsz 1280, conf 0,1, yalnız yaya): %d kare, %.1f sn (%.1f kare/sn)" % (sure["kare"], sure["yolo"], sure["kare"] / max(sure["yolo"], 1e-9)))
print("kamera hareketi, seyrek akış + RANSAC (küçültülmüş gri kare): %.2f ms/kare ; ECC (1/4 çözünürlük, yalnız hareketli diziler): %.2f ms/kare" % (
    1000 * sure["seyrek"] / sure["kare"], 1000 * sure["ecc"] / max(sure["kare_ecc"], 1)))
GT = {s: oku_gt(s) for s in SEQ}


def kutu_warp(k, A):
    """Denklem (6)-(7) ile: merkez afin, (w, h) M ile."""
    k = np.asarray(k, float).reshape(-1, 4)
    w, h = k[:, 2] - k[:, 0], k[:, 3] - k[:, 1]
    M = A[:, :2]
    c = np.c_[k[:, 0] + w / 2, k[:, 1] + h / 2] @ M.T + A[:, 2]
    wh = np.c_[w, h] @ M.T
    return np.c_[c[:, 0] - wh[:, 0] / 2, c[:, 1] - wh[:, 1] / 2, c[:, 0] + wh[:, 0] / 2, c[:, 1] + wh[:, 1] / 2]


def gt_ardisik_iou(s, kamera):
    """Ardışık iki karedeki aynı GT yayasının IoU ortalaması: önceki kutu telafisiz ve telafili."""
    a, b, n = [], [], 0
    for t in range(1, len(GT[s])):
        id0, k0, c0, f0 = GT[s][t - 1]; id1, k1, c1, f1 = GT[s][t]
        m0 = (c0 == 1) & (f0 != 0); m1 = (c1 == 1) & (f1 != 0)
        ortak, i0, i1 = np.intersect1d(id0[m0], id1[m1], return_indices=True)
        if len(ortak) == 0:
            continue
        K0 = k0[m0][i0]; K1 = k1[m1][i1]
        w = kutu_warp(K0, kamera[t])
        for p in range(len(ortak)):
            a.append(iou_matris(K0[p:p + 1], K1[p:p + 1])[0, 0]); b.append(iou_matris(w[p:p + 1], K1[p:p + 1])[0, 0])
    return np.mean(a), np.mean(b), len(a)


print("dizi        kare  |t| ort. (px/kare)  |t| en büyük  dönme ort. (derece)  ölçek ort.  GT IoU(k-1,k): telafisiz -> seyrek -> ECC")
for s in SEQ:
    A = CMC[s]
    tt = np.hypot(A[:, 0, 2], A[:, 1, 2])
    dn = np.degrees(np.arctan2(A[:, 1, 0], A[:, 0, 0]))
    ol = np.hypot(A[:, 0, 0], A[:, 1, 0])
    i0, i1, n = gt_ardisik_iou(s, A)
    ek = ""
    if s in HAREKETLI:
        _, i2, _ = gt_ardisik_iou(s, ECC[s]); ek = " -> %.4f" % i2
    print("%-8s %6d  %12.3f  %14.2f  %17.3f  %14.4f  %.4f -> %.4f%s (n=%d)" % (
        s[:8], len(A), tt.mean(), tt.max(), np.abs(dn).mean(), ol.mean(), i0, i1, ek, n))

# ==========================================================================
baslik("2b. Tespit gürültüsü: aynı yayanın ardışık karelerdeki kutu merkezi kalıntısı (YOLO11n - GT, skor >= 0,5, IoU >= 0,5)")
print("kalıntı r_t = tespit merkezi - GT merkezi; kareler arası gürültü sigma = std(r_t - r_(t-1)) / sqrt(2) (sabit sapma çıkar)")
print("dizi        çift     sigma_x (px)   sigma_y (px)   genişlik medyan   sigma_x/genişlik   yön std, v = 2 px/kare, Dt = 3 (rad; sqrt(2) sigma_x / (v Dt))")
JITTER = {}
for s in SEQ:
    fark, wl, onceki = [], [], {}
    for t, (bx, cf) in enumerate(DET[s]):
        ids, gk, gc, gf = GT[s][t]
        m = (gc == 1) & (gf != 0)
        ids, gk = ids[m], gk[m]
        k = bx[cf >= 0.5]
        simdi = {}
        if len(k) and len(gk):
            iou = iou_matris(gk, k)
            r, c = linear_sum_assignment(-iou)
            for i, j in zip(r, c):
                if iou[i, j] >= 0.5:
                    kal = merkez(k[j]) - merkez(gk[i])
                    simdi[int(ids[i])] = kal
                    if int(ids[i]) in onceki:
                        fark.append(kal - onceki[int(ids[i])]); wl.append(gk[i][2] - gk[i][0])
        onceki = simdi
    fark = np.array(fark)
    sx, sy = fark[:, 0].std() / math.sqrt(2), fark[:, 1].std() / math.sqrt(2)
    JITTER[s] = sx
    print("%-8s %8d %14.2f %14.2f %17.1f %18.3f %24.2f" % (s[:8], len(fark), sx, sy, np.median(wl), sx / np.median(wl), math.sqrt(2) * sx / 6))

# ==========================================================================
baslik("3. Elle örnek A: telafinin Kalman durumuna uygulanması")
x_ = np.array([302.0, 201.0, 40.0, 100.0, 2.0, 1.0, 0.0, 0.0])        # F x sonrası tahmin (k|k-1)
P_ = np.diag([100.0, 25.0, 4.0, 9.0, 1.0, 0.25, 0.01, 0.01])
A_el = np.array([[1.0, -0.02, 30.0], [0.02, 1.0, -12.0]])
Mt_ = np.kron(np.eye(4), A_el[:, :2])
x2_, P2_ = kamera_uygula(x_, P_, A_el)
print("tahmin x(k|k-1) =", x_)
print("A = [M | T], M = [[1, -0,02], [0,02, 1]], T = (30, -12)")
print("x' = M~ x + T~ =", x2_)
print("  xc' = 1*302 - 0,02*201 + 30 = %.2f ; yc' = 0,02*302 + 201 - 12 = %.2f ; w' = 40 - 0,02*100 = %.2f ; h' = 0,02*40 + 100 = %.2f ; vx' = 2 - 0,02*1 = %.2f ; vy' = 0,02*2 + 1 = %.2f" % (
    302 - 0.02 * 201 + 30, 0.02 * 302 + 201 - 12, 40 - 2.0, 0.8 + 100, 2 - 0.02, 0.04 + 1))
print("P' = M~ P M~^T, konum bloğu (xc, yc):\n", P2_[:2, :2])
print("P' ile P: köşegen farkı en büyük = %.4f ; P' simetrik mi: %s" % (np.abs(np.diag(P2_) - np.diag(P_)).max(), np.allclose(P2_, P2_.T)))
det_ = np.array([[309.0, 144.0, 349.0, 246.0]])   # gerçek tespit: merkez (329, 195), 40 x 102
tah_eski = xywh_xyxy(x_)[None]; tah_yeni = xywh_xyxy(x2_)[None]
print("tespit = %s ; telafisiz tahmin kutusu = %s ; telafili = %s" % (det_[0], tah_eski[0], tah_yeni[0].round(2)))
print("IoU(telafisiz, tespit) = %.4f ; IoU(telafili, tespit) = %.4f" % (iou_matris(tah_eski, det_)[0, 0], iou_matris(tah_yeni, det_)[0, 0]))
ornek = rg.multivariate_normal(x_, P_ + 1e-9 * np.eye(8), 400000)
Pm = np.cov((ornek @ Mt_.T + np.r_[A_el[:, 2], np.zeros(6)]).T)
print("Monte Carlo (400000 örnek): örnek kovaryansı ile M~ P M~^T farkı (en büyük) = %.4f ; ortalama farkı = %.4f" % (
    np.abs(Pm - P2_).max(), np.abs((ornek @ Mt_.T + np.r_[A_el[:, 2], np.zeros(6)]).mean(0) - x2_).max()))
# kamera hızlı bir sahnede (36 px öteleme): telafisiz iz IoU eşiğinin altına düşer
print("kaydırma ile IoU: tek kare içinde kamera t kadar kayarsa, 40 x 100 kutu için telafisiz IoU:")
for t_ in (2, 5, 10, 20, 30):
    kk = np.array([[0.0, 0.0, 40.0, 100.0]]); kd = kk + np.array([[t_, 0, t_, 0]])
    print("  kayma %2d px: IoU = %.4f %s" % (t_, iou_matris(kk, kd)[0, 0], "(< 0,2 eşiği: eşleşme reddedilir)" if iou_matris(kk, kd)[0, 0] < 0.2 else ""))

# ==========================================================================
baslik("4. Elle örnek B: IoU-ReID birleşimi (denklem 12-13)")
d_iou = np.array([[0.30, 0.45, 0.90], [0.40, 0.35, 0.95]])
d_cos = np.array([[0.10, 0.60, 0.05], [0.50, 0.20, 0.08]])
print("d_iou =\n", d_iou, "\nd_cos =\n", d_cos)
D_s = birlesik_maliyet(d_iou, d_cos)
print("th_emb = 0,25, th_iou = 0,5: d^_cos = 0,5 d_cos koşul sağlanırsa, yoksa 1 ; C = min(d_iou, d^_cos) =\n", D_s)
topla = 0.98 * d_cos + 0.02 * d_iou
print("karşılaştırma, ağırlıklı toplam C = 0,98 d_cos + 0,02 d_iou (lambda = 0,98) =\n", topla)
for ad, C_ in (("birleşim (min)", D_s), ("ağırlıklı toplam", topla)):
    es = linear_sum_assignment(C_)
    print("%-18s Macar: iz -> tespit =" % ad, [(int(i), int(j)) for i, j in zip(*es)], "; toplam maliyet = %.4f" % C_[es].sum())
print("IoU tek başına (1 - IoU = d_iou): Macar =", [(int(i), int(j)) for i, j in zip(*linear_sum_assignment(d_iou))])

# ==========================================================================
baslik("5. Örtülmede hata birikimi ve yönün zaman farkına bağımlılığı")
sig, v_hiz, N_mc = 1.0, 3.0, 40000
print("sabit hızlı nesne (3 px/kare), her gözlem N(0, 1) gürültülü; hız = son iki gözlemin farkı, T kare gözlemsiz tahmin:")
print("  T   std(hata) Monte Carlo   sqrt((1+T)^2 + T^2) sigma   makale: sqrt(2) T sigma")
for T in (1, 5, 10, 20, 30):
    u0 = rg.normal(0, sig, N_mc); u1 = v_hiz + rg.normal(0, sig, N_mc)
    tah_ = u1 + T * (u1 - u0)
    gercek = v_hiz + T * v_hiz
    print("%3d   %18.3f   %24.3f   %20.3f" % (T, (tah_ - gercek).std(), math.sqrt((1 + T) ** 2 + T ** 2) * sig, math.sqrt(2) * T * sig))
# gerçek Kalman (Ders 0029 durumu): 20 gözlem, sonra T kare ölçümsüz tahmin
print("SORT Kalman filtresi (Ders 0029 durumu), 20 gözlemden sonra T kare gözlemsiz: konum hatası std (piksel), kutu genişliği 50")
hata = {T: [] for T in (1, 5, 10, 20, 30)}
sapma = {T: [] for T in (1, 5, 10, 20, 30)}
for _ in range(2000):
    x = np.r_[kutu_to_z(np.array([0.0, 0, 50, 100])), 0, 0, 0]; P = P7.copy()
    for k in range(1, 21):
        x, P = tahmin_sort(x, P)
        gz = np.array([k * v_hiz + 25 + rg.normal(0, sig), 50 + rg.normal(0, sig), 5000.0, 0.5])
        x, P = guncelle(x, P, gz, H7, R7)[:2]
    for T in hata:
        xx, PP = x.copy(), P.copy()
        for _k in range(T):
            xx, PP = tahmin_sort(xx, PP)
        hata[T].append(xx[0] - (20 + T) * v_hiz - 25)
        sapma[T].append(xx[0] - 20 * v_hiz - 25)          # nesne örtülme başında DURDU: gerçek konum sabit
print("  " + "  ".join("T=%d: %.2f" % (T, np.std(h)) for T, h in hata.items()))
print("nesne örtülme başında durursa (hız 3 -> 0), Kalman tahmininin ortalama hatası (piksel; yanlılık, gürültü değil):")
print("  " + "  ".join("T=%d: %.1f" % (T, np.mean(h)) for T, h in sapma.items()))
print("yön tahmini: iki gözlem arası Dt kare, hız 3 px/kare, yön 30 derece, gözlem gürültüsü sigma = 1 piksel:")
print("  Dt   std(teta) Monte Carlo   sqrt(2) sigma / (v Dt)")
teta0 = math.radians(30)
yon_std = {}
for Dt in (1, 2, 3, 6):
    p0 = rg.normal(0, sig, (N_mc, 2)); p1 = np.array([v_hiz * Dt * math.cos(teta0), v_hiz * Dt * math.sin(teta0)]) + rg.normal(0, sig, (N_mc, 2))
    d = p1 - p0
    th = np.arctan2(d[:, 1], d[:, 0])
    yon_std[Dt] = float(((th - teta0 + np.pi) % (2 * np.pi) - np.pi).std())
    print("%3d   %18.3f   %20.3f" % (Dt, yon_std[Dt], math.sqrt(2) * sig / (v_hiz * Dt)))

# ==========================================================================
baslik("6. Elle örnek C: ORU, tek boyutlu")
F1 = np.array([[1.0, 1.0], [0.0, 1.0]]); H1 = np.array([[1.0, 0.0]]); Q1 = np.diag([0.1, 0.01]); R1 = np.array([[1.0]])


def kf1_tahmin(x, P):
    return F1 @ x, F1 @ P @ F1.T + Q1


def kf1_guncelle(x, P, z):
    S = H1 @ P @ H1.T + R1
    K = (P @ H1.T) / S
    return x + (K * (z - H1 @ x)).ravel(), (np.eye(2) - K @ H1) @ P


x1_, P1_ = np.array([16.0, 4.0]), np.diag([1.0, 0.25])
n_ = 10
z1_, z2_ = 16.0, 20.0
print("t1 = 4 son gözlem: sonsal durum x = [konum, hız] = %s, P = diag(1; 0,25); Q = diag(0,1; 0,01), R = 1" % x1_)
print("t2 = t1 + %d: nesne yeniden görüldü, gözlem z2 = %.0f (hız aslında 0,4 piksel/kare)" % (n_, z2_))
x, P = x1_.copy(), P1_.copy()
for k in range(n_):
    x, P = kf1_tahmin(x, P)
print("ORU yok: %d kare ölçümsüz tahmin -> x(t2|t2-1) = %s ; P köşegeni = %s ; yenilik = %.1f" % (n_, x, np.diag(P), z2_ - x[0]))
x, P = kf1_guncelle(x, P, z2_)
x_yok, P_yok = x.copy(), P.copy()
print("          güncelleme sonrası x = %s ; P köşegeni = %s ; bir kare sonrası tahmin = %.3f (gerçek %.1f)" % (x, np.diag(P), kf1_tahmin(x, P)[0][0], 20.4))
x, P = x1_.copy(), P1_.copy()
print("ORU: sanal gözlem z~_t = z1 + (z2 - z1) (t - t1) / (t2 - t1); ilk üç adım:")
for k in range(1, n_):
    x, P = kf1_tahmin(x, P)
    zs = z1_ + (z2_ - z1_) * k / n_
    xo = x.copy(); x, P = kf1_guncelle(x, P, zs)
    if k <= 3 or k == n_ - 1:
        print("  t = t1 + %d: tahmin konum = %.4f ; sanal gözlem = %.2f ; güncel x = [%.4f, %.4f] ; P köşegeni = [%.4f, %.4f]" % (
            k, xo[0], zs, x[0], x[1], P[0, 0], P[1, 1]))
x, P = kf1_tahmin(x, P)
print("          t2 tahmini x = %s ; P köşegeni = %s ; yenilik = %.3f" % (x, np.diag(P), z2_ - x[0]))
x, P = kf1_guncelle(x, P, z2_)
print("          güncelleme sonrası x = %s ; P köşegeni = %s ; bir kare sonrası tahmin = %.3f (gerçek %.1f)" % (x, np.diag(P), kf1_tahmin(x, P)[0][0], 20.4))
print("ORU ile bir kare sonrası hata %.3f ; ORU'suz %.3f" % (abs(kf1_tahmin(x, P)[0][0] - 20.4), abs(kf1_tahmin(x_yok, P_yok)[0][0] - 20.4)))
# Monte Carlo: gözlem gürültüsü 1,5 piksel; örtülme sonrası yeni hız U(-3, 3)


def mc_oru(oru, sigma=1.5, n=10, T=5, tekrar=3000, tohum_=1):
    rr = np.random.default_rng(tohum_)
    hata_ = []
    for _ in range(tekrar):
        v1, v2 = 4.0, rr.uniform(-3, 3)
        pos = [v1 * i for i in range(5)]
        x = np.array([pos[0] + rr.normal(0, sigma), 0.0]); P = np.diag([1.0, 100.0])
        for i in range(1, 5):
            x, P = kf1_tahmin(x, P); x, P = kf1_guncelle(x, P, pos[i] + rr.normal(0, sigma))
        p2 = pos[4] + v2 * n
        zz1, zz2 = pos[4] + rr.normal(0, sigma), p2 + rr.normal(0, sigma)
        xs, Ps = x.copy(), P.copy()
        if oru:
            for k in range(1, n):
                xs, Ps = kf1_tahmin(xs, Ps); xs, Ps = kf1_guncelle(xs, Ps, zz1 + (zz2 - zz1) * k / n)
            xs, Ps = kf1_tahmin(xs, Ps)
        else:
            for k in range(n):
                xs, Ps = kf1_tahmin(xs, Ps)
        xs, Ps = kf1_guncelle(xs, Ps, zz2)
        e = []
        for j in range(1, T + 1):
            xs, Ps = kf1_tahmin(xs, Ps)
            gercek_ = p2 + v2 * j
            e.append(xs[0] - gercek_)
            xs, Ps = kf1_guncelle(xs, Ps, gercek_ + rr.normal(0, sigma))
        hata_.append(e)
    return np.sqrt((np.array(hata_) ** 2).mean(0))


rmse_yok, rmse_oru = mc_oru(False), mc_oru(True)
print("Monte Carlo (3000 koşu; 10 kare örtülme; yeni hız U(-3, 3); gözlem gürültüsü 1,5 piksel): yeniden görüldükten sonra 1..5. kare tahmin RMSE")
print("  ORU yok:", rmse_yok.round(3), "\n  ORU var:", rmse_oru.round(3))

# ==========================================================================
baslik("7. Elle örnek D: OCM ve OCR")
iz_ = IzOC(np.array([100.0, 100, 140, 200]), 1, 0)
iz_.guncelle(np.array([130.0, 100, 170, 200]), 3, False)
oc_ = OCSort(); oc_.izler = [iz_]
tah_oc = np.array([[130.0, 100, 170, 200]])                     # Kalman tahmini (t = 4): merkez (150; 150)
dets = np.array([[140.0, 100, 180, 200], [130.0, 125, 170, 225]])   # A: merkez (160; 150), B: merkez (150; 175)
iou_ = iou_matris(tah_oc, dets)[0]
onceki_, teta_iz_ = iz_.yon(3)
cm_ = merkez(dets).T - merkez(onceki_)
teta_ni_ = np.arctan2(cm_[:, 1], cm_[:, 0])
print("iz gözlemleri: t=0 merkez (120; 150), t=3 merkez (150; 150); teta_iz = atan2(0; 30) = %.4f rad" % teta_iz_)
print("tahmin kutusu (t=4) = %s ; tespit A = %s ; B = %s" % (tah_oc[0], dets[0], dets[1]))
print("IoU(tahmin, A) = %.4f ; IoU(tahmin, B) = %.4f" % tuple(iou_))
print("önceki gözlem (Dt = 3 kare geri) merkezi = %s" % merkez(onceki_))
print("niyet yönleri: A merkez %s -> teta = %.4f rad ; B merkez %s -> teta = %.4f rad" % (merkez(dets[0]), teta_ni_[0], merkez(dets[1]), teta_ni_[1]))
print("açı farkı: A %.4f rad ; B %.4f rad" % tuple(aci_fark(teta_iz_, teta_ni_)))
C_ = oc_.maliyet(tah_oc, dets)[0]
print("C = -IoU + 0,2 * açı farkı: A %.4f ; B %.4f" % tuple(C_))
es_ = macar_n3(C_[None] + 1.0)[0]
print("OCM ile seçilen tespit: %s ; yalnız IoU ile iki tespit eşit (fark %.4f)" % ("A (aynı yön)" if es_[0] == 0 else "B", abs(iou_[0] - iou_[1])))
# OCR
son_kutu = np.array([100.0, 100, 140, 200])
hiz_ = 5.0
tah_ocr = son_kutu + np.array([hiz_ * 5, 0, hiz_ * 5, 0])
det_ocr = np.array([[102.0, 100, 142, 200]])
print("OCR: son gözlem %s, hız 5 px/kare, 5 kare örtülme; nesne aslında durdu ve %s'de yeniden göründü" % (son_kutu, det_ocr[0]))
print("  Kalman tahmini (5 kare sonra) = %s ; IoU(tahmin, tespit) = %.4f ; eşik 0,3 -> eşleşmez" % (tah_ocr, iou_matris(tah_ocr[None], det_ocr)[0, 0]))
print("  OCR: IoU(son gözlem, tespit) = %.4f >= 0,3 -> eşleşir ; ardından ORU tetiklenir" % iou_matris(son_kutu[None], det_ocr)[0, 0])

# ==========================================================================
# Ortak çalıştırıcı ve yardımcılar
# ==========================================================================


def satir_k(ad, r, g=32):
    return "%-*s MOTA %6.2f IDF1 %6.2f HOTA %6.2f DetA %6.2f AssA %6.2f IDSW %5d FP %6d FN %6d" % (
        g, ad, 100 * r["c"]["MOTA"], 100 * r["i"]["IDF1"], 100 * r["h"]["HOTA"], 100 * r["h"]["DetA"].mean(),
        100 * r["h"]["AssA"].mean(), r["c"]["IDSW"], r["c"]["FP"], r["c"]["FN"])


def calistir(fabrika, seqler, kamera=None):
    sonuc, sure_, kare = {}, 0.0, 0
    for s in seqler:
        tr = fabrika()
        t0 = time.perf_counter()
        cik = []
        for t, (bx, cf) in enumerate(DET[s]):
            cik.append(tr.adim(bx, cf, (kamera or CMC)[s][t]))
        sure_ += time.perf_counter() - t0; kare += len(cik)
        sonuc[s] = degerlendir(GT[s], [(c[:, 4].astype(int), c[:, :4]) for c in cik])
    return sonuc, sure_, kare


SONUC = {}


def yaz(ad, fabrika, gruplar=("statik", "hareketli", "hepsi"), kamera=None, seqler=SEQ):
    r, sure_, kare = calistir(fabrika, seqler, kamera)
    SONUC[ad] = r
    for g in gruplar:
        ss = {"statik": STATIK, "hareketli": HAREKETLI, "hepsi": SEQ}[g]
        ss = [s for s in ss if s in r]
        if not ss:
            continue
        print(satir_k("%s [%s]" % (ad, g), birlestir([r[s] for s in ss]), 46) + ("  kare/sn %5.0f" % (kare / sure_) if g == gruplar[-1] else ""))
    return r


def grup(ad, g):
    ss = {"statik": STATIK, "hareketli": HAREKETLI, "hepsi": SEQ}[g]
    return birlestir([SONUC[ad][s] for s in ss])


# ==========================================================================
baslik("8. Sentetik dans: doğrusal olmayan hareket ve örtülme (DanceTrack yerine geçen oyuncak)")


def dans_sahnesi(tohum_, T=400, N=12, en=640, boy=360, kw=50, kh=120, sigma=2.0):
    rr = np.random.default_rng(tohum_)
    konum = rr.uniform([80, 80], [en - 80, boy - 80], (N, 2))
    aci = rr.uniform(0, 2 * np.pi, N); hiz = rr.uniform(1.0, 4.0, N)
    sonraki = rr.integers(15, 45, N)
    ortulu = np.zeros(N, int)
    gt, det_k, det_s = [], [], []
    for t in range(T):
        for i in range(N):
            if t == sonraki[i]:                                            # ani yön ve hız değişimi
                aci[i] += rr.normal(0, np.pi / 2); hiz[i] = rr.uniform(1.0, 4.5); sonraki[i] = t + rr.integers(15, 45)
        konum += np.c_[hiz * np.cos(aci), hiz * np.sin(aci)]
        for i in range(N):
            if konum[i, 0] < 60 or konum[i, 0] > en - 60:
                aci[i] = np.pi - aci[i]; konum[i, 0] = np.clip(konum[i, 0], 60, en - 60)
            if konum[i, 1] < 70 or konum[i, 1] > boy - 70:
                aci[i] = -aci[i]; konum[i, 1] = np.clip(konum[i, 1], 70, boy - 70)
        kutu = np.c_[konum[:, 0] - kw / 2, konum[:, 1] - kh / 2, konum[:, 0] + kw / 2, konum[:, 1] + kh / 2]
        gt.append((np.arange(1, N + 1), kutu.copy(), np.ones(N, int), np.ones(N, int)))
        for i in range(N):
            if ortulu[i] == 0 and rr.random() < 0.02:
                ortulu[i] = rr.integers(6, 16)                             # tespit yok: örtülme
        gorunur = ortulu == 0
        ortulu = np.maximum(ortulu - 1, 0)
        det_k.append(kutu[gorunur] + rr.normal(0, sigma, (gorunur.sum(), 4)))
        det_s.append(np.full(gorunur.sum(), 0.9))
    return gt, det_k, det_s


def dans_calistir(fabrika, tohumlar=(0, 1, 2, 3, 4), sigma=2.0):
    sonuc = []
    for sd in tohumlar:
        gt, dk, ds = dans_sahnesi(sd, sigma=sigma)
        tr = fabrika()
        cik = [tr.adim(dk[t], ds[t], I23) for t in range(len(gt))]
        sonuc.append(degerlendir(gt, [(c[:, 4].astype(int), c[:, :4]) for c in cik]))
    return birlestir(sonuc), sonuc


gt0, dk0, ds0 = dans_sahnesi(0)
print("sahne: 12 nesne, 400 kare, 640 x 360; her 15-45 karede ani yön ve hız değişimi; her kare %2 olasılıkla 6-15 kare örtülme; gözlem gürültüsü 2 piksel; 5 tohum")
print("kare başına ortalama tespit %.2f / 12 (GT)" % np.mean([len(d) for d in dk0]))
DANS = {}
for ad, fab in [("SORT (OC bayrakları kapalı)", lambda: OCSort(False, False, False)),
                ("+ ORU", lambda: OCSort(True, False, False)),
                ("+ OCM", lambda: OCSort(False, True, False)),
                ("+ OCR", lambda: OCSort(False, False, True)),
                ("ORU + OCM", lambda: OCSort(True, True, False)),
                ("OC-SORT (ORU + OCM + OCR)", lambda: OCSort(True, True, True)),
                ("ByteTrack (Ders 0032)", lambda: ByteSarmal())]:
    b, parca = dans_calistir(fab)
    DANS[ad] = (b, parca)
    print(satir_k(ad, b, 28))
b0 = DANS["SORT (OC bayrakları kapalı)"][0]; b1 = DANS["OC-SORT (ORU + OCM + OCR)"][0]
print("OC-SORT - SORT: HOTA %+.2f, AssA %+.2f, IDF1 %+.2f, IDSW %+d" % (
    100 * (b1["h"]["HOTA"] - b0["h"]["HOTA"]), 100 * (b1["h"]["AssA"].mean() - b0["h"]["AssA"].mean()),
    100 * (b1["i"]["IDF1"] - b0["i"]["IDF1"]), b1["c"]["IDSW"] - b0["c"]["IDSW"]))
print("tohum başına HOTA (SORT / OC-SORT): " + " ; ".join("%.1f / %.1f" % (100 * DANS["SORT (OC bayrakları kapalı)"][1][i]["h"]["HOTA"], 100 * DANS["OC-SORT (ORU + OCM + OCR)"][1][i]["h"]["HOTA"]) for i in range(5)))

print("gözlem gürültüsü taraması (aynı sahne; OCM yön gürültüsüne duyarlıdır):")
SIGMA = {}
for sg in (1.0, 2.0, 4.0):
    for ad, fab in [("SORT", lambda: OCSort(False, False, False)), ("OC-SORT", lambda: OCSort(True, True, True)),
                    ("OC-SORT, OCM kapalı", lambda: OCSort(True, False, True))]:
        b, _ = dans_calistir(fab, sigma=sg)
        SIGMA[(sg, ad)] = b
        print(satir_k("sigma = %.0f piksel  %s" % (sg, ad), b, 34))

# ==========================================================================
baslik("9. MOT17: ByteTrack, BoT-SORT (ReID'siz) ve OC-SORT")
print("aynı YOLO11n tespitleri; statik: 02, 04, 09 (2175 kare) ; hareketli: 05, 10, 11, 13 (3141 kare)")
yaz("ByteTrack (Ders 0032)", lambda: ByteSarmal())
yaz("BoT KF (x,y,w,h), CMC yok", lambda: BoTSort(cmc=False))
yaz("BoT-SORT (KF + CMC seyrek akış)", lambda: BoTSort(cmc=True))
yaz("SORT (OC bayrakları kapalı)", lambda: OCSort(False, False, False))
yaz("OC-SORT (ORU + OCM + OCR)", lambda: OCSort(True, True, True))
print("IDSW / 1000 GT kutusu (hepsi): " + "  ".join("%s %.2f" % (kisa, 1000 * grup(ad, "hepsi")["c"]["IDSW"] / (grup(ad, "hepsi")["c"]["TP"] + grup(ad, "hepsi")["c"]["FN"]))
                                                  for kisa, ad in (("ByteTrack", "ByteTrack (Ders 0032)"), ("BoT-SORT", "BoT-SORT (KF + CMC seyrek akış)"), ("OC-SORT", "OC-SORT (ORU + OCM + OCR)"))))
bt = grup("ByteTrack (Ders 0032)", "statik")
print("Ders 0032 çıktısıyla tutarlılık (aynı üç dizi, aynı tespitler): HOTA %.3f (0032: 44,925), IDF1 %.3f (52,974), IDSW %d (139)" % (
    100 * bt["h"]["HOTA"], 100 * bt["i"]["IDF1"], bt["c"]["IDSW"]))

baslik("9b. BoT-SORT: dizi başına etki (CMC açık - kapalı)")
for s in SEQ:
    a, b = SONUC["BoT KF (x,y,w,h), CMC yok"][s], SONUC["BoT-SORT (KF + CMC seyrek akış)"][s]
    print("%-9s HOTA %6.2f -> %6.2f (%+.2f) ; IDF1 %6.2f -> %6.2f (%+.2f) ; IDSW %4d -> %4d ; MOTA %6.2f -> %6.2f" % (
        s[:8], 100 * a["h"]["HOTA"], 100 * b["h"]["HOTA"], 100 * (b["h"]["HOTA"] - a["h"]["HOTA"]),
        100 * a["i"]["IDF1"], 100 * b["i"]["IDF1"], 100 * (b["i"]["IDF1"] - a["i"]["IDF1"]), a["c"]["IDSW"], b["c"]["IDSW"],
        100 * a["c"]["MOTA"], 100 * b["c"]["MOTA"]))

baslik("10. OC-SORT bileşen ablasyonu (tau = 0,5)")
for ad, fab in [("+ ORU", lambda: OCSort(True, False, False)), ("+ OCM", lambda: OCSort(False, True, False)),
                ("+ OCR", lambda: OCSort(False, False, True)), ("ORU + OCM", lambda: OCSort(True, True, False)),
                ("OCM, en az 2 piksel yer değiştirme", lambda: OCSort(True, True, True, ocm_min_piksel=2.0))]:
    yaz("OC " + ad, fab, ("statik", "hareketli", "hepsi"))

baslik("11. Ek ablasyonlar: kamera telafisi türü ve eşik")
print("hareketli diziler (05, 10, 11, 13): CMC türü")
yaz("BoT-SORT, CMC yok", lambda: BoTSort(cmc=False), ("hareketli",), seqler=HAREKETLI)
yaz("BoT-SORT, seyrek akış", lambda: BoTSort(cmc=True), ("hareketli",), seqler=HAREKETLI)
yaz("BoT-SORT, ECC", lambda: BoTSort(cmc=True), ("hareketli",), kamera=ECC, seqler=HAREKETLI)
print("BoT-SORT yalnız konumu telafi eder (M yerine birim, yalnız T): w, h ve hız dönmez")
_kamera_oteleme = {s: np.array([np.c_[np.eye(2), a[:, 2]] for a in CMC[s]]) for s in SEQ}
yaz("BoT-SORT, yalnız öteleme", lambda: BoTSort(cmc=True), ("hareketli",), kamera=_kamera_oteleme, seqler=HAREKETLI)
print("tespit eşiği taraması (yüksek eşik tau; hepsi): OC-SORT ve BoT-SORT")
for tau in (0.3, 0.4, 0.6):
    yaz("OC-SORT tau %.1f" % tau, lambda tau=tau: OCSort(tau=tau), ("hepsi",))
yaz("SORT (OC kapalı) tau 0.3", lambda: OCSort(False, False, False, tau=0.3), ("hepsi",))
for tau in (0.4, 0.5):
    yaz("BoT-SORT yuksek %.1f" % tau, lambda tau=tau: BoTSort(cmc=True, yuksek=tau), ("hepsi",))

# ==========================================================================
# Şekiller
# ==========================================================================
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
for s, ren in (("MOT17-04-FRCNN", "#888888"), ("MOT17-09-FRCNN", "#bbbbbb"), ("MOT17-10-FRCNN", "#d62728"), ("MOT17-13-FRCNN", "#1f77b4"), ("MOT17-05-FRCNN", "#2ca02c")):
    A = CMC[s]
    ax[0].plot(np.hypot(A[:, 0, 2], A[:, 1, 2]), color=ren, lw=0.8, label=s[:8])
ax[0].set_xlabel("kare"); ax[0].set_ylabel("öteleme büyüklüğü |t| (piksel/kare)"); ax[0].set_title("Tahmin edilen kamera hareketi"); ax[0].legend(fontsize=8)
adlar = [s[6:8] for s in SEQ]
i0 = [gt_ardisik_iou(s, CMC[s])[0] for s in SEQ]; i1 = [gt_ardisik_iou(s, CMC[s])[1] for s in SEQ]
x_p = np.arange(len(SEQ))
ax[1].bar(x_p - 0.2, i0, 0.4, label="telafisiz", color="#999999"); ax[1].bar(x_p + 0.2, i1, 0.4, label="telafili (seyrek akış)", color="#1f77b4")
ax[1].set_xticks(x_p); ax[1].set_xticklabels(["MOT17-" + a for a in adlar], rotation=30, fontsize=8)
ax[1].set_ylim(0.4, 1.0); ax[1].set_ylabel("ardışık kare GT IoU ortalaması"); ax[1].set_title("GT kutusunu bir kare taşıma: telafi etkisi"); ax[1].legend(fontsize=8)
for ad, ren in (("ByteTrack (Ders 0032)", "#999999"), ("BoT KF (x,y,w,h), CMC yok", "#ff7f0e"), ("BoT-SORT (KF + CMC seyrek akış)", "#1f77b4")):
    ETK = {"ByteTrack (Ders 0032)": "ByteTrack", "BoT KF (x,y,w,h), CMC yok": "BoT KF" + chr(10) + "CMC yok", "BoT-SORT (KF + CMC seyrek akış)": "BoT-SORT" + chr(10) + "(CMC)"}
    deger = 100 * grup(ad, "hareketli")["h"]["HOTA"]
    ax[2].bar(ETK[ad], deger, color=ren)
    ax[2].text(ETK[ad], deger + 0.1, "%.2f" % deger, ha="center", fontsize=9)
ax[2].set_ylim(38, 44.5); ax[2].set_ylabel("HOTA (hareketli kamera dizileri; eksen 38'den başlar)"); ax[2].set_title("MOT17-05, 10, 11, 13"); ax[2].tick_params(axis="x", labelsize=7)
plt.tight_layout(); plt.savefig(CIKTI / "0033_kamera_hareketi.png", dpi=110); plt.close()

fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
ks = np.arange(1, 6)
ax[0].plot(ks, rmse_yok, "o-", label="ORU yok (dummy güncelleme)", color="#d62728"); ax[0].plot(ks, rmse_oru, "s-", label="ORU", color="#1f77b4")
ax[0].set_xlabel("yeniden görüldükten sonra kare"); ax[0].set_ylabel("tahmin RMSE (piksel)"); ax[0].set_title("ORU: Monte Carlo (10 kare örtülme)"); ax[0].legend(fontsize=8)
Dts = np.array(list(yon_std)); ax[1].plot(Dts, [yon_std[d] for d in Dts], "o-", label="Monte Carlo")
dd = np.linspace(1, 6, 50); ax[1].plot(dd, math.sqrt(2) * sig / (v_hiz * dd), "--", label=r"$\sqrt{2}\sigma/(v\,\Delta t)$")
ax[1].set_xlabel(r"gözlemler arası kare $\Delta t$"); ax[1].set_ylabel("yön tahmini std (radyan)"); ax[1].set_title("OCM: yön gürültüsü"); ax[1].legend(fontsize=8)
adl = list(DANS)
ax[2].barh(range(len(adl)), [100 * DANS[a][0]["h"]["HOTA"] for a in adl], color=["#999999", "#9ecae1", "#9ecae1", "#9ecae1", "#6baed6", "#1f77b4", "#ff7f0e"])
ax[2].set_yticks(range(len(adl))); ax[2].set_yticklabels(adl, fontsize=7); ax[2].invert_yaxis()
for i, a in enumerate(adl):
    ax[2].text(100 * DANS[a][0]["h"]["HOTA"] + 0.3, i, "IDSW %d" % DANS[a][0]["c"]["IDSW"], va="center", fontsize=7)
ax[2].set_xlabel("HOTA (sentetik dans, 5 tohum)"); ax[2].set_title("Doğrusal olmayan hareket")
lo = min(100 * DANS[a][0]["h"]["HOTA"] for a in adl)
ax[2].set_xlim(lo - 5, max(100 * DANS[a][0]["h"]["HOTA"] for a in adl) + 8)
plt.tight_layout(); plt.savefig(CIKTI / "0033_oru_ocm_dans.png", dpi=110); plt.close()

baslik("12. Özet")
print("toplam süre %.0f sn" % (time.time() - T_BAS))
