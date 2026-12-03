"""Ders 0032 — DeepSORT ve ByteTrack.

Bölümler:
  1. Çekirdek denetimi: Ders 0018/0028/0029/0030/0031 işlevleri; Mahalanobis, ki-kare kapısı
  2. Elle örnek A: DeepSORT maliyeti (Mahalanobis, kosinüs, lambda, kapı) ve kademenin gerekçesi
  3. Kalman belirsizliği: örtülü iz büyüdükçe Mahalanobis uzaklığı küçülür
  4. Elle örnek B: ByteTrack, bir kare, iki aşama
  5. Örtülme oyuncağı: düşük skorlu kutuların atılması
  6. Veri: ReID eğitimi (Ders 0031), eşik kalibrasyonu, YOLO tespitleri ve öznitelikler
  7. Ana karşılaştırma: SORT, DeepSORT tarzı, ByteTrack (MOT17-02, 04, 09)
  8. DeepSORT ablasyonu: kademe, lambda, kapı, galeri
  9. ByteTrack ablasyonu: eşikler, ikinci aşama, görünüm, A_max
 10. Tespit eşiği taraması: SORT tarzı ve BYTE (Şekil)
Çalıştırma (GPU için zorunlu sarmalayıcı):
  asama-5/.venv-gpu/Scripts/python.exe araclar/gpu_calistir.py asama-5/.venv-gpu/Scripts/python.exe -X utf8 asama-5/kod/0032_deepsort_bytetrack.py > asama-5/kod/cikti/0032_cikti.txt
Tohum sabit. Veri: asama-5/veri/MOT17/train. Ders 0018, 0028, 0029, 0030, 0031 betikleri içe aktarılınca
deneylerini koşturur; bu yüzden yalnız işlev, sınıf ve sabit tanımlarını AST ile çekiyoruz (dosyalara dokunulmaz).
"""
import ast
import math
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from scipy.optimize import linear_sum_assignment
from scipy.stats import chi2

sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
KOD = Path(__file__).resolve().parent
KOK = KOD.parent
VERI = KOK / "veri" / "MOT17" / "train"
CIKTI = KOD / "cikti"
CIKTI.mkdir(exist_ok=True)
AGIRLIK = KOK / "agirlik" / "ultralytics" / "yolo11n.pt"
cihaz = "cuda" if torch.cuda.is_available() else "cpu"
torch.backends.cudnn.benchmark = True
np.set_printoptions(precision=4, suppress=True, linewidth=130)
T_BAS = time.time()


def baslik(s):
    print("\n=== " + s + " ===")


# --------------------------------------------------------------------------
# Önceki derslerden içe aktarma (AST)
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


NS = dict(np=np, torch=torch, nn=nn, F=F, math=math, torchvision=torchvision, cv2=cv2, time=time, KOD=KOD,
          VERI=VERI, MOT=VERI, linear_sum_assignment=linear_sum_assignment, cihaz=cihaz)


def cek(dosya, adlar):
    agac = ast.parse(Path(dosya).read_text(encoding="utf-8"))
    secim = [n for n in agac.body if hedefler(n) & set(adlar)]
    exec(compile(ast.Module(secim, []), str(dosya), "exec"), NS)
    eksik = [a for a in adlar if a not in NS]
    assert not eksik, eksik


cek(KOD / "0018_macar_atama.py", ["macar_n3"])
cek(KOD / "0028_kalman_filtresi.py", ["tahmin", "guncelle", "kutu_to_z", "x_to_kutu"])
cek(KOD / "0030_metrik_ogrenme.py", ["uzaklik2", "uzaklik", "batch_hard"])
cek(KOD / "0029_sort_takip_metrikleri.py",
    ["EPS", "F7", "H7", "R7", "Q7", "P7", "iou_matris", "iliskilendir", "Iz", "Sort", "seq_uzunluk", "kare_listesi",
     "oku_gt", "DISTRAKTOR", "hazirla", "clear", "clear_son", "kimlik", "kimlik_son", "ALFA", "hota", "hota_son",
     "degerlendir", "birlestir", "satir"])
cek(KOD / "0031_yeniden_tanima_reid.py",
    ["tohum", "rastgele_silme", "lr_cizelge", "ce_yumusak", "ReIDAg", "artir", "oznitelik", "egit", "gt_oku", "veri_kur",
     "H_ST", "W_ST", "ADIM", "BLOK", "KENAR", "ORT", "STD"])
macar_n3, tahmin, guncelle = NS["macar_n3"], NS["tahmin"], NS["guncelle"]
iou_matris, iliskilendir, Sort = NS["iou_matris"], NS["iliskilendir"], NS["Sort"]
oku_gt, degerlendir, birlestir, satir = NS["oku_gt"], NS["degerlendir"], NS["birlestir"], NS["satir"]
tohum = NS["tohum"]

# --------------------------------------------------------------------------
# DeepSORT Kalman (makale §2.1): durum (u, v, gama, h, hızlar); gürültü h ile ölçeklenir
# --------------------------------------------------------------------------
WP, WV = 1.0 / 20, 1.0 / 160          # konum ve hız gürültü ağırlıkları (makalede sayı yok; h ile ölçekli seçim)
F8 = np.eye(8); F8[:4, 4:] = np.eye(4)
H8 = np.zeros((4, 8)); H8[:4, :4] = np.eye(4)
KAPI = chi2.ppf(0.95, 4)               # 9,4877


def z_ds(k):
    """(x1,y1,x2,y2) -> (u, v, gama = w/h, h)."""
    w, h = k[2] - k[0], k[3] - k[1]
    return np.array([k[0] + w / 2, k[1] + h / 2, w / h, h])


def kutu_ds(x):
    h = x[3]; w = x[2] * h
    return np.array([x[0] - w / 2, x[1] - h / 2, x[0] + w / 2, x[1] + h / 2])


def Q_ds(h):
    return np.diag(np.array([WP * h, WP * h, 1e-2, WP * h, WV * h, WV * h, 1e-5, WV * h]) ** 2)


def R_ds(h):
    return np.diag(np.array([WP * h, WP * h, 1e-1, WP * h]) ** 2)


def P0_ds(h):
    return np.diag(np.array([2 * WP * h, 2 * WP * h, 1e-2, 2 * WP * h, 10 * WV * h, 10 * WV * h, 1e-5, 10 * WV * h]) ** 2)


def mahalanobis_kare(y, S, Z):
    """Z (n,4) ölçümler; y (4,), S (4,4): d^2 = (z-y)^T S^-1 (z-y) (DeepSORT denklem 1). Cholesky ile."""
    L = np.linalg.cholesky(S)
    c = np.linalg.solve(L, (np.atleast_2d(Z) - y).T)
    return (c ** 2).sum(0)


def kosinus_uzaklik(galeri, r):
    """galeri (L,D), r (n,D), hepsi birim norm: d2 = min_k (1 - r^T r_k) (DeepSORT denklem 3). Dönüş (n,)."""
    return (1.0 - r @ galeri.T).min(1)


class IzDS:
    def __init__(self, kutu, kimlik, oz=None, galeri_n=100):
        z = z_ds(kutu)
        self.x = np.r_[z, np.zeros(4)]
        self.P = P0_ds(z[3])
        self.id = kimlik
        self.a = 0                 # son güncellemeden beri kare (a_k)
        self.hits = 1
        self.onayli = False
        self.galeri = deque(maxlen=galeri_n)
        if oz is not None:
            self.galeri.append(oz)

    def tahmin_et(self):
        self.x, self.P = tahmin(self.x, self.P, F8, Q_ds(self.x[3]))
        self.x[3] = max(self.x[3], 1.0)
        self.a += 1

    def proje(self):
        return H8 @ self.x, H8 @ self.P @ H8.T + R_ds(self.x[3])

    def guncelle(self, kutu, oz=None):
        self.x, self.P = guncelle(self.x, self.P, z_ds(kutu), H8, R_ds(self.x[3]))[:2]
        self.a = 0
        self.hits += 1
        if oz is not None:
            self.galeri.append(oz)

    def kutu(self):
        return kutu_ds(self.x)


BIG = 1e5


def ata(C, izinli):
    """Maliyet C (n,m), izinli (n,m) bool: izinsiz çiftler BIG. Macar (Ders 0018). Dönüş: [(i,j)]."""
    if C.size == 0:
        return []
    M = np.where(izinli, C, BIG)
    es = macar_n3(M)[0]
    return [(i, int(es[i])) for i in range(len(M)) if es[i] >= 0 and izinli[i, es[i]]]


class DeepSort:
    """Makale §2: tentative -> confirmed; (lambda, kapılar) maliyeti; eşleme kademesi; IoU son aşaması."""

    def __init__(self, lam=0.0, t2=0.2, kademe=True, A_max=30, n_init=3, galeri_n=100, iou_esik=0.3, gorunum_kapisi=True):
        self.lam, self.t2, self.kademe, self.A_max, self.n_init = lam, t2, kademe, A_max, n_init
        self.galeri_n, self.iou_esik, self.gk = galeri_n, iou_esik, gorunum_kapisi
        self.izler, self.sayac = [], 0

    def maliyet(self, izler, kutu, oz):
        n, m = len(izler), len(kutu)
        d1 = np.zeros((n, m)); d2 = np.zeros((n, m))
        Z = np.array([z_ds(k) for k in kutu]).reshape(m, 4)
        for i, iz in enumerate(izler):
            y, S = iz.proje()
            d1[i] = mahalanobis_kare(y, S, Z)
            d2[i] = kosinus_uzaklik(np.array(iz.galeri), oz)
        izinli = d1 <= KAPI
        if self.gk:
            izinli &= d2 <= self.t2
        return self.lam * d1 + (1 - self.lam) * d2, izinli

    def adim(self, kutu, skor, oz):
        kutu = np.asarray(kutu, float).reshape(-1, 4)
        for iz in self.izler:
            iz.tahmin_et()
        onayli = [i for i, iz in enumerate(self.izler) if iz.onayli]
        gecici = [i for i, iz in enumerate(self.izler) if not iz.onayli]
        bos_t = list(range(len(kutu)))
        esles = []
        if len(onayli) and len(kutu):
            C, B = self.maliyet([self.izler[i] for i in onayli], kutu, oz)
            bos_iz = list(range(len(onayli)))
            kademeler = range(1, self.A_max + 1) if self.kademe else [None]
            for n in kademeler:
                satirlar = [r for r in bos_iz if n is None or self.izler[onayli[r]].a == n]
                if not satirlar or not bos_t:
                    continue
                alt = ata(C[np.ix_(satirlar, bos_t)], B[np.ix_(satirlar, bos_t)])
                for a_, b_ in alt:
                    esles.append((onayli[satirlar[a_]], bos_t[b_]))
                kul_r = {satirlar[a_] for a_, _ in alt}; kul_t = {bos_t[b_] for _, b_ in alt}
                bos_iz = [r for r in bos_iz if r not in kul_r]
                bos_t = [j for j in bos_t if j not in kul_t]
            kalan_onayli = [onayli[r] for r in bos_iz]
        else:
            kalan_onayli = list(onayli)
        # son aşama: IoU; onaysız izler ve a = 1 olan eşleşmemiş onaylı izler (makale §2.3)
        aday = gecici + [i for i in kalan_onayli if self.izler[i].a == 1]
        if len(aday) and len(bos_t):
            tah = np.array([self.izler[i].kutu() for i in aday])
            cift, _, _ = iliskilendir(tah, kutu[bos_t], self.iou_esik)
            for i, j in cift:
                esles.append((aday[i], bos_t[j]))
            kul_t = {bos_t[j] for _, j in cift}
            bos_t = [j for j in bos_t if j not in kul_t]
        eslenen = set()
        for i, j in esles:
            iz = self.izler[i]
            iz.guncelle(kutu[j], oz[j])
            if not iz.onayli and iz.hits >= self.n_init:
                iz.onayli = True
            eslenen.add(i)
        # silme: onaysız ve eşleşmeyen; onaylı ve a > A_max
        self.izler = [iz for k, iz in enumerate(self.izler) if (k in eslenen) or (iz.onayli and iz.a <= self.A_max)]
        for j in bos_t:
            self.sayac += 1
            self.izler.append(IzDS(kutu[j], self.sayac, oz[j], self.galeri_n))
        return np.array([[*iz.kutu(), iz.id] for iz in self.izler if iz.onayli and iz.a == 0]).reshape(-1, 5)


class ByteTrack:
    """Makale §3, Algoritma 1. yuksek: tau; dusuk: alt sınır; yeni: yeni iz için en az skor; iou1/iou2: eşleme IoU eşikleri;
    A_max: kayıp izin tutulma süresi; gorunum1: birinci aşamada IoU + kosinüs (bizim ek deneyimiz)."""

    def __init__(self, yuksek=0.6, dusuk=0.1, yeni=None, iou1=0.2, iou2=0.2, A_max=30, n_init=2, ikinci=True,
                 gorunum1=False, t2=0.3):
        self.yuksek, self.dusuk = yuksek, dusuk
        self.yeni = yuksek if yeni is None else yeni
        self.iou1, self.iou2, self.A_max, self.n_init, self.ikinci = iou1, iou2, A_max, n_init, ikinci
        self.gorunum1, self.t2 = gorunum1, t2
        self.izler, self.sayac = [], 0

    def birinci(self, izler, kutu, oz):
        tah = np.array([iz.kutu() for iz in izler]).reshape(-1, 4)
        iou = iou_matris(tah, kutu)
        if not self.gorunum1:
            return iliskilendir(tah, kutu, self.iou1)
        d2 = np.array([kosinus_uzaklik(np.array(iz.galeri), oz) for iz in izler]).reshape(len(izler), len(kutu))
        C = 0.5 * (1 - iou) + 0.5 * d2
        cift = ata(C, (iou >= self.iou1) & (d2 <= self.t2))
        ki = {i for i, _ in cift}; kj = {j for _, j in cift}
        return cift, [i for i in range(len(izler)) if i not in ki], [j for j in range(len(kutu)) if j not in kj]

    def adim(self, kutu, skor, oz):
        kutu = np.asarray(kutu, float).reshape(-1, 4); skor = np.asarray(skor, float)
        for iz in self.izler:
            iz.tahmin_et()
        yuk = np.where(skor >= self.yuksek)[0]
        dus = np.where((skor >= self.dusuk) & (skor < self.yuksek))[0] if self.ikinci else np.zeros(0, int)
        onayli = [i for i, iz in enumerate(self.izler) if iz.onayli]
        gecici = [i for i, iz in enumerate(self.izler) if not iz.onayli]
        esles = []
        self.dusuk_es = []                      # ikinci aşamada eşleşen düşük skorlu tespit indeksleri (ölçüm için)
        # 1. aşama: onaylı (kayıp dahil) izler x yüksek skorlu kutular
        bos_iz = list(onayli); bos_y = list(yuk)
        if len(onayli) and len(yuk):
            cift, _, _ = self.birinci([self.izler[i] for i in onayli], kutu[yuk], oz[yuk])
            esles += [(onayli[i], yuk[j]) for i, j in cift]
            ki = {onayli[i] for i, _ in cift}; kj = {yuk[j] for _, j in cift}
            bos_iz = [i for i in onayli if i not in ki]; bos_y = [j for j in yuk if j not in kj]
        # onaysız izler x kalan yüksek skorlu kutular
        if len(gecici) and len(bos_y):
            tah = np.array([self.izler[i].kutu() for i in gecici])
            cift, _, _ = iliskilendir(tah, kutu[bos_y], self.iou1)
            esles += [(gecici[i], bos_y[j]) for i, j in cift]
            kj = {bos_y[j] for _, j in cift}
            bos_y = [j for j in bos_y if j not in kj]
        # 2. aşama: kalan onaylı izler x düşük skorlu kutular; yalnız IoU
        if len(bos_iz) and len(dus):
            tah = np.array([self.izler[i].kutu() for i in bos_iz])
            cift, _, _ = iliskilendir(tah, kutu[dus], self.iou2)
            esles += [(bos_iz[i], dus[j]) for i, j in cift]
            self.dusuk_es = [int(dus[j]) for _, j in cift]
        eslenen = set()
        for i, j in esles:
            iz = self.izler[i]
            iz.guncelle(kutu[j], oz[j])
            if not iz.onayli and iz.hits >= self.n_init:
                iz.onayli = True
            eslenen.add(i)
        self.izler = [iz for k, iz in enumerate(self.izler) if (k in eslenen) or (iz.onayli and iz.a <= self.A_max)]
        for j in bos_y:
            if skor[j] >= self.yeni:
                self.sayac += 1
                self.izler.append(IzDS(kutu[j], self.sayac, oz[j], 30))
        return np.array([[*iz.kutu(), iz.id] for iz in self.izler if iz.onayli and iz.a == 0]).reshape(-1, 5)


# ==========================================================================
baslik("1. Çekirdek denetimi")
print(f"torch {torch.__version__}, cihaz {cihaz}")
print("ki-kare ters CDF(0,95; sd = 4) = %.4f (DeepSORT eşiği 9,4877)" % KAPI)
rs = np.random.default_rng(0)
A_ = rs.normal(size=(4, 4)); S_ = A_ @ A_.T + 0.5 * np.eye(4)
y_ = rs.normal(size=4)
Z_ = rs.multivariate_normal(y_, S_, 200000)
d_ = mahalanobis_kare(y_, S_, Z_)
d_ters = np.einsum("ni,ij,nj->n", Z_ - y_, np.linalg.inv(S_), Z_ - y_)
print("Cholesky ile ve S^-1 ile Mahalanobis farkı (en büyük) = %.2e" % np.abs(d_ - d_ters).max())
print("N(y, S)'den 200000 örnek: kapı içi oranı = %.4f (beklenen 0,95); d^2 ortalaması = %.4f (beklenen 4)" % (np.mean(d_ <= KAPI), d_.mean()))
b0 = np.array([100.0, 200, 140, 300])
print("z_ds(b) = %s ; kutu_ds geri = %s" % (z_ds(b0), kutu_ds(np.r_[z_ds(b0), np.zeros(4)])))
a_ = rs.random((5, 4)) * 100; a_[:, 2:] += a_[:, :2] + 5
b_ = rs.random((7, 4)) * 100; b_[:, 2:] += b_[:, :2] + 5
C_ = rs.random((6, 9)); ra, ca = linear_sum_assignment(C_); es_ = macar_n3(C_)[0]
print("ata/macar_n3 ve scipy: maliyet farkı = %.2e" % abs(sum(C_[i, es_[i]] for i in range(6)) - C_[ra, ca].sum()))

# ==========================================================================
baslik("2. Elle örnek A: DeepSORT maliyeti (iki iz, bir tespit)")
y1 = np.array([100.0, 200, 0.4, 100]); S1 = np.diag([16.0, 16, 1e-4, 16])
y2 = np.array([125.0, 200, 0.4, 100]); S2 = np.diag([100.0, 100, 4e-4, 100])
dz = np.array([110.0, 203, 0.4, 100])
print("İz 1 (a=1): y1 =", y1, " S1 = diag", np.diag(S1), "; İz 2 (a=5): y2 =", y2, " S2 = diag", np.diag(S2), "; tespit =", dz)
d1_1 = float(mahalanobis_kare(y1, S1, dz)[0]); d1_2 = float(mahalanobis_kare(y2, S2, dz)[0])
print("d1(1) = 10^2/16 + 3^2/16 = %.4f ; d1(2) = 15^2/100 + 3^2/100 = %.4f ; kapı %.4f" % (d1_1, d1_2, KAPI))
r = np.array([0.6, 0.8])
G1 = np.array([[0.8, 0.6], [0.0, 1.0]]); G2 = np.array([[1.0, 0.0], [0.8, -0.6]])
print("r = %s ; İz 1 galerisi kosinüsleri = %s ; İz 2 galerisi kosinüsleri = %s" % (r, G1 @ r, G2 @ r))
d2_1 = float(kosinus_uzaklik(G1, r[None])[0]); d2_2 = float(kosinus_uzaklik(G2, r[None])[0])
print("d2(1) = 1 - 0,96 = %.4f ; d2(2) = 1 - 0,6 = %.4f ; t2 = 0,2" % (d2_1, d2_2))
for lam in (0.0, 0.05, 0.1, 1.0):
    c1 = lam * d1_1 + (1 - lam) * d2_1; c2 = lam * d1_2 + (1 - lam) * d2_2
    print("lambda = %.2f: c1 = %.5f ; c2 = %.5f -> kazanan iz %d" % (lam, c1, c2, 1 if c1 < c2 else 2))
print("kapılar: b(1) = [%d, %d] (d1 <= 9,4877) ; b(2) = [%d, %d] (d2 <= 0,2) ; b = [%d, %d]" % (
    d1_1 <= KAPI, d1_2 <= KAPI, d2_1 <= 0.2, d2_2 <= 0.2, d1_1 <= KAPI and d2_1 <= 0.2, d1_2 <= KAPI and d2_2 <= 0.2))
C2 = np.array([[d1_1], [d1_2]])
print("küresel eşleme, yalnız hareket (lambda = 1, görünüm kapısı yok): kazanan iz =", ata(C2, np.ones((2, 1), bool))[0][0] + 1)
print("kademe (n = 1 önce): iz 1 tespiti alır ->", ata(C2[:1], np.ones((1, 1), bool)), " ; iz 2 için tespit kalmaz")

# ==========================================================================
baslik("3. Kalman belirsizliği: örtülü iz büyüdükçe Mahalanobis uzaklığı küçülür")
iz = IzDS(np.array([100.0, 200, 140, 300]), 1)
for _ in range(5):                              # beş kare sabit tespit: hız ve kovaryans yerleşsin
    iz.tahmin_et(); iz.guncelle(np.array([100.0, 200, 140, 300]))
sx, mh, kalan = [], [], []
print("5 güncellemeden sonra: durum u,v = %s , h = %.1f ; konum varyansı P[0,0] = %.3f" % (iz.x[:2], iz.x[3], iz.P[0, 0]))
dz2 = np.array([[120.0, 250, 160, 350]])       # merkezi 20 piksel sağda tespit
for n in range(1, 11):
    iz.tahmin_et()
    y_, S_ = iz.proje()
    d = float(mahalanobis_kare(y_, S_, z_ds(dz2[0]))[0])
    sx.append(S_[0, 0]); mh.append(d)
    print("a = %2d: S[0,0] = %8.3f (std %6.3f px) ; d^2(20 px sağdaki tespit) = %8.4f ; kapı %s" % (
        n, S_[0, 0], math.sqrt(S_[0, 0]), d, "içinde" if d <= KAPI else "dışında"))
# 1B sabit hız kapalı biçimi: Var_konum(n) = p + n^2 v + n q + w (n-1) n (2n-1) / 6 (gürültüsüz örtülme)
p0, v0, q0, w0 = 4.0, 1.0, 0.25, 0.01
F2 = np.array([[1.0, 1.0], [0.0, 1.0]]); P2 = np.diag([p0, v0]); x2 = np.zeros(2); fark = 0.0
print("1B kapalı biçim denetimi (p = 4, v = 1, q = 0,25, w = 0,01):")
for n in range(1, 7):
    x2, P2 = tahmin(x2, P2, F2, np.diag([q0, w0]))
    kb = p0 + n ** 2 * v0 + n * q0 + w0 * (n - 1) * n * (2 * n - 1) / 6
    fark = max(fark, abs(kb - P2[0, 0]))
    print("  n = %d: özyineleme P[0,0] = %.4f ; kapalı biçim = %.4f" % (n, P2[0, 0], kb))
print("  en büyük fark = %.2e" % fark)

# ==========================================================================
baslik("4. Elle örnek B: ByteTrack, bir kare, iki aşama")
T3 = np.array([[100.0, 100, 200, 300], [300, 100, 400, 300], [500, 100, 600, 300]])
D5 = np.array([[105.0, 100, 205, 300], [310, 110, 410, 310], [700, 100, 800, 300], [520, 100, 620, 300], [900, 100, 1000, 300]])
sk = np.array([0.9, 0.4, 0.8, 0.15, 0.05])
IOU5 = iou_matris(T3, D5)
print("iz kutuları (Kalman tahmini): T1 =", T3[0], " T2 =", T3[1], " T3 =", T3[2])
for j in range(5):
    print("D%d skor %.2f kutu %s" % (j + 1, sk[j], D5[j]))
print("IoU matrisi (satır iz, sütun tespit):")
print(IOU5)
print("T1-D1: kesişim 95 x 200 = 19000 ; birleşim 20000 + 20000 - 19000 = 21000 ; IoU = %.6f" % (19000 / 21000))
print("T2-D2: kesişim 90 x 190 = 17100 ; birleşim 40000 - 17100 = 22900 ; IoU = %.6f" % (17100 / 22900))
print("T3-D4: kesişim 80 x 200 = 16000 ; birleşim 40000 - 16000 = 24000 ; IoU = %.6f" % (16000 / 24000))
yuk_ = np.where(sk >= 0.6)[0]; dus_ = np.where((sk >= 0.1) & (sk < 0.6))[0]; at_ = np.where(sk < 0.1)[0]
print("yüksek (>= 0,6): D%s ; düşük [0,1; 0,6): D%s ; atılan (< 0,1): D%s" % ([int(i) + 1 for i in yuk_], [int(i) + 1 for i in dus_], [int(i) + 1 for i in at_]))
c1_, bi_, bt_ = iliskilendir(T3, D5[yuk_], 0.2)
print("1. aşama (IoU >= 0,2): eşleşen (iz, yüksek tespit) =", [(i + 1, int(yuk_[j]) + 1) for i, j in c1_],
      "; eşleşmeyen iz =", [i + 1 for i in bi_], "; eşleşmeyen yüksek tespit =", [int(yuk_[j]) + 1 for j in bt_])
c2_, bi2, _ = iliskilendir(T3[bi_], D5[dus_], 0.2)
print("2. aşama (kalan izler x düşük): eşleşen =", [(bi_[i] + 1, int(dus_[j]) + 1) for i, j in c2_], "; eşleşmeyen iz =", [bi_[i] + 1 for i in bi2])
print("D3 (skor 0,8, hiçbir izle örtüşmüyor, >= yeni iz eşiği 0,6) -> yeni iz ; D5 (0,05) atılır")
c0_, b0_, _ = iliskilendir(T3, D5[sk >= 0.5], 0.2)
print("karşılaştırma, tek aşama (yalnız skor >= 0,5: D1, D3): eşleşen =", [(i + 1, j + 1) for i, j in c0_], "; kaybedilen iz =", [i + 1 for i in b0_])

# ==========================================================================
baslik("5. Örtülme oyuncağı: düşük skorlu kutuların atılması")
TT = 40
rg = np.random.default_rng(7)
gt_oy, kutu_oy, skor_oy = [], [], []
for t in range(TT):
    a_x = 20 + 8 * t
    k = np.array([[a_x, 100, a_x + 40, 200.0]])
    gt_oy.append((np.array([1]), k, np.array([1]), np.array([1])))
    kutu_oy.append(k + rg.normal(0, 1.0, (1, 4)))
    skor_oy.append(np.array([0.35 if 20 <= t < 26 else 0.9]))
print("tek nesne 8 piksel/kare sağa; tespit gürültüsü 1 piksel; skor 0,9; 0 tabanlı kare 20-25 arasında 0,35 (kısmi örtülme)")
oz0 = lambda n: np.zeros((n, 4))
for ad, kw, A in [("yalnız yüksek (SORT tarzı), A_max = 1", dict(ikinci=False, A_max=1), 1),
                  ("yalnız yüksek, A_max = 30", dict(ikinci=False, A_max=30), 30),
                  ("BYTE, A_max = 1", dict(ikinci=True, A_max=1), 1),
                  ("BYTE, A_max = 30", dict(ikinci=True, A_max=30), 30)]:
    bt = ByteTrack(**kw)
    cik = [bt.adim(kutu_oy[t], skor_oy[t], oz0(1)) for t in range(TT)]
    r = degerlendir(gt_oy, [(c[:, 4].astype(int), c[:, :4]) for c in cik])
    kim = sorted({int(q) for c in cik for q in c[:, 4]})
    print("%-40s TP %2d FN %2d FP %d IDSW %d | MOTA %.4f IDF1 %.4f HOTA %.4f | kimlikler %s" % (
        ad, r["c"]["TP"], r["c"]["FN"], r["c"]["FP"], r["c"]["IDSW"], r["c"]["MOTA"], r["i"]["IDF1"], r["h"]["HOTA"], kim))

# ==========================================================================
baslik("6. Veri: ReID eğitimi (Ders 0031 kodu), eşik kalibrasyonu, YOLO tespitleri")
EG = ["05", "10", "11", "13"]                    # ReID eğitimi: takip dizileri (02, 04, 09) hiç görülmez
tum_id = {d: sorted(set(NS["gt_oku"](d)[:, 1].astype(int))) for d in EG}
val_id = {d: [i for j, i in enumerate(v) if j % 5 == 0] for d, v in tum_id.items()}
egt_id = {d: [i for j, i in enumerate(v) if j % 5 != 0] for d, v in tum_id.items()}
Xe, ke, _, _ = NS["veri_kur"](EG, False, egt_id, sinirla=24)
Xv, kv, camv, _ = NS["veri_kur"](EG, True, val_id, sinirla=16)
sozluk_v = {k: i for i, k in enumerate(sorted(set(kv)))}
sozluk = {k: i for i, k in enumerate(sorted(set(ke)))}
ye = np.array([sozluk[k] for k in ke])
NS.update(Xe=Xe, ye=ye, sozluk=sozluk)
print(f"ReID eğitim: {len(Xe)} kırpıntı, {len(sozluk)} kimlik, dizi {EG}; doğrulama (yeni kimlik): {len(Xv)} kırpıntı, {len(set(kv))} kimlik")
tohum(0)
model, _ = NS["egit"]("güçlü -BNNeck", 840, guclu=True, stride1=True, bnneck=False, isinma=True, ls_eps=0.1)
ft_v, _ = NS["oznitelik"](model, Xv)
ft_v = ft_v / np.linalg.norm(ft_v, axis=1, keepdims=True)
Dv = 1.0 - ft_v @ ft_v.T
kid = np.array([sozluk_v[k] for k in kv]); same = kid[:, None] == kid[None, :]
fark_kare = np.arange(len(kv))[:, None] != np.arange(len(kv))[None, :]
poz = Dv[same & fark_kare]; neg = Dv[~same]
yuzde = lambda x, q: float(np.percentile(x, q))
print("doğrulama kosinüs uzaklığı: aynı kimlik (n=%d) yüzdelikler 50/90/95/99 = %.3f / %.3f / %.3f / %.3f" % (
    len(poz), yuzde(poz, 50), yuzde(poz, 90), yuzde(poz, 95), yuzde(poz, 99)))
print("                            farklı kimlik (n=%d) yüzdelikler 1/5/10/50 = %.3f / %.3f / %.3f / %.3f" % (
    len(neg), yuzde(neg, 1), yuzde(neg, 5), yuzde(neg, 10), yuzde(neg, 50)))
T2 = round(yuzde(poz, 95), 2)
print("t2 = aynı kimlik çiftlerinin %%95 yüzdeliği = %.2f ; bu eşikte farklı kimlik çiftlerinin kapıdan geçme oranı = %.4f" % (T2, np.mean(neg <= T2)))
del Xe, Xv
torch.cuda.empty_cache()

# --- tespit + öznitelik (tek geçiş; ReID yalnız ft, birim norm)
torch.backends.cudnn.benchmark = False        # değişken batch boyutunda her yeni şekil için yeniden ayar yapmasın
from ultralytics import YOLO  # noqa: E402
yolo = YOLO(str(AGIRLIK))
SEQ = ["MOT17-02-FRCNN", "MOT17-04-FRCNN", "MOT17-09-FRCNN"]
GT = {s: oku_gt(s) for s in SEQ}
DET = {}
t_yolo = t_reid = 0.0
n_crop = n_kare = 0
tohum(0)
for s in SEQ:
    T = NS["seq_uzunluk"](s)
    kareler = []
    for b0 in range(1, T + 1, 16):
        ims = [cv2.imread(str(VERI / s / "img1" / f"{t:06d}.jpg")) for t in range(b0, min(b0 + 16, T + 1))]
        t0 = time.time()
        res = yolo.predict(ims, imgsz=1280, conf=0.1, classes=[0], verbose=False, device=0)
        torch.cuda.synchronize(); t_yolo += time.time() - t0
        t0 = time.time()
        crops, sayi = [], []
        for im, rs_ in zip(ims, res):
            bx = rs_.boxes.xyxy.cpu().numpy().astype(float); cf = rs_.boxes.conf.cpu().numpy().astype(float)
            kareler.append([bx, cf])
            rgb = im[:, :, ::-1]
            k_ = 0
            for x1, y1, x2, y2 in bx:
                x1, y1 = max(int(x1), 0), max(int(y1), 0); x2, y2 = min(int(x2), im.shape[1]), min(int(y2), im.shape[0])
                if x2 - x1 >= 8 and y2 - y1 >= 8:
                    crops.append(cv2.resize(rgb[y1:y2, x1:x2], (NS["W_ST"], NS["H_ST"]), interpolation=cv2.INTER_LINEAR)); k_ += 1
                else:
                    crops.append(np.zeros((NS["H_ST"], NS["W_ST"], 3), np.uint8))
            sayi.append(len(bx))
        if crops:
            ft, _ = NS["oznitelik"](model, np.stack(crops))
            ft = ft / np.maximum(np.linalg.norm(ft, axis=1, keepdims=True), 1e-9)
        else:
            ft = np.zeros((0, 2048), np.float32)
        torch.cuda.synchronize(); t_reid += time.time() - t0
        n_crop += len(crops); n_kare += len(ims)
        p = 0
        for q, n in enumerate(sayi):
            kareler[len(kareler) - len(sayi) + q].append(ft[p:p + n].astype(np.float16)); p += n
    DET[s] = kareler
print("YOLO11n (imgsz 1280, conf 0,1, yalnız yaya): %d kare, %.1f sn (%.1f kare/sn); ReID öznitelik + kırpma: %d kırpıntı, %.1f sn (%.0f kırpıntı/sn)" % (
    n_kare, t_yolo, n_kare / t_yolo, n_crop, t_reid, n_crop / t_reid))
print("tepe GPU belleği %.2f GB" % (torch.cuda.max_memory_allocated() / 2 ** 30))
del model, yolo
torch.cuda.empty_cache()
for s in SEQ:
    sk_ = np.concatenate([d[1] for d in DET[s]])
    g = GT[s]
    yaya = np.mean([int(((x[2] == 1) & (x[3] != 0)).sum()) for x in g])
    print("%s: %d kare, kare başına GT yaya %.1f ; tespit sayısı (conf >= 0,1) %d (kare başına %.1f) ; skor >= 0,5: %d ; >= 0,6: %d ; [0,1; 0,6): %d" % (
        s[:8], len(g), yaya, len(sk_), len(sk_) / len(g), (sk_ >= 0.5).sum(), (sk_ >= 0.6).sum(), ((sk_ >= 0.1) & (sk_ < 0.6)).sum()))
# dedektör tavanı: kimlikler yok sayılır (her kutu tekil kimlik)
for esik in (0.1, 0.3, 0.5, 0.6):
    tav = []
    for s in SEQ:
        sayac = 0; iz_ = []
        for bx, cf, _ in DET[s]:
            k = bx[cf >= esik]; iz_.append((np.arange(sayac, sayac + len(k)), k)); sayac += len(k)
        tav.append(degerlendir(GT[s], iz_))
    tv = birlestir(tav)
    print("dedektör tavanı (conf >= %.1f, kimlikler yok sayılır): TP %d FP %d FN %d ; MODA %.2f" % (
        esik, tv["c"]["TP"], tv["c"]["FP"], tv["c"]["FN"], 100 * (tv["c"]["TP"] - tv["c"]["FP"]) / (tv["c"]["TP"] + tv["c"]["FN"])))

# kare içi en yakın komşu kosinüs uzaklığı (benzer görünüm göstergesi)
for s in SEQ:
    ds = []
    for bx, cf, oz in DET[s]:
        o = oz[cf >= 0.5].astype(np.float32)
        if len(o) > 1:
            D_ = 1 - o @ o.T; np.fill_diagonal(D_, 9)
            ds.append(D_.min(1))
    ds = np.concatenate(ds)
    print("%s: kare içi en yakın komşu kosinüs uzaklığı (conf >= 0,5): ortalama %.3f, medyan %.3f, < t2 (%.2f) olan oran %.3f" % (
        s[:8], ds.mean(), np.median(ds), T2, np.mean(ds < T2)))


# ==========================================================================
# Çalıştırıcı
# ==========================================================================
def calistir(fabrika, seqler=SEQ, tau=None):
    """fabrika() -> izci nesnesi. Dönüş: dizi başına sonuç, süre (yalnız izci), kare sayısı, iz çıktıları."""
    sonuc, sure, kare = {}, 0.0, 0
    for s in seqler:
        tr = fabrika()
        t0 = time.perf_counter()
        cik = []
        for bx, cf, oz in DET[s]:
            cik.append(tr.adim(bx, cf, oz.astype(np.float32)))
        sure += time.perf_counter() - t0; kare += len(cik)
        sonuc[s] = degerlendir(GT[s], [(c[:, 4].astype(int), c[:, :4]) for c in cik])
    return sonuc, sure, kare


class SortSarmal:
    """Ders 0029 Sort sınıfı; yalnız skor >= tau kutuları."""

    def __init__(self, tau=0.5, max_age=1, min_hits=3):
        self.s, self.tau = Sort(max_age, min_hits, 0.3), tau

    def adim(self, bx, cf, oz):
        return self.s.adim(bx[cf >= self.tau])


class DeepSortSarmal(DeepSort):
    def __init__(self, tau=0.5, **kw):
        super().__init__(**kw); self.tau = tau

    def adim(self, bx, cf, oz):
        m = cf >= self.tau
        return super().adim(bx[m], cf[m], oz[m])


SONUC = {}


def yaz(ad, fabrika, ayrinti=False):
    r, sure, kare = calistir(fabrika)
    b = birlestir([r[s] for s in SEQ])
    SONUC[ad] = (b, r, kare / sure)
    if ayrinti:
        for s in SEQ:
            print(satir("  " + s[5:8] + " " + ad[:14], r[s]))
    print(satir(ad, b) + "  kare/sn %6.0f" % (kare / sure))
    return b


# ==========================================================================
baslik("7. Ana karşılaştırma (MOT17-02, 04, 09; aynı YOLO11n tespitleri)")
yaz("SORT (0029, tau 0,5)", lambda: SortSarmal(0.5), True)
yaz("DeepSORT tarzı (0,5)", lambda: DeepSortSarmal(0.5, lam=0.0, t2=T2), True)
yaz("ByteTrack (0,6 / 0,1)", lambda: ByteTrack(), True)
print("her satırda MOTA/IDF1/HOTA/DetA/AssA/LocA yüzde; kare/sn yalnız izci (öznitelikler önceden hesaplı).")
print("öznitelik çıkarma maliyeti: %.0f kırpıntı/sn (DeepSORT tarzı bu yükü taşır; SORT ve ByteTrack taşımaz)" % (n_crop / t_reid))
for ad in ("SORT (0029, tau 0,5)", "DeepSORT tarzı (0,5)", "ByteTrack (0,6 / 0,1)"):
    b, r, f = SONUC[ad]
    print("%-24s IDSW / 1000 GT kutusu: %s" % (ad, "  ".join("%s %.2f" % (s[5:8], 1000 * r[s]["c"]["IDSW"] / (r[s]["c"]["TP"] + r[s]["c"]["FN"])) for s in SEQ)))

# ==========================================================================
baslik("8. DeepSORT ablasyonu (üç dizi birleşik)")
yaz("DS varsayılan (lam 0, t2 %.2f)" % T2, lambda: DeepSortSarmal(0.5, lam=0.0, t2=T2))
yaz("DS kademesiz (tek küresel)", lambda: DeepSortSarmal(0.5, lam=0.0, t2=T2, kademe=False))
yaz("DS lam 0,05", lambda: DeepSortSarmal(0.5, lam=0.05, t2=T2))
yaz("DS lam 0,5", lambda: DeepSortSarmal(0.5, lam=0.5, t2=T2))
yaz("DS yalnız hareket (lam 1)", lambda: DeepSortSarmal(0.5, lam=1.0, gorunum_kapisi=False))
yaz("DS yalnız hareket, kademesiz", lambda: DeepSortSarmal(0.5, lam=1.0, gorunum_kapisi=False, kademe=False))
yaz("DS galeri 1", lambda: DeepSortSarmal(0.5, lam=0.0, t2=T2, galeri_n=1))
yaz("DS t2 0,10", lambda: DeepSortSarmal(0.5, lam=0.0, t2=0.10))
yaz("DS t2 0,40", lambda: DeepSortSarmal(0.5, lam=0.0, t2=0.40))
yaz("DS A_max 5", lambda: DeepSortSarmal(0.5, lam=0.0, t2=T2, A_max=5))

# ==========================================================================
baslik("9. ByteTrack ablasyonu (üç dizi birleşik)")
yaz("BT varsayılan", lambda: ByteTrack())
yaz("BT ikinci aşama kapalı", lambda: ByteTrack(ikinci=False))
for dus in (0.3, 0.2, 0.05):
    yaz("BT düşük eşik %.2f" % dus, lambda dus=dus: ByteTrack(dusuk=dus))
for iou2 in (0.3, 0.5):
    yaz("BT 2. aşama IoU %.1f" % iou2, lambda iou2=iou2: ByteTrack(iou2=iou2))
for yeni in (0.7, 0.8):
    yaz("BT yeni iz eşiği %.1f" % yeni, lambda yeni=yeni: ByteTrack(yeni=yeni))
yaz("BT 1. aşama IoU 0,4", lambda: ByteTrack(iou1=0.4))
yaz("BT A_max 5", lambda: ByteTrack(A_max=5))
yaz("BT A_max 60", lambda: ByteTrack(A_max=60))
yaz("BT + görünüm (1. aşama)", lambda: ByteTrack(gorunum1=True, t2=0.3))

# ==========================================================================
baslik("9b. Düşük skorlu kutular: izin önceliği yanlış pozitifleri süzer mi?")
sayi = dict(yuk=0, yuk_tp=0, dus=0, dus_tp=0, es=0, es_tp=0)
for s in SEQ:
    bt = ByteTrack()
    for t, (bx, cf, oz) in enumerate(DET[s]):
        bt.adim(bx, cf, oz.astype(np.float32))
        gid, gk, gs, gb = GT[s][t]
        ped = gk[(gs == 1) & (gb != 0)]
        tp = (iou_matris(bx, ped).max(1) >= 0.5) if len(ped) and len(bx) else np.zeros(len(bx), bool)
        yuk_m, dus_m = cf >= 0.6, (cf >= 0.1) & (cf < 0.6)
        es_m = np.zeros(len(bx), bool); es_m[bt.dusuk_es] = True
        sayi["yuk"] += int(yuk_m.sum()); sayi["yuk_tp"] += int((tp & yuk_m).sum())
        sayi["dus"] += int(dus_m.sum()); sayi["dus_tp"] += int((tp & dus_m).sum())
        sayi["es"] += int(es_m.sum()); sayi["es_tp"] += int((tp & es_m).sum())
print("yüksek (>= 0,6): %d kutu, GT yayayla IoU >= 0,5 olan %d (kesinlik %.3f)" % (sayi["yuk"], sayi["yuk_tp"], sayi["yuk_tp"] / sayi["yuk"]))
print("düşük [0,1; 0,6): %d kutu, GT yayayla IoU >= 0,5 olan %d (kesinlik %.3f)" % (sayi["dus"], sayi["dus_tp"], sayi["dus_tp"] / sayi["dus"]))
print("düşük ve 2. aşamada bir ize eşleşen: %d kutu, GT yayayla IoU >= 0,5 olan %d (kesinlik %.3f); düşük kutuların %.3f'i eşleşti" % (
    sayi["es"], sayi["es_tp"], sayi["es_tp"] / max(1, sayi["es"]), sayi["es"] / sayi["dus"]))
print("GT 'yaya' sayılmayan kutular (distraktör, araçtaki kişi, durağan kişi) yanlış pozitif sayıldı; kesinlik bu yüzden biraz düşük çıkar")

# ==========================================================================
baslik("10. Tespit eşiği taraması: yalnız yüksek ve BYTE")
TAU = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
egri = {"yalnız yüksek": [], "BYTE (düşük 0,1)": [], "DeepSORT tarzı": []}
for tau in TAU:
    bs = yaz("yalnız yüksek tau %.1f" % tau, lambda tau=tau: ByteTrack(yuksek=tau, ikinci=False))
    egri["yalnız yüksek"].append(bs)
    bb = yaz("BYTE tau %.1f" % tau, lambda tau=tau: ByteTrack(yuksek=tau, dusuk=0.1))
    egri["BYTE (düşük 0,1)"].append(bb)
    bd = yaz("DeepSORT tarzı tau %.1f" % tau, lambda tau=tau: DeepSortSarmal(tau, lam=0.0, t2=T2))
    egri["DeepSORT tarzı"].append(bd)

# --- şekiller
fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
for k, (ad, li) in enumerate((("MOTA", lambda b: b["c"]["MOTA"]), ("IDF1", lambda b: b["i"]["IDF1"]), ("HOTA", lambda b: b["h"]["HOTA"]))):
    for etiket, st in (("yalnız yüksek", "o--"), ("BYTE (düşük 0,1)", "s-"), ("DeepSORT tarzı", "^:")):
        ax[k].plot(TAU, [100 * li(b) for b in egri[etiket]], st, label=etiket)
    ax[k].set_xlabel("yüksek eşik tau"); ax[k].set_title(ad + " (%)"); ax[k].grid(alpha=0.3)
ax[0].legend(fontsize=8)
fig.tight_layout(); fig.savefig(CIKTI / "0032_esik_tarama.png", dpi=130); plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
ax[0].plot(range(1, 11), sx, "o-")
ax[0].set_xlabel("örtülü kare sayısı a"); ax[0].set_ylabel("konum varyansı S[0,0] (piksel$^2$)")
ax[0].set_title("Kalman belirsizliği örtülmede büyür"); ax[0].grid(alpha=0.3)
ad_ = ["DS varsayılan (lam 0, t2 %.2f)" % T2, "DS kademesiz (tek küresel)", "DS yalnız hareket (lam 1)", "DS yalnız hareket, kademesiz"]
ax[1].bar(range(4), [SONUC[a][0]["c"]["IDSW"] for a in ad_], color=["C0", "C1", "C2", "C3"])
ax[1].set_xticks(range(4)); ax[1].set_xticklabels(["varsayılan", "kademesiz", "yalnız\nhareket", "yalnız hareket\nkademesiz"], fontsize=8)
ax[1].set_ylabel("kimlik değişimi (3 dizi)"); ax[1].set_title("DeepSORT ablasyonu: IDSW"); ax[1].grid(alpha=0.3, axis="y")
fig.tight_layout(); fig.savefig(CIKTI / "0032_kademe_belirsizlik.png", dpi=130); plt.close(fig)
print("şekiller: 0032_esik_tarama.png, 0032_kademe_belirsizlik.png")
print("toplam süre %.0f sn" % (time.time() - T_BAS))
