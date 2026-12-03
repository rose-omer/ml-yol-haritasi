"""Ders 0034 — Proje: ByteTrack ve OC-SORT ile takip (tek komutla takip + değerlendirme).

Bölümler:
  1. Dizi seçimi: yedi MOT17 dizisinin özeti (yoğunluk, kamera hareketi, ışık); doğrulama ve test ayrımı
  2. CVAT iz kipi XML -> MOTChallenge gt.txt dönüştürücüsü; ara kareleri doğrusal ara değerleme; MOT17-05 üzerinde turu denetle
  3. Elle örnek A: üç metrik küçük bir sahnede (kimlik takası)
  4. Elle örnek B: tespit eşiği ve DetA; elle örnek D: doğrulamada en iyiyi seçmenin iyimserliği (Monte Carlo)
  5. Aynı tespitler, iki takipçi: eşik taraması (yalnız doğrulama dizilerinde)
  6. Test dizilerinde tek ölçüm (kendi metriklerimiz ve TrackEval), kare başına süre
  7. Eşik taraması, test dizilerinde (yalnız tanı; seçimde kullanılmadı)
  8. Kimlik değişimi olayları: çıkarma, nedene göre sınıflandırma (kamera, örtülme, benzer görünüm), sınama
  9. Hata örnekleri videosu ve şekiller
Çalıştırma (CPU yeter; GPU kullanılmaz; tespitler Ders 0033'ün önbelleğinden okunur):
  asama-5/.venv-gpu/Scripts/python.exe -X utf8 asama-5/kod/0034_proje_takip.py > asama-5/kod/cikti/0034_cikti.txt
CVAT dönüştürücüsü tek başına: ... 0034_proje_takip.py --cvat etiketler.xml gt.txt
Tohum sabit. Veri: asama-5/veri/MOT17/train. Önceki derslerin işlevleri (0018, 0028, 0029, 0032, 0033) AST ile çekilir.
"""
import ast
import builtins
import contextlib
import io
import math
import shutil
import sys
import time
import xml.etree.ElementTree as ET
from collections import deque
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import chi2, norm

sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
KOD = Path(__file__).resolve().parent
KOK = KOD.parent
VERI = KOK / "veri" / "MOT17" / "train"
CIKTI = KOD / "cikti"
GECICI = KOD / "_0034_gecici"
CALISMA = GECICI / "takip"
CIKTI.mkdir(exist_ok=True)
GECICI.mkdir(exist_ok=True)
CALISMA.mkdir(exist_ok=True)
np.set_printoptions(precision=4, suppress=True, linewidth=130)
T_BAS = time.time()
EPS = np.finfo(float).eps
plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})


def baslik(s):
    print("\n=== " + s + " ===")


# --------------------------------------------------------------------------
# CVAT iz kipi -> MOTChallenge (bölüm 2 ve komut satırı)
# --------------------------------------------------------------------------
def cvat_xml_to_mot(xml_metin, etiket="person"):
    """CVAT 'video 1.1' XML'i (iz kipi: <track><box frame outside occluded keyframe xtl ytl xbr ybr>) ->
    MOT satırları (kare, id, x, y, w, h, conf, sınıf, görünürlük); kare 1 tabanlı.
    Anahtar kareler arası doğrusal ara değerleme; outside=1 kutusundan itibaren nesne yok sayılır."""
    kok = ET.fromstring(xml_metin)
    satir = []
    for tr in kok.iter("track"):
        if etiket and tr.get("label") != etiket:
            continue
        kimlik = int(tr.get("id")) + 1                                   # CVAT 0'dan, MOT 1'den başlar
        kutular = sorted(((int(b.get("frame")), int(b.get("outside")), int(b.get("occluded", "0")),
                           np.array([float(b.get(k)) for k in ("xtl", "ytl", "xbr", "ybr")])) for b in tr.iter("box")),
                         key=lambda b: b[0])
        for i, (f0, o0, oc0, b0) in enumerate(kutular):
            if o0:
                continue
            satir.append((f0 + 1, kimlik, *b0, oc0))
            if i + 1 < len(kutular):
                f1, _, _, b1 = kutular[i + 1]
                for f in range(f0 + 1, f1):
                    b = b0 + (b1 - b0) * (f - f0) / (f1 - f0)
                    satir.append((f + 1, kimlik, *b, oc0))
    a = np.array(sorted(satir, key=lambda r: (r[0], r[1])), float).reshape(-1, 7)
    return np.c_[a[:, 0], a[:, 1], a[:, 2], a[:, 3], a[:, 4] - a[:, 2], a[:, 5] - a[:, 3], np.ones(len(a)), np.ones(len(a)),
                 1.0 - a[:, 6]]


def mot_yaz(yol, a):
    with open(yol, "w") as f:
        for r in a:
            f.write("%d,%d,%.2f,%.2f,%.2f,%.2f,%d,%d,%.2f\n" % (r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8]))


if len(sys.argv) == 4 and sys.argv[1] == "--cvat":
    a_ = cvat_xml_to_mot(Path(sys.argv[2]).read_text(encoding="utf-8"))
    mot_yaz(sys.argv[3], a_)
    print("%d satır yazıldı: %s" % (len(a_), sys.argv[3]))
    sys.exit(0)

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
          linear_sum_assignment=linear_sum_assignment, CALISMA=CALISMA, contextlib=contextlib, io=io)


def cek(dosya, adlar):
    agac = ast.parse(Path(dosya).read_text(encoding="utf-8"))
    secim = [n for n in agac.body if hedefler(n) & set(adlar)]
    exec(compile(ast.Module(secim, []), str(dosya), "exec"), NS)
    eksik = [a for a in adlar if a not in NS]
    assert not eksik, eksik


# TrackEval, Ders 0029'daki gibi (eski NumPy takma adları)
for ad_ in ("int", "float", "bool", "object"):
    if not hasattr(np, ad_):
        setattr(np, ad_, getattr(builtins, ad_))
sys.path.insert(0, str(KOK / "veri" / "TrackEval"))
import trackeval  # noqa: E402
NS["trackeval"] = trackeval

cek(KOD / "0018_macar_atama.py", ["macar_n3"])
cek(KOD / "0028_kalman_filtresi.py", ["tahmin", "guncelle", "kutu_to_z", "x_to_kutu"])
cek(KOD / "0029_sort_takip_metrikleri.py",
    ["EPS", "F7", "H7", "R7", "Q7", "P7", "iou_matris", "iliskilendir", "Iz", "Sort", "seq_uzunluk", "kare_listesi",
     "oku_gt", "DISTRAKTOR", "hazirla", "clear", "clear_son", "kimlik", "kimlik_son", "ALFA", "hota", "hota_son",
     "degerlendir", "birlestir", "yaz_iz", "trackeval_calistir"])
cek(KOD / "0032_deepsort_bytetrack.py",
    ["WP", "WV", "F8", "H8", "KAPI", "z_ds", "kutu_ds", "Q_ds", "R_ds", "P0_ds", "mahalanobis_kare", "kosinus_uzaklik",
     "IzDS", "BIG", "ata", "ByteTrack"])
cek(KOD / "0033_botsort_ocsort.py", ["aci_fark", "merkez", "tahmin_sort", "IzOC", "OCSort"])
macar_n3 = NS["macar_n3"]
iou_matris, degerlendir, birlestir = NS["iou_matris"], NS["degerlendir"], NS["birlestir"]
oku_gt, seq_uzunluk, DISTRAKTOR = NS["oku_gt"], NS["seq_uzunluk"], NS["DISTRAKTOR"]
yaz_iz, trackeval_calistir = NS["yaz_iz"], NS["trackeval_calistir"]
ByteTrack, OCSort = NS["ByteTrack"], NS["OCSort"]

# ==========================================================================
# Diziler, bölme, önbellekli tespitler
# ==========================================================================
STATIK = ["MOT17-02-FRCNN", "MOT17-04-FRCNN", "MOT17-09-FRCNN"]
HAREKETLI = ["MOT17-05-FRCNN", "MOT17-10-FRCNN", "MOT17-11-FRCNN", "MOT17-13-FRCNN"]
SEQ = STATIK + HAREKETLI
DOGRULAMA = ["MOT17-02-FRCNN", "MOT17-09-FRCNN", "MOT17-10-FRCNN"]
TEST = ["MOT17-04-FRCNN", "MOT17-05-FRCNN", "MOT17-11-FRCNN", "MOT17-13-FRCNN"]
assert sorted(DOGRULAMA + TEST) == sorted(SEQ) and not set(DOGRULAMA) & set(TEST)
ONBELLEK0 = KOD / "_0033_gecici" / "tespit_cmc.npz"
ONBELLEK = GECICI / "tespit_cmc.npz"
if not ONBELLEK.exists():
    assert ONBELLEK0.exists(), "önce Ders 0033 betiğini çalıştır (YOLO11n tespitleri ve kamera matrisleri önbelleği)"
    shutil.copy(ONBELLEK0, ONBELLEK)
veri = np.load(ONBELLEK, allow_pickle=True)
DET = {s: [(b, c) for b, c in zip(veri[s + "_kutu"], veri[s + "_skor"])] for s in SEQ}
CMC = {s: np.asarray(veri[s + "_A"], float) for s in SEQ}
YOLO_SN, _, _, YOLO_KARE, _ = [float(v) for v in veri["sure"]]
GT = {s: oku_gt(s) for s in SEQ}


def ozet_dizi(s):
    T = seq_uzunluk(s)
    ini = {k.split("=")[0]: k.split("=")[1] for k in (VERI / s / "seqinfo.ini").read_text().split() if "=" in k}
    yog = np.mean([np.sum((g[3] != 0) & (g[2] == 1)) for g in GT[s]])
    cm = np.linalg.norm(CMC[s][:, :, 2], axis=1)
    lum = [cv2.cvtColor(cv2.imread(str(VERI / s / "img1" / ("%06d.jpg" % t))), cv2.COLOR_BGR2GRAY).mean()
           for t in np.linspace(1, T, 20).astype(int)]
    return T, ini["imWidth"] + "x" + ini["imHeight"], yog, cm.mean(), np.mean(lum), np.std(lum)


baslik("1. Dizi seçimi: yedi MOT17 dizisi, doğrulama ve test ayrımı")
print("%-16s %-6s %5s %-10s %12s %15s %10s %9s" % ("dizi", "grup", "kare", "çözünürlük", "yaya/kare", "|t| (px/kare)", "parlaklık", "std"))
for s in SEQ:
    T, cz, yog, cm, lm, ls = ozet_dizi(s)
    print("%-16s %-6s %5d %-10s %12.1f %15.2f %10.1f %9.1f   %s" % (
        s, "statik" if s in STATIK else "hareket", T, cz, yog, cm, lm, ls, "DOĞRULAMA" if s in DOGRULAMA else "TEST"))
print("doğrulama kare sayısı: %d ; test kare sayısı: %d" % (sum(seq_uzunluk(s) for s in DOGRULAMA), sum(seq_uzunluk(s) for s in TEST)))
print("tespitler: Ders 0033'ün YOLO11n çıktısı (imgsz 1280, conf 0,1, yalnız yaya); %d kare, %.1f sn (%.2f ms/kare)" % (
    YOLO_KARE, YOLO_SN, 1000 * YOLO_SN / YOLO_KARE))

# ==========================================================================
baslik("2. CVAT iz kipi -> MOTChallenge: MOT17-05 GT'sinden CVAT XML üretip geri çevirme")
s05 = "MOT17-05-FRCNN"
a05 = np.loadtxt(VERI / s05 / "gt" / "gt.txt", delimiter=",")
a05 = a05[(a05[:, 6] == 1) & (a05[:, 7] == 1)]


def gt_to_cvat(a, k):
    """Her GT izi için: koşu başı, koşu sonu ve her k. kare anahtar kare; koşu bitince outside=1 kutusu."""
    T = seq_uzunluk(s05)
    out = ['<?xml version="1.0" encoding="utf-8"?>', "<annotations><version>1.1</version>"]
    n_anahtar = 0
    for gid in np.unique(a[:, 1]).astype(int):
        r = a[a[:, 1] == gid]
        r = r[np.argsort(r[:, 0])]
        out.append('<track id="%d" label="person" source="manual">' % (gid - 1))
        koslar = np.split(np.arange(len(r)), np.where(np.diff(r[:, 0]) > 1)[0] + 1)
        for kos in koslar:
            for n, i in enumerate(kos):
                if n % k == 0 or n == len(kos) - 1:
                    f, x, y, w, h = int(r[i, 0]) - 1, r[i, 2], r[i, 3], r[i, 4], r[i, 5]
                    out.append('<box frame="%d" outside="0" occluded="0" keyframe="1" xtl="%.2f" ytl="%.2f" xbr="%.2f" ybr="%.2f"/>' % (
                        f, x, y, x + w, y + h))
                    n_anahtar += 1
            i = kos[-1]
            if int(r[i, 0]) < T:
                f, x, y, w, h = int(r[i, 0]), r[i, 2], r[i, 3], r[i, 4], r[i, 5]
                out.append('<box frame="%d" outside="1" occluded="0" keyframe="1" xtl="%.2f" ytl="%.2f" xbr="%.2f" ybr="%.2f"/>' % (
                    f, x, y, x + w, y + h))
        out.append("</track>")
    out.append("</annotations>")
    return "\n".join(out), n_anahtar


def iou_tek(p, q):
    ix = max(0.0, min(p[0] + p[2], q[0] + q[2]) - max(p[0], q[0]))
    iy = max(0.0, min(p[1] + p[3], q[1] + q[3]) - max(p[1], q[1]))
    i = ix * iy
    return i / (p[2] * p[3] + q[2] * q[3] - i)


print("MOT17-05: %d GT kutusu, %d iz (conf=1, sınıf=1)" % (len(a05), len(np.unique(a05[:, 1]))))
print("%-12s %12s %12s %14s %14s %16s" % ("anahtar aralık", "anahtar kutu", "etiket yükü", "ort. IoU", "IoU<0,5 oranı", "satır sayısı"))
for k in (1, 5, 10, 25):
    xml, n_k = gt_to_cvat(a05, k)
    m = cvat_xml_to_mot(xml)
    gts = {(int(r[0]), int(r[1])): r[2:6] for r in a05}
    gts = {(f, i): v for (f, i), v in gts.items()}
    ious, kayip = [], 0
    for r in m:
        v = gts.get((int(r[0]), int(r[1])))
        if v is None:
            kayip += 1
            continue
        ious.append(iou_tek(r[2:6], v))
    ious = np.array(ious)
    print("%-12s %12d %11.1f%% %14.4f %13.2f%% %9d (GT %d, fazla %d)" % (
        "her %d kare" % k, n_k, 100 * n_k / len(a05), ious.mean(), 100 * (ious < 0.5).mean(), len(m), len(a05), kayip))
    if k == 1:
        d = max(np.abs(m[:, 2:6] - a05[np.lexsort((a05[:, 1], a05[:, 0]))][:, 2:6]).max(), 0)
        print("  k=1 tam tur: satır sayısı eşit mi: %s ; en büyük koordinat farkı = %.4f piksel" % (len(m) == len(a05), d))
yol_gt = GECICI / "gt_cvat_ornek.txt"
xml, _ = gt_to_cvat(a05, 10)
mot_yaz(yol_gt, cvat_xml_to_mot(xml))
print("yazılan gt.txt ilk 2 satır:")
for s_ in yol_gt.read_text().splitlines()[:2]:
    print("  " + s_)

xml_mini = ('<annotations><track id="0" label="person">'
            '<box frame="0" outside="0" occluded="0" keyframe="1" xtl="100" ytl="50" xbr="140" ybr="150"/>'
            '<box frame="4" outside="0" occluded="1" keyframe="1" xtl="120" ytl="50" xbr="160" ybr="150"/>'
            '<box frame="5" outside="1" occluded="1" keyframe="1" xtl="120" ytl="50" xbr="160" ybr="150"/></track></annotations>')
print("elle örnek E: iki anahtar kare (kare 0 ve 4), kare 5'te outside=1; CVAT kare 0 tabanlı, MOT 1 tabanlı:")
for r in cvat_xml_to_mot(xml_mini):
    print("  kare %d id %d x %.1f y %.1f w %.1f h %.1f conf %d sınıf %d görünürlük %.1f" % tuple(r))

# ==========================================================================
baslik("3. Elle örnek A: üç metrik küçük bir sahnede (iki kişi, 10 kare, kimlik takası)")
kA, kB = np.array([[100.0, 100, 140, 200]]), np.array([[300.0, 100, 340, 200]])
gt_o, iz_o = [], []
for t in range(10):
    gt_o.append((np.array([1, 2]), np.r_[kA, kB], np.array([1, 1]), np.array([1, 1])))
    if t < 6:
        iz_o.append((np.array([10, 20]), np.r_[kA, kB]))
    else:
        iz_o.append((np.array([20, 10]), np.r_[kA, kB]))      # kutular aynı yerde, kimlikler yer değiştirdi
r_o = degerlendir(gt_o, iz_o)
c_, i_, h_ = r_o["c"], r_o["i"], r_o["h"]
print("TP %d FP %d FN %d IDSW %d ; MOTA = 1 - (FN + FP + IDSW)/GT = 1 - (%d + %d + %d)/%d = %.4f" % (
    c_["TP"], c_["FP"], c_["FN"], c_["IDSW"], c_["FN"], c_["FP"], c_["IDSW"], c_["gt"], c_["MOTA"]))
print("IDTP %d IDFN %d IDFP %d ; IDF1 = IDTP/(IDTP + 0,5 IDFN + 0,5 IDFP) = %d/(%d + %.1f + %.1f) = %.4f" % (
    i_["IDTP"], i_["IDFN"], i_["IDFP"], i_["IDTP"], i_["IDTP"], 0.5 * i_["IDFN"], 0.5 * i_["IDFP"], i_["IDF1"]))
Ac_p = 6 / (6 + 4 + 4); Ac_q = 4 / (4 + 6 + 6)
assa_el = (2 * 6 * Ac_p + 2 * 4 * Ac_q) / 20
print("A(c): (A, p) 6 / (6 + 4 + 4) = %.4f ; (A, q) 4 / (4 + 6 + 6) = %.4f ; AssA = (2*6*%.4f + 2*4*%.4f)/20 = %.4f ; DetA = 20/20 = 1" % (
    Ac_p, Ac_q, Ac_p, Ac_q, assa_el))
print("HOTA elle = sqrt(1 * %.4f) = %.4f ; kod: DetA %.4f AssA %.4f HOTA %.4f ; 19 alfa değerinin en büyük-en küçük HOTA farkı = %.1e" % (
    assa_el, math.sqrt(assa_el), h_["DetA"].mean(), h_["AssA"].mean(), h_["HOTA"], h_["HOTAa"].max() - h_["HOTAa"].min()))

# ==========================================================================
baslik("4. Elle örnek B: tespit eşiği ve DetA ; Elle örnek D: en iyiyi seçmenin iyimserliği")
dog = np.array([0.92, 0.81, 0.64, 0.47, 0.35, 0.22])
yan = np.array([0.55, 0.31, 0.18, 0.12])
print("6 gerçek kişi puanı:", dog, "; 4 yanlış kutu puanı:", yan)
for tau_ in (0.1, 0.2, 0.3, 0.5, 0.7):
    TP_ = int((dog >= tau_).sum()); FP_ = int((yan >= tau_).sum()); FN_ = 6 - TP_
    print("tau = %.1f  TP %d FP %d FN %d  DetA = %d/(%d + %d + %d) = %.4f" % (tau_, TP_, FP_, FN_, TP_, TP_, FN_, FP_, TP_ / (TP_ + FN_ + FP_)))
from scipy.stats import beta as beta_d
M_, F_ = 10000, 6000
f1, F1 = beta_d(3, 1.5), beta_d(3, 1.5)
f0 = beta_d(1.2, 3)
print("kalibre benzetim: %d gerçek nesne (puan ~ Beta(3; 1,5)), %d yanlış kutu (puan ~ Beta(1,2; 3)); DetA(tau) ve sınır kuralı p(tau) > DetA/(1 + DetA)" % (M_, F_))
taus = np.linspace(0.01, 0.99, 981)
TPs = M_ * (1 - f1.cdf(taus)); FPs = F_ * (1 - f0.cdf(taus)); DA = TPs / (TPs + (M_ - TPs) + FPs)
pt = M_ * f1.pdf(taus) / (M_ * f1.pdf(taus) + F_ * f0.pdf(taus))
ie = int(DA.argmax())
print("  en iyi tau* = %.3f ; DetA* = %.4f ; p(tau*) = %.4f ; DetA*/(1 + DetA*) = %.4f" % (taus[ie], DA[ie], pt[ie], DA[ie] / (1 + DA[ie])))
for tv in (0.05, 0.15, 0.25, 0.35, 0.5, 0.7):
    i_ = int(np.argmin(np.abs(taus - tv)))
    print("  tau = %.2f  DetA = %.4f  p(tau) = %.4f  DetA/(1 + DetA) = %.4f  -> %s" % (
        tv, DA[i_], pt[i_], DA[i_] / (1 + DA[i_]), "eşiği düşürmek DetA'yı artırır" if pt[i_] > DA[i_] / (1 + DA[i_]) else "eşiği yükseltmek DetA'yı artırır"))
rg = np.random.default_rng(0)
print("K aday eşik, hepsi aynı gerçek başarım, ölçüm gürültüsü N(0, s^2): doğrulamada en iyinin beklenen şişkinliği E[max]/s")
print("%4s %14s %14s %26s" % ("K", "kapalı biçim", "Monte Carlo", "test ölçümü (seçilenin)"))
for K in (1, 2, 3, 7, 15):
    xs = np.linspace(-8, 8, 160001)
    kapali = K * np.trapezoid(xs * norm.pdf(xs) * norm.cdf(xs) ** (K - 1), xs)
    dv = rg.normal(size=(400000, K)); ts = rg.normal(size=(400000, K))
    sec = dv.argmax(1)
    print("%4d %14.4f %14.4f %26.4f" % (K, kapali, dv.max(1).mean(), ts[np.arange(len(ts)), sec].mean()))
print("K = 2: E[max] = 1/sqrt(pi) = %.4f ; K = 3: 3/(2 sqrt(pi)) = %.4f" % (1 / math.sqrt(math.pi), 3 / (2 * math.sqrt(math.pi))))

# ==========================================================================
# İki takipçi: aynı tespitler, tek eşik tau
# ==========================================================================
class ByteSarmal:
    """Ders 0032 ByteTrack: yüksek eşik = tau, düşük eşik 0,1; görünüm kullanılmaz."""

    def __init__(self, tau):
        self.b = ByteTrack(yuksek=tau, dusuk=0.1)

    def adim(self, kutu, skor):
        return self.b.adim(kutu, skor, np.zeros((len(skor), 1)))


class OCSarmal:
    """Ders 0033 OC-SORT (ORU + OCM + OCR); tau altındaki kutular atılır."""

    def __init__(self, tau):
        self.o = OCSort(tau=tau)

    def adim(self, kutu, skor):
        return self.o.adim(kutu, skor)


TAKIPCI = {"ByteTrack": ByteSarmal, "OC-SORT": OCSarmal}
TAU = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
CIKIS = {}            # (takipçi, tau, dizi) -> kare başına [x1,y1,x2,y2,id]
SURE = {}             # (takipçi, tau, dizi) -> (saniye, kare)
SONUC = {}


def kos(ad, tau, seqler):
    for s in seqler:
        if (ad, tau, s) in CIKIS:
            continue
        tr = TAKIPCI[ad](tau)
        cik = []
        t0 = time.perf_counter()
        for bx, cf in DET[s]:
            cik.append(tr.adim(bx, cf))
        SURE[(ad, tau, s)] = (time.perf_counter() - t0, len(cik))
        CIKIS[(ad, tau, s)] = cik
        SONUC[(ad, tau, s)] = degerlendir(GT[s], [(c[:, 4].astype(int), c[:, :4]) for c in cik])
    return birlestir([SONUC[(ad, tau, s)] for s in seqler])


def satir_k(ad, r, g=30):
    return "%-*s MOTA %6.2f IDF1 %6.2f HOTA %6.2f DetA %6.2f AssA %6.2f IDSW %5d FP %6d FN %6d" % (
        g, ad, 100 * r["c"]["MOTA"], 100 * r["i"]["IDF1"], 100 * r["h"]["HOTA"], 100 * r["h"]["DetA"].mean(),
        100 * r["h"]["AssA"].mean(), r["c"]["IDSW"], r["c"]["FP"], r["c"]["FN"])


baslik("5. Eşik taraması, doğrulama dizilerinde (02, 09, 10): iki takipçi, aynı tespitler")
VAL = {}
for ad in TAKIPCI:
    for tau in TAU:
        VAL[(ad, tau)] = kos(ad, tau, DOGRULAMA)
        print(satir_k("%s tau %.1f" % (ad, tau), VAL[(ad, tau)]))
SECILEN = {}
for ad in TAKIPCI:
    SECILEN[ad] = max(TAU, key=lambda tau: VAL[(ad, tau)]["h"]["HOTA"])
    en_idf1 = max(TAU, key=lambda tau: VAL[(ad, tau)]["i"]["IDF1"])
    en_idsw = min(TAU, key=lambda tau: VAL[(ad, tau)]["c"]["IDSW"])
    print("%s: HOTA'ya göre seçilen tau = %.1f (HOTA %.2f) ; IDF1'e göre en iyi %.1f ; en az IDSW %.1f" % (
        ad, SECILEN[ad], 100 * VAL[(ad, SECILEN[ad])]["h"]["HOTA"], en_idf1, en_idsw))

# ==========================================================================
baslik("6. Test dizilerinde tek ölçüm (04, 05, 11, 13); eşikler doğrulamadan")
TESTR = {}
for ad in TAKIPCI:
    TESTR[ad] = kos(ad, SECILEN[ad], TEST)
    print(satir_k("%s tau %.1f [test]" % (ad, SECILEN[ad]), TESTR[ad]))
print("dizi başına (test):")
for ad in TAKIPCI:
    for s in TEST:
        r = SONUC[(ad, SECILEN[ad], s)]
        print("  %-10s %-15s IDF1 %6.2f HOTA %6.2f IDSW %4d MOTA %6.2f" % (
            ad, s[:8], 100 * r["i"]["IDF1"], 100 * r["h"]["HOTA"], r["c"]["IDSW"], 100 * r["c"]["MOTA"]))
gtn = TESTR["ByteTrack"]["c"]["TP"] + TESTR["ByteTrack"]["c"]["FN"]
print("IDSW / 1000 GT kutusu: " + " ; ".join("%s %.2f" % (ad, 1000 * TESTR[ad]["c"]["IDSW"] / gtn) for ad in TAKIPCI))
n1, n2 = TESTR["ByteTrack"]["c"]["IDSW"], TESTR["OC-SORT"]["c"]["IDSW"]
print("IDSW farkı: %d - %d = %d ; Poisson varsayımıyla z = fark / sqrt(n1 + n2) = %.2f (|z| > 2: fark gürültüden büyük)" % (
    n1, n2, n1 - n2, (n1 - n2) / math.sqrt(n1 + n2)))

# TrackEval: aynı izler, bağımsız uygulama
print("\nTrackEval karşılaştırması (aynı izler):")
print("%-10s %-8s %12s %12s %12s" % ("takipçi", "alan", "bizim", "TrackEval", "fark"))
enb = 0.0
for ad in TAKIPCI:
    kl = CALISMA / "izciler" / ad / "data"
    kl.mkdir(parents=True, exist_ok=True)
    for s in TEST:
        yaz_iz(kl / (s + ".txt"), CIKIS[(ad, SECILEN[ad], s)])
    te = trackeval_calistir(ad, TEST)["COMBINED_SEQ"]["pedestrian"]
    b = TESTR[ad]
    for ad2, x, y in [("IDF1", b["i"]["IDF1"], te["Identity"]["IDF1"]), ("HOTA", b["h"]["HOTA"], np.mean(te["HOTA"]["HOTA"])),
                      ("MOTA", b["c"]["MOTA"], te["CLEAR"]["MOTA"]), ("IDSW", b["c"]["IDSW"], te["CLEAR"]["IDSW"])]:
        enb = max(enb, abs(x - y))
        k_ = 100 if ad2 != "IDSW" else 1
        print("%-10s %-8s %12.6f %12.6f %12.2e" % (ad, ad2, k_ * x, k_ * y, abs(x - y)))
print("en büyük mutlak fark (oran birimi) = %.2e" % enb)

print("\nkare başına süre, test dizileri (izci tek başına, tek iş parçacığı):")
for ad in TAKIPCI:
    sn = sum(SURE[(ad, SECILEN[ad], s)][0] for s in TEST); kr = sum(SURE[(ad, SECILEN[ad], s)][1] for s in TEST)
    print("  %-10s %.3f ms/kare (%.0f kare/sn)" % (ad, 1000 * sn / kr, kr / sn))
print("  YOLO11n tespiti (Ders 0033, GPU): %.2f ms/kare ; kamera hareketi, seyrek akış (Ders 0033): 26,88 ms/kare (kullanılmadı)" % (
    1000 * YOLO_SN / YOLO_KARE))

# ==========================================================================
baslik("7. Eşik taraması, test dizilerinde (yalnız tanı: eşik seçiminde kullanılmadı)")
TST = {}
for ad in TAKIPCI:
    for tau in TAU:
        TST[(ad, tau)] = kos(ad, tau, TEST)
        print(satir_k("%s tau %.1f [test]" % (ad, tau), TST[(ad, tau)]))
    eb = max(TAU, key=lambda tau: TST[(ad, tau)]["h"]["HOTA"])
    print("%s: doğrulamada seçilen %.1f (test HOTA %.2f) ; testte en iyi %.1f (HOTA %.2f) ; fark %.2f puan" % (
        ad, SECILEN[ad], 100 * TST[(ad, SECILEN[ad])]["h"]["HOTA"], eb, 100 * TST[(ad, eb)]["h"]["HOTA"],
        100 * (TST[(ad, eb)]["h"]["HOTA"] - TST[(ad, SECILEN[ad])]["h"]["HOTA"])))

# ==========================================================================
# Kimlik değişimi olayları: çıkarma ve sınıflandırma
# ==========================================================================
def olaylar(gt, iz):
    """CLEAR eşlemesinin IDSW olayları (HOTA §4.1 ve denklem 44): bir GT kimliğinin önceki TP'sindeki iz kimliğinden
    farklı bir izle eşleşmesi. Ders 0029 clear() ile aynı kural; kimlikler özgün kalır. Dönüş: olay listesi."""
    son_iz, son_t, onceki, iz_son, ev = {}, {}, {}, {}, []
    for t, ((gid, gk, gs, gb), (tid, tk)) in enumerate(zip(gt, iz)):
        S = iou_matris(gk, tk) if len(gid) and len(tid) else np.zeros((len(gid), len(tid)))
        sil = np.zeros(0, int)
        if len(gid) and len(tid):
            M = S.copy(); M[M < 0.5 - EPS] = 0
            r, c = linear_sum_assignment(-M)
            ok = M[r, c] > EPS
            r, c = r[ok], c[ok]
            sil = c[np.isin(gs[r], DISTRAKTOR)]
        kt = np.setdiff1d(np.arange(len(tid)), sil)
        kg = np.where((gb != 0) & (gs == 1))[0]
        gi, ti, S = gid[kg], tid[kt], S[np.ix_(kg, kt)]
        if len(gi) == 0 or len(ti) == 0:
            continue
        onc = np.array([onceki.get(int(g), -1) for g in gi])
        M = 1000.0 * (ti[None, :] == onc[:, None]) + S
        M[S < 0.5 - EPS] = 0
        a, b = linear_sum_assignment(-M)
        ok = M[a, b] > EPS
        a, b = a[ok], b[ok]
        yeni_onceki = {}
        for i, j in zip(a, b):
            g, z = int(gi[i]), int(ti[j])
            if g in son_iz and son_iz[g] != z:
                ev.append(dict(t=t, g=g, eski=son_iz[g], yeni=z, son_t=son_t[g], gk=gk[kg[i]].copy(), zk=tk[kt[j]].copy(),
                               yeni_onceki=iz_son.get(z)))
            yeni_onceki[g] = z
        for g, z in yeni_onceki.items():
            son_iz[g] = z; son_t[g] = t; iz_son[z] = (t, g)
        onceki = yeni_onceki
    return ev


KAMERA_ESIK = 10.0        # piksel/kare; 40 piksel genişlikte telafisiz IoU 0,60 (Ders 0033 elle örnek)
ORTULME_ESIK = 0.3        # başka bir GT kutusunun kesişimi / bu kutunun alanı
PENCERE = 30


def gt_kutu(gt, t, g):
    gid, gk, gs, gb = gt[t]
    k = (gb != 0) & (gs == 1)
    ids, bx = gid[k], gk[k]
    j = np.where(ids == g)[0]
    return (bx[j[0]] if len(j) else None), ids, bx


def bayraklar(ol, gt, A, gorunum, esik_b):
    """Bir olayın üç bayrağı: kamera, örtülme, benzer. Pencere [alt, t]: alt = min(son_t + 1, t - 4), en çok PENCERE kare."""
    t = ol["t"]
    alt = max(1, min(ol["son_t"] + 1, t - 4), t - PENCERE + 1)
    kam = float(np.linalg.norm(A[alt:t + 1, :, 2], axis=1).max())
    ort = 0.0
    for s in range(alt, t + 1):
        bg, ids, bx = gt_kutu(gt, s, ol["g"])
        if bg is None:
            continue
        alan = (bg[2] - bg[0]) * (bg[3] - bg[1])
        for i, b in zip(ids, bx):
            if i == ol["g"]:
                continue
            kes = max(0.0, min(bg[2], b[2]) - max(bg[0], b[0])) * max(0.0, min(bg[3], b[3]) - max(bg[1], b[1]))
            ort = max(ort, kes / alan)
    dist, h = None, None
    yo = ol["yeni_onceki"]
    if yo is not None and yo[1] != ol["g"] and t - yo[0] <= PENCERE:          # yeni iz yakın zamanda başka bir GT'yi izliyordu
        h = yo[1]
        bh, _, _ = gt_kutu(gt, t, h)
        if bh is not None:
            dist = gorunum(t, ol["gk"], bh)
    return dict(kamera=kam >= KAMERA_ESIK, ortulme=ort >= ORTULME_ESIK, benzer=dist is not None and dist <= esik_b,
                kam=kam, ort=ort, dist=dist, takas=h is not None)


def hsv_hist(im, k):
    x1, y1, x2, y2 = [int(round(v)) for v in k]
    x1, y1 = max(x1, 0), max(y1, 0)
    x2, y2 = min(x2, im.shape[1]), min(y2, im.shape[0])
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    hsv = cv2.cvtColor(im[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256]).ravel()
    return (h / h.sum()).astype(np.float32)


def bhatt(h1, h2):
    return float(cv2.compareHist(h1, h2, cv2.HISTCMP_BHATTACHARYYA))


class Gorunum:
    """Kare önbellekli HSV histogram uzaklığı (Bhattacharyya); uzaklık küçükse görünüm benzer."""

    def __init__(self, s):
        self.s, self.onb = s, {}

    def kare(self, t):
        if t not in self.onb:
            if len(self.onb) > 40:
                self.onb.pop(next(iter(self.onb)))
            self.onb[t] = cv2.imread(str(VERI / self.s / "img1" / ("%06d.jpg" % (t + 1))))
        return self.onb[t]

    def __call__(self, t, k1, k2):
        im = self.kare(t)
        h1, h2 = hsv_hist(im, k1), hsv_hist(im, k2)
        return None if h1 is None or h2 is None else bhatt(h1, h2)


def rastgele_esik(s, n=200, yuzde=25, tohum=0):
    """Dizide rastgele iki kişinin görünüm uzaklığının %25'lik dilimi: 'benzer' eşiği (diziye göre)."""
    rr = np.random.default_rng(tohum)
    gor = Gorunum(s)
    d = []
    for t in rr.choice(len(GT[s]), len(GT[s]), replace=False):
        _, ids, bx = gt_kutu(GT[s], int(t), -1)
        if len(ids) < 2:
            continue
        i, j = rr.choice(len(ids), 2, replace=False)
        v = gor(int(t), bx[i], bx[j])
        if v is not None:
            d.append(v)
        if len(d) >= n:
            break
    return float(np.percentile(d, yuzde)), float(np.median(d))


baslik("8. Kimlik değişimi olayları: çıkarma, sayım denetimi, nedene göre sınıflandırma")
# 8a. Bayrak mantığının sınaması (yapay sahne)
print("8a. Bayrak sınaması (yapay GT ve sahte görünüm uzaklığı)")
T_ = 100
gtk = []
for t in range(T_):
    g1 = np.array([100.0 + t, 100, 140 + t, 200]); g2 = np.array([300.0 - t, 100, 340 - t, 200])
    gtk.append((np.array([1, 2]), np.r_[[g1], [g2]], np.array([1, 1]), np.array([1, 1])))
A0 = np.tile(np.eye(2, 3), (T_, 1, 1))
A1 = A0.copy(); A1[43, :, 2] = (12.0, -3.0)
ol0 = dict(t=45, g=1, eski=5, yeni=6, son_t=44, gk=gtk[45][1][0], zk=gtk[45][1][0], yeni_onceki=None)
ol_ort = dict(ol0, t=90, son_t=84)                  # t=90: GT 1 ile GT 2 kutuları yarı kesişir (kesişim/alan = 0,5)
ol_swap = dict(ol0, yeni_onceki=(40, 2))
print("   GT 1 ve GT 2 kutuları t=90'da: x1 = %.0f ve %.0f ; kesişim/alan = %.2f ; t=45'te kesişim/alan = %.2f" % (
    gtk[90][1][0][0], gtk[90][1][1][0], max(0, gtk[90][1][0][2] - gtk[90][1][1][0]) / 40,
    max(0, gtk[45][1][0][2] - gtk[45][1][1][0]) / 40))
b1 = bayraklar(ol0, gtk, A0, lambda t, k1, k2: 0.9, 0.3)
b2 = bayraklar(ol0, gtk, A1, lambda t, k1, k2: 0.9, 0.3)
b3 = bayraklar(ol_ort, gtk, A0, lambda t, k1, k2: 0.9, 0.3)
b4 = bayraklar(ol_swap, gtk, A0, lambda t, k1, k2: 0.1, 0.3)
b5 = bayraklar(ol_swap, gtk, A0, lambda t, k1, k2: 0.5, 0.3)
for ad_, b_, bek in [("hiçbiri", b1, (0, 0, 0)), ("kamera (|T| = 12,37 piksel, pencerede)", b2, (1, 0, 0)), ("örtülme", b3, (0, 1, 0)),
                     ("benzer (takas, uzaklık 0,1 <= 0,3)", b4, (0, 0, 1)), ("takas ama farklı görünüm (0,5 > 0,3)", b5, (0, 0, 0))]:
    got = (int(b_["kamera"]), int(b_["ortulme"]), int(b_["benzer"]))
    print("   %-40s kamera %d örtülme %d benzer %d ; beklenen %s -> %s ; (|T| %.2f, kesişim %.2f)" % (
        ad_, *got, bek, "TAMAM" if got == tuple(bek) else "HATA", b_["kam"], b_["ort"]))
    assert got == tuple(bek)
# 8b. Elle örnek C sayıları
print("8b. Elle örnek C: Bhattacharyya uzaklığı, 4 kutulu histogramlar")
p_, q_, r_ = np.array([.4, .3, .2, .1], np.float32), np.array([.35, .35, .2, .1], np.float32), np.array([.1, .1, .3, .5], np.float32)
for ad_, x_, y_ in [("p ve q", p_, q_), ("p ve r", p_, r_)]:
    bc = float(np.sqrt(x_ * y_).sum())
    print("   %s: BC = %.5f ; d = sqrt(1 - BC) = %.4f ; cv2.compareHist = %.4f" % (ad_, bc, math.sqrt(1 - bc), bhatt(x_, y_)))
print("   kutu 1 = (100, 100, 140, 200), kutu 2 = (120, 100, 180, 200): kesişim = 20 * 100 = %d ; alan_1 = 4000 ; oran = %.2f" % (
    2000, 2000 / 4000))
print("   kamera: |T| = sqrt(12^2 + 3^2) = %.4f" % math.hypot(12, 3))

# 8c. Gerçek olaylar
print("8c. Test dizileri: olaylar ve nedenler")
GOR = {s: Gorunum(s) for s in TEST}
ESIK_B = {}
for s in TEST:
    ESIK_B[s] = rastgele_esik(s)
    print("   %s: 'benzer' eşiği (rastgele çift uzaklığının %%25'lik dilimi) = %.4f ; rastgele çift medyanı = %.4f" % (s[:8], *ESIK_B[s]))
OLAY = {ad: [] for ad in TAKIPCI}
toplam_ok = True
for ad in TAKIPCI:
    for s in TEST:
        iz = [(c[:, 4].astype(int), c[:, :4]) for c in CIKIS[(ad, SECILEN[ad], s)]]
        ev = olaylar(GT[s], iz)
        beklenen = SONUC[(ad, SECILEN[ad], s)]["c"]["IDSW"]
        toplam_ok &= len(ev) == beklenen
        print("   %-10s %s olay %4d ; clear() IDSW %4d ; eşit: %s" % (ad, s[:8], len(ev), beklenen, len(ev) == beklenen))
        for e in ev:
            e["seq"] = s
            e.update(bayraklar(e, GT[s], CMC[s], GOR[s], ESIK_B[s][0]))
        OLAY[ad] += ev
assert toplam_ok
NEDENLER = ["kamera", "ortulme", "benzer"]
print("\n%-10s %5s %8s %9s %7s %12s %10s | %-22s" % ("takipçi", "IDSW", "kamera", "örtülme", "benzer", "hiçbiri", "takas", "ortalama boşluk (kare)"))
SAY = {}
for ad in TAKIPCI:
    ev = OLAY[ad]
    n = len(ev)
    say = {k: sum(e[k] for e in ev) for k in NEDENLER}
    say["hic"] = sum(not any(e[k] for k in NEDENLER) for e in ev)
    say["takas"] = sum(e["takas"] for e in ev)
    say["n"] = n
    SAY[ad] = say
    bosluk = np.mean([e["t"] - e["son_t"] for e in ev])
    print("%-10s %5d %8d %9d %7d %12d %10d | %.1f (medyan %.0f)" % (ad, n, say["kamera"], say["ortulme"], say["benzer"], say["hic"], say["takas"],
                                                                bosluk, np.median([e["t"] - e["son_t"] for e in ev])))
print("\nkamera bayrağı: statik dizi (04) ile hareketli diziler (05, 11, 13), olay başına oran:")
for ad in TAKIPCI:
    for ad2, ss in (("04 statik", ["MOT17-04-FRCNN"]), ("05, 11, 13 hareketli", ["MOT17-05-FRCNN", "MOT17-11-FRCNN", "MOT17-13-FRCNN"])):
        ev = [e for e in OLAY[ad] if e["seq"] in ss]
        print("  %-10s %-20s olay %4d ; kamera %5.1f%% ; örtülme %5.1f%% ; benzer %5.1f%%" % (
            ad, ad2, len(ev), *(100 * np.mean([e[k] for e in ev]) for k in NEDENLER)))
tum = [e for ad in TAKIPCI for e in OLAY[ad]]
print("iki takipçi birlikte %d olay: örtülmeli olayların kamera ve benzer ile kesişimi: örtülme&kamera %d, örtülme&benzer %d, kamera&benzer %d, üçü %d" % (
    len(tum), sum(e["ortulme"] and e["kamera"] for e in tum), sum(e["ortulme"] and e["benzer"] for e in tum),
    sum(e["kamera"] and e["benzer"] for e in tum), sum(e["ortulme"] and e["kamera"] and e["benzer"] for e in tum)))

# Taban oranı: rastgele (kare, GT kimliği) çiftlerinde aynı bayraklar (pencere: 5 kare, olayların en kısa penceresi)
rr_ = np.random.default_rng(1)
tb = {k: [] for k in NEDENLER}
n_tb = 0
while n_tb < 3000:
    s = TEST[int(rr_.integers(len(TEST)))]
    t = int(rr_.integers(5, len(GT[s])))
    _, ids, bx = gt_kutu(GT[s], t, -1)
    if len(ids) < 2:
        continue
    j = int(rr_.integers(len(ids)))
    b = bayraklar(dict(t=t, g=int(ids[j]), son_t=t - 1, gk=bx[j], yeni_onceki=None), GT[s], CMC[s], GOR[s], ESIK_B[s][0])
    tb["kamera"].append(b["kamera"]); tb["ortulme"].append(b["ortulme"])
    n_tb += 1
print("taban oranı (3000 rastgele GT kutusu, pencere 5 kare): kamera %.1f%% ; örtülme %.1f%% ; benzer: rastgele çift için %%25 (eşiğin tanımı)" % (
    100 * np.mean(tb["kamera"]), 100 * np.mean(tb["ortulme"])))
for ad in TAKIPCI:
    print("  %-10s 'benzer' / 'takas' = %d / %d = %.1f%%" % (ad, SAY[ad]["benzer"], SAY[ad]["takas"], 100 * SAY[ad]["benzer"] / SAY[ad]["takas"]))

# ==========================================================================
baslik("9. Hata örnekleri videosu ve şekiller")
GORUNUM_AD = {"kamera": "KAMERA", "ortulme": "ORTULME", "benzer": "BENZER GORUNUM", "hic": "DIGER"}


def renk(i):
    rr = np.random.default_rng(int(i) * 7919 + 13)
    return tuple(int(v) for v in rr.integers(60, 255, 3))


def neden_ad(e):
    for k in NEDENLER:
        if e[k]:
            return k
    return "hic"


def klip_sec(ad, tohum=0):
    rr = np.random.default_rng(tohum)
    secilen = []
    for k in ("kamera", "ortulme", "benzer", "hic"):
        aday = [e for e in OLAY[ad] if neden_ad(e) == k and e["t"] >= 25 and (e["gk"][3] - e["gk"][1]) >= 70
                and e["t"] + 12 < seq_uzunluk(e["seq"])]
        if aday:
            secilen.append(aday[int(rr.integers(len(aday)))])
    return secilen


def klip_ciz(ad, e, genislik=800):
    s, t = e["seq"], e["t"]
    cik = CIKIS[(ad, SECILEN[ad], s)]
    kareler = []
    for u in range(t - 24, t + 12):
        im = cv2.imread(str(VERI / s / "img1" / ("%06d.jpg" % (u + 1))))
        olc = genislik / im.shape[1]
        im = cv2.resize(im, (genislik, int(im.shape[0] * olc)))
        for x1, y1, x2, y2, k in cik[u]:
            c = renk(k)
            p1, p2 = (int(x1 * olc), int(y1 * olc)), (int(x2 * olc), int(y2 * olc))
            cv2.rectangle(im, p1, p2, c, 1)
            cv2.putText(im, str(int(k)), (p1[0], max(p1[1] - 3, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, c, 1, cv2.LINE_AA)
        bg, _, _ = gt_kutu(GT[s], u, e["g"])
        if bg is not None:
            cv2.rectangle(im, (int(bg[0] * olc) - 2, int(bg[1] * olc) - 2), (int(bg[2] * olc) + 2, int(bg[3] * olc) + 2), (255, 255, 255), 2)
        m = "%s %s kare %d  GT %d" % (ad, s[:8], u + 1, e["g"])
        if u >= t:
            m += "  KIMLIK DEGISIMI %d -> %d (%s)" % (e["eski"], e["yeni"], GORUNUM_AD[neden_ad(e)])
        cv2.rectangle(im, (0, 0), (genislik, 22), (0, 0, 160) if u >= t else (40, 40, 40), -1)
        cv2.putText(im, m, (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        kareler.append(im)
    return kareler


yol_video = CIKTI / "0034_hata_ornekleri.mp4"
klipler = []
for ad in TAKIPCI:
    for e in klip_sec(ad):
        klipler.append((ad, e))
yaz_v = None
n_kare_v = 0
for ad, e in klipler:
    kl = klip_ciz(ad, e)
    h_, w_ = kl[0].shape[:2]
    if yaz_v is None:
        yaz_v = cv2.VideoWriter(str(yol_video), cv2.VideoWriter_fourcc(*"mp4v"), 8, (w_, h_))
        w0, h0 = w_, h_
    for im in kl:
        yaz_v.write(cv2.resize(im, (w0, h0)))
        n_kare_v += 1
    print("  klip: %-10s %s kare %4d GT %3d: %d -> %d ; neden %s ; boşluk %d kare" % (
        ad, e["seq"][:8], e["t"] + 1, e["g"], e["eski"], e["yeni"], neden_ad(e), e["t"] - e["son_t"]))
yaz_v.release()
cap = cv2.VideoCapture(str(yol_video))
print("video: %s ; yazılan kare %d ; okunan kare %d ; %d x %d ; %.2f MB" % (
    yol_video.name, n_kare_v, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), w0, h0, yol_video.stat().st_size / 1e6))
cap.release()

# Şekil 1: eşik taraması
fig, ax = plt.subplots(1, 3, figsize=(13.5, 3.8))
renkler = {"ByteTrack": "#1f77b4", "OC-SORT": "#d95f02"}
for k_, (ad_m, f_) in enumerate((("HOTA", lambda r: 100 * r["h"]["HOTA"]), ("IDF1", lambda r: 100 * r["i"]["IDF1"]),
                                 ("IDSW (1000 GT kutusu başına)", lambda r: 1000 * r["c"]["IDSW"] / (r["c"]["TP"] + r["c"]["FN"])))):
    for ad in TAKIPCI:
        ax[k_].plot(TAU, [f_(VAL[(ad, t)]) for t in TAU], "o-", color=renkler[ad], label=ad + " doğrulama")
        ax[k_].plot(TAU, [f_(TST[(ad, t)]) for t in TAU], "s--", color=renkler[ad], alpha=0.55, label=ad + " test (tanı)")
        ax[k_].plot([SECILEN[ad]], [f_(VAL[(ad, SECILEN[ad])])], "*", color="k", ms=13, zorder=5)
    ax[k_].set_xlabel("tespit eşiği tau"); ax[k_].set_title(ad_m)
ax[0].legend(fontsize=8)
fig.suptitle("Tespit eşiğinin takip metriğine etkisi (yıldız: doğrulamada HOTA'ya göre seçilen tau)")
fig.tight_layout(); fig.savefig(CIKTI / "0034_esik_taramasi.png", dpi=130); plt.close(fig)

# Şekil 2: neden dağılımı ve CVAT anahtar kare aralığı
fig, ax = plt.subplots(1, 2, figsize=(11.5, 3.9))
etk = ["kamera", "ortulme", "benzer", "hic"]
ad_tr = ["kamera hareketi", "örtülme", "benzer görünüm", "hiçbiri"]
x = np.arange(len(etk))
for j, ad in enumerate(TAKIPCI):
    v = [100 * SAY[ad][k] / SAY[ad]["n"] for k in etk]
    ax[0].bar(x + (j - 0.5) * 0.38, v, 0.38, color=renkler[ad], label="%s (n = %d)" % (ad, SAY[ad]["n"]))
    for xi, vi in zip(x, v):
        ax[0].text(xi + (j - 0.5) * 0.38, vi + 0.8, "%.0f" % vi, ha="center", fontsize=8)
ax[0].set_xticks(x); ax[0].set_xticklabels(ad_tr); ax[0].set_ylabel("kimlik değişimlerinin %'si (bayraklar çakışabilir)")
ax[0].set_title("Test dizilerinde kimlik değişimi nedenleri"); ax[0].legend(fontsize=8)
ks, ort_iou = [1, 5, 10, 25], []
for k in ks:
    m = cvat_xml_to_mot(gt_to_cvat(a05, k)[0])
    gts = {(int(r[0]), int(r[1])): r[2:6] for r in a05}
    ort_iou.append(np.mean([iou_tek(r[2:6], gts[(int(r[0]), int(r[1]))]) for r in m if (int(r[0]), int(r[1])) in gts]))
ax[1].plot(ks, ort_iou, "o-", color="#2a7")
for k, v in zip(ks, ort_iou):
    ax[1].text(k, v - 0.02, "%.3f" % v, ha="center", fontsize=8)
ax[1].set_xlabel("anahtar kare aralığı (kare)"); ax[1].set_ylabel("ara değerlenen kutu ile GT ortalama IoU")
ax[1].set_title("CVAT doğrusal ara değerleme (MOT17-05)"); ax[1].set_ylim(0.6, 1.02)
fig.tight_layout(); fig.savefig(CIKTI / "0034_neden_ve_etiket.png", dpi=130); plt.close(fig)

# Şekil 3: hata örnekleri (her nedenden bir olay, OC-SORT ya da ByteTrack)
sec3 = []
for k in ("kamera", "ortulme", "benzer", "hic"):
    for ad in TAKIPCI:
        a = [(ad, e) for ad2, e in klipler if ad2 == ad and neden_ad(e) == k]
        if a:
            sec3.append(a[0]); break
fig, ax = plt.subplots(1, len(sec3), figsize=(3.4 * len(sec3), 4.4))
for a_, (ad, e) in zip(np.atleast_1d(ax), sec3):
    s, t = e["seq"], e["t"]
    im = cv2.cvtColor(cv2.imread(str(VERI / s / "img1" / ("%06d.jpg" % (t + 1)))), cv2.COLOR_BGR2RGB)
    gk = e["gk"]; cx, cy, hh = (gk[0] + gk[2]) / 2, (gk[1] + gk[3]) / 2, gk[3] - gk[1]
    r_ = 1.6 * hh
    x0, x1, y0, y1 = int(max(cx - r_, 0)), int(min(cx + r_, im.shape[1])), int(max(cy - r_, 0)), int(min(cy + r_, im.shape[0]))
    a_.imshow(im[y0:y1, x0:x1], extent=(x0, x1, y1, y0))
    for x1_, y1_, x2_, y2_, k_ in CIKIS[(ad, SECILEN[ad], s)][t]:
        if x2_ > x0 and x1_ < x1 and y2_ > y0 and y1_ < y1:
            a_.add_patch(plt.Rectangle((x1_, y1_), x2_ - x1_, y2_ - y1_, fill=False, ec=np.array(renk(k_))[::-1] / 255, lw=1.4))
            a_.text(x1_, y1_ - 2, str(int(k_)), color=np.array(renk(k_))[::-1] / 255, fontsize=8)
    a_.add_patch(plt.Rectangle((gk[0] - 2, gk[1] - 2), gk[2] - gk[0] + 4, gk[3] - gk[1] + 4, fill=False, ec="white", lw=2, ls="--"))
    a_.set_xlim(x0, x1); a_.set_ylim(y1, y0); a_.axis("off")
    a_.set_title("%s %s kare %d\n%s: iz %d -> %d (%s)" % (ad, s[:8], t + 1, GORUNUM_AD[neden_ad(e)].lower(), e["eski"], e["yeni"],
                                                           "GT " + str(e["g"])), fontsize=8.5)
fig.tight_layout(); fig.subplots_adjust(top=0.84); fig.savefig(CIKTI / "0034_hata_ornekleri.png", dpi=130); plt.close(fig)
print("şekiller: 0034_esik_taramasi.png, 0034_neden_ve_etiket.png, 0034_hata_ornekleri.png")
print("\ntoplam süre %.1f sn" % (time.time() - T_BAS))
