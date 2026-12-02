"""Ders 0014 — Tespit değerlendirmesi: IoU, NMS, mAP.

Bölümler:
  1. Kutu gösterimleri ve dönüşümler (torchvision.ops.box_convert ile karşılaştırma)
  2. IoU, GIoU, DIoU, CIoU: elle örnek, matris hesabı, kayıplar, gradyan (torchvision.ops ile)
  3. NMS: açgözlü, sınıf bazlı, Soft-NMS; elle örnek ve torchvision.ops.nms / batched_nms ile
  4. mAP elle örnek: TP/FP eşleme, 101 noktalı AP, crowd bölgesi (pycocotools ile)
  5. COCO val2017 alt kümesi (500 görüntü): YOLO11n çıktısı, kendi sonişlem, mAP sıfırdan ve pycocotools
  6. Değerlendirme ayarlarının etkisi: güven eşiği, maxDets, crowd, alan alanı, NMS türü
  7. Video: MOT17-09 kareleri, kare bazlı değerlendirme ve güven eşiği seçimi

Değerlendirici arayüzü (Ders 0016 da aynı arayüzü kullanır):
  coco_degerlendir(gt, tespitler, img_ids=None, kat_ids=None) -> dict
    gt        : COCO "instances" sözlüğü ya da JSON dosya yolu
    tespitler : [{"image_id", "category_id", "bbox": [x, y, w, h], "score"}, ...]
    döner     : {"stats": 12 sayı (pycocotools sırası), "precision": (T,R,K,A,M), "recall": (T,K,A,M), ...}

Çalıştırma (GPU kuralı):
  asama-5/.venv-gpu/Scripts/python.exe araclar/gpu_calistir.py asama-5/.venv-gpu/Scripts/python.exe -u asama-5/kod/0014_tespit_degerlendirme.py
"""
import contextlib
import copy
import io
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

KOK = Path(__file__).resolve().parents[1]           # asama-5
COCO_GT = KOK / "veri" / "coco" / "annotations" / "instances_val2017.json"
COCO_GORUNTU = KOK / "veri" / "coco" / "val2017"
MOT_DIZIN = KOK / "veri" / "MOT17" / "train" / "MOT17-09-FRCNN"
AGIRLIK = KOK / "agirlik" / "ultralytics" / "yolo11n.pt"
CIKTI = KOK / "kod" / "cikti"

# ----------------------------------------------------------------------------------------------
# 1. Kutu gösterimleri
# ----------------------------------------------------------------------------------------------

def xyxy_xywh(b):
    """(x1, y1, x2, y2) -> (x1, y1, w, h): COCO JSON biçimi."""
    return torch.stack([b[..., 0], b[..., 1], b[..., 2] - b[..., 0], b[..., 3] - b[..., 1]], -1)


def xywh_xyxy(b):
    return torch.stack([b[..., 0], b[..., 1], b[..., 0] + b[..., 2], b[..., 1] + b[..., 3]], -1)


def xyxy_cxcywh(b):
    """(x1, y1, x2, y2) -> (cx, cy, w, h): YOLO ve DETR çıktısı."""
    return torch.stack([(b[..., 0] + b[..., 2]) / 2, (b[..., 1] + b[..., 3]) / 2,
                        b[..., 2] - b[..., 0], b[..., 3] - b[..., 1]], -1)


def cxcywh_xyxy(b):
    return torch.stack([b[..., 0] - b[..., 2] / 2, b[..., 1] - b[..., 3] / 2,
                        b[..., 0] + b[..., 2] / 2, b[..., 1] + b[..., 3] / 2], -1)


def alan(b):
    """xyxy kutunun alanı."""
    return (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])

# ----------------------------------------------------------------------------------------------
# 2. IoU ailesi (xyxy, matris: a (N,4), b (M,4) -> (N,M))
# ----------------------------------------------------------------------------------------------

def kesisim_birlesim(a, b):
    lt = torch.max(a[:, None, :2], b[None, :, :2])      # kesişimin sol üst köşesi
    rb = torch.min(a[:, None, 2:], b[None, :, 2:])      # kesişimin sağ alt köşesi
    wh = (rb - lt).clamp(min=0)                         # örtüşme yoksa genişlik 0
    kes = wh[..., 0] * wh[..., 1]
    bir = alan(a)[:, None] + alan(b)[None, :] - kes     # |A ∪ B| = |A| + |B| - |A ∩ B|
    return kes, bir


def iou(a, b):
    kes, bir = kesisim_birlesim(a, b)
    return kes / bir


def kapsayan(a, b):
    """En küçük kapsayan kutunun genişlik ve yüksekliği (N,M,2)."""
    lt = torch.min(a[:, None, :2], b[None, :, :2])
    rb = torch.max(a[:, None, 2:], b[None, :, 2:])
    return (rb - lt).clamp(min=0)


def giou(a, b):
    kes, bir = kesisim_birlesim(a, b)
    wh = kapsayan(a, b)
    c = wh[..., 0] * wh[..., 1]                         # |C|
    return kes / bir - (c - bir) / c


def diou(a, b, eps=1e-7):
    kes, bir = kesisim_birlesim(a, b)
    wh = kapsayan(a, b)
    c2 = wh[..., 0] ** 2 + wh[..., 1] ** 2 + eps         # kapsayan kutunun köşegeni²
    ca, cb = xyxy_cxcywh(a), xyxy_cxcywh(b)
    rho2 = (ca[:, None, 0] - cb[None, :, 0]) ** 2 + (ca[:, None, 1] - cb[None, :, 1]) ** 2
    return kes / bir - rho2 / c2


def ciou(a, b, eps=1e-7):
    kes, bir = kesisim_birlesim(a, b)
    i = kes / bir
    wa, ha = a[:, 2] - a[:, 0], a[:, 3] - a[:, 1]
    wb, hb = b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]
    v = (4 / math.pi ** 2) * (torch.atan(wa / ha)[:, None] - torch.atan(wb / hb)[None, :]) ** 2
    with torch.no_grad():                               # torchvision ve CIoU makalesi: alfa sabit
        alfa = v / (1 - i + v + eps)
    return diou(a, b, eps) - alfa * v

# ----------------------------------------------------------------------------------------------
# 3. NMS (NumPy, float64; kutular xyxy)
# ----------------------------------------------------------------------------------------------

def iou_bire_cok(k, K):
    """Tek kutu k (4,) ile kutular K (n,4) arasındaki IoU."""
    w = np.clip(np.minimum(k[2], K[:, 2]) - np.maximum(k[0], K[:, 0]), 0, None)
    h = np.clip(np.minimum(k[3], K[:, 3]) - np.maximum(k[1], K[:, 1]), 0, None)
    kes = w * h
    return kes / ((k[2] - k[0]) * (k[3] - k[1]) + (K[:, 2] - K[:, 0]) * (K[:, 3] - K[:, 1]) - kes)


def nms_acgozlu(kutular, skorlar, esik):
    """Açgözlü NMS: en yüksek skoru tut, IoU > esik olanları sil, tekrarla. Tutulan indisler."""
    sira = np.argsort(-skorlar, kind="stable")
    tut = []
    while sira.size:
        i = sira[0]
        tut.append(i)
        kalan = sira[1:]
        o = iou_bire_cok(kutular[i], kutular[kalan])
        sira = kalan[o <= esik]                         # torchvision kuralı: IoU > esik silinir
    return np.array(tut, dtype=np.int64)


def nms_sinif_bazli(kutular, skorlar, siniflar, esik):
    """Her sınıfta ayrı NMS (döngü). Sonuç skora göre sıralı."""
    tut = []
    for c in np.unique(siniflar):
        idx = np.nonzero(siniflar == c)[0]
        tut.append(idx[nms_acgozlu(kutular[idx], skorlar[idx], esik)])
    tut = np.concatenate(tut) if tut else np.zeros(0, np.int64)
    return tut[np.argsort(-skorlar[tut], kind="stable")]


def nms_kaydirma(kutular, skorlar, siniflar, esik, max_wh=7680.0):
    """Sınıf bazlı NMS, kaydırma hilesi: her sınıfı ayrı bölgeye taşı, tek NMS çalıştır."""
    kay = kutular + (siniflar.astype(np.float64) * max_wh)[:, None]
    return nms_acgozlu(kay, skorlar, esik)


def soft_nms(kutular, skorlar, yontem="gauss", sigma=0.5, nt=0.3, skor_esik=0.001):
    """Soft-NMS (Bodla ve ark. 2017, Algoritma 1). Silmek yerine skoru düşürür.
    yontem: 'dogrusal' f = 1 - IoU (IoU >= nt ise), 'gauss' f = exp(-IoU²/sigma), 'sert' f = 0 (IoU > nt ise).
    Döner: (tutulan indisler, yeni skorlar), yeni skora göre azalan sırada."""
    sira = np.argsort(-skorlar, kind="stable")          # eşit skorda ilk gelen seçilsin
    b, s, idx = kutular[sira].copy(), skorlar[sira].astype(np.float64).copy(), sira.copy()
    tut, yeni = [], []
    while s.size:
        m = int(np.argmax(s))
        tut.append(idx[m]); yeni.append(s[m])
        M = b[m]
        b, s, idx = np.delete(b, m, 0), np.delete(s, m), np.delete(idx, m)
        if not s.size:
            break
        o = iou_bire_cok(M, b)
        if yontem == "dogrusal":
            f = np.where(o >= nt, 1.0 - o, 1.0)
        elif yontem == "gauss":
            f = np.exp(-(o * o) / sigma)
        else:
            f = np.where(o > nt, 0.0, 1.0)
        s = s * f
        k = s > skor_esik
        b, s, idx = b[k], s[k], idx[k]
    tut, yeni = np.array(tut, dtype=np.int64), np.array(yeni)
    o = np.argsort(-yeni, kind="stable")
    return tut[o], yeni[o]

# ----------------------------------------------------------------------------------------------
# 4. COCO değerlendiricisi (sıfırdan, yalnız NumPy)
# ----------------------------------------------------------------------------------------------

IOU_ESIKLERI = np.linspace(.5, 0.95, int(np.round((0.95 - .5) / .05)) + 1, endpoint=True)
GERI_CAGIRMA_ESIKLERI = np.linspace(.0, 1.00, int(np.round((1.00 - .0) / .01)) + 1, endpoint=True)
ALANLAR = [("all", 0.0, 1e10), ("small", 0.0, 32.0 ** 2), ("medium", 32.0 ** 2, 96.0 ** 2),
           ("large", 96.0 ** 2, 1e10)]
MAKS_TESPIT = (1, 10, 100)


def coco_bbox_iou(d, g, crowd):
    """d (D,4), g (G,4): xywh. crowd (G,) bool. Döner (D,G).
    Kalabalık (crowd) gerçek kutuda payda birleşim değil, tespitin kendi alanıdır."""
    w = np.minimum((d[:, 2] + d[:, 0])[:, None], (g[:, 2] + g[:, 0])[None]) - np.maximum(d[:, None, 0], g[None, :, 0])
    h = np.minimum((d[:, 3] + d[:, 1])[:, None], (g[:, 3] + g[:, 1])[None]) - np.maximum(d[:, None, 1], g[None, :, 1])
    kes = w * h
    da, ga = d[:, 2] * d[:, 3], g[:, 2] * g[:, 3]
    u = np.where(crowd[None, :], da[:, None], da[:, None] + ga[None, :] - kes)
    with np.errstate(divide="ignore", invalid="ignore"):
        o = np.where((w > 0) & (h > 0), kes / u, 0.0)
    return o


def _eslestir(ious, g_ign, crowd, esikler):
    """Bir görüntü, bir sınıf, bir alan aralığı için açgözlü eşleme.
    ious (D,G): tespitler skora göre azalan, gerçek kutular yok sayılmayan önce.
    Döner: dt_esles (T,D) bool, dt_yok (T,D) bool, gt_esles_skor indisleri (T,G) (-1: eşleşmedi)."""
    T, (D, G) = len(esikler), ious.shape
    gt_dolu = np.zeros((T, G), bool)
    dt_esles = np.zeros((T, D), bool)
    dt_yok = np.zeros((T, D), bool)
    gt_kim = -np.ones((T, G), np.int64)
    if D == 0 or G == 0:
        return dt_esles, dt_yok, gt_kim
    esik = np.minimum(esikler, 1 - 1e-10)[:, None]      # (T,1); 1.0 eşiği de eşleşebilsin
    en_iyi = ious.max(1)
    for d in range(D):                                  # tespitler skor sırasıyla
        if en_iyi[d] < esik.min():                       # hiçbir eşikte eşleşemez: atla
            continue
        # aday: IoU >= eşik ve (crowd ya da henüz eşleşmemiş). crowd birden çok tespit alabilir.
        uygun = ~(gt_dolu & ~crowd[None, :]) & (ious[d][None, :] >= esik)   # (T,G)
        for grup in (~g_ign, g_ign):                    # önce yok sayılmayanlar, sonra yok sayılanlar
            aday = uygun & grup[None, :] & ~dt_esles[:, d:d + 1]
            v = np.where(aday, ious[d][None, :], -1.0)
            enb = v.max(1)
            son = G - 1 - np.argmax(v[:, ::-1] == enb[:, None], axis=1)  # eşit IoU'da sonuncu
            for t in np.nonzero(enb >= 0)[0]:
                m = son[t]
                dt_esles[t, d] = True
                dt_yok[t, d] = g_ign[m]                 # yok sayılan GT ile eşleşen tespit sayılmaz
                gt_dolu[t, m] = True
                gt_kim[t, m] = d
    return dt_esles, dt_yok, gt_kim


def coco_degerlendir(gt, tespitler, img_ids=None, kat_ids=None, iou_esikleri=IOU_ESIKLERI,
                     maks_tespit=MAKS_TESPIT, alanlar=ALANLAR, ayrinti=False):
    """COCO bbox değerlendirmesi, pycocotools.cocoeval.COCOeval ile aynı kurallar."""
    if isinstance(gt, (str, Path)):
        gt = json.loads(Path(gt).read_text())
    img_ids = sorted({im["id"] for im in gt["images"]} if img_ids is None else set(img_ids))
    kat_ids = sorted({c["id"] for c in gt["categories"]} if kat_ids is None else set(kat_ids))
    img_kume, kat_kume = set(img_ids), set(kat_ids)
    maks_tespit = sorted(maks_tespit)

    gts, dts = defaultdict(list), defaultdict(list)
    for a in gt["annotations"]:
        if a["image_id"] in img_kume and a["category_id"] in kat_kume:
            gts[a["image_id"], a["category_id"]].append(a)
    for t in tespitler:
        if t["image_id"] in img_kume and t["category_id"] in kat_kume:
            dts[t["image_id"], t["category_id"]].append(t)

    T, R, K, A, M = len(iou_esikleri), len(GERI_CAGIRMA_ESIKLERI), len(kat_ids), len(alanlar), len(maks_tespit)
    kayit = {}                                          # (img, kat, alan) -> sözlük
    for (i, c) in set(gts) | set(dts):
        g, d = gts[i, c], dts[i, c]
        sira = np.argsort([-x["score"] for x in d], kind="mergesort")[:maks_tespit[-1]]
        d = [d[j] for j in sira]
        dk = np.array([x["bbox"] for x in d], np.float64).reshape(-1, 4)
        gk = np.array([x["bbox"] for x in g], np.float64).reshape(-1, 4)
        crowd = np.array([bool(x.get("iscrowd", 0)) for x in g], bool)
        ious = coco_bbox_iou(dk, gk, crowd) if len(d) and len(g) else np.zeros((len(d), len(g)))
        skor = np.array([x["score"] for x in d], np.float64)
        d_alan = dk[:, 2] * dk[:, 3]
        g_alan = np.array([x["area"] for x in g], np.float64)   # GT'de JSON'daki "area" alanı
        for ai, (_, lo, hi) in enumerate(alanlar):
            g_ign = crowd | (g_alan < lo) | (g_alan > hi)
            gsira = np.argsort(g_ign.astype(np.int64), kind="mergesort")
            dm, dy, gk_kim = _eslestir(ious[:, gsira], g_ign[gsira], crowd[gsira], iou_esikleri)
            d_disari = (d_alan < lo) | (d_alan > hi)
            dy = dy | (~dm & d_disari[None, :])          # eşleşmeyen ve aralık dışı tespit sayılmaz
            kayit[i, c, ai] = dict(skor=skor, dm=dm, dy=dy, g_ign=g_ign[gsira],
                                   gt_kim=gk_kim, gt_ann=[g[j] for j in gsira])

    precision = -np.ones((T, R, K, A, M))
    recall = -np.ones((T, K, A, M))
    for k, c in enumerate(kat_ids):
        for ai in range(A):
            E = [kayit[i, c, ai] for i in img_ids if (i, c, ai) in kayit]
            if not E:
                continue
            for mi, md in enumerate(maks_tespit):
                skor = np.concatenate([e["skor"][:md] for e in E])
                sira = np.argsort(-skor, kind="mergesort")
                dm = np.concatenate([e["dm"][:, :md] for e in E], axis=1)[:, sira]
                dy = np.concatenate([e["dy"][:, :md] for e in E], axis=1)[:, sira]
                npig = int(np.count_nonzero(np.concatenate([e["g_ign"] for e in E]) == 0))
                if npig == 0:
                    continue
                tp = np.cumsum(dm & ~dy, axis=1).astype(float)
                fp = np.cumsum(~dm & ~dy, axis=1).astype(float)
                for t in range(T):
                    nd = tp.shape[1]
                    rc = tp[t] / npig
                    pr = tp[t] / (fp[t] + tp[t] + np.spacing(1))
                    recall[t, k, ai, mi] = rc[-1] if nd else 0
                    pr = np.maximum.accumulate(pr[::-1])[::-1] if nd else pr   # sağdan en büyük: zarf
                    ix = np.searchsorted(rc, GERI_CAGIRMA_ESIKLERI, side="left")
                    q = np.zeros(R)
                    gecerli = ix < nd
                    q[gecerli] = pr[ix[gecerli]]
                    precision[t, :, k, ai, mi] = q

    def ozet(ap, iou_esik=None, alan_adi="all", md=100):
        a = [n for n, (ad, _, _) in enumerate(alanlar) if ad == alan_adi]
        m = [n for n, x in enumerate(maks_tespit) if x == md]
        s = precision if ap else recall
        if iou_esik is not None:
            s = s[np.where(np.isclose(iou_esikleri, iou_esik))[0]]
        s = s[..., a, m] if ap else s[:, :, a, m]
        return float(np.mean(s[s > -1])) if np.any(s > -1) else -1.0

    stats = np.array([ozet(1), ozet(1, .5), ozet(1, .75), ozet(1, None, "small"), ozet(1, None, "medium"),
                      ozet(1, None, "large"), ozet(0, md=maks_tespit[0]), ozet(0, md=maks_tespit[1]),
                      ozet(0, md=maks_tespit[2]), ozet(0, None, "small"), ozet(0, None, "medium"),
                      ozet(0, None, "large")]) if M == 3 else None
    sonuc = dict(stats=stats, precision=precision, recall=recall, kat_ids=kat_ids, img_ids=img_ids, ozet=ozet)
    if ayrinti:
        sonuc["kayit"] = kayit
    return sonuc


OZET_ADLARI = ["AP @[.50:.95] all  100", "AP @.50       all  100", "AP @.75       all  100",
               "AP @[.50:.95] small 100", "AP @[.50:.95] medium 100", "AP @[.50:.95] large 100",
               "AR @[.50:.95] all    1", "AR @[.50:.95] all   10", "AR @[.50:.95] all  100",
               "AR @[.50:.95] small 100", "AR @[.50:.95] medium 100", "AR @[.50:.95] large 100"]


def pycoco(gt_dict, tespitler, img_ids=None, kat_ids=None):
    """Aynı girdiyle pycocotools; çıktısını sustur. Döner COCOeval nesnesi."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    with contextlib.redirect_stdout(io.StringIO()):
        g = COCO()
        g.dataset = copy.deepcopy(gt_dict)
        g.createIndex()
        d = g.loadRes(copy.deepcopy(tespitler)) if tespitler else COCO()
        e = COCOeval(g, d, "bbox")
        if img_ids is not None:
            e.params.imgIds = sorted(img_ids)
        if kat_ids is not None:
            e.params.catIds = sorted(kat_ids)
        e.evaluate(); e.accumulate(); e.summarize()
    return e

# ----------------------------------------------------------------------------------------------
# 5. YOLO11n: ön işlem, ham çıktı, sonişlem
# ----------------------------------------------------------------------------------------------

def letterbox(img, boyut=640):
    """Oranı koruyarak boyutla, 114 griyle ortala (Ultralytics LetterBox ile aynı yuvarlama)."""
    import cv2
    h, w = img.shape[:2]
    r = min(boyut / h, boyut / w)
    yw, yh = int(round(w * r)), int(round(h * r))
    dw, dh = (boyut - yw) / 2, (boyut - yh) / 2
    if (w, h) != (yw, yh):
        img = cv2.resize(img, (yw, yh), interpolation=cv2.INTER_LINEAR)
    ust, alt = int(round(dh - 0.1)), int(round(dh + 0.1))
    sol, sag = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(img, ust, alt, sol, sag, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return img, r, sol, ust


def adaylar(ham, guven=0.001, max_nms=30000):
    """Ham çıktı (84, 8400): 4 kutu (cxcywh) + 80 sınıf olasılığı. Çok etiketli aday listesi.
    Döner: kutular xyxy (n,4), skor (n,), sınıf (n,). Ultralytics non_max_suppression ile aynı süzme."""
    ham = ham.T                                          # (8400, 84)
    kutu = cxcywh_xyxy(ham[:, :4])
    sinif_skor = ham[:, 4:]
    i, j = torch.where(sinif_skor > guven)               # bir kutu birden çok sınıfa aday olabilir
    k, s, c = kutu[i], sinif_skor[i, j], j
    if s.numel() > max_nms:
        o = s.argsort(descending=True)[:max_nms]
        k, s, c = k[o], s[o], c[o]
    return k, s, c


def yolo_calistir(goruntu_yollari, cihaz):
    """Her görüntü için (adaylar, ölçek bilgisi, ham çıktı süresi) döndürür."""
    import cv2
    from ultralytics import YOLO
    model = YOLO(str(AGIRLIK)).model.to(cihaz).eval()
    sonuc = []
    with torch.no_grad():
        for yol in goruntu_yollari:
            bgr = cv2.imread(str(yol))
            lb, r, sol, ust = letterbox(bgr)
            x = torch.from_numpy(lb[:, :, ::-1].copy()).permute(2, 0, 1).float().div(255)[None].to(cihaz)
            ham = model(x)[0][0]                         # (84, 8400)
            k, s, c = adaylar(ham)
            sonuc.append(dict(k=k.cpu().double(), s=s.cpu().double(), c=c.cpu(), r=r, sol=sol, ust=ust,
                              h=bgr.shape[0], w=bgr.shape[1], ham=ham if len(sonuc) < 20 else None))
    return sonuc


def geri_olcekle(k, a):
    """Letterbox koordinatından özgün görüntüye; görüntü sınırına kırp."""
    k = k.clone()
    k[:, [0, 2]] = ((k[:, [0, 2]] - a["sol"]) / a["r"]).clamp(0, a["w"])
    k[:, [1, 3]] = ((k[:, [1, 3]] - a["ust"]) / a["r"]).clamp(0, a["h"])
    return k


def tespitlere_cevir(img_id, k, s, c, kat_esle):
    xywh = xyxy_xywh(k).tolist()
    return [{"image_id": img_id, "category_id": int(kat_esle[int(ci)]), "bbox": [float(v) for v in b],
             "score": float(si)} for b, si, ci in zip(xywh, s.tolist(), c.tolist())]


def sonislem(a, yontem="nms", esik=0.7, max_det=300, guven=0.001, sinif_bagimsiz=False):
    """Bir görüntünün adaylarına NMS uygula, en çok max_det tespit bırak."""
    import torchvision
    k, s, c = a["k"], a["s"], a["c"]
    if guven > 0.001:
        m = s > guven
        k, s, c = k[m], s[m], c[m]
    if yontem == "nms":
        grup = torch.zeros_like(c) if sinif_bagimsiz else c
        tut = torchvision.ops.batched_nms(k, s, grup, esik)[:max_det]
        return k[tut], s[tut], c[tut]
    kn, sn, cn = k.numpy(), s.numpy(), c.numpy()
    tk, ts, tc = [], [], []
    for sinif in np.unique(cn):
        idx = np.nonzero(cn == sinif)[0]
        t, yeni = soft_nms(kn[idx], sn[idx], yontem=yontem, sigma=0.5, nt=esik)
        tk.append(kn[idx[t]]); ts.append(yeni); tc.append(cn[idx[t]])
    if not tk:
        return k[:0], s[:0], c[:0]
    tk, ts, tc = np.concatenate(tk), np.concatenate(ts), np.concatenate(tc)
    o = np.argsort(-ts, kind="stable")[:max_det]
    return torch.from_numpy(tk[o]), torch.from_numpy(ts[o]), torch.from_numpy(tc[o])

# ----------------------------------------------------------------------------------------------
# Ana akış
# ----------------------------------------------------------------------------------------------

def bolum(ad):
    print(f"\n=== {ad} ===")


def main():
    import torchvision
    from torchvision import ops
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    cihaz = "cuda" if torch.cuda.is_available() else "cpu"
    import pycocotools, ultralytics
    from importlib.metadata import version
    print(f"torch {torch.__version__}, torchvision {torchvision.__version__}, pycocotools {version('pycocotools')}, "
          f"ultralytics {ultralytics.__version__}, cihaz {cihaz}")
    t_bas = time.time()

    # ------------------------------------------------------------------ 1
    bolum("1. Kutu gösterimleri")
    k = torch.tensor([[10.0, 20.0, 50.0, 80.0]], dtype=torch.float64)
    print("xyxy   ", k.tolist()[0])
    print("xywh   ", xyxy_xywh(k).tolist()[0])
    print("cxcywh ", xyxy_cxcywh(k).tolist()[0])
    rk = torch.rand(10000, 4, dtype=torch.float64) * 500
    rk = torch.cat([rk[:, :2], rk[:, :2] + 1 + rk[:, 2:]], 1)          # geçerli xyxy
    f1 = (xywh_xyxy(xyxy_xywh(rk)) - rk).abs().max().item()
    f2 = (cxcywh_xyxy(xyxy_cxcywh(rk)) - rk).abs().max().item()
    f3 = (xyxy_cxcywh(rk) - ops.box_convert(rk, "xyxy", "cxcywh")).abs().max().item()
    f4 = (xyxy_xywh(rk) - ops.box_convert(rk, "xyxy", "xywh")).abs().max().item()
    print(f"gidiş-dönüş farkı xywh {f1:.1e}, cxcywh {f2:.1e}; box_convert farkı cxcywh {f3:.1e}, xywh {f4:.1e}")
    print(f"eşik 1e-12: {'GEÇTİ' if max(f1, f2, f3, f4) < 1e-12 else 'KALDI'}")

    # ------------------------------------------------------------------ 2
    bolum("2. IoU, GIoU, DIoU, CIoU")
    A = torch.tensor([[0.0, 0.0, 4.0, 4.0]], dtype=torch.float64)
    B = torch.tensor([[2.0, 1.0, 8.0, 5.0]], dtype=torch.float64)
    kes, bir = kesisim_birlesim(A, B)
    print(f"elle örnek: kesişim {kes.item():.6f}, birleşim {bir.item():.6f}")
    for ad, f in [("IoU", iou), ("GIoU", giou), ("DIoU", lambda a, b: diou(a, b, 0.0)),
                  ("CIoU", lambda a, b: ciou(a, b, 0.0))]:
        print(f"  {ad:<5} {f(A, B).item():.6f}")
    v = (4 / math.pi ** 2) * (math.atan(6 / 4) - math.atan(1.0)) ** 2
    print(f"  v = {v:.6f}, alfa = {v / (1 - 6 / 34 + v):.6f}")

    P = torch.rand(400, 4, dtype=torch.float64) * 300
    P = torch.cat([P[:, :2], P[:, :2] + 5 + P[:, 2:] / 3], 1)
    G = torch.rand(300, 4, dtype=torch.float64) * 300
    G = torch.cat([G[:, :2], G[:, :2] + 5 + G[:, 2:] / 3], 1)
    farklar = {
        "IoU": (iou(P, G) - ops.box_iou(P, G)).abs().max().item(),
        "GIoU": (giou(P, G) - ops.generalized_box_iou(P, G)).abs().max().item(),
        "DIoU": (diou(P, G) - ops.distance_box_iou(P, G)).abs().max().item(),
        "CIoU": (ciou(P, G) - ops.complete_box_iou(P, G)).abs().max().item(),
    }
    print("matris (400x300) torchvision.ops farkı: " + ", ".join(f"{a} {b:.1e}" for a, b in farklar.items()))
    print(f"eşik 1e-12: {'GEÇTİ' if max(farklar.values()) < 1e-12 else 'KALDI'}")
    i = torch.arange(300)
    Pp, Gp = P[:300], G
    kayip_fark = {
        "GIoU": (1 - giou(Pp, Gp)[i, i] - ops.generalized_box_iou_loss(Pp, Gp)).abs().max().item(),
        "DIoU": (1 - diou(Pp, Gp)[i, i] - ops.distance_box_iou_loss(Pp, Gp)).abs().max().item(),
        "CIoU": (1 - ciou(Pp, Gp)[i, i] - ops.complete_box_iou_loss(Pp, Gp)).abs().max().item(),
    }
    print("kayıp = 1 - ölçü, torchvision kayıplarıyla fark: " + ", ".join(f"{a} {b:.1e}" for a, b in kayip_fark.items()))
    print(f"eşik 1e-6 (torchvision kayıpta birleşime de eps ekler): {'GEÇTİ' if max(kayip_fark.values()) < 1e-6 else 'KALDI'}")
    print(f"aralık: IoU [{iou(P, G).min():.3f}, {iou(P, G).max():.3f}], GIoU [{giou(P, G).min():.3f}, "
          f"{giou(P, G).max():.3f}], DIoU [{diou(P, G).min():.3f}, {diou(P, G).max():.3f}]")

    # gradyan: örtüşmeyen kutuda IoU kaybı türev vermez, GIoU verir
    gt = torch.tensor([[0.0, 0.0, 4.0, 4.0]], dtype=torch.float64)
    print("kutu x ekseninde kayıyor (gt [0,0,4,4], tahmin [d,0,d+4,4]); kayıp ve dL/dd:")
    print("   d     1-IoU  dIoU   1-GIoU dGIoU  1-DIoU dDIoU  1-CIoU dCIoU")
    egriler = defaultdict(list)
    ds = np.linspace(-10, 10, 401)
    for d in ds:
        satir = []
        for ad, f in [("IoU", iou), ("GIoU", giou), ("DIoU", diou), ("CIoU", ciou)]:
            dd = torch.tensor(float(d), dtype=torch.float64, requires_grad=True)
            p = torch.stack([dd, torch.zeros_like(dd), dd + 4, 4 + torch.zeros_like(dd)])[None]
            L = 1 - f(p, gt)[0, 0]
            L.backward()
            egriler[ad].append((L.item(), dd.grad.item()))
            satir += [L.item(), dd.grad.item()]
        if np.isclose([-8.0, -4.0, -2.0, 0.0, 2.0, 6.0], d).any():
            print(f"{d:5.1f}  " + "  ".join(f"{satir[2 * j]:.3f} {satir[2 * j + 1]:+.3f}" for j in range(4)))

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for ad, renk in [("IoU", "C0"), ("GIoU", "C1"), ("DIoU", "C2"), ("CIoU", "C3")]:
        L = np.array(egriler[ad])
        ax[0].plot(ds, L[:, 0], color=renk, label=f"1 - {ad}", ls="--" if ad == "CIoU" else "-")
        ax[1].plot(ds, L[:, 1], color=renk, label=ad, ls="--" if ad == "CIoU" else "-")
    ax[0].set_xlabel("kaydırma d (gt: [0,0,4,4], tahmin: [d,0,d+4,4])"); ax[0].set_ylabel("kayıp")
    ax[1].set_xlabel("kaydırma d"); ax[1].set_ylabel("dL / dd")
    for a in ax:
        a.axvspan(-10, -4, color="0.9"); a.axvspan(4, 10, color="0.9"); a.grid(alpha=.3); a.legend(fontsize=8)
    ax[0].set_title("Kayıp (gri: örtüşme yok)"); ax[1].set_title("Gradyan (IoU: örtüşme yoksa 0)")
    fig.tight_layout(); fig.savefig(CIKTI / "0014_iou_kayiplari.png", dpi=120); plt.close(fig)

    # ------------------------------------------------------------------ 3
    bolum("3. NMS")
    kt = np.array([[0, 0, 10, 10], [1, 0, 11, 10], [5, 0, 15, 10], [20, 0, 30, 10]], np.float64)
    sk = np.array([0.9, 0.8, 0.7, 0.6])
    print("elle örnek IoU(b1,b2) {:.6f}, IoU(b1,b3) {:.6f}, IoU(b2,b3) {:.6f}".format(
        *iou_bire_cok(kt[0], kt[1:3]), iou_bire_cok(kt[1], kt[2:3])[0]))
    print("açgözlü NMS (0.5) tutulan:", (nms_acgozlu(kt, sk, 0.5) + 1).tolist())
    for y in ("gauss", "dogrusal"):
        t, s = soft_nms(kt, sk, yontem=y, sigma=0.5, nt=0.3, skor_esik=0.0)
        print(f"Soft-NMS {y:<8}: " + ", ".join(f"b{a + 1} {b:.6f}" for a, b in zip(t, s)))

    # rastgele kutularda torchvision ile birebir
    ayni = 0
    for deneme in range(20):
        n = 2000
        m = rng.uniform(0, 400, (n, 2)); wh = rng.uniform(10, 80, (n, 2))
        kk = np.concatenate([m, m + wh], 1); ss = rng.uniform(0, 1, n); cc = rng.integers(0, 5, n)
        tv = ops.nms(torch.from_numpy(kk), torch.from_numpy(ss), 0.5).numpy()
        tvb = ops.batched_nms(torch.from_numpy(kk), torch.from_numpy(ss), torch.from_numpy(cc), 0.5).numpy()
        sert, _ = soft_nms(kk, ss, yontem="sert", nt=0.5, skor_esik=0.0)
        ayni += (np.array_equal(nms_acgozlu(kk, ss, 0.5), tv) and np.array_equal(nms_sinif_bazli(kk, ss, cc, 0.5), tvb)
                 and np.array_equal(nms_kaydirma(kk, ss, cc, 0.5), tvb) and np.array_equal(sert, tv))
    print(f"20 rastgele küme (2000 kutu, 5 sınıf): nms, batched_nms (döngü ve kaydırma), Soft-NMS 'sert' "
          f"aynı indisler: {ayni}/20 -> {'GEÇTİ' if ayni == 20 else 'KALDI'}")

    # gecikme
    print("NMS süresi (ms, n kutu, tek sınıf, IoU eşiği 0.7; torchvision 20, NumPy 3 tekrarın ortancası):")
    def sure(f, tekrar=20):
        z = []
        for _ in range(tekrar):
            if cihaz == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter(); f()
            if cihaz == "cuda":
                torch.cuda.synchronize()
            z.append(time.perf_counter() - t0)
        return 1000 * float(np.median(z))
    for n in (1000, 5000, 20000):
        m = rng.uniform(0, 640, (n, 2)); wh = rng.uniform(5, 120, (n, 2))
        kk = np.concatenate([m, m + wh], 1); ss = rng.uniform(0, 1, n)
        kt_c, st_c = torch.from_numpy(kk).float(), torch.from_numpy(ss).float()
        kt_g, st_g = kt_c.to(cihaz), st_c.to(cihaz)
        tut = len(ops.nms(kt_c, st_c, 0.7))
        print(f"  n={n:>5}: tutulan {tut:>5}; NumPy (bu ders) {sure(lambda: nms_acgozlu(kk, ss, 0.7), 3):8.2f}, "
              f"torchvision CPU {sure(lambda: ops.nms(kt_c, st_c, 0.7)):7.2f}, "
              f"torchvision {cihaz} {sure(lambda: ops.nms(kt_g, st_g, 0.7)):6.2f}")

    # ------------------------------------------------------------------ 4
    bolum("4. mAP elle örnek")
    def kutu_xywh(x1, y1, x2, y2):
        return [float(x1), float(y1), float(x2 - x1), float(y2 - y1)]
    el_gt = {"images": [{"id": 1}, {"id": 2}], "categories": [{"id": 1, "name": "nesne"}], "annotations": [
        {"id": 1, "image_id": 1, "category_id": 1, "bbox": kutu_xywh(0, 0, 100, 100), "area": 10000.0, "iscrowd": 0},
        {"id": 2, "image_id": 1, "category_id": 1, "bbox": kutu_xywh(200, 0, 300, 100), "area": 10000.0, "iscrowd": 0},
        {"id": 3, "image_id": 2, "category_id": 1, "bbox": kutu_xywh(0, 0, 100, 100), "area": 10000.0, "iscrowd": 0}]}
    el_dt = [
        {"image_id": 1, "category_id": 1, "bbox": kutu_xywh(0, 0, 100, 82), "score": 0.9},     # d1
        {"image_id": 2, "category_id": 1, "bbox": kutu_xywh(0, 0, 100, 62), "score": 0.8},     # d2
        {"image_id": 1, "category_id": 1, "bbox": kutu_xywh(0, 0, 100, 57), "score": 0.7},     # d3
        {"image_id": 1, "category_id": 1, "bbox": kutu_xywh(200, 0, 300, 30), "score": 0.6},   # d4
        {"image_id": 2, "category_id": 1, "bbox": kutu_xywh(500, 500, 600, 600), "score": 0.5},  # d5
        {"image_id": 1, "category_id": 1, "bbox": kutu_xywh(200, 0, 300, 72), "score": 0.4}]   # d6
    r = coco_degerlendir(el_gt, el_dt, ayrinti=True)
    print("eşik   AP (bu ders)  AP (pycocotools)")
    e = pycoco(el_gt, el_dt)
    for t, esik in enumerate(IOU_ESIKLERI):
        print(f"{esik:.2f}   {r['precision'][t, :, 0, 0, 2].mean():.6f}      {e.eval['precision'][t, :, 0, 0, 2].mean():.6f}")
    print(f"mAP@[.5:.95] {r['stats'][0]:.6f} (pycocotools {e.stats[0]:.6f}); mAP@.5 {r['stats'][1]:.6f}")
    # 0.5 eşiğinde ham sıra ve kesinlik
    E = [r["kayit"][i, 1, 0] for i in (1, 2)]
    skor = np.concatenate([x["skor"] for x in E]); dm = np.concatenate([x["dm"][0] for x in E])
    o = np.argsort(-skor, kind="mergesort"); tp = np.cumsum(dm[o]); fp = np.cumsum(~dm[o])
    print("IoU 0.5: skor " + " ".join(f"{v:.1f}" for v in skor[o]) + " | TP " + "".join("1" if v else "0" for v in dm[o])
          + " | R " + " ".join(f"{v:.3f}" for v in tp / 3) + " | P " + " ".join(f"{v:.3f}" for v in tp / (tp + fp)))
    el_gt2 = copy.deepcopy(el_gt)
    el_gt2["annotations"].append({"id": 4, "image_id": 2, "category_id": 1, "bbox": kutu_xywh(400, 400, 800, 800),
                                  "area": 160000.0, "iscrowd": 1})
    r2 = coco_degerlendir(el_gt2, el_dt); e2 = pycoco(el_gt2, el_dt)
    print(f"crowd bölgesi eklenince (d5 yok sayılır): AP@.5 {r2['stats'][1]:.6f} (pycocotools {e2.stats[1]:.6f}), "
          f"mAP {r2['stats'][0]:.6f} (pycocotools {e2.stats[0]:.6f})")
    fark_el = max(np.abs(r["precision"] - e.eval["precision"]).max(), np.abs(r2["precision"] - e2.eval["precision"]).max())
    print(f"elle örnek precision dizisi farkı {fark_el:.1e}: {'GEÇTİ' if fark_el < 1e-12 else 'KALDI'}")

    # ------------------------------------------------------------------ 5
    bolum("5. COCO val2017 alt kümesi: YOLO11n + kendi sonişlem + mAP")
    gt_tam = json.loads(COCO_GT.read_text())
    dosyalar = sorted(COCO_GORUNTU.glob("*.jpg"))
    img_ids = [int(p.stem) for p in dosyalar]
    ids_kume = set(img_ids)
    gt = {"images": [im for im in gt_tam["images"] if im["id"] in ids_kume], "categories": gt_tam["categories"],
          "annotations": [a for a in gt_tam["annotations"] if a["image_id"] in ids_kume]}
    ann = gt["annotations"]
    print(f"{len(gt['images'])} görüntü, {len(ann)} gerçek kutu ({sum(a['iscrowd'] for a in ann)} crowd), "
          f"{len({a['category_id'] for a in ann})} sınıf")
    ornek = next(a for a in ann if not a["iscrowd"])
    print("GT örneği:", {k: (v if k != "segmentation" else "[çokgen...]") for k, v in ornek.items()})
    kal = next(a for a in ann if a["iscrowd"])
    print("crowd örneği: iscrowd", kal["iscrowd"], "segmentation anahtarları", list(kal["segmentation"].keys()),
          "bbox", kal["bbox"], "area", kal["area"])
    kutu_alani = np.array([a["bbox"][2] * a["bbox"][3] for a in ann]); ann_alani = np.array([a["area"] for a in ann])
    def sinif_say(x):
        return [int(np.sum(x < 32 ** 2)), int(np.sum((x >= 32 ** 2) & (x <= 96 ** 2))), int(np.sum(x > 96 ** 2))]
    print(f"alan sınıfı (küçük/orta/büyük) 'area' ile {sinif_say(ann_alani)}, bbox w*h ile {sinif_say(kutu_alani)}")

    from ultralytics.data.converter import coco80_to_coco91_class
    kat_esle = coco80_to_coco91_class()
    t0 = time.time()
    if cihaz == "cuda":
        torch.cuda.reset_peak_memory_stats()
    A_ = yolo_calistir(dosyalar, cihaz)
    print(f"YOLO11n ileri geçiş + aday süzme: {time.time() - t0:.1f} s; aday sayısı (güven > 0.001) ortanca "
          f"{int(np.median([len(a['s']) for a in A_]))}, en çok {max(len(a['s']) for a in A_)}; "
          f"güven > 0.25 ortanca {int(np.median([(a['s'] > 0.25).sum().item() for a in A_]))}")

    # kendi sonişlemimiz Ultralytics non_max_suppression ile aynı mı (ilk 20 görüntü)
    from ultralytics.utils.nms import non_max_suppression
    def kume(K, S):                                     # sırasız karşılaştırma için (skor, kutu) kümesi
        return sorted(zip(np.round(S.numpy(), 6), *np.round(K.numpy(), 3).T))
    ayni_64, ayni_32 = 0, 0
    for a in A_[:20]:
        u = non_max_suppression(a["ham"][None], 0.001, 0.7, multi_label=True, max_det=300)[0].cpu().double()
        k_, s_, c_ = sonislem(a, "nms", 0.7)             # bizim: float64, sınıf başına
        ayni_64 += kume(u[:, :4], u[:, 4]) == kume(k_, s_)
        # Ultralytics'in yaptığı: float32 koordinata sınıf * 7680 ekleyip tek NMS
        t32 = ops.nms(a["k"].float() + (a["c"].float() * 7680)[:, None], a["s"].float(), 0.7)[:300]
        ayni_32 += kume(u[:, :4], u[:, 4]) == kume(a["k"][t32], a["s"][t32])
    print(f"Ultralytics non_max_suppression ile aynı tespit kümesi: bizim float64 sonişlem {ayni_64}/20, "
          f"float32 + kaydırma hilesiyle {ayni_32}/20")

    # kendi açgözlü NMS'imiz gerçek adaylarda (ilk 50 görüntü, sınıf bazlı, IoU 0.7)
    ayni = 0
    for a in A_[:50]:
        kk, ss, cc = a["k"].numpy(), a["s"].numpy(), a["c"].numpy()
        ayni += np.array_equal(np.sort(nms_kaydirma(kk, ss, cc, 0.7)),
                               np.sort(ops.batched_nms(a["k"], a["s"], a["c"], 0.7).numpy()))
    print(f"gerçek adaylarda kendi NMS = torchvision batched_nms: {ayni}/50 görüntü")

    def tespit_listesi(**kw):
        out = []
        for img_id, a in zip(img_ids, A_):
            k_, s_, c_ = sonislem(a, **kw)
            out += tespitlere_cevir(img_id, geri_olcekle(k_, a), s_, c_, kat_esle)
        return out

    tespit = tespit_listesi(yontem="nms", esik=0.7)
    print(f"tespit sayısı {len(tespit)}; ilk tespit: {tespit[0]}")
    t0 = time.time(); bizim = coco_degerlendir(gt, tespit, img_ids=img_ids); t_biz = time.time() - t0
    t0 = time.time(); ref = pycoco(gt, tespit, img_ids=img_ids); t_ref = time.time() - t0
    print(f"süre: bu ders {t_biz:.1f} s, pycocotools {t_ref:.1f} s")
    print(f"{'ölçü':<26}{'bu ders':>10}{'pycocotools':>13}")
    for ad, a, b in zip(OZET_ADLARI, bizim["stats"], ref.stats):
        print(f"{ad:<26}{a:10.6f}{b:13.6f}")
    f_stats = np.abs(bizim["stats"] - ref.stats).max()
    f_prec = np.abs(bizim["precision"] - ref.eval["precision"]).max()
    f_rec = np.abs(bizim["recall"] - ref.eval["recall"]).max()
    print(f"en büyük fark: stats {f_stats:.1e}, precision dizisi (10x101x80x4x3) {f_prec:.1e}, recall {f_rec:.1e}")
    print(f"eşik 1e-12: {'GEÇTİ' if max(f_stats, f_prec, f_rec) < 1e-12 else 'KALDI'}")

    # eşit skorlu ve crowd'lu zor durum: skorları 1 basamağa yuvarla (çok sayıda eşitlik)
    yuvarlak = [dict(t, score=round(t["score"], 1)) for t in tespit if t["score"] >= 0.05]
    b2 = coco_degerlendir(gt, yuvarlak, img_ids=img_ids); r2_ = pycoco(gt, yuvarlak, img_ids=img_ids)
    f2_ = max(np.abs(b2["precision"] - r2_.eval["precision"]).max(), np.abs(b2["stats"] - r2_.stats).max())
    print(f"skorlar 0.1 adımına yuvarlanınca (eşitlikler): mAP {b2['stats'][0]:.6f} / {r2_.stats[0]:.6f}, "
          f"fark {f2_:.1e} -> {'GEÇTİ' if f2_ < 1e-12 else 'KALDI'}")

    # sınıf başına AP ve PR eğrisi (person, kat 1)
    kat_ad = {c["id"]: c["name"] for c in gt["categories"]}
    ap_sinif = []
    for k_, c in enumerate(bizim["kat_ids"]):
        p = bizim["precision"][:, :, k_, 0, 2]
        if np.all(p > -1):
            ap_sinif.append((p.mean(), p[0].mean(), kat_ad[c], c))
    ap_sinif.sort(reverse=True)
    print("sınıf başına AP (en iyi 3 ve en kötü 3): " + "; ".join(
        f"{n} {a:.3f} (AP50 {b:.3f})" for a, b, n, _ in ap_sinif[:3] + ap_sinif[-3:]))
    print(f"GT'si olan sınıf sayısı {len(ap_sinif)}; mAP = bunların ortalaması {np.mean([x[0] for x in ap_sinif]):.6f}")

    # PR eğrisi için ham sıralama (person, IoU .5 ve .75)
    r_ayr = coco_degerlendir(gt, tespit, img_ids=img_ids, kat_ids=[1], ayrinti=True)
    E = [r_ayr["kayit"][i, 1, 0] for i in img_ids if (i, 1, 0) in r_ayr["kayit"]]
    skor = np.concatenate([x["skor"] for x in E]); o = np.argsort(-skor, kind="mergesort")
    npig = sum(int((x["g_ign"] == 0).sum()) for x in E)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for j, (ti, renk) in enumerate([(0, "C0"), (5, "C3")]):
        dm = np.concatenate([x["dm"][ti] for x in E])[o]; dy = np.concatenate([x["dy"][ti] for x in E])[o]
        tp = np.cumsum(dm & ~dy); fp = np.cumsum(~dm & ~dy)
        rc, pr = tp / npig, tp / np.maximum(tp + fp, 1)
        zarf = np.maximum.accumulate(pr[::-1])[::-1]
        q = r_ayr["precision"][ti, :, 0, 0, 2]
        ax[j].plot(rc, pr, color="0.6", lw=1, label="ham kesinlik")
        ax[j].plot(rc, zarf, color=renk, lw=1.8, label="zarf (sağdan en büyük)")
        ax[j].plot(GERI_CAGIRMA_ESIKLERI, q, ".", color="k", ms=3, label="101 nokta")
        ax[j].set_title(f"person, IoU {IOU_ESIKLERI[ti]:.2f}: AP = {q.mean():.3f}")
        ax[j].set_xlabel("duyarlılık (recall)"); ax[j].set_ylabel("kesinlik (precision)")
        ax[j].set_xlim(0, 1); ax[j].set_ylim(0, 1.02); ax[j].grid(alpha=.3); ax[j].legend(fontsize=8, loc="lower left")
        print(f"person IoU {IOU_ESIKLERI[ti]:.2f}: {npig} GT, son duyarlılık {rc[-1]:.4f}, AP {q.mean():.6f}")
    fig.tight_layout(); fig.savefig(CIKTI / "0014_pr_egrisi.png", dpi=120); plt.close(fig)

    # ------------------------------------------------------------------ 6
    bolum("6. Değerlendirme ayarlarının etkisi")
    print(f"maxDets etkisi, AP@[.5:.95]: 1 -> {bizim['ozet'](1, md=1):.4f}, 10 -> {bizim['ozet'](1, md=10):.4f}, "
          f"100 -> {bizim['ozet'](1, md=100):.4f}")
    t25 = [t for t in tespit if t["score"] > 0.25]
    s25 = coco_degerlendir(gt, t25, img_ids=img_ids)["stats"]
    print(f"güven eşiği 0.25 ile süzüp değerlendirme: mAP {s25[0]:.4f} (0.001 ile {bizim['stats'][0]:.4f}), "
          f"AP50 {s25[1]:.4f} ({bizim['stats'][1]:.4f}); tespit {len(t25)} / {len(tespit)}")
    gt_crowdsuz = copy.deepcopy(gt)
    for a in gt_crowdsuz["annotations"]:
        a["iscrowd"] = 0
    s_c = coco_degerlendir(gt_crowdsuz, tespit, img_ids=img_ids)["stats"]
    print(f"crowd'u normal kutu sayınca: mAP {s_c[0]:.4f} (doğrusu {bizim['stats'][0]:.4f}), AR100 {s_c[8]:.4f} "
          f"({bizim['stats'][8]:.4f})")
    gt_kutu_alan = copy.deepcopy(gt)
    for a in gt_kutu_alan["annotations"]:
        a["area"] = a["bbox"][2] * a["bbox"][3]
    s_a = coco_degerlendir(gt_kutu_alan, tespit, img_ids=img_ids)["stats"]
    print(f"'area' yerine bbox w*h: AP küçük/orta/büyük {s_a[3]:.4f}/{s_a[4]:.4f}/{s_a[5]:.4f} "
          f"(doğrusu {bizim['stats'][3]:.4f}/{bizim['stats'][4]:.4f}/{bizim['stats'][5]:.4f})")
    print("sonişlem türü      mAP      AP50     AR100")
    nms_sonuc = {}
    for ad, kw in [("NMS 0.5", dict(yontem="nms", esik=0.5)), ("NMS 0.6", dict(yontem="nms", esik=0.6)),
                   ("NMS 0.7", dict(yontem="nms", esik=0.7)), ("NMS 0.8", dict(yontem="nms", esik=0.8)),
                   ("NMS 0.7 sınıfsız", dict(yontem="nms", esik=0.7, sinif_bagimsiz=True)),
                   ("Soft-NMS gauss", dict(yontem="gauss", esik=0.3)),
                   ("Soft-NMS doğrusal", dict(yontem="dogrusal", esik=0.3))]:
        t0 = time.time()
        tl = tespit if ad == "NMS 0.7" else tespit_listesi(**kw)
        s = bizim["stats"] if ad == "NMS 0.7" else coco_degerlendir(gt, tl, img_ids=img_ids)["stats"]
        nms_sonuc[ad] = s
        print(f"{ad:<19}{s[0]:.4f}   {s[1]:.4f}   {s[8]:.4f}")

    # kalabalık sahne: kusursuz dedektör (tespit = GT kutusu, skor rastgele) NMS'ten geçince ne kaybeder?
    ciftler = defaultdict(int)
    gt_grup = defaultdict(list)
    for a in ann:
        if not a["iscrowd"]:
            gt_grup[a["image_id"], a["category_id"]].append(a["bbox"])
    tum = 0
    esikler = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    kayip = {e: 0 for e in esikler}
    for kb in gt_grup.values():
        kb = xywh_xyxy(torch.tensor(kb, dtype=torch.float64))
        tum += len(kb)
        o = iou(kb, kb).numpy(); np.fill_diagonal(o, 0)
        for e in (0.5, 0.7):
            ciftler[e] += int((np.triu(o) > e).sum())
        ss = rng.uniform(0, 1, len(kb))
        for e in esikler:
            kayip[e] += len(kb) - len(nms_acgozlu(kb.numpy(), ss, e))
    print(f"aynı sınıftan GT çifti: IoU > 0.5 olan {ciftler[0.5]}, IoU > 0.7 olan {ciftler[0.7]} ({tum} GT)")
    print("kusursuz dedektör + NMS: eşik -> silinen doğru kutu (duyarlılık tavanı) : " + ", ".join(
        f"{e}: {kayip[e]} ({1 - kayip[e] / tum:.4f})" for e in esikler))
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].plot(esikler, [1 - kayip[e] / tum for e in esikler], "o-")
    ax[0].set_xlabel("NMS IoU eşiği"); ax[0].set_ylabel("duyarlılık tavanı"); ax[0].grid(alpha=.3)
    ax[0].set_title("Kusursuz dedektör: NMS'in sildiği doğru kutular")
    xs = [0.5, 0.6, 0.7, 0.8]
    ax[1].plot(xs, [nms_sonuc[f"NMS {x}"][0] for x in xs], "o-", label="NMS: mAP@[.5:.95]")
    ax[1].plot(xs, [nms_sonuc[f"NMS {x}"][1] for x in xs], "s-", label="NMS: AP50")
    ax[1].axhline(nms_sonuc["Soft-NMS gauss"][0], color="C0", ls="--", lw=1, label="Soft-NMS gauss: mAP")
    ax[1].axhline(nms_sonuc["Soft-NMS gauss"][1], color="C1", ls="--", lw=1, label="Soft-NMS gauss: AP50")
    ax[1].set_xlabel("NMS IoU eşiği"); ax[1].set_ylabel("AP"); ax[1].grid(alpha=.3); ax[1].legend(fontsize=8)
    ax[1].set_title("YOLO11n, 500 COCO görüntüsü")
    fig.tight_layout(); fig.savefig(CIKTI / "0014_nms_esik.png", dpi=120); plt.close(fig)

    # ------------------------------------------------------------------ 7
    bolum("7. Video: kare bazlı değerlendirme ve güven eşiği (MOT17-09, ilk 300 kare)")
    satirlar = np.loadtxt(MOT_DIZIN / "gt" / "gt.txt", delimiter=",")
    KARE = 300
    kareler = list(range(1, KARE + 1))
    v_gt = {"images": [{"id": f} for f in kareler], "categories": [{"id": 1, "name": "person"}], "annotations": []}
    for n, (f, tid, x, y, w, h, flag, cls, vis) in enumerate(satirlar):
        if f > KARE:
            continue
        hedef = cls == 1 and flag == 1
        yoksay = cls in (2, 7, 8, 12)                   # araçtaki kişi, duran kişi, dikkat dağıtıcı, yansıma
        if hedef or yoksay:
            v_gt["annotations"].append({"id": n + 1, "image_id": int(f), "category_id": 1, "bbox": [x - 1, y - 1, w, h],
                                        "area": float(w * h), "iscrowd": int(yoksay), "iz": int(tid)})
    print(f"{KARE} kare, {sum(1 for a in v_gt['annotations'] if not a['iscrowd'])} hedef kutu, "
          f"{sum(a['iscrowd'] for a in v_gt['annotations'])} yok sayılan kutu")
    V = yolo_calistir([MOT_DIZIN / "img1" / f"{f:06d}.jpg" for f in kareler], cihaz)
    v_tespit = []
    for f, a in zip(kareler, V):
        m = a["c"] == 0                                  # yalnız person adayları
        b = dict(a, k=a["k"][m], s=a["s"][m], c=a["c"][m])
        k_, s_, c_ = sonislem(b, "nms", 0.7)
        v_tespit += tespitlere_cevir(f, geri_olcekle(k_, a), s_, c_, {0: 1})
    vr = coco_degerlendir(v_gt, v_tespit, ayrinti=True)
    vp = pycoco(v_gt, v_tespit)
    print(f"AP50 {vr['stats'][1]:.4f} (pycocotools {vp.stats[1]:.4f}), AP@[.5:.95] {vr['stats'][0]:.4f} "
          f"(pycocotools {vp.stats[0]:.4f})")
    E = [vr["kayit"][f, 1, 0] for f in kareler if (f, 1, 0) in vr["kayit"]]
    skor = np.concatenate([x["skor"] for x in E]); o = np.argsort(-skor, kind="mergesort")
    dm = np.concatenate([x["dm"][0] for x in E])[o]; dy = np.concatenate([x["dy"][0] for x in E])[o]
    ss = skor[o][~dy]; tp = np.cumsum(dm[~dy]); fp = np.cumsum(~dm[~dy])
    npig = sum(int((x["g_ign"] == 0).sum()) for x in E)
    P_, R_ = tp / (tp + fp), tp / npig
    F1 = 2 * tp / (2 * tp + fp + (npig - tp))
    # eşit skorlar aynı eşikte birlikte girer: her skor grubunun son satırını al
    son = np.r_[ss[1:] != ss[:-1], True]
    ss, P_, R_, F1 = ss[son], P_[son], R_[son], F1[son]
    eniyi = int(np.argmax(F1)); tau = ss[eniyi]

    def kopma(esik):
        """Her iz için: tespit edildi -> kaçırıldı geçişlerini say (yalnız izin görünür olduğu karelerde)."""
        durum = defaultdict(list)
        for f in kareler:
            x = vr["kayit"].get((f, 1, 0))
            if x is None:
                continue
            for gi, g in enumerate(x["gt_ann"]):
                if x["g_ign"][gi]:
                    continue
                d = x["gt_kim"][0, gi]
                durum[g["iz"]].append(d >= 0 and x["skor"][d] >= esik)
        return sum(sum(1 for p, q in zip(s[:-1], s[1:]) if p and not q) for s in durum.values()), len(durum)

    print(" eşik    kesinlik  duyarlılık  F1      kopma")
    for e in (0.1, 0.25, float(tau), 0.5, 0.7):
        j = np.searchsorted(-ss, -e, side="right") - 1   # skoru >= e olan son satır
        kp, niz = kopma(e)
        print(f" {e:.3f}  {P_[j]:.4f}    {R_[j]:.4f}      {F1[j]:.4f}  {kp}")
    print(f"F1'i en büyük yapan eşik {tau:.3f} (F1 {F1[eniyi]:.4f}); iz sayısı {niz}")
    # kare başına duyarlılık
    kare_r = {e: [] for e in (0.25, float(tau))}
    for f in kareler:
        x = vr["kayit"].get((f, 1, 0))
        n_hedef = int((x["g_ign"] == 0).sum()) if x else 0
        for e in kare_r:
            if n_hedef == 0:
                kare_r[e].append(np.nan); continue
            ok = sum(1 for gi in range(len(x["g_ign"])) if not x["g_ign"][gi] and x["gt_kim"][0, gi] >= 0
                     and x["skor"][x["gt_kim"][0, gi]] >= e)
            kare_r[e].append(ok / n_hedef)
    for e, v in kare_r.items():
        v = np.array(v)
        print(f"eşik {e:.3f}: kare başına duyarlılık ortalama {np.nanmean(v):.4f}, std {np.nanstd(v):.4f}, "
              f"en düşük {np.nanmin(v):.4f}")
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].plot(ss, P_, label="kesinlik"); ax[0].plot(ss, R_, label="duyarlılık"); ax[0].plot(ss, F1, label="F1")
    ax[0].axvline(tau, color="k", ls=":", lw=1); ax[0].set_xlabel("güven eşiği"); ax[0].set_xlim(0, 1)
    ax[0].set_title(f"MOT17-09, {KARE} kare: en iyi F1 eşiği {tau:.2f}"); ax[0].grid(alpha=.3); ax[0].legend(fontsize=8)
    for e, renk in [(0.25, "C1"), (float(tau), "C2")]:
        ax[1].plot(kareler, kare_r[e], color=renk, lw=1, label=f"eşik {e:.2f}")
    ax[1].set_xlabel("kare"); ax[1].set_ylabel("kare başına duyarlılık"); ax[1].grid(alpha=.3); ax[1].legend(fontsize=8)
    ax[1].set_title("Kareden kareye dalgalanma")
    fig.tight_layout(); fig.savefig(CIKTI / "0014_video_esik.png", dpi=120); plt.close(fig)

    if cihaz == "cuda":
        print(f"\ntepe GPU belleği {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB")
    print(f"toplam süre {time.time() - t_bas:.0f} s")


if __name__ == "__main__":
    main()
