"""Ders 0039 — Veri etiketleme ve aktif öğrenme.

Bölümler (çıktıdaki == başlıkları):
  1. Etiketleyiciler arası uyum: Cohen kappa (sıfırdan, sklearn ile doğrulama), kappa paradoksu
  2. Kutu uyumu: IoU, kayma formülü, jitter'lı iki etiketleyici ve üç etiketleyicinin kutu ortalaması (COCO128)
  3. Model destekli ön etiketleme: RT-DETR-R18 ile COCO128, eşiğe göre düzeltme eylemi sayısı
  4. Belirsizlik ölçütleri: en düşük güven, marj, entropi (sıfırdan, scipy ile doğrulama)
  5. Tespitte kutu belirsizliğini görüntü skoruna toplama (RT-DETR, COCO128)
  6. Açgözlü k-merkez (sıfırdan): kaba kuvvetle 2-yaklaşıklık doğrulaması, rastgele izdüşüm
  7. Etiket hatası bulma: yüksek kayıp (içeride ve katlama dışı) — CIFAR-10, %10 gürültü
  8. Aktif öğrenme döngüsü: CIFAR-10 alt kümesi, 6 strateji x 5 tohum, etiket sayısına göre doğruluk
  9. Soğuk başlangıç: başlangıç etiketi 10, 50, 200
 10. Video kareleri: art arda benzer kareleri eleme (vtest.avi), kapsama yarıçapı
 11. Şekiller

Çalıştırma (GPU kilidi ve bellek kapısıyla):
  asama-5/.venv-gpu/Scripts/python.exe araclar/gpu_calistir.py asama-5/.venv-gpu/Scripts/python.exe -X utf8 \
      asama-5/kod/0039_etiketleme_aktif_ogrenme.py > asama-5/kod/cikti/0039_cikti.txt

Öznitelik: timm resnet18.a1_in1k (ImageNet, dondurulmuş) — CIFAR 128x128'e büyütülür; baş: L2'li softmax regresyonu (LBFGS).
Tohum sabit. Veri: asama-5/veri/cifar-10-batches-py, asama-5/veri/coco128, asama-4/veri/opencv/vtest.avi.
"""
import itertools
import math
import os
import sys
import pickle
import time
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import stats

sys.stdout.reconfigure(line_buffering=True)
HIZLI = os.environ.get("HIZLI") == "1"   # yalnız hata ayıklama: küçük havuz, tek tohum
matplotlib.use("Agg")
import matplotlib.pyplot as plt

KOK = Path(__file__).resolve().parent
CIKTI = KOK / "cikti"
CIKTI.mkdir(exist_ok=True)
VERI = KOK.parent / "veri"
cihaz = "cuda" if torch.cuda.is_available() else "cpu"
T0 = time.time()


def tohum(s):
    np.random.seed(s)
    torch.manual_seed(s)


def baslik(s):
    print(f"\n=== {s} ===", flush=True)


# ============================================================================ ortak: IoU
def iou_xyxy(a, b):
    """a: (N,4), b: (M,4) xyxy -> (N,M)."""
    a = np.asarray(a, float).reshape(-1, 4); b = np.asarray(b, float).reshape(-1, 4)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    i = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return i / (aa[:, None] + ab[None, :] - i)


# ============================================================================ 1. kappa
def cohen_kappa(a, b, C=None):
    """a, b: tamsayı etiket dizileri. kappa = (po - pe) / (1 - pe)."""
    a = np.asarray(a); b = np.asarray(b)
    C = C or int(max(a.max(), b.max())) + 1
    M = np.zeros((C, C))
    np.add.at(M, (a, b), 1)
    n = M.sum()
    po = np.trace(M) / n
    pe = (M.sum(1) * M.sum(0)).sum() / n ** 2
    return (po - pe) / (1 - pe), po, pe, M


baslik("1. Etiketleyiciler arası uyum: Cohen kappa")
# elle örnek 1: 100 kutu, "kusurlu" (1) ve "normal" (0); A ve B
A1 = np.array([1] * 10 + [1] * 5 + [0] * 5 + [0] * 80); B1 = np.array([1] * 10 + [0] * 5 + [1] * 5 + [0] * 80)
k, po, pe, M = cohen_kappa(A1, B1)
print(f"elle örnek 1: tablo [[TT, TN],[NT, NN]] = {M[1,1]:.0f} {M[1,0]:.0f} {M[0,1]:.0f} {M[0,0]:.0f}")
print(f"  po = {po:.4f}, pA(kusurlu) = {A1.mean():.2f}, pB(kusurlu) = {B1.mean():.2f}, pe = {pe:.4f}, kappa = {k:.4f}")
A2 = np.array([1] * 0 + [1] * 5 + [0] * 5 + [0] * 90); B2 = np.array([1] * 0 + [0] * 5 + [1] * 5 + [0] * 90)
k2, po2, pe2, M2 = cohen_kappa(A2, B2)
print(f"elle örnek 2 (kappa paradoksu): ortak kusurlu 0, tek taraflı 5 + 5, NN 90: po = {po2:.4f}, pe = {pe2:.4f}, kappa = {k2:.4f}")
# sklearn ile doğrulama + rastgele çok sınıflı
from sklearn.metrics import cohen_kappa_score
rng = np.random.default_rng(0)
fark = []
for _ in range(200):
    C = int(rng.integers(2, 8)); n = int(rng.integers(30, 400))
    a = rng.integers(0, C, n); b = np.where(rng.random(n) < 0.7, a, rng.integers(0, C, n))
    if len(set(a)) < 2 or len(set(b)) < 2:
        continue
    fark.append(abs(cohen_kappa(a, b, C)[0] - cohen_kappa_score(a, b)))
print(f"sklearn.cohen_kappa_score ile 200 rastgele durumda en büyük fark: {max(fark):.2e}")
# simülasyon: iki etiketleyici, her biri gerçek sınıfı e olasılığıyla doğru bulur, dengesiz iki sınıf
rng = np.random.default_rng(1)
print("simülasyon: n = 20000, gerçek kusur oranı 0,05 ve 0,5; her etiketleyici doğruluğu 0,95")
for pr in (0.05, 0.5):
    g = (rng.random(20000) < pr).astype(int)
    a = np.where(rng.random(20000) < 0.95, g, 1 - g); b = np.where(rng.random(20000) < 0.95, g, 1 - g)
    kk, pp, ee, _ = cohen_kappa(a, b)
    print(f"  kusur oranı {pr:.2f}: po = {pp:.4f}, pe = {ee:.4f}, kappa = {kk:.4f}")

# ============================================================================ 2. kutu uyumu
baslik("2. Kutu uyumu: IoU, kayma formülü, jitter ve üç etiketleyicinin ortalaması (COCO128)")


def iou_kayma(w, h, sx, sy):
    kx, ky = max(w - abs(sx), 0), max(h - abs(sy), 0)
    return kx * ky / (2 * w * h - kx * ky)


bA = np.array([[10.0, 10.0, 110.0, 70.0]]); bB = np.array([[20.0, 15.0, 120.0, 75.0]])
print(f"elle örnek: A = (10, 10, 110, 70), B = (20, 15, 120, 75): IoU = {iou_xyxy(bA, bB)[0,0]:.6f}; formül (w=100, h=60, sx=10, sy=5): {iou_kayma(100, 60, 10, 5):.6f}")
print(f"tek eksen kayma, w = h = 100, s = 5, 10, 20: IoU(sx) = {[round(iou_kayma(100, 100, s, 0), 4) for s in (5, 10, 20)]} (= (w-s)/(w+s) için {[round((100-s)/(100+s), 4) for s in (5, 10, 20)]})")

LAB = VERI / "coco128" / "labels" / "train2017"
IMG = VERI / "coco128" / "images" / "train2017"
adlar = sorted(p.stem for p in LAB.glob("*.txt") if (IMG / f"{p.stem}.jpg").exists())
if HIZLI:
    adlar = adlar[:20]
gt = {}   # ad -> (sınıf, xyxy piksel), (W, H)
for ad in adlar:
    W, H = Image.open(IMG / f"{ad}.jpg").size
    s = np.loadtxt(LAB / f"{ad}.txt", ndmin=2)
    c = s[:, 0].astype(int)
    xy = np.stack([(s[:, 1] - s[:, 3] / 2) * W, (s[:, 2] - s[:, 4] / 2) * H, (s[:, 1] + s[:, 3] / 2) * W, (s[:, 2] + s[:, 4] / 2) * H], 1)
    gt[ad] = (c, xy, (W, H))
tum_kutu = np.concatenate([v[1] for v in gt.values()])
print(f"COCO128: {len(adlar)} görüntü, {len(tum_kutu)} kutu (GT = COCO etiketi, 'gerçek' kabul edilir)")

rng = np.random.default_rng(2)


def jitter(b, sig, rng):
    """Her kenar, kutunun kendi genişlik/yükseklik oranının sig katı Gauss gürültüyle kayar."""
    w = b[:, 2] - b[:, 0]; h = b[:, 3] - b[:, 1]
    d = rng.normal(0, sig, b.shape) * np.stack([w, h, w, h], 1)
    r = b + d
    r[:, 2] = np.maximum(r[:, 2], r[:, 0] + 1); r[:, 3] = np.maximum(r[:, 3], r[:, 1] + 1)
    return r


print("jitter sigma (kenar başına, kutu boyutunun oranı) -> ortalama IoU(etiketleyici, GT), IoU(iki etiketleyici), %IoU<0,5; üç kişinin ortalaması: IoU(ort, GT)")
for sig in (0.02, 0.05, 0.10):
    r1, r2, r3 = (jitter(tum_kutu, sig, rng) for _ in range(3))
    i1 = np.diag(iou_xyxy(r1, tum_kutu)); i12 = np.diag(iou_xyxy(r1, r2))
    ort = (r1 + r2 + r3) / 3
    i3 = np.diag(iou_xyxy(ort, tum_kutu))
    print(f"  sigma {sig:.2f}: IoU(A,GT) {i1.mean():.4f}; IoU(A,B) {i12.mean():.4f}; %IoU(A,GT)<0,5 = {100*(i1<0.5).mean():.2f}; IoU(3'lü ort., GT) {i3.mean():.4f}; hata std oranı: {np.sqrt(((ort-tum_kutu)**2).mean())/np.sqrt(((r1-tum_kutu)**2).mean()):.4f} (1/sqrt(3) = {1/math.sqrt(3):.4f})")
# sınıf uyumu: her etiketleyici 80 sınıf içinde e olasılığıyla yanlış sınıf verir
sinif = np.concatenate([v[0] for v in gt.values()])
print("sınıf etiketi: etiketleyici hatası 0,05 (yanlışsa 80 sınıftan biri); 3 kişi çoğunluk oyu")
a = np.where(rng.random(len(sinif)) < 0.05, rng.integers(0, 80, len(sinif)), sinif)
b = np.where(rng.random(len(sinif)) < 0.05, rng.integers(0, 80, len(sinif)), sinif)
c = np.where(rng.random(len(sinif)) < 0.05, rng.integers(0, 80, len(sinif)), sinif)
kk, pp, ee, _ = cohen_kappa(a, b, 80)
maj = np.where((a == b) | (a == c), a, np.where(b == c, b, a))
print(f"  kappa(A,B) = {kk:.4f}, po = {pp:.4f}; hata A: {(a != sinif).mean():.4f}; çoğunluk oyu hata: {(maj != sinif).mean():.4f}")

# ============================================================================ 3. RT-DETR
baslik("3. Model destekli ön etiketleme: RT-DETR-R18, COCO128")
from transformers import RTDetrForObjectDetection
rt = RTDetrForObjectDetection.from_pretrained("PekingU/rtdetr_r18vd").to(cihaz).eval()
assert rt.config.id2label[0] == "person"
tahm = {}   # ad -> (skor, sinif, xyxy piksel)
with torch.inference_mode():
    for ad in adlar:
        W, H = gt[ad][2]
        im = Image.open(IMG / f"{ad}.jpg").convert("RGB").resize((640, 640), Image.BILINEAR)
        x = torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1)[None].float().div(255).to(cihaz)
        o = rt(pixel_values=x)
        lg = o.logits[0].float().sigmoid(); bx = o.pred_boxes[0].float()
        s, c = lg.max(1)
        xy = torch.stack([bx[:, 0] - bx[:, 2] / 2, bx[:, 1] - bx[:, 3] / 2, bx[:, 0] + bx[:, 2] / 2, bx[:, 1] + bx[:, 3] / 2], 1)
        xy = xy * torch.tensor([W, H, W, H], device=cihaz)
        tahm[ad] = (s.cpu().numpy(), c.cpu().numpy(), xy.cpu().numpy())
del rt
torch.cuda.empty_cache()


def esle(ad, esik, iou_esik=0.5):
    """Açgözlü eşleme (skora göre). Dönüş: TP, FP, FN, eşleşen çiftlerin IoU'ları."""
    s, c, xy = tahm[ad]; k = s >= esik
    s, c, xy = s[k], c[k], xy[k]
    gc, gxy, _ = gt[ad]
    sira = np.argsort(-s)
    kullan = np.zeros(len(gc), bool); ious = []
    tp = 0
    if len(gc) and len(s):
        I = iou_xyxy(xy, gxy)
        for i in sira:
            j = [(I[i, j], j) for j in range(len(gc)) if not kullan[j] and gc[j] == c[i] and I[i, j] >= iou_esik]
            if j:
                v, jj = max(j); kullan[jj] = True; tp += 1; ious.append(v)
    return tp, len(s) - tp, len(gc) - tp, ious


print("not: RT-DETR COCO train2017 ile eğitildi; COCO128 onun alt kümesi, yani sonuçlar iyimser (üst sınır).")
print("eşik | tahmin | TP | FP | FN | duyarlık | duyarma | sil + ekle + (IoU<0,9) düzelt | sıfırdan çizim = GT kutusu")
n_gt = sum(len(v[0]) for v in gt.values())
for esik in (0.3, 0.5, 0.7):
    tp = fp = fn = duz = 0
    for ad in adlar:
        a_, b_, c_, ious = esle(ad, esik)
        tp += a_; fp += b_; fn += c_; duz += sum(1 for v in ious if v < 0.9)
    print(f"  {esik:.1f} | {tp+fp:5d} | {tp:4d} | {fp:4d} | {fn:4d} | {tp/max(tp+fp,1):.4f} | {tp/n_gt:.4f} | {fp} + {fn} + {duz} = {fp+fn+duz} | {n_gt}")

# ============================================================================ 4. belirsizlik ölçütleri
baslik("4. Belirsizlik ölçütleri: en düşük güven, marj, entropi")


def softmax_np(z):
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def en_dusuk_guven(p):
    return 1 - p.max(-1)


def marj(p):
    q = np.sort(p, -1)
    return q[..., -1] - q[..., -2]          # küçük = belirsiz


def entropi(p):
    return -(p * np.log(np.clip(p, 1e-12, 1))).sum(-1)


P = np.array([[0.5, 0.25, 0.25], [0.45, 0.45, 0.10], [0.90, 0.05, 0.05], [1 / 3, 1 / 3, 1 / 3], [0.70, 0.30, 0.0]])
print("p | en düşük güven 1-max | marj p1-p2 | entropi (doğal log)")
for p in P:
    print(f"  {np.round(p, 3).tolist()} | {en_dusuk_guven(p):.4f} | {marj(p):.4f} | {entropi(p):.4f}")
print(f"  ln 3 = {math.log(3):.4f}; scipy.stats.entropy ile en büyük fark: {np.abs(entropi(P) - stats.entropy(P.T)).max():.2e}")
sA, sB = P[0], P[1]
print(f"sıralama çelişkisi: A = {sA.tolist()}, B = {sB.tolist()}: en düşük güven B daha belirsiz ({en_dusuk_guven(sB):.2f} > {en_dusuk_guven(sA):.2f}), marj B ({marj(sB):.2f} < {marj(sA):.2f}), entropi A ({entropi(sA):.4f} > {entropi(sB):.4f})")
# C = 2'de üçü de |p - 0,5| ile monoton
pp_ = np.linspace(0.5, 0.999, 500)
P2 = np.stack([pp_, 1 - pp_], 1)
rho = [stats.spearmanr(pp_, -f(P2)).statistic for f in (en_dusuk_guven, lambda p: -marj(p), entropi)]
print(f"C = 2: p arttıkça en düşük güven, -marj ve entropi hep azalır: Spearman(p, ölçüt) = {[round(float(r), 4) for r in rho]}")
# C = 10 rastgele Dirichlet: ölçütler arası sıra uyumu
rng = np.random.default_rng(3)
Pd = rng.dirichlet(np.full(10, 0.3), 50000)
ld, md, ed = en_dusuk_guven(Pd), -marj(Pd), entropi(Pd)
print(f"C = 10, 50000 Dirichlet(0,3) olasılık vektörü: Spearman(LC, marj) = {stats.spearmanr(ld, md).statistic:.4f}; (LC, entropi) = {stats.spearmanr(ld, ed).statistic:.4f}; (marj, entropi) = {stats.spearmanr(md, ed).statistic:.4f}")
print(f"  en belirsiz %1 kümelerinin ortak elemanı: LC∩marj {len(set(np.argsort(-ld)[:500]) & set(np.argsort(-md)[:500]))}/500; LC∩entropi {len(set(np.argsort(-ld)[:500]) & set(np.argsort(-ed)[:500]))}/500; marj∩entropi {len(set(np.argsort(-md)[:500]) & set(np.argsort(-ed)[:500]))}/500")
print(f"  sınırlar: LC en çok {ld.max():.4f} (1-1/C = {0.9:.4f}); marj en az {-md.max():.2e} en çok {-md.min():.4f}; entropi en çok {ed.max():.4f} (ln 10 = {math.log(10):.4f})")

# ============================================================================ 5. kutu belirsizliği -> görüntü skoru
baslik("5. Tespitte kutu belirsizliğini görüntü skoruna toplama (RT-DETR, COCO128)")


def bern_h(c):
    c = np.clip(c, 1e-12, 1 - 1e-12)
    return -(c * np.log(c) + (1 - c) * np.log(1 - c))


ESIK_ADAY = 0.1
hata_im, skorlar = [], {"max(1-c)": [], "ort(1-c)": [], "toplam H(c)": [], "gri bölge sayısı": [], "kutu sayısı": []}
for ad in adlar:
    tp, fp, fn, _ = esle(ad, 0.5)
    hata_im.append(1 - 2 * tp / max(2 * tp + fp + fn, 1))
    s = tahm[ad][0]; s = s[s >= ESIK_ADAY]
    u = 1 - s
    skorlar["max(1-c)"].append(u.max() if len(u) else 1.0)
    skorlar["ort(1-c)"].append(u.mean() if len(u) else 1.0)
    skorlar["toplam H(c)"].append(bern_h(s).sum())
    skorlar["gri bölge sayısı"].append(int(((s > 0.1) & (s < 0.5)).sum()))
    skorlar["kutu sayısı"].append(int((s >= 0.5).sum()))
hata_im = np.array(hata_im)
print(f"görüntü hatası = 1 - F1 (eşik 0,5, IoU 0,5): ortalama {hata_im.mean():.4f}; hatasız görüntü {int((hata_im == 0).sum())}/{len(adlar)}")
print("skor | Spearman(skor, hata) | en yüksek skorlu 32 görüntünün ortalama hatası (rastgele 32: beklenen = genel ortalama)")
for k_, v in skorlar.items():
    v = np.array(v, float)
    top = np.argsort(-v, kind="stable")[:32]
    print(f"  {k_:18s} | {stats.spearmanr(v, hata_im).statistic:7.4f} | {hata_im[top].mean():.4f}")

# ============================================================================ CIFAR öznitelikleri
baslik("CIFAR-10 öznitelikleri (dondurulmuş resnet18.a1_in1k)")
CV = VERI / "cifar-10-batches-py"


def cifar_oku(dosyalar):
    xs, ys = [], []
    for d in dosyalar:
        with open(CV / d, "rb") as f:
            s = pickle.load(f, encoding="bytes")
        xs.append(s[b"data"].reshape(-1, 3, 32, 32)); ys.append(np.array(s[b"labels"]))
    return np.concatenate(xs), np.concatenate(ys)


import timm
tohum(0)
Xtr, Ytr = cifar_oku([f"data_batch_{i}" for i in range(1, 6)])
Xte, Yte = cifar_oku(["test_batch"])
sec = np.random.default_rng(0).permutation(len(Xtr))[:2000 if HIZLI else 10000]
if HIZLI:
    Xte, Yte = Xte[:1000], Yte[:1000]
Xhav, Yhav = Xtr[sec], Ytr[sec]
enc = timm.create_model("resnet18.a1_in1k", pretrained=True, num_classes=0).to(cihaz).eval()
cfg = enc.pretrained_cfg
ORT = torch.tensor(cfg["mean"], device=cihaz).view(1, 3, 1, 1); STD = torch.tensor(cfg["std"], device=cihaz).view(1, 3, 1, 1)


@torch.inference_mode()
def oznitele(X, bs=500, boy=128):
    cikis = []
    for s in range(0, len(X), bs):
        x = torch.from_numpy(X[s:s + bs]).to(cihaz).float() / 255
        x = F.interpolate(x, size=(boy, boy), mode="bilinear", align_corners=False)
        cikis.append(enc((x - ORT) / STD).float().cpu())
    return torch.cat(cikis)


t = time.time()
Fhav = oznitele(Xhav); Fte = oznitele(Xte)
mu, sd = Fhav.mean(0), Fhav.std(0) + 1e-6
Fhav = ((Fhav - mu) / sd).to(cihaz); Fte = ((Fte - mu) / sd).to(cihaz)
Yhav_t = torch.from_numpy(Yhav).to(cihaz); Yte_t = torch.from_numpy(Yte).to(cihaz)
print(f"havuz {tuple(Fhav.shape)}, test {tuple(Fte.shape)}, öznitelik süresi {time.time()-t:.1f} s; havuzdaki sınıf sayıları {np.bincount(Yhav).tolist()}")
del enc
torch.cuda.empty_cache()

LAM = 1e-2


def egit_bas(Fx, y, lam=LAM, C=10):
    """L2'li softmax regresyonu, LBFGS. Kayıp = ort. CE + lam/2 * ||W||^2 (sapma düzenlileşmez)."""
    W = torch.zeros(Fx.shape[1], C, device=cihaz, requires_grad=True)
    b = torch.zeros(C, device=cihaz, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], lr=1.0, max_iter=100, history_size=20, line_search_fn="strong_wolfe")

    def kap():
        opt.zero_grad()
        l = F.cross_entropy(Fx @ W + b, y) + lam / 2 * (W ** 2).sum()
        l.backward()
        return l
    opt.step(kap)
    return W.detach(), b.detach()


def olasilik(Fx, Wb):
    return torch.softmax(Fx @ Wb[0] + Wb[1], -1)


def dogruluk(Wb):
    return (olasilik(Fte, Wb).argmax(1) == Yte_t).float().mean().item()


tam = egit_bas(Fhav, Yhav_t)
print(f"üst sınır: havuzun tamamı (10000 etiket) ile doğruluk = {dogruluk(tam):.4f}")

# ============================================================================ 6. k-merkez
baslik("6. Açgözlü k-merkez (sıfırdan)")


def k_merkez(X, k, etiketli=None, ilk=0):
    """Açgözlü k-merkez: X (n,d) torch. etiketli: zaten seçili indeksler (dizi). Dönüş: yeni indeksler, yarıçap geçmişi.
    min_d[i] = i'nin seçili kümeye uzaklığı; her adımda en büyük min_d'li nokta seçilir."""
    n = len(X)
    mind = torch.full((n,), float("inf"), device=X.device)
    yeni, yar = [], []
    if etiketli is not None and len(etiketli):
        for s in range(0, len(etiketli), 1024):
            mind = torch.minimum(mind, torch.cdist(X, X[torch.as_tensor(etiketli[s:s + 1024], device=X.device)]).min(1).values)
    else:
        yeni.append(ilk); mind = torch.cdist(X, X[ilk:ilk + 1])[:, 0]; yar.append(float(mind.max())); k -= 1
    for _ in range(k):
        j = int(mind.argmax())
        yeni.append(j)
        mind = torch.minimum(mind, torch.cdist(X, X[j:j + 1])[:, 0])
        yar.append(float(mind.max()))
    return np.array(yeni), yar


def yaricap(X, secili):
    return float(torch.cdist(X, X[torch.as_tensor(secili, device=X.device)]).min(1).values.max())


# elle örnek: 1B
x1 = torch.tensor([[0.0], [1.0], [2.0], [6.0], [7.0], [10.0]])
s_, yar_ = k_merkez(x1, 3, ilk=0)
print(f"elle örnek: noktalar {x1[:,0].tolist()}, ilk = 0, k = 3: seçilenler (değer) = {x1[s_,0].tolist()}, yarıçap geçmişi = {[round(v,3) for v in yar_]}")
# kaba kuvvet: n = 14, k = 3, 2B; greedy yarıçapı <= 2 OPT
rng = np.random.default_rng(4)
oran = []
for _ in range(300):
    X = torch.from_numpy(rng.normal(size=(14, 2)))
    D = torch.cdist(X, X)
    opt_r = min(float(D[:, list(c)].min(1).values.max()) for c in itertools.combinations(range(14), 3))
    g, _ = k_merkez(X, 3, ilk=int(rng.integers(14)))
    oran.append(float(D[:, list(g)].min(1).values.max()) / opt_r)
print(f"300 rastgele örnek (n = 14, k = 3, 2B): greedy / OPT yarıçap oranı: ortalama {np.mean(oran):.4f}, en büyük {np.max(oran):.4f}, 2'yi aşan {int(np.sum(np.array(oran) > 2 + 1e-9))}")
# gerçek öznitelik: kapsama yarıçapı, greedy vs rastgele
Fh = Fhav
g = torch.Generator().manual_seed(5)
print("CIFAR öznitelikleri (512B), kapsama yarıçapı max_i min_j ||x_i - x_j||:")
print("  k | greedy k-merkez | rastgele (10 tohum ort.) | rastgele en iyisi")
R_G = {}
for k in (50, 100, 200, 500):
    sg, yarg = k_merkez(Fh, k, ilk=0)
    rs = [yaricap(Fh, torch.randperm(len(Fh), generator=torch.Generator().manual_seed(s))[:k].numpy()) for s in range(10)]
    R_G[k] = (yaricap(Fh, sg), np.mean(rs))
    print(f"  {k:3d} | {yaricap(Fh, sg):.4f} | {np.mean(rs):.4f} | {np.min(rs):.4f}")
# rastgele izdüşüm (Johnson-Lindenstrauss) d* = 128
tohum(6)
Pr = torch.randn(512, 128, device=cihaz) / math.sqrt(128)
Fp = Fh @ Pr
oran_d = torch.cdist(Fh[:300], Fh[:300]); oran_p = torch.cdist(Fp[:300], Fp[:300])
iu = torch.triu_indices(300, 300, 1)
rr = (oran_p[iu[0], iu[1]] / oran_d[iu[0], iu[1]]).cpu().numpy()
print(f"JL izdüşümü 512 -> 128: uzaklık oranı ortalama {rr.mean():.4f}, std {rr.std():.4f}, aralık [{rr.min():.3f}, {rr.max():.3f}]")
t = time.time(); s512, _ = k_merkez(Fh, 500, ilk=0); t512 = time.time() - t
t = time.time(); s128, _ = k_merkez(Fp, 500, ilk=0); t128 = time.time() - t
print(f"k = 500 seçim: 512B yarıçap (özgün uzayda) {yaricap(Fh, s512):.4f} süre {t512:.2f} s; 128B ile seçim, yarıçap (özgün uzayda) {yaricap(Fh, s128):.4f} süre {t128:.2f} s; ortak seçim {len(set(s512.tolist()) & set(s128.tolist()))}/500")

# ============================================================================ 7. etiket hatası
baslik("7. Etiket hatasını yüksek kayıpla bulma (CIFAR-10 havuzu)")


def gurultu(y, oran, seed):
    r = np.random.default_rng(seed)
    y2 = y.copy(); k = r.random(len(y)) < oran
    y2[k] = (y[k] + r.integers(1, 10, k.sum())) % 10
    return y2, k


def auroc(skor, pozitif):
    return float(stats.mannwhitneyu(skor[pozitif], skor[~pozitif]).statistic / (pozitif.sum() * (~pozitif).sum()))


print("gürültü oranı | kayıp türü | AUROC | en yüksek kayıplı 1000'de gerçek hata oranı | ilk %10'da yakalanan hata oranı")
for oran_ in (0.05, 0.10, 0.20):
    yn, kirli = gurultu(Yhav, oran_, 7)
    yn_t = torch.from_numpy(yn).to(cihaz)
    # içeride: tüm havuzla eğit, aynı havuzda kayıp
    Wb = egit_bas(Fhav, yn_t)
    kay_ic = F.cross_entropy(Fhav @ Wb[0] + Wb[1], yn_t, reduction="none").cpu().numpy()
    # katlama dışı: 5 katlama
    kay_dis = np.zeros(len(yn))
    kat = np.random.default_rng(8).permutation(len(yn)) % 5
    for f in range(5):
        tr = torch.from_numpy(np.where(kat != f)[0]).to(cihaz); va = torch.from_numpy(np.where(kat == f)[0]).to(cihaz)
        Wb = egit_bas(Fhav[tr], yn_t[tr])
        kay_dis[va.cpu().numpy()] = F.cross_entropy(Fhav[va] @ Wb[0] + Wb[1], yn_t[va], reduction="none").cpu().numpy()
    for ad_, kay in (("içeride", kay_ic), ("katlama dışı", kay_dis)):
        sira = np.argsort(-kay)
        ust = sira[:1000]; yuz = sira[:1000]
        print(f"  {oran_:.2f} | {ad_:12s} | {auroc(kay, kirli):.4f} | {kirli[ust].mean():.4f} | {kirli[sira[:1000]].sum()/kirli.sum():.4f}")
    if oran_ == 0.10:
        kay_son = kay_dis; kirli_son = kirli
print(f"  (temiz etiketli havuzda katlama dışı kayıp hatası: model doğruluğu ~{dogruluk(tam):.2f} olduğundan, yüksek kayıplı örneklerin bir kısmı gerçek etiket hatası değil, zor örnektir)")

# ============================================================================ 8. aktif öğrenme döngüsü
baslik("8. Aktif öğrenme döngüsü: CIFAR-10 havuzu (10000), test (10000)")
BOYUTLAR = [100, 150, 200, 250, 300, 350, 400, 450, 500, 600, 700, 800, 900, 1000]
TOHUMLAR = [0] if HIZLI else [0, 1, 2, 3, 4]
STRAT = ["rastgele", "en düşük güven", "marj", "entropi", "k-merkez", "marj + k-merkez"]


def sec_strateji(ad, Wb, etiketli, b, rng_t):
    n = len(Fhav)
    maske = np.ones(n, bool); maske[etiketli] = False
    aday = np.where(maske)[0]
    if ad == "rastgele":
        return rng_t.choice(aday, b, replace=False)
    p = olasilik(Fhav[aday], Wb).cpu().numpy().astype(np.float64)
    if ad == "k-merkez":
        yeni, _ = k_merkez(Fhav, b, etiketli=etiketli)
        return yeni
    if ad == "en düşük güven":
        sk = en_dusuk_guven(p)
    elif ad == "marj":
        sk = -marj(p)
    elif ad == "entropi":
        sk = entropi(p)
    elif ad == "marj + k-merkez":
        sk = -marj(p)
        on = aday[np.argsort(-sk)[:3 * b]]            # en belirsiz 3b aday
        Xon = Fhav[torch.as_tensor(on, device=cihaz)]
        # çeşitlilik: seçili küme = etiketli + yeni; aday uzayında k-merkez
        mind = torch.cdist(Xon, Fhav[torch.as_tensor(etiketli, device=cihaz)]).min(1).values
        yeni = []
        for _ in range(b):
            j = int(mind.argmax()); yeni.append(on[j])
            mind = torch.minimum(mind, torch.cdist(Xon, Xon[j:j + 1])[:, 0]); mind[j] = -1
        return np.array(yeni)
    return aday[np.argsort(-sk)[:b]]


def dongu(strateji, tohum_, boyutlar, ilk_n):
    r = np.random.default_rng(1000 + tohum_)
    etiketli = r.choice(len(Fhav), ilk_n, replace=False)
    acc = {}
    Wb = egit_bas(Fhav[torch.as_tensor(etiketli, device=cihaz)], Yhav_t[torch.as_tensor(etiketli, device=cihaz)])
    if ilk_n in boyutlar:
        acc[ilk_n] = dogruluk(Wb)
    for hedef in [x for x in boyutlar if x > ilk_n]:
        yeni = sec_strateji(strateji, Wb, etiketli, hedef - len(etiketli), r)
        assert len(set(yeni.tolist()) & set(etiketli.tolist())) == 0 and len(set(yeni.tolist())) == len(yeni)
        etiketli = np.concatenate([etiketli, yeni])
        ix = torch.as_tensor(etiketli, device=cihaz)
        Wb = egit_bas(Fhav[ix], Yhav_t[ix])
        acc[hedef] = dogruluk(Wb)
    return acc


t = time.time()
EGRI = {}
for st in STRAT:
    tum = [dongu(st, s, BOYUTLAR, 100) for s in TOHUMLAR]
    EGRI[st] = np.array([[a[b] for b in BOYUTLAR] for a in tum])
print(f"süre {time.time()-t:.1f} s; başlangıç 100 rastgele etiket, her tur sonunda baş sıfırdan eğitilir, 5 tohum")
print("doğruluk (ortalama ± std, 5 tohum):")
ust = "etiket | " + " | ".join(f"{s:>15s}" for s in STRAT)
print(ust)
for j, b in enumerate(BOYUTLAR):
    print(f"{b:6d} | " + " | ".join(f"{EGRI[s][:, j].mean():.4f}±{EGRI[s][:, j].std():.4f}" for s in STRAT))
print("rastgeleye göre fark (yüzde puanı), eşleşmiş tohumlar; t-testi p değeri:")
for s in STRAT[1:]:
    fark_ = EGRI[s] - EGRI["rastgele"]
    ort_ = fark_.mean(0) * 100
    p_ = [stats.ttest_1samp(fark_[:, j], 0).pvalue for j in range(len(BOYUTLAR))]
    print(f"  {s:16s}: 300 etikette {ort_[4]:+.2f} (p={p_[4]:.3f}); 500: {ort_[8]:+.2f} (p={p_[8]:.3f}); 1000: {ort_[-1]:+.2f} (p={p_[-1]:.3f}); ortalama fark {ort_.mean():+.2f}")
# etiket tasarrufu: rastgele eğrisinin 1000 etiketteki doğruluğuna ulaşmak için gereken etiket
print("etiket tasarrufu: hedef doğruluk = rastgelenin 600 ve 1000 etiketteki ortalaması; hedefe ilk ulaşılan boyut (ortalama eğri)")
for hedef_b in (600, 1000):
    hdf = EGRI["rastgele"][:, BOYUTLAR.index(hedef_b)].mean()
    for s in STRAT:
        ort_egri = EGRI[s].mean(0)
        ix = np.where(ort_egri >= hdf)[0]
        print(f"  hedef {hdf:.4f} (rastgele, {hedef_b} etiket): {s:16s} -> " + (f"{BOYUTLAR[ix[0]]} etiket" if len(ix) else "ulaşılmadı"))
# seçilen kümenin sınıf dengesi (tek tohum, marj, 500 etiket)
r = np.random.default_rng(1000)
et = r.choice(len(Fhav), 100, replace=False)
Wb = egit_bas(Fhav[torch.as_tensor(et, device=cihaz)], Yhav_t[torch.as_tensor(et, device=cihaz)])
yeni = sec_strateji("marj", Wb, et, 400, r)
sayim_marj = np.bincount(Yhav[np.concatenate([et, yeni])], minlength=10)
yeni = sec_strateji("k-merkez", Wb, et, 400, r)
sayim_km = np.bincount(Yhav[np.concatenate([et, yeni])], minlength=10)
print(f"500 etikette sınıf sayıları (tohum 0): marj {sayim_marj.tolist()}; k-merkez {sayim_km.tolist()}")

# ============================================================================ 9. soğuk başlangıç
baslik("9. Soğuk başlangıç: başlangıç etiketi 10, 50, 200; hedef 500 etiket")
HB = [200, 300, 500]
print("başlangıç | strateji | 200 | 300 | 500 etikette doğruluk (5 tohum ort.)")
SOGUK = {}
for ilk in (10, 50, 200):
    bs_ = [x for x in HB if x > ilk]
    for st in ("rastgele", "marj", "marj + k-merkez"):
        tum = [dongu(st, s, [ilk] + bs_ if ilk not in bs_ else bs_, ilk) for s in TOHUMLAR]
        SOGUK[(ilk, st)] = {b: np.mean([a[b] for a in tum]) for b in tum[0]}
        d = SOGUK[(ilk, st)]
        print(f"  {ilk:4d} | {st:16s} | " + " | ".join((f"{d[b]:.4f}" if b in d else "   -  ") for b in HB))

# ============================================================================ 10. video kareleri
baslik("10. Video kareleri: art arda benzer kareleri eleme (vtest.avi)")
cap = cv2.VideoCapture(str(VERI.parent.parent / "asama-4" / "veri" / "opencv" / "vtest.avi"))
kareler = []
while True:
    ok, f = cap.read()
    if not ok:
        break
    kareler.append(cv2.cvtColor(cv2.resize(f, (224, 168)), cv2.COLOR_BGR2RGB))
cap.release()
V = np.stack(kareler)
print(f"kare sayısı {len(V)}, boyut {V.shape[1:]}")
enc = timm.create_model("resnet18.a1_in1k", pretrained=True, num_classes=0).to(cihaz).eval()
with torch.inference_mode():
    fv = []
    for s in range(0, len(V), 100):
        x = torch.from_numpy(V[s:s + 100]).permute(0, 3, 1, 2).float().div(255).to(cihaz)
        fv.append(enc((x - ORT) / STD).float())
    fv = F.normalize(torch.cat(fv), dim=1)
del enc
torch.cuda.empty_cache()


def ardisik_ele(Fv, delta):
    """Kareyi, son tutulan kareye öklid uzaklığı (birim vektörlerde) > delta ise tut."""
    tut = [0]
    for i in range(1, len(Fv)):
        if float((Fv[i] - Fv[tut[-1]]).norm()) > delta:
            tut.append(i)
    return np.array(tut)


dk = torch.cdist(fv[:-1], fv[1:]).diagonal() if False else (fv[1:] - fv[:-1]).norm(dim=1)
print(f"art arda kareler arası uzaklık: ortalama {dk.mean():.4f}, ortanca {dk.median():.4f}, en büyük {dk.max():.4f}")
print("delta | tutulan | oran | kapsama yarıçapı (tüm kareler -> en yakın tutulan) | eşit sayıda düzgün adım yarıçapı | eşit sayıda k-merkez yarıçapı")
for delta in (0.15, 0.25, 0.35, 0.50):
    tut = ardisik_ele(fv, delta)
    k = len(tut)
    dz = np.round(np.linspace(0, len(fv) - 1, k)).astype(int)
    kc, _ = k_merkez(fv, k, ilk=0)
    print(f"  {delta:.2f} | {k:4d} | {100*k/len(fv):5.1f}% | {yaricap(fv, tut):.4f} (<= delta) | {yaricap(fv, dz):.4f} | {yaricap(fv, kc):.4f}")

# ============================================================================ 11. şekiller
baslik("11. Şekiller")
fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
renk = {"rastgele": "0.4", "en düşük güven": "C1", "marj": "C0", "entropi": "C2", "k-merkez": "C3", "marj + k-merkez": "C4"}
for s in STRAT:
    m, sd_ = EGRI[s].mean(0) * 100, EGRI[s].std(0) * 100
    ax[0].plot(BOYUTLAR, m, "-o", ms=3, color=renk[s], label=s)
    ax[0].fill_between(BOYUTLAR, m - sd_, m + sd_, color=renk[s], alpha=0.12)
    ax[1].plot(BOYUTLAR, (EGRI[s] - EGRI["rastgele"]).mean(0) * 100, "-o", ms=3, color=renk[s], label=s)
ax[0].set_xlabel("etiket sayısı"); ax[0].set_ylabel("test doğruluğu (%)"); ax[0].set_title("CIFAR-10, dondurulmuş resnet18 + doğrusal baş"); ax[0].legend(); ax[0].grid(alpha=0.3)
ax[1].axhline(0, color="k", lw=0.8); ax[1].set_xlabel("etiket sayısı"); ax[1].set_ylabel("rastgeleye göre fark (yüzde puanı)"); ax[1].set_title("5 tohum ortalaması"); ax[1].grid(alpha=0.3)
fig.tight_layout(); fig.savefig(CIKTI / "0039_aktif_ogrenme_egri.png", dpi=130); plt.close(fig)

# 2B oyuncak: rastgele vs k-merkez vs marj (1 tur)
rng = np.random.default_rng(10)
mer = np.array([[0, 0], [4, 0.5], [2, 3.5]])
Xo = np.concatenate([rng.normal(m, 0.55, (150, 2)) for m in mer] + [rng.normal([6.5, 5.5], 0.3, (12, 2))])
Xo_t = torch.from_numpy(Xo)
kc, _ = k_merkez(Xo_t, 12, ilk=0)
rs = rng.choice(len(Xo), 12, replace=False)
fig, ax = plt.subplots(1, 2, figsize=(10, 4.4), sharex=True, sharey=True)
for a, sel, ad_ in ((ax[0], rs, "rastgele 12"), (ax[1], kc, "açgözlü k-merkez 12")):
    a.scatter(Xo[:, 0], Xo[:, 1], s=6, c="0.7"); a.scatter(Xo[sel, 0], Xo[sel, 1], s=60, c="C3", marker="x")
    a.set_title(f"{ad_}: kapsama yarıçapı {yaricap(Xo_t, sel):.2f}"); a.set_aspect("equal")
fig.tight_layout(); fig.savefig(CIKTI / "0039_kmerkez_oyuncak.png", dpi=130); plt.close(fig)
print(f"oyuncak 2B (450 + 12 aykırı nokta): rastgele 12 yarıçap {yaricap(Xo_t, rs):.4f}; k-merkez 12 yarıçap {yaricap(Xo_t, kc):.4f}; k-merkez aykırı kümeden seçilen: {int((kc >= 450).sum())}; rastgele: {int((rs >= 450).sum())}")
print("kaydedildi: 0039_aktif_ogrenme_egri.png, 0039_kmerkez_oyuncak.png")
print(f"toplam süre {time.time()-T0:.1f} s; tepe GPU bellek {torch.cuda.max_memory_allocated()/2**30:.2f} GB")
