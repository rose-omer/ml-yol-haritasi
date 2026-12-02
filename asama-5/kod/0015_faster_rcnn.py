"""Ders 0015 — İki aşamalı tespit: Faster R-CNN.

Bölümler:
  1. Elle örnekler (float64): çapa, kutu kodlama, IoU ve eşleme, smooth L1,
     çift doğrusal ara değerleme, RoI Pooling ve RoIAlign (4x4 harita), FPN seviyesi
  2. Çapa üretici sıfırdan: torchvision AnchorGenerator ile birebir; çapa sayıları
  3. Kutu kodlama ve kod çözme sıfırdan: gidiş-dönüş hatası, BoxCoder ile karşılaştırma
  4. Eşleme ve örnekleme: Matcher (0,7/0,3 ve 0,5/0,5), 1:1 ve 1:3 örnekleme
  5. Smooth L1: F.smooth_l1_loss ile değer ve gradyan
  6. RoIAlign ve RoI Pooling sıfırdan: torchvision.ops ile; nicemleme deneyi
  7. Faster R-CNN çıkarım akışı sıfırdan (torchvision ağırlıkları): FPN, RPN, RoIAlign,
     kafa, son işleme; model(x) ile karşılaştırma; iki aşamalı kayıp torchvision ile
  8. COCO val2017 alt kümesi (500 görüntü): kendi değerlendirici ve pycocotools;
     dört modelde hız-doğruluk; RPN önerilerinin geri çağırması
GPU, gpu_calistir.py ile çalıştırılır. Tohum sabit. Ağırlıklar asama-5/agirlik altına iner.
Veri: asama-5/veri/coco/annotations/instances_val2017.json ve val2017/ (sıralı ilk 500 görüntü).
"""
import contextlib
import importlib.metadata
import io
import json
import math
import os
import time
from pathlib import Path

KOK = Path(__file__).resolve().parents[2]                 # ml-yol-haritasi
os.environ.setdefault("TORCH_HOME", str(KOK / "asama-5/agirlik/torch"))

import cv2
import matplotlib
matplotlib.use("Agg")                                     # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
import torch
import torch.nn.functional as F
import torchvision
from torchvision.models import detection as tvd
from torchvision.models.detection import _utils as det_utils
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.image_list import ImageList
from torchvision.ops import boxes as box_ops
from torchvision.ops.poolers import LevelMapper

t_bas = time.time()
CIKTI = KOK / "asama-5/kod/cikti"
CIKTI.mkdir(exist_ok=True)
COCO_KOK = KOK / "asama-5/veri/coco"
CIHAZ = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0)
np.random.seed(0)
torch.backends.cudnn.allow_tf32 = False                   # TF32 kapalı: iki yol aynı float32
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.benchmark = False
np.set_printoptions(precision=6, suppress=True)
print(f"torch {torch.__version__}, torchvision {torchvision.__version__}, "
      f"pycocotools {importlib.metadata.version('pycocotools')}, cihaz {CIHAZ}")
if CIHAZ == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
GEC = lambda b: "GEÇTİ" if b else "KALDI"


# ================================================================ sıfırdan parçalar
def taban_capalar(boyutlar, oranlar, dtype=torch.float32):
    """Bir konumdaki çapalar, merkez (0, 0). oran r = h / w (torchvision kuralı).
    h = s*sqrt(r), w = s/sqrt(r): alan s^2 korunur. Köşeler tam sayıya yuvarlanır."""
    s = torch.as_tensor(boyutlar, dtype=dtype)
    r = torch.as_tensor(oranlar, dtype=dtype)
    h_or = torch.sqrt(r)
    w_or = 1 / h_or
    ws = (w_or[:, None] * s[None, :]).reshape(-1)          # sıra: önce oran, sonra boyut
    hs = (h_or[:, None] * s[None, :]).reshape(-1)
    return (torch.stack([-ws, -hs, ws, hs], dim=1) / 2).round()


def capa_uret(boyutlar, oranlar, izgaralar, adimlar, dtype=torch.float32):
    """Her seviye için (H*W*A, 4) çapa; sıra (y, x, çapa). Kaydırma = indis * adım."""
    hepsi = []
    for boy, (H, W), (sh, sw) in zip(boyutlar, izgaralar, adimlar):
        taban = taban_capalar(boy, oranlar, dtype)
        xs = torch.arange(W, dtype=torch.int32) * sw
        ys = torch.arange(H, dtype=torch.int32) * sh
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        kay = torch.stack([xx.reshape(-1), yy.reshape(-1), xx.reshape(-1), yy.reshape(-1)], 1)
        hepsi.append((kay.view(-1, 1, 4) + taban.view(1, -1, 4)).reshape(-1, 4))
    return hepsi


def kodla(gercek, capa, w=(1.0, 1.0, 1.0, 1.0)):
    """Faster R-CNN denklem (2): t = ((x-xa)/wa, (y-ya)/ha, ln(w/wa), ln(h/ha)), ağırlıklı."""
    wa = capa[:, 2] - capa[:, 0]; ha = capa[:, 3] - capa[:, 1]
    xa = capa[:, 0] + 0.5 * wa;   ya = capa[:, 1] + 0.5 * ha
    wg = gercek[:, 2] - gercek[:, 0]; hg = gercek[:, 3] - gercek[:, 1]
    xg = gercek[:, 0] + 0.5 * wg;     yg = gercek[:, 1] + 0.5 * hg
    return torch.stack([w[0] * (xg - xa) / wa, w[1] * (yg - ya) / ha,
                        w[2] * torch.log(wg / wa), w[3] * torch.log(hg / ha)], dim=1)


KIRPMA = math.log(1000.0 / 16)                            # exp taşmasını önleyen üst sınır


def coz(t, capa, w=(1.0, 1.0, 1.0, 1.0)):
    """kodla'nın tersi. t: (K, 4*S) (sınıf başına S kutu olabilir); çıkış (K, 4*S)."""
    wa = capa[:, 2] - capa[:, 0]; ha = capa[:, 3] - capa[:, 1]
    xa = capa[:, 0] + 0.5 * wa;   ya = capa[:, 1] + 0.5 * ha
    dx = t[:, 0::4] / w[0]; dy = t[:, 1::4] / w[1]
    dw = (t[:, 2::4] / w[2]).clamp(max=KIRPMA); dh = (t[:, 3::4] / w[3]).clamp(max=KIRPMA)
    x = dx * wa[:, None] + xa[:, None]; y = dy * ha[:, None] + ya[:, None]
    ww = torch.exp(dw) * wa[:, None];   hh = torch.exp(dh) * ha[:, None]
    return torch.stack([x - 0.5 * ww, y - 0.5 * hh, x + 0.5 * ww, y + 0.5 * hh], dim=2).flatten(1)


def iou_matrisi(a, b):
    """(M, 4) ve (N, 4) xyxy -> (M, N) IoU (Ders 0014)."""
    alan_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    alan_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    sol_ust = torch.max(a[:, None, :2], b[None, :, :2])
    sag_alt = torch.min(a[:, None, 2:], b[None, :, 2:])
    wh = (sag_alt - sol_ust).clamp(min=0)
    kesisim = wh[..., 0] * wh[..., 1]
    return kesisim / (alan_a[:, None] + alan_b[None, :] - kesisim)


def esle(iou, yuksek, dusuk, dusuk_kalite):
    """iou: (G, A). Çıkış (A,): eşleşen gerçek kutu indisi; -1 negatif, -2 yok sayılan.
    dusuk_kalite: her gerçek kutunun en yüksek IoU'lu çapa(lar)ı eşiğe bakmadan pozitif."""
    en_iyi, idx = iou.max(dim=0)
    sonuc = idx.clone()
    sonuc[en_iyi < dusuk] = -1
    sonuc[(en_iyi >= dusuk) & (en_iyi < yuksek)] = -2
    if dusuk_kalite:
        gt_en_iyi = iou.max(dim=1).values                   # her gerçek kutunun en iyi IoU'su
        _, capa_idx = torch.where(iou == gt_en_iyi[:, None])  # eşitlikleri de al
        sonuc[capa_idx] = idx[capa_idx]
    return sonuc


def ornekle(etiket, toplam, poz_oran):
    """etiket: >=1 pozitif, 0 negatif, <0 yok. torchvision ile aynı rastgele çağrı sırası."""
    poz = torch.where(etiket >= 1)[0]
    neg = torch.where(etiket == 0)[0]
    n_poz = min(poz.numel(), int(toplam * poz_oran))
    n_neg = min(neg.numel(), toplam - n_poz)
    p = poz[torch.randperm(poz.numel(), device=poz.device)[:n_poz]]
    n = neg[torch.randperm(neg.numel(), device=neg.device)[:n_neg]]
    return p, n


def smooth_l1(x, beta=1.0):
    """|x| < beta: 0.5 x^2 / beta; aksi hâlde |x| - 0.5 beta. beta=1: Fast R-CNN tanımı."""
    a = x.abs()
    return torch.where(a < beta, 0.5 * x * x / beta, a - 0.5 * beta)


def cift_dogrusal(harita, y, x):
    """harita: (C, H, W); y, x aynı biçimli tensörler. torchvision roi_align kenar kuralı."""
    C, H, W = harita.shape
    gecerli = ~((y < -1.0) | (y > H) | (x < -1.0) | (x > W))
    y = y.clamp(min=0); x = x.clamp(min=0)
    y0 = y.floor().long(); x0 = x.floor().long()
    ust_y = y0 >= H - 1; ust_x = x0 >= W - 1
    y0 = torch.where(ust_y, H - 1, y0); x0 = torch.where(ust_x, W - 1, x0)
    y = torch.where(ust_y, y0.to(y.dtype), y); x = torch.where(ust_x, x0.to(x.dtype), x)
    y1 = torch.where(ust_y, y0, y0 + 1); x1 = torch.where(ust_x, x0, x0 + 1)
    ly = y - y0; lx = x - x0; hy = 1 - ly; hx = 1 - lx
    v = lambda yy, xx: harita[:, yy, xx]
    deger = (hy * hx) * v(y0, x0) + (hy * lx) * v(y0, x1) + (ly * hx) * v(y1, x0) + (ly * lx) * v(y1, x1)
    return deger * gecerli


def roi_align_sifirdan(x, rois, cikis, olcek, ornek, hizali, parca=128):
    """x: (N, C, H, W); rois: (K, 5) = (görüntü no, x1, y1, x2, y2) görüntü koordinatında.
    ornek > 0: bölme başına ornek x ornek nokta; ornek <= 0: ceil(roi_boy / cikis) (uyarlamalı).
    hizali=True: koordinattan 0,5 çıkarılır (piksel merkezi kuralı)."""
    N, C, H, W = x.shape
    ph, pw = cikis
    ofs = 0.5 if hizali else 0.0
    b = rois[:, 0].long()
    x1 = rois[:, 1] * olcek - ofs; y1 = rois[:, 2] * olcek - ofs
    x2 = rois[:, 3] * olcek - ofs; y2 = rois[:, 4] * olcek - ofs
    rw = x2 - x1; rh = y2 - y1
    if not hizali:                                          # eski davranış: en az 1 hücre
        rw = rw.clamp(min=1.0); rh = rh.clamp(min=1.0)
    bw = rw / pw; bh = rh / ph
    if ornek > 0:
        gh = torch.full_like(b, ornek); gw = torch.full_like(b, ornek)
    else:
        gh = torch.ceil(rh / ph).long(); gw = torch.ceil(rw / pw).long()
    duz = x.permute(0, 2, 3, 1).reshape(N * H * W, C)       # satır = (görüntü, y, x)
    cik = x.new_zeros(rois.shape[0], C, ph, pw)
    ciftler = torch.unique(torch.stack([gh, gw], 1), dim=0)
    for g_h, g_w in ciftler.tolist():
        if g_h == 0 or g_w == 0:
            continue                                       # örnek nokta yok: çıkış 0
        tum = torch.where((gh == g_h) & (gw == g_w))[0]
        for bas in range(0, tum.numel(), parca):
            i = tum[bas:bas + parca]
            iy = torch.arange(g_h, device=x.device, dtype=x.dtype)
            ix = torch.arange(g_w, device=x.device, dtype=x.dtype)
            py = torch.arange(ph, device=x.device, dtype=x.dtype)
            px = torch.arange(pw, device=x.device, dtype=x.dtype)
            # y: (k, ph, gh); x: (k, pw, gw) — torchvision ile aynı ifade sırası
            Y = (y1[i, None, None] + py[None, :, None] * bh[i, None, None]
                 + (iy[None, None, :] + 0.5) * bh[i, None, None] / g_h)
            X = (x1[i, None, None] + px[None, :, None] * bw[i, None, None]
                 + (ix[None, None, :] + 0.5) * bw[i, None, None] / g_w)
            Y = Y[:, :, :, None, None].expand(-1, ph, g_h, pw, g_w)
            X = X[:, None, None, :, :].expand(-1, ph, g_h, pw, g_w)
            gecerli = ~((Y < -1.0) | (Y > H) | (X < -1.0) | (X > W))
            Yc = Y.clamp(min=0); Xc = X.clamp(min=0)
            y0 = Yc.floor().long(); x0 = Xc.floor().long()
            uy = y0 >= H - 1; ux = x0 >= W - 1
            y0 = torch.where(uy, H - 1, y0); x0 = torch.where(ux, W - 1, x0)
            Yc = torch.where(uy, y0.to(x.dtype), Yc); Xc = torch.where(ux, x0.to(x.dtype), Xc)
            y1i = torch.where(uy, y0, y0 + 1); x1i = torch.where(ux, x0, x0 + 1)
            ly = Yc - y0; lx = Xc - x0; hy = 1 - ly; hx = 1 - lx
            taban = (b[i] * H * W)[:, None, None, None, None]
            def al(yy, xx):
                return duz[(taban + yy * W + xx).reshape(-1)].view(*yy.shape, C)
            deger = ((hy * hx * gecerli)[..., None] * al(y0, x0) + (hy * lx * gecerli)[..., None] * al(y0, x1i)
                     + (ly * hx * gecerli)[..., None] * al(y1i, x0) + (ly * lx * gecerli)[..., None] * al(y1i, x1i))
            # deger: (k, ph, gh, pw, gw, C) -> bölme içi ortalama
            cik[i] = (deger.sum(dim=(2, 4)) / max(g_h * g_w, 1)).permute(0, 3, 1, 2)
    return cik


def c_yuvarla(v):
    """C round(): yarımı sıfırdan uzağa yuvarlar (torch.round yarımı çifte yuvarlar)."""
    return math.floor(v + 0.5) if v >= 0 else -math.floor(-v + 0.5)


def roi_pool_sifirdan(x, rois, cikis, olcek):
    """Fast R-CNN RoI Pooling (torchvision kuralı): köşe ve bölme sınırları tam sayıya nicemlenir."""
    N, C, H, W = x.shape
    ph, pw = cikis
    cik = x.new_zeros(rois.shape[0], C, ph, pw)
    for k, (b, xa, ya, xb, yb) in enumerate(rois.tolist()):
        xs, ys = c_yuvarla(xa * olcek), c_yuvarla(ya * olcek)
        xe, ye = c_yuvarla(xb * olcek), c_yuvarla(yb * olcek)
        rw = max(xe - xs + 1, 1); rh = max(ye - ys + 1, 1)
        bh = rh / ph; bw = rw / pw
        for i in range(ph):
            h0 = min(max(math.floor(i * bh) + ys, 0), H); h1 = min(max(math.ceil((i + 1) * bh) + ys, 0), H)
            for j in range(pw):
                w0 = min(max(math.floor(j * bw) + xs, 0), W); w1 = min(max(math.ceil((j + 1) * bw) + xs, 0), W)
                if h1 > h0 and w1 > w0:
                    cik[k, :, i, j] = x[int(b), :, h0:h1, w0:w1].amax(dim=(1, 2))
    return cik


def seviye_ata(kutular, k0=4, kanonik=224, kmin=2, kmax=5):
    """FPN denklem (1): k = floor(k0 + log2(sqrt(wh)/224)), [kmin, kmax]'a kırpılır."""
    s = torch.sqrt((kutular[:, 2] - kutular[:, 0]) * (kutular[:, 3] - kutular[:, 1]))
    k = torch.floor(k0 + torch.log2(s / kanonik) + torch.tensor(1e-6, dtype=s.dtype))
    return k.clamp(kmin, kmax)


# ================================================================ 1. elle örnekler
print("\n=== 1. Elle örnekler (float64) ===")
d64 = torch.float64
taban = taban_capalar([128], [0.5, 1.0, 2.0], d64)
print("1a. taban çapalar, s=128, r=h/w=(0.5, 1, 2):\n", taban.numpy())
print("    yuvarlamasız r=0.5: w = 128/sqrt(0.5) =", 128 / math.sqrt(0.5), " h =", 128 * math.sqrt(0.5))
print("    alanlar (yuvarlanmış):", ((taban[:, 2] - taban[:, 0]) * (taban[:, 3] - taban[:, 1])).numpy())
kay = torch.tensor([3 * 16, 2 * 16, 3 * 16, 2 * 16], dtype=d64)  # konum (i=2, j=3), adım 16
print("    konum (i=2, j=3), adım 16 -> kaydırma (48, 32):\n", (taban + kay).numpy())

A = torch.tensor([[20., 10., 120., 60.]], dtype=d64)        # çapa
B = torch.tensor([[30., 5., 150., 85.]], dtype=d64)         # gerçek kutu
t1 = kodla(B, A)
t10 = kodla(B, A, (10., 10., 5., 5.))
print("1b. t (ağırlık 1)       =", t1.numpy().ravel())
print("    t (ağırlık 10,10,5,5) =", t10.numpy().ravel())
print("    kod çözme (ağırlık 1) =", coz(t1, A).numpy().ravel(),
      " (10,10,5,5) =", coz(t10, A, (10., 10., 5., 5.)).numpy().ravel())

G = torch.tensor([[30., 5., 150., 85.], [200., 100., 260., 160.]], dtype=d64)
Ac = torch.tensor([[20., 10., 120., 60.], [40., 0., 150., 90.],
                   [190., 90., 250., 150.], [300., 300., 400., 400.]], dtype=d64)
I = iou_matrisi(G, Ac)
print("1c. IoU (satır: g1, g2; sütun: a1..a4):\n", I.numpy())
print("    RPN eşleme (0.7/0.3, düşük kalite açık):", esle(I, 0.7, 0.3, True).tolist(),
      " kapalı:", esle(I, 0.7, 0.3, False).tolist())
print("    kafa eşleme (0.5/0.5):", esle(I, 0.5, 0.5, False).tolist(), "  (-1 negatif, -2 yok sayılan)")

xs = torch.tensor([0.05, 0.5, 2.0], dtype=d64, requires_grad=True)
for beta in (1.0, 1 / 9):
    l = smooth_l1(xs, beta)
    (g,) = torch.autograd.grad(l.sum(), xs)
    print(f"1d. smooth L1, beta={beta:.6f}: değer {l.detach().numpy()}  gradyan {g.numpy()}")
t_tahmin = torch.tensor([[0.1, 0.25, 0.2, 0.3]], dtype=d64)
fark = t_tahmin - t1
print("    tahmin - hedef =", fark.numpy().ravel(), " L_reg(beta=1) =", smooth_l1(fark).sum().item(),
      " L2 yarısı =", (0.5 * fark ** 2).sum().item())
print("    terimler (beta=1/9) =", smooth_l1(fark, 1 / 9).numpy().ravel(),
      " L_reg(beta=1/9) =", smooth_l1(fark, 1 / 9).sum().item())

V = torch.tensor([[1., 2., 0.], [3., 5., 4.], [0., 6., 2.]], dtype=d64)
deger = cift_dogrusal(V[None], torch.tensor(1.3, dtype=d64), torch.tensor(0.6, dtype=d64))
# aynı noktayı roi_align ile: sıfır genişlikli kutu, 1x1 çıkış, tek örnek, aligned=True -> nokta (x+0.5)-0.5
tv_nokta = torchvision.ops.roi_align(V[None, None], torch.tensor([[0., 1.1, 1.8, 1.1, 1.8]], dtype=d64),
                                     (1, 1), 1.0, 1, True)
print("1e. çift doğrusal f(x=0.6, y=1.3) =", deger.item(), " roi_align ile =", tv_nokta.item())

X = (4 * torch.arange(4, dtype=d64)[:, None] + torch.arange(4, dtype=d64)[None, :])[None, None]
roi = torch.tensor([[0., 8., 8., 40., 40.]], dtype=d64)    # görüntüde 8..40, adım 16
print("1f. harita x_ij = 4i + j:\n", X[0, 0].numpy())
print("    RoI Pooling 2x2 (sıfırdan):", roi_pool_sifirdan(X, roi, (2, 2), 1 / 16)[0, 0].numpy().ravel(),
      " torchvision:", torchvision.ops.roi_pool(X, roi, (2, 2), 1 / 16)[0, 0].numpy().ravel())
for hz in (True, False):
    o = roi_align_sifirdan(X, roi, (2, 2), 1 / 16, 2, hz)[0, 0]
    o_tv = torchvision.ops.roi_align(X, roi, (2, 2), 1 / 16, 2, hz)[0, 0]
    print(f"    RoIAlign aligned={hz} (sıfırdan):", o.numpy().ravel(), " torchvision:", o_tv.numpy().ravel())

kut = torch.tensor([[0, 0, 32, 32], [0, 0, 112, 112], [0, 0, 224, 224], [0, 0, 300, 300],
                    [0, 0, 448, 448], [0, 0, 600, 500], [0, 0, 1000, 1000]], dtype=d64)
print("1g. FPN seviyesi: kenar sqrt(wh) =", torch.sqrt((kut[:, 2]) * (kut[:, 3])).numpy().round(2),
      "\n    k0 + log2(s/224) =", (4 + torch.log2(torch.sqrt(kut[:, 2] * kut[:, 3]) / 224)).numpy(),
      "\n    k =", seviye_ata(kut).numpy(),
      " torchvision LevelMapper =", (LevelMapper(2, 5)([kut.float()]) + 2).numpy())


# ================================================================ 2. çapa üretici
print("\n=== 2. Çapa üretici ===")
boyutlar = ((32,), (64,), (128,), (256,), (512,))
oranlar = (0.5, 1.0, 2.0)
gorsel_boy = (800, 1216)                                    # dolgulu tensör (32'nin katı)
izgaralar = [(200, 304), (100, 152), (50, 76), (25, 38), (13, 19)]
adimlar = [(gorsel_boy[0] // h, gorsel_boy[1] // w) for h, w in izgaralar]
bizim = capa_uret(boyutlar, oranlar, izgaralar, adimlar)
uretec = AnchorGenerator(boyutlar, (oranlar,) * 5)
il = ImageList(torch.zeros(1, 3, *gorsel_boy), [(800, 1199)])
tv = uretec(il, [torch.zeros(1, 1, h, w) for h, w in izgaralar])[0]
bizim_hepsi = torch.cat(bizim)
print("adımlar (y, x):", adimlar, " seviye başına çapa:", [len(b) for b in bizim],
      " toplam:", len(bizim_hepsi))
print("torchvision ile birebir eşit:", torch.equal(bizim_hepsi, tv), f"-> {GEC(torch.equal(bizim_hepsi, tv))}")
print("P2 ilk 3 çapa (konum 0,0):\n", bizim[0][:3].numpy(), "\nP2 konum (0,1) ilk çapa:", bizim[0][3].numpy())
# makaledeki tek ölçekli düzen: 600x1000 görüntü, adım 16, 3 boyut x 3 oran
tek = capa_uret([(128, 256, 512)], oranlar, [(38, 63)], [(16, 16)])[0]
icerde = ((tek[:, 0] >= 0) & (tek[:, 1] >= 0) & (tek[:, 2] <= 1000) & (tek[:, 3] <= 600)).sum().item()
print(f"tek ölçek 600x1000 (38x63 ızgara, k=9): {len(tek)} çapa, sınırı aşmayan {icerde}")


# ================================================================ 3. kodlama / kod çözme
print("\n=== 3. Kutu kodlama ve kod çözme ===")
g = torch.Generator().manual_seed(1)
def rastgele_kutu(n, gen):
    xy = torch.rand(n, 2, generator=gen, dtype=d64) * 800
    wh = torch.rand(n, 2, generator=gen, dtype=d64) * 384 + 16   # oran en çok 25 < 1000/16
    return torch.cat([xy, xy + wh], 1)
capa_r = rastgele_kutu(100000, g); gt_r = rastgele_kutu(100000, g)
for ag in ((1., 1., 1., 1.), (10., 10., 5., 5.)):
    t = kodla(gt_r, capa_r, ag)
    geri = coz(t, capa_r, ag)
    kod_tv = det_utils.BoxCoder(ag).encode_single(gt_r, capa_r)
    coz_tv = det_utils.BoxCoder(ag).decode_single(t, capa_r)
    print(f"ağırlık {ag}: gidiş-dönüş en büyük hata {(geri - gt_r).abs().max().item():.3e}; "
          f"BoxCoder kodlama farkı {(t - kod_tv).abs().max().item():.3e}, "
          f"kod çözme farkı {(geri - coz_tv).abs().max().item():.3e}; "
          f"|t| ort. {t.abs().mean(0).numpy()}")
hata32 = (coz(kodla(gt_r.float(), capa_r.float()), capa_r.float()) - gt_r.float()).abs().max().item()
print(f"float32 gidiş-dönüş en büyük hata {hata32:.3e} px (eşik 1e-3) -> {GEC(hata32 < 1e-3)}")
asiri = coz(torch.tensor([[0., 0., 10., 10.]], dtype=d64), torch.tensor([[0., 0., 16., 16.]], dtype=d64))
print("t_w = t_h = 10 kırpılır: kutu =", asiri.numpy().ravel(), " (en büyük 16 * 1000/16 = 1000)")


# ================================================================ modeli ve görüntüyü yükle
print("\n=== Model ve örnek görüntü ===")
GT_YOL = COCO_KOK / "annotations/instances_val2017.json"
with contextlib.redirect_stdout(io.StringIO()):
    coco_gt = COCO(str(GT_YOL))
IMG_IDS = sorted(coco_gt.getImgIds())[:500]
KAT_AD = {c["id"]: c["name"] for c in coco_gt.loadCats(coco_gt.getCatIds())}

def goruntu_oku(img_id):
    yol = COCO_KOK / "val2017" / f"{img_id:012d}.jpg"
    b = cv2.imread(str(yol))
    return torch.from_numpy(cv2.cvtColor(b, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).contiguous()

def hedef_al(img_id):
    anns = coco_gt.loadAnns(coco_gt.getAnnIds(imgIds=img_id, iscrowd=False))
    k = torch.tensor([[a["bbox"][0], a["bbox"][1], a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3]]
                      for a in anns if a["bbox"][2] > 1 and a["bbox"][3] > 1], dtype=torch.float32)
    e = torch.tensor([a["category_id"] for a in anns if a["bbox"][2] > 1 and a["bbox"][3] > 1])
    return {"boxes": k, "labels": e}

agirlik_v1 = tvd.FasterRCNN_ResNet50_FPN_Weights.COCO_V1
model = tvd.fasterrcnn_resnet50_fpn(weights=agirlik_v1).eval().to(CIHAZ)
ORNEK_ID = 139
img = goruntu_oku(ORNEK_ID)
x_img = img.float().div(255).to(CIHAZ)
hedef = hedef_al(ORNEK_ID)
print(f"görüntü {ORNEK_ID}: boyut {tuple(img.shape[1:])}, gerçek kutu {len(hedef['boxes'])}")


# ================================================================ 4. eşleme ve örnekleme
print("\n=== 4. Eşleme ve örnekleme ===")
with torch.no_grad():
    il, hedef_t = model.transform([x_img], [{k: v.to(CIHAZ) for k, v in hedef.items()}])
    oz = model.backbone(il.tensors)
    capalar = model.rpn.anchor_generator(il, list(oz.values()))[0]
gtb = hedef_t[0]["boxes"]
print(f"yeniden boyut {il.image_sizes[0]}, dolgulu tensör {tuple(il.tensors.shape[-2:])}, "
      f"çapa {len(capalar)}")
I = iou_matrisi(gtb, capalar)
e_biz = esle(I, 0.7, 0.3, True)
e_tv = det_utils.Matcher(0.7, 0.3, True)(box_ops.box_iou(gtb, capalar))
print("RPN eşleme torchvision Matcher ile aynı:", torch.equal(e_biz, e_tv), f"-> {GEC(torch.equal(e_biz, e_tv))}")
e_kat = esle(I, 0.7, 0.3, False)
print(f"pozitif {int((e_biz >= 0).sum())} (yalnız IoU>=0.7: {int((e_kat >= 0).sum())}), "
      f"negatif {int((e_biz == -1).sum())}, yok sayılan {int((e_biz == -2).sum())}")
en_iyi = I.max(dim=1).values
print("her gerçek kutunun en iyi çapa IoU'su:", en_iyi.cpu().numpy().round(3),
      f"\n0.7'ye ulaşmayan gerçek kutu: {int((en_iyi < 0.7).sum())} / {len(gtb)}")
etiket_rpn = torch.where(e_biz >= 0, 1, torch.where(e_biz == -1, 0, -1))
torch.manual_seed(5); p_b, n_b = ornekle(etiket_rpn, 256, 0.5)
torch.manual_seed(5); pm, nm = det_utils.BalancedPositiveNegativeSampler(256, 0.5)([etiket_rpn])
ayni = torch.equal(torch.where(pm[0])[0], p_b.sort().values) and torch.equal(torch.where(nm[0])[0], n_b.sort().values)
print(f"RPN örnekleme (256, %50): pozitif {len(p_b)}, negatif {len(n_b)}; torchvision ile aynı: {ayni}")
with torch.no_grad():
    oneriler_tv = model.rpn(il, oz)[0][0]
oneri_gt = torch.cat([oneriler_tv, gtb])
e_kafa = esle(iou_matrisi(gtb, oneri_gt), 0.5, 0.5, False)
etiket_kafa = torch.where(e_kafa >= 0, hedef_t[0]["labels"][e_kafa.clamp(min=0)], 0)
torch.manual_seed(5); p_k, n_k = ornekle(etiket_kafa, 512, 0.25)
print(f"kafa: öneri {len(oneriler_tv)} + gerçek {len(gtb)}; IoU>=0.5 pozitif {int((e_kafa >= 0).sum())}; "
      f"örnek (512, %25): pozitif {len(p_k)}, negatif {len(n_k)}, oran 1:{len(n_k) / max(len(p_k), 1):.2f}")


# ================================================================ 5. smooth L1
print("\n=== 5. Smooth L1 ===")
z = (torch.randn(1000, dtype=d64) * 0.5).requires_grad_(True)
for beta in (1.0, 1 / 9):
    a = smooth_l1(z, beta); b = F.smooth_l1_loss(z, torch.zeros_like(z), beta=beta, reduction="none")
    (ga,) = torch.autograd.grad(a.sum(), z); (gb,) = torch.autograd.grad(b.sum(), z)
    print(f"beta={beta:.4f}: değer farkı {(a - b).abs().max().item():.1e}, gradyan farkı {(ga - gb).abs().max().item():.1e}, "
          f"|gradyan| en büyük {ga.abs().max().item():.3f}")


# ================================================================ 6. RoIAlign ve RoI Pooling
print("\n=== 6. RoIAlign ve RoI Pooling sıfırdan ===")
gg = torch.Generator().manual_seed(2)
xo = torch.randn(2, 8, 20, 30, generator=gg, dtype=d64)
K = 200
r_xy = torch.rand(K, 2, generator=gg, dtype=d64) * torch.tensor([260., 180.], dtype=d64) - 20
r_wh = torch.rand(K, 2, generator=gg, dtype=d64) * 120 + 0.5
r_wh[:10] = torch.rand(10, 2, generator=gg, dtype=d64) * 3   # birkaç çok küçük kutu
rois_r = torch.cat([torch.randint(0, 2, (K, 1), generator=gg).to(d64), r_xy, r_xy + r_wh], 1)
for hz in (False, True):
    for orn in (2, 0):
        a = roi_align_sifirdan(xo, rois_r, (7, 7), 1 / 8, orn, hz)
        b = torchvision.ops.roi_align(xo, rois_r, (7, 7), 1 / 8, orn if orn > 0 else -1, hz)
        print(f"CPU float64 aligned={hz!s:5} sampling={orn if orn else 'uyarlamalı'}: en büyük fark {(a - b).abs().max().item():.2e}")
a = roi_pool_sifirdan(xo, rois_r, (7, 7), 1 / 8); b = torchvision.ops.roi_pool(xo, rois_r, (7, 7), 1 / 8)
print(f"RoI Pooling CPU float64: en büyük fark {(a - b).abs().max().item():.2e}")
xg = torch.randn(2, 256, 50, 76, generator=gg).to(CIHAZ)
rg = rois_r.float().to(CIHAZ) * torch.tensor([1, 2, 2, 2, 2.], device=CIHAZ)
a = roi_align_sifirdan(xg, rg, (7, 7), 1 / 16, 2, False); b = torchvision.ops.roi_align(xg, rg, (7, 7), 1 / 16, 2, False)
fark_gpu = (a - b).abs().max().item()
print(f"{CIHAZ} float32 (256 kanal, 200 RoI): en büyük fark {fark_gpu:.2e} (eşik 1e-4) -> {GEC(fark_gpu < 1e-4)}")

# nicemleme deneyi: 64x64 kutu x yönünde 0..32 px kayar, adım 16
yumusak = torch.zeros(1, 1, 24, 24, dtype=d64)
yy, xx = torch.meshgrid(torch.arange(24, dtype=d64), torch.arange(24, dtype=d64), indexing="ij")
yumusak[0, 0] = torch.sin(xx / 3.0) + 0.5 * torch.cos(yy / 4.0)
deltalar = np.arange(0, 32.01, 0.25)
p_deg, a_deg, bas_hata = [], [], []
for d in deltalar:
    r = torch.tensor([[0., 100. + d, 100., 164. + d, 164.]], dtype=d64)
    p_deg.append(torchvision.ops.roi_pool(yumusak, r, (2, 2), 1 / 16)[0, 0, 0, 0].item())
    a_deg.append(torchvision.ops.roi_align(yumusak, r, (2, 2), 1 / 16, 2, True)[0, 0, 0, 0].item())
    bas_hata.append(c_yuvarla((100 + d) / 16) * 16 - (100 + d))
bas_hata = np.array(bas_hata)
print(f"RoI Pooling başlangıç nicemleme hatası: en küçük {bas_hata.min():.2f} px, en büyük {bas_hata.max():.2f} px "
      f"(yarım adım = 8 px); 0..32 px kaymada RoIPool çıkışının farklı değer sayısı {len(set(np.round(p_deg, 12)))}, "
      f"RoIAlign'ınki {len(set(np.round(a_deg, 12)))}")
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
ax[0].plot(deltalar, p_deg, label="RoI Pooling (nicemli)", drawstyle="steps-post")
ax[0].plot(deltalar, a_deg, label="RoIAlign (aligned=True)")
ax[0].set_xlabel("kutunun x kayması (piksel), adım 16"); ax[0].set_ylabel("sol üst bölmenin çıkışı")
ax[0].legend(); ax[0].set_title("Çıkış kaymaya nasıl tepki veriyor")
ax[1].plot(deltalar, bas_hata, drawstyle="steps-post", color="C3")
ax[1].axhline(8, ls=":", c="gray"); ax[1].axhline(-8, ls=":", c="gray")
ax[1].set_xlabel("kutunun x kayması (piksel)"); ax[1].set_ylabel("nicemlenmiş - gerçek başlangıç (px)")
ax[1].set_title("RoI Pooling'in başlangıç hatası, ±8 px")
plt.tight_layout(); plt.savefig(CIKTI / "0015_nicemleme.png", dpi=110); plt.close()


# ================================================================ 7. çıkarım akışı sıfırdan
print("\n=== 7. Faster R-CNN çıkarım akışı sıfırdan ===")
def fpn_sifirdan(govde_cik, fpn):
    """Yukarıdan aşağı yol + yanal 1x1 + 3x3 düzeltme + P6 (adım 2 alt örnekleme)."""
    C = list(govde_cik.values())                             # C2..C5
    son = fpn.inner_blocks[-1](C[-1])                        # yanal 1x1 (C5)
    P = [fpn.layer_blocks[-1](son)]
    for i in range(len(C) - 2, -1, -1):
        yanal = fpn.inner_blocks[i](C[i])
        yukaridan = F.interpolate(son, size=yanal.shape[-2:], mode="nearest")
        son = yanal + yukaridan
        P.insert(0, fpn.layer_blocks[i](son))
    P.append(F.max_pool2d(P[-1], kernel_size=1, stride=2))  # P6
    return P


def rpn_sifirdan(model, il, P, on_n, son_n, nms_esik=0.7):
    """Çapa -> nesnelik ve t -> kod çözme -> seviye başına en iyi on_n -> kırp, küçükleri at,
    seviye içinde NMS -> en iyi son_n. Ara sayıları da döndürür."""
    nes, t_liste = model.rpn.head(P)
    A = 3
    nes_d, t_d, seviye = [], [], []
    for l, (o, t) in enumerate(zip(nes, t_liste)):
        N, _, H, W = o.shape
        nes_d.append(o.view(N, A, 1, H, W).permute(0, 3, 4, 1, 2).reshape(-1))   # sıra (y, x, a)
        t_d.append(t.view(N, A, 4, H, W).permute(0, 3, 4, 1, 2).reshape(-1, 4))
        seviye.append(torch.full((H * W * A,), l, device=o.device))
    izg = [p.shape[-2:] for p in P]
    adim = [(il.tensors.shape[-2] // h, il.tensors.shape[-1] // w) for h, w in izg]
    cap = [c.to(P[0].device) for c in capa_uret(((32,), (64,), (128,), (256,), (512,)), (0.5, 1., 2.),
                                                 [tuple(s) for s in izg], adim)]
    sayi = [len(c) for c in cap]
    cap = torch.cat(cap); nes_t = torch.cat(nes_d); t_t = torch.cat(t_d); sev = torch.cat(seviye)
    kutu = coz(t_t.detach(), cap)                           # RPN ağırlıkları (1, 1, 1, 1)
    sec = []
    bas = 0
    for n in sayi:                                          # seviye başına en iyi on_n logit
        k = min(on_n, n)
        sec.append(nes_t[bas:bas + n].topk(k).indices + bas)
        bas += n
    sec = torch.cat(sec)
    n_topk = len(sec)
    k_kutu, k_skor, k_sev = kutu[sec], torch.sigmoid(nes_t[sec]), sev[sec]
    h, w = il.image_sizes[0]
    k_kutu = torch.stack([k_kutu[:, 0].clamp(0, w), k_kutu[:, 1].clamp(0, h),
                          k_kutu[:, 2].clamp(0, w), k_kutu[:, 3].clamp(0, h)], 1)
    kalsin = torch.where(((k_kutu[:, 2] - k_kutu[:, 0]) >= 1e-3) & ((k_kutu[:, 3] - k_kutu[:, 1]) >= 1e-3))[0]
    k_kutu, k_skor, k_sev, sec = k_kutu[kalsin], k_skor[kalsin], k_sev[kalsin], sec[kalsin]
    n_kucuk = len(kalsin)
    kalsin = box_ops.batched_nms(k_kutu, k_skor, k_sev, nms_esik)[:son_n]
    ara = {"capa_seviye": sayi, "topk": n_topk,
           "kucuk_sonrasi": n_kucuk, "son": len(kalsin), "nes_logit": nes_t, "t": t_t, "capa": cap}
    return k_kutu[kalsin], k_skor[kalsin], cap[sec[kalsin]], ara


def coklu_roi_align(P4, oneriler, boyut):
    """MultiScaleRoIAlign: her öneriyi FPN denklem (1) ile P2..P5'ten birine ata, 7x7 RoIAlign."""
    sev = seviye_ata(oneriler)
    cik = P4[0].new_zeros(len(oneriler), P4[0].shape[1], 7, 7)
    for k in range(2, 6):
        i = torch.where(sev == k)[0]
        if len(i):
            r = torch.cat([torch.zeros(len(i), 1, device=oneriler.device), oneriler[i]], 1)
            cik[i] = roi_align_sifirdan(P4[k - 2], r, (7, 7), 1 / 2 ** k, 2, False)
    return cik, sev


def kafa_son_isle(model, oz_kutu, oneriler, boyut, skor_esik=0.05, nms_esik=0.5, en_cok=100):
    x = model.roi_heads.box_head(oz_kutu)                    # 2 tam bağlı katman (1024)
    logit, t = model.roi_heads.box_predictor(x)              # (R, 91), (R, 91*4)
    kutu = coz(t, oneriler, (10., 10., 5., 5.)).view(len(oneriler), -1, 4)
    skor = F.softmax(logit, -1)
    h, w = boyut
    kutu = torch.stack([kutu[..., 0].clamp(0, w), kutu[..., 1].clamp(0, h),
                        kutu[..., 2].clamp(0, w), kutu[..., 3].clamp(0, h)], -1)
    etiket = torch.arange(logit.shape[1], device=logit.device).view(1, -1).expand_as(skor)
    kutu, skor, etiket = kutu[:, 1:].reshape(-1, 4), skor[:, 1:].reshape(-1), etiket[:, 1:].reshape(-1)
    n_aday = len(skor)
    i = torch.where(skor > skor_esik)[0]
    kutu, skor, etiket = kutu[i], skor[i], etiket[i]
    n_esik = len(skor)
    i = torch.where(((kutu[:, 2] - kutu[:, 0]) >= 1e-2) & ((kutu[:, 3] - kutu[:, 1]) >= 1e-2))[0]
    kutu, skor, etiket = kutu[i], skor[i], etiket[i]
    i = box_ops.batched_nms(kutu, skor, etiket, nms_esik)[:en_cok]
    return kutu[i], skor[i], etiket[i], {"aday": n_aday, "esik": n_esik, "son": len(i)}, logit, t


def boyut_geri(kutu, yeni, eski):
    oh = torch.tensor(eski[0], dtype=torch.float32, device=kutu.device) / torch.tensor(yeni[0], dtype=torch.float32, device=kutu.device)
    ow = torch.tensor(eski[1], dtype=torch.float32, device=kutu.device) / torch.tensor(yeni[1], dtype=torch.float32, device=kutu.device)
    return kutu * torch.stack([ow, oh, ow, oh])


def akis_sifirdan(model, x_img, on_n=1000, son_n=1000):
    il, _ = model.transform([x_img])
    govde = model.backbone.body(il.tensors)
    P = fpn_sifirdan(govde, model.backbone.fpn)
    oneri, oneri_skor, oneri_capa, ara = rpn_sifirdan(model, il, P, on_n, son_n)
    oz_kutu, sev = coklu_roi_align(P[:4], oneri, il.image_sizes[0])
    kutu, skor, etiket, ara2, _, _ = kafa_son_isle(model, oz_kutu, oneri, il.image_sizes[0])
    kutu = boyut_geri(kutu, il.image_sizes[0], tuple(x_img.shape[-2:]))
    return kutu, skor, etiket, oneri, oneri_capa, il, P, ara, ara2, sev


with torch.no_grad():
    kutu_b, skor_b, etiket_b, oneri_b, oneri_capa_b, il_b, P_b, ara, ara2, sev_b = akis_sifirdan(model, x_img)
    oz_tv = model.backbone(il_b.tensors)
    print("FPN seviyeleri (ad, şekil, adım):")
    for (ad, v), p in zip(oz_tv.items(), P_b):
        print(f"  {ad:>4}: {tuple(v.shape)}, adım {il_b.tensors.shape[-1] // v.shape[-1]:>2}, "
              f"sıfırdan FPN farkı {(v - p).abs().max().item():.1e}")
    print(f"RPN: çapa/seviye {ara['capa_seviye']} (toplam {sum(ara['capa_seviye'])}); "
          f"seviye başına en iyi 1000 -> {ara['topk']}; küçük kutu sonrası {ara['kucuk_sonrasi']}; "
          f"NMS 0.7 ve ilk 1000 -> {ara['son']}")
    oneri_tv = model.rpn(il_b, oz_tv)[0][0]
    print(f"öneriler torchvision RPN ile: sayı {len(oneri_tv)} / {len(oneri_b)}, "
          f"en büyük koordinat farkı {(oneri_tv - oneri_b).abs().max().item():.2e}")
    print("önerilerin FPN seviyesi (P2..P5):", [int((sev_b == k).sum()) for k in range(2, 6)])
    havuz_tv = model.roi_heads.box_roi_pool(oz_tv, [oneri_tv], il_b.image_sizes)
    havuz_b, _ = coklu_roi_align(P_b[:4], oneri_b, il_b.image_sizes[0])
    print(f"MultiScaleRoIAlign farkı {(havuz_tv - havuz_b).abs().max().item():.2e}; "
          f"kafa: aday kutu {ara2['aday']} (1000 öneri x 90 sınıf), skor>0.05 {ara2['esik']}, NMS 0.5 + ilk 100 -> {ara2['son']}")
    cik_tv = model([x_img])[0]
n_ayni = len(cik_tv["boxes"]) == len(kutu_b)
fark_kutu = (cik_tv["boxes"] - kutu_b).abs().max().item() if n_ayni else float("nan")
fark_skor = (cik_tv["scores"] - skor_b).abs().max().item() if n_ayni else float("nan")
etiket_ayni = n_ayni and torch.equal(cik_tv["labels"], etiket_b)
print(f"son tespit: model(x) {len(cik_tv['boxes'])}, sıfırdan {len(kutu_b)}; etiketler aynı {etiket_ayni}; "
      f"kutu farkı {fark_kutu:.2e} px, skor farkı {fark_skor:.2e} -> {GEC(etiket_ayni and fark_kutu < 1e-2)}")
for k in range(5):
    b = cik_tv["boxes"][k].cpu().numpy().round(1)
    print(f"  {KAT_AD[int(cik_tv['labels'][k])]:>12} skor {cik_tv['scores'][k].item():.3f} kutu {b}")

# iki aşamalı kayıp: torchvision eğitim kipi ile aynı rastgele örnekler
model.train()
with torch.no_grad():
    hedef_g = [{k: v.to(CIHAZ) for k, v in hedef.items()}]
    torch.manual_seed(123)
    kayip_tv = model([x_img], hedef_g)
    torch.manual_seed(123)
    il_e, hedef_e = model.transform([x_img], hedef_g)
    P_e = fpn_sifirdan(model.backbone.body(il_e.tensors), model.backbone.fpn)
    oneri_e, _, _, ara_e = rpn_sifirdan(model, il_e, P_e, 2000, 2000)
    gtb_e, gtl_e = hedef_e[0]["boxes"], hedef_e[0]["labels"]
    # RPN kaybı
    e = esle(iou_matrisi(gtb_e, ara_e["capa"]), 0.7, 0.3, True)
    et = torch.where(e >= 0, 1.0, torch.where(e == -1, 0.0, -1.0))
    hedef_t_rpn = kodla(gtb_e[e.clamp(min=0)], ara_e["capa"])
    p_i, n_i = ornekle(et, 256, 0.5)
    tum_i = torch.cat([p_i, n_i])
    L_nes = F.binary_cross_entropy_with_logits(ara_e["nes_logit"][tum_i], et[tum_i])
    L_rpn_kutu = smooth_l1(ara_e["t"][p_i] - hedef_t_rpn[p_i], 1 / 9).sum() / len(tum_i)
    # ikinci aşama kaybı
    oneri_gt_e = torch.cat([oneri_e, gtb_e])
    e2 = esle(iou_matrisi(gtb_e, oneri_gt_e), 0.5, 0.5, False)
    et2 = torch.where(e2 >= 0, gtl_e[e2.clamp(min=0)], 0)
    p2, n2 = ornekle(et2, 512, 0.25)
    i2 = torch.cat([p2, n2])
    r2, et2s, gt2 = oneri_gt_e[i2], et2[i2], gtb_e[e2[i2].clamp(min=0)]
    oz2, _ = coklu_roi_align(P_e[:4], r2, il_e.image_sizes[0])
    logit2, t2 = model.roi_heads.box_predictor(model.roi_heads.box_head(oz2))
    L_sinif = F.cross_entropy(logit2, et2s)
    poz2 = torch.where(et2s > 0)[0]
    t2 = t2.view(len(r2), -1, 4)[poz2, et2s[poz2]]
    L_kutu = smooth_l1(t2 - kodla(gt2[poz2], r2[poz2], (10., 10., 5., 5.)), 1 / 9).sum() / len(i2)
model.eval()
bizim_k = {"loss_objectness": L_nes, "loss_rpn_box_reg": L_rpn_kutu, "loss_classifier": L_sinif, "loss_box_reg": L_kutu}
print(f"kayıp (görüntü {ORNEK_ID}; RPN örnek {len(p_i)} poz + {len(n_i)} neg; kafa {len(p2)} poz + {len(n2)} neg):")
en_fark = 0.0
for ad in ("loss_objectness", "loss_rpn_box_reg", "loss_classifier", "loss_box_reg"):
    f = abs(kayip_tv[ad].item() - bizim_k[ad].item()); en_fark = max(en_fark, f)
    print(f"  {ad:>17}: torchvision {kayip_tv[ad].item():.6f}  sıfırdan {bizim_k[ad].item():.6f}  fark {f:.1e}")
print(f"  toplam {sum(v.item() for v in kayip_tv.values()):.6f}; en büyük fark {en_fark:.1e} (eşik 1e-4) -> {GEC(en_fark < 1e-4)}")

# şekil: öneriler ve son tespitler
fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
resim = img.permute(1, 2, 0).numpy()
o_orj = boyut_geri(oneri_b[:40], il_b.image_sizes[0], tuple(x_img.shape[-2:])).cpu().numpy()
for a in ax:
    a.imshow(resim); a.axis("off")
for b in o_orj:
    ax[0].add_patch(plt.Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, ec="yellow", lw=0.8))
ax[0].set_title("1. aşama: RPN'in en yüksek skorlu 40 önerisi (sınıfsız)")
for b, s, l in zip(cik_tv["boxes"].cpu().numpy(), cik_tv["scores"].cpu().numpy(), cik_tv["labels"].cpu().numpy()):
    if s >= 0.5:
        ax[1].add_patch(plt.Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, ec="lime", lw=1.2))
        ax[1].text(b[0], b[1] - 2, f"{KAT_AD[int(l)]} {s:.2f}", color="black", fontsize=7,
                   bbox=dict(fc="lime", ec="none", pad=0.5))
ax[1].set_title("2. aşama: sınıf + düzeltilmiş kutu, skor ≥ 0,5")
plt.tight_layout(); plt.savefig(CIKTI / "0015_akis.png", dpi=110); plt.close()


# ================================================================ 8. COCO değerlendirmesi
print("\n=== 8. COCO val2017 alt kümesi: değerlendirici ve hız-doğruluk ===")
IOU_ESIK = np.linspace(.5, 0.95, int(np.round((0.95 - .5) / .05)) + 1, endpoint=True)
GC_ESIK = np.linspace(.0, 1.00, int(np.round((1.00 - .0) / .01)) + 1, endpoint=True)
ALANLAR = [[0 ** 2, 1e5 ** 2], [0 ** 2, 32 ** 2], [32 ** 2, 96 ** 2], [96 ** 2, 1e5 ** 2]]
MAKS = [1, 10, 100]


def coco_map(gt, sonuclar, img_ids):
    """Sıfırdan COCO kutu değerlendiricisi (pycocotools COCOeval ile aynı kurallar).
    gt: COCO JSON sözlüğü; sonuclar: [{image_id, category_id, bbox[x,y,w,h], score}];
    img_ids: değerlendirilecek görüntüler. Çıkış: 12 sayı (AP, AP50, AP75, APs, APm, APl,
    AR1, AR10, AR100, ARs, ARm, ARl)."""
    kume = set(img_ids)
    kats = sorted(c["id"] for c in gt["categories"])
    gts, dts = {}, {}
    for a in gt["annotations"]:
        if a["image_id"] in kume:
            gts.setdefault((a["image_id"], a["category_id"]), []).append(a)
    for i, d in enumerate(sonuclar):
        d = dict(d, id=i + 1, area=d["bbox"][2] * d["bbox"][3])
        dts.setdefault((d["image_id"], d["category_id"]), []).append(d)
    T, R, Kk, Aa, M = len(IOU_ESIK), len(GC_ESIK), len(kats), len(ALANLAR), len(MAKS)
    kesinlik = -np.ones((T, R, Kk, Aa, M)); geri = -np.ones((T, Kk, Aa, M))
    imgs = sorted(kume)

    def iou_xywh(d, g, kalabalik):
        dx1, dy1, dx2, dy2 = d[:, 0], d[:, 1], d[:, 0] + d[:, 2], d[:, 1] + d[:, 3]
        gx1, gy1, gx2, gy2 = g[:, 0], g[:, 1], g[:, 0] + g[:, 2], g[:, 1] + g[:, 3]
        iw = np.minimum(dx2[:, None], gx2[None]) - np.maximum(dx1[:, None], gx1[None])
        ih = np.minimum(dy2[:, None], gy2[None]) - np.maximum(dy1[:, None], gy1[None])
        ks = np.where((iw > 0) & (ih > 0), iw * ih, 0.0)
        da = (d[:, 2] * d[:, 3])[:, None]; ga = (g[:, 2] * g[:, 3])[None]
        birlesim = np.where(kalabalik[None, :], da, da + ga - ks)   # kalabalık: kesişim / tespit alanı
        return ks / birlesim

    def goruntu_degerlendir(i, c, alan):
        g = gts.get((i, c), []); d = dts.get((i, c), [])
        if not g and not d:
            return None
        g_yok = np.array([1 if (a["iscrowd"] or a["area"] < alan[0] or a["area"] > alan[1]) else 0 for a in g])
        gs = np.argsort(g_yok, kind="mergesort")              # yok sayılanlar sona
        g = [g[j] for j in gs]; g_yok = g_yok[gs]
        ds = np.argsort([-x["score"] for x in d], kind="mergesort")
        d = [d[j] for j in ds][:MAKS[-1]]
        kal = np.array([a["iscrowd"] for a in g], dtype=bool)
        ious = (iou_xywh(np.array([x["bbox"] for x in d], float).reshape(-1, 4),
                         np.array([a["bbox"] for a in g], float).reshape(-1, 4), kal)
                if d and g else np.zeros((len(d), len(g))))
        G, D = len(g), len(d)
        gtm = np.zeros((T, G)); dtm = np.zeros((T, D)); dt_yok = np.zeros((T, D))
        for ti, t in enumerate(IOU_ESIK):
            for di in range(D):
                en = min(t, 1 - 1e-10); m = -1
                for gi in range(G):
                    if gtm[ti, gi] > 0 and not kal[gi]:
                        continue                              # alınmış (kalabalık değil)
                    if m > -1 and g_yok[m] == 0 and g_yok[gi] == 1:
                        break                                 # gerçek eşleşme var, yok sayılanlara geçme
                    if ious[di, gi] < en:
                        continue
                    en = ious[di, gi]; m = gi
                if m == -1:
                    continue
                dt_yok[ti, di] = g_yok[m]; dtm[ti, di] = g[m]["id"]; gtm[ti, m] = d[di]["id"]
        disari = np.array([x["area"] < alan[0] or x["area"] > alan[1] for x in d]).reshape(1, D)
        dt_yok = np.logical_or(dt_yok, np.logical_and(dtm == 0, np.repeat(disari, T, 0)))
        return {"skor": np.array([x["score"] for x in d]), "dtm": dtm, "dt_yok": dt_yok, "g_yok": g_yok}

    for ki, c in enumerate(kats):
        for ai, alan in enumerate(ALANLAR):
            E = [goruntu_degerlendir(i, c, alan) for i in imgs]
            E = [e for e in E if e is not None]
            if not E:
                continue
            for mi, mx in enumerate(MAKS):
                sk = np.concatenate([e["skor"][:mx] for e in E])
                ss = np.argsort(-sk, kind="mergesort")
                dtm = np.concatenate([e["dtm"][:, :mx] for e in E], axis=1)[:, ss]
                dty = np.concatenate([e["dt_yok"][:, :mx] for e in E], axis=1)[:, ss]
                npig = np.count_nonzero(np.concatenate([e["g_yok"] for e in E]) == 0)
                if npig == 0:
                    continue
                tp = np.cumsum(np.logical_and(dtm, ~dty), axis=1).astype(float)
                fp = np.cumsum(np.logical_and(~dtm.astype(bool), ~dty), axis=1).astype(float)
                for ti in range(T):
                    nd = tp.shape[1]
                    rc = tp[ti] / npig
                    pr = tp[ti] / (fp[ti] + tp[ti] + np.spacing(1))
                    geri[ti, ki, ai, mi] = rc[-1] if nd else 0
                    pr = pr.tolist(); q = [0.0] * R
                    for j in range(nd - 1, 0, -1):            # kesinliği sağdan sola tekdüze yap
                        if pr[j] > pr[j - 1]:
                            pr[j - 1] = pr[j]
                    for ri, pi in enumerate(np.searchsorted(rc, GC_ESIK, side="left")):
                        if pi >= nd:
                            break
                        q[ri] = pr[pi]
                    kesinlik[ti, :, ki, ai, mi] = q

    def ort(dizi):
        return float(np.mean(dizi[dizi > -1])) if np.any(dizi > -1) else -1.0
    t50, t75 = np.where(IOU_ESIK == .5)[0], np.where(IOU_ESIK == .75)[0]
    return np.array([ort(kesinlik[..., 0, 2]), ort(kesinlik[t50][..., 0, 2]), ort(kesinlik[t75][..., 0, 2]),
                     ort(kesinlik[..., 1, 2]), ort(kesinlik[..., 2, 2]), ort(kesinlik[..., 3, 2]),
                     ort(geri[..., 0, 0]), ort(geri[..., 0, 1]), ort(geri[..., 0, 2]),
                     ort(geri[..., 1, 2]), ort(geri[..., 2, 2]), ort(geri[..., 3, 2])])


def pycoco_map(sonuclar, img_ids):
    with contextlib.redirect_stdout(io.StringIO()):
        dt = coco_gt.loadRes(sonuclar)
        E = COCOeval(coco_gt, dt, "bbox")
        E.params.imgIds = img_ids
        E.evaluate(); E.accumulate(); E.summarize()
    return np.array(E.stats)


def sonuca_cevir(img_id, kutu, skor, etiket):
    k = kutu.cpu().numpy().astype(np.float64); s = skor.cpu().numpy().astype(np.float64)
    return [{"image_id": img_id, "category_id": int(e), "score": float(si),
             "bbox": [float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])]}
            for b, si, e in zip(k, s, etiket.cpu().numpy())]


gt_sozluk = json.loads(GT_YOL.read_text(encoding="utf-8"))
resimler = {i: goruntu_oku(i) for i in IMG_IDS}
n_gt = sum(1 for a in gt_sozluk["annotations"] if a["image_id"] in set(IMG_IDS) and not a["iscrowd"])
print(f"{len(IMG_IDS)} görüntü (ilk id {IMG_IDS[0]}, son id {IMG_IDS[-1]}), kalabalık olmayan kutu {n_gt}")
MODELLER = [
    ("Faster R-CNN R50-FPN", tvd.fasterrcnn_resnet50_fpn, tvd.FasterRCNN_ResNet50_FPN_Weights.COCO_V1),
    ("Faster R-CNN R50-FPN v2", tvd.fasterrcnn_resnet50_fpn_v2, tvd.FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1),
    ("RetinaNet R50-FPN (tek aşama)", tvd.retinanet_resnet50_fpn, tvd.RetinaNet_ResNet50_FPN_Weights.COCO_V1),
    ("Faster R-CNN MobileNetV3-FPN", tvd.fasterrcnn_mobilenet_v3_large_fpn, tvd.FasterRCNN_MobileNet_V3_Large_FPN_Weights.COCO_V1),
]
STAT_AD = ["AP", "AP50", "AP75", "APs", "APm", "APl", "AR1", "AR10", "AR100", "ARs", "ARm", "ARl"]
tablo = []
en_buyuk_fark = 0.0
for ad, kur, agr in MODELLER:
    m = model if agr is agirlik_v1 else kur(weights=agr).eval().to(CIHAZ)
    sonuc, sureler = [], []
    with torch.no_grad():
        for _ in range(5):                                     # ısınma
            m([resimler[IMG_IDS[0]].float().div(255).to(CIHAZ)])
        for i in IMG_IDS:
            xi = resimler[i].to(CIHAZ).float().div(255)
            if CIHAZ == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            o = m([xi])[0]
            if CIHAZ == "cuda":
                torch.cuda.synchronize()
            sureler.append(time.perf_counter() - t0)
            sonuc += sonuca_cevir(i, o["boxes"], o["scores"], o["labels"])
    t0 = time.time(); biz = coco_map(gt_sozluk, sonuc, IMG_IDS); t_biz = time.time() - t0
    t0 = time.time(); ref = pycoco_map(sonuc, IMG_IDS); t_ref = time.time() - t0
    fark = np.abs(biz - ref).max(); en_buyuk_fark = max(en_buyuk_fark, fark)
    ms = 1000 * np.median(sureler)
    tablo.append((ad, biz, ms, agr.meta["_metrics"]["COCO-val2017"]["box_map"], agr.meta["num_params"], agr.meta["_ops"]))
    print(f"\n{ad}: {len(sonuc)} tespit, gecikme medyan {ms:.1f} ms (batch 1), "
          f"değerlendirme süresi sıfırdan {t_biz:.1f} s / pycocotools {t_ref:.1f} s")
    print("  sıfırdan   :", " ".join(f"{n}={v:.4f}" for n, v in zip(STAT_AD, biz)))
    print("  pycocotools:", " ".join(f"{n}={v:.4f}" for n, v in zip(STAT_AD, ref)))
    print(f"  en büyük fark {fark:.1e}")
    if m is not model:
        del m
        torch.cuda.empty_cache() if CIHAZ == "cuda" else None
print(f"\nsıfırdan değerlendirici ile pycocotools, 4 model x 12 sayı: en büyük fark {en_buyuk_fark:.1e} "
      f"(eşik 1e-12) -> {GEC(en_buyuk_fark < 1e-12)}")

# sıfırdan çıkarım akışı ile 500 görüntüde mAP ve öneri geri çağırması
sonuc_b, gc = [], {k: [0, 0] for k in ("oneri100_05", "oneri100_07", "oneri1000_05", "oneri1000_07",
                                         "capa1000_05", "capa1000_07")}
toplam_gt = 0
with torch.no_grad():
    for i in IMG_IDS:
        xi = resimler[i].to(CIHAZ).float().div(255)
        k, s, e, oneri, oneri_capa, il_i, _, _, _, _ = akis_sifirdan(model, xi)
        sonuc_b += sonuca_cevir(i, k, s, e)
        h = hedef_al(i)
        if len(h["boxes"]) == 0:
            continue
        oran = torch.tensor([il_i.image_sizes[0][1] / xi.shape[-1], il_i.image_sizes[0][0] / xi.shape[-2]] * 2,
                            device=CIHAZ)
        gtk = h["boxes"].to(CIHAZ) * oran
        toplam_gt += len(gtk)
        for ad, kutular in (("oneri100", oneri[:100]), ("oneri1000", oneri), ("capa1000", oneri_capa)):
            en = iou_matrisi(gtk, kutular).max(dim=1).values
            gc[ad + "_05"][0] += int((en >= 0.5).sum()); gc[ad + "_07"][0] += int((en >= 0.7).sum())
biz_akis = coco_map(gt_sozluk, sonuc_b, IMG_IDS)
print(f"\nsıfırdan çıkarım akışı (500 görüntü): AP {biz_akis[0]:.4f}, AP50 {biz_akis[1]:.4f}; "
      f"model(x) ile AP farkı {abs(biz_akis[0] - tablo[0][1][0]):.1e}")
print(f"RPN geri çağırması ({toplam_gt} gerçek kutu, yeniden boyutlu koordinatta):")
for ad, ac in (("ilk 100 öneri", "oneri100"), ("ilk 1000 öneri", "oneri1000"),
               ("aynı 1000 önerinin çapası (regresyonsuz)", "capa1000")):
    print(f"  {ad:>40}: IoU>=0.5 {gc[ac + '_05'][0] / toplam_gt:.3f}, IoU>=0.7 {gc[ac + '_07'][0] / toplam_gt:.3f}")
if CIHAZ == "cuda":
    print(f"tepe GPU belleği {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB")

print("\nhız-doğruluk tablosu (500 görüntü, batch 1, RTX 5070 Ti):")
print(f"{'model':>30} {'AP':>7} {'AP (meta, 5000 görüntü)':>24} {'ms':>7} {'parametre (M)':>14} {'GFLOPS':>8}")
for ad, s, ms, meta, npar, gfl in tablo:
    print(f"{ad:>30} {s[0]:7.4f} {meta / 100:24.3f} {ms:7.1f} {npar / 1e6:14.1f} {gfl:8.1f}")
fig, ax = plt.subplots(figsize=(6.4, 4.2))
for (ad, s, ms, *_), r in zip(tablo, ["C0", "C1", "C3", "C2"]):
    ax.scatter(ms, 100 * s[0], s=60, c=r)
    ax.annotate(ad, (ms, 100 * s[0]), textcoords="offset points", xytext=(6, 4), fontsize=8)
ax.set_xlabel("gecikme, medyan ms (batch 1)"); ax.set_ylabel("AP@[.5:.95] (%), 500 görüntü")
ax.set_title("Hız-doğruluk: iki aşama ve tek aşama"); ax.grid(alpha=0.3)
ax.set_xlim(0, max(t[2] for t in tablo) * 1.45)
plt.tight_layout(); plt.savefig(CIKTI / "0015_hiz_dogruluk.png", dpi=110); plt.close()
print(f"\ntoplam süre {time.time() - t_bas:.0f} s")
