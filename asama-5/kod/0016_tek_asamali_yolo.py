"""Ders 0016 — Tek aşamalı tespit ve YOLO ailesi.

Bölümler:
  1. Odak kaybı sıfırdan: elle örnek, torchvision.ops.sigmoid_focal_loss ile karşılaştırma,
     türev (10) autograd ile; modülasyon çarpanı tablosu
  2. Dengesizlik: 100 000 çapa, 100 pozitif; CE ve FL'de kolay negatiflerin kayıp payı;
     önsel sapma ilklendirmesi b = -ln((1 - pi) / pi); Ultralytics bias_init değerleri
  3. FCOS hedef ataması sıfırdan: noktalar, ltrb, ölçek aralığı, belirsizlikte en küçük alan,
     merkezlilik; elle örnek; döngü ile vektör sürümü; gidiş-dönüş
  4. Etiket atama: IoU eşiği, ATSS (ortalama + std), TAL (t = s^a u^b) sıfırdan;
     TAL Ultralytics TaskAlignedAssigner ile karşılaştırılır
  5. DFL: dağılım, beklenen değer, kayıp; Ultralytics DFLoss ve DFL katmanı ile karşılaştırma
  6. YOLO26 boyutları (n/s/m/l/x): parametre ve GFLOPs; yolo26n başlığı (end2end, reg_max)
  7. MuSGD: Newton-Schulz dikgenleştirmesi sıfırdan, tekil değerler
  8. COCO val2017 (500 görüntü): NMS'siz (bire-bir) ve NMS'li (bire-çok) başlık;
     kendi COCO değerlendiricisi (Ders 0014 arayüzü) ve pycocotools; gecikme; tekrar sayısı
  9. İnce ayar: coco128 üstünde YOLO26n, Ultralytics val ve kendi değerlendirici
 10. Dilimli çıkarım (SAHI) sıfırdan: karolar, kaydırma, birleştirme; küçük nesne AP'si, gecikme

Çalıştırma:
  python 0016_tek_asamali_yolo.py --veri      # yalnız indirme (CPU): COCO 500, coco128, yolo26n.pt
  python gpu_calistir.py python 0016_tek_asamali_yolo.py   # bütün bölümler (GPU)
"""
import contextlib
import copy
import io
import json
import logging
import math
import os
import shutil
import sys
import time
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path

KOK = Path(__file__).resolve().parents[1]          # asama-5
VERI = KOK / "veri"
COCO_DIR = VERI / "coco"
DENETIM = KOK / ".denetim"
CIKTI = KOK / "kod" / "cikti"
AGIRLIK = KOK / "agirlik" / "ultralytics"
YOLO_AYAR = DENETIM / "0016_yolo_ayar"
for d in (DENETIM, CIKTI, AGIRLIK, YOLO_AYAR):
    d.mkdir(parents=True, exist_ok=True)

# Ultralytics ayarları bu derse özel klasörde: genel ayar dosyasına ve canlı sistemin
# klasörlerine dokunulmaz; otomatik paket kurma kapalı.
os.environ["YOLO_CONFIG_DIR"] = str(YOLO_AYAR)
os.environ["YOLO_AUTOINSTALL"] = "False"
os.chdir(AGIRLIK)  # Ultralytics'in kendiliğinden indirdiği dosyalar buraya düşer

import numpy as np
import torch
import torch.nn.functional as F

N_GORUNTU = 500
COCO_URL = "http://images.cocodataset.org"
COCO128_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip"


# ---------------------------------------------------------------- veri indirme (CPU)
def indir(url, hedef):
    """Atomik indirme: önce 0016 ekli geçici ada yazar, sonra yerine taşır."""
    hedef = Path(hedef)
    if hedef.exists():
        return False
    gecici = hedef.with_name(hedef.name + ".0016_indiriliyor")
    with urllib.request.urlopen(url, timeout=120) as r, open(gecici, "wb") as f:
        shutil.copyfileobj(r, f)
    os.replace(gecici, hedef)
    return True


def coco_alt_kume():
    """instances_val2017.json'dan kimliğe göre sıralı ilk 500 görüntü ve etiketleri."""
    with open(COCO_DIR / "annotations" / "instances_val2017.json", encoding="utf-8") as f:
        tam = json.load(f)
    goruntuler = sorted(tam["images"], key=lambda im: im["id"])[:N_GORUNTU]
    kimlik = {im["id"] for im in goruntuler}
    return {
        "images": goruntuler,
        "annotations": [a for a in tam["annotations"] if a["image_id"] in kimlik],
        "categories": sorted(tam["categories"], key=lambda c: c["id"]),
    }


def veri_hazirla():
    ek = COCO_DIR / "annotations" / "instances_val2017.json"
    if not ek.exists():
        zip_yol = COCO_DIR / "0016_annotations_trainval2017.zip"
        COCO_DIR.mkdir(parents=True, exist_ok=True)
        indir(f"{COCO_URL}/annotations/annotations_trainval2017.zip", zip_yol)
        with zipfile.ZipFile(zip_yol) as z:
            z.extract("annotations/instances_val2017.json", COCO_DIR)
    gt = coco_alt_kume()
    (COCO_DIR / "val2017").mkdir(exist_ok=True)
    yeni = 0
    for im in gt["images"]:
        yeni += indir(f"{COCO_URL}/val2017/{im['file_name']}", COCO_DIR / "val2017" / im["file_name"])
    print(f"COCO val2017: {len(gt['images'])} görüntü hazır ({yeni} yeni indirildi)")
    if not (VERI / "coco128").exists():
        zip_yol = VERI / "0016_coco128.zip"
        indir(COCO128_URL, zip_yol)
        gecici = VERI / "0016_coco128_acilis"
        with zipfile.ZipFile(zip_yol) as z:
            z.extractall(gecici)
        if not (VERI / "coco128").exists():
            os.replace(gecici / "coco128", VERI / "coco128")
        shutil.rmtree(gecici, ignore_errors=True)
    print("coco128 hazır:", len(list((VERI / "coco128" / "images" / "train2017").glob("*.jpg"))), "görüntü")
    if not (AGIRLIK / "yolo26n.pt").exists():
        from ultralytics.utils.downloads import attempt_download_asset
        attempt_download_asset(str(AGIRLIK / "yolo26n.pt"))
    print("yolo26n.pt:", (AGIRLIK / "yolo26n.pt").stat().st_size, "bayt")


# ---------------------------------------------------------------- 1. odak kaybı
def odak_kaybi(x, y, alpha=0.25, gamma=2.0):
    """Lin ve ark. denklem (5): FL(p_t) = -alpha_t (1 - p_t)^gamma ln p_t. x: logit, y: 0/1."""
    xt = torch.where(y > 0, x, -x)              # (6): x_t = y' x, y' = +1 / -1
    ln_pt = -F.softplus(-xt)                    # ln sigma(x_t), taşmasız
    pt = ln_pt.exp()                            # (2): p_t
    alpha_t = alpha * y + (1 - alpha) * (1 - y)
    return -alpha_t * (1 - pt) ** gamma * ln_pt


def odak_turevi(x, y, alpha=0.25, gamma=2.0):
    """Denklem (10), alpha_t ile: dFL/dx = alpha_t y' (1-p_t)^gamma (gamma p_t ln p_t + p_t - 1)."""
    yi = 2 * y - 1
    pt = torch.sigmoid(yi * x)
    alpha_t = alpha * y + (1 - alpha) * (1 - y)
    return alpha_t * yi * (1 - pt) ** gamma * (gamma * pt * torch.log(pt) + pt - 1)


def bolum1():
    from torchvision.ops import sigmoid_focal_loss
    print("\n=== 1. Odak kaybı ===")
    x = torch.tensor([2.0, -1.0, -4.0, 1.0], dtype=torch.float64, requires_grad=True)
    y = torch.tensor([1.0, 1.0, 0.0, 0.0], dtype=torch.float64)
    adlar = ["A kolay poz.", "B zor poz.", "C kolay neg.", "D zor neg."]
    fl = odak_kaybi(x, y)
    ce = F.binary_cross_entropy_with_logits(x, y, reduction="none")
    pt = torch.sigmoid(torch.where(y > 0, x, -x))
    print("örnek          x      p_t        CE       (1-p_t)^2  alpha_t  FL")
    for i, ad in enumerate(adlar):
        print(f"{ad:13s} {x[i].item():5.1f}  {pt[i].item():.6f}  {ce[i].item():.6f}  "
              f"{(1 - pt[i]).item() ** 2:.6f}   {0.25 if y[i] > 0 else 0.75:.2f}    {fl[i].item():.6f}")
    print(f"toplam CE {ce.sum().item():.6f}, toplam FL {fl.sum().item():.6f}")
    tv = sigmoid_focal_loss(x, y, alpha=0.25, gamma=2.0, reduction="none")
    fark = (fl - tv).abs().max().item()
    print(f"torchvision.ops.sigmoid_focal_loss ile en büyük fark {fark:.2e} (eşik 1e-12): "
          f"{'GEÇTİ' if fark < 1e-12 else 'KALDI'}")
    fl.sum().backward()
    tur = odak_turevi(x.detach(), y)
    print("türev (10):", [round(v, 6) for v in tur.tolist()])
    print("autograd   :", [round(v, 6) for v in x.grad.tolist()])
    fark = (tur - x.grad).abs().max().item()
    print(f"türev farkı {fark:.2e} (eşik 1e-12): {'GEÇTİ' if fark < 1e-12 else 'KALDI'}")
    # rastgele geniş deneme
    g = torch.Generator().manual_seed(0)
    xr = (torch.randn(10000, generator=g, dtype=torch.float64) * 6).requires_grad_(True)
    yr = (torch.rand(10000, generator=g) < 0.3).double()
    f1 = odak_kaybi(xr, yr)
    f1.sum().backward()
    f2 = sigmoid_focal_loss(xr.detach(), yr, reduction="none")
    print(f"10 000 rastgele logit: kayıp farkı {(f1 - f2).abs().max().item():.2e}, "
          f"türev farkı {(odak_turevi(xr.detach(), yr) - xr.grad).abs().max().item():.2e}")
    print("CE / FL oranı = 1/(1-p_t)^2 (alpha'sız):")
    for p in (0.5, 0.9, 0.968, 0.99):
        print(f"  p_t = {p:<5}: {1 / (1 - p) ** 2:8.1f}")

    # Şekil: FL eğrileri ve türev
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pt_ = torch.linspace(0.001, 0.999, 500, dtype=torch.float64)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for gm in (0, 0.5, 1, 2, 5):
        ax[0].plot(pt_, -(1 - pt_) ** gm * torch.log(pt_), label=f"γ = {gm}")
    ax[0].set_xlabel("p_t (doğru sınıfın olasılığı)")
    ax[0].set_ylabel("kayıp")
    ax[0].set_ylim(0, 5)
    ax[0].axvspan(0.6, 1.0, color="0.9")
    ax[0].text(0.62, 4.5, "iyi sınıflanmış\nörnekler", fontsize=9)
    ax[0].legend()
    ax[0].set_title("FL(p_t) = -(1-p_t)^γ ln p_t  (α'sız)")
    xt = torch.linspace(-10, 10, 500, dtype=torch.float64)
    one = torch.ones_like(xt)
    ax[1].plot(xt, odak_turevi(xt, one, alpha=1.0, gamma=0.0), label="CE (γ = 0)")
    ax[1].plot(xt, odak_turevi(xt, one, alpha=1.0, gamma=2.0), label="FL (γ = 2)")
    ax[1].axvline(0, color="0.6", lw=0.8)
    ax[1].set_xlabel("x_t = y' x")
    ax[1].set_ylabel("dL/dx_t")
    ax[1].legend()
    ax[1].set_title("Türev: denklem (10)")
    fig.tight_layout()
    fig.savefig(CIKTI / "0016_odak_kaybi.png", dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------- 2. dengesizlik ve önsel
def bolum2():
    print("\n=== 2. Dengesizlik ve önsel sapma ===")
    n, npoz, pi = 100_000, 100, 0.01
    b = -math.log((1 - pi) / pi)
    print(f"pi = {pi}: b = -ln((1-pi)/pi) = {b:.6f}, sigma(b) = {1 / (1 + math.exp(-b)):.6f}")
    y = torch.zeros(n, dtype=torch.float64)
    y[:npoz] = 1
    print("başlangıç (bütün logitler = b), kayıp pozitif sayısına bölünür:")
    print("kayıp  sapma      toplam/100   negatif payı")
    for ad, kf in (("CE", lambda x: F.binary_cross_entropy_with_logits(x, y, reduction="none")),
                   ("FL", lambda x: odak_kaybi(x, y))):
        for bb, bad in ((0.0, "b = 0   "), (b, "b = önsel")):
            k = kf(torch.full((n,), bb, dtype=torch.float64))
            print(f"{ad:5s}  {bad}  {k.sum().item() / npoz:10.4f}   {k[npoz:].sum().item() / k.sum().item():.4f}")
    # eğitimin ortası: negatifler çoğunlukla kolay
    g = torch.Generator().manual_seed(0)
    x = torch.empty(n, dtype=torch.float64)
    x[:npoz] = torch.randn(npoz, generator=g, dtype=torch.float64) * 1.5 + 0.0
    x[npoz:] = torch.randn(n - npoz, generator=g, dtype=torch.float64) * 1.5 - 5.0
    pt = torch.sigmoid(torch.where(y > 0, x, -x))
    kolay = (y == 0) & (pt > 0.9)
    print(f"eğitim ortası: pozitif x ~ N(0, 1,5), negatif x ~ N(-5, 1,5); "
          f"kolay negatif (p_t > 0,9) sayısı {int(kolay.sum())}")
    for ad, k in (("CE", F.binary_cross_entropy_with_logits(x, y, reduction="none")),
                  ("CE alpha", 0.25 * y * F.binary_cross_entropy_with_logits(x, y, reduction="none")
                   + 0.75 * (1 - y) * F.binary_cross_entropy_with_logits(x, y, reduction="none")),
                  ("FL", odak_kaybi(x, y))):
        print(f"  {ad:9s} kolay negatif payı {k[kolay].sum().item() / k.sum().item():.4f}, "
              f"pozitif payı {k[:npoz].sum().item() / k.sum().item():.4f}")
    print("Ultralytics bias_init: b = ln(5 / nc / (640/s)^2), nc = 80")
    for s in (8, 16, 32):
        bb = math.log(5 / 80 / (640 / s) ** 2)
        print(f"  adım {s:2d}: hücre {(640 // s) ** 2:5d}, b = {bb:.4f}, sigma(b) = {1 / (1 + math.exp(-bb)):.3e}")


# ---------------------------------------------------------------- 3. FCOS
FCOS_ADIM = (8, 16, 32)
FCOS_ARALIK = ((0, 64), (64, 128), (128, math.inf))  # P3, P4, P5 (P6-P7 yok, P5 üstü açık)


def fcos_noktalari(H, W, adimlar=FCOS_ADIM):
    """FCOS: öznitelik konumu (i, j) -> görüntüde (floor(s/2) + j s, floor(s/2) + i s)."""
    pts, sev = [], []
    for k, s in enumerate(adimlar):
        ys, xs = torch.meshgrid(torch.arange(H // s), torch.arange(W // s), indexing="ij")
        p = torch.stack([s // 2 + xs * s, s // 2 + ys * s], -1).reshape(-1, 2).double()
        pts.append(p)
        sev.append(torch.full((len(p),), k))
    return torch.cat(pts), torch.cat(sev)


def fcos_hedef(noktalar, seviye, kutular, siniflar, araliklar=FCOS_ARALIK):
    """Vektör sürüm. Dönüş: sınıf (-1 arka plan), atanan gt indeksi, ltrb hedefi, merkezlilik."""
    x, y = noktalar[:, 0:1], noktalar[:, 1:2]                   # [P,1]
    l = x - kutular[None, :, 0]
    t = y - kutular[None, :, 1]
    r = kutular[None, :, 2] - x
    b = kutular[None, :, 3] - y
    ltrb = torch.stack([l, t, r, b], -1)                         # [P,G,4]
    icinde = ltrb.min(-1).values > 0
    m = ltrb.max(-1).values
    lo = torch.tensor([araliklar[k][0] for k in seviye.tolist()], dtype=torch.float64)[:, None]
    hi = torch.tensor([araliklar[k][1] for k in seviye.tolist()], dtype=torch.float64)[:, None]
    gecerli = icinde & (m >= lo) & (m <= hi)
    alan = ((kutular[:, 2] - kutular[:, 0]) * (kutular[:, 3] - kutular[:, 1]))[None].expand_as(m).clone()
    alan[~gecerli] = math.inf
    en_kucuk, gi = alan.min(1)                                   # belirsizlik: en küçük alan
    poz = torch.isfinite(en_kucuk)
    hedef = ltrb[torch.arange(len(noktalar)), gi]
    sinif = torch.where(poz, siniflar[gi], torch.full_like(gi, -1))
    lr_ = hedef[:, [0, 2]]
    tb_ = hedef[:, [1, 3]]
    mz = torch.sqrt((lr_.min(1).values / lr_.max(1).values) * (tb_.min(1).values / tb_.max(1).values))
    mz = torch.where(poz, mz, torch.zeros_like(mz))
    return sinif, torch.where(poz, gi, torch.full_like(gi, -1)), hedef, mz


def fcos_hedef_dongu(noktalar, seviye, kutular, siniflar, araliklar=FCOS_ARALIK):
    """Tanıma birebir döngü sürümü (denetim için)."""
    P = len(noktalar)
    sinif = torch.full((P,), -1, dtype=torch.long)
    gidx = torch.full((P,), -1, dtype=torch.long)
    mz = torch.zeros(P, dtype=torch.float64)
    for p in range(P):
        x, y = noktalar[p].tolist()
        lo, hi = araliklar[int(seviye[p])]
        en_iyi, en_alan = -1, math.inf
        for g in range(len(kutular)):
            x0, y0, x1, y1 = kutular[g].tolist()
            l, t, r, b = x - x0, y - y0, x1 - x, y1 - y
            if min(l, t, r, b) <= 0 or not (lo <= max(l, t, r, b) <= hi):
                continue
            a = (x1 - x0) * (y1 - y0)
            if a < en_alan:
                en_iyi, en_alan = g, a
        if en_iyi >= 0:
            x0, y0, x1, y1 = kutular[en_iyi].tolist()
            l, t, r, b = x - x0, y - y0, x1 - x, y1 - y
            sinif[p], gidx[p] = int(siniflar[en_iyi]), en_iyi
            mz[p] = math.sqrt(min(l, r) / max(l, r) * min(t, b) / max(t, b))
    return sinif, gidx, mz


def bolum3():
    print("\n=== 3. FCOS hedef ataması ===")
    H = W = 320
    noktalar, seviye = fcos_noktalari(H, W)
    print("nokta sayısı:", [int((seviye == k).sum()) for k in range(3)], "toplam", len(noktalar))
    kutular = torch.tensor([[40, 60, 120, 260],     # A: insan
                            [100, 200, 150, 250],   # B: top
                            [90, 190, 160, 240]],   # C: çanta (B ile örtüşür)
                           dtype=torch.float64)
    siniflar = torch.tensor([0, 1, 2])
    sinif, gidx, hedef, mz = fcos_hedef(noktalar, seviye, kutular, siniflar)
    for nokta, sev in (((108, 220), 0), ((104, 216), 1), ((112, 240), 2)):
        i = int(((noktalar[:, 0] == nokta[0]) & (noktalar[:, 1] == nokta[1]) & (seviye == sev)).nonzero())
        print(f"P{sev + 3} nokta {nokta}: atanan gt {'ABC'[gidx[i]] if gidx[i] >= 0 else '-'}, "
              f"ltrb {[round(v, 1) for v in hedef[i].tolist()] if gidx[i] >= 0 else '-'}, "
              f"merkezlilik {mz[i].item():.6f}")
        for g in range(3):
            x0, y0, x1, y1 = kutular[g].tolist()
            l, t, r, b = nokta[0] - x0, nokta[1] - y0, x1 - nokta[0], y1 - nokta[1]
            print(f"    {'ABC'[g]}: l,t,r,b = {l:.0f},{t:.0f},{r:.0f},{b:.0f}  min {min(l, t, r, b):.0f}  "
                  f"max {max(l, t, r, b):.0f}")
    for g in range(3):
        sayi = [int(((gidx == g) & (seviye == k)).sum()) for k in range(3)]
        print(f"gt {'ABC'[g]} pozitif nokta sayısı P3/P4/P5: {sayi}")
    s2, g2, m2 = fcos_hedef_dongu(noktalar, seviye, kutular, siniflar)
    ok = torch.equal(s2, sinif) and torch.equal(g2, gidx) and (m2 - mz).abs().max().item() < 1e-12
    print(f"döngü ile vektör sürüm aynı: {'GEÇTİ' if ok else 'KALDI'}")
    # rastgele kutularla da karşılaştır
    g = torch.Generator().manual_seed(0)
    xy = torch.rand(12, 2, generator=g, dtype=torch.float64) * 250
    wh = torch.rand(12, 2, generator=g, dtype=torch.float64) * 200 + 8
    rk = torch.cat([xy, (xy + wh).clamp(max=320)], 1)
    rs = torch.arange(12)
    a1 = fcos_hedef(noktalar, seviye, rk, rs)
    a2 = fcos_hedef_dongu(noktalar, seviye, rk, rs)
    ok2 = torch.equal(a1[0], a2[0]) and torch.equal(a1[1], a2[1]) and (a1[3] - a2[2]).abs().max() < 1e-12
    print(f"12 rastgele kutu: pozitif {int((a1[0] >= 0).sum())}, döngü = vektör: {'GEÇTİ' if ok2 else 'KALDI'}")
    p = gidx >= 0
    geri = torch.stack([noktalar[p, 0] - hedef[p, 0], noktalar[p, 1] - hedef[p, 1],
                        noktalar[p, 0] + hedef[p, 2], noktalar[p, 1] + hedef[p, 3]], 1)
    hata = (geri - kutular[gidx[p]]).abs().max().item()
    print(f"gidiş-dönüş (ltrb -> kutu) en büyük hata {hata:.1e} (eşik 1e-9): {'GEÇTİ' if hata < 1e-9 else 'KALDI'}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    renk = ["tab:blue", "tab:orange", "tab:green"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 5.2))
    for a in ax:
        for gi_, k in enumerate(kutular.tolist()):
            a.add_patch(Rectangle((k[0], k[1]), k[2] - k[0], k[3] - k[1], fill=False, ec=renk[gi_], lw=2))
            a.text(k[0] + 2, k[1] - 4, "ABC"[gi_], color=renk[gi_], fontsize=11, weight="bold")
        a.set_xlim(0, 200)
        a.set_ylim(290, 30)
        a.set_aspect("equal")
    isaret = ["o", "s", "D"]
    boy = [10, 30, 70]
    for k in range(3):
        m_ = seviye == k
        ax[0].scatter(noktalar[m_ & ~p, 0], noktalar[m_ & ~p, 1], s=boy[k] / 4, c="0.85", marker=isaret[k])
        for gi_ in range(3):
            mm = m_ & (gidx == gi_)
            ax[0].scatter(noktalar[mm, 0], noktalar[mm, 1], s=boy[k], c=renk[gi_], marker=isaret[k],
                          label=f"P{k + 3} → {'ABC'[gi_]}" if mm.any() else None)
    ax[0].legend(fontsize=8, loc="lower right")
    ax[0].set_title("Atama: işaret seviye (P3 ●, P4 ■, P5 ◆), renk gt")
    sc = ax[1].scatter(noktalar[p, 0], noktalar[p, 1], c=mz[p], s=[boy[k] for k in seviye[p].tolist()],
                       cmap="viridis", vmin=0, vmax=1)
    fig.colorbar(sc, ax=ax[1], label="merkezlilik")
    ax[1].set_title("Pozitif noktaların merkezliliği")
    fig.tight_layout()
    fig.savefig(CIKTI / "0016_fcos_atama.png", dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------- 4. etiket atama
def iou_xyxy(a, b):
    """a [N,4], b [M,4] -> [N,M] IoU."""
    lt = torch.maximum(a[:, None, :2], b[None, :, :2])
    rb = torch.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = (rb - lt).clamp(min=0)
    ic = wh[..., 0] * wh[..., 1]
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return ic / (aa[:, None] + ab[None] - ic)


def ciou_cift(b1, b2, eps=1e-7):
    """CIoU (Ders 0014), eşleşen çiftler [N,4] xyxy; Ultralytics'in eps yerleşimiyle."""
    w1, h1 = b1[:, 2] - b1[:, 0], b1[:, 3] - b1[:, 1] + eps
    w2, h2 = b2[:, 2] - b2[:, 0], b2[:, 3] - b2[:, 1] + eps
    ic = ((torch.minimum(b1[:, 2], b2[:, 2]) - torch.maximum(b1[:, 0], b2[:, 0])).clamp(0)
          * (torch.minimum(b1[:, 3], b2[:, 3]) - torch.maximum(b1[:, 1], b2[:, 1])).clamp(0))
    bir = w1 * h1 + w2 * h2 - ic + eps
    iou = ic / bir
    cw = torch.maximum(b1[:, 2], b2[:, 2]) - torch.minimum(b1[:, 0], b2[:, 0])
    ch = torch.maximum(b1[:, 3], b2[:, 3]) - torch.minimum(b1[:, 1], b2[:, 1])
    c2 = cw ** 2 + ch ** 2 + eps
    rho2 = ((b2[:, 0] + b2[:, 2] - b1[:, 0] - b1[:, 2]) ** 2 + (b2[:, 1] + b2[:, 3] - b1[:, 1] - b1[:, 3]) ** 2) / 4
    v = (4 / math.pi ** 2) * (torch.atan(w2 / h2) - torch.atan(w1 / h1)) ** 2
    a = v / (1 - iou + v + eps)
    return iou - (rho2 / c2 + v * a)


def tal_ata(skor, tahmin, noktalar, gt_sinif, gt_kutu, topk=10, alpha=0.5, beta=6.0, adim=16, eps=1e-9):
    """Görev hizalı atama (TOOD), sıfırdan. skor [A,C] olasılık, tahmin [A,4] xyxy."""
    G, A = len(gt_kutu), len(noktalar)
    # 1) aday: nokta gt kutusunun içinde (kenarı adımdan küçük kutu adıma büyütülür)
    k = gt_kutu.clone()
    c, wh = (k[:, :2] + k[:, 2:]) / 2, k[:, 2:] - k[:, :2]
    wh = torch.where(wh < adim, torch.full_like(wh, adim), wh)
    k = torch.cat([c - wh / 2, c + wh / 2], 1)
    icinde = ((noktalar[None, :, 0] - k[:, None, 0] > eps) & (noktalar[None, :, 1] - k[:, None, 1] > eps)
              & (k[:, None, 2] - noktalar[None, :, 0] > eps) & (k[:, None, 3] - noktalar[None, :, 1] > eps))
    # 2) hizalama metriği t = s^alpha u^beta, yalnız adaylarda
    u = torch.zeros(G, A, dtype=skor.dtype)
    t = torch.zeros(G, A, dtype=skor.dtype)
    for g in range(G):
        i = icinde[g].nonzero().squeeze(1)
        ug = ciou_cift(gt_kutu[g].expand(len(i), 4), tahmin[i]).clamp(0)
        u[g, i] = ug
        t[g, i] = skor[i, gt_sinif[g]] ** alpha * ug ** beta
    # 3) her gt için en büyük k metrik
    poz = torch.zeros(G, A, dtype=torch.bool)
    for g in range(G):
        poz[g, torch.topk(t[g], topk).indices] = True
    poz &= icinde
    # 4) birden çok gt'ye atanan nokta en büyük IoU'lu gt'de kalır
    coklu = poz.sum(0) > 1
    en_iyi = u.argmax(0)
    for a in coklu.nonzero().squeeze(1).tolist():
        poz[:, a] = False
        poz[en_iyi[a], a] = True
    # 5) yumuşak hedef: t_hat = t * max(u) / max(t), gt başına
    tp, up = t * poz, u * poz
    t_hat = tp * up.amax(1, keepdim=True) / (tp.amax(1, keepdim=True) + eps)
    fg = poz.any(0)
    gidx = poz.to(torch.int64).argmax(0)
    hedef = torch.zeros(A, skor.shape[1], dtype=skor.dtype)
    hedef[fg, gt_sinif[gidx[fg]]] = t_hat.amax(0)[fg]
    return fg, gidx, hedef, t, u


def bolum4():
    print("\n=== 4. Etiket atama: IoU eşiği, ATSS, TAL ===")
    # ATSS istatistiği, elle örnek
    v = torch.tensor([0.60, 0.45, 0.30, 0.15, 0.05], dtype=torch.float64)
    print(f"ATSS elle: ortalama {v.mean():.6f}, std (n-1) {v.std():.6f}, eşik {v.mean() + v.std():.6f}; "
          f"std (n) {v.std(unbiased=False):.6f}, eşik {v.mean() + v.std(unbiased=False):.6f}")
    # ATSS geometrik: 320x320, P3-P5, gt A
    noktalar, seviye = fcos_noktalari(320, 320)
    gt = torch.tensor([[40.0, 60.0, 120.0, 260.0]], dtype=torch.float64)
    capa = torch.cat([noktalar - 4 * torch.tensor(FCOS_ADIM)[seviye, None],
                      noktalar + 4 * torch.tensor(FCOS_ADIM)[seviye, None]], 1)   # kenar 8s kare çapa
    iou = iou_xyxy(capa, gt)[:, 0]
    merkez = (gt[0, :2] + gt[0, 2:]) / 2
    aday = []
    for k in range(3):
        i = (seviye == k).nonzero().squeeze(1)
        d = (noktalar[i] - merkez).norm(dim=1)
        aday.append(i[torch.argsort(d, stable=True)[:9]])
    aday = torch.cat(aday)
    esik = iou[aday].mean() + iou[aday].std()
    icinde = ((noktalar[aday] > gt[0, :2]) & (noktalar[aday] < gt[0, 2:])).all(1)
    atss_poz = aday[(iou[aday] >= esik) & icinde]
    print(f"ATSS gt A: 27 aday, IoU ortalama {iou[aday].mean():.4f}, std {iou[aday].std():.4f}, "
          f"eşik {esik:.4f}; pozitif {len(atss_poz)} "
          f"(P3/P4/P5: {[int((seviye[atss_poz] == k).sum()) for k in range(3)]})")
    print("  seviye başına en büyük aday IoU:",
          [round(iou[aday[9 * k:9 * k + 9]].max().item(), 4) for k in range(3)])
    print(f"IoU >= 0,5 kuralı (RetinaNet): pozitif {int((iou >= 0.5).sum())}, "
          f"yok sayılan [0,4; 0,5) {int(((iou >= 0.4) & (iou < 0.5)).sum())}")

    # TAL: sıfırdan ile Ultralytics karşılaştırması
    from ultralytics.utils.tal import TaskAlignedAssigner
    torch.manual_seed(0)
    noktalar, _ = fcos_noktalari(64, 64)
    A, C = len(noktalar), 4
    skor = torch.rand(A, C, dtype=torch.float64)
    ltrb = torch.rand(A, 4, dtype=torch.float64) * 26 + 4
    tahmin = torch.cat([noktalar - ltrb[:, :2], noktalar + ltrb[:, 2:]], 1)
    gt_kutu = torch.tensor([[4.0, 6.0, 40.0, 30.0], [20.0, 18.0, 60.0, 62.0], [30.0, 4.0, 42.0, 14.0]],
                           dtype=torch.float64)
    gt_sinif = torch.tensor([0, 2, 2])
    fg, gidx, hedef, t, u = tal_ata(skor, tahmin, noktalar, gt_sinif, gt_kutu)
    ata = TaskAlignedAssigner(topk=10, num_classes=C, alpha=0.5, beta=6.0, stride=[8, 16, 32])
    _, _, us_hedef, us_fg, us_gidx = ata(skor[None], tahmin[None], noktalar, gt_sinif[None, :, None].double(),
                                         gt_kutu[None], torch.ones(1, 3, 1, dtype=torch.float64))
    print(f"TAL: {A} nokta, 3 gt, topk 10, alpha 0,5, beta 6; pozitif sayısı (gt başına) "
          f"{[int(((gidx == g) & fg).sum()) for g in range(3)]}")
    ayni = torch.equal(fg, us_fg[0].bool()) and torch.equal(gidx[fg], us_gidx[0][fg])
    fark = (hedef - us_hedef[0]).abs().max().item()
    print(f"Ultralytics TaskAlignedAssigner ile: pozitif maske ve gt indeksi aynı {ayni}, "
          f"yumuşak hedef farkı {fark:.2e} (eşik 1e-9): {'GEÇTİ' if ayni and fark < 1e-9 else 'KALDI'}")
    g0 = (gidx == 0) & fg
    sira = torch.argsort(t[0][g0], descending=True)
    print("gt 0'ın pozitifleri: s, u, t, hedef")
    for j in sira[:4].tolist():
        a = g0.nonzero().squeeze(1)[j]
        print(f"  nokta {tuple(int(v) for v in noktalar[a].tolist())}: s {skor[a, 0]:.4f}  u {u[0, a]:.4f}  "
              f"t {t[0, a]:.6f}  hedef {hedef[a, 0]:.6f}")
    print(f"  gt 0: max u {(u[0] * g0).max():.4f}, max t {(t[0] * g0).max():.6f}")


# ---------------------------------------------------------------- 5. DFL
def dfl_kayip(logit, y):
    """GFL'deki DFL: y_i <= y < y_{i+1} için -( (y_{i+1}-y) ln S_i + (y-y_i) ln S_{i+1} )."""
    R = logit.shape[-1]
    y = y.clamp(0, R - 1 - 0.01)
    i = y.floor().long()
    wl = (i + 1) - y
    wr = y - i
    logp = F.log_softmax(logit, -1)
    return -(wl * logp.gather(-1, i[..., None])[..., 0] + wr * logp.gather(-1, (i + 1)[..., None])[..., 0])


def bolum5():
    print("\n=== 5. Dağılım odak kaybı (DFL) ===")
    from ultralytics.nn.modules.block import DFL
    from ultralytics.utils.loss import DFLoss
    logit = torch.tensor([0.0, 2.0, 1.0, -1.0], dtype=torch.float64)
    S = logit.softmax(0)
    print("S =", [round(v, 6) for v in S.tolist()], " E[y] =", round((S * torch.arange(4.0)).sum().item(), 6))
    print(f"DFL(y = 1,3) = {dfl_kayip(logit, torch.tensor(1.3, dtype=torch.float64)).item():.6f}")
    ideal = torch.log(torch.tensor([1e-12, 0.7, 0.3, 1e-12], dtype=torch.float64))
    Si = ideal.softmax(0)
    print(f"en iyi dağılım S = (0; 0,7; 0,3; 0): kayıp {dfl_kayip(ideal, torch.tensor(1.3, dtype=torch.float64)).item():.6f}, "
          f"E[y] = {(Si * torch.arange(4.0)).sum().item():.6f}")
    torch.manual_seed(0)
    R, N = 16, 64
    p = torch.randn(N, 4, R)
    y = torch.rand(N, 4) * 15.5
    benim = dfl_kayip(p, y).mean(-1, keepdim=True)
    us = DFLoss(R)(p.view(-1, R), y.clone())
    print(f"Ultralytics DFLoss ile fark {(benim - us).abs().max().item():.2e} (eşik 1e-6): "
          f"{'GEÇTİ' if (benim - us).abs().max().item() < 1e-6 else 'KALDI'}")
    beklenen = (p.softmax(-1) * torch.arange(R, dtype=torch.float32)).sum(-1)     # [N,4]
    katman = DFL(R)(p.permute(1, 2, 0).reshape(1, 4 * R, N))                       # [1,4,N]
    print(f"beklenen değer ile Ultralytics DFL katmanı farkı {(beklenen.T - katman[0]).abs().max().item():.2e}")


# ---------------------------------------------------------------- 6-7. model boyutları, MuSGD
def bolum6():
    print("\n=== 6. YOLO26 boyutları ===")
    from ultralytics import YOLO
    from ultralytics.utils.torch_utils import get_flops
    print("boy  derinlik genişlik  param (iki başlık)  param (bire-bir, kaynaşık)  GFLOPs (640, kaynaşık)")
    for b in "nsmlx":
        m = YOLO(f"yolo26{b}.yaml").model
        p_iki = sum(q.numel() for q in m.parameters())
        m2 = copy.deepcopy(m).eval()
        m2.model[-1].end2end = True
        with contextlib.redirect_stdout(io.StringIO()):
            m2.fuse(verbose=False)
        p_tek = sum(q.numel() for q in m2.parameters())
        gf = get_flops(m2, 640)
        olc = m.yaml["scales"][b]
        print(f"{b:3s}  {olc[0]:.2f}     {olc[1]:.2f}      {p_iki / 1e6:8.3f} M          {p_tek / 1e6:8.3f} M"
              f"                {gf:6.1f}")
        del m, m2
    m = YOLO(str(AGIRLIK / "yolo26n.pt")).model
    bas = m.model[-1]
    print(f"yolo26n.pt başlığı: {type(bas).__name__}, nc {bas.nc}, reg_max {bas.reg_max}, "
          f"adımlar {bas.stride.tolist()}, bire-bir dal var: {bas.one2one_cv2 is not None}")
    print(f"kutu dalı son katman çıkış kanalı {bas.cv2[0][-1].out_channels} (= 4 x reg_max), "
          f"sınıf dalı {bas.cv3[0][-1].out_channels}")


def ns_dikgen(G, adim=5, eps=1e-7):
    """Newton-Schulz beşinci derece yineleme (Muon katsayıları), float32."""
    X = G / (G.norm() + eps)
    tr = G.shape[0] > G.shape[1]
    if tr:
        X = X.T
    a, b, c = 3.4445, -4.7750, 2.0315
    for _ in range(adim):
        A = X @ X.T
        X = a * X + (b * A + c * A @ A) @ X
    return X.T if tr else X


def bolum7():
    print("\n=== 7. MuSGD: Newton-Schulz dikgenleştirmesi ===")
    from ultralytics.optim.muon import zeropower_via_newtonschulz5
    torch.manual_seed(0)
    G = torch.randn(64, 32) @ torch.diag(torch.logspace(0, -3, 32))   # kötü koşullu gradyan
    U, Sg, Vh = torch.linalg.svd(G, full_matrices=False)
    print(f"G tekil değerleri: en büyük {Sg.max():.4f}, en küçük {Sg.min():.6f}, koşul sayısı {Sg.max() / Sg.min():.0f}")
    for ad, X in (("sıfırdan (float32)", ns_dikgen(G)),
                  ("Ultralytics (bfloat16)", zeropower_via_newtonschulz5(G).float())):
        s = torch.linalg.svdvals(X)
        print(f"{ad:24s}: tekil değerler [{s.min():.3f}, {s.max():.3f}], "
              f"||X - U V^T|| / ||U V^T|| = {(X - U @ Vh).norm() / (U @ Vh).norm():.3f}")
    G2 = torch.randn(64, 32)
    s2 = torch.linalg.svdvals(ns_dikgen(G2))
    print(f"iyi koşullu G (randn, koşul {torch.linalg.cond(G2):.1f}): tekil değerler [{s2.min():.3f}, {s2.max():.3f}]")
    d = (ns_dikgen(G) - zeropower_via_newtonschulz5(G).float()).abs().max().item()
    print(f"iki sürümün en büyük farkı {d:.3f} (bfloat16 yuvarlaması)")
    print("ölçek: sqrt(max(1, satır/sütun)) =", math.sqrt(max(1, 64 / 32)))


# ---------------------------------------------------------------- COCO değerlendirici (Ders 0014 arayüzü)
IOU_ESIKLERI = np.linspace(.5, 0.95, int(np.round((0.95 - .5) / .05)) + 1, endpoint=True)
GERI_CAGIRMA = np.linspace(.0, 1.00, int(np.round((1.00 - .0) / .01)) + 1, endpoint=True)
ALANLAR = {"all": (0 ** 2, 1e5 ** 2), "small": (0 ** 2, 32 ** 2), "medium": (32 ** 2, 96 ** 2),
           "large": (96 ** 2, 1e5 ** 2)}


def _kutu_iou(dt, gt, kalabalik):
    """xywh kutular; kalabalık gt'de payda tahminin alanı (pycocotools maskApi bbIou ile aynı)."""
    D, G = len(dt), len(gt)
    o = np.zeros((D, G))
    for g in range(G):
        gx, gy, gw, gh = gt[g]
        ga = gw * gh
        for d in range(D):
            dx, dy, dw, dh = dt[d]
            w = min(dx + dw, gx + gw) - max(dx, gx)
            if w <= 0:
                continue
            h = min(dy + dh, gy + gh) - max(dy, gy)
            if h <= 0:
                continue
            i = w * h
            u = dw * dh if kalabalik[g] else dw * dh + ga - i
            o[d, g] = i / u
    return o


def coco_map(gt, tespitler, max_det=100):
    """COCO kutu mAP'si sıfırdan.

    gt: COCO JSON sözlüğü (images, annotations, categories).
    tespitler: [{"image_id", "category_id", "bbox": [x, y, w, h], "score"}].
    Dönüş: {"AP", "AP50", "AP75", "APs", "APm", "APl", "AR100"}.
    """
    img_ids = sorted({im["id"] for im in gt["images"]})
    cat_ids = sorted({c["id"] for c in gt["categories"]})
    gts, dts = defaultdict(list), defaultdict(list)
    for a in gt["annotations"]:
        gts[a["image_id"], a["category_id"]].append(a)
    for i, d in enumerate(tespitler):
        d = dict(d, id=i + 1, area=d["bbox"][2] * d["bbox"][3])
        dts[d["image_id"], d["category_id"]].append(d)
    T, R = len(IOU_ESIKLERI), len(GERI_CAGIRMA)
    duyarlik = -np.ones((T, R, len(cat_ids), len(ALANLAR)))
    geri = -np.ones((T, len(cat_ids), len(ALANLAR)))
    for k, c in enumerate(cat_ids):
        # IoU: tahminler skora göre sıralı, en çok max_det
        iou_tab = {}
        for im in img_ids:
            g, d = gts[im, c], dts[im, c]
            if not g and not d:
                continue
            d = [d[i] for i in np.argsort([-x["score"] for x in d], kind="mergesort")][:max_det]
            iou_tab[im] = _kutu_iou([x["bbox"] for x in d], [x["bbox"] for x in g],
                                    [int(x["iscrowd"]) for x in g])
        for a, (alo, ahi) in enumerate(ALANLAR.values()):
            skorlar, eslesme, yoksay_d, yoksay_g = [], [], [], []
            for im in img_ids:
                g, d = gts[im, c], dts[im, c]
                if not g and not d:
                    continue
                g_ys = [1 if (x["iscrowd"] or x["area"] < alo or x["area"] > ahi) else 0 for x in g]
                gsira = np.argsort(g_ys, kind="mergesort")
                g = [g[i] for i in gsira]
                g_ys = np.array([g_ys[i] for i in gsira])
                d = [d[i] for i in np.argsort([-x["score"] for x in d], kind="mergesort")][:max_det]
                kal = [int(x["iscrowd"]) for x in g]
                ious = iou_tab[im][:, gsira] if iou_tab[im].size else iou_tab[im]
                gtm = np.zeros((T, len(g)))
                dtm = np.zeros((T, len(d)))
                dt_ys = np.zeros((T, len(d)))
                if ious.size:
                    for ti, t in enumerate(IOU_ESIKLERI):
                        for di in range(len(d)):
                            en = min([t, 1 - 1e-10])
                            m = -1
                            for gi in range(len(g)):
                                if gtm[ti, gi] > 0 and not kal[gi]:
                                    continue          # bu gt eşlendi (kalabalık değilse)
                                if m > -1 and g_ys[m] == 0 and g_ys[gi] == 1:
                                    break             # yok sayılan gt'lere geçme
                                if ious[di, gi] < en:
                                    continue
                                en, m = ious[di, gi], gi
                            if m == -1:
                                continue
                            dt_ys[ti, di] = g_ys[m]
                            dtm[ti, di] = g[m]["id"]
                            gtm[ti, m] = d[di]["id"]
                disari = np.array([x["area"] < alo or x["area"] > ahi for x in d]).reshape(1, len(d))
                dt_ys = np.logical_or(dt_ys, np.logical_and(dtm == 0, np.repeat(disari, T, 0)))
                skorlar.append(np.array([x["score"] for x in d]))
                eslesme.append(dtm)
                yoksay_d.append(dt_ys)
                yoksay_g.append(g_ys)
            if not skorlar:
                continue
            s = np.concatenate(skorlar)
            sira = np.argsort(-s, kind="mergesort")
            dtm = np.concatenate(eslesme, axis=1)[:, sira]
            dyok = np.concatenate(yoksay_d, axis=1)[:, sira]
            npig = np.count_nonzero(np.concatenate(yoksay_g) == 0)
            if npig == 0:
                continue
            tps = np.logical_and(dtm, np.logical_not(dyok))
            fps = np.logical_and(np.logical_not(dtm), np.logical_not(dyok))
            tp_top = np.cumsum(tps, axis=1).astype(dtype=float)
            fp_top = np.cumsum(fps, axis=1).astype(dtype=float)
            for ti, (tp, fp) in enumerate(zip(tp_top, fp_top)):
                nd = len(tp)
                rc = tp / npig
                pr = (tp / (fp + tp + np.spacing(1))).tolist()
                q = np.zeros(R).tolist()
                geri[ti, k, a] = rc[-1] if nd else 0
                for i in range(nd - 1, 0, -1):    # kesinlik zarfı: sağdan sola en büyük
                    if pr[i] > pr[i - 1]:
                        pr[i - 1] = pr[i]
                ind = np.searchsorted(rc, GERI_CAGIRMA, side="left")
                for ri, pi in enumerate(ind):
                    if pi >= nd:
                        break
                    q[ri] = pr[pi]
                duyarlik[ti, :, k, a] = np.array(q)

    def ort(x):
        x = x[x > -1]
        return float(np.mean(x)) if x.size else -1.0
    t50 = int(np.where(IOU_ESIKLERI == .5)[0][0])
    t75 = int(np.where(IOU_ESIKLERI == .75)[0][0])
    return {"AP": ort(duyarlik[:, :, :, 0]), "AP50": ort(duyarlik[t50, :, :, 0]),
            "AP75": ort(duyarlik[t75, :, :, 0]), "APs": ort(duyarlik[:, :, :, 1]),
            "APm": ort(duyarlik[:, :, :, 2]), "APl": ort(duyarlik[:, :, :, 3]),
            "AR100": ort(geri[:, :, 0])}


def pycoco_map(gt, tespitler):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    with contextlib.redirect_stdout(io.StringIO()):
        cg = COCO()
        cg.dataset = copy.deepcopy(gt)
        cg.createIndex()
        cd = cg.loadRes(copy.deepcopy(tespitler)) if tespitler else COCO()
        e = COCOeval(cg, cd, "bbox")
        e.params.imgIds = sorted(im["id"] for im in gt["images"])
        e.evaluate()
        e.accumulate()
        e.summarize()
    s = e.stats
    return {"AP": s[0], "AP50": s[1], "AP75": s[2], "APs": s[3], "APm": s[4], "APl": s[5], "AR100": s[8]}


def yaz_map(ad, m):
    print(f"{ad:34s} AP {m['AP']:.4f}  AP50 {m['AP50']:.4f}  AP75 {m['AP75']:.4f}  "
          f"APs {m['APs']:.4f}  APm {m['APm']:.4f}  APl {m['APl']:.4f}")


# ---------------------------------------------------------------- 8-10. YOLO26 ile COCO
def yolo_veri_kur(gt):
    """500 görüntüyü Ultralytics biçimine (images/val, labels/val) çevirir; kalabalık kutular atlanır."""
    kok = DENETIM / "0016_coco500"
    (kok / "images" / "val").mkdir(parents=True, exist_ok=True)
    (kok / "labels" / "val").mkdir(parents=True, exist_ok=True)
    cat_ids = [c["id"] for c in gt["categories"]]
    etiket = defaultdict(list)
    for a in gt["annotations"]:
        if not a["iscrowd"]:
            etiket[a["image_id"]].append(a)
    for im in gt["images"]:
        hedef = kok / "images" / "val" / im["file_name"]
        if not hedef.exists():
            try:
                os.link(COCO_DIR / "val2017" / im["file_name"], hedef)
            except OSError:
                shutil.copy2(COCO_DIR / "val2017" / im["file_name"], hedef)
        W, H = im["width"], im["height"]
        satirlar = []
        for a in etiket[im["id"]]:
            x, y, w, h = a["bbox"]
            if w <= 0 or h <= 0:
                continue
            satirlar.append(f"{cat_ids.index(a['category_id'])} {(x + w / 2) / W:.6f} {(y + h / 2) / H:.6f} "
                            f"{w / W:.6f} {h / H:.6f}")
        (kok / "labels" / "val" / (Path(im["file_name"]).stem + ".txt")).write_text("\n".join(satirlar))
    adlar = {i: c["name"] for i, c in enumerate(gt["categories"])}
    yaml_val = DENETIM / "0016_coco500.yaml"
    yaml_egt = DENETIM / "0016_coco128_egitim.yaml"
    ortak = "names:\n" + "".join(f"  {i}: {n}\n" for i, n in adlar.items())
    yaml_val.write_text(f"path: {kok.as_posix()}\ntrain: images/val\nval: images/val\n" + ortak, encoding="utf-8")
    yaml_egt.write_text(f"path: {(VERI / 'coco128').as_posix()}\ntrain: images/train2017\n"
                        f"val: {(kok / 'images' / 'val').as_posix()}\n" + ortak, encoding="utf-8")
    return yaml_val, yaml_egt


def sonuc_tespit(r, iid, cat_ids):
    b = r.boxes
    xyxy = b.xyxy.cpu().double().numpy()
    out = []
    for (x1, y1, x2, y2), s, c in zip(xyxy.tolist(), b.conf.cpu().tolist(), b.cls.cpu().int().tolist()):
        out.append({"image_id": iid, "category_id": cat_ids[c], "bbox": [x1, y1, x2 - x1, y2 - y1],
                    "score": float(s)})
    return out


def tahmin_et(agirlik, gt, **kw):
    from ultralytics import YOLO
    model = YOLO(str(agirlik))
    cat_ids = [c["id"] for c in gt["categories"]]
    dets, hiz, kopya = [], [], []
    for im in gt["images"]:
        r = model.predict(str(COCO_DIR / "val2017" / im["file_name"]), imgsz=640, verbose=False, **kw)[0]
        hiz.append([r.speed["preprocess"], r.speed["inference"], r.speed["postprocess"]])
        d = sonuc_tespit(r, im["id"], cat_ids)
        dets += d
        # tekrar: aynı sınıfta, skor > 0,25, IoU > 0,6 olan kutu çiftleri
        b = r.boxes
        m = b.conf > 0.25
        kx, kc = b.xyxy[m].double().cpu(), b.cls[m].cpu()
        n = 0
        if len(kx) > 1:
            iou = iou_xyxy(kx, kx)
            ayni = kc[:, None] == kc[None]
            n = int((torch.triu(iou > 0.6, 1) & ayni).sum())
        kopya.append(n)
    return dets, np.array(hiz), np.array(kopya)


def ultra_val(agirlik, yaml_val, ad, **kw):
    from ultralytics import YOLO
    m = YOLO(str(agirlik)).val(data=str(yaml_val), imgsz=640, batch=16, conf=0.001, iou=0.7, workers=0,
                               plots=False, verbose=False, project=str(DENETIM / "0016_runs"), name=ad,
                               exist_ok=True, **kw)
    return float(m.box.map), float(m.box.map50)


def bolum8(gt, yaml_val):
    print("\n=== 8. YOLO26n ön eğitimli, COCO val2017 ilk 500 görüntü ===")
    n_ann = sum(1 for a in gt["annotations"])
    n_crowd = sum(1 for a in gt["annotations"] if a["iscrowd"])
    print(f"{len(gt['images'])} görüntü, {n_ann} kutu ({n_crowd} kalabalık), {len(gt['categories'])} sınıf")
    w = AGIRLIK / "yolo26n.pt"
    sonuc = {}
    for ad, kw in (("bire-bir (nms=False)", dict(nms=False, conf=0.001, max_det=300)),
                   ("bire-çok + NMS (iou 0,7)", dict(conf=0.001, iou=0.7, max_det=300))):
        dets, hiz, _ = tahmin_et(w, gt, **kw)
        t0 = time.time()
        m1 = coco_map(gt, dets)
        t1 = time.time()
        m2 = pycoco_map(gt, dets)
        t2 = time.time()
        sonuc[ad] = (dets, m1)
        print(f"-- {ad}: {len(dets)} tespit")
        yaz_map("   kendi değerlendirici", m1)
        yaz_map("   pycocotools", m2)
        fark = max(abs(m1[k] - m2[k]) for k in m1)
        print(f"   en büyük fark {fark:.2e} (eşik 1e-9): {'GEÇTİ' if fark < 1e-9 else 'KALDI'}; "
              f"süre kendi {t1 - t0:.1f} s, pycocotools {t2 - t1:.1f} s")
    print("gecikme (ms / görüntü, batch 1, 640; conf 0,25; ortanca):")
    for ad, kw in (("bire-bir (nms=False)", dict(nms=False, conf=0.25)),
                   ("bire-çok + NMS (iou 0,7)", dict(conf=0.25, iou=0.7)),
                   ("bire-çok, NMS yok (iou 1,0)", dict(conf=0.25, iou=1.0))):
        _, hiz, kopya = tahmin_et(w, gt, **kw)
        ort = np.median(hiz, 0)
        print(f"  {ad:28s} ön {ort[0]:.2f}  ağ {ort[1]:.2f}  son {ort[2]:.2f}  toplam {ort.sum():.2f}; "
              f"tekrar çifti / görüntü {kopya.mean():.3f}")
    for ad, kw in (("bire-bir (nms=False)", dict(nms=False)), ("bire-çok + NMS", {})):
        mp, mp50 = ultra_val(w, yaml_val, "0016_val_" + ("e2e" if kw else "nms"), **kw)
        print(f"Ultralytics val, {ad}: mAP50-95 {mp:.4f}, mAP50 {mp50:.4f}")
    return sonuc


def bolum9(gt, yaml_val, yaml_egt, epoch=20):
    print(f"\n=== 9. İnce ayar: YOLO26n, coco128, {epoch} epoch ===")
    from ultralytics import YOLO
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    model = YOLO(str(AGIRLIK / "yolo26n.pt"))
    model.train(data=str(yaml_egt), epochs=epoch, imgsz=640, batch=16, workers=0, seed=0, deterministic=True,
                close_mosaic=5, val=False, plots=True, verbose=False, project=str(DENETIM / "0016_runs"),
                name="0016_ince_ayar", exist_ok=True)
    tepe = torch.cuda.max_memory_allocated() / 2 ** 30 if torch.cuda.is_available() else 0.0
    print(f"eğitim süresi {time.time() - t0:.0f} s, tepe GPU belleği {tepe:.2f} GiB")
    kayit = DENETIM / "0016_runs" / "0016_ince_ayar"
    eniyi = kayit / "weights" / "last.pt"
    sat = (kayit / "results.csv").read_text().strip().splitlines()
    bas = [s.strip() for s in sat[0].split(",")]
    for s in (sat[1], sat[-1]):
        v = dict(zip(bas, [x.strip() for x in s.split(",")]))
        print(f"epoch {v['epoch']:>2s}: box {float(v['train/box_loss']):.4f}  cls {float(v['train/cls_loss']):.4f}"
              f"  l1 {float(v.get('train/l1_loss', 'nan')):.4f}")
    ck = torch.load(eniyi, map_location="cpu", weights_only=False)
    print("eniyileyici:", ck["train_args"]["optimizer"], "| lr0 (otomatik seçim sonrası)", ck["train_args"]["lr0"])
    import cv2
    ornek = kayit / "train_batch0.jpg"
    if ornek.exists():
        cv2.imwrite(str(CIKTI / "0016_mozaik.png"), cv2.imread(str(ornek)))
        print("mozaik örneği: cikti/0016_mozaik.png")
    once = ultra_val(AGIRLIK / "yolo26n.pt", yaml_val, "0016_val_e2e", nms=False)
    sonra = ultra_val(eniyi, yaml_val, "0016_val_ince", nms=False)
    dets, _, _ = tahmin_et(eniyi, gt, nms=False, conf=0.001, max_det=300)
    m1, m2 = coco_map(gt, dets), pycoco_map(gt, dets)
    print(f"Ultralytics val (bire-bir) mAP50-95: önce {once[0]:.4f}, sonra {sonra[0]:.4f}; "
          f"mAP50: önce {once[1]:.4f}, sonra {sonra[1]:.4f}")
    yaz_map("ince ayar sonrası, kendi", m1)
    yaz_map("ince ayar sonrası, pycocotools", m2)
    fark = max(abs(m1[k] - m2[k]) for k in m1)
    print(f"kendi - pycocotools en büyük fark {fark:.2e} (eşik 1e-9): {'GEÇTİ' if fark < 1e-9 else 'KALDI'}")
    print(f"Ultralytics val - pycocotools (AP): {sonra[0] - m2['AP']:+.4f}")


def esitle():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def dilim_baslangic(n, T, adim):
    if n <= T:
        return [0]
    s = list(range(0, n - T + 1, adim))
    if s[-1] != n - T:
        s.append(n - T)
    return s


def sahi_ham(model, img, T=320, ortusme=0.2, conf=0.001):
    """Dilimli çıkarım: tam görüntü + örtüşmeli karolar tek batch'te; kutular görüntüye kaydırılır."""
    H, W = img.shape[:2]
    adim = int(T * (1 - ortusme))
    karolar = [(x, y) for y in dilim_baslangic(H, T, adim) for x in dilim_baslangic(W, T, adim)]
    parcalar = [img] + [img[y:y + T, x:x + T] for x, y in karolar]
    kaydir = [(0, 0)] + karolar
    rs = model.predict(parcalar, imgsz=640, conf=conf, nms=False, max_det=300, verbose=False)
    kutu, skor, sinif = [], [], []
    for r, (x, y) in zip(rs, kaydir):
        b = r.boxes
        kutu.append(b.xyxy.cpu().double() + torch.tensor([x, y, x, y], dtype=torch.float64))
        skor.append(b.conf.cpu())
        sinif.append(b.cls.cpu())
    return torch.cat(kutu), torch.cat(skor), torch.cat(sinif), len(karolar)


def birlestir_iou(kutu, skor, sinif, esik=0.5):
    """Sınıf bazlı NMS, ölçü IoU (Ders 0014)."""
    from torchvision.ops import batched_nms
    return batched_nms(kutu.float(), skor.float(), sinif.long(), esik)[:300]


def birlestir_ios(kutu, skor, sinif, esik=0.5):
    """Sınıf bazlı açgözlü bastırma, ölçü IOS = kesişim / küçük kutunun alanı.
    Büyük nesnenin karoda kesilmiş parçası, tam kutunun içinde kaldığı için IOS'u yüksektir ve silinir."""
    sira = torch.argsort(skor, descending=True, stable=True)
    k, c = kutu[sira], sinif[sira]
    alan = (k[:, 2] - k[:, 0]) * (k[:, 3] - k[:, 1])
    lt = torch.maximum(k[:, None, :2], k[None, :, :2])
    rb = torch.minimum(k[:, None, 2:], k[None, :, 2:])
    ic = (rb - lt).clamp(min=0).prod(-1)
    ios = ic / torch.minimum(alan[:, None], alan[None]).clamp(min=1e-9)
    bastir = ((ios > esik) & (c[:, None] == c[None])).numpy()
    silindi = np.zeros(len(k), dtype=bool)
    tut = []
    for i in range(len(k)):
        if silindi[i]:
            continue
        tut.append(i)
        silindi |= bastir[i]
    return sira[torch.tensor(tut, dtype=torch.long)][:300]


def bolum10(gt):
    print("\n=== 10. Dilimli çıkarım (SAHI), karo 320, örtüşme 0,2 ===")
    import cv2
    from ultralytics import YOLO
    model = YOLO(str(AGIRLIK / "yolo26n.pt"))
    cat_ids = [c["id"] for c in gt["categories"]]
    tam, d_iou, d_ios, t_tam, t_dil, t_ios, nkaro = [], [], [], [], [], [], []

    def ekle(liste, iid, k, s, c):
        for (x1, y1, x2, y2), sc, cl in zip(k.tolist(), s.tolist(), c.int().tolist()):
            liste.append({"image_id": iid, "category_id": cat_ids[cl],
                          "bbox": [x1, y1, x2 - x1, y2 - y1], "score": float(sc)})

    model.predict(np.zeros((480, 640, 3), np.uint8), imgsz=640, nms=False, verbose=False)  # ısınma
    for im in gt["images"]:
        img = cv2.imread(str(COCO_DIR / "val2017" / im["file_name"]))
        esitle()
        t0 = time.perf_counter()
        r = model.predict(img, imgsz=640, conf=0.001, nms=False, max_det=300, verbose=False)[0]
        esitle()
        t1 = time.perf_counter()
        k, s, c, nk = sahi_ham(model, img)
        t2 = time.perf_counter()
        i_ios = birlestir_ios(k, s, c)
        t3 = time.perf_counter()
        i_iou = birlestir_iou(k, s, c)
        t_tam.append(t1 - t0)
        t_dil.append(t2 - t1)
        t_ios.append(t3 - t2)
        nkaro.append(nk)
        tam += sonuc_tespit(r, im["id"], cat_ids)
        ekle(d_iou, im["id"], k[i_iou], s[i_iou], c[i_iou])
        ekle(d_ios, im["id"], k[i_ios], s[i_ios], c[i_ios])
    m_tam, m_iou, m_ios = coco_map(gt, tam), coco_map(gt, d_iou), coco_map(gt, d_ios)
    p_ios = pycoco_map(gt, d_ios)
    yaz_map("tam görüntü (640)", m_tam)
    yaz_map("tam + karolar, NMS (IoU 0,5)", m_iou)
    yaz_map("tam + karolar, NMS (IOS 0,5)", m_ios)
    print(f"SAHI (IOS) kendi - pycocotools en büyük fark {max(abs(m_ios[k] - p_ios[k]) for k in m_ios):.2e}")
    print(f"görüntü başına karo sayısı ortalama {np.mean(nkaro):.2f}; gecikme ortanca: tam {1e3 * np.median(t_tam):.1f} ms, "
          f"karolar {1e3 * np.median(t_dil):.1f} ms + IOS birleştirme {1e3 * np.median(t_ios):.1f} ms "
          f"(toplam {(np.median(np.array(t_dil) + np.array(t_ios))) / np.median(t_tam):.1f} kat)")
    # şekil: en çok küçük nesneli görüntü
    kucuk = defaultdict(int)
    for a in gt["annotations"]:
        if a["area"] < 32 ** 2 and not a["iscrowd"]:
            kucuk[a["image_id"]] += 1
    iid = max(kucuk, key=kucuk.get)
    im = next(x for x in gt["images"] if x["id"] == iid)
    img = cv2.imread(str(COCO_DIR / "val2017" / im["file_name"]))
    r = model.predict(img, imgsz=640, conf=0.3, nms=False, verbose=False)[0]
    k, s, c, _ = sahi_ham(model, img, conf=0.3)
    k = k[birlestir_ios(k, s, c)]
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.8))
    H, W = img.shape[:2]
    for a, kutular, baslik in ((ax[0], r.boxes.xyxy.cpu().tolist(), f"tam görüntü: {len(r.boxes)} kutu"),
                               (ax[1], k.cpu().tolist(), f"tam + karolar: {len(k)} kutu")):
        a.imshow(img[:, :, ::-1])
        for x1, y1, x2, y2 in kutular:
            a.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec="yellow", lw=1.2))
        a.set_title(baslik + " (skor > 0,3)")
        a.axis("off")
    adim = int(320 * 0.8)
    for y in dilim_baslangic(H, 320, adim):
        for x in dilim_baslangic(W, 320, adim):
            ax[1].add_patch(Rectangle((x, y), min(320, W), min(320, H), fill=False, ec="cyan", lw=0.8, ls="--"))
    fig.suptitle(f"COCO {iid}: {kucuk[iid]} küçük nesne (alan < 32²)")
    fig.tight_layout()
    fig.savefig(CIKTI / "0016_sahi.png", dpi=100)
    plt.close(fig)
    print(f"şekil: COCO {iid}, küçük gt {kucuk[iid]}; skor > 0,3 kutu: tam {len(r.boxes)}, SAHI {len(k)}")


def main():
    if "--veri" in sys.argv:
        veri_hazirla()
        return
    t_bas = time.time()
    from ultralytics import settings
    settings.update({"sync": False, "runs_dir": str(DENETIM / "0016_runs"), "weights_dir": str(AGIRLIK),
                     "datasets_dir": str(VERI)})
    logging.getLogger("ultralytics").setLevel(logging.WARNING)
    import torchvision
    import ultralytics
    torch.manual_seed(0)
    np.random.seed(0)
    print(f"torch {torch.__version__}, torchvision {torchvision.__version__}, ultralytics {ultralytics.__version__}, "
          f"cihaz {'cuda' if torch.cuda.is_available() else 'cpu'}")
    secim = [a for a in sys.argv[1:] if a.isdigit()]
    bolumler = [int(a) for a in secim] if secim else list(range(1, 11))
    for b, f in ((1, bolum1), (2, bolum2), (3, bolum3), (4, bolum4), (5, bolum5), (6, bolum6), (7, bolum7)):
        if b in bolumler:
            f()
    if any(b in bolumler for b in (8, 9, 10)):
        gt = coco_alt_kume()
        yaml_val, yaml_egt = yolo_veri_kur(gt)
        if 8 in bolumler:
            bolum8(gt, yaml_val)
        if 9 in bolumler:
            bolum9(gt, yaml_val, yaml_egt)
        if 10 in bolumler:
            bolum10(gt)
    if torch.cuda.is_available():
        print(f"\ntepe GPU belleği (süreç) {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB")
    print(f"toplam süre {time.time() - t_bas:.0f} s")


if __name__ == "__main__":
    main()
