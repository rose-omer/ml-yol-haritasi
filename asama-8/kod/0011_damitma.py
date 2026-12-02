"""Ders 0011 — Bilgi damıtma ve verimli öğrenci mimarisi.

Aşamalar (--asama):
  denetim  : 1. elle örnek (sıcaklıklı softmax, KL, gradyan, T^2), 2. T^2 ve logit eşleştirme
             denetimi, 3. EfficientNet negatif phi ile öğrenci boyutu, 4. UIB dört biçim
             (parametre, FLOP, gecikme), 5. öğretmen/öğrenci FLOP, parametre, gecikme
  ogretmen : 6. ResNet-50 öğretmeni CIFAR-10'da sıfırdan eğit, ağırlığı kaydet
  tarama   : 7. ResNet-18 öğrenci: damıtmasız taban, T taraması (alfa = 0,1)
  ek1      : 8a. alfa taraması (T = 4) ve ikinci tohum
  ek2      : 8b. öznitelik damıtma, az veri deneyi
  ciz      : 9. şekiller (0011_tarama.png, 0011_sicaklik.png) ve özet tablo

Veri: CIFAR-10 (asama-5/veri/cifar-10-batches-py). Modeller torchvision ResNet-50/18 iskeleti,
CIFAR gövdesi (3x3 adım 1 ilk evrişim, maxpool yok), rastgele ilklendirme (ImageNet ağırlığı yok).

Çalıştırma (GPU kuralı, her aşama ayrı süreç):
  python araclar/gpu_calistir.py asama-8/.venv-gpu/Scripts/python.exe asama-8/kod/0011_damitma.py --asama denetim ogretmen
  (sonra --asama tarama; sonra --asama ek ciz)
"""
import argparse
import importlib.util
import json
import math
import pickle
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torch.utils.flop_counter import FlopCounterMode

KOD = Path(__file__).resolve().parent
KOK = KOD.parent                                   # asama-8
CIKTI = KOD / "cikti"
DENETIM = KOK / ".denetim"
CIFAR = KOK.parent / "asama-5" / "veri" / "cifar-10-batches-py"
OGRETMEN_YOL = DENETIM / "0011_ogretmen.pt"
SONUC_YOL = DENETIM / "0011_sonuc.json"
CIHAZ = "cuda"
ORT = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)   # CIFAR-10 kanal ortalaması
SS = torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1)    # CIFAR-10 kanal standart sapması

# Ders 0005'in ölçüm yardımcısını yeniden kullan (yüzdelik, özet, olc)
_spec = importlib.util.spec_from_file_location("ders0005", KOD / "0005_cikarim_profili.py")
ders0005 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ders0005)


# ---------------------------------------------------------------- damıtma kaybı
def sicak_softmax(z, T):
    """p_i = exp(z_i/T) / sum_j exp(z_j/T); en büyük logit çıkarılarak (taşma önlemi)."""
    u = z / T
    u = u - u.max(dim=-1, keepdim=True).values
    e = torch.exp(u)
    return e / e.sum(dim=-1, keepdim=True)


def damitma_kaybi(z_s, z_t, y, T, alfa):
    """L = alfa * CE(y, p_s) + (1 - alfa) * T^2 * KL(p_t^T || p_s^T); batch ortalaması."""
    ce = F.cross_entropy(z_s, y)                              # sert hedef, T = 1
    log_q = F.log_softmax(z_s / T, dim=1)                     # öğrencinin log olasılığı, sıcaklık T
    p = F.softmax(z_t / T, dim=1)                             # öğretmenin yumuşak hedefi
    kl = F.kl_div(log_q, p, reduction="batchmean")            # sum p (ln p - ln q) / B
    return alfa * ce + (1 - alfa) * T * T * kl, ce, kl


# ---------------------------------------------------------------- 1. elle örnek
def bolum1():
    print("=== 1. Elle örnek: C = 3, y = 0, alfa = 0.1 ===")
    v = torch.tensor([[2.0, 0.0, -2.0]])                     # öğretmen logitleri
    z = torch.tensor([[1.0, 0.0, -1.0]], requires_grad=True)  # öğrenci logitleri
    y = torch.tensor([0])
    for T in (1.0, 4.0):
        p = sicak_softmax(v, T)
        q = sicak_softmax(z.detach(), T)
        kl_el = (p * (p.log() - q.log())).sum()
        print(f"T={T:.0f}: p_t={np.round(p[0].numpy(), 4)}  p_s={np.round(q[0].numpy(), 4)}  "
              f"KL={kl_el.item():.5f}")
        z.grad = None
        _, _, kl = damitma_kaybi(z, v, y, T, 0.1)
        kl.backward()
        g = z.grad[0].numpy()
        el = ((q - p) / T)[0].numpy()
        yak = ((z.detach() - z.detach().mean()) - (v - v.mean()))[0].numpy() / (3 * T * T)
        print(f"     dKL/dz autograd={np.round(g, 5)}  (q-p)/T={np.round(el, 5)}  "
              f"logit eşleştirme (z-v)/(C T^2)={np.round(yak, 5)}")
        print(f"     T^2 * dKL/dz = {np.round(g * T * T, 5)}")
    # birleşik kayıp, T = 4
    z.grad = None
    L, ce, kl = damitma_kaybi(z, v, y, 4.0, 0.1)
    L.backward()
    print(f"T=4, alfa=0.1: CE={ce.item():.5f}  KL={kl.item():.5f}  "
          f"L = 0.1*CE + 0.9*16*KL = {L.item():.5f}")
    print(f"     dL/dz = {np.round(z.grad[0].numpy(), 5)}")
    # sıfırdan KL ile F.kl_div karşılaştırması (rastgele batch)
    g = torch.Generator().manual_seed(0)
    zs, zt = torch.randn(64, 10, generator=g) * 3, torch.randn(64, 10, generator=g) * 3
    for T in (1.0, 4.0):
        p, q = sicak_softmax(zt, T), sicak_softmax(zs, T)
        kl_el = (p * (p.log() - q.log())).sum(dim=1).mean()
        kl_pt = F.kl_div(F.log_softmax(zs / T, 1), F.softmax(zt / T, 1), reduction="batchmean")
        print(f"sıfırdan KL - F.kl_div (batchmean), T={T:.0f}: fark {abs(kl_el - kl_pt).item():.2e} "
              f"(eşik 1e-5: {'GEÇTİ' if abs(kl_el - kl_pt) < 1e-5 else 'KALDI'})")
    kl_mean = F.kl_div(F.log_softmax(zs, 1), F.softmax(zt, 1), reduction="mean")
    kl_bm = F.kl_div(F.log_softmax(zs, 1), F.softmax(zt, 1), reduction="batchmean")
    print(f"reduction='mean' / 'batchmean' = {kl_mean.item() / kl_bm.item():.4f} (= 1/C = 0.1)")


# ---------------------------------------------------------------- 2. T^2 ve logit eşleştirme
def bolum2():
    print("\n=== 2. Gradyan büyüklüğü ve T^2; yüksek T'de logit eşleştirme ===")
    g = torch.Generator().manual_seed(1)
    C, B = 10, 1000
    zt = torch.randn(B, C, generator=g) * 2
    zs0 = torch.randn(B, C, generator=g) * 2
    y = torch.randint(0, C, (B,), generator=g)
    zs = zs0.clone().requires_grad_(True)
    F.cross_entropy(zs, y, reduction="sum").backward()
    ce_norm = zs.grad.norm(dim=1).mean().item()
    print(f"sert CE gradyanı |q - y| ortalama normu: {ce_norm:.4f}")
    print(f"{'T':>4s} {'|dKL/dz|':>11s} {'T^2*|dKL/dz|':>13s} {'logit eşl. göreli hata':>23s}")
    sonuc = []
    for T in (1, 2, 4, 8, 16, 32, 64):
        zs = zs0.clone().requires_grad_(True)
        kl = F.kl_div(F.log_softmax(zs / T, 1), F.softmax(zt / T, 1), reduction="sum")
        kl.backward()
        gr = zs.grad
        n = gr.norm(dim=1).mean().item()
        zc = zs0 - zs0.mean(1, keepdim=True)
        vc = zt - zt.mean(1, keepdim=True)
        yak = (zc - vc) / (C * T * T)                         # Hinton (4), N yerine C
        hata = ((gr - yak).norm() / gr.norm()).item()
        sonuc.append((T, n, n * T * T, hata))
        print(f"{T:4d} {n:11.6f} {n * T * T:13.5f} {hata:23.5f}")
    oran = sonuc[-1][2] / sonuc[-2][2]
    print(f"T^2*|grad| oranı T=64/T=32: {oran:.4f} (1'e yakın; eşik |1-oran| < 0.01: "
          f"{'GEÇTİ' if abs(1 - oran) < 0.01 else 'KALDI'})")
    # Göreli hata O(1/T): hata*T sabit kalmalı (T = 1 ... 64 arasında 1/T ile orantılı)
    r = sonuc[-1][3] * 64 / (sonuc[-2][3] * 32)
    print(f"logit eşleştirme göreli hatası: T=64'te {sonuc[-1][3]:.5f}; hata*T oranı T=64/T=32: "
          f"{r:.3f} (O(1/T) ise 1; eşik |1-oran| < 0.01: {'GEÇTİ' if abs(1 - r) < 0.01 else 'KALDI'})")
    print(f"hata*T: " + "  ".join(f"T={s[0]}: {s[3] * s[0]:.3f}" for s in sonuc[2:]))
    return [list(s) for s in sonuc], ce_norm


# ---------------------------------------------------------------- 3. EfficientNet negatif phi
def bolum3():
    print("\n=== 3. Bileşik ölçekleme ile öğrenci boyutu (alfa=1.2, beta=1.1, gamma=1.15) ===")
    a, b, c = 1.2, 1.1, 1.15
    print(f"alfa*beta^2*gamma^2 = {a * b * b * c * c:.4f}")
    for hedef in (1 / 2, 1 / 4, 1 / 8):
        phi = math.log(hedef) / math.log(a * b * b * c * c)
        d, w, r = a ** phi, b ** phi, c ** phi
        print(f"FLOP oranı {hedef:.3f}: phi={phi:+.3f}  d={d:.3f}  w={w:.3f}  r={r:.3f}  "
              f"r*224={r * 224:.0f}  d*w^2*r^2={d * w * w * r * r:.4f}")


# ---------------------------------------------------------------- 4. UIB
class UIB(nn.Module):
    """MobileNetV4 evrensel ters darboğaz: [isteğe bağlı başlangıç DW] -> 1x1 genişlet ->
    [isteğe bağlı orta DW] -> 1x1 izdüşüm. Adım: orta DW varsa onda, yoksa başlangıç DW'de."""

    def __init__(self, c_in, c_out, genis, k_bas=None, k_orta=None, adim=1):
        super().__init__()
        c_ara = c_in * genis
        kat = []
        if k_bas:
            s = adim if not k_orta else 1
            kat += [nn.Conv2d(c_in, c_in, k_bas, s, k_bas // 2, groups=c_in, bias=False),
                    nn.BatchNorm2d(c_in)]                     # başlangıç DW: aktivasyon yok
        kat += [nn.Conv2d(c_in, c_ara, 1, bias=False), nn.BatchNorm2d(c_ara), nn.ReLU(inplace=True)]
        if k_orta:
            kat += [nn.Conv2d(c_ara, c_ara, k_orta, adim, k_orta // 2, groups=c_ara, bias=False),
                    nn.BatchNorm2d(c_ara), nn.ReLU(inplace=True)]
        kat += [nn.Conv2d(c_ara, c_out, 1, bias=False), nn.BatchNorm2d(c_out)]
        self.govde = nn.Sequential(*kat)
        self.artik = adim == 1 and c_in == c_out

    def forward(self, x):
        y = self.govde(x)
        return x + y if self.artik else y


def flop_say(model, x):
    with FlopCounterMode(display=False) as fc:
        model(x)
    return fc.get_total_flops()


def param_say(model):
    return sum(p.numel() for p in model.parameters())


@torch.no_grad()
def gecikme(model, x, isinma=30, tekrar=200):
    """Her çağrının süresi (ms), çağrı sonunda synchronize. Ders 0005 yardımcısı."""
    def fn():
        model(x)
        torch.cuda.synchronize()
    return ders0005.ozet(ders0005.olc(fn, isinma, tekrar))


def bolum4():
    print("\n=== 4. UIB dört biçim: C=96, 28x28, genişleme 4, k=3 (FP32, batch 1) ===")
    x = torch.randn(1, 96, 28, 28, device=CIHAZ)
    print(f"{'biçim':<16s} {'parametre':>10s} {'MFLOP':>9s} {'p50 ms':>8s}")
    for ad, kb, ko in [("ExtraDW", 3, 3), ("IB", None, 3), ("ConvNext-benzeri", 3, None), ("FFN", None, None)]:
        m = UIB(96, 96, 4, kb, ko).to(CIHAZ).eval()
        o = gecikme(m, x)
        print(f"{ad:<16s} {param_say(m):10,d} {flop_say(m, x) / 1e6:9.2f} {o['p50']:8.3f}")


# ---------------------------------------------------------------- modeller
def cifar_resnet(ad):
    """torchvision ResNet iskeleti, CIFAR gövdesi: 3x3 adım 1 evrişim, maxpool yok, 10 sınıf."""
    m = getattr(torchvision.models, ad)(weights=None, num_classes=10)
    m.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
    m.maxpool = nn.Identity()
    return m


def ileri_ozellikli(m, x):
    """layer3 çıktısı (ara öznitelik) ve logit."""
    x = m.relu(m.bn1(m.conv1(x)))
    x = m.layer3(m.layer2(m.layer1(m.maxpool(x))))
    f3 = x
    x = m.avgpool(m.layer4(x)).flatten(1)
    return f3, m.fc(x)


def bolum5():
    print("\n=== 5. Öğretmen ve öğrenci: parametre, FLOP, gecikme (FP32, 32x32) ===")
    torch.backends.cudnn.benchmark = True
    satir = []
    for ad in ("resnet50", "resnet18"):
        m = cifar_resnet(ad).to(CIHAZ).eval().to(memory_format=torch.channels_last)
        x1 = torch.randn(1, 3, 32, 32, device=CIHAZ).to(memory_format=torch.channels_last)
        xb = torch.randn(256, 3, 32, 32, device=CIHAZ).to(memory_format=torch.channels_last)
        fl = flop_say(m, x1)
        o1, ob = gecikme(m, x1), gecikme(m, xb, 10, 50)
        katman = sum(1 for k in m.modules() if isinstance(k, nn.Conv2d))
        satir.append((ad, param_say(m), fl, katman, o1["p50"], ob["p50"]))
        print(f"{ad}: parametre {param_say(m):,d}  GFLOP/görüntü {fl / 1e9:.3f}  evrişim {katman}  "
              f"batch1 p50 {o1['p50']:.3f} ms (p95 {o1['p95']:.3f})  batch256 p50 {ob['p50']:.3f} ms "
              f"-> {256 / ob['p50'] * 1e3:,.0f} görüntü/s")
    t, s = satir
    print(f"oranlar (öğretmen/öğrenci): parametre {t[1] / s[1]:.2f}  FLOP {t[2] / s[2]:.2f}  "
          f"batch1 gecikme {t[4] / s[4]:.2f}  batch256 gecikme {t[5] / s[5]:.2f}")
    return satir


# ---------------------------------------------------------------- veri
def cifar_yukle():
    def oku(ad):
        with open(CIFAR / ad, "rb") as f:
            d = pickle.load(f, encoding="bytes")
        return np.asarray(d[b"data"], np.uint8).reshape(-1, 3, 32, 32), np.asarray(d[b"labels"])
    xs, ys = zip(*[oku(f"data_batch_{i}") for i in range(1, 6)])
    xtr, ytr = np.concatenate(xs), np.concatenate(ys)
    xte, yte = oku("test_batch")
    t = lambda a: torch.from_numpy(a).to(CIHAZ)
    return t(xtr), t(ytr).long(), t(xte), t(yte).long()


def normalle(x_u8):
    x = x_u8.float() / 255.0
    return ((x - ORT.to(x.device)) / SS.to(x.device)).contiguous(memory_format=torch.channels_last)


def artir(x_u8, g):
    """GPU'da veri artırma: 4 piksel sıfır dolgu + rastgele 32x32 kırpma + yatay çevirme."""
    B = x_u8.shape[0]
    p = F.pad(x_u8, (4, 4, 4, 4))
    di = torch.randint(0, 9, (B,), device=x_u8.device, generator=g)
    dj = torch.randint(0, 9, (B,), device=x_u8.device, generator=g)
    ar = torch.arange(32, device=x_u8.device)
    sat = (di[:, None] + ar)[:, :, None]                      # B x 32 x 1
    sut = (dj[:, None] + ar)[:, None, :]                      # B x 1 x 32
    bi = torch.arange(B, device=x_u8.device)[:, None, None]
    k = p.permute(0, 2, 3, 1)[bi, sat, sut]                   # B x 32 x 32 x 3
    k = k.permute(0, 3, 1, 2)
    cev = torch.rand(B, device=x_u8.device, generator=g) < 0.5
    k = torch.where(cev[:, None, None, None], k.flip(3), k)
    return normalle(k)


@torch.no_grad()
def dogruluk(m, xte, yte, bs=1000):
    m.eval()
    dogru = 0
    for i in range(0, len(xte), bs):
        with torch.autocast("cuda", torch.bfloat16):
            z = m(normalle(xte[i:i + bs]))
        dogru += (z.argmax(1) == yte[i:i + bs]).sum().item()
    return dogru / len(xte)


@torch.no_grad()
def logit_topla(m, xte, bs=1000):
    m.eval()
    out = []
    for i in range(0, len(xte), bs):
        with torch.autocast("cuda", torch.bfloat16):
            out.append(m(normalle(xte[i:i + bs])).float())
    return torch.cat(out)


def egit(ogrenci, xtr, ytr, xte, yte, epoch, tohum, ogretmen=None, T=4.0, alfa=0.1,
         beta=0.0, izdusum=None, bs=256, lr=0.1, etiket=""):
    """SGD (Nesterov, momentum 0,9, wd 5e-4) + OneCycle. ogretmen verilirse damıtma kaybı;
    beta > 0 ise layer3 öznitelik damıtma (izdüşüm 1x1 evrişim + BN)."""
    g = torch.Generator(device=CIHAZ).manual_seed(tohum)
    params = list(ogrenci.parameters()) + (list(izdusum.parameters()) if izdusum else [])
    opt = torch.optim.SGD(params, lr=lr, momentum=0.9, nesterov=True, weight_decay=5e-4)
    adim_say = epoch * (len(xtr) // bs)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=adim_say, pct_start=0.15)
    t0 = time.perf_counter()
    for ep in range(epoch):
        ogrenci.train()
        if izdusum:
            izdusum.train()
        sira = torch.randperm(len(xtr), device=CIHAZ, generator=g)
        for i in range(len(xtr) // bs):
            idx = sira[i * bs:(i + 1) * bs]
            x, y = artir(xtr[idx], g), ytr[idx]
            with torch.autocast("cuda", torch.bfloat16):
                if ogretmen is None:
                    z_s = ogrenci(x)
                    kayip = F.cross_entropy(z_s.float(), y)
                else:
                    with torch.no_grad():
                        f_t, z_t = ileri_ozellikli(ogretmen, x) if beta > 0 else (None, ogretmen(x))
                    if beta > 0:
                        f_s, z_s = ileri_ozellikli(ogrenci, x)
                    else:
                        z_s = ogrenci(x)
                    kayip, _, _ = damitma_kaybi(z_s.float(), z_t.float(), y, T, alfa)
                    if beta > 0:
                        kayip = kayip + beta * F.mse_loss(izdusum(f_s).float(), f_t.float())
            opt.zero_grad(set_to_none=True)
            kayip.backward()
            opt.step()
            sch.step()
    sure = time.perf_counter() - t0
    acc = dogruluk(ogrenci, xte, yte)
    print(f"{etiket:<34s} test doğruluğu {acc * 100:6.2f}%   süre {sure:6.1f} s", flush=True)
    return acc, sure


def ogretmen_yukle():
    m = cifar_resnet("resnet50").to(CIHAZ).to(memory_format=torch.channels_last)
    m.load_state_dict(torch.load(OGRETMEN_YOL, map_location=CIHAZ))
    return m.eval()


def sonuc_oku():
    if SONUC_YOL.exists():
        return json.loads(SONUC_YOL.read_text(encoding="utf-8"))
    return {}


def sonuc_yaz(d):
    SONUC_YOL.write_text(json.dumps(d, indent=1, ensure_ascii=False), encoding="utf-8")


# ---------------------------------------------------------------- 6. öğretmen
EP_OGRETMEN = 30
EP_OGRENCI = 15


def bolum6(veri):
    print(f"=== 6. Öğretmen: ResNet-50 (CIFAR gövdesi), {EP_OGRETMEN} epoch, sıfırdan ===")
    torch.manual_seed(0)
    m = cifar_resnet("resnet50").to(CIHAZ).to(memory_format=torch.channels_last)
    acc, sure = egit(m, *veri, EP_OGRETMEN, tohum=0, etiket="öğretmen ResNet-50")
    torch.save(m.state_dict(), OGRETMEN_YOL)
    d = sonuc_oku()
    d["ogretmen"] = {"acc": acc, "sure": sure}
    sonuc_yaz(d)


def ogrenci_yeni(tohum):
    torch.manual_seed(tohum)
    return cifar_resnet("resnet18").to(CIHAZ).to(memory_format=torch.channels_last)


def bolum7(veri):
    print(f"=== 7. Öğrenci ResNet-18, {EP_OGRENCI} epoch: taban ve T taraması (alfa = 0.1) ===")
    og = ogretmen_yukle()
    print(f"öğretmen test doğruluğu (yüklenen): {dogruluk(og, veri[2], veri[3]) * 100:.2f}%")
    d = sonuc_oku()
    d["taban"] = [egit(ogrenci_yeni(t), *veri, EP_OGRENCI, tohum=t, etiket=f"taban (yalnız CE), tohum {t}")[0]
                  for t in (0, 1)]
    d["T"] = {}
    for T in (1.0, 2.0, 4.0, 8.0):
        d["T"][str(T)] = egit(ogrenci_yeni(0), *veri, EP_OGRENCI, tohum=0, ogretmen=og, T=T, alfa=0.1,
                              etiket=f"damıtma T={T:.0f}, alfa=0.1")[0]
    sonuc_yaz(d)


def bolum8a(veri):
    print("=== 8a. alfa taraması (T = 4) ve ikinci tohum ===")
    og = ogretmen_yukle()
    d = sonuc_oku()
    d["alfa"] = {}
    for a in (0.0, 0.5, 0.9):
        d["alfa"][str(a)] = egit(ogrenci_yeni(0), *veri, EP_OGRENCI, tohum=0, ogretmen=og, T=4.0, alfa=a,
                                 etiket=f"damıtma T=4, alfa={a}")[0]
    d["T4_tohum1"] = egit(ogrenci_yeni(1), *veri, EP_OGRENCI, tohum=1, ogretmen=og, T=4.0, alfa=0.1,
                          etiket="damıtma T=4, alfa=0.1, tohum 1")[0]
    sonuc_yaz(d)


def bolum8b(veri):
    print("=== 8b. öznitelik damıtma ve az veri ===")
    og = ogretmen_yukle()
    d = sonuc_oku()
    # öznitelik damıtma: öğrenci layer3 (256 kanal, 8x8) -> 1x1 evrişim -> öğretmen layer3 (1024 kanal)
    torch.manual_seed(0)
    izd = nn.Sequential(nn.Conv2d(256, 1024, 1, bias=False), nn.BatchNorm2d(1024)).to(CIHAZ)
    izd = izd.to(memory_format=torch.channels_last)
    d["oznitelik"] = egit(ogrenci_yeni(0), *veri, EP_OGRENCI, tohum=0, ogretmen=og, T=4.0, alfa=0.1,
                          beta=1.0, izdusum=izd, etiket="logit + öznitelik (beta=1), T=4")[0]
    # az veri: sınıf başına 500 görüntü (%10), öğretmen tam veride eğitilmiş
    xtr, ytr, xte, yte = veri
    idx = torch.cat([torch.nonzero(ytr == c)[:500, 0] for c in range(10)])
    kucuk = (xtr[idx], ytr[idx], xte, yte)
    ep_az = EP_OGRENCI * 10                                   # aynı adım sayısı
    d["az_taban"] = egit(ogrenci_yeni(0), *kucuk, ep_az, tohum=0, etiket="az veri (%10), yalnız CE")[0]
    d["az_kd"] = egit(ogrenci_yeni(0), *kucuk, ep_az, tohum=0, ogretmen=og, T=4.0, alfa=0.1,
                      etiket="az veri (%10), damıtma T=4")[0]
    sonuc_yaz(d)


# ---------------------------------------------------------------- 9. şekiller
def bolum9():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = sonuc_oku()
    print("=== 9. Özet tablo ===")
    print(f"öğretmen ResNet-50: {d['ogretmen']['acc'] * 100:.2f}%")
    tb = d["taban"]
    print(f"taban ResNet-18 (tohum 0, 1): {tb[0] * 100:.2f}%, {tb[1] * 100:.2f}%  ortalama {np.mean(tb) * 100:.2f}%")
    for T, a in d["T"].items():
        print(f"damıtma T={float(T):.0f}, alfa=0.1: {a * 100:.2f}%  (taban ortalamasına göre {100 * (a - np.mean(tb)):+.2f})")
    for al, a in d["alfa"].items():
        print(f"damıtma T=4, alfa={al}: {a * 100:.2f}%")
    print(f"damıtma T=4, alfa=0.1, tohum 1: {d['T4_tohum1'] * 100:.2f}%")
    print(f"logit + öznitelik: {d['oznitelik'] * 100:.2f}%")
    print(f"az veri: yalnız CE {d['az_taban'] * 100:.2f}%  damıtma {d['az_kd'] * 100:.2f}%  "
          f"fark {100 * (d['az_kd'] - d['az_taban']):+.2f}")

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    Ts = [float(t) for t in d["T"]]
    ax[0].plot(Ts, [d["T"][k] * 100 for k in d["T"]], "o-", label="damıtma, alfa = 0,1")
    ax[0].axhline(np.mean(tb) * 100, color="gray", ls="--", label="taban (2 tohum ort.)")
    ax[0].axhline(d["ogretmen"]["acc"] * 100, color="k", ls=":", label="öğretmen ResNet-50")
    ax[0].set_xscale("log", base=2)
    ax[0].set_xticks(Ts, [f"{t:g}" for t in Ts])
    ax[0].set_xlabel("sıcaklık T")
    ax[0].set_ylabel("test doğruluğu (%)")
    ax[0].set_title("ResNet-18 öğrenci, CIFAR-10, 15 epoch")
    ax[0].legend(fontsize=8)
    als = [float(a) for a in d["alfa"]] + [0.1]
    acs = [d["alfa"][k] * 100 for k in d["alfa"]] + [d["T"]["4.0"] * 100]
    o = np.argsort(als)
    ax[1].plot(np.array(als)[o], np.array(acs)[o], "s-", color="C1", label="damıtma, T = 4")
    ax[1].axhline(np.mean(tb) * 100, color="gray", ls="--", label="taban (alfa = 1)")
    ax[1].set_xlabel("alfa (sert etiket ağırlığı)")
    ax[1].set_ylabel("test doğruluğu (%)")
    ax[1].set_title("alfa taraması")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(CIKTI / "0011_tarama.png", dpi=120)
    plt.close(fig)

    # sıcaklık: öğretmenin bir test görüntüsü için yumuşak hedefleri + T^2 gradyan eğrisi
    og = ogretmen_yukle()
    _, _, xte, yte = cifar_yukle()
    z = logit_topla(og, xte[:200])
    i = int(torch.nonzero(z.argmax(1) == yte[:200])[0, 0])   # doğru sınıflanan ilk görüntü
    adlar = ["uçak", "otomobil", "kuş", "kedi", "geyik", "köpek", "kurbağa", "at", "gemi", "kamyon"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for k, T in enumerate((1, 4, 16)):
        p = F.softmax(z[i] / T, 0).cpu().numpy()
        ax[0].bar(np.arange(10) + (k - 1) * 0.27, p, 0.27, label=f"T = {T}")
        print(f"görüntü {i} (gerçek: {adlar[yte[i]]}), T={T}: " +
              " ".join(f"{adlar[c]}={p[c]:.4f}" for c in np.argsort(-p)[:4]))
    ax[0].set_xticks(range(10), adlar, rotation=45, fontsize=8)
    ax[0].set_yscale("log")
    ax[0].set_ylabel("olasılık (log)")
    ax[0].set_title(f"öğretmenin yumuşak hedefi, test görüntüsü {i}")
    ax[0].legend(fontsize=8)
    s2 = d["bolum2"]
    Tg = [r[0] for r in s2]
    ax[1].loglog(Tg, [r[1] for r in s2], "o-", label="|dKL/dz|")
    ax[1].loglog(Tg, [r[2] for r in s2], "s-", label="T² · |dKL/dz|")
    ax[1].axhline(d["ce_norm"], color="gray", ls="--", label="sert CE gradyanı")
    ax[1].set_xlabel("sıcaklık T")
    ax[1].set_ylabel("ortalama gradyan normu")
    ax[1].set_title("T² çarpanı gradyanı sabitler")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(CIKTI / "0011_sicaklik.png", dpi=120)
    plt.close(fig)
    print("şekiller: 0011_tarama.png, 0011_sicaklik.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--asama", required=True, nargs="+",
                    choices=["denetim", "ogretmen", "tarama", "ek1", "ek2", "ciz"])
    arg = ap.parse_args()
    torch.backends.cudnn.benchmark = True
    CIKTI.mkdir(exist_ok=True)
    DENETIM.mkdir(exist_ok=True)
    print(f"torch {torch.__version__}, torchvision {torchvision.__version__}, "
          f"GPU {torch.cuda.get_device_name(0)}")
    veri = None
    for asama in arg.asama:
        if asama == "denetim":
            bolum1()
            s2, ce_norm = bolum2()
            bolum3()
            bolum4()
            bolum5()
            d = sonuc_oku()
            d["bolum2"], d["ce_norm"] = s2, ce_norm
            sonuc_yaz(d)
        elif asama == "ciz":
            bolum9()
        else:
            veri = veri or cifar_yukle()
            {"ogretmen": bolum6, "tarama": bolum7, "ek1": bolum8a, "ek2": bolum8b}[asama](veri)
        print(flush=True)
    print(f"tepe GPU belleği: {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB")


if __name__ == "__main__":
    main()
