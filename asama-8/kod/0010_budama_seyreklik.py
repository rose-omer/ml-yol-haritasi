"""Ders 0010 — Budama ve seyreklik.

Bölümler (--bolum ile tek tek çalışır; varsayılan: hepsi):
  1. Elle örnekler: büyüklük budaması, 2:4, filtre L1 ve BN gamma, kademeli çizelge,
     Deep Compression (k-means, merkez gradyanı, sıkıştırma oranı, Huffman, göreli indis)
  2. Veri ve temel model: CIFAR-10, ImageNet ağırlıklı ResNet-18, kısa ince ayar
  3. torch.nn.utils.prune: büyüklük budaması, küresel budama, katman başına seyreklik
  4. Eğit-buda-yeniden eğit: tek atış + ince ayar, kademeli çizelge, yeniden sarma
  5. Kanal budaması (sıfırdan): bağımlılık grupları, eşdeğerlik, duyarlılık taraması,
     ince ayar; doğruluk, parametre, FLOP ve gecikme tablosu
  6. 2:4 yarı yapısal seyreklik: maske, doğruluk, TensorRT ile yoğun ve seyrek motor
  7. Seyrek çarpımın gerçek hızı: maskeli yoğun, CSR, 2:4
  8. Deep Compression: budanmış modelde k-means paylaşımı, merkez ince ayarı, Huffman

Çalıştırma (GPU kuralı):
  python araclar/gpu_calistir.py asama-8/.venv-gpu/Scripts/python.exe asama-8/kod/0010_budama_seyreklik.py
"""
import argparse
import copy
import heapq
import math
import os
import time
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.utils.prune as prune
import torchvision

KOK = Path(__file__).resolve().parent
CIKTI = KOK / "cikti"
VERI = KOK.parents[1] / "asama-5" / "veri" / "cifar-10-batches-py"
CIHAZ = "cuda"
COZ = 64              # eğitim ve doğruluk ölçümü çözünürlüğü (32 -> 64 büyütme)
B_EGITIM = 256
E_TEMEL = 5           # temel ince ayar epoch sayısı
LR_MERKEZ = 2e-3      # merkez ince ayarı: küme ortalaması gradyanı için lr
LR_TEMEL = 0.05       # temel tepe öğrenme oranı


# ================================================================ 1. elle örnekler
def huffman_uzunluk(sayim):
    """Huffman kod uzunlukları. sayim: {simge: adet}. Dönüş: {simge: bit}."""
    if len(sayim) == 1:
        return {s: 1 for s in sayim}
    yigin = [(n, i, [s]) for i, (s, n) in enumerate(sorted(sayim.items()))]
    heapq.heapify(yigin)
    uzunluk = {s: 0 for s in sayim}
    sira = len(yigin)
    while len(yigin) > 1:
        n1, _, s1 = heapq.heappop(yigin)      # en az iki ağırlığı birleştir
        n2, _, s2 = heapq.heappop(yigin)
        for s in s1 + s2:
            uzunluk[s] += 1                     # birleşen her yaprak bir düzey derinleşir
        heapq.heappush(yigin, (n1 + n2, sira, s1 + s2))
        sira += 1
    return uzunluk


def entropi(sayim):
    n = sum(sayim.values())
    return -sum(c / n * math.log2(c / n) for c in sayim.values())


def goreli_indis(konumlar, bit):
    """Deep Compression göreli indis: fark > 2^bit ise dolgu sıfırı ekle."""
    ust = 2 ** bit
    akis, onceki = [], -1
    for p in konumlar:
        d = p - onceki
        while d > ust:                 # sığmıyor: ust kadar ilerle, dolgu sıfırı yaz
            akis.append((ust, "dolgu"))
            d -= ust
        akis.append((d, "deger"))
        onceki = p
    return akis


def kmeans_1b(w, k, iterasyon=30):
    """1 boyutlu k-means, doğrusal ilklendirme (Deep Compression §3.2)."""
    c = torch.linspace(w.min().item(), w.max().item(), k, device=w.device, dtype=w.dtype)
    for _ in range(iterasyon):
        idx = (w[:, None] - c[None, :]).abs().argmin(1)
        top = torch.zeros(k, device=w.device, dtype=w.dtype).index_add_(0, idx, w)
        say = torch.zeros(k, device=w.device, dtype=w.dtype).index_add_(0, idx, torch.ones_like(w))
        c = torch.where(say > 0, top / say.clamp(min=1), c)     # boş küme merkezini koru
    idx = (w[:, None] - c[None, :]).abs().argmin(1)
    return c, idx


def iki_dort_maske(w):
    """Son eksende ardışık 4'lük gruplarda en büyük 2 mutlak değeri tut."""
    g = w.reshape(-1, 4)
    sil = g.abs().argsort(dim=1)[:, :2]                       # en küçük iki
    m = torch.ones_like(g, dtype=torch.bool)
    m.scatter_(1, sil, False)
    return m.reshape(w.shape)


def kubik(t, t0, n, dt, s_i, s_f):
    """Kademeli seyreklik: s_t = s_f + (s_i - s_f)(1 - (t - t0)/(n dt))^3."""
    tau = min(max((t - t0) / (n * dt), 0.0), 1.0)
    return s_f + (s_i - s_f) * (1 - tau) ** 3


def bolum1():
    print("=" * 70, "\n1. ELLE ÖRNEKLER\n" + "=" * 70)
    # Örnek 1: küresel %50 büyüklük budaması ve 2:4
    W = torch.tensor([[0.8, -0.7, 0.6, -0.5], [0.3, -0.02, 0.1, -0.04]])
    esik = W.abs().flatten().kthvalue(4).values                 # 8 ağırlığın 4.'sü
    m_y = W.abs() > esik
    m_24 = iki_dort_maske(W)
    top = (W ** 2).sum().item()
    print(f"Ö1 eşik={esik.item():.2f}  yapısız maske={m_y.int().tolist()}")
    print(f"   2:4 maske={m_24.int().tolist()}")
    print(f"   korunan enerji: toplam={top:.4f} yapısız={(W[m_y] ** 2).sum().item():.4f} "
          f"({(W[m_y] ** 2).sum().item() / top:.4f})  2:4={(W[m_24] ** 2).sum().item():.4f} "
          f"({(W[m_24] ** 2).sum().item() / top:.4f})")
    # Beklenen çıktı hatası: E||(W - W⊙M)x||^2 = ||W⊙(1-M)||_F^2 (x ~ N(0, I))
    g = torch.Generator().manual_seed(0)
    x = torch.randn(4, 200_000, generator=g)
    for ad, m in (("yapısız", m_y), ("2:4", m_24)):
        e = ((W * (~m)) @ x).pow(2).sum(0).mean().item()
        print(f"   {ad}: ölçülen E||e||^2={e:.4f}  formül ||W(1-M)||_F^2={(W[~m] ** 2).sum().item():.4f}")

    # Örnek 2: filtre L1 normu ve BN gamma
    F_ = torch.tensor([[[0.5, -0.2], [0.1, 0.3]], [[0.05, 0.1], [-0.05, 0.0]], [[-0.4, 0.6], [0.2, -0.1]]])
    l1 = F_.abs().sum((1, 2))
    gamma = torch.tensor([0.9, 0.6, 0.02])
    print(f"Ö2 filtre L1={[round(x, 4) for x in l1.tolist()]}  en küçük: filtre {int(l1.argmin())}"
          f"  |gamma|={[round(x, 4) for x in gamma.tolist()]}  en küçük: kanal {int(gamma.abs().argmin())}")

    # Örnek 3: BN beta sızıntısı. Filtre sıfır, BN: gamma=0.6, beta=0.4, mu=0.1, var=0.25
    g_, b_, mu, var, eps = 0.6, 0.4, 0.1, 0.25, 0.0
    c = g_ * (0 - mu) / math.sqrt(var + eps) + b_
    print(f"Ö3 sıfır filtrenin BN çıktısı = {c:.2f}, ReLU sonrası = {max(c, 0):.2f}")

    # Örnek 4: ResNet-18 layer1 bloğunda iç kanalların yarısını budamak
    C, k = 64, 32
    kazanc = k * C * 9 + 2 * k + C * k * 9
    print(f"Ö4 silinen parametre: conv1 {k * C * 9} + bn1 {2 * k} + conv2 {C * k * 9} = {kazanc}")
    H = 56
    flop = lambda ci, co: 2 * H * H * ci * co * 9
    print(f"   FLOP conv1+conv2 (224 girdi, 56x56): önce {2 * flop(C, C) / 1e6:.1f} M, sonra {2 * flop(C, C - k) / 1e6:.1f} M")

    # Örnek 5: kademeli çizelge, s_i = 0, s_f = 0.9, n = 4
    s = [kubik(t, 0, 4, 1, 0.0, 0.9) for t in range(5)]
    oran = [(s[i] - s[i - 1]) / (1 - s[i - 1]) for i in range(1, 5)]
    p_sabit = 1 - 0.1 ** 0.25
    print("Ö5 s_t =", [round(v, 4) for v in s], " kalanın budanan kesri =", [round(v, 4) for v in oran],
          f" sabit oran p = {p_sabit:.4f}")

    # Örnek 6: Deep Compression Şekil 3 (4x4 ağırlık, k = 4)
    W4 = torch.tensor([[2.09, -0.98, 1.48, 0.09], [0.05, -0.14, -1.08, 2.12],
                       [-0.91, 1.92, 0.0, -1.03], [1.87, 0.0, 1.53, 1.49]], dtype=torch.float64)
    G4 = torch.tensor([[-0.03, -0.01, 0.03, 0.02], [-0.01, 0.01, -0.02, 0.12],
                       [-0.01, 0.02, 0.04, 0.01], [-0.07, -0.02, 0.01, -0.02]], dtype=torch.float64)
    c4, i4 = kmeans_1b(W4.flatten(), 4)
    print("Ö6 merkezler:", [round(v, 4) for v in c4.tolist()], " indis:", i4.view(4, 4).tolist())
    # merkez gradyanı (denklem 3): elle grupla-topla ve autograd
    g_el = torch.zeros(4, dtype=torch.float64).index_add_(0, i4, G4.flatten())
    cc = c4.clone().requires_grad_(True)
    (cc[i4] * G4.flatten()).sum().backward()        # dL/dW = G olacak biçimde doğrusal kayıp
    print("   merkez gradyanı elle:", [round(v, 4) for v in g_el.tolist()],
          " autograd:", [round(v, 4) for v in cc.grad.tolist()],
          " lr=1 sonrası:", [round(v, 4) for v in (c4 - g_el).tolist()])
    n, b, k = 16, 32, 4
    print(f"   sıkıştırma oranı r = nb/(n log2 k + kb) = {n * b}/({n * int(math.log2(k))}+{k * b}) = {n * b / (n * math.log2(k) + k * b):.2f}")

    # Örnek 7: Huffman
    sayim = {"A": 8, "B": 4, "C": 2, "D": 2}
    L = huffman_uzunluk(sayim)
    bit = sum(sayim[s] * L[s] for s in sayim)
    print(f"Ö7 Huffman uzunlukları={L}  toplam bit={bit} (sabit 2 bit: 32)  ortalama={bit / 16:.3f}  entropi={entropi(sayim):.3f}")
    sayim4 = Counter(i4.tolist())
    L4 = huffman_uzunluk(sayim4)
    print(f"   Şekil 3 indisleri: sayım={dict(sorted(sayim4.items()))} uzunluk={dict(sorted(L4.items()))} "
          f"toplam={sum(sayim4[s] * L4[s] for s in sayim4)} bit")

    # Örnek 8: göreli indis (3 bit, en büyük fark 8)
    print("Ö8 konumlar [1, 4, 15], 3 bit:", goreli_indis([1, 4, 15], 3))
    a, nsat = 3, 1
    print(f"   CSR sayı adedi 2a+n+1 = {2 * a + nsat + 1}")

    # Örnek 9: 2:4 depolama
    for ad, bv in (("FP16", 16), ("INT8", 8)):
        yogun, seyrek = 4 * bv, 2 * bv + 2 * 2
        print(f"Ö9 {ad}: 4 değer yoğun {yogun} bit, 2:4 {seyrek} bit, tasarruf {1 - seyrek / yogun:.4f}, üstveri payı {2 / bv:.3f}")
    f_, s_ = 0.8, 2.0
    print(f"   Amdahl: f={f_}, s={s_} -> toplam hızlanma {1 / ((1 - f_) + f_ / s_):.3f}")


# ================================================================ veri ve eğitim
ORT = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
SS = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def cifar_yukle():
    import pickle

    def oku(ad):
        with open(VERI / ad, "rb") as f:
            d = pickle.load(f, encoding="bytes")
        x = torch.from_numpy(np.asarray(d[b"data"], dtype=np.uint8).reshape(-1, 3, 32, 32))
        return x, torch.tensor(d[b"labels"], dtype=torch.long)

    xs, ys = zip(*[oku(f"data_batch_{i}") for i in range(1, 6)])
    x, y = torch.cat(xs), torch.cat(ys)
    xt, yt = oku("test_batch")
    # son 5000 eğitim görüntüsü doğrulama (seçim için); test yalnız rapor için
    v = dict(xe=x[:45000], ye=y[:45000], xv=x[45000:], yv=y[45000:], xt=xt, yt=yt)
    return {a: t.to(CIHAZ) for a, t in v.items()}


def hazirla(x_u8, egitim, gen=None):
    x = x_u8.float().div_(255)
    if egitim:
        n = x.shape[0]
        x = F.pad(x, (4, 4, 4, 4), mode="reflect")
        i = torch.randint(0, 9, (n,), device=x.device, generator=gen)
        j = torch.randint(0, 9, (n,), device=x.device, generator=gen)
        ar = torch.arange(32, device=x.device)
        sat = (i[:, None] + ar)[:, None, :, None]          # n×1×32×1
        sut = (j[:, None] + ar)[:, None, None, :]          # n×1×1×32
        x = x[torch.arange(n, device=x.device)[:, None, None, None],
              torch.arange(3, device=x.device)[None, :, None, None], sat, sut]
        cevir = torch.rand(n, device=x.device, generator=gen) < 0.5
        x = torch.where(cevir[:, None, None, None], x.flip(3), x)
    x = F.interpolate(x, size=COZ, mode="bilinear", align_corners=False)
    x = (x - ORT.to(x.device)) / SS.to(x.device)
    return x.contiguous(memory_format=torch.channels_last)


def temel_model(onegitimli=True):
    torch.manual_seed(0)
    m = torchvision.models.resnet18(weights="IMAGENET1K_V1" if onegitimli else None)
    m.fc = nn.Linear(512, 10)
    return m.to(CIHAZ).to(memory_format=torch.channels_last)


@torch.no_grad()
def dogruluk(model, v, kume="t"):
    model.eval()
    x, y = v["x" + kume], v["y" + kume]
    dogru = 0
    for i in range(0, len(x), 1000):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            dogru += (model(hazirla(x[i:i + 1000], False)).argmax(1) == y[i:i + 1000]).sum().item()
    return dogru / len(x)


def maske_uygula(model, maskeler):
    with torch.no_grad():
        for ad, p in model.named_parameters():
            if ad in maskeler:
                p.mul_(maskeler[ad])


def egit(model, v, epoch, lr_tepe, maskeler=None, isinma=0.15, baslangic_ep=0, toplam_ep=None,
         kanca=None, tohum=0, kayit=None):
    """SGD + Nesterov, ısınma + kosinüs. baslangic_ep/toplam_ep: çizelgenin ortasından başlamak için."""
    toplam_ep = toplam_ep or epoch
    xe, ye = v["xe"], v["ye"]
    N = xe.shape[0]
    adim_ep = N // B_EGITIM
    T = toplam_ep * adim_ep
    opt = torch.optim.SGD(model.parameters(), lr=lr_tepe, momentum=0.9, nesterov=True, weight_decay=5e-4)
    gen = torch.Generator(device=CIHAZ).manual_seed(tohum)
    T_is = int(isinma * T)

    def lr_t(t):
        if t < T_is:
            return lr_tepe * (t + 1) / T_is
        return 0.5 * lr_tepe * (1 + math.cos(math.pi * (t - T_is) / max(T - T_is, 1)))

    model.train()
    t0 = baslangic_ep * adim_ep
    for t in range(t0, t0 + epoch * adim_ep):
        if (t - t0) % adim_ep == 0:
            perm = torch.randperm(N, device=CIHAZ, generator=gen)
        k = (t - t0) % adim_ep
        idx = perm[k * B_EGITIM:(k + 1) * B_EGITIM]
        x, y = hazirla(xe[idx], True, gen), ye[idx]
        for g in opt.param_groups:
            g["lr"] = lr_t(t)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            kayip = F.cross_entropy(model(x), y)
        opt.zero_grad(set_to_none=True)
        kayip.backward()
        opt.step()
        if kanca is not None:
            maskeler = kanca(t - t0, epoch * adim_ep, model) or maskeler
        if maskeler is not None:
            maske_uygula(model, maskeler)
        if kayit is not None and (t + 1) % adim_ep == 0:
            kayit((t + 1) // adim_ep, model)
    model.eval()
    return model


def budanabilir(model):
    """Budanacak ağırlıklar: bütün conv ve fc ağırlıkları (Han ve diğ. gibi)."""
    return [(ad, p) for ad, p in model.named_parameters() if p.dim() in (2, 4)]


def kuresel_maske(model, s):
    """Küresel büyüklük budaması: bütün budanabilir ağırlıkların en küçük s kesrini sil."""
    ps = budanabilir(model)
    tum = torch.cat([p.detach().abs().flatten() for _, p in ps])
    k = int(round(s * tum.numel()))
    if k == 0:
        return {ad: torch.ones_like(p) for ad, p in ps}
    esik = tum.kthvalue(k).values
    return {ad: (p.detach().abs() > esik).to(p.dtype) for ad, p in ps}


def seyreklik(model):
    ps = budanabilir(model)
    sifir = sum((p == 0).sum().item() for _, p in ps)
    return sifir / sum(p.numel() for _, p in ps)


def kontrol_noktasi(ad):
    return CIKTI / f"0010_{ad}.pt"


def temel_al(v):
    yol = kontrol_noktasi("temel")
    m = temel_model()
    if yol.exists():
        m.load_state_dict(torch.load(yol, map_location=CIHAZ))
        return m
    raise SystemExit("Önce --bolum 2 çalıştır.")


# ================================================================ 2. temel model
def bolum2(v):
    print("=" * 70, "\n2. VERİ VE TEMEL MODEL\n" + "=" * 70)
    print(f"eğitim {tuple(v['xe'].shape)}, doğrulama {tuple(v['xv'].shape)}, test {tuple(v['xt'].shape)}; çözünürlük {COZ}")
    m = temel_model()
    torch.save(m.state_dict(), kontrol_noktasi("theta0"))              # θ0: ImageNet ağırlığı + yeni fc
    print(f"θ0 (ince ayarsız) test doğruluğu: {dogruluk(m, v):.4f}")

    def kayit(ep, model):
        if ep == 1:
            torch.save(model.state_dict(), kontrol_noktasi("theta_ep1"))  # yeniden sarma noktası
        print(f"  epoch {ep}: doğrulama {dogruluk(model, v, 'v'):.4f}")
        model.train()

    t = time.perf_counter()
    egit(m, v, E_TEMEL, LR_TEMEL, kayit=kayit)
    torch.cuda.synchronize()
    print(f"temel ince ayar {E_TEMEL} epoch: {time.perf_counter() - t:.1f} s")
    torch.save(m.state_dict(), kontrol_noktasi("temel"))
    print(f"temel model test doğruluğu: {dogruluk(m, v):.4f}  parametre: {sum(p.numel() for p in m.parameters())}")


# ================================================================ 3. torch.nn.utils.prune
def bolum3(v):
    print("=" * 70, "\n3. torch.nn.utils.prune\n" + "=" * 70)
    m = temel_al(v)
    try:                                   # prune, ağırlığı .view(-1) ile düzleştirir
        prune.l1_unstructured(copy.deepcopy(m).layer1[0].conv1, name="weight", amount=0.5)
    except RuntimeError as ex:
        print("channels_last ağırlıkta prune hatası:", str(ex)[:60])
    m = m.to(memory_format=torch.contiguous_format)
    a0 = dogruluk(m, v)
    print(f"temel test doğruluğu {a0:.4f}")
    # tek katman: l1_unstructured
    kat = copy.deepcopy(m).layer1[0].conv1
    prune.l1_unstructured(kat, name="weight", amount=0.5)
    print("parametreler:", [a for a, _ in kat.named_parameters()], " tamponlar:", [a for a, _ in kat.named_buffers()])
    print("ileri-öncesi kancalar:", [type(h).__name__ for h in kat._forward_pre_hooks.values()])
    esit = torch.equal(kat.weight, kat.weight_orig * kat.weight_mask)
    print(f"weight == weight_orig * weight_mask: {esit}; seyreklik {(kat.weight == 0).float().mean().item():.4f}")
    prune.remove(kat, "weight")
    print("remove sonrası parametreler:", [a for a, _ in kat.named_parameters()], " tamponlar:", [a for a, _ in kat.named_buffers()])

    # küresel budama: prune.global_unstructured ile kendi kuresel_maske karşılaştırması
    sonuc = []
    for s in (0.3, 0.5, 0.7, 0.8, 0.9, 0.95):
        mm = copy.deepcopy(m)
        bizim = kuresel_maske(mm, s)
        hedef = [(mod, "weight") for mod in mm.modules() if isinstance(mod, (nn.Conv2d, nn.Linear))]
        prune.global_unstructured(hedef, pruning_method=prune.L1Unstructured, amount=s)
        fark = sum((bizim[ad + ".weight"].bool() != mod.weight_mask.bool()).sum().item()
                   for ad, mod in mm.named_modules() if isinstance(mod, (nn.Conv2d, nn.Linear)))
        ayni = f"{fark == 0} (farklı eleman {fark})"
        a = dogruluk(mm, v)
        # katman başına yerel (her katman aynı oran) budama
        ml = copy.deepcopy(m)
        for mod in ml.modules():
            if isinstance(mod, (nn.Conv2d, nn.Linear)):
                prune.l1_unstructured(mod, "weight", amount=s)
        al = dogruluk(ml, v)
        sonuc.append((s, a, al))
        print(f"s={s:.2f}: küresel maske = kendi maskemiz: {ayni}; ince ayarsız doğruluk küresel {a:.4f}, katman başına {al:.4f}")
        if s == 0.9:
            katmanlar = [(ad, mod.weight_mask) for ad, mod in mm.named_modules() if isinstance(mod, (nn.Conv2d, nn.Linear))]
    print("küresel %90'da katman başına seyreklik (seçme):")
    for ad, mk in katmanlar:
        if ad in ("conv1", "layer1.0.conv1", "layer2.0.downsample.0", "layer3.0.conv1", "layer4.1.conv2", "fc"):
            print(f"   {ad:24s} {mk.numel():8d} ağırlık, seyreklik {1 - mk.mean().item():.4f}")
    # bellek ve hız: yoğun tensör aynı kalır
    mm = copy.deepcopy(m)
    for mod in mm.modules():
        if isinstance(mod, (nn.Conv2d, nn.Linear)):
            prune.l1_unstructured(mod, "weight", amount=0.9)
            prune.remove(mod, "weight")
    bayt = lambda mod: sum(t.numel() * t.element_size() for t in mod.state_dict().values())
    print(f"state_dict bayt: yoğun {bayt(m)}, %90 budanmış {bayt(mm)}; seyreklik {seyreklik(mm):.4f}")
    g_y = gecikme(m, 32, 224)
    g_s = gecikme(mm, 32, 224)
    print(f"gecikme B=32, 224, FP16: yoğun {g_y:.3f} ms, %90 sıfırlı {g_s:.3f} ms")
    return sonuc


# ================================================================ gecikme, FLOP
@torch.no_grad()
def gecikme(model, B, coz, tekrar=200, isinma=30):
    torch.backends.cudnn.benchmark = True
    mh = copy.deepcopy(model).half().eval().to(memory_format=torch.channels_last)
    x = torch.randn(B, 3, coz, coz, device=CIHAZ, dtype=torch.half).contiguous(memory_format=torch.channels_last)
    for _ in range(isinma):
        mh(x)
    torch.cuda.synchronize()
    sureler = []
    for _ in range(tekrar):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        mh(x)
        b.record()
        b.synchronize()
        sureler.append(a.elapsed_time(b))
    del mh
    return float(np.median(sureler))


def flop_say(model, coz=224):
    toplam = [0]

    def kanca(mod, girdi, cikti):
        if isinstance(mod, nn.Conv2d):
            toplam[0] += 2 * cikti.numel() * mod.in_channels // mod.groups * mod.kernel_size[0] * mod.kernel_size[1]
        elif isinstance(mod, nn.Linear):
            toplam[0] += 2 * cikti.numel() * mod.in_features

    h = [mod.register_forward_hook(kanca) for mod in model.modules() if isinstance(mod, (nn.Conv2d, nn.Linear))]
    with torch.no_grad():
        model.eval()(torch.zeros(1, 3, coz, coz, device=CIHAZ))
    for x in h:
        x.remove()
    return toplam[0]


def param_say(model):
    return sum(p.numel() for p in model.parameters())


# ================================================================ 4. eğit-buda-yeniden eğit
def bolum4(v):
    print("=" * 70, "\n4. EĞİT-BUDA-YENİDEN EĞİT, KADEMELİ, YENİDEN SARMA\n" + "=" * 70)
    m = temel_al(v)
    s = 0.9
    E = E_TEMEL - 1          # yeniden eğitim bütçesi: 4 epoch
    maske = kuresel_maske(m, s)
    sonuc = {}

    # (a) tek atış + ince ayar (Han ve diğ.): eğitilmiş ağırlıkları koru, küçük lr
    a = copy.deepcopy(m)
    maske_uygula(a, maske)
    sonuc["tek atış, ince ayarsız"] = dogruluk(a, v)
    egit(a, v, E, LR_TEMEL / 10, maskeler=maske, tohum=1)
    sonuc["tek atış + ince ayar (lr/10)"] = dogruluk(a, v)
    torch.save(a.state_dict(), kontrol_noktasi("yapisiz90"))

    # (b) kademeli kübik çizelge: aynı 4 epoch içinde 0 -> 0.9, maske her 50 adımda
    b = copy.deepcopy(m)
    adim_ep = 45000 // B_EGITIM
    T = E * adim_ep
    t_son = int(0.75 * T)                    # son çeyrek sabit maskeyle ince ayar
    durum = {"maske": None}

    def kanca(t, T_, model):
        if t % 50 == 0 and t <= t_son:
            st = kubik(t, 0, 1, t_son, 0.0, s)
            durum["maske"] = kuresel_maske(model, st)
        return durum["maske"]

    egit(b, v, E, LR_TEMEL / 10, kanca=kanca, tohum=1)
    sonuc["kademeli kübik (lr/10)"] = dogruluk(b, v)
    print(f"   kademeli sonunda seyreklik {seyreklik(b):.4f}")

    # (c) yeniden sarma: maske temel modelden, ağırlıklar epoch-1 noktasına, çizelge oradan devam
    c = temel_model()
    c.load_state_dict(torch.load(kontrol_noktasi("theta_ep1"), map_location=CIHAZ))
    maske_uygula(c, maske)
    egit(c, v, E, LR_TEMEL, maskeler=maske, baslangic_ep=1, toplam_ep=E_TEMEL, tohum=1)
    sonuc["yeniden sarma epoch 1 (özgün lr)"] = dogruluk(c, v)

    # (d) θ0'a sıfırlama (özgün lottery ticket): tam çizelge
    d = temel_model()
    d.load_state_dict(torch.load(kontrol_noktasi("theta0"), map_location=CIHAZ))
    maske_uygula(d, maske)
    egit(d, v, E_TEMEL, LR_TEMEL, maskeler=maske, tohum=1)
    sonuc["θ0'a sıfırlama (5 epoch)"] = dogruluk(d, v)

    # (e) denetim: aynı maske, rastgele ilklendirme
    e = temel_model(onegitimli=False)
    maske_uygula(e, maske)
    egit(e, v, E_TEMEL, LR_TEMEL, maskeler=maske, tohum=1)
    sonuc["rastgele ilklendirme (5 epoch)"] = dogruluk(e, v)

    # (f) aynı maskeyle eğitilmiş ağırlıklara ince ayar, ama özgün büyük lr
    f = copy.deepcopy(m)
    maske_uygula(f, maske)
    egit(f, v, E, LR_TEMEL, maskeler=maske, tohum=1)
    sonuc["tek atış + ince ayar (özgün lr)"] = dogruluk(f, v)

    print(f"temel (yoğun) test doğruluğu {dogruluk(m, v):.4f}; hedef seyreklik {s}")
    for ad, a_ in sonuc.items():
        print(f"   {ad:36s} {a_:.4f}")
    return sonuc


# ================================================================ 5. kanal budaması
def gruplar(m):
    """ResNet-18 (BasicBlock) bağımlılık grupları.
    Her grup: uretici = [(conv, bn)] (çıkış kanalı silinir), tuketici = [conv | linear] (giriş kanalı silinir)."""
    G = []
    asamalar = [m.layer1, m.layer2, m.layer3, m.layer4]
    for si, asama in enumerate(asamalar):
        for bi, blok in enumerate(asama):
            G.append(dict(ad=f"layer{si + 1}.{bi}.ic", tur="ic",
                          uretici=[(blok.conv1, blok.bn1)], tuketici=[blok.conv2]))
    for si, asama in enumerate(asamalar):
        if si == 0:
            uretici = [(m.conv1, m.bn1)]                     # gövde akışı = layer1 akışı (kısayol özdeş)
            tuketici = [asama[0].conv1]
        else:
            uretici = [(asama[0].downsample[0], asama[0].downsample[1])]
            tuketici = []
        uretici += [(b.conv2, b.bn2) for b in asama]
        tuketici += [asama[1].conv1]
        if si < 3:
            tuketici += [asamalar[si + 1][0].conv1, asamalar[si + 1][0].downsample[0]]
        else:
            tuketici += [m.fc]
        G.append(dict(ad=f"layer{si + 1}.akis", tur="akis", uretici=uretici, tuketici=tuketici))
    return G


def onem(grup, olcut):
    """Grup kanal önemi: üreticilerin toplamı."""
    s = 0
    for conv, bn in grup["uretici"]:
        if olcut == "l1":
            s = s + conv.weight.detach().abs().sum((1, 2, 3)).float()
        elif olcut == "gamma":
            s = s + bn.weight.detach().abs().float()
    return s


def tutulacak(grup, oran, olcut, gen=None):
    C = grup["uretici"][0][0].out_channels
    k = C - int(round(oran * C))                          # tutulan kanal sayısı
    if olcut == "rastgele":
        idx = torch.randperm(C, generator=gen)[:k]
    else:
        idx = onem(grup, olcut).argsort(descending=True)[:k].cpu()
    return idx.sort().values.to(CIHAZ)


def grup_kes(grup, tut):
    """Kanalları fiziksel olarak sil (yerinde)."""
    for conv, bn in grup["uretici"]:
        conv.weight = nn.Parameter(conv.weight.data[tut].clone())
        conv.out_channels = len(tut)
        bn.weight = nn.Parameter(bn.weight.data[tut].clone())
        bn.bias = nn.Parameter(bn.bias.data[tut].clone())
        bn.running_mean = bn.running_mean[tut].clone()
        bn.running_var = bn.running_var[tut].clone()
        bn.num_features = len(tut)
    for t in grup["tuketici"]:
        t.weight = nn.Parameter(t.weight.data[:, tut].clone())
        if isinstance(t, nn.Conv2d):
            t.in_channels = len(tut)
        else:
            t.in_features = len(tut)


def grup_maskele(grup, tut, beta_da=True):
    """Fiziksel silme yerine sıfırlama: filtre (ve istenirse BN gamma, beta) sıfır."""
    C = grup["uretici"][0][0].out_channels
    sil = torch.ones(C, dtype=torch.bool, device=CIHAZ)
    sil[tut] = False
    with torch.no_grad():
        for conv, bn in grup["uretici"]:
            conv.weight[sil] = 0
            if beta_da:
                bn.weight[sil] = 0
                bn.bias[sil] = 0


def kanal_secim(m, oranlar, olcut="l1", tohum=0):
    """Her grup için tutulacak kanallar. Önem, HİÇBİR kesme yapılmadan, özgün modelden hesaplanır:
    kesme sırası seçimi değiştirmesin (bir grubu kesmek, onu tüketen evrişimin L1'ini küçültür)."""
    gen = torch.Generator().manual_seed(tohum)
    return {g["ad"]: tutulacak(g, oranlar[g["ad"]], olcut, gen)
            for g in gruplar(m) if oranlar.get(g["ad"], 0.0) > 0}


def kanal_buda(m, oranlar, olcut="l1", tohum=0):
    """oranlar: {grup adı: oran}. Derin kopya döndürür."""
    sec = kanal_secim(m, oranlar, olcut, tohum)
    mm = copy.deepcopy(m)
    for g in gruplar(mm):
        if g["ad"] in sec:
            grup_kes(g, sec[g["ad"]])
    return mm.to(memory_format=torch.channels_last)


def bolum5(v):
    print("=" * 70, "\n5. KANAL BUDAMASI (SIFIRDAN)\n" + "=" * 70)
    m = temel_al(v)
    G = gruplar(m)
    for g in G:
        print(f"   {g['ad']:14s} kanal {g['uretici'][0][0].out_channels:3d}  üretici {len(g['uretici'])}  tüketici {len(g['tuketici'])}")
    a_temel_v = dogruluk(m, v, "v")

    # eşdeğerlik: maskeli (gamma, beta da sıfır) = fiziksel silinmiş
    oranlar = {g["ad"]: (0.5 if g["tur"] == "ic" else 0.25) for g in G}
    fiz = kanal_buda(m, oranlar)
    mas, mas_b = copy.deepcopy(m), copy.deepcopy(m)
    sec = kanal_secim(m, oranlar, "l1")
    for gm, gb in zip(gruplar(mas), gruplar(mas_b)):
        tut = sec[gm["ad"]]
        grup_maskele(gm, tut, beta_da=True)
        grup_maskele(gb, tut, beta_da=False)
    x = hazirla(v["xv"][:256], False).float()
    tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cudnn.allow_tf32 = False             # TF32 yuvarlaması (~1e-3) eşdeğerlik ölçümünü bulandırır
    with torch.no_grad():
        y_f, y_m, y_b = fiz.eval()(x), mas.eval()(x), mas_b.eval()(x)
    torch.backends.cudnn.allow_tf32 = tf32
    print(f"eşdeğerlik: |fiziksel - maskeli(gamma,beta=0)| en büyük = {(y_f - y_m).abs().max().item():.2e} (eşik 1e-3)"
          f" -> {'GEÇTİ' if (y_f - y_m).abs().max().item() < 1e-3 else 'KALDI'}")
    print(f"           |fiziksel - yalnız filtre sıfır| en büyük = {(y_f - y_b).abs().max().item():.2e}  (beta sızıntısı)")

    # duyarlılık taraması (doğrulama kümesi, ince ayarsız)
    print(f"duyarlılık taraması (doğrulama, ince ayarsız, L1); temel {a_temel_v:.4f}")
    oranlar_tarama = (0.25, 0.5, 0.75)
    tarama = {}
    for g in G:
        satir = []
        for r in oranlar_tarama:
            satir.append(dogruluk(kanal_buda(m, {g["ad"]: r}), v, "v"))
        tarama[g["ad"]] = satir
        print(f"   {g['ad']:14s} " + "  ".join(f"r={r:.2f}: {a:.4f}" for r, a in zip(oranlar_tarama, satir)))

    # ölçüt karşılaştırması: bütün iç gruplar %50
    ic50 = {g["ad"]: 0.5 for g in G if g["tur"] == "ic"}
    for olcut in ("l1", "gamma", "rastgele"):
        print(f"   ölçüt {olcut:8s}: iç gruplar %50, ince ayarsız doğrulama {dogruluk(kanal_buda(m, ic50, olcut), v, 'v'):.4f}")

    # duyarlılığa göre oran seçimi: kaybı delta'yı aşmayan en büyük oran
    delta = 0.10
    secim = {}
    for g in G:
        r_sec = 0.0
        for r, a in zip(oranlar_tarama, tarama[g["ad"]]):
            if a_temel_v - a <= delta:
                r_sec = r
        secim[g["ad"]] = r_sec
    print(f"seçilen oranlar (delta={delta}):", {k: v_ for k, v_ in secim.items()})
    # aynı parametre sayısına yakın tek biçim oran
    hedef_p = param_say(kanal_buda(m, secim))
    duz = None
    for r in np.arange(0.05, 0.80, 0.01):
        aday = {g["ad"]: float(r) for g in G}
        if param_say(kanal_buda(m, aday)) <= hedef_p:
            duz = float(round(r, 2))
            break
    print(f"tek biçim oran (aynı parametre bütçesi): {duz}")

    tablo = [("temel (yoğun)", m, dogruluk(m, v))]
    ym90 = temel_model()
    ym90.load_state_dict(torch.load(kontrol_noktasi("yapisiz90"), map_location=CIHAZ))
    tablo.append(("yapısız %90 (yoğun çekirdek)", ym90, dogruluk(ym90, v)))
    for ad, orn in (("kanal, duyarlılık seçimi", secim), ("kanal, tek biçim", {g["ad"]: duz for g in G})):
        mm = kanal_buda(m, orn)
        a0 = dogruluk(mm, v)
        egit(mm, v, E_TEMEL - 1, LR_TEMEL / 5, tohum=2)
        a1 = dogruluk(mm, v)
        print(f"{ad}: ince ayarsız {a0:.4f} -> ince ayarlı {a1:.4f}")
        tablo.append((ad, mm, a1))
    print(f"\n{'model':32s} {'test doğr.':>10s} {'parametre':>10s} {'sıfır olmayan':>13s} {'GFLOP':>7s} {'B=1 ms':>7s} {'B=32 ms':>8s}")
    satirlar = []
    for ad, mm, a in tablo:
        p = param_say(mm)
        nz = sum((pp != 0).sum().item() for pp in mm.parameters())
        fl = flop_say(mm) / 1e9
        g1, g32 = gecikme(mm, 1, 224), gecikme(mm, 32, 224)
        c8 = sum(1 for mod in mm.modules() if isinstance(mod, nn.Conv2d) and mod.out_channels % 8)
        print(f"   [{ad}] çıkış kanalı 8'in katı olmayan evrişim sayısı: {c8} / {sum(isinstance(mod, nn.Conv2d) for mod in mm.modules())}")
        satirlar.append((ad, a, p, nz, fl, g1, g32))
        print(f"{ad:32s} {a:10.4f} {p:10d} {nz:13d} {fl:7.3f} {g1:7.3f} {g32:8.3f}")
    ciz_duyarlilik(tarama, oranlar_tarama, a_temel_v)
    return satirlar


def ciz_duyarlilik(tarama, oranlar, temel):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for ad, satir in tarama.items():
        eks = ax[0] if ad.endswith(".ic") else ax[1]
        eks.plot([0] + list(oranlar), [temel] + satir, marker="o", label=ad)
    for eks, bas in zip(ax, ("iç gruplar (conv1 çıkışı)", "artık akış grupları")):
        eks.set_title(bas)
        eks.set_xlabel("budanan kanal oranı")
        eks.set_ylabel("doğrulama doğruluğu (ince ayarsız)")
        eks.grid(alpha=0.3)
        eks.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(CIKTI / "0010_duyarlilik.png", dpi=130)
    plt.close(fig)


# ================================================================ 6. 2:4
def iki_dort_maskeler(model):
    """Conv: [Co, Ci, kh, kw] -> giriş kanalı ekseninde 4'lük gruplar; fc: giriş ekseninde.
    Girdi kanalı 4'e bölünmeyen katman (gövde conv1, Ci=3) atlanır."""
    maskeler = {}
    for ad, p in model.named_parameters():
        if p.dim() == 4 and p.shape[1] % 4 == 0:
            w = p.detach().permute(0, 2, 3, 1)                       # Ci en sona
            maskeler[ad] = iki_dort_maske(w).permute(0, 3, 1, 2).to(p.dtype).contiguous()
        elif p.dim() == 2 and p.shape[1] % 4 == 0:
            maskeler[ad] = iki_dort_maske(p.detach()).to(p.dtype)
    return maskeler


def iki_dort_denetle(model):
    tamam = True
    for ad, p in model.named_parameters():
        if p.dim() == 4 and p.shape[1] % 4 == 0:
            g = (p.detach().permute(0, 2, 3, 1).reshape(-1, 4) != 0).sum(1)
            tamam &= bool((g <= 2).all())
        elif p.dim() == 2 and p.shape[1] % 4 == 0:
            tamam &= bool(((p.detach().reshape(-1, 4) != 0).sum(1) <= 2).all())
    return tamam


def trt_motor(model, B, coz, seyrek, yol, x=None):
    import tensorrt as trt
    mh = copy.deepcopy(model).half().eval()
    if x is None:
        x = torch.randn(B, 3, coz, coz, device=CIHAZ, dtype=torch.half)
    torch.onnx.export(mh, x, str(yol), input_names=["x"], output_names=["y"], opset_version=17, dynamo=False)
    class Gunluk(trt.ILogger):                    # seyreklikle ilgili INFO satırlarını topla
        def __init__(self):
            trt.ILogger.__init__(self)
            self.satirlar = []

        def log(self, derece, mesaj):
            if "sparse" in mesaj.lower() and derece <= trt.ILogger.INFO:
                self.satirlar.append(mesaj.strip())

    log = Gunluk()
    b = trt.Builder(log)
    ag = b.create_network(0)
    ayr = trt.OnnxParser(ag, log)
    assert ayr.parse(yol.read_bytes())
    cfg = b.create_builder_config()
    if seyrek:
        cfg.set_flag(trt.BuilderFlag.SPARSE_WEIGHTS)
    motor = trt.Runtime(log).deserialize_cuda_engine(b.build_serialized_network(ag, cfg))
    for satir in log.satirlar[:6]:
        print("   [TensorRT]", satir[:150])
    return motor, x


def trt_sure(motor, x, tekrar=200, y_sekil=None):
    ctx = motor.create_execution_context()
    y = torch.empty(y_sekil or (x.shape[0], 10), device=CIHAZ, dtype=torch.half)
    ctx.set_tensor_address("x", x.data_ptr())
    ctx.set_tensor_address("y", y.data_ptr())
    akis = torch.cuda.Stream()
    with torch.cuda.stream(akis):
        for _ in range(30):
            ctx.execute_async_v3(akis.cuda_stream)
        akis.synchronize()
        sureler = []
        for _ in range(tekrar):
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(akis)
            ctx.execute_async_v3(akis.cuda_stream)
            b.record(akis)
            b.synchronize()
            sureler.append(a.elapsed_time(b))
    return float(np.median(sureler)), y


def bolum6(v):
    print("=" * 70, "\n6. 2:4 YARI YAPISAL SEYREKLİK\n" + "=" * 70)
    m = temel_al(v)
    mk = iki_dort_maskeler(m)
    kapsam = sum(mk[a].numel() for a in mk) / sum(p.numel() for _, p in budanabilir(m))
    s24 = copy.deepcopy(m)
    maske_uygula(s24, mk)
    print(f"2:4 maskeli ağırlık kapsamı {kapsam:.4f}; desen denetimi: {iki_dort_denetle(s24)}; seyreklik {seyreklik(s24):.4f}")
    a0 = dogruluk(s24, v)
    yk = copy.deepcopy(m)
    maske_uygula(yk, kuresel_maske(m, seyreklik(s24)))
    print(f"ince ayarsız: temel {dogruluk(m, v):.4f}, 2:4 {a0:.4f}, aynı seyreklikte küresel yapısız {dogruluk(yk, v):.4f}")
    egit(s24, v, E_TEMEL - 1, LR_TEMEL / 10, maskeler=mk, tohum=3)
    print(f"2:4 + ince ayar (4 epoch, lr/10): {dogruluk(s24, v):.4f}; desen korundu: {iki_dort_denetle(s24)}")
    torch.save(s24.state_dict(), kontrol_noktasi("iki_dort"))

    # TensorRT: yoğun motor ve SPARSE_WEIGHTS motor (aynı 2:4 ağırlık)
    try:
        sonuc = {}
        for ad, seyrek in (("yoğun", False), ("seyrek", True)):
            motor, x = trt_motor(s24, 32, 224, seyrek, CIKTI / "0010_iki_dort.onnx")
            sonuc[ad] = trt_sure(motor, x)
            print(f"TensorRT B=32 224 FP16, {ad:6s} motor: {sonuc[ad][0]:.3f} ms")
        fark = (sonuc["yoğun"][1].float() - sonuc["seyrek"][1].float()).abs().max().item()
        print(f"   logit ölçeği: en büyük |y| yoğun {sonuc['yoğun'][1].float().abs().max().item():.2f}, "
              f"sınıf (argmax) uyuşması {(sonuc['yoğun'][1].argmax(1) == sonuc['seyrek'][1].argmax(1)).float().mean().item():.3f}")
        print(f"TensorRT seyrek/yoğun hızlanma {sonuc['yoğun'][0] / sonuc['seyrek'][0]:.3f}; çıktı farkı en büyük {fark:.3e}")
    except Exception as ex:                       # TensorRT yoksa ya da kurulum hatası
        print("TensorRT ölçümü yapılamadı:", repr(ex)[:200])
    try:
        from torch.sparse import to_sparse_semi_structured
        A = torch.randn(256, 256, device=CIHAZ, dtype=torch.half)
        to_sparse_semi_structured(A * iki_dort_maske(A))
        print("torch to_sparse_semi_structured: çalıştı")
    except Exception as ex:
        print("torch to_sparse_semi_structured:", repr(ex)[:120])


# ================================================================ 7. seyrek çarpım hızı
def zaman_ol(fn, tekrar=50, isinma=10):
    for _ in range(isinma):
        fn()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    sureler = []
    for _ in range(tekrar):
        a.record()
        fn()
        b.record()
        b.synchronize()
        sureler.append(a.elapsed_time(b))
    return float(np.median(sureler))


def bolum7(v=None):
    print("=" * 70, "\n7. SEYREK ÇARPIMIN GERÇEK HIZI\n" + "=" * 70)
    torch.backends.cuda.matmul.allow_tf32 = False
    n = 4096
    g = torch.Generator(device=CIHAZ).manual_seed(0)
    A = torch.randn(n, n, device=CIHAZ, generator=g)
    X = torch.randn(n, n, device=CIHAZ, generator=g)
    t_y32 = zaman_ol(lambda: A @ X)
    Ah, Xh = A.half(), X.half()
    t_y16 = zaman_ol(lambda: Ah @ Xh)
    print(f"yoğun {n}^3: FP32 {t_y32:.3f} ms ({2 * n ** 3 / t_y32 / 1e9:.1f} TFLOP/s), FP16 {t_y16:.3f} ms ({2 * n ** 3 / t_y16 / 1e9:.1f} TFLOP/s)")
    satir = []
    for s in (0.5, 0.75, 0.9, 0.95, 0.99, 0.999):
        mk = torch.rand(n, n, device=CIHAZ, generator=g) >= s
        As = A * mk
        Ash = As.half()
        t_m = zaman_ol(lambda: Ash @ Xh)                       # sıfırlı yoğun: aynı iş
        Acsr = As.to_sparse_csr()
        t_csr = zaman_ol(lambda: torch.sparse.mm(Acsr, X), tekrar=20)
        hata = (torch.sparse.mm(Acsr, X) - As @ X).abs().max().item()
        satir.append((s, t_m, t_csr))
        print(f"s={s:.3f}: sıfırlı yoğun FP16 {t_m:7.3f} ms | CSR FP32 {t_csr:8.3f} ms (yoğun FP32'ye oran {t_y32 / t_csr:6.2f}) | CSR hata {hata:.1e}")
    # 2:4: dört 4096x4096 doğrusal katman, TensorRT yoğun ve seyrek motor (FP16)
    try:
        torch.manual_seed(0)
        ag = nn.Sequential(*[m for _ in range(4) for m in (nn.Linear(n, n, bias=False), nn.ReLU())]).to(CIHAZ)
        with torch.no_grad():
            for mod in ag:
                if isinstance(mod, nn.Linear):
                    mod.weight.mul_(iki_dort_maske(mod.weight))
        xg = torch.randn(n, n, device=CIHAZ, dtype=torch.half)
        sonuc = {}
        for ad, seyrek in (("yoğun", False), ("seyrek", True)):
            motor, _ = trt_motor(ag, None, None, seyrek, CIKTI / "0010_dogrusal.onnx", x=xg)
            sonuc[ad] = trt_sure(motor, xg, tekrar=50, y_sekil=(n, n))
            tf = 4 * 2 * n ** 3 / sonuc[ad][0] / 1e9
            print(f"TensorRT 4x Linear({n}), batch {n}, FP16, {ad:6s}: {sonuc[ad][0]:.3f} ms ({tf:.1f} TFLOP/s yoğun eşdeğeri)")
        print(f"   seyrek/yoğun hızlanma {sonuc['yoğun'][0] / sonuc['seyrek'][0]:.3f}")
    except Exception as ex:
        print("TensorRT doğrusal ölçümü yapılamadı:", repr(ex)[:200])
    # çizim
    fig, ax = plt.subplots(figsize=(6.4, 4))
    ss = [r[0] for r in satir]
    ax.plot(ss, [t_y32 / r[2] for r in satir], marker="o", label="CSR (cuSPARSE) / yoğun FP32")
    ax.plot(ss, [t_y16 / r[1] for r in satir], marker="s", label="sıfırlı yoğun FP16 / yoğun FP16")
    ax.axhline(1, color="gray", lw=1)
    ax.set_xscale("logit")
    ax.set_yscale("log")
    ax.set_xlabel("seyreklik s (logit ölçek)")
    ax.set_ylabel("hızlanma (>1 daha hızlı)")
    ax.set_title(f"{n}x{n} @ {n}x{n}, RTX 5070 Ti")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(CIKTI / "0010_seyrek_hiz.png", dpi=130)
    plt.close(fig)
    return satir


# ================================================================ 8. Deep Compression
def bolum8(v):
    print("=" * 70, "\n8. DEEP COMPRESSION: BUDAMA + PAYLAŞIM + HUFFMAN\n" + "=" * 70)
    m = temel_model()
    m.load_state_dict(torch.load(kontrol_noktasi("yapisiz90"), map_location=CIHAZ))
    a_b = dogruluk(m, v)
    ps = budanabilir(m)
    n_top = sum(p.numel() for _, p in ps)
    print(f"budanmış model (%{100 * seyreklik(m):.1f} seyrek) test doğruluğu {a_b:.4f}; budanabilir ağırlık {n_top}")

    def nicemle(model, bit):
        kod = {}
        with torch.no_grad():
            for ad, p in budanabilir(model):
                nz = p != 0
                c, idx = kmeans_1b(p[nz].float(), 2 ** bit)
                p[nz] = c[idx].to(p.dtype)
                kod[ad] = (c, idx, nz)
        return kod

    for bit in (8, 5, 4, 3, 2):
        mq = copy.deepcopy(m)
        nicemle(mq, bit)
        print(f"   paylaşım {bit} bit ({2 ** bit} merkez), merkez ince ayarı yok: test {dogruluk(mq, v):.4f}")

    # 4 bit + merkez ince ayarı (denklem 3): W = C[idx] ile parametrelendir, autograd gruplar
    bit = 4
    mq = copy.deepcopy(m)
    kod = nicemle(mq, bit)
    a_once = dogruluk(mq, v)
    merkez = {ad: nn.Parameter(c.clone()) for ad, (c, _, _) in kod.items()}
    adlar = list(merkez)
    modul = {ad: mod for ad, mod in mq.named_modules()}
    for ad in adlar:                     # ağırlığı parametre olmaktan çıkar
        mod = modul[ad.rsplit(".", 1)[0]]
        del mod._parameters["weight"]
    # Denklem (3): merkez gradyanı = kümedeki ağırlık gradyanlarının TOPLAMI (autograd, W = C[idx]).
    # Toplam büyük olduğundan öğrenme oranı küme boyutuna bölünür (= küme ortalaması gradyanı).
    boy = {ad: torch.bincount(kod[ad][1], minlength=2 ** bit).clamp_min(1).float() for ad in adlar}
    for p in mq.parameters():
        p.requires_grad_(False)                      # BN ve fc yanlılığı sabit; yalnız merkezler öğrenilir
    opt = torch.optim.SGD(list(merkez.values()), lr=1.0, momentum=0.9)
    gen = torch.Generator(device=CIHAZ).manual_seed(4)

    def agirlik_kur():
        for ad in adlar:
            c, idx, nz = kod[ad]
            w = torch.zeros(nz.shape, device=CIHAZ)
            w = w.masked_scatter(nz, merkez[ad][idx])
            modul[ad.rsplit(".", 1)[0]].weight = w

    mq.eval()                                          # BN istatistikleri sabit
    for t in range(2 * (45000 // B_EGITIM)):                       # 2 epoch
        if t % (45000 // B_EGITIM) == 0:
            perm = torch.randperm(45000, device=CIHAZ, generator=gen)
        k = t % (45000 // B_EGITIM)
        idx = perm[k * B_EGITIM:(k + 1) * B_EGITIM]
        agirlik_kur()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            kayip = F.cross_entropy(mq(hazirla(v["xe"][idx], True, gen)), v["ye"][idx])
        opt.zero_grad(set_to_none=True)
        kayip.backward()
        for ad in adlar:
            merkez[ad].grad /= boy[ad] / LR_MERKEZ       # etkin lr = LR_MERKEZ / küme boyutu
        opt.step()
    with torch.no_grad():
        agirlik_kur()
    a_sonra = dogruluk(mq, v)
    print(f"4 bit: merkez ince ayarı öncesi {a_once:.4f}, sonrası (2 epoch) {a_sonra:.4f}")

    # depolama hesabı: katman başına göreli indis bitini (2..8) en küçük toplamı verecek biçimde seç
    top_bit = {"yogun": 32 * n_top, "P": 0, "PQ": 0, "PQH": 0}
    ind_say, deg_say = Counter(), Counter()
    dolgu_top = 0
    for ad in adlar:
        c, idx, nz = kod[ad]
        nzf = nz.flatten()
        konum = torch.nonzero(nzf).flatten()
        farklar = torch.diff(konum, prepend=torch.tensor([-1], device=CIHAZ))
        en_iyi = None
        for b_i in range(2, 9):
            ust = 2 ** b_i
            dolgu = int(((farklar - 1) // ust).sum().item())        # fark d için floor((d-1)/ust) dolgu
            toplam = (len(konum) + dolgu) * (b_i + bit)
            if en_iyi is None or toplam < en_iyi[0]:
                en_iyi = (toplam, b_i, dolgu)
        _, b_i, dolgu = en_iyi
        dolgu_top += dolgu
        a = len(konum)
        top_bit["P"] += a * (32 + b_i) + dolgu * (32 + b_i)
        top_bit["PQ"] += (a + dolgu) * (bit + b_i) + (2 ** bit) * 32
        # Huffman için simge akışları (dolgu: değer simgesi 'sıfır', fark simgesi ust)
        ust = 2 ** b_i
        f_cpu = farklar.cpu().tolist()
        i_cpu = idx.cpu().tolist()
        for d, ii in zip(f_cpu, i_cpu):
            while d > ust:
                ind_say[(ad, ust)] += 1
                deg_say[(ad, -1)] += 1          # dolgu: ayrı simge (-1)
                d -= ust
            ind_say[(ad, d)] += 1
            deg_say[(ad, ii)] += 1
        top_bit["PQH"] += (2 ** bit) * 32
    # Huffman: her katman için ayrı kod tablosu (değer ve indis akışı ayrı)
    for ad in adlar:
        dv = {k[1]: n for k, n in deg_say.items() if k[0] == ad}
        di = {k[1]: n for k, n in ind_say.items() if k[0] == ad}
        Lv, Li = huffman_uzunluk(dv), huffman_uzunluk(di)
        top_bit["PQH"] += sum(dv[s] * Lv[s] for s in dv) + sum(di[s] * Li[s] for s in di)
    print(f"dolgu sıfırı toplam {dolgu_top}")
    for ad_, k_ in (("P (CSR, FP32 değer + göreli indis)", "P"), ("P+Q (4 bit indis + kod kitabı)", "PQ"),
                    ("P+Q+H (Huffman)", "PQH")):
        print(f"   {ad_:36s} {top_bit[k_] / 8 / 1e6:8.3f} MB  sıkıştırma {top_bit['yogun'] / top_bit[k_]:6.2f}x")
    print(f"   yoğun FP32 budanabilir ağırlıklar      {top_bit['yogun'] / 8 / 1e6:8.3f} MB")
    ciz_dagilim(m, kod)
    return top_bit


def ciz_dagilim(m, kod):
    temel = temel_al(None)
    ad = "layer3.1.conv1.weight"
    w0 = dict(temel.named_parameters())[ad].detach().flatten().float().cpu().numpy()
    w1 = dict(m.named_parameters())[ad].detach().flatten().float().cpu().numpy()
    w1 = w1[w1 != 0]
    c = kod[ad][0].cpu().numpy()
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].hist(w0, bins=200, color="tab:blue")
    ax[0].set_title(f"{ad}: temel (yoğun)")
    ax[1].hist(w1, bins=200, color="tab:orange")
    for x in c:
        ax[1].axvline(x, color="k", lw=0.6, alpha=0.7)
    ax[1].set_title("%90 budama + ince ayar; çizgiler: 16 k-means merkezi")
    for e in ax:
        e.set_xlabel("ağırlık değeri")
        e.set_ylabel("sayı")
    lim = float(np.abs(w0).max())
    ax[0].set_xlim(-lim, lim)
    ax[1].set_xlim(-lim, lim)
    fig.tight_layout()
    fig.savefig(CIKTI / "0010_agirlik_dagilimi.png", dpi=130)
    plt.close(fig)


# ================================================================ ana
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bolum", default="12345678")
    arg = ap.parse_args()
    torch.manual_seed(0)
    CIKTI.mkdir(exist_ok=True)
    print(f"torch {torch.__version__}, torchvision {torchvision.__version__}, GPU {torch.cuda.get_device_name()}")
    torch.cuda.reset_peak_memory_stats()
    v = cifar_yukle() if set(arg.bolum) & set("234568") else None
    for b in arg.bolum:
        t = time.perf_counter()
        {"1": lambda: bolum1(), "2": lambda: bolum2(v), "3": lambda: bolum3(v), "4": lambda: bolum4(v),
         "5": lambda: bolum5(v), "6": lambda: bolum6(v), "7": lambda: bolum7(v), "8": lambda: bolum8(v)}[b]()
        torch.cuda.synchronize()
        print(f"[bölüm {b}: {time.perf_counter() - t:.1f} s]")
    print(f"tepe GPU belleği: {torch.cuda.max_memory_allocated() / 2 ** 20:.0f} MiB")


if __name__ == "__main__":
    main()
