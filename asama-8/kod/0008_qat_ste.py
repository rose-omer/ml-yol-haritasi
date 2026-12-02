"""Ders 0008 — Nicemlemeye duyarlı eğitim (QAT) ve düz-geçiş tahmincisi (STE).

Bölümler:
  1. Elle örnek: tek ağırlık için ileri geçiş, STE geri geçişi ve LSQ ölçek gradyanı
  2. Sahte nicemleme autograd.Function'ı: PyTorch'un yerleşik işlemleriyle karşılaştırma
  3. gradcheck sınırı: sahte nicemleme geçemez, kırpma vekili geçer; ölçek türevinin iki hâli
  4. STE neden yanlı: ikinci dereceden kayıpta STE ile yumuşatılmış kaybın türevi
  5. Şekil: basamak, STE türevi, LSQ ölçek türevi (cikti/0008_ste_lsq.png)
  6. Eğitimde BatchNorm katlama: düzeltme, dondurma ve çıkarım grafiğiyle eşdeğerlik
  7. CIFAR-10 ve derinlik ayrık evrişimli küçük CNN: FP32 eğitimi
  8. Katlanmış ağırlıkta kanal aralığı oranı (PTQ neden zorlanır)
  9. PTQ, 4 bit ağırlık + 8 bit aktivasyon: tensör başına, kanal başına, MSE
 10. QAT: STE (min-max ölçek) ve LSQ (öğrenilen ölçek); öğrenme oranı ve dondurma
 11. PyTorch PT2E QAT akışı (torchao: prepare_qat_pt2e, convert_pt2e), 4 bit ağırlık
 12. Özet tablo, PTQ-QAT farkı ve standart hata; şekil (cikti/0008_qat_egri.png)

Çalıştırma (GPU kuralı):
  python araclar/gpu_calistir.py asama-8/.venv-gpu/Scripts/python.exe asama-8/kod/0008_qat_ste.py
"""
import copy
import os
import dataclasses
import math
import pickle
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

warnings.filterwarnings("ignore")
KOK = Path(__file__).resolve().parent
CIKTI = KOK / "cikti"
VERI = KOK.parent.parent / "asama-5" / "veri" / "cifar-10-batches-py"
CIHAZ = os.environ.get("D0008_CIHAZ", "cuda")      # duman testi için "cpu" verilebilir
TOHUM = 0
B = 250                       # batch: 50 000 / 250 = 200 adım; 10 000 / 250 = 40 adım
torch.manual_seed(TOHUM)
np.random.seed(TOHUM)


# ============================================================ 2. sahte nicemleme + STE
class SahteNicemle(torch.autograd.Function):
    """x_hat = s * (clamp(round(x/s) + z, qmin, qmax) - z).

    Geri geçiş:
      d x_hat / d x = 1  (round(x/s)+z aralıktaysa), 0 (kırpıldıysa)        -> STE
      d x_hat / d s = (q - z) - (x/s) * 1[aralıkta]                           -> LSQ (Nagel (38))
    z sabittir (öğrenilmez). s tensör başına (skaler) ya da kanal başına (C,1,1,1) olabilir.
    """

    @staticmethod
    def forward(ctx, x, s, z, qmin, qmax):
        v = x / s                                   # ölçeklenmiş girdi
        r = torch.round(v) + z                      # tamsayı ızgarasında konum (kırpmadan önce)
        aralikta = (r >= qmin) & (r <= qmax)        # STE maskesi
        q = torch.clamp(r, qmin, qmax)              # nicemlenmiş tamsayı (float olarak)
        ctx.save_for_backward(v, q, aralikta, s, z)
        return s * (q - z)                          # geri nicemle

    @staticmethod
    def backward(ctx, g):
        v, q, aralikta, s, z = ctx.saved_tensors
        gx = g * aralikta                            # STE: aralıkta 1, dışında 0
        ds = (q - z) - v * aralikta                  # her eleman için d x_hat / d s
        gs = (g * ds).sum_to_size(s.shape) if ctx.needs_input_grad[1] else None
        return gx, gs, None, None, None


def sahte(x, s, z=None, qmin=-7, qmax=7):
    if z is None:
        z = torch.zeros_like(s)
    return SahteNicemle.apply(x, s, z, qmin, qmax)


# ============================================================ nicemleyiciler
class AgirlikNicem(nn.Module):
    """Simetrik ağırlık nicemleyici, b bit, [-(2^(b-1)-1), 2^(b-1)-1].
    yontem: 'minmax' (her adımda max|w|'den), 'mse' (ızgara araması), 'lsq' (öğrenilen s)."""

    def __init__(self, bit=4, kanal_basi=True, yontem="minmax"):
        super().__init__()
        self.qmax = 2 ** (bit - 1) - 1
        self.kanal_basi, self.yontem = kanal_basi, yontem
        self.donuk = False                                # gözlemci dondurma bayrağı
        self.s = None                                     # ölçek (lsq'da Parameter)

    def _maks(self, w):
        if self.kanal_basi:
            return w.detach().abs().amax(dim=tuple(range(1, w.dim())), keepdim=True)
        return w.detach().abs().max().reshape([1] * w.dim())

    def mse_olcek(self, w):
        """Her kanal için alfa*max|w| adayları arasından ||w - Q(w)||^2'yi en küçükleyen ölçek."""
        m = self._maks(w)
        en_iyi, en_iyi_hata = None, None
        for a in torch.linspace(0.30, 1.00, 71, device=w.device):
            s = (a * m / self.qmax).clamp_min(1e-12)
            hata = (w - s * torch.clamp(torch.round(w / s), -self.qmax, self.qmax)) ** 2
            hata = hata.sum(dim=tuple(range(1, w.dim())), keepdim=True) if self.kanal_basi else hata.sum().reshape(m.shape)
            if en_iyi is None:
                en_iyi, en_iyi_hata = s.clone(), hata
            else:
                daha_iyi = hata < en_iyi_hata
                en_iyi = torch.where(daha_iyi, s, en_iyi)
                en_iyi_hata = torch.where(daha_iyi, hata, en_iyi_hata)
        return en_iyi

    def baslat(self, w):
        """PTQ ilklendirmesi: ölçeği ağırlıktan hesapla (gerekirse Parameter yap)."""
        s = self.mse_olcek(w) if self.yontem in ("mse", "lsq") else (self._maks(w) / self.qmax).clamp_min(1e-12)
        self.s = nn.Parameter(s) if self.yontem == "lsq" else s

    def forward(self, w):
        if self.yontem == "minmax" and not self.donuk:
            self.s = (self._maks(w) / self.qmax).clamp_min(1e-12)   # her adımda min-max (gradyansız)
        return sahte(w, self.s, None, -self.qmax, self.qmax)


class AktNicem(nn.Module):
    """Asimetrik 8 bit aktivasyon nicemleyici [0, 255]; aralık üstel hareketli ortalamayla (EMA)."""

    def __init__(self, bit=8, momentum=0.01):
        super().__init__()
        self.qmin, self.qmax = 0, 2 ** bit - 1
        self.momentum = momentum
        self.gozle = True                       # gözlemci açık mı
        self.register_buffer("rmin", torch.tensor(float("nan")))
        self.register_buffer("rmax", torch.tensor(float("nan")))

    def olcek(self):
        lo = torch.clamp(self.rmin, max=0.0)    # gerçel sıfır temsil edilsin (Ders 0006)
        hi = torch.clamp(self.rmax, min=0.0)
        s = ((hi - lo) / (self.qmax - self.qmin)).clamp_min(1e-8)
        z = torch.round(self.qmin - lo / s)
        return s, z

    def forward(self, x):
        if self.gozle:
            lo, hi = x.detach().min(), x.detach().max()
            if torch.isnan(self.rmin):
                self.rmin.copy_(lo); self.rmax.copy_(hi)
            else:
                self.rmin.mul_(1 - self.momentum).add_(self.momentum * lo)
                self.rmax.mul_(1 - self.momentum).add_(self.momentum * hi)
        s, z = self.olcek()
        return SahteNicemle.apply(x, s, z, self.qmin, self.qmax)


# ============================================================ katmanlar ve model
class ConvBNReLU(nn.Module):
    """Conv (sapmasız) + BatchNorm + ReLU. wq verilirse eğitimde BN katlanır (Jacob (14), Krishnamoorthi (22)-(31))."""

    def __init__(self, cin, cout, k, adim=1, grup=1):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, k, adim, k // 2, groups=grup, bias=False)
        self.bn = nn.BatchNorm2d(cout)
        self.wq = None                # ağırlık nicemleyici (None: FP32)
        self.aq = None                # çıktı aktivasyon nicemleyici
        self.bn_donuk = False         # BN istatistikleri donduruldu mu

    def katsayi(self):
        sigma = torch.sqrt(self.bn.running_var + self.bn.eps)        # uzun dönem sigma
        return self.bn.weight / sigma                                # gamma / sigma

    def forward(self, x):
        if self.wq is None:
            y = self.bn(self.conv(x))
        else:
            k = self.katsayi()
            w_kat = self.conv.weight * k.view(-1, 1, 1, 1)           # w_fold = gamma W / sigma
            y = F.conv2d(x, self.wq(w_kat), None, self.conv.stride, self.conv.padding, 1, self.conv.groups)
            if self.training and not self.bn_donuk:
                # düzeltme: y / (gamma/sigma) eski ölçeğe döner; BN batch istatistiğiyle normalleştirir
                y = F.batch_norm(y / k.view(1, -1, 1, 1), self.bn.running_mean, self.bn.running_var,
                                 self.bn.weight, self.bn.bias, True, self.bn.momentum, self.bn.eps)
            else:
                # dondurulmuş ya da çıkarım: y + (beta - gamma mu / sigma) = çıkarım grafiği
                y = y + (self.bn.bias - k * self.bn.running_mean).view(1, -1, 1, 1)
        y = F.relu(y)
        return self.aq(y) if self.aq is not None else y


class QLinear(nn.Linear):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.wq = None

    def forward(self, x):
        w = self.wq(self.weight) if self.wq is not None else self.weight
        return F.linear(x, w, self.bias)


class KucukAg(nn.Module):
    """Derinlik ayrık evrişimli (depthwise separable) küçük CNN, CIFAR-10."""
    PLAN = [(32, 64, 1), (64, 128, 2), (128, 128, 1), (128, 256, 2), (256, 256, 1)]

    def __init__(self):
        super().__init__()
        self.giris_q = None                                   # girdi nicemleyici
        katman = [ConvBNReLU(3, 32, 3)]
        for cin, cout, adim in self.PLAN:
            katman += [ConvBNReLU(cin, cin, 3, adim, grup=cin),   # derinlik (depthwise) 3x3
                       ConvBNReLU(cin, cout, 1)]                   # nokta (pointwise) 1x1
        self.govde = nn.Sequential(*katman)
        self.fc = QLinear(256, 10)

    def forward(self, x):
        if self.giris_q is not None:
            x = self.giris_q(x)
        x = self.govde(x)
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        return self.fc(x)


def bloklar(m):
    return [b for b in m.govde]


def nicemli_kopya(m, yontem, kanal_basi=True, wbit=4, abit=8):
    """FP32 modelin sahte nicemlemeli kopyası: her conv ve fc'ye ağırlık, her ReLU çıktısına aktivasyon nicemleyici."""
    q = copy.deepcopy(m)
    q.giris_q = AktNicem(abit).to(CIHAZ)
    for b in bloklar(q):
        b.wq = AgirlikNicem(wbit, kanal_basi, yontem)
        b.wq.baslat(b.conv.weight * b.katsayi().view(-1, 1, 1, 1))
        b.aq = AktNicem(abit).to(CIHAZ)
    q.fc.wq = AgirlikNicem(wbit, kanal_basi, yontem)
    q.fc.wq.baslat(q.fc.weight)
    return q


def gozlemci(m, acik):
    for mod in m.modules():
        if isinstance(mod, AktNicem):
            mod.gozle = acik
        if isinstance(mod, AgirlikNicem):
            mod.donuk = not acik


def bn_dondur(m):
    for b in bloklar(m):
        b.bn_donuk = True


# ============================================================ veri
def cifar_yukle():
    def oku(ad):
        with open(VERI / ad, "rb") as f:
            d = pickle.load(f, encoding="bytes")
        return d[b"data"].reshape(-1, 3, 32, 32), np.array(d[b"labels"])
    parca = [oku(f"data_batch_{i}") for i in range(1, 6)]
    xe = np.concatenate([p[0] for p in parca]); ye = np.concatenate([p[1] for p in parca])
    xt, yt = oku("test_batch")
    t = lambda a: torch.from_numpy(a).to(CIHAZ)
    return t(xe), t(ye), t(xt), t(yt)


ORT = torch.tensor([0.4914, 0.4822, 0.4465], device=CIHAZ).view(1, 3, 1, 1)
SS = torch.tensor([0.2470, 0.2435, 0.2616], device=CIHAZ).view(1, 3, 1, 1)


def hazirla(x8, artir, gen=None):
    x = x8.float() / 255.0
    if artir:                                                     # 4 piksel dolgu + rastgele kırpma + yatay çevirme
        n = x.shape[0]
        p = F.pad(x, (4, 4, 4, 4), mode="reflect")
        i = torch.randint(0, 9, (n,), device=CIHAZ, generator=gen)
        j = torch.randint(0, 9, (n,), device=CIHAZ, generator=gen)
        ar = torch.arange(32, device=CIHAZ)
        satir = (i.view(n, 1) + ar.view(1, 32))[:, None, :, None]
        sutun = (j.view(n, 1) + ar.view(1, 32))[:, None, None, :]
        x = p[torch.arange(n, device=CIHAZ)[:, None, None, None], torch.arange(3, device=CIHAZ)[None, :, None, None], satir, sutun]
        cevir = torch.rand(n, device=CIHAZ, generator=gen) < 0.5
        x = torch.where(cevir.view(n, 1, 1, 1), x.flip(3), x)
    return (x - ORT) / SS


@torch.no_grad()
def dogruluk(m, xt, yt):
    """Test doğruluğu. Aktivasyon gözlemcileri ölçüm boyunca kapalı: test verisi aralığa sızmasın."""
    m.eval()
    akt = [a for a in m.modules() if isinstance(a, AktNicem)]
    eski = [a.gozle for a in akt]
    for a in akt:
        a.gozle = False
    dogru = 0
    for k in range(0, xt.shape[0], B):
        dogru += (m(hazirla(xt[k:k + B], False)).argmax(1) == yt[k:k + B]).sum().item()
    for a, e in zip(akt, eski):
        a.gozle = e
    return 100.0 * dogru / xt.shape[0]


@torch.no_grad()
def kalibre(m, xe, adim=20):
    """PTQ kalibrasyonu: gözlemci açık, eğitim kipinde değil (BN uzun dönem istatistikle)."""
    m.eval()
    gozlemci(m, True)
    for k in range(min(adim, xe.shape[0] // B)):
        m(hazirla(xe[k * B:(k + 1) * B], False))
    gozlemci(m, False)


def egit(m, xe, ye, xt, yt, epoch, lr0, wd=5e-4, isinma=0, olay=None, s_grubu=False, ad=""):
    """SGD + Nesterov momentum; isinma epoch doğrusal, sonra kosinüs. olay(epoch_sonu) dondurma vb. için."""
    adim_ep = xe.shape[0] // B
    toplam = epoch * adim_ep
    agirlik, diger, olcek = [], [], []
    for ad_, p in m.named_parameters():
        if ad_.endswith(".s"):
            olcek.append((ad_, p))
        elif p.ndim >= 2:
            agirlik.append(p)
        else:
            diger.append(p)
    gruplar = [{"params": agirlik, "weight_decay": wd, "olcek": 1.0},
               {"params": diger, "weight_decay": 0.0, "olcek": 1.0}]
    for ad_, p in olcek:                     # LSQ: ölçeğin öğrenme oranını küçült (Nagel §4.4)
        mod = m.get_submodule(ad_[:-2])
        n_el = (mod_agirlik_sayisi(m, ad_[:-5]) // p.numel())
        gruplar.append({"params": [p], "weight_decay": 0.0, "olcek": 1.0 / math.sqrt(n_el * mod.qmax)})
    opt = torch.optim.SGD(gruplar, lr=lr0, momentum=0.9, nesterov=True)
    gen = torch.Generator(device=CIHAZ); gen.manual_seed(TOHUM + 1)
    gecmis = []
    t = 0
    for ep in range(epoch):
        m.train()
        sira = torch.randperm(xe.shape[0], device=CIHAZ, generator=gen)
        for k in range(adim_ep):
            if t < isinma * adim_ep:
                lr = lr0 * (t + 1) / (isinma * adim_ep)
            else:
                u = (t - isinma * adim_ep) / max(1, toplam - isinma * adim_ep)
                lr = 0.5 * lr0 * (1 + math.cos(math.pi * u))
            for g in opt.param_groups:
                g["lr"] = lr * g["olcek"]
            idx = sira[k * B:(k + 1) * B]
            kayip = F.cross_entropy(m(hazirla(xe[idx], True, gen)), ye[idx])
            opt.zero_grad(set_to_none=True)
            kayip.backward()
            opt.step()
            t += 1
        if olay is not None:
            olay(ep + 1, m)
        acc = dogruluk(m, xt, yt)
        gecmis.append(acc)
        print(f"  {ad:<28s} epoch {ep + 1:2d}/{epoch}  son kayıp {kayip.item():.4f}  test doğruluğu {acc:6.2f}")
    return gecmis


def mod_agirlik_sayisi(m, mod_adi):
    """'govde.3' -> o bloğun conv ağırlığı; 'fc' -> fc ağırlığı. Eleman sayısı."""
    mod = m.get_submodule(mod_adi)
    w = mod.conv.weight if isinstance(mod, ConvBNReLU) else mod.weight
    return w.numel()


# ============================================================ bölümler
def bolum1():
    print("=== 1. Elle örnek: tek ağırlık, 4 bit simetrik, s = 0.1, [-7, 7] ===")
    for w0 in (0.37, 0.93):
        w = torch.tensor([w0], dtype=torch.float64, requires_grad=True)
        s = torch.tensor([0.1], dtype=torch.float64, requires_grad=True)
        x, hedef = 2.0, 1.0
        wh = sahte(w, s)
        y = wh * x
        L = 0.5 * (y - hedef) ** 2
        L.sum().backward()
        print(f"  w = {w0}: w/s = {w0 / 0.1:.4f}, q = {wh.item() / 0.1:.0f}, w_hat = {wh.item():.4f}, "
              f"y = {y.item():.4f}, L = {L.item():.4f}")
        print(f"           dL/dw_hat = {(y.item() - hedef) * x:.4f}, dL/dw (STE) = {w.grad.item():.4f}, "
              f"dL/ds (LSQ) = {s.grad.item():.4f}, SGD (eta=0.1) sonrası w = {w0 - 0.1 * w.grad.item():.4f}")


def bolum2():
    print("\n=== 2. SahteNicemle ile PyTorch yerleşik işlemleri (float32) ===")
    g = torch.Generator().manual_seed(1)
    x = torch.randn(16, 8, 3, 3, generator=g) * 0.5
    up = torch.randn(x.shape, generator=g)
    # tensör başına
    s = torch.tensor(0.07)
    a = x.clone().requires_grad_(); sa = s.clone().reshape(1, 1, 1, 1).requires_grad_()
    ya = sahte(a, sa, None, -8, 7); ya.backward(up)
    b = x.clone().requires_grad_(); sb = s.clone().reshape(1).requires_grad_()
    yb = torch._fake_quantize_learnable_per_tensor_affine(b, sb, torch.zeros(1), -8, 7, 1.0); yb.backward(up)
    yc = torch.fake_quantize_per_tensor_affine(x, 0.07, 0, -8, 7)
    print(f"  tensör başına: ileri fark {(ya - yc).abs().max().item():.2e}, "
          f"dL/dx fark {(a.grad - b.grad).abs().max().item():.2e}, dL/ds bizim {sa.grad.item():.6f} PyTorch {sb.grad.item():.6f}")
    # kanal başına
    sk = (x.abs().amax(dim=(1, 2, 3)) / 7)
    a = x.clone().requires_grad_(); sa = sk.clone().view(-1, 1, 1, 1).requires_grad_()
    ya = sahte(a, sa); ya.backward(up)
    b = x.clone().requires_grad_(); sb = sk.clone().requires_grad_()
    yb = torch._fake_quantize_learnable_per_channel_affine(b, sb, torch.zeros(16), 0, -7, 7, 1.0); yb.backward(up)
    fark_s = (sa.grad.view(-1) - sb.grad).abs().max().item()
    print(f"  kanal başına:  ileri fark {(ya - yb).abs().max().item():.2e}, "
          f"dL/dx fark {(a.grad - b.grad).abs().max().item():.2e}, dL/ds en büyük fark {fark_s:.2e}")
    esik = 1e-5
    tamam = (ya - yb).abs().max().item() < esik and fark_s < 1e-4
    print(f"  eşik: ileri < {esik:.0e}, ölçek gradyanı < 1e-04 -> {'GEÇTİ' if tamam else 'KALDI'}")


def bolum3():
    print("\n=== 3. gradcheck sınırı (float64, eps = 1e-6) ===")
    s = torch.tensor([0.1], dtype=torch.float64)
    x = torch.tensor([0.23, 0.42, 0.51, -0.36, 0.95], dtype=torch.float64, requires_grad=True)
    ok = torch.autograd.gradcheck(lambda t: sahte(t, s), (x,), eps=1e-6, atol=1e-4, raise_exception=False)
    print(f"  gradcheck(sahte nicemleme, x)        -> {ok}")
    # sayısal ve analitik türev, eleman eleman
    eps = 1e-6
    with torch.no_grad():
        sayisal = (sahte(x + eps, s) - sahte(x - eps, s)) / (2 * eps)
    xx = x.detach().clone().requires_grad_()
    sahte(xx, s).sum().backward()
    for xi, si, ai in zip(x.tolist(), sayisal.tolist(), xx.grad.tolist()):
        print(f"    x = {xi:5.2f}  sayısal türev {si:10.4f}  STE türevi {ai:.1f}")
    # sınırda: x/s = 2.5 -> yuvarlama sıçraması
    xs = torch.tensor([0.25 + 1e-9], dtype=torch.float64)
    with torch.no_grad():
        sicrama = ((sahte(xs + eps, s) - sahte(xs - eps, s)) / (2 * eps)).item()
    print(f"    x = 0.25 (x/s = 2.5, basamak sınırı)  sayısal türev {sicrama:.1f}  (= s / (2 eps))")
    # vekil: clamp(x, s*qmin, s*qmax) -> STE'nin türevi bunun gerçek türevidir
    vekil = lambda t: torch.clamp(t, -0.7, 0.7)
    ok2 = torch.autograd.gradcheck(vekil, (x,), eps=1e-6, atol=1e-4, raise_exception=False)
    xx2 = x.detach().clone().requires_grad_(); vekil(xx2).sum().backward()
    print(f"  gradcheck(kırpma vekili, x)          -> {ok2};  STE türevi = vekil türevi: {torch.equal(xx.grad, xx2.grad)}")
    # ölçeğe göre türev: gerçek (q) ile LSQ (q - x/s)
    print("  ölçeğe göre türev, x = 0.37, s = 0.1:")
    xs = torch.tensor([0.37], dtype=torch.float64)
    sv = torch.tensor([0.1], dtype=torch.float64, requires_grad=True)
    sahte(xs, sv).sum().backward()
    with torch.no_grad():
        say_s = ((sahte(xs, sv + eps) - sahte(xs, sv - eps)) / (2 * eps)).item()
    print(f"    sayısal d x_hat/ds = {say_s:.4f} (= q)   LSQ d x_hat/ds = {sv.grad.item():.4f} (= q - x/s)")
    ok3 = torch.autograd.gradcheck(lambda t: sahte(xs, t), (sv,), eps=1e-6, atol=1e-4, raise_exception=False)
    print(f"  gradcheck(sahte nicemleme, s)        -> {ok3}")


def bolum4():
    print("\n=== 4. STE neden yanlı: g(v) = (v - t)^2, t = 0.3, s = 0.25, kırpma yok ===")
    s, t = 0.25, 0.3
    Q = lambda v: s * np.round(v / s)
    g = lambda v: (v - t) ** 2
    def F_yum(x):
        """Yumuşatılmış kayıp E_u[g(Q(x+u))], u ~ U(-s/2, s/2): aralığı hücre sınırlarından
        (s(k+1/2)) parçala; her parçada g(Q) sabit; uzunluk x değer topla, s'ye böl (tam integral)."""
        a, b = x - s / 2, x + s / 2
        sinirlar = [a] + [s * (k + 0.5) for k in range(math.floor(a / s) - 2, math.ceil(b / s) + 2)
                          if a < s * (k + 0.5) < b] + [b]
        return sum((sag - sol) * g(Q(0.5 * (sol + sag))) for sol, sag in zip(sinirlar[:-1], sinirlar[1:])) / s
    print("     x     Q(x)   STE: g'(Q(x))   yumuşatılmış F'(x) (sayısal)   formül [g(Q(x+s/2))-g(Q(x-s/2))]/s   fark   ±s")
    en_buyuk = 0.0
    for x in (0.55, 0.45, 0.80, 0.70, -0.20, -0.30):
        ste = 2 * (Q(x) - t)
        h = 1e-4
        say = (F_yum(x + h) - F_yum(x - h)) / (2 * h)
        formul = (g(Q(x + s / 2)) - g(Q(x - s / 2))) / s
        d = x / s - np.round(x / s)
        tahmin = s * np.sign(d)
        en_buyuk = max(en_buyuk, abs((say - ste) - tahmin))
        print(f"  {x:6.2f}  {Q(x):6.2f}  {ste:12.4f}  {say:24.4f}  {formul:30.4f}  {say - ste:8.4f}  {tahmin:6.2f}")
    print(f"  fark = s * sign(x/s - round(x/s)) tahmininden en büyük sapma {en_buyuk:.1e} (eşik 1e-3) -> "
          f"{'GEÇTİ' if en_buyuk < 1e-3 else 'KALDI'}")


def bolum5():
    print("\n=== 5. Şekil: 0008_ste_lsq.png ===")
    s, qmax = 0.1, 7
    x = np.linspace(-1.0, 1.0, 4001)
    v = x / s
    r = np.round(v)
    ar = (r >= -qmax) & (r <= qmax)
    q = np.clip(r, -qmax, qmax)
    xh = s * q
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    ax[0].plot(x, x, "--", color="gray", lw=1, label="özdeşlik")
    ax[0].plot(x, xh, color="#1f5fbf", lw=1.6, label=r"$\hat x = s\,\mathrm{clamp}(\mathrm{round}(x/s))$")
    ax[0].set_title("İleri: sahte nicemleme (4 bit, s = 0,1)"); ax[0].legend(fontsize=8); ax[0].set_xlabel("x")
    ax[1].plot(x, np.zeros_like(x), color="#c2571a", lw=1.6, label="gerçek türev (h.h.y. 0)")
    ax[1].plot(x, ar.astype(float), color="#1a7f37", lw=1.6, label="STE türevi")
    ax[1].set_ylim(-0.2, 1.3); ax[1].set_title(r"Geri: $\partial \hat x/\partial x$"); ax[1].legend(fontsize=8); ax[1].set_xlabel("x")
    ax[2].plot(x, q, color="#c2571a", lw=1.4, label=r"gerçek: $q$")
    ax[2].plot(x, q - v * ar, color="#7a3fb5", lw=1.4, label="LSQ: q - x/s (aralıkta), q (dışında)")
    ax[2].set_title(r"Ölçek türevi $\partial \hat x/\partial s$"); ax[2].legend(fontsize=8); ax[2].set_xlabel("x")
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(CIKTI / "0008_ste_lsq.png", dpi=130)
    plt.close(fig)
    print("  yazıldı")


def bolum6():
    print("\n=== 6. Eğitimde BN katlama: eşdeğerlik denetimi ===")
    torch.manual_seed(TOHUM)
    blok = ConvBNReLU(8, 16, 3).to(CIHAZ)
    with torch.no_grad():
        blok.bn.weight.uniform_(0.5, 1.5); blok.bn.bias.uniform_(-0.2, 0.2)
        blok.bn.running_mean.uniform_(-0.5, 0.5); blok.bn.running_var.uniform_(0.5, 2.0)
    x = torch.randn(32, 8, 12, 12, device=CIHAZ)
    duz = copy.deepcopy(blok); kat = copy.deepcopy(blok)
    kat.wq = lambda w: w                                    # nicemleme yok: yalnız katlama formülü
    duz.train(); kat.train()
    f1 = (duz(x) - kat(x)).abs().max().item()
    f1b = (duz.bn.running_mean - kat.bn.running_mean).abs().max().item()
    duz.eval(); kat.eval()
    f2 = (duz(x) - kat(x)).abs().max().item()
    # dondurulmuş eğitim kipi = çıkarım kipi
    kat.train(); kat.bn_donuk = True
    f3 = (kat(x) - duz(x)).abs().max().item()
    # nicemli blok, çıkarım: tek conv (W_q katlanmış, sapma beta - gamma mu / sigma) ile aynı
    qb = copy.deepcopy(blok); qb.wq = AgirlikNicem(4, True, "minmax"); qb.eval()
    with torch.no_grad():
        k = qb.katsayi()
        wq = qb.wq(qb.conv.weight * k.view(-1, 1, 1, 1))
        tek = F.relu(F.conv2d(x, wq, qb.bn.bias - k * qb.bn.running_mean, 1, 1))
        f4 = (tek - qb(x)).abs().max().item()
        q_tam = wq / qb.wq.s
        tamsayi = (q_tam - q_tam.round()).abs().max().item() < 1e-4
    print(f"  eğitim kipi, katlama+düzeltme ile Conv+BN(train): en büyük fark {f1:.2e}; running_mean farkı {f1b:.2e}")
    print(f"  çıkarım kipi, katlanmış ile Conv+BN(eval):         en büyük fark {f2:.2e}")
    print(f"  BN dondurulmuş eğitim kipi ile Conv+BN(eval):      en büyük fark {f3:.2e}")
    print(f"  4 bit nicemli blok ile tek conv (W_q, b_kat):        en büyük fark {f4:.2e}; W_q/s tamsayı: {tamsayi}, "
          f"aralık [{int(q_tam.round().min())}, {int(q_tam.round().max())}]")
    tamam = max(f1, f2, f3, f4) < 1e-4
    print(f"  eşik 1e-4 -> {'GEÇTİ' if tamam else 'KALDI'}")


def kanal_orani(m):
    print("\n=== 8. Katlanmış ağırlıkta kanal aralığı oranı max_c(max|w|) / min_c(max|w|) ===")
    for i, b in enumerate(bloklar(m)):
        w = (b.conv.weight * b.katsayi().view(-1, 1, 1, 1)).detach()
        r = w.abs().amax(dim=(1, 2, 3))
        tur = "derinlik 3x3" if b.conv.groups > 1 else ("nokta 1x1" if b.conv.kernel_size[0] == 1 else "giriş 3x3")
        print(f"  blok {i:2d} {tur:<13s} kanal {r.numel():4d}  oran {(r.max() / r.min()).item():10.1f}")


def ptq_tablo(fp, xe, xt, yt):
    print("\n=== 9. PTQ (BN katlanmış, aktivasyon 8 bit, kalibrasyon 20 batch = 5000 görüntü) ===")
    sonuc = {}
    for ad, yontem, kb, wb in [("W8 kanal başına min-max", "minmax", True, 8),
                               ("W4 tensör başına min-max", "minmax", False, 4),
                               ("W4 kanal başına min-max", "minmax", True, 4),
                               ("W4 kanal başına MSE", "mse", True, 4)]:
        q = nicemli_kopya(fp, yontem, kb, wb)
        kalibre(q, xe)
        sonuc[ad] = dogruluk(q, xt, yt)
        print(f"  {ad:<28s} test doğruluğu {sonuc[ad]:6.2f}")
    return sonuc


def qat_calistir(fp, xe, ye, xt, yt, yontem, lr0, epoch=4, bn_ep=2, gozlem_ep=3, ad=""):
    q = nicemli_kopya(fp, yontem, True, 4)
    kalibre(q, xe)                                  # PTQ ilklendirmesi
    gozlemci(q, True)                               # QAT başında gözlemciler yeniden açık
    baslangic = dogruluk(q, xt, yt)
    print(f"  {ad:<28s} başlangıç (PTQ) test doğruluğu {baslangic:6.2f}")
    def olay(ep, m):
        if bn_ep is not None and ep == bn_ep:
            bn_dondur(m); print(f"  {ad:<28s} epoch {ep} sonu: BN istatistikleri donduruldu")
        if gozlem_ep is not None and ep == gozlem_ep:
            gozlemci(m, False); print(f"  {ad:<28s} epoch {ep} sonu: gözlemciler donduruldu")
    t0 = time.time()
    gecmis = egit(q, xe, ye, xt, yt, epoch, lr0, wd=0.0, olay=olay, ad=ad)
    print(f"  {ad:<28s} süre {time.time() - t0:.1f} s")
    return [baslangic] + gecmis, q


def pt2e_qat(fp, xe, ye, xt, yt, lr0, epoch=4):
    print("\n=== 11. PT2E QAT (torchao): 4 bit kanal başına ağırlık, 8 bit aktivasyon ===")
    import torchao
    from torchao.quantization.pt2e import (FakeQuantize, MovingAveragePerChannelMinMaxObserver,
                                           allow_exported_model_train_eval, disable_observer, enable_observer,
                                           move_exported_model_to_eval, move_exported_model_to_train)
    from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_qat_pt2e
    from torchao.quantization.pt2e.quantizer import QuantizationSpec
    from torchao.quantization.pt2e.quantizer.x86_inductor_quantizer import (
        X86InductorQuantizer, get_default_x86_inductor_quantization_config)
    print(f"  torchao {torchao.__version__}")
    temel = get_default_x86_inductor_quantization_config(is_qat=True)
    w4 = QuantizationSpec(dtype=torch.int8, quant_min=-7, quant_max=7, qscheme=torch.per_channel_symmetric,
                          ch_axis=0, is_dynamic=False,
                          observer_or_fake_quant_ctr=FakeQuantize.with_args(
                              observer=MovingAveragePerChannelMinMaxObserver, quant_min=-7, quant_max=7,
                              dtype=torch.int8, qscheme=torch.per_channel_symmetric, ch_axis=0))
    nicemleyici = X86InductorQuantizer().set_global(dataclasses.replace(temel, weight=w4))
    m = copy.deepcopy(fp)
    ornek = hazirla(xe[:B], False)
    ex = torch.export.export(m, (ornek,)).module()
    p = prepare_qat_pt2e(ex, nicemleyici)
    allow_exported_model_train_eval(p)
    sayim = {}
    for n in p.graph.nodes:
        if n.op == "call_module" and n.target.startswith("activation_post_process"):
            sayim["sahte nicemleme düğümü"] = sayim.get("sahte nicemleme düğümü", 0) + 1
        if n.op == "call_function" and n.target == torch.ops.aten.batch_norm.default:
            sayim["batch_norm (eğitim)"] = sayim.get("batch_norm (eğitim)", 0) + 1
    print(f"  hazırlanan graf: {sayim}")
    bn_donuk = [False]

    def bn_dugum_dondur(g):
        for n in g.graph.nodes:
            if n.op == "call_function" and n.target == torch.ops.aten.batch_norm.default:
                a = list(n.args); a[5] = False; n.args = tuple(a)
        g.recompile()

    adim_ep = xe.shape[0] // B
    toplam = epoch * adim_ep
    opt = torch.optim.SGD(p.parameters(), lr=lr0, momentum=0.9, nesterov=True, weight_decay=0.0)
    gen = torch.Generator(device=CIHAZ); gen.manual_seed(TOHUM + 1)

    gozlem_acik = [True]

    def deg(model):
        """Test doğruluğu; gözlemciler ölçüm boyunca kapalı (test verisi aralığa sızmasın)."""
        move_exported_model_to_eval(model)
        model.apply(disable_observer)
        dogru = 0
        with torch.no_grad():
            for k in range(0, xt.shape[0], B):
                dogru += (model(hazirla(xt[k:k + B], False)).argmax(1) == yt[k:k + B]).sum().item()
        if gozlem_acik[0]:
            model.apply(enable_observer)
        return 100.0 * dogru / xt.shape[0]

    # PTQ ilklendirmesi: çıkarım kipinde 20 eğitim batch'i, gözlemciler açık (bölüm 9 ile aynı)
    move_exported_model_to_eval(p)
    with torch.no_grad():
        for k in range(min(20, xe.shape[0] // B)):
            p(hazirla(xe[k * B:(k + 1) * B], False))
    gecmis = [deg(p)]
    print(f"  {'PT2E QAT':<28s} başlangıç (PTQ) test doğruluğu {gecmis[0]:6.2f}")
    t = 0
    t0 = time.time()
    for ep in range(epoch):
        move_exported_model_to_train(p)
        if bn_donuk[0]:
            bn_dugum_dondur(p)
        sira = torch.randperm(xe.shape[0], device=CIHAZ, generator=gen)
        for k in range(adim_ep):
            lr = 0.5 * lr0 * (1 + math.cos(math.pi * t / toplam))
            for g in opt.param_groups:
                g["lr"] = lr
            idx = sira[k * B:(k + 1) * B]
            kayip = F.cross_entropy(p(hazirla(xe[idx], True, gen)), ye[idx])
            opt.zero_grad(set_to_none=True); kayip.backward(); opt.step()
            t += 1
        if ep + 1 == 2:
            bn_donuk[0] = True; print("  PT2E: epoch 2 sonu: batch_norm düğümleri eğitim=False (BN donduruldu)")
        if ep + 1 == 3:
            gozlem_acik[0] = False
            p.apply(disable_observer); print("  PT2E: epoch 3 sonu: disable_observer")
        gecmis.append(deg(p))
        print(f"  {'PT2E QAT':<28s} epoch {ep + 1:2d}/{epoch}  son kayıp {kayip.item():.4f}  test doğruluğu {gecmis[-1]:6.2f}")
    print(f"  süre {time.time() - t0:.1f} s")
    move_exported_model_to_eval(p)
    c = convert_pt2e(p)
    hedefler = {}
    for n in c.graph.nodes:
        if n.op == "call_function":
            ad = str(n.target).split(".")[-2] if "quantized_decomposed" in str(n.target) else None
            if ad:
                hedefler[ad] = hedefler.get(ad, 0) + 1
    print(f"  convert_pt2e sonrası Q/DQ işlemleri: {hedefler}")
    with torch.no_grad():
        xb = hazirla(xt[:B], False)
        fark = (c(xb) - p(xb)).abs().max().item()
    with torch.no_grad():
        acc_c = 100.0 * sum((c(hazirla(xt[k:k + B], False)).argmax(1) == yt[k:k + B]).sum().item()
                            for k in range(0, xt.shape[0], B)) / xt.shape[0]
    print(f"  dönüştürülmüş model test doğruluğu {acc_c:6.2f}; sahte nicemlemeli modelle logit farkı {fark:.2e}")
    return gecmis, acc_c


def main():
    t_bas = time.time()
    print(f"torch {torch.__version__}, GPU {torch.cuda.get_device_name(0)}, tohum {TOHUM}")
    bolum1(); bolum2(); bolum3(); bolum4(); bolum5(); bolum6()

    print("\n=== 7. CIFAR-10 ve FP32 eğitim ===")
    torch.backends.cudnn.benchmark = True
    xe, ye, xt, yt = cifar_yukle()
    print(f"  eğitim {tuple(xe.shape)}, test {tuple(xt.shape)}")
    torch.manual_seed(TOHUM)
    fp = KucukAg().to(CIHAZ)
    print(f"  parametre sayısı {sum(p.numel() for p in fp.parameters()):,}")
    LR_FP = 0.1
    t0 = time.time()
    gecmis_fp = egit(fp, xe, ye, xt, yt, epoch=20, lr0=LR_FP, isinma=1, ad="FP32")
    print(f"  FP32 süre {time.time() - t0:.1f} s")
    acc_fp = gecmis_fp[-1]

    kanal_orani(fp)
    ptq = ptq_tablo(fp, xe, xt, yt)

    print("\n=== 10. QAT (W4 kanal başına + A8), PTQ ile ilklendirilmiş, 4 epoch, kosinüs ===")
    kos = {}
    for ad, yontem, lr in [("QAT STE lr=1e-3 (%1)", "minmax", 1e-3),
                           ("QAT STE lr=1e-2 (%10)", "minmax", 1e-2),
                           ("QAT STE lr=1e-4 (%0,1)", "minmax", 1e-4),
                           ("QAT LSQ lr=1e-3 (%1)", "lsq", 1e-3)]:
        torch.manual_seed(TOHUM)
        kos[ad], _ = qat_calistir(fp, xe, ye, xt, yt, yontem, lr, ad=ad)
    torch.manual_seed(TOHUM)
    kos["QAT STE, dondurma yok"], _ = qat_calistir(fp, xe, ye, xt, yt, "minmax", 1e-3, bn_ep=None, gozlem_ep=None,
                                                   ad="QAT STE, dondurma yok")

    torch.manual_seed(TOHUM)
    pt2e_gecmis, pt2e_son = pt2e_qat(fp, xe, ye, xt, yt, 1e-3)

    print("\n=== 12. Özet (test: 10 000 görüntü) ===")
    se = lambda p: 100 * math.sqrt((p / 100) * (1 - p / 100) / 10000)
    ptq_en = max(v for k, v in ptq.items() if k.startswith("W4"))
    print(f"  {'yöntem':<30s} {'doğruluk':>9s} {'FP32 farkı':>11s} {'std. hata':>10s}")
    print(f"  {'FP32':<30s} {acc_fp:9.2f} {0.0:11.2f} {se(acc_fp):10.2f}")
    for k, v in ptq.items():
        print(f"  {'PTQ ' + k:<30s} {v:9.2f} {v - acc_fp:11.2f} {se(v):10.2f}")
    for k, g in kos.items():
        print(f"  {k:<30s} {g[-1]:9.2f} {g[-1] - acc_fp:11.2f} {se(g[-1]):10.2f}")
    print(f"  {'PT2E QAT (dönüştürülmüş)':<30s} {pt2e_son:9.2f} {pt2e_son - acc_fp:11.2f} {se(pt2e_son):10.2f}")
    en_iyi_ad = max(kos, key=lambda k: kos[k][-1])
    fark = kos[en_iyi_ad][-1] - ptq_en
    se_fark = math.sqrt(se(kos[en_iyi_ad][-1]) ** 2 + se(ptq_en) ** 2)
    print(f"  en iyi W4 PTQ {ptq_en:.2f} -> en iyi QAT ({en_iyi_ad}) {kos[en_iyi_ad][-1]:.2f}: "
          f"fark {fark:+.2f} puan, farkın std. hatası (bağımsız varsayımıyla) {se_fark:.2f}")

    fig, ax = plt.subplots(figsize=(8, 4.4))
    ep = np.arange(0, 5)
    renk = ["#1f5fbf", "#c2571a", "#7a8590", "#7a3fb5", "#1a7f37"]
    for (k, g), r in zip(kos.items(), renk):
        ax.plot(ep, g, "o-", color=r, label=k)
    ax.plot(ep, pt2e_gecmis, "s--", color="black", label="PT2E QAT (torchao)")
    ax.axhline(acc_fp, color="black", lw=1, ls=":", label=f"FP32 {acc_fp:.2f}")
    ax.axhline(ptq["W4 kanal başına MSE"], color="#c2571a", lw=1, ls=":", label="PTQ W4 kanal başına MSE")
    ax.set_xlabel("QAT epoch (0 = PTQ başlangıcı)"); ax.set_ylabel("test doğruluğu (%)")
    ax.set_xticks(ep); ax.grid(alpha=0.3); ax.legend(fontsize=7, loc="lower right")
    lo = min(min(min(g) for g in kos.values()), min(pt2e_gecmis))
    ax.set_ylim(max(0, lo - 3), acc_fp + 2)
    fig.tight_layout(); fig.savefig(CIKTI / "0008_qat_egri.png", dpi=130); plt.close(fig)
    print("  şekil yazıldı: 0008_qat_egri.png")
    print(f"\ntoplam süre {time.time() - t_bas:.0f} s, tepe GPU belleği {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB")


if __name__ == "__main__":
    main()
