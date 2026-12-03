"""Ders 0024 — ControlNet ile koşullu kontrol.

Bölümler:
  1. Elle örnek (CPU, float64): iki sıfır evrişimli ControlNet bloğu (denklem (2)), gradyanın sıfır
     olmadığının sayısal doğrulaması; 1x1 sıfır evrişimin gradyan biçimleri.
  2. Taban: Ders 0014'ün sınıf koşullu DDPM U-Net'i (Ders 0009 gövdesi) dondurulur; ControlNet
     (eğitilebilir kodlayıcı kopyası + kenar kodlayıcı + 8 sıfır evrişim) eklenir. Başlangıçta çıktının
     değişmediğinin testi (sıfır ilkleme ve Gauss ilkleme), parametre sayıları.
  3. Eğitim: kenar haritası koşulu, etiketin %50'si boşaltılır (makale §3.3). Her kontrol noktasında
     koşulu izleme (kenar F1) ve görüntü kalitesi; gradyan normları (adım 0, 1, 2); ani yakınsama.
  4. Ablasyonlar: etiket boşaltma yok (%0), sıfır yerine Gauss ilkleme.
  5. Koşul ölçeği taraması ve iki koşulun toplanması (makale §3.4).
  6. Diffusers: Stable Diffusion 1.5 + sd-controlnet-canny çıkarımı, koşul ölçeği taraması;
     from_unet ile başlangıç eşitliği.
  7. Şekiller.

Çalıştırma (GPU kuralı):
  python araclar/gpu_calistir.py asama-5/.venv-gpu/Scripts/python.exe -X utf8 asama-6/kod/0024_controlnet.py > asama-6/kod/cikti/0024_cikti.txt
Ders 0009'dan UNet, takvim, sınıflandırıcı; Ders 0014'ten sınıf koşullu taban ağırlıkları içe aktarılır.
"""
import copy
import importlib.util
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

KOK = Path(__file__).resolve().parent
CIKTI = KOK / "cikti"
CIKTI.mkdir(exist_ok=True)
VERI = KOK.parent / "veri"
OPENCV = KOK.parent.parent / "asama-4" / "veri" / "opencv"
sys.stdout.reconfigure(encoding="utf-8")
T0 = time.time()
CIHAZ = "cuda" if torch.cuda.is_available() else "cpu"
NULL = 10                                      # boş etiket (Ders 0014)
ADIM = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
BATCH, LR = 128, 3e-4
DIFFUSERS = not (len(sys.argv) > 2 and sys.argv[2] == "yok")


def yukle(ad, dosya):
    s = importlib.util.spec_from_file_location(ad, KOK / dosya)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


d9 = yukle("d9", "0009_ddpm_unet.py")


def baslik(s):
    print("\n" + "=" * 70 + f"\n{s}\n" + "=" * 70)


# ====================================================================== 1. elle örnek
def elle():
    baslik("1. Elle örnek (CPU, float64): y_c = F(x) + Z2(F_c(x + Z1(c))), skaler blok")
    f64 = torch.float64
    w, wc = 2.0, 2.0                          # kilitli blok F(x) = w x; kopya F_c(x) = wc x (kopya, aynı ağırlık)
    x, c, hedef, lr = 1.5, 0.8, 4.0, 0.1
    P = {k: torch.tensor(v, dtype=f64, requires_grad=True) for k, v in dict(a=0.0, b1=0.0, b=0.0, b2=0.0, wc=wc).items()}

    def ileri(P):
        z1 = P["a"] * c + P["b1"]                          # Z1(c): ağırlık a, sapma b1
        fc = P["wc"] * (x + z1)                            # F_c(x + Z1(c))
        return w * x + P["b"] * fc + P["b2"]               # F(x) + Z2(fc): ağırlık b, sapma b2

    for adim in range(3):
        y = ileri(P)
        L = (y - hedef) ** 2
        g = torch.autograd.grad(L, list(P.values()))
        print(f"adım {adim}: y_c = {y.item():.4f}  L = {L.item():.4f}  dL/dy = {2 * (y.item() - hedef):.4f}")
        print("  " + "  ".join(f"dL/d{k} = {gi.item():.4f}" for k, gi in zip(P, g)))
        with torch.no_grad():
            for (k, p), gi in zip(P.items(), g):
                p -= lr * gi
        print("  güncelleme sonrası: " + "  ".join(f"{k} = {p.item():.4f}" for k, p in P.items()))
    print("(y = F(x) = w x = %.4f: adım 0'da y_c = y; kopya ağırlığı wc ve girdi sıfır evrişimi a, b1 ilk adımda gradyan almaz)" % (w * x))

    print("\n1x1 sıfır evrişim: y = W x + b, W = 0 (C_çıkış x C_giriş), x (C_giriş,), g = dL/dy")
    torch.manual_seed(0)
    Cg, Cc = 3, 2
    W = torch.zeros(Cc, Cg, dtype=f64, requires_grad=True)
    b = torch.zeros(Cc, dtype=f64, requires_grad=True)
    xg = torch.randn(Cg, dtype=f64, requires_grad=True)
    gy = torch.randn(Cc, dtype=f64)
    y = W @ xg + b
    (gy @ y).backward()
    print(f"x = {np.round(xg.detach().numpy(), 4)}   g = {np.round(gy.numpy(), 4)}")
    print(f"dL/dW = g x^T  (autograd - elle) en büyük fark: {(W.grad - torch.outer(gy, xg.detach())).abs().max().item():.2e}")
    print(f"dL/db = g      (autograd - elle) en büyük fark: {(b.grad - gy).abs().max().item():.2e}")
    print(f"dL/dx = W^T g = 0: |dL/dx| en büyük = {xg.grad.abs().max().item():.2e}")
    with torch.no_grad():
        W -= 0.1 * W.grad
    xg.grad = None
    (gy @ (W @ xg + b)).backward()
    print(f"bir SGD adımından sonra (lr 0.1): W = -0.1 g x^T, dL/dx = W^T g = {np.round(xg.grad.numpy(), 4)}  (sıfır değil)")
    print(f"  elle: -0.1 (g.g) x = {np.round(-0.1 * float(gy @ gy) * xg.detach().numpy(), 4)}")


# ====================================================================== taban ve kenar
def kenar(x01, esik=0.25):
    """Sobel gradyan büyüklüğü > eşik. x01: (B,1,H,W) [0,1]. Çıktı {0,1} (B,1,H,W). Canny'nin (Gauss, Sobel, ince,
    histerezis) ilk iki adımı; 28x28'de ince-leştirme ve histerezis gereksiz."""
    kx = torch.tensor([[-1.0, 0, 1], [-2, 0, 2], [-1, 0, 1]], device=x01.device) / 8
    gx = F.conv2d(x01, kx[None, None], padding=1)
    gy = F.conv2d(x01, kx.t()[None, None], padding=1)
    return (torch.sqrt(gx ** 2 + gy ** 2) > esik).float()


def kenar_f1(a, b):
    """Örnek başına F1, 1 piksel hoşgörü (3x3 genişletme); ortalama. a, b: (B,1,H,W) {0,1}."""
    da, db = F.max_pool2d(a, 3, 1, 1), F.max_pool2d(b, 3, 1, 1)
    p = (a * db).sum((1, 2, 3)) / a.sum((1, 2, 3)).clamp(min=1)
    r = (b * da).sum((1, 2, 3)) / b.sum((1, 2, 3)).clamp(min=1)
    return (2 * p * r / (p + r).clamp(min=1e-8)).mean().item()


def gom(m, t, y):
    """Zaman ve etiket gömmesi (Ders 0009 UNet.forward'un ilk satırları)."""
    e = m.zaman_mlp(d9.zaman_gommesi(t, m.d_sin))
    if m.etiket is not None and y is not None:
        e = e + m.etiket(y)
    return e


def kodlayici(m, h, e):
    """UNet'in kodlayıcısı ve orta bloğu: (orta çıktı, atlama listesi). Ders 0009 forward'unun aynısı."""
    atl = []
    for blok in m.asagi:
        if isinstance(blok, nn.ModuleList):
            h = blok[1](blok[0](h, e))
            atl.append(h)
        else:
            h = blok(h)
    h = m.orta[2](m.orta[1](m.orta[0](h, e)), e)
    return h, atl


def cozucu(m, h, atl, e):
    atl = list(atl)
    for blok in m.yukari:
        if isinstance(blok, nn.ModuleList):
            h = blok[1](blok[0](torch.cat([h, atl.pop()], dim=1), e))
        else:
            h = blok(h)
    return m.cikis(h)


def ileri_taban(m, x, t, y, ek_atl=None, ek_orta=None):
    """Taban ağın ileri geçişi; ControlNet çıktıları atlama bağlantılarına ve orta bloğa EKLENİR (makale §3.2)."""
    e = gom(m, t, y)
    with torch.no_grad():
        h, atl = kodlayici(m, m.giris(x), e)
    if ek_atl is not None:
        atl = [a + r for a, r in zip(atl, ek_atl)]
        h = h + ek_orta
    return cozucu(m, h, atl, e)


def sifir_conv(c_gir, c_cik, sifir=True):
    z = nn.Conv2d(c_gir, c_cik, 1)
    if sifir:
        nn.init.zeros_(z.weight)
        nn.init.zeros_(z.bias)
    else:
        nn.init.normal_(z.weight, std=0.1)
        nn.init.zeros_(z.bias)
    return z


class Denetim(nn.Module):
    """ControlNet: taban kodlayıcısının eğitilebilir kopyası + kenar kodlayıcı E + sıfır evrişimler.
    Denklem (2): y_c = F(x) + Z2(F_c(x + Z1(E(c)))); her atlama çıktısı ve orta blok için ayrı Z2."""

    def __init__(self, taban, sifir=True):
        super().__init__()
        self.kopya = copy.deepcopy(taban)                  # kopya zaman ve etiket gömmesini de taşır; hepsi eğitilir
        for p in self.kopya.parameters():
            p.requires_grad_(True)
        self.kopya.yukari = nn.ModuleList()                # kod çözücü kopyalanmaz (makale: yalnız kodlayıcı + orta)
        self.kopya.cikis = nn.Identity()
        c0 = self.kopya.giris.out_channels
        self.E = nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.SiLU(), nn.Conv2d(16, 32, 3, padding=1), nn.SiLU(),
                               nn.Conv2d(32, c0, 3, padding=1), nn.SiLU())          # Gauss (varsayılan) ilkleme
        self.z_giris = sifir_conv(c0, c0, sifir)           # Z1
        cih = self.kopya.giris.weight.device
        with torch.no_grad():
            h, atl = kodlayici(self.kopya, self.kopya.giris(torch.zeros(1, 1, 28, 28, device=cih)),
                               torch.zeros(1, self.kopya.zaman_mlp[-1].out_features, device=cih))
        self.z_atla = nn.ModuleList([sifir_conv(a.shape[1], a.shape[1], sifir) for a in atl])   # Z2, 6 atlama
        self.z_orta = sifir_conv(h.shape[1], h.shape[1], sifir)                                  # Z2, orta blok

    def forward(self, x, t, y, hint):
        e = gom(self.kopya, t, y)
        h = self.kopya.giris(x) + self.z_giris(self.E(hint))
        h, atl = kodlayici(self.kopya, h, e)
        return [z(a) for z, a in zip(self.z_atla, atl)], self.z_orta(h)

    def gruplar(self):
        return {"Z2 (atlama + orta)": list(self.z_atla.parameters()) + list(self.z_orta.parameters()),
                "Z1 (girdi)": list(self.z_giris.parameters()),
                "E (kenar kodlayıcı)": list(self.E.parameters()),
                "kopya (kodlayıcı)": [p for p in self.kopya.parameters() if p.requires_grad]}


def eps_denetimli(taban, dn, x, t, y, kosullar):
    """kosullar: [(hint, ağırlık), ...]; birden çok ControlNet çıktısı toplanır (makale §3.4)."""
    ek_atl, ek_orta = None, None
    if dn is not None:
        for hint, w in kosullar:
            if w == 0:
                continue
            a, o = dn(x, t, y, hint)
            a = [w * r for r in a]
            ek_atl = a if ek_atl is None else [p + q for p, q in zip(ek_atl, a)]
            ek_orta = w * o if ek_orta is None else ek_orta + w * o
    return ileri_taban(taban, x, t, y, ek_atl, ek_orta)


_, _ALFA, ABAR = d9.takvim(1000)
ABAR_L = ABAR.tolist()
ABAR_F = ABAR.float().to(CIHAZ)


@torch.no_grad()
def uret(taban, dn, xT, y, kosullar, S=20):
    """DDIM (eta = 0, Ders 0012, makale (12)), S adım. x_T: (n,1,28,28); y: etiketler (NULL = boş)."""
    x = xT.clone()
    n = len(x)
    ts = list(range(1000, 0, -1000 // S))
    for i, t in enumerate(ts):
        tp = ts[i + 1] if i + 1 < len(ts) else 0
        at, ap = ABAR_L[t - 1], (ABAR_L[tp - 1] if tp > 0 else 1.0)
        tt = torch.full((n,), t, device=x.device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(CIHAZ == "cuda")):
            e = eps_denetimli(taban, dn, x, tt, y, kosullar).float()
        x0 = (x - math.sqrt(1 - at) * e) / math.sqrt(at)
        x = math.sqrt(ap) * x0 + math.sqrt(1 - ap) * e
    return x


def to01(x):
    return ((x.clamp(-1, 1) + 1) / 2).float()


# ====================================================================== deney düzeni
def veri_hazirla():
    import torchvision
    tr = torchvision.datasets.MNIST(root=str(VERI), train=True, download=True)
    te = torchvision.datasets.MNIST(root=str(VERI), train=False, download=True)
    X = (tr.data.float() / 255).unsqueeze(1).to(CIHAZ)                  # [0, 1]
    Xte = (te.data.float() / 255).unsqueeze(1).to(CIHAZ)
    return X, tr.targets.to(CIHAZ), Xte, te.targets.to(CIHAZ)


def taban_yukle():
    kayit = torch.load(CIKTI / "0014_kosullu.pt", map_location=CIHAZ, weights_only=False)
    m = d9.UNet(**kayit["ayar"]).to(CIHAZ)
    m.load_state_dict(kayit["durum"])
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def degerlendir(taban, dn, Xte, Yte, n, etiketli, olcek=1.0, S=20, tohum=123):
    """n test görüntüsünün kenar haritasından üretir. Döndürür (eşleşen F1, eşleşmeyen F1, sınıf doğruluğu, tanınırlık)."""
    g = torch.Generator(device=CIHAZ).manual_seed(tohum)
    xT = torch.randn(n, 1, 28, 28, device=CIHAZ, generator=g)
    hint = kenar(Xte[:n])
    y = Yte[:n] if etiketli else torch.full((n,), NULL, device=CIHAZ)
    x = to01(uret(taban, dn, xT, y, [(hint, olcek)], S))
    kg = kenar(x)
    f1 = kenar_f1(kg, hint)
    f1_es = kenar_f1(kg, hint.roll(1, 0))                              # başka örneğin kenarı: şans düzeyi
    with torch.no_grad():
        p = F.softmax(SNF(x), 1)
    return f1, f1_es, (p.argmax(1) == Yte[:n]).float().mean().item(), p.max(1).values.mean().item()


def egit(taban, ad, X, Y, Xte, Yte, adim, p_dus, sifir=True, tohum=0, kontrol=(), izle_grad=False):
    torch.manual_seed(tohum)
    dn = Denetim(taban, sifir).to(CIHAZ)
    opt = torch.optim.Adam([p for p in dn.parameters() if p.requires_grad], lr=LR)
    g = torch.Generator(device=CIHAZ).manual_seed(tohum)
    gunluk = []
    t0 = time.time()
    for i in range(adim + 1):
        if i in kontrol:
            f1, f1e, dog, tan = degerlendir(taban, dn, Xte, Yte, 256, etiketli=False)
            gunluk.append((i, f1, f1e, dog, tan))
            print(f"  [{ad}] adım {i:5d}: etiketsiz kenar F1 = {f1:.4f} (şans {f1e:.4f})  sınıf doğruluğu = {dog:.4f}  tanınırlık = {tan:.4f}  [{time.time() - t0:.0f} s]")
        if i == adim:
            break
        j = torch.randint(0, len(X), (BATCH,), device=CIHAZ, generator=g)
        x0, y = X[j], Y[j]
        hint = kenar(x0)
        dus = torch.rand(BATCH, device=CIHAZ, generator=g) < p_dus
        y = torch.where(dus, torch.full_like(y, NULL), y)
        t = torch.randint(1, 1001, (BATCH,), device=CIHAZ, generator=g)
        eps = torch.randn(x0.shape, device=CIHAZ, generator=g)
        a = ABAR_F[t - 1][:, None, None, None]
        xt = a.sqrt() * (2 * x0 - 1) + (1 - a).sqrt() * eps
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(CIHAZ == "cuda")):
            tah = eps_denetimli(taban, dn, xt, t, y, [(hint, 1.0)])
        kayip = F.mse_loss(tah.float(), eps)                           # makale (5)
        opt.zero_grad(set_to_none=True)
        kayip.backward()
        if izle_grad and i < 3:
            print(f"  [{ad}] adım {i}: kayıp {kayip.item():.4f}; gradyan normu: " + "; ".join(
                f"{k} {math.sqrt(sum((p.grad.float() ** 2).sum().item() for p in ps if p.grad is not None)):.3e}" for k, ps in dn.gruplar().items()))
        opt.step()
    return dn, gunluk, time.time() - t0


def parametre(ps):
    return sum(p.numel() for p in ps)


# ====================================================================== diffusers
def canny_f1(a, b, tol=2):
    import cv2
    k = np.ones((2 * tol + 1, 2 * tol + 1), np.uint8)
    da, db = cv2.dilate(a, k), cv2.dilate(b, k)
    p = ((a > 0) & (db > 0)).sum() / max((a > 0).sum(), 1)
    r = ((b > 0) & (da > 0)).sum() / max((b > 0).sum(), 1)
    return float(2 * p * r / max(p + r, 1e-8))


def diffusers_bolumu():
    import cv2
    from PIL import Image
    from diffusers import ControlNetModel, DDIMScheduler, StableDiffusionControlNetPipeline
    baslik("6. Diffusers: Stable Diffusion 1.5 + lllyasviel/sd-controlnet-canny (512x512, fp16)")
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    cn = ControlNetModel.from_pretrained("lllyasviel/sd-controlnet-canny", torch_dtype=torch.float16)
    pipe = StableDiffusionControlNetPipeline.from_pretrained(
        "stable-diffusion-v1-5/stable-diffusion-v1-5", controlnet=cn, torch_dtype=torch.float16, variant="fp16",
        safety_checker=None, requires_safety_checker=False).to(CIHAZ)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)
    print(f"yükleme süresi {time.time() - t0:.1f} s")
    nu, nc = parametre(pipe.unet.parameters()), parametre(cn.parameters())
    print(f"UNet parametresi {nu / 1e6:.1f} M; ControlNet parametresi {nc / 1e6:.1f} M (oran {nc / nu:.3f})")

    sifirlar = [(k, v) for k, v in cn.state_dict().items() if k.startswith(("controlnet_down_blocks", "controlnet_mid_block")) and k.endswith("weight")]
    print(f"eğitilmiş ControlNet'te {len(sifirlar)} sıfır evrişim (12 atlama + 1 orta): çekirdek {tuple(sifirlar[0][1].shape[2:])}; "
          f"|W| en küçük satır normu {min(v.float().abs().max().item() for _, v in sifirlar):.4f}, hepsi sıfırdan farklı: {all(v.abs().max() > 0 for _, v in sifirlar)}")
    print(f"  kondisyon kodlayıcının son evrişimi (Z1 görevi) en büyük |W| = {cn.controlnet_cond_embedding.conv_out.weight.abs().max().item():.4f}")

    # --- başlangıç eşitliği: from_unet (ControlNet'in tazelendiği hâl)
    torch.manual_seed(0)
    cn0 = ControlNetModel.from_unet(pipe.unet).to(CIHAZ, torch.float16)
    print(f"from_unet: kondisyon kodlayıcının son evrişimi en büyük |W| = {cn0.controlnet_cond_embedding.conv_out.weight.abs().max().item():.1f}; "
          f"13 sıfır evrişimin en büyük |W| = {max(v.abs().max().item() for k, v in cn0.state_dict().items() if k.startswith(('controlnet_down_blocks', 'controlnet_mid_block')) and k.endswith('weight')):.1f}")
    z = torch.randn(1, 4, 64, 64, device=CIHAZ, dtype=torch.float16)
    emb = pipe.encode_prompt("a building", CIHAZ, 1, False)[0]
    cond = torch.rand(1, 3, 512, 512, device=CIHAZ, dtype=torch.float16)
    tt = torch.tensor([500], device=CIHAZ)
    with torch.no_grad():
        dr, mr = cn0(z, tt, encoder_hidden_states=emb, controlnet_cond=cond, return_dict=False)
        e0 = pipe.unet(z, tt, encoder_hidden_states=emb).sample
        e1 = pipe.unet(z, tt, encoder_hidden_states=emb, down_block_additional_residuals=dr, mid_block_additional_residual=mr).sample
    print(f"from_unet ControlNet: 12 atlama + orta artığın en büyük |değeri| = {max([r.abs().max().item() for r in dr] + [mr.abs().max().item()]):.1f}; "
          f"UNet çıktısı artıklı ve artıksız en büyük fark = {(e1 - e0).abs().max().item():.1f}")
    del cn0, dr, mr, e0, e1
    torch.cuda.empty_cache()

    # --- çıkarım
    im = cv2.imread(str(OPENCV / "building.jpg"))
    h, w = im.shape[:2]
    s = min(h, w)
    im = im[(h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s]
    im = cv2.resize(im, (512, 512), interpolation=cv2.INTER_AREA)
    canny = cv2.Canny(im, 100, 200)
    kanny_pil = Image.fromarray(np.stack([canny] * 3, 2))
    print(f"kaynak: asama-4/veri/opencv/building.jpg, orta kare kırpma, 512x512; Canny(100, 200): kenar oranı {(canny > 0).mean():.4f}")
    istem, neg = "a building, high quality, detailed", "low quality, blurry"
    sonuc = {}
    for ad, ist, olcek, gs in [("s = 0.0", istem, 0.0, 7.5), ("s = 0.5", istem, 0.5, 7.5), ("s = 1.0", istem, 1.0, 7.5),
                               ("s = 1.5", istem, 1.5, 7.5), ("istemsiz, s = 1.0", "", 1.0, 7.5), ("istemsiz, s = 1.0, w/o CFG", "", 1.0, 1.0)]:
        gen = torch.Generator(device=CIHAZ).manual_seed(0)
        tt0 = time.time()
        out = pipe(ist, image=kanny_pil, num_inference_steps=20, guidance_scale=gs, controlnet_conditioning_scale=olcek,
                   negative_prompt=neg if ist else None, generator=gen).images[0]
        torch.cuda.synchronize()
        sure = time.time() - tt0
        arr = np.array(out)
        f1 = canny_f1(cv2.Canny(cv2.cvtColor(arr, cv2.COLOR_RGB2BGR), 100, 200), canny)
        sonuc[ad] = (arr, f1)
        print(f"  {ad:28s} guidance {gs}: Canny F1 (2 piksel hoşgörü) = {f1:.4f}  süre {sure:.1f} s")
    print(f"tepe GPU belleği {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GB")
    fig, ax = plt.subplots(1, 7, figsize=(21, 3.6))
    ax[0].imshow(canny, cmap="gray")
    ax[0].set_title("koşul: Canny")
    for a_, (ad, (arr, f1)) in zip(ax[1:], sonuc.items()):
        a_.imshow(arr)
        a_.set_title(f"{ad}\nF1 {f1:.3f}", fontsize=9)
    for a_ in ax:
        a_.axis("off")
    fig.tight_layout()
    fig.savefig(CIKTI / "0024_canny_tarama.png", dpi=110)
    plt.close(fig)
    del pipe, cn
    torch.cuda.empty_cache()


# ====================================================================== ana akış
def main():
    global SNF
    elle()
    X, Y, Xte, Yte = veri_hazirla()
    taban = taban_yukle()
    sk = torch.load(d9.SINIFLANDIRICI, map_location=CIHAZ, weights_only=False)
    SNF = d9.Siniflandirici().to(CIHAZ)
    SNF.load_state_dict(sk["durum"])
    SNF.eval()

    baslik("2. Taban ve ControlNet: yapı, başlangıç eşitliği")
    kenar_orani = kenar(Xte[:2000]).mean().item()
    print(f"kenar haritası: Sobel büyüklüğü > 0.25; MNIST test ilk 2000'de kenar pikseli oranı {kenar_orani:.4f}")
    dn_s = Denetim(taban, True).to(CIHAZ)
    dn_g = Denetim(taban, False).to(CIHAZ)
    nt = parametre(taban.parameters())
    gr = dn_s.gruplar()
    print(f"taban (Ders 0014) parametresi {nt:,} (dondurulmuş)")
    print("ControlNet parametresi: " + "; ".join(f"{k} {parametre(v):,}" for k, v in gr.items()) +
          f"; toplam eğitilebilir {parametre(dn_s.parameters()):,} (tabanın {parametre(dn_s.parameters()) / nt:.3f} katı)")
    print(f"sıfır evrişim sayısı: {1 + len(dn_s.z_atla) + 1} (Z1: 1; Z2: {len(dn_s.z_atla)} atlama + 1 orta)")
    torch.manual_seed(1)
    xr = torch.randn(16, 1, 28, 28, device=CIHAZ)
    tr_ = torch.randint(1, 1001, (16,), device=CIHAZ)
    yr = torch.randint(0, 11, (16,), device=CIHAZ)
    hr = (torch.rand(16, 1, 28, 28, device=CIHAZ) > 0.7).float()
    with torch.no_grad():
        e_taban = taban(xr, tr_, yr)
        e_oz = ileri_taban(taban, xr, tr_, yr)
        e_s = eps_denetimli(taban, dn_s, xr, tr_, yr, [(hr, 1.0)])
        e_g = eps_denetimli(taban, dn_g, xr, tr_, yr, [(hr, 1.0)])
    print(f"taban(x) ile ileri_taban(x) (artıksız) en büyük fark: {(e_taban - e_oz).abs().max().item():.2e}")
    print(f"sıfır ilklemeli ControlNet, rastgele koşul c (16 örnek): en büyük |eps_c - eps| = {(e_s - e_taban).abs().max().item():.2e}")
    print(f"Gauss ilklemeli (std 0.1)  ControlNet, aynı koşul:        en büyük |eps_c - eps| = {(e_g - e_taban).abs().max().item():.2e}; "
          f"ortalama |fark|/ortalama |eps| = {(e_g - e_taban).abs().mean().item() / e_taban.abs().mean().item():.3f}")
    del dn_s, dn_g

    # taban başarımı (koşulsuz, etiketsiz): ControlNet olmadan kenar F1 = şans
    f1_t, f1e_t, dog_t, tan_t = degerlendir(taban, None, Xte, Yte, 1000, etiketli=False)
    f1_te, f1e_te, dog_te, tan_te = degerlendir(taban, None, Xte, Yte, 1000, etiketli=True)
    print(f"ControlNet yok, etiketsiz: kenar F1 = {f1_t:.4f} (şans {f1e_t:.4f}), sınıf doğruluğu {dog_t:.4f}, tanınırlık {tan_t:.4f}")
    print(f"ControlNet yok, etiketli : kenar F1 = {f1_te:.4f} (şans {f1e_te:.4f}), sınıf doğruluğu {dog_te:.4f}, tanınırlık {tan_te:.4f}")

    baslik(f"3. Eğitim A: sıfır evrişim, etiketin %50'si boşaltılır ({ADIM} adım, B = {BATCH}, Adam {LR})")
    kontrol = [k for k in (0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 125, 150, 200, 300, 500, 750, 1000) if k <= ADIM]
    if ADIM not in kontrol:
        kontrol.append(ADIM)
    dnA, gA, sA = egit(taban, "A", X, Y, Xte, Yte, ADIM, 0.5, True, kontrol=kontrol, izle_grad=True)
    print(f"eğitim süresi {sA:.0f} s (kontrol noktası değerlendirmeleri dahil)")

    baslik("4. Ablasyonlar (aynı adım ve tohum)")
    kontrol_k = kontrol
    dnB, gB, sB = egit(taban, "B: boşaltma %0", X, Y, Xte, Yte, ADIM, 0.0, True, kontrol=kontrol_k)
    dnC, gC, sC = egit(taban, "C: Gauss ilkleme", X, Y, Xte, Yte, ADIM, 0.5, False, kontrol=kontrol_k)
    print(f"süreler: B {sB:.0f} s, C {sC:.0f} s")
    print(f"\n{'model':32s} {'etiket':>7s} {'kenar F1':>9s} {'şans F1':>8s} {'sınıf doğr.':>11s} {'tanınırlık':>10s}   (1000 test görüntüsü, DDIM 20 adım)")
    tablo = {}
    for ad, dn in (("A: sıfır, %50 boşaltma", dnA), ("B: sıfır, %0 boşaltma", dnB), ("C: Gauss ilkleme, %50", dnC)):
        for et in (False, True):
            r = degerlendir(taban, dn, Xte, Yte, 1000, etiketli=et)
            tablo[(ad, et)] = r
            print(f"{ad:32s} {('var' if et else 'yok'):>7s} {r[0]:9.4f} {r[1]:8.4f} {r[2]:11.4f} {r[3]:10.4f}")

    baslik("5. Koşul ölçeği (A modeli) ve iki koşulun toplanması")
    olcekler = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0)
    tar = {}
    print(f"{'ölçek s':>8s} {'kenar F1 (etiketsiz)':>21s} {'sınıf doğr.':>12s} {'tanınırlık':>11s}")
    for s_ in olcekler:
        tar[s_] = degerlendir(taban, dnA, Xte, Yte, 1000, etiketli=False, olcek=s_)
        print(f"{s_:8.2f} {tar[s_][0]:21.4f} {tar[s_][2]:12.4f} {tar[s_][3]:11.4f}")
    # s = 0: ControlNet'siz tabana tam eşit mi?
    g = torch.Generator(device=CIHAZ).manual_seed(5)
    xT = torch.randn(64, 1, 28, 28, device=CIHAZ, generator=g)
    yN = torch.full((64,), NULL, device=CIHAZ)
    h64 = kenar(Xte[:64])
    f0 = (uret(taban, dnA, xT, yN, [(h64, 0.0)]) - uret(taban, None, xT, yN, [])).abs().max().item()
    print(f"s = 0: ControlNet'li ve ControlNet'siz örneklerin en büyük farkı {f0:.2e}")

    # iki koşul: sınıfı farklı çiftler
    n = 400
    idx_a = torch.arange(n, device=CIHAZ)
    idx_b = torch.arange(n, device=CIHAZ)
    # B kenarı için A'dan farklı sınıflı bir örnek seç
    ya = Yte[:n]
    perm = torch.stack([(ya != ya[k]).nonzero()[0 if k % 2 == 0 else 3, 0] for k in range(n)])
    ha, hb = kenar(Xte[:n]), kenar(Xte[perm])
    yb = Yte[perm]
    g = torch.Generator(device=CIHAZ).manual_seed(7)
    xT = torch.randn(n, 1, 28, 28, device=CIHAZ, generator=g)
    yN = torch.full((n,), NULL, device=CIHAZ)
    print("\niki koşulun toplanması (A'nın kenarı + farklı sınıftan B'nin kenarı; etiketsiz; 400 çift): sınıflandırıcı olasılığı")
    print(f"{'ağırlıklar (a, b)':>20s} {'P(sınıf A)':>11s} {'P(sınıf B)':>11s} {'F1 (A)':>8s} {'F1 (B)':>8s}")
    bil = {}
    for wa, wb in ((1.0, 0.0), (0.0, 1.0), (0.5, 0.5), (1.0, 1.0), (1.0, 0.5)):
        x = to01(uret(taban, dnA, xT, yN, [(ha, wa), (hb, wb)]))
        with torch.no_grad():
            p = F.softmax(SNF(x), 1)
        pa = p.gather(1, ya[:, None]).mean().item()
        pb = p.gather(1, yb[:, None]).mean().item()
        kg = kenar(x)
        bil[(wa, wb)] = (pa, pb, kenar_f1(kg, ha), kenar_f1(kg, hb))
        print(f"{'(%.1f, %.1f)' % (wa, wb):>20s} {pa:11.4f} {pb:11.4f} {bil[(wa, wb)][2]:8.4f} {bil[(wa, wb)][3]:8.4f}")

    if DIFFUSERS:
        diffusers_bolumu()

    baslik("7. Şekiller")
    fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
    for gl, ad, c in ((gA, "A: sıfır, %50", "C0"), (gB, "B: %0 boşaltma", "C1"), (gC, "C: Gauss", "C3")):
        a_ = np.array(gl)
        ax[0].plot(a_[:, 0] + 1, a_[:, 1], "o-", color=c, label=ad, ms=4)
        ax[1].plot(a_[:, 0] + 1, a_[:, 3], "o-", color=c, label=ad, ms=4)
        ax[2].plot(a_[:, 0] + 1, a_[:, 4], "o-", color=c, label=ad, ms=4)
    for a_, yl in zip(ax, ("kenar F1 (etiketsiz)", "sınıf doğruluğu (etiketsiz)", "tanınırlık (ort. en büyük olasılık)")):
        a_.set_xscale("log")
        a_.set_xlabel("eğitim adımı + 1")
        a_.set_ylabel(yl)
        a_.grid(alpha=0.3)
    ax[0].axhline(f1e_t, color="gray", ls=":", label="şans")
    ax[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(CIKTI / "0024_yakinsama.png", dpi=130)
    plt.close(fig)

    nn_ = 10
    gg = torch.Generator(device=CIHAZ).manual_seed(11)
    xT = torch.randn(nn_, 1, 28, 28, device=CIHAZ, generator=gg)
    hh = kenar(Xte[:nn_])
    yN = torch.full((nn_,), NULL, device=CIHAZ)
    satir = [("görüntü", Xte[:nn_]), ("koşul: kenar", hh),
             ("s = 0 (taban)", to01(uret(taban, None, xT, yN, []))),
             ("s = 0.5", to01(uret(taban, dnA, xT, yN, [(hh, 0.5)]))),
             ("s = 1", to01(uret(taban, dnA, xT, yN, [(hh, 1.0)]))),
             ("s = 2", to01(uret(taban, dnA, xT, yN, [(hh, 2.0)]))),
             ("B: %0 boşaltma, s = 1", to01(uret(taban, dnB, xT, yN, [(hh, 1.0)]))),
             ("C: Gauss, s = 1", to01(uret(taban, dnC, xT, yN, [(hh, 1.0)])))]
    hb2 = kenar(Xte[perm[:nn_]])
    satir += [("koşul B (başka sınıf)", hb2),
              ("(0.5 A + 0.5 B)", to01(uret(taban, dnA, xT, yN, [(hh, 0.5), (hb2, 0.5)]))),
              ("(1 A + 1 B)", to01(uret(taban, dnA, xT, yN, [(hh, 1.0), (hb2, 1.0)])))]
    fig, ax = plt.subplots(len(satir), nn_, figsize=(nn_ * 0.9, len(satir) * 0.95))
    for r, (ad, im) in enumerate(satir):
        for c in range(nn_):
            ax[r, c].imshow(im[c, 0].cpu(), cmap="gray", vmin=0, vmax=1)
            ax[r, c].axis("off")
        ax[r, 0].text(-0.15, 0.5, ad, transform=ax[r, 0].transAxes, ha="right", va="center", fontsize=8)
    fig.subplots_adjust(left=0.2, right=0.995, top=0.995, bottom=0.005, wspace=0.03, hspace=0.05)
    fig.savefig(CIKTI / "0024_ornekler.png", dpi=130)
    plt.close(fig)
    print("PNG: 0024_yakinsama.png 0024_ornekler.png" + (" 0024_canny_tarama.png" if DIFFUSERS else ""))
    print(f"tepe GPU belleği {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GB" if CIHAZ == "cuda" else "")
    print(f"toplam süre: {time.time() - T0:.0f} sn")


if __name__ == "__main__":
    main()
