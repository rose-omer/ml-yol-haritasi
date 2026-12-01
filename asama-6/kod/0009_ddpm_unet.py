"""Ders 0009 — DDPM için U-Net, eğitim ve örnekleme.

Bölümler:
  1. Elle örnekler: sinüs zaman gömmesi, GroupNorm + FiLM, bir eğitim adımı, bir örnekleme adımı,
     EMA, veri ölçekleme.
  2. Model: şekil denetimi, parametre sayısı, bellek tahmini.
  3. Eğitim (DDPM Algoritma 1) ve iki EMA (0,9999 ve 0,999); kontrol noktalarında FID.
  4. Son modeller: FID, t'ye göre kayıp, sınıf dağılımı.
  5. 1000 adımlı örnekleme (Algoritma 2): ızgara ve ilerleme şekli.
  6. Kayıt ve yeniden yükleme (Ders 0012 ve 0014 kullanır).

Çalıştırma (GPU kuralı, asama-6/kaynaklar/ortak.md):
  python araclar/gpu_calistir.py asama-5/.venv-gpu/Scripts/python.exe asama-6/kod/0009_ddpm_unet.py

Ders 0012 modeli şöyle yükler:
  import importlib.util
  spec = importlib.util.spec_from_file_location("d9", "asama-6/kod/0009_ddpm_unet.py")
  d9 = importlib.util.module_from_spec(spec); spec.loader.exec_module(d9)
  model, kayit = d9.ddpm_yukle("cuda")        # EMA ağırlıkları, eval kipinde
  beta, alfa, abar = d9.takvim(kayit["T"])    # float64; indis 0 <-> t = 1
"""
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

KOK = Path(__file__).resolve().parent
CIKTI = KOK / "cikti"
VERI = KOK.parent / "veri"
AGIRLIK = CIKTI / "0009_ddpm.pt"
SINIFLANDIRICI = CIKTI / "0001_mnist_siniflandirici.pt"


# ---------------------------------------------------------------- gürültü takvimi
def takvim(T=1000, beta_1=1e-4, beta_T=0.02):
    """DDPM §4 doğrusal takvimi. Dönen tensörlerde indis 0, t = 1 adımıdır."""
    beta = torch.linspace(beta_1, beta_T, T, dtype=torch.float64)
    alfa = 1.0 - beta
    abar = torch.cumprod(alfa, dim=0)
    return beta, alfa, abar


# ---------------------------------------------------------------- model
def zaman_gommesi(t, d):
    """Sinüs zaman gömmesi: [sin(w_i t)], [cos(w_i t)], w_i = 10000^(-2i/d), i = 0..d/2-1."""
    yarim = d // 2
    w = torch.exp(-math.log(10000.0) * 2.0 * torch.arange(yarim, device=t.device) / d)
    a = t.float()[:, None] * w[None, :]                    # B x d/2
    return torch.cat([a.sin(), a.cos()], dim=1)            # B x d


class ArtikBlok(nn.Module):
    """GN -> SiLU -> conv -> FiLM(t) -> SiLU -> dropout -> conv, artı kısa yol."""
    def __init__(self, c_gir, c_cik, d_zaman, grup=8, dropout=0.0):
        super().__init__()
        self.n1 = nn.GroupNorm(grup, c_gir)
        self.c1 = nn.Conv2d(c_gir, c_cik, 3, padding=1)
        self.zaman = nn.Linear(d_zaman, 2 * c_cik)         # [s, b]: ölçek ve kaydırma
        nn.init.zeros_(self.zaman.weight)                  # başta s = 0, b = 0
        nn.init.zeros_(self.zaman.bias)
        self.n2 = nn.GroupNorm(grup, c_cik)
        self.drop = nn.Dropout(dropout)
        self.c2 = nn.Conv2d(c_cik, c_cik, 3, padding=1)
        self.kisa = nn.Conv2d(c_gir, c_cik, 1) if c_gir != c_cik else nn.Identity()

    def forward(self, x, e):
        h = self.c1(F.silu(self.n1(x)))
        s, b = self.zaman(F.silu(e))[:, :, None, None].chunk(2, dim=1)
        h = self.n2(h) * (1 + s) + b                       # FiLM: GN(h)(1 + s) + b
        h = self.c2(self.drop(F.silu(h)))
        return h + self.kisa(x)


class DikkatBlok(nn.Module):
    """Uzamsal konumlar üzerinde çok başlı öz-dikkat; artık bağlantılı."""
    def __init__(self, c, bas=4, grup=8):
        super().__init__()
        self.n = nn.GroupNorm(grup, c)
        self.qkv = nn.Conv2d(c, 3 * c, 1)
        self.cik = nn.Conv2d(c, c, 1)
        self.bas = bas

    def forward(self, x):
        B, C, H, W = x.shape
        q, k, v = self.qkv(self.n(x)).reshape(B, 3, self.bas, C // self.bas, H * W).unbind(1)
        q, k, v = (z.transpose(-1, -2) for z in (q, k, v))           # B x bas x HW x C/bas
        h = F.scaled_dot_product_attention(q, k, v)                  # softmax(QK^T/sqrt(d)) V
        h = h.transpose(-1, -2).reshape(B, C, H, W)
        return x + self.cik(h)


class UNet(nn.Module):
    """eps_theta(x_t, t). Girdi B x 1 x 28 x 28 ve t (B,), çıktı B x 1 x 28 x 28.
    Seviyeler 28 -> 14 -> 7; dikkat yalnız 7 x 7'de. sinif_sayisi verilirse (Ders 0014)
    etiket gömmesi zaman gömmesine eklenir; etiket = sinif_sayisi 'koşulsuz' demektir."""
    def __init__(self, kanallar=(64, 128, 256), d_sin=64, d_zaman=256, blok=2,
                 dikkat_seviye=(2,), dropout=0.0, sinif_sayisi=None):
        super().__init__()
        self.d_sin = d_sin
        self.zaman_mlp = nn.Sequential(nn.Linear(d_sin, d_zaman), nn.SiLU(), nn.Linear(d_zaman, d_zaman))
        self.etiket = nn.Embedding(sinif_sayisi + 1, d_zaman) if sinif_sayisi else None
        self.giris = nn.Conv2d(1, kanallar[0], 3, padding=1)
        self.asagi = nn.ModuleList()
        atlama_c = []
        c = kanallar[0]
        for i, ck in enumerate(kanallar):                  # kodlayıcı
            for _ in range(blok):
                self.asagi.append(nn.ModuleList([
                    ArtikBlok(c, ck, d_zaman, dropout=dropout),
                    DikkatBlok(ck) if i in dikkat_seviye else nn.Identity()]))
                c = ck
                atlama_c.append(c)
            if i < len(kanallar) - 1:
                self.asagi.append(nn.Conv2d(c, c, 3, stride=2, padding=1))   # yarıya indir
        self.orta = nn.ModuleList([ArtikBlok(c, c, d_zaman, dropout=dropout), DikkatBlok(c),
                                   ArtikBlok(c, c, d_zaman, dropout=dropout)])
        self.yukari = nn.ModuleList()
        for i, ck in reversed(list(enumerate(kanallar))):  # kod çözücü
            for _ in range(blok):
                self.yukari.append(nn.ModuleList([
                    ArtikBlok(c + atlama_c.pop(), ck, d_zaman, dropout=dropout),
                    DikkatBlok(ck) if i in dikkat_seviye else nn.Identity()]))
                c = ck
            if i > 0:
                self.yukari.append(nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"),
                                                 nn.Conv2d(c, c, 3, padding=1)))
        self.cikis = nn.Sequential(nn.GroupNorm(8, c), nn.SiLU(), nn.Conv2d(c, 1, 3, padding=1))
        nn.init.zeros_(self.cikis[-1].weight)              # başta eps_theta = 0
        nn.init.zeros_(self.cikis[-1].bias)

    def forward(self, x, t, y=None):
        e = self.zaman_mlp(zaman_gommesi(t, self.d_sin))
        if self.etiket is not None and y is not None:
            e = e + self.etiket(y)
        h = self.giris(x)
        atlamalar = []
        for m in self.asagi:
            if isinstance(m, nn.ModuleList):
                h = m[1](m[0](h, e))
                atlamalar.append(h)
            else:
                h = m(h)
        h = self.orta[2](self.orta[1](self.orta[0](h, e)), e)
        for m in self.yukari:
            if isinstance(m, nn.ModuleList):
                h = m[1](m[0](torch.cat([h, atlamalar.pop()], dim=1), e))
            else:
                h = m(h)
        return self.cikis(h)


@torch.no_grad()
def ema_guncelle(ema, model, gamma):
    """theta_ema <- gamma * theta_ema + (1 - gamma) * theta."""
    torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), 1.0 - gamma)


@torch.no_grad()
def ddpm_ornekle(model, n, beta, alfa, abar, uretec, cihaz, B=1000, izle=None):
    """DDPM Algoritma 2, sigma_t^2 = beta_t. izle: {t: liste} verilirse ilk örneğin x_t'si ve
    x0 kestirimi o t'lerde kaydedilir. Döndürür: n x 1 x 28 x 28, [-1, 1]'e kırpılmamış."""
    model.eval()
    T = len(beta)
    k1 = (beta / (1 - abar).sqrt()).tolist()               # beta_t / sqrt(1 - abar_t)
    k2 = (1 / alfa.sqrt()).tolist()                        # 1 / sqrt(alfa_t)
    sig = beta.sqrt().tolist()                             # sigma_t
    parcalar = []
    for i in range(0, n, B):
        m = min(B, n - i)
        x = torch.randn(m, 1, 28, 28, device=cihaz, generator=uretec)       # satır 1
        for t in range(T, 0, -1):                                           # satır 2
            z = torch.randn(x.shape, device=cihaz, generator=uretec) if t > 1 else None  # satır 3
            tt = torch.full((m,), t, device=cihaz)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(cihaz == "cuda")):
                eps = model(x, tt).float()
            if izle is not None and i == 0 and t in izle:
                x0_hat = (x[:1] - (1 - abar[t - 1]).sqrt().item() * eps[:1]) / abar[t - 1].sqrt().item()
                izle[t] = (x[:1].cpu(), x0_hat.cpu())
            x = k2[t - 1] * (x - k1[t - 1] * eps)                           # satır 4, ortalama
            if z is not None:
                x = x + sig[t - 1] * z                                      # satır 4, gürültü
        parcalar.append(x)
    return torch.cat(parcalar)


def ddpm_yukle(cihaz="cpu"):
    """0009_ddpm.pt'deki EMA ağırlıklarıyla UNet'i ve kayıt sözlüğünü döndürür."""
    kayit = torch.load(AGIRLIK, map_location=cihaz, weights_only=False)
    model = UNet(**kayit["ayar"]).to(cihaz)
    model.load_state_dict(kayit["durum"])
    model.eval()
    return model, kayit


# ---------------------------------------------------------------- değerlendirme (Ders 0001)
class Siniflandirici(nn.Module):
    """Ders 0001'deki MNIST sınıflandırıcısının aynısı; oznitelik() 128 boyut, girdi [0, 1]."""
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(1, 32, 3, padding=1)
        self.c2 = nn.Conv2d(32, 64, 3, padding=1)
        self.f1 = nn.Linear(64 * 7 * 7, 128)
        self.f2 = nn.Linear(128, 10)

    def oznitelik(self, x):
        x = F.max_pool2d(F.relu(self.c1(x)), 2)
        x = F.max_pool2d(F.relu(self.c2(x)), 2)
        return F.relu(self.f1(x.flatten(1)))

    def forward(self, x):
        return self.f2(self.oznitelik(x))


def fid_hesapla(mu1, S1, mu2, S2):
    """Ders 0001'deki FID: ||mu1 - mu2||^2 + tr(S1 + S2 - 2 (S1 S2)^(1/2)); gerçek kısım alınır."""
    from scipy.linalg import sqrtm
    kok = sqrtm(S1 @ S2)
    kok = np.real(kok)
    fark = mu1 - mu2
    return float(fark @ fark + np.trace(S1) + np.trace(S2) - 2.0 * np.trace(kok))


@torch.no_grad()
def degerlendir(sinif, x, mu_ref, S_ref):
    """x: [-1, 1] ölçekli örnekler. Döndürür: (FID, sınıf sayımları, ortalama en büyük olasılık)."""
    x01 = ((x.clamp(-1, 1) + 1) / 2).float()
    oz, olas = [], []
    for i in range(0, len(x01), 2000):
        p = x01[i:i + 2000]
        oz.append(sinif.oznitelik(p).double().cpu())
        olas.append(F.softmax(sinif(p), dim=1).double().cpu())
    oz = torch.cat(oz).numpy()
    olas = torch.cat(olas)
    fid = fid_hesapla(oz.mean(0), np.cov(oz, rowvar=False), mu_ref, S_ref)
    sayim = torch.bincount(olas.argmax(1), minlength=10).tolist()
    return fid, sayim, olas.max(1).values.mean().item()


def izgara(x, satir):
    """n x 1 x 28 x 28 ([-1, 1]) -> (satir*28) x (n/satir*28) numpy, [0, 1]."""
    x = ((x.clamp(-1, 1) + 1) / 2).squeeze(1).cpu().numpy()
    n = len(x)
    sut = n // satir
    return x[:satir * sut].reshape(satir, sut, 28, 28).transpose(0, 2, 1, 3).reshape(satir * 28, sut * 28)


# ---------------------------------------------------------------- ana akış
def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torchvision

    np.set_printoptions(precision=6, suppress=True)
    t_bas = time.time()
    cihaz = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    print(f"torch {torch.__version__}, cihaz {cihaz}, {torch.cuda.get_device_name(0) if cihaz == 'cuda' else ''}")

    # ============================================================ 1. elle örnekler
    print("\n=== 1. Elle örnekler ===")
    e3 = zaman_gommesi(torch.tensor([3]), 4)[0]
    e5 = zaman_gommesi(torch.tensor([5]), 4)[0]
    print(f"gömme d=4, t=3: {e3.numpy()} | ||e||^2 = {e3.pow(2).sum().item():.6f}")
    print(f"e(3).e(5) = {(e3 @ e5).item():.6f}, cos(2) + cos(0,02) = {math.cos(2) + math.cos(0.02):.6f}")
    w = torch.tensor([1.0, 0.01])                          # d = 4 için w_0, w_1
    R = torch.zeros(4, 4)                                  # e(t + 2) = R e(t)
    for i in range(2):
        c, s = math.cos(2 * w[i]), math.sin(2 * w[i])
        R[i, i], R[i, i + 2], R[i + 2, i], R[i + 2, i + 2] = c, s, -s, c
    print(f"R e(3) - e(5) en büyük |fark| = {(R @ e3 - e5).abs().max().item():.2e}")

    h = torch.tensor([1.0, 2.0, 3.0, 6.0]).reshape(1, 1, 2, 2)
    gn = nn.GroupNorm(1, 1, affine=False, eps=0.0)
    n_h = gn(h).flatten()
    print(f"GN(h) = {n_h.numpy()}  (ortalama 3, varyans 3,5)")
    print(f"FiLM s=0,5, b=-1: {(n_h * 1.5 - 1).numpy()}")
    print(f"toplamsal v=2 önce GN: GN(h + 2) = {gn(h + 2).flatten().numpy()}  (v silindi)")
    h2 = torch.tensor([[1.0, 3.0], [2.0, 6.0]]).reshape(1, 2, 1, 2)     # 2 kanal, tek grup
    v2 = torch.tensor([0.0, 4.0]).reshape(1, 2, 1, 1)
    gn2 = nn.GroupNorm(1, 2, affine=False, eps=0.0)
    print(f"2 kanal tek grup: GN(h) = {gn2(h2).flatten().numpy()}, GN(h + v) = {gn2(h2 + v2).flatten().numpy()}")

    x0 = torch.tensor([-1.0, 1.0])
    ab = 0.64
    eps = torch.tensor([0.5, -1.0])
    xt = math.sqrt(ab) * x0 + math.sqrt(1 - ab) * eps
    eps_hat = torch.tensor([0.3, -0.6])
    print(f"eğitim adımı: x_t = {xt.numpy()}, ||eps - eps_hat||^2 = {(eps - eps_hat).pow(2).sum().item():.6f}, "
          f"ortalama MSE = {(eps - eps_hat).pow(2).mean().item():.6f}, d/d eps_hat (toplam) = {(2 * (eps_hat - eps)).numpy()}")

    b_t, a_t, ab_t = 0.1, 0.9, 0.5
    xt = torch.tensor([0.4, -1.2])
    eps_hat = torch.tensor([0.2, -0.5])
    z = torch.tensor([1.0, -1.0])
    k1 = b_t / math.sqrt(1 - ab_t)
    ort = (xt - k1 * eps_hat) / math.sqrt(a_t)
    print(f"örnekleme adımı: k1 = {k1:.6f}, x_t - k1 eps = {(xt - k1 * eps_hat).numpy()}, "
          f"ortalama = {ort.numpy()}, sigma = {math.sqrt(b_t):.6f}, x_(t-1) = {(ort + math.sqrt(b_t) * z).numpy()}")
    x0_hat = (xt - math.sqrt(1 - ab_t) * eps_hat) / math.sqrt(ab_t)
    print(f"x0 kestirimi = {x0_hat.numpy()}")

    em = 0.0
    seri = []
    for _ in range(3):
        em = 0.9 * em + 0.1 * 1.0
        seri.append(round(em, 6))
    print(f"EMA gamma=0,9, theta=1 sabit, başlangıç 0: {seri}  (1 - 0,9^n)")
    print(f"durağan gürültü varyans oranı (1-g)/(1+g): g=0,999 -> {(1 - 0.999) / (1 + 0.999):.3e}, "
          f"g=0,9999 -> {(1 - 0.9999) / (1 + 0.9999):.3e}")
    beta, alfa, abar = takvim()
    print(f"ölçekleme: piksel 0 -> {2 * 0 / 255 - 1:.6f}, 128 -> {2 * 128 / 255 - 1:.6f}, 255 -> {2 * 255 / 255 - 1:.6f}")
    print(f"abar_T = {abar[-1].item():.4e}, sqrt(abar_T) = {abar[-1].sqrt().item():.4e}; "
          f"x0 = 1 için x_T ortalaması {abar[-1].sqrt().item():.4e}, x0 = 255 için {255 * abar[-1].sqrt().item():.4f}")

    # ============================================================ 2. model
    print("\n=== 2. Model: şekiller, parametre, bellek ===")
    torch.manual_seed(0)
    ayar = dict(kanallar=(32, 64, 128), d_sin=64, d_zaman=256, blok=2, dikkat_seviye=(2,), dropout=0.0)
    model = UNet(**ayar).to(cihaz)
    P = sum(p.numel() for p in model.parameters())
    xd = torch.randn(4, 1, 28, 28, device=cihaz)
    td = torch.tensor([1, 10, 500, 1000], device=cihaz)
    cik = model(xd, td)
    print(f"girdi {tuple(xd.shape)}, t {tuple(td.shape)} -> çıktı {tuple(cik.shape)}; aynı şekil: {cik.shape == xd.shape}")
    print(f"başlangıç çıktısı sıfır (çıkış katmanı sıfır başlatıldı): {bool((cik == 0).all())}")
    sekiller = []

    def kanca(ad):
        return lambda m, i, o: sekiller.append((ad, tuple(o.shape[1:])))
    kancalar = [model.giris.register_forward_hook(kanca("giriş"))]
    for j, m in enumerate(model.asagi):
        hedef = m[1] if isinstance(m, nn.ModuleList) else m
        kancalar.append(hedef.register_forward_hook(kanca(f"k{j}")))
    kancalar.append(model.orta[2].register_forward_hook(kanca("orta")))
    for j, m in enumerate(model.yukari):
        hedef = m[1] if isinstance(m, nn.ModuleList) else m
        kancalar.append(hedef.register_forward_hook(kanca(f"ç{j}")))
    with torch.no_grad():
        model(xd, td)
    for k in kancalar:
        k.remove()
    print("katman çıktıları (C, H, W):", "; ".join(f"{a} {s}" for a, s in sekiller))
    print(f"parametre sayısı P = {P:,} ({P / 1e6:.2f} M)")
    print(f"tahmin: ağırlık 4P = {4 * P / 2**20:.1f} MB, gradyan 4P = {4 * P / 2**20:.1f} MB, "
          f"Adam m ve v 8P = {8 * P / 2**20:.1f} MB, iki EMA kopyası 8P = {8 * P / 2**20:.1f} MB; "
          f"toplam 24P = {24 * P / 2**20:.1f} MB")
    dikkat_7 = 128 * 4 * 49 * 49 * 4
    dikkat_28 = 128 * 4 * 784 * 784 * 4
    print(f"dikkat matrisi (B=128, 4 baş, float32): 7x7'de {dikkat_7 / 2**20:.1f} MB, 28x28'de olsaydı "
          f"{dikkat_28 / 2**30:.2f} GB (oran {dikkat_28 / dikkat_7:.0f})")
    say = {"akt": 0, "flop": 0}                            # örnek başına: katman çıktısı ve FLOP

    def sayac(m, i, o):
        if len(list(m.children())) == 0 and not isinstance(m, (nn.Identity, nn.Dropout)):
            say["akt"] += o[0].numel()                     # C_l H_l W_l (yaprak katman çıktısı)
        if isinstance(m, nn.Conv2d):                       # 2 x çıktı x (C_gir k^2) çarpma-toplama
            say["flop"] += 2 * o[0].numel() * m.in_channels // m.groups * m.kernel_size[0] * m.kernel_size[1]
        elif isinstance(m, nn.Linear):
            say["flop"] += 2 * m.in_features * m.out_features
        elif isinstance(m, DikkatBlok):                    # QK^T ve (softmax) V: 2 x 2 N^2 C
            say["flop"] += 4 * (o.shape[2] * o.shape[3]) ** 2 * o.shape[1]
    kancalar = [m.register_forward_hook(sayac) for m in model.modules()]
    with torch.no_grad():
        model(xd[:1], td[:1])
    for k in kancalar:
        k.remove()
    F_ileri = say["flop"]
    print(f"katman çıktıları toplamı sum C_l H_l W_l = {say['akt']:,} eleman/örnek; tahmin B = 128: "
          f"bf16 (2 bayt) {128 * say['akt'] * 2 / 2**30:.2f} GB, float32 (4 bayt) {128 * say['akt'] * 4 / 2**30:.2f} GB")
    saklanan = {}

    def paketle(x_):
        saklanan[x_.untyped_storage().data_ptr()] = x_.untyped_storage().nbytes()
        return x_.detach()                                 # detach: grad_fn döngüsü kurulmaz, bellek boşalır
    xb = torch.randn(128, 1, 28, 28, device=cihaz)
    tb = torch.randint(1, 1001, (128,), device=cihaz)
    with torch.autograd.graph.saved_tensors_hooks(paketle, lambda x_: x_):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(cihaz == "cuda")):
            model(xb, tb)
    print(f"ölçüm: autograd'ın sakladığı tensörler (B = 128, bf16 autocast) {sum(saklanan.values()) / 2**30:.2f} GB")
    print(f"ileri geçiş FLOP'u F = {F_ileri / 1e9:.3f} GFLOP/görüntü (evrişim, doğrusal, dikkat)")
    del xb, tb, saklanan
    print(f"ölçüm sonrası ayrılmış bellek {torch.cuda.memory_allocated() / 2**30:.3f} GB (ölçüm tensörleri bırakıldı)")

    # ============================================================ 3. eğitim
    print("\n=== 3. Eğitim: DDPM Algoritma 1, Adam 2e-4, B = 128, iki EMA ===")
    tv = torchvision.datasets.MNIST(root=str(VERI), train=True, download=True)
    tv_test = torchvision.datasets.MNIST(root=str(VERI), train=False, download=True)
    X = (tv.data.float() / 255.0 * 2 - 1).unsqueeze(1).to(cihaz)             # [-1, 1]
    Xtest = (tv_test.data.float() / 255.0 * 2 - 1).unsqueeze(1).to(cihaz)
    print(f"eğitim {tuple(X.shape)}, aralık [{X.min().item():.1f}, {X.max().item():.1f}], "
          f"ortalama {X.mean().item():.4f}, std {X.std().item():.4f}")
    s11, s01 = X.std().item(), X.std().item() / 2                          # [0, 1]'de std yarıya iner
    t_snr = [int((abar > 1 / (1 + s * s)).sum().item()) + 1 for s in (s11, s01)]   # abar s^2/(1-abar) = 1
    print(f"SNR(t) = abar_t s^2 / (1 - abar_t): [-1, 1] (s = {s11:.4f}) SNR = 1 adımı t = {t_snr[0]}; "
          f"[0, 1] (s = {s01:.4f}) t = {t_snr[1]}; her t'de SNR oranı {(s11 / s01) ** 2:.0f}")

    sk = torch.load(SINIFLANDIRICI, map_location=cihaz, weights_only=False)
    sinif = Siniflandirici().to(cihaz)
    sinif.load_state_dict(sk["durum"])
    sinif.eval()
    mu_ref, S_ref = sk["mu_egitim"], sk["sigma_egitim"]
    N_FID = 1000
    taban = []
    for tohum in range(5):                                 # rastgele 1000'lik gerçek alt kümeler
        sec = torch.randperm(len(Xtest), generator=torch.Generator().manual_seed(tohum))[:N_FID]
        taban.append(degerlendir(sinif, Xtest[sec.to(cihaz)], mu_ref, S_ref))
    fid_ilk, _, _ = degerlendir(sinif, Xtest[:N_FID], mu_ref, S_ref)
    fid_test10k, _, guven_test = degerlendir(sinif, Xtest, mu_ref, S_ref)
    fidler = [f for f, _, _ in taban]
    print(f"taban: rastgele {N_FID} gerçek test görüntüsü (5 tohum) FID = {', '.join(f'{f:.2f}' for f in fidler)}; "
          f"ortalama {np.mean(fidler):.3f}")
    print(f"taban: ilk {N_FID} test görüntüsü (rastgele değil) FID = {fid_ilk:.3f}; 10000 test görüntüsü FID = "
          f"{fid_test10k:.3f}; gerçek test verisinde ort. en büyük olasılık {guven_test:.3f}")

    import copy
    ema_9999 = copy.deepcopy(model).requires_grad_(False)
    ema_999 = copy.deepcopy(model).requires_grad_(False)
    opt = torch.optim.Adam(model.parameters(), lr=2e-4, fused=(cihaz == "cuda"))
    abar_c = abar.float().to(cihaz)
    ADIM = 10000
    B = 128
    KONTROL = [1000, 2000, 4000, 6000, 8000, 10000]
    g = torch.Generator(device=cihaz).manual_seed(0)
    flop_egitim = 3 * ADIM * B * F_ileri                   # adım = 1 ileri + 1 geri (~2 ileri)
    flop_ornek = 1000 * N_FID * F_ileri                    # T ileri geçiş x N_FID görüntü
    print(f"tahmin (koşudan önce): eğitim 3 x {ADIM} x {B} x F = {flop_egitim / 1e15:.2f} PFLOP; "
          f"{N_FID} örnek x 1000 adım = {flop_ornek / 1e15:.2f} PFLOP; örnekleme / eğitim oranı "
          f"{flop_ornek / flop_egitim:.3f}")
    kayiplar = []
    kontrol_sonuc = []

    @torch.no_grad()
    def t_kaybi(m, tler, n=2000):
        """Sabit test görüntüleri ve sabit gürültüyle t'ye göre ortalama MSE."""
        m.eval()
        gt = torch.Generator(device=cihaz).manual_seed(123)
        x0 = Xtest[:n]
        sonuc = []
        for t in tler:
            e = torch.randn(x0.shape, device=cihaz, generator=gt)
            a = abar_c[t - 1]
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(cihaz == "cuda")):
                tah = m(a.sqrt() * x0 + (1 - a).sqrt() * e, torch.full((n,), t, device=cihaz)).float()
            sonuc.append(F.mse_loss(tah, e).item())
        return sonuc

    torch.cuda.reset_peak_memory_stats()
    egitim_suresi = 0.0
    ornek_suresi = 0.0
    t0 = time.time()
    for adim in range(1, ADIM + 1):
        model.train()
        j = torch.randint(0, len(X), (B,), device=cihaz, generator=g)
        x0 = X[j]                                                           # satır 2
        t = torch.randint(1, 1001, (B,), device=cihaz, generator=g)          # satır 3
        eps = torch.randn(x0.shape, device=cihaz, generator=g)              # satır 4
        a = abar_c[t - 1][:, None, None, None]
        xt = a.sqrt() * x0 + (1 - a).sqrt() * eps
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(cihaz == "cuda")):
            tah = model(xt, t)
        kayip = F.mse_loss(tah.float(), eps)                                # satır 5
        opt.zero_grad(set_to_none=True)
        kayip.backward()
        opt.step()
        ema_guncelle(ema_9999, model, 0.9999)
        ema_guncelle(ema_999, model, 0.999)
        kayiplar.append(kayip.detach())
        if adim in KONTROL:
            torch.cuda.synchronize()
            egitim_suresi += time.time() - t0
            if adim == KONTROL[0]:
                bellek_egitim = torch.cuda.max_memory_allocated() / 2**30
            t1 = time.time()
            gs = torch.Generator(device=cihaz).manual_seed(1)
            xs = ddpm_ornekle(ema_999, N_FID, beta.to(cihaz).float(), alfa.to(cihaz).float(),
                              abar.to(cihaz).float(), gs, cihaz)
            fid, _, _ = degerlendir(sinif, xs, mu_ref, S_ref)
            ornek_suresi += time.time() - t1
            ort_kayip = torch.stack(kayiplar[-500:]).mean().item()
            tk = t_kaybi(ema_999, [10, 500])
            kontrol_sonuc.append((adim, ort_kayip, fid, tk))
            son_kontrol_ornek = xs
            print(f"adım {adim:5d}: son 500 adım ortalama kayıp {ort_kayip:.4f} | EMA 0,999 ile "
                  f"FID ({N_FID} örnek, 1000 adım) {fid:7.3f} | L(t=10) {tk[0]:.4f}, L(t=500) {tk[1]:.4f} | "
                  f"eğitim {egitim_suresi:.0f} s")
            t0 = time.time()
    kayiplar = torch.stack(kayiplar).cpu().numpy()
    print(f"eğitim süresi (örnekleme hariç) {egitim_suresi:.1f} s = {egitim_suresi / 60:.2f} dk, "
          f"adım başına {1000 * egitim_suresi / ADIM:.1f} ms; eşik <= 15 dk: {egitim_suresi <= 900}")
    print(f"etkin hız (eğitim) {flop_egitim / egitim_suresi / 1e12:.2f} TFLOP/s; bu hızla {N_FID} örnek x 1000 adım "
          f"tahmini {flop_ornek / flop_egitim * egitim_suresi:.1f} s")
    print(f"tepe GPU belleği (eğitim, B = {B}) {bellek_egitim:.2f} GB; eşik < 6 GB: {bellek_egitim < 6}")
    print(f"kontrol noktası örnekleme + FID toplam {ornek_suresi:.1f} s")
    ilk, son = kayiplar[:500].mean(), kayiplar[-500:].mean()
    orta = kayiplar[2000:2500].mean()
    print(f"kayıp: ilk 500 adım {ilk:.4f}, 2001-2500 {orta:.4f}, son 500 {son:.4f}; "
          f"tek batch kaybının std'si (son 2000 adım) {kayiplar[-2000:].std():.4f}")
    print(f"FID ilk kontrol -> son: {kontrol_sonuc[0][2]:.3f} -> {kontrol_sonuc[-1][2]:.3f} "
          f"(oran {kontrol_sonuc[0][2] / kontrol_sonuc[-1][2]:.1f}); kayıp oranı "
          f"{kontrol_sonuc[0][1] / kontrol_sonuc[-1][1]:.2f}; eşik FID düştü: {kontrol_sonuc[-1][2] < kontrol_sonuc[0][2]}")
    print(f"EMA'da başlangıç ağırlığının payı gamma^N: 0,9999^{ADIM} = {0.9999 ** ADIM:.4f}, "
          f"0,999^{ADIM} = {0.999 ** ADIM:.2e}")

    # ============================================================ 4. son modeller
    print("\n=== 4. Son modeller: ham, EMA 0,999, EMA 0,9999 (1000 adım, aynı gürültü) ===")
    torch.cuda.reset_peak_memory_stats()
    son_ornek = {}
    for ad, m in [("ham", model), ("EMA 0,999", ema_999), ("EMA 0,9999", ema_9999)]:
        if ad == "EMA 0,999":                  # son kontrol noktasının örnekleri: aynı model, aynı tohum
            xs, sure = son_kontrol_ornek, float("nan")
        else:
            gs = torch.Generator(device=cihaz).manual_seed(1)
            t1 = time.time()
            xs = ddpm_ornekle(m, N_FID, beta.to(cihaz).float(), alfa.to(cihaz).float(),
                              abar.to(cihaz).float(), gs, cihaz)
            torch.cuda.synchronize()
            sure = time.time() - t1
        fid, sayim, guven = degerlendir(sinif, xs, mu_ref, S_ref)
        son_ornek[ad] = (xs, fid)
        sure_yazi = (f"{N_FID} örnek {sure:.1f} s ({flop_ornek / sure / 1e12:.1f} TFLOP/s)" if sure == sure
                     else "son kontrol noktasının örnekleri")
        print(f"{ad:10s}: FID {fid:7.3f} | sınıf sayımı {sayim} | ort. en büyük olasılık {guven:.3f} | {sure_yazi}")
    bellek_ornek = torch.cuda.max_memory_allocated() / 2**30
    print(f"tepe GPU belleği (örnekleme, batch {N_FID}) {bellek_ornek:.2f} GB")
    en_iyi = min(son_ornek, key=lambda k: son_ornek[k][1])
    secilen = ema_999 if en_iyi == "EMA 0,999" else (ema_9999 if en_iyi == "EMA 0,9999" else model)
    print(f"en düşük FID: {en_iyi}; kaydedilen model bu")
    xs_sec = son_ornek[en_iyi][0]
    _, sayim, _ = degerlendir(sinif, xs_sec, mu_ref, S_ref)
    print(f"eşik: her rakam örneklerin en az %5'i: {min(sayim) >= 0.05 * N_FID} (en az {min(sayim)})")
    disari = (xs_sec < -1) | (xs_sec > 1)
    print(f"örnek aralığı: en küçük {xs_sec.min().item():.3f}, en büyük {xs_sec.max().item():.3f}; [-1, 1] dışı "
          f"piksel oranı {disari.float().mean().item():.4f}, en az bir pikseli taşan örnek oranı "
          f"{disari.flatten(1).any(1).float().mean().item():.4f}")
    T_GRAF = [1, 2, 5, 10, 20, 50, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000]
    tk_bas = t_kaybi(UNet(**ayar).to(cihaz), T_GRAF[:1])
    tk_son = t_kaybi(secilen, T_GRAF)
    print(f"t'ye göre MSE ({en_iyi}): " + ", ".join(f"t={t}: {v:.4f}" for t, v in zip(T_GRAF, tk_son)))
    print(f"eğitilmemiş model (çıktı 0) MSE = {tk_bas[0]:.4f}  (E||eps||^2 / D = 1)")
    print(f"t düzgün örneklenince beklenen kayıp (1000 t'nin ortalaması, ara değerleme): "
          f"{np.interp(np.arange(1, 1001), T_GRAF, tk_son).mean():.4f}")

    # ============================================================ 5. şekiller
    print("\n=== 5. Şekiller ===")
    izle = {t: None for t in [1000, 800, 600, 400, 200, 100, 50, 1]}
    gs = torch.Generator(device=cihaz).manual_seed(3)
    ddpm_ornekle(secilen, 1, beta.to(cihaz).float(), alfa.to(cihaz).float(), abar.to(cihaz).float(),
                 gs, cihaz, izle=izle)
    fig, ax = plt.subplots(2, len(izle), figsize=(1.4 * len(izle), 3.2))
    for k, t in enumerate(izle):
        xt_, x0_ = izle[t]
        ax[0, k].imshow(((xt_[0, 0].clamp(-1, 1) + 1) / 2).numpy(), cmap="gray", vmin=0, vmax=1)
        ax[1, k].imshow(((x0_[0, 0].clamp(-1, 1) + 1) / 2).numpy(), cmap="gray", vmin=0, vmax=1)
        ax[0, k].set_title(f"t = {t}", fontsize=9)
        for a_ in ax[:, k]:
            a_.axis("off")
    ax[0, 0].text(-8, 14, "x_t", fontsize=9, ha="right", va="center")
    ax[1, 0].text(-8, 14, "x0 kestirimi", fontsize=9, ha="right", va="center")
    fig.tight_layout()
    fig.savefig(CIKTI / "0009_ilerleme.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(1, 3, figsize=(12, 4.3))
    for a_, ad in zip(ax, ["ham", "EMA 0,999", "EMA 0,9999"]):
        a_.imshow(izgara(son_ornek[ad][0][:100], 10), cmap="gray", vmin=0, vmax=1)
        a_.set_title(f"{ad}: FID {son_ornek[ad][1]:.2f}".replace(".", ","), fontsize=10)
        a_.axis("off")
    fig.tight_layout()
    fig.savefig(CIKTI / "0009_ornekler.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    kay = np.convolve(kayiplar, np.ones(200) / 200, mode="valid")
    ax[0].plot(np.arange(1, ADIM + 1), kayiplar, color="0.8", lw=0.5, label="tek batch")
    ax[0].plot(np.arange(200, ADIM + 1), kay, color="C0", lw=1.5, label="200 adım ortalaması")
    ax[0].set_ylim(0, 0.12)
    ax[0].set_xlabel("adım")
    ax[0].set_ylabel("MSE kaybı", color="C0")
    a2 = ax[0].twinx()
    a2.plot([k[0] for k in kontrol_sonuc], [k[2] for k in kontrol_sonuc], "o-", color="C3")
    a2.set_yscale("log")
    a2.set_ylabel("FID (EMA 0,999, log ölçek)", color="C3")
    ax[0].legend(loc="upper center", fontsize=8)
    ax[0].set_title("Kayıp düz, FID düşüyor")
    ax[1].plot(T_GRAF, tk_son, "o-", color="C2")
    ax[1].set_xscale("log")
    ax[1].set_yscale("log")
    ax[1].set_xlabel("t")
    ax[1].set_ylabel("MSE(eps, eps_theta)")
    ax[1].set_title("t'ye göre kayıp (son model, test)")
    ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(CIKTI / "0009_kayip_fid.png", dpi=120)
    plt.close(fig)
    print("şekiller: 0009_ornekler.png, 0009_ilerleme.png, 0009_kayip_fid.png")

    # ============================================================ 6. kayıt
    print("\n=== 6. Kayıt ve yeniden yükleme ===")
    torch.save({"ayar": ayar, "durum": secilen.state_dict(), "T": 1000, "beta_1": 1e-4, "beta_T": 0.02,
                "veri_olcek": "[-1, 1]", "adim": ADIM, "secilen": en_iyi,
                "aciklama": "Ders 0009 DDPM U-Net (eps tahmini), MNIST 1x28x28, doğrusal takvim"}, AGIRLIK)
    m2, kayit = ddpm_yukle(cihaz)
    with torch.no_grad():
        xd = torch.randn(8, 1, 28, 28, device=cihaz, generator=torch.Generator(device=cihaz).manual_seed(4))
        td = torch.tensor([1, 2, 10, 100, 300, 600, 900, 1000], device=cihaz)
        fark = (m2(xd, td) - secilen(xd, td)).abs().max().item()
    print(f"kayıt: {AGIRLIK.name} ({AGIRLIK.stat().st_size / 2**20:.1f} MB), seçilen {kayit['secilen']}, "
          f"yeniden yükleme farkı {fark:.2e}; eşik 0: {fark == 0}")
    print(f"toplam süre {time.time() - t_bas:.1f} s")


if __name__ == "__main__":
    main()
