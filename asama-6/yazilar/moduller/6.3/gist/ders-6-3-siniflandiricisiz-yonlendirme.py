"""Ders 0014 — Sınıflandırıcılı ve sınıflandırıcısız yönlendirme.

Bölümler:
  1. Tek boyutlu tam skorlar (CPU, float64): Bayes ayrışımı, örtük sınıflandırıcı, CFG birleşimi,
     p(x|c) p(c|x)^w keskinleşmesi, tam yönlendirilmiş DDIM, hız alanında aynı formül.
  2. Etiket koşullu DDPM: Ders 0009 ağırlıklarından başlayıp etiket düşürme (p_uncond = 0,1) ile ince ayar.
  3. Gürültülü sınıflandırıcı p_phi(c | x_t, t) (sınıflandırıcı yönlendirmesi için).
  4. w taraması (sınıflandırıcısız yönlendirme): FID, doğruluk, IS, çeşitlilik, doygunluk.
  5. Sınıflandırıcı yönlendirmesi ile karşılaştırma.
  6. Örtük sınıflandırıcı denetimi, negatif istem, maliyet (iki geçiş ve tek birleşik geçiş).
  7. Şekiller.

Çalıştırma (GPU kuralı, asama-6/kaynaklar/ortak.md):
  python araclar/gpu_calistir.py asama-5/.venv-gpu/Scripts/python.exe asama-6/kod/0014_yonlendirme.py
"""
import copy
import importlib.util
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

KOK = Path(__file__).resolve().parent
CIKTI = KOK / "cikti"
VERI = KOK.parent / "veri"
T0 = time.time()

spec = importlib.util.spec_from_file_location("d9", KOK / "0009_ddpm_unet.py")
d9 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(d9)                                  # Ders 0009: takvim, UNet, FID, sınıflandırıcı


def baslik(s):
    print("\n" + "=" * 70 + f"\n{s}\n" + "=" * 70)


# ============================================================ 1. tek boyutlu tam skorlar
baslik("1. Tek boyutlu tam skorlar: iki sınıf, p(x|c) = N(c M, 1), M = 1, p(c) = 1/2")
M = 1.0
f64 = torch.float64
beta, alfa, abar = d9.takvim()                               # float64, indis 0 <-> t = 1


def skor_c(x, a, c):
    """p_t(x|c) = N(c sqrt(a) M, 1): veri varyansı 1 olduğundan a + (1 - a) = 1."""
    return -(x - c * math.sqrt(a) * M)


def skor_k(x, a):
    """Karışımın skoru: -x + m tanh(m x), m = sqrt(a) M."""
    m = math.sqrt(a) * M
    return -x + m * torch.tanh(m * x)


def eps_c(x, a, c):
    return -math.sqrt(1 - a) * skor_c(x, a, c)


def eps_k(x, a):
    return -math.sqrt(1 - a) * skor_k(x, a)


a, x1 = 0.5, torch.tensor(1.0, dtype=f64)
m = math.sqrt(a) * M
print(f"abar = {a}, sqrt(abar) = {math.sqrt(a):.6f}, sqrt(1 - abar) = {math.sqrt(1 - a):.6f}, m = sqrt(abar) M = {m:.6f}, x_t = {x1.item()}")
sc, sk_ = skor_c(x1, a, +1).item(), skor_k(x1, a).item()
print(f"skor p(x|c=+): {sc:.6f}; skor p(x): {sk_:.6f}")
post = 1 / (1 + math.exp(-2 * m * x1.item()))
print(f"p(c=+|x) = sigmoid(2 m x) = {post:.6f}; p(c=-|x) = {1 - post:.6f}")
sinif_grad_kapali = 2 * m * (1 - post)
print(f"grad ln p(c=+|x) kapalı biçim 2 m (1 - p) = {sinif_grad_kapali:.6f}; skor farkı {sc - sk_:.6f}")
xg = x1.clone().requires_grad_(True)
lnp_c = -0.5 * (xg - m) ** 2 - 0.5 * math.log(2 * math.pi)
lnp_m = torch.logsumexp(torch.stack([-0.5 * (xg - m) ** 2, -0.5 * (xg + m) ** 2]), 0) - math.log(2) - 0.5 * math.log(2 * math.pi)
ln_post = lnp_c + math.log(0.5) - lnp_m                      # Bayes: ln p(c|x) = ln p(x|c) + ln p(c) - ln p(x)
g_post = torch.autograd.grad(ln_post, xg)[0].item()
print(f"otomatik türev: grad ln p(c=+|x) = {g_post:.6f}; Bayes ayrışımı farkı |{g_post:.6f} - {sc - sk_:.6f}| = {abs(g_post - (sc - sk_)):.2e}")
ec, ek = eps_c(x1, a, +1).item(), eps_k(x1, a).item()
print(f"eps(x,c=+) = -sqrt(1-abar) skor = {ec:.6f}; eps(x) = {ek:.6f}")
ort = -(ec - ek) / math.sqrt(1 - a)
print(f"örtük sınıflandırıcı gradyanı -(eps_c - eps_u)/sqrt(1-abar) = {ort:.6f} (kapalı biçim {sinif_grad_kapali:.6f})")
for w in (0, 1, 3, 7):
    cfg = (1 + w) * ec - w * ek
    cg = -math.sqrt(1 - a) * (sk_ + (1 + w) * (sc - sk_))
    gam = ec + w * (ec - ek)
    print(f"w = {w}: (1+w) eps_c - w eps_u = {cfg:.6f}; -sqrt(1-abar)[skor + (1+w) grad ln p(c|x)] = {cg:.6f}; "
          f"eps_c + w (eps_c - eps_u) = {gam:.6f}; gamma = {1 + w}")

baslik("1b. Keskinleşme: p(x|c) p(c|x)^w, temiz veri (abar = 1), c = +")
xs = torch.linspace(-9, 11, 200001, dtype=f64)
dx = (xs[1] - xs[0]).item()
pxc = torch.exp(-0.5 * (xs - M) ** 2) / math.sqrt(2 * math.pi)
ppost = torch.sigmoid(2 * M * xs)
tilt = {}
for w in (0, 1, 3, 7):
    q = pxc * ppost ** w
    Z = q.sum().item() * dx
    q = q / Z
    mu = (xs * q).sum().item() * dx
    sd = math.sqrt(((xs - mu) ** 2 * q).sum().item() * dx)
    neg = q[xs < 0].sum().item() * dx
    tilt[w] = (mu, sd, neg)
    print(f"w = {w}: Z = {Z:.6f}, ortalama {mu:.6f}, std {sd:.6f}, P(x < 0) = {neg:.6f}")
print(f"w = 0 denetimi: Phi(-1) = {0.5 * math.erfc(1 / math.sqrt(2)):.6f}")

baslik("1c. Tam yönlendirilmiş DDIM (eta = 0, S = 1000), 100000 parçacık, c = +")
S1 = 1000
ts = list(range(1000, 0, -1000 // S1))
g1 = torch.Generator().manual_seed(0)
xT = torch.randn(100000, dtype=f64, generator=g1) + math.sqrt(abar[-1].item()) * M      # p_T(x|c=+) = N(sqrt(abar_T) M, 1)
dagilim = {}
for w in (0, 1, 3, 7):
    x = xT.clone()
    for i, t in enumerate(ts):
        tp = ts[i + 1] if i + 1 < len(ts) else 0
        at = abar[t - 1].item()
        ap = abar[tp - 1].item() if tp > 0 else 1.0
        e_c, e_u = eps_c(x, at, +1), eps_k(x, at)
        e = e_c + w * (e_c - e_u)                                       # (1+w) eps_c - w eps_u
        x0 = (x - math.sqrt(1 - at) * e) / math.sqrt(at)
        x = math.sqrt(ap) * x0 + math.sqrt(1 - ap) * e
    dagilim[w] = x.clone()
    mu, sd, neg = x.mean().item(), x.std().item(), (x < 0).double().mean().item()
    print(f"w = {w}: ortalama {mu:.4f}, std {sd:.4f}, P(x < 0) = {neg:.4f} | p(x|c) p(c|x)^w kuramı: "
          f"{tilt[w][0]:.4f}, {tilt[w][1]:.4f}, {tilt[w][2]:.4f}")

baslik("1d. Hız alanında aynı formül (tau = 0 gürültü, tau = 1 veri; x_tau = tau x1 + (1 - tau) eps)")
tau, xx, w = 0.6, 0.5, 3
V = tau ** 2 + (1 - tau) ** 2                                           # x_tau | c varyansı (veri std'si 1)


def hiz_c(c):
    mu = c * M
    e_x1 = mu + tau * (xx - tau * mu) / V                              # E[x1 | x_tau, c]
    e_ep = (1 - tau) * (xx - tau * mu) / V                             # E[eps | x_tau, c]
    return e_x1 - e_ep, -(xx - tau * mu) / V                           # hız ve skor


vc, sc_ = hiz_c(+1)
vm, sm_ = hiz_c(-1)
lw = np.array([-0.5 * (xx - tau * M) ** 2 / V, -0.5 * (xx + tau * M) ** 2 / V])
pw = np.exp(lw) / np.exp(lw).sum()                                     # p(c | x_tau)
vu, su = pw[0] * vc + pw[1] * vm, pw[0] * sc_ + pw[1] * sm_
print(f"tau = {tau}, x = {xx}, V = {V:.4f}, p(c=+|x_tau) = {pw[0]:.6f}")
print(f"hız v_c = {vc:.6f}, v_u = {vu:.6f}; skor s_c = {sc_:.6f}, s_u = {su:.6f}")
print(f"formül v = (x + (1 - tau) s)/tau: koşullu {(xx + (1 - tau) * sc_) / tau:.6f}, karışım {(xx + (1 - tau) * su) / tau:.6f}")
s_yon = su + (1 + w) * (sc_ - su)
print(f"w = {w}: skordan: (x + (1 - tau) s~)/tau = {(xx + (1 - tau) * s_yon) / tau:.6f}; hızdan: v_u + (1+w)(v_c - v_u) = {vu + (1 + w) * (vc - vu):.6f}")
print(f"katsayı (1 - tau)/tau = {(1 - tau) / tau:.6f}: skor farkı {sc_ - su:.6f} -> hız farkı {vc - vu:.6f} (çarpım {(1 - tau) / tau * (sc_ - su):.6f})")
baslik("1e. Elle örneğin devamı: yönlendirilmiş DDIM adımı; ön bilgi, alıştırma ve sınav sayıları")
ap_ = 0.8
for w in (0, 3):
    e = ec + w * (ec - ek)
    x0h = (x1.item() - math.sqrt(1 - a) * e) / math.sqrt(a)
    xn = math.sqrt(ap_) * x0h + math.sqrt(1 - ap_) * e
    print(f"w = {w}: eps~ = {e:.6f}, x0 kestirimi = {x0h:.6f}, x_(t-1) = {xn:.6f} (abar_t = {a}, abar_(t-1) = {ap_}, x_t = 1)")
print(f"ön bilgi 1: skor = -eps/sqrt(1-abar) = {-0.4 / math.sqrt(0.5):.6f} (eps = 0,4, abar = 0,5)")
pk = np.array([0.9, 0.1])
pb_ = np.array([0.5, 0.5])
print(f"ön bilgi 3: KL(p(y|x)||p(y)) = {(pk * np.log(pk / pb_)).sum():.6f}, exp = {math.exp((pk * np.log(pk / pb_)).sum()):.6f}")
xa, aa, wa = 0.5, 0.5, 2
ma = math.sqrt(aa) * M
pa = 1 / (1 + math.exp(-2 * ma * xa))
sca = -(xa - ma)
ska = -xa + ma * math.tanh(ma * xa)
eca, eka = -math.sqrt(1 - aa) * sca, -math.sqrt(1 - aa) * ska
print(f"alıştırma 1: x = {xa}, abar = {aa}, w = {wa}: m = {ma:.6f}, p(c=+|x) = {pa:.6f}, grad ln p(c|x) = {2 * ma * (1 - pa):.6f} "
      f"(skor farkı {sca - ska:.6f}); eps_c = {eca:.6f}, eps_u = {eka:.6f}, eps~ = {(1 + wa) * eca - wa * eka:.6f}")
pq = np.array([0.6, 0.3, 0.1])
for ss in (1, 2):
    qq = pq ** ss / (pq ** ss).sum()
    print(f"alıştırma 2: s = {ss}: p^s normalize = {np.round(qq, 6)}, entropi = {-(qq * np.log(qq)).sum():.6f}")
print(f"alıştırma 3: eps_c = 0.5, eps_neg = 0.2, gamma = 4: eps~ = {0.2 + 4 * (0.5 - 0.2):.6f}; eps_u = 0.1 ile CFG: {0.5 + 3 * (0.5 - 0.1):.6f}")
for ss in (1, 2, 3):
    qq = np.array([0.8, 0.2]) ** ss / (np.array([0.8, 0.2]) ** ss).sum()
    print(f"keskinleşme örneği: p = (0.8, 0.2), s = {ss}: p^s normalize = {np.round(qq, 6)}")
print(f"sınav 1: eps_c = 0.30, eps_u = 0.10, w = 2: {3 * 0.30 - 2 * 0.10:.6f}; yer değiştirmiş {3 * 0.10 - 2 * 0.30:.6f}")
print(f"sınav 2: guidance_scale = 7.5 -> w = {7.5 - 1}")
print(f"sınav 3: p = (0.5, 0.3, 0.2), s = 2: p^s normalize = {np.round(np.array([0.5, 0.3, 0.2]) ** 2 / (np.array([0.5, 0.3, 0.2]) ** 2).sum(), 6)}")
print(f"sınav 4: sigma = 0.6, eps_c = 0.50, eps_u = 0.20: grad ln p_i = {-(0.50 - 0.20) / 0.6:.6f}")
print(f"sınav 5: tau = 0.8, skor farkı 0.6: hız farkı = (1 - tau)/tau x fark = {(1 - 0.8) / 0.8 * 0.6:.6f}")
print(f"[süre {time.time() - T0:.1f} s]")

# ============================================================ 2. etiket koşullu DDPM
baslik("2. Etiket koşullu DDPM: Ders 0009 ağırlıklarından ince ayar, p_uncond = 0,1")
import torchvision

CIHAZ = "cuda" if torch.cuda.is_available() else "cpu"
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True
print(f"torch {torch.__version__}, cihaz {CIHAZ}, {torch.cuda.get_device_name(0) if CIHAZ == 'cuda' else ''}")
torch.manual_seed(0)
NULL = 10                                                              # koşulsuz etiket
tv = torchvision.datasets.MNIST(root=str(VERI), train=True, download=True)
tt_ = torchvision.datasets.MNIST(root=str(VERI), train=False, download=True)
X = (tv.data.float() / 255 * 2 - 1).unsqueeze(1).to(CIHAZ)
Y = tv.targets.to(CIHAZ)
Xte = (tt_.data.float() / 255 * 2 - 1).unsqueeze(1).to(CIHAZ)
Yte = tt_.targets.to(CIHAZ)
abar_f = abar.float().to(CIHAZ)
abar_l = abar.tolist()

taban_model, kayit = d9.ddpm_yukle(CIHAZ)                              # EMA ağırlıkları, koşulsuz
ayar = dict(kayit["ayar"])
model = d9.UNet(**ayar, sinif_sayisi=10).to(CIHAZ)
eksik, fazla = model.load_state_dict(kayit["durum"], strict=False)
nn.init.zeros_(model.etiket.weight)                                    # başlangıçta etiketin etkisi yok
print(f"yüklenmeyen anahtarlar: {list(eksik)}; fazla anahtar: {list(fazla)}")
with torch.no_grad():
    xd = torch.randn(8, 1, 28, 28, device=CIHAZ)
    td = torch.randint(1, 1001, (8,), device=CIHAZ)
    fark = (model(xd, td, torch.full((8,), 3, device=CIHAZ)) - taban_model(xd, td)).abs().max().item()
print(f"başlangıçta koşullu ağ = Ders 0009 ağı: en büyük |fark| = {fark:.2e}")
print(f"parametre sayısı {sum(p.numel() for p in model.parameters()):,} (Ders 0009: {sum(p.numel() for p in taban_model.parameters()):,}; fark = etiket gömmesi 11 x 256 = {11 * 256})")

ADIM, B, P_UNCOND = 4000, 128, 0.1
ema = copy.deepcopy(model).requires_grad_(False)
diger = [p for n_, p in model.named_parameters() if not n_.startswith("etiket")]
opt = torch.optim.Adam([dict(params=diger, lr=2e-4), dict(params=[model.etiket.weight], lr=2e-3)])   # yeni gömme 10 kat büyük adım
g = torch.Generator(device=CIHAZ).manual_seed(0)
kayip_c, kayip_u = [], []
tt0 = time.time()
for adim in range(1, ADIM + 1):                                        # CFG Algoritma 1
    model.train()
    j = torch.randint(0, len(X), (B,), device=CIHAZ, generator=g)
    x0, y = X[j], Y[j]
    dus = torch.rand(B, device=CIHAZ, generator=g) < P_UNCOND          # satır 3: c <- null, olasılık p_uncond
    y = torch.where(dus, torch.full_like(y, NULL), y)
    t = torch.randint(1, 1001, (B,), device=CIHAZ, generator=g)
    eps = torch.randn(x0.shape, device=CIHAZ, generator=g)
    a = abar_f[t - 1][:, None, None, None]
    xt = a.sqrt() * x0 + (1 - a).sqrt() * eps
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(CIHAZ == "cuda")):
        tah = model(xt, t, y)
    kayip_b = ((tah.float() - eps) ** 2).mean((1, 2, 3))
    kayip = kayip_b.mean()
    opt.zero_grad(set_to_none=True)
    kayip.backward()
    opt.step()
    d9.ema_guncelle(ema, model, 0.998)
    kayip_c.append(kayip_b.detach()[~dus].mean())
    kayip_u.append(kayip_b.detach()[dus].mean() if dus.any() else torch.tensor(float("nan"), device=CIHAZ))
    if adim % 1000 == 0 and adim <= ADIM:
        kc = torch.stack(kayip_c[-500:]).mean().item()
        ku = torch.nanmean(torch.stack(kayip_u[-500:])).item()
        print(f"adım {adim:5d}: koşullu kayıp {kc:.4f}, koşulsuz kayıp {ku:.4f} (son 500 adım), düşürülen etiket oranı {dus.float().mean().item():.3f} (bu batch)")
torch.cuda.synchronize()
egitim_sure = time.time() - tt0
print(f"ince ayar süresi {egitim_sure:.1f} s ({1000 * egitim_sure / ADIM:.1f} ms/adım), adım {ADIM}, B = {B}")
model = ema.eval()
torch.save({"durum": model.state_dict(), "ayar": dict(ayar, sinif_sayisi=10), "adim": ADIM, "p_uncond": P_UNCOND},
           CIKTI / "0014_kosullu.pt")

sk = torch.load(d9.SINIFLANDIRICI, map_location=CIHAZ, weights_only=False)
sinif = d9.Siniflandirici().to(CIHAZ)
sinif.load_state_dict(sk["durum"])
sinif.eval()
mu_ref, S_ref = sk["mu_egitim"], sk["sigma_egitim"]


@torch.no_grad()
def t_kaybi(m, tler, y_tur, n=2000):
    """Sabit test görüntüleri ve gürültüyle t'ye göre MSE. y_tur: 'gercek', 'null' ya da None (etiketsiz ağ)."""
    gt = torch.Generator(device=CIHAZ).manual_seed(123)
    sonuc = []
    for t in tler:
        e = torch.randn(Xte[:n].shape, device=CIHAZ, generator=gt)
        at = abar_f[t - 1]
        xt, tv_ = at.sqrt() * Xte[:n] + (1 - at).sqrt() * e, torch.full((n,), t, device=CIHAZ)
        y = Yte[:n] if y_tur == "gercek" else torch.full((n,), NULL, device=CIHAZ)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(CIHAZ == "cuda")):
            tah = (m(xt, tv_) if y_tur is None else m(xt, tv_, y)).float()
        sonuc.append(F.mse_loss(tah, e).item())
    return sonuc


TL = [10, 100, 300, 500, 800]
print("t:                         ", "  ".join(f"{t:7d}" for t in TL))
print("koşullu ağ, gerçek etiket: ", "  ".join(f"{v:7.4f}" for v in t_kaybi(model, TL, "gercek")))
print("koşullu ağ, null etiket:   ", "  ".join(f"{v:7.4f}" for v in t_kaybi(model, TL, "null")))
print("Ders 0009 ağı (koşulsuz):  ", "  ".join(f"{v:7.4f}" for v in t_kaybi(taban_model, TL, None)))
print(f"[süre {time.time() - T0:.1f} s]")

# ============================================================ 3. gürültülü sınıflandırıcı
baslik("3. Gürültülü sınıflandırıcı p_phi(c | x_t, t)")


class GurultuluSnf(nn.Module):
    """Ders 0001'deki sınıflandırıcıyla aynı gövde; zaman gömmesi her evrişimden sonra kanal sapması olarak eklenir."""
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(1, 32, 3, padding=1)
        self.c2 = nn.Conv2d(32, 64, 3, padding=1)
        self.t1 = nn.Linear(64, 32)
        self.t2 = nn.Linear(64, 64)
        self.f1 = nn.Linear(64 * 7 * 7, 128)
        self.f2 = nn.Linear(128, 10)

    def forward(self, x, t):
        e = d9.zaman_gommesi(t, 64)
        h = F.max_pool2d(F.silu(self.c1(x) + self.t1(e)[:, :, None, None]), 2)
        h = F.max_pool2d(F.silu(self.c2(h) + self.t2(e)[:, :, None, None]), 2)
        return self.f2(F.silu(self.f1(h.flatten(1))))


snf = GurultuluSnf().to(CIHAZ)
opt_s = torch.optim.Adam(snf.parameters(), lr=1e-3)
gs = torch.Generator(device=CIHAZ).manual_seed(1)
ts0 = time.time()
for adim in range(1, 2501):
    j = torch.randint(0, len(X), (256,), device=CIHAZ, generator=gs)
    t = torch.randint(1, 1001, (256,), device=CIHAZ, generator=gs)
    e = torch.randn(X[j].shape, device=CIHAZ, generator=gs)
    at = abar_f[t - 1][:, None, None, None]
    kayip = F.cross_entropy(snf(at.sqrt() * X[j] + (1 - at).sqrt() * e, t), Y[j])
    opt_s.zero_grad(set_to_none=True)
    kayip.backward()
    opt_s.step()
snf.eval()
for p in snf.parameters():
    p.requires_grad_(False)
print(f"eğitim süresi {time.time() - ts0:.1f} s, 2500 adım, B = 256, son kayıp {kayip.item():.4f}")
with torch.no_grad():
    gt = torch.Generator(device=CIHAZ).manual_seed(5)
    for t in (10, 100, 300, 500, 800):
        e = torch.randn(Xte.shape, device=CIHAZ, generator=gt)
        at = abar_f[t - 1]
        dog = (snf(at.sqrt() * Xte + (1 - at).sqrt() * e, torch.full((len(Xte),), t, device=CIHAZ)).argmax(1) == Yte).float().mean().item()
        temiz = (sinif((at.sqrt() * Xte + (1 - at).sqrt() * e + 1) / 2).argmax(1) == Yte).float().mean().item()
        print(f"t = {t:4d}: abar = {at.item():.4f}, gürültülü sınıflandırıcı test doğruluğu {dog:.4f}; "
              f"temiz veride eğitilmiş (Ders 0001) aynı x_t'de {temiz:.4f}")
print(f"[süre {time.time() - T0:.1f} s]")


# ============================================================ örnekleyici ve ölçüler
@torch.no_grad()
def eps_model(x, t, y):
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(CIHAZ == "cuda")):
        return model(x, t, y).float()


def sinif_gradyani(x, t, y):
    """grad_x ln p_phi(y | x_t, t)."""
    with torch.enable_grad():
        x = x.detach().requires_grad_(True)
        lp = F.log_softmax(snf(x, t), 1).gather(1, y[:, None]).sum()
        return torch.autograd.grad(lp, x)[0]


def ornekle(y, xT, S=50, w=0.0, y_neg=None, cg_s=None, cg_taban="kosullu"):
    """DDIM (eta = 0, Ders 0012) ile yönlendirmeli örnekleme.
    w: sınıflandırıcısız yönlendirme, eps = eps_c + w (eps_c - eps_neg); y_neg None ise null etiket.
    cg_s verilirse sınıflandırıcı yönlendirmesi: eps = eps_taban - s sqrt(1 - abar) grad ln p_phi(y|x_t)."""
    n = len(y)
    x = xT.clone()
    ts = list(range(1000, 0, -1000 // S))
    yn = torch.full((n,), NULL, device=CIHAZ) if y_neg is None else y_neg
    for i, t in enumerate(ts):
        tp = ts[i + 1] if i + 1 < len(ts) else 0
        at, ap = abar_l[t - 1], (abar_l[tp - 1] if tp > 0 else 1.0)
        tt = torch.full((n,), t, device=CIHAZ)
        if cg_s is not None:
            yb = y if cg_taban == "kosullu" else torch.full((n,), NULL, device=CIHAZ)
            e = eps_model(x, tt, yb) - cg_s * math.sqrt(1 - at) * sinif_gradyani(x, tt, y)
        elif w == 0:
            e = eps_model(x, tt, y)
        else:
            ec, eu = eps_model(torch.cat([x, x]), torch.cat([tt, tt]), torch.cat([y, yn])).chunk(2)   # tek birleşik geçiş
            e = ec + w * (ec - eu)                                                                  # (1+w) eps_c - w eps_u
        x0 = (x - math.sqrt(1 - at) * e) / math.sqrt(at)
        x = math.sqrt(ap) * x0 + math.sqrt(1 - ap) * e
    return x


@torch.no_grad()
def olcut(x, y):
    """FID (Ders 0001 öznitelikleri), doğruluk, IS, ortalama sınıf içi öznitelik izi, doygunluk."""
    x01 = ((x.clamp(-1, 1) + 1) / 2).float()
    oz = torch.cat([sinif.oznitelik(x01[i:i + 1000]).double().cpu() for i in range(0, len(x01), 1000)]).numpy()
    pr = torch.cat([F.softmax(sinif(x01[i:i + 1000]), 1).double().cpu() for i in range(0, len(x01), 1000)])
    fid = d9.fid_hesapla(oz.mean(0), np.cov(oz, rowvar=False), mu_ref, S_ref)
    yc = y.cpu()
    dogru = (pr.argmax(1) == yc).double().mean().item()
    pb = pr.mean(0)
    isk = math.exp((pr * (pr.clamp_min(1e-12).log() - pb.log())).sum(1).mean().item())
    cesit = float(np.mean([np.trace(np.cov(oz[(yc == c).numpy()], rowvar=False)) for c in range(10)]))
    return dict(fid=fid, dogru=dogru, IS=isk, cesit=cesit, disari=(x.abs() > 1.1).float().mean().item(), tasma=F.relu(x.abs() - 1).mean().item(),
                piksel_std=x.std().item(), guven=pr.max(1).values.mean().item())


N = 2000
yN = torch.arange(N, device=CIHAZ) % 10                                # her sınıftan 200
gx = torch.Generator(device=CIHAZ).manual_seed(7)
xT_N = torch.randn(N, 1, 28, 28, device=CIHAZ, generator=gx)

baslik("4. Sınıflandırıcısız yönlendirme: w taraması (DDIM, S = 50, N = 2000, aynı x_T)")
gercek = []
for tohum in range(3):
    sec = torch.randperm(len(Xte), generator=torch.Generator().manual_seed(tohum))[:N].to(CIHAZ)
    gercek.append(olcut(Xte[sec], Yte[sec]))
print("gerçek test görüntüleri (N = 2000, 3 rastgele alt küme): FID " + ", ".join(f"{r['fid']:.3f}" for r in gercek)
      + f"; IS ort. {np.mean([r['IS'] for r in gercek]):.3f}; doğruluk ort. {np.mean([r['dogru'] for r in gercek]):.4f}; "
      f"çeşitlilik ort. {np.mean([r['cesit'] for r in gercek]):.3f}; |x|>1,1 oranı {np.mean([r['disari'] for r in gercek]):.4f}")
BASLIK = f"{'yöntem':<24}{'FID':>8}{'doğruluk':>10}{'IS':>8}{'çeşitlilik':>12}{'|x|>1,1':>9}{'taşma':>8}{'güven':>8}{'süre s':>8}"
print(BASLIK)
SONUC = {}


def calistir(ad, **kw):
    torch.cuda.synchronize()
    t1 = time.time()
    x = ornekle(yN, xT_N, **kw)
    torch.cuda.synchronize()
    r = olcut(x, yN)
    r["sure"] = time.time() - t1
    SONUC[ad] = r
    print(f"{ad:<24}{r['fid']:8.2f}{r['dogru']:10.4f}{r['IS']:8.3f}{r['cesit']:12.3f}{r['disari']:9.4f}{r['tasma']:8.4f}{r['guven']:8.4f}{r['sure']:8.1f}")
    return x


WLER = [0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0]
for w in WLER:
    calistir(f"CFG w = {w:g}", w=w)
x_ku = ornekle(torch.full((N,), NULL, device=CIHAZ), xT_N, w=0.0)                                # eps(x, null): w = -1
r_ku = olcut(x_ku, yN)
print(f"{'koşulsuz (w = -1)':<24}{r_ku['fid']:8.2f}{r_ku['dogru']:10.4f}{r_ku['IS']:8.3f}{r_ku['cesit']:12.3f}{r_ku['disari']:9.4f}{r_ku['tasma']:8.4f}{r_ku['guven']:8.4f}")
print(f"[süre {time.time() - T0:.1f} s]")

baslik("5. Sınıflandırıcı yönlendirmesi ile karşılaştırma (aynı x_T, S = 50)")
print(BASLIK)
for s in (1.0, 3.0, 7.0):
    calistir(f"SY koşullu ağ, s = {s:g}", cg_s=s, cg_taban="kosullu")
for s in (1.0, 2.0, 4.0, 8.0):
    calistir(f"SY koşulsuz ağ, s = {s:g}", cg_s=s, cg_taban="kosulsuz")
print("eşleme: CFG w = SY (koşullu ağ) s = w = SY (koşulsuz ağ) s = 1 + w")
print(f"[süre {time.time() - T0:.1f} s]")

baslik("6. Örtük sınıflandırıcı denetimi, negatif istem, maliyet")
print("6a. Örtük sınıflandırıcı: en küçük ||eps - eps_theta(x_t, c)||^2 ile sınıf seçimi (test, 1000 görüntü, 4 gürültü çekimi)")
gi = torch.Generator(device=CIHAZ).manual_seed(11)
with torch.no_grad():
    for t in (100, 300, 500):
        at = abar_f[t - 1]
        hata = torch.zeros(1000, 10, device=CIHAZ)
        tt = torch.full((1000,), t, device=CIHAZ)
        for _ in range(4):
            e = torch.randn(Xte[:1000].shape, device=CIHAZ, generator=gi)
            xt = at.sqrt() * Xte[:1000] + (1 - at).sqrt() * e
            for c in range(10):
                hata[:, c] += ((eps_model(xt, tt, torch.full((1000,), c, device=CIHAZ)) - e) ** 2).mean((1, 2, 3))
        dog = (hata.argmin(1) == Yte[:1000]).float().mean().item()
        e = torch.randn(Xte[:1000].shape, device=CIHAZ, generator=gi)                       # tek çekimle gradyan karşılaştırması
        xt = at.sqrt() * Xte[:1000] + (1 - at).sqrt() * e
        ec_ = eps_model(xt, tt, Yte[:1000])
        eu_ = eps_model(xt, tt, torch.full((1000,), NULL, device=CIHAZ))
        g_ort = -(ec_ - eu_).flatten(1) / (1 - at).sqrt()                                   # ln p_i(c|x) gradyanı
        g_snf = sinif_gradyani(xt, tt, Yte[:1000]).flatten(1)                               # ln p_phi(c|x) gradyanı
        cos = F.cosine_similarity(g_ort, g_snf, dim=1).mean().item()
        dog_snf = (snf(xt, tt).argmax(1) == Yte[:1000]).float().mean().item()
        print(f"t = {t:3d} (abar = {at.item():.4f}): örtük sınıflandırıcı doğruluğu {dog:.4f}; ||g_örtük|| ort. {g_ort.norm(dim=1).mean().item():.3f}, "
              f"||g_phi|| ort. {g_snf.norm(dim=1).mean().item():.3f}, kosinüs benzerliği {cos:.4f}; gürültülü sınıflandırıcı (tek çekim) {dog_snf:.4f}")

print("6b. Negatif etiket: artı terim null, eksi terim c_neg: eps = eps(x, c_neg) + gamma (eps(x, null) - eps(x, c_neg)), gamma = 1 + w")
print(f"{'c_neg':<8}" + "".join(f"{'w = ' + str(w) + ' (gamma = ' + str(1 + w) + ')':>20}" for w in (0, 1, 3, 7)) + "   (satır: P(tahmin = c_neg); 1000 örnek)")
for cn in (4, 7):
    n = 1000
    yy = torch.full((n,), NULL, device=CIHAZ)
    xt0 = torch.randn(n, 1, 28, 28, device=CIHAZ, generator=torch.Generator(device=CIHAZ).manual_seed(20 + cn))
    satir = []
    for w in (0.0, 1.0, 3.0, 7.0):
        xs_ = ornekle(yy, xt0, w=w, y_neg=torch.full((n,), cn, device=CIHAZ))
        pred = sinif((xs_.clamp(-1, 1) + 1) / 2).argmax(1)
        satir.append((pred == cn).float().mean().item())
    print(f"{cn:<8}" + "".join(f"{v:20.4f}" for v in satir))

print("6c. Maliyet: B = 2000, bir ağ çağrısı (ms, 10 tekrar)")
with torch.no_grad():
    xb = torch.randn(2000, 1, 28, 28, device=CIHAZ)
    tb = torch.full((2000,), 500, device=CIHAZ)
    yb = yN
    yu = torch.full((2000,), NULL, device=CIHAZ)

    def olc(f, tekrar=10):
        for _ in range(3):
            f()
        torch.cuda.synchronize()
        t1 = time.time()
        for _ in range(tekrar):
            f()
        torch.cuda.synchronize()
        return 1000 * (time.time() - t1) / tekrar
    t_tek = olc(lambda: eps_model(xb, tb, yb))
    t_iki = olc(lambda: (eps_model(xb, tb, yb), eps_model(xb, tb, yu)))
    torch.cuda.reset_peak_memory_stats()
    t_bir = olc(lambda: eps_model(torch.cat([xb, xb]), torch.cat([tb, tb]), torch.cat([yb, yu])))
    bellek_bir = torch.cuda.max_memory_allocated() / 2**30
    torch.cuda.reset_peak_memory_stats()
    olc(lambda: eps_model(xb, tb, yb), 3)
    bellek_tek = torch.cuda.max_memory_allocated() / 2**30
print(f"tek çağrı (yalnız koşullu, w = 0) {t_tek:.1f} ms; iki ayrı çağrı {t_iki:.1f} ms (oran {t_iki / t_tek:.2f}); "
      f"tek birleşik çağrı (2B) {t_bir:.1f} ms (oran {t_bir / t_tek:.2f})")
print(f"tepe bellek: tek çağrı {bellek_tek:.2f} GB, birleşik çağrı {bellek_bir:.2f} GB (oran {bellek_bir / bellek_tek:.2f})")
print(f"örnekleme maliyeti (S = 50): CFG w > 0 için NFE = 2 x 50 = 100 görüntü-başına-ileri-geçiş; w = 0 için 50. Sınıflandırıcı yönlendirmesi: 50 ağ + 50 sınıflandırıcı (ileri + geri)")
print(f"[süre {time.time() - T0:.1f} s]")

# ============================================================ 7. şekiller
baslik("7. Şekiller")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# (a) örnek ızgarası: satır = sınıf, sütun = 8 örnek, aynı x_T, w in {0,1,3,7}
yG = torch.arange(80, device=CIHAZ) // 8
xG = torch.randn(80, 1, 28, 28, device=CIHAZ, generator=torch.Generator(device=CIHAZ).manual_seed(3))
fig, ax = plt.subplots(1, 4, figsize=(14, 4.6))
doyg = {}
for k, w in enumerate((0.0, 1.0, 3.0, 7.0)):
    xs_ = ornekle(yG, xG, w=w)
    doyg[w] = (xs_.abs() > 1.1).float().mean().item()
    ax[k].imshow(d9.izgara(xs_, 10), cmap="gray", vmin=0, vmax=1)
    ax[k].set_title(f"w = {w:g}  (gamma = {1 + w:g})")
    ax[k].axis("off")
fig.tight_layout()
fig.savefig(CIKTI / "0014_ornek_izgarasi.png", dpi=110)
plt.close(fig)
print("ızgara 80 görüntü/panel, |x| > 1,1 oranı: " + ", ".join(f"w = {w:g}: {v:.4f}" for w, v in doyg.items()))

# (b) w eğrileri
cf = [SONUC[f"CFG w = {w:g}"] for w in WLER]
fig, ax = plt.subplots(1, 4, figsize=(14, 3.4))
for a_, anah, bas in zip(ax, ("fid", "dogru", "IS", "cesit"), ("FID (düşük iyi)", "sınıf doğruluğu", "IS (MNIST sınıflandırıcısı)", "sınıf içi çeşitlilik")):
    a_.plot(WLER, [r[anah] for r in cf], "o-", label="CFG")
    a_.set_title(bas)
    a_.set_xlabel("w")
    a_.grid(alpha=.3)
for a_, anah in zip(ax, ("fid", "dogru", "IS", "cesit")):
    a_.plot([1, 3, 7], [SONUC[f"SY koşullu ağ, s = {s:g}"][anah] for s in (1, 3, 7)], "s--", label="SY, koşullu ağ (s = w)")
    a_.plot([1, 3, 7], [SONUC[f"SY koşulsuz ağ, s = {s:g}"][anah] for s in (2, 4, 8)], "^:", label="SY, koşulsuz ağ (s = 1 + w)")
ax[3].axhline(np.mean([r["cesit"] for r in gercek]), color="gray", ls="--", lw=1, label="gerçek veri")
ax[0].legend(fontsize=7)
ax[3].legend(fontsize=7)
fig.tight_layout()
fig.savefig(CIKTI / "0014_w_olcut.png", dpi=110)
plt.close(fig)

# (b2) FID - IS
fig, ax = plt.subplots(figsize=(5.2, 3.8))
ax.plot([r["IS"] for r in cf], [r["fid"] for r in cf], "o-", label="CFG (w = 0 ... 7)")
for r, w in zip(cf, WLER):
    ax.annotate(f"{w:g}", (r["IS"], r["fid"]), fontsize=7, xytext=(3, 3), textcoords="offset points")
ks = [SONUC[f"SY koşullu ağ, s = {s:g}"] for s in (1, 3, 7)]
ku = [SONUC[f"SY koşulsuz ağ, s = {s:g}"] for s in (1, 2, 4, 8)]
ax.plot([r["IS"] for r in ks], [r["fid"] for r in ks], "s--", label="SY, koşullu ağ (s = 1, 3, 7)")
ax.plot([r["IS"] for r in ku], [r["fid"] for r in ku], "^:", label="SY, koşulsuz ağ (s = 1, 2, 4, 8)")
ax.set_xlabel("IS (MNIST sınıflandırıcısı)")
ax.set_ylabel("FID")
ax.grid(alpha=.3)
ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(CIKTI / "0014_fid_is.png", dpi=110)
plt.close(fig)

# (c) tek boyutlu: keskinleşme ve tam DDIM
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
for w in (0, 1, 3, 7):
    q = pxc * ppost ** w
    q = q / (q.sum() * dx)
    ax[0].plot(xs.numpy(), q.numpy(), label=f"w = {w}")
    ax[1].hist(dagilim[w].numpy(), bins=120, range=(-4, 8), density=True, histtype="step", label=f"w = {w}")
ax[0].set_xlim(-4, 8)
ax[0].set_title("p(x|c) p(c|x)^w (kuram)")
ax[1].set_title("tam yönlendirilmiş DDIM (100000 parçacık)")
for a_ in ax:
    a_.set_xlabel("x")
    a_.grid(alpha=.3)
    a_.legend(fontsize=8)
fig.tight_layout()
fig.savefig(CIKTI / "0014_tek_boyut.png", dpi=110)
plt.close(fig)
print("yazıldı: 0014_ornek_izgarasi.png, 0014_w_olcut.png, 0014_fid_is.png, 0014_tek_boyut.png, 0014_kosullu.pt")
print(f"toplam süre: {time.time() - T0:.1f} sn")
