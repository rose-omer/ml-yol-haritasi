"""Ders 0003 — Yeniden parametreleme ve VAE eğitimi.

Bölümler:
  1. Elle örnekler: iki kestirici (2 örnek), KL kapalı biçimi, Bernoulli ve Gauss olabilirliği,
     VQ düz geçirgen gradyanı.
  2. 1B oyuncak: iki kestiricinin varyansı, kapalı biçimle karşılaştırma, sabit kaydırmanın etkisi.
  3. MNIST'te evrişimli VAE: gizil boyut 2 ve 16 (beta = 1).
  4. Eğitilmiş VAE'de iki gradyan kestiricisinin varyansı.
  5. Beta taraması ve KL ısınması (gizil 16): yeniden kurma, KL, etkin boyut.
  6. Gizil uzayda doğrusal ara değerleme; şekiller; ağırlıkların kaydı (Ders 0018 kullanır).

Çalıştırma (GPU kuralı, asama-6/kaynaklar/ortak.md):
  python araclar/gpu_calistir.py asama-5/.venv-gpu/Scripts/python.exe asama-6/kod/0003_vae_egitim.py

Ders 0018 modeli şöyle yükler:
  import importlib.util
  spec = importlib.util.spec_from_file_location("v3", "asama-6/kod/0003_vae_egitim.py")
  v3 = importlib.util.module_from_spec(spec); spec.loader.exec_module(v3)
  model = v3.vae_yukle(gizil=16)          # eval kipinde, CPU
"""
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
AGIRLIK = CIKTI / "0003_vae.pt"


# ---------------------------------------------------------------- model
class VAE(nn.Module):
    """Evrişimli VAE. Kodlayıcı (mu, ln sigma^2) verir; kod çözücü Bernoulli logit'i verir."""

    def __init__(self, gizil=16):
        super().__init__()
        self.gizil = gizil
        self.kodlayici = nn.Sequential(
            nn.Conv2d(1, 32, 4, 2, 1), nn.ReLU(),     # 28 -> 14
            nn.Conv2d(32, 64, 4, 2, 1), nn.ReLU(),    # 14 -> 7
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 256), nn.ReLU(),
            nn.Linear(256, 2 * gizil),                # [mu | ln sigma^2]
        )
        self.kod_cozucu = nn.Sequential(
            nn.Linear(gizil, 256), nn.ReLU(),
            nn.Linear(256, 64 * 7 * 7), nn.ReLU(),
            nn.Unflatten(1, (64, 7, 7)),
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ReLU(),   # 7 -> 14
            nn.ConvTranspose2d(32, 1, 4, 2, 1),               # 14 -> 28, logit
        )

    def kodla(self, x):
        mu, ln_var = self.kodlayici(x).chunk(2, dim=1)
        return mu, ln_var

    def coz(self, z):
        return self.kod_cozucu(z)                     # logit; olasılık = sigmoid(logit)

    def forward(self, x):
        mu, ln_var = self.kodla(x)
        eps = torch.randn_like(mu)                    # gürültü ağın dışında
        z = mu + torch.exp(0.5 * ln_var) * eps        # yeniden parametreleme
        return self.coz(z), mu, ln_var


def kl_kosegen(mu, ln_var):
    """KL(N(mu, diag sigma^2) || N(0, I)), boyut başına. Toplam için .sum(1)."""
    return 0.5 * (mu ** 2 + ln_var.exp() - 1.0 - ln_var)


def kayip(model, x, beta=1.0):
    """Tek örnekli Monte Carlo negatif ELBO (beta ağırlıklı). Görüntü başına ortalama."""
    logit, mu, ln_var = model(x)
    yk = F.binary_cross_entropy_with_logits(logit, x, reduction="none").sum((1, 2, 3))
    kl = kl_kosegen(mu, ln_var).sum(1)
    return (yk + beta * kl).mean(), yk.mean(), kl.mean()


def vae_yukle(gizil=16, cihaz="cpu"):
    """Ders 0018 için: kaydedilmiş VAE'yi eval kipinde döndürür."""
    kayit = torch.load(AGIRLIK, map_location=cihaz, weights_only=True)
    model = VAE(gizil).to(cihaz)
    model.load_state_dict(kayit[f"gizil_{gizil}"])
    return model.eval()


# ---------------------------------------------------------------- yardımcılar
def mnist(cihaz):
    import torchvision
    x = {}
    for ad, egitim in (("egitim", True), ("test", False)):
        d = torchvision.datasets.MNIST(root=str(VERI), train=egitim, download=True)
        x[ad] = (d.data.float() / 255.0).unsqueeze(1).to(cihaz)    # N x 1 x 28 x 28, [0, 1]
        x[ad + "_y"] = d.targets.to(cihaz)
    return x


def egit(x_egitim, gizil, cihaz, epoch=10, beta=1.0, isinma_epoch=0, tohum=0, B=128, lr=1e-3):
    torch.backends.cudnn.deterministic = True     # aynı tohum -> aynı sayılar (GPU'da da)
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(tohum)
    model = VAE(gizil).to(cihaz)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    N = x_egitim.shape[0]
    adim_epoch = N // B
    adim = 0
    for ep in range(epoch):
        sira = torch.randperm(N, device=cihaz)
        for i in range(adim_epoch):
            xb = x_egitim[sira[i * B:(i + 1) * B]]
            b = beta if isinma_epoch == 0 else beta * min(1.0, adim / (isinma_epoch * adim_epoch))
            L, _, _ = kayip(model, xb, b)
            opt.zero_grad(set_to_none=True)
            L.backward()
            opt.step()
            adim += 1
    return model.eval()


@torch.no_grad()
def degerlendir(model, x_test):
    """Test kümesinde görüntü başına: yeniden kurma (nat), KL (nat), -ELBO, etkin boyut sayısı."""
    torch.manual_seed(123)
    yk, kl, mus = 0.0, 0.0, []
    kl_boyut = torch.zeros(model.gizil, device=x_test.device)
    for i in range(0, x_test.shape[0], 1000):
        xb = x_test[i:i + 1000]
        logit, mu, ln_var = model(xb)
        yk += F.binary_cross_entropy_with_logits(logit, xb, reduction="sum").item()
        k = kl_kosegen(mu, ln_var)
        kl += k.sum().item()
        kl_boyut += k.sum(0)
        mus.append(mu)
    N = x_test.shape[0]
    mu = torch.cat(mus)
    etkin = int((mu.var(0) > 0.01).sum())          # Var_x(E_q[z_j]) > 0,01 olan boyut
    return yk / N, kl / N, (yk + kl) / N, etkin, (kl_boyut / N).cpu().numpy()


def kestirici_varyans(model, x, R=4000, parca=500):
    """Yeniden kurma terimi f(z) = ln p(x|z)'nin (mu, s = ln sigma^2)'ye göre gradyanı.
    Her görüntü ve her boyut için R bağımsız tek örnekli kestirim.
    Döndürür: sözlük, her biri R x B x J tensör."""
    with torch.no_grad():
        mu, ln_var = model.kodla(x)
    sigma = torch.exp(0.5 * ln_var)
    B, J = mu.shape
    xr = x.unsqueeze(0)

    def f_ve_grad(eps):
        z = (mu + sigma * eps).detach().requires_grad_(True)          # Rp x B x J
        logit = model.coz(z.reshape(-1, J)).reshape(eps.shape[0], B, 1, 28, 28)
        f = -F.binary_cross_entropy_with_logits(logit, xr.expand_as(logit),
                                                reduction="none").sum((2, 3, 4))   # Rp x B
        gz, = torch.autograd.grad(f.sum(), z)       # her z bağımsız: toplamın gradyanı = örnek başına gradyan
        return f.detach(), gz

    # taban çizgisi b(x) = E_q[f]: ayrı ve bağımsız 1000 örnekten
    with torch.no_grad():
        eps0 = torch.randn(1000, B, J, device=x.device)
        z0 = mu + sigma * eps0
        logit0 = model.coz(z0.reshape(-1, J)).reshape(1000, B, 1, 28, 28)
        taban = -F.binary_cross_entropy_with_logits(
            logit0, xr.expand_as(logit0), reduction="none").sum((2, 3, 4)).mean(0)   # B

    sonuc = {k: [] for k in ("rep_mu", "rep_s", "rf_mu", "rf_s", "rfb_mu", "rfb_s")}
    for _ in range(R // parca):
        eps = torch.randn(parca, B, J, device=x.device)
        f, gz = f_ve_grad(eps)
        fe = f.unsqueeze(-1)
        sonuc["rep_mu"].append(gz)                                  # dz/dmu = 1
        sonuc["rep_s"].append(gz * eps * 0.5 * sigma)               # dz/ds = sigma*eps/2
        sonuc["rf_mu"].append(fe * eps / sigma)                     # d ln q / dmu = eps/sigma
        sonuc["rf_s"].append(fe * (eps ** 2 - 1) / 2)               # d ln q / ds = (eps^2-1)/2
        fb = fe - taban.view(1, B, 1)
        sonuc["rfb_mu"].append(fb * eps / sigma)
        sonuc["rfb_s"].append(fb * (eps ** 2 - 1) / 2)
    return {k: torch.cat(v) for k, v in sonuc.items()}


# ---------------------------------------------------------------- bölümler
def bolum1():
    print("=== 1. Elle örnekler ===")
    mu, sigma = 1.0, 0.5
    eps = np.array([0.6, -1.2])
    z = mu + sigma * eps
    f = z ** 2
    rep_mu, rep_sigma = 2 * z, 2 * z * eps
    rf_mu, rf_sigma = f * eps / sigma, f * (eps ** 2 - 1) / sigma
    print(f"z = {z}, f = {f}")
    print(f"yeniden param. d/dmu: {rep_mu} ort {rep_mu.mean():.4f} | d/dsigma: {rep_sigma} ort {rep_sigma.mean():.4f}")
    print(f"REINFORCE     d/dmu: {np.round(rf_mu, 4)} ort {rf_mu.mean():.4f} | d/dsigma: {np.round(rf_sigma, 4)} ort {rf_sigma.mean():.4f}")
    print(f"gerçek: d/dmu = 2mu = {2 * mu:.4f}, d/dsigma = 2sigma = {2 * sigma:.4f}")

    # KL kapalı biçimi: mu = (1, 0), sigma^2 = (0.5, 2)
    m = torch.tensor([1.0, 0.0], dtype=torch.float64)
    v = torch.tensor([0.5, 2.0], dtype=torch.float64)
    kl_boyut = kl_kosegen(m, v.log())
    q = torch.distributions.Normal(m, v.sqrt())
    p = torch.distributions.Normal(torch.zeros(2, dtype=torch.float64), torch.ones(2, dtype=torch.float64))
    kl_torch = torch.distributions.kl_divergence(q, p)
    torch.manual_seed(0)
    zz = q.sample((1_000_000,))
    kl_mc = (q.log_prob(zz) - p.log_prob(zz)).sum(1)
    print(f"KL boyut başına (kapalı biçim): {kl_boyut.numpy().round(6)} toplam {kl_boyut.sum():.6f}")
    print(f"KL torch.distributions: {kl_torch.sum():.6f} | Monte Carlo (10^6): {kl_mc.mean():.4f} "
          f"+- {kl_mc.std() / 1000:.4f}")

    # Bernoulli olabilirliği = -BCE; Gauss olabilirliği = -MSE/(2 sigma^2) + sabit
    x = torch.tensor([1.0, 0.0])
    y = torch.tensor([0.8, 0.3])
    ln_p = (x * y.log() + (1 - x) * (1 - y).log()).sum()
    bce = F.binary_cross_entropy(y, x, reduction="sum")
    print(f"Bernoulli ln p = {ln_p:.6f}, BCE = {bce:.6f}")
    x = torch.tensor([0.9, 0.1, 0.5])
    xh = torch.tensor([0.7, 0.2, 0.5])
    for var in (1.0, 0.1):
        ln_p = torch.distributions.Normal(xh, math.sqrt(var)).log_prob(x).sum()
        formul = -0.5 * 3 * math.log(2 * math.pi * var) - ((x - xh) ** 2).sum() / (2 * var)
        print(f"Gauss sigma^2={var}: ln p = {ln_p:.6f}, formül = {formul:.6f}, "
              f"SSE = {((x - xh) ** 2).sum():.4f}, KL'nin eşdeğer ağırlığı 2 sigma^2 = {2 * var}")

    # VQ: düz geçirgen gradyan ve kayıp terimlerinin gradyanı
    e = torch.tensor([[0.0, 0.0], [1.0, 1.0], [2.0, 0.0]], requires_grad=True)   # kod kitabı
    ze = torch.tensor([[0.9, 0.7]], requires_grad=True)                          # kodlayıcı çıktısı
    k = torch.cdist(ze, e).argmin(1)
    q = e[k]
    zq = ze + (q - ze).detach()                    # ileri: q, geri: kimlik
    hedef = torch.tensor([[1.5, 0.5]])
    yk = ((zq - hedef) ** 2).sum()
    yk.backward(retain_graph=True)
    print(f"VQ: en yakın kod k = {k.item()}, z_q = {zq.detach().numpy()}, "
          f"dL/dz_e = {ze.grad.numpy()} (= dL/dz_q = 2(z_q - hedef))")
    ze.grad = None
    e.grad = None
    kod_kayip = ((ze.detach() - e[k]) ** 2).sum()
    taahhut = 0.25 * ((ze - e[k].detach()) ** 2).sum()
    (kod_kayip + taahhut).backward()
    print(f"VQ kod kitabı kaybı + 0,25 taahhüt: dL/de_k = {e.grad[k].numpy()}, dL/dz_e = {ze.grad.numpy()}")


def bolum2():
    print("\n=== 2. 1B oyuncak: f(z) = z^2 + c, z ~ N(mu, sigma^2), mu = 1, sigma = 0,5 ===")
    torch.manual_seed(1)
    mu, sigma, n = 1.0, 0.5, 1_000_000
    eps = torch.randn(n, dtype=torch.float64)
    z = mu + sigma * eps
    satirlar = []
    for c in (0.0, -10.0, -100.0):
        f = z ** 2 + c
        rep = 2 * z
        rf = f * eps / sigma
        kapali = (mu ** 4 + 18 * mu ** 2 * sigma ** 2 + 15 * sigma ** 4) / sigma ** 2 - 4 * mu ** 2 \
            + c ** 2 / sigma ** 2 + 2 * c * (mu ** 2 + 3 * sigma ** 2) / sigma ** 2
        print(f"c = {c:7.1f}: ort rep {rep.mean():.4f} rf {rf.mean():.4f} | var rep {rep.var():.4f} "
              f"(kapalı {4 * sigma ** 2:.4f}) rf {rf.var():.2f} (kapalı {kapali:.2f}) oran {rf.var() / rep.var():.1f}")
        satirlar.append((c, rep.var().item(), rf.var().item(), kapali))
    return satirlar


def main():
    t0 = time.time()
    CIKTI.mkdir(parents=True, exist_ok=True)
    cihaz = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"torch {torch.__version__}, cihaz {cihaz}")
    bolum1()
    oyuncak = bolum2()

    print("\n=== 3. MNIST evrişimli VAE (beta = 1, 10 epoch, Adam 1e-3, B = 128) ===")
    veri = mnist(cihaz)
    modeller, sonuclar = {}, {}
    for J in (2, 16):
        t = time.time()
        modeller[J] = egit(veri["egitim"], J, cihaz)
        yk, kl, nelbo, etkin, klb = degerlendir(modeller[J], veri["test"])
        sonuclar[J] = (yk, kl, nelbo, etkin, klb)
        print(f"gizil {J:2d}: test yeniden kurma {yk:.2f} nat, KL {kl:.2f} nat, -ELBO {nelbo:.2f} nat, "
              f"etkin boyut {etkin}/{J}, süre {time.time() - t:.1f} s")
    print(f"eşik: -ELBO(16) < -ELBO(2): {sonuclar[16][2] < sonuclar[2][2]}")

    print("\n=== 4. Eğitilmiş VAE'de (gizil 2) gradyan kestiricilerinin varyansı, R = 4000, 16 görüntü ===")
    torch.manual_seed(7)
    xv = veri["test"][:16]
    g = kestirici_varyans(modeller[2], xv)
    R = g["rep_mu"].shape[0]
    for p in ("mu", "s"):
        ort_rep, ort_rf = g[f"rep_{p}"].mean(0), g[f"rf_{p}"].mean(0)
        var_rep, var_rf, var_rfb = (g[f"{k}_{p}"].var(0) for k in ("rep", "rf", "rfb"))
        z_ist = ((ort_rf - ort_rep).abs() / torch.sqrt((var_rf + var_rep) / R)).max().item()
        print(f"{p:2s}: ort. varyans rep {var_rep.mean():.4g}, REINFORCE {var_rf.mean():.4g}, "
              f"taban çizgili {var_rfb.mean():.4g} | oran (medyan) rf/rep {(var_rf / var_rep).median():.0f}, "
              f"rfb/rep {(var_rfb / var_rep).median():.1f} | en büyük |fark|/SH {z_ist:.2f}")
    f_ort = (-F.binary_cross_entropy_with_logits(modeller[2](xv)[0], xv, reduction="none")
             .sum((1, 2, 3))).mean().item()
    print(f"f = ln p(x|z) tipik değeri: {f_ort:.1f} nat; eşik: iki kestiricinin ortalaması 4 SH içinde")

    print("\n=== 5. Beta taraması ve KL ısınması (gizil 16, 10 epoch) ===")
    deneyler = [("beta=0,25", dict(beta=0.25)), ("beta=1", None), ("beta=4", dict(beta=4.0)),
                ("beta=1, ısınma 3 ep", dict(beta=1.0, isinma_epoch=3))]
    beta_sonuc = {}
    for ad, ayar in deneyler:
        if ayar is None:
            m, s_ = modeller[16], sonuclar[16]
        else:
            m = egit(veri["egitim"], 16, cihaz, **ayar)
            s_ = degerlendir(m, veri["test"])
        beta_sonuc[ad] = (m, s_)
        print(f"{ad:20s}: yeniden kurma {s_[0]:7.2f}, KL {s_[1]:6.2f}, -ELBO(beta=1) {s_[2]:7.2f}, "
              f"etkin boyut {s_[3]:2d}/16, boyut KL > 0,1 nat: {(s_[4] > 0.1).sum()}")

    print("\n=== 6. Ara değerleme ve kayıt ===")
    x_t, y_t = veri["test"], veri["test_y"]
    i1 = int((y_t == 1).nonzero()[0])
    i2 = int((y_t == 7).nonzero()[0])
    i3 = int((y_t == 3).nonzero()[0])
    i4 = int((y_t == 8).nonzero()[0])
    with torch.no_grad():
        ara = {}
        for J in (2, 16):
            satir = []
            for a, b in ((i1, i2), (i3, i4)):
                za = modeller[J].kodla(x_t[a:a + 1])[0]
                zb = modeller[J].kodla(x_t[b:b + 1])[0]
                tl = torch.linspace(0, 1, 10, device=cihaz).view(-1, 1)
                satir.append(torch.sigmoid(modeller[J].coz((1 - tl) * za + tl * zb)))
            ara[J] = satir
        # kodlayıcı ortalamaları arasında ara noktaların normu (gizil 16); örnek z'nin normu değil
        za = modeller[16].kodla(x_t[i1:i1 + 1])[0]
        zb = modeller[16].kodla(x_t[i2:i2 + 1])[0]
        normlar = [((1 - t) * za + t * zb).norm().item() for t in (0.0, 0.5, 1.0)]
        print(f"gizil 16, 1 -> 7: ||z|| t=0: {normlar[0]:.2f}, t=0,5: {normlar[1]:.2f}, t=1: {normlar[2]:.2f}")
        # ara görüntülerin pürüzsüzlüğü: ardışık kareler arası ortalama mutlak fark
        fark = (ara[16][0][1:] - ara[16][0][:-1]).abs().mean((1, 2, 3)).cpu().numpy()
        print(f"ardışık kare farkı (gizil 16, 1 -> 7): en küçük {fark.min():.4f}, en büyük {fark.max():.4f}")

    torch.save({"gizil_2": {k: v.cpu() for k, v in modeller[2].state_dict().items()},
                "gizil_16": {k: v.cpu() for k, v in modeller[16].state_dict().items()}}, AGIRLIK)
    geri = vae_yukle(16)
    with torch.no_grad():
        fark = (geri.kodla(x_t[:8].cpu())[0] - modeller[16].kodla(x_t[:8])[0].cpu()).abs().max().item()
    print(f"kayıt: {AGIRLIK.name}, yeniden yükleme farkı {fark:.2e}")

    sekiller(veri, modeller, beta_sonuc, ara, oyuncak, cihaz)
    print(f"toplam süre {time.time() - t0:.1f} s")


def sekiller(veri, modeller, beta_sonuc, ara, oyuncak, cihaz):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def izgara(goruntuler, satir):
        g = goruntuler.squeeze(1).cpu().numpy()
        n = g.shape[0] // satir
        return np.vstack([np.hstack(list(g[r * n:(r + 1) * n])) for r in range(satir)])

    x = veri["test"][:10]
    torch.manual_seed(3)
    with torch.no_grad():
        r2 = torch.sigmoid(modeller[2].coz(modeller[2].kodla(x)[0]))
        r16 = torch.sigmoid(modeller[16].coz(modeller[16].kodla(x)[0]))
        ornek = torch.sigmoid(modeller[16].coz(torch.randn(10, 16, device=cihaz)))
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.imshow(izgara(torch.cat([x, r2, r16, ornek]), 4), cmap="gray")
    ax.set_yticks([14, 42, 70, 98], ["girdi", "gizil 2", "gizil 16", "önselden\nörnek (16)"])
    ax.set_xticks([])
    ax.set_title("Yeniden kurma (kodlayıcı ortalaması μ) ve önselden örnek")
    fig.tight_layout()
    fig.savefig(CIKTI / "0003_yeniden_kurma.png", dpi=130)
    plt.close(fig)

    # gizil 2: test kümesinde mu'lar ve kod çözücü manifoldu
    from scipy.stats import norm
    with torch.no_grad():
        mu = torch.cat([modeller[2].kodla(veri["test"][i:i + 2000])[0] for i in range(0, 10000, 2000)]).cpu()
        u = norm.ppf(np.linspace(0.05, 0.95, 15))
        zz = torch.tensor([[a, b] for b in u[::-1] for a in u], dtype=torch.float32, device=cihaz)
        man = torch.sigmoid(modeller[2].coz(zz))
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.8))
    sc = ax[0].scatter(mu[:, 0], mu[:, 1], c=veri["test_y"].cpu(), cmap="tab10", s=2)
    fig.colorbar(sc, ax=ax[0], ticks=range(10))
    ax[0].set_xlabel("μ₁")
    ax[0].set_ylabel("μ₂")
    ax[0].set_title("Test kümesi: kodlayıcı ortalaması (gizil 2)")
    ax[1].imshow(izgara(man, 15), cmap="gray")
    ax[1].set_axis_off()
    ax[1].set_title("Kod çözücü: z = Φ⁻¹(u), u ∈ [0,05; 0,95]²")
    fig.tight_layout()
    fig.savefig(CIKTI / "0003_gizil_2b.png", dpi=130)
    plt.close(fig)

    # ara değerleme
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.imshow(izgara(torch.cat(ara[2] + ara[16]), 4), cmap="gray")
    ax.set_yticks([14, 42, 70, 98], ["gizil 2\n1→7", "gizil 2\n3→8", "gizil 16\n1→7", "gizil 16\n3→8"])
    ax.set_xticks([])
    ax.set_title(r"Gizil uzayda doğrusal ara değerleme $z = (1-t)\mu_a + t\mu_b$, t = 0 … 1")
    fig.tight_layout()
    fig.savefig(CIKTI / "0003_ara_degerleme.png", dpi=130)
    plt.close(fig)

    # beta: yeniden kurmalar ve boyut başına KL
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1.3, 1]})
    sira = []
    with torch.no_grad():
        for ad in ("beta=0,25", "beta=1", "beta=4"):
            m = beta_sonuc[ad][0]
            sira.append(torch.sigmoid(m.coz(m.kodla(x[:8])[0])))
    ax[0].imshow(izgara(torch.cat([x[:8]] + sira), 4), cmap="gray")
    ax[0].set_yticks([14, 42, 70, 98], ["girdi", "β = 0,25", "β = 1", "β = 4"])
    ax[0].set_xticks([])
    ax[0].set_title("β arttıkça yeniden kurma bulanıklaşır")
    gen = 0.2
    for k, ad in enumerate(beta_sonuc):
        klb = np.sort(beta_sonuc[ad][1][4])[::-1]
        ax[1].bar(np.arange(16) + (k - 1.5) * gen, klb, width=gen, label=ad)
    ax[1].set_yscale("log")
    ax[1].set_ylim(3e-4, 60)                      # üstte lejant için boşluk
    ax[1].set_xlabel("gizil boyut (KL'ye göre sıralı)")
    ax[1].set_ylabel("ortalama KL (nat)")
    ax[1].set_title("Boyut başına KL")
    ax[1].legend(fontsize=8, ncol=2, loc="upper center")
    fig.tight_layout()
    fig.savefig(CIKTI / "0003_beta.png", dpi=130)
    plt.close(fig)

    # oyuncak varyans
    fig, ax = plt.subplots(figsize=(6, 3.6))
    c = [r[0] for r in oyuncak]
    ax.bar(np.arange(3) - 0.2, [r[1] for r in oyuncak], 0.4, label="yeniden parametreleme")
    ax.bar(np.arange(3) + 0.2, [r[2] for r in oyuncak], 0.4, label="REINFORCE")
    ax.scatter(np.arange(3) + 0.2, [r[3] for r in oyuncak], color="k", zorder=3, label="kapalı biçim")
    ax.set_yscale("log")
    ax.set_xticks(range(3), [f"c = {int(v)}" for v in c])
    ax.set_ylabel("d/dμ kestiricisinin varyansı")
    ax.set_title("f(z) = z² + c, μ = 1, σ = 0,5, tek örnek")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(CIKTI / "0003_varyans.png", dpi=130)
    plt.close(fig)
    print("şekiller: 0003_yeniden_kurma.png, 0003_gizil_2b.png, 0003_ara_degerleme.png, "
          "0003_beta.png, 0003_varyans.png")


if __name__ == "__main__":
    main()
