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
