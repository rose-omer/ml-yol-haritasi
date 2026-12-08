# ====================================================================== 7. 2B karışım
baslik("7. 2B Gauss karışımı: 1/5 N((-5,-5), I) + 4/5 N((5,5), I)")
MERKEZ = np.array([[-5.0, -5.0], [5.0, 5.0]])
AGIRLIK = np.array([0.2, 0.8])


def karisim_ornek(n, r):
    k = r.choice(2, size=n, p=AGIRLIK)
    return MERKEZ[k] + r.standard_normal((n, 2))


def analitik_skor(x, sigma):
    """q_sigma = sum_k w_k N(mu_k, (1+sigma^2) I) için grad ln q_sigma. x: (n,2)."""
    v = 1.0 + sigma ** 2
    d2 = ((x[:, None, :] - MERKEZ[None]) ** 2).sum(-1)               # (n, 2)
    lg = np.log(AGIRLIK)[None] - d2 / (2 * v)
    lg -= lg.max(1, keepdims=True)
    r = np.exp(lg)
    r /= r.sum(1, keepdims=True)
    return -(r[:, :, None] * (x[:, None, :] - MERKEZ[None])).sum(1) / v


def ln_q_2b(x, sigma):
    v = 1.0 + sigma ** 2
    d2 = ((x[:, None, :] - MERKEZ[None]) ** 2).sum(-1)
    lg = np.log(AGIRLIK)[None] - d2 / (2 * v) - np.log(2 * math.pi * v)
    m = lg.max(1)
    return m + np.log(np.exp(lg - m[:, None]).sum(1))


# analitik skoru sonlu farkla doğrula
xs_ = np.array([[0.3, -1.2], [4.0, 6.0], [-2.0, 2.5]])
sf = np.zeros_like(xs_)
for j in range(2):
    e = np.zeros(2); e[j] = 1e-5
    sf[:, j] = (ln_q_2b(xs_ + e, 1.0) - ln_q_2b(xs_ - e, 1.0)) / 2e-5
print("analitik skor - sonlu fark (sigma = 1), en büyük |fark| =", np.abs(analitik_skor(xs_, 1.0) - sf).max())
# karışım ağırlığı skordan görünmez: tepe civarında ve uçta
for p_ in ([-5.0, -5.0], [5.0, 5.0], [0.0, 0.0]):
    print(f"  skor(sigma=0) @ {p_} = {analitik_skor(np.array([p_]), 0.0)[0]}")
print("  Ağırlık değişince (0.2/0.8 -> 0.5/0.5) mod merkezindeki skor aynı kalır; yalnız ortadaki bölgede değişir.")


def langevin_np(skor_fn, x, adim, T, r):
    for _ in range(T):
        x = x + adim / 2 * skor_fn(x) + math.sqrt(adim) * r.standard_normal(x.shape)
    return x


def tavlanmis_np(skor_fn, x, sigmalar, eps, T, r, ara=False):
    kayit = []
    for sg_ in sigmalar:
        al = eps * sg_ ** 2 / sigmalar[-1] ** 2
        for _ in range(T):
            x = x + al / 2 * skor_fn(x, sg_) + math.sqrt(al) * r.standard_normal(x.shape)
        if ara:
            kayit.append(x.copy())
    return (x, kayit) if ara else x


def olcut(x, ref, r):
    """mod payı (x1+x2>0), baskın mod içi std, merkeze en yakın mesafe medyanı, dilimli W1."""
    pay = float(np.mean(x.sum(1) > 0))
    ust = x[x.sum(1) > 0]
    std = float(np.sqrt(((ust - MERKEZ[1]) ** 2).mean())) if len(ust) else float("nan")
    dmin = np.min(np.linalg.norm(x[:, None] - MERKEZ[None], axis=-1), axis=1)
    w1 = 0.0
    for _ in range(64):
        u = r.standard_normal(2); u /= np.linalg.norm(u)
        w1 += wasserstein_distance(x @ u, ref @ u)
    return pay, std, float(np.median(dmin)), w1 / 64


NS = 2000
ref = karisim_ornek(20000, np.random.default_rng(123))
print(f"referans (tam örnekleme): mod payı = {olcut(ref, ref, np.random.default_rng(5))[0]:.4f} (kuram 0.8)")

r1 = np.random.default_rng(10)
bas = r1.uniform(-8, 8, (NS, 2))
SONUC = {}
# (a) Langevin, makale ayarı: eps = 0.1, T = 1000, 1B... (2B) düzgün başlangıç
xL = langevin_np(lambda x: analitik_skor(x, 0.0), bas.copy(), 0.1, 1000, np.random.default_rng(11))
SONUC["Langevin (analitik, T=1000)"] = (xL, olcut(xL, ref, np.random.default_rng(5)))
# (b) Langevin uzun
xL2 = langevin_np(lambda x: analitik_skor(x, 0.0), bas.copy(), 0.1, 10000, np.random.default_rng(12))
SONUC["Langevin (analitik, T=10000)"] = (xL2, olcut(xL2, ref, np.random.default_rng(5)))
# (c) tavlanmış, analitik skor
L, S1, SL = 10, 10.0, 0.1
sigmalar = S1 * (SL / S1) ** (np.arange(L) / (L - 1))
EPS, T = 0.005, 100
print("\nsigma_i (geometrik, L=10):", np.round(sigmalar, 4))
print("alpha_i = eps sigma_i^2/sigma_L^2 (eps = 0.005):", np.round(EPS * sigmalar ** 2 / SL ** 2, 4))
print("oran sigma_i/sigma_{i+1} =", round(float(sigmalar[0] / sigmalar[1]), 4))
xA, ara = tavlanmis_np(analitik_skor, bas.copy(), sigmalar, EPS, T, np.random.default_rng(13), ara=True)
SONUC["Tavlanmış (analitik, 10x100)"] = (xA, olcut(xA, ref, np.random.default_rng(5)))
print("tavlanmış Langevin, analitik skor: düzey başına mod payı (kuram 0.8):")
for i, xi in enumerate(ara):
    c_ = 10.0 / math.sqrt(2 * (1 + sigmalar[i] ** 2))
    kuram_pay = AGIRLIK[1] * norm.cdf(c_) + AGIRLIK[0] * norm.cdf(-c_)
    print(f"   i = {i + 1:>2}  sigma = {sigmalar[i]:7.4f}  pay = {np.mean(xi.sum(1) > 0):.4f}  (q_sigma kuramı {kuram_pay:.4f})")
# (c2) adım sayısı ve düzey sayısı duyarlılığı (analitik skor)
print("duyarlılık (analitik skor, N = 2000): düzey sayısı L, düzey başına adım T -> mod payı")
for L2, T2 in ((10, 100), (10, 400), (20, 100), (20, 400)):
    sg2 = S1 * (SL / S1) ** (np.arange(L2) / (L2 - 1))
    x2 = tavlanmis_np(analitik_skor, bas.copy(), sg2, EPS, T2, np.random.default_rng(20 + L2 + T2))
    print(f"   L = {L2:>2}, T = {T2:>3}: mod payı = {np.mean(x2.sum(1) > 0):.4f}")
# (d) tek düzey, küçük gürültü: sigma_L ile (T=1000)
xK = langevin_np(lambda x: analitik_skor(x, SL), bas.copy(), 0.1, 1000, np.random.default_rng(14))
