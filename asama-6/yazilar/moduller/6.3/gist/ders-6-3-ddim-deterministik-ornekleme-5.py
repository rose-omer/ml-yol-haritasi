# ============================================================ 2. makale denetimleri
baslik("2. Makale denetimleri (CPU, float64)")
rng = np.random.default_rng(0)

# 2a. Lemma 1: momentler (tam özyineleme) ve Monte Carlo
print("--- 2a. Lemma 1 (Ek B, (22)-(28)): q_sigma marjinalleri ---")
x0v = 1.5
for kip in (0.0, 0.5, 1.0):
    m = math.sqrt(AB[T]) * x0v
    v = 1 - AB[T]
    enb = 0.0
    kayit = {}
    for t in range(T, 0, -1):
        a0, ce, sg = math.sqrt(AB[t - 1]), None, sigma_eta(AB[t], AB[t - 1], kip)
        ce = math.sqrt(1 - AB[t - 1] - sg ** 2)
        k = ce / math.sqrt(1 - AB[t])
        m = a0 * x0v + k * (m - math.sqrt(AB[t]) * x0v)
        v = k ** 2 * v + sg ** 2
        enb = max(enb, abs(m - math.sqrt(AB[t - 1]) * x0v), abs(v - (1 - AB[t - 1])))
        if t - 1 in (500, 100, 10, 1):
            kayit[t - 1] = (m, v)
    print(f"eta = {kip}: tam özyineleme, t = 999..0 üzerinde teoriden en büyük sapma {enb:.2e}")
n_mc = 200_000
for kip in (0.0, 1.0):
    x = math.sqrt(AB[T]) * x0v + math.sqrt(1 - AB[T]) * rng.standard_normal(n_mc)
    sat = []
    for t in range(T, 0, -1):
        sg = sigma_eta(AB[t], AB[t - 1], kip)
        ce = math.sqrt(1 - AB[t - 1] - sg ** 2)
        x = math.sqrt(AB[t - 1]) * x0v + ce * (x - math.sqrt(AB[t]) * x0v) / math.sqrt(1 - AB[t]) + sg * rng.standard_normal(n_mc)
        if t - 1 == 500:
            sat.append(f"t=500: ort {x.mean():.4f} (kuram {math.sqrt(AB[500]) * x0v:.4f}), var {x.var():.4f} (kuram {1 - AB[500]:.4f}); std. hata: ort {math.sqrt((1 - AB[500]) / n_mc):.4f}, var {(1 - AB[500]) * math.sqrt(2 / n_mc):.4f}")
    print(f"eta = {kip}: Monte Carlo ({n_mc} yol) {sat[0]}; t = 0: ort {x.mean():.4f} (kuram {x0v}), std {x.std():.4f} (kuram 0)")

# 2b. eta = 1 -> DDPM sonsalı (katsayı karşılaştırması, 100 rastgele (t, t') çifti)
print("--- 2b. eta = 1 ve DDPM sonsalı (DDPM (7)) ---")
fark = 0.0
for t in rng.integers(2, T + 1, 100):
    ab_, ap_ = AB[t], AB[t - 1]
    al_, be_ = ab_ / ap_, 1 - ab_ / ap_
    s1 = sigma_eta(ab_, ap_, 1.0)
    c_ = math.sqrt(1 - ap_ - s1 ** 2)
    kx0 = math.sqrt(ap_) - c_ * math.sqrt(ab_) / math.sqrt(1 - ab_)       # x0 katsayısı
    kxt = c_ / math.sqrt(1 - ab_)                                          # x_t katsayısı
    fark = max(fark, abs(kx0 - math.sqrt(ap_) * be_ / (1 - ab_)), abs(kxt - math.sqrt(al_) * (1 - ap_) / (1 - ab_)),
               abs(s1 ** 2 - (1 - ap_) / (1 - ab_) * be_))
print(f"x0 katsayısı, x_t katsayısı ve varyans: DDPM (6)-(7) ile en büyük fark {fark:.2e}")
print(f"1 - abar' - sigma^2 (eta = 1) = abar (1 - abar')^2 / (abar' (1 - abar)) kapalı biçimi, t = 500: "
      f"{1 - AB[499] - sigma_eta(AB[500], AB[499], 1.0) ** 2:.8f} / {AB[500] * (1 - AB[499]) ** 2 / (AB[499] * (1 - AB[500])):.8f}")

# 2c. Teorem 1: KL ağırlığı (Ek B (30)-(35)) — kendi türetmem ile makalenin yazdığı katsayı
print("--- 2c. Teorem 1: KL = gamma ||eps - eps_hat||^2 ---")
d = 5
for kip in (0.5, 1.0):
    for t in (2, 100, 500, 1000):
        ab_, ap_ = AB[t], AB[t - 1]
        sg = sigma_eta(ab_, ap_, kip)
        c_ = math.sqrt(1 - ap_ - sg ** 2)
        x0 = rng.standard_normal(d); ep = rng.standard_normal(d); eph = ep + 0.3 * rng.standard_normal(d)
        xt_ = math.sqrt(ab_) * x0 + math.sqrt(1 - ab_) * ep
        f = (xt_ - math.sqrt(1 - ab_) * eph) / math.sqrt(ab_)
        mu_q = math.sqrt(ap_) * x0 + c_ * (xt_ - math.sqrt(ab_) * x0) / math.sqrt(1 - ab_)
        mu_p = math.sqrt(ap_) * f + c_ * (xt_ - math.sqrt(ab_) * f) / math.sqrt(1 - ab_)
        kl = float(((mu_q - mu_p) ** 2).sum() / (2 * sg ** 2))
        gam = (c_ - math.sqrt(ap_ * (1 - ab_) / ab_)) ** 2 / (2 * sg ** 2)
        gam_mak = 1 / (2 * d * sg ** 2 * ab_)
        e2 = float(((ep - eph) ** 2).sum())
        w_ddpm = (1 - ab_ / ap_) ** 2 / (2 * sg ** 2 * (ab_ / ap_) * (1 - ab_)) if kip == 1.0 else float("nan")
        print(f"eta = {kip}, t = {t:4d}: KL = {kl:.6f}; gamma_t ||.||^2 = {gam * e2:.6f} (gamma_t = {gam:.6g}); "
              f"makalenin (32) katsayısı 1/(2 d sigma^2 abar) = {gam_mak:.6g} ile {gam_mak * e2:.6f}"
              + (f"; DDPM ağırlığı beta^2/(2 sigma^2 alpha (1-abar)) = {w_ddpm:.6g}" if kip == 1.0 else ""))
t = 500
x0 = rng.standard_normal(d); ep = rng.standard_normal(d); eph = ep + 0.3 * rng.standard_normal(d)
xt_ = math.sqrt(AB[t]) * x0 + math.sqrt(1 - AB[t]) * ep
f = (xt_ - math.sqrt(1 - AB[t]) * eph) / math.sqrt(AB[t])
print(f"||x0 - f||^2 = (1 - abar)/abar ||eps - eps_hat||^2 kimliği (t = 500): "
      f"{float(((x0 - f) ** 2).sum()):.6f} / {(1 - AB[t]) / AB[t] * float(((ep - eph) ** 2).sum()):.6f}")

# 2d. ODE denklikleri, tek nokta ve Gauss verisi
print("--- 2d. Euler denklikleri, tek nokta ve Gauss verisinde hata ---")
c0 = 1.2                                            # tek nokta veri
s0 = 0.5                                            # Gauss verisi N(0, s0^2)
xT = 1.0
rho_t = np.sqrt((1 - AB) / AB)
sig2 = lambda t: AB[t] * s0 ** 2 + 1 - AB[t]


def ddim_skaler(eps_fonk, xT, S, sapka15=False):
    tau = zaman_dizisi(S)
    x = xT
    for i in range(S, 0, -1):
        t, tp = int(tau[i]), int(tau[i - 1])
        e = eps_fonk(x, t)
        xb = x / math.sqrt(AB[t])
        if sapka15:
            xb = xb + 0.5 * (rho_t[tp] ** 2 - rho_t[t] ** 2) / rho_t[t] * e
        else:
            xb = xb + (rho_t[tp] - rho_t[t]) * e
        x = xb * math.sqrt(AB[tp])
    return x


eps_dirac = lambda x, t: (x - math.sqrt(AB[t]) * c0) / math.sqrt(1 - AB[t])
eps_gauss = lambda x, t: math.sqrt(1 - AB[t]) * x / sig2(t)
xT_dirac = math.sqrt(AB[T]) * c0 + math.sqrt(1 - AB[T]) * 0.7
print("tek nokta verisi x0 = 1,2, x_T = sqrt(abar_T) 1,2 + sqrt(1 - abar_T) 0,7:")
for S in (1, 2, 10, 100):
    print(f"  S = {S:4d}: DDIM x0 = {ddim_skaler(eps_dirac, xT_dirac, S):.12f}, hata {abs(ddim_skaler(eps_dirac, xT_dirac, S) - c0):.2e}")
print("Gauss verisi N(0; 0,25), x_T = 1, tam eps*; tam ODE haritası x0 = x_T s0 / sigma_T (Ders 0011 alıştırma 2):")
x0_tam = xT * s0 / math.sqrt(sig2(T))
print(f"  x0_tam = {x0_tam:.8f}")
onceki = None
for S in (2, 5, 10, 20, 50, 100, 200, 1000):
    h13 = abs(ddim_skaler(eps_gauss, xT, S) - x0_tam)
    h15 = abs(ddim_skaler(eps_gauss, xT, S, True) - x0_tam)
    print(f"  S = {S:4d}: DDIM (13) hata {h13:.3e}, (15) hata {h15:.3e}"
          + (f", (13) oranı önceki/şimdi {onceki / h13:.2f}" if onceki else ""))
    onceki = h13
