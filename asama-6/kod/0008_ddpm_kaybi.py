"""Ders 0008 — DDPM kaybı: ELBO'dan basit kayba.

Bölümler:
  1. Elle örnek (T = 3): ELBO terimleri L_T, L_{t-1}, L_0; doğrusal ters modelde kapalı biçim -ln p(x0);
     Monte Carlo ile iki yazımın (DDPM (3) ve (5)) karşılaştırılması ve varyans farkı
  2. Bayes yeniden yazımı: q(x_t|x_{t-1}) = q(x_{t-1}|x_t,x0) q(x_t|x0) / q(x_{t-1}|x0)
  3. Aynı kovaryanslı iki Gauss arasındaki KL = ||m1 - m2||^2 / (2 sigma^2)
  4. epsilon-parametreleme: (1/(2 sigma_t^2)) ||mu~ - mu_theta||^2 = lambda_t ||eps - eps_theta||^2 (D = 784, T = 1000)
  5. Doğrusal takvimde ELBO ağırlığı lambda_t, SNR biçimi, L_T (bit/boyut), L_simple'ın örtük ağırlığı
  6. L_0 ayrık kod çözücüsü: kova olasılığı ve "yoğunluk x kova genişliği" yaklaşımı
  7. epsilon / x0 / v dönüşümleri: gidiş-dönüş, kayıp eşitlikleri, diffusers ile karşılaştırma, hata büyümesi
  8. min-SNR ağırlığının üç parametrelemedeki karşılığı
Yalnız CPU (NumPy float64 ve PyTorch CPU), yaklaşık 20-30 saniye (diffusers içe aktarması dahil). Tohum sabit.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
from scipy import stats
import torch

CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
rng = np.random.default_rng(0)             # tohum sabit
torch.manual_seed(0)
LN2PI = np.log(2 * np.pi)
VIRGUL = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))   # eksen sayılarında ondalık virgül


def esik(ad, deger, sinir):
    """Bir doğrulama satırı yazar: değer sınırın altındaysa TAMAM, değilse HATA."""
    durum = "TAMAM" if deger < sinir else "HATA"
    print(f"  {ad:<56s} {deger:.2e}  (< {sinir:.2g})  {durum}")
    assert deger < sinir, ad


def ln_normal(x, m, v):
    """ln N(x; m, v); v varyanstır (1B, broadcast)."""
    return -0.5 * (LN2PI + np.log(v) + (x - m) ** 2 / v)


def kl_gauss(m1, v1, m2, v2):
    """KL(N(m1, v1) || N(m2, v2)), 1B kapalı biçim."""
    return 0.5 * (v1 / v2 + (m1 - m2) ** 2 / v2 - 1.0 + np.log(v2 / v1))


def takvim(beta):
    """beta_1..beta_T -> alpha_t, abar_t ve abar_{t-1} (abar_0 = 1). Dizi indisi i = t - 1."""
    beta = np.asarray(beta, dtype=np.float64)
    alpha = 1.0 - beta
    abar = np.cumprod(alpha)
    abar_onceki = np.concatenate([[1.0], abar[:-1]])
    return alpha, abar, abar_onceki


def sonsal_katsayi(beta):
    """q(x_{t-1}|x_t, x0) = N(c0 x0 + ct x_t, beta~): DDPM (6)-(7)."""
    alpha, abar, abar_onceki = takvim(beta)
    c0 = np.sqrt(abar_onceki) * beta / (1 - abar)
    ct = np.sqrt(alpha) * (1 - abar_onceki) / (1 - abar)
    beta_t = (1 - abar_onceki) / (1 - abar) * beta
    return c0, ct, beta_t


# ---------------------------------------------------------------- 1. Elle örnek, T = 3
def elbo_terimleri(x0, beta, c, sigma2):
    """Doğrusal ters model: eps_theta(x_t, t) = c_t x_t, p_theta(x_{t-1}|x_t) = N(g_t x_t, sigma2_t).

    Döndürür: L_T, [L_1, ..., L_{T-1}] (t = 2..T), L_0 ve aynı L_{t-1}'in epsilon yazımı.
    """
    alpha, abar, _ = takvim(beta)
    a, s = np.sqrt(abar), np.sqrt(1 - abar)
    g = (1 - beta * c / s) / np.sqrt(alpha)                      # mu_theta = g_t x_t (DDPM (11))
    c0, ct, beta_t = sonsal_katsayi(beta)
    LT = kl_gauss(a[-1] * x0, s[-1] ** 2, 0.0, 1.0)
    L_ara, L_ara_eps = [], []
    for i in range(1, len(beta)):                                # i = t - 1, t = 2..T
        # ortalama farkı d = c0 x0 + (ct - g) x_t, x_t ~ N(a x0, s^2)
        k = ct[i] - g[i]
        Ed2 = (c0[i] * x0 + k * a[i] * x0) ** 2 + k ** 2 * s[i] ** 2
        C = 0.5 * (beta_t[i] / sigma2[i] - 1 + np.log(sigma2[i] / beta_t[i]))
        L_ara.append(Ed2 / (2 * sigma2[i]) + C)
        lam = beta[i] ** 2 / (2 * sigma2[i] * alpha[i] * (1 - abar[i]))      # DDPM (12)
        Ee2 = c[i] ** 2 * a[i] ** 2 * x0 ** 2 + (c[i] * s[i] - 1) ** 2         # E (eps_theta - eps)^2
        L_ara_eps.append(lam * Ee2 + C)
    Ed2 = (x0 - g[0] * a[0] * x0) ** 2 + g[0] ** 2 * s[0] ** 2               # E (x0 - g_1 x_1)^2
    L0 = 0.5 * (LN2PI + np.log(sigma2[0])) + Ed2 / (2 * sigma2[0])
    return LT, np.array(L_ara), L0, np.array(L_ara_eps), g


def model_nll(x0, beta, c, sigma2):
    """Doğrusal Gauss ters zincirin marjinali: x_T ~ N(0,1), x_{t-1} = g_t x_t + sigma_t z -> p(x0) = N(0, v0)."""
    _, _, _, _, g = elbo_terimleri(x0, beta, c, sigma2)
    v = 1.0
    for i in reversed(range(len(beta))):
        v = g[i] ** 2 * v + sigma2[i]
    return -ln_normal(x0, 0.0, v), v


print("1. Elle örnek: T = 3, beta = (0.1, 0.2, 0.5), x0 = 1, sigma_t^2 = beta_t")
b3 = np.array([0.1, 0.2, 0.5])
al3, ab3, ab3o = takvim(b3)
c0_3, ct_3, bt_3 = sonsal_katsayi(b3)
print(f"  alpha = {al3},  abar = {ab3}")
print(f"  SNR(t) = abar/(1-abar) = {ab3 / (1 - ab3)}")
print(f"  sonsal: c0 = {c0_3[1:]}, ct = {ct_3[1:]}, beta~ = {bt_3[1:]}  (t = 2, 3)")
x0 = 1.0
modeller = {"A: eps = s_t x_t (N(0,1) verisi için en iyi)": np.sqrt(1 - ab3),
            "B: eps = 0.5 s_t x_t": 0.5 * np.sqrt(1 - ab3),
            "C: eps = 0 (gürültüyü yok sayar)": np.zeros(3)}
lam3 = b3 / (2 * al3 * (1 - ab3))
print(f"  lambda_t = beta^2/(2 sigma^2 alpha (1-abar)) = {lam3}  (t = 1, 2, 3; t = 1 değeri L_0'ın katsayısı)")
for ad, c in modeller.items():
    LT, Lara, L0, Lara_eps, g = elbo_terimleri(x0, b3, c, b3)
    L = LT + Lara.sum() + L0
    nll, v0 = model_nll(x0, b3, c, b3)
    print(f"  {ad}")
    print(f"    g_t = {g}   (mu_theta = g_t x_t)")
    print(f"    L_3 = {LT:.6f}  L_2 = {Lara[1]:.6f}  L_1 = {Lara[0]:.6f}  L_0 = {L0:.6f}  ->  L = {L:.6f}")
    print(f"    model: p(x0) = N(0, {v0:.6f}),  -ln p(x0) = {nll:.6f},  boşluk L - (-ln p) = {L - nll:.6f}")
    esik("    |L_{t-1} (ortalama farkı) - L_{t-1} (epsilon yazımı)|", np.max(np.abs(Lara - Lara_eps)), 1e-12)
    assert L - nll > -1e-12

# Monte Carlo: DDPM (3) doğrudan yazım ile DDPM (5) KL yazımı, model B
c = modeller["B: eps = 0.5 s_t x_t"]
LT, Lara, L0, _, g = elbo_terimleri(x0, b3, c, b3)
L_kapali = LT + Lara.sum() + L0
N = 1_000_000
xs = [np.full(N, x0)]
for i in range(3):                                               # ileri zincir q(x_t|x_{t-1})
    xs.append(np.sqrt(al3[i]) * xs[-1] + np.sqrt(b3[i]) * rng.standard_normal(N))
# (3): -ln p(x_T) - sum_t ln [p_theta(x_{t-1}|x_t) / q(x_t|x_{t-1})]
dogrudan = -ln_normal(xs[3], 0.0, 1.0)
for i in range(3):
    t = i + 1
    dogrudan -= ln_normal(xs[t - 1], g[i] * xs[t], b3[i]) - ln_normal(xs[t], np.sqrt(al3[i]) * xs[t - 1], b3[i])
# (5): L_T + sum_{t>1} KL(q(x_{t-1}|x_t,x0) || p_theta) (örnek x_t'de kapalı) - ln p_theta(x0|x1)
ayrik = np.full(N, LT) - ln_normal(x0, g[0] * xs[1], b3[0])
for i in range(1, 3):
    t = i + 1
    ayrik += kl_gauss(c0_3[i] * x0 + ct_3[i] * xs[t], bt_3[i], g[i] * xs[t], b3[i])
for ad, d in [("DDPM (3) doğrudan", dogrudan), ("DDPM (5) KL yazımı", ayrik)]:
    se = d.std() / np.sqrt(N)
    print(f"  {ad:<20s}: ortalama = {d.mean():.6f} +- {se:.6f}, örnek std = {d.std():.4f}  (kapalı L = {L_kapali:.6f})")
    esik(f"    |MC - kapalı| / SE ({ad})", abs(d.mean() - L_kapali) / se, 4.0)
print(f"  kayıp değerinin varyansı: (3) {dogrudan.var():.4f}, (5) {ayrik.var():.4f}")
# Gradyan: theta = g_t (ters ortalamanın katsayısı). Terim t'nin g_t'ye göre türevi, iki yazımda:
#   (3): -d/dg ln N(x_{t-1}; g x_t, sigma^2) = -(x_{t-1} - g x_t) x_t / sigma^2   (x_{t-1} örneklenir)
#   (5): d/dg KL = -(mu~(x_t, x0) - g x_t) x_t / sigma^2                           (x_{t-1} üzerinde tam beklenti)
print("  g_t'ye göre gradyan, terim t (t = 2, 3): (5), (3)'ün x_t'ye koşullu beklenen değeridir")
for i in range(1, 3):
    t = i + 1
    gr3 = -(xs[t - 1] - g[i] * xs[t]) * xs[t] / b3[i]
    gr5 = -(c0_3[i] * x0 + ct_3[i] * xs[t] - g[i] * xs[t]) * xs[t] / b3[i]
    print(f"    t = {t}: ortalama (3) {gr3.mean():.4f}, (5) {gr5.mean():.4f};  varyans (3) {gr3.var():.4f}, "
          f"(5) {gr5.var():.4f}, oran {gr3.var() / gr5.var():.2f}")
    esik(f"    t = {t}: |ort(3) - ort(5)| / SE", abs(gr3.mean() - gr5.mean()) / (gr3.std() / np.sqrt(N)), 4.0)
    assert gr5.var() < gr3.var()

# ---------------------------------------------------------------- 2. Bayes yeniden yazımı
print("\n2. Bayes: q(x_t|x_{t-1}) = q(x_{t-1}|x_t,x0) q(x_t|x0) / q(x_{t-1}|x0), T = 3")
en_buyuk = 0.0
n = 100_000
X0, Xo, Xt = rng.normal(0, 1.5, n), rng.normal(0, 1.5, n), rng.normal(0, 1.5, n)
for i in range(1, 3):                                            # t = 2, 3
    sol = ln_normal(Xt, np.sqrt(al3[i]) * Xo, b3[i])
    sag = (ln_normal(Xo, c0_3[i] * X0 + ct_3[i] * Xt, bt_3[i]) + ln_normal(Xt, np.sqrt(ab3[i]) * X0, 1 - ab3[i])
           - ln_normal(Xo, np.sqrt(ab3[i - 1]) * X0, 1 - ab3[i - 1]))
    en_buyuk = max(en_buyuk, np.max(np.abs(sol - sag)))
esik("max |ln sol - ln sağ| (10^5 rastgele nokta, t = 2, 3)", en_buyuk, 1e-10)
# örnek başına: (3)'teki log oranı = (21)'deki log oranı (beklenen değer almadan önce)
sag21 = -(ln_normal(xs[3], 0, 1) - ln_normal(xs[3], np.sqrt(ab3[2]) * x0, 1 - ab3[2])) - ln_normal(x0, g[0] * xs[1], b3[0])
for i in range(1, 3):
    t = i + 1
    sag21 -= ln_normal(xs[t - 1], g[i] * xs[t], b3[i]) - ln_normal(xs[t - 1], c0_3[i] * x0 + ct_3[i] * xs[t], bt_3[i])
esik("örnek başına |(18) - (21)| (10^6 örnek)", np.max(np.abs(dogrudan - sag21)), 1e-9)

# ---------------------------------------------------------------- 3. Aynı kovaryanslı Gauss KL
print("\n3. KL(N(m1, sigma^2 I) || N(m2, sigma^2 I)) = ||m1 - m2||^2 / (2 sigma^2), D = 784")
D = 784
m1, m2 = rng.normal(0, 1, D), rng.normal(0, 1, D)
for v1, v2 in [(0.04, 0.04), (0.03, 0.04)]:
    genel = 0.5 * (D * v1 / v2 + np.sum((m1 - m2) ** 2) / v2 - D + D * np.log(v2 / v1))   # LUO (86)
    kare = np.sum((m1 - m2) ** 2) / (2 * v2)
    C = 0.5 * D * (v1 / v2 - 1 + np.log(v2 / v1))
    print(f"  v1 = {v1}, v2 = {v2}: genel formül = {genel:.6f}, ||m1-m2||^2/(2 v2) = {kare:.6f}, C = {C:.6f}")
    esik("    |genel - (kare + C)|", abs(genel - kare - C), 1e-9)
# Monte Carlo: E_q[ln q - ln p], eşit varyans
z = m1 + np.sqrt(0.04) * rng.standard_normal((20_000, D))
fark = (ln_normal(z, m1, 0.04) - ln_normal(z, m2, 0.04)).sum(axis=1)
se = fark.std() / np.sqrt(fark.size)
print(f"  Monte Carlo (2*10^4 örnek): {fark.mean():.3f} +- {se:.3f}, kapalı = {np.sum((m1 - m2) ** 2) / 0.08:.3f}")
esik("  |MC - kapalı| / SE", abs(fark.mean() - np.sum((m1 - m2) ** 2) / 0.08) / se, 4.0)

# ---------------------------------------------------------------- 4. epsilon-parametreleme, T = 1000
print("\n4. (1/(2 sigma_t^2))||mu~ - mu_theta||^2 = lambda_t ||eps - eps_theta||^2, doğrusal takvim, D = 784")
T = 1000
beta = np.linspace(1e-4, 0.02, T)                                # DDPM §4
alpha, abar, abar_o = takvim(beta)
c0, ct, beta_t = sonsal_katsayi(beta)
for ad, sig2 in [("sigma^2 = beta", beta), ("sigma^2 = beta~", beta_t)]:
    en_buyuk = 0.0
    for i in range(1, T):                                        # t = 2..T
        x0v, eps, eps_th = rng.uniform(-1, 1, D), rng.standard_normal(D), rng.standard_normal(D)
        xt = np.sqrt(abar[i]) * x0v + np.sqrt(1 - abar[i]) * eps
        mu_q = c0[i] * x0v + ct[i] * xt                          # DDPM (7)
        mu_th = (xt - beta[i] / np.sqrt(1 - abar[i]) * eps_th) / np.sqrt(alpha[i])   # DDPM (11)
        sol = np.sum((mu_q - mu_th) ** 2) / (2 * sig2[i])
        lam = beta[i] ** 2 / (2 * sig2[i] * alpha[i] * (1 - abar[i]))                # DDPM (12)
        sag = lam * np.sum((eps - eps_th) ** 2)
        en_buyuk = max(en_buyuk, abs(sol - sag) / sag)
    esik(f"max göreli fark, t = 2..1000 ({ad})", en_buyuk, 1e-9)

# ---------------------------------------------------------------- 5. Ağırlıklar
print("\n5. Doğrusal takvim (beta: 1e-4 -> 0.02, T = 1000): ELBO ağırlığı ve L_simple")
snr = abar / (1 - abar)
snr_o = np.concatenate([[np.inf], snr[:-1]])                     # SNR(t-1), SNR(0) = sonsuz
lam_b = beta / (2 * alpha * (1 - abar))                          # sigma^2 = beta
lam_bt = np.full(T, np.nan)
lam_bt[1:] = beta[1:] / (2 * alpha[1:] * (1 - abar_o[1:]))        # sigma^2 = beta~ (t >= 2)
lam_snr = 0.5 * (snr_o[1:] / snr[1:] - 1)
esik("max |lambda (beta~) - 0.5 (SNR(t-1)/SNR(t) - 1)| / lambda", np.max(np.abs(lam_bt[1:] - lam_snr) / lam_snr), 1e-9)
print(f"  {'t':>5s} {'abar_t':>10s} {'SNR(t)':>11s} {'lam(beta)':>10s} {'lam(beta~)':>10s}")
for t in [1, 2, 10, 50, 100, 250, 500, 750, 1000]:
    i = t - 1
    lbt = "—" if t == 1 else f"{lam_bt[i]:.5f}"
    print(f"  {t:5d} {abar[i]:10.6f} {snr[i]:11.4f} {lam_b[i]:10.5f} {lbt:>10s}")
print(f"  t = 1: lambda(beta) = {lam_b[0]:.6f} = 1/(2 alpha_1) = {1 / (2 * alpha[0]):.6f}")
print(f"  lambda(beta~)_2 / lambda(beta~)_1000 = {lam_bt[1] / lam_bt[-1]:.1f},  "
      f"lambda(beta)_1 / lambda(beta)_1000 = {lam_b[0] / lam_b[-1]:.1f}")
pay_elbo = lam_bt[1:] / np.sum(lam_bt[1:])                       # t = 2..T içinde ELBO payı
oran = (1 / (T - 1)) / pay_elbo                                  # L_simple'ın örtük ağırlığı (ELBO'ya göre)
i_max = int(np.argmax(oran))
print(f"  L_simple payı / ELBO payı: t = 2'de {oran[0]:.4f}, t = {i_max + 2}'de en büyük {oran[i_max]:.3f}, "
      f"t = 1000'de {oran[-1]:.3f}")
for sinir in [10, 100, 500]:
    print(f"  t <= {sinir:4d}: ELBO ağırlığının payı = {np.sum(pay_elbo[:sinir - 1]):.3f},  "
          f"L_simple'ın payı = {(sinir - 1) / (T - 1):.3f}")
for xk in [0.0, 0.25, 1.0]:
    LT1 = 0.5 * (abar[-1] * xk - abar[-1] - np.log(1 - abar[-1]))
    print(f"  L_T, x0^2 = {xk:4.2f}: {LT1:.3e} nat/boyut = {LT1 / np.log(2):.3e} bit/boyut")
print(f"  abar_T = {abar[-1]:.4e}")

# ---------------------------------------------------------------- 6. L_0 ayrık kod çözücüsü
print("\n6. L_0 ayrık kod çözücüsü (DDPM (13)): sigma_1 = sqrt(beta_1) = 0.01, kova genişliği 2/255")
s1 = np.sqrt(beta[0])
print(f"  {'piksel':>6s} {'x0':>9s} {'mu':>9s} {'P(kova)':>9s} {'yoğ.*gen.':>10s} {'-lnP':>8s} {'yaklaşık':>9s}")
for piksel, kaydir in [(128, 0.0), (128, 0.003), (128, 0.006), (0, 0.0), (255, -0.004)]:
    xk = 2 * piksel / 255 - 1
    mu = xk + kaydir
    ust = np.inf if piksel == 255 else xk + 1 / 255
    alt = -np.inf if piksel == 0 else xk - 1 / 255
    P = stats.norm.cdf((ust - mu) / s1) - stats.norm.cdf((alt - mu) / s1)
    yak = stats.norm.pdf(xk, mu, s1) * 2 / 255
    print(f"  {piksel:6d} {xk:9.5f} {mu:9.5f} {P:9.5f} {yak:10.5f} {-np.log(P):8.4f} {-np.log(yak):9.4f}")

# ---------------------------------------------------------------- 7. epsilon / x0 / v dönüşümleri
print("\n7. epsilon / x0 / v dönüşümleri (PyTorch, B = 64, 1x28x28)")
ab_t = torch.tensor(abar, dtype=torch.float64)


def donusum_testi(dtype):
    B = 64
    x0t = torch.rand(B, 1, 28, 28, dtype=torch.float64) * 2 - 1
    eps = torch.randn(B, 1, 28, 28, dtype=torch.float64)
    t = torch.randint(1, T + 1, (B,))
    a = ab_t[t - 1].sqrt().view(B, 1, 1, 1)
    s = (1 - ab_t[t - 1]).sqrt().view(B, 1, 1, 1)
    x0t, eps, a, s = x0t.to(dtype), eps.to(dtype), a.to(dtype), s.to(dtype)
    xt = a * x0t + s * eps
    v = a * eps - s * x0t                                         # v tanımı (2202.00512 §4)
    hatalar = {
        "x0 <- (x_t - s eps)/a": (xt - s * eps) / a - x0t,
        "eps <- (x_t - a x0)/s": (xt - a * x0t) / s - eps,
        "x0 <- a x_t - s v": a * xt - s * v - x0t,
        "eps <- s x_t + a v": s * xt + a * v - eps,
        "v <- (a x_t - x0)/s": (a * xt - x0t) / s - v,
    }
    return {k: h.abs().max().item() for k, h in hatalar.items()}, (x0t, eps, xt, v, a, s, t)


h64, (x0t, eps, xt, v, a, s, tt) = donusum_testi(torch.float64)
for ad, h in h64.items():
    esik(f"float64 gidiş-dönüş {ad}", h, 1e-12)
h32, _ = donusum_testi(torch.float32)
print("  float32 gidiş-dönüş en büyük hatalar: " + ", ".join(f"{k.split(' ')[0]}: {h:.1e}" for k, h in h32.items()))
# Kayıp eşitlikleri: ağ x0'ı delta hatasıyla tahmin etsin; aynı tahmin eps ve v cinsinden yazılır
x0_hat = x0t + 0.05 * torch.randn_like(x0t)
eps_hat = (xt - a * x0_hat) / s
v_hat = a * eps_hat - s * x0_hat
snr_b = (a ** 2 / s ** 2).view(-1)
k_x0 = ((x0t - x0_hat) ** 2).sum(dim=(1, 2, 3))
k_eps = ((eps - eps_hat) ** 2).sum(dim=(1, 2, 3))
k_v = ((v - v_hat) ** 2).sum(dim=(1, 2, 3))
esik("göreli fark: ||eps - eps^||^2 ile SNR ||x0 - x0^||^2", ((k_eps - snr_b * k_x0).abs() / (snr_b * k_x0)).max().item(), 1e-10)
esik("göreli fark: ||v - v^||^2 ile (1+SNR) ||x0 - x0^||^2", ((k_v - (1 + snr_b) * k_x0).abs() / ((1 + snr_b) * k_x0)).max().item(), 1e-10)
esik("göreli fark: ||v - v^||^2 ile (1+1/SNR) ||eps - eps^||^2", ((k_v - (1 + 1 / snr_b) * k_eps).abs() / ((1 + 1 / snr_b) * k_eps)).max().item(), 1e-10)

# diffusers DDPMScheduler ile karşılaştırma (aynı doğrusal takvim; diffusers indisi = t - 1)
from diffusers import DDPMScheduler
zam = DDPMScheduler(num_train_timesteps=T, beta_start=1e-4, beta_end=0.02, beta_schedule="linear")
esik("diffusers alphas_cumprod ile abar farkı (float32)", np.max(np.abs(zam.alphas_cumprod.numpy() - abar)), 1e-6)
x0f, epsf = x0t.float(), eps.float()
xt_d = zam.add_noise(x0f, epsf, tt - 1)
v_d = zam.get_velocity(x0f, epsf, tt - 1)
esik("diffusers add_noise ile x_t farkı", (xt_d - xt.float()).abs().max().item(), 1e-5)
esik("diffusers get_velocity ile v farkı", (v_d - v.float()).abs().max().item(), 1e-5)

# Hata büyümesi: ağ çıktısındaki 0,01 RMS hata x0 tahminine nasıl yansır?
print("  ağ çıktısında 0.01 RMS hata -> x0^ hatası (RMS), float64:")
print(f"  {'t':>5s} {'SNR':>10s} {'eps-param':>10s} {'s/a':>9s} {'v-param':>9s} {'s':>7s}")
x0b = torch.rand(4096, dtype=torch.float64) * 2 - 1
for t in [10, 250, 500, 900, 1000]:
    aa, ss = abar[t - 1] ** 0.5, (1 - abar[t - 1]) ** 0.5
    e = torch.randn(4096, dtype=torch.float64)
    xtb = aa * x0b + ss * e
    vb = aa * e - ss * x0b
    gurultu = 0.01 * torch.randn(4096, dtype=torch.float64)
    h_eps = ((xtb - ss * (e + gurultu)) / aa - x0b).pow(2).mean().sqrt().item()
    h_v = (aa * xtb - ss * (vb + gurultu) - x0b).pow(2).mean().sqrt().item()
    print(f"  {t:5d} {snr[t - 1]:10.4g} {h_eps:10.5f} {0.01 * ss / aa:9.5f} {h_v:9.5f} {0.01 * ss:7.5f}")

# ---------------------------------------------------------------- 8. min-SNR
print("\n8. min-SNR (gamma = 5): x0 uzayında w = min(SNR, gamma)")
g5 = 5.0
w_x0 = np.minimum(snr, g5)
w_eps = w_x0 / snr                                               # eps kaybının çarpanı
w_v = w_x0 / (snr + 1)                                           # v kaybının çarpanı
esik("max |w_eps * SNR - w_x0|", np.max(np.abs(w_eps * snr - w_x0)), 1e-12)
esik("max |w_v * (SNR + 1) - w_x0|", np.max(np.abs(w_v * (snr + 1) - w_x0)), 1e-12)
kesisim = int(np.argmax(snr < g5)) + 1
print(f"  SNR(t) < 5 olan ilk t = {kesisim}  (SNR = {snr[kesisim - 1]:.4f})")
print(f"  {'t':>5s} {'SNR':>11s} {'w_x0':>7s} {'w_eps':>8s} {'w_v':>8s}")
for t in [1, 10, 50, kesisim, 300, 1000]:
    i = t - 1
    print(f"  {t:5d} {snr[i]:11.4f} {w_x0[i]:7.4f} {w_eps[i]:8.5f} {w_v[i]:8.5f}")

# ---------------------------------------------------------------- Şekiller
tt_ = np.arange(1, T + 1)
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].semilogy(tt_, lam_b, color="C0", label=r"$\lambda_t$, $\sigma_t^2 = \beta_t$")
ax[0].semilogy(tt_[1:], lam_bt[1:], color="C1", label=r"$\lambda_t$, $\sigma_t^2 = \tilde\beta_t$")
ax[0].axhline(1.0, color="gray", ls=":", lw=1)
ax[0].set_xlabel("t"); ax[0].set_ylabel(r"$\lambda_t$ (log ölçek)")
ax[0].set_title(r"ELBO ağırlığı: $\lambda_t\,\|\epsilon - \epsilon_\theta\|^2$")
ax[0].legend(fontsize=8)
ax[1].semilogy(tt_[1:], pay_elbo, color="C1", label=r"ELBO payı $\lambda_t/\sum_s\lambda_s$")
ax[1].semilogy(tt_[1:], np.full(T - 1, 1 / (T - 1)), color="C2", label=r"$L_{simple}$ payı $1/(T-1)$")
ax2 = ax[1].twinx()
ax2.semilogy(tt_[1:], oran, color="k", ls="--", label="örtük ağırlık = L_simple payı / ELBO payı (sağ eksen)")
ax2.set_ylabel("örtük ağırlık (log, sağ)")
ax2.legend(fontsize=8, loc="lower right")
ax[1].set_xlabel("t"); ax[1].set_ylabel("pay (log ölçek)")
ax[1].set_title("Her t'nin kayıptaki payı (t = 2..1000)")
ax[1].legend(fontsize=8, loc="center right")
fig.tight_layout(); fig.savefig(CIKTI / "0008_elbo_agirligi.png", dpi=120); plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 4.5))
lsnr = np.log(snr)
ax.semilogy(lsnr, snr, color="C0", label=r"$\epsilon$ kaybı: SNR")
ax.semilogy(lsnr, np.ones(T), color="C1", label=r"$x_0$ kaybı: 1")
ax.semilogy(lsnr, 1 + snr, color="C2", label=r"$v$ kaybı: 1 + SNR")
ax.semilogy(lsnr[1:], T * 0.5 * (snr_o[1:] - snr[1:]), color="k", ls="--",
            label=r"ELBO ($\sigma^2=\tilde\beta$): $T\cdot\frac{1}{2}(\mathrm{SNR}_{t-1}-\mathrm{SNR}_t)$")
ax.semilogy(lsnr, w_x0, color="C3", lw=2.5, alpha=0.7, label=r"min-SNR: min(SNR, 5)")
ax.semilogy(lsnr, np.maximum(snr, 1), color="C4", ls=":", label="kesik SNR: max(SNR, 1)")
ax.invert_xaxis()
ax.set_xlabel("ln SNR(t)   (sol: t küçük, az gürültü;  sağ: t büyük, çok gürültü)")
ax.set_ylabel(r"$\|x_0 - \hat x_0\|^2$ çarpanı (log)")
ax.set_title("Örtük ağırlıklar x0 uzayında (doğrusal takvim, T = 1000)")
ax.legend(fontsize=8, loc="lower left")
ax.xaxis.set_major_formatter(VIRGUL)
fig.tight_layout(); fig.savefig(CIKTI / "0008_ortuk_agirliklar.png", dpi=120); plt.close(fig)
print("\nŞekiller: cikti/0008_elbo_agirligi.png, cikti/0008_ortuk_agirliklar.png")
