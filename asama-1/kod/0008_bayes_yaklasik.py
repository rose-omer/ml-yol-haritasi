"""Ders 0008 — Bayes çıkarımı ve yaklaşık çıkarım.

Bölümler:
  1. Beta-Bernoulli: posterior, posterior öngörü, kanıt (kapalı biçim ve sayısal integral)
  2. Marjinal olabilirlik ile model karşılaştırma: yazı-tura, Occam etkisi
  3. Çok değişkenli Gauss: Schur tümleyeni ile koşullu dağılım
  4. Bayesçi doğrusal regresyon: posterior, öngörü varyansı, kanıt, derece seçimi
  5. Laplace yaklaşımı: Beta posterior ve kanıt
  6. Monte Carlo ve önem örneklemesi: kanıt tahmini, ağır kuyruk sorunu
  7. Metropolis-Hastings: 3 durumlu zincirde ayrıntılı denge
  8. ELBO: iki yazımın eşitliği
  9. KL(q||p) ile KL(p||q): iki tepeli hedef
 10. Ortalama alan ve koordinat yükselişi (CAVI): 2B Gauss
 11. İki parametreli lojistik regresyon: ızgara, Laplace, Metropolis-Hastings
Yalnız CPU, yaklaşık 15 saniye. Tohum sabit.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np
from scipy import integrate, special, stats

CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
rng = np.random.default_rng(0)             # tohum sabit
np.set_printoptions(precision=6, suppress=True)


def gauss_ln(x, mu, S):
    """ln N(x | mu, S): çok değişkenli Gauss yoğunluğunun logaritması."""
    d = len(mu)
    fark = x - mu
    _, lndet = np.linalg.slogdet(S)
    return -0.5 * (d * np.log(2 * np.pi) + lndet + fark @ np.linalg.solve(S, fark))


def blr_posterior(Phi, y, m0, S0, s2):
    """Bayesçi doğrusal regresyon posterioru (MML 9.43): m_N, S_N."""
    SN = np.linalg.inv(np.linalg.inv(S0) + Phi.T @ Phi / s2)
    mN = SN @ (np.linalg.solve(S0, m0) + Phi.T @ y / s2)
    return mN, SN


def blr_ln_kanit(Phi, y, m0, S0, s2):
    """ln p(y | X) = ln N(y | Phi m0, Phi S0 Phi^T + s2 I) (MML 9.64)."""
    C = Phi @ S0 @ Phi.T + s2 * np.eye(len(y))
    return gauss_ln(y, Phi @ m0, C)


def batch_mcse(x, n_batch=50):
    """Batch ortalamalarıyla Monte Carlo standart hatası (zincir ilintili olduğu için)."""
    b = len(x) // n_batch
    ort = x[: b * n_batch].reshape(n_batch, b).mean(axis=1)
    return ort.std(ddof=1) / np.sqrt(n_batch)


# ---------------------------------------------------------------- 1
print("=== 1. Beta-Bernoulli ===")
a, b = 2.0, 2.0                            # önsel Beta(a, b)
veri = np.array([1, 1, 0, 1, 1])           # N = 5, k = 4
N, k = len(veri), int(veri.sum())
a_N, b_N = a + k, b + N - k                # posterior Beta(a+k, b+N-k)
print(f"N={N} k={k} -> posterior Beta({a_N:g}, {b_N:g})")
print(f"MLE = {k / N:.6f}  MAP = {(a_N - 1) / (a_N + b_N - 2):.6f}  "
      f"posterior ortalama = öngörü p(x=1|D) = {a_N / (a_N + b_N):.6f}")
# kanıt: p(D) = B(a+k, b+N-k) / B(a, b) (dizinin olasılığı; binom katsayısı yok)
kanit_kapali = np.exp(special.betaln(a_N, b_N) - special.betaln(a, b))
kanit_sayisal, _ = integrate.quad(lambda t: t**k * (1 - t)**(N - k) * stats.beta.pdf(t, a, b), 0, 1)
print(f"kanıt p(D): kapalı biçim {kanit_kapali:.8f} | sayısal integral {kanit_sayisal:.8f} | 1/28 = {1 / 28:.8f}")
# posterior yoğunluğu: önsel x olabilirlik / kanıt ile Beta(6,3) aynı mı?
t = np.linspace(0.01, 0.99, 99)
post_bayes = t**k * (1 - t)**(N - k) * stats.beta.pdf(t, a, b) / kanit_kapali
fark1 = np.max(np.abs(post_bayes - stats.beta.pdf(t, a_N, b_N)))
print(f"max |önsel*olabilirlik/kanıt - Beta(6,3)| = {fark1:.2e}  (< 1e-10 ? {fark1 < 1e-10})")
# posterior öngörü Monte Carlo ile: p(x=1|D) = E[theta | D]
S_mc = 100_000
th = rng.beta(a_N, b_N, size=S_mc)
print(f"öngörü MC: {th.mean():.6f} ± {th.std(ddof=1) / np.sqrt(S_mc):.6f} (S={S_mc}) | kapalı {a_N / (a_N + b_N):.6f}")

# ---------------------------------------------------------------- 2
print("\n=== 2. Model karşılaştırma: Occam etkisi ===")
N2 = 10
for k2 in [5, 9]:
    ln_m0 = N2 * np.log(0.5)                                  # M0: theta = 1/2 sabit
    ln_m1 = special.betaln(1 + k2, 1 + N2 - k2) - special.betaln(1, 1)  # M1: theta ~ Beta(1,1)
    print(f"N={N2} k={k2}: p(D|M0)={np.exp(ln_m0):.6e}  p(D|M1)={np.exp(ln_m1):.6e}  "
          f"Bayes çarpanı M1/M0 = {np.exp(ln_m1 - ln_m0):.4f}")
# M1 altında k sayısının dağılımı: C(N,k) B(1+k, 1+N-k) = 1/(N+1)
p_k_m1 = np.array([np.exp(special.gammaln(N2 + 1) - special.gammaln(j + 1) - special.gammaln(N2 - j + 1)
                          + special.betaln(1 + j, 1 + N2 - j)) for j in range(N2 + 1)])
p_k_m0 = stats.binom.pmf(np.arange(N2 + 1), N2, 0.5)
print("p(k|M1):", p_k_m1.round(6), " toplam", p_k_m1.sum().round(12))
print("p(k|M0):", p_k_m0.round(6), " toplam", p_k_m0.sum().round(12))

# ---------------------------------------------------------------- 3
print("\n=== 3. Gauss koşullu dağılım (Schur tümleyeni) ===")
mu = np.array([1.0, 2.0])
Sig = np.array([[2.0, 1.0], [1.0, 2.0]])
x2 = 3.0
m12 = mu[0] + Sig[0, 1] / Sig[1, 1] * (x2 - mu[1])
s12 = Sig[0, 0] - Sig[0, 1] ** 2 / Sig[1, 1]
Lam = np.linalg.inv(Sig)
print(f"elle örnek: mu_1|2 = {m12:.6f}  Sigma_1|2 = {s12:.6f}  1/Lambda_11 = {1 / Lam[0, 0]:.6f}")
# 5 boyutlu rastgele Gauss: blok 1 = ilk 2, blok 2 = son 3
D = 5
A5 = rng.normal(size=(D, D))
Sig5 = A5 @ A5.T + D * np.eye(D)
mu5 = rng.normal(size=D)
i1, i2 = slice(0, 2), slice(2, 5)
S11, S12, S21, S22 = Sig5[i1, i1], Sig5[i1, i2], Sig5[i2, i1], Sig5[i2, i2]
schur = S11 - S12 @ np.linalg.solve(S22, S21)              # Sigma / Sigma_22
Lam5 = np.linalg.inv(Sig5)
print(f"||Sigma/Sigma22 - inv(Lambda_11)||_max = {np.max(np.abs(schur - np.linalg.inv(Lam5[i1, i1]))):.2e}")
print(f"det Sigma = {np.linalg.det(Sig5):.6f}  det Sigma22 * det(Sigma/Sigma22) = "
      f"{np.linalg.det(S22) * np.linalg.det(schur):.6f}")
# ayrışım: ln N(x|mu,Sigma) = ln N(x2|mu2,S22) + ln N(x1 | mu_1|2, Sigma/Sigma22), rastgele noktalarda
en_buyuk = 0.0
for _ in range(1000):
    x = rng.normal(size=D) * 3
    m_kos = mu5[i1] + S12 @ np.linalg.solve(S22, x[i2] - mu5[i2])
    sag = gauss_ln(x[i2], mu5[i2], S22) + gauss_ln(x[i1], m_kos, schur)
    en_buyuk = max(en_buyuk, abs(gauss_ln(x, mu5, Sig5) - sag))
print(f"1000 noktada max |ln p(x1,x2) - [ln p(x2) + ln p(x1|x2)]| = {en_buyuk:.2e}  (< 1e-10 ? {en_buyuk < 1e-10})")
# Monte Carlo: x2 yakınında koşullu örneklerin ortalaması (yalnız 2B örnekte, ince dilim)
z = rng.multivariate_normal(mu, Sig, size=2_000_000)
dilim = z[np.abs(z[:, 1] - x2) < 0.02, 0]
print(f"MC dilim |x2-3|<0.02: n={len(dilim)}  ortalama {dilim.mean():.4f} ± {dilim.std(ddof=1) / np.sqrt(len(dilim)):.4f}"
      f"  varyans {dilim.var(ddof=1):.4f}  (kuram 1.5 ve 1.5)")

# ---------------------------------------------------------------- 4
print("\n=== 4. Bayesçi doğrusal regresyon ===")
# elle örnek: tek parametre, phi(x) = x, önsel N(0, 1), sigma^2 = 1
Phi_e = np.array([[1.0], [2.0]])
y_e = np.array([1.0, 3.0])
mN_e, SN_e = blr_posterior(Phi_e, y_e, np.zeros(1), np.eye(1), 1.0)
phi_s = np.array([3.0])
print(f"elle örnek: S_N = {SN_e[0, 0]:.6f}  m_N = {mN_e[0]:.6f}  "
      f"öngörü ortalama {phi_s @ mN_e:.6f}  varyans {phi_s @ SN_e @ phi_s + 1.0:.6f}")
print(f"elle örnek: ln p(y|X) = {blr_ln_kanit(Phi_e, y_e, np.zeros(1), np.eye(1), 1.0):.6f}")
# polinom veri
N4, s2, tau2 = 20, 0.3**2, 1.0
x4 = np.linspace(-1, 1, N4)
y4 = 1.0 - 2.0 * x4 + 1.5 * x4**2 + rng.normal(scale=np.sqrt(s2), size=N4)


def poli(x, M):
    return np.vander(x, M + 1, increasing=True)          # [1, x, x^2, ..., x^M]


Phi = poli(x4, 2)
m0, S0 = np.zeros(3), tau2 * np.eye(3)
mN, SN = blr_posterior(Phi, y4, m0, S0, s2)
# aynı sonuç: (theta, y) ortak Gauss'unda theta | y koşullaması (Schur yolu)
C = Phi @ S0 @ Phi.T + s2 * np.eye(N4)
m_kos = m0 + S0 @ Phi.T @ np.linalg.solve(C, y4 - Phi @ m0)
S_kos = S0 - S0 @ Phi.T @ np.linalg.solve(C, Phi @ S0)
print(f"m_N (MML 9.43) = {mN}")
print(f"koşullama yolu ile fark: m {np.max(np.abs(mN - m_kos)):.2e}  S {np.max(np.abs(SN - S_kos)):.2e}")
# öngörü varyansı: formül ile Monte Carlo
xs = 1.5                                                  # veri aralığı dışında bir nokta
ph = poli(np.array([xs]), 2)[0]
v_form = ph @ SN @ ph + s2
th_s = rng.multivariate_normal(mN, SN, size=400_000)
y_s = th_s @ ph + rng.normal(scale=np.sqrt(s2), size=len(th_s))
print(f"x*={xs}: öngörü ortalama {ph @ mN:.5f} (MC {y_s.mean():.5f})  "
      f"varyans formül {v_form:.5f} (MC {y_s.var(ddof=1):.5f}; parametre payı {ph @ SN @ ph:.5f}, gürültü {s2:.5f})")
rel = abs(y_s.var(ddof=1) - v_form) / v_form
print(f"varyans göreli fark {rel:.4f} (< 0.01 ? {rel < 0.01})")
# derece seçimi: ln kanıt ve en büyük log-olabilirlik
print("derece | ln p(y|X) kanıt | max ln p(y|theta) (MLE) | Occam payı (fark)")
for M in range(8):
    P = poli(x4, M)
    lk = blr_ln_kanit(P, y4, np.zeros(M + 1), tau2 * np.eye(M + 1), s2)
    w_ml = np.linalg.lstsq(P, y4, rcond=None)[0]
    r = y4 - P @ w_ml
    ll = -0.5 * N4 * np.log(2 * np.pi * s2) - 0.5 * r @ r / s2
    print(f"  {M}    | {lk:10.4f}      | {ll:10.4f}             | {lk - ll:9.4f}")

# ---------------------------------------------------------------- 5
print("\n=== 5. Laplace yaklaşımı: Beta posterior ===")
th_map = (a_N - 1) / (a_N + b_N - 2)                      # 5/7
H = (a_N - 1) / th_map**2 + (b_N - 1) / (1 - th_map) ** 2   # -d2/dth2 ln p(D, th)
print(f"MAP = {th_map:.6f}  H = {H:.6f}  Laplace std = {1 / np.sqrt(H):.6f}  "
      f"gerçek std = {stats.beta.std(a_N, b_N):.6f}")
ln_ortak = k * np.log(th_map) + (N - k) * np.log(1 - th_map) + stats.beta.logpdf(th_map, a, b)
ln_kanit_lap = ln_ortak + 0.5 * np.log(2 * np.pi) - 0.5 * np.log(H)
print(f"p(D|MAP) p(MAP) = {np.exp(ln_ortak):.6f}  Laplace kanıt = {np.exp(ln_kanit_lap):.6f}  "
      f"gerçek = {kanit_kapali:.6f}  oran {np.exp(ln_kanit_lap) / kanit_kapali:.4f}")
# Gauss modelde Laplace kesindir: elle BLR örneği
lnj = lambda w: gauss_ln(y_e, Phi_e @ w, np.eye(2)) + gauss_ln(w, np.zeros(1), np.eye(1))
H_e = 1.0 + Phi_e.T @ Phi_e                               # S_N^{-1}
lap_e = lnj(mN_e) + 0.5 * np.log(2 * np.pi) - 0.5 * np.log(np.linalg.det(H_e))
fark_e = abs(lap_e - blr_ln_kanit(Phi_e, y_e, np.zeros(1), np.eye(1), 1.0))
print(f"BLR elle örnek: Laplace ln kanıt {lap_e:.10f}  kesin fark {fark_e:.2e} (< 1e-10 ? {fark_e < 1e-10})")

# ---------------------------------------------------------------- 6
print("\n=== 6. Monte Carlo ve önem örneklemesi ===")
olab = lambda t: np.where((t > 0) & (t < 1), np.clip(t, 1e-300, 1)**k * np.clip(1 - t, 1e-300, 1)**(N - k), 0.0)
for S in [100, 10_000]:
    t1 = rng.beta(a, b, size=S)                           # q = önsel: basit MC
    f1 = olab(t1)
    sig_l = 1 / np.sqrt(H)
    t2 = rng.normal(th_map, sig_l, size=S)                # q = Laplace Gauss'u
    w2 = olab(t2) * stats.beta.pdf(t2, a, b) / stats.norm.pdf(t2, th_map, sig_l)
    t3 = rng.beta(a_N, b_N, size=S)                       # q = gerçek posterior
    w3 = olab(t3) * stats.beta.pdf(t3, a, b) / stats.beta.pdf(t3, a_N, b_N)
    for ad, w in [("önsel (basit MC)", f1), ("Laplace Gauss", w2), ("posterior", w3)]:
        print(f"S={S:6d} q={ad:17s}: tahmin {w.mean():.6f} ± {w.std(ddof=1) / np.sqrt(S):.6f}  "
              f"(gerçek {kanit_kapali:.6f})")
# kuyruk: p = N(0,1), f(x) = x^2 (E_p f = 1); q = N(0, s^2)
print("E_p[x^2] = 1, p = N(0,1), q = N(0, s^2); kuram: E_q[w^2] = s^2/sqrt(2 s^2 - 1) (s^2 > 1/2)")
for s in [2.0, 0.6]:
    for S in [1_000, 100_000, 1_000_000]:
        x = rng.normal(0, s, size=S)
        w = stats.norm.pdf(x) / stats.norm.pdf(x, 0, s)
        print(f"  s={s}: S={S:8d} tahmin {np.mean(w * x**2):.4f}  ağırlık örnek varyansı {w.var(ddof=1):.4f}"
              + (f"  (kuram {s**2 / np.sqrt(2 * s**2 - 1) - 1:.4f})" if 2 * s**2 > 1 else "  (kuram: sonsuz)"))

# ---------------------------------------------------------------- 7
print("\n=== 7. Metropolis-Hastings: ayrıntılı denge ===")
pi = np.array([0.2, 0.3, 0.5])
q = (np.ones((3, 3)) - np.eye(3)) / 2                      # öneri: öteki iki durumdan biri, eşit
P = np.zeros((3, 3))
for i in range(3):
    for j in range(3):
        if i != j:
            P[i, j] = q[i, j] * min(1.0, pi[j] * q[j, i] / (pi[i] * q[i, j]))
    P[i, i] = 1 - P[i].sum()                               # reddedilen kütle yerinde kalır
print("P =\n", P)
akis = pi[:, None] * P                                     # pi_i P_ij
print(f"max |pi_i P_ij - pi_j P_ji| = {np.max(np.abs(akis - akis.T)):.2e}  "
      f"max |pi P - pi| = {np.max(np.abs(pi @ P - pi)):.2e}")
# yalnız normalize edilmemiş hedef ile benzetim
p_tilde = 10 * pi                                         # sabit çarpan önemsiz
durum, sayac = 0, np.zeros(3)
for _ in range(200_000):
    oneri = rng.choice([j for j in range(3) if j != durum])
    if rng.random() < min(1.0, p_tilde[oneri] / p_tilde[durum]):
        durum = oneri
    sayac[durum] += 1
print("200 000 adımlık zincirin durum oranları:", (sayac / sayac.sum()).round(4), " hedef:", pi)

# ---------------------------------------------------------------- 8
print("\n=== 8. ELBO: Jensen ve KL ayrıştırması ===")
pz = np.array([0.5, 0.5])
px_z = np.array([0.2, 0.6])
pxz = pz * px_z                                           # p(x, z)
lnpx = np.log(pxz.sum())
post = pxz / pxz.sum()
qz = np.array([0.5, 0.5])
elbo = np.sum(qz * (np.log(pxz) - np.log(qz)))
kl = np.sum(qz * np.log(qz / post))
print(f"ln p(x) = {lnpx:.6f}  ELBO = {elbo:.6f}  KL(q||p(z|x)) = {kl:.6f}  ELBO + KL = {elbo + kl:.6f}")
en_buyuk = 0.0
for _ in range(1000):                                     # rastgele 5 durumlu model ve q
    pxz5 = rng.random(5) * rng.dirichlet(np.ones(5))
    q5 = rng.dirichlet(np.ones(5))
    e5 = np.sum(q5 * (np.log(pxz5) - np.log(q5)))
    k5 = np.sum(q5 * np.log(q5 / (pxz5 / pxz5.sum())))
    assert e5 <= np.log(pxz5.sum()) + 1e-12
    en_buyuk = max(en_buyuk, abs(e5 + k5 - np.log(pxz5.sum())))
print(f"1000 rastgele model: max |ELBO + KL - ln p(x)| = {en_buyuk:.2e}; ELBO <= ln p(x) hepsinde doğru")

# ---------------------------------------------------------------- 9
print("\n=== 9. KL(p||q) ile KL(q||p): iki tepeli hedef ===")
xg = np.linspace(-8, 8, 16001)
dx = xg[1] - xg[0]
p_mix = 0.5 * stats.norm.pdf(xg, -2, 0.6) + 0.5 * stats.norm.pdf(xg, 2, 0.6)


def kl_grid(f, g):
    m = f > 1e-300
    return np.sum(f[m] * (np.log(f[m]) - np.log(np.maximum(g[m], 1e-300)))) * dx


ms = np.linspace(-3, 3, 121)
ss = np.linspace(0.3, 3.0, 136)
ileri = np.zeros((len(ms), len(ss)))
ters = np.zeros_like(ileri)
for i, m in enumerate(ms):
    for j, s in enumerate(ss):
        qg = stats.norm.pdf(xg, m, s)
        ileri[i, j] = kl_grid(p_mix, qg)
        ters[i, j] = kl_grid(qg, p_mix)
i_f, j_f = np.unravel_index(np.argmin(ileri), ileri.shape)
i_r, j_r = np.unravel_index(np.argmin(ters), ters.shape)
p_ort = np.sum(xg * p_mix) * dx
p_var = np.sum((xg - p_ort) ** 2 * p_mix) * dx
print(f"p'nin momentleri: ortalama {p_ort:.4f}  std {np.sqrt(p_var):.4f}")
print(f"KL(p||q) en küçüğü: m={ms[i_f]:.3f} s={ss[j_f]:.3f}  KL={ileri[i_f, j_f]:.4f}  (moment eşleme)")
print(f"KL(q||p) en küçüğü: m={ms[i_r]:.3f} s={ss[j_r]:.3f}  KL={ters[i_r, j_r]:.4f}  (bir tepeye kilit)")
print(f"çapraz: moment eşleyen q için KL(q||p) = {ters[i_f, j_f]:.4f}; tepedeki q için KL(p||q) = {ileri[i_r, j_r]:.4f}")

fig, ax = plt.subplots(figsize=(7, 3.4))
ax.plot(xg, p_mix, "k", lw=2, label="p (iki tepeli hedef)")
ax.plot(xg, stats.norm.pdf(xg, ms[i_f], ss[j_f]), "C0--", lw=2, label=f"KL(p||q) en küçük: N({ms[i_f]:.2f}, {ss[j_f]:.2f}²)")
ax.plot(xg, stats.norm.pdf(xg, ms[i_r], ss[j_r]), "C1-.", lw=2, label=f"KL(q||p) en küçük: N({ms[i_r]:.2f}, {ss[j_r]:.2f}²)")
ax.set_xlim(-6, 6)
ax.set_xlabel("x")
ax.set_ylabel("yoğunluk")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(CIKTI / "0008_kl_yonleri.png", dpi=120)
plt.close(fig)

# ---------------------------------------------------------------- 10
print("\n=== 10. Ortalama alan ve CAVI: 2B Gauss ===")
# hedef p(z) = N(mu, Sig) (bölüm 3 ile aynı); q(z) = q1(z1) q2(z2), her biri Gauss
v = 1 / np.diag(Lam)                                       # en iyi etmen varyansları 1/Lambda_ii


def elbo_mf(m):
    """ELBO = E_q[ln p(z)] + H[q], q = N(m1, v1) N(m2, v2)."""
    fark = m - mu
    e_lnp = (-np.log(2 * np.pi) - 0.5 * np.log(np.linalg.det(Sig))
             - 0.5 * (fark @ Lam @ fark + np.sum(np.diag(Lam) * v)))
    ent = 0.5 * np.sum(np.log(2 * np.pi * np.e * v))
    return e_lnp + ent


m = np.array([-2.0, 4.0])                                  # başlangıç
elbos = [elbo_mf(m)]
for it in range(1, 21):
    m[0] = mu[0] - Lam[0, 1] / Lam[0, 0] * (m[1] - mu[1])   # q1 güncellemesi
    elbos.append(elbo_mf(m))
    m[1] = mu[1] - Lam[1, 0] / Lam[1, 1] * (m[0] - mu[0])   # q2 güncellemesi
    elbos.append(elbo_mf(m))
    if it <= 3 or it == 20:
        print(f"tur {it}: m = {m}  ELBO = {elbos[-1]:.8f}")
artis = np.diff(elbos)
print(f"ELBO hiç azaldı mı? {np.any(artis < -1e-12)}  |m - mu| = {np.max(np.abs(m - mu)):.2e} (< 1e-8 ? {np.max(np.abs(m - mu)) < 1e-8})")
print(f"q varyansları {v}  gerçek marjinal varyanslar {np.diag(Sig)}  -> ortalama alan varyansı küçük tahmin eder")
print(f"son KL(q||p) = -ELBO = {-elbos[-1]:.6f}  kuram 0.5*ln(det Sigma / (v1 v2)) = "
      f"{0.5 * np.log(np.linalg.det(Sig) / np.prod(v)):.6f}")

# ---------------------------------------------------------------- 11
print("\n=== 11. İki parametreli lojistik regresyon: ızgara, Laplace, MH ===")
N11, tau2_l = 20, 4.0
x11 = rng.normal(size=N11)
X = np.column_stack([np.ones(N11), x11])                 # theta = (w0, w1)
w_gercek = np.array([-0.5, 2.0])
y11 = (rng.random(N11) < special.expit(X @ w_gercek)).astype(float)
print(f"N={N11}, y=1 sayısı {int(y11.sum())}, önsel N(0, {tau2_l:g} I)")


def ln_ortak(W):
    """ln p(y, theta) her satır için; W: (..., 2)."""
    a_ = W @ X.T                                           # (..., N)
    ll = np.sum(y11 * a_ - np.logaddexp(0, a_), axis=-1)   # Bernoulli log-olabilirlik, kararlı yazım
    lp = -0.5 * np.sum(W**2, axis=-1) / tau2_l - np.log(2 * np.pi * tau2_l)
    return ll + lp


# Laplace: Newton ile MAP, sonra Hessian
w = np.zeros(2)
for _ in range(50):
    s_ = special.expit(X @ w)
    g = X.T @ (s_ - y11) + w / tau2_l                       # -ln p(y, w) gradyanı
    Hl = X.T @ (X * (s_ * (1 - s_))[:, None]) + np.eye(2) / tau2_l
    w = w - np.linalg.solve(Hl, g)
s_ = special.expit(X @ w)
Hl = X.T @ (X * (s_ * (1 - s_))[:, None]) + np.eye(2) / tau2_l
Sig_lap = np.linalg.inv(Hl)
print(f"MAP = {w}  ||gradyan|| = {np.linalg.norm(X.T @ (s_ - y11) + w / tau2_l):.1e}")
ln_kanit_l = ln_ortak(w) + np.log(2 * np.pi) - 0.5 * np.log(np.linalg.det(Hl))
print(f"Laplace ln kanıt = ln p(y, MAP) + ln 2pi - 0.5 ln det H = "
      f"{ln_ortak(w):.4f} + {np.log(2 * np.pi):.4f} - {0.5 * np.log(np.linalg.det(Hl)):.4f} = {ln_kanit_l:.4f}")

# ızgara: MAP çevresinde ±10 Laplace std
sd = np.sqrt(np.diag(Sig_lap))
g0 = np.linspace(w[0] - 10 * sd[0], w[0] + 10 * sd[0], 501)
g1 = np.linspace(w[1] - 10 * sd[1], w[1] + 10 * sd[1], 501)
G0, G1 = np.meshgrid(g0, g1, indexing="ij")
lnJ = ln_ortak(np.stack([G0, G1], axis=-1))
dA = (g0[1] - g0[0]) * (g1[1] - g1[0])
ln_kanit_g = special.logsumexp(lnJ) + np.log(dA)
Pg = np.exp(lnJ - special.logsumexp(lnJ))                  # hücre olasılıkları, toplam 1
kenar = max(Pg[0].sum(), Pg[-1].sum(), Pg[:, 0].sum(), Pg[:, -1].sum())
ort_g = np.array([np.sum(Pg * G0), np.sum(Pg * G1)])
c0, c1 = G0 - ort_g[0], G1 - ort_g[1]
cov_g = np.array([[np.sum(Pg * c0 * c0), np.sum(Pg * c0 * c1)],
                  [np.sum(Pg * c0 * c1), np.sum(Pg * c1 * c1)]])
print(f"ızgara 501x501: kenardaki kütle {kenar:.1e} (< 1e-8 ? {kenar < 1e-8})  ln kanıt = {ln_kanit_g:.4f}")

# Metropolis-Hastings: rastgele yürüyüş, öneri N(0, c^2 Sig_lap), simetrik
c = 2.38 / np.sqrt(2)
L = np.linalg.cholesky(c**2 * Sig_lap)
n_isinma, n_ornek = 2_000, 50_000
th_c, lp_c = w.copy(), ln_ortak(w)
ornek, kabul = np.zeros((n_ornek, 2)), 0
for t_ in range(n_isinma + n_ornek):
    oneri = th_c + L @ rng.normal(size=2)
    lp_o = ln_ortak(oneri)
    if np.log(rng.random()) < lp_o - lp_c:                 # q simetrik: oran yalnız hedef oranı
        th_c, lp_c = oneri, lp_o
        if t_ >= n_isinma:
            kabul += 1
    if t_ >= n_isinma:
        ornek[t_ - n_isinma] = th_c
ort_mh = ornek.mean(axis=0)
cov_mh = np.cov(ornek.T)
mcse = np.array([batch_mcse(ornek[:, 0]), batch_mcse(ornek[:, 1])])
print(f"MH: {n_ornek} örnek, ısınma {n_isinma}, kabul oranı {kabul / n_ornek:.3f}")

print("yöntem   | ortalama (w0, w1)     | std (w0, w1)        | korelasyon")
for ad, o, cv in [("ızgara", ort_g, cov_g), ("Laplace", w, Sig_lap), ("MH", ort_mh, cov_mh)]:
    sd_ = np.sqrt(np.diag(cv))
    print(f"{ad:8s} | ({o[0]:8.4f}, {o[1]:8.4f}) | ({sd_[0]:.4f}, {sd_[1]:.4f})  | {cv[0, 1] / (sd_[0] * sd_[1]):.4f}")
z_mh = np.abs(ort_mh - ort_g) / mcse
cov_fark = np.linalg.norm(cov_mh - cov_g) / np.linalg.norm(cov_g)
cov_fark_l = np.linalg.norm(Sig_lap - cov_g) / np.linalg.norm(cov_g)
print(f"MH - ızgara ortalama farkı / MCSE = {z_mh.round(2)}  (< 4 ? {np.all(z_mh < 4)}); MCSE = {mcse.round(4)}")
print(f"kovaryans göreli fark: MH {cov_fark:.4f} (< 0.05 ? {cov_fark < 0.05}) | Laplace {cov_fark_l:.4f}")
print(f"Laplace ortalama (= MAP) - ızgara ortalama = {(w - ort_g).round(4)}")
print(f"ln kanıt: ızgara {ln_kanit_g:.4f}  Laplace {ln_kanit_l:.4f}  fark {ln_kanit_l - ln_kanit_g:.4f}")
# posterior öngörü p(y=1 | x*=1)
xs1 = np.array([1.0, 1.0])
p_g = np.sum(Pg * special.expit(G0 + G1))
p_l = special.expit(rng.multivariate_normal(w, Sig_lap, size=200_000) @ xs1).mean()
p_mh = special.expit(ornek @ xs1).mean()
print(f"p(y=1|x*=1): ızgara {p_g:.4f}  Laplace(MC) {p_l:.4f}  MH {p_mh:.4f}  MAP ile tak-kullan {special.expit(w @ xs1):.4f}")

fig, axs = plt.subplots(1, 3, figsize=(12, 3.8), sharex=True, sharey=True)
duzey = np.exp(lnJ - lnJ.max())
Lg = np.exp(-0.5 * np.einsum("...i,ij,...j->...", np.stack([G0 - w[0], G1 - w[1]], -1), Hl,
                             np.stack([G0 - w[0], G1 - w[1]], -1)))
seviye = [0.05, 0.2, 0.5, 0.8]
axs[0].contour(G0, G1, duzey, levels=seviye, colors="k")
axs[0].set_title("ızgara: kesin posterior")
axs[1].contour(G0, G1, duzey, levels=seviye, colors="0.75")
axs[1].contour(G0, G1, Lg, levels=seviye, colors="C1")
axs[1].set_title("Laplace (turuncu), kesin (gri)")
axs[2].plot(ornek[::10, 0], ornek[::10, 1], ".", ms=1.5, alpha=0.4, color="C0")
axs[2].contour(G0, G1, duzey, levels=seviye, colors="k", linewidths=0.8)
axs[2].set_title("MH örnekleri (her 10.), kesin (siyah)")
for ax in axs:
    ax.plot(*w, "r+", ms=10, mew=2)
    ax.plot(*ort_g, "kx", ms=8, mew=2)
    ax.set_xlabel("w0 (sapma)")
axs[0].set_ylabel("w1 (eğim)")
axs[0].set_xlim(w[0] - 4.5 * sd[0], w[0] + 4.5 * sd[0])
axs[0].set_ylim(w[1] - 3.5 * sd[1], w[1] + 5.5 * sd[1])
fig.tight_layout()
fig.savefig(CIKTI / "0008_lojistik_posterior.png", dpi=120)
plt.close(fig)
print("\nPNG: 0008_kl_yonleri.png 0008_lojistik_posterior.png")
