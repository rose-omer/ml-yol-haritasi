"""Ders 0018 — Hiperparametre arama: rastgele, Bayesçi ve Hyperband (hiperparametre_arama).

Bölümler:
  1. Izgara ve rastgele arama: ızgara boyutunun üstel büyümesi; etkin boyut benzetimi;
     n denemede en iyi %5'e girme olasılığı 1 - 0.95^n (formül ve Monte Carlo)
  2. Elle örnek: iki gözlemli GP posterior, EI ve LCB; sklearn GaussianProcessRegressor ile karşılaştırma;
     EI kapalı biçimi Monte Carlo ile ve türevleri sonlu farkla
  3. Sıfırdan Bayesçi optimizasyon: 1B (Forrester) ve 2B (Branin); EI, LCB ve rastgele arama
  4. TPE: EI'nin l(x)/g(x) oranına bağlı kapalı biçimi sayısal integralle
  5. Ardışık yarılama ve Hyperband parantez tablosu (R = 81, eta = 3); ASHA ile eşzamanlı SHA zamanlaması
  6. LightGBM: ızgara, rastgele, Optuna TPE ve Optuna TPE + Hyperband budayıcı; eşit kaynak bütçesi;
     son seçim doğrulama skoruyla, test kümesine en sonda bir kez bakılır
Yalnız CPU, tohum sabit. Grafikler PNG (kod/cikti/0018_*.png).
"""
import heapq
import warnings
import math
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np
from scipy import integrate, stats
from scipy.linalg import cho_solve, cholesky, solve_triangular
from sklearn.datasets import make_classification
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel
from sklearn.metrics import log_loss
from sklearn.model_selection import train_test_split
import lightgbm as lgb
import optuna

CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
np.set_printoptions(precision=6, suppress=True)
optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore", message="Overriding the parameters")  # LightGBM Dataset uyarısı
BASLA = time.perf_counter()


# ---------------------------------------------------------------- GP: Ders 0017'deki gp_cholesky ile aynı algoritma
def se_cekirdek(A, B, ell, sf2=1.0):
    """Kare üstel çekirdek k = sf2 * exp(-||a-b||^2 / (2 ell^2)) (GPML 2.16; sklearn RBF ile aynı ölçek)."""
    d2 = ((A[:, None, :] - B[None, :, :]) ** 2).sum(-1)
    return sf2 * np.exp(-0.5 * d2 / ell**2)


def gp_posterior(X, y, Xs, ell, sf2=1.0, sn2=1e-6):
    """GPML Algoritma 2.1: Cholesky ile öngörü ortalaması, varyansı ve log marjinal olabilirlik."""
    K = se_cekirdek(X, X, ell, sf2) + sn2 * np.eye(len(X))
    L = cholesky(K, lower=True)                        # K + sn2 I = L L^T
    alfa = cho_solve((L, True), y)                     # alfa = (K + sn2 I)^{-1} y
    Ks = se_cekirdek(X, Xs, ell, sf2)                  # n x m
    mu = Ks.T @ alfa                                   # (2.25)
    v = solve_triangular(L, Ks, lower=True)
    var = np.maximum(sf2 - (v * v).sum(0), 1e-12)      # (2.26), gürültüsüz f'nin varyansı
    lml = -0.5 * y @ alfa - np.log(np.diag(L)).sum() - 0.5 * len(y) * np.log(2 * np.pi)  # (2.30)
    return mu, var, lml


def ei(mu, sigma, f_best):
    """Beklenen iyileşme (en küçültme): (f* - mu) Phi(Z) + sigma phi(Z), Z = (f* - mu)/sigma."""
    Z = (f_best - mu) / sigma
    return (f_best - mu) * stats.norm.cdf(Z) + sigma * stats.norm.pdf(Z)


def lcb(mu, sigma, kappa=2.0):
    """Alt güven sınırı (en küçültmede UCB'nin karşılığı): mu - kappa sigma (SNOEK 3)."""
    return mu - kappa * sigma


ELL_IZGARA = np.logspace(-2, 0, 25)                    # uzunluk ölçeği adayları (birim küpte)


def gp_uydur_ongor(X, y, Xs):
    """y standartlaştırılır; ell log marjinal olabilirliği en büyük yapan ızgara değeridir (GPML 5.8)."""
    m, s = y.mean(), y.std() + 1e-12
    z = (y - m) / s
    en_iyi = max(ELL_IZGARA, key=lambda e: gp_posterior(X, z, X[:1], e)[2])
    mu, var, _ = gp_posterior(X, z, Xs, en_iyi)
    return mu * s + m, np.sqrt(var) * s, en_iyi


def bayes_opt(f, boyut, n_baslangic, butce, aday, edinim, rng):
    """Bayesçi optimizasyon döngüsü: vekil uydur -> edinimi aday kümede en büyükle -> değerlendir."""
    X = rng.uniform(size=(n_baslangic, boyut))
    y = np.array([f(x) for x in X])
    while len(y) < butce:
        mu, sd, _ = gp_uydur_ongor(X, y, aday)
        if edinim == "EI":
            skor = ei(mu, sd, y.min())
        else:
            skor = -lcb(mu, sd)                        # LCB'yi en küçültmek = -LCB'yi en büyütmek
        x_yeni = aday[np.argmax(skor)]
        X = np.vstack([X, x_yeni])
        y = np.append(y, f(x_yeni))
    return X, y


# ================================================================= 1. Izgara ve rastgele arama
print("=== 1. Izgara ve rastgele arama ===")
print("Izgara boyutu (eksen başına 5 değer): d ->", [(d, 5**d) for d in range(1, 7)])
rng = np.random.default_rng(0)
# Etkin boyut: f(x1, x2) = (x1 - u)^2, x2 önemsiz; u ~ U(0, 1) bilinmeyen en iyi nokta.
T = 20000
u = rng.uniform(size=T)
izgara_x1 = np.array([1 / 6, 1 / 2, 5 / 6])            # 3 x 3 ızgaranın x1 değerleri (her biri 3 kez)
rast_x1 = rng.uniform(size=(T, 9))                     # 9 rastgele denemenin x1 değerleri
pis_izgara = np.min((izgara_x1[None, :] - u[:, None]) ** 2, axis=1)
pis_rast = np.min((rast_x1 - u[:, None]) ** 2, axis=1)
print("9 deneme, f = (x1 - u)^2: farklı x1 sayısı ızgara = 3, rastgele = 9")
print(f"  ortalama pişmanlık (regret): ızgara {pis_izgara.mean():.6f}  rastgele {pis_rast.mean():.6f}")
print(f"  kuramsal ızgara: uzaklık U(0, 1/6), E[d^2] = (1/6)^2 / 3 = {1 / 108:.6f}")
print("n denemede en az birinin en iyi %5'e girme olasılığı 1 - 0.95^n:")
for n in (1, 10, 30, 59, 60, 100):
    U = rng.uniform(size=(20000, n))                   # her denemenin skor kantili
    mc = np.mean((U > 0.95).any(axis=1))
    print(f"  n = {n:3d}: formül {1 - 0.95**n:.6f}  Monte Carlo {mc:.6f}")
n_gerek = math.ceil(math.log(0.05) / math.log(0.95))
print(f"0.95 olasılık için gereken n = ceil(ln 0.05 / ln 0.95) = ceil({math.log(0.05) / math.log(0.95):.4f}) = {n_gerek}")
assert abs((1 - 0.95**60) - 0.953930) < 1e-6

# ================================================================= 2. Elle örnek: GP, EI, LCB
print("\n=== 2. Elle örnek: x = (0, 2), y = (1, 0), ell = 1, sf2 = 1, sorgu x = 1 ===")
X0 = np.array([[0.0], [2.0]])
y0 = np.array([1.0, 0.0])
xs = np.array([[1.0]])
K0 = se_cekirdek(X0, X0, 1.0)
ks = se_cekirdek(X0, xs, 1.0).ravel()
print("K =", K0.ravel(), " k* =", ks)
alfa0 = np.linalg.solve(K0, y0)
print("alfa = K^{-1} y =", alfa0)
mu0 = ks @ alfa0
var0 = 1.0 - ks @ np.linalg.solve(K0, ks)
sd0 = np.sqrt(var0)
print(f"mu = {mu0:.6f}  var = {var0:.6f}  sigma = {sd0:.6f}")
mu_g, var_g, _ = gp_posterior(X0, y0, xs, 1.0, sn2=1e-10)
gpr = GaussianProcessRegressor(ConstantKernel(1.0) * RBF(1.0), alpha=1e-10, optimizer=None,
                               normalize_y=False).fit(X0, y0)
mu_s, sd_s = gpr.predict(xs, return_std=True)
fark = max(abs(mu_g[0] - mu_s[0]), abs(np.sqrt(var_g[0]) - sd_s[0]))
print(f"Cholesky GP: mu = {mu_g[0]:.6f} sigma = {np.sqrt(var_g[0]):.6f};"
      f" sklearn: mu = {mu_s[0]:.6f} sigma = {sd_s[0]:.6f};  en büyük fark {fark:.2e} (eşik 1e-8)")
assert fark < 1e-8
f_best = y0.min()
Z = (f_best - mu0) / sd0
print(f"f* = {f_best}  Z = {Z:.6f}  Phi(Z) = {stats.norm.cdf(Z):.6f}  phi(Z) = {stats.norm.pdf(Z):.6f}")
ei0 = ei(mu0, sd0, f_best)
print(f"EI = (f*-mu) Phi + sigma phi = {(f_best - mu0) * stats.norm.cdf(Z):.6f} + "
      f"{sd0 * stats.norm.pdf(Z):.6f} = {ei0:.6f}")
ornek = rng.normal(mu0, sd0, size=2_000_000)
iyilesme = np.maximum(f_best - ornek, 0.0)
se = iyilesme.std() / np.sqrt(len(iyilesme))
print(f"Monte Carlo EI (2e6 örnek) = {iyilesme.mean():.6f} +- {se:.6f};  |fark| / SE = {abs(iyilesme.mean() - ei0) / se:.2f} (eşik 4)")
assert abs(iyilesme.mean() - ei0) < 4 * se
h = 1e-6
d_mu = (ei(mu0 + h, sd0, f_best) - ei(mu0 - h, sd0, f_best)) / (2 * h)
d_sd = (ei(mu0, sd0 + h, f_best) - ei(mu0, sd0 - h, f_best)) / (2 * h)
print(f"dEI/dmu: sonlu fark {d_mu:.6f}  formül -Phi(Z) = {-stats.norm.cdf(Z):.6f}")
print(f"dEI/dsigma: sonlu fark {d_sd:.6f}  formül phi(Z) = {stats.norm.pdf(Z):.6f}")
assert abs(d_mu + stats.norm.cdf(Z)) < 1e-6 and abs(d_sd - stats.norm.pdf(Z)) < 1e-6
print(f"LCB (kappa = 2) = mu - 2 sigma = {lcb(mu0, sd0):.6f}")

# ================================================================= 3. Sıfırdan Bayesçi optimizasyon
print("\n=== 3. Sıfırdan Bayesçi optimizasyon (GP vekili, ell log marjinal olabilirlikle seçilir) ===")


def forrester(x):
    """1B: f(x) = (6x - 2)^2 sin(12x - 4), x in [0, 1]."""
    x = float(np.ravel(x)[0])
    return (6 * x - 2) ** 2 * np.sin(12 * x - 4)


def branin(x):
    """2B Branin; birim kareden [-5, 10] x [0, 15] aralığına ölçeklenir. En küçük 0.397887."""
    a, b = -5 + 15 * x[0], 15 * x[1]
    return ((b - 5.1 / (4 * np.pi**2) * a**2 + 5 / np.pi * a - 6) ** 2
            + 10 * (1 - 1 / (8 * np.pi)) * np.cos(a) + 10)


aday1 = np.linspace(0, 1, 1001)[:, None]
f1_min = min(forrester(x) for x in aday1)
g = np.linspace(0, 1, 71)
aday2 = np.array([[a, b] for a in g for b in g])
f2_min = 0.397887
print(f"Forrester ızgara en küçüğü {f1_min:.6f}; Branin en küçüğü {f2_min}")

# 1B tek koşu ayrıntısı ve şekil
rng = np.random.default_rng(3)
X, y = bayes_opt(forrester, 1, 3, 12, aday1, "EI", rng)
print("1B, EI, tohum 3: değerlendirilen x:", np.round(X.ravel(), 3))
print("               en iyi değer sırası:", np.round(np.minimum.accumulate(y), 4))
fig, eks = plt.subplots(2, 3, figsize=(13, 6.5), sharex=True)
gercek = np.array([forrester(x) for x in aday1])
for k, adim in enumerate((3, 5, 7)):
    Xa, ya = X[:adim], y[:adim]
    mu, sd, ell = gp_uydur_ongor(Xa, ya, aday1)
    e = ei(mu, sd, ya.min())
    ax = eks[0, k]
    ax.plot(aday1, gercek, "k--", lw=1, label="gerçek f")
    ax.plot(aday1, mu, color="C0", label="GP ortalaması")
    ax.fill_between(aday1.ravel(), mu - 2 * sd, mu + 2 * sd, color="C0", alpha=0.2, label="±2σ")
    ax.plot(Xa.ravel(), ya, "ko", ms=5)
    ax.plot(X[adim, 0], y[adim], "r*", ms=13, label="sonraki nokta")
    ax.set_title(f"{adim} gözlem, ℓ = {ell:.3f}")
    ax.set_ylim(-10, 18)
    eks[1, k].plot(aday1, e, color="C2")
    eks[1, k].axvline(X[adim, 0], color="r", lw=1)
    eks[1, k].set_xlabel("x")
eks[0, 0].legend(fontsize=8, loc="upper left")
eks[0, 0].set_ylabel("f(x)")
eks[1, 0].set_ylabel("EI(x)")
fig.tight_layout()
fig.savefig(CIKTI / "0018_bo_1b.png", dpi=130)
plt.close(fig)


def kosu(f, boyut, n0, butce, aday, f_min, yontem, tohum):
    rng = np.random.default_rng(tohum)
    if yontem == "rastgele":
        Xr = rng.uniform(size=(butce, boyut))
        yy = np.array([f(x) for x in Xr])
    else:
        _, yy = bayes_opt(f, boyut, n0, butce, aday, yontem, rng)
    return np.minimum.accumulate(yy) - f_min             # pişmanlık eğrisi


sonuc = {}
for ad, f, boyut, n0, butce, aday, f_min in (("1B", forrester, 1, 3, 15, aday1, f1_min),
                                             ("2B", branin, 2, 5, 30, aday2, f2_min)):
    for yontem in ("rastgele", "EI", "LCB"):
        egri = np.array([kosu(f, boyut, n0, butce, aday, f_min, yontem, t) for t in range(20)])
        sonuc[(ad, yontem)] = egri
        print(f"{ad} {yontem:8s}: bütçe {butce}, 20 tohum, son pişmanlık medyanı {np.median(egri[:, -1]):.6f}"
              f"  (çeyrekler {np.percentile(egri[:, -1], 25):.6f} - {np.percentile(egri[:, -1], 75):.6f})")
    m_ei, m_r = np.median(sonuc[(ad, "EI")][:, -1]), np.median(sonuc[(ad, "rastgele")][:, -1])
    print(f"  {ad}: EI medyanı < rastgele medyanı: {m_ei:.6f} < {m_r:.6f} -> {m_ei < m_r}")
    assert m_ei < m_r

fig, eks = plt.subplots(1, 2, figsize=(12, 4.2))
for ax, ad in zip(eks, ("1B", "2B")):
    for yontem, renk in (("rastgele", "C7"), ("EI", "C0"), ("LCB", "C1")):
        egri = sonuc[(ad, yontem)]
        n = np.arange(1, egri.shape[1] + 1)
        ax.plot(n, np.median(egri, 0), color=renk, label=yontem)
        ax.fill_between(n, np.percentile(egri, 25, 0), np.percentile(egri, 75, 0), color=renk, alpha=0.15)
    ax.set_yscale("log")
    ax.set_xlabel("değerlendirme sayısı")
    ax.set_ylabel("en iyi f − en küçük f (pişmanlık)")
    ax.set_title(f"{ad}: {'Forrester' if ad == '1B' else 'Branin'}, 20 tohum (medyan, çeyrekler)")
    ax.legend()
fig.tight_layout()
fig.savefig(CIKTI / "0018_bo_pismanlik.png", dpi=130)
plt.close(fig)

# ================================================================= 4. TPE: EI ve l/g oranı
print("\n=== 4. TPE: EI_{y*}(x) = (gamma y* l - l int y p(y) dy) / (gamma l + (1-gamma) g) ===")
gamma = 0.25
xg = np.linspace(0.01, 0.99, 99)
y_yil = stats.norm.ppf(gamma)                          # y* = gamma kantili; p(y) = N(0, 1)
l_x = stats.beta.pdf(xg, 5, 2)                         # iyi denemelerin yoğunluğu l(x)
g_x = stats.beta.pdf(xg, 2, 3)                         # kalanların yoğunluğu g(x)


def p_xy(x_i, yy):
    """Birleşik yoğunluk p(x, y) = p(y) p(x|y); p(x|y) = l(x) (y < y*), g(x) (y >= y*) (TPE 2)."""
    return stats.norm.pdf(yy) * (stats.beta.pdf(x_i, 5, 2) if yy < y_yil else stats.beta.pdf(x_i, 2, 3))


# Doğrudan: EI(x) = int max(y*-y, 0) p(x, y) dy / int p(x, y) dy, iki integral de quad ile
ei_dogrudan = np.array([
    integrate.quad(lambda yy: (y_yil - yy) * p_xy(x_i, yy), -np.inf, y_yil)[0]
    / (integrate.quad(lambda yy: p_xy(x_i, yy), -np.inf, y_yil)[0]
       + integrate.quad(lambda yy: p_xy(x_i, yy), y_yil, np.inf)[0])
    for x_i in xg])
# Kapalı biçim: int_{-inf}^{y*} y N(y) dy = -phi(y*)
ei_kapali = (gamma * y_yil * l_x + stats.norm.pdf(y_yil) * l_x) / (gamma * l_x + (1 - gamma) * g_x)
print(f"y* = {y_yil:.6f}; gamma y* - int y p dy = {gamma * y_yil + stats.norm.pdf(y_yil):.6f}")
print(f"x = 0.5: l = {stats.beta.pdf(0.5, 5, 2):.6f}, g = {stats.beta.pdf(0.5, 2, 3):.6f}, "
      f"EI doğrudan {ei_dogrudan[49]:.6f}, kapalı {ei_kapali[49]:.6f}")
fark_tpe = np.max(np.abs(ei_dogrudan - ei_kapali))
print(f"EI doğrudan integral ile kapalı biçim en büyük farkı: {fark_tpe:.2e} (eşik 1e-8)")
assert fark_tpe < 1e-8
oran = l_x / g_x
sira = np.argsort(oran)
print("l/g oranına göre sıralayınca EI azalmıyor:", bool(np.all(np.diff(ei_kapali[sira]) >= -1e-12)))
carpim = ei_kapali * (gamma + (1 - gamma) / oran)
print(f"EI * (gamma + (1-gamma) g/l) sabit mi: en küçük {carpim.min():.6f} en büyük {carpim.max():.6f}")

# ================================================================= 5. SHA, Hyperband, ASHA
print("\n=== 5. Hyperband parantezleri (R = 81, eta = 3) ===")


def hyperband_tablo(R, eta):
    s_max = 0
    while eta ** (s_max + 1) <= R:                     # s_max = floor(log_eta R), tam sayıyla
        s_max += 1
    B = (s_max + 1) * R
    satirlar = []
    for s in range(s_max, -1, -1):
        n = math.ceil(B / R * eta**s / (s + 1))
        r = R / eta**s
        kademe = [(math.floor(n / eta**i), r * eta**i) for i in range(s + 1)]
        satirlar.append((s, n, r, kademe, sum(ni * ri for ni, ri in kademe)))
    return s_max, B, satirlar


s_max, B, tablo = hyperband_tablo(81, 3)
print(f"s_max = {s_max}, B = (s_max + 1) R = {B}")
for s, n, r, kademe, toplam in tablo:
    print(f"  s = {s}: n = {n:2d}, r = {r:4.0f}; (n_i, r_i) =",
          ", ".join(f"({ni}, {ri:.0f})" for ni, ri in kademe), f"; kaynak toplamı = {toplam:.0f}")
print(f"Bütün parantezler: {sum(t[4] for t in tablo):.0f} birim (üst sınır (s_max + 1) B = {(s_max + 1) * B})")

print("\n=== 5b. ASHA ile eşzamanlı SHA: 9 işçi, r = 1, R = 9, eta = 3, s = 0; time(R) = 1 ===")


def asha_benzetim(isci, r, R, eta, kayip_rng, t_son):
    """ASHA (ASHA Algoritma 2). Aynı anda biten işler önce kaydedilir, sonra boş işçilere iş verilir."""
    k_max = 0
    while r * eta ** (k_max + 1) <= R:
        k_max += 1
    basamak = [dict() for _ in range(k_max + 1)]       # basamak k: {yapılandırma: kayıp}
    terfi = [set() for _ in range(k_max + 1)]
    gercek = {}                                        # yapılandırmanın "gerçek" kalitesi
    olay, ilk_tam, sayac, mesgul = [], None, 0, 0.0

    def is_al():
        nonlocal sayac
        for k in range(k_max - 1, -1, -1):
            sirali = sorted(basamak[k], key=basamak[k].get)
            adaylar = sirali[: len(sirali) // eta]
            terfi_edilebilir = [c for c in adaylar if c not in terfi[k]]
            if terfi_edilebilir:
                terfi[k].add(terfi_edilebilir[0])
                return terfi_edilebilir[0], k + 1
        sayac += 1
        gercek[sayac] = kayip_rng.uniform()
        return sayac, 0

    def baslat(t):
        nonlocal mesgul
        c, k = is_al()
        sure = r * eta**k / R
        mesgul += min(t + sure, t_son) - t             # işçinin [0, t_son] içindeki dolu süresi
        heapq.heappush(olay, (t + sure, c, k))

    for _ in range(isci):
        baslat(0.0)
    while olay and olay[0][0] <= t_son + 1e-12:
        t = olay[0][0]
        biten = []
        while olay and abs(olay[0][0] - t) < 1e-12:
            biten.append(heapq.heappop(olay))
        for _, c, k in biten:
            basamak[k][c] = gercek[c] + 0.1 / (k + 1)  # kaynak arttıkça kayıp gerçeğe yaklaşır
            if k == k_max and ilk_tam is None:
                ilk_tam = t
        for _ in biten:
            baslat(t)
    return ilk_tam, sayac, [len(b) for b in basamak], mesgul


ilk, n_yap, boy, mesgul = asha_benzetim(9, 1, 9, 3, np.random.default_rng(1), 13 / 9)
print(f"ASHA: ilk tam eğitilmiş yapılandırma t = {ilk:.6f} (makale: 13/9 = {13 / 9:.6f})")
print(f"  t = 13/9 anına kadar başlatılan yapılandırma {n_yap}; basamaklardaki biten iş sayısı {boy}")
# Tek parantezli eşzamanlı SHA: 9 yapılandırma; basamak 0 (9 iş, 1/9), basamak 1 (3 iş, 1/3), basamak 2 (1 iş, 1)
sha_sure = 1 / 9 + 1 / 3 + 1
sha_is = 9 * (1 / 9) + 3 * (1 / 3) + 1 * 1
print(f"Tek parantezli eşzamanlı SHA: ilk tam yapılandırma t = {sha_sure:.6f}; 9 işçinin doluluk oranı "
      f"{sha_is / (9 * sha_sure):.4f}; ASHA doluluk oranı {mesgul / (9 * 13 / 9):.4f}")
assert abs(ilk - 13 / 9) < 1e-9

# ================================================================= 6. LightGBM: dört arama, eşit bütçe
print("\n=== 6. LightGBM: ızgara, rastgele, Optuna TPE, Optuna TPE + Hyperband budayıcı ===")
Xv, yv = make_classification(n_samples=6000, n_features=30, n_informative=8, n_redundant=4,
                             flip_y=0.05, class_sep=0.8, random_state=0)
X_egit, X_kalan, y_egit, y_kalan = train_test_split(Xv, yv, test_size=0.5, random_state=0, stratify=yv)
X_dog, X_test, y_dog, y_test = train_test_split(X_kalan, y_kalan, test_size=0.5, random_state=0,
                                                stratify=y_kalan)
print(f"eğitim {len(y_egit)}, doğrulama {len(y_dog)}, test {len(y_test)} (test yalnız en sonda)")
D_egit = lgb.Dataset(X_egit, y_egit, free_raw_data=False, params={"feature_pre_filter": False})
D_dog = lgb.Dataset(X_dog, y_dog, reference=D_egit, free_raw_data=False)
TUR = 200                                              # bir tam denemenin ağaç sayısı (kaynak R)
ADIM = 10                                              # ara değer raporu aralığı
BUTCE = 36 * TUR                                       # toplam kaynak: 36 tam deneme = 7200 ağaç


def lgb_param(p):
    q = dict(objective="binary", metric="binary_logloss", verbosity=-1, num_threads=1, seed=0,
             learning_rate=p["learning_rate"], num_leaves=p["num_leaves"],
             min_child_samples=p["min_child_samples"], feature_fraction=p["feature_fraction"])
    if p["bagging"]:                                   # koşullu parametre: yalnız bagging açıksa var
        q.update(bagging_fraction=p["bagging_fraction"], bagging_freq=1)
    return q


def lgb_egit(p, trial=None):
    """TUR ağaç eğitir; her ADIM ağaçta doğrulama log-kaybını (trial varsa) Optuna'ya bildirir.
    Dönüş: (en son doğrulama log-kaybı, eğitilen ağaç sayısı, model)."""
    sayac = {"n": 0}

    def geri_cagri(env):
        sayac["n"] = env.iteration + 1
        if trial is not None and (env.iteration + 1) % ADIM == 0:
            deger = env.evaluation_result_list[0][2]
            trial.report(deger, step=env.iteration + 1)
            if trial.should_prune():
                raise optuna.TrialPruned()

    try:
        model = lgb.train(lgb_param(p), D_egit, num_boost_round=TUR, valid_sets=[D_dog],
                          callbacks=[geri_cagri])
    except optuna.TrialPruned:
        if trial is not None:
            trial.set_user_attr("agac", sayac["n"])
        raise
    kayip = log_loss(y_dog, model.predict(X_dog))
    if trial is not None:
        trial.set_user_attr("agac", sayac["n"])
    return kayip, sayac["n"], model


def rastgele_p(rng):
    p = dict(learning_rate=float(np.exp(rng.uniform(np.log(0.01), np.log(0.3)))),
             num_leaves=int(round(np.exp(rng.uniform(np.log(4), np.log(64))))),
             min_child_samples=int(round(np.exp(rng.uniform(np.log(5), np.log(100))))),
             feature_fraction=float(rng.uniform(0.4, 1.0)), bagging=bool(rng.integers(2)))
    if p["bagging"]:
        p["bagging_fraction"] = float(rng.uniform(0.5, 1.0))
    return p


def optuna_p(trial):
    p = dict(learning_rate=trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
             num_leaves=trial.suggest_int("num_leaves", 4, 64, log=True),
             min_child_samples=trial.suggest_int("min_child_samples", 5, 100, log=True),
             feature_fraction=trial.suggest_float("feature_fraction", 0.4, 1.0),
             bagging=trial.suggest_categorical("bagging", [False, True]))
    if p["bagging"]:
        p["bagging_fraction"] = trial.suggest_float("bagging_fraction", 0.5, 1.0)
    return p


def izgara_listesi(rng):
    liste = []
    for lr in (0.02, 0.08, 0.3):
        for nl in (8, 20, 50):
            for mcs in (10, 50):
                for bag in (False, True):
                    p = dict(learning_rate=lr, num_leaves=nl, min_child_samples=mcs,
                             feature_fraction=0.8, bagging=bag)
                    if bag:
                        p["bagging_fraction"] = 0.7
                    liste.append(p)
    return [liste[i] for i in rng.permutation(len(liste))]   # 36 nokta; sıra rastgele


def elle_arama(param_listesi):
    kaynak, en_iyi, egri, en_iyi_p = 0, np.inf, [], None
    for p in param_listesi:
        if kaynak + TUR > BUTCE:
            break
        kayip, n, _ = lgb_egit(p)
        kaynak += n
        if kayip < en_iyi:
            en_iyi, en_iyi_p = kayip, p
        egri.append((kaynak, en_iyi))
    return egri, en_iyi_p, kaynak, len(egri), 0


def optuna_arama(tohum, budama):
    sampler = optuna.samplers.TPESampler(seed=tohum)
    pruner = (optuna.pruners.HyperbandPruner(min_resource=ADIM, max_resource=TUR, reduction_factor=3)
              if budama else optuna.pruners.NopPruner())
    # HyperbandPruner denemeyi paranteze crc32(study_name + deneme no) ile atar; ad sabit olmazsa
    # Optuna rastgele ad üretir ve sonuç tohumdan bağımsız olarak koşudan koşuya değişir.
    study = optuna.create_study(direction="minimize", sampler=sampler, pruner=pruner,
                                study_name=f"arama_{tohum}_{budama}")
    durum = {"kaynak": 0, "egri": [], "en_iyi": np.inf}

    def amac(trial):
        if durum["kaynak"] + TUR > BUTCE:              # bir tam deneme daha sığmıyorsa dur
            trial.study.stop()
            raise optuna.TrialPruned()
        p = optuna_p(trial)
        try:
            kayip, n, _ = lgb_egit(p, trial)
        except optuna.TrialPruned:
            durum["kaynak"] += trial.user_attrs["agac"]
            raise
        durum["kaynak"] += n
        durum["en_iyi"] = min(durum["en_iyi"], kayip)
        durum["egri"].append((durum["kaynak"], durum["en_iyi"]))
        return kayip

    study.optimize(amac, n_trials=10_000)
    tam = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    budanan = [t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED and "agac" in t.user_attrs]
    en_iyi_p = dict(study.best_params)
    en_iyi_p.setdefault("bagging_fraction", None)
    if not en_iyi_p["bagging"]:
        en_iyi_p.pop("bagging_fraction")
    return durum["egri"], en_iyi_p, durum["kaynak"], len(tam), len(budanan)


TOHUMLAR = (0, 1, 2)
yontemler = ("ızgara", "rastgele", "TPE", "TPE+Hyperband")
kayit = {}
for tohum in TOHUMLAR:
    rng = np.random.default_rng(100 + tohum)
    kayit[("ızgara", tohum)] = elle_arama(izgara_listesi(rng))
    kayit[("rastgele", tohum)] = elle_arama([rastgele_p(rng) for _ in range(1000)])
    kayit[("TPE", tohum)] = optuna_arama(tohum, budama=False)
    kayit[("TPE+Hyperband", tohum)] = optuna_arama(tohum, budama=True)
    print(f"tohum {tohum} bitti ({time.perf_counter() - BASLA:.0f} sn)")

print(f"Bütçe: {BUTCE} ağaç (36 tam deneme x {TUR}); kaynak = eğitilen toplam ağaç sayısı")
print(f"{'yöntem':15s} {'tohum':>5s} {'kaynak':>7s} {'tam':>4s} {'budanan':>7s} {'en iyi doğ. log-kayıp':>22s}")
for y_ad in yontemler:
    for tohum in TOHUMLAR:
        egri, p, kaynak, n_tam, n_bud = kayit[(y_ad, tohum)]
        assert kaynak <= BUTCE
        print(f"{y_ad:15s} {tohum:5d} {kaynak:7d} {n_tam:4d} {n_bud:7d} {egri[-1][1]:22.6f}")
print("Ortalama en iyi doğrulama log-kaybı (3 tohum):")
for y_ad in yontemler:
    print(f"  {y_ad:15s} {np.mean([kayit[(y_ad, t)][0][-1][1] for t in TOHUMLAR]):.6f}")

# Son seçim: her yöntemin doğrulamada en iyi yapılandırması; test kümesine şimdi bir kez bakılır
print("Seçilen yapılandırmanın test log-kaybı (tohum 0; seçim doğrulamayla yapıldı):")
for y_ad in yontemler:
    _, p, _, _, _ = kayit[(y_ad, 0)]
    _, _, model = lgb_egit(p)
    print(f"  {y_ad:15s} test {log_loss(y_test, model.predict(X_test)):.6f}  "
          f"lr = {p['learning_rate']:.4f}, num_leaves = {p['num_leaves']}, min_child_samples = {p['min_child_samples']}")

fig, eks = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
for ax, tohum in zip(eks, TOHUMLAR):
    for y_ad, renk in zip(yontemler, ("C7", "C1", "C0", "C2")):
        egri = np.array(kayit[(y_ad, tohum)][0])
        ax.step(egri[:, 0], egri[:, 1], where="post", color=renk, label=y_ad)
    ax.set_xlabel("harcanan kaynak (eğitilen ağaç)")
    ax.set_title(f"arama tohumu {tohum}")
    ax.set_ylim(None, np.array(kayit[("rastgele", tohum)][0])[2:, 1].max() + 0.01)
eks[0].set_ylabel("o ana kadarki en iyi doğrulama log-kaybı")
eks[0].legend()
fig.tight_layout()
fig.savefig(CIKTI / "0018_lightgbm_arama.png", dpi=130)
plt.close(fig)

print("\nPNG:", "0018_bo_1b.png", "0018_bo_pismanlik.png", "0018_lightgbm_arama.png")
print(f"süre: {time.perf_counter() - BASLA:.1f} sn")
