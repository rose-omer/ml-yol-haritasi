"""Ders 0017 — Gauss süreçleri: posterior ve belirsizlik (gauss_surecleri).

Bölümler:
  1. Elle örnek: N = 2 nokta; K, K + s2 I, Cholesky, alfa, öngörü ortalaması ve varyansı,
     log marjinal olabilirlik; doğrudan ters formülüyle karşılaştırma
  2. Çekirdekler (RBF, Matérn 1/2-3/2-5/2, periyodik, doğrusal, toplam, çarpım):
     sklearn çekirdekleriyle fark; önselden örnek ve örnek kovaryansı
  3. Ağırlık uzayı = fonksiyon uzayı: Bayesçi doğrusal regresyon (GPML 2.11) ile k = phi^T Sp phi' (2.12)
  4. Cholesky ile GP regresyonu sıfırdan (GPML Algoritma 2.1); doğrudan ters ve sklearn
     GaussianProcessRegressor ile ortalama, standart sapma ve log marjinal olabilirlik farkı
  5. Maliyet: Cholesky süresinin N ile büyümesi (O(N^3)); ters ile Cholesky kalıntısı
  6. Log marjinal olabilirliğin üç terimi uzunluk ölçeğine göre
  7. Gradyan (GPML 5.9): analitik, sonlu fark ve sklearn; L-BFGS-B ile eniyileme, sklearn ile karşılaştırma
  8. Bileşik çekirdek: doğrusal + periyodik x RBF ile dışdeğerleme (sklearn çekirdek cebiri)
  9. GP ortalaması = çekirdek ridge (sklearn KernelRidge); fark varyansta
 10. Belirsizlik: verisiz bölgede varyansın önsele dönmesi; %95 aralığın test kapsama oranı
 11. GP sınıflandırması: lojistik olabilirlikte posterior Gauss değil; Laplace ile kesin posterior
 12. İndüklenen noktalar: SR/PP ortalaması (GPML 8.14, 8.26) ve varyansı (8.15, 8.27)
Yalnız CPU, tohum sabit. Grafikler PNG (kod/cikti/0017_*.png).
"""
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np
from scipy import linalg, optimize, special
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import (RBF, ConstantKernel, DotProduct, ExpSineSquared,
                                              Matern, WhiteKernel)
from sklearn.kernel_ridge import KernelRidge
from threadpoolctl import threadpool_limits

CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
np.set_printoptions(precision=6, suppress=True)
BASLA = time.perf_counter()
rng = np.random.default_rng(0)


# ---------------------------------------------------------------- çekirdekler (GPML ölçeği)
def uzaklik(A, B):
    """|a - b| matrisi; A: (n, D), B: (m, D). Fark doğrudan alınır: köşegen tam 0 çıkar."""
    return np.sqrt(((A[:, None, :] - B[None, :, :]) ** 2).sum(-1))


def k_rbf(A, B, ell=1.0, sf2=1.0):
    """SE/RBF: sf2 * exp(-r^2 / (2 ell^2)) (GPML 2.31, 4.9). sklearn RBF ile aynı ölçek."""
    r = uzaklik(A, B)
    return sf2 * np.exp(-0.5 * (r / ell) ** 2)


def k_matern(A, B, nu, ell=1.0, sf2=1.0):
    """Matérn, yarım tam sayı nu (GPML 4.14-4.17)."""
    r = uzaklik(A, B)
    if nu == 0.5:
        return sf2 * np.exp(-r / ell)
    if nu == 1.5:
        a = np.sqrt(3) * r / ell
        return sf2 * (1 + a) * np.exp(-a)
    if nu == 2.5:
        a = np.sqrt(5) * r / ell
        return sf2 * (1 + a + a ** 2 / 3) * np.exp(-a)
    raise ValueError(nu)


def k_periyodik(A, B, ell=1.0, p=1.0, sf2=1.0):
    """sf2 * exp(-2 sin^2(pi r / p) / ell^2). GPML (4.31) p = 2 pi durumudur; sklearn ExpSineSquared."""
    r = uzaklik(A, B)
    return sf2 * np.exp(-2 * np.sin(np.pi * r / p) ** 2 / ell ** 2)


def k_dogrusal(A, B, s02=0.0):
    """s02 + x . x' (GPML §4.2.2). sklearn DotProduct(sigma_0) ile s02 = sigma_0^2."""
    return s02 + A @ B.T


# ---------------------------------------------------------------- GP regresyonu (GPML Algoritma 2.1)
def k_kosegen(kern, Xs):
    """k(x*, x*) değerleri: her test noktası için çekirdeğin kendisiyle değeri."""
    return np.array([kern(x[None], x[None])[0, 0] for x in Xs])


def gp_cholesky(X, y, Xs, kern, s2):
    """Ortalama, f* varyansı, log p(y|X). kern(A, B) çekirdek fonksiyonudur; s2 gürültü varyansı."""
    N = len(y)
    K = kern(X, X)
    L = np.linalg.cholesky(K + s2 * np.eye(N))                   # satır 2: L L^T = K + s2 I
    alfa = linalg.solve_triangular(L.T, linalg.solve_triangular(L, y, lower=True), lower=False)  # satır 3
    Ks = kern(X, Xs)                                              # (N, M): her sütun bir k*
    ort = Ks.T @ alfa                                             # satır 4: k*^T alfa
    V = linalg.solve_triangular(L, Ks, lower=True)                # satır 5: v = L \ k*
    var = k_kosegen(kern, Xs) - (V ** 2).sum(0)                  # satır 6: k(x*,x*) - v^T v
    lml = -0.5 * y @ alfa - np.log(np.diag(L)).sum() - 0.5 * N * np.log(2 * np.pi)   # satır 7
    return ort, var, lml


def gp_ters(X, y, Xs, kern, s2):
    """Aynı formüller (GPML 2.25, 2.26, 2.30), doğrudan ters ve determinantla: yalnız karşılaştırma için."""
    N = len(y)
    Ky = kern(X, X) + s2 * np.eye(N)
    Ki = np.linalg.inv(Ky)
    Ks = kern(X, Xs)
    ort = Ks.T @ Ki @ y
    var = k_kosegen(kern, Xs) - np.einsum("ij,ik,kj->j", Ks, Ki, Ks)
    lml = -0.5 * y @ Ki @ y - 0.5 * np.log(np.linalg.det(Ky)) - 0.5 * N * np.log(2 * np.pi)
    return ort, var, lml


def lml_ve_gradyan(teta, X, y):
    """teta = (ln sf2, ln ell, ln s2), RBF + gürültü. log p(y|X, teta) ve gradyanı (GPML 5.8, 5.9)."""
    sf2, ell, s2 = np.exp(teta)
    N = len(y)
    r2 = uzaklik(X, X) ** 2
    Kf = sf2 * np.exp(-0.5 * r2 / ell ** 2)
    Ky = Kf + s2 * np.eye(N)
    L = np.linalg.cholesky(Ky)
    alfa = linalg.cho_solve((L, True), y)
    lml = -0.5 * y @ alfa - np.log(np.diag(L)).sum() - 0.5 * N * np.log(2 * np.pi)
    Kinv = linalg.cho_solve((L, True), np.eye(N))
    W = np.outer(alfa, alfa) - Kinv                               # (alfa alfa^T - K^-1)
    dK = [Kf,                                                     # dK / d ln sf2
          Kf * r2 / ell ** 2,                                     # dK / d ln ell
          s2 * np.eye(N)]                                         # dK / d ln s2
    grad = np.array([0.5 * np.sum(W * D) for D in dK])            # 1/2 tr(W dK); W ve D simetrik
    return lml, grad


# ---------------------------------------------------------------- 1
print("=== 1. Elle örnek: N = 2 ===")
X1 = np.array([[0.0], [1.0]])
y1 = np.array([1.0, 0.0])
s2_1 = 0.1
K1 = k_rbf(X1, X1)
Ky1 = K1 + s2_1 * np.eye(2)
L1 = np.linalg.cholesky(Ky1)
z1 = linalg.solve_triangular(L1, y1, lower=True)
a1 = linalg.solve_triangular(L1.T, z1, lower=False)
print("K =\n", K1)
print("K + s2 I =\n", Ky1)
print("L =\n", L1)
print("z = L \\ y =", z1, "  alfa = L^T \\ z =", a1)
Xs1 = np.array([[0.5], [3.0]])
for xs in Xs1:
    ks = k_rbf(X1, xs[None])[:, 0]
    v = linalg.solve_triangular(L1, ks, lower=True)
    print(f"x* = {xs[0]}: k* = {ks}, ortalama = {ks @ a1:.6f}, v = {v}, "
          f"var f* = {1 - v @ v:.6f}, var y* = {1 - v @ v + s2_1:.6f}")
o_c, v_c, l_c = gp_cholesky(X1, y1, Xs1, k_rbf, s2_1)
o_t, v_t, l_t = gp_ters(X1, y1, Xs1, k_rbf, s2_1)
uyum = -0.5 * y1 @ a1
karm = -np.log(np.diag(L1)).sum()
sabit = -np.log(2 * np.pi)
print(f"log p(y|X): veri uyumu {uyum:.6f} + karmaşıklık {karm:.6f} + sabit {sabit:.6f} = {l_c:.6f}")
print(f"ln det(K + s2 I) = {np.log(np.linalg.det(Ky1)):.6f}, 2 sum ln L_ii = {2 * np.log(np.diag(L1)).sum():.6f}")
print(f"Cholesky - ters farkı: ortalama {np.abs(o_c - o_t).max():.1e}, varyans {np.abs(v_c - v_t).max():.1e}, "
      f"lml {abs(l_c - l_t):.1e}")

# ---------------------------------------------------------------- 2
print("\n=== 2. Çekirdekler ve önsel örnekleri ===")
Xg = np.linspace(-5, 5, 201)[:, None]
Xr = rng.uniform(-3, 3, size=(30, 2))
karsilastir = [
    ("RBF ell=0.7, sf2=2", k_rbf(Xr, Xr, 0.7, 2.0), (ConstantKernel(2.0) * RBF(0.7))(Xr)),
    ("Matern 1/2", k_matern(Xr, Xr, 0.5, 1.3), Matern(1.3, nu=0.5)(Xr)),
    ("Matern 3/2", k_matern(Xr, Xr, 1.5, 1.3), Matern(1.3, nu=1.5)(Xr)),
    ("Matern 5/2", k_matern(Xr, Xr, 2.5, 1.3), Matern(1.3, nu=2.5)(Xr)),
    ("periyodik ell=0.9, p=2.5", k_periyodik(Xr[:, :1], Xr[:, :1], 0.9, 2.5),
     ExpSineSquared(0.9, 2.5)(Xr[:, :1])),
    ("doğrusal s02=0.25", k_dogrusal(Xr, Xr, 0.25), DotProduct(0.5)(Xr)),
]
for ad, benim, sk in karsilastir:
    print(f"{ad:26s} sklearn ile en büyük fark: {np.abs(benim - sk).max():.1e}")
toplam = k_rbf(Xr, Xr, 0.7) + k_dogrusal(Xr, Xr, 0.25)
carpim = k_rbf(Xr, Xr, 0.7) * k_dogrusal(Xr, Xr, 0.25)
print("toplam ve çarpım çekirdeğinin en küçük özdeğeri (PSD denetimi):",
      f"{np.linalg.eigvalsh(toplam).min():.1e}", f"{np.linalg.eigvalsh(carpim).min():.1e}")

# Önselden örnek: f = L u, u ~ N(0, I) (GPML §A.2). Sayısal kararlılık için 1e-8 I eklenir.
cekirdekler = [
    ("RBF, ℓ = 0,3", lambda A, B: k_rbf(A, B, 0.3)),
    ("RBF, ℓ = 1", lambda A, B: k_rbf(A, B, 1.0)),
    ("RBF, ℓ = 3", lambda A, B: k_rbf(A, B, 3.0)),
    ("Matérn ν = 1/2, ℓ = 1", lambda A, B: k_matern(A, B, 0.5, 1.0)),
    ("Matérn ν = 3/2, ℓ = 1", lambda A, B: k_matern(A, B, 1.5, 1.0)),
    ("periyodik, p = 2,5, ℓ = 1", lambda A, B: k_periyodik(A, B, 1.0, 2.5)),
    ("doğrusal, σ₀² = 0,25", lambda A, B: k_dogrusal(A, B, 0.25) / 10),
    ("doğrusal × periyodik", lambda A, B: k_dogrusal(A, B, 0.25) / 10 * k_periyodik(A, B, 1.0, 2.5)),
]
fig, axs = plt.subplots(2, 4, figsize=(13, 5.6), sharex=True)
u = rng.standard_normal((len(Xg), 3))
for ax, (ad, kern) in zip(axs.ravel(), cekirdekler):
    Kg = kern(Xg, Xg) + 1e-8 * np.eye(len(Xg))
    F = np.linalg.cholesky(Kg) @ u
    sd = np.sqrt(np.diag(Kg))
    ax.fill_between(Xg[:, 0], -2 * sd, 2 * sd, color="C0", alpha=0.12)
    ax.plot(Xg[:, 0], F, lw=1.2)
    ax.set_title(ad, fontsize=10)
    ax.grid(alpha=0.3)
for ax in axs[1]:
    ax.set_xlabel("x")
fig.suptitle("GP önselinden üç örnek eğri (gölge: ±2 önsel standart sapma)", fontsize=11)
fig.tight_layout()
fig.savefig(CIKTI / "0017_onsel_ornekleri.png", dpi=130)
plt.close(fig)

X5 = np.array([[-2.0], [-1.0], [0.0], [0.5], [2.0]])
K5 = k_rbf(X5, X5)
ornek = np.linalg.cholesky(K5 + 1e-12 * np.eye(5)) @ rng.standard_normal((5, 200_000))
print("RBF ell=1, 5 nokta, 200 000 önsel örneği: örnek kovaryansı - K en büyük fark:",
      f"{np.abs(np.cov(ornek) - K5).max():.4f}")

# ---------------------------------------------------------------- 3
print("\n=== 3. Ağırlık uzayı = fonksiyon uzayı ===")
def phi(X):
    return np.hstack([np.ones_like(X), X, X ** 2])               # (N, 3): 1, x, x^2
Sp = np.diag([1.0, 0.5, 0.2])
s2_3 = 0.09
X3 = rng.uniform(-2, 2, size=(8, 1))
y3 = 0.5 - X3[:, 0] + 0.3 * X3[:, 0] ** 2 + 0.3 * rng.standard_normal(8)
Xs3 = np.linspace(-4, 4, 9)[:, None]
P, Ps = phi(X3), phi(Xs3)
A = P.T @ P / s2_3 + np.linalg.inv(Sp)                            # GPML: A = s^-2 Phi Phi^T + Sp^-1 (bizde Phi satır)
Ai = np.linalg.inv(A)
ort_w = Ps @ Ai @ P.T @ y3 / s2_3                                # (2.11) ortalama
var_w = np.einsum("ij,jk,ik->i", Ps, Ai, Ps)                     # (2.11) varyans
k_lin = lambda A_, B_: phi(A_) @ Sp @ phi(B_).T                  # k(x, x') = phi(x)^T Sp phi(x')
ort_f, var_f, _ = gp_cholesky(X3, y3, Xs3, k_lin, s2_3)
print("ağırlık uzayı ortalaması:", ort_w)
print("fonksiyon uzayı ortalaması:", ort_f)
print(f"en büyük fark: ortalama {np.abs(ort_w - ort_f).max():.1e}, varyans {np.abs(var_w - var_f).max():.1e}")
print("çekirdek matrisinin rütbesi (N = 8, öznitelik 3):", np.linalg.matrix_rank(k_lin(X3, X3)))

# ---------------------------------------------------------------- 4
print("\n=== 4. Cholesky ile GP regresyonu ve sklearn ===")
def f_gercek(x):
    return np.sin(2 * x[:, 0]) + 0.3 * x[:, 0]
N4 = 40
X4 = np.concatenate([rng.uniform(-4, -0.5, 25), rng.uniform(1.5, 4, 15)])[:, None]
s_n = 0.2
y4 = f_gercek(X4) + s_n * rng.standard_normal(N4)
ell4, sf2_4, s2_4 = 0.8, 1.0, s_n ** 2
kern4 = lambda A_, B_: k_rbf(A_, B_, ell4, sf2_4)
Xs4 = np.linspace(-8, 8, 321)[:, None]
o_c, v_c, l_c = gp_cholesky(X4, y4, Xs4, kern4, s2_4)
o_t, v_t, l_t = gp_ters(X4, y4, Xs4, kern4, s2_4)
gpr = GaussianProcessRegressor(ConstantKernel(sf2_4, "fixed") * RBF(ell4, "fixed"),
                               alpha=s2_4, optimizer=None, normalize_y=False).fit(X4, y4)
o_s, sd_s = gpr.predict(Xs4, return_std=True)
print(f"Cholesky - ters: ortalama {np.abs(o_c - o_t).max():.1e}, varyans {np.abs(v_c - v_t).max():.1e}, "
      f"lml {abs(l_c - l_t):.1e}")
print(f"Cholesky - sklearn: ortalama {np.abs(o_c - o_s).max():.1e}, std {np.abs(np.sqrt(v_c) - sd_s).max():.1e}, "
      f"lml {abs(l_c - gpr.log_marginal_likelihood_value_):.1e}")
print(f"log p(y|X) = {l_c:.6f} (sklearn {gpr.log_marginal_likelihood_value_:.6f})")
ESIK = 1e-10
assert np.abs(o_c - o_s).max() < ESIK and np.abs(np.sqrt(v_c) - sd_s).max() < ESIK
print(f"eşik {ESIK:.0e}: geçti")

# ---------------------------------------------------------------- 5
print("\n=== 5. Maliyet: Cholesky süresi ===")
onceki = None
for n in [1000, 2000, 4000, 8000]:
    Xn = rng.uniform(-5, 5, size=(n, 1))
    Kn = k_rbf(Xn, Xn) + 0.01 * np.eye(n)
    sureler = []
    with threadpool_limits(1):                                    # tek iş parçacığı: işlem sayısını ölç
        for _ in range(5):                                        # beş ölçümün en kısası
            t0 = time.perf_counter()
            np.linalg.cholesky(Kn)
            sureler.append(time.perf_counter() - t0)
    sure = min(sureler)
    oran = "" if onceki is None else f"  oran (N iki katı): {sure / onceki:.1f}"
    print(f"N = {n:5d}: {sure * 1000:8.1f} ms, {n ** 3 / 3 / sure / 1e9:5.1f} GFLOP/s, "
          f"matris belleği {Kn.nbytes / 2**20:6.1f} MB{oran}")
    onceki = sure
Xk = np.linspace(0, 1, 200)[:, None]
yk = np.sin(6 * Xk[:, 0])
for s2k in [1e-2, 1e-6, 1e-10]:
    Kk = k_rbf(Xk, Xk, 1.0) + s2k * np.eye(200)
    a_inv = np.linalg.inv(Kk) @ yk
    a_cho = linalg.cho_solve((np.linalg.cholesky(Kk), True), yk)
    kal = lambda a: np.linalg.norm(Kk @ a - yk) / np.linalg.norm(yk)
    print(f"s2 = {s2k:.0e}: koşul sayısı {np.linalg.cond(Kk):.1e}, kalıntı ||Ky a - y||/||y||: "
          f"ters {kal(a_inv):.1e}, Cholesky {kal(a_cho):.1e}")

# ---------------------------------------------------------------- 6
print("\n=== 6. Log marjinal olabilirliğin üç terimi ===")
ell_ler = np.exp(np.linspace(np.log(0.05), np.log(20), 120))
uyumlar, karmasiklik = [], []
for e in ell_ler:
    Ky = k_rbf(X4, X4, e, sf2_4) + s2_4 * np.eye(N4)
    L = np.linalg.cholesky(Ky)
    a = linalg.cho_solve((L, True), y4)
    uyumlar.append(-0.5 * y4 @ a)
    karmasiklik.append(-np.log(np.diag(L)).sum())
uyumlar, karmasiklik = np.array(uyumlar), np.array(karmasiklik)
sabit4 = -0.5 * N4 * np.log(2 * np.pi)
toplam_l = uyumlar + karmasiklik + sabit4
i_en = int(np.argmax(toplam_l))
for e_ in [0.1, 0.8, 5.0]:
    i = int(np.argmin(np.abs(ell_ler - e_)))
    print(f"ell = {ell_ler[i]:6.3f}: veri uyumu {uyumlar[i]:9.3f}, karmaşıklık {karmasiklik[i]:8.3f}, "
          f"sabit {sabit4:.3f}, toplam {toplam_l[i]:9.3f}")
print(f"ızgarada en iyi ell = {ell_ler[i_en]:.3f}, log p = {toplam_l[i_en]:.3f}")
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(ell_ler, uyumlar, label="veri uyumu  −½ yᵀK⁻¹y")
ax.plot(ell_ler, karmasiklik, label="karmaşıklık cezası  −½ ln|K|")
ax.plot(ell_ler, toplam_l, "k", lw=2, label="log marjinal olabilirlik")
ax.axhline(sabit4, color="C7", ls=":", label="sabit  −(N/2) ln 2π")
ax.axvline(ell_ler[i_en], color="C3", ls="--", lw=1)
ax.set_xscale("log")
ax.set_ylim(-150, 60)
ax.set_xlabel("uzunluk ölçeği ℓ (σf² = 1, σn² = 0,04 sabit)")
ax.set_ylabel("nat")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(CIKTI / "0017_marjinal_olabilirlik.png", dpi=130)
plt.close(fig)

# ---------------------------------------------------------------- 7
print("\n=== 7. Gradyan ve hiperparametre eniyilemesi ===")
teta0 = np.log([1.0, 1.0, 0.1])
l0, g0 = lml_ve_gradyan(teta0, X4, y4)
h = 1e-6
g_fd = np.array([(lml_ve_gradyan(teta0 + h * e, X4, y4)[0] - lml_ve_gradyan(teta0 - h * e, X4, y4)[0]) / (2 * h)
                 for e in np.eye(3)])
cek7 = ConstantKernel(1.0, (1e-3, 1e3)) * RBF(1.0, (1e-2, 1e2)) + WhiteKernel(0.1, (1e-6, 1e1))
gpr7 = GaussianProcessRegressor(cek7, alpha=0.0, optimizer=None).fit(X4, y4)
l_sk, g_sk = gpr7.log_marginal_likelihood(teta0, eval_gradient=True)
print("analitik gradyan:", g0)
print("sonlu fark      :", g_fd)
print("sklearn         :", g_sk)
print(f"fark: sonlu fark {np.abs(g0 - g_fd).max():.1e}, sklearn {np.abs(g0 - g_sk).max():.1e}, "
      f"lml sklearn {abs(l0 - l_sk):.1e}")
sinirlar = np.log([(1e-3, 1e3), (1e-2, 1e2), (1e-6, 1e1)])
eniyi = None
baslangiclar = [teta0] + [rng.uniform(sinirlar[:, 0], sinirlar[:, 1]) for _ in range(5)]
for t0_ in baslangiclar:
    s = optimize.minimize(lambda t: tuple(-v for v in lml_ve_gradyan(t, X4, y4)), t0_, jac=True,
                          method="L-BFGS-B", bounds=sinirlar)
    if eniyi is None or s.fun < eniyi.fun:
        eniyi = s
sf2_o, ell_o, s2_o = np.exp(eniyi.x)
print(f"benim L-BFGS-B (6 başlangıç): sf2 = {sf2_o:.4f}, ell = {ell_o:.4f}, s2 = {s2_o:.5f}, "
      f"log p = {-eniyi.fun:.6f}")
gpr7o = GaussianProcessRegressor(cek7, alpha=0.0, n_restarts_optimizer=5, random_state=0).fit(X4, y4)
print("sklearn:", gpr7o.kernel_, f"log p = {gpr7o.log_marginal_likelihood_value_:.6f}")
print(f"log p farkı: {abs(-eniyi.fun - gpr7o.log_marginal_likelihood_value_):.1e}; "
      f"gerçek gürültü varyansı {s_n ** 2:.2f}")

# ---------------------------------------------------------------- 8
print("\n=== 8. Bileşik çekirdek: doğrusal + periyodik x RBF ===")
x8 = np.sort(rng.uniform(0, 6, 60))
f8 = lambda x: 0.4 * x + np.sin(2 * np.pi * x / 1.5)
y8 = f8(x8) + 0.15 * rng.standard_normal(60)
xt8 = np.linspace(6, 9, 61)
modeller = {
    "RBF": ConstantKernel(1.0) * RBF(1.0) + WhiteKernel(0.1),
    "doğrusal + periyodik x RBF": DotProduct(1.0) + ConstantKernel(1.0) * ExpSineSquared(1.0, 1.5)
    * RBF(10.0) + WhiteKernel(0.1),
}
tahmin8 = {}
for ad, cek in modeller.items():
    g = GaussianProcessRegressor(cek, alpha=0.0, n_restarts_optimizer=3, random_state=0,
                                 normalize_y=False).fit(x8[:, None], y8)
    m, sd = g.predict(xt8[:, None], return_std=True)
    tahmin8[ad] = (g, m, sd)
    rmse = np.sqrt(np.mean((m - f8(xt8)) ** 2))
    print(f"{ad:28s} log p = {g.log_marginal_likelihood_value_:8.3f}, dışdeğerleme RMSE [6, 9] = {rmse:.3f}, "
          f"x = 9'da std {sd[-1]:.3f}")
    print("   ", g.kernel_)
fig, axs = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
xx = np.linspace(0, 9, 361)
for ax, (ad, (g, _, _)) in zip(axs, tahmin8.items()):
    m, sd = g.predict(xx[:, None], return_std=True)
    ax.fill_between(xx, m - 1.96 * sd, m + 1.96 * sd, color="C0", alpha=0.2, label="%95 aralık (y)")
    ax.plot(xx, m, "C0", label="öngörü ortalaması")
    ax.plot(xx, f8(xx), "k--", lw=1, label="gerçek f")
    ax.plot(x8, y8, "k.", ms=4, label="eğitim")
    ax.axvline(6, color="C7", ls=":")
    ax.set_title(ad, fontsize=10)
    ax.set_xlabel("x")
    ax.grid(alpha=0.3)
axs[0].legend(fontsize=8, loc="upper left")
fig.tight_layout()
fig.savefig(CIKTI / "0017_bilesik_cekirdek.png", dpi=130)
plt.close(fig)

# ---------------------------------------------------------------- 9
print("\n=== 9. GP ortalaması = çekirdek ridge ===")
krr = KernelRidge(alpha=s2_4 / sf2_4, kernel="rbf", gamma=1 / (2 * ell4 ** 2)).fit(X4, y4)
o_krr = krr.predict(Xs4)
print(f"KernelRidge(alpha = s2/sf2 = {s2_4 / sf2_4:.4g}, gamma = 1/(2 ell^2) = {1 / (2 * ell4 ** 2):.4f})")
print(f"GP ortalaması - KRR en büyük fark: {np.abs(o_c - o_krr).max():.1e}")
alfa_gp = linalg.cho_solve((np.linalg.cholesky(kern4(X4, X4) + s2_4 * np.eye(N4)), True), y4)
print(f"alfa (GP) - dual_coef_ (KRR) / sf2 en büyük fark: {np.abs(alfa_gp - krr.dual_coef_ / sf2_4).max():.1e}")
for x_ in [-2.0, 1.0, 7.0]:
    i = int(np.argmin(np.abs(Xs4[:, 0] - x_)))
    print(f"x = {x_:4.1f}: ortalama {o_c[i]:8.4f} (KRR {o_krr[i]:8.4f}), GP std {np.sqrt(v_c[i]):.4f}")

# ---------------------------------------------------------------- 10
print("\n=== 10. Varyansın önsele dönmesi ve kapsama oranı ===")
for x_ in [-2.0, 1.0, 5.0, 8.0]:
    i = int(np.argmin(np.abs(Xs4[:, 0] - x_)))
    print(f"x = {x_:4.1f}: f* varyansı {v_c[i]:.6f} (önsel sf2 = {sf2_4})")
# a) doğru belirtilmiş model: f GP önselinden, aynı hiperparametrelerle
tekrar, n_eg, n_te = 200, 30, 200
kap_y, kap_f, kap_yanlis, kap_kisa, kap_uzun = [], [], [], [], []
for _ in range(tekrar):
    xa = rng.uniform(-5, 5, n_eg + n_te)[:, None]
    Ka = k_rbf(xa, xa, 1.0, 1.0) + 1e-10 * np.eye(len(xa))
    fa = np.linalg.cholesky(Ka) @ rng.standard_normal(len(xa))
    ya = fa + 0.2 * rng.standard_normal(len(xa))
    Xe, ye, Xt, yt, ft = xa[:n_eg], ya[:n_eg], xa[n_eg:], ya[n_eg:], fa[n_eg:]
    m, vf, _ = gp_cholesky(Xe, ye, Xt, lambda A_, B_: k_rbf(A_, B_, 1.0, 1.0), 0.04)
    sd_y, sd_f = np.sqrt(vf + 0.04), np.sqrt(np.maximum(vf, 0))
    kap_y.append(np.mean(np.abs(yt - m) <= 1.96 * sd_y))
    kap_f.append(np.mean(np.abs(ft - m) <= 1.96 * sd_f))
    kap_yanlis.append(np.mean(np.abs(yt - m) <= 1.96 * sd_f))       # hata: y için gürültüsüz std
    m2, vf2, _ = gp_cholesky(Xe, ye, Xt, lambda A_, B_: k_rbf(A_, B_, 0.25, 1.0), 0.04)
    kap_kisa.append(np.mean(np.abs(yt - m2) <= 1.96 * np.sqrt(vf2 + 0.04)))
    m3, vf3, _ = gp_cholesky(Xe, ye, Xt, lambda A_, B_: k_rbf(A_, B_, 4.0, 1.0), 0.04)
    kap_uzun.append(np.mean(np.abs(yt - m3) <= 1.96 * np.sqrt(vf3 + 0.04)))
print(f"doğru model, {tekrar} tekrar x {n_te} test noktası:")
print(f"  y* için %95 aralık (var f* + s2): kapsama {np.mean(kap_y):.4f}")
print(f"  f* için %95 aralık (var f*)     : kapsama {np.mean(kap_f):.4f}")
print(f"  hata: y* için var f* kullanmak  : kapsama {np.mean(kap_yanlis):.4f}")
print(f"  yanlış ell = 0,25 (gerçek 1)     : kapsama {np.mean(kap_kisa):.4f}")
print(f"  yanlış ell = 4 (gerçek 1)        : kapsama {np.mean(kap_uzun):.4f}")
assert abs(np.mean(kap_y) - 0.95) < 0.01 and abs(np.mean(kap_f) - 0.95) < 0.01
print("eşik |kapsama - 0,95| < 0,01: geçti")
# b) sin verisi, ML-II hiperparametreleriyle, ayrı test kümesi
X10 = np.concatenate([rng.uniform(-4, -0.5, 2000), rng.uniform(1.5, 4, 2000)])[:, None]
y10 = f_gercek(X10) + s_n * rng.standard_normal(len(X10))
m10, sd10 = gpr7o.predict(X10, return_std=True)                     # WhiteKernel: std gürültüyü içerir
print(f"sin verisi, ML-II hiperparametreleri, 4000 test noktası: y* kapsaması "
      f"{np.mean(np.abs(y10 - m10) <= 1.96 * sd10):.4f}")
fig, ax = plt.subplots(figsize=(9, 3.8))
sd4 = np.sqrt(v_c)
ax.fill_between(Xs4[:, 0], o_c - 1.96 * np.sqrt(v_c + s2_4), o_c + 1.96 * np.sqrt(v_c + s2_4),
                color="C1", alpha=0.15, label="%95 aralık, y* (var f* + σn²)")
ax.fill_between(Xs4[:, 0], o_c - 1.96 * sd4, o_c + 1.96 * sd4, color="C0", alpha=0.3,
                label="%95 aralık, f* (var f*)")
ax.plot(Xs4[:, 0], o_c, "C0", label="posterior ortalama")
ax.plot(Xs4[:, 0], f_gercek(Xs4), "k--", lw=1, label="gerçek f")
ax.plot(X4[:, 0], y4, "k.", ms=5, label="eğitim (N = 40)")
ax.axhline(1.96, color="C7", ls=":", lw=1)
ax.axhline(-1.96, color="C7", ls=":", lw=1)
ax.set_xlabel("x")
ax.set_title("RBF, ℓ = 0,8, σf² = 1, σn² = 0,04: boşlukta ve verinin dışında aralık genişler", fontsize=10)
ax.legend(fontsize=7, loc="lower center", ncol=2)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(CIKTI / "0017_posterior.png", dpi=130)
plt.close(fig)

# ---------------------------------------------------------------- 11
print("\n=== 11. GP sınıflandırması: tek gizli değer, lojistik olabilirlik ===")
s2_on = 4.0                                    # önsel f ~ N(0, 4); gözlem y = +1, p(y|f) = sigma(f)
fz = np.linspace(-30, 30, 600_001)
dz = fz[1] - fz[0]
for ad, log_olab in [("lojistik", lambda f: -np.logaddexp(0, -f)),
                     ("Gauss N(1 | f, 1)", lambda f: -0.5 * (1 - f) ** 2)]:
    log_post = log_olab(fz) - 0.5 * fz ** 2 / s2_on
    w = np.exp(log_post - log_post.max())
    w /= w.sum() * dz
    ort = (fz * w).sum() * dz
    var = ((fz - ort) ** 2 * w).sum() * dz
    carp = ((fz - ort) ** 3 * w).sum() * dz / var ** 1.5
    f = 0.0                                    # Newton: f <- f - Psi'(f)/Psi''(f) (GPML 3.18'in tek boyutu)
    for _ in range(50):
        if ad == "lojistik":
            p = special.expit(f)
            g1, g2 = (1 - p) - f / s2_on, -p * (1 - p) - 1 / s2_on
        else:
            g1, g2 = (1 - f) - f / s2_on, -1 - 1 / s2_on
        f -= g1 / g2
    print(f"{ad:18s} kesin: ortalama {ort:.6f}, varyans {var:.6f}, çarpıklık {carp:+.4f} | "
          f"Laplace: kip {f:.6f}, varyans {-1 / g2:.6f}")

# ---------------------------------------------------------------- 12
print("\n=== 12. İndüklenen noktalar (SR / PP) ===")
N12 = 2000
X12 = rng.uniform(-5, 5, N12)[:, None]
y12 = np.sin(2 * X12[:, 0]) + 0.2 * rng.standard_normal(N12)
Xs12 = np.concatenate([np.linspace(-5, 5, 201), [10.0]])[:, None]
k12 = lambda A_, B_: k_rbf(A_, B_, 0.8, 1.0)
t0 = time.perf_counter()
o_tam, v_tam, _ = gp_cholesky(X12, y12, Xs12, k12, 0.04)
t_tam = time.perf_counter() - t0
print(f"tam GP: N = {N12}, süre {t_tam * 1000:.0f} ms, x = 10'da var f* = {v_tam[-1]:.4f}")
for m_ in [5, 10, 20, 40]:
    t0 = time.perf_counter()
    Z = np.linspace(-5, 5, m_)[:, None]
    Kmm = k12(Z, Z) + 1e-8 * np.eye(m_)
    Kmn = k12(Z, X12)
    km = k12(Z, Xs12)
    S = 0.04 * Kmm + Kmn @ Kmn.T                                      # s2 Kmm + Kmn Knm
    Ls = np.linalg.cholesky(S)
    o_sr = km.T @ linalg.cho_solve((Ls, True), Kmn @ y12)            # (8.14) = (8.26)
    q = (km * linalg.cho_solve((Ls, True), km)).sum(0)               # km^T S^-1 km
    v_sr = 0.04 * q                                                   # (8.15)
    Lm = np.linalg.cholesky(Kmm)
    v_pp = 1.0 - (linalg.solve_triangular(Lm, km, lower=True) ** 2).sum(0) + 0.04 * q   # (8.27)
    t_m = time.perf_counter() - t0
    fark = np.sqrt(np.mean((o_sr[:-1] - o_tam[:-1]) ** 2))
    print(f"m = {m_:2d}: ortalama RMSE farkı {fark:.2e}, süre {t_m * 1000:5.1f} ms | x = 10'da "
          f"var SR {v_sr[-1]:.2e}, var PP {v_pp[-1]:.4f}")

print("\nPNG:", "0017_onsel_ornekleri.png", "0017_posterior.png", "0017_marjinal_olabilirlik.png",
      "0017_bilesik_cekirdek.png")
print(f"süre: {time.perf_counter() - BASLA:.1f} sn")
