"""Ders 0015 — Çekirdek hilesi ve RKHS (cekirdek_rkhs).

Bölümler:
  1. Elle örnek: 3 nokta, polinom çekirdeği (1 + x x')^2, açık eşleme, çekirdek ridge, RKHS normu, merkezleme
  2. Polinom çekirdeğinin açık öznitelik eşlemesi: (x^T z + c)^d = phi(x)^T phi(z)
  3. Pozitif tanımlılık: Gram özdeğerleri, kurma kuralları, geçersiz çekirdekler
  4. RBF çekirdeğinin sonsuz boyutlu eşlemesi: Taylor kesme hatası
  5. Temsilci teoremi: dik bileşen ve geniş uzayda çözüm
  6. Çekirdek ridge sıfırdan, sklearn KernelRidge ile karşılaştırma; O(N^3) süre
  7. Çekirdek seçimi: RBF gamma ve polinom derecesiyle aşırı öğrenme ve eksik uyum
  8. Rastgele Fourier öznitelikleri ve Nyström: Gram yaklaşım hatası
  9. Çekirdek PCA: iç içe halkalar, sklearn KernelPCA ile karşılaştırma

Ölçek: RBF her yerde k(x, x') = exp(-gamma * ||x - x'||^2) (sklearn ölçeği).
PRML ve GPML exp(-||x - x'||^2 / (2 l^2)) yazar; gamma = 1 / (2 l^2).
Yalnız CPU, tohum sabit, yaklaşık bir dakika. Grafikler PNG (kod/cikti/0015_*.png).
"""
import itertools
import math
import time
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve
import matplotlib
matplotlib.use("Agg")                      # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
from sklearn.kernel_ridge import KernelRidge
from sklearn.kernel_approximation import RBFSampler, Nystroem
from sklearn.decomposition import KernelPCA, PCA
from sklearn.datasets import make_circles
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
np.set_printoptions(precision=6, suppress=True)


def rbf(A, B, gamma):
    """k(a, b) = exp(-gamma ||a - b||^2); A: (n, d), B: (m, d) -> (n, m)."""
    d2 = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2.0 * A @ B.T
    return np.exp(-gamma * np.maximum(d2, 0.0))   # yuvarlama eksi uzaklık üretmesin


def poli(A, B, c, d):
    """k(a, b) = (a^T b + c)^d."""
    return (A @ B.T + c) ** d


def krr_fit(K, y, lam):
    """alpha = (K + lam I)^{-1} y; Cholesky ile (K + lam I simetrik pozitif tanımlı)."""
    F = cho_factor(K + lam * np.eye(len(K)))
    return cho_solve(F, y)


# ---------------------------------------------------------------------------
print("=== 1. Elle örnek: x = (0, 1, 2), y = (1, 3, 2), k = (1 + x x')^2, lambda = 1 ===")
x1 = np.array([[0.0], [1.0], [2.0]])
y1 = np.array([1.0, 3.0, 2.0])
K1 = poli(x1, x1, 1.0, 2)
print("K =\n", K1)
print("öncül minörler:", [round(float(np.linalg.det(K1[:k, :k])), 6) for k in (1, 2, 3)])
print("K özdeğerleri:", np.linalg.eigvalsh(K1))
A1 = K1 + np.eye(3)
print("det(K + I) =", round(np.linalg.det(A1), 6))
print("85 (K + I)^{-1} =\n", np.round(85 * np.linalg.inv(A1), 6))
a1 = krr_fit(K1, y1, 1.0)
print("alpha =", a1, " 85 alpha =", np.round(85 * a1, 6))
print("K alpha =", K1 @ a1, " y - lambda alpha =", y1 - a1)
xs = np.array([[1.5]])
print("f(1.5) = k(1.5)^T alpha =", (poli(xs, x1, 1.0, 2) @ a1).item(), " k(1.5) =", poli(xs, x1, 1.0, 2).ravel())
Phi1 = np.column_stack([np.ones(3), np.sqrt(2) * x1[:, 0], x1[:, 0] ** 2])   # phi(x) = (1, sqrt2 x, x^2)
print("Phi Phi^T == K:", np.abs(Phi1 @ Phi1.T - K1).max())
w1 = np.linalg.solve(Phi1.T @ Phi1 + np.eye(3), Phi1.T @ y1)               # birincil ridge
print("birincil w =", w1, " Phi^T alpha =", Phi1.T @ a1)
print("85 w (ikinci bileşen / sqrt2) =", np.round(85 * w1 * np.array([1, 1 / np.sqrt(2), 1]), 6))
phis = np.array([1.0, np.sqrt(2) * 1.5, 1.5 ** 2])
print("f(1.5) = phi(1.5)^T w =", phis @ w1)
print("RKHS normu^2: alpha^T K alpha =", a1 @ K1 @ a1, " ||w||^2 =", w1 @ w1, " 7225 * =", round(7225 * (a1 @ K1 @ a1), 6))
N1 = 3
O1 = np.full((N1, N1), 1.0 / N1)
Kt1 = K1 - O1 @ K1 - K1 @ O1 + O1 @ K1 @ O1
print("9 * K~ =\n", np.round(9 * Kt1, 6))
Phic = Phi1 - Phi1.mean(0)
print("K~ == merkezlenmiş Phi Gram:", np.abs(Phic @ Phic.T - Kt1).max())
print("K~ özdeğerleri:", np.linalg.eigvalsh(Kt1)[::-1], " (38 +- sqrt(1348))/6 =",
      (38 + np.sqrt(1348)) / 6, (38 - np.sqrt(1348)) / 6)

# ---------------------------------------------------------------------------
print("\n=== 2. Polinom çekirdeğinin açık eşlemesi: (x^T z + c)^d, x in R^3, d = 3, c = 1 ===")


def poli_esleme(X, c, d):
    """phi(x): her (k0, k1, ..., kp), k0 + ... + kp = d için sqrt(d!/(k0!...kp!) c^k0) prod x_j^kj."""
    n, p = X.shape
    sutun = []
    for k in itertools.product(range(d + 1), repeat=p):     # k1..kp
        if sum(k) > d:
            continue
        k0 = d - sum(k)
        katsayi = math.factorial(d) / (math.factorial(k0) * math.prod(math.factorial(t) for t in k))
        sutun.append(np.sqrt(katsayi * c ** k0) * np.prod(X ** np.array(k), axis=1))
    return np.column_stack(sutun)


rng2 = np.random.default_rng(2)
X2 = rng2.normal(size=(50, 3))
P2 = poli_esleme(X2, 1.0, 3)
print("öznitelik boyutu:", P2.shape[1], " C(p+d, d) =", math.comb(3 + 3, 3))
fark2 = np.abs(P2 @ P2.T - poli(X2, X2, 1.0, 3)).max()
print(f"max |phi^T phi - k| = {fark2:.2e}  (eşik 1e-10: {'GEÇTİ' if fark2 < 1e-10 else 'KALDI'})")
for p, d in [(10, 2), (100, 3), (784, 3), (784, 5)]:
    print(f"  p = {p:4d}, d = {d}: açık eşleme boyutu C(p+d, d) = {math.comb(p + d, d):,}")

# ---------------------------------------------------------------------------
print("\n=== 3. Pozitif tanımlılık: Gram matrisinin en küçük özdeğeri (N = 60, x in R^2) ===")
rng3 = np.random.default_rng(3)
X3 = rng3.normal(size=(60, 2))
Klin = X3 @ X3.T
Kr = rbf(X3, X3, 0.5)
Kp = poli(X3, X3, 1.0, 3)
f3 = np.sin(X3[:, 0]) + 2.0                      # herhangi bir f(x)
gecerli = {
    "doğrusal x^T x'": Klin,
    "RBF gamma=0.5": Kr,
    "polinom (x^T x' + 1)^3": Kp,
    "toplam RBF + polinom": Kr + Kp,
    "çarpım RBF * polinom": Kr * Kp,
    "ölçek 3 * RBF": 3 * Kr,
    "f(x) RBF f(x')": f3[:, None] * Kr * f3[None, :],
    "üstel exp(0.5 x^T x')": np.exp(0.5 * Klin),
}
for ad, K in gecerli.items():
    ev = np.linalg.eigvalsh(K)
    goreli = ev[0] / ev[-1]
    print(f"  {ad:26s} lambda_min = {ev[0]: .3e}  lambda_min/lambda_max = {goreli: .1e}  "
          f"{'PSD' if goreli > -1e-10 else 'PSD DEĞİL'}")
D3 = ((X3[:, None, :] - X3[None, :, :]) ** 2).sum(-1)
gecersiz = {
    "eksi uzaklık -||x-x'||^2": -D3,
    "sigmoid tanh(x^T x' - 1)": np.tanh(Klin - 1.0),
    "fark RBF - polinom": Kr - Kp,
}
for ad, K in gecersiz.items():
    ev = np.linalg.eigvalsh(K)
    print(f"  {ad:26s} lambda_min = {ev[0]: .3e}  lambda_min/lambda_max = {ev[0] / ev[-1]: .1e}  "
          f"{'PSD' if ev[0] / ev[-1] > -1e-10 else 'PSD DEĞİL'}")
cc = rng3.normal(size=60)
print("c^T K c (RBF) =", cc @ Kr @ cc, " (sigmoid) =", cc @ np.tanh(Klin - 1.0) @ cc)
ev_s, U_s = np.linalg.eigh(np.tanh(Klin - 1.0))
print("sigmoid için c = en küçük özvektör: c^T K c =", U_s[:, 0] @ np.tanh(Klin - 1.0) @ U_s[:, 0])

# ---------------------------------------------------------------------------
print("\n=== 4. RBF'nin sonsuz boyutlu eşlemesi: phi_n(x) = exp(-g x^2) sqrt((2g)^n / n!) x^n ===")
g4 = 0.5
x4 = np.linspace(-2, 2, 41)
Kgercek = np.exp(-g4 * (x4[:, None] - x4[None, :]) ** 2)
for M in [1, 2, 3, 5, 10, 20, 30, 40]:
    n = np.arange(M)
    lf = np.array([math.lgamma(k + 1) for k in n])
    Phi4 = np.exp(-g4 * x4[:, None] ** 2) * np.sqrt(np.exp(n * np.log(2 * g4) - lf)) * x4[:, None] ** n
    hata = np.abs(Phi4 @ Phi4.T - Kgercek).max()
    print(f"  M = {M:2d} terim: max |phi^T phi - k| = {hata:.2e}")
print(f"  eşik: M = 40'ta hata < 1e-12: {'GEÇTİ' if hata < 1e-12 else 'KALDI'}")

# ---------------------------------------------------------------------------
print("\n=== 5. Temsilci teoremi: N = 15, RBF gamma = 2, lambda = 0.1 ===")
rng5 = np.random.default_rng(5)
x5 = np.sort(rng5.uniform(0, 6, 15))[:, None]
y5 = np.sin(x5[:, 0]) + 0.2 * rng5.normal(size=15)
lam5, g5 = 0.1, 2.0
K5 = rbf(x5, x5, g5)
a5 = krr_fit(K5, y5, lam5)
J = lambda kalan, norm2: kalan @ kalan + lam5 * norm2
J_rep = J(y5 - K5 @ a5, a5 @ K5 @ a5)
print("J(f*) =", J_rep)
# (a) dik bileşen: g = k(., z) için f_dik = g - sum c_i k(., x_i), c = K^{-1} k(X, z)
z = np.array([[3.3]])
kz = rbf(x5, z, g5).ravel()
c5 = np.linalg.solve(K5, kz)
f_dik_veride = rbf(x5, z, g5).ravel() - K5 @ c5          # f_dik(x_j) = k(x_j, z) - (K c)_j
norm_dik = 1.0 - kz @ c5                                   # ||f_dik||^2 = k(z, z) - k_z^T K^{-1} k_z
ic_carpim = a5 @ f_dik_veride                              # <f*, f_dik> = sum alpha_i f_dik(x_i)
print(f"max |f_dik(x_i)| = {np.abs(f_dik_veride).max():.2e}, ||f_dik||^2 = {norm_dik:.6f}, <f*, f_dik> = {ic_carpim:.2e}")
for t in [0.5, 1.0, 2.0]:
    print(f"  f* + {t} f_dik: J = {J(y5 - K5 @ a5 - t * f_dik_veride, a5 @ K5 @ a5 + t ** 2 * norm_dik):.6f}"
          f"  (J(f*) + lambda t^2 ||f_dik||^2 = {J_rep + lam5 * t ** 2 * norm_dik:.6f})")
# (b) geniş uzay: merkezler = veri + 40 ızgara noktası; J'yi beta üzerinde en küçült
C5 = np.vstack([x5, np.linspace(-0.5, 6.5, 40)[:, None]])
Kxc, Kcc = rbf(x5, C5, g5), rbf(C5, C5, g5)
s, U = np.linalg.eigh(Kcc)
tut = s > 1e-10 * s.max()                         # RKHS koordinatları: u = S^{1/2} U^T beta
B = Kxc @ U[:, tut] / np.sqrt(s[tut])             # f(x_i) = B u, ||f||^2 = ||u||^2
u = np.linalg.solve(B.T @ B + lam5 * np.eye(tut.sum()), B.T @ y5)
J_genis = J(y5 - B @ u, u @ u)
xg = np.linspace(0, 6, 200)[:, None]
f_genis = rbf(xg, C5, g5) @ (U[:, tut] @ (u / np.sqrt(s[tut])))
f_rep = rbf(xg, x5, g5) @ a5
print(f"geniş uzay ({len(C5)} merkez, {tut.sum()} etkin boyut): J = {J_genis:.10f}, J(f*) = {J_rep:.10f}")
print(f"ızgarada max |f_genis - f*| = {np.abs(f_genis - f_rep).max():.2e}  (eşik 1e-6: "
      f"{'GEÇTİ' if np.abs(f_genis - f_rep).max() < 1e-6 else 'KALDI'})")

# ---------------------------------------------------------------------------
print("\n=== 6. Çekirdek ridge sıfırdan ve sklearn KernelRidge (N = 200, RBF gamma = 1, lambda = 0.1) ===")


def gercek(x):
    return np.sin(x) + 0.3 * np.sin(3 * x)


rng6 = np.random.default_rng(6)
x6 = rng6.uniform(0, 6, 200)[:, None]
y6 = gercek(x6[:, 0]) + 0.2 * rng6.normal(size=200)
xt6 = np.linspace(0, 6, 500)[:, None]
a6 = krr_fit(rbf(x6, x6, 1.0), y6, 0.1)
p6 = rbf(xt6, x6, 1.0) @ a6
kr = KernelRidge(alpha=0.1, kernel="rbf", gamma=1.0).fit(x6, y6)
fa, fp = np.abs(a6 - kr.dual_coef_).max(), np.abs(p6 - kr.predict(xt6)).max()
print(f"max |alpha - dual_coef_| = {fa:.2e}, max |tahmin farkı| = {fp:.2e}  (eşik 1e-8: "
      f"{'GEÇTİ' if max(fa, fp) < 1e-8 else 'KALDI'})")
print(f"test MSE (gerçek fonksiyona) = {np.mean((p6 - gercek(xt6[:, 0])) ** 2):.5f}")
print("süre: (K + lambda I) Cholesky çarpanlaması, tek iş parçacığı, 3 tekrarın en küçüğü")
Ns, sure = [500, 1000, 2000, 4000], []
rngt = np.random.default_rng(60)
for n in Ns:
    Xn = rngt.uniform(0, 6, (n, 1))
    Kn = rbf(Xn, Xn, 1.0) + 0.1 * np.eye(n)
    en_iyi = np.inf
    with threadpool_limits(limits=1):              # çok çekirdekli BLAS eğimi bozar
        for _ in range(3):
            t0 = time.perf_counter()
            cho_factor(Kn)
            en_iyi = min(en_iyi, time.perf_counter() - t0)
    sure.append(en_iyi)
    print(f"  N = {n:5d}: {en_iyi * 1000:8.2f} ms   K bellek {Kn.nbytes / 2 ** 20:7.1f} MiB")
egim = np.polyfit(np.log(Ns[1:]), np.log(sure[1:]), 1)[0]
print(f"log-log eğim (N = 1000..4000) = {egim:.2f}  (kuram 3; eşik 2.3 < eğim < 3.5: "
      f"{'GEÇTİ' if 2.3 < egim < 3.5 else 'KALDI'})")

# ---------------------------------------------------------------------------
print("\n=== 7. Çekirdek seçimi: N = 60, gürültü 0.2, 5 katlı CV ile seçim ===")
rng7 = np.random.default_rng(7)
x7 = rng7.uniform(0, 6, 60)[:, None]
y7 = gercek(x7[:, 0]) + 0.2 * rng7.normal(size=60)
xt7 = rng7.uniform(0, 6, 2000)[:, None]
yt7 = gercek(xt7[:, 0]) + 0.2 * rng7.normal(size=2000)
kf = KFold(5, shuffle=True, random_state=0)


def cv_mse(cek, lam):
    hatalar = []
    for i_e, i_d in kf.split(x7):
        a = krr_fit(cek(x7[i_e], x7[i_e]), y7[i_e], lam)
        hatalar.append(np.mean((cek(x7[i_d], x7[i_e]) @ a - y7[i_d]) ** 2))
    return np.mean(hatalar)


def egit_test(cek, lam):
    a = krr_fit(cek(x7, x7), y7, lam)
    return np.mean((cek(x7, x7) @ a - y7) ** 2), np.mean((cek(xt7, x7) @ a - yt7) ** 2), a


gammalar = np.logspace(-3, 3, 13)
lam7 = 1e-3
tab_g = []
print("RBF, lambda = 1e-3:")
for g in gammalar:
    cek = lambda A, Bm, g=g: rbf(A, Bm, g)
    e, t, _ = egit_test(cek, lam7)
    cv = cv_mse(cek, lam7)
    tab_g.append((g, e, cv, t))
    print(f"  gamma = {g:9.4f} (l = {1 / np.sqrt(2 * g):7.3f}): eğitim {e:.4f}  CV {cv:.4f}  test {t:.4f}")
tab_g = np.array(tab_g)
g_sec = tab_g[np.argmin(tab_g[:, 2]), 0]
print(f"CV seçimi gamma = {g_sec:.4f}; test MSE = {tab_g[np.argmin(tab_g[:, 2]), 3]:.4f}; gürültü varyansı 0.04")
u7 = lambda A: (A - 3.0) / 3.0                    # polinom için x'i [-1, 1]'e ölçekle
dereceler = list(range(1, 16))
lam7p = 1e-8
tab_d = []
print("polinom (u u' + 1)^d, u = (x - 3)/3, lambda = 1e-8:")
for d in dereceler:
    cek = lambda A, Bm, d=d: poli(u7(A), u7(Bm), 1.0, d)
    e, t, _ = egit_test(cek, lam7p)
    cv = cv_mse(cek, lam7p)
    tab_d.append((d, e, cv, t))
    print(f"  d = {d:2d}: eğitim {e:.4f}  CV {cv:.4f}  test {t:.4f}")
tab_d = np.array(tab_d)
d_sec = int(tab_d[np.argmin(tab_d[:, 2]), 0])
print(f"CV seçimi d = {d_sec}; test MSE = {tab_d[np.argmin(tab_d[:, 2]), 3]:.4f}")

fig, ax = plt.subplots(2, 2, figsize=(11, 8))
xg7 = np.linspace(0, 6, 400)[:, None]
for g, renk, ad in [(0.01, "tab:orange", "eksik uyum"), (g_sec, "tab:blue", "CV seçimi"), (1000.0, "tab:red", "aşırı öğrenme")]:
    a = krr_fit(rbf(x7, x7, g), y7, lam7)
    ax[0, 0].plot(xg7, rbf(xg7, x7, g) @ a, color=renk, label=f"gamma = {g:g} ({ad})")
ax[0, 0].plot(xg7, gercek(xg7[:, 0]), "k--", lw=1, label="gerçek fonksiyon")
ax[0, 0].scatter(x7, y7, s=12, color="k", zorder=3)
ax[0, 0].set_ylim(-2, 2); ax[0, 0].legend(fontsize=8); ax[0, 0].set_title("RBF çekirdek ridge, lambda = 1e-3")
ax[0, 1].loglog(tab_g[:, 0], tab_g[:, 1], "o-", label="eğitim")
ax[0, 1].loglog(tab_g[:, 0], tab_g[:, 2], "s-", label="5 katlı CV")
ax[0, 1].loglog(tab_g[:, 0], tab_g[:, 3], "^-", label="test")
ax[0, 1].axhline(0.04, color="gray", ls=":", label="gürültü varyansı")
ax[0, 1].set_xlabel("gamma"); ax[0, 1].set_ylabel("MSE"); ax[0, 1].legend(fontsize=8)
ax[0, 1].set_title("bant genişliği: küçük gamma = geniş çekirdek")
for d, renk, ad in [(1, "tab:orange", "eksik uyum"), (d_sec, "tab:blue", "CV seçimi"), (15, "tab:red", "yüksek derece")]:
    cek = lambda A, Bm, d=d: poli(u7(A), u7(Bm), 1.0, d)
    a = krr_fit(cek(x7, x7), y7, lam7p)
    ax[1, 0].plot(xg7, cek(xg7, x7) @ a, color=renk, label=f"d = {d} ({ad})")
ax[1, 0].plot(xg7, gercek(xg7[:, 0]), "k--", lw=1, label="gerçek fonksiyon")
ax[1, 0].scatter(x7, y7, s=12, color="k", zorder=3)
ax[1, 0].set_ylim(-2, 2); ax[1, 0].legend(fontsize=8); ax[1, 0].set_title("polinom çekirdek ridge, lambda = 1e-8")
ax[1, 1].semilogy(tab_d[:, 0], tab_d[:, 1], "o-", label="eğitim")
ax[1, 1].semilogy(tab_d[:, 0], tab_d[:, 2], "s-", label="5 katlı CV")
ax[1, 1].semilogy(tab_d[:, 0], tab_d[:, 3], "^-", label="test")
ax[1, 1].axhline(0.04, color="gray", ls=":", label="gürültü varyansı")
ax[1, 1].set_xlabel("derece d"); ax[1, 1].set_ylabel("MSE"); ax[1, 1].legend(fontsize=8)
ax[1, 1].set_title("polinom derecesi")
fig.tight_layout()
fig.savefig(CIKTI / "0015_bant_genisligi.png", dpi=130)
plt.close(fig)

# ---------------------------------------------------------------------------
print("\n=== 8. Rastgele Fourier öznitelikleri ve Nyström (N = 500, x in R^5, gamma = 0.1) ===")
g8 = 0.1
rng8 = np.random.default_rng(8)
X8 = rng8.normal(size=(500, 5))
K8 = rbf(X8, X8, g8)
nK8 = np.linalg.norm(K8)


def rff(X, D, gamma, rng):
    """z(x) = sqrt(2/D) cos(W^T x + b), W ~ N(0, 2 gamma I), b ~ U[0, 2 pi]."""
    W = rng.normal(scale=np.sqrt(2 * gamma), size=(X.shape[1], D))
    b = rng.uniform(0, 2 * np.pi, D)
    return np.sqrt(2.0 / D) * np.cos(X @ W + b)


# Bochner: E[cos(w^T Delta)] = exp(-gamma ||Delta||^2) için w ~ N(0, 2 gamma I)
delta = np.array([1.0, -0.5, 0.3, 0.0, 2.0])
w = rng8.normal(scale=np.sqrt(2 * g8), size=(1_000_000, 5))
mc, kesin = np.cos(w @ delta).mean(), np.exp(-g8 * delta @ delta)
print(f"Bochner: E[cos(w^T Delta)] Monte Carlo = {mc:.5f}, exp(-gamma ||Delta||^2) = {kesin:.5f}"
      f"  (eşik fark < 3e-3: {'GEÇTİ' if abs(mc - kesin) < 3e-3 else 'KALDI'})")
# sklearn RBFSampler ile aynı formül
rs = RBFSampler(gamma=g8, n_components=200, random_state=0).fit(X8)
z_biz = np.sqrt(2.0 / 200) * np.cos(X8 @ rs.random_weights_ + rs.random_offset_)
print(f"RBFSampler ağırlıklarıyla bizim z ile transform farkı = {np.abs(z_biz - rs.transform(X8)).max():.2e}"
      f"; ağırlık std = {rs.random_weights_.std():.4f}, sqrt(2 gamma) = {np.sqrt(2 * g8):.4f}")
Ds = [10, 30, 100, 300, 1000, 3000, 10000]
rff_hata = []
for D in Ds:
    h = [np.linalg.norm(K8 - (Z := rff(X8, D, g8, np.random.default_rng(100 + s))) @ Z.T) / nK8 for s in range(5)]
    rff_hata.append(np.mean(h))
    print(f"  RFF D = {D:5d}: ||K - Z Z^T||_F / ||K||_F = {np.mean(h):.4f}  (5 tohum ortalaması)")
egim8 = np.polyfit(np.log(Ds), np.log(rff_hata), 1)[0]
print(f"log-log eğim = {egim8:.3f}  (kuram -0.5; eşik |eğim + 0.5| < 0.05: {'GEÇTİ' if abs(egim8 + 0.5) < 0.05 else 'KALDI'})")
ms = [10, 30, 100, 300, 500]
ny_hata = []
for m in ms:
    ny = Nystroem(kernel="rbf", gamma=g8, n_components=m, random_state=0).fit(X8)
    idx = ny.component_indices_
    C, W8 = K8[:, idx], K8[np.ix_(idx, idx)]
    K_ny = C @ np.linalg.pinv(W8, rcond=1e-12, hermitian=True) @ C.T     # K ~ C W^+ C^T
    Zs = ny.transform(X8)
    ny_hata.append(np.linalg.norm(K8 - K_ny) / nK8)
    print(f"  Nyström m = {m:3d}: göreli hata = {ny_hata[-1]:.2e}; sklearn Z Z^T ile fark = "
          f"{np.abs(Zs @ Zs.T - K_ny).max():.2e}")
ev8 = np.linalg.eigvalsh(K8)[::-1]
for m in [10, 30, 100]:
    print(f"  en iyi rütbe-{m} (özayrışım) göreli hata = {np.sqrt((ev8[m:] ** 2).sum()) / nK8:.2e}")
# RFF ile çekirdek ridge: Bölüm 6 verisi, D özniteliğinde doğrusal ridge
print("RFF ridge, Bölüm 6 verisi (gamma = 1, lambda = 0.1), kesin çekirdek ridge tahminine uzaklık:")
for D in [10, 100, 1000, 10000]:
    r = np.random.default_rng(200)
    W = r.normal(scale=np.sqrt(2.0), size=(1, D))
    b = r.uniform(0, 2 * np.pi, D)
    Z, Zt = np.sqrt(2.0 / D) * np.cos(x6 @ W + b), np.sqrt(2.0 / D) * np.cos(xt6 @ W + b)
    wD = np.linalg.solve(Z.T @ Z + 0.1 * np.eye(D), Z.T @ y6)          # D x D çözüm: O(N D^2 + D^3)
    print(f"  D = {D:5d}: max |tahmin - KRR| = {np.abs(Zt @ wD - p6).max():.4f}")

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
ax[0].loglog(Ds, rff_hata, "o-", label="RFF, D öznitelik")
ax[0].loglog(Ds, rff_hata[0] * (np.array(Ds) / Ds[0]) ** -0.5, "k:", label="eğim -1/2")
ax[0].loglog(ms, ny_hata, "s-", label="Nyström, m nokta")
ax[0].set_xlabel("öznitelik sayısı (D ya da m)"); ax[0].set_ylabel("||K - K_yaklaşık||_F / ||K||_F")
ax[0].set_title("Gram matrisi yaklaşım hatası (N = 500)"); ax[0].legend(fontsize=8)
dd = np.linspace(-6, 6, 400)[:, None]
ax[1].plot(dd, np.exp(-0.5 * dd[:, 0] ** 2), "k", lw=2, label="k(Δ) = exp(-0.5 Δ²)")
for D, renk in [(10, "tab:red"), (100, "tab:orange"), (1000, "tab:blue")]:
    Z0 = rff(np.zeros((1, 1)), D, 0.5, np.random.default_rng(300))
    Zd = rff(dd, D, 0.5, np.random.default_rng(300))          # aynı tohum: aynı W, b
    ax[1].plot(dd, Zd @ Z0.ravel(), color=renk, lw=1, label=f"z(Δ)^T z(0), D = {D}")
ax[1].set_xlabel("Δ = x - x'"); ax[1].set_title("RFF yaklaşımı, 1B"); ax[1].legend(fontsize=8)
fig.tight_layout()
fig.savefig(CIKTI / "0015_rff_nystrom.png", dpi=130)
plt.close(fig)

# ---------------------------------------------------------------------------
print("\n=== 9. Çekirdek PCA: iç içe halkalar (N = 400, RBF gamma = 2) ===")
X9, y9 = make_circles(n_samples=400, factor=0.3, noise=0.05, random_state=0)
Xt9, yt9 = make_circles(n_samples=200, factor=0.3, noise=0.05, random_state=1)
g9, N9 = 2.0, len(X9)
K9 = rbf(X9, X9, g9)
O9 = np.full((N9, N9), 1.0 / N9)
Kt9 = K9 - O9 @ K9 - K9 @ O9 + O9 @ K9 @ O9                  # PRML (12.85)
lam9, U9 = np.linalg.eigh(Kt9)
lam9, U9 = lam9[::-1], U9[:, ::-1]                            # büyükten küçüğe
print("K~ en büyük 5 özdeğer:", lam9[:5], " en küçük:", lam9[-1])
print("K~ satır toplamı max |.| =", np.abs(Kt9.sum(1)).max())
A9 = U9[:, :2] / np.sqrt(lam9[:2])                            # a_i = u_i / sqrt(lambda_i): lambda_i a^T a = 1
print("normalizasyon lambda_i a_i^T a_i =", lam9[:2] * (A9 ** 2).sum(0))
Y9 = Kt9 @ A9                                                 # y_i(x_n) = sum_m a_im k~(x_n, x_m) = sqrt(lambda) u
kp = KernelPCA(n_components=2, kernel="rbf", gamma=g9, eigen_solver="dense").fit(X9)
Ys = kp.transform(X9)
isaret = np.sign((Y9 * Ys).sum(0))
f9 = np.abs(Y9 * isaret - Ys).max()
print(f"eğitim izdüşümü: max |biz - sklearn| (işaret hizalı) = {f9:.2e}; özdeğer farkı = "
      f"{np.abs(lam9[:2] - kp.eigenvalues_).max():.2e}")
Kte = rbf(Xt9, X9, g9)
Ote = np.full((len(Xt9), N9), 1.0 / N9)
Kte_t = Kte - Ote @ K9 - Kte @ O9 + Ote @ K9 @ O9            # yeni noktalar için merkezleme
Yte = Kte_t @ A9
f9t = np.abs(Yte * isaret - kp.transform(Xt9)).max()
print(f"test izdüşümü: max |biz - sklearn| = {f9t:.2e}  (eşik 1e-8: {'GEÇTİ' if max(f9, f9t) < 1e-8 else 'KALDI'})")
print("izdüşüm ortalaması (eğitim):", Y9.mean(0))
# açık eşlemeyle merkezleme denetimi: polinom (x^T x' + 1)^2
P9 = poli_esleme(X9, 1.0, 2)
Kp9 = poli(X9, X9, 1.0, 2)
Kp9t = Kp9 - O9 @ Kp9 - Kp9 @ O9 + O9 @ Kp9 @ O9
Pc = P9 - P9.mean(0)
print(f"(12.85) ile açık merkezleme farkı (polinom d = 2) = {np.abs(Pc @ Pc.T - Kp9t).max():.2e}")
lr = LogisticRegression()
acc_k = lr.fit(Y9[:, :1], y9).score(Yte[:, :1], yt9)
Yl = PCA(2).fit(X9)
acc_l = LogisticRegression().fit(Yl.transform(X9)[:, :1], y9).score(Yl.transform(Xt9)[:, :1], yt9)
print(f"1. bileşenle lojistik regresyon test doğruluğu: çekirdek PCA {acc_k:.3f}, doğrusal PCA {acc_l:.3f}"
      f"  (eşik çekirdek > 0.95: {'GEÇTİ' if acc_k > 0.95 else 'KALDI'})")
print("bant genişliğinin etkisi (sklearn KernelPCA, 1. ve ilk 2 bileşenle test doğruluğu):")
for g in [0.5, 2.0, 10.0, 15.0]:
    kpg = KernelPCA(n_components=3, kernel="rbf", gamma=g, eigen_solver="dense").fit(X9)
    Ya, Yb = kpg.transform(X9), kpg.transform(Xt9)
    s1 = LogisticRegression().fit(Ya[:, :1], y9).score(Yb[:, :1], yt9)
    s2 = LogisticRegression().fit(Ya[:, :2], y9).score(Yb[:, :2], yt9)
    print(f"  gamma = {g:4.1f}: özdeğerler {np.round(kpg.eigenvalues_, 2)}  1 bileşen {s1:.3f}  2 bileşen {s2:.3f}")

fig, ax = plt.subplots(1, 3, figsize=(12, 3.8))
for a_, Y_, bas in [(ax[0], X9, "veri (x1, x2)"), (ax[1], Yl.transform(X9), "doğrusal PCA"),
                    (ax[2], Y9, f"çekirdek PCA, RBF gamma = {g9:g}")]:
    a_.scatter(Y_[y9 == 0, 0], Y_[y9 == 0, 1], s=8, color="tab:blue", label="dış halka")
    a_.scatter(Y_[y9 == 1, 0], Y_[y9 == 1, 1], s=8, color="tab:orange", label="iç halka")
    a_.set_title(bas); a_.set_xlabel("1. bileşen" if a_ is not ax[0] else "x1")
    a_.set_ylabel("2. bileşen" if a_ is not ax[0] else "x2")
ax[0].legend(fontsize=8)
fig.tight_layout()
fig.savefig(CIKTI / "0015_cekirdek_pca.png", dpi=130)
plt.close(fig)
print("\nPNG: 0015_bant_genisligi.png, 0015_rff_nystrom.png, 0015_cekirdek_pca.png")
