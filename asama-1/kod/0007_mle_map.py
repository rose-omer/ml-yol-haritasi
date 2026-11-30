"""Ders 0007 — En büyük olabilirlik ve MAP.

Bölümler:
  1. Elle örnek: Bernoulli (4 yazı / 5 atış, 3 / 3 atış) ve Gauss (1, 2, 6)
  2. MLE ve MAP: kapalı biçim ile elle yazılmış gradyan inişi (Bernoulli, Gauss)
  3. MLE = ampirik dağılımla KL'yi en küçültme (kategorik, C = 3)
  4. Gauss varyans MLE'sinin yanlılığı ve N-1 düzeltmesi (Monte Carlo)
  5. Fisher bilgisi benzetimle: skor ortalaması, skor kovaryansı, eksi beklenen Hessian
  6. Asimptotik normallik ve Cramér-Rao alt sınırı (Monte Carlo)
  7. MAP = ridge (Gauss önseli) ve lasso (Laplace önseli)
  8. Yeniden parametreleme: MLE değişmez, MAP değişir (logit)
  9. Az veri: sıfır sayım, MLE ile MAP
 10. Grafikler: örnek sayısına göre tahmin hatası; standartlaştırılmış MLE dağılımı
Yalnız CPU, birkaç saniye. Tohum sabit.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from sklearn.linear_model import Lasso, Ridge

CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
rng = np.random.default_rng(0)             # tohum sabit
np.set_printoptions(precision=6, suppress=True)


def goreli(a, b):
    """Göreli hata |a - b| / |b| (vektörde 2-normu)."""
    return np.linalg.norm(np.subtract(a, b)) / np.linalg.norm(b)


def gradyan_inisi(grad, x0, eta, adim):
    """x <- x - eta * grad(x); adim kez. Gradyan normu 1e-13 altına inerse erken durur."""
    x = np.array(x0, dtype=float)
    for t in range(adim):
        g = grad(x)
        if np.linalg.norm(g) < 1e-13:
            break
        x = x - eta * g
    return x, t + 1


def bern_loglik(theta, k, N):
    """Bernoulli log-olabilirliği: k ln(theta) + (N - k) ln(1 - theta)."""
    return k * np.log(theta) + (N - k) * np.log(1 - theta)


def bern_map(k, N, a, b):
    """Beta(a, b) önselli Bernoulli MAP'i (theta ölçeğinde kip)."""
    return (k + a - 1) / (N + a + b - 2)


def sigmoid(f):
    return 1.0 / (1.0 + np.exp(-f))


# ---------------------------------------------------------------- 1
print("=== 1. Elle örnek ===")
x_b = np.array([1, 0, 1, 1, 1])
k, N = x_b.sum(), x_b.size
print(f"Bernoulli veri {x_b.tolist()}: k = {k}, N = {N}")
for th in [0.5, 0.8]:
    print(f"  ell({th}) = {bern_loglik(th, k, N):.5f}   L({th}) = {np.exp(bern_loglik(th, k, N)):.5f}")
print(f"  MLE k/N = {k / N:.4f}")
H_emp = -(0.2 * np.log(0.2) + 0.8 * np.log(0.8))
print(f"  H(p_hat) = {H_emp:.5f}   NLL(0.8)/N = {-bern_loglik(0.8, k, N) / N:.5f}"
      f"   KL(p_hat || Ber(0.8)) = {-H_emp - bern_loglik(0.8, k, N) / N:.2e}")
F1 = 1 / (0.8 * 0.2)
print(f"  F(0.8) = 1/(theta(1-theta)) = {F1:.4f}   CR sınırı 1/(N F) = {1 / (N * F1):.4f}")
print(f"  MAP Beta(2,2) = {bern_map(k, N, 2, 2):.4f}   MAP logit ölçeğinde -> theta = "
      f"{(k + 2) / (N + 4):.4f}")
print(f"Sıfır sayım [1, 1, 1]: MLE = {3 / 3:.4f}   MAP Beta(2,2) = {bern_map(3, 3, 2, 2):.4f}")

x_g = np.array([1.0, 2.0, 6.0])
mu = x_g.mean()
ss = np.sum((x_g - mu) ** 2)
print(f"Gauss veri {x_g.tolist()}: ortalama = {mu:.4f}, kareler toplamı = {ss:.4f}")
print(f"  varyans MLE (1/N) = {ss / 3:.4f}   N-1 ile = {ss / 2:.4f}   np.var ddof=0/1: "
      f"{np.var(x_g):.4f} / {np.var(x_g, ddof=1):.4f}")
s2, tau2, b_lap = 4.0, 1.0, 1.0
mu_map = (x_g.sum() / s2) / (3 / s2 + 1 / tau2)
print(f"  MAP mu, sigma^2 = 4, önsel N(0, 1): {mu_map:.6f}   ridge biçimi sum/(N + lambda) = "
      f"{x_g.sum() / (3 + s2 / tau2):.6f}")
mu_lap = np.sign(mu) * max(abs(mu) - s2 / (3 * b_lap), 0)
print(f"  MAP mu, Laplace(0, b = 1) önseli: x_bar - sigma^2/(N b) = {mu_lap:.6f}")

# ---------------------------------------------------------------- 2
print("\n=== 2. Kapalı biçim ile gradyan inişi ===")
EPS_GI = 1e-6
xb = rng.binomial(1, 0.3, size=50)
k, N = int(xb.sum()), xb.size
print(f"Bernoulli: N = {N}, k = {k}")
for ad, a, b in [("MLE", 1, 1), ("MAP Beta(2,2)", 2, 2), ("MAP Beta(5,5)", 5, 5)]:
    n1, n0 = k + a - 1, N - k + b - 1            # önsel, sayımlara a-1 ve b-1 ekler
    grad = lambda th: -(n1 / th - n0 / (1 - th)) / N
    th_gi, t = gradyan_inisi(grad, [0.5], 0.1, 5000)
    kapali = bern_map(k, N, a, b)
    print(f"  {ad:14s} kapalı = {kapali:.10f}  GI = {th_gi[0]:.10f}  adım = {t:4d}  "
          f"göreli fark = {goreli(th_gi[0], kapali):.1e}  (eşik {EPS_GI:.0e})")

xg = rng.normal(1.0, 2.0, size=40)
N = xg.size
mu_k, var_k = xg.mean(), np.mean((xg - xg.mean()) ** 2)


def grad_gauss(p):
    """p = (mu, s), s = ln sigma. Amaç: NLL/N = s + mean((x - mu)^2) / (2 e^{2s}) + sabit."""
    m, s = p
    v = np.exp(2 * s)
    return np.array([-(xg.mean() - m) / v, 1 - np.mean((xg - m) ** 2) / v])


p_gi, t = gradyan_inisi(grad_gauss, [0.0, 0.0], 0.4, 20000)
print(f"Gauss: N = {N}")
print(f"  mu   kapalı = {mu_k:.10f}  GI = {p_gi[0]:.10f}  göreli fark = {goreli(p_gi[0], mu_k):.1e}  (eşik {EPS_GI:.0e})")
print(f"  s^2  kapalı = {var_k:.10f}  GI = {np.exp(2 * p_gi[1]):.10f}  göreli fark = "
      f"{goreli(np.exp(2 * p_gi[1]), var_k):.1e}  (eşik {EPS_GI:.0e})  adım = {t}")
s2, m0, tau2 = 4.0, 0.0, 0.25                    # bilinen gürültü varyansı, önsel N(m0, tau2)
mu_map_k = (xg.sum() / s2 + m0 / tau2) / (N / s2 + 1 / tau2)
grad_map = lambda m: (-(xg.mean() - m) / s2 + (m - m0) / (tau2 * N))
m_gi, t = gradyan_inisi(grad_map, [0.0], 2.0, 20000)
print(f"  MAP mu (sigma^2 = 4, önsel N(0, 0.25)) kapalı = {mu_map_k:.10f}  GI = {m_gi[0]:.10f}  "
      f"göreli fark = {goreli(m_gi[0], mu_map_k):.1e}  (eşik {EPS_GI:.0e})")

# ---------------------------------------------------------------- 3
print("\n=== 3. MLE = ampirik dağılımla KL'yi en küçültme ===")
yc = rng.choice(3, size=30, p=[0.5, 0.3, 0.2])
p_hat = np.bincount(yc, minlength=3) / yc.size
H_hat = -np.sum(p_hat * np.log(p_hat))
print("p_hat =", p_hat, f"  H(p_hat) = {H_hat:.6f}")
for q in [np.array([1 / 3, 1 / 3, 1 / 3]), np.array([0.5, 0.3, 0.2]), p_hat]:
    nll_N = -np.mean(np.log(q[yc]))
    kl = np.sum(p_hat * np.log(p_hat / q))
    print(f"  q = {np.round(q, 4)}  NLL/N = {nll_N:.6f}  KL = {kl:.6f}  "
          f"NLL/N - KL = {nll_N - kl:.6f}")
dirs = rng.dirichlet(np.ones(3), size=20000)      # 20 000 rastgele q
nll_all = -np.log(dirs[:, yc]).mean(axis=1)
print(f"  20 000 rastgele q içinde en küçük NLL/N = {nll_all.min():.6f}  >=  H(p_hat) = {H_hat:.6f}")

# ---------------------------------------------------------------- 4
print("\n=== 4. Gauss varyans MLE'sinin yanlılığı ===")
sig2, R = 4.0, 200000
for N in [2, 5, 20]:
    X = rng.normal(1.0, 2.0, size=(R, N))
    v_mle = X.var(axis=1, ddof=0)
    v_unb = X.var(axis=1, ddof=1)
    se = v_mle.std() / np.sqrt(R)
    print(f"  N = {N:2d}: E[s2_MLE] = {v_mle.mean():.4f} (kuram (N-1)/N sigma^2 = {(N - 1) / N * sig2:.4f}, "
          f"SH {se:.4f})   E[s2_N-1] = {v_unb.mean():.4f} (kuram {sig2:.4f})")

# ---------------------------------------------------------------- 5
print("\n=== 5. Fisher bilgisi benzetimle ===")
M = 1_000_000
th = 0.3
x = rng.binomial(1, th, size=M).astype(float)
skor = x / th - (1 - x) / (1 - th)               # d/dtheta ln p(x|theta)
hess = -x / th**2 - (1 - x) / (1 - th) ** 2      # d2/dtheta2 ln p(x|theta)
F_k = 1 / (th * (1 - th))
print(f"Bernoulli theta = {th}, M = {M:,}: kuram F = {F_k:.6f}")
print(f"  E[skor] = {skor.mean():+.6f} (SH {skor.std() / np.sqrt(M):.6f})")
print(f"  E[skor^2] = {np.mean(skor**2):.6f} (SH {np.std(skor**2) / np.sqrt(M):.6f})  "
      f"z = {(np.mean(skor**2) - F_k) / (np.std(skor**2) / np.sqrt(M)):+.2f}  (eşik |z| < 3)")
print(f"  -E[Hessian] = {-hess.mean():.6f} (SH {hess.std() / np.sqrt(M):.6f})  "
      f"z = {(-hess.mean() - F_k) / (hess.std() / np.sqrt(M)):+.2f}  (eşik |z| < 3)")

mu0, v0 = 1.0, 4.0
x = rng.normal(mu0, np.sqrt(v0), size=M)
S = np.column_stack([(x - mu0) / v0, -1 / (2 * v0) + (x - mu0) ** 2 / (2 * v0**2)])  # (mu, sigma^2) skoru
Hs = np.stack([np.full(M, -1 / v0), -(x - mu0) / v0**2,
               -(x - mu0) / v0**2, 1 / (2 * v0**2) - (x - mu0) ** 2 / v0**3], axis=1)
F_g = np.diag([1 / v0, 1 / (2 * v0**2)])
SS = S.T @ S / M
mH = -Hs.mean(axis=0).reshape(2, 2)
print(f"Gauss mu = {mu0}, sigma^2 = {v0}: kuram F = diag(1/sigma^2, 1/(2 sigma^4)) = "
      f"diag({F_g[0, 0]}, {F_g[1, 1]})")
print("  E[skor] =", S.mean(axis=0))
print("  E[skor skor^T] =\n", SS)
print("  -E[Hessian] =\n", mH)
se_SS = (S[:, :, None] * S[:, None, :]).reshape(M, 4).std(axis=0).reshape(2, 2) / np.sqrt(M)
se_H = Hs.std(axis=0).reshape(2, 2) / np.sqrt(M)
print(f"  en büyük |z|: skor kovaryansı {np.max(np.abs((SS - F_g) / np.where(se_SS > 0, se_SS, 1))):.2f}"
      f"   -Hessian {np.max(np.abs((mH - F_g) / np.where(se_H > 0, se_H, 1))):.2f}  (eşik 3)")

thU = 2.0
x = rng.uniform(0, thU, size=M)
skorU = np.full(M, -1 / thU)                     # ln p = -ln theta, 0 < x < theta
print(f"Karşı örnek U(0, {thU}): E[skor] = {skorU.mean():+.4f} (sıfır değil)  "
      f"E[skor^2] = {np.mean(skorU**2):.4f}  -E[Hessian] = {-1 / thU**2:+.4f}")

# ---------------------------------------------------------------- 6
print("\n=== 6. Asimptotik normallik ve Cramér-Rao ===")
R = 20000
th = 0.3
for N in [10, 100, 1000]:
    th_hat = rng.binomial(N, th, size=R) / N
    z = np.sqrt(N * F_k) * (th_hat - th)
    print(f"  Bernoulli N = {N:4d}: N Var = {N * th_hat.var():.4f}  1/F = {1 / F_k:.4f}  "
          f"z ortalama {z.mean():+.4f}  z varyans {z.var():.4f}")
for N in [10, 100]:
    X = rng.normal(mu0, np.sqrt(v0), size=(R, N))
    v_unb = X.var(axis=1, ddof=1)
    print(f"  Gauss s2_(N-1), N = {N:3d}: Var = {v_unb.var():.4f}  CR sınırı 2 sigma^4/N = "
          f"{2 * v0**2 / N:.4f}  kuram 2 sigma^4/(N-1) = {2 * v0**2 / (N - 1):.4f}")
    print(f"  Gauss ortalama,  N = {N:3d}: Var = {X.mean(axis=1).var():.5f}  CR sınırı sigma^2/N = {v0 / N:.5f}")
Nu = 100
mx = rng.uniform(0, thU, size=(R, Nu)).max(axis=1)
print(f"  U(0, 2), N = {Nu}: yansız (N+1)/N max x varyansı = {((Nu + 1) / Nu * mx).var():.6f}"
      f"   'CR' 1/(N E[skor^2]) = {thU**2 / Nu:.6f} (sınır geçerli değil)")

# ---------------------------------------------------------------- 7
print("\n=== 7. MAP = ridge ve lasso ===")
N, D = 50, 5
X = rng.normal(size=(N, D))
w_g = np.array([2.0, -1.0, 0.0, 0.0, 0.5])
sig2 = 1.0
y = X @ w_g + rng.normal(0, np.sqrt(sig2), size=N)
tau2 = 0.25
lam = sig2 / tau2
w_ridge = np.linalg.solve(X.T @ X + lam * np.eye(D), X.T @ y)
L_r = np.linalg.eigvalsh(X.T @ X / sig2 + np.eye(D) / tau2).max()
grad_r = lambda w: -X.T @ (y - X @ w) / sig2 + w / tau2    # -ln posterior'un gradyanı
w_gi, t = gradyan_inisi(grad_r, np.zeros(D), 1 / L_r, 20000)
w_sk = Ridge(alpha=lam, fit_intercept=False).fit(X, y).coef_
print(f"Ridge: lambda = sigma^2/tau^2 = {lam}")
print("  kapalı biçim =", w_ridge)
print(f"  GI (MAP amacı) göreli fark = {goreli(w_gi, w_ridge):.1e} ({t} adım)   "
      f"sklearn Ridge göreli fark = {goreli(w_sk, w_ridge):.1e}")

b = 0.1
L_l = np.linalg.eigvalsh(X.T @ X / sig2).max()
eta = 1 / L_l
w = np.zeros(D)
for t in range(100000):                       # ISTA: gradyan adımı + yumuşak eşik
    z = w - eta * (-X.T @ (y - X @ w) / sig2)
    w_yeni = np.sign(z) * np.maximum(np.abs(z) - eta / b, 0)
    if np.max(np.abs(w_yeni - w)) < 1e-15:
        w = w_yeni
        break
    w = w_yeni
alpha = sig2 / (N * b)
w_sk = Lasso(alpha=alpha, fit_intercept=False, tol=1e-14, max_iter=1_000_000).fit(X, y).coef_
print(f"Lasso: b = {b}, sklearn alpha = sigma^2/(N b) = {alpha}")
print("  ISTA (MAP amacı) =", w, f"({t + 1} adım)")
print("  sklearn Lasso    =", w_sk, f"  göreli fark = {goreli(w, w_sk):.1e}")
print("  sıfır katsayı sayısı: ridge", int(np.sum(np.abs(w_ridge) < 1e-12)), " lasso", int(np.sum(w == 0)))

# ---------------------------------------------------------------- 8
print("\n=== 8. Yeniden parametreleme: theta ile logit phi ===")
for k, N, a, b in [(4, 5, 2, 2), (4, 5, 1, 1), (0, 3, 2, 2)]:
    # MLE: phi'de -ln L = -[k ln s + (N-k) ln(1-s)], türev N s - k
    gm = lambda f: np.array([(N * sigmoid(f[0]) - k) / N])
    # MAP: phi yoğunluğu Jacobian ile; -ln p = -[(k+a) ln s + (N-k+b) ln(1-s)], türev (N+a+b) s - (k+a)
    gp = lambda f: np.array([((N + a + b) * sigmoid(f[0]) - (k + a)) / N])
    if 0 < k < N:
        f_mle, _ = gradyan_inisi(gm, [0.0], 2.0, 20000)
        mle_txt = f"{sigmoid(f_mle[0]):.6f}"
    else:
        mle_txt = "sınırda (phi -> -sonsuz)"
    f_map, _ = gradyan_inisi(gp, [0.0], 2.0, 20000)
    print(f"  k = {k}, N = {N}, Beta({a},{b}): MLE theta = {k / N:.6f}, phi'de GI -> {mle_txt} | "
          f"MAP theta = {bern_map(k, N, a, b):.6f}, MAP phi'de GI -> theta = {sigmoid(f_map[0]):.6f} "
          f"(formül (k+a)/(N+a+b) = {(k + a) / (N + a + b):.6f})")

# ---------------------------------------------------------------- 9
print("\n=== 9. Az veri: sıfır sayım ===")
th = 0.1
R = 200000
for N in [3, 10, 30]:
    kk = rng.binomial(N, th, size=R)
    print(f"  theta = {th}, N = {N:2d}: P(k = 0) kuram {(1 - th) ** N:.4f}, benzetim {np.mean(kk == 0):.4f}"
          f" | MSE MLE {np.mean((kk / N - th) ** 2):.5f}  MAP Beta(2,2) {np.mean((bern_map(kk, N, 2, 2) - th) ** 2):.5f}")
    kl_map = th * np.log(th / bern_map(kk, N, 2, 2)) + (1 - th) * np.log((1 - th) / (1 - bern_map(kk, N, 2, 2)))
    print(f"        beklenen test log-kaybı fazlası KL(theta* || theta_hat): MLE sonsuz "
          f"(oran {np.mean((kk == 0) | (kk == N)):.4f}),  MAP ortalama {kl_map.mean():.4f}")
kk, N = 0, 10
yeni = 1                                          # yeni gözlem: yazı
print(f"  k = 0, N = 10 sonrası yeni x = 1 için log-kayıp: MLE -ln(0) = sonsuz,  "
      f"MAP -ln({bern_map(kk, N, 2, 2):.4f}) = {-np.log(bern_map(kk, N, 2, 2)):.4f}")

# ---------------------------------------------------------------- 10
print("\n=== 10. Grafikler ===")
Ns = np.array([2, 3, 5, 8, 13, 20, 32, 50, 80, 130, 200, 320, 500, 800, 1000])
R = 20000
th = 0.3
mse_mle, mse_map = [], []
for N in Ns:
    kk = rng.binomial(N, th, size=R)
    mse_mle.append(np.mean((kk / N - th) ** 2))
    mse_map.append(np.mean((bern_map(kk, N, 2, 2) - th) ** 2))
mse_mle, mse_map = np.array(mse_mle), np.array(mse_map)
Rg = 5000
ort_mle, ort_unb = [], []
for N in Ns:
    Xg = rng.normal(mu0, np.sqrt(v0), size=(Rg, N))
    ort_mle.append(Xg.var(axis=1, ddof=0).mean())
    ort_unb.append(Xg.var(axis=1, ddof=1).mean())
th0 = 0.1
sifir = np.array([np.mean(np.isin(rng.binomial(N, th0, size=R), [0, N])) for N in Ns])
print("  N   :", Ns.tolist())
print("  theta* = 0.3, MLE MSE / CR sınırı:", np.round(mse_mle / (th * (1 - th) / Ns), 3).tolist())
print("  theta* = 0.3, MAP MSE / MLE MSE  :", np.round(mse_map / mse_mle, 3).tolist())
print("  theta* = 0.1, MLE bir sonuca 0 olasılık verir (k = 0 ya da N):", np.round(sifir, 4).tolist())

fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
ax[0].loglog(Ns, mse_mle, "o-", label="MLE  k/N")
ax[0].loglog(Ns, mse_map, "s-", label="MAP  Beta(2,2)")
ax[0].loglog(Ns, th * (1 - th) / Ns, "k--", label="Cramér-Rao  θ(1−θ)/N")
ax[0].set_xlabel("N (örnek sayısı)")
ax[0].set_ylabel("ortalama kare hata")
ax[0].set_title("(a) Bernoulli, θ* = 0,3")
ax[0].legend()
ax[0].grid(True, which="both", alpha=0.3)
ax[1].semilogx(Ns, np.array(ort_mle) / v0, "o-", label="1/N ile (MLE)")
ax[1].semilogx(Ns, np.array(ort_unb) / v0, "s-", label="1/(N−1) ile")
ax[1].semilogx(Ns, (Ns - 1) / Ns, "k--", label="kuram (N−1)/N")
ax[1].set_xlabel("N (örnek sayısı)")
ax[1].set_ylabel("E[σ̂²] / σ²")
ax[1].set_title("(b) Gauss varyansı, σ² = 4")
ax[1].legend()
ax[1].grid(True, which="both", alpha=0.3)
ax[2].semilogx(Ns, sifir, "o-", label="benzetim")
ax[2].semilogx(Ns, (1 - th0) ** Ns + th0 ** Ns, "k--", label="kuram (1−θ)ᴺ + θᴺ")
ax[2].set_xlabel("N (örnek sayısı)")
ax[2].set_ylabel("oran")
ax[2].set_title("(c) θ* = 0,1: MLE'nin 0 ya da 1 verme oranı")
ax[2].legend()
ax[2].grid(True, which="both", alpha=0.3)
fig.tight_layout()
fig.savefig(CIKTI / "0007_hata_n.png", dpi=120)
plt.close(fig)

th = 0.3
fig, ax = plt.subplots(1, 2, figsize=(11, 4.0))
zz = np.linspace(-4, 4, 400)
for i, N in enumerate([20, 1000]):
    th_hat = rng.binomial(N, th, size=R) / N
    z = np.sqrt(N * F_k) * (th_hat - th)
    adim = np.sqrt(N * F_k) / N                  # z'nin ızgara aralığı: k bir artınca z bu kadar artar
    m = max(1, int(round(0.2 / adim)))           # kutu genişliği = m ızgara aralığı (en az 0,2)
    m += 1 - m % 2                               # m tek olsun: z = 0 kutunun ortasında kalır
    n = int(np.ceil(4.5 / (m * adim)))
    ax[i].hist(z, bins=(np.arange(-n, n + 1) + 0.5) * m * adim,
               density=True, alpha=0.6, label="benzetim")
    ax[i].plot(zz, stats.norm.pdf(zz), "k-", label="N(0, 1)")
    ax[i].set_title(f"√(N F) (θ̂ − θ*),  θ* = 0,3,  N = {N}")
    ax[i].set_xlim(-4, 4)
    ax[i].legend()
fig.tight_layout()
fig.savefig(CIKTI / "0007_asimptotik.png", dpi=120)
plt.close(fig)
print("PNG:", "0007_hata_n.png", "0007_asimptotik.png")
