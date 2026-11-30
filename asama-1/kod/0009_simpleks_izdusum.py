"""Ders 0009 — Konveks optimizasyon, dualite ve KKT.

Bölümler:
  1. Elle örnekler: simpleks izdüşümü, L2 topuna izdüşüm (norm kırpma), dual norm, L ve mu
  2. Konvekslik denetimi: lojistik kayıp (Hessian ve kiriş testi), iki katmanlı ReLU ağı
  3. Simpleks izdüşümü: KKT'den kapalı biçim; ikiye bölme, SLSQP ve KKT artıklarıyla denetim
  4. İzdüşümlü gradyan inişi: simpleks üzerinde ikinci dereceden problem, dualite açığı
  5. L2 topuna izdüşüm: norm kırpma formülü SLSQP ile
Yalnız CPU, birkaç saniye. Tohum sabit.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np
from scipy import optimize, special

CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
rng = np.random.default_rng(0)             # tohum sabit
np.set_printoptions(precision=6, suppress=True)


def simpleks_izdusum(y):
    """Olasılık simpleksine Öklid izdüşümü (KKT'den; WCP Algoritma 1).

    x_i = max(y_i - tau, 0), tau = (u_1 + ... + u_k - 1) / k.
    k: u_j - (u_1 + ... + u_j - 1) / j > 0 koşulunu sağlayan en büyük j.
    """
    u = np.sort(y)[::-1]                   # azalan sıra
    toplam = np.cumsum(u)                  # u_1 + ... + u_j
    j = np.arange(1, len(y) + 1)
    k = j[u - (toplam - 1) / j > 0][-1]    # koşulu sağlayan en büyük j
    tau = (toplam[k - 1] - 1) / k
    return np.maximum(y - tau, 0.0), tau, k


def simpleks_ikiye_bolme(y, adim=200):
    """Aynı tau'yu phi(tau) = sum max(y_i - tau, 0) = 1 denkleminden ikiye bölmeyle bulur."""
    alt, ust = y.min() - 1.0, y.max()      # phi(alt) >= 1, phi(ust) = 0
    for _ in range(adim):
        orta = 0.5 * (alt + ust)
        if np.maximum(y - orta, 0).sum() > 1:
            alt = orta
        else:
            ust = orta
    tau = 0.5 * (alt + ust)
    return np.maximum(y - tau, 0.0), tau


def slsqp(amac, grad, x0, kisitlar, sinir=None):
    """SciPy SLSQP ile bağımsız çözüm (karşılaştırma için)."""
    s = optimize.minimize(amac, x0, jac=grad, method="SLSQP", bounds=sinir,
                          constraints=kisitlar, options={"ftol": 1e-15, "maxiter": 1000})
    return s.x


def l2_top_izdusum(y, rho):
    """L2 topuna izdüşüm = norm kırpma: y * min(1, rho / ||y||)."""
    n = np.linalg.norm(y)
    return y * min(1.0, rho / n) if n > 0 else y


# ---------------------------------------------------------------- 1
print("=== 1. Elle örnekler ===")
y = np.array([1.0, 0.5, -0.5])
u = np.sort(y)[::-1]
for j in range(1, 4):
    deger = u[j - 1] - (u[:j].sum() - 1) / j
    print(f"j={j}: u_j - (toplam - 1)/j = {deger:+.4f}  -> {'> 0' if deger > 0 else '<= 0'}")
x, tau, k = simpleks_izdusum(y)
lam = np.maximum(tau - y, 0.0)             # KKT: x_i = 0 ise lambda_i = nu - y_i, yoksa 0
nu = tau                                   # eşitlik çarpanı nu = tau
birincil = 0.5 * np.sum((x - y) ** 2)
c = lam - nu                               # g(lambda, nu) = -1/2||c||^2 - c^T y - nu
ikincil = -0.5 * c @ c - c @ y - nu
print(f"k = {k}  tau = nu = {tau:.4f}  x = {x}  toplam = {x.sum():.4f}")
print(f"lambda = {lam}  lambda_i x_i = {lam * x}")
print(f"durağanlık x - y - lambda + nu = {x - y - lam + nu}")
print(f"birincil f(x) = {birincil:.4f}  ikincil g(lambda, nu) = {ikincil:.4f}  açık = {birincil - ikincil:.2e}")

y2, rho = np.array([3.0, 4.0]), 2.0
x2 = l2_top_izdusum(y2, rho)
lam2 = (np.linalg.norm(y2) / rho - 1) / 2  # kısıt ||x||^2 - rho^2 <= 0 için çarpan
g2 = np.linalg.norm(y2) ** 2 * lam2 / (1 + 2 * lam2) - lam2 * rho**2
print(f"\nL2 topu: y = {y2}, rho = {rho}: x = {x2}  ||x|| = {np.linalg.norm(x2):.4f}  lambda = {lam2:.4f}")
print(f"birincil = {0.5 * np.sum((x2 - y2) ** 2):.4f}  ikincil g(lambda) = {g2:.4f}")

g = np.array([3.0, -4.0])
rho_s = 0.1
print(f"\ndual norm: g = {g}, rho = {rho_s}")
yon = rng.normal(size=(200_000, 2))
for ad, norm_p, dual_p, eps_kapali in [
    ("L2", 2, 2, rho_s * g / np.linalg.norm(g)),
    ("Linf", np.inf, 1, rho_s * np.sign(g)),
    ("L1", 1, np.inf, rho_s * np.sign(g) * (np.abs(g) == np.abs(g).max())),
]:
    eps = rho_s * yon / np.linalg.norm(yon, ord=norm_p, axis=1, keepdims=True)  # topun sınırı
    en_iyi = (eps @ g).max()
    kapali = rho_s * np.linalg.norm(g, ord=dual_p)
    print(f"{ad:4s} topu: rho*||g||_* = {kapali:.4f} | 200000 rastgele sınır noktasında en büyük g^T eps = "
          f"{en_iyi:.4f} | eps* = {eps_kapali} -> g^T eps* = {g @ eps_kapali:.4f}")

A = np.array([[3.0, 1.0], [1.0, 3.0]])
oz = np.linalg.eigvalsh(A)
print(f"\nf = 1/2 x^T A x, A = [[3,1],[1,3]]: özdeğerler {oz}  mu = {oz[0]:.1f}  L = {oz[-1]:.1f}  "
      f"kappa = {oz[-1] / oz[0]:.1f}")
X1, X2 = rng.normal(size=(100_000, 2)), rng.normal(size=(100_000, 2))
oran_grad = np.linalg.norm((X1 - X2) @ A, axis=1) / np.linalg.norm(X1 - X2, axis=1)
d = X2 - X1
fark = 0.5 * np.einsum("ij,jk,ik->i", X2, A, X2) - 0.5 * np.einsum("ij,jk,ik->i", X1, A, X1) \
    - np.einsum("ij,jk,ik->i", X1, A, d)   # f(y) - f(x) - grad f(x)^T (y-x)
oran_egri = fark / (0.5 * np.sum(d**2, axis=1))
print(f"||grad f(x) - grad f(y)|| / ||x-y||: en büyük {oran_grad.max():.6f} (<= L)")
print(f"[f(y) - f(x) - grad^T(y-x)] / (||y-x||^2/2): en küçük {oran_egri.min():.6f} (>= mu), "
      f"en büyük {oran_egri.max():.6f} (<= L)")

# ---------------------------------------------------------------- 2
print("\n=== 2. Konvekslik denetimi ===")
N, D = 200, 3
Xv = np.column_stack([np.ones(N), rng.normal(size=(N, D - 1))])
yv = (rng.random(N) < special.expit(Xv @ np.array([0.5, 2.0, -1.0]))).astype(float)


def lojistik_kayip(w):
    z = Xv @ w
    return np.mean(np.logaddexp(0.0, z) - yv * z)   # ln(1 + e^z) - y z, taşmasız


def lojistik_hessian(w):
    p = special.expit(Xv @ w)
    return (Xv * (p * (1 - p))[:, None]).T @ Xv / N  # (1/N) X^T S X


en_kucuk_oz = min(np.linalg.eigvalsh(lojistik_hessian(w)).min() for w in rng.normal(scale=3, size=(1000, D)))
print(f"lojistik: 1000 rastgele w'de Hessian'ın en küçük özdeğeri = {en_kucuk_oz:.3e} (>= 0)")
W1, W2 = rng.normal(scale=3, size=(10_000, D)), rng.normal(scale=3, size=(10_000, D))
th = rng.random(10_000)
ihlal = sum(lojistik_kayip(t * a + (1 - t) * b) > t * lojistik_kayip(a) + (1 - t) * lojistik_kayip(b) + 1e-12
            for a, b, t in zip(W1, W2, th))
print(f"lojistik: 10000 rastgele kirişte f(tx+(1-t)y) > t f(x) + (1-t) f(y) sayısı = {ihlal}")

xa, ya = np.array([1.0, -1.0]), np.array([1.0, 1.0])


def ag_kayip(p, x=xa, hedef=ya):
    """2 gizli birimli ReLU ağı: yhat = v1 relu(w1 x) + v2 relu(w2 x); ortalama kare hata."""
    w1, w2, v1, v2 = p
    yhat = v1 * np.maximum(w1 * x, 0) + v2 * np.maximum(w2 * x, 0)
    return np.mean((yhat - hedef) ** 2)


teta = np.array([1.0, -1.0, 1.0, 1.0])     # (w1, w2, v1, v2)
teta_p = np.array([-1.0, 1.0, 1.0, 1.0])   # gizli birimler yer değiştirdi
orta = 0.5 * (teta + teta_p)
print(f"ReLU ağı: f(teta) = {ag_kayip(teta):.4f}  f(teta') = {ag_kayip(teta_p):.4f}  "
      f"f(orta nokta {orta}) = {ag_kayip(orta):.4f}")
P1, P2 = rng.normal(size=(10_000, 4)), rng.normal(size=(10_000, 4))
ihlal_ag = sum(ag_kayip(t * a + (1 - t) * b) > t * ag_kayip(a) + (1 - t) * ag_kayip(b) + 1e-12
               for a, b, t in zip(P1, P2, th))
print(f"ReLU ağı: 10000 rastgele kirişte ihlal sayısı = {ihlal_ag}")

# ---------------------------------------------------------------- 3
print("\n=== 3. Simpleks izdüşümü: kapalı biçim denetimi ===")
Dp, T = 10, 200
fark_ikiye, fark_slsqp, kkt_en_kotu, vi_en_kotu = 0.0, 0.0, 0.0, -np.inf
for _ in range(T):
    y = rng.normal(scale=2.0, size=Dp)
    x, tau, k = simpleks_izdusum(y)
    xb, _ = simpleks_ikiye_bolme(y)
    xs = slsqp(lambda z: 0.5 * np.sum((z - y) ** 2), lambda z: z - y, np.full(Dp, 1 / Dp),
               [{"type": "eq", "fun": lambda z: z.sum() - 1, "jac": lambda z: np.ones(Dp)}],
               sinir=[(0, None)] * Dp)
    fark_ikiye = max(fark_ikiye, np.abs(x - xb).max())
    fark_slsqp = max(fark_slsqp, np.abs(x - xs).max())
    lam = np.maximum(tau - y, 0.0)
    artik = [abs(x.sum() - 1), max(0.0, -x.min()), max(0.0, -lam.min()), np.abs(lam * x).max(),
             np.abs(x - y - lam + tau).max()]
    kkt_en_kotu = max(kkt_en_kotu, max(artik))
    Z = rng.dirichlet(np.ones(Dp), size=500)            # simpleksten rastgele z
    vi_en_kotu = max(vi_en_kotu, ((Z - x) @ (y - x)).max())  # (y - x)^T (z - x) <= 0 olmalı
print(f"{T} rastgele y (D={Dp}):")
print(f"  max |kapalı - ikiye bölme| = {fark_ikiye:.2e}  (< 1e-10 ? {fark_ikiye < 1e-10})")
print(f"  max |kapalı - SLSQP|       = {fark_slsqp:.2e}  (< 1e-6 ? {fark_slsqp < 1e-6})")
print(f"  en kötü KKT artığı         = {kkt_en_kotu:.2e}  (< 1e-12 ? {kkt_en_kotu < 1e-12})")
print(f"  max (y - x)^T (z - x)      = {vi_en_kotu:.2e}  (<= 1e-12 ? {vi_en_kotu <= 1e-12})")

# ---------------------------------------------------------------- 4
print("\n=== 4. İzdüşümlü gradyan inişi ve dualite açığı ===")
Dq = 20
M = rng.normal(size=(15, Dq))       # 15 x 20: M^T M tekil
Q = M.T @ M / 30 + 0.01 * np.eye(Dq)       # Q pozitif tanımlı: g(lambda, nu) kapalı biçimli
cq = 0.1 * rng.normal(size=Dq)
oz_q = np.linalg.eigvalsh(Q)
L_q, mu_q = oz_q[-1], oz_q[0]
eta = 1.0 / L_q
print(f"D = {Dq}: mu = {mu_q:.4f}  L = {L_q:.4f}  kappa = {L_q / mu_q:.1f}  eta = 1/L = {eta:.4f}")


def f_q(x):
    return 0.5 * x @ Q @ x + cq @ x


x_ref = slsqp(f_q, lambda z: Q @ z + cq, np.full(Dq, 1 / Dq),
              [{"type": "eq", "fun": lambda z: z.sum() - 1, "jac": lambda z: np.ones(Dq)}],
              sinir=[(0, None)] * Dq)
x = np.full(Dq, 1 / Dq)                    # simpleksin ortası
kayit, adimlar = [], 300
for t in range(adimlar + 1):
    r = Q @ x + cq                         # gradyan
    birincil = f_q(x)
    ikincil = -0.5 * x @ Q @ x + r.min()   # nu = -min r, lambda = r - min r
    kayit.append((birincil, ikincil, x @ r - r.min()))
    if t < adimlar:
        x, _, _ = simpleks_izdusum(x - eta * r)
kayit = np.array(kayit)
f_yildiz = kayit[:, 0].min()
acik = kayit[:, 2]
print("adım |   f(x_t)    |  g(l_t,n_t) | açık = x^T r - min r | f(x_t) - f*")
for t in [0, 10, 25, 50, 100, 200, 300]:
    print(f"{t:4d} | {kayit[t, 0]:+.8f} | {kayit[t, 1]:+.8f} | {acik[t]:.3e}            | {kayit[t, 0] - f_yildiz:.3e}")
print(f"açık ile f - g farkı (en büyük) = {np.abs(acik - (kayit[:, 0] - kayit[:, 1])).max():.2e}")
zayif_ihlal = np.sum(kayit[:, 1] > f_yildiz + 1e-12)
print(f"zayıf dualite: g > f* olan adım sayısı = {zayif_ihlal}")
print(f"son açık = {acik[-1]:.2e}  (< 1e-8 ? {acik[-1] < 1e-8})")
print(f"||x_PGD - x_SLSQP||_inf = {np.abs(x - x_ref).max():.2e}  (< 1e-6 ? {np.abs(x - x_ref).max() < 1e-6})")
print(f"f(x_PGD) - f(x_SLSQP) = {f_q(x) - f_q(x_ref):.2e}")
destek = np.flatnonzero(x > 0)
r = Q @ x + cq
print(f"sıfır olmayan bileşen sayısı = {len(destek)} / {Dq}; destekte r = {r[destek]}")
print(f"destek dışında en küçük lambda_i = r_i + nu = {(r[x == 0] - r.min()).min():.4f} (> 0)")

# ---------------------------------------------------------------- 5
print("\n=== 5. L2 topuna izdüşüm = norm kırpma ===")
fark_top = 0.0
for _ in range(100):
    y = rng.normal(scale=2.0, size=5)
    xk = l2_top_izdusum(y, 1.5)
    xs = slsqp(lambda z: 0.5 * np.sum((z - y) ** 2), lambda z: z - y, np.zeros(5),
               [{"type": "ineq", "fun": lambda z: 1.5**2 - z @ z, "jac": lambda z: -2 * z}])
    fark_top = max(fark_top, np.abs(xk - xs).max())
print(f"100 rastgele y (D=5, rho=1.5): max |kırpma - SLSQP| = {fark_top:.2e}  (< 1e-6 ? {fark_top < 1e-6})")

# ---------------------------------------------------------------- şekil
fig, axs = plt.subplots(1, 2, figsize=(11, 4))
tt = np.linspace(-1.0, 1.2, 400)
y = np.array([1.0, 0.5, -0.5])
axs[0].plot(tt, np.maximum(y[None, :] - tt[:, None], 0).sum(axis=1), color="C0", lw=2)
axs[0].axhline(1, color="0.5", ls="--", lw=1)
axs[0].plot([0.25], [1], "o", color="C1")
axs[0].annotate("τ = 0.25", (0.25, 1), xytext=(0.45, 1.6), arrowprops={"arrowstyle": "->"})
for yi in y:
    axs[0].axvline(yi, color="0.85", lw=1)
axs[0].set_xlabel("τ")
axs[0].set_ylabel("φ(τ) = Σ max(y_i − τ, 0)")
axs[0].set_title("(a) y = (1; 0.5; −0.5): φ(τ) = 1 kökü")
it = np.arange(len(kayit))
axs[1].semilogy(it, kayit[:, 0] - f_yildiz + 1e-17, color="C0", label="f(x_t) − f*")
axs[1].semilogy(it, acik, color="C1", label="dualite açığı f(x_t) − g(λ_t, ν_t)")
axs[1].axhline(1e-8, color="0.5", ls="--", lw=1, label="eşik 1e-8")
axs[1].set_xlabel("adım t")
axs[1].set_title(f"(b) izdüşümlü GD, D = {Dq}, η = 1/L")
axs[1].legend()
fig.tight_layout()
fig.savefig(CIKTI / "0009_izdusumlu_gd.png", dpi=120)
plt.close(fig)
print("\nPNG: 0009_izdusumlu_gd.png")
