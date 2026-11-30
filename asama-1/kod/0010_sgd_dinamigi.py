"""Ders 0010 — Gradyan inişi ve SGD dinamiği.

Bölümler:
  1. Elle örnek: GD üç adım, gürültü varyansı özyinelemesi, Robbins-Monro, MHB tek boyut
  2. Gradyan inişi hızları: güçlü konveks (1 - mu/L)^t, konveks O(1/t), konveks olmayan ve PL
  3. Sabit adımlı SGD: gürültü topu yarıçapı eta ve B ile; ayrık ve sürekli Lyapunov
  4. Doğrusal ölçekleme: eta/B sabitken büyük eta'da kural bozulur
  5. Sabit ve azalan (Robbins-Monro) adım: kuramsal sınırlar ve O(1/t) eğimi
  6. Gerçek mini-batch SGD (doğrusal regresyon): durağan kovaryans ve Ornstein-Uhlenbeck çözümü
  7. Mandt-Hoffman-Blei: en iyi eta ve ön koşullayıcı ile posterior eşleşmesi
  8. SVRG: sabit adımda gürültü topu kalkar
Yalnız CPU, yaklaşık 45 saniye. Tohum sabit.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np
from scipy import linalg

CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
rng = np.random.default_rng(0)             # tohum sabit
np.set_printoptions(precision=6, suppress=True)


def lyap_ayrik(A, C, eta, B):
    """Ayrık durağan kovaryans: Sigma = (I - eta A) Sigma (I - eta A)^T + eta^2 C / B."""
    M = np.eye(len(A)) - eta * A
    return linalg.solve_discrete_lyapunov(M, eta**2 * C / B)


def lyap_surekli(A, C, eta, B):
    """Sürekli (OU, MHB (13)) çözüm: A Sigma + Sigma A^T = (eta / B) C."""
    return linalg.solve_continuous_lyapunov(A, eta / B * C)


def kl_gauss(S1, S2):
    """KL(N(0,S1) || N(0,S2)) (Ders 0006)."""
    D = len(S1)
    _, l1 = np.linalg.slogdet(S1)
    _, l2 = np.linalg.slogdet(S2)
    return 0.5 * (np.trace(np.linalg.solve(S2, S1)) - D + l2 - l1)


# ---------------------------------------------------------------- 1
print("=== 1. Elle örnek ===")
# A) f(x) = 1/2 (4 x1^2 + x2^2), L = 4, mu = 1, eta = 1/L
Aq = np.diag([4.0, 1.0])
f = lambda x: 0.5 * x @ Aq @ x
x = np.array([1.0, 1.0])
f0 = f(x)
L, mu, eta = 4.0, 1.0, 0.25
for t in range(3):
    g = Aq @ x
    alt = f(x) - g @ g / (2 * L)               # iniş önsavının söz verdiği üst sınır
    x = x - eta * g
    print(f"t={t+1}: x={x}, f={f(x):.6f} | önsav sınırı {alt:.6f} | "
          f"(1-mu/L)^t f0={(1 - mu / L)**(t + 1) * f0:.6f} | "
          f"||x0-x*||^2/(2 eta t)={2 / (2 * eta * (t + 1)):.6f}")
# B) tek boyut gürültü topu: a = 2, sigma^2 = 1, B = 1, eta = 0.1
a, s2, Bb, eta = 2.0, 1.0, 1, 0.1
V = 0.0
for t in range(4):
    V = (1 - eta * a)**2 * V + eta**2 * s2 / Bb
    print(f"Var_{t+1} = {V:.6f}")
print(f"tam: eta s^2/(B a (2 - eta a)) = {eta * s2 / (Bb * a * (2 - eta * a)):.6f}; "
      f"yaklaşık eta s^2/(2 a B) = {eta * s2 / (2 * a * Bb):.6f}")
print(f"fazla kayıp 1/2 a Var = {0.5 * a * eta * s2 / (Bb * a * (2 - eta * a)):.6f}; "
      f"genel sınır L eta s^2/(2 mu B) = {a * eta * s2 / (2 * a * Bb):.6f}")
for e, b in [(0.025, 1), (0.1, 4), (0.4, 16)]:
    print(f"  eta={e}, B={b} (eta/B={e / b}): Var tam = {e * s2 / (b * a * (2 - e * a)):.6f}")
# C) Robbins-Monro: eta_t = beta/(gamma+t), beta = 1, gamma = 2, x0 = 1
beta, gam = 1.0, 2.0
m = 1.0                                     # E[x_t^2]
nu = max(a * beta**2 * s2 / (2 * (beta * a - 1)), gam * 0.5 * a * m)
for t in range(3):
    et = beta / (gam + t)
    m = (1 - et * a)**2 * m + et**2 * s2
    print(f"t={t+1}: eta_{t}={et:.6f}, E[f]={0.5 * a * m:.6f}, nu/(gamma+t)={nu / (gam + t + 1):.6f}")
# D) MHB tek boyut: a = 2, sigma^2 = 2 (örnek başına), N = 1000, B = 10
a1, c1, N1, B1 = 2.0, 2.0, 1000, 10
es = 2 * B1 * 1 / (N1 * c1)
print(f"MHB eta* = 2 B D/(N tr C) = {es:.6f}; OU varyansı {(es / B1) * c1 / (2 * a1):.6f}, "
      f"posterior varyansı 1/(N a) = {1 / (N1 * a1):.6f}")

# ---------------------------------------------------------------- 2
print("\n=== 2. Gradyan inişi hızları ===")
d = 20
Q, _ = np.linalg.qr(rng.normal(size=(d, d)))
sonuc_kappa = {}
for kappa in [10, 50, 100]:
    lam = np.linspace(1.0, float(kappa), d)          # mu = 1, L = kappa
    A = Q @ np.diag(lam) @ Q.T
    x = rng.normal(size=d)
    fs = [0.5 * x @ A @ x]
    for t in range(4000):
        x = x - (1 / kappa) * (A @ x)
        fs.append(0.5 * x @ A @ x)
    fs = np.array(fs)
    sinir = (1 - 1 / kappa)**np.arange(len(fs)) * fs[0]
    adim = int(np.argmax(fs / fs[0] < 1e-6))
    sonuc_kappa[kappa] = (fs, sinir)
    print(f"kappa={kappa:3d}: max f_t/sınır = {np.max(fs / sinir):.4f} (<= 1 ? {np.all(fs <= sinir * (1 + 1e-12))}) | "
          f"f_t/f_0 < 1e-6 için adım: ölçülen {adim}, sınır kappa ln(1e6) = {kappa * np.log(1e6):.0f}")
# konveks ama güçlü konveks değil: özdeğerler 0 dahil
d2, Lc = 100, 50.0
lam = Lc * np.linspace(0, 1, d2)**2
c = np.ones(d2)                                   # özvektör tabanında x0
mesafe2 = np.sum(c[lam > 0]**2)                   # ||x0 - x*||^2, x*: en yakın minimum
t = np.arange(1, 2001)
ft = np.array([0.5 * np.sum(lam * (1 - lam / Lc)**(2 * k) * c**2) for k in t])
gg = mesafe2 / (2 * (1 / Lc) * t)
print(f"konveks (mu=0): max f_t / (||x0-x*||^2/(2 eta t)) = {np.max(ft / gg):.4f}; "
      f"t f_t: t=100 {100 * ft[99]:.3f}, t=1000 {1000 * ft[999]:.3f}, t=2000 {2000 * ft[1999]:.3f}")
# konveks olmayan: f = x^2 + 3 sin^2 x (KNS), f'' = 2 + 6 cos 2x, L = 8
fn = lambda x: x**2 + 3 * np.sin(x)**2
dfn = lambda x: 2 * x + 3 * np.sin(2 * x)
izgara = np.linspace(-10, 10, 200001)
izgara = izgara[np.abs(izgara) > 1e-3]
mu_pl = np.min(dfn(izgara)**2 / (2 * fn(izgara)))
print(f"f''(pi/2) = {2 + 6 * np.cos(np.pi):.1f} < 0: konveks değil. Sayısal PL sabiti mu = {mu_pl:.5f}")
Ln, xs = 8.0, [3.0]
for _ in range(200):
    xs.append(xs[-1] - dfn(xs[-1]) / Ln)
xs = np.array(xs)
g2 = dfn(xs)**2
Tdiz = np.arange(1, 201)
min_g2 = np.minimum.accumulate(g2[:-1])
print(f"min_t<T f'^2 <= 2L f0/T her T için? {np.all(min_g2 <= 2 * Ln * fn(xs[0]) / Tdiz)} "
      f"(T=10: {min_g2[9]:.3e} <= {2 * Ln * fn(xs[0]) / 10:.3f})")
pl_sinir = (1 - mu_pl / Ln)**np.arange(201) * fn(xs[0])
print(f"PL ile f_t <= (1 - mu/L)^t f0 her t için? {np.all(fn(xs) <= pl_sinir)}")
for k in [1, 3, 5, 7, 9]:
    print(f"  t={k}: x={xs[k]:.6f}, f={fn(xs[k]):.3e}, PL sınırı {pl_sinir[k]:.3f}")

fig, axs = plt.subplots(1, 3, figsize=(13, 3.8))
for kappa, ren in zip([10, 50, 100], ["C0", "C1", "C2"]):
    fs, sinir = sonuc_kappa[kappa]
    axs[0].semilogy(fs[:1500] / fs[0], color=ren, label=f"κ={kappa} ölçülen")
    axs[0].semilogy(sinir[:1500] / fs[0], color=ren, ls="--", lw=1)
axs[0].set_ylim(1e-12, 2); axs[0].set_xlabel("adım t"); axs[0].set_ylabel("f_t / f_0")
axs[0].set_title("güçlü konveks: kesikli (1-1/κ)^t"); axs[0].legend(fontsize=8)
axs[1].loglog(t, ft, label="ölçülen f_t")
axs[1].loglog(t, gg, "--", label="||x0-x*||²/(2ηt)")
axs[1].set_xlabel("adım t"); axs[1].set_title("konveks, μ=0: O(1/t)"); axs[1].legend(fontsize=8)
k16 = np.arange(16)
axs[2].semilogy(k16, fn(xs[:16]), "o-", ms=3, label="f(x_t)")
axs[2].semilogy(k16, pl_sinir[:16], "--", label="(1-μ/L)^t f_0, PL")
axs[2].semilogy(k16[1:], 2 * Ln * fn(xs[0]) / Tdiz[:15], ":", label="2L f_0/T")
axs[2].semilogy(k16[1:], min_g2[:15], "s-", ms=3, label="min_{t<T} f'(x_t)²")
axs[2].set_ylim(1e-20, 1e3)
axs[2].set_xlabel("adım t"); axs[2].set_title("x²+3sin²x: konveks değil, PL"); axs[2].legend(fontsize=8)
fig.tight_layout()
fig.savefig(CIKTI / "0010_gd_hizlari.png", dpi=120)
plt.close(fig)

# ---------------------------------------------------------------- 3
print("\n=== 3. Sabit adımlı SGD: gürültü topu ===")
A = np.array([[1.6, 0.6], [0.6, 0.9]])
C = np.array([[1.0, -0.3], [-0.3, 0.5]])
lamA = np.linalg.eigvalsh(A)
mu2, L2 = lamA[0], lamA[-1]
Ch = np.linalg.cholesky(C)
print(f"A özdeğerleri {lamA}, mu={mu2:.4f}, L={L2:.4f}, 2/L={2 / L2:.4f}; tr C = {np.trace(C)}")


def sgd_durgun(eta, B, R=4000, T=3000):
    """x <- x - eta (A x + xi), xi ~ N(0, C/B). R zincir; ısınmadan sonra E||x||^2 ve E f."""
    isinma = int(10 / (eta * mu2)) + 200
    x = np.zeros((R, 2))
    t2, fk = 0.0, 0.0
    for t in range(isinma + T):
        xi = rng.standard_normal((R, 2)) @ Ch.T / np.sqrt(B)
        x = x - eta * (x @ A.T + xi)
        if t >= isinma:
            t2 += np.mean(np.sum(x**2, axis=1))
            fk += np.mean(0.5 * np.sum((x @ A) * x, axis=1))
    return t2 / T, fk / T


etalar, Blar = [0.01, 0.02, 0.05, 0.1, 0.2], [1, 4, 16]
olc = {}
en_buyuk = 0.0
print(" eta   B |  E||x||^2 ölçülen  ayrık tr(Sigma)  sürekli tr(Sigma) | göreli fark (ayrık) | E f ölçülen  sınır L eta s^2/(2 mu)")
for B in Blar:
    for e in etalar:
        r2, fk = sgd_durgun(e, B)
        td = np.trace(lyap_ayrik(A, C, e, B))
        ts = np.trace(lyap_surekli(A, C, e, B))
        fark = abs(r2 / td - 1)
        en_buyuk = max(en_buyuk, fark)
        olc[(e, B)] = r2
        sinir = L2 * e * np.trace(C) / B / (2 * mu2)
        print(f"{e:5.2f} {B:3d} | {r2:16.6f} {td:16.6f} {ts:16.6f} | {fark:19.4f} | {fk:11.6f} {sinir:12.6f}")
print(f"en büyük göreli fark (ölçülen - ayrık) = {en_buyuk:.4f} < 0.03 ? {en_buyuk < 0.03}")

fig, ax = plt.subplots(figsize=(6.4, 4))
ei = np.geomspace(0.005, 0.5, 100)
for B, ren in zip(Blar, ["C0", "C1", "C2"]):
    ax.loglog(ei, [np.sqrt(np.trace(lyap_ayrik(A, C, e, B))) for e in ei], color=ren, label=f"B={B} ayrık kuram")
    ax.loglog(ei, [np.sqrt(np.trace(lyap_surekli(A, C, e, B))) for e in ei], color=ren, ls=":", lw=1)
    ax.loglog(etalar, [np.sqrt(olc[(e, B)]) for e in etalar], "o", color=ren)
ax.set_xlabel("öğrenme oranı η"); ax.set_ylabel("yarıçap √E||x−x*||²")
ax.set_title("gürültü topu: noktalar ölçülen, noktalı çizgi OU (sürekli)")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(CIKTI / "0010_gurultu_topu.png", dpi=120)
plt.close(fig)

# ---------------------------------------------------------------- 4
print("\n=== 4. Doğrusal ölçekleme: eta/B = 0.0125 sabit ===")
for e, B in [(0.0125, 1), (0.05, 4), (0.2, 16), (0.4, 32), (0.8, 64)]:
    r2, _ = sgd_durgun(e, B, R=4000, T=2000)
    td = np.trace(lyap_ayrik(A, C, e, B))
    ts = np.trace(lyap_surekli(A, C, e, B))
    print(f"eta={e:6.4f} B={B:2d} eta*L={e * L2:5.3f} | ölçülen {r2:.6f} ayrık {td:.6f} sürekli {ts:.6f} | ayrık/sürekli {td / ts:.3f}")

# ---------------------------------------------------------------- 5
print("\n=== 5. Sabit ve azalan adım ===")
s2top = np.trace(C)                                # E||xi||^2, B = 1
R, T = 4000, 5000
x0 = np.array([3.0, -2.0])
d0 = 0.5 * x0 @ A @ x0
beta = 2 / mu2                                     # beta mu = 2 > 1
gam = beta * L2                                    # eta_0 = beta/gamma = 1/L
nu = max(L2 * beta**2 * s2top / (2 * (beta * mu2 - 1)), gam * d0)
eta_s = 0.1
egri = {}
for ad in ["sabit", "azalan"]:
    x = np.tile(x0, (R, 1))
    fk = [d0]
    for t in range(T):
        e = eta_s if ad == "sabit" else beta / (gam + t)
        xi = rng.standard_normal((R, 2)) @ Ch.T
        x = x - e * (x @ A.T + xi)
        fk.append(np.mean(0.5 * np.sum((x @ A) * x, axis=1)))
    egri[ad] = np.array(fk)
tt = np.arange(T + 1)
top = L2 * eta_s * s2top / (2 * mu2)                # gürültü topu sınırı
sinir_s = top + (1 - eta_s * mu2)**tt * (d0 - top)      # BCN (4.14) biçimi
sinir_a = nu / (gam + tt)
print(f"mu={mu2:.4f}, L={L2:.4f}, beta={beta:.4f}, gamma={gam:.4f}, nu={nu:.4f}, f(x0)={d0:.4f}")
print(f"sabit eta={eta_s}: max E f / sınır = {np.max(egri['sabit'] / sinir_s):.4f}; "
      f"son 1000 adım ortalaması {egri['sabit'][-1000:].mean():.5f}, top sınırı {L2 * eta_s * s2top / (2 * mu2):.5f}, "
      f"ayrık kuram {0.5 * np.trace(A @ lyap_ayrik(A, C, eta_s, 1)):.5f}")
print(f"azalan: max E f / (nu/(gamma+t)) = {np.max(egri['azalan'] / sinir_a):.4f} (<= 1.05 ? {np.max(egri['azalan'] / sinir_a) <= 1.05})")
sec = (tt >= 1000)
egim = np.polyfit(np.log(gam + tt[sec]), np.log(egri["azalan"][sec]), 1)[0]
print(f"azalan: log E f - log(gamma+t) eğimi (t=1000..5000) = {egim:.3f} (kuram -1)")
print(f"t=5000: sabit {egri['sabit'][-1]:.5f}, azalan {egri['azalan'][-1]:.5f}")
fig, ax = plt.subplots(figsize=(6.4, 4))
ax.loglog(tt[1:], egri["sabit"][1:], label=f"sabit η={eta_s} (ölçülen)")
ax.loglog(tt[1:], sinir_s[1:], "--", color="C0", lw=1, label="sabit: BCN Teorem 4.6 sınırı")
ax.loglog(tt[1:], egri["azalan"][1:], label="azalan η_t=β/(γ+t) (ölçülen)")
ax.loglog(tt[1:], sinir_a[1:], "--", color="C1", lw=1, label="azalan: ν/(γ+t)")
ax.set_xlabel("adım t"); ax.set_ylabel("E[f(x_t) − f*]"); ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(CIKTI / "0010_sabit_azalan.png", dpi=120)
plt.close(fig)

# ---------------------------------------------------------------- 6
print("\n=== 6. Gerçek mini-batch SGD: doğrusal regresyon ===")
N, D = 2000, 2
X = rng.normal(size=(N, D)) @ np.array([[1.0, 0.6], [0.0, 0.4]])
y = X @ np.array([1.0, -2.0]) + rng.normal(size=N)
th_hat = np.linalg.lstsq(X, y, rcond=None)[0]
Ar = X.T @ X / N                                   # Hessian, f = (1/N) sum 1/2 (y - a^T th)^2
r = y - X @ th_hat
G = -r[:, None] * X                                # örnek başına gradyan, th_hat'ta
Cr = G.T @ G / N                                   # ortalaması 0: kovaryans
print(f"A = {Ar.ravel()}, özdeğer {np.linalg.eigvalsh(Ar)}; C = {Cr.ravel()}; ortalama gradyan {G.mean(0)}")


def sgd_gercek(H, B, R, T, isinma):
    """th <- th - H g_B, g_B: yerine koyarak B örnekten ortalama gradyan. Iterasyonların kovaryansı."""
    th = np.tile(th_hat, (R, 1))
    toplam = np.zeros((D, D))
    for t in range(isinma + T):
        idx = rng.integers(0, N, size=(R, B))
        Xb, yb = X[idx], y[idx]                    # (R, B, D), (R, B)
        res = yb - np.einsum("rbd,rd->rb", Xb, th)
        g = -np.einsum("rb,rbd->rd", res, Xb) / B
        th = th - g @ H.T
        if t >= isinma:
            u = th - th_hat
            toplam += u.T @ u / R
    return toplam / T


def gfark(S, Sref):
    return np.linalg.norm(S - Sref) / np.linalg.norm(Sref)


def c_etkin(S):
    """Iterasyon dağılımı N(0, S) iken beklenen gürültü kovaryansı (çarpımsal terim dahil)."""
    q = np.einsum("nd,de,ne->n", X, S, X)          # a_i^T S a_i
    return Cr + (X * q[:, None]).T @ X / N - Ar @ S @ Ar


def lyap_tam(eta, B):
    """Sigma = (I - eta A) Sigma (I - eta A)^T + eta^2 C_etkin(Sigma) / B; sabit nokta yinelemesi."""
    S = lyap_ayrik(Ar, Cr, eta, B)
    for _ in range(100):
        S = lyap_ayrik(Ar, c_etkin(S), eta, B)
    return S


for eta, B, T in [(0.05, 1, 10000), (0.01, 1, 20000)]:
    isinma = int(10 / (eta * np.linalg.eigvalsh(Ar)[0]))
    S_olc = sgd_gercek(eta * np.eye(D), B, R=1000, T=T, isinma=isinma)
    S_ay, S_su, S_tam = lyap_ayrik(Ar, Cr, eta, B), lyap_surekli(Ar, Cr, eta, B), lyap_tam(eta, B)
    print(f"eta={eta}, B={B}: ölçülen Sigma {S_olc.ravel()}")
    print(f"  OU (MHB 13), sabit C        {S_su.ravel()}  göreli fark {gfark(S_olc, S_su):.4f}")
    print(f"  ayrık Lyapunov, sabit C     {S_ay.ravel()}  göreli fark {gfark(S_olc, S_ay):.4f}")
    print(f"  ayrık, C_etkin(Sigma)       {S_tam.ravel()}  göreli fark {gfark(S_olc, S_tam):.4f} < 0.03 ? {gfark(S_olc, S_tam) < 0.03}")

# ---------------------------------------------------------------- 7
print("\n=== 7. Mandt-Hoffman-Blei: posterior eşleşmesi ===")
post = np.linalg.inv(N * Ar)                       # (X^T X)^{-1}, sigma_n = 1, düz önsel
B = 10
eta_y = 2 * B * D / (N * np.trace(Cr))             # MHB Teorem 1 (15)
izg = np.geomspace(eta_y / 10, eta_y * 10, 2001)
kl_izg = [kl_gauss(lyap_surekli(Ar, Cr, e, B), post) for e in izg]
print(f"eta* = 2 B D/(N tr C) = {eta_y:.6f}; KL ızgarasının en küçüğü eta = {izg[np.argmin(kl_izg)]:.6f}")
for e in [eta_y / 4, eta_y, 4 * eta_y]:
    print(f"  eta={e:.6f}: KL(OU || posterior) = {kl_gauss(lyap_surekli(Ar, Cr, e, B), post):.4f}")
S_mhb = sgd_gercek(eta_y * np.eye(D), B, R=1000, T=15000, isinma=7000)
print(f"posterior {post.ravel()}")
print(f"SGD eta*  {S_mhb.ravel()}  KL(SGD || posterior) = {kl_gauss(S_mhb, post):.4f}")
H = 2 * B / N * np.linalg.inv(Cr)                  # MHB Teorem 2 (17)
S_on_su = linalg.solve_continuous_lyapunov(H @ Ar, H @ Cr @ H.T / B)
M = np.eye(D) - H @ Ar
S_on_ay = linalg.solve_discrete_lyapunov(M, H @ Cr @ H.T / B)
print(f"ön koşullu OU çözümü {S_on_su.ravel()}  göreli fark (posterior) {gfark(S_on_su, post):.2e}")
S_on = sgd_gercek(H, B, R=1000, T=10000, isinma=2000)
print(f"ön koşullu SGD       {S_on.ravel()}  KL(SGD || posterior) = {kl_gauss(S_on, post):.4f}, "
      f"göreli fark {gfark(S_on, post):.4f}; ayrık kuram farkı {gfark(S_on_ay, post):.4f}")

fig, axs = plt.subplots(1, 2, figsize=(10, 4.2))
aci = np.linspace(0, 2 * np.pi, 200)
cember = np.stack([np.cos(aci), np.sin(aci)])
for ax, S, bas in [(axs[0], S_mhb, f"η*={eta_y:.4f}, B={B}"), (axs[1], S_on, "ön koşullu H*")]:
    for SS, ren, et in [(post, "k", "posterior (NA)⁻¹"), (S, "C1", "SGD ölçülen")]:
        Lc_ = np.linalg.cholesky(SS)
        e2 = 2 * Lc_ @ cember
        ax.plot(e2[0], e2[1], color=ren, label=et)
    ax.set_title(bas); ax.set_aspect("equal"); ax.legend(fontsize=8)
    ax.set_xlabel("θ₁ − θ̂₁"); ax.set_ylabel("θ₂ − θ̂₂")
fig.suptitle("2σ elipsleri: SGD durağan kovaryansı ve posterior")
fig.tight_layout()
fig.savefig(CIKTI / "0010_mhb_posterior.png", dpi=120)
plt.close(fig)

# ---------------------------------------------------------------- 8
print("\n=== 8. SVRG ile SGD (aynı sabit adım) ===")
Lmax = np.max(np.sum(X**2, axis=1))
eta = 0.1 / Lmax
th_sgd = np.zeros(D)
th_svrg = np.zeros(D)
for ep in range(1, 16):
    anlik = th_svrg.copy()
    tam_g = -X.T @ (y - X @ anlik) / N             # nabla f(anlık)
    for i in rng.integers(0, N, size=N):
        a_i = X[i]
        th_sgd = th_sgd + eta * (y[i] - a_i @ th_sgd) * a_i
        g = -(y[i] - a_i @ th_svrg) * a_i + (y[i] - a_i @ anlik) * a_i + tam_g
        th_svrg = th_svrg - eta * g
    if ep in (1, 5, 10, 15):
        print(f"epoch {ep:2d}: ||th - th_hat|| SGD {np.linalg.norm(th_sgd - th_hat):.2e} | SVRG {np.linalg.norm(th_svrg - th_hat):.2e}")
print(f"L_max = {Lmax:.3f}, eta = 0.1/L_max = {eta:.5f}")
print(f"bu eta'da SGD gürültü topu yarıçapı (kuram) sqrt(tr Sigma) = {np.sqrt(np.trace(lyap_tam(eta, 1))):.3f}")

print("\nPNG:", "0010_gd_hizlari.png", "0010_gurultu_topu.png", "0010_sabit_azalan.png", "0010_mhb_posterior.png")
