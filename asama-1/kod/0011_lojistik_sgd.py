"""Ders 0011 — Proje: lojistik regresyonda öğrenme oranı ve batch taraması (lojistik_sgd).

Bölümler:
  1. Elle örnek: 4 noktalı veri; L, gradyan, bir GD adımı, mini-batch gradyanı
  2. Veri: örtüşen iki Gauss küme, standartlaştırma, L = lambda_max(X^T X)/(4N)
  3. Gradyan denetimi (Ders 0001: merkezi fark) ve Hessian sınırı
  4. Referans çözüm theta*: tam batch GD, eta = 1/L
  5. Tarama ızgarası: 5 eta x 4 B x 5 tohum, 50 epoch (çıktı 1)
  6. Öğrenme oranı - son kayıp kararlılık raporu ve GD ıraksama eşiği (çıktı 2)
  7. eta/B sabitken gürültü topu (çıktı 3)
  8. sklearn LogisticRegression ile katsayı farkı (çıktı 4)
  9. Markdown rapor (cikti/0011_rapor.md)
Yalnız CPU, tohum sabit. Grafikler PNG.
"""
import time
import warnings
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np
from scipy import linalg, special
from sklearn.linear_model import LogisticRegression

CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
np.set_printoptions(precision=6, suppress=True)
BASLA = time.perf_counter()


def kayip(theta, X, y):
    """Ortalama lojistik kayıp. theta (..., D) -> (...).
    -[y ln p + (1-y) ln(1-p)] = ln(1 + e^t) - y t, t = x^T theta (taşmayan biçim)."""
    t = theta @ X.T
    return np.mean(np.logaddexp(0.0, t) - y * t, axis=-1)


def gradyan(theta, X, y):
    """g = X^T (p - y) / N (PML1 10.21)."""
    p = special.expit(X @ theta)
    return X.T @ (p - y) / len(y)


def hessian(theta, X):
    """H = X^T S X / N, S = diag(p(1-p)) (PML1 10.23-10.24)."""
    p = special.expit(X @ theta)
    return (X * (p * (1 - p))[:, None]).T @ X / len(X)


def sayisal_gradyan(f, x, h=1e-5):
    """Merkezi fark (Ders 0001): (f(x + h e_i) - f(x - h e_i)) / (2h)."""
    g = np.zeros_like(x)
    for i in range(len(x)):
        e = np.zeros_like(x)
        e[i] = h
        g[i] = (f(x + e) - f(x - e)) / (2 * h)
    return g


def gd_referans(X, y, eta, tol=1e-10, en_cok=200_000):
    """Tam batch GD, theta = 0'dan; ||g|| < tol olunca durur."""
    theta = np.zeros(X.shape[1])
    for k in range(1, en_cok + 1):
        g = gradyan(theta, X, y)
        if np.linalg.norm(g) < tol:
            return theta, k - 1
        theta = theta - eta * g
    return theta, en_cok


def egit(X, y, etalar, B, epoch, tohumlar, kayit_sayisi=80):
    """Mini-batch SGD; bütün eta ve tohumlar aynı anda (vektör biçiminde).

    theta şekli (E, S, D): E öğrenme oranı, S tohum, D parametre.
    Her epoch başında her tohum veriyi karıştırır (yerine koymadan örnekleme).
    B = N ise her adım tam batch GD'dir. Başlangıç theta0 ~ N(0, I), tohuma bağlı;
    aynı tohumda bütün eta değerleri aynı theta0 ve aynı batch sırasını kullanır.
    Kayıt: adım 0, her epoch sonu ve log aralıklı adımlarda tam veri kaybı.
    """
    N, D = X.shape
    eta = np.asarray(etalar, float)[:, None, None]
    E, S = len(etalar), len(tohumlar)
    theta0 = np.stack([np.random.default_rng(100 + s).normal(size=D) for s in tohumlar])
    theta = np.broadcast_to(theta0, (E, S, D)).copy()
    rngs = [np.random.default_rng(1000 + s) for s in tohumlar]
    adim_epoch = N // B
    toplam = epoch * adim_epoch
    kayit = set(np.unique(np.geomspace(1, toplam, kayit_sayisi).astype(int)))
    kayit |= {e * adim_epoch for e in range(1, epoch + 1)}
    adimlar, kayiplar = [0], [kayip(theta, X, y)]
    k = 0
    for _ in range(epoch):
        perm = np.stack([r.permutation(N) for r in rngs])          # (S, N)
        for j in range(adim_epoch):
            idx = perm[:, j * B:(j + 1) * B]                        # (S, B)
            Xb, yb = X[idx], y[idx]                                 # (S, B, D), (S, B)
            t = np.einsum("esd,sbd->esb", theta, Xb)
            r = special.expit(t) - yb                               # p - y
            theta -= eta * np.einsum("esb,sbd->esd", r, Xb) / B     # theta <- theta - eta g
            k += 1
            if k in kayit:
                adimlar.append(k)
                kayiplar.append(kayip(theta, X, y))
    return np.array(adimlar), np.array(kayiplar), theta           # kayiplar (n, E, S)


def gurultu_topu(X, y, theta_y, eta, B, adim, tohumlar, ornekleme, her=10):
    """theta*'dan başlayan sabit adımlı SGD; ısınma sonrası f - f* örnekleri.
    ornekleme = 'iade': her adımda B indis yerine koyarak (i.i.d.);
    'karistir': epoch başında karıştır, sırayla böl (yerine koymadan)."""
    N, D = X.shape
    S = len(tohumlar)
    theta = np.broadcast_to(theta_y, (S, D)).copy()
    rngs = [np.random.default_rng(5000 + s) for s in tohumlar]
    isinma = adim // 5
    ornek = []
    perm, konum = None, N
    for k in range(1, adim + 1):
        if ornekleme == "iade":
            idx = np.stack([r.integers(0, N, size=B) for r in rngs])
        else:
            if konum + B > N:
                perm = np.stack([r.permutation(N) for r in rngs])
                konum = 0
            idx = perm[:, konum:konum + B]
            konum += B
        Xb, yb = X[idx], y[idx]
        r = special.expit(np.einsum("sd,sbd->sb", theta, Xb)) - yb
        theta -= eta * np.einsum("sb,sbd->sd", r, Xb) / B
        if k > isinma and k % her == 0:
            ornek.append(kayip(theta, X, y))
    return np.array(ornek)                                          # (n, S)


# ---------------------------------------------------------------- 1
print("=== 1. Elle örnek: x = (-1, 0, 1, 2), y = (0, 1, 0, 1) ===")
X1 = np.array([[1.0, -1.0], [1.0, 0.0], [1.0, 1.0], [1.0, 2.0]])   # birler sütunu + öznitelik
y1 = np.array([0.0, 1.0, 0.0, 1.0])
N1 = len(y1)
XtX1 = X1.T @ X1
lam1 = np.linalg.eigvalsh(XtX1)
L1 = lam1[-1] / (4 * N1)
print("X^T X =\n", XtX1)
print(f"özdeğerler = {lam1}  (5 -+ sqrt5 = {5 - np.sqrt(5):.6f}, {5 + np.sqrt(5):.6f})")
print(f"L = lambda_max/(4N) = {L1:.6f}   2/L = {2 / L1:.6f}")
th0 = np.zeros(2)
p0 = special.expit(X1 @ th0)
g0 = gradyan(th0, X1, y1)
print(f"theta = 0: p = {p0}, f = {kayip(th0, X1, y1):.6f} (ln 2 = {np.log(2):.6f}), g = {g0}")
th1 = th0 - 1.0 * g0
f1 = kayip(th1, X1, y1)
ust = kayip(th0, X1, y1) - 1.0 * (1 - L1 * 1.0 / 2) * g0 @ g0
print(f"eta = 1: theta_1 = {th1}, f(theta_1) = {f1:.6f}, iniş önsavı üst sınırı = {ust:.6f}")
print("terimler ln(1+e^t) - y t:", np.logaddexp(0, X1 @ th1) - y1 * (X1 @ th1))
G1 = (p0 - y1)[:, None] * X1                                        # örnek gradyanları
print("örnek gradyanları g_n =\n", G1)
ciftler = list(combinations(range(N1), 2))
ort = np.array([G1[list(c)].mean(axis=0) for c in ciftler])
for c, m in zip(ciftler, ort):
    print(f"  batch {c}: g_B = {m}")
print("6 batch'in ortalaması =", ort.mean(axis=0), " tam gradyan =", g0)
C1 = (G1 - g0).T @ (G1 - g0) / N1
var_olc = np.mean(np.sum((ort - g0) ** 2, axis=1))
var_for = np.trace(C1) / 2 * (N1 - 2) / (N1 - 1)
print(f"tr C = {np.trace(C1):.6f}; batch varyansının izi: sayım {var_olc:.6f}, "
      f"formül trC/B (N-B)/(N-1) = {var_for:.6f}")
ths1, k1 = gd_referans(X1, y1, 1 / L1)
H1 = hessian(ths1, X1)
lh1 = np.linalg.eigvalsh(H1)
print(f"theta* = {ths1} ({k1} adım), f* = {kayip(ths1, X1, y1):.6f}, "
      f"lambda(H*) = {lh1}, 2/lambda_max(H*) = {2 / lh1[-1]:.6f}")

# ---------------------------------------------------------------- 2
print("\n=== 2. Veri: örtüşen iki Gauss küme ===")
rng = np.random.default_rng(0)
N, YARI = 1024, 512
SIG = np.array([[1.0, 0.6], [0.6, 1.0]])
M0, M1 = np.array([0.0, 0.0]), np.array([1.5, 1.0])
ham = np.vstack([rng.multivariate_normal(M0, SIG, YARI), rng.multivariate_normal(M1, SIG, YARI)])
y = np.r_[np.zeros(YARI), np.ones(YARI)]
Z = (ham - ham.mean(axis=0)) / ham.std(axis=0)                     # standartlaştır (ddof=0)
X = np.c_[np.ones(N), Z]                                            # sabit terim için birler sütunu
D = X.shape[1]
rho = np.corrcoef(Z.T)[0, 1]
XtX = X.T @ X / N
lam = np.linalg.eigvalsh(X.T @ X)
L = lam[-1] / (4 * N)
print(f"N = {N}, D = {D} (sabit + 2 öznitelik); sınıf başına {YARI}")
print("X^T X / N =\n", XtX)
print(f"rho = {rho:.6f}; lambda_max(X^T X)/N = {lam[-1] / N:.6f}, 1 + |rho| = {1 + abs(rho):.6f}")
print(f"L = {L:.6f}   2/L = {2 / L:.6f}")
H0 = hessian(np.zeros(D), X)
print(f"lambda_max(H(0)) = {np.linalg.eigvalsh(H0)[-1]:.6f} (L ile aynı olmalı)")
nrm2 = np.sum(X ** 2, axis=1)
print(f"tek örnek eğriliği ||x_n||^2/4: en büyük {nrm2.max() / 4:.4f}, ortalama {nrm2.mean() / 4:.4f}")

# ---------------------------------------------------------------- 3
print("\n=== 3. Gradyan denetimi ve Hessian sınırı ===")
rng3 = np.random.default_rng(3)
en_hata = 0.0
for _ in range(5):
    th = rng3.normal(size=D)
    ga = gradyan(th, X, y)
    gs = sayisal_gradyan(lambda v: kayip(v, X, y), th)
    en_hata = max(en_hata, np.linalg.norm(ga - gs) / np.linalg.norm(ga))
print(f"analitik / merkezi fark göreli hata (5 nokta, en büyük) = {en_hata:.2e} "
      f"(eşik 1e-6: {'GECTI' if en_hata < 1e-6 else 'KALDI'})")
oran = max(np.linalg.eigvalsh(hessian(rng3.normal(scale=3, size=D), X))[-1] / L for _ in range(1000))
print(f"1000 rastgele theta'da max lambda_max(H)/L = {oran:.6f} "
      f"(<= 1: {'GECTI' if oran <= 1 + 1e-12 else 'KALDI'})")

# ---------------------------------------------------------------- 4
print("\n=== 4. Referans çözüm theta* (tam batch GD, eta = 1/L) ===")
t0 = time.perf_counter()
theta_y, k_y = gd_referans(X, y, 1 / L, tol=1e-12)
f_y = kayip(theta_y, X, y)
Hy = hessian(theta_y, X)
lh = np.linalg.eigvalsh(Hy)
print(f"theta* = {theta_y}; {k_y} adım, ||g|| < 1e-12; {time.perf_counter() - t0:.2f} s")
print(f"f* = {f_y:.12f}")
print(f"lambda(H*) = {lh}; 2/lambda_max(H*) = {2 / lh[-1]:.6f}; 2/L = {2 / L:.6f}; "
      f"oran = {(2 / lh[-1]) / (2 / L):.4f}")
pY = special.expit(X @ theta_y)
print(f"theta*'da p(1-p): ortalama {np.mean(pY * (1 - pY)):.4f}, en büyük {np.max(pY * (1 - pY)):.4f} (sınır 0.25)")

# ---------------------------------------------------------------- 5
print("\n=== 5. Tarama ızgarası: eta x B x 5 tohum, 50 epoch (çıktı 1) ===")
ETALAR = [0.01, 0.1, 1.0, 0.9 * 2 / L, 1.1 * 2 / L]
ETA_AD = ["0.01", "0.1", "1", "0.9·2/L", "1.1·2/L"]
BLER = [1, 8, 64, N]
TOHUM = list(range(5))
EPOCH = 50
sonuc = {}
t0 = time.perf_counter()
for B in BLER:
    a, kv, th = egit(X, y, ETALAR, B, EPOCH, TOHUM)
    sonuc[B] = (a, kv - f_y, th)
print(f"süre {time.perf_counter() - t0:.1f} s; eta = {np.round(ETALAR, 4)}")
print("son açık f - f* (ortalama ± std, 5 tohum):")
print("  B      " + "".join(f"{e:>22}" for e in ETA_AD))
for B in BLER:
    son = sonuc[B][1][-1]                                            # (E, S)
    print(f"  {B:<6} " + "".join(f"{m:>12.3e} ± {s:<8.1e}" for m, s in zip(son.mean(1), son.std(1))))
print("1e-3 açığına ilk iniş (epoch; 5 tohumun ortalaması üzerinden, '-' = inmedi):")
for B in BLER:
    a, ac, _ = sonuc[B]
    ep = a * B / N
    satir = []
    for i in range(len(ETALAR)):
        m = ac[:, i, :].mean(axis=1)
        j = np.nonzero(m < 1e-3)[0]
        satir.append(f"{ep[j[0]]:>10.3f}" if len(j) else f"{'-':>10}")
    print(f"  B = {B:<5}" + "".join(satir))

fig, eks = plt.subplots(4, 2, figsize=(11, 13), sharey=True)
renk = ["C0", "C1", "C2", "C3", "C4"]
for r, B in enumerate(BLER):
    a, ac, _ = sonuc[B]
    for i, ad in enumerate(ETA_AD):
        lg = np.log10(np.maximum(ac[:, i, :], 1e-17))               # log ölçekte ortalama ± std
        m, s = lg.mean(1), lg.std(1)
        for c, x in enumerate([np.maximum(a, 0.5), a * B / N]):
            eks[r, c].plot(x, 10 ** m, color=renk[i], label=f"η = {ad}")
            eks[r, c].fill_between(x, 10 ** (m - s), 10 ** (m + s), color=renk[i], alpha=0.2)
    for c in range(2):
        eks[r, c].set_xscale("log")
        eks[r, c].set_yscale("log")
        eks[r, c].set_ylim(1e-9, 10)
        eks[r, c].grid(alpha=0.3)
    eks[r, 0].set_ylabel(f"B = {B}\nf(θ) − f*")
eks[0, 0].set_title("adım ekseni")
eks[0, 1].set_title("epoch ekseni")
eks[3, 0].set_xlabel("adım (0. adım 0,5'te çizildi)")
eks[3, 1].set_xlabel("epoch")
eks[0, 1].legend(fontsize=8, loc="lower left")
fig.suptitle("Yakınsama eğrileri: 5 tohum, log10(f − f*) ortalaması ± standart sapma")
fig.tight_layout()
fig.savefig(CIKTI / "0011_yakinsama.png", dpi=110)
plt.close(fig)

# ---------------------------------------------------------------- 6
print("\n=== 6. Öğrenme oranı - son kayıp kararlılık raporu (çıktı 2) ===")
INCE = np.geomspace(0.01, 64, 27)
kararlilik = {}
t0 = time.perf_counter()
for B in BLER:
    _, kv, th = egit(X, y, INCE, B, EPOCH, TOHUM, kayit_sayisi=2)
    son_epoch = kv[-1] - f_y                                         # (E, S)
    kararlilik[B] = (son_epoch, np.abs(th).max(axis=(1, 2)))
print(f"süre {time.perf_counter() - t0:.1f} s; 27 eta, 0.01..64, 50 epoch")
print("son açık f - f* (5 tohum ortalaması):")
print("  eta        " + "".join(f"{'B=' + str(B):>12}" for B in BLER))
for i, e in enumerate(INCE):
    print(f"  {e:<10.4f} " + "".join(f"{kararlilik[B][0][i].mean():>12.2e}" for B in BLER))
for B in BLER:
    son, thmax = kararlilik[B]
    iyi = son.mean(1)
    j = int(np.argmin(iyi))
    print(f"  B = {B:<5}: en iyi eta = {INCE[j]:.4f} (açık {iyi[j]:.2e}); "
          f"en büyük |theta| = {thmax.max():.2f}")

print("\nGD ıraksama eşiği: ince ızgara, 10 000 adım, 5 başlangıç; yakınsadı = f - f* < 1e-8")
ETA_ESIK = np.linspace(0.8 * 2 / L, 1.4 * 2 / lh[-1], 140)
th0s = np.stack([np.random.default_rng(100 + s).normal(size=D) for s in TOHUM])
th = np.broadcast_to(th0s, (len(ETA_ESIK), len(TOHUM), D)).copy()
eta_k = ETA_ESIK[:, None, None]
t0 = time.perf_counter()
for _ in range(10_000):
    r = special.expit(th @ X.T) - y
    th -= eta_k * (r @ X) / N
acik = kayip(th, X, y) - f_y
yak = (acik < 1e-8).all(axis=1)
print(f"süre {time.perf_counter() - t0:.1f} s; izgara {ETA_ESIK[0]:.4f}..{ETA_ESIK[-1]:.4f}, adım "
      f"{ETA_ESIK[1] - ETA_ESIK[0]:.4f}")
ilk_kalan = ETA_ESIK[np.argmin(yak)] if not yak.all() else np.nan
son_yak = ETA_ESIK[yak].max()
print(f"bütün tohumlar yakınsadı: en büyük eta = {son_yak:.4f}")
print(f"ilk yakınsamayan eta      = {ilk_kalan:.4f}")
print(f"yakınsamayan eta'dan sonra yakınsayan var mı: "
      f"{'EVET' if yak[np.argmin(yak):].any() else 'HAYIR'}")
print(f"kuram: 2/L = {2 / L:.4f} (yeterli koşul), 2/lambda_max(H*) = {2 / lh[-1]:.4f} (yerel eşik)")
print(f"ölçülen eşik / (2/L) = {ilk_kalan / (2 / L):.4f}; ölçülen eşik / (2/lambda_max(H*)) = "
      f"{ilk_kalan / (2 / lh[-1]):.4f}")
print(f"2/L ile 2/lambda* arasındaki bütün eta'larda yakınsadı: "
      f"{'EVET' if yak[ETA_ESIK < 2 / lh[-1]].all() else 'HAYIR'}")
# eşiğin üstünde ne olur: 2/lambda* * 1.05, tek tohum
eta_ust = 1.05 * 2 / lh[-1]
thu = th0s[0].copy()
izl = []
for k in range(20_000):
    thu -= eta_ust * gradyan(thu, X, y)
    if k >= 20_000 - 4:
        izl.append((kayip(thu, X, y) - f_y, np.linalg.norm(thu - theta_y)))
print(f"eta = 1.05 * 2/lambda* = {eta_ust:.4f}, son 4 adım (f - f*, ||theta - theta*||):")
for a_, b_ in izl:
    print(f"   {a_:.6e}  {b_:.6f}")

fig, eks = plt.subplots(1, 2, figsize=(12, 4.4))
for B, c in zip(BLER, ["C0", "C1", "C2", "C3"]):
    lg = np.log10(np.maximum(kararlilik[B][0], 1e-17))             # log ölçekte ortalama ± std
    m, s = lg.mean(1), lg.std(1)
    eks[0].plot(INCE, 10 ** m, color=c, marker="o", ms=3, label=f"B = {B}")
    eks[0].fill_between(INCE, 10 ** (m - s), 10 ** (m + s), color=c, alpha=0.2)
for ax in eks:
    ax.axvline(2 / L, color="k", ls="--", lw=1)
    ax.axvline(2 / lh[-1], color="k", ls=":", lw=1)
eks[0].set_xscale("log")
eks[0].set_yscale("log")
eks[0].set_xlabel("η")
eks[0].set_ylabel("50 epoch sonra f − f*")
eks[0].set_title("Son açık, log ort. ± std (5 tohum); -- 2/L, ··· 2/λmax(H*)", fontsize=10)
eks[0].legend(fontsize=8)
eks[0].grid(alpha=0.3)
eks[1].plot(ETA_ESIK, np.maximum(acik.mean(1), 1e-17), "k.-", ms=3)
eks[1].set_yscale("log")
eks[1].set_xlabel("η")
eks[1].set_ylabel("10 000 GD adımı sonra f − f*")
eks[1].set_title("Tam batch GD: ıraksama eşiği")
eks[1].grid(alpha=0.3)
fig.tight_layout()
fig.savefig(CIKTI / "0011_kararlilik.png", dpi=110)
plt.close(fig)

# ---------------------------------------------------------------- 7
print("\n=== 7. eta/B sabitken gürültü topu (çıktı 3) ===")
r_y = special.expit(X @ theta_y) - y
Gn = r_y[:, None] * X                                                # theta*'da örnek gradyanları
C = Gn.T @ Gn / N                                                    # ortalama 0: g(theta*) = 0
print(f"tr C = {np.trace(C):.6f}; ||g(theta*)|| = {np.linalg.norm(Gn.mean(0)):.1e}")
AYAR = [(1 / 64, 1, "iade"), (1 / 8, 8, "iade"), (1.0, 64, "iade"),
        (1 / 8, 1, "iade"), (1 / 8, 64, "iade"),
        (1 / 64, 1, "karistir"), (1 / 8, 8, "karistir"), (1.0, 64, "karistir")]
gtab = []
t0 = time.perf_counter()
print(f"{'eta':>8} {'B':>4} {'eta/B':>9} {'örnekleme':>9} | {'ölçülen ort':>11} {'std':>9} | "
      f"{'eta trC/4B':>10} {'Lyap. sür.':>10} {'Lyap. ayrık':>11} {'std kuram':>9} | ölç/ayrık")
for eta, B, orn in AYAR:
    adim = int(round(3000 / eta))
    ornek = gurultu_topu(X, y, theta_y, eta, B, adim, TOHUM, orn) - f_y
    olc_ort, olc_std = ornek.mean(), ornek.std()
    Q = eta / B * C
    Sc = linalg.solve_continuous_lyapunov(Hy, Q)                   # H S + S H = (eta/B) C
    A = np.eye(D) - eta * Hy
    Sd = linalg.solve_discrete_lyapunov(A, eta ** 2 / B * C)        # S = A S A^T + eta^2 C / B
    kisa = eta * np.trace(C) / (4 * B)
    m_c, m_d = 0.5 * np.trace(Hy @ Sc), 0.5 * np.trace(Hy @ Sd)
    s_d = np.sqrt(0.5 * np.trace(Hy @ Sd @ Hy @ Sd))
    gtab.append((eta, B, orn, olc_ort, olc_std, kisa, m_c, m_d, s_d))
    print(f"{eta:>8.4f} {B:>4} {eta / B:>9.5f} {orn:>9} | {olc_ort:>11.3e} {olc_std:>9.2e} | "
          f"{kisa:>10.3e} {m_c:>10.3e} {m_d:>11.3e} {s_d:>9.2e} | {olc_ort / m_d:>6.3f}")
print(f"süre {time.perf_counter() - t0:.1f} s")
uc = [g for g in gtab[:3]]
ort_ler = [g[3] for g in uc]
print(f"eta/B = 1/64, iade: ölçülen ortalamaların en büyük/en küçük oranı = "
      f"{max(ort_ler) / min(ort_ler):.3f} (eşik 1.25: {'GECTI' if max(ort_ler) / min(ort_ler) < 1.25 else 'KALDI'})")
print(f"aynı eta = 1/8: B = 1 -> B = 64 ölçülen ortalama oranı = {gtab[3][3] / gtab[4][3]:.1f} "
      f"(kuram 64)")

fig, ax = plt.subplots(figsize=(7, 4.4))
IM = {1: "o", 8: "^", 64: "s"}                                     # B'ye göre işaret
KAY = {1: 0.9, 8: 1.0, 64: 1.1}                                     # üst üste binmesin
for eta, B, orn, oo, os_, kisa, mc, md, sd in gtab:
    ax.plot(eta / B * KAY[B], oo, IM[B], ms=7, color="C0" if orn == "iade" else "C3",
            mfc="none" if orn == "karistir" else "C0")
xs = np.geomspace(1 / 700, 1 / 6, 50)
ax.plot(xs, xs * np.trace(C) / 4, "k--", lw=1, label="kuram η tr(C)/(4B)")
for B in IM:
    ax.plot([], [], IM[B], color="k", mfc="none", label=f"B = {B}")
ax.plot([], [], "o", color="C0", label="iade (i.i.d.)")
ax.plot([], [], "o", color="C3", mfc="none", label="karıştır (epoch)")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("η / B (işaretler B'ye göre hafif kaydırıldı)")
ax.set_ylabel("durağan f − f* (zaman ortalaması)")
ax.set_title("Gürültü topu: η/B aynıysa kayıp dalgalanması aynı")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(CIKTI / "0011_gurultu.png", dpi=110)
plt.close(fig)

# ---------------------------------------------------------------- 8
print("\n=== 8. sklearn LogisticRegression ile karşılaştırma (çıktı 4) ===")
sk = LogisticRegression(C=np.inf, tol=1e-12, max_iter=100_000).fit(Z, y)
theta_sk = np.r_[sk.intercept_, sk.coef_.ravel()]
with warnings.catch_warnings(record=True) as uy:
    warnings.simplefilter("always")
    sk2 = LogisticRegression(penalty=None, tol=1e-12, max_iter=100_000).fit(Z, y)
theta_sk2 = np.r_[sk2.intercept_, sk2.coef_.ravel()]
print(f"theta* (bizim GD)       = {theta_y}")
print(f"sklearn C=np.inf        = {theta_sk}  ({sk.n_iter_[0]} yineleme)")
print(f"sklearn penalty=None    = {theta_sk2}  uyarı: {[w.category.__name__ for w in uy]}")
fark = np.abs(theta_y - theta_sk).max()
print(f"max |theta* - theta_sk| = {fark:.2e} (eşik 1e-6: {'GECTI' if fark < 1e-6 else 'KALDI'})")
print(f"max |C=inf - penalty=None| = {np.abs(theta_sk - theta_sk2).max():.2e}")
print(f"f(theta_sk) - f* = {kayip(theta_sk, X, y) - f_y:.2e}")
print("SGD son theta'sı ile theta* uzaklığı (5 tohum ortalaması, eta = 0.1):")
for B in BLER:
    th = sonuc[B][2][1]                                               # eta = 0.1, (S, D)
    print(f"  B = {B:<5}: ||theta - theta*|| = {np.linalg.norm(th - theta_y, axis=1).mean():.3e}")

# ---------------------------------------------------------------- 9
satir = ["# Ders 0011 — lojistik regresyon taraması: rapor", "",
         f"Veri: N = {N}, iki örtüşen Gauss küme, standartlaştırılmış; rho = {rho:.4f}.",
         f"L = {L:.6f}, 2/L = {2 / L:.4f}; lambda_max(H*) = {lh[-1]:.6f}, 2/lambda_max(H*) = {2 / lh[-1]:.4f}.",
         f"f* = {f_y:.10f}. Ölçülen GD eşiği: {ilk_kalan:.4f}.", "",
         "## Çıktı 1: 50 epoch sonra f - f* (ortalama ± std, 5 tohum)", "",
         "| B | " + " | ".join(f"η = {e}" for e in ETA_AD) + " |",
         "|---|" + "---|" * len(ETA_AD)]
for B in BLER:
    son = sonuc[B][1][-1]
    satir.append(f"| {B} | " + " | ".join(f"{m:.2e} ± {s:.1e}" for m, s in zip(son.mean(1), son.std(1))) + " |")
satir += ["", "## Çıktı 2: öğrenme oranı - son kayıp (5 tohum ortalaması)", "",
          "| η | " + " | ".join(f"B = {B}" for B in BLER) + " |", "|---|" + "---|" * len(BLER)]
for i, e in enumerate(INCE):
    satir.append(f"| {e:.4f} | " + " | ".join(f"{kararlilik[B][0][i].mean():.2e}" for B in BLER) + " |")
satir += ["", "## Çıktı 3: gürültü topu", "",
          "| η | B | η/B | örnekleme | ölçülen ort. | ölçülen std | η trC/(4B) | Lyapunov ayrık |",
          "|---|---|---|---|---|---|---|---|"]
for eta, B, orn, oo, os_, kisa, mc, md, sd in gtab:
    satir.append(f"| {eta:g} | {B} | {eta / B:.5f} | {orn} | {oo:.3e} | {os_:.2e} | {kisa:.3e} | {md:.3e} |")
satir += ["", "## Çıktı 4: sklearn", "",
          f"theta* = {np.array2string(theta_y, precision=8)}",
          f"sklearn C=inf = {np.array2string(theta_sk, precision=8)}; max fark {fark:.2e}"]
(CIKTI / "0011_rapor.md").write_text("\n".join(satir) + "\n", encoding="utf-8")
print(f"\nrapor: cikti/0011_rapor.md; toplam süre {time.perf_counter() - BASLA:.1f} s")
