"""Ders 0003 — Lojistik regresyon ve genelleştirilmiş doğrusal modeller (lojistik_glm).

Bölümler:
  1. Elle örnek: 4 noktalı veri; bir IRLS adımı, düzeltilmiş yanıt z, yakınsama, odds oranı
  2. IRLS'i sıfırdan yaz; sklearn LogisticRegression(C=np.inf) ile katsayı farkı;
     ikinci mertebe yakınsama tablosu; gradyan inişiyle adım sayısı karşılaştırması
  3. Ayrılabilir veri: katsayı normunun yinelemeyle büyümesi (GD ve Newton); L2 ile sonlu çözüm
  4. Çok sınıflı lojistik: referans sınıflı Newton; softmax belirlenemezliği; sklearn ile karşılaştırma
  5. Üstel aile ve GLM: A'(eta) = ortalama, A''(eta) = varyans; Gauss-kimlik tek adım = EKK;
     Poisson-log IRLS, sapma ve sklearn PoissonRegressor
  6. Sınıf ağırlıkları: log-odds kayması ln(w1/w0) ve kesişim düzeltmesi
Yalnız CPU, tohum sabit, birkaç saniye. Grafikler PNG (kod/cikti/0003_*.png).
"""
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np
from scipy import special
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LinearRegression, LogisticRegression, PoissonRegressor
from sklearn.metrics import mean_poisson_deviance

CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
np.set_printoptions(precision=6, suppress=True)
BASLA = time.perf_counter()


# ---------------------------------------------------------------- ortak araçlar
def sigmoid(a):
    return special.expit(a)                # 1 / (1 + e^-a); taşmaya dayanıklı


def bir_ekle(X):
    """Tasarım matrisine sabit terim sütunu (1) ekler: [1, x1, ..., xd]."""
    return np.column_stack([np.ones(len(X)), X])


# Kanonik bağlı üç aile. Her biri: ortalama fonksiyonu mu(eta) = A'(eta),
# varyans fonksiyonu A''(eta) ve gözlem başına log-olabilirlik (sabitler atılmış).
AILELER = {
    "bernoulli": dict(ort=sigmoid,
                      var=lambda eta: sigmoid(eta) * (1 - sigmoid(eta)),
                      logl=lambda y, eta: y * eta - np.logaddexp(0, eta)),   # y*eta - ln(1+e^eta)
    "poisson": dict(ort=np.exp,
                    var=np.exp,
                    logl=lambda y, eta: y * eta - np.exp(eta)),              # y*eta - e^eta
    "gauss": dict(ort=lambda eta: eta,
                  var=lambda eta: np.ones_like(eta),
                  logl=lambda y, eta: y * eta - eta ** 2 / 2),               # sigma^2 = 1
}


def irls(X, y, aile="bernoulli", s=None, lam=0.0, beta0=None, maks=100, tol=1e-12, kayit=False):
    """Kanonik bağlı GLM için IRLS (Newton) çözücüsü.

    X: N x p tasarım matrisi (ilk sütun 1). s: örnek ağırlıkları (yoksa 1).
    lam: L2 katsayısı; ceza (lam/2)*||beta[1:]||^2, sabit terim cezalanmaz.
    Her adım: W = s * A''(eta), z = eta + (y - mu)/A''(eta),
    beta_yeni = (X^T W X + lam*D)^-1 X^T W z. Log-olabilirlik düşerse adım yarılanır.
    """
    f = AILELER[aile]
    N, p = X.shape
    s = np.ones(N) if s is None else s
    D = np.eye(p)
    D[0, 0] = 0.0                                          # sabit terime ceza yok
    beta = np.zeros(p) if beta0 is None else beta0.astype(float).copy()

    def amac(b):                                           # cezalı log-olabilirlik (büyütülür)
        return np.sum(s * f["logl"](y, X @ b)) - 0.5 * lam * b @ D @ b

    gecmis = [beta.copy()]
    for _ in range(maks):
        eta = X @ beta
        mu, v = f["ort"](eta), f["var"](eta)
        W = s * v
        z = eta + (y - mu) / v                             # düzeltilmiş yanıt (ESL 4.27)
        H = X.T @ (W[:, None] * X) + lam * D               # X^T W X (+ lam D)
        yeni = np.linalg.solve(H, X.T @ (W * z))           # ağırlıklı EKK (ESL 4.26, 4.28)
        adim = 1.0
        while amac(yeni) < amac(beta) - 1e-12 and adim > 1e-8:   # adım yarılama
            adim /= 2
            yeni = beta + adim * (np.linalg.solve(H, X.T @ (W * z)) - beta)
        degisim = np.max(np.abs(yeni - beta))
        beta = yeni
        gecmis.append(beta.copy())
        if degisim < tol:
            break
    return (beta, np.array(gecmis)) if kayit else beta


def gradyan_lojistik(X, y, beta, s=None, lam=0.0):
    """Kayıp L(beta) = -log-olabilirlik (+ ceza) için gradyan: X^T S (p - y) + lam*D*beta."""
    s = np.ones(len(y)) if s is None else s
    g = X.T @ (s * (sigmoid(X @ beta) - y))
    g[1:] += lam * beta[1:]
    return g


# ===================================================================== 1. Elle örnek
print("=== 1. Elle örnek: x = (0, 1, 2, 3), y = (0, 1, 0, 1) ===")
x4 = np.array([0.0, 1.0, 2.0, 3.0])
y4 = np.array([0.0, 1.0, 0.0, 1.0])
X4 = bir_ekle(x4)
b = np.zeros(2)
p = sigmoid(X4 @ b)
W = p * (1 - p)
print("beta0 = (0, 0) -> p =", p, " W =", W)
g = X4.T @ (p - y4)
H = X4.T @ (W[:, None] * X4)
print("gradyan X^T(p-y) =", g)
print("Hessian X^T W X =\n", H)
print("H^-1 =\n", np.linalg.inv(H))
newton = b - np.linalg.solve(H, g)
z = X4 @ b + (y4 - p) / W
wls = np.linalg.solve(X4.T @ (W[:, None] * X4), X4.T @ (W * z))
print("Newton adımı beta1 =", newton, " | z =", z, " | ağırlıklı EKK beta1 =", wls)
p1 = sigmoid(X4 @ newton)
print("beta1'de p =", p1, " toplam p =", f"{p1.sum():.6f}", " toplam y =", y4.sum())
print("beta1'de log-olabilirlik =", f"{np.sum(y4 * (X4 @ newton) - np.logaddexp(0, X4 @ newton)):.6f}",
      " (beta0'da", f"{4 * np.log(0.5):.6f})")
b_son, yol4 = irls(X4, y4, kayit=True)
print("IRLS yörüngesi (adım: beta0, beta1):")
for t, bt in enumerate(yol4[:8]):
    print(f"  {t}: {bt[0]: .10f} {bt[1]: .10f}")
print("MLE beta =", b_son, " adım sayısı", len(yol4) - 1)
print("toplam p =", f"{sigmoid(X4 @ b_son).sum():.12f}", " gradyan =", gradyan_lojistik(X4, y4, b_son))
print("odds oranı e^beta1 =", f"{np.exp(b_son[1]):.6f}")

# ===================================================================== 2. IRLS ve sklearn
print("\n=== 2. IRLS sıfırdan ve sklearn LogisticRegression(C=np.inf) ===")
rng = np.random.default_rng(0)
N, d = 1000, 3
Xs = rng.normal(size=(N, d))
beta_dogru = np.array([-0.5, 1.0, -2.0, 0.5])
Xb = bir_ekle(Xs)
ys = rng.binomial(1, sigmoid(Xb @ beta_dogru)).astype(float)
print("N =", N, " pozitif oranı =", ys.mean())
beta_irls, yol = irls(Xb, ys, kayit=True)
print("IRLS beta  =", beta_irls, " (doğru:", beta_dogru, ")")
farklar = {}
for cozucu in ["lbfgs", "newton-cholesky"]:
    m = LogisticRegression(C=np.inf, solver=cozucu, tol=1e-12, max_iter=10_000).fit(Xs, ys)
    b_sk = np.r_[m.intercept_, m.coef_.ravel()]
    farklar[cozucu] = np.max(np.abs(b_sk - beta_irls))
    print(f"sklearn {cozucu:16s} beta = {b_sk}  en büyük mutlak fark = {farklar[cozucu]:.2e}")
ESIK2 = 1e-6
print(f"eşik {ESIK2:.0e}:", "GEÇTİ" if max(farklar.values()) < ESIK2 else "KALDI")
ps = sigmoid(Xb @ beta_irls)
print("skor denklemi: toplam p =", f"{ps.sum():.10f}", " toplam y =", ys.sum(),
      " fark =", f"{ps.sum() - ys.sum():.1e}")
print("gradyan normu (MLE'de) =", f"{np.linalg.norm(gradyan_lojistik(Xb, ys, beta_irls)):.1e}")
print("odds oranları e^beta =", np.exp(beta_irls[1:]))
print("Yakınsama (e_t = ||beta_t - beta*||, oran e_{t+1}/e_t^2):")
hatalar = np.linalg.norm(yol - beta_irls, axis=1)
for t in range(len(hatalar) - 1):
    oran = hatalar[t + 1] / hatalar[t] ** 2 if hatalar[t] > 1e-7 and hatalar[t + 1] > 0 else float("nan")
    print(f"  t={t}: e_t = {hatalar[t]:.3e}   e_(t+1)/e_t^2 = {oran:.4f}")
# Gradyan inişi aynı noktaya kaç adımda gelir? L = lambda_max(X^T X)/4 (ortalamasız kayıp)
Lsab = np.linalg.eigvalsh(Xb.T @ Xb).max() / 4
bg = np.zeros(4)
for k in range(1, 200_001):
    bg -= gradyan_lojistik(Xb, ys, bg) / Lsab
    if np.max(np.abs(bg - beta_irls)) < 1e-8:
        break
print(f"gradyan inişi (adım = 1/L, L = {Lsab:.2f}) 1e-8'e {k} adımda indi; IRLS {len(yol) - 1} adım")

# ===================================================================== 3. Ayrılabilir veri
print("\n=== 3. Ayrılabilir veri: katsayılar sonsuza gider ===")
rng = np.random.default_rng(1)
Na = 60
xa = rng.normal(size=(Na, 2))
ya = (xa[:, 0] + 0.5 * xa[:, 1] > 0).astype(float)
xa += 0.3 * np.where(ya[:, None] == 1, 1, -1) * np.array([1.0, 0.5]) / np.hypot(1, 0.5)   # boşluk aç
Xa = bir_ekle(xa)
v = np.array([0.0, 1.0, 0.5])                                  # ayıran yön (sabit terim 0)
marj = (2 * ya - 1) * (Xa @ v)
print("ayıran yön v = (0, 1, 0.5): en küçük y~ v^T x =", f"{marj.min():.4f}", "(> 0: tam ayrılabilir)")
for c in [1, 10, 100]:
    L_c = -np.sum(ya * (Xa @ (c * v)) - np.logaddexp(0, Xa @ (c * v)))
    print(f"  c = {c:3d}: kayıp L(c v) = {L_c:.6e}")
# Gradyan inişi, sabit adım
Lsab_a = np.linalg.eigvalsh(Xa.T @ Xa).max() / 4
bg = np.zeros(3)
kontrol = set(np.unique(np.logspace(0, 5, 26).astype(int)))
gd_t, gd_norm, gd_kayip = [], [], []
for t in range(1, 100_001):
    bg -= gradyan_lojistik(Xa, ya, bg) / Lsab_a
    if t in kontrol:
        gd_t.append(t)
        gd_norm.append(np.linalg.norm(bg))
        gd_kayip.append(-np.sum(ya * (Xa @ bg) - np.logaddexp(0, Xa @ bg)))
print("GD (adım = 1/L):")
for t, nrm, kay in zip(gd_t, gd_norm, gd_kayip):
    if t in (1, 10, 100, 1000, 10_000, 100_000):
        print(f"  t = {t:6d}: ||beta|| = {nrm:8.3f}   kayıp = {kay:.3e}")
oran_gd = (gd_norm[-1] - gd_norm[gd_t.index(10_000)]) / np.log(10)
print(f"  son on katta ||beta|| artışı / ln 10 = {oran_gd:.3f} (log t ile büyüme)")
yon = bg / np.linalg.norm(bg)
print("  GD yönü beta/||beta|| =", yon)
# Newton (adım yarılamasız ham Newton; W çok küçülünce durur)
bn = np.zeros(3)
nw_norm = [0.0]
for t in range(1, 41):
    pa = sigmoid(Xa @ bn)
    Wa = pa * (1 - pa)
    if Wa.max() < 1e-300:
        break
    try:
        bn = bn - np.linalg.solve(Xa.T @ (Wa[:, None] * Xa), gradyan_lojistik(Xa, ya, bn))
    except np.linalg.LinAlgError:
        break
    nw_norm.append(np.linalg.norm(bn))
print("Newton ||beta|| ilk 12 adım:", np.round(nw_norm[:13], 2))
print("Newton adım farkları (son 5):", np.round(np.diff(nw_norm)[-5:], 3), " toplam adım", len(nw_norm) - 1)
# L2 ile sonlu çözüm
for lam in [1.0, 0.1, 0.01]:
    bl, yl = irls(Xa, ya, lam=lam, kayit=True)
    m = LogisticRegression(C=1 / lam, tol=1e-12, max_iter=10_000).fit(xa, ya)
    fark = np.max(np.abs(np.r_[m.intercept_, m.coef_.ravel()] - bl))
    print(f"L2 lam = {lam:5.2f}: ||beta|| = {np.linalg.norm(bl):7.3f}, IRLS {len(yl) - 1:2d} adım, "
          f"gradyan normu {np.linalg.norm(gradyan_lojistik(Xa, ya, bl, lam=lam)):.1e}, "
          f"sklearn C = 1/lam ile fark {fark:.1e}")
with warnings.catch_warnings(record=True) as uy:
    warnings.simplefilter("always")
    for it in [100, 1000, 10_000]:
        m = LogisticRegression(C=np.inf, max_iter=it, tol=1e-12).fit(xa, ya)
        print(f"sklearn C=inf, max_iter={it:5d}: ||beta|| = "
              f"{np.linalg.norm(np.r_[m.intercept_, m.coef_.ravel()]):8.2f}, n_iter = {m.n_iter_[0]}")
    print("  uyarı sayısı (ConvergenceWarning):", sum(issubclass(w.category, ConvergenceWarning) for w in uy))

fig, ax = plt.subplots(figsize=(7, 4.2))
ax.semilogx(gd_t, gd_norm, "o-", ms=3, label="gradyan inişi (adım = 1/L)")
ax.semilogx(np.arange(1, len(nw_norm)), nw_norm[1:], "s-", ms=3, label="Newton (ham)")
for lam, stil in [(1.0, "--"), (0.01, ":")]:
    ax.axhline(np.linalg.norm(irls(Xa, ya, lam=lam)), ls=stil, color="gray",
               label=f"L2, λ = {lam:g} (sonlu çözüm)")
ax.set_xlabel("yineleme t (log ölçek)")
ax.set_ylabel("‖β‖")
ax.set_title("Ayrılabilir veride katsayı normu")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(CIKTI / "0003_ayrilabilir_norm.png", dpi=130)
plt.close(fig)

# ===================================================================== 4. Çok sınıflı
print("\n=== 4. Çok sınıflı lojistik: referans sınıf ve belirlenemezlik ===")
rng = np.random.default_rng(2)
Cs, Nm = 3, 600
merkez = np.array([[0.0, 0.0], [2.0, 0.5], [0.5, 2.0]])
etiket = rng.integers(0, Cs, size=Nm)
xm = merkez[etiket] + rng.normal(size=(Nm, 2))
Xm = bir_ekle(xm)
Y = np.eye(Cs)[etiket]                                    # one-hot, N x C


def softmax_olasilik(Xm, B):
    """B: p x C (her sütun bir sınıfın beta'sı). Olasılık matrisi N x C."""
    return special.softmax(Xm @ B, axis=1)


def newton_cok_sinif(Xm, Y, maks=50, tol=1e-12):
    """Referans sınıf C (son sınıf): beta_C = 0. Bilinmeyen: (C-1)*p vektörü."""
    N, p = Xm.shape
    C = Y.shape[1]
    th = np.zeros((C - 1) * p)
    for t in range(maks):
        B = np.column_stack([th.reshape(C - 1, p).T, np.zeros(p)])
        P = softmax_olasilik(Xm, B)
        g = (Xm.T @ (P - Y)[:, :C - 1]).T.ravel()         # blok k: X^T (p_k - y_k)
        H = np.zeros(((C - 1) * p, (C - 1) * p))
        for k in range(C - 1):
            for j in range(C - 1):
                w = P[:, k] * ((k == j) - P[:, j])           # p_k (delta_kj - p_j)
                H[k * p:(k + 1) * p, j * p:(j + 1) * p] = Xm.T @ (w[:, None] * Xm)
        adim = np.linalg.solve(H, g)
        th -= adim
        if np.max(np.abs(adim)) < tol:
            break
    return np.column_stack([th.reshape(C - 1, p).T, np.zeros(p)]), t + 1


B_ref, adim_m = newton_cok_sinif(Xm, Y)
print("referans sınıflı Newton,", adim_m, "adım; B (sütun = sınıf, son sütun 0):\n", B_ref)
m = LogisticRegression(C=np.inf, tol=1e-12, max_iter=10_000).fit(xm, etiket)
B_sk = np.vstack([m.intercept_, m.coef_.T])               # p x C
print("sklearn B:\n", B_sk)
print("sklearn katsayılarının sınıflar üzerinden toplamı (satır başına) =", B_sk.sum(axis=1))
fark_b = np.max(np.abs((B_sk - B_sk[:, [-1]]) - B_ref))
fark_p = np.max(np.abs(m.predict_proba(xm) - softmax_olasilik(Xm, B_ref)))
print(f"farklar (beta_k - beta_C) en büyük mutlak fark = {fark_b:.2e}; olasılık farkı = {fark_p:.2e}")
print(f"eşik 1e-6:", "GEÇTİ" if max(fark_b, fark_p) < 1e-6 else "KALDI")
kaydir = rng.normal(size=(3, 1)) * 5
P1 = softmax_olasilik(Xm, B_ref)
P2 = softmax_olasilik(Xm, B_ref + kaydir)                 # her sütuna aynı vektör
print("bütün sınıflara aynı vektör eklenince olasılık farkı =", f"{np.max(np.abs(P1 - P2)):.1e}")
print("skor denklemi sınıf başına: toplam p_k =", P1.sum(axis=0), " sayım =", Y.sum(axis=0))

# ===================================================================== 5. Üstel aile ve GLM
print("\n=== 5. Üstel aile ve GLM ===")
h = 1e-5
for ad, A, ornek in [("bernoulli", lambda e: np.logaddexp(0, e), 0.7),
                     ("poisson", np.exp, 0.7),
                     ("gauss", lambda e: e ** 2 / 2, 0.7)]:
    f = AILELER[ad]
    A1 = (A(ornek + h) - A(ornek - h)) / (2 * h)
    A2 = (A(ornek + h) - 2 * A(ornek) + A(ornek - h)) / h ** 2
    print(f"{ad:9s} eta = {ornek}: A'(eta) sayısal = {A1:.6f}, ortalama = {f['ort'](np.array(ornek)):.6f};"
          f" A''(eta) sayısal = {A2:.5f}, varyans = {f['var'](np.array(ornek)):.6f}")
# Gauss-kimlik: IRLS ilk adımı EKK'dir
rng = np.random.default_rng(3)
Xg = bir_ekle(rng.normal(size=(200, 2)))
yg = Xg @ np.array([1.0, 2.0, -1.0]) + rng.normal(size=200)
bg1 = irls(Xg, yg, aile="gauss", maks=1)
ekk = LinearRegression().fit(Xg[:, 1:], yg)
print("Gauss-kimlik: IRLS 1 adım =", bg1, " EKK fark =",
      f"{np.max(np.abs(bg1 - np.r_[ekk.intercept_, ekk.coef_])):.1e}")
# Poisson-log
rng = np.random.default_rng(4)
Np = 2000
xp = rng.normal(size=(Np, 2))
Xp = bir_ekle(xp)
beta_p = np.array([0.3, 0.5, -0.4])
yp = rng.poisson(np.exp(Xp @ beta_p)).astype(float)
bp, yolp = irls(Xp, yp, aile="poisson", kayit=True)
mp = PoissonRegressor(alpha=0.0, solver="newton-cholesky", tol=1e-12, max_iter=1000).fit(xp, yp)
b_skp = np.r_[mp.intercept_, mp.coef_]
mu = np.exp(Xp @ bp)


def poisson_sapma(y, mu):
    terim = np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / mu), 0.0)   # 0 ln 0 = 0
    return 2 * np.sum(terim - (y - mu))


D_biz = poisson_sapma(yp, mu)
D_sk = mean_poisson_deviance(yp, mp.predict(xp)) * Np
D_bos = poisson_sapma(yp, np.full(Np, yp.mean()))         # yalnız sabit terimli model
print("Poisson IRLS beta =", bp, f"({len(yolp) - 1} adım), doğru:", beta_p)
print(f"sklearn PoissonRegressor(alpha=0) farkı = {np.max(np.abs(b_skp - bp)):.2e} (eşik 1e-6:",
      "GEÇTİ)" if np.max(np.abs(b_skp - bp)) < 1e-6 else "KALDI)")
print(f"sapma: kendi = {D_biz:.6f}, sklearn = {D_sk:.6f}, boş model = {D_bos:.6f}")
print(f"skor denklemi: toplam mu = {mu.sum():.8f}, toplam y = {yp.sum():.0f}")
print("oran çarpanları e^beta =", np.exp(bp[1:]))
print(f"elle örnek: y = (0, 2, 5), mu = (1, 2, 4) -> sapma = "
      f"{poisson_sapma(np.array([0.0, 2.0, 5.0]), np.array([1.0, 2.0, 4.0])):.6f}")

# ===================================================================== 6. Sınıf ağırlıkları
print("\n=== 6. Sınıf ağırlıkları ve olasılık kayması ===")
pi_e, oran_e = 0.1, 10.0                                   # elle örnek: pi = 0.1, w1/w0 = 10
q_e = oran_e * pi_e / (oran_e * pi_e + (1 - pi_e))
print(f"elle örnek: q* = {q_e:.6f}, logit(pi) = {special.logit(pi_e):.6f}, "
      f"logit(q*) = {special.logit(q_e):.6f}, fark = {special.logit(q_e) - special.logit(pi_e):.6f}")
rng = np.random.default_rng(5)
Nw = 200_000
xw = rng.normal(size=(Nw, 2))
Xw = bir_ekle(xw)
beta_w = np.array([-3.0, 1.0, -1.0])
yw = rng.binomial(1, sigmoid(Xw @ beta_w)).astype(float)
print("pozitif oranı =", f"{yw.mean():.5f}")
b_agirliksiz = irls(Xw, yw)
w0, w1 = 1.0, 10.0
sw = np.where(yw == 1, w1, w0)
b_agirlikli = irls(Xw, yw, s=sw)
m = LogisticRegression(C=np.inf, class_weight={0: w0, 1: w1}, tol=1e-12, max_iter=10_000).fit(xw, yw)
fark_sk = np.max(np.abs(np.r_[m.intercept_, m.coef_.ravel()] - b_agirlikli))
print("ağırlıksız beta =", b_agirliksiz)
print(f"ağırlıklı beta (w1/w0 = {w1 / w0:g}) =", b_agirlikli, f" sklearn class_weight farkı = {fark_sk:.1e}")
print(f"kesişim farkı = {b_agirlikli[0] - b_agirliksiz[0]:.4f}   ln(w1/w0) = {np.log(w1 / w0):.4f}")
print("eğim farkları =", b_agirlikli[1:] - b_agirliksiz[1:])
b_duz = b_agirlikli.copy()
b_duz[0] -= np.log(w1 / w0)
for ad, bb in [("ağırlıksız", b_agirliksiz), ("ağırlıklı", b_agirlikli), ("düzeltilmiş", b_duz)]:
    print(f"  {ad:11s}: ortalama tahmin olasılığı = {sigmoid(Xw @ bb).mean():.5f}")
w_den = np.array([Nw / (2 * (Nw - yw.sum())), Nw / (2 * yw.sum())])    # 'balanced'
mb = LogisticRegression(C=np.inf, class_weight="balanced", tol=1e-12, max_iter=10_000).fit(xw, yw)
print(f"'balanced': w0 = {w_den[0]:.4f}, w1 = {w_den[1]:.4f}, ln(w1/w0) = {np.log(w_den[1] / w_den[0]):.4f},"
      f" kesişim farkı = {mb.intercept_[0] - b_agirliksiz[0]:.4f}")
# Varsayım bozulunca (yanlış belirlenmiş model) kayma tam ln(w1/w0) olmaz
yk = rng.binomial(1, sigmoid(-4 + np.exp(xw[:, 0]) - xw[:, 1])).astype(float)   # x1 etkisi doğrusal değil
ba = irls(Xw, yk)
bb = irls(Xw, yk, s=np.where(yk == 1, w1, w0))
print(f"yanlış belirlenmiş model: kesişim farkı = {bb[0] - ba[0]:.4f}, eğim farkları = {bb[1:] - ba[1:]}")

fig, ax = plt.subplots(1, 2, figsize=(9, 3.8))
gercek = sigmoid(Xw @ beta_w)
sec = rng.choice(Nw, 4000, replace=False)
for bb_, ad, mk in [(b_agirliksiz, "ağırlıksız", "."), (b_agirlikli, "ağırlıklı (w1/w0=10)", "."),
                    (b_duz, "ağırlıklı + kesişim düzeltmesi", ".")]:
    ax[0].plot(gercek[sec], sigmoid(Xw[sec] @ bb_), mk, ms=2, alpha=0.5, label=ad)
ax[0].plot([0, 1], [0, 1], "k--", lw=1)
ax[0].set_xlabel("gerçek olasılık")
ax[0].set_ylabel("tahmin olasılığı")
ax[0].set_title("Olasılık kayması")
ax[0].legend(fontsize=8, markerscale=4)
eta_g = Xw[sec] @ beta_w
ax[1].plot(eta_g, Xw[sec] @ b_agirlikli - eta_g, ".", ms=2, alpha=0.5)
ax[1].axhline(np.log(w1 / w0), color="k", ls="--", lw=1, label="ln(w1/w0) = 2.3026")
ax[1].set_ylim(1.3, 3.3)
ax[1].set_xlabel("gerçek log-odds")
ax[1].set_ylabel("ağırlıklı log-odds − gerçek")
ax[1].set_title("Log-odds sabit miktar kayar")
ax[1].legend(fontsize=8)
fig.tight_layout()
fig.savefig(CIKTI / "0003_sinif_agirligi.png", dpi=130)
plt.close(fig)

print("\nPNG:", "0003_ayrilabilir_norm.png", "0003_sinif_agirligi.png")
print(f"süre: {time.perf_counter() - BASLA:.1f} sn")
