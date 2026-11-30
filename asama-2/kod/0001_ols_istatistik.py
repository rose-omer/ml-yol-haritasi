"""Ders 0001 — Doğrusal regresyonun istatistiksel modeli.

Bölümler:
  1. Elle örnek: N=5, p=2. OLS, RSS, sigma^2, standart hata, t, güven aralığı,
     kaldıraç, Cook uzaklığı (formül ve tek tek yeniden uydurma), R^2, uç nokta kestiricisi
  2. Benzetim: sabit X, 20 000 tekrar. Yansızlık, örnek kovaryans ile sigma^2 (X^T X)^-1,
     E[RSS/(N-p)], güven aralığı kapsaması, Gauss-Markov rakibi
  3. Varsayım bozulunca: Gauss olmayan gürültü ve eşit olmayan varyans
  4. sklearn LinearRegression ve np.linalg.lstsq ile katsayı karşılaştırması
  5. Şapka matrisi, kaldıraç ve Cook uzaklığı: formül ile N kez yeniden uydurma
  6. Çoklu doğrusallık: VIF iki yoldan; polinomda merkezleme
  7. R^2 ve düzeltilmiş R^2: gürültü sütunu eklemek
  8. One-hot kodlama ve kukla değişken tuzağı
  9. İlişkili öznitelik: dışarıda bırakılan değişken yanlılığı
Yalnız CPU, birkaç saniye. Tohum sabit.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.preprocessing import OneHotEncoder

CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
rng = np.random.default_rng(0)             # tohum sabit
np.set_printoptions(precision=6, suppress=True)


def ols(X, y):
    """OLS özeti. Döndürür: beta, artık e, RSS, sigma2 = RSS/(N-p), (X^T X)^-1."""
    N, p = X.shape
    XtX_inv = np.linalg.inv(X.T @ X)       # yalnız küçük, iyi koşullu X için (Aşama 1, Ders 0004)
    beta = XtX_inv @ (X.T @ y)
    e = y - X @ beta
    rss = float(e @ e)
    return beta, e, rss, rss / (N - p), XtX_inv


def sapka(X):
    """Şapka matrisi H = X (X^T X)^-1 X^T; QR ile kurulur: H = Q Q^T."""
    Q, _ = np.linalg.qr(X)                 # ince QR, Q: N x p, dik birim sütunlar
    return Q @ Q.T


def cook(X, y):
    """Kaldıraç h_ii ve Cook uzaklığı D_i = e_i^2 h_ii / (p s^2 (1-h_ii)^2)."""
    N, p = X.shape
    _, e, _, s2, _ = ols(X, y)
    h = np.diag(sapka(X))
    return h, e**2 * h / (p * s2 * (1 - h) ** 2)


def cook_kaba(X, y):
    """Cook uzaklığı tanımdan: her i için i. satırı at, yeniden uydur, ||y_hat - y_hat_(i)||^2 / (p s^2)."""
    N, p = X.shape
    beta, _, _, s2, _ = ols(X, y)
    D = np.empty(N)
    for i in range(N):
        tut = np.arange(N) != i            # i. satır dışındakiler
        b_i = np.linalg.lstsq(X[tut], y[tut], rcond=None)[0]
        D[i] = np.sum((X @ beta - X @ b_i) ** 2) / (p * s2)
    return D


def vif_regresyon(Z):
    """VIF_j = 1/(1-R_j^2); R_j^2: z_j'nin sabit terim + öbür sütunlar üzerine regresyonu."""
    N, k = Z.shape
    v = np.empty(k)
    for j in range(k):
        A = np.column_stack([np.ones(N), np.delete(Z, j, axis=1)])
        zj = Z[:, j]
        res = zj - A @ np.linalg.lstsq(A, zj, rcond=None)[0]
        r2 = 1 - res @ res / np.sum((zj - zj.mean()) ** 2)
        v[j] = 1 / (1 - r2)
    return v


# ---------------------------------------------------------------- 1
print("=== 1. Elle örnek ===")
x = np.array([0.0, 1, 2, 3, 4])
y = np.array([1.0, 3, 2, 5, 4])
X = np.column_stack([np.ones(5), x])       # sabit terim sütunu + x; p = 2
N, p = X.shape
beta, e, rss, s2, M = ols(X, y)
print("X^T X =\n", X.T @ X)
print("(X^T X)^-1 =\n", M)
print("beta_hat =", beta)
print("y_hat =", X @ beta)
print("artık e =", e, f" toplam = {abs(e.sum()):.1e}")
print(f"RSS = {rss:.6f}  sigma2_hat = RSS/(N-p) = {s2:.6f}  MLE RSS/N = {rss / N:.6f}")
se = np.sqrt(s2 * np.diag(M))
t = beta / se
q = stats.t.ppf(0.975, N - p)              # t_{N-p} dağılımının %97,5 kantili
print("standart hata =", se)
print("t = beta/se =", t, " iki yanlı p-değeri =", 2 * stats.t.sf(np.abs(t), N - p))
print(f"t_(3; 0.975) = {q:.6f}")
print("%95 GA beta_0 =", beta[0] + np.array([-1, 1]) * q * se[0])
print("%95 GA beta_1 =", beta[1] + np.array([-1, 1]) * q * se[1])
H = sapka(X)
h, D = cook(X, y)
print("kaldıraç h_ii =", h, " toplam =", round(h.sum(), 12))
print("Cook D (formül) =", D)
print("Cook D (yeniden uydurma) =", cook_kaba(X, y))
b5 = beta - M @ X[4] * e[4] / (1 - h[4])   # tek-dışarıda formülü, i = 5
print("beta_(5) formül =", b5, " yeniden uydurma =", np.linalg.lstsq(X[:4], y[:4], rcond=None)[0])
tss = np.sum((y - y.mean()) ** 2)
r2 = 1 - rss / tss
print(f"TSS = {tss:.6f}  R^2 = {r2:.6f}  düzeltilmiş R^2 = {1 - (1 - r2) * (N - 1) / (N - p):.6f}")
print(f"tr(H) = {np.trace(H):.6f}  tr(I-H) = {np.trace(np.eye(N) - H):.6f}")
a_ols = M[1] @ X.T                         # beta_1 = a^T y, OLS ağırlıkları
c_uc = np.array([-0.25, 0, 0, 0, 0.25])    # uç nokta eğimi (y5 - y1)/4
d = c_uc - a_ols
print("OLS ağırlıkları a =", a_ols, " uç nokta c =", c_uc)
print("d = c - a =", d, " d^T X =", d @ X)
print(f"Var/sigma^2: OLS {a_ols @ a_ols:.4f}, uç nokta {c_uc @ c_uc:.4f}, ||d||^2 {d @ d:.4f}")

# ---------------------------------------------------------------- 2
print("\n=== 2. Benzetim: sabit X, 20 000 tekrar ===")
N, R = 50, 20_000
x1 = rng.normal(size=N)
x2 = 0.8 * x1 + 0.6 * rng.normal(size=N)   # x1 ile ilişkili
x3 = rng.uniform(-2, 2, size=N)
X = np.column_stack([np.ones(N), x1, x2, x3])
p = X.shape[1]
beta_g = np.array([1.0, 2.0, -1.0, 0.5])   # gerçek katsayılar
sigma = 1.5
XtX_inv = np.linalg.inv(X.T @ X)
A = XtX_inv @ X.T                          # beta_hat = A y
E = sigma * rng.normal(size=(N, R))        # her sütun bir tekrarın gürültüsü
Y = (X @ beta_g)[:, None] + E
B = A @ Y                                  # p x R: her sütun bir beta_hat
RES = Y - X @ B
S2 = np.sum(RES**2, axis=0) / (N - p)      # her tekrarın sigma2_hat'ı
kuram = sigma**2 * XtX_inv
ornek = np.cov(B)                          # p x p örnek kovaryans
print("ortalama beta_hat =", B.mean(axis=1), " gerçek =", beta_g)
print("kuramsal Cov köşegeni =", np.diag(kuram))
print("örnek Cov köşegeni    =", np.diag(ornek))
gk = np.linalg.norm(ornek - kuram) / np.linalg.norm(kuram)
print(f"göreli Frobenius farkı = {gk:.4f}  (eşik 0.03) ->", "GEÇTİ" if gk < 0.03 else "KALDI")
print(f"E[RSS/(N-p)] = {S2.mean():.4f}  E[RSS/N] = {S2.mean() * (N - p) / N:.4f}  sigma^2 = {sigma**2}")
SE = np.sqrt(S2[None, :] * np.diag(XtX_inv)[:, None])
T = (B - beta_g[:, None]) / SE             # her katsayı, her tekrar için t istatistiği
qt = stats.t.ppf(0.975, N - p)
kapsama = np.mean(np.abs(T) <= qt, axis=1)
ks = np.sqrt(0.95 * 0.05 / R)             # kapsama oranının standart hatası
print(f"t_({N - p}; 0.975) = {qt:.4f}  %95 GA kapsaması =", kapsama)
kf = np.abs(kapsama - 0.95).max()
print(f"en büyük |kapsama - 0.95| = {kf:.4f}  (eşik 3 SE = {3 * ks:.4f}) ->", "GEÇTİ" if kf < 3 * ks else "KALDI")
G = rng.normal(size=(p, N)) * 0.05
Dm = G @ (np.eye(N) - X @ A)               # D X = 0 olacak biçimde
print("Gauss-Markov rakibi: max |D X| =", f"{np.abs(Dm @ X).max():.1e}")
Bt = (A + Dm) @ Y
print("rakip ortalaması =", Bt.mean(axis=1))
print("rakip varyansı   =", Bt.var(axis=1, ddof=1))
print("kuram: OLS + sigma^2 diag(D D^T) =", np.diag(kuram) + sigma**2 * np.diag(Dm @ Dm.T))
print("her katsayıda rakip varyansı > OLS varyansı:", bool(np.all(Bt.var(axis=1) > B.var(axis=1))))

# ---------------------------------------------------------------- 3
print("\n=== 3. Varsayım bozulunca ===")
E_u = rng.uniform(-1, 1, size=(N, R)) * sigma * np.sqrt(3)   # varyansı sigma^2 olan tekdüze gürültü
B_u = A @ ((X @ beta_g)[:, None] + E_u)
gk_u = np.linalg.norm(np.cov(B_u) - kuram) / np.linalg.norm(kuram)
print(f"tekdüze gürültü: ortalama beta_hat = {B_u.mean(axis=1)}, Cov göreli farkı = {gk_u:.4f}")
olcek = 0.3 + np.abs(x3)                   # gürültü std'si x3 ile büyür
olcek *= sigma / np.sqrt(np.mean(olcek**2))  # ortalama varyans yine sigma^2
Y_h = (X @ beta_g)[:, None] + olcek[:, None] * rng.normal(size=(N, R))
B_h = A @ Y_h
S2_h = np.sum((Y_h - X @ B_h) ** 2, axis=0) / (N - p)
se_klasik = np.sqrt(S2_h.mean() * np.diag(XtX_inv))
se_gercek = B_h.std(axis=1, ddof=1)
se_sandvic = np.sqrt(np.diag(A @ np.diag(olcek**2) @ A.T))
print("eşit olmayan varyans: ortalama beta_hat =", B_h.mean(axis=1))
print("  klasik SE (ortalama)   =", se_klasik)
print("  benzetim std'si        =", se_gercek)
print("  kuram A Sigma A^T      =", se_sandvic)
SE_h = np.sqrt(S2_h[None, :] * np.diag(XtX_inv)[:, None])
print("  %95 GA kapsaması (klasik) =", np.mean(np.abs((B_h - beta_g[:, None]) / SE_h) <= qt, axis=1))

# ---------------------------------------------------------------- 4
print("\n=== 4. sklearn ve lstsq karşılaştırması ===")
y1 = Y[:, 0]                               # benzetimin ilk tekrarı
b_np, e_np, rss_np, s2_np, _ = ols(X, y1)
lr = LinearRegression().fit(X[:, 1:], y1)  # sabit terimi sklearn kendisi ekler
b_sk = np.r_[lr.intercept_, lr.coef_]
b_ls = np.linalg.lstsq(X, y1, rcond=None)[0]
print("NumPy  beta =", b_np)
print("sklearn    =", b_sk)
fark = max(np.abs(b_np - b_sk).max(), np.abs(b_np - b_ls).max())
print(f"en büyük |fark| = {fark:.1e}  (eşik 1e-10) ->", "GEÇTİ" if fark < 1e-10 else "KALDI")
se1 = np.sqrt(s2_np * np.diag(XtX_inv))
for j in range(p):
    lo, hi = b_np[j] - qt * se1[j], b_np[j] + qt * se1[j]
    print(f"  beta_{j}: {b_np[j]: .4f}  se {se1[j]:.4f}  t {b_np[j] / se1[j]: 7.2f}  "
          f"%95 GA [{lo: .4f}, {hi: .4f}]  gerçek {beta_g[j]: .1f}")

# ---------------------------------------------------------------- 5
print("\n=== 5. Kaldıraç ve Cook uzaklığı ===")
N5 = 30
x5 = rng.uniform(0, 5, size=N5)
x5[-1] = 12.0                              # uzak x: yüksek kaldıraç
y5 = 1 + 0.5 * x5 + 0.4 * rng.normal(size=N5)
y5[-1] = 1 + 0.5 * 12.0 - 3.0              # aynı noktayı doğrudan da uzaklaştır
X5 = np.column_stack([np.ones(N5), x5])
h5, D5 = cook(X5, y5)
D5k = cook_kaba(X5, y5)
print(f"toplam h_ii = {h5.sum():.6f} (p = 2)  ortalama = {h5.mean():.4f}  en küçük = {h5.min():.4f} >= 1/N = {1 / N5:.4f}")
print(f"son nokta: h = {h5[-1]:.4f}  D = {D5[-1]:.4f}  (öbürlerinin en büyüğü D = {D5[:-1].max():.4f})")
fark5 = np.abs(D5 - D5k).max()
print(f"Cook formül - yeniden uydurma en büyük fark = {fark5:.1e}  (eşik 1e-10) ->",
      "GEÇTİ" if fark5 < 1e-10 else "KALDI")
b_tam = ols(X5, y5)[0]
b_at = ols(X5[:-1], y5[:-1])[0]
print("eğim: bütün veri =", round(b_tam[1], 4), " son nokta atılınca =", round(b_at[1], 4))

# ---------------------------------------------------------------- 6
print("\n=== 6. Çoklu doğrusallık ve VIF ===")
N6 = 200
z1 = rng.normal(size=N6)
for rho in [0.0, 0.9, 0.99]:
    z2 = rho * z1 + np.sqrt(1 - rho**2) * rng.normal(size=N6)
    Z = np.column_stack([z1, z2])
    v_reg = vif_regresyon(Z)
    v_kor = np.diag(np.linalg.inv(np.corrcoef(Z, rowvar=False)))
    X6 = np.column_stack([np.ones(N6), Z])
    M6 = np.linalg.inv(X6.T @ X6)
    tss1 = np.sum((z1 - z1.mean()) ** 2)
    print(f"rho={rho:4.2f}  VIF(regresyon)={v_reg.round(3)}  VIF(diag R^-1)={v_kor.round(3)}  "
          f"[(X^TX)^-1]_11 * TSS_1 = {M6[1, 1] * tss1:.3f}")
u = rng.uniform(1, 3, size=N6)             # pozitif x: x ile x^2 çok ilişkili
print("polinom, ham    [x, x^2] VIF =", vif_regresyon(np.column_stack([u, u**2])).round(2))
uc = u - u.mean()
print("polinom, merkezli [x, x^2] VIF =", vif_regresyon(np.column_stack([uc, uc**2])).round(2))

# ---------------------------------------------------------------- 7
print("\n=== 7. R^2 ve düzeltilmiş R^2 ===")
N7 = 40
X7 = np.column_stack([np.ones(N7), rng.normal(size=N7)])
y7 = X7 @ np.array([0.0, 1.0]) + rng.normal(size=N7)
for k in [0, 1, 5, 15]:
    Xk = np.column_stack([X7, rng.normal(size=(N7, k))]) if k else X7   # k gürültü sütunu
    bk, ek, rssk, _, _ = ols(Xk, y7)
    tss7 = np.sum((y7 - y7.mean()) ** 2)
    r2k = 1 - rssk / tss7
    pk = Xk.shape[1]
    print(f"gürültü sütunu {k:2d}: p={pk:2d}  R^2={r2k:.4f}  düzeltilmiş={1 - (1 - r2k) * (N7 - 1) / (N7 - pk):.4f}  "
          f"sklearn r2_score={r2_score(y7, Xk @ bk):.4f}")
rng7 = np.random.default_rng(7)            # ayrı üreteç: sonraki bölümlerin sayıları değişmesin
tss7 = np.sum((y7 - y7.mean()) ** 2)
r2_0 = 1 - ols(X7, y7)[2] / tss7
print(f"2000 tekrarın ortalaması (y sabit, gürültü sütunları her tekrarda yeni); k=0: R^2={r2_0:.4f}")
for k in [1, 5, 15]:
    r2s = np.empty(2000)
    for i in range(2000):
        Xk = np.column_stack([X7, rng7.normal(size=(N7, k))])
        r2s[i] = 1 - ols(Xk, y7)[2] / tss7
    adj = 1 - (1 - r2s) * (N7 - 1) / (N7 - 2 - k)
    print(f"  k={k:2d}: ort. R^2={r2s.mean():.4f} (kuram {1 - (1 - r2_0) * (N7 - 2 - k) / (N7 - 2):.4f})  "
          f"ort. düzeltilmiş R^2={adj.mean():.4f} (kuram {1 - (1 - r2_0) * (N7 - 1) / (N7 - 2):.4f})")

# ---------------------------------------------------------------- 8
print("\n=== 8. One-hot ve kukla değişken tuzağı ===")
N8 = 12
renk = np.array(["kirmizi", "yesil", "mavi"] * 4).reshape(-1, 1)
etki = {"kirmizi": 0.0, "yesil": 2.0, "mavi": -1.0}
y8 = 5 + np.array([etki[r] for r in renk[:, 0]]) + 0.1 * rng.normal(size=N8)
tam = OneHotEncoder(sparse_output=False).fit(renk)
O = tam.transform(renk)                    # 3 kukla sütun, toplamları 1
X_tuzak = np.column_stack([np.ones(N8), O])
print("kategoriler =", [str(k) for k in tam.categories_[0]])
print("tuzak: sütun", X_tuzak.shape[1], " rütbe", np.linalg.matrix_rank(X_tuzak),
      f" cond(X^T X) = {np.linalg.cond(X_tuzak.T @ X_tuzak):.1e}")
b_min = np.linalg.lstsq(X_tuzak, y8, rcond=None)[0]   # en küçük normlu çözümlerden biri
b_kay = b_min + 3.0 * np.array([1, -1, -1, -1])       # sıfır uzayı yönü: 1 - (d1+d2+d3) = 0
print("iki farklı katsayı:", b_min.round(4), b_kay.round(4))
print(f"tahminler arası en büyük fark = {np.abs(X_tuzak @ b_min - X_tuzak @ b_kay).max():.1e}")
ref = OneHotEncoder(drop="first", sparse_output=False).fit(renk)   # ilk kategori (kirmizi) referans
X_ref = np.column_stack([np.ones(N8), ref.transform(renk)])
b_ref = ols(X_ref, y8)[0]
print("drop='first': sütun", X_ref.shape[1], " rütbe", np.linalg.matrix_rank(X_ref),
      " katsayılar [sabit, mavi, yesil] =", b_ref.round(4))
print("grup ortalamaları:", {str(k): round(float(y8[renk[:, 0] == k].mean()), 4) for k in tam.categories_[0]})
print(f"tuzak ve referans tahmin farkı = {np.abs(X_tuzak @ b_min - X_ref @ b_ref).max():.1e}")

# ---------------------------------------------------------------- 9
print("\n=== 9. İlişkili öznitelik: dışarıda bırakılan değişken ===")
N9, R9 = 200, 5000
w1 = rng.normal(size=N9)
w2 = 0.7 * w1 + np.sqrt(1 - 0.49) * rng.normal(size=N9)
X9 = np.column_stack([np.ones(N9), w1, w2])
b9 = np.array([0.0, 1.0, 2.0])
Y9 = (X9 @ b9)[:, None] + rng.normal(size=(N9, R9))
B_tam = np.linalg.lstsq(X9, Y9, rcond=None)[0]
B_kisa = np.linalg.lstsq(X9[:, :2], Y9, rcond=None)[0]
gamma = np.linalg.lstsq(X9[:, :2], w2, rcond=None)[0][1]   # w2'nin w1 üzerine eğimi
print(f"tam model ortalama beta_1 = {B_tam[1].mean():.4f}  (gerçek 1)")
print(f"kısa model ortalama beta_1 = {B_kisa[1].mean():.4f}  kuram beta_1 + beta_2 gamma = {1 + 2 * gamma:.4f}"
      f"  (gamma = {gamma:.4f})")

# ---------------------------------------------------------------- şekiller
fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
Nf = 150
xf = rng.uniform(0, 4, size=Nf)
Xf = np.column_stack([np.ones(Nf), xf])
durum = [("varsayımlar sağlanıyor", 1 + xf + 0.5 * rng.normal(size=Nf)),
         ("eşit olmayan varyans", 1 + xf + 0.25 * (0.2 + xf) * rng.normal(size=Nf)),
         ("doğrusal olmama", 1 + 0.4 * (xf - 2) ** 2 + xf + 0.3 * rng.normal(size=Nf))]
for a, (baslik, yf) in zip(ax, durum):
    bf, ef, _, _, _ = ols(Xf, yf)
    a.scatter(Xf @ bf, ef, s=10, color="#2a6fb0", alpha=0.7)
    a.axhline(0, color="#444", lw=1)
    a.set_title(baslik, fontsize=10)
    a.set_xlabel("uydurulan değer ŷ")
ax[0].set_ylabel("artık e = y − ŷ")
fig.tight_layout()
fig.savefig(CIKTI / "0001_artik_cizimleri.png", dpi=130)
plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].scatter(B[1, :3000], B[2, :3000], s=3, alpha=0.3, color="#2a6fb0", label="benzetim β̂ (3000 tekrar)")
C2 = kuram[1:3, 1:3]
lam, V = np.linalg.eigh(C2)
tt = np.linspace(0, 2 * np.pi, 200)
r95 = np.sqrt(stats.chi2.ppf(0.95, 2))     # 2 boyutlu Gauss için %95 elipsi
elips = beta_g[1:3, None] + V @ (np.sqrt(lam)[:, None] * r95 * np.vstack([np.cos(tt), np.sin(tt)]))
ax[0].plot(elips[0], elips[1], color="#d0701c", lw=2, label="kuram σ²(XᵀX)⁻¹, %95 elips")
ax[0].set_xlabel("β̂₁")
ax[0].set_ylabel("β̂₂")
ax[0].legend(fontsize=8, loc="upper right")
ax[1].hist(T[1], bins=80, density=True, color="#2a6fb0", alpha=0.6, label="benzetim t (β₁)")
g = np.linspace(-5, 5, 300)
ax[1].plot(g, stats.t.pdf(g, N - p), color="#d0701c", lw=2, label=f"t dağılımı, {N - p} sd")
ax[1].axvline(-qt, color="#444", ls="--", lw=1)
ax[1].axvline(qt, color="#444", ls="--", lw=1)
ax[1].set_xlabel("(β̂₁ − β₁) / se")
ax[1].legend(fontsize=8)
fig.tight_layout()
fig.savefig(CIKTI / "0001_benzetim_kovaryans.png", dpi=130)
plt.close(fig)
print("\nPNG:", "0001_artik_cizimleri.png", "0001_benzetim_kovaryans.png")
