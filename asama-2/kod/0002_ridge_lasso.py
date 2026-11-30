"""Ders 0002 — Ridge, lasso ve elastic net.

Bölümler:
  1. Elle örnek: ridge (kapalı biçim ve SVD), lasso ve elastic net koordinat inişi
  2. Koordinat inişi ile lasso ve elastic net; sklearn Lasso / ElasticNet ile katsayı farkı
  3. lambda_max = ||X^T y||_inf / N denetimi
  4. Düzenlileştirme yolu (warm start) ve grafiği
  5. Ridge: SVD yazımı, df(lambda) = tr(H), sklearn Ridge
  6. Ridge yanlılık ve varyansı: benzetim ile kapalı biçim
  7. Sabit terim ve standartlaştırma
  8. İlişkili öznitelikler: lasso'nun keyfî seçimi, elastic net'in gruplama etkisi
  9. 10 katlı çapraz doğrulama ve tek standart hata kuralı
Ölçek: lasso ve elastic net (1/2N)||y - X b||^2 + lam*rho*||b||_1 + lam*(1-rho)/2*||b||^2
(sklearn Lasso / ElasticNet ile aynı). Ridge ||y - X b||^2 + lam*||b||^2 (sklearn Ridge ile aynı).
Yalnız CPU, yaklaşık 10 saniye. Tohum sabit.
"""
from pathlib import Path
import warnings

import matplotlib
matplotlib.use("Agg")                      # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import ElasticNet, Lasso, Ridge

CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
rng = np.random.default_rng(0)             # tohum sabit
np.set_printoptions(precision=6, suppress=True)
warnings.filterwarnings("ignore", category=UserWarning)   # sklearn'ün küçük tol uyarıları


def yumusak_esik(z, g):
    """S(z, g) = sign(z) * max(|z| - g, 0)."""
    return np.sign(z) * max(abs(z) - g, 0.0)


def koordinat_inisi(X, y, lam, rho=1.0, beta=None, tol=1e-13, max_dongu=200_000, iz=False):
    """(1/2N)||y - Xb||^2 + lam*rho*||b||_1 + lam*(1-rho)/2*||b||^2 için koordinat inişi.

    X ve y ortalanmış varsayılır (sabit terim ayrı: b0 = ortalama(y)).
    Döndürür: beta, döngü sayısı (iz=True ise her döngü sonundaki beta listesi de).
    """
    N, p = X.shape
    a = (X ** 2).sum(axis=0) / N                   # a_j = (1/N) ||x_j||^2
    beta = np.zeros(p) if beta is None else beta.copy()
    r = y - X @ beta                               # artık
    gecmis = []
    for dongu in range(1, max_dongu + 1):
        en_buyuk = 0.0
        for j in range(p):
            eski = beta[j]
            z = X[:, j] @ r / N + a[j] * eski      # kısmi artığın x_j üzerine EKK katsayısı (x a_j)
            yeni = yumusak_esik(z, lam * rho) / (a[j] + lam * (1 - rho))
            if yeni != eski:
                r -= X[:, j] * (yeni - eski)       # artık güncellemesi: O(N)
                beta[j] = yeni
            en_buyuk = max(en_buyuk, abs(yeni - eski))
        if iz:
            gecmis.append(beta.copy())
        if en_buyuk < tol:
            break
    return (beta, dongu, gecmis) if iz else (beta, dongu)


def standartlastir(X, ort=None, ss=None):
    """Sütunları ortala ve (1/N) sum x^2 = 1 olacak biçimde ölçekle (ddof=0)."""
    if ort is None:
        ort, ss = X.mean(axis=0), X.std(axis=0)
    return (X - ort) / ss, ort, ss


def ridge_kapali(X, y, lam):
    """(X^T X + lam I)^{-1} X^T y (np.linalg.solve ile; ters alınmaz)."""
    p = X.shape[1]
    return np.linalg.solve(X.T @ X + lam * np.eye(p), X.T @ y)


# ---------------------------------------------------------------------------
print("=== 1. Elle örnek ===")
Xe = np.array([[1.0, 1.0], [1.0, 0.0], [-1.0, 0.0], [-1.0, -1.0]])
ye = np.array([3.0, 2.0, -1.0, -4.0])
print("X^T X =", (Xe.T @ Xe).tolist(), " X^T y =", (Xe.T @ ye).tolist())
print("EKK          :", np.linalg.solve(Xe.T @ Xe, Xe.T @ ye))
print("ridge lam=2  :", ridge_kapali(Xe, ye, 2.0))
U, d, Vt = np.linalg.svd(Xe, full_matrices=False)
carpan = d ** 2 / (d ** 2 + 2.0)
print("d^2          :", d ** 2, " çarpan d^2/(d^2+2):", carpan, " df(2) =", round(carpan.sum(), 12))
b_svd = Vt.T @ (d / (d ** 2 + 2.0) * (U.T @ ye))   # beta = V diag(d/(d^2+lam)) U^T y
print("ridge SVD    :", b_svd)
beta_gercek = np.array([1.5, 2.0])
A = np.linalg.inv(Xe.T @ Xe + 2.0 * np.eye(2))
print("yanlılık     :", -2.0 * A @ beta_gercek)
print("kovaryans    :", (A @ Xe.T @ Xe @ A).tolist(), "(sigma^2 = 1)")
print("EKK kovaryans izi:", np.trace(np.linalg.inv(Xe.T @ Xe)))
print("lambda_max   :", np.max(np.abs(Xe.T @ ye)) / 4)
b, n, gecmis = koordinat_inisi(Xe, ye, 0.5, iz=True)
for t, g in enumerate(gecmis[:4], 1):
    print(f"  lasso lam=0.5 döngü {t}: {g}")
print(f"lasso lam=0.5 sonuç: {b} ({n} döngü)")
print("sklearn Lasso:", Lasso(alpha=0.5, tol=1e-12, max_iter=10**6).fit(Xe, ye).coef_)
print("lasso lam=1  :", koordinat_inisi(Xe, ye, 1.0)[0])
b_en = koordinat_inisi(Xe, ye, 0.5, rho=0.5)[0]
print("EN lam=0.5 rho=0.5:", b_en)
print("sklearn ElasticNet:", ElasticNet(alpha=0.5, l1_ratio=0.5, tol=1e-12, max_iter=10**6).fit(Xe, ye).coef_)

# ---------------------------------------------------------------------------
print("\n=== 2. Koordinat inişi ve sklearn ===")
N, p = 200, 20
kor = 0.5 ** np.abs(np.subtract.outer(np.arange(p), np.arange(p)))   # Cov_jk = 0.5^|j-k|
L = np.linalg.cholesky(kor)
beta_dogru = np.zeros(p)
beta_dogru[:6] = [3.0, -2.0, 1.5, 0.0, 1.0, -1.0]                    # 5 sıfırdan farklı
sigma = 1.0


def veri_uret(n):
    X = rng.normal(size=(n, p)) @ L.T
    return X, X @ beta_dogru + sigma * rng.normal(size=n)


X_ham, y_ham = veri_uret(N)
X, ort, ss = standartlastir(X_ham)
y_ort = y_ham.mean()
y = y_ham - y_ort
print("sütun ortalaması en büyük |.|:", f"{np.abs(X.mean(0)).max():.1e}",
      " (1/N) sum x^2:", f"{(X ** 2).mean(0).min():.6f}..{(X ** 2).mean(0).max():.6f}")
en_buyuk_fark = 0.0
for lam in [0.5, 0.1, 0.02]:
    for rho in [1.0, 0.5, 0.2]:
        b_cd, n = koordinat_inisi(X, y, lam, rho)
        if rho == 1.0:
            m = Lasso(alpha=lam, tol=1e-12, max_iter=10**6)
        else:
            m = ElasticNet(alpha=lam, l1_ratio=rho, tol=1e-12, max_iter=10**6)
        m.fit(X, y_ham)                             # sabit terimi sklearn bulur
        fark = np.abs(b_cd - m.coef_).max()
        en_buyuk_fark = max(en_buyuk_fark, fark)
        print(f"lam={lam:<5} rho={rho:<4} döngü={n:<4} sıfır olmayan={np.sum(b_cd != 0):>2}"
              f"  max|b_cd - b_sk|={fark:.2e}  sabit terim farkı={abs(m.intercept_ - y_ort):.1e}")
print(f"En büyük katsayı farkı {en_buyuk_fark:.2e} < 1e-4: {en_buyuk_fark < 1e-4}")

# ---------------------------------------------------------------------------
print("\n=== 3. lambda_max ===")
lam_max = np.max(np.abs(X.T @ y)) / N
j_ilk = np.argmax(np.abs(X.T @ y))
print(f"lambda_max = ||X^T y||_inf / N = {lam_max:.6f} (öznitelik {j_ilk})")
for c in [1.001, 1.0, 0.999]:
    b_cd = koordinat_inisi(X, y, c * lam_max)[0]
    b_sk = Lasso(alpha=c * lam_max, tol=1e-12, max_iter=10**6).fit(X, y_ham).coef_
    print(f"lam = {c} * lambda_max: sıfır olmayan (CD) = {np.flatnonzero(b_cd).tolist()},"
          f" (sklearn) = {np.flatnonzero(b_sk).tolist()}, max|b| (CD) = {np.abs(b_cd).max():.1e}")
lam_max_en = lam_max / 0.5
b_cd = koordinat_inisi(X, y, 0.999 * lam_max_en, rho=0.5)[0]
print(f"elastic net rho=0.5: lambda_max = {lam_max_en:.6f}; 0.999 katında sıfır olmayan = "
      f"{np.flatnonzero(b_cd).tolist()}; 1.001 katında = "
      f"{np.flatnonzero(koordinat_inisi(X, y, 1.001 * lam_max_en, rho=0.5)[0]).tolist()}")

# ---------------------------------------------------------------------------
print("\n=== 4. Düzenlileştirme yolu ===")
lamlar = lam_max * np.logspace(0, -3, 100)          # lambda_max'tan 1e-3 lambda_max'a
yol_l, yol_e = [], []
b_l, b_e = np.zeros(p), np.zeros(p)
toplam_dongu = 0
for lam in lamlar:
    b_l, n = koordinat_inisi(X, y, lam, beta=b_l)   # warm start: önceki çözümden başla
    toplam_dongu += n
    b_e, _ = koordinat_inisi(X, y, lam, rho=0.5, beta=b_e)
    yol_l.append(b_l.copy())
    yol_e.append(b_e.copy())
yol_l, yol_e = np.array(yol_l), np.array(yol_e)
soguk = sum(koordinat_inisi(X, y, lam)[1] for lam in lamlar)
print(f"100 lambda, warm start toplam döngü: {toplam_dongu}; soğuk başlangıç: {soguk}")
giris = [lamlar[np.argmax(yol_l[:, j] != 0)] / lam_max if np.any(yol_l[:, j] != 0) else np.nan
         for j in range(p)]
for j in np.argsort(-np.nan_to_num(giris, nan=0.0))[:7]:   # büyük lambda'da giren önce
    print(f"  öznitelik {j:>2} yola giriyor: lambda/lambda_max = {giris[j]:.3f}, gerçek beta = {beta_dogru[j]}")
print("en küçük lambda'da lasso:", yol_l[-1][:8], "...")
print("EKK (aynı ilk 8)        :", np.linalg.lstsq(X, y, rcond=None)[0][:8])

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
for k, (yol, ad) in enumerate([(yol_l, "lasso (ρ = 1)"), (yol_e, "elastic net (ρ = 0,5)")]):
    for j in range(p):
        renk = f"C{j}" if beta_dogru[j] != 0 else "0.65"
        ax[k].plot(lamlar / lam_max, yol[:, j], color=renk, lw=1.4 if beta_dogru[j] != 0 else 0.9)
    ax[k].set_xscale("log")
    ax[k].invert_xaxis()
    ax[k].set_xlabel("λ / λ_max (sağa doğru ceza azalır)")
    ax[k].set_title(ad)
    ax[k].axhline(0, color="k", lw=0.6)
    ax[k].grid(alpha=0.3)
ax[0].set_ylabel("katsayı β_j (standartlaştırılmış X)")
fig.tight_layout()
fig.savefig(CIKTI / "0002_duzenlilestirme_yolu.png", dpi=120)
plt.close(fig)

# ---------------------------------------------------------------------------
print("\n=== 5. Ridge: SVD, df ve sklearn ===")
U, d, Vt = np.linalg.svd(X, full_matrices=False)
print("d_j^2 en büyük / en küçük:", f"{d[0]**2:.2f} / {d[-1]**2:.2f}")
for lam in [1.0, 50.0, 1000.0]:
    b_k = ridge_kapali(X, y, lam)
    b_s = Vt.T @ (d / (d ** 2 + lam) * (U.T @ y))
    b_r = Ridge(alpha=lam).fit(X, y_ham).coef_      # sklearn Ridge: ||y - Xw||^2 + alpha ||w||^2
    H = X @ np.linalg.solve(X.T @ X + lam * np.eye(p), X.T)
    df = np.sum(d ** 2 / (d ** 2 + lam))
    print(f"lam={lam:<7} |kapalı-SVD|={np.abs(b_k - b_s).max():.1e} |kapalı-sklearn|={np.abs(b_k - b_r).max():.1e}"
          f"  df={df:.4f} tr(H)={np.trace(H):.4f}")

# ---------------------------------------------------------------------------
print("\n=== 6. Ridge yanlılık ve varyansı: benzetim ===")
Nb, pb, R = 50, 10, 20_000
korb = 0.9 ** np.abs(np.subtract.outer(np.arange(pb), np.arange(pb)))
Xb = standartlastir(rng.normal(size=(Nb, pb)) @ np.linalg.cholesky(korb).T)[0]   # X sabit
beta_b = rng.normal(size=pb)
Y = (Xb @ beta_b)[:, None] + sigma * rng.normal(size=(Nb, R))   # R bağımsız y, her sütun bir veri
Ub, db, Vbt = np.linalg.svd(Xb, full_matrices=False)
theta = Vbt @ beta_b                                             # beta'nın v_j koordinatları
print(f"d_j^2: en büyük {db[0]**2:.1f}, en küçük {db[-1]**2:.3f}; R = {R} benzetim")
lam_b = np.logspace(-2, 3, 26)
satir = []
for lam in np.concatenate([[0.0], lam_b]):
    A = np.linalg.inv(Xb.T @ Xb + lam * np.eye(pb))
    B = A @ Xb.T @ Y                                             # (pb x R) bütün kestirimler
    yan_k = -lam * A @ beta_b                                    # kapalı biçim yanlılık
    cov_k = sigma ** 2 * A @ Xb.T @ Xb @ A                       # kapalı biçim kovaryans
    yan2_s = np.sum((lam * theta / (db ** 2 + lam)) ** 2)        # SVD biçimi
    var_s = sigma ** 2 * np.sum(db ** 2 / (db ** 2 + lam) ** 2)
    ort_b = B.mean(axis=1)
    z = np.max(np.abs(ort_b - beta_b - yan_k) / np.sqrt(np.diag(cov_k) / R))   # standart hata biriminde
    var_b = np.trace(np.cov(B))
    satir.append((lam, np.sum(yan_k ** 2), np.trace(cov_k), np.sum((ort_b - beta_b) ** 2), var_b, z,
                  abs(np.sum(yan_k ** 2) - yan2_s), abs(np.trace(cov_k) - var_s)))
satir = np.array(satir)
print("   lam     yan^2(k)  var(k)    yan^2(b)  var(b)    MSE(k)   z_max")
for s in satir[[0, 1, 6, 11, 14, 16, 21, 26]]:
    print(f"{s[0]:8.2f}  {s[1]:8.4f}  {s[2]:8.4f}  {s[3]:8.4f}  {s[4]:8.4f}  {s[1]+s[2]:7.4f}  {s[5]:.2f}")
print(f"matris ve SVD biçimi en büyük farkı: yan^2 {satir[:, 6].max():.1e}, var {satir[:, 7].max():.1e}")
print(f"varyans izi en büyük göreli fark (benzetim/kapalı): {np.max(np.abs(satir[:, 4] / satir[:, 2] - 1)):.4f}")
print(f"yanlılık ölçüm farkı en büyük z (standart hata biriminde): {satir[:, 5].max():.2f}")
print(f"eşikler: göreli varyans farkı < 0.03: {np.max(np.abs(satir[:, 4] / satir[:, 2] - 1)) < 0.03};"
      f" z < 4: {satir[:, 5].max() < 4}")
mse = satir[:, 1] + satir[:, 2]
i_en = np.argmin(mse)
print(f"EKK (lam=0) MSE = {mse[0]:.4f}; en iyi ızgara lam = {satir[i_en, 0]:.3f}, MSE = {mse[i_en]:.4f}")

fig, ax = plt.subplots(figsize=(7, 4.2))
lx = satir[1:, 0]
ax.plot(lx, satir[1:, 1], "C1-", label="yanlılık² (kapalı biçim)")
ax.plot(lx, satir[1:, 2], "C0-", label="varyans izi (kapalı biçim)")
ax.plot(lx, mse[1:], "k-", label="MSE = yanlılık² + varyans")
ax.plot(lx, satir[1:, 3], "C1o", ms=4, label="yanlılık² (benzetim)")
ax.plot(lx, satir[1:, 4], "C0s", ms=4, label="varyans (benzetim)")
ax.axhline(mse[0], color="0.5", ls="--", lw=1, label="EKK MSE (λ = 0)")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("λ")
ax.set_ylabel("E||β̂_λ − β||² bileşenleri")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(CIKTI / "0002_ridge_yanlilik_varyans.png", dpi=120)
plt.close(fig)

# ---------------------------------------------------------------------------
print("\n=== 7. Sabit terim ve standartlaştırma ===")
Z = np.hstack([np.ones((N, 1)), X])                 # ilk sütun: sabit terim
lam = 50.0
for c in [0.0, 10.0]:
    ceza_hepsi = np.linalg.solve(Z.T @ Z + lam * np.eye(p + 1), Z.T @ (y_ham + c))
    ceza_yok = np.linalg.solve(Z.T @ Z + lam * np.diag([0.0] + [1.0] * p), Z.T @ (y_ham + c))
    if c == 0:
        t0_hepsi, t0_yok = Z @ ceza_hepsi, Z @ ceza_yok
    else:
        print(f"y'ye c = {c} eklenince tahmin ortalama kayması: sabit terim cezalı "
              f"{np.mean(Z @ ceza_hepsi - t0_hepsi):.4f}, cezasız {np.mean(Z @ ceza_yok - t0_yok):.4f}")
print(f"cezasız sabit terim = {ceza_yok[0]:.6f}, ortalama(y) + c = {y_ort + 10:.6f}")
X_birim = X_ham.copy()
X_birim[:, 4] /= 100.0                               # öznitelik 4: birim değişti (örn. cm -> m)
lam = 0.1
b_std = koordinat_inisi(X, y, lam)[0]
b_ham = koordinat_inisi(X_ham - X_ham.mean(0), y, lam)[0]
b_birim = koordinat_inisi(X_birim - X_birim.mean(0), y, lam)[0]
print(f"lasso lam={lam}, öznitelik 4 katsayısı: standartlaştırılmış {b_std[4]:.4f}, "
      f"ham {b_ham[4]:.4f}, birimi /100 ham {b_birim[4]:.4f}")
print(f"sıfır olmayan sayısı: standartlaştırılmış {np.sum(b_std != 0)}, ham {np.sum(b_ham != 0)}, "
      f"birimi /100 ham {np.sum(b_birim != 0)}")
b_std2 = koordinat_inisi(standartlastir(X_birim)[0], y, lam)[0]
print(f"birimi /100 veri standartlaştırılınca katsayı farkı: {np.abs(b_std2 - b_std).max():.1e}")

# ---------------------------------------------------------------------------
print("\n=== 8. İlişkili öznitelikler ===")
n8 = 100
x1 = rng.normal(size=n8)
x3 = rng.normal(size=n8)
y8 = 2 * x1 + x3 + 0.5 * rng.normal(size=n8)
Xi = standartlastir(np.column_stack([x1, x1, x3]))[0]   # iki özdeş sütun
y8 = y8 - y8.mean()
print("özdeş sütunlar [x1, x1, x3], lam = 0.1:")
print("  lasso CD sıra (0,1,2):", koordinat_inisi(Xi, y8, 0.1)[0])
print("  lasso CD sıra (1,0,2):", koordinat_inisi(Xi[:, [1, 0, 2]], y8, 0.1)[0][[1, 0, 2]])
print("  sklearn Lasso        :", Lasso(alpha=0.1, tol=1e-12, max_iter=10**6).fit(Xi, y8).coef_)
print("  elastic net rho=0.5  :", koordinat_inisi(Xi, y8, 0.1, rho=0.5)[0])
x2 = x1 + 0.15 * rng.normal(size=n8)                 # çok ilişkili ama özdeş değil
Xk = standartlastir(np.column_stack([x1, x2, x3]))[0]
c12 = Xk[:, 0] @ Xk[:, 1] / n8
print(f"ilişkili sütunlar, örnek korelasyonu c = {c12:.4f}:")
print("  lasso lam=0.1        :", koordinat_inisi(Xk, y8, 0.1)[0])
for rho in [0.5, 0.2]:
    lam = 0.1
    b = koordinat_inisi(Xk, y8, lam, rho=rho)[0]
    l2 = lam * (1 - rho)
    sinir = np.linalg.norm(y8) / np.sqrt(n8) * np.sqrt(2 * (1 - c12)) / l2
    print(f"  EN rho={rho}: {b}  |b1-b2| = {abs(b[0]-b[1]):.4f} <= sınır {sinir:.4f}: {abs(b[0]-b[1]) <= sinir}")
for ad, rho in [("lasso", 1.0), ("EN 0.5", 0.5)]:
    secim = []
    for _ in range(200):
        i = rng.choice(n8, size=n8, replace=True)
        Xs = standartlastir(Xk[i])[0]
        b = koordinat_inisi(Xs, y8[i] - y8[i].mean(), 0.1, rho=rho)[0]
        secim.append((b[0] != 0, b[1] != 0, abs(b[0] - b[1])))
    secim = np.array(secim)
    print(f"  200 bootstrap, {ad}: ikisi de seçili oranı {np.mean(secim[:, 0] * secim[:, 1]):.2f},"
          f" yalnız biri {np.mean(secim[:, 0] != secim[:, 1]):.2f}, ortalama |b1-b2| {secim[:, 2].mean():.3f}")

# ---------------------------------------------------------------------------
print("\n=== 9. 10 katlı çapraz doğrulama ve tek standart hata kuralı ===")
K = 10
kat = rng.permutation(N) % K                          # her örneğe bir kat numarası
izgara = lam_max * np.logspace(0, -3, 60)
hata = np.zeros((K, len(izgara)))
for k in range(K):
    egit, dog = kat != k, kat == k
    Xe_k, o, s = standartlastir(X_ham[egit])          # ölçek yalnız eğitim katından
    Xd_k = (X_ham[dog] - o) / s
    ym = y_ham[egit].mean()
    b = np.zeros(p)
    for i, lam in enumerate(izgara):
        b = koordinat_inisi(Xe_k, y_ham[egit] - ym, lam, beta=b, tol=1e-10)[0]
        hata[k, i] = np.mean((y_ham[dog] - ym - Xd_k @ b) ** 2)
cv = hata.mean(axis=0)
se = hata.std(axis=0, ddof=1) / np.sqrt(K)
i_min = np.argmin(cv)
i_1se = np.min(np.flatnonzero(cv <= cv[i_min] + se[i_min]))   # en büyük lambda (ızgara azalan)
X_test, y_test = veri_uret(10_000)
Xt = (X_test - ort) / ss
for ad, i in [("lambda_min", i_min), ("lambda_1se", i_1se)]:
    b = koordinat_inisi(X, y, izgara[i])[0]
    test = np.mean((y_test - y_ort - Xt @ b) ** 2)
    print(f"{ad}: lam = {izgara[i]:.5f} (lam/lam_max = {izgara[i]/lam_max:.4f}), CV = {cv[i]:.4f} ± {se[i]:.4f},"
          f" sıfır olmayan = {np.sum(b != 0)}, test MSE = {test:.4f}")
print(f"eşik: CV_min + SE_min = {cv[i_min] + se[i_min]:.4f}; gürültü varyansı sigma^2 = {sigma**2}")

fig, ax = plt.subplots(figsize=(7, 4.2))
ax.errorbar(izgara / lam_max, cv, yerr=se, fmt="o", ms=3, color="C0", ecolor="0.6", capsize=2, label="10 katlı CV ± SE")
ax.axhline(cv[i_min] + se[i_min], color="C2", ls=":", lw=1, label="CV_min + SE_min")
ax.axvline(izgara[i_min] / lam_max, color="C3", ls="--", lw=1, label="λ_min")
ax.axvline(izgara[i_1se] / lam_max, color="C1", ls="--", lw=1, label="λ_1se")
ax.set_xscale("log")
ax.invert_xaxis()
ax.set_xlabel("λ / λ_max (sağa doğru ceza azalır)")
ax.set_ylabel("doğrulama MSE")
ax.set_yscale("log")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(CIKTI / "0002_capraz_dogrulama.png", dpi=120)
plt.close(fig)
print("\nPNG: 0002_duzenlilestirme_yolu.png, 0002_ridge_yanlilik_varyans.png, 0002_capraz_dogrulama.png")
