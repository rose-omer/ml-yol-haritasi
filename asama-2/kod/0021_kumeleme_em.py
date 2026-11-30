"""Ders 0021 — Kümeleme: k-means, GMM ve EM (kumeleme_em).

Bölümler:
  1. Elle örnek (1B, N = 5): Lloyd adımları ve J; GMM için bir EM adımı, sorumluluklar,
     ln p ve ELBO; tek ve tam bağlantılı birleştirme yükseklikleri (scipy ile)
  2. Veri: iki uzun ve bir yuvarlak Gauss kümesi (N = 600)
  3. k-means++ ve Lloyd sıfırdan; her yarım adımda J'nin artmadığını assert;
     aynı başlangıçla sklearn KMeans ile karşılaştırma
  4. Yerel minimum: 8 kümeli veride 200 tohum, rastgele ilklendirme ile k-means++
  5. GMM için EM sıfırdan; her yinelemede ln p'nin azalmadığını assert;
     aynı başlangıçla sklearn GaussianMixture ile log-olabilirlik karşılaştırması
  6. ELBO ayrıştırması: ln p = L(q, teta) + KL(q || p(z|x)); E adımında KL = 0
  7. Sert limit: ortak eps*I kovaryanslı GMM'de eps -> 0 iken EM -> k-means
  8. Tekillik: bir bileşen tek noktaya çökerken ln p -> sonsuz; reg_covar ile sınır
  9. Küme sayısı: BIC (sıfırdan ve sklearn) ve siluet (sıfırdan ve sklearn)
 10. DBSCAN (çekirdek nokta denetimi) ve hiyerarşik kümeleme: iki ay verisi, ARI
Yalnız CPU, tohum sabit. Grafikler PNG (kod/cikti/0021_*.png).
"""
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np
from scipy import linalg, special
from scipy.cluster.hierarchy import linkage
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.datasets import make_moons
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture

CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
np.set_printoptions(precision=6, suppress=True)
warnings.filterwarnings("ignore", category=ConvergenceWarning)   # tol=0 ile bilerek tam T adım
BASLA = time.perf_counter()


# ---------------------------------------------------------------- k-means (PRML 9.1-9.4)
def kare_uzaklik(X, M):
    """||x_n - mu_k||^2 matrisi, (N, K). Fark doğrudan alınır."""
    return ((X[:, None, :] - M[None, :, :]) ** 2).sum(-1)


def kmeanspp(X, K, rng):
    """k-means++: ilk merkez düzgün, sonrakiler D(x)^2 ile orantılı olasılıkla (PML1 21.18-21.19)."""
    N = len(X)
    merkez = [X[rng.integers(N)]]
    for _ in range(1, K):
        D2 = kare_uzaklik(X, np.array(merkez)).min(1)     # en yakın merkeze kare uzaklık
        merkez.append(X[rng.choice(N, p=D2 / D2.sum())])
    return np.array(merkez)


def lloyd(X, M, en_cok=300):
    """Lloyd algoritması. Her yarım adımdan sonra J'yi kaydeder ve artmadığını denetler."""
    N = len(X)
    J_iz, etiket = [], None
    for t in range(1, en_cok + 1):
        D2 = kare_uzaklik(X, M)
        yeni = D2.argmin(1)                               # E adımı (9.2); eşitlikte küçük indeks
        J_e = D2[np.arange(N), yeni].sum()
        if J_iz:
            assert J_e <= J_iz[-1] + 1e-9, "E adımında J arttı"
        J_iz.append(J_e)
        if etiket is not None and np.array_equal(yeni, etiket):
            return M, etiket, J_iz, t                     # atama değişmedi: dur
        etiket = yeni
        M = np.array([X[etiket == k].mean(0) if np.any(etiket == k) else M[k]
                      for k in range(len(M))])            # M adımı (9.4); boş kümede merkez kalır
        J_m = ((X - M[etiket]) ** 2).sum()
        assert J_m <= J_iz[-1] + 1e-9, "M adımında J arttı"
        J_iz.append(J_m)
    return M, etiket, J_iz, en_cok


# ---------------------------------------------------------------- GMM ve EM (PRML 9.23-9.28)
def log_gauss(X, mu, S):
    """ln N(x_n | mu, S) her satır için; Cholesky ile (|S| ve S^-1 kurulmaz)."""
    D = X.shape[1]
    L = np.linalg.cholesky(S)
    z = linalg.solve_triangular(L, (X - mu).T, lower=True)          # L z = x - mu
    return -0.5 * (z ** 2).sum(0) - np.log(np.diag(L)).sum() - 0.5 * D * np.log(2 * np.pi)


def log_ortak(X, pi, mu, S):
    """ln pi_k + ln N(x_n | mu_k, S_k), (N, K) matrisi."""
    return np.column_stack([np.log(pi[k]) + log_gauss(X, mu[k], S[k]) for k in range(len(pi))])


def e_adimi(X, pi, mu, S):
    """Sorumluluklar (9.23) ve ln p(X | teta) (9.28); log-sum-exp ile."""
    a = log_ortak(X, pi, mu, S)
    lse = special.logsumexp(a, axis=1)                    # ln sum_k pi_k N(x_n | ...)
    return np.exp(a - lse[:, None]), lse.sum()


def m_adimi(X, gamma, reg=0.0):
    """(9.24)-(9.27). reg > 0 ise kovaryansın köşegenine eklenir (sklearn reg_covar)."""
    Nk = gamma.sum(0)                                     # (9.27) etkin örnek sayısı
    pi = Nk / len(X)                                      # (9.26)
    mu = gamma.T @ X / Nk[:, None]                        # (9.24)
    S = []
    for k in range(len(Nk)):
        F = X - mu[k]
        S.append((gamma[:, k, None] * F).T @ F / Nk[k] + reg * np.eye(X.shape[1]))   # (9.25)
    return pi, mu, np.array(S)


def gmm_em(X, pi, mu, S, T, reg=0.0, denetle=True):
    """T tam EM yinelemesi. iz[t]: t. M adımından sonraki ln p (iz[0]: başlangıç)."""
    gamma, ll = e_adimi(X, pi, mu, S)
    iz = [ll]
    for _ in range(T):
        pi, mu, S = m_adimi(X, gamma, reg)
        gamma, ll = e_adimi(X, pi, mu, S)
        if denetle:
            assert ll >= iz[-1] - 1e-8, f"ln p azaldı: {iz[-1]} -> {ll}"
        iz.append(ll)
    return pi, mu, S, gamma, np.array(iz)


def elbo(X, q, pi, mu, S):
    """L(q, teta) = sum_n sum_k q_nk [ln pi_k N(x_n|...) - ln q_nk]  (PRML 9.71)."""
    a = log_ortak(X, pi, mu, S)
    qlnq = np.where(q > 0, q * np.log(np.where(q > 0, q, 1.0)), 0.0)
    return (q * a).sum() - qlnq.sum()


def kl_posterior(X, q, pi, mu, S):
    """KL(q || p(Z|X, teta)) = sum_n sum_k q_nk ln(q_nk / gamma_nk)  (PRML 9.72)."""
    gamma, _ = e_adimi(X, pi, mu, S)
    m = q > 0
    return (q[m] * (np.log(q[m]) - np.log(gamma[m]))).sum()


def parametre_sayisi(K, D):
    """Tam kovaryanslı GMM: (K-1) karışım + K D ortalama + K D(D+1)/2 kovaryans."""
    return (K - 1) + K * D + K * D * (D + 1) // 2


def siluet(X, etiket):
    """Ortalama siluet: s_i = (b_i - a_i) / max(a_i, b_i). Tek elemanlı kümede s_i = 0 (sklearn kuralı)."""
    D = np.sqrt(kare_uzaklik(X, X))
    kumeler = np.unique(etiket)
    s = np.zeros(len(X))
    for i in range(len(X)):
        kendi = etiket == etiket[i]
        n_kendi = kendi.sum()
        if n_kendi == 1:
            continue
        a = D[i, kendi].sum() / (n_kendi - 1)             # kendisi hariç ortalama
        b = min(D[i, etiket == c].mean() for c in kumeler if c != etiket[i])
        s[i] = (b - a) / max(a, b)
    return s.mean()


# ---------------------------------------------------------------- 1
print("=== 1. Elle örnek: x = (0, 1, 3, 6, 7) ===")
x1 = np.array([[0.0], [1.0], [3.0], [6.0], [7.0]])
M, et, J_iz, t = lloyd(x1, np.array([[0.0], [1.0]]))
print("Lloyd, başlangıç mu = (0, 1)")
print("  J yarım adımlar (E, M, E, M, ...):", np.round(J_iz, 6))
print("  son merkezler:", M.ravel(), " atama:", et, " E adımı sayısı:", t)

pi0 = np.array([0.5, 0.5]); mu0 = np.array([[1.0], [6.0]]); S0 = np.array([[[1.0]], [[1.0]]])
g0, ll0 = e_adimi(x1, pi0, mu0, S0)
print("GMM başlangıç: pi = (0.5, 0.5), mu = (1, 6), sigma^2 = (1, 1)")
print("  ln pi_k + ln N(x_n | mu_k, 1):\n", log_ortak(x1, pi0, mu0, S0))
print("  sorumluluk gamma_n1:", g0[:, 0])
print(f"  ln p(X | teta_eski) = {ll0:.6f}")
pi1, mu1, S1 = m_adimi(x1, g0)
print("  M adımı: N_k =", g0.sum(0), " pi =", pi1, " mu =", mu1.ravel(), " sigma^2 =", S1.ravel())
_, ll1 = e_adimi(x1, pi1, mu1, S1)
L_eski = elbo(x1, g0, pi0, mu0, S0)
L_yeni = elbo(x1, g0, pi1, mu1, S1)
KL_yeni = kl_posterior(x1, g0, pi1, mu1, S1)
print(f"  L(q, teta_eski) = {L_eski:.6f}  (= ln p eski; KL = {kl_posterior(x1, g0, pi0, mu0, S0):.2e})")
print(f"  L(q, teta_yeni) = {L_yeni:.6f}  KL(q || p(Z|X, teta_yeni)) = {KL_yeni:.6f}")
print(f"  ln p(X | teta_yeni) = {ll1:.6f} = L + KL = {L_yeni + KL_yeni:.6f}")
print(f"  artış: ELBO {L_yeni - L_eski:.6f}, ln p {ll1 - ll0:.6f}")
for yontem in ["single", "complete", "average"]:
    Z = linkage(x1, method=yontem)                       # 1B öklid uzaklığı
    print(f"  {yontem:8s} birleştirme yükseklikleri:", np.round(Z[:, 2], 4))

# ---------------------------------------------------------------- 2
print("\n=== 2. Veri: üç Gauss kümesi ===")
rng = np.random.default_rng(0)
gercek_mu = np.array([[0.0, 0.0], [0.0, 3.0], [6.0, 5.0]])
gercek_S = np.array([[[4.0, 0.0], [0.0, 0.15]],
                     [[4.0, 0.0], [0.0, 0.15]],
                     [[0.6, 0.3], [0.3, 0.6]]])
X = np.vstack([rng.multivariate_normal(gercek_mu[k], gercek_S[k], 200) for k in range(3)])
y_gercek = np.repeat(np.arange(3), 200)
N, D = X.shape
print(f"N = {N}, D = {D}; küme başına 200 nokta; ilk iki küme yatayda uzun (varyans 4 ve 0,15)")

# ---------------------------------------------------------------- 3
print("\n=== 3. k-means++ ve Lloyd sıfırdan; sklearn KMeans ===")
M0 = kmeanspp(X, 3, np.random.default_rng(1))
M_km, et_km, J_km, t_km = lloyd(X, M0)
artis = np.diff(J_km).max()
print(f"E adımı sayısı: {t_km}; yarım adım sayısı: {len(J_km)}; J ilk {J_km[0]:.4f}, son {J_km[-1]:.4f}")
print(f"J'nin en büyük ardışık değişimi (<= 0 olmalı): {artis:.3e}  assert geçti")
sk = KMeans(n_clusters=3, init=M0, n_init=1, algorithm="lloyd", tol=0.0, max_iter=300).fit(X)
eslesme = [np.argmin(((sk.cluster_centers_ - m) ** 2).sum(1)) for m in M_km]
print(f"sklearn inertia_ = {sk.inertia_:.6f}, bizim J = {J_km[-1]:.6f}, fark = {abs(sk.inertia_ - J_km[-1]):.2e}")
print(f"merkez farkı en çok = {np.abs(sk.cluster_centers_[eslesme] - M_km).max():.2e}")
print(f"ARI(k-means, gerçek) = {adjusted_rand_score(y_gercek, et_km):.4f}")

# ---------------------------------------------------------------- 4
print("\n=== 4. Yerel minimum: rastgele ilklendirme ile k-means++ (200 tohum) ===")
izgara = np.array([[i, j] for i in range(4) for j in range(2)], dtype=float) * 4.0
X8 = np.vstack([c + 0.6 * np.random.default_rng(100 + i).standard_normal((50, 2))
                for i, c in enumerate(izgara)])
J_rast, J_pp = [], []
for tohum in range(200):
    r = np.random.default_rng(tohum)
    J_rast.append(lloyd(X8, X8[r.choice(len(X8), 8, replace=False)])[2][-1])
    J_pp.append(lloyd(X8, kmeanspp(X8, 8, r))[2][-1])
J_rast, J_pp = np.array(J_rast), np.array(J_pp)
J_eniyi = min(J_rast.min(), J_pp.min())
for ad, Jd in [("rastgele", J_rast), ("k-means++", J_pp)]:
    oran = np.mean(Jd <= J_eniyi * (1 + 1e-9))
    print(f"{ad:10s}: en iyi J'ye ulaşma oranı {oran:.3f}; ortanca J {np.median(Jd):.1f}; en kötü J {Jd.max():.1f}")
print(f"en iyi J = {J_eniyi:.2f}")

# ---------------------------------------------------------------- 5
print("\n=== 5. GMM için EM sıfırdan; sklearn GaussianMixture ===")
T = 200
pi_b = np.full(3, 1 / 3)
S_b = np.array([np.cov(X.T, bias=True)] * 3)             # bütün verinin kovaryansı, üç bileşene
baslangic = []
for tohum in range(1, 6):
    mu_b = kmeanspp(X, 3, np.random.default_rng(tohum))   # k-means++ merkezleri (tohum 1 = M0)
    sonuc = gmm_em(X, pi_b, mu_b, S_b, T)                 # assert her yinelemede çalışır
    iz = sonuc[4]
    print(f"başlangıç {tohum}: ln p {iz[0]:.3f} -> 1. yineleme {iz[1]:.3f} -> {T}. yineleme {iz[-1]:.3f}; "
          f"en küçük ardışık fark {np.diff(iz).min():.2e}; ARI {adjusted_rand_score(y_gercek, sonuc[3].argmax(1)):.3f}")
    baslangic.append((iz[-1], mu_b, sonuc))
ll_en, mu_b, (pi_e, mu_e, S_e, g_e, iz) = max(baslangic, key=lambda u: u[0])
print("assert geçti: 5 başlangıç x 200 yinelemede ln p, 1e-8 yuvarlama payı dışında hiç azalmadı")
sk_g = GaussianMixture(3, covariance_type="full", reg_covar=0.0, max_iter=T, tol=0.0,
                       weights_init=pi_b, means_init=mu_b,
                       precisions_init=np.linalg.inv(S_b)).fit(X)
ll_sk = sk_g.score(X) * N                                 # score: örnek başına ortalama
print(f"en iyi başlangıç: sklearn score(X) * N = {ll_sk:.6f}; bizim ln p = {iz[-1]:.6f}; "
      f"fark = {abs(ll_sk - iz[-1]):.2e}")
print(f"sklearn n_iter_ = {sk_g.n_iter_}; ortalama farkı en çok = {np.abs(sk_g.means_ - mu_e).max():.2e}")
print("pi =", pi_e, "\nmu =\n", mu_e)
print("(0, 0) yakınındaki bileşenin Sigma'sı =\n", S_e[np.argmin((mu_e ** 2).sum(1))])
iz_r = gmm_em(X, pi_b, mu_b, S_b, T, reg=1e-6)[4]
print(f"reg = 1e-6 ile son ln p = {iz_r[-1]:.6f}; en küçük ardışık fark {np.diff(iz_r).min():.2e}")

# ---------------------------------------------------------------- 6
print("\n=== 6. ELBO ayrıştırması ===")
q_rast = np.random.default_rng(2).dirichlet(np.ones(3), size=N)
_, lp = e_adimi(X, pi_e, mu_e, S_e)
L_q = elbo(X, q_rast, pi_e, mu_e, S_e)
KL_q = kl_posterior(X, q_rast, pi_e, mu_e, S_e)
print(f"rastgele q: L = {L_q:.6f}, KL = {KL_q:.6f}, L + KL = {L_q + KL_q:.6f}, ln p = {lp:.6f}")
print(f"  fark = {abs(L_q + KL_q - lp):.2e}")
L_g = elbo(X, g_e, pi_e, mu_e, S_e)
print(f"q = gamma: L = {L_g:.6f}, KL = {kl_posterior(X, g_e, pi_e, mu_e, S_e):.2e}")

# ---------------------------------------------------------------- 7
print("\n=== 7. Sert limit: Sigma_k = eps I sabit ===")
for eps in [1.0, 0.1, 0.01, 0.001, 0.0001]:
    mu_s = M0.copy()
    pi_s = np.full(3, 1 / 3)
    S_s = np.array([eps * np.eye(2)] * 3)
    for _ in range(300):
        g_s, _ = e_adimi(X, pi_s, mu_s, S_s)
        Nk = g_s.sum(0)
        pi_s, mu_s = Nk / N, g_s.T @ X / Nk[:, None]      # yalnız pi ve mu güncellenir
    g_s, _ = e_adimi(X, pi_s, mu_s, S_s)
    r = np.eye(3)[kare_uzaklik(X, mu_s).argmin(1)]        # en yakın merkeze sert atama (9.2)
    print(f"eps = {eps:<6}: max |gamma - r| = {np.abs(g_s - r).max():.3e}; "
          f"merkezlerin k-means'ten uzaklığı = {np.abs(mu_s - M_km).max():.3e}")

# ---------------------------------------------------------------- 8
print("\n=== 8. Tekillik ===")
var_x = x1.var()                                          # elle örnek verisinin varyansı
print(f"elle örnek: bileşen 1 = N(3.4, {var_x:.2f}), bileşen 2 = N(6, sigma^2) (mu_2 = x_4), pi = (0.5, 0.5)")
for s in [1.0, 0.1, 0.01, 1e-3, 1e-6]:
    _, l_t = e_adimi(x1, np.array([0.5, 0.5]), np.array([[3.4], [6.0]]),
                     np.array([[[var_x]], [[s ** 2]]]))
    print(f"  sigma_2 = {s:<6}: ln p = {l_t:.4f}")
X_ayk = np.vstack([X, [[12.0, -6.0]]])                    # tek bir aykırı nokta
ana = np.argsort((mu_e ** 2).sum(1))[:2]                  # (0, 0) ve (0, 3) yakınındaki iki bileşen
pi_c = np.array([0.5, 0.49, 0.01])
mu_c = np.vstack([mu_e[ana], [[12.0, -6.0]]])
S_c = np.array([S_e[ana[0]], S_e[ana[1]], 0.5 * np.eye(2)])
for reg in [0.0, 1e-6, 1e-2]:
    gamma, ll = e_adimi(X_ayk, pi_c, mu_c, S_c)
    satir = [f"0: {ll:.2f}"]
    for t in range(1, 31):
        try:
            p_, m_, S_ = m_adimi(X_ayk, gamma, reg)
            gamma, ll = e_adimi(X_ayk, p_, m_, S_)
        except np.linalg.LinAlgError:
            satir.append(f"{t}: Cholesky hatası (det Sigma_3 = {np.linalg.det(S_[2]):.1e})")
            break
        if t in (1, 2, 3, 30):
            satir.append(f"{t}: {ll:.2f} (N_3 = {gamma[:, 2].sum():.4f}, det Sigma_3 = {np.linalg.det(S_[2]):.1e})")
    print(f"reg = {reg:<6} ln p yinelemede ->", " | ".join(satir))
try:
    GaussianMixture(3, reg_covar=0.0, max_iter=30, weights_init=pi_c,
                    means_init=mu_c, precisions_init=np.linalg.inv(S_c)).fit(X_ayk)
    print("sklearn reg_covar=0: hata yok")
except ValueError as hata:
    print("sklearn reg_covar=0: ValueError:", str(hata)[:95], "...")

# ---------------------------------------------------------------- 9
print("\n=== 9. Küme sayısı: BIC ve siluet ===")
print(" K | p  | BIC (bizim)   | BIC (sklearn) | siluet k-means (bizim / sklearn) | siluet GMM")
bic_l, sil_km, sil_gm = [], [], []
for K in range(1, 8):
    gm = GaussianMixture(K, covariance_type="full", n_init=5, random_state=0).fit(X)
    _, llK = e_adimi(X, gm.weights_, gm.means_, gm.covariances_)
    p = parametre_sayisi(K, D)
    bic_biz = -2 * llK + p * np.log(N)                    # PML1 (5.60)
    bic_l.append(bic_biz)
    if K == 1:
        print(f" {K} | {p:2d} | {bic_biz:12.3f} | {gm.bic(X):12.3f} |  -                               |  -")
        sil_km.append(np.nan); sil_gm.append(np.nan)
        continue
    km = KMeans(K, n_init=10, random_state=0).fit(X)
    s_biz, s_sk = siluet(X, km.labels_), silhouette_score(X, km.labels_)
    s_gm = silhouette_score(X, gm.predict(X))
    sil_km.append(s_biz); sil_gm.append(s_gm)
    print(f" {K} | {p:2d} | {bic_biz:12.3f} | {gm.bic(X):12.3f} | {s_biz:.6f} / {s_sk:.6f}       | {s_gm:.4f}")
print(f"en küçük BIC: K = {int(np.argmin(bic_l)) + 1}; en büyük k-means siluet: K = {int(np.nanargmax(sil_km)) + 1}")

# ---------------------------------------------------------------- 10
print("\n=== 10. DBSCAN ve hiyerarşik kümeleme: iki ay ===")
Xm, ym = make_moons(400, noise=0.06, random_state=0)
G = np.random.default_rng(4).uniform([-1.5, -1.0], [2.5, 1.5], (20, 2))   # 20 düzgün gürültü noktası
Xd = np.vstack([Xm, G])
yd = np.r_[ym, -np.ones(20, dtype=int)]                   # gürültü noktalarının etiketi -1
ay = yd >= 0                                              # ARI yalnız ay noktalarında ölçülür
eps_d, ms = 0.15, 10
db = DBSCAN(eps=eps_d, min_samples=ms).fit(Xd)
Dm = np.sqrt(kare_uzaklik(Xd, Xd))
komsu = (Dm <= eps_d).sum(1)                              # kendisi dahil eps-komşu sayısı
cekirdek = komsu >= ms
gurultu_biz = ~cekirdek & ~(Dm[:, cekirdek] <= eps_d).any(1)   # hiçbir çekirdeğin eps-komşusu değil
print(f"N = {len(Xd)} (400 ay + 20 gürültü); eps = {eps_d}, min_samples = {ms}")
print(f"çekirdek nokta: bizim {cekirdek.sum()}, sklearn {len(db.core_sample_indices_)}; "
      f"aynı küme: {np.array_equal(np.flatnonzero(cekirdek), db.core_sample_indices_)}")
print(f"sınır nokta: {(~cekirdek & ~gurultu_biz).sum()}; gürültü (-1): bizim {gurultu_biz.sum()}, "
      f"sklearn {(db.labels_ == -1).sum()}; aynı küme: {np.array_equal(gurultu_biz, db.labels_ == -1)}")
print(f"gürültü sayılanların {(gurultu_biz & ~ay).sum()} tanesi eklenen gürültü; küme sayısı "
      f"{len(set(db.labels_) - {-1})}")
sonuc = {"k-means": KMeans(2, n_init=10, random_state=0).fit_predict(Xd),
         "GMM": GaussianMixture(2, n_init=5, random_state=0).fit(Xd).predict(Xd),
         "DBSCAN": db.labels_}
for bag in ["single", "complete", "average", "ward"]:
    sonuc[bag] = AgglomerativeClustering(2, linkage=bag).fit_predict(Xd)
for ad, et in sonuc.items():
    print(f"  {ad:9s} ARI (ay noktaları) = {adjusted_rand_score(ym, et[ay]):.4f}; küme boyları {np.bincount(et + 1)}")
et_temiz = AgglomerativeClustering(2, linkage="single").fit_predict(Xm)
print(f"  single, gürültüsüz iki ay: ARI = {adjusted_rand_score(ym, et_temiz):.4f}")
for e in [0.05, 0.1, 0.15, 0.3, 0.5]:
    lab = DBSCAN(eps=e, min_samples=ms).fit_predict(Xd)
    print(f"  eps = {e}: küme {len(set(lab) - {-1})}, gürültü {(lab == -1).sum()}, "
          f"ARI {adjusted_rand_score(ym, lab[ay]):.4f}")

# ---------------------------------------------------------------- şekiller
renk = np.array(["#1f5fbf", "#c2571a", "#1a7f37", "#7a3fb5"])


def elips(ax, m, S, c):
    w, V = np.linalg.eigh(S)
    t = np.linspace(0, 2 * np.pi, 100)
    e = (V @ np.diag(2 * np.sqrt(w)) @ np.vstack([np.cos(t), np.sin(t)])).T + m
    ax.plot(e[:, 0], e[:, 1], color=c, lw=1.5)


fig, ax = plt.subplots(1, 3, figsize=(13, 4), sharex=True, sharey=True)
ax[0].scatter(X[:, 0], X[:, 1], s=6, c=renk[y_gercek]); ax[0].set_title("gerçek kümeler")
ax[1].scatter(X[:, 0], X[:, 1], s=6, c=renk[et_km]); ax[1].plot(*M_km.T, "kx", ms=10, mew=2)
ax[1].set_title(f"k-means (ARI {adjusted_rand_score(y_gercek, et_km):.2f}".replace(".", ",") + ")")
ax[2].scatter(X[:, 0], X[:, 1], s=6, c=renk[g_e.argmax(1)])
for k in range(3):
    elips(ax[2], mu_e[k], S_e[k], "k")
ax[2].set_title(f"GMM, EM (ARI {adjusted_rand_score(y_gercek, g_e.argmax(1)):.2f}".replace(".", ",") + "); elips: 2 std")
for a in ax:
    a.set_aspect("equal")
fig.tight_layout(); fig.savefig(CIKTI / "0021_kmeans_gmm.png", dpi=110); plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
ax[0].plot(np.arange(len(J_km)) / 2, J_km, "o-", ms=3)
ax[0].set_xlabel("yineleme (yarım adım = 0,5)"); ax[0].set_ylabel("J"); ax[0].set_title("k-means: J hiç artmaz")
for i, (_, _, s_) in enumerate(baslangic):
    ax[1].plot(s_[4], lw=1.2, label=f"başlangıç {i + 1}")
ax[1].legend(fontsize=8); ax[1].set_xlabel("EM yinelemesi"); ax[1].set_ylabel("ln p(X | θ)")
ax[1].set_title("EM: ln p hiç azalmaz"); ax[1].set_xscale("symlog", linthresh=10)
fig.tight_layout(); fig.savefig(CIKTI / "0021_monotonluk.png", dpi=110); plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 3.6))
kutu = np.linspace(J_eniyi * 0.98, max(J_rast.max(), J_pp.max()) * 1.02, 40)
ax.hist(J_rast, kutu, alpha=0.6, label="rastgele ilklendirme")
ax.hist(J_pp, kutu, alpha=0.6, label="k-means++")
ax.axvline(J_eniyi, color="k", ls="--", lw=1); ax.set_xlabel("son J"); ax.set_ylabel("tohum sayısı")
ax.set_title("8 küme, 200 tohum: yerel minimumlar"); ax.legend()
fig.tight_layout(); fig.savefig(CIKTI / "0021_yerel_minimum.png", dpi=110); plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
ax[0].plot(range(1, 8), bic_l, "o-"); ax[0].set_xlabel("K"); ax[0].set_ylabel("BIC (küçük iyi)")
ax[0].set_title("GMM: BIC")
ax[1].plot(range(1, 8), sil_km, "o-", label="k-means"); ax[1].plot(range(1, 8), sil_gm, "s-", label="GMM")
ax[1].set_xlabel("K"); ax[1].set_ylabel("siluet (büyük iyi)"); ax[1].set_title("siluet"); ax[1].legend()
fig.tight_layout(); fig.savefig(CIKTI / "0021_k_secimi.png", dpi=110); plt.close(fig)

fig, ax = plt.subplots(2, 4, figsize=(13, 6), sharex=True, sharey=True)
ax = ax.ravel()
ax[0].scatter(Xd[:, 0], Xd[:, 1], s=5, c=np.where(yd < 0, "#999999", renk[np.clip(yd, 0, 3)]))
ax[0].set_title("gerçek (gri: eklenen gürültü)")
for a, (ad, et) in zip(ax[1:], sonuc.items()):
    c = np.where(et < 0, "#999999", renk[np.clip(et, 0, 3)])
    a.scatter(Xd[:, 0], Xd[:, 1], s=5, c=c)
    a.set_title(f"{ad} (ARI {adjusted_rand_score(ym, et[ay]):.2f}".replace(".", ",") + ")")
fig.tight_layout(); fig.savefig(CIKTI / "0021_dbscan_hiyerarsik.png", dpi=110); plt.close(fig)

print(f"\nsüre: {time.perf_counter() - BASLA:.1f} s")
