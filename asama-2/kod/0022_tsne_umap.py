"""Ders 0022 — t-SNE ve UMAP ile gömme görselleştirme (tsne_umap).

Bölümler:
  1. Elle örnek: 4 nokta, şaşkınlık 2; p_{j|i}, sigma_i, simetrik P, Student-t Q, KL;
     t-SNE gradyanı (TSNE (5)) sonlu farkla; kalabalık sorunu sayıları; UMAP kuvvetleri sonlu farkla
  2. PCA'nın İsviçre rulosunda başarısızlığı: PCA, t-SNE, UMAP; komşuluk koruma
  3. NumPy ile tam (Barnes-Hut'sız) t-SNE sıfırdan; sklearn TSNE(method="exact") ile P ve son KL karşılaştırması
     (load_digits); PCA ile 50 boyuta indirmenin P'ye etkisi
  4. UMAP: bulanık komşuluk grafı sıfırdan ve umap-learn grafı ile karşılaştırma; a, b; çapraz entropi
  5. Tarama ızgarası: şaşkınlık {5, 30, 100} ve n_neighbors {5, 15, 50}; tohum değişince harita
  6. Haritada yorumlanamayan büyüklükler: küme boyutu ve kümeler arası uzaklık
  7. Gömme denetimi: etiket hatası ve alan kayması
  8. Barnes-Hut ile tam t-SNE süre karşılaştırması
Yalnız CPU, tohum sabit. Grafikler PNG (kod/cikti/0022_*.png).
"""
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import procrustes
from scipy.spatial.distance import squareform
from sklearn.datasets import load_digits, make_blobs, make_swiss_roll
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE, trustworthiness
from sklearn.manifold._t_sne import _joint_probabilities
from sklearn.neighbors import NearestNeighbors
import umap
import umap.umap_ as umap_ic

warnings.filterwarnings("ignore", message=".*n_jobs.*")          # random_state verince umap uyarısı
CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
np.set_printoptions(precision=6, suppress=True)
BASLA = time.perf_counter()


# ---------------------------------------------------------------- ortak yardımcılar
def kare_uzaklik(X):
    """Bütün çiftler için ||x_i - x_j||^2 (N x N); köşegen 0."""
    s = (X * X).sum(1)
    D = s[:, None] + s[None, :] - 2.0 * X @ X.T
    np.fill_diagonal(D, 0.0)
    return np.maximum(D, 0.0)


def kosullu_p(D, saskinlik, tol=1e-5, adim=100):
    """TSNE (1): her satır için kappa_i = 1/(2 sigma_i^2) ikili aramayla; H(P_i) = ln(saskinlik) (nat).

    Bütün satırlar aynı anda aranır. Kaydırma m_i (satırın en küçük uzaklığı) normalizasyonda sadeleşir;
    üstel fonksiyonun alttan taşmasını önler.
    """
    N = D.shape[0]
    hedef = np.log(saskinlik)
    Dk = D.copy()
    np.fill_diagonal(Dk, np.inf)                       # p_{i|i} = 0
    m = Dk.min(1, keepdims=True)
    kappa = np.ones((N, 1))
    alt = np.zeros((N, 1))
    ust = np.full((N, 1), np.inf)
    for _ in range(adim):
        E = np.exp(-(Dk - m) * kappa)                   # exp(-kappa (d^2 - m))
        S = E.sum(1, keepdims=True)
        P = E / S
        H = np.log(S) + kappa * ((P * np.where(np.isinf(Dk), 0.0, Dk)).sum(1, keepdims=True) - m)
        fark = H - hedef
        if np.all(np.abs(fark) < tol):
            break
        buyuk = fark > 0                               # entropi fazla -> kappa artmalı (sigma küçülmeli)
        alt = np.where(buyuk, kappa, alt)
        ust = np.where(buyuk, ust, kappa)
        kappa = np.where(buyuk, np.where(np.isinf(ust), kappa * 2.0, (kappa + ust) / 2.0), (kappa + alt) / 2.0)
    return P, kappa.ravel(), H.ravel()


def ortak_p(D, saskinlik):
    """p_ij = (p_{j|i} + p_{i|j}) / (2N) (TSNE §3.1)."""
    Pk, kappa, H = kosullu_p(D, saskinlik)
    P = (Pk + Pk.T) / (2.0 * D.shape[0])
    return P, Pk, kappa, H


def kl_ve_gradyan(Y, P, kl_hesapla=True):
    """TSNE (4) ve (5): Student-t Q, C = KL(P||Q), dC/dy_i = 4 sum_j (p_ij - q_ij)(y_i - y_j)/(1 + ||y_i - y_j||^2)."""
    W = 1.0 / (1.0 + kare_uzaklik(Y))
    np.fill_diagonal(W, 0.0)
    Q = W / W.sum()
    eps = np.finfo(float).eps
    kl = float(np.sum(P * np.log(np.maximum(P, eps) / np.maximum(Q, eps)))) if kl_hesapla else np.nan
    A = (P - Q) * W                                    # (p_ij - q_ij)(1 + d_ij^2)^{-1}
    grad = 4.0 * (A.sum(1)[:, None] * Y - A @ Y)       # sum_j A_ij (y_i - y_j)
    return kl, grad


def tsne_sifirdan(P, Y0, ogrenme_orani, max_iter=1000, abarti=12.0, abarti_iter=250, kayit=50):
    """Tam t-SNE: TSNE Algoritma 1 + erken abartma + sklearn'deki bireysel kazanç (gains) kuralı."""
    Y = Y0.copy()
    guncelleme = np.zeros_like(Y)
    kazanc = np.ones_like(Y)
    gecmis = []
    for t in range(max_iter):
        if t < abarti_iter:
            Pt, momentum = P * abarti, 0.5
        else:
            Pt, momentum = P, 0.8
        kaydet = (t + 1) % kayit == 0 or t == max_iter - 1
        kl, g = kl_ve_gradyan(Y, Pt, kl_hesapla=kaydet)    # KL yalnız kayıt adımında (hız için)
        ayni = guncelleme * g < 0.0                    # gradyan işareti adımla uyumlu: kazanç artar
        kazanc = np.where(ayni, kazanc + 0.2, kazanc * 0.8)
        kazanc = np.maximum(kazanc, 0.01)
        guncelleme = momentum * guncelleme - ogrenme_orani * kazanc * g
        Y = Y + guncelleme
        if kaydet:
            gecmis.append((t + 1, kl))
    return Y, kl, gecmis                               # kl: son adımda, güncellemeden önceki KL (sklearn gibi)


def knn_kumeleri(Z, k):
    nn = NearestNeighbors(n_neighbors=k + 1).fit(Z)
    return nn.kneighbors(Z, return_distance=False)[:, 1:]


def komsuluk_koruma(X, Y, k=10):
    """Her noktanın k en yakın komşusundan haritada da k en yakın olanların ortalama oranı."""
    a, b = knn_kumeleri(X, k), knn_kumeleri(Y, k)
    return float(np.mean([len(set(a[i]) & set(b[i])) / k for i in range(len(X))]))


def knn_dogruluk(Y, y, k=5):
    """Birini dışarıda bırak k-NN çoğunluk oyu doğruluğu (haritada sınıf ayrışması ölçüsü)."""
    idx = knn_kumeleri(Y, k)
    oy = np.array([np.bincount(y[r], minlength=y.max() + 1).argmax() for r in idx])
    return float(np.mean(oy == y))


def esitlik(ad, deger, esik, kucuk_iyi=True):
    gecti = deger < esik if kucuk_iyi else deger > esik
    isaret = "<" if kucuk_iyi else ">"
    print(f"  [{'GEÇTİ' if gecti else 'KALDI'}] {ad} = {deger:.3e} {isaret} {esik:g}")
    return gecti


# ================================================================ 1. Elle örnek
print("=== 1. Elle örnek: 4 nokta, şaşkınlık 2 ===")
X4 = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 2.0], [3.0, 3.0]])
D4 = kare_uzaklik(X4)
print("kare uzaklıklar D:\n", D4)
P4, Pk4, kappa4, H4 = ortak_p(D4, 2.0)
sigma4 = np.sqrt(1.0 / (2.0 * kappa4))
print("sigma_i      :", sigma4)
print("p_{j|1}      :", Pk4[0])
H1_bit = -np.sum(Pk4[0][Pk4[0] > 0] * np.log2(Pk4[0][Pk4[0] > 0]))
print(f"H(P_1) = {H1_bit:.6f} bit, Perp = 2^H = {2**H1_bit:.6f}")
print("bütün satırlar Perp:", np.exp(H4))
print("simetrik P (p_ij):\n", P4)
print(f"P toplamı = {P4.sum():.6f}; satır toplamları sum_j p_ij:", P4.sum(1), " (hepsi > 1/(2N) = 0.125)")
Y4 = np.array([[0.0], [0.5], [1.5], [4.0]])       # 1 boyutlu harita
W4 = 1.0 / (1.0 + kare_uzaklik(Y4)); np.fill_diagonal(W4, 0.0)
print("w_ij = (1 + (y_i - y_j)^2)^{-1}:\n", W4)
print(f"Z = sum_(k != l) w_kl = {W4.sum():.6f}")
Q4 = W4 / W4.sum()
print("q_ij:\n", Q4)
kl4, g4 = kl_ve_gradyan(Y4, P4)
print(f"KL(P||Q) = {kl4:.6f}")
print("gradyan (5):", g4.ravel())
h = 1e-6
sf = np.zeros_like(Y4)
for i in range(4):
    Yp, Ym = Y4.copy(), Y4.copy(); Yp[i, 0] += h; Ym[i, 0] -= h
    sf[i, 0] = (kl_ve_gradyan(Yp, P4)[0] - kl_ve_gradyan(Ym, P4)[0]) / (2 * h)
print("sonlu fark  :", sf.ravel())
esitlik("max |gradyan - sonlu fark| (1B)", np.abs(sf - g4).max(), 1e-8)
rng = np.random.default_rng(0)
X20 = rng.normal(size=(20, 5)); P20 = ortak_p(kare_uzaklik(X20), 5.0)[0]
Y20 = rng.normal(size=(20, 2))
g20 = kl_ve_gradyan(Y20, P20)[1]
sf20 = np.zeros_like(Y20)
for i in range(20):
    for d in range(2):
        Yp, Ym = Y20.copy(), Y20.copy(); Yp[i, d] += h; Ym[i, d] -= h
        sf20[i, d] = (kl_ve_gradyan(Yp, P20)[0] - kl_ve_gradyan(Ym, P20)[0]) / (2 * h)
esitlik("max |gradyan - sonlu fark| (20 nokta, 2B)", np.abs(sf20 - g20).max(), 1e-8)

print("\nKalabalık sorunu: yarıçapın yarısındaki topta kalan hacim oranı 0.5^m")
for m in (2, 10, 50):
    print(f"  m = {m:2d}: {0.5**m:.6g}")
print("Aynı benzerlik q için gereken harita uzaklığı: Gauss exp(-d^2) ve Student-t 1/(1+d^2)")
for q in (0.5, 0.1, 0.01):
    print(f"  q = {q:<4}: Gauss d = {np.sqrt(-np.log(q)):.4f}, Student-t d = {np.sqrt(1 / q - 1):.4f}")

# UMAP kuvvetleri: ln Phi ve ln(1 - Phi)'nin y_i'ye göre gradyanı (UMAP §3.2)
a_, b_ = 1.577, 0.895
yi, yj = np.array([0.3, -0.2]), np.array([1.1, 0.4])


def ln_phi(y):
    return -np.log1p(a_ * np.sum((y - yj) ** 2) ** b_)


def ln_1_phi(y):
    d2b = a_ * np.sum((y - yj) ** 2) ** b_
    return np.log(d2b / (1 + d2b))


d2 = np.sum((yi - yj) ** 2)
cekim = -2 * a_ * b_ * d2 ** (b_ - 1) / (1 + a_ * d2**b_) * (yi - yj)      # grad ln Phi
itme = 2 * b_ / (d2 * (1 + a_ * d2**b_)) * (yi - yj)                       # grad ln(1 - Phi), eps = 0
sf_c = np.array([(ln_phi(yi + h * e) - ln_phi(yi - h * e)) / (2 * h) for e in np.eye(2)])
sf_i = np.array([(ln_1_phi(yi + h * e) - ln_1_phi(yi - h * e)) / (2 * h) for e in np.eye(2)])
print("UMAP grad ln Phi      :", cekim, " sonlu fark:", sf_c)
print("UMAP grad ln(1 - Phi) :", itme, " sonlu fark:", sf_i)
esitlik("max |UMAP kuvveti - sonlu fark|", max(np.abs(cekim - sf_c).max(), np.abs(itme - sf_i).max()), 1e-8)

# ================================================================ 2. PCA ve İsviçre rulosu
print("\n=== 2. İsviçre rulosu (N = 1000): PCA, t-SNE, UMAP ===")
Xr, tr = make_swiss_roll(n_samples=1000, noise=0.05, random_state=0)
Yr = {
    "PCA": PCA(n_components=2).fit_transform(Xr),
    "t-SNE": TSNE(perplexity=30, random_state=0).fit_transform(Xr),
    "UMAP": umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=0,
                      compatibility_layout=True).fit_transform(Xr),
}
for ad, Y in Yr.items():
    print(f"  {ad:6s}: 10-NN koruma = {komsuluk_koruma(Xr, Y):.4f}, "
          f"güvenilirlik (k=10) = {trustworthiness(Xr, Y, n_neighbors=10):.4f}")
fig, ax = plt.subplots(1, 3, figsize=(13, 4))
for a, (ad, Y) in zip(ax, Yr.items()):
    a.scatter(Y[:, 0], Y[:, 1], c=tr, cmap="viridis", s=5)
    a.set_title(f"{ad}: 10-NN koruma {komsuluk_koruma(Xr, Y):.2f}")
    a.set_xticks([]); a.set_yticks([])
fig.suptitle("İsviçre rulosu; renk = rulo boyunca konum t")
fig.tight_layout(); fig.savefig(CIKTI / "0022_pca_rulo.png", dpi=110); plt.close(fig)

# ================================================================ 3. Sıfırdan t-SNE ve sklearn
print("\n=== 3. Sıfırdan tam t-SNE ve sklearn TSNE(method='exact'), load_digits ===")
dig = load_digits()
X, y = dig.data.astype(np.float64), dig.target
N = X.shape[0]
D = kare_uzaklik(X)
t0 = time.perf_counter()
P, Pk, kappa, H = ortak_p(D, 30.0)
print(f"N = {N}, boyut = {X.shape[1]}; P hesabı {time.perf_counter() - t0:.2f} s")
print(f"şaşkınlık: min {np.exp(H).min():.4f}, max {np.exp(H).max():.4f} (hedef 30)")
sig = np.sqrt(1 / (2 * kappa))
print(f"sigma_i: min {sig.min():.3f}, medyan {np.median(sig):.3f}, max {sig.max():.3f}")
P_sk = squareform(_joint_probabilities(D.astype(np.float32), 30.0, 0))   # yoğunlaştırılmış (toplam 0.5) -> kare
esitlik("max |P_bizim - P_sklearn|", np.abs(P - P_sk).max(), 1e-7)
print(f"  (p_ij'nin en büyüğü {P.max():.3e})")

# Ortak başlangıç: PCA'nın ilk iki bileşeni, ilk sütunun std'si 1e-4 olacak biçimde (sklearn init="pca" kuralı)
Xc = X - X.mean(0)
U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
Y0 = Xc @ Vt[:2].T
Y0 = Y0 / np.std(Y0[:, 0]) * 1e-4
lr = max(N / 12.0 / 4.0, 50.0)
print(f"öğrenme oranı (auto) = max(N/12/4, 50) = {lr:.4f}")
t0 = time.perf_counter()
Y_biz, kl_biz, gecmis = tsne_sifirdan(P, Y0, lr)
t_biz = time.perf_counter() - t0
t0 = time.perf_counter()
sk = TSNE(n_components=2, perplexity=30.0, early_exaggeration=12.0, learning_rate="auto",
          max_iter=1000, method="exact", init=Y0.copy(), random_state=0)
Y_sk = sk.fit_transform(X)
t_sk = time.perf_counter() - t0
print(f"süre: sıfırdan {t_biz:.1f} s, sklearn exact {t_sk:.1f} s; sklearn n_iter_ = {sk.n_iter_}")
print("KL geçmişi (sıfırdan; ilk 250 adım abartılı P ile):")
print("  " + ", ".join(f"{t}: {k:.4f}" for t, k in gecmis[::2]))
kl_sk_bizim = kl_ve_gradyan(Y_sk, P)[0]
print(f"son KL: sıfırdan {kl_biz:.6f}, sklearn kl_divergence_ {sk.kl_divergence_:.6f}")
print(f"sklearn haritasının KL'si bizim fonksiyonla: {kl_sk_bizim:.6f}")
esitlik("|KL_sıfırdan - KL_sklearn| / KL_sklearn", abs(kl_biz - sk.kl_divergence_) / sk.kl_divergence_, 0.02)
esitlik("|KL(bizim fonk., sklearn Y) - KL_sklearn| / KL_sklearn",
        abs(kl_sk_bizim - sk.kl_divergence_) / sk.kl_divergence_, 0.01)
print(f"5-NN doğruluğu (haritada): sıfırdan {knn_dogruluk(Y_biz, y):.4f}, sklearn {knn_dogruluk(Y_sk, y):.4f}, "
      f"PCA-2 {knn_dogruluk(Xc @ Vt[:2].T, y):.4f}, 64-B ham {knn_dogruluk(X, y):.4f}")

pca50 = PCA(n_components=50).fit(X)
X50 = pca50.transform(X)
P50 = ortak_p(kare_uzaklik(X50), 30.0)[0]
print(f"PCA-50: açıklanan varyans = {pca50.explained_variance_ratio_.sum():.6f}; "
      f"toplam değişim uzaklığı 0.5*sum|P64 - P50| = {0.5 * np.abs(P - P50).sum():.6f}")

# ================================================================ 4. UMAP
print("\n=== 4. UMAP: bulanık komşuluk grafı sıfırdan ve umap-learn ===")
k = 15
Xf = X.astype(np.float32)
Dk = np.sqrt(kare_uzaklik(X))                                      # tam sayı veride eşit uzaklıklar tam eşit kalır
sira = np.argsort(Dk, axis=1, kind="stable")[:, :k]              # kendisi dahil k komşu; eşitlikte küçük indis önce
kd = np.take_along_axis(Dk, sira, 1)
rho = np.array([r[r > 0][0] for r in kd])                          # en yakın sıfır olmayan uzaklık
hedef = np.log2(k)
sig_u = np.empty(N)
for i in range(N):
    alt, ust, orta = 0.0, np.inf, 1.0
    d = kd[i, 1:] - rho[i]                                         # j = 1..k-1 (kendisi hariç)
    for _ in range(64):
        s = np.sum(np.where(d > 0, np.exp(-d / orta), 1.0))
        if abs(s - hedef) < 1e-5:
            break
        if s > hedef:
            ust = orta; orta = (alt + ust) / 2
        else:
            alt = orta; orta = orta * 2 if np.isinf(ust) else (alt + ust) / 2
    sig_u[i] = max(orta, 1e-3 * kd[i].mean())
A = np.zeros((N, N))
for i in range(N):
    for j, dij in zip(sira[i], kd[i]):
        if j != i:
            A[i, j] = 1.0 if dij - rho[i] <= 0 else np.exp(-(dij - rho[i]) / sig_u[i])
B = A + A.T - A * A.T                                              # olasılıksal t-eşkonorm
model = umap.UMAP(n_neighbors=k, min_dist=0.1, random_state=0, compatibility_layout=True)
Y_um = model.fit_transform(Xf)
G = model.graph_.toarray()
G_ham = umap_ic.fuzzy_simplicial_set(Dk.astype(np.float32), k, np.random.RandomState(0), "precomputed",
                                     compatibility_layout=True)[0].toarray()   # budamasız graf (fit'in içindeki çağrı)
print(f"rho: medyan {np.median(rho):.4f}; sigma: medyan {np.median(sig_u):.4f}; hedef log2(k) = {hedef:.6f}")
# İkili arama |toplam - log2 k| < 1e-5 olunca durur; sigma yalnız bu duyarlıkla belirlidir: göreli ölç.
esitlik("max |sigma_bizim - model._sigmas| / sigma", np.max(np.abs(sig_u - model._sigmas) / model._sigmas), 1e-4)
esitlik("max |rho_bizim - model._rhos|", np.abs(rho - model._rhos).max(), 1e-5)
esitlik("max |B_bizim - fuzzy_simplicial_set|", np.abs(B - G_ham).max(), 1e-5)
budanan = (G_ham > 0) & (G == 0)
print(f"model.graph_'ta budanan kenar girdisi: {int(budanan.sum())} (hepsi < max/n_epochs = 1/500: "
      f"en büyüğü {G_ham[budanan].max() if budanan.any() else 0:.6f})")
esitlik("max |B_bizim - graph_| (budanmayan girdiler)", np.abs(B - G)[~budanan].max(), 1e-5)
kenar = int((B > 0).sum() // 2)
print(f"graf kenar sayısı = {kenar}, bütün çiftler N(N-1)/2 = {N * (N - 1) // 2} (oran {kenar / (N * (N - 1) / 2):.4f})")
for md in (0.001, 0.1, 0.5):
    a, b = umap_ic.find_ab_params(1.0, md)
    print(f"  min_dist = {md:<5}: a = {a:.4f}, b = {b:.4f}")
print(f"  model.a = {model._a:.4f}, model.b = {model._b:.4f}")


def capraz_entropi(Y, V, a, b):
    """UMAP (13): sum_{i != j} -v ln w - (1 - v) ln(1 - w), w = (1 + a d^{2b})^{-1}; sabit terimler hariç."""
    W = 1.0 / (1.0 + a * kare_uzaklik(Y) ** b)
    np.fill_diagonal(W, 0.5)
    W = np.clip(W, 1e-12, 1 - 1e-12)
    C = -(V * np.log(W) + (1 - V) * np.log(1 - W))
    np.fill_diagonal(C, 0.0)
    return float(C.sum())


for ne in (0, 10, 50, 200, 500):
    mm = umap.UMAP(n_neighbors=k, min_dist=0.1, random_state=0, compatibility_layout=True,
                   n_epochs=ne if ne > 0 else None, init="spectral")
    if ne == 0:
        Ye = umap_ic.spectral_layout(Xf, model.graph_, 2, np.random.RandomState(0))
        Ye = 10.0 * (Ye - Ye.min(0)) / (Ye.max(0) - Ye.min(0))          # umap'in başlangıç ölçeği
    elif ne == 500:
        Ye = Y_um                                                      # N <= 10000 için varsayılan 500 epoch
    else:
        Ye = mm.fit_transform(Xf)
    print(f"  epoch {ne:3d}: çapraz entropi = {capraz_entropi(Ye, G, model._a, model._b):.1f}, "
          f"5-NN doğruluğu = {knn_dogruluk(Ye, y):.4f}")
print(f"UMAP (varsayılan epoch): 5-NN doğruluğu = {knn_dogruluk(Y_um, y):.4f}, "
      f"güvenilirlik = {trustworthiness(X, Y_um, n_neighbors=10):.4f}; "
      f"t-SNE sıfırdan güvenilirlik = {trustworthiness(X, Y_biz, n_neighbors=10):.4f}")

fig, ax = plt.subplots(1, 4, figsize=(17, 4.2))
for a, (ad, Y) in zip(ax[:3], [("t-SNE sıfırdan", Y_biz), ("sklearn TSNE exact", Y_sk), ("UMAP", Y_um)]):
    sc = a.scatter(Y[:, 0], Y[:, 1], c=y, cmap="tab10", s=4)
    a.set_title(ad); a.set_xticks([]); a.set_yticks([])
ax[2].legend(*sc.legend_elements(), fontsize=7, loc="best", markerscale=0.8)
tt, kk = zip(*gecmis)
ax[3].plot(tt, kk, "o-", ms=3)
ax[3].axvline(250, ls="--", c="gray"); ax[3].text(255, max(kk) * 0.9, "abartma biter", fontsize=8)
ax[3].axhline(sk.kl_divergence_, c="C3", ls=":", label=f"sklearn son KL {sk.kl_divergence_:.3f}")
ax[3].set_xlabel("iterasyon"); ax[3].set_ylabel("KL (ilk 250'de abartılı P ile)"); ax[3].legend(fontsize=8)
fig.tight_layout(); fig.savefig(CIKTI / "0022_digits_haritalar.png", dpi=110); plt.close(fig)

# ================================================================ 5. Tarama ızgarası ve tohum
print("\n=== 5. Tarama: şaşkınlık ve n_neighbors (load_digits) ===")
fig, ax = plt.subplots(2, 3, figsize=(13, 8.4))
for c, perp in enumerate((5, 30, 100)):
    ts = TSNE(perplexity=perp, random_state=0)
    Y = ts.fit_transform(X)
    if perp == 30:
        Y_kon = Y                                                  # 7. bölümde "kayma yok" haritası
    print(f"  t-SNE şaşkınlık {perp:3d}: KL = {ts.kl_divergence_:.4f}, 5-NN = {knn_dogruluk(Y, y):.4f}, "
          f"güvenilirlik = {trustworthiness(X, Y, n_neighbors=10):.4f}")
    ax[0, c].scatter(Y[:, 0], Y[:, 1], c=y, cmap="tab10", s=3)
    ax[0, c].set_title(f"t-SNE, şaşkınlık = {perp}"); ax[0, c].set_xticks([]); ax[0, c].set_yticks([])
for c, nn in enumerate((5, 15, 50)):
    Y = umap.UMAP(n_neighbors=nn, min_dist=0.1, random_state=0, compatibility_layout=True).fit_transform(Xf)
    print(f"  UMAP n_neighbors {nn:3d}: 5-NN = {knn_dogruluk(Y, y):.4f}, "
          f"güvenilirlik = {trustworthiness(X, Y, n_neighbors=10):.4f}")
    ax[1, c].scatter(Y[:, 0], Y[:, 1], c=y, cmap="tab10", s=3)
    ax[1, c].set_title(f"UMAP, n_neighbors = {nn}"); ax[1, c].set_xticks([]); ax[1, c].set_yticks([])
fig.tight_layout(); fig.savefig(CIKTI / "0022_tarama.png", dpi=110); plt.close(fig)

print("Tohum: t-SNE (init='random', şaşkınlık 30), üç tohum")
Ys = []
for s in (0, 1, 2):
    ts = TSNE(perplexity=30, init="random", random_state=s)
    Ys.append(ts.fit_transform(X))
    print(f"  tohum {s}: KL = {ts.kl_divergence_:.4f}, 5-NN = {knn_dogruluk(Ys[-1], y):.4f}")
for s1, s2 in ((0, 1), (0, 2), (1, 2)):
    print(f"  Procrustes uyumsuzluğu tohum {s1}-{s2} = {procrustes(Ys[s1], Ys[s2])[2]:.4f}")

# ================================================================ 6. Yorumlanamayan büyüklükler
print("\n=== 6. Küme boyutu ve kümeler arası uzaklık (10 boyutlu üç Gauss, her biri 200 nokta) ===")
rng = np.random.default_rng(0)
merkez = {"A": 0.0, "B": 20.0, "C": 100.0}
std = {"A": 0.2, "B": 2.0, "C": 2.0}
Xs, ls = [], []
for i, ad in enumerate("ABC"):
    Z = rng.normal(scale=std[ad], size=(200, 10)); Z[:, 0] += merkez[ad]
    Xs.append(Z); ls += [i] * 200
Xs, ls = np.vstack(Xs), np.array(ls)


def olcu(Z):
    yay = [np.sqrt(((Z[ls == i] - Z[ls == i].mean(0)) ** 2).sum(1).mean()) for i in range(3)]
    m = [Z[ls == i].mean(0) for i in range(3)]
    return yay, np.linalg.norm(m[0] - m[1]), np.linalg.norm(m[0] - m[2])


yay, dab, dac = olcu(Xs)
print(f"  veri : yayılım A {yay[0]:.3f}, B {yay[1]:.3f} (B/A = {yay[1] / yay[0]:.2f}); "
      f"d(A,B) = {dab:.2f}, d(A,C) = {dac:.2f} (oran {dac / dab:.2f})")
fig, ax = plt.subplots(1, 3, figsize=(13, 4))
for a, perp in zip(ax, (5, 30, 50)):
    Y = TSNE(perplexity=perp, random_state=0).fit_transform(Xs)
    yay, dab, dac = olcu(Y)
    print(f"  t-SNE şaşkınlık {perp:3d}: yayılım B/A = {yay[1] / yay[0]:.2f}; d(A,C)/d(A,B) = {dac / dab:.2f}")
    for i, ad in enumerate("ABC"):
        a.scatter(Y[ls == i, 0], Y[ls == i, 1], s=4, label=f"{ad} (std {std[ad]})")
    a.set_title(f"şaşkınlık {perp}: B/A yayılım {yay[1] / yay[0]:.2f}, uzaklık oranı {dac / dab:.2f}", fontsize=9)
    a.set_xticks([]); a.set_yticks([])
ax[0].legend(fontsize=8)
fig.suptitle("Veride B/A yayılım = 10, d(A,C)/d(A,B) = 5")
fig.tight_layout(); fig.savefig(CIKTI / "0022_yorum_tuzaklari.png", dpi=110); plt.close(fig)
Yu = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=0, compatibility_layout=True).fit_transform(Xs)
yay, dab, dac = olcu(Yu)
print(f"  UMAP n_neighbors 15: yayılım B/A = {yay[1] / yay[0]:.2f}; d(A,C)/d(A,B) = {dac / dab:.2f}")

# ================================================================ 7. Gömme denetimi
print("\n=== 7. Gömme denetimi: etiket hatası ve alan kayması ===")
rng = np.random.default_rng(0)
gurultulu = y.copy()
cevrilen = rng.choice(N, size=54, replace=False)                   # %3 etiket hatası
gurultulu[cevrilen] = (y[cevrilen] + rng.integers(1, 10, size=54)) % 10


def suphe(Z, etiket, k=10):
    idx = knn_kumeleri(Z, k)
    oy = np.array([np.bincount(etiket[r], minlength=10).argmax() for r in idx])
    return np.where(oy != etiket)[0]


gercek = set(cevrilen.tolist())
for ad, Z in (("t-SNE haritası", Y_sk), ("64-B ham uzay", X)):
    s = set(suphe(Z, gurultulu).tolist())
    print(f"  {ad:15s}: işaretlenen {len(s):3d}, doğru işaret {len(s & gercek):2d}, "
          f"kesinlik {len(s & gercek) / max(len(s), 1):.3f}, duyarlılık {len(s & gercek) / 54:.3f}")

kaynak = rng.permutation(N)
hedef_idx, kaynak_idx = kaynak[:400], kaynak[400:]
Xt = X.copy()
Xt[hedef_idx] = np.clip(0.6 * X[hedef_idx] + 3.0 + rng.normal(scale=1.0, size=(400, 64)), 0, 16)  # kayma
alan = np.zeros(N, dtype=int); alan[hedef_idx] = 1


def alan_ayrisma(Z, k=10):
    """Haritada 10-NN çoğunluğuyla alan tahmini; dengeli doğruluk (0,5 = ayrışma yok)."""
    idx = knn_kumeleri(Z, k)
    tah = (alan[idx].mean(1) > alan.mean()).astype(int)            # taban orana göre çoğunluk
    return 0.5 * (np.mean(tah[alan == 0] == 0) + np.mean(tah[alan == 1] == 1))


Y_kay = TSNE(perplexity=30, random_state=0).fit_transform(Xt)
print(f"  alan ayrışması (dengeli doğruluk): kayma var {alan_ayrisma(Y_kay):.4f}, kayma yok {alan_ayrisma(Y_kon):.4f}")
print(f"  kaymalı haritada 5-NN rakam doğruluğu: kaynak {knn_dogruluk(Y_kay[kaynak_idx], y[kaynak_idx]):.4f}, "
      f"hedef {knn_dogruluk(Y_kay[hedef_idx], y[hedef_idx]):.4f}")

fig, ax = plt.subplots(1, 3, figsize=(14, 4.3))
ax[0].scatter(Y_sk[:, 0], Y_sk[:, 1], c=gurultulu, cmap="tab10", s=4)
ax[0].scatter(Y_sk[cevrilen, 0], Y_sk[cevrilen, 1], facecolors="none", edgecolors="k", s=40, lw=1)
ax[0].set_title("Etiket hatası: halkalı noktalar çevrilmiş etiket", fontsize=9)
for a, Z, baslik in ((ax[1], Y_kon, "kayma yok"), (ax[2], Y_kay, "kayma var (hedef: 0,6x + 3 + gürültü)")):
    a.scatter(Z[alan == 0, 0], Z[alan == 0, 1], s=3, c="0.7", label="kaynak")
    a.scatter(Z[alan == 1, 0], Z[alan == 1, 1], s=5, c="C3", label="hedef")
    a.set_title(f"Alan: {baslik}; ayrışma {alan_ayrisma(Z):.2f}", fontsize=9); a.legend(fontsize=8)
for a in ax:
    a.set_xticks([]); a.set_yticks([])
fig.tight_layout(); fig.savefig(CIKTI / "0022_denetim.png", dpi=110); plt.close(fig)

# ================================================================ 8. Barnes-Hut ve tam t-SNE süresi
print("\n=== 8. Süre: exact ve barnes_hut (max_iter = 250, şaşkınlık 30; 20 boyutlu 10 Gauss kümesi) ===")
Xb, _ = make_blobs(n_samples=8000, n_features=20, centers=10, random_state=0)
for yontem, nler in (("exact", (500, 1000, 2000)), ("barnes_hut", (1000, 2000, 4000, 8000))):
    onceki = None
    for n in nler:
        sureler = []
        for _ in range(2 if yontem == "barnes_hut" else 1):        # kısa süre gürültülü: iki ölçümün küçüğü
            t0 = time.perf_counter()
            TSNE(perplexity=30, method=yontem, max_iter=250, random_state=0).fit(Xb[:n])
            sureler.append(time.perf_counter() - t0)
        sure = min(sureler)
        oran = "" if onceki is None else f"; N iki katına çıkınca x{sure / onceki:.2f}"
        print(f"  {yontem:10s} N = {n:4d}: {sure:6.2f} s{oran}")
        onceki = sure
print(f"\nToplam süre: {time.perf_counter() - BASLA:.1f} s")
