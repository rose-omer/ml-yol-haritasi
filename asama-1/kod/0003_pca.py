"""Ders 0003 — PCA: özdeğerler neden varyansı gösterir.

PCA'yı iki yoldan yazar (özayrışım ve SVD), sklearn PCA ile karşılaştırır,
dersteki her eşitliği sayıyla doğrular. Yalnız CPU, tohum sabit.
Çalıştırma: asama-1/.venv/Scripts/python.exe asama-1/kod/0003_pca.py
"""
import time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")                     # ekran yok; PNG'ye çiz
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

np.set_printoptions(precision=4, suppress=True)
CIKTI = Path(__file__).parent / "cikti"
CIKTI.mkdir(exist_ok=True)


def esik(ad, deger, sinir):
    """Bir doğrulama satırı yazar: değer sınırın altındaysa TAMAM, değilse HATA."""
    durum = "TAMAM" if deger < sinir else "HATA"
    print(f"  {ad:<48s} {deger:.2e}  (< {sinir:.0e})  {durum}")


def merkezle(X):
    """Her sütundan (özellikten) ortalamasını çıkarır. X: (N, D)."""
    mu = X.mean(axis=0)                   # (D,) özellik ortalamaları
    return X - mu, mu                     # broadcast: her satırdan mu çıkar


def pca_ozayrisim(X, k):
    """Yol 1: kovaryans matrisini kur, simetrik özayrışım (eigh) yap."""
    Xc, mu = merkezle(X)
    N = X.shape[0]
    S = Xc.T @ Xc / N                     # S = (1/N) Xc^T Xc, (D, D)
    lam, V = np.linalg.eigh(S)            # eigh: artan sırada gerçel özdeğerler
    sira = np.argsort(lam)[::-1]          # azalan sıraya çevir
    lam, V = lam[sira], V[:, sira]
    return lam[:k], V[:, :k], mu


def pca_svd(X, k):
    """Yol 2: merkezlenmiş verinin ince SVD'si; S hiç kurulmaz."""
    Xc, mu = merkezle(X)
    N = X.shape[0]
    U, sig, Vt = np.linalg.svd(Xc, full_matrices=False)   # sig azalan sırada
    lam = sig**2 / N                      # lambda_i = sigma_i^2 / N
    return lam[:k], Vt[:k].T, mu          # yönler V'nin sütunları = Vt'nin satırları


def isaret_hizala(V, V_ref):
    """Her sütunu, referans sütunla iç çarpımı pozitif olacak biçimde +-1 ile çarpar."""
    isaret = np.sign(np.sum(V * V_ref, axis=0))   # sütun başına <v, v_ref> işareti
    isaret[isaret == 0] = 1
    return V * isaret, int(np.sum(isaret < 0))    # hizalı V ve çevrilen sütun sayısı


def aci_derece(a, b):
    """İki doğrultu arasındaki açı (işaretten bağımsız), derece."""
    c = abs(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b))
    return np.degrees(np.arccos(min(c, 1.0)))


# ---------------------------------------------------------------- 1
print("=== 1. Elle örnek: 4 nokta, 2 özellik ===")
X = np.array([[1.0, 0.0], [2.0, 3.0], [4.0, 1.0], [5.0, 4.0]])
N = X.shape[0]
Xc, mu = merkezle(X)
S = Xc.T @ Xc / N
print("mu =", mu)
print("Xc =", Xc.tolist())
print("Xc^T Xc =", (Xc.T @ Xc).tolist())
print("S =", S.tolist())
lam, V = np.linalg.eigh(S)
lam, V = lam[::-1], V[:, ::-1]            # azalan sıra
print("özdeğerler =", lam, " özvektörler (sütun) =\n", V)
z = Xc @ V                                # izdüşüm koordinatları (N, 2)
print("z1 =", z[:, 0], " var(z1) =", np.mean(z[:, 0]**2))
print("z2 =", z[:, 1], " var(z2) =", np.mean(z[:, 1]**2))
Xhat1 = np.outer(z[:, 0], V[:, 0])        # k=1 yeniden kurma
J1 = np.mean(np.sum((Xc - Xhat1)**2, axis=1))
print("k=1 yeniden kurma =", Xhat1.tolist(), " J1 =", J1)
sig = np.linalg.svd(Xc, compute_uv=False)
print("tekil değerler =", sig, " sigma^2/N =", sig**2 / N)
G = Xc @ Xc.T / N                         # Gram matrisi (N, N)
mu_G, C = np.linalg.eigh(G)
print("G =", G.tolist())
print("G özdeğerleri (azalan) =", mu_G[::-1])
c1 = C[:, -1]                             # en büyük özdeğerin özvektörü
v1_gram = Xc.T @ c1 / np.sqrt(N * mu_G[-1])
print("c1 =", c1, " v1 (Gram'dan) =", v1_gram)
W_pca = np.diag(lam**-0.5) @ V.T          # PCA beyazlatma matrisi
W_zca = V @ np.diag(lam**-0.5) @ V.T      # ZCA beyazlatma matrisi
Z_pca = Xc @ W_pca.T                      # satır düzeni: z_n^T = x_n^T W^T
Z_zca = Xc @ W_zca.T
print("W_zca =", W_zca.tolist())
print("Z_pca =", Z_pca.tolist())
print("Z_zca =", Z_zca.tolist())
print("cov(Z_pca) =", (Z_pca.T @ Z_pca / N).tolist(), " cov(Z_zca) =", (Z_zca.T @ Z_zca / N).tolist())
X10 = Xc * np.array([1.0, 10.0])          # 2. özelliğin birimi 10 kat
S10 = X10.T @ X10 / N
l10, V10 = np.linalg.eigh(S10)
print("ölçekli S =", S10.tolist(), " özdeğerler =", l10[::-1])
print("ölçekli v1 =", V10[:, -1], " v1'in y eksenine açısı =", round(aci_derece(V10[:, -1], np.array([0, 1.0])), 2), "derece")

# ---------------------------------------------------------------- 2
print("\n=== 2. İki yol aynı PCA'yı verir (N=500, D=10) ===")
rng = np.random.default_rng(0)
N, D, k = 500, 10, 3
A = rng.normal(size=(D, D)) * np.linspace(3.0, 0.1, D)   # sütunları farklı ölçekli karıştırma
X = rng.normal(size=(N, D)) @ A.T + rng.normal(size=D) * 5   # ilişkili veri + ortalama kayması
lam_e, V_e, mu_e = pca_ozayrisim(X, D)
lam_s, V_s, mu_s = pca_svd(X, D)
V_s_h, _ = isaret_hizala(V_s, V_e)
print("özdeğerler (ilk 5) =", lam_e[:5])
esik("max |lam_eig - lam_svd| / lam_1", np.max(np.abs(lam_e - lam_s)) / lam_e[0], 1e-10)
esik("max |V_eig - V_svd| (ilk 3 bileşen)", np.max(np.abs(V_e[:, :k] - V_s_h[:, :k])), 1e-8)

# ---------------------------------------------------------------- 3
print("\n=== 3. sklearn PCA ile karşılaştırma ===")
sk = PCA(n_components=k, svd_solver="full").fit(X)
V_sk = sk.components_.T                   # sklearn yönleri satır tutar; sütuna çevir
V_sk_h, cevrilen = isaret_hizala(V_sk, V_s[:, :k])
print("işareti ters çıkan bileşen sayısı:", cevrilen, "/", k)
esik("max |V_ours - V_sklearn| (işaret hizalı)", np.max(np.abs(V_s[:, :k] - V_sk_h)), 1e-8)
oran = lam_s / lam_s.sum()                # açıklanan varyans oranı
esik("max |oran - explained_variance_ratio_|", np.max(np.abs(oran[:k] - sk.explained_variance_ratio_)), 1e-12)
fark = np.max(np.abs(lam_s[:k] - sk.explained_variance_) / lam_s[:k])
print(f"  düzeltmesiz göreli fark lam vs explained_variance_: {fark:.6f}  (beklenen 1/(N-1) = {1 / (N - 1):.6f})")
esik("göreli fark: lam vs explained_variance_*(N-1)/N", np.max(np.abs(lam_s[:k] - sk.explained_variance_ * (N - 1) / N) / lam_s[:k]), 1e-6)

# ---------------------------------------------------------------- 4
print("\n=== 4. Özdeğer = izdüşüm varyansı; yeniden kurma = Eckart-Young ===")
Xc, _ = merkezle(X)
S = Xc.T @ Xc / N
Z = Xc @ V_s                              # bütün bileşenlerde koordinatlar
var_z = np.mean(Z**2, axis=0)             # her koordinatın varyansı (ortalama 0)
esik("max |var(z_i) - lam_i| / lam_1", np.max(np.abs(var_z - lam_s)) / lam_s[0], 1e-10)
cov_z = Z.T @ Z / N
esik("koordinatlar ilişkisiz: max |cov(z) dışköşegen|", np.max(np.abs(cov_z - np.diag(np.diag(cov_z)))) / lam_s[0], 1e-10)
esik("|tr(S) - sum lam| / tr(S)", abs(np.trace(S) - lam_s.sum()) / np.trace(S), 1e-12)
U, sig, Vt = np.linalg.svd(Xc, full_matrices=False)
for kk in [1, 3, 6]:
    Vk = V_s[:, :kk]
    Xhat = Xc @ Vk @ Vk.T                 # izdüşüm ile yeniden kurma
    J = np.mean(np.sum((Xc - Xhat)**2, axis=1))
    Xk = (U[:, :kk] * sig[:kk]) @ Vt[:kk]  # kesik SVD (Eckart-Young çözümü)
    print(f"  k={kk}: J={J:.6f}  sum_(i>k) lam={lam_s[kk:].sum():.6f}  "
          f"||Xhat-X_k||_F={np.linalg.norm(Xhat - Xk):.1e}  ||Xc-X_k||_F^2/N={np.linalg.norm(Xc - Xk)**2 / N:.6f}")
    esik(f"k={kk}: |J - sum_(i>k) lam| / J", abs(J - lam_s[kk:].sum()) / J, 1e-10)

# ---------------------------------------------------------------- 5
print("\n=== 5. Hiçbir dik W, ilk k özvektörden fazla varyans tutmaz ===")
ust = lam_s[:k].sum()
en_iyi = 0.0
for _ in range(2000):
    W, _ = np.linalg.qr(rng.normal(size=(D, k)))   # rastgele dik birim sütunlu W
    en_iyi = max(en_iyi, np.trace(W.T @ S @ W))
print(f"  sum_(i<=3) lam = {ust:.4f}   2000 rastgele W içinde en büyük tr(W^T S W) = {en_iyi:.4f}")
R, _ = np.linalg.qr(rng.normal(size=(k, k)))        # k x k dönme
print(f"  V_3 R (alt uzay içinde döndürülmüş) için tr = {np.trace((V_s[:, :k] @ R).T @ S @ (V_s[:, :k] @ R)):.4f}")

# ---------------------------------------------------------------- 6
print("\n=== 6. Açıklanan varyans oranı ve bileşen sayısı ===")
kum = np.cumsum(oran)
print("  oran   =", oran)
print("  birikimli =", kum)
print("  %95 için gereken k =", int(np.searchsorted(kum, 0.95) + 1))

# ---------------------------------------------------------------- 7
print("\n=== 7. Ölçeğe duyarlılık ve standartlaştırma ===")
Xm = X.copy()
Xm[:, D - 1] *= 1000.0                    # son özelliğin birimi: metre -> milimetre
_, V_m, _ = pca_svd(Xm, 1)
e_son = np.eye(D)[:, D - 1]
print(f"  ham veri: v1 ile son eksen arası açı = {aci_derece(V_s[:, 0], e_son):.2f} derece")
print(f"  son özellik x1000: v1 ile son eksen arası açı = {aci_derece(V_m[:, 0], e_son):.4f} derece")
def standartlastir(X):
    Xc, mu = merkezle(X)
    s = np.sqrt(np.mean(Xc**2, axis=0))   # N ile bölünen standart sapma
    return Xc / s
_, V_std, _ = pca_svd(standartlastir(X), 3)
_, V_std_m, _ = pca_svd(standartlastir(Xm), 3)
V_std_m_h, _ = isaret_hizala(V_std_m, V_std)
esik("standartlaştırınca birim değişimi etkisiz: max fark", np.max(np.abs(V_std - V_std_m_h)), 1e-10)
Zs = standartlastir(X)
Rcor = Zs.T @ Zs / N
esik("standart verinin S'i = korelasyon matrisi", np.max(np.abs(Rcor - np.corrcoef(X, rowvar=False))), 1e-12)

# ---------------------------------------------------------------- 8
print("\n=== 8. Beyazlatma: PCA ve ZCA ===")
lam_all, V_all = lam_s, V_s
W_pca = np.diag(lam_all**-0.5) @ V_all.T
W_zca = V_all @ np.diag(lam_all**-0.5) @ V_all.T
Zp, Zz = Xc @ W_pca.T, Xc @ W_zca.T
esik("PCA: max |cov(z) - I|", np.max(np.abs(Zp.T @ Zp / N - np.eye(D))), 1e-10)
esik("ZCA: max |cov(z) - I|", np.max(np.abs(Zz.T @ Zz / N - np.eye(D))), 1e-10)
esik("ZCA matrisi simetrik: max |W - W^T|", np.max(np.abs(W_zca - W_zca.T)), 1e-10)
skw = PCA(n_components=k, whiten=True, svd_solver="full").fit(X)
Zw = skw.transform(X)
print("  sklearn whiten=True çıktısının varyansı (N-1 ile):", np.var(Zw, axis=0, ddof=1),
      " (N ile):", np.var(Zw, axis=0, ddof=0))
Zp_k = Xc @ (np.diag(lam_all[:k]**-0.5) @ V_all[:, :k].T).T
Zp_k_h, _ = isaret_hizala(Zp_k, Zw)
esik("sklearn whiten = bizim PCA beyazlatma * sqrt((N-1)/N)", np.max(np.abs(Zp_k_h * np.sqrt((N - 1) / N) - Zw)), 1e-8)

# ---------------------------------------------------------------- 9
print("\n=== 9. N < D: Gram matrisi hilesi (N=60, D=2000) ===")
N2, D2, k2 = 60, 2000, 5
X2 = rng.normal(size=(N2, 8)) @ rng.normal(size=(8, D2)) + 0.1 * rng.normal(size=(N2, D2))
Xc2, _ = merkezle(X2)
t0 = time.perf_counter()
S2 = Xc2.T @ Xc2 / N2                     # (D, D) = 2000 x 2000
l_S, V_S = np.linalg.eigh(S2)
t_S = time.perf_counter() - t0
t0 = time.perf_counter()
G2 = Xc2 @ Xc2.T / N2                     # (N, N) = 60 x 60
l_G, C2 = np.linalg.eigh(G2)
l_G, C2 = l_G[::-1][:k2], C2[:, ::-1][:, :k2]
V_G = Xc2.T @ C2 / np.sqrt(N2 * l_G)      # v = Xc^T c / sqrt(N lam)
t_G = time.perf_counter() - t0
l_S, V_S = l_S[::-1][:k2], V_S[:, ::-1][:, :k2]
V_G_h, _ = isaret_hizala(V_G, V_S)
esik("Gram: max |lam_G - lam_S| / lam_1", np.max(np.abs(l_G - l_S)) / l_S[0], 1e-10)
esik("Gram: max |V_G - V_S| (işaret hizalı)", np.max(np.abs(V_G_h - V_S)), 1e-8)
esik("Gram: max |V_G^T V_G - I|", np.max(np.abs(V_G.T @ V_G - np.eye(k2))), 1e-10)
print(f"  süre: S yolu {t_S*1000:.0f} ms, Gram yolu {t_G*1000:.2f} ms")
print("  rütbe(Xc) =", np.linalg.matrix_rank(Xc2), " (N - 1 =", N2 - 1, ")")

# ---------------------------------------------------------------- 10
print("\n=== 10. Aykırı değer ve doğrusal olmayan yapı ===")
P = rng.normal(size=(200, 2)) * np.array([3.0, 0.5])    # x yönünde uzamış bulut
_, Vp, _ = pca_svd(P, 1)
P_ayk = np.vstack([P, [[0.0, 60.0]]])                   # tek aykırı nokta
_, Vp2, _ = pca_svd(P_ayk, 1)
print(f"  temiz veri: v1 ile x ekseni arası açı = {aci_derece(Vp[:, 0], np.array([1.0, 0])):.2f} derece")
print(f"  1 aykırı nokta (201'de 1): açı = {aci_derece(Vp2[:, 0], np.array([1.0, 0])):.2f} derece")
th = rng.uniform(0, 2 * np.pi, 400)
H = np.c_[np.cos(th), np.sin(th)] + 0.03 * rng.normal(size=(400, 2))   # çember
l_h, _, _ = pca_svd(H, 2)
print("  çember: açıklanan varyans oranı =", l_h / l_h.sum(), " k=1 göreli yeniden kurma hatası =", round(l_h[1] / l_h.sum(), 3))

fig, ax = plt.subplots(1, 3, figsize=(12, 3.8))
ax[0].scatter(P[:, 0], P[:, 1], s=6, c="#1f5fbf")
ax[0].scatter([0], [60], s=30, c="#b3261e")
m0, m1 = P.mean(0), P_ayk.mean(0)
for v, m, renk, ad in [(Vp[:, 0], m0, "#1a7f37", "temiz v1"), (Vp2[:, 0], m1, "#c2571a", "aykırılı v1")]:
    ax[0].plot([m[0] - 30 * v[0], m[0] + 30 * v[0]], [m[1] - 30 * v[1], m[1] + 30 * v[1]], c=renk, lw=2, label=ad)
ax[0].set_aspect("equal"); ax[0].set_xlim(-35, 35); ax[0].set_ylim(-10, 65)
ax[0].legend(fontsize=8, loc="center right"); ax[0].set_title("(a) Tek aykırı nokta v1'i döndürür", fontsize=10)
ax[1].scatter(H[:, 0], H[:, 1], s=6, c="#1f5fbf")
ax[1].set_aspect("equal"); ax[1].set_title("(b) Çember: oranlar %.2f / %.2f" % tuple(l_h / l_h.sum()), fontsize=10)
ax[2].bar(np.arange(1, D + 1), oran, color="#1f5fbf", label="oran")
ax[2].plot(np.arange(1, D + 1), kum, "o-", c="#c2571a", label="birikimli")
ax[2].axhline(0.95, ls="--", c="gray", lw=1)
ax[2].set_xlabel("bileşen i"); ax[2].set_ylim(0, 1.05); ax[2].legend(fontsize=8)
ax[2].set_title("(c) Açıklanan varyans (2. bölümdeki veri)", fontsize=10)
fig.tight_layout()
fig.savefig(CIKTI / "0003_pca.png", dpi=110)
print("  grafik: cikti/0003_pca.png")
