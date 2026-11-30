"""Ders 0006 — Bilgi kuramı: entropi, KL ve karşılıklı bilgi.

Bölümler:
  1. Elle örnek: entropi (nat, bit), perplexity, KL'nin simetrik olmaması
  2. H <= ln C: rastgele dağılımlar ve düzgün dağılım
  3. Jensen ve Gibbs eşitsizliği: rastgele örneklerle denetim
  4. Çapraz entropi = entropi + KL; en küçük çapraz entropi q = p'de
  5. Birleşik ve koşullu entropi, zincir kuralı, karşılıklı bilgi (üç yazım)
  6. Veri işleme eşitsizliği: Markov zinciri ve karşı örnek
  7. Sürekli (diferansiyel) entropi: Gauss, negatif değer, ölçekleme
  8. İki çok değişkenli Gauss arasında KL: kapalı biçim ve Monte Carlo
  9. Perplexity: unigram modeli, e^H ve 2^H
Yalnız CPU, birkaç saniye. Tohum sabit.
Çalıştırma: asama-1/.venv/Scripts/python.exe asama-1/kod/0006_bilgi_kurami.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from sklearn.metrics import mutual_info_score

CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
rng = np.random.default_rng(0)             # tohum sabit
np.set_printoptions(precision=6, suppress=True)


def esik(ad, deger, sinir):
    """Bir doğrulama satırı yazar: değer sınırın altındaysa TAMAM, değilse HATA."""
    durum = "TAMAM" if deger < sinir else "HATA"
    print(f"  {ad:<46s} {deger:.2e}  (< {sinir:.0e})  {durum}")


# ---------------------------------------------------------------- fonksiyonlar
def entropi(p, taban=np.e):
    """H(p) = -sum p ln p. 0 ln 0 = 0 kuralı: p = 0 olan terimler atlanır."""
    p = np.asarray(p, dtype=float)
    pz = p[p > 0]                          # destek (support): p > 0 olan durumlar
    return -np.sum(pz * np.log(pz)) / np.log(taban)


def capraz_entropi(p, q, taban=np.e):
    """H(p, q) = -sum p ln q. p > 0 iken q = 0 ise sonsuz."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    m = p > 0
    if np.any(q[m] == 0):
        return np.inf
    return -np.sum(p[m] * np.log(q[m])) / np.log(taban)


def kl(p, q, taban=np.e):
    """D_KL(p || q) = sum p ln(p/q). Yalnız p > 0 terimleri toplanır."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    m = p > 0
    if np.any(q[m] == 0):
        return np.inf
    return np.sum(p[m] * np.log(p[m] / q[m])) / np.log(taban)


def kosullu_entropi(pxy):
    """H(Y|X) = -sum_{x,y} p(x,y) ln p(y|x). pxy: satır x, sütun y."""
    px = pxy.sum(axis=1, keepdims=True)    # p(x), (|X|, 1)
    m = pxy > 0
    pyx = np.where(m, pxy / np.where(px > 0, px, 1), 1.0)   # p(y|x); m dışında 1 (ln 1 = 0)
    return -np.sum(pxy[m] * np.log(pyx[m]))


def karsilikli_bilgi(pxy):
    """I(X;Y) dört yoldan: tanım (KL), H(X)-H(X|Y), H(Y)-H(Y|X), H(X)+H(Y)-H(X,Y)."""
    px, py = pxy.sum(axis=1), pxy.sum(axis=0)
    i_kl = kl(pxy.ravel(), np.outer(px, py).ravel())         # D_KL(p(x,y) || p(x)p(y))
    hx, hy, hxy = entropi(px), entropi(py), entropi(pxy.ravel())
    i_1 = hx - kosullu_entropi(pxy.T)       # H(X|Y): satırı y olan tabloyla
    i_2 = hy - kosullu_entropi(pxy)
    i_3 = hx + hy - hxy
    return i_kl, i_1, i_2, i_3


def gauss_kl(mu0, S0, mu1, S1):
    """D_KL(N(mu0, S0) || N(mu1, S1)), kapalı biçim (ders, Bölüm 12)."""
    D = len(mu0)
    S1_ters = np.linalg.inv(S1)
    fark = mu1 - mu0
    _, logdet0 = np.linalg.slogdet(S0)     # ln det; det'i doğrudan almaktan kararlı
    _, logdet1 = np.linalg.slogdet(S1)
    return 0.5 * (np.trace(S1_ters @ S0) + fark @ S1_ters @ fark - D + logdet1 - logdet0)


def gauss_entropi(S):
    """h(N(mu, S)) = 1/2 ln((2 pi e)^D det S)."""
    D = S.shape[0]
    _, logdet = np.linalg.slogdet(S)
    return 0.5 * (D * np.log(2 * np.pi * np.e) + logdet)


def rastgele_dagilim(C, adet):
    """Dirichlet(1, ..., 1): olasılık simpleksinde düzgün rastgele dağılımlar, (adet, C)."""
    return rng.dirichlet(np.ones(C), size=adet)


# ---------------------------------------------------------------- 1
print("=== 1. Elle örnek ===")
p = np.array([0.5, 0.25, 0.25])
print("öz-bilgi -ln p (nat):", -np.log(p), " bit:", -np.log2(p))
H_nat, H_bit = entropi(p), entropi(p, 2)
print(f"H(p) = {H_nat:.6f} nat = {H_bit:.6f} bit   (H_nat / ln 2 = {H_nat / np.log(2):.6f})")
print(f"scipy.stats.entropy: {stats.entropy(p):.6f} nat, {stats.entropy(p, base=2):.6f} bit")
print(f"ln C = ln 3 = {np.log(3):.6f}")
print(f"perplexity: e^H_nat = {np.exp(H_nat):.6f}, 2^H_bit = {2 ** H_bit:.6f}")
a, b = np.array([0.5, 0.5]), np.array([0.9, 0.1])
print(f"KL(a||b) = {kl(a, b):.6f}  KL(b||a) = {kl(b, a):.6f}  (scipy: {stats.entropy(a, b):.6f}, {stats.entropy(b, a):.6f})")
print(f"H(a) = {entropi(a):.6f}  H(a,b) = {capraz_entropi(a, b):.6f}  H(a) + KL(a||b) = {entropi(a) + kl(a, b):.6f}")

# ---------------------------------------------------------------- 2
print("\n=== 2. H <= ln C ===")
C = 5
P = rastgele_dagilim(C, 100_000)
H_hepsi = np.array([entropi(r) for r in P])
print(f"C = {C}: ln C = {np.log(C):.6f}, 100000 rastgele dağılımda en büyük H = {H_hepsi.max():.6f}")
print(f"düzgün dağılım H = {entropi(np.full(C, 1 / C)):.6f}")
esik("ln C - H(düzgün)", abs(np.log(C) - entropi(np.full(C, 1 / C))), 1e-12)
print("H < ln C her rastgele dağılımda:", bool(np.all(H_hepsi < np.log(C))))
# Lagrange durağan noktası: -ln p_k - 1 - nu = 0 her k için; düzgün dağılımda sol taraf sabit
u = np.full(C, 1 / C)
print("düzgünde -ln p_k - 1 (hepsi eşit olmalı):", -np.log(u) - 1)

# ---------------------------------------------------------------- 3
print("\n=== 3. Jensen ve Gibbs ===")
x = rng.uniform(0.1, 5.0, size=(10_000, 4))                # her satır 4 nokta
w = rastgele_dagilim(4, 10_000)                             # her satır 4 ağırlık
sol = np.log(np.sum(w * x, axis=1))                         # ln E[x]
sag = np.sum(w * np.log(x), axis=1)                         # E[ln x]
print(f"Jensen (ln içbükey): min(ln E[x] - E[ln x]) = {np.min(sol - sag):.3e}  (>= 0 olmalı)")
Pp, Qq = rastgele_dagilim(6, 100_000), rastgele_dagilim(6, 100_000)
kl_hepsi = np.sum(Pp * np.log(Pp / Qq), axis=1)
print(f"Gibbs: 100000 rastgele (p, q) çiftinde min KL = {kl_hepsi.min():.3e}  (>= 0 olmalı)")
print("KL(p||p) =", kl(Pp[0], Pp[0]))
# ln x <= x - 1 ile ikinci ispat: -KL = sum p ln(q/p) <= sum p (q/p - 1) = 0
print(f"ln x <= x - 1 sınırı: max(ln x - (x-1)) = {np.max(np.log(x) - (x - 1)):.3e}  (<= 0 olmalı)")
print("destek sorunu: p = (0.5, 0.5), q = (1, 0): KL(p||q) =", kl([0.5, 0.5], [1.0, 0.0]),
      " KL(q||p) =", f"{kl([1.0, 0.0], [0.5, 0.5]):.6f}")

# ---------------------------------------------------------------- 4
print("\n=== 4. Çapraz entropi = entropi + KL ===")
p4 = np.array([0.6, 0.3, 0.1])
Q4 = rastgele_dagilim(3, 1000)
fark = np.array([capraz_entropi(p4, q) - entropi(p4) - kl(p4, q) for q in Q4])
esik("max |H(p,q) - H(p) - KL(p||q)|", np.max(np.abs(fark)), 1e-12)
# Gradyan inişi: q = softmax(z), H(p, q)'yu z'ye göre küçült. Gradyan softmax(z) - p (Aşama 3, Ders 0003)
z = np.zeros(3)
for t in range(2000):
    q = np.exp(z - z.max()); q /= q.sum()
    z -= 0.5 * (q - p4)
q = np.exp(z - z.max()); q /= q.sum()
print(f"2000 adım sonra q = {q}, H(p,q) = {capraz_entropi(p4, q):.6f}, H(p) = {entropi(p4):.6f}, KL = {kl(p4, q):.2e}")
esik("max |q - p|", np.max(np.abs(q - p4)), 1e-6)

# ---------------------------------------------------------------- 5
print("\n=== 5. Birleşik, koşullu entropi ve karşılıklı bilgi ===")
pxy = np.array([[1, 3], [3, 1]]) / 8.0          # PML1 §6.1.3: X = çift mi, Y = asal mı (n = 1..8)
px, py = pxy.sum(axis=1), pxy.sum(axis=0)
hx, hy, hxy = entropi(px), entropi(py), entropi(pxy.ravel())
hy_x, hx_y = kosullu_entropi(pxy), kosullu_entropi(pxy.T)
print(f"H(X) = {hx:.6f}  H(Y) = {hy:.6f}  H(X,Y) = {hxy:.6f} nat = {hxy / np.log(2):.4f} bit")
print(f"H(Y|X) = {hy_x:.6f} nat = {hy_x / np.log(2):.4f} bit   H(X|Y) = {hx_y:.6f}")
esik("zincir kuralı |H(X,Y) - H(X) - H(Y|X)|", abs(hxy - hx - hy_x), 1e-12)
ik = karsilikli_bilgi(pxy)
print("I(X;Y): KL, H(X)-H(X|Y), H(Y)-H(Y|X), H(X)+H(Y)-H(X,Y) =", np.array(ik),
      f" = {ik[0] / np.log(2):.4f} bit")
print(f"sklearn mutual_info_score (sayım tablosu [[1,3],[3,1]]): {mutual_info_score(None, None, contingency=np.array([[1, 3], [3, 1]])):.6f}")
# Rastgele 3x4 birleşik dağılım: dört yazım aynı mı? sklearn ile aynı mı?
sayim = rng.integers(1, 50, size=(3, 4))
pr = sayim / sayim.sum()
ir = np.array(karsilikli_bilgi(pr))
esik("3x4 tablo: dört yazımın en büyük farkı", np.ptp(ir), 1e-12)
esik("3x4 tablo: |I - sklearn|", abs(ir[0] - mutual_info_score(None, None, contingency=sayim)), 1e-12)
# Üç değişkenli zincir kuralı H(X1,X2,X3) = H(X1) + H(X2|X1) + H(X3|X1,X2)
p3 = rng.dirichlet(np.ones(24)).reshape(2, 3, 4)
h1 = entropi(p3.sum(axis=(1, 2)))
h2_1 = kosullu_entropi(p3.sum(axis=2))
h3_12 = kosullu_entropi(p3.reshape(6, 4))       # (x1, x2) çiftini tek değişken say
esik("3 değişkenli zincir kuralı farkı", abs(entropi(p3.ravel()) - h1 - h2_1 - h3_12), 1e-12)
print(f"H(Y|X) <= H(Y): {hy_x:.6f} <= {hy:.6f}")

# ---------------------------------------------------------------- 6
print("\n=== 6. Veri işleme eşitsizliği ===")


def ikili_kanal(e):
    """İkili simetrik kanal: girdiyi e olasılıkla çevirir. Satır girdi, sütun çıktı."""
    return np.array([[1 - e, e], [e, 1 - e]])


pX = np.array([0.5, 0.5])
K1, K2 = ikili_kanal(0.1), ikili_kanal(0.2)
pXY = pX[:, None] * K1                          # p(x, y) = p(x) p(y|x)
pXZ = pX[:, None] * (K1 @ K2)                   # p(z|x) = sum_y p(y|x) p(z|y): Markov
print("p(z|x) =\n", K1 @ K2, " (çevirme olasılığı 0.1*0.8 + 0.9*0.2 = 0.26)")
iXY, iXZ = karsilikli_bilgi(pXY)[0], karsilikli_bilgi(pXZ)[0]
print(f"I(X;Y) = {iXY:.6f}  I(X;Z) = {iXZ:.6f}  -> I(X;Z) <= I(X;Y): {iXZ <= iXY}")
print(f"kapalı biçim ln 2 - H_b(e): {np.log(2) - entropi([0.1, 0.9]):.6f}, {np.log(2) - entropi([0.26, 0.74]):.6f}")
# Zincir kuralıyla: I(X;Y) = I(X;Z) + I(X;Y|Z) ve I(X;Z|Y) = 0
pxyz = pX[:, None, None] * K1[:, :, None] * K2[None, :, :]    # p(x,y,z) = p(x)p(y|x)p(z|y)


def kosullu_mi(p, kosul_ekseni):
    """I(A;B|K) = sum_k p(k) I(A;B | K=k). p: 3 boyutlu tablo; kosul_ekseni K'nın ekseni."""
    p = np.moveaxis(p, kosul_ekseni, 0)
    toplam = 0.0
    for pk in p:                                # pk: K = k sabitken p(a, b, k)
        if pk.sum() > 0:
            toplam += pk.sum() * karsilikli_bilgi(pk / pk.sum())[0]
    return toplam


print(f"I(X;Z|Y) = {kosullu_mi(pxyz, 1):.3e} (Markov: 0)   I(X;Y|Z) = {kosullu_mi(pxyz, 2):.6f}")
esik("|I(X;Y) - I(X;Z) - I(X;Y|Z)|", abs(iXY - iXZ - kosullu_mi(pxyz, 2)), 1e-12)
# 1000 rastgele Markov zinciri X(3) -> Y(4) -> Z(3)
ihlal, en_kucuk_bosluk = 0, np.inf
for _ in range(1000):
    pX_ = rng.dirichlet(np.ones(3))
    A_ = rng.dirichlet(np.ones(4), size=3)       # p(y|x), satırlar toplamı 1
    B_ = rng.dirichlet(np.ones(3), size=4)       # p(z|y)
    i_xy = karsilikli_bilgi(pX_[:, None] * A_)[0]
    i_xz = karsilikli_bilgi(pX_[:, None] * (A_ @ B_))[0]
    ihlal += i_xz > i_xy + 1e-12
    en_kucuk_bosluk = min(en_kucuk_bosluk, i_xy - i_xz)
print(f"1000 rastgele Markov zinciri: ihlal sayısı = {ihlal}, min(I(X;Y) - I(X;Z)) = {en_kucuk_bosluk:.3e}")
# Karşı örnek: Z doğrudan X'e bakar (Y'den geçmez), Markov koşulu bozulur
pXZ_dogrudan = pX[:, None] * ikili_kanal(0.0)    # Z = X
print(f"Markov değil (Z = X): I(X;Z) = {karsilikli_bilgi(pXZ_dogrudan)[0]:.6f} > I(X;Y) = {iXY:.6f}")

# ---------------------------------------------------------------- 7
print("\n=== 7. Sürekli (diferansiyel) entropi ===")
for s2 in [1.0, 0.1, 1 / (2 * np.pi * np.e), 0.01]:
    h = 0.5 * np.log(2 * np.pi * np.e * s2)
    print(f"sigma^2 = {s2:.6f}: h = {h:+.6f}  scipy: {stats.norm(scale=np.sqrt(s2)).entropy():+.6f}")
print(f"sınır 1/(2 pi e) = {1 / (2 * np.pi * np.e):.6f}")
S = 200_000
xs = rng.normal(0.0, 0.1, size=S)                       # sigma = 0.1, sigma^2 = 0.01
eksi_log = -stats.norm(scale=0.1).logpdf(xs)
print(f"Monte Carlo h(N(0, 0.01)) = {eksi_log.mean():+.6f} ± {eksi_log.std(ddof=1) / np.sqrt(S):.6f} (S = {S})")
M = rng.normal(size=(3, 3)); Sg = M @ M.T + 0.5 * np.eye(3)
print(f"3 boyut: formül {gauss_entropi(Sg):.6f}  scipy {stats.multivariate_normal(cov=Sg).entropy():.6f}")
esik("|formül - scipy| (3 boyut)", abs(gauss_entropi(Sg) - stats.multivariate_normal(cov=Sg).entropy()), 1e-12)
print(f"ölçekleme h(aX) = h(X) + ln|a|, a = 3: {0.5 * np.log(2 * np.pi * np.e * 9):.6f} = {0.5 * np.log(2 * np.pi * np.e) + np.log(3):.6f}")
# Kesikli yaklaşım: genişliği Delta olan kutularla H(X_Delta) ~ h(X) - ln Delta
for Delta in [0.5, 0.1, 0.01]:
    kenar = np.arange(-10, 10 + Delta, Delta)
    pk = np.diff(stats.norm.cdf(kenar))
    print(f"Delta = {Delta}: H(X_Delta) = {entropi(pk):.6f}  h(X) - ln Delta = {0.5 * np.log(2 * np.pi * np.e) - np.log(Delta):.6f}")

# ---------------------------------------------------------------- 8
print("\n=== 8. İki Gauss arasında KL: kapalı biçim ve Monte Carlo ===")
print(f"1 boyut: KL(N(0,1) || N(1,4)) = {gauss_kl(np.zeros(1), np.eye(1), np.ones(1), 4 * np.eye(1)):.6f}"
      f"  KL(N(1,4) || N(0,1)) = {gauss_kl(np.ones(1), 4 * np.eye(1), np.zeros(1), np.eye(1)):.6f}")
D = 3
mu0, mu1 = rng.normal(size=D), rng.normal(size=D)
M0, M1 = rng.normal(size=(D, D)), rng.normal(size=(D, D))
S0, S1 = M0 @ M0.T + 0.5 * np.eye(D), M1 @ M1.T + 0.5 * np.eye(D)
print("mu0 =", mu0, " mu1 =", mu1)
N0, N1 = stats.multivariate_normal(mu0, S0), stats.multivariate_normal(mu1, S1)
S = 1_000_000
for ad, (Na, Nb, ka) in {"KL(N0||N1)": (N0, N1, gauss_kl(mu0, S0, mu1, S1)),
                         "KL(N1||N0)": (N1, N0, gauss_kl(mu1, S1, mu0, S0))}.items():
    xm = Na.rvs(size=S, random_state=rng)                     # x_s ~ N_a
    r = Na.logpdf(xm) - Nb.logpdf(xm)                         # ln N_a(x_s) - ln N_b(x_s)
    mc, se = r.mean(), r.std(ddof=1) / np.sqrt(S)             # ortalama ve standart hata
    z_skor = abs(mc - ka) / se
    print(f"{ad}: kapalı biçim {ka:.6f}  MC {mc:.6f} ± {se:.6f} (S = {S})  |fark|/SE = {z_skor:.2f}  "
          f"{'TAMAM' if z_skor < 4 else 'HATA'} (< 4)")
# Özel durum: KL(N(mu, diag(s^2)) || N(0, I)) = 1/2 sum(s^2 + mu^2 - 1 - ln s^2)
m_, s_ = np.array([0.3, -1.0]), np.array([0.5, 2.0])
ozel = 0.5 * np.sum(s_ ** 2 + m_ ** 2 - 1 - np.log(s_ ** 2))
esik("standart normale KL: özel formül - genel formül", abs(ozel - gauss_kl(m_, np.diag(s_ ** 2), np.zeros(2), np.eye(2))), 1e-12)
# Grafik için: KL(N0||N1) MC tahmininin S ile yakınsaması
xm = N0.rvs(size=S, random_state=np.random.default_rng(1))
r = N0.logpdf(xm) - N1.logpdf(xm)
k01 = gauss_kl(mu0, S0, mu1, S1)

# ---------------------------------------------------------------- 9
print("\n=== 9. Perplexity ===")
C9 = 10
p_dogru = rng.dirichlet(np.ones(C9))                          # gerçek unigram dağılımı
belge = rng.choice(C9, size=100_000, p=p_dogru)               # N = 100000 belirteç
for ad, q in {"q = p (doğru model)": p_dogru, "q = düzgün": np.full(C9, 1 / C9),
              "q = karışık": 0.7 * p_dogru + 0.3 * rng.dirichlet(np.ones(C9))}.items():
    h_ce = -np.mean(np.log(q[belge]))                         # -1/N sum ln q(x_n)
    geo = np.exp(np.mean(np.log(1 / q[belge])))               # 1/q'ların geometrik ortalaması
    print(f"{ad:<22s} H_ce = {h_ce:.4f} nat  e^H = {np.exp(h_ce):.4f}  2^(H/ln2) = {2 ** (h_ce / np.log(2)):.4f}  geo. ort. = {geo:.4f}")
p_emp = np.bincount(belge, minlength=C9) / len(belge)        # belgenin ampirik dağılımı p_D
print(f"alt sınır e^H(p_D) = {np.exp(entropi(p_emp)):.4f} (q = p_D ile ulaşılır); "
      f"gerçek kaynağın e^H(p) = {np.exp(entropi(p_dogru)):.4f}; düzgün modelde perplexity = C = {C9}")

# ---------------------------------------------------------------- grafikler
th = np.linspace(1e-4, 1 - 1e-4, 400)
Hb = -(th * np.log(th) + (1 - th) * np.log(1 - th))           # nat
ileri = 0.5 * np.log(0.5 / th) + 0.5 * np.log(0.5 / (1 - th))  # KL(Ber(0.5) || Ber(theta))
ters = th * np.log(th / 0.5) + (1 - th) * np.log((1 - th) / 0.5)  # KL(Ber(theta) || Ber(0.5))
fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.0, 3.6), dpi=120)
a1.plot(th, Hb / np.log(2), label="H(θ) bit")
a1.plot(th, Hb, label="H(θ) nat")
a1.axhline(np.log(2), color="gray", lw=0.8, ls=":")
a1.set_xlabel("θ = p(X = 1)"); a1.set_ylabel("entropi"); a1.legend(); a1.set_title("İkili entropi")
a2.plot(th, ileri, label="KL(Ber(0.5) || Ber(θ))")
a2.plot(th, ters, label="KL(Ber(θ) || Ber(0.5))")
a2.set_ylim(0, 2.0); a2.set_xlabel("θ"); a2.set_ylabel("nat"); a2.legend(); a2.set_title("KL simetrik değil")
fig.tight_layout()
fig.savefig(CIKTI / "0006_entropi_kl.png")

fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.0, 3.6), dpi=120)
n = np.arange(1, S + 1)
ort = np.cumsum(r) / n
se_n = r.std(ddof=1) / np.sqrt(n)
idx = np.unique(np.logspace(1, np.log10(S), 300).astype(int)) - 1
a1.plot(n[idx], ort[idx], label="Monte Carlo ortalaması")
a1.fill_between(n[idx], (k01 - 2 * se_n)[idx], (k01 + 2 * se_n)[idx], alpha=0.25, label="kapalı biçim ± 2 SE")
a1.axhline(k01, color="k", lw=0.8, label="kapalı biçim")
a1.set_xscale("log"); a1.set_xlabel("örnek sayısı S"); a1.set_ylabel("KL(N0 || N1), nat")
a1.legend(fontsize=8); a1.set_title("Gauss KL: MC → kapalı biçim")
s2 = np.logspace(-3, 1, 300)
a2.plot(s2, 0.5 * np.log(2 * np.pi * np.e * s2))
a2.axhline(0, color="gray", lw=0.8)
a2.axvline(1 / (2 * np.pi * np.e), color="gray", lw=0.8, ls="--")
a2.set_xscale("log"); a2.set_xlabel("σ²"); a2.set_ylabel("h, nat"); a2.set_title("Gauss entropisi ½ ln(2πeσ²)")
fig.tight_layout()
fig.savefig(CIKTI / "0006_gauss.png")
print("\nPNG:", "0006_entropi_kl.png", "0006_gauss.png")
