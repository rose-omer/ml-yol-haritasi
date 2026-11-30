"""Ders 0012 — PAC öğrenme ve VC boyutu.

Bölümler:
  1. Elle örnek: Hoeffding, sonlu sınıf örnek sayıları, ε(N, δ)
  2. Hoeffding sınırını Monte Carlo ile doğrula (tek hipotez)
  3. Sonlu sınıf: birleşim sınırı ve ERM'nin seçtiği hipotez
  4. Parçalama: 2B doğrusal sınıflandırıcı, bütün etiketlemeleri say
  5. Büyüme fonksiyonu ve Sauer-Shelah önsavı (eşik, aralık, 2B doğru)
  6. VC sınırı sayıları: UML Teorem 6.11 ve sqrt(d ln N / N)
  7. Yapısal risk en küçültme: ağırlıklı ceza tablosu
  8. Boş (vacuous) sınır: milyonlarca parametreli ağ
Yalnız CPU, yaklaşık 10 saniye. Tohum sabit.
"""
from itertools import product
from math import comb, e, log, sqrt, pi
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linprog

CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
rng = np.random.default_rng(0)             # tohum sabit
np.set_printoptions(precision=6, suppress=True)


def hoeffding(N, eps, aralik=1.0):
    """UML Önsav 4.5: P[|ort - mu| > eps] <= 2 exp(-2 N eps^2 / (b-a)^2)."""
    return 2 * np.exp(-2 * N * eps**2 / aralik**2)


def eps_sonlu(N, H, delta):
    """Sonlu sınıf, kayıp [0,1]: olasılık >= 1-delta ile her h için |L_D - L_S| <= bu değer."""
    return np.sqrt(np.log(2 * H / delta) / (2 * N))


def ayrilabilir_mi(X, y):
    """y_i (w^T x_i + b) >= 1 koşulunu sağlayan (w, b) var mı? Doğrusal programla sına."""
    n, d = X.shape
    # Değişken z = (w_1..w_d, b). Koşul: -y_i (x_i^T w + b) <= -1.
    A = -y[:, None] * np.hstack([X, np.ones((n, 1))])
    sonuc = linprog(c=np.zeros(d + 1), A_ub=A, b_ub=-np.ones(n),
                    bounds=[(None, None)] * (d + 1), method="highs")
    return sonuc.status == 0               # 0: uygun çözüm bulundu, 2: çözüm yok


def etiketleme_say(X):
    """X'in 2^N etiketlemesinden kaçı bir doğruyla elde edilir? (sayı, başarısız listesi)"""
    tamam, olmayan = 0, []
    for etiket in product([-1, 1], repeat=len(X)):
        if ayrilabilir_mi(X, np.array(etiket, dtype=float)):
            tamam += 1
        else:
            olmayan.append(etiket)
    return tamam, olmayan


def sauer(N, d):
    """UML Önsav 6.10 sağ tarafı: sum_{i=0}^{d} C(N, i)."""
    return sum(comb(N, i) for i in range(d + 1))


def teorem_6_11(N, d, delta):
    """UML Teorem 6.11 + Sauer: (4 + sqrt(ln tau(2N))) / (delta sqrt(2N)).
    2N > d + 1 ise ln tau(2N) <= d ln(2eN/d); değilse tau(2N) <= 2^(2N)."""
    ln_tau = d * log(2 * e * N / d) if 2 * N > d + 1 else 2 * N * log(2)
    return (4 + sqrt(ln_tau)) / (delta * sqrt(2 * N))


# ---------------------------------------------------------------- 1
print("=== 1. Elle örnek ===")
print(f"Hoeffding N=100, eps=0.1: 2 exp(-2) = {hoeffding(100, 0.1):.6f}")
print(f"tek hipotez eps(N=100, delta=0.05) = sqrt(ln(40)/200) = {eps_sonlu(100, 1, 0.05):.6f}")
H, delta, eps = 1000, 0.05, 0.05
n_ger = log(H / delta) / eps
n_uc = log(2 * H / delta) / (2 * eps**2)
n_ag = 2 * log(2 * H / delta) / eps**2
print(f"|H|=1000, delta=0.05, eps=0.05: ln(|H|/delta) = {log(H / delta):.6f}, "
      f"ln(2|H|/delta) = {log(2 * H / delta):.6f}")
print(f"  gerçekleştirilebilir (Sonuç 2.3): N >= {n_ger:.4f} -> {int(np.ceil(n_ger))}")
print(f"  düzgün yakınsama (Sonuç 4.6): N >= {n_uc:.4f} -> {int(np.ceil(n_uc))}")
print(f"  agnostik PAC (Sonuç 4.6): N >= {n_ag:.4f} -> {int(np.ceil(n_ag))}")
print(f"  N=1000 için eps = {eps_sonlu(1000, H, delta):.6f}")

# ---------------------------------------------------------------- 2
print("\n=== 2. Hoeffding Monte Carlo (Bernoulli p=0.5, T=200000 deneme) ===")
p, T = 0.5, 200_000
eps_izgara = np.array([0.02, 0.05, 0.08, 0.1, 0.15, 0.2])
hepsi_altinda = True
olcum = {}
for N in [10, 100, 1000]:
    ort = rng.binomial(N, p, size=T) / N   # her deneme: N Bernoulli'nin ortalaması
    fark = np.abs(ort - p)
    # fark, 1/N'nin katıdır; 1e-12 payı kayan nokta eşitliğini (0.52 - 0.5 > 0.02) dışarıda tutar.
    frek = np.array([(fark > ep + 1e-12).mean() for ep in eps_izgara])
    sinir = hoeffding(N, eps_izgara)
    olcum[N] = (fark, frek)
    hepsi_altinda &= bool(np.all(frek <= sinir))
    print(f"N={N}")
    for ep, f, s in zip(eps_izgara, frek, sinir):
        print(f"  eps={ep:<5} ölçülen P={f:.5f}  sınır={min(s, 9.99):.5f}  {'tamam' if f <= s else 'AŞTI'}")
    e_N = eps_sonlu(N, 1, 0.05)
    print(f"  eps(N, 0.05) = {e_N:.4f}; |ort - p| <= eps oranı = {(fark <= e_N).mean():.4f} (>= 0.95 olmalı)")
print("bütün ölçümler sınırın altında mı?", hepsi_altinda)

# PNG 1: N = 10, 100, 1000 için ölçülen kuyruk olasılığı ve Hoeffding sınırı
fig, ax = plt.subplots(figsize=(6.4, 3.8))
ep_ince = np.linspace(0.005, 0.25, 200)
for N, renk in [(10, "C2"), (100, "C0"), (1000, "C1")]:
    fark = olcum[N][0]
    ax.semilogy(ep_ince, [(fark > ep + 1e-12).mean() for ep in ep_ince], color=renk, label=f"ölçülen, N={N}")
    ax.semilogy(ep_ince, np.minimum(hoeffding(N, ep_ince), 1), "--", color=renk, label=f"2exp(-2Nε²), N={N}")
ax.set_ylim(1e-5, 1.5)
ax.set_xlabel("ε")
ax.set_ylabel("P(|ortalama − μ| > ε)")
ax.set_title("Hoeffding sınırı ve Monte Carlo (Bernoulli 0,5; 200 000 deneme)")
ax.legend(fontsize=7, ncol=2)
fig.tight_layout()
fig.savefig(CIKTI / "0012_hoeffding.png", dpi=130)
plt.close(fig)

# ---------------------------------------------------------------- 3
print("\n=== 3. Sonlu sınıf: birleşim sınırı (eşikler, k=101, gürültü 0.2) ===")
# x ~ U[0,1]; temiz etiket 1[x < 0.5]; etiket 0.2 olasılıkla çevrilir.
# h_a(x) = 1[x < a]. Gerçek risk: L_D(h_a) = 0.2 + 0.6 |a - 0.5|.
k, N, T3, delta = 101, 500, 4000, 0.05
a = np.linspace(0, 1, k)
L_D = 0.2 + 0.6 * np.abs(a - 0.5)
sup_fark = np.empty(T3)
tek_fark = np.empty(T3)                    # önceden seçilmiş tek hipotez: a = 0.3
erm_fark = np.empty(T3)                    # ERM'nin seçtiği hipotezin açığı
erm_risk = np.empty(T3)
j_tek = 30
for t in range(T3):
    x = rng.random(N)
    y = (x < 0.5) ^ (rng.random(N) < 0.2)
    tahmin = x[:, None] < a[None, :]       # N x k: her eşik için tahminler
    L_S = (tahmin != y[:, None]).mean(axis=0)
    sup_fark[t] = np.abs(L_D - L_S).max()
    tek_fark[t] = abs(L_D[j_tek] - L_S[j_tek])
    j = np.argmin(L_S)                     # ERM
    erm_fark[t] = L_D[j] - L_S[j]
    erm_risk[t] = L_D[j]
e_tek, e_H = eps_sonlu(N, 1, delta), eps_sonlu(N, k, delta)
print(f"eps tek = sqrt(ln(2/0.05)/(2*500)) = {e_tek:.4f}; eps sınıf = sqrt(ln(2*101/0.05)/(2*500)) = {e_H:.4f}")
print(f"P(|açık(h_0.3)| > eps tek)     = {(tek_fark > e_tek).mean():.4f}  (<= 0.05 olmalı)")
print(f"P(sup_h |açık| > eps tek)      = {(sup_fark > e_tek).mean():.4f}  (tek hipotez sınırı sup için yetmez)")
print(f"P(sup_h |açık| > eps sınıf)    = {(sup_fark > e_H).mean():.4f}  (<= 0.05 olmalı)")
print(f"ERM hipotezinin açığı L_D - L_S: ortalama {erm_fark.mean():.4f}, "
      f"P(> eps tek) = {(erm_fark > e_tek).mean():.4f}")
print(f"ERM riski: ortalama {erm_risk.mean():.4f}, en iyi {L_D.min():.4f}; "
      f"P(L_D(ERM) > min + 2 eps sınıf) = {(erm_risk > L_D.min() + 2 * e_H).mean():.4f}")

print("\n--- 3b. 1000 rastgele sınıflandırıcı, rastgele etiket (her h için L_D = 0.5) ---")
# Tahminler ve etiketler bağımsız yazı-tura: her h'nin hata sayısı bağımsız Binom(N, 1/2).
k2, T3b = 1000, 2000
L_S2 = rng.binomial(N, 0.5, size=(T3b, k2)) / N
sup2 = np.abs(L_S2 - 0.5).max(axis=1)
erm2 = 0.5 - L_S2.min(axis=1)              # ERM'nin seçtiği h: L_D - L_S
e_H2 = eps_sonlu(N, k2, delta)
print(f"eps tek = {e_tek:.4f}; eps sınıf (|H|=1000) = sqrt(ln(40000)/(2*500)) = {e_H2:.4f}")
print(f"P(sup_h |açık| > eps tek)   = {(sup2 > e_tek).mean():.4f}")
print(f"P(sup_h |açık| > eps sınıf) = {(sup2 > e_H2).mean():.4f}  (<= 0.05 olmalı)")
print(f"ERM: eğitim hatası ortalama {L_S2.min(axis=1).mean():.4f}, gerçek risk 0.5; "
      f"açık ortalama {erm2.mean():.4f}, P(açık > eps tek) = {(erm2 > e_tek).mean():.4f}")

# ---------------------------------------------------------------- 4
print("\n=== 4. Parçalama: 2B doğrusal sınıflandırıcı sign(w^T x + b) ===")
X3 = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
s3, _ = etiketleme_say(X3)
print(f"3 nokta (0,0),(1,0),(0,1): {s3} / 8 etiketleme  -> parçalanır: {s3 == 8}")
# Elle kurulan (w, b): b = y0/2, w_i = y_i - b; o zaman w^T e_i + b = y_i.
elle_dogru = True
for y0, y1, y2 in product([-1, 1], repeat=3):
    b = y0 / 2
    w = np.array([y1 - b, y2 - b])
    skor = X3 @ w + b
    elle_dogru &= bool(np.all(np.sign(skor) == [y0, y1, y2]))
print("elle formül (b=y0/2, w_i=y_i-b) 8 etiketlemenin hepsini veriyor mu?", elle_dogru)
X3d = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
s3d, ol3d = etiketleme_say(X3d)
print(f"3 doğrusal nokta (0,0),(1,0),(2,0): {s3d} / 8; olmayanlar: {ol3d}")
X4 = np.array([[0.0, 0.0], [1.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
s4, ol4 = etiketleme_say(X4)
print(f"4 nokta kare (0,0),(1,1),(1,0),(0,1): {s4} / 16; olmayanlar: {ol4}")
Xi = np.array([[0.0, 0.0], [4.0, 0.0], [0.0, 4.0], [1.0, 1.0]])
si, oli = etiketleme_say(Xi)
print(f"4 nokta, biri üçgenin içinde: {si} / 16; olmayanlar: {oli}")
en_cok4 = 0
for _ in range(200):                       # 200 rastgele 4'lü: hiçbiri parçalanmamalı
    s, _ = etiketleme_say(rng.normal(size=(4, 2)))
    en_cok4 = max(en_cok4, s)
print(f"200 rastgele 4'lü küme: en çok {en_cok4} / 16 etiketleme -> hiçbiri parçalanmaz: {en_cok4 < 16}")
# Doğrusal bağımlılık (ispattaki a katsayıları): artırılmış vektörler (1, x)
Z = np.hstack([np.ones((4, 1)), X4])
print("artırılmış (1,x) vektörleri için a = (1, 1, -1, -1): sum a_i z_i =", np.array([1, 1, -1, -1]) @ Z)

# ---------------------------------------------------------------- 5
print("\n=== 5. Büyüme fonksiyonu ve Sauer-Shelah ===")
def esik_say(xs):
    """h_a(x) = 1[x < a]: sıralı noktalarda kaç farklı etiketleme?"""
    sinirlar = np.concatenate([[xs.min() - 1], (xs[:-1] + xs[1:]) / 2, [xs.max() + 1]])
    return len({tuple((xs < s).astype(int)) for s in sinirlar})

def aralik_say(xs):
    """h_{a,b}(x) = 1[a < x < b]: kaç farklı etiketleme? (boş etiketleme dahil)"""
    sinirlar = np.concatenate([[xs.min() - 1], (xs[:-1] + xs[1:]) / 2, [xs.max() + 1]])
    kume = {tuple(np.zeros(len(xs), dtype=int))}
    for i in range(len(sinirlar)):
        for j in range(i + 1, len(sinirlar)):
            kume.add(tuple(((xs > sinirlar[i]) & (xs < sinirlar[j])).astype(int)))
    return len(kume)

print(" N | eşik  Sauer d=1 | aralık  Sauer d=2 | 2B doğru  Sauer d=3 |  2^N")
dogru_say, sauer3 = [], []
Xr = rng.normal(size=(8, 2))               # genel konumda 8 nokta
for N in range(1, 9):
    xs = np.sort(rng.random(N))
    s_dogru, _ = etiketleme_say(Xr[:N])
    dogru_say.append(s_dogru)
    sauer3.append(sauer(N, 3))
    print(f"{N:2d} | {esik_say(xs):4d}  {sauer(N, 1):9d} | {aralik_say(xs):6d}  {sauer(N, 2):9d} | "
          f"{s_dogru:8d}  {sauer(N, 3):9d} | {2**N:4d}")
print("her N için 2B doğru sayısı <= Sauer(N, 3)?", all(a_ <= b_ for a_, b_ in zip(dogru_say, sauer3)))
print(f"N=8: Sauer {sauer(8, 3)} <= (eN/d)^d = (8e/3)^3 = {(e * 8 / 3) ** 3:.1f}")

fig, ax = plt.subplots(figsize=(6.4, 3.8))
Ns = np.arange(1, 9)
ax.semilogy(Ns, 2.0**Ns, "k-o", ms=4, label="2^N (bütün etiketlemeler)")
ax.semilogy(Ns, sauer3, "C1--s", ms=4, label="Sauer sınırı, d = 3")
ax.semilogy(Ns, dogru_say, "C0-^", ms=5, label="2B doğru: genel konumda sayılan")
ax.axvline(3, color="gray", lw=0.8, ls=":")
ax.text(3.1, 150, "VC boyutu = 3", fontsize=8, color="gray")
ax.set_xlabel("nokta sayısı N")
ax.set_ylabel("etiketleme sayısı")
ax.set_title("Büyüme fonksiyonu: N ≤ 3'te üstel, sonra polinom")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(CIKTI / "0012_buyume.png", dpi=130)
plt.close(fig)

# ---------------------------------------------------------------- 6
print("\n=== 6. VC sınırı sayıları (d=3, delta=0.05) ===")
d, delta = 3, 0.05
for N in [100, 1000, 10_000, 100_000, 1_000_000]:
    print(f"N={N:>8}: Teorem 6.11 = {teorem_6_11(N, d, delta):.4f} | "
          f"sqrt(d ln N / N) = {sqrt(d * log(N) / N):.4f}")
N = 1000
ln_tau = d * log(2 * e * N / d)
print(f"elle denetim N=1000: ln(2eN/d) = {log(2 * e * N / d):.4f}, d ln(...) = {ln_tau:.4f}, "
      f"pay = {4 + sqrt(ln_tau):.4f}, payda = {delta * sqrt(2 * N):.4f}")
N = 1000
while teorem_6_11(N, d, delta) > 0.1:      # Teorem 6.11'in 0.1'e indiği en küçük N (2 katla, sonra ikili ara)
    N *= 2
alt, ust = N // 2, N
while ust - alt > 1:
    orta = (alt + ust) // 2
    alt, ust = (orta, ust) if teorem_6_11(orta, d, delta) > 0.1 else (alt, orta)
print(f"Teorem 6.11 <= 0.1 için en küçük N = {ust:,}")

# ---------------------------------------------------------------- 7
print("\n=== 7. SRM: H_n sonlu, |H_n| = 2^(10 n), w(n) = 6/(pi^2 n^2), N=10000, delta=0.05 ===")
N, delta = 10_000, 0.05
L_S_ornek = [0.30, 0.18, 0.12, 0.10, 0.095, 0.093]   # varsayımsal ERM eğitim riskleri
en_iyi = None
for n, ls in enumerate(L_S_ornek, start=1):
    w_n = 6 / (pi**2 * n**2)
    ceza = sqrt((10 * n * log(2) + log(2 / (w_n * delta))) / (2 * N))
    print(f"n={n}: w(n)={w_n:.4f}  ceza eps_n = {ceza:.4f}  L_S={ls:.3f}  toplam = {ls + ceza:.4f}")
    if en_iyi is None or ls + ceza < en_iyi[1]:
        en_iyi = (n, ls + ceza)
print(f"SRM seçimi: n = {en_iyi[0]} (toplam {en_iyi[1]:.4f}); ERM seçimi: n = {len(L_S_ornek)} (en küçük L_S)")

# ---------------------------------------------------------------- 8
print("\n=== 8. Boş sınır: P = 1e7 parametre, N = 50000 ===")
P, N, delta = 10**7, 50_000, 0.05
print(f"sqrt(P ln N / N) = {sqrt(P * log(N) / N):.2f}  (0-1 kayıpta açık en çok 1)")
print(f"N < P: Sauer'in (eN/d)^d biçimi kullanılamaz; tau(2N) <= 2^(2N) ile Teorem 6.11 = "
      f"{teorem_6_11(N, P, delta):.2f}")
print(f"karşılaştırma: P=100 olsaydı sqrt(P ln N / N) = {sqrt(100 * log(N) / N):.4f}")
print("\nPNG:", "0012_hoeffding.png", "0012_buyume.png")
