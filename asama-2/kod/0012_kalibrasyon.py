"""Ders 0012 — Kalibrasyon: ECE, reliability diyagramı, sıcaklık ölçeklemesi (kalibrasyon).

Bölümler:
  1. Elle örnek: 10 tahminde eşit genişlik ve eşit kütle kutularıyla ECE ve MCE; 8 noktada PAV;
     3 sınıflı logit'te sıcaklık; 4 noktalı ikili örnekte NLL'nin beta'ya göre türevi
  2. ECE kestiricisinin kutu sayısına bağlı yanlılığı: kalibre ve kalibre olmayan benzetim
  3. Aşırı güvenli MLP (5 sınıf): sıcaklık ölçeklemesi (altın oran araması, sıfırdan);
     sklearn CalibratedClassifierCV(method="temperature") ile karşılaştırma; doğruluk değişmez;
     en üst etiket ve sınıf bazlı ECE
  4. Kapasite ve L2 cezası: MLP genişliği, derinliği ve alpha'nın ECE'ye etkisi (GUO Şekil 2'nin küçük benzeri)
  5. İkili sınıflandırıcılar: lojistik regresyon, rastgele orman, AdaBoost, gradient boosting;
     Platt (Newton, sıfırdan), isotonic (PAV, sıfırdan), sıcaklık; sklearn IsotonicRegression ve
     CalibratedClassifierCV (isotonic, sigmoid) ile karşılaştırma; AUC değişimi
  6. Kalibrasyon kümesi: eğitim kümesinde kalibre etmek; kalibrasyon kümesi boyutu ve isotonic'in aşırı öğrenmesi
  7. Kalibrasyon ve ayırma gücü: Brier ayrıştırması (REL, RES, UNC; Ders 0010), sabit tahminci
Yalnız CPU, tohum sabit, yaklaşık 4-7 dakika (çoğu MLP eğitimi). Grafikler PNG (kod/cikti/0012_*.png).
"""
import sys
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit, logsumexp, softmax
from sklearn.calibration import CalibratedClassifierCV
from sklearn.datasets import make_classification
from sklearn.ensemble import (AdaBoostClassifier, HistGradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.exceptions import ConvergenceWarning
from sklearn.frozen import FrozenEstimator
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPClassifier

sys.stdout.reconfigure(encoding="utf-8")   # Windows konsolunda θ, β gibi harfler için
warnings.filterwarnings("ignore", category=ConvergenceWarning)   # MLP bilerek uzun eğitilir
CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
np.set_printoptions(precision=4, suppress=True)
BASLA = time.perf_counter()


# ================================================================ ölçütler
def kutu_indeksi(s, M, kutu="genislik"):
    """Her skora kutu numarası (0..M-1) verir.
    genislik: GUO §2, I_m = ((m-1)/M, m/M]  ->  m-1 = ceil(s*M) - 1; s = 0 ilk kutuya girer.
    kutle   : skorlar sıralanır ve M ardışık, eşit sayılı parçaya bölünür (eşit kütle)."""
    if kutu == "genislik":
        return np.clip(np.ceil(s * M).astype(int) - 1, 0, M - 1)
    idx = np.empty(len(s), dtype=int)
    sira = np.argsort(s, kind="stable")
    for m, parca in enumerate(np.array_split(sira, M)):
        idx[parca] = m
    return idx


def kalibrasyon_tablosu(s, o, M=15, kutu="genislik"):
    """s: güven (skor), o: 0/1 sonuç. Dolu her kutu için |B_m|, conf(B_m), acc(B_m) (GUO §2)."""
    idx = kutu_indeksi(s, M, kutu)
    n = np.bincount(idx, minlength=M)
    top_s = np.bincount(idx, weights=s, minlength=M)
    top_o = np.bincount(idx, weights=o, minlength=M)
    dolu = n > 0                                   # boş kutunun ağırlığı 0; toplamdan düşer
    return n[dolu], top_s[dolu] / n[dolu], top_o[dolu] / n[dolu]


def ece_mce(s, o, M=15, kutu="genislik"):
    """ECE = sum_m |B_m|/n |acc - conf| (GUO (3)); MCE = max_m |acc - conf| (GUO (5))."""
    n, conf, acc = kalibrasyon_tablosu(s, o, M, kutu)
    fark = np.abs(acc - conf)
    return float(np.sum(n / n.sum() * fark)), float(fark.max())


def ece_ikili(p, y, M=15, kutu="genislik"):
    """İkili, pozitif sınıf: skor p = P(Y=1), sonuç y."""
    return ece_mce(p, y.astype(float), M, kutu)[0]


def ece_ust_etiket(P, y, M=15, kutu="genislik"):
    """En üst etiket (top-label): skor max_k P_k, sonuç 1(argmax = y) (GUO (1)-(3))."""
    return ece_mce(P.max(1), (P.argmax(1) == y).astype(float), M, kutu)[0]


def ece_sinif_bazli(P, y, M=15, kutu="genislik"):
    """Sınıf bazlı: her k için (P_k, 1(y = k)) ikili problemi; C ECE'nin ortalaması."""
    return float(np.mean([ece_mce(P[:, k], (y == k).astype(float), M, kutu)[0]
                          for k in range(P.shape[1])]))


def brier(p, y):
    """İkili Brier: (1/N) sum (p - y)^2 (sklearn brier_score_loss ile aynı ölçek)."""
    return float(np.mean((p - y) ** 2))


def log_kayip(p, y):
    """İkili log-kayıp; kırpma YOK: p = 0 iken y = 1 ise sonuç inf olur."""
    with np.errstate(divide="ignore", invalid="ignore"):
        terim = np.where(y == 1, -np.log(p), -np.log(1 - p))
    return float(np.mean(terim))


def logit(p, eps=1e-6):
    """ln(p / (1 - p)); p, [eps, 1 - eps] aralığına kırpılır (p = 0 ya da 1 olan modeller için)."""
    p = np.clip(p, eps, 1 - eps)
    return np.log(p) - np.log1p(-p)


# ================================================================ sıcaklık ölçeklemesi
def nll(Z, y, beta=1.0):
    """Ortalama NLL: softmax(beta * Z) altında -ln q_{i, y_i} (GUO (6), N'ye bölünmüş).
    ln softmax(a)_y = a_y - logsumexp(a): taşma olmadan hesaplanır."""
    A = beta * Z
    return float(np.mean(logsumexp(A, axis=1) - A[np.arange(len(y)), y]))


def nll_turevleri(Z, y, beta):
    """d NLL / d beta = ort(E_q[z] - z_y);  d2 NLL / d beta2 = ort(Var_q[z]) >= 0."""
    Q = softmax(beta * Z, axis=1)
    Ez = (Q * Z).sum(1)
    d1 = float(np.mean(Ez - Z[np.arange(len(y)), y]))
    d2 = float(np.mean((Q * Z ** 2).sum(1) - Ez ** 2))
    return d1, d2


def altin_oran(f, a, b, tol=1e-10):
    """Tek tepeli f'nin [a, b]'deki en küçüğü: altın oran araması (her adımda aralık 0.618 katına iner)."""
    g = (np.sqrt(5) - 1) / 2
    c, d = b - g * (b - a), a + g * (b - a)
    fc, fd = f(c), f(d)
    while b - a > tol:
        if fc < fd:                    # en küçük [a, d] içinde
            b, d, fd = d, c, fc
            c = b - g * (b - a)
            fc = f(c)
        else:                          # en küçük [c, b] içinde
            a, c, fc = c, d, fd
            d = a + g * (b - a)
            fd = f(d)
    return (a + b) / 2


def sicaklik_bul(Z, y, beta_aralik=(1e-3, 100.0)):
    """T = 1 / beta*; beta* doğrulama NLL'sinin en küçüğü. NLL beta'da dışbükeydir (Bölüm 6).
    Arama aralığı T için [0.01, 1000]; sonuç aralığın ucuna dayanırsa uyarı verilir."""
    beta = altin_oran(lambda b: nll(Z, y, b), *beta_aralik)
    if min(beta - beta_aralik[0], beta_aralik[1] - beta) < 1e-6:
        print(f"   UYARI: beta = {beta:.4g} arama aralığının ucunda")
    return 1.0 / beta


def ikili_logit_matrisi(z):
    """İkili logit z'yi iki sütuna çevirir: softmax([0, z/T])_1 = sigma(z/T)."""
    return np.column_stack([np.zeros_like(z), z])


# ================================================================ Platt ölçeklemesi
def platt_newton(z, y, hedef="ham", maks=100):
    """q = sigma(a z + b); (a, b) NLL ile Newton yöntemiyle bulunur (GUO §4.1; NMC (1)-(3), A = -a, B = -b).
    hedef = "platt": y yerine NMC (4) hedefleri t+ = (N+ + 1)/(N+ + 2), t- = 1/(N- + 2)."""
    t = y.astype(float)
    if hedef == "platt":
        Np = y.sum()
        Nn = len(y) - Np
        t = np.where(y == 1, (Np + 1) / (Np + 2), 1 / (Nn + 2))
    X = np.column_stack([z, np.ones_like(z)])
    th = np.array([1.0, 0.0])                       # başlangıç: q = sigma(z), yani dokunma

    def kayip(th):
        a = X @ th
        return float(np.sum(np.logaddexp(0, a) - t * a))   # -[t ln q + (1-t) ln(1-q)]

    for _ in range(maks):
        q = expit(X @ th)
        g = X.T @ (q - t)                               # gradyan
        H = X.T @ (X * (q * (1 - q))[:, None])          # Hessian (pozitif tanımlı)
        adim = np.linalg.lstsq(H, g, rcond=None)[0]     # ayrılabilir veride H tekile yaklaşır
        s = 1.0
        while kayip(th - s * adim) > kayip(th) + 1e-12 and s > 1e-8:
            s /= 2                                      # adım yarılama
        th = th - s * adim
        if np.max(np.abs(s * adim)) < 1e-12:
            break
    return th


# ================================================================ isotonic regresyon (PAV)
def pav(y, w):
    """Havuz-bitişik-ihlal (pool adjacent violators; NMC Tablo 1).
    y: skora göre sıralı hedef; w: ağırlık. Yığında her blok (değer, ağırlık, uzunluk) tutulur.
    Yeni blok eklenince, sondan bir önceki blok sonuncudan büyük oldukça ikisi birleştirilir."""
    deger, agirlik, uzunluk = [], [], []
    for yi, wi in zip(y, w):
        deger.append(float(yi))
        agirlik.append(float(wi))
        uzunluk.append(1)
        while len(deger) > 1 and deger[-2] > deger[-1]:          # bitişik ihlal
            w2 = agirlik[-2] + agirlik[-1]
            v2 = (agirlik[-2] * deger[-2] + agirlik[-1] * deger[-1]) / w2   # ağırlıklı ortalama
            u2 = uzunluk[-2] + uzunluk[-1]
            del deger[-1], agirlik[-1], uzunluk[-1]
            deger[-1], agirlik[-1], uzunluk[-1] = v2, w2, u2
    return np.repeat(deger, uzunluk)


class Izotonik:
    """f -> m(f) azalmayan adım fonksiyonu. Bağlı f değerleri önce birleştirilir (ortalama, ağırlık = sayı).
    Tahmin: noktalar arasında doğrusal ara değer, aralık dışında uçtaki değer (sklearn out_of_bounds="clip")."""
    def fit(self, f, y):
        xs, ters = np.unique(f, return_inverse=True)
        w = np.bincount(ters).astype(float)
        ort = np.bincount(ters, weights=y) / w
        self.x_, self.y_ = xs, pav(ort, w)
        return self

    def predict(self, f):
        return np.interp(f, self.x_, self.y_)


# ================================================================ yardımcı
def mlp_logit(mlp, X):
    """sklearn MLPClassifier'ın softmax öncesi logit'i: ReLU gizli katmanlar, doğrusal çıktı."""
    a = X
    for W, b in zip(mlp.coefs_[:-1], mlp.intercepts_[:-1]):
        a = np.maximum(a @ W + b, 0.0)
    return a @ mlp.coefs_[-1] + mlp.intercepts_[-1]


def ozet(p, y):
    """ECE (15 kutu, eşit genişlik ve eşit kütle), Brier, log-kayıp, AUC."""
    return (ece_ikili(p, y, 15, "genislik"), ece_ikili(p, y, 15, "kutle"),
            brier(p, y), log_kayip(p, y), roc_auc_score(y, p))


def gecti(kosul):
    return "geçti" if kosul else "KALDI"


# ================================================================ 1. elle örnek
print("=== 1. Elle örnek ===")
p_el = np.array([0.05, 0.15, 0.30, 0.35, 0.55, 0.62, 0.70, 0.85, 0.90, 0.95])
y_el = np.array([0, 0, 1, 0, 0, 1, 1, 1, 1, 1], dtype=float)
for kutu in ("genislik", "kutle"):
    n, conf, acc = kalibrasyon_tablosu(p_el, y_el, M=5, kutu=kutu)
    e, m = ece_mce(p_el, y_el, M=5, kutu=kutu)
    print(f"M = 5, {kutu}:")
    for nm, c, a in zip(n, conf, acc):
        print(f"   |B| = {nm}  conf = {c:.4f}  acc = {a:.4f}  |acc - conf| = {abs(a - c):.4f}")
    print(f"   ECE = {e:.4f}   MCE = {m:.4f}")

y_pav = np.array([0, 1, 0, 0, 1, 1, 0, 1], dtype=float)
th_pav = pav(y_pav, np.ones(8))
print("PAV girdi  y =", y_pav)
print("PAV çıktı  θ =", th_pav)
print(f"   kare hata toplamı: PAV {np.sum((th_pav - y_pav) ** 2):.4f}")
sk_pav = IsotonicRegression().fit(np.arange(8), y_pav).predict(np.arange(8))
print(f"   sklearn IsotonicRegression ile en büyük fark: {np.max(np.abs(sk_pav - th_pav)):.1e}")

z3 = np.array([2.0, 1.0, 0.0])
for T in (1.0, 2.0, 0.5):
    q = softmax(z3 / T)
    print(f"z = (2, 1, 0), T = {T}: softmax(z/T) = {q}  argmax = {q.argmax()}")

z4 = np.array([3.0, 1.0, -1.0, -3.0])
y4 = np.array([1, 0, 1, 0])
Z4 = ikili_logit_matrisi(z4)
for b in (1.0, 0.5):
    d1, d2 = nll_turevleri(Z4, y4, b)
    print(f"4 noktalı ikili örnek, beta = {b}: NLL = {nll(Z4, y4, b):.6f}  dNLL/dbeta = {d1:.6f}  "
          f"d2NLL/dbeta2 = {d2:.6f}")
T4 = sicaklik_bul(Z4, y4)
print(f"   en iyi beta = {1 / T4:.6f}  (T = {T4:.6f})  NLL = {nll(Z4, y4, 1 / T4):.6f}  "
      f"türev = {nll_turevleri(Z4, y4, 1 / T4)[0]:.1e}")

# ================================================================ 2. ECE yanlılığı
print("\n=== 2. ECE kestiricisinin kutu sayısına bağlı yanlılığı ===")
rng = np.random.default_rng(2)
M_liste = [1, 2, 5, 10, 15, 20, 30, 50, 100]
N_liste = [500, 2000, 10000]
R = 300
GERCEK_ECE = 0.2 / np.pi                      # E|0.1 sin(4 pi p)| = 0.1 * 2/pi, p ~ U(0,1)
sonuc_kal, sonuc_bozuk, tahmin_kal = {}, {}, {}
for N in N_liste:
    kal = np.zeros((R, len(M_liste)))
    boz = np.zeros((R, len(M_liste)))
    form = np.zeros((R, len(M_liste)))
    for r in range(R):
        p = rng.uniform(size=N)
        y_k = (rng.uniform(size=N) < p).astype(float)                         # kusursuz kalibre
        y_b = (rng.uniform(size=N) < p + 0.1 * np.sin(4 * np.pi * p)).astype(float)  # bozuk
        for j, M in enumerate(M_liste):
            kal[r, j] = ece_ikili(p, y_k, M)
            boz[r, j] = ece_ikili(p, y_b, M)
            idx = kutu_indeksi(p, M)
            n_m = np.bincount(idx, minlength=M)
            v_m = np.bincount(idx, weights=p * (1 - p), minlength=M)   # sum p(1-p) kutuda
            d = n_m > 0
            sigma = np.sqrt(v_m[d]) / n_m[d]                           # acc - conf'un std'si
            form[r, j] = np.sum(n_m[d] / N * np.sqrt(2 / np.pi) * sigma)
    sonuc_kal[N], sonuc_bozuk[N], tahmin_kal[N] = kal.mean(0), boz.mean(0), form.mean(0)
print(f"Kalibre model (gerçek ECE = 0), {R} tekrar ortalaması; formül: sum (n_m/N) sqrt(2/pi) sigma_m")
print("        " + "".join(f"  {'N=' + str(N):<17}" for N in N_liste))
print("     M  " + "".join(f"  {'benz.':<6}  {'formül':<6}   " for N in N_liste))
for j, M in enumerate(M_liste):
    print(f"   {M:3d}  " + "".join(f"  {sonuc_kal[N][j]:.4f}  {tahmin_kal[N][j]:.4f}   " for N in N_liste))
print(f"Kalibre olmayan model (gerçek ECE = 0.2/pi = {GERCEK_ECE:.4f})")
print("     M  " + "".join(f"  N={N:<6d}" for N in N_liste))
for j, M in enumerate(M_liste):
    print(f"   {M:3d}  " + "".join(f"  {sonuc_bozuk[N][j]:.4f}  " for N in N_liste))
oran = max(abs(sonuc_kal[N][j] / tahmin_kal[N][j] - 1)
           for N in N_liste for j, M in enumerate(M_liste) if N / M >= 100)
print(f"Formül ile benzetim, N/M >= 100 iken en büyük göreli fark {oran:.3f} "
      f"(eşik 0.15; {R} tekrarın Monte Carlo hatası yaklaşık 0.04): {gecti(oran < 0.15)}")

fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.8))
for N, renk in zip(N_liste, ("C0", "C1", "C2")):
    ax[0].plot(M_liste, sonuc_kal[N], "o-", color=renk, ms=3, label=f"N = {N}")
    ax[0].plot(M_liste, tahmin_kal[N], "--", color=renk, lw=1)
    ax[1].plot(M_liste, sonuc_bozuk[N], "o-", color=renk, ms=3, label=f"N = {N}")
ax[1].axhline(GERCEK_ECE, color="k", lw=0.8, ls=":", label="gerçek ECE")
for a, baslik in zip(ax, ("Kalibre model: gerçek ECE = 0", "Kalibre olmayan model")):
    a.set_xscale("log")
    a.set_xlabel("kutu sayısı M (log)")
    a.set_ylabel("ECE ortalaması")
    a.set_title(baslik)
    a.legend(fontsize=8)
ax[0].text(1.2, 0.9 * ax[0].get_ylim()[1], "kesikli: normal yaklaşımlı formül", fontsize=8)
fig.tight_layout()
fig.savefig(CIKTI / "0012_ece_yanlilik.png", dpi=130)
plt.close(fig)

# ================================================================ 3. MLP ve sıcaklık ölçeklemesi
print("\n=== 3. Aşırı güvenli MLP (5 sınıf) ve sıcaklık ölçeklemesi ===")
Xc, yc = make_classification(n_samples=15000, n_features=20, n_informative=10, n_redundant=5,
                             n_classes=5, n_clusters_per_class=2, flip_y=0.1, class_sep=1.0,
                             random_state=1)
Xc_tr, yc_tr = Xc[:5000], yc[:5000]
Xc_va, yc_va = Xc[5000:10000], yc[5000:10000]
Xc_te, yc_te = Xc[10000:], yc[10000:]
mlp = MLPClassifier(hidden_layer_sizes=(256, 256), alpha=1e-6, max_iter=300, random_state=0)
mlp.fit(Xc_tr, yc_tr)
Z_va, Z_te = mlp_logit(mlp, Xc_va), mlp_logit(mlp, Xc_te)
print(f"softmax(elle logit) ile predict_proba en büyük farkı: "
      f"{np.max(np.abs(softmax(Z_te, axis=1) - mlp.predict_proba(Xc_te))):.1e}")
print(f"eğitim doğruluğu {mlp.score(Xc_tr, yc_tr):.4f}, test doğruluğu {mlp.score(Xc_te, yc_te):.4f}")

T_sifir = sicaklik_bul(Z_va, yc_va)
sonuc = minimize_scalar(lambda b: nll(Z_va, yc_va, b), bounds=(1e-3, 100.0), method="bounded",
                        options={"xatol": 1e-12})
T_scipy = 1 / sonuc.x
d1, d2 = nll_turevleri(Z_va, yc_va, 1 / T_sifir)
print(f"T (altın oran, sıfırdan) = {T_sifir:.6f}   T (scipy minimize_scalar) = {T_scipy:.6f}   "
      f"fark {abs(T_sifir - T_scipy):.1e}")
print(f"beta* noktasında dNLL/dbeta = {d1:.1e}, d2NLL/dbeta2 = {d2:.4f} (> 0: en küçük)")
izgara = np.linspace(0.05, 2.0, 400)
izgara_nll = np.array([nll(Z_va, yc_va, b) for b in izgara])
dis = np.all(np.diff(izgara_nll, 2) > -1e-12)
print(f"NLL(beta) ızgarada dışbükey mi (ikinci farklar >= 0): {dis}")
skl = CalibratedClassifierCV(FrozenEstimator(mlp), method="temperature").fit(Xc_va, yc_va)
T_skl = 1 / skl.calibrated_classifiers_[0].calibrators[0].beta_
T_eps = sicaklik_bul(np.log(softmax(Z_va, axis=1) + 1e-12), yc_va)   # sklearn'ün logit'i: ln(p + 1e-12)
print(f"sklearn CalibratedClassifierCV(method='temperature'): T = {T_skl:.6f}; gerçek logit'le farkı "
      f"{abs(T_skl - T_sifir):.1e}")
print(f"   bizim T, ln(p + 1e-12) logit'iyle = {T_eps:.6f}; sklearn ile fark {abs(T_skl - T_eps):.1e} "
      f"(eşik 1e-4): {gecti(abs(T_skl - T_eps) < 1e-4)}")
print(f"   doğrulamada p < 1e-12 olan olasılık oranı: {np.mean(softmax(Z_va, axis=1) < 1e-12):.3f}")
P_skl = skl.predict_proba(Xc_te)
P_once = softmax(Z_te, axis=1)
P_sonra = softmax(Z_te / T_sifir, axis=1)
print(f"sklearn ile kalibre olasılık farkı (test, aynı ln(p + 1e-12) logit'i): "
      f"{np.max(np.abs(P_skl - softmax(np.log(P_once + 1e-12) / T_eps, axis=1))):.1e}")
ayni = np.array_equal(P_once.argmax(1), P_sonra.argmax(1))
print(f"argmax her test örneğinde aynı mı: {ayni}; doğruluk önce {np.mean(P_once.argmax(1) == yc_te):.4f}, "
      f"sonra {np.mean(P_sonra.argmax(1) == yc_te):.4f}")
print("                    NLL     ECE-üst(gen.)  ECE-üst(kütle)  ECE-sınıf  MCE-üst  ort.güven")
for ad, P, Zb in (("önce (T = 1)", P_once, 1.0), (f"sonra (T = {T_sifir:.3f})", P_sonra, 1 / T_sifir)):
    mce = ece_mce(P.max(1), (P.argmax(1) == yc_te).astype(float), 15)[1]
    print(f"   {ad:18s} {nll(Z_te, yc_te, Zb):.4f}   {ece_ust_etiket(P, yc_te):.4f}         "
          f"{ece_ust_etiket(P, yc_te, kutu='kutle'):.4f}          {ece_sinif_bazli(P, yc_te):.4f}     "
          f"{mce:.4f}   {P.max(1).mean():.4f}")

fig, ax = plt.subplots(1, 3, figsize=(12.0, 3.8))
for a, P, baslik in ((ax[0], P_once, "Önce (T = 1)"), (ax[1], P_sonra, f"Sonra (T = {T_sifir:.2f})")):
    n, conf, acc = kalibrasyon_tablosu(P.max(1), (P.argmax(1) == yc_te).astype(float), 15)
    merkez = np.ceil(conf * 15) / 15 - 1 / 30
    a.bar(merkez, acc, width=1 / 15, color="C0", edgecolor="k", lw=0.5, label="acc(B_m)")
    a.bar(merkez, np.abs(conf - acc), bottom=np.minimum(acc, conf), width=1 / 15, color="none",
          edgecolor="C3", hatch="///", lw=0.8, label="boşluk |acc − conf|")
    a.plot([0, 1], [0, 1], "k--", lw=0.8)
    a.set_xlim(0, 1)
    a.set_ylim(0, 1)
    a.set_xlabel("güven (en üst etiket)")
    a.set_ylabel("doğruluk")
    a.set_title(f"{baslik}, ECE = {ece_ust_etiket(P, yc_te):.3f}")
    a.legend(fontsize=8, loc="upper left")
ax[2].plot(1 / izgara, izgara_nll, color="C0")
ax[2].axvline(T_sifir, color="C3", lw=1, ls="--", label=f"T* = {T_sifir:.2f}")
ax[2].axvline(1.0, color="k", lw=0.8, ls=":", label="T = 1")
ax[2].set_xscale("log")
ax[2].set_xlabel("T (log)")
ax[2].set_ylabel("doğrulama NLL")
ax[2].set_title("NLL(T)")
ax[2].legend(fontsize=8)
fig.tight_layout()
fig.savefig(CIKTI / "0012_mlp_sicaklik.png", dpi=130)
plt.close(fig)

# ================================================================ 4. kapasite ve L2
print("\n=== 4. Kapasite ve L2 cezası (sklearn MLP; BatchNorm yok) ===")
print("   yapı              alpha     test hata   ECE-üst   NLL     T*")
deneyler = ([((g,), 1e-6) for g in (8, 32, 128, 512)]
            + [((128,) * d, 1e-6) for d in (2, 3)]
            + [((256,), a) for a in (1e-6, 1e-2, 1e-1, 1.0)])
kapasite = []
for yapi, alpha in deneyler:
    m = MLPClassifier(hidden_layer_sizes=yapi, alpha=alpha, max_iter=200, random_state=0)
    m.fit(Xc_tr, yc_tr)
    Zt, Zv = mlp_logit(m, Xc_te), mlp_logit(m, Xc_va)
    P = softmax(Zt, axis=1)
    hata = np.mean(P.argmax(1) != yc_te)
    e = ece_ust_etiket(P, yc_te)
    kapasite.append((yapi, alpha, hata, e))
    print(f"   {str(yapi):17s} {alpha:<8.0e}  {hata:.4f}      {e:.4f}    {nll(Zt, yc_te):.4f}  "
          f"{sicaklik_bul(Zv, yc_va):.3f}")

# ================================================================ 5. ikili sınıflandırıcılar
print("\n=== 5. İkili sınıflandırıcılar: Platt, isotonic, sıcaklık ===")
X, y = make_classification(n_samples=40000, n_features=20, n_informative=8, n_redundant=4,
                           flip_y=0.05, class_sep=1.0, random_state=0)
X_tr, y_tr = X[:10000], y[:10000]
X_ka, y_ka = X[10000:20000], y[10000:20000]
X_te, y_te = X[20000:], y[20000:]
modeller = {
    "lojistik": LogisticRegression(max_iter=2000),
    "orman": RandomForestClassifier(n_estimators=300, n_jobs=4, random_state=0),
    "AdaBoost": AdaBoostClassifier(n_estimators=300, random_state=0),
    "boosting": HistGradientBoostingClassifier(max_iter=500, max_leaf_nodes=63, early_stopping=False,
                                               random_state=0),
}


def skor_logit(model, X_):
    """Kalibrasyon girdisi z. Lojistik ve HistGradientBoosting için decision_function tam olarak
    ln(p/(1-p))'dir; kırpma gerekmez. Diğerleri (orman, AdaBoost) için kırpılmış logit(p)."""
    if isinstance(model, (LogisticRegression, HistGradientBoostingClassifier)):
        return model.decision_function(X_)
    return logit(model.predict_proba(X_)[:, 1])


olasilik, logitler = {}, {}
for ad, model in modeller.items():
    model.fit(X_tr, y_tr)
    olasilik[ad] = (model.predict_proba(X_tr)[:, 1], model.predict_proba(X_ka)[:, 1],
                    model.predict_proba(X_te)[:, 1])
    logitler[ad] = (skor_logit(model, X_tr), skor_logit(model, X_ka), skor_logit(model, X_te))

print("Kalibrasyon öncesi, test, 10 eşit genişlik kutu: her dolu kutu için conf/acc")
for ad in modeller:
    n, conf, acc = kalibrasyon_tablosu(olasilik[ad][2], y_te.astype(float), 10)
    print(f"   {ad:9s} " + " ".join(f"{c:.2f}/{a:.2f}" for c, a in zip(conf, acc)))
    print(f"   {'':9s} tahminlerin %{100 * np.mean(olasilik[ad][2] < 0.1):.1f}'i < 0.1, "
          f"%{100 * np.mean(olasilik[ad][2] > 0.9):.1f}'i > 0.9")

print("\n   model     yöntem      ECE-gen  ECE-kütle  Brier    log-kayıp  AUC      param")
kalibre = {}
for ad in modeller:
    p_tr, p_ka, p_te = olasilik[ad]
    _, z_ka, z_te = logitler[ad]
    a, b = platt_newton(z_ka, y_ka)
    T = sicaklik_bul(ikili_logit_matrisi(z_ka), y_ka)
    iso = Izotonik().fit(p_ka, y_ka.astype(float))
    kalibre[ad] = {"yok": p_te, "Platt": expit(a * z_te + b), "sıcaklık": expit(z_te / T),
                   "isotonic": iso.predict(p_te)}
    param = {"yok": "", "Platt": f"a={a:.3f} b={b:.3f}", "sıcaklık": f"T={T:.3f}",
             "isotonic": f"{len(np.unique(iso.y_))} basamak"}
    for yontem, p in kalibre[ad].items():
        e1, e2, bs, lk, auc = ozet(p, y_te)
        print(f"   {ad:9s} {yontem:10s}  {e1:.4f}   {e2:.4f}     {bs:.4f}   {lk:<9.4f}  {auc:.6f} {param[yontem]}")

print("\nAUC denetimi (Platt a > 0 ve sıcaklık T > 0 sıralamayı korur):")
for ad in modeller:
    k = kalibre[ad]
    auc0 = roc_auc_score(y_te, k["yok"])
    f_platt = abs(roc_auc_score(y_te, k["Platt"]) - auc0)
    f_sic = abs(roc_auc_score(y_te, k["sıcaklık"]) - auc0)
    f_iso = roc_auc_score(y_te, k["isotonic"]) - auc0
    print(f"   {ad:9s} |ΔAUC| Platt {f_platt:.1e}  sıcaklık {f_sic:.1e}  (eşik 1e-6: "
          f"{gecti(max(f_platt, f_sic) < 1e-6)});  isotonic ΔAUC {f_iso:+.5f}  "
          f"(test tahminlerinde farklı değer: önce {len(np.unique(k['yok']))}, "
          f"sonra {len(np.unique(k['isotonic']))})")

print("\nsklearn karşılaştırması:")
p_tr, p_ka, p_te = olasilik["orman"]
iso = Izotonik().fit(p_ka, y_ka.astype(float))
f1 = np.max(np.abs(IsotonicRegression(out_of_bounds="clip").fit(p_ka, y_ka).predict(p_te) - iso.predict(p_te)))
cc = CalibratedClassifierCV(FrozenEstimator(modeller["orman"]), method="isotonic").fit(X_ka, y_ka)
f2 = np.max(np.abs(cc.predict_proba(X_te)[:, 1] - iso.predict(p_te)))
print(f"   orman, PAV ile IsotonicRegression farkı {f1:.1e}; CalibratedClassifierCV(isotonic) farkı {f2:.1e} "
      f"(eşik 1e-12): {gecti(max(f1, f2) < 1e-12)}")
gb = modeller["boosting"]
d_ka, d_te = gb.decision_function(X_ka), gb.decision_function(X_te)
a_p, b_p = platt_newton(d_ka, y_ka, hedef="platt")
cc_s = CalibratedClassifierCV(FrozenEstimator(gb), method="sigmoid").fit(X_ka, y_ka)
f3 = np.max(np.abs(cc_s.predict_proba(X_te)[:, 1] - expit(a_p * d_te + b_p)))
print(f"   boosting, Platt (NMC (4) hedefleri, decision_function) ile CalibratedClassifierCV(sigmoid) "
      f"farkı {f3:.1e} (eşik 1e-6): {gecti(f3 < 1e-6)}")
a_h, b_h = platt_newton(d_ka, y_ka)
lr_sk = LogisticRegression(C=np.inf, tol=1e-12, max_iter=1000).fit(d_ka[:, None], y_ka)
f4 = max(abs(a_h - lr_sk.coef_[0, 0]), abs(b_h - lr_sk.intercept_[0]))
print(f"   boosting, ham Platt (a, b) = ({a_h:.6f}, {b_h:.6f}); LogisticRegression(C=inf) farkı {f4:.1e} "
      f"(eşik 1e-6): {gecti(f4 < 1e-6)}")

fig, ax = plt.subplots(1, 4, figsize=(13.0, 3.5))
for a, ad in zip(ax, modeller):
    for yontem, renk in (("yok", "C3"), ("Platt", "C0"), ("isotonic", "C2")):
        n, conf, acc = kalibrasyon_tablosu(kalibre[ad][yontem], y_te.astype(float), 15)
        a.plot(conf, acc, "o-", ms=3, color=renk, lw=1.2,
               label=f"{yontem} (ECE {ece_ikili(kalibre[ad][yontem], y_te):.3f})")
    a.plot([0, 1], [0, 1], "k--", lw=0.8)
    a.set_xlim(0, 1)
    a.set_ylim(0, 1)
    a.set_xlabel("ortalama tahmin conf(B_m)")
    a.set_title(ad)
    a.legend(fontsize=7, loc="upper left")
ax[0].set_ylabel("pozitif oranı acc(B_m)")
fig.tight_layout()
fig.savefig(CIKTI / "0012_agac_modelleri.png", dpi=130)
plt.close(fig)

# ================================================================ 6. kalibrasyon kümesi
print("\n=== 6. Kalibrasyon kümesi ===")
for ad in ("orman", "boosting"):
    p_tr, p_ka, p_te = olasilik[ad]
    z_tr, z_ka, z_te = logitler[ad]
    iso_tr = Izotonik().fit(p_tr, y_tr.astype(float)).predict(p_te)
    iso_ka = Izotonik().fit(p_ka, y_ka.astype(float)).predict(p_te)
    a0, b0 = platt_newton(z_tr, y_tr)                    # ham hedef, eğitim kümesi
    a1, b1 = platt_newton(z_tr, y_tr, hedef="platt")      # NMC (4) hedefleri, eğitim kümesi
    a2, b2 = platt_newton(z_ka, y_ka)
    print(f"   {ad:9s} eğitim kümesinde: ECE (yok) {ece_ikili(p_tr, y_tr):.4f}, eğitim doğruluğu "
          f"{np.mean((p_tr > 0.5) == y_tr):.4f}")
    print(f"   {'':9s} test ECE: kalibrasyonsuz {ece_ikili(p_te, y_te):.4f} | isotonic eğitimde "
          f"{ece_ikili(iso_tr, y_te):.4f}, ayrı kümede {ece_ikili(iso_ka, y_te):.4f}")
    print(f"   {'':9s} Platt eğitimde: ham hedef a={a0:.3g} (ECE {ece_ikili(expit(a0 * z_te + b0), y_te):.4f}), "
          f"NMC hedefi a={a1:.3f} (ECE {ece_ikili(expit(a1 * z_te + b1), y_te):.4f}) | Platt ayrı kümede "
          f"a={a2:.3f} (ECE {ece_ikili(expit(a2 * z_te + b2), y_te):.4f})")

boyutlar = [50, 100, 200, 500, 1000, 2000, 5000]
TEKRAR = 30
rng = np.random.default_rng(6)
p_tr, p_ka, p_te = olasilik["boosting"]
_, z_ka_t, z_te_t = logitler["boosting"]
egri = {y_: np.zeros((len(boyutlar), TEKRAR, 2)) for y_ in ("Platt", "sıcaklık", "isotonic")}
sonsuz = np.zeros(len(boyutlar))
basamak = np.zeros(len(boyutlar))
for i, nk in enumerate(boyutlar):
    for r in range(TEKRAR):
        s = rng.choice(len(y_ka), size=nk, replace=False)
        a, b = platt_newton(z_ka_t[s], y_ka[s])
        T = sicaklik_bul(ikili_logit_matrisi(z_ka_t[s]), y_ka[s])
        iso = Izotonik().fit(p_ka[s], y_ka[s].astype(float))
        tah = {"Platt": expit(a * z_te_t + b), "sıcaklık": expit(z_te_t / T), "isotonic": iso.predict(p_te)}
        for yontem, p in tah.items():
            egri[yontem][i, r] = (brier(p, y_te), ece_ikili(p, y_te))
        sonsuz[i] += np.isinf(log_kayip(tah["isotonic"], y_te)) / TEKRAR
        basamak[i] += len(np.unique(iso.y_)) / TEKRAR
print(f"boosting, kalibrasyon kümesi boyutu, {TEKRAR} tekrar ortalaması (test Brier / test ECE):")
print(f"   kalibrasyonsuz: Brier {brier(p_te, y_te):.4f}, ECE {ece_ikili(p_te, y_te):.4f}")
print("     n     Platt            sıcaklık         isotonic         iso basamak  iso log-kayıp=inf oranı")
for i, nk in enumerate(boyutlar):
    print(f"   {nk:5d}  " + "  ".join(f"{egri[y_][i, :, 0].mean():.4f}/{egri[y_][i, :, 1].mean():.4f}"
                                   for y_ in ("Platt", "sıcaklık", "isotonic"))
          + f"    {basamak[i]:6.1f}       {sonsuz[i]:.2f}")

fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.8))
for yontem, renk in (("Platt", "C0"), ("sıcaklık", "C1"), ("isotonic", "C2")):
    for j, a in enumerate(ax):
        ort = egri[yontem][:, :, j].mean(1)
        std = egri[yontem][:, :, j].std(1)
        a.plot(boyutlar, ort, "o-", ms=3, color=renk, label=yontem)
        a.fill_between(boyutlar, ort - std, ort + std, color=renk, alpha=0.15)
ax[0].axhline(brier(p_te, y_te), color="C3", ls=":", lw=1, label="kalibrasyonsuz")
ax[1].axhline(ece_ikili(p_te, y_te), color="C3", ls=":", lw=1, label="kalibrasyonsuz")
for a, et in zip(ax, ("test Brier", "test ECE (15 kutu)")):
    a.set_xscale("log")
    a.set_xlabel("kalibrasyon kümesi boyutu (log)")
    a.set_ylabel(et)
    a.legend(fontsize=8)
ax[0].set_title("Brier: ortalama ± std")
ax[1].set_title("ECE: ortalama ± std")
fig.tight_layout()
fig.savefig(CIKTI / "0012_kalibrasyon_boyutu.png", dpi=130)
plt.close(fig)

# ================================================================ 7. kalibrasyon ve ayırma gücü
print("\n=== 7. Kalibrasyon ve ayırma gücü (Brier ayrıştırması, Ders 0010) ===")


def murphy(p, y):
    """Tahminin farklı değerleri üzerinden REL, RES, UNC (WP-BS; ikili Brier ölçeği)."""
    deg, ters = np.unique(p, return_inverse=True)
    n_k = np.bincount(ters)
    o_k = np.bincount(ters, weights=y) / n_k
    o = y.mean()
    rel = np.sum(n_k * (deg - o_k) ** 2) / len(y)
    res = np.sum(n_k * (o_k - o) ** 2) / len(y)
    return rel, res, o * (1 - o), len(deg)


def murphy_kutulu(p, y, M=15):
    """Sürekli tahmin: kutu ortalaması f_k = conf(B_k) ile; kalan = BS - (REL - RES + UNC)."""
    n, conf, acc = kalibrasyon_tablosu(p, y.astype(float), M)
    o = y.mean()
    rel = np.sum(n * (conf - acc) ** 2) / len(y)
    res = np.sum(n * (acc - o) ** 2) / len(y)
    return rel, res, o * (1 - o)


yf = y_te.astype(float)
print("   tahminci                       Brier    REL      RES      UNC      REL-RES+UNC  kalan     AUC     ECE")
satirlar = []
for ad in ("lojistik", "boosting"):
    p = kalibre[ad]["yok"]
    rel, res, unc = murphy_kutulu(p, yf)
    satirlar.append((f"{ad} (kutulu, 15)", p, rel, res, unc))
    p_iso = kalibre[ad]["isotonic"]
    rel, res, unc, _ = murphy(p_iso, yf)
    satirlar.append((f"{ad} + isotonic", p_iso, rel, res, unc))
    p_or = Izotonik().fit(p, yf).predict(p)                    # testin kendisinde: kahin yeniden kalibrasyon
    rel, res, unc, _ = murphy(p_or, yf)
    satirlar.append((f"{ad} + kahin isotonic", p_or, rel, res, unc))
p_sabit = np.full(len(y_te), y_ka.mean())
rel, res, unc, _ = murphy(p_sabit, yf)
satirlar.append(("sabit = kalibrasyon oranı", p_sabit, rel, res, unc))
for ad, p, rel, res, unc in satirlar:
    bs = brier(p, yf)
    print(f"   {ad:30s} {bs:.5f}  {rel:.5f}  {res:.5f}  {unc:.5f}  {rel - res + unc:.5f}      "
          f"{bs - (rel - res + unc):+.1e}  {roc_auc_score(y_te, p):.4f}  {ece_ikili(p, y_te):.4f}")
print("   (isotonic çıktısı kesikli değerlidir: ayrıştırma tam eşitliktir; kalan yalnız yuvarlama)")

print(f"\nToplam süre: {time.perf_counter() - BASLA:.1f} s")
