"""Ders 0016 — Destek vektör makineleri (svm_smo).

Bölümler:
  1. Elle örnek: 4 noktalı doğrusal ayrılabilir veri; SMO adımları, KKT, sklearn SVC ile karşılaştırma;
     C = 0,3 ile yumuşak marj (alpha kutu sınırına dayanır)
  2. Basitleştirilmiş SMO ile RBF çekirdekli SVM (iki ay verisi); sklearn SVC ile destek vektör
     kümesi, dual katsayılar, sapma ve karar fonksiyonu karşılaştırması
  3. Tümleyen gevşeklik: destek vektörlerinin üç türü, ksi, birincil = dual (dualite açığı),
     sapma b'nin KKT'den hesaplanması
  4. Doğrusal SVM: birincil (menteşe kaybı) ile dual aynı w'yi verir; LinearSVC ile karşılaştırma
  5. C ve RBF gamma'nın etkisi; ızgara araması (5 katlı CV)
  6. Menteşe ve lojistik kayıp; SVM çıktısı olasılık değildir; Platt ölçeklemesi
  7. Çok sınıflı SVM: bire karşı hepsi (OvR) ve bire karşı bir (OvO)
  8. Destek vektör regresyonu ve epsilon-duyarsız kayıp
  9. Büyük N'de maliyet: çekirdekli SVC ve doğrusal SVM
RBF çekirdeği bu dosyada hep sklearn ölçeğindedir: k(x, x') = exp(-gamma * ||x - x'||^2).
Yalnız CPU, tohum sabit. Grafikler PNG (kod/cikti/0016_*.png).
"""
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np
from scipy import optimize, special
from sklearn.datasets import load_digits, make_classification, make_moons
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.multiclass import OneVsOneClassifier, OneVsRestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR, LinearSVC

CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
np.set_printoptions(precision=6, suppress=True)
BASLA = time.perf_counter()


# ---------------------------------------------------------------- basitleştirilmiş SMO
def smo(K, y, C, tol=1e-8, max_adim=200_000, iz=False):
    """Dual SVM'i SMO ile çözer: en büyük  sum(a) - 1/2 sum a_i a_j y_i y_j K_ij,
    0 <= a_i <= C, sum a_i y_i = 0.

    Çift seçimi (en çok ihlal eden çift): F_i = f(x_i) - b - y_i (b'den bağımsız hata).
      ALT = {a<C, y=-1} ∪ {a>0, y=+1},  UST = {a<C, y=+1} ∪ {a>0, y=-1}.
      KKT ⇔ max_ALT F <= min_UST F. i = argmax_ALT F, j = argmin_UST F.
    Adım: Platt (15)-(18). b en sonda PRML (7.37) ile (serbest destek vektörlerinin ortalaması).
    """
    N = len(y)
    a = np.zeros(N)
    F = -y.astype(float)                   # a = 0'da f(x) - b = 0, F = -y
    adimlar = []
    for adim in range(max_adim):
        alt = ((a < C) & (y < 0)) | ((a > 0) & (y > 0))
        ust = ((a < C) & (y > 0)) | ((a > 0) & (y < 0))
        i = np.flatnonzero(alt)[np.argmax(F[alt])]
        j = np.flatnonzero(ust)[np.argmin(F[ust])]
        aciklik = F[i] - F[j]              # KKT ihlalinin büyüklüğü
        if aciklik <= tol:
            break
        eta = K[i, i] + K[j, j] - 2 * K[i, j]          # Platt (15)
        s = y[i] * y[j]
        if s < 0:                                      # Platt (13): y_i != y_j
            L, H = max(0.0, a[j] - a[i]), min(C, C + a[j] - a[i])
        else:                                          # Platt (14): y_i == y_j
            L, H = max(0.0, a[i] + a[j] - C), min(C, a[i] + a[j])
        aj = a[j] + y[j] * (F[i] - F[j]) / max(eta, 1e-12)   # Platt (16); E_i - E_j = F_i - F_j
        aj = min(max(aj, L), H)                        # Platt (17): kırp
        ai = a[i] + s * (a[j] - aj)                    # Platt (18)
        if ai < 1e-12 * C:                             # yuvarlama artığını sınıra yapıştır:
            ai = 0.0                                   # 1e-17 gibi bir alfa "serbest" sayılır ve
        elif ai > C * (1 - 1e-12):                     # aynı çift sonsuza dek sıfır adım atar
            ai = C
        da_i, da_j = ai - a[i], aj - a[j]
        F += y[i] * da_i * K[:, i] + y[j] * da_j * K[:, j]   # hata önbelleğini güncelle
        a[i], a[j] = ai, aj
        if iz:
            adimlar.append((i, j, aciklik, eta, L, H, a.copy()))
    serbest = (a > 1e-12) & (a < C - 1e-12)
    if serbest.any():                                  # PRML (7.37): f(x_n) = y_n ⇒ b = y_n - (f_n - b)
        b = np.mean(y[serbest] - (F[serbest] + y[serbest]))
    else:                                              # serbest yoksa: geçerli aralığın orta noktası
        b = -(F[alt].max() + F[ust].min()) / 2
    return a, b, adim, adimlar


def dual_amac(a, y, K):
    v = a * y
    return a.sum() - 0.5 * v @ K @ v


def baslik(metin):
    print(f"\n=== {metin} ===")


# ===================================================================== 1. Elle örnek
baslik("1. Elle örnek: 4 nokta, doğrusal çekirdek")
X1 = np.array([[0.0, 0.0], [0.0, 2.0], [2.0, 1.0], [3.0, 0.0]])
y1 = np.array([-1, -1, 1, 1])
K1 = X1 @ X1.T
print("Gram matrisi K = X X^T:\n", K1)
a, b, n_adim, adimlar = smo(K1, y1, C=10.0, tol=1e-10, iz=True)
for t, (i, j, acik, eta, L, H, at) in enumerate(adimlar[:4], 1):
    w = (at * y1) @ X1
    print(f"adım {t}: i={i + 1}, j={j + 1}, açıklık F_i-F_j={acik:.6f}, eta={eta:.1f}, "
          f"[L,H]=[{L:.2f},{H:.2f}] -> alpha={at}, w={w}, dual={dual_amac(at, y1, K1):.6f}")
print(f"toplam adım: {n_adim}")
w = (a * y1) @ X1
print(f"sonuç: alpha = {a}, w = {w}, b = {b:.6f}")
print(f"y_i f(x_i) = {y1 * (X1 @ w + b)}   (marj = 1/||w|| = {1 / np.linalg.norm(w):.6f})")
print(f"birincil 1/2||w||^2 = {0.5 * w @ w:.6f}, dual = {dual_amac(a, y1, K1):.6f}, "
      f"sum a_i y_i = {a @ y1:.2e}")
sk = SVC(kernel="linear", C=10.0, tol=1e-10).fit(X1, y1)
print(f"sklearn SVC: support_ = {sk.support_}, dual_coef_ = {sk.dual_coef_.ravel()}, "
      f"coef_ = {sk.coef_.ravel()}, intercept_ = {sk.intercept_[0]:.6f}")
print(f"max |alpha_SMO - alpha_sklearn| = "
      f"{np.abs(a[sk.support_] * y1[sk.support_] - sk.dual_coef_.ravel()).max():.2e}")

a03, b03, _, _ = smo(K1, y1, C=0.3, tol=1e-10)
w03 = (a03 * y1) @ X1
sk03 = SVC(kernel="linear", C=0.3, tol=1e-10).fit(X1, y1)
yf = y1 * (X1 @ w03 + b03)
print(f"C = 0.3: alpha = {a03}, w = {w03}, b = {b03:.6f}")
print(f"         y_i f(x_i) = {yf}, ksi = {np.maximum(0, 1 - yf)}")
print(f"         sklearn dual_coef_ = {sk03.dual_coef_.ravel()}, intercept_ = {sk03.intercept_[0]:.6f}")


# ===================================================================== 2. RBF ile SMO ve sklearn
baslik("2. Basitleştirilmiş SMO, RBF çekirdeği (iki ay, N = 200, C = 1, gamma = 1)")
X2, y2 = make_moons(n_samples=200, noise=0.25, random_state=0)
y2 = 2 * y2 - 1                                       # {0,1} -> {-1,+1}
C2, G2 = 1.0, 1.0
K2 = rbf_kernel(X2, gamma=G2)                         # exp(-gamma ||x-x'||^2)
t0 = time.perf_counter()
a2, b2, n2, _ = smo(K2, y2, C=C2, tol=1e-8)
print(f"SMO: {n2} adım, {time.perf_counter() - t0:.2f} s, dual = {dual_amac(a2, y2, K2):.10f}")
sk2 = SVC(kernel="rbf", C=C2, gamma=G2, tol=1e-8).fit(X2, y2)
sv_smo = np.flatnonzero(a2 > 1e-8)
print(f"destek vektörü sayısı: SMO {len(sv_smo)}, sklearn {len(sk2.support_)}; "
      f"kümeler aynı mı: {np.array_equal(sv_smo, np.sort(sk2.support_))}")
alfa_sk = np.zeros(len(y2))
alfa_sk[sk2.support_] = np.abs(sk2.dual_coef_.ravel())   # dual_coef_ = y_i alpha_i
print(f"max |alpha_SMO - alpha_sklearn| = {np.abs(a2 - alfa_sk).max():.2e}")
print(f"b: SMO {b2:.8f}, sklearn {sk2.intercept_[0]:.8f}, fark {abs(b2 - sk2.intercept_[0]):.2e}")
izgara = np.random.default_rng(0).uniform([-1.5, -1.0], [2.5, 1.5], size=(2000, 2))
f_smo = rbf_kernel(izgara, X2, gamma=G2) @ (a2 * y2) + b2
f_sk = sk2.decision_function(izgara)
print(f"karar fonksiyonu, 2000 rastgele nokta: max |f_SMO - f_sklearn| = {np.abs(f_smo - f_sk).max():.2e}; "
      f"işaret uyuşmazlığı: {np.sum(np.sign(f_smo) != np.sign(f_sk))}")
ESIK_F = 1e-4
print(f"eşik {ESIK_F:g}: {'GEÇTİ' if np.abs(f_smo - f_sk).max() < ESIK_F else 'KALDI'}")


# ===================================================================== 3. Destek vektörlerinin üç türü
baslik("3. Tümleyen gevşeklik: üç tür nokta, ksi, dualite açığı")
f_egitim = K2 @ (a2 * y2) + b2
yf2 = y2 * f_egitim
ksi = np.maximum(0.0, 1.0 - yf2)
tol_a, tol_m = 1e-8, 1e-6
tur0 = a2 <= tol_a
tur1 = (a2 > tol_a) & (a2 < C2 - tol_a)
tur2 = a2 >= C2 - tol_a
print(f"alpha = 0     : {tur0.sum():3d} nokta, min y f = {yf2[tur0].min():.6f}  (>= 1 olmalı)")
print(f"0 < alpha < C : {tur1.sum():3d} nokta, y f aralığı = [{yf2[tur1].min():.6f}, {yf2[tur1].max():.6f}]"
      f"  (= 1 olmalı)")
print(f"alpha = C     : {tur2.sum():3d} nokta, max y f = {yf2[tur2].max():.6f}  (<= 1 olmalı)")
print(f"   alpha = C içinde: 0 < ksi <= 1 (marj içinde, doğru taraf) {np.sum(tur2 & (ksi <= 1))}, "
      f"ksi > 1 (yanlış sınıf) {np.sum(tur2 & (ksi > 1))}")
print(f"KKT ihlali yok mu: {bool((yf2[tur0] >= 1 - tol_m).all() and (np.abs(yf2[tur1] - 1) < tol_m).all() and (yf2[tur2] <= 1 + tol_m).all())}")
b_tek = y2[tur1] - (f_egitim[tur1] - b2)              # her serbest SV'den ayrı b (7.36)
print(f"serbest SV başına b: ortalama {b_tek.mean():.8f}, std {b_tek.std():.2e}, "
      f"min {b_tek.min():.8f}, max {b_tek.max():.8f}")
v = a2 * y2
birincil = 0.5 * v @ K2 @ v + C2 * ksi.sum()
dual = a2.sum() - 0.5 * v @ K2 @ v
print(f"birincil 1/2||w||^2 + C sum ksi = {birincil:.8f}, dual = {dual:.8f}, açık = {birincil - dual:.2e}")
print(f"eğitim hatası (y f < 0): {np.sum(yf2 < 0)} / {len(y2)}; sum ksi = {ksi.sum():.4f} (hata sayısına üst sınır)")


# ===================================================================== 4. Doğrusal SVM: menteşe kaybı
baslik("4. Doğrusal SVM: birincil (menteşe) ile dual aynı çözüm; LinearSVC")
X4, y4 = make_classification(n_samples=300, n_features=5, n_informative=3, n_redundant=0,
                             flip_y=0.05, class_sep=1.0, random_state=1)
y4 = 2 * y4 - 1
C4 = 0.5
a4, b4, n4, _ = smo(X4 @ X4.T, y4, C=C4, tol=1e-10)
w4 = (a4 * y4) @ X4


def mentese_amac(theta):
    w, b0 = theta[:-1], theta[-1]
    return 0.5 * w @ w + C4 * np.maximum(0, 1 - y4 * (X4 @ w + b0)).sum()


J_smo = mentese_amac(np.r_[w4, b4])
rastgele = np.random.default_rng(1)
pert = [mentese_amac(np.r_[w4, b4] + 1e-3 * rastgele.standard_normal(6)) - J_smo for _ in range(200)]
print(f"SMO (dual) çözümü: w = {w4}, b = {b4:.6f}")
print(f"birincil menteşe amacı J(w,b) = {J_smo:.8f}; dual = {dual_amac(a4, y4, X4 @ X4.T):.8f}")
print(f"200 rastgele küçük sarsıntıda J artışı: min {min(pert):.2e} (hepsi >= 0: {min(pert) >= -1e-9})")
lin = LinearSVC(loss="hinge", C=C4, dual=True, tol=1e-10, max_iter=1_000_000, random_state=0).fit(X4, y4)
print(f"LinearSVC(loss='hinge'): max |w - w_SMO| = {np.abs(lin.coef_.ravel() - w4).max():.2e}, "
      f"b = {lin.intercept_[0]:.6f}, J = {mentese_amac(np.r_[lin.coef_.ravel(), lin.intercept_[0]]):.8f}")


# ===================================================================== 5. C ve gamma
baslik("5. C ve RBF gamma: eğitim doğruluğu, destek vektörü sayısı, 5 katlı CV")
X5, y5 = make_moons(n_samples=300, noise=0.3, random_state=2)
X5_eg, X5_te, y5_eg, y5_te = train_test_split(X5, y5, test_size=0.3, random_state=0, stratify=y5)
Cler, Gler = [0.1, 1, 10, 100, 1000], [0.01, 0.1, 1, 10, 100]
boru = make_pipeline(StandardScaler(), SVC(kernel="rbf"))
arama = GridSearchCV(boru, {"svc__C": Cler, "svc__gamma": Gler}, cv=5).fit(X5_eg, y5_eg)
cv = arama.cv_results_["mean_test_score"].reshape(len(Cler), len(Gler))
print("5 katlı CV doğruluğu (satır C, sütun gamma):")
print("C\\gamma " + "".join(f"{g:>8g}" for g in Gler))
for c, satir in zip(Cler, cv):
    print(f"{c:>7g} " + "".join(f"{s:8.3f}" for s in satir))
print(f"en iyi: {arama.best_params_}, CV = {arama.best_score_:.3f}, test = {arama.score(X5_te, y5_te):.3f}")
fig, eksen = plt.subplots(3, 3, figsize=(10, 9.5), sharex=True, sharey=True)
xx, yy = np.meshgrid(np.linspace(-2.6, 2.6, 300), np.linspace(-2.6, 2.6, 300))
Xs = StandardScaler().fit(X5_eg)
Z_eg = Xs.transform(X5_eg)
print("eğitim doğruluğu / destek vektörü sayısı (eğitim N = 210):")
for r, c in enumerate([0.1, 10, 1000]):
    for k, g in enumerate([0.1, 1, 10]):
        m = SVC(kernel="rbf", C=c, gamma=g).fit(Z_eg, y5_eg)
        zz = m.decision_function(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
        ax = eksen[r, k]
        ax.contourf(xx, yy, zz, levels=[-1e9, 0, 1e9], colors=["#f6d2b8", "#c9dcf5"], alpha=0.8)
        ax.contour(xx, yy, zz, levels=[-1, 0, 1], colors="k", linestyles=["--", "-", "--"], linewidths=1)
        ax.scatter(Z_eg[:, 0], Z_eg[:, 1], c=np.where(y5_eg == 1, "#1f5fbf", "#c2571a"), s=9)
        ax.scatter(*Z_eg[m.support_].T, s=34, facecolors="none", edgecolors="k", linewidths=0.6)
        egitim = m.score(Z_eg, y5_eg)
        ax.set_title(f"C={c:g}, γ={g:g}\neğitim {egitim:.2f}, SV {len(m.support_)}", fontsize=9)
        print(f"  C={c:<6g} gamma={g:<4g}: eğitim {egitim:.3f}, SV {len(m.support_):3d}")
fig.suptitle("RBF SVM: C (satır) ve γ (sütun); düz çizgi f=0, kesikli f=±1, halka: destek vektörü")
fig.tight_layout()
fig.savefig(CIKTI / "0016_c_gamma.png", dpi=110)
plt.close(fig)


# ===================================================================== 6. Kayıplar ve Platt
baslik("6. Menteşe ve lojistik kayıp; Platt ölçeklemesi")
z = np.array([-2.0, -1.0, 0.0, 0.5, 1.0, 2.0, 3.0])
print("z = y f     :", z)
print("menteşe     :", np.maximum(0, 1 - z))
print("lojistik/ln2:", np.logaddexp(0, -z) / np.log(2))
print("0-1 kayıp   :", (z <= 0).astype(float))
X6, y6 = make_moons(n_samples=3000, noise=0.35, random_state=3)
X6_eg, X6_kal, y6_eg, y6_kal = train_test_split(X6, y6, test_size=2 / 3, random_state=0, stratify=y6)
X6_kal, X6_te, y6_kal, y6_te = train_test_split(X6_kal, y6_kal, test_size=0.5, random_state=0, stratify=y6_kal)
svm6 = SVC(kernel="rbf", C=1.0, gamma=1.0).fit(X6_eg, y6_eg)
f_kal, f_te = svm6.decision_function(X6_kal), svm6.decision_function(X6_te)
print(f"test kümesinde f aralığı: [{f_te.min():.3f}, {f_te.max():.3f}]")


def platt_nll(theta):                                 # PRML (7.43): p = sigma(A f + B)
    A, B = theta
    s = A * f_kal + B
    return np.sum(np.logaddexp(0, s) - y6_kal * s)


A, B = optimize.minimize(platt_nll, x0=[1.0, 0.0], method="BFGS").x
p_ham = special.expit(f_te)                           # "f'yi sigmoid'e sok" (yanlış kısayol)
p_platt = special.expit(A * f_te + B)
print(f"Platt (kalibrasyon kümesi, N = {len(y6_kal)}): A = {A:.4f}, B = {B:.4f}")
for ad, p in (("sigma(f)       ", p_ham), ("sigma(A f + B) ", p_platt)):
    print(f"{ad}: log-kayıp {log_loss(y6_te, p):.4f}, Brier {brier_score_loss(y6_te, p):.4f}, "
          f"AUC {roc_auc_score(y6_te, p):.6f}")
print(f"f ile AUC: {roc_auc_score(y6_te, f_te):.6f} (Platt tekdüze dönüşüm; AUC değişmez)")
lr = LogisticRegression(C=1e12, tol=1e-12, max_iter=10_000).fit(f_kal[:, None], y6_kal)
print(f"denetim: LogisticRegression(f) ile A = {lr.coef_[0, 0]:.4f}, B = {lr.intercept_[0]:.4f}")


# ===================================================================== 7. Çok sınıflı
baslik("7. Çok sınıflı SVM: OvR ve OvO (rakamlar, 10 sınıf)")
Xd, yd = load_digits(return_X_y=True)
Xd = Xd / 16.0
Xd_eg, Xd_te, yd_eg, yd_te = train_test_split(Xd, yd, test_size=0.3, random_state=0, stratify=yd)
taban = SVC(kernel="rbf", C=10, gamma=0.02)
for ad, model in (("OvR", OneVsRestClassifier(taban)), ("OvO", OneVsOneClassifier(taban)),
                  ("SVC iç (OvO)", SVC(kernel="rbf", C=10, gamma=0.02))):
    t0 = time.perf_counter()
    model.fit(Xd_eg, yd_eg)
    sure = time.perf_counter() - t0
    n_model = len(model.estimators_) if hasattr(model, "estimators_") else "45 (iç)"
    print(f"{ad:<13}: ikili model {n_model}, eğitim {sure:.2f} s, test doğruluğu {model.score(Xd_te, yd_te):.4f}")
ovr = OneVsRestClassifier(taban).fit(Xd_eg, yd_eg)
pozitif = np.stack([e.decision_function(Xd_te) > 0 for e in ovr.estimators_], axis=1).sum(axis=1)
print(f"OvR test: tam bir sınıfın pozitif dediği nokta {np.sum(pozitif == 1)}, hiçbirinin "
      f"{np.sum(pozitif == 0)}, birden çoğunun {np.sum(pozitif > 1)} (toplam {len(yd_te)})")
oran = np.bincount(yd_eg)
print(f"OvR'de her ikili problemin pozitif oranı ≈ {oran.mean() / len(yd_eg):.3f} (dengesiz)")


# ===================================================================== 8. SVR
baslik("8. Destek vektör regresyonu: epsilon-duyarsız kayıp")
rng = np.random.default_rng(4)
x8 = np.sort(rng.uniform(0, 1, 60))
t8 = np.sin(2 * np.pi * x8) + rng.normal(0, 0.15, 60)
X8 = x8[:, None]
C8, G8 = 10.0, 20.0
fig, eksen = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
for k, eps in enumerate([0.05, 0.2, 0.4]):
    m = SVR(kernel="rbf", C=C8, gamma=G8, epsilon=eps, tol=1e-8).fit(X8, t8)
    r = t8 - m.predict(X8)
    katsayi = np.zeros(60)
    katsayi[m.support_] = m.dual_coef_.ravel()        # a_n - â_n
    ic = np.abs(r) < eps - 1e-4                  # 1e-4: çözücü duyarlığı payı
    dis = np.abs(r) > eps + 1e-4
    print(f"eps={eps:<4g}: SV {len(m.support_):2d}/60, tüp dışı {dis.sum():2d}, tüp içi {ic.sum():2d}; "
          f"tüp içinde max|katsayı| = {np.abs(katsayi[ic]).max() if ic.any() else 0:.1e}; "
          f"max|katsayı| = {np.abs(katsayi).max():.4f} (<= C = {C8:g}); "
          f"sum katsayı = {katsayi.sum():.1e}; tüp dışında |katsayı| = C: "
          f"{np.allclose(np.abs(katsayi[dis]), C8)}")
    xs = np.linspace(0, 1, 400)[:, None]
    ps = m.predict(xs)
    ax = eksen[k]
    ax.fill_between(xs.ravel(), ps - eps, ps + eps, color="#c9dcf5")
    ax.plot(xs, ps, color="#1f5fbf")
    ax.scatter(x8, t8, s=12, color="#5c6570")
    ax.scatter(x8[m.support_], t8[m.support_], s=40, facecolors="none", edgecolors="#c2571a")
    ax.set_title(f"ε = {eps:g}: {len(m.support_)} destek vektörü", fontsize=10)
    ax.set_xlabel("x")
fig.suptitle(f"SVR (RBF, C = {C8:g}, γ = {G8:g}); mavi bant: ε-tüpü, turuncu halka: destek vektörü")
fig.tight_layout()
fig.savefig(CIKTI / "0016_svr.png", dpi=110)
plt.close(fig)


# ===================================================================== 9. Maliyet
baslik("9. Büyük N'de maliyet: SVC (RBF) ve LinearSVC (20 öznitelik)")
Nler = [1000, 2000, 4000, 8000, 16000]


def sure_olc(model, X, y, tekrar=3):
    """Eğitim süresi: tekrar sayısı kadar ölç, en küçüğünü al (ölçüm gürültüsü azalır)."""
    sureler = []
    for _ in range(tekrar):
        t0 = time.perf_counter()
        model.fit(X, y)
        sureler.append(time.perf_counter() - t0)
    return min(sureler)


sure_rbf, sure_lin = [], []
for N in Nler:
    X9, y9 = make_classification(n_samples=N, n_features=20, n_informative=8, flip_y=0.1, random_state=5)
    X9 = StandardScaler().fit_transform(X9)
    m = SVC(kernel="rbf", C=1.0, gamma="scale")
    sure_rbf.append(sure_olc(m, X9, y9))
    sure_lin.append(sure_olc(LinearSVC(C=1.0, dual="auto", max_iter=10_000), X9, y9))
    print(f"N={N:6d}: SVC {sure_rbf[-1]:7.3f} s (SV {len(m.support_):5d}), LinearSVC {sure_lin[-1]:.4f} s, "
          f"tam Gram matrisi {N * N * 8 / 2**20:7.1f} MiB")
egim_rbf = np.polyfit(np.log(Nler), np.log(sure_rbf), 1)[0]
egim_lin = np.polyfit(np.log(Nler), np.log(sure_lin), 1)[0]
print(f"log-log eğim: SVC {egim_rbf:.2f}, LinearSVC {egim_lin:.2f}")
fig, ax = plt.subplots(figsize=(5.5, 4))
ax.loglog(Nler, sure_rbf, "o-", color="#1f5fbf", label=f"SVC (RBF), eğim {egim_rbf:.2f}")
ax.loglog(Nler, sure_lin, "s-", color="#c2571a", label=f"LinearSVC, eğim {egim_lin:.2f}")
ax.set_xlabel("N (eğitim örneği)")
ax.set_ylabel("eğitim süresi (s)")
ax.legend()
ax.grid(True, which="both", alpha=0.3)
fig.tight_layout()
fig.savefig(CIKTI / "0016_maliyet.png", dpi=110)
plt.close(fig)

print(f"\ntoplam süre: {time.perf_counter() - BASLA:.1f} s")
