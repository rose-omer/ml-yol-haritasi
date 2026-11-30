"""Ders 0011 — Veri sızıntısı ve doğru veri bölme (sizinti_bolme).

Bölümler:
  1. Elle örnekler: ölçekleyici sızıntısı, hedef kodlama (naif ve birini-dışarıda-bırak),
     katmanlı kat sayıları, TimeSeriesSplit(gap), arındırma ve ambargo indisleri,
     E[max(Z1, Z2)] = 1/sqrt(pi), CV ortalamasının varyansı
  2. Saf gürültüde öznitelik seçimi: tüm veride seçim ile pipeline içinde seçim (ESL §7.10.2)
  3. İç içe çapraz doğrulama: hiperparametre seçiminin iyimser yanlılığı
  4. CV tahmininin varyansı, katlar arası bağımlılık; CV ile koşullu hata (ESL §7.12)
  5. Grup sızıntısı (aynı hastanın örnekleri) ve yinelenen örnekler
  6. Zaman sızıntısı: örtüşen etiketler; KFold, TimeSeriesSplit, gap, arındırma + ambargo;
     geleceğe bakan hareketli ortalama; dağılım kaymasında genişleyen ve kayan pencere
  7. Hedef sızıntısı ve ön işlem sızıntısı (doldurma + ölçekleme, hedef kodlama)
  8. Sızıntı tespiti: düşmanca doğrulama ve zaman ekseni denetimi
Yalnız CPU, tohum sabit. Grafikler PNG (kod/cikti/0011_*.png).
"""
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import hypergeom
from sklearn.datasets import make_classification
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import (GridSearchCV, GroupKFold, KFold, StratifiedKFold,
                                     TimeSeriesSplit, cross_val_score, train_test_split)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, TargetEncoder
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

warnings.filterwarnings("ignore", category=FutureWarning)
threadpool_limits(1)        # tek iş parçacığı: küçük veride OpenMP ek yükü HGB'yi 100 kat yavaşlatıyor
CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
np.set_printoptions(precision=6, suppress=True)
BASLA = time.perf_counter()


def gecti(kosul):
    return "GEÇTİ" if kosul else "KALDI"


def kor_auc(skor, y):
    """Tek özniteliğin yönden bağımsız AUC'si: max(AUC, 1 - AUC)."""
    a = roc_auc_score(y, skor)
    return max(a, 1 - a)


# ============================================================ 1. Elle örnekler
print("=== 1. Elle örnekler ===")

# 1a. Ölçekleyici sızıntısı: eğitim (2, 4, 6), test 20. StandardScaler ddof = 0 kullanır.
egt, tst = np.array([2.0, 4.0, 6.0]), np.array([20.0])
sc_e = StandardScaler().fit(egt[:, None])
sc_t = StandardScaler().fit(np.r_[egt, tst][:, None])
print("1a. yalnız eğitimde uydurulan: ort =", sc_e.mean_[0], " std =", round(sc_e.scale_[0], 6),
      " z(test) =", round(sc_e.transform(tst[:, None])[0, 0], 6))
print("    tüm veride uydurulan:     ort =", sc_t.mean_[0], " std =", round(sc_t.scale_[0], 6),
      " z(test) =", round(sc_t.transform(tst[:, None])[0, 0], 6))
print("    tüm veride uydurulunca eğitim z'leri:", sc_t.transform(egt[:, None]).ravel())

# 1b. Hedef kodlama: kategori ve etiket.
kat = np.array(["A", "A", "A", "B", "C", "C"])
yk = np.array([1, 0, 1, 1, 0, 0])
naif = np.array([yk[kat == c].mean() for c in kat])
genel = yk.mean()
loo = np.empty(len(yk))
for i in range(len(yk)):
    diger = (kat == kat[i]) & (np.arange(len(yk)) != i)
    loo[i] = yk[diger].mean() if diger.any() else genel     # tek örnekli kategoride genel ortalama
print("1b. naif kodlama            :", naif.round(6))
print("    birini dışarıda bırak    :", loo.round(6))
print("    tek özellik AUC (naif, LOO):", round(roc_auc_score(yk, naif), 6), round(roc_auc_score(yk, loo), 6))

# 1c. Katmanlı bölme: 10 örnek, 3 pozitif (ilk üç sırada), 3 kat.
yy = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, 0])
Xd = np.zeros((10, 1))
print("1c. KFold(3) kat başına pozitif / boyut:",
      [(int(yy[t].sum()), len(t)) for _, t in KFold(3).split(Xd)])
print("    StratifiedKFold(3)               :",
      [(int(yy[t].sum()), len(t)) for _, t in StratifiedKFold(3).split(Xd, yy)])
# Rastgele kat: pozitif sayısı hipergeometrik (N = 10, 3 pozitif, kat boyutu m).
sifir = np.mean([yy[np.random.default_rng(s).permutation(10)[:3]].sum() == 0 for s in range(20000)])
print(f"    hipergeometrik: Var(m=4) = {hypergeom.var(10, 3, 4):.6f}   P(0 pozitif | m=3) = "
      f"{hypergeom.pmf(0, 10, 3, 3):.6f}   benzetim = {sifir:.4f}")

# 1d. TimeSeriesSplit(3, gap=2), N = 12.
print("1d. TimeSeriesSplit(n_splits=3, gap=2), N = 12:")
for e, t in TimeSeriesSplit(n_splits=3, gap=2).split(np.zeros((12, 1))):
    print("    eğitim", e.tolist(), " test", t.tolist())
print("    max_train_size=3 (kayan pencere):")
for e, t in TimeSeriesSplit(n_splits=3, gap=2, max_train_size=3).split(np.zeros((12, 1))):
    print("    eğitim", e.tolist(), " test", t.tolist())


def arindirilmis_katlar(bas, son, K, ambargo=0):
    """Zaman sıralı bloklu K katlı bölme; arındırma ve ambargo ile.

    bas[i], son[i]: i. örneğin etiketinin dayandığı zaman aralığı [bas, son].
    Her test bloğu için t0 = min bas(test), t1 = max son(test).
    Arındırma: aralığı [t0, t1] ile kesişen eğitim örneği atılır (bas <= t1 ve son >= t0).
    Ambargo: bas değeri (t1, t1 + ambargo] içinde olan eğitim örneği de atılır.
    """
    idx = np.arange(len(bas))
    for test in np.array_split(idx, K):
        t0, t1 = bas[test].min(), son[test].max()
        kesisen = (bas <= t1) & (son >= t0)                 # test örnekleri de bu kümede
        amb = (bas > t1) & (bas <= t1 + ambargo)
        yield idx[~kesisen & ~amb], test


# 1e. Arındırma ve ambargo: N = 20, etiket penceresi h = 2, K = 5, ambargo 2. Üçüncü kat.
t20 = np.arange(20)
e3, t3 = list(arindirilmis_katlar(t20, t20 + 2, K=5, ambargo=2))[2]
print("1e. test:", t3.tolist(), " eğitim:", e3.tolist())
print("    atılan:", sorted(set(range(20)) - set(e3) - set(t3)))

# 1f. İki bağımsız standart normalin en büyüğünün beklentisi 1/sqrt(pi).
z = np.random.default_rng(0).standard_normal((1_000_000, 2))
print(f"1f. E[max(Z1,Z2)] benzetim = {z.max(1).mean():.6f}   1/sqrt(pi) = {1 / np.sqrt(np.pi):.6f}")
z16 = np.random.default_rng(1).standard_normal((200_000, 16))
print(f"    M = 16: E[max] benzetim = {z16.max(1).mean():.4f}   üst sınır sqrt(2 ln 16) = {np.sqrt(2 * np.log(16)):.4f}")

# 1g. CV ortalamasının varyansı: sigma = 0.05, K = 5, rho = 0.2.
s_, K_, r_ = 0.05, 5, 0.2
C = s_**2 * ((1 - r_) * np.eye(K_) + r_ * np.ones((K_, K_)))   # eş korelasyonlu kovaryans
w = np.full(K_, 1 / K_)
print(f"1g. Var(ortalama) = w^T C w = {w @ C @ w:.6f}   formül = {s_**2 * (1 / K_ + (K_ - 1) * r_ / K_):.6f}"
      f"   sd = {np.sqrt(w @ C @ w):.6f}   saf sigma/sqrt(K) = {s_ / np.sqrt(K_):.6f}")
print(f"    kat skorlarından saf SE beklentisi sigma sqrt((1 - rho) / K) = {s_ * np.sqrt((1 - r_) / K_):.6f}   oran = "
      f"{np.sqrt((1 + (K_ - 1) * r_) / (1 - r_)):.4f}")

# ============================================================ 2. Öznitelik seçimi sızıntısı
print("\n=== 2. Saf gürültüde öznitelik seçimi (N = 50, p = 5000, 100 öznitelik, 1-NN, 5 kat) ===")


def kor_sec(X, y, k):
    """|korelasyon|'u en büyük k sütunun indisi ve bütün korelasyonlar."""
    Xc, yc = X - X.mean(0), y - y.mean()
    r = Xc.T @ yc / (np.sqrt((Xc**2).sum(0)) * np.sqrt((yc**2).sum()))
    return np.argsort(-np.abs(r))[:k], r


N2, P2, K2, SIM = 50, 5000, 100, 50
rng = np.random.default_rng(1)
acc_siz, acc_tem, kor_yanlis, kor_dogru = [], [], [], []
ayni_kume = True
for s in range(SIM):
    X = rng.standard_normal((N2, P2))
    y = np.repeat([0, 1], N2 // 2)
    rng.shuffle(y)
    cv = StratifiedKFold(5, shuffle=True, random_state=s)
    sec, _ = kor_sec(X, y, K2)                                   # YANLIŞ: 50 örneğin hepsiyle seçim
    if s == 0:                                                   # f_classif sıralaması |r| ile aynı mı?
        f_sec = SelectKBest(f_classif, k=K2).fit(X, y).get_support(indices=True)
        ayni_kume = set(f_sec) == set(sec)
    acc_siz.append(cross_val_score(KNeighborsClassifier(1), X[:, sec], y, cv=cv).mean())
    boru = make_pipeline(SelectKBest(f_classif, k=K2), KNeighborsClassifier(1))
    acc_tem.append(cross_val_score(boru, X, y, cv=cv).mean())    # DOĞRU: seçim her katta yeniden
    e, t = next(iter(cv.split(X, y)))                            # bir kat: 40 eğitim, 10 test
    _, r_tum = kor_sec(X, y, P2)                                 # işaret: seçimi yapan veride korelasyon
    kor_yanlis.extend(np.sign(r_tum[sec]) * kor_sec(X[t][:, sec], y[t], K2)[1])
    sec_e, r_e = kor_sec(X[e], y[e], K2)
    kor_dogru.extend(np.sign(r_e[sec_e]) * kor_sec(X[t][:, sec_e], y[t], K2)[1])
acc_siz, acc_tem = np.array(acc_siz), np.array(acc_tem)
print("f_classif ile |r| aynı 100 sütunu seçiyor:", ayni_kume)
print(f"sızıntılı (tüm veride seçim) : doğruluk ort = {acc_siz.mean():.4f}  sd = {acc_siz.std():.4f}  "
      f"hata = {1 - acc_siz.mean():.4f}")
print(f"temiz (pipeline içinde seçim): doğruluk ort = {acc_tem.mean():.4f}  sd = {acc_tem.std():.4f}")
se_tem = acc_tem.std(ddof=1) / np.sqrt(SIM)
print(f"seçilen 100 özniteliğin 10 test örneğindeki korelasyon ortalaması: yanlış = "
      f"{np.mean(kor_yanlis):.4f}, doğru = {np.mean(kor_dogru):.4f}")
print(f"eşik: sızıntılı ort > 0.90 ve temiz ort 0.5 +- 3 SE ({3 * se_tem:.4f}) içinde ->",
      gecti(acc_siz.mean() > 0.90 and abs(acc_tem.mean() - 0.5) < 3 * se_tem))

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
bins = np.linspace(-1, 1, 41)
ax[0].hist(kor_yanlis, bins=bins, alpha=0.6, color="tab:red", label="yanlış: seçim tüm veride")
ax[0].hist(kor_dogru, bins=bins, alpha=0.6, color="tab:green", label="doğru: seçim yalnız eğitimde")
ax[0].set_xlabel("seçilen özniteliğin 10 örnekte korelasyonu (seçimdeki işaretle hizalı)")
ax[0].set_ylabel("sayı")
ax[0].legend(fontsize=8)
ax[0].set_title("ESL Şekil 7.10'un yeniden üretimi")
ax[1].hist(acc_siz, bins=np.linspace(0, 1, 41), color="tab:red", alpha=0.7, label="sızıntılı")
ax[1].hist(acc_tem, bins=np.linspace(0, 1, 41), color="tab:green", alpha=0.7, label="pipeline")
ax[1].axvline(0.5, color="k", ls="--", lw=1, label="rastgele tahmin")
ax[1].set_xlabel("5 katlı CV doğruluğu (50 benzetim)")
ax[1].legend(fontsize=8)
ax[1].set_title("Saf gürültü: gerçek doğruluk 0,5")
fig.tight_layout()
fig.savefig(CIKTI / "0011_secim_sizintisi.png", dpi=130)
plt.close(fig)

# ============================================================ 3. İç içe çapraz doğrulama
print("\n=== 3. İç içe ve iç içe olmayan CV (SVC, 4 x 4 ızgara, 5 iç kat, 5 dış kat) ===")
IZGARA = {"C": [0.1, 1, 10, 100], "gamma": [0.01, 0.1, 1, 10]}
R3 = 20
sonuc3 = {"gurultu": [], "sinyal": []}
for r in range(R3):
    rng = np.random.default_rng(100 + r)
    Xg = rng.standard_normal((80, 10))
    yg = np.repeat([0, 1], 40)
    rng.shuffle(yg)
    Xs_all, ys_all = make_classification(n_samples=20080, n_features=10, n_informative=3,
                                         n_redundant=0, flip_y=0.2, class_sep=0.7, random_state=r)
    veri = {"gurultu": (Xg, yg, None),
            "sinyal": (Xs_all[:80], ys_all[:80], (Xs_all[80:], ys_all[80:]))}
    for ad, (X, y, test) in veri.items():
        ic = StratifiedKFold(5, shuffle=True, random_state=r)
        dis = StratifiedKFold(5, shuffle=True, random_state=1000 + r)
        gs = GridSearchCV(SVC(), IZGARA, cv=ic).fit(X, y)
        ic_ice_olmayan = gs.best_score_                           # seçimde kullanılan skorun kendisi
        ic_ice = cross_val_score(GridSearchCV(SVC(), IZGARA, cv=ic), X, y, cv=dis).mean()
        gercek = 0.5 if test is None else gs.score(*test)          # seçilen modelin gerçek doğruluğu
        sonuc3[ad].append((ic_ice_olmayan, ic_ice, gercek))
for ad in sonuc3:
    a = np.array(sonuc3[ad])
    sonuc3[ad] = a
    fark = a[:, 0] - a[:, 1]
    print(f"{ad:8s}: iç içe olmayan = {a[:, 0].mean():.4f}  iç içe = {a[:, 1].mean():.4f}  "
          f"gerçek = {a[:, 2].mean():.4f}  fark ort = {fark.mean():.4f}  "
          f"(SE {fark.std(ddof=1) / np.sqrt(R3):.4f}, {int((fark > 0).sum())}/{R3} tekrarda pozitif)")
a = sonuc3["gurultu"]
fark = a[:, 0] - a[:, 1]
print("eşik: gürültüde iç içe olmayan - iç içe > 2 SE ve iç içe olmayan > 0.5 ->",
      gecti(fark.mean() > 2 * fark.std(ddof=1) / np.sqrt(R3) and a[:, 0].mean() > 0.5))

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for i, ad in enumerate(["gurultu", "sinyal"]):
    a = sonuc3[ad]
    xx = np.arange(R3)
    ax[i].plot(xx, a[:, 0], "o", color="tab:red", ms=4, label="iç içe olmayan (best_score_)")
    ax[i].plot(xx, a[:, 1], "s", color="tab:blue", ms=4, label="iç içe")
    ax[i].plot(xx, a[:, 2], "-", color="k", lw=1, label="gerçek doğruluk")
    ax[i].set_xlabel("tekrar")
    ax[i].set_ylabel("doğruluk")
    ax[i].set_title("saf gürültü (gerçek 0,5)" if ad == "gurultu" else "sinyalli veri (20000 test)")
    ax[i].legend(fontsize=8)
fig.tight_layout()
fig.savefig(CIKTI / "0011_ic_ice_cv.png", dpi=130)
plt.close(fig)

# ============================================================ 4. CV varyansı ve kat bağımlılığı
print("\n=== 4. CV tahmininin varyansı (lojistik regresyon, N = 100, K = 10, 400 veri kümesi) ===")
R4, N4, K4 = 400, 100, 10
wgercek = np.array([1.0, -1.0, 0.5, 0.0, 0.0])
rng = np.random.default_rng(4)
Xt = rng.standard_normal((20000, 5))
yt = (rng.random(20000) < 1 / (1 + np.exp(-Xt @ wgercek))).astype(int)
kat_hata = np.empty((R4, K4))
err_T = np.empty(R4)
for r in range(R4):
    X = rng.standard_normal((N4, 5))
    y = (rng.random(N4) < 1 / (1 + np.exp(-X @ wgercek))).astype(int)
    for k, (e, t) in enumerate(KFold(K4, shuffle=True, random_state=r).split(X)):
        m = LogisticRegression().fit(X[e], y[e])
        kat_hata[r, k] = np.mean(m.predict(X[t]) != y[t])
    err_T[r] = np.mean(LogisticRegression().fit(X, y).predict(Xt) != yt)   # koşullu hata Err_T
cv_tah = kat_hata.mean(1)
S = np.cov(kat_hata, rowvar=False)                      # K x K kovaryans (veri kümeleri üzerinden)
sig2 = np.mean(np.diag(S))
rho = np.mean(S[~np.eye(K4, dtype=bool)]) / sig2
var_formul = sig2 / K4 * (1 + (K4 - 1) * rho)
saf_se = kat_hata.std(1, ddof=1) / np.sqrt(K4)
print(f"ort CV = {cv_tah.mean():.4f}   ort Err_T = {err_T.mean():.4f}   (Err = E[Err_T])")
print(f"sigma^2 (kat hatası varyansı) = {sig2:.6f}   rho (katlar arası korelasyon) = {rho:.4f}")
print(f"Var(CV) gerçek = {cv_tah.var(ddof=1):.6f}   formül sigma^2/K (1 + (K-1) rho) = {var_formul:.6f}")
print(f"sd(CV) gerçek = {cv_tah.std(ddof=1):.4f}   saf SE (kat sd / sqrt K) ortalaması = {saf_se.mean():.4f}")
print(f"korelasyon(CV, Err_T) = {np.corrcoef(cv_tah, err_T)[0, 1]:.4f}   "
      f"sd(CV - Err_T) = {np.std(cv_tah - err_T, ddof=1):.4f}   sd(CV - Err) = {np.std(cv_tah - err_T.mean(), ddof=1):.4f}")
print("eşik: |Var formül / Var gerçek - 1| < 1e-9 ->", gecti(abs(var_formul / cv_tah.var(ddof=1) - 1) < 1e-9))

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(err_T, cv_tah, ".", alpha=0.5)
lim = [min(err_T.min(), cv_tah.min()) - 0.02, max(err_T.max(), cv_tah.max()) + 0.02]
ax[0].plot(lim, lim, "k--", lw=1)
ax[0].set_xlabel("koşullu test hatası Err_T (20000 örnek)")
ax[0].set_ylabel("10 katlı CV hatası")
ax[0].set_title(f"korelasyon = {np.corrcoef(cv_tah, err_T)[0, 1]:.2f}".replace(".", ","))
ax[1].hist(cv_tah, bins=30, alpha=0.7, label="CV tahmini")
ax[1].axvline(err_T.mean(), color="k", ls="--", label="Err = E[Err_T]")
ax[1].set_xlabel("hata")
ax[1].legend(fontsize=8)
ax[1].set_title(f"sd(CV) = {cv_tah.std(ddof=1):.3f}; saf SE ort = {saf_se.mean():.3f}".replace(".", ","))
fig.tight_layout()
fig.savefig(CIKTI / "0011_cv_varyans.png", dpi=130)
plt.close(fig)

OZET = {}          # sızıntılı / temiz AUC özeti (Şekil için)

# ============================================================ 5. Grup sızıntısı ve yinelenenler
print("\n=== 5. Grup sızıntısı: 200 hasta x 5 örnek, etiket hasta düzeyinde ve özniteliklerden bağımsız ===")
rng = np.random.default_rng(5)
P5, M5 = 200, 5
imza = rng.standard_normal((P5, 5))
grup = np.repeat(np.arange(P5), M5)
X5 = imza[grup] + 0.3 * rng.standard_normal((P5 * M5, 5))
y5 = np.repeat(rng.permutation(np.repeat([0, 1], P5 // 2)), M5)
knn = KNeighborsClassifier(5)
auc_kf = cross_val_score(knn, X5, y5, cv=KFold(5, shuffle=True, random_state=0), scoring="roc_auc").mean()
auc_gk = cross_val_score(knn, X5, y5, cv=GroupKFold(5), groups=grup, scoring="roc_auc").mean()
print(f"KFold (karıştırmalı) AUC = {auc_kf:.4f}   GroupKFold AUC = {auc_gk:.4f}")
print("eşik: KFold > 0.8 ve |GroupKFold - 0.5| < 0.1 ->", gecti(auc_kf > 0.8 and abs(auc_gk - 0.5) < 0.1))
OZET["grup"] = (auc_kf, auc_gk)

Xb = rng.standard_normal((200, 5))
yb = rng.integers(0, 2, 200)
kopya = rng.choice(200, 100, replace=False)
Xd, yd = np.r_[Xb, Xb[kopya]], np.r_[yb, yb[kopya]]
cv5 = KFold(5, shuffle=True, random_state=0)
acc_b = cross_val_score(KNeighborsClassifier(1), Xb, yb, cv=cv5).mean()
acc_d = cross_val_score(KNeighborsClassifier(1), Xd, yd, cv=cv5).mean()
print(f"yinelenen yok: 1-NN doğruluk = {acc_b:.4f}   100 satır kopyalanınca = {acc_d:.4f}")

# ============================================================ 6. Zaman sızıntısı
print("\n=== 6. Zaman sızıntısı: 3 yavaş AR(1) öznitelik, etiket = sonraki 20 getirinin toplamı > 0 ===")
rng = np.random.default_rng(6)
T6, H6, PHI = 3000, 20, 0.995
F = np.zeros((T6 + H6, 3))
for t in range(1, T6 + H6):
    F[t] = PHI * F[t - 1] + rng.standard_normal(3)
getiri = rng.standard_normal(T6 + H6)
X6 = F[:T6]
toplam = np.array([getiri[t + 1:t + 1 + H6].sum() for t in range(T6)])
y6 = (toplam > 0).astype(int)                    # etiket aralığı [t+1, t+H]; özniteliklerden bağımsız
print(f"korelasyon(toplam_t, toplam_t+d): d=1: {np.corrcoef(toplam[:-1], toplam[1:])[0, 1]:.4f} (kuram 0.95), "
      f"d=10: {np.corrcoef(toplam[:-10], toplam[10:])[0, 1]:.4f} (kuram 0.50), "
      f"d=20: {np.corrcoef(toplam[:-20], toplam[20:])[0, 1]:.4f} (kuram 0)")
bas6, son6 = np.arange(T6) + 1, np.arange(T6) + H6
knn = KNeighborsClassifier(15)


def cv_auc(model, X, y, katlar):
    return np.mean([roc_auc_score(y[t], model.fit(X[e], y[e]).predict_proba(X[t])[:, 1])
                    for e, t in katlar])


semalar = {
    "KFold karıştırmalı": list(KFold(5, shuffle=True, random_state=0).split(X6)),
    "KFold bloklu": list(KFold(5).split(X6)),
    "TimeSeriesSplit gap=0": list(TimeSeriesSplit(5).split(X6)),
    "TimeSeriesSplit gap=20": list(TimeSeriesSplit(5, gap=H6).split(X6)),
    "arındırılmış K kat, ambargo 0": list(arindirilmis_katlar(bas6, son6, 5, 0)),
    "arındırılmış K kat, ambargo 100": list(arindirilmis_katlar(bas6, son6, 5, 100)),
}
auc6 = {}
for ad, katlar in semalar.items():
    auc6[ad] = cv_auc(knn, X6, y6, katlar)
    print(f"{ad:32s} AUC = {auc6[ad]:.4f}")
print("eşik: karıştırmalı > 0.75 ve arındırılmış (ambargo 100) |AUC - 0.5| < 0.05 ->",
      gecti(auc6["KFold karıştırmalı"] > 0.75 and abs(auc6["arındırılmış K kat, ambargo 100"] - 0.5) < 0.05))
OZET["zaman"] = (auc6["KFold karıştırmalı"], auc6["arındırılmış K kat, ambargo 100"])

gelecek = np.array([getiri[t + 1:t + 6].mean() for t in range(T6)])            # r_{t+1..t+5}
gecmis = np.array([getiri[max(0, t - 4):t + 1].mean() for t in range(T6)])     # r_{t-4..t}
print(f"korelasyon(gelecek ort, toplam) = {np.corrcoef(gelecek, toplam)[0, 1]:.4f} (kuram 0.5)")
lr = LogisticRegression()
tss = list(TimeSeriesSplit(5, gap=H6).split(X6))
auc_gel = cv_auc(lr, gelecek[:, None], y6, tss)
auc_gec = cv_auc(lr, gecmis[:, None], y6, tss)
print(f"TimeSeriesSplit(gap=20) ile: geleceğe bakan ortalama AUC = {auc_gel:.4f}   geçmiş ortalama AUC = {auc_gec:.4f}")

print("\n=== 6b. Genişleyen ve kayan pencere: x ~ N(0, I_2), y = 1[w_t . x + 0.5 gürültü > 0], T = 3000 ===")
rng = np.random.default_rng(10)
X6b = rng.standard_normal((3000, 2))
gur6b = rng.standard_normal(3000)
PENCERE = [None, 1000, 300, 30]                                  # None = genişleyen pencere
auc6b = {}
for ad, aci in [("kayma", np.pi * np.arange(3000) / 3000),     # w_t 3000 adımda 180 derece döner
                ("durağan", np.zeros(3000))]:
    y6b = ((np.cos(aci) * X6b[:, 0] + np.sin(aci) * X6b[:, 1] + 0.5 * gur6b) > 0).astype(int)
    for w_ in PENCERE:
        katlar = TimeSeriesSplit(5, max_train_size=w_).split(X6b)
        auc6b[ad, w_] = [roc_auc_score(y6b[t], LogisticRegression().fit(X6b[e], y6b[e]).predict_proba(X6b[t])[:, 1])
                         for e, t in katlar]
        print(f"{ad:8s} pencere {'genişleyen' if w_ is None else w_:>10}: kat AUC = {np.round(auc6b[ad, w_], 3)}"
              f"  ort = {np.mean(auc6b[ad, w_]):.4f}")
print("eşik: kaymada kayan (300) - genişleyen > 0.1 ve durağanda |fark| < 0.01 ->",
      gecti(np.mean(auc6b["kayma", 300]) - np.mean(auc6b["kayma", None]) > 0.1
            and abs(np.mean(auc6b["durağan", 300]) - np.mean(auc6b["durağan", None])) < 0.01))

fig, ax = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for i, ad in enumerate(["kayma", "durağan"]):
    for w_ in PENCERE:
        ax[i].plot(np.arange(1, 6), auc6b[ad, w_], "o-", ms=4,
                   label="genişleyen" if w_ is None else f"kayan, w = {w_}")
    ax[i].set_xlabel("test katı (zaman sırası)")
    ax[i].set_xticks(np.arange(1, 6))
    ax[i].set_title("kayma: w_t 180 derece döner" if ad == "kayma" else "durağan: w_t sabit")
    ax[i].legend(fontsize=8)
ax[0].set_ylabel("test AUC")
fig.tight_layout()
fig.savefig(CIKTI / "0011_kayan_pencere.png", dpi=130)
plt.close(fig)

# ============================================================ 7. Hedef ve ön işlem sızıntısı
print("\n=== 7a. Hedef sızıntısı: hedeften sonra oluşan öznitelik ===")
X7, y7 = make_classification(n_samples=2000, n_features=8, n_informative=4, n_redundant=0,
                             flip_y=0.1, random_state=7)
rng = np.random.default_rng(7)
sonradan = y7 + 0.3 * rng.standard_normal(len(y7))           # ör. "taburcu notunda tedavi kodu"
X7s = np.column_stack([X7, sonradan])
hgb = HistGradientBoostingClassifier(random_state=0)
cv7 = StratifiedKFold(5, shuffle=True, random_state=0)
auc_ile = cross_val_score(hgb, X7s, y7, cv=cv7, scoring="roc_auc").mean()
auc_siz = cross_val_score(hgb, X7, y7, cv=cv7, scoring="roc_auc").mean()
print(f"CV AUC sızıntılı öznitelikle = {auc_ile:.4f}   onsuz = {auc_siz:.4f}")
tek = [kor_auc(X7s[:, j], y7) for j in range(X7s.shape[1])]
print("tek öznitelik AUC'leri (son sütun sızıntılı):", np.round(tek, 4))
Xe, Xv, ye, yv = train_test_split(X7s, y7, test_size=0.3, random_state=0, stratify=y7)
pi = permutation_importance(hgb.fit(Xe, ye), Xv, yv, scoring="roc_auc", n_repeats=5, random_state=0)
print("permütasyon önemi (AUC düşüşü):", np.round(pi.importances_mean, 4))
OZET["hedef"] = (auc_ile, auc_siz)

print("\n=== 7b. Ön işlem sızıntısı: ortalama ile doldurma + ölçekleme (20 tekrar, KNN-15) ===")
farklar = []
for r in range(20):
    X, y = make_classification(n_samples=300, n_features=20, n_informative=5, n_redundant=0,
                               random_state=200 + r)
    rng = np.random.default_rng(200 + r)
    X[rng.random(X.shape) < 0.2] = np.nan
    cv = StratifiedKFold(5, shuffle=True, random_state=r)
    Xon = StandardScaler().fit_transform(SimpleImputer().fit_transform(X))   # YANLIŞ: tüm veride
    a_siz = cross_val_score(KNeighborsClassifier(15), Xon, y, cv=cv, scoring="roc_auc").mean()
    boru = make_pipeline(SimpleImputer(), StandardScaler(), KNeighborsClassifier(15))
    a_tem = cross_val_score(boru, X, y, cv=cv, scoring="roc_auc").mean()
    farklar.append(a_siz - a_tem)
farklar = np.array(farklar)
print(f"AUC farkı (sızıntılı - pipeline): ort = {farklar.mean():.5f}  sd = {farklar.std(ddof=1):.5f}  "
      f"en büyük |fark| = {np.abs(farklar).max():.5f}")

print("\n=== 7c. Hedef kodlama: 400 düzeyli kategori, etiket kategoriden bağımsız (N = 1000) ===")
rng = np.random.default_rng(8)
kat7 = rng.integers(0, 400, 1000)
y7c = rng.integers(0, 2, 1000)
say = np.bincount(kat7, minlength=400)
top = np.bincount(kat7, weights=y7c, minlength=400)
naif7 = top[kat7] / say[kat7]
loo7 = np.where(say[kat7] > 1, (top[kat7] - y7c) / np.maximum(say[kat7] - 1, 1), y7c.mean())
te = TargetEncoder(target_type="binary", cv=KFold(5, shuffle=True, random_state=0))
capraz7 = te.fit_transform(kat7[:, None], y7c).ravel()           # çapraz uydurma (cross fitting)
print(f"tek öznitelik AUC: naif = {roc_auc_score(y7c, naif7):.4f}   LOO = {roc_auc_score(y7c, loo7):.4f}   "
      f"çapraz uydurma = {roc_auc_score(y7c, capraz7):.4f}")
ters = top_cift = 0                                                # LOO'nun kategori içi ters sızıntısı
for c in np.unique(kat7):
    i = np.flatnonzero(kat7 == c)
    pos, neg = loo7[i][y7c[i] == 1], loo7[i][y7c[i] == 0]
    ters += np.sum(pos[:, None] < neg[None, :])
    top_cift += pos.size * neg.size
print(f"LOO: aynı kategorideki (pozitif, negatif) çiftlerde pozitifin kodu daha küçük: {ters}/{top_cift}")
cv = StratifiedKFold(5, shuffle=True, random_state=0)
a_naif = cross_val_score(LogisticRegression(), naif7[:, None], y7c, cv=cv, scoring="roc_auc").mean()
boru = make_pipeline(TargetEncoder(target_type="binary", cv=KFold(5, shuffle=True, random_state=0)),
                     LogisticRegression())                       # kodlayıcı her katta yalnız eğitimde uyar
a_boru = cross_val_score(boru, kat7[:, None], y7c, cv=cv, scoring="roc_auc").mean()
print(f"CV AUC: tüm veride naif kodlama = {a_naif:.4f}   pipeline içinde TargetEncoder = {a_boru:.4f}")
print("eşik: naif > 0.7 ve |pipeline - 0.5| < 0.05 ->", gecti(a_naif > 0.7 and abs(a_boru - 0.5) < 0.05))
OZET["kodlama"] = (a_naif, a_boru)

# ============================================================ 8. Düşmanca doğrulama
print("\n=== 8. Düşmanca doğrulama: x1 zamanla kayar, x2..x5 durağan (N = 2000) ===")
rng = np.random.default_rng(9)
zaman = np.sort(rng.random(2000))
X8 = rng.standard_normal((2000, 5))
X8[:, 0] += 4.0 * zaman                                          # dağılım kayması
bol = {"rastgele": train_test_split(np.arange(2000), test_size=0.2, random_state=0),
       "zamana göre": (np.arange(1600), np.arange(1600, 2000))}
for ad, (ie, it) in bol.items():
    etiket = np.zeros(2000, int)
    etiket[it] = 1                                               # 1 = test kümesinden
    auc_adv = cross_val_score(HistGradientBoostingClassifier(random_state=0), X8, etiket,
                              cv=StratifiedKFold(5, shuffle=True, random_state=0), scoring="roc_auc").mean()
    tek8 = [kor_auc(X8[:, j], etiket) for j in range(5)]
    print(f"{ad:11s}: düşmanca AUC = {auc_adv:.4f}   tek öznitelik AUC = {np.round(tek8, 3)}   "
          f"max zaman(eğitim) < min zaman(test): {zaman[ie].max() < zaman[it].min()}")
    OZET.setdefault("dusmanca", []).append(auc_adv)

# ------------------------------------------------------------ özet şekli
fig, ax = plt.subplots(figsize=(9, 4))
etk = ["grup\n(hasta)", "zaman\n(örtüşen etiket)", "hedef\nsızıntısı", "hedef\nkodlama"]
anah = ["grup", "zaman", "hedef", "kodlama"]
xx = np.arange(len(etk))
ax.bar(xx - 0.2, [OZET[a][0] for a in anah], 0.4, color="tab:red", label="sızıntılı değerlendirme")
ax.bar(xx + 0.2, [OZET[a][1] for a in anah], 0.4, color="tab:green", label="doğru değerlendirme")
for i, a in enumerate(anah):
    for j, dx in enumerate([-0.2, 0.2]):
        ax.text(i + dx, 0.06, f"{OZET[a][j]:.2f}".replace(".", ","), ha="center",
                fontsize=8, color="white")                       # etiket çubuğun dibinde: 0,5 çizgisiyle çakışmaz
ax.axhline(0.5, color="k", ls="--", lw=1)
ax.set_xticks(xx, etk)
ax.set_ylabel("CV AUC")
ax.set_ylim(0, 1.25)
ax.legend(fontsize=8, loc="upper center", ncol=2)
ax.set_title("Aynı model: sızıntılı ve doğru değerlendirme")
fig.tight_layout()
fig.savefig(CIKTI / "0011_sizinti_ozet.png", dpi=130)
plt.close(fig)

print("\nPNG:", "0011_secim_sizintisi.png", "0011_ic_ice_cv.png", "0011_cv_varyans.png", "0011_kayan_pencere.png",
      "0011_sizinti_ozet.png")
print(f"süre: {time.perf_counter() - BASLA:.1f} sn")
