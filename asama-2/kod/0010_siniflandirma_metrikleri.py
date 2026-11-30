"""Ders 0010 — Sınıflandırma metrikleri ve uygun skor kuralları (siniflandirma_metrikleri).

Bölümler:
  1. Elle örnek: 10 örnek; karışıklık matrisi, kesinlik, duyarlılık, F1, F_beta;
     ROC noktaları, AUC üç yoldan (yamuk alan, çift sayımı ve sıra toplamı), AP; sklearn ile karşılaştırma
  2. Büyük veri: ROC-AUC'yi yamuk alan ve sıra toplamı (Mann-Whitney) ile sıfırdan hesapla;
     sklearn roc_auc_score ve average_precision_score ile fark (eşik 1e-12); bağlı skorlar
  3. Sınıf dengesizliği: aynı skor dağılımı, pozitif oranı 0.5 / 0.1 / 0.01; ROC-AUC sabit, AP düşer
  4. Maliyet eşiği: t* = c_FP / (c_FP + c_FN); kalibre ve aşırı güvenli modelde ortalama maliyet taraması
  5. Uygun skor kuralları: beklenen log-kayıp, Brier ve mutlak hata; q'ya göre en küçük nokta
  6. Brier ayrıştırması: kesikli tahminde REL - RES + UNC = BS (tam eşitlik); sürekli tahmin kutulanınca kalan terimler
  7. Çok sınıflı metrikler: makro, mikro ve ağırlıklı ortalama; sklearn ile karşılaştırma
  8. Regresyon metrikleri: MAE, RMSE, MAPE; en iyi sabit tahmin ve MAPE'nin tuzakları
  9. İki modeli karşılaştırma: McNemar testi (ESL Al. 10.6 sayıları) ve eşli bootstrap güven aralığı
     (rastgele orman ve HistGradientBoosting aynı test kümesinde)
Yalnız CPU, tohum sabit, yaklaşık 10-30 saniye. Grafikler PNG (kod/cikti/0010_*.png).
"""
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
from scipy import special, stats
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,
                             f1_score, fbeta_score, log_loss, mean_absolute_error,
                             mean_absolute_percentage_error, precision_recall_fscore_support,
                             precision_score, recall_score, roc_auc_score, root_mean_squared_error)
from sklearn.model_selection import train_test_split
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier

CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
np.set_printoptions(precision=6, suppress=True)
BASLA = time.perf_counter()
ESIK = 1e-12                               # sıfırdan hesap ile sklearn arasındaki izinli fark
VIRGUL = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))   # eksen sayılarında ondalık virgül


def gecti(fark, esik=ESIK):
    return "GEÇTİ" if fark < esik else "KALDI"


# ---------------------------------------------------------------- sıfırdan metrikler
def karisiklik(y, yhat):
    """İkili karışıklık matrisi sayıları: (TN, FP, FN, TP)."""
    y, yhat = np.asarray(y), np.asarray(yhat)
    tp = int(np.sum((y == 1) & (yhat == 1)))
    fp = int(np.sum((y == 0) & (yhat == 1)))
    fn = int(np.sum((y == 1) & (yhat == 0)))
    tn = int(np.sum((y == 0) & (yhat == 0)))
    return tn, fp, fn, tp


def f_beta(tp, fp, fn, beta):
    """F_beta = (1+b^2) TP / ((1+b^2) TP + b^2 FN + FP)  (PML1 (5.25))."""
    b2 = beta * beta
    return (1 + b2) * tp / ((1 + b2) * tp + b2 * fn + fp)


def roc_egrisi(y, s):
    """ROC noktaları. Eşik büyükten küçüğe her farklı skor değerinden geçer.
    Aynı skoru taşıyan örnekler birlikte sınıf değiştirir (bağ = tek adım, çapraz parça)."""
    y, s = np.asarray(y), np.asarray(s, dtype=float)
    sira = np.argsort(-s, kind="mergesort")          # azalan skor
    y, s = y[sira], s[sira]
    son = np.r_[np.nonzero(np.diff(s))[0], len(s) - 1]   # her farklı değerin son indisi
    tp = np.cumsum(y)[son]                           # eşik >= s iken TP
    fp = np.cumsum(1 - y)[son]
    n_pos, n_neg = y.sum(), len(y) - y.sum()
    fpr = np.r_[0.0, fp / n_neg]
    tpr = np.r_[0.0, tp / n_pos]
    return fpr, tpr, s[son], tp, fp


def auc_yamuk(fpr, tpr):
    """Yamuk kuralı: toplam (x_k - x_{k-1}) (y_k + y_{k-1}) / 2."""
    return float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2))


def auc_ciftler(y, s):
    """Tanım: her (pozitif, negatif) çiftinde s+ > s- ise 1, eşitse 1/2. O(n+ n-)."""
    y, s = np.asarray(y), np.asarray(s, dtype=float)
    sp, sn = s[y == 1][:, None], s[y == 0][None, :]
    return float(np.mean((sp > sn) + 0.5 * (sp == sn)))


def auc_sira(y, s):
    """Mann-Whitney: U = R+ - n+(n+ + 1)/2, AUC = U / (n+ n-). Bağlarda ortalama sıra."""
    y, s = np.asarray(y), np.asarray(s, dtype=float)
    r = stats.rankdata(s)                            # 1'den başlar; bağlara ortalama sıra
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    u = r[y == 1].sum() - n_pos * (n_pos + 1) / 2
    return float(u / (n_pos * n_neg)), float(u)


def ortalama_kesinlik(y, s):
    """AP = toplam (R_k - R_{k-1}) P_k; k farklı eşikler (sklearn tanımı, enterpolasyonsuz)."""
    _, tpr, _, tp, fp = roc_egrisi(y, s)
    kesinlik = tp / (tp + fp)
    return float(np.sum(np.diff(tpr) * kesinlik))


# ================================================================ 1. Elle örnek
print("=== 1. Elle örnek: 10 örnek ===")
s1 = np.array([0.9, 0.8, 0.7, 0.6, 0.55, 0.5, 0.4, 0.4, 0.3, 0.1])
y1 = np.array([1, 1, 0, 1, 1, 0, 0, 1, 0, 0])
yhat1 = (s1 >= 0.5).astype(int)
tn, fp, fn, tp = karisiklik(y1, yhat1)
print(f"eşik 0.5: TP = {tp}, FP = {fp}, FN = {fn}, TN = {tn}")
print("sklearn confusion_matrix [[TN, FP], [FN, TP]] =", confusion_matrix(y1, yhat1).tolist())
P, R = tp / (tp + fp), tp / (tp + fn)
print(f"kesinlik = {P:.6f}  duyarlılık = {R:.6f}  FPR = {fp / (fp + tn):.6f}  doğruluk = {(tp + tn) / 10:.6f}")
for b in (1.0, 2.0, 0.5):
    print(f"F_{b:g} = {f_beta(tp, fp, fn, b):.6f}   sklearn fbeta_score = {fbeta_score(y1, yhat1, beta=b):.6f}")
print(f"F1 harmonik ortalamadan: 2PR/(P+R) = {2 * P * R / (P + R):.6f}")
fpr1, tpr1, esik1, _, _ = roc_egrisi(y1, s1)
print("ROC noktaları (eşik: FPR, TPR):")
print("  başlangıç: (0.0, 0.0)")
for e, a, b in zip(esik1, fpr1[1:], tpr1[1:]):
    print(f"  s >= {e:<4g}: ({a:.1f}, {b:.1f})")
auc_y = auc_yamuk(fpr1, tpr1)
auc_c = auc_ciftler(y1, s1)
auc_r, u1 = auc_sira(y1, s1)
print(f"AUC yamuk = {auc_y:.6f}  çift sayımı = {auc_c:.6f}  sıra toplamı = {auc_r:.6f} (U = {u1:g})")
print(f"pozitiflerin ortalama sıraları = {stats.rankdata(s1)[y1 == 1]}  toplam = {stats.rankdata(s1)[y1 == 1].sum():g}")
print(f"sklearn roc_auc_score = {roc_auc_score(y1, s1):.6f}")
ap1 = ortalama_kesinlik(y1, s1)
print(f"AP sıfırdan = {ap1:.6f}  sklearn average_precision_score = {average_precision_score(y1, s1):.6f}")

# ================================================================ 2. Büyük veri
print("\n=== 2. ROC-AUC ve AP sıfırdan, sklearn ile karşılaştırma ===")
X, y = make_classification(n_samples=6000, n_features=10, n_informative=4, n_redundant=2,
                           flip_y=0.05, class_sep=0.8, random_state=0)
X_egt, X_test, y_egt, y_test = train_test_split(X, y, test_size=0.5, random_state=0, stratify=y)
lr = LogisticRegression(C=1.0, max_iter=1000).fit(X_egt, y_egt)
s_lr = lr.predict_proba(X_test)[:, 1]
fpr, tpr, _, _, _ = roc_egrisi(y_test, s_lr)
a_yamuk = auc_yamuk(fpr, tpr)
a_sira, _ = auc_sira(y_test, s_lr)
a_cift = auc_ciftler(y_test, s_lr)
a_sk = roc_auc_score(y_test, s_lr)
print(f"test: N = {len(y_test)}, pozitif = {y_test.sum()}")
print(f"AUC yamuk = {a_yamuk:.12f}")
print(f"AUC sıra  = {a_sira:.12f}")
print(f"AUC çift  = {a_cift:.12f}")
print(f"sklearn   = {a_sk:.12f}")
f = max(abs(a_yamuk - a_sk), abs(a_sira - a_sk), abs(a_cift - a_sk))
print(f"en büyük fark = {f:.1e} (eşik 1e-12: {gecti(f)})")
ap_biz, ap_sk = ortalama_kesinlik(y_test, s_lr), average_precision_score(y_test, s_lr)
print(f"AP sıfırdan = {ap_biz:.12f}  sklearn = {ap_sk:.12f}  fark = {abs(ap_biz - ap_sk):.1e} "
      f"(eşik 1e-12: {gecti(abs(ap_biz - ap_sk))})")
s_bag = np.round(s_lr, 1)                         # kaba yuvarlama: çok sayıda bağ
print(f"bağlı skorlar (1 ondalık, {len(np.unique(s_bag))} farklı değer):")
a1, a2, a3 = auc_yamuk(*roc_egrisi(y_test, s_bag)[:2]), auc_sira(y_test, s_bag)[0], roc_auc_score(y_test, s_bag)
a4 = float(np.mean((s_bag[y_test == 1][:, None] > s_bag[y_test == 0][None, :])))
print(f"  yamuk = {a1:.12f}  sıra = {a2:.12f}  sklearn = {a3:.12f}  fark = {max(abs(a1 - a3), abs(a2 - a3)):.1e}")
print(f"  bağlara 1/2 vermeden P(s+ > s-) = {a4:.6f}  (yarım puanın etkisi = {a3 - a4:.6f})")
ap_b = ortalama_kesinlik(y_test, s_bag)
print(f"  AP sıfırdan = {ap_b:.12f}  sklearn = {average_precision_score(y_test, s_bag):.12f}")

# ================================================================ 3. Sınıf dengesizliği
print("\n=== 3. Sınıf dengesizliği: ROC-AUC sabit, AP düşer ===")
rng = np.random.default_rng(3)
MU, N_NEG = 1.5, 100_000                         # negatif skor ~ N(0,1), pozitif skor ~ N(1.5, 1)
print(f"kuramsal AUC = Phi(mu/sqrt(2)) = {stats.norm.cdf(MU / np.sqrt(2)):.6f}")
t_sabit = 1.645                                  # negatiflerde FPR = 0.05 veren eşik
tpr_k, fpr_k = stats.norm.sf(t_sabit - MU), stats.norm.sf(t_sabit)
egriler = {}
print(f"sabit eşik t = {t_sabit}: kuramsal TPR = {tpr_k:.4f}, FPR = {fpr_k:.4f}")
print(" pi     n+      AUC     AP      eşikte: TP     FP     kesinlik  (5.28) TPR/(TPR+FPR/r)")
for pi in (0.5, 0.1, 0.01):
    n_pos = int(round(N_NEG * pi / (1 - pi)))
    s = np.r_[rng.normal(MU, 1, n_pos), rng.normal(0, 1, N_NEG)]
    yy = np.r_[np.ones(n_pos, int), np.zeros(N_NEG, int)]
    auc, ap = roc_auc_score(yy, s), average_precision_score(yy, s)
    tp_, fp_ = int(np.sum(s[yy == 1] >= t_sabit)), int(np.sum(s[yy == 0] >= t_sabit))
    r = pi / (1 - pi)
    print(f"{pi:<5} {n_pos:>6}  {auc:.4f}  {ap:.4f}  {tp_:>12} {fp_:>6}  {tp_ / (tp_ + fp_):.4f}    "
          f"{tpr_k / (tpr_k + fpr_k / r):.4f}")
    egriler[pi] = (yy, s)

fig, ax = plt.subplots(1, 2, figsize=(9.6, 4.0))
renk = {0.5: "#1f5fbf", 0.1: "#c2571a", 0.01: "#1a7f37"}
for pi, (yy, s) in egriler.items():
    fp_, tp_r, _, tp_, fpn = roc_egrisi(yy, s)
    ax[0].plot(fp_, tp_r, color=renk[pi], lw=1.6, label=f"π = {pi}, AUC = {roc_auc_score(yy, s):.3f}".replace(".", ","))
    ax[1].plot(tp_r[1:], tp_ / (tp_ + fpn), color=renk[pi], lw=1.6,
               label=f"π = {pi}, AP = {average_precision_score(yy, s):.3f}".replace(".", ","))
    ax[1].axhline(pi, color=renk[pi], lw=0.8, ls=":")
ax[0].plot([0, 1], [0, 1], color="0.6", lw=0.8, ls="--")
ax[0].set_xlabel("FPR"); ax[0].set_ylabel("TPR (duyarlılık)"); ax[0].set_title("ROC: üç eğri üst üste")
ax[1].set_xlabel("duyarlılık"); ax[1].set_ylabel("kesinlik"); ax[1].set_title("PR: pozitif oranı düştükçe iner")
ax[1].set_ylim(0, 1.02)
for a in ax:
    a.legend(fontsize=8, loc="lower right" if a is ax[0] else "upper right"); a.grid(alpha=0.3)
    a.xaxis.set_major_formatter(VIRGUL); a.yaxis.set_major_formatter(VIRGUL)
fig.tight_layout()
fig.savefig(CIKTI / "0010_roc_pr_dengesizlik.png", dpi=130)
plt.close(fig)

# ================================================================ 4. Maliyet eşiği
print("\n=== 4. Maliyet matrisinden karar eşiği ===")
C_FP, C_FN = 1.0, 4.0
t_yildiz = C_FP / (C_FP + C_FN)
print(f"c_FP = {C_FP}, c_FN = {C_FN} -> t* = c_FP/(c_FP+c_FN) = {t_yildiz:.4f}")
p_ornek = 0.3
print(f"elle: p = {p_ornek}: 'pozitif' de -> beklenen maliyet (1-p) c_FP = {(1 - p_ornek) * C_FP:.2f}; "
      f"'negatif' de -> p c_FN = {p_ornek * C_FN:.2f}")
rng = np.random.default_rng(4)
N4 = 400_000
p_gercek = special.expit(rng.normal(-1.0, 1.5, N4))     # gerçek P(Y=1|x)
y4 = (rng.random(N4) < p_gercek).astype(int)
q_asiri = special.expit(2.0 * special.logit(p_gercek))  # aşırı güvenli model: logit iki katı
esikler = np.round(np.arange(0.01, 0.991, 0.01), 2)


def ortalama_maliyet(skor, t):
    karar = skor >= t
    return (C_FP * np.sum(karar & (y4 == 0)) + C_FN * np.sum(~karar & (y4 == 1))) / N4


m_kal = np.array([ortalama_maliyet(p_gercek, t) for t in esikler])
m_asiri = np.array([ortalama_maliyet(q_asiri, t) for t in esikler])
print(f"kalibre skor: en iyi tarama eşiği = {esikler[m_kal.argmin()]:.2f}, maliyet = {m_kal.min():.5f}; "
      f"t* = 0.20'de {ortalama_maliyet(p_gercek, t_yildiz):.5f}; t = 0.50'de {ortalama_maliyet(p_gercek, 0.5):.5f}")
print(f"aşırı güvenli skor: en iyi tarama eşiği = {esikler[m_asiri.argmin()]:.2f}, maliyet = {m_asiri.min():.5f}; "
      f"t* = 0.20'de {ortalama_maliyet(q_asiri, t_yildiz):.5f}")
print(f"aşırı güvenli modelde doğru eşik = expit(2 logit 0.2) = {special.expit(2 * special.logit(t_yildiz)):.4f}")

# ================================================================ 5. Uygun skor kuralları
print("\n=== 5. Uygun skor kuralları: beklenen skor q'ya göre ===")
p = 0.3
q = np.linspace(0.001, 0.999, 999)
e_log = -(p * np.log(q) + (1 - p) * np.log(1 - q))
e_brier = (q - p) ** 2 + p * (1 - p)
e_brier_tanim = p * (q - 1) ** 2 + (1 - p) * q ** 2
e_mutlak = p * (1 - q) + (1 - p) * q
print(f"p = {p}: Brier iki yazım farkı = {np.max(np.abs(e_brier - e_brier_tanim)):.1e}")
for ad, e in (("log-kayıp", e_log), ("Brier", e_brier), ("mutlak |q-y|", e_mutlak)):
    print(f"  {ad:<13} en küçük q = {q[e.argmin()]:.3f}, değer = {e.min():.6f}")
print(f"  log: q = 0.3 -> {-(p * np.log(0.3) + 0.7 * np.log(0.7)):.6f}, q = 0.5 -> {np.log(2):.6f}, "
      f"KL(0.3 || 0.5) = {np.log(2) + (p * np.log(0.3) + 0.7 * np.log(0.7)):.6f}")
print(f"  Brier: q = 0.3 -> {(0.3 - p) ** 2 + p * (1 - p):.4f}, q = 0.5 -> {(0.5 - p) ** 2 + p * (1 - p):.4f}")
rng = np.random.default_rng(5)
N5 = 200_000
p5 = rng.beta(2, 3, N5)
y5 = (rng.random(N5) < p5).astype(int)
for ad, qq in (("dürüst q = p", p5), ("yuvarlanmış q = 1[p>=0.5]", (p5 >= 0.5).astype(float)),
               ("sabit q = ortalama", np.full(N5, y5.mean()))):
    qk = np.clip(qq, 1e-15, 1 - 1e-15)
    print(f"  {ad:<26} log = {log_loss(y5, qk):.4f}  Brier = {brier_score_loss(y5, qq):.4f}  "
          f"mutlak = {np.mean(np.abs(qq - y5)):.4f}")
P3 = np.array([[.7, .2, .1], [.1, .8, .1], [.2, .2, .6], [.3, .4, .3]])
y3 = np.array([0, 1, 2, 1])
bs_vektor = np.mean(np.sum((P3 - np.eye(3)[y3]) ** 2, axis=1))
print(f"çok sınıflı Brier (PML1 (5.44)) = {bs_vektor:.4f}; sklearn brier_score_loss = {brier_score_loss(y3, P3):.4f}")
q2 = np.array([0.2, 0.7, 0.9]); o2 = np.array([0, 1, 1])
print(f"ikili: sklearn = {brier_score_loss(o2, q2):.6f}; iki sınıflı vektör biçimi = "
      f"{np.mean(np.sum((np.c_[1 - q2, q2] - np.eye(2)[o2]) ** 2, axis=1)):.6f} (iki katı)")

fig, ax = plt.subplots(figsize=(7.2, 4.0))
ax.plot(q, e_log - e_log.min(), color="#1f5fbf", lw=1.8, label="log-kayıp (fazlası = KL)")
ax.plot(q, e_brier - e_brier.min(), color="#c2571a", lw=1.8, label="Brier (fazlası = (q-p)²)")
ax.plot(q, e_mutlak - e_mutlak.min(), color="#7a3fb5", lw=1.8, ls="--", label="mutlak |q-y| (uygun değil)")
ax.axvline(p, color="0.4", lw=0.8, ls=":")
ax.text(p + 0.01, 0.75, "q = p = 0,3", fontsize=9)
ax.set_xlabel("tahmin q"); ax.set_ylabel("beklenen skor - en küçük değeri")
ax.set_ylim(0, 0.8); ax.legend(fontsize=8); ax.grid(alpha=0.3)
ax.xaxis.set_major_formatter(VIRGUL); ax.yaxis.set_major_formatter(VIRGUL)
ax.set_title("Gerçek olasılık p = 0,3 iken beklenen skor")
fig.tight_layout()
fig.savefig(CIKTI / "0010_uygun_skor.png", dpi=130)
plt.close(fig)


# ================================================================ 6. Brier ayrıştırması
def brier_ayristir(f, o, kutu):
    """kutu: her örneğin grup numarası. REL, RES, UNC ve kutu içi terimler (WBV, WBC)."""
    N = len(o)
    ob = o.mean()
    rel = res = wbv = wbc = 0.0
    for k in np.unique(kutu):
        m = kutu == k
        nk, fk, ok = m.sum(), f[m].mean(), o[m].mean()
        rel += nk * (fk - ok) ** 2
        res += nk * (ok - ob) ** 2
        wbv += np.sum((f[m] - fk) ** 2)
        wbc += np.sum((f[m] - fk) * (o[m] - ok))
    return rel / N, res / N, ob * (1 - ob), wbv / N, wbc / N


print("\n=== 6. Brier ayrıştırması (Murphy 1973) ===")
f6 = np.array([0.2] * 5 + [0.8] * 5)
o6 = np.array([1, 1, 0, 0, 0, 1, 1, 1, 1, 0])
bs = np.mean((f6 - o6) ** 2)
rel, res, unc, _, _ = brier_ayristir(f6, o6, f6)
print(f"elle: BS = {bs:.6f}; REL = {rel:.6f}, RES = {res:.6f}, UNC = {unc:.6f}; "
      f"REL - RES + UNC = {rel - res + unc:.6f}")
rng = np.random.default_rng(6)
N6 = 50_000
p6 = rng.beta(2, 3, N6)
o = (rng.random(N6) < p6).astype(float)
f_kesikli = np.round(np.clip(special.expit(1.6 * special.logit(p6) + 0.3), 0, 1), 1)  # 11 değer
bs = np.mean((f_kesikli - o) ** 2)
rel, res, unc, wbv, wbc = brier_ayristir(f_kesikli, o, f_kesikli)
print(f"kesikli tahmin ({len(np.unique(f_kesikli))} farklı değer): BS = {bs:.12f}")
print(f"  REL = {rel:.6f}, RES = {res:.6f}, UNC = {unc:.6f}; REL - RES + UNC = {rel - res + unc:.12f}")
print(f"  fark = {abs(bs - (rel - res + unc)):.1e} (eşik 1e-12: {gecti(abs(bs - (rel - res + unc)))})")
print(f"  sklearn brier_score_loss = {brier_score_loss(o, f_kesikli):.12f}")
f_surekli = special.expit(1.6 * special.logit(p6) + 0.3)
kutu = np.minimum((f_surekli * 10).astype(int), 9)        # 10 eşit genişlikli kutu
bs = np.mean((f_surekli - o) ** 2)
rel, res, unc, wbv, wbc = brier_ayristir(f_surekli, o, kutu)
print(f"sürekli tahmin, 10 kutu: BS = {bs:.6f}; REL - RES + UNC = {rel - res + unc:.6f}; "
      f"fark = {bs - (rel - res + unc):.6f}")
print(f"  kutu içi terimler: WBV = {wbv:.6f}, WBC = {wbc:.6f}; "
      f"REL - RES + UNC + WBV - 2 WBC = {rel - res + unc + wbv - 2 * wbc:.12f} (fark {abs(bs - (rel - res + unc + wbv - 2 * wbc)):.1e})")

# ================================================================ 7. Çok sınıflı
print("\n=== 7. Çok sınıflı: makro, mikro, ağırlıklı ===")
CM = np.array([[8, 1, 1], [2, 5, 1], [1, 1, 2]])          # satır: gerçek, sütun: tahmin
yt = np.concatenate([[i] * CM[i].sum() for i in range(3)])
yp = np.concatenate([np.repeat(np.arange(3), CM[i]) for i in range(3)])
print("karışıklık matrisi (sklearn) =", confusion_matrix(yt, yp).tolist())
tp_c = np.diag(CM).astype(float)
fp_c = CM.sum(0) - tp_c
fn_c = CM.sum(1) - tp_c
destek = CM.sum(1)
Pc, Rc = tp_c / (tp_c + fp_c), tp_c / (tp_c + fn_c)
Fc = 2 * tp_c / (2 * tp_c + fp_c + fn_c)
print(f"sınıf başına P = {Pc}, R = {Rc}, F1 = {Fc}, destek = {destek}")
biz = {"macro": (Pc.mean(), Rc.mean(), Fc.mean()),
       "weighted": tuple((v * destek).sum() / destek.sum() for v in (Pc, Rc, Fc)),
       "micro": (tp_c.sum() / (tp_c.sum() + fp_c.sum()), tp_c.sum() / (tp_c.sum() + fn_c.sum()),
                 2 * tp_c.sum() / (2 * tp_c.sum() + fp_c.sum() + fn_c.sum()))}
en_fark = 0.0
for ort, (pp, rr, ff) in biz.items():
    sk = precision_recall_fscore_support(yt, yp, average=ort)[:3]
    en_fark = max(en_fark, *(abs(a - b) for a, b in zip((pp, rr, ff), sk)))
    print(f"  {ort:<8}: P = {pp:.6f}  R = {rr:.6f}  F1 = {ff:.6f}   sklearn = "
          f"({sk[0]:.6f}, {sk[1]:.6f}, {sk[2]:.6f})")
print(f"en büyük fark = {en_fark:.1e} (eşik 1e-12: {gecti(en_fark)});  doğruluk = {tp_c.sum() / CM.sum():.6f}")
print(f"makro F1 != F1(makro P, makro R): {Fc.mean():.6f} vs "
      f"{2 * Pc.mean() * Rc.mean() / (Pc.mean() + Rc.mean()):.6f}")

# ================================================================ 8. Regresyon metrikleri
print("\n=== 8. Regresyon metrikleri ===")
y8 = np.array([100.0, 200.0, 2.0, 150.0])
yh8 = np.array([110.0, 180.0, 12.0, 150.0])
mae = np.mean(np.abs(y8 - yh8)); rmse = np.sqrt(np.mean((y8 - yh8) ** 2)); mape = np.mean(np.abs(y8 - yh8) / np.abs(y8))
print(f"elle: MAE = {mae:.4f} (sklearn {mean_absolute_error(y8, yh8):.4f}), "
      f"RMSE = {rmse:.4f} (sklearn {root_mean_squared_error(y8, yh8):.4f}), "
      f"MAPE = {mape:.4f} (sklearn {mean_absolute_percentage_error(y8, yh8):.4f})")
print(f"  y = 2 olan tek örneğin MAPE payı = {(10 / 2) / 4:.4f} / {mape:.4f}")
print(f"  y = 0 içeren veri: sklearn MAPE([0, 1], [1, 1]) = {mean_absolute_percentage_error([0.0, 1.0], [1.0, 1.0]):.3e}")
print(f"  asimetri: y = 100, tahmin 50 -> APE = {abs(100 - 50) / 100:.2f}; tahmin 150 -> {abs(100 - 150) / 100:.2f}; "
      f"y = 50, tahmin 100 -> {abs(50 - 100) / 50:.2f}")
rng = np.random.default_rng(8)
y_ln = rng.lognormal(mean=3.0, sigma=0.8, size=20_000)
c = np.linspace(5, 60, 5501)
mae_c = np.array([np.mean(np.abs(y_ln - ci)) for ci in c])
mse_c = np.array([np.mean((y_ln - ci) ** 2) for ci in c])
mape_c = np.array([np.mean(np.abs(y_ln - ci) / y_ln) for ci in c])
print(f"log-normal y (N = 20000): ortalama = {y_ln.mean():.3f}, ortanca = {np.median(y_ln):.3f}")
print(f"  en iyi sabit: MSE -> {c[mse_c.argmin()]:.2f}, MAE -> {c[mae_c.argmin()]:.2f}, MAPE -> {c[mape_c.argmin()]:.2f}")
w = 1 / y_ln
sira = np.argsort(y_ln)
kum = np.cumsum(w[sira]) / w.sum()
print(f"  1/y ağırlıklı ortanca = {y_ln[sira][np.searchsorted(kum, 0.5)]:.2f}; "
      f"kuramsal: e^(mu - sigma^2) = {np.exp(3.0 - 0.64):.2f}, ortanca e^mu = {np.exp(3.0):.2f}, "
      f"ortalama e^(mu + sigma^2/2) = {np.exp(3.0 + 0.32):.2f}")

# ================================================================ 9. McNemar ve eşli bootstrap
print("\n=== 9. İki modeli karşılaştırma ===")


def mcnemar(b, c):
    """b: yalnız A doğru (B yanlış), c: yalnız B doğru. Ki-kare (düzeltmesiz, düzeltmeli) ve kesin binom."""
    n = b + c
    chi = (b - c) ** 2 / n
    chi_d = (abs(b - c) - 1) ** 2 / n
    p_kesin = min(1.0, 2 * stats.binom.cdf(min(b, c), n, 0.5))
    return chi, stats.chi2.sf(chi, 1), chi_d, stats.chi2.sf(chi_d, 1), p_kesin


chi, pc, chid, pd_, pk = mcnemar(33, 18)
print(f"ESL Al. 10.6 (GAM yanlış/GBM doğru = 33, tersi = 18): ki-kare = {chi:.4f}, p = {pc:.4f}; "
      f"düzeltmeli = {chid:.4f}, p = {pd_:.4f}; kesin binom p = {pk:.4f}")
print(f"  scipy binomtest p = {stats.binomtest(18, 51, 0.5).pvalue:.4f}")
orman = RandomForestClassifier(n_estimators=200, random_state=0).fit(X_egt, y_egt)
hgb = HistGradientBoostingClassifier(random_state=0).fit(X_egt, y_egt)
s_rf = orman.predict_proba(X_test)[:, 1]
s_hgb = hgb.predict_proba(X_test)[:, 1]
dA = (s_rf >= 0.5).astype(int) == y_test
dB = (s_hgb >= 0.5).astype(int) == y_test
n11, n10, n01, n00 = (np.sum(dA & dB), np.sum(dA & ~dB), np.sum(~dA & dB), np.sum(~dA & ~dB))
print(f"rastgele orman (A) ve HistGradientBoosting (B), aynı test kümesi N = {len(y_test)}:")
print(f"  doğruluk A = {dA.mean():.4f}, B = {dB.mean():.4f}, fark = {dA.mean() - dB.mean():.4f}")
print(f"  ikisi doğru = {n11}, yalnız A doğru = {n10}, yalnız B doğru = {n01}, ikisi yanlış = {n00}")
chi, pc, chid, pd_, pk = mcnemar(n10, n01)
print(f"  McNemar ki-kare = {chi:.4f}, p = {pc:.2e}; düzeltmeli p = {pd_:.2e}; kesin binom p = {pk:.2e}")
B_BOOT = 2000
rng = np.random.default_rng(9)
n = len(y_test)
fark_eli, fark_bag, auc_fark = np.empty(B_BOOT), np.empty(B_BOOT), np.empty(B_BOOT)
for b in range(B_BOOT):
    i = rng.integers(0, n, n)                     # eşli: iki model aynı indislerle
    j = rng.integers(0, n, n)                     # eşsiz: B için ayrı örneklem (yanlış yöntem)
    fark_eli[b] = dA[i].mean() - dB[i].mean()
    fark_bag[b] = dA[i].mean() - dB[j].mean()
    auc_fark[b] = roc_auc_score(y_test[i], s_rf[i]) - roc_auc_score(y_test[i], s_hgb[i])
ga = np.percentile(fark_eli, [2.5, 97.5])
gb = np.percentile(fark_bag, [2.5, 97.5])
gc = np.percentile(auc_fark, [2.5, 97.5])
print(f"  eşli bootstrap (B = {B_BOOT}) doğruluk farkı %95 GA = [{ga[0]:.4f}, {ga[1]:.4f}], std = {fark_eli.std(ddof=1):.4f}")
print(f"  eşsiz bootstrap doğruluk farkı %95 GA = [{gb[0]:.4f}, {gb[1]:.4f}], std = {fark_bag.std(ddof=1):.4f}")
auc_A, auc_B = roc_auc_score(y_test, s_rf), roc_auc_score(y_test, s_hgb)
print(f"  AUC A = {auc_A:.4f}, B = {auc_B:.4f}; eşli bootstrap AUC farkı %95 GA = [{gc[0]:.4f}, {gc[1]:.4f}]")
print(f"  korelasyon(doğru_A, doğru_B) = {np.corrcoef(dA, dB)[0, 1]:.4f}")

fig, ax = plt.subplots(figsize=(7.2, 3.8))
kutular = np.linspace(min(fark_eli.min(), fark_bag.min()), max(fark_eli.max(), fark_bag.max()), 50)
ax.hist(fark_bag, bins=kutular, color="#c2571a", alpha=0.55, label="eşsiz (yanlış): ayrı örneklemler")
ax.hist(fark_eli, bins=kutular, color="#1f5fbf", alpha=0.65, label="eşli: aynı indisler")
ax.axvline(0, color="0.2", lw=0.9)
for g, r in ((ga, "#1f5fbf"), (gb, "#c2571a")):
    for v in g:
        ax.axvline(v, color=r, lw=1.0, ls="--")
ax.set_xlabel("doğruluk farkı (A - B)"); ax.set_ylabel("bootstrap sayısı")
ax.set_title("Eşli bootstrap aralığı daha dar (kesikli: %95 sınırları)")
ax.legend(fontsize=8); ax.grid(alpha=0.3)
ax.xaxis.set_major_formatter(VIRGUL)
fig.tight_layout()
fig.savefig(CIKTI / "0010_eslibootstrap.png", dpi=130)
plt.close(fig)

print("\nPNG: 0010_roc_pr_dengesizlik.png 0010_uygun_skor.png 0010_eslibootstrap.png")
print(f"süre: {time.perf_counter() - BASLA:.1f} sn")
