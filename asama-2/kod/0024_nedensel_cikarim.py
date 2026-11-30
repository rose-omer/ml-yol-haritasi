"""Ders 0024 — Nedensel çıkarıma giriş (nedensel_cikarim).

Bölümler:
  1. Simpson paradoksu: NEAL Tablo 1.1 (COVID-27); ham oranlar, katman oranları,
     standardizasyon ve IPW ile ayarlanmış ölüm oranları (ikisi tam eşit çıkar)
  2. Elle örnek: dört kişilik potansiyel sonuç tablosu; ITE, ATE, ATT, naif fark ve
     naif fark = ATT + seçim yanlılığı ayrışımı
  3. Bilinen ATE'li yapay veri (ATE = 2): gözlem E[Y | T = t] ile müdahale E[Y | do(T = t)];
     müdahale, T denklemini silip herkese t vererek benzetilir
  4. Randomize deney: 2000 tekrarda ortalamalar farkının ortalaması ATE'ye eşit (yansızlık);
     gözlemsel veride aynı tahmin yanlı
  5. Tek veri kümesinde tahminler: naif fark, etkileşimsiz OLS katsayısı, regresyon ayarlaması
     (g-formülü), IPW (Horvitz-Thompson ve Hajek); bootstrap güven aralıkları (B = 500);
     ayrıca 200 yeni veri kümesinde yanlılık ve standart sapma
  6. ML modelleriyle: gradyan artırmalı ağaç sonuç modelleri (S- ve T-öğrenici) ve eğilim modeli;
     aynı veride ve 5 katlı çapraz uydurmalı; aşırı öğrenen ve düzenlileştirilmiş eğilim; bootstrap (B = 100)
  7. Çarpışan üzerinde koşullama: Y'yi T ve Z ile regresyon; kuramsal katsayı 0.5
  8. Öngörü modelinin öznitelik önemi nedensel değildir: permütasyon önemi ile gerçek etki
Yalnız CPU, tohum sabit. Grafikler PNG (kod/cikti/0024_*.png).
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")   # küçük veride çok iş parçacığı HGB'yi 25 kat yavaşlatıyor
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, LogisticRegression

sys.stdout.reconfigure(encoding="utf-8")       # Windows konsolunda Türkçe harfler
CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
np.set_printoptions(precision=6, suppress=True)
BASLA = time.perf_counter()
ATE_GERCEK = 2.0


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


# ================================================================= 1. Simpson paradoksu (NEAL Tablo 1.1)
print("=== 1. Simpson paradoksu: NEAL Tablo 1.1 ===")
# sayim[tedavi][d] = (ölen, toplam); durum d: 0 = hafif, 1 = ağır
sayim = {"A": [(210, 1400), (30, 100)], "B": [(5, 50), (100, 500)]}
n_toplam = sum(n for t in sayim for (_, n) in sayim[t])                       # 2050
p_durum = [sum(sayim[t][d][1] for t in sayim) / n_toplam for d in (0, 1)]    # P(D = d)
print(f"n = {n_toplam}; P(hafif) = {p_durum[0]:.6f}, P(ağır) = {p_durum[1]:.6f}")
ayarli = {}
for t in ("A", "B"):
    olen = sum(o for (o, _) in sayim[t]); n_t = sum(n for (_, n) in sayim[t])
    katman = [o / n for (o, n) in sayim[t]]                                   # P(Y = 1 | T = t, D = d)
    std = sum(katman[d] * p_durum[d] for d in (0, 1))                         # standardizasyon
    # IPW: (1/n) sum_{T_i = t} Y_i / P(T = t | D_i); tablo düzeyinde: sum_d ölen_td / P(t | d) / n
    e_t = [sayim[t][d][1] / sum(sayim[u][d][1] for u in sayim) for d in (0, 1)]
    ipw = sum(sayim[t][d][0] / e_t[d] for d in (0, 1)) / n_toplam
    ayarli[t] = (std, ipw)
    print(f"{t}: ham = {olen}/{n_t} = {olen / n_t:.6f}; hafif = {katman[0]:.6f}, ağır = {katman[1]:.6f}; "
          f"P({t} | hafif) = {e_t[0]:.6f}, P({t} | ağır) = {e_t[1]:.6f}")
    print(f"   standardizasyon = {std:.6f}; IPW = {ipw:.6f}; fark = {abs(std - ipw):.1e}")
    assert abs(std - ipw) < 1e-12
print(f"ham fark B - A = {105 / 550 - 240 / 1500:+.6f}; ayarlı fark B - A = {ayarli['B'][0] - ayarli['A'][0]:+.6f}")

# ================================================================= 2. Elle örnek: potansiyel sonuç tablosu
print("\n=== 2. Elle örnek: dört kişi, iki potansiyel sonuç ===")
Y0 = np.array([0.0, 1.0, 3.0, 4.0]); Y1 = np.array([1.0, 2.0, 4.0, 4.0]); T4 = np.array([0, 0, 1, 1])
Y4 = np.where(T4 == 1, Y1, Y0)                                                # tutarlılık: Y = Y(T)
ite = Y1 - Y0
ate = ite.mean(); att = ite[T4 == 1].mean()
naif = Y4[T4 == 1].mean() - Y4[T4 == 0].mean()
secim = Y0[T4 == 1].mean() - Y0[T4 == 0].mean()                               # E[Y(0)|T=1] - E[Y(0)|T=0]
print(f"ITE = {ite}; ATE = {ate:.6f}; ATT = {att:.6f}")
print(f"gözlenen Y = {Y4}; naif fark = {naif:.6f}; seçim yanlılığı = {secim:.6f}; ATT + seçim = {att + secim:.6f}")
assert abs(naif - (att + secim)) < 1e-12

# ================================================================= 3. Bilinen ATE'li yapay veri
print("\n=== 3. Yapay veri (ATE = 2): gözlem ile müdahale ===")
B_E = np.array([-0.3, 1.0, -0.6, 0.5])        # eğilim logiti: sabit, W1, W2, W3


def veri_uret(n, rng, randomize=False, kaydir=None):
    """W1, W2 ~ N(0,1), W3 ~ Bern(0.5); T ~ Bern(e(W)); Y(t) = 1 + t(2 + W1) + 1.5 W1 + W2 + 0.5 W3 + eps."""
    W = np.column_stack([rng.normal(size=n), rng.normal(size=n), rng.binomial(1, 0.5, size=n)])
    if kaydir is not None:                       # müdahale: do(W_j := W_j + 1), T ondan sonra üretilir
        W = W + kaydir
    e = np.full(n, 0.5) if randomize else sigmoid(B_E[0] + W @ B_E[1:])
    T = rng.binomial(1, e)
    eps = rng.normal(size=n)
    y0 = 1 + 1.5 * W[:, 0] + W[:, 1] + 0.5 * W[:, 2] + eps
    y1 = y0 + 2 + W[:, 0]                                                     # birey etkisi 2 + W1
    Y = np.where(T == 1, y1, y0)                                              # tutarlılık
    return W, T, Y, e, y0, y1


rng = np.random.default_rng(0)
W, T, Y, e, y0, y1 = veri_uret(2_000_000, rng)
gozlem = Y[T == 1].mean() - Y[T == 0].mean()
print(f"P(T = 1) = {T.mean():.6f}; e(W) aralığı [{e.min():.4f}, {e.max():.4f}]")
print(f"E[Y | T = 1] = {Y[T == 1].mean():.6f}, E[Y | T = 0] = {Y[T == 0].mean():.6f}, fark = {gozlem:.6f}")
print(f"E[Y | do(T = 1)] = {y1.mean():.6f}, E[Y | do(T = 0)] = {y0.mean():.6f}, fark = {y1.mean() - y0.mean():.6f}")
print(f"ATT = E[Y(1) - Y(0) | T = 1] = {(y1 - y0)[T == 1].mean():.6f}; "
      f"seçim yanlılığı = {y0[T == 1].mean() - y0[T == 0].mean():.6f}")
print(f"E[W1 | T = 1] = {W[T == 1, 0].mean():.6f}, E[W1 | T = 0] = {W[T == 0, 0].mean():.6f}")
assert abs((y1.mean() - y0.mean()) - ATE_GERCEK) < 0.005
del W, T, Y, e, y0, y1

# ================================================================= 4. Randomize deney: yansızlık
print("\n=== 4. Randomize deney ile gözlemsel veri: 2000 tekrar, N = 4000 ===")
rng = np.random.default_rng(1)
R, N = 2000, 4000
fark_rct, fark_goz = np.empty(R), np.empty(R)
for r in range(R):
    _, T_, Y_, _, _, _ = veri_uret(N, rng, randomize=True)
    fark_rct[r] = Y_[T_ == 1].mean() - Y_[T_ == 0].mean()
    _, T_, Y_, _, _, _ = veri_uret(N, rng)
    fark_goz[r] = Y_[T_ == 1].mean() - Y_[T_ == 0].mean()
for ad, f in (("randomize", fark_rct), ("gözlemsel", fark_goz)):
    se = f.std(ddof=1) / np.sqrt(R)
    print(f"{ad:10s}: ortalama = {f.mean():.6f} ± {se:.6f} (std. hata); yanlılık = {f.mean() - ATE_GERCEK:+.6f}")
assert abs(fark_rct.mean() - ATE_GERCEK) < 3 * fark_rct.std(ddof=1) / np.sqrt(R)


# ================================================================= 5. Tahmin ediciler ve bootstrap
def lojistik_irls(X, t, adim=25):
    """Ders 0003'teki IRLS (Newton): beta <- beta + (X^T S X)^{-1} X^T (t - p); X ilk sütunu 1."""
    beta = np.zeros(X.shape[1])
    for _ in range(adim):
        p = sigmoid(X @ beta)
        S = p * (1 - p)
        adim_v = np.linalg.solve(X.T @ (X * S[:, None]), X.T @ (t - p))
        beta += adim_v
        if np.abs(adim_v).max() < 1e-10:
            break
    return beta


def ekk(X, y):
    """En küçük kareler (Ders 0001): beta = argmin ||y - X beta||^2."""
    return np.linalg.lstsq(X, y, rcond=None)[0]


def tahminler(W, T, Y):
    """Beş tahmin: naif, OLS T katsayısı, g-formülü (etkileşimli doğrusal), IPW-HT, IPW-Hajek."""
    n = len(Y); bir = np.ones((n, 1))
    naif = Y[T == 1].mean() - Y[T == 0].mean()
    ols_t = ekk(np.hstack([bir, T[:, None], W]), Y)[1]                        # Y ~ 1 + T + W
    b = ekk(np.hstack([bir, T[:, None], W, T[:, None] * W]), Y)               # Y ~ 1 + T + W + T*W
    X1 = np.hstack([bir, np.ones((n, 1)), W, W])                              # herkese T = 1
    X0 = np.hstack([bir, np.zeros((n, 1)), W, 0 * W])                         # herkese T = 0
    g_form = (X1 @ b - X0 @ b).mean()                                         # (1/n) sum mu(1,w_i) - mu(0,w_i)
    e_hat = sigmoid(np.hstack([bir, W]) @ lojistik_irls(np.hstack([bir, W]), T))
    ipw_ht = np.mean(T * Y / e_hat - (1 - T) * Y / (1 - e_hat))              # NEAL (7.20)
    w1, w0 = T / e_hat, (1 - T) / (1 - e_hat)
    ipw_hajek = (w1 * Y).sum() / w1.sum() - (w0 * Y).sum() / w0.sum()        # ağırlıkları 1'e normalize
    return np.array([naif, ols_t, g_form, ipw_ht, ipw_hajek]), e_hat


ADLAR = ["naif fark", "OLS T katsayısı", "g-formülü (doğrusal)", "IPW (Horvitz-Thompson)", "IPW (Hajek)"]
print("\n=== 5. Tek veri kümesi (N = 4000, tohum 2): tahminler ve bootstrap (B = 500) ===")
rng = np.random.default_rng(2)
W, T, Y, e_dogru, y0, y1 = veri_uret(4000, rng)
print(f"N = {len(Y)}, işlem gören = {T.sum()}; örnek ATE (iki potansiyel sonuçla, tanrı gözü) = {(y1 - y0).mean():.6f}")
nokta, e_hat = tahminler(W, T, Y)
# sklearn ile denetim: IRLS katsayıları ile düzenlileştirmesiz LogisticRegression
bir = np.ones((len(T), 1))
b_irls = lojistik_irls(np.hstack([bir, W]), T)
sk = LogisticRegression(C=np.inf, max_iter=1000, tol=1e-10).fit(W, T)
b_sk = np.r_[sk.intercept_, sk.coef_.ravel()]
print(f"eğilim modeli katsayıları (IRLS) = {b_irls}; gerçek = {B_E}")
print(f"IRLS ile sklearn LogisticRegression en büyük katsayı farkı = {np.abs(b_irls - b_sk).max():.1e}")
assert np.abs(b_irls - b_sk).max() < 1e-4
print(f"ê(W) aralığı [{e_hat.min():.4f}, {e_hat.max():.4f}]; en büyük IPW ağırlığı = "
      f"{np.max(np.where(T == 1, 1 / e_hat, 1 / (1 - e_hat))):.2f}")
B_BOOT = 500
boot = np.empty((B_BOOT, len(ADLAR)))
for b in range(B_BOOT):
    i = rng.integers(0, len(Y), len(Y))                                       # yerine koyarak örnekle
    boot[b], _ = tahminler(W[i], T[i], Y[i])
se_b = boot.std(axis=0, ddof=1)
alt_p, ust_p = np.percentile(boot, [2.5, 97.5], axis=0)
print(f"{'tahmin edici':24s} {'nokta':>9s} {'std.hata':>9s} {'Wald %95 GA':>22s} {'yüzdelik %95 GA':>22s} {'2 içinde?':>9s}")
for k, ad in enumerate(ADLAR):
    a, u = nokta[k] - 1.96 * se_b[k], nokta[k] + 1.96 * se_b[k]
    print(f"{ad:24s} {nokta[k]:9.4f} {se_b[k]:9.4f}   [{a:8.4f}, {u:8.4f}]   [{alt_p[k]:8.4f}, {ust_p[k]:8.4f}] "
          f"{'evet' if a <= ATE_GERCEK <= u else 'HAYIR':>9s}")
assert not (nokta[0] - 1.96 * se_b[0] <= ATE_GERCEK <= nokta[0] + 1.96 * se_b[0])   # naif fark yanlı
for k in (2, 3, 4):
    assert nokta[k] - 1.96 * se_b[k] <= ATE_GERCEK <= nokta[k] + 1.96 * se_b[k]

print("\n200 yeni veri kümesinde (N = 4000) yanlılık ve standart sapma:")
rng_t = np.random.default_rng(3)
tekrar = np.array([tahminler(*veri_uret(4000, rng_t)[:3])[0] for _ in range(200)])
for k, ad in enumerate(ADLAR):
    print(f"{ad:24s} ortalama = {tekrar[:, k].mean():.4f}, yanlılık = {tekrar[:, k].mean() - ATE_GERCEK:+.4f}, "
          f"std = {tekrar[:, k].std(ddof=1):.4f}")
for k in (2, 3, 4):
    assert abs(tekrar[:, k].mean() - ATE_GERCEK) < 3 * tekrar[:, k].std(ddof=1) / np.sqrt(200)

# ----- Şekil: eğilim skoru örtüşmesi ve IPW ağırlıkları
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
kutular = np.linspace(0, 1, 41)
ax[0].hist(e_hat[T == 0], bins=kutular, alpha=0.6, label="T = 0 (kontrol)", color="tab:blue")
ax[0].hist(e_hat[T == 1], bins=kutular, alpha=0.6, label="T = 1 (işlem)", color="tab:orange")
ax[0].set_xlabel("tahmini eğilim skoru ê(W)"); ax[0].set_ylabel("kişi sayısı"); ax[0].legend()
ax[0].set_title("Örtüşme (pozitiflik)")
agirlik = np.where(T == 1, 1 / e_hat, 1 / (1 - e_hat))
ax[1].hist(np.log10(agirlik), bins=40, color="tab:green")
ax[1].set_xlabel("log10(IPW ağırlığı)"); ax[1].set_ylabel("kişi sayısı")
ax[1].set_title(f"Ağırlıklar: en büyük {agirlik.max():.1f}")
fig.tight_layout(); fig.savefig(CIKTI / "0024_egilim_ortusme.png", dpi=130); plt.close(fig)


# ================================================================= 6. ML modelleriyle tahmin
def ml_tahminler(W, T, Y, tohum=0, kat=5):
    """HGB ile S-öğrenici, T-öğrenici (NEAL §7.2-7.3) ve IPW-Hajek; aynı veride ve çapraz uydurmalı."""
    ayar = dict(max_iter=150, learning_rate=0.1, max_leaf_nodes=15, random_state=tohum)      # varsayılana yakın
    ayar_duz = dict(max_iter=100, learning_rate=0.05, max_leaf_nodes=7, min_samples_leaf=50,
                    random_state=tohum)                                                       # düzenlileştirilmiş
    n = len(Y)
    s = HistGradientBoostingRegressor(**ayar).fit(np.column_stack([T, W]), Y)
    s_ate = (s.predict(np.column_stack([np.ones(n), W])) - s.predict(np.column_stack([np.zeros(n), W]))).mean()

    def t_ogrenici(egit, tahmin):          # egit kümesinde iki model, tahmin kümesinde mu1 - mu0
        m1 = HistGradientBoostingRegressor(**ayar).fit(W[egit][T[egit] == 1], Y[egit][T[egit] == 1])
        m0 = HistGradientBoostingRegressor(**ayar).fit(W[egit][T[egit] == 0], Y[egit][T[egit] == 0])
        return m1.predict(W[tahmin]) - m0.predict(W[tahmin])

    def egilim(egit, tahmin, a):
        c = HistGradientBoostingClassifier(**a).fit(W[egit], T[egit])
        return np.clip(c.predict_proba(W[tahmin])[:, 1], 0.01, 0.99)          # kırpma (NEAL §7.6)

    def hajek(e_):
        w1, w0 = T / e_, (1 - T) / (1 - e_)
        return (w1 * Y).sum() / w1.sum() - (w0 * Y).sum() / w0.sum()

    hep = np.arange(n)
    e_ic = egilim(hep, hep, ayar)                                             # aynı veride uydur ve tahmin et
    # çapraz uydurma: her katın tahmini, o katı görmeyen modelden gelir
    katlar = np.random.default_rng(tohum).permutation(n) % kat
    tau_cf, e_cf, e_cf_duz = np.empty(n), np.empty(n), np.empty(n)
    for k in range(kat):
        egit, tahmin = hep[katlar != k], hep[katlar == k]
        tau_cf[tahmin] = t_ogrenici(egit, tahmin)
        e_cf[tahmin] = egilim(egit, tahmin, ayar)
        e_cf_duz[tahmin] = egilim(egit, tahmin, ayar_duz)
    sonuc = np.array([s_ate, t_ogrenici(hep, hep).mean(), tau_cf.mean(),
                      hajek(e_ic), hajek(e_cf), hajek(e_cf_duz)])
    return sonuc, (e_ic, e_cf, e_cf_duz)


ML_ADLAR = ["S-öğrenici", "T-öğrenici", "T-öğrenici, çapraz",
            "IPW, eğilim aynı veride", "IPW, eğilim çapraz", "IPW, düzenli eğilim çapraz"]
print("\n=== 6. ML modelleri (HGB): aynı veri, bootstrap (B = 100) ===")
ml_nokta, e_ler = ml_tahminler(W, T, Y)


def ll(t, p):
    return -np.mean(t * np.log(p) + (1 - t) * np.log(1 - p))


print(f"eğilim log-kaybı: gerçek e(W) = {ll(T, e_dogru):.4f}; lojistik ê = {ll(T, e_hat):.4f}")
for ad, e_ in zip(("HGB aynı veride", "HGB çapraz", "HGB düzenli çapraz"), e_ler):
    print(f"eğilim log-kaybı: {ad:18s} = {ll(T, e_):.4f}; 0.01 ya da 0.99'a kırpılan oran = "
          f"{np.mean((e_ <= 0.01) | (e_ >= 0.99)):.4f}")
B_ML = 100
ml_boot = np.array([ml_tahminler(W[i], T[i], Y[i])[0] for i in
                    (rng.integers(0, len(Y), len(Y)) for _ in range(B_ML))])
ml_se = ml_boot.std(axis=0, ddof=1)
print(f"{'tahmin edici':27s} {'nokta':>7s} {'std.hata':>9s} {'Wald %95 GA':>22s} {'2 içinde?':>9s}")
for k, ad in enumerate(ML_ADLAR):
    a, u = ml_nokta[k] - 1.96 * ml_se[k], ml_nokta[k] + 1.96 * ml_se[k]
    print(f"{ad:27s} {ml_nokta[k]:7.4f} {ml_se[k]:9.4f}   [{a:8.4f}, {u:8.4f}] {'evet' if a <= ATE_GERCEK <= u else 'HAYIR':>9s}")

# ----- Şekil: bütün tahminler ve güven aralıkları
fig, ax = plt.subplots(figsize=(8, 4.2))
hepsi = ADLAR + ML_ADLAR
orta = np.r_[nokta, ml_nokta]; yarim = 1.96 * np.r_[se_b, ml_se]
yer = np.arange(len(hepsi))[::-1]
renk = ["tab:red"] + ["tab:gray"] + ["tab:blue"] * 3 + ["tab:green"] * 3 + ["tab:purple"] * 3
for k in range(len(hepsi)):
    ax.errorbar(orta[k], yer[k], xerr=yarim[k], fmt="o", color=renk[k], capsize=4)
ax.axvline(ATE_GERCEK, color="k", ls="--", lw=1, label="gerçek ATE = 2")
ax.set_yticks(yer); ax.set_yticklabels(hepsi); ax.set_xlabel("ATE tahmini ve Wald %95 güven aralığı (bootstrap std. hata)")
ax.legend(loc="lower right"); fig.tight_layout(); fig.savefig(CIKTI / "0024_tahminler.png", dpi=130); plt.close(fig)

# ================================================================= 7. Çarpışan üzerinde koşullama
print("\n=== 7. Çarpışan: T -> Y, T -> Z <- Y; N = 200000 ===")
rng = np.random.default_rng(4)
n = 200_000
Tc = rng.binomial(1, 0.5, n).astype(float)
Yc = 2 * Tc + rng.normal(size=n)                                             # gerçek etki 2
Zc = Tc + Yc + rng.normal(size=n)                                            # çarpışan: Z = T + Y + eta
b1 = LinearRegression().fit(Tc[:, None], Yc).coef_
b2 = LinearRegression().fit(np.column_stack([Tc, Zc]), Yc).coef_
print(f"Y ~ T      : T katsayısı = {b1[0]:.6f} (kuramsal 2)")
print(f"Y ~ T + Z  : T katsayısı = {b2[0]:.6f}, Z katsayısı = {b2[1]:.6f} (kuramsal 0.5 ve 0.5)")
secili = Zc > 2
print(f"yalnız Z > 2 alt kümesi ({secili.mean():.1%}): ortalamalar farkı = "
      f"{Yc[secili & (Tc == 1)].mean() - Yc[secili & (Tc == 0)].mean():.6f}")
assert abs(b2[0] - 0.5) < 0.02 and abs(b2[1] - 0.5) < 0.02

# ================================================================= 8. Öznitelik önemi nedensel değildir
print("\n=== 8. Öngörü modelinin öznitelik önemi ile gerçek nedensel etki ===")
rng = np.random.default_rng(5)
W, T, Y, _, _, _ = veri_uret(6000, rng)
M = W[:, 0] + 0.3 * rng.normal(size=len(Y))      # W1'in vekili; Y'ye etkisi yok
S = Y + 0.5 * rng.normal(size=len(Y))            # Y'nin çocuğu (sonuçtan sonra ölçülür)
X = np.column_stack([T, M, W[:, 1], W[:, 2], S])
OZ = ["T", "M (W1 vekili)", "W2", "W3", "S (Y'nin çocuğu)"]
# do(özn. += 1) ile E[Y]'nin gerçek toplam değişimi; W2 ve W3 T'yi de değiştirir (W -> T -> Y)
ortak = lambda kay: veri_uret(1_000_000, np.random.default_rng(9), kaydir=kay)[2].mean()   # ortak rastgele sayı
taban = ortak(None)
NEDENSEL = [ATE_GERCEK, 0.0, ortak(np.array([0, 1, 0])) - taban, ortak(np.array([0, 0, 1])) - taban, 0.0]
model = HistGradientBoostingRegressor(max_iter=200, random_state=0).fit(X[:4000], Y[:4000])
print(f"test R^2 = {model.score(X[4000:], Y[4000:]):.4f}")
pi = permutation_importance(model, X[4000:], Y[4000:], n_repeats=10, random_state=0)
model_degisim = []
for j, ad in enumerate(OZ):
    X1 = X[4000:].copy()
    if j == 0:
        a = X1.copy(); a[:, 0] = 1; b0 = X1.copy(); b0[:, 0] = 0
        d = (model.predict(a) - model.predict(b0)).mean()                     # T: 0 -> 1
    else:
        X1[:, j] += 1
        d = (model.predict(X1) - model.predict(X[4000:])).mean()             # özn. += 1
    model_degisim.append(d)
    print(f"{ad:18s} permütasyon önemi = {pi.importances_mean[j]:8.4f}; modelin öngörü değişimi = {d:+.4f}; "
          f"gerçek nedensel etki = {NEDENSEL[j]:+.4f}")

fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
ax[0].barh(OZ[::-1], pi.importances_mean[::-1], color="tab:gray")
ax[0].set_xlabel("permütasyon önemi (R² düşüşü)"); ax[0].set_title("Öngörü modeline göre")
x = np.arange(len(OZ))
ax[1].barh(x + 0.2, model_degisim[::-1], height=0.4, color="tab:gray", label="model öngörüsü değişimi")
ax[1].barh(x - 0.2, NEDENSEL[::-1], height=0.4, color="tab:blue", label="gerçek etki (do)")
ax[1].set_yticks(x); ax[1].set_yticklabels(OZ[::-1]); ax[1].axvline(0, color="k", lw=0.8)
ax[1].set_xlabel("öznitelik +1 (T: 0 → 1) iken E[Y] değişimi"); ax[1].legend(fontsize=8)
ax[1].set_title("Müdahaleye göre")
fig.tight_layout(); fig.savefig(CIKTI / "0024_onem_nedensel_degil.png", dpi=130); plt.close(fig)

print(f"\nToplam süre: {time.perf_counter() - BASLA:.1f} s")
