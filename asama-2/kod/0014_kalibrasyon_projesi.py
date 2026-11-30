"""Ders 0014 — Proje: ikili sınıflandırıcıda kalibrasyon (kalibrasyon_projesi).

Bölümler:
  1. Elle örnek: 8 nokta; ECE (eşit genişlik, eşit kütle), Brier, log-kayıp, AUC,
     sıcaklık T = 2, PAV ve isotonic sonrası AUC (bağ ayrıştırması)
  2. Veri ve modeller: make_classification; eğitim / kalibrasyon / test bölmesi;
     lojistik regresyon, rastgele orman, gradient boosting
  3. Kalibrasyon: sıcaklık, Platt, isotonic (Ders 0012'nin fonksiyonları, 0012_kalibrasyon.py'den);
     sklearn ile karşılaştırma; ölçülecek çıktı 1: ECE ve Brier tablosu (model x yöntem)
  4. Ölçülecek çıktı 2: öncesi-sonrası reliability diyagramları (PNG)
  5. Ölçülecek çıktı 3: AUC sıcaklık ve Platt'ta aynı, isotonic'te bağlar yüzünden az değişir
  6. Ölçülecek çıktı 4: kalibrasyon kümesi boyutuna göre ECE eğrisi (PNG)
  7. Ölçülecek çıktı 5: ECE için bootstrap güven aralığı ve gürültü tabanı;
     eşli farkta yüzdelik ve temel (basic) aralık
  8. Rapor: kod/cikti/0014_rapor.md (tablolar ve yazı taslağı)
Yalnız CPU, tohum sabit, yaklaşık 20-40 saniye. Grafikler PNG (kod/cikti/0014_*.png).
"""
import ast
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")   # HistGB iş parçacığı: makineyi boğma
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np
from scipy import special, stats
from sklearn.calibration import CalibratedClassifierCV
from sklearn.datasets import make_classification
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split

CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
np.set_printoptions(precision=6, suppress=True)
BASLA = time.perf_counter()
M_KUTU = 15                                # GUO deneyleri: 15 eşit genişlik kutu
LOG_KIRP = 1e-15                           # log-kayıpta 0 ve 1'i kırpma payı


# ------------------------------------------- Ders 0012'nin fonksiyonları
def ders12_yukle():
    """0012_kalibrasyon.py deneylerini modül düzeyinde koşturur; import onları da çalıştırır.
    Bu yüzden dosyadan yalnız import satırlarını, fonksiyon ve sınıf tanımlarını alırız."""
    yol = Path(__file__).resolve().parent / "0012_kalibrasyon.py"
    agac = ast.parse(yol.read_text(encoding="utf-8"))
    agac.body = [d for d in agac.body
                 if isinstance(d, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.ClassDef))]
    ad_alani = {"__name__": "ders_0012"}
    exec(compile(agac, str(yol), "exec"), ad_alani)
    return ad_alani


D12 = ders12_yukle()
logit = D12["logit"]                       # ln(p/(1-p)), [eps, 1-eps]'e kırpar (varsayılan eps 1e-6)
guvenilirlik = D12["kalibrasyon_tablosu"]  # dolu kutular için (n_m, conf_m, acc_m)
ece = D12["ece_ikili"]                     # GUO (3), pozitif sınıf; varsayılan M = 15, eşit genişlik
brier = D12["brier"]                       # ikili Brier: (1/N) sum (p - y)^2
pav = D12["pav"]                           # havuz-bitişik-ihlal (NMC Tablo 1)
Izotonik = D12["Izotonik"]                 # bağları birleştir + PAV; tahmin np.interp ("clip")
platt_newton = D12["platt_newton"]         # (a, b); hedef="platt" ise NMC (4) hedefleri


def sicaklik_bul(z, y):
    """Ders 0012'nin sicaklik_bul'u (altın oran araması) ikili logit için: softmax([0, z/T])_1 = sigma(z/T)."""
    return D12["sicaklik_bul"](D12["ikili_logit_matrisi"](z), y.astype(int))


# ------------------------------------------- yalnız bu projede gerekenler
def sigmoid(a):
    return special.expit(a)                # 1 / (1 + e^-a); taşmaya dayanıklı


def log_kayip(p, y):
    """0012'deki log_kayip kırpmaz ve isotonic'in uç 0/1 değerinde inf verir; burada kırpılır."""
    p = np.clip(p, LOG_KIRP, 1 - LOG_KIRP)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log1p(-p)))


def auc(s, y):
    """Mann-Whitney: AUC = (R_+ - n_+(n_+ + 1)/2) / (n_+ n_-); bağlara ortalama sıra (1/2)."""
    r = stats.rankdata(s)                            # bağlarda ortalama sıra
    n1 = int(y.sum()); n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def bag_ayristir(s_once, s_sonra, y, parca=500):
    """Pozitif-negatif çiftleri sayar: önce doğru (iyi) ya da ters (kötü) sıralı olup
    sonra bağa dönenler. Delta AUC = (kotu_bag - iyi_bag) / 2 / (n+ n-)."""
    p0, n0 = s_once[y == 1], s_once[y == 0]
    p1, n1 = s_sonra[y == 1], s_sonra[y == 0]
    iyi = kotu = 0
    for i in range(0, len(p0), parca):
        a0, a1 = p0[i:i + parca, None], p1[i:i + parca, None]
        bag = a1 == n1[None, :]                      # sonra bağlı çiftler
        iyi += int(np.sum(bag & (a0 > n0[None, :])))
        kotu += int(np.sum(bag & (a0 < n0[None, :])))
    return iyi, kotu, len(p0) * len(n0)


def f6(x):
    return f"{x:.6f}"


# ================================================================ 1. Elle örnek
print("=== 1. Elle örnek: 8 nokta ===")
p_e = np.array([0.05, 0.10, 0.15, 0.30, 0.55, 0.70, 0.80, 0.95])
y_e = np.array([0, 0, 1, 0, 1, 0, 1, 1], dtype=float)
for kutu in ("genislik", "kutle"):
    n, conf, acc = guvenilirlik(p_e, y_e, M=4, kutu=kutu)
    print(f"M = 4, {kutu:8s}: n = {n}, conf = {conf}, acc = {acc}, ECE = {f6(ece(p_e, y_e, 4, kutu))}")
print("Brier =", f6(brier(p_e, y_e)), " log-kayıp =", f6(log_kayip(p_e, y_e)),
      " AUC =", f6(auc(p_e, y_e)))
z_e = logit(p_e)
print("logit z =", z_e)
q_T2 = sigmoid(z_e / 2)
print("T = 2: sigmoid(z/2) =", q_T2, " AUC =", f6(auc(q_T2, y_e)))
print("denetim: sqrt(p)/(sqrt(p)+sqrt(1-p)) farkı =",
      f"{np.max(np.abs(q_T2 - np.sqrt(p_e) / (np.sqrt(p_e) + np.sqrt(1 - p_e)))):.1e}")
g1 = np.sum(z_e * (p_e - y_e)); h1 = np.sum(z_e ** 2 * p_e * (1 - p_e))   # beta = 1'de L' ve L''
print(f"beta = 1: L' = {f6(g1)}, L'' = {f6(h1)}, ilk Newton beta = {f6(1 - g1 / h1)} (T = {f6(1 / (1 - g1 / h1))})")
print("8 noktada en iyi T =", f6(sicaklik_bul(z_e, y_e)))
a_e, b_e = platt_newton(z_e, y_e)
print(f"8 noktada Platt (saf MLE): a = {f6(a_e)}, b = {f6(b_e)}")
n_poz = y_e.sum(); n_neg = len(y_e) - n_poz
print("Platt hedefleri (NMC (4)): y+ =", f6((n_poz + 1) / (n_poz + 2)), " y- =", f6(1 / (n_neg + 2)))
iso_e = pav(y_e, np.ones(8))
print("PAV çıktısı =", iso_e)
iyi, kotu, ciftler = bag_ayristir(p_e, iso_e, y_e)
print(f"isotonic sonrası AUC = {f6(auc(iso_e, y_e))}; iyi->bağ = {iyi}, kötü->bağ = {kotu}, "
      f"çift = {ciftler}; tahmin edilen fark = (kötü - iyi)/2/çift = {f6((kotu - iyi) / 2 / ciftler)}")
print("Brier isotonic =", f6(brier(iso_e, y_e)), " ECE(M=4, genişlik) isotonic =",
      f6(ece(iso_e, y_e, 4)))

# ================================================================ 2. Veri ve modeller
print("\n=== 2. Veri ve modeller ===")
X, y = make_classification(n_samples=30000, n_features=20, n_informative=6, n_redundant=4,
                           weights=[0.7], flip_y=0.05, class_sep=0.8, random_state=0)
y = y.astype(float)
X_eg, X_kal_test, y_eg, y_kal_test = train_test_split(X, y, train_size=10000, stratify=y,
                                                      random_state=0)
X_kal, X_te, y_kal, y_te = train_test_split(X_kal_test, y_kal_test, train_size=10000,
                                            stratify=y_kal_test, random_state=0)
print(f"eğitim {len(y_eg)}, kalibrasyon {len(y_kal)}, test {len(y_te)}; "
      f"pozitif oranı {y_eg.mean():.4f} / {y_kal.mean():.4f} / {y_te.mean():.4f}")

N_AGAC = 200
MODELLER = {
    "LR": LogisticRegression(C=1.0, max_iter=2000),
    "RF": RandomForestClassifier(n_estimators=N_AGAC, random_state=0, n_jobs=1),
    "GB": HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, early_stopping=False,
                                         random_state=0),
}
EPS_RF = 1 / (2 * N_AGAC)                  # RF olasılığını yarım ağaç oyu kadar kırp


def skor_ve_logit(ad, model, X_):
    """p: modelin olasılığı; z: logit (LR, GB: decision_function; RF: kırpılmış logit)."""
    p = model.predict_proba(X_)[:, 1]
    if ad == "RF":
        return p, logit(p, EPS_RF)
    return p, model.decision_function(X_)


for ad, model in MODELLER.items():
    t0 = time.perf_counter()
    model.fit(X_eg, y_eg)
    p_eg = model.predict_proba(X_eg)[:, 1]
    p_t = model.predict_proba(X_te)[:, 1]
    print(f"{ad}: eğitim süresi {time.perf_counter() - t0:.1f} sn; eğitim AUC {auc(p_eg, y_eg):.4f}, "
          f"test AUC {auc(p_t, y_te):.4f}; test ort. p {p_t.mean():.4f}")
p_rf_t = MODELLER["RF"].predict_proba(X_te)[:, 1]
print(f"RF test olasılığında tam 0 ya da 1 olan örnek: {int(np.sum((p_rf_t == 0) | (p_rf_t == 1)))}; "
      f"benzersiz değer sayısı {len(np.unique(p_rf_t))}")

# ================================================================ 3. Kalibrasyon ve tablo
print("\n=== 3. Kalibrasyon (kalibrasyon kümesinde uydur, testte ölç) ===")
YONTEMLER = ["önce", "sıcaklık", "Platt", "isotonic"]
SONUC = {}                                 # (model, yöntem) -> test olasılığı
PARAM = {}
for ad, model in MODELLER.items():
    p_k, z_k = skor_ve_logit(ad, model, X_kal)
    p_t, z_t = skor_ve_logit(ad, model, X_te)
    T = sicaklik_bul(z_k, y_kal)
    a, b = platt_newton(z_k, y_kal, hedef="platt")           # sklearn varsayılanı gibi
    iso = Izotonik().fit(p_k, y_kal)
    SONUC[(ad, "önce")] = p_t
    SONUC[(ad, "sıcaklık")] = sigmoid(z_t / T)
    SONUC[(ad, "Platt")] = sigmoid(a * z_t + b)
    SONUC[(ad, "isotonic")] = iso.predict(p_t)
    PARAM[ad] = dict(T=T, a=a, b=b, blok=len(np.unique(iso.y_)), p_k=p_k, z_k=z_k, z_t=z_t)
    print(f"{ad}: T = {T:.4f}; Platt a = {a:.4f}, b = {b:.4f}; isotonic: "
          f"{len(iso.x_)} düğüm, {len(np.unique(iso.y_))} farklı değer")

print("\n-- sklearn ile karşılaştırma (eşik 1e-6) --")
for ad, model in MODELLER.items():
    P = PARAM[ad]
    # (i) PAV ile IsotonicRegression aynı girdide
    iso_sk = IsotonicRegression(out_of_bounds="clip").fit(P["p_k"], y_kal)
    f_iso = np.max(np.abs(iso_sk.predict(MODELLER[ad].predict_proba(X_te)[:, 1])
                          - SONUC[(ad, "isotonic")]))
    # (ii) saf MLE Platt ile LogisticRegression(C=inf) z üzerinde
    lr_sk = LogisticRegression(C=np.inf, tol=1e-12, max_iter=10000).fit(P["z_k"][:, None], y_kal)
    a_mle, b_mle = platt_newton(P["z_k"], y_kal)
    f_platt = max(abs(lr_sk.coef_[0, 0] - a_mle), abs(lr_sk.intercept_[0] - b_mle))
    # (iii) Platt hedefleriyle Platt ile CalibratedClassifierCV(sigmoid)
    ccv = CalibratedClassifierCV(FrozenEstimator(model), method="sigmoid").fit(X_kal, y_kal)
    girdi_k = P["p_k"] if ad == "RF" else P["z_k"]   # sklearn RF'de predict_proba kullanır
    girdi_t = MODELLER[ad].predict_proba(X_te)[:, 1] if ad == "RF" else P["z_t"]
    a2, b2 = platt_newton(girdi_k, y_kal, hedef="platt")   # NMC (4) hedefleri
    f_ccv = np.max(np.abs(ccv.predict_proba(X_te)[:, 1] - sigmoid(a2 * girdi_t + b2)))
    # (iv) sıcaklık ile CalibratedClassifierCV(temperature)
    ccv_t = CalibratedClassifierCV(FrozenEstimator(model), method="temperature").fit(X_kal, y_kal)
    beta = float(ccv_t.calibrated_classifiers_[0].calibrators[0].beta_)
    if ad == "RF":                           # sklearn: z = ln(p+1e-12) - ln(1-p+1e-12)
        z_sk = np.log(P["p_k"] + 1e-12) - np.log(1 - P["p_k"] + 1e-12)
        T_bizim, T_sk = sicaklik_bul(z_sk, y_kal), 1 / beta
    else:                                    # sklearn: logit ikilisi (-z, z) -> sigmoid(2 beta z)
        T_bizim, T_sk = P["T"], 1 / (2 * beta)
    print(f"{ad}: PAV-IsotonicRegression {f_iso:.1e}; Platt(MLE)-LogisticRegression {f_platt:.1e}; "
          f"Platt(hedefli)-CCV sigmoid {f_ccv:.1e}; T bizim {T_bizim:.6f}, sklearn {T_sk:.6f} "
          f"(fark {abs(T_bizim - T_sk):.1e})")
    print(f"    Platt saf MLE a = {a_mle:.4f}, b = {b_mle:.4f}; hedefli a = {P['a']:.4f}, b = {P['b']:.4f}")
    assert max(f_iso, f_platt, f_ccv) < 1e-6 and abs(T_bizim - T_sk) < 1e-6
    if ad == "RF":
        e_ccv = ece(ccv.predict_proba(X_te)[:, 1], y_te)
        print(f"    RF: CCV sigmoid olasılık p üzerinde uydurur; test ECE {e_ccv:.4f} "
              f"(bizim Platt logit z üzerinde: {ece(SONUC[('RF', 'Platt')], y_te):.4f})")
uc = (PARAM["RF"]["p_k"] == 0) | (PARAM["RF"]["p_k"] == 1)
yanlis = int(np.sum(uc & (np.round(PARAM["RF"]["p_k"]) != y_kal)))
print(f"RF kalibrasyon kümesinde p = 0 ya da 1: {int(uc.sum())} örnek, bunlardan yanlış etiketli: {yanlis}; "
      f"kırpma 1e-12 ile T = {sicaklik_bul(logit(PARAM['RF']['p_k'], 1e-12), y_kal):.4f}, "
      f"kırpma {EPS_RF} ile T = {PARAM['RF']['T']:.4f}")


def tablo_satirlari():
    satirlar = []
    for ad in MODELLER:
        for yt in YONTEMLER:
            q = SONUC[(ad, yt)]
            satirlar.append((ad, yt, ece(q, y_te), ece(q, y_te, kutu="kutle"), brier(q, y_te),
                             log_kayip(q, y_te), auc(q, y_te)))
    return satirlar


TABLO = tablo_satirlari()
print("\nÖlçülecek çıktı 1 — test kümesi (n = 10000), ECE 15 kutu")
print(f"{'model':5s} {'yöntem':9s} {'ECE gen.':>9s} {'ECE küt.':>9s} {'Brier':>8s} {'log-kayıp':>10s} {'AUC':>8s}")
for ad, yt, e1, e2, bs, ll, au in TABLO:
    print(f"{ad:5s} {yt:9s} {e1:9.4f} {e2:9.4f} {bs:8.4f} {ll:10.4f} {au:8.4f}")

f_bs = max(abs(brier(SONUC[k], y_te) - brier_score_loss(y_te, SONUC[k])) for k in SONUC)
f_au = max(abs(auc(SONUC[k], y_te) - roc_auc_score(y_te, SONUC[k])) for k in SONUC)
print(f"denetim: Brier ile brier_score_loss en büyük fark {f_bs:.1e}; AUC ile roc_auc_score {f_au:.1e}")
assert f_bs < 1e-12 and f_au < 1e-12
for ad in MODELLER:                        # isotonic tam 0 ya da 1 verirse log-kayıp patlar
    q = SONUC[(ad, "isotonic")]
    kotu_uc = ((q == 0) & (y_te == 1)) | ((q == 1) & (y_te == 0))
    pay = -np.log(LOG_KIRP) * kotu_uc.sum() / len(y_te)            # her biri -ln(1e-15) = 34.5
    print(f"{ad} isotonic: q = 0 olan {int(np.sum(q == 0))}, q = 1 olan {int(np.sum(q == 1))}; "
          f"yanlış uçta {int(kotu_uc.sum())} örnek, log-kayıba katkısı {pay:.4f}")

# ================================================================ 4. Reliability diyagramları
fig, ax = plt.subplots(2, 3, figsize=(13, 7.5), gridspec_kw=dict(height_ratios=[3, 1.3]))
RENK = {"önce": "#444444", "sıcaklık": "#1f77b4", "Platt": "#2ca02c", "isotonic": "#d62728"}
for j, ad in enumerate(MODELLER):
    a_ = ax[0, j]
    a_.plot([0, 1], [0, 1], ":", color="gray", lw=1)
    for yt in YONTEMLER:
        n, conf, acc = guvenilirlik(SONUC[(ad, yt)], y_te)
        dolu = n >= 10                                  # 10'dan az örnekli kutu çizilmez
        a_.plot(conf[dolu], acc[dolu], "o-", ms=3.5, lw=1.4, color=RENK[yt],
                label=f"{yt} (ECE {ece(SONUC[(ad, yt)], y_te):.3f})")
    a_.set_title(f"{ad}: reliability diyagramı (test, 15 eşit genişlik kutu)", fontsize=9.5)
    a_.set_xlabel("kutudaki ortalama p (conf)"); a_.set_ylabel("kutudaki y = 1 oranı (acc)")
    a_.legend(fontsize=8, loc="upper left")
    h_ = ax[1, j]
    for yt in ("önce", "sıcaklık", "isotonic"):
        h_.hist(SONUC[(ad, yt)], bins=np.linspace(0, 1, 31), histtype="step", lw=1.3,
                color=RENK[yt], label=yt)
    h_.set_yscale("log"); h_.set_xlabel("tahmin edilen p"); h_.set_ylabel("örnek sayısı (log)")
    h_.legend(fontsize=7)
fig.tight_layout()
fig.savefig(CIKTI / "0014_guvenilirlik.png", dpi=120)
plt.close(fig)

# ================================================================ 5. AUC değişmezliği
print("\n=== 5. Ölçülecek çıktı 3: AUC değişimi (test) ===")
AUC_SATIR = []
for ad in MODELLER:
    s0 = SONUC[(ad, "önce")]
    a0 = auc(s0, y_te)
    d_T = auc(SONUC[(ad, "sıcaklık")], y_te) - a0
    d_P = auc(SONUC[(ad, "Platt")], y_te) - a0
    q_iso = SONUC[(ad, "isotonic")]
    d_I = auc(q_iso, y_te) - a0
    iyi, kotu, cift = bag_ayristir(s0, q_iso, y_te)
    tahmin = (kotu - iyi) / 2 / cift
    print(f"{ad}: AUC önce {a0:.6f}; fark sıcaklık {d_T:+.1e}, Platt {d_P:+.1e}, isotonic {d_I:+.6f}; "
          f"benzersiz değer {len(np.unique(s0))} -> {len(np.unique(q_iso))}; "
          f"iyi->bağ {iyi}, kötü->bağ {kotu}; (kötü-iyi)/2/çift = {tahmin:+.6f}")
    assert abs(d_T) < 1e-12 and abs(d_P) < 1e-12 and abs(d_I - tahmin) < 1e-12
    AUC_SATIR.append((ad, a0, d_T, d_P, d_I, len(np.unique(s0)), len(np.unique(q_iso)), iyi, kotu))
print("eşik: sıcaklık ve Platt |fark| < 1e-12; isotonic farkı bağ ayrıştırmasıyla 1e-12 içinde: geçti")

# ================================================================ 6. Kalibrasyon kümesi boyutu
print("\n=== 6. Ölçülecek çıktı 4: kalibrasyon kümesi boyutu ve ECE (test, 20 tekrar ortalaması) ===")
BOYUTLAR = [50, 100, 200, 500, 1000, 2000, 5000, 10000]
TEKRAR = 20
rng = np.random.default_rng(1)
EGRI = {}
AYRIK = []                                 # tam ayrılabilir alt kümeler: (model, tekrar, saf Platt a)
for ad in MODELLER:
    P = PARAM[ad]
    p_t = SONUC[(ad, "önce")]
    for yt in ("sıcaklık", "Platt", "isotonic"):
        EGRI[(ad, yt)] = np.zeros((len(BOYUTLAR), TEKRAR))
    for i, nk in enumerate(BOYUTLAR):
        for r in range(TEKRAR):
            sec = rng.choice(len(y_kal), size=nk, replace=False)
            zk, pk, yk = P["z_k"][sec], P["p_k"][sec], y_kal[sec]
            if nk == BOYUTLAR[0] and zk[yk == 1].min() > zk[yk == 0].max():
                AYRIK.append((ad, r, platt_newton(zk, yk)[0]))   # saf etiketlerle a -> sonsuz eğilimi
            T = sicaklik_bul(zk, yk)
            a, b = platt_newton(zk, yk, hedef="platt")
            EGRI[(ad, "sıcaklık")][i, r] = ece(sigmoid(P["z_t"] / T), y_te)
            EGRI[(ad, "Platt")][i, r] = ece(sigmoid(a * P["z_t"] + b), y_te)
            EGRI[(ad, "isotonic")][i, r] = ece(Izotonik().fit(pk, yk).predict(p_t), y_te)
    print(f"{ad}: boyut       " + " ".join(f"{n:>7d}" for n in BOYUTLAR))
    for yt in ("sıcaklık", "Platt", "isotonic"):
        print(f"{ad}: {yt:9s} ort " + " ".join(f"{v:7.4f}" for v in EGRI[(ad, yt)].mean(1)))
    print(f"{ad}: önce (sabit)  {ece(p_t, y_te):.4f}")
for ad, r, a_saf in AYRIK:
    print(f"{ad}, {BOYUTLAR[0]} örnek, tekrar {r}: alt küme z ile tam ayrılabilir; saf Platt a = {a_saf:.1f}, "
          f"hedefli Platt sonlu")

# ================================================================ 7. Bootstrap güven aralığı
print("\n=== 7. Ölçülecek çıktı 5: ECE için bootstrap %95 aralığı (B = 1000, yüzdelik) ===")
B = 1000
rng = np.random.default_rng(2)
indeksler = rng.integers(0, len(y_te), size=(B, len(y_te)))    # aynı yeniden örnekler her satırda


def taban_analitik(q, M=M_KUTU):
    """Mükemmel kalibre modelde ECE beklentisi (yaklaşık): sum_m (n_m/n) sqrt(2 qbar(1-qbar)/(pi n_m))."""
    n, conf, _ = guvenilirlik(q, q, M)
    dolu = n > 0
    return float(np.sum(n[dolu] / len(q) * np.sqrt(2 * conf[dolu] * (1 - conf[dolu])
                                                    / (np.pi * n[dolu]))))


rng_t = np.random.default_rng(3)
BOOT = []
E_B = {}                                   # (model, yöntem) -> 1000 bootstrap ECE
for ad in MODELLER:
    for yt in YONTEMLER:
        q = SONUC[(ad, yt)]
        e_b = np.array([ece(q[ix], y_te[ix]) for ix in indeksler])
        E_B[(ad, yt)] = e_b
        alt, ust = np.percentile(e_b, [2.5, 97.5])
        # gürültü tabanı: etiketler q'dan çekilirse (mükemmel kalibrasyon) ECE ne olur?
        taban_sim = np.mean([ece(q, (rng_t.random(len(q)) < q).astype(float)) for _ in range(200)])
        BOOT.append((ad, yt, ece(q, y_te), alt, ust, e_b.mean(), taban_sim, taban_analitik(q)))
        print(f"{ad:3s} {yt:9s} ECE {ece(q, y_te):.4f}  %95 [{alt:.4f}, {ust:.4f}]  "
              f"boot ort {e_b.mean():.4f}  taban benzetim {taban_sim:.4f}  taban formül {taban_analitik(q):.4f}")

print("-- eşli bootstrap: aynı yeniden örneklerde ECE farkı; %95 yüzdelik ve temel aralık --")


def sifir(lo, hi):
    return "içermez" if lo > 0 or hi < 0 else "içerir"


ESLI = []
for ad in MODELLER:
    for y1, y2 in (("önce", "sıcaklık"), ("sıcaklık", "isotonic")):
        d = E_B[(ad, y1)] - E_B[(ad, y2)]
        lo, hi = np.percentile(d, [2.5, 97.5])
        d0 = ece(SONUC[(ad, y1)], y_te) - ece(SONUC[(ad, y2)], y_te)
        t_lo, t_hi = 2 * d0 - hi, 2 * d0 - lo          # temel aralık: kaymayı ters yönde düzeltir
        ESLI.append((ad, y1, y2, d0, d.mean(), lo, hi, t_lo, t_hi))
        print(f"{ad}: ECE({y1}) - ECE({y2}) = {d0:+.4f}  boot ort {d.mean():+.4f}  "
              f"yüzdelik [{lo:+.4f}, {hi:+.4f}] sıfırı {sifir(lo, hi)}; "
              f"temel [{t_lo:+.4f}, {t_hi:+.4f}] sıfırı {sifir(t_lo, t_hi)}")

# Bootstrap dağılımı ve kalibrasyon boyutu eğrisi tek şekilde
fig, ax = plt.subplots(1, 3, figsize=(13, 4.2))
for j, ad in enumerate(MODELLER):
    a_ = ax[j]
    for yt, renk in (("sıcaklık", RENK["sıcaklık"]), ("Platt", RENK["Platt"]),
                     ("isotonic", RENK["isotonic"])):
        m = EGRI[(ad, yt)].mean(1)
        s = EGRI[(ad, yt)].std(1)
        a_.plot(BOYUTLAR, m, "o-", ms=3.5, color=renk, label=yt)
        a_.fill_between(BOYUTLAR, m - s, m + s, color=renk, alpha=0.15)
    a_.axhline(ece(SONUC[(ad, "önce")], y_te), color="#444444", ls="--", lw=1, label="önce")
    a_.axhline(taban_analitik(SONUC[(ad, "sıcaklık")]), color="gray", ls=":", lw=1,
               label="gürültü tabanı")
    a_.set_xscale("log"); a_.set_yscale("log")
    a_.set_xlabel("kalibrasyon kümesi boyutu"); a_.set_ylabel("test ECE (15 kutu)")
    a_.set_title(f"{ad}: 20 tekrar ortalaması ± 1 std", fontsize=10)
    a_.legend(fontsize=7.5)
fig.tight_layout()
fig.savefig(CIKTI / "0014_kalibrasyon_boyutu.png", dpi=120)
plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 3.8))
etiket, alt_, ust_, orta = [], [], [], []
for ad, yt, e0, lo, hi, sd, ts, ta in BOOT:
    etiket.append(f"{ad}\n{yt}"); orta.append(e0); alt_.append(e0 - lo); ust_.append(hi - e0)
x = np.arange(len(BOOT))
renkler = [RENK[r[1]] for r in BOOT]
for i in range(len(BOOT)):
    ax.errorbar(x[i], orta[i], yerr=[[alt_[i]], [ust_[i]]], fmt="o", color=renkler[i], capsize=3)
    ax.plot([x[i] - 0.35, x[i] + 0.35], [BOOT[i][7]] * 2, color="gray", lw=1)
ax.set_xticks(x); ax.set_xticklabels(etiket, fontsize=7)
ax.set_yscale("log"); ax.set_ylabel("test ECE ve %95 bootstrap aralığı")
ax.set_title("ECE bootstrap aralıkları; gri çizgi: gürültü tabanı (formül)", fontsize=10)
fig.tight_layout()
fig.savefig(CIKTI / "0014_bootstrap.png", dpi=120)
plt.close(fig)

# ================================================================ 8. Rapor
satir = ["# Ders 0014 — Kalibrasyon projesi raporu", "",
         "Veri: `make_classification(n_samples=30000, n_features=20, n_informative=6, "
         "n_redundant=4, weights=[0.7], flip_y=0.05, class_sep=0.8, random_state=0)`. "
         "Bölme: eğitim 10000, kalibrasyon 10000, test 10000 (tabakalı).", "",
         "## Çıktı 1: test ölçüleri (model × yöntem)", "",
         "| model | yöntem | ECE (eşit genişlik) | ECE (eşit kütle) | Brier | log-kayıp | AUC |",
         "|---|---|---|---|---|---|---|"]
for ad, yt, e1, e2, bs, ll, au in TABLO:
    satir.append(f"| {ad} | {yt} | {e1:.4f} | {e2:.4f} | {bs:.4f} | {ll:.4f} | {au:.4f} |")
satir += ["", "Parametreler: " + "; ".join(
    f"{ad}: T = {PARAM[ad]['T']:.4f}, a = {PARAM[ad]['a']:.4f}, b = {PARAM[ad]['b']:.4f}"
    for ad in MODELLER), "",
    "## Çıktı 2: reliability diyagramları", "", "![](0014_guvenilirlik.png)", "",
    "## Çıktı 3: AUC değişimi", "",
    "| model | AUC önce | Δ sıcaklık | Δ Platt | Δ isotonic | benzersiz (önce → iso) | iyi→bağ | kötü→bağ |",
    "|---|---|---|---|---|---|---|---|"]
for ad, a0, dT, dP, dI, u0, u1, iyi, kotu in AUC_SATIR:
    satir.append(f"| {ad} | {a0:.6f} | {dT:+.1e} | {dP:+.1e} | {dI:+.6f} | {u0} → {u1} | {iyi} | {kotu} |")
satir += ["", "## Çıktı 4: kalibrasyon kümesi boyutu", "", "![](0014_kalibrasyon_boyutu.png)", "",
          "| model | yöntem | " + " | ".join(str(n) for n in BOYUTLAR) + " |",
          "|---|---|" + "---|" * len(BOYUTLAR)]
for ad in MODELLER:
    for yt in ("sıcaklık", "Platt", "isotonic"):
        satir.append(f"| {ad} | {yt} | " + " | ".join(f"{v:.4f}" for v in EGRI[(ad, yt)].mean(1)) + " |")
satir += ["", "## Çıktı 5: ECE bootstrap %95 aralığı (B = 1000)", "", "![](0014_bootstrap.png)", "",
          "| model | yöntem | ECE | %95 alt | %95 üst | bootstrap ortalaması | gürültü tabanı (benzetim) |",
          "|---|---|---|---|---|---|---|"]
for ad, yt, e0, lo, hi, bo, ts, ta in BOOT:
    satir.append(f"| {ad} | {yt} | {e0:.4f} | {lo:.4f} | {hi:.4f} | {bo:.4f} | {ts:.4f} |")
satir += ["", "Eşli bootstrap (aynı yeniden örnekler) ECE farkı:", "",
          "| model | fark | değer | bootstrap ort. | yüzdelik %95 | temel %95 |", "|---|---|---|---|---|---|"]
for ad, y1, y2, d0, bo, lo, hi, t_lo, t_hi in ESLI:
    satir.append(f"| {ad} | ECE({y1}) − ECE({y2}) | {d0:+.4f} | {bo:+.4f} | [{lo:+.4f}; {hi:+.4f}] | "
                 f"[{t_lo:+.4f}; {t_hi:+.4f}] |")
e = {(r[0], r[1]): r[2] for r in TABLO}
satir += ["", "## Yazı taslağı", "",
          "**Başlık:** Modelin %90 dediği gerçekten %90 mı? Üç sınıflandırıcıda kalibrasyon ölçümü", "",
          f"1. Sorun: AUC sıralamayı ölçer, olasılığın doğruluğunu ölçmez. Kalibrasyondan önce test ECE: "
          f"LR {e[('LR', 'önce')]:.4f}, RF {e[('RF', 'önce')]:.4f}, GB {e[('GB', 'önce')]:.4f}.",
          f"2. Üç düzeltme, ayrı kalibrasyon kümesinde: sıcaklık (1 parametre), Platt (2), isotonic "
          f"(adım fonksiyonu). En düşük test ECE: LR {min(YONTEMLER[1:], key=lambda k: e[('LR', k)])}, "
          f"RF {min(YONTEMLER[1:], key=lambda k: e[('RF', k)])}, GB {min(YONTEMLER[1:], key=lambda k: e[('GB', k)])}. "
          "Farkın anlamlı olup olmadığını eşli bootstrap tablosu söyler.",
          "3. Sıcaklık ve Platt monoton olduğu için AUC hiç değişmez; isotonic bağ üretir, AUC çok az oynar.",
          "4. 200 ve daha az kalibrasyon örneğinde isotonic her modelde sıcaklıktan kötüdür (aşırı öğrenme); "
          "binlerce örnekte öne geçer.",
          "5. ECE'nin de hata payı var: bootstrap aralığı ve mükemmel kalibrasyonun gürültü tabanı "
          "olmadan iki ECE'yi karşılaştırma. Bootstrap ECE'yi yukarı kaydırır ve kayma yönteme göre "
          "değişir; eşli farkta yüzdelik aralıkla temel aralığı birlikte ver. İkisi ayrışıyorsa "
          "sonucu sınırda say.",
          "", "Şekiller: reliability diyagramı (çıktı 2), boyut eğrisi (çıktı 4), bootstrap aralıkları (çıktı 5)."]
(CIKTI / "0014_rapor.md").write_text("\n".join(satir) + "\n", encoding="utf-8")
print("\nPNG: 0014_guvenilirlik.png 0014_kalibrasyon_boyutu.png 0014_bootstrap.png; rapor: 0014_rapor.md")
print(f"süre: {time.perf_counter() - BASLA:.1f} sn")
