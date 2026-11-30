"""Ders 0011: Kaggle ve çözüm arşivleri.

Bölümler:
1. Elle örnek: açık tablo SE'si, seçim yanlılığı sınırı, eşli fark SE'si, Jensen, süre bütçesi
2. Yapay "yarışma" verisi: gruplu örnekler, açık (public) ve gizli (private) test bölmesi
3. Gruplu k katlı doğrulama iskeleti: kat dosyası ve denetimi
4. Deneyler: KFold ve GroupKFold CV, açık ve gizli skor; skor kaydı (CSV)
5. CV ile tablo skorunun ilişkisi: korelasyon ve zayıflama formülü
6. Açık tabloya aşırı uyum: en iyi açık skoru seçmek ve tepe tırmanma
7. Basit topluluk: iki modelin olasılık ortalaması; Jensen denetimi; bırak-birini-dışarıda katkı
8. Çıkarım süresi bütçesi: ölçülen tahmin süresinden kestirim
Yalnız CPU; tohum sabit; birkaç saniyede biter.
"""
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
TOHUM = 11
virgul = lambda v, _: f"{v:g}".replace(".", ",").replace("-", "−")   # eksende ondalık virgül
sonuclar = []


def denetle(ad, kosul):
    print(f"  [{'GEÇTİ' if kosul else 'KALDI'}] {ad}")
    sonuclar.append(bool(kosul))


def ll(y, p):
    """İkili log kaybı (yarışmanın metriği; küçük iyidir)."""
    p = np.clip(p, 1e-15, 1 - 1e-15)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


# ================================================================ 1. elle örnek
print("== 1. Elle örnek ==")
p, n_pub = 0.85, 2000
se_pub = np.sqrt(p * (1 - p) / n_pub)
print(f"açık tablo SE (p={p}, n={n_pub}): {se_pub:.5f}")
K = 20
sinir = se_pub * np.sqrt(2 * np.log(K))
rng = np.random.default_rng(TOHUM)
emax = rng.normal(size=(400_000, K)).max(axis=1).mean()
print(f"K={K}: sqrt(2 ln K)={np.sqrt(2*np.log(K)):.4f}  E[max Z] (benzetim)={emax:.4f}")
print(f"beklenen açık-gizli farkı ~ {emax*se_pub:.5f}  üst sınır {sinir:.5f}")
denetle("E[max Z_20] sqrt(2 ln 20) sınırının altında", emax <= np.sqrt(2 * np.log(K)))

n, a_dogru_b_yanlis, b_dogru_a_yanlis = 1000, 40, 60
f10, f01 = a_dogru_b_yanlis / n, b_dogru_a_yanlis / n
delta = f01 - f10
var_d = (f01 + f10) - delta**2
se_d = np.sqrt(var_d / n)
d = np.r_[np.full(a_dogru_b_yanlis, -1.0), np.full(b_dogru_a_yanlis, 1.0), np.zeros(n - 100)]
print(f"eşli fark: delta={delta:.4f} Var(d)={var_d:.4f} SE={se_d:.5f} z={delta/se_d:.3f}")
denetle("formüldeki Var(d) doğrudan hesaba eşit (np.var, ddof=0)",
        abs(var_d - d.var()) < 1e-12)

p1, p2 = 0.9, 0.6
l1, l2, lo = -np.log(p1), -np.log(p2), -np.log((p1 + p2) / 2)
print(f"y=1: kayıp(0.9)={l1:.4f} kayıp(0.6)={l2:.4f} ortalama={0.5*(l1+l2):.4f} kayıp(0.75)={lo:.4f}")
m0, m1 = -np.log(1 - 0.3), -np.log(1 - 0.05)
print(f"y=0: kayıp(0.3)={m0:.4f} kayıp(0.05)={m1:.4f} ortalama={0.5*(m0+m1):.4f} "
      f"kayıp(0.175)={-np.log(1-0.175):.4f}")
denetle("Jensen: ortalamanın kaybı <= kayıpların ortalaması (iki örnek)",
        lo <= 0.5 * (l1 + l2) and -np.log(1 - 0.175) <= 0.5 * (m0 + m1))

n_cv, n_lb, cv_skor, lb_skor = 8000, 2000, 0.850, 0.860
w_cv = n_cv / (n_cv + n_lb)               # ters varyans ağırlığı; varyans 1/n ile orantılı
birlesik = w_cv * cv_skor + (1 - w_cv) * lb_skor
v1, v2 = p * (1 - p) / n_cv, p * (1 - p) / n_lb
v_bir = w_cv**2 * v1 + (1 - w_cv) ** 2 * v2
print(f"birleşik kestirim: w_cv={w_cv:.2f} skor={birlesik:.4f} sd={np.sqrt(v_bir):.5f} "
      f"(yalnız CV sd={np.sqrt(v1):.5f}, yalnız LB sd={np.sqrt(v2):.5f})")
denetle("birleşik varyans 1/(1/v1+1/v2)'ye eşit ve ikisinden küçük",
        abs(v_bir - 1 / (1 / v1 + 1 / v2)) < 1e-15 and v_bir < min(v1, v2))

N_test, M_model, T_tta, t_ileri, t_sabit, limit, g = 10_000, 3, 2, 0.012, 120, 3600, 0.2
sure = N_test * M_model * T_tta * t_ileri + t_sabit
butce = (1 - g) * limit
print(f"süre bütçesi: {N_test}*{M_model}*{T_tta}*{t_ileri}+{t_sabit} = {sure:.0f} s; "
      f"kullanılabilir (1-{g})*{limit} = {butce:.0f} s; kalan {butce - sure:.0f} s")
denetle("örnek bütçe güvenlik paylı sınırın içinde", sure <= butce)

# ================================================================ 2. veri
print("\n== 2. Yapay yarışma verisi ==")
rng = np.random.default_rng(TOHUM)
G = 550
boy = 3 + rng.poisson(9, G)
grup = np.repeat(np.arange(G), boy)
u = rng.normal(size=(G, 3))               # grubun imzası (ör. aynı hasta, aynı cihaz)
b = rng.normal(0, 2.0, G)                 # grubun gözlenmeyen etkisi
N = grup.size
z = rng.normal(size=(N, 5))
s = u[grup] + rng.normal(0, 0.05, (N, 3))
logit = 1.2 * z[:, 0] - 1.0 * z[:, 1] + 0.8 * z[:, 2] * z[:, 3] + 1.0 * np.sin(2 * z[:, 4]) + b[grup] - 0.3
y = (rng.random(N) < 1 / (1 + np.exp(-logit))).astype(int)
df = pd.DataFrame(np.c_[z, s], columns=[f"z{i}" for i in range(5)] + [f"s{i}" for i in range(3)])
df["etkilesim"] = df.z2 * df.z3
df["grup"], df["y"] = grup, y
egitim = df[df.grup < 400].reset_index(drop=True)
test = df[df.grup >= 400].reset_index(drop=True)
acik = rng.random(len(test)) < 0.30       # Kaggle test satırlarını rastgele böler
print(f"eğitim: {len(egitim)} satır, {egitim.grup.nunique()} grup; test: {len(test)} satır, "
      f"{test.grup.nunique()} grup; açık {acik.sum()} / gizli {(~acik).sum()}; pozitif oranı {y.mean():.3f}")
denetle("test grupları eğitimde yok", set(egitim.grup).isdisjoint(set(test.grup)))


# ================================================================ 3. gruplu k katlı iskelet
def katlari_uret(veri, grup_sutunu, k=5):
    """Her satıra bir kat numarası verir; aynı grup tek bir katta kalır."""
    kat = np.full(len(veri), -1)
    for i, (_, dogrulama) in enumerate(GroupKFold(n_splits=k).split(veri, groups=veri[grup_sutunu])):
        kat[dogrulama] = i
    return kat


print("\n== 3. Kat dosyası ==")
egitim["kat"] = katlari_uret(egitim, "grup")
egitim[["grup", "kat"]].to_csv(CIKTI / "0011_katlar.csv", index=False)
kat_sayisi = egitim.groupby("grup").kat.nunique()
print("kat başına satır:", egitim.kat.value_counts().sort_index().tolist())
print("kat başına grup:", egitim.groupby("kat").grup.nunique().tolist())
denetle("her grup tam bir katta", (kat_sayisi == 1).all())
denetle("kat boyları dengeli (en büyük/en küçük < 1.1)",
        egitim.kat.value_counts().max() / egitim.kat.value_counts().min() < 1.1)

# ================================================================ 4. deneyler
Z = [f"z{i}" for i in range(5)]
S = [f"s{i}" for i in range(3)]


def lr():
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))


def gbm(yaprak, min_cocuk=20):
    return LGBMClassifier(n_estimators=100, learning_rate=0.07, num_leaves=yaprak,
                          min_child_samples=min_cocuk, subsample=0.8, subsample_freq=1,
                          random_state=TOHUM, n_jobs=1,
                          deterministic=True, force_col_wise=True, verbose=-1)


DENEYLER = [
    ("E1 LR z", lr, Z),
    ("E2 GBM 8 yaprak z", lambda: gbm(8), Z),
    ("E3 GBM 31 yaprak z", lambda: gbm(31), Z),
    ("E4 GBM 31 yaprak z+imza", lambda: gbm(31, 5), Z + S),
    ("E5 GBM 63 yaprak z+imza", lambda: gbm(63, 3), Z + S),
    ("E6 LR z+etkileşim", lr, Z + ["etkilesim"]),
]


def oof_tahmin(model_kur, ozellik, katlar):
    """Katlar dışı (OOF) olasılıklar ve kat başına log kaybı."""
    oof = np.zeros(len(egitim))
    kayiplar = []
    for k in np.unique(katlar):
        ogren, dog = katlar != k, katlar == k
        m = model_kur().fit(egitim.loc[ogren, ozellik], egitim.y[ogren])
        oof[dog] = m.predict_proba(egitim.loc[dog, ozellik])[:, 1]
        kayiplar.append(ll(egitim.y[dog], oof[dog]))
    return oof, np.array(kayiplar)


rastgele_kat = np.zeros(len(egitim), int)
for i, (_, d_) in enumerate(KFold(5, shuffle=True, random_state=TOHUM).split(egitim)):
    rastgele_kat[d_] = i

print("\n== 4. Deneyler (metrik: log kaybı, küçük iyi) ==")
kayit, oof_sakla, test_sakla = [], {}, {}
for ad, kur, oz in DENEYLER:
    _, kf = oof_tahmin(kur, oz, rastgele_kat)
    oof, gkf = oof_tahmin(kur, oz, egitim.kat.values)
    tam = kur().fit(egitim[oz], egitim.y)
    pt = tam.predict_proba(test[oz])[:, 1]
    oof_sakla[ad], test_sakla[ad] = oof, pt
    kayit.append(dict(deney=ad, kfold_cv=kf.mean(), grup_cv=gkf.mean(), grup_cv_sd=gkf.std(ddof=1),
                      acik=ll(test.y[acik], pt[acik]), gizli=ll(test.y[~acik], pt[~acik])))
kayit = pd.DataFrame(kayit)
kayit.to_csv(CIKTI / "0011_skor_kaydi.csv", index=False, float_format="%.4f")
with pd.option_context("display.width", 120, "display.float_format", "{:.4f}".format):
    print(kayit.to_string(index=False))

e4 = kayit.set_index("deney").loc["E4 GBM 31 yaprak z+imza"]
print(f"E4: KFold CV {e4.kfold_cv:.4f}  grup CV {e4.grup_cv:.4f}  gizli {e4.gizli:.4f}")
denetle("imzalı modelde KFold CV grup CV'den en az 0.02 iyimser", e4.grup_cv - e4.kfold_cv >= 0.02)
denetle("imzalı modelde grup CV gizli skora KFold'dan yakın",
        abs(e4.grup_cv - e4.gizli) < abs(e4.kfold_cv - e4.gizli))
sec_kf = kayit.loc[kayit.kfold_cv.idxmin()]
sec_g = kayit.loc[kayit.grup_cv.idxmin()]
print(f"KFold seçimi: {sec_kf.deney} (gizli {sec_kf.gizli:.4f}); grup CV seçimi: {sec_g.deney} (gizli {sec_g.gizli:.4f})")
denetle("grup CV'nin seçtiği modelin gizli skoru KFold'un seçtiğinden iyi",
        sec_g.gizli < sec_kf.gizli)

# ================================================================ 5. CV - tablo ilişkisi
print("\n== 5. CV ile tablo skorunun ilişkisi ==")
for sutun in ["kfold_cv", "grup_cv"]:
    r_p = stats.pearsonr(kayit[sutun], kayit.gizli)[0]
    r_s = stats.spearmanr(kayit[sutun], kayit.gizli)[0]
    print(f"{sutun:>8} ~ gizli: Pearson {r_p:.3f}  Spearman {r_s:.3f}")
r_ga = stats.pearsonr(kayit.grup_cv, kayit.acik)[0]
r_ag = stats.pearsonr(kayit.acik, kayit.gizli)[0]
print(f"grup_cv ~ açık: Pearson {r_ga:.3f};  açık ~ gizli: Pearson {r_ag:.3f}")
denetle("grup CV ile gizli skorun Spearman'ı KFold'unkinden büyük",
        stats.spearmanr(kayit.grup_cv, kayit.gizli)[0] > stats.spearmanr(kayit.kfold_cv, kayit.gizli)[0])

# zayıflama formülü: corr = tau^2 / sqrt((tau^2+s_cv^2)(tau^2+s_lb^2))
rng = np.random.default_rng(TOHUM)
tau, s_cv, s_lb, J = 0.010, 0.004, 0.012, 200_000
R = rng.normal(0, tau, J)
cv = R + rng.normal(0, s_cv, J)
lb = R + rng.normal(0, s_lb, J)
kuram = tau**2 / np.sqrt((tau**2 + s_cv**2) * (tau**2 + s_lb**2))
olcum = np.corrcoef(cv, lb)[0, 1]
print(f"zayıflama: tau={tau} s_cv={s_cv} s_lb={s_lb}: kuram {kuram:.4f}  benzetim {olcum:.4f}")
denetle("zayıflama formülü benzetimle 0.01 içinde", abs(kuram - olcum) < 0.01)

# ================================================================ 6. açık tabloya aşırı uyum
print("\n== 6. Açık tabloya aşırı uyum ==")
rng = np.random.default_rng(TOHUM)
p_dogru, na, ng, K, tekrar = 0.85, 360, 840, 20, 20_000
acik_skor = rng.binomial(na, p_dogru, (tekrar, K)) / na
gizli_skor = rng.binomial(ng, p_dogru, (tekrar, K)) / ng
sec = acik_skor.argmax(axis=1)
a_sec = acik_skor[np.arange(tekrar), sec]
g_sec = gizli_skor[np.arange(tekrar), sec]
sig = np.sqrt(p_dogru * (1 - p_dogru) / na)
fark = a_sec - g_sec
print(f"K={K} eş değerli gönderim, gerçek doğruluk {p_dogru}: seçilenin açık ort {a_sec.mean():.4f}, "
      f"gizli ort {g_sec.mean():.4f}")
print(f"açık-gizli farkı {fark.mean():.4f};  sigma*E[maxZ] {sig*emax:.4f};  sigma*sqrt(2 ln K) {sig*np.sqrt(2*np.log(K)):.4f}")
mc_se = g_sec.std(ddof=1) / np.sqrt(tekrar)
denetle("seçilenin gizli ortalaması gerçek değerden 3 MC SE içinde", abs(g_sec.mean() - p_dogru) < 3 * mc_se)
denetle("açık-gizli farkı sqrt(2 ln K) sınırının altında", fark.mean() <= sig * np.sqrt(2 * np.log(K)))

# tepe tırmanma: yalnız açık skora bakarak tahminleri dürt
p_baz = test_sakla["E6 LR z+etkileşim"].copy()
yt = test.y.values
lg = np.log(p_baz / (1 - p_baz))
basla_a, basla_g = ll(yt[acik], p_baz[acik]), ll(yt[~acik], p_baz[~acik])
en_iyi_a = basla_a
iz_a, iz_g = [basla_a], [basla_g]
kabul = 0
for adim in range(300):
    sec_satir = rng.choice(len(test), 20, replace=False)
    aday = lg.copy()
    aday[sec_satir] += rng.choice([-1.0, 1.0], 20) * 0.5
    pa = 1 / (1 + np.exp(-aday))
    skor = ll(yt[acik], pa[acik])          # tabloya gönderim: yalnız açık skor görünür
    if skor < en_iyi_a:
        lg, en_iyi_a, kabul = aday, skor, kabul + 1
    pg = 1 / (1 + np.exp(-lg))
    iz_a.append(en_iyi_a)
    iz_g.append(ll(yt[~acik], pg[~acik]))
print(f"tepe tırmanma 300 gönderim, {kabul} kabul: açık {basla_a:.4f} -> {iz_a[-1]:.4f}; "
      f"gizli {basla_g:.4f} -> {iz_g[-1]:.4f}")
denetle("açık skor en az 0.02 iyileşti", basla_a - iz_a[-1] >= 0.02)
denetle("gizli skor iyileşmedi (kötüleşti ya da aynı)", iz_g[-1] >= basla_g)

fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
ax[0].plot(iz_a, label="açık tablo", color="#1f5fbf")
ax[0].plot(iz_g, label="gizli tablo", color="#c2571a")
ax[0].set_xlabel("gönderim sayısı")
ax[0].set_ylabel("log kaybı (küçük iyi)")
ax[0].set_title("Açık skora göre tepe tırmanma")
ax[0].legend()
ax[0].yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(virgul))
ax[1].hist(fark, bins=60, color="#7a3fb5", alpha=0.8)
ax[1].axvline(fark.mean(), color="k", lw=1.2, label="ortalama")
ax[1].axvline(sig * np.sqrt(2 * np.log(K)), color="#1a7f37", ls="--", label="σ√(2 ln K)")
ax[1].set_xlabel("seçilenin açık − gizli doğruluğu")
ax[1].set_title(f"K={K} eş değerli gönderimden en iyi açık skor")
ax[1].legend()
ax[1].xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(virgul))
fig.tight_layout()
fig.savefig(CIKTI / "0011_acik_tablo_asiri_uyum.png", dpi=120)
plt.close(fig)

# ================================================================ 7. topluluk
print("\n== 7. Basit topluluk: olasılık ortalaması ==")
a_ad, b_ad = "E6 LR z+etkileşim", "E2 GBM 8 yaprak z"
oa, ob = oof_sakla[a_ad], oof_sakla[b_ad]
ort = (oa + ob) / 2
ye = egitim.y.values
la, lb_, lo = ll(ye, oa), ll(ye, ob), ll(ye, ort)
print(f"OOF log kaybı: {a_ad} {la:.4f}; {b_ad} {lb_:.4f}; ortalama {lo:.4f}; "
      f"kayıpların ortalaması {(la+lb_)/2:.4f}; korelasyon(OOF) {np.corrcoef(oa, ob)[0,1]:.3f}")
ornek_a = -(ye * np.log(oa) + (1 - ye) * np.log(1 - oa))
ornek_b = -(ye * np.log(ob) + (1 - ye) * np.log(1 - ob))
ornek_o = -(ye * np.log(ort) + (1 - ye) * np.log(1 - ort))
denetle("Jensen her örnekte: kayıp(ortalama) <= ortalama kayıp",
        np.all(ornek_o <= (ornek_a + ornek_b) / 2 + 1e-12))
denetle("topluluk OOF kaybı iki modelden de küçük (garanti değil, bu veride)", lo < min(la, lb_))
ta, tb = test_sakla[a_ad], test_sakla[b_ad]
to = (ta + tb) / 2
print(f"test: açık {ll(yt[acik], ta[acik]):.4f} / {ll(yt[acik], tb[acik]):.4f} / topluluk {ll(yt[acik], to[acik]):.4f}; "
      f"gizli {ll(yt[~acik], ta[~acik]):.4f} / {ll(yt[~acik], tb[~acik]):.4f} / topluluk {ll(yt[~acik], to[~acik]):.4f}")
w = np.linspace(0, 1, 21)
egri = [ll(ye, wi * oa + (1 - wi) * ob) for wi in w]
print(f"OOF'ta en iyi ağırlık w(LR)={w[int(np.argmin(egri))]:.2f}, kayıp {min(egri):.4f}")
kayit.loc[len(kayit)] = dict(deney="E7 topluluk E6+E2", kfold_cv=np.nan, grup_cv=lo, grup_cv_sd=np.nan,
                             acik=ll(yt[acik], to[acik]), gizli=ll(yt[~acik], to[~acik]))
kayit.to_csv(CIKTI / "0011_skor_kaydi.csv", index=False, float_format="%.4f")
print("skor kaydına eklendi:", kayit.iloc[-1].deney, f"grup CV {lo:.4f}")

# bırak-birini-dışarıda katkı (üç üyeli topluluk)
uyeler = [a_ad, b_ad, "E3 GBM 31 yaprak z"]
hepsi = ll(ye, np.mean([oof_sakla[u_] for u_ in uyeler], axis=0))
print(f"üç üyeli topluluk OOF {hepsi:.4f}")
katki = {}
for u_ in uyeler:
    kalan = [oof_sakla[v] for v in uyeler if v != u_]
    katki[u_] = ll(ye, np.mean(kalan, axis=0)) - hepsi
    print(f"  {u_:<22} çıkarılınca {katki[u_]:+.4f}")
print(f"  katkıların toplamı {sum(katki.values()):.4f}; tek en iyi üyeden kazanç {min(la, lb_) - hepsi:.4f}")

fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
ax[0].scatter(kayit.kfold_cv, kayit.gizli, color="#c2571a", label="KFold CV")
ax[0].scatter(kayit.grup_cv, kayit.gizli, color="#1f5fbf", label="GroupKFold CV")
lo_, hi_ = 0.55, 0.65
ax[0].plot([lo_, hi_], [lo_, hi_], "k--", lw=0.8)
oteleme = {"E2": (6, -10), "E6": (6, 2), "E7": (-16, 4)}
for _, r in kayit.iterrows():
    ad = r.deney.split()[0]
    ax[0].annotate(ad, (r.grup_cv, r.gizli), fontsize=8, xytext=oteleme.get(ad, (4, 4)),
                   textcoords="offset points", color="#1f5fbf")
    if abs(r.kfold_cv - r.grup_cv) > 0.01:  # turuncu etiket yalnız mavi noktadan ayrılanlarda
        ax[0].annotate(ad, (r.kfold_cv, r.gizli), fontsize=8, xytext=(4, 4),
                       textcoords="offset points", color="#c2571a")
ax[0].set_xlabel("CV log kaybı")
ax[0].set_ylabel("gizli tablo log kaybı")
ax[0].set_title("Hangi CV gizli tabloyu izliyor?")
ax[0].legend()
for a_ in (ax[0].xaxis, ax[0].yaxis):
    a_.set_major_formatter(matplotlib.ticker.FuncFormatter(virgul))
ax[1].plot(w, egri, color="#1a7f37")
ax[1].axhline(la, color="#1f5fbf", ls=":", label="yalnız LR (E6)")
ax[1].axhline(lb_, color="#c2571a", ls=":", label="yalnız GBM (E2)")
ax[1].set_xlabel("LR ağırlığı w")
ax[1].set_ylabel("OOF log kaybı")
ax[1].set_title("w·LR + (1−w)·GBM")
ax[1].legend()
for a_ in (ax[1].xaxis, ax[1].yaxis):
    a_.set_major_formatter(matplotlib.ticker.FuncFormatter(virgul))
fig.tight_layout()
fig.savefig(CIKTI / "0011_cv_tablo_topluluk.png", dpi=120)
plt.close(fig)

# ================================================================ 8. süre bütçesi (ölçüm)
print("\n== 8. Çıkarım süresi bütçesi ==")
m_gbm = gbm(31).fit(egitim[Z], egitim.y)
X_buyuk = pd.DataFrame(np.random.default_rng(TOHUM).normal(size=(200_000, 5)), columns=Z)
m_gbm.predict_proba(X_buyuk[:1000])        # ısınma
t0 = time.perf_counter()
m_gbm.predict_proba(X_buyuk)
t_satir = (time.perf_counter() - t0) / len(X_buyuk)
gizli_test, sinir_s = 5_000_000, 600
kestirim = gizli_test * t_satir
print(f"GBM tahmini: satır başına {t_satir*1e6:.2f} mikrosaniye; {gizli_test} satır için {kestirim:.1f} s "
      f"(örnek sınır {sinir_s} s, pay {sinir_s/kestirim:.1f} kat)")
denetle("ölçülen kestirim örnek sınırın yarısının altında", kestirim < sinir_s / 2)

print(f"\nSONUÇ: {sum(sonuclar)} / {len(sonuclar)} denetim geçti")
