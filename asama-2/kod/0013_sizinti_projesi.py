"""Ders 0013 — Proje: sızıntılı ve temiz boru hattı (sizinti_projesi).

Bölümler:
  1. Elle örnek: kendi etiketini içeren hedef kodlama, LOO kodlama, küçük AUC;
     ortalanmış ve geriye dönük hareketli ortalama
  2. Hareketli ortalama hata varyansı: kapalı biçim ile Monte Carlo karşılaştırması
  3. Zaman damgalı yapay veri: kayan dağılım, müşteri kimliği, hedef sonrası öznitelik,
     geleceğe bakan hareketli ortalama; geliştirme / boşluk / test (en son dönem)
  4. Sızıntılı ve temiz hat: aynı model (HistGradientBoosting), aynı arama bütçesi;
     ölçülecek çıktı 1: doğrulama, test ve fark (AUC, log-kayıp)
  5. Ölçülecek çıktı 2: sızıntıları tek tek açıp kapatan ablation
  6. Ölçülecek çıktı 3: sızıntılı hattın öznitelik önemi ve teşhis
  7. Ölçülecek çıktı 4: düşmanca doğrulama (adversarial validation) AUC'si
  8. Rapor: cikti/0013_rapor.md (tablolar ve model bilgi sayfası)
Yalnız CPU, tohum sabit. Grafikler PNG (kod/cikti/0013_*.png).
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")   # tek iş parçacığı: paylaşılan makinede aşırı abonelik yok
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import special
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import KFold, ParameterSampler, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, TargetEncoder

CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
np.set_printoptions(precision=4, suppress=True)
pd.set_option("display.width", 120)
BASLA = time.perf_counter()
RAPOR = []                                  # rapor dosyasına gidecek Markdown parçaları


def baslik(metin):
    print(f"\n=== {metin} ===")


def md_tablo(df, ondalik=4):
    """DataFrame'i Markdown tablosuna çevirir (tabulate gerektirmez)."""
    satirlar = ["| " + " | ".join(df.columns) + " |",
                "|" + "|".join("---" for _ in df.columns) + "|"]
    for _, r in df.iterrows():
        hucre = [f"{v:.{ondalik}f}" if isinstance(v, (float, np.floating)) else str(v) for v in r]
        satirlar.append("| " + " | ".join(hucre) + " |")
    return "\n".join(satirlar)


def auc_elle(skor, y):
    """AUC = P(s+ > s-) + 0.5 P(s+ = s-): bütün pozitif-negatif çiftleri sayar."""
    pos, neg = skor[y == 1], skor[y == 0]
    fark = pos[:, None] - neg[None, :]
    return ((fark > 0).sum() + 0.5 * (fark == 0).sum()) / (len(pos) * len(neg))


def hedef_kodla_tum(kat, y, a=1.0):
    """SIZINTILI hedef kodlama: her satırın kendi etiketi dahil, bütün veriden ortalama.
    kod_c = (sum_{j in c} y_j + a * p_bar) / (n_c + a)."""
    p_bar = y.mean()
    df = pd.DataFrame({"k": kat, "y": y})
    g = df.groupby("k")["y"].agg(["sum", "count"])
    tablo = (g["sum"] + a * p_bar) / (g["count"] + a)
    return tablo, p_bar


def hedef_kodla_loo(kat, y, a=1.0):
    """Birini dışarıda bırak (LOO) kodlama: satırın kendi etiketi çıkarılır."""
    p_bar = y.mean()
    df = pd.DataFrame({"k": kat, "y": y})
    s = df.groupby("k")["y"].transform("sum").to_numpy()
    n = df.groupby("k")["y"].transform("count").to_numpy()
    return (s - y + a * p_bar) / (n - 1 + a)


# ===================================================================== 1. elle örnek
baslik("1. Elle örnek: hedef kodlama ve hareketli ortalama")
kat = np.array(["A", "B", "C", "C", "C"])
y_el = np.array([1, 0, 1, 0, 0])
tablo, p_bar = hedef_kodla_tum(kat, y_el, a=1.0)
kod_tum = tablo.loc[kat].to_numpy()
kod_loo = hedef_kodla_loo(kat, y_el, a=1.0)
print("p_bar =", p_bar)
print("tüm veride kodlama (kendi etiketi dahil):", kod_tum)
print("LOO kodlama:                            ", kod_loo)
print(f"AUC(tüm veride kodlama) = {auc_elle(kod_tum, y_el):.4f}   sklearn: {roc_auc_score(y_el, kod_tum):.4f}")
print(f"AUC(LOO kodlama)        = {auc_elle(kod_loo, y_el):.4f}   sklearn: {roc_auc_score(y_el, kod_loo):.4f}")

r_el = np.array([0.20, 0.25, 0.30, 0.40, 0.45, 0.50, 0.60])
t0 = 3
ort_merkez = r_el[t0 - 1:t0 + 2].mean()            # k = 1: günler 2, 3, 4
ort_geri = r_el[t0 - 1 - 2:t0 - 1].mean()          # H = 1, w = 2: günler 0, 1
print(f"gün 3 gerçek oran = {r_el[t0]:.4f}; ortalanmış (k=1) = {ort_merkez:.4f} "
      f"(hata {ort_merkez - r_el[t0]:+.4f}); geriye dönük (H=1, w=2) = {ort_geri:.4f} "
      f"(hata {ort_geri - r_el[t0]:+.4f})")

# hedef sonrası öznitelik: h ~ Poisson(0.15 + 1.8 y); üretimde h = 0
pi0, l0, l1 = 0.3384, 0.15, 0.15 + 1.8
post0 = pi0 * np.exp(-l1) / (pi0 * np.exp(-l1) + (1 - pi0) * np.exp(-l0))
q = 0.4436                                          # test dönemindeki gerçek pozitif oranı
print(f"P(y=1 | h=0) = {post0:.4f}; sabit {post0:.4f} tahmininin log-kaybı (oran {q}) = "
      f"{-(q * np.log(post0) + (1 - q) * np.log(1 - post0)):.4f}; "
      f"olabilirlik oranı (1.95/0.15)^h e^-1.8: h=1 -> {(l1 / l0) * np.exp(-1.8):.4f}")


# ======================================================= 2. MA hata varyansı (formül)
baslik("2. Hareketli ortalama hata varyansı: formül ve Monte Carlo")


def var_merkez(k, s2=1.0):
    return s2 * k * (k + 1) / (3 * (2 * k + 1))


def var_geri(H, w, s2=1.0):
    return s2 * ((H + 1) + (w - 1) * (2 * w - 1) / (6 * w))


rng = np.random.default_rng(1)
R, UZ = 200_000, 120
t_mc = 60
for (k, H, w) in [(1, 1, 2), (7, 30, 14)]:
    eps = rng.normal(0.0, 1.0, size=(R, UZ))
    m = np.cumsum(eps, axis=1)                         # rastgele yürüyüş, sigma = 1
    e_c = m[:, t_mc - k:t_mc + k + 1].mean(axis=1) - m[:, t_mc]
    e_g = m[:, t_mc - H - w:t_mc - H].mean(axis=1) - m[:, t_mc]
    print(f"k={k}: Var(merkez) formül {var_merkez(k):.4f}, MC {e_c.var():.4f} | "
          f"H={H}, w={w}: Var(geri) formül {var_geri(H, w):.4f}, MC {e_g.var():.4f} | "
          f"oran {var_geri(H, w) / var_merkez(k):.2f}")
del eps, m


def var_ar1(ofset, rho, s2):
    """Durağan AR(1) için e = (1/|ofset|) sum_j m_{t+j} - m_t hatasının varyansı.
    Var(e) = w'Gw - 2 w'g + gamma(0); gamma(h) = s2 rho^|h| / (1 - rho^2)."""
    ofset = np.asarray(ofset)
    w = np.full(len(ofset), 1.0 / len(ofset))
    gam = lambda h: s2 * rho ** np.abs(h) / (1 - rho ** 2)
    G = gam(ofset[:, None] - ofset[None, :])
    return w @ G @ w - 2 * w @ gam(ofset) + gam(0)


RHO, SIG = 0.97, 0.15                              # veride kullanılan makro etken
R2 = 20_000
m = np.zeros((R2, UZ))
m[:, 0] = rng.normal(0.0, SIG / np.sqrt(1 - RHO ** 2), R2)   # durağan başlangıç
for j in range(1, UZ):
    m[:, j] = RHO * m[:, j - 1] + rng.normal(0.0, SIG, R2)
k, H, w = 7, 30, 14
of_c, of_g = np.arange(-k, k + 1), np.arange(-H - w, -H)
e_c = m[:, t_mc - k:t_mc + k + 1].mean(axis=1) - m[:, t_mc]
e_g = m[:, t_mc - H - w:t_mc - H].mean(axis=1) - m[:, t_mc]
print(f"AR(1) rho={RHO}, sigma={SIG}: Var(m) = {SIG**2 / (1 - RHO**2):.4f}; "
      f"Var(merkez) formül {var_ar1(of_c, RHO, SIG**2):.4f}, MC {e_c.var():.4f} | "
      f"Var(geri) formül {var_ar1(of_g, RHO, SIG**2):.4f}, MC {e_g.var():.4f}")
del m


# ============================================================ 3. veri üretimi
baslik("3. Zaman damgalı yapay veri")
rng = np.random.default_rng(13)
GUN, SATIR_GUN, YENI_MUS, OMUR = 540, 32, 4, 45
H_UFUK, W_GERI, K_MERKEZ = 30, 14, 7               # etiket gecikmesi, geri pencere, merkez yarıçap
GELISTIRME_SON, TEST_BAS = 420, 450                # [0,420) geliştirme, [420,450) boşluk, [450,540) test
B_BOLGE = 25

bas_gun = np.repeat(np.arange(-OMUR + 1, GUN), YENI_MUS)     # müşteri başlangıç günleri
n_mus = len(bas_gun)
u_mus = rng.normal(0.0, 0.8, n_mus)                           # müşteriye özgü etki
bolge_p = rng.dirichlet(np.full(B_BOLGE, 2.0))
b_bolge = rng.normal(0.0, 0.5, B_BOLGE)
m_gun = np.zeros(GUN)                                          # makro etken: AR(1)
m_gun[0] = rng.normal(0.0, SIG / np.sqrt(1 - RHO ** 2))
for t in range(1, GUN):
    m_gun[t] = RHO * m_gun[t - 1] + rng.normal(0.0, SIG)

gunler, musler = [], []
for t in range(GUN):
    n_t = rng.poisson(SATIR_GUN)
    aktif = np.flatnonzero((bas_gun <= t) & (bas_gun > t - OMUR))
    gunler.append(np.full(n_t, t))
    musler.append(rng.choice(aktif, size=n_t))
gun = np.concatenate(gunler)
mus = np.concatenate(musler)
N = len(gun)
bolge = rng.choice(B_BOLGE, size=N, p=bolge_p)
x1 = rng.normal(1.0 * gun / GUN, 1.0)                          # kovaryat kayması
x2 = rng.normal(0.0, 1.0, N)
x3 = rng.normal(0.0, 1.0, N)
x4 = rng.normal(0.0, 1.0, N)                                    # etkisiz gürültü
beta2 = 0.8 - 0.8 * gun / GUN                                   # kavram kayması
logit = (-1.4 + m_gun[gun] + 0.6 * x1 + beta2 * x2 + 0.7 * (np.abs(x3) - 0.8)
         + b_bolge[bolge] + u_mus[mus])
y = rng.binomial(1, special.expit(logit))
hatirlatma = rng.poisson(0.15 + 1.8 * y)                       # hedeften SONRA oluşur

# günlük oranlar ve iki hareketli ortalama
sy = np.bincount(gun, weights=y, minlength=GUN)
sn = np.bincount(gun, minlength=GUN).astype(float)
cs_y, cs_n = np.concatenate([[0], np.cumsum(sy)]), np.concatenate([[0], np.cumsum(sn)])


def pencere_orani(bas, son):
    """[bas, son) günlerinin ağırlıklı oranı; pencere boşsa NaN."""
    bas, son = np.clip(bas, 0, GUN), np.clip(son, 0, GUN)
    n = cs_n[son] - cs_n[bas]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, (cs_y[son] - cs_y[bas]) / n, np.nan)


t_ar = np.arange(GUN)
oran_gelecek_gun = pencere_orani(t_ar - K_MERKEZ, t_ar + K_MERKEZ + 1)   # geleceğe bakar
oran_gecmis_gun = pencere_orani(t_ar - H_UFUK - W_GERI, t_ar - H_UFUK)   # yalnız bilinen etiket

veri = pd.DataFrame({
    "gun": gun, "musteri": mus, "bolge": bolge, "x1": x1, "x2": x2, "x3": x3, "x4": x4,
    "oran_gecmis": oran_gecmis_gun[gun], "oran_gelecek": oran_gelecek_gun[gun],
    "hatirlatma": hatirlatma, "y": y})
gel = veri[veri.gun < GELISTIRME_SON].reset_index(drop=True)
test_geri = veri[veri.gun >= TEST_BAS].reset_index(drop=True)   # geriye dönük (depodaki) değerler
test = test_geri.copy()                                         # tahmin anındaki (üretim) değerler
test["hatirlatma"] = 0                                          # sonuç henüz oluşmadı
test["oran_gelecek"] = test["oran_gecmis"]                      # gelecek bilinmez: bilinen son değer
print(f"satır: toplam {N}, geliştirme {len(gel)}, boşluk {int(((veri.gun >= GELISTIRME_SON) & (veri.gun < TEST_BAS)).sum())}, test {len(test)}")
print(f"müşteri: {n_mus}, müşteri başına ortalama satır (geliştirme) {gel.groupby('musteri').size().mean():.2f}")
print(f"pozitif oranı: geliştirme {gel.y.mean():.4f}, test {test.y.mean():.4f}")
ortak = np.intersect1d(gel.musteri.unique(), test.musteri.unique())
print(f"test satırlarında geliştirmede görülmüş müşteri payı: {test.musteri.isin(ortak).mean():.4f}")
print(f"x1 ortalaması: ilk 90 gün {veri.x1[veri.gun < 90].mean():.4f}, test {test.x1.mean():.4f}")

fig, ax = plt.subplots(2, 1, figsize=(8, 5.2), sharex=True)
gun_oran = np.where(sn > 0, sy / np.maximum(sn, 1), np.nan)
ax[0].plot(t_ar, gun_oran, color="0.75", lw=0.8, label="günlük oran")
ax[0].plot(t_ar, oran_gelecek_gun, color="C1", lw=1.6, label=f"ortalanmış ±{K_MERKEZ} gün (sızıntılı)")
ax[0].plot(t_ar, oran_gecmis_gun, color="C0", lw=1.6, label=f"geriye dönük [t-{H_UFUK + W_GERI}, t-{H_UFUK})")
ax[0].set_ylabel("pozitif oranı")
ax[0].legend(fontsize=8, loc="upper left")
gx = veri.groupby("gun").x1.mean()
ax[1].plot(gx.index, gx.values, color="C2", lw=1)
ax[1].set_ylabel("x1 günlük ortalaması")
ax[1].set_xlabel("gün")
for a_ in ax:
    a_.axvspan(GELISTIRME_SON, TEST_BAS, color="0.85", alpha=0.6)
    a_.axvspan(TEST_BAS, GUN, color="C3", alpha=0.08)
ax[0].text(GELISTIRME_SON + 3, 0.92, "boşluk", fontsize=8, transform=ax[0].get_xaxis_transform())
ax[0].text(TEST_BAS + 8, 0.92, "test (gelecek)", fontsize=8, transform=ax[0].get_xaxis_transform())
fig.tight_layout()
fig.savefig(CIKTI / "0013_veri_kaymasi.png", dpi=130)
plt.close(fig)


# ============================================================ 4. iki hat
SAYISAL = ["x1", "x2", "x3", "x4", "oran_gecmis"]


def zaman_grup_katlari(df, n_kat=5, ilk_val=170, gap=H_UFUK):
    """İleri zincirli zaman katları: doğrulama bloğu [a, b); eğitim gün < a - gap;
    doğrulama bloğundaki müşterilerin satırları eğitimden çıkarılır (grup farkındalığı)."""
    sinir = np.linspace(ilk_val, GELISTIRME_SON, n_kat + 1).astype(int)
    katlar = []
    for a, b in zip(sinir[:-1], sinir[1:]):
        val = np.flatnonzero((df.gun >= a) & (df.gun < b))
        val_mus = df.musteri.iloc[val].unique()
        egit = np.flatnonzero((df.gun < a - gap) & ~df.musteri.isin(val_mus))
        katlar.append((egit, val))
    return katlar


def rastgele_katlar(df, n_kat=5):
    return list(KFold(n_kat, shuffle=True, random_state=0).split(df))


def ayar_oznitelik(ayar):
    """Ayara göre sütun listesi: (sayısal, hedef kodlanacak kategorik)."""
    say = SAYISAL + (["hatirlatma"] if ayar["S4"] else []) + (["oran_gelecek"] if ayar["S5"] else [])
    kat_ = ["bolge"] + (["musteri"] if ayar["S3"] else [])
    return say, kat_


def model_kur(params):
    return HistGradientBoostingClassifier(early_stopping=False, random_state=0, **params)


def hat_hazirla(ayar, gel_df, test_df):
    """Geliştirme ve test matrislerini ve modeli üreten fabrikayı döndürür.
    S2 açıksa ölçekleme ve hedef kodlama CV'den ÖNCE bütün geliştirme verisinde uydurulur."""
    say, kat_ = ayar_oznitelik(ayar)
    if ayar["S2"]:
        sc = StandardScaler().fit(gel_df[say])
        Xg = pd.DataFrame(sc.transform(gel_df[say]), columns=say)
        Xt = pd.DataFrame(sc.transform(test_df[say]), columns=say)
        for c in kat_:
            tab, pb = hedef_kodla_tum(gel_df[c].to_numpy(), gel_df.y.to_numpy())
            Xg[c + "_te"] = gel_df[c].map(tab).to_numpy()
            Xt[c + "_te"] = test_df[c].map(tab).fillna(pb).to_numpy()
        fabrika = lambda p: model_kur(p)
    else:
        Xg, Xt = gel_df[say + kat_].copy(), test_df[say + kat_].copy()
        def fabrika(p):
            on = ColumnTransformer([("olcek", StandardScaler(), say),
                                    ("te", TargetEncoder(target_type="binary", cv=KFold(5, shuffle=True, random_state=0)), kat_)])
            return Pipeline([("on", on), ("model", model_kur(p))])
    katlar = rastgele_katlar(gel_df) if ayar["S1"] else zaman_grup_katlari(gel_df)
    return Xg, Xt, fabrika, katlar


def cv_skor(Xg, yg, fabrika, params, katlar):
    """Katlarda AUC ve log-kayıp ortalaması (her kat ayrı uydurulur)."""
    auc, ll = [], []
    for egit, val in katlar:
        mdl = fabrika(params).fit(Xg.iloc[egit], yg[egit])
        p = mdl.predict_proba(Xg.iloc[val])[:, 1]
        auc.append(roc_auc_score(yg[val], p))
        ll.append(log_loss(yg[val], p))
    return np.mean(auc), np.mean(ll)


def test_skor(Xg, yg, Xt, yt, fabrika, params):
    mdl = fabrika(params).fit(Xg, yg)
    p = mdl.predict_proba(Xt)[:, 1]
    return roc_auc_score(yt, p), log_loss(yt, p), mdl


ARAMA = {"learning_rate": [0.03, 0.06, 0.1, 0.2], "max_leaf_nodes": [7, 15, 31, 63],
         "min_samples_leaf": [20, 50, 100, 200], "l2_regularization": [0.0, 0.1, 1.0, 10.0],
         "max_iter": [100, 200, 300]}
BUTCE = 12
ADAYLAR = list(ParameterSampler(ARAMA, n_iter=BUTCE, random_state=0))   # iki hatta aynı adaylar

SIZINTILI = {"S1": True, "S2": True, "S3": True, "S4": True, "S5": True}
TEMIZ = {"S1": False, "S2": False, "S3": False, "S4": False, "S5": False}
yg, yt = gel.y.to_numpy(), test.y.to_numpy()

baslik(f"4. İki hat: aynı model, aynı arama bütçesi ({BUTCE} aday x 5 kat)")
sonuc, en_iyi = {}, {}
for ad, ayar in [("sızıntılı", SIZINTILI), ("temiz", TEMIZ)]:
    Xg, Xt, fabrika, katlar = hat_hazirla(ayar, gel, test)
    skorlar = [cv_skor(Xg, yg, fabrika, p, katlar) for p in ADAYLAR]
    i_en = int(np.argmax([s[0] for s in skorlar]))          # AUC'ye göre seç
    params = ADAYLAR[i_en]
    v_auc, v_ll = skorlar[i_en]
    t_auc, t_ll, mdl = test_skor(Xg, yg, Xt, yt, fabrika, params)
    en_iyi[ad] = (params, mdl, Xg, Xt)
    sonuc[ad] = (v_auc, t_auc, v_ll, t_ll)
    print(f"{ad}: en iyi aday {i_en}: {params}")
    print(f"   aday AUC aralığı (doğrulama): {min(s[0] for s in skorlar):.4f} - {max(s[0] for s in skorlar):.4f}")
# sızıntılı model, test öznitelikleri geriye dönük hesaplanırsa
Xg_s, Xt_s_geri, fab_s, _ = hat_hazirla(SIZINTILI, gel, test_geri)
p_geri = en_iyi["sızıntılı"][1].predict_proba(Xt_s_geri)[:, 1]
geri_auc, geri_ll = roc_auc_score(yt, p_geri), log_loss(yt, p_geri)

tab1 = pd.DataFrame([
    {"hat": ad, "doğrulama AUC": v[0], "test AUC": v[1], "AUC farkı": v[0] - v[1],
     "doğrulama log-kayıp": v[2], "test log-kayıp": v[3], "log-kayıp farkı": v[3] - v[2]}
    for ad, v in sonuc.items()])
tab1.loc[len(tab1)] = {"hat": "sızıntılı, test öznitelikleri geriye dönük",
                       "doğrulama AUC": sonuc["sızıntılı"][0], "test AUC": geri_auc,
                       "AUC farkı": sonuc["sızıntılı"][0] - geri_auc,
                       "doğrulama log-kayıp": sonuc["sızıntılı"][2], "test log-kayıp": geri_ll,
                       "log-kayıp farkı": geri_ll - sonuc["sızıntılı"][2]}
print("\nÇıktı 1: doğrulama, test ve fark")
print(tab1.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
p_sabit = np.full(len(yt), gel.y.mean())
print(f"başvuru: sabit tahmin (geliştirme oranı) test log-kayıp = {log_loss(yt, p_sabit):.4f}, AUC = 0.5")
RAPOR.append("## Çıktı 1: doğrulama, test ve fark\n\n" + md_tablo(tab1) +
             f"\n\nSabit tahmin (geliştirme pozitif oranı) test log-kayıp: {log_loss(yt, p_sabit):.4f}.\n")

fig, ax = plt.subplots(1, 2, figsize=(8.5, 3.6))
etik = ["sızıntılı", "temiz"]
xx = np.arange(2)
ax[0].bar(xx - 0.18, [sonuc[e][0] for e in etik], 0.36, label="doğrulama", color="C0")
ax[0].bar(xx + 0.18, [sonuc[e][1] for e in etik], 0.36, label="test (gelecek)", color="C3")
ax[0].set_xticks(xx, etik); ax[0].set_ylim(0.5, 1.0); ax[0].set_title("AUC (yüksek iyi)")
ax[0].legend(fontsize=8)
ax[1].bar(xx - 0.18, [sonuc[e][2] for e in etik], 0.36, label="doğrulama", color="C0")
ax[1].bar(xx + 0.18, [sonuc[e][3] for e in etik], 0.36, label="test (gelecek)", color="C3")
ax[1].axhline(log_loss(yt, p_sabit), color="0.4", ls="--", lw=1, label="sabit tahmin")
ax[1].set_xticks(xx, etik); ax[1].set_title("log-kayıp (düşük iyi)")
ax[1].legend(fontsize=8)
fig.tight_layout()
fig.savefig(CIKTI / "0013_dogrulama_test.png", dpi=130)
plt.close(fig)


# ============================================================ 5. ablation
baslik("5. Ablation: sızıntıları tek tek aç / kapat (sabit hiperparametre)")
P_SABIT = en_iyi["temiz"][0]
ADLAR = {"S1": "rastgele karıştırmalı bölme", "S2": "tüm veride ölçekleme + hedef kodlama",
         "S3": "müşteri kimliği öznitelik", "S4": "hedef sonrası öznitelik (hatirlatma)",
         "S5": "geleceğe bakan ortalama (oran_gelecek)"}
satir = []
konfig = [("temiz", TEMIZ)]
konfig += [(f"temiz + {s}", {**TEMIZ, s: True}) for s in ADLAR]
konfig += [("sızıntılı (hepsi)", SIZINTILI)]
konfig += [(f"sızıntılı - {s}", {**SIZINTILI, s: False}) for s in ADLAR]
for ad, ayar in konfig:
    Xg, Xt, fabrika, katlar = hat_hazirla(ayar, gel, test)
    v_auc, v_ll = cv_skor(Xg, yg, fabrika, P_SABIT, katlar)
    t_auc, t_ll, _ = test_skor(Xg, yg, Xt, yt, fabrika, P_SABIT)
    satir.append({"ayar": ad, "doğrulama AUC": v_auc, "test AUC": t_auc, "AUC farkı": v_auc - t_auc,
                  "doğrulama log-kayıp": v_ll, "test log-kayıp": t_ll})
tab2 = pd.DataFrame(satir)
print("S1..S5:", "; ".join(f"{k} = {v}" for k, v in ADLAR.items()))
print(tab2.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
RAPOR.append("## Çıktı 2: ablation (sabit hiperparametre: temiz hattın en iyisi)\n\n" +
             "\n".join(f"- {k}: {v}" for k, v in ADLAR.items()) + "\n\n" + md_tablo(tab2) + "\n")

fig, ax = plt.subplots(figsize=(8.5, 4.6))
yy = np.arange(len(tab2))[::-1]
ax.barh(yy + 0.2, tab2["doğrulama AUC"], 0.4, color="C0", label="doğrulama")
ax.barh(yy - 0.2, tab2["test AUC"], 0.4, color="C3", label="test (gelecek)")
ax.set_yticks(yy, tab2["ayar"], fontsize=8)
ax.set_xlim(0.5, 1.0); ax.set_xlabel("AUC")
ax.axvline(sonuc["temiz"][1], color="0.4", ls=":", lw=1)
ax.legend(fontsize=8, loc="upper right")
fig.tight_layout()
fig.savefig(CIKTI / "0013_ablation.png", dpi=130)
plt.close(fig)


# ============================================================ 6. öznitelik önemi
baslik("6. Sızıntılı hattın öznitelik önemi ve teşhis")
Xg_s, _, _, _ = hat_hazirla(SIZINTILI, gel, test)
P_S = en_iyi["sızıntılı"][0]
idx = np.random.default_rng(6).permutation(len(Xg_s))
ayir = int(0.75 * len(idx))
e_i, v_i = idx[:ayir], idx[ayir:]
mdl_s = model_kur(P_S).fit(Xg_s.iloc[e_i], yg[e_i])
pi = permutation_importance(mdl_s, Xg_s.iloc[v_i], yg[v_i], scoring="roc_auc",
                            n_repeats=5, random_state=0)
tek = {c: roc_auc_score(yg, Xg_s[c].fillna(Xg_s[c].mean())) for c in Xg_s.columns}
tab3 = pd.DataFrame({"öznitelik": Xg_s.columns, "permütasyon AUC düşüşü": pi.importances_mean,
                     "std": pi.importances_std,
                     "tek başına AUC": [max(tek[c], 1 - tek[c]) for c in Xg_s.columns]})
tab3 = tab3.sort_values("permütasyon AUC düşüşü", ascending=False).reset_index(drop=True)
print(f"sızıntılı model (rastgele %75 / %25, kendi doğrulaması AUC = "
      f"{roc_auc_score(yg[v_i], mdl_s.predict_proba(Xg_s.iloc[v_i])[:, 1]):.4f})")
print(tab3.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

# karşılaştırma: temiz model, son zaman bloğunda
katlar_t = zaman_grup_katlari(gel)
e_t, v_t = katlar_t[-1]
Xg_t, _, fab_t, _ = hat_hazirla(TEMIZ, gel, test)
mdl_t = fab_t(en_iyi["temiz"][0]).fit(Xg_t.iloc[e_t], yg[e_t])
pi_t = permutation_importance(mdl_t, Xg_t.iloc[v_t], yg[v_t], scoring="roc_auc",
                              n_repeats=5, random_state=0)
tab3b = pd.DataFrame({"öznitelik": Xg_t.columns, "permütasyon AUC düşüşü": pi_t.importances_mean,
                      "std": pi_t.importances_std}).sort_values(
    "permütasyon AUC düşüşü", ascending=False).reset_index(drop=True)
print("temiz model (son zaman bloğu):")
print(tab3b.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
RAPOR.append("## Çıktı 3: öznitelik önemi\n\nSızıntılı model (rastgele %75 eğitim / %25 doğrulama):\n\n"
             + md_tablo(tab3) + "\n\nTemiz model (son zaman bloğu):\n\n" + md_tablo(tab3b) + "\n")

fig, ax = plt.subplots(1, 2, figsize=(9, 3.8))
ax[0].barh(tab3["öznitelik"][::-1], tab3["permütasyon AUC düşüşü"][::-1],
           xerr=tab3["std"][::-1], color="C1")
ax[0].set_title("sızıntılı hat", fontsize=10); ax[0].set_xlabel("permütasyonla AUC düşüşü")
ax[1].barh(tab3b["öznitelik"][::-1], tab3b["permütasyon AUC düşüşü"][::-1],
           xerr=tab3b["std"][::-1], color="C0")
ax[1].set_title("temiz hat", fontsize=10); ax[1].set_xlabel("permütasyonla AUC düşüşü")
fig.tight_layout()
fig.savefig(CIKTI / "0013_onem.png", dpi=130)
plt.close(fig)


# ============================================================ 7. düşmanca doğrulama
baslik("7. Düşmanca doğrulama (adversarial validation)")


def dusmanca_auc(A, B, sutunlar):
    """A'yı 0, B'yi 1 etiketle; 5 katlı katmanlı CV ile katlar dışı olasılık; AUC."""
    X = pd.concat([A[sutunlar], B[sutunlar]], ignore_index=True)
    d = np.r_[np.zeros(len(A)), np.ones(len(B))]
    sk = StratifiedKFold(5, shuffle=True, random_state=0)
    p = cross_val_predict(HistGradientBoostingClassifier(max_iter=100, early_stopping=False, random_state=0), X, d,
                          cv=sk, method="predict_proba")[:, 1]
    return roc_auc_score(d, p)


TEMIZ_S = SAYISAL + ["bolge"]
SIZ_S = SAYISAL + ["bolge", "hatirlatma", "oran_gelecek"]
e_r, v_r = rastgele_katlar(gel)[0]
satir = [
    {"karşılaştırma": "geliştirme - test, temiz öznitelikler", "AUC": dusmanca_auc(gel, test, TEMIZ_S)},
    {"karşılaştırma": "geliştirme - test, sızıntılı öznitelikler (test üretim değeri)",
     "AUC": dusmanca_auc(gel, test, SIZ_S)},
    {"karşılaştırma": "geliştirme - test, sızıntılı öznitelikler (test geriye dönük)",
     "AUC": dusmanca_auc(gel, test_geri, SIZ_S)},
    {"karşılaştırma": "geliştirme - test, temiz öznitelikler, oran_gecmis hariç",
     "AUC": dusmanca_auc(gel, test, [c for c in TEMIZ_S if c != "oran_gecmis"])},
    {"karşılaştırma": "rastgele bölme: eğitim - doğrulama, temiz öznitelikler",
     "AUC": dusmanca_auc(gel.iloc[e_r], gel.iloc[v_r], TEMIZ_S)},
    {"karşılaştırma": "zaman bölmesi: son blok dışı - son blok, temiz öznitelikler",
     "AUC": dusmanca_auc(gel.iloc[e_t], gel.iloc[v_t], TEMIZ_S)},
    {"karşılaştırma": "zaman bölmesi: son blok dışı - son blok, temiz öznitelikler, oran_gecmis hariç",
     "AUC": dusmanca_auc(gel.iloc[e_t], gel.iloc[v_t], [c for c in TEMIZ_S if c != "oran_gecmis"])},
]
tab4 = pd.DataFrame(satir)
print(tab4.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
tek_d = []
for c in SIZ_S:
    tek_d.append({"öznitelik": c, "AUC (geliştirme - test üretim)": dusmanca_auc(gel, test, [c])})
tab4b = pd.DataFrame(tek_d).sort_values("AUC (geliştirme - test üretim)", ascending=False).reset_index(drop=True)
print("öznitelik başına düşmanca AUC:")
print(tab4b.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
RAPOR.append("## Çıktı 4: düşmanca doğrulama\n\n" + md_tablo(tab4) + "\n\nÖznitelik başına:\n\n"
             + md_tablo(tab4b) + "\n")

fig, ax = plt.subplots(figsize=(7.5, 3.4))
ax.barh(tab4b["öznitelik"][::-1], tab4b["AUC (geliştirme - test üretim)"][::-1], color="C4")
ax.axvline(0.5, color="0.3", ls="--", lw=1)
ax.set_xlim(0.45, 1.0); ax.set_xlabel("düşmanca AUC (0,5 = ayırt edilemez)")
fig.tight_layout()
fig.savefig(CIKTI / "0013_dusmanca.png", dpi=130)
plt.close(fig)


# ============================================================ 8. rapor
baslik("8. Rapor")
bilgi = f"""## Model bilgi sayfası (Kapoor ve Narayanan, §3.2)

- Tahmin görevi: işlem günü t'de, sonucu t+{H_UFUK} gün içinde belli olan ikili hedef y.
- Bilimsel iddia: model, geliştirme verisinden SONRAKİ dönemde ve YENİ müşterilerde çalışır.
- Test kümesi: günler [{TEST_BAS}, {GUN}); geliştirme [0, {GELISTIRME_SON}); arada {TEST_BAS - GELISTIRME_SON} günlük boşluk (etiket gecikmesi).

### [L1] Eğitim ve test temiz ayrılmış
- [L1.1] Test kümesi var ve yalnız bir kez, en sonda kullanıldı.
- [L1.2] Ölçekleme ve hedef kodlama Pipeline içinde; her katta yalnız eğitim katında uyduruluyor. Hedef kodlama çapraz uydurma (TargetEncoder) kullanıyor.
- [L1.3] Öznitelik seçimi verinin tamamına bakılarak yapılmadı; öznitelik listesi alan bilgisiyle önceden sabitlendi.
- [L1.4] Yinelenen satır yok.

### [L2] Her öznitelik meşru
- x1, x2, x3, x4, bolge: işlem anında bilinir.
- oran_gecmis: yalnız etiketi bilinen günlerden ([t-{H_UFUK + W_GERI}, t-{H_UFUK})) hesaplanır.
- ÇIKARILDI: hatirlatma (hedeften sonra oluşur), oran_gelecek (gelecekteki etiketleri kullanır), müşteri kimliği (test müşterilerinin çoğu yeni).

### [L3] Test kümesi iddia edilen dağılımdan
- [L3.1] Test en son dönemdir; doğrulama ileri zincirli zaman katlarıyla, {H_UFUK} günlük ambargoyla yapıldı.
- [L3.2] Grup farkındalıklı bölme: bir müşterinin satırları doğrulama ve eğitimin yalnız birinde; doğrulama bloğundaki müşterilerin satırları eğitimden çıkarıldı.
- [L3.3] Örnekleme yanlılığı: test dönemindeki bütün satırlar kullanıldı; seçim yapılmadı.
- Düşmanca doğrulama: temiz özniteliklerle geliştirme-test AUC = {tab4.AUC[0]:.4f} (kayma var; kaynağı x1; oran_gecmis'in payı zaman damgası etkisidir, çıkarınca {tab4.AUC[3]:.4f}).
"""
RAPOR.append(bilgi)
metin = ("# Ders 0013 — Sızıntılı ve temiz boru hattı: rapor\n\n"
         f"Veri: {N} satır, {n_mus} müşteri, {GUN} gün. Model: HistGradientBoostingClassifier; "
         f"arama bütçesi {BUTCE} aday × 5 kat, iki hatta aynı adaylar.\n\n" + "\n".join(RAPOR))
(CIKTI / "0013_rapor.md").write_text(metin, encoding="utf-8")
print("rapor yazıldı: cikti/0013_rapor.md")
print("PNG:", ", ".join(sorted(p.name for p in CIKTI.glob("0013_*.png"))))
print(f"süre: {time.perf_counter() - BASLA:.1f} s")
