"""Ders 0008: deney sonuçlarının istatistiksel karşılaştırması.

Bölümler:
1. Elle örnek: 5 tohum, iki yöntem (Aşama 3, Ders 0030'daki özetle uyumlu sayılar)
2. Tek tohumun riski ve "en iyi tohum" yanlılığı (Monte Carlo)
3. Güven aralığı kapsama denetimi: t, z ve 5 tohum üzerinde bootstrap
4. Test örneklerini yeniden örnekleyen bootstrap (doğruluk), scipy ile karşılaştırma
5. Wilcoxon işaretli sıra testi: kesin dağılım ve scipy
6. Holm düzeltmesi: elle örnek, iki uygulama, aile boyu hata (FWER) benzetimi
7. Etki büyüklüğü: anlamlı ama önemsiz fark
8. Kaç tohum gerekir
9. mAP gibi küme düzeyi metrikte görüntü düzeyi bootstrap
10. İki model, 5 tohum: yapay sonuçlarla örnek rapor
Yalnız CPU; tohum sabit; birkaç saniyede biter.
"""
from itertools import product
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from sklearn.metrics import average_precision_score

CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
TOHUM = 0
virgul = lambda v, _: f"{v:g}".replace(".", ",").replace("-", "−")   # eksende ondalık virgül


def denetle(ad, kosul):
    print(f"  [{'GEÇTİ' if kosul else 'KALDI'}] {ad}")
    return kosul


# ================================================================ yardımcılar
def t_araligi(x, guven=0.95):
    """Ortalama, s, SE ve t dağılımıyla güven aralığı (Student, n-1 serbestlik)."""
    x = np.asarray(x, dtype=float)
    n = x.size
    ort = x.mean()
    s = x.std(ddof=1)                                   # örneklem standart sapması
    se = s / np.sqrt(n)                                 # ortalamanın standart hatası
    tk = stats.t.ppf(0.5 + guven / 2, df=n - 1)         # iki yanlı kritik değer
    return ort, s, se, tk, (ort - tk * se, ort + tk * se)


def bootstrap_yuzdelik(istatistik, n, B, rng, guven=0.95):
    """Yüzdelik bootstrap: n öğeli veriden B kez yerine koyarak n indis çek.
    istatistik(indisler) bir sayı döndürür. Aralık ve bütün bootstrap değerleri döner."""
    degerler = np.empty(B)
    for b in range(B):
        idx = rng.integers(0, n, size=n)                # yerine koyarak örnekleme
        degerler[b] = istatistik(idx)
    a = (1 - guven) / 2
    return np.quantile(degerler, [a, 1 - a]), degerler


def esli_t(a, b):
    """Eşli t testi: d = b - a; T = d_ort / (s_d / sqrt(n)), n-1 serbestlik."""
    d = np.asarray(b, float) - np.asarray(a, float)
    n = d.size
    t = d.mean() / (d.std(ddof=1) / np.sqrt(n))
    p = 2 * stats.t.sf(abs(t), df=n - 1)                # iki yanlı p
    return t, p


def wilcoxon_kesin(d):
    """Wilcoxon işaretli sıra testi, kesin p (bütün 2^n işaret ataması sayılır).
    Sıfır farklar atılır (scipy'nin zero_method='wilcox' kuralı); bağlara ortalama sıra verilir."""
    d = np.asarray(d, float)
    d = d[d != 0]
    n = d.size
    sira = stats.rankdata(np.abs(d))                    # bağlara ortalama sıra
    r_arti = sira[d > 0].sum()
    r_eksi = sira[d < 0].sum()
    T = min(r_arti, r_eksi)
    # H0 altında her işaret bağımsız ve yarı yarıya: 2^n eşit olasılıklı atama
    toplamlar = np.array([sira[np.array(s, bool)].sum() for s in product([0, 1], repeat=n)])
    orta = sira.sum() / 2
    p = np.mean(np.abs(toplamlar - orta) >= abs(r_arti - orta) - 1e-12)   # iki yanlı
    return r_arti, r_eksi, T, p


def holm(p, alfa=0.05):
    """Holm adım adım azalan düzeltme. Düzeltilmiş p ve ret kararları (girdi sırasıyla)."""
    p = np.asarray(p, float)
    m = p.size
    sira = np.argsort(p)
    carpan = m - np.arange(m)                           # m, m-1, ..., 1
    duz = np.minimum(1.0, np.maximum.accumulate(carpan * p[sira]))
    sonuc = np.empty(m)
    sonuc[sira] = duz
    return sonuc, sonuc <= alfa


def holm_dongu(p, alfa=0.05):
    """Holm'un tanımı: en küçük p'den başla, p_(i) <= alfa/(m-i+1) olduğu sürece reddet."""
    p = np.asarray(p, float)
    m = p.size
    ret = np.zeros(m, bool)
    for i, j in enumerate(np.argsort(p), start=1):
        if p[j] <= alfa / (m - i + 1):
            ret[j] = True
        else:
            break                                        # ilk kabulde dur
    return ret


def tohum_sayisi(s, h, guven=0.95, n_en_az=2):
    """Yarı genişlik t_{n-1} * s / sqrt(n) <= h olan en küçük n."""
    n = n_en_az
    while stats.t.ppf(0.5 + guven / 2, n - 1) * s / np.sqrt(n) > h:
        n += 1
    return n


def ap_hesapla(skor, dogru_mu, n_gt):
    """Tek sınıf AP (enterpolasyonsuz): sum_k (r_k - r_{k-1}) * p_k.
    skor: tespit skorları; dogru_mu: eşleştirmeden gelen TP bayrağı; n_gt: gerçek nesne sayısı."""
    sira = np.argsort(-skor, kind="stable")
    tp = np.cumsum(dogru_mu[sira])
    fp = np.cumsum(~dogru_mu[sira])
    kesinlik = tp / (tp + fp)
    duyarlilik = tp / n_gt
    onceki = np.concatenate([[0.0], duyarlilik[:-1]])
    return np.sum((duyarlilik - onceki) * kesinlik)


sonuclar = []
rng = np.random.default_rng(TOHUM)

# ---------------------------------------------------------------- 1
print("=== 1. Elle örnek: 5 tohum, iki yöntem ===")
A = np.array([91.2, 90.8, 91.6, 90.9, 91.5])
B = np.array([91.5, 91.1, 91.9, 91.3, 91.7])
for ad, x in (("A", A), ("B", B)):
    ort, s, se, tk, (alt, ust) = t_araligi(x)
    print(f"{ad}: ort={ort:.4f} s={s:.6f} SE={se:.6f} t_kritik={tk:.6f} "
          f"%95 GA=[{alt:.4f}, {ust:.4f}] yarı genişlik={tk * se:.6f}")
d = np.round(B - A, 10)                                  # kayan nokta gürültüsünü temizle
print("d = B - A:", d)
ort_d, s_d, se_d, tk, (alt_d, ust_d) = t_araligi(d)
print(f"d_ort={ort_d:.4f} s_d={s_d:.6f} SE_d={se_d:.6f} %95 GA=[{alt_d:.4f}, {ust_d:.4f}]")
t_el, p_el = esli_t(A, B)
t_sp, p_sp = stats.ttest_rel(B, A)
print(f"eşli t (elle): t={t_el:.4f} p={p_el:.6f} | scipy ttest_rel: t={t_sp:.4f} p={p_sp:.6f}")
sonuclar.append(denetle("eşli t, scipy ile aynı (|fark| < 1e-9)", abs(t_el - t_sp) < 1e-9 and abs(p_el - p_sp) < 1e-9))
sonuclar.append(denetle("eşli t = 9.4868 ± 0.0001 (elle hesap)", abs(t_el - 9.4868) < 1e-4))
w = stats.ttest_ind(B, A, equal_var=False)
se_w = np.sqrt(A.var(ddof=1) / 5 + B.var(ddof=1) / 5)
df_w = se_w ** 4 / ((A.var(ddof=1) / 5) ** 2 / 4 + (B.var(ddof=1) / 5) ** 2 / 4)
print(f"eşsiz (Welch): SE={se_w:.6f} t={w.statistic:.4f} df={df_w:.4f} p={w.pvalue:.4f}")
sonuclar.append(denetle("Welch df elle = scipy df", abs(df_w - w.df) < 1e-9))
kov = np.cov(A, B, ddof=1)[0, 1]
rho = np.corrcoef(A, B)[0, 1]
print(f"kov(A,B)={kov:.4f} rho={rho:.5f}; var(d)={d.var(ddof=1):.4f} = "
      f"{A.var(ddof=1):.4f} + {B.var(ddof=1):.4f} - 2*{kov:.4f}")
sonuclar.append(denetle("var(d) = var(A) + var(B) - 2 kov",
                        abs(d.var(ddof=1) - (A.var(ddof=1) + B.var(ddof=1) - 2 * kov)) < 1e-12))
dz = ort_d / s_d
print(f"etki büyüklüğü d_z = {dz:.4f}; t = d_z*sqrt(n) = {dz * np.sqrt(5):.4f}")
p_ust = np.mean(B > A)
print(f"P(B > A) eşli tohumlarda = {p_ust:.2f}")

# ---------------------------------------------------------------- 2
print("\n=== 2. Tek tohumun riski ===")
sigma, fark = 0.35, 0.3
tek = rng.normal(91.2, sigma, 200_000), rng.normal(91.2 + fark, sigma, 200_000)
mc = np.mean(tek[1] < tek[0])
analitik = stats.norm.cdf(-fark / (sigma * np.sqrt(2)))
print(f"tek tohum, B < A görünme olasılığı: analitik={analitik:.4f} Monte Carlo={mc:.4f}")
sonuclar.append(denetle("Monte Carlo analitikten 0.005'ten az sapar", abs(mc - analitik) < 0.005))
z5 = rng.normal(0, 1, (200_000, 5)).max(axis=1).mean()
print(f"5 tohumun en iyisi: E[max] = ort + {z5:.4f} sigma (kesin değer 1.1630)")
sonuclar.append(denetle("E[max of 5] = 1.163 ± 0.01", abs(z5 - 1.1630) < 0.01))
print(f"sigma=0.35 ile en iyi tohumu raporlamanın beklenen yanlılığı: +{z5 * sigma:.3f} puan")

# ---------------------------------------------------------------- 3
print("\n=== 3. Güven aralığı kapsama denetimi (n=5, normal veri) ===")
R = 20_000
X = rng.normal(0.0, 1.0, (R, 5))
m_ = X.mean(1)
se_ = X.std(1, ddof=1) / np.sqrt(5)
kap_t = np.mean(np.abs(m_) <= stats.t.ppf(0.975, 4) * se_)
kap_z = np.mean(np.abs(m_) <= 1.959964 * se_)
Rb, Bb = 4000, 1000
kap_b = 0
for r in range(Rb):
    orn = X[r][rng.integers(0, 5, (Bb, 5))].mean(1)
    alt, ust = np.quantile(orn, [0.025, 0.975])
    kap_b += alt <= 0.0 <= ust
kap_b /= Rb
print(f"kapsama: t aralığı={kap_t:.4f}  z aralığı (1.96)={kap_z:.4f}  5 tohumda bootstrap={kap_b:.4f}")
sonuclar.append(denetle("t aralığı kapsaması 0.94-0.96", 0.94 <= kap_t <= 0.96))
sonuclar.append(denetle("z aralığı kapsaması 0.90'ın altında", kap_z < 0.90))
sonuclar.append(denetle("5 tohumda bootstrap kapsaması 0.90'ın altında", kap_b < 0.90))

# ---------------------------------------------------------------- 4
print("\n=== 4. Test örneklerini yeniden örnekleyen bootstrap ===")
c_el = np.array([1, 1, 0, 1, 0])
el_idx = [np.array([0, 0, 2, 3, 4]), np.array([1, 3, 3, 3, 0]), np.array([2, 4, 4, 1, 2])]
print("elle örnek, 3 yeniden örnek:", [float(c_el[i].mean()) for i in el_idx])
N = 2000
c = rng.random(N) < 0.88                                 # tek modelin örnek başına doğruluğu
p_hat = c.mean()
(alt, ust), dagilim = bootstrap_yuzdelik(lambda i: c[i].mean(), N, 10_000, rng)
se_binom = np.sqrt(p_hat * (1 - p_hat) / N)
print(f"doğruluk={p_hat:.4f}; bootstrap %95=[{alt:.4f}, {ust:.4f}] genişlik={ust - alt:.4f}; "
      f"binom normal yaklaşımı genişlik={2 * 1.96 * se_binom:.4f}; bootstrap sd={dagilim.std():.5f} "
      f"binom SE={se_binom:.5f}")
sonuclar.append(denetle("bootstrap sd binom SE'den %5'ten az sapar", abs(dagilim.std() / se_binom - 1) < 0.05))
sp = stats.bootstrap((c.astype(float),), np.mean, n_resamples=10_000, method="percentile",
                     random_state=np.random.default_rng(1)).confidence_interval
print(f"scipy.stats.bootstrap (percentile): [{sp.low:.4f}, {sp.high:.4f}]")
sonuclar.append(denetle("uçlar scipy'den 0.003'ten az sapar",
                        abs(sp.low - alt) < 0.003 and abs(sp.high - ust) < 0.003))
print(f"tekil öğe oranı (ortalama, 2000 yeniden örnek): "
      f"{np.mean([np.unique(rng.integers(0, N, N)).size / N for _ in range(2000)]):.4f} (kuram 1-(1-1/N)^N={1 - (1 - 1 / N) ** N:.4f})")

# ---------------------------------------------------------------- 5
print("\n=== 5. Wilcoxon işaretli sıra testi ===")
r_arti, r_eksi, T, p_w = wilcoxon_kesin(d)
print(f"elle örnek: sıralar={stats.rankdata(np.abs(d))} R+={r_arti} R-={r_eksi} T={T} kesin p={p_w:.4f}")
sw = stats.wilcoxon(B, A)
sw_y = stats.wilcoxon(d)
print(f"scipy wilcoxon(B, A) ham fark: stat={sw.statistic} p={sw.pvalue:.4f}  | yuvarlanmış d: p={sw_y.pvalue:.4f}")
print("ham farkların kayan nokta değerleri:", [f"{x:.17g}" for x in (B - A)])
print("ham farklarla sıralar:", stats.rankdata(np.abs(B - A)), "| yuvarlanmış farklarla:", stats.rankdata(np.abs(d)))
sonuclar.append(denetle("kesin p = 2/32 = 0.0625", abs(p_w - 0.0625) < 1e-12))
for n_ in (5, 6, 8, 10):
    print(f"  n={n_}: en küçük iki yanlı p = 2/2^n = {2 / 2 ** n_:.5f}")
dw = rng.normal(0.4, 1.0, 12)                            # bağsız, sıfırsız sürekli farklar
_, _, Tw, pw_el = wilcoxon_kesin(dw)
sw2 = stats.wilcoxon(dw, method="exact")
print(f"bağsız 12 fark: elle T={Tw} p={pw_el:.6f} | scipy exact T={sw2.statistic} p={sw2.pvalue:.6f}")
sonuclar.append(denetle("bağsız veride kesin p scipy exact ile aynı", abs(pw_el - sw2.pvalue) < 1e-12 and Tw == sw2.statistic))
n_ = 12
print(f"normal yaklaşım: E[R+]={n_ * (n_ + 1) / 4} Var={n_ * (n_ + 1) * (2 * n_ + 1) / 24}")

# ---------------------------------------------------------------- 6
print("\n=== 6. Holm düzeltmesi ===")
p_el4 = np.array([0.020, 0.004, 0.300, 0.015])
duz, ret = holm(p_el4)
print("p          :", p_el4)
print("Holm düz. p:", np.round(duz, 4), "ret:", ret)
print("Bonferroni :", np.minimum(1, 4 * p_el4), "ret:", 4 * p_el4 <= 0.05)
sonuclar.append(denetle("Holm iki uygulama aynı karar", np.array_equal(ret, holm_dongu(p_el4))))
uyum = all(np.array_equal(holm(q)[1], holm_dongu(q)) for q in rng.random((5000, 6)) ** 3)
sonuclar.append(denetle("5000 rastgele p kümesinde iki uygulama aynı", uyum))
R, m = 20_000, 5
D = rng.normal(0, 1, (R, m, 5))                          # 5 karşılaştırma, hepsinde H0 doğru, n=5 tohum
pler = stats.ttest_1samp(D, 0.0, axis=2).pvalue
fwer_ham = np.mean((pler <= 0.05).any(1))
fwer_holm = np.mean([holm(q)[1].any() for q in pler])
print(f"FWER (m=5, hepsi H0): düzeltmesiz={fwer_ham:.4f} (kuram {1 - 0.95 ** 5:.4f}), Holm={fwer_holm:.4f}")
sonuclar.append(denetle("Holm FWER <= 0.05 + 0.005", fwer_holm <= 0.055))
sonuclar.append(denetle("düzeltmesiz FWER 0.226 ± 0.01", abs(fwer_ham - (1 - 0.95 ** 5)) < 0.01))

# ---------------------------------------------------------------- 7
print("\n=== 7. Anlamlı ama önemsiz ===")
for n_ in (5, 50, 500):
    dd = rng.normal(0.05, 0.15, n_)                      # gerçek fark 0.05 puan, fark sd 0.15
    t_, p_ = stats.ttest_1samp(dd, 0.0)
    print(f"n={n_:4d}: d_ort={dd.mean():.4f} d_z={dd.mean() / dd.std(ddof=1):.3f} t={t_:.3f} p={p_:.2e}")

# ---------------------------------------------------------------- 8
print("\n=== 8. Kaç tohum gerekir ===")
for s_, h_ in ((0.35, 0.3), (0.35, 0.2), (0.35, 0.1), (0.0707, 0.1)):
    n_t = tohum_sayisi(s_, h_)
    n_z = int(np.ceil((1.959964 * s_ / h_) ** 2))
    print(f"s={s_}, hedef yarı genişlik h={h_}: t ile n={n_t} "
          f"(yarı genişlik {stats.t.ppf(0.975, n_t - 1) * s_ / np.sqrt(n_t):.4f}); z yaklaşımı n={n_z}")
n02 = tohum_sayisi(0.35, 0.2)
sonuclar.append(denetle("s=0.35, h=0.2 için n=15", n02 == 15))
fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=120)
nn = np.arange(2, 31)
ax.plot(nn, stats.t.ppf(0.975, nn - 1) * 0.35 / np.sqrt(nn), "o-", ms=3, label="t ile yarı genişlik (s = 0,35)")
ax.plot(nn, 1.96 * 0.35 / np.sqrt(nn), "--", label="z = 1,96 ile (iyimser)")
ax.axhline(0.2, color="gray", lw=0.8)
ax.axvline(n02, color="gray", lw=0.8, ls=":")
ax.annotate(f"h = 0,2 → n = {n02}", (n02, 0.2), xytext=(n02 + 2, 0.45))
ax.set_ylim(0, 1.2)
ax.yaxis.set_major_formatter(virgul)
ax.set_xlabel("tohum sayısı n")
ax.set_ylabel("%95 GA yarı genişliği (puan)")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(CIKTI / "0008_tohum_sayisi.png")
plt.close(fig)

# ---------------------------------------------------------------- 9
print("\n=== 9. mAP: görüntü düzeyi bootstrap ===")


def dedektor_uret(n_goruntu, p_bul, ort_yanlis, rng):
    """Her görüntü için (skorlar, TP bayrakları, GT sayısı). Eşleştirme görüntü içinde yapılmış sayılır."""
    goruntuler = []
    for _ in range(n_goruntu):
        n_gt = rng.integers(0, 5)
        bulunan = rng.random(n_gt) < p_bul
        s_tp = rng.beta(5, 2, bulunan.sum())
        n_fp = rng.poisson(ort_yanlis)
        s_fp = rng.beta(2, 5, n_fp)
        goruntuler.append((np.concatenate([s_tp, s_fp]),
                           np.concatenate([np.ones(s_tp.size, bool), np.zeros(n_fp, bool)]), n_gt))
    return goruntuler


def ap_kume(goruntuler, idx):
    skor = np.concatenate([goruntuler[i][0] for i in idx])
    tp = np.concatenate([goruntuler[i][1] for i in idx])
    n_gt = sum(goruntuler[i][2] for i in idx)
    return ap_hesapla(skor, tp, n_gt)


tam = dedektor_uret(300, 1.0, 1.0, np.random.default_rng(5))   # her GT bulundu: sklearn ile aynı olmalı
sk = np.concatenate([g[0] for g in tam]); tb = np.concatenate([g[1] for g in tam])
ap_el, ap_sk = ap_kume(tam, range(len(tam))), average_precision_score(tb, sk)
print(f"bütün GT bulunduğunda: elle AP={ap_el:.6f} sklearn={ap_sk:.6f}")
sonuclar.append(denetle("AP, sklearn ile aynı (|fark| < 1e-12)", abs(ap_el - ap_sk) < 1e-12))
G = 500
rng_g = np.random.default_rng(7)
det1 = dedektor_uret(G, 0.80, 1.0, rng_g)
# ikinci dedektör aynı görüntülerde: aynı GT sayısı, biraz daha iyi bulma
det2 = []
for (s, t, n_gt) in det1:
    bulunan = rng_g.random(n_gt) < 0.84
    s_tp = rng_g.beta(5, 2, bulunan.sum()); n_fp = rng_g.poisson(1.0); s_fp = rng_g.beta(2, 5, n_fp)
    det2.append((np.concatenate([s_tp, s_fp]), np.concatenate([np.ones(s_tp.size, bool), np.zeros(n_fp, bool)]), n_gt))
ap1, ap2 = ap_kume(det1, range(G)), ap_kume(det2, range(G))
goruntu_ap = [ap_hesapla(s, t, n) for s, t, n in det1 if n > 0 and s.size > 0]
print(f"AP1={ap1:.4f} AP2={ap2:.4f} fark={ap2 - ap1:.4f}; görüntü başına AP ortalaması (yanlış)={np.mean(goruntu_ap):.4f}")
Bm = 2000
deg1, degf = np.empty(Bm), np.empty(Bm)
for b in range(Bm):
    idx = rng.integers(0, G, G)                          # görüntüleri yerine koyarak çek
    deg1[b] = ap_kume(det1, idx)
    degf[b] = ap_kume(det2, idx) - deg1[b]               # aynı görüntüler: eşli
ga1 = np.quantile(deg1, [0.025, 0.975]); gaf = np.quantile(degf, [0.025, 0.975])
print(f"AP1 %95 GA=[{ga1[0]:.4f}, {ga1[1]:.4f}]  fark %95 GA (eşli)=[{gaf[0]:.4f}, {gaf[1]:.4f}]")
sonuclar.append(denetle("AP1 aralığı nokta tahmini içerir", ga1[0] <= ap1 <= ga1[1]))

# ---------------------------------------------------------------- 10
print("\n=== 10. İki model, 5 tohum: örnek rapor ===")
rng_r = np.random.default_rng(42)
N, K = 2000, 5
zorluk = rng_r.normal(0, 1, N)                           # örnek zorluğu: iki modelde ortak
tohum_ortak = rng_r.normal(0, 1, K)                      # aynı tohum: aynı veri sırası ve artırma
U = rng_r.random((K, N))                                 # aynı tohumun rastgele sayıları iki modelde ortak


def model_dogruluklari(mu, rng_):
    """K x N doğru/yanlış matrisi. Aynı tohumda rastgelelik ortak (eşleme anlamlı olsun)."""
    tohum = 0.06 * (0.8 * tohum_ortak + 0.6 * rng_.normal(0, 1, K))
    logit = mu + tohum[:, None] - 4.0 * zorluk[None, :]
    olasilik = 1 / (1 + np.exp(-logit))
    return U < olasilik


CA = model_dogruluklari(5.00, rng_r)
CB = model_dogruluklari(5.15, rng_r)
accA, accB = 100 * CA.mean(1), 100 * CB.mean(1)
print("A (tohum başına %):", np.round(accA, 2))
print("B (tohum başına %):", np.round(accB, 2))
for ad, x in (("A", accA), ("B", accB)):
    o, s, se, tk, (al, us) = t_araligi(x)
    print(f"{ad}: {o:.2f} ± {tk * se:.2f} (%95 t-GA, n=5 tohum; s={s:.2f})")
dR = accB - accA
o, s, se, tk, (al, us) = t_araligi(dR)
tR, pR = stats.ttest_rel(accB, accA)
wR = wilcoxon_kesin(np.round(dR, 10))
print(f"fark B-A: {o:.2f} ± {tk * se:.2f} [{al:.2f}, {us:.2f}]; eşli t={tR:.3f} p={pR:.4f}; "
      f"Wilcoxon R+={wR[0]} R-={wR[1]} p={wR[3]:.4f}; d_z={o / s:.2f}; P(B>A)={np.mean(dR > 0):.2f}")
Bt = 5000
deg = np.empty(Bt)
degsiz = np.empty(Bt)
for b in range(Bt):
    idx = rng_r.integers(0, N, N)
    deg[b] = 100 * (CB[:, idx].mean() - CA[:, idx].mean())          # eşli: aynı test örnekleri
    idx2 = rng_r.integers(0, N, N)
    degsiz[b] = 100 * (CB[:, idx2].mean() - CA[:, idx].mean())      # eşsiz: bağımsız indisler (yanlış)
gaE = np.quantile(deg, [0.025, 0.975]); gaS = np.quantile(degsiz, [0.025, 0.975])
print(f"test örneği bootstrap'ı, fark (5 tohum ortalaması): eşli [{gaE[0]:.2f}, {gaE[1]:.2f}] "
      f"genişlik {gaE[1] - gaE[0]:.2f}; eşsiz [{gaS[0]:.2f}, {gaS[1]:.2f}] genişlik {gaS[1] - gaS[0]:.2f}")
sonuclar.append(denetle("eşli bootstrap aralığı eşsizden dar", (gaE[1] - gaE[0]) < (gaS[1] - gaS[0])))
# ablation: üç ek değişken A ile karşılaştırılır; dört p-değerine Holm
varyant = {"B": accB}
for ad, mu in (("C", 5.00), ("D", 5.05), ("E", 4.98)):
    varyant[ad] = 100 * model_dogruluklari(mu, rng_r).mean(1)
p_v = np.array([stats.ttest_rel(v, accA).pvalue for v in varyant.values()])
duz_v, ret_v = holm(p_v)
for (ad, v), p_, q_, r_ in zip(varyant.items(), p_v, duz_v, ret_v):
    print(f"  {ad} - A: fark={np.mean(v - accA):+.2f} p={p_:.4f} Holm p={q_:.4f} {'ret' if r_ else 'kabul'}")
print("\nRAPOR SATIRI:")
oA = t_araligi(accA); oB = t_araligi(accB)
print(f"A: {oA[0]:.2f} ± {oA[3] * oA[2]:.2f} | B: {oB[0]:.2f} ± {oB[3] * oB[2]:.2f} | "
      f"B-A: {o:+.2f} [{al:.2f}, {us:.2f}] (%95 t-GA, n=5 eşli tohum, eşli t testi p={pR:.3f}, "
      f"Holm düzeltmeli p={duz_v[0]:.3f}, m=4)")

fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=120)
kutular = np.linspace(min(degsiz.min(), deg.min()), max(degsiz.max(), deg.max()), 121)   # iki histogramda aynı kutular
ax.hist(degsiz, bins=kutular, alpha=0.5, density=True, label="eşsiz (bağımsız indis)")
ax.hist(deg, bins=kutular, alpha=0.7, density=True, label="eşli (aynı indis)")
for x in gaE:
    ax.axvline(x, color="C1", lw=1)
for x in gaS:
    ax.axvline(x, color="C0", lw=1, ls="--")
ax.axvline(0, color="k", lw=0.8)
ax.xaxis.set_major_formatter(virgul)
ax.yaxis.set_major_formatter(virgul)
ax.set_xlabel("B − A doğruluk farkı (puan), 5 tohum ortalaması")
ax.set_ylabel("yoğunluk")
ax.legend()
fig.tight_layout()
fig.savefig(CIKTI / "0008_bootstrap_fark.png")
plt.close(fig)

print(f"\nSONUÇ: {sum(sonuclar)} / {len(sonuclar)} denetim geçti")
