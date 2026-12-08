"""Ders 0002 — VAE: ELBO türetmesi.

Model (1B doğrusal Gauss gizil model):
    z ~ N(0, 1),   x | z ~ N(w z + b, s2x)
Bu modelde ln p(x) ve sonsal p(z|x) kapalı biçimdedir; ELBO ve IWAE onlarla karşılaştırılır.

Bölümler:
  1. Elle örnek: x = 1, w = 2, b = 0, s2x = 1; sonsal, ln p(x), üç q için ELBO ve boşluk
  2. Neden hesaplanamaz: 1B'de sayısal integral; d boyutta önselden örneklemenin çöküşü
  3. ELBO özdeşlikleri: ln p = ELBO + KL(q || sonsal); iki biçimin eşitliği; Monte Carlo ELBO
  4. IWAE: K arttıkça sınır sıkılaşır; K * boşluk -> Var(r) / 2
  5. Amortize çıkarım: örnek başına eniyileme, iki kodlayıcı, amortizasyon boşluğu
  6. EM: E adımında ELBO sıkı, ln p hiç azalmaz; sabit kötü q ile theta yönü
  7. Bit/boyut: ayrık olasılık, kuantalama çözme (dequantization) sınırı, ELBO ve IWAE sınırları
Yalnız CPU, 15-30 saniye. Tohum sabit.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np
from scipy import integrate, optimize, stats
from scipy.special import logsumexp

CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
rng = np.random.default_rng(0)             # tohum sabit
LN2PI = np.log(2 * np.pi)


def virgul(x):
    """Şekil etiketi için ondalık virgül: 0.05 -> '0,05'."""
    return str(x).replace(".", ",")


VIRGUL = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))   # eksen sayılarında ondalık virgül


def esik(ad, deger, sinir):
    """Bir doğrulama satırı yazar: değer sınırın altındaysa TAMAM, değilse HATA."""
    durum = "TAMAM" if deger < sinir else "HATA"
    print(f"  {ad:<52s} {deger:.2e}  (< {sinir:.2g})  {durum}")
    assert deger < sinir, ad


def ln_normal(x, m, v):
    """ln N(x; m, v); v varyanstır."""
    return -0.5 * (LN2PI + np.log(v) + (x - m) ** 2 / v)


def ln_px(x, w, b, s2x):
    """Kapalı biçim: p(x) = N(x; b, w^2 + s2x)."""
    return ln_normal(x, b, w ** 2 + s2x)


def sonsal(x, w, b, s2x):
    """Kapalı biçim sonsal p(z|x) = N(mu, v): kesinlik 1 + w^2/s2x, ortalama v w (x - b) / s2x."""
    v = 1.0 / (1.0 + w ** 2 / s2x)
    mu = v * w * (x - b) / s2x
    return mu, v


def yeniden_kurma(x, m, s2, w, b, s2x):
    """E_q[ln p(x|z)], q = N(m, s2): E[(x - b - w z)^2] = (x - b - w m)^2 + w^2 s2."""
    return -0.5 * (LN2PI + np.log(s2x)) - ((x - b - w * m) ** 2 + w ** 2 * s2) / (2 * s2x)


def kl_gauss(m1, v1, m2, v2):
    """KL(N(m1, v1) || N(m2, v2)), 1B kapalı biçim."""
    return 0.5 * (v1 / v2 + (m1 - m2) ** 2 / v2 - 1.0 + np.log(v2 / v1))


def elbo(x, m, s2, w, b, s2x):
    """Biçim 1: yeniden kurma - KL(q || önsel)."""
    return yeniden_kurma(x, m, s2, w, b, s2x) - kl_gauss(m, s2, 0.0, 1.0)


def enerji(x, m, s2, w, b, s2x):
    """E_q[ln p(x, z)] = E_q[ln p(x|z)] + E_q[ln p(z)];  E_q[z^2] = m^2 + s2."""
    return yeniden_kurma(x, m, s2, w, b, s2x) - 0.5 * (LN2PI + m ** 2 + s2)


def entropi(s2):
    """H(N(m, s2)) = 0.5 ln(2 pi e s2)."""
    return 0.5 * (LN2PI + 1.0 + np.log(s2))


def log_agirlik(x, z, m, s2, w, b, s2x):
    """ln ω = ln p(x|z) + ln p(z) - ln q(z)."""
    return ln_normal(x, w * z + b, s2x) + ln_normal(z, 0.0, 1.0) - ln_normal(z, m, s2)


def iwae(x, m, s2, w, b, s2x, K, R, parca=20000):
    """R bağımsız L_K tahmini: ln (1/K) sum_k ω_k. Bellek için R parça parça işlenir."""
    sonuc = []
    for bas in range(0, R, parca):
        r = min(parca, R - bas)
        z = m + np.sqrt(s2) * rng.standard_normal((r, K))
        lw = log_agirlik(x, z, m, s2, w, b, s2x)
        sonuc.append(logsumexp(lw, axis=1) - np.log(K))
    return np.concatenate(sonuc)


def r2_beklenen(mu, v, m, S):
    """E_q[r^2], r = sonsal(z)/q(z) = ω/p(x); sonsal N(mu, v), q N(m, S); 2S > v gerekir."""
    return S / np.sqrt(v * (2 * S - v)) * np.exp((mu - m) ** 2 / (2 * S - v))


# ---------------------------------------------------------------- 1. Elle örnek
print("1. Elle örnek: x = 1, w = 2, b = 0, s2x = 1")
x0, w0, b0, s0 = 1.0, 2.0, 0.0, 1.0
mu0, v0 = sonsal(x0, w0, b0, s0)
lp0 = ln_px(x0, w0, b0, s0)
print(f"  sonsal: ortalama {mu0:.6f}, varyans {v0:.6f}")
print(f"  ln p(x) = ln N(1; 0, 5) = {lp0:.6f}")
qlar = {"q1 = önsel N(0, 1)": (0.0, 1.0), "q2 = N(0.5, 0.25)": (0.5, 0.25),
        "q3 = sonsal N(0.4, 0.2)": (mu0, v0)}
print(f"  {'q':<24s} {'yen.kurma':>10s} {'KL(q||p(z))':>12s} {'ELBO':>10s} {'boşluk':>10s} {'KL(q||sonsal)':>14s}")
for ad, (m, s2) in qlar.items():
    yk = yeniden_kurma(x0, m, s2, w0, b0, s0)
    kl = kl_gauss(m, s2, 0.0, 1.0)
    el = yk - kl
    kls = kl_gauss(m, s2, mu0, v0)
    print(f"  {ad:<24s} {yk:10.6f} {kl:12.6f} {el:10.6f} {lp0 - el:10.6f} {kls:14.6f}")
    esik("  |boşluk - KL(q||sonsal)|", abs(lp0 - el - kls), 1e-12)
m2, s22 = 0.5, 0.25
print(f"  q2 enerji E_q[ln p(x,z)] = {enerji(x0, m2, s22, w0, b0, s0):.6f}, "
      f"entropi H(q2) = {entropi(s22):.6f}, toplam = {enerji(x0, m2, s22, w0, b0, s0) + entropi(s22):.6f}")
for ad, (m, s2) in list(qlar.items())[:2]:
    er2 = r2_beklenen(mu0, v0, m, s2)
    print(f"  {ad:<24s} E[r^2] = {er2:.6f}, Var(r) = {er2 - 1:.6f}, Var(r)/2 = {(er2 - 1) / 2:.6f}")

# ---------------------------------------------------------------- 2. Neden hesaplanamaz
print("\n2. ln p(x): 1B'de sayısal integral, d boyutta önselden örnekleme")
deger, hata = integrate.quad(lambda z: np.exp(ln_normal(x0, w0 * z + b0, s0) + ln_normal(z, 0, 1)),
                             -np.inf, np.inf, epsabs=1e-14, epsrel=1e-12)
print(f"  quad ile ln p(x) = {np.log(deger):.12f}, kapalı biçim = {lp0:.12f}")
esik("|quad - kapalı biçim|", abs(np.log(deger) - lp0), 1e-10)
# d boyutlu model: z ~ N(0, I_d), x | z ~ N(2 z, 0.25 I_d); boyutlar bağımsız, ln p(x) kapalı
s2d, N_ornek = 0.25, 10000
print(f"  d boyut, {N_ornek} önsel örneği: p_hat(x) = (1/N) sum_n p(x | z_n)")
print(f"  {'d':>4s} {'ln p(x)':>10s} {'ln p_hat':>10s} {'fark':>9s} {'ESS':>9s}")
for d in [1, 2, 5, 10, 20, 50]:
    z_gercek = rng.standard_normal(d)
    xd = 2 * z_gercek + np.sqrt(s2d) * rng.standard_normal(d)
    lp_d = ln_normal(xd, 0.0, 4 + s2d).sum()
    zs = rng.standard_normal((N_ornek, d))
    lw = ln_normal(xd, 2 * zs, s2d).sum(axis=1)          # ln p(x | z_n)
    lp_hat = logsumexp(lw) - np.log(N_ornek)
    ess = np.exp(2 * logsumexp(lw) - logsumexp(2 * lw))  # etkin örnek sayısı
    print(f"  {d:4d} {lp_d:10.3f} {lp_hat:10.3f} {lp_hat - lp_d:9.3f} {ess:9.1f}")

# ---------------------------------------------------------------- 3. ELBO özdeşlikleri
print("\n3. ELBO özdeşlikleri (1000 rastgele model, x ve q)")
n = 1000
X = rng.normal(0, 3, n); W = rng.normal(0, 2, n); B = rng.normal(0, 1, n)
S2X = np.exp(rng.normal(0, 1, n)); M = rng.normal(0, 2, n); S2 = np.exp(rng.normal(0, 1, n))
MU, V = sonsal(X, W, B, S2X)
EL = elbo(X, M, S2, W, B, S2X)
LP = ln_px(X, W, B, S2X)
esik("max |ln p - (ELBO + KL(q||sonsal))|", np.max(np.abs(LP - EL - kl_gauss(M, S2, MU, V))), 1e-10)
esik("max |(yen.kurma - KL) - (enerji + entropi)|",
     np.max(np.abs(EL - enerji(X, M, S2, W, B, S2X) - entropi(S2))), 1e-10)
print(f"  min (ln p - ELBO) = {np.min(LP - EL):.3e}  (>= 0 olmalı)")
assert np.min(LP - EL) >= 0
esik("ELBO, q = sonsal iken: max |ln p - ELBO|", np.max(np.abs(LP - elbo(X, MU, V, W, B, S2X))), 1e-10)
z = m2 + np.sqrt(s22) * rng.standard_normal(1_000_000)
tek = log_agirlik(x0, z, m2, s22, w0, b0, s0)              # tek örnekli ELBO tahminleri
se = tek.std() / np.sqrt(tek.size)
el2 = elbo(x0, m2, s22, w0, b0, s0)
print(f"  q2 için Monte Carlo ELBO (10^6 örnek) = {tek.mean():.6f} +- {se:.6f}, kapalı = {el2:.6f}")
esik("|MC - kapalı| / SE", abs(tek.mean() - el2) / se, 4.0)

# ---------------------------------------------------------------- 4. IWAE
print("\n4. IWAE: L_K = E[ln (1/K) sum omega_k], R = 200 000 tekrar")
Ks = [1, 2, 5, 10, 20, 50, 100]
R = 200_000
iwae_sonuc = {}
for ad, (m, s2) in qlar.items():
    print(f"  {ad}")
    var_r = r2_beklenen(mu0, v0, m, s2) - 1 if s2 != v0 else 0.0
    ortalar, hatalar = [], []
    for K in Ks:
        L = iwae(x0, m, s2, w0, b0, s0, K, R)
        ort, se = L.mean(), L.std() / np.sqrt(R)
        ortalar.append(ort); hatalar.append(se)
        print(f"    K = {K:4d}: L_K = {ort:.6f} +- {se:.6f}, boşluk = {lp0 - ort:.6f}, "
              f"K*boşluk = {K * (lp0 - ort):.5f}  (Var(r)/2 = {var_r / 2:.5f})")
    ortalar, hatalar = np.array(ortalar), np.array(hatalar)
    iwae_sonuc[ad] = (ortalar, hatalar)
    if s2 == v0:
        esik("q = sonsal: max |L_K - ln p|", np.max(np.abs(ortalar - lp0)), 1e-12)
    else:
        dusus = np.max((ortalar[:-1] - ortalar[1:]) / np.hypot(hatalar[:-1], hatalar[1:]))
        print(f"    en büyük ardışık düşüş / SE = {dusus:.2f}  (L_K artmalı; < 3 olmalı)")
        assert dusus < 3
        esik("L_1'in kapalı ELBO'dan farkı / SE", abs(ortalar[0] - elbo(x0, m, s2, w0, b0, s0)) / hatalar[0], 4.0)
        esik("K = 100: |K*boşluk - Var(r)/2| / (Var(r)/2)", abs(100 * (lp0 - ortalar[-1]) - var_r / 2) / (var_r / 2), 0.15)

# ---------------------------------------------------------------- 5. Amortize çıkarım
print("\n5. Amortize çıkarım: veri w = 2, b = 1, s2x = 1, N = 2000")
wg, bg, sg = 2.0, 1.0, 1.0
Nv = 2000
xs = wg * rng.standard_normal(Nv) + bg + np.sqrt(sg) * rng.standard_normal(Nv)
mus, v = sonsal(xs, wg, bg, sg)
lp_ort = ln_px(xs, wg, bg, sg).mean()
print(f"  ortalama ln p(x)                     = {lp_ort:.6f}")
# (a) örnek başına eniyileme: her x için (m, ln s2) üzerinde gradyan çıkışı, q = önselden başla
m_i, r_i = np.zeros(Nv), np.zeros(Nv)                       # r = ln s2
adim_sayisi = None
for t in range(1, 501):
    s2_i = np.exp(r_i)
    g_m = wg * (xs - bg - wg * m_i) / sg - m_i                # dELBO/dm
    g_r = 0.5 - s2_i * (wg ** 2 / sg + 1) / 2                 # dELBO/d(ln s2)
    m_i += 0.1 * g_m
    r_i += 0.1 * g_r
    bosluk = ln_px(xs, wg, bg, sg) - elbo(xs, m_i, np.exp(r_i), wg, bg, sg)
    if adim_sayisi is None and bosluk.max() < 1e-6:
        adim_sayisi = t
print(f"  örnek başına gradyan çıkışı: bütün x'lerde boşluk < 1e-6 için {adim_sayisi} adım "
      f"(toplam {adim_sayisi * Nv} güncelleme)")


def eksi_ort_elbo(p, bias):
    a, c, r = (p[0], p[1], p[2]) if bias else (p[0], 0.0, p[1])
    return -elbo(xs, a * xs + c, np.exp(r), wg, bg, sg).mean()


cozB = optimize.minimize(eksi_ort_elbo, [0.0, 0.0, 0.0], args=(True,), method="BFGS", options={"gtol": 1e-10})
aB, cB, s2B = cozB.x[0], cozB.x[1], np.exp(cozB.x[2])
cozC = optimize.minimize(eksi_ort_elbo, [0.0, 0.0], args=(False,), method="BFGS", options={"gtol": 1e-10})
aC, s2C = cozC.x[0], np.exp(cozC.x[1])
aC_analitik = np.sum(xs * mus) / np.sum(xs ** 2)
bosluk_C_analitik = np.mean((aC_analitik * xs - mus) ** 2) / (2 * v)
print(f"  kodlayıcı B: q = N(a x + c, s2): a = {aB:.6f}, c = {cB:.6f}, s2 = {s2B:.6f} "
      f"(sonsal: 0.4, -0.4, 0.2)")
print(f"  kodlayıcı C: q = N(a x, s2):     a = {aC:.6f}, s2 = {s2C:.6f} "
      f"(analitik a = {aC_analitik:.6f}, s2 = {v:.6f})")
elB, elC = -cozB.fun, -cozC.fun
print(f"  ortalama ELBO, kodlayıcı B           = {elB:.6f}, boşluk = {lp_ort - elB:.3e}")
print(f"  ortalama ELBO, kodlayıcı C           = {elC:.6f}, boşluk = {lp_ort - elC:.6f}")
print(f"  C'nin analitik amortizasyon boşluğu  = {bosluk_C_analitik:.6f}")
esik("kodlayıcı B boşluğu", lp_ort - elB, 1e-8)
esik("|C boşluğu - analitik|", abs(lp_ort - elC - bosluk_C_analitik), 1e-8)
esik("|a_C - analitik|", abs(aC - aC_analitik), 1e-5)

# ---------------------------------------------------------------- 6. EM
print("\n6. EM: aynı veri, s2x = 1 bilinir; başlangıç w = 0.5, b = 0")
w_t, b_t = 0.5, 0.0
lp_dizi, elbo_m_sonrasi = [], []
for t in range(50):
    lp_t = ln_px(xs, w_t, b_t, sg).sum()
    mq, vq = sonsal(xs, w_t, b_t, sg)                          # E adımı: q_n = sonsal
    el_t = elbo(xs, mq, vq, w_t, b_t, sg).sum()
    # M adımı: sum E_q[ln N(x | w z + b, 1)]'i w, b'ye göre en büyük yap (doğrusal regresyon)
    A = np.array([[np.sum(mq ** 2 + vq), np.sum(mq)], [np.sum(mq), Nv]])
    y = np.array([np.sum(xs * mq), np.sum(xs)])
    w_y, b_y = np.linalg.solve(A, y)
    el_yeni = elbo(xs, mq, vq, w_y, b_y, sg).sum()
    lp_yeni = ln_px(xs, w_y, b_y, sg).sum()
    if t < 4 or t == 49:
        print(f"  t = {t:2d}: w = {w_t:.4f}, b = {b_t:.4f}, ln p = {lp_t:.4f}, ELBO(E sonrası) = {el_t:.4f} "
              f"| M sonrası ELBO = {el_yeni:.4f} <= ln p = {lp_yeni:.4f}")
    assert abs(lp_t - el_t) < 1e-8 and el_yeni >= el_t - 1e-9 and lp_yeni >= el_yeni - 1e-9
    lp_dizi.append(lp_t); elbo_m_sonrasi.append(el_yeni)
    w_t, b_t = w_y, b_y
lp_dizi = np.array(lp_dizi)
esik("E adımından sonra |ln p - ELBO| (en büyük)", max(abs(ln_px(xs, w_t, b_t, sg).sum()
     - elbo(xs, *sonsal(xs, w_t, b_t, sg), w_t, b_t, sg).sum()), 0.0), 1e-8)
esik("ln p dizisinde en büyük düşüş (EM monotonluğu)", max(np.max(lp_dizi[:-1] - lp_dizi[1:]), 0.0), 1e-9)
print(f"  son: w^2 = {w_t ** 2:.4f}, b = {b_t:.4f};  MLE: w^2 = var(x) - 1 = {xs.var() - 1:.4f}, "
      f"b = ort(x) = {xs.mean():.4f}")
# sabit kötü q = önsel: ELBO'yu theta'ya göre en büyük yap -> w = 0, b = ort(x)
el_bas = elbo(xs, 0.0, 1.0, wg, bg, sg).sum(); lp_bas = ln_px(xs, wg, bg, sg).sum()
el_son = elbo(xs, 0.0, 1.0, 0.0, xs.mean(), sg).sum(); lp_son = ln_px(xs, 0.0, xs.mean(), sg).sum()
print(f"  sabit q = önsel: theta = (2, 1)  -> ELBO = {el_bas:.1f}, ln p = {lp_bas:.1f}")
print(f"                   theta = (0, {xs.mean():.3f}) -> ELBO = {el_son:.1f}, ln p = {lp_son:.1f}")
assert el_son > el_bas and lp_son < lp_bas

# ---------------------------------------------------------------- 7. Bit/boyut
print("\n7. Bit/boyut: kodlayıcı C, kova genişliği Delta = 0.25, D = 1")
kova = 0.25                                                     # Δ
xq = kova * np.round(xs / kova)                                 # ayrık veri (kova merkezi)
sd = np.sqrt(wg ** 2 + sg)
P = stats.norm.cdf((xq + kova / 2 - bg) / sd) - stats.norm.cdf((xq - kova / 2 - bg) / sd)
bit_ayrik = np.mean(-np.log2(P))
dugum, agirlik = np.polynomial.legendre.leggauss(16)            # u ~ U(-Δ/2, Δ/2) beklentisi
u = dugum * kova / 2; agirlik = agirlik / 2
xt = xq[:, None] + u[None, :]                                   # kuantalaması çözülmüş veri
bit_deq = np.mean((-ln_px(xt, wg, bg, sg) @ agirlik) - np.log(kova)) / np.log(2)
bit_elbo = np.mean((-elbo(xt, aC * xt, s2C, wg, bg, sg) @ agirlik) - np.log(kova)) / np.log(2)
Rb = 10
LK = np.empty(xt.shape + (Rb,))                                 # şekil (N, 16, Rb)
for j in range(Rb):                                             # bellek için tekrarlar tek tek
    z = aC * xt[..., None] + np.sqrt(s2C) * rng.standard_normal(xt.shape + (100,))
    lw = log_agirlik(xt[..., None], z, aC * xt[..., None], s2C, wg, bg, sg)
    LK[..., j] = logsumexp(lw, axis=-1) - np.log(100)
iwae_nok = -(LK.mean(axis=-1) @ agirlik) - np.log(kova)         # örnek başına nat
bit_iwae = iwae_nok.mean() / np.log(2)
se_iwae = (LK.std(axis=-1) @ agirlik).mean() / np.sqrt(Rb * Nv) / np.log(2)
print(f"  ayrık -log2 P(kova)                        = {bit_ayrik:.5f} bit/boyut")
print(f"  kuantalama çözme, tam -ln p(x~) - ln Delta  = {bit_deq:.5f}")
print(f"  IWAE (K = 100) sınırı                       = {bit_iwae:.5f} +- {se_iwae:.5f}")
print(f"  ELBO sınırı                                 = {bit_elbo:.5f}")
print(f"  sıra: ayrık <= çözme <= IWAE <= ELBO")
assert bit_ayrik <= bit_deq and bit_deq <= bit_iwae + 3 * se_iwae and bit_iwae <= bit_elbo
print(f"  MNIST örneği: -ELBO = 100 nat, D = 784 -> {100 / (784 * np.log(2)):.5f} bit/boyut")

# ---------------------------------------------------------------- Şekiller
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
mgrid = np.linspace(-1, 1.8, 300)
for s2, renk in [(0.05, "C2"), (0.2, "C0"), (1.0, "C1")]:
    ax[0].plot(mgrid, elbo(x0, mgrid, s2, w0, b0, s0), color=renk, label=f"ELBO, s² = {virgul(s2)}")
ax[0].axhline(lp0, color="k", ls="--", label=f"ln p(x) = {virgul(round(lp0, 3))}")
ax[0].axvline(mu0, color="gray", ls=":", lw=1)
ax[0].set_xlabel("q'nun ortalaması m"); ax[0].set_ylabel("nat"); ax[0].set_ylim(-5, -1.5)
ax[0].set_title("x = 1: ELBO(m, s²) ≤ ln p(x); eşitlik m = 0,4, s² = 0,2'de")
ax[0].legend(fontsize=8, loc="lower center")
for (ad, (ort, se)), renk in zip(list(iwae_sonuc.items())[:2], ["C1", "C2"]):
    ax[1].errorbar(Ks, ort, yerr=2 * se, marker="o", color=renk, label=virgul(ad.replace(", ", "; ")), capsize=3)
ax[1].axhline(lp0, color="k", ls="--", label="ln p(x)")
ax[1].set_xscale("log"); ax[1].set_xlabel("K (önem örneği sayısı)"); ax[1].set_ylabel(r"$\mathcal{L}_K$ (nat)")
ax[1].set_title("IWAE sınırı K arttıkça ln p(x)'e yaklaşır")
ax[1].legend(fontsize=8)
for eksen in (ax[0].xaxis, ax[0].yaxis, ax[1].yaxis):
    eksen.set_major_formatter(VIRGUL)
fig.tight_layout(); fig.savefig(CIKTI / "0002_elbo_iwae.png", dpi=120); plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
tt = np.arange(len(lp_dizi))
ax[0].plot(tt, lp_dizi / Nv, "o-", color="C0", label=r"ln p(x; $\theta_t$) / N (E adımından sonra ELBO da bu)")
ax[0].plot(tt + 1, np.array(elbo_m_sonrasi) / Nv, "s", color="C1", label="M adımından sonra ELBO / N")
ax[0].axhline(ln_px(xs, np.sqrt(max(xs.var() - 1, 0)), xs.mean(), sg).mean(), color="k", ls="--",
              label="MLE'de ln p / N")
ax[0].set_xlim(-0.5, 20.5); ax[0].set_xlabel("EM turu t"); ax[0].set_ylabel("nat / örnek"); ax[0].set_title("EM: ln p hiç azalmaz")
ax[0].xaxis.set_major_locator(MaxNLocator(integer=True))
ax[0].legend(fontsize=8)
xg = np.linspace(xs.min(), xs.max(), 300)
mg, vg = sonsal(xg, wg, bg, sg)
ax[1].plot(xg, (aC * xg - mg) ** 2 / (2 * vg), color="C1", label="kodlayıcı C: N(a x, s²)")
ax[1].plot(xg, np.zeros_like(xg), color="C0", lw=2.5, zorder=3, label="kodlayıcı B: N(a x + c, s²)")
ax[1].hist(xs, bins=40, weights=np.full(Nv, 0.005), color="gray", alpha=0.3, label="veri (ölçekli histogram)")
ax[1].set_xlabel("x"); ax[1].set_ylabel("ln p(x) − ELBO (nat)")
ax[1].set_title("Amortizasyon boşluğu x'e göre"); ax[1].legend(fontsize=8)
ax[1].set_ylim(bottom=-0.05)                                    # B'nin y = 0 çizgisi eksenin üstünde görünsün
for eksen in (ax[0].yaxis, ax[1].xaxis, ax[1].yaxis):
    eksen.set_major_formatter(VIRGUL)
fig.tight_layout(); fig.savefig(CIKTI / "0002_em_amortizasyon.png", dpi=120); plt.close(fig)
print("\nŞekiller: cikti/0002_elbo_iwae.png, cikti/0002_em_amortizasyon.png")
