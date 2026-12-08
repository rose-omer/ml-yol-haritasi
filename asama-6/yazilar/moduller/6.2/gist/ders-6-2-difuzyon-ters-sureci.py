"""Ders 0007 — Difüzyonun ters süreci ve sonsal.

Veri dağılımı bilinen 1B Gauss karışımında:
  1. elle örnek: sonsal ortalama ve varyans üç yoldan (DDPM (7), duyarlık biçimi, epsilon biçimi),
  2. x0'a koşullu sonsal q(x_{t-1}|x_t, x0) formülünün Monte Carlo ile doğrulanması,
  3. gerçek ters geçiş q(x_{t-1}|x_t): analitik karışım, Monte Carlo ve ortalama özdeşliği,
  4. Feller sonucu: beta küçüldükçe ters geçişin Gauss'a yaklaşması (KL ölçümü),
  5. varyans seçenekleri: beta, beta_tilde, gerçek ortalama varyans ve ara değerleme katsayısı v,
  6. gerçek (en iyi) epsilon ile ters zincirin veri dağılımını geri getirmesi,
  7. x0 kestiriminin hata büyütmesi ve [-1, 1] kırpması,
  8. Diffusers DDPMScheduler.step ile adım adım karşılaştırma.
Yalnız CPU kullanır (GPU gerekmez); tohum sabittir. Çalıştırma:
  asama-5/.venv-gpu/Scripts/python.exe asama-6/kod/0007_ters_surec_sonsal.py
"""
import math
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wasserstein_distance

CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
rng = np.random.default_rng(0)
torch.manual_seed(0)
np.set_printoptions(precision=6, suppress=True)

# ---------------------------------------------------------------- gürültü takvimi
class Takvim:
    """beta[t], alpha[t], abar[t] dizileri t = 0..T indisli; abar[0] = 1 (gürültüsüz veri)."""
    def __init__(self, beta_1_T):
        b = np.asarray(beta_1_T, dtype=np.float64)
        self.T = len(b)
        self.beta = np.concatenate([[0.0], b])
        self.alpha = 1.0 - self.beta
        self.abar = np.cumprod(self.alpha)          # abar[0] = 1
        # sonsal varyans beta_tilde (DDPM (7)); t = 1'de 1 - abar[0] = 0 olduğu için 0
        self.btil = np.zeros(self.T + 1)
        self.btil[1:] = (1 - self.abar[:-1]) / (1 - self.abar[1:]) * self.beta[1:]

    def katsayilar(self, t):
        """mu_tilde = c0 * x0 + ct * xt katsayıları (DDPM (7))."""
        ab, ab1 = self.abar[t], self.abar[t - 1]
        c0 = math.sqrt(ab1) * self.beta[t] / (1 - ab)
        ct = math.sqrt(self.alpha[t]) * (1 - ab1) / (1 - ab)
        return c0, ct


def mu_x0_bicimi(tk, t, xt, x0):
    c0, ct = tk.katsayilar(t)
    return c0 * x0 + ct * xt


def mu_eps_bicimi(tk, t, xt, eps):
    """DDPM (10)-(11): mu = (xt - beta/sqrt(1-abar) * eps) / sqrt(alpha)."""
    return (xt - tk.beta[t] / math.sqrt(1 - tk.abar[t]) * eps) / math.sqrt(tk.alpha[t])


DDPM = Takvim(np.linspace(1e-4, 0.02, 1000))   # DDPM §4: doğrusal, T = 1000

# ---------------------------------------------------------------- veri: 1B Gauss karışımı
PI = np.array([0.3, 0.7])
M = np.array([-0.6, 0.5])
S = np.array([0.08, 0.15])


def veri_ornek(n):
    k = rng.random(n) < PI[0]
    return np.where(k, M[0] + S[0] * rng.standard_normal(n), M[1] + S[1] * rng.standard_normal(n))


def log_norm(x, m, v):
    return -0.5 * np.log(2 * np.pi * v) - 0.5 * (x - m) ** 2 / v


def karisim_pdf(x, pi, m, v):
    return sum(pi[k] * np.exp(log_norm(x, m[k], v[k])) for k in range(len(pi)))


def marjinal(tk, t):
    """q(x_t) = sum_k pi_k N(sqrt(abar) m_k, abar s_k^2 + 1 - abar)."""
    ab = tk.abar[t]
    return PI, math.sqrt(ab) * M, ab * S ** 2 + 1 - ab


def bilesen_agirlik(xt, pi, m, v):
    """w_k(x_t) = pi_k N(x_t; m_k, v_k) / q(x_t), log uzayında (taşma olmasın)."""
    lw = np.stack([np.log(pi[k]) + log_norm(xt, m[k], v[k]) for k in range(len(pi))], -1)
    lw -= lw.max(-1, keepdims=True)
    w = np.exp(lw)
    return w / w.sum(-1, keepdims=True)


def x0_sonsal(tk, t, xt):
    """E[x0|x_t] ve Var(x0|x_t): karışımın her bileşeninde Gauss koşullama, sonra toplam varyans."""
    ab = tk.abar[t]
    pi, m, v = marjinal(tk, t)
    w = bilesen_agirlik(xt, pi, m, v)
    xt_ = xt[..., None]
    ort_k = M + math.sqrt(ab) * S ** 2 / v * (xt_ - m)       # bileşen içi E[x0|x_t, k]
    var_k = S ** 2 - ab * S ** 4 / v                          # bileşen içi Var(x0|x_t, k)
    E = (w * ort_k).sum(-1)
    V = (w * (var_k + ort_k ** 2)).sum(-1) - E ** 2           # toplam varyans yasası
    return E, V


def eps_yildiz(tk, t, xt):
    """En iyi epsilon kestirimi E[eps|x_t] = (x_t - sqrt(abar) E[x0|x_t]) / sqrt(1 - abar)."""
    E, _ = x0_sonsal(tk, t, xt)
    return (xt - math.sqrt(tk.abar[t]) * E) / math.sqrt(1 - tk.abar[t])


def gercek_ters(alpha, beta, pi, m, v, xt):
    """q(x_{t-1}|x_t) ∝ N(x_t; sqrt(alpha) x_{t-1}, beta) q(x_{t-1}), q(x_{t-1}) = karışım (pi, m, v).
    Dönüş: ağırlık w (n,K), bileşen ortalaması (n,K), bileşen varyansı (K,)."""
    P = 1.0 / (1.0 / v + alpha / beta)                         # Gauss çarpımı (MML (6.74))
    ort = P * (m / v + math.sqrt(alpha) * xt[..., None] / beta)  # (MML (6.75))
    # ağırlık: pi_k N(x_t; sqrt(alpha) m_k, alpha v_k + beta) (MML (6.76) çarpanı)
    w = bilesen_agirlik(xt, pi, math.sqrt(alpha) * m, alpha * v + beta)
    return w, ort, P


def ters_onceki(tk, t):
    """x_{t-1}'in marjinali (karışım parametreleri)."""
    return marjinal(tk, t - 1)


def gauss_disi_kl(alpha, beta, pi, m, v, n_xt=1201, n_iz=2001):
    """E_{x_t}[ KL(q(x_{t-1}|x_t) || moment eşli Gauss) ] = E[H(Gauss) - H(q)], sayısal integral."""
    mt, vt = math.sqrt(alpha) * m, alpha * v + beta
    lo, hi = (mt - 5 * np.sqrt(vt)).min(), (mt + 5 * np.sqrt(vt)).max()
    xt = np.linspace(lo, hi, n_xt)
    qxt = karisim_pdf(xt, pi, mt, vt)
    w, ort, P = gercek_ters(alpha, beta, pi, m, v, xt)
    E = (w * ort).sum(-1)
    V = (w * (P + ort ** 2)).sum(-1) - E ** 2
    u = np.linspace(-9, 9, n_iz)                               # standartlaştırılmış ızgara
    x = E[:, None] + np.sqrt(V)[:, None] * u                   # (n_xt, n_iz)
    p = sum(w[:, k:k + 1] * np.exp(log_norm(x, ort[:, k:k + 1], P[k])) for k in range(len(pi)))
    dx = np.sqrt(V) * (u[1] - u[0])
    H_q = -(p * np.log(np.maximum(p, 1e-300))).sum(-1) * dx
    H_g = 0.5 * np.log(2 * np.pi * np.e * V)
    kl = H_g - H_q
    return float((kl * qxt).sum() * (xt[1] - xt[0]))


# ================================================================ 1. elle örnek
print("=== 1. Elle örnek: beta1 = 0.1, beta2 = 0.2, x0 = 1, x2 = 0.5, t = 2 ===")
EL = Takvim([0.1, 0.2])
t, x0, x2 = 2, 1.0, 0.5
c0, ct = EL.katsayilar(t)
print(f"alpha2={EL.alpha[2]:.6f}  abar1={EL.abar[1]:.6f}  abar2={EL.abar[2]:.6f}")
print(f"c0={c0:.6f}  ct={ct:.6f}")
mu7 = mu_x0_bicimi(EL, t, x2, x0)
dyr = EL.alpha[2] / EL.beta[2] + 1 / (1 - EL.abar[1])         # duyarlık (precision) toplamı
var_d = 1 / dyr
mu_d = var_d * (math.sqrt(EL.alpha[2]) * x2 / EL.beta[2] + math.sqrt(EL.abar[1]) * x0 / (1 - EL.abar[1]))
eps = (x2 - math.sqrt(EL.abar[2]) * x0) / math.sqrt(1 - EL.abar[2])
mu_e = mu_eps_bicimi(EL, t, x2, eps)
print(f"(7) biçimi:       mu={mu7:.6f}  beta_tilde={EL.btil[2]:.6f}")
print(f"duyarlık biçimi:  1/var={dyr:.6f}  var={var_d:.6f}  mu={mu_d:.6f}")
print(f"eps={eps:.6f}  eps biçimi: mu={mu_e:.6f}")
print(f"en büyük fark: {max(abs(mu7 - mu_d), abs(mu7 - mu_e), abs(EL.btil[2] - var_d)):.1e}")

# ================================================================ 2. x0'a koşullu sonsal: Monte Carlo
print("\n=== 2. q(x_{t-1}|x_t, x0) Monte Carlo doğrulaması (x0 sabit, x_t çevresinde dar kutu) ===")


def mc_sonsal(tk, t, x0, xt_hedef, h, n_top=20_000_000, parca=5_000_000):
    toplam, kare, say = 0.0, 0.0, 0
    for _ in range(n_top // parca):
        xs1 = math.sqrt(tk.abar[t - 1]) * x0 + math.sqrt(1 - tk.abar[t - 1]) * rng.standard_normal(parca)
        xs = math.sqrt(tk.alpha[t]) * xs1 + math.sqrt(tk.beta[t]) * rng.standard_normal(parca)
        sec = np.abs(xs - xt_hedef) < h
        toplam += xs1[sec].sum(); kare += (xs1[sec] ** 2).sum(); say += sec.sum()
    ort = toplam / say
    var = kare / say - ort ** 2
    return ort, var, say


print(" ortam      t   x_t*     n_kutu   MC ort    (7) ort    |fark|/SE   MC var      beta_til    göreli")
durumlar = [(EL, "elle", 2, 1.0, 0.5)]
for tt in (10, 100, 500, 1000):
    xt_h = math.sqrt(DDPM.abar[tt]) * 0.5 + 0.3 * math.sqrt(1 - DDPM.abar[tt])
    durumlar.append((DDPM, "DDPM", tt, 0.5, xt_h))
mc_tamam = True
for tk, ad, tt, x0_, xt_h in durumlar:
    c0, ct = tk.katsayilar(tt)
    h = 0.05 * math.sqrt(tk.btil[tt]) / ct
    o, v, n = mc_sonsal(tk, tt, x0_, xt_h, h)
    mu = mu_x0_bicimi(tk, tt, xt_h, x0_)
    se = math.sqrt(tk.btil[tt] / n)
    gor = v / tk.btil[tt] - 1
    mc_tamam &= abs(o - mu) / se < 4 and abs(gor) < 0.02
    print(f" {ad:6s} {tt:5d}  {xt_h:7.4f}  {n:8d}  {o:9.6f}  {mu:9.6f}  {abs(o - mu) / se:6.2f}    "
          f"{v:.4e}  {tk.btil[tt]:.4e}  {gor:+.4f}")
print(f"eşik |fark|/SE < 4 ve |göreli var farkı| < 0.02: {'GEÇTİ' if mc_tamam else 'KALDI'}")

# ================================================================ 3. gerçek ters geçiş q(x_{t-1}|x_t)
print("\n=== 3. Gerçek ters geçiş q(x_{t-1}|x_t) (x0 karışımdan) ===")
# (a) ortalama özdeşliği: E[x_{t-1}|x_t] = mu_tilde(x_t, E[x0|x_t])
en_fark = 0.0
for tt in (2, 10, 100, 500, 1000):
    xt = np.linspace(-3, 3, 2001)
    pi, m, v = ters_onceki(DDPM, tt)
    w, ort, P = gercek_ters(DDPM.alpha[tt], DDPM.beta[tt], pi, m, v, xt)
    E_ters = (w * ort).sum(-1)
    E0, _ = x0_sonsal(DDPM, tt, xt)
    en_fark = max(en_fark, np.abs(E_ters - mu_x0_bicimi(DDPM, tt, xt, E0)).max())
print(f"(a) max |E[x_(t-1)|x_t] - mu_tilde(x_t, E[x0|x_t])| (t=2,10,100,500,1000): {en_fark:.2e}  (eşik 1e-12)")
# (b) Monte Carlo: x0 karışımdan, x_t = 0 çevresinde kutu, t = 300
tt, xt_h, h = 300, 0.0, 0.002
toplam, kare, say = 0.0, 0.0, 0
for _ in range(4):
    x0s = veri_ornek(5_000_000)
    xs1 = math.sqrt(DDPM.abar[tt - 1]) * x0s + math.sqrt(1 - DDPM.abar[tt - 1]) * rng.standard_normal(5_000_000)
    xs = math.sqrt(DDPM.alpha[tt]) * xs1 + math.sqrt(DDPM.beta[tt]) * rng.standard_normal(5_000_000)
    sec = np.abs(xs - xt_h) < h
    toplam += xs1[sec].sum(); kare += (xs1[sec] ** 2).sum(); say += sec.sum()
o_mc, v_mc = toplam / say, kare / say - (toplam / say) ** 2
pi, m, v = ters_onceki(DDPM, tt)
w, ort, P = gercek_ters(DDPM.alpha[tt], DDPM.beta[tt], pi, m, v, np.array([xt_h]))
E_a = float((w * ort).sum()); V_a = float((w * (P + ort ** 2)).sum() - E_a ** 2)
print(f"(b) t={tt}, x_t≈0, n={say}: MC ort={o_mc:.6f}  analitik={E_a:.6f}  |fark|/SE={abs(o_mc - E_a) / math.sqrt(V_a / say):.2f}")
print(f"    MC var={v_mc:.5e}  analitik var={V_a:.5e}  beta={DDPM.beta[tt]:.5e}  beta_tilde={DDPM.btil[tt]:.5e}")

# ================================================================ 4. Feller: beta küçüldükçe Gauss'a yaklaşma
print("\n=== 4. Tek adım veri -> x1: E_x1[ KL(q(x0|x1) || Gauss) ] (nat) ===")
print("  beta      KL           KL/beta^2")
betalar = [0.9, 0.5, 0.2, 0.05, 0.01, 0.002, 0.0004]
kl_liste = []
for b in betalar:
    kl = gauss_disi_kl(1 - b, b, PI, M, S ** 2)
    kl_liste.append(kl)
    print(f"  {b:<8g}  {kl:.4e}   {kl / b ** 2:.3f}")
monoton = all(kl_liste[i] > kl_liste[i + 1] for i in range(len(kl_liste) - 1))
print(f"KL beta ile tekdüze azalıyor: {monoton}")
print("DDPM takviminde her t için aynı ölçü (x_(t-1) marjinali karışım):")
kl_t = {}
for tt in (1, 2, 5, 10, 50, 100, 300, 1000):
    pi, m, v = ters_onceki(DDPM, tt)
    kl_t[tt] = gauss_disi_kl(DDPM.alpha[tt], DDPM.beta[tt], pi, m, v)
print("  " + "  ".join(f"t={k}: {v:.1e}" for k, v in kl_t.items()))
print("10 adımlı takvim (DDPM abar'ının t = 100, 200, ..., 1000 değerleri):")
abar10 = DDPM.abar[100::100]
T10 = Takvim(1 - abar10 / np.concatenate([[1.0], abar10[:-1]]))
print("  beta =", T10.beta[1:])
kl10 = []
for tt in range(1, 11):
    pi, m, v = ters_onceki(T10, tt)
    kl10.append(gauss_disi_kl(T10.alpha[tt], T10.beta[tt], pi, m, v))
print("  KL   =", np.array(kl10))

# ================================================================ 5. varyans seçenekleri
print("\n=== 5. Varyans: beta, beta_tilde ve gerçek ortalama ters varyans E_x_t[Var(x_(t-1)|x_t)] ===")


def ort_ters_varyans(tk, t, veri):
    """veri = ('karisim',) | ('normal',) | ('delta', a). Toplam varyans: btil + c0^2 E[Var(x0|x_t)]."""
    c0, ct = tk.katsayilar(t)
    ab = tk.abar[t]
    if veri[0] == "normal":                          # x0 ~ N(0,1): Var(x0|x_t) = 1 - abar
        return tk.btil[t] + c0 ** 2 * (1 - ab)
    if veri[0] == "delta":                            # x0 = a kesin: Var(x0|x_t) = 0
        return tk.btil[t]
    pi, m, v = marjinal(tk, t)
    xt = np.linspace(-4, 4, 4001)
    _, V0 = x0_sonsal(tk, t, xt)
    q = karisim_pdf(xt, pi, m, v)
    return tk.btil[t] + c0 ** 2 * float((V0 * q).sum() * (xt[1] - xt[0]))


print("    t     beta        beta_til    N(0,1)/beta   delta/btil   karışım      v (öğrenilen ara değerleme)")
tlist = [2, 5, 10, 50, 100, 300, 600, 1000]
vcizim = {}
for tt in tlist:
    vn = ort_ters_varyans(DDPM, tt, ("normal",))
    vd = ort_ters_varyans(DDPM, tt, ("delta", 0.3))
    vk = ort_ters_varyans(DDPM, tt, ("karisim",))
    vv = (math.log(vk) - math.log(DDPM.btil[tt])) / (math.log(DDPM.beta[tt]) - math.log(DDPM.btil[tt]))
    vcizim[tt] = (vk, vv)
    print(f"  {tt:5d}  {DDPM.beta[tt]:.4e}  {DDPM.btil[tt]:.4e}  {vn / DDPM.beta[tt]:.10f}  "
          f"{vd / DDPM.btil[tt]:.6f}     {vk:.4e}   {vv:.4f}")
print("karışım verisinde beta_tilde <= ort. varyans <= beta:",
      all(DDPM.btil[tt] <= vcizim[tt][0] <= DDPM.beta[tt] for tt in tlist))
print(f"btil_t / beta_t: t=1 {DDPM.btil[1] / DDPM.beta[1]:.4f}, t=2 {DDPM.btil[2] / DDPM.beta[2]:.4f}, "
      f"t=10 {DDPM.btil[10] / DDPM.beta[10]:.4f}, t=100 {DDPM.btil[100] / DDPM.beta[100]:.4f}, "
      f"t=1000 {DDPM.btil[1000] / DDPM.beta[1000]:.4f}")

# ================================================================ 6. ters zincir (DDPM Algoritma 2)
print("\n=== 6. Ters zincir, gerçek (en iyi) epsilon = E[eps|x_t] ile ===")


def ters_zincir(tk, n, varyans="beta", eps_hata=0.0, kirp=False, x_T=None, eps_fn=None):
    """DDPM Algoritma 2; eps_fn yoksa en iyi eps* kullanılır. kirp=True: x0_hat'ı [-1,1]'e kırp,
    ortalamayı mu_tilde(x_t, x0_hat) ile kur."""
    x = rng.standard_normal(n) if x_T is None else x_T.copy()
    for t in range(tk.T, 0, -1):
        e = eps_yildiz(tk, t, x) if eps_fn is None else eps_fn(t, x)
        if eps_hata > 0:
            e = e + eps_hata * rng.standard_normal(n)
        if kirp:
            x0h = np.clip((x - math.sqrt(1 - tk.abar[t]) * e) / math.sqrt(tk.abar[t]), -1, 1)
            mu = mu_x0_bicimi(tk, t, x, x0h)
        else:
            mu = mu_eps_bicimi(tk, t, x, e)
        s2 = tk.beta[t] if varyans == "beta" else tk.btil[t]
        z = rng.standard_normal(n) if t > 1 else 0.0
        x = mu + math.sqrt(s2) * z
    return x


N = 100_000
veri_a = veri_ornek(N)
veri_b = veri_ornek(N)
taban = wasserstein_distance(veri_a, veri_b)


def ozet(ad, x):
    w1 = wasserstein_distance(x, veri_a)
    print(f"  {ad:34s} W1={w1:.5f}  W1/taban={w1 / taban:6.2f}  P(x<0)={np.mean(x < 0):.4f}  "
          f"ort={x.mean():+.4f}  std={x.std():.4f}  |x|>1: {np.mean(np.abs(x) > 1):.5f}")
    return w1


print(f"  veri: P(x<0) gerçek={PI[0]}, ort={PI @ M:+.4f}, std={math.sqrt(PI @ (S**2 + M**2) - (PI @ M)**2):.4f}")
w_taban = ozet("ikinci veri örneği (taban)", veri_b)
ornek = {}
ornek["beta"] = ters_zincir(DDPM, N, "beta");  w_b = ozet("T=1000, sigma^2 = beta", ornek["beta"])
ornek["btil"] = ters_zincir(DDPM, N, "btil");  w_bt = ozet("T=1000, sigma^2 = beta_tilde", ornek["btil"])
ornek["t10"] = ters_zincir(T10, N, "btil");    w_10 = ozet("T=10, sigma^2 = beta_tilde", ornek["t10"])
ornek["t10b"] = ters_zincir(T10, N, "beta");   ozet("T=10, sigma^2 = beta", ornek["t10b"])
print(f"eşik W1/taban < 3 (T=1000, iki varyans): {'GEÇTİ' if max(w_b, w_bt) / taban < 3 else 'KALDI'}")
print(f"T=10 zinciri T=1000'den kötü (W1 oranı): {w_10 / w_bt:.1f} kat")
# kâhin (oracle): x0 biliniyor, gerçek eps biliniyor -> zincir q(x_{t-1}|x_t,x0)'dan örnekler
x0k = veri_ornek(N)
xk = math.sqrt(DDPM.abar[1000]) * x0k + math.sqrt(1 - DDPM.abar[1000]) * rng.standard_normal(N)
ara = {}
for t in range(1000, 0, -1):
    mu = mu_x0_bicimi(DDPM, t, xk, x0k)
    xk = mu + (math.sqrt(DDPM.btil[t]) * rng.standard_normal(N) if t > 1 else 0.0)
    if t - 1 == 500:
        ara = (xk - math.sqrt(DDPM.abar[500]) * x0k) / math.sqrt(1 - DDPM.abar[500])
print(f"  kâhin zincir (x0 biliniyor): max|x_0 - x0| = {np.abs(xk - x0k).max():.2e};  "
      f"t=500'de (x_t - sqrt(abar) x0)/sqrt(1-abar): ort={ara.mean():+.4f} std={ara.std():.4f}")

# ================================================================ 7. x0 kestirimi ve kırpma
print("\n=== 7. x0_hat = (x_t - sqrt(1-abar) eps_hat)/sqrt(abar): eps hatasının büyütülmesi ===")
for tt in (1, 10, 100, 500, 900, 1000):
    print(f"  t={tt:4d}  sqrt(1-abar)/sqrt(abar) = {math.sqrt(1 - DDPM.abar[tt]) / math.sqrt(DDPM.abar[tt]):9.3f}")
xt = math.sqrt(DDPM.abar[1000]) * veri_ornek(N) + math.sqrt(1 - DDPM.abar[1000]) * rng.standard_normal(N)
x0h = (xt - math.sqrt(1 - DDPM.abar[1000]) * (eps_yildiz(DDPM, 1000, xt) + 0.1 * rng.standard_normal(N))) \
    / math.sqrt(DDPM.abar[1000])
print(f"  t=1000, eps* + N(0, 0.1^2) hata: x0_hat std={x0h.std():.2f}, |x0_hat|>1 oranı={np.mean(np.abs(x0h) > 1):.3f}")
e_hat_bias = lambda t, x: eps_yildiz(DDPM, t, x) + 0.05   # sistematik (yanlı) ağ hatası
ornek["hata"] = ters_zincir(DDPM, N, "btil", eps_hata=0.3)
ornek["hata_kirp"] = ters_zincir(DDPM, N, "btil", eps_hata=0.3, kirp=True)
ozet("eps*+N(0,0.3^2), kırpmasız", ornek["hata"])
ozet("eps*+N(0,0.3^2), x0_hat kırpılı", ornek["hata_kirp"])
ornek["yan"] = ters_zincir(DDPM, N, "btil", eps_fn=e_hat_bias)
ornek["yan_kirp"] = ters_zincir(DDPM, N, "btil", eps_fn=e_hat_bias, kirp=True)
ozet("eps*+0.05 (yanlı), kırpmasız", ornek["yan"])
ozet("eps*+0.05 (yanlı), x0_hat kırpılı", ornek["yan_kirp"])
# hatasız durumda kırpma etkisiz mi? (eps* ile x0_hat = E[x0|x_t] veri aralığında)
oran_disari = 0.0
for tt in (1, 10, 100, 500, 1000):           # x_t ~ q(x_t) örnekleri üzerinde
    xt_s = math.sqrt(DDPM.abar[tt]) * veri_ornek(N) + math.sqrt(1 - DDPM.abar[tt]) * rng.standard_normal(N)
    oran_disari = max(oran_disari, np.mean(np.abs(x0_sonsal(DDPM, tt, xt_s)[0]) > 1))
print(f"  hatasız eps* ile |E[x0|x_t]| > 1 oranı (t=1,10,100,500,1000; en büyüğü): {oran_disari:.5f}")

# ================================================================ 8. Diffusers ile karşılaştırma
print("\n=== 8. Diffusers DDPMScheduler.step ile karşılaştırma (aynı z) ===")
from diffusers import DDPMScheduler
x_np, e_np = rng.standard_normal(4096), rng.standard_normal(4096)


def diffusers_karsilastir(vt, kirp, cift):
    sch = DDPMScheduler(num_train_timesteps=1000, beta_schedule="linear", beta_start=1e-4,
                        beta_end=0.02, clip_sample=kirp, variance_type=vt)
    tip = torch.float64 if cift else torch.float32
    if cift:   # zamanlayıcının dizilerini bizim float64 dizilerimizle değiştir: yalnız algoritma karşılaştırılır
        sch.betas = torch.tensor(DDPM.beta[1:]); sch.alphas = torch.tensor(DDPM.alpha[1:])
        sch.alphas_cumprod = torch.tensor(DDPM.abar[1:]); sch.one = torch.tensor(1.0, dtype=tip)
    xs = torch.tensor(x_np, dtype=tip)[:, None]
    es = torch.tensor(e_np, dtype=tip)[:, None]
    en = 0.0
    for k in (999, 500, 100, 10, 1, 0):          # Diffusers indisi k = bizim t - 1
        out = sch.step(es, k, xs, generator=torch.Generator().manual_seed(k)).prev_sample
        z = torch.randn(xs.shape, generator=torch.Generator().manual_seed(k), dtype=tip).double().numpy()[:, 0]
        t = k + 1
        if kirp:
            x0h = np.clip((x_np - math.sqrt(1 - DDPM.abar[t]) * e_np) / math.sqrt(DDPM.abar[t]), -1, 1)
            mu = mu_x0_bicimi(DDPM, t, x_np, x0h)
        else:
            mu = mu_eps_bicimi(DDPM, t, x_np, e_np)
        s2 = DDPM.btil[t] if vt == "fixed_small" else DDPM.beta[t]
        biz = mu + (math.sqrt(s2) * z if t > 1 else 0.0)
        en = max(en, np.abs(biz - out.double().numpy()[:, 0]).max())
    return en


for vt, kirp in (("fixed_small", False), ("fixed_large", False), ("fixed_small", True)):
    e64 = diffusers_karsilastir(vt, kirp, True)
    e32 = diffusers_karsilastir(vt, kirp, False)
    print(f"  variance_type={vt:11s} clip_sample={kirp!s:5s}  max|fark| float64={e64:.2e} (eşik 1e-10)"
          f"   Diffusers float32 varsayılanı={e32:.2e}")

# ================================================================ şekiller
fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
for j, (b, baslik) in enumerate(((0.5, "β = 0,5"), (0.05, "β = 0,05"), (0.002, "β = 0,002"))):
    a = 1 - b
    for xt0, renk in ((-0.6, "C0"), (-0.05, "C1"), (0.45, "C2")):
        w, ort, P = gercek_ters(a, b, PI, M, S ** 2, np.array([xt0]))
        E = float((w * ort).sum()); V = float((w * (P + ort ** 2)).sum() - E ** 2)
        x = np.linspace(-1.3, 1.3, 3000)
        p = sum(w[0, k] * np.exp(log_norm(x, ort[0, k], P[k])) for k in range(2))
        ax[j].plot(x, p, color=renk, lw=2, label=f"x₁ = {xt0}")
        ax[j].plot(x, np.exp(log_norm(x, E, V)), color=renk, ls="--", lw=1)
    ax[j].set_title(f"{baslik}: q(x₀|x₁) (düz) ve Gauss (kesikli)")
    ax[j].set_xlabel("x₀"); ax[j].legend(fontsize=8)
fig.tight_layout(); fig.savefig(CIKTI / "0007_ters_gecis.png", dpi=110); plt.close(fig)

fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
xg = np.linspace(-1.2, 1.2, 600)
yog = karisim_pdf(xg, PI, M, S ** 2)
for j, (an, bas) in enumerate((("btil", "T = 1000, σ² = β̃"), ("t10", "T = 10, σ² = β̃"), ("hata_kirp", "ε* + N(0; 0,3²), x̂₀ kırpılı"))):
    ax[j].hist(ornek[an], bins=200, range=(-1.2, 1.2), density=True, color="C0", alpha=0.6, label="ters zincir")
    ax[j].plot(xg, yog, "k", lw=1.5, label="veri yoğunluğu")
    ax[j].set_title(bas); ax[j].legend(fontsize=8); ax[j].set_xlabel("x₀")
fig.tight_layout(); fig.savefig(CIKTI / "0007_ters_zincir.png", dpi=110); plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
ts = np.arange(2, 1001)
ax[0].plot(ts, np.ones_like(ts, dtype=float), label="β_t / β_t = 1")
ax[0].plot(ts, DDPM.btil[2:] / DDPM.beta[2:], label="β̃_t / β_t")
tv = np.array([2, 3, 5, 10, 20, 50, 100, 200, 300, 500, 700, 1000])
vk = np.array([ort_ters_varyans(DDPM, t, ("karisim",)) for t in tv])
ax[0].plot(tv, vk / DDPM.beta[tv], "ko", ms=4, label="gerçek ort. ters varyans / β_t (karışım)")
ax[0].set_xscale("log"); ax[0].set_ylim(0.4, 1.05)
ax[0].set_xlabel("t"); ax[0].legend(fontsize=8); ax[0].set_title("Ters adım varyansının β_t'ye oranı")
vv = (np.log(vk) - np.log(DDPM.btil[tv])) / (np.log(DDPM.beta[tv]) - np.log(DDPM.btil[tv]))
ax[1].plot(tv, vv, "ko-", ms=4)
ax[1].set_xscale("log"); ax[1].set_ylim(-0.05, 1.05)
ax[1].set_xlabel("t"); ax[1].set_title("v: log β̃ (0) ile log β (1) arası konum")
fig.tight_layout(); fig.savefig(CIKTI / "0007_varyans.png", dpi=110); plt.close(fig)
print("\nşekiller: 0007_ters_gecis.png 0007_ters_zincir.png 0007_varyans.png")
