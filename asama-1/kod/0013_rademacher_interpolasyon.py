"""Ders 0013: Rademacher karmaşıklığı ve interpolasyon.

Çalıştırma: asama-1/.venv/Scripts/python.exe kod/0013_rademacher_interpolasyon.py
Yalnız CPU; yaklaşık bir dakika sürer. Tohum sabit. Grafikler kod/cikti/ altına PNG olarak yazılır.
Gösterim: N örnek sayısı (UML'de m), p öznitelik sayısı, d girdi boyutu.
"""
from itertools import product
from math import ceil, log, log2, pi, sqrt
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_digits

np.set_printoptions(precision=6, suppress=True)
CIKTI = Path(__file__).parent / "cikti"
CIKTI.mkdir(exist_ok=True)


def baslik(metin):
    print(f"\n=== {metin} ===")


def rademacher_tam(A):
    """Sonlu A kümesi (satırlar a in R^N) için R(A) = (1/N) E_sigma max_a <sigma, a>; 2^N işaretin hepsi."""
    N = A.shape[1]
    S = np.array(list(product([-1.0, 1.0], repeat=N)))   # 2^N x N
    return (S @ A.T).max(axis=1).mean() / N


def rademacher_dogrusal_tam(X, B):
    """||w|| <= B doğrusal sınıfı: sup_w <w, sum sigma_i x_i> = B ||sum sigma_i x_i||. Bütün işaretler."""
    N = X.shape[0]
    S = np.array(list(product([-1.0, 1.0], repeat=N)))
    return B * np.linalg.norm(S @ X, axis=1).mean() / N


def rademacher_dogrusal_mc(X, B, T, rng):
    """Aynı nicelik, T rastgele işaret vektörüyle Monte Carlo; (tahmin, standart hata) döndürür."""
    N = X.shape[0]
    S = rng.choice([-1.0, 1.0], size=(T, N))
    deger = B * np.linalg.norm(S @ X, axis=1) / N
    return deger.mean(), deger.std(ddof=1) / sqrt(T)


# ---------------------------------------------------------------- 1
baslik("1. Elle örnek")
X3 = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
S3 = np.array(list(product([-1.0, 1.0], repeat=3)))
for s in S3:
    v = s @ X3
    print(f"sigma={s.astype(int)}  toplam={v}  norm={np.linalg.norm(v):.6f}")
R3 = rademacher_dogrusal_tam(X3, 1.0)
jensen3 = sqrt((X3 ** 2).sum()) / 3
maks3 = np.linalg.norm(X3, axis=1).max() / sqrt(3)
print(f"R_hat (B=1) = {R3:.6f}  Jensen sınırı = {jensen3:.6f}  max||x||/sqrt(N) = {maks3:.6f}")
print(f"sıra tutuyor mu: {R3 <= jensen3 <= maks3}")

tek = np.array([[1.0, -1.0, 1.0]])                    # tek fonksiyon
hepsi = np.array(list(product([-1.0, 1.0], repeat=3)))  # bütün işaret vektörleri
print(f"tek fonksiyonlu sınıf: R = {rademacher_tam(tek):.6f}   bütün işaretler: R = {rademacher_tam(hepsi):.6f}")

N, B, R, rho, c, delta = 10_000, 1.0, 1.0, 1.0, 1.0, 0.05
t1 = 2 * rho * B * R / sqrt(N)
t2 = c * sqrt(2 * log(2 / delta) / N)
print(f"Teorem 26.12 (N={N}, B=R=rho=c=1, delta={delta}): 2 rho B R/sqrt(N) = {t1:.6f}  "
      f"c sqrt(2 ln(2/delta)/N) = {t2:.6f}  toplam = {t1 + t2:.6f}")

x_z = np.array([1.0, 2.0, 3.0])                         # ZHA Teorem 1: d=1, a=1, x_i = <a, z_i>
b_z = np.array([0.5, 1.5, 2.5])                         # b_1 < x_1 < b_2 < x_2 < b_3 < x_3
A_z = np.maximum(x_z[:, None] - b_z[None, :], 0.0)      # A_ij = max(x_i - b_j, 0): alt üçgen
y_z = np.array([1.0, -1.0, 1.0])
w_z = np.linalg.solve(A_z, y_z)
print(f"ZHA Teorem 1: A =\n{A_z}\n  w = {w_z}  A w = {A_z @ w_z}  ağırlık sayısı 2N+d = {2 * 3 + 1}")

for P in (2, 3):
    Phi = np.array([[1.0, 1.0, 1.0], [1.0, 1.1, -1.0]])[:, :P]
    eps = np.array([0.1, -0.1])
    U, s, Vt = np.linalg.svd(Phi, full_matrices=False)
    beta = np.linalg.pinv(Phi) @ eps
    formul = ((U.T @ eps) ** 2 / s ** 2).sum()
    print(f"p={P}: Phi Phi^T özdeğerleri={np.sort(s ** 2)[::-1]}  sigma_min={s[-1]:.6f}  "
          f"kappa={s[0] / s[-1]:.3f}")
    print(f"      beta=pinv(Phi) eps={beta}  ||beta||^2={beta @ beta:.6f}  "
          f"sum (u_i^T eps)^2/sigma_i^2={formul:.6f}")

# ---------------------------------------------------------------- 2
baslik("2. Doğrusal sınıfın ampirik Rademacher karmaşıklığı: Monte Carlo ve sınır")
rng = np.random.default_rng(0)
B, R, T = 1.5, 2.0, 4000
Nler = [10, 20, 50, 100, 200, 500, 1000]
sonuc2 = {}
en_buyuk_ihlal = -np.inf
for d in (1, 10, 1000):
    satirlar = []
    for N in Nler:
        Z = rng.normal(size=(N, d))
        X = R * Z / np.linalg.norm(Z, axis=1, keepdims=True)   # her ||x_i|| = R
        tah, se = rademacher_dogrusal_mc(X, B, T, rng)
        sinir = B * R / sqrt(N)
        en_buyuk_ihlal = max(en_buyuk_ihlal, (tah - 3 * se) - sinir)
        satirlar.append((N, tah, se, sinir))
    sonuc2[d] = satirlar
    print(f"d={d}:")
    for N, tah, se, sinir in satirlar:
        print(f"  N={N:5d}  R_hat={tah:.5f} ± {se:.5f}  BR/sqrt(N)={sinir:.5f}  oran={tah / sinir:.4f}")
    Ns = np.array([r[0] for r in satirlar], float)
    egim = np.polyfit(np.log(Ns), np.log([r[1] for r in satirlar]), 1)[0]
    print(f"  log-log eğim = {egim:.4f}  (kuram -0.5)")
print(f"en büyük (R_hat - 3 SE) - BR/sqrt(N) = {en_buyuk_ihlal:.2e}  (<= 0 olmalı): {en_buyuk_ihlal <= 0}")
print(f"d=1 için kuramsal oran sqrt(2/pi) = {sqrt(2 / pi):.4f} (büyük N limiti)")

# Tam sayım ile Monte Carlo karşılaştırması (N = 12, 4096 işaret)
X12 = rng.normal(size=(12, 5))
tam = rademacher_dogrusal_tam(X12, B)
tah, se = rademacher_dogrusal_mc(X12, B, T, rng)
jensen = B * sqrt((X12 ** 2).sum()) / 12
maks = B * np.linalg.norm(X12, axis=1).max() / sqrt(12)
print(f"N=12, Gauss x: tam={tam:.5f}  MC={tah:.5f} ± {se:.5f}  |fark|/SE={abs(tam - tah) / se:.2f} (< 3 olmalı)")
print(f"            Jensen sınırı={jensen:.5f}  B max||x||/sqrt(N)={maks:.5f}  sıra tutuyor: {tam <= jensen <= maks}")

# ---------------------------------------------------------------- 3
baslik("3. Rastgele ReLU öznitelikleri: gerçek ve rastgele etiket (digits, ikili: rakam >= 5)")
veri = load_digits()
x_tum = veri.data / 16.0
rng = np.random.default_rng(1)
sira = rng.permutation(len(x_tum))
Ntr, Nte = 300, 1000
itr, ite = sira[:Ntr], sira[Ntr:Ntr + Nte]
ort = x_tum[itr].mean(axis=0)
x_tum = x_tum - ort
x_tum = x_tum / np.linalg.norm(x_tum[itr], axis=1).mean()    # ortalama ||x|| = 1
y_tum = np.where(veri.target >= 5, 1.0, -1.0)
y_rast = rng.choice([-1.0, 1.0], size=Ntr)                   # rastgele eğitim etiketi
din = x_tum.shape[1]


def oznitelik(x, V, b):
    """phi(x) = max(V x + b, 0) / sqrt(p): rastgele ve sabit birinci katman."""
    return np.maximum(x @ V.T + b, 0.0) / sqrt(V.shape[0])


def srm_siniri(w_norm, R, N, delta=0.05):
    """UML Teorem 26.14 ispatındaki birleşim: i = max(1, ceil(log2 ||w||)), B_i = 2^i, delta_i = delta/(2 i^2)."""
    i = max(1, ceil(log2(w_norm)))
    return 2 * 2 ** i * R / sqrt(N) + sqrt(2 * log(4 * i ** 2 / delta) / N)


p_izgara = [30, 75, 150, 240, 285, 300, 315, 360, 450, 600, 1200, 3000, 6000]
tohumlar = range(5)
tablo = {"gercek": [], "rastgele": []}
for p in p_izgara:
    for ad, ytr in (("gercek", y_tum[itr]), ("rastgele", y_rast)):
        olc = []
        for t in tohumlar:
            r = np.random.default_rng(100 + t)
            V = r.normal(size=(p, din)) * 3.0                 # x normu ~1; ölçek 3 ReLU kırılmalarını yayar
            b = r.normal(size=p)
            Ftr = oznitelik(x_tum[itr], V, b)
            w = np.linalg.lstsq(Ftr, ytr, rcond=None)[0]      # p > N: en küçük normlu çözüm
            ftr = Ftr @ w
            fte = oznitelik(x_tum[ite], V, b) @ w
            R_tum = np.linalg.norm(oznitelik(x_tum, V, b), axis=1).max()
            olc.append((np.mean((ftr - ytr) ** 2), np.mean(np.sign(ftr) != ytr),
                        np.mean(np.sign(fte) != y_tum[ite]), np.linalg.norm(w), R_tum))
        tablo[ad].append(np.mean(olc, axis=0))
print(" p/N    | gerçek: eğt MSE  eğt hata  test hata  ||w||    | rastgele: eğt MSE  eğt hata  test hata  ||w||")
for k, p in enumerate(p_izgara):
    g, r_ = tablo["gercek"][k], tablo["rastgele"][k]
    print(f" {p / Ntr:6.2f} | {g[0]:.2e}  {g[1]:.4f}  {g[2]:.4f}  {g[3]:9.2f} | "
          f"{r_[0]:.2e}  {r_[1]:.4f}  {r_[2]:.4f}  {r_[3]:9.2f}")
esik_ustu = [k for k, p in enumerate(p_izgara) if p >= Ntr]
maks_hata = max(max(tablo[a][k][1] for k in esik_ustu) for a in tablo)
maks_mse = max(max(tablo[a][k][0] for k in esik_ustu) for a in tablo)
print(f"p >= N: en büyük eğitim sınıflama hatası = {maks_hata:.4f} (0 olmalı), en büyük eğitim MSE = {maks_mse:.2e}")

k4 = p_izgara.index(1200)
for ad in tablo:
    mse, eh, th, wn, Rt = tablo[ad][k4]
    print(f"p=1200 ({ad}): ||w||={wn:.2f}  R={Rt:.4f}  R||w||={Rt * wn:.2f}  "
          f"SRM sınırı (0-1 test hatası için) = {srm_siniri(wn, Rt, Ntr):.2f}  ölçülen test hatası = {th:.4f}")

print("Kısmi bozulma, p = 1200 (5 tohum):")
for oran in (0.0, 0.25, 0.5, 0.75, 1.0):
    olc = []
    for t in tohumlar:
        r = np.random.default_rng(200 + t)
        ytr = y_tum[itr].copy()
        maske = r.random(Ntr) < oran
        ytr[maske] = r.choice([-1.0, 1.0], size=maske.sum())    # bozulan etiket yeniden rastgele çekilir
        V = r.normal(size=(1200, din)) * 3.0
        b = r.normal(size=1200)
        Ftr = oznitelik(x_tum[itr], V, b)
        w = np.linalg.lstsq(Ftr, ytr, rcond=None)[0]
        olc.append((np.mean(np.sign(Ftr @ w) != ytr),
                    np.mean(np.sign(oznitelik(x_tum[ite], V, b) @ w) != y_tum[ite]), np.linalg.norm(w)))
    eh, th, wn = np.mean(olc, axis=0)
    print(f"  bozulma={oran:.2f}: eğt hata={eh:.4f}  test hata={th:.4f}  ||w||={wn:.2f}")

# ---------------------------------------------------------------- 4
baslik("4. Eşikte sigma_min ve varyans: izotropik doğrusal model (HMRT Teorem 1, Önsav 1)")
rng = np.random.default_rng(2)
n, sigma, r_beta = 200, 1.0, 1.0
gammalar = [0.25, 0.5, 0.8, 0.9, 0.95, 1.0, 1.05, 1.1, 1.25, 1.5, 2.0, 4.0]
sonuc4 = []
for g in gammalar:
    p = int(round(g * n))
    smin, var, bias = [], [], []
    for _ in range(20):
        X = rng.normal(size=(n, p))
        s = np.linalg.svd(X, compute_uv=False)
        s = s[s > 1e-10 * s[0]]
        smin.append(s[-1])
        var.append(sigma ** 2 * np.sum(1 / s ** 2))            # sigma^2 Tr((X^T X)^+)
        beta = rng.normal(size=p)
        beta *= r_beta / np.linalg.norm(beta)
        bh = np.linalg.pinv(X) @ (X @ beta)                    # gürültüsüz kısım: izdüşüm
        bias.append(np.sum((beta - bh) ** 2))                  # beta^T Pi beta
    kuram_v = sigma ** 2 * g / (1 - g) if g < 1 else (np.inf if g == 1 else sigma ** 2 / (g - 1))
    kuram_b = 0.0 if g <= 1 else r_beta ** 2 * (1 - 1 / g)
    sonuc4.append((g, p, np.mean(smin), abs(sqrt(p) - sqrt(n)), np.mean(var), kuram_v,
                   np.mean(bias), kuram_b))
print(" gamma    p  sigma_min  |sqrt(p)-sqrt(n)|   varyans     HMRT(8) varyans   bias     HMRT bias")
for g, p, sm, mp, v, kv, bi, kb in sonuc4:
    print(f" {g:5.2f} {p:4d}  {sm:9.4f}  {mp:9.4f}        {v:11.4f}  {kv:11.4f}      {bi:.4f}   {kb:.4f}")

X = rng.normal(size=(n, 210))
U, s, Vt = np.linalg.svd(X, full_matrices=False)
E = rng.normal(size=(20_000, n)) * sigma
B_g = E @ np.linalg.pinv(X).T                                # her satır: X^+ eps
mc = np.mean(np.sum(B_g ** 2, axis=1))
formul = np.mean(np.sum(((E @ U) / s) ** 2, axis=1))
print(f"p=210, n=200: E||X^+ eps||^2 (20000 gürültü) = {mc:.4f}  "
      f"ort sum (u_i^T eps)^2/sigma_i^2 = {formul:.4f}  sigma^2 sum 1/sigma_i^2 = {sigma ** 2 * np.sum(1 / s ** 2):.4f}")
print(f"  kappa(X) = {s[0] / s[-1]:.2f}; en küçük 3 tekil değerin varyans payı = "
      f"{np.sum(1 / s[-3:] ** 2) / np.sum(1 / s ** 2):.3f}")

baslik("5. Rastgele öznitelik modeli (HMRT Teorem 8): saf doğrusal olmayan phi, gamma > 1 varyansı")
rng = np.random.default_rng(3)
d_z, n_te = 100, 4000
m1, s1 = sqrt(2 / pi), sqrt(1 - 2 / pi)


def phi(t):
    return (np.abs(t) - m1) / s1                             # E phi(G)=0, E phi(G)^2=1, E G phi(G)=0


G = rng.normal(size=2_000_000)
print(f"Standartlaştırma denetimi (2e6 örnek): E phi={phi(G).mean():.4f}  E phi^2={np.mean(phi(G) ** 2):.4f}  "
      f"E G phi={np.mean(G * phi(G)):.4f}")
sonuc5 = []
for g in [1.25, 1.5, 2.0, 3.0, 5.0]:
    p = int(round(g * n))
    v_nl, v_l = [], []
    for _ in range(10):
        W = rng.normal(size=(p, d_z)) / sqrt(d_z)
        Xn = phi(rng.normal(size=(n, d_z)) @ W.T)
        X0 = phi(rng.normal(size=(n_te, d_z)) @ W.T)
        Pn = np.linalg.pinv(Xn)                               # p x n
        v_nl.append(sigma ** 2 * np.sum((X0 @ Pn) ** 2) / n_te)   # sigma^2 E_x0 ||X^{+T} x0||^2
        Xl = rng.normal(size=(n, p))
        s = np.linalg.svd(Xl, compute_uv=False)
        v_l.append(sigma ** 2 * np.sum(1 / s ** 2))
    sonuc5.append((g, np.mean(v_nl), np.mean(v_l), sigma ** 2 / (g - 1)))
print(" gamma   doğrusal olmayan V   doğrusal V   sigma^2/(gamma-1)")
for g, vn, vl, k in sonuc5:
    print(f" {g:5.2f}   {vn:10.4f}          {vl:8.4f}     {k:8.4f}")
fark = max(abs(vn - k) / k for g, vn, vl, k in sonuc5)
print(f"en büyük göreli fark (doğrusal olmayan - kuram) / kuram = {fark:.3f} (n=200 sonlu; eşik 0.25)")

# ---------------------------------------------------------------- grafikler
fig, ax = plt.subplots(figsize=(6.4, 4.2))
renk = {1: "C0", 10: "C1", 1000: "C2"}
for d, satirlar in sonuc2.items():
    Ns = [r[0] for r in satirlar]
    ax.errorbar(Ns, [r[1] for r in satirlar], yerr=[3 * r[2] for r in satirlar], fmt="o-", ms=4,
                color=renk[d], label=f"Monte Carlo, d = {d}")
Ns = np.array(Nler, float)
ax.plot(Ns, B * R / np.sqrt(Ns), "k--", label=r"sınır $BR/\sqrt{N}$")
ax.plot(Ns, sqrt(2 / pi) * B * R / np.sqrt(Ns), "k:", label=r"$\sqrt{2/\pi}\,BR/\sqrt{N}$ (d = 1 limiti)")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("örnek sayısı N"); ax.set_ylabel("ampirik Rademacher karmaşıklığı")
ax.set_title("‖w‖ ≤ B = 1,5;  ‖x_i‖ = R = 2")
ax.legend(fontsize=8); ax.grid(True, which="both", alpha=0.3)
fig.tight_layout(); fig.savefig(CIKTI / "0013_rademacher_mc.png", dpi=130); plt.close(fig)

fig, axs = plt.subplots(1, 2, figsize=(10, 4))
oranlar = np.array(p_izgara) / Ntr
for ad, etiket, rk in (("gercek", "gerçek etiket", "C0"), ("rastgele", "rastgele etiket", "C3")):
    a = np.array(tablo[ad])
    axs[0].plot(oranlar, a[:, 1], "o--", color=rk, ms=4, label=f"eğitim, {etiket}")
    axs[0].plot(oranlar, a[:, 2], "o-", color=rk, ms=4, label=f"test, {etiket}")
    axs[1].plot(oranlar, a[:, 3], "o-", color=rk, ms=4, label=etiket)
for a_ in axs:
    a_.axvline(1.0, color="k", lw=0.8, ls=":")
    a_.set_xscale("log"); a_.set_xlabel("p / N"); a_.grid(True, which="both", alpha=0.3)
axs[0].set_ylabel("sınıflama hatası"); axs[0].legend(fontsize=8); axs[0].set_title("hata (N = 300, 5 tohum)")
axs[1].set_yscale("log"); axs[1].set_ylabel("‖w‖ (en küçük normlu çözüm)"); axs[1].legend(fontsize=8)
axs[1].set_title("çözüm normu")
fig.tight_layout(); fig.savefig(CIKTI / "0013_rastgele_etiket.png", dpi=130); plt.close(fig)

fig, axs = plt.subplots(1, 2, figsize=(10, 4))
a4 = np.array([r for r in sonuc4], dtype=float)
axs[0].plot(a4[:, 0], a4[:, 2], "o-", ms=4, label=r"ölçülen $\sigma_{min}(X)$")
axs[0].plot(a4[:, 0], a4[:, 3], "k--", label=r"$|\sqrt{p}-\sqrt{N}|$")
axs[0].axvline(1.0, color="k", lw=0.8, ls=":")
axs[0].set_xscale("log"); axs[0].set_xlabel(r"$\gamma = p/N$"); axs[0].set_title("en küçük tekil değer, N = 200")
axs[0].legend(fontsize=8); axs[0].grid(True, which="both", alpha=0.3)
gg = np.linspace(0.2, 0.97, 100); gu = np.linspace(1.03, 5.5, 100)
axs[1].plot(gg, gg / (1 - gg), "k--", lw=1, label="HMRT (8) varyans")
axs[1].plot(gu, 1 / (gu - 1), "k--", lw=1)
mask = a4[:, 0] != 1.0
axs[1].plot(a4[mask, 0], a4[mask, 4], "o", ms=5, label="doğrusal, ölçülen")
a5 = np.array(sonuc5)
axs[1].plot(a5[:, 0], a5[:, 1], "s", ms=5, color="C3", label="rastgele öznitelik (|t| tabanlı), ölçülen")
axs[1].axvline(1.0, color="k", lw=0.8, ls=":")
axs[1].set_xscale("log"); axs[1].set_yscale("log"); axs[1].set_xlabel(r"$\gamma = p/N$")
axs[1].set_title(r"en küçük normlu çözümün varyansı, $\sigma^2 = 1$")
axs[1].legend(fontsize=8); axs[1].grid(True, which="both", alpha=0.3)
for a_ in axs:                                              # log eksende üst üste binen ara etiketleri kaldır
    a_.set_xticks([0.25, 0.5, 1, 2, 4], ["0,25", "0,5", "1", "2", "4"])
    a_.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
fig.tight_layout(); fig.savefig(CIKTI / "0013_esik.png", dpi=130); plt.close(fig)
print("\nPNG: 0013_rademacher_mc.png 0013_rastgele_etiket.png 0013_esik.png")
