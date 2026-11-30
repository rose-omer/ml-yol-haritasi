"""Ders 0014 — Proje: rastgele özniteliklerle double descent (double_descent).

Çalıştırma: asama-1/.venv/Scripts/python.exe kod/0014_double_descent.py
Yalnız CPU; tohum sabit. Grafikler kod/cikti/ altına PNG olarak yazılır.

Bölümler:
  1. Elle örnek: en küçük normlu çözüm, eşikte koşul sayısı, ridge süzgeci, gürültü momentleri
  2. Veri ve öznitelik üreteci (doğrusal olmayan hedef, oranı ayarlanır etiket gürültüsü)
  3. Ana tarama: N in {100, 200, 400}, p/N in [0.1; 10], 10 tohum (çıktı 1 ve 3)
  4. Daha çok veri zarar verir: ortak p ızgarası ve sabit p'de N taraması (çıktı 2)
  5. Ridge: lambda ızgarası ve en iyi lambda eğrisi (çıktı 4)
  6. Etiket gürültüsü oranı ve tepe yüksekliği (çıktı 5)
"""
import os
import time
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"        # küçük SVD'lerde tek iş parçacığı ~10 kat hızlı
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CIKTI = Path(__file__).parent / "cikti"
CIKTI.mkdir(exist_ok=True)
BASLA = time.perf_counter()


def baslik(metin):
    print(f"\n=== {metin} ===")


def gecti(kosul):
    return "geçti" if kosul else "KALDI"


# ---------------------------------------------------------------- 1. Elle örnek
baslik("1a. Elle örnek: en küçük normlu çözüm (N=2, p=3)")
Phi = np.array([[1.0, 0.0, 2.0],
                [0.0, 1.0, 0.0]])
y = np.array([1.0, 2.0])
G = Phi @ Phi.T                                 # N x N Gram matrisi
alfa = np.linalg.solve(G, y)                    # (Phi Phi^T)^{-1} y
theta = Phi.T @ alfa                            # Phi^T alfa: satır uzayında
print("Phi Phi^T =", G.tolist())
print("alfa =", alfa, " theta =", theta, " ||theta||^2 =", theta @ theta)
print("Phi theta =", Phi @ theta)
print("pinv:", np.linalg.pinv(Phi) @ y)
print("lstsq:", np.linalg.lstsq(Phi, y, rcond=None)[0])
theta2 = np.array([1.0, 2.0, 0.0])              # başka bir tam çözüm
fark = theta2 - theta
print("öbür çözüm theta' =", theta2, " ||theta'||^2 =", theta2 @ theta2)
print("Phi (theta'-theta) =", Phi @ fark, " (theta'-theta).theta =", fark @ theta)

baslik("1b. Elle örnek: eşikte (p=N=2) koşul sayısı ve norm")
Phi2 = np.array([[1.0, 1.0],
                 [1.0, 1.1]])
y2 = np.array([1.0, 1.2])
s2 = np.linalg.svd(Phi2, compute_uv=False)
th2 = np.linalg.solve(Phi2, y2)
th2b = np.linalg.solve(Phi2, y2 + np.array([0.0, 0.1]))
print(f"tekil değerler = {s2[0]:.6f}, {s2[1]:.6f}  koşul sayısı = {s2[0] / s2[1]:.4f}")
print("theta =", th2, f" ||theta|| = {np.linalg.norm(th2):.6f}")
print("y2'ye +0.1 eklenince theta =", th2b, " değişim =", th2b - th2)
Phi3 = np.array([[1.0, 1.0, 1.0],
                 [1.0, 1.1, -1.0]])             # üçüncü öznitelik eklendi (p=3 > N=2)
G3 = Phi3 @ Phi3.T
a3 = np.linalg.solve(G3, y2)
th3 = Phi3.T @ a3
s3 = np.linalg.svd(Phi3, compute_uv=False)
print("p=3: Phi Phi^T =", G3.tolist(), f" det = {np.linalg.det(G3):.4f}")
print("alfa =", a3, " theta =", th3, f" ||theta|| = {np.linalg.norm(th3):.6f}")
print(f"p=3: tekil değerler = {s3[0]:.6f}, {s3[1]:.6f}  koşul sayısı = {s3[0] / s3[1]:.4f}")

baslik("1c. Elle örnek: ridge süzgeci sigma/(sigma^2+lambda), lambda=0.01")
lam = 0.01
for s in s2:
    print(f"sigma={s:.6f}  1/sigma={1 / s:.4f}  sigma/(sigma^2+lam)={s / (s * s + lam):.4f}"
          f"  süzgeç sigma^2/(sigma^2+lam)={s * s / (s * s + lam):.5f}")
print(f"en büyük kazanç 1/(2 sqrt(lam)) = {1 / (2 * np.sqrt(lam)):.4f}")
thr = np.linalg.solve(Phi2.T @ Phi2 + lam * np.eye(2), Phi2.T @ y2)
thr_b = np.linalg.solve(Phi2.T @ Phi2 + lam * np.eye(2), Phi2.T @ (y2 + np.array([0.0, 0.1])))
print("ridge theta =", thr, " +0.1 sonrası değişim =", thr_b - thr)

baslik("1d. Elle örnek: etiket gürültüsü momentleri (rho=0.2, s^2=1, f=0.5)")
rho, s_kare, f0 = 0.2, 1.0, 0.5
print(f"kuram: E[y|x] = {(1 - rho) * f0:.4f}  Var(y|x) = {rho * s_kare + rho * (1 - rho) * f0**2:.4f}")
rng_e = np.random.default_rng(7)
M = 2_000_000
degis = rng_e.random(M) < rho
yy = np.where(degis, rng_e.normal(0.0, np.sqrt(s_kare), M), f0)
print(f"Monte Carlo (M={M}): ortalama = {yy.mean():.4f}  varyans = {yy.var():.4f}")


# ---------------------------------------------------------------- 2. Veri ve öznitelik
d = 10
N_TEST = 1000
TOHUMLAR = range(10)
yon = np.linalg.qr(np.random.default_rng(12345).normal(size=(d, 2)))[0]
a_yon, b_yon = yon[:, 0], yon[:, 1]             # birim ve dik iki yön


def hedef(X):
    """Doğrusal olmayan hedef: sin(a.x) + ((b.x)^2 - 1)/2. x ~ N(0, I) için ortalama 0."""
    return np.sin(X @ a_yon) + 0.5 * ((X @ b_yon) ** 2 - 1)


def veri(rng, N, rho):
    """Eğitim: oranı rho olan etiketler N(0,1) ile değişir. Test: temiz hedef."""
    X = rng.normal(size=(N, d))
    f = hedef(X)
    degis = rng.random(N) < rho
    y = np.where(degis, rng.normal(size=N), f)
    Xt = rng.normal(size=(N_TEST, d))
    return X, y, Xt, hedef(Xt)


def oznitelik(rng, p):
    """Rastgele ReLU öznitelikleri: phi_j(x) = max(0, w_j.x) / sqrt(p), w_j ~ N(0, I/d), sabit."""
    W = rng.normal(0.0, 1.0 / np.sqrt(d), size=(d, p))
    return lambda X: np.maximum(X @ W, 0.0) / np.sqrt(p)


def svd_coz(Phi, y, lamlar):
    """Tek SVD'den lambda=0 (en küçük norm) ve ridge çözümleri."""
    U, s, Vt = np.linalg.svd(Phi, full_matrices=False)
    tol = s.max() * max(Phi.shape) * np.finfo(float).eps
    uy = U.T @ y
    cozumler = []
    for lam in lamlar:
        if lam == 0:
            g = np.where(s > tol, 1.0 / np.where(s > tol, s, 1.0), 0.0)
        else:
            g = s / (s * s + lam)
        cozumler.append(Vt.T @ (g * uy))
    return s, cozumler


baslik("2. Veri: hedef varyansı ve gürültü")
Xb = np.random.default_rng(99).normal(size=(200_000, d))
fb = hedef(Xb)
print(f"d={d}  E[f]={fb.mean():.4f}  Var[f]={fb.var():.4f}  (kuram: 0 ve (1-e^-2)/2+1/2={(1 - np.exp(-2)) / 2 + 0.5:.4f})")


# ---------------------------------------------------------------- 3. Ana tarama
RHO = 0.2
NLER = (100, 200, 400)
GAMMA = np.unique(np.round(np.concatenate([
    np.geomspace(0.1, 10, 21),
    [0.8, 0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.15, 1.2, 1.25]]), 4))
baslik(f"3. Ana tarama: rho={RHO}, {len(GAMMA)} gamma, {len(TOHUMLAR)} tohum, N_test={N_TEST}")
ana = {}
pinv_lstsq_max = 0.0
artik_max = 0.0
sat_uzay_max = 0.0
for N in NLER:
    sonuc = np.zeros((len(GAMMA), len(TOHUMLAR), 4))   # test, kosul, norm, egitim
    for i, g in enumerate(GAMMA):
        p = int(round(g * N))
        for j, t in enumerate(TOHUMLAR):
            rng = np.random.default_rng([N, p, t])
            X, y, Xt, ft = veri(rng, N, RHO)
            phi = oznitelik(rng, p)
            Phi, Phit = phi(X), phi(Xt)
            th_pinv = np.linalg.pinv(Phi) @ y
            th_lstsq = np.linalg.lstsq(Phi, y, rcond=None)[0]
            s = np.linalg.svd(Phi, compute_uv=False)
            fark = np.linalg.norm(th_pinv - th_lstsq) / np.linalg.norm(th_pinv)
            pinv_lstsq_max = max(pinv_lstsq_max, fark)
            if p > N:                                   # interpolasyon ve satır uzayı denetimi
                artik_max = max(artik_max, np.max(np.abs(Phi @ th_pinv - y)))
                th_sat = Phi.T @ np.linalg.solve(Phi @ Phi.T, y)
                sat_uzay_max = max(sat_uzay_max, np.linalg.norm(th_sat - th_pinv) / np.linalg.norm(th_pinv))
            sonuc[i, j] = (np.mean((Phit @ th_pinv - ft) ** 2), s[0] / s[-1],
                           np.linalg.norm(th_pinv), np.mean((Phi @ th_pinv - y) ** 2))
    ana[N] = sonuc
print(f"pinv ile lstsq arasında en büyük göreli fark: {pinv_lstsq_max:.2e}  (eşik 1e-6: {gecti(pinv_lstsq_max < 1e-6)})")
print(f"p>N'de en büyük |Phi theta - y|: {artik_max:.2e}  (eşik 1e-8: {gecti(artik_max < 1e-8)})")
print(f"p>N'de Phi^T (Phi Phi^T)^-1 y ile pinv farkı: {sat_uzay_max:.2e}  (eşik 1e-6: {gecti(sat_uzay_max < 1e-6)})")

print("\nçıktı 1: ortalama test MSE ± standart sapma (seçili gamma)")
SECILI = [0.1, 0.5, 0.8, 0.9, 0.95, 1.0, 1.05, 1.1, 1.25, 2.0, 5.0, 10.0]
print("gamma  " + "  ".join(f"N={N:<26d}" for N in NLER))
for g in SECILI:
    i = int(np.argmin(np.abs(GAMMA - g)))
    print(f"{GAMMA[i]:5.2f}  " + "  ".join(
        f"{ana[N][i, :, 0].mean():9.3f} ± {ana[N][i, :, 0].std():9.3f} (med {np.median(ana[N][i, :, 0]):7.3f})"
        for N in NLER))
for N in NLER:
    ort = ana[N][:, :, 0].mean(axis=1)
    i_tepe = int(np.argmax(ort))
    i1 = int(np.argmin(np.abs(GAMMA - 1.0)))
    sol = GAMMA < 0.8
    print(f"N={N}: tepe gamma={GAMMA[i_tepe]:.2f} (p={int(round(GAMMA[i_tepe] * N))}), "
          f"tepe MSE={ort[i_tepe]:.3f}; U dibi (gamma<0.8) {ort[sol].min():.3f} @ gamma={GAMMA[sol][np.argmin(ort[sol])]:.2f}; "
          f"gamma=10'da {ort[-1]:.3f}; |gamma_tepe-1|<=0.05: {gecti(abs(GAMMA[i_tepe] - 1) <= 0.05)}; "
          f"ikinci iniş U dibinin altında: {gecti(ort[-1] < ort[sol].min())}")
    egitim = ana[N][:, :, 3].mean(axis=1)
    print(f"        eğitim MSE: gamma=0.5'te {egitim[np.argmin(np.abs(GAMMA - 0.5))]:.3f}, "
          f"gamma=0.95'te {egitim[np.argmin(np.abs(GAMMA - 0.95))]:.4f}, gamma>1'de en büyük {egitim[GAMMA > 1].max():.1e}")

fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=120)
for N, renk in zip(NLER, ("C0", "C1", "C2")):
    ort, std = ana[N][:, :, 0].mean(axis=1), ana[N][:, :, 0].std(axis=1)
    ax.plot(GAMMA, ort, "o-", ms=3, color=renk, label=f"N = {N}")
    ax.fill_between(GAMMA, np.maximum(ort - std, ort / 3), ort + std, color=renk, alpha=0.15)
ax.axvline(1.0, color="k", ls="--", lw=1)
ax.text(1.06, 0.93, "p = N (interpolasyon eşiği)", transform=ax.get_xaxis_transform(), fontsize=9)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("p / N (öznitelik sayısı / örnek sayısı)"); ax.set_ylabel("test MSE (temiz hedef)")
ax.set_title(f"Çıktı 1: rastgele ReLU öznitelikleri, en küçük normlu çözüm, rho = {RHO}")
ax.legend(); fig.tight_layout(); fig.savefig(CIKTI / "0014_kapasite_test.png"); plt.close(fig)

baslik("3b. Çıktı 3: koşul sayısı ve çözüm normu (N=200, medyan)")
print("gamma   koşul sayısı   ||theta||")
for g in [0.5, 0.8, 0.9, 0.95, 1.0, 1.05, 1.1, 1.25, 2.0, 5.0]:
    i = int(np.argmin(np.abs(GAMMA - g)))
    print(f"{GAMMA[i]:5.2f}  {np.median(ana[200][i, :, 1]):12.1f}  {np.median(ana[200][i, :, 2]):10.2f}")
for N in NLER:
    kos = np.median(ana[N][:, :, 1], axis=1)
    nor = np.median(ana[N][:, :, 2], axis=1)
    print(f"N={N}: koşul sayısı tepesi gamma={GAMMA[np.argmax(kos)]:.2f} ({kos.max():.3g}), "
          f"norm tepesi gamma={GAMMA[np.argmax(nor)]:.2f} ({nor.max():.3g}); "
          f"ikisi de gamma=1'de: {gecti(GAMMA[np.argmax(kos)] == 1.0 and GAMMA[np.argmax(nor)] == 1.0)}")
ort200 = ana[200][:, :, 0].mean(axis=1)
nor200 = np.median(ana[200][:, :, 2], axis=1)
r = np.corrcoef(np.log(ort200), np.log(nor200))[0, 1]
print(f"N=200: log(test MSE) ile log(||theta||) korelasyonu = {r:.3f}")

fig, axs = plt.subplots(1, 2, figsize=(10, 4), dpi=120)
for N, renk in zip(NLER, ("C0", "C1", "C2")):
    axs[0].plot(GAMMA, np.median(ana[N][:, :, 1], axis=1), "o-", ms=3, color=renk, label=f"N = {N}")
    axs[1].plot(GAMMA, np.median(ana[N][:, :, 2], axis=1), "o-", ms=3, color=renk, label=f"N = {N}")
for ax, ad in zip(axs, ("koşul sayısı sigma_max / sigma_min", "çözüm normu ||theta||")):
    ax.axvline(1.0, color="k", ls="--", lw=1)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("p / N"); ax.set_title(ad)
    ax.legend(fontsize=8)
fig.suptitle("Çıktı 3: eşikte öznitelik matrisinin koşul sayısı ve çözüm normu (10 tohumun medyanı)")
fig.tight_layout(); fig.savefig(CIKTI / "0014_kosul_norm.png"); plt.close(fig)


# ---------------------------------------------------------------- 4. Daha çok veri zarar verir
baslik("4a. Çıktı 2: ortak p ızgarasında üç N")
P_ORTAK = np.unique(np.round(np.geomspace(20, 2000, 31)).astype(int))
P_ORTAK = np.unique(np.concatenate([P_ORTAK, [100, 200, 400]]))
ortak = {}
for N in NLER:
    e = np.zeros((len(P_ORTAK), len(TOHUMLAR)))
    for i, p in enumerate(P_ORTAK):
        for j, t in enumerate(TOHUMLAR):
            rng = np.random.default_rng([7, N, int(p), t])
            X, y, Xt, ft = veri(rng, N, RHO)
            phi = oznitelik(rng, int(p))
            th = np.linalg.lstsq(phi(X), y, rcond=None)[0]
            e[i, j] = np.mean((phi(Xt) @ th - ft) ** 2)
    ortak[N] = e
anlamli = {}
for kucuk, buyuk in ((100, 200), (200, 400), (100, 400)):
    mk, mb = ortak[kucuk].mean(axis=1), ortak[buyuk].mean(axis=1)
    sh = np.sqrt(ortak[kucuk].var(axis=1) / len(TOHUMLAR) + ortak[buyuk].var(axis=1) / len(TOHUMLAR))
    zarar = mb > mk + 2 * sh
    anlamli[(kucuk, buyuk)] = zarar
    if zarar.any():
        print(f"N={buyuk}, N={kucuk}'den kötü (fark > 2 standart hata): p = {P_ORTAK[zarar].tolist()}")
    else:
        print(f"N={buyuk} hiçbir p'de N={kucuk}'den anlamlı kötü değil")
i400 = int(np.where(P_ORTAK == 400)[0][0])
print(f"p=400: test MSE N=100 {ortak[100][i400].mean():.3f}, N=200 {ortak[200][i400].mean():.3f}, "
      f"N=400 {ortak[400][i400].mean():.3f}; N=400 en kötü: {gecti(ortak[400][i400].mean() > ortak[200][i400].mean())}")

baslik("4b. Çıktı 2: sabit p=200'de örnek sayısı taraması (örnek-bazlı)")
P_SABIT = 200
NLER_S = np.array([20, 40, 60, 80, 100, 120, 140, 160, 180, 190, 200, 210, 220, 250, 300, 400, 600, 800, 1200])
orn = np.zeros((len(NLER_S), len(TOHUMLAR)))
for i, N in enumerate(NLER_S):
    for j, t in enumerate(TOHUMLAR):
        rng = np.random.default_rng([11, int(N), t])
        X, y, Xt, ft = veri(rng, int(N), RHO)
        phi = oznitelik(rng, P_SABIT)
        th = np.linalg.lstsq(phi(X), y, rcond=None)[0]
        orn[i, j] = np.mean((phi(Xt) @ th - ft) ** 2)
print("N      test MSE")
for N, e in zip(NLER_S, orn):
    print(f"{N:5d}  {e.mean():8.3f} ± {e.std():.3f}")
m = orn.mean(axis=1)
print(f"en kötü N = {NLER_S[np.argmax(m)]} (p = {P_SABIT}); N=100'den 200'e MSE {m[NLER_S == 100][0]:.3f} -> "
      f"{m[NLER_S == 200][0]:.3f}: daha çok veri zarar verdi: {gecti(m[NLER_S == 200][0] > m[NLER_S == 100][0])}")

fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), dpi=120)
for N, renk in zip(NLER, ("C0", "C1", "C2")):
    axs[0].plot(P_ORTAK, ortak[N].mean(axis=1), "o-", ms=3, color=renk, label=f"N = {N}")
    axs[0].axvline(N, color=renk, ls=":", lw=1)
adim = np.sqrt(1.166)                                   # ızgara oranının karekökü: yarım hücre
for k, p in enumerate(P_ORTAK[anlamli[(200, 400)]]):
    axs[0].axvspan(p / adim, p * adim, color="C3", alpha=0.12, lw=0,
                   label="N=400, N=200'den kötü (> 2 std. hata)" if k == 0 else None)
axs[0].set_xscale("log"); axs[0].set_yscale("log"); axs[0].set_xlabel("öznitelik sayısı p")
axs[0].set_ylabel("test MSE"); axs[0].set_title("model-bazlı: aynı p, farklı N")
axs[0].legend(fontsize=8, loc="upper left")
axs[1].errorbar(NLER_S, orn.mean(axis=1), yerr=orn.std(axis=1), fmt="o-", ms=3, capsize=2)
axs[1].axvline(P_SABIT, color="k", ls="--", lw=1)
axs[1].set_xscale("log"); axs[1].set_yscale("log"); axs[1].set_xlabel("örnek sayısı N")
axs[1].set_title(f"örnek-bazlı: p = {P_SABIT} sabit")
fig.suptitle("Çıktı 2: daha çok veri zarar verir bölgesi")
fig.tight_layout(); fig.savefig(CIKTI / "0014_veri_zarar.png"); plt.close(fig)


# ---------------------------------------------------------------- 5. Ridge
baslik("5. Çıktı 4: ridge lambda ile tepenin sönmesi (N=200)")
LAMLAR = np.concatenate([[0.0], np.geomspace(1e-5, 10, 13)])
N = 200
rid = np.zeros((len(GAMMA), len(TOHUMLAR), len(LAMLAR)))
for i, g in enumerate(GAMMA):
    p = int(round(g * N))
    for j, t in enumerate(TOHUMLAR):
        rng = np.random.default_rng([N, p, t])          # ana taramayla aynı veri ve öznitelik
        X, y, Xt, ft = veri(rng, N, RHO)
        phi = oznitelik(rng, p)
        s, cozumler = svd_coz(phi(X), y, LAMLAR)
        Phit = phi(Xt)
        rid[i, j] = [np.mean((Phit @ th - ft) ** 2) for th in cozumler]
fark_ana = np.max(np.abs(rid[:, :, 0] - ana[200][:, :, 0]) / ana[200][:, :, 0])
print(f"lambda=0 SVD çözümü ile ana tarama (pinv) arasında en büyük göreli test MSE farkı: {fark_ana:.1e}")
ort = rid.mean(axis=1)                                   # gamma x lambda
i1 = int(np.argmin(np.abs(GAMMA - 1.0)))
print("lambda      MSE(gamma=1)  min_gamma MSE   tepe oranı MSE(1)/min")
for k, lam in enumerate(LAMLAR):
    print(f"{lam:9.1e}  {ort[i1, k]:11.3f}  {ort[:, k].min():12.3f}  {ort[i1, k] / ort[:, k].min():10.2f}")
en_iyi_k = np.argmin(ort, axis=1)
en_iyi = ort[np.arange(len(GAMMA)), en_iyi_k]
print("\ngamma  en iyi lambda  MSE(en iyi)  MSE(lambda=0)")
for g in SECILI:
    i = int(np.argmin(np.abs(GAMMA - g)))
    print(f"{GAMMA[i]:5.2f}  {LAMLAR[en_iyi_k[i]]:12.1e}  {en_iyi[i]:10.3f}  {ort[i, 0]:12.3f}")
artis = np.diff(en_iyi)
print(f"en iyi lambda eğrisinde en büyük ardışık artış: {artis.max():.4f} "
      f"(göreli {np.max(artis / en_iyi[:-1]):.3f}); tepe oranı {en_iyi[i1] / en_iyi.min():.2f} "
      f"(eşik < 1.5: {gecti(en_iyi[i1] / en_iyi.min() < 1.5)})")
print(f"lambda=0 tepe oranı {ort[i1, 0] / ort[:, 0].min():.2f}; en iyi lambda gamma=1'de "
      f"{LAMLAR[en_iyi_k[i1]]:.1e}, gamma=10'da {LAMLAR[en_iyi_k[-1]]:.1e}")

fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), dpi=120)
for k in (0, 3, 5, 7, 9, 11):
    axs[0].plot(GAMMA, ort[:, k], "o-", ms=2.5, label=f"lambda = {LAMLAR[k]:.0e}" if k else "lambda = 0")
axs[0].plot(GAMMA, en_iyi, "k--", lw=2, label="en iyi lambda (zarf)")
axs[0].axvline(1.0, color="k", ls=":", lw=1)
axs[0].set_xscale("log"); axs[0].set_yscale("log"); axs[0].set_xlabel("p / N"); axs[0].set_ylabel("test MSE")
axs[0].set_title("ridge tepeyi söndürür (N = 200)"); axs[0].legend(fontsize=7)
axs[1].plot(GAMMA, np.where(LAMLAR[en_iyi_k] > 0, LAMLAR[en_iyi_k], 1e-6), "o-", ms=3)
axs[1].axvline(1.0, color="k", ls=":", lw=1)
axs[1].set_xscale("log"); axs[1].set_yscale("log"); axs[1].set_xlabel("p / N")
axs[1].set_title("en iyi lambda (0 ise 1e-6 çizildi)")
fig.suptitle("Çıktı 4: ridge ve en iyi lambda eğrisi")
fig.tight_layout(); fig.savefig(CIKTI / "0014_ridge.png"); plt.close(fig)


# ---------------------------------------------------------------- 6. Etiket gürültüsü
baslik("6. Çıktı 5: etiket gürültüsü oranı ve tepe yüksekliği (N=200, lambda=0)")
RHOLAR = (0.0, 0.1, 0.2, 0.4)
gur = {}
for rh in RHOLAR:
    e = np.zeros((len(GAMMA), len(TOHUMLAR)))
    for i, g in enumerate(GAMMA):
        p = int(round(g * N))
        for j, t in enumerate(TOHUMLAR):
            rng = np.random.default_rng([3, p, t])          # rho'lar aynı X ve W'yi paylaşır
            X, y, Xt, ft = veri(rng, N, rh)
            phi = oznitelik(rng, p)
            th = np.linalg.pinv(phi(X)) @ y
            e[i, j] = np.mean((phi(Xt) @ th - ft) ** 2)
    gur[rh] = e
i09, i11 = int(np.argmin(np.abs(GAMMA - 0.9))), int(np.argmin(np.abs(GAMMA - 1.1)))
print("rho   ortalama(gamma=1)  medyan(gamma=1)  medyan(0.9)  medyan(1.1)  min ortalama  medyan(1)/min  ortalama(gamma=10)")
tepeler = []
for rh in RHOLAR:
    m, med = gur[rh].mean(axis=1), np.median(gur[rh], axis=1)
    tepeler.append(med[i1])
    print(f"{rh:3.1f}  {m[i1]:17.3f}  {med[i1]:15.3f}  {med[i09]:11.3f}  {med[i11]:11.3f}  {m.min():12.3f}"
          f"  {med[i1] / m.min():13.1f}  {m[-1]:18.3f}")
print(f"tepe yüksekliği (medyan, gamma=1) rho ile artıyor: {gecti(all(np.diff(tepeler) > 0))}")
fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=120)
for rh in RHOLAR:
    ax.plot(GAMMA, np.median(gur[rh], axis=1), "o-", ms=3, label=f"rho = {rh}")
ax.axvline(1.0, color="k", ls="--", lw=1)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("p / N"); ax.set_ylabel("test MSE (temiz hedef)")
ax.set_title("Çıktı 5: etiket gürültüsü oranı ve tepe (N = 200, 10 tohumun medyanı)"); ax.legend()
fig.tight_layout(); fig.savefig(CIKTI / "0014_gurultu.png"); plt.close(fig)

print(f"\ntoplam süre: {time.perf_counter() - BASLA:.1f} s")
print("yazıldı: 0014_kapasite_test.png, 0014_kosul_norm.png, 0014_veri_zarar.png, 0014_ridge.png, 0014_gurultu.png")
