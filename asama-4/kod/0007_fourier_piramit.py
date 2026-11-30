"""Ders 0007 — Fourier dönüşümü, örnekleme ve piramitler.

Bölümler:
  1. Elle örnek: N=4 DFT, genlik ve faz, dairesel konvolüsyon, sıfır dolgu, Parseval, örtüşen kosinüs
  2. DFT tanımı: matrisle DFT ve np.fft.fft, ters dönüşüm, birimcillik, 2B ayrılabilirlik, gerçek sinyal simetrisi
  3. FFT: özyinelemeli radix-2 FFT, çarpma sayısı ve süre (DFT matrisi, kendi FFT, np.fft)
  4. Konvolüsyon teoremi: 2B doğrusal ve dairesel konvolüsyon, NumPy FFT ile doğrulama, cv2.filter2D
  5. Süre: çekirdek boyuna göre doğrudan, FFT, cv2.filter2D ve cv2.sepFilter2D
  6. Gauss'un Fourier dönüşümü Gauss'tur; binom çekirdeğinin yanıtı
  7. Frekans alanında alçak, yüksek ve bant geçiren filtre; ideal filtrede halkalanma
  8. Genlik ve faz: iki görüntünün genlik ve fazını takas etmek
  9. Örtüşme: 1B kosinüs; 2B bölge plakası (zone plate) küçültmede ön süzgeç karşılaştırması
 10. Ara değerleme: en yakın, iki doğrusal, iki kübik, INTER_AREA; NumPy ile cv2.resize karşılaştırması
 11. Gauss ve Laplace piramidi: NumPy pyrDown/pyrUp, cv2 ile karşılaştırma, geri kurma, uint8 tuzağı
 12. Faz korelasyonu: NumPy sürümü, cv2.phaseCorrelate, işaret kuralı, alt piksel, titreşim ölçümü, vtest.avi
 13. Çentik filtre: titreyen ışık bantları (çarpımsal), doğrusal ve log alanında çentik
Kamera yok: OpenCV örnek görüntüleri (asama-4/veri/opencv/) ve sentetik veri. Yalnız CPU. Tohum sabit.
"""
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")                      # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np
import scipy
from scipy import ndimage, signal

KOK = Path(__file__).resolve().parent
VERI = KOK.parent / "veri" / "opencv"
CIKTI = KOK / "cikti"
CIKTI.mkdir(exist_ok=True)
np.set_printoptions(precision=4, suppress=True)
rng = np.random.default_rng(0)
cv2.setRNGSeed(0)
T_BASLA = time.perf_counter()


def oku_gri(ad):
    """Örnek görüntüyü gri ve float64 oku; yoksa indirme adresini yazdır."""
    yol = VERI / ad
    if not yol.exists():
        raise SystemExit(f"{yol} yok. İndir: https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/{ad}")
    return cv2.imread(str(yol), cv2.IMREAD_GRAYSCALE).astype(np.float64)


def baslik(s):
    print(f"\n=== {s} ===")


def kfmt(z):
    """Karmaşık sayıyı '-2.000+2.000j' biçiminde yaz; -0'ı 0 yap."""
    re = 0.0 if abs(z.real) < 1e-12 else z.real
    im = 0.0 if abs(z.imag) < 1e-12 else z.imag
    return f"{re:+.3f}{im:+.3f}j"


def olc(f, tekrar=20, isinma=2):
    """Isınma + tekrar; medyan ve p95 (ms)."""
    for _ in range(isinma):
        f()
    t = []
    for _ in range(tekrar):
        t0 = time.perf_counter()
        f()
        t.append((time.perf_counter() - t0) * 1e3)
    return float(np.median(t)), float(np.percentile(t, 95))


def dft_matrisi(N):
    """W[k, n] = exp(-j 2 pi k n / N)  (NumPy kuralı: ileri dönüşümde 1/N yok)."""
    n = np.arange(N)
    return np.exp(-2j * np.pi * np.outer(n, n) / N)


def psnr(a, b, tepe=255.0):
    return 10 * np.log10(tepe**2 / np.mean((a - b) ** 2))


# =========================================================== 1. Elle örnek
baslik("1. Elle örnek: N=4 DFT, konvolüsyon teoremi, Parseval, örtüşme")
x = np.array([1.0, 2.0, 3.0, 4.0])
h = np.array([1.0, 1.0, 0.0, 0.0])
W4 = dft_matrisi(4)
print("W4 (yuvarlanmış gerçek ve sanal kısım):")
print(np.round(W4.real).astype(int))
print(np.round(W4.imag).astype(int))
X = W4 @ x
H = W4 @ h
print("X =", [kfmt(v) for v in X])
print("|X| =", np.round(np.abs(X), 4), " faz (derece) =", np.round(np.degrees(np.angle(X)), 1))
print("H =", [kfmt(v) for v in H])
y_dairesel = np.array([sum(x[m] * h[(n - m) % 4] for m in range(4)) for n in range(4)])
Y = X * H
print("dairesel konvolüsyon (tanımdan) y =", y_dairesel)
print("Y = X*H =", [kfmt(v) for v in Y])
print("DFT(y) =", [kfmt(v) for v in W4 @ y_dairesel])
print("ifft(X*H) =", np.round(np.fft.ifft(Y).real, 10))
print("np.fft.fft(x) ile fark:", np.abs(np.fft.fft(x) - X).max())
lin = np.convolve(x, h)[:5]                # h'nin son sıfırı uzunluğu 7 yapar; ilk 5 eleman yeterli
x5 = np.pad(x, (0, 1)); h5 = np.pad(h[:2], (0, 3))
lin_fft = np.fft.ifft(np.fft.fft(x5) * np.fft.fft(h5)).real
print("doğrusal konvolüsyon np.convolve =", lin, " sıfır dolgulu FFT =", np.round(lin_fft, 10))
print(f"Parseval: sum x^2 = {np.sum(x**2):.1f}, sum |X|^2 / N = {np.sum(np.abs(X)**2) / 4:.1f}")
b_ = np.roll(x, 1)                          # b[n] = x[n-1]: bir örnek sağa kayma
B_ = W4 @ b_
C_ = B_ * X.conj() / np.abs(B_ * X.conj())  # normalleştirilmiş çapraz güç spektrumu
print("b = roll(x, 1) =", b_, " B =", [kfmt(v) for v in B_])
print("C = B conj(X) / |B conj(X)| =", [kfmt(v) for v in C_], " ifft(C) =", np.round(np.fft.ifft(C_).real, 10))
n8 = np.arange(8)
print("cos(2 pi 0.75 n) =", np.round(np.cos(2 * np.pi * 0.75 * n8), 4))
print("cos(2 pi 0.25 n) =", np.round(np.cos(2 * np.pi * 0.25 * n8), 4))

# =========================================================== 2. DFT tanımı
baslik("2. DFT tanımı: matris, ters, birimcillik, 2B ayrılabilirlik, simetri")
N = 256
s = rng.standard_normal(N)
W = dft_matrisi(N)
S = W @ s
print(f"N={N}: |W s - np.fft.fft(s)| en çok = {np.abs(S - np.fft.fft(s)).max():.2e}")
s_geri = (W.conj() @ S) / N               # ters DFT: eşlenik matris ve 1/N
print(f"ters DFT (W^H S / N) - s en çok = {np.abs(s_geri - s).max():.2e}")
U = W / np.sqrt(N)
print(f"birimcillik: ||U^H U - I||_max = {np.abs(U.conj().T @ U - np.eye(N)).max():.2e}")
print(f"Parseval (N={N}): sum s^2 = {np.sum(s**2):.6f}, sum |S|^2/N = {np.sum(np.abs(S)**2) / N:.6f}")
img2 = rng.standard_normal((64, 48))
F_satir_sutun = np.fft.fft(np.fft.fft(img2, axis=1), axis=0)
print(f"2B ayrılabilirlik: |fft2 - satır sonra sütun FFT| en çok = {np.abs(np.fft.fft2(img2) - F_satir_sutun).max():.2e}")
k_ters = (-np.arange(N)) % N
print(f"gerçek sinyal: |S[k] - conj(S[N-k])| en çok = {np.abs(S - S[k_ters].conj()).max():.2e};"
      f" rfft uzunluğu = {np.fft.rfft(s).size} (= N/2+1)")
print(f"S[0] = {S[0].real:.4f} = sum s = {s.sum():.4f};  S[N/2] sanal kısım = {S[N // 2].imag:.1e}")

# =========================================================== 3. FFT
baslik("3. FFT: radix-2, çarpma sayısı ve süre")


def fft_r2(v):
    """Özyinelemeli radix-2 Cooley-Tukey; len(v) ikinin kuvveti."""
    n = v.size
    if n == 1:
        return v.astype(np.complex128)
    E = fft_r2(v[0::2])                     # çift indisler
    O = fft_r2(v[1::2])                     # tek indisler
    w = np.exp(-2j * np.pi * np.arange(n // 2) / n)   # dönme çarpanları W_N^k
    return np.concatenate([E + w * O, E - w * O])


print(f"{'N':>6} {'DFT çarpma N^2':>15} {'FFT çarpma (N/2)log2N':>22} {'oran':>7} "
      f"{'DFT ms med/p95':>16} {'kendi FFT ms med/p95':>21} {'np.fft ms med/p95':>18} {'|kendi-np| en çok':>18}")
for N in (64, 256, 1024, 2048):
    v = rng.standard_normal(N)
    Wn = dft_matrisi(N)
    t_dft = olc(lambda: Wn @ v)
    t_r2 = olc(lambda: fft_r2(v))
    t_np = olc(lambda: np.fft.fft(v))
    carp_dft = N * N
    carp_fft = (N // 2) * int(np.log2(N))
    hata = np.abs(fft_r2(v) - np.fft.fft(v)).max()
    print(f"{N:>6} {carp_dft:>15} {carp_fft:>22} {carp_dft / carp_fft:>7.1f} "
          f"{t_dft[0]:>7.3f} / {t_dft[1]:>6.3f} {t_r2[0]:>10.3f} / {t_r2[1]:>8.3f} {t_np[0]:>8.4f} / {t_np[1]:>7.4f} {hata:>18.2e}")
print("ölçüm: 2 ısınma + 20 tekrar, medyan / p95; DFT süresi yalnız matris-vektör çarpımı (matris önceden kuruldu)")

# =========================================================== 4. Konvolüsyon teoremi (2B)
baslik("4. Konvolüsyon teoremi: 2B doğrulama")
bina = oku_gri("building.jpg")              # 600 x 868
g = bina[:256, 300:556].copy()             # 256 x 256 kesit
k15 = rng.standard_normal((15, 15))
# 4a doğrusal konvolüsyon: sıfır dolgu ile P = 256 + 15 - 1 = 270
P = 256 + 15 - 1
dogrusal_fft = np.fft.irfft2(np.fft.rfft2(g, (P, P)) * np.fft.rfft2(k15, (P, P)), (P, P))
dogrusal_tanim = signal.convolve2d(g, k15, mode="full")
print(f"doğrusal (full, {P}x{P}): |FFT - convolve2d| en çok = {np.abs(dogrusal_fft - dogrusal_tanim).max():.2e}"
      f"  (değer ölçeği {np.abs(dogrusal_tanim).max():.0f})")
# 4b dairesel konvolüsyon: dolgu yok, çekirdeğin merkezi (7,7) başlangıca kaydırılır
kpad = np.zeros_like(g)
kpad[:15, :15] = k15
kpad = np.roll(kpad, (-7, -7), axis=(0, 1))
dairesel_fft = np.fft.ifft2(np.fft.fft2(g) * np.fft.fft2(kpad)).real
dairesel_tanim = ndimage.convolve(g, k15, mode="wrap")
print(f"dairesel (wrap): |FFT - ndimage.convolve(wrap)| en çok = {np.abs(dairesel_fft - dairesel_tanim).max():.2e}")
dolgusuz_hata = np.abs(dairesel_fft - dogrusal_tanim[7:7 + 256, 7:7 + 256])
print(f"dolgusuz FFT'yi doğrusal 'same' sanmak: kenarda en çok fark = {dolgusuz_hata.max():.1f},"
      f" iç bölgede (7 piksel içeride) = {dolgusuz_hata[7:-7, 7:-7].max():.2e}")
# 4c cv2.filter2D korelasyon yapar: konvolüsyon için çekirdek çevrilir
f2d = cv2.filter2D(g, cv2.CV_64F, cv2.flip(k15, -1), borderType=cv2.BORDER_CONSTANT)
f2d_ters = cv2.filter2D(g, cv2.CV_64F, k15, borderType=cv2.BORDER_CONSTANT)
ayni = dogrusal_tanim[7:7 + 256, 7:7 + 256]
print(f"cv2.filter2D(çevrilmiş çekirdek, BORDER_CONSTANT) - convolve2d 'same': {np.abs(f2d - ayni).max():.2e}")
print(f"cv2.filter2D(çevrilmemiş çekirdek) - convolve2d 'same': {np.abs(f2d_ters - ayni).max():.1f}  (korelasyon != konvolüsyon)")
# 4d korelasyon özelliği: F{f ⋆ h} = F conj(H)
kor_fft = np.fft.ifft2(np.fft.fft2(g) * np.fft.fft2(kpad).conj()).real
kor_tanim = ndimage.correlate(g, k15, mode="wrap")
print(f"korelasyon: |ifft(F conj(H)) - ndimage.correlate(wrap)| en çok = {np.abs(kor_fft - kor_tanim).max():.2e}")

# =========================================================== 5. Süre: çekirdek boyu
baslik("5. Süre: doğrudan ve FFT konvolüsyonu (256x256, çekirdek k x k, tek iş parçacığı)")


def konv_kaydir_topla(img, ker):
    """Doğrudan 2B konvolüsyon ('same', sıfır dolgu): k*k kaydırılmış dilimin ağırlıklı toplamı."""
    k = ker.shape[0]
    p = k // 2
    pad = np.pad(img, p)
    kf = ker[::-1, ::-1]                     # konvolüsyon = çevrilmiş çekirdekle korelasyon
    out = np.zeros_like(img)
    for i in range(k):
        for j in range(k):
            out += kf[i, j] * pad[i:i + img.shape[0], j:j + img.shape[1]]
    return out


ker = rng.standard_normal((15, 15))
print(f"kaydır-topla doğrulama (k=15): |NumPy - convolve2d same| en çok = "
      f"{np.abs(konv_kaydir_topla(g, ker) - signal.convolve2d(g, ker, mode='same')).max():.2e}")
cv2.setNumThreads(1)                         # tek çekirdek: yöntemleri eşit koşulda karşılaştır
g32 = g.astype(np.float32)
ks = [3, 5, 7, 9, 11, 13, 15, 21, 31, 45, 63]
sure = {"NumPy doğrudan (kaydır-topla)": [], "scipy fftconvolve": [], "cv2.filter2D": [], "cv2.sepFilter2D": []}
f2d_hata = []
print(f"{'k':>3} {'k^2':>5} | {'NumPy doğrudan':>17} | {'scipy FFT':>13} | {'cv2.filter2D':>13} | {'cv2.sepFilter2D':>15} | {'filter2D float32 hatası':>23}")
for k in ks:
    ker = rng.standard_normal((k, k))
    ker32 = ker.astype(np.float32)
    k1 = rng.standard_normal(k).astype(np.float32)
    a = olc(lambda: konv_kaydir_topla(g, ker))
    b = olc(lambda: signal.fftconvolve(g, ker, mode="same"))
    c = olc(lambda: cv2.filter2D(g32, -1, ker32, borderType=cv2.BORDER_CONSTANT))
    d = olc(lambda: cv2.sepFilter2D(g32, -1, k1, k1, borderType=cv2.BORDER_CONSTANT))
    ref64 = cv2.filter2D(g32.astype(np.float64), -1, ker32.astype(np.float64), borderType=cv2.BORDER_CONSTANT)
    hata = np.abs(cv2.filter2D(g32, -1, ker32, borderType=cv2.BORDER_CONSTANT) - ref64).max() / np.abs(ref64).max()
    f2d_hata.append(hata)
    for anahtar, deger in zip(sure, (a, b, c, d)):
        sure[anahtar].append(deger[0])
    print(f"{k:>3} {k * k:>5} | {a[0]:>7.3f} / {a[1]:>7.3f} | {b[0]:>5.3f} / {b[1]:>5.3f} | "
          f"{c[0]:>5.3f} / {c[1]:>5.3f} | {d[0]:>6.3f} / {d[1]:>6.3f} | {hata:>23.2e}")
print("sütunlar: medyan / p95 (ms); hata: göreli, float64 sonuca göre")
kesisim = next((k for k, a, b in zip(ks, sure["NumPy doğrudan (kaydır-topla)"], sure["scipy fftconvolve"]) if b < a), None)
print(f"FFT'nin NumPy doğrudan yoldan hızlı olduğu ilk k = {kesisim}")
ker = rng.standard_normal((15, 15))
fark = np.abs(konv_kaydir_topla(g, ker) - signal.fftconvolve(g, ker, mode="same")).max()
print(f"k=15: doğrudan ile FFT sonucunun farkı = {fark:.2e}")
print("ölçüm: 2 ısınma + 20 tekrar, medyan ve p95; cv2.setNumThreads(1); makinede başka işler de çalışıyor olabilir")
cv2.setNumThreads(-1)
plt.figure(figsize=(7, 4.2))
for anahtar, deger in sure.items():
    plt.plot(ks, deger, "o-", label=anahtar)
plt.yscale("log"); plt.xlabel("çekirdek kenarı k"); plt.ylabel("ms (medyan)")
plt.title("256x256 görüntüde konvolüsyon süresi (tek iş parçacığı)"); plt.grid(alpha=.3); plt.legend(fontsize=8)
plt.tight_layout(); plt.savefig(CIKTI / "0007_sure.png", dpi=110); plt.close()

# =========================================================== 6. Gauss'un FT'si
baslik("6. Gauss'un Fourier dönüşümü Gauss'tur")
N = 256
n_isaretli = np.minimum(np.arange(N), N - np.arange(N))   # dairesel uzaklık 0,1,...,128,...,1
w = 2 * np.pi * np.fft.fftfreq(N)          # açısal frekans (radyan/piksel), [-pi, pi)
for sig in (3.0, 1.0, 0.5):
    gk = np.exp(-n_isaretli**2 / (2 * sig**2))
    gk /= gk.sum()
    Gk = np.fft.fft(gk)
    kuram = np.exp(-sig**2 * w**2 / 2)
    print(f"sigma={sig}: en büyük |sanal| = {np.abs(Gk.imag).max():.1e}; "
          f"|FFT - exp(-sigma^2 w^2/2)| en çok = {np.abs(Gk.real - kuram).max():.2e}; "
          f"w=pi'deki kazanç: ölçülen {Gk.real[N // 2]:.4f}, kuram {np.exp(-sig**2 * np.pi**2 / 2):.4f}")
b5 = np.zeros(N); b5[[0, 1, 2, -1, -2]] = np.array([6, 4, 1, 4, 1]) / 16
B5 = np.fft.fft(b5).real
print(f"binom [1,4,6,4,1]/16: |FFT - ((1+cos w)/2)^2| en çok = {np.abs(B5 - ((1 + np.cos(w)) / 2) ** 2).max():.2e};"
      f" kazanç w=pi/2: {B5[N // 4]:.4f}, w=pi: {B5[N // 2]:.4f}; varyans = {np.sum(b5 * n_isaretli**2):.4f}")

# =========================================================== 7. Frekans alanında filtreler
baslik("7. Alçak, yüksek ve bant geçiren filtre")
g512 = bina[44:556, 178:690].copy()        # 512 x 512
fy = np.fft.fftfreq(512)[:, None]
fx = np.fft.fftfreq(512)[None, :]
rho = np.sqrt(fx**2 + fy**2)               # devir/piksel
G = np.fft.fft2(g512)


def uygula(Hf):
    return np.fft.ifft2(G * Hf).real


ideal_ag = (rho <= 0.1).astype(float)
sf = 0.06                                   # frekans alanı Gauss genişliği (devir/piksel)
gauss_ag = np.exp(-rho**2 / (2 * sf**2))
yg = 1 - gauss_ag
bg = np.exp(-rho**2 / (2 * 0.12**2)) - np.exp(-rho**2 / (2 * 0.03**2))
sonuc = {"ideal AG (rho<=0.1)": uygula(ideal_ag), "Gauss AG": uygula(gauss_ag),
         "Gauss YG": uygula(yg), "Gauss BG": uygula(bg)}
enerji = np.sum(np.abs(G) ** 2)
for ad, Hf in (("ideal AG", ideal_ag), ("Gauss AG", gauss_ag), ("Gauss YG", yg), ("Gauss BG", bg)):
    print(f"{ad:<9}: geçen enerji oranı = {np.sum(np.abs(G * Hf) ** 2) / enerji:.4f};"
          f" DC kazancı H(0,0) = {Hf[0, 0]:.3f}")
sig_x = 1 / (2 * np.pi * sf)
gb = cv2.GaussianBlur(g512, (0, 0), sig_x, borderType=cv2.BORDER_REFLECT_101)
ic = (slice(32, -32), slice(32, -32))
print(f"frekans Gauss'u sigma_f={sf} <-> uzay sigma = 1/(2 pi sigma_f) = {sig_x:.4f} piksel;"
      f" cv2.GaussianBlur ile fark (iç bölge) en çok = {np.abs(sonuc['Gauss AG'] - gb)[ic].max():.3f}"
      f", ortalama = {np.abs(sonuc['Gauss AG'] - gb)[ic].mean():.4f}")
# 1B basamak: ideal filtrede Gibbs halkalanması
N = 1024
basamak = np.zeros(N); basamak[256:768] = 1.0
f1 = np.fft.fftfreq(N)
for ad, Hf in (("ideal AG fc=0.05", (np.abs(f1) <= 0.05).astype(float)),
               ("Gauss AG sigma_f=0.02", np.exp(-f1**2 / (2 * 0.02**2)))):
    yb = np.fft.ifft(np.fft.fft(basamak) * Hf).real
    print(f"basamak, {ad:<22}: en büyük {yb.max():.4f} (aşma %{(yb.max() - 1) * 100:.2f}),"
          f" en küçük {yb.min():.4f}")
fig, ax = plt.subplots(2, 3, figsize=(11, 7.4))
ax[0, 0].imshow(g512, cmap="gray"); ax[0, 0].set_title("girdi (building.jpg)")
ax[0, 1].imshow(np.log1p(np.abs(np.fft.fftshift(G))), cmap="magma"); ax[0, 1].set_title("log(1+|F|), merkez DC")
ax[0, 2].imshow(sonuc["ideal AG (rho<=0.1)"], cmap="gray"); ax[0, 2].set_title("ideal AG: halkalanma")
ax[1, 0].imshow(sonuc["Gauss AG"], cmap="gray"); ax[1, 0].set_title("Gauss AG")
ax[1, 1].imshow(sonuc["Gauss YG"], cmap="gray", vmin=-40, vmax=40); ax[1, 1].set_title("Gauss YG = 1 - AG")
ax[1, 2].imshow(sonuc["Gauss BG"], cmap="gray", vmin=-40, vmax=40); ax[1, 2].set_title("Gauss BG (iki Gauss farkı)")
for a in ax.ravel():
    a.axis("off")
plt.tight_layout(); plt.savefig(CIKTI / "0007_filtreler.png", dpi=95); plt.close()

# =========================================================== 8. Genlik ve faz
baslik("8. Genlik ve faz takası")
A_img = g
meyve = oku_gri("fruits.jpg")
B_img = meyve[100:356, 128:384].copy()
FA, FB = np.fft.fft2(A_img), np.fft.fft2(B_img)
genlikA_fazB = np.fft.ifft2(np.abs(FA) * np.exp(1j * np.angle(FB))).real
genlikB_fazA = np.fft.ifft2(np.abs(FB) * np.exp(1j * np.angle(FA))).real


def korel(u, v):
    return np.corrcoef(u.ravel(), v.ravel())[0, 1]


print(f"|A| + faz(B): bina ile korelasyon {korel(genlikA_fazB, A_img):.3f}, meyve ile {korel(genlikA_fazB, B_img):.3f}")
print(f"|B| + faz(A): bina ile korelasyon {korel(genlikB_fazA, A_img):.3f}, meyve ile {korel(genlikB_fazA, B_img):.3f}")
kayik = np.roll(A_img, (10, 25), axis=(0, 1))
Fk = np.fft.fft2(kayik)
print(f"kaydırma (10,25): |genlik farkı| en çok = {np.abs(np.abs(Fk) - np.abs(FA)).max():.2e};"
      f" faz farkı (k=(0,1)) = {np.angle(Fk[0, 1] / FA[0, 1]):.4f} rad, kuram -2 pi 25/256 = {-2 * np.pi * 25 / 256:.4f}")
fig, ax = plt.subplots(1, 4, figsize=(12, 3.4))
for a, im, t in zip(ax, (A_img, B_img, genlikA_fazB, genlikB_fazA),
                    ("A: bina", "B: meyve", "|A| + faz(B)", "|B| + faz(A)")):
    a.imshow(im, cmap="gray"); a.set_title(t); a.axis("off")
plt.tight_layout(); plt.savefig(CIKTI / "0007_genlik_faz.png", dpi=95); plt.close()

# =========================================================== 9. Örtüşme
baslik("9. Örtüşme: 1B kosinüs ve 2B bölge plakası")
n100 = np.arange(100)                      # 100 örnek: frekans çözünürlüğü 0.01
for f0 in (0.25, 0.30, 0.75, 0.90):
    spek = np.abs(np.fft.rfft(np.cos(2 * np.pi * f0 * n100)))
    print(f"f0 = {f0:.2f} devir/örnek -> rfft tepe frekansı = {np.argmax(spek) / 100:.4f}"
          f" (kuram: |f0 - round(f0)| = {abs(f0 - round(f0)):.4f})")
N = 512
yy, xx = np.mgrid[:N, :N] - N / 2 + 0.5
r = np.sqrt(xx**2 + yy**2)
alfa = np.pi / N                            # faz = alfa r^2  =>  yerel frekans = alfa r / pi = r / N devir/piksel
plaka = 0.5 + 0.5 * np.cos(alfa * r**2)
print(f"bölge plakası: yerel frekans f(r) = r/{N}; r=256'da {256 / N:.3f} (tam çözünürlükte Nyquist)")
R_ = 4
korunan = (r < 24)[::R_, ::R_]                    # f < 0.047 < 0.125: korunmalı
ortusen = ((r > 96) & (r < 250))[::R_, ::R_]      # f > 0.1875 > 0.125: silinmeli


def sigma_kural(rr, kazanc):
    """Yeni Nyquist w = pi/rr'de Gauss kazancı 'kazanc' olsun: exp(-s^2 (pi/rr)^2 / 2) = kazanc."""
    return rr / np.pi * np.sqrt(2 * np.log(1 / kazanc))


s01 = sigma_kural(R_, 0.1)
print(f"sigma kuralı: kazanç 0.1 için sigma = r/pi*sqrt(2 ln 10) = {s01:.4f} (r=4); r/2 = {R_ / 2}")
kucuk = {
    "doğrudan seyreltme [::4]": plaka[::R_, ::R_],
    "Gauss sigma=1 + [::4]": cv2.GaussianBlur(plaka, (0, 0), 1.0)[::R_, ::R_],
    "Gauss sigma=2 (r/2) + [::4]": cv2.GaussianBlur(plaka, (0, 0), 2.0)[::R_, ::R_],
    f"Gauss sigma={s01:.2f} + [::4]": cv2.GaussianBlur(plaka, (0, 0), s01)[::R_, ::R_],
    "cv2.resize INTER_LINEAR": cv2.resize(plaka, (N // R_, N // R_), interpolation=cv2.INTER_LINEAR),
    "cv2.resize INTER_AREA": cv2.resize(plaka, (N // R_, N // R_), interpolation=cv2.INTER_AREA),
    "cv2.pyrDown x2": cv2.pyrDown(cv2.pyrDown(plaka)),
}
print(f"{'yöntem':<30} {'korunan RMS (r<24)':>19} {'örtüşme RMS (96<r<250)':>23}")
print(f"{'(ideal)':<30} {np.sqrt(np.mean((plaka[::R_, ::R_][korunan] - 0.5) ** 2)):>19.4f} {0.0:>23.4f}")
for ad, im in kucuk.items():
    print(f"{ad:<30} {np.sqrt(np.mean((im[korunan] - 0.5) ** 2)):>19.4f} {np.sqrt(np.mean((im[ortusen] - 0.5) ** 2)):>23.4f}")
fig, ax = plt.subplots(2, 4, figsize=(12, 6.6))
ax = ax.ravel()
ax[0].imshow(plaka, cmap="gray", vmin=0, vmax=1); ax[0].set_title("bölge plakası 512x512")
for a, (ad, im) in zip(ax[1:], kucuk.items()):
    a.imshow(im, cmap="gray", vmin=0, vmax=1, interpolation="nearest"); a.set_title(ad, fontsize=9)
for a in ax:
    a.axis("off")
plt.tight_layout(); plt.savefig(CIKTI / "0007_ortusme.png", dpi=95); plt.close()

# =========================================================== 10. Ara değerleme
baslik("10. Ara değerleme: NumPy ile cv2.resize karşılaştırması")


def cekirdek_kubik(t, a):
    """SZ (3.79): |t|<1: 1-(a+3)t^2+(a+2)|t|^3 ; 1<=|t|<2: a(|t|-1)(|t|-2)^2."""
    t = np.abs(t)
    return np.where(t < 1, 1 - (a + 3) * t**2 + (a + 2) * t**3,
                    np.where(t < 2, a * (t - 1) * (t - 2) ** 2, 0.0))


def yeniden_1b(img, n_yeni, yontem, a=-0.75, eksen=0):
    """Tek eksende yeniden örnekleme; kaynak konumu u = (i+0.5)*s - 0.5 (piksel merkezi kuralı)."""
    img = np.moveaxis(img, eksen, 0)
    m = img.shape[0]
    s = m / n_yeni
    i = np.arange(n_yeni)
    if yontem == "en_yakin":                 # OpenCV INTER_NEAREST: floor(i*s)
        out = img[np.minimum(np.floor(i * s).astype(int), m - 1)]
    elif yontem == "en_yakin_tam":           # INTER_NEAREST_EXACT: floor((i+0.5)*s)
        out = img[np.minimum(np.floor((i + 0.5) * s).astype(int), m - 1)]
    else:
        u = (i + 0.5) * s - 0.5
        f = np.floor(u).astype(int)
        t = u - f
        if yontem == "iki_dogrusal":
            uclar, agirlik = (0, 1), lambda d: np.where(d == 0, 1 - t, t)
        else:                                 # iki kübik
            uclar, agirlik = (-1, 0, 1, 2), lambda d: cekirdek_kubik(t - d, a)
        out = 0
        for d in uclar:
            idx = np.clip(f + d, 0, m - 1)    # kenarda tekrar (replicate)
            wgt = agirlik(d)
            out = out + wgt.reshape((-1,) + (1,) * (img.ndim - 1)) * img[idx]
    return np.moveaxis(out, 0, eksen)


def yeniden(img, boyut, yontem, a=-0.75):
    h_, w_ = boyut
    return yeniden_1b(yeniden_1b(img, h_, yontem, a, eksen=0), w_, yontem, a, eksen=1)


kucuk_img = g[:64, :64].astype(np.float32)
for ad, yontem, bayrak in (("en yakın", "en_yakin", cv2.INTER_NEAREST),
                           ("iki doğrusal", "iki_dogrusal", cv2.INTER_LINEAR),
                           ("iki kübik a=-0.75", "kubik", cv2.INTER_CUBIC)):
    for boyut in ((160, 160), (40, 40)):
        bizim = yeniden(kucuk_img.astype(np.float64), boyut, yontem)
        ocv = cv2.resize(kucuk_img, boyut[::-1], interpolation=bayrak)
        print(f"{ad:<18} 64->{boyut[0]:<3}: |NumPy - cv2| en çok = {np.abs(bizim - ocv).max():.2e}")
ocv_kubik = cv2.resize(kucuk_img, (160, 160), interpolation=cv2.INTER_CUBIC)
for a in (-0.5, -1.0):
    print(f"iki kübik a={a}: cv2.INTER_CUBIC'ten fark en çok = "
          f"{np.abs(yeniden(kucuk_img.astype(np.float64), (160, 160), 'kubik', a) - ocv_kubik).max():.3f}")
sira = np.arange(64, dtype=np.float32)[None, :].repeat(2, 0)   # değer = sütun indisi
for n_ in (40, 48, 160):
    idx_cv = cv2.resize(sira, (n_, 2), interpolation=cv2.INTER_NEAREST_EXACT)[0]
    idx_formul = np.floor((np.arange(n_) + 0.5) * 64 / n_)
    print(f"INTER_NEAREST_EXACT 64->{n_}: floor((i+0.5)s) ile aynı indis oranı = {np.mean(idx_cv == idx_formul):.3f},"
          f" en çok indis farkı = {np.abs(idx_cv - idx_formul).max():.0f}")
en_yakin_fark = np.abs(cv2.resize(kucuk_img, (40, 40), interpolation=cv2.INTER_NEAREST)
                       - cv2.resize(kucuk_img, (40, 40), interpolation=cv2.INTER_NEAREST_EXACT))
print(f"INTER_NEAREST ile INTER_NEAREST_EXACT farklı piksel oranı (64->40): {np.mean(en_yakin_fark > 0):.3f}")
for r_ in (2, 4):
    blok = kucuk_img.reshape(64 // r_, r_, 64 // r_, r_).mean(axis=(1, 3))
    print(f"INTER_AREA x{r_}: |blok ortalaması - cv2| en çok = "
          f"{np.abs(blok - cv2.resize(kucuk_img, (64 // r_, 64 // r_), interpolation=cv2.INTER_AREA)).max():.2e}")
alan_3 = cv2.resize(kucuk_img, (48, 48), interpolation=cv2.INTER_AREA)
print(f"INTER_AREA 64->48 (oran 4/3, tam sayı değil): çıktı {alan_3.shape}, ortalama korunur:"
      f" {kucuk_img.mean():.4f} -> {alan_3.mean():.4f}")
# Kalite: 512 -> 128 (INTER_AREA), sonra 128 -> 512 her yöntemle
dusuk = cv2.resize(g512.astype(np.float32), (128, 128), interpolation=cv2.INTER_AREA)
print("128 -> 512 büyütme, 512'lik özgün görüntüye PSNR (dB):")
for ad, bayrak in (("INTER_NEAREST", cv2.INTER_NEAREST), ("INTER_LINEAR", cv2.INTER_LINEAR),
                   ("INTER_CUBIC", cv2.INTER_CUBIC), ("INTER_LANCZOS4", cv2.INTER_LANCZOS4)):
    print(f"  {ad:<15} {psnr(cv2.resize(dusuk, (512, 512), interpolation=bayrak), g512):.3f}")
for a in (-0.5, -0.75, -1.0):
    print(f"  NumPy kübik a={a:<5} {psnr(yeniden(dusuk.astype(np.float64), (512, 512), 'kubik', a), g512):.3f}")
# Şekil: çekirdekler ve büyütülmüş kesit
fig, ax = plt.subplots(1, 4, figsize=(13, 3.4))
tt = np.linspace(-2.5, 2.5, 501)
ax[0].plot(tt, (np.abs(tt) < 0.5).astype(float), label="en yakın (kutu)")
ax[0].plot(tt, np.maximum(0, 1 - np.abs(tt)), label="iki doğrusal (çadır)")
for a in (-0.5, -0.75, -1.0):
    ax[0].plot(tt, cekirdek_kubik(tt, a), label=f"kübik a={a}")
ax[0].axhline(0, color="gray", lw=.6); ax[0].legend(fontsize=7); ax[0].set_title("ara değerleme çekirdekleri")
kes = (slice(40, 72), slice(40, 72))
for a_, (ad, bayrak) in zip(ax[1:], (("INTER_NEAREST", cv2.INTER_NEAREST), ("INTER_LINEAR", cv2.INTER_LINEAR),
                                     ("INTER_CUBIC", cv2.INTER_CUBIC))):
    a_.imshow(cv2.resize(dusuk[kes], (256, 256), interpolation=bayrak), cmap="gray"); a_.set_title(f"x8 {ad}")
    a_.axis("off")
plt.tight_layout(); plt.savefig(CIKTI / "0007_ara_deger.png", dpi=95); plt.close()

# =========================================================== 11. Piramitler
baslik("11. Gauss ve Laplace piramidi")
b1 = np.array([1, 4, 6, 4, 1], dtype=np.float64) / 16        # SZ (3.83)


def ayrilabilir(img, k1, sinir):
    """Satır ve sütunda 1B konvolüsyon; sınır: np.pad 'reflect' = BORDER_REFLECT_101."""
    p = k1.size // 2
    out = np.pad(img, ((p, p), (0, 0)), mode=sinir)
    out = sum(k1[i] * out[i:i + img.shape[0]] for i in range(k1.size))
    out = np.pad(out, ((0, 0), (p, p)), mode=sinir)
    return sum(k1[i] * out[:, i:i + img.shape[1]] for i in range(k1.size))


def pyr_down(img):
    """Gauss ile süz, çift indisleri al; çıktı ((H+1)//2, (W+1)//2)."""
    return ayrilabilir(img, b1, "reflect")[::2, ::2]


def pyr_up(img, boyut):
    """Sıfır ekle (çift indislere yerleştir), 2*b1 ile süz (her eksende kazanç 2)."""
    up = np.zeros(boyut)
    up[::2, ::2] = img[:(boyut[0] + 1) // 2, :(boyut[1] + 1) // 2]
    return ayrilabilir(up, 2 * b1, "reflect")


g32 = g512.astype(np.float32)
d_np = pyr_down(g512)
d_cv = cv2.pyrDown(g32)
print(f"pyrDown 512->256: |NumPy - cv2| en çok = {np.abs(d_np - d_cv).max():.2e}")
tek = g512[:481, :333]
print(f"tek boyut 481x333: NumPy {pyr_down(tek).shape}, cv2 {cv2.pyrDown(tek.astype(np.float32)).shape},"
      f" fark en çok = {np.abs(pyr_down(tek) - cv2.pyrDown(tek.astype(np.float32))).max():.2e}")
u_np = pyr_up(d_np, (512, 512))
u_cv = cv2.pyrUp(d_cv)
fark_up = np.abs(u_np - u_cv)
print(f"pyrUp 256->512: |NumPy - cv2| en çok = {fark_up.max():.2e}; iç bölge (2 piksel kenar hariç) = {fark_up[2:-2, 2:-2].max():.2e}")
print(f"pyrUp(pyrDown(481x333)) dstsize olmadan: {cv2.pyrUp(cv2.pyrDown(tek.astype(np.float32))).shape}"
      f"; dstsize=(333, 481) ile: {cv2.pyrUp(cv2.pyrDown(tek.astype(np.float32)), dstsize=(333, 481)).shape}")


def gauss_piramidi(img, seviye):
    G_ = [img]
    for _ in range(seviye):
        G_.append(cv2.pyrDown(G_[-1]))
    return G_


def laplace_piramidi(img, seviye):
    G_ = gauss_piramidi(img, seviye)
    L_ = [G_[i] - cv2.pyrUp(G_[i + 1], dstsize=G_[i].shape[::-1]) for i in range(seviye)]
    return L_ + [G_[-1]]                      # en üstte bulanık taban


def geri_kur(L_):
    img = L_[-1]
    for Li in reversed(L_[:-1]):
        img = Li + cv2.pyrUp(img, dstsize=Li.shape[::-1])
    return img


L = laplace_piramidi(g32, 4)
kur = geri_kur(L)
print("Laplace seviyeleri:", [l_.shape for l_ in L])
print("seviye RMS:", [round(float(np.sqrt(np.mean(l_**2))), 2) for l_ in L[:-1]], " taban ortalaması:", round(float(L[-1].mean()), 2))
toplam = sum(l_.size for l_ in L)
print(f"örnek sayısı: {toplam} = özgünün {toplam / g32.size:.4f} katı (sınır 4/3 = {4 / 3:.4f})")
print(f"float32 geri kurma: |kurulan - özgün| en çok = {np.abs(kur - g32).max():.2e}")
# uint8 tuzağı: Laplace farkı negatif olabilir; cv2.subtract uint8'de 0'a kırpar
g8 = g512.astype(np.uint8)
G8 = [g8]
for _ in range(4):
    G8.append(cv2.pyrDown(G8[-1]))
L8 = [cv2.subtract(G8[i], cv2.pyrUp(G8[i + 1], dstsize=G8[i].shape[::-1])) for i in range(4)] + [G8[-1]]
kur8 = L8[-1]
for Li in reversed(L8[:-1]):
    kur8 = cv2.add(Li, cv2.pyrUp(kur8, dstsize=Li.shape[::-1]))
print(f"uint8 Laplace (cv2.subtract kırpar): geri kurma hatası en çok = {np.abs(kur8.astype(float) - g8).max():.0f},"
      f" ortalama = {np.abs(kur8.astype(float) - g8).mean():.2f}; negatif L0 oranı (float) = {np.mean(L[0] < 0):.3f}")
fig, ax = plt.subplots(2, 5, figsize=(13, 5.6))
G_ = gauss_piramidi(g32, 4)
for i in range(5):
    ax[0, i].imshow(G_[i], cmap="gray"); ax[0, i].set_title(f"G{i} {G_[i].shape[0]}x{G_[i].shape[1]}")
    if i < 4:
        ax[1, i].imshow(L[i], cmap="gray", vmin=-30, vmax=30); ax[1, i].set_title(f"L{i}")
    else:
        ax[1, i].imshow(kur, cmap="gray"); ax[1, i].set_title("geri kurulan")
for a in ax.ravel():
    a.axis("off")
plt.tight_layout(); plt.savefig(CIKTI / "0007_piramit.png", dpi=95); plt.close()

# =========================================================== 12. Faz korelasyonu
baslik("12. Faz korelasyonu ve titreşim ölçümü")


def faz_korelasyonu(a, b, pencere=True):
    """b'nin a'ya göre kaymasını (dx, dy) döndürür; tepe 5x5 ağırlıklı merkezle alt piksele iner."""
    h_, w_ = a.shape
    if pencere:
        hw = cv2.createHanningWindow((w_, h_), cv2.CV_64F)
        a, b = a * hw, b * hw
    Fa, Fb = np.fft.fft2(a), np.fft.fft2(b)
    C = Fb * Fa.conj()
    C /= np.abs(C) + 1e-12                     # beyazlatma (SZ 8.24)
    r_ = np.fft.ifft2(C).real
    py, px = np.unravel_index(np.argmax(r_), r_.shape)
    oy, ox = np.mgrid[-2:3, -2:3]
    pen = r_[(py + oy) % h_, (px + ox) % w_]
    yanit = pen.sum()
    dy = py + (pen * oy).sum() / yanit
    dx = px + (pen * ox).sum() / yanit
    dy = dy - h_ if dy > h_ / 2 else dy        # dairesel indis -> işaretli kayma
    dx = dx - w_ if dx > w_ / 2 else dx
    return (dx, dy), yanit, r_


def kaydir(img, dx, dy):
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(img, M, img.shape[::-1], flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)


bina32 = bina.astype(np.float32)
pencere_kesit = (slice(150, 406), slice(300, 556))
ref = bina32[pencere_kesit].astype(np.float64)
dairesel = np.roll(ref, (5, 3), axis=(0, 1))
print(f"işaret kuralı: b = roll(a, dy=5, dx=3) -> cv2.phaseCorrelate(a, b) = {tuple(round(v, 3) for v in cv2.phaseCorrelate(ref, dairesel)[0])},"
      f" NumPy = {tuple(round(float(v), 3) for v in faz_korelasyonu(ref, dairesel, pencere=False)[0])}")
print(f"{'gerçek (dx,dy)':>18} | {'NumPy (pencereli)':>20} {'yanıt':>6} | {'cv2.phaseCorrelate':>20} {'yanıt':>6} | {'NumPy penceresiz':>18}")
for dx, dy in ((3.0, 5.0), (-7.25, 2.5), (0.4, -0.3), (12.6, -9.1), (-0.1, 0.05)):
    b_ = kaydir(bina32, dx, dy)[pencere_kesit].astype(np.float64)
    (ex, ey), yn, _ = faz_korelasyonu(ref, b_)
    (cx, cy), cy_yanit = cv2.phaseCorrelate(ref, b_, window=cv2.createHanningWindow(ref.shape[::-1], cv2.CV_64F))
    (nx, ny), _, _ = faz_korelasyonu(ref, b_, pencere=False)
    print(f"{f'({dx:+.2f},{dy:+.2f})':>18} | {f'({ex:+.3f},{ey:+.3f})':>20} {yn:>6.3f} | {f'({cx:+.3f},{cy:+.3f})':>20} {cy_yanit:>6.3f} | {f'({nx:+.3f},{ny:+.3f})':>18}")
# Titreşim: 40 kare, gerçek kayma N(0, 1.5^2), görüntü gürültüsü sigma=3
gercek = rng.normal(0, 1.5, (40, 2))
tahmin_np, tahmin_cv = [], []
hw = cv2.createHanningWindow(ref.shape[::-1], cv2.CV_64F)
for dx, dy in gercek:
    b_ = kaydir(bina32, dx, dy)[pencere_kesit].astype(np.float64) + rng.normal(0, 3, ref.shape)
    tahmin_np.append(faz_korelasyonu(ref, b_)[0])
    tahmin_cv.append(cv2.phaseCorrelate(ref, b_, window=hw)[0])
tahmin_np, tahmin_cv = np.array(tahmin_np), np.array(tahmin_cv)
hata_np = np.sqrt(np.mean(np.sum((tahmin_np - gercek) ** 2, axis=1)))
hata_cv = np.sqrt(np.mean(np.sum((tahmin_cv - gercek) ** 2, axis=1)))
print(f"titreşim (40 kare, gürültü sigma=3): gerçek RMS genlik = {np.sqrt(np.mean(np.sum(gercek**2, 1))):.3f} piksel;"
      f" ölçülen (cv2) = {np.sqrt(np.mean(np.sum(tahmin_cv**2, 1))):.3f}")
print(f"  kestirim RMS hatası: NumPy = {hata_np:.4f} piksel, cv2 = {hata_cv:.4f} piksel;"
      f" NumPy ile cv2 farkı en çok = {np.abs(tahmin_np - tahmin_cv).max():.2e}")
# Durağan kamera: vtest.avi'nin ilk 60 karesi ilk kareye göre
yol = VERI / "vtest.avi"
if not yol.exists():
    raise SystemExit(f"{yol} yok. İndir: https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/vtest.avi")
cap = cv2.VideoCapture(str(yol))
kareler = []
for _ in range(60):
    ok, kare = cap.read()
    kareler.append(cv2.cvtColor(kare, cv2.COLOR_BGR2GRAY).astype(np.float64))
cap.release()
hwv = cv2.createHanningWindow(kareler[0].shape[::-1], cv2.CV_64F)
olcum = np.array([cv2.phaseCorrelate(kareler[0], k_, window=hwv) for k_ in kareler[1:]], dtype=object)
kv = np.array([o[0] for o in olcum], dtype=float)
yanitlar = np.array([o[1] for o in olcum], dtype=float)
print(f"vtest.avi (durağan kamera, {kareler[0].shape}), 59 kare: |dx| en çok = {np.abs(kv[:, 0]).max():.3f},"
      f" |dy| en çok = {np.abs(kv[:, 1]).max():.3f}, yanıt medyanı = {np.median(yanitlar):.3f}")
titrek = [kaydir(k_.astype(np.float32), *gercek[i]).astype(np.float64) for i, k_ in enumerate(kareler[1:41])]
kv2 = np.array([cv2.phaseCorrelate(kareler[0], k_, window=hwv)[0] for k_ in titrek])
print(f"vtest.avi + yapay titreşim (40 kare): kestirim RMS hatası = {np.sqrt(np.mean(np.sum((kv2 - gercek) ** 2, 1))):.4f} piksel")
t_pc = olc(lambda: cv2.phaseCorrelate(kareler[0], kareler[1], window=hwv))
t_np = olc(lambda: faz_korelasyonu(kareler[0], kareler[1]))
print(f"süre 576x768: cv2.phaseCorrelate {t_pc[0]:.2f} ms (p95 {t_pc[1]:.2f}), NumPy {t_np[0]:.2f} ms (p95 {t_np[1]:.2f})")
_, _, yuzey = faz_korelasyonu(ref, kaydir(bina32, 12.6, -9.1)[pencere_kesit].astype(np.float64))
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].imshow(np.fft.fftshift(yuzey)[98:158, 98:158], cmap="viridis", extent=(-30, 30, 30, -30))
ax[0].set_title("faz korelasyonu yüzeyi, gerçek (12.6, -9.1)"); ax[0].set_xlabel("dx"); ax[0].set_ylabel("dy")
ax[1].plot(gercek[:, 0], "k-", label="gerçek dx"); ax[1].plot(tahmin_cv[:, 0], "o", ms=3, label="cv2 dx")
ax[1].plot(gercek[:, 1] - 5, "k--", label="gerçek dy - 5"); ax[1].plot(tahmin_cv[:, 1] - 5, "s", ms=3, label="cv2 dy - 5")
ax[1].set_xlabel("kare"); ax[1].set_ylabel("piksel"); ax[1].legend(fontsize=8); ax[1].set_title("titreşim ölçümü")
plt.tight_layout(); plt.savefig(CIKTI / "0007_faz_korelasyonu.png", dpi=95); plt.close()

# =========================================================== 13. Çentik filtre
baslik("13. Çentik filtre: titreyen ışık bantları")
t_satir = 20e-3 / 512                       # 512 satır 20 ms'de okunur
f_titresim = 800.0                          # LED sürücüsünün PWM frekansı (Hz)
P_satir = 1 / (f_titresim * t_satir)
k0 = int(round(512 / P_satir))
print(f"satır süresi {t_satir * 1e6:.2f} us, titreşim {f_titresim:.0f} Hz -> bant periyodu {P_satir:.1f} satır, k0 = {k0}")
print(f"karşılaştırma: şebeke 50 Hz -> 100 Hz titreşim -> periyot {1 / (100 * t_satir):.1f} satır, k0 = {512 * 100 * t_satir:.1f}")
temiz = g512.copy()
m = 0.15
y_ = np.arange(512)[:, None]
bantli = temiz * (1 + m * np.sin(2 * np.pi * y_ / P_satir + 0.7))
Fb = np.fft.fft2(bantli)
sutun = np.abs(Fb[:, 0]).copy()
sutun[:4] = 0; sutun[-3:] = 0              # DC ve çok düşük frekansı arama dışı bırak
bulunan = int(np.argmax(sutun[:256]))
print(f"tepe arama (kx=0 sütunu, |ky|>=4): bulunan ky = {bulunan}")
KY = np.fft.fftfreq(512, 1 / 512)[:, None]  # tam sayı frekans indisleri
KX = np.fft.fftfreq(512, 1 / 512)[None, :]


def centik(merkezler, sx, sy):
    Hn = np.ones((512, 512))
    for cy in merkezler:
        for isaret in (1, -1):
            Hn *= 1 - np.exp(-((KY - isaret * cy) ** 2 / (2 * sy**2) + KX**2 / (2 * sx**2)))
    return Hn


H_nokta = centik([bulunan], 0.5, 0.5)
H_serit = centik([bulunan], 1e6, 0.5)       # bütün kx boyunca şerit
dogrusal_nokta = np.fft.ifft2(Fb * H_nokta).real
dogrusal_serit = np.fft.ifft2(Fb * H_serit).real
log_b = np.log1p(bantli)
H_log = centik([bulunan, 2 * bulunan, 3 * bulunan], 0.5, 0.5)
log_centik = np.expm1(np.fft.ifft2(np.fft.fft2(log_b) * H_log).real)
taban = np.expm1(np.fft.ifft2(np.fft.fft2(np.log1p(temiz)) * H_log).real)   # temiz görüntüye aynı çentik
bulanik = cv2.GaussianBlur(bantli, (0, 0), P_satir / 4)
ic = (slice(16, -16), slice(16, -16))
print(f"{'yöntem':<38} {'RMS hata (temize göre)':>23} {'PSNR dB':>8}")
for ad, im in (("bantlı (düzeltme yok)", bantli),
               ("doğrusal, nokta çentik (+-k0, kx=0)", dogrusal_nokta),
               ("doğrusal, şerit çentik (ky=+-k0, her kx)", dogrusal_serit),
               ("log alanı, nokta çentik (k0, 2k0, 3k0)", log_centik),
               (f"Gauss bulanıklığı sigma={P_satir / 4:.0f}", bulanik),
               ("(taban) temiz görüntüye log çentik", taban)):
    print(f"{ad:<38} {np.sqrt(np.mean((im - temiz)[ic] ** 2)):>23.3f} {psnr(im[ic], temiz[ic]):>8.2f}")
fig, ax = plt.subplots(1, 4, figsize=(13, 3.6))
ax[0].imshow(bantli, cmap="gray"); ax[0].set_title("titreyen ışık bantları")
ax[1].imshow(np.log1p(np.abs(np.fft.fftshift(Fb)))[256 - 40:256 + 41, 256 - 40:256 + 41], cmap="magma",
             extent=(-40, 40, 40, -40)); ax[1].set_title("log|F| merkez; tepeler ky=±16")
ax[2].imshow(dogrusal_nokta, cmap="gray"); ax[2].set_title("doğrusal nokta çentik")
ax[3].imshow(log_centik, cmap="gray"); ax[3].set_title("log alanında çentik")
for a in (ax[0], ax[2], ax[3]):
    a.axis("off")
plt.tight_layout(); plt.savefig(CIKTI / "0007_centik.png", dpi=95); plt.close()

print(f"\nSürümler: NumPy {np.__version__}, SciPy {scipy.__version__}, OpenCV {cv2.__version__}")
print(f"toplam süre: {time.perf_counter() - T_BASLA:.1f} s")
