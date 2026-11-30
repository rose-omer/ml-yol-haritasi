"""Ders 0009 — SIFT: ölçek uzayı ve tanımlayıcı.

Bölümler:
  1. LoG ve DoG: ısı denklemi dG/dsigma = sigma * Laplace(G); DoG ~ (k-1) sigma^2 Laplace(G)
  2. Ölçek seçimi: Gauss lekesinde sigma^2-normalleştirilmiş LoG ve DoG yanıtının tepesi
  3. Elle örnek: 3x3x3 küp, Taylor ile alt piksel, kontrast, kenar, parabol, üç doğrusal, kırpma, oran, RootSIFT
  4. NumPy ile DoG piramidi (OpenCV kuralları) ve cv2 ile karşılaştırma
  5. NumPy ile uç değer arama, iyileştirme, eleme ve yönelim; cv2.SIFT anahtar noktalarıyla karşılaştırma
  6. NumPy ile 128 boyutlu tanımlayıcı; cv2.SIFT tanımlayıcısıyla karşılaştırma
  7. Lekenin ölçeği: sentetik Gauss lekesinde bulunan boyut ve kuram
  8. Tekrarlanabilirlik: ölçek değişiminde SIFT anahtar noktaları
  9. İki karede eşleme: box.png ve box_in_scene.png; oran testi, karşılıklı denetim, FLANN
 10. Bilinen dönüşüm (sentetik): oran testinin dağılımı ve RootSIFT
 11. Tuzaklar: float girdi, crossCheck ile knnMatch, NORM_L2SQR ile oran eşiği
Kamera yok: OpenCV örnek görüntüleri (asama-4/veri/opencv/) ve sentetik veri. Yalnız CPU. Tohum sabit.
"""
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")                      # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np

KOK = Path(__file__).resolve().parent
VERI = KOK.parent / "veri" / "opencv"
CIKTI = KOK / "cikti"
CIKTI.mkdir(exist_ok=True)
np.set_printoptions(precision=4, suppress=True)
rng = np.random.default_rng(0)
cv2.setRNGSeed(0)
cv2.setNumThreads(4)                       # süre ölçümleri için sabit iş parçacığı sayısı
T_BASLA = time.perf_counter()

# OpenCV SIFT sabitleri (varsayılan değerler; bu derste aynı adlarla kullanılır)
S = 3                 # oktav başına ara ölçek (nOctaveLayers)
SIGMA0 = 1.6          # her oktavın taban bulanıklığı
SIGMA_GIRDI = 0.5     # girdinin varsayılan bulanıklığı
KONTRAST = 0.04       # contrastThreshold (S'ye bölünerek uygulanır)
R_KENAR = 10.0        # edgeThreshold
KENAR_PAY = 5         # SIFT_IMG_BORDER
MAKS_ADIM = 5         # SIFT_MAX_INTERP_STEPS
ORI_KUTU = 36
ORI_SIG = 1.5
ORI_YARICAP = 3 * ORI_SIG
ORI_TEPE = 0.8
D_HUCRE = 4           # 4x4 hücre
N_YON = 8             # 8 yön kutusu
HUCRE_CARPAN = 3.0    # hücre genişliği = 3 * sigma
KIRPMA = 0.2
TAMSAYI_CARPAN = 512.0


def oku_gri(ad):
    """Örnek görüntüyü gri uint8 oku; yoksa indirme adresini yazdır."""
    yol = VERI / ad
    if not yol.exists():
        raise SystemExit(f"{yol} yok. İndir: https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/{ad}")
    return cv2.imread(str(yol), cv2.IMREAD_GRAYSCALE)


def baslik(s):
    print(f"\n=== {s} ===")


# ---------------------------------------------------------------- sürekli çekirdekler
def gauss2(x, y, s):
    return np.exp(-(x**2 + y**2) / (2 * s**2)) / (2 * np.pi * s**2)


def log2b(x, y, s):
    """Laplace(G) = ((x^2+y^2)/s^4 - 2/s^2) G   (SZ (3.26))."""
    return ((x**2 + y**2) / s**4 - 2 / s**2) * gauss2(x, y, s)


# ================================================================ 1. LoG ve DoG
baslik("1. Isı denklemi ve DoG ~ (k-1) sigma^2 LoG")
ax_ = np.arange(-15, 15.01, 0.05)
X, Y = np.meshgrid(ax_, ax_)
s = SIGMA0
h = 1e-4
dG_ds = (gauss2(X, Y, s + h) - gauss2(X, Y, s - h)) / (2 * h)       # merkezi fark
sag = s * log2b(X, Y, s)
print(f"sigma={s}: max|dG/dsigma - sigma*LoG| = {np.abs(dG_ds - sag).max():.2e}  "
      f"(max|dG/dsigma| = {np.abs(dG_ds).max():.4f})")
for k in [1.05, 2 ** (1 / 3), 2 ** 0.5, 2.0]:
    dog = gauss2(X, Y, k * s) - gauss2(X, Y, s)
    yak = (k - 1) * s**2 * log2b(X, Y, s)
    goreli = np.linalg.norm(dog - yak) / np.linalg.norm(dog)
    kor = np.sum(dog * yak) / (np.linalg.norm(dog) * np.linalg.norm(yak))
    # log-ölçekte orta nokta: u = ln t, G(k s) - G(s) = int t^2 LoG_t du ~ ln(k) * sm^2 * LoG_sm
    sm = s * np.sqrt(k)
    yak2 = np.log(k) * sm**2 * log2b(X, Y, sm)
    goreli2 = np.linalg.norm(dog - yak2) / np.linalg.norm(dog)
    print(f"k={k:.4f}: göreli hata {goreli:.4f}, korelasyon {kor:.5f}; "
          f"sigma*sqrt(k)'da LoG ile göreli hata {goreli2:.4f}")

# ================================================================ 2. Ölçek seçimi
baslik("2. Ölçek seçimi: Gauss lekesi (s0 = 4)")
s0 = 4.0
sig = np.linspace(0.5, 12, 23001)
st2 = sig**2 + s0**2                                   # G_sigma * G_s0 = G_sqrt(sigma^2+s0^2)
log_merkez = -2 / st2 / (2 * np.pi * st2)              # Laplace(G_st)(0) = -2/st^2 * 1/(2 pi st^2)
norm_yanit = np.abs(sig**2 * log_merkez)
ham_yanit = np.abs(log_merkez)
print(f"sigma^2-normalleştirilmiş |yanıt| tepesi sigma = {sig[np.argmax(norm_yanit)]:.4f} (kuram s0 = {s0})")
print(f"normalleştirilmemiş |yanıt|: sigma=0.5'te {ham_yanit[0]:.5f}, 12'de {ham_yanit[-1]:.6f}; "
      f"tekdüze azalan mı? {bool(np.all(np.diff(ham_yanit) < 0))}")
k = 2 ** (1 / S)
dog_yanit = np.abs(1 / (2 * np.pi * (k**2 * sig**2 + s0**2)) - 1 / (2 * np.pi * (sig**2 + s0**2)))
print(f"DoG (k=2^(1/3)) |yanıt| tepesi sigma = {sig[np.argmax(dog_yanit)]:.4f} "
      f"(kuram s0/sqrt(k) = {s0 / np.sqrt(k):.4f}); tepe/(k-1) = {dog_yanit.max() / (k - 1):.5f}, "
      f"normalleştirilmiş LoG tepesi = {norm_yanit.max():.5f}")

fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
ax[0].plot(sig, norm_yanit / norm_yanit.max(), label=r"$|\sigma^2\nabla^2 G|$ (normalleştirilmiş)")
ax[0].plot(sig, ham_yanit / ham_yanit.max(), "--", label=r"$|\nabla^2 G|$ (ham)")
ax[0].plot(sig, dog_yanit / dog_yanit.max(), ":", label="|DoG|, k = 2^(1/3)")
ax[0].axvline(s0, color="gray", lw=0.8)
ax[0].axvline(s0 / np.sqrt(k), color="gray", lw=0.8, ls=":")
ax[0].set_xlabel("σ (piksel)"); ax[0].set_ylabel("yanıt / en büyük")
ax[0].set_title("Lekenin merkezinde yanıt (s0 = 4)"); ax[0].legend(fontsize=8)
kk = [1.05, 1.1, 1.2, 2 ** (1 / 3), 1.3, 2 ** 0.5, 1.6, 1.8, 2.0]
hata = []
for kv in kk:
    dog = gauss2(X, Y, kv * s) - gauss2(X, Y, s)
    yak = (kv - 1) * s**2 * log2b(X, Y, s)
    hata.append(np.linalg.norm(dog - yak) / np.linalg.norm(dog))
ax[1].plot(kk, hata, "o-")
ax[1].set_xlabel("k"); ax[1].set_ylabel("göreli L2 hata")
ax[1].set_title(r"DoG ile $(k-1)\sigma^2\nabla^2G$ farkı (σ = 1,6)")
ax[1].grid(alpha=0.3)
fig.tight_layout(); fig.savefig(CIKTI / "0009_olcek_secimi.png", dpi=110); plt.close(fig)

# ================================================================ 3. Elle örnek
baslik("3. Elle örnek (D birimi: 1e-3)")
D0 = 50.0
g = np.array([12.5, -7.5, 2.0])
A = np.array([[-40.0, 10.0, 0.0], [10.0, -20.0, 0.0], [0.0, 0.0, -20.0]])
kup = np.zeros((3, 3, 3))                               # kup[s, y, x], ofset -1..1
for si in range(3):
    for yi in range(3):
        for xi in range(3):
            v = np.array([xi - 1, yi - 1, si - 1], float)   # (x, y, s)
            kup[si, yi, xi] = D0 + g @ v + 0.5 * v @ A @ v
print("orta katman (s=0) satırlar y=-1,0,1:\n", kup[1])
print("alt katman (s=-1):\n", kup[0]); print("üst katman (s=+1):\n", kup[2])
komsu = np.delete(kup.ravel(), 13)
print(f"merkez {kup[1, 1, 1]:.1f}; 26 komşunun en büyüğü {komsu.max():.2f} -> en büyük mü? {kup[1, 1, 1] > komsu.max()}")
c = kup[1, 1, 1]
dD = np.array([(kup[1, 1, 2] - kup[1, 1, 0]) / 2, (kup[1, 2, 1] - kup[1, 0, 1]) / 2, (kup[2, 1, 1] - kup[0, 1, 1]) / 2])
dxx = kup[1, 1, 2] + kup[1, 1, 0] - 2 * c
dyy = kup[1, 2, 1] + kup[1, 0, 1] - 2 * c
dss = kup[2, 1, 1] + kup[0, 1, 1] - 2 * c
dxy = (kup[1, 2, 2] - kup[1, 2, 0] - kup[1, 0, 2] + kup[1, 0, 0]) / 4
dxs = (kup[2, 1, 2] - kup[2, 1, 0] - kup[0, 1, 2] + kup[0, 1, 0]) / 4
dys = (kup[2, 2, 1] - kup[2, 0, 1] - kup[0, 2, 1] + kup[0, 0, 1]) / 4
H = np.array([[dxx, dxy, dxs], [dxy, dyy, dys], [dxs, dys, dss]])
print("gradyan (fark):", dD, " Hessian (fark):\n", H)
xhat = -np.linalg.solve(H, dD)
Dhat = c + 0.5 * dD @ xhat
print(f"x_hat = {xhat};  D(x_hat) = {Dhat:.4f} (1e-3) = {Dhat * 1e-3:.4f}; |D| >= 0.03? {abs(Dhat * 1e-3) >= 0.03}")
tr, det = dxx + dyy, dxx * dyy - dxy**2
print(f"kenar: tr = {tr}, det = {det}, tr^2/det = {tr**2 / det:.4f}, eşik (r+1)^2/r = {(R_KENAR + 1)**2 / R_KENAR:.1f} -> geçer mi? {det > 0 and tr**2 / det < (R_KENAR + 1)**2 / R_KENAR}")
H2 = np.array([[-40.0, 0.0], [0.0, -2.0]])
tr2, det2 = np.trace(H2), np.linalg.det(H2)
print(f"kenar örneği diag(-40,-2): tr^2/det = {tr2**2 / det2:.4f} -> geçer mi? {tr2**2 / det2 < 12.1}")
hl, hc, hr = 6.0, 10.0, 8.0
off = 0.5 * (hl - hr) / (hl - 2 * hc + hr)
print(f"parabol: kutu 5, komşular (6, 10, 8): ofset {off:.4f}, açı {(5 + off) * 10:.2f} derece")
rb, cb, ob = 1.3, 2.6, 4.25
r0, c0, o0 = int(np.floor(rb)), int(np.floor(cb)), int(np.floor(ob))
fr, fc, fo = rb - r0, cb - c0, ob - o0
w = {}
for dr in (0, 1):
    for dc in (0, 1):
        for do in (0, 1):
            w[(r0 + dr, c0 + dc, o0 + do)] = (fr if dr else 1 - fr) * (fc if dc else 1 - fc) * (fo if do else 1 - fo)
print("üç doğrusal ağırlıklar:", {k_: round(v_, 4) for k_, v_ in w.items()}, " toplam", round(sum(w.values()), 6))
v = np.array([0.9, 0.3, 0.3, 0.1])
v = v / np.linalg.norm(v)
vk = np.minimum(v, KIRPMA)
print(f"kırpma: v = {v}, kırpılmış = {vk}, norm {np.linalg.norm(vk):.4f}, yeniden normalleştirilmiş = {vk / np.linalg.norm(vk)}")
for d1, d2 in [(0.30, 0.45), (0.40, 0.44)]:
    print(f"oran testi: d1={d1}, d2={d2}, oran {d1 / d2:.4f} -> 0.8 ile kabul? {d1 / d2 < 0.8}")
a = np.array([0.5, 0.3, 0.2]); b = np.array([0.2, 0.3, 0.5])
e2 = np.sum((np.sqrt(a) - np.sqrt(b)) ** 2)
print(f"RootSIFT: ||sqrt(a)-sqrt(b)||^2 = {e2:.4f}; 2 - 2*sum(sqrt(ab)) = {2 - 2 * np.sum(np.sqrt(a * b)):.4f}; "
      f"Bhattacharyya katsayısı {np.sum(np.sqrt(a * b)):.4f}")


# ================================================================ 4. NumPy DoG piramidi
baslik("4. NumPy ile DoG piramidi")


def gauss_cekirdek(sigma):
    """cv2.getGaussianKernel ile aynı: boy = round(8 sigma + 1) | 1 (float görüntü), toplam 1."""
    n = int(np.floor(sigma * 8 + 1 + 0.5)) | 1
    x = np.arange(n) - (n - 1) / 2
    k_ = np.exp(-x**2 / (2 * sigma**2))
    return (k_ / k_.sum()).astype(np.float32)


def yansit_dolgu(a, p, eksen):
    """BORDER_REFLECT_101: kenar pikseli tekrarlanmaz. Küçük dizide çok katlı yansıma."""
    n = a.shape[eksen]
    idx = np.arange(-p, n + p)
    if n == 1:
        idx = np.zeros_like(idx)
    else:
        per = 2 * (n - 1)
        idx = np.mod(idx, per)
        idx = np.where(idx >= n, per - idx, idx)
    return np.take(a, idx, axis=eksen)


def gauss_bulanik(img, sigma):
    """Ayrılabilir Gauss: önce satır, sonra sütun (float32)."""
    k_ = gauss_cekirdek(sigma)
    r = len(k_) // 2
    p = yansit_dolgu(img, r, 1)
    yat = np.zeros_like(img)
    for j in range(len(k_)):
        yat += k_[j] * p[:, j:j + img.shape[1]]
    p = yansit_dolgu(yat, r, 0)
    out = np.zeros_like(img)
    for i in range(len(k_)):
        out += k_[i] * p[i:i + img.shape[0], :]
    return out


def iki_kat_dogrusal(img):
    """cv2.resize(..., 2x, INTER_LINEAR): kaynak x = (dx + 0.5)/2 - 0.5, kenarda kenetle."""
    def eksen(n):
        f = (np.arange(2 * n) + 0.5) / 2 - 0.5
        i0 = np.floor(f).astype(int)
        t = f - i0
        t = np.where(i0 < 0, 0.0, t); i0 = np.where(i0 < 0, 0, i0)
        t = np.where(i0 >= n - 1, 0.0, t); i0 = np.where(i0 >= n - 1, n - 1, i0)
        i1 = np.minimum(i0 + 1, n - 1)
        return i0, i1, t.astype(np.float32)
    y0, y1, ty = eksen(img.shape[0]); x0, x1, tx = eksen(img.shape[1])
    sat = img[y0] * (1 - ty)[:, None] + img[y1] * ty[:, None]
    return sat[:, x0] * (1 - tx)[None, :] + sat[:, x1] * tx[None, :]


def yari_en_yakin(img):
    """cv2.resize(..., (w//2, h//2), INTER_NEAREST): kaynak indis floor(d * n/(n//2)); çift boyda her 2. piksel."""
    h_, w_ = img.shape
    iy = np.minimum(np.floor(np.arange(h_ // 2) * (h_ / (h_ // 2))).astype(int), h_ - 1)
    ix = np.minimum(np.floor(np.arange(w_ // 2) * (w_ / (w_ // 2))).astype(int), w_ - 1)
    return img[np.ix_(iy, ix)].copy()


def piramit(gri):
    """OpenCV SIFT kuralı: 2x büyüt, taban sigma0, oktav başına S+3 Gauss, S+2 DoG."""
    taban = iki_kat_dogrusal(gri.astype(np.float32))
    taban = gauss_bulanik(taban, np.sqrt(max(SIGMA0**2 - (2 * SIGMA_GIRDI) ** 2, 0.01)))
    n_okt = int(round(np.log2(min(taban.shape)) - 2)) + 1          # firstOctave = -1
    k_ = 2 ** (1 / S)
    sig_ek = [SIGMA0] + [np.sqrt((SIGMA0 * k_**i) ** 2 - (SIGMA0 * k_**(i - 1)) ** 2) for i in range(1, S + 3)]
    gp, dp = [], []
    for o in range(n_okt):
        kat = []
        for i in range(S + 3):
            if o == 0 and i == 0:
                kat.append(taban)
            elif i == 0:
                kat.append(yari_en_yakin(gp[o - 1][S]))                # sigma = 2*sigma0 olan katman
            else:
                kat.append(gauss_bulanik(kat[-1], sig_ek[i]))
        gp.append(kat)
        dp.append([kat[i + 1] - kat[i] for i in range(S + 2)])
    return gp, dp, sig_ek


box = oku_gri("box.png")
t0 = time.perf_counter()
gp, dp, sig_ek = piramit(box)
t_pir = time.perf_counter() - t0
print(f"box.png {box.shape}; oktav sayısı {len(gp)}; oktav boyları {[g_[0].shape for g_ in gp]}")
print("ek sigma (artımlı):", np.round(sig_ek, 4), "; toplam sigma:", np.round([SIGMA0 * 2 ** (i / S) for i in range(S + 3)], 4))
# OpenCV ile aynı piramit (cv2.resize + cv2.GaussianBlur) ve karşılaştırma
ref = cv2.resize(box.astype(np.float32), None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR)
print(f"2x büyütme: NumPy - cv2.resize en büyük fark {np.abs(iki_kat_dogrusal(box.astype(np.float32)) - ref).max():.2e}")
ref = cv2.GaussianBlur(ref, (0, 0), np.sqrt(SIGMA0**2 - 1.0))
fark = []
for o in range(len(gp)):
    for i in range(S + 3):
        if o == 0 and i == 0:
            r_ = ref
        elif i == 0:
            r_ = cv2.resize(r_kat[S], (r_kat[S].shape[1] // 2, r_kat[S].shape[0] // 2), interpolation=cv2.INTER_NEAREST)
        else:
            r_ = cv2.GaussianBlur(r_, (0, 0), sig_ek[i])
        if i == 0:
            r_kat = [r_]
        else:
            r_kat.append(r_)
        fark.append(np.abs(gp[o][i] - r_).max())
print(f"Gauss piramidi (0-255 ölçeği): NumPy - OpenCV en büyük fark {max(fark):.2e} (eşik 1e-2); süre NumPy {t_pir * 1e3:.0f} ms")

# ================================================================ 5. Uç değer, iyileştirme, eleme, yönelim
baslik("5. Uç değer arama ve eleme (NumPy) ile cv2.SIFT")


def uc_degerler(dp, esik):
    """26 komşuda uç değer: |v| > esik ve (v>0, v >= komşular) ya da (v<0, v <= komşular)."""
    adaylar = []
    for o, kat in enumerate(dp):
        h_, w_ = kat[0].shape
        if h_ <= 2 * KENAR_PAY or w_ <= 2 * KENAR_PAY:
            continue
        for i in range(1, S + 1):
            kup3 = np.stack(kat[i - 1:i + 2])                     # (3, h, w)
            c_ = kup3[1, 1:-1, 1:-1]
            mx = np.full_like(c_, -np.inf); mn = np.full_like(c_, np.inf)
            for dz in range(3):
                for dy in range(3):
                    for dx in range(3):
                        v_ = kup3[dz, dy:dy + h_ - 2, dx:dx + w_ - 2]
                        mx = np.maximum(mx, v_); mn = np.minimum(mn, v_)
            m = (np.abs(c_) > esik) & (((c_ > 0) & (c_ >= mx)) | ((c_ < 0) & (c_ <= mn)))
            ys, xs = np.nonzero(m)
            ys, xs = ys + 1, xs + 1
            ic = (ys >= KENAR_PAY) & (ys < h_ - KENAR_PAY) & (xs >= KENAR_PAY) & (xs < w_ - KENAR_PAY)
            adaylar += [(o, i, int(y_), int(x_)) for y_, x_ in zip(ys[ic], xs[ic])]
    return adaylar


def turevler(kat, i, r, c):
    """Merkezi farkla gradyan ve 3x3 Hessian; D birimi [0,1] (1/255)."""
    im, pr, nx = kat[i], kat[i - 1], kat[i + 1]
    s_ = 1 / 255
    dD = np.array([(im[r, c + 1] - im[r, c - 1]) * 0.5 * s_, (im[r + 1, c] - im[r - 1, c]) * 0.5 * s_,
                   (nx[r, c] - pr[r, c]) * 0.5 * s_], dtype=np.float64)
    v2 = 2.0 * im[r, c]
    dxx = (im[r, c + 1] + im[r, c - 1] - v2) * s_
    dyy = (im[r + 1, c] + im[r - 1, c] - v2) * s_
    dss = (nx[r, c] + pr[r, c] - v2) * s_
    dxy = (im[r + 1, c + 1] - im[r + 1, c - 1] - im[r - 1, c + 1] + im[r - 1, c - 1]) * 0.25 * s_
    dxs = (nx[r, c + 1] - nx[r, c - 1] - pr[r, c + 1] + pr[r, c - 1]) * 0.25 * s_
    dys = (nx[r + 1, c] - nx[r - 1, c] - pr[r + 1, c] + pr[r - 1, c]) * 0.25 * s_
    H_ = np.array([[dxx, dxy, dxs], [dxy, dyy, dys], [dxs, dys, dss]], dtype=np.float64)
    return dD, H_


def iyilestir(dp, o, i, r, c, kontrast=KONTRAST, r_kenar=R_KENAR):
    """Taylor ile alt piksel; 0.5 kuralıyla taşı; kontrast ve kenar eleme. Sonuç ya da elenme nedeni."""
    kat = dp[o]
    h_, w_ = kat[0].shape
    for adim in range(MAKS_ADIM):
        dD, H_ = turevler(kat, i, r, c)
        try:
            X_ = np.linalg.solve(H_, dD)
        except np.linalg.LinAlgError:
            return None, "tekil"
        xc, xr, xi = -X_
        if abs(xi) < 0.5 and abs(xr) < 0.5 and abs(xc) < 0.5:
            break
        if max(abs(xi), abs(xr), abs(xc)) > 1e6:
            return None, "ıraksak"
        c += int(round(xc)); r += int(round(xr)); i += int(round(xi))
        if i < 1 or i > S or c < KENAR_PAY or c >= w_ - KENAR_PAY or r < KENAR_PAY or r >= h_ - KENAR_PAY:
            return None, "dışarı"
    else:
        return None, "yakınsamadı"
    dD, H_ = turevler(kat, i, r, c)
    kontr = kat[i][r, c] / 255 + 0.5 * dD @ np.array([xc, xr, xi])
    if abs(kontr) * S < kontrast:
        return None, "kontrast"
    tr_ = H_[0, 0] + H_[1, 1]
    det_ = H_[0, 0] * H_[1, 1] - H_[0, 1] ** 2
    if det_ <= 0:
        return None, "det<=0"
    if tr_ * tr_ * r_kenar >= (r_kenar + 1) ** 2 * det_:
        return None, "kenar"
    return dict(o=o, i=i, r=r, c=c, xc=xc, xr=xr, xi=xi, kontr=kontr), "kabul"


def yon_histogrami(img, y, x, yaricap, sigma, yumusat=True):
    """36 kutulu yönelim histogramı (OpenCV calcOrientationHist kuralı; y yukarı pozitif)."""
    h_, w_ = img.shape
    ii, jj = np.mgrid[-yaricap:yaricap + 1, -yaricap:yaricap + 1]
    yy, xx = y + ii, x + jj
    m = (yy > 0) & (yy < h_ - 1) & (xx > 0) & (xx < w_ - 1)
    yy, xx, ii, jj = yy[m], xx[m], ii[m], jj[m]
    dx = img[yy, xx + 1] - img[yy, xx - 1]
    dy = img[yy - 1, xx] - img[yy + 1, xx]
    agirlik = np.exp(-(ii**2 + jj**2) / (2 * sigma**2))
    aci = np.degrees(np.arctan2(dy, dx)) % 360
    kutu = np.floor(ORI_KUTU / 360 * aci + 0.5).astype(int) % ORI_KUTU
    hist = np.bincount(kutu, weights=agirlik * np.hypot(dx, dy), minlength=ORI_KUTU)
    if yumusat:   # OpenCV: [1 4 6 4 1]/16 dairesel düzgünleştirme (makalede yok)
        hist = (np.roll(hist, 2) + np.roll(hist, -2)) / 16 + (np.roll(hist, 1) + np.roll(hist, -1)) * 4 / 16 + hist * 6 / 16
    return hist


def baskin_yonler(hist):
    """En büyüğün %80'ini geçen yerel tepeler; üç kutulu parabol ile ara değer. OpenCV açı kuralı: 360 - aci."""
    n = len(hist)
    esik = hist.max() * ORI_TEPE
    acilar = []
    for j in range(n):
        l_, r_ = hist[(j - 1) % n], hist[(j + 1) % n]
        if hist[j] > l_ and hist[j] > r_ and hist[j] >= esik:
            b_ = j + 0.5 * (l_ - r_) / (l_ - 2 * hist[j] + r_)
            b_ = b_ + n if b_ < 0 else (b_ - n if b_ >= n else b_)
            a_ = 360 - 360 / n * b_
            acilar.append(0.0 if abs(a_ - 360) < 1e-6 else a_)
    return acilar


def numpy_sift_noktalari(gp, dp, kontrast=KONTRAST, r_kenar=R_KENAR, yumusat=True):
    esik = np.floor(0.5 * kontrast / S * 255)
    adaylar = uc_degerler(dp, esik)
    sayac = {}
    noktalar = []
    for (o, i, r, c) in adaylar:
        sonuc, neden = iyilestir(dp, o, i, r, c, kontrast, r_kenar)
        sayac[neden] = sayac.get(neden, 0) + 1
        if sonuc is None:
            continue
        o, i, r, c = sonuc["o"], sonuc["i"], sonuc["r"], sonuc["c"]
        boy_okt = SIGMA0 * 2 ** ((i + sonuc["xi"]) / S)               # oktav içi sigma
        hist = yon_histogrami(gp[o][i], r, c, int(round(ORI_YARICAP * boy_okt)), ORI_SIG * boy_okt, yumusat)
        for a_ in baskin_yonler(hist):
            olcek = 2.0 ** (o - 1)                                     # firstOctave = -1
            noktalar.append(dict(x=(c + sonuc["xc"]) * olcek, y=(r + sonuc["xr"]) * olcek,
                                 boy=2 * boy_okt * olcek, aci=a_, yanit=abs(sonuc["kontr"]), o=o, i=i))
    return adaylar, sayac, noktalar


t0 = time.perf_counter()
adaylar, sayac, bizim = numpy_sift_noktalari(gp, dp)
t_np = time.perf_counter() - t0
konum_sayisi = sayac.get("kabul", 0)
print(f"eşik floor(0.5*0.04/3*255) = {np.floor(0.5 * KONTRAST / S * 255):.0f} (0-255 ölçeğinde DoG)")
print(f"26 komşu uç değer adayı: {len(adaylar)}; iyileştirmede: {sayac}")
yon_sayisi = np.unique(np.array([[b_["x"], b_["y"], b_["boy"]] for b_ in bizim]), axis=0, return_counts=True)[1]
print(f"kabul edilen konum {konum_sayisi}; yönelimle anahtar nokta {len(bizim)}; "
      f"birden çok yön alan konum %{100 * np.mean(yon_sayisi > 1):.1f} (en çok {yon_sayisi.max()} yön); süre {t_np:.2f} s")
sift = cv2.SIFT_create()
kp_cv = sift.detect(box, None)
print(f"cv2.SIFT_create().detect: {len(kp_cv)} anahtar nokta; en küçük yanıt {min(k_.response for k_ in kp_cv):.5f} "
      f"(eşik 0.04/3 = {KONTRAST / S:.5f})")
P_cv = np.array([[k_.pt[0], k_.pt[1], k_.size, k_.angle] for k_ in kp_cv])
P_np = np.array([[b_["x"], b_["y"], b_["boy"], b_["aci"]] for b_ in bizim])
print(f"NumPy tekrarsız nokta (konum, boy, açı aynı olanlar bir sayılır): {len(np.unique(np.round(P_np, 3), axis=0))} "
      f"(OpenCV ikizleri siler)")


def eslesen_oran(A_, B_, tol_xy=0.01, tol_boy=0.01, tol_aci=1.0):
    """A'daki her nokta için B'de konumu, boyu ve açısı tutan nokta var mı?"""
    say = 0
    for p in A_:
        d = np.hypot(B_[:, 0] - p[0], B_[:, 1] - p[1])
        da = np.abs((B_[:, 3] - p[3] + 180) % 360 - 180)
        if np.any((d < tol_xy) & (np.abs(B_[:, 2] - p[2]) < tol_boy) & (da < tol_aci)):
            say += 1
    return say / len(A_)


print(f"NumPy noktalarının OpenCV'de karşılığı (konum < 0.01 px, boy < 0.01 px, açı < 1 derece): "
      f"%{100 * eslesen_oran(P_np, P_cv):.1f}; OpenCV noktalarının NumPy'de karşılığı %{100 * eslesen_oran(P_cv, P_np):.1f} (eşik %95)")
_, _, bizim_dz = numpy_sift_noktalari(gp, dp, yumusat=False)
P_dz = np.array([[b_["x"], b_["y"], b_["boy"], b_["aci"]] for b_ in bizim_dz])
print(f"histogram düzgünleştirmesi kapalı: {len(bizim_dz)} nokta; OpenCV'de karşılığı %{100 * eslesen_oran(P_dz, P_cv):.1f}")
for kt in [0.04, 0.09]:
    n_ = len(cv2.SIFT_create(contrastThreshold=kt).detect(box, None))
    print(f"contrastThreshold={kt} (|D| eşiği {kt / S:.4f}): {n_} nokta")
for rk in [5.0, 10.0, 1e9]:
    n_ = len(cv2.SIFT_create(edgeThreshold=rk).detect(box, None))
    print(f"edgeThreshold={rk:g}: {n_} nokta")

# Şekil: bir oktavın Gauss ve DoG katmanları + eleme aşamaları
fig = plt.figure(figsize=(15, 7.8))
gs = fig.add_gridspec(3, 6)
ax = np.array([[fig.add_subplot(gs[r, c]) for c in range(6)] for r in range(2)], dtype=object)
for i in range(S + 3):
    ax[0, i].imshow(gp[1][i], cmap="gray"); ax[0, i].set_title(f"L, σ={SIGMA0 * 2 ** (i / S):.2f}".replace(".", ","), fontsize=9)
for i in range(S + 2):
    v_ = np.abs(dp[1][i]).max()
    ax[1, i].imshow(dp[1][i], cmap="RdBu_r", vmin=-v_, vmax=v_); ax[1, i].set_title(f"D{i} = L{i + 1} - L{i}", fontsize=9)
ax[1, 5].axis("off")
ax[1, 5].text(0.0, 0.5, "Oktav 1 (asıl çözünürlük)\nüst: Gauss katmanları\norta: DoG katmanları\n"
              "uç değer yalnız D1, D2, D3'te\naranır (iki komşusu var)", fontsize=9, va="center")
aday_xy = np.array([[c_ * 2.0 ** (o_ - 1), r_ * 2.0 ** (o_ - 1)] for (o_, i_, r_, c_) in adaylar])
asamalar = [("26 komşu adayı", aday_xy)]
kontrast_gecen, kenar_gecen = [], []
for (o_, i_, r_, c_) in adaylar:
    snc, nd = iyilestir(dp, o_, i_, r_, c_, KONTRAST, 1e12)
    if snc is not None:
        kontrast_gecen.append([(snc["c"] + snc["xc"]) * 2.0 ** (o_ - 1), (snc["r"] + snc["xr"]) * 2.0 ** (o_ - 1)])
asamalar.append(("iyileştirme, kontrast ve det > 0 sonrası", np.array(kontrast_gecen)))
asamalar.append(("kenar elemesinden sonra (konum)", np.unique(P_np[:, :2], axis=0)))
alt = [fig.add_subplot(gs[2, 2 * j:2 * j + 2]) for j in range(3)]
for a_, (ad, P_) in zip(alt, asamalar):
    a_.imshow(box, cmap="gray"); a_.plot(P_[:, 0], P_[:, 1], "r.", ms=2.5); a_.set_title(f"{ad}: {len(P_)}", fontsize=9)
for a_ in list(ax.ravel()) + alt:
    a_.set_xticks([]); a_.set_yticks([])
fig.tight_layout(); fig.savefig(CIKTI / "0009_dog_piramidi.png", dpi=100); plt.close(fig)
print(f"şekil aşamaları: aday {len(aday_xy)}, kontrast sonrası {len(kontrast_gecen)}, kenar sonrası konum {konum_sayisi}")

# ================================================================ 6. Tanımlayıcı
baslik("6. NumPy ile 128 boyutlu tanımlayıcı ve cv2.SIFT")


def tanimlayici(img, ptf, aci, olcek_okt, d=D_HUCRE, n=N_YON):
    """OpenCV calcSIFTDescriptor kuralı. ptf oktav koordinatı, aci derece (OpenCV: 360 - kp.angle)."""
    px, py = int(np.floor(ptf[0] + 0.5)), int(np.floor(ptf[1] + 0.5))
    cos_t, sin_t = np.cos(np.radians(aci)), np.sin(np.radians(aci))
    hucre = HUCRE_CARPAN * olcek_okt
    yaricap = int(np.floor(hucre * np.sqrt(2) * (d + 1) * 0.5 + 0.5))
    yaricap = min(yaricap, int(np.hypot(*img.shape)))
    cos_t, sin_t = cos_t / hucre, sin_t / hucre
    ii, jj = np.mgrid[-yaricap:yaricap + 1, -yaricap:yaricap + 1]
    c_rot = jj * cos_t - ii * sin_t
    r_rot = jj * sin_t + ii * cos_t
    rbin, cbin = r_rot + d / 2 - 0.5, c_rot + d / 2 - 0.5
    rr, cc = py + ii, px + jj
    h_, w_ = img.shape
    m = (rbin > -1) & (rbin < d) & (cbin > -1) & (cbin < d) & (rr > 0) & (rr < h_ - 1) & (cc > 0) & (cc < w_ - 1)
    rr, cc, rbin, cbin, c_rot, r_rot = rr[m], cc[m], rbin[m], cbin[m], c_rot[m], r_rot[m]
    dx = img[rr, cc + 1] - img[rr, cc - 1]
    dy = img[rr - 1, cc] - img[rr + 1, cc]
    W = np.exp(-(c_rot**2 + r_rot**2) / (d * d * 0.5))                 # sigma = d/2 hücre
    obin = ((np.degrees(np.arctan2(dy, dx)) % 360) - aci) * (n / 360)
    mag = np.hypot(dx, dy) * W
    r0, c0, o0 = np.floor(rbin).astype(int), np.floor(cbin).astype(int), np.floor(obin).astype(int)
    fr, fc, fo = rbin - r0, cbin - c0, obin - o0
    o0 = np.where(o0 < 0, o0 + n, o0); o0 = np.where(o0 >= n, o0 - n, o0)
    hist = np.zeros((d + 2, d + 2, n + 2))
    for dr in (0, 1):
        for dc in (0, 1):
            for do in (0, 1):
                wt = (fr if dr else 1 - fr) * (fc if dc else 1 - fc) * (fo if do else 1 - fo)
                np.add.at(hist, (r0 + 1 + dr, c0 + 1 + dc, o0 + do), mag * wt)
    hist[:, :, 0] += hist[:, :, n]; hist[:, :, 1] += hist[:, :, n + 1]   # yön ekseni dairesel
    v_ = hist[1:d + 1, 1:d + 1, :n].ravel().astype(np.float64)
    ham = v_.copy()
    v_ = np.minimum(v_, KIRPMA * np.linalg.norm(v_))
    v_ = v_ * (TAMSAYI_CARPAN / max(np.linalg.norm(v_), 1e-7))
    return np.clip(np.floor(v_ + 0.5), 0, 255), ham


kp_cv, des_cv = sift.detectAndCompute(box, None)
des_np, kosinus, ham_liste = [], [], []
for k_ in kp_cv:
    okt = k_.octave & 255
    okt = okt if okt < 128 else okt - 256
    kat = (k_.octave >> 8) & 255
    olc_ = 2.0 ** (-okt)
    aci = 360 - k_.angle
    aci = 0.0 if abs(aci - 360) < 1e-6 else aci
    dsk, ham = tanimlayici(gp[okt + 1][kat], (k_.pt[0] * olc_, k_.pt[1] * olc_), aci, k_.size * olc_ * 0.5)
    des_np.append(dsk); ham_liste.append(ham)
des_np = np.array(des_np)
kos = np.sum(des_np * des_cv, 1) / (np.linalg.norm(des_np, axis=1) * np.linalg.norm(des_cv, axis=1))
print(f"{len(kp_cv)} nokta: kosinüs benzerliği medyan {np.median(kos):.5f}, en küçük {kos.min():.5f}, "
      f"%{100 * np.mean(kos > 0.99):.1f}'i > 0.99 (eşik: medyan > 0.99)")
print(f"aynı tam sayı olan bileşen oranı %{100 * np.mean(des_np == des_cv):.1f}; en büyük mutlak fark {np.abs(des_np - des_cv).max():.0f}")
nrm = np.linalg.norm(des_cv, axis=1)
print(f"cv2 tanımlayıcı normu: en küçük {nrm.min():.2f}, en büyük {nrm.max():.2f} (512 x birim vektör, tamsayıya yuvarlanmış)")
print(f"cv2 tanımlayıcı en büyük bileşen {des_cv.max():.0f} = {des_cv.max() / 512:.3f} x 512 (kırpma eşiği 0.2 x 512 = 102.4)")
ham = np.array(ham_liste)
ham_n = ham / np.linalg.norm(ham, axis=1, keepdims=True)
print(f"kırpmadan önce: noktaların %{100 * np.mean((ham_n > KIRPMA).any(1)):.1f}'inde en az bir bileşen > 0.2; "
      f"kırpılan bileşen oranı %{100 * np.mean(ham_n > KIRPMA):.2f}")
i_dom = int(np.argmax(ham_n.max(1)))
v_ = np.minimum(ham_n[i_dom], KIRPMA)
print(f"en baskın noktada: en büyük bileşen {ham_n[i_dom].max():.3f}; kırpınca norm {np.linalg.norm(v_):.3f}; "
      f"yeniden normalleştirince en büyük {v_.max() / np.linalg.norm(v_):.3f}")
# ışık değişmezliği: I -> a I + b
parlak = np.clip(box.astype(np.float64) * 0.6 + 40, 0, 255).astype(np.uint8)
_, des_p = sift.compute(parlak, kp_cv)
kos_p = np.sum(des_p * des_cv, 1) / (np.linalg.norm(des_p, axis=1) * np.linalg.norm(des_cv, axis=1))
print(f"I -> 0.6 I + 40 (aynı noktalar): kosinüs medyan {np.median(kos_p):.4f}, en küçük {kos_p.min():.4f} "
      f"(fark yalnız uint8 yuvarlamasından)")

# ================================================================ 7. Leke ölçeği
baslik("7. Sentetik Gauss lekesi: bulunan boyut")
for s0 in [3.0, 6.0]:
    yy, xx = np.mgrid[0:161, 0:161]
    leke = (40 + 160 * np.exp(-((xx - 80.0) ** 2 + (yy - 80.0) ** 2) / (2 * s0**2))).astype(np.uint8)
    kps = cv2.SIFT_create().detect(leke, None)
    merkez = [k_ for k_ in kps if np.hypot(k_.pt[0] - 80, k_.pt[1] - 80) < 1.0]
    en = max(merkez, key=lambda k_: k_.response)
    print(f"s0={s0}: merkezdeki nokta ({en.pt[0]:.2f}, {en.pt[1]:.2f}), size {en.size:.3f} -> sigma = size/2 = {en.size / 2:.3f}; "
          f"kuram s0/sqrt(k) = {s0 / np.sqrt(2 ** (1 / 3)):.3f} (bulanıklığı hesaba katınca sqrt(s0^2 - 0.5^2)/sqrt(k) = "
          f"{np.sqrt(s0**2 - 0.25) / np.sqrt(2 ** (1 / 3)):.3f})")

# ================================================================ 8. Tekrarlanabilirlik
baslik("8. Tekrarlanabilirlik: ölçek değişimi (graf1.png)")
graf1 = oku_gri("graf1.png")
kp0 = sift.detect(graf1, None)
P0 = np.array([[k_.pt[0], k_.pt[1], k_.size] for k_ in kp0])
for olc_ in [0.5, 0.75, 1.5]:
    img_s = cv2.resize(graf1, None, fx=olc_, fy=olc_, interpolation=cv2.INTER_AREA if olc_ < 1 else cv2.INTER_LINEAR)
    kp1 = sift.detect(img_s, None)
    P1 = np.array([[k_.pt[0], k_.pt[1], k_.size] for k_ in kp1])
    # eşleme: konumu (x+0.5)*s-0.5 kuralıyla taşı; konum farkı < sigma, ölçek oranı sqrt(2) içinde (Lowe §3.2)
    tasi = np.c_[(P0[:, 0] + 0.5) * olc_ - 0.5, (P0[:, 1] + 0.5) * olc_ - 0.5, P0[:, 2] * olc_]
    tutan = 0
    for p in tasi:
        d = np.hypot(P1[:, 0] - p[0], P1[:, 1] - p[1])
        oran = P1[:, 2] / p[2]
        if np.any((d < p[2] / 2) & (oran > 1 / np.sqrt(2)) & (oran < np.sqrt(2))):
            tutan += 1
    print(f"ölçek {olc_}: {len(kp0)} ve {len(kp1)} nokta; tekrarlanabilirlik {tutan / len(kp0):.3f} "
          f"(küçük kümeye göre {tutan / min(len(kp0), len(kp1)):.3f})")

# ================================================================ 9. Eşleme
baslik("9. Eşleme: box.png ve box_in_scene.png")
sahne = oku_gri("box_in_scene.png")
kpA, dA = sift.detectAndCompute(box, None)
kpB, dB = sift.detectAndCompute(sahne, None)
print(f"nokta sayısı: box {len(kpA)}, sahne {len(kpB)}")
bf = cv2.BFMatcher(cv2.NORM_L2)
t0 = time.perf_counter(); knn = bf.knnMatch(dA, dB, k=2); t_bf = (time.perf_counter() - t0) * 1e3
ters = bf.match(dB, dA)
ters_en = {m.queryIdx: m.trainIdx for m in ters}
ptsA = np.float32([k_.pt for k_ in kpA]); ptsB = np.float32([k_.pt for k_ in kpB])
# referans homografi: oran 0.7 + RANSAC (Ders 0011-0012); "doğru" = ona göre 5 px içinde
iyi = [m for m, n_ in knn if m.distance < 0.7 * n_.distance]
Hr, mask = cv2.findHomography(ptsA[[m.queryIdx for m in iyi]], ptsB[[m.trainIdx for m in iyi]], cv2.RANSAC, 3.0)
print(f"referans homografi: oran 0.7 ile {len(iyi)} eşleşme, RANSAC iç değer {int(mask.sum())}")


def dogru_mu(eslesmeler):
    a_ = ptsA[[m.queryIdx for m in eslesmeler]].reshape(-1, 1, 2)
    b_ = ptsB[[m.trainIdx for m in eslesmeler]]
    tah = cv2.perspectiveTransform(a_, Hr).reshape(-1, 2)
    return np.hypot(*(tah - b_).T) < 5.0


oranlar = np.array([m.distance / n_.distance for m, n_ in knn])
dogru_nn = dogru_mu([m for m, _ in knn])
mutual = np.array([ters_en.get(m.trainIdx, -1) == m.queryIdx for m, _ in knn])
print(f"{'strateji':34s} {'eşleşme':>8s} {'doğru':>6s} {'oran':>6s}")
for ad, maske in [("en yakın komşu (NN)", np.ones(len(knn), bool)),
                  ("NN + karşılıklı", mutual),
                  ("NN + oran < 0.8", oranlar < 0.8),
                  ("NN + oran < 0.7", oranlar < 0.7),
                  ("NN + oran < 0.8 + karşılıklı", (oranlar < 0.8) & mutual)]:
    n_ = int(maske.sum()); d_ = int(dogru_nn[maske].sum())
    print(f"{ad:34s} {n_:8d} {d_:6d} {d_ / max(n_, 1):6.3f}")
# FLANN: rastgele k-d ağaçları
flann = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=50))
t0 = time.perf_counter(); knn_f = flann.knnMatch(dA, dB, k=2); t_fl = (time.perf_counter() - t0) * 1e3
ayni = np.mean([m.trainIdx == mf.trainIdx for (m, _), (mf, _) in zip(knn, knn_f)])
oran_f = np.array([m.distance / n_.distance for m, n_ in knn_f])
print(f"FLANN (5 ağaç, 50 denetim): en yakın komşunun BF ile aynı olma oranı {ayni:.3f}; oran < 0.8 eşleşme {int((oran_f < 0.8).sum())}, "
      f"doğru {int(dogru_mu([m for (m, _), o_ in zip(knn_f, oran_f) if o_ < 0.8]).sum())}")
# büyük veritabanı: sahne + 10 başka örnek görüntünün gerçek SIFT tanımlayıcıları (çeldirici)
db = [dB]
for ad in ["graf1.png", "graf3.png", "building.jpg", "fruits.jpg", "baboon.jpg", "messi5.jpg",
           "lena.jpg", "aloeL.jpg", "left01.jpg", "sudoku.png"]:
    db.append(sift.detectAndCompute(oku_gri(ad), None)[1])
taban_db = np.vstack(db).astype(np.float32)


def olc(f, tekrar=7):
    """Bir ısınma, sonra tekrar; medyan ms."""
    f()
    t = []
    for _ in range(tekrar):
        t0 = time.perf_counter(); f(); t.append((time.perf_counter() - t0) * 1e3)
    return float(np.median(t))


knn_db = bf.knnMatch(dA, taban_db, k=2)
nn_bf = np.array([m.trainIdx for m, _ in knn_db])
kolay = np.array([m.distance < 0.8 * n_.distance for m, n_ in knn_db])
t_bf_db = olc(lambda: bf.knnMatch(dA, taban_db, k=2))
print(f"veritabanı {len(taban_db)} tanımlayıcı; {len(dA)} sorgu; BF {t_bf_db:.1f} ms; "
      f"oran < 0.8 geçen sorgu {int(kolay.sum())}")
for ch in [16, 50, 200, 800]:
    f_ = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=ch)); f_.add([taban_db]); f_.train()
    t_ = olc(lambda: f_.knnMatch(dA, k=2), 5)
    nn_ = np.array([m.trainIdx for m, _ in f_.knnMatch(dA, k=2)])
    print(f"  FLANN checks={ch:4d}: {t_:6.1f} ms; tam NN bulma oranı: hepsi {np.mean(nn_bf == nn_):.3f}, "
          f"oran testini geçenler {np.mean((nn_bf == nn_)[kolay]):.3f}")
# Şekil: oran testinden sonra eşleşmeler
sec = [m for (m, _), o_ in zip(knn, oranlar) if o_ < 0.8]
dg = dogru_mu(sec)
cizim = cv2.drawMatches(box, kpA, sahne, kpB, [m for m, d_ in zip(sec, dg) if d_], None,
                        matchColor=(0, 170, 0), flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
cizim = cv2.drawMatches(box, kpA, sahne, kpB, [m for m, d_ in zip(sec, dg) if not d_], cizim,
                        matchColor=(0, 0, 230), flags=cv2.DrawMatchesFlags_DRAW_OVER_OUTIMG | cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
fig, ax = plt.subplots(1, 1, figsize=(10, 4.6))
ax.imshow(cizim[:, :, ::-1]); ax.axis("off")
ax.set_title(f"Oran < 0,8: {len(sec)} eşleşme; yeşil doğru {int(dg.sum())}, kırmızı yanlış {int((~dg).sum())}")
fig.tight_layout(); fig.savefig(CIKTI / "0009_eslesme.png", dpi=100); plt.close(fig)

# ================================================================ 10. Bilinen dönüşüm
baslik("10. Bilinen dönüşüm: graf1 -> döndür 30 derece, ölçek 0.6 (+ gürültü)")
h_, w_ = graf1.shape
M = cv2.getRotationMatrix2D((w_ / 2, h_ / 2), 30, 0.6)
hedef = cv2.warpAffine(graf1, M, (w_, h_), flags=cv2.INTER_LINEAR, borderValue=0)
hedef = np.clip(hedef + rng.normal(0, 3, hedef.shape), 0, 255).astype(np.uint8)
k1, d1 = sift.detectAndCompute(graf1, None)
k2, d2 = sift.detectAndCompute(hedef, None)
p1 = np.float32([k_.pt for k_ in k1]); p2 = np.float32([k_.pt for k_ in k2])
gercek = p1 @ M[:, :2].T + M[:, 2]
knn2 = bf.knnMatch(d1, d2, k=2)
oran2 = np.array([m.distance / n_.distance for m, n_ in knn2])
dogru2 = np.array([np.hypot(*(p2[m.trainIdx] - gercek[m.queryIdx])) < 3.0 for m, _ in knn2])
print(f"graf1 {len(k1)} nokta, hedef {len(k2)} nokta; "
      f"NN doğru {int(dogru2.sum())}, yanlış {int((~dogru2).sum())}")
for t_ in [0.6, 0.7, 0.8, 0.9]:
    kabul = oran2 < t_
    print(f"oran < {t_}: doğrunun %{100 * np.mean(kabul[dogru2]):.1f}'i kalır, yanlışın %{100 * np.mean(~kabul[~dogru2]):.1f}'i elenir; "
          f"kalanlarda doğruluk {np.mean(dogru2[kabul]):.3f}")


def rootsift(d):
    d = d / np.maximum(d.sum(1, keepdims=True), 1e-12)          # L1 normalleştir
    return np.sqrt(d).astype(np.float32)                        # karekök: L2 normu 1


r1, r2 = rootsift(d1), rootsift(d2)
print(f"RootSIFT L2 normları: en küçük {np.linalg.norm(r1, axis=1).min():.6f}, en büyük {np.linalg.norm(r1, axis=1).max():.6f}")
a_, b_ = r1[0], r2[0]
print(f"denetim: ||r1-r2||^2 = {np.sum((a_ - b_) ** 2):.6f}, 2 - 2 sum sqrt(p q) = {2 - 2 * np.sum(a_ * b_):.6f}")
knn_r = bf.knnMatch(r1, r2, k=2)
oran_r = np.array([m.distance / n_.distance for m, n_ in knn_r])
dogru_r = np.array([np.hypot(*(p2[m.trainIdx] - gercek[m.queryIdx])) < 3.0 for m, _ in knn_r])
for t_ in [0.7, 0.8]:
    print(f"oran < {t_}: SIFT {int((dogru2 & (oran2 < t_)).sum())} doğru / {int((oran2 < t_).sum())}; "
          f"RootSIFT {int((dogru_r & (oran_r < t_)).sum())} doğru / {int((oran_r < t_).sum())}")
print(f"yalnız NN: SIFT {int(dogru2.sum())} doğru, RootSIFT {int(dogru_r.sum())} doğru")
# box çiftinde de RootSIFT
rA, rB = rootsift(dA), rootsift(dB)
knn_rb = bf.knnMatch(rA, rB, k=2)
sec_r = [m for m, n_ in knn_rb if m.distance < 0.8 * n_.distance]
print(f"box çifti, oran < 0.8: SIFT {int(dogru_mu(sec).sum())} doğru / {len(sec)}; RootSIFT {int(dogru_mu(sec_r).sum())} doğru / {len(sec_r)}")

fig, ax = plt.subplots(1, 1, figsize=(6.5, 3.6))
kutular = np.linspace(0, 1, 41)
ax.hist(oran2[dogru2], bins=kutular, density=True, alpha=0.6, label=f"doğru eşleşme ({int(dogru2.sum())})")
ax.hist(oran2[~dogru2], bins=kutular, density=True, alpha=0.6, label=f"yanlış eşleşme ({int((~dogru2).sum())})")
ax.axvline(0.8, color="k", ls="--", lw=1); ax.text(0.81, ax.get_ylim()[1] * 0.85, "0,8", fontsize=9)
ax.set_xlabel("d1 / d2 (en yakın / ikinci en yakın)"); ax.set_ylabel("olasılık yoğunluğu")
ax.set_title("Oran testi: graf1, 30° dönme, 0,6 ölçek, gürültü σ=3"); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(CIKTI / "0009_oran_testi.png", dpi=110); plt.close(fig)

# ================================================================ 11. Tuzaklar
baslik("11. Tuzaklar")
try:
    sift.detect(graf1.astype(np.float32) / 255, None)
    print("float32 girdi kabul edildi")
except cv2.error as e:
    print("float32 girdi:", str(e).strip().splitlines()[-1].split("error: ")[-1][:120])
try:
    cv2.BFMatcher(cv2.NORM_L2, crossCheck=True).knnMatch(d1, d2, k=2)
    print("crossCheck + knnMatch(k=2) çalıştı")
except cv2.error as e:
    print("crossCheck + knnMatch(k=2):", str(e).strip().splitlines()[-1].split("error: ")[-1][:120])
print(f"crossCheck=True ile match: {len(cv2.BFMatcher(cv2.NORM_L2, crossCheck=True).match(d1, d2))} eşleşme "
      f"(karşılıklı denetimin hazır biçimi)")
knn_kare = cv2.BFMatcher(cv2.NORM_L2SQR).knnMatch(d1, d2, k=2)
oran_kare = np.array([m.distance / n_.distance for m, n_ in knn_kare])
print(f"NORM_L2SQR: ilk uzaklık {knn_kare[0][0].distance:.1f} = L2^2 ({knn2[0][0].distance ** 2:.1f}); "
      f"oran < 0.8 ile {int((oran_kare < 0.8).sum())}, oran < 0.64 ile {int((oran_kare < 0.64).sum())} "
      f"(L2 ile oran < 0.8: {int((oran2 < 0.8).sum())})")
iki_ayni = np.array([np.hypot(*(p2[m.trainIdx] - p2[n_.trainIdx])) < 0.5 for m, n_ in knn2])
print(f"ikinci komşu birinciyle aynı konumda (çok yönlü nokta): {int(iki_ayni.sum())} sorgu; "
      f"bunlardan doğru olup oranla elenen {int((iki_ayni & dogru2 & (oran2 >= 0.8)).sum())}")

print(f"\nPNG: 0009_olcek_secimi.png, 0009_dog_piramidi.png, 0009_eslesme.png, 0009_oran_testi.png")
print(f"toplam süre {time.perf_counter() - T_BASLA:.1f} s")
