"""Ders 0003 — Sensör ve ISP hattı.

Bölümler:
  1. Elle örnek: 4x4 RGGB ham karede kara seviye, iki doğrusal demozaik, gri dünya, CCM, sRGB
  2. OpenCV Bayer adları: sentetik desenle hangi sabit doğru?
  3. Sentetik RAW hattı (fruits.jpg'den): NumPy hattı ve cv2.cvtColor ile karşılaştırma
  4. sRGB eğrisi: süreklilik, gidiş-dönüş, doğrusal ve gama kodlu ortalama
  5. Gürültü: Poisson varyansı, kuantalama, foton aktarım eğrisi, kazanç-SNR, kare ortalaması
  6. Kayan deklanşör: hareketli çubukta eğim
  7. WDR/HDR: iki pozlamanın birleştirilmesi
  8. Gece IR modu: tek kanallı görüntünün renk eşiğine ve normalizasyona etkisi
  9. ISP ayarları: keskinleştirme ve gürültü azaltmanın model girdisine etkisi
Bu derste kamera karesi yerine OpenCV örnek görüntüsü (fruits.jpg) ve sentetik veri kullanılır.
Yalnız CPU, birkaç saniye. Tohum sabit.
"""
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")                      # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np

KOK = Path(__file__).resolve().parent
CIKTI = KOK / "cikti"
CIKTI.mkdir(exist_ok=True)
VERI = KOK.parent / "veri" / "opencv"
rng = np.random.default_rng(0)             # tohum sabit
np.set_printoptions(precision=4, suppress=True)


# ---------------------------------------------------------------- temel işlevler
def srgb_kodla(c):
    """Doğrusal [0,1] -> sRGB kodlu [0,1] (parçalı eğri)."""
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(c, 1 / 2.4) - 0.055)


def srgb_coz(v):
    """sRGB kodlu [0,1] -> doğrusal [0,1] (srgb_kodla'nın tersi)."""
    v = np.clip(v, 0.0, 1.0)
    return np.where(v <= 0.04045, v / 12.92, np.power((v + 0.055) / 1.055, 2.4))


def bayer_maskeleri(h, w):
    """RGGB deseni için üç mantıksal maske (R, G, B). (0,0) pikseli R."""
    y, x = np.mgrid[0:h, 0:w]
    R = (y % 2 == 0) & (x % 2 == 0)
    B = (y % 2 == 1) & (x % 2 == 1)
    G = ~(R | B)
    return R, G, B


def mozaikle(rgb):
    """(H,W,3) doğrusal RGB -> (H,W) RGGB ham düzlem: her piksel tek kanal tutar."""
    R, G, B = bayer_maskeleri(*rgb.shape[:2])
    return rgb[..., 0] * R + rgb[..., 1] * G + rgb[..., 2] * B


def korelasyon3(img, k):
    """3x3 çekirdekle korelasyon; kenar yansıtma (BORDER_REFLECT_101 ile aynı)."""
    p = np.pad(img, 1, mode="reflect")
    h, w = img.shape
    out = np.zeros_like(img, dtype=np.float64)
    for dy in range(3):
        for dx in range(3):
            out += k[dy, dx] * p[dy:dy + h, dx:dx + w]
    return out


K_G = np.array([[0, 1, 0], [1, 4, 1], [0, 1, 0]]) / 4.0     # yeşil çekirdeği
K_RB = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]]) / 4.0    # kırmızı/mavi çekirdeği


def demozaik_iki_dogrusal(raw):
    """RGGB ham düzlem -> (H,W,3) RGB, iki doğrusal ara değerleme.
    Her kanal: bilinen pikseller kalır, eksikler komşu ortalaması (çekirdek K_G ya da K_RB)."""
    R, G, B = bayer_maskeleri(*raw.shape)
    r = korelasyon3(raw * R, K_RB)
    g = korelasyon3(raw * G, K_G)
    b = korelasyon3(raw * B, K_RB)
    return np.stack([r, g, b], axis=-1)


def gri_dunya(rgb, maske=None):
    """Gri dünya kazançları: g_c = ort(G) / ort(c). G kazancı 1."""
    v = rgb.reshape(-1, 3) if maske is None else rgb[maske]
    m = v.mean(axis=0)
    return m[1] / m


def psnr(a, b, tepe=1.0):
    return 10 * np.log10(tepe ** 2 / np.mean((a - b) ** 2))


CCM = np.array([[1.60, -0.40, -0.20],
                [-0.30, 1.50, -0.20],
                [0.00, -0.50, 1.50]])           # satır toplamları 1: beyaz korunur


# ================================================================ 1. Elle örnek
print("=== 1. Elle örnek: 4x4 RGGB, 10 bit, kara seviye 64 ===")
BL1, WL1 = 64, 1023
raw4 = np.array([[264, 464, 280, 480],
                 [444, 164, 460, 172],
                 [272, 476, 288, 488],
                 [452, 168, 468, 176]], dtype=np.float64)
d4 = raw4 - BL1
print("kara seviye çıkarılmış:\n", d4)
rgb4 = demozaik_iki_dogrusal(d4)
print("orta 2x2 blok (satır 1-2, sütun 1-2), R G B:")
for (i, j) in [(1, 1), (1, 2), (2, 1), (2, 2)]:
    print(f"  ({i},{j}):", rgb4[i, j])
blok = rgb4[1:3, 1:3]
kaz = gri_dunya(blok)
print("blok ortalaması R G B:", blok.reshape(-1, 3).mean(0), " gri dünya kazançları:", kaz)
wb4 = blok * kaz
p11 = wb4[0, 0] / (WL1 - BL1)
print("(1,1) beyaz dengesi sonrası:", wb4[0, 0], " normalleştirilmiş:", p11)
c11 = CCM @ p11
print("(1,1) CCM sonrası:", c11)
s11 = srgb_kodla(c11)
print("(1,1) sRGB [0,1]:", s11, " 8 bit:", np.round(s11 * 255).astype(int))
u16 = d4.astype(np.uint16)
cv4 = cv2.cvtColor(u16, cv2.COLOR_BayerRGGB2BGR)[..., ::-1]   # BGR -> RGB
print("cv2 orta 2x2 (RGB):", cv4[1:3, 1:3].reshape(-1, 3).tolist())
print("orta 2x2 en büyük fark (cv2 - NumPy):", np.abs(cv4[1:3, 1:3] - rgb4[1:3, 1:3]).max())

# ================================================================ 2. Bayer adları
print("\n=== 2. OpenCV Bayer sabitleri, RGGB deseni (R=200, G=100, B=50) ===")
m = np.zeros((8, 8), np.uint8)
m[0::2, 0::2], m[0::2, 1::2], m[1::2, 0::2], m[1::2, 1::2] = 200, 100, 100, 50
for ad in ["COLOR_BayerRGGB2BGR", "COLOR_BayerBG2BGR", "COLOR_BayerRG2BGR",
           "COLOR_BayerGB2BGR", "COLOR_BayerGR2BGR"]:
    kod = getattr(cv2, ad)
    print(f"{ad:22s} = {kod}  -> (4,4) BGR: {cv2.cvtColor(m, kod)[4, 4]}")
print("doğru sonuç BGR = [50 100 200]")

# ================================================================ 3. Sentetik RAW hattı
print("\n=== 3. Sentetik RAW: fruits.jpg -> doğrusal sahne -> sensör -> ISP ===")
yol = VERI / "fruits.jpg"
if not yol.exists():
    raise SystemExit(f"{yol} yok. İndir: https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/fruits.jpg")
ref_srgb = cv2.imread(str(yol))[..., ::-1].astype(np.float64) / 255.0   # RGB, [0,1]
ref_lin = srgb_coz(ref_srgb)                                            # sahne: doğrusal RGB
H, W = ref_lin.shape[:2]
M_cam = np.linalg.inv(CCM)                # kamera duyarlılığı: sRGB doğrusal -> kamera RGB
L_isik = np.array([1.30, 1.00, 0.55])     # sıcak ışık (akkor lamba benzeri), G = 1
cam = (ref_lin @ M_cam.T) * L_isik        # kamera uzayında doğrusal değer
print("M_cam satır toplamları:", M_cam.sum(1))
FW, Q = 10000.0, 6000.0                   # tam kuyu (e-), değer 1'deki elektron
BL, WL = 256, 4095                        # 12 bit, kara seviye
g = (WL - BL) / FW                        # DN / e-
SIG_R = 3.0                               # okuma gürültüsü (e-)
ideal_mozaik = mozaikle(cam)
elektron = np.minimum(rng.poisson(np.clip(ideal_mozaik, 0, None) * Q), FW)
DN = np.clip(np.round(g * (elektron + rng.normal(0, SIG_R, elektron.shape))) + BL, 0, WL)
print(f"kazanç g = {g:.4f} DN/e-, ham DN aralığı [{DN.min():.0f}, {DN.max():.0f}]")

ham = (DN - BL) / (g * Q)                 # kara seviye çıkar, pozlamayı normalleştir (işaretli)
rgb_cam = demozaik_iki_dogrusal(ham)
kaz_gd = gri_dunya(rgb_cam)
kaz_dogru = 1.0 / L_isik
print("gri dünya kazançları:", kaz_gd, " gerçek kazançlar (1/L):", kaz_dogru)
sahne_ort = (ref_lin @ M_cam.T).reshape(-1, 3).mean(0)
print("sahnenin kamera uzayındaki ortalaması (ışıksız):", sahne_ort,
      " -> gri dünyanın yanılma çarpanı ort(G)/ort(c):", sahne_ort[1] / sahne_ort)
def hatti_bitir(rgb, kaz):
    lin = np.clip((rgb * kaz) @ CCM.T, 0, 1)
    return srgb_kodla(lin)
cikis_gd = hatti_bitir(rgb_cam, kaz_gd)
cikis_dogru = hatti_bitir(rgb_cam, kaz_dogru)
ic = (slice(2, -2), slice(2, -2))
print(f"PSNR (sRGB, iç bölge): gri dünya {psnr(cikis_gd[ic], ref_srgb[ic]):.2f} dB, "
      f"gerçek kazanç {psnr(cikis_dogru[ic], ref_srgb[ic]):.2f} dB")
# gürültüsüz mozaikte yalnız demozaik hatası
dem_ideal = demozaik_iki_dogrusal(ideal_mozaik)
print(f"yalnız demozaik hatası (gürültüsüz, doğrusal kamera uzayı) PSNR: "
      f"{psnr(dem_ideal[ic], cam[ic], tepe=cam.max()):.2f} dB")
# kara seviye unutulursa
ham_yanlis = DN / (g * Q)
rgb_yanlis = demozaik_iki_dogrusal(ham_yanlis)
print("kara seviye çıkarılmadan gri dünya kazançları:", gri_dunya(rgb_yanlis))
print(f"kara seviye unutulunca PSNR: {psnr(hatti_bitir(rgb_yanlis, gri_dunya(rgb_yanlis))[ic], ref_srgb[ic]):.2f} dB")
# cv2 ile karşılaştırma: aynı uint16 mozaik
u16 = np.clip(DN - BL, 0, None).astype(np.uint16)
ocv = cv2.cvtColor(u16, cv2.COLOR_BayerRGGB2BGR)[..., ::-1].astype(np.float64)
biz = np.rint(demozaik_iki_dogrusal(u16.astype(np.float64)))
fark = np.abs(ocv - biz)
print(f"cv2.cvtColor ile fark (DN, 12 bit): iç bölge en büyük {fark[ic].max():.0f}, "
      f"ortalama {fark[ic].mean():.4f}; tam kare en büyük {fark.max():.0f}")
print("iç bölgede farklı piksel oranı:", f"{(fark[ic] > 0).mean():.4%}")
esik = 1
print(f"DOĞRULAMA iç bölge en büyük fark <= {esik} DN:", fark[ic].max() <= esik)
# demozaik yöntemleri: gürültüsüz 8 bit mozaikte doğruluk
gercek8 = np.clip(np.rint(cam / cam.max() * 255), 0, 255)
moz8 = mozaikle(gercek8).astype(np.uint8)
print("demozaik yöntemi, PSNR (8 bit, iç bölge, gürültüsüz):")
yontemler = {"NumPy iki doğrusal": np.rint(demozaik_iki_dogrusal(moz8.astype(np.float64))),
             "cv2 varsayılan": cv2.cvtColor(moz8, cv2.COLOR_BayerRGGB2BGR)[..., ::-1],
             "cv2 _EA (kenar duyarlı)": cv2.cvtColor(moz8, cv2.COLOR_BayerRGGB2BGR_EA)[..., ::-1],
             "cv2 _VNG": cv2.cvtColor(moz8, cv2.COLOR_BayerRGGB2BGR_VNG)[..., ::-1]}
for ad, im in yontemler.items():
    print(f"  {ad:24s} {psnr(im[ic].astype(np.float64), gercek8[ic], tepe=255):.2f} dB")
# CCM: renk kartından en küçük kareler kestirimi ve gürültü büyütmesi
s_kart = rng.uniform(0.05, 0.9, (24, 3))                       # 24 yamalı kart, doğrusal sRGB
c_kart = s_kart @ M_cam.T + rng.normal(0, 0.002, (24, 3))      # kamera ölçümü (beyaz dengeli)
C_t, *_ = np.linalg.lstsq(c_kart, s_kart, rcond=None)          # c C^T = s  ->  C^T
C_kest = C_t.T
print("kestirilen CCM:\n", C_kest, "\nen büyük fark (gerçek CCM ile):", f"{np.abs(C_kest - CCM).max():.4f}",
      " satır toplamları:", C_kest.sum(1))
n = rng.normal(0, 1.0, (200000, 3))
print("CCM sonrası gürültü std (girdi 1):", (n @ CCM.T).std(0), " kuram:", np.sqrt((CCM ** 2).sum(1)))

fig, ax = plt.subplots(1, 6, figsize=(18, 3.4))
y0, x0 = 150, 150                          # yakın plan penceresi
pen = (slice(y0, y0 + 120), slice(x0, x0 + 120))
moz_gor = np.zeros((H, W, 3))
for c, mk in enumerate(bayer_maskeleri(H, W)):
    moz_gor[..., c] = np.clip(ham, 0, 1) * mk
basliklar = ["1. Ham mozaik (doğrusal)", "2. Demozaik (beyaz dengesi yok)",
             "3a. Gri dünya + CCM + sRGB", "3b. Gerçek kazanç + CCM + sRGB",
             "4. cv2.cvtColor + 3b adımları", "Gerçek (fruits.jpg)"]
goruntuler = [srgb_kodla(moz_gor), srgb_kodla(np.clip(rgb_cam, 0, 1)), cikis_gd, cikis_dogru,
              hatti_bitir(ocv / (g * Q), kaz_dogru), ref_srgb]
for a, im, bs in zip(ax, goruntuler, basliklar):
    a.imshow(np.clip(im[pen], 0, 1), interpolation="nearest")
    a.set_title(bs, fontsize=9)
    a.axis("off")
fig.tight_layout()
fig.savefig(CIKTI / "0003_isp_adimlari.png", dpi=110)
plt.close(fig)

# ================================================================ 4. sRGB eğrisi
print("\n=== 4. sRGB eğrisi ===")
t = 0.0031308
print(f"eşikte iki parça: 12.92*t = {12.92 * t:.6f}, 1.055*t^(1/2.4)-0.055 = {1.055 * t ** (1 / 2.4) - 0.055:.6f}")
print(f"eşikte türevler: 12.92 ve {1.055 / 2.4 * t ** (1 / 2.4 - 1):.4f}")
x = np.linspace(0, 1, 100001)
print("gidiş-dönüş en büyük hata:", f"{np.abs(srgb_coz(srgb_kodla(x)) - x).max():.2e}")
print("0.5 doğrusal -> sRGB:", f"{float(srgb_kodla(0.5)):.4f}", "; 0.5 sRGB -> doğrusal:", f"{float(srgb_coz(0.5)):.4f}")
a_, b_ = 0.0, 1.0                           # siyah ve beyaz piksel
ort_lin = srgb_kodla((srgb_coz(a_) + srgb_coz(b_)) / 2)
print(f"siyah+beyaz ortalaması: doğrusalda alınırsa sRGB {float(ort_lin):.4f} (8 bit {round(float(ort_lin) * 255)}),"
      f" kodlu değerde alınırsa 0.5000 (8 bit 128)")
kodlar = np.arange(256) / 255
print("doğrusal [0, 0.01] aralığına düşen 8 bit kod sayısı: doğrusal kodlama",
      int((kodlar <= 0.01).sum()), ", sRGB kodlama", int((srgb_coz(kodlar) <= 0.01).sum()))

# ================================================================ 5. Gürültü
print("\n=== 5. Gürültü ===")
h_pl, c_ik, lam_d = 6.62607015e-34, 2.99792458e8, 550e-9
E_foton = h_pl * c_ik / lam_d                               # bir fotonun enerjisi (J)
E_sen, A_pk, t_p, QE = 0.01, (2.9e-6) ** 2, 0.010, 0.6     # W/m^2, piksel alanı, pozlama, kuantum verimi
n_foton = E_sen * A_pk * t_p / E_foton
print(f"foton enerjisi {E_foton:.4e} J; foton sayısı {n_foton:.0f}; elektron {QE * n_foton:.0f};"
      f" atış SNR = sqrt(N_e) = {np.sqrt(QE * n_foton):.1f}")
print("Poisson: ortalama, varyans, varyans/ortalama")
for lam in [2, 20, 200, 2000]:
    s = rng.poisson(lam, 400000)
    print(f"  lambda={lam:5d}: {s.mean():9.3f} {s.var():9.3f} {s.var() / s.mean():.4f}")
sinyal = rng.uniform(0, 100, 1_000_000)
q_hata = np.round(sinyal) - sinyal
print(f"kuantalama hatası varyansı (adım 1): {q_hata.var():.5f}  kuram 1/12 = {1 / 12:.5f}")
# foton aktarım eğrisi: düz alanlar
ort, var = [], []
for e_ort in np.geomspace(20, 8000, 12):
    e = rng.poisson(e_ort, 200000)
    dn = np.round(g * (e + rng.normal(0, SIG_R, e.shape))) + BL
    ort.append(dn.mean() - BL)
    var.append(dn.var())
egim, kesen = np.polyfit(ort, var, 1)
print(f"foton aktarım eğimi: {egim:.4f}  (kuram g = {g:.4f})")
karanlik = np.round(g * rng.normal(0, SIG_R, 1_000_000)) + BL
print(f"karanlık kare varyansı: {karanlik.var():.4f} DN^2  (kuram g^2 s_r^2 + 1/12 = {g ** 2 * SIG_R ** 2 + 1 / 12:.4f})")
# kazanç - SNR ödünleşimi (düşük ışık)
S, s_on, s_son = 50.0, 2.0, 8.0            # sinyal e-, kazanç öncesi ve sonrası gürültü (e-, G=1)
print("düşük ışık, S = 50 e-: kazanç G, SNR kuram, SNR benzetim, doygunluk (e-), DR (dB)")
for G in [1, 2, 4, 8, 16]:
    snr_k = S / np.sqrt(S + s_on ** 2 + (s_son / G) ** 2)
    e = rng.poisson(S, 400000) + rng.normal(0, s_on, 400000)
    v = G * e + rng.normal(0, s_son, 400000)     # kazanç sonrası gürültü eklenir
    snr_b = v.mean() / v.std()
    doy = min(FW, FW / G)                          # ADC tavanı FW/G elektronda dolar
    dr = 20 * np.log10(doy / np.sqrt(s_on ** 2 + (s_son / G) ** 2))
    print(f"  G={G:2d}: {snr_k:6.3f} {snr_b:6.3f} {doy:8.0f} {dr:6.1f}")
# kare ortalaması
N = 8
kareler = rng.poisson(50, (N, 100000)) + rng.normal(0, s_on, (N, 100000))
print(f"tek kare std {kareler[0].std():.3f}, {N} kare ortalaması std {kareler.mean(0).std():.3f},"
      f" oran {kareler[0].std() / kareler.mean(0).std():.3f} (kuram sqrt(8) = {np.sqrt(8):.3f})")

fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
ax[0].loglog(ort, var, "o", label="benzetim")
oo = np.geomspace(0.5, 4000, 100)
ax[0].loglog(oo, g * oo + g ** 2 * SIG_R ** 2 + 1 / 12, "-", label="kuram: g·ort + g²σ²ᵣ + 1/12")
ax[0].set_xlabel("ortalama sinyal (DN, kara seviye çıkarılmış)")
ax[0].set_ylabel("varyans (DN²)")
ax[0].set_title("Foton aktarım eğrisi (12 bit, g = 0,384 DN/e⁻)", fontsize=10)
ax[0].legend(fontsize=8)
Gs = np.array([1, 2, 4, 8, 16, 32])
for Sx, stil in [(20, "o-"), (50, "s-"), (200, "^-")]:
    ax[1].plot(Gs, Sx / np.sqrt(Sx + s_on ** 2 + (s_son / Gs) ** 2), stil, label=f"S = {Sx} e⁻")
ax[1].set_xscale("log", base=2)
ax[1].set_xlabel("analog kazanç G")
ax[1].set_ylabel("SNR")
ax[1].set_title("Kazanç SNR'yi yalnız kazanç sonrası gürültüyü\nbastırarak artırır; tavan √S'nin altında", fontsize=10)
ax[1].legend(fontsize=8)
fig.tight_layout()
fig.savefig(CIKTI / "0003_gurultu.png", dpi=110)
plt.close(fig)

# ================================================================ 6. Kayan deklanşör
print("\n=== 6. Kayan deklanşör ===")
Hr, Wr = 240, 320
T_ok = 0.020                               # bütün satırları okuma süresi (s)
tau = T_ok / Hr                            # satır süresi
v = 1000.0                                 # çubuğun hızı (piksel/s)
x0_, gen = 100.0, 10.0
def cubuk_kare(kayan, pozlama=0.0005, alt=20):
    img = np.zeros((Hr, Wr))
    xs = np.arange(Wr) + 0.5
    for r in range(Hr):
        t0 = r * tau if kayan else 0.0
        for k in range(alt):               # pozlama süresi boyunca alt adım
            xc = x0_ + v * (t0 + pozlama * (k + 0.5) / alt)
            img[r] += ((xs >= xc) & (xs < xc + gen)) / alt
    return img
kures, kayan = cubuk_kare(False), cubuk_kare(True)
satir = np.arange(Hr)
def merkez(img):
    xs = np.arange(Wr) + 0.5
    return (img * xs).sum(1) / img.sum(1)
eg_k = np.polyfit(satir, merkez(kures), 1)[0]
eg_r = np.polyfit(satir, merkez(kayan), 1)[0]
print(f"satır süresi tau = {tau * 1e6:.2f} us; kuram eğim v*tau = {v * tau:.5f} piksel/satır,"
      f" açı {np.degrees(np.arctan(v * tau)):.3f} derece")
print(f"ölçülen eğim: küresel {eg_k:.5f}, kayan {eg_r:.5f} (açı {np.degrees(np.arctan(eg_r)):.3f} derece)")
print(f"üst-alt kayma: {eg_r * (Hr - 1):.2f} piksel (kuram {v * tau * (Hr - 1):.2f})")
fig, ax = plt.subplots(1, 2, figsize=(8, 3.2))
for a, im, bs in zip(ax, [kures, kayan], ["Küresel deklanşör", "Kayan deklanşör (20 ms okuma)"]):
    a.imshow(im, cmap="gray", vmin=0, vmax=1)
    a.set_title(bs, fontsize=10)
    a.set_xlabel("x (piksel)")
ax[0].set_ylabel("satır")
fig.tight_layout()
fig.savefig(CIKTI / "0003_kayan_deklansor.png", dpi=110)
plt.close(fig)

# ================================================================ 7. WDR / HDR
print("\n=== 7. WDR/HDR: iki pozlama ===")
E = np.geomspace(1, 1e4, 4000)              # sahne ışınımı (göreli), 4 onluk
k_e = 20.0                                  # uzun pozlamada E=1 -> 20 e-
oran = 32.0
t_uzun, t_kisa = 1.0, 1.0 / oran
def pozla(t):
    e = np.minimum(rng.poisson(E * k_e * t), FW)
    return np.clip(np.round(g * (e + rng.normal(0, SIG_R, E.shape))) + BL, 0, WL)
z_u, z_k = pozla(t_uzun), pozla(t_kisa)
E_u = (z_u - BL) / (g * k_e * t_uzun)       # her pozlamadan ışınım kestirimi
E_k = (z_k - BL) / (g * k_e * t_kisa)
def agirlik(z, t):
    """Ters varyans ağırlığı: var(E_j) = (e_j + s_r^2) / (k t_j)^2  ->  w_j = t_j^2 / (e_j + s_r^2).
    Doygun piksel (z >= 0.95 WL) ağırlık 0 alır."""
    e = np.maximum((z - BL) / g, 0.0)
    return np.where(z >= 0.95 * WL, 0.0, t ** 2 / (e + SIG_R ** 2))
w_u, w_k = agirlik(z_u, t_uzun), agirlik(z_k, t_kisa)
E_b = (w_u * E_u + w_k * E_k) / (w_u + w_k)
print("ışınım aralığı, göreli RMS hata: yalnız uzun, yalnız kısa, birleşik")
for lo, hi in [(1, 10), (10, 100), (100, 1000), (1000, 10000)]:
    s = (E >= lo) & (E < hi)
    f = lambda Eh: np.sqrt(np.mean(((Eh[s] - E[s]) / E[s]) ** 2))
    print(f"  [{lo:5d}, {hi:5d}): {f(E_u):8.4f} {f(E_k):8.4f} {f(E_b):8.4f}")
print(f"uzun pozlama doygunluk ışınımı ~ {FW / (k_e * t_uzun):.0f}, kısa ~ {FW / (k_e * t_kisa):.0f}")
print(f"dinamik aralık kazancı log2({oran:.0f}) = {np.log2(oran):.1f} durak")
fig, ax = plt.subplots(figsize=(6.5, 3.6))
for Eh, ad in [(E_u, "yalnız uzun"), (E_k, "yalnız kısa (1/32)"), (E_b, "birleşik")]:
    ax.loglog(E, np.abs(Eh - E) / E + 1e-5, ".", ms=2, label=ad)
ax.set_xlabel("sahne ışınımı (göreli)")
ax.set_ylabel("|göreli hata|")
ax.set_title("İki pozlamalı WDR: karanlıkta uzun, parlakta kısa pozlama", fontsize=10)
ax.legend(fontsize=8, markerscale=4)
fig.tight_layout()
fig.savefig(CIKTI / "0003_hdr.png", dpi=110)
plt.close(fig)

# ================================================================ 8. Gece IR modu
print("\n=== 8. Gece IR modu (yaklaşım: parlaklık kanalı üç kanala kopyalanır) ===")
bgr8 = cv2.imread(str(yol))
gri = cv2.cvtColor(bgr8, cv2.COLOR_BGR2GRAY)
ir3 = cv2.merge([gri, gri, gri])
def kirmizi_say(bgr):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    m1 = cv2.inRange(hsv, (0, 80, 50), (10, 255, 255))
    m2 = cv2.inRange(hsv, (170, 80, 50), (179, 255, 255))
    return int(((m1 > 0) | (m2 > 0)).sum())
print("HSV kırmızı eşiği piksel sayısı: renkli", kirmizi_say(bgr8), ", IR (tek kanal)", kirmizi_say(ir3))
ort_in = np.array([0.485, 0.456, 0.406]); std_in = np.array([0.229, 0.224, 0.225])   # ImageNet
for ad, im in [("renkli", bgr8), ("IR", ir3)]:
    x = (im[..., ::-1] / 255.0 - ort_in) / std_in
    kn = x.reshape(-1, 3)
    print(f"  {ad:6s} normalleştirilmiş kanal ortalamaları R,G,B: {kn.mean(0)}; "
          f"R-G farkının std'si: {(kn[:, 0] - kn[:, 1]).std():.4f}")

# ================================================================ 9. ISP ayarları
print("\n=== 9. ISP ayarları: keskinleştirme ve gürültü azaltma ===")
a = 1.0
duz = 128 + rng.normal(0, 4.0, (512, 512))  # düz alan, sigma = 4
kes = (1 + a) * duz - a * cv2.blur(duz, (3, 3), borderType=cv2.BORDER_REFLECT_101)
nr = cv2.blur(duz, (3, 3), borderType=cv2.BORDER_REFLECT_101)
ic2 = (slice(4, -4), slice(4, -4))
kuram = (1 + a) ** 2 - 2 * a * (1 + a) / 9 + a ** 2 / 9
print(f"keskinleştirme (a=1, 3x3 kutu): varyans çarpanı ölçülen {kes[ic2].var() / duz.var():.4f}, kuram {kuram:.4f}")
print(f"3x3 kutu gürültü azaltma: varyans çarpanı ölçülen {nr[ic2].var() / duz.var():.4f}, kuram {1 / 9:.4f}")
temiz = cv2.cvtColor(bgr8, cv2.COLOR_BGR2GRAY).astype(np.float64)
gurultulu = temiz + rng.normal(0, 6.0, temiz.shape)
def kesk(x):
    return (1 + a) * x - a * cv2.blur(x, (3, 3), borderType=cv2.BORDER_REFLECT_101)
varyantlar = {
    "gürültülü (ISP kapalı)": gurultulu,
    "gürültü azaltma (Gauss 5x5)": cv2.GaussianBlur(gurultulu, (5, 5), 1.2),
    "keskinleştirme (a=1)": kesk(gurultulu),
    "GA + keskinleştirme": kesk(cv2.GaussianBlur(gurultulu, (5, 5), 1.2)),
}
fast = cv2.FastFeatureDetector_create(threshold=20)
print("varyant: temize göre RMS fark, Laplace varyansı, FAST nokta sayısı")
t8 = np.clip(temiz, 0, 255).astype(np.uint8)
print(f"  {'temiz':28s} {0:7.2f} {cv2.Laplacian(temiz, cv2.CV_64F).var():9.1f} {len(fast.detect(t8)):6d}")
for ad, im in varyantlar.items():
    u8 = np.clip(np.round(im), 0, 255).astype(np.uint8)
    rms = np.sqrt(np.mean((im - temiz) ** 2))
    print(f"  {ad:28s} {rms:7.2f} {cv2.Laplacian(im, cv2.CV_64F).var():9.1f} {len(fast.detect(u8)):6d}")

print("\nPNG:", ", ".join(p.name for p in sorted(CIKTI.glob("0003_*.png"))))
