"""Ders 0006 — Nicemleme: ölçek ve sıfır noktası.

Bölümler:
  1. Elle örnek: 4 elemanlı vektör, asimetrik ve simetrik INT8, gidiş-dönüş
  2. Gerçel sıfırın tam temsili: tamsayı z ile kesirli z, ReLU ve dolgu
  3. Yuvarlama ve kırpma hatasının ayrıştırılması (Gauss veri, simetrik INT8)
  4. Nicemleme hatasının varyansı s^2/12: varsayım tutunca ve tutmayınca
  5. [-127, 127] ile [-128, 127]: hata ve int16 ara toplamda taşma
  6. Tensör başına ve kanal başına ağırlık nicemleme (ResNet-50 ağırlıkları)
  7. Tamamen tamsayı matris çarpımı (Jacob ve diğ. (4), (7), (11)) ve float ile karşılaştırma
  8. M çarpanının sabit noktalı gösterimi ve yuvarlamalı kaydırma
  9. GPU: INT8 tensör çekirdeği (torch._int_mm) ve bellek trafiği ölçümü

Çalıştırma: 1-8. bölüm yalnız CPU kullanır; 9. bölüm GPU kullanır (GPU kuralı):
  python asama-8/kod/0006_nicemleme.py --kisim cpu
  python araclar/gpu_calistir.py asama-8/.venv-gpu/Scripts/python.exe asama-8/kod/0006_nicemleme.py --kisim gpu
"""
import argparse
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

KOK = Path(__file__).resolve().parent
CIKTI = KOK / "cikti"
RN50 = KOK.parents[1] / "asama-5" / "agirlik" / "torch" / "hub" / "checkpoints" / "resnet50-0676ba61.pth"
INT32_MIN, INT32_MAX = -(2 ** 31), 2 ** 31 - 1


# ------------------------------------------------------------------ temel işlemler
def asimetrik_parametre(rmin, rmax, qmin=-128, qmax=127):
    """Ölçek s ve tamsayı sıfır noktası z. Aralık önce sıfırı kapsayacak biçimde genişler."""
    rmin, rmax = min(float(rmin), 0.0), max(float(rmax), 0.0)
    s = (rmax - rmin) / (qmax - qmin)
    z = int(np.clip(np.round(qmin - rmin / s), qmin, qmax))
    return s, z


def simetrik_parametre(amax, qmax=127):
    """Simetrik: z = 0, s = max|r| / qmax."""
    return float(amax) / qmax, 0


def nicemle(r, s, z, qmin, qmax):
    """q = clip(round(r/s) + z, qmin, qmax). s ve z yayınlanabilir (kanal başına)."""
    q = np.round(np.asarray(r, dtype=np.float64) / s) + z
    return np.clip(q, qmin, qmax).astype(np.int64)


def geri_nicemle(q, s, z):
    """r_hat = s (q - z)."""
    return s * (np.asarray(q, dtype=np.float64) - z)


def sqnr_db(x, x_hat):
    return 10.0 * math.log10(np.sum(x ** 2) / np.sum((x - x_hat) ** 2))


def kanal_basina_simetrik(W, qmax=127):
    """Çıkış kanalı (eksen 0) başına simetrik ölçek. Sıfır kanalı s=1 alır (0/0'dan kaçın)."""
    W2 = W.reshape(W.shape[0], -1)
    amax = np.abs(W2).max(axis=1)
    s = np.where(amax > 0, amax / qmax, 1.0)
    q = nicemle(W2, s[:, None], 0, -qmax, qmax)
    return geri_nicemle(q, s[:, None], 0).reshape(W.shape), s


def tensor_basina_simetrik(W, qmax=127):
    s, _ = simetrik_parametre(np.abs(W).max(), qmax)
    return geri_nicemle(nicemle(W, s, 0, -qmax, qmax), s, 0), s


# ------------------------------------------------------- gemmlowp tarzı sabit nokta
def carpani_ayir(M):
    """M = 2^-n * M0, M0 in [0.5, 1); M0 int32 olarak round(2^31 M0)."""
    assert 0.0 < M < 1.0
    m, e = math.frexp(M)              # M = m * 2^e, m in [0.5, 1)
    n = -e
    M0_int = int(round(m * 2 ** 31))
    if M0_int == 2 ** 31:             # m 1'e çok yakınsa yuvarlama taşar
        M0_int //= 2
        n -= 1
    return M0_int, n


def doyuran_yuvarlayan_ikili_yuksek_carpim(a, b):
    """SaturatingRoundingDoublingHighMul: round(a*b / 2^31), sıfırdan uzağa yuvarlar."""
    a = np.asarray(a, dtype=np.int64)
    ab = a * np.int64(b)
    nudge = np.where(ab >= 0, 1 << 30, 1 - (1 << 30))
    t = ab + nudge
    sonuc = np.where(t >= 0, t // (1 << 31), -((-t) // (1 << 31)))   # sıfıra doğru kesme (C bölmesi)
    tasma = (a == INT32_MIN) & (b == INT32_MIN)
    return np.where(tasma, INT32_MAX, sonuc).astype(np.int64)


def yuvarlayan_kaydirma(x, us):
    """RoundingDivideByPOT: round(x / 2^us), eşitlikte sıfırdan uzağa."""
    x = np.asarray(x, dtype=np.int64)
    maske = (1 << us) - 1
    kalan = x & maske
    esik = (maske >> 1) + (x < 0)
    return (x >> us) + (kalan > esik)


def yeniden_nicemle(acc, M0_int, n, z3, qmin, qmax):
    y = yuvarlayan_kaydirma(doyuran_yuvarlayan_ikili_yuksek_carpim(acc, M0_int), n)
    return np.clip(y + z3, qmin, qmax)


# ======================================================================= 1
def bolum1():
    print("=== 1. Elle örnek: 4 elemanlı vektör ===")
    x = np.array([-1.2, 0.0, 0.7, 2.5])
    s, z = asimetrik_parametre(x.min(), x.max(), -128, 127)
    print(f"asimetrik INT8: s = 3.7/255 = {s:.8f}")
    print(f"  qmin - rmin/s = -128 + {-x.min() / s:.4f} = {-128 - x.min() / s:.4f} -> z = {z}")
    print(f"  x/s           = {np.array2string(x / s, precision=4)}")
    print(f"  round(x/s)    = {np.round(x / s).astype(int)}")
    q = nicemle(x, s, z, -128, 127)
    xh = geri_nicemle(q, s, z)
    print(f"  q             = {q}")
    print(f"  x_hat         = {np.array2string(xh, precision=5)}")
    print(f"  hata x_hat-x  = {np.array2string(xh - x, precision=5)}   |hata| <= s/2 = {s / 2:.5f}: {np.all(np.abs(xh - x) <= s / 2 + 1e-12)}")
    su, zu = asimetrik_parametre(x.min(), x.max(), 0, 255)
    qu = nicemle(x, su, zu, 0, 255)
    print(f"asimetrik UINT8: z = {zu}, q = {qu}, q_uint8 - q_int8 = {qu - q}, x_hat aynı: {np.allclose(geri_nicemle(qu, su, zu), xh)}")
    ss, _ = simetrik_parametre(np.abs(x).max())
    qs = nicemle(x, ss, 0, -127, 127)
    xs = geri_nicemle(qs, ss, 0)
    print(f"simetrik INT8: s = 2.5/127 = {ss:.8f}")
    print(f"  x/s = {np.array2string(x / ss, precision=4)}, q = {qs}")
    print(f"  x_hat = {np.array2string(xs, precision=5)}, hata = {np.array2string(xs - x, precision=5)}")
    print(f"  kullanılmayan kod: [-128, {qs.min() - 1}] -> {qs.min() + 128} kod boşa")
    print(f"SQNR asimetrik = {sqnr_db(x, xh):.2f} dB, simetrik = {sqnr_db(x, xs):.2f} dB")
    print("--- Örnek 2: iki terimli tamsayı iç çarpım (elle seçilmiş parametreler) ---")
    s1, s2, s3, z2, z3 = 0.01, 0.02, 0.05, -20, 10
    w, a = np.array([0.5, -0.3]), np.array([0.4, 1.0])
    q1, q2 = nicemle(w, s1, 0, -127, 127), nicemle(a, s2, z2, -128, 127)
    acc = int(np.sum(q1 * (q2 - z2)))                       # Jacob (4)
    acc7 = -z2 * int(q1.sum()) + int(np.sum(q1 * q2))       # Jacob (7), z1 = 0
    M0, n = carpani_ayir(s1 * s2 / s3)
    h = doyuran_yuvarlayan_ikili_yuksek_carpim(acc, M0)
    print(f"  q1 = {q1}, q2 = {q2}, (4): {acc}, (7): {acc7}, float w.a = {w @ a:.4f}")
    print(f"  M = {s1 * s2 / s3:.4f}, n = {n}, M0_int = {M0}, sabit nokta çarpım = {h}, kaydırma = {yuvarlayan_kaydirma(h, n)}")
    q3 = yeniden_nicemle(acc, M0, n, z3, -128, 127)
    bq = int(np.round(0.05 / (s1 * s2)))
    q3b = yeniden_nicemle(acc + bq, M0, n, z3, -128, 127)
    print(f"  q3 = {q3}, r3_hat = {geri_nicemle(q3, s3, z3):.4f}; sapma 0.05: q_bias = {bq}, q3 = {q3b}, r3_hat = {geri_nicemle(q3b, s3, z3):.4f}")


# ======================================================================= 2
def bolum2(rng):
    print("\n=== 2. Gerçel sıfırın tam temsili ===")
    rmin, rmax, qmin, qmax = -1.2, 2.5, -128, 127
    s = (rmax - rmin) / (qmax - qmin)
    z_kesir = qmin - rmin / s
    z_tam = int(np.round(z_kesir))
    q0 = np.clip(np.round(0.0 / s + z_kesir), qmin, qmax)
    print(f"kesirli z = {z_kesir:.6f}: q(0) = {q0:.0f}, r_hat(0) = s*(q - z) = {s * (q0 - z_kesir):+.6f}  (sıfır değil)")
    print(f"tamsayı z = {z_tam}: q(0) = {z_tam}, r_hat(0) = {geri_nicemle(nicemle(0.0, s, z_tam, qmin, qmax), s, z_tam):+.6f}")
    print(f"tamsayı z ile temsil edilen aralık: [{s * (qmin - z_tam):.6f}, {s * (qmax - z_tam):.6f}] (istenen [-1.2, 2.5])")
    # ReLU çıktısı: yarısı tam sıfır; ayrıca 3x3 evrişim dolgusu
    a = np.maximum(rng.standard_normal(200_000), 0.0)
    s_a = a.max() / 255.0
    for ad, zz in (("tamsayı z", 0), ("kesirli z", 0.4)):
        q = np.clip(np.round(a / s_a + zz), 0, 255)
        e = s_a * (q - zz) - a
        sifir = a == 0
        print(f"ReLU, {ad}={zz}: sıfırların payı {sifir.mean():.3f}, sıfırlarda ortalama hata {e[sifir].mean():+.6f}, "
              f"tüm ortalama hata {e.mean():+.6f}  (s = {s_a:.6f})")
    # dolgu: 8x8 haritayı 1 piksel sıfırla doldur, 3x3 toplam süzgeci; köşede 5 dolgu pikseli
    hata_dolgu = 5 * s_a * (np.round(0.4) - 0.4)
    print(f"3x3 toplam süzgecinde köşe çıktısına 5 dolgu pikselinin katkısı (kesirli z=0.4): {hata_dolgu:+.6f}, tamsayı z: 0")


# ======================================================================= 3
def bolum3(rng):
    print("\n=== 3. Yuvarlama ve kırpma hatası (x ~ N(0,1), n = 1e6, simetrik INT8) ===")
    x = rng.standard_normal(1_000_000)
    alfa = np.linspace(0.5, 8.0, 31)
    yuv, kirp, top = [], [], []
    for a in alfa:
        s = a / 127
        q_ham = np.round(x / s)
        ic = np.abs(q_ham) <= 127                 # kırpılmayan öğeler
        xh = s * np.clip(q_ham, -127, 127)
        e2 = (x - xh) ** 2
        yuv.append(e2[ic].sum() / x.size)
        kirp.append(e2[~ic].sum() / x.size)
        top.append(e2.mean())
    yuv, kirp, top = map(np.array, (yuv, kirp, top))
    print(f"ayrıştırma özdeşliği: max |toplam - (yuvarlama + kırpma)| = {np.max(np.abs(top - yuv - kirp)):.3e}")
    print(" alfa     s        yuvarlama    P(ic)*s^2/12   kırpma        toplam")
    for a in (1.0, 2.0, 3.0, 4.0, 6.0, 8.0):
        i = int(np.argmin(np.abs(alfa - a)))
        s = alfa[i] / 127
        p_ic = np.mean(np.abs(np.round(x / s)) <= 127)
        print(f" {alfa[i]:4.2f}  {s:.6f}  {yuv[i]:.4e}   {p_ic * s * s / 12:.4e}    {kirp[i]:.4e}    {top[i]:.4e}")
    j = int(np.argmin(top))
    print(f"bu ızgarada toplam hatanın en küçüğü alfa = {alfa[j]:.2f} (max|x| = {np.abs(x).max():.2f}); aralık seçimi Ders 0007'de")
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.semilogy(alfa, yuv, label="yuvarlama hatası")
    ax.semilogy(alfa, kirp + 1e-12, label="kırpma hatası")
    ax.semilogy(alfa, top, "k--", label="toplam")
    ax.axvline(np.abs(x).max(), color="gray", lw=0.8)
    ax.text(np.abs(x).max(), 1e-2, " max|x|", color="gray")
    ax.set_xlabel("kırpma eşiği α (s = α/127)")
    ax.set_ylabel("ortalama kare hata")
    ax.set_ylim(1e-8, 1e0)
    ax.legend()
    ax.set_title("x ~ N(0,1), simetrik INT8: hata = yuvarlama + kırpma")
    fig.tight_layout()
    fig.savefig(CIKTI / "0006_kirpma_yuvarlama.png", dpi=130)
    plt.close(fig)


# ======================================================================= 4
def bolum4(rng):
    print("\n=== 4. Hata varyansı s^2/12 ===")
    x = rng.uniform(-1.0, 1.0, 1_000_000)
    for b in (4, 6, 8):
        qmin, qmax = -(2 ** (b - 1)), 2 ** (b - 1) - 1
        s, z = asimetrik_parametre(-1.0, 1.0, qmin, qmax)
        e = geri_nicemle(nicemle(x, s, z, qmin, qmax), s, z) - x
        print(f"U(-1,1), {b} bit: s = {s:.6f}, ort(e) = {e.mean():+.2e}, var(e) = {e.var():.4e}, s^2/12 = {s * s / 12:.4e}, oran = {e.var() / (s * s / 12):.4f}")
    g = rng.standard_normal(1_000_000)
    s = 4.0 / 127
    q = np.round(g / s)
    ic = np.abs(q) <= 127
    e = s * q[ic] - g[ic]
    print(f"N(0,1), alfa=4, kırpılmayanlar: var(e) / (s^2/12) = {e.var() / (s * s / 12):.4f}")
    k = rng.integers(-100, 101, 100_000)
    s = 0.01
    e = geri_nicemle(nicemle(k * s, s, 0, -127, 127), s, 0) - k * s
    print(f"ızgara üstündeki veri (x = k*s): var(e) = {e.var():.3e}  (s^2/12 = {s * s / 12:.3e}; varsayım bozuk)")
    d = rng.normal(0.0, 0.1 * s, 100_000)
    e = geri_nicemle(nicemle(d, s, 0, -127, 127), s, 0) - d
    print(f"s'ye göre çok dar veri (std = 0.1 s): var(e) = {e.var():.3e} = var(x) = {d.var():.3e}; s^2/12 = {s * s / 12:.3e}")
    fig, ax = plt.subplots(figsize=(7, 3.6))
    s8, z8 = asimetrik_parametre(-1.0, 1.0, -128, 127)
    e8 = geri_nicemle(nicemle(x, s8, z8, -128, 127), s8, z8) - x
    ax.hist(e8 / s8, bins=60, density=True, alpha=0.8, label="ölçülen e/s (U(-1,1), 8 bit)")
    ax.plot([-0.5, -0.5, 0.5, 0.5], [0, 1, 1, 0], "k--", label="U(-1/2, 1/2) yoğunluğu")
    ax.set_xlabel("e / s")
    ax.set_ylabel("yoğunluk")
    ax.legend(loc="lower center")
    ax.set_title(f"Yuvarlama hatası düzgün: var(e)/(s²/12) = {e8.var() / (s8 * s8 / 12):.4f}")
    fig.tight_layout()
    fig.savefig(CIKTI / "0006_hata_dagilimi.png", dpi=130)
    plt.close(fig)


# ======================================================================= 5
def bolum5(rng):
    print("\n=== 5. [-127, 127] ile [-128, 127] ===")
    w = rng.standard_normal(100_000) * 0.05
    amax = np.abs(w).max()
    s_a = amax / 127
    wa = geri_nicemle(nicemle(w, s_a, 0, -127, 127), s_a, 0)
    s_b = amax / 128
    wb = geri_nicemle(nicemle(w, s_b, 0, -128, 127), s_b, 0)
    print(f"A: s = max/127, [-127,127]: SQNR = {sqnr_db(w, wa):.3f} dB, kırpılan = 0")
    print(f"B: s = max/128, [-128,127]: SQNR = {sqnr_db(w, wb):.3f} dB, kırpılan = {np.sum(np.round(w / s_b) > 127)} öğe")
    print(f"SQNR farkı B - A = {sqnr_db(w, wb) - sqnr_db(w, wa):+.3f} dB (beklenen 20*log10(128/127) = {20 * math.log10(128 / 127):.3f} dB)")
    i16 = np.array([-128, -128], dtype=np.int16)
    iki = (i16 * i16).sum(dtype=np.int16)
    print(f"int16 ara toplam: (-128)(-128) + (-128)(-128) = 32768 -> int16'da {iki} (taşma)")
    en_buyuk = 127 * 128 * 2
    print(f"ağırlık -128 almazsa: |w a| <= 127*128 = {127 * 128} < 2^14 = {2 ** 14}; iki çarpım <= {en_buyuk} <= 32767: {en_buyuk <= 32767}")


# ======================================================================= 6
def katlanmis_agirliklar():
    sd = torch.load(RN50, map_location="cpu", weights_only=True)
    katman = {}
    for ad, t in sd.items():
        if not ad.endswith(".weight") or t.ndim != 4:
            continue
        kok = ad[: -len(".weight")]
        if kok == "conv1":
            bn = "bn1"
        elif kok.endswith("downsample.0"):
            bn = kok[:-1] + "1"
        else:
            bn = kok.replace("conv", "bn")
        W = t.detach().double().numpy()
        g, b = sd[bn + ".weight"].detach().double().numpy(), sd[bn + ".bias"].detach().double().numpy()
        mu, var = sd[bn + ".running_mean"].detach().double().numpy(), sd[bn + ".running_var"].detach().double().numpy()
        sig = np.sqrt(var + 1e-5)
        katman[kok] = {"W": W, "Wk": W * (g / sig)[:, None, None, None], "bk": b - g * mu / sig}
    katman["fc"] = {"W": sd["fc.weight"].detach().double().numpy(), "Wk": sd["fc.weight"].detach().double().numpy(),
                    "bk": sd["fc.bias"].detach().double().numpy()}
    return katman


def bolum6(katman):
    print("\n=== 6. Tensör başına ve kanal başına (ResNet-50 ImageNet ağırlıkları, simetrik INT8) ===")
    print(f"dosya: {RN50.name}, katman sayısı (conv + fc): {len(katman)}")
    sonuc = {}
    for anahtar in ("W", "Wk"):
        st, sk, oran = [], [], []
        for ad, k in katman.items():
            W = k[anahtar]
            amax_k = np.abs(W.reshape(W.shape[0], -1)).max(axis=1)
            oran.append(amax_k.max() / max(amax_k.min(), 1e-12))
            st.append(sqnr_db(W, tensor_basina_simetrik(W)[0]))
            sk.append(sqnr_db(W, kanal_basina_simetrik(W)[0]))
        st, sk, oran = map(np.array, (st, sk, oran))
        sonuc[anahtar] = (st, sk, oran)
        etiket = "BN katlanmamış" if anahtar == "W" else "BN katlanmış  "
        print(f"{etiket}: SQNR ortanca tensör = {np.median(st):.2f} dB, kanal = {np.median(sk):.2f} dB; "
              f"en kötü tensör = {st.min():.2f} dB, en kötü kanal = {sk.min():.2f} dB; "
              f"kanal aralık oranı (max/min) ortanca = {np.median(oran):.1f}, oranı 100'ü aşan katman = {int(np.sum(oran > 100))}")
        kucuk = sum(int(np.sum(np.abs(k[anahtar].reshape(k[anahtar].shape[0], -1)).max(axis=1) < 1e-6)) for k in katman.values())
        print(f"                max|w| < 1e-6 olan (ölü) çıkış kanalı sayısı: {kucuk}")
        print(f"                kanal başına her katmanda >= tensör başına: {bool(np.all(sk >= st - 1e-9))}")
    adlar = list(katman)
    st, sk, oran = sonuc["Wk"]
    j = int(np.argmin(st))
    print(f"en kötü katman (katlanmış, tensör başına): {adlar[j]}, SQNR {st[j]:.2f} -> {sk[j]:.2f} dB, aralık oranı {oran[j]:.1f}")
    W = katman[adlar[j]]["Wk"]
    a = np.abs(W.reshape(W.shape[0], -1)).max(axis=1)
    s_t = np.abs(W).max() / 127
    print(f"  bu katmanda tensör ölçeği s = {s_t:.3e}; en dar kanalın max|w| = {a.min():.3e} -> {a.min() / s_t:.2f} kod kullanır")
    fig, ax = plt.subplots(figsize=(8, 4))
    i = np.arange(len(adlar))
    ax.plot(i, st, "o-", ms=3, label="tensör başına")
    ax.plot(i, sk, "s-", ms=3, label="kanal başına")
    ax.set_xlabel("katman sırası (conv1 ... fc)")
    ax.set_ylabel("SQNR (dB)")
    ax.set_title("ResNet-50, BN katlanmış ağırlıklar, simetrik INT8")
    ax.legend()
    fig.tight_layout()
    fig.savefig(CIKTI / "0006_kanal_basina.png", dpi=130)
    plt.close(fig)


# ======================================================================= 7, 8
def bolum7(katman, rng):
    print("\n=== 7. Tamamen tamsayı matris çarpımı (uint8, Jacob ve diğ. 2.2-2.4) ===")
    k = katman["layer1.0.conv2"]
    W = k["Wk"].reshape(64, -1)                   # 64 x 576 (çıkış kanalı x K)
    b = k["bk"]
    Kd, Nn = W.shape[1], 256
    X = np.maximum(rng.normal(0.2, 1.0, (Kd, Nn)), 0.0)   # ReLU sonrası benzeri aktivasyon
    r3 = np.maximum(W @ X + b[:, None], 0.0)              # float64 başvuru: ReLU(WX + b)
    S1, Z1 = asimetrik_parametre(W.min(), W.max(), 0, 255)
    S2, Z2 = asimetrik_parametre(X.min(), X.max(), 0, 255)
    S3, Z3 = asimetrik_parametre(0.0, r3.max(), 0, 255)
    print(f"S1 = {S1:.6e} Z1 = {Z1}; S2 = {S2:.6e} Z2 = {Z2}; S3 = {S3:.6e} Z3 = {Z3}")
    q1 = nicemle(W, S1, Z1, 0, 255)
    q2 = nicemle(X, S2, Z2, 0, 255)
    # (4): doğrudan sıfır noktası çıkarılmış toplam
    acc4 = (q1 - Z1) @ (q2 - Z2)
    # (7)-(8): açılım; çekirdek çarpım uint8*uint8 -> int32
    a2 = q2.sum(axis=0)                           # a2^(k): aktivasyon sütun toplamı (veriye bağlı)
    a1 = q1.sum(axis=1)                           # a1^(i): ağırlık satır toplamı (çevrim dışı)
    cekirdek32 = q1.astype(np.int32) @ q2.astype(np.int32)
    cekirdek64 = q1 @ q2
    acc7 = Kd * Z1 * Z2 - Z1 * a2[None, :] - Z2 * a1[:, None] + cekirdek32.astype(np.int64)
    print(f"(4) ile (7) birebir aynı: {np.array_equal(acc4, acc7)}; int32 çekirdek = int64 çekirdek: {np.array_equal(cekirdek32, cekirdek64)}")
    print(f"çekirdek toplam aralığı [{cekirdek64.min()}, {cekirdek64.max()}], sınır 255*255*K = {255 * 255 * Kd} < 2^31-1: {255 * 255 * Kd < INT32_MAX}")
    bq = np.round(b / (S1 * S2)).astype(np.int64)  # (11): S_bias = S1 S2, Z_bias = 0
    acc = acc7 + bq[:, None]
    M = S1 * S2 / S3
    M0_int, n = carpani_ayir(M)
    print(f"M = S1 S2 / S3 = {M:.10e} = 2^-{n} * {M0_int}/2^31 (M0 = {M0_int / 2 ** 31:.10f})")
    q3_int = yeniden_nicemle(acc, M0_int, n, Z3, 0, 255)        # ReLU: alt sınır Z3 = 0
    q3_float = np.clip(np.round(M * acc) + Z3, 0, 255)
    fark = np.abs(q3_int - q3_float)
    print(f"tamsayı yeniden nicemleme ile float M çarpımı: eşit {np.mean(fark == 0) * 100:.3f}%, en büyük fark {fark.max()} LSB")
    r3_hat = geri_nicemle(q3_int, S3, Z3)
    hata = np.abs(r3_hat - r3)
    print(f"tamamen tamsayı sonuç ile float64 ReLU(WX+b): en büyük |hata| = {hata.max():.4e} = {hata.max() / S3:.2f} S3, "
          f"ortalama |hata| = {hata.mean() / S3:.3f} S3, SQNR = {sqnr_db(r3, r3_hat):.2f} dB")
    # simetrik ağırlık (Z1 = 0), aktivasyon asimetrik: çapraz terim düşer
    S1s, _ = simetrik_parametre(np.abs(W).max())
    q1s = nicemle(W, S1s, 0, -127, 127)
    acc_s = (q1s @ q2) - Z2 * q1s.sum(axis=1)[:, None] + np.round(b / (S1s * S2)).astype(np.int64)[:, None]
    M0s, ns = carpani_ayir(S1s * S2 / S3)
    r3s = geri_nicemle(yeniden_nicemle(acc_s, M0s, ns, Z3, 0, 255), S3, Z3)
    print(f"simetrik INT8 ağırlık (Z1 = 0): SQNR = {sqnr_db(r3, r3s):.2f} dB (asimetrik ağırlık: {sqnr_db(r3, r3_hat):.2f} dB)")
    # kanal başına simetrik ağırlık: M her satırda ayrı
    Wq_k, s_k = kanal_basina_simetrik(W)
    q1k = nicemle(W, s_k[:, None], 0, -127, 127)
    acc_k = (q1k @ q2) - Z2 * q1k.sum(axis=1)[:, None] + np.round(b / (s_k * S2)).astype(np.int64)[:, None]
    q3k = np.empty_like(acc_k)
    for i in range(W.shape[0]):
        m0, nn = carpani_ayir(s_k[i] * S2 / S3)
        q3k[i] = yeniden_nicemle(acc_k[i], m0, nn, Z3, 0, 255)
    print(f"kanal başına simetrik ağırlık (satır başına M_i): SQNR = {sqnr_db(r3, geri_nicemle(q3k, S3, Z3)):.2f} dB")
    C = W.shape[0]
    ana = 2 * C * Kd * Nn
    print(f"işlem sayısı (C={C}, K={Kd}, N={Nn}): çekirdek 2CKN = {ana}; a2 (veriye bağlı) KN = {Kd * Nn} "
          f"({Kd * Nn / ana * 100:.2f}%); a1 (çevrim dışı) CK = {C * Kd}; birleştirme ~ 4CN = {4 * C * Nn} ({4 * C * Nn / ana * 100:.2f}%)")

    print("\n=== 8. M'nin sabit noktalı gösterimi ===")
    Ms = rng.uniform(1e-5, 0.999, 10_000)
    hata_rel = []
    for m in Ms:
        m0, nn = carpani_ayir(float(m))
        hata_rel.append(abs(m0 / 2 ** 31 * 2.0 ** -nn - m) / m)
    print(f"10 000 rastgele M: en büyük göreli hata = {max(hata_rel):.3e} (sınır (1/2) / (2^31 * 0.5) = 2^-31 = {2.0 ** -31:.3e})")
    acc_r = rng.integers(-2 ** 24, 2 ** 24, 1_000_000)
    for m in (0.0123456, 3.7e-4, M):
        m0, nn = carpani_ayir(m)
        y_int = yuvarlayan_kaydirma(doyuran_yuvarlayan_ikili_yuksek_carpim(acc_r, m0), nn)
        y_ref = np.sign(acc_r * m) * np.floor(np.abs(acc_r * m) + 0.5)     # sıfırdan uzağa yuvarlama
        f = np.abs(y_int - y_ref)
        print(f"M = {m:.6e} (n = {nn}): 1e6 toplayıcıda eşit {np.mean(f == 0) * 100:.4f}%, en büyük fark {f.max()}")
    x = np.array([-12, -11, 12, 11, -13])
    print(f"yuvarlayan kaydırma /8: {x} -> {yuvarlayan_kaydirma(x, 3)} (-12/8 = -1.5 -> -2: eşitlikte sıfırdan uzağa)")


# ======================================================================= 9
def bolum9():
    print("\n=== 9. GPU: INT8 tensör çekirdeği ve bellek trafiği ===")
    if not torch.cuda.is_available():
        print("CUDA yok; bölüm atlandı")
        return
    torch.manual_seed(0)
    dev = "cuda"
    print(f"GPU: {torch.cuda.get_device_name(0)}, torch {torch.__version__}")

    def sure(fn, tekrar=30):
        for _ in range(5):
            fn()
        torch.cuda.synchronize()
        t = []
        for _ in range(tekrar):
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            fn()
            b.record()
            b.synchronize()
            t.append(a.elapsed_time(b))
        return float(np.median(t))

    n = 4096
    A8 = torch.randint(-127, 128, (n, n), dtype=torch.int8, device=dev)
    B8 = torch.randint(-127, 128, (n, n), dtype=torch.int8, device=dev)
    C32 = torch._int_mm(A8, B8)
    ref = A8[:64].cpu().to(torch.int64) @ B8.cpu().to(torch.int64)
    print(f"_int_mm çıktı tipi {C32.dtype}; ilk 64 satır CPU int64 ile birebir: {torch.equal(C32[:64].cpu().to(torch.int64), ref)}")
    A16, B16 = A8.half() / 127, B8.half() / 127      # değer taşmasın; süre değere bağlı değil
    A32, B32 = A8.float() / 127, B8.float() / 127
    flop = 2 * n ** 3
    t8 = sure(lambda: torch._int_mm(A8, B8))
    t16 = sure(lambda: A16 @ B16)
    torch.backends.cuda.matmul.allow_tf32 = False
    t32 = sure(lambda: A32 @ B32)
    print(f"{n}^3 matris çarpımı (ortanca, ms): INT8->INT32 {t8:.3f} ({flop / t8 / 1e9:.1f} TOPS), "
          f"FP16 {t16:.3f} ({flop / t16 / 1e9:.1f} TFLOPS), FP32 {t32:.3f} ({flop / t32 / 1e9:.1f} TFLOPS)")
    print(f"hız oranı: FP16/INT8 = {t16 / t8:.2f}, FP32/INT8 = {t32 / t8:.2f}")
    del A8, B8, C32, A16, B16, A32, B32
    m = 64 * 2 ** 20
    kopya = {}
    for dt in (torch.float32, torch.float16, torch.int8):
        x = torch.ones(m, dtype=dt, device=dev)
        y = torch.empty_like(x)
        t = sure(lambda: y.copy_(x))
        bayt = 2 * m * x.element_size()              # oku + yaz
        print(f"kopya {str(dt):14s} {m * x.element_size() / 2 ** 20:6.0f} MiB: {t:.3f} ms, {bayt / t / 1e6:.0f} GB/s")
        kopya[str(dt)] = t
        del x, y
    print(f"süre oranı FP32/INT8 = {kopya['torch.float32'] / kopya['torch.int8']:.2f} (bayt oranı 4)")
    print(f"tepe GPU belleği: {torch.cuda.max_memory_allocated() / 2 ** 20:.0f} MiB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kisim", choices=["hepsi", "cpu", "gpu"], default="hepsi",
                    help="cpu: 1-8. bölüm (GPU kullanmaz); gpu: yalnız 9. bölüm")
    kisim = ap.parse_args().kisim
    CIKTI.mkdir(exist_ok=True)
    np.set_printoptions(suppress=True)
    rng = np.random.default_rng(0)
    if kisim in ("hepsi", "cpu"):
        bolum1()
        bolum2(rng)
        bolum3(rng)
        bolum4(rng)
        bolum5(rng)
        katman = katlanmis_agirliklar()
        bolum6(katman)
        bolum7(katman, rng)
    if kisim in ("hepsi", "gpu"):
        bolum9()


if __name__ == "__main__":
    main()
