"""Ders 0009 — FP16, FP8 ve INT8: doğruluk kaybı.

Bölümler:
  1. Ortam raporu (sürümler, GPU, hesap yeteneği)
  2. FP8 biçimleri: NumPy ile E4M3/E5M2 çözme ve yuvarlama; 256 bit deseninin
     tam taraması; PyTorch dönüşümüyle karşılaştırma; elle örnek değerleri
  3. Aynı tensörde INT8 ve FP8: SQNR (kuram ve ölçüm), aykırı değer etkisi,
     mutlak ve göreli hata dağılımı (şekil)
  4. Blok ölçekli 4 bit: E2M1, MXFP4 (blok 32), NVFP4 (blok 16), INT4 ile karşılaştırma
  5. FP8'de ölçekleme: ölçeksiz döküm, tensör başına ölçek, gecikmeli ölçekleme (şekil)
  6. FP16 taşması: softmax öncesi büyük logit ve çözümleri
  7. SQNR ile kosinüs benzerliği ilişkisi (formül denetimi)
  8. ResNet-50 (ImageNet ağırlıkları) CIFAR-10'a kısa ince ayar; FP32, FP16, BF16,
     benzetimli W8A8 INT8, E4M3, E5M2: top-1, FP32 ile uyuşma, kosinüs, SQNR
  9. Katman başına hata birikimi: blok çıkışlarında SQNR, tek katman nicemleme
     toplamından öngörü (şekil)
 10. Donanım: bu GPU'da gerçek FP8 matris çarpımı (torch._scaled_mm) ve benzetimle fark

Çalıştırma (GPU kuralı):
  python araclar/gpu_calistir.py asama-8/.venv-gpu/Scripts/python.exe asama-8/kod/0009_fp8_int8_dogruluk.py
"""
import math
import pickle
import platform
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

KOK = Path(__file__).resolve().parents[2]
CIKTI = Path(__file__).resolve().parent / "cikti"
CIFAR = KOK / "asama-5" / "veri" / "cifar-10-batches-py"
CIHAZ = "cuda"
TOHUM = 0


def baslik(metin):
    print()
    print("=" * 78)
    print(metin)
    print("=" * 78)


def esik(ad, deger, sinir, kip):
    """kip '<=' ya da '>=': deger sinir ile karşılaştırılır; sonuç basılır."""
    gecti = deger <= sinir if kip == "<=" else deger >= sinir
    print(f"  [{'GEÇTİ' if gecti else 'KALDI'}] {ad}: {deger:.6g} {kip} {sinir:g}")
    return gecti


# ------------------------------------------------------------------ ortak ölçütler
def sqnr_db(x, xh):
    """SQNR = 10 log10(||x||^2 / ||x - xh||^2) (kaynak notu, Dikkat)."""
    x = np.asarray(x, dtype=np.float64).ravel()
    xh = np.asarray(xh, dtype=np.float64).ravel()
    hata = np.sum((x - xh) ** 2)
    return float("inf") if hata == 0 else 10.0 * math.log10(np.sum(x ** 2) / hata)


def kosinus(x, xh):
    x = np.asarray(x, dtype=np.float64).ravel()
    xh = np.asarray(xh, dtype=np.float64).ravel()
    return float(x @ xh / (np.linalg.norm(x) * np.linalg.norm(xh)))


# ------------------------------------------------------------------ kayan nokta
# Biçim: (üs biti, mantis biti, yanlılık, en büyük sonlu değer)
E4M3 = (4, 3, 7, 448.0)
E5M2 = (5, 2, 15, 57344.0)
E2M1 = (2, 1, 1, 6.0)


def fp_yuvarla(x, bicim, doygun=True):
    """x'i verilen küçük kayan nokta biçimine en yakın-çift kuralıyla yuvarlar.

    Normal sayı: |x| = (1 + m/2^p) 2^E, adım 2^(E-p).
    Altnormal: üs E_min = 1 - yanlılık'ta sabit kalır, adım 2^(E_min - p).
    doygun=True: en büyük değeri aşan sonuç en büyük değere kırpılır (FP8 makalesi §2).
    doygun=False: aşan sonuç sonsuz olur (IEEE taşması).
    """
    e_bit, p, yanlilik, enbuyuk = bicim
    x = np.asarray(x, dtype=np.float64)
    isaret = np.sign(x)
    a = np.abs(x)
    _, us = np.frexp(a)                     # a = f * 2^us, f in [0.5, 1)
    E = (us - 1).astype(np.float64)         # a in [2^E, 2^(E+1))
    E = np.maximum(E, 1 - yanlilik)         # altnormal bölgede üs sabit
    adim = np.exp2(E - p)
    y = np.rint(a / adim) * adim            # np.rint: en yakına, eşitlikte çifte
    if doygun:
        y = np.minimum(y, enbuyuk)
    else:
        y = np.where(y > enbuyuk, np.inf, y)
    return isaret * y


def fp8_coz(bayt, bicim, ad):
    """8 bitlik deseni gerçel sayıya çevirir (FP8 makalesi Tablo 1 kuralları)."""
    e_bit, p, yanlilik, _ = bicim
    s = (bayt >> 7) & 1
    e = (bayt >> p) & ((1 << e_bit) - 1)
    m = bayt & ((1 << p) - 1)
    e_hepsi1 = (1 << e_bit) - 1
    if ad == "E4M3" and e == e_hepsi1 and m == (1 << p) - 1:
        return float("nan")                 # S.1111.111 tek NaN deseni
    if ad == "E5M2" and e == e_hepsi1:
        return float("nan") if m != 0 else (-1) ** s * float("inf")
    if e == 0:
        return (-1) ** s * 2.0 ** (1 - yanlilik) * (m / 2 ** p)
    return (-1) ** s * 2.0 ** (e - yanlilik) * (1 + m / 2 ** p)


def int_nicemle(x, bit, amax):
    """Simetrik tamsayı: s = amax / (2^(b-1) - 1), q = clip(round(x/s)), x^ = s q."""
    qmax = 2 ** (bit - 1) - 1
    s = amax / qmax
    return np.clip(np.rint(x / s), -qmax, qmax) * s


def fp8_olcekli(x, bicim, amax):
    """Tensör başına ölçek s = amax / en_büyük; x^ = s * FP8(x / s)."""
    s = amax / bicim[3]
    return fp_yuvarla(x / s, bicim) * s


# ================================================================== 1. ortam
def bolum1():
    baslik("1. Ortam")
    print(f"Python {platform.python_version()}, torch {torch.__version__}, "
          f"torchvision {torchvision.__version__}, numpy {np.__version__}")
    ad = torch.cuda.get_device_name(0)
    cc = torch.cuda.get_device_capability(0)
    print(f"GPU: {ad}, hesap yeteneği sm_{cc[0]}{cc[1]}")
    print(f"float8 türleri: {torch.float8_e4m3fn}, {torch.float8_e5m2}; "
          f"float4_e2m1fn_x2 var mı: {hasattr(torch, 'float4_e2m1fn_x2')}")


# ================================================================== 2. FP8 biçimleri
def bolum2():
    baslik("2. FP8 biçimleri: tam tarama ve yuvarlama denetimi")
    hepsi_gecti = True
    for ad, bicim, tdt in (("E4M3", E4M3, torch.float8_e4m3fn),
                           ("E5M2", E5M2, torch.float8_e5m2)):
        e_bit, p, yanlilik, enbuyuk = bicim
        desen = np.arange(256, dtype=np.int64)
        bizim = np.array([fp8_coz(int(b), bicim, ad) for b in desen])
        torchun = torch.tensor(desen, dtype=torch.uint8).view(tdt).float().numpy().astype(np.float64)
        ayni = np.all((bizim == torchun) | (np.isnan(bizim) & np.isnan(torchun)))
        sonlu = bizim[np.isfinite(bizim)]
        poz = np.unique(sonlu[sonlu > 0])
        normal_min = 2.0 ** (1 - yanlilik)
        alt_min = 2.0 ** (1 - yanlilik - p)
        print(f"{ad}: yanlılık {yanlilik}, en büyük {poz.max():g} (formül {enbuyuk:g}), "
              f"en küçük normal {poz[poz >= normal_min].min():g} = 2^{1 - yanlilik}, "
              f"en küçük altnormal {poz.min():g} = 2^{1 - yanlilik - p}")
        print(f"      NaN deseni sayısı {int(np.isnan(bizim).sum())}, sonsuz {int(np.isinf(bizim).sum())}, "
              f"sonlu değer {sonlu.size} (iki sıfır dahil), pozitif farklı değer {poz.size}")
        print(f"      1'in hemen üstü {poz[poz > 1].min():g}  (ulp(1) = 2^-{p} = {2.0 ** -p:g}), "
              f"göreli yuvarlama sınırı u = 2^-{p + 1} = {2.0 ** -(p + 1):g}")
        print(f"      dinamik aralık en_büyük / en_küçük_altnormal = {poz.max() / alt_min:g} "
              f"(2 tabanında {math.log2(poz.max() / alt_min):.3f} ikili basamak)")
        hepsi_gecti &= esik(f"{ad} 256 desen çözümü PyTorch ile aynı (uyuşmayan sayısı)",
                            0 if ayni else 1, 0, "<=")
        # Rastgele değerler: büyüklük log-düzgün, aralık içinde; yuvarlama karşılaştırması
        rng = np.random.default_rng(TOHUM)
        x = rng.choice([-1.0, 1.0], 1_000_000) * np.exp2(
            rng.uniform(math.log2(alt_min) - 2, math.log2(enbuyuk), 1_000_000))
        x = x.astype(np.float32).astype(np.float64)
        bizim = fp_yuvarla(x, bicim)
        torchun = torch.from_numpy(x.astype(np.float32)).to(tdt).float().numpy().astype(np.float64)
        fark = int(np.sum(bizim != torchun))
        hepsi_gecti &= esik(f"{ad} 10^6 değerde yuvarlama PyTorch ile farklı olan sayısı", fark, 0, "<=")
        # Eşitlik (tam orta nokta) durumları ayrıca: iki komşu değerin ortası
        orta = (poz[:-1] + poz[1:]) / 2
        bizim = fp_yuvarla(orta, bicim)
        torchun = torch.from_numpy(orta.astype(np.float32)).to(tdt).float().numpy()
        fark = int(np.sum(bizim != torchun))
        hepsi_gecti &= esik(f"{ad} {orta.size} orta noktada (eşitlikte çifte) farklı olan sayısı", fark, 0, "<=")
    # Aralık dışı davranış: PyTorch dönüşümü bu sürümde nasıl davranıyor?
    disari = torch.tensor([450.0, 464.0, 470.0, 1e6, 57344.0, 61439.0, 61440.0, 1e6])
    print("Aralık dışı: x =", disari.tolist())
    print("  torch E4M3 :", disari[:4].to(torch.float8_e4m3fn).float().tolist())
    print("  torch E5M2 :", disari[4:].to(torch.float8_e5m2).float().tolist())
    print("  bizim E4M3 (doygun):", fp_yuvarla(disari[:4].numpy(), E4M3).tolist())
    print("  bizim E5M2 (IEEE)  :", fp_yuvarla(disari[4:].numpy(), E5M2, doygun=False).tolist())

    print("Elle örnek değerleri:")
    for v in (0.3, 300.0, 0.004, 5.6, 1e-4):
        print(f"  x={v:<8g} E4M3 -> {fp_yuvarla(v, E4M3):<12g} E5M2 -> {fp_yuvarla(v, E5M2):<12g}")
    v = np.array([0.02, -1.5, 3.1, 120.0])
    q8 = int_nicemle(v, 8, 120.0)
    f8 = fp8_olcekli(v, E4M3, 120.0)
    print(f"  v = {v.tolist()}")
    print(f"  INT8 s = 120/127 = {120 / 127:.6f}; v/s = {np.round(v / (120 / 127), 4).tolist()}")
    print(f"       x^ = {np.round(q8, 6).tolist()}, hata = {np.round(v - q8, 6).tolist()}, "
          f"SQNR = {sqnr_db(v, q8):.3f} dB")
    print(f"  E4M3 s = 120/448 = {120 / 448:.6f}; v/s = {np.round(v / (120 / 448), 4).tolist()}")
    print(f"       FP8(v/s) = {fp_yuvarla(v / (120 / 448), E4M3).tolist()}")
    print(f"       x^ = {np.round(f8, 6).tolist()}, hata = {np.round(v - f8, 6).tolist()}, "
          f"SQNR = {sqnr_db(v, f8):.3f} dB")
    return hepsi_gecti


# ================================================================== 3. INT8 ve FP8 SQNR
def bolum3(agirlik_ornek):
    baslik("3. Aynı tensörde INT8 ve FP8: SQNR")
    # Kuram: FP için SQNR = 10 log10(12 * 4^p * E[m^2]); log-düzgün m için E[m^2] = 3/(2 ln 2)
    Em2 = 3 / (2 * math.log(2))
    for ad, p in (("E4M3", 3), ("E5M2", 2)):
        print(f"Kuram {ad}: 10 log10(12 * 4^{p} * {Em2:.4f}) = {10 * math.log10(12 * 4 ** p * Em2):.2f} dB")
    rng = np.random.default_rng(TOHUM)
    n = 1_000_000
    # log-düzgün veri (mantis log-düzgün): kuramın varsayımı tam sağlanır
    lu = rng.choice([-1.0, 1.0], n) * np.exp2(rng.uniform(-4, 4, n))
    g = rng.standard_normal(n)
    g_aykiri = g.copy()
    g_aykiri[:10] = 60.0 * rng.choice([-1.0, 1.0], 10)
    c = np.abs(g).max()
    print(f"Gauss n={n}: amax/sigma = c = {c:.3f}; INT8 kuramı 10 log10(12*127^2/c^2) = "
          f"{10 * math.log10(12 * 127 ** 2 / c ** 2):.2f} dB")
    print(f"Gauss + 10 aykırı (±60): INT8 kuramı (c=60) = {10 * math.log10(12 * 127 ** 2 / 60 ** 2):.2f} dB")
    satirlar = [("log-düzgün [2^-4, 2^4]", lu), ("Gauss N(0,1)", g),
                ("Gauss + 10 aykırı (±60)", g_aykiri), ("ResNet-50 layer3.0.conv2 ağırlığı", agirlik_ornek)]
    print(f"{'tensör':36s} {'INT8 dB':>8s} {'E4M3 dB':>8s} {'E5M2 dB':>8s}  (tensör başına, amax ölçeği)")
    sonuc = {}
    for ad, x in satirlar:
        amax = np.abs(x).max()
        d = (sqnr_db(x, int_nicemle(x, 8, amax)), sqnr_db(x, fp8_olcekli(x, E4M3, amax)),
             sqnr_db(x, fp8_olcekli(x, E5M2, amax)))
        sonuc[ad] = d
        print(f"{ad:36s} {d[0]:8.2f} {d[1]:8.2f} {d[2]:8.2f}")
    # Ağırlıkta kanal başına INT8 (çıkış kanalı = ilk eksen)
    w = agirlik_ornek
    amax_k = np.abs(w).reshape(w.shape[0], -1).max(1).reshape(-1, *([1] * (w.ndim - 1)))
    kb8 = sqnr_db(w, int_nicemle(w, 8, amax_k))
    kbf = sqnr_db(w, fp8_olcekli(w, E4M3, amax_k))
    print(f"{'aynı ağırlık, kanal başına ölçek':36s} {kb8:8.2f} {kbf:8.2f}")
    # Kuramın varsayımı: her ikili basamakta m log-düzgün. Ölçek 1 iken [2^-4, 2^4] tam 8 basamaktır.
    lu4 = sqnr_db(lu, fp_yuvarla(lu, E4M3))
    lu5 = sqnr_db(lu, fp_yuvarla(lu, E5M2))
    print(f"log-düzgün, ölçek 1 (tam ikili basamaklar): E4M3 {lu4:.2f} dB, E5M2 {lu5:.2f} dB")
    esik("log-düzgün (ölçek 1) E4M3 SQNR ile kuram farkı (dB)", abs(lu4 - 10 * math.log10(12 * 64 * Em2)), 0.1, "<=")
    esik("log-düzgün (ölçek 1) E5M2 SQNR ile kuram farkı (dB)", abs(lu5 - 10 * math.log10(12 * 16 * Em2)), 0.1, "<=")
    esik("Gauss'ta INT8 SQNR ile kuram farkı (dB)",
         abs(sonuc["Gauss N(0,1)"][0] - 10 * math.log10(12 * 127 ** 2 / c ** 2)), 0.3, "<=")
    esik("aykırı değer INT8'i E4M3'ün altına iter (E4M3 - INT8, dB)",
         sonuc["Gauss + 10 aykırı (±60)"][1] - sonuc["Gauss + 10 aykırı (±60)"][0], 5.0, ">=")

    # Şekil: aynı amax ile mutlak ve göreli hata, |x| ekseninde
    amax = 1.0
    x = np.exp2(np.linspace(-12, 0, 20001))
    hi = np.abs(x - int_nicemle(x, 8, amax))
    hf = np.abs(x - fp8_olcekli(x, E4M3, amax))
    fig, eks = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, ya, yb, et in ((eks[0], hi, hf, "mutlak hata |x - x^|"),
                           (eks[1], hi / x, hf / x, "göreli hata |x - x^| / |x|")):
        ax.loglog(x, ya + 1e-12, lw=0.8, label="INT8 (s = 1/127)")
        ax.loglog(x, yb + 1e-12, lw=0.8, label="E4M3 (s = 1/448)")
        ax.set_xlabel("|x| (amax = 1)")
        ax.set_ylabel(et)
        ax.set_ylim(1e-6, 2)
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(loc="lower right" if ax is eks[0] else "upper right", fontsize=8)
    eks[0].axhline(0.5 / 127, color="C0", ls="--", lw=0.8)
    eks[1].axhline(2.0 ** -4, color="C1", ls="--", lw=0.8)
    eks[0].set_title("INT8: mutlak hata sabit sınırlı (s/2)")
    eks[1].set_title("E4M3: göreli hata sınırlı (2^-4), altnormal hariç")
    fig.tight_layout()
    fig.savefig(CIKTI / "0009_hata_dagilimi.png", dpi=130)
    plt.close(fig)
    print("Şekil: kod/cikti/0009_hata_dagilimi.png")


# ================================================================== 4. blok ölçekli 4 bit
def mxfp4(x, blok=32):
    """OCP MX: ortak ölçek X = 2^(floor(log2 amax) - emax_eleman), emax(E2M1) = 2; eleman E2M1."""
    x = x.reshape(-1, blok)
    amax = np.abs(x).max(1, keepdims=True)
    us = np.floor(np.log2(np.where(amax > 0, amax, 1.0))) - 2
    X = np.exp2(us)
    return (fp_yuvarla(x / X, E2M1) * X).ravel(), X.ravel()


def nvfp4(x, blok=16):
    """NVFP4: blok ölçeği E4M3 = FP8(amax_blok / 6 / s_t), tensör ölçeği s_t = amax / (6 * 448)."""
    s_t = np.abs(x).max() / (6.0 * 448.0)
    x = x.reshape(-1, blok)
    amax = np.abs(x).max(1, keepdims=True)
    s_b = fp_yuvarla(amax / 6.0 / s_t, E4M3) * s_t
    s_b = np.where(s_b > 0, s_b, 1.0)
    return (fp_yuvarla(x / s_b, E2M1) * s_b).ravel(), s_b.ravel()


def bolum4(agirlik_ornek):
    baslik("4. Blok ölçekli 4 bit: E2M1, MXFP4, NVFP4")
    izgara = np.unique(np.abs([fp_yuvarla(v, E2M1) for v in np.linspace(-8, 8, 4001)]))
    print("E2M1 pozitif değerler:", izgara.tolist())
    b = np.array([0.1, -0.4, 0.9, 2.5, -3.7, 0.05, 1.2, -0.7])
    mx, X = mxfp4(b, blok=8)
    nv, sb = nvfp4(b, blok=8)
    print(f"Elle örnek blok (8 eleman): {b.tolist()}")
    print(f"  MXFP4: X = {X[0]:g}; x/X = {np.round(b / X[0], 4).tolist()}")
    print(f"         E2M1 = {fp_yuvarla(b / X[0], E2M1).tolist()}; x^ = {mx.tolist()}; SQNR {sqnr_db(b, mx):.2f} dB")
    s_t = np.abs(b).max() / (6 * 448)
    print(f"  NVFP4: s_t = {s_t:.6g}; amax/6/s_t = {np.abs(b).max() / 6 / s_t:g}; "
          f"blok ölçeği = {sb[0]:g}; x/s = {np.round(b / sb[0], 4).tolist()}")
    print(f"         E2M1 = {fp_yuvarla(b / sb[0], E2M1).tolist()}; x^ = {nv.tolist()}; SQNR {sqnr_db(b, nv):.2f} dB")
    rng = np.random.default_rng(TOHUM)
    g = rng.standard_normal(2 ** 20)
    w = agirlik_ornek.ravel()
    w = w[: (w.size // 32) * 32]
    print(f"{'tensör':28s} {'INT4 tensör':>11s} {'INT4 blok32':>11s} {'MXFP4':>7s} {'NVFP4':>7s} {'E4M3 tensör':>11s}")
    for ad, x in (("Gauss N(0,1), 2^20", g), ("ResNet-50 layer3.0.conv2", w)):
        i4t = sqnr_db(x, int_nicemle(x, 4, np.abs(x).max()))
        xb = x.reshape(-1, 32)
        i4b = sqnr_db(x, int_nicemle(xb, 4, np.abs(xb).max(1, keepdims=True)).ravel())
        print(f"{ad:28s} {i4t:11.2f} {i4b:11.2f} {sqnr_db(x, mxfp4(x)[0]):7.2f} "
              f"{sqnr_db(x, nvfp4(x)[0]):7.2f} {sqnr_db(x, fp8_olcekli(x, E4M3, np.abs(x).max())):11.2f}")
    print("Eleman başına bit: MXFP4 4 + 8/32 = 4.25; NVFP4 4 + 8/16 = 4.5 (+ tensör başına 32 bit)")


# ================================================================== 5. ölçekleme
def bolum5():
    baslik("5. FP8'de ölçekleme")
    rng = np.random.default_rng(TOHUM)
    for sigma in (1e-2, 1e-5, 30.0):
        x = sigma * rng.standard_normal(200_000)
        amax = np.abs(x).max()
        olceksiz = fp_yuvarla(x, E4M3)
        olcekli = fp8_olcekli(x, E4M3, amax)
        sifir = np.mean(olceksiz == 0) * 100
        doy = np.mean(np.abs(x) > 448) * 100
        print(f"sigma={sigma:<6g} amax={amax:9.4g}: ölçeksiz SQNR {sqnr_db(x, olceksiz):7.2f} dB "
              f"(sıfıra düşen %{sifir:5.1f}, 448'i aşan %{doy:4.1f}); ölçekli SQNR {sqnr_db(x, olcekli):6.2f} dB")
    # Gecikmeli ölçekleme: ölçek önceki adımların amax geçmişinden (pencere 16)
    T, pencere = 80, 16
    sigma = 1.0 + 0.01 * np.arange(T)
    sigma[50] = 4.0                                  # tek adımlık sıçrama
    gecmis = []
    kayit = {"guncel": [], "gecikmeli": [], "doygun": [], "amax": [], "olcek_amax": []}
    for t in range(T):
        x = sigma[t] * rng.standard_normal(100_000)
        amax = np.abs(x).max()
        kayit["guncel"].append(sqnr_db(x, fp8_olcekli(x, E4M3, amax)))
        a_gec = max(gecmis) if gecmis else amax      # ilk adımda geçmiş yok: güncel amax
        kayit["gecikmeli"].append(sqnr_db(x, fp8_olcekli(x, E4M3, a_gec)))
        kayit["doygun"].append(np.mean(np.abs(x) > a_gec) * 100)
        kayit["amax"].append(amax)
        kayit["olcek_amax"].append(a_gec)
        gecmis = (gecmis + [amax])[-pencere:]
    g, d = np.array(kayit["guncel"]), np.array(kayit["gecikmeli"])
    print(f"Gecikmeli ölçekleme (pencere {pencere}, {T} adım):")
    print(f"  sıçrama dışı ortalama SQNR: güncel {np.delete(g, 50).mean():.2f} dB, gecikmeli {np.delete(d, 50).mean():.2f} dB")
    print(f"  sıçrama adımı (t=50): amax {kayit['amax'][50]:.2f}, ölçeğin amax'ı {kayit['olcek_amax'][50]:.2f}, "
          f"doyan değer %{kayit['doygun'][50]:.2f}, SQNR güncel {g[50]:.2f} dB, gecikmeli {d[50]:.2f} dB")
    print(f"  sıçramadan sonra (t=51..66) ölçek amax'ı {kayit['olcek_amax'][51]:.2f}; "
          f"o adımlarda ortalama SQNR gecikmeli {d[51:67].mean():.2f} dB")
    print(f"  pencere dolunca (t=67) ölçek amax'ı {kayit['olcek_amax'][67]:.2f}, SQNR {d[67]:.2f} dB")
    fig, eks = plt.subplots(1, 2, figsize=(11, 3.6))
    eks[0].plot(kayit["amax"], label="adımın amax'ı")
    eks[0].plot(kayit["olcek_amax"], label="gecikmeli ölçeğin amax'ı (geçmiş 16)")
    eks[0].set_xlabel("adım")
    eks[0].set_ylabel("amax")
    eks[0].legend(fontsize=8)
    eks[1].plot(g, label="güncel ölçek")
    eks[1].plot(d, label="gecikmeli ölçek")
    eks[1].set_xlabel("adım")
    eks[1].set_ylabel("SQNR (dB)")
    eks[1].legend(fontsize=8)
    for ax in eks:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(CIKTI / "0009_gecikmeli_olcek.png", dpi=130)
    plt.close(fig)
    print("Şekil: kod/cikti/0009_gecikmeli_olcek.png")


# ================================================================== 6. FP16 taşması
def bolum6():
    baslik("6. FP16 taşması: softmax öncesi büyük logit")
    print(f"FP16 en büyük {torch.finfo(torch.float16).max:g}; ln(65504) = {math.log(65504):.4f}")
    z = torch.tensor([12.0, 10.0, 3.0], device=CIHAZ)
    zh = z.half()
    elle = torch.exp(zh) / torch.exp(zh).sum()
    print("(a) logit [12, 10, 3], elle softmax FP16: exp =", torch.exp(zh).tolist(), "-> p =", elle.tolist())
    kayik = torch.exp(zh - zh.max())
    print("    max çıkararak FP16:", (kayik / kayik.sum()).tolist())
    print("    F.softmax FP16    :", F.softmax(zh, dim=0).tolist())
    print("    FP32 başvuru      :", F.softmax(z, dim=0).tolist())
    torch.manual_seed(TOHUM)
    d = 2048
    h = torch.full((4, d), 6.0, device=CIHAZ)
    W = torch.zeros(3, d, device=CIHAZ)
    W[0] = 6.0
    W[1] = 5.9
    W[2] = 1.0
    l32 = h @ W.t()
    l16 = h.half() @ W.half().t()
    print(f"(b) d={d}, h=6, w0=6: logit FP32 = {l32[0].tolist()}")
    print(f"    logit FP16 = {l16[0].tolist()}  (36*2048 = 73728 > 65504)")
    print(f"    F.softmax(FP16 logit) = {F.softmax(l16, dim=1)[0].tolist()}")
    print(f"    çözüm 1, son katman FP32: {F.softmax(l32, dim=1)[0].tolist()}")
    l16s = (h.half() / math.sqrt(d)) @ W.half().t()
    print(f"    çözüm 2, girdiyi 1/sqrt(d) ile ölçekle (FP16): logit {l16s[0].tolist()}; "
          f"softmax {F.softmax(l16s.float() * math.sqrt(d), dim=1)[0].tolist()}")
    with torch.autocast("cuda", dtype=torch.float16):
        la = h @ W.t()
        pa = F.softmax(la, dim=1)
    print(f"    autocast: logit dtype {la.dtype}, değer {la[0].tolist()}; softmax dtype {pa.dtype}")
    esik("çözüm 1'de NaN sayısı", int(torch.isnan(F.softmax(l32, dim=1)).sum()), 0, "<=")


# ================================================================== 7. SQNR ile kosinüs
def bolum7():
    baslik("7. SQNR ile kosinüs benzerliği: 1 - cos ≈ 1 / (2 SNR)")
    rng = np.random.default_rng(TOHUM)
    x = rng.standard_normal(100_000)
    for db in (20, 30, 40):
        snr = 10 ** (db / 10)
        e = rng.standard_normal(x.size) * np.sqrt(np.sum(x ** 2) / x.size / snr)
        cs = kosinus(x, x + e)
        print(f"SNR {db} dB: ölçülen 1-cos = {1 - cs:.3e}; 1/sqrt(1+1/SNR) formülü {1 - 1 / math.sqrt(1 + 1 / snr):.3e}; "
              f"1/(2 SNR) = {1 / (2 * snr):.3e}")


# ================================================================== 8. ResNet-50, CIFAR-10
def cifar_yukle():
    def oku(ad):
        with open(CIFAR / ad, "rb") as f:
            d = pickle.load(f, encoding="bytes")
        return (np.asarray(d[b"data"], dtype=np.uint8).reshape(-1, 3, 32, 32),
                np.asarray(d[b"labels"], dtype=np.int64))
    parcalar = [oku(f"data_batch_{i}") for i in range(1, 6)]
    xe = np.concatenate([p[0] for p in parcalar])
    ye = np.concatenate([p[1] for p in parcalar])
    xt, yt = oku("test_batch")
    return torch.from_numpy(xe), torch.from_numpy(ye), torch.from_numpy(xt), torch.from_numpy(yt)


ORT = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
SS = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
BOYUT = 128


def hazirla(x_u8, egitim=False):
    """uint8 32x32 -> float, (artırma), 128x128'e çift doğrusal büyütme, ImageNet normali."""
    x = x_u8.to(CIHAZ, non_blocking=True).float() / 255.0
    if egitim:
        x = F.pad(x, (4, 4, 4, 4), mode="reflect")
        i, j = np.random.randint(0, 9, 2)
        x = x[:, :, i:i + 32, j:j + 32]
        if np.random.rand() < 0.5:
            x = x.flip(3)
    x = F.interpolate(x, size=BOYUT, mode="bilinear", align_corners=False)
    return (x - ORT.to(CIHAZ)) / SS.to(CIHAZ)


def ince_ayar(xe, ye):
    torch.manual_seed(TOHUM)
    np.random.seed(TOHUM)
    m = torchvision.models.resnet50(weights="IMAGENET1K_V1")
    m.fc = nn.Linear(m.fc.in_features, 10)
    m = m.to(CIHAZ).to(memory_format=torch.channels_last)
    epoch, B = 2, 64
    adim_say = epoch * (len(xe) // B)
    opt = torch.optim.SGD(m.parameters(), lr=0.01, momentum=0.9, weight_decay=5e-4, nesterov=True)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=0.01, total_steps=adim_say, pct_start=0.15)
    torch.backends.cuda.matmul.allow_tf32 = True     # yalnız eğitimde
    torch.backends.cudnn.allow_tf32 = True
    m.train()
    t0 = time.time()
    for ep in range(epoch):
        sira = torch.randperm(len(xe))
        top, say = 0.0, 0
        for k in range(len(xe) // B):
            idx = sira[k * B:(k + 1) * B]
            x = hazirla(xe[idx], egitim=True).contiguous(memory_format=torch.channels_last)
            y = ye[idx].to(CIHAZ)
            kayip = F.cross_entropy(m(x), y)
            opt.zero_grad(set_to_none=True)
            kayip.backward()
            opt.step()
            plan.step()
            top += kayip.item()
            say += 1
        print(f"  epoch {ep + 1}: ortalama eğitim kaybı {top / say:.4f}, geçen {time.time() - t0:.0f} s")
    torch.backends.cuda.matmul.allow_tf32 = False    # değerlendirme saf FP32
    torch.backends.cudnn.allow_tf32 = False
    return m.eval().to(memory_format=torch.contiguous_format)


def gemm_katmanlari(m):
    return [(ad, k) for ad, k in m.named_modules() if isinstance(k, (nn.Conv2d, nn.Linear))]


@torch.no_grad()
def kalibre_et(m, xe, n=1024, B=128):
    """Her GEMM katmanının girdisindeki en büyük mutlak değer (max kalibrasyonu)."""
    amax = {}
    kancalar = []
    for ad, k in gemm_katmanlari(m):
        def kanca(mod, girdi, ad=ad):
            a = girdi[0].abs().max().item()
            amax[ad] = max(amax.get(ad, 0.0), a)
        kancalar.append(k.register_forward_pre_hook(kanca))
    for i in range(0, n, B):
        m(hazirla(xe[i:i + B]))
    for h in kancalar:
        h.remove()
    return amax


def t_int8(x, s):
    return torch.clamp(torch.round(x / s), -127, 127) * s


def t_fp8(x, s, dt):
    return (x / s).to(dt).float() * s


def nicemle_kur(m, amax, tur, katmanlar=None):
    """Benzetimli W8A8: GEMM girdisi tensör başına, ağırlık çıkış kanalı başına; hesap FP32.

    tur: 'int8', 'e4m3', 'e5m2', 'e4m3_olceksiz'. katmanlar: yalnız bu adlar (None: hepsi).
    Geri dönüş: eski ağırlıklar ve kancalar (geri_al için).
    """
    eski, kancalar = {}, []
    for ad, k in gemm_katmanlari(m):
        if katmanlar is not None and ad not in katmanlar:
            continue
        w = k.weight.data
        wa = w.abs().reshape(w.shape[0], -1).amax(1).clamp_min(1e-12).view(-1, *([1] * (w.dim() - 1)))
        if tur == "int8":
            fw = lambda t, s: t_int8(t, s)
            sw, sa = wa / 127, amax[ad] / 127
        elif tur in ("e4m3", "e5m2"):
            dt = torch.float8_e4m3fn if tur == "e4m3" else torch.float8_e5m2
            mx = 448.0 if tur == "e4m3" else 57344.0
            fw = lambda t, s, dt=dt: t_fp8(t, s, dt)
            sw, sa = wa / mx, amax[ad] / mx
        elif tur == "e4m3_olceksiz":
            fw = lambda t, s: t_fp8(t, s, torch.float8_e4m3fn)
            sw, sa = torch.ones_like(wa), 1.0
        else:
            raise ValueError(tur)
        eski[ad] = w.clone()
        k.weight.data = fw(w, sw)

        def kanca(mod, girdi, fw=fw, sa=sa):
            return (fw(girdi[0], sa),)
        kancalar.append(k.register_forward_pre_hook(kanca))
    return eski, kancalar


def geri_al(m, eski, kancalar):
    for h in kancalar:
        h.remove()
    moduller = dict(m.named_modules())
    for ad, w in eski.items():
        moduller[ad].weight.data = w


@torch.no_grad()
def logit_topla(m, xt, dtype=torch.float32, B=250):
    cikis = []
    for i in range(0, len(xt), B):
        x = hazirla(xt[i:i + B]).to(dtype)
        cikis.append(m(x).float().cpu())
    return torch.cat(cikis)


def bolum8(xe, ye, xt, yt):
    baslik("8. ResNet-50: FP32, FP16, BF16 ve benzetimli W8A8 (CIFAR-10 test, 10 000 görüntü)")
    print("Yöntem: torchvision resnet50 IMAGENET1K_V1 ağırlıkları; fc 10 sınıfa değiştirildi;")
    print("CIFAR-10 eğitim kümesinde 2 epoch ince ayar (32 -> 128 piksel büyütme, SGD, OneCycle).")
    m = ince_ayar(xe, ye)
    print(f"Tepe GPU belleği (ince ayar): {torch.cuda.max_memory_allocated() / 2 ** 20:.0f} MiB")
    torch.cuda.reset_peak_memory_stats()
    ref = logit_topla(m, xt)
    top1_ref = (ref.argmax(1) == yt).float().mean().item() * 100
    print(f"FP32 top-1: %{top1_ref:.2f}")
    amax = kalibre_et(m, xe)
    print(f"Kalibrasyon: {len(amax)} GEMM katmanı, 1024 eğitim görüntüsü, max yöntemi")
    sonuclar = {}

    def raporla(ad, out):
        top1 = (out.argmax(1) == yt).float().mean().item() * 100
        uyus = (out.argmax(1) == ref.argmax(1)).float().mean().item() * 100
        cs = F.cosine_similarity(out.double(), ref.double(), dim=1)
        sq = sqnr_db(ref.numpy(), out.numpy())
        nan = int(torch.isnan(out).sum())
        sonuclar[ad] = (top1, uyus, cs.mean().item(), cs.min().item(), sq)
        print(f"{ad:22s} top-1 %{top1:6.2f}  Δ {top1 - top1_ref:+6.2f}  FP32 ile uyuşma %{uyus:6.2f}  "
              f"cos ort {cs.mean().item():.6f} min {cs.min().item():.6f}  SQNR {sq:6.2f} dB  NaN {nan}")

    raporla("FP32 (başvuru)", ref)
    m16 = torchvision.models.resnet50(num_classes=10).to(CIHAZ)
    m16.load_state_dict(m.state_dict())
    raporla("FP16 (model.half)", logit_topla(m16.half().eval(), xt, torch.float16))
    mb = torchvision.models.resnet50(num_classes=10).to(CIHAZ)
    mb.load_state_dict(m.state_dict())
    raporla("BF16 (model.bfloat16)", logit_topla(mb.bfloat16().eval(), xt, torch.bfloat16))
    del m16, mb
    for tur, ad in (("int8", "W8A8 INT8 (benzetim)"), ("e4m3", "W8A8 E4M3 (benzetim)"),
                    ("e5m2", "W8A8 E5M2 (benzetim)"), ("e4m3_olceksiz", "E4M3 ölçeksiz")):
        eski, k = nicemle_kur(m, amax, tur)
        raporla(ad, logit_topla(m, xt))
        geri_al(m, eski, k)
    esik("FP16 kosinüs ortalaması", sonuclar["FP16 (model.half)"][2], 0.9999, ">=")
    esik("BF16 kosinüs ortalaması", sonuclar["BF16 (model.bfloat16)"][2], 0.999, ">=")
    esik("FP16 top-1 kaybı (puan)", top1_ref - sonuclar["FP16 (model.half)"][0], 0.1, "<=")
    esik("E4M3 top-1 kaybı (puan)", top1_ref - sonuclar["W8A8 E4M3 (benzetim)"][0], 1.0, "<=")
    print(f"Tepe GPU belleği (değerlendirme): {torch.cuda.max_memory_allocated() / 2 ** 20:.0f} MiB")
    return m, amax


# ================================================================== 9. katman başına birikim
def bolum9(m, amax, xt):
    baslik("9. Katman başına hata birikimi")
    x_alt = xt[:500]
    bloklar = [f"layer{i}.{j}" for i, n in zip(range(1, 5), (3, 4, 6, 3)) for j in range(n)] + ["fc"]
    moduller = dict(m.named_modules())

    @torch.no_grad()
    def blok_cikislari():
        kayit = {b: [] for b in bloklar}
        kancalar = [moduller[b].register_forward_hook(
            lambda mod, gi, ci, b=b: kayit[b].append(ci.float().cpu())) for b in bloklar]
        for i in range(0, len(x_alt), 250):
            m(hazirla(x_alt[i:i + 250]))
        for h in kancalar:
            h.remove()
        return {b: torch.cat(v).numpy() for b, v in kayit.items()}

    ref = blok_cikislari()
    egriler = {}
    for tur in ("int8", "e4m3"):
        eski, k = nicemle_kur(m, amax, tur)
        q = blok_cikislari()
        geri_al(m, eski, k)
        egriler[tur] = [sqnr_db(ref[b], q[b]) for b in bloklar]
        print(f"{tur}: blok çıkışı SQNR (dB):", " ".join(f"{v:.1f}" for v in egriler[tur]))

    # Tek katman nicemleme: yalnız katman l nicemlenince logit SQNR'ı; ters SNR'lar toplanır
    ref_logit = ref["fc"]
    katmanlar = [ad for ad, _ in gemm_katmanlari(m)]
    ongoru = {}
    for tur in ("int8", "e4m3"):
        ters_top = 0.0
        tekler = []
        for ad in katmanlar:
            eski, k = nicemle_kur(m, amax, tur, katmanlar={ad})
            with torch.no_grad():
                out = torch.cat([m(hazirla(x_alt[i:i + 250])).float().cpu()
                                 for i in range(0, len(x_alt), 250)]).numpy()
            geri_al(m, eski, k)
            s = sqnr_db(ref_logit, out)
            tekler.append(s)
            ters_top += 10 ** (-s / 10)
        ongoru[tur] = -10 * math.log10(ters_top)
        en_kotu = np.argsort(tekler)[:3]
        print(f"{tur}: {len(katmanlar)} katman tek tek; en duyarlı 3: "
              + ", ".join(f"{katmanlar[i]} ({tekler[i]:.1f} dB)" for i in en_kotu))
        print(f"{tur}: öngörü -10 log10(Σ 10^(-SQNR_l/10)) = {ongoru[tur]:.2f} dB; "
              f"ölçülen (hepsi birlikte) = {egriler[tur][-1]:.2f} dB; fark {egriler[tur][-1] - ongoru[tur]:+.2f} dB")
        esik(f"{tur} öngörü ile ölçüm farkı (dB, mutlak)", abs(egriler[tur][-1] - ongoru[tur]), 3.0, "<=")
    fig, ax = plt.subplots(figsize=(10, 3.8))
    for tur, et in (("int8", "W8A8 INT8"), ("e4m3", "W8A8 E4M3")):
        ax.plot(range(len(bloklar)), egriler[tur], marker="o", ms=3, label=et)
        ax.axhline(ongoru[tur], ls="--", lw=0.8, color="C0" if tur == "int8" else "C1",
                   label=f"{et}: tek katman toplamından öngörü (logit)")
    ax.set_xticks(range(len(bloklar)))
    ax.set_xticklabels([b.replace("layer", "L") for b in bloklar], rotation=60, fontsize=7)
    ax.set_ylabel("SQNR (dB), FP32'ye göre")
    ax.set_xlabel("blok çıkışı (derinlik →)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(CIKTI / "0009_katman_birikimi.png", dpi=130)
    plt.close(fig)
    print("Şekil: kod/cikti/0009_katman_birikimi.png")


# ================================================================== 10. donanım
def bolum10():
    baslik("10. Bu GPU'da gerçek FP8 matris çarpımı")
    torch.manual_seed(TOHUM)
    Mb, K, N = 256, 1024, 512
    a = torch.randn(Mb, K, device=CIHAZ)
    b = torch.randn(N, K, device=CIHAZ)
    sa = (a.abs().max() / 448).reshape(())
    sb = (b.abs().max() / 448).reshape(())
    a8 = (a / sa).to(torch.float8_e4m3fn)
    b8 = (b / sb).to(torch.float8_e4m3fn)
    try:
        c = torch._scaled_mm(a8, b8.t(), scale_a=sa.float(), scale_b=sb.float(), out_dtype=torch.float32)
    except Exception as hata:                       # sürüm ya da donanım desteklemezse
        print("torch._scaled_mm çalışmadı:", type(hata).__name__, str(hata)[:200])
        return
    benzetim = (a8.float() * sa) @ (b8.float() * sb).t()
    gercek = a @ b.t()
    gfark = ((c - benzetim).abs().max() / benzetim.abs().max()).item()
    print(f"_scaled_mm E4M3 x E4M3 -> FP32, şekil {tuple(c.shape)}")
    print(f"  benzetimle en büyük göreli fark: {gfark:.3e}")
    print(f"  FP32 gerçek çarpıma göre SQNR: donanım {sqnr_db(gercek.cpu().numpy(), c.cpu().numpy()):.2f} dB, "
          f"benzetim {sqnr_db(gercek.cpu().numpy(), benzetim.cpu().numpy()):.2f} dB")
    esik("donanım FP8 GEMM ile benzetim farkı (göreli)", gfark, 1e-4, "<=")


def main():
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    CIKTI.mkdir(exist_ok=True)
    t0 = time.time()
    bolum1()
    bolum2()
    w = torchvision.models.resnet50(weights="IMAGENET1K_V1").layer3[0].conv2.weight.detach().numpy().astype(np.float64)
    bolum3(w)
    bolum4(w)
    bolum5()
    bolum6()
    bolum7()
    xe, ye, xt, yt = cifar_yukle()
    m, amax = bolum8(xe, ye, xt, yt)
    bolum9(m, amax, xt)
    bolum10()
    print(f"\nToplam süre {time.time() - t0:.0f} s; tepe GPU belleği {torch.cuda.max_memory_allocated() / 2 ** 20:.0f} MiB "
          f"(son sıfırlamadan beri)")


if __name__ == "__main__":
    main()
