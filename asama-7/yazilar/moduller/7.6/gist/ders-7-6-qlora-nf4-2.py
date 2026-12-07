"""Ders 0020 — QLoRA: NF4 ve 4-bit adaptör eğitimi.

Bölüm A (sıfırdan, NumPy/PyTorch): A1 NF4 kod tablosunu normal dağılımın nicelikleriyle kur, bitsandbytes ve
makalenin Ek E tablosuyla karşılaştır; A2 blok absmax nicemleme hatası (NF4, FP4, int4), blok boyu ve aykırı değer;
A3 gerçek Qwen ağırlıklarında normallik denetimi ve gerçek ağırlıkta hata; A4 çift nicemleme ve bellek bütçesi;
A5 ileri/geri geçiş: açma (dequantize), gradyan, kendi QLoRA katmanımız ve PEFT.
Bölüm B (Qwen2.5-0.5B-Instruct): B1 sahte nicemleme ile bf16/NF4/FP4/int4 doğrulama kaybı ve gerçek bitsandbytes;
B2 TinyShakespeare üzerinde bf16 LoRA ve QLoRA (adamw ve sayfalı adamw) eğitimi, bellek ve süre.

Çalıştırma (GPU kapısıyla, depo kökünden):
  python araclar/gpu_calistir.py asama-7/.venv-gpu/Scripts/python.exe -X utf8 asama-7/kod/0020_qlora.py > asama-7/kod/cikti/0020_cikti.txt
Tohum sabit; tek çalıştırma < 10 dk; tepe GPU belleği < 6 GiB.
"""
import gc
import math
import os
import platform
import sys
import time
from fractions import Fraction
from pathlib import Path
from statistics import NormalDist

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import matplotlib
import numpy as np
import torch
import torch.nn as nn

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

KOD = Path(__file__).resolve().parent
CIKTI = KOD / "cikti"
VERI = KOD.parent / "veri" / "tinyshakespeare.txt"
AYGIT = "cuda" if torch.cuda.is_available() else "cpu"
QWEN = "Qwen/Qwen2.5-0.5B-Instruct"
ND = NormalDist()
TOHUM = 20
HEDEFLER = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

# Makale Ek E: NF4 değerleri (arXiv 2305.14314, "NormalFloat 4-bit data type")
NF4_MAKALE = [-1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453, -0.28444138169288635,
              -0.18477343022823334, -0.09105003625154495, 0.0, 0.07958029955625534, 0.16093020141124725,
              0.24611230194568634, 0.33791524171829224, 0.44070982933044434, 0.5626170039176941,
              0.7229568362236023, 1.0]


ZIRVE = [0.0]                                                                    # süreç boyunca en yüksek ayrılan GPU belleği (GiB)


def temizle():
    """Döngüsel başvurulu modelleri topla, önbelleği boşalt; önce tepe değeri kaydet."""
    gc.collect()
    if AYGIT == "cuda":
        torch.cuda.synchronize()
        ZIRVE[0] = max(ZIRVE[0], torch.cuda.max_memory_allocated() / 2**30)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def baslik(s):
    print(f"\n=== {s} ===")


def gozlem(ad, kosul, ayrinti=""):
    """Deneysel sonuç: betiği durdurmaz; beklenen sonucun çıkıp çıkmadığını yazar."""
    print(f"gözlem, {ad}{': ' + ayrinti if ayrinti else ''}: {'evet' if kosul else 'hayır'}")


def kontrol(ad, kosul, ayrinti=""):
    print(f"{ad}{': ' + ayrinti if ayrinti else ''} {'GEÇTİ' if kosul else 'KALDI'}")
    assert kosul, ad


# ================================================================ A0. Elle örnek
def a0_elle(nf4, ofset):
    baslik("A0. Elle örnek: tek bir 8'lik blok, NF4 ve int4; sonra c2 sabitlerinin nicemlemesi")
    # (a) pozitif düzeyler: j = 1..7 için p = 0.5 + (ofset - 0.5) j / 8; düzey = Q(p) / Q(ofset); j = 8 düzeyi 1
    sig = ND.inv_cdf(ofset)
    print(f"Q(ofset) = Q({ofset:.7f}) = {sig:.5f}")
    for j in (1, 2, 7):
        p = 0.5 + (ofset - 0.5) * j / 8
        q = ND.inv_cdf(p)
        print(f"  j={j}: p = 0.5 + {ofset - 0.5:.7f} * {j}/8 = {p:.6f}; Q(p) = {q:.5f}; Q(p)/Q(ofset) = {q / sig:.4f}")
    print(f"  tablo: {nf4[8]:+.4f} (j=1), {nf4[9]:+.4f} (j=2), {nf4[14]:+.4f} (j=7); j=8 için p = 0.5 + 0.4677 = ofset, düzey 1")
    kontrol("elle j=1, 2, 7 düzeyleri tablodakiyle aynı", all(abs(ND.inv_cdf(0.5 + (ofset - 0.5) * j / 8) / sig - nf4[7 + j]) < 1e-12 for j in (1, 2, 7)))
    # (b) 8'lik blok
    w = np.array([0.12, -0.05, 0.30, -0.41, 0.02, 0.18, -0.26, 0.07])
    am = np.abs(w).max()
    xn = w / am
    print(f"\nw = {w.tolist()}")
    print(f"absmax c = {am}; w / c = {np.round(xn, 4).tolist()}")
    for ad, kod in (("NF4", nf4), ("int4", int4_tablosu())):
        orta = (kod[1:] + kod[:-1]) / 2
        idx = np.searchsorted(orta, xn)
        xh = kod[idx] * am
        print(f"{ad}: indeks {idx.tolist()}, düzey {np.round(kod[idx], 4).tolist()}")
        print(f"     geri açılmış {np.round(xh, 4).tolist()}; hata {np.round(xh - w, 4).tolist()}; karesel hata toplamı {((xh - w) ** 2).sum():.6f}")
    # (c) c2 sabitlerinin nicemlemesi (dört blok)
    c2 = np.array([0.41, 0.35, 0.52, 0.30])
    ort = c2.mean()
    cm = c2 - ort
    c1 = np.abs(cm).max()
    qc = np.round(127 * cm / c1)
    geri = qc / 127 * c1 + ort
    print(f"\nc2 = {c2.tolist()}; ortalama {ort:.4f}; ortalaması çıkarılmış {np.round(cm, 4).tolist()}; c1 = {c1:.4f}")
    print(f"8-bit tamsayı {qc.astype(int).tolist()}; geri açılmış c2 {np.round(geri, 4).tolist()}; göreli hata {np.round(np.abs(geri - c2) / c2 * 100, 3).tolist()} %")
    kontrol("c2 geri açılımı en çok %0,5 hata", (np.abs(geri - c2) / c2).max() < 0.005)


# ================================================================ A1. NF4 kod tablosu
def nf4_tablosu(k=4, ofset=None):
    """k-bit NormalFloat (makale §3, denklem 4 ve asimetrik kurulum; bitsandbytes create_normal_map ile aynı kurgu).
    Pozitif yarıdan 2^(k-1) = 8, negatif yarıdan 2^(k-1) - 1 = 7 nicelik alınır; 0 eklenir (toplam 16).
    Her yarıda olasılık [ofset, 0.5) aralığında eşit aralıklı; uçlar +-1'e normalleştirilir."""
    if ofset is None:
        ofset = 0.5 * ((1 - 1 / (2 * (2**k - 1))) + (1 - 1 / (2 * 2**k)))     # = 0.9677083...
    n_poz, n_neg = 2 ** (k - 1), 2 ** (k - 1) - 1
    poz = [ND.inv_cdf(p) for p in np.linspace(ofset, 0.5, n_poz + 1)[:-1]]
    neg = [-ND.inv_cdf(p) for p in np.linspace(ofset, 0.5, n_neg + 1)[:-1]]
    v = np.array(sorted(poz + neg + [0.0]))
    return v / np.abs(v).max(), ofset


def int4_tablosu():
    return np.arange(-7, 8) / 7.0                                              # denklem (1) ile 127 yerine 7: 15 düzey


def fp4_tablosu():
    """E2M1: işaret, 2 bit üs, 1 bit mantis. Büyüklükler {0, .5, 1, 1.5, 2, 3, 4, 6}; 6'ya bölünerek [-1, 1]'e oturtulur."""
    b = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6]) / 6.0
    return np.unique(np.concatenate([-b, b]))                                  # +0 ve -0 aynı sayı: 15 düzey


def blok_nicemle(x, kod, blok=64):
    """x: 1-boyutlu tensör. Blok başına absmax (denklem 1), en yakın düzey. (indeksler, absmax) döner."""
    xb = x.reshape(-1, blok)
    am = xb.abs().amax(1, keepdim=True)
    xn = xb / am.clamp_min(1e-30)
    orta = (kod[1:] + kod[:-1]) / 2
    return torch.bucketize(xn.contiguous(), orta), am


def blok_ac(idx, am, kod):
    return (kod[idx] * am).reshape(-1)


def hata(x, kod, blok):
    idx, am = blok_nicemle(x, kod, blok)
    xh = blok_ac(idx, am, kod)
    return xh, idx


def a1_tablo():
    baslik("A1. NF4 kod tablosu: normal dağılımın nicelikleri (makale §3, denklem 4)")
    nf4, ofset = nf4_tablosu()
    print(f"ofset = 1/2 [(1 - 1/30) + (1 - 1/32)] = {ofset:.7f}; bitsandbytes sabiti 0.9677083")
    kontrol("ofset formülü bitsandbytes sabitiyle aynı (7 hane)", abs(ofset - 0.9677083) < 1e-7)
    print("NF4 (16 düzey), kendi kurgumuz:")
    print("  " + ", ".join(f"{v:+.4f}" for v in nf4))
    print(f"negatif düzey sayısı {int((nf4 < 0).sum())}, pozitif {int((nf4 > 0).sum())}, tam sıfır var: {bool((nf4 == 0).any())}")
    kontrol("16 düzey, 7 negatif + 0 + 8 pozitif, uçlar -1 ve +1",
            len(nf4) == 16 and (nf4 < 0).sum() == 7 and (nf4 > 0).sum() == 8 and nf4[0] == -1 and nf4[-1] == 1)
    fark_makale = np.abs(nf4 - np.array(NF4_MAKALE)).max()
    kontrol("makale Ek E tablosuyla en büyük mutlak fark < 1e-6", fark_makale < 1e-6, f"fark {fark_makale:.2e}")
    import bitsandbytes.functional as BF
    bnb = BF.get_4bit_type("nf4", device="cpu").double().numpy()
    fark_bnb = np.abs(nf4 - bnb).max()
    kontrol("bitsandbytes get_4bit_type('nf4') ile en büyük mutlak fark < 1e-6", fark_bnb < 1e-6, f"fark {fark_bnb:.2e}")

    # denklem (4): 16 düzey için 17 sınır gerekir; sınırlar j/16 (eşit olasılık). Uç sınırlar Q(0), Q(1) sonsuz: +-ofset niceliğiyle kırpılır.
    sinir = [-ND.inv_cdf(ofset)] + [ND.inv_cdf(j / 16) for j in range(1, 16)] + [ND.inv_cdf(ofset)]
    q = np.array([(sinir[i] + sinir[i + 1]) / 2 for i in range(16)])
    print(f"\nDenklem (4) simetrik kurgu (17 sınır, 16 orta nokta): sıfıra en yakın düzey +-{np.abs(q).min() / np.abs(q).max():.4f} (normalleşmiş); tam 0 yok")
    print(f"  çift sayıda simetrik düzeyin ortası boş kalır; asimetrik kurgu 7 negatif + 0 + 8 pozitif ile sıfırı ekler")
    kontrol("simetrik kurguda sıfır düzeyi yok", np.abs(q).min() > 1e-3)

    # bölme olasılıkları: N(0,1) altında her düzeyin kutusu (en yakın düzey)
    sig = ND.inv_cdf(ofset)                                                    # NF4'ün +-1'i N(0,1)'de +-sig'e denk
    kenar = (nf4[1:] + nf4[:-1]) / 2 * sig
    cdf = [0.0] + [ND.cdf(e) for e in kenar] + [1.0]
    p = np.diff(cdf)
    print(f"\nN(0,1)'de, düzeyler +-{sig:.4f} sigma'ya yerleşince (NF4 +-1 = +-{sig:.4f}) kutu olasılıkları:")
    print("  " + ", ".join(f"{v:.4f}" for v in p))
    print(f"  en küçük {p.min():.4f}, en büyük {p.max():.4f}, ideal 1/16 = {1/16:.4f}; entropi {-(p*np.log2(p)).sum():.4f} bit (ideal 4)")
    i4 = int4_tablosu()
    kenar4 = (i4[1:] + i4[:-1]) / 2 * sig
    cdf4 = [0.0] + [ND.cdf(e) for e in kenar4] + [1.0]
    p4 = np.diff(cdf4)
    print(f"int4 ({len(i4)} düzey, aynı genişlik): en küçük {p4.min():.4f}, en büyük {p4.max():.4f}, entropi {-(p4*np.log2(p4)).sum():.4f} bit")
    kontrol("NF4 kutuları int4 kutularından daha dengeli (entropi daha yüksek)", -(p * np.log2(p)).sum() > -(p4 * np.log2(p4)).sum())
    return nf4, sig, p


# ================================================================ A2. Blok absmax hatası
def a2_hata(nf4):
    baslik("A2. Blok absmax nicemleme hatası: NF4, FP4 (E2M1), int4 (N(0,1) verisi, 4 194 304 sayı)")
    rng = np.random.default_rng(TOHUM)
    x = torch.tensor(rng.standard_normal(2**22), dtype=torch.float64)
    kodlar = {"NF4": torch.tensor(nf4), "FP4": torch.tensor(fp4_tablosu()), "int4": torch.tensor(int4_tablosu())}
    bloklar = [32, 64, 128, 256, 1024, 4096, 2**22]
    tablo = {ad: [] for ad in kodlar}
    print("RMSE (sigma birimi; sigma = 1) blok boyuna göre:")
    print(f"{'blok':>9} " + " ".join(f"{ad:>8}" for ad in kodlar))
    for b in bloklar:
        satir = []
        for ad, kod in kodlar.items():
            xh, _ = hata(x, kod, b)
            e = (x - xh).pow(2).mean().sqrt().item()
            tablo[ad].append(e)
            satir.append(e)
        print(f"{b:>9} " + " ".join(f"{e:8.4f}" for e in satir))
    i64 = bloklar.index(64)
    print(f"\nblok 64: NF4 / int4 RMSE oranı {tablo['NF4'][i64] / tablo['int4'][i64]:.3f}; NF4 / FP4 {tablo['NF4'][i64] / tablo['FP4'][i64]:.3f}")
    kontrol("blok 64'te NF4 hatası FP4 ve int4'ten küçük", tablo["NF4"][i64] < tablo["FP4"][i64] and tablo["NF4"][i64] < tablo["int4"][i64])
    kontrol("blok küçüldükçe hata azalır (NF4: 32 < 64 < 4096)", tablo["NF4"][0] < tablo["NF4"][1] < tablo["NF4"][5])

    # blok 64'te ortalama absmax ve Lloyd-Max (k-means) düzeyleri
    _, am = blok_nicemle(x, kodlar["NF4"], 64)
    print(f"\nblok 64'te ortalama absmax = {am.mean().item():.3f} sigma; NF4'ün +-1'i N(0,1)'de +-1,848 sigma'ya denk")
    xn = (x.reshape(-1, 64) / am).reshape(-1)
    lv = kodlar["NF4"].clone()
    for _ in range(60):
        idx = torch.bucketize(xn, (lv[1:] + lv[:-1]) / 2)
        c = torch.bincount(idx, minlength=16).double()
        lv = torch.bincount(idx, weights=xn, minlength=16) / c.clamp_min(1)
    idx = torch.bucketize(xn.reshape(-1, 64), (lv[1:] + lv[:-1]) / 2)
    e_lm = (x.reshape(-1, 64) - lv[idx] * am).pow(2).mean().sqrt().item()
    print(f"Lloyd-Max (blok 64'te normalleşmiş veriye k-means, 16 düzey, 60 yineleme) RMSE {e_lm:.4f}; NF4 {tablo['NF4'][i64]:.4f}")
    print(f"  Lloyd-Max düzeyleri: " + ", ".join(f"{v:+.3f}" for v in lv.tolist()))

    # kod kullanımı (entropi), blok 64
    print("\nBlok 64'te düzey kullanım entropisi (bit; 16 düzeyde en çok 4):")
    kul = {}
    for ad, kod in kodlar.items():
        _, idx = hata(x, kod, 64)
        c = torch.bincount(idx.reshape(-1), minlength=len(kod)).double()
        pr = c / c.sum()
        ent = -(pr[pr > 0] * pr[pr > 0].log2()).sum().item()
        kul[ad] = pr.numpy()
        print(f"  {ad:5s} entropi {ent:.4f} bit; en az kullanılan düzey {pr.min().item():.4f}, en çok {pr.max().item():.4f}")
    # aykırı değer
    print("\nAykırı değer: tek sayıyı 40 sigma yap; diğer sayıların RMSE'si (blok boyuna göre)")
    xo = x.clone()
    xo[0] = 40.0
    ay = {}
    for ad in ("NF4", "int4"):
        for b in (64, 2**22):
            xh, _ = hata(xo, kodlar[ad], b)
            e = (x[1:] - xh[1:]).pow(2).mean().sqrt().item()
            ay[(ad, b)] = e
            print(f"  {ad:5s} blok {b:>8}: {e:.4f}")
    kontrol("tek aykırı değer, tüm tensör tek blokken hatayı 5 kattan fazla büyütür; blok 64'te ihmal edilir",
            ay[("NF4", 2**22)] > 5 * ay[("NF4", 64)] and ay[("NF4", 64)] < 1.01 * tablo["NF4"][i64])
    return bloklar, tablo, kul, kodlar


# ================================================================ A3. Gerçek ağırlıklarda normallik
def qwen_agirliklari():
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(QWEN, dtype=torch.float32)
    return m


def a3_normallik(nf4):
    from scipy import stats
    baslik("A3. Gerçek ağırlıklar yaklaşık normal mi? Qwen2.5-0.5B-Instruct (Shapiro-Wilk, basıklık, nicemleme hatası)")
    m = qwen_agirliklari()
    secim = [("layers.0.self_attn.q_proj", 0), ("layers.0.mlp.down_proj", 0), ("layers.11.self_attn.o_proj", 11),
             ("layers.11.mlp.gate_proj", 11), ("layers.23.self_attn.k_proj", 23), ("layers.23.mlp.up_proj", 23)]
    mods = dict(m.model.named_modules())
    kodlar = {"NF4": torch.tensor(nf4, dtype=torch.float32), "FP4": torch.tensor(fp4_tablosu(), dtype=torch.float32),
              "int4": torch.tensor(int4_tablosu(), dtype=torch.float32)}
    rng = np.random.default_rng(TOHUM)
    print(f"{'matris':32s} {'std':>8} {'ort.':>9} {'basıklık':>9} {'|z|>3 (%)':>10} {'SW W':>7} {'SW p':>9}   RMSE/std: NF4  FP4  int4   satır red %")
    satirlar, ornek_w = [], None
    for ad, _ in secim:
        W = mods[ad].weight.detach()
        w = W.reshape(-1)
        sd = w.std().item()
        z = (w / sd).numpy().astype(np.float64)
        kurt = stats.kurtosis(z)                                               # fazlalık basıklığı (normalde 0)
        a3 = float((np.abs(z) > 3).mean()) * 100                               # normalde 0.27
        sw = stats.shapiro(rng.choice(z, 5000, replace=False))
        Wn = W.numpy().astype(np.float64)
        red = np.mean([stats.shapiro(Wn[i]).pvalue < 0.05 for i in range(Wn.shape[0])]) * 100   # makale Ek F: çıkış birimi başına
        r = {}
        for k_ad, kod in kodlar.items():
            xh, _ = hata(w.contiguous(), kod, 64)
            r[k_ad] = ((w - xh).pow(2).mean().sqrt() / sd).item()
        print(f"{ad:32s} {sd:8.4f} {w.mean().item():9.1e} {kurt:9.2f} {a3:10.3f} {sw.statistic:7.4f} {sw.pvalue:9.1e}   {r['NF4']:.4f} {r['FP4']:.4f} {r['int4']:.4f}   {red:5.1f}")
        satirlar.append((ad, kurt, a3, sw.statistic, sw.pvalue, r, red))
        if ornek_w is None:
            ornek_w = z
    gozlem("hepsinde NF4 hatası int4'ten küçük", all(s[5]["NF4"] < s[5]["int4"] for s in satirlar))
    gozlem("hepsinde NF4 hatası FP4'ten küçük", all(s[5]["NF4"] < s[5]["FP4"] for s in satirlar))
    print("Not: SW W/p: matrisin 5000 örneği (tek ortak std); 'satır red %': her çıkış satırı ayrı SW, p < 0,05 olan satırların yüzdesi (makale Ek F: %7,5; beklenen yanlış ret %5).")
    print(f"satır başına ret oranı ortalaması {np.mean([s[6] for s in satirlar]):.1f}%")
    ort = {k: np.mean([s[5][k] for s in satirlar]) for k in ("NF4", "FP4", "int4")}
    print(f"6 matrisin ortalaması RMSE/std: NF4 {ort['NF4']:.4f}, FP4 {ort['FP4']:.4f}, int4 {ort['int4']:.4f}")
    # bitsandbytes ile birebir karşılaştırma (bir matris)
    import bitsandbytes.functional as BF
    W = mods["layers.11.mlp.gate_proj"].weight.detach().to(AYGIT)
    q, st = BF.quantize_4bit(W, blocksize=64, quant_type="nf4")
    Wb = BF.dequantize_4bit(q, st).reshape(-1)
    bnb_kod = BF.get_4bit_type("nf4", device="cpu").float()
    idx, am = blok_nicemle(W.reshape(-1).float().cpu(), bnb_kod, 64)
    Wk = blok_ac(idx, am, bnb_kod).to(AYGIT)
    es = (Wk == Wb).float().mean().item()
    mx = (Wk - Wb).abs().max().item()
    print(f"\nbitsandbytes quantize_4bit/dequantize_4bit ile kendi blok_nicemle: {es*100:.3f}% eleman birebir aynı; en büyük fark {mx:.2e}")
    gozlem("bitsandbytes ile %99,9'dan fazlası birebir aynı (kalanlar iki düzey arasındaki eşitlik sınırı)", es > 0.999)
    z_all = np.concatenate([(mods[a].weight.detach().reshape(-1) / mods[a].weight.detach().std()).numpy()[::40] for a, _ in secim])
    del m
    return satirlar, z_all


# ================================================================ A4. Çift nicemleme ve bellek bütçesi
def a4_cift_nicemleme():
    import bitsandbytes.functional as BF
    baslik("A4. Çift nicemleme: parametre başına bit ve 7B bellek bütçesi")
    b1 = Fraction(32, 64)
    b2 = Fraction(8, 64) + Fraction(32, 64 * 256)
    print(f"tek düzey sabit: 32/64 = {float(b1):.4f} bit/parametre")
    print(f"çift nicemleme: 8/64 + 32/(64*256) = {float(Fraction(8, 64)):.4f} + {float(Fraction(32, 64 * 256)):.6f} = {float(b2):.4f} bit/parametre")
    print(f"kazanç {float(b1 - b2):.4f} bit/parametre; 65B model için {65e9 * float(b1 - b2) / 8 / 1e9:.2f} GB (makale: yaklaşık 3 GB)")
    kontrol("kesir tam: 8/64 + 32/16384 = 65/512", b2 == Fraction(65, 512))
    kontrol("0,127 bit ve 0,373 bit kazanç", abs(float(b2) - 0.127) < 5e-4 and abs(float(b1 - b2) - 0.373) < 5e-4)

    # gerçek bitsandbytes ölçümü
    torch.manual_seed(TOHUM)
    W = (torch.randn(4096, 2048, device=AYGIT) * 0.02)
    n = W.numel()
    sonuc = {}
    for dq in (False, True):
        q, st = BF.quantize_4bit(W, blocksize=64, compress_statistics=dq, quant_type="nf4")
        bayt = q.numel() * q.element_size() + st.absmax.numel() * st.absmax.element_size()
        if dq:
            bayt += st.state2.absmax.numel() * st.state2.absmax.element_size() + 4      # + ofset (fp32 tek sayı)
        d = BF.dequantize_4bit(q, st)
        rm = ((W - d).pow(2).mean().sqrt() / W.std()).item()
        sonuc[dq] = (8 * bayt / n, rm)
        print(f"bitsandbytes dq={dq!s:5}: toplam {bayt:,} bayt = {8*bayt/n:.4f} bit/parametre; RMSE/std {rm:.5f}")
        if dq:
            print(f"  c2: {st.absmax.dtype} ({st.absmax.numel():,} sayı), c1: {st.state2.absmax.dtype} ({st.state2.absmax.numel()} sayı, blok {st.state2.blocksize}), ofset (c2 ortalaması) {st.offset.item():.4f}")
    kontrol("ölçülen bit/parametre: DQ yok 4,5; DQ var 4,127 (4 bit + 0,127)",
            abs(sonuc[False][0] - 4.5) < 1e-3 and abs(sonuc[True][0] - 4.127) < 2e-3)
    kontrol("DQ hatayı neredeyse değiştirmez (göreli fark < %1)", abs(sonuc[True][1] / sonuc[False][1] - 1) < 0.01)

    # kendi çift nicemlememiz: c2'yi (blok 64 absmax) ortalamayı çıkar, 8-bit simetrik, blok 256
    _, am = blok_nicemle(W.reshape(-1).float().cpu(), torch.tensor(nf4_tablosu()[0], dtype=torch.float32), 64)
    c2 = am.reshape(-1)
    ort = c2.mean()
    c2m = (c2 - ort).reshape(-1, 256)
    c1 = c2m.abs().amax(1, keepdim=True)
    qc = torch.round(c2m / c1 * 127)
    c2_geri = (qc / 127 * c1).reshape(-1) + ort
    rel = ((c2_geri - c2).abs() / c2).max().item()
    print(f"\nkendi çift nicemlememiz (int8 simetrik, blok 256; makale FP8 kullanır): c2 göreli en büyük hata {rel:.4f} ({c2.numel()} sayı)")
    kontrol("c2 geri açıldığında göreli hata < %3", rel < 0.03)

    # bellek bütçesi (LLaMA-7B şekli)
    d, ff, M, V = 4096, 11008, 32, 32000
    lin = M * (4 * d * d + 3 * d * ff)
    gom = 2 * V * d
    P = lin + gom + M * 2 * d + d
    r = 16
    lora = M * (4 * r * (d + d) + 3 * r * (ff + d))
    GiB = 2**30
    print(f"\n7B şekli (d={d}, ara {ff}, M={M}, sözcük {V}): doğrusal {lin/1e9:.3f} milyar, gömme+çıkış {gom/1e9:.3f} milyar, toplam {P/1e9:.3f} milyar parametre")
    print(f"LoRA r={r}, yedi matris: {lora:,} parametre (Ders 0019 alıştırması: 39 976 960)")
    kontrol("LoRA parametre sayısı 39 976 960", lora == 39_976_960)
    satirlar = [
        ("tam ince ayar fp32 AdamW", 16 * P),
        ("bf16 LoRA (ağırlık 2 B)", 2 * P + 16 * lora),
        ("QLoRA NF4 tek düzey sabit", lin * (4 + 0.5) / 8 + gom * 2 + 16 * lora),
        ("QLoRA NF4 + çift nicemleme", lin * (4 + float(b2)) / 8 + gom * 2 + 16 * lora),
    ]
    print("Ağırlık + adaptör durumu (etkinleştirmeler HARİÇ), GiB:")
    for ad, b in satirlar:
        print(f"  {ad:34s} {b / GiB:8.2f}")
    print(f"  (QLoRA'da doğrusal ağırlık {lin * (4 + float(b2)) / 8 / GiB:.2f} GiB; bf16 gömme ve çıkış {gom * 2 / GiB:.2f} GiB; adaptör+durum {16 * lora / GiB:.2f} GiB)")
    qlora = lin * (4 + float(b2)) / 8 + gom * 2 + 16 * lora
    kontrol("QLoRA 7B bütçesi 5 GiB altında; bf16 LoRA 13 GiB üstünde; tam ince ayar 100 GiB üstünde",
            qlora / GiB < 5 and (2 * P + 16 * lora) / GiB > 13 and 16 * P / GiB > 100)
    return b2, sonuc, (P, lin, gom, lora, satirlar)


# ================================================================ A5. İleri ve geri geçiş
def yukle_4bit(cift=True, tur="nf4"):
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type=tur, bnb_4bit_use_double_quant=cift,
                             bnb_4bit_compute_dtype=torch.bfloat16)
    return AutoModelForCausalLM.from_pretrained(QWEN, quantization_config=cfg, dtype=torch.bfloat16, device_map={"": 0 if AYGIT == "cuda" else "cpu"})


def a5_ileri_geri():
    import bitsandbytes.functional as BF
    from peft import LoraConfig, get_peft_model
    baslik("A5. İleri/geri geçiş: açma, gradyanın donmuş 4-bit ağırlıktan geçmesi, kendi QLoRA katmanımız ve PEFT")
    m = yukle_4bit()
    taban = m.model.layers[3].mlp.down_proj
    print(f"katman: {type(taban).__name__}, ağırlık türü {type(taban.weight).__name__}, saklama {taban.weight.dtype} (iki 4-bit sayı bir bayt), şekil {tuple(taban.weight.shape)} -> mantıksal ({taban.out_features}, {taban.in_features})")
    print(f"quant_state: tür {taban.weight.quant_state.quant_type}, blok {taban.weight.quant_state.blocksize}, iç içe (çift nicemleme) {taban.weight.quant_state.nested}, hesap türü {taban.compute_dtype}")
    W = BF.dequantize_4bit(taban.weight.data, taban.weight.quant_state).to(torch.bfloat16)           # (6)
    print(f"açılmış ağırlık: {tuple(W.shape)} {W.dtype}")
    kontrol("ağırlık dondurulmuş (requires_grad = False)", not taban.weight.requires_grad)

    torch.manual_seed(TOHUM)
    x = torch.randn(4, taban.in_features, device=AYGIT, dtype=torch.bfloat16, requires_grad=True)
    g = torch.randn(4, taban.out_features, device=AYGIT, dtype=torch.bfloat16)
    y = taban(x)
    y_el = x @ W.T
    print(f"\nbitsandbytes katmanı ve elle X @ W_acik^T: en büyük fark {(y - y_el).abs().max().item():.3e} (|y| en büyük {y.abs().max().item():.3f})")
    kontrol("ileri geçiş açılmış ağırlıkla aynı (bf16 yuvarlama düzeyinde)", (y - y_el).abs().max().item() < 0.05 * y.abs().max().item())
    (y * g).sum().backward()
    gx_el = g @ W
    print(f"dL/dx bitsandbytes ve elle g @ W_acik: en büyük fark {(x.grad - gx_el).abs().max().item():.3e} (|dL/dx| en büyük {x.grad.abs().max().item():.3f})")
    kontrol("gradyan x'e açılmış ağırlık üzerinden akar", (x.grad - gx_el).abs().max().item() < 0.05 * x.grad.abs().max().item())
    kontrol("ağırlığın kendisi için gradyan yok (weight.grad = None)", taban.weight.grad is None)

    # kendi QLoRA katmanımız: denklem (5)
    r, alpha = 16, 32
    s = alpha / r
    A = nn.Parameter(torch.randn(r, taban.in_features, device=AYGIT) / math.sqrt(taban.in_features))
    B = nn.Parameter(torch.randn(taban.out_features, r, device=AYGIT) * 0.02)

    def qlora(x):
        Wb = BF.dequantize_4bit(taban.weight.data, taban.weight.quant_state).to(torch.bfloat16)
        return x @ Wb.T + (s * ((x.float() @ A.T) @ B.T)).to(torch.bfloat16)

    x2 = x.detach().clone().requires_grad_(True)
    yq = qlora(x2)
    (yq.float() * g.float()).sum().backward()
    print(f"\nkendi QLoRA katmanı (denklem 5): A.grad {tuple(A.grad.shape)}, B.grad {tuple(B.grad.shape)}, x.grad var: {x2.grad is not None}")
    gB_el = s * (g.float().T @ (x.detach().float() @ A.detach().T))
    gA_el = s * ((B.detach().T @ g.float().T) @ x.detach().float())
    eB = ((B.grad - gB_el).abs().max() / gB_el.abs().max()).item()
    eA = ((A.grad - gA_el).abs().max() / gA_el.abs().max()).item()
    print(f"dL/dB = s g^T (x A^T) elle: göreli fark {eB:.2e}; dL/dA = s (B^T g^T) x elle: göreli fark {eA:.2e}")
    kontrol("LoRA gradyanları Ders 0019'daki formülle aynı", eA < 1e-2 and eB < 1e-2)
    gx2 = g.float() @ W.float() + s * (g.float() @ B.detach()) @ A.detach()
    print(f"dL/dx = g W_acik + s (g B) A: göreli fark {((x2.grad.float() - gx2).abs().max() / gx2.abs().max()).item():.2e}")

    # PEFT ile karşılaştırma
    pm = get_peft_model(m, LoraConfig(r=r, lora_alpha=alpha, target_modules=HEDEFLER, lora_dropout=0.0, task_type="CAUSAL_LM"))
    pl = pm.base_model.model.model.layers[3].mlp.down_proj
    with torch.no_grad():
        pl.lora_A["default"].weight.copy_(A.detach())
        pl.lora_B["default"].weight.copy_(B.detach())
        yp = pl(x.detach())
        yo = qlora(x.detach())
    print(f"\nPEFT lora.bnb.Linear4bit ve kendi katman: en büyük fark {(yp - yo).abs().max().item():.3e} (|y| en büyük {yo.abs().max().item():.3f}); PEFT ölçeği {pl.scaling['default']}")
    kontrol("PEFT ile kendi QLoRA katmanımız bf16 yuvarlama düzeyinde aynı", (yp - yo).abs().max().item() < 0.05 * yo.abs().max().item())
    top = sum(p.numel() for p in pm.parameters() if p.requires_grad)
    kontrol("eğitilebilir parametre 8 798 208 (bf16 LoRA r=16 ile aynı; Ders 0019)", top == 8_798_208, str(top))
    donuk4 = sum(p.numel() for p in pm.parameters() if not p.requires_grad)
    print(f"depolanan donuk eleman sayısı {donuk4:,}; bellek (model.get_memory_footprint) {pm.get_memory_footprint() / 2**30:.3f} GiB")
    del pm, m, taban, pl
    temizle()


# ================================================================ B. Qwen
def veri_kur():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(QWEN)
    metin = VERI.read_text(encoding="utf-8")
    ids = torch.tensor(tok(metin)["input_ids"])
    n = len(ids)
    kes = int(n * 0.9)
    return tok, ids[:kes], ids[kes:]


def pencereler(ids, T, sayi, rng):
    bas = rng.integers(0, len(ids) - T - 1, size=sayi)
    return torch.stack([ids[b:b + T] for b in bas])


@torch.no_grad()
def val_kaybi(model, val, T=256, sayi=32, B=4):
    """Sabit 32 pencere (tohum 20), her biri 256 token; token başına ortalama kayıp."""
    rng = np.random.default_rng(TOHUM)
    w = pencereler(val, T, sayi, rng).to(AYGIT)
    model.eval()
    top = 0.0
    for i in range(0, sayi, B):
        x = w[i:i + B]
        top += model(input_ids=x, labels=x).loss.item() * x.shape[0]
    return top / sayi


def nicemle_linear(model, kod, blok=64):
    """Sahte nicemleme: katman doğrusal ağırlıkları kod tablosuna nicemlenir, geri açılır, bf16 yazılır (gömme/çıkış hariç)."""
    for ad, mod in model.model.layers.named_modules():
        if isinstance(mod, nn.Linear):
            w = mod.weight.data
            idx, am = blok_nicemle(w.reshape(-1).float(), kod, blok)
            mod.weight.data = blok_ac(idx, am, kod).reshape(w.shape).to(w.dtype)


def b1_dogrulama(nf4, val):
    from transformers import AutoModelForCausalLM
    baslik("B1. Qwen2.5-0.5B-Instruct: aynı ağırlıklar farklı 4-bit veri türleriyle (TinyShakespeare doğrulama kaybı)")
    m = AutoModelForCausalLM.from_pretrained(QWEN, dtype=torch.bfloat16).to(AYGIT)
    orijinal = {ad: mod.weight.data.clone() for ad, mod in m.model.layers.named_modules() if isinstance(mod, nn.Linear)}
    mods = dict(m.model.layers.named_modules())
    sonuc = {"bf16": val_kaybi(m, val)}
    print(f"{'ağırlık':28s} {'kayıp':>8} {'ppl':>9}")
    print(f"{'bf16 (nicemleme yok)':28s} {sonuc['bf16']:8.4f} {math.exp(sonuc['bf16']):9.2f}")
    kodlar = {"NF4 (blok 64)": nf4, "FP4 E2M1 (blok 64)": fp4_tablosu(), "int4 (blok 64)": int4_tablosu()}
    for ad, kod in kodlar.items():
        for k, w in orijinal.items():
            mods[k].weight.data = w.clone()
        nicemle_linear(m, torch.tensor(kod, dtype=torch.float32, device=AYGIT))
        sonuc[ad] = val_kaybi(m, val)
        print(f"{ad:28s} {sonuc[ad]:8.4f} {math.exp(sonuc[ad]):9.2f}")
    for k, w in orijinal.items():
        mods[k].weight.data = w
    gozlem("NF4 kaybı FP4 ve int4'ten düşük", sonuc["NF4 (blok 64)"] < sonuc["FP4 E2M1 (blok 64)"] and sonuc["NF4 (blok 64)"] < sonuc["int4 (blok 64)"])
    del m, orijinal, mods
    temizle()
    for cift, tur in ((True, "nf4"), (False, "nf4"), (True, "fp4")):
        mb = yukle_4bit(cift, tur)
        ad = f"bitsandbytes {tur.upper()}{' + DQ' if cift else ''}"
        sonuc[ad] = val_kaybi(mb, val)
        print(f"{ad:28s} {sonuc[ad]:8.4f} {math.exp(sonuc[ad]):9.2f}   (bellek {mb.get_memory_footprint() / 2**30:.3f} GiB)")
        del mb
        temizle()
    print("not: bitsandbytes ile sahte nicemleme farkı: bitsandbytes katmanında hesap bf16'da açılmış ağırlıkla yapılır")
    return sonuc


def egit(model, egit_ids, val, adim, lr, optim_ad, B=4, T=256, kayit=20, tohum=TOHUM):
    """Adaptörü eğit. Sabit pencere dizisi (tohum), sabit öğrenme oranı (10 adım ısınma)."""
    params = [p for p in model.parameters() if p.requires_grad]
    if optim_ad == "adamw":
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    else:
        import bitsandbytes as bnb
        opt = bnb.optim.PagedAdamW32bit(params, lr=lr, weight_decay=0.0)
    rng = np.random.default_rng(tohum)
    egri = [(0, val_kaybi(model, val))]
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    kayip_son = []
    for s in range(1, adim + 1):
        model.train()
        x = pencereler(egit_ids, T, B, rng).to(AYGIT)
        for gp in opt.param_groups:
            gp["lr"] = lr * min(1.0, s / 10)
        loss = model(input_ids=x, labels=x).loss
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        kayip_son.append(loss.item())
        if s % kayit == 0:
            egri.append((s, val_kaybi(model, val)))
    torch.cuda.synchronize()
    sure = (time.time() - t0)
    tepe = torch.cuda.max_memory_allocated() / 2**30
    return egri, tepe, sure / adim * 1000, float(np.mean(kayip_son[-10:]))


def b2_egitim(val_ids, egit_ids):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM
    baslik("B2. TinyShakespeare üzerinde LoRA ve QLoRA (r=16, alpha=32, 7 matris; 120 adım, B=4, T=256, lr 2e-4)")
    ADIM, LR = 120, 2e-4
    sonuc = {}

    def lora_kur(m):
        torch.manual_seed(TOHUM)
        return get_peft_model(m, LoraConfig(r=16, lora_alpha=32, target_modules=HEDEFLER, lora_dropout=0.0, task_type="CAUSAL_LM"))

    kosular = [("bf16 LoRA + AdamW", "bf16", "adamw"), ("QLoRA NF4+DQ + AdamW", "nf4", "adamw"), ("QLoRA NF4+DQ + sayfalı AdamW", "nf4", "paged")]
    for ad, taban, opt in kosular:
        temizle()
        taban_bellek = torch.cuda.memory_allocated() / 2**30
        try:
            if taban == "bf16":
                m = AutoModelForCausalLM.from_pretrained(QWEN, dtype=torch.bfloat16).to(AYGIT)
            else:
                m = yukle_4bit(True, "nf4")
            yuk = torch.cuda.memory_allocated() / 2**30 - taban_bellek
            pm = lora_kur(m)
            egri, tepe, ms, kay = egit(pm, egit_ids, val_ids, ADIM, LR, opt)
            sonuc[ad] = dict(egri=egri, tepe=tepe, ms=ms, yuk=yuk, kayip=kay)
            print(f"{ad:30s} başlangıç {taban_bellek:4.2f} | yüklü {yuk:5.2f} GiB | eğitim tepe {tepe:5.2f} GiB | {ms:6.1f} ms/adım | "
                  f"val {egri[0][1]:.4f} -> {egri[-1][1]:.4f} | son 10 adım eğitim kaybı {kay:.4f}")
            del pm, m
            ZIRVE[0] = max(ZIRVE[0], tepe)
        except Exception as e:                                                   # sayfalı eniyileyici Windows'ta çalışmayabilir
            print(f"{ad:30s} ÇALIŞMADI: {type(e).__name__}: {str(e)[:120]}")
        temizle()
    return sonuc


def sekiller(nf4, sig, nf4_p, bloklar, tablo, kul, kodlar, z_all, b2sonuc, b1sonuc):
    # Şekil 1: düzeyler ve kullanım
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    xs = np.linspace(-3.2, 3.2, 400)
    ax[0].plot(xs, np.exp(-xs**2 / 2) / math.sqrt(2 * math.pi), "k", lw=1)
    for v in nf4 * sig:
        ax[0].axvline(v, color="C0", lw=0.9)
    for v in int4_tablosu() * sig:
        ax[0].plot([v, v], [-0.05, -0.012], color="C3", lw=1.2)
    ax[0].set_title("N(0,1) ve 16 NF4 düzeyi (mavi); int4 (kırmızı)")
    ax[0].set_xlabel("sigma birimi"); ax[0].set_ylim(-0.06, 0.42)
    for ad, c in (("NF4", "C0"), ("FP4", "C2"), ("int4", "C3")):
        pr = kul[ad]
        ax[1].plot(range(len(pr)), pr, "o-", color=c, ms=3, label=ad)
    ax[1].axhline(1 / 16, color="gray", ls=":")
    ax[1].set_xlabel("düzey sırası (küçükten büyüğe)"); ax[1].set_ylabel("kullanım olasılığı")
    ax[1].set_title("blok 64 absmax sonrası düzey kullanımı"); ax[1].legend()
    for ad, c in (("NF4", "C0"), ("FP4", "C2"), ("int4", "C3")):
        ax[2].semilogx(bloklar, tablo[ad], "o-", color=c, label=ad)
    ax[2].set_xlabel("blok boyu"); ax[2].set_ylabel("RMSE / sigma"); ax[2].set_title("blok boyu ve hata (N(0,1))"); ax[2].legend()
    plt.tight_layout(); plt.savefig(CIKTI / "0020_nf4.png", dpi=110); plt.close()

    # Şekil 2: gerçek ağırlık histogramı
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    z = np.clip(z_all, -8, 8)
    h, e = np.histogram(z, bins=160, range=(-8, 8), density=True)
    c = (e[1:] + e[:-1]) / 2
    ax[0].semilogy(c, h + 1e-12, "C0", label="Qwen ağırlıkları (standartlaştırılmış)")
    ax[0].semilogy(c, np.exp(-c**2 / 2) / math.sqrt(2 * math.pi), "k--", label="N(0,1)")
    ax[0].set_ylim(1e-6, 1); ax[0].set_xlabel("z"); ax[0].legend(); ax[0].set_title("gerçek ağırlıklar yaklaşık normal, kuyruk ağır")
    ad = list(b2sonuc)
    for a in ad:
        e = b2sonuc[a]["egri"]
        ax[1].plot([s for s, _ in e], [v for _, v in e], "o-", label=a)
    ax[1].axhline(b1sonuc["bf16"], color="gray", ls=":", label="bf16 taban")
    ax[1].axhline(b1sonuc["NF4 (blok 64)"], color="C0", ls=":", label="NF4 taban (adaptörsüz)")
    ax[1].set_xlabel("adım"); ax[1].set_ylabel("doğrulama kaybı"); ax[1].legend(fontsize=7); ax[1].set_title("TinyShakespeare: adaptör eğitimi")
    plt.tight_layout(); plt.savefig(CIKTI / "0020_egitim.png", dpi=110); plt.close()


def main():
    torch.manual_seed(TOHUM)
    import bitsandbytes, peft, transformers
    print(f"Python {platform.python_version()}, torch {torch.__version__}, transformers {transformers.__version__}, peft {peft.__version__}, "
          f"bitsandbytes {bitsandbytes.__version__}, aygıt {torch.cuda.get_device_name(0) if AYGIT == 'cuda' else 'cpu'}")
    nf4, sig, nf4_p = a1_tablo()
    a0_elle(nf4, nf4_tablosu()[1])
    bloklar, tablo, kul, kodlar = a2_hata(nf4)
    satirlar, z_all = a3_normallik(nf4)
    a4_cift_nicemleme()
    a5_ileri_geri()
    tok, egit_ids, val_ids = veri_kur()
    print(f"\nTinyShakespeare Qwen token sayısı: eğitim {len(egit_ids):,}, doğrulama {len(val_ids):,}")
    b1 = b1_dogrulama(nf4, val_ids)
    b2 = b2_egitim(val_ids, egit_ids)
    sekiller(nf4, sig, nf4_p, bloklar, tablo, kul, kodlar, z_all, b2, b1)
    if len(b2) >= 2:
        a, b = "bf16 LoRA + AdamW", "QLoRA NF4+DQ + AdamW"
        baslik("Özet")
        print(f"yüklü bellek: bf16 {b2[a]['yuk']:.2f} GiB, NF4+DQ {b2[b]['yuk']:.2f} GiB; eğitim tepe: {b2[a]['tepe']:.2f} ve {b2[b]['tepe']:.2f} GiB")
        print(f"doğrulama kaybı: bf16 taban {b1['bf16']:.4f}; NF4 taban {b1['NF4 (blok 64)']:.4f}; bf16 LoRA sonrası {b2[a]['egri'][-1][1]:.4f}; QLoRA sonrası {b2[b]['egri'][-1][1]:.4f}")
        print(f"adım süresi: bf16 {b2[a]['ms']:.0f} ms, QLoRA {b2[b]['ms']:.0f} ms (açma maliyeti)")
        gozlem("QLoRA adaptörü NF4 tabanın kaybını düşürür", b2[b]["egri"][-1][1] < b1["NF4 (blok 64)"])
    temizle()
    tepe = ZIRVE[0]
    print(f"\ntepe GPU belleği (süreç): {tepe:.2f} GiB")
    kontrol("tepe bellek 6 GiB altında", tepe < 6)


if __name__ == "__main__":
    main()
