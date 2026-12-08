"""Ders 0010 — Ölçekleme yasaları ve hesap bütçesi.

Çalıştırma (depo kökünden, GPU kapısıyla):
    python araclar\\gpu_calistir.py asama-7\\.venv-gpu\\Scripts\\python.exe -X utf8 asama-7\\kod\\0010_olcekleme.py > asama-7\\kod\\cikti\\0010_cikti.txt
Hızlı deneme (adımlar 1/10): ... 0010_olcekleme.py --hizli
Model: Ders 0008'deki GPT (0008_gpt.GPT). Veri: bayt düzeyinde Python kaynak kodu (sözlük 256).
Çıktı: kod/cikti/0010_cikti.txt, 0010_boyut_yasasi.png, 0010_isoflop.png, 0010_lr_ve_olcut.png.
"""
import math
import platform
import sys
import time
import zlib
from importlib import import_module
from pathlib import Path

import matplotlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

KOD = Path(__file__).resolve().parent
CIKTI = KOD / "cikti"
sys.path.insert(0, str(KOD))
g = import_module("0008_gpt")                       # Ders 0008: GPT, optimizer_kur, lr_cizelge
baslik, esit, swiglu_gizli, AYGIT = g.baslik, g.esit, g.swiglu_gizli, g.AYGIT
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
HIZLI = "--hizli" in sys.argv

V, T, B = 256, 256, 64                              # sözlük (bayt), bağlam, batch
TOK_ADIM = B * T                                    # adım başına 16 384 token
# (d, h, M): başlık boyutu 32; h_ff = ceil(8d/3) (Ders 0007)
BOYUTLAR = [(64, 2, 2), (96, 3, 3), (128, 4, 4), (192, 6, 5), (256, 8, 6), (384, 12, 6)]   # S0..S5
KUCUK = [(32, 1, 2), (48, 2, 2)]                    # T0, T1: yalnız IsoFLOP koşularında (küçük C için vadinin sol yanı)
ISO_BOYUT = KUCUK + BOYUTLAR[:5]                    # T0, T1, S0..S4
ISO_AD = ["T0", "T1"] + [f"S{i}" for i in range(5)]
WD, KLIP = 0.1, 1.0
LRK = {}                                            # öğrenme oranı kuralı (bölüm 3): ln lr = a + b ln d
LR_IZGARA = [5e-4, 1e-3, 2e-3, 4e-3, 8e-3]
ADIM0 = 400                                         # sabit token bütçesi: 400 adım = 6 553 600 token
ISO_C = [3e12, 1e13, 3e13]                          # IsoFLOP düzeyleri (FLOP)
NVAL = 2048                                         # doğrulama: 2048 pencere x 256 bayt
EGITIM_BAYT = 60_000_000


def senk():
    if AYGIT == "cuda":
        torch.cuda.synchronize()


def olc(adim):
    return max(4, adim // 10) if HIZLI else adim


def n_matris(d, M):
    """Gömmesiz matris parametresi N = M (4 d^2 + 3 d h_ff) (Ders 0007)."""
    return M * (4 * d * d + 3 * d * swiglu_gizli(d))


# ================================================================ veri
def veri_kur():
    """Python kaynak kodu (kurulu paketler) -> bayt dizisi. Dosya yoluna göre crc32: %5 doğrulama, kalanı eğitim."""
    kok = Path(torch.__file__).resolve().parent.parent
    anahtar = lambda p: zlib.crc32(p.relative_to(kok).as_posix().encode())   # noqa: E731
    dosyalar = sorted(kok.rglob("*.py"))
    egit_d = sorted((p for p in dosyalar if anahtar(p) % 20 != 0), key=anahtar)
    dogr_d = sorted((p for p in dosyalar if anahtar(p) % 20 == 0), key=anahtar)

    def topla(liste, limit):
        parca, n, k = [], 0, 0
        for p in liste:
            b = p.read_bytes() + b"\n"
            parca.append(b)
            n, k = n + len(b), k + 1
            if n >= limit:
                break
        return np.frombuffer(b"".join(parca), dtype=np.uint8)[:limit].copy(), k

    egitim, ke = topla(egit_d, EGITIM_BAYT)
    dogr, kd = topla(dogr_d, NVAL * T + 1)
    return kok, len(dosyalar), egitim, ke, dogr, kd


# ================================================================ eğitim ve ölçüm
@torch.no_grad()
def degerlendir(model, val):
    """Doğrulama kümesinin tamamı: kayıp (nat/bayt), ilk tahmin doğruluğu, k ardışık baytı birden doğru bilme oranı."""
    model.eval()
    kayip, dogru, n = 0.0, 0, 0
    pen = {4: 0, 8: 0}
    npen = {4: 0, 8: 0}
    ar = torch.arange(T + 1, device=AYGIT)
    for b0 in range(0, NVAL, 128):
        i = torch.arange(b0, min(b0 + 128, NVAL), device=AYGIT)
        w = val[(i * T)[:, None] + ar].long()
        x, y = w[:, :-1], w[:, 1:]
        with torch.autocast(AYGIT, dtype=torch.bfloat16):
            logit = model(x)
        logit = logit.float()
        kayip += F.cross_entropy(logit.reshape(-1, V), y.reshape(-1), reduction="sum").item()
        ok = logit.argmax(-1) == y
        dogru += ok.sum().item()
        n += y.numel()
        for k in (4, 8):
            u = ok.unfold(1, k, 1).all(-1)
            pen[k] += u.sum().item()
            npen[k] += u.numel()
    model.train()
    return dict(kayip=kayip / n, dogruluk=dogru / n, p4=pen[4] / npen[4], p8=pen[8] / npen[8])


def lr_kural(d):
    """Bölüm 3'te ölçülen en iyi öğrenme oranlarına uydurulan kural: lr = exp(a) d^b, [5e-4, 8e-3] aralığında."""
    return float(min(8e-3, max(5e-4, math.exp(LRK["a"] + LRK["b"] * math.log(d)))))


def egit(cfg, adim, tohum, egitim, val, npen_egitim, lr=None, cizelge=None, ara=()):
    """Tek koşu. Kosinüs çizelgesi `cizelge` adımda lr -> lr/10 (varsayılan: adim). ara: ara doğrulama adımları.
    lr verilmezse genişliğe göre kural (lr_kural)."""
    d, h, M = cfg
    lr = lr if lr is not None else lr_kural(d)
    torch.manual_seed(tohum)
    model = g.GPT(V, d, h, M).to(AYGIT)
    opt, _ = g.optimizer_kur(model, lr, WD)
    toplam = cizelge or adim
    warm = max(3, round(0.05 * toplam))
    sira = torch.from_numpy(np.random.default_rng(tohum).permutation(npen_egitim)[:adim * B]).to(AYGIT)
    assert len(sira) == adim * B, "eğitim verisi yetmiyor: pencere sayısı < adım x batch"
    ar = torch.arange(T + 1, device=AYGIT)
    son, ara_kayip = [], {}
    senk()
    t0 = time.perf_counter()
    for s in range(adim):
        for grp in opt.param_groups:
            grp["lr"] = g.lr_cizelge(s, lr, lr / 10, warm, toplam)
        w = egitim[(sira[s * B:(s + 1) * B] * T)[:, None] + ar].long()     # pencereler yerine koymadan
        with torch.autocast(AYGIT, dtype=torch.bfloat16):
            _, kayip = model(w[:, :-1], w[:, 1:])
        kayip.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), KLIP)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if s >= adim - 10:
            son.append(kayip.detach())
        if (s + 1) in ara:
            ara_kayip[s + 1] = degerlendir(model, val)["kayip"]
    senk()
    sure = time.perf_counter() - t0
    r = degerlendir(model, val)
    r.update(egitim_kayip=torch.stack(son).mean().item(), sure=sure, adim=adim, ara=ara_kayip,
             N=n_matris(d, M), D=adim * TOK_ADIM, cfg=cfg, lr=lr)
    return r


# ================================================================ uydurmalar (NumPy)
def guc_yasasi(N, L):
    """L = (Nc/N)^alfa: ln L = alfa ln Nc - alfa ln N, log-log doğrusal en küçük kareler."""
    egim, kesen = np.polyfit(np.log(N), np.log(L), 1)
    alfa = -egim
    return alfa, math.exp(kesen / alfa)


def guc_yasasi_ofsetli(N, L):
    """L = c + (Nc/N)^alfa: c üzerinde tarama; her c için ln(L-c) doğrusal; L uzayında en küçük SSE."""
    en_iyi = None
    for c in np.linspace(0.0, L.min() * 0.9999, 4000):
        egim, kesen = np.polyfit(np.log(N), np.log(L - c), 1)
        tahmin = c + np.exp(kesen + egim * np.log(N))
        sse = float(np.sum((tahmin - L) ** 2))
        if en_iyi is None or sse < en_iyi[0]:
            en_iyi = (sse, c, -egim, math.exp(kesen / -egim) if egim < 0 else float("inf"))
    return en_iyi[1], en_iyi[2], en_iyi[3]


def chinchilla_yuzey(N, D, L):
    """L = E + A N^-alfa + B D^-beta. (alfa, beta) ızgarası; her çift için (E, A, B) ağırlıklı doğrusal en küçük kare
    (ağırlık 1/L: göreli hata). E, A, B >= 0."""
    w = 1.0 / L

    def dene(alfa, beta):
        X = np.stack([np.ones_like(N), N ** -alfa, D ** -beta], 1)
        olcek = X.max(0)
        c, *_ = np.linalg.lstsq(X / olcek * w[:, None], L * w, rcond=None)
        c = c / olcek
        if (c < 0).any():
            return None
        return float(np.sum(((X @ c - L) * w) ** 2)), c

    en = None
    for alfa in np.arange(0.05, 1.5, 0.01):
        for beta in np.arange(0.05, 1.5, 0.01):
            r = dene(alfa, beta)
            if r and (en is None or r[0] < en[0]):
                en = (r[0], alfa, beta, r[1])
    _, a0, b0, _ = en
    for alfa in np.arange(a0 - 0.01, a0 + 0.0101, 0.001):
        for beta in np.arange(b0 - 0.01, b0 + 0.0101, 0.001):
            r = dene(alfa, beta)
            if r and r[0] < en[0]:
                en = (r[0], alfa, beta, r[1])
    sse, alfa, beta, c = en
    return dict(E=c[0], A=c[1], B=c[2], alfa=alfa, beta=beta, sse=sse)


def yuzey_L(p, N, D):
    return p["E"] + p["A"] * N ** -p["alfa"] + p["B"] * D ** -p["beta"]


def kapali_cozum(p, C):
    """Lagrange: N* = G (C/6)^a, D* = G^-1 (C/6)^b; G = (alfa A / (beta B))^(1/(alfa+beta)), a = beta/(alfa+beta)."""
    al, be = p["alfa"], p["beta"]
    G = (al * p["A"] / (be * p["B"])) ** (1 / (al + be))
    a, b = be / (al + be), al / (al + be)
    return G * (C / 6) ** a, (C / 6) ** b / G, G, a, b


# ================================================================ bölümler
def bolum_flop():
    baslik("1. FLOP sayımı: ileri 2N, geri 4N, toplam 6N")
    # 1a: tek doğrusal katman, elle
    n_g, n_c, bb = 64, 48, 32
    lin = nn.Linear(n_g, n_c, bias=False).to(AYGIT)
    x = torch.randn(bb, n_g, device=AYGIT, requires_grad=True)
    with FlopCounterMode(display=False) as fi:
        y = lin(x)
    with FlopCounterMode(display=False) as ft:
        y = lin(x)
        y.sum().backward()
    ileri, toplam = fi.get_total_flops(), ft.get_total_flops()
    print(f"nn.Linear({n_g}, {n_c}), batch {bb}: ileri formül 2*B*n_g*n_c = {2 * bb * n_g * n_c:,}")
    esit("  ileri FLOP: ölçüm = 2*B*n_g*n_c", ileri, 2 * bb * n_g * n_c)
    esit("  geri FLOP: ölçüm = 2 x ileri (dW ve dX)", toplam - ileri, 2 * ileri)
    print(f"  parametre n_g*n_c = {n_g * n_c:,}; ileri/(B*parametre) = {ileri / (bb * n_g * n_c):.1f}; "
          f"toplam/(B*parametre) = {toplam / (bb * n_g * n_c):.1f}")
    # 1b: bütün boyutlar
    print("her boyut için: ölçüm B=2, T=256 (512 token), float32, FlopCounterMode")
    print(f"{'d':>4} {'M':>2} {'N (matris)':>11} {'ileri/token':>12} {'= 2N+4MTd+2dV':>14} {'geri/ileri':>10} "
          f"{'dikkat geri/ileri':>17} {'toplam/(6N)':>11}")
    for d, h, M in BOYUTLAR:
        model = g.GPT(V, d, h, M).to(AYGIT)
        N = n_matris(d, M)
        tok = 2 * T
        idx = torch.randint(0, V, (2, T), device=AYGIT)
        with FlopCounterMode(display=False) as fi, torch.no_grad():
            model(idx)
        with FlopCounterMode(display=False) as ft:
            _, kayip = model(idx, idx)
            kayip.backward()
        ileri, toplam = fi.get_total_flops(), ft.get_total_flops()
        beklenen = tok * (2 * N + 4 * M * T * d + 2 * d * V)
        esit(f"  d={d}: ileri ölçüm = token*(2N + 4MTd + 2dV)", ileri, beklenen)
        dik = tok * 4 * M * T * d                                  # dikkat QK^T ve AV (ileri)
        # toplam = 3*(2N + 2dV)*tok + dik*(1 + r)  ->  dikkatin geri/ileri oranı r
        r = (toplam - 3 * tok * (2 * N + 2 * d * V)) / dik - 1
        print(f"{d:>4} {M:>2} {N:>11,} {ileri / tok:>12,.0f} {beklenen / tok:>14,.0f} {(toplam - ileri) / ileri:>10.3f} "
              f"{r:>17.3f} {toplam / (6 * N * tok):>11.3f}")
        del model
    print("toplam/(6N) 1'den büyük: 6N yalnız matris parametresini sayar; çıkış başı (2dV) ve dikkat (4MTd) eklenir.")
    print(f"dikkat/matris oranı = 4MTd/(2N) -> d=64,M=2: {4 * 2 * T * 64 / (2 * n_matris(64, 2)):.3f}; "
          f"d=384,M=6: {4 * 6 * T * 384 / (2 * n_matris(384, 6)):.3f}")


def bolum_veri():
    baslik("2. Veri ve model boyutları")
    kok, n_dosya, egitim, ke, dogr, kd = veri_kur()
    print(f"kaynak: {kok.name}/**/*.py, toplam {n_dosya} dosya; crc32(yol) % 20 == 0 -> doğrulama")
    print(f"eğitim: {len(egitim):,} bayt ({ke} dosya); doğrulama: {len(dogr):,} bayt ({kd} dosya)")
    npen = (len(egitim) - 1) // T
    print(f"eğitim pencereleri (T={T}): {npen:,}; en uzun koşu 3200 adım x {B} = {3200 * B:,} pencere gerektirir (yerine koymadan çekilir): {'yeterli' if 3200 * B <= npen else 'YETERSİZ'}")
    sayim = np.bincount(egitim, minlength=V).astype(np.float64) + 1
    olasilik = sayim / sayim.sum()
    dv = np.bincount(dogr[1:], minlength=V)
    tek_kayip = float(-(dv * np.log(olasilik)).sum() / dv.sum())
    print(f"tekdüze tahmin ln 256 = {math.log(V):.4f} nat/bayt; tek-bayt (unigram) tahmin: doğrulama {tek_kayip:.4f}")
    print("model: Ders 0008 GPT (RMSNorm, RoPE, SwiGLU, bağlı gömme), başlık boyutu 24-32; token = bayt; S5 = 0008'in boyutu")
    print(f"{'boyut':>5} {'d':>4} {'h':>3} {'M':>2} {'h_ff':>5} {'N (matris)':>11} {'gömme V*d':>10} {'toplam':>10} {'toplam/N':>8}")
    for ad, (d, h, M) in zip(["T0", "T1"] + [f"S{i}" for i in range(6)], KUCUK + BOYUTLAR):
        m = g.GPT(V, d, h, M)
        N = n_matris(d, M)
        top = g.numel(m)
        print(f"  {ad}  {d:>4} {h:>3} {M:>2} {swiglu_gizli(d):>5} {N:>11,} {V * d:>10,} {top:>10,} {top / N:>8.3f}")
    print(f"adım başına token = {B} x {T} = {TOK_ADIM:,}; N, gömmesiz matris parametresidir (Kaplan'ın N tanımı)")
    return (torch.from_numpy(egitim).to(AYGIT), torch.from_numpy(dogr).to(AYGIT), npen)


def lr_en_iyi(lrler, kayiplar):
    """Izgaradaki en iyi noktanın iki yanındaki komşularla ln(lr) üzerinde parabol; içerideyse parabolün tabanı."""
    k = int(np.argmin([x if x == x else 1e9 for x in kayiplar]))
    if 0 < k < len(lrler) - 1:
        p2, p1, _ = np.polyfit(np.log(lrler[k - 1:k + 2]), kayiplar[k - 1:k + 2], 2)
        if p2 > 0:
            return math.exp(-p1 / (2 * p2)), lrler[k]
    return lrler[k], lrler[k]


def bolum_lr(egitim, val, npen):
    baslik("3. Öğrenme oranı ve boyut: en iyi lr genişlikle kayar (µP fikrinin motivasyonu)")
    adim = olc(100)
    sizes = [0, 2, 4]
    print(f"S0, S2, S4; {adim} adım ({adim * TOK_ADIM:,} token), tohum 0; lr ızgarası {LR_IZGARA} (diğer her şey aynı)")
    res = {}
    for i in sizes:
        for lr in LR_IZGARA:
            res[(i, lr)] = egit(BOYUTLAR[i], adim, 0, egitim, val, npen, lr=lr)["kayip"]
        print(f"  S{i} (d = {BOYUTLAR[i][0]:>3}): " + " | ".join(f"lr {lr:.0e}: {res[(i, lr)]:.4f}" for lr in LR_IZGARA))
    d_ler, en = [], []
    for i in sizes:
        opt, izgara = lr_en_iyi(LR_IZGARA, [res[(i, lr)] for lr in LR_IZGARA])
        d_ler.append(BOYUTLAR[i][0])
        en.append(opt)
        print(f"  S{i}: ızgaradaki en iyi {izgara:.0e}; parabolle en iyi lr = {opt:.2e}")
    b, a = np.polyfit(np.log(d_ler), np.log(en), 1)
    LRK.update(a=float(a), b=float(b))
    print(f"kural: ln lr = a + b ln d; a = {a:.4f}, b = {b:.4f} (lr ~ d^{b:.2f}); [5e-4, 8e-3] aralığına kırpılır")
    print("kuralın verdiği lr: " + ", ".join(f"d={d}: {lr_kural(d):.2e}" for d in [32, 48, 64, 96, 128, 192, 256, 384]))
    return res


def bolum_sabit_butce(egitim, val, npen):
    baslik("4. Sabit token bütçesiyle boyut taraması (Kaplan benzeri)")
    adim = olc(ADIM0)
    print(f"bütçe D0 = {adim} adım x {TOK_ADIM:,} = {adim * TOK_ADIM:,} token; her boyut 2 tohum (0, 1); "
          f"lr = kural (Bölüm 3), kosinüs lr/10'a (çizelge uzunluğu = adım), warmup %5, AdamW wd {WD}, klip {KLIP}, bfloat16")
    sonuc = {}
    for i, cfg in enumerate(BOYUTLAR):
        for tohum in (0, 1):
            sonuc[(i, tohum)] = egit(cfg, adim, tohum, egitim, val, npen)
            r = sonuc[(i, tohum)]
            print(f"  S{i} tohum {tohum}: N {r['N']:>10,} | lr {r['lr']:.2e} | eğitim {r['egitim_kayip']:.4f} | doğrulama {r['kayip']:.4f} "
                  f"| doğruluk {r['dogruluk']:.4f} | {r['sure']:5.1f} s | {r['D'] / r['sure'] / 1e3:6.0f} bin token/s")
    return sonuc


def bolum_boyut_yasasi(sonuc):
    baslik("5. L(N) kuvvet yasası: uydur, sonraki boyutu tahmin et")
    n = len(BOYUTLAR)
    N = np.array([sonuc[(i, 0)]["N"] for i in range(n)], dtype=np.float64)
    L = np.array([[sonuc[(i, s)]["kayip"] for s in (0, 1)] for i in range(n)])
    ort, std = L.mean(1), L.std(1, ddof=1)
    print("boyut |  N (matris) | doğrulama kaybı (ort ± std, 2 tohum) | ln N | ln L")
    for i in range(n):
        print(f"  S{i}  | {N[i]:>11,.0f} | {ort[i]:.4f} ± {std[i]:.4f} | {math.log(N[i]):.4f} | {math.log(ort[i]):.4f}")
    print(f"tohum std'lerinin ortalaması: {std.mean():.4f} nat/bayt")
    sonuclar = {}
    for ad, ilk_n in (("S5'i S0..S4'ten", n - 1), ("S4'ü S0..S3'ten", n - 2)):
        Nf, Lf = N[:ilk_n], ort[:ilk_n]
        hedef = ilk_n
        al, Nc = guc_yasasi(Nf, Lf)
        c, al2, Nc2 = guc_yasasi_ofsetli(Nf, Lf)
        t1 = (Nc / N[hedef]) ** al
        t2 = c + (Nc2 / N[hedef]) ** al2
        print(f"\n{ad} tahmin ({ilk_n} nokta uydurma):")
        print(f"  saf kuvvet yasası  L = (Nc/N)^alfa : alfa = {al:.4f}, Nc = {Nc:.4g} -> tahmin {t1:.4f}; "
              f"ölçüm {ort[hedef]:.4f} ± {std[hedef]:.4f}; hata {t1 - ort[hedef]:+.4f} ({100 * (t1 / ort[hedef] - 1):+.2f} %)")
        print(f"  ofsetli            L = c + (Nc/N)^alfa : c = {c:.4f}, alfa = {al2:.4f}, Nc = {Nc2:.4g} -> tahmin {t2:.4f}; "
              f"hata {t2 - ort[hedef]:+.4f} ({100 * (t2 / ort[hedef] - 1):+.2f} %)")
        sonuclar[hedef] = (al, Nc, c, al2, Nc2, t1, t2)
    # log-log doğrusallık: R^2 (ilk 5 nokta)
    x, y = np.log(N[:5]), np.log(ort[:5])
    egim, kesen = np.polyfit(x, y, 1)
    r2 = 1 - np.sum((y - (egim * x + kesen)) ** 2) / np.sum((y - y.mean()) ** 2)
    print(f"\nlog-log doğrusu (S0..S4): eğim {egim:.4f}, R^2 = {r2:.4f}; N iki katına çıkınca L, 2^{egim:.4f} = {2 ** egim:.4f} katı")
    print(f"yerel eğim (ardışık boyutlar): " + ", ".join(
        f"S{i}->S{i + 1}: {(math.log(ort[i + 1]) - math.log(ort[i])) / (math.log(N[i + 1]) - math.log(N[i])):.4f}" for i in range(n - 1)))
    return N, ort, std, sonuclar


def bolum_isoflop(egitim, val, npen):
    baslik("6. IsoFLOP koşuları: sabit C = 6ND, N değişir (Chinchilla Yaklaşım 2)")
    kosular = []
    for C in ISO_C:
        for i, (d, h, M) in enumerate(ISO_BOYUT):
            N = n_matris(d, M)
            ham = C / (6 * N * TOK_ADIM)
            if 36 <= ham <= 3200:
                kosular.append((C, i, int(round(ham))))
    toplam_adim = sum(k[2] for k in kosular)
    print(f"{len(kosular)} koşu, toplam {toplam_adim} adım = {toplam_adim * TOK_ADIM / 1e6:.1f} milyon token; "
          f"koşu kuralı: adım = C/(6 N {TOK_ADIM}) en yakın tamsayı, 36 <= adım <= 3200; tohum 0; lr = kural")
    iso = {}
    for C, i, adim in kosular:
        r = egit(ISO_BOYUT[i], olc(adim), 0, egitim, val, npen)
        iso[(C, i)] = r
        Cg = 6 * r["N"] * r["D"]
        print(f"  C={C:.0e} {ISO_AD[i]}: N {r['N']:>10,} adım {r['adim']:>5} D {r['D'] / 1e6:6.2f} M | gerçek 6ND = {Cg:.3e} "
              f"| D/N {r['D'] / r['N']:7.2f} | doğrulama {r['kayip']:.4f}")
    print("\nparabol uydurma (her C için): L = p0 + p1 x + p2 x^2, x = ln N; N* = exp(-p1/(2 p2))")
    paraboller = {}
    for C in ISO_C:
        liste = [(iso[(C, i)]["N"], iso[(C, i)]["kayip"], iso[(C, i)]["D"]) for i in range(len(ISO_BOYUT)) if (C, i) in iso]
        if len(liste) < 3:
            continue
        x = np.log([a[0] for a in liste])
        y = np.array([a[1] for a in liste])
        p2, p1, p0 = np.polyfit(x, y, 2)
        if p2 > 0:
            xs = -p1 / (2 * p2)
            ns = math.exp(xs)
            ls = p0 + p1 * xs + p2 * xs * xs
            iceride = x.min() <= xs <= x.max()
            paraboller[C] = (p0, p1, p2, ns, ls)
            print(f"  C={C:.0e}: {len(liste)} nokta, p2 = {p2:+.4f}; N* = {ns:,.0f}; D* = C/(6N*) = {C / (6 * ns) / 1e6:.2f} M; "
                  f"D*/N* = {C / (6 * ns) / ns:.1f}; L(N*) = {ls:.4f}; en küçük ölçülen kayıp {y.min():.4f}; "
                  f"N* aralıkta: {'evet' if iceride else 'hayır (dışarıdan çıkarım)'}")
        else:
            print(f"  C={C:.0e}: p2 = {p2:+.4f} <= 0: çukur yok (en iyi N uç noktada)")
    return iso, paraboller


def bolum_yuzey(sonuc, iso, paraboller, N, ort):
    baslik("7. Chinchilla yüzeyi L(N,D) = E + A/N^alfa + B/D^beta (Yaklaşım 3) ve Lagrange çözümü")
    n = len(BOYUTLAR)
    nok = []                                            # (N, D, L); S5 yüzey uydurmasının dışında
    for i in range(n - 1):
        for s in (0, 1):
            r = sonuc[(i, s)]
            nok.append((r["N"], r["D"], r["kayip"]))
    for r in iso.values():
        nok.append((r["N"], r["D"], r["kayip"]))
    nok = np.array(nok, dtype=np.float64)
    print(f"uydurma noktası: {len(nok)} ((N, D, L): S0..S4 sabit bütçe x 2 tohum + {len(iso)} IsoFLOP koşusu); S5 dışarıda")
    print("not: E >= 0, A >= 0, B >= 0 kısıtı var; E sınırda (0) çıkarsa veri aralığı E'yi belirlemiyor demektir")
    p = chinchilla_yuzey(nok[:, 0], nok[:, 1], nok[:, 2])
    bag = np.abs(yuzey_L(p, nok[:, 0], nok[:, 1]) / nok[:, 2] - 1)
    print(f"uydurma: E = {p['E']:.4f}, A = {p['A']:.4g}, alfa = {p['alfa']:.4f}, B = {p['B']:.4g}, beta = {p['beta']:.4f}")
    print(f"göreli hata: ortalama %{100 * bag.mean():.2f}, en büyük %{100 * bag.max():.2f}")
    d5 = BOYUTLAR[5]
    N5, D5 = n_matris(d5[0], d5[2]), olc(ADIM0) * TOK_ADIM
    t5 = yuzey_L(p, N5, D5)
    print(f"S5 (N = {N5:,}, D = {D5:,}) için yüzey tahmini {t5:.4f}; ölçüm {ort[5]:.4f}; hata {t5 - ort[5]:+.4f} "
          f"({100 * (t5 / ort[5] - 1):+.2f} %)")
    print("\nLagrange: 6 N D = C altında minimum: alfa A N^-alfa = beta B D^-beta (iki indirgenebilir terimin oranı)")
    print("kapalı çözüm: G = (alfa A/(beta B))^(1/(alfa+beta)), a = beta/(alfa+beta), b = alfa/(alfa+beta); N* = G (C/6)^a, D* = (C/6)^b / G")
    print(f"{'C':>8} {'N* (kapalı)':>12} {'N* (sayısal)':>13} {'D* (kapalı)':>12} {'D/N':>6} {'L̂(N*,D*)':>10} "
          f"{'N* parabol':>11} {'terim oranı alfa A N^-a / beta B D^-b':>38}")
    for C in ISO_C:
        Ns, Ds, G, a, b = kapali_cozum(p, C)
        Ng = np.exp(np.linspace(math.log(1e4), math.log(5e7), 200001))
        Lg = yuzey_L(p, Ng, C / (6 * Ng))
        Nsay = Ng[np.argmin(Lg)]
        t1 = p["alfa"] * p["A"] * Ns ** -p["alfa"]
        t2 = p["beta"] * p["B"] * Ds ** -p["beta"]
        par = f"{paraboller[C][3]:,.0f}" if C in paraboller else "-"
        print(f"{C:>8.0e} {Ns:>12,.0f} {Nsay:>13,.0f} {Ds:>12,.4g} {Ds / Ns:>6.1f} {yuzey_L(p, Ns, Ds):>10.4f} {par:>11} "
              f"{t1:.5f} / {t2:.5f}")
    G = kapali_cozum(p, 1.0)[2]
    a, b = kapali_cozum(p, 1.0)[3:]
    print(f"G = {G:.4f}, a = {a:.4f}, b = {b:.4f}; a + b = {a + b:.4f}; N* ~ C^{a:.3f}, D* ~ C^{b:.3f}")
    # 10 kat hesapta N* ve D* kaç kat artar
    n1, d1, *_ = kapali_cozum(p, 3e13)
    n2, d2, *_ = kapali_cozum(p, 3e14)
    print(f"C 10 kat artınca: N* x{n2 / n1:.3f} (10^a = {10 ** a:.3f}), D* x{d2 / d1:.3f} (10^b = {10 ** b:.3f}); çarpım = {n2 * d2 / (n1 * d1):.3f}")
    # yüzey uzantısı: C = 3e14'te N*, D* (ölçüm yok, uzatma)
    print(f"uzatma (ölçüm yok): C = 3e14 için N* = {n2:,.0f}, D* = {d2:,.4g}; 0010 deneyinin en büyük koşusu 6ND = "
          f"{6 * n_matris(384, 6) * TOK_ADIM * olc(ADIM0):.2e}")
    return p


def bolum_yayimlanmis():
    baslik("8. Yayımlanmış sabitlerle elle örnek: C = 1e21 FLOP (Chinchilla denk. (10))")
    E, A, B_, al, be = 1.69, 406.4, 410.7, 0.34, 0.28
    p = dict(E=E, A=A, B=B_, alfa=al, beta=be)
    C = 1e21
    print(f"sabitler: E = {E}, A = {A}, B = {B_}, alfa = {al}, beta = {be}")
    print(f"alfa + beta = {al + be:.2f}; a = beta/(alfa+beta) = {be / (al + be):.6f}; b = alfa/(alfa+beta) = {al / (al + be):.6f}")
    print(f"alfa A = {al * A:.4f}; beta B = {be * B_:.4f}; oran = {al * A / (be * B_):.6f}")
    G = (al * A / (be * B_)) ** (1 / (al + be))
    print(f"ln oran = {math.log(al * A / (be * B_)):.6f}; 1/(alfa+beta) = {1 / (al + be):.6f}; G = exp({math.log(al * A / (be * B_)) / (al + be):.6f}) = {G:.6f}")
    c6 = C / 6
    a, b = be / (al + be), al / (al + be)
    print(f"C/6 = {c6:.6e}; ln(C/6) = {math.log(c6):.6f}; a ln(C/6) = {a * math.log(c6):.6f}; (C/6)^a = {c6 ** a:.6e}")
    Ns, Ds, *_ = kapali_cozum(p, C)
    print(f"N* = G (C/6)^a = {Ns:.6e} ({Ns / 1e9:.3f} milyar); D* = C/(6N*) = {C / (6 * Ns):.6e}; (C/6)^b/G = {Ds:.6e} ({Ds / 1e9:.1f} milyar)")
    print(f"D*/N* = {Ds / Ns:.2f}; 6 N* D* = {6 * Ns * Ds:.4e}")
    terim_N, terim_D = A * Ns ** -al, B_ * Ds ** -be
    print(f"kayıp terimleri: A/N^alfa = {terim_N:.6f}, B/D^beta = {terim_D:.6f}, E = {E}; L̂ = {E + terim_N + terim_D:.6f}")
    print(f"optimumda alfa*A/N^alfa = {al * terim_N:.6f} ; beta*B/D^beta = {be * terim_D:.6f} (eşit)")
    # 20 kuralı ile karşılaştırma
    N20 = math.sqrt(C / 120)
    D20 = 20 * N20
    L20 = yuzey_L(p, N20, D20)
    print(f"D = 20 N kuralı: N = sqrt(C/120) = {N20:.4e}, D = {D20:.4e}; L̂ = {L20:.6f} (kapalı çözümden {L20 - (E + terim_N + terim_D):+.6f} fazla)")
    print(f"Yaklaşım 1/2 üssü a = 0.49-0.50 iken: N ~ {math.sqrt(C / 120) / 1e9:.2f} milyar; Yaklaşım 3 sabitleri bu C'de daha küçük N, daha çok D verir")
    # Tablo 3 doğrulaması
    print("\nChinchilla Tablo 3 (Yaklaşım 1): 6 N D = FLOP mu? D/N kaçtır?")
    tablo = [(400e6, 1.92e19, 8.0e9), (1e9, 1.21e20, 20.2e9), (10e9, 1.23e22, 205.1e9), (67e9, 5.76e23, 1.5e12),
             (175e9, 3.85e24, 3.7e12), (280e9, 9.90e24, 5.9e12), (520e9, 3.43e25, 11.0e12), (1e12, 1.27e26, 21.2e12),
             (10e12, 1.30e28, 216.2e12)]
    for n_, f_, d_ in tablo:
        print(f"  N = {n_:9.3g}  tablo FLOP = {f_:.2e}  6ND = {6 * n_ * d_:.3e}  oran {6 * n_ * d_ / f_:.3f}  D/N = {d_ / n_:.1f}")
    # Gopher ve Chinchilla
    print("\nGopher (280B, 300B token) ve Chinchilla (70B, 1.4T token): aynı hesap C ~ 5.76e23")
    for ad, n_, d_ in (("Gopher", 280e9, 300e9), ("Chinchilla", 70e9, 1.4e12)):
        print(f"  {ad:10s} 6ND = {6 * n_ * d_:.3e}; D/N = {d_ / n_:.1f}; L̂ = {yuzey_L(p, n_, d_):.4f} "
              f"(terimler: {A * n_ ** -al:.4f} + {B_ * d_ ** -be:.4f} + {E})")
    Nc_, Dc_, *_ = kapali_cozum(p, 5.76e23)
    print(f"  denk. (10) sabitleriyle C = 5.76e23 için kapalı çözüm: N* = {Nc_ / 1e9:.1f} milyar, D* = {Dc_ / 1e12:.2f} trilyon; "
          f"L̂ = {yuzey_L(p, Nc_, Dc_):.4f}")
    # GPT-3
    print(f"GPT-3 (175B, 300B token): D/N = {300e9 / 175e9:.2f}; 6ND = {6 * 175e9 * 300e9:.3e}; L̂ = {yuzey_L(p, 175e9, 300e9):.4f}")
    return p


def bolum_cikarim(p):
    baslik("9. Çıkarım maliyeti ve fazla eğitim (over-training)")
    print("toplam maliyet J = 6 N D (eğitim) + 2 N Q (Q: ömür boyu üretilen token); hedef kayıp L* sabit")
    Ls = 1.94
    al, be, E, A, B_ = p["alfa"], p["beta"], p["E"], p["A"], p["B"]
    print(f"sabitler: Chinchilla denk. (10); L* = {Ls}; N için tarama 1e9..1e13; D(N) = (B/(L* - E - A N^-alfa))^(1/beta)")
    Ng = np.exp(np.linspace(math.log(1.5e9), math.log(1e13), 400001))
    fark = Ls - E - A * Ng ** -al
    gecerli = fark > 0
    Ng = Ng[gecerli]
    Dg = (B_ / fark[gecerli]) ** (1 / be)
    print(f"{'Q (token)':>10} {'N_opt':>10} {'D_opt':>11} {'D/N':>7} {'eğitim 6ND':>11} {'çıkarım 2NQ':>12} {'toplam':>11} {'Q=0 optimumuna göre toplam':>27}")
    j0 = None
    for Q in (0.0, 1e12, 1e13, 1e14, 1e15):
        J = 6 * Ng * Dg + 2 * Ng * Q
        k = int(np.argmin(J))
        if j0 is None:
            j0 = J[k]
            n0, d0 = Ng[k], Dg[k]
        tek = 6 * n0 * d0 + 2 * n0 * Q
        print(f"{Q:>10.0e} {Ng[k]:>10.3e} {Dg[k]:>11.3e} {Dg[k] / Ng[k]:>7.1f} {6 * Ng[k] * Dg[k]:>11.3e} {2 * Ng[k] * Q:>12.3e} "
              f"{J[k]:>11.3e} {J[k] / tek:>27.3f}")
    print("son sütun: aynı L* için, Q=0 optimumundaki (N, D) çifti yerine bu Q'nun optimumunu seçmenin toplam maliyet oranı")
    print(f"Q=0 optimumu: N = {n0:.3e}, D = {d0:.3e}, D/N = {d0 / n0:.1f}; kontrol L̂ = {yuzey_L(p, n0, d0):.4f}")


def bolum_cizelge(egitim, val, npen, sonuc):
    baslik("10. Çizelge yanlılığı: uzun kosinüs çizelgesinin ortasındaki kayıp ile kısa çizelgenin sonu")
    yarim = olc(ADIM0)
    kat = 3
    print(f"S0 ve S1, tohum 0, aynı ilk durum ve aynı veri sırası; A: {kat * yarim} adımlık çizelgenin {yarim}. adımındaki kayıp; "
          f"B: {yarim} adımlık çizelgenin sonu (Bölüm 4'teki koşu)")
    sonuclar = []
    for i in (0, 1):
        uzun = egit(BOYUTLAR[i], kat * yarim, 0, egitim, val, npen, ara=(yarim,))
        kisa = sonuc[(i, 0)]
        a, b = uzun["ara"][yarim], kisa["kayip"]
        print(f"  S{i} (N = {kisa['N']:,}, D/N = {kisa['D'] / kisa['N']:.1f}): A = {a:.4f}  B = {b:.4f}  fark A - B = {a - b:+.4f} nat/bayt; "
              f"A'nın {kat * yarim}. adımdaki kaybı {uzun['kayip']:.4f}")
        sonuclar.append((i, a, b, uzun["kayip"]))
    return sonuclar


def bolum_ortaya_cikan(sonuc, N):
    baslik("11. Ölçüt seçimi: düzgün kayıp, keskin görünen alt görev başarısı")
    print("alt görev: sonraki k baytı birden doğru bilmek (ilk tahmin, doğrulama kümesinin tamamı, tohum 0)")
    print(f"{'boyut':>5} {'N':>11} {'kayıp':>7} {'doğruluk p':>11} {'p^4':>8} {'ölçülen k=4':>12} {'p^8':>8} {'ölçülen k=8':>12}")
    sat = []
    for i in range(len(BOYUTLAR)):
        r = sonuc[(i, 0)]
        p_ = r["dogruluk"]
        sat.append((r["kayip"], p_, r["p4"], r["p8"]))
        print(f"  S{i} {r['N']:>11,} {r['kayip']:>7.4f} {p_:>11.4f} {p_ ** 4:>8.4f} {r['p4']:>12.4f} {p_ ** 8:>8.5f} {r['p8']:>12.5f}")
    ilk, son = sat[0], sat[-1]
    print(f"S0 -> S5: kayıp x{son[0] / ilk[0]:.3f}; doğruluk x{son[1] / ilk[1]:.3f}; k=4 başarısı x{son[2] / max(ilk[2], 1e-9):.2f}; "
          f"k=8 başarısı x{son[3] / max(ilk[3], 1e-9):.2f}")
    return sat


def ciz(N, ort, std, sonuclar, iso, paraboller, p, lr_sonuc, sat, cizelge):
    n = len(BOYUTLAR)
    # --- şekil 1: boyut yasası
    fig, ek = plt.subplots(1, 2, figsize=(11, 4.2))
    xs = np.exp(np.linspace(math.log(N[0] * 0.8), math.log(N[-1] * 1.3), 200))
    al, Nc, c, al2, Nc2, t1, t2 = sonuclar[n - 1]
    ek[0].errorbar(N[:5], ort[:5], std[:5], fmt="o", color="#1f77b4", capsize=3, label="uydurmada kullanılan (S0..S4)")
    ek[0].errorbar(N[5:], ort[5:], std[5:], fmt="s", color="#d62728", capsize=3, label="ölçüm (S5, uydurmada yok)")
    ek[0].plot(xs, (Nc / xs) ** al, "--", color="#888", label=f"saf kuvvet yasası, alfa = {al:.3f}")
    ek[0].plot(xs, c + (Nc2 / xs) ** al2, "-", color="#2ca02c", label=f"ofsetli, c = {c:.3f}, alfa = {al2:.3f}")
    ek[0].plot([N[5]], [t1], "x", color="#888", ms=10, mew=2)
    ek[0].plot([N[5]], [t2], "x", color="#2ca02c", ms=10, mew=2)
    ek[0].set_xscale("log"); ek[0].set_yscale("log")
    ek[0].set_xlabel("N (gömmesiz matris parametresi)"); ek[0].set_ylabel("doğrulama kaybı (nat/bayt)")
    ek[0].set_title("Sabit token bütçesi: L(N)"); ek[0].legend(fontsize=8); ek[0].grid(alpha=0.3, which="both")
    ek[1].plot(N, ort - c, "o-", color="#2ca02c", label="L - c")
    ek[1].plot(xs, (Nc2 / xs) ** al2, "--", color="#888", label="(Nc/N)^alfa")
    ek[1].set_xscale("log"); ek[1].set_yscale("log")
    ek[1].set_xlabel("N"); ek[1].set_ylabel("L - c"); ek[1].set_title("Ofset çıkarılınca log-log doğru")
    ek[1].legend(fontsize=8); ek[1].grid(alpha=0.3, which="both")
    fig.tight_layout(); fig.savefig(CIKTI / "0010_boyut_yasasi.png", dpi=130); plt.close(fig)
    # --- şekil 2: IsoFLOP
    fig, ek = plt.subplots(1, 2, figsize=(11, 4.2))
    renk = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    for k, C in enumerate(ISO_C):
        pts = sorted((iso[(C, i)]["N"], iso[(C, i)]["kayip"]) for i in range(len(ISO_BOYUT)) if (C, i) in iso)
        ek[0].plot([a for a, _ in pts], [b for _, b in pts], "o", color=renk[k], label=f"C = {C:.0e}")
        if C in paraboller:
            p0, p1, p2, ns, ls = paraboller[C]
            xx = np.linspace(math.log(pts[0][0]), math.log(pts[-1][0]), 100)
            ek[0].plot(np.exp(xx), p0 + p1 * xx + p2 * xx ** 2, "-", color=renk[k], alpha=0.6)
            ek[0].plot([ns], [ls], "*", color=renk[k], ms=14, mec="k")
    ek[0].set_xscale("log"); ek[0].set_xlabel("N"); ek[0].set_ylabel("doğrulama kaybı")
    ek[0].set_title("IsoFLOP: sabit C, N değişir (yıldız = parabol en iyisi)"); ek[0].legend(fontsize=8); ek[0].grid(alpha=0.3, which="both")
    Cs = np.exp(np.linspace(math.log(2e12), math.log(1e14), 50))
    Nopt = [kapali_cozum(p, C)[0] for C in Cs]
    Dopt = [kapali_cozum(p, C)[1] for C in Cs]
    ek[1].loglog(Cs, Nopt, "-", color="#1f77b4", label="N*(C) kapalı çözüm")
    ek[1].loglog(Cs, Dopt, "-", color="#d62728", label="D*(C) kapalı çözüm")
    for k, C in enumerate(ISO_C):
        if C in paraboller:
            ek[1].plot([C], [paraboller[C][3]], "*", color="#1f77b4", ms=12, mec="k")
            ek[1].plot([C], [C / (6 * paraboller[C][3])], "*", color="#d62728", ms=12, mec="k")
    ek[1].set_xlabel("C (FLOP)"); ek[1].set_ylabel("N*, D*"); ek[1].set_title("Uydurulan yüzeyden N*(C), D*(C)")
    ek[1].legend(fontsize=8); ek[1].grid(alpha=0.3, which="both")
    fig.tight_layout(); fig.savefig(CIKTI / "0010_isoflop.png", dpi=130); plt.close(fig)
    # --- şekil 3: lr, ölçüt, çizelge
    fig, ek = plt.subplots(1, 3, figsize=(14, 4.0))
    for i, rn in ((0, "#1f77b4"), (2, "#2ca02c"), (4, "#d62728")):
        ek[0].plot(LR_IZGARA, [lr_sonuc[(i, lr)] for lr in LR_IZGARA], "o-", color=rn, label=f"S{i} (d = {BOYUTLAR[i][0]})")
    ek[0].set_xscale("log"); ek[0].set_xlabel("öğrenme oranı"); ek[0].set_ylabel("doğrulama kaybı")
    ek[0].set_title("En iyi lr genişlikle kayar (100 adım)"); ek[0].legend(); ek[0].grid(alpha=0.3, which="both")
    ek[1].plot(N, [s[1] for s in sat], "o-", label="k=1 (doğruluk)")
    ek[1].plot(N, [s[2] for s in sat], "s-", label="k=4 ardışık bayt")
    ek[1].plot(N, [s[3] for s in sat], "^-", label="k=8 ardışık bayt")
    ek[1].set_xscale("log"); ek[1].set_xlabel("N"); ek[1].set_ylabel("başarı oranı")
    ek[1].set_title("Aynı modeller, farklı ölçüt"); ek[1].legend(fontsize=8); ek[1].grid(alpha=0.3, which="both")
    xk = np.arange(len(cizelge))
    ek[2].bar(xk - 0.2, [c[1] for c in cizelge], 0.4, color="#ff7f0e", label="A: uzun çizelgenin ortası")
    ek[2].bar(xk + 0.2, [c[2] for c in cizelge], 0.4, color="#2ca02c", label="B: kısa çizelgenin sonu")
    ek[2].set_xticks(xk)
    ek[2].set_xticklabels([f"S{c[0]}" for c in cizelge])
    ek[2].set_ylim(min(min(c[1], c[2]) for c in cizelge) * 0.9, None)
    ek[2].set_ylabel("doğrulama kaybı"); ek[2].set_title("Çizelge uzunluğu (aynı adım sayısı)"); ek[2].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(CIKTI / "0010_lr_ve_olcut.png", dpi=130); plt.close(fig)
    print("PNG: 0010_boyut_yasasi.png 0010_isoflop.png 0010_lr_ve_olcut.png")


def main():
    t0 = time.perf_counter()
    torch.backends.cuda.matmul.allow_tf32 = True
    gpu_adi = torch.cuda.get_device_name(0) if AYGIT == "cuda" else "cpu"
    print(f"Python {platform.python_version()}, torch {torch.__version__}, aygıt {gpu_adi}"
          f"{' [HIZLI: adımlar 1/10]' if HIZLI else ''}")
    bolum_flop()
    egitim, val, npen = bolum_veri()
    lr_sonuc = bolum_lr(egitim, val, npen)
    sonuc = bolum_sabit_butce(egitim, val, npen)
    N, ort, std, sonuclar = bolum_boyut_yasasi(sonuc)
    iso, paraboller = bolum_isoflop(egitim, val, npen)
    p = bolum_yuzey(sonuc, iso, paraboller, N, ort)
    yayin = bolum_yayimlanmis()
    bolum_cikarim(yayin)
    cizelge = bolum_cizelge(egitim, val, npen, sonuc)
    sat = bolum_ortaya_cikan(sonuc, N)
    baslik("12. Özet ve çizimler")
    ciz(N, ort, std, sonuclar, iso, paraboller, p, lr_sonuc, sat, cizelge)
    print(f"tepe GPU belleği: {(torch.cuda.max_memory_allocated() if AYGIT == 'cuda' else 0) / 2 ** 30:.2f} GiB; toplam süre {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
