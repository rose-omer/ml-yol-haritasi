"""Ders 0026 — Video üretimi: zamansal dikkat ve video difüzyonu.

Bölümler:
  1. Video verisinin şekli ve maliyeti: B x F x C x H x W, bayt sayıları.
  2. Elle örnek (float64): F = 2 kare, S = 2 token, d = 1; önce uzay, sonra zaman dikkati; alıcı alan.
  3. einops yeniden şekillendirme testleri; ayrıştırılmış dikkat = maskeli tam dikkat; alıcı alan.
  4. FLOP: formül, FlopCounterMode ile doğrulama, büyük yapılandırmalar tablosu (formül), bellek.
  5. Zamansal konum: permütasyon eşdeğerliği, sin-cos iç çarpımı yalnız farka bağlı.
  6. Nedensel 3B evrişim kodlayıcı (yapı testi, ağırlıklar rastgele): T' = 1 + (F-1)/4, ilk kare ayrı.
  7. Deney (sentetik hareketli MNIST, 8 kare, 20x20): kare-kare model, şişirme (zamansal bloklar sıfır kapılı),
     ayrıştırılmış ve tam 3B model; zamansal tutarlılık ölçütleri ve küçük FVD.
  8. Blok düzeyinde süre ve bellek ölçümü: tam ve ayrıştırılmış dikkat.
0018'den (baslik, tohum_sabitle), 0020'den (DiTBlok, yamala, yama_geri,
sincos_1d, sincos_2d) içe aktarılır.
Çalıştırma (GPU kuralı):
  python araclar/gpu_calistir.py asama-5/.venv-gpu/Scripts/python.exe -X utf8 asama-6/kod/0026_video_difuzyonu.py > asama-6/kod/cikti/0026_cikti.txt
"""
import copy
import importlib.util
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from torch.utils.flop_counter import FlopCounterMode

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

KOK = Path(__file__).resolve().parent
CIKTI = KOK / "cikti"
CIKTI.mkdir(exist_ok=True)
VERI = KOK.parent / "veri"
sys.stdout.reconfigure(encoding="utf-8")
T0 = time.time()
CIHAZ = "cuda" if torch.cuda.is_available() else "cpu"
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def yukle(ad, dosya):
    s = importlib.util.spec_from_file_location(ad, KOK / dosya)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


d20 = yukle("d20", "0020_dit_adaln_zero.py")
d18 = d20.d18
baslik, tohum_sabitle = d18.baslik, d18.tohum_sabitle
DiTBlok, yamala, yama_geri = d20.DiTBlok, d20.yamala, d20.yama_geri
sincos_1d, sincos_2d = d20.sincos_1d, d20.sincos_2d

# ---------------------------------------------------------------- ayarlar (tek yerde)
OLCEK = float(os.environ.get("OLCEK26", "1.0"))    # eğitim adımlarının çarpanı (hata ayıklama için küçült)
NF, KENAR, RAKAM, YAMA = 8, 20, 12, 4                        # kare, tuval, rakam boyu, yama
D, BAS, M = 128, 4, 3                                        # genişlik, kafa, uzay bloğu sayısı
BATCH, LR, EMA = 128, 1e-3, 0.995
ADIM_A, ADIM_B, ADIM_C, ADIM_D = [int(a * OLCEK) for a in (1500, 1500, 3000, 3000)]
N_URET, N_GERCEK, EULER = 512, 2000, 30


def istatistik(Fm):
    Fm = np.asarray(Fm, dtype=np.float64)
    return Fm.mean(0), np.cov(Fm, rowvar=False)


def frechet(mu1, S1, mu2, S2):
    """Fréchet uzaklığının karesi (Ders 0001'deki FID formülü): |mu1 - mu2|^2 + Tr(S1 + S2 - 2 (S1 S2)^(1/2))."""
    from scipy.linalg import sqrtm
    kok = np.real(sqrtm(S1 @ S2))
    fark = mu1 - mu2
    return float(fark @ fark + np.trace(S1) + np.trace(S2) - 2.0 * np.trace(kok))


def ham_dikkat(x, maske=None):
    """Q = K = V = x, tek kafa, öğrenilmiş izdüşüm yok: (..., n, d) -> (..., n, d). Maske: True = izin var."""
    s = x @ x.transpose(-1, -2) / math.sqrt(x.shape[-1])
    if maske is not None:
        s = s.masked_fill(~maske, float("-inf"))
    return torch.softmax(s, dim=-1) @ x


# ====================================================================== 1. şekil ve maliyet
def bolum1():
    baslik("1. Video verisinin şekli ve maliyeti")
    for ad, (f, h, w) in {"kısa klip": (25, 576, 1024), "5 sn, 24 kare/sn": (121, 576, 1024), "5 sn, 720p": (121, 720, 1280)}.items():
        ham = f * 3 * h * w
        gizil = f * 4 * (h // 8) * (w // 8)
        print(f"{ad:18s} F={f:3d} H={h} W={w}: piksel {ham / 1e6:8.1f} M sayı (uint8 {ham / 2**20:7.1f} MiB); "
              f"kare-başına 8x gizil (4 kanal) {gizil / 1e6:6.2f} M sayı (fp16 {gizil * 2 / 2**20:6.1f} MiB)")
    print("B = 1, tek video. Bir görüntü F = 1 kareli videodur: aynı şekil, aynı kod yolu.")


# ====================================================================== 2. elle örnek
def bolum2():
    baslik("2. Elle örnek (float64): F = 2 kare, S = 2 token, d = 1, Q = K = V = x")
    x = torch.tensor([[1.0, 0.0], [0.0, 2.0]], dtype=torch.float64).unsqueeze(-1)    # (F, S, d)
    print("x[f, s]: kare 0 = [1, 0]; kare 1 = [0, 2]")
    # uzay adımı: her kare kendi içinde
    for f in range(2):
        s = x[f] @ x[f].T
        a = torch.softmax(s, -1)
        print(f"  uzay, kare {f}: skorlar =\n{np.round(s.numpy(), 4)}\n    ağırlıklar =\n{np.round(a.numpy(), 4)}")
    y = ham_dikkat(x)                                    # (F, S, d): kare başına
    print("  uzay çıktısı y[f, s] =", np.round(y.squeeze(-1).numpy(), 5).tolist())
    # zaman adımı: her konum kendi içinde
    xt = y.transpose(0, 1)                               # (S, F, d)
    for s_ in range(2):
        sc = xt[s_] @ xt[s_].T
        a = torch.softmax(sc, -1)
        print(f"  zaman, konum {s_}: skorlar =\n{np.round(sc.numpy(), 5)}\n    ağırlıklar =\n{np.round(a.numpy(), 5)}")
    z = ham_dikkat(xt).transpose(0, 1)
    print("  zaman çıktısı z[f, s] =", np.round(z.squeeze(-1).numpy(), 5).tolist())
    # tam dikkat aynı 4 token üzerinde
    tam = ham_dikkat(x.reshape(1, 4, 1))
    print("  tam 3B dikkat (4 token birlikte) çıktısı =", np.round(tam.reshape(2, 2).numpy(), 5).tolist())
    # sayım: skor matrisi girdileri
    print(f"  skor girdileri: tam (F S)^2 = {(2 * 2) ** 2}; uzay F S^2 = {2 * 2 ** 2}; zaman S F^2 = {2 * 2 ** 2}; ayrıştırılmış toplam = {2 * 2 ** 2 + 2 * 2 ** 2}")
    print("  F = 3, S = 4 için: tam 144; uzay 3*16 = 48; zaman 4*9 = 36; ayrıştırılmış 84; oran 84/144 = %.4f; 1/F + 1/S = %.4f" % (84 / 144, 1 / 3 + 1 / 4))
    # alıcı alan (Jacobian): tek uzay adımı yalnız aynı kareyi görür; uzay + zaman hepsini görür
    J1 = torch.autograd.functional.jacobian(lambda a: ham_dikkat(a), x).reshape(4, 4)
    J2 = torch.autograd.functional.jacobian(lambda a: ham_dikkat(ham_dikkat(a).transpose(0, 1)).transpose(0, 1), x).reshape(4, 4)
    print("  Jacobian |dy[f,s] / dx[g,r]| (satır = (f,s), sütun = (g,r)), yalnız uzay adımı:")
    print(np.round(J1.abs().numpy(), 4))
    print("  uzay + zaman: en küçük |girdi| =", float(J2.abs().min()), "(0'dan büyük: her çıktı her girdiye bağlı)")
    print("  yalnız uzay: kare 0 çıktıları kare 1 girdilerinden bağımsız mı: ", bool(J1[:2, 2:].abs().max() == 0))


# ====================================================================== 3. einops ve maske eşdeğerliği
def bolum3():
    baslik("3. einops testleri ve ayrıştırılmış dikkat = maskeli tam dikkat (float64)")
    tohum_sabitle(0)
    B, Fk, Hh, Ww, C = 2, 4, 3, 5, 6
    x = torch.randn(B, Fk, Hh, Ww, C, dtype=torch.float64)
    S = Hh * Ww
    xs = rearrange(x, "b f h w c -> (b f) (h w) c")
    xt = rearrange(x, "b f h w c -> (b h w) f c")
    print(f"x şekli {tuple(x.shape)}; uzay görünümü {tuple(xs.shape)} = (B F, H W, C); zaman görünümü {tuple(xt.shape)} = (B H W, F, C)")
    geri_s = rearrange(xs, "(b f) (h w) c -> b f h w c", b=B, f=Fk, h=Hh)
    geri_t = rearrange(xt, "(b h w) f c -> b f h w c", b=B, h=Hh, w=Ww)
    print(f"gidiş-dönüş farkı: uzay {float((geri_s - x).abs().max()):.1e}; zaman {float((geri_t - x).abs().max()):.1e}")
    # elle indeksleme ile karşılaştırma
    b, f, h, w = 1, 2, 1, 3
    print(f"indeks kontrolü: xs[b F + f, h W + w] == x[b, f, h, w]: {bool(torch.equal(xs[b * Fk + f, h * Ww + w], x[b, f, h, w]))}; "
          f"xt[(b H + h) W + w, f] == x[b, f, h, w]: {bool(torch.equal(xt[(b * Hh + h) * Ww + w, f], x[b, f, h, w]))}")
    yanlis = x.reshape(B * S, Fk, C)                       # reshape ile 'zaman görünümü': (b f h w c) belleğinde f ekseni h w'den önce gelir
    print(f"hata gösterimi: x.reshape(B H W, F, C) şekli {tuple(yanlis.shape)} = doğru zaman görünümüyle aynı; "
          f"değerler farklı: en büyük fark {float((yanlis - xt).abs().max()):.2f}; yanlis[0, :, 0] = {np.round(yanlis[0, :, 0].numpy(), 2).tolist()} "
          f"(kare 0..3 değil, bellekte ardışık değerler)")
    # uzay dikkati = aynı kare maskesiyle tam dikkat
    xf = rearrange(x, "b f h w c -> b (f h w) c")
    kare = torch.arange(Fk).repeat_interleave(S)
    konum = torch.arange(S).repeat(Fk)
    m_uzay = kare[:, None] == kare[None, :]
    m_zaman = konum[:, None] == konum[None, :]
    yu = rearrange(ham_dikkat(xs), "(b f) (h w) c -> b (f h w) c", b=B, f=Fk, h=Hh)
    yz = rearrange(ham_dikkat(xt), "(b h w) f c -> b (f h w) c", b=B, h=Hh, w=Ww)
    print(f"uzay dikkati - maskeli tam dikkat (aynı kare): {float((yu - ham_dikkat(xf, m_uzay)).abs().max()):.1e}")
    print(f"zaman dikkati - maskeli tam dikkat (aynı konum): {float((yz - ham_dikkat(xf, m_zaman)).abs().max()):.1e}")
    print(f"tam dikkat maskesi: izinli çift sayısı (F S)^2 = {(Fk * S) ** 2}; uzay maskesi {int(m_uzay.sum())} = F S^2 = {Fk * S * S}; zaman maskesi {int(m_zaman.sum())} = S F^2 = {S * Fk * Fk}")
    # iki adımın erişimi: boolean matris çarpımı
    erisim = (m_zaman.double() @ m_uzay.double()) > 0
    print(f"iki adımlı erişim (zaman maskesi x uzay maskesi): doluluk {float(erisim.double().mean()):.3f} (1 = her token her tokene ulaşır)")
    sira_yok = (m_uzay.double() @ m_uzay.double()) > 0
    print(f"uzay-uzay iki adım: doluluk {float(sira_yok.double().mean()):.3f} (= 1/F = {1 / Fk:.3f}: kareler arası bilgi akmaz)")
    # tek adımlı çapraz kontrol: zaman -> uzay sırası da tam erişim
    print(f"zaman-uzay sırası: doluluk {float(((m_uzay.double() @ m_zaman.double()) > 0).double().mean()):.3f}")


# ====================================================================== 4. FLOP ve bellek
class HamBlok(nn.Module):
    """Tek kafalı dikkat bloğu (yalnız doğrusal izdüşümler ve iki matris çarpımı): FLOP sayımı için."""

    def __init__(self, d):
        super().__init__()
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.cik = nn.Linear(d, d, bias=False)

    def forward(self, x):
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        a = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1]), dim=-1)
        return self.cik(a @ v)


def mac_tam(f, s, d):
    n = f * s
    return 4 * n * d * d + 2 * n * n * d


def mac_ayrik(f, s, d):
    n = f * s
    return 8 * n * d * d + 2 * f * s * s * d + 2 * s * f * f * d


def bolum4():
    baslik("4. FLOP: formül, FlopCounterMode doğrulaması, büyük yapılandırmalar")
    print("Formül (MAC = çarpma-toplama; FLOP = 2 MAC): tam blok 4 N d^2 + 2 N^2 d, N = F S; ayrıştırılmış çift (uzay + zaman) 8 N d^2 + 2 F S^2 d + 2 S F^2 d.")
    print("(F, H, W, d)         formül FLOP  sayaç FLOP   tam: formül / sayaç   ayrıştırılmış: formül / sayaç")
    tohum_sabitle(0)
    ok = True
    for (f, h, w, d) in [(2, 2, 2, 8), (4, 4, 4, 16), (8, 6, 6, 32), (16, 4, 4, 32), (5, 7, 3, 24)]:
        s = h * w
        blok = HamBlok(d).double()
        x = torch.randn(1, f, h, w, d, dtype=torch.float64)
        with FlopCounterMode(display=False) as fc:
            blok(rearrange(x, "b f h w c -> b (f h w) c"))
        tam = fc.get_total_flops()
        with FlopCounterMode(display=False) as fc:
            blok(rearrange(x, "b f h w c -> (b f) (h w) c"))
            blok(rearrange(x, "b f h w c -> (b h w) f c"))
        ayr = fc.get_total_flops()
        ft, fa = 2 * mac_tam(f, s, d), 2 * mac_ayrik(f, s, d)
        ok &= (tam == ft) and (ayr == fa)
        print(f"({f:2d},{h},{w},{d:2d})  tam {ft:10d} / {tam:10d}  ayrıştırılmış {fa:10d} / {ayr:10d}")
    print(f"formül ve sayaç her yapılandırmada eşit mi: {ok}")
    print("\nBüyük yapılandırmalar (YALNIZ FORMÜL; d = 1152 (DiT-XL genişliği), 8x gizil, yama 2, blok başına):")
    print("ad                             F    S     N      tam GFLOP  ayrıştırılmış GFLOP  oran(1 tam)  oran(2 tam)   dikkat matrisi (tam, fp16, kafa başı)   uzay+zaman matrisleri")
    d = 1152
    satirlar = {
        "görüntü 576x1024": (1, 36 * 64),
        "25 kare, zamansal sıkıştırma yok": (25, 36 * 64),
        "25 kare, 4x sıkıştırma (F' = 7)": (7, 36 * 64),
        "121 kare, 4x sıkıştırma (F' = 31)": (31, 36 * 64),
        "121 kare, 720p, 4x (F' = 31)": (31, 45 * 80),
    }
    veri = []
    for ad, (f, s) in satirlar.items():
        n = f * s
        gt, ga = 2 * mac_tam(f, s, d) / 1e9, 2 * mac_ayrik(f, s, d) / 1e9
        mat = n * n * 2 / 2 ** 30
        mat_a = (f * s * s + s * f * f) * 2 / 2 ** 30
        print(f"{ad:34s} {f:3d} {s:5d} {n:6d}  {gt:10.1f}  {ga:14.1f}  {ga / gt:6.3f}      {ga / (2 * gt):6.3f}    {mat:10.2f} GiB  {mat_a:10.2f} GiB")
        veri.append((ad, f, s, n, gt, ga))
    print("Yalnız dikkat matrisi terimi (N^2 d ve F S^2 d + S F^2 d) için oran = (F + S)/(F S) = 1/F + 1/S:")
    for (ad, f, s, n, gt, ga) in veri[1:]:
        print(f"  {ad:34s}: 1/F + 1/S = {1 / f + 1 / s:.4f}")
    return veri


# ====================================================================== 5. zamansal konum
def bolum5():
    baslik("5. Zamansal konum kodlaması (float64)")
    tohum_sabitle(0)
    Fk, d = 6, 16
    x = torch.randn(1, Fk, d, dtype=torch.float64)
    perm = torch.tensor([3, 0, 5, 1, 4, 2])
    y = ham_dikkat(x)
    yp = ham_dikkat(x[:, perm])
    print(f"konumsuz zamansal dikkat: ham_dikkat(x[perm]) - ham_dikkat(x)[perm] = {float((yp - y[:, perm]).abs().max()):.1e}  (permütasyon eşdeğer: kare sırasını bilmez)")
    pe = torch.tensor(sincos_1d(d, np.arange(Fk)), dtype=torch.float64)
    y2 = ham_dikkat(x + pe)
    y2p = ham_dikkat(x[:, perm] + pe)
    print(f"sin-cos konumla: aynı fark = {float((y2p - y2[:, perm]).abs().max()):.3f}  (artık eşdeğer değil: sıra bilgisi var)")
    pe64 = sincos_1d(64, np.arange(12))
    G = pe64 @ pe64.T
    om = 1.0 / 10000 ** (np.arange(32) / 32.0)
    beklenen = np.array([[np.cos(om * (f - g)).sum() for g in range(12)] for f in range(12)])
    print(f"PE(f).PE(g) = sum_k cos(w_k (f - g)): en büyük fark {np.abs(G - beklenen).max():.1e}; PE(f).PE(f) = {G[0, 0]:.1f} = d/2")
    print("PE(f).PE(g), f = 5, g = 0..11:", np.round(G[5], 3).tolist())
    # farkın yalnız f-g'ye bağlı olduğu: köşegen boyunca sabit
    sapma = max(np.ptp(np.diagonal(G, k)) for k in range(-5, 6))
    print(f"G'nin her köşegeninde (f - g sabit) en büyük salınım: {sapma:.1e}")
    # bağıl yanlılık (Shaw): skor + b[f - g]
    b = torch.randn(2 * Fk - 1, dtype=torch.float64)
    idx = torch.arange(Fk)[:, None] - torch.arange(Fk)[None, :] + Fk - 1

    def dikkat_bagil(z):
        n = z.shape[-2]
        i = torch.arange(n)[:, None] - torch.arange(n)[None, :] + Fk - 1
        s = z @ z.transpose(-1, -2) / math.sqrt(z.shape[-1]) + b[i]
        return torch.softmax(s, -1) @ z
    z = x[:, :4]
    pe_m = torch.tensor(sincos_1d(d, np.arange(40)), dtype=torch.float64)
    mutlak = float((ham_dikkat(z + pe_m[0:4]) - ham_dikkat(z + pe_m[10:14])).abs().max())
    bagil = float((dikkat_bagil(z) - dikkat_bagil(z)).abs().max())
    print(f"aynı 4 kare, klip başlangıcı 0 ya da 10: girdiye eklenen sin-cos ile çıktı farkı {mutlak:.3f} (çapraz terim x.PE farka bağlı değil); "
          f"bağıl yanlılık b[f - g] ile {bagil:.1e} (skor yalnız f - g'ye bağlı)")


# ====================================================================== 6. nedensel 3B evrişim kodlayıcı
class Nedensel3B(nn.Module):
    """Zamanda yalnız geçmişe bakan 3B evrişim: zamanda sola kt - 1 sıfır dolgu; uzayda 'same'."""

    def __init__(self, cin, cout, kt, st, sh, nedensel=True):
        super().__init__()
        self.kt, self.nedensel = kt, nedensel
        self.conv = nn.Conv3d(cin, cout, (kt, 3, 3), stride=(st, sh, sh), padding=(0, 1, 1))

    def forward(self, x):                                  # x: (B, C, F, H, W)
        if self.nedensel:
            x = F.pad(x, (0, 0, 0, 0, self.kt - 1, 0))
        else:
            sol = (self.kt - 1) // 2
            x = F.pad(x, (0, 0, 0, 0, sol, self.kt - 1 - sol))
        return self.conv(x)


def kodlayici(nedensel=True):
    return nn.Sequential(
        Nedensel3B(1, 8, 3, 2, 2, nedensel), nn.SiLU(),
        Nedensel3B(8, 16, 3, 2, 2, nedensel), nn.SiLU(),
        Nedensel3B(16, 4, 3, 1, 2, nedensel)).double()


def bolum6():
    baslik("6. Nedensel 3B evrişim kodlayıcı (yapı testi; ağırlıklar rastgele, eğitilmedi)")
    tohum_sabitle(0)
    enc = kodlayici(True)
    for f in (1, 5, 9, 13, 25, 121):
        x = torch.randn(1, 1, f, 32, 32, dtype=torch.float64)
        with torch.no_grad():
            z = enc(x)
        print(f"F = {f:3d} -> gizil şekli {tuple(z.shape)}; 1 + (F - 1)/4 = {1 + (f - 1) / 4:g}")
    x = torch.randn(1, 1, 9, 32, 32, dtype=torch.float64)
    with torch.no_grad():
        z = enc(x)
        z1 = enc(x[:, :, :1])
    print(f"ilk kare ayrı kodlanır: enc(video)[0] - enc(yalnız ilk kare)[0] = {float((z[:, :, 0] - z1[:, :, 0]).abs().max()):.1e}  (F = 1 ise T' = 1: görüntü de aynı kodlayıcıdan geçer)")

    def bagimlilik(e):
        with torch.no_grad():
            taban = e(x)
            tablo = np.zeros((taban.shape[2], x.shape[2]), dtype=int)
            for j in range(x.shape[2]):
                xp = x.clone()
                xp[:, :, j] += torch.randn_like(xp[:, :, j])
                tablo[:, j] = ((e(xp) - taban).abs().flatten(3).amax(dim=(0, 1, 3)) > 1e-12).numpy()
        return tablo
    print("bağımlılık: satır = çıktı kare j', sütun = girdi kare j (1 = girdideki bozulma çıktıyı değiştirir)")
    print("nedensel:\n" + str(bagimlilik(enc)))
    nn_enc = kodlayici(False)
    print("nedensel olmayan ('same' dolgu):\n" + str(bagimlilik(nn_enc)))
    # sıkıştırma oranı
    for (f, h, w) in [(25, 576, 1024), (121, 576, 1024)]:
        t = 1 + (f - 1) // 4
        piksel = f * 3 * h * w
        gizil = t * 4 * (h // 8) * (w // 8)
        print(f"F = {f}, {h}x{w}: kod çözülen gizil T' = {t}, sayı oranı {piksel / gizil:.1f} (uzay 8x8, zaman 4x, kanal 3 -> 4)")


# ====================================================================== 7. deney: veri, model, eğitim
def mnist_yukle():
    import torchvision
    d = {}
    for ad, egitim in (("egitim", True), ("test", False)):
        ds = torchvision.datasets.MNIST(root=str(VERI), train=egitim, download=True)
        x = (ds.data.float() / 255.0).unsqueeze(1)
        x = F.interpolate(x, size=(RAKAM, RAKAM), mode="area")
        d[ad] = (x.to(CIHAZ), ds.targets.to(CIHAZ))
    return d


def video_uret(rakam, gen):
    """Sabit hızlı hareketli rakam: (B, 1, 12, 12) -> video (B, NF, 20, 20) [-1, 1], hız sınıfı (B,)."""
    B = rakam.shape[0]
    aralik = KENAR - RAKAM                                  # 0..8
    vx = torch.randint(-1, 2, (B,), generator=gen, device=rakam.device)
    vy = torch.randint(-1, 2, (B,), generator=gen, device=rakam.device)

    def baslangic(v):
        u = torch.rand(B, generator=gen, device=rakam.device)
        top = (aralik - (NF - 1)) + 1                       # v = 0 olmayan: iki başlangıç
        s_pos = torch.where(v > 0, (u * 2).long(), (aralik - (u * 2).long()))
        s_sifir = (u * (aralik + 1)).long().clamp(max=aralik)
        return torch.where(v == 0, s_sifir, s_pos)
    x0, y0 = baslangic(vx), baslangic(vy)
    kanvas = torch.zeros(B, NF, KENAR, KENAR, device=rakam.device)
    ar = torch.arange(RAKAM, device=rakam.device)
    bi = torch.arange(B, device=rakam.device)
    for t in range(NF):
        r = (y0 + vy * t)[:, None] + ar[None]
        c = (x0 + vx * t)[:, None] + ar[None]
        kanvas[bi[:, None, None], t, r[:, :, None], c[:, None, :]] = rakam[:, 0]
    return kanvas * 2 - 1, (vx + 1) * 3 + (vy + 1)


class VideoModel(nn.Module):
    """kip: 'kare' (zamansal blok yok), 'ayrik' (uzay bloğu + zaman bloğu), 'tam' (tüm tokenlar üzerinde 2M blok)."""

    def __init__(self, kip, d=D, bas=BAS, m=M):
        super().__init__()
        self.kip, self.d = kip, d
        self.pos_girise = False                              # yalnız hata gösterimi için: konumu artık akışa ekle
        self.h = KENAR // YAMA
        self.S = self.h * self.h
        self.giris = nn.Linear(YAMA * YAMA, d)
        self.register_buffer("pos_s", torch.tensor(sincos_2d(d, self.h), dtype=torch.float32))
        self.register_buffer("pos_t", torch.tensor(sincos_1d(d, np.arange(NF)), dtype=torch.float32))
        self.zaman = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
        self.uzay = nn.ModuleList([DiTBlok(d, bas, "adaln_sifir") for _ in range(m if kip != "tam" else 2 * m)])
        self.zblok = nn.ModuleList([DiTBlok(d, bas, "adaln_sifir") for _ in range(m)]) if kip == "ayrik" else nn.ModuleList()
        self.cik_n = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.cik = nn.Linear(d, YAMA * YAMA)
        self.register_buffer("omega", torch.tensor(1.0 / 10000 ** (np.arange(d // 2) / (d / 2.0)), dtype=torch.float32))
        self.baslat()

    def baslat(self):
        """Ders 0020'deki DiT ilklemesi: xavier, sapma 0, adaLN-Zero kapıları (satır 2 ve 5) 0, son katman 0."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
        nn.init.normal_(self.zaman[0].weight, std=0.02)
        nn.init.normal_(self.zaman[2].weight, std=0.02)
        for b in list(self.uzay) + list(self.zblok):
            d = b.mod[1].weight.shape[1]
            for a in (2, 5):
                nn.init.zeros_(b.mod[1].weight[a * d:(a + 1) * d])
                nn.init.zeros_(b.mod[1].bias[a * d:(a + 1) * d])
        nn.init.zeros_(self.cik.weight)
        nn.init.zeros_(self.cik.bias)

    def forward(self, x, t):                                # x: (B, F, H, W); t: (B,)
        B, Fk = x.shape[:2]
        z = yamala(x.reshape(B * Fk, 1, KENAR, KENAR), YAMA)          # (B F, S, p^2)
        z = self.giris(z) + self.pos_s
        z = rearrange(z, "(b f) s d -> b f s d", b=B)
        if self.kip == "tam" or self.pos_girise:
            z = z + self.pos_t[None, :, None, :]
        a = (1000.0 * t)[:, None] * self.omega[None]
        c = self.zaman(torch.cat([torch.sin(a), torch.cos(a)], dim=1))
        if self.kip == "tam":
            z = rearrange(z, "b f s d -> b (f s) d")
            for blok in self.uzay:
                z = blok(z, c)
            z = rearrange(z, "b (f s) d -> b f s d", f=Fk)
        else:
            cf, cs = c.repeat_interleave(Fk, 0), c.repeat_interleave(self.S, 0)
            for i, blok in enumerate(self.uzay):
                zf = blok(rearrange(z, "b f s d -> (b f) s d"), cf)
                z = rearrange(zf, "(b f) s d -> b f s d", b=B)
                if self.kip == "ayrik":
                    # zamansal konum yalnız bu bloğun girdisine eklenir, artık akışa girmez (şişirme kimliği bozulmasın)
                    pe = self.pos_t[None, :, None, :].expand(B, Fk, self.S, self.d)
                    zt = self.zblok[i](rearrange(z + pe, "b f s d -> (b s) f d"), cs)
                    z = rearrange(zt, "(b s) f d -> b f s d", b=B) - pe
        z = self.cik(self.cik_n(rearrange(z, "b f s d -> (b f) s d")))
        return yama_geri(z, YAMA, 1).reshape(B, Fk, KENAR, KENAR)


def parametre(m, sadece_egitilen=False):
    return sum(p.numel() for p in m.parameters() if (p.requires_grad or not sadece_egitilen))


def egit(model, uretec, adim, ad, egitilen=None):
    """Akış eşleme: x_t = (1 - t) x_0 + t eps, hedef v = eps - x_0 (t = 0 veri, t = 1 gürültü)."""
    model.to(CIHAZ).train()
    ps = [p for p in model.parameters() if p.requires_grad] if egitilen is None else egitilen
    opt = torch.optim.Adam(ps, lr=LR)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    t0 = time.time()
    son = 0.0
    for i in range(1, adim + 1):
        for g in opt.param_groups:
            g["lr"] = LR * min(1.0, i / 100) * (1 - 0.9 * i / adim)     # ısınma + doğrusal azalma (son lr = 0,1 LR)
        x0 = uretec()
        t = torch.rand(x0.shape[0], device=CIHAZ)
        eps = torch.randn_like(x0)
        xt = (1 - t)[:, None, None, None] * x0 + t[:, None, None, None] * eps
        kayip = F.mse_loss(model(xt, t), eps - x0)
        opt.zero_grad(set_to_none=True)
        kayip.backward()
        torch.nn.utils.clip_grad_norm_(ps, 1.0)
        opt.step()
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.lerp_(pm, 1 - EMA)
            for be, bm in zip(ema.buffers(), model.buffers()):
                be.copy_(bm)
        son = 0.98 * son + 0.02 * kayip.item() if i > 1 else kayip.item()
    gecen = time.time() - t0
    print(f"  [{ad}] {adim} adım, {gecen:.0f} sn ({1000 * gecen / max(adim, 1):.0f} ms/adım), son kayıp (üstel ort.) {son:.4f}, "
          f"eğitilen parametre {sum(p.numel() for p in ps)} / toplam {parametre(model)}", flush=True)
    return ema, 1000 * gecen / max(adim, 1)


@torch.no_grad()
def ornekle(model, n, tohum, adim=EULER):
    g = torch.Generator(device=CIHAZ).manual_seed(tohum)
    x = torch.randn(n, NF, KENAR, KENAR, device=CIHAZ, generator=g)
    ts = torch.linspace(1, 0, adim + 1, device=CIHAZ)
    for i in range(adim):
        v = model(x, ts[i].expand(n))
        x = x + (ts[i + 1] - ts[i]) * v
    return x.clamp(-1, 1)


# ---------------------------------------------------------------- ölçüt ağları
class Sinif2B(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(1, 32, 3, 1, 1), nn.ReLU(), nn.Conv2d(32, 64, 3, 2, 1), nn.ReLU(),
                               nn.Conv2d(64, 64, 3, 2, 1), nn.ReLU(), nn.Conv2d(64, 64, 3, 2, 1), nn.ReLU(),
                               nn.Flatten(), nn.Linear(64 * 3 * 3, 32), nn.ReLU())
        self.c = nn.Linear(32, 10)

    def forward(self, x):
        o = self.f(x)
        return self.c(o), o


class Sinif3B(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(nn.Conv3d(1, 16, 3, (1, 2, 2), 1), nn.ReLU(), nn.Conv3d(16, 32, 3, (2, 2, 2), 1), nn.ReLU(),
                               nn.Conv3d(32, 32, 3, (2, 2, 2), 1), nn.ReLU(), nn.AdaptiveAvgPool3d((2, 2, 2)), nn.Flatten(),
                               nn.Linear(32 * 8, 32), nn.ReLU())
        self.c = nn.Linear(32, 9)

    def forward(self, x):                                   # x: (B, F, H, W)
        o = self.f(x[:, None])
        return self.c(o), o


def siniflandirici_egit(rakamlar, etiket, gen):
    tohum_sabitle(1)
    a2, a3 = Sinif2B().to(CIHAZ), Sinif3B().to(CIHAZ)
    o2, o3 = torch.optim.Adam(a2.parameters(), 2e-3), torch.optim.Adam(a3.parameters(), 2e-3)
    N = rakamlar.shape[0]
    for i in range(1500):
        idx = torch.randint(0, N, (128,), device=CIHAZ, generator=gen)
        v, hiz = video_uret(rakamlar[idx], gen)
        k = torch.randint(0, NF, (128,), device=CIHAZ, generator=gen)
        kare = v[torch.arange(128), k][:, None]
        l2 = F.cross_entropy(a2(kare)[0], etiket[idx])
        o2.zero_grad(); l2.backward(); o2.step()
        l3 = F.cross_entropy(a3(v)[0], hiz)
        o3.zero_grad(); l3.backward(); o3.step()
    return a2.eval(), a3.eval()


@torch.no_grad()
def ozellik(a2, a3, v):
    f2 = torch.cat([a2(v[i:i + 500].reshape(-1, 1, KENAR, KENAR))[1].reshape(-1, NF, 32).mean(1) for i in range(0, v.shape[0], 500)])
    f3 = torch.cat([a3(v[i:i + 500])[1] for i in range(0, v.shape[0], 500)])
    return f2.double().cpu().numpy(), f3.double().cpu().numpy()


@torch.no_grad()
def olcutler(v, a2, a3, referans):
    """v: (N, F, H, W) [-1, 1]. Döndürür: sözlük."""
    m = ((v + 1) / 2).clamp(0, 1)
    kutle = m.sum(dim=(2, 3))                              # (N, F)
    xs = torch.arange(KENAR, device=v.device).float()
    cx = (m.sum(2) * xs).sum(-1) / (kutle + 1e-6)
    cy = (m.sum(3) * xs).sum(-1) / (kutle + 1e-6)
    t = torch.arange(NF, device=v.device).float()
    A = torch.stack([t, torch.ones_like(t)], 1)            # (F, 2)
    P = torch.linalg.pinv(A)                               # (2, F)
    sonuc = {}
    res = []
    egim = []
    for c in (cx, cy):
        kat = c @ P.T                                      # (N, 2): eğim, kesim
        res.append(((c - kat @ A.T) ** 2).mean(1))
        egim.append(kat[:, 0])
    sonuc["merkez_izi_rms"] = float(torch.sqrt((res[0] + res[1]) / 2).mean())
    ey = torch.stack(egim, 1)
    kay = kutle.min(1).values < 0.5 * kutle.median(1).values
    rms_v = torch.sqrt((res[0] + res[1]) / 2)
    uyum = ((ey - ey.round()).abs().amax(1) < 0.25) & (ey.abs().amax(1) < 1.25) & (rms_v < 0.3) & ~kay
    sonuc["hiz_uyumu"] = float(uyum.float().mean())
    sonuc["kaybolma"] = float(kay.float().mean())
    tah = a2(v.reshape(-1, 1, KENAR, KENAR))[0].argmax(1).reshape(-1, NF)
    sonuc["kimlik_tutarliligi"] = float((tah == tah[:, :1]).all(1).float().mean())
    sonuc["kare_farki"] = float((v[:, 1:] - v[:, :-1]).abs().mean())
    pf = a2(v.reshape(-1, 1, KENAR, KENAR))[1].reshape(-1, NF, 32)
    sonuc["oz_benz"] = float(F.cosine_similarity(pf[:, 1:], pf[:, :-1], dim=-1).mean())
    f2, f3 = ozellik(a2, a3, v)
    mu2, S2 = istatistik(f2)
    mu3, S3 = istatistik(f3)
    sonuc["fid_kare"] = frechet(mu2, S2, referans["mu2"], referans["S2"])
    sonuc["fvd"] = frechet(mu3, S3, referans["mu3"], referans["S3"])
    return sonuc


def deney(veri):
    baslik("7. Deney: sentetik hareketli MNIST (8 kare, 20x20, sabit tamsayı hız)")
    tohum_sabitle(0)
    gen = torch.Generator(device=CIHAZ).manual_seed(0)
    xt, yt = veri["egitim"]
    xs, ys = veri["test"]

    def uretec():
        idx = torch.randint(0, xt.shape[0], (BATCH,), device=CIHAZ, generator=gen)
        return video_uret(xt[idx], gen)[0]
    print(f"Veri: rakam {RAKAM}x{RAKAM} (MNIST, alan örneklemesi), tuval {KENAR}x{KENAR}, {NF} kare, hız (vx, vy) in {{-1, 0, 1}}^2 piksel/kare, tuvalin içinde kalır.")
    print(f"Model: d = {D}, {BAS} kafa, yama {YAMA} (S = {(KENAR // YAMA) ** 2} token/kare, N = {NF * (KENAR // YAMA) ** 2} token/video), uzay bloğu {M}; kayıp akış eşleme (t = 0 veri, t = 1 gürültü), Euler {EULER} adım, batch {BATCH}, Adam {LR} (100 adım ısınma, sonra doğrusal azalma).")
    # değerlendirme ağları ve referans
    a2, a3 = siniflandirici_egit(xt, yt, gen)
    gt = torch.Generator(device=CIHAZ).manual_seed(123)
    gerek, hiz_g = video_uret(xs[:N_GERCEK], gt)
    with torch.no_grad():
        acc2 = (a2(gerek[:, 3][:, None])[0].argmax(1) == ys[:N_GERCEK]).float().mean().item()
        acc3 = (a3(gerek)[0].argmax(1) == hiz_g).float().mean().item()
    print(f"Ölçüt ağları: 2B rakam sınıflandırıcısı test doğruluğu {acc2:.3f} (kare 3); 3B hız sınıflandırıcısı (9 sınıf) {acc3:.3f}")
    # referans istatistik: gerçek test videolarının ilk yarısı; ikinci yarısı gerçek-gerçek tabanı için
    yarim = N_GERCEK // 2
    f2, f3 = ozellik(a2, a3, gerek)
    ref = {}
    ref["mu2"], ref["S2"] = istatistik(f2[:yarim])
    ref["mu3"], ref["S3"] = istatistik(f3[:yarim])
    sonuclar = {}
    sonuclar["gerçek (2. yarı)"] = olcutler(gerek[yarim:], a2, a3, ref)
    gk = gerek[yarim:].clone()
    gkp = torch.stack([gk[i][torch.randperm(NF, generator=torch.Generator().manual_seed(i)).to(CIHAZ)] for i in range(gk.shape[0])])
    sonuclar["gerçek, kareler karıştırılmış"] = olcutler(gkp, a2, a3, ref)
    sonuclar["gerçek, kareler tersine"] = olcutler(gk.flip(1), a2, a3, ref)
    sonuclar["gerçek, her karede ayrı rakam"] = olcutler(torch.stack([video_uret(xs[torch.randint(0, xs.shape[0], (gk.shape[0],), device=CIHAZ, generator=gt)], gt)[0][:, t] for t in range(NF)], 1), a2, a3, ref)

    print("\nEğitim:")
    A, ms_A = egit(VideoModel("kare"), uretec, ADIM_A, "A kare-kare (zamansal blok yok)")
    # şişirme: A'nın uzay bloklarını kopyala, zamansal blokları (sıfır kapılı) ekle
    B_ = VideoModel("ayrik")
    ek = B_.load_state_dict(A.state_dict(), strict=False)
    print(f"  şişirme: A'nın {len(A.state_dict())} tensörü aktarıldı; yeni (zamansal) tensör sayısı {len(ek.missing_keys)}; beklenmeyen {len(ek.unexpected_keys)}")
    # kimlik testi: zamansal kapılar sıfır iken şişirilmiş model = kare-kare model
    B_.to(CIHAZ).eval()
    with torch.no_grad():
        xx = uretec()
        tt = torch.rand(xx.shape[0], device=CIHAZ)
        ya = A(xx, tt)
        yb = B_(xx, tt)
        torch.backends.cuda.matmul.allow_tf32 = False       # TF32 yuvarlaması (10 bit mantis) "+pe - pe" artığını büyütür
        torch.backends.cudnn.allow_tf32 = False
        ya32 = A(xx, tt)
        yb32 = B_(xx, tt)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    print(f"  kimlik testi (zamansal kapı = 0, zamansal konum zamansal bloğun girdisinde): |A(x) - şişirilmiş(x)| en büyük: TF32 kapalı {float((ya32 - yb32).abs().max()):.1e}; TF32 açık {float((ya - yb).abs().max()):.1e}; "
          f"çıktının en büyük mutlak değeri {float(ya32.abs().max()):.2f}")
    B_.pos_girise = True
    with torch.no_grad():
        yh = B_(xx, tt)
    B_.pos_girise = False
    print(f"  hata gösterimi: zamansal konum uzay akışının girişine eklenirse (kapı yine 0): |A(x) - şişirilmiş(x)| = {float((ya - yh).abs().max()):.3f} (A'nın gördüğü girdi değişti)")
    # kapı gradyanı: yalnız kapı ve ona giden yol açılır
    B_.train()
    xx = uretec()
    tt = torch.rand(xx.shape[0], device=CIHAZ)
    eps = torch.randn_like(xx)
    xn = (1 - tt)[:, None, None, None] * xx + tt[:, None, None, None] * eps
    F.mse_loss(B_(xn, tt), eps - xx).backward()
    z0 = B_.zblok[0]
    print(f"  adım 0 gradyan normları, zamansal blok 0: kapı üreten mod.1 ağırlığı {float(z0.mod[1].weight.grad.norm()):.3e} (sıfır olmayan); "
          f"dikkat qkv {float(z0.dikkat.qkv.weight.grad.norm()):.3e}, MLP {float(z0.mlp[0].weight.grad.norm()):.3e} (kapı sıfır -> sıfır)")
    B_.zero_grad(set_to_none=True)
    # B: yalnız zamansal blok + zamansal konum (konum sabit tampon); uzay blokları, giriş ve çıkış donuk
    B1 = copy.deepcopy(B_)
    for ad, p in B1.named_parameters():
        p.requires_grad_(ad.startswith("zblok"))
    B1e, ms_B1 = egit(B1, uretec, ADIM_B, "B şişirilmiş, yalnız zamansal bloklar eğitilir")
    B2 = copy.deepcopy(B_)
    for p in B2.parameters():
        p.requires_grad_(True)
    B2e, ms_B2 = egit(B2, uretec, ADIM_B, "B' şişirilmiş, tüm ağırlıklar ince ayar")
    Ce, ms_C = egit(VideoModel("ayrik"), uretec, ADIM_C, "C ayrıştırılmış, sıfırdan")
    De, ms_D = egit(VideoModel("tam"), uretec, ADIM_D, "D tam 3B dikkat, sıfırdan")
    print(f"  parametre sayıları: A {parametre(A)}; ayrıştırılmış {parametre(Ce)}; tam 3B {parametre(De)}")

    modeller = {"A kare-kare": A, "B şişirilmiş (yalnız zamansal)": B1e, "B' şişirilmiş (hepsi)": B2e, "C ayrıştırılmış (sıfırdan)": Ce, "D tam 3B (sıfırdan)": De}
    ornek = {}
    for ad, m in modeller.items():
        v = ornekle(m, N_URET, 7)
        ornek[ad] = v
        sonuclar[ad] = olcutler(v, a2, a3, ref)

    print("\nÖlçütler (N_gerçek = 1000 referans; üretilen N = %d; FID-kare ve FVD: 32 boyutlu öznitelik, küçük örnekte yukarı yanlı)" % N_URET)
    print(f"{'satır':36s} merkez-izi-RMS  hız-uyumu  kaybolma  kimlik-tut.  ardışık-kos.  kare-farkı  FID-kare     FVD")
    for ad, r in sonuclar.items():
        print(f"{ad:36s} {r['merkez_izi_rms']:12.3f}  {r['hiz_uyumu']:9.3f}  {r['kaybolma']:8.3f}  {r['kimlik_tutarliligi']:10.3f}  {r['oz_benz']:11.3f}  {r['kare_farki']:9.3f}  {r['fid_kare']:8.2f}  {r['fvd']:8.2f}")
    print(f"süre/adım (ms, batch {BATCH}): A {ms_A:.0f}; B {ms_B1:.0f}; B' {ms_B2:.0f}; C {ms_C:.0f}; D {ms_D:.0f}")
    return sonuclar, ornek, gerek, modeller


# ====================================================================== 8. blok düzeyinde ölçüm
class OlcBlok(nn.Module):
    def __init__(self, d, bas):
        super().__init__()
        self.bas = bas
        self.qkv = nn.Linear(d, 3 * d)
        self.cik = nn.Linear(d, d)

    def forward(self, x):                                    # ham matris çarpımı: N^2 bellek
        G, n, d = x.shape
        q, k, v = self.qkv(x).reshape(G, n, 3, self.bas, d // self.bas).permute(2, 0, 3, 1, 4)
        a = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(d // self.bas), dim=-1)
        return self.cik((a @ v).transpose(1, 2).reshape(G, n, d))


def bolum8():
    baslik("8. Blok düzeyinde süre ve tepe bellek (tek blok, d = 256, 4 kafa, S = 256, B = 1, ham matris çarpımlı dikkat)")
    if CIHAZ != "cuda":
        print("GPU yok; atlandı.")
        return []
    tohum_sabitle(0)
    d, S = 256, 256
    blok = OlcBlok(d, 4).to(CIHAZ)
    sat = []
    print("F    N      tam ms   tam tepe MiB   ayrıştırılmış (uzay+zaman) ms   tepe MiB   süre oranı")
    for f in (2, 4, 8, 16, 32):
        x = torch.randn(1, f, S, d, device=CIHAZ, requires_grad=True)
        sonuc = []
        for tur in ("tam", "ayrik"):
            def kos():
                if tur == "tam":
                    y = blok(rearrange(x, "b f s d -> b (f s) d"))
                else:
                    y = blok(rearrange(x, "b f s d -> (b f) s d"))
                    y = blok(rearrange(rearrange(y, "(b f) s d -> b f s d", b=1), "b f s d -> (b s) f d"))
                y.sum().backward()
            kos(); torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
            for _ in range(5):
                kos()
            torch.cuda.synchronize()
            sonuc.append((1000 * (time.time() - t0) / 5, torch.cuda.max_memory_allocated() / 2 ** 20))
        sat.append((f, f * S, sonuc[0][0], sonuc[0][1], sonuc[1][0], sonuc[1][1]))
        print(f"{f:2d}  {f * S:5d}  {sonuc[0][0]:7.1f}  {sonuc[0][1]:11.0f}   {sonuc[1][0]:20.1f}   {sonuc[1][1]:10.0f}   {sonuc[0][0] / sonuc[1][0]:8.2f}")
        del x
    print(f"tepe GPU belleği (tüm koşu, şimdiye dek): {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB")
    return sat


# ====================================================================== şekiller
def sekiller(veri4, sat, sonuclar, ornek, gerek):
    # (1) maliyet eğrileri
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    fs = np.arange(1, 65)
    for s in (256, 1024, 2304):
        ax[0].plot(fs, [mac_ayrik(f, s, 1152) / mac_tam(f, s, 1152) for f in fs], label=f"S = {s}")
    ax[0].set_xlabel("kare sayısı F"); ax[0].set_ylabel("ayrıştırılmış / tam (blok FLOP)")
    ax[0].set_title("Blok FLOP oranı (d = 1152; 2 blok / 1 blok)"); ax[0].axhline(2, color="gray", ls=":"); ax[0].legend()
    ax[0].set_yscale("log")
    if sat:
        f_ = [r[0] for r in sat]
        ax[1].plot(f_, [r[3] for r in sat], "o-", label="tam: tepe bellek")
        ax[1].plot(f_, [r[5] for r in sat], "s-", label="ayrıştırılmış: tepe bellek")
        ax[1].set_xlabel("kare sayısı F (S = 256)"); ax[1].set_ylabel("tepe bellek (MiB)"); ax[1].set_yscale("log")
        ax[1].set_title("Ölçüm: tek blok ileri + geri"); ax[1].legend()
    fig.tight_layout(); fig.savefig(CIKTI / "0026_maliyet.png", dpi=130); plt.close(fig)
    # (2) örnek videolar
    adlar = ["gerçek"] + list(ornek.keys())
    seri = {"gerçek": gerek[:4]}
    seri.update({k: v[:4] for k, v in ornek.items()})
    fig, ax = plt.subplots(len(adlar) * 2, NF, figsize=(NF * 0.9, len(adlar) * 2 * 0.95))
    for r, ad in enumerate(adlar):
        for j in range(2):
            for t in range(NF):
                a = ax[2 * r + j, t]
                a.imshow(seri[ad][j, t].cpu().numpy(), cmap="gray", vmin=-1, vmax=1)
                a.set_xticks([]); a.set_yticks([])
                if t == 0:
                    a.set_ylabel(ad[:12] if j == 0 else "", fontsize=6, rotation=0, ha="right", va="center")
    fig.tight_layout(pad=0.1); fig.savefig(CIKTI / "0026_ornekler.png", dpi=130); plt.close(fig)
    # (3) ölçütler
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8))
    adlar_s = list(sonuclar.keys())
    for a, (anahtar, baslik_) in zip(ax, [("merkez_izi_rms", "merkez izi RMS (piksel, düşük iyi)"), ("kimlik_tutarliligi", "kimlik tutarlılığı (yüksek iyi)"), ("fvd", "mini-FVD (düşük iyi)")]):
        a.barh(range(len(adlar_s)), [sonuclar[k][anahtar] for k in adlar_s], color="#4c78a8")
        a.set_yticks(range(len(adlar_s))); a.set_yticklabels([k[:30] for k in adlar_s], fontsize=6)
        a.set_title(baslik_, fontsize=9); a.invert_yaxis()
    fig.tight_layout(); fig.savefig(CIKTI / "0026_olcut.png", dpi=130); plt.close(fig)


def main():
    print(f"torch {torch.__version__}, cihaz {CIHAZ}" + (f", {torch.cuda.get_device_name(0)}" if CIHAZ == "cuda" else ""))
    if CIHAZ == "cuda":
        torch.cuda.reset_peak_memory_stats()
    bolum1(); bolum2(); bolum3()
    veri4 = bolum4()
    bolum5(); bolum6()
    veri = mnist_yukle()
    sonuclar, ornek, gerek, modeller = deney(veri)
    sat = bolum8()
    sekiller(veri4, sat, sonuclar, ornek, gerek)
    if CIHAZ == "cuda":
        print(f"\ntepe GPU belleği (tüm betik): {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB")
    print(f"toplam süre: {time.time() - T0:.0f} sn")


if __name__ == "__main__":
    main()
