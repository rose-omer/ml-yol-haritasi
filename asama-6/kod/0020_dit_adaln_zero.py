"""Ders 0020 — Difüzyon transformer (DiT): yama tokenları ve koşullandırma.

Bölümler:
  1. Elle örnekler (CPU, float64): patchify, token sayısı, adaLN-Zero kapısı, REPA kaybı oyuncağı.
  2. Şekil denetimi: patchify/unpatchify gidiş-dönüş, einops ile eşitlik, doğrusal gömme = evrişim.
  3. Başlangıçta kimlik: adaLN-Zero bloğu ve tam model; ilk adımda hangi gradyanlar sıfır.
  4. Makale tablosu: parametre sayısı (Tablo 4) ve Gflops (Tablo 1, 4), çapraz dikkat ve bağlam içi ek yük.
  5. Gflops ile FID (makale Tablo 4, 12 model): korelasyon; U-Net karşılaştırması.
  6. Ders 0018 gizilleri (MNIST VAE, 16 boyut = 1x4x4 gizil): dört koşullandırma yöntemi, aynı bütçe.
  7. Aynı gizillerde model boyutu x yama boyutu taraması: MFlops ile FID.
  8. Kapıların eğitimde nasıl büyüdüğü; şekiller; sınav ve alıştırma sayıları.
Ders 0018'den VAE (Ders 0003), Euler örnekleyici ve FID düzeni içe aktarılır.
Çalıştırma (GPU kuralı):
  python araclar/gpu_calistir.py asama-5/.venv-gpu/Scripts/python.exe -X utf8 asama-6/kod/0020_dit_adaln_zero.py > asama-6/kod/cikti/0020_cikti.txt
"""
import copy
import importlib.util
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

KOK = Path(__file__).resolve().parent
CIKTI = KOK / "cikti"
CIKTI.mkdir(exist_ok=True)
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


d18 = yukle("d18", "0018_gizil_flow_matching.py")   # euler, tohum_sabitle, baslik; içinde v3 (VAE) ve d9 (FID, zaman gömmesi)
v3, d9 = d18.v3, d18.d9
baslik, tohum_sabitle = d18.baslik, d18.tohum_sabitle

# ---------------------------------------------------------------- ayarlar (tek yerde)
ADIM = int(sys.argv[1]) if len(sys.argv) > 1 else 1500      # eğitim adımı (her model)
BATCH, LR, ISINMA, EMA = 2048, 1e-3, 100, 0.995
SMIN = 0.01                                                  # Ders 0016 CFM, sigma_min
SINIF_DUSUR = 0.1                                            # DiT: koşulu %10 oranında boş sınıfla değiştir
N_FID, EULER_ADIM = 10000, 20
I_GIZIL, C_GIZIL = 4, 1                                      # 16 boyutlu gizil -> 1 x 4 x 4


# ====================================================================== model
# >>> yama
def yamala(z, p):
    """(B, C, I, I) -> (B, T, p*p*C), T = (I/p)^2. Yamalar satır sırasıyla; yama içinde (satır, sütun, kanal)."""
    B, C, I, _ = z.shape
    h = I // p
    x = z.reshape(B, C, h, p, h, p).permute(0, 2, 4, 3, 5, 1)    # B h w py px C
    return x.reshape(B, h * h, p * p * C)


def yama_geri(x, p, c):
    """(B, T, p*p*c) -> (B, c, I, I): yamalamanın tersi (unpatchify)."""
    B, T, _ = x.shape
    h = int(round(T ** 0.5))
    x = x.reshape(B, h, h, p, p, c).permute(0, 5, 1, 3, 2, 4)    # B c h py w px
    return x.reshape(B, c, h * p, h * p)
# <<< yama


def sincos_1d(d, konum):
    """ViT'in sin-cos konum gömmesi, tek eksen: (n,) -> (n, d)."""
    omega = 1.0 / 10000 ** (np.arange(d // 2, dtype=np.float64) / (d / 2.0))
    a = np.outer(konum.reshape(-1), omega)
    return np.concatenate([np.sin(a), np.cos(a)], axis=1)


def sincos_2d(d, h):
    """(h*h, d): yarı boyut satır, yarı boyut sütun konumu için."""
    y, x = np.meshgrid(np.arange(h, dtype=np.float64), np.arange(h, dtype=np.float64), indexing="ij")
    return np.concatenate([sincos_1d(d // 2, y), sincos_1d(d // 2, x)], axis=1)


# >>> blok
def modulate(x, kaydir, olcek):
    """adaLN: x (B, T, d); kaydir ve olcek (B, d): x (1 + olcek) + kaydir."""
    return x * (1 + olcek[:, None]) + kaydir[:, None]


class Dikkat(nn.Module):
    def __init__(self, d, bas):
        super().__init__()
        self.bas = bas
        self.qkv = nn.Linear(d, 3 * d)
        self.cik = nn.Linear(d, d)

    def forward(self, x):
        B, T, d = x.shape
        q, k, v = self.qkv(x).reshape(B, T, 3, self.bas, d // self.bas).permute(2, 0, 3, 1, 4)
        o = F.scaled_dot_product_attention(q, k, v)
        return self.cik(o.transpose(1, 2).reshape(B, T, d))


class CaprazDikkat(nn.Module):
    """Sorgu görüntü tokenlarından; anahtar ve değer koşul dizisinden (t ve sınıf gömmesi, M = 2)."""

    def __init__(self, d, bas):
        super().__init__()
        self.bas = bas
        self.q = nn.Linear(d, d)
        self.kv = nn.Linear(d, 2 * d)
        self.cik = nn.Linear(d, d)

    def forward(self, x, c):
        B, T, d = x.shape
        q = self.q(x).reshape(B, T, self.bas, d // self.bas).transpose(1, 2)
        k, v = self.kv(c).reshape(B, c.shape[1], 2, self.bas, d // self.bas).permute(2, 0, 3, 1, 4)
        o = F.scaled_dot_product_attention(q, k, v)
        return self.cik(o.transpose(1, 2).reshape(B, T, d))


class DiTBlok(nn.Module):
    """tur: 'adaln_sifir' (adaLN-Zero), 'adaln', 'baglam_ici' (standart ön-normalizasyonlu blok), 'capraz'."""

    def __init__(self, d, bas, tur):
        super().__init__()
        self.tur = tur
        afin = tur in ("baglam_ici", "capraz")
        self.n1 = nn.LayerNorm(d, elementwise_affine=afin, eps=1e-6)
        self.n2 = nn.LayerNorm(d, elementwise_affine=afin, eps=1e-6)
        self.dikkat = Dikkat(d, bas)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(approximate="tanh"), nn.Linear(4 * d, d))
        if tur == "adaln_sifir":
            self.mod = nn.Sequential(nn.SiLU(), nn.Linear(d, 6 * d))
        elif tur == "adaln":
            self.mod = nn.Sequential(nn.SiLU(), nn.Linear(d, 4 * d))
        elif tur == "capraz":
            self.n3 = nn.LayerNorm(d, eps=1e-6)
            self.capraz = CaprazDikkat(d, bas)

    def forward(self, x, c, cs=None):
        """x: (B, T, d) görüntü tokenları; c: (B, d) = t gömmesi + sınıf gömmesi; cs: (B, 2, d) [t, sınıf] dizisi."""
        if self.tur == "adaln_sifir":
            k1, s1, g1, k2, s2, g2 = self.mod(c).chunk(6, dim=1)       # kaydır, ölçek, kapı (dikkat; MLP)
            x = x + g1[:, None] * self.dikkat(modulate(self.n1(x), k1, s1))
            x = x + g2[:, None] * self.mlp(modulate(self.n2(x), k2, s2))
        elif self.tur == "adaln":
            k1, s1, k2, s2 = self.mod(c).chunk(4, dim=1)
            x = x + self.dikkat(modulate(self.n1(x), k1, s1))
            x = x + self.mlp(modulate(self.n2(x), k2, s2))
        else:
            x = x + self.dikkat(self.n1(x))
            if self.tur == "capraz":
                x = x + self.capraz(self.n3(x), cs)
            x = x + self.mlp(self.n2(x))
        return x
# <<< blok


# >>> dit
class SonKatman(nn.Module):
    """Son katman: (uyarlanır) LayerNorm, her tokenı p*p*c_out sayıya doğrusal çözer."""

    def __init__(self, d, p, c_out, uyarlanir):
        super().__init__()
        self.uyarlanir = uyarlanir
        self.norm = nn.LayerNorm(d, elementwise_affine=not uyarlanir, eps=1e-6)
        self.lin = nn.Linear(d, p * p * c_out)
        if uyarlanir:
            self.mod = nn.Sequential(nn.SiLU(), nn.Linear(d, 2 * d))

    def forward(self, x, c):
        if self.uyarlanir:
            k, s = self.mod(c).chunk(2, dim=1)
            x = modulate(self.norm(x), k, s)
        else:
            x = self.norm(x)
        return self.lin(x)


class DiT(nn.Module):
    def __init__(self, I=I_GIZIL, C=C_GIZIL, p=1, d=128, derinlik=4, bas=4, tur="adaln_sifir",
                 sigma_ogren=False, n_sinif=10):
        super().__init__()
        assert I % p == 0 and d % 4 == 0
        self.I, self.C, self.p, self.tur, self.n_sinif = I, C, p, tur, n_sinif
        self.c_out = 2 * C if sigma_ogren else C
        self.yama = nn.Linear(p * p * C, d)                                   # yama gömmesi = doğrusal katman
        self.register_buffer("pos", torch.tensor(sincos_2d(d, I // p), dtype=torch.float32)[None])
        self.t_gom = nn.Sequential(nn.Linear(256, d), nn.SiLU(), nn.Linear(d, d))
        self.y_gom = nn.Embedding(n_sinif + 1, d)                             # son indeks: boş sınıf
        self.bloklar = nn.ModuleList([DiTBlok(d, bas, tur) for _ in range(derinlik)])
        self.son = SonKatman(d, p, self.c_out, tur in ("adaln_sifir", "adaln"))
        self.baslat()

    def baslat(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
        nn.init.normal_(self.y_gom.weight, std=0.02)
        nn.init.normal_(self.t_gom[0].weight, std=0.02)
        nn.init.normal_(self.t_gom[2].weight, std=0.02)
        if self.tur == "adaln_sifir":                 # kapı (alfa) satırları sıfır: blok başta kimlik
            for b in self.bloklar:
                d = b.mod[1].weight.shape[1]
                for a in (2, 5):
                    nn.init.zeros_(b.mod[1].weight[a * d:(a + 1) * d])
                    nn.init.zeros_(b.mod[1].bias[a * d:(a + 1) * d])
        nn.init.zeros_(self.son.lin.weight)           # makale §4: son doğrusal katman sıfır
        nn.init.zeros_(self.son.lin.bias)

    def gomme(self, t, y):
        te = self.t_gom(d9.zaman_gommesi(1000.0 * t, 256))
        return te, self.y_gom(y)

    def forward(self, z, t, y):
        """z: (B, C, I, I); t in [0, 1]: (B,); y: (B,) sınıf (n_sinif = boş). Çıktı (B, c_out, I, I)."""
        x = self.yama(yamala(z, self.p)) + self.pos
        te, ye = self.gomme(t, y)
        c = te + ye
        T = x.shape[1]
        if self.tur == "baglam_ici":                  # t ve sınıf, dizinin sonuna iki ek token
            x = torch.cat([x, te[:, None], ye[:, None]], dim=1)
        cs = torch.stack([te, ye], dim=1) if self.tur == "capraz" else None
        for b in self.bloklar:
            x = b(x, c, cs)
        x = self.son(x[:, :T], c)
        return yama_geri(x, self.p, self.c_out)
# <<< dit


# ---------------------------------------------------------------- maliyet formülleri
def mac_dit(I, C, p, d, N, sigma_ogren=True, tur="adaln_sifir"):
    """Bir örnek için çarpma-toplama (MAC) sayısı. Makalenin 'Gflops'u MAC sayısıdır (bölüm 4'te doğrulanır)."""
    T = (I // p) ** 2
    blok = 12 * T * d * d + 2 * T * T * d              # qkv + çıkış (4 T d^2), MLP (8 T d^2), QK^T ve AV (2 T^2 d)
    if tur in ("adaln_sifir", "adaln"):
        blok += (6 if tur == "adaln_sifir" else 4) * d * d
    if tur == "capraz":
        blok += 2 * T * d * d + 2 * T * 2 * d + 2 * 2 * d * d    # q ve çıkış (2 T d^2), M = 2 için QK, AV, K ve V
    if tur == "baglam_ici":
        T2 = T + 2
        blok = 12 * T2 * d * d + 2 * T2 * T2 * d
    c_out = 2 * C if sigma_ogren else C
    ek = T * p * p * C * d + T * d * p * p * c_out + 256 * d + d * d + (2 * d * d if tur in ("adaln_sifir", "adaln") else 0)
    return N * blok + ek


def parametre(m):
    return sum(q.numel() for q in m.parameters())


MODELLER = {"S": (12, 384, 6), "B": (12, 768, 12), "L": (24, 1024, 16), "XL": (28, 1152, 16)}   # makale Tablo 1: N, d, kafa
# makale Tablo 4 (256x256, 400K adım, yönlendirmesiz): ad -> (Gflops, parametre M, FID-50K)
TABLO4 = {"S/8": (0.36, 33, 153.60), "S/4": (1.41, 33, 100.41), "S/2": (6.06, 33, 68.40),
          "B/8": (1.42, 131, 122.74), "B/4": (5.56, 130, 68.38), "B/2": (23.01, 130, 43.47),
          "L/8": (5.01, 459, 118.87), "L/4": (19.70, 458, 45.64), "L/2": (80.71, 458, 23.33),
          "XL/8": (7.39, 676, 106.41), "XL/4": (29.05, 675, 43.01), "XL/2": (118.64, 675, 19.47)}


# ====================================================================== 1. elle örnekler
def elle():
    baslik("1. Elle örnekler (CPU, float64)")
    z = torch.arange(1, 17, dtype=torch.float64).reshape(1, 1, 4, 4)
    print("(a) 4x4 gizil, değerler 1..16; yamalama:")
    for p in (2, 1):
        x = yamala(z, p)[0]
        print(f"    p = {p}: T = (4/{p})^2 = {x.shape[0]}, token boyu p*p*C = {x.shape[1]}")
        if p == 2:
            for i, row in enumerate(x.tolist()):
                print(f"      token {i}: {[int(v) for v in row]}")
    print(f"    geri: yama_geri(yamala(z, 2)) == z: {bool(torch.equal(yama_geri(yamala(z, 2), 2, 1), z))}")
    for I, p in ((32, 2), (32, 4), (32, 8)):
        print(f"    I = {I}: p = {p} -> T = {(I // p) ** 2}, token boyu {p * p * 4} (C = 4)")

    print("(b) adaLN-Zero tek token, d = 4 (Üç adım: LayerNorm, modülasyon, kapılı toplama):")
    x = torch.tensor([[[2.0, -1.0, 0.0, 3.0]]], dtype=torch.float64)
    ort = x.mean(-1, keepdim=True)
    var = ((x - ort) ** 2).mean(-1, keepdim=True)
    ln = (x - ort) / torch.sqrt(var + 1e-6)
    print(f"    x = {x[0, 0].tolist()}: ortalama {ort.item():.4f}, varyans {var.item():.4f}, std {math.sqrt(var.item() + 1e-6):.6f}")
    print(f"    LN(x) = {[round(v, 4) for v in ln[0, 0].tolist()]}")
    kay, olc = torch.full((1, 4), 0.5, dtype=torch.float64), torch.full((1, 4), 0.2, dtype=torch.float64)
    h = modulate(ln, kay, olc)
    print(f"    kaydır 0,5 ve ölçek 0,2: h = LN (1 + 0,2) + 0,5 = {[round(v, 4) for v in h[0, 0].tolist()]}")
    F_h = torch.tensor([[[1.0, -2.0, 0.5, 0.0]]], dtype=torch.float64)       # alt katmanın çıktısı (varsayım)
    for g in (0.0, 0.3, 1.0):
        print(f"    kapı alfa = {g}: x + alfa F(h) = {[round(v, 4) for v in (x + g * F_h)[0, 0].tolist()]}")

    print("(c) Blok başına modülasyon parametresi: Linear(d, 6d) = 6 d^2 + 6 d")
    for ad, (N, d, bas) in MODELLER.items():
        mod = 6 * d * d + 6 * d
        print(f"    DiT-{ad}: d = {d}: {mod:,} parametre/blok; {N} blokta {N * mod:,}")

    print("(d) REPA hizalama kaybı oyuncağı (makale bu derste doğrulanmadı; biçim: -ortalama kosinüs): 2 token, 2 boyut")
    h_ = torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float64)       # projeksiyondan sonra ara öznitelik
    y_ = torch.tensor([[1.0, 1.0], [1.0, 0.0]], dtype=torch.float64)       # önceden eğitilmiş kodlayıcı özniteliği
    kos = F.cosine_similarity(h_, y_, dim=-1)
    print(f"    kosinüs = {[round(v, 5) for v in kos.tolist()]}; kayıp = -ortalama = {-kos.mean().item():.5f}")

    print("(e) Sin-cos konum gömmesi, d = 4, 2x2 yama ızgarası (ilk iki sayı satırdan, son iki sayı sütundan: [sin y, cos y, sin x, cos x]):")
    pe = sincos_2d(4, 2)
    for i in range(4):
        print(f"    token {i} (satır {i // 2}, sütun {i % 2}): {[round(v, 4) for v in pe[i].tolist()]}")

    print("(f) DiT-XL/2 (I = 32, C = 4, p = 2, d = 1152, N = 28) bir ileri geçiş, MAC dökümü:")
    T, d, N = 256, 1152, 28
    qkv_cik_mlp = 12 * T * d * d
    dikkat = 2 * T * T * d
    modul = 6 * d * d
    blok = qkv_cik_mlp + dikkat + modul
    ek = T * 16 * d + T * d * 32 + 256 * d + d * d + 2 * d * d
    print(f"    T d^2 = {T * d * d:,}; 12 T d^2 = {qkv_cik_mlp:,}; 2 T^2 d = {dikkat:,}; 6 d^2 = {modul:,}")
    print(f"    blok = {blok:,}; 28 blok = {N * blok:,}; ek (yama gömme, son katman, t gömmesi, son modülasyon) = {ek:,}")
    print(f"    toplam = {N * blok + ek:,} MAC = {(N * blok + ek) / 1e9:.2f} G; formül işlevi mac_dit: {mac_dit(32, 4, 2, d, N) / 1e9:.2f} G")
    cap = 2 * T * d * d + 2 * T * 2 * d + 4 * d * d
    print(f"    çapraz dikkat ek yükü: blok başına q + çıkış 2 T d^2 = {2 * T * d * d:,}, M = 2 için anahtar-değer ve dikkat {cap - 2 * T * d * d:,}; toplam ek {N * cap:,} = {N * cap / (N * blok + ek) * 100:.2f} %")
    T2 = T + 2
    bi = N * (12 * T2 * d * d + 2 * T2 * T2 * d) - N * (qkv_cik_mlp + dikkat)
    print(f"    bağlam içi: T = {T2} token; blok başına fark {12 * T2 * d * d + 2 * T2 * T2 * d - qkv_cik_mlp - dikkat:,}")

    print("(g) Örnekleme bütçesi (makale §5.2): Gflops x adım")
    print(f"    DiT-L/2, 1000 adım: 80,71 x 1000 = {80.71 * 1000 / 1000:.2f} Tflops; DiT-XL/2, 128 adım: 118,64 x 128 = {118.64 * 128 / 1000:.2f} Tflops; oran {80.71 * 1000 / (118.64 * 128):.2f}")
    print(f"    eğitim hesabı (makale Şekil 9): Gflops x batch x adım x 3; DiT-XL/2, 400K adım, batch 256: {118.64 * 256 * 400000 * 3:.4e} Gflops")

    print("(h) Yönlendirme (makale §3.1): eps = eps_u + s (eps_c - eps_u); eps_u = 0,2, eps_c = 0,5")
    for s_ in (1.0, 1.5, 4.0):
        print(f"    s = {s_}: eps = {0.2 + s_ * (0.5 - 0.2):.2f}")


# ====================================================================== 2-3. şekil ve kimlik denetimi
def sekil_ve_kimlik():
    baslik("2. Şekil denetimi")
    tohum_sabitle(0)
    for I, C, p in ((4, 1, 1), (4, 1, 2), (4, 1, 4), (32, 4, 2), (32, 4, 4), (32, 4, 8)):
        z = torch.randn(3, C, I, I, dtype=torch.float64)
        x = yamala(z, p)
        ref = rearrange(z, "b c (h p) (w q) -> b (h w) (p q c)", p=p, q=p)
        gidis = (yama_geri(x, p, C) - z).abs().max().item()
        print(f"I = {I:2d}, C = {C}, p = {p}: token {tuple(x.shape)}; gidiş-dönüş maks fark {gidis:.1e}; einops ile eşit: {bool(torch.equal(x, ref))}")
    # doğrusal gömme = evrişim (adım p)
    z = torch.randn(2, 4, 32, 32, dtype=torch.float64)
    p, d = 4, 16
    lin = nn.Linear(p * p * 4, d).double()
    ev = nn.Conv2d(4, d, p, stride=p).double()
    with torch.no_grad():
        ev.weight.copy_(lin.weight.reshape(d, p, p, 4).permute(0, 3, 1, 2))
        ev.bias.copy_(lin.bias)
    a = lin(yamala(z, p))
    b = ev(z).flatten(2).transpose(1, 2)
    print(f"yama gömmesi: Linear(p*p*C, d) ile Conv2d(C, d, p, adım p) arası maks fark {(a - b).abs().max().item():.1e}")
    # tam model çıktı şekli, öğrenilen varyans
    m = DiT(I=32, C=4, p=2, d=64, derinlik=2, bas=4, sigma_ogren=True, n_sinif=1000)
    cikis = m(torch.randn(2, 4, 32, 32), torch.rand(2), torch.tensor([3, 1000]))
    print(f"DiT(I=32, C=4, p=2, sigma_ogren=True): çıktı {tuple(cikis.shape)} = (B, 2C, I, I): ilk 4 kanal gürültü, son 4 kanal köşegen kovaryans")

    baslik("3. Başlangıçta kimlik ve ilk adım gradyanları")
    d, B, T = 64, 8, 4
    x = torch.randn(B, T, d)
    c = torch.randn(B, d)
    cs = torch.randn(B, 2, d)
    for tur in ("adaln_sifir", "adaln", "baglam_ici", "capraz"):
        tohum_sabitle(1)
        b = DiTBlok(d, 4, tur)
        if tur == "adaln_sifir":
            for a in (2, 5):
                nn.init.zeros_(b.mod[1].weight[a * d:(a + 1) * d])
                nn.init.zeros_(b.mod[1].bias[a * d:(a + 1) * d])
        with torch.no_grad():
            y = b(x, c, cs)
        print(f"blok {tur:12s}: maks |blok(x) - x| = {(y - x).abs().max().item():.3e}; ortalama |blok(x) - x| = {(y - x).abs().mean().item():.3e}")
    # ilk gradyan: yalnız kapı satırları gradyan alır
    tohum_sabitle(2)
    b = DiTBlok(d, 4, "adaln_sifir")
    for a in (2, 5):
        nn.init.zeros_(b.mod[1].weight[a * d:(a + 1) * d])
        nn.init.zeros_(b.mod[1].bias[a * d:(a + 1) * d])
    (b(x, c) * torch.randn(B, T, d)).sum().backward()
    W = b.mod[1].weight.grad
    ad = ["kaydır1", "ölçek1", "kapı1", "kaydır2", "ölçek2", "kapı2"]
    print("adaLN-Zero bloğu, ilk geri geçiş, ‖gradyan‖:")
    print("  modülasyon satırları: " + ", ".join(f"{ad[i]} {W[i * d:(i + 1) * d].norm().item():.4f}" for i in range(6)))
    print(f"  dikkat qkv ağırlığı {b.dikkat.qkv.weight.grad.norm().item():.4f}; MLP ilk katman {b.mlp[0].weight.grad.norm().item():.4f}")
    # tam model: çıktı sıfır
    m = DiT(I=4, C=1, p=1, d=64, derinlik=2, bas=4)
    z = torch.randn(5, 1, 4, 4)
    o = m(z, torch.rand(5), torch.randint(0, 10, (5,)))
    print(f"tam model (son doğrusal katman sıfır) çıktısı: maks |çıktı| = {o.abs().max().item():.1e}")


# ====================================================================== 4. makale tablosu: parametre ve Gflops
def tablo_dogrula():
    baslik("4. Makale Tablo 1 ve Tablo 4: parametre sayısı ve Gflops (I = 32, C = 4, öğrenilen varyans, 1000 sınıf)")
    print("model     parametre (M)  makale   Gflops  makale   MAC formülü / 1e9 = Gflops (makale)")
    sapma_p, sapma_g = [], []
    for ad, (g_ref, p_ref, fid) in TABLO4.items():
        ek, p = ad.split("/")
        N, d, bas = MODELLER[ek]
        with torch.device("meta"):
            m = DiT(I=32, C=4, p=int(p), d=d, derinlik=N, bas=bas, tur="adaln_sifir", sigma_ogren=True, n_sinif=1000)
        pm = parametre(m) / 1e6
        gf = mac_dit(32, 4, int(p), d, N) / 1e9
        sapma_p.append(abs(pm - p_ref) / p_ref)
        sapma_g.append(abs(gf - g_ref) / g_ref)
        print(f"DiT-{ad:5s} {pm:12.2f} {p_ref:8d} {gf:9.2f} {g_ref:7.2f}")
    print(f"en büyük bağıl sapma: parametre {max(sapma_p) * 100:.2f} %, Gflops {max(sapma_g) * 100:.2f} %")
    # torch FlopCounterMode ile çapraz denetim (1 örnek, CPU, DiT-S/2 ve B/4)
    from torch.utils.flop_counter import FlopCounterMode
    for ek, p in (("S", 2), ("B", 4)):
        N, d, bas = MODELLER[ek]
        m = DiT(I=32, C=4, p=p, d=d, derinlik=N, bas=bas, sigma_ogren=True, n_sinif=1000).eval()
        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            m(torch.randn(1, 4, 32, 32), torch.rand(1), torch.tensor([1]))
        print(f"FlopCounterMode DiT-{ek}/{p}: {fc.get_total_flops() / 1e9:.2f} GFLOP (2 x MAC); MAC = {fc.get_total_flops() / 2e9:.2f}; formül {mac_dit(32, 4, p, d, N) / 1e9:.2f}")
    # XL/2 koşullandırma ek yükü (makale: çapraz dikkat yaklaşık %15)
    N, d, bas = MODELLER["XL"]
    taban = mac_dit(32, 4, 2, d, N, tur="adaln_sifir")
    for tur in ("adaln", "capraz", "baglam_ici"):
        print(f"XL/2 {tur:10s}: {mac_dit(32, 4, 2, d, N, tur=tur) / 1e9:8.2f} G; adaLN-Zero'ya göre {(mac_dit(32, 4, 2, d, N, tur=tur) / taban - 1) * 100:+6.2f} %")
    print("XL/2 blok türleri, makale Tablo 4 (400K adım): tür, parametre M (makale), Gflops (makale), FID-50K (makale)")
    for tur, (pm_r, gf_r, fid_r) in {"baglam_ici": (449, 119.37, 35.24), "capraz": (598, 137.62, 26.14),
                                     "adaln": (600, 118.56, 25.21), "adaln_sifir": (675, 118.64, 19.47)}.items():
        with torch.device("meta"):
            mt = DiT(I=32, C=4, p=2, d=d, derinlik=N, bas=bas, tur=tur, sigma_ogren=True, n_sinif=1000)
        print(f"  {tur:12s} {parametre(mt) / 1e6:7.1f} ({pm_r}); {mac_dit(32, 4, 2, d, N, tur=tur) / 1e9:7.2f} ({gf_r}); FID {fid_r}")
    with torch.device("meta"):
        mx = DiT(I=32, C=4, p=2, d=d, derinlik=N, bas=bas, sigma_ogren=True, n_sinif=1000)
    mod = sum(parametre(b.mod) for b in mx.bloklar)
    print(f"XL/2: modülasyon katmanları {mod / 1e6:.1f} M parametre = toplamın {mod / parametre(mx) * 100:.1f} %")
    # token sayısı ile maliyet: p yarıya inince T 4 kat
    print("XL (N = 28, d = 1152) için p taraması, I = 32:")
    onceki = None
    for p in (8, 4, 2):
        g = mac_dit(32, 4, p, d, N) / 1e9
        print(f"  p = {p}: T = {(32 // p) ** 2:4d}; {g:7.2f} Gflops" + (f"; önceki p'ye oran {g / onceki:.2f}" if onceki else ""))
        onceki = g


# ====================================================================== 5. Gflops ile FID (makale)
def gflops_fid():
    baslik("5. Gflops ile FID (makale Tablo 4, 400K adım, 12 model)")
    g = np.array([v[0] for v in TABLO4.values()])
    f = np.array([v[2] for v in TABLO4.values()])
    pr = np.corrcoef(np.log10(g), f)[0, 1]
    sira = lambda a: np.argsort(np.argsort(a)).astype(float)
    sp = np.corrcoef(sira(g), sira(f))[0, 1]
    print(f"Pearson(log10 Gflops, FID) = {pr:.3f}; Spearman(Gflops, FID) = {sp:.3f}")
    k = np.polyfit(np.log10(g), np.log10(f), 1)
    print(f"log-log doğru: log10 FID = {k[0]:.3f} log10 Gflops + {k[1]:.3f} (eğim: Gflops 10 kat artınca FID x {10 ** k[0]:.2f})")
    print(f"Aynı Gflops, farklı model: S/2 ({TABLO4['S/2'][0]} G, {TABLO4['S/2'][1]} M param) FID {TABLO4['S/2'][2]}; "
          f"B/4 ({TABLO4['B/4'][0]} G, {TABLO4['B/4'][1]} M param) FID {TABLO4['B/4'][2]}")
    print(f"Aynı parametre, farklı yama: XL/8 {TABLO4['XL/8'][2]}, XL/4 {TABLO4['XL/4'][2]}, XL/2 {TABLO4['XL/2'][2]} (parametre 676 / 675 / 675 M)")
    print("U-Net karşılaştırması (makale §5.1): DiT-XL/2 118,6 Gflops; LDM-4 103,6; ADM-U 742; ADM 1120. Yönlendirmeli FID-50K: DiT-XL/2 2,27; önceki en iyi (LDM) 3,60.")
    return g, f, k


# ====================================================================== 6-8. Ders 0018 gizillerinde eğitim
def veri_hazirla():
    vae = v3.vae_yukle(16, CIHAZ)
    for q in vae.parameters():
        q.requires_grad_(False)
    veri = v3.mnist(CIHAZ)
    Xe, ye = veri["egitim"], veri["egitim_y"]
    with torch.no_grad():
        mus, lvs = [], []
        for i in range(0, len(Xe), 5000):
            m_, lv_ = vae.kodla(Xe[i:i + 5000])
            mus.append(m_)
            lvs.append(lv_)
    mu_e, sig_e = torch.cat(mus), torch.exp(0.5 * torch.cat(lvs))
    tohum_sabitle(0)
    z_e = mu_e + sig_e * torch.randn_like(mu_e)
    c = 1.0 / z_e.std().item()
    sk = torch.load(d9.SINIFLANDIRICI, map_location=CIHAZ, weights_only=False)
    sinif = d9.Siniflandirici().to(CIHAZ)
    sinif.load_state_dict(sk["durum"])
    sinif.eval()
    return vae, mu_e, sig_e, ye, c, sinif, sk["mu_egitim"], sk["sigma_egitim"]


class Kosullu(nn.Module):
    """Sınıf etiketi sabit; (x, t) arayüzü: Ders 0018'in euler() işlevi bununla çalışır."""

    def __init__(self, m, y):
        super().__init__()
        self.m, self.y = m, y

    def forward(self, x, t):
        if not torch.is_tensor(t):
            t = torch.full((x.shape[0],), float(t), device=x.device)
        return self.m(x.reshape(-1, C_GIZIL, I_GIZIL, I_GIZIL), t.reshape(-1), self.y).reshape(x.shape[0], -1)


# >>> egit
def egit_dit(V, tur, p, d, derinlik, tohum, adim=ADIM, ad=""):
    """Ders 0018 hedefi (CFM, sigma_min = 0,01): E || x1 - (1-smin) x0 - v(x_t, t, y) ||^2, sınıf koşullu.
    Gizil x1 = c (mu + sigma eps); sınıf %10 oranında boş sınıfla değiştirilir (DiT; yönlendirme için)."""
    vae, mu_e, sig_e, ye, c, sinif, mu_ref, S_ref = V
    tohum_sabitle(tohum)
    model = DiT(p=p, d=d, derinlik=derinlik, bas=4, tur=tur).to(CIHAZ)
    ema = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.0, fused=True)
    son, t0 = [], time.time()
    for i in range(1, adim + 1):
        for g in opt.param_groups:
            g["lr"] = LR * min(1.0, i / ISINMA) * 0.5 * (1 + math.cos(math.pi * i / adim))
        j = torch.randint(0, mu_e.shape[0], (BATCH,), device=CIHAZ)
        x1 = c * (mu_e[j] + sig_e[j] * torch.randn(BATCH, 16, device=CIHAZ))
        y = torch.where(torch.rand(BATCH, device=CIHAZ) < SINIF_DUSUR, torch.full_like(ye[j], 10), ye[j])
        x0 = torch.randn_like(x1)
        t = torch.rand(BATCH, device=CIHAZ)
        xt = (1 - (1 - SMIN) * t[:, None]) * x0 + t[:, None] * x1
        hedef = x1 - (1 - SMIN) * x0
        v = model(xt.reshape(-1, C_GIZIL, I_GIZIL, I_GIZIL), t, y).reshape(BATCH, 16)
        kayip = ((v - hedef) ** 2).sum(1).mean()
        opt.zero_grad(set_to_none=True)
        kayip.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        d9.ema_guncelle(ema, model, EMA)
        if i > adim - 500:
            son.append(kayip.item())
    for q in ema.parameters():
        q.requires_grad_(False)
    return ema, float(np.mean(son)), time.time() - t0
# <<< egit


@torch.no_grad()
def degerlendir_dit(V, ema, tohum=123):
    """N_FID koşullu örnek (sınıf düzgün), Euler 20 adım; FID ve sınıf tutarlılığı (sınıflandırıcı argmax = istenen sınıf)."""
    vae, mu_e, sig_e, ye, c, sinif, mu_ref, S_ref = V
    tohum_sabitle(tohum)
    y = torch.arange(N_FID, device=CIHAZ) % 10
    x0 = torch.randn(N_FID, 16, device=CIHAZ)
    z = torch.cat([d18.euler(Kosullu(ema, y[i:i + 5000]), x0[i:i + 5000], EULER_ADIM) for i in range(0, N_FID, 5000)])
    img = torch.cat([torch.sigmoid(vae.coz(z[i:i + 5000] / c)) for i in range(0, N_FID, 5000)])
    oz = torch.cat([sinif.oznitelik(img[i:i + 2000]).double().cpu() for i in range(0, N_FID, 2000)]).numpy()
    fid = d9.fid_hesapla(oz.mean(0), np.cov(oz, rowvar=False), mu_ref, S_ref)
    tahmin = torch.cat([sinif(img[i:i + 2000]).argmax(1) for i in range(0, N_FID, 2000)])
    return fid, (tahmin == y).float().mean().item(), z


def kapilar(ema, n=4000):
    """Eğitilmiş adaLN-Zero'da kapıların ortalama |alfa| değeri (blok başına; t ve sınıf rastgele)."""
    with torch.no_grad():
        t = torch.rand(n, device=CIHAZ)
        y = torch.randint(0, 10, (n,), device=CIHAZ)
        te, ye = ema.gomme(t, y)
        cc = te + ye
        sonuc = []
        for b in ema.bloklar:
            _, _, g1, _, _, g2 = b.mod(cc).chunk(6, dim=1)
            sonuc.append((g1.abs().mean().item(), g2.abs().mean().item()))
    return sonuc


def egitim_deneyleri():
    V = veri_hazirla()
    vae, mu_e, sig_e, ye, c, sinif, mu_ref, S_ref = V
    baslik(f"6. Dört koşullandırma yöntemi (Ders 0018 gizilleri: 16 boyut = 1x4x4; p = 1, T = 16; d = 128, 4 blok, {ADIM} adım, batch {BATCH})")
    print(f"ölçek çarpanı c = {c:.5f}; sınıf düşürme {SINIF_DUSUR}; Euler {EULER_ADIM} adım; N = {N_FID}; FID: Ders 0001 sınıflandırıcı öznitelikleri")
    tohum_sabitle(1)
    j = torch.randperm(60000, device=CIHAZ)[:N_FID]
    with torch.no_grad():
        zc = c * (mu_e[j] + sig_e[j] * torch.randn(N_FID, 16, device=CIHAZ))
        img = torch.cat([torch.sigmoid(vae.coz(zc[i:i + 5000] / c)) for i in range(0, N_FID, 5000)])
        oz = torch.cat([sinif.oznitelik(img[i:i + 2000]).double().cpu() for i in range(0, N_FID, 2000)]).numpy()
        taban = d9.fid_hesapla(oz.mean(0), np.cov(oz, rowvar=False), mu_ref, S_ref)
        tahmin = torch.cat([sinif(img[i:i + 2000]).argmax(1) for i in range(0, N_FID, 2000)])
        taban_dogru = (tahmin == ye[j]).float().mean().item()
    print(f"taban: gerçek z ~ q(z|x) örneği kod çözücüden: FID {taban:.3f}; sınıflandırıcı doğruluğu {taban_dogru:.4f} (gizil modeller için tavan)")
    print("yöntem        blok parametre  MFlops/örnek  eğitim kaybı   FID    sınıf tutarlılığı  süre")
    sonuc, ilk = {}, None
    for tur in ("baglam_ici", "capraz", "adaln", "adaln_sifir"):
        fids, dogr, kaybi, par = [], [], [], 0
        for tohum in (0, 1):
            ema, kayip, sure = egit_dit(V, tur, 1, 128, 4, tohum)
            fid, dogru, _ = degerlendir_dit(V, ema)
            fids.append(fid), dogr.append(dogru), kaybi.append(kayip)
            par = parametre(ema)
            son_ema = ema
            if tur == "adaln_sifir" and tohum == 0:
                ilk = (kayip, fid, dogru)
            print(f"  [{tur}, tohum {tohum}] kayıp {kayip:.3f}, FID {fid:.2f}, tutarlılık {dogru:.4f}, {sure:.0f} sn", flush=True)
        sonuc[tur] = (np.mean(fids), np.std(fids, ddof=1), np.mean(dogr), np.mean(kaybi), par, mac_dit(I_GIZIL, C_GIZIL, 1, 128, 4, False, tur) / 1e6 * 2)
        if tur == "adaln_sifir":
            gate = kapilar(son_ema)
    for tur, (f, fs, dg, kb, par, mf) in sonuc.items():
        print(f"{tur:12s} {par:9,d}  {mf:12.3f}  {kb:12.3f}  {f:6.2f} ± {fs:4.2f}   {dg:.4f}")
    print("adaLN-Zero, eğitim sonrası ortalama |kapı| (blok: dikkat kapısı, MLP kapısı); başlangıçta hepsi 0:")
    for i, (a, b) in enumerate(gate):
        print(f"  blok {i}: {a:.4f}, {b:.4f}")

    baslik(f"7. Model boyutu x yama boyutu taraması (adaLN-Zero, 4 blok, {ADIM} adım, tohum 0; d = 128, p = 1 satırı bölüm 6'dan)")
    print("d     p   T  parametre   MFlops/örnek   kayıp    FID    tutarlılık")
    tarama = []
    for d in (64, 128):
        for p in (4, 2, 1):
            if (d, p) == (128, 1):                       # bölüm 6'daki adaLN-Zero, tohum 0 koşusu (aynı ayar)
                kayip, fid, dogru = ilk
                ema = DiT(p=p, d=d, derinlik=4, bas=4, tur="adaln_sifir")
            else:
                ema, kayip, sure = egit_dit(V, "adaln_sifir", p, d, 4, 0)
                fid, dogru, _ = degerlendir_dit(V, ema)
            mf = mac_dit(I_GIZIL, C_GIZIL, p, d, 4, False, "adaln_sifir") / 1e6 * 2
            tarama.append((d, p, (I_GIZIL // p) ** 2, parametre(ema), mf, kayip, fid, dogru))
            print(f"{d:3d}  {p:2d}  {(I_GIZIL // p) ** 2:2d}  {parametre(ema):9,d}   {mf:10.3f}   {kayip:7.3f}  {fid:6.2f}   {dogru:.4f}", flush=True)
    A = np.array([(t[4], t[6]) for t in tarama])
    r = np.corrcoef(np.log10(A[:, 0]), A[:, 1])[0, 1]
    print(f"Pearson(log10 MFlops, FID) = {r:.3f} ({len(tarama)} model); MFlops = 2 x MAC (FLOP sayımı)")
    return V, sonuc, gate, tarama, taban


# ====================================================================== sınav ve alıştırma sayıları
def sinav_sayilari():
    baslik("8. Sınav ve alıştırma sayıları")
    print(f"S1: I = 64, C = 4, p = 4: T = {(64 // 4) ** 2}; token boyu {4 * 4 * 4}")
    print(f"S2: DiT-B/2 I = 32: T = {(32 // 2) ** 2}; p = 4: {(32 // 4) ** 2}; oran {(32 // 2) ** 2 / (32 // 4) ** 2:.1f}")
    d = 6
    print(f"S3: adaLN-Zero d = {d}: Linear(d, 6d) ağırlık {d * 6 * d}, yanlılık {6 * d}, toplam {6 * d * d + 6 * d}; adaLN (4d): {4 * d * d + 4 * d}")
    print(f"S4: x = 3,0; alfa = 0,25; F(h) = -4,0 -> x + alfa F = {3.0 + 0.25 * -4.0}")
    print(f"S5: p = 8 için XL: {mac_dit(32, 4, 8, 1152, 28) / 1e9:.2f} G; p = 2 ile oran {mac_dit(32, 4, 2, 1152, 28) / mac_dit(32, 4, 8, 1152, 28):.2f}")
    # alıştırma 1: 512x512 görüntü, f = 8 -> 64x64x4 gizil, p = 2
    I = 64
    print(f"A1: 512x512 görüntü -> 64x64x4 gizil; p = 2: T = {(I // 2) ** 2}; dikkat matrisi T^2 = {((I // 2) ** 2) ** 2:,}; p = 4: T = {(I // 4) ** 2}, T^2 = {((I // 4) ** 2) ** 2:,}")
    print(f"    DiT-XL/2 maliyeti I = 64: {mac_dit(64, 4, 2, 1152, 28) / 1e9:.1f} Gflops (I = 32: {mac_dit(32, 4, 2, 1152, 28) / 1e9:.1f}); oran {mac_dit(64, 4, 2, 1152, 28) / mac_dit(32, 4, 2, 1152, 28):.2f}")
    # alıştırma 2: kapı olmadan (adaLN) başta kimlik değil; adaLN-Zero parametre farkı
    for ek in ("S", "XL"):
        N, d_, _ = MODELLER[ek]
        print(f"A2: DiT-{ek}: adaLN-Zero ile adaLN modülasyon parametre farkı = {N} x (2 d^2 + 2 d) = {N * (2 * d_ * d_ + 2 * d_):,}")
    # alıştırma 3: p = 8 -> p = 2 Gflops, S/2 vs B/4
    print(f"A3: DiT-S/2 {mac_dit(32, 4, 2, 384, 12) / 1e9:.2f} G ve DiT-B/4 {mac_dit(32, 4, 4, 768, 12) / 1e9:.2f} G (makale 6,06 ve 5,56)")


# ====================================================================== şekiller
def sekiller(g, f, k, sonuc, tarama, taban):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    a = ax[0]
    for ad, (gg, _, ff) in TABLO4.items():
        a.scatter(gg, ff, color="tab:blue")
        a.annotate(ad, (gg, ff), textcoords="offset points", xytext=(4, 4), fontsize=8)
    xs = np.logspace(np.log10(0.3), np.log10(150), 50)
    a.plot(xs, 10 ** (k[1] + k[0] * np.log10(xs)), "k--", lw=1, label=f"log-log doğru, eğim {k[0]:.2f}")
    a.set_xscale("log"), a.set_yscale("log")
    a.set_xlabel("Gflops (bir ileri geçiş)"), a.set_ylabel("FID-50K (400K adım)")
    a.set_title("Makale Tablo 4: 12 DiT modeli"), a.legend()
    a = ax[1]
    for d in (64, 128):
        s = [t for t in tarama if t[0] == d]
        a.plot([t[4] for t in s], [t[6] for t in s], "o-", label=f"d = {d}")
        for t in s:
            a.annotate(f"p={t[1]}", (t[4], t[6]), textcoords="offset points", xytext=(4, 4), fontsize=8)
    a.axhline(taban, color="gray", ls=":", label="gerçek gizil tabanı")
    a.set_xscale("log"), a.set_yscale("log")
    a.set_xlabel("MFlops/örnek (2 x MAC)"), a.set_ylabel("FID (Ders 0001 sınıflandırıcısı)")
    a.set_title("Bu ders: Ders 0018 gizilleri"), a.legend()
    fig.tight_layout()
    fig.savefig(CIKTI / "0020_gflops_fid.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ad = list(sonuc)
    ax[0].bar(range(4), [sonuc[t][0] for t in ad], yerr=[sonuc[t][1] for t in ad], color=["tab:gray", "tab:olive", "tab:blue", "tab:red"])
    ax[0].set_xticks(range(4)), ax[0].set_xticklabels(["bağlam içi", "çapraz\ndikkat", "adaLN", "adaLN-Zero"])
    ax[0].set_ylabel("FID (2 tohum, ortalama ± std)"), ax[0].set_title("Koşullandırma yöntemi")
    ax[1].bar(range(4), [sonuc[t][2] for t in ad], color=["tab:gray", "tab:olive", "tab:blue", "tab:red"])
    ax[1].set_xticks(range(4)), ax[1].set_xticklabels(["bağlam içi", "çapraz\ndikkat", "adaLN", "adaLN-Zero"])
    ax[1].set_ylabel("sınıf tutarlılığı"), ax[1].set_title("İstenen sınıf üretiliyor mu")
    fig.tight_layout()
    fig.savefig(CIKTI / "0020_kosullandirma.png", dpi=130)
    plt.close(fig)


def main():
    elle()
    sekil_ve_kimlik()
    tablo_dogrula()
    g, f, k = gflops_fid()
    print(f"torch {torch.__version__}, cihaz {CIHAZ}, {torch.cuda.get_device_name(0) if CIHAZ == 'cuda' else ''}")
    V, sonuc, gate, tarama, taban = egitim_deneyleri()
    sinav_sayilari()
    sekiller(g, f, k, sonuc, tarama, taban)
    if CIHAZ == "cuda":
        print(f"\ntepe GPU bellek {torch.cuda.max_memory_allocated() / 1e9:.2f} GB; toplam süre {time.time() - T0:.0f} sn")


if __name__ == "__main__":
    main()
