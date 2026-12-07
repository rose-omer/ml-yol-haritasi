"""Ders 0009 — Swin: pencereli hiyerarşik transformer.

Bölümler:
  1. Pencereye bölme ve geri birleştirme (view/permute); elle 4x4 örnek; timm ile karşılaştırma
  2. Döngüsel kaydırma ve dikkat maskesi sıfırdan; elle 4x4 örnek; timm maskesiyle karşılaştırma
  3. Göreli konum sapması: indeks tablosu sıfırdan; timm ile karşılaştırma
  4. Denklik: döngüsel kaydırma + maske = kaydırılmış pencerelerle doğrudan (küresel, maskeli) dikkat
  5. Tam Swin bloğu sıfırdan; timm bloğuyla aynı ağırlıkla karşılaştırma
  6. Yama birleştirme sıfırdan; timm ile ve 2x2 adım 2 evrişimle karşılaştırma
  7. Maliyet: denklem (1)-(2) ile FlopCounterMode; Swin-T/S/B parametre ve MAC formülü
  8. GPU: küresel ve pencereli dikkatin gecikme ve tepe belleği, belirteç sayısına göre
  9. Omurga tablosu: ResNet-50, ConvNeXt-T, ViT-S/16, Swin-T (parametre, MAC, gecikme, bellek, lisans)
  10. Şekiller: pencere ve kaydırma (fruits.jpg), maliyet, omurga

Çalıştırma (GPU, tek süreç kilidiyle):
  asama-5/.venv-gpu/Scripts/python.exe araclar/gpu_calistir.py asama-5/.venv-gpu/Scripts/python.exe asama-5/kod/0009_swin_pencere.py
"""
import math
import os
import time

import cv2
import matplotlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import timm  # noqa: E402
from timm.models import swin_transformer as ts  # noqa: E402
from torch.utils.flop_counter import FlopCounterMode  # noqa: E402

torch.manual_seed(0)
np.random.seed(0)
torch.set_printoptions(precision=4, linewidth=120)
KOK = os.path.dirname(os.path.abspath(__file__))
CIKTI = os.path.join(KOK, "cikti")
GORUNTU = os.path.join(KOK, "..", "..", "asama-4", "veri", "opencv", "fruits.jpg")
GPU = torch.cuda.is_available()
print(f"torch {torch.__version__}, timm {timm.__version__}, numpy {np.__version__}, "
      f"GPU: {torch.cuda.get_device_name(0) if GPU else 'yok'}")


def mac_say(model, *girdi):
    """FlopCounterMode FLOP sayar (1 çarpma + 1 toplama = 2 FLOP); MAC = FLOP / 2."""
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        model(*girdi)
    return fc.get_total_flops() // 2


def param_say(model):
    return sum(p.numel() for p in model.parameters())


# ---------------------------------------------------------------------------
# 1. Pencereye bölme ve geri birleştirme
# ---------------------------------------------------------------------------
print("\n=== 1. Pencereye bölme ve geri birleştirme ===")


def pencere_bol(x, M):
    """(B, H, W, C) -> (B*nW, M, M, C). nW = (H/M)(W/M); pencereler satır sırasıyla, B dışta."""
    B, H, W, C = x.shape
    x = x.view(B, H // M, M, W // M, M, C)      # (B, pencere satırı, iç satır, pencere sütunu, iç sütun, C)
    x = x.permute(0, 1, 3, 2, 4, 5)             # (B, pencere satırı, pencere sütunu, iç satır, iç sütun, C)
    return x.reshape(-1, M, M, C)


def pencere_birlestir(w, M, H, W):
    """pencere_bol'un tersi: (B*nW, M, M, C) -> (B, H, W, C)."""
    C = w.shape[-1]
    x = w.view(-1, H // M, W // M, M, M, C)     # (B, pencere satırı, pencere sütunu, iç satır, iç sütun, C)
    x = x.permute(0, 1, 3, 2, 4, 5)             # iç satırı pencere satırının yanına geri koy
    return x.reshape(-1, H, W, C)


x = torch.arange(16).view(1, 4, 4, 1)
print("girdi 4x4 (C=1):\n", x[0, :, :, 0])
w = pencere_bol(x, 2)
print("M=2 pencereleri (her satır bir pencere, satır sırasıyla):\n", w.view(4, 4))
yanlis = x.reshape(-1, 2, 2, 1)                 # permute'süz: bellekteki ardışık 4 sayıyı pencere sanar
print("permute'süz yanlış bölme:\n", yanlis.view(4, 4))
print("geri birleştirme birebir:", torch.equal(pencere_birlestir(w, 2, 4, 4), x))
xr = torch.randn(2, 56, 56, 96)
wr = pencere_bol(xr, 7)
print(f"(2, 56, 56, 96), M=7 -> {tuple(wr.shape)}; geri birleştirme birebir: "
      f"{torch.equal(pencere_birlestir(wr, 7, 56, 56), xr)}; timm window_partition ile birebir: "
      f"{torch.equal(wr, ts.window_partition(xr, (7, 7)))}; timm window_reverse ile birebir: "
      f"{torch.equal(pencere_birlestir(wr, 7, 56, 56), ts.window_reverse(wr, (7, 7), 56, 56))}")

# ---------------------------------------------------------------------------
# 2. Döngüsel kaydırma ve dikkat maskesi
# ---------------------------------------------------------------------------
print("\n=== 2. Döngüsel kaydırma ve dikkat maskesi ===")


def kaydirma_maskesi(H, W, M, s):
    """Kaydırılmış bölmede her belirtecin pencere kimliği, orijinal koordinatta:
    g(i) = floor((i - s) / M) in {-1, 0, ..., H/M - 1}. Kimlik = (g_satır + 1) * (W/M + 1) + (g_sütun + 1).
    Döngüsel kaydırmadan (roll -s) sonra kimlik haritası da kayar; aynı pencereye düşen iki belirteç
    yalnız kimlikleri eşitse birbirine bakabilir. Dönüş: kimlik, kaydırılmış kimlik, izin (nW, M², M²)."""
    gi = torch.div(torch.arange(H) - s, M, rounding_mode="floor")
    gj = torch.div(torch.arange(W) - s, M, rounding_mode="floor")
    kimlik = (gi[:, None] + 1) * (W // M + 1) + (gj[None, :] + 1)          # (H, W)
    kimlik_k = torch.roll(kimlik, shifts=(-s, -s), dims=(0, 1))            # pencereye bölünecek dizi
    pk = pencere_bol(kimlik_k.view(1, H, W, 1), M).reshape(-1, M * M)      # (nW, M²)
    izin = pk[:, :, None] == pk[:, None, :]                                # (nW, M², M²)
    return kimlik, kimlik_k, izin


kim, kim_k, izin = kaydirma_maskesi(4, 4, 2, 1)
print("H=W=4, M=2, s=1. Orijinal koordinatta kaydırılmış pencere kimliği:\n", kim)
print("roll(-1, -1) sonrası kimlik (pencereye bölünen dizi):\n", kim_k)
print("pencere başına kimlikler (satır sırasıyla):\n", pencere_bol(kim_k.view(1, 4, 4, 1), 2).view(4, 4))
for n in range(4):
    print(f"pencere {n} izin matrisi (1 = bakabilir):\n", izin[n].int())
blok = ts.SwinTransformerBlock(dim=4, input_resolution=(4, 4), num_heads=1, window_size=2, shift_size=1)
print("timm maskesi (0 / -100) ile izin aynı:", torch.equal(blok.attn_mask == 0, izin))
_, _, izin56 = kaydirma_maskesi(56, 56, 7, 3)
blok56 = ts.SwinTransformerBlock(dim=96, input_resolution=(56, 56), num_heads=3, window_size=7, shift_size=3)
print(f"56x56, M=7, s=3: izin şekli {tuple(izin56.shape)}; timm ile aynı: "
      f"{torch.equal(blok56.attn_mask == 0, izin56)}")
karisik = (~izin56).flatten(1).any(1)
print(f"maske içeren pencere: {int(karisik.sum())} / {izin56.shape[0]}; "
      f"engellenen çift oranı: {float((~izin56).float().mean()):.4f}")
# Elle örnekteki softmax: logitler [1, 2, 0, 1], yalnız 0 ve 2 izinli
lg = torch.tensor([1.0, 2.0, 0.0, 1.0], dtype=torch.float64)
iz = torch.tensor([True, False, True, False])
print("maskeli softmax (-inf):", lg.masked_fill(~iz, float("-inf")).softmax(0))
print("maskeli softmax (-100):", (lg + torch.where(iz, 0.0, -100.0)).softmax(0))
print("maskesiz softmax       :", lg.softmax(0))

# ---------------------------------------------------------------------------
# 3. Göreli konum sapması, pencere dikkati, Swin bloğu
# ---------------------------------------------------------------------------
print("\n=== 3. Göreli konum indeksi ===")


def goreli_indeks(M):
    """B_ij = B̂[Δy + M - 1, Δx + M - 1]; düzleştirilmiş indeks (Δy + M - 1)(2M - 1) + (Δx + M - 1)."""
    y, xx = torch.meshgrid(torch.arange(M), torch.arange(M), indexing="ij")
    p = torch.stack([y.flatten(), xx.flatten()], 1)          # (M², 2): pencere içi konumlar, satır sırasıyla
    d = p[:, None, :] - p[None, :, :]                         # (M², M², 2): Δ = p_i - p_j
    return (d[..., 0] + M - 1) * (2 * M - 1) + (d[..., 1] + M - 1)


print("M=2 indeks matrisi:\n", goreli_indeks(2))
print("timm ile aynı (M=2, M=7):", torch.equal(goreli_indeks(2), ts.get_relative_position_index(2, 2)),
      torch.equal(goreli_indeks(7), ts.get_relative_position_index(7, 7)))
i7 = goreli_indeks(7)
print(f"M=7: B girdi sayısı {i7.numel()}, farklı indeks {i7.unique().numel()} = (2M-1)^2 = {13 ** 2}, "
      f"aralık [{int(i7.min())}, {int(i7.max())}]")
print(f"öteleme: ((0,0),(0,1)) indeksi {int(i7[0, 1])}, ((5,5),(5,6)) indeksi {int(i7[5 * 7 + 5, 5 * 7 + 6])}")


class PencereDikkati(nn.Module):
    """W-MSA: pencere içinde çok başlı öz-dikkat + göreli konum sapması. Adlar timm ile aynı."""

    def __init__(self, C, h, M):
        super().__init__()
        self.h, self.d = h, C // h
        self.qkv = nn.Linear(C, 3 * C)
        self.proj = nn.Linear(C, C)
        self.relative_position_bias_table = nn.Parameter(torch.randn((2 * M - 1) ** 2, h) * 0.02)
        self.register_buffer("indeks", goreli_indeks(M), persistent=False)

    def sapma(self):
        N = self.indeks.shape[0]
        return self.relative_position_bias_table[self.indeks.view(-1)].view(N, N, self.h).permute(2, 0, 1)

    def forward(self, x, izin=None):              # x: (B*nW, N, C); izin: (nW, N, N) bool
        Bn, N, C = x.shape
        q, k, v = self.qkv(x).view(Bn, N, 3, self.h, self.d).permute(2, 0, 3, 1, 4)   # her biri (Bn, h, N, d)
        a = q @ k.transpose(-2, -1) / math.sqrt(self.d) + self.sapma()                # (Bn, h, N, N)
        if izin is not None:
            nW = izin.shape[0]
            a = a.view(-1, nW, self.h, N, N).masked_fill(~izin[None, :, None], float("-inf")).view(-1, self.h, N, N)
        a = a.softmax(-1)
        return self.proj((a @ v).transpose(1, 2).reshape(Bn, N, C))


class Mlp(nn.Module):
    def __init__(self, C, oran=4):
        super().__init__()
        self.fc1, self.act, self.fc2 = nn.Linear(C, oran * C), nn.GELU(), nn.Linear(oran * C, C)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class SwinBlok(nn.Module):
    """Denklem (3)'ün bir yarısı: z^ = (S)W-MSA(LN(z)) + z, z' = MLP(LN(z^)) + z^."""

    def __init__(self, C, h, M, s, H, W):
        super().__init__()
        self.M, self.s = M, s
        self.norm1, self.attn = nn.LayerNorm(C), PencereDikkati(C, h, M)
        self.norm2, self.mlp = nn.LayerNorm(C), Mlp(C)
        self.register_buffer("izin", kaydirma_maskesi(H, W, M, s)[2] if s else None, persistent=False)

    def dikkat(self, y, maske=True):
        B, H, W, C = y.shape
        M, s = self.M, self.s
        if s:
            y = torch.roll(y, shifts=(-s, -s), dims=(1, 2))         # döngüsel kaydırma (sola-yukarı)
        yw = pencere_bol(y, M).reshape(-1, M * M, C)                 # (B*nW, M², C)
        yw = self.attn(yw, self.izin if maske else None)
        y = pencere_birlestir(yw.view(-1, M, M, C), M, H, W)
        if s:
            y = torch.roll(y, shifts=(s, s), dims=(1, 2))           # ters kaydırma
        return y

    def forward(self, x):                                            # x: (B, H, W, C)
        x = x + self.dikkat(self.norm1(x))
        return x + self.mlp(self.norm2(x))


print("\n=== 4. Denklik: döngüsel kaydırma + maske = kaydırılmış pencerelerde doğrudan dikkat ===")
torch.manual_seed(0)
H = W = 8
M, s, C, h = 4, 2, 8, 2
bl = SwinBlok(C, h, M, s, H, W).double()
with torch.no_grad():
    bl.attn.relative_position_bias_table.normal_(0, 1.0)         # sapma etkisi görünsün
y = torch.randn(2, H, W, C, dtype=torch.float64)


def dogrudan_kaydirilmis(y, att, M, s):
    """Küresel dikkat; belirteç i yalnız aynı kaydırılmış penceredeki j'ye bakar (g(i) eşitliği).
    Sapma: orijinal koordinatta Δ ile aynı tablodan. Kaydırma, roll, pencere bölme yok."""
    B, H, W, C = y.shape
    g = torch.div(torch.arange(H) - s, M, rounding_mode="floor")
    gy, gx = torch.meshgrid(g, g, indexing="ij")
    ky, kx = torch.meshgrid(torch.arange(H), torch.arange(W), indexing="ij")
    grup = torch.stack([gy.flatten(), gx.flatten()], 1)
    konum = torch.stack([ky.flatten(), kx.flatten()], 1)
    izin = (grup[:, None] == grup[None, :]).all(-1)                          # (HW, HW)
    d = (konum[:, None] - konum[None, :]).clamp(-(M - 1), M - 1)             # izinli çiftte zaten aralıkta
    ind = (d[..., 0] + M - 1) * (2 * M - 1) + (d[..., 1] + M - 1)
    sap = att.relative_position_bias_table[ind.view(-1)].view(H * W, H * W, att.h).permute(2, 0, 1)
    z = y.reshape(B, H * W, C)
    q, k, v = att.qkv(z).view(B, H * W, 3, att.h, att.d).permute(2, 0, 3, 1, 4)
    a = (q @ k.transpose(-2, -1) / math.sqrt(att.d) + sap).masked_fill(~izin, float("-inf")).softmax(-1)
    return att.proj((a @ v).transpose(1, 2).reshape(B, H * W, C)).view(B, H, W, C), izin


with torch.no_grad():
    yd, izin_d = dogrudan_kaydirilmis(y, bl.attn, M, s)
    yk = bl.dikkat(y)
    ym = bl.dikkat(y, maske=False)
naif = (math.ceil(H / M) + 1) ** 2
print(f"H=W=8, M=4, s=2: düzenli pencere {(H // M) ** 2}, naif kaydırılmış pencere {naif} "
      f"(oran {naif / (H // M) ** 2:.2f}), döngüsel kaydırmada {(H // M) ** 2}")
print(f"en büyük fark (kaydırma+maske vs doğrudan): {float((yk - yd).abs().max()):.2e}  [eşik 1e-12]")
fark = (ym - yd).abs().amax(-1)
print(f"maskesiz döngüsel kaydırma: en büyük fark {float(fark.max()):.3f}; yanlış belirteç "
      f"{int((fark > 1e-9).sum())} / {fark.numel()}")
print("doğrudan yöntemde her belirtecin izinli komşu sayısı (8x8):\n", izin_d.sum(1).view(8, 8))

print("\n=== 5. Tam Swin bloğu: sıfırdan ile timm ===")
torch.manual_seed(0)
for s_ in (0, 3):
    tb = ts.SwinTransformerBlock(dim=96, input_resolution=(56, 56), num_heads=3, window_size=7,
                                 shift_size=s_).double().eval()
    with torch.no_grad():
        tb.attn.relative_position_bias_table.normal_(0, 1.0)
    bz = SwinBlok(96, 3, 7, s_, 56, 56).double().eval()
    sonuc = bz.load_state_dict(tb.state_dict(), strict=True)
    xx = torch.randn(2, 56, 56, 96, dtype=torch.float64)
    with torch.no_grad():
        fk = float((bz(xx) - tb(xx)).abs().max())
    print(f"kaydırma s={s_}: state_dict birebir yüklendi ({sonuc}); en büyük fark {fk:.2e}  [eşik 1e-10]")

# ---------------------------------------------------------------------------
# 6. Yama birleştirme
# ---------------------------------------------------------------------------
print("\n=== 6. Yama birleştirme ===")


class YamaBirlestir(nn.Module):
    """2x2 komşu belirteci kanal ekseninde birleştir (4C), LN, doğrusal 4C -> 2C (sapmasız)."""

    def __init__(self, C):
        super().__init__()
        self.norm = nn.LayerNorm(4 * C)
        self.reduction = nn.Linear(4 * C, 2 * C, bias=False)

    @staticmethod
    def birlestir(x):                                  # (B, H, W, C) -> (B, H/2, W/2, 4C)
        x0 = x[:, 0::2, 0::2]                          # sol üst
        x1 = x[:, 1::2, 0::2]                          # sol alt
        x2 = x[:, 0::2, 1::2]                          # sağ üst
        x3 = x[:, 1::2, 1::2]                          # sağ alt
        return torch.cat([x0, x1, x2, x3], -1)

    def forward(self, x):
        return self.reduction(self.norm(self.birlestir(x)))


torch.set_grad_enabled(False)                   # bundan sonra yalnız ileri geçiş (eğitim adımı açıkça açar)
x = torch.arange(16.0).view(1, 4, 4, 1)
print("4x4 girdi -> 2x2 çıkış, her konumda birleştirilen 4 sayı:\n", YamaBirlestir.birlestir(x)[0])
torch.manual_seed(0)
tp = ts.PatchMerging(dim=96)
with torch.no_grad():
    tp.norm.weight.normal_(1, 0.1)
    tp.norm.bias.normal_(0, 0.1)
yb = YamaBirlestir(96)
yb.load_state_dict(tp.state_dict(), strict=True)
xx = torch.randn(2, 56, 56, 96)
B_, H_, W_, C_ = xx.shape
timm_sira = xx.reshape(B_, H_ // 2, 2, W_ // 2, 2, C_).permute(0, 1, 3, 4, 2, 5).flatten(3)
print(f"birleştirme sırası timm ile birebir: {torch.equal(YamaBirlestir.birlestir(xx), timm_sira)}; "
      f"çıkış şekli {tuple(yb(xx).shape)}; timm ile en büyük fark {float((yb(xx) - tp(xx)).abs().max()):.2e}")
# LN'siz kısım = 2x2, adım 2 evrişim: ağırlık[o, c, dy, dx] = W[o, (2*dx + dy)*C + c]
Wl = yb.reduction.weight.detach().view(192, 2, 2, 96)        # (o, dx, dy, c)
Wc = Wl.permute(0, 3, 2, 1).contiguous()                     # (o, c, dy, dx)
evr = F.conv2d(xx.permute(0, 3, 1, 2), Wc, stride=2).permute(0, 2, 3, 1)
dogr = yb.reduction(YamaBirlestir.birlestir(xx))
print(f"normalizasyonsuz yama birleştirme = Conv2d(96, 192, k=2, s=2): en büyük fark "
      f"{float((evr - dogr).abs().max()):.2e}  [eşik 1e-4, float32]")

# ---------------------------------------------------------------------------
# 7. Maliyet: denklem (1)-(2), Swin-T/S/B
# ---------------------------------------------------------------------------
print("\n=== 7. Maliyet: denklem (1) ve (2) ===")


class KureselDikkat(nn.Module):
    """MSA: bütün hw belirteç birbirine bakar (ViT'deki gibi)."""

    def __init__(self, C, h):
        super().__init__()
        self.h, self.d = h, C // h
        self.qkv, self.proj = nn.Linear(C, 3 * C), nn.Linear(C, C)

    def forward(self, x):                               # (B, N, C)
        B, N, C = x.shape
        q, k, v = self.qkv(x).view(B, N, 3, self.h, self.d).permute(2, 0, 3, 1, 4)
        a = (q @ k.transpose(-2, -1) / math.sqrt(self.d)).softmax(-1)
        return self.proj((a @ v).transpose(1, 2).reshape(B, N, C))


def omega_msa(h_, w_, C):
    return 4 * h_ * w_ * C ** 2 + 2 * (h_ * w_) ** 2 * C


def omega_wmsa(h_, w_, C, M):
    return 4 * h_ * w_ * C ** 2 + 2 * M ** 2 * h_ * w_ * C


C, hb, M = 96, 3, 7
for n in (56, 112):
    km = KureselDikkat(C, hb)
    pm = PencereDikkati(C, hb, M)
    m1 = mac_say(km, torch.randn(1, n * n, C))
    m2 = mac_say(pm, torch.randn((n // M) ** 2, M * M, C))
    print(f"h=w={n} (girdi {4 * n}x{4 * n}), C={C}: MSA ölçülen {m1:,} formül {omega_msa(n, n, C):,} | "
          f"W-MSA ölçülen {m2:,} formül {omega_wmsa(n, n, C, M):,} | oran {m1 / m2:.2f}; "
          f"dikkat terimleri oranı hw/M^2 = {n * n / M ** 2:.0f}")
hd, wd = 200, 336                                   # COCO tipi 800x1344 girdi, aşama 1 (yalnız formül)
print(f"800x1344 girdi, aşama 1 (h={hd}, w={wd}, hw={hd * wd:,}): 4hwC^2 = {4 * hd * wd * C ** 2:,}; "
      f"2(hw)^2C = {2 * (hd * wd) ** 2 * C:,}; 2M^2hwC = {2 * M ** 2 * hd * wd * C:,}; "
      f"küresel dikkat matrisi (3 baş, fp16) {(hd * wd) ** 2 * 3 * 2 / 2 ** 30:.1f} GiB")


def swin_param(C, derinlik, baslar, M=7, sinif=1000, yama=4):
    p = yama * yama * 3 * C + C + 2 * C                       # yama gömme (evrişim + sapma) + LN
    for i, (dn, hh) in enumerate(zip(derinlik, baslar)):
        c = C * 2 ** i
        if i > 0:
            p += 8 * (c // 2) ** 2 + 2 * 2 * c                # yama birleştirme: LN(4C') + doğrusal 4C' -> 2C'
        p += dn * (12 * c * c + 13 * c + (2 * M - 1) ** 2 * hh)
    c = C * 2 ** (len(derinlik) - 1)
    return p + 2 * c + c * sinif + sinif                      # son LN + sınıflandırıcı


def swin_mac(C, derinlik, M=7, girdi=224, sinif=1000, yama=4):
    n = girdi // yama
    m = n * n * yama * yama * 3 * C                           # yama gömme
    for i, dn in enumerate(derinlik):
        c = C * 2 ** i
        if i > 0:
            n //= 2
            m += n * n * 4 * (c // 2) * c                     # yama birleştirme
        mm = min(M, n)                                        # son aşamada pencere = harita (7x7)
        m += dn * (12 * n * n * c * c + 2 * mm * mm * n * n * c)
    return m + c * sinif


print("\nSwin yapılandırmaları (224x224, M=7):")
print(f"{'model':8s} {'C':>4s} {'derinlik':>14s} {'başlar':>16s} {'parametre (timm)':>17s} "
      f"{'formül':>12s} {'GMAC (ölçülen)':>15s} {'formül':>14s}")
for ad, tn, Cc, dr, bs in [("Swin-T", "swin_tiny_patch4_window7_224", 96, (2, 2, 6, 2), (3, 6, 12, 24)),
                           ("Swin-S", "swin_small_patch4_window7_224", 96, (2, 2, 18, 2), (3, 6, 12, 24)),
                           ("Swin-B", "swin_base_patch4_window7_224", 128, (2, 2, 18, 2), (4, 8, 16, 32))]:
    mdl = timm.create_model(tn, pretrained=False).eval()
    pt, mt = param_say(mdl), mac_say(mdl, torch.randn(1, 3, 224, 224))
    print(f"{ad:8s} {Cc:4d} {str(dr):>14s} {str(bs):>16s} {pt:17,d} {swin_param(Cc, dr, bs):12,d} "
          f"{mt / 1e9:15.4f} {swin_mac(Cc, dr) / 1e9:14.4f}  eşit: {pt == swin_param(Cc, dr, bs)}, "
          f"{mt == swin_mac(Cc, dr)}")
    if ad == "Swin-T":
        tablo_p = sum(m.relative_position_bias_table.numel() for m in mdl.modules()
                      if hasattr(m, "relative_position_bias_table"))
        print(f"         Swin-T göreli sapma tablolarının toplamı: {tablo_p:,} = 169 x 138 = {169 * 138:,}")
        for i, st in enumerate(mdl.layers):
            b0 = st.blocks[0]
            print(f"         aşama {i + 1}: pencere {b0.window_size}, kaydırma blok0 {b0.shift_size}, "
                  f"blok1 {st.blocks[1].shift_size}")

# ---------------------------------------------------------------------------
# 8. GPU: küresel ve pencereli dikkat
# ---------------------------------------------------------------------------


def gecikme(fn, isinma, tekrar):
    """synchronize ile duvar saati; ortanca ms."""
    with torch.inference_mode():
        for _ in range(isinma):
            fn()
        torch.cuda.synchronize()
        s_ = []
        for _ in range(tekrar):
            t0 = time.perf_counter()
            fn()
            torch.cuda.synchronize()
            s_.append(time.perf_counter() - t0)
    return float(np.median(s_) * 1e3)


def tepe_bellek(fn):
    """fn'in bu çağrıda ayırdığı tepe bellek (GB), çağrı öncesi ayrılmış bellek düşülür."""
    torch.cuda.synchronize()
    taban = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    fn()
    torch.cuda.synchronize()
    return (torch.cuda.max_memory_allocated() - taban) / 2 ** 30


dikkat_olc = []
if GPU:
    print("\n=== 8. GPU: küresel ve pencereli dikkat (C=96, 3 baş, M=7, batch 1, fp16, açık matris çarpımı) ===")
    torch.backends.cudnn.benchmark = True
    km = KureselDikkat(96, 3).cuda().half().eval()
    pm = PencereDikkati(96, 3, 7).cuda().half().eval()
    for n in (28, 42, 56, 84, 112):
        xk = torch.randn(1, n * n, 96, device="cuda", dtype=torch.half)
        xp = pencere_bol(xk.view(1, n, n, 96), 7).reshape(-1, 49, 96)
        with torch.inference_mode():
            tk = gecikme(lambda: km(xk), 10, 50)
            tp_ = gecikme(lambda: pm(xp), 10, 50)
            bk = tepe_bellek(lambda: km(xk))
            bp = tepe_bellek(lambda: pm(xp))
        dikkat_olc.append((n, tk, tp_, bk, bp))
        print(f"h=w={n:3d} (hw={n * n:6d}, görüntü {4 * n}px): küresel {tk:7.3f} ms {bk:6.3f} GB | "
              f"pencereli {tp_:6.3f} ms {bp:6.3f} GB | süre oranı {tk / tp_:6.1f}")
    del km, pm
    torch.cuda.empty_cache()

# ---------------------------------------------------------------------------
# 9. Omurga tablosu
# ---------------------------------------------------------------------------
print("\n=== 9. Omurga tablosu (ağırlıksız yapı; gecikme ve bellek ağırlıktan bağımsız) ===")
OMURGA = {"ResNet-50": ("resnet50", "a1_in1k"),
          "ConvNeXt-T": ("convnext_tiny", "fb_in1k"),
          "ViT-S/16": ("vit_small_patch16_224", "augreg_in21k_ft_in1k"),
          "Swin-T": ("swin_tiny_patch4_window7_224", "ms_in1k")}
omurga = {}
for ad, (tn, etiket) in OMURGA.items():
    mdl = timm.create_model(tn, pretrained=False).eval()
    cfg = timm.models.get_pretrained_cfg(f"{tn}.{etiket}")
    ozn = timm.create_model(tn, pretrained=False, features_only=True)
    omurga[ad] = {"p": param_say(mdl), "mac": mac_say(mdl, torch.randn(1, 3, 224, 224))}
    print(f"{ad:11s} parametre {omurga[ad]['p'] / 1e6:6.2f} M, GMAC {omurga[ad]['mac'] / 1e9:5.2f}, "
          f"öznitelik adımları {ozn.feature_info.reduction()}, kanallar {ozn.feature_info.channels()}, "
          f"ağırlık {cfg.hf_hub_id} lisans {cfg.license}")
ozn = timm.create_model("swin_tiny_patch4_window7_224", pretrained=False, features_only=True).eval()
with torch.no_grad():
    cik = ozn(torch.randn(1, 3, 224, 224))
print("Swin-T features_only çıkış şekilleri (NHWC):", [tuple(c.shape) for c in cik])
try:
    ozn(torch.randn(1, 3, 256, 256))
except Exception as e:  # sabit girdi boyu
    print("Swin-T 224 modeline 256x256 girdi:", type(e).__name__, "-", str(e).split("\n")[0])

if GPU:
    print("\nGPU ölçümü: batch 1 fp32 ortanca gecikme; batch 32 fp16 (autocast) çıkarım ve eğitim tepe belleği")
    for ad, (tn, _) in OMURGA.items():
        mdl = timm.create_model(tn, pretrained=False).cuda().eval()
        x1 = torch.randn(1, 3, 224, 224, device="cuda")
        x32 = torch.randn(32, 3, 224, 224, device="cuda")
        g1 = gecikme(lambda: mdl(x1), 20, 100)
        with torch.autocast("cuda", dtype=torch.float16):
            g32 = gecikme(lambda: mdl(x32), 10, 30)
            with torch.inference_mode():
                bc = tepe_bellek(lambda: mdl(x32))
        mdl.train()

        def adim():
            with torch.enable_grad(), torch.autocast("cuda", dtype=torch.float16):
                kayip = mdl(x32).float().logsumexp(-1).mean()
                kayip.backward()

        adim()
        mdl.zero_grad(set_to_none=True)
        be = tepe_bellek(adim)
        mdl.zero_grad(set_to_none=True)
        omurga[ad].update(g1=g1, g32=g32, bc=bc, be=be)
        print(f"{ad:11s} b1 fp32 {g1:6.2f} ms | b32 fp16 {g32:6.2f} ms ({32 / g32 * 1e3:6.0f} görüntü/s) | "
              f"çıkarım belleği {bc:5.2f} GB | eğitim belleği {be:5.2f} GB")
        del mdl
        torch.cuda.empty_cache()

    print("\nÇözünürlük taraması: batch 8, fp16 (autocast), ortanca gecikme ve çıkarım tepe belleği")
    cozunurluk = (224, 512, 1024)
    for ad, (tn, _) in OMURGA.items():
        satir = []
        omurga[ad]["coz"] = []
        for r in cozunurluk:
            ek = {"img_size": r} if ("vit" in tn or "swin" in tn) else {}
            mdl = timm.create_model(tn, pretrained=False, **ek).cuda().eval()
            xr_ = torch.randn(8, 3, r, r, device="cuda")
            with torch.autocast("cuda", dtype=torch.float16):
                gr = gecikme(lambda: mdl(xr_), 5, 30)
                with torch.inference_mode():
                    br = tepe_bellek(lambda: mdl(xr_))
            omurga[ad]["coz"].append((gr, br))
            satir.append(f"{r}: {gr:6.2f} ms {br:5.3f} GB")
            del mdl
            torch.cuda.empty_cache()
        print(f"{ad:11s} " + " | ".join(satir))
    print(f"tepe GPU belleği (süreç): {torch.cuda.max_memory_reserved() / 2 ** 30:.2f} GB ayrılmış")

# ---------------------------------------------------------------------------
# 10. Şekiller
# ---------------------------------------------------------------------------
os.makedirs(CIKTI, exist_ok=True)
img = cv2.cvtColor(cv2.imread(GORUNTU), cv2.COLOR_BGR2RGB)
hh_, ww_ = img.shape[:2]
k_ = min(hh_, ww_)
img = cv2.resize(img[(hh_ - k_) // 2:(hh_ + k_) // 2, (ww_ - k_) // 2:(ww_ + k_) // 2], (224, 224),
                 interpolation=cv2.INTER_AREA)
P, M, s = 4, 7, 3                      # yama 4 px, pencere 7 belirteç = 28 px, kaydırma 3 belirteç = 12 px
fig, eks = plt.subplots(1, 4, figsize=(16, 4.3))
eks[0].imshow(img)
for t in range(0, 225, M * P):
    eks[0].axhline(t - 0.5, color="w", lw=1.2)
    eks[0].axvline(t - 0.5, color="w", lw=1.2)
eks[0].set_title("a) Düzenli bölme: 8x8 pencere\n(1 pencere = 7x7 yama = 28x28 px)")
eks[1].imshow(img)
for t in range(s * P, 225, M * P):
    eks[1].axhline(t - 0.5, color="yellow", lw=1.2)
    eks[1].axvline(t - 0.5, color="yellow", lw=1.2)
eks[1].set_title("b) Kaydırılmış bölme: 9x9 pencere\n(kenarda küçük pencereler)")
kayik = np.roll(img, shift=(-s * P, -s * P), axis=(0, 1))
kim, kim_k, izin56 = kaydirma_maskesi(56, 56, M, s)
eks[2].imshow(kayik)
# Kaydırılmış dizide son s*P piksel, karşı kenardan sarılarak gelmiştir: tür = 2*(satır sarıldı) + (sütun sarıldı)
sarili_s = np.arange(224)[:, None] >= 224 - s * P
sarili_k = np.arange(224)[None, :] >= 224 - s * P
tur = 2 * sarili_s.astype(int) + sarili_k.astype(int)
renkli = np.ma.masked_where(tur == 0, tur)
eks[2].imshow(renkli, cmap="brg", vmin=1, vmax=3, alpha=0.45, interpolation="nearest")
for t in range(0, 225, M * P):
    eks[2].axhline(t - 0.5, color="w", lw=1.2)
    eks[2].axvline(t - 0.5, color="w", lw=1.2)
eks[2].set_title("c) roll(-12 px) + düzenli bölme: 8x8 pencere\n(renkli: karşı kenardan sarılan şeritler)")
eks[3].imshow(izin56[-1].numpy(), cmap="gray", interpolation="nearest")
eks[3].set_title("d) Sağ alt pencerenin maskesi (49x49)\nbeyaz: bakabilir, siyah: -inf")
eks[3].set_xlabel("anahtar j")
eks[3].set_ylabel("sorgu i")
for e in eks[:3]:
    e.set_xticks([])
    e.set_yticks([])
fig.tight_layout()
fig.savefig(os.path.join(CIKTI, "0009_pencere_kaydirma.png"), dpi=110)
plt.close(fig)

fig, eks = plt.subplots(1, 2, figsize=(12, 4.2))
kenar = np.arange(224, 2049, 32)
n_ = kenar // 4
eks[0].semilogy(kenar, [omega_msa(n, n, 96) / 1e9 for n in n_], label="MSA, denklem (1)", color="#c2571a")
eks[0].semilogy(kenar, [omega_wmsa(n, n, 96, 7) / 1e9 for n in n_], label="W-MSA, denklem (2)", color="#1f5fbf")
eks[0].set_xlabel("görüntü kenarı (px); aşama 1: h = w = kenar/4")
eks[0].set_ylabel("tek dikkat katmanı, GMAC (log)")
eks[0].set_title("Aşama 1 (C=96, M=7): kuramsal maliyet")
eks[0].grid(alpha=0.3)
eks[0].legend()
if dikkat_olc:
    a_ = np.array(dikkat_olc)
    hw_ = a_[:, 0] ** 2
    eks[1].loglog(hw_, a_[:, 1], "o-", color="#c2571a", label="küresel: gecikme (ms)")
    eks[1].loglog(hw_, a_[:, 2], "o-", color="#1f5fbf", label="pencereli: gecikme (ms)")
    eks[1].loglog(hw_, a_[:, 3] * 1e3, "s--", color="#c2571a", alpha=0.6, label="küresel: tepe bellek (MB)")
    eks[1].loglog(hw_, a_[:, 4] * 1e3, "s--", color="#1f5fbf", alpha=0.6, label="pencereli: tepe bellek (MB)")
    eks[1].set_xlabel("belirteç sayısı hw (log)")
    eks[1].set_title("RTX GPU, fp16, batch 1: ölçülen")
    eks[1].grid(alpha=0.3, which="both")
    eks[1].legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(CIKTI, "0009_maliyet.png"), dpi=110)
plt.close(fig)

if GPU:
    fig, eks = plt.subplots(1, 2, figsize=(12, 4.2))
    renk = {"ResNet-50": "#555555", "ConvNeXt-T": "#2e8b57", "ViT-S/16": "#c2571a", "Swin-T": "#1f5fbf"}
    for ad in OMURGA:
        g = [c[0] for c in omurga[ad]["coz"]]
        b = [c[1] * 1e3 for c in omurga[ad]["coz"]]
        eks[0].plot(cozunurluk, g, "o-", color=renk[ad], label=ad)
        eks[1].plot(cozunurluk, b, "o-", color=renk[ad], label=ad)
    eks[0].set_title("Gecikme, batch 8, fp16 (ms)")
    eks[1].set_title("Çıkarım tepe belleği, batch 8, fp16 (MB)")
    for e in eks:
        e.set_xlabel("girdi kenarı (px)")
        e.set_xticks(cozunurluk)
        e.set_yscale("log")
        e.grid(alpha=0.3, which="both")
        e.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(CIKTI, "0009_omurga.png"), dpi=110)
    plt.close(fig)
print("\nŞekiller yazıldı:", sorted(f for f in os.listdir(CIKTI) if f.startswith("0009_")))
