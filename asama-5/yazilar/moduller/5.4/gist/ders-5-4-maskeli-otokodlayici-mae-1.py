"""Ders 0012 — Maskeli otokodlayıcı: MAE.

Bölümler:
  1. Elle örnek: 8 yama, %75 maske; argsort hilesi (ids_shuffle, ids_restore, maske) ve geri sıralama
  2. rastgele_maskele sıfırdan (batch): tutulan sayı, ters permütasyon, düzgünlük (merkez önyargısı yok)
  3. Komşuluk olasılığı: maskeli yamanın 4 komşusunun da maskeli olma olasılığı (formül ve Monte Carlo)
  4. patchify ↔ F.unfold; yama başına normalleştirilmiş hedef; elle kayıp; görünür yamaya gradyan 0;
     çözücüde konum gömmesi yoksa bütün maske belirteçlerinin aynı çıktıyı vermesi
  5. Hesap tasarrufu: FLOP formülü ↔ FlopCounterMode; ViT-L/16 + 8x512 çözücüde [M]'li ve [M]'siz oran;
     ViT-B/16'da GPU'da ileri+geri süre
  6. CIFAR-10'da MAE ön eğitimi (%75, normalleştirilmiş piksel) ve yeniden yapılandırma görselleri
  7. Maske oranı deneyi: 4 oran, kısa ön eğitim, doğrusal yoklama
  8. Doğrusal yoklama, kısmi ince ayar (son blok) ve tam ince ayar: rastgele ilklendirme ile MAE
GPU bölümleri gpu_calistir.py ile çalışır. Tohum sabit. Veri: asama-5/veri/cifar-10-batches-py.
"""
import copy
import math
import sys
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from timm.models.vision_transformer import Block
from torch.utils.flop_counter import FlopCounterMode

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8")
KOK = Path(__file__).resolve().parent
CIKTI = KOK / "cikti"
CIKTI.mkdir(exist_ok=True)
VERI = KOK.parent / "veri"
torch.manual_seed(0)
np.random.seed(0)
DEV = "cuda"
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
np.set_printoptions(precision=4, suppress=True)


# ---------------------------------------------------------------- yardımcılar
def rastgele_maskele(x, oran, uretec=None):
    """x: (B, N, D). Her örnekte N(1-oran) belirteci düzgün, yerine koymadan seçer."""
    B, N, D = x.shape
    tut = int(N * (1 - oran))
    gurultu = torch.rand(B, N, device=x.device, generator=uretec)
    ids_shuffle = torch.argsort(gurultu, dim=1)          # küçük gürültü önde: tutulacaklar
    ids_restore = torch.argsort(ids_shuffle, dim=1)      # ters permütasyon
    ids_keep = ids_shuffle[:, :tut]
    x_gorunen = torch.gather(x, 1, ids_keep.unsqueeze(-1).expand(-1, -1, D))
    maske = torch.ones(B, N, device=x.device)            # 1: maskeli, 0: görünür
    maske[:, :tut] = 0                                   # karışık sırada ilk 'tut' görünür
    maske = torch.gather(maske, 1, ids_restore)          # özgün sıraya döndür
    return x_gorunen, maske, ids_restore, ids_keep


def geri_sirala(z_gorunen, maske_belirteci, ids_restore):
    """z_gorunen: (B, tut, D) karışık sırada. Maske belirteçlerini ekler, özgün sıraya dizer."""
    B, tut, D = z_gorunen.shape
    N = ids_restore.shape[1]
    z = torch.cat([z_gorunen, maske_belirteci.expand(B, N - tut, D)], dim=1)
    return torch.gather(z, 1, ids_restore.unsqueeze(-1).expand(-1, -1, D))


def patchify(img, p):
    """(B, C, H, W) → (B, N, p*p*C); yama içi sıra (satır, sütun, kanal)."""
    B, C, H, W = img.shape
    h, w = H // p, W // p
    x = img.reshape(B, C, h, p, w, p)
    x = torch.einsum("bchpwq->bhwpqc", x)
    return x.reshape(B, h * w, p * p * C)


def unpatchify(x, p, C=3):
    B, N, _ = x.shape
    h = w = int(round(math.sqrt(N)))
    x = x.reshape(B, h, w, p, p, C)
    x = torch.einsum("bhwpqc->bchpwq", x)
    return x.reshape(B, C, h * p, w * p)


def yama_normu(hedef, eps=1e-6):
    ort = hedef.mean(dim=-1, keepdim=True)
    var = hedef.var(dim=-1, keepdim=True)                # yansız (n-1), PyTorch varsayılanı
    return (hedef - ort) / (var + eps) ** 0.5, ort, var


def maskeli_kayip(tahmin, hedef, maske):
    k = ((tahmin - hedef) ** 2).mean(dim=-1)             # (B, N): yama başına MSE
    return (k * maske).sum() / maske.sum()               # yalnız maskeli yamaların ortalaması


def sincos_2b(D, izgara, cls=True):
    """Sabit 2B sinüs-kosinüs konum gömmesi: D/2 kanal satır, D/2 kanal sütun koordinatı."""
    def bir_b(d, konum):
        omega = 1.0 / 10000 ** (torch.arange(d // 2, dtype=torch.float64) / (d / 2))
        aci = konum[:, None] * omega[None, :]
        return torch.cat([torch.sin(aci), torch.cos(aci)], dim=1)
    i, j = torch.meshgrid(torch.arange(izgara, dtype=torch.float64),
                          torch.arange(izgara, dtype=torch.float64), indexing="ij")
    e = torch.cat([bir_b(D // 2, i.flatten()), bir_b(D // 2, j.flatten())], dim=1)
    if cls:
        e = torch.cat([torch.zeros(1, D, dtype=torch.float64), e], dim=0)
    return e.float().unsqueeze(0)


class MAE(nn.Module):
    def __init__(self, img=32, p=4, D=192, M=6, h=3, Dd=128, Md=4, hd=4,
                 norm_hedef=True, kodlayicida_maske=False, cozucu_konum=True):
        super().__init__()
        self.p, self.N = p, (img // p) ** 2
        self.norm_hedef, self.kodlayicida_maske, self.cozucu_konum = norm_hedef, kodlayicida_maske, cozucu_konum
        izgara = img // p
        self.patch_embed = nn.Conv2d(3, D, p, stride=p)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, D))
        self.register_buffer("pos_embed", sincos_2b(D, izgara))
        self.blocks = nn.ModuleList([Block(D, h, mlp_ratio=4, qkv_bias=True) for _ in range(M)])
        self.norm = nn.LayerNorm(D)
        if kodlayicida_maske:                               # Tablo 1c karşılaştırması için
            self.enc_mask_token = nn.Parameter(torch.zeros(1, 1, D))
        self.decoder_embed = nn.Linear(D, Dd)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, Dd))
        self.register_buffer("decoder_pos_embed", sincos_2b(Dd, izgara))
        self.decoder_blocks = nn.ModuleList([Block(Dd, hd, mlp_ratio=4, qkv_bias=True) for _ in range(Md)])
        self.decoder_norm = nn.LayerNorm(Dd)
        self.decoder_pred = nn.Linear(Dd, p * p * 3)
        self._ilklendir()

    def _ilklendir(self):
        w = self.patch_embed.weight.data
        nn.init.xavier_uniform_(w.view(w.shape[0], -1))      # evrişimi doğrusal katman gibi ilklendir
        nn.init.normal_(self.cls_token, std=0.02)
        nn.init.normal_(self.mask_token, std=0.02)
        if self.kodlayicida_maske:
            nn.init.normal_(self.enc_mask_token, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def kodla(self, img, oran):
        x = self.patch_embed(img).flatten(2).transpose(1, 2)        # (B, N, D)
        x = x + self.pos_embed[:, 1:]                               # konum, maskelemeden ÖNCE
        B, N, D = x.shape
        if oran == 0:
            maske = torch.zeros(B, N, device=x.device)
            ids_restore = torch.arange(N, device=x.device).expand(B, N)
        elif self.kodlayicida_maske:                                # [M] kodlayıcıda: N belirteç
            _, maske, ids_restore, _ = rastgele_maskele(x, oran)
            mt = self.enc_mask_token + self.pos_embed[:, 1:]
            x = x * (1 - maske.unsqueeze(-1)) + mt * maske.unsqueeze(-1)
        else:
            x, maske, ids_restore, _ = rastgele_maskele(x, oran)
        cls = (self.cls_token + self.pos_embed[:, :1]).expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1)
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x), maske, ids_restore

    def coz(self, z, ids_restore):
        z = self.decoder_embed(z)
        if self.kodlayicida_maske and z.shape[1] == self.N + 1:      # sıra zaten özgün
            y = z[:, 1:]
        else:
            y = geri_sirala(z[:, 1:], self.mask_token, ids_restore)
        y = torch.cat([z[:, :1], y], dim=1)
        if self.cozucu_konum:
            y = y + self.decoder_pos_embed
        for blk in self.decoder_blocks:
            y = blk(y)
        y = self.decoder_norm(y)
        return self.decoder_pred(y[:, 1:])                          # CLS atılır: (B, N, p*p*3)

    def forward(self, img, oran=0.75):
        z, maske, ids_restore = self.kodla(img, oran)
        tahmin = self.coz(z, ids_restore)
        hedef = patchify(img, self.p)
        if self.norm_hedef:
            hedef, _, _ = yama_normu(hedef)
        return maskeli_kayip(tahmin, hedef, maske), tahmin, maske


def mae_flop_formulu(N, oran, p, D, M, Dd, Md, kodlayicida_maske=False):
    """Matris çarpımı FLOP'u (ileri geçiş, batch 1). Blok: 24 n D^2 + 4 n^2 D (Ders 0008)."""
    tut = N if (kodlayicida_maske or oran == 0) else int(N * (1 - oran))
    n_e, n_d = tut + 1, N + 1
    yama = 2 * N * (p * p * 3) * D
    kod = M * (24 * n_e * D ** 2 + 4 * n_e ** 2 * D)
    gec = 2 * n_e * D * Dd
    coz = Md * (24 * n_d * Dd ** 2 + 4 * n_d ** 2 * Dd)
    bas = 2 * N * Dd * (p * p * 3)
    return yama + kod + gec + coz + bas, kod, coz


def flop_say(model, x, oran):
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        model(x, oran)
    return fc.get_total_flops()


# ------------------------------------------------------------ 1. elle örnek
print("=== 1. Elle örnek: 8 yama, oran 0.75, argsort hilesi ===")
gurultu = torch.tensor([[0.42, 0.91, 0.07, 0.66, 0.23, 0.85, 0.54, 0.12]])
ids_shuffle = torch.argsort(gurultu, dim=1)
ids_restore = torch.argsort(ids_shuffle, dim=1)
tut = int(8 * (1 - 0.75))
print("gürültü      ", [round(v, 2) for v in gurultu[0].tolist()])
print("ids_shuffle  ", ids_shuffle[0].tolist())
print("ids_restore  ", ids_restore[0].tolist())
print("tut =", tut, " ids_keep", ids_shuffle[0, :tut].tolist())
m = torch.ones(1, 8); m[:, :tut] = 0
print("maske (karışık sıra)", m[0].int().tolist())
m = torch.gather(m, 1, ids_restore)
print("maske (özgün sıra)  ", m[0].int().tolist())
x = (torch.arange(8.) * 10).view(1, 8, 1)
gor = torch.gather(x, 1, ids_shuffle[:, :tut].unsqueeze(-1))
print("x", x.flatten().tolist(), "→ görünür", gor.flatten().tolist())
z = gor + 1                                                          # "kodlayıcı": +1
y = geri_sirala(z, torch.tensor(-1.).view(1, 1, 1), ids_restore)
print("kodlayıcı(+1) sonrası geri sıralı:", y.flatten().tolist())
print("ids_shuffle[ids_restore] =", ids_shuffle[0, ids_restore[0]].tolist())

# ------------------------------------------------------------ 2. toplu maskeleme denetimleri
print("\n=== 2. rastgele_maskele (B=4096, N=64, D=8, oran 0.75) ===")
g = torch.Generator().manual_seed(1)
x = torch.randn(4096, 64, 8, generator=g)
xg, maske, ids_restore, ids_keep = rastgele_maskele(x, 0.75, g)
print("x_gorunen şekli", tuple(xg.shape), " örnek başına maskeli sayısı min/max",
      int(maske.sum(1).min()), int(maske.sum(1).max()))
ar = torch.arange(64).expand(4096, 64)
ids_shuffle = torch.argsort(ids_restore, dim=1)
print("ters permütasyon: ids_shuffle[ids_restore] == arange:",
      bool((torch.gather(ids_shuffle, 1, ids_restore) == ar).all()))
dolu = geri_sirala(xg, torch.zeros(1, 1, 8), ids_restore)
gorunen = (maske == 0).unsqueeze(-1)
print("geri sıralı dizide görünür belirteç = özgün belirteç (fark):",
      float((dolu - x).abs().masked_select(gorunen).max()))
print("maskeli konumlar maske belirteci (0) mı:", bool((dolu.masked_select(~gorunen) == 0).all()))
frek = maske.mean(0).view(8, 8)
merkez = frek[2:6, 2:6].mean().item(); kenar = (frek.sum() - frek[2:6, 2:6].sum()).item() / 48
print(f"yama başına maskelenme sıklığı: ort {frek.mean():.4f}, min {frek.min():.4f}, max {frek.max():.4f}")
print(f"merkez 4x4 ortalaması {merkez:.4f}, kenar halkası ortalaması {kenar:.4f}")
std_bek = math.sqrt(0.75 * 0.25 / 4096)
print(f"binom standart sapması sqrt(0.75*0.25/4096) = {std_bek:.4f}; "
      f"en büyük sapma / std = {(frek - 0.75).abs().max().item() / std_bek:.2f}")

# ------------------------------------------------------------ 3. komşuluk olasılığı
print("\n=== 3. Maskeli iç yamanın 4 komşusunun da maskeli olma olasılığı (8x8 ızgara) ===")
def hepsi_maskeli_formul(N, tut, k):
    return math.comb(N - 1 - k, tut) / math.comb(N - 1, tut)
g = torch.Generator().manual_seed(2)
for oran in [0.15, 0.5, 0.75, 0.9]:
    tut = int(64 * (1 - oran))
    _, mk, _, _ = rastgele_maskele(torch.zeros(20000, 64, 1), oran, g)
    mk = mk.view(-1, 8, 8)
    ic = mk[:, 1:7, 1:7]
    komsu = mk[:, 0:6, 1:7] * mk[:, 2:8, 1:7] * mk[:, 1:7, 0:6] * mk[:, 1:7, 2:8]
    mc = (komsu * ic).sum() / ic.sum()
    print(f"oran {oran:.2f} (tut {tut:2d}): formül {hepsi_maskeli_formul(64, tut, 4):.4f}  "
          f"Monte Carlo {mc.item():.4f}  yaklaşık r^4 = {oran ** 4:.4f}")

# ------------------------------------------------------------ 4. hedef ve kayıp
print("\n=== 4. patchify, yama normu, maskeli kayıp ===")
img = torch.randn(2, 3, 32, 32, generator=torch.Generator().manual_seed(3))
pt = patchify(img, 4)
uf = F.unfold(img, 4, stride=4).transpose(1, 2)                      # (B, N, C*p*p) kanal önde
uf = uf.reshape(2, 64, 3, 16).transpose(2, 3).reshape(2, 64, 48)     # (satır, sütun, kanal) sırası
print("patchify şekli", tuple(pt.shape), " F.unfold ile fark", float((pt - uf).abs().max()),
      " unpatchify gidiş-dönüş farkı", float((unpatchify(pt, 4) - img).abs().max()))
e = torch.tensor([[[2., 4., 4., 6.], [0.1, 0.2, 0.2, 0.3], [5., 5., 5., 5.]]])
t, ort, var = yama_normu(e)
print("elle yamalar\n", e[0].numpy())
print("ortalama", [round(v, 4) for v in ort.flatten().tolist()], " yansız varyans", [round(v, 6) for v in var.flatten().tolist()])
print("normalleştirilmiş hedef\n", t[0].numpy())
tah = torch.tensor([[[-1., 0., 0.5, 1.], [0., 0., 0., 0.], [0.2, -0.2, 0., 0.]]], requires_grad=True)
mk = torch.tensor([[1., 0., 1.]])
yb = ((tah - t) ** 2).mean(-1)
print("yama başına MSE", [round(v, 6) for v in yb.flatten().tolist()])
L = maskeli_kayip(tah, t, mk)
L.backward()
print(f"maskeli kayıp = (yama1 + yama3) / 2 = {L.item():.6f}")
print("görünür yamaya (2.) gelen gradyan normu:", float(tah.grad[0, 1].norm()))

torch.manual_seed(0)
m_konumsuz = MAE(cozucu_konum=False).eval()
with torch.no_grad():
    _, tahmin, mk = m_konumsuz(torch.randn(2, 3, 32, 32), 0.75)
tm = tahmin[0][mk[0] == 1]
print("çözücüde konum gömmesi YOKKEN maskeli 48 tahmin arasındaki en büyük fark:",
      float((tm - tm[0]).abs().max()))
torch.manual_seed(0)
m_konumlu = MAE().eval()
with torch.no_grad():
    _, tahmin, mk = m_konumlu(torch.randn(2, 3, 32, 32), 0.75)
tm = tahmin[0][mk[0] == 1]
print("çözücüde konum gömmesi VARKEN aynı fark:", round(float((tm - tm[0]).abs().max()), 4))

# ------------------------------------------------------------ 5. hesap tasarrufu
print("\n=== 5. Hesap: FLOP formülü ve ölçüm ===")
torch.manual_seed(0)
kucuk = MAE().to(DEV).eval()
xk = torch.randn(1, 3, 32, 32, device=DEV)
for oran in [0.0, 0.75]:
    f_form, _, _ = mae_flop_formulu(64, oran, 4, 192, 6, 128, 4)
    f_olc = flop_say(kucuk, xk, oran)
    print(f"küçük MAE, oran {oran:.2f}: formül {f_form:,}  FlopCounterMode {f_olc:,}  fark {f_olc - f_form}")
kucuk_m = MAE(kodlayicida_maske=True).to(DEV).eval()
f_form, _, _ = mae_flop_formulu(64, 0.75, 4, 192, 6, 128, 4, kodlayicida_maske=True)
print(f"küçük MAE, [M] kodlayıcıda: formül {f_form:,}  FlopCounterMode {flop_say(kucuk_m, xk, 0.75):,}")
del kucuk, kucuk_m

print("\nViT-L/16 kodlayıcı (D=1024, M=24) + çözücü (512, 8 blok), 224 piksel, N=196:")
toplam = {}
for ad, km in [("[M] kodlayıcıda", True), ("[M] yalnız çözücüde", False)]:
    f, kod, coz = mae_flop_formulu(196, 0.75, 16, 1024, 24, 512, 8, kodlayicida_maske=km)
    toplam[ad] = f
    print(f"  {ad:20s}: kodlayıcı {kod / 1e9:7.2f} GFLOP, çözücü {coz / 1e9:6.2f} GFLOP, toplam {f / 1e9:7.2f} GFLOP")
print(f"  oran = {toplam['[M] kodlayıcıda'] / toplam['[M] yalnız çözücüde']:.3f}  (makale Tablo 1c: 3.3x)")
_, kod, coz = mae_flop_formulu(196, 0.0, 16, 1024, 24, 512, 8)
print(f"  belirteç başına çözücü / kodlayıcı FLOP: {coz / kod:.4f}  (makale §4.1: %9)")
for oran in [0.5, 0.75, 0.9]:
    a, _, _ = mae_flop_formulu(196, oran, 16, 1024, 24, 512, 8, kodlayicida_maske=True)
    b, _, _ = mae_flop_formulu(196, oran, 16, 1024, 24, 512, 8)
    print(f"  maske oranı {oran:.2f}: kodlayıcı belirteci {int(196 * (1 - oran)) + 1:3d}, tasarruf {a / b:.2f}x")

torch.manual_seed(0)
f_olc = {}
for ad, km in [("[M] kodlayıcıda", True), ("[M] yalnız çözücüde", False)]:
    vl = MAE(img=224, p=16, D=1024, M=24, h=16, Dd=512, Md=8, hd=16, kodlayicida_maske=km).to(DEV).eval()
    f_olc[ad] = flop_say(vl, torch.randn(1, 3, 224, 224, device=DEV), 0.75)
    del vl
    torch.cuda.empty_cache()
print("  FlopCounterMode (ViT-L, batch 1):",
      ", ".join(f"{k} {v / 1e9:.2f} GFLOP" for k, v in f_olc.items()),
      f"→ oran {f_olc['[M] kodlayıcıda'] / f_olc['[M] yalnız çözücüde']:.3f}")

print("\nGPU süresi, ViT-B/16 (D=768, M=12) + çözücü (512, 8 blok), batch 32, bf16, ileri+geri:")
sure = {}
for ad, km in [("[M] kodlayıcıda", True), ("[M] yalnız çözücüde", False)]:
    torch.manual_seed(0)
    vb = MAE(img=224, p=16, D=768, M=12, h=12, Dd=512, Md=8, hd=16, kodlayicida_maske=km).to(DEV)
    xb = torch.randn(32, 3, 224, 224, device=DEV)
    torch.cuda.reset_peak_memory_stats()
    for i in range(13):
        if i == 3:
            torch.cuda.synchronize(); t0 = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            kayip, _, _ = vb(xb, 0.75)
        kayip.backward()
        vb.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    sure[ad] = (time.perf_counter() - t0) / 10 * 1000
    print(f"  {ad:20s}: {sure[ad]:6.1f} ms/adım, tepe bellek {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")
    del vb, xb
    torch.cuda.empty_cache()
print(f"  hızlanma {sure['[M] kodlayıcıda'] / sure['[M] yalnız çözücüde']:.2f}x")

# ------------------------------------------------------------ 6. CIFAR-10 ön eğitim
print("\n=== 6. CIFAR-10'da MAE ön eğitimi ===")
tr = torchvision.datasets.CIFAR10(VERI, train=True, download=False)
te = torchvision.datasets.CIFAR10(VERI, train=False, download=False)
ORT = torch.tensor([0.4914, 0.4822, 0.4465], device=DEV).view(1, 3, 1, 1)
STD = torch.tensor([0.2470, 0.2435, 0.2616], device=DEV).view(1, 3, 1, 1)
def tensore(ds):
    x = torch.from_numpy(ds.data).to(DEV).permute(0, 3, 1, 2).float() / 255
    return (x - ORT) / STD, torch.tensor(ds.targets, device=DEV)
Xtr, Ytr = tensore(tr)
Xte, Yte = tensore(te)
g = torch.Generator().manual_seed(0)
on_idx = torch.randperm(50000, generator=g)[:20000].to(DEV)          # ön eğitim alt kümesi (etiketsiz)
et_idx = torch.randperm(50000, generator=g)[:10000].to(DEV)          # etiketli alt küme (yoklama, ince ayar)
print(f"ön eğitim: {len(on_idx)} görüntü (etiket kullanılmaz); yoklama/ince ayar: {len(et_idx)} etiketli; "
      f"test: {len(Xte)}")


def artir(x, olcek=(0.35, 1.0)):
    """GPU'da örnek başına rastgele boyutlu kırpma + yatay çevirme (affine_grid ile)."""
    B = x.shape[0]
    s = torch.empty(B, device=x.device).uniform_(*olcek).sqrt()     # kenar oranı = sqrt(alan oranı)
    tx = (torch.rand(B, device=x.device) * 2 - 1) * (1 - s)
    ty = (torch.rand(B, device=x.device) * 2 - 1) * (1 - s)
    cev = torch.where(torch.rand(B, device=x.device) < 0.5, -1.0, 1.0)
    teta = torch.zeros(B, 2, 3, device=x.device)
    teta[:, 0, 0] = s * cev; teta[:, 0, 2] = tx
    teta[:, 1, 1] = s; teta[:, 1, 2] = ty
    izgara = F.affine_grid(teta, x.shape, align_corners=False)
    return F.grid_sample(x, izgara, mode="bilinear", padding_mode="reflection", align_corners=False)


def cizelge(adim, toplam, isinma):
    if adim < isinma:
        return (adim + 1) / isinma
    return 0.5 * (1 + math.cos(math.pi * (adim - isinma) / (toplam - isinma)))


def on_egit(oran, epok, B=256, lr=1.5e-3, kayit=None, tohum=0):
    torch.manual_seed(tohum)
    model = MAE().to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.05)
    adim_ep = len(on_idx) // B
    toplam = epok * adim_ep
    adim = 0
    for ep in range(epok):
        sira = on_idx[torch.randperm(len(on_idx), device=DEV)]
        top = 0.0
        for i in range(adim_ep):
            for gr in opt.param_groups:
                gr["lr"] = lr * cizelge(adim, toplam, 2 * adim_ep)
            xb = artir(Xtr[sira[i * B:(i + 1) * B]])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                kayip, _, _ = model(xb, oran)
            opt.zero_grad(set_to_none=True)
            kayip.backward()
            opt.step()
            adim += 1
            top += kayip.item()
        if kayit is not None:
            kayit.append(top / adim_ep)
    return model


@torch.no_grad()
def test_kaybi(model, oran, n=2000):
    torch.manual_seed(123)
    top = 0.0
    for i in range(0, n, 500):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            k, _, _ = model(Xte[i:i + 500], oran)
        top += k.item() * 500
    return top / n


EPOK_ANA = 80
torch.cuda.reset_peak_memory_stats()
t0 = time.perf_counter()
egri = []
mae = on_egit(0.75, EPOK_ANA, kayit=egri)
torch.cuda.synchronize()
print(f"ViT (D=192, 6 blok, 3 baş) + çözücü (128, 4 blok), 4x4 yama, N=64, oran 0.75, {EPOK_ANA} epoch, "
      f"süre {time.perf_counter() - t0:.0f} s, tepe bellek {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")
print("eğitim kaybı (normalleştirilmiş piksel, maskeli yamalar): epoch 1 {:.4f}, 10 {:.4f}, 40 {:.4f}, {} {:.4f}"
      .format(egri[0], egri[9], egri[39], EPOK_ANA, egri[-1]))
mae.eval()
for oran in [0.75, 0.85, 0.95]:
    print(f"test kaybı, oran {oran:.2f}: {test_kaybi(mae, oran):.4f}")
torch.manual_seed(0)
rast = MAE().to(DEV).eval()
print(f"eğitilmemiş model test kaybı, oran 0.75: {test_kaybi(rast, 0.75):.4f} (hedefin varyansı ≈ 1)")

# ortalama yama tahmini (taban çizgisi): her maskeli yamayı 0 (yamanın kendi ortalaması) tahmin et
print("taban çizgisi 'her pikseli yamanın ortalaması say' (normalleştirilmiş hedefte tahmin 0): kayıp ≈ "
      f"{float(yama_normu(patchify(Xte[:2000], 4))[0].pow(2).mean()):.4f}")


@torch.no_grad()
def gorsel(model, x, oran, tohum):
    torch.manual_seed(tohum)
    _, tahmin, maske = model(x, oran)
    hedef = patchify(x, 4)
    _, ort, var = yama_normu(hedef)
    tahmin_px = tahmin.float() * (var + 1e-6) ** 0.5 + ort         # görüntüleme için normu geri al
    m = maske.unsqueeze(-1)
    maskeli_girdi = unpatchify(hedef * (1 - m), 4)                 # maskeli yama 0: veri ortalaması rengi
    birlesik = unpatchify(hedef * (1 - m) + tahmin_px * m, 4)
    duz = unpatchify(tahmin_px, 4)
    return maskeli_girdi, duz, birlesik, maske


def goster(t):
    return (t * STD + ORT).clamp(0, 1).permute(0, 2, 3, 1).cpu().numpy()


sec = Xte[torch.arange(8, device=DEV) * 125]
fig, ax = plt.subplots(8, 6, figsize=(9, 12.5))
basliklar = ["özgün", "maskeli %75", "çıktı (ham)", "görünür + tahmin", "maskeli %95", "görünür + tahmin"]
mg75, duz75, bir75, _ = gorsel(mae, sec, 0.75, 7)
mg95, _, bir95, _ = gorsel(mae, sec, 0.95, 7)
for j, t in enumerate([sec, mg75, duz75, bir75, mg95, bir95]):
    im = goster(t)
    for i in range(8):
        a = ax[i, j]
        a.imshow(im[i], interpolation="nearest"); a.set_xticks([]); a.set_yticks([])
        if i == 0:
            a.set_title(basliklar[j], fontsize=9)
fig.suptitle("CIFAR-10 test: küçük MAE, %75 maskeyle eğitildi (normalleştirilmiş piksel hedefi)", fontsize=10)
fig.tight_layout()
fig.savefig(CIKTI / "0012_yeniden_yapilandirma.png", dpi=110)
plt.close(fig)

# ------------------------------------------------------------ 7. maske oranı deneyi
print("\n=== 7. Maske oranı deneyi: 25 epoch ön eğitim + doğrusal yoklama ===")


@torch.no_grad()
def oznitelik(model, X):
    model.eval()
    out = []
    for i in range(0, len(X), 1000):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z, _, _ = model.kodla(X[i:i + 1000], 0.0)
        out.append(z[:, 1:].float().mean(1))                         # yama belirteçlerinin ortalaması
    return torch.cat(out)


def dogrusal_yoklama(model, epok=100):
    torch.manual_seed(0)
    ftr, fte = oznitelik(model, Xtr[et_idx]), oznitelik(model, Xte)
    ytr = Ytr[et_idx]
    bas = nn.Sequential(nn.BatchNorm1d(ftr.shape[1], affine=False), nn.Linear(ftr.shape[1], 10)).to(DEV)
    opt = torch.optim.SGD(bas.parameters(), lr=0.1, momentum=0.9, weight_decay=0.0)
    B, adim_ep = 256, len(ftr) // 256
    toplam, adim = epok * adim_ep, 0
    for ep in range(epok):
        sira = torch.randperm(len(ftr), device=DEV)
        bas.train()
        for i in range(adim_ep):
            for gr in opt.param_groups:
                gr["lr"] = 0.1 * cizelge(adim, toplam, adim_ep)
            j = sira[i * B:(i + 1) * B]
            k = F.cross_entropy(bas(ftr[j]), ytr[j])
            opt.zero_grad(); k.backward(); opt.step(); adim += 1
    bas.eval()
    with torch.no_grad():
        return (bas(fte).argmax(1) == Yte).float().mean().item()


EPOK_TARAMA = 25
oran_sonuc = {}
t0 = time.perf_counter()
for oran in [0.25, 0.5, 0.75, 0.9]:
    mdl = on_egit(oran, EPOK_TARAMA)
    oran_sonuc[oran] = dogrusal_yoklama(mdl)
    print(f"oran {oran:.2f}: kodlayıcı belirteci {int(64 * (1 - oran)) + 1:2d}, doğrusal yoklama {oran_sonuc[oran]:.4f}")
    del mdl
print(f"(tarama süresi {time.perf_counter() - t0:.0f} s)")
torch.manual_seed(0)
lin_rast = dogrusal_yoklama(MAE().to(DEV))
print(f"eğitilmemiş (rastgele) kodlayıcı, doğrusal yoklama {lin_rast:.4f}")

# ------------------------------------------------------------ 8. yoklama ve ince ayar
print(f"\n=== 8. Doğrusal yoklama ve ince ayar (10 000 etiketli, 15 epoch; ana MAE: {EPOK_ANA} epoch) ===")


class Siniflandirici(nn.Module):
    def __init__(self, mae):
        super().__init__()
        self.mae = mae
        self.bas = nn.Linear(192, 10)
        nn.init.trunc_normal_(self.bas.weight, std=0.02); nn.init.zeros_(self.bas.bias)

    def forward(self, x):
        z, _, _ = self.mae.kodla(x, 0.0)
        return self.bas(z[:, 1:].mean(1))


def ince_ayar(mae, kip, epok=15, B=128, lr=1e-3):
    torch.manual_seed(0)
    model = Siniflandirici(mae).to(DEV)
    for prm in model.mae.parameters():
        prm.requires_grad = False
    if kip == "tam":
        for prm in model.mae.parameters():
            prm.requires_grad = True
    elif kip == "son_blok":
        for prm in list(model.mae.blocks[-1].parameters()) + list(model.mae.norm.parameters()):
            prm.requires_grad = True
    egitilen = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(egitilen, lr=lr, weight_decay=0.05)
    adim_ep = len(et_idx) // B
    toplam, adim = epok * adim_ep, 0
    for ep in range(epok):
        model.train()
        sira = et_idx[torch.randperm(len(et_idx), device=DEV)]
        for i in range(adim_ep):
            for gr in opt.param_groups:
                gr["lr"] = lr * cizelge(adim, toplam, adim_ep)
            j = sira[i * B:(i + 1) * B]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                k = F.cross_entropy(model(artir(Xtr[j], (0.5, 1.0))), Ytr[j], label_smoothing=0.1)
            opt.zero_grad(set_to_none=True); k.backward(); opt.step(); adim += 1
    model.eval()
    dogru = 0
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(Xte), 1000):
            dogru += (model(Xte[i:i + 1000]).argmax(1) == Yte[i:i + 1000]).sum().item()
    return dogru / len(Xte), sum(p.numel() for p in egitilen)


lin_mae = dogrusal_yoklama(mae)
sonuc = {"doğrusal": {"rastgele": lin_rast, "MAE": lin_mae}}
for kip in ["son_blok", "tam"]:
    sonuc[kip] = {}
    for ad in ["rastgele", "MAE"]:
        torch.manual_seed(0)
        kaynak = MAE().to(DEV) if ad == "rastgele" else copy.deepcopy(mae)
        acc, n = ince_ayar(kaynak, kip)
        sonuc[kip][ad] = acc
        print(f"{kip:9s} {ad:9s}: test doğruluğu {acc:.4f}  (eğitilen parametre {n:,})")
print(f"doğrusal  rastgele : test doğruluğu {lin_rast:.4f}")
print(f"doğrusal  MAE      : test doğruluğu {lin_mae:.4f}")
print(f"MAE'nin son blok ayarıyla kazancı (doğrusala göre): {sonuc['son_blok']['MAE'] - lin_mae:+.4f}")

# ------------------------------------------------------------ şekil: kayıp, oran, yoklama
fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
ax[0].plot(range(1, EPOK_ANA + 1), egri, color="#2563eb")
ax[0].set_xlabel("epoch"); ax[0].set_ylabel("maskeli yamalarda MSE"); ax[0].set_title("Ön eğitim kaybı (%75)")
ax[0].grid(alpha=.3)
o = list(oran_sonuc)
ax[1].plot([100 * v for v in o], [100 * oran_sonuc[v] for v in o], "o-", color="#2563eb", label="MAE")
ax[1].axhline(100 * lin_rast, ls="--", color="#888", label="rastgele kodlayıcı")
ax[1].set_xlabel("maske oranı (%)"); ax[1].set_ylabel("doğrusal yoklama (%)")
ax[1].set_title(f"Maske oranı ({EPOK_TARAMA} epoch)"); ax[1].legend(fontsize=8); ax[1].grid(alpha=.3)
kipler = ["doğrusal", "son_blok", "tam"]
xs = np.arange(3)
ax[2].bar(xs - 0.18, [100 * sonuc[k]["rastgele"] for k in kipler], 0.36, color="#bbb", label="rastgele ilk.")
ax[2].bar(xs + 0.18, [100 * sonuc[k]["MAE"] for k in kipler], 0.36, color="#2563eb", label="MAE")
for i, k in enumerate(kipler):
    for dx, ad in [(-0.18, "rastgele"), (0.18, "MAE")]:
        ax[2].text(i + dx, 100 * sonuc[k][ad] + 0.5, f"{100 * sonuc[k][ad]:.1f}", ha="center", fontsize=8)
ax[2].set_xticks(xs, ["doğrusal\nyoklama", "son blok\n+ baş", "tam ince\nayar"])
ax[2].set_ylabel("test doğruluğu (%)"); ax[2].set_title("10 000 etiketle"); ax[2].legend(fontsize=8)
ax[2].set_ylim(0, 100)
fig.tight_layout()
fig.savefig(CIKTI / "0012_oran_yoklama.png", dpi=120)
plt.close(fig)
print("\nPNG: cikti/0012_yeniden_yapilandirma.png, 0012_oran_yoklama.png")
