"""Ders 0035 - Video anlama: VideoMAE ve V-JEPA 2.

Bölümler:
  1. Tüpcük gömme sıfırdan: elle örnek, Conv3d ve HF VideoMAE ağırlıklarıyla karşılaştırma, parametre sayısı
  2. 3B evrişim ve (2+1)B ayrıştırma parametre eşitlemesi; ortak ve ayrıştırılmış uzay-zaman dikkat maliyeti
  3. Kare örnekleme: klip, adım, kapsanan süre
  4. Tüp maskeleme sıfırdan: görünür jeton sayısı, zamansal komşu sızıntısı (formül, Monte Carlo)
  5. Gerçek MOT17 kliplerinde zamansal artıklık ve kopya tabanı: rastgele ve tüp maskede MSE
  6. Ön eğitimli VideoMAE (HF): kendi kayıp hesabımız = HF kaybı; maske türü ve oranına göre kayıp; görsel
  7. Öznitelik çıkarımı (kare torbası ResNet-18, VideoMAE öz-denetimli, VideoMAE K400 ince ayarlı, V-JEPA 2 ViT-L)
     ve doğrusal ile dikkatli yoklama: görünüm, zaman yönü, hız görevleri
  8. V-JEPA 2: bağlam-yalnız kodlayıcı + öngörücü sıfırdan sarma (HF ile karşılaştırma), gizil L1 kaybı, 3B-RoPE
  9. Oyuncak denemeler: L1 ve L2 eniyilemesi, çöküş ve stop-gradient, CEM ile planlama
 10. Gerçek zamanlı: klip uzunluğu, FLOP, gecikme

Çalıştırma (GPU): python araclar/gpu_calistir.py <python> asama-5/kod/0035_video_anlama.py > asama-5/kod/cikti/0035_cikti.txt
"""
import ast
import math
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8")
KOD = Path(__file__).resolve().parent
CIKTI = KOD / "cikti"
CIKTI.mkdir(exist_ok=True)
VERI = KOD.parent / "veri"
ONBELLEK = VERI / "0035_onbellek"
ONBELLEK.mkdir(exist_ok=True)
DEV = "cuda"
t_bas = time.time()
torch.manual_seed(0)
np.random.seed(0)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
np.set_printoptions(precision=4, suppress=True)


def baslik(s):
    print(f"\n=== {s} ===", flush=True)


def onceki_fonksiyonlar(dosya, adlar):
    """Önceki dersin dosyasından yalnız adı verilen fonksiyonları alır (dosyanın deneylerini çalıştırmaz)."""
    agac = ast.parse((KOD / dosya).read_text(encoding="utf-8"))
    ns = {"torch": torch, "math": math, "nn": nn, "F": F}
    for d in agac.body:
        if isinstance(d, ast.FunctionDef) and d.name in adlar:
            exec(compile(ast.Module([d], []), dosya, "exec"), ns)
    return [ns[a] for a in adlar]


rastgele_maskele, geri_sirala = onceki_fonksiyonlar("0012_mae_maskeleme.py", ["rastgele_maskele", "geri_sirala"])


# ---------------------------------------------------------------- yardımcılar
def tupcuk_ayir(v, t, p, kanal_once=True):
    """(B, C, T, H, W) -> (B, N, K). N = (T/t)(H/p)(W/p), jeton sırası (zaman, satır, sütun).
    kanal_once=True: yama içi sıra (C, t, p, p) = Conv3d ağırlık düzeni; False: (t, p, p, C) = VideoMAE hedef düzeni."""
    B, C, T, H, W = v.shape
    x = v.reshape(B, C, T // t, t, H // p, p, W // p, p)
    if kanal_once:
        x = x.permute(0, 2, 4, 6, 1, 3, 5, 7)     # B, T', H', W', C, t, p, p
    else:
        x = x.permute(0, 2, 4, 6, 3, 5, 7, 1)     # B, T', H', W', t, p, p, C
    return x.reshape(B, (T // t) * (H // p) * (W // p), -1)


def tupcuk_gomme(v, W, b, t, p):
    """Tüpcük gömme = düzleştir + doğrusal izdüşüm. W: (D, C, t, p, p)."""
    return tupcuk_ayir(v, t, p) @ W.reshape(W.shape[0], -1).T + b


def kup_hedefi(kare01, t=2, p=16, eps=1e-6):
    """VideoMAE hedefi (HF kodu): kare01 (B, T, C, H, W) in [0,1]. Her tüpçükte her kanal ayrı normalleştirilir
    (t*p*p değer üzerinden ortalama, yansız varyans). Döner: hedef (B,N,t*p*p*C), ort, std (B,N,1,C)."""
    B, T, C, H, W = kare01.shape
    x = kare01.reshape(B, T // t, t, C, H // p, p, W // p, p)
    x = x.permute(0, 1, 4, 6, 2, 5, 7, 3).reshape(B, (T // t) * (H // p) * (W // p), t * p * p, C)
    ort = x.mean(dim=-2, keepdim=True)
    std = x.var(dim=-2, unbiased=True, keepdim=True).sqrt() + eps
    return ((x - ort) / std).reshape(B, x.shape[1], -1), ort, std


def kup_birlestir(tok, T, H, W, t=2, p=16, C=3):
    """kup_hedefi düzenindeki (B,N,t*p*p*C) jetonları (B, T, H, W, C) kareye geri yerleştirir."""
    B = tok.shape[0]
    x = tok.reshape(B, T // t, H // p, W // p, t, p, p, C)
    x = x.permute(0, 1, 4, 2, 5, 3, 6, 7)          # B, T', t, H', p, W', p, C
    return x.reshape(B, T, H, W, C)


def tup_maskele(B, T_t, Nxy, oran, uretec=None, aygit="cpu"):
    """Tüp maske. Döner: maske (B, T_t*Nxy) bool (True: maskeli); jeton sırası zaman öncelikli n = t*Nxy + j."""
    tut_xy = int(Nxy * (1 - oran))
    gurultu = torch.rand(B, Nxy, device=aygit, generator=uretec)
    ids_xy = gurultu.argsort(1)[:, :tut_xy]                           # görünür uzamsal konumlar
    gor = torch.zeros(B, Nxy, dtype=torch.bool, device=aygit)
    gor.scatter_(1, ids_xy, True)
    return ~gor.repeat(1, T_t)                                        # aynı harita her zaman diliminde


def rastgele_jeton_maskesi(B, N, oran, uretec=None, aygit="cpu"):
    """Her jeton bağımsız seçilir (0012'deki argsort hilesi): True: maskeli."""
    _, m, _, _ = rastgele_maskele(torch.zeros(B, N, 1, device=aygit), oran, uretec)
    return m.bool()


def kare_maskesi(B, T_t, Nxy, tut_t, uretec=None, aygit="cpu"):
    """Kare maskeleme: yalnız tut_t zaman dilimi görünür, öbürleri tümüyle maskeli."""
    gurultu = torch.rand(B, T_t, device=aygit, generator=uretec)
    ids = gurultu.argsort(1)[:, :tut_t]
    gor = torch.zeros(B, T_t, dtype=torch.bool, device=aygit)
    gor.scatter_(1, ids, True)
    return ~gor.repeat_interleave(Nxy, dim=1)


def hiper(N_toplam, N_gor, k):
    """Maskeli bir jetonun, belirli k başka jetonun hepsinin maskeli olma olasılığı (0012 Bölüm 9)."""
    return math.comb(N_toplam - 1 - k, N_gor) / math.comb(N_toplam - 1, N_gor)


def vit_blok_flop(n, D):
    return 24 * n * D * D + 4 * n * n * D


# ---------------------------------------------------------------- 1. tüpcük gömme
baslik("1. Tüpcük gömme")
v = torch.zeros(1, 1, 4, 4, 4)
for t_ in range(4):
    for y_ in range(4):
        for x_ in range(4):
            v[0, 0, t_, y_, x_] = 10 * t_ + 4 * y_ + x_
W1 = torch.arange(1., 9.).view(1, 1, 2, 2, 2)
tok = tupcuk_gomme(v, W1, torch.zeros(1), 2, 2)
print("Elle örnek: video 4x4x4, tüpçük 2x2x2, v(t,y,x) = 10t + 4y + x, w = (1..8)")
print("tüpçük (0,0,0) değerleri:", tupcuk_ayir(v, 2, 2)[0, 0].tolist())
print("8 jeton (sıra: zaman, satır, sütun):", tok[0, :, 0].tolist())
conv = F.conv3d(v, W1, stride=2).flatten(2).transpose(1, 2)
print("Conv3d ile fark (maks):", float((conv - tok).abs().max()))

from transformers import VideoMAEForPreTraining, VideoMAEModel, VJEPA2Model

vmae_on = VideoMAEForPreTraining.from_pretrained("MCG-NJU/videomae-base").to(DEV).eval()
proj = vmae_on.videomae.embeddings.patch_embeddings.projection
xr = torch.randn(2, 3, 16, 224, 224, device=DEV)
hf_tok = proj(xr).flatten(2).transpose(1, 2)
ben_tok = tupcuk_gomme(xr, proj.weight, proj.bias, 2, 16)
print(f"HF VideoMAE Conv3d ile fark (maks): {float((hf_tok - ben_tok).abs().max()):.2e}; jeton şekli {tuple(ben_tok.shape)}")
D_ = proj.weight.shape[0]
print(f"parametre: Conv3d {sum(p.numel() for p in proj.parameters())} = 3*2*16*16*{D_} + {D_}")
n_param_2d = 3 * 16 * 16 * D_ + D_
print(f"2B yama gömme (ViT-B/16): {n_param_2d}; 3B / 2B = {sum(p.numel() for p in proj.parameters()) / n_param_2d:.3f}")
# 2B ağırlığı zamana şişirme: W3D[:, :, k] = W2D / t  -> durağan videoda 2B gömmeyle aynı
W2 = torch.randn(D_, 3, 16, 16, dtype=torch.float64)
W3 = (W2.unsqueeze(2) / 2).repeat(1, 1, 2, 1, 1)
img = torch.randn(1, 3, 1, 224, 224, dtype=torch.float64)
stat = img.repeat(1, 1, 2, 1, 1)
e2 = F.conv2d(img[:, :, 0], W2, stride=16).flatten(2).transpose(1, 2)
e3 = tupcuk_gomme(stat, W3, torch.zeros(D_, dtype=torch.float64), 2, 16)
print(f"şişirme: durağan videoda 3B gömme = 2B gömme, fark {float((e2 - e3).abs().max()):.2e}")
T_t, Nxy = 8, 196
print(f"jeton sayısı 16 kare 224: {T_t}*14*14 = {T_t * Nxy}; 64 kare 256 (V-JEPA 2): {32 * 16 * 16}; 16 kare 256: {8 * 16 * 16}")

# ---------------------------------------------------------------- 2. 3B, (2+1)B, dikkat maliyeti
baslik("2. 3B evrişim, (2+1)B ve dikkat maliyeti")
C_in = C_out = 64
t_k, d_k = 3, 3
M_ara = math.floor(t_k * d_k * d_k * C_in * C_out / (d_k * d_k * C_in + t_k * C_out))
c3 = nn.Conv3d(C_in, C_out, (t_k, d_k, d_k), bias=False)
c21 = nn.Sequential(nn.Conv3d(C_in, M_ara, (1, d_k, d_k), bias=False), nn.Conv3d(M_ara, C_out, (t_k, 1, 1), bias=False))
n3 = sum(p.numel() for p in c3.parameters())
n21 = sum(p.numel() for p in c21.parameters())
print(f"3B 3x3x3, 64->64: {n3} parametre; ara kanal M = floor(t d^2 Ci Co / (d^2 Ci + t Co)) = {M_ara}")
print(f"(2+1)B: {n21} parametre (uzamsal {C_in * M_ara * d_k * d_k} + zamansal {M_ara * C_out * t_k})")
H_, W_ = 14, 14
mac3 = n3 * 8 * H_ * W_
mac21 = n21 * 8 * H_ * W_
print(f"MAC (8 zaman, 14x14 çıkış): 3B {mac3}, (2+1)B {mac21}; ek doğrusal olmayan katman: 1")
D_b = 768
n_ortak = T_t * Nxy
cift_ortak = n_ortak ** 2
cift_ayr = T_t * Nxy ** 2 + Nxy * T_t ** 2
print(f"dikkat çifti: ortak (1568)^2 = {cift_ortak}; ayrıştırılmış uzay {T_t * Nxy ** 2} + zaman {Nxy * T_t ** 2} = {cift_ayr}; oran {cift_ortak / cift_ayr:.2f}")
print(f"QK^T ve AV FLOP (4 n^2 D, D=768): ortak {4 * cift_ortak * D_b / 1e9:.3f} GFLOP; ayrıştırılmış {4 * cift_ayr * D_b / 1e9:.3f} GFLOP")
print(f"bir ViT-B bloğu (24 n D^2 + 4 n^2 D), n=1568: {vit_blok_flop(1568, D_b) / 1e9:.3f} GFLOP; yalnız dikkat payı {4 * cift_ortak * D_b / vit_blok_flop(1568, D_b):.3f}")

# ---------------------------------------------------------------- 3. kare örnekleme
baslik("3. Kare örnekleme")


def kare_indeksleri(bas, T=16, adim=2, ters=False):
    idx = bas + adim * np.arange(T)
    return idx[::-1].copy() if ters else idx


def esit_aralikli(n_kare, T, rng):
    """TSN tarzı: videoyu T eşit parçaya böl, her parçadan rastgele bir kare."""
    kenar = np.linspace(0, n_kare, T + 1).astype(int)
    return np.array([rng.integers(kenar[i], max(kenar[i] + 1, kenar[i + 1])) for i in range(T)])


rng = np.random.default_rng(0)
for adim in (1, 2, 4):
    idx = kare_indeksleri(100, 16, adim)
    print(f"adım {adim}: kareler {idx[:4].tolist()} ... {idx[-2:].tolist()}; kapsanan {16 * adim} kare = {16 * adim / 30:.2f} sn (30 fps)")
print("TSN eşit aralıklı, 600 kareli video, T=16:", esit_aralikli(600, 16, rng).tolist())
print("ters klip (adım 2, başlangıç 100) ilk 4:", kare_indeksleri(100, 16, 2, True)[:4].tolist())

# ---------------------------------------------------------------- 4. tüp maskeleme
baslik("4. Tüp maskeleme")
g = torch.Generator().manual_seed(0)
Tt, Nxy_k = 3, 6
gur = torch.tensor([[0.71, 0.12, 0.55, 0.93, 0.30, 0.64]])
tut_k = int(Nxy_k * (1 - 2 / 3))
ids_k = gur.argsort(1)[:, :tut_k]
print(f"Elle örnek: T'={Tt}, Nxy={Nxy_k} (2x3 ızgara), oran 2/3; gürültü {[round(float(x), 2) for x in gur[0]]}")
print("argsort:", gur.argsort(1)[0].tolist(), "-> görünür uzamsal konumlar:", ids_k[0].tolist())
gor = torch.zeros(1, Nxy_k, dtype=torch.bool)
gor.scatter_(1, ids_k, True)
maske_k = ~gor.repeat(1, Tt)
print("maske (satır = zaman dilimi, 1 = maskeli):")
print(maske_k.view(Tt, Nxy_k).int().numpy())
print("görünür jeton:", int((~maske_k).sum()), "/", Tt * Nxy_k)
import itertools
say_g = say_t = 0
for gor_k in itertools.combinations(range(8), 2):          # N=8 (2 dilim x 4 konum), 2 görünür jeton, 28 seçim
    for i in range(8):
        if i not in gor_k:
            say_t += 1
            say_g += ((i + 4) % 8) in gor_k                   # aynı konumdaki öteki dilim jetonu görünür mü
print(f"Elle örnek 3: N=8 (2 dilim x 4 konum), 2 görünür jeton, 28 seçimin hepsi: maskeli jetonun karşılığı görünür = {say_g}/{say_t} = {say_g / say_t:.4f}; formül 1 - C(6,2)/C(7,2) = {1 - hiper(8, 2, 1):.4f}")

B_ = 4096
N_ = T_t * Nxy
oran = 0.9
mt = tup_maskele(B_, T_t, Nxy, oran, g)
mr = rastgele_jeton_maskesi(B_, N_, oran, g)
mf = kare_maskesi(B_, T_t, Nxy, 1, g)
print(f"görünür jeton (tüp, oran 0.9): {int((~mt[0]).sum())} = {int(Nxy * 0.1)} konum x {T_t} zaman; rastgele: {int((~mr[0]).sum())}; kare (7/8 dilim maskeli): {int((~mf[0]).sum())}")
print("tüp maskede her örnekte 8 dilimin haritası aynı mı:", bool((mt.view(B_, T_t, Nxy) == mt.view(B_, T_t, Nxy)[:, :1]).all()))
n_gor = int((~mr[0]).sum())


def zaman_komsu_gorunur(m):
    """Maskeli jeton için aynı konumda başka herhangi bir zaman diliminde görünür jeton var mı; ve t±1 komşusu."""
    mm = m.view(m.shape[0], T_t, Nxy)
    gor_ = ~mm
    herhangi = gor_.sum(1, keepdim=True).expand(-1, T_t, -1) > 0           # (B,T,N)
    ust = torch.zeros_like(gor_)
    ust[:, 1:] |= gor_[:, :-1]
    ust[:, :-1] |= gor_[:, 1:]
    mask_say = mm.sum()
    return float((herhangi & mm).sum() / mask_say), float((ust & mm).sum() / mask_say)


for ad, m in (("tüp", mt), ("rastgele", mr), ("kare", mf)):
    h, k1 = zaman_komsu_gorunur(m)
    print(f"{ad:9s} P(maskeli jetonun aynı konumda görünür zaman komşusu var) = {h:.4f}; t±1 komşusu görünür = {k1:.4f}")
Nn = N_
print(f"formül (rastgele, 7 diğer dilim): 1 - C(N-8, n_v)/C(N-1, n_v) = {1 - hiper(Nn, n_gor, 7):.4f}; yaklaşık 1 - 0.9^7 = {1 - 0.9 ** 7:.4f}")
p_ic, p_kenar = 1 - hiper(Nn, n_gor, 2), 1 - hiper(Nn, n_gor, 1)
print(f"formül (t±1): iç dilim {p_ic:.4f}; kenar dilim (tek komşu) {p_kenar:.4f}; 6 iç + 2 kenar dilim ağırlıklı {(6 * p_ic + 2 * p_kenar) / 8:.4f}")
fl_tam = 12 * vit_blok_flop(N_, 768)
fl_gor = 12 * vit_blok_flop(int((~mt[0]).sum()), 768)
print(f"ViT-B kodlayıcı blokları: {N_} jeton {fl_tam / 1e9:.1f} GFLOP; {int((~mt[0]).sum())} jeton {fl_gor / 1e9:.2f} GFLOP; oran {fl_tam / fl_gor:.1f}")
n_g = int((~mt[0]).sum())
fl_dec = 4 * vit_blok_flop(N_, 384) + 2 * N_ * 768 * 384 + 2 * N_ * 384 * 1536
fl_mae = fl_gor + fl_dec
print(f"çözücü (4 blok, D=384, {N_} jeton + köprü ve tahmin başı): {fl_dec / 1e9:.1f} GFLOP; MAE toplamı {fl_mae / 1e9:.1f} GFLOP; maskesiz kodlayıcıya oran {fl_tam / fl_mae:.1f}")

# ---------------------------------------------------------------- veri: MOT17 klipleri
baslik("5. Veri: MOT17 klipleri")
SEQLER = ["02", "04", "05", "09", "10", "11", "13"]
BOY = 256


def seq_yukle(ad):
    d = VERI / "MOT17" / "train" / f"MOT17-{ad}-FRCNN" / "img1"
    dosyalar = sorted(d.glob("*.jpg"))

    def oku(p):
        im = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
        h, w = im.shape[:2]
        s = BOY / min(h, w)
        im = cv2.resize(im, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
        h, w = im.shape[:2]
        y, x = (h - BOY) // 2, (w - BOY) // 2
        return im[y:y + BOY, x:x + BOY]

    with ThreadPoolExecutor(8) as ex:
        return np.stack(list(ex.map(oku, dosyalar)))


t0 = time.time()
KARELER = [seq_yukle(a) for a in SEQLER]
print("diziler:", {a: k.shape[0] for a, k in zip(SEQLER, KARELER)}, f"toplam {sum(k.shape[0] for k in KARELER)} kare, ortadan {BOY}x{BOY} kırpım")
VARYANT = [("s1", 1, False), ("s2", 2, False), ("s2r", 2, True), ("s4", 4, False), ("s1r", 1, True), ("s4r", 4, True)]
PENCERE = []
for si, k in enumerate(KARELER):
    for bas in range(0, k.shape[0] - 64 + 1, 32):
        if bas % 128 > 64:
            continue
        PENCERE.append(dict(seq=si, bas=bas, test=((bas // 128) % 3 == 2)))
KLIP = []
for wi, w in enumerate(PENCERE):
    for vi, (vad, adim, ters) in enumerate(VARYANT):
        KLIP.append(dict(pencere=wi, seq=w["seq"], varyant=vi, test=w["test"], idx=kare_indeksleri(w["bas"], 16, adim, ters)))
n_test_w = sum(w["test"] for w in PENCERE)
print(f"pencere {len(PENCERE)} (eğitim {len(PENCERE) - n_test_w}, test {n_test_w}); klip {len(KLIP)} = pencere x 6 varyant (adım 1, 2, 4; her biri ileri ve ters)")
print("bölme: 128 karelik blok b test ⇔ b mod 3 = 2; blok içinde 32 kare aralıklı pencereler; süre", f"{time.time() - t0:.0f} sn (okuma)")


def klip_np(kl):
    return np.stack([KARELER[kl["seq"]][i] for i in kl["idx"]])               # (16, 256, 256, 3) uint8


MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEV).view(1, 1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=DEV).view(1, 1, 3, 1, 1)


def klipleri_tensore(kliplar, boyut, normal=True):
    x = torch.from_numpy(np.stack([klip_np(k) for k in kliplar])).to(DEV).permute(0, 1, 4, 2, 3).float() / 255
    if boyut != BOY:
        B, T, C, H, W = x.shape
        x = F.interpolate(x.reshape(B * T, C, H, W), size=boyut, mode="bilinear", antialias=True, align_corners=False).reshape(B, T, C, boyut, boyut)
    return (x - MEAN) / STD if normal else x


# ---------------------------------------------------------------- 5. zamansal artıklık ve kopya tabanı
test_s2 = [k for k in KLIP if k["test"] and VARYANT[k["varyant"]][0] == "s2"]
yer = torch.Generator().manual_seed(1)
ornek = [test_s2[i] for i in torch.randperm(len(test_s2), generator=yer)[:32].tolist()]
X01 = klipleri_tensore(ornek, 224, normal=False)                                # (32,16,3,224,224) in [0,1]
hedef, _, _ = kup_hedefi(X01, 2, 16)
print(f"hedef şekli {tuple(hedef.shape)}; ortalama kare değeri {float((hedef ** 2).mean()):.4f} (yansız normalleştirme, birim varyans)")
h4 = hedef.view(32, T_t, Nxy, -1)
ardisik = ((h4[:, 1:] - h4[:, :-1]) ** 2).mean().item()
rast = ((h4[:, 1:] - h4[:, :-1][:, :, torch.randperm(Nxy)]) ** 2).mean().item()
print(f"aynı konum, ardışık tüpçük: normalleştirilmiş MSE {ardisik:.4f}; aynı zaman dilimi, rastgele başka konum: {rast:.4f}")
print(f"aynı konum, iki dilim arayla: {((h4[:, 2:] - h4[:, :-2]) ** 2).mean().item():.4f}; 7 dilim arayla (ilk-son): {((h4[:, 7:] - h4[:, :1]) ** 2).mean().item():.4f}")


# aynı konumda d dilim arayla regresyon katsayısı: c_d = <h_t, h_t+d> / <h_t, h_t>
c_d = [0.0]
for d in range(1, T_t):
    c_d.append(float((h4[:, d:] * h4[:, :-d]).sum() / (h4[:, :-d] ** 2).sum()))
print("aynı konum, d dilim arayla regresyon katsayısı c_d (d = 1..7):", [round(c, 3) for c in c_d[1:]])
c_t = torch.tensor(c_d, device=DEV)


def kopya_mse(hh, maske):
    """Maskeli her jeton için aynı konumda zamanca en yakın GÖRÜNÜR jetonu (d dilim uzakta) c_d ile ölçekleyerek kopyalar:
    tahmin = c_d * h_j; görünür dilim yoksa 0 (normalleştirilmiş ortalama) tahmin eder.
    hh (B,T,N,K), maske (B,T*N) bool. Döner: toplam MSE, kopyalanabilen maskeli jeton oranı."""
    B = hh.shape[0]
    m = maske.view(B, T_t, Nxy)
    toplam, say, kop = 0.0, 0, 0
    ar = torch.arange(T_t, device=hh.device)
    dt = (ar.view(T_t, 1) - ar.view(1, T_t)).abs()
    for b in range(B):
        hb = hh[b]                                                     # (T,N,K)
        hata = ((hb.unsqueeze(1) - c_t[dt].view(T_t, T_t, 1, 1) * hb.unsqueeze(0)) ** 2).mean(-1)   # (T,T',N): t, t'nin ölçekli kopyasıyla
        gorun = ~m[b]                                                  # (T,N)
        uzak = dt.float().unsqueeze(-1) + (~gorun).unsqueeze(0).float() * 100 + 1e-3 * ar.view(1, T_t, 1)
        en = uzak.argmin(dim=1)                                        # (T,N): en yakın görünür dilim
        bulundu = gorun.any(0).unsqueeze(0).expand(T_t, -1)
        kopya_hata = torch.gather(hata, 1, en.unsqueeze(1)).squeeze(1)  # (T,N)
        sifir_hata = (hb ** 2).mean(-1)
        e = torch.where(bulundu, kopya_hata, sifir_hata)
        mm = m[b]
        toplam += float(e[mm].sum())
        say += int(mm.sum())
        kop += int((bulundu & mm).sum())
    return toplam / say, kop / say


gen_m = torch.Generator(device=DEV).manual_seed(0)
for ad, oranx in (("tüp", 0.9), ("rastgele", 0.9), ("rastgele", 0.75), ("tüp", 0.75)):
    mk = tup_maskele(32, T_t, Nxy, oranx, gen_m, DEV) if ad == "tüp" else rastgele_jeton_maskesi(32, N_, oranx, gen_m, DEV)
    mse, kopo = kopya_mse(h4, mk)
    print(f"ölçekli kopya tabanı, {ad:8s} oran {oranx}: maskeli jetonlarda MSE {mse:.4f}; kopyalanabilen maskeli jeton oranı {kopo:.4f}")

# ---------------------------------------------------------------- 6. ön eğitimli VideoMAE
baslik("6. Ön eğitimli VideoMAE (MCG-NJU/videomae-base)")
vmae_on.config.norm_pix_loss = True
Xn = (X01 - MEAN) / STD
with torch.no_grad():
    mk = tup_maskele(32, T_t, Nxy, 0.9, gen_m, DEV)
    cikis = vmae_on(Xn[:8], bool_masked_pos=mk[:8])
logit = cikis.logits.float()
benim = F.mse_loss(logit, hedef[:8][mk[:8]].view(8, -1, 1536))
print(f"HF kaybı {float(cikis.loss):.5f}; kendi hedefimizle MSE {float(benim):.5f}; fark {abs(float(cikis.loss) - float(benim)):.2e}")


def vm_kayip(maske_fn, n=32, tekrar=3):
    ks = []
    for r in range(tekrar):
        for i in range(0, n, 8):
            mk = maske_fn(8)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                o = vmae_on(Xn[i:i + 8], bool_masked_pos=mk)
            ks.append(float(o.loss))
    return float(np.mean(ks)), float(np.std(ks))


print("maske türü ve orana göre piksel yeniden yapılandırma kaybı (32 test klibi, 3 tekrar; küçük = kolay görev):")
vm_sonuc = {}
for ad, fn in (("tüp 0.90", lambda b: tup_maskele(b, T_t, Nxy, 0.90, gen_m, DEV)),
               ("rastgele 0.90", lambda b: rastgele_jeton_maskesi(b, N_, 0.90, gen_m, DEV)),
               ("kare 7/8 (0.875)", lambda b: kare_maskesi(b, T_t, Nxy, 1, gen_m, DEV)),
               ("tüp 0.75", lambda b: tup_maskele(b, T_t, Nxy, 0.75, gen_m, DEV)),
               ("rastgele 0.75", lambda b: rastgele_jeton_maskesi(b, N_, 0.75, gen_m, DEV)),
               ("tüp 0.50", lambda b: tup_maskele(b, T_t, Nxy, 0.50, gen_m, DEV)),
               ("tüp 0.95", lambda b: tup_maskele(b, T_t, Nxy, 0.95, gen_m, DEV))):
    ort_, sd_ = vm_kayip(fn)
    vm_sonuc[ad] = ort_
    print(f"  {ad:18s} kayıp {ort_:.4f} ± {sd_:.4f}")

# görsel: özgün, tüp maskeli girdi, tüp tahmini, rastgele maskeli girdi, rastgele tahmini
gorsel_klip = Xn[:1]
satir_t = [0, 5, 10, 15]


def tahmin_goruntusu(maske):
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        o = vmae_on(gorsel_klip, bool_masked_pos=maske)
    h_, ort_k, std_k = kup_hedefi(X01[:1], 2, 16)
    tam = h_.clone()
    pred = o.logits.float().view(1, -1, 1536)
    tam[maske] = pred.reshape(-1, 1536)
    # tüpçüğü geri ölçekle: (B,N,t*p*p,C) düzeni
    tt = tam.view(1, N_, 512, 3) * std_k + ort_k
    tt = tt.view(1, N_, -1)
    kare_ = kup_birlestir(tt, 16, 224, 224)
    gor_ = h_.clone().view(1, N_, 512, 3) * std_k + ort_k
    gor_[maske.view(1, -1)] = 0.5
    girdi = kup_birlestir(gor_.view(1, N_, -1), 16, 224, 224)
    return girdi[0].clamp(0, 1).cpu().numpy(), kare_[0].clamp(0, 1).cpu().numpy()


mk_t = tup_maskele(1, T_t, Nxy, 0.9, gen_m, DEV)
mk_r = rastgele_jeton_maskesi(1, N_, 0.9, gen_m, DEV)
g_t, p_t = tahmin_goruntusu(mk_t)
g_r, p_r = tahmin_goruntusu(mk_r)
orijinal = X01[0].permute(0, 2, 3, 1).cpu().numpy()
fig, eks = plt.subplots(5, 4, figsize=(8.6, 10.2))
for j, tt_ in enumerate(satir_t):
    for r_, (im_, ad_) in enumerate(((orijinal, "özgün"), (g_t, "tüp %90 girdi"), (p_t, "tüp tahmin"), (g_r, "rastgele %90 girdi"), (p_r, "rastgele tahmin"))):
        eks[r_, j].imshow(im_[tt_])
        eks[r_, j].set_xticks([])
        eks[r_, j].set_yticks([])
        if j == 0:
            eks[r_, j].set_ylabel(ad_, fontsize=8)
        if r_ == 0:
            eks[r_, j].set_title(f"kare {tt_}", fontsize=9)
fig.suptitle("VideoMAE (öz-denetimli): tüp ve rastgele maske, özgün klip MOT17 (test)", fontsize=9)
fig.tight_layout()
fig.savefig(CIKTI / "0035_yeniden_yapilandirma.png", dpi=110)
plt.close(fig)
del vmae_on
torch.cuda.empty_cache()

# şekil: maske türleri (8 zaman dilimi, 14x14) ve ön eğitimli modelin kaybı
fig = plt.figure(figsize=(11, 3.3))
gs = fig.add_gridspec(3, 10, width_ratios=[1] * 8 + [2.5, 7], wspace=0.08, hspace=0.35)
for r, (ad, m) in enumerate((("tüp %90", mt[0]), ("rastgele %90", mr[0]), ("kare 7/8", mf[0]))):
    mm = m.view(T_t, 14, 14).float().numpy()
    for t in range(T_t):
        ek = fig.add_subplot(gs[r, t])
        ek.imshow(mm[t], cmap="gray_r", vmin=0, vmax=1)
        ek.set_xticks([])
        ek.set_yticks([])
        if t == 0:
            ek.set_ylabel(ad, fontsize=7, rotation=0, ha="right", va="center")
        if r == 0:
            ek.set_title(f"t'={t}", fontsize=7)
ek = fig.add_subplot(gs[:, 9])
ad_l = list(vm_sonuc.keys())
ek.barh(range(len(ad_l)), [vm_sonuc[a] for a in ad_l], color="#3b7dd8")
ek.set_yticks(range(len(ad_l)))
ek.set_yticklabels(ad_l, fontsize=7)
ek.invert_yaxis()
ek.set_xlabel("piksel kaybı (küçük = kolay)", fontsize=8)
fig.subplots_adjust(left=0.09, right=0.98, top=0.9, bottom=0.17)
fig.savefig(CIKTI / "0035_tup_maske.png", dpi=110)
plt.close(fig)

# ---------------------------------------------------------------- 7. öznitelikler ve yoklama
baslik("7. Öznitelikler ve yoklama")
import timm

ONB = ONBELLEK / "oznitelik.pt"
if ONB.exists():
    ozn = torch.load(ONB)
    print("öznitelik önbellekten yüklendi")
else:
    ozn = {}
    t0 = time.time()

    def cikar(ad, model, boyut, ileri, bs=8):
        ort_l, tok_l = [], []
        for i in range(0, len(KLIP), bs):
            x = klipleri_tensore(KLIP[i:i + bs], boyut)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                m_, t_ = ileri(model, x)
            ort_l.append(m_.float().cpu())
            tok_l.append(None if t_ is None else t_.half().cpu())
        ozn[ad] = (torch.cat(ort_l), None if tok_l[0] is None else torch.cat(tok_l))
        print(f"  {ad}: ortalama {tuple(ozn[ad][0].shape)}, jeton {None if ozn[ad][1] is None else tuple(ozn[ad][1].shape)}; {time.time() - t0:.0f} sn", flush=True)

    rn = timm.create_model("resnet18.a1_in1k", pretrained=True, num_classes=0).to(DEV).eval()

    def ileri_rn(m, x):
        B, T = x.shape[:2]
        f = m(x.flatten(0, 1)).view(B, T, -1)
        return f.mean(1), None

    cikar("kare torbası (ResNet-18)", rn, 224, ileri_rn)
    del rn

    def ileri_vm(m, x):
        h = m(x.float()).last_hidden_state                              # (B, 1568, 768)
        B, N, D = h.shape
        g_ = h.view(B, 8, 14, 14, D).permute(0, 4, 1, 2, 3)
        g_ = F.avg_pool3d(g_.float(), (1, 2, 2)).permute(0, 2, 3, 4, 1).reshape(B, 8 * 7 * 7, D)
        return h.float().mean(1), g_

    for ad, rep in (("VideoMAE öz-denetimli", "MCG-NJU/videomae-base"), ("VideoMAE K400 ince ayarlı", "MCG-NJU/videomae-base-finetuned-kinetics")):
        mdl = VideoMAEModel.from_pretrained(rep).to(DEV).eval()
        cikar(ad, mdl, 224, ileri_vm)
        del mdl
        torch.cuda.empty_cache()

    def ileri_vj(m, x):
        h = m(x, skip_predictor=True).last_hidden_state                 # (B, 2048, 1024)
        B, N, D = h.shape
        g_ = h.view(B, 8, 16, 16, D).permute(0, 4, 1, 2, 3)
        g_ = F.avg_pool3d(g_.float(), (1, 2, 2)).permute(0, 2, 3, 4, 1).reshape(B, 8 * 8 * 8, D)
        return h.float().mean(1), g_

    vj = VJEPA2Model.from_pretrained("facebook/vjepa2-vitl-fpc64-256").to(DEV).eval()
    cikar("V-JEPA 2 ViT-L", vj, 256, ileri_vj)
    del vj
    torch.cuda.empty_cache()
    torch.save(ozn, ONB)
    print(f"öznitelik çıkarımı {time.time() - t0:.0f} sn; tepe GPU belleği {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")

pencere_id = torch.tensor([k["pencere"] for k in KLIP])
seq_id = torch.tensor([k["seq"] for k in KLIP])
var_id = torch.tensor([k["varyant"] for k in KLIP])
test_m = torch.tensor([k["test"] for k in KLIP])
GOREV = {
    "görünüm (7 dizi)": (torch.ones(len(KLIP), dtype=torch.bool), seq_id, 7),
    "zaman yönü (ileri/geri)": (torch.ones(len(KLIP), dtype=torch.bool), ((var_id == 2) | (var_id == 4) | (var_id == 5)).long(), 2),
    "hız (adım 1 / adım 4)": ((var_id == 0) | (var_id == 3) | (var_id == 4) | (var_id == 5), ((var_id == 3) | (var_id == 5)).long(), 2),
}
for ad, (sec, y, K) in GOREV.items():
    print(f"görev {ad}: eğitim {int((sec & ~test_m).sum())}, test {int((sec & test_m).sum())}, şans {1 / K:.3f}")


def lojistik(X, y, K, lam):
    W = torch.zeros(X.shape[1], K, device=DEV, requires_grad=True)
    b = torch.zeros(K, device=DEV, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], lr=1.0, max_iter=200, history_size=20, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        l = F.cross_entropy(X @ W + b, y) + 0.5 * lam * (W ** 2).sum()
        l.backward()
        return l

    opt.step(closure)
    return W.detach(), b.detach()


def dogrusal_yoklama(Xtr, ytr, gtr, Xte, yte, K):
    """Standartlaştırma + L2'li lojistik regresyon; lambda pencere-gruplu 4 katlı çapraz doğrulamayla (yalnız eğitimde)."""
    ort, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Xtr, Xte = (Xtr - ort) / sd, (Xte - ort) / sd
    gu = gtr.unique()
    kat = {int(g_): i % 4 for i, g_ in enumerate(gu[torch.randperm(len(gu), generator=torch.Generator().manual_seed(0))])}
    kat_id = torch.tensor([kat[int(g_)] for g_ in gtr])
    en, en_acc = None, -1
    for lam in (1e-4, 1e-3, 1e-2, 1e-1):
        acc = []
        for k in range(4):
            tr, va = (kat_id != k).to(DEV), (kat_id == k).to(DEV)
            W, b = lojistik(Xtr[tr], ytr[tr], K, lam)
            acc.append(float(((Xtr[va] @ W + b).argmax(1) == ytr[va]).float().mean()))
        if np.mean(acc) > en_acc:
            en, en_acc = lam, float(np.mean(acc))
    W, b = lojistik(Xtr, ytr, K, en)
    return float(((Xte @ W + b).argmax(1) == yte).float().mean()), en


class DikkatliYoklama(nn.Module):
    """Tek öğrenilebilir sorgulu çapraz dikkat havuzlaması + doğrusal sınıflandırıcı (V-JEPA 2'nin 4 bloklu probunun küçük hâli)."""

    def __init__(self, D, K, d=256, kafa=8):
        super().__init__()
        self.ln = nn.LayerNorm(D)
        self.proj = nn.Linear(D, d)
        self.q = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.dikkat = nn.MultiheadAttention(d, kafa, batch_first=True)
        self.cikis = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, K))

    def forward(self, tok):
        h = self.proj(self.ln(tok))
        z, _ = self.dikkat(self.q.expand(tok.shape[0], -1, -1), h, h)
        return self.cikis(z[:, 0])


print(f"dikkatli yoklama parametre sayısı (D=1024, K=2): {sum(p.numel() for p in DikkatliYoklama(1024, 2).parameters())}; doğrusal yoklama: {1024 * 2 + 2}")


def dikkatli_yoklama(Ttr, ytr, Tte, yte, K, tohum, epok=40):
    torch.manual_seed(tohum)
    m = DikkatliYoklama(Ttr.shape[-1], K).to(DEV)
    opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=0.05)
    n = len(Ttr)
    adim = epok * math.ceil(n / 64)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=adim, pct_start=0.1)
    for ep in range(epok):
        perm = torch.randperm(n)
        for i in range(0, n, 64):
            idx = perm[i:i + 64]
            kayip = F.cross_entropy(m(Ttr[idx].to(DEV).float()), ytr[idx].to(DEV))
            opt.zero_grad()
            kayip.backward()
            opt.step()
            sch.step()
    m.eval()
    with torch.no_grad():
        p = torch.cat([m(Tte[i:i + 64].to(DEV).float()).argmax(1).cpu() for i in range(0, len(Tte), 64)])
    return float((p == yte).float().mean())


MODELLER = list(ozn.keys())
sonuc = {}
t0 = time.time()
print("\nTest doğruluğu (yoklama; öznitelikler dondurulmuş):")
print(f"{'görev':28s} {'model':28s} {'doğrusal':>9s} {'dikkatli (3 tohum)':>22s}")
for gad, (sec, y, K) in GOREV.items():
    tr = sec & ~test_m
    te = sec & test_m
    for md in MODELLER:
        ort_f, tok_f = ozn[md]
        Xtr, Xte = ort_f[tr].to(DEV), ort_f[te].to(DEV)
        acc_d, lam = dogrusal_yoklama(Xtr, y[tr].to(DEV), pencere_id[tr], Xte, y[te].to(DEV), K)
        if tok_f is None or gad.startswith("görünüm"):
            dik = None
            dik_s = "-"
        else:
            dik = [dikkatli_yoklama(tok_f[tr], y[tr], tok_f[te], y[te], K, s) for s in range(3)]
            dik_s = f"{np.mean(dik):.3f} ± {np.std(dik):.3f}"
        sonuc[(gad, md)] = (acc_d, dik)
        print(f"{gad:28s} {md:28s} {acc_d:9.3f} {dik_s:>22s}   (n_test {int(te.sum())}, lambda {lam:g})", flush=True)
print(f"yoklama süresi {time.time() - t0:.0f} sn")
n_te_yon = int((test_m).sum())
print(f"binom standart hatası sqrt(p(1-p)/n): p=0.85, n={n_te_yon} (yön) -> {math.sqrt(0.85 * 0.15 / n_te_yon):.3f}; aynı pencerenin klipleri bağımlı olduğundan gerçek belirsizlik daha büyüktür")

fig, eks = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
renk = {"doğrusal": "#8aa6c8", "dikkatli": "#1f5fa8"}
for ek, (gad, (sec, y, K)) in zip(eks, GOREV.items()):
    xs = np.arange(len(MODELLER))
    ek.bar(xs - 0.2, [sonuc[(gad, m)][0] for m in MODELLER], 0.4, color=renk["doğrusal"], label="doğrusal")
    ek.bar(xs + 0.2, [np.mean(sonuc[(gad, m)][1]) if sonuc[(gad, m)][1] else 0 for m in MODELLER], 0.4, color=renk["dikkatli"], label="dikkatli")
    ek.axhline(1 / K, color="k", ls="--", lw=0.8)
    ek.set_title(gad, fontsize=9)
    ek.set_xticks(xs)
    ek.set_xticklabels(["torba", "VMAE\nöz-den.", "VMAE\nK400", "V-JEPA 2"], fontsize=7)
    ek.set_ylim(0, 1.05)
eks[0].set_ylabel("test doğruluğu", fontsize=8)
h_, l_ = eks[0].get_legend_handles_labels()
fig.legend(h_, l_, fontsize=7, loc="lower center", ncol=2)
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(CIKTI / "0035_yoklama.png", dpi=110)
plt.close(fig)

# ---------------------------------------------------------------- 8. V-JEPA 2
baslik("8. V-JEPA 2: bağlam-yalnız kodlayıcı, öngörücü, gizil L1 kaybı")
vj = VJEPA2Model.from_pretrained("facebook/vjepa2-vitl-fpc64-256").to(DEV).eval()
print(f"kodlayıcı {sum(p.numel() for p in vj.encoder.parameters()) / 1e6:.1f} M parametre ({vj.config.num_hidden_layers} blok, D={vj.config.hidden_size}); "
      f"öngörücü {sum(p.numel() for p in vj.predictor.parameters()) / 1e6:.1f} M ({vj.config.pred_num_hidden_layers} blok, D={vj.config.pred_hidden_size})")


def jepa_ileri(model, x, ctx_ids, tgt_ids):
    """Kodlayıcı yalnız bağlam jetonlarını görür; öngörücü hedef konumlar için gizil öznitelik üretir."""
    enc, P = model.encoder, model.predictor
    h = enc.embeddings(x)
    D = h.shape[-1]
    hc = torch.gather(h, 1, ctx_ids.unsqueeze(-1).expand(-1, -1, D))
    for layer in enc.layer:
        hc = layer(hc, ctx_ids)[0]
    hc = enc.layernorm(hc)
    emb, masks = P.embeddings(hc, [ctx_ids], [tgt_ids])
    sirala = torch.argsort(masks, dim=1)
    hh, pm = P.sort_tokens(emb, masks, sirala)
    for layer in P.layer:
        hh = layer(hh, pm)[0]
    hh = P.layernorm(hh)
    hh = P.unsort_tokens(hh, sirala)[:, ctx_ids.shape[1]:]
    return P.proj(hh), hc


xj = klipleri_tensore(ornek[:4], 256)
N_j = 2048
tum = torch.arange(N_j, device=DEV).unsqueeze(0).repeat(4, 1)
with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
    hf_o = vj(xj, skip_predictor=False)
    ben_p, ben_h = jepa_ileri(vj, xj, tum, tum)
print(f"tam bağlam: kendi sarmalayıcımız ile HF öngörücü çıktısı farkı (maks) {float((hf_o.predictor_output.last_hidden_state.float() - ben_p.float()).abs().max()):.2e}; "
      f"kodlayıcı farkı {float((hf_o.last_hidden_state.float() - ben_h.float()).abs().max()):.2e}")


def blok_maskesi(B, oran_hedef, gen, kare_sayisi=8, G=16):
    """V-JEPA tarzı uzamsal blok maskesi: dikdörtgen bloklar bütün zaman dilimlerinde maskeli. Döner (B, N) bool, True: maskeli."""
    m = torch.zeros(B, G, G, dtype=torch.bool)
    for b in range(B):
        while m[b].float().mean() < oran_hedef:
            alan = float(torch.empty(1).uniform_(0.15, 0.40, generator=gen))
            en_boy = float(torch.empty(1).uniform_(0.75, 1.5, generator=gen))
            h = max(2, min(G, round(math.sqrt(alan * G * G * en_boy))))
            w = max(2, min(G, round(math.sqrt(alan * G * G / en_boy))))
            y0 = int(torch.randint(0, G - h + 1, (1,), generator=gen))
            x0 = int(torch.randint(0, G - w + 1, (1,), generator=gen))
            m[b, y0:y0 + h, x0:x0 + w] = True
        k_xy = round(oran_hedef * G * G)
        fazla = int(m[b].sum()) - k_xy
        if fazla > 0:                                                 # eşit sayıda maskeli jeton için fazlayı rastgele aç
            ids = m[b].flatten().nonzero().flatten()
            sec = ids[torch.randperm(len(ids), generator=gen)[:fazla]]
            f = m[b].flatten().clone()
            f[sec] = False
            m[b] = f.view(G, G)
    return m.view(B, 1, G * G).expand(B, kare_sayisi, G * G).reshape(B, -1)


def jepa_deneyi(mask_fn, n_klip=24, bs=4):
    l1, l1_ort, l1_ham, l1_ort_ham, ham_sd = [], [], [], [], []
    for i in range(0, n_klip, bs):
        x = klipleri_tensore(ornek[i:i + bs] if i + bs <= len(ornek) else ornek[i:], 256)
        mk = mask_fn(x.shape[0]).to(DEV)
        n_m = int(mk[0].sum())
        tgt = mk.nonzero()[:, 1].view(x.shape[0], n_m)
        ctx = (~mk).nonzero()[:, 1].view(x.shape[0], -1)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            hedef_t = vj(x, skip_predictor=True).last_hidden_state.float()
            tah, hc = jepa_ileri(vj, x, ctx, tgt)
        D = hedef_t.shape[-1]
        ham_sd.append(float(hedef_t.std()))
        ham_hd = torch.gather(hedef_t, 1, tgt.unsqueeze(-1).expand(-1, -1, D))
        ham_taban = torch.gather(hedef_t, 1, ctx.unsqueeze(-1).expand(-1, -1, D)).mean(1, keepdim=True)
        l1_ham.append(float((tah.float() - ham_hd).abs().mean()))
        l1_ort_ham.append(float((ham_taban - ham_hd).abs().mean()))
        hedef_t = F.layer_norm(hedef_t, (D,))                       # hedef: afinsiz LayerNorm'dan geçmiş kodlayıcı çıktısı (birim varyans)
        hd = torch.gather(hedef_t, 1, tgt.unsqueeze(-1).expand(-1, -1, D))
        l1.append(float((tah.float() - hd).abs().mean()))
        taban = torch.gather(hedef_t, 1, ctx.unsqueeze(-1).expand(-1, -1, D)).mean(1, keepdim=True)
        l1_ort.append(float((taban - hd).abs().mean()))
    print(f"  (ham kodlayıcı çıktısının standart sapması {np.mean(ham_sd):.3f})")
    return float(np.mean(l1)), float(np.mean(l1_ort)), float(np.mean(l1_ham)), float(np.mean(l1_ort_ham))


gj = torch.Generator().manual_seed(0)
print("gizil L1 kaybı (24 test klibi; hedef = tam girdinin kodlayıcı çıktısı + afinsiz LayerNorm; bağlam-ortalaması tabanı yanda):")
for ad, fn in (("uzamsal blok, tüm zamanlarda, ~%60", lambda b: blok_maskesi(b, 0.6, gj)),
               ("rastgele jeton, %60", lambda b: rastgele_jeton_maskesi(b, N_j, 0.6, None, "cpu"))):
    l1, taban, l1h, tabanh = jepa_deneyi(fn)
    print(f"  {ad:38s} öngörücü L1 {l1:.4f}; bağlam-ortalaması L1 {taban:.4f}; oran {l1 / taban:.3f}; LayerNorm'suz hedefte {l1h:.4f} ve {tabanh:.4f}")


def rope_standart(x, poz):
    """Standart 1B RoPE: (2i, 2i+1) çifti aynı açıyla döner (Su ve ark.)."""
    D = x.shape[-1]
    omega = 1.0 / 10000 ** (torch.arange(D // 2, dtype=x.dtype) / (D / 2))
    aci = poz.unsqueeze(-1) * omega
    c, s_ = aci.cos(), aci.sin()
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack((x1 * c - x2 * s_, x1 * s_ + x2 * c), dim=-1).flatten(-2)


def rope_hf(x, poz):
    """HF düzeni: cos ve sin D/2 uzunluğunda üretilip art arda tekrarlanır; j. elemanın açısı omega[j mod D/2]."""
    D = x.shape[-1]
    omega = 1.0 / 10000 ** (torch.arange(D // 2, dtype=x.dtype) / (D / 2))
    aci = poz.unsqueeze(-1) * omega
    c, s_ = torch.cat([aci.cos()] * 2, dim=-1), torch.cat([aci.sin()] * 2, dim=-1)
    y1, y2 = x.unflatten(-1, (-1, 2)).unbind(dim=-1)
    y = torch.stack((-y2, y1), dim=-1).flatten(-2)
    return x * c + y * s_


from transformers.models.vjepa2.modeling_vjepa2 import rotate_queries_or_keys

xq = torch.randn(1, 2, 5, 64, dtype=torch.float64)
pz = torch.arange(5, dtype=torch.float64).view(1, 1, 5).expand(1, 2, 5)
print(f"HF düzeni: kendi rope_hf ile HF rotate_queries_or_keys farkı (maks) {float((rope_hf(xq, pz) - rotate_queries_or_keys(xq, pz)).abs().max()):.2e}")
D_h = 64
q_, k_ = torch.randn(D_h, dtype=torch.float64), torch.randn(D_h, dtype=torch.float64)


def rope_3b(x, t, h, w, f):
    d = 2 * ((D_h // 3) // 2)
    parcalar = [f(x[s:s + d], torch.tensor(float(p), dtype=torch.float64)) for s, p in zip((0, d, 2 * d), (t, h, w))]
    return torch.cat(parcalar + [x[3 * d:]])


d_ = 2 * ((D_h // 3) // 2)
print(f"3B bölme: baş boyutu {D_h} = 3 x {d_} (zaman, yükseklik, genişlik) + {D_h - 3 * d_} döndürülmeyen")
for ad_f, f in (("standart", rope_standart), ("HF düzeni", rope_hf)):
    sk1 = rope_3b(q_, 2, 5, 7, f) @ rope_3b(k_, 3, 9, 4, f)
    sk2 = rope_3b(q_, 12, 15, 20, f) @ rope_3b(k_, 13, 19, 17, f)
    sk3 = rope_3b(q_, 2, 5, 7, f) @ rope_3b(k_, 3, 9, 5, f)
    print(f"  {ad_f:10s}: skor {float(sk1):+.4f}; aynı göreli konum, (+10,+10,+13) ötelenmiş {float(sk2):+.4f} (fark {float((sk1 - sk2).abs()):.2e}); göreli konum değişince fark {float((sk1 - sk3).abs()):.3f}")
del vj
torch.cuda.empty_cache()

# ---------------------------------------------------------------- 9. oyuncak denemeler
baslik("9. Oyuncak denemeler: L1/L2, çöküş, CEM")
c_grid = np.linspace(-1, 11, 12001)
y_v, y_p = np.array([0.0, 10.0]), np.array([0.7, 0.3])
l2 = [(y_p * (y_v - c) ** 2).sum() for c in c_grid]
l1_ = [(y_p * np.abs(y_v - c)).sum() for c in c_grid]
print(f"hedef 0 (olasılık 0.7) ve 10 (0.3): L2 en iyi c = {c_grid[int(np.argmin(l2))]:.2f} (ortalama 3), L1 en iyi c = {c_grid[int(np.argmin(l1_))]:.2f} (medyan 0)")
print(f"  L2 en iyi kayıp {min(l2):.2f}; L1 en iyi kayıp {min(l1_):.2f}")


def cokus_denemesi(mod, adim=1500, tohum=0):
    g_ = torch.Generator().manual_seed(tohum)
    d_in, d_z = 8, 4
    A = torch.randn(d_in, d_in, generator=g_) / math.sqrt(d_in)
    E = nn.Linear(d_in, d_z, bias=False)
    P = nn.Linear(d_z, d_z, bias=False)
    Eh = nn.Linear(d_in, d_z, bias=False)
    Eh.load_state_dict(E.state_dict())
    opt = torch.optim.Adam(list(E.parameters()) + list(P.parameters()), lr=3e-3)
    for _ in range(adim):
        x = torch.randn(256, d_in, generator=g_)
        y = x @ A + 0.1 * torch.randn(256, d_in, generator=g_)             # ikinci görünüm
        if mod == "stop-gradient yok":
            hedef = E(y)
        elif mod == "stop-gradient (EMA'sız)":
            hedef = E(y).detach()
        else:
            with torch.no_grad():
                hedef = Eh(y)
        kayip = (P(E(x)) - hedef).abs().mean()
        opt.zero_grad()
        kayip.backward()
        opt.step()
        if mod == "stop-gradient + EMA":
            with torch.no_grad():
                for a, b in zip(Eh.parameters(), E.parameters()):
                    a.mul_(0.99).add_(b, alpha=0.01)
    with torch.no_grad():
        xs = torch.randn(2000, d_in, generator=g_)
        z = E(xs)
        return float(kayip), float(z.std(0).mean())


for mod in ("stop-gradient yok", "stop-gradient (EMA'sız)", "stop-gradient + EMA"):
    kay, sd = cokus_denemesi(mod)
    print(f"  {mod:26s} son L1 {kay:.4f}; öznitelik standart sapması (boyut ortalaması) {sd:.4f}")


tah_e = torch.tensor([[1., 2., 3.], [0., 1., 0.]])
hed_e = torch.tensor([[2., 2., 1.], [0., 3., 0.]])
print(f"elle örnek L1/L2: |fark| = {(tah_e - hed_e).abs().tolist()}; L1 ortalama {float((tah_e - hed_e).abs().mean()):.4f}; MSE {float(((tah_e - hed_e) ** 2).mean()):.4f}")
h_e = torch.tensor([[1., 0.], [0., 1.], [1., 1.]])
q_e = torch.tensor([1., 2.])
sk_e = h_e @ q_e / math.sqrt(2)
w_e = torch.softmax(sk_e, 0)
print(f"elle örnek dikkatli havuzlama: skorlar {[round(float(x), 4) for x in sk_e]}, ağırlıklar {[round(float(x), 4) for x in w_e]}, havuz {[round(float(x), 4) for x in (w_e @ h_e)]}; ortalama havuz {[round(float(x), 4) for x in h_e.mean(0)]}")
a_e = torch.tensor([0.2, -0.1, 0.05, 0.3, -0.3, 0.1])
E_e = (a_e - 0.15).abs()
el_e = E_e.argsort()[:3]
print(f"elle örnek CEM (tek boyut, hedef 0.15): enerji {[round(float(x), 2) for x in E_e]}; elit dizinler {sorted(el_e.tolist())}; yeni ortalama {float(a_e[el_e].mean()):.4f}, yeni std {float(a_e[el_e].std()):.4f}")


def l1_topu_izdusumu(a, r):
    n = a.abs().sum(-1, keepdim=True)
    return a * torch.clamp(r / n.clamp_min(1e-9), max=1.0)


def cem_planla(z0, zg, Bm, T, tohum, N=256, k=32, tur=6, r=0.075):
    g_ = torch.Generator().manual_seed(tohum)
    mu, sg = torch.zeros(T, Bm.shape[1]), torch.ones(T, Bm.shape[1])
    gecmis = []
    for _ in range(tur):
        a = l1_topu_izdusumu(mu + sg * torch.randn(N, T, Bm.shape[1], generator=g_), r)
        zT = z0 + (a @ Bm.T).sum(1)                                     # doğrusal gizil dünya: z_{k+1} = z_k + B a_k
        E = (zT - zg).abs().sum(1)                                      # L1 enerji, denklem (5)
        en = E.argsort()[:k]
        mu, sg = a[en].mean(0), a[en].std(0) + 1e-4
        gecmis.append(float(E[en].mean()))
    return mu, gecmis


gp = torch.Generator().manual_seed(3)
Bm = torch.randn(6, 3, generator=gp)
z0 = torch.randn(6, generator=gp)
a_dogru = l1_topu_izdusumu(torch.randn(4, 3, generator=gp), 0.075)
zg = z0 + (a_dogru @ Bm.T).sum(0)
mu, gec = cem_planla(z0, zg, Bm, 4, 0)
print(f"CEM (gizil boyut 6, eylem 3, ufuk 4, N 256, k 32, tur 6, L1 topu r=0.075):")
print(f"  başlangıç enerjisi (eylemsiz) {float((z0 - zg).abs().sum()):.4f}")
print("  tur başına elit ortalama enerji:", [round(e, 4) for e in gec])
mu_proj = l1_topu_izdusumu(mu, 0.075)
print(f"  planın enerjisi {float((z0 + (mu_proj @ Bm.T).sum(0) - zg).abs().sum()):.4f}; gerçek eylem dizisinin enerjisi 0")
print(f"  eylem toplamı (plan) {[round(float(x), 4) for x in mu_proj.sum(0)]}; gerçek eylem toplamı {[round(float(x), 4) for x in a_dogru.sum(0)]} (z yalnız toplama bağlı)")

# ---------------------------------------------------------------- 10. gecikme
baslik("10. Gerçek zamanlı: klip uzunluğu ve gecikme")
vj = VJEPA2Model.from_pretrained("facebook/vjepa2-vitl-fpc64-256").to(DEV).eval()
vm = VideoMAEModel.from_pretrained("MCG-NJU/videomae-base").to(DEV).eval()


def olc(fn, x, n=15):
    for _ in range(2):
        fn(x)
    torch.cuda.synchronize()
    ts = []
    for _ in range(n):
        t = time.perf_counter()
        fn(x)
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t)
    return float(np.median(ts))


def ileri_j(x):
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        return vj(x, skip_predictor=True).last_hidden_state


def ileri_v(x):
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        return vm(x).last_hidden_state


print(f"{'model':16s} {'kare':>5s} {'jeton':>6s} {'FLOP formül':>12s} {'FLOP ölçülen':>13s} {'ms':>8s}  pencere(sn, 30fps, adım 2)  karar gecikmesi")
gec_tablo = []
for T in (8, 16, 32, 64):
    x = torch.randn(1, T, 3, 256, 256, device=DEV)
    n = (T // 2) * 256
    form = 24 * vit_blok_flop(n, 1024) + 2 * n * 3 * 2 * 16 * 16 * 1024
    with FlopCounterMode(display=False) as fc:
        ileri_j(x)
    ms = olc(ileri_j, x) * 1000
    pencere = T * 2 / 30
    gec_tablo.append((T, n, form, fc.get_total_flops(), ms, pencere))
    print(f"{'V-JEPA 2 ViT-L':16s} {T:5d} {n:6d} {form / 1e9:10.1f} G {fc.get_total_flops() / 1e9:11.1f} G {ms:8.1f}  {pencere:6.2f} {pencere + ms / 1000:19.2f}")
x = torch.randn(1, 16, 3, 224, 224, device=DEV)
with FlopCounterMode(display=False) as fc:
    ileri_v(x)
form_v = 12 * vit_blok_flop(1568, 768) + 2 * 1568 * 3 * 2 * 16 * 16 * 768
ms_v = olc(ileri_v, x) * 1000
print(f"{'VideoMAE ViT-B':16s} {16:5d} {1568:6d} {form_v / 1e9:10.1f} G {fc.get_total_flops() / 1e9:11.1f} G {ms_v:8.1f}  {16 * 2 / 30:6.2f} {16 * 2 / 30 + ms_v / 1000:19.2f}")
print(f"FLOP oranı 64 kare / 16 kare (formül): {gec_tablo[3][2] / gec_tablo[1][2]:.2f}; ölçülen süre oranı {gec_tablo[3][4] / gec_tablo[1][4]:.2f}")
print(f"tepe GPU belleği {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
fig, ek = plt.subplots(1, 2, figsize=(8.6, 3.1))
Ts = [g[0] for g in gec_tablo]
ek[0].plot(Ts, [g[2] / 1e9 for g in gec_tablo], "o-", label="formül")
ek[0].plot(Ts, [g[3] / 1e9 for g in gec_tablo], "s--", label="ölçülen")
ek[0].set_xlabel("kare sayısı", fontsize=8)
ek[0].set_ylabel("GFLOP", fontsize=8)
ek[0].legend(fontsize=7)
ek[1].plot(Ts, [g[4] for g in gec_tablo], "o-", label="hesap (ms)")
ek[1].plot(Ts, [g[5] * 1000 for g in gec_tablo], "s--", label="pencere süresi (ms)")
ek[1].set_xlabel("kare sayısı", fontsize=8)
ek[1].legend(fontsize=7)
fig.tight_layout()
fig.savefig(CIKTI / "0035_gecikme.png", dpi=110)
plt.close(fig)
print(f"\ntoplam süre {time.time() - t_bas:.0f} sn")
