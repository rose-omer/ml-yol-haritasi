"""Ders 0008 — Öz-dikkat ve Vision Transformer.

Bölümler:
  1. Elle örnek: 3 belirteç, d_k = 4; Q, K, V, skor, softmax, çıkış; F.scaled_dot_product_attention ile
  2. Tek başlı ve çok başlı dikkat sıfırdan: sdpa ve nn.MultiheadAttention ile; başların birleşimi;
     çapraz dikkat; sıra değişimine eşdeğişkenlik; sqrt(d_k) ölçeğinin sayısal etkisi
  3. Maliyet: FLOP formülü 24ND^2 + 4N^2D ile FlopCounterMode; GPU'da N x N matrisin belleği (sdpa ile)
  4. Yama gömme: düzleştir + doğrusal katman = 16x16 adım 16 evrişim; öteleme denetimi
  5. ViT-Tiny sıfırdan: parametre dökümü, 12D^2 + 13D formülü, timm ile sayı ve çıktı karşılaştırması
  6. Konum gömmesi 2B ara değerleme: 14x14 -> 24x24, timm ile; 384 piksel çıkarım
  7. Dikkat haritası ve ortalama dikkat mesafesi (PNG)
  8. DeiT damıtma belirteci: parametre farkı ve çıkarımda iki başlığın ortalaması
  9. Kayıt belirteçleri: DINOv2 ViT-B/14 kayıtsız ve 4 kayıtlı; aykırı norm ve CLS dikkati (PNG)
GPU bölümleri gpu_calistir.py ile çalışır. Tohum sabit. Ağırlıklar asama-5/agirlik/hf altına iner.
"""
import os
import statistics
import warnings
from pathlib import Path

KOK = Path(__file__).resolve().parents[1]                       # asama-5
os.environ.setdefault("HF_HOME", str(KOK / "agirlik" / "hf"))  # ağırlık önbelleği git dışında
warnings.filterwarnings("ignore")                               # Windows symlink uyarısı

import cv2
import matplotlib
matplotlib.use("Agg")                                           # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.data import ImageNetInfo
from timm.layers import resample_abs_pos_embed
from torch.utils.flop_counter import FlopCounterMode

CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
GORUNTU = KOK.parent / "asama-4" / "veri" / "opencv"
torch.manual_seed(0)
torch.backends.cudnn.allow_tf32 = False                         # GPU'da tam float32 evrişim
torch.backends.cuda.matmul.allow_tf32 = False
torch.set_printoptions(precision=4, sci_mode=False)


def say(model):
    """Modeldeki öğrenilen parametre sayısı."""
    return sum(p.numel() for p in model.parameters())


def maks_fark(a, b):
    """İki tensörün en büyük mutlak farkı (float)."""
    return (a - b).abs().max().item()


def goruntu_yukle(ad, S, mean, std):
    """BGR dosyayı oku, ortadan kare kırp, S x S'ye küçült, normalleştir; (1,3,S,S) ve RGB uint8 döndür."""
    img = cv2.imread(str(GORUNTU / ad))[:, :, ::-1]             # BGR -> RGB
    h, w = img.shape[:2]
    m = min(h, w)
    y0, x0 = (h - m) // 2, (w - m) // 2
    img = img[y0:y0 + m, x0:x0 + m]                             # orta kare
    img = cv2.resize(img, (S, S), interpolation=cv2.INTER_AREA)
    x = (img.astype(np.float32) / 255 - np.array(mean, np.float32)) / np.array(std, np.float32)
    return torch.from_numpy(x).permute(2, 0, 1)[None].contiguous(), img


# ---------------------------------------------------------------------------
# 1. Elle örnek
# ---------------------------------------------------------------------------
print("=== 1. Elle örnek: 3 belirteç, D = 2, d_k = 4, d_v = 2 ===")
X = torch.tensor([[1., 0.], [0., 1.], [1., 1.]], dtype=torch.float64)       # (N=3, D=2)
W_Q = torch.tensor([[1., 0., 1., 0.], [0., 1., 0., 1.]], dtype=torch.float64)  # (D, d_k)
W_K = torch.tensor([[2., 0., 0., 0.], [0., 0., 0., 2.]], dtype=torch.float64)  # (D, d_k)
W_V = torch.tensor([[1., 0.], [0., 2.]], dtype=torch.float64)                  # (D, d_v)
Q, K, V = X @ W_Q, X @ W_K, X @ W_V
print("Q =\n", Q.numpy(), "\nK =\n", K.numpy(), "\nV =\n", V.numpy())
S_ham = Q @ K.T                                                 # (3,3) iç çarpımlar
S = S_ham / (Q.shape[-1] ** 0.5)                                # sqrt(4) = 2'ye böl
A = torch.softmax(S, dim=-1)                                    # satır başına softmax
O = A @ V
print("QK^T =\n", S_ham.numpy(), "\nS = QK^T / 2 =\n", S.numpy())
print("A = softmax(S) (satır toplamları", A.sum(-1).numpy(), ") =\n", A.numpy().round(5))
print("O = A V =\n", O.numpy().round(5))
O_sdpa = F.scaled_dot_product_attention(Q[None], K[None], V[None])[0]
print(f"sdpa ile en büyük fark: {maks_fark(O, O_sdpa):.2e}")
A_olceksiz = torch.softmax(S_ham, dim=-1)
print("ölçeksiz 3. satır:", A_olceksiz[2].numpy().round(5), " ölçekli 3. satır:", A[2].numpy().round(5))


# ---------------------------------------------------------------------------
# 2. Tek başlı ve çok başlı dikkat sıfırdan
# ---------------------------------------------------------------------------
def dikkat(q, k, v, maske=None):
    """Ölçekli iç çarpım dikkati. q: (..., Nq, d_k), k: (..., Nk, d_k), v: (..., Nk, d_v).
    maske: True olan konumlar -inf alır (dikkat edilmez). Çıkış ve dikkat ağırlıkları döner."""
    s = q @ k.transpose(-2, -1) / (q.shape[-1] ** 0.5)        # (..., Nq, Nk)
    if maske is not None:
        s = s.masked_fill(maske, float("-inf"))
    a = s.softmax(dim=-1)                                       # son eksen anahtarlar: satır toplamı 1
    return a @ v, a                                             # (..., Nq, d_v)


class Dikkat(nn.Module):
    """Çok başlı öz-dikkat. Adlar timm Attention ile aynı (qkv, proj): ağırlıklar doğrudan yüklenir."""
    def __init__(self, D, h):
        super().__init__()
        assert D % h == 0
        self.h, self.dh = h, D // h
        self.qkv = nn.Linear(D, 3 * D)                          # W_Q, W_K, W_V yan yana: (3D, D)
        self.proj = nn.Linear(D, D)                             # W_O

    def forward(self, x, kv=None, agirlik_don=False):
        """x: (B, Nq, D). kv verilirse anahtar ve değer kv'den gelir (çapraz dikkat)."""
        B, Nq, D = x.shape
        if kv is None:                                          # öz-dikkat: üçü de x'ten
            q, k, v = self.qkv(x).reshape(B, Nq, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        else:                                                   # çapraz dikkat: q x'ten, k ve v kv'den
            Wq, Wk, Wv = self.qkv.weight.chunk(3, 0)
            bq, bk, bv = self.qkv.bias.chunk(3, 0)
            Nk = kv.shape[1]
            q = F.linear(x, Wq, bq).reshape(B, Nq, self.h, self.dh).transpose(1, 2)
            k = F.linear(kv, Wk, bk).reshape(B, Nk, self.h, self.dh).transpose(1, 2)
            v = F.linear(kv, Wv, bv).reshape(B, Nk, self.h, self.dh).transpose(1, 2)
        o, a = dikkat(q, k, v)                                  # (B, h, Nq, dh), (B, h, Nq, Nk)
        o = o.transpose(1, 2).reshape(B, Nq, D)                 # başları birleştir (concat)
        o = self.proj(o)
        return (o, a) if agirlik_don else o


print("\n=== 2. Tek başlı ve çok başlı dikkat sıfırdan (float32, CPU) ===")
torch.manual_seed(0)
q, k, v = torch.randn(3, 2, 3, 197, 64).unbind(0)               # (B=2, h=3, N=197, d=64)
o_ben, _ = dikkat(q, k, v)
o_sdpa = F.scaled_dot_product_attention(q, k, v)
print(f"tek baş (h eksenli) dikkat vs sdpa: en büyük fark {maks_fark(o_ben, o_sdpa):.2e}  eşik 1e-5  "
      f"{'GEÇTİ' if maks_fark(o_ben, o_sdpa) < 1e-5 else 'KALDI'}")
maske = torch.ones(197, 197, dtype=torch.bool).triu(1)          # nedensel maske: geleceğe bakma
o_m, _ = dikkat(q, k, v, maske)
o_ms = F.scaled_dot_product_attention(q, k, v, is_causal=True)
print(f"nedensel maskeli dikkat vs sdpa(is_causal=True): {maks_fark(o_m, o_ms):.2e}")

D, h = 192, 3
benim = Dikkat(D, h)
torch_mha = nn.MultiheadAttention(D, h, batch_first=True)
with torch.no_grad():                                           # aynı ağırlıklar: in_proj = [W_Q; W_K; W_V]
    torch_mha.in_proj_weight.copy_(benim.qkv.weight)
    torch_mha.in_proj_bias.copy_(benim.qkv.bias)
    torch_mha.out_proj.weight.copy_(benim.proj.weight)
    torch_mha.out_proj.bias.copy_(benim.proj.bias)
x = torch.randn(2, 197, D)
with torch.no_grad():
    o1, a1 = benim(x, agirlik_don=True)
    o2, a2 = torch_mha(x, x, x, need_weights=True, average_attn_weights=False)
print(f"çok başlı (D=192, h=3) vs nn.MultiheadAttention: çıkış farkı {maks_fark(o1, o2):.2e}, "
      f"ağırlık farkı {maks_fark(a1, a2):.2e}  eşik 1e-5")
print("şekiller: qkv ağırlığı", tuple(benim.qkv.weight.shape), "dikkat ağırlığı", tuple(a1.shape),
      "çıkış", tuple(o1.shape))

# Başların birleşimi: concat(head_1..head_h) W_O^T = sum_i head_i W_O[:, dilim_i]^T
with torch.no_grad():
    qq, kk, vv = benim.qkv(x).reshape(2, 197, 3, h, D // h).permute(2, 0, 3, 1, 4)
    basl, _ = dikkat(qq, kk, vv)                                # (2, 3, 197, 64)
    birlesik = basl.transpose(1, 2).reshape(2, 197, D) @ benim.proj.weight.T
    toplam = sum(basl[:, i] @ benim.proj.weight[:, i * 64:(i + 1) * 64].T for i in range(h))
print(f"concat sonra W_O  vs  baş başına W_O dilimi toplamı: {maks_fark(birlesik, toplam):.2e}")

# Çapraz dikkat: sorgu başka diziden
torch.manual_seed(1)
sorgu = torch.randn(2, 5, D)                                    # 5 sorgu (DETR'deki nesne sorguları gibi)
bellek = torch.randn(2, 7, D)                                   # 7 belirteçlik kodlayıcı çıkışı
with torch.no_grad():
    c1, ca = benim(sorgu, kv=bellek, agirlik_don=True)
    c2, _ = torch_mha(sorgu, bellek, bellek)
print(f"çapraz dikkat (Nq=5, Nk=7) vs nn.MultiheadAttention: {maks_fark(c1, c2):.2e}; "
      f"ağırlık şekli {tuple(ca.shape)}, çıkış şekli {tuple(c1.shape)}")

# Sıra değişimine eşdeğişkenlik: konum bilgisi yoksa girdiyi karıştırmak çıkışı aynı biçimde karıştırır
perm = torch.randperm(197)
with torch.no_grad():
    fark_perm = maks_fark(benim(x[:, perm]), benim(x)[:, perm])
print(f"f(P x) - P f(x): {fark_perm:.2e}  (eşdeğişken)")

# sqrt(d_k): bağımsız N(0,1) bileşenlerde q.k varyansı d_k
torch.manual_seed(2)
dk = 64
qv, kv_ = torch.randn(2, 100000, dk).unbind(0)
ic = (qv * kv_).sum(-1)
print(f"d_k = {dk}: Var(q.k) = {ic.var().item():.2f}, Var(q.k / sqrt(d_k)) = {(ic / dk ** 0.5).var().item():.3f}")
qs = torch.randn(200, 197, dk)                                  # 200 kez 197 sorgu
ks = torch.randn(197, dk)                                       # 197 anahtar
s_ham = qs @ ks.T                                               # (200, 197, 197) ölçeksiz skor
en_buyuk_ham = s_ham.softmax(-1).amax(-1).mean().item()
en_buyuk_olc = (s_ham / dk ** 0.5).softmax(-1).amax(-1).mean().item()
print(f"N = 197 rastgele belirteçte satırın en büyük softmax ağırlığı (ortalama): ölçeksiz {en_buyuk_ham:.3f}, "
      f"ölçekli {en_buyuk_olc:.3f}, düzgün dağılım 1/197 = {1 / 197:.4f}")


# ---------------------------------------------------------------------------
# 5'ten önce gerekli: ViT-Tiny sıfırdan (3. bölüm FLOP sayımında kullanılır)
# ---------------------------------------------------------------------------
class Mlp(nn.Module):
    """Belirteç başına iki katmanlı ağ: D -> oran*D -> D, arada GELU."""
    def __init__(self, D, oran=4):
        super().__init__()
        self.fc1 = nn.Linear(D, oran * D)
        self.act = nn.GELU()                                    # tam GELU (erf), timm ile aynı
        self.fc2 = nn.Linear(oran * D, D)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class Blok(nn.Module):
    """Ön-normalizasyonlu kodlayıcı bloğu (ViT denklem 2-3)."""
    def __init__(self, D, h, oran=4):
        super().__init__()
        self.norm1 = nn.LayerNorm(D, eps=1e-6)
        self.attn = Dikkat(D, h)
        self.norm2 = nn.LayerNorm(D, eps=1e-6)
        self.mlp = Mlp(D, oran)

    def forward(self, z, kayit=None):
        y, a = self.attn(self.norm1(z), agirlik_don=True)      # z' = MSA(LN(z)) + z
        z = z + y
        z = z + self.mlp(self.norm2(z))                         # z = MLP(LN(z')) + z'
        if kayit is not None:
            kayit.append(a)
        return z


class PatchEmbed(nn.Module):
    """Yama gömme: P x P adım P evrişim (yama başına doğrusal izdüşüm ile eşdeğer, 4. bölüm)."""
    def __init__(self, P, C, D):
        super().__init__()
        self.proj = nn.Conv2d(C, D, kernel_size=P, stride=P)

    def forward(self, x):
        return self.proj(x).flatten(2).transpose(1, 2)          # (B,D,H/P,W/P) -> (B,N,D)


class ViT(nn.Module):
    """Vision Transformer (ViT denklem 1-4). Adlar timm VisionTransformer ile aynı."""
    def __init__(self, img=224, P=16, C=3, D=192, M=12, h=3, oran=4, sinif=1000):
        super().__init__()
        self.P, self.izgara = P, img // P
        N = self.izgara ** 2
        self.patch_embed = PatchEmbed(P, C, D)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, D))
        self.pos_embed = nn.Parameter(torch.randn(1, N + 1, D) * 0.02)
        self.blocks = nn.ModuleList([Blok(D, h, oran) for _ in range(M)])
        self.norm = nn.LayerNorm(D, eps=1e-6)
        self.head = nn.Linear(D, sinif)

    def forward(self, x, kayit=None):
        z = self.patch_embed(x)                                 # (B, N, D)
        cls = self.cls_token.expand(z.shape[0], -1, -1)         # (B, 1, D)
        z = torch.cat([cls, z], dim=1) + self.pos_embed         # z_0 (denklem 1)
        for blok in self.blocks:
            z = blok(z, kayit)
        z = self.norm(z)                                        # y = LN(z_M^0) (denklem 4)
        return self.head(z[:, 0])                               # sınıf belirtecinden logit


def konum_ara_deger(pos, yeni, eski, onek=1):
    """Öğrenilen konum gömmesini (1, onek + eski^2, D) -> (1, onek + yeni^2, D) bicubic ara değerleme."""
    pre, izg = pos[:, :onek], pos[:, onek:]                     # CLS konumu ayrı; ızgara kısmı
    D = pos.shape[-1]
    izg = izg.reshape(1, eski, eski, D).permute(0, 3, 1, 2)     # (1, D, eski, eski): 2B harita
    izg = F.interpolate(izg, size=(yeni, yeni), mode="bicubic", align_corners=False, antialias=True)
    izg = izg.permute(0, 2, 3, 1).reshape(1, yeni * yeni, D)
    return torch.cat([pre, izg], dim=1)


# ---------------------------------------------------------------------------
# 3. Maliyet
# ---------------------------------------------------------------------------
print("\n=== 3. Maliyet: FLOP formülü ve N x N belleği ===")


def vit_flop(N, D, M, P=16, C=3, sinif=1000):
    """Matris çarpımı FLOP'u (1 çarpma-toplama = 2 FLOP). Blok: 24ND^2 + 4N^2D."""
    blok = 24 * N * D * D + 4 * N * N * D
    yama = 2 * (N - 1) * (C * P * P) * D
    return M * blok + yama + 2 * D * sinif, M * 4 * N * N * D


for S in (224, 384):
    model = ViT(img=S).eval()
    N = (S // 16) ** 2 + 1
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        model(torch.zeros(1, 3, S, S))
    olcum = fc.get_total_flops()
    formul, karesel = vit_flop(N, 192, 12)
    print(f"ViT-Tiny {S}x{S}: N = {N}, FlopCounterMode {olcum:,} FLOP, formül {formul:,} FLOP, "
          f"fark {olcum - formul}; N^2 teriminin payı {karesel / formul:.3f}, N/(6D+N) = {N / (6 * 192 + N):.3f}")

cozunurluk = [224, 448, 672, 896, 1120, 1344, 1792]
bellek_saf, bellek_sdpa, sure_saf, sure_sdpa, Nler = [], [], [], [], []
if torch.cuda.is_available():
    dev = torch.device("cuda")
    print("GPU:", torch.cuda.get_device_name(0), "| B = 1, h = 3, d = 64, float16")

    def olc(fn, q, k, v):
        with torch.no_grad():
            fn(q, k, v)                                         # ısınma: cuBLAS çalışma alanı tabana girsin
        torch.cuda.synchronize()
        taban = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():
            fn(q, k, v)
        torch.cuda.synchronize()
        tepe = torch.cuda.max_memory_allocated() - taban        # q, k, v dışındaki ek bellek
        sureler = []
        for _ in range(10):
            b, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            b.record()
            with torch.no_grad():
                fn(q, k, v)
            e.record()
            torch.cuda.synchronize()
            sureler.append(b.elapsed_time(e))
        return tepe / 2**20, statistics.median(sureler)

    for S in cozunurluk:
        N = (S // 16) ** 2 + 1
        torch.manual_seed(0)
        q, k, v = torch.randn(3, 1, 3, N, 64, device=dev, dtype=torch.float16).unbind(0)
        m1, t1 = olc(lambda a, b, c: dikkat(a, b, c)[0], q, k, v)
        m2, t2 = olc(F.scaled_dot_product_attention, q, k, v)
        Nler.append(N); bellek_saf.append(m1); bellek_sdpa.append(m2); sure_saf.append(t1); sure_sdpa.append(t2)
        teorik = 3 * N * N * 2 / 2**20                          # tek h x N x N float16 matris
        print(f"{S:5d} px  N = {N:5d}  saf: {m1:8.1f} MB {t1:7.3f} ms  |  sdpa: {m2:6.1f} MB {t2:6.3f} ms  |"
              f"  bir N x N matris {teorik:7.1f} MB")
        del q, k, v
        torch.cuda.empty_cache()
    egim = np.polyfit(np.log(Nler[-3:]), np.log(bellek_saf[-3:]), 1)[0]
    sabit = bellek_saf[0]                                       # N = 197'de ölçülen, N'den bağımsız pay
    egim2 = np.polyfit(np.log(Nler[1:]), np.log(np.array(bellek_saf[1:]) - sabit), 1)[0]
    print(f"saf dikkat belleğinin log-log eğimi: son üç nokta {egim:.2f}; "
          f"N=197'deki {sabit:.1f} MB sabit pay çıkarılınca (N >= 785) {egim2:.2f}  (beklenen 2)")
    print(f"1792 px: saf bellek / bir N x N matris = {bellek_saf[-1] / (3 * Nler[-1] ** 2 * 2 / 2**20):.2f}")

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ax[0].loglog(Nler, bellek_saf, "o-", label="saf: softmax(QK^T/sqrt(d))V")
    ax[0].loglog(Nler, bellek_sdpa, "s-", label="F.scaled_dot_product_attention")
    ax[0].loglog(Nler, [3 * n * n * 2 / 2**20 for n in Nler], "k--", lw=1, label="bir h x N x N matris (float16)")
    ax[0].set_xlabel("belirteç sayısı N"); ax[0].set_ylabel("ek tepe bellek (MB)")
    ax[0].set_title("Tek dikkat katmanı, h=3, d=64"); ax[0].legend(fontsize=8); ax[0].grid(True, which="both", alpha=.3)
    for S in cozunurluk:
        N = (S // 16) ** 2 + 1
        ax[0].annotate(f"{S}px", (N, bellek_saf[cozunurluk.index(S)]), fontsize=7, xytext=(3, -10),
                       textcoords="offset points")
    Sler = np.arange(64, 2049, 16)
    for Dm, ad in ((192, "ViT-Ti (D=192)"), (384, "ViT-S (D=384)"), (768, "ViT-B (D=768)")):
        Nn = (Sler // 16) ** 2 + 1
        ax[1].plot(Sler, Nn / (6 * Dm + Nn), label=ad)
    ax[1].axhline(0.5, color="k", lw=.8, ls=":")
    ax[1].set_xlabel("görüntü kenarı (piksel), P = 16"); ax[1].set_ylabel("N^2 terimin FLOP payı  N/(6D+N)")
    ax[1].set_title("Bloğun karesel kısmının payı"); ax[1].legend(fontsize=8); ax[1].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(CIKTI / "0008_maliyet.png", dpi=130); plt.close(fig)
else:
    print("CUDA yok: bellek ölçümü atlandı")


# ---------------------------------------------------------------------------
# 4. Yama gömme = evrişim
# ---------------------------------------------------------------------------
print("\n=== 4. Yama gömme: düzleştir + doğrusal = 16x16 adım 16 evrişim ===")
x_img, rgb = goruntu_yukle("messi5.jpg", 224, (0.5,) * 3, (0.5,) * 3)
pe = PatchEmbed(16, 3, 192)
B, C, H, W = x_img.shape
yamalar = x_img.reshape(B, C, H // 16, 16, W // 16, 16)          # (B, C, i, a, j, b)
yamalar = yamalar.permute(0, 2, 4, 1, 3, 5).reshape(B, (H // 16) * (W // 16), C * 16 * 16)  # (B, N, C*P*P)
E = pe.proj.weight.reshape(192, -1)                             # (D, C*P*P): aynı (c, a, b) sırası
with torch.no_grad():
    z_lin = yamalar @ E.T + pe.proj.bias                        # x_p E (denklem 1), satır vektörü
    z_conv = pe(x_img)
print("yama matrisi", tuple(yamalar.shape), "E", tuple(E.T.shape), "çıkış", tuple(z_conv.shape))
print(f"doğrusal yol vs Conv2d(3,192,16,stride=16): en büyük fark {maks_fark(z_lin, z_conv):.2e}  eşik 1e-4")
# Öteleme: 16 piksellik döngüsel kaydırma yamaları yalnız yer değiştirir; 8 piksel değiştirmez
with torch.no_grad():
    z0 = pe(x_img).reshape(1, 14, 14, 192)
    z16 = pe(torch.roll(x_img, 16, dims=3)).reshape(1, 14, 14, 192)
    z8 = pe(torch.roll(x_img, 8, dims=3)).reshape(1, 14, 14, 192)
    pos = torch.randn(1, 14, 14, 192) * 0.02                    # rastgele konum gömmesi
    p0, p16 = z0 + pos, z16 + pos                               # konum gömmesi eklenmiş hâller
print(f"16 px kaydırma: yama belirteçleri bir sütun kayar, fark {maks_fark(z16, torch.roll(z0, 1, dims=2)):.2e}")
print(f" 8 px kaydırma: göreli fark {((z8 - torch.roll(z0, 1, dims=2)).norm() / z0.norm()).item():.3f} "
      f"(ve kaydırmasız hâle göre {((z8 - z0).norm() / z0.norm()).item():.3f})")
print(f"16 px kaydırma + konum gömmesi: göreli fark "
      f"{((p16 - torch.roll(p0, 1, dims=2)).norm() / p0.norm()).item():.4f} (artık eşdeğişken değil)")


# ---------------------------------------------------------------------------
# 5. ViT-Tiny sıfırdan: parametreler ve timm karşılaştırması
# ---------------------------------------------------------------------------
print("\n=== 5. ViT-Tiny sıfırdan ===")
torch.manual_seed(0)
vit = ViT().eval()
Dm = 192
parcalar = {
    "patch_embed (3*16*16*D + D)": say(vit.patch_embed),
    "cls_token (D)": vit.cls_token.numel(),
    "pos_embed ((N+1)*D)": vit.pos_embed.numel(),
    "12 blok (12 * (12D^2 + 13D))": say(vit.blocks),
    "norm (2D)": say(vit.norm),
    "head (1000D + 1000)": say(vit.head),
}
for ad, n in parcalar.items():
    print(f"  {ad:32s} {n:>10,}")
blok_formul = 12 * Dm**2 + 13 * Dm
print(f"  tek blok: ölçülen {say(vit.blocks[0]):,}, formül 12D^2+13D = {blok_formul:,}")
for ad, p in vit.blocks[0].named_parameters():
    print(f"    {ad:20s} {str(tuple(p.shape)):12s} {p.numel():>8,}")
t_vit = timm.create_model("vit_tiny_patch16_224", pretrained=False)
print(f"toplam: benim {say(vit):,}  timm vit_tiny_patch16_224 {say(t_vit):,}  "
      f"{'AYNI' if say(vit) == say(t_vit) else 'FARKLI'}")

# timm'in önceden eğitilmiş ağırlıkları benim modelime aynen yüklenir (adlar aynı)
t_vit = timm.create_model("vit_tiny_patch16_224.augreg_in21k_ft_in1k", pretrained=True).eval()
eksik = vit.load_state_dict(t_vit.state_dict(), strict=True)
print("load_state_dict(strict=True):", eksik)
cfg = t_vit.pretrained_cfg
etiket = ImageNetInfo()
with torch.no_grad():
    l_ben = vit(x_img)
    l_timm = t_vit(x_img)
print(f"logit farkı (benim vs timm, 224): {maks_fark(l_ben, l_timm):.2e}  eşik 1e-4  "
      f"{'GEÇTİ' if maks_fark(l_ben, l_timm) < 1e-4 else 'KALDI'}")
olas = l_ben.softmax(-1)[0]
for p_, i in zip(*olas.topk(3)):
    print(f"  {etiket.index_to_description(i.item()):30s} {p_.item():.3f}")


# ---------------------------------------------------------------------------
# 6. Konum gömmesi 2B ara değerleme
# ---------------------------------------------------------------------------
print("\n=== 6. Konum gömmesi: 14x14 -> 24x24 (384 piksel) ===")
with torch.no_grad():
    pos384 = konum_ara_deger(vit.pos_embed, 24, 14)
    pos384_timm = resample_abs_pos_embed(vit.pos_embed, new_size=[24, 24], old_size=[14, 14], num_prefix_tokens=1)
print("eski", tuple(vit.pos_embed.shape), "yeni", tuple(pos384.shape),
      f"timm resample_abs_pos_embed ile fark {maks_fark(pos384, pos384_timm):.2e}")
vit384 = ViT(img=384).eval()
sd = vit.state_dict()
sd["pos_embed"] = pos384
vit384.load_state_dict(sd)
t384 = timm.create_model("vit_tiny_patch16_224.augreg_in21k_ft_in1k", pretrained=True, img_size=384).eval()
x384, _ = goruntu_yukle("messi5.jpg", 384, (0.5,) * 3, (0.5,) * 3)
with torch.no_grad():
    l384 = vit384(x384)
    l384_t = t384(x384)
print(f"384 px: benim vs timm(img_size=384) logit farkı {maks_fark(l384, l384_t):.2e}")
olas = l384.softmax(-1)[0]
for p_, i in zip(*olas.topk(3)):
    print(f"  {etiket.index_to_description(i.item()):30s} {p_.item():.3f}")
# Öğrenilen konum gömmelerinin kosinüs benzerliği (ViT Şekil 7 orta)
with torch.no_grad():
    pe_iz = F.normalize(vit.pos_embed[0, 1:], dim=-1)           # (196, D)
    kos = (pe_iz @ pe_iz.T).reshape(14, 14, 14, 14)
komsu = kos[7, 7, 7, 8].item(); uzak = kos[7, 7, 0, 0].item()
print(f"kosinüs benzerliği: (7,7)-(7,8) komşu {komsu:.3f}, (7,7)-(0,0) uzak {uzak:.3f}")
fig, ax = plt.subplots(1, 4, figsize=(12, 3.2))
for a_, (r, c) in zip(ax, [(0, 0), (3, 10), (7, 7), (13, 4)]):
    im = a_.imshow(kos[r, c].numpy(), cmap="viridis", vmin=-1, vmax=1)
    a_.plot(c, r, "r+", ms=10); a_.set_title(f"yama ({r},{c}) ile benzerlik", fontsize=9)
    a_.set_xticks([]); a_.set_yticks([])
fig.colorbar(im, ax=ax, shrink=.8)
fig.savefig(CIKTI / "0008_konum_benzerlik.png", dpi=130, bbox_inches="tight"); plt.close(fig)


# ---------------------------------------------------------------------------
# 7. Dikkat haritası ve dikkat mesafesi
# ---------------------------------------------------------------------------
print("\n=== 7. Dikkat haritası (son katman, CLS -> yamalar) ve dikkat mesafesi ===")
kayit = []
with torch.no_grad():
    vit(x_img, kayit)
A_son = kayit[-1][0]                                            # (h=3, 197, 197)
print("katman sayısı", len(kayit), "son katman dikkat şekli", tuple(A_son.shape),
      "satır toplamı aralığı", f"{A_son.sum(-1).min().item():.6f}..{A_son.sum(-1).max().item():.6f}")
cls_yama = A_son[:, 0, 1:]                                      # (3, 196)
print("CLS'in kendine verdiği ağırlık (baş başına):", A_son[:, 0, 0].numpy().round(3),
      " yamalara toplam:", cls_yama.sum(-1).numpy().round(3))
kose = cls_yama.reshape(3, 14, 14)[:, [0, 0, 13, 13], [0, 13, 0, 13]].sum(-1)
print("CLS'in 4 köşe yamasına verdiği toplam ağırlık (baş başına):", kose.numpy().round(3),
      f" düzgün dağılımda 4/196 = {4 / 196:.3f}")

gorseller = ["messi5.jpg", "fruits.jpg", "baboon.jpg", "building.jpg", "lena.jpg", "box_in_scene.png"]
iy, ix = torch.meshgrid(torch.arange(14), torch.arange(14), indexing="ij")
merk = torch.stack([iy.flatten(), ix.flatten()], -1).float() * 16 + 8     # yama merkezleri (piksel)
uzaklik = torch.cdist(merk, merk)                               # (196, 196)
mesafe = torch.zeros(12, 3)
for ad in gorseller:
    xi, _ = goruntu_yukle(ad, 224, (0.5,) * 3, (0.5,) * 3)
    k_ = []
    with torch.no_grad():
        vit(xi, k_)
    for l, a in enumerate(k_):
        aa = a[0, :, 1:, 1:]                                    # yama -> yama
        aa = aa / aa.sum(-1, keepdim=True)                      # CLS çıkarılınca yeniden 1'e
        mesafe[l] += (aa * uzaklik).sum(-1).mean(-1) / len(gorseller)
print("ortalama dikkat mesafesi (piksel), katman x baş:")
for l in (0, 1, 5, 11):
    print(f"  katman {l + 1:2d}: {mesafe[l].numpy().round(1)}")
print(f"düzgün dikkatte beklenen mesafe: {uzaklik.mean().item():.1f} px")

fig, ax = plt.subplots(1, 5, figsize=(14, 3.1))
ax[0].imshow(rgb); ax[0].set_title("girdi (224x224)", fontsize=9)
haritalar = list(cls_yama) + [cls_yama.mean(0)]
for j, hm in enumerate(haritalar):
    hm = hm.reshape(14, 14).numpy()
    hm_b = cv2.resize(hm, (224, 224), interpolation=cv2.INTER_NEAREST)
    ax[j + 1].imshow(rgb); ax[j + 1].imshow(hm_b, cmap="inferno", alpha=.6)
    ax[j + 1].set_title(f"baş {j + 1}" if j < 3 else "baş ortalaması", fontsize=9)
for a_ in ax:
    a_.axis("off")
fig.suptitle("ViT-Ti/16, son katman: CLS sorgusunun 196 yamaya dikkati", fontsize=10)
fig.tight_layout(); fig.savefig(CIKTI / "0008_dikkat_haritasi.png", dpi=130); plt.close(fig)

fig, ax = plt.subplots(figsize=(5.5, 3.6))
for hh in range(3):
    ax.plot(range(1, 13), mesafe[:, hh].numpy(), "o", label=f"baş {hh + 1}")
ax.axhline(uzaklik.mean().item(), color="k", ls=":", lw=1, label="düzgün dikkat")
ax.set_xlabel("katman"); ax.set_ylabel("ortalama dikkat mesafesi (piksel)")
ax.set_title("ViT-Ti/16, 6 görüntü ortalaması", fontsize=10); ax.legend(fontsize=8); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig(CIKTI / "0008_dikkat_mesafesi.png", dpi=130); plt.close(fig)


# ---------------------------------------------------------------------------
# 8. DeiT damıtma belirteci
# ---------------------------------------------------------------------------
print("\n=== 8. DeiT damıtma belirteci ===")
torch.manual_seed(0)
deit = timm.create_model("deit_tiny_distilled_patch16_224", pretrained=False).eval()
deit_duz = timm.create_model("deit_tiny_patch16_224", pretrained=False)
print(f"deit_tiny: {say(deit_duz):,}  deit_tiny_distilled: {say(deit):,}  fark {say(deit) - say(deit_duz):,}"
      f"  beklenen D + D + (1000D + 1000) = {192 + 192 + 193000:,}")
print("önek belirteç sayısı:", deit.num_prefix_tokens, " pos_embed:", tuple(deit.pos_embed.shape),
      " başlıklar:", tuple(deit.head.weight.shape), tuple(deit.head_dist.weight.shape))
with torch.no_grad():
    nn.init.normal_(deit.head.weight, std=0.02); nn.init.normal_(deit.head_dist.weight, std=0.02)
    cikis = deit(x_img)
    z = deit.forward_features(x_img)                            # (1, 198, D), normlu
    elle = (deit.head(z[:, 0]) + deit.head_dist(z[:, 1])) / 2
print(f"çıkarım: model(x) vs (head(CLS) + head_dist(DIST)) / 2 farkı {maks_fark(cikis, elle):.2e}")
# Sert damıtma kaybı: 1/2 CE(sınıf başlığı, y) + 1/2 CE(damıtma başlığı, argmax öğretmen)
torch.manual_seed(3)
Zs, Zd, Zt = torch.randn(3, 4, 10).unbind(0)                    # 4 örnek, 10 sınıf
y = torch.tensor([1, 2, 3, 4])
kayip = 0.5 * F.cross_entropy(Zs, y) + 0.5 * F.cross_entropy(Zd, Zt.argmax(-1))
print(f"sert damıtma kaybı örneği: {kayip.item():.4f}; öğretmen etiketleri {Zt.argmax(-1).tolist()}, gerçek {y.tolist()}")


# ---------------------------------------------------------------------------
# 9. Kayıt belirteçleri: DINOv2 ViT-B/14
# ---------------------------------------------------------------------------
print("\n=== 9. Kayıt belirteçleri: DINOv2 ViT-B/14, 224 px (16x16 = 256 yama) ===")
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def son_blok(m, x):
    """Son bloğun çıkışı (normdan önce) ve son bloğun dikkat ağırlıkları."""
    st = {}
    h1 = m.blocks[-1].norm1.register_forward_hook(lambda mod, i, o: st.__setitem__("n", o))
    h2 = m.blocks[-1].register_forward_hook(lambda mod, i, o: st.__setitem__("b", o))
    with torch.no_grad():
        m.forward_features(x)
        a = m.blocks[-1].attn
        Bn, N, Cn = st["n"].shape
        qkv = a.qkv(st["n"]).reshape(Bn, N, 3, a.num_heads, Cn // a.num_heads).permute(2, 0, 3, 1, 4)
        _, A = dikkat(qkv[0], qkv[1], qkv[2])                   # timm ile aynı ölçek: 1/sqrt(d_h)
    h1.remove(); h2.remove()
    return st["b"][0], A[0]


sonuc = {}
for ad in ("vit_base_patch14_dinov2", "vit_base_patch14_reg4_dinov2"):
    m = timm.create_model(ad, pretrained=True, img_size=224).eval().to(dev)
    p = m.num_prefix_tokens
    print(f"{ad}: önek belirteç {p} (CLS + {p - 1} kayıt), parametre {say(m):,}")
    for g in gorseller:
        xi, rgb_i = goruntu_yukle(g, 224, m.pretrained_cfg["mean"], m.pretrained_cfg["std"])
        b, A = son_blok(m, xi.to(dev))
        norm = b[p:].norm(dim=-1).cpu()                         # 256 yama belirtecinin normu
        aykiri = norm > 2 * norm.median()
        cls_a = A[:, 0, :].mean(0).cpu()                        # baş ortalaması, CLS satırı
        print(f"  {g:17s} medyan norm {norm.median():6.1f}  en büyük {norm.max():6.1f}  aykırı(>2x medyan) "
              f"{int(aykiri.sum())}  CLS->aykırı {cls_a[p:][aykiri].sum():.3f}  CLS->kayıtlar {cls_a[1:p].sum():.3f}")
        if g == "messi5.jpg":
            sonuc[ad] = (norm.reshape(16, 16).numpy(), cls_a[p:].reshape(16, 16).numpy(), rgb_i)
    del m
    if dev.type == "cuda":
        torch.cuda.empty_cache()

fig, ax = plt.subplots(2, 3, figsize=(10, 6.6))
for r, ad in enumerate(sonuc):
    nrm, ca, rgb_i = sonuc[ad]
    ax[r, 0].imshow(rgb_i); ax[r, 0].set_title("girdi", fontsize=9)
    im = ax[r, 1].imshow(nrm, cmap="magma"); ax[r, 1].set_title("yama belirteci normu", fontsize=9)
    fig.colorbar(im, ax=ax[r, 1], shrink=.8)
    im = ax[r, 2].imshow(ca, cmap="inferno"); ax[r, 2].set_title("CLS -> yama dikkati (son katman)", fontsize=9)
    fig.colorbar(im, ax=ax[r, 2], shrink=.8)
    ax[r, 0].set_ylabel("kayıtsız" if r == 0 else "4 kayıt", fontsize=10)
    for a_ in ax[r]:
        a_.set_xticks([]); a_.set_yticks([])
fig.suptitle("DINOv2 ViT-B/14: üst satır kayıtsız, alt satır 4 kayıt belirteçli", fontsize=10)
fig.tight_layout(); fig.savefig(CIKTI / "0008_kayit_belirtecleri.png", dpi=130); plt.close(fig)

print("\nPNG: cikti/0008_maliyet.png, 0008_konum_benzerlik.png, 0008_dikkat_haritasi.png, "
      "0008_dikkat_mesafesi.png, 0008_kayit_belirtecleri.png")
