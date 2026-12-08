"""Ders 0007 — Transformer bloğunun tamamı.

Çalıştırma (depo kökünden):
    asama-7\\.venv-gpu\\Scripts\\python.exe asama-7\\kod\\0007_transformer_blogu.py > asama-7\\kod\\cikti\\0007_cikti.txt
Yalnız CPU, yarım dakikadan kısa. Tohum sabit. Çıktı: kod/cikti/0007_cikti.txt ve 0007_*.png.
"""
import math
import platform
import sys
from pathlib import Path

import matplotlib
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import transformers  # noqa: E402
from transformers import GPT2Config, GPT2LMHeadModel, LlamaConfig, LlamaForCausalLM  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")        # Windows konsolunda Türkçe harfler için
torch.manual_seed(0)
torch.set_default_dtype(torch.float64)          # sayısal doğrulamalar float64 ile
CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)


def baslik(s):
    print(f"\n=== {s} ===")


def esik(ad, deger, sinir):
    """Doğrulamanın sonucunu ve eşiğini yazar; eşik aşılırsa betik durur."""
    durum = "GEÇTİ" if deger < sinir else "KALDI"
    print(f"{ad}: {deger:.2e} (eşik {sinir:.0e}) {durum}")
    assert deger < sinir, ad


def esit(ad, a, b):
    """Tam sayı eşitliği denetimi."""
    durum = "GEÇTİ" if a == b else "KALDI"
    print(f"{ad}: {a:,} = {b:,} {durum}")
    assert a == b, ad


# ================================================================ yapı taşları
class RMSNorm(nn.Module):
    """RMSNorm (Zhang, Sennrich 2019, denk. 4): x / RMS(x) * g. Aşama 3, Ders 0017."""
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.g = nn.Parameter(torch.ones(d))     # kazanç (gain), başlangıç 1

    def forward(self, x):
        rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x / rms * self.g


def rope_onbellek(T, dh, b=10000.0):
    """Yarı bölünmüş düzen (GPT-NeoX/LLaMA) için cos, sin tablosu (T, dh). Ders 0005'teki ile aynı."""
    theta = b ** (-torch.arange(0, dh, 2) / dh)                   # theta_i = b^(-2i/dh)
    aci = torch.arange(T)[:, None] * theta[None, :]               # (T, dh/2): m * theta_i
    aci = torch.cat([aci, aci], dim=-1)                           # (T, dh)
    return aci.cos(), aci.sin()


def dondur_yari(x):
    """(a, b) -> (-b, a); a ilk yarı, b ikinci yarı."""
    a, b_ = x.chunk(2, dim=-1)
    return torch.cat([-b_, a], dim=-1)


def rope(x, cos, sin):
    """x: (B, h, T, dh); cos, sin: (T, dh). Eleman bazlı dönme."""
    return x * cos + dondur_yari(x) * sin


class Dikkat(nn.Module):
    """RoPE'li nedensel çok başlı öz-dikkat. Sapma yok: 4 d^2 parametre."""
    def __init__(self, d, h, T_max=4096, b=10000.0):
        super().__init__()
        assert d % h == 0 and (d // h) % 2 == 0
        self.d, self.h, self.dh = d, h, d // h
        self.W_qkv = nn.Linear(d, 3 * d, bias=False)   # W_Q, W_K, W_V yan yana
        self.W_o = nn.Linear(d, d, bias=False)         # çıkış izdüşümü: akışa yazar
        cos, sin = rope_onbellek(T_max, self.dh, b)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def forward(self, x, ofset=0):
        B, T, d = x.shape
        q, k, v = self.W_qkv(x).split(d, dim=-1)                  # her biri (B, T, d)
        q, k, v = (t.view(B, T, self.h, self.dh).transpose(1, 2) for t in (q, k, v))  # (B, h, T, dh)
        cos, sin = self.cos[ofset:ofset + T], self.sin[ofset:ofset + T]
        q, k = rope(q, cos, sin), rope(k, cos, sin)               # RoPE yalnız Q ve K'ya
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True)   # (B, h, T, dh)
        o = o.transpose(1, 2).reshape(B, T, d)                    # başlıkları birleştir
        return self.W_o(o)


def swiglu_gizli(d, kat=1):
    """SwiGLU gizli boyutu: 8d/3, kat'ın katına yukarı yuvarlanır."""
    return kat * math.ceil(8 * d / 3 / kat)


class SwiGLU(nn.Module):
    """FFN_SwiGLU(x) = (Swish(x W1) * x W3) W2 (Shazeer 2020, denk. 6). 3 d h_ff parametre."""
    def __init__(self, d, h_ff):
        super().__init__()
        self.W1 = nn.Linear(d, h_ff, bias=False)   # kapı kolu (Swish'ten geçer)
        self.W3 = nn.Linear(d, h_ff, bias=False)   # değer kolu (doğrusal)
        self.W2 = nn.Linear(h_ff, d, bias=False)   # aşağı izdüşüm: akışa yazar

    def forward(self, x):
        return self.W2(F.silu(self.W1(x)) * self.W3(x))   # silu(z) = z * sigmoid(z) = Swish_1


class GeluFFN(nn.Module):
    """Klasik FFN: d -> 4d -> d, GELU. Sapmasız: 8 d^2 parametre."""
    def __init__(self, d, h_ff=None):
        super().__init__()
        h_ff = h_ff or 4 * d
        self.W1 = nn.Linear(d, h_ff, bias=False)
        self.W2 = nn.Linear(h_ff, d, bias=False)

    def forward(self, x):
        return self.W2(F.gelu(self.W1(x)))


class Block(nn.Module):
    """Pre-norm Transformer bloğu: x + Attn(Norm(x)), sonra x + FFN(Norm(x))."""
    def __init__(self, d, h, h_ff=None, post_norm=False):
        super().__init__()
        self.post_norm = post_norm
        self.norm1, self.norm2 = RMSNorm(d), RMSNorm(d)
        self.attn = Dikkat(d, h)
        self.ffn = SwiGLU(d, h_ff or swiglu_gizli(d))

    def forward(self, x, ofset=0):
        if self.post_norm:                                  # özgün yerleşim (2017): Norm(x + F(x))
            x = self.norm1(x + self.attn(x, ofset))
            return self.norm2(x + self.ffn(x))
        x = x + self.attn(self.norm1(x), ofset)            # akıştan oku (norm), akışa yaz (+)
        x = x + self.ffn(self.norm2(x))
        return x


class MiniGPT(nn.Module):
    """Gömme + M blok + son norm + çıkış başı. bagla=True: çıkış başı gömme tablosunu paylaşır."""
    def __init__(self, V, d, h, M, h_ff=None, bagla=True, post_norm=False):
        super().__init__()
        self.emb = nn.Embedding(V, d)
        self.bloklar = nn.ModuleList(Block(d, h, h_ff, post_norm) for _ in range(M))
        self.son_norm = RMSNorm(d)
        self.bas = nn.Linear(d, V, bias=False)
        if bagla:
            self.bas.weight = self.emb.weight          # ağırlık bağlama: aynı Parameter nesnesi

    def forward(self, idx, akis_kaydi=None):
        x = self.emb(idx)
        if akis_kaydi is not None:
            akis_kaydi.append(x)
        for blok in self.bloklar:
            x = blok(x)
            if akis_kaydi is not None:
                akis_kaydi.append(x)
        return self.bas(self.son_norm(x))


def numel(m):
    return sum(p.numel() for p in m.parameters())   # parameters() paylaşılan tensörü bir kez sayar


def blok_formulu(d, h_ff):
    """Pre-norm SwiGLU bloğu: 4d^2 (dikkat) + 3 d h_ff (FFN) + 2d (iki RMSNorm kazancı)."""
    return 4 * d * d + 3 * d * h_ff + 2 * d


def model_formulu(V, d, M, h_ff, bagla=True):
    return V * d * (1 if bagla else 2) + M * blok_formulu(d, h_ff) + d


def flop_sayaci(V, d, M, h_ff, T, B=1):
    """İleri geçiş matris çarpımı FLOP'u (çarpma + toplama = 2). Yoğun (maskeli kısmı da hesaplayan) dikkat."""
    N = M * (4 * d * d + 3 * d * h_ff)          # gömmesiz matris parametresi (normlar hariç)
    token_basi = {
        "parametre (2N)": 2 * N,
        "dikkat QK^T ve AV (4MTd)": 4 * M * T * d,
        "çıkış başı (2dV)": 2 * d * V,
    }
    return token_basi, B * T * sum(token_basi.values())


print(f"Python {platform.python_version()}, torch {torch.__version__}, transformers {transformers.__version__}")

# ================================================================ 1
baslik("1. Elle örnek: T=1, d=4, h=1, h_ff=2, pre-norm blok")
blk = Block(4, 1, h_ff=2)
with torch.no_grad():
    blk.attn.W_qkv.weight.copy_(torch.cat([torch.eye(4), torch.eye(4), torch.eye(4)]))  # W_Q = W_K = W_V = I
    blk.attn.W_o.weight.copy_(0.5 * torch.eye(4))                                       # W_O = 0.5 I
    # nn.Linear y = x W^T hesaplar; weight satırları, x W yazımındaki W'nun sütunlarıdır.
    blk.ffn.W1.weight.copy_(torch.tensor([[0.75, 0, 0, 0], [0, 0, -1.5, 0]]))
    blk.ffn.W3.weight.copy_(torch.tensor([[0, 0, 1.5, 0], [0, -1.5, 0, 0]]))
    blk.ffn.W2.weight.copy_(torch.tensor([[1.0, 0], [0, 1.0], [0, 0], [0, 0]]))
x0 = torch.tensor([[[4.0, -4.0, 2.0, 0.0]]])
torch.set_printoptions(precision=6, sci_mode=False)
with torch.no_grad():
    n1 = blk.norm1(x0)
    yaz1 = blk.attn(n1)
    x1 = x0 + yaz1
    n2 = blk.norm2(x1)
    a, u = blk.ffn.W1(n2), blk.ffn.W3(n2)
    hgiz = F.silu(a) * u
    yaz2 = blk.ffn.W2(hgiz)
    x2 = x1 + yaz2
    y = blk(x0)
print("x0          :", x0[0, 0])
print("RMS(x0)     :", round(x0.pow(2).mean().sqrt().item(), 6))
print("n1 = Norm(x0):", n1[0, 0])
print("dikkat yazar:", yaz1[0, 0], "(T=1: softmax tek skora 1 verir)")
print("x1 = x0 + yaz:", x1[0, 0])
print("RMS(x1)     :", round(x1.pow(2).mean().sqrt().item(), 6))
print("n2 = Norm(x1):", n2[0, 0])
print("kapı a = n2 W1:", a[0, 0], " değer u = n2 W3:", u[0, 0])
print("Swish(a)    :", F.silu(a)[0, 0])
print("z = Swish(a)*u:", hgiz[0, 0])
print("FFN yazar   :", yaz2[0, 0])
print("x2 = x1 + yaz:", x2[0, 0])
esik("Block(x0) ile adım adım hesabın farkı", (y - x2).abs().max().item(), 1e-12)
esit("Elle örnek bloğunun parametresi", numel(blk), 4 * 16 + 3 * 4 * 2 + 2 * 4)

# ================================================================ 2
baslik("2. Block: RMSNorm, nedensellik ve RoPE denetimleri")
d, h, T = 64, 4, 16
blk = Block(d, h)
x = torch.randn(2, T, d)
ref = nn.RMSNorm(d, eps=1e-6)
esik("RMSNorm ile nn.RMSNorm farkı", (blk.norm1(x) - ref(x)).abs().max().item(), 1e-12)
with torch.no_grad():
    y = blk(x)
    x2_ = x.clone()
    x2_[:, 10:] = torch.randn(2, T - 10, d)            # 10. konumdan sonrasını değiştir
    y2 = blk(x2_)
print("girdi/çıktı şekli:", tuple(x.shape), "->", tuple(y.shape))
esik("Sızıntı: gelecek değişince konum 0..9 çıktılarının farkı", (y[:, :10] - y2[:, :10]).abs().max().item(), 1e-12)
print("konum 10..15 farkı (değişmeli):", f"{(y[:, 10:] - y2[:, 10:]).abs().max().item():.3f}")
with torch.no_grad():
    y_ofset = blk(x, ofset=37)                         # aynı diziyi 37..52 konumlarına yerleştir
esik("RoPE: dizi 37 konum kaydırılınca çıktı farkı", (y - y_ofset).abs().max().item(), 1e-12)
# SwiGLU'yu formülle tek tek karşılaştır: (Swish(xW1) * xW3) W2, Swish(z) = z * sigmoid(z)
W1, W3, W2 = blk.ffn.W1.weight.T, blk.ffn.W3.weight.T, blk.ffn.W2.weight.T
elle = ((x @ W1) * torch.sigmoid(x @ W1) * (x @ W3)) @ W2
esik("SwiGLU sınıfı ile formül farkı", (blk.ffn(x) - elle).abs().max().item(), 1e-12)

# ================================================================ 3
baslik("3. Parametre sayısı: formül ve numel")
print(f"{'d':>5} {'h_ff':>6} {'formül':>12} {'numel':>12} {'12d^2':>12} {'oran':>7}")
for d_, h_ in [(48, 3), (384, 6), (768, 12), (1024, 16)]:
    hff = swiglu_gizli(d_)
    b_ = Block(d_, h_)
    f_ = blok_formulu(d_, hff)
    assert f_ == numel(b_)
    print(f"{d_:>5} {hff:>6} {f_:>12,} {numel(b_):>12,} {12 * d_ * d_:>12,} {f_ / (12 * d_ * d_):>7.4f}")
print("Hepsinde formül = numel: GEÇTİ")
g = GeluFFN(384)
s = SwiGLU(384, swiglu_gizli(384))
print(f"d=384: GELU FFN (d->4d->d) {numel(g):,} = 8d^2 = {8 * 384 * 384:,};  SwiGLU (h_ff=8d/3=1024) {numel(s):,}")
esit("GELU FFN ve SwiGLU parametresi", numel(g), numel(s))
print("d=4096, 256'nın katına yuvarlanmış SwiGLU gizli boyutu:", swiglu_gizli(4096, 256),
      "| LlamaConfig varsayılanı:", LlamaConfig().intermediate_size)

# ================================================================ 4
baslik("4. Ağırlık bağlama ve tam model sayımı")
V, d, h, M = 1000, 384, 6, 4
hff = swiglu_gizli(d)
m_bagli = MiniGPT(V, d, h, M, bagla=True)
m_ayri = MiniGPT(V, d, h, M, bagla=False)
esit("Bağlı model: formül ve numel", model_formulu(V, d, M, hff, True), numel(m_bagli))
esit("Ayrı model : formül ve numel", model_formulu(V, d, M, hff, False), numel(m_ayri))
print(f"Tasarruf = {numel(m_ayri) - numel(m_bagli):,} = V*d = {V * d:,}")
print("Bağlı modelde bas.weight ile emb.weight aynı nesne mi:", m_bagli.bas.weight is m_bagli.emb.weight)
idx = torch.randint(0, V, (2, 8))
m_bagli(idx).logsumexp(-1).mean().backward()
g_emb = m_bagli.emb.weight.grad
satir_var = (g_emb.abs().sum(1) > 0).sum().item()
print(f"Bağlı tablonun gradyanı sıfır olmayan satır: {satir_var} / {V} (çıkış başı her satıra gradyan verir)")

# GPT-2 small (HF yapılandırması, ağırlık indirilmez; meta aygıtında kurulur)
with torch.device("meta"):
    gpt2 = GPT2LMHeadModel(GPT2Config())
c = GPT2Config()
Vg, dg, Mg, Tg = c.vocab_size, c.n_embd, c.n_layer, c.n_positions
gpt2_formul = Vg * dg + Tg * dg + Mg * (12 * dg * dg + 13 * dg) + 2 * dg
esit("GPT-2 small: formül ve HF numel", gpt2_formul, numel(gpt2))
print("GPT-2 bas ve gömme bağlı mı:", gpt2.lm_head.weight is gpt2.transformer.wte.weight,
      f"| bağlanmasaydı +{Vg * dg:,} parametre")
print(f"GPT-2 small blokları: 12*M*d^2 = {12 * Mg * dg * dg:,}; gömmeler V*d + T*d = {Vg * dg + Tg * dg:,}")

# GPT-3 175B (GPT-3 makalesi Tablo 2.1: M=96, d=12288, T=2048; GPT-2 mimarisi ve sözlüğü)
M3, d3, T3 = 96, 12288, 2048
gpt3 = Vg * d3 + T3 * d3 + M3 * (12 * d3 * d3 + 13 * d3) + 2 * d3
print(f"GPT-3: 12*M*d^2 = {12 * M3 * d3 * d3:,}; GPT-2 düzeniyle tam sayım = {gpt3:,} (Tablo 2.1: 175.0B)")

# LLaMA-7B yapılandırması (varsayılan LlamaConfig), meta aygıtında
lc = LlamaConfig()
with torch.device("meta"):
    llama = LlamaForCausalLM(lc)
llama_formul = model_formulu(lc.vocab_size, lc.hidden_size, lc.num_hidden_layers, lc.intermediate_size, bagla=False)
esit("LLaMA-7B: formül ve HF numel", llama_formul, numel(llama))
print(f"LLaMA-7B 12*M*d^2 yaklaşımı: {12 * lc.num_hidden_layers * lc.hidden_size ** 2:,}")

# Özgün Transformer (2017, temel model): nn.Transformer + paylaşılan gömme
tr = nn.Transformer(d_model=512, nhead=8, num_encoder_layers=6, num_decoder_layers=6, dim_feedforward=2048)
d0 = 512
kod_kat = 4 * (d0 * d0 + d0) + (2 * d0 * 2048 + 2048 + d0) + 2 * 2 * d0      # MHA + FFN + 2 LayerNorm
coz_kat = 2 * 4 * (d0 * d0 + d0) + (2 * d0 * 2048 + 2048 + d0) + 3 * 2 * d0  # 2 MHA + FFN + 3 LayerNorm
tr_formul = 6 * kod_kat + 6 * coz_kat + 2 * 2 * d0                            # + nn.Transformer'ın son iki normu
esit("nn.Transformer: formül ve numel", tr_formul, numel(tr))
print(f"kodlayıcı katmanı {kod_kat:,}, kod çözücü katmanı {coz_kat:,}")
print(f"+ paylaşılan gömme 37000*512 = {37000 * 512:,} -> toplam {tr_formul + 37000 * 512:,} (makale Tablo 3: 65 milyon)")

# ================================================================ 5
baslik("5. FLOP sayacı: formül ve FlopCounterMode")
torch.set_default_dtype(torch.float32)
V, d, h, M = 1000, 256, 4, 4
hff = swiglu_gizli(d)
model = MiniGPT(V, d, h, M).eval()
N = M * (4 * d * d + 3 * d * hff)
print(f"Model: V={V}, d={d}, h={h}, M={M}, h_ff={hff}, N (gömmesiz matris) = {N:,}")
for T in [64, 256, 1024]:
    B = 2
    idx = torch.randint(0, V, (B, T))
    with FlopCounterMode(display=False) as fc, torch.no_grad():
        model(idx)
    olcum = fc.get_total_flops()
    parca, formul = flop_sayaci(V, d, M, hff, T, B)
    tb = formul // (B * T)
    print(f"T={T:5d}: formül {formul:>14,}  ölçüm {olcum:>14,}  token başı {tb:>10,}"
          f"  = 2N {parca['parametre (2N)']:,} + 4MTd {parca['dikkat QK^T ve AV (4MTd)']:,}"
          f" + 2dV {parca['çıkış başı (2dV)']:,}")
    esit(f"  T={T} formül ve ölçüm", formul, olcum)
print(f"Dikkat teriminin 2N'ye oranı = 4MTd / 2N; T=1024'te {4 * M * 1024 * d / (2 * N):.3f}")

# GPT-2 small ölçeğinde token başı FLOP (formül): grafik için
dg, Mg, Vg = 768, 12, 50257
Ng = 12 * Mg * dg * dg
Ts = [2 ** k for k in range(7, 18)]
print(f"GPT-2 small, N = 12Md^2 = {Ng:,}: 2N = {2 * Ng:,} FLOP/token; çıkış başı 2dV = {2 * dg * Vg:,}")
for T in [1024, 8192, 32768]:
    print(f"  T={T:6d}: 4MTd = {4 * Mg * T * dg:>13,}  (2N'nin {4 * Mg * T * dg / (2 * Ng):.2f} katı); "
          f"Kaplan 2MTd = {2 * Mg * T * dg:>13,}")
fig, ax = plt.subplots(figsize=(8, 4.2))
ax.loglog(Ts, [2 * Ng] * len(Ts), label="2N (parametre terimi)")
ax.loglog(Ts, [4 * Mg * T * dg for T in Ts], label="4MTd (yoğun dikkat)")
ax.loglog(Ts, [2 * Mg * T * dg for T in Ts], "--", label="2MTd (Kaplan denk. 2.2)")
ax.axvline(6 * dg, color="gray", lw=0.8)
ax.text(6 * dg * 1.08, 3e7, "T = 6d", color="gray")
ax.set_xlabel("bağlam uzunluğu T")
ax.set_ylabel("ileri geçiş FLOP / token")
ax.set_title("GPT-2 small boyutları (M=12, d=768): FLOP/token terimleri")
ax.legend()
ax.grid(alpha=0.3, which="both")
fig.tight_layout()
fig.savefig(CIKTI / "0007_flop_terimleri.png", dpi=130)
plt.close(fig)

# ================================================================ 6
baslik("6. Artık akış: çıktı = gömme + blokların yazdıklarının toplamı")
torch.set_default_dtype(torch.float64)
torch.manual_seed(1)
V, d, h, M = 1000, 128, 4, 12
for post in (False, True):
    m = MiniGPT(V, d, h, M, post_norm=post).eval()
    kayit = []
    with torch.no_grad():
        m(torch.randint(0, V, (1, 32)), akis_kaydi=kayit)
    rms = [k.pow(2).mean().sqrt().item() for k in kayit]
    ad = "post-norm" if post else "pre-norm "
    print(f"{ad}: akış RMS (gömme, blok 3, 6, 9, 12): " + ", ".join(f"{rms[i]:.3f}" for i in [0, 3, 6, 9, 12]))
    if not post:
        yazilar = [kayit[i + 1] - kayit[i] for i in range(M)]      # her bloğun akışa yazdığı
        toplam = kayit[0] + sum(yazilar)
        esik("pre-norm: x_M - (x_0 + toplam yazı)", (kayit[-1] - toplam).abs().max().item(), 1e-12)
        print("son norm sonrası RMS:", round(m.son_norm(kayit[-1]).pow(2).mean().sqrt().item(), 6))

# ================================================================ 7
baslik("7. Uzman karışımı (MoE) FFN: top-k yönlendirme")
torch.manual_seed(2)


class MoEFFN(nn.Module):
    """E uzman (her biri SwiGLU), doğrusal yönlendirici, token başına top-k uzman."""
    def __init__(self, d, h_ff, E=8, k=2):
        super().__init__()
        self.k = k
        self.yonlendirici = nn.Linear(d, E, bias=False)
        self.uzmanlar = nn.ModuleList(SwiGLU(d, h_ff) for _ in range(E))

    def forward(self, x):
        sekil = x.shape
        x = x.reshape(-1, sekil[-1])                         # (n, d): token'lar düzleşir
        logit = self.yonlendirici(x)                          # (n, E)
        ust_deger, ust_indis = logit.topk(self.k, dim=-1)     # (n, k)
        kapi = torch.softmax(ust_deger, dim=-1)               # seçilen k uzman üzerinde yeniden normalleştir
        y = torch.zeros_like(x)
        for e, uzman in enumerate(self.uzmanlar):
            satir, sira = (ust_indis == e).nonzero(as_tuple=True)   # e'yi seçen token'lar
            if satir.numel():
                y.index_add_(0, satir, kapi[satir, sira, None] * uzman(x[satir]))
        return y.reshape(sekil), ust_indis


d, E, k = 64, 8, 2
hff = swiglu_gizli(d)
moe = MoEFFN(d, hff, E, k)
x = torch.randn(4, 16, d)
with torch.no_grad():
    y, secim = moe(x)
    # tek tek token döngüsüyle aynı hesap
    xd = x.reshape(-1, d)
    y_dongu = torch.zeros_like(xd)
    for i in range(xd.shape[0]):
        lg = moe.yonlendirici(xd[i])
        v, ix = lg.topk(k)
        gk = torch.softmax(v, dim=0)
        y_dongu[i] = sum(gk[j] * moe.uzmanlar[ix[j]](xd[i]) for j in range(k))
esik("MoE: toplu hesap ile token döngüsü farkı", (y.reshape(-1, d) - y_dongu).abs().max().item(), 1e-12)
uzman_p = 3 * d * hff
toplam_p, etkin_p = numel(moe), k * uzman_p + d * E
esit("MoE toplam parametre: E*3*d*h_ff + d*E", E * uzman_p + d * E, toplam_p)
print(f"etkin parametre/token = k*3*d*h_ff + d*E = {etkin_p:,}  (toplamın {etkin_p / toplam_p:.3f}'i)")
print("uzman başına seçilen token sayısı:", torch.bincount(secim.flatten(), minlength=E).tolist(),
      f"(toplam {secim.numel()} = n*k)")
with FlopCounterMode(display=False) as fc, torch.no_grad():
    moe(x)
n_tok = x.shape[0] * x.shape[1]
esit("MoE FLOP: ölçüm ve 2 * n * (k*3*d*h_ff + d*E)", fc.get_total_flops(), 2 * n_tok * etkin_p)

# ================================================================ 8
baslik("8. Özgün öğrenme oranı çizelgesi (Vaswani ve ark. denk. 3)")
d_model, w = 512, 4000


def lrate(s):
    return d_model ** -0.5 * min(s ** -0.5, s * w ** -1.5)


for s in [1, 1000, 4000, 16000, 100000]:
    print(f"adım {s:6d}: lrate = {lrate(s):.6e}")
print(f"tepe (s = w) kuramı (d*w)^-0.5 = {(d_model * w) ** -0.5:.6e}")
esik("s = w'de iki kolun farkı", abs(w ** -0.5 - w * w ** -1.5), 1e-15)
fig, ax = plt.subplots(figsize=(8, 3.8))
adimlar = list(range(1, 100001, 50))
for dm, ww in [(512, 4000), (512, 8000), (1024, 4000)]:
    ax.plot(adimlar, [dm ** -0.5 * min(s ** -0.5, s * ww ** -1.5) for s in adimlar],
            label=f"d={dm}, warmup={ww}")
ax.set_xlabel("adım")
ax.set_ylabel("öğrenme oranı")
ax.set_title("lrate = d^-0.5 · min(s^-0.5, s · w^-1.5)")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(CIKTI / "0007_ogrenme_orani.png", dpi=130)
plt.close(fig)
print("Grafikler: 0007_flop_terimleri.png, 0007_ogrenme_orani.png")
