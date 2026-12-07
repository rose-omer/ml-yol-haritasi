"""Ders 0005 — Konum kodlama: mutlak ve RoPE.

Çalıştırma (depo kökünden):
    asama-7\\.venv-gpu\\Scripts\\python.exe asama-7\\kod\\0005_rope.py
Yalnız CPU, birkaç saniye. Tohum sabit. Çıktı: kod/cikti/0005_cikti.txt ve 0005_*.png.
"""
import math
import statistics
import sys
import time
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import transformers  # noqa: E402
from transformers import GPT2Config, LlamaConfig  # noqa: E402
from transformers.models.llama.modeling_llama import (  # noqa: E402
    LlamaRotaryEmbedding,
    apply_rotary_pos_emb,
)

sys.stdout.reconfigure(encoding="utf-8")
torch.manual_seed(0)
torch.set_default_dtype(torch.float64)          # doğrulamalar float64 ile
CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)


def baslik(s):
    print(f"\n=== {s} ===")


def esik(ad, deger, sinir):
    """Bir doğrulamanın sonucunu ve eşiğini yazar; eşik aşılırsa betik durur."""
    durum = "GEÇTİ" if deger < sinir else "KALDI"
    print(f"{ad}: {deger:.2e} (eşik {sinir:.0e}) {durum}")
    assert deger < sinir, ad


# ---------------------------------------------------------------- 1. Sinüzoidal kod
def sinuzoidal(T, d, b=10000.0):
    """PE[p, 2i] = sin(p*w_i), PE[p, 2i+1] = cos(p*w_i), w_i = b^(-2i/d)."""
    p = torch.arange(T)[:, None]                 # (T, 1) konumlar
    w = b ** (-torch.arange(0, d, 2) / d)        # (d/2,) frekanslar w_i
    PE = torch.zeros(T, d)
    PE[:, 0::2] = torch.sin(p * w)               # çift sütunlar: sinüs
    PE[:, 1::2] = torch.cos(p * w)               # tek sütunlar: kosinüs
    return PE, w


def kayma_matrisi(k, w):
    """PE[p+k] = M_k PE[p]. Her (sin, cos) çifti için [[cos kw, sin kw], [-sin kw, cos kw]]."""
    d = 2 * len(w)
    M = torch.zeros(d, d)
    for i, wi in enumerate(w.tolist()):
        c, s = math.cos(k * wi), math.sin(k * wi)
        M[2 * i:2 * i + 2, 2 * i:2 * i + 2] = torch.tensor([[c, s], [-s, c]])
    return M


# ---------------------------------------------------------------- 2. RoPE: üç yol
def frekanslar(d, b=10000.0):
    """theta_i = b^(-2i/d), i = 0..d/2-1 (RoFormer denk. 15'in 0'dan sayılan yazımı)."""
    return b ** (-torch.arange(0, d, 2) / d)


def rope_karmasik(x, pos, b=10000.0):
    """Karmaşık yol: (x0 + i x1, x2 + i x3, ...) çiftlerini e^{i m theta_j} ile çarp."""
    d = x.shape[-1]
    aci = pos[:, None] * frekanslar(d, b)[None, :]                     # (T, d/2): m*theta_j
    z = torch.view_as_complex(x.reshape(*x.shape[:-1], d // 2, 2).contiguous())
    z = z * torch.polar(torch.ones_like(aci), aci)                     # e^{i m theta_j}
    return torch.view_as_real(z).reshape(x.shape)


def cos_sin_onbellek(T, d, b=10000.0, duzen="bitisik"):
    """cos ve sin tablosu (T, d). Bir kez hesaplanır, her katmanda yeniden kullanılır."""
    aci = torch.arange(T)[:, None] * frekanslar(d, b)[None, :]         # (T, d/2)
    if duzen == "bitisik":
        aci = aci.repeat_interleave(2, dim=-1)    # th0, th0, th1, th1, ...
    else:
        aci = torch.cat([aci, aci], dim=-1)       # th0..th_{d/2-1}, th0..th_{d/2-1}
    return aci.cos(), aci.sin()


def dondur_bitisik(x):
    """(x0, x1, x2, x3, ...) -> (-x1, x0, -x3, x2, ...): RoFormer denk. 34'ün ikinci vektörü."""
    cift, tek = x[..., 0::2], x[..., 1::2]
    return torch.stack([-tek, cift], dim=-1).flatten(-2)


def dondur_yari(x):
    """(a, b) -> (-b, a); a ilk yarı, b ikinci yarı (GPT-NeoX, HF LLaMA rotate_half)."""
    a, b_ = x.chunk(2, dim=-1)
    return torch.cat([-b_, a], dim=-1)


def rope_gercek(x, cos, sin, duzen="bitisik"):
    """Gerçek yol: x * cos + dondur(x) * sin. Matris yok, yalnız eleman bazlı çarpım."""
    dondur = dondur_bitisik if duzen == "bitisik" else dondur_yari
    return x * cos + dondur(x) * sin


def rope_matrisi(m, d, b=10000.0):
    """R_{Theta,m}: d x d blok köşegen dönme matrisi (RoFormer denk. 15)."""
    R = torch.zeros(d, d)
    for j, th in enumerate(frekanslar(d, b).tolist()):
        c, s = math.cos(m * th), math.sin(m * th)
        R[2 * j:2 * j + 2, 2 * j:2 * j + 2] = torch.tensor([[c, -s], [s, c]])
    return R


def dondur2(v, aci):
    """2B vektörü aci radyan döndür."""
    c, s = math.cos(aci), math.sin(aci)
    return torch.tensor([c * v[0] - s * v[1], s * v[0] + c * v[1]])


print(f"Python {sys.version.split()[0]}, torch {torch.__version__}, NumPy {np.__version__}, "
      f"Matplotlib {matplotlib.__version__}, transformers {transformers.__version__}")

# ======================================================================
baslik("1. Sinüzoidal kod: frekanslar ve kayma matrisi")
T, d = 64, 16
PE, w = sinuzoidal(T, d)
print("w_i       :", np.round(w.numpy(), 6))
oran = (w[1:] / w[:-1])
print(f"w_(i+1)/w_i: hepsi {oran[0].item():.6f}; kuram 10000^(-2/d) = {10000 ** (-2 / d):.6f}")
print(f"dalga boyu 2*pi/w_i: en kısa {2 * math.pi / w[0].item():.4f}, "
      f"en uzun {2 * math.pi / w[-1].item():.1f} (2*pi*10000 = {2 * math.pi * 1e4:.1f})")
en_kotu = 0.0
for k in (1, 3, 10, 40):
    M = kayma_matrisi(k, w)
    hata = (PE[k:] - PE[:-k] @ M.T).abs().max().item()      # her p için PE[p+k] - M_k PE[p]
    dik = (M.T @ M - torch.eye(d)).abs().max().item()       # M_k dik mi
    en_kotu = max(en_kotu, hata, dik)
    print(f"k={k:2d}: max|PE[p+k] - M_k PE[p]| = {hata:.1e}, max|M_k^T M_k - I| = {dik:.1e}, "
          f"det = {torch.linalg.det(M).item():.6f}")
esik("Kayma doğrusal dönüşüm (en kötü)", en_kotu, 1e-12)
for k in (1, 5, 20):
    ic = (PE[:-k] * PE[k:]).sum(-1)                          # her p için PE[p] . PE[p+k]
    kuram = torch.cos(k * w).sum().item()
    print(f"k={k:2d}: PE[p].PE[p+k] p üzerinde en küçük {ic.min().item():.12f}, "
          f"en büyük {ic.max().item():.12f}; kuram sum cos(k w_i) = {kuram:.12f}")
print("Elle örnek (d = 2, w = 1): PE(1) =", np.round(sinuzoidal(3, 2)[0][1].numpy(), 4),
      " PE(2) =", np.round(sinuzoidal(3, 2)[0][2].numpy(), 4),
      " M_1 PE(1) =", np.round((kayma_matrisi(1, torch.tensor([1.0])) @ sinuzoidal(3, 2)[0][1]).numpy(), 4))

# ======================================================================
baslik("2. Öğrenilmiş mutlak konum gömmesi")
T_max = 32
konum = torch.nn.Embedding(T_max, d)
try:
    konum(torch.tensor([40]))
except IndexError as e:
    print("Konum 40 (tablo 32 satır):", type(e).__name__, "-", e)
kayip = konum(torch.arange(16)).pow(2).sum()          # eğitim hep 16 uzunluklu dizilerle
kayip.backward()
satir = konum.weight.grad.norm(dim=-1)
print("Gradyanı sıfır olmayan satırlar:", int((satir > 0).sum()), "/", T_max,
      "; 16..31 satırlarının gradyan normu toplamı:", satir[16:].sum().item())
print("GPT-2 yapılandırmasında konum tablosu satırı (n_positions):", GPT2Config().n_positions)

# ======================================================================
baslik("3. ALiBi: uzaklığa doğrusal sapma")
h, Ta = 4, 5
egim = torch.tensor([2 ** (-8 * (j + 1) / h) for j in range(h)])   # 2^{-8/h}, 2^{-16/h}, ...
print("Eğimler (h = 4):", egim.tolist())
i_ = torch.arange(Ta)
uzaklik = (i_[:, None] - i_[None, :]).clamp(min=0)                  # i - j (j <= i)
sapma = -egim[:, None, None] * uzaklik                              # (h, T, T)
sapma = sapma.masked_fill(i_[None, :] > i_[:, None], float("-inf"))  # nedensel maske
print("Başlık 0 sapma matrisi:\n", sapma[0])
kayik = (sapma[:, 1:, 1:] - sapma[:, :-1, :-1])
kayik = kayik[torch.isfinite(kayik)].abs().max().item()
esik("ALiBi sapması yalnız i - j'ye bağlı: max|B[i+1,j+1] - B[i,j]|", kayik, 1e-15)

# ======================================================================
baslik("4. Elle örnek: d = 2, theta = pi/4, q = (1, 2), k = (2, 1)")
q2, k2, th = torch.tensor([1.0, 2.0]), torch.tensor([2.0, 1.0]), math.pi / 4
print("q.k (konumsuz) =", (q2 @ k2).item())
for m, n in ((2, 1), (5, 4), (3, 1), (1, 2)):
    qm, kn = dondur2(q2, m * th), dondur2(k2, n * th)
    zq, zk = complex(1, 2), complex(2, 1)
    kar = (zq * zk.conjugate() * complex(math.cos((m - n) * th), math.sin((m - n) * th))).real
    print(f"m={m}, n={n}: q_m = {np.round(qm.numpy(), 4)}, k_n = {np.round(kn.numpy(), 4)}, "
          f"q_m.k_n = {(qm @ kn).item():.4f}, Re[q k* e^(i(m-n)theta)] = {kar:.4f}")

# ======================================================================
baslik("5. RoPE iki yolla (karmaşık ve gerçek) ve matrisle")
B, T, d = 2, 16, 64
x = torch.randn(B, T, d)
pos = torch.arange(T)
y_kar = rope_karmasik(x, pos)
cos_b, sin_b = cos_sin_onbellek(T, d, duzen="bitisik")
y_ger = rope_gercek(x, cos_b, sin_b, "bitisik")
y_mat = torch.stack([x[:, m] @ rope_matrisi(m, d).T for m in range(T)], dim=1)   # R_m x
esik("max|karmaşık - gerçek| (float64)", (y_kar - y_ger).abs().max().item(), 1e-12)
esik("max|gerçek - matris|  (float64)", (y_ger - y_mat).abs().max().item(), 1e-12)
esik("Norm korunur: max| ||R_m x|| - ||x|| |", (y_ger.norm(dim=-1) - x.norm(dim=-1)).abs().max().item(), 1e-12)
x32 = x.float()
c32, s32 = cos_b.float(), sin_b.float()
fark32 = (rope_karmasik(x32, pos.float()) - rope_gercek(x32, c32, s32)).abs().max().item()
esik("max|karmaşık - gerçek| (float32)", fark32, 1e-5)

# ======================================================================
baslik("6. R_m^T R_n = R_{n-m} ve diklik")
en_kotu = 0.0
for m, n in ((0, 0), (3, 7), (7, 3), (100, 250), (4000, 1)):
    hata = (rope_matrisi(m, d).T @ rope_matrisi(n, d) - rope_matrisi(n - m, d)).abs().max().item()
    en_kotu = max(en_kotu, hata)
    print(f"m={m:4d}, n={n:3d}: max|R_m^T R_n - R_(n-m)| = {hata:.1e}")
esik("R_m^T R_n = R_(n-m) (en kötü)", en_kotu, 1e-10)
esik("R_m^T R_m = I (m = 1234)", (rope_matrisi(1234, d).T @ rope_matrisi(1234, d) - torch.eye(d)).abs().max().item(), 1e-12)

# ======================================================================
baslik("7. Göreli konum özelliği")
q, k = torch.randn(d), torch.randn(d)


def skor(m, n):
    """<R_m q, R_n k>: konum m'deki sorgu ile konum n'deki anahtarın iç çarpımı."""
    qm = rope_karmasik(q[None], torch.tensor([float(m)]))[0]
    kn = rope_karmasik(k[None], torch.tensor([float(n)]))[0]
    return (qm @ kn).item()


for m, n in ((5, 2), (105, 102), (1005, 1002), (100005, 100002)):
    print(f"m={m:6d}, n={n:6d} (m-n=3): skor = {skor(m, n):.10f}")
print(f"m-n=-3 (2, 5): skor = {skor(2, 5):.10f}  (işaret önemli: genelde farklı)")
Q, K = torch.randn(T, d), torch.randn(T, d)
S0 = rope_karmasik(Q, torch.arange(T)) @ rope_karmasik(K, torch.arange(T)).T
S1 = rope_karmasik(Q, torch.arange(T) + 1000.0) @ rope_karmasik(K, torch.arange(T) + 1000.0).T
esik("Bütün dizi 1000 kaydırılınca skor matrisi farkı", (S0 - S1).abs().max().item(), 1e-9)
print(f"(Karşılaştırma: konumsuz skorlarla RoPE skorlarının farkı {(S0 - Q @ K.T).abs().max().item():.2f})")

# ======================================================================
baslik("8. V'ye RoPE uygulanmaz")
V = torch.randn(T, d)


def dikkat_cikisi(kayma, v_dondur):
    p = torch.arange(T) + float(kayma)
    S = rope_karmasik(Q, p) @ rope_karmasik(K, p).T / math.sqrt(d)
    A = torch.softmax(S, dim=-1)
    return A @ (rope_karmasik(V, p) if v_dondur else V)


O0, O1 = dikkat_cikisi(0, False), dikkat_cikisi(37, False)
esik("V döndürülmez: kayma 0 ve 37 çıkış farkı", (O0 - O1).abs().max().item(), 1e-10)
O0v, O1v = dikkat_cikisi(0, True), dikkat_cikisi(37, True)
print(f"V döndürülürse: kayma 0 ve 37 çıkış farkı {(O0v - O1v).abs().max().item():.3f}")
esik("V döndürülürse çıkış R_37 ile döner: max|O_37 - R_37 O_0|",
     (O1v - O0v @ rope_matrisi(37, d).T).abs().max().item(), 1e-10)

# ======================================================================
baslik("9. Bitişik ve yarı bölünmüş düzen; Hugging Face LLaMA ile karşılaştırma")
cos_y, sin_y = cos_sin_onbellek(T, d, duzen="yari")
perm = torch.cat([torch.arange(0, d, 2), torch.arange(1, d, 2)])    # (0,2,4,...,1,3,5,...)
y_bit = rope_gercek(x, cos_b, sin_b, "bitisik")
y_yari = rope_gercek(x[..., perm], cos_y, sin_y, "yari")
esik("yarı(x[perm]) = bitişik(x)[perm]", (y_yari - y_bit[..., perm]).abs().max().item(), 1e-12)
# HF: apply_rotary_pos_emb, bizim float64 cos/sin tablosuyla
qh = x[:, None]                                                     # (B, 1 başlık, T, d)
q_hf, _ = apply_rotary_pos_emb(qh, qh, cos_y[None], sin_y[None])
esik("HF apply_rotary_pos_emb ile bizim yarı düzen", (q_hf[:, 0] - rope_gercek(x, cos_y, sin_y, "yari")).abs().max().item(), 1e-12)
# HF kendi cos/sin önbelleğini float32 hesaplar
cfg = LlamaConfig(hidden_size=d * 4, num_attention_heads=4, max_position_embeddings=T,
                  rope_parameters={"rope_type": "default", "rope_theta": 10000.0})
rot = LlamaRotaryEmbedding(cfg)
cos_hf, sin_hf = rot(x, torch.arange(T)[None])
print("HF inv_freq dtype:", rot.inv_freq.dtype, "; head_dim:", d)
esik("HF cos/sin önbelleği ile bizimki (HF float32 hesaplar)",
     max((cos_hf[0] - cos_y).abs().max().item(), (sin_hf[0] - sin_y).abs().max().item()), 1e-5)

baslik("10. Ağırlık uyumsuzluğu hatası")
Dm = 32
X = torch.randn(T, Dm)
Wq, Wk = torch.randn(d, Dm) / math.sqrt(Dm), torch.randn(d, Dm) / math.sqrt(Dm)   # bitişik düzenle "eğitilmiş"
Qx, Kx = X @ Wq.T, X @ Wk.T


def olasilik(Qr, Kr):
    return torch.softmax(Qr @ Kr.T / math.sqrt(d), dim=-1)


A_dogru = olasilik(rope_gercek(Qx, cos_b, sin_b, "bitisik"), rope_gercek(Kx, cos_b, sin_b, "bitisik"))
A_yanlis = olasilik(rope_gercek(Qx, cos_y, sin_y, "yari"), rope_gercek(Kx, cos_y, sin_y, "yari"))
Wq_p, Wk_p = Wq[perm], Wk[perm]                                     # satırları yeniden diz
A_duzelt = olasilik(rope_gercek(X @ Wq_p.T, cos_y, sin_y, "yari"), rope_gercek(X @ Wk_p.T, cos_y, sin_y, "yari"))
print(f"Permütasyonsuz yükleme: dikkat olasılıklarında en büyük fark {(A_dogru - A_yanlis).abs().max().item():.3f}")
S_d = rope_gercek(Qx, cos_b, sin_b, "bitisik") @ rope_gercek(Kx, cos_b, sin_b, "bitisik").T
S_y = rope_gercek(Qx, cos_y, sin_y, "yari") @ rope_gercek(Kx, cos_y, sin_y, "yari").T
print(f"Köşegen (m = n) skor farkı {(S_d.diagonal() - S_y.diagonal()).abs().max().item():.1e}; "
      f"köşegen dışı en büyük fark {(S_d - S_y).abs().max().item():.3f}")
esik("W_q, W_k satırları permütasyonla dizilince fark", (A_dogru - A_duzelt).abs().max().item(), 1e-12)

# ======================================================================
baslik("11. Uzun vadeli sönüm (RoFormer 3.4.3)")
d_s = 128
D = d_s // 2
th_s = frekanslar(d_s)
uz = torch.arange(0, 1001, dtype=torch.float64)                    # göreli uzaklık m - n
faz = torch.polar(torch.ones(len(uz), D), uz[:, None] * th_s[None, :])   # e^{i (m-n) theta_j}
S_j = torch.cumsum(faz, dim=-1)                                     # S_1..S_D (S_j = sum_{i<j})
sinir = S_j.abs().mean(dim=-1)                                      # (1/D) sum_j |S_j|
bir_skor = 2 * faz.real.sum(-1)                                     # q = k = (1,1,...,1): h_i = 2
for r in (0, 1, 10, 50, 100, 250, 500, 1000):
    print(f"m-n = {r:4d}: (1/D) sum|S_j| = {sinir[r].item():7.3f}; q=k=1 skoru = {bir_skor[r].item():8.3f}")
yerel = [(int(a), round(sinir[a].item(), 3)) for a in range(1, 250) if sinir[a] > sinir[a - 1] and sinir[a] > sinir[a + 1]]
print("0-250 arasında yerel tepe sayısı:", len(yerel), "; ilk üçü:", yerel[:3])

fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
ax[0].plot(uz[:251], sinir[:251], color="#1f5fbf")
ax[0].set_xlabel("göreli uzaklık m - n")
ax[0].set_ylabel(r"$(1/D)\,\Sigma|S_j|$  (göreli üst sınır)")
ax[0].set_title("Abel üst sınırı, d = 128, b = 10000")
ax[1].plot(uz, bir_skor, color="#c2571a", lw=0.8)
ax[1].set_xlabel("göreli uzaklık m - n")
ax[1].set_ylabel("skor")
ax[1].set_title("q = k = (1,…,1) için RoPE skoru")
for a in ax:
    a.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(CIKTI / "0005_uzun_vadeli_sonum.png", dpi=130)
plt.close(fig)

PEg, _ = sinuzoidal(128, 64)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
im = ax[0].imshow(PEg.T, aspect="auto", cmap="RdBu_r", origin="lower")
ax[0].set_xlabel("konum p")
ax[0].set_ylabel("boyut")
ax[0].set_title("Sinüzoidal kod, d = 64")
fig.colorbar(im, ax=ax[0])
for j, renk in ((0, "#1f5fbf"), (8, "#c2571a"), (16, "#1a7f37")):
    ax[1].plot(PEg[:, j], color=renk, label=f"boyut {j} (i = {j // 2})")
ax[1].set_xlabel("konum p")
ax[1].set_title("Üç sinüs sütunu")
ax[1].legend(fontsize=8)
ax[1].grid(alpha=0.3)
fig.tight_layout()
fig.savefig(CIKTI / "0005_sinuzoidal_kod.png", dpi=130)
plt.close(fig)
print("PNG: 0005_uzun_vadeli_sonum.png, 0005_sinuzoidal_kod.png")

# ======================================================================
baslik("12. Verimli uygulama: eleman bazlı çarpım ve matris çarpımı")
Tv, dv, Bv = 2048, 128, 8
xv = torch.randn(Bv, Tv, dv, dtype=torch.float32)
cv, sv = (t.float() for t in cos_sin_onbellek(Tv, dv, duzen="yari"))
# (T, d, d) dönme matrisleri, doğrudan yarı düzende: çift (j, j + d/2) bir 2x2 blok
aci_v = torch.arange(Tv)[:, None] * frekanslar(dv)[None, :]          # (T, d/2)
Rv = torch.zeros(Tv, dv, dv)
j, jj = torch.arange(dv // 2), torch.arange(dv // 2) + dv // 2
Rv[:, j, j], Rv[:, j, jj] = aci_v.cos(), -aci_v.sin()
Rv[:, jj, j], Rv[:, jj, jj] = aci_v.sin(), aci_v.cos()
Rv = Rv.float()


def sure(f, tekrar=7):
    f()
    olcum = []
    for _ in range(tekrar):
        t0 = time.perf_counter()
        f()
        olcum.append(time.perf_counter() - t0)
    return statistics.median(olcum)


t_el = sure(lambda: rope_gercek(xv, cv, sv, "yari"))
t_mat = sure(lambda: torch.einsum("tij,btj->bti", Rv, xv))
esik("Eleman bazlı ile matris yolu farkı (float32)",
     (rope_gercek(xv, cv, sv, "yari") - torch.einsum("tij,btj->bti", Rv, xv)).abs().max().item(), 1e-4)
print(f"Önbellek: cos+sin {2 * cv.numel() * 4 / 2**20:.1f} MiB; dönme matrisleri {Rv.numel() * 4 / 2**20:.1f} MiB")
print(f"Çarpma+toplama sayısı: eleman bazlı 3*B*T*d = {3 * Bv * Tv * dv / 1e6:.1f} milyon; "
      f"matris 2*B*T*d^2 = {2 * Bv * Tv * dv * dv / 1e6:.1f} milyon (oran {2 * dv / 3:.0f})")
print(f"Süre (B={Bv}, T={Tv}, d={dv}, CPU, medyan): eleman bazlı {t_el * 1e3:.2f} ms, matris {t_mat * 1e3:.2f} ms")

baslik("13. Düşük duyarlıkta konum")
p = torch.arange(4096, 4128, dtype=torch.float32)
print("4096..4127 konumları bfloat16'da kaç farklı değer:", p.to(torch.bfloat16).unique().numel(), "/ 32")
m = torch.tensor(5000.0)
aci_bf = (m.to(torch.bfloat16) * torch.tensor(1.0, dtype=torch.bfloat16)).float()
print(f"m = 5000, theta_0 = 1: bfloat16 açı {aci_bf.item():.1f} rad; "
      f"cos(5000) = {math.cos(5000):.4f}, cos(bf16 açı) = {math.cos(aci_bf.item()):.4f}")
