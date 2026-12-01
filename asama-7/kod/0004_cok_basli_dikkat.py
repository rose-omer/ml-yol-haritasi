"""Ders 0004: çok başlı dikkat ve maskeleme.

MultiHeadAttention sınıfı (sıfırdan), nedensel, dolgu ve belge sınırı maskeleri,
sızıntı testi, NaN sorunu ve nn.MultiheadAttention ile sayısal karşılaştırma.
Yalnız CPU; float64; tohum sabit. Çalıştırma:
  asama-7/.venv-gpu/Scripts/python.exe asama-7/kod/0004_cok_basli_dikkat.py
"""
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_default_dtype(torch.float64)
torch.manual_seed(0)
CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
EPS = 1e-12  # float64 karşılaştırma eşiği


def baslik(s):
    print(f"\n=== {s} ===")


def maxfark(a, b):
    return (a - b).abs().max().item()


# ---------------------------------------------------------------- maskeler
# Kural: maske bool; True = "bu sorgu bu anahtara bakabilir".
def nedensel_maske(T):
    return torch.tril(torch.ones(T, T, dtype=torch.bool))          # (T, T)


def dolgu_maske(uzunluklar, T, sol=False):
    """Anahtar maskesi (B, 1, 1, T). sol=True: dolgu dizinin başında."""
    j = torch.arange(T)[None, :]                                    # (1, T)
    L = torch.tensor(uzunluklar)[:, None]                           # (B, 1)
    gercek = j >= (T - L) if sol else j < L                         # (B, T)
    return gercek[:, None, None, :]


def belge_maske(belge_no):
    """Paketlenmiş dizi: aynı belge VE nedensel. belge_no (B, T) -> (B, 1, T, T)."""
    ayni = belge_no[:, :, None] == belge_no[:, None, :]             # (B, T, T)
    T = belge_no.shape[1]
    return (ayni & nedensel_maske(T))[:, None]


# ---------------------------------------------------------------- sınıf
class MultiHeadAttention(nn.Module):
    def __init__(self, d, h, dropout=0.0, bias=False):
        super().__init__()
        assert d % h == 0, "d, h'ye bölünmeli"
        self.d, self.h, self.dk = d, h, d // h
        self.W_q = nn.Linear(d, d, bias=bias)   # h başlığın W_Q^i'leri yan yana
        self.W_k = nn.Linear(d, d, bias=bias)
        self.W_v = nn.Linear(d, d, bias=bias)
        self.W_o = nn.Linear(d, d, bias=bias)
        self.dropout = nn.Dropout(dropout)       # dikkat dropout'u (A üzerinde)

    def bolu(self, x):
        """(B, T, d) -> (B, h, T, dk)"""
        B, T, _ = x.shape
        return x.view(B, T, self.h, self.dk).transpose(1, 2)

    def forward(self, x_q, x_kv=None, maske=None, guvenli=True):
        x_kv = x_q if x_kv is None else x_kv     # None: öz-dikkat; değilse çapraz dikkat
        B, Tq, _ = x_q.shape
        q = self.bolu(self.W_q(x_q))             # (B, h, Tq, dk)
        k = self.bolu(self.W_k(x_kv))            # (B, h, Tk, dk)
        v = self.bolu(self.W_v(x_kv))            # (B, h, Tk, dk)
        S = q @ k.transpose(-2, -1) / math.sqrt(self.dk)   # (B, h, Tq, Tk)
        if maske is not None:
            S = S.masked_fill(~maske, float("-inf"))
        A = torch.softmax(S, dim=-1)
        if maske is not None and guvenli:
            # Tümü maskeli satırda softmax 0/0 = NaN verir; o satırı sıfırla.
            bos = ~maske.any(dim=-1, keepdim=True)
            A = A.masked_fill(bos, 0.0)
        self.son_A = A                           # inceleme için (dropout öncesi)
        A = self.dropout(A)
        O = A @ v                                # (B, h, Tq, dk)
        O = O.transpose(1, 2).contiguous().view(B, Tq, self.d)  # başlıkları birleştir
        return self.W_o(O)


# ================================================================ 1
baslik("1. Elle örnek: T=3, d=4, h=2, d_k=2, bütün W = I, nedensel maske")
X = torch.tensor([[1., 0., 0., 1.],
                  [0., 1., 1., 0.],
                  [1., 1., 0., 0.]])[None]       # (1, 3, 4)
m2 = MultiHeadAttention(4, 2)
m1 = MultiHeadAttention(4, 1)
for m in (m1, m2):
    for lin in (m.W_q, m.W_k, m.W_v, m.W_o):
        nn.init.eye_(lin.weight)
M3 = nedensel_maske(3)
with torch.no_grad():
    Y2 = m2(X, maske=M3)
    A2 = m2.son_A[0]
    Y1 = m1(X, maske=M3)
    A1 = m1.son_A[0]
torch.set_printoptions(precision=4, sci_mode=False)
print("başlık 1 dikkat matrisi:\n", A2[0])
print("başlık 2 dikkat matrisi:\n", A2[1])
print("iki başlık çıktısı Y (W_O = I):\n", Y2[0])
print("tek başlık (d_k=4) dikkat matrisi:\n", A1[0])
print("tek başlık çıktısı:\n", Y1[0])

# ================================================================ 2
baslik("2. Şekil dönüşümü: view/transpose ile tek çarpım = başlık başlık döngü")
B, T, d, h = 2, 5, 12, 3
dk = d // h
mha = MultiHeadAttention(d, h)
x = torch.randn(B, T, d)
with torch.no_grad():
    q = mha.W_q(x)
    print("x:", tuple(x.shape), "-> W_q(x):", tuple(q.shape),
          "-> view:", tuple(q.view(B, T, h, dk).shape),
          "-> transpose(1,2):", tuple(mha.bolu(q).shape))
    S = mha.bolu(q) @ mha.bolu(mha.W_k(x)).transpose(-2, -1)
    print("skor S:", tuple(S.shape))
    y = mha(x)
    # Döngü: i. başlık W_Q'nun i. sütun bloğunu (dk sütun) kullanır.
    Wq, Wk, Wv, Wo = (l.weight.T for l in (mha.W_q, mha.W_k, mha.W_v, mha.W_o))
    bas = []
    for i in range(h):
        s = slice(i * dk, (i + 1) * dk)
        Qi, Ki, Vi = x @ Wq[:, s], x @ Wk[:, s], x @ Wv[:, s]
        bas.append(torch.softmax(Qi @ Ki.transpose(-2, -1) / math.sqrt(dk), -1) @ Vi)
    y_dongu = torch.cat(bas, dim=-1) @ Wo
print(f"en büyük fark (döngü - toplu): {maxfark(y, y_dongu):.2e}  "
      f"eşik {EPS:.0e}: {'GEÇTİ' if maxfark(y, y_dongu) < EPS else 'KALDI'}")
print("transpose sonrası contiguous mi?", mha.bolu(q).is_contiguous(),
      "| transpose+contiguous sonrası:", mha.bolu(q).transpose(1, 2).contiguous().is_contiguous())

# ================================================================ 3
baslik("3. Parametre sayısı: 4d^2, h'den bağımsız")
d = 64
for h in (1, 2, 4, 8, 16):
    n0 = sum(p.numel() for p in MultiHeadAttention(d, h).parameters())
    n1 = sum(p.numel() for p in MultiHeadAttention(d, h, bias=True).parameters())
    print(f"d={d} h={h:2d} d_k={d // h:2d}: sapmasız {n0} (4d^2={4 * d * d}), "
          f"sapmalı {n1} (4d^2+4d={4 * d * d + 4 * d})")

# ================================================================ 4
baslik("4. Nedensel maske: üst üçgen -inf, softmax'ta tam sıfır")
S = torch.randn(4, 4)
Sm = S.masked_fill(~nedensel_maske(4), float("-inf"))
print("maskeli skor:\n", Sm)
P = torch.softmax(Sm, -1)
print("softmax:\n", P)
print("üst üçgen tam olarak 0 mı?", bool((P.triu(1) == 0).all()),
      "| satır toplamları:", P.sum(-1))

# ================================================================ 5
baslik("5. Sızıntı testi: gelecek token değişince geçmiş çıktılar değişmez")
torch.manual_seed(1)
B, T, d, h = 2, 8, 32, 4
mha = MultiHeadAttention(d, h).eval()
x = torch.randn(B, T, d)
t0 = 5
x2 = x.clone()
x2[:, t0:] = torch.randn(B, T - t0, d)          # t0 ve sonrası değişti
with torch.no_grad():
    yN, yN2 = mha(x, maske=nedensel_maske(T)), mha(x2, maske=nedensel_maske(T))
    yC, yC2 = mha(x), mha(x2)                    # maskesiz (çift yönlü)
gN = maxfark(yN[:, :t0], yN2[:, :t0])
gC = maxfark(yC[:, :t0], yC2[:, :t0])
print(f"nedensel: konum < {t0} en büyük fark = {gN:.2e}  "
      f"eşik {EPS:.0e}: {'GEÇTİ' if gN < EPS else 'KALDI'}")
print(f"nedensel: konum >= {t0} en büyük fark = {maxfark(yN[:, t0:], yN2[:, t0:]):.2e} (değişmesi beklenir)")
print(f"maskesiz: konum < {t0} en büyük fark = {gC:.2e} (sızıntı var)")


def bagimlilik(mha, x, maske):
    """D[t, s] = ||d y_t / d x_s||_F (B=1). Nedenselde s > t için 0 olmalı."""
    T = x.shape[1]
    J = torch.autograd.functional.jacobian(lambda z: mha(z, maske=maske)[0], x)[:, :, 0]
    return J.pow(2).sum(dim=(1, 3)).sqrt()      # (T, T)


x1 = x[:1].clone()
D_n = bagimlilik(mha, x1, nedensel_maske(T))
D_c = bagimlilik(mha, x1, None)
ust = D_n.triu(1)
print(f"Jacobian: nedensel üst üçgen en büyük = {ust.max().item():.2e}, "
      f"alt üçgen (köşegen dahil) en küçük = {D_n[nedensel_maske(T)].min().item():.2e}; "
      f"maskesiz üst üçgen en küçük = {D_c.triu(1)[D_c.triu(1) > 0].min().item():.2e}")

# ================================================================ 6
baslik("6. Öğretmen zorlaması: tek geçişte T tahmin = T ayrı önek geçişi")
with torch.no_grad():
    y_tum = mha(x1, maske=nedensel_maske(T))     # bir geçiş, T konum
    y_tek = torch.stack([mha(x1[:, :t + 1], maske=nedensel_maske(t + 1))[0, t]
                         for t in range(T)])     # T geçiş, her biri son konum
g = maxfark(y_tum[0], y_tek)
print(f"en büyük fark = {g:.2e}  eşik {EPS:.0e}: {'GEÇTİ' if g < EPS else 'KALDI'}")
print("toplam skor sayısı: paralel", T * T, "| önek geçişleri", sum((t + 1) ** 2 for t in range(T)))

# ================================================================ 7
baslik("7. Dolgu maskesi ve nedensel maskeyle birleştirme (sağ dolgu)")
uz = [8, 5]
xp = x.clone()
xp[1, 5:] = 1e3                                   # dolgu konumlarına çöp değer
Mpad = dolgu_maske(uz, T)                         # (2, 1, 1, 8)
Mbir = nedensel_maske(T) & Mpad                   # broadcast -> (2, 1, 8, 8)
print("şekiller: nedensel", tuple(nedensel_maske(T).shape), "dolgu", tuple(Mpad.shape),
      "birleşik", tuple(Mbir.shape))
print("dizi 2 birleşik maske (1 = bakabilir):\n", Mbir[1, 0].int())
with torch.no_grad():
    yb = mha(xp, maske=Mbir)
    ytek = mha(xp[1:, :5], maske=nedensel_maske(5))
g = maxfark(yb[1, :5], ytek[0])
print(f"dizi 2 gerçek konumlar: batch içi - tek başına = {g:.2e}  "
      f"eşik {EPS:.0e}: {'GEÇTİ' if g < EPS else 'KALDI'}")
with torch.no_grad():
    yn = mha(xp, maske=nedensel_maske(T))
print(f"yalnız nedensel maske (dolgu maskesi yok): fark = {maxfark(yn[1, :5], ytek[0]):.2e}")
print("not: sağ dolguda nedensel maske gerçek konumları zaten korur; "
      "dolgu satırları kayıpta atılır.")
with torch.no_grad():
    yb_cift = mha(xp, maske=Mpad)                 # çift yönlü + dolgu maskesi
    ytek_cift = mha(xp[1:, :5])                   # çift yönlü, dizi tek başına
    yb_cift_maskesiz = mha(xp)                    # çift yönlü, maske yok
g = maxfark(yb_cift[1, :5], ytek_cift[0])
print(f"çift yönlü + dolgu maskesi: fark = {g:.2e}  eşik {EPS:.0e}: {'GEÇTİ' if g < EPS else 'KALDI'}")
print(f"çift yönlü, dolgu maskesi yok: fark = {maxfark(yb_cift_maskesiz[1, :5], ytek_cift[0]):.2e}")

# ================================================================ 8
baslik("8. Tümü -inf satır: NaN ve çözümü (sol dolgu)")
uz = [8, 5]
Msol = nedensel_maske(T) & dolgu_maske(uz, T, sol=True)
print("dizi 2 sol dolgu birleşik maske:\n", Msol[1, 0].int())
print("boş satır sayısı (dizi 2):", int((~Msol[1, 0].any(-1)).sum()))
with torch.no_grad():
    y_nan = mha(x, maske=Msol, guvenli=False)
    print("guvenli=False: NaN içeren konum sayısı (dizi 2):",
          int(torch.isnan(y_nan[1]).any(-1).sum()), "/", T)
    # İkinci katman: dolgu satırları anahtar olarak maskeli, ama 0 * NaN = NaN
    y_nan2 = mha(y_nan, maske=Msol, guvenli=False)
    print("ikinci katmandan sonra NaN içeren konum (dizi 2):",
          int(torch.isnan(y_nan2[1]).any(-1).sum()), "/", T,
          "| dizi 1:", int(torch.isnan(y_nan2[0]).any(-1).sum()), "/", T)
    y_ok = mha(mha(x, maske=Msol), maske=Msol)
    print("guvenli=True, iki katman: NaN sayısı =", int(torch.isnan(y_ok).sum()))
    # Çözüm 2: -inf yerine dtype'ın en küçük sonlu değeri
    q_, k_, v_ = mha.bolu(mha.W_q(x)), mha.bolu(mha.W_k(x)), mha.bolu(mha.W_v(x))
    S_ = (q_ @ k_.transpose(-2, -1) / math.sqrt(mha.dk)).masked_fill(~Msol, torch.finfo(x.dtype).min)
    A_ = torch.softmax(S_, -1)
    print("finfo.min ile: NaN =", int(torch.isnan(A_).sum()),
          "| boş satırın ağırlıkları:", A_[1, 0, 0].numpy().round(4))
    o_sdpa = F.scaled_dot_product_attention(q_, k_, v_, attn_mask=Msol)
    print("F.scaled_dot_product_attention (bool maske, True=bak): NaN =",
          int(torch.isnan(o_sdpa).sum()),
          "| boş satırların çıktısı en büyük |değer| =", o_sdpa[1, :, :3].abs().max().item())

# ================================================================ 9
baslik("9. Paketlenmiş dizi: belge sınırı maskesi")
belge = torch.tensor([[0, 0, 0, 1, 1, 2, 2, 2]])
Mb = belge_maske(belge)
print("belge maskesi (1 = bakabilir):\n", Mb[0, 0].int())
with torch.no_grad():
    yp = mha(x1, maske=Mb)
    parca = [mha(x1[:, belge[0] == b], maske=nedensel_maske(int((belge[0] == b).sum())))[0]
             for b in belge[0].unique()]
    yp_ayri = torch.cat(parca)
    yp_yalniz_nedensel = mha(x1, maske=nedensel_maske(T))
g = maxfark(yp[0], yp_ayri)
print(f"paket + belge maskesi - belgeler ayrı ayrı = {g:.2e}  "
      f"eşik {EPS:.0e}: {'GEÇTİ' if g < EPS else 'KALDI'}")
print(f"yalnız nedensel maske (belge sınırı yok): fark = {maxfark(yp_yalniz_nedensel[0], yp_ayri):.2e}")

# ================================================================ 10
baslik("10. Öz-dikkat ve çapraz dikkat")
torch.manual_seed(2)
xq = torch.randn(2, 4, 32)          # kod çözücü: Tq = 4
bellek = torch.randn(2, 6, 32)      # kodlayıcı çıktısı: Tk = 6
with torch.no_grad():
    yc = mha(xq, bellek)
print("çapraz dikkat: sorgu", tuple(xq.shape), "bellek", tuple(bellek.shape),
      "-> çıktı", tuple(yc.shape), "| A", tuple(mha.son_A.shape))

# ================================================================ 11
baslik("11. nn.MultiheadAttention ile sayısal karşılaştırma")
B, T, d, h = 2, 8, 32, 4
ref = nn.MultiheadAttention(d, h, bias=False, batch_first=True).eval()
with torch.no_grad():
    ref.in_proj_weight.copy_(torch.cat([mha.W_q.weight, mha.W_k.weight, mha.W_v.weight]))
    ref.out_proj.weight.copy_(mha.W_o.weight)
uz = [8, 5]
Mbir = nedensel_maske(T) & dolgu_maske(uz, T)
with torch.no_grad():
    y_biz = mha(x, maske=Mbir)
    A_biz = mha.son_A
    # PyTorch kuralı TERS: attn_mask ve key_padding_mask'te True = "BAKMA".
    y_ref, A_ref = ref(x, x, x, attn_mask=~nedensel_maske(T),
                       key_padding_mask=~dolgu_maske(uz, T)[:, 0, 0],
                       need_weights=True, average_attn_weights=False)
gy = maxfark(y_biz, y_ref)
gA = maxfark(A_biz, A_ref)
print(f"öz-dikkat (nedensel + dolgu): çıktı farkı {gy:.2e}, dikkat farkı {gA:.2e}  "
      f"eşik {EPS:.0e}: {'GEÇTİ' if max(gy, gA) < EPS else 'KALDI'}")
with torch.no_grad():
    yc_ref, _ = ref(xq, bellek, bellek, need_weights=False)
g = maxfark(yc, yc_ref)
print(f"çapraz dikkat: çıktı farkı {g:.2e}  eşik {EPS:.0e}: {'GEÇTİ' if g < EPS else 'KALDI'}")
with torch.no_grad():
    q_, k_, v_ = mha.bolu(mha.W_q(x)), mha.bolu(mha.W_k(x)), mha.bolu(mha.W_v(x))
    o = F.scaled_dot_product_attention(q_, k_, v_, attn_mask=Mbir)
    y_sdpa = mha.W_o(o.transpose(1, 2).reshape(B, T, d))
    o2 = F.scaled_dot_product_attention(q_, k_, v_, is_causal=True)
    y_sdpa2 = mha.W_o(o2.transpose(1, 2).reshape(B, T, d))
g1 = maxfark(y_biz, y_sdpa)
g2 = maxfark(mha(x, maske=nedensel_maske(T)), y_sdpa2)
print(f"F.scaled_dot_product_attention (bool, True=bak): fark {g1:.2e}; "
      f"is_causal=True: fark {g2:.2e}  eşik {EPS:.0e}: "
      f"{'GEÇTİ' if max(g1, g2) < EPS else 'KALDI'}")

# ================================================================ 12
baslik("12. Dikkat dropout'u")
torch.manual_seed(3)
mdo = MultiHeadAttention(d, h, dropout=0.1)
with torch.no_grad():
    for lin, kaynak in zip((mdo.W_q, mdo.W_k, mdo.W_v, mdo.W_o),
                           (mha.W_q, mha.W_k, mha.W_v, mha.W_o)):
        lin.weight.copy_(kaynak.weight)
    mdo.train()
    S_ = torch.softmax(torch.randn(1, h, T, T), -1)
    Ad = mdo.dropout(S_)
    print("eğitim modu, p=0.1: sıfırlanan oran =", round((Ad == 0).double().mean().item(), 4),
          "| tutulanların ölçeği =", round((Ad[Ad > 0] / S_[Ad > 0]).mean().item(), 4),
          "(1/q =", round(1 / 0.9, 4), ")")
    print("tek örnekte satır toplamları (1'den sapar):", Ad[0, 0].sum(-1).numpy().round(3))
    cok = torch.stack([mdo.dropout(S_) for _ in range(20000)]).mean(0)
    print(f"20000 örnek ortalaması - A en büyük fark: {maxfark(cok, S_):.4f} (beklenen değer A)")
    mdo.eval()
    e1, e2 = mdo(x, maske=nedensel_maske(T)), mdo(x, maske=nedensel_maske(T))
    print(f"değerlendirme modu: iki çağrı farkı {maxfark(e1, e2):.2e}, "
          f"dropoutsuz modelle fark {maxfark(e1, mha(x, maske=nedensel_maske(T))):.2e}")

# ================================================================ şekiller
fig, ax = plt.subplots(1, 4, figsize=(14, 3.8))
paneller = [
    (nedensel_maske(8), "Nedensel (T=8)"),
    (Mbir[1, 0], "Nedensel + sağ dolgu (uzunluk 5)"),
    (Msol[1, 0], "Nedensel + sol dolgu (uzunluk 5)"),
    (Mb[0, 0], "Belge sınırı (3 + 2 + 3)"),
]
for a, (m, t) in zip(ax, paneller):
    a.imshow(m.int().numpy(), cmap="Blues", vmin=-0.3, vmax=1.2)
    a.set_title(t, fontsize=10)
    a.set_xlabel("anahtar j")
    a.set_ylabel("sorgu i")
    a.set_xticks(range(8))
    a.set_yticks(range(8))
bos = (~Msol[1, 0].any(-1)).nonzero().flatten()
for i in bos:
    ax[2].text(7.6, int(i), "NaN", color="crimson", fontsize=8, va="center")
fig.suptitle("Maske türleri (koyu = bakabilir, açık = -inf)", fontsize=11)
fig.tight_layout()
fig.savefig(CIKTI / "0004_maskeler.png", dpi=110)

fig, ax = plt.subplots(1, 2, figsize=(9, 4))
for a, (D, t) in zip(ax, [(D_n, "Nedensel maske"), (D_c, "Maskesiz (çift yönlü)")]):
    im = a.imshow(D.numpy(), cmap="viridis")
    a.set_title(t + r": $\|\partial y_t/\partial x_s\|_F$", fontsize=10)
    a.set_xlabel("girdi konumu s")
    a.set_ylabel("çıktı konumu t")
    fig.colorbar(im, ax=a, fraction=0.046)
fig.tight_layout()
fig.savefig(CIKTI / "0004_sizinti.png", dpi=110)
print("\nşekiller:", "cikti/0004_maskeler.png", "cikti/0004_sizinti.png")
print("sürümler: torch", torch.__version__)
