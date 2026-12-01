"""Ders 0006 — RoPE ile bağlam uzatma.

Ders 0005'teki RoPE burada yeniden kurulur (paralel yazım: aynı arayüz).
Sonra PI, NTK-farkında ölçekleme ve YaRN eklenir; açı kapsamı, sönüm eğrisi,
PI ara değerleme sınırı, HF transformers karşılaştırması ve kayan pencere ölçülür.
Yalnız CPU, float64, tohum sabit. Çalıştırma yaklaşık 12 saniye sürer.
"""
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.stdout.reconfigure(encoding="utf-8")   # Windows konsolunda Türkçe harfler için
torch.manual_seed(0)
torch.set_default_dtype(torch.float64)
CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)


# ---------------------------------------------------------------- 1. RoPE
def frekanslar(d, b=10000.0):
    """theta_i = b^(-2i/d), i = 0 .. d/2-1 (RoFormer §3.2, (15); 0'dan sayılır)."""
    i = torch.arange(d // 2, dtype=torch.float64)
    return b ** (-2.0 * i / d)


def rope_gercek(x, konum, theta, olcek=1.0):
    """Gerçek yol: bitişik çift (x0,x1), (x2,x3), ... düzeni; cos/sin önbelleği.
    x: (..., T, d), konum: (T,) gerçek sayı olabilir, theta: (d/2,).
    olcek: YaRN'ın sqrt(1/t) çarpanı (cos ve sin ile birlikte uygulanır)."""
    aci = konum[:, None] * theta[None, :]           # (T, d/2): m * theta_i
    cos, sin = torch.cos(aci) * olcek, torch.sin(aci) * olcek
    x_cift, x_tek = x[..., 0::2], x[..., 1::2]      # çiftin 1. ve 2. elemanı
    y = torch.empty_like(x)
    y[..., 0::2] = x_cift * cos - x_tek * sin       # 2x2 dönme matrisinin 1. satırı
    y[..., 1::2] = x_cift * sin + x_tek * cos       # 2. satırı
    return y


def rope_karmasik(x, konum, theta):
    """Karmaşık yol: (x0 + i x1) e^{i m theta_i}."""
    z = torch.complex(x[..., 0::2], x[..., 1::2])
    z = z * torch.exp(1j * konum[:, None] * theta[None, :])
    y = torch.empty_like(x)
    y[..., 0::2], y[..., 1::2] = z.real, z.imag
    return y


# ---------------------------------------------------------------- 2. Ölçekleme
def rampa(r, alfa=1.0, beta=32.0):
    """YaRN (11): r < alfa -> 0, r > beta -> 1, arada doğrusal."""
    return torch.clamp((r - alfa) / (beta - alfa), 0.0, 1.0)


def olcekle(yontem, d, b, T, s, alfa=1.0, beta=32.0):
    """Döndürür: (theta', sqrt(1/t)). PI konumu m/s yapar; bu theta/s ile aynıdır."""
    theta = frekanslar(d, b)
    if yontem == "temel":
        return theta, 1.0
    if yontem == "PI":
        return theta / s, 1.0
    if yontem == "NTK":
        b_yeni = b * s ** (d / (d - 2))              # YaRN (19), (22)
        return frekanslar(d, b_yeni), 1.0
    if yontem == "YaRN":
        lam = 2 * math.pi / theta                    # dalga boyu, YaRN (8)
        g = rampa(T / lam, alfa, beta)               # r = T / lambda, YaRN (10)
        theta_yeni = (1 - g) * theta / s + g * theta # YaRN (13)
        return theta_yeni, 0.1 * math.log(s) + 1.0   # YaRN (15)
    raise ValueError(yontem)


def gorulmemis_oran(theta, theta_yeni, T, T_yeni):
    """Her boyut için: 0..T'-1 konumlarından kaçının açısı eğitimde görülmedi?
    Varsayım: eğitim konumları sürekli [0, T) aralığıdır; görülen açı [0, T*theta_i].
    T*theta_i >= 2*pi ise boyut tam tur atmıştır; her açı görülmüştür."""
    m = torch.arange(T_yeni, dtype=torch.float64)[:, None]
    aci = torch.remainder(m * theta_yeni[None, :], 2 * math.pi)
    A = T * theta                                    # eğitimde görülen en büyük açı
    tam_tur = A >= 2 * math.pi
    disarida = (aci > A[None, :] + 1e-12) & ~tam_tur[None, :]
    return disarida.double().mean(dim=0)             # (d/2,)


YONTEMLER = ["temel", "PI", "NTK", "YaRN"]

print("=== 1. RoPE iki yol: karmaşık ve gerçek (Ders 0005'in aynısı) ===")
d, n_tok = 64, 16
x = torch.randn(2, n_tok, d)
konum = torch.arange(n_tok, dtype=torch.float64)
th = frekanslar(d)
fark = (rope_gercek(x, konum, th) - rope_karmasik(x, konum, th)).abs().max().item()
print(f"iki yolun en büyük farkı: {fark:.2e}   (eşik 1e-12)")
q, k = torch.randn(d), torch.randn(d)
def skor(m, n, theta, olcek=1.0):
    qm = rope_gercek(q[None], torch.tensor([float(m)]), theta, olcek)[0]
    kn = rope_gercek(k[None], torch.tensor([float(n)]), theta, olcek)[0]
    return (qm @ kn).item()
print(f"q_5.k_2 = {skor(5, 2, th):.6f}   q_105.k_102 = {skor(105, 102, th):.6f}")

print()
print("=== 2. Elle örnek: d=8, b=10000, T=512, s=4 (T'=2048), alfa=1, beta=32 ===")
d, b, T, s = 8, 10000.0, 512, 4
th = frekanslar(d, b)
lam = 2 * math.pi / th
r = T / lam
print("i      theta        lambda        r=T/lambda   gamma")
for i in range(d // 2):
    print(f"{i}  {th[i].item():10.6f}  {lam[i].item():12.4f}  {r[i].item():12.5f}  {rampa(r)[i].item():.5f}")
print(f"NTK yeni taban b' = b*s^(d/(d-2)) = {b * s ** (d / (d - 2)):.2f}")
print("theta' (her yöntem):")
for y in YONTEMLER:
    t_, kok = olcekle(y, d, b, T, s)
    print(f"  {y:5s} " + "  ".join(f"{v:.7f}" for v in t_.tolist()) + f"   sqrt(1/t)={kok:.6f}")
print("en büyük açı (m = T'-1 = 2047) / eğitimde görülen en büyük açı (T*theta):")
for y in YONTEMLER:
    t_, _ = olcekle(y, d, b, T, s)
    oran = (T * s - 1) * t_ / (T * th)
    print(f"  {y:5s} " + "  ".join(f"{v:8.4f}" for v in oran.tolist()))
print("görülmemiş açı oranı (0..2047 konumları; tam tur atan boyut 0):")
for y in YONTEMLER:
    t_, _ = olcekle(y, d, b, T, s)
    print(f"  {y:5s} " + "  ".join(f"{v:.4f}" for v in gorulmemis_oran(th, t_, T, T * s).tolist()))

print()
print("=== 3. d=128, b=10000, T=2048, s=4: 4T'de açı eğitimde görülen aralıkta mı? ===")
d, b, T, s = 128, 10000.0, 2048, 4
th = frekanslar(d, b)
i_esik = (d / 2) * math.log(T / (2 * math.pi)) / math.log(b)
print(f"lambda_i > T koşulu: i > (d/2) ln(T/2pi)/ln b = {i_esik:.3f}  ->  "
      f"{d // 2 - math.floor(i_esik) - 1} boyut tam tur atmaz")
oranlar = {}
for y in YONTEMLER:
    t_, _ = olcekle(y, d, b, T, s)
    o = gorulmemis_oran(th, t_, T, T * s)
    oranlar[y] = o
    print(f"{y:5s}: dışarıda kalan boyut {int((o > 0).sum()):2d} / {d // 2}   "
          f"en büyük görülmemiş oran {o.max().item():.4f}   (eşik: 0 boyut)")
t_ntk, _ = olcekle("NTK", d, b, T, s)
carpan = (t_ntk / th) * s                            # s^(1 - 2i/(d-2)): dış değerleme çarpanı
dis = (oranlar["NTK"] > 0).nonzero().flatten()
print(f"NTK dışarıdaki boyutlar: i = {dis.min().item()} .. {dis.max().item()}; "
      f"açı çarpanı s*theta'/theta bu aralıkta {carpan[dis].max().item():.4f} .. {carpan[dis].min().item():.4f}")
print(f"NTK en düşük frekans: theta'_63/theta_63 = {(t_ntk[-1] / th[-1]).item():.6f} (1/s = {1 / s})")
print(f"NTK en yüksek frekans: theta'_0/theta_0 = {(t_ntk[0] / th[0]).item():.6f}")
t_yarn, kok = olcekle("YaRN", d, b, T, s)
g = rampa(T * th / (2 * math.pi))
print(f"YaRN: gamma=0 (tam PI) {int((g == 0).sum())} boyut, gamma=1 (dokunma) {int((g == 1).sum())} boyut, "
      f"arada {int(((g > 0) & (g < 1)).sum())} boyut")

print()
print("=== 4. Göreli konum özelliği her yöntemde korunur; YaRN sıcaklığı ===")
q, k = torch.randn(d), torch.randn(d)
for y in YONTEMLER:
    t_, kok = olcekle(y, d, b, T, s)
    a1, a2 = skor(5000, 4000, t_, kok), skor(7000, 6000, t_, kok)
    print(f"{y:5s}: q_5000.k_4000 = {a1:+.8f}   q_7000.k_6000 = {a2:+.8f}   fark {abs(a1 - a2):.1e}")
a_yarn = skor(5000, 4000, t_yarn, kok)
a_yarn_sicaksiz = skor(5000, 4000, t_yarn, 1.0)
print(f"sqrt(1/t) = 0.1 ln 4 + 1 = {kok:.6f};  1/t = {kok ** 2:.6f}")
print(f"ölçekli skor / ölçeksiz skor = {a_yarn / a_yarn_sicaksiz:.6f}")

print()
print("=== 5. HF transformers karşılaştırması (rope_init fonksiyonları, float32) ===")
import transformers
from transformers import LlamaConfig
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
print(f"transformers {transformers.__version__}, torch {torch.__version__}")


def hf(rp, maxpos, **kw):
    c = LlamaConfig(hidden_size=4096, num_attention_heads=32, head_dim=d,
                    max_position_embeddings=maxpos, rope_parameters=rp)
    f, a = ROPE_INIT_FUNCTIONS[rp["rope_type"]](c, "cpu", **kw)
    return f.double(), a


def bagil(a, b_):
    return ((a - b_).abs() / b_.abs()).max().item()


f_lin, _ = hf({"rope_type": "linear", "rope_theta": b, "factor": float(s)}, T * s)
f_dyn, _ = hf({"rope_type": "dynamic", "rope_theta": b, "factor": 1.0}, T, seq_len=T * s)
f_yarn, a_hf = hf({"rope_type": "yarn", "rope_theta": b, "factor": float(s),
                   "original_max_position_embeddings": T}, T * s)
print(f"PI   / HF 'linear'             : en büyük bağıl fark {bagil(olcekle('PI', d, b, T, s)[0], f_lin):.1e}")
print(f"NTK  / HF 'dynamic' (T'=8192)  : en büyük bağıl fark {bagil(t_ntk, f_dyn):.1e}")
print(f"YaRN / HF 'yarn' (makale (11)) : en büyük bağıl fark {bagil(t_yarn, f_yarn):.1e}")
# HF rampayı r'ye göre değil, boyut indisine göre doğrusal kurar (taban/tavan yuvarlamalı).
i = torch.arange(d // 2, dtype=torch.float64)
i_dus = math.floor((d * math.log(T / (32 * 2 * math.pi))) / (2 * math.log(b)))   # r = 32 olan indis
i_yuk = math.ceil((d * math.log(T / (1 * 2 * math.pi))) / (2 * math.log(b)))     # r = 1 olan indis
g_ind = 1 - torch.clamp((i - i_dus) / (i_yuk - i_dus), 0, 1)
t_ind = (1 - g_ind) * th / s + g_ind * th
print(f"rampa indisi: r=32 -> i={i_dus}, r=1 -> i={i_yuk}")
print(f"YaRN / HF 'yarn' (indise göre rampa): en büyük bağıl fark {bagil(t_ind, f_yarn):.1e}")
print(f"HF attention_factor = {a_hf:.6f}  (bizim sqrt(1/t) = {kok:.6f})")

print()
print("=== 6. PI makalesi Teorem 2.1: ara değerleme sınırı ve dış değerleme ===")
c = 10000.0
toplam = (th ** 2).sum().item()
print(f"sum theta_j^2           = {toplam:.6f}")
print(f"1/(1 - c^(-4/d))        = {1 / (1 - c ** (-4 / d)):.6f}")
print(f"d/(4 ln c) (makale (14)) = {d / (4 * math.log(c)):.6f}")
# Rastgele h_j ile a(D) = Re sum h_j e^{i D theta_j}; birim aralıkta doğrusal ara değerleme hatası.
h = torch.complex(torch.randn(d // 2), torch.randn(d // 2))
hmax = h.abs().max().item()
def a_fonk(Dpos, theta=th):
    return (h[None, :] * torch.exp(1j * Dpos[:, None] * theta[None, :])).real.sum(dim=1)
s1 = torch.arange(0, 2048, dtype=torch.float64)
ince = torch.linspace(0, 1, 65)[1:-1]
en_buyuk = 0.0
for parca in torch.split(s1, 256):
    sp = (parca[:, None] + ince[None, :]).flatten()
    a_ara = a_fonk(sp).reshape(len(parca), -1)
    a_sol, a_sag = a_fonk(parca), a_fonk(parca + 1)
    dogrusal = a_sol[:, None] * (1 - ince[None, :]) + a_sag[:, None] * ince[None, :]
    en_buyuk = max(en_buyuk, (a_ara - dogrusal).abs().max().item())
duzgun = hmax / (8 * (1 - c ** (-4 / d)))
makale = d * hmax / (32 * math.log(c))
print(f"max|h| = {hmax:.4f}")
print(f"ölçülen en büyük |a - a_lineer| (D in [0,2048], 63 ara nokta) = {en_buyuk:.4f}")
print(f"düzeltilmiş sınır max|h|/(8(1-c^(-4/d))) = {duzgun:.4f}   sınırı aşmaz: {en_buyuk <= duzgun}")
print(f"makalenin sınırı d max|h|/(32 ln c)       = {makale:.4f}")
# Dış değerleme: PI Ek C.1'deki deney (en küçük kareler ile a(D)'yi gürültüye uydur).
torch.manual_seed(1)
xs = torch.arange(0, T, dtype=torch.float64)
y = torch.randn(T)
def taban(Dpos, theta=th):
    xf = Dpos[:, None] * theta[None, :]
    return torch.cat([xf.sin(), xf.cos()], dim=1)
katsayi = torch.linalg.lstsq(taban(xs), y[:, None]).solution[:, 0]
x_genis = torch.arange(0, 4 * T, dtype=torch.float64)
a_genis = taban(x_genis) @ katsayi
x_ara = torch.arange(25, 75, 0.125)
a_ara = taban(x_ara) @ katsayi
print(f"uydurulan a(D): max|a| D<T = {a_genis[:T].abs().max().item():.2f}, "
      f"T<=D<2T = {a_genis[T:2 * T].abs().max().item():.2f}, "
      f"2T<=D<4T = {a_genis[2 * T:].abs().max().item():.2f}")
print(f"en büyük |katsayı| = {katsayi.abs().max().item():.3e}  (düşük frekans sütunları [0,T)'de neredeyse aynı)")
print(f"aynı a(D), D in [25,75] adım 0.125 (ara değerleme): max|a| = {a_ara.abs().max().item():.2f}")

print()
print("=== 7. Sönüm eğrisi: q=k=1, a(D) = (2/d) sum cos(D theta'_i) ===")
D = torch.arange(0, 4 * T, dtype=torch.float64)
egriler = {}
for y_ in YONTEMLER:
    t_, kok_ = olcekle(y_, d, b, T, s)
    egriler[y_] = (2.0 / d) * torch.cos(D[:, None] * t_[None, :]).sum(dim=1)
egriler["YaRN 1/t"] = egriler["YaRN"] * kok ** 2
noktalar = [1, 8, 64, 512, 2047, 4096, 8191]
print("yöntem     " + " ".join(f"D={n:<6d}" for n in noktalar))
for y_, e in egriler.items():
    print(f"{y_:9s} " + " ".join(f"{e[n].item():8.4f}" for n in noktalar))
print("yerel ayırt etme 1 - a(1):  " +
      "  ".join(f"{y_}={1 - egriler[y_][1].item():.5f}" for y_ in YONTEMLER))
pi_kontrol = (egriler["PI"][::4][:T] - egriler["temel"][:T]).abs().max().item()
print(f"PI eğrisi a_PI(4D) = a_temel(D) denetimi: en büyük fark {pi_kontrol:.1e}")

print()
print("=== 8. Taban seçimi: d=128, eğitim uzunluğu T=8192 ===")
for b_ in [10000.0, 500000.0, 1000000.0]:
    th_ = frekanslar(128, b_)
    lam_ = 2 * math.pi / th_
    print(f"b={b_:>9.0f}: en büyük dalga boyu {lam_.max().item():12.1f}   "
          f"tam tur atmayan boyut (lambda > 8192) {int((lam_ > 8192).sum()):2d} / 64   "
          f"(lambda > 131072) {int((lam_ > 131072).sum()):2d} / 64")
    a_ = lambda D_: (2.0 / 128) * torch.cos(D_ * th_).sum().item()
    print(f"           q=k=1 skoru a(D)/d: D=512 {a_(512):.4f}  D=8191 {a_(8191):.4f}  D=131071 {a_(131071):.4f}")

print()
print("=== 9. Kayan pencere maskesi (8 token, W=3, çökme noktası 1) ve KV belleği ===")
def kayan_maske(T, W, n_cokme=0):
    """True = dikkat edilir. Nedensel + son W konum + ilk n_cokme konum."""
    i_ = torch.arange(T)[:, None]
    j_ = torch.arange(T)[None, :]
    nedensel = j_ <= i_
    pencere = (i_ - j_) < W
    cokme = j_ < n_cokme
    return nedensel & (pencere | cokme)
mask = kayan_maske(8, 3, 1)
for satir in mask.int().tolist():
    print("  " + " ".join(str(v) for v in satir))
M_, H_, dh, bayt = 32, 32, 128, 2
token_basi = 2 * M_ * H_ * dh * bayt
print(f"token başına KV: 2*M*H*d_h*bayt = {token_basi} bayt = {token_basi / 2 ** 20:.2f} MiB")
for T_, ad in [(32768, "tam dikkat T=32768"), (4096 + 4, "pencere W=4096 + 4 çökme")]:
    print(f"  {ad:28s}: {token_basi * T_ / 2 ** 30:7.3f} GiB")

# ---------------------------------------------------------------- Grafikler
renk = {"temel": "#555555", "PI": "#1f5fbf", "NTK": "#c2571a", "YaRN": "#1a7f37", "YaRN 1/t": "#7a3fb5"}
ii = np.arange(d // 2)
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for y_ in YONTEMLER:
    t_, _ = olcekle(y_, d, b, T, s)
    ax[0].semilogy(ii, (2 * math.pi / t_).numpy(), label=y_, color=renk[y_])
ax[0].axhline(T, ls="--", color="k", lw=0.8)
ax[0].axhline(T * s, ls=":", color="k", lw=0.8)
ax[0].text(1, T * 1.2, "T = 2048", fontsize=9)
ax[0].text(1, T * s * 1.2, "T' = 8192", fontsize=9)
ax[0].set_xlabel("çift indisi i")
ax[0].set_ylabel("dalga boyu λ'_i = 2π/θ'_i (token, log)")
ax[0].set_title("Dalga boyu (d=128, b=10000, s=4)")
ax[0].legend()
for y_ in YONTEMLER:
    ax[1].plot(ii, oranlar[y_].numpy(), label=y_, color=renk[y_], marker=".", ms=4)
ax[1].set_xlabel("çift indisi i")
ax[1].set_ylabel("görülmemiş açı oranı (m < 4T)")
ax[1].set_title("Eğitimde görülmemiş açılar, 4T'de")
ax[1].legend()
fig.tight_layout()
fig.savefig(CIKTI / "0006_dalga_boyu_aci.png", dpi=130)
plt.close(fig)

fig, ax = plt.subplots(figsize=(9, 4.2))
for y_, e in egriler.items():
    ax.plot(D[1:].numpy(), e[1:].numpy(), label=y_, color=renk[y_], lw=0.9,
            ls="--" if y_ == "YaRN 1/t" else "-")
ax.set_xscale("log")
ax.axvline(T, ls="--", color="k", lw=0.8)
ax.set_xlabel("uzaklık Δ = m − n (log)")
ax.set_ylabel("a(Δ) / d   (q = k = 1)")
ax.set_title("Dikkat skorunun uzaklıkla sönümü")
ax.legend()
fig.tight_layout()
fig.savefig(CIKTI / "0006_sonum.png", dpi=130)
plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
ax[0].plot(x_genis.numpy(), a_genis.numpy(), color="#c2571a", lw=0.7)
ax[0].scatter(xs.numpy(), y.numpy(), s=2, color="#1f5fbf")
ax[0].axvline(T, ls="--", color="k", lw=0.8)
ax[0].set_xlabel("uzaklık Δ")
ax[0].set_ylabel("a(Δ)")
ax[0].set_title("Dış değerleme: Δ > T")
ax[1].plot(x_ara.numpy(), a_ara.numpy(), color="#1a7f37", lw=0.9)
ax[1].scatter(np.arange(25, 75), (taban(torch.arange(25, 75, dtype=torch.float64)) @ katsayi).numpy(),
              s=8, color="k")
ax[1].set_xlabel("uzaklık Δ")
ax[1].set_title("Ara değerleme: Δ ∈ [25, 75], adım 0,125")
fig.tight_layout()
fig.savefig(CIKTI / "0006_dis_ara_degerleme.png", dpi=130)
plt.close(fig)
print()
print("grafikler: 0006_dalga_boyu_aci.png, 0006_sonum.png, 0006_dis_ara_degerleme.png")
