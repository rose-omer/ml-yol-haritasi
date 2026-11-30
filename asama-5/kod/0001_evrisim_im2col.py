"""Aşama 5, Ders 0001 — Evrişim işlemi: dolgu, adım, genişletme.

Bölümler:
  1. Elle örnek: 5x5 girdi, 3x3 çekirdek, p=1, s=2 (her pencere ve her toplam)
  2. Çapraz korelasyon ile matematiksel evrişim farkı (SciPy ile)
  3. Döngülü evrişim ve im2col evrişimi; F.conv2d ile 72 (k, p, s, d) bileşiminde karşılaştırma
  4. Dolgu kipleri: zeros, reflect, replicate, circular; padding='same' ve 'valid'
  5. 1x1 evrişim ile doğrusal katmanın eşdeğerliği
  6. Parametre ve MAC sayısı (formül, nn.Conv2d, FlopCounterMode); tam bağlı katmanla karşılaştırma
  7. Evrişimi seyrek tam bağlı matris olarak kurmak (ağırlık paylaşımı)
  8. im2col bellek maliyeti ve süre
Yalnız CPU, yarım dakikadan kısa (çoğu Python döngüsü). Tohum sabit.
"""
from pathlib import Path
import time
import warnings

import matplotlib
matplotlib.use("Agg")                      # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import convolve2d, correlate2d
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode

CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
rng = np.random.default_rng(0)             # tohum sabit
torch.manual_seed(0)
torch.set_num_threads(4)
warnings.filterwarnings("ignore", message="Using padding='same' with even kernel")  # Bölüm 4'te bilerek çift k
np.set_printoptions(precision=4, suppress=True, linewidth=110)

# PyTorch padding_mode adı -> np.pad kip adı
NP_KIP = {"zeros": "constant", "reflect": "reflect", "replicate": "edge", "circular": "wrap"}


def cikis_boyu(H, k, p, s, d):
    """Çıkış boyu: floor((H + 2p - d(k-1) - 1) / s) + 1  (PyTorch Conv2d belgesi; D2L denk. 6.16)."""
    return (H + 2 * p - d * (k - 1) - 1) // s + 1


def dolgula(x, p, kip="zeros"):
    """x: (N, C, H, W). Yalnız son iki eksene her yandan p dolgu ekler."""
    if p == 0:
        return x
    return np.pad(x, ((0, 0), (0, 0), (p, p), (p, p)), mode=NP_KIP[kip])


def conv2d_dongu(x, w, b, s=1, p=0, d=1, kip="zeros"):
    """Döngülü evrişim (çapraz korelasyon).
    x: (N, C_in, H, W), w: (C_out, C_in, k, k), b: (C_out,). Döndürür (N, C_out, H_out, W_out)."""
    N, C_in, H, W = x.shape
    C_out, _, k, _ = w.shape
    H_out, W_out = cikis_boyu(H, k, p, s, d), cikis_boyu(W, k, p, s, d)
    xp = dolgula(x, p, kip)
    y = np.zeros((N, C_out, H_out, W_out), dtype=x.dtype)
    for n in range(N):
        for o in range(C_out):
            for i in range(H_out):
                for j in range(W_out):
                    # pencere: satır i*s, i*s+d, ..., i*s+d(k-1); sütun aynı biçimde
                    pencere = xp[n, :, i * s: i * s + d * (k - 1) + 1: d,
                                       j * s: j * s + d * (k - 1) + 1: d]   # (C_in, k, k)
                    y[n, o, i, j] = np.sum(pencere * w[o]) + b[o]
    return y


def im2col(x, k, s=1, p=0, d=1, kip="zeros"):
    """x: (N, C, H, W) -> sütun matrisi (N, C*k*k, H_out*W_out).
    Satır sırası (c, u, v): ağırlığın w.reshape(C_out, -1) sırasıyla aynı."""
    N, C, H, W = x.shape
    H_out, W_out = cikis_boyu(H, k, p, s, d), cikis_boyu(W, k, p, s, d)
    xp = dolgula(x, p, kip)
    cols = np.empty((N, C, k, k, H_out, W_out), dtype=x.dtype)
    for u in range(k):
        for v in range(k):
            # (u, v) çekirdek konumunun bütün çıkış konumlarında gördüğü pikseller
            cols[:, :, u, v] = xp[:, :, u * d: u * d + s * (H_out - 1) + 1: s,
                                        v * d: v * d + s * (W_out - 1) + 1: s]
    return cols.reshape(N, C * k * k, H_out * W_out), H_out, W_out


def conv2d_im2col(x, w, b, s=1, p=0, d=1, kip="zeros"):
    """im2col + tek matris çarpımı: Y = W_mat @ cols + b."""
    C_out, _, k, _ = w.shape
    cols, H_out, W_out = im2col(x, k, s, p, d, kip)
    y = w.reshape(C_out, -1) @ cols + b[:, None]          # (N, C_out, H_out*W_out); @ batch üzerinde yayınlanır
    return y.reshape(x.shape[0], C_out, H_out, W_out)


def torch_conv(x, w, b, s, p, d):
    return F.conv2d(torch.from_numpy(x), torch.from_numpy(w), torch.from_numpy(b),
                    stride=s, padding=p, dilation=d).numpy()


# ------------------------------------------------------------------ 1
print("=== 1. Elle örnek: 5x5 girdi, 3x3 çekirdek, p=1, s=2, d=1 ===")
X = np.array([[1, 2, 0, 1, 3],
              [0, 1, 2, 3, 1],
              [2, 1, 0, 1, 2],
              [1, 3, 1, 0, 1],
              [0, 2, 1, 2, 1]], dtype=np.float64)
K = np.array([[1, 0, -1],
              [1, 2, 0],
              [0, 1, 1]], dtype=np.float64)
p, s, d, k = 1, 2, 1, 3
Xp = np.pad(X, p)
print("dolgulu girdi (7x7):")
print(Xp.astype(int))
H_out = cikis_boyu(5, k, p, s, d)
print(f"H_out = floor((5 + 2*1 - 1*(3-1) - 1)/2) + 1 = floor(4/2) + 1 = {H_out}")
Y = np.zeros((H_out, H_out))
for i in range(H_out):
    for j in range(H_out):
        P = Xp[i * s: i * s + k, j * s: j * s + k]
        terimler = [f"{int(K[u, v])}*{int(P[u, v])}" for u in range(k) for v in range(k) if K[u, v] != 0]
        Y[i, j] = np.sum(P * K)
        print(f"Y[{i},{j}]: pencere satır {i*s}-{i*s+2}, sütun {j*s}-{j*s+2} -> "
              + " + ".join(terimler) + f" = {int(Y[i, j])}")
print("Y =")
print(Y.astype(int))
Yt = torch_conv(X[None, None], K[None, None], np.zeros(1), s, p, d)[0, 0]
print("F.conv2d ile en büyük fark:", np.abs(Yt - Y).max())
Yd = conv2d_dongu(X[None, None], K[None, None], np.zeros(1), s, p, d)[0, 0]
Yc = conv2d_im2col(X[None, None], K[None, None], np.zeros(1), s, p, d)[0, 0]
print("döngü ve im2col ile en büyük fark:", np.abs(Yd - Y).max(), np.abs(Yc - Y).max())
cols, _, _ = im2col(X[None, None], k, s, p, d)
print("im2col sütun matrisi şekli:", cols.shape[1:], " (C*k*k = 9 satır, H_out*W_out = 9 sütun)")
print("ilk sütun (Y[0,0] penceresi, satır satır):", cols[0, :, 0].astype(int))
print("sapma b=1 eklenirse Y[0,0] =", int(Y[0, 0] + 1))

# ------------------------------------------------------------------ 2
print("\n=== 2. Çapraz korelasyon mu, evrişim mi? (p=0, s=1, 'valid') ===")
yt = torch_conv(X[None, None], K[None, None], np.zeros(1), 1, 0, 1)[0, 0]
ykor = correlate2d(X, K, mode="valid")
yevr = convolve2d(X, K, mode="valid")
yevr_cevrik = convolve2d(X, K[::-1, ::-1], mode="valid")
print("F.conv2d (3x3 çıktı):\n", yt.astype(int))
print("|F.conv2d - correlate2d|     en büyük:", np.abs(yt - ykor).max())
print("|F.conv2d - convolve2d|      en büyük:", np.abs(yt - yevr).max())
print("|F.conv2d - convolve2d(K çevrik)| en büyük:", np.abs(yt - yevr_cevrik).max())

# ------------------------------------------------------------------ 3
print("\n=== 3. Döngü ve im2col, F.conv2d ile 72 bileşimde (float64) ===")
N, C_in, C_out, H = 2, 3, 4, 9
x = rng.standard_normal((N, C_in, H, H))
en_buyuk_d, en_buyuk_c, sekil_hata, sayi = 0.0, 0.0, 0, 0
for k in (2, 3):
    w = rng.standard_normal((C_out, C_in, k, k))
    b = rng.standard_normal(C_out)
    for p in (0, 1, 2):
        for s in (1, 2, 3):
            for d in (1, 2, 3, 4):
                if d * (k - 1) + 1 > H + 2 * p:      # etkin çekirdek dolgulu girdiye sığmaz
                    continue
                yt = torch_conv(x, w, b, s, p, d)
                yd = conv2d_dongu(x, w, b, s, p, d)
                yc = conv2d_im2col(x, w, b, s, p, d)
                beklenen = (N, C_out, cikis_boyu(H, k, p, s, d), cikis_boyu(H, k, p, s, d))
                sekil_hata += (yt.shape != beklenen) + (yd.shape != beklenen) + (yc.shape != beklenen)
                en_buyuk_d = max(en_buyuk_d, np.abs(yd - yt).max())
                en_buyuk_c = max(en_buyuk_c, np.abs(yc - yt).max())
                sayi += 1
print(f"bileşim sayısı: {sayi}, şekil uyuşmazlığı: {sekil_hata}")
print(f"döngü  - F.conv2d en büyük mutlak fark: {en_buyuk_d:.2e}")
print(f"im2col - F.conv2d en büyük mutlak fark: {en_buyuk_c:.2e}")
print("eşik 1e-10 ->", "GEÇTİ" if max(en_buyuk_d, en_buyuk_c) < 1e-10 and sekil_hata == 0 else "KALDI")
# adım = seyreltme: s adımlı çıktı, s=1 çıktısının her s'inci satır ve sütunudur
w = rng.standard_normal((C_out, C_in, 3, 3))
y1 = torch_conv(x, w, np.zeros(C_out), 1, 1, 1)
for s in (2, 3):
    ys = torch_conv(x, w, np.zeros(C_out), s, 1, 1)
    print(f"s={s}: şekil {tuple(ys.shape[2:])}, |y_s - y_1[::s, ::s]| en büyük {np.abs(ys - y1[:, :, ::s, ::s]).max():.1e}")
print("örnek şekiller (H=9):")
for (k, p, s, d) in [(3, 0, 1, 1), (3, 1, 1, 1), (3, 1, 2, 1), (3, 2, 1, 2), (3, 0, 2, 2), (2, 0, 2, 1), (3, 1, 3, 4)]:
    yt = torch_conv(x, rng.standard_normal((C_out, C_in, k, k)), np.zeros(C_out), s, p, d)
    print(f"  k={k} p={p} s={s} d={d}: etkin çekirdek {d*(k-1)+1}, formül {cikis_boyu(H, k, p, s, d)}, F.conv2d {tuple(yt.shape[2:])}")

# ------------------------------------------------------------------ 4
print("\n=== 4. Dolgu kipleri ve 'same' / 'valid' ===")
x4 = rng.standard_normal((1, 2, 6, 7))
w4 = rng.standard_normal((3, 2, 3, 3))
b4 = rng.standard_normal(3)
for kip in ("zeros", "reflect", "replicate", "circular"):
    katman = nn.Conv2d(2, 3, 3, padding=1, padding_mode=kip, dtype=torch.float64)
    with torch.no_grad():
        katman.weight.copy_(torch.from_numpy(w4))
        katman.bias.copy_(torch.from_numpy(b4))
        yt = katman(torch.from_numpy(x4)).numpy()
    yc = conv2d_im2col(x4, w4, b4, 1, 1, 1, kip)
    print(f"padding_mode={kip:9s} şekil {yt.shape}  im2col farkı {np.abs(yc - yt).max():.2e}")
bir = np.ones((1, 1, 5, 5))
print("sabit 1 görüntü, 3x3 birler çekirdeği, zeros dolgu:\n",
      conv2d_im2col(bir, np.ones((1, 1, 3, 3)), np.zeros(1), 1, 1, 1, "zeros")[0, 0].astype(int))
print("aynısı replicate dolgu:\n",
      conv2d_im2col(bir, np.ones((1, 1, 3, 3)), np.zeros(1), 1, 1, 1, "replicate")[0, 0].astype(int))
xt = torch.from_numpy(rng.standard_normal((1, 2, 8, 9)))
for k in (3, 4):
    for d in (1, 2):
        wt = torch.from_numpy(rng.standard_normal((3, 2, k, k)))
        ys = F.conv2d(xt, wt, padding="same", dilation=d)
        yv = F.conv2d(xt, wt, padding="valid", dilation=d)
        # 'same' toplam dolgu d(k-1); sol/üst = toplam//2, sağ/alt = kalan
        top = d * (k - 1)
        sol, sag = top // 2, top - top // 2
        yelle = F.conv2d(F.pad(xt, (sol, sag, sol, sag)), wt, dilation=d)
        print(f"k={k} d={d}: same {tuple(ys.shape[2:])}, valid {tuple(yv.shape[2:])}, "
              f"same dolgusu sol/üst={sol} sağ/alt={sag}, elle dolguyla fark {(ys - yelle).abs().max().item():.1e}")
try:
    F.conv2d(xt, wt, padding="same", stride=2)
except Exception as hata:
    print("padding='same', stride=2 ->", type(hata).__name__ + ":", str(hata).splitlines()[0])

# ------------------------------------------------------------------ 5
print("\n=== 5. 1x1 evrişim = her pikselde aynı doğrusal katman ===")
x5 = torch.randn(2, 16, 5, 6, dtype=torch.float64)
conv1 = nn.Conv2d(16, 8, kernel_size=1, dtype=torch.float64)
lin = nn.Linear(16, 8, dtype=torch.float64)
with torch.no_grad():
    lin.weight.copy_(conv1.weight[:, :, 0, 0])       # (8, 16, 1, 1) -> (8, 16)
    lin.bias.copy_(conv1.bias)
y_conv = conv1(x5)                                   # (2, 8, 5, 6)
y_lin = lin(x5.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)   # kanalı sona al, Linear, geri çevir
print("şekiller:", tuple(y_conv.shape), tuple(y_lin.shape))
print(f"en büyük fark: {(y_conv - y_lin).abs().max().item():.2e}  (eşik 1e-12 ->",
      "GEÇTİ)" if (y_conv - y_lin).abs().max().item() < 1e-12 else "KALDI)")
y_mat = (conv1.weight[:, :, 0, 0] @ x5.reshape(2, 16, -1) + conv1.bias[:, None]).reshape(2, 8, 5, 6)
print(f"matris çarpımı (C_out x C_in) @ (C_in x HW) ile fark: {(y_conv - y_mat).abs().max().item():.2e}")

# ------------------------------------------------------------------ 6
print("\n=== 6. Parametre ve MAC sayısı ===")
ornekler = [(3, 64, 7, 2, 3, 1, 224), (64, 64, 3, 1, 1, 1, 56), (256, 256, 3, 1, 1, 1, 14),
            (64, 128, 3, 2, 1, 1, 56), (256, 64, 1, 1, 0, 1, 56), (64, 64, 3, 1, 2, 2, 56)]
print(" C_in C_out k s p d   H -> H_out |  param(formül) param(nn) |   MAC(formül)  FLOP(sayaç)/2")
for (ci, co, k, s, p, d, H) in ornekler:
    katman = nn.Conv2d(ci, co, k, stride=s, padding=p, dilation=d)
    Ho = cikis_boyu(H, k, p, s, d)
    param_f = co * ci * k * k + co
    param_n = sum(q.numel() for q in katman.parameters())
    mac_f = Ho * Ho * co * ci * k * k
    with FlopCounterMode(display=False) as sayac:
        with torch.no_grad():
            katman(torch.zeros(1, ci, H, H))
    flop = sayac.get_total_flops()
    print(f" {ci:4d} {co:4d} {k} {s} {p} {d} {H:3d} -> {Ho:3d}  | {param_f:10,d} {param_n:10,d} | "
          f"{mac_f:13,d} {flop // 2:13,d}")
ci, co, H = 3, 64, 32
conv_p = co * ci * 3 * 3 + co
fc_p = (ci * H * H) * (co * H * H) + co * H * H
print(f"3x32x32 -> 64x32x32: evrişim {conv_p:,d} parametre; aynı girdi/çıktı boyunda tam bağlı katman "
      f"{fc_p:,d} parametre; oran {fc_p / conv_p:,.0f}")

# ------------------------------------------------------------------ 7
print("\n=== 7. Evrişim = paylaşımlı ağırlıklı seyrek tam bağlı katman ===")
# elle örneğin katmanını (5x5 -> 3x3, p=1, s=2) 9x25 matris olarak kur
k, p, s, d = 3, 1, 2, 1
A = np.zeros((9, 25))
for i in range(3):
    for j in range(3):
        for u in range(k):
            for v in range(k):
                r, q = i * s + u * d - p, j * s + v * d - p     # dolgusuz koordinat
                if 0 <= r < 5 and 0 <= q < 5:                    # dolgu bölgesi sıfır katkı verir
                    A[i * 3 + j, r * 5 + q] = K[u, v]
print("A şekli:", A.shape, " sıfırdan farklı:", np.count_nonzero(A), "/", A.size,
      " farklı değer sayısı (0 hariç):", len(np.unique(A[A != 0])))
print("A @ vec(X) ile elle örnek Y farkı:", np.abs(A @ X.ravel() - Y.ravel()).max())
print("A'nın ilk satırı 5x5 olarak (Y[0,0] hangi piksellere bakar):")
print(A[0].reshape(5, 5).astype(int))

# ------------------------------------------------------------------ 8
print("\n=== 8. im2col bellek maliyeti ve süre ===")
N, C, H = 8, 64, 56
x8 = rng.standard_normal((N, C, H, H)).astype(np.float32)
for (k, s, p) in [(1, 1, 0), (3, 1, 1), (3, 2, 1), (5, 1, 2), (7, 1, 3), (7, 2, 3)]:
    cols, Ho, Wo = im2col(x8, k, s, p, 1)
    oran = cols.nbytes / x8.nbytes
    print(f"k={k} s={s} p={p}: girdi {x8.nbytes/2**20:6.1f} MiB, sütun matrisi {cols.nbytes/2**20:7.1f} MiB, "
          f"oran {oran:5.2f}  (k^2*H_out*W_out/(H*W) = {k*k*Ho*Wo/(H*H):5.2f})")
x9 = rng.standard_normal((2, 16, 32, 32))
w9 = rng.standard_normal((32, 16, 3, 3))
b9 = np.zeros(32)
def sure(f, tekrar):
    f()                                       # ısınma
    t0 = time.perf_counter()
    for _ in range(tekrar):
        f()
    return (time.perf_counter() - t0) / tekrar * 1e3
t_d = sure(lambda: conv2d_dongu(x9, w9, b9, 1, 1, 1), 1)
t_c = sure(lambda: conv2d_im2col(x9, w9, b9, 1, 1, 1), 20)
t_t = sure(lambda: torch_conv(x9, w9, b9, 1, 1, 1), 20)
print(f"2x16x32x32, 32 çekirdek 3x3, float64, CPU: döngü {t_d:8.1f} ms, im2col {t_c:6.2f} ms, F.conv2d {t_t:6.2f} ms")

# --------------------------------------------------- şekil 1: im2col bellek oranı
ks = np.arange(1, 10)
fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=130)
for s_, renk in ((1, "tab:blue"), (2, "tab:orange")):
    olc = []
    for kk in ks:
        pp = kk // 2
        cols, Ho, Wo = im2col(x8[:1, :4], kk, s_, pp, 1)
        olc.append(cols.nbytes / x8[:1, :4].nbytes)
    ax.plot(ks, olc, "o", color=renk, label=f"ölçülen, s={s_}")
    ax.plot(ks, ks ** 2 / s_ ** 2, "--", color=renk, lw=1, label=f"$k^2/s^2$, s={s_}")
ax.set_xlabel("çekirdek boyu k (dolgu p = k//2, H = 56)")
ax.set_ylabel("sütun matrisi / girdi (bayt oranı)")
ax.set_title("im2col bellek maliyeti")
ax.grid(alpha=0.3)
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(CIKTI / "0001_im2col_bellek.png")
plt.close(fig)

# --------------------------------------------------- şekil 2: dolgu kiplerinin kenar etkisi
yy, xx = np.mgrid[0:32, 0:32]
goruntu = (0.5 + 0.5 * np.sin(xx / 5.0) * np.cos(yy / 7.0) + 0.3)[None, None]   # pürüzsüz, kenarda sıfır olmayan
kutu = np.ones((1, 1, 7, 7)) / 49.0                                             # 7x7 ortalama süzgeci
fig, eksen = plt.subplots(1, 5, figsize=(10, 2.4), dpi=130)
eksen[0].imshow(goruntu[0, 0], cmap="gray", vmin=0, vmax=1.3)
eksen[0].set_title("girdi 32x32", fontsize=9)
for a, kip in zip(eksen[1:], ("zeros", "reflect", "replicate", "circular")):
    yk = conv2d_im2col(goruntu, kutu, np.zeros(1), 1, 3, 1, kip)[0, 0]
    a.imshow(yk, cmap="gray", vmin=0, vmax=1.3)
    a.set_title(f"{kip}", fontsize=9)
for a in eksen:
    a.set_xticks([]); a.set_yticks([])
fig.suptitle("7x7 ortalama süzgeci, p=3: dolgu kipine göre kenar", fontsize=10)
fig.tight_layout()
fig.savefig(CIKTI / "0001_dolgu_kipleri.png")
plt.close(fig)
print("\nPNG yazıldı: cikti/0001_im2col_bellek.png, cikti/0001_dolgu_kipleri.png")
