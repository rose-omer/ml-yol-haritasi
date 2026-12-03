"""Ders 0024 — Anlamsal bölütleme: FCN, U-Net, DeepLab.

Bölümler:
  1. Elle örnek: karışıklık matrisi, IoU, mIoU, piksel doğruluğu, Dice (3 sınıf, 4x4)
  2. Kayıplar: sınıf ağırlıklı çapraz entropi (PyTorch bölme kuralı), yumuşak Dice ve gradyanı (autograd ile)
  3. FCN: tam bağlı katmanın evrişime çevrilmesi, çift doğrusal çekirdek ilklemesi, FCN-8s başı biçim denetimi
  4. Transpoze evrişim: dama tahtası (örtüşme sayıları, faz başına varyans), en küçük kareler ile çift doğrusal
     yukarı örnekleme temsili, yeniden boyutlandır + evrişim
  5. DeepLab: genişletilmiş evrişim = sıfır eklenmiş çekirdek, ResNet-50 çıkış adımı 32/16/8 (biçim, FLOP, bellek),
     ASPP parametre sayısı, büyük oranda sınır dışı çekirdek noktaları
  6. U-Net: özgün (dolgusuz) ağın 572 -> 388 hesabı, parametre sayısı, 23 evrişim; küçük U-Net kanal planı
  7. Eğitim: sentetik şekil verisi; U-Net (CE), ağırlıklı CE, Dice, atlamasız; mIoU, piksel doğruluğu, sınır F1
  8. mIoU: veri kümesi genelinde birleşik ve görüntü başına ortalama farkı

Çalıştırma (GPU için zorunlu sarmalayıcı):
  asama-5/.venv-gpu/Scripts/python.exe araclar/gpu_calistir.py asama-5/.venv-gpu/Scripts/python.exe -X utf8 asama-5/kod/0024_anlamsal_bolutleme.py
Tohum sabit. Veri üretilir (dosya gerekmez).
"""
import math
import os
import sys
import time
import warnings
from pathlib import Path

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torch.utils.flop_counter import FlopCounterMode

warnings.filterwarnings("ignore")
KOD = Path(__file__).resolve().parent
CIKTI = KOD / "cikti"
CIKTI.mkdir(exist_ok=True)
sys.stdout.reconfigure(encoding="utf-8")
cihaz = "cuda"
torch.backends.cudnn.allow_tf32 = False
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.use_deterministic_algorithms(True, warn_only=True)
torch.backends.cuda.matmul.allow_tf32 = False


def baslik(s):
    print(f"\n{'=' * 100}\n{s}\n{'=' * 100}", flush=True)


def goreli(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300))


# ------------------------------------------------------------------ ölçütler
def karisiklik(y, p, K):
    """C[i, j] = gerçek sınıfı i, tahmini j olan piksel sayısı."""
    return np.bincount(y.ravel() * K + p.ravel(), minlength=K * K).reshape(K, K)


def iou_sinif(C):
    """IoU_c = TP / (TP + FP + FN) = C_cc / (satır_c + sütun_c - C_cc). Sınıf yoksa nan."""
    tp = np.diag(C).astype(np.float64)
    payda = C.sum(1) + C.sum(0) - tp
    return np.where(payda > 0, tp / np.maximum(payda, 1), np.nan)


def miou(C):
    return float(np.nanmean(iou_sinif(C)))


def piksel_dogruluk(C):
    return float(np.diag(C).sum() / C.sum())


def dice_sinif(C):
    tp = np.diag(C).astype(np.float64)
    payda = C.sum(1) + C.sum(0)
    return np.where(payda > 0, 2 * tp / np.maximum(payda, 1), np.nan)


# ------------------------------------------------------------------ kayıplar
def agirlikli_ce(lg, y, w):
    """sum(w_y * -log p_y) / sum(w_y): F.cross_entropy(weight=w) ile aynı; gather geri geçişi belirlenimcidir."""
    nll = -F.log_softmax(lg, 1).gather(1, y.unsqueeze(1))[:, 0]
    wy = w[y]
    return (wy * nll).sum() / wy.sum()


def yumusak_dice(p, g, eps=1.0):
    """p, g: (N, K, H, W); p olasılık, g one-hot. Sınıf başına toplam (N, H, W üzerinden), sonra sınıf ortalaması."""
    s = (p * g).sum(dim=(0, 2, 3))
    a = p.sum(dim=(0, 2, 3))
    b = g.sum(dim=(0, 2, 3))
    return (1 - (2 * s + eps) / (a + b + eps)).mean()


# ================================================================== 1
baslik("1. Elle örnek: karışıklık matrisi ve ölçütler")
K = 3
y = np.array([[0, 0, 1, 1],
              [0, 0, 1, 1],
              [2, 2, 2, 1],
              [2, 2, 2, 0]])
p = np.array([[0, 0, 1, 1],
              [0, 1, 1, 1],
              [2, 2, 1, 1],
              [2, 0, 2, 0]])
C = karisiklik(y, p, K)
print("karışıklık matrisi (satır: gerçek, sütun: tahmin):")
print(C)
print("satır toplamı (gerçek piksel):", C.sum(1), " sütun toplamı (tahmin piksel):", C.sum(0))
tp = np.diag(C)
fp = C.sum(0) - tp
fn = C.sum(1) - tp
print("TP:", tp, " FP:", fp, " FN:", fn)
iou = iou_sinif(C)
print("IoU sınıf başına:", np.round(iou, 4), " -> ", " ".join(f"{int(t)}/{int(t + a + b)}" for t, a, b in zip(tp, fp, fn)))
print(f"mIoU = {miou(C):.6f}   piksel doğruluğu = {piksel_dogruluk(C):.6f} ({int(tp.sum())}/{C.sum()})")
dice = dice_sinif(C)
print("Dice sınıf başına:", np.round(dice, 4), " 2*IoU/(1+IoU):", np.round(2 * iou / (1 + iou), 4))
print(f"ortalama Dice = {np.nanmean(dice):.6f}   (mIoU'dan büyük: Dice >= IoU)")
# bağımsız denetim: ikili maskelerle
for c in range(K):
    a, b = (y == c), (p == c)
    assert abs((a & b).sum() / (a | b).sum() - iou[c]) < 1e-12
print("ikili maske (kesişim/birleşim) hesabıyla aynı: tamam")
# sınıf 1'i yok say (veride hiç yoksa) davranışı
y2 = np.where(y == 1, 0, y)
C2 = karisiklik(y2, p, K)
print("gerçekte sınıf 1 yokken IoU_1 =", np.round(iou_sinif(C2), 4), "-> sınıf 1 tahmin edildiyse IoU 0 (FP var), hiç tahmin edilmediyse nan")

# ================================================================== 2
baslik("2. Kayıplar: ağırlıklı çapraz entropi ve yumuşak Dice")
torch.manual_seed(0)
logit = torch.tensor([[2.0, 0.5, -1.0], [0.1, 0.2, 0.3], [-1.0, 2.0, 0.0], [0.0, 0.0, 3.0], [1.0, -1.0, 0.0]],
                     dtype=torch.float64)
yy = torch.tensor([0, 2, 1, 2, 0])
w = torch.tensor([1.0, 4.0, 2.0], dtype=torch.float64)
lp = F.log_softmax(logit, 1)
nll = -lp[torch.arange(5), yy]
elle_toplam = float((w[yy] * nll).sum())
print("piksel başına -log p_y:", np.round(nll.numpy(), 6))
print("piksel ağırlıkları w_y:", w[yy].numpy())
print(f"toplam sum(w*nll) = {elle_toplam:.6f}")
print(f"  / N (=5)          = {elle_toplam / 5:.6f}")
print(f"  / sum(w_y) (={float(w[yy].sum()):.0f})  = {elle_toplam / float(w[yy].sum()):.6f}")
print(f"F.cross_entropy(weight=w, reduction='mean') = {float(F.cross_entropy(logit, yy, weight=w)):.6f}  <- sum(w_y)'ye böler")
print(f"F.cross_entropy(weight=w, reduction='sum')  = {float(F.cross_entropy(logit, yy, weight=w, reduction='sum')):.6f}")
print(f"agirlikli_ce(logit, y, w) (eğitimde kullanılan) = {float(agirlikli_ce(logit, yy, w)):.6f}")

# yumuşak Dice: elle sayı + gradyan
pv = torch.tensor([0.9, 0.8, 0.3, 0.1, 0.0], dtype=torch.float64, requires_grad=True)
gv = torch.tensor([1.0, 1.0, 1.0, 0.0, 0.0], dtype=torch.float64)
eps = 1.0
s_, a_, b_ = float((pv * gv).sum()), float(pv.sum()), float(gv.sum())
L_elle = 1 - (2 * s_ + eps) / (a_ + b_ + eps)
print(f"\nİkili örnek: s=sum(p g)={s_:.1f}, a=sum p={a_:.1f}, b=sum g={b_:.1f}, eps={eps:.0f}")
print(f"L_Dice = 1 - (2*{s_:.1f}+{eps:.0f})/({a_:.1f}+{b_:.1f}+{eps:.0f}) = {L_elle:.6f}")
L = 1 - (2 * (pv * gv).sum() + eps) / (pv.sum() + gv.sum() + eps)
L.backward()
Z = a_ + b_ + eps
analitik = -(2 * gv.numpy() * Z - (2 * s_ + eps)) / Z ** 2
print("autograd dL/dp   :", np.round(pv.grad.numpy(), 6))
print("çözümsel (Eş. g) :", np.round(analitik, 6), f"  göreli fark {goreli(pv.grad.numpy(), analitik):.1e}")
print("  g=1 olan pikselde gradyan negatif (p'yi yükselt), g=0 olanda pozitif (p'yi düşür); büyüklükler Z ve s'ye bağlı")
# p = 0 başlangıcında Dice gradyanı: pozitif piksel başına ve toplam
print("\nDice gradyanı, p=0 başlangıcı, 1000 piksel, b pozitif (eps=1): dL/dp pozitif piksel başına ve pozitifler üzerinde toplam")
for b in (3, 300):
    pz = torch.zeros(1000, dtype=torch.float64, requires_grad=True)
    gz = torch.zeros(1000, dtype=torch.float64)
    gz[:b] = 1
    (1 - (2 * (pz * gz).sum() + 1.0) / (pz.sum() + gz.sum() + 1.0)).backward()
    print(f"  b={b:3d}: piksel başına {float(pz.grad[0]):.6f} (= -(2b+1)/(b+1)^2 = {-(2 * b + 1) / (b + 1) ** 2:.6f}); toplam {float(pz.grad[:b].sum()):.4f}")
print("  CE'de (olasılık p=0,5) pozitif piksel başına logit gradyanı p-1 = -0,5; toplam -0,5 b")
# U-Net ağırlık haritası, Eş. (2): w = wc + w0 exp(-(d1+d2)^2 / (2 sigma^2)), w0=10, sigma=5
print("\nU-Net ağırlık haritası: w - wc = 10 exp(-(d1+d2)^2/50)")
print("  d1+d2:      " + "  ".join(f"{d:6d}" for d in (0, 2, 5, 10, 15)))
print("  ek ağırlık: " + "  ".join(f"{10 * math.exp(-(d ** 2) / 50):6.3f}" for d in (0, 2, 5, 10, 15)))
# boş hedef ve eps
for pe in (0.0, 0.01):
    pz = torch.full((1, 1, 4, 4), pe, dtype=torch.float64)
    gz = torch.zeros(1, 1, 4, 4, dtype=torch.float64)
    print(f"hedef boş, tahmin p={pe}: Dice kaybı eps=1 -> {float(yumusak_dice(pz, gz, 1.0)):.4f}   eps=0 -> "
          f"{float(yumusak_dice(pz, gz, 0.0)) if pe > 0 else float('nan'):.4f}")
# kaybın IoU/Dice ile ilişkisi: p sert (0/1) ise 1 - L (eps=0) tam Dice'tır
ps = torch.tensor(p == 1, dtype=torch.float64).reshape(1, 1, 4, 4)
gs = torch.tensor(y == 1, dtype=torch.float64).reshape(1, 1, 4, 4)
print(f"sert maske, eps=0: 1 - L_Dice = {1 - float(yumusak_dice(ps, gs, 0.0)):.6f}  (Bölüm 1'de sınıf 1 Dice = {dice[1]:.6f})")

# ================================================================== 3
baslik("3. FCN: tam bağlı katman -> evrişim, çift doğrusal çekirdek")
torch.manual_seed(0)
Cc, h, Kc = 8, 3, 5
fc = nn.Linear(Cc * h * h, Kc).double()
conv = nn.Conv2d(Cc, Kc, h).double()
with torch.no_grad():
    conv.weight.copy_(fc.weight.reshape(Kc, Cc, h, h))        # C-sıralı açma: (kanal, satır, sütun)
    conv.bias.copy_(fc.bias)
x = torch.randn(1, Cc, 7, 7, dtype=torch.float64)
harita = conv(x)
print(f"özellik haritası {tuple(x.shape)} -> evrişim çıkışı {tuple(harita.shape)} (5 x 5 konum, her biri {Kc} sınıf skoru)")
fark = 0.0
for i in range(5):
    for j in range(5):
        yama = x[:, :, i:i + h, j:j + h].reshape(1, -1)
        fark = max(fark, float((fc(yama) - harita[:, :, i, j]).abs().max()))
print(f"25 konumun her biri = Linear(yama.flatten()): en büyük mutlak fark {fark:.1e}")
x1 = torch.randn(1, Cc, h, h, dtype=torch.float64)
print(f"tek yama (3x3) girdisinde çıkış {tuple(conv(x1).shape)} = tam bağlı sonuç; fark {float((conv(x1).flatten() - fc(x1.reshape(1, -1)).flatten()).abs().max()):.1e}")
print(f"parametre sayısı aynı: Linear {sum(q.numel() for q in fc.parameters())}, Conv {sum(q.numel() for q in conv.parameters())}")


def bilinear_cekirdek(f):
    """FCN'nin (Long ve ark. kodu) çift doğrusal çekirdeği: boy 2f - f%2."""
    boy = 2 * f - f % 2
    m = f - 1 if boy % 2 == 1 else f - 0.5
    og = np.ogrid[:boy, :boy]
    return (1 - abs(og[0] - m) / f) * (1 - abs(og[1] - m) / f)


print("\nçift doğrusal ilkleme: ConvTranspose2d(k=2f-f%2, stride=f, padding=ceil((f-1)/2)) ve F.interpolate(align_corners=False)")
xs = torch.randn(1, 1, 6, 6, dtype=torch.float64)
for f in (2, 3, 4, 8):
    boy = 2 * f - f % 2
    ct = nn.ConvTranspose2d(1, 1, boy, stride=f, padding=math.ceil((f - 1) / 2), bias=False).double()
    with torch.no_grad():
        ct.weight.copy_(torch.tensor(bilinear_cekirdek(f)).reshape(1, 1, boy, boy))
    a = ct(xs)
    b = F.interpolate(xs, scale_factor=f, mode="bilinear", align_corners=False)
    ic = (slice(None), slice(None), slice(f, -f), slice(f, -f))
    print(f"  f={f}: çekirdek {boy}x{boy}, çıkış {tuple(a.shape[2:])}; iç bölge en büyük fark {float((a[ic] - b[ic]).abs().max()):.1e}; "
          f"kenar dahil {float((a - b).abs().max()):.3f} (kenarda sıfır dolgu ile kenar kopyalama ayrışır)")
print("f=2 çekirdeği (1D iz):", np.round(bilinear_cekirdek(2)[0] / bilinear_cekirdek(2)[0].max(), 4), "-> ağırlıklar 0,25 0,75 0,75 0,25 ile orantılı:",
      np.round(bilinear_cekirdek(2)[1, :] / 0.75, 4))

# FCN-8s başı: stride 32 / 16 / 8 skorlarının birleşimi (biçim denetimi)
sk = 21
s32 = torch.randn(1, sk, 16, 16)
s16 = torch.randn(1, sk, 32, 32)
s8 = torch.randn(1, sk, 64, 64)
up2a = nn.ConvTranspose2d(sk, sk, 4, stride=2, padding=1, bias=False)
up2b = nn.ConvTranspose2d(sk, sk, 4, stride=2, padding=1, bias=False)
up8 = nn.ConvTranspose2d(sk, sk, 16, stride=8, padding=4, bias=False)
t1 = up2a(s32) + s16
t2 = up2b(t1) + s8
t3 = up8(t2)
print(f"\nFCN-8s başı (512 girdi): stride32 {tuple(s32.shape[2:])} -x2-> +stride16 {tuple(t1.shape[2:])} -x2-> +stride8 {tuple(t2.shape[2:])} -x8-> {tuple(t3.shape[2:])}")
print(f"  yükseltme katmanı parametreleri: x2 çekirdek 4x4 ({sk}*{sk}*16={sk * sk * 16}), x8 çekirdek 16x16 ({sk * sk * 256})")

# ================================================================== 4
baslik("4. Transpoze evrişim: dama tahtası")
girdi = torch.ones(1, 1, 8)
print("girdi: 8 tane 1; çekirdek: hepsi 1; stride 2 (her çıkış noktasına düşen çekirdek adımı sayısı = örtüşme)")
desen = {}
for k in (2, 3, 4):
    wk = torch.ones(1, 1, k)
    o = F.conv_transpose1d(girdi, wk, stride=2)[0, 0].numpy().astype(int)
    desen[k] = o
    print(f"  k={k}: çıkış boyu {len(o)}  örtüşme: {o.tolist()}")
print("  k=3 ve s=2: ardışık çift/tek indisler 2,1 ya da 1,2 -> eşitsiz örtüşme: dama tahtası. k=4 (s'nin katı): iç bölge eşit (2).")

xe = torch.tensor([[[1.0, 2.0, 3.0]]])
we = torch.tensor([[[1.0, 2.0, 3.0]]])
ye = F.conv_transpose1d(xe, we, stride=2)[0, 0]
print(f"\nelle örnek: x=[1,2,3], w=[1,2,3], s=2: y = {[int(v) for v in ye]}  (elle: [1, 2, 5, 4, 9, 6, 9])")
# aynı sonuç, ileri evrişim matrisinin devriği ile: M (3 x 7) = stride-2 evrişimin matrisi
M = torch.stack([F.conv1d(torch.eye(7).reshape(7, 1, 7)[j:j + 1], we, stride=2)[0, 0] for j in range(7)], 1)
print(f"  M (stride-2 evrişim, 7 -> 3) boyu {tuple(M.shape)}; M^T x = {[int(v) for v in (M.T @ xe[0, 0])]}; M^T x = transpoze evrişim: {bool(torch.equal(M.T @ xe[0, 0], ye))}")
print(f"  M'nin ilk satırı {[int(v) for v in M[0]]}, ikinci satırı {[int(v) for v in M[1]]} (çekirdek 2 kaydırılır)")

rng = np.random.default_rng(0)
print("\nrastgele N(0,1) çekirdek, sabit 1 girdi: çıkış varyansı faz başına (iç bölge, 20000 çekirdek)")
n_it = 20000
for k in (2, 3, 4):
    W = torch.tensor(rng.normal(size=(n_it, 1, k)), dtype=torch.float64)
    o = F.conv_transpose1d(torch.ones(1, 1, 40, dtype=torch.float64).expand(1, 1, 40), W[:, :, :].transpose(0, 1).reshape(1, n_it, k)[0].reshape(n_it, 1, k)[:1], stride=2)
    # her çekirdek ayrı: toplu hesap için gruplu evrişim
    xg = torch.ones(1, n_it, 40, dtype=torch.float64)
    og = F.conv_transpose1d(xg, W, stride=2, groups=n_it)[0]               # (n_it, boy)
    ic = og[:, 8:-8]
    v0, v1 = float(ic[:, 0::2].var()), float(ic[:, 1::2].var())
    print(f"  k={k}: faz 0 varyans {v0:.3f}   faz 1 varyans {v1:.3f}   oran {max(v0, v1) / min(v0, v1):.2f}")

# en küçük kareler: transpoze evrişim çift doğrusal 2x'i temsil edebilir mi?
n = 24
I = np.eye(n)
bil = F.interpolate(torch.tensor(I).reshape(n, 1, n).double(), scale_factor=2, mode="linear", align_corners=False)[:, 0].numpy().T   # (2n, n)
print("\nen küçük kareler: tek kanallı transpoze evrişim (stride 2) ile 2x çift doğrusal yukarı örnekleme (1D, n=24), iç bölge")
for k in (2, 3, 4, 6):
    # çekirdek ağırlığı w -> doğrusal harita M(w) (2n x n): temel çekirdeklere göre kur
    cols = []
    for t in range(k):
        e = torch.zeros(1, 1, k, dtype=torch.float64)
        e[0, 0, t] = 1
        M = F.conv_transpose1d(torch.tensor(I).reshape(n, 1, n), e.double(), stride=2, padding=(k - 2) // 2 if k >= 2 else 0)[:, 0].numpy().T
        M = M[:2 * n] if M.shape[0] >= 2 * n else np.pad(M, ((0, 2 * n - M.shape[0]), (0, 0)))
        cols.append(M.ravel())
    A = np.stack(cols, 1)
    ic = np.zeros((2 * n, n), bool)
    ic[8:-8, 4:-4] = True
    wopt, *_ = np.linalg.lstsq(A[ic.ravel()], bil.ravel()[ic.ravel()], rcond=None)
    res = np.linalg.norm(A[ic.ravel()] @ wopt - bil.ravel()[ic.ravel()]) / np.linalg.norm(bil.ravel()[ic.ravel()])
    print(f"  k={k}: en iyi çekirdek {np.round(wopt, 3)}  göreli kalıntı {res:.2e}")

# yeniden boyutlandır + evrişim: sabit girdide düzgün
xc = torch.ones(1, 1, 8, 8)
rc = nn.Sequential(nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False), nn.Conv2d(1, 1, 3, padding=1, bias=False))
nn.init.normal_(rc[1].weight, std=1.0)
yc = rc(xc)[0, 0].detach().numpy()
ct3 = nn.ConvTranspose2d(1, 1, 3, stride=2, padding=1, output_padding=1, bias=False)
nn.init.ones_(ct3.weight)
yt = ct3(xc)[0, 0].detach().numpy()
ct4 = nn.ConvTranspose2d(1, 1, 4, stride=2, padding=1, bias=False)
nn.init.ones_(ct4.weight)
y4 = ct4(xc)[0, 0].detach().numpy()
print("\n2B sabit girdi: iç bölge (satır 4, sütun 4..11)")
print("  ConvTranspose k=3,s=2, ağırlık 1:", np.round(yt[4, 4:12], 2).tolist())
print("  ConvTranspose k=4,s=2, ağırlık 1:", np.round(y4[4, 4:12], 2).tolist())
print("  bilinear + 3x3 evrişim (rastgele): iç bölge satırı", [round(float(v), 3) for v in yc[4, 4:12]], "-> sabit (girdi sabit olduğu için)")

fig, ax = plt.subplots(1, 4, figsize=(13, 3.4))
for a_, (im, ad) in zip(ax, [(yt, "ConvT k=3 s=2"), (y4, "ConvT k=4 s=2"), (yc, "bilinear + 3x3"), (None, None)]):
    if im is None:
        ox = np.arange(len(desen[3]))
        a_.step(ox, desen[3], where="mid", label="k=3")
        a_.step(ox, desen[4][:len(ox)] if len(desen[4]) >= len(ox) else np.pad(desen[4], (0, len(ox) - len(desen[4]))), where="mid", label="k=4")
        a_.set_title("1D örtüşme sayısı"); a_.legend(); a_.set_xlabel("çıkış indisi")
        continue
    g = a_.imshow(im, cmap="viridis"); a_.set_title(ad); a_.axis("off"); plt.colorbar(g, ax=a_, fraction=0.046)
plt.tight_layout(); plt.savefig(CIKTI / "0024_dama_tahtasi.png", dpi=110); plt.close()

# ================================================================== 5
baslik("5. DeepLab: genişletilmiş evrişim, çıkış adımı, ASPP")
torch.manual_seed(0)
xd = torch.randn(1, 2, 20, 20, dtype=torch.float64)
wd = torch.randn(3, 2, 3, 3, dtype=torch.float64)
print("genişletilmiş evrişim (rate r) = çekirdeğin arasına r-1 sıfır eklenmiş evrişim:")
for r in (1, 2, 4, 6):
    ke = 3 + 2 * (r - 1)
    wz = torch.zeros(3, 2, ke, ke, dtype=torch.float64)
    wz[:, :, ::r, ::r] = wd
    a = F.conv2d(xd, wd, dilation=r, padding=r)
    b = F.conv2d(xd, wz, padding=(ke - 1) // 2)
    print(f"  r={r}: etkin çekirdek {ke}x{ke} (= k + (k-1)(r-1)), çıkış {tuple(a.shape[2:])}, fark {float((a - b).abs().max()):.1e}")
print("alıcı alan: 3x3 katmanları (stride 1) arka arkaya; her katman RF'ye (k-1)*r ekler")
for oranlar in ([1, 1, 1], [1, 2, 4], [1, 2, 5], [2, 4, 8]):
    rf = 1 + sum(2 * r for r in oranlar)
    print(f"  oranlar {oranlar}: RF = 1 + sum(2r) = {rf}")

print("\nResNet-50, 512x512, tek görüntü: çıkış adımı (OS) 32 / 16 / 8 (torchvision replace_stride_with_dilation)")
girdi = torch.randn(1, 3, 512, 512, device=cihaz)
for os_, rep in ((32, [False, False, False]), (16, [False, False, True]), (8, [False, True, True])):
    torch.manual_seed(0)
    rn = torchvision.models.resnet50(weights=None, replace_stride_with_dilation=rep).to(cihaz).eval()
    govde = nn.Sequential(rn.conv1, rn.bn1, rn.relu, rn.maxpool, rn.layer1, rn.layer2, rn.layer3, rn.layer4)
    torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize()
    with torch.no_grad():
        with FlopCounterMode(display=False) as fc_:
            cikis = govde(girdi)
        for _ in range(3):
            govde(girdi)
        torch.cuda.synchronize(); t0 = time.time()
        for _ in range(10):
            govde(girdi)
        torch.cuda.synchronize(); ms = (time.time() - t0) / 10 * 1000
    print(f"  OS={os_:2d}: layer4 çıkışı {tuple(cikis.shape[1:])}  oran {512 // cikis.shape[-1]}  FLOP {fc_.get_total_flops() / 1e9:7.1f} G  "
          f"tepe bellek {torch.cuda.max_memory_allocated() / 2 ** 20:6.0f} MiB  ileri {ms:6.1f} ms")
    del rn, govde
torch.cuda.empty_cache()


class ASPP(nn.Module):
    def __init__(self, cin=2048, c=256, oranlar=(6, 12, 18)):
        super().__init__()
        def blok(k, r):
            return nn.Sequential(nn.Conv2d(cin, c, k, padding=0 if k == 1 else r, dilation=r, bias=False), nn.BatchNorm2d(c), nn.ReLU())
        self.kollar = nn.ModuleList([blok(1, 1)] + [blok(3, r) for r in oranlar])
        self.havuz = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(cin, c, 1, bias=False), nn.BatchNorm2d(c), nn.ReLU())
        self.proje = nn.Sequential(nn.Conv2d(c * (len(oranlar) + 2), c, 1, bias=False), nn.BatchNorm2d(c), nn.ReLU())

    def forward(self, x):
        cik = [k(x) for k in self.kollar]
        g = F.interpolate(self.havuz(x), size=x.shape[-2:], mode="bilinear", align_corners=False)
        return self.proje(torch.cat(cik + [g], 1))


aspp = ASPP().eval()
za = aspp(torch.randn(1, 2048, 32, 32))
agirlik = sum(q.numel() for n_, q in aspp.named_parameters() if q.dim() == 4)
formul = 2048 * 256 + 3 * 2048 * 256 * 9 + 2048 * 256 + 5 * 256 * 256
print(f"\nASPP (OS16, oranlar 6/12/18): girdi (1,2048,32,32) -> çıkış {tuple(za.shape)}; evrişim ağırlığı sayısı {agirlik:,} (formül {formul:,})")
print(f"  katkılar: 1x1 {2048 * 256:,} + 3 dilimli 3x3 {3 * 2048 * 256 * 9:,} + havuz 1x1 {2048 * 256:,} + proje {5 * 256 * 256:,}")

print("\nbüyük oranda çekirdek noktaları: ortalama sınır içi kesir (3x3 çekirdeğin 9 noktasından kaçı dolgu dışında)")
for n_ in (17, 33):
    satir = []
    for r in (1, 6, 12, 18, 24, 36, 64):
        o = F.conv2d(torch.ones(1, 1, n_, n_), torch.ones(1, 1, 3, 3), dilation=r, padding=r)
        satir.append(f"r={r}: {float(o.mean()) / 9:.3f}")
    print(f"  harita {n_}x{n_}: " + "   ".join(satir))
n_ = 33
xk = torch.randn(1, 1, n_, n_, dtype=torch.float64)
wk3 = torch.randn(1, 1, 3, 3, dtype=torch.float64)
a = F.conv2d(xk, wk3, dilation=40, padding=40)
b = F.conv2d(xk, wk3[:, :, 1:2, 1:2])
print(f"  r=40 > 33: dilimli 3x3 çıkışı = merkez ağırlıklı 1x1 çıkışı; fark {float((a - b).abs().max()):.1e}  (sekiz uç ağırlık hep dolguya düşer)")

# ================================================================== 6
baslik("6. U-Net: özgün ağ ve küçük ağ")


class OzgunUNet(nn.Module):
    """Makaledeki ağ: dolgusuz 3x3, 2x2 maxpool, 2x2 yukarı evrişim, kırpmalı atlama, 64..1024 kanal."""
    def __init__(self, cin=1, K=2):
        super().__init__()
        ch = [64, 128, 256, 512, 1024]
        def iki(a, b):
            return nn.Sequential(nn.Conv2d(a, b, 3), nn.ReLU(), nn.Conv2d(b, b, 3), nn.ReLU())
        self.enc = nn.ModuleList([iki(cin, 64), iki(64, 128), iki(128, 256), iki(256, 512)])
        self.alt = iki(512, 1024)
        self.yuk = nn.ModuleList([nn.ConvTranspose2d(a, b, 2, stride=2) for a, b in zip(ch[:0:-1], ch[-2::-1])])
        self.dec = nn.ModuleList([iki(2 * b, b) for b in ch[-2::-1]])
        self.son = nn.Conv2d(64, K, 1)

    def forward(self, x):
        atla = []
        for e in self.enc:
            x = e(x); atla.append(x); x = F.max_pool2d(x, 2)
        x = self.alt(x)
        for yk, d, s in zip(self.yuk, self.dec, atla[::-1]):
            x = yk(x)
            o = (s.shape[-1] - x.shape[-1]) // 2
            x = d(torch.cat([s[:, :, o:o + x.shape[-2], o:o + x.shape[-1]], x], 1))
        return self.son(x)


og = OzgunUNet()
sayi_evr = sum(1 for m in og.modules() if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)))
print(f"özgün U-Net: {sayi_evr} evrişim katmanı (makale: 23), parametre {sum(q.numel() for q in og.parameters()):,}")
boyut = [572]
b_ = 572
yol = []
for i in range(4):
    b_ -= 4; yol.append(b_); b_ //= 2
b_ -= 4
dip = b_
print("kademe sonu boyları (atlama haritaları, iki 3x3'ten sonra): " + ", ".join(str(v) for v in yol) + f"; dip (son iki 3x3 sonrası) {dip}")
for i in range(4):
    b_ = b_ * 2 - 4
print(f"genişleyen yol sonu: {b_} (makale: 388)")
with torch.no_grad():
    zo = og(torch.randn(1, 1, 572, 572))
print(f"ileri geçiş denetimi: girdi (1,1,572,572) -> çıkış {tuple(zo.shape)}")


class Blok(nn.Sequential):
    def __init__(self, a, b):
        super().__init__(nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True),
                         nn.Conv2d(b, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True))


class KucukUNet(nn.Module):
    """3 havuzlu, aynı dolgulu U-Net. skip=False: aynı ağ, atlamasız (kodlayıcı-çözücü)."""
    def __init__(self, cin=3, K=4, c=(16, 32, 64, 128), skip=True):
        super().__init__()
        self.skip = skip
        self.enc = nn.ModuleList([Blok(cin, c[0]), Blok(c[0], c[1]), Blok(c[1], c[2])])
        self.alt = Blok(c[2], c[3])
        self.yuk = nn.ModuleList([nn.ConvTranspose2d(c[3], c[2], 2, stride=2), nn.ConvTranspose2d(c[2], c[1], 2, stride=2),
                                  nn.ConvTranspose2d(c[1], c[0], 2, stride=2)])
        m = 2 if skip else 1
        self.dec = nn.ModuleList([Blok(m * c[2], c[2]), Blok(m * c[1], c[1]), Blok(m * c[0], c[0])])
        self.son = nn.Conv2d(c[0], K, 1)

    def forward(self, x):
        atla = []
        for e in self.enc:
            x = e(x); atla.append(x); x = F.max_pool2d(x, 2)
        x = self.alt(x)
        for yk, d, s in zip(self.yuk, self.dec, atla[::-1]):
            x = yk(x)
            x = d(torch.cat([s, x], 1) if self.skip else x)
        return self.son(x)


ku = KucukUNet()
print("\nküçük U-Net (96x96 girdi): kademe  çözünürlük  kodlayıcı kanal  çözücü girdisi (yukarı + atlama)")
for i, (r, ck, cd) in enumerate([(96, 16, 32), (48, 32, 64), (24, 64, 128)]):
    print(f"   {i + 1}        {r:3d}x{r:<3d}      {ck:3d}              {cd // 2:3d} + {cd // 2:3d} = {cd:3d}")
print(f"   dip      12x12        128")
print(f"parametre: atlamalı {sum(q.numel() for q in KucukUNet(skip=True).parameters()):,}   atlamasız {sum(q.numel() for q in KucukUNet(skip=False).parameters()):,}")

# ================================================================== 7
baslik("7. Eğitim: sentetik şekil verisi")
SINIFLAR = ["zemin", "disk", "dikdortgen", "kucuk_kare"]
KS = 4
H = 96


def uret(n, tohum):
    r = np.random.default_rng(tohum)
    X = np.zeros((n, 3, H, H), np.float32)
    Y = np.zeros((n, H, H), np.int64)
    yy_, xx_ = np.mgrid[:H, :H]
    for i in range(n):
        g = r.uniform(0.0, 0.5, 3)[:, None, None] + r.uniform(-0.3, 0.3, 3)[:, None, None] * (xx_ / H * r.uniform(-1, 1) + yy_ / H * r.uniform(-1, 1))
        img = g * np.ones((3, H, H))
        lab = np.zeros((H, H), np.int64)
        olusum = []
        for _ in range(r.integers(2, 5)):
            olusum.append(1 if r.random() < 0.5 else 2)
        if r.random() < 0.6:
            olusum.append(3)
        for s in olusum:
            col = r.uniform(0.3, 1.0, 3)[:, None, None]
            cy, cx = r.integers(8, H - 8, 2)
            if s == 1:
                rad = r.integers(8, 17)
                m = (yy_ - cy) ** 2 + (xx_ - cx) ** 2 <= rad ** 2
            elif s == 2:
                hh, ww = r.integers(8, 19, 2)
                m = (abs(yy_ - cy) <= hh) & (abs(xx_ - cx) <= ww)
            else:
                a = r.integers(2, 4)
                m = (abs(yy_ - cy) <= a) & (abs(xx_ - cx) <= a)
            img = np.where(m, col, img)
            lab[m] = s
        img = img + r.normal(0, 0.12, img.shape)
        X[i] = img.astype(np.float32)
        Y[i] = lab
    return torch.tensor(X), torch.tensor(Y)


t0 = time.time()
Xtr, Ytr = uret(1200, 1)
Xte, Yte = uret(300, 2)
print(f"veri: eğitim {tuple(Xtr.shape)}, sınama {tuple(Xte.shape)}, üretim {time.time() - t0:.1f} sn")
frek = np.bincount(Ytr.numpy().ravel(), minlength=KS) / Ytr.numel()
print("sınıf sıklığı (eğitim):", {SINIFLAR[i]: round(float(frek[i]), 4) for i in range(KS)})
agir = np.median(frek) / frek
print("ortanca-sıklık ağırlığı w_c = ortanca(f)/f_c:", np.round(agir, 3))
Xtr, Ytr, Xte, Yte = Xtr.to(cihaz), Ytr.to(cihaz), Xte.to(cihaz), Yte.to(cihaz)
W_ce = torch.tensor(agir, dtype=torch.float32, device=cihaz)
W_kok = torch.tensor(np.sqrt(agir), dtype=torch.float32, device=cihaz)
print("karekök ağırlık sqrt(w_c):", np.round(np.sqrt(agir), 3))


def sinir(l):
    """Etiket haritasında komşusundan (sağ, alt) farklı piksel ve komşusu: sınır bandı (N, H, W) bool."""
    s = torch.zeros_like(l, dtype=torch.bool)
    d1 = l[:, :, 1:] != l[:, :, :-1]
    d2 = l[:, 1:, :] != l[:, :-1, :]
    s[:, :, 1:] |= d1; s[:, :, :-1] |= d1
    s[:, 1:, :] |= d2; s[:, :-1, :] |= d2
    return s


def sinir_f1(tahmin, gercek, tol=2):
    bp, bg = sinir(tahmin), sinir(gercek)
    gen = lambda b: F.max_pool2d(b.float().unsqueeze(1), 2 * tol + 1, 1, tol)[:, 0] > 0
    tp_p = (bp & gen(bg)).sum().item(); tp_r = (bg & gen(bp)).sum().item()
    P = tp_p / max(bp.sum().item(), 1); R = tp_r / max(bg.sum().item(), 1)
    return 2 * P * R / max(P + R, 1e-12), P, R


def degerlendir(model, X, Y):
    model.eval()
    tahmin = []
    with torch.no_grad():
        for i in range(0, len(X), 100):
            tahmin.append(model(X[i:i + 100]).argmax(1))
    T = torch.cat(tahmin)
    Cm = karisiklik(Y.cpu().numpy(), T.cpu().numpy(), KS)
    f1, P, R = sinir_f1(T, Y)
    return dict(C=Cm, miou=miou(Cm), acc=piksel_dogruluk(Cm), iou=iou_sinif(Cm), f1=f1, P=P, R=R, T=T)


def egit(ad, skip=True, kayip="ce", tohum=0, ep=14, bs=24):
    torch.manual_seed(tohum)
    model = KucukUNet(skip=skip).to(cihaz)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    adim = ep * math.ceil(len(Xtr) / bs)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=adim)
    g = torch.Generator(device="cpu").manual_seed(tohum)
    egri = []
    t0 = time.time()
    for e in range(ep):
        model.train()
        perm = torch.randperm(len(Xtr), generator=g).to(cihaz)
        for i in range(0, len(Xtr), bs):
            idx = perm[i:i + bs]
            x, y = Xtr[idx], Ytr[idx]
            # sağa-sola ve yukarı-aşağı çevirme (etiketle birlikte)
            if torch.rand(1).item() < 0.5:
                x, y = x.flip(-1), y.flip(-1)
            if torch.rand(1).item() < 0.5:
                x, y = x.flip(-2), y.flip(-2)
            lg = model(x)
            if kayip == "ce":
                L = F.cross_entropy(lg, y)
            elif kayip == "wce":
                L = agirlikli_ce(lg, y, W_ce)
            elif kayip == "wkok":
                L = agirlikli_ce(lg, y, W_kok)
            else:
                L = yumusak_dice(F.softmax(lg, 1), F.one_hot(y, KS).permute(0, 3, 1, 2).float())
            opt.zero_grad(set_to_none=True)
            L.backward()
            opt.step(); sch.step()
        if e % 2 == 1 or e == ep - 1:
            egri.append((e + 1, degerlendir(model, Xte, Yte)["miou"]))
    sonuc = degerlendir(model, Xte, Yte)
    sonuc["egri"] = egri
    sonuc["sure"] = time.time() - t0
    sonuc["model"] = model
    return sonuc


SEED = (0, 1, 2)
ayarlar = [("U-Net, CE", dict(skip=True, kayip="ce")),
           ("U-Net, ağırlıklı CE", dict(skip=True, kayip="wce")),
           ("U-Net, karekök ağ. CE", dict(skip=True, kayip="wkok")),
           ("U-Net, yumuşak Dice", dict(skip=True, kayip="dice")),
           ("atlamasız, CE", dict(skip=False, kayip="ce"))]
SON = {}
print(f"\n{'model':23s} {'tohum':>5s} {'mIoU':>7s} {'piksel d.':>9s} {'IoU zemin':>9s} {'disk':>7s} {'dikdört.':>8s} {'küçük kare':>10s} {'sınır F1':>8s}  süre")
for ad, kw in ayarlar:
    for sd in SEED:
        s = egit(ad, tohum=sd, **kw)
        SON[(ad, sd)] = s
        i = s["iou"]
        print(f"{ad:23s} {sd:5d} {s['miou']:7.4f} {s['acc']:9.4f} {i[0]:9.4f} {i[1]:7.4f} {i[2]:8.4f} {i[3]:10.4f} {s['f1']:8.4f}  {s['sure']:.0f} sn")
print("\ntohum ortalaması (3 tohum):")
print(f"{'model':23s} {'mIoU':>7s} {'piksel d.':>9s} {'küçük kare IoU':>14s} {'sınır F1':>8s} {'sınır P':>8s} {'sınır R':>8s}")
for ad, _ in ayarlar:
    r = [SON[(ad, sd)] for sd in SEED]
    print(f"{ad:23s} {np.mean([q['miou'] for q in r]):7.4f} {np.mean([q['acc'] for q in r]):9.4f} {np.mean([q['iou'][3] for q in r]):14.4f} "
          f"{np.mean([q['f1'] for q in r]):8.4f} {np.mean([q['P'] for q in r]):8.4f} {np.mean([q['R'] for q in r]):8.4f}")

# ================================================================== 8
baslik("8. mIoU: birleşik karışıklık matrisi ve görüntü başına ortalama")
s = SON[("U-Net, CE", 0)]
T = s["T"].cpu().numpy()
Yn = Yte.cpu().numpy()
print("model: U-Net, CE, tohum 0")
print("birleşik karışıklık matrisi (satır: gerçek, sütun: tahmin):")
print(s["C"])
print(f"birleşik mIoU (Bölüm 1 formülü, tüm piksellerden): {s['miou']:.4f}")
per = []
for i in range(len(Yn)):
    Ci = karisiklik(Yn[i], T[i], KS)
    per.append(miou(Ci))
vr = [karisiklik(Yn[i], T[i], KS) for i in range(len(Yn))]
print(f"görüntü başına mIoU ortalaması (görüntüde olmayan sınıf nan, atlanır): {np.nanmean(per):.4f}")
tam = [i for i in range(len(Yn)) if (Yn[i] == 3).any()]
iou3_per = np.nanmean([iou_sinif(vr[i])[3] for i in tam])
print(f"küçük kare IoU: birleşik {s['iou'][3]:.4f}; yalnız küçük kare içeren {len(tam)} görüntünün ortalaması {iou3_per:.4f}")
print(f"küçük kare içermeyen görüntülerde yalancı pozitif piksel (küçük kare diye tahmin): {int(sum(vr[i][:, 3].sum() for i in range(len(Yn)) if i not in set(tam)))}")

fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
for ad, _ in ayarlar:
    for sd in SEED:
        e = SON[(ad, sd)]["egri"]
        ax[0].plot([a for a, _ in e], [b for _, b in e], marker="o", ms=3, label=f"{ad} s{sd}", ls="-" if sd == 0 else "--")
ax[0].set_xlabel("dönem"); ax[0].set_ylabel("sınama mIoU"); ax[0].legend(fontsize=6); ax[0].grid(alpha=.3)
ad_ = [a for a, _ in ayarlar]
ax[1].bar(range(len(ad_)), [np.mean([SON[(a, sd)]["f1"] for sd in SEED]) for a in ad_])
ax[1].set_xticks(range(len(ad_))); ax[1].set_xticklabels([a.replace(", ", "\n") for a in ad_], fontsize=7)
ax[1].set_ylabel("sınır F1 (tol 2 px)"); ax[1].set_ylim(0.5, 1)
plt.tight_layout(); plt.savefig(CIKTI / "0024_egitim_egrileri.png", dpi=110); plt.close()

from matplotlib.colors import ListedColormap
renk = ListedColormap(["#222222", "#4c78a8", "#f58518", "#e45756"])
fig, ax = plt.subplots(4, 5, figsize=(11, 9))
modeller = [SON[("U-Net, CE", 0)], SON[("atlamasız, CE", 0)], SON[("U-Net, yumuşak Dice", 0)]]
basl = ["görüntü", "gerçek", "U-Net CE", "atlamasız CE", "U-Net Dice"]
sec = [i for i in tam][:4]
for r_, i in enumerate(sec):
    im = np.clip(Xte[i].cpu().numpy().transpose(1, 2, 0), 0, 1)
    gor = [im, Yn[i]] + [m["T"][i].cpu().numpy() for m in modeller]
    for c_, g_ in enumerate(gor):
        if c_ == 0:
            ax[r_, c_].imshow(g_)
        else:
            ax[r_, c_].imshow(g_, cmap=renk, vmin=0, vmax=3, interpolation="nearest")
        ax[r_, c_].axis("off")
        if r_ == 0:
            ax[r_, c_].set_title(basl[c_])
plt.tight_layout(); plt.savefig(CIKTI / "0024_tahminler.png", dpi=100); plt.close()
baslik("9. Sınır hatası")
print("disk yarıçapı R, tahmin yarıçapı R-1 (her yönde 1 piksel içeri): IoU (ayrık diskler) ve (R-1)^2/R^2")
yg, xg_ = np.mgrid[:64, :64]
for R in (3, 5, 10, 20):
    d2 = (yg - 32) ** 2 + (xg_ - 32) ** 2
    A, B = d2 <= R ** 2, d2 <= (R - 1) ** 2
    print(f"  R={R:2d}: alan {int(A.sum()):4d} -> {int(B.sum()):4d}  IoU {(A & B).sum() / (A | B).sum():.4f}  kuram {(R - 1) ** 2 / R ** 2:.4f}")
hata = (s["T"] != Yte)
bant = F.max_pool2d(sinir(Yte).float().unsqueeze(1), 5, 1, 2)[:, 0] > 0
print(f"\nU-Net, CE, tohum 0, sınama kümesi: sınır bandı (gerçek sınıra 2 piksel) piksellerin %{100 * bant.float().mean().item():.2f}'ini kaplar")
print(f"  hatalı piksellerin %{100 * (hata & bant).sum().item() / hata.sum().item():.1f}'i bu bandın içinde  ({int((hata & bant).sum())}/{int(hata.sum())})")
print("  sınır F1 toleransa göre (tol piksel): " + "   ".join(f"tol={t}: {sinir_f1(s['T'], Yte, t)[0]:.4f}" for t in (0, 1, 2, 4)))

print("\nPNG: 0024_dama_tahtasi.png, 0024_egitim_egrileri.png, 0024_tahminler.png")
