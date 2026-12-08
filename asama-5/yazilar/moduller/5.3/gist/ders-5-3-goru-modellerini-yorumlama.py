"""Ders 0010 — Görü modellerini yorumlama: Grad-CAM ve dikkat haritaları.

Bölümler:
  1. Elle örnekler: Grad-CAM ve CAM (2 kanal, 2x2), doygunluk ve bütünleşik
     gradyanlar, dikkat yayılımı (3 belirteç, 2 katman), silme eğrisinin alanı
  2. ResNet-50'de Grad-CAM sıfırdan (hook): CAM'in özel durum olması,
     pytorch-grad-cam ile karşılaştırma, sınıf ayırt ediciliği, hedef katman
  3. Girdi gradyanı (saliency), SmoothGrad, bütünleşik gradyanlar:
     tamlık hatası adım sayısına göre, iki taban çizgisi
  4. ViT-S/16'da dikkat haritası ve dikkat yayılımı; ViT Grad-CAM ile karşılaştırma
  5. Silme ve ekleme eğrileri (sadakat)
  6. Akıl sağlığı denetimi: ağırlıkları üstten alta rastgeleleştirme
  7. Güvenlik kamerası örneği: zaman damgasına bakan model (kestirme öğrenme)
GPU, gpu_calistir.py ile çalıştırılır. Tohum sabit; 7. bölümde cuDNN belirlenimci kipte.
Ağırlıklar asama-5/agirlik altına iner.
"""
import importlib.metadata
import os
import time
from pathlib import Path

KOK = Path(__file__).resolve().parents[2]                 # ml-yol-haritasi
os.environ.setdefault("TORCH_HOME", str(KOK / "asama-5/agirlik/torch"))
os.environ.setdefault("HF_HOME", str(KOK / "asama-5/agirlik/hf"))

import cv2
import matplotlib
matplotlib.use("Agg")                                     # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np
import scipy.stats
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torchvision.models import ResNet50_Weights, resnet50
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

t_bas = time.time()
CIKTI = KOK / "asama-5/kod/cikti"
CIKTI.mkdir(exist_ok=True)
GORUNTU = KOK / "asama-4/veri/opencv"
CIHAZ = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0)
np.random.seed(0)
# TF32 kapalı: iki ayrı ileri geçiş (bizim kod ve kütüphane) aynı float32 sonucu versin
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
np.set_printoptions(precision=4, suppress=True)
print(f"torch {torch.__version__}, torchvision {torchvision.__version__}, timm {timm.__version__}, "
      f"grad-cam {importlib.metadata.version('grad-cam')}, "
      f"cihaz {CIHAZ}")


# ================================================================ yardımcılar
class Normalize(nn.Module):
    """[0, 1] aralığındaki RGB girdiyi normalize edip modele verir.

    Bütün bozmalar (gürültü, taban çizgisi, silme) ham piksel uzayında yapılır;
    normalizasyon modelin bir parçası olur."""

    def __init__(self, model, ort, ss):
        super().__init__()
        self.m = model
        self.register_buffer("ort", torch.tensor(ort).view(1, 3, 1, 1))
        self.register_buffer("ss", torch.tensor(ss).view(1, 3, 1, 1))

    def forward(self, x):
        return self.m((x - self.ort) / self.ss)


def goruntu_oku(ad, boy=224):
    """BGR dosyayı oku, boy x boy'a küçült (en-boy oranı korunmaz), RGB [0,1] tensör."""
    b = cv2.imread(str(GORUNTU / ad))
    r = cv2.cvtColor(cv2.resize(b, (boy, boy), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    return torch.from_numpy(r).permute(2, 0, 1).float().div(255).unsqueeze(0)


def girdi_gradyani(model, x, c):
    """y^c'nin girdiye göre gradyanı. x: (B, 3, H, W); her örnek için aynı sınıf c."""
    x = x.clone().requires_grad_(True)
    y = model(x)[:, c].sum()                              # toplam: örnekler bağımsız
    (g,) = torch.autograd.grad(y, x)
    return g


def olcekle(h):
    """Haritayı [0, 1]'e çek (en küçük 0, en büyük 1). Sabit haritada sıfır döner."""
    h = h - h.min()
    return h / (h.max() + 1e-12)


def spearman(a, b):
    """İki haritanın sıra korelasyonu; biri sabitse tanımsız (nan)."""
    a, b = np.ravel(a), np.ravel(b)
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(scipy.stats.spearmanr(a, b).statistic)


# ================================================================ 1. elle örnekler
print("\n=== 1. Elle örnekler ===")
# 1a. Grad-CAM ve CAM: iki kanal, 2x2 öznitelik haritası
A = torch.tensor([[[1., 0.], [2., 1.]],
                  [[0., 3.], [1., 0.]]], dtype=torch.float64, requires_grad=True)
w = torch.tensor([2., -1.], dtype=torch.float64)          # sınıf c'nin GAP-doğrusal ağırlıkları
y = (w * A.mean(dim=(1, 2))).sum()                        # y^c = sum_k w_k * GAP(A^k)
(dA,) = torch.autograd.grad(y, A)
Z = 4
alfa = dA.sum(dim=(1, 2)) / Z                             # denklem (1)
on_relu = (alfa.view(2, 1, 1) * A.detach()).sum(0)
gradcam = on_relu.clamp(min=0)                            # denklem (2)
cam = (w.view(2, 1, 1) * A.detach()).sum(0)               # CAM: sum_k w_k A^k
print("y^c =", y.item())
print("dy/dA^1 =", dA[0].numpy().ravel(), " dy/dA^2 =", dA[1].numpy().ravel())
print("alfa =", alfa.numpy(), " Z * alfa =", (Z * alfa).numpy(), " w =", w.numpy())
print("ReLU öncesi harita =", on_relu.numpy().ravel(), " Grad-CAM =", gradcam.numpy().ravel())
print("CAM =", cam.numpy().ravel(), " CAM / (Z * ReLU öncesi) =", (cam / (Z * on_relu)).numpy().ravel())

# 1b. CAM'in tanımsız olduğu bir baş: y = sum_ij A^1_ij A^2_ij (çift doğrusal)
A2 = A.detach().clone().requires_grad_(True)
y2 = (A2[0] * A2[1]).sum()
(dA2,) = torch.autograd.grad(y2, A2)
alfa2 = dA2.sum(dim=(1, 2)) / Z
print("çift doğrusal baş: y =", y2.item(), " alfa =", alfa2.numpy(),
      " Grad-CAM =", (alfa2.view(2, 1, 1) * A2.detach()).sum(0).clamp(min=0).numpy().ravel())

# 1c. Doygunluk: f(x) = 1 - ReLU(1 - x1 - x2) = min(1, x1 + x2)
def f_doy(x):
    return 1 - F.relu(1 - x[..., 0] - x[..., 1])

x = torch.tensor([1.5, 0.5], dtype=torch.float64, requires_grad=True)
(gx,) = torch.autograd.grad(f_doy(x), x)
print("doygunluk: f(x) =", f_doy(x).item(), " f(0) =", f_doy(torch.zeros(2, dtype=torch.float64)).item(),
      " gradyan =", gx.numpy(), " gradyan*girdi =", (gx * x.detach()).numpy())


def ig_kural(f, x, taban, m, kural):
    """Bütünleşik gradyanlar, m adımlı Riemann toplamı. kural: 'sag' ya da 'orta'."""
    s = torch.arange(1, m + 1, dtype=torch.float64)
    a = s / m if kural == "sag" else (s - 0.5) / m
    yol = (taban + a.view(-1, 1) * (x - taban)).requires_grad_(True)
    (g,) = torch.autograd.grad(f(yol).sum(), yol)
    return (x - taban) * g.mean(0), a


for kural in ("sag", "orta"):
    ig, a = ig_kural(f_doy, x.detach(), torch.zeros(2, dtype=torch.float64), 4, kural)
    print(f"IG m=4 kural={kural}: yol kesri κ = {a.numpy()} -> IG = {ig.numpy()}, toplam = {ig.sum().item():.4f}")
ig, _ = ig_kural(f_doy, x.detach(), torch.zeros(2, dtype=torch.float64), 1000, "orta")
print("IG m=1000 orta:", ig.numpy(), " toplam =", round(ig.sum().item(), 6), " f(x)-f(0) = 1.0")

# 1d. Dikkat yayılımı: 3 belirteç (0 = CLS), 2 katman, tek baş
A_1 = np.array([[0.2, 0.6, 0.2], [0.5, 0.5, 0.0], [0.0, 0.5, 0.5]])
A_2 = np.array([[0.4, 0.2, 0.4], [0.0, 1.0, 0.0], [0.5, 0.0, 0.5]])
I3 = np.eye(3)
At1, At2 = 0.5 * A_1 + 0.5 * I3, 0.5 * A_2 + 0.5 * I3
R = At2 @ At1
print("Ã1 =\n", At1, "\nÃ2 =\n", At2, "\nR = Ã2 Ã1 =\n", R)
print("satır toplamları:", R.sum(1), " CLS satırı (yamalar 1, 2):", R[0, 1:], " ham son katman:", A_2[0, 1:])

# 1e. Silme eğrisinin alanı (yamuk kuralı)
kesir = np.linspace(0, 1, 5)
p_iyi = np.array([0.9, 0.3, 0.1, 0.05, 0.02])
p_rast = np.array([0.9, 0.8, 0.6, 0.3, 0.02])
print("silme AUC: iyi harita", round(np.trapezoid(p_iyi, kesir), 4),
      " rastgele sıra", round(np.trapezoid(p_rast, kesir), 4))


# ================================================================ 2. Grad-CAM (ResNet-50)
print("\n=== 2. Grad-CAM sıfırdan (ResNet-50, IMAGENET1K_V1) ===")
agirlik = ResNet50_Weights.IMAGENET1K_V1
SINIF = agirlik.meta["categories"]
r50 = Normalize(resnet50(weights=agirlik), (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)).eval().to(CIHAZ)
for p in r50.parameters():
    p.requires_grad_(False)                               # yalnız girdiye/aktivasyona gradyan

goruntuler = {ad: goruntu_oku(ad).to(CIHAZ) for ad in ("fruits.jpg", "messi5.jpg", "baboon.jpg")}
with torch.no_grad():
    for ad, xg in goruntuler.items():
        p = r50(xg).softmax(1)[0]
        t = p.topk(3)
        print(f"{ad:11s}", ", ".join(f"{SINIF[i]} ({i}) {v:.3f}" for v, i in zip(t.values.tolist(), t.indices.tolist())))


def gradcam_sifirdan(model, katman, x, c):
    """Hook'larla Grad-CAM. Dönüş: ReLU'lu harita (h, w), ReLU öncesi harita, alfa, A."""
    kayit = {}

    def ileri_kanca(modul, girdi, cikti):
        kayit["A"] = cikti                                # A^k: (1, K, h, w)
        cikti.register_hook(lambda g: kayit.__setitem__("dA", g))   # geri geçişte dy/dA

    h = katman.register_forward_hook(ileri_kanca)
    try:
        y = model(x)[0, c]                                # softmax öncesi skor y^c
        model.zero_grad(set_to_none=True)
        y.backward()
    finally:
        h.remove()
    A_, dA_ = kayit["A"].detach()[0], kayit["dA"][0]
    Z_ = A_.shape[1] * A_.shape[2]
    alfa_ = dA_.sum(dim=(1, 2)) / Z_                      # denklem (1): küresel ortalama
    on = (alfa_.view(-1, 1, 1) * A_).sum(0)               # sum_k alfa_k A^k
    return on.clamp(min=0), on, alfa_, A_, y.item()


def buyut(h, boy=224):
    """(h, w) haritayı ikili doğrusal aradeğerlemeyle boy x boy'a büyüt."""
    return F.interpolate(h[None, None], size=(boy, boy), mode="bilinear", align_corners=False)[0, 0]


x_m = goruntuler["fruits.jpg"].clone().requires_grad_(True)
LIMON, PORTAKAL = 951, 950
gc, on, alfa_r, A_r, y_r = gradcam_sifirdan(r50, r50.m.layer4, x_m, LIMON)
Wfc = r50.m.fc.weight[LIMON]
print(f"layer4 çıkışı A: {tuple(A_r.shape)}, Z = {A_r.shape[1] * A_r.shape[2]}")
print(f"CAM özel durumu: max |Z * alfa - w_fc| = {(49 * alfa_r - Wfc).abs().max().item():.2e} (eşik 1e-5)")
cam_r = (Wfc.view(-1, 1, 1) * A_r).sum(0)              # CAM: sum_k w_k^c A^k
print(f"CAM haritası = 49 * ReLU öncesi Grad-CAM: max fark = {(cam_r - 49 * on).abs().max().item():.2e}")
print(f"GAP(CAM) + b = {(cam_r.mean() + r50.m.fc.bias[LIMON]).item():.4f}, y^c = {y_r:.4f}")

# pytorch-grad-cam ile karşılaştırma. Kütüphanenin yolu: ReLU -> min-max -> cv2.resize -> yeniden min-max.
# İkinci ölçekleme gerekir: 7x7 -> 224x224 büyütmede örnek noktaları hücre merkezine denk gelmez,
# büyütülmüş haritanın en büyüğü 1'in biraz altında kalır.
def kutuphane_gibi(h):
    h = h - h.min()
    h = h / (1e-7 + h.max())
    h = cv2.resize(np.float32(h), (224, 224))          # ikili doğrusal
    h = h - h.min()
    return h / (1e-7 + h.max())


with GradCAM(model=r50, target_layers=[r50.m.layer4]) as gcam:
    onun = gcam(input_tensor=goruntuler["fruits.jpg"].clone().requires_grad_(True),
                targets=[ClassifierOutputTarget(LIMON)])[0]
tek = gc.cpu().numpy() - gc.cpu().numpy().min()
tek = cv2.resize(np.float32(tek / (1e-7 + tek.max())), (224, 224))
print(f"tek ölçekleme: büyütülmüş haritanın en büyüğü {tek.max():.5f}, kütüphaneyle max fark "
      f"{np.abs(tek - onun).max():.2e}")
fark = np.abs(kutuphane_gibi(gc.cpu().numpy()) - onun).max()
print(f"pytorch-grad-cam ile max fark (224x224, [0,1] ölçek): {fark:.2e} (eşik 1e-4) -> "
      f"{'geçti' if fark < 1e-4 else 'KALDI'}")

# Sınıf ayırt ediciliği: limon sağ altta, portakal dilimi ortada-solda
haritalar = {}
for ad, c in (("limon", LIMON), ("portakal", PORTAKAL)):
    xg = goruntuler["fruits.jpg"].clone().requires_grad_(True)
    h, *_ = gradcam_sifirdan(r50, r50.m.layer4, xg, c)
    H = buyut(h).cpu().numpy()
    haritalar[ad] = H
    sag_alt = H[112:, 112:].sum() / H.sum()
    yy, xx = np.mgrid[0:224, 0:224]
    print(f"{ad:9s}: haritanın sağ alt çeyrekteki payı {sag_alt:.3f}; "
          f"ağırlık merkezi (satır, sütun) = ({(yy * H).sum() / H.sum():.0f}, {(xx * H).sum() / H.sum():.0f})")

# Hedef katmanın çözünürlüğe etkisi
katman_haritalari = {}
for ad in ("layer2", "layer3", "layer4"):
    xg = goruntuler["fruits.jpg"].clone().requires_grad_(True)
    h, on_, alfa_, A_, _ = gradcam_sifirdan(r50, getattr(r50.m, ad), xg, LIMON)
    katman_haritalari[ad] = buyut(h).cpu().numpy()
    H = katman_haritalari[ad]
    print(f"{ad}: A şekli {tuple(A_.shape)}, piksel başına harita hücresi {224 // A_.shape[1]}x{224 // A_.shape[1]}, "
          f"sağ alt çeyrek payı {H[112:, 112:].sum() / max(H.sum(), 1e-12):.3f}, "
          f"sıfırdan büyük hücre oranı {(h > 0).float().mean().item():.2f}")

fig, ax = plt.subplots(1, 5, figsize=(15, 3.4))
img_m = goruntuler["fruits.jpg"][0].permute(1, 2, 0).cpu().numpy()
ax[0].imshow(img_m); ax[0].set_title("girdi (fruits.jpg)")
for i, ad in enumerate(("layer2", "layer3", "layer4")):
    ax[i + 1].imshow(img_m); ax[i + 1].imshow(olcekle(katman_haritalari[ad]), cmap="jet", alpha=0.5)
    ax[i + 1].set_title(f"limon, {ad}")
ax[4].imshow(img_m); ax[4].imshow(olcekle(haritalar["portakal"]), cmap="jet", alpha=0.5)
ax[4].set_title("portakal, layer4")
for a in ax:
    a.axis("off")
plt.tight_layout(); plt.savefig(CIKTI / "0010_gradcam_katmanlar.png", dpi=110); plt.close()


# ================================================================ 3. saliency, SmoothGrad, IG
print("\n=== 3. Girdi gradyanı, SmoothGrad, bütünleşik gradyanlar (messi5.jpg, sınıf 805) ===")
TOP = 805
x_f = goruntuler["messi5.jpg"]
torch.manual_seed(0)


def saliency(x, c):
    """Simonyan §3.1: S_ij = max_kanal |dy^c/dx|."""
    return girdi_gradyani(r50, x, c)[0].abs().amax(0)


def smoothgrad(x, c, n=50, oran=0.15, tohum=0):
    """n gürültülü kopyada gradyanın ortalaması; sigma = oran * (max - min)."""
    g = torch.Generator(device=x.device).manual_seed(tohum)
    sigma = oran * (x.max() - x.min())
    toplam = torch.zeros_like(x)
    for i in range(0, n, 25):
        b = min(25, n - i)
        xn = x + sigma * torch.randn((b,) + x.shape[1:], generator=g, device=x.device)
        toplam += girdi_gradyani(r50, xn, c).sum(0, keepdim=True)
    return (toplam / n)[0].abs().amax(0)


def ig(x, taban, c, m, parti=16):
    """Bütünleşik gradyanlar, orta nokta kuralı. Dönüş: atıf (3, H, W), tamlık hatası."""
    a = (torch.arange(1, m + 1, device=x.device, dtype=torch.float32) - 0.5) / m
    gtop = torch.zeros_like(x)
    for i in range(0, m, parti):
        ab = a[i:i + parti].view(-1, 1, 1, 1)
        gtop += girdi_gradyani(r50, taban + ab * (x - taban), c).sum(0, keepdim=True)
    atif = ((x - taban) * gtop / m)[0]
    with torch.no_grad():
        fark = (r50(x)[0, c] - r50(taban)[0, c]).item()
    return atif, atif.sum().item(), fark


sal = saliency(x_f, TOP)
sg = smoothgrad(x_f, TOP)
# Gürültü ölçüsü: girdiye çok küçük gürültü (sigma = 0,01) eklenince harita ne kadar değişiyor?
g0 = torch.Generator(device=CIHAZ).manual_seed(1)
x_k = x_f + 0.01 * torch.randn(x_f.shape, generator=g0, device=CIHAZ)
rho_sal = spearman(sal.cpu().numpy(), saliency(x_k, TOP).cpu().numpy())
rho_sg = spearman(sg.cpu().numpy(), smoothgrad(x_k, TOP, tohum=1).cpu().numpy())
print(f"küçük gürültüye kararlılık (Spearman): girdi gradyanı {rho_sal:.3f}, SmoothGrad (n=50) {rho_sg:.3f}")

taban_siyah = torch.zeros_like(x_f)
taban_bulanik = torchvision.transforms.functional.gaussian_blur(x_f, kernel_size=51, sigma=20.0)
print("taban çizgisi skorları y^c(x') : siyah", round(r50(taban_siyah)[0, TOP].item(), 3),
      " bulanık", round(r50(taban_bulanik)[0, TOP].item(), 3), " görüntü", round(r50(x_f)[0, TOP].item(), 3))
tamlik = {"siyah": [], "bulanik": []}
ETIKET = {"siyah": "siyah", "bulanik": "bulanık"}        # anahtar ASCII, ekrandaki ad Türkçe
ADIMLAR = [8, 16, 32, 64, 128, 256]
ig_harita = {}
for ad, taban in (("siyah", taban_siyah), ("bulanik", taban_bulanik)):
    for m in ADIMLAR:
        atif, toplam, fark_ = ig(x_f, taban, TOP, m)
        hata = abs(toplam - fark_) / abs(fark_)
        tamlik[ad].append(hata)
        print(f"IG taban={ETIKET[ad]:7s} m={m:3d}: toplam atıf {toplam:8.4f}, f(x)-f(x') {fark_:8.4f}, göreli hata {hata:.4f}")
    ig_harita[ad] = atif.sum(0).abs().cpu().numpy()
for ad in tamlik:
    print(f"tamlık, taban={ETIKET[ad]}, m=256: göreli hata {tamlik[ad][-1]:.4f} (eşik 0.05) -> "
          f"{'geçti' if tamlik[ad][-1] < 0.05 else 'KALDI'}")
print(f"IG siyah ve bulanık tabanın haritaları arası Spearman: {spearman(ig_harita['siyah'], ig_harita['bulanik']):.3f}")

xg = x_f.clone().requires_grad_(True)
gc_f, *_ = gradcam_sifirdan(r50, r50.m.layer4, xg, TOP)
gc_f = buyut(gc_f).cpu().numpy()
fig, ax = plt.subplots(1, 6, figsize=(18, 3.4))
img_f = x_f[0].permute(1, 2, 0).cpu().numpy()
ax[0].imshow(img_f); ax[0].set_title("girdi (messi5.jpg)")
for a, (bas, h) in zip(ax[1:], (("girdi gradyanı", sal.cpu().numpy()), ("SmoothGrad n=50", sg.cpu().numpy()),
                                ("IG, siyah taban", ig_harita["siyah"]), ("IG, bulanık taban", ig_harita["bulanik"]))):
    a.imshow(np.clip(h / np.percentile(h, 99), 0, 1), cmap="gray"); a.set_title(bas)
ax[5].imshow(img_f); ax[5].imshow(olcekle(gc_f), cmap="jet", alpha=0.5); ax[5].set_title("Grad-CAM (layer4)")
for a in ax:
    a.axis("off")
plt.tight_layout(); plt.savefig(CIKTI / "0010_saliency_ig.png", dpi=110); plt.close()

plt.figure(figsize=(5.5, 3.8))
for ad, renk in (("siyah", "C0"), ("bulanik", "C1")):
    plt.loglog(ADIMLAR, tamlik[ad], "o-", color=renk, label=f"taban: {ETIKET[ad]}")
plt.axhline(0.05, color="gray", ls="--", label="eşik 0,05")
plt.xlabel("adım sayısı m"); plt.ylabel("|Σ atıf − (f(x) − f(x'))| / |f(x) − f(x')|")
plt.title("Bütünleşik gradyanlar: tamlık hatası"); plt.legend(); plt.grid(alpha=0.3, which="both")
plt.tight_layout(); plt.savefig(CIKTI / "0010_ig_tamlik.png", dpi=110); plt.close()


# ================================================================ 4. ViT dikkat yayılımı
print("\n=== 4. ViT-S/16: dikkat haritası ve dikkat yayılımı ===")
vit_ic = timm.create_model("vit_small_patch16_224", pretrained=True)
vit = Normalize(vit_ic, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)).eval().to(CIHAZ)
x_v = goruntuler["fruits.jpg"]
with torch.no_grad():
    y_birlesik = vit(x_v)
for blk in vit_ic.blocks:
    blk.attn.fused_attn = False                           # softmax(QK^T/sqrt(d)) açıkça hesaplansın
dikkatler = []
kancalar = [blk.attn.attn_drop.register_forward_hook(lambda m, i, o: dikkatler.append(o.detach()))
            for blk in vit_ic.blocks]
with torch.no_grad():
    y_acik = vit(x_v)
for k in kancalar:
    k.remove()
print(f"birleşik ve açık dikkat logit farkı: {(y_birlesik - y_acik).abs().max().item():.2e} (eşik 1e-3)")
p = y_acik.softmax(1)[0]
print("ViT top-3:", ", ".join(f"{SINIF[i]} {v:.3f}" for v, i in zip(p.topk(3).values.tolist(), p.topk(3).indices.tolist())))
print(f"katman sayısı {len(dikkatler)}, dikkat şekli {tuple(dikkatler[0].shape)} (batch, baş, belirteç, belirteç)")


def yayilim(dikkatler, kalan=0.5):
    """Abnar ve Zuidema dikkat yayılımı: baş ortalaması, artık için kalan*I, satır normalize, çarpım."""
    n = dikkatler[0].shape[-1]
    I = torch.eye(n, device=dikkatler[0].device)
    R_ = I.clone()
    for A_l in dikkatler:
        At = (1 - kalan) * A_l[0].mean(0) + kalan * I
        At = At / At.sum(-1, keepdim=True)
        R_ = At @ R_                                      # R_l = Ã_l R_{l-1}
    return R_


R_v = yayilim(dikkatler)
print(f"yayılım satır toplamı en büyük sapma: {(R_v.sum(-1) - 1).abs().max().item():.2e}")
print(f"CLS satırında CLS'nin kendi payı {R_v[0, 0].item():.3f}, yamaların toplam payı {R_v[0, 1:].sum().item():.3f}")
yay = R_v[0, 1:].reshape(14, 14)
son = dikkatler[-1][0].mean(0)[0, 1:].reshape(14, 14)
ilk = dikkatler[0][0].mean(0)[0, 1:].reshape(14, 14)


def entropi(h):
    q = h.flatten() / h.sum()
    return float(-(q * q.clamp_min(1e-12).log()).sum())


print(f"yama dağılımının entropisi (en büyük ln 196 = {np.log(196):.3f}): ilk katman {entropi(ilk):.3f}, "
      f"son katman {entropi(son):.3f}, yayılım {entropi(yay):.3f}")


def vit_donustur(t):
    """pytorch-grad-cam için: (B, 197, C) belirteçleri (B, C, 14, 14) haritaya çevir, CLS'yi at."""
    return t[:, 1:, :].reshape(t.shape[0], 14, 14, t.shape[2]).permute(0, 3, 1, 2)


vit_gc = {}
with GradCAM(model=vit, target_layers=[vit_ic.blocks[-1].norm1], reshape_transform=vit_donustur) as gcam:
    for ad, c in (("limon", LIMON), ("portakal", PORTAKAL)):
        vit_gc[ad] = gcam(input_tensor=x_v.clone().requires_grad_(True), targets=[ClassifierOutputTarget(c)])[0]
yay224 = buyut(yay).cpu().numpy()
for ad, H in (("yayılım (sınıftan bağımsız)", yay224), ("ViT Grad-CAM limon", vit_gc["limon"]),
              ("ViT Grad-CAM portakal", vit_gc["portakal"])):
    print(f"{ad:28s}: sağ alt çeyrek payı {H[112:, 112:].sum() / H.sum():.3f}")
print(f"limon ve portakal ViT Grad-CAM Spearman: {spearman(vit_gc['limon'], vit_gc['portakal']):.3f}; "
      f"yayılım iki sınıf için aynı harita (Spearman 1)")

fig, ax = plt.subplots(1, 5, figsize=(15, 3.4))
img_v = x_v[0].permute(1, 2, 0).cpu().numpy()
ax[0].imshow(img_v); ax[0].set_title("girdi")
ax[1].imshow(son.cpu().numpy(), cmap="viridis"); ax[1].set_title("son katman CLS dikkati")
ax[2].imshow(yay.cpu().numpy(), cmap="viridis"); ax[2].set_title("dikkat yayılımı")
for a, ad in zip(ax[3:], ("limon", "portakal")):
    a.imshow(img_v); a.imshow(vit_gc[ad], cmap="jet", alpha=0.5); a.set_title(f"ViT Grad-CAM, {ad}")
for a in ax:
    a.axis("off")
plt.tight_layout(); plt.savefig(CIKTI / "0010_vit_yayilim.png", dpi=110); plt.close()
del vit, vit_ic, dikkatler
torch.cuda.empty_cache()


# ================================================================ 5. silme ve ekleme
print("\n=== 5. Silme ve ekleme eğrileri (ResNet-50, 3 görüntü, 50 adım, 8x8 bloklar) ===")
N_ADIM = 50


@torch.no_grad()
def egri(x, harita, c, baslangic, hedef, blok=8):
    """Haritada en yüksek bloktan başlayarak baslangic'tan hedef'e blok blok taşı.

    Harita blok x blok ortalamayla küçültülür; sıra bloklar üzerindedir (blok=1: piksel).
    Silme: baslangic = x, hedef = siyah. Ekleme: baslangic = bulanık, hedef = x.
    Dönüş: N_ADIM + 1 noktada hedef sınıf olasılığı."""
    b = 224 // blok
    kaba = harita.reshape(b, blok, b, blok).mean(axis=(1, 3))
    sira = torch.from_numpy(np.argsort(-kaba.ravel(), kind="stable").copy()).to(x.device)
    n = sira.numel()
    olas = []
    for parca in np.array_split(np.arange(N_ADIM + 1), 3):
        maskeler = torch.zeros(len(parca), n, device=x.device)
        for j, t in enumerate(parca):
            maskeler[j, sira[: int(round(t / N_ADIM * n))]] = 1
        M = F.interpolate(maskeler.view(-1, 1, b, b), scale_factor=blok, mode="nearest")
        xb = baslangic * (1 - M) + hedef * M
        olas.append(r50(xb).softmax(1)[:, c])
    return torch.cat(olas).cpu().numpy()


def yontem_haritalari(x, c):
    xg = x.clone().requires_grad_(True)
    h, *_ = gradcam_sifirdan(r50, r50.m.layer4, xg, c)
    atif, _, _ = ig(x, torch.zeros_like(x), c, 64)
    return {"Grad-CAM": buyut(h).cpu().numpy(),
            "girdi gradyanı": saliency(x, c).cpu().numpy(),
            "IG (siyah, m=64)": atif.sum(0).abs().cpu().numpy()}


kesir = np.linspace(0, 1, N_ADIM + 1)
auc = {}
egriler_ornek = {}
for ad in ("fruits.jpg", "messi5.jpg", "baboon.jpg"):
    xg = goruntuler[ad]
    with torch.no_grad():
        c = int(r50(xg).argmax())
    bul = torchvision.transforms.functional.gaussian_blur(xg, kernel_size=51, sigma=20.0)
    H = yontem_haritalari(xg, c)
    rng = np.random.default_rng(0)
    for t in range(3):
        H[f"rastgele{t}"] = rng.random((224, 224))
    for yon, h in H.items():
        sil = egri(xg, h, c, xg, torch.zeros_like(xg))      # siyaha silme
        silb = egri(xg, h, c, xg, bul)                       # bulanığa silme
        ekl = egri(xg, h, c, bul, xg)                        # bulanıktan ekleme
        anahtar = "rastgele" if yon.startswith("rastgele") else yon
        auc.setdefault(anahtar, {"sil": [], "silb": [], "ekl": []})
        auc[anahtar]["sil"].append(np.trapezoid(sil, kesir))
        auc[anahtar]["silb"].append(np.trapezoid(silb, kesir))
        auc[anahtar]["ekl"].append(np.trapezoid(ekl, kesir))
        if yon in ("Grad-CAM", "rastgele0"):                 # piksel düzeyinde: karşılaştırma için
            k = f"{anahtar} (piksel)"
            auc.setdefault(k, {"sil": [], "silb": [], "ekl": []})
            auc[k]["sil"].append(np.trapezoid(egri(xg, h, c, xg, torch.zeros_like(xg), blok=1), kesir))
            auc[k]["silb"].append(np.trapezoid(egri(xg, h, c, xg, bul, blok=1), kesir))
            auc[k]["ekl"].append(np.trapezoid(egri(xg, h, c, bul, xg, blok=1), kesir))
        if ad == "messi5.jpg" and yon in ("Grad-CAM", "girdi gradyanı", "IG (siyah, m=64)", "rastgele0"):
            egriler_ornek[anahtar] = (sil, silb, ekl)
    print(f"{ad}: sınıf {SINIF[c]} ({c})")
print("AUC, 3 görüntünün ortalaması. Silmede düşük, eklemede yüksek iyi.")
print(f"{'yöntem':20s} {'siyaha silme':>13s} {'bulanığa silme':>15s} {'ekleme':>8s}")
for yon, d in auc.items():
    print(f"{yon:20s} {np.mean(d['sil']):13.3f} {np.mean(d['silb']):15.3f} {np.mean(d['ekl']):8.3f}")
print("görüntü başına siyaha silme AUC (fruits, messi5, baboon):")
for yon in ("Grad-CAM", "rastgele"):
    print(f"  {yon:10s}", np.round(auc[yon]["sil"], 3))
for olcu, ad, kucuk in (("sil", "siyaha silme", True), ("silb", "bulanığa silme", True), ("ekl", "ekleme", False)):
    g_, r_ = np.mean(auc["Grad-CAM"][olcu]), np.mean(auc["rastgele"][olcu])
    gecti = g_ < r_ if kucuk else g_ > r_
    print(f"Grad-CAM {ad} AUC {'<' if kucuk else '>'} rastgele: {g_:.3f} vs {r_:.3f} -> {'geçti' if gecti else 'KALDI'}")

fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
for yon, (sil, silb, ekl) in egriler_ornek.items():
    ax[0].plot(kesir, sil, label=yon); ax[1].plot(kesir, silb, label=yon); ax[2].plot(kesir, ekl, label=yon)
ax[0].set_title("silme: siyaha (8x8 blok)"); ax[1].set_title("silme: bulanığa (8x8 blok)")
ax[2].set_title("ekleme: bulanıktan (8x8 blok)")
for a in ax:
    a.set_xlabel("taşınan blok oranı"); a.set_ylabel("p(futbol topu)"); a.grid(alpha=0.3)
ax[0].legend()
plt.tight_layout(); plt.savefig(CIKTI / "0010_silme_ekleme.png", dpi=110); plt.close()


# ================================================================ 6. akıl sağlığı denetimi
print("\n=== 6. Akıl sağlığı denetimi: ağırlıkları üstten alta rastgeleleştirme (fruits.jpg, limon) ===")
x_s = goruntuler["fruits.jpg"]


def sobel(x):
    """Modelden bağımsız kenar haritası: kontrol yöntemi."""
    g = x[0].mean(0).cpu().numpy()
    return np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))


def hepsi(c):
    xg = x_s.clone().requires_grad_(True)
    h, *_ = gradcam_sifirdan(r50, r50.m.layer4, xg, c)
    gr = girdi_gradyani(r50, x_s, c)[0]
    return {"Grad-CAM": buyut(h).cpu().numpy(),
            "girdi gradyanı": gr.abs().amax(0).cpu().numpy(),
            "gradyan x girdi": (gr * x_s[0]).sum(0).abs().cpu().numpy(),
            "Sobel (kontrol)": sobel(x_s)}


ozgun = hepsi(LIMON)
asamalar = [("fc", [r50.m.fc]), ("layer4", [r50.m.layer4]), ("layer3", [r50.m.layer3]),
            ("layer2", [r50.m.layer2]), ("layer1", [r50.m.layer1]), ("kök", [r50.m.conv1])]
torch.manual_seed(123)
sonuc = {k: [] for k in ozgun}
rastgele_haritalar = []
for ad, moduller in asamalar:
    for mod in moduller:
        for alt in mod.modules():
            if isinstance(alt, (nn.Conv2d, nn.Linear)):
                alt.reset_parameters()                    # Kaiming tekdüze yeniden ilklendirme
    H = hepsi(LIMON)
    rastgele_haritalar.append((ad, H["Grad-CAM"], H["girdi gradyanı"]))
    for k in H:
        sonuc[k].append(spearman(ozgun[k], H[k]))
print("Spearman(özgün harita, rastgeleleştirilmiş harita); sütun: o katmana kadar (üstten) rastgele")
print(f"{'yöntem':18s}" + "".join(f"{ad:>9s}" for ad, _ in asamalar))
for k, v in sonuc.items():
    print(f"{k:18s}" + "".join(f"{r:9.3f}" for r in v))
son_gc = sonuc["Grad-CAM"][-1]
print(f"Grad-CAM, bütün ağ rastgele: |rho| = {abs(son_gc):.3f} (eşik 0.5) -> "
      f"{'geçti' if abs(son_gc) < 0.5 else 'KALDI'}; Sobel rho = {sonuc['Sobel (kontrol)'][-1]:.3f} -> "
      f"modele bakmayan yöntem testi geçemez")

fig, ax = plt.subplots(2, 7, figsize=(17, 5.2))
ax[0, 0].imshow(olcekle(ozgun["Grad-CAM"]), cmap="jet"); ax[0, 0].set_title("özgün")
ax[1, 0].imshow(np.clip(ozgun["girdi gradyanı"] / np.percentile(ozgun["girdi gradyanı"], 99), 0, 1), cmap="gray")
for j, (ad, hg, hs) in enumerate(rastgele_haritalar):
    ax[0, j + 1].imshow(olcekle(hg), cmap="jet"); ax[0, j + 1].set_title(f"…{ad} rastgele")
    ax[1, j + 1].imshow(np.clip(hs / np.percentile(hs, 99), 0, 1), cmap="gray")
ax[0, 0].set_ylabel("Grad-CAM"); ax[1, 0].set_ylabel("girdi gradyanı")
for a in ax.ravel():
    a.set_xticks([]); a.set_yticks([])
plt.tight_layout(); plt.savefig(CIKTI / "0010_akil_sagligi.png", dpi=110); plt.close()
del r50
torch.cuda.empty_cache()


# ================================================================ 7. zaman damgası kestirmesi
print("\n=== 7. Güvenlik kamerası örneği: zaman damgasına bakan model (CIFAR-10 otomobil/kamyon) ===")
# GPU'da eğitim varsayılan olarak belirlenimci değildir (cuDNN algoritma seçimi ve atomik toplamalar).
# Bu iki ayar, aynı tohumla koşudan koşuya aynı sayıları verir.
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
ds_e = torchvision.datasets.CIFAR10(root=str(KOK / "asama-5/veri"), train=True, download=False)
ds_t = torchvision.datasets.CIFAR10(root=str(KOK / "asama-5/veri"), train=False, download=False)


def alt_kume(ds):
    y_ = np.array(ds.targets)
    sec = np.isin(y_, [1, 9])
    return ds.data[sec].copy(), (y_[sec] == 9).astype(np.int64)   # 0 otomobil, 1 kamyon


def damga(goruntu):
    """Sol üst köşeye beyaz '12:04' zaman damgası yaz (32x32 görüntüde birkaç piksel)."""
    g = goruntu.copy()
    cv2.putText(g, "12:04", (0, 7), cv2.FONT_HERSHEY_PLAIN, 0.55, (255, 255, 255), 1, cv2.LINE_8)
    return g


Xe, ye = alt_kume(ds_e)
Xt, yt = alt_kume(ds_t)
fark_maske = (damga(np.zeros((32, 32, 3), np.uint8)).max(2) > 0)
rr, cc = np.where(fark_maske)
KUTU = (slice(0, rr.max() + 2), slice(0, cc.max() + 2))
kutu_alan = (rr.max() + 2) * (cc.max() + 2) / 1024
print(f"damga pikselleri: satır {rr.min()}-{rr.max()}, sütun {cc.min()}-{cc.max()}; "
      f"değerlendirme kutusu alanın {kutu_alan:.3f}'ü")

rng = np.random.default_rng(0)
Xe_sizinti = Xe.copy()
damgali = (ye == 1) & (rng.random(len(ye)) < 0.9)          # kamyonların %90'ı damgalı kameradan
Xe_sizinti[damgali] = np.stack([damga(g) for g in Xe[damgali]])
print(f"eğitim: {len(ye)} görüntü, damgalı kamyon {damgali.sum()}, damgalı otomobil 0")


def tensor(X):
    return torch.from_numpy(X).permute(0, 3, 1, 2).float().div(255)


class KucukCNN(nn.Module):
    """Evrişimler + küresel ortalama havuzlama + doğrusal katman: CAM'in istediği yapı."""

    def __init__(self):
        super().__init__()
        def blok(a, b):
            return nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU())
        self.oz = nn.Sequential(blok(3, 32), blok(32, 32), nn.MaxPool2d(2),
                                blok(32, 64), blok(64, 64), nn.MaxPool2d(2), blok(64, 128))
        self.fc = nn.Linear(128, 2)

    def forward(self, x):
        return self.fc(self.oz((x - 0.5) / 0.25).mean(dim=(2, 3)))


def egit(X, y_, tohum=0, epoch=8):
    torch.manual_seed(tohum)
    model = KucukCNN().to(CIHAZ)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    Xg, yg = tensor(X).to(CIHAZ), torch.from_numpy(y_).to(CIHAZ)
    g = torch.Generator(device="cpu").manual_seed(tohum)
    for _ in range(epoch):
        model.train()
        for idx in torch.randperm(len(yg), generator=g).split(128):
            idx = idx.to(CIHAZ)
            kayip = F.cross_entropy(model(Xg[idx]), yg[idx])
            opt.zero_grad(); kayip.backward(); opt.step()
    return model.eval()


@torch.no_grad()
def dogruluk(model, X, y_):
    tahmin = torch.cat([model(b.to(CIHAZ)).argmax(1).cpu() for b in tensor(X).split(500)])
    return (tahmin.numpy() == y_).mean()


temiz_model = egit(Xe, ye)
sizinti_model = egit(Xe_sizinti, ye)
Xt_damga_kamyon = Xt.copy()
Xt_damga_kamyon[yt == 1] = np.stack([damga(g) for g in Xt[yt == 1]])
Xt_ters = Xt.copy()
Xt_ters[yt == 0] = np.stack([damga(g) for g in Xt[yt == 0]])
print(f"{'test kümesi':40s} {'temiz model':>12s} {'sızıntılı model':>16s}")
for ad, X in (("damga yok", Xt), ("eğitimdeki gibi: bütün kamyonlar damgalı", Xt_damga_kamyon),
              ("ters: bütün otomobiller damgalı", Xt_ters)):
    print(f"{ad:40s} {dogruluk(temiz_model, X, yt):12.3f} {dogruluk(sizinti_model, X, yt):16.3f}")


def gradcam_kucuk(model, X, c=1):
    """Kamyon sınıfı için Grad-CAM, son evrişim (8x8) -> 32x32. Batch hâlinde."""
    kayit = {}

    def kanca(modul, girdi, cikti):
        kayit["A"] = cikti
        cikti.retain_grad()                               # yaprak olmayan tensörün .grad'ı tutulsun

    h = model.oz.register_forward_hook(kanca)
    x = tensor(X).to(CIHAZ)
    y_ = model(x)[:, c].sum()
    y_.backward()
    h.remove()
    A_, dA_ = kayit["A"].detach(), kayit["A"].grad
    alfa_ = dA_.mean(dim=(2, 3), keepdim=True)           # (1/Z) sum_ij, her örnek ayrı
    harita = F.relu((alfa_ * A_).sum(1, keepdim=True))
    return F.interpolate(harita, size=(32, 32), mode="bilinear", align_corners=False)[:, 0].cpu().numpy()


ornek = Xt_damga_kamyon[yt == 1][:200]
paylar = {}
for ad, model in (("temiz model", temiz_model), ("sızıntılı model", sizinti_model)):
    H = gradcam_kucuk(model, ornek)
    pay = H[:, KUTU[0], KUTU[1]].sum((1, 2)) / np.maximum(H.sum((1, 2)), 1e-12)
    print(f"{ad:16s}: Grad-CAM kütlesinin damga kutusundaki payı ortalama {pay.mean():.3f} "
          f"(kutunun alan payı {kutu_alan:.3f}); kutuda yoğunlaşma {pay.mean() / kutu_alan:.1f} kat")
    paylar[ad] = pay.mean()
oran = paylar["sızıntılı model"] / paylar["temiz model"]
print(f"sızıntı tespiti: sızıntılı modelin kutu payı temiz modelinkinin {oran:.1f} katı (eşik 2) -> "
      f"{'evet, model damgaya bakıyor' if oran > 2 else 'hayır'}")

fig, ax = plt.subplots(3, 6, figsize=(12, 6.4))
H_t = gradcam_kucuk(temiz_model, ornek[:6])
H_s = gradcam_kucuk(sizinti_model, ornek[:6])
for j in range(6):
    ax[0, j].imshow(ornek[j], interpolation="nearest")
    ax[1, j].imshow(ornek[j], interpolation="nearest"); ax[1, j].imshow(olcekle(H_t[j]), cmap="jet", alpha=0.5)
    ax[2, j].imshow(ornek[j], interpolation="nearest"); ax[2, j].imshow(olcekle(H_s[j]), cmap="jet", alpha=0.5)
ax[0, 0].set_ylabel("damgalı kamyon"); ax[1, 0].set_ylabel("temiz model"); ax[2, 0].set_ylabel("sızıntılı model")
for a in ax.ravel():
    a.set_xticks([]); a.set_yticks([])
plt.tight_layout(); plt.savefig(CIKTI / "0010_zaman_damgasi.png", dpi=110); plt.close()

if CIHAZ == "cuda":
    print(f"\ntepe GPU belleği {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
print(f"toplam süre {time.time() - t_bas:.0f} s")
