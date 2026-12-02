"""Ders 0038 — Tek gözle derinlik: Depth Anything.

Bölümler (çıktıdaki == başlıkları):
  1. Ölçek ve kayma: belirsizlik, kapalı çözüm, doğrulama (NumPy, torch autograd, lstsq)
  2. Ters derinlik (disparity) uzayında hizalama ve depth uzayında hizalama (sentetik)
  3. Metrikler: AbsRel, delta < 1.25 (elle örnek)
  4. Gradyan eşleme kaybı ve sahte etiketlerde en büyük kayıp bölgelerini atma
  5. DPT başlığı: Depth Anything V2 Small (HF) ve Depth Anything 3 Small şekilleri
  6. Satranç tahtası: kendi görüntülerimizde bilinen uzaklıkla AbsRel (DA V2)
  7. Metrik model (DA3METRIC-LARGE), sabit kamerada mesafe ve bölge kuralı
  8. TUM fr1/xyz: DA V2 ve DA3 (tek görünüm ve çok görünüm): AbsRel, poz, ölçek tutarlılığı
  9. Işın gösterimi: P = t + D d, DLT ile K ve R geri kazanma
 10. Şekiller

Çalıştırma (GPU kilidi ve bellek kapısıyla):
  asama-5/.venv-gpu/Scripts/python.exe araclar/gpu_calistir.py asama-5/.venv-gpu/Scripts/python.exe \
      asama-5/kod/0038_derinlik.py > asama-5/kod/cikti/0038_cikti.txt

Depth Anything 3 paketi: PyPI `depth-anything-3` 0.1.1, `--no-deps --target kod/_0038_da3pkg` ile kuruldu
(bağımlılıkları arasındaki numpy<2, open3d, xformers gibi paketler ortak ortamı bozacağı için kurulmadı).
Model kodu yalnız torch, einops, omegaconf, addict ve huggingface_hub ister; dışa aktarma modülleri
(moviepy, plyfile, ...) bu derste kullanılmaz ve içe aktarma sırasında boş yer tutucu ile karşılanır.
"""
import glob
import os
import importlib.abc
import importlib.machinery
import sys
import time
from pathlib import Path
from unittest.mock import MagicMock

import cv2
import matplotlib
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter
from scipy.spatial.transform import Rotation

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

KOK = Path(__file__).resolve().parents[1]                 # asama-5
CIKTI = KOK / "kod" / "cikti"
OPENCV = KOK.parent / "asama-4" / "veri" / "opencv"
TUM = KOK.parent / "asama-4" / "veri" / "tum" / "rgbd_dataset_freiburg1_xyz"
DEV = os.environ.get("DERINLIK_CIHAZ", "cuda" if torch.cuda.is_available() else "cpu")
SKY_YOK = ("moviepy", "evo", "plyfile", "trimesh", "pycolmap", "open3d", "pillow_heif", "imageio",
           "gsplat", "e3nn", "xformers", "fastapi", "uvicorn", "typer", "gradio")


class _Bos(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """DA3 dışa aktarma modüllerinin kurulmayan bağımlılıkları için boş modül."""
    def find_spec(self, ad, yol, hedef=None):
        if ad.split(".")[0] in SKY_YOK:
            return importlib.machinery.ModuleSpec(ad, self, is_package=True)

    def create_module(self, spec):
        m = MagicMock()
        m.__name__, m.__path__, m.__spec__ = spec.name, [], spec
        return m

    def exec_module(self, m):
        pass


def bellek_gb():
    return torch.cuda.max_memory_allocated() / 1e9 if DEV == "cuda" else 0.0


def da3_yukle(ad):
    os.environ["DA3_LOG_LEVEL"] = "ERROR"                          # paketin bilgi satırları çıktıyı doldurmasın
    sys.meta_path.append(_Bos())
    sys.path.insert(0, str(KOK / "kod" / "_0038_da3pkg"))
    from depth_anything_3.api import DepthAnything3
    return DepthAnything3.from_pretrained(ad).to(DEV)


# --------------------------------------------------------------------------- 1. hizalama
def hizala(dh, d, w=None):
    """min_{s,t} sum_i w_i (s dh_i + t - d_i)^2 kapalı çözümü (normal denklemler).

    s = kov(dh, d) / var(dh),  t = ort(d) - s ort(dh). w: geçerlilik maskesi ya da ağırlık."""
    dh = np.asarray(dh, float).ravel()
    d = np.asarray(d, float).ravel()
    w = np.ones_like(dh) if w is None else np.asarray(w, float).ravel()
    sw = w.sum()
    mx, my = (w * dh).sum() / sw, (w * d).sum() / sw
    vxx = (w * (dh - mx) ** 2).sum()
    vxy = (w * (dh - mx) * (d - my)).sum()
    s = vxy / vxx if vxx > 0 else np.nan
    return s, my - s * mx


def hizala_det(dh, d):
    """Aynı çözüm, normal denklemlerin determinantlı biçimi (elle örnek için)."""
    n = len(dh)
    sx, sy, sxx, sxy = dh.sum(), d.sum(), (dh * dh).sum(), (dh * d).sum()
    det = n * sxx - sx ** 2
    return (n * sxy - sx * sy) / det, (sxx * sy - sx * sxy) / det, (n, sx, sy, sxx, sxy, det)


def ssi_kayip(dh, d, w=None):
    """Ölçek ve kaymaya değişmez kayıp: hizalamadan sonra 1/(2M) sum r^2."""
    s, t = hizala(dh, d, w)
    r = s * np.ravel(dh) + t - np.ravel(d)
    w = np.ones_like(r) if w is None else np.ravel(w)
    return (w * r * r).sum() / (2 * w.sum())


def hizala_medmad(dh, d):
    """Dayanıklı hizalama: ortanca ve ortalama mutlak sapma ile normalleştir (MiDaS tarzı)."""
    dh, d = np.ravel(dh), np.ravel(d)
    md, mh = np.median(d), np.median(dh)
    s = np.abs(d - md).mean() / np.abs(dh - mh).mean()
    return s, md - s * mh


def ssi_kayip_torch(dh, d, kapali_grad=True):
    """torch sürümü: (s, t) hesabı grafın içinde (kapali_grad=True) ya da kopuk (False)."""
    mx, my = dh.mean(), d.mean()
    s = ((dh - mx) * (d - my)).sum() / ((dh - mx) ** 2).sum()
    t = my - s * mx
    if not kapali_grad:
        s, t = s.detach(), t.detach()
    return ((s * dh + t - d) ** 2).mean() / 2


def bolum1():
    print("=== 1. Ölçek ve kayma: kapalı çözüm ve doğrulama ===")
    # (a) ölçek belirsizliği: X -> lambda X aynı pikselleri verir
    rng = np.random.default_rng(0)
    K = np.array([[535.9, 0, 342.3], [0, 535.9, 235.6], [0, 0, 1.0]])
    X = rng.uniform([-1, -1, 1], [1, 1, 5], (1000, 3))
    px = lambda X_: (K @ X_.T).T[:, :2] / (K @ X_.T).T[:, 2:3]
    fark = max(np.abs(px(X) - px(lam * X)).max() for lam in (0.1, 2.0, 37.0))
    print(f"ölçek belirsizliği: X ve lambda*X (lambda = 0.1, 2, 37) piksel farkı en çok {fark:.2e}")
    # (b) elle örnek
    dh = np.array([2.0, 4.0, 5.0, 9.0])
    d = np.array([0.30, 0.55, 0.62, 1.10])
    s, t, (n, sx, sy, sxx, sxy, det) = hizala_det(dh, d)
    r = s * dh + t - d
    print(f"elle örnek: dh = {dh.tolist()}, d = {d.tolist()}")
    print(f"  n = {n}, sum dh = {sx:.1f}, sum d = {sy:.2f}, sum dh^2 = {sxx:.1f}, sum dh*d = {sxy:.2f}, det = {det:.1f}")
    print(f"  s = {s:.6f}, t = {t:.6f}")
    print(f"  d_hiza = {np.round(s * dh + t, 4).tolist()}, artık = {np.round(r, 4).tolist()}")
    print(f"  L_ssi = {ssi_kayip(dh, d):.6f}  (elle: 1/(2*4) * sum r^2 = {(r ** 2).sum() / 8:.6f})")
    s2, t2 = hizala(dh, d)
    print(f"  merkezli biçim: s = {s2:.6f}, t = {t2:.6f}")
    # (c) doğrulama: lstsq, gradyan sıfır, Hessian, değişmezlik
    N = 5000
    dh = rng.uniform(0.0, 3.0, N)
    d = 2.5 * dh + 0.3 + rng.normal(0, 0.05, N)
    s, t = hizala(dh, d)
    sol = np.linalg.lstsq(np.c_[dh, np.ones(N)], d, rcond=None)[0]
    print(f"lstsq ile fark: |ds| = {abs(s - sol[0]):.2e}, |dt| = {abs(t - sol[1]):.2e}   (s = {s:.5f}, t = {t:.5f})")
    r = s * dh + t - d
    print(f"normal denklem artığı: sum r*dh = {(r * dh).sum():.2e}, sum r = {r.sum():.2e}")
    H = np.array([[(dh ** 2).sum(), dh.sum()], [dh.sum(), N]])
    print(f"Hessian özdeğerleri = {np.linalg.eigvalsh(H).round(2).tolist()}; det = {np.linalg.det(H):.4e}; N^2 var = {N ** 2 * dh.var():.4e}")
    L0 = ssi_kayip(dh, d)
    L1 = ssi_kayip(7.0 * dh - 3.0, d)
    L2 = ssi_kayip(dh, 4.0 * d + 11.0) / 16.0
    print(f"değişmezlik: L(dh) = {L0:.10f}; L(7 dh - 3) = {L1:.10f}; L(dh, 4d + 11)/16 = {L2:.10f}")
    en_kucuk = all((((s + a) * dh + (t + b) - d) ** 2).sum() / (2 * N) >= L0
                   for a in (-0.01, 0.01) for b in (-0.01, 0.01))
    print(f"(s, t) çevresinde dört sapma kaybı artırıyor mu: {en_kucuk}")
    # (d) dejenere durum
    with np.errstate(all="ignore"):
        print(f"dejenere: dh sabit -> s = {hizala(np.full(5, 0.7), d[:5])[0]}  (var(dh) = 0: det = 0, çözüm tek değil)")
    # (e) torch: s, t grafın içinde ya da kopuk gradyan; sonlu fark
    a = torch.tensor(dh[:200], dtype=torch.float64, requires_grad=True)
    b = torch.tensor(d[:200], dtype=torch.float64)
    ssi_kayip_torch(a, b, True).backward()
    g1 = a.grad.clone()
    a.grad = None
    ssi_kayip_torch(a, b, False).backward()
    g2 = a.grad.clone()
    eps, i = 1e-6, 17
    ap, am = a.detach().clone(), a.detach().clone()
    ap[i] += eps
    am[i] -= eps
    gs = (ssi_kayip_torch(ap, b) - ssi_kayip_torch(am, b)).item() / (2 * eps)
    print(f"autograd: tam gradyan ile (s,t) kopuk gradyan farkı {(g1 - g2).abs().max().item():.2e} (zarf teoremi); "
          f"sonlu farktan fark {abs(g1[i].item() - gs):.2e}")
    # (f) dayanıklılık: ağır kuyruklu gürültü (Student t, 1.5 serbestlik), 200 deneme
    hl, hm = [], []
    for _ in range(200):
        x = rng.uniform(0.0, 3.0, 500)
        y = 2.5 * x + 0.3 + 0.05 * rng.standard_t(1.5, 500)
        a1, b1 = hizala(x, y)
        a2, b2 = hizala_medmad(x, y)
        hl.append((abs(a1 - 2.5), abs(b1 - 0.3)))
        hm.append((abs(a2 - 2.5), abs(b2 - 0.3)))
    hl, hm = np.array(hl), np.array(hm)
    print(f"ağır kuyruklu gürültü, 200 deneme (gerçek s = 2.5, t = 0.3): ortanca |hata| en küçük kareler "
          f"(s {np.median(hl[:, 0]):.4f}, t {np.median(hl[:, 1]):.4f}); ortanca/MAD (s {np.median(hm[:, 0]):.4f}, t {np.median(hm[:, 1]):.4f}); "
          f"en kötü |s hatası| {hl[:, 0].max():.3f} ve {hm[:, 0].max():.3f}")
    # (g) maskeli (ağırlıklı) hizalama = alt küme üzerinde hizalama
    m = rng.random(N) < 0.3
    sm, tm = hizala(dh, d, m.astype(float))
    ss, ts = hizala(dh[m], d[m])
    print(f"maske = alt küme: |ds| = {abs(sm - ss):.2e}, |dt| = {abs(tm - ts):.2e}")


# --------------------------------------------------------------------------- 2. uzay
def abs_rel(z_hat, z):
    return float(np.mean(np.abs(z_hat - z) / z))


def delta1(z_hat, z, esik=1.25):
    return float(np.mean(np.maximum(z_hat / z, z / z_hat) < esik))


def bolum2():
    print("\n=== 2. Ters derinlik: hangi uzayda hizalanır ===")
    rng = np.random.default_rng(1)
    for zmax in (10.0, 80.0):
        Z = rng.uniform(0.5, zmax, 40000)
        d = 1.0 / Z
        dh = (d - 0.07) / 1.9 + rng.normal(0, 0.004, Z.size)      # gerçek: d = 1.9 dh + 0.07
        s, t = hizala(dh, d)
        dd = s * dh + t
        pozitif = dd > 1e-6
        Zs = np.minimum(1.0 / np.maximum(dd, 1e-6), ZTAVAN)
        sz, tz = hizala(dh, Z)                                       # yanlış uzay: Z ~ s dh + t
        Zz = np.maximum(sz * dh + tz, 1e-3)
        so = (dh * d).sum() / (dh * dh).sum()                         # kayma yok: t = 0
        Zo = np.minimum(1.0 / np.maximum(so * dh, 1e-6), ZTAVAN)
        print(f"Z ~ U(0.5, {zmax:g}) m: s, t = ({s:.4f}, {t:.4f}); kaybolan nokta (s dh + t <= 0): {(~pozitif).mean() * 100:.2f}%; Z tavanı {ZTAVAN:g} m")
        print(f"   ters derinlikte hizalama   AbsRel {abs_rel(Zs, Z):.4f}  delta1 {delta1(Zs, Z):.4f}")
        print(f"   derinlikte hizalama (yanlış) AbsRel {abs_rel(Zz, Z):.4f}  delta1 {delta1(Zz, Z):.4f}")
        print(f"   yalnız ölçek (t = 0)       AbsRel {abs_rel(Zo, Z):.4f}  delta1 {delta1(Zo, Z):.4f}")
    print("hata yayılımı: ters derinlikte sabit hata 0.01 1/m için göreli derinlik hatası Z * 0.01:")
    for z in (0.5, 1, 2, 5, 10, 50):
        print(f"   Z = {z:>4} m -> {z * 0.01 * 100:5.1f}%")


# --------------------------------------------------------------------------- 3. metrik
def bolum3():
    print("\n=== 3. Metrikler: AbsRel ve delta < 1.25 ===")
    z = np.array([1.0, 2.0, 4.0, 5.0, 10.0])
    zh = np.array([1.1, 1.6, 4.0, 7.5, 9.0])
    oran = np.maximum(zh / z, z / zh)
    print(f"z  = {z.tolist()}; zh = {zh.tolist()}")
    print(f"|zh - z|/z = {np.round(np.abs(zh - z) / z, 4).tolist()} -> AbsRel = {abs_rel(zh, z):.4f}")
    print(f"max(zh/z, z/zh) = {np.round(oran, 4).tolist()} -> delta1 = {delta1(zh, z):.2f}")
    print(f"ölçek 2 kat yanlışsa (zh = 2 z): AbsRel = {abs_rel(2 * z, z):.2f}, delta1 = {delta1(2 * z, z):.2f}")
    print(f"ölçek 1.2 kat yanlışsa: AbsRel = {abs_rel(1.2 * z, z):.2f}, delta1 = {delta1(1.2 * z, z):.2f}; "
          f"1.3 kat: AbsRel = {abs_rel(1.3 * z, z):.2f}, delta1 = {delta1(1.3 * z, z):.2f}")
    print(f"AbsRel asimetrik: zh = 2z -> {abs_rel(2 * z, z):.2f}; zh = z/2 -> {abs_rel(z / 2, z):.2f}")


# --------------------------------------------------------------------------- 4. gradyan eşleme
def lgm(R, K=4):
    """Çok ölçekli gradyan eşleme: sum_k mean(|dx R^k| + |dy R^k|); R hizalanmış artık, 2x2 ortalamayla küçülür."""
    top = 0.0
    for _ in range(K):
        top += np.abs(np.diff(R, axis=1)).mean() + np.abs(np.diff(R, axis=0)).mean()
        h, w = (R.shape[0] // 2) * 2, (R.shape[1] // 2) * 2
        R = R[:h, :w].reshape(h // 2, 2, w // 2, 2).mean((1, 3))
    return top


def artik(dh, d):
    s, t = hizala(dh, d)
    return s * dh + t - d


def bolum4():
    print("\n=== 4. Gradyan eşleme kaybı ve en büyük kayıp bölgeleri ===")
    rng = np.random.default_rng(2)
    n = 96
    d = np.full((n, n), 0.2)
    d[20:76, 20:50] = 0.8
    d[40:90, 60:90] = 1.4
    bulanik = gaussian_filter(d, 2.0)
    e = gaussian_filter(rng.normal(0, 1, (n, n)), 25.0)
    # keskin tahmin: düşük frekanslı hata, bulanık tahminle aynı L_ssi
    L_b = ssi_kayip(bulanik, d)
    a = 1.0
    for _ in range(30):                                           # genliği L_ssi eşleşene dek ayarla
        a *= np.sqrt(L_b / ssi_kayip(d + a * e, d))
    keskin = d + a * e
    for ad, p in (("keskin + düşük frekans hata", keskin), ("bulanık (Gauss, sigma = 2)", bulanik)):
        R = artik(p, d)
        print(f"  {ad:30s} L_ssi = {ssi_kayip(p, d):.6f}   L_gm = {lgm(R):.5f}   (1 ölçek: {lgm(R, 1):.5f})")
    # sahte etiket: en büyük %10 kaybı olan pikselleri at
    N = 20000
    dh = rng.uniform(0, 3, N)
    dt = 2.5 * dh + 0.3 + rng.normal(0, 0.05, N)                  # temiz etiket
    dp = dt.copy()
    kotu = rng.random(N) < 0.06
    dp[kotu] += rng.uniform(1.5, 4.0, kotu.sum())                 # sahte etiketteki kaba hata (örn. cam, gökyüzü)
    s0, t0 = hizala(dh, dp)
    r = (s0 * dh + t0 - dp) ** 2
    tut = r <= np.quantile(r, 0.90)
    s1, t1 = hizala(dh[tut], dp[tut])
    s2, t2 = hizala(dh[tut], dp[tut])
    for _ in range(3):                                            # atma, yeniden hizalama, yeniden atma
        r = (s2 * dh + t2 - dp) ** 2
        tut = r <= np.quantile(r, 0.90)
        s2, t2 = hizala(dh[tut], dp[tut])
    print(f"  sahte etiket (%{kotu.mean() * 100:.1f} kaba hata): gerçek (2.5, 0.3)")
    print(f"    hepsi        s, t = ({s0:.4f}, {t0:.4f})")
    print(f"    en büyük %10 atılır (tek tur) ({s1:.4f}, {t1:.4f}); (dört tur) ({s2:.4f}, {t2:.4f})")
    print(f"    atılan piksellerin kaba hatalı olma oranı (son tur): {kotu[~tut].mean():.3f}")


# --------------------------------------------------------------------------- 5. DPT
def boyut(m):
    return sum(p.numel() for p in m.parameters()) / 1e6


def bolum5():
    print("\n=== 5. DPT başlığı: şekiller ve parametreler ===")
    from transformers import AutoModelForDepthEstimation
    m = AutoModelForDepthEstimation.from_pretrained("depth-anything/Depth-Anything-V2-Small-hf").to(DEV).eval()
    c = m.config
    bc = c.backbone_config
    print(f"DA V2 Small (HF): ViT-S/{bc.patch_size}, gömme {bc.hidden_size}, blok {bc.num_hidden_layers}, "
          f"çıkış blokları {bc.out_indices}, neck kanalları {c.neck_hidden_sizes}, yeniden yapılandırma çarpanları {c.reassemble_factors}, "
          f"birleştirme kanalı {c.fusion_hidden_size}, başlık kanalı {c.head_hidden_size}")
    print(f"parametre (milyon): gövde {boyut(m.backbone):.3f}, neck (DPT) {boyut(m.neck):.3f}, başlık {boyut(m.head):.3f}, toplam {boyut(m):.3f}")
    gor = {}

    def kanca(ad):
        def f(mod, girdi, cikti):
            gor[ad] = cikti
        return f
    m.backbone.register_forward_hook(kanca("gövde"))
    m.neck.reassemble_stage.register_forward_hook(kanca("yeniden"))
    m.neck.register_forward_hook(kanca("neck"))
    m.head.conv1.register_forward_hook(kanca("b_conv1"))
    m.head.conv2.register_forward_hook(kanca("b_conv2"))
    for H, W in ((518, 518), (336, 448)):
        x = torch.zeros(1, 3, H, W, device=DEV)
        with torch.no_grad():
            out = m(pixel_values=x).predicted_depth
        fm = gor["gövde"].feature_maps if hasattr(gor["gövde"], "feature_maps") else gor["gövde"]
        print(f"girdi {H}x{W}: belirteç ızgarası {H // 14}x{W // 14} = {(H // 14) * (W // 14)} belirteç")
        print(f"   ViT çıkışları (4 blok): {[tuple(a.shape) for a in fm]}")
        print(f"   yeniden yapılandırma:   {[tuple(a.shape) for a in gor['yeniden']]}")
        neck = gor["neck"]
        neck = neck[0] if isinstance(neck, tuple) else neck
        print(f"   DPT birleştirme çıkışı: {[tuple(a.shape) for a in neck] if isinstance(neck, (list, tuple)) else tuple(neck.shape)}")
        print(f"   başlık: conv1 {tuple(gor['b_conv1'].shape)} -> yukarı örnekleme x2 -> conv2 -> conv3 -> {tuple(out.shape)}")
    print(f"son etkinleştirme: {m.head.activation2.__class__.__name__} -> çıktı negatif olamaz; min = {float(out.min()):.2f}")
    del m
    torch.cuda.empty_cache()
    d3 = da3_yukle("depth-anything/DA3-SMALL")
    net = d3.model
    ad = [n for n, _ in net.named_children()]
    print(f"DA3 Small modülleri: {ad}")
    print("parametre (milyon): " + ", ".join(f"{n} {boyut(c_):.3f}" for n, c_ in net.named_children()) + f", toplam {boyut(net):.3f}")
    print(f"DA3 başlık: {net.head.__class__.__name__} (derinlik ve ışın dalları ortak yeniden yapılandırma, ayrı birleştirme)")
    del d3, net
    torch.cuda.empty_cache()


# --------------------------------------------------------------------------- 6. satranç tahtası
K_SA = np.array([[535.91573396, 0, 342.28315474], [0, 535.91573396, 235.57082910], [0, 0, 1.0]])
DIST_SA = np.array([-0.26637260909660682, -0.038588898922304653, 0.0017831947042852964,
                    -0.00028122100441115472, 0.23839153080878486])
KARE = 0.025                                                       # left_intrinsics.yml: square_size


def tahta_gt(gri):
    """Satranç tahtası düzleminden her piksel için GT derinlik (Z) ve mesafe; bölge dışı NaN."""
    ok, c = cv2.findChessboardCorners(gri, (9, 6))
    c = cv2.cornerSubPix(gri, c, (11, 11), (-1, -1), (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-4))
    obj = np.array([[i, j, 0] for j in range(6) for i in range(9)], np.float64) * KARE
    _, rv, tv = cv2.solvePnP(obj, c, K_SA, DIST_SA)
    R, _ = cv2.Rodrigues(rv)
    t = tv.ravel()
    yeni, _ = cv2.projectPoints(obj, rv, tv, K_SA, DIST_SA)
    rms = float(np.sqrt(((yeni.reshape(-1, 2) - c.reshape(-1, 2)) ** 2).sum(1).mean()))
    kose = np.array([[-1, -1], [9, -1], [9, 6], [-1, 6]], float)    # 10x7 karelik desenin dış köşeleri
    kenar = []
    for a, b in zip(kose, np.roll(kose, -1, 0)):
        for u in np.linspace(0, 1, 40, endpoint=False):
            p = a + u * (b - a)
            kenar.append([p[0] * KARE, p[1] * KARE, 0.0])
    poly, _ = cv2.projectPoints(np.array(kenar), rv, tv, K_SA, DIST_SA)
    mask = np.zeros(gri.shape, np.uint8)
    cv2.fillPoly(mask, [np.round(poly.reshape(-1, 2)).astype(np.int32)], 1)
    mask = cv2.erode(mask, np.ones((9, 9), np.uint8)).astype(bool)
    vu = np.argwhere(mask)
    xn = cv2.undistortPoints(vu[:, ::-1].reshape(-1, 1, 2).astype(np.float64), K_SA, DIST_SA).reshape(-1, 2)
    ray = np.c_[xn, np.ones(len(xn))]
    n = R[:, 2]
    Z = (n @ t) / (ray @ n)
    Zh = np.full(gri.shape, np.nan)
    Mh = np.full(gri.shape, np.nan)
    Zh[mask] = Z
    Mh[mask] = Z * np.linalg.norm(ray, axis=1)
    return Zh, Mh, rms, t


def sar_dosyalari():
    return sorted(glob.glob(str(OPENCV / "left*.jpg")))


def yukle_rgb(yol):
    return cv2.cvtColor(cv2.imread(yol, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def boyutla(a, H, W):
    return F.interpolate(torch.as_tensor(a, dtype=torch.float32)[None, None], size=(H, W),
                         mode="bilinear", align_corners=False)[0, 0].numpy()


class DA2:
    def __init__(self):
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        ad = "depth-anything/Depth-Anything-V2-Small-hf"
        self.proc = AutoImageProcessor.from_pretrained(ad)
        self.m = AutoModelForDepthEstimation.from_pretrained(ad).to(DEV).eval()

    @torch.no_grad()
    def __call__(self, rgb):
        x = self.proc(images=rgb, return_tensors="pt").to(DEV)
        return boyutla(self.m(**x).predicted_depth[0].cpu(), *rgb.shape[:2])


ZTAVAN = 100.0                                                    # derinlik tavanı (m)


def uc_hizalama(p, Z):
    """DA V2 çıktısı p (ters derinlik, ölçeksiz) ile GT Z: üç hizalama, AbsRel ve delta1."""
    d = 1.0 / Z
    s, t = hizala(p, d)
    Zs = np.minimum(1.0 / np.maximum(s * p + t, 1e-6), ZTAVAN)
    sz, tz = hizala(p, Z)
    Zz = np.clip(sz * p + tz, 1e-3, ZTAVAN)
    so = (p * d).sum() / (p * p).sum()
    Zo = np.minimum(1.0 / np.maximum(so * p, 1e-6), ZTAVAN)
    return (s, t), [(abs_rel(Zs, Z), delta1(Zs, Z)), (abs_rel(Zz, Z), delta1(Zz, Z)), (abs_rel(Zo, Z), delta1(Zo, Z))], Zs


def bolum6(sonuc):
    print("\n=== 6. Satranç tahtası: bilinen uzaklıkla AbsRel (Depth Anything V2 Small) ===")
    dosya = sar_dosyalari()
    print(f"{len(dosya)} görüntü; kare boyu {KARE * 100:.1f} cm (left_intrinsics.yml); K ve bozulma aynı dosyadan; "
          f"GT: solvePnP ile tahta düzlemi, bölge: 10x7 karelik desen")
    da2 = DA2()
    sat = []
    for yol in dosya:
        rgb = yukle_rgb(yol)
        gri = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        Zh, Mh, rms, t = tahta_gt(gri)
        p = da2(rgb)
        mk = ~np.isnan(Zh)
        (s, tt), met, Zs = uc_hizalama(p[mk].astype(np.float64), Zh[mk])
        r = np.corrcoef(p[mk], 1.0 / Zh[mk])[0, 1]
        sat.append(dict(ad=Path(yol).stem, Zmin=Zh[mk].min(), Zmax=Zh[mk].max(), Zort=np.median(Zh[mk]), st=(s, tt), met=met,
                        r=r, rms=rms, npx=int(mk.sum()), rgb=rgb, p=p, Zh=Zh, Zs=Zs, mk=mk))
    print("ad      piksel  Z aralığı (m)   PnP yeniden izdüşüm  corr(p,1/Z)   s        t       AbsRel  delta1")
    for a in sat:
        print(f"{a['ad']:7s} {a['npx']:6d}  {a['Zmin']:.3f}-{a['Zmax']:.3f}        {a['rms']:.3f} px             {a['r']:+.3f}   "
              f"{a['st'][0]:7.4f} {a['st'][1]:7.4f}  {a['met'][0][0]:.4f}  {a['met'][0][1]:.3f}")
    ar = np.array([[a["met"][k][0] for k in range(3)] for a in sat])
    dl = np.array([[a["met"][k][1] for k in range(3)] for a in sat])
    print(f"ortalama AbsRel: ters derinlikte hizalama {ar[:, 0].mean():.4f}; derinlikte hizalama {ar[:, 1].mean():.4f}; "
          f"yalnız ölçek {ar[:, 2].mean():.4f}")
    print(f"ortalama delta1: {dl[:, 0].mean():.3f}; {dl[:, 1].mean():.3f}; {dl[:, 2].mean():.3f}")
    # tek bir ortak (s, t): her görüntünün (s, t) değerinin ortancası ile
    so, to = np.median([a["st"][0] for a in sat]), np.median([a["st"][1] for a in sat])
    ort = []
    for a in sat:
        p, Z, mk = a["p"], a["Zh"], a["mk"]
        Zc = np.minimum(1.0 / np.maximum(so * p[mk] + to, 1e-6), ZTAVAN)
        ort.append(abs_rel(Zc, Z[mk]))
    print(f"ortak (s, t) = ({so:.4f}, {to:.4f}) (13 görüntünün ortancası) hepsine uygulanırsa AbsRel {np.mean(ort):.4f} "
          f"(görüntü başına en kötü {np.max(ort):.4f})")
    s_l = np.array([a["st"][0] for a in sat])
    print(f"s değişimi: en küçük {s_l.min():.4f}, en büyük {s_l.max():.4f}, değişim katsayısı {s_l.std() / s_l.mean():.3f}")
    # düzlemsellik: hizalanmış derinlikten düzlem uydur
    rr = []
    for a in sat:
        mk = a["mk"]
        vu = np.argwhere(mk)[::7]
        z = a["Zs"][::7]
        xn = cv2.undistortPoints(vu[:, ::-1].reshape(-1, 1, 2).astype(np.float64), K_SA, DIST_SA).reshape(-1, 2)
        Pp = np.c_[xn * z[:, None], z]
        c0 = Pp.mean(0)
        u_, s_, vt = np.linalg.svd(Pp - c0)
        rr.append(s_[-1] / np.sqrt(len(Pp)) * 1000)
    print(f"tahta bölgesinde hizalanmış derinliğin düzlemsellik artığı (düzleme dik rms): ortalama {np.mean(rr):.2f} mm, en büyük {np.max(rr):.2f} mm")
    sonuc["sat"] = sat
    del da2
    torch.cuda.empty_cache()


# --------------------------------------------------------------------------- 7. metrik model
def zemin_derinligi(K, h, v):
    """Yatay bakan sabit kamera, yer düzlemi y = h (aşağı pozitif): v satırındaki yer noktası için Z = f_y h / (v - c_y)."""
    return K[1, 1] * h / (v - K[1, 2])


def bolum7(sonuc):
    print("\n=== 7. Metrik model (DA3METRIC-LARGE), mesafe ve bölge kuralı ===")
    sat = sonuc["sat"]
    m = da3_yukle("depth-anything/DA3METRIC-LARGE")
    print(f"parametre (milyon): {boyut(m.model):.1f}; kanonik odak f_c = 300 (DA3 makalesi §4.4); metrik Z = D_kanonik * f / 300")
    Zg, Zm, ar, Dler = [], [], [], []
    for a in sat:
        yol = str(OPENCV / (a["ad"] + ".jpg"))
        with torch.no_grad():
            p = m.inference([a["rgb"]])
        D = p.depth[0]
        h, w = D.shape
        f_islenen = K_SA[0, 0] * w / 640.0
        Dm = boyutla(D * (f_islenen / 300.0), 480, 640)
        Dler.append(Dm)
        mk = a["mk"]
        Z = a["Zh"][mk]
        zh = Dm[mk]
        ar.append((abs_rel(zh, Z), delta1(zh, Z), np.median(zh / Z)))
        Zg.append(np.median(Z))
        Zm.append(np.median(zh))
    ar = np.array(ar)
    print(f"işlenen çözünürlük {w}x{h}; odak {f_islenen:.1f} piksel (işlenen görüntüde)")
    print("ad      GT Z ort (m)  tahmin Z ort (m)  oran   AbsRel  delta1")
    for a, g, mm, r in zip(sat, Zg, Zm, ar):
        print(f"{a['ad']:7s} {g:8.3f}       {mm:8.3f}         {r[2]:.3f}  {r[0]:.4f}  {r[1]:.3f}")
    print(f"ortalama AbsRel {ar[:, 0].mean():.4f}, delta1 {ar[:, 1].mean():.3f}, ortanca oran {np.median(ar[:, 2]):.3f}")
    # bölge kuralı: mesafe = Z * |ray|
    print("derinlik (Z) ile mesafe (menzil) farkı: x_n = (u - cx)/f, y_n = (v - cy)/f; mesafe = Z * sqrt(1 + x_n^2 + y_n^2)")
    for (u, v) in ((342, 236), (100, 100), (0, 0), (639, 479)):
        xn, yn = (u - K_SA[0, 2]) / K_SA[0, 0], (v - K_SA[1, 2]) / K_SA[1, 1]
        print(f"   piksel ({u:3d}, {v:3d}): sqrt(1 + x^2 + y^2) = {np.sqrt(1 + xn ** 2 + yn ** 2):.4f}")
    Mg, Mt = [], []
    for a, Dm in zip(sat, Dler):
        mk = a["mk"]
        vu = np.argwhere(mk)
        xn = cv2.undistortPoints(vu[:, ::-1].reshape(-1, 1, 2).astype(np.float64), K_SA, DIST_SA).reshape(-1, 2)
        nr = np.sqrt(1 + (xn ** 2).sum(1))
        Mg.append(np.median(a["Zh"][mk] * nr))
        Mt.append(np.median(Dm[mk] * nr))
    Mg, Mt = np.array(Mg), np.array(Mt)
    tau = float(np.median(Mg))
    dogru = ((Mg < tau) == (Mt < tau)).sum()
    print(f"bölge kuralı 'yakın bölge: mesafe < {tau:.3f} m' (eşik = 13 GT mesafesinin ortancası): "
          f"13 görüntüden {dogru} karar GT ile aynı")
    print(f"   mesafe: GT {np.round(Mg, 3).tolist()}")
    print(f"   mesafe: tahmin {np.round(Mt, 3).tolist()}")
    # bilinen nesneyle ölçek çapası: birini dışarıda bırakıp kalan 12'nin ortanca oranıyla düzelt
    oran = ar[:, 2]
    duz = []
    for i in range(len(sat)):
        k_ = np.median(np.delete(oran, i))
        mk = sat[i]["mk"]
        zh = Dler[i][mk] / k_
        duz.append((abs_rel(zh, sat[i]["Zh"][mk]), delta1(zh, sat[i]["Zh"][mk])))
    duz = np.array(duz)
    Mt2 = np.array([Mt[i] / np.median(np.delete(oran, i)) for i in range(len(sat))])
    dogru2 = ((Mg < tau) == (Mt2 < tau)).sum()
    print(f"ölçek çapası (bir görüntü dışarıda, kalan 12'nin ortanca oranı k): AbsRel {duz[:, 0].mean():.4f}, delta1 {duz[:, 1].mean():.3f}; "
          f"bölge kuralı {dogru2}/13 doğru; k aralığı {np.min(oran):.2f}-{np.max(oran):.2f}")
    # sabit kamerada yer düzlemi: yükseklik h biliniyorsa ağsız derinlik; ters kontrol: noktayı izdüşür
    h = 3.0
    print(f"yer düzlemi (kamera yüksekliği h = {h:.1f} m, yatay bakış): Z = f_y h / (v - c_y); v - c_y = 1 piksel hata -> göreli hata 1 / (v - c_y)")
    for v in (250, 300, 400, 479):
        Z = zemin_derinligi(K_SA, h, v)
        v_geri = K_SA[1, 2] + K_SA[1, 1] * h / Z
        print(f"   v = {v}: Z = {Z:7.3f} m, ters kontrol v = {v_geri:.6f}, 1 piksel satır hatasında Z hatası {100.0 / (v - K_SA[1, 2]):.2f}%")
    sonuc["metrik"] = ar
    del m
    torch.cuda.empty_cache()


# --------------------------------------------------------------------------- 8. TUM
K_TUM = np.array([[517.3, 0.0, 318.6], [0.0, 516.5, 255.3], [0.0, 0.0, 1.0]])
DIST_TUM = np.array([0.2624, -0.9531, -0.0054, 0.0026, 1.1633])


def umeyama(P, Q):
    """Q ~ s R P + t. Ders 0032'deki umeyama (asama-4/kod/0032_vggt_yorunge.py) içe aktarılır."""
    import importlib.util
    ad = "ders0032"
    if ad not in sys.modules:
        yol = KOK.parent / "asama-4" / "kod" / "0032_vggt_yorunge.py"
        spec = importlib.util.spec_from_file_location(ad, yol)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[ad] = mod
        spec.loader.exec_module(mod)
    return sys.modules[ad].umeyama(P, Q)


def aci(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def tum_kareleri(n):
    rgb = [s.split() for s in open(TUM / "rgb.txt") if not s.startswith("#")]
    dep = [s.split() for s in open(TUM / "depth.txt") if not s.startswith("#")]
    gt = np.loadtxt(TUM / "groundtruth.txt", comments="#")
    tr = np.array([float(a) for a, _ in rgb])
    td = np.array([float(a) for a, _ in dep])
    sec = np.round(np.linspace(0, len(rgb) - 1, n)).astype(int)
    out = []
    for k in sec:
        t = tr[k]
        j = int(np.argmin(np.abs(td - t)))
        g = int(np.argmin(np.abs(gt[:, 0] - t)))
        im = cv2.undistort(cv2.imread(str(TUM / rgb[k][1])), K_TUM, DIST_TUM)
        z = cv2.imread(str(TUM / dep[j][1]), cv2.IMREAD_UNCHANGED).astype(np.float64) / 5000.0
        R_wc = Rotation.from_quat(gt[g, 4:8]).as_matrix()
        out.append(dict(rgb=cv2.cvtColor(im, cv2.COLOR_BGR2RGB), z=z, R=R_wc, C=gt[g, 1:4], dt=abs(td[j] - t) * 1e3))
    return out


def tum_maske(z):
    m = (z > 0.4) & (z < 4.5)
    kor = np.zeros_like(m)
    kor[60:420, 80:560] = True                                     # kenarlarda bozulma kalıntısı: orta kırpma
    return m & kor


def bolum8(sonuc):
    print("\n=== 8. TUM fr1/xyz: DA V2 ve DA3 (tek ve çok görünüm) ===")
    N = 8
    kare = tum_kareleri(N)
    print(f"{N} kare (rgb.txt boyunca eşit aralık); RGB K_TUM ile bozulması giderildi; GT: Kinect derinliği (5000 = 1 m), "
          f"orta kırpma ve 0.4-4.5 m; en büyük rgb-derinlik zaman farkı {max(k['dt'] for k in kare):.1f} ms")
    Z_gt = [k["z"] for k in kare]
    mk = [tum_maske(z) for z in Z_gt]
    print(f"geçerli GT piksel (kare başına): ortalama {np.mean([m.sum() for m in mk]):.0f}; GT derinlik aralığı "
          f"{min(z[m].min() for z, m in zip(Z_gt, mk)):.2f}-{max(z[m].max() for z, m in zip(Z_gt, mk)):.2f} m")
    # --- DA V2
    da2 = DA2()
    P2 = [da2(k["rgb"]) for k in kare]
    del da2
    torch.cuda.empty_cache()
    print("DA V2 Small: görüntü başına hizalama (AbsRel / delta1)")
    sat = []
    for p, z, m in zip(P2, Z_gt, mk):
        _, met, _ = uc_hizalama(p[m].astype(np.float64), z[m])
        sat.append(met)
    sat = np.array(sat)
    print(f"   ters derinlikte hizalama  AbsRel {sat[:, 0, 0].mean():.4f}  delta1 {sat[:, 0, 1].mean():.3f}")
    print(f"   derinlikte hizalama       AbsRel {sat[:, 1, 0].mean():.4f}  delta1 {sat[:, 1, 1].mean():.3f}")
    print(f"   yalnız ölçek (t = 0)      AbsRel {sat[:, 2, 0].mean():.4f}  delta1 {sat[:, 2, 1].mean():.3f}")
    # --- DA3
    d3 = da3_yukle("depth-anything/DA3-SMALL")
    imgs = [k["rgb"] for k in kare]
    t0 = time.time()
    with torch.no_grad():
        tek = [d3.inference([im]) for im in imgs]
    t_tek = time.time() - t0
    t0 = time.time()
    with torch.no_grad():
        cok = d3.inference(imgs)
    t_cok = time.time() - t0
    if DEV == "cuda":
        torch.cuda.synchronize()
    print(f"DA3 Small: tek görünüm {N} çağrı {t_tek:.2f} s, çok görünüm 1 çağrı ({N} görünüm) {t_cok:.2f} s; "
          f"tepe GPU belleği {bellek_gb():.2f} GB")
    Dt = [boyutla(p.depth[0], 480, 640).astype(np.float64) for p in tek]
    Dc = [boyutla(cok.depth[i], 480, 640).astype(np.float64) for i in range(N)]
    print(f"çok görünüm çıktısı: depth {cok.depth.shape}, extrinsics {cok.extrinsics.shape}, intrinsics {cok.intrinsics.shape}, is_metric {cok.is_metric}")

    def degerlendir(D, ad):
        # görüntü başına ölçek ve kayma (derinlik uzayı, DA3 denk. (8))
        ar1, dl1, ar2, dl2, sl, ar4, dl4 = [], [], [], [], [], [], []
        for d, z, m in zip(D, Z_gt, mk):
            s, t = hizala(d[m], z[m])
            zh = np.maximum(s * d[m] + t, 1e-3)
            ar1.append(abs_rel(zh, z[m]))
            dl1.append(delta1(zh, z[m]))
            so = (d[m] * z[m]).sum() / (d[m] ** 2).sum()
            ar2.append(abs_rel(so * d[m], z[m]))
            dl2.append(delta1(so * d[m], z[m]))
            sl.append(so)
            sd, td = hizala(d[m], 1.0 / z[m])                       # DA V2 ile aynı uzay: ters derinlikte hizalama
            zi = np.minimum(1.0 / np.maximum(sd * d[m] + td, 1e-6), ZTAVAN)
            ar4.append(abs_rel(zi, z[m]))
            dl4.append(delta1(zi, z[m]))
        sl = np.array(sl)
        g = np.median(sl)
        ar3 = [abs_rel(g * d[m], z[m]) for d, z, m in zip(D, Z_gt, mk)]
        dl3 = [delta1(g * d[m], z[m]) for d, z, m in zip(D, Z_gt, mk)]
        print(f"   {ad:22s} ölçek+kayma AbsRel {np.mean(ar1):.4f} d1 {np.mean(dl1):.3f} | yalnız ölçek {np.mean(ar2):.4f} d1 {np.mean(dl2):.3f} | "
              f"tek ortak ölçek {np.mean(ar3):.4f} d1 {np.mean(dl3):.3f}")
        print(f"   {'':22s} (aynı çıktı, ters derinlikte hizalama: AbsRel {np.mean(ar4):.4f} d1 {np.mean(dl4):.3f})")
        return sl
    print("DA3 Small, derinlik uzayında hizalama (denk. 8) ve ortak ölçek (8 görünümün ortanca ölçeği):")
    s_tek = degerlendir(Dt, "tek görünüm")
    s_cok = degerlendir(Dc, "çok görünüm (8 görünüm)")
    print(f"   görünümler arası ölçek s_i: tek görünüm değişim katsayısı {s_tek.std() / s_tek.mean():.3f}; "
          f"çok görünüm {s_cok.std() / s_cok.mean():.3f}")
    print(f"   s_i (tek): {np.round(s_tek, 3).tolist()}")
    print(f"   s_i (çok): {np.round(s_cok, 3).tolist()}")
    # --- poz
    E = cok.extrinsics
    E = E if E.shape[-2] == 4 else np.concatenate([E, np.tile(np.array([[[0, 0, 0, 1.0]]]), (N, 1, 1))], 1)
    R_pr = np.transpose(E[:, :3, :3], (0, 2, 1))                    # R_wc
    C_pr = -np.einsum("sji,sj->si", E[:, :3, :3], E[:, :3, 3])
    R_gt = np.stack([k["R"] for k in kare])
    C_gt = np.stack([k["C"] for k in kare])
    s_u, R_u, t_u = umeyama(C_pr, C_gt)
    ate = np.linalg.norm(C_gt - (s_u * (R_u @ C_pr.T).T + t_u), axis=1)
    print(f"poz: GT yolu uzunluğu {np.linalg.norm(np.diff(C_gt, axis=0), axis=1).sum():.3f} m; Sim(3) hizalı ATE rmse {np.sqrt((ate ** 2).mean()) * 100:.2f} cm; "
          f"Umeyama ölçeği {s_u:.3f}")
    hata = []
    ac_gt, ac_pr = [], []
    for i in range(N):
        for j in range(i + 1, N):
            A = R_gt[i].T @ R_gt[j]
            B = R_pr[i].T @ R_pr[j]
            hata.append(aci(A.T @ B))
            ac_gt.append(aci(A))
            ac_pr.append(aci(B))
    print(f"göreli dönme (tüm {len(hata)} çift): açı hatası ortalama {np.mean(hata):.2f} derece, ortanca {np.median(hata):.2f}; "
          f"GT dönme açısı ortalama {np.mean(ac_gt):.2f}, tahmin {np.mean(ac_pr):.2f} derece")
    print(f"   dönme açısı büyüklüklerinin korelasyonu {np.corrcoef(ac_gt, ac_pr)[0, 1]:.3f}")
    fo = cok.intrinsics[:, 0, 0] * 640.0 / cok.depth.shape[2]
    print(f"odak: tahmin {np.round(fo.astype(np.float64), 1).tolist()} piksel; K_TUM fx = {K_TUM[0, 0]:.1f}; bağıl hata ortalama {np.mean(np.abs(fo - K_TUM[0, 0]) / K_TUM[0, 0]) * 100:.1f}%")
    sonuc["tum"] = dict(kare=kare, P2=P2, Dt=Dt, Dc=Dc, mk=mk, Zg=Z_gt, C_gt=C_gt, C_pr=C_pr, uy=(s_u, R_u, t_u))
    sonuc["da3_cok"] = cok
    del d3
    torch.cuda.empty_cache()


# --------------------------------------------------------------------------- 9. ışın
def isin_haritasi(K, R_cw, h, w):
    """d = R K^-1 p (normalleştirilmemiş): (h, w, 3). R_cw: kameradan dünyaya dönme."""
    v, u = np.mgrid[0:h, 0:w]
    p = np.stack([u + 0.5, v + 0.5, np.ones_like(u)], -1).astype(np.float64)
    return p @ (R_cw @ np.linalg.inv(K)).T


def dlt_homografi(p, d):
    """d_i ~ H p_i (paralel): her çift için d x (H p) = 0'ın iki bağımsız satırı; SVD ile H.
    Piksel koordinatları önce ortalaması 0, ölçeği 1 olacak biçimde normalleştirilir (Hartley)."""
    mu = p[:, :2].mean(0)
    sc = np.sqrt(((p[:, :2] - mu) ** 2).sum(1).mean() / 2)
    T = np.array([[1 / sc, 0, -mu[0] / sc], [0, 1 / sc, -mu[1] / sc], [0, 0, 1.0]])
    pn = p @ T.T
    A = []
    for (x, y, _), (a, b, c) in zip(pn, d):
        A.append([0, 0, 0, -c * x, -c * y, -c, b * x, b * y, b])
        A.append([c * x, c * y, c, 0, 0, 0, -a * x, -a * y, -a])
    _, _, vt = np.linalg.svd(np.array(A))
    return vt[-1].reshape(3, 3) @ T


def rq(M):
    """M = K R (K üst üçgen, köşegeni pozitif, K[2,2] = 1; R dönme). OpenCV RQDecomp3x3 (Ders 0014 gibi)."""
    K, R = cv2.RQDecomp3x3(M)[1:3]
    S = np.diag(np.sign(np.diag(K)))
    K, R = K @ S, S @ R
    if np.linalg.det(R) < 0:
        K, R = -K, -R
    return K / K[2, 2], R


def bolum9(sonuc):
    print("\n=== 9. Işın gösterimi: P = t + D d ===")
    rng = np.random.default_rng(3)
    K = np.array([[520.0, 0, 330.0], [0, 515.0, 245.0], [0, 0, 1.0]])
    R_cw = Rotation.from_rotvec([0.2, -0.5, 0.1]).as_matrix()
    t = np.array([0.3, -0.2, 1.5])
    h, w = 480, 640
    M = isin_haritasi(K, R_cw, h, w)
    v, u = np.mgrid[0:h, 0:w]
    D = rng.uniform(1.0, 4.0, (h, w))
    P = t + D[..., None] * M                                       # dünya noktaları
    pc = (P - t) @ R_cw                                            # kamera çerçevesi: R^T (P - t)
    pix = (pc @ K.T)
    pix = pix[..., :2] / pix[..., 2:3]
    hata = np.abs(pix - np.stack([u + 0.5, v + 0.5], -1)).max()
    print(f"P = t + D d ile kurulan {h * w} noktanın kameraya izdüşümü piksel merkezine döner: en büyük fark {hata:.2e} px")
    print(f"ışın yönü normalleştirilmedi: |d| aralığı {np.linalg.norm(M, axis=-1).min():.4f}-{np.linalg.norm(M, axis=-1).max():.4f}; "
          f"R^T d'nin z bileşeni 1 olduğundan D, kamera Z'sine eşit çıkar")
    pz = ((P - t) @ R_cw)[..., 2]
    print(f"   kamera Z'si ile D farkı: {np.abs(pz - D).max():.2e}")
    # DLT: her 97. pikselden (3168 nokta) homografi, sonra RQ
    ptop = np.stack([u + 0.5, v + 0.5, np.ones_like(u)], -1).reshape(-1, 3).astype(np.float64)
    ort = M.reshape(-1, 3)
    Hh = dlt_homografi(ptop[::97], ort[::97])                      # p -> d (ölçeğe kadar)
    Hh = Hh / np.linalg.norm(Hh)
    Hinv = np.linalg.inv(Hh)                                       # d -> p: K R_wc (ölçeğe kadar)
    Kr, Rr = rq(Hinv)
    print(f"DLT + RQ: K geri kazanma fark {np.abs(Kr - K).max():.2e}; dönme farkı {np.abs(Rr - R_cw.T).max():.2e}")
    # gürültülü ışınla
    Mg = M + rng.normal(0, 1e-3, M.shape)
    Hg = dlt_homografi(ptop[::97], Mg.reshape(-1, 3)[::97])
    Kg, Rg = rq(np.linalg.inv(Hg / np.linalg.norm(Hg)))
    print(f"ışına 1e-3 gürültü: fx {Kg[0, 0]:.2f} (gerçek 520), fy {Kg[1, 1]:.2f} (515), dönme açısı hatası {aci(Rg @ R_cw):.4f} derece")
    # ışın merkezi: ortalama ışın başlangıcı (t_c = mean)
    # DA3 Small çok görünüm çıktısı: derinlik + K + poz ile nokta bulutu, kareler arası tutarlılık
    cok = sonuc["da3_cok"]
    Ek = cok.extrinsics
    Ka = cok.intrinsics.copy()
    Ka[:, :2, :] *= 640.0 / cok.depth.shape[2]
    N = len(Ek)
    hh = cok.depth.shape[1]
    ratio = 480.0 / hh
    tut = []
    for i in range(N - 1):
        j = i + 1
        Di = boyutla(cok.depth[i], 480, 640)
        Dj = boyutla(cok.depth[j], 480, 640)
        v_, u_ = np.mgrid[0:480:6, 0:640:6]
        z = Di[v_, u_]
        pc = np.stack([(u_ + 0.5 - Ka[i, 0, 2]) / Ka[i, 0, 0] * z, (v_ + 0.5 - Ka[i, 1, 2]) / Ka[i, 1, 1] * z, z], -1).reshape(-1, 3)
        Ri, ti = Ek[i, :3, :3], Ek[i, :3, 3]
        Rj, tj = Ek[j, :3, :3], Ek[j, :3, 3]
        Pw = (pc - ti) @ Ri                                        # R^T (x - t) çünkü w2c: x = R P + t
        pj = Pw @ Rj.T + tj
        uj = pj[:, 0] / pj[:, 2] * Ka[j, 0, 0] + Ka[j, 0, 2] - 0.5
        vj = pj[:, 1] / pj[:, 2] * Ka[j, 1, 1] + Ka[j, 1, 2] - 0.5
        ok = (uj >= 0) & (uj < 639) & (vj >= 0) & (vj < 479) & (pj[:, 2] > 0)
        dj = Dj[np.round(vj[ok]).astype(int), np.round(uj[ok]).astype(int)]
        tut.append((ok.mean(), np.median(np.abs(pj[ok, 2] - dj) / dj)))
    print(f"DA3 Small çok görünüm: görünüm i -> i+1 yeniden izdüşüm: kareye düşen oran {np.mean([a for a, _ in tut]):.3f}; "
          f"derinlik tutarsızlığı |z_i->j - D_j| / D_j ortanca {np.mean([b for _, b in tut]) * 100:.2f}%")


# --------------------------------------------------------------------------- 10. şekiller
def sekiller(sonuc):
    print("\n=== 10. Şekiller ===")
    sat = sonuc["sat"]
    ornek = [sat[0], sat[7]]
    fig, ax = plt.subplots(2, 5, figsize=(17, 6.3))
    for r, a in enumerate(ornek):
        rgb, p, Z, Zs, mk = a["rgb"], a["p"], a["Zh"], a["Zs"], a["mk"]
        s, t = a["st"]
        ax[r, 0].imshow(rgb)
        ax[r, 0].set_title(a["ad"])
        ax[r, 1].imshow(p, cmap="magma")
        ax[r, 1].set_title("DA V2: ters derinlik (ölçeksiz)")
        Zd = np.full(Z.shape, np.nan)
        Zd[mk] = Zs[mk] if Zs.ndim == 2 else Zs
        ax[r, 2].imshow(Z, cmap="viridis", vmin=np.nanmin(Z), vmax=np.nanmax(Z))
        ax[r, 2].set_title("GT derinlik (PnP düzlemi), m")
        ax[r, 3].imshow(Zd, cmap="viridis", vmin=np.nanmin(Z), vmax=np.nanmax(Z))
        ax[r, 3].set_title("(s, t) ile hizalanmış tahmin, m")
        hat = np.full(Z.shape, np.nan)
        hat[mk] = (Zd[mk] - Z[mk]) / Z[mk] * 100
        im = ax[r, 4].imshow(hat, cmap="coolwarm", vmin=-5, vmax=5)
        ax[r, 4].set_title("göreli hata, %")
        plt.colorbar(im, ax=ax[r, 4], fraction=0.046)
        for k in range(5):
            ax[r, k].axis("off")
    fig.tight_layout()
    fig.savefig(CIKTI / "0038_tahta.png", dpi=90)
    plt.close(fig)
    tum = sonuc["tum"]
    k = 3
    z, m = tum["Zg"][k], tum["mk"][k]
    p = tum["P2"][k]
    d_cok, d_tek = tum["Dc"][k], tum["Dt"][k]
    pa = hizala(p[m], 1.0 / z[m])
    zh2 = 1.0 / np.maximum(pa[0] * p + pa[1], 1e-3)
    s3, t3 = hizala(d_cok[m], z[m])
    fig, ax = plt.subplots(2, 4, figsize=(15, 6.5))
    gor = lambda a_: np.where(m, a_, np.nan)
    vmax = np.percentile(z[m], 98)
    ax[0, 0].imshow(tum["kare"][k]["rgb"])
    ax[0, 0].set_title("TUM kare")
    ax[0, 1].imshow(gor(z), cmap="viridis", vmin=0.4, vmax=vmax)
    ax[0, 1].set_title("GT (Kinect), m")
    ax[0, 2].imshow(gor(zh2), cmap="viridis", vmin=0.4, vmax=vmax)
    ax[0, 2].set_title("DA V2 Small, hizalanmış (ters derinlikte)")
    ax[0, 3].imshow(gor(np.maximum(s3 * d_cok + t3, 1e-3)), cmap="viridis", vmin=0.4, vmax=vmax)
    ax[0, 3].set_title("DA3 Small (8 görünüm), hizalanmış")
    ix = np.random.default_rng(5).choice(int(m.sum()), 4000, replace=False)
    ax[1, 0].scatter(1.0 / z[m][ix], p[m][ix], s=2, alpha=0.4)
    ax[1, 0].set_xlabel("GT ters derinlik, 1/m")
    ax[1, 0].set_ylabel("DA V2 çıktısı")
    ax[1, 0].set_title("çıktı = (d - t) / s doğrusu")
    ax[1, 1].scatter(z[m][ix], zh2[m][ix], s=2, alpha=0.4)
    ax[1, 1].plot([0.4, vmax], [0.4, vmax], "k--", lw=1)
    ax[1, 1].set_xlabel("GT Z, m")
    ax[1, 1].set_ylabel("DA V2 hizalı Z, m")
    ax[1, 2].scatter(z[m][ix], np.maximum(s3 * d_cok + t3, 1e-3)[m][ix], s=2, alpha=0.4)
    ax[1, 2].plot([0.4, vmax], [0.4, vmax], "k--", lw=1)
    ax[1, 2].set_xlabel("GT Z, m")
    ax[1, 2].set_ylabel("DA3 Small hizalı Z, m")
    C_gt = tum["C_gt"]
    s_u, R_u, t_u = tum["uy"]
    C_pr = (s_u * (R_u @ tum["C_pr"].T).T + t_u)
    ax[1, 3].plot(C_gt[:, 0], C_gt[:, 1], "o-", label="GT")
    ax[1, 3].plot(C_pr[:, 0], C_pr[:, 1], "s--", label="DA3 Small (Sim(3) hizalı)")
    ax[1, 3].set_aspect("equal")
    ax[1, 3].legend()
    ax[1, 3].set_title("kamera merkezleri, x-y")
    for a_ in ax[0]:
        a_.axis("off")
    fig.tight_layout()
    fig.savefig(CIKTI / "0038_tum.png", dpi=90)
    plt.close(fig)
    print("yazıldı: kod/cikti/0038_tahta.png, kod/cikti/0038_tum.png")


def main():
    torch.manual_seed(0)
    np.random.seed(0)
    print(f"torch {torch.__version__}, cihaz {DEV}" + (f" ({torch.cuda.get_device_name(0)})" if DEV == "cuda" else ""))
    sonuc = {}
    bolum1()
    bolum2()
    bolum3()
    bolum4()
    bolum5()
    bolum6(sonuc)
    bolum7(sonuc)
    bolum8(sonuc)
    bolum9(sonuc)
    sekiller(sonuc)
    print(f"\ntepe GPU belleği: {bellek_gb():.2f} GB")


if __name__ == "__main__":
    main()
