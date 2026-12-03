"""Ders 0030 — İleri beslemeli 3B yeniden kurma: geri izdüşürme, düzlem süpürme, derinlik kovaları.

Bölümler:
  1. Elle örnek: tek piksel, derinlik ve K, R, t ile geri izdüşürme; yeniden izdüşüm; ölçek belirsizliği.
  2. Bütün görüntü: yeniden izdüşüm hatası (sıfır), kanıt gücü sınırı, hata gösterimleri, çapraz görünüm tutarlılığı.
  3. Ders 0029 rasterleştiricisinin mantığıyla (alfa ve önden arkaya) yeniden görüntüleme; derinlik gürültüsü, ölçek.
  4. MVSplat iskeleti (öğrenmesiz): düzlem süpürme maliyet hacmi, softmax derinlik (6), güven.
  5. pixelSplat: derinlik kovaları (6), mu = o + (b_z + delta_z) d (7), alfa = phi_z yeniden parametrelemesi, yerel enküçük.
  6. LRM: triplane sorgusu ve sayımlar; piksel hizalı Gauss sayımları.
Sahne: kendi yazdığımız sentetik sahne (iki küre, zemin, duvar; analitik ışın izleme). Hazır veri kümesi YOK.
Çalıştırma:
  python araclar/gpu_calistir.py asama-5/.venv-gpu/Scripts/python.exe -X utf8 asama-6/kod/0030_ileri_besleme_geri_izdusum.py > asama-6/kod/cikti/0030_cikti.txt
"""
import ast
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

KOK = Path(__file__).resolve().parent
CIKTI = KOK / "cikti"
CIKTI.mkdir(exist_ok=True)
sys.stdout.reconfigure(encoding="utf-8")
np.set_printoptions(precision=6, suppress=True, linewidth=120)
torch.manual_seed(0)
T0 = time.time()
DEV = torch.device("cuda" if torch.cuda.is_available() and os.environ.get("GAUSS_CPU") != "1" else "cpu")
YAMA = int(os.environ.get("YAMA", "7"))               # öznitelik yaması kenarı
KAPPA = float(os.environ.get("KAPPA", "0.5"))
OPAK = float(os.environ.get("OPAK", "0.95"))
if DEV.type == "cuda":
    torch.cuda.reset_peak_memory_stats()
D64 = torch.float64
EPS_GENISLET = 0.3                                    # Ders 0028/0029: Σ' + 0,3 I


def ast_yukle(yol, adlar, sabitler=(), ortam=None):
    """Bir dosyadan yalnız adı verilen işlevleri ve sabitleri alır (dosya gövdesi çalıştırılmaz)."""
    agac = ast.parse(Path(yol).read_text(encoding="utf-8"))
    sec = []
    for n in agac.body:
        if isinstance(n, ast.FunctionDef) and n.name in adlar:
            sec.append(n)
        elif isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in sabitler for t in n.targets):
            sec.append(n)
    agac.body = sec
    ad = dict(ortam or {})
    exec(compile(agac, str(yol), "exec"), ad)
    return ad


K_kur = ast_yukle(KOK.parent.parent / "asama-4" / "kod" / "0001_delikli_kamera.py", {"K_kur"}, ortam={"np": np})["K_kur"]
_r = ast_yukle(KOK / "0029_gauss_2b_rasterizasyon.py", {"alfa_hesapla", "birlestir", "sirala"},
               {"ALFA_ESIK", "ALFA_USTU"}, {"torch": torch, "math": math})
alfa_hesapla, birlestir, sirala = _r["alfa_hesapla"], _r["birlestir"], _r["sirala"]


# ================================================================ kamera ve geri izdüşürme
def rot_y(derece):
    a = math.radians(derece)
    c, s = math.cos(a), math.sin(a)
    return torch.tensor([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=D64)


def piksel_ayri(H, W):
    """Piksel merkezleri (u, v, 1), (H, W, 3); merkez = indeks + 1/2 (Ders 0029 ile aynı)."""
    v, u = torch.meshgrid(torch.arange(H, dtype=D64) + 0.5, torch.arange(W, dtype=D64) + 0.5, indexing="ij")
    return torch.stack([u, v, torch.ones_like(u)], -1)


def geri_izdusur(z, K, R, t, H, W):
    """Derinlik haritası z (H,W), Z_c derinliği -> dünya noktaları (H,W,3).
    X_c = z K^-1 p~ ;  X_w = R^T (X_c - t)."""
    Xc = z[..., None] * (piksel_ayri(H, W) @ torch.linalg.inv(K).T)
    return (Xc - t) @ R                                     # satır vektörü: (X_c - t)^T R = (R^T (X_c - t))^T


def izdusur(Xw, K, R, t):
    """Dünya noktaları (...,3) -> (u, v) ve Z_c.  X_c = R X_w + t ; x~ = K X_c ; (u,v) = x~_{1:2} / x~_3."""
    Xc = Xw @ R.T + t
    x = Xc @ K.T
    return x[..., :2] / x[..., 2:3], Xc[..., 2]


# ================================================================ sentetik sahne (analitik ışın izleme)
def doku(p, kind):
    x, y, z = p[..., 0], p[..., 1], p[..., 2]
    if kind == 0:                                           # duvar: dama + ince çizgi
        d = ((torch.floor(x * 1.2) + torch.floor(y * 1.2)) % 2)[..., None]
        g = (0.5 + 0.5 * torch.sin(13 * x + 7 * torch.sin(9 * y)))[..., None]
        a, b = torch.tensor([0.85, 0.80, 0.68], dtype=D64), torch.tensor([0.30, 0.40, 0.65], dtype=D64)
        return (a * (1 - d) + b * d) * (0.75 + 0.25 * g)
    if kind == 1:                                           # zemin
        d = ((torch.floor(x * 0.9) + torch.floor(z * 0.9)) % 2)[..., None]
        g = (0.5 + 0.5 * torch.sin(17 * z + 11 * torch.sin(5 * x)))[..., None]
        a, b = torch.tensor([0.55, 0.45, 0.30], dtype=D64), torch.tensor([0.20, 0.30, 0.25], dtype=D64)
        return (a * (1 - d) + b * d) * (0.7 + 0.3 * g)
    if kind == 2:                                           # büyük küre: çizgili turuncu
        g = (0.5 + 0.5 * torch.sin(18 * y + 6 * torch.sin(7 * x + 3 * z)))[..., None]
        return torch.tensor([0.90, 0.35, 0.20], dtype=D64) * (0.55 + 0.45 * g) + torch.tensor([0.0, 0.0, 0.15], dtype=D64) * (1 - g)
    g = (0.5 + 0.5 * torch.sin(21 * x) * torch.sin(19 * y + 4 * z))[..., None]     # küçük küre: benekli yeşil
    return torch.tensor([0.20, 0.80, 0.35], dtype=D64) * (0.5 + 0.5 * g) + torch.tensor([0.1, 0.0, 0.1], dtype=D64) * (1 - g)


KURELER = [(torch.tensor([0.0, 0.3, 4.0], dtype=D64), 0.9, 2), (torch.tensor([-1.3, 0.55, 3.0], dtype=D64), 0.45, 3)]
DUVAR_Z, ZEMIN_Y = 6.5, 1.0                                 # y aşağı: zemin kameranın altında
ISIK = torch.tensor([0.4, -0.7, -0.5], dtype=D64)
ISIK = ISIK / ISIK.norm()


def sahne_ciz(K, R, t, H, W):
    """Dönüş: rgb (H,W,3), derinlik Z_c (H,W). d_c = K^-1 p~ (d_cz = 1) olduğundan ışın parametresi s = Z_c."""
    pix = piksel_ayri(H, W)
    dc = pix @ torch.linalg.inv(K).T
    dw = dc @ R                                             # R^T d_c
    o = -R.T @ t                                            # kamera merkezi
    adaylar, nesne, normal = [], [], []
    s = (DUVAR_Z - o[2]) / dw[..., 2]
    adaylar.append(s); nesne.append(0); normal.append(torch.tensor([0.0, 0.0, -1.0], dtype=D64).expand(H, W, 3))
    s = (ZEMIN_Y - o[1]) / dw[..., 1]
    adaylar.append(s); nesne.append(1); normal.append(torch.tensor([0.0, -1.0, 0.0], dtype=D64).expand(H, W, 3))
    for c, r, kind in KURELER:
        oc = o - c
        a = (dw * dw).sum(-1)
        b = 2 * (dw * oc).sum(-1)
        cc = (oc * oc).sum() - r * r
        disc = b * b - 4 * a * cc
        sq = torch.sqrt(disc.clamp(min=0))
        s = (-b - sq) / (2 * a)
        s = torch.where(disc > 0, s, torch.full_like(s, float("inf")))
        adaylar.append(s); nesne.append(kind); normal.append(None)
    S = torch.stack(adaylar, 0)
    S = torch.where(S > 0.05, S, torch.full_like(S, float("inf")))
    en, idx = S.min(0)
    P = o + en[..., None] * dw
    rgb = torch.zeros(H, W, 3, dtype=D64)
    for j, kind in enumerate(nesne):
        m = idx == j
        if not m.any():
            continue
        p = P[m]
        if kind in (2, 3):
            c = KURELER[kind - 2][0]
            n = (p - c) / KURELER[kind - 2][1]
        else:
            n = normal[j][m]
        lamb = (-(n * ISIK).sum(-1)).clamp(min=0)[:, None]
        rgb[m] = (doku(p, kind) * (0.45 + 0.55 * lamb)).clamp(0, 1)
    return rgb, en


def psnr(a, b, maske=None):
    d = (a - b) ** 2
    if maske is not None:
        d = d[maske]
    return -10 * math.log10(d.mean().item())


# ================================================================ Gauss'ları hedef görüntüye çiz (Ders 0029'un mantığı)
def gauss_ciz(mu_w, sigma_w, renk, opak, K, R, t, H, W, parca=3072):
    """Piksel hizalı izotropik Gauss'lar (Σ = σ² I, dünya birimi) -> hedef kameraya izdüşüm (Ders 0028: Σ' = J W Σ W^T J^T)
    -> alfa (Ders 0029 alfa_hesapla) -> z'ye göre sırala -> önden arkaya birleştir (birlestir)."""
    mu = mu_w.reshape(-1, 3).to(DEV, torch.float32)
    sg = sigma_w.reshape(-1).to(DEV, torch.float32)
    Rg, tg = R.to(DEV, torch.float32), t.to(DEV, torch.float32)
    fx, fy, cx, cy = [float(v) for v in (K[0, 0], K[1, 1], K[0, 2], K[1, 2])]
    Xk = mu @ Rg.T + tg
    x, y, z = Xk[:, 0], Xk[:, 1], Xk[:, 2]
    ok = z > 0.2
    s2 = sg ** 2
    S11 = s2 * (fx ** 2 / z ** 2 + fx ** 2 * x ** 2 / z ** 4) + EPS_GENISLET
    S12 = s2 * (fx * fy * x * y / z ** 4)
    S22 = s2 * (fy ** 2 / z ** 2 + fy ** 2 * y ** 2 / z ** 4) + EPS_GENISLET
    det = S11 * S22 - S12 ** 2
    Kd = dict(mu=torch.stack([fx * x / z + cx, fy * y / z + cy], 1), A=S22 / det, B=-S12 / det, C=S11 / det,
              opak=opak.reshape(-1).to(DEV, torch.float32), renk=renk.reshape(-1, 3).to(DEV, torch.float32))
    Kd = {k: v[ok] for k, v in Kd.items()}
    Kd = sirala(Kd, z[ok])
    pix = piksel_ayri(H, W)[..., :2].reshape(-1, 2).to(DEV, torch.float32)
    cikis = []
    with torch.no_grad():
        for i in range(0, pix.shape[0], parca):
            C, _, _, _ = birlestir(alfa_hesapla(Kd, pix[i:i + parca]), Kd["renk"])
            cikis.append(C)
    return torch.cat(cikis).reshape(H, W, 3).to("cpu", D64).clamp(0, 1)


def gauss_kur(z, rgb, K, R, t, H, W, kappa=KAPPA, opak=OPAK):
    """Her piksele bir Gauss: μ = o + z d (geri izdüşürme), σ = κ z / f (kaynak görünümde ~κ piksel), renk = piksel rengi."""
    mu = geri_izdusur(z, K, R, t, H, W)
    sigma = kappa * z / float(K[0, 0])
    return mu, sigma, rgb, torch.full((H * W,), opak)


# ================================================================ kurulum
H = W = 96
K = K_kur(96.0, 96.0, 48.0, 48.0)
K = torch.tensor(K, dtype=D64)
R0, t0 = torch.eye(3, dtype=D64), torch.zeros(3, dtype=D64)
C1 = torch.tensor([0.5, 0.0, 0.0], dtype=D64)
R1 = rot_y(8.0)
t1 = -R1 @ C1
img0, z0 = sahne_ciz(K, R0, t0, H, W)
img1, z1 = sahne_ciz(K, R1, t1, H, W)
print(f"cihaz: {DEV.type}; torch {torch.__version__}; sahne: sentetik (2 küre, zemin, duvar), {H}x{W}")
print(f"K =\n{K.numpy()}")
print(f"görünüm 0: R = I, t = 0;  görünüm 1: R = rot_y(8°), kamera merkezi C1 = {C1.tolist()}, t1 = -R1 C1 = {np.round(t1.numpy(), 6).tolist()}")
print(f"derinlik aralığı görünüm 0: [{z0.min().item():.4f}, {z0.max().item():.4f}]; görünüm 1: [{z1.min().item():.4f}, {z1.max().item():.4f}]")

# ================================================================ 1. elle örnek
print("\n=== 1. Elle örnek: tek piksel (u, v) = (72, 36), Z_c = 4 ===")
p = torch.tensor([72.0, 36.0, 1.0], dtype=D64)
Kinv = torch.linalg.inv(K)
d_c = Kinv @ p
print(f"K^-1 p~ = {d_c.numpy()}   (d_cz = 1)")
Xc = 4.0 * d_c
print(f"X_c = Z K^-1 p~ = {Xc.numpy()}")
Xw = R0.T @ (Xc - t0)
print(f"X_w = R0^T (X_c - t0) = {Xw.numpy()}   (görünüm 0 = dünya)")
uv0, zz0 = izdusur(Xw, K, R0, t0)
print(f"görünüm 0'a yeniden izdüşüm: (u, v) = {uv0.numpy()}, Z_c = {zz0.item():.6f}; hata = {(uv0 - p[:2]).norm().item():.3e} piksel")
Xc1 = R1 @ (Xw - C1)
print(f"X_c1 = R1 (X_w - C1) = {Xc1.numpy()}")
uv1, zz1 = izdusur(Xw, K, R1, t1)
print(f"görünüm 1'e izdüşüm: (u', v') = {uv1.numpy()}, Z_c' = {zz1.item():.6f}")
print(f"ışın uzunluğu |X_c| = {Xc.norm().item():.6f} ; Z_c = 4 ; oran |d_c| = {d_c.norm().item():.6f} (ışın uzunluğu = Z_c |d_c|)")
for s in (1.0, 2.0, 0.5):
    Xw_s = R0.T @ (s * Xc - t0)
    uvs, _ = izdusur(Xw_s, K, R1, s * t1)
    print(f"ölçek belirsizliği s = {s}: derinlik s*4, t1 -> s*t1 ; görünüm 1 pikseli = {uvs.numpy()} (s = 1 ile fark {(uvs - uv1).norm().item():.3e})")
Xw_yanlis = R0.T @ (2 * Xc - t0)
uvy, _ = izdusur(Xw_yanlis, K, R1, t1)
print(f"yalnız derinlik 2 katı (t1 aynı): görünüm 1 pikseli = {uvy.numpy()} ; kayma {(uvy - uv1).norm().item():.4f} piksel")

# ================================================================ 2. bütün görüntü
print("\n=== 2. Bütün görüntü: yeniden izdüşüm ve tutarlılık ===")
Xw0 = geri_izdusur(z0, K, R0, t0, H, W)
uv_geri, z_geri = izdusur(Xw0, K, R0, t0)
hata0 = (uv_geri - piksel_ayri(H, W)[..., :2]).norm(dim=-1)
print(f"float64: görünüm 0 yeniden izdüşüm hatası: en büyük {hata0.max().item():.3e}, ortalama {hata0.mean().item():.3e} piksel; derinlik farkı en büyük {(z_geri - z0).abs().max().item():.3e}")
K32, Xw32 = K.float(), Xw0.float()
uv32, _ = izdusur(Xw32, K32, R0.float(), t0.float())
h32 = (uv32 - piksel_ayri(H, W)[..., :2].float()).norm(dim=-1)
print(f"float32: en büyük {h32.max().item():.3e}, ortalama {h32.mean().item():.3e} piksel")
# yöntem: geri izdüşürme tek görünümde kanıt vermez
ray_len = z0 * (piksel_ayri(H, W) @ Kinv.T).norm(dim=-1)
X_yanlis_a = geri_izdusur(ray_len, K, R0, t0, H, W)           # hata: ışın uzunluğunu Z_c sanmak
uv_a, _ = izdusur(X_yanlis_a, K, R0, t0)
print(f"HATA A (ışın uzunluğunu Z_c sanmak): görünüm 0 yeniden izdüşüm hatası en büyük {(uv_a - piksel_ayri(H, W)[..., :2]).norm(dim=-1).max().item():.3e} (kanıt vermez);"
      f" 3B nokta hatası ortalama {(X_yanlis_a - Xw0).norm(dim=-1).mean().item():.4f} birim")
uv_a1, _ = izdusur(X_yanlis_a, K, R1, t1)
uv_d1, _ = izdusur(Xw0, K, R1, t1)
print(f"             görünüm 1'de piksel kayması ortalama {(uv_a1 - uv_d1).norm(dim=-1).mean().item():.3f}, en büyük {(uv_a1 - uv_d1).norm(dim=-1).max().item():.3f} piksel")
Xw1_dogru = geri_izdusur(z1, K, R1, t1, H, W)
Xw1_yanlis = ((z1[..., None] * (piksel_ayri(H, W) @ Kinv.T)) - t1) @ R1.T
print(f"HATA B (R^T yerine R): görünüm 1 noktaları için 3B nokta hatası ortalama {(Xw1_yanlis - Xw1_dogru).norm(dim=-1).mean().item():.4f} birim (R = I olan görünüm 0'da fark çıkmaz)")

# çapraz görünüm tutarlılığı: görünüm 0 noktası görünüm 1'de, derinlik haritasıyla karşılaştır
def capraz_maske(Xw_a, K, Rb, tb, zb, tol=0.02):
    """Xw_a (H,W,3) noktalarını görünüm b'ye izdüş; b'nin derinliğiyle uyuşuyorsa 'görünür' say."""
    uv, zz = izdusur(Xw_a, K, Rb, tb)
    ui, vi = torch.floor(uv[..., 0]).long(), torch.floor(uv[..., 1]).long()
    icinde = (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H) & (zz > 0)
    zb_ornek = zb[vi.clamp(0, H - 1), ui.clamp(0, W - 1)]
    uyum = icinde & ((zz - zb_ornek).abs() / zz < tol)
    return uyum, icinde


M0, ic0 = capraz_maske(Xw0, K, R1, t1, z1)
Xw1 = geri_izdusur(z1, K, R1, t1, H, W)
M1, ic1 = capraz_maske(Xw1, K, R0, t0, z0)
print(f"görünüm 0 pikselleri: görünüm 1 içinde {ic0.float().mean().item()*100:.2f} %, derinlikle tutarlı (görünür) {M0.float().mean().item()*100:.2f} %, örtülü {(ic0 & ~M0).float().mean().item()*100:.2f} %")
print(f"görünüm 1 pikselleri: görünüm 0 içinde {ic1.float().mean().item()*100:.2f} %, derinlikle tutarlı {M1.float().mean().item()*100:.2f} %")

# ================================================================ 3. yeniden görüntüleme
print("\n=== 3. Geri izdüşürülmüş Gauss'lardan yeniden görüntüleme (N = 9216) ===")
mu, sg, rg, op = gauss_kur(z0, img0.reshape(-1, 3), K, R0, t0, H, W)
print(f"Gauss başına: μ (3), σ (1, izotropik), renk (3), opaklık (1); σ = 0,5 Z/f ; kaynak görünümde Z=2: σ = {0.5*2/96:.5f} birim = {0.5:.2f} piksel")
r0 = gauss_ciz(mu, sg, rg, op, K, R0, t0, H, W)
print(f"kaynak görünüm 0 yeniden çizim PSNR = {psnr(r0, img0):.2f} dB")
r1 = gauss_ciz(mu, sg, rg, op, K, R1, t1, H, W)
print(f"yeni görünüm 1: PSNR (hepsi) = {psnr(r1, img1):.2f} dB; PSNR (görünüm 0'da da görülen {M1.float().mean().item()*100:.1f} % piksel) = {psnr(r1, img1, M1):.2f} dB; örtüşmesiz bölge = {psnr(r1, img1, ~M1):.2f} dB")
print(f"hiçbir şey çizmemek (siyah) PSNR = {psnr(torch.zeros_like(img1), img1):.2f} dB (taban)")
gur = torch.Generator().manual_seed(0)
print("derinlik gürültüsü (çarpımsal: z (1 + σ_r ε), ε ~ N(0,1)); yeni görünüm 1 PSNR (görünür piksellerde):")
gur_png = {}
for sr in (0.0, 0.01, 0.03, 0.10):
    eps = torch.randn(H, W, generator=gur, dtype=D64)
    zg = z0 * (1 + sr * eps)
    mug, sgg, _, _ = gauss_kur(zg, img0.reshape(-1, 3), K, R0, t0, H, W)
    rg1 = gauss_ciz(mug, sgg, rg, op, K, R1, t1, H, W)
    gur_png[sr] = rg1
    uvg, _ = izdusur(geri_izdusur(zg, K, R0, t0, H, W), K, R1, t1)
    kay_px = (uvg - uv_d1).norm(dim=-1)[M0].mean().item()
    print(f"  σ_r = {sr:.2f}: PSNR = {psnr(rg1, img1, M1):.2f} dB; görünüm 1'de ortalama piksel kayması = {kay_px:.3f}")
print("ölçek: yalnız derinlik s kat (t1 aynı) ve derinlik + t1 birlikte s kat:")
for s in (1.1, 2.0):
    mus, sgs, _, _ = gauss_kur(z0 * s, img0.reshape(-1, 3), K, R0, t0, H, W)
    ra = gauss_ciz(mus, sgs, rg, op, K, R1, t1, H, W)
    rb = gauss_ciz(mus, sgs, rg, op, K, R1, t1 * s, H, W)
    print(f"  s = {s}: yalnız derinlik: PSNR = {psnr(ra, img1, M1):.2f} dB;  derinlik ve t1 birlikte: s = 1 sonucuyla en büyük piksel farkı = {(rb - r1).abs().max().item():.2e}")

# ================================================================ 4. düzlem süpürme maliyet hacmi (MVSplat)
print("\n=== 4. Düzlem süpürme maliyet hacmi (MVSplat (2)-(6), öğrenmesiz) ===")
print("elle örnek (6): D = 3, G = (2; 4; 6); softmax derinlik V = softmax(Ĉ) G")
for ad, Cv in (("tek tepe", [1.0, 3.0, 1.0]), ("çift tepe", [3.0, 0.0, 3.0])):
    Cv = torch.tensor(Cv, dtype=D64)
    pr_ = torch.softmax(Cv, 0)
    V_ = (pr_ * torch.tensor([2.0, 4.0, 6.0], dtype=D64)).sum()
    print(f"  {ad}: Ĉ = {Cv.tolist()}, softmax = {pr_.numpy().round(6).tolist()}, V = {V_.item():.6f}, en büyük olasılık = {pr_.max().item():.6f}")
D = 64
ZN, ZF = 1.5, 8.0
inv = torch.linspace(1 / ZN, 1 / ZF, D, dtype=D64)           # ters derinlikte eşit aralık
G = 1.0 / inv                                                  # G = [d_1, ..., d_D]
print(f"D = {D}; ters derinlikte eşit aralıklı adaylar: d_1 = {G[0]:.4f} ... d_D = {G[-1]:.4f}; ilk üç aralık: {(G[1:4] - G[:3]).numpy().round(4).tolist()}; son üç: {(G[-3:] - G[-4:-1]).numpy().round(4).tolist()}")


def yama_ozellik(img):
    """YAMA x YAMA x 3 boyutlu yama; her piksel için ortalaması çıkarılmış, birim sapmalı (kaba ZNCC özniteliği)."""
    x = img.permute(2, 0, 1)[None].float()
    k = YAMA // 2
    p = F.unfold(F.pad(x, (k, k, k, k), mode="replicate"), YAMA)    # (1, 3 YAMA^2, H*W)
    p = p - p.mean(1, keepdim=True)
    p = p / (p.std(1, keepdim=True, unbiased=False) + 1e-3)
    return p.reshape(1, 3 * YAMA * YAMA, H, W)


F0, F1 = yama_ozellik(img0).to(DEV), yama_ozellik(img1).to(DEV)
Cc = F0.shape[1]
cost = torch.zeros(D, H, W, device=DEV)
for m in range(D):
    Xm = geri_izdusur(torch.full((H, W), G[m].item(), dtype=D64), K, R0, t0, H, W)
    uvm, _ = izdusur(Xm, K, R1, t1)
    grid = torch.stack([uvm[..., 0] / W * 2 - 1, uvm[..., 1] / H * 2 - 1], -1)[None].float().to(DEV)
    Fw = F.grid_sample(F1, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    cost[m] = (F0 * Fw).sum(1)[0] / math.sqrt(Cc)             # (3): F^i . F^{j->i}_{d_m} / sqrt(C)
print(f"maliyet hacmi (D, H, W) = {tuple(cost.shape)}; değer aralığı [{cost.min().item():.3f}, {cost.max().item():.3f}]; en büyük olası (özdeş yama) = sqrt(C) = {math.sqrt(Cc):.3f}")
Gd = G.float().to(DEV)
z0g = z0.float().to(DEV)
M0g = M0.to(DEV)
konum = (z0g[None] - Gd[:, None, None]).abs().argmin(0)          # GT derinliğe en yakın aday indeksi
print(f"GT derinliğe en yakın adayda ortalama maliyet = {cost.gather(0, konum[None])[0][M0g].mean().item():.3f} ; bütün adaylarda ortalama = {cost.mean().item():.3f}")


def derinlik_olc(zhat, ad):
    rel = ((zhat - z0g).abs() / z0g)
    bagil = rel[M0g].mean().item() * 100
    kp = (rel[M0g] < 0.05).float().mean().item() * 100
    med = rel[M0g].median().item() * 100
    print(f"  {ad:<26}: görünür piksellerde bağıl hata ortalama = {bagil:.2f} %, ortanca = {med:.2f} %, hata < 5 % olan piksel = {kp:.1f} %")
    return bagil


z_arg = Gd[cost.argmax(0)]
derinlik_olc(z_arg, "argmax")
sonuc = {}
for tau in (1.0, 4.0, 16.0):
    pr = torch.softmax(tau * cost, 0)
    zs = (pr * Gd[:, None, None]).sum(0)                                   # (6): V = softmax(C) G
    derinlik_olc(zs, f"softmax, sıcaklık {tau:g}")
    sonuc[tau] = (pr, zs)
TAU = 16.0
pr, z_soft = sonuc[TAU]
guven = pr.max(0).values
print(f"seçilen sıcaklık {TAU:g} (öğrenilmiş ağ yerine: maliyeti keskinleştirir); en büyük softmax olasılığı: görünür pikseller {guven[M0g].mean().item():.3f}, örtülü pikseller {guven[~M0g].mean().item():.3f}")
sin = [0.0, 3.5, 6.4, 99.0]                                    # duvar Z = 6,5 sabit olduğundan sabit sınırlar
print("derinlik üçlülerine göre bağıl derinlik hatası (görünür pikseller); kuram: 1 piksel disparite hatası için Δz = z² / (f B) (f B = 96 x 0,5 = 48):")
for i, ad in enumerate(("yakın", "orta", "duvar")):
    mq = M0g & (z0g > sin[i]) & (z0g <= sin[i + 1])
    rel = ((z_soft - z0g).abs() / z0g)[mq]
    zo = z0g[mq].mean().item()
    print(f"  {ad:<5} (Z ortalama {zo:.2f}): ortalama {rel.mean().item()*100:.2f} %, ortanca {rel.median().item()*100:.2f} %; kuram Δz/z = z/(fB) = {zo/48*100:.2f} % (1 piksel)")
zp = z_soft.double().cpu()
mu2, sg2, _, _ = gauss_kur(zp, img0.reshape(-1, 3), K, R0, t0, H, W)
r2 = gauss_ciz(mu2, sg2, rg, op, K, R1, t1, H, W)
print(f"öğrenmesiz iskelet: tahmin derinlikten Gauss -> yeni görünüm 1 PSNR (görünür pikseller) = {psnr(r2, img1, M1):.2f} dB; GT derinlikle (bölüm 3) {psnr(r1, img1, M1):.2f} dB")
print(f"maliyet hacmi bellek: D x H x W x 4 bayt = {D*H*W*4/2**20:.2f} MB; MVSplat 256x256 ({256//4}x{256//4} öznitelik, D=128) için D x H/4 x W/4 x 4 bayt = {128*64*64*4/2**20:.2f} MB")

# ================================================================ 5. pixelSplat: derinlik kovaları ve alfa = phi_z
print("\n=== 5. pixelSplat: derinlik kovaları ve alfa = phi_z ===")
zz4 = torch.arange(5, dtype=D64)
b4 = ((1 - zz4 / 4) * (1 / 2 - 1 / 6) + 1 / 6) ** -1
print(f"elle örnek: Z = 4, d_near = 2, d_far = 6: b_z (z = 0..4) = {b4.numpy().round(6).tolist()}")
lg4 = torch.log(torch.tensor([0.1, 0.6, 0.2, 0.1], dtype=D64)).requires_grad_(True)
phi4 = torch.softmax(lg4, 0)
alfa4 = phi4[1]                                                # örneklenen kova z = 1, alfa = phi_1
(-0.5 * alfa4).backward()                                      # varsayılan ∂L/∂alfa = -0,5
d4 = torch.tensor([0.25, -0.125, 1.0], dtype=D64)
print(f"  φ = {phi4.detach().numpy().round(6).tolist()}, z = 1: α = {alfa4.item():.6f}; μ (δ = 0, o = 0) = {(b4[1] * d4).numpy().round(6).tolist()}; δ = 0,1: {((b4[1] + 0.1) * d4).numpy().round(6).tolist()}")
print(f"  ∂L/∂α = -0,5 ise ∂L/∂l_k = g φ_z (δ_zk - φ_k) = {lg4.grad.numpy().round(6).tolist()} (toplam {lg4.grad.sum().item():.1e})")
ZK = 16
DN, DF = 1.5, 8.0
zi = torch.arange(0, ZK + 1, dtype=D64)
bz = (((1 - zi / ZK) * (1 / DN - 1 / DF) + 1 / DF)) ** -1
print(f"(6): b_z = ((1 - z/Z)(1/d_near - 1/d_far) + 1/d_far)^-1, Z = {ZK}, d_near = {DN}, d_far = {DF}")
print(f"  z = 0: {bz[0]:.4f} (= d_near);  z = Z: {bz[-1]:.4f} (= d_far)")
print("  z=0..4: " + ", ".join(f"{v:.4f}" for v in bz[:5].tolist()) + "; ardışık oran b_{z+1}/b_z ilk " + f"{(bz[1]/bz[0]).item():.4f}, son {(bz[-1]/bz[-2]).item():.4f}")
print(f"  ters derinlik adımı sabit: 1/b_z - 1/b_(z+1) = {(1/bz[0] - 1/bz[1]).item():.6f}; = (1/d_near - 1/d_far)/Z = {(1/DN - 1/DF)/ZK:.6f}")
bmerkez = 1.0 / (0.5 * (1 / bz[:-1] + 1 / bz[1:]))
FOK, BAZ, SIG = 96.0, 0.5, 1.5                                # odak (piksel), taban çizgisi, Gauss std (piksel)
XG = torch.arange(64, dtype=D64) + 0.5


def tek_gauss_goruntu(u0, alfa):
    return alfa * torch.exp(-0.5 * ((XG - u0) / SIG) ** 2)


def u_of(b):
    return FOK * BAZ / b                                       # 1B yeni görünümde kayma (piksel)


zdog = 9
u_hedef = u_of(bmerkez[zdog])
hedef = tek_gauss_goruntu(u_hedef, 1.0)
print(f"oyuncak: 1B yeni görünüm, kaymalar u(b) = f B / b; doğru kova z* = {zdog} (b = {bmerkez[zdog]:.4f}), kayma {u_hedef:.3f} piksel; Gauss std = {SIG} piksel")
print("  komşu kova kaymaları (piksel): " + ", ".join(f"{u_of(bmerkez[j]):.2f}" for j in range(ZK)))


def egit_olasilik(tohum, adim=600, lr=0.1):
    g = torch.Generator().manual_seed(tohum)
    lg = torch.zeros(ZK, dtype=D64, requires_grad=True)
    opt = torch.optim.Adam([lg], lr=lr)
    kayit = {}
    for a in range(adim + 1):
        phi = torch.softmax(lg, 0)
        if a in (0, 50, 100, 200, 400, 600):
            kayit[a] = (phi.detach().clone(), (phi.detach() ** 2).sum().item())
        z = torch.multinomial(phi.detach(), 1, generator=g).item()      # örnekleme türevlenemez
        alfa = phi[z]                                                    # (alfa = phi_z) tek yol: gradyan phi'ye akar
        img = tek_gauss_goruntu(u_of(bmerkez[z]).detach(), alfa)
        kay = ((img - hedef) ** 2).sum()
        opt.zero_grad()
        kay.backward()
        opt.step()
    return kayit


sonuc_p = [egit_olasilik(s) for s in range(5)]
print(f"alfa = phi_z ile eğitim (Adam lr 0,1; 600 adım; tek örnek/adım; 5 tohum): φ[z*] ve E[α] = Σ φ_z² ")
for a in (0, 50, 100, 200, 400, 600):
    pz = [r[a][0][zdog].item() for r in sonuc_p]
    ea = [r[a][1] for r in sonuc_p]
    print(f"  adım {a:>3}: φ[z*] ortalama {np.mean(pz):.3f} (en küçük {np.min(pz):.3f}, en büyük {np.max(pz):.3f}); E[α] ortalama {np.mean(ea):.3f}")
print("  son adımda en büyük olasılıklı kova: " + ", ".join(str(int(r[600][0].argmax())) for r in sonuc_p) + f" (doğru = {zdog})")

# nokta tahmini: derinlik skaler; uzak başlangıçta gradyan sönmüş
print("nokta tahmini (derinlik d tek sayı, alfa = 1): kayıp gradyanı ∂L/∂d, başlangıç kovasına göre")
for z_bas in (2, 5, 7, 8):
    d = bmerkez[z_bas].clone().requires_grad_(True)
    kay = ((tek_gauss_goruntu(u_of(d), 1.0) - hedef) ** 2).sum()
    kay.backward()
    print(f"  başlangıç kovası {z_bas:>2}: kayma farkı {abs(u_of(bmerkez[z_bas]) - u_hedef):6.2f} piksel; |∂L/∂d| = {abs(d.grad).item():.3e}")
for ad_opt, z_bas in (("SGD lr 0,01", 2), ("SGD lr 0,01", 7), ("Adam lr 0,05", 2), ("Adam lr 0,05", 7)):
    d = bmerkez[z_bas].clone().requires_grad_(True)
    opt = torch.optim.SGD([d], lr=0.01) if ad_opt.startswith("SGD") else torch.optim.Adam([d], lr=0.05)
    for a in range(600):
        kay = ((tek_gauss_goruntu(u_of(d), 1.0) - hedef) ** 2).sum()
        opt.zero_grad(); kay.backward(); opt.step()
    print(f"  {ad_opt}, 600 adım, başlangıç kovası {z_bas}: d = {d.item():.4f} (hedef {bmerkez[zdog]:.4f}); kayıp {kay.item():.4f}")

# ================================================================ 6. LRM triplane ve sayımlar
print("\n=== 6. LRM triplane ve sayımlar ===")
g = torch.Generator().manual_seed(1)
Ct, Rt = 4, 8
T = torch.randn(3, Ct, Rt, Rt, generator=g, dtype=D64)         # T_XY, T_YZ, T_XZ
pt = torch.tensor([0.30, -0.20, 0.55], dtype=D64)               # [-1,1]^3 içinde nokta
dizi = [(0, 1), (1, 2), (0, 2)]                                  # XY, YZ, XZ


def bilineer(Pl, a, b):
    """Pl (C,R,R); (a,b) in [-1,1]; align_corners=False: piksel merkezi (i+1/2)/R * 2 - 1 -> koordinat q = (a+1)/2 R - 1/2."""
    qx, qy = (a + 1) / 2 * Rt - 0.5, (b + 1) / 2 * Rt - 0.5
    x0, y0 = math.floor(qx), math.floor(qy)
    fx_, fy_ = qx - x0, qy - y0
    v = 0
    for dx, dy, w in ((0, 0, (1 - fx_) * (1 - fy_)), (1, 0, fx_ * (1 - fy_)), (0, 1, (1 - fx_) * fy_), (1, 1, fx_ * fy_)):
        xi, yi = x0 + dx, y0 + dy
        if 0 <= xi < Rt and 0 <= yi < Rt:
            v = v + w * Pl[:, yi, xi]
    return v


el = [bilineer(T[i], pt[a].item(), pt[b].item()) for i, (a, b) in enumerate(dizi)]
gs = []
for i, (a, b) in enumerate(dizi):
    gr = torch.tensor([[[[pt[a].item(), pt[b].item()]]]], dtype=D64)
    gs.append(F.grid_sample(T[i][None], gr, mode="bilinear", padding_mode="zeros", align_corners=False)[0, :, 0, 0])
qx, qy = (pt[0].item() + 1) / 2 * Rt - 0.5, (pt[1].item() + 1) / 2 * Rt - 0.5
fx0, fy0 = qx - math.floor(qx), qy - math.floor(qy)
print(f"XY düzlemi: piksel koordinatı q = ({qx:.2f}, {qy:.2f}) -> hücre ({math.floor(qx)}, {math.floor(qy)}), kesir ({fx0:.2f}, {fy0:.2f}); dört ağırlık = "
      f"{(1-fx0)*(1-fy0):.4f}, {fx0*(1-fy0):.4f}, {(1-fx0)*fy0:.4f}, {fx0*fy0:.4f} (toplam {(1-fx0)*(1-fy0)+fx0*(1-fy0)+(1-fx0)*fy0+fx0*fy0:.1f})")
fark = max((e - s).abs().max().item() for e, s in zip(el, gs))
print(f"nokta p = {pt.tolist()}; üç düzleme izdüşüm: XY=({pt[0]:.2f},{pt[1]:.2f}), YZ=({pt[1]:.2f},{pt[2]:.2f}), XZ=({pt[0]:.2f},{pt[2]:.2f})")
print(f"elle iki doğrusal (bilinear) ile grid_sample farkı en büyük = {fark:.3e}")
print(f"  T_XY(p) = {el[0].numpy().round(5).tolist()}\n  T_YZ(p) = {el[1].numpy().round(5).tolist()}\n  T_XZ(p) = {el[2].numpy().round(5).tolist()}")
print(f"  toplam öznitelik (bu derste toplama; makale metni yalnız 'üçünü çıkarıp MLP'ye ver' der) = {(el[0] + el[1] + el[2]).numpy().round(5).tolist()}")
tok = 3 * 32 * 32
nlrm = 3 * 64 * 64 * 80
vox = 64 ** 3 * 80
print(f"LRM sayımları: başlangıç belirteci 3x32x32 = {tok}; son triplane 3x64x64x80 = {nlrm} sayı ({nlrm*2/2**20:.2f} MB, yarı duyarlık);")
print(f"  aynı çözünürlükte yoğun 64^3 x 80 hacim = {vox} sayı; oran {vox/nlrm:.1f}x (triplane O(R^2), hacim O(R^3))")
print(f"  384^3 sorgu noktası = {384**3}; ışın başına 128 örnek, 128x128 görüntü = {128*128*128} örnek/görüntü")
n_px = 2 * 256 * 256
print(f"piksel hizalı Gauss sayısı (2 görünüm, 256x256): MVSplat (piksel başına 1) = {n_px}; pixelSplat (piksel başına 3) = {3*n_px}")
print(f"  makale Şekil 1: 131K ve 393K (elle sayım ile uyumlu); parametre 12,0 M ve 125,1 M; encoder süresi 0,043 s ve 0,102 s (metin); PSNR 26,39 ve 25,89 (Tablo 1)")
print(f"  tam 3DGS biçimi (Ders 28): 3 + 3 + 4 + 1 + 48 = 59 kayan nokta/Gauss; {n_px} Gauss için {n_px*59*4/2**20:.2f} MB (float32)")
print(f"  bu derste: 3 + 1 + 3 + 1 = 8 sayı/Gauss, {H*W} Gauss")

# ================================================================ şekiller
fig, ax = plt.subplots(2, 4, figsize=(15, 7.4))
gos = lambda a: a.clamp(0, 1).numpy()
ax[0, 0].imshow(gos(img0)); ax[0, 0].set_title("görünüm 0 (girdi)")
ax[0, 1].imshow(z0.numpy(), cmap="viridis"); ax[0, 1].set_title("derinlik Z_c (GT)")
ax[0, 2].imshow(gos(img1)); ax[0, 2].set_title("görünüm 1 (hedef)")
ax[0, 3].imshow(M1.numpy(), cmap="gray"); ax[0, 3].set_title("görünüm 0'da da görülen")
ax[1, 0].imshow(gos(r1)); ax[1, 0].set_title(f"GT derinlik -> Gauss\nPSNR {psnr(r1, img1, M1):.2f} dB")
ax[1, 1].imshow(z_soft.cpu().numpy(), cmap="viridis", vmin=z0.min().item(), vmax=z0.max().item()); ax[1, 1].set_title("düzlem süpürme derinliği")
ax[1, 2].imshow(gos(r2)); ax[1, 2].set_title(f"tahmin derinlik -> Gauss\nPSNR {psnr(r2, img1, M1):.2f} dB")
ax[1, 3].imshow(((z_soft.cpu() - z0.float()).abs() / z0.float()).numpy(), cmap="magma", vmin=0, vmax=0.2); ax[1, 3].set_title("bağıl derinlik hatası (0..0,2)")
for a in ax.ravel():
    a.axis("off")
plt.tight_layout()
plt.savefig(CIKTI / "0030_goruntuler.png", dpi=110)
plt.close()

fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for (v, u, ad) in ((70, 48, "küre"), (88, 20, "zemin"), (20, 80, "duvar")):
    ax[0].plot(G.numpy(), cost[:, v, u].cpu().numpy(), label=f"{ad} ({u},{v}), Z={z0[v, u]:.2f}")
    ax[0].axvline(z0[v, u].item(), color="gray", lw=0.5, ls=":")
ax[0].set_xlabel("derinlik adayı d"); ax[0].set_ylabel("maliyet C_d"); ax[0].set_title("üç pikselde maliyet profili"); ax[0].legend(fontsize=8)
for a in (0, 100, 200, 600):
    ax[1].plot(np.arange(ZK), np.mean([r[a][0].numpy() for r in sonuc_p], 0), marker="o", ms=3, label=f"adım {a}")
ax[1].axvline(zdog, color="gray", ls=":"); ax[1].set_xlabel("kova z"); ax[1].set_ylabel("φ_z (5 tohum ortalaması)"); ax[1].set_title("alfa = φ_z ile olasılık yakınsar"); ax[1].legend(fontsize=8)
ax[2].plot(np.arange(ZK), [u_of(bmerkez[j]).item() for j in range(ZK)], marker="o", ms=3)
ax[2].axhline(u_hedef.item(), color="gray", ls=":"); ax[2].set_xlabel("kova z"); ax[2].set_ylabel("yeni görünümde kayma (piksel)"); ax[2].set_title("kova -> kayma u = f B / b")
plt.tight_layout()
plt.savefig(CIKTI / "0030_egri.png", dpi=110)
plt.close()
if DEV.type == "cuda":
    print(f"\ntepe GPU belleği: {torch.cuda.max_memory_allocated()/2**20:.1f} MB")
print(f"toplam süre {time.time() - T0:.0f} sn")
