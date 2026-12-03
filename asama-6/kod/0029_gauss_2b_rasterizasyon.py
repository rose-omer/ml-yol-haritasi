"""Ders 0029 — Proje: sıfırdan 2B Gaussian rasterizasyonu (PyTorch, türevlenebilir).

Bölümler:
  1. Elle örnek: 2x2 kovaryans, tersi (konik), piksel ağırlığı, önden arkaya birleştirme. Ders 0028'in `konik` işleviyle çapraz denetim.
  2. Geri geçiş: autograd = sayısal (merkezi fark) = çözümsel (dα/dμ = α Σ'^-1 d ve dC/dα_i) ; piksel parçaları = bütün görüntü.
  3. Bellek: piksel parçası boyutuna göre tepe GPU belleği.
  4. Parametre grubuna göre öğrenme oranı (tek oran ile karşılaştırma).
  5. Gauss sayısı 500 / 2000 / 8000 ve yoğunluk denetimli koşu: PSNR tablosu, eğri ve görüntüler.
Hedef: Aşama 4 örnek görüntüsü fruits.jpg (ortadan 480x480 kes, 128x128'e küçült). Gerçek fotoğraf; sentetik değil.
Çalıştırma:
  python araclar/gpu_calistir.py asama-5/.venv-gpu/Scripts/python.exe -X utf8 asama-6/kod/0029_gauss_2b_rasterizasyon.py > asama-6/kod/cikti/0029_cikti.txt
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
from PIL import Image

KOK = Path(__file__).resolve().parent
CIKTI = KOK / "cikti"
CIKTI.mkdir(exist_ok=True)
sys.stdout.reconfigure(encoding="utf-8")
np.set_printoptions(precision=6, suppress=True, linewidth=120)
T0 = time.time()
DEV = torch.device("cuda" if torch.cuda.is_available() and os.environ.get("GAUSS_CPU") != "1" else "cpu")
HIZLI = os.environ.get("GAUSS_HIZLI") == "1"          # yalnız geliştirme: kısa koşu
TOHUM = 0
EPS_GENISLET = 0.3                                    # Ders 0028: Σ' + 0,3 I (makale metninde yok; 0028'de açıklandı)
ALFA_ESIK = 1.0 / 255.0
ALFA_USTU = 0.99


def ders0028_konik():
    """0028_gauss_izdusum.py dosyasından yalnız `konik` işlevini alır (dosya gövdesi çalıştırılmaz)."""
    yol = KOK / "0028_gauss_izdusum.py"
    agac = ast.parse(yol.read_text(encoding="utf-8"))
    agac.body = [n for n in agac.body if isinstance(n, ast.FunctionDef) and n.name == "konik"]
    ad = {}
    exec(compile(agac, str(yol), "exec"), ad)
    return ad["konik"]


konik_0028 = ders0028_konik()


# ================================================================ çekirdek: kısıt, kovaryans, konik, birleştirme
def kisitla(P):
    """Ham parametreler -> geçerli nicelikler. s = exp, o = sigmoid, renk = sigmoid, Σ = R S S^T R^T (2x2)."""
    s2 = torch.exp(2 * P["log_s"])                       # (N,2)  s^2
    c, sn = torch.cos(P["theta"]), torch.sin(P["theta"])
    a = c * c * s2[:, 0] + sn * sn * s2[:, 1] + EPS_GENISLET    # Σ11
    b = c * sn * (s2[:, 0] - s2[:, 1])                          # Σ12
    d = sn * sn * s2[:, 0] + c * c * s2[:, 1] + EPS_GENISLET    # Σ22
    det = a * d - b * b
    return dict(mu=P["mu"], S11=a, S12=b, S22=d, det=det,
                A=d / det, B=-b / det, C=a / det,                 # Σ^-1 = [[A,B],[B,C]]
                opak=torch.sigmoid(P["opak"]), renk=torch.sigmoid(P["renk"]))


def alfa_hesapla(K, px):
    """K: (N) Gauss, px: (P,2) piksel merkezleri -> α (N,P) = o exp(-q/2), q = d^T Σ^-1 d."""
    dx = px[None, :, 0] - K["mu"][:, 0:1]
    dy = px[None, :, 1] - K["mu"][:, 1:2]
    q = K["A"][:, None] * dx * dx + 2 * K["B"][:, None] * dx * dy + K["C"][:, None] * dy * dy
    return K["opak"][:, None] * torch.exp(-0.5 * q)


def birlestir(alfa, renk, bg=0.0):
    """alfa (N,P) önden arkaya sıralı; renk (N,3). Ĉ = Σ T_i α_i c_i + T_N+1 bg  (makale (3)).
    T_i = Π_{j<i}(1-α_j) = exp(Σ_{j<i} log(1-α_j)); α <= 0,99 olduğundan log sonlu."""
    alfa = alfa.clamp(max=ALFA_USTU)
    alfa = alfa * (alfa >= ALFA_ESIK)
    ls = torch.log1p(-alfa)
    T = torch.exp(torch.cumsum(ls, 0) - ls)              # dışlayıcı kümülatif toplam
    w = T * alfa
    Tson = torch.exp(ls.sum(0))
    return w.T @ renk + Tson[:, None] * bg, Tson, T, w


def sirala(K, z):
    idx = torch.argsort(z)
    return {k: v[idx] for k, v in K.items()}


def piksel_izgara(H, W, dev, dtype=torch.float32):
    ys, xs = torch.meshgrid(torch.arange(H, device=dev, dtype=dtype) + 0.5, torch.arange(W, device=dev, dtype=dtype) + 0.5, indexing="ij")
    return torch.stack([xs.reshape(-1), ys.reshape(-1)], 1)      # (H*W, 2), satır öncelikli


def goruntule(P, z, px, parca):
    """Bütün görüntü, piksel parçalarıyla, gradyansız. Dönüş (H*W, 3)."""
    with torch.no_grad():
        K = sirala(kisitla(P), z)
        cikis = []
        for i in range(0, px.shape[0], parca):
            C, _, _, _ = birlestir(alfa_hesapla(K, px[i:i + parca]), K["renk"])
            cikis.append(C)
        return torch.cat(cikis)


def kayip_parca_geri(P, z, px, hedef, parca):
    """Bütün görüntünün L1 kaybı; her piksel parçası için ayrı ileri+geri (bellek = parça boyutu). Gradyanlar P'de birikir."""
    K = sirala(kisitla(P), z)
    n = px.shape[0] * 3
    toplam = 0.0
    parcalar = list(range(0, px.shape[0], parca))
    for j, i in enumerate(parcalar):
        C, _, _, _ = birlestir(alfa_hesapla(K, px[i:i + parca]), K["renk"])
        l = (C - hedef[i:i + parca]).abs().sum() / n
        l.backward(retain_graph=(j < len(parcalar) - 1))
        toplam += l.item()
        del l, C                                              # parça grafiği bir sonraki parçadan önce serbest kalsın
    return toplam


def psnr(a, b):
    return -10 * math.log10(((a - b) ** 2).mean().item())


# ================================================================ hedef görüntü
yol_img = KOK.parent.parent / "asama-4" / "veri" / "opencv" / "fruits.jpg"
im = Image.open(yol_img).convert("RGB")
w0, h0 = im.size
sol = (w0 - 480) // 2
im = im.crop((sol, 0, sol + 480, 480)).resize((128, 128), Image.LANCZOS)
HEDEF_NP = np.asarray(im, dtype=np.float32) / 255.0
H = W = 128
HEDEF = torch.tensor(HEDEF_NP, device=DEV).reshape(-1, 3)
PX = piksel_izgara(H, W, DEV)
print(f"cihaz: {DEV}; torch {torch.__version__}; hedef: {yol_img.name} {w0}x{h0} -> orta 480x480 -> {H}x{W}; "
      f"piksel {H * W}; değer aralığı [{HEDEF_NP.min():.3f}, {HEDEF_NP.max():.3f}]; ortalama RGB = {HEDEF_NP.reshape(-1, 3).mean(0)}")

# ================================================================ 1. Elle örnek
print("\n=== 1. Bir Gauss, bir piksel: Σ, konik, G, α ===")
th = math.radians(30.0)
P1 = dict(mu=torch.tensor([[10.0, 8.0]], dtype=torch.float64), log_s=torch.log(torch.tensor([[4.0, 2.0]], dtype=torch.float64)),
          theta=torch.tensor([th], dtype=torch.float64), renk=torch.tensor([[2.0, -1.0, -1.0]], dtype=torch.float64),
          opak=torch.logit(torch.tensor([0.8], dtype=torch.float64)))
K1 = kisitla(P1)
print(f"μ = (10, 8); s = (4, 2); θ = 30 derece; o = 0.8; cos θ = {math.cos(th):.6f}, sin θ = {math.sin(th):.6f}")
print(f"Σ (0,3 öncesi): Σ11 = 16 c² + 4 s² = {16 * math.cos(th) ** 2 + 4 * math.sin(th) ** 2:.6f}; Σ22 = 16 s² + 4 c² = {16 * math.sin(th) ** 2 + 4 * math.cos(th) ** 2:.6f}; "
      f"Σ12 = (16 - 4) c s = {12 * math.cos(th) * math.sin(th):.6f}")
print(f"Σ (+0,3 I): Σ11 = {K1['S11'].item():.6f}, Σ12 = {K1['S12'].item():.6f}, Σ22 = {K1['S22'].item():.6f}; det = {K1['det'].item():.6f}")
print(f"konik: A = Σ22/det = {K1['A'].item():.6f}, B = -Σ12/det = {K1['B'].item():.6f}, C = Σ11/det = {K1['C'].item():.6f}")
S2n = np.array([[K1['S11'].item(), K1['S12'].item()], [K1['S12'].item(), K1['S22'].item()]])
a0, b0, c0, det0 = konik_0028(S2n)
print(f"Ders 0028 `konik` ile fark: max |Δ| = {max(abs(a0 - K1['A'].item()), abs(b0 - K1['B'].item()), abs(c0 - K1['C'].item()), abs(det0 - K1['det'].item())):.2e}")
print(f"Σ^-1 Σ = I denetimi: max |Σ^-1 Σ - I| = {np.abs(np.linalg.inv(S2n) @ S2n - np.eye(2)).max():.2e}; "
      f"Σ^-1 ile fark = {np.abs(np.linalg.inv(S2n) - np.array([[a0, b0], [b0, c0]])).max():.2e}")
ev = np.linalg.eigvalsh(S2n)
print(f"Σ öz değerleri = {ev}; 3σ yarıçapı = {3 * math.sqrt(ev[1]):.4f} piksel")
p = torch.tensor([[12.5, 9.5]], dtype=torch.float64)
dv = p[0] - K1["mu"][0]
qv = K1["A"] * dv[0] ** 2 + 2 * K1["B"] * dv[0] * dv[1] + K1["C"] * dv[1] ** 2
print(f"piksel merkezi p = (12.5, 9.5); d = {dv.tolist()}; "
      f"A dx² = {(K1['A'] * dv[0] ** 2).item():.6f}; 2 B dx dy = {(2 * K1['B'] * dv[0] * dv[1]).item():.6f}; C dy² = {(K1['C'] * dv[1] ** 2).item():.6f}")
print(f"q = {qv.item():.6f}; G = exp(-q/2) = {math.exp(-0.5 * qv.item()):.6f}; α = 0.8 G = {alfa_hesapla(K1, p).item():.6f}")
print(f"Mahalanobis: d^T Σ^-1 d (numpy) = {dv.numpy() @ np.linalg.inv(S2n) @ dv.numpy():.6f}")

# üç Gauss'u aynı piksele koy; sıra z ile
P3 = dict(mu=torch.tensor([[10.0, 8.0], [13.0, 10.0], [12.0, 9.0]], dtype=torch.float64),
          log_s=torch.log(torch.tensor([[4.0, 2.0], [3.0, 3.0], [5.0, 1.5]], dtype=torch.float64)),
          theta=torch.tensor([th, 0.0, math.radians(-20.0)], dtype=torch.float64),
          renk=torch.logit(torch.tensor([[0.9, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.9]], dtype=torch.float64)),
          opak=torch.logit(torch.tensor([0.8, 0.5, 0.6], dtype=torch.float64)))
z3 = torch.tensor([0.3, 0.1, 0.7], dtype=torch.float64)       # sıra: Gauss 2 (z = 0,1), Gauss 1 (0,3), Gauss 3 (0,7)
K3 = kisitla(P3)
al3 = alfa_hesapla(K3, p)[:, 0]
print(f"\nüç Gauss; z = {z3.tolist()} -> önden arkaya sıra (argsort z) = {(torch.argsort(z3) + 1).tolist()} (1 tabanlı)")
for i in range(3):
    dd = p[0] - K3["mu"][i]
    qq = K3["A"][i] * dd[0] ** 2 + 2 * K3["B"][i] * dd[0] * dd[1] + K3["C"][i] * dd[1] ** 2
    print(f"  Gauss {i + 1}: Σ = [{K3['S11'][i].item():.4f}, {K3['S12'][i].item():.4f}, {K3['S22'][i].item():.4f}], det = {K3['det'][i].item():.4f}, "
          f"d = {dd.tolist()}, q = {qq.item():.6f}, o = {K3['opak'][i].item():.2f}, α = {al3[i].item():.6f}, c = {K3['renk'][i].numpy().round(2).tolist()}")
Ks = sirala(K3, z3)
Cc, Tson, Tt, ww = birlestir(alfa_hesapla(Ks, p), Ks["renk"])
print(f"sıralı α = {alfa_hesapla(Ks, p)[:, 0].numpy().round(6)}")
print(f"T = {Tt[:, 0].numpy().round(6)}; w = T α = {ww[:, 0].numpy().round(6)}; Σ w = {ww.sum().item():.6f}; T_son = {Tson.item():.6f}; 1 - T_son = {1 - Tson.item():.6f}")
print(f"Ĉ = {Cc[0].numpy().round(6)}")
Cel = np.zeros(3); Tel = 1.0
for i in range(3):
    a_i = alfa_hesapla(Ks, p)[i, 0].item()
    Cel += Tel * a_i * Ks["renk"][i].numpy()
    Tel *= 1 - a_i
print(f"döngüyle elle toplam = {Cel.round(6)}; fark = {np.abs(Cel - Cc[0].numpy()).max():.2e}")
print(f"z sırası yanlış (ters) olsaydı Ĉ = {birlestir(alfa_hesapla(sirala(K3, -z3), p), sirala(K3, -z3)['renk'])[0][0].numpy().round(6)}")
al_ek = alfa_hesapla(Ks, p)[:, 0].clone().requires_grad_(True)
Ce, _, _, _ = birlestir(al_ek[:, None], Ks["renk"])
dR = torch.autograd.grad(Ce[0, 0], al_ek)[0]
Tn_ = Tt[:, 0]; wn_ = ww[:, 0]; cR = Ks["renk"][:, 0]
dR_f = torch.stack([Tn_[i] * cR[i] - (wn_[i + 1:] * cR[i + 1:]).sum() / (1 - al_ek[i].detach()) for i in range(3)])
print(f"dĈ_R/dα_i (sıralı i = 1, 2, 3): autograd = {dR.numpy().round(6)}; formül T_i c_i - Σ_(j>i) w_j c_j / (1 - α_i) = {dR_f.numpy().round(6)}")
print(f"  i = 1: T c = {Tn_[0] * cR[0]:.6f}; Σ_(j>1) w_j c_j = {(wn_[1:] * cR[1:]).sum():.6f}; 1 - α_1 = {1 - al_ek[0].item():.6f}")

# hata gösterimleri (Sık yapılan hatalar bölümü)
B_yanlis = -K1["B"]
q_y = (K1["A"] * dv[0] ** 2 + 2 * B_yanlis * dv[0] * dv[1] + K1["C"] * dv[1] ** 2).item()
print(f"hata (konikte B işareti ters): q = {q_y:.6f}; α = {0.8 * math.exp(-0.5 * q_y):.6f} (doğru 0.616260)")
a_s = alfa_hesapla(Ks, p)[:, 0]
print(f"hata (T unutuldu): Ĉ = Σ α c = {(a_s[:, None] * Ks['renk']).sum(0).numpy().round(6)} (doğru {Cc[0].numpy().round(6)})")
a_bir = torch.tensor([1.0, 0.5], dtype=torch.float64)
ls_b = torch.log1p(-a_bir)
print(f"hata (α = 1, 0,99 kırpması yok): log(1-α) = {ls_b.numpy()}; T = exp(cumsum - log) = {torch.exp(torch.cumsum(ls_b, 0) - ls_b).numpy()}; "
      f"kırpmayla log(1-0.99) = {math.log(0.01):.6f}")

# Ders 0028 ile aynı sayısal örnek: α = (0,3; 0,5; 0,2) aynı pikselde, kırmızı/yeşil/mavi
Pt = dict(mu=torch.zeros(3, 2, dtype=torch.float64), log_s=torch.log(torch.full((3, 2), 1e3, dtype=torch.float64)),
          theta=torch.zeros(3, dtype=torch.float64),
          renk=torch.logit(torch.tensor([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=torch.float64).clamp(1e-12, 1 - 1e-12)),
          opak=torch.logit(torch.tensor([0.3, 0.5, 0.2], dtype=torch.float64)))
Kt = kisitla(Pt)
Ct, Tt_son, _, wt = birlestir(alfa_hesapla(Kt, torch.zeros(1, 2, dtype=torch.float64)), Kt["renk"])
print(f"Ders 0028 örneği (α = 0,3; 0,5; 0,2 üç büyük Gauss'ta): Ĉ = {Ct[0].numpy().round(6)} (beklenen 0.30, 0.35, 0.07); T_4 = {Tt_son.item():.4f} (beklenen 0.28)")

# ================================================================ 2. Geri geçiş denetimi
print("\n=== 2. Geri geçiş: autograd, sayısal fark, çözümsel formül ===")
gen = torch.Generator().manual_seed(TOHUM + 1)
NC, HC, WC = 6, 10, 10
PC = dict(mu=(torch.rand(NC, 2, generator=gen, dtype=torch.float64) * 10),
          log_s=torch.log(torch.rand(NC, 2, generator=gen, dtype=torch.float64) * 2 + 1.5),
          theta=torch.rand(NC, generator=gen, dtype=torch.float64) * math.pi,
          renk=torch.randn(NC, 3, generator=gen, dtype=torch.float64),
          opak=torch.randn(NC, generator=gen, dtype=torch.float64))
zC = torch.rand(NC, generator=gen, dtype=torch.float64)
hC = torch.rand(HC * WC, 3, generator=gen, dtype=torch.float64)
pxC = piksel_izgara(HC, WC, "cpu", torch.float64)


def kayip_tam(P, parca=HC * WC):
    K = sirala(kisitla(P), zC)
    toplam = 0.0
    for i in range(0, HC * WC, parca):
        C, _, _, _ = birlestir(alfa_hesapla(K, pxC[i:i + parca]), K["renk"])
        toplam = toplam + (C - hC[i:i + parca]).abs().sum() / (HC * WC * 3)
    return toplam


Pg = {k: v.clone().requires_grad_(True) for k, v in PC.items()}
L_tam = kayip_tam(Pg)
L_tam.backward()
print(f"{NC} Gauss, {HC}x{WC} piksel, float64; L1 = {L_tam.item():.8f}")
sec = 2                                                     # denetlenen Gauss
adlar = [("mu", 0, "μ_x"), ("mu", 1, "μ_y"), ("log_s", 0, "log s_1"), ("log_s", 1, "log s_2"), ("theta", None, "θ"),
         ("renk", 0, "renk R (ham)"), ("renk", 1, "renk G (ham)"), ("opak", None, "opaklık (ham)")]
print(f"Gauss {sec + 1}; merkezi fark h = 1e-6")
print(f"{'parametre':>14} {'autograd':>14} {'sayısal':>14} {'göreli fark':>12}")
enb = 0.0
for ad, j, etiket in adlar:
    def L_h(dh):
        Q = {k: v.clone() for k, v in PC.items()}
        if j is None:
            Q[ad][sec] += dh
        else:
            Q[ad][sec, j] += dh
        return kayip_tam(Q).item()
    h = 1e-6
    num = (L_h(h) - L_h(-h)) / (2 * h)
    ag = (Pg[ad].grad[sec] if j is None else Pg[ad].grad[sec, j]).item()
    gor = abs(ag - num) / max(abs(num), 1e-12)
    enb = max(enb, gor)
    print(f"{etiket:>14} {ag:14.8e} {num:14.8e} {gor:12.2e}")
print(f"en büyük göreli fark = {enb:.2e}")

# parça = bütün görüntü
Pg2 = {k: v.clone().requires_grad_(True) for k, v in PC.items()}
Kc = sirala(kisitla(Pg2), zC)
for j_, i in enumerate(range(0, HC * WC, 30)):
    C, _, _, _ = birlestir(alfa_hesapla(Kc, pxC[i:i + 30]), Kc["renk"])
    l = (C - hC[i:i + 30]).abs().sum() / (HC * WC * 3)
    l.backward(retain_graph=(i + 30 < HC * WC))
fark_g = max((Pg[k].grad - Pg2[k].grad).abs().max().item() for k in PC)
print(f"piksel parçası 30 (4 parça) ile bütün görüntü: gradyan farkı max = {fark_g:.2e}")
fark_ileri = (birlestir(alfa_hesapla(sirala(kisitla(PC), zC), pxC), sirala(kisitla(PC), zC)["renk"])[0]
              - torch.cat([birlestir(alfa_hesapla(sirala(kisitla(PC), zC), pxC[i:i + 30]), sirala(kisitla(PC), zC)["renk"])[0] for i in range(0, 100, 30)])).abs().max().item()
print(f"ileri geçişte parça = bütün: max fark = {fark_ileri:.2e}")
Pg3 = {k: v.clone().requires_grad_(True) for k, v in PC.items()}
Kc3 = sirala(kisitla(Pg3), zC)
for i in range(0, HC * WC, 25):
    C, _, _, _ = birlestir(alfa_hesapla(Kc3, pxC[i:i + 25]), Kc3["renk"])
    ((C - hC[i:i + 25]).abs().mean()).backward(retain_graph=(i + 25 < HC * WC))
oran = (Pg3["mu"].grad.norm() / Pg["mu"].grad.norm()).item()
print(f"hata (parça başına ortalama): 4 eşit parça için ‖∇μ‖ oranı = {oran:.6f} (doğru normalleştirme 1.0)")

# çözümsel: dα/dμ = α Σ^-1 d
Kz = kisitla({k: v.clone().requires_grad_(True) for k, v in PC.items()})
pp = pxC[37:38]
al_z = alfa_hesapla(Kz, pp)[sec, 0]
g_mu = torch.autograd.grad(al_z, Kz["mu"], retain_graph=True)[0][sec]
dd = (pp[0] - Kz["mu"][sec]).detach()
Sinv = torch.stack([torch.stack([Kz["A"][sec], Kz["B"][sec]]), torch.stack([Kz["B"][sec], Kz["C"][sec]])]).detach()
g_formul = al_z.detach() * (Sinv @ dd)
print(f"dα/dμ: autograd = {g_mu.numpy()}, çözümsel α Σ^-1 d = {g_formul.numpy()}; fark = {(g_mu - g_formul).abs().max().item():.2e}")

# çözümsel: dα/dŝ_k = α s_k² (r_k^T Σ^-1 d)²  (Σ = Σ s_k² r_k r_k^T + 0,3 I; ∂Σ/∂ŝ_k = 2 s_k² r_k r_k^T)
Pz = {k: v.clone().requires_grad_(True) for k, v in PC.items()}
Kz2 = kisitla(Pz)
al_s = alfa_hesapla(Kz2, pp)[sec, 0]
g_ls = torch.autograd.grad(al_s, Pz["log_s"])[0][sec]
cth, sth = torch.cos(Pz["theta"][sec]).detach(), torch.sin(Pz["theta"][sec]).detach()
Rz = torch.stack([torch.stack([cth, -sth]), torch.stack([sth, cth])])               # sütunlar r_1, r_2
sk = torch.exp(Pz["log_s"][sec]).detach()
u = Sinv @ dd
g_ls_f = al_s.detach() * sk ** 2 * (Rz.T @ u) ** 2
print(f"dα/dŝ_k: autograd = {g_ls.numpy()}, çözümsel α s_k² (r_k^T Σ^-1 d)² = {g_ls_f.numpy()}; fark = {(g_ls - g_ls_f).abs().max().item():.2e}")

# çözümsel: dC/dα_i = T_i c_i - (1/(1-α_i)) Σ_{j>i} T_j α_j c_j
al_leaf = alfa_hesapla(sirala(kisitla(PC), zC), pp)[:, 0].clone().requires_grad_(True)
rk = sirala(kisitla(PC), zC)["renk"]
Cl, _, Tl, wl = birlestir(al_leaf[:, None], rk)
dC_ag = torch.stack([torch.autograd.grad(Cl[0, ch], al_leaf, retain_graph=True)[0] for ch in range(3)], 1)     # (N,3)
al_k = al_leaf.detach().clamp(max=ALFA_USTU)
Tn = torch.cumprod(torch.cat([torch.ones(1, dtype=torch.float64), 1 - al_k[:-1]]), 0)
katki = (Tn * al_k)[:, None] * rk                                       # T_j α_j c_j
ard = katki.flip(0).cumsum(0).flip(0) - katki                           # Σ_{j>i}
dC_f = Tn[:, None] * rk - ard / (1 - al_k)[:, None]
print(f"dC/dα_i: autograd ile çözümsel formül arasında max fark = {(dC_ag - dC_f).abs().max().item():.2e} (eşik altı α'lar için gradyan 0: {(al_leaf.detach() < ALFA_ESIK).sum().item()} adet)")

# ================================================================ 3. Bellek: piksel parçası
print("\n=== 3. Piksel parçası ve bellek (N = 2000, 128x128, ileri + geri) ===")


def baslangic(N, tohum, hedef=HEDEF):
    g = torch.Generator().manual_seed(tohum)
    mu = torch.rand(N, 2, generator=g) * torch.tensor([W, H], dtype=torch.float32)
    ix = mu[:, 0].long().clamp(0, W - 1)
    iy = mu[:, 1].long().clamp(0, H - 1)
    renk0 = hedef.cpu()[iy * W + ix].clamp(0.02, 0.98)
    s0 = math.sqrt(H * W / N) / 2
    P = dict(mu=mu, log_s=torch.full((N, 2), math.log(s0)), theta=torch.zeros(N), renk=torch.logit(renk0), opak=torch.zeros(N))
    z = torch.rand(N, generator=g)
    return {k: v.to(DEV).requires_grad_(True) for k, v in P.items()}, z.to(DEV)


if DEV.type == "cuda":
    Pm, zm = baslangic(2000, TOHUM)
    print(f"{'parça (piksel)':>15} {'tepe bellek (MB)':>17} {'süre (ms)':>10}")
    for parca in (1024, 4096, 16384):
        for v in Pm.values():
            v.grad = None
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        t = time.time()
        Lm = kayip_parca_geri(Pm, zm, PX, HEDEF, parca)
        torch.cuda.synchronize()
        print(f"{parca:15d} {torch.cuda.max_memory_allocated() / 2 ** 20:17.1f} {1000 * (time.time() - t):10.1f}   (L1 = {Lm:.6f})")
    print(f"tek (N x P) float32 tensör: N = 2000, P = 16384 için {2000 * 16384 * 4 / 2 ** 20:.1f} MB; N = 8000 için {8000 * 16384 * 4 / 2 ** 20:.1f} MB")


# ================================================================ eğitim
LR_GRUP = dict(mu=(0.15, 0.015), log_s=0.01, theta=0.01, renk=0.03, opak=0.05)       # mu: (başlangıç, son) üstel azalma


def optimizer_kur(P, gruplu=True, tek=0.02):
    if gruplu:
        gr = [dict(params=[P[k]], lr=(v[0] if isinstance(v, tuple) else v), ad=k) for k, v in LR_GRUP.items()]
    else:
        gr = [dict(params=[P[k]], lr=tek, ad=k) for k in LR_GRUP]
    return torch.optim.Adam(gr)


def lr_mu(it, T):
    a, b = LR_GRUP["mu"]
    return a * (b / a) ** (it / T)


def yogunlastir(P, z, gtop, gvek, gsay, tau_pos, tau_s, nmax, eps_a, smax_ust, g):
    """Klon / bölme / budama. Dönüş: yeni (P, z), sayaçlar."""
    with torch.no_grad():
        N = P["mu"].shape[0]
        gort = gtop / gsay.clamp(min=1)
        smax = torch.exp(P["log_s"]).max(1).values
        aday = gort > tau_pos
        if N + int(aday.sum()) > nmax:                                  # bütçe: en büyük gradyanlılar
            kalan = max(nmax - N, 0)
            sira_ = torch.argsort(gort * aday, descending=True)[:kalan]
            aday = torch.zeros_like(aday); aday[sira_] = True
        bol = aday & (smax > tau_s)
        klon = aday & ~bol
        n_bol, n_klon = int(bol.sum()), int(klon.sum())
        # klon: aynı Gauss, ortalama negatif gradyan yönünde 1 piksel
        yon = -gvek[klon] / gvek[klon].norm(dim=1, keepdim=True).clamp(min=1e-12)
        yeni = {k: [P[k][klon].clone()] for k in P}
        yeni["mu"][0] = P["mu"][klon] + yon
        zy = [z[klon]]
        # bölme: iki yavru, ortalama ata Gauss'tan örneklenir (Σ'nın R diag(s) çarpanı), ölçek / 1,6
        for _ in range(2):
            n01 = torch.randn(n_bol, 2, generator=g, device=P["mu"].device)
            c, sn = torch.cos(P["theta"][bol]), torch.sin(P["theta"][bol])
            sc = torch.exp(P["log_s"][bol]) * n01
            ofs = torch.stack([c * sc[:, 0] - sn * sc[:, 1], sn * sc[:, 0] + c * sc[:, 1]], 1)
            for k in P:
                v = P[k][bol].clone()
                if k == "mu":
                    v = v + ofs
                if k == "log_s":
                    v = v - math.log(1.6)
                yeni[k].append(v)
            zy.append(z[bol])
        tut = ~bol
        Pn = {k: torch.cat([P[k][tut]] + yeni[k]) for k in P}
        zn = torch.cat([z[tut]] + zy)
        # budama: saydam ya da çok büyük
        ok = (torch.sigmoid(Pn["opak"]) >= eps_a) & (torch.exp(Pn["log_s"]).max(1).values <= smax_ust)
        n_buda = int((~ok).sum())
        Pn = {k: v[ok].clone().requires_grad_(True) for k, v in Pn.items()}
        return Pn, zn[ok], n_klon, n_bol, n_buda


def egit(ad, N0, iters, gruplu=True, yogun=False, parca=4096, nmax=int(os.environ.get("NMAX", "8000")), tek=0.02, kayit=50, tau_pos=None, ayrinti=False):
    P, z = baslangic(N0, TOHUM)
    opt = optimizer_kur(P, gruplu, tek)
    g = torch.Generator(device=DEV).manual_seed(TOHUM + 7)
    gtop = torch.zeros(N0, device=DEV); gvek = torch.zeros(N0, 2, device=DEV); gsay = torch.zeros(N0, device=DEV)
    egri = []
    if DEV.type == "cuda":
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    tsure = 0.0
    log_yog = []
    for it in range(iters):
        if gruplu:
            for gr in opt.param_groups:
                if gr["ad"] == "mu":
                    gr["lr"] = lr_mu(it, iters)
        opt.zero_grad(set_to_none=True)
        L = kayip_parca_geri(P, z, PX, HEDEF, parca)
        if yogun:
            gm = P["mu"].grad
            gtop += gm.norm(dim=1); gvek += gm; gsay += 1
        opt.step()
        if (it + 1) % kayit == 0 or it == 0:
            im_ = goruntule(P, z, PX, parca)
            egri.append((it + 1, L, psnr(im_, HEDEF), P["mu"].shape[0]))
        if yogun and it + 1 >= YOG_BASLA and (it + 1) % YOG_ARALIK == 0 and it + 1 <= YOG_SON:
            gort = gtop / gsay.clamp(min=1)
            if ayrinti and not log_yog:
                qs = torch.quantile(gort, torch.tensor([0.5, 0.75, 0.9, 0.99], device=DEV))
                print(f"  [{ad}] it {it + 1}: ortalama konum gradyanı ‖∇μ L‖ dağılımı: ortanca {qs[0]:.2e}, %75 {qs[1]:.2e}, %90 {qs[2]:.2e}, %99 {qs[3]:.2e}; τ_pos = {TAU_POS:.1e}")
            P, z, nk, nb, nbu = yogunlastir(P, z, gtop, gvek, gsay, TAU_POS, TAU_S, nmax, EPS_ALFA, SMAX_UST, g)
            opt = optimizer_kur(P, gruplu, tek)                          # Adam momentleri sıfırlanır (yeni tensörler)
            for gr in opt.param_groups:
                if gr["ad"] == "mu":
                    gr["lr"] = lr_mu(it, iters)
            n_ = P["mu"].shape[0]
            gtop = torch.zeros(n_, device=DEV); gvek = torch.zeros(n_, 2, device=DEV); gsay = torch.zeros(n_, device=DEV)
            log_yog.append((it + 1, nk, nb, nbu, n_))
    if DEV.type == "cuda":
        torch.cuda.synchronize()
    sure = time.time() - t0
    im_son = goruntule(P, z, PX, parca)
    return dict(ad=ad, egri=egri, psnr=psnr(im_son, HEDEF), N=P["mu"].shape[0], sure=sure, ms_adim=1000 * sure / iters,
                tepe=(torch.cuda.max_memory_allocated() / 2 ** 20 if DEV.type == "cuda" else float("nan")),
                im=im_son.reshape(H, W, 3).cpu().numpy(), yog=log_yog, P={k: v.detach() for k, v in P.items()}, z=z)


# yoğunluk denetimi ayarları (piksel birimi; makale §5.2: τ_pos = 0,0002 NDC gradyanı, ölçek bölen 1,6)
YOG_BASLA, YOG_ARALIK = max(100, int(os.environ.get("ITER", "1200")) // 6), 100
TAU_POS = float(os.environ.get("TAU_POS", "4e-6"))
TAU_S = 4.0                      # bölme eşiği: en büyük ölçek > 4 piksel
EPS_ALFA = 0.005                 # ε_α
SMAX_UST = 40.0                  # çok büyük Gauss budanır (piksel)
ITER = int(os.environ.get("ITER", "300" if HIZLI else "1200"))
YOG_SON = int(0.7 * ITER)

# ================================================================ 4. Parametre grubuna göre öğrenme oranı
print("\n=== 4. Adam: parametre grubuna göre öğrenme oranı ===")
print("gruplu oranlar: " + ", ".join(f"{k} = {v if not isinstance(v, tuple) else str(v[0]) + ' -> ' + str(v[1]) + ' (üstel)'}" for k, v in LR_GRUP.items()))
IT_AB = 150 if HIZLI else 600
ab_gr = egit("gruplu", 500, IT_AB, gruplu=True)
ab_tek = egit("tek 0.02", 500, IT_AB, gruplu=False, tek=0.02)
ab_tek2 = egit("tek 0.002", 500, IT_AB, gruplu=False, tek=0.002)
print(f"N = 500, {IT_AB} adım: gruplu PSNR = {ab_gr['psnr']:.2f} dB; tek oran 0.02 -> {ab_tek['psnr']:.2f} dB; tek oran 0.002 -> {ab_tek2['psnr']:.2f} dB")

# ================================================================ 5. Gauss sayısı ve yoğunluk denetimi
print(f"\n=== 5. Gauss sayısına göre kalite ({ITER} adım, L1 kaybı, Adam, parça 4096) ===")
kosular = []
for N0 in (500, 2000, 8000):
    k_ = egit(f"sabit {N0}", N0, ITER)
    kosular.append(k_)
    print(f"  N = {N0:5d}: PSNR = {k_['psnr']:.2f} dB; süre = {k_['sure']:.0f} sn ({k_['ms_adim']:.1f} ms/adım); tepe GPU belleği = {k_['tepe']:.0f} MB")
yk = egit("yoğunluk denetimli (500 -> ≤ 8000)", 500, ITER, yogun=True, ayrinti=True)
kosular.append(yk)
print(f"  yoğunluk denetimli: PSNR = {yk['psnr']:.2f} dB; son N = {yk['N']}; süre = {yk['sure']:.0f} sn ({yk['ms_adim']:.1f} ms/adım); tepe GPU belleği = {yk['tepe']:.0f} MB")
print(f"  {'adım':>5} {'klon':>6} {'bölme':>6} {'buda':>6} {'N':>6}")
for it, nk, nb, nbu, n_ in yk["yog"]:
    print(f"  {it:5d} {nk:6d} {nb:6d} {nbu:6d} {n_:6d}")

print("\nPSNR tablosu")
print(f"{'koşu':>40} {'N':>6} {'PSNR (dB)':>10} {'ms/adım':>9} {'tepe MB':>8}")
for k_ in kosular:
    print(f"{k_['ad']:>40} {k_['N']:6d} {k_['psnr']:10.2f} {k_['ms_adim']:9.1f} {k_['tepe']:8.0f}")
b_ = 10 * math.log10(1 / ((HEDEF_NP - HEDEF_NP.mean((0, 1))) ** 2).mean())
print(f"başvuru: her piksele görüntü ortalaması rengi -> PSNR = {b_:.2f} dB")
print(f"Gauss başına parametre (2B, bu proje): μ 2 + log s 2 + θ 1 + renk 3 + opaklık 1 = {2 + 2 + 1 + 3 + 1}; N = 8000 için {8000 * 9} sayı; görüntü {H * W * 3} sayı")

# ================================================================ 6. gsplat (isteğe bağlı)
print("\n=== 6. gsplat ile hız karşılaştırması (isteğe bağlı) ===")
try:
    import gsplat
    from gsplat.cuda import _backend
    durum = "CUDA çekirdeği yüklendi" if _backend._C is not None else "CUDA çekirdeği yüklenemedi (nvcc ve MSVC yok; gsplat devre dışı)"
    print(f"gsplat {gsplat.__version__} kuruldu (pip install --no-deps gsplat); {durum}")
    GSPLAT_VAR = _backend._C is not None
except Exception as e:                                           # noqa: BLE001
    print(f"gsplat içe aktarılamadı: {type(e).__name__}: {str(e)[:100]}")
    GSPLAT_VAR = False
if not GSPLAT_VAR:
    print("karşılaştırma yapılmadı; ölçülen tek hız bu projenin yoğun PyTorch rasterleştiricisidir (tablodaki ms/adım).")

# ================================================================ şekiller
renkler = ["tab:blue", "tab:orange", "tab:green", "tab:red"]
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for k_, r in zip(kosular, renkler):
    e = np.array([(a, b, c) for a, b, c, _ in k_["egri"]])
    ax[0].semilogy(e[:, 0], e[:, 1], color=r, label=k_["ad"])
    ax[1].plot(e[:, 0], e[:, 2], color=r, label=k_["ad"])
ax[0].set_xlabel("adım"); ax[0].set_ylabel("L1 kaybı (bütün görüntü)"); ax[0].set_title("Eğitim kaybı"); ax[0].legend(fontsize=7)
ax[1].set_xlabel("adım"); ax[1].set_ylabel("PSNR (dB)"); ax[1].set_title("Eğitim PSNR'si"); ax[1].grid(alpha=0.3)
plt.tight_layout(); plt.savefig(CIKTI / "0029_egri.png", dpi=110); plt.close()

fig, ax = plt.subplots(1, 5, figsize=(15, 3.4))
ax[0].imshow(HEDEF_NP); ax[0].set_title("hedef (128x128)")
for a_, k_ in zip(ax[1:], kosular):
    a_.imshow(np.clip(k_["im"], 0, 1)); a_.set_title(f"N = {k_['N']}, {k_['psnr']:.2f} dB", fontsize=9)
for a_ in ax:
    a_.axis("off")
plt.tight_layout(); plt.savefig(CIKTI / "0029_goruntuler.png", dpi=110); plt.close()
print(f"\nşekiller: {sorted(p.name for p in CIKTI.glob('0029_*.png'))}")
print(f"toplam süre {time.time() - T0:.0f} sn")
