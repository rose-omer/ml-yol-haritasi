"""Ders 0028 — 3D Gaussian Splatting: kovaryans, izdüşüm, birleştirme, SH.

Bölümler:
  1. Kovaryans Σ = R S S^T R^T: elle örnek, pozitif yarı tanımlılık, doğrudan Σ eniyilemesinin sorunu, q normalizasyonu.
  2. İzdüşüm: Jacobian J, Σ' = J W Σ W^T J^T; elle örnek; Monte Carlo ile karşılaştırma ve yaklaşıklık hatası.
  3. Düşük geçiren genişletme (+0,3), konik biçim, 3σ yarıçapı.
  4. Ek A türevleri: dΣ'/dΣ ve dΣ/ds formülü ↔ otomatik türev ↔ sonlu fark.
  5. Önden arkaya alfa birleştirme = NeRF ayrık formülü; 64x64 sahne; döşeme sayımı; erken sonlandırma.
  6. Küresel harmonikler (derece 3): diklik, yöne bağlı renk, derece başına yaklaşıklık hatası.
  7. Uyarlanır yoğunluk (klon/bölme hesabı) ve kayıp (1-λ)L1 + λ L_D-SSIM.
Kamera: Aşama 4, Ders 0001'deki K_kur (AST ile yalnız işlev tanımı alınır).
Çalıştırma (bu betik yalnız CPU, float64; yine de kural gereği GPU kilidi üzerinden):
  python araclar/gpu_calistir.py asama-5/.venv-gpu/Scripts/python.exe -X utf8 asama-6/kod/0028_gauss_izdusum.py > asama-6/kod/cikti/0028_cikti.txt
"""
import ast
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

KOK = Path(__file__).resolve().parent
CIKTI = KOK / "cikti"
CIKTI.mkdir(exist_ok=True)
sys.stdout.reconfigure(encoding="utf-8")
np.set_printoptions(precision=6, suppress=True, linewidth=120)
T0 = time.time()


def asama4_kamera():
    """0001_delikli_kamera.py dosyasından yalnız K_kur işlevini alır (dosyanın gövdesi çalıştırılmaz)."""
    yol = KOK.parent.parent / "asama-4" / "kod" / "0001_delikli_kamera.py"
    agac = ast.parse(yol.read_text(encoding="utf-8"))
    agac.body = [n for n in agac.body if isinstance(n, ast.FunctionDef) and n.name in ("homojen", "K_kur")]
    ad = {"np": np}
    exec(compile(agac, str(yol), "exec"), ad)
    return ad["K_kur"]


K_kur = asama4_kamera()


# ---------------------------------------------------------------- çekirdek işlevler
def kuat_R(q):
    """Kuaterniyon (r, i, j, k) -> dönme matrisi (makale Ek A, (10)). q önce birim uzunluğa getirilir."""
    r, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - r * z), 2 * (x * z + r * y)],
                     [2 * (x * y + r * z), 1 - 2 * (x * x + z * z), 2 * (y * z - r * x)],
                     [2 * (x * z - r * y), 2 * (y * z + r * x), 1 - 2 * (x * x + y * y)]])


def kuat_R_normsuz(q):
    """Normalize ETMEDEN aynı formül (hata gösterimi için)."""
    r, x, y, z = np.asarray(q, float)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - r * z), 2 * (x * z + r * y)],
                     [2 * (x * y + r * z), 1 - 2 * (x * x + z * z), 2 * (y * z - r * x)],
                     [2 * (x * z - r * y), 2 * (y * z + r * x), 1 - 2 * (x * x + y * y)]])


def kovaryans(q, s):
    """Σ = R S S^T R^T (makale (6))."""
    R = kuat_R(q)
    M = R * np.asarray(s)[None, :]          # M = R S
    return M @ M.T


def jacobian(mu_k, fx, fy):
    """Kamera koordinatındaki ortalamada perspektif izdüşümün Jacobian'ı (2x3)."""
    x, y, z = mu_k
    return np.array([[fx / z, 0.0, -fx * x / z ** 2],
                     [0.0, fy / z, -fy * y / z ** 2]])


def izdusum_cov(Sigma, W, mu_k, fx, fy):
    """Σ' = J W Σ W^T J^T (makale (5)), 2x2."""
    J = jacobian(mu_k, fx, fy)
    U = J @ W
    return U @ Sigma @ U.T


def konik(S2):
    """2x2 kovaryansın tersi: (a, b, c) = (Σ'^-1)_11, _12, _22."""
    det = S2[0, 0] * S2[1, 1] - S2[0, 1] ** 2
    return S2[1, 1] / det, -S2[0, 1] / det, S2[0, 0] / det, det


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


FX = FY = 500.0
K_ornek = K_kur(FX, FY, 320.0, 240.0)
print(f"kamera (Aşama 4, K_kur): K =\n{K_ornek}")

# ================================================================ 1. Kovaryans
print("\n=== 1. Kovaryans Σ = R S S^T R^T ===")
q1 = np.array([math.cos(math.radians(15)), 0.0, 0.0, math.sin(math.radians(15))])   # z ekseni etrafında 30 derece
s1 = np.array([0.2, 0.1, 0.05])
R1 = kuat_R(q1)
Sig1 = kovaryans(q1, s1)
print(f"q = {q1}, ||q|| = {np.linalg.norm(q1):.6f}")
print(f"R =\n{R1}")
print(f"s = {s1}, s^2 = {s1 ** 2}")
print(f"Σ =\n{Sig1}")
print(f"elle: Σ11 = 0.04 cos^2 + 0.01 sin^2 = {0.04 * math.cos(math.radians(30)) ** 2 + 0.01 * 0.25:.6f}; "
      f"Σ12 = 0.03 cos sin = {0.03 * math.cos(math.radians(30)) * 0.5:.6f}")
ev, _ = np.linalg.eigh(Sig1)
print(f"Σ öz değerleri = {ev} (beklenen s^2 sıralı: {np.sort(s1 ** 2)})")

rng = np.random.default_rng(0)
enk = np.inf
ort_R = 0.0
for _ in range(100000):
    q = rng.normal(size=4)
    s = np.exp(rng.normal(-3.0, 1.5, size=3))
    S = kovaryans(q, s)
    enk = min(enk, np.linalg.eigvalsh(S)[0] / (s ** 2).max())
    ort_R = max(ort_R, np.abs(kuat_R(q) @ kuat_R(q).T - np.eye(3)).max())
print(f"100000 rastgele (q, s): en küçük öz değer / en büyük s^2 = {enk:.3e} (>= 0); max |R R^T - I| = {ort_R:.2e}")

# doğrudan Σ eniyilemesinin sorunu: gradyan adımı simetrik ama PSD olmayan matris üretir
Sd = np.diag([1.0, 1.0, 1e-3])
adim = np.zeros((3, 3))
adim[0, 1] = adim[1, 0] = 1.1            # tek bir gradyan adımının Σ12 girdisine eklediği 1,1
Sd2 = Sd + adim
print(f"doğrudan Σ: adım sonrası öz değerler = {np.linalg.eigvalsh(Sd2)} (negatif: geçersiz kovaryans)")
# aynı adım s ve q'da: her adım sonrası Σ PSD kalır
s_adim = np.array([1.0, 1.0, math.sqrt(1e-3)]) + np.array([-1.5, 0.3, 0.0])     # s negatif de olabilir; s^2 yine >= 0
print(f"s = (-0.5, 1.3, ...) adımı: öz değerler = {np.linalg.eigvalsh(kovaryans(q1, s_adim))} (hep >= 0)")

# q normalizasyonu
qn = 2.0 * q1
print(f"q normalize edilmezse (q -> 2q): ||R R^T - I||_max = {np.abs(kuat_R_normsuz(qn) @ kuat_R_normsuz(qn).T - np.eye(3)).max():.3f}; "
      f"normalize edilirse {np.abs(kuat_R(qn) @ kuat_R(qn).T - np.eye(3)).max():.2e}")

# ================================================================ 2. İzdüşüm
print("\n=== 2. Perspektif izdüşüm: Jacobian ve Σ' = J W Σ W^T J^T ===")
W1 = np.eye(3)
mu1 = np.array([0.5, -0.25, 4.0])                    # kamera koordinatında ortalama (W = I, t = 0)
J1 = jacobian(mu1, FX, FY)
print(f"μ_k = {mu1}, fx = fy = {FX}")
print(f"J =\n{J1}")
print(f"elle: fx/z = {FX / 4:.3f}; -fx x/z^2 = {-FX * 0.5 / 16:.4f}; -fy y/z^2 = {-FY * -0.25 / 16:.4f}")
S2_1 = izdusum_cov(Sig1, W1, mu1, FX, FY)
print(f"Σ' (2x2) =\n{S2_1}")
U = J1 @ W1
print(f"elle: Σ'11 = 125^2 Σ11 + J13^2 Σ33 = {125 ** 2 * Sig1[0, 0]:.4f} + {15.625 ** 2 * Sig1[2, 2]:.6f} = {125 ** 2 * Sig1[0, 0] + 15.625 ** 2 * Sig1[2, 2]:.4f}")
print(f"      Σ'22 = 125^2 Σ22 + J23^2 Σ33 = {125 ** 2 * Sig1[1, 1]:.4f} + {7.8125 ** 2 * Sig1[2, 2]:.6f} = {125 ** 2 * Sig1[1, 1] + 7.8125 ** 2 * Sig1[2, 2]:.4f}")
print(f"      Σ'12 = 125^2 Σ12 + J13 J23 Σ33 = {125 ** 2 * Sig1[0, 1]:.4f} + {-15.625 * 7.8125 * Sig1[2, 2]:.6f} = {125 ** 2 * Sig1[0, 1] - 15.625 * 7.8125 * Sig1[2, 2]:.4f}")
# 3x3 sürüm: J'ye sıfır satır ekle, sol üst 2x2 bloğu al
J3 = np.vstack([J1, np.zeros((1, 3))])
S3 = (J3 @ W1) @ Sig1 @ (J3 @ W1).T
print(f"3x3 Σ' sol üst 2x2 blok ile fark: {np.abs(S3[:2, :2] - S2_1).max():.2e}")
sx = math.sqrt(S2_1[0, 0]); sy = math.sqrt(S2_1[1, 1])
print(f"piksel standart sapmaları: sqrt(Σ'11) = {sx:.4f}, sqrt(Σ'22) = {sy:.4f}; korelasyon = {S2_1[0, 1] / (sx * sy):.4f}")

# Monte Carlo: gerçek (doğrusal olmayan) izdüşümle örneklenen noktaların kovaryansı
W2 = rot_y(math.radians(20)) @ rot_x(math.radians(-10))
t2 = np.array([0.1, -0.2, 0.3])
mu_w = np.array([0.4, 0.3, 3.5])                    # dünya koordinatında
mu_k2 = W2 @ mu_w + t2
print(f"\nrastgele görünüm: μ_k = {mu_k2}")


def piksel(Xk):
    return np.stack([FX * Xk[..., 0] / Xk[..., 2], FY * Xk[..., 1] / Xk[..., 2]], -1)


def mc_cov(Sigma, N, tohum):
    r = np.random.default_rng(tohum)
    L = np.linalg.cholesky(Sigma)
    Xw = mu_w + r.standard_normal((N, 3)) @ L.T       # N(μ, Σ) örnekleri (dünya)
    uv = piksel(Xw @ W2.T + t2)
    return np.cov(uv.T), uv.mean(0)


N_MC = 4_000_000
print(f"Monte Carlo N = {N_MC} (tohum 1); göreli MC gürültüsü ~ sqrt(2/N) = {math.sqrt(2 / N_MC):.1e}")
print(f"{'ölçek f':>8} {'maks s/z':>9} {'göreli kovaryans hatası':>26} {'ortalama kayması':>20}")
hata_f, hata_deger = [], []
Sig_taban = kovaryans(q1, s1)
for f in (2.0, 1.0, 0.5, 0.25, 0.125):
    Sg = Sig_taban * f * f
    S2 = izdusum_cov(Sg, W2, mu_k2, FX, FY)
    S2mc, ortmc = mc_cov(Sg, N_MC, 1)
    hat = np.linalg.norm(S2mc - S2) / np.linalg.norm(S2)
    sap = np.linalg.norm(ortmc - piksel(mu_k2))
    hata_f.append(f)
    hata_deger.append(hat)
    print(f"{f:8.3f} {0.2 * f / mu_k2[2]:9.4f} {hat:28.3e} {sap:20.4f} px")
S2mc1, _ = mc_cov(Sig_taban, N_MC, 1)
J2 = jacobian(mu_k2, FX, FY)
S2_Wyok = J2 @ Sig_taban @ J2.T                                  # W unutuldu
print(f"hata: W unutulursa (Σ' = J Σ J^T) göreli hata = {np.linalg.norm(S2mc1 - S2_Wyok) / np.linalg.norm(S2mc1):.3f}; doğru formül {np.linalg.norm(S2mc1 - izdusum_cov(Sig_taban, W2, mu_k2, FX, FY)) / np.linalg.norm(S2mc1):.3e}")
mu_yanlis = mu_w * np.array([1.0, 1.0, 1.0])                    # J dünya koordinatındaki ortalamada hesaplanırsa
S2_yanlis = izdusum_cov(Sig_taban, W2, mu_yanlis, FX, FY)
print(f"hata: J kamera yerine dünya koordinatındaki μ ile kurulursa göreli hata = {np.linalg.norm(S2mc1 - S2_yanlis) / np.linalg.norm(S2mc1):.3f}")
print("(f = 2 için hata doğrusallaştırma yaklaşıklığıdır; f küçüldükçe ~f^2 azalır, MC gürültü tabanına (~7e-4) kadar)")

# şekil verisi (f = 1)
S2_f1 = izdusum_cov(Sig_taban, W2, mu_k2, FX, FY)
r = np.random.default_rng(5)
Xw_s = mu_w + r.standard_normal((4000, 3)) @ np.linalg.cholesky(Sig_taban).T
uv_s = piksel(Xw_s @ W2.T + t2)
uv_mu = piksel(mu_k2)

# ================================================================ 3. Düşük geçiren genişletme, konik, yarıçap
print("\n=== 3. Düşük geçiren genişletme (+0.3), konik biçim, 3σ yarıçapı ===")
S2_1d = S2_1 + 0.3 * np.eye(2)                     # düşük geçiren genişletme
a, b, c, det = konik(S2_1d)
print(f"Σ' + 0.3 I = {S2_1d.tolist()}; det = {det:.4f}")
print(f"konik (a, b, c) = ({a:.6e}, {b:.6e}, {c:.6e}); a c - b^2 = {a * c - b * b:.6e}; 1/det = {1 / det:.6e}")
d = np.array([3.0, -2.0])
print(f"piksel farkı d = {d}: d^T Σ'^-1 d = {d @ np.linalg.inv(S2_1d) @ d:.6f}; a dx^2 + 2 b dx dy + c dy^2 = {a * d[0] ** 2 + 2 * b * d[0] * d[1] + c * d[1] ** 2:.6f}")
ev2 = np.linalg.eigvalsh(S2_1d)
lam_f = 0.5 * (S2_1d[0, 0] + S2_1d[1, 1]) + math.sqrt(0.25 * (S2_1d[0, 0] - S2_1d[1, 1]) ** 2 + S2_1d[0, 1] ** 2)
Gd = math.exp(-0.5 * (a * d[0] ** 2 + 2 * b * d[0] * d[1] + c * d[1] ** 2))
print(f"G(d) = {Gd:.6f}; opaklık 0.8 ile α = 0.8 G = {0.8 * Gd:.6f}")
print(f"3σ çemberi (r = 3 sqrt(λmax)) 2B Gauss kütlesinin 1 - exp(-4.5) = {1 - math.exp(-4.5):.6f} kadarını kapsar")
print(f"öz değerler = {ev2}; formül λmax = {lam_f:.6f}; 3σ yarıçapı = {3 * math.sqrt(lam_f):.3f} piksel")

# küçük Gauss: dilation etkisi
s_k = np.array([0.001, 0.001, 0.001])
Sig_k = kovaryans(np.array([1.0, 0, 0, 0]), s_k)
S2_k = izdusum_cov(Sig_k, W1, mu1, FX, FY)
S2_kd = S2_k + 0.3 * np.eye(2)
print(f"küçük Gauss s = 0.001: Σ' = {S2_k.tolist()}; +0.3 sonrası {S2_kd.tolist()}")
r2 = 0.5                                              # iki piksel merkezinin tam ortasında: merkeze uzaklık^2 = 0.5
for ad, S in (("genişletmesiz", S2_k), ("0.3 ile", S2_kd)):
    tersi = np.linalg.inv(S)
    dd = np.array([0.5, 0.5])
    print(f"  {ad:14s}: dört piksel merkezinin ortasındaki Gauss, en yakın piksel değeri exp(-d^T Σ'^-1 d / 2) = {math.exp(-0.5 * dd @ tersi @ dd):.3e}; "
          f"alan 2π sqrt(det) = {2 * math.pi * math.sqrt(np.linalg.det(S)):.4f} piksel^2")

# ================================================================ 4. Ek A türevleri
print("\n=== 4. Ek A: dΣ'/dΣ ve dΣ/ds ===")
Ut = torch.tensor(U, dtype=torch.float64)
Sg_t = torch.tensor(Sig1, dtype=torch.float64, requires_grad=True)
f_S2 = lambda S: (Ut @ S @ Ut.T)
Jac = torch.autograd.functional.jacobian(f_S2, Sg_t)                # (2,2,3,3): dΣ'_ab / dΣ_ij
formul = np.zeros((2, 2, 3, 3))
for aa in range(2):
    for bb in range(2):
        for i in range(3):
            for j in range(3):
                formul[aa, bb, i, j] = U[aa, i] * U[bb, j]           # Ek A: U_ai U_bj
print(f"dΣ'/dΣ: Ek A formülü ile otomatik türev arasındaki en büyük fark = {np.abs(Jac.numpy() - formul).max():.2e}")

R1t = torch.tensor(R1, dtype=torch.float64)
st = torch.tensor(s1, dtype=torch.float64, requires_grad=True)
f_Ss = lambda s: (R1t * s[None, :]) @ (R1t * s[None, :]).T
Js = torch.autograd.functional.jacobian(f_Ss, st)                   # (3,3,3): dΣ_ij / ds_k
formul_s = np.zeros((3, 3, 3))
for k in range(3):
    formul_s[:, :, k] = 2 * s1[k] * np.outer(R1[:, k], R1[:, k])    # Σ = Σ_k s_k^2 r_k r_k^T
print(f"dΣ/ds_k = 2 s_k r_k r_k^T: otomatik türevle en büyük fark = {np.abs(Js.numpy() - formul_s).max():.2e}")


def kayip_q_s(qs):
    q, s = qs[:4], qs[4:]
    qn_ = q / torch.linalg.norm(q)
    r_, x_, y_, z_ = qn_
    R = torch.stack([torch.stack([1 - 2 * (y_ * y_ + z_ * z_), 2 * (x_ * y_ - r_ * z_), 2 * (x_ * z_ + r_ * y_)]),
                     torch.stack([2 * (x_ * y_ + r_ * z_), 1 - 2 * (x_ * x_ + z_ * z_), 2 * (y_ * z_ - r_ * x_)]),
                     torch.stack([2 * (x_ * z_ - r_ * y_), 2 * (y_ * z_ + r_ * x_), 1 - 2 * (x_ * x_ + y_ * y_)])])
    M = R * s[None, :]
    S2 = Ut @ (M @ M.T) @ Ut.T
    return torch.logdet(S2 + 0.3 * torch.eye(2, dtype=torch.float64))


qs0 = torch.tensor(np.concatenate([q1, s1]), dtype=torch.float64, requires_grad=True)
L0 = kayip_q_s(qs0)
L0.backward()
g_ad = qs0.grad.numpy().copy()
g_fd = np.zeros(7)
h = 1e-6
for k in range(7):
    e = np.zeros(7); e[k] = h
    g_fd[k] = (kayip_q_s(torch.tensor(qs0.detach().numpy() + e)).item() - kayip_q_s(torch.tensor(qs0.detach().numpy() - e)).item()) / (2 * h)
print(f"L = log det(Σ' + 0.3 I) = {L0.item():.6f}")
print(f"dL/d(q, s) otomatik türev = {g_ad}")
print(f"dL/d(q, s) sonlu fark     = {g_fd}")
print(f"en büyük göreli fark = {np.abs(g_ad - g_fd).max() / np.abs(g_fd).max():.2e}")

# ================================================================ 5. Alfa birleştirme
print("\n=== 5. Önden arkaya alfa birleştirme = NeRF ayrık formülü ===")
al = np.array([0.30, 0.50, 0.20])
col = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
T_in = 1.0
C_on = np.zeros(3)
for i in range(3):
    C_on += T_in * al[i] * col[i]
    print(f"  Gauss {i + 1}: α = {al[i]:.2f}, T = {T_in:.4f}, ağırlık T α = {T_in * al[i]:.4f}")
    T_in *= (1 - al[i])
print(f"önden arkaya Ĉ = {C_on}; kalan geçirgenlik T_4 = {T_in:.4f}")
sd = -np.log(1 - al)                                           # σ_i δ_i = -ln(1 - α_i)
Tn = np.exp(-(np.cumsum(sd) - sd))
C_nerf = ((Tn * (1 - np.exp(-sd)))[:, None] * col).sum(0)
print(f"σδ = -ln(1-α) = {sd}; NeRF (3): T = {Tn}, Ĉ = {C_nerf}; fark = {np.abs(C_on - C_nerf).max():.2e}")
C_ab = np.zeros(3)
for i in (2, 1, 0):
    C_ab = al[i] * col[i] + (1 - al[i]) * C_ab
print(f"arkadan öne 'over' Ĉ = {C_ab}; fark = {np.abs(C_on - C_ab).max():.2e}")

# --- 64x64 sahne
GENIS = 64
FXs = FYs = 70.0
CXs = CYs = GENIS / 2
rng = np.random.default_rng(7)
NG = 300
mu_dunya = np.stack([rng.uniform(-1.4, 1.4, NG), rng.uniform(-1.4, 1.4, NG), rng.uniform(3.0, 6.0, NG)], 1)
sc = np.exp(rng.normal(np.log(0.10), 0.35, (NG, 3)))
qq = rng.normal(size=(NG, 4))
opak = rng.uniform(0.35, 0.9, NG)
Wc = rot_y(math.radians(8))
tc = np.array([0.05, -0.02, 0.0])
C_kam = -Wc.T @ tc                                              # kamera merkezi (dünya)

# --- SH (bölüm 6'dan önce tanımlanır)
C0 = 0.28209479177387814
C1 = 0.4886025119029199
C2 = [1.0925484305920792, -1.0925484305920792, 0.31539156525252005, -1.0925484305920792, 0.5462742152960396]
C3 = [-0.5900435899266435, 2.890611442640554, -0.4570457994644658, 0.3731763325901154,
      -0.4570457994644658, 1.445305721320277, -0.5900435899266435]


def sh_taban(d):
    """d (…,3) birim yönler -> (…,16) gerçek SH tabanı (derece 0-3), sıra Ders'teki tablo."""
    x, y, z = d[..., 0], d[..., 1], d[..., 2]
    xx, yy, zz = x * x, y * y, z * z
    B = [C0 + 0 * x, -C1 * y, C1 * z, -C1 * x,
         C2[0] * x * y, C2[1] * y * z, C2[2] * (2 * zz - xx - yy), C2[3] * x * z, C2[4] * (xx - yy),
         C3[0] * y * (3 * xx - yy), C3[1] * x * y * z, C3[2] * y * (4 * zz - xx - yy), C3[3] * z * (2 * zz - 3 * xx - 3 * yy),
         C3[4] * x * (4 * zz - xx - yy), C3[5] * z * (xx - yy), C3[6] * x * (xx - 3 * yy)]
    return np.stack(B, -1)


sh_k = np.zeros((NG, 16, 3))
sh_k[:, 0, :] = (rng.uniform(0.1, 0.9, (NG, 3)) - 0.5) / C0
sh_k[:, 1:, :] = rng.normal(0, 0.15, (NG, 15, 3))


def sh_renk(k, d):
    """c = max(0, Σ k_lm Y_lm(d) + 0.5)."""
    return np.maximum(0.0, (sh_taban(d)[..., None] * k).sum(-2) + 0.5)


mu_k = mu_dunya @ Wc.T + tc
Sig_w = np.stack([kovaryans(qq[i], sc[i]) for i in range(NG)])
yon = mu_dunya - C_kam
yon /= np.linalg.norm(yon, axis=1, keepdims=True)
renk = np.stack([sh_renk(sh_k[i], yon[i]) for i in range(NG)])
S2_hepsi = np.stack([izdusum_cov(Sig_w[i], Wc, mu_k[i], FXs, FYs) + 0.3 * np.eye(2) for i in range(NG)])
uv_mu_hepsi = np.stack([FXs * mu_k[:, 0] / mu_k[:, 2] + CXs, FYs * mu_k[:, 1] / mu_k[:, 2] + CYs], 1)
sira = np.argsort(mu_k[:, 2])                                   # derinliğe göre, ortalamanın derinliği
print(f"\nsahne: {NG} Gauss, {GENIS}x{GENIS}, fx = {FXs}; derinlik aralığı [{mu_k[:, 2].min():.2f}, {mu_k[:, 2].max():.2f}]")
print(f"Σ' köşegen aralığı (0.3 dahil): [{S2_hepsi[:, 0, 0].min():.3f}, {S2_hepsi[:, 0, 0].max():.3f}] piksel^2")

px, py = np.meshgrid(np.arange(GENIS) + 0.5, np.arange(GENIS) + 0.5)


def goruntule(durdur=True, esik=True, siralama=None):
    """Önden arkaya birleştirme. durdur: T < 1e-4 olunca piksel durur (kalan Gauss'lar atlanır); esik: α < 1/255 atlanır,
    α <= 0.99 kırpılır."""
    C = np.zeros((GENIS, GENIS, 3))
    T = np.ones((GENIS, GENIS))
    sayac = np.zeros((GENIS, GENIS), int)                       # pikselin işlediği Gauss sayısı
    for i in (sira if siralama is None else siralama):
        a_, b_, c_, _ = konik(S2_hepsi[i])
        dx, dy = px - uv_mu_hepsi[i, 0], py - uv_mu_hepsi[i, 1]
        G = np.exp(-0.5 * (a_ * dx * dx + 2 * b_ * dx * dy + c_ * dy * dy))
        alfa = opak[i] * G
        if esik:
            alfa = np.minimum(alfa, 0.99)
            gecerli = alfa >= 1.0 / 255.0
        else:
            gecerli = np.ones_like(alfa, bool)
        if durdur:
            gecerli &= T > 1e-4
        alfa = np.where(gecerli, alfa, 0.0)
        C += (T * alfa)[..., None] * renk[i][None, None, :]
        T = T * (1 - alfa)
        sayac += gecerli
    return C, T, sayac


Cim, Tim, say = goruntule(durdur=False, esik=False)
Cim_k, Tim_k, say_k = goruntule(durdur=True, esik=True)
print(f"eşiksiz tam birleştirme: ortalama kalan geçirgenlik = {Tim.mean():.4f}, min T = {Tim.min():.3e}")
print(f"resmî kural (α < 1/255 atla, α <= 0.99, T < 1e-4 dur): max |ΔC| = {np.abs(Cim - Cim_k).max():.2e}, ort |ΔC| = {np.abs(Cim - Cim_k).mean():.2e}")
print(f"piksel başına işlenen Gauss: eşiksiz ort = {say.mean():.1f} (en çok {say.max()}), kurallı ort = {say_k.mean():.1f} (en çok {say_k.max()})")

Cim_ters, _, _ = goruntule(durdur=False, esik=False, siralama=sira[::-1])
print(f"hata: derinlik sırası ters çevrilirse max |ΔC| = {np.abs(Cim - Cim_ters).max():.3f}, ort |ΔC| = {np.abs(Cim - Cim_ters).mean():.4f}")

# NeRF ayrık formülü ile aynı sahne: σ_i δ_i = -ln(1 - α_i)
def goruntule_nerf():
    al_l = []
    for i in sira:
        a_, b_, c_, _ = konik(S2_hepsi[i])
        dx, dy = px - uv_mu_hepsi[i, 0], py - uv_mu_hepsi[i, 1]
        al_l.append(np.clip(opak[i] * np.exp(-0.5 * (a_ * dx * dx + 2 * b_ * dx * dy + c_ * dy * dy)), 0, 1 - 1e-12))
    al_a = np.stack(al_l)                                       # (NG, H, W)
    sd_ = -np.log1p(-al_a)                                      # σ δ
    T_ = np.exp(-(np.cumsum(sd_, 0) - sd_))                     # NeRF: exp(-Σ_{j<i} σ_j δ_j)
    w_ = T_ * (1 - np.exp(-sd_))
    return (w_[..., None] * renk[sira][:, None, None, :]).sum(0)


Cim_n = goruntule_nerf()
print(f"NeRF (3) ile aynı sahne: max |C_splat - C_nerf| = {np.abs(Cim - Cim_n).max():.2e}")

# döşeme (16x16) sayımı
TS = 16
nt = GENIS // TS
yaricap = np.array([3 * math.sqrt(0.5 * (S[0, 0] + S[1, 1]) + math.sqrt(0.25 * (S[0, 0] - S[1, 1]) ** 2 + S[0, 1] ** 2)) for S in S2_hepsi])
ornek_say = 0
gorunen = 0
for i in range(NG):
    x0, x1 = uv_mu_hepsi[i, 0] - yaricap[i], uv_mu_hepsi[i, 0] + yaricap[i]
    y0, y1 = uv_mu_hepsi[i, 1] - yaricap[i], uv_mu_hepsi[i, 1] + yaricap[i]
    tx0, tx1 = max(0, int(x0 // TS)), min(nt - 1, int(x1 // TS))
    ty0, ty1 = max(0, int(y0 // TS)), min(nt - 1, int(y1 // TS))
    if tx1 >= tx0 and ty1 >= ty0:
        gorunen += 1
        ornek_say += (tx1 - tx0 + 1) * (ty1 - ty0 + 1)
print(f"döşeme: {nt}x{nt} = {nt * nt} döşeme (16x16 piksel); 3σ kutusu görüntüye değen Gauss = {gorunen}/{NG}; "
      f"sıralanacak (Gauss, döşeme) örneği = {ornek_say}; Gauss başına ort {ornek_say / max(gorunen, 1):.2f} döşeme")
print(f"3σ yarıçapı: ort {yaricap.mean():.2f}, ortanca {np.median(yaricap):.2f}, en büyük {yaricap.max():.2f} piksel")

# ================================================================ 6. Küresel harmonikler
print("\n=== 6. Küresel harmonikler (derece 0-3) ===")
xg, wg = np.polynomial.legendre.leggauss(40)                    # cos(θ) için Gauss-Legendre
phi = (np.arange(80) + 0.5) * 2 * np.pi / 80
CT, PH = np.meshgrid(xg, phi, indexing="ij")
ST = np.sqrt(1 - CT ** 2)
Dg = np.stack([ST * np.cos(PH), ST * np.sin(PH), CT], -1).reshape(-1, 3)
Wq = (wg[:, None] * np.ones((1, 80)) * (2 * np.pi / 80)).reshape(-1)
print(f"küre ağırlıklarının toplamı = {Wq.sum():.10f} (4π = {4 * math.pi:.10f})")
Bq = sh_taban(Dg)                                              # (n, 16)
Gram = (Bq * Wq[:, None]).T @ Bq
print(f"Gram matrisi ∫ Y_a Y_b dΩ ile birim matris arasındaki en büyük fark = {np.abs(Gram - np.eye(16)).max():.2e}")
print(f"Y_00 = {C0:.10f} = 1/(2 sqrt(π)) = {1 / (2 * math.sqrt(math.pi)):.10f}")

# yöne bağlı renk: tek kanal, parlak lob
nlob = np.array([0.3, 0.2, 0.93]); nlob /= np.linalg.norm(nlob)
hedef = lambda D: 0.45 + 0.35 * np.exp(6.0 * (D @ nlob - 1.0)) + 0.10 * D[..., 0]
fq = hedef(Dg) - 0.5                                            # renk = SH + 0.5 kuralı
hata_derece = []
for L in range(4):
    nb = (L + 1) ** 2
    k = (Bq[:, :nb] * Wq[:, None]).T @ fq                       # dik taban: katsayı = ∫ f Y
    yak = Bq[:, :nb] @ k
    rmse = math.sqrt((Wq * (fq - yak) ** 2).sum() / (4 * math.pi))
    hata_derece.append(rmse)
    print(f"  derece {L}: katsayı sayısı/kanal = {nb:2d}, RMSE (küre ortalaması) = {rmse:.5f}")
print(f"Gauss başına parametre: μ 3 + ölçek 3 + kuaterniyon 4 + opaklık 1 + SH 3x16 = {3 + 3 + 4 + 1 + 48}")
dyon = np.array([[0, 0, 1.0], [1.0, 0, 0], [0, 0, -1.0]])
print("bir Gauss, üç bakış yönü (SH katsayısı rastgele, seed 7):")
for dd in dyon:
    print(f"  d = {dd}: RGB = {sh_renk(sh_k[0], dd)}")
sh_el = np.array([1.0, 0.5, 0.2, 0.1])                       # k_00, k_1,z, k_2,z², k_3,z³ (tek kanal)
for dd in (np.array([0, 0, 1.0]), np.array([0, 0, -1.0])):
    Bz = sh_taban(dd)
    t_ = [Bz[0], Bz[2], Bz[6], Bz[12]]
    top = 0.5 + sum(k_ * y_ for k_, y_ in zip(sh_el, t_))
    print(f"elle SH, d = {dd}: Y = {np.round(t_, 6).tolist()}; c = 0.5 + Σ k Y = {top:.6f}")
print(f"  yalnız derece 0: RGB = {np.maximum(0, C0 * sh_k[0, 0] + 0.5)} (her yönde aynı)")

# ================================================================ 7. Yoğunluk denetimi ve kayıp
print("\n=== 7. Uyarlanır yoğunluk ve kayıp ===")
phi_b = 1.6
print(f"bölme: ölçek /{phi_b}: iki yavru hacmi / ata hacmi = 2/{phi_b}^3 = {2 / phi_b ** 3:.4f}; klon: iki Gauss = 2.0000 kat hacim")
print(f"  ata s = {s1}, yavru s = {s1 / phi_b}; yavru ortalamaları ata Gauss'tan örneklenir:")
rr = np.random.default_rng(3)
mu_ata = np.array([0.0, 0.0, 4.0])
yav = mu_ata + rr.standard_normal((2, 3)) @ np.linalg.cholesky(Sig1).T
print(f"  yavru ortalamaları = {yav.tolist()}")
for al_ in (0.9, 0.5, 0.01):
    rho = math.log(al_ / (1 - al_))
    print(f"  opaklık α = {al_:.2f}: ρ = logit α = {rho:+.4f}; dα/dρ = α(1-α) = {al_ * (1 - al_):.4f}")


def ssim_t(a, b, pen=11, sig=1.5):
    """Tek kanallı SSIM, Gauss pencereli (σ = 1,5, 11x11), sınır dışı 'valid'."""
    ax = torch.arange(pen, dtype=torch.float64) - pen // 2
    g = torch.exp(-ax ** 2 / (2 * sig ** 2)); g /= g.sum()
    k = (g[:, None] * g[None, :])[None, None]
    f = lambda x: torch.nn.functional.conv2d(x[None, None], k)[0, 0]
    ma, mb = f(a), f(b)
    va, vb, cab = f(a * a) - ma ** 2, f(b * b) - mb ** 2, f(a * b) - ma * mb
    C1_, C2_ = 0.01 ** 2, 0.03 ** 2
    return (((2 * ma * mb + C1_) * (2 * cab + C2_)) / ((ma ** 2 + mb ** 2 + C1_) * (va + vb + C2_))).mean()


hedef_im = np.clip(Cim_k, 0, 1)
gur = np.random.default_rng(11)
tahmin = np.clip(hedef_im + gur.normal(0, 0.05, hedef_im.shape), 0, 1)
a_t = torch.tensor(hedef_im.mean(-1)); b_t = torch.tensor(tahmin.mean(-1))
L1 = (a_t - b_t).abs().mean().item()
ss = ssim_t(a_t, b_t).item()
dss = (1 - ss) / 2
lam = 0.2
print(f"gürültülü kopya (σ = 0.05): L1 = {L1:.5f}; SSIM = {ss:.5f}; D-SSIM = (1 - SSIM)/2 = {dss:.5f}")
print(f"L = (1 - λ) L1 + λ L_D-SSIM = {(1 - lam) * L1 + lam * dss:.5f} (λ = {lam})")
print(f"özdeş görüntüde SSIM = {ssim_t(a_t, a_t).item():.5f}")

# ================================================================ şekiller
fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
ax[0].scatter(uv_s[:, 0], uv_s[:, 1], s=2, alpha=0.35, color="tab:blue", label="izdüşürülen MC noktaları")
for k_, rengi in ((1, "tab:red"), (2, "tab:red")):
    ev_, evec = np.linalg.eigh(S2_f1)
    aci = math.degrees(math.atan2(evec[1, 1], evec[0, 1]))
    ax[0].add_patch(Ellipse(uv_mu, 2 * k_ * math.sqrt(ev_[1]), 2 * k_ * math.sqrt(ev_[0]), angle=aci, fill=False, color=rengi, lw=1.5,
                            label="Σ' elipsi (1σ, 2σ)" if k_ == 1 else None))
ax[0].plot(*uv_mu, "k+", ms=10)
ax[0].set_aspect("equal"); ax[0].invert_yaxis(); ax[0].legend(fontsize=8); ax[0].set_xlabel("u (piksel)"); ax[0].set_ylabel("v (piksel)")
ax[0].set_title("Σ' formülü ve Monte Carlo (f = 1)")
ax[1].loglog(hata_f, hata_deger, "o-", label="||Σ_MC - Σ'|| / ||Σ'||")
ax[1].loglog(hata_f, [hata_deger[0] * (f / hata_f[0]) ** 2 for f in hata_f], "k--", lw=1, label="~ f²")
ax[1].axhline(math.sqrt(2 / N_MC), color="gray", ls=":", label="MC gürültü tabanı")
ax[1].set_xlabel("ölçek çarpanı f (Σ → f² Σ)"); ax[1].set_ylabel("göreli hata"); ax[1].legend(fontsize=8)
ax[1].set_title("Doğrusallaştırma hatası ölçekle ~f² düşer")
plt.tight_layout(); plt.savefig(CIKTI / "0028_izdusum_mc.png", dpi=110); plt.close()

fig, ax = plt.subplots(1, 3, figsize=(13, 4.2))
ax[0].imshow(np.clip(Cim_k, 0, 1)); ax[0].set_title("splat görüntüsü (300 Gauss, 64x64)")
im = ax[1].imshow(say_k, cmap="viridis"); ax[1].set_title("piksel başına işlenen Gauss"); plt.colorbar(im, ax=ax[1], fraction=0.046)
ax[2].plot(range(4), hata_derece, "o-")
ax[2].set_xticks(range(4)); ax[2].set_xlabel("SH derecesi"); ax[2].set_ylabel("RMSE (küre ortalaması)")
ax[2].set_title("Yöne bağlı rengin SH yaklaşıklığı")
for a_ in ax[:2]:
    a_.axis("off")
plt.tight_layout(); plt.savefig(CIKTI / "0028_render_sh.png", dpi=110); plt.close()
print(f"\nşekiller: {sorted(p.name for p in CIKTI.glob('0028_*.png'))}")
print(f"toplam süre {time.time() - T0:.0f} sn")
