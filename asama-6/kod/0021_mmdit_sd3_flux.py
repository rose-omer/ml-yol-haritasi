"""Ders 0021 — MMDiT: SD3 ve FLUX.1.

Zaman kuralı (bu derste, SD3 makalesi (13) gibi): z_t = (1-t) x0 + t eps; t = 0 veri, t = 1 gürültü; hedef hız eps - x0.
(Ders 0017 ile eşleme: tau = 1 - t.)
Bölümler:
  1. Elle örnekler (CPU, float64): zaman kaydırma, log-SNR, çözünürlük eşlemesi, zaman yoğunlukları ve ağırlıkları,
     QK-RMSNorm, üç tokenlık ortak dikkat.
  2. Zaman kaydırma ve örnekleme doğrulaması: diffusers FlowMatchEulerDiscreteScheduler ile eşitlik, sabit görüntü
     tahmincisi (Monte Carlo), kayıp ağırlığı özdeşliği (11)->(12), yoğunlukların normalizasyonu.
  3. MMDiT bloğu: ortak dikkat = dört parçalı dikkat; ağırlıklar bağlanınca Ders 0020'nin DiT bloğu; başlangıçta kimlik;
     çift yönlü bilgi akışı; parametre ve MAC formülü.
  4. QK-normalizasyonu: dikkat logitinin büyümesi.
  5. Boyutlar: SD3 d = 24 ve d = 38, FLUX.1 sınıf varsayılanları (diffusers, meta aygıtı: ağırlık indirilmez).
  6. Ders 0018 gizillerinde (MNIST VAE, 1x4x4) metin-koşullu küçük MMDiT eğitimi: zaman örnekleyicileri, boyut
     ölçekleme eğrisi, kaydırmalı örnekleme, QK-norm açık/kapalı, dikkat kütlesi.
  7. Şekiller; sınav ve alıştırma sayıları.
Ders 0020'den yama, sin-cos, modulate, SonKatman, DiTBlok; Ders 0018'den VAE ve FID düzeni içe aktarılır.
Çalıştırma (GPU kuralı):
  python araclar/gpu_calistir.py asama-5/.venv-gpu/Scripts/python.exe -X utf8 asama-6/kod/0021_mmdit_sd3_flux.py > asama-6/kod/cikti/0021_cikti.txt
"""
import copy
import importlib.util
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

KOK = Path(__file__).resolve().parent
CIKTI = KOK / "cikti"
CIKTI.mkdir(exist_ok=True)
sys.stdout.reconfigure(encoding="utf-8")
T0 = time.time()
CIHAZ = "cuda" if torch.cuda.is_available() else "cpu"
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def yukle(ad, dosya):
    s = importlib.util.spec_from_file_location(ad, KOK / dosya)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


d20 = yukle("d20", "0020_dit_adaln_zero.py")      # yamala, sincos_2d, modulate, SonKatman, DiTBlok, veri_hazirla
d18, v3, d9 = d20.d18, d20.v3, d20.d9
baslik, tohum_sabitle = d20.baslik, d20.tohum_sabitle
modulate, sincos_2d, SonKatman, yamala, yama_geri = d20.modulate, d20.sincos_2d, d20.SonKatman, d20.yamala, d20.yama_geri

# ---------------------------------------------------------------- ayarlar (tek yerde)
ADIM = int(sys.argv[1]) if len(sys.argv) > 1 else 1200       # eğitim adımı (her model)
BATCH, LR, ISINMA, EMA = 2048, 1e-3, 100, 0.995
N_FID, EULER_ADIM = 10000, 20
I_GIZIL, C_GIZIL = 4, 1                                       # 16 boyutlu gizil -> 1 x 4 x 4, p = 1 -> 16 görüntü tokenı
L_METIN, KELIME, BOS = 3, 15, 14                              # 3 metin tokenı; sözlük: 0-9 rakam, 10-11 çift/tek, 12-13 küçük/büyük, 14 boş
SINIF_DUSUR = 0.1


# ====================================================================== zaman: kaydırma ve örnekleyiciler
def kaydir(t, s):
    """SD3 (23): t' = s t / (1 + (s-1) t); s = sqrt(m/n)."""
    return s * t / (1.0 + (s - 1.0) * t)


def log_snr(t):
    """lambda_t = log(a^2/b^2) = 2 log((1-t)/t) (rectified flow: a = 1-t, b = t)."""
    return 2.0 * np.log((1.0 - t) / t)


def pi_ln(t, m=0.0, s=1.0):
    """SD3 (19): logit-normal yoğunluğu."""
    lg = np.log(t / (1.0 - t))
    return np.exp(-(lg - m) ** 2 / (2 * s * s)) / (s * math.sqrt(2 * math.pi) * t * (1.0 - t))


def f_mode(u, s):
    """SD3 (20)."""
    return 1.0 - u - s * (np.cos(np.pi / 2 * u) ** 2 - 1.0 + u)


def f_mode_ters(t, s):
    """u = f_mode^{-1}(t), ikiye bölme (f azalan: f(0) = 1, f(1) = 0)."""
    t = np.atleast_1d(np.asarray(t, dtype=np.float64))
    lo, hi = np.zeros_like(t), np.ones_like(t)
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        art = f_mode(mid, s) < t
        hi = np.where(art, mid, hi)
        lo = np.where(art, lo, mid)
    return 0.5 * (lo + hi)


def pi_mode(t, s):
    """SD3: pi_mode(t; s) = |d f_mode^{-1}(t) / dt| = 1 / |f_mode'(u)|, u = f_mode^{-1}(t)."""
    u = f_mode_ters(t, s)
    df = -1.0 - s * (1.0 - np.pi / 2 * np.sin(np.pi * u))
    return 1.0 / np.abs(df)


def pi_cosmap(t):
    """SD3 (22)."""
    return 2.0 / (math.pi - 2 * math.pi * t + 2 * math.pi * t * t)


def pi_agirlik(t, pi):
    """SD3 (18): w^pi_t = t/(1-t) pi(t)."""
    return t / (1.0 - t) * pi


def t_uniform(B, g):
    return torch.rand(B, device=CIHAZ, generator=g, dtype=torch.float64)


def t_lognorm(B, g, m=0.0, s=1.0):
    return torch.sigmoid(m + s * torch.randn(B, device=CIHAZ, generator=g, dtype=torch.float64))


def t_mode(B, g, s=1.29):
    u = torch.rand(B, device=CIHAZ, generator=g, dtype=torch.float64)
    return 1.0 - u - s * (torch.cos(math.pi / 2 * u) ** 2 - 1.0 + u)


def t_cosmap(B, g):
    u = torch.rand(B, device=CIHAZ, generator=g, dtype=torch.float64)
    return 1.0 - 1.0 / (torch.tan(math.pi / 2 * u) + 1.0)


ORNEKLEYICI = {"uniform": t_uniform,
               "lognorm(0,1)": lambda B, g: t_lognorm(B, g, 0.0, 1.0),
               "lognorm(1,0.6)": lambda B, g: t_lognorm(B, g, 1.0, 0.6),
               "mode(1.29)": lambda B, g: t_mode(B, g, 1.29)}


def takvim(n, s):
    """Euler takvimi: t_0 = 1 (gürültü) -> t_n = 0 (veri); kaydırmadan sonra (n + 1 değer)."""
    t = np.linspace(1.0, 0.0, n + 1)
    return kaydir(t, s)


# ====================================================================== MMDiT
# >>> mmdit
class RMSNorm(nn.Module):
    """RMSNorm (Zhang ve Sennrich 2019), öğrenilen ölçek: x / sqrt(mean(x^2) + eps) * w; son eksende."""

    def __init__(self, dh, eps=1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(dh))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.w


class Akim(nn.Module):
    """Bir modalitenin (görüntü ya da metin) kendi ağırlıkları: LN, modülasyon (6 d), qkv, çıkış, MLP, isteğe bağlı QK-RMSNorm."""

    def __init__(self, d, bas, qk_norm):
        super().__init__()
        self.bas = bas
        self.n1 = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.n2 = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.mod = nn.Sequential(nn.SiLU(), nn.Linear(d, 6 * d))
        self.qkv = nn.Linear(d, 3 * d)
        self.cik = nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(approximate="tanh"), nn.Linear(4 * d, d))
        self.qn = RMSNorm(d // bas) if qk_norm else nn.Identity()
        self.kn = RMSNorm(d // bas) if qk_norm else nn.Identity()

    def qkv_ayir(self, h):
        B, T, d = h.shape
        q, k, v = self.qkv(h).reshape(B, T, 3, self.bas, d // self.bas).permute(2, 0, 3, 1, 4)    # (B, bas, T, dh)
        return self.qn(q), self.kn(k), v


class MMBlok(nn.Module):
    """SD3 Şekil 2b: iki akış, ayrı ağırlık; q, k, v dizi ekseninde birleştirilir, tek dikkat; çıktı ayrılır."""

    def __init__(self, d, bas, qk_norm=True):
        super().__init__()
        self.bas = bas
        self.x = Akim(d, bas, qk_norm)          # görüntü akışı
        self.m = Akim(d, bas, qk_norm)          # metin akışı
        self.kaydet = False
        self.son_agirlik = None

    def forward(self, x, m, c):
        """x: (B, T, d) görüntü; m: (B, L, d) metin; c: (B, d) = t gömmesi + havuzlanmış metin. Sıra: [metin, görüntü]."""
        B, T, d = x.shape
        L = m.shape[1]
        kx1, sx1, gx1, kx2, sx2, gx2 = self.x.mod(c).chunk(6, dim=1)
        km1, sm1, gm1, km2, sm2, gm2 = self.m.mod(c).chunk(6, dim=1)
        qx, kx, vx = self.x.qkv_ayir(modulate(self.x.n1(x), kx1, sx1))
        qm, km, vm = self.m.qkv_ayir(modulate(self.m.n1(m), km1, sm1))
        q, k, v = (torch.cat([a, b], dim=2) for a, b in ((qm, qx), (km, kx), (vm, vx)))      # (B, bas, L+T, dh)
        if self.kaydet:
            self.son_agirlik = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1]), dim=-1).detach()
        o = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, L + T, d)
        om, ox = o[:, :L], o[:, L:]
        x = x + gx1[:, None] * self.x.cik(ox)
        m = m + gm1[:, None] * self.m.cik(om)
        x = x + gx2[:, None] * self.x.mlp(modulate(self.x.n2(x), kx2, sx2))
        m = m + gm2[:, None] * self.m.mlp(modulate(self.m.n2(m), km2, sm2))
        return x, m


class MMDiT(nn.Module):
    """Küçük MMDiT: görüntü akışı = yama gömmesi + sin-cos konum; metin akışı = sözcük gömmesi + öğrenilen konum;
    c = t gömmesi + havuzlanmış metin (SD3 Şekil 2a'daki c_vec rolü). Son katman yalnız görüntü tokenlarını çözer."""

    def __init__(self, d=64, derinlik=4, bas=4, qk_norm=True, I=I_GIZIL, C=C_GIZIL, p=1):
        super().__init__()
        assert d % 4 == 0 and d % bas == 0
        self.I, self.C, self.p = I, C, p
        self.yama = nn.Linear(p * p * C, d)
        self.register_buffer("pos", torch.tensor(sincos_2d(d, I // p), dtype=torch.float32)[None])
        self.kelime = nn.Embedding(KELIME, d)
        self.mpos = nn.Parameter(torch.zeros(1, L_METIN, d))
        self.t_gom = nn.Sequential(nn.Linear(256, d), nn.SiLU(), nn.Linear(d, d))
        self.havuz = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
        self.bloklar = nn.ModuleList([MMBlok(d, bas, qk_norm) for _ in range(derinlik)])
        self.son = SonKatman(d, p, C, True)
        self.baslat()

    def baslat(self):
        for mod in self.modules():
            if isinstance(mod, nn.Linear):
                nn.init.xavier_uniform_(mod.weight)
                nn.init.zeros_(mod.bias)
        nn.init.normal_(self.kelime.weight, std=0.02)
        nn.init.normal_(self.mpos, std=0.02)
        for b in self.bloklar:                         # adaLN-Zero: iki akışta da kapılar (2. ve 5. dilim) sıfır
            for ak in (b.x, b.m):
                d = ak.mod[1].weight.shape[1]
                for a in (2, 5):
                    nn.init.zeros_(ak.mod[1].weight[a * d:(a + 1) * d])
                    nn.init.zeros_(ak.mod[1].bias[a * d:(a + 1) * d])
        nn.init.zeros_(self.son.lin.weight)
        nn.init.zeros_(self.son.lin.bias)

    def forward(self, z, t, yazi):
        """z: (B, C, I, I); t in [0, 1] (t = 1 gürültü); yazi: (B, L) tamsayı tokenlar (BOS = boş)."""
        x = self.yama(yamala(z, self.p)) + self.pos
        m = self.kelime(yazi) + self.mpos
        c = self.t_gom(d9.zaman_gommesi(1000.0 * t, 256)) + self.havuz(m.mean(1))
        T = x.shape[1]
        for b in self.bloklar:
            x, m = b(x, m, c)
        return yama_geri(self.son(x[:, :T], c), self.p, self.C)
# <<< mmdit


def yazi_ver(y):
    """Oyuncak yazı: [rakam, çift/tek, küçük/büyük] = [y, 10 + y%2, 12 + (y >= 5)]."""
    return torch.stack([y, 10 + y % 2, 12 + (y >= 5).long()], dim=1)


def parametre(m):
    return sum(q.numel() for q in m.parameters())


def blok_parametre(d, dh):
    """İki akışlı bloğun parametre sayısı (QK-norm dahil): akış başına 18 d^2 + 15 d + 2 dh."""
    return 2 * (18 * d * d + 15 * d + 2 * dh)


def mac_blok(T, L, d, ortak=True):
    """Bir bloğun örnek başına çarpma-toplama sayısı. Doğrusal: her token için qkv + çıkış + MLP = 12 d^2; modülasyon 2 x 6 d^2;
    dikkat: QK^T ve AV = 2 (L+T)^2 d."""
    n = T + L
    return 12 * n * d * d + (12 * d * d if ortak else 6 * d * d) + 2 * n * n * d


# ====================================================================== 1. elle örnekler
def elle():
    baslik("1. Elle örnekler (CPU, float64)")
    print("(a) Zaman kaydırma t' = s t / (1 + (s-1) t) ve log-SNR (SD3 (23), (24), (25)):")
    for s, t in ((3.0, 0.5), (3.0, 0.25), (3.0, 0.9), (2.0, 0.5)):
        tp = kaydir(t, s)
        print(f"    s = {s}, t = {t}: pay {s * t:.4f}, payda {1 + (s - 1) * t:.4f}, t' = {tp:.6f}; "
              f"lambda_t = {log_snr(t):+.5f}, lambda_t' = {log_snr(tp):+.5f}, lambda_t - 2 ln s = {log_snr(t) - 2 * math.log(s):+.5f}")
    print("(b) Çözünürlük eşlemesi: sabit görüntü c, n piksel; sigma(t, n) = t/(1-t) 1/sqrt(n) (SD3 §5.3.2):")
    n, m_, tn = 65536, 1048576, 0.5
    a = math.sqrt(m_ / n)
    tm = kaydir(tn, a)
    sg = lambda t, k: t / (1 - t) / math.sqrt(k)
    print(f"    n = {n} (256x256), m = {m_} (1024x1024): m/n = {m_ // n}, s = sqrt(m/n) = {a:.1f}; t_n = {tn}")
    print(f"    sigma(t_n, n) = {tn}/{1 - tn} / {math.sqrt(n):.0f} = {sg(tn, n):.8f}")
    print(f"    t_m = {a} x {tn} / (1 + {a - 1} x {tn}) = {a * tn:.4f} / {1 + (a - 1) * tn:.4f} = {tm:.6f}")
    print(f"    sigma(t_m, m) = {tm:.4f}/{1 - tm:.4f} / {math.sqrt(m_):.0f} = {sg(tm, m_):.8f}  (eşit mi: {abs(sg(tm, m_) - sg(tn, n)) < 1e-12})")
    print(f"    SD3'ün seçtiği s = 3 (4 değil): t_n = 0.5 -> t_m = {kaydir(0.5, 3.0):.4f}")

    print("(a2) Yön hatası: formül t = 1 gürültü kuralı içindir. Lipman kuralında (tau = 1 - t, tau = 1 veri) formülü tau'ya doğrudan uygulamak ters yöne kaydırır:")
    t5 = np.linspace(1.0, 0.0, 5)
    dogru = kaydir(t5, 3.0)
    ters = 1.0 - kaydir(1.0 - t5, 3.0)
    print(f"    t (düzgün, 4 adım)      = {[round(float(v), 4) for v in t5]}")
    print(f"    doğru (s = 3)           = {[round(float(v), 4) for v in dogru]}; t >= 0,5 olan nokta sayısı {int((dogru >= 0.5).sum())}")
    print(f"    yanlış (tau'ya uygula)  = {[round(float(v), 4) for v in ters]}; t >= 0,5 olan nokta sayısı {int((ters >= 0.5).sum())}")
    print("(c) Zaman yoğunlukları ve ağırlıklar (t = 0,5 ve t = 0,9):")
    for t in (0.5, 0.9):
        lg = math.log(t / (1 - t))
        pl = pi_ln(t, 0.0, 1.0)
        print(f"    logit-normal(0, 1), t = {t}: logit = {lg:.5f}; exp(-logit^2/2) = {math.exp(-lg * lg / 2):.6f}; "
              f"1/(sqrt(2 pi) t (1-t)) = {1 / (math.sqrt(2 * math.pi) * t * (1 - t)):.6f}; pi = {pl:.6f}; w = t/(1-t) pi = {pi_agirlik(t, pl):.6f}")
    print(f"    cosmap, t = 0,5: pi = 2 / (pi - pi + pi/2) = {pi_cosmap(0.5):.6f}; f(u = 0,5) = 1 - 1/(tan(pi/4) + 1) = {1 - 1 / (math.tan(math.pi / 4) + 1):.4f}")
    s = 1.29
    fp = -1 - s * (1 - math.pi / 2)
    print(f"    mode(s = 1,29), t = 0,5 (u = 0,5): f'(u) = -1 - s (1 - pi/2 sin(pi u)) = {fp:.6f}; pi_mode = 1/|f'| = {1 / abs(fp):.6f}; kod: {pi_mode(0.5, s)[0]:.6f}")
    print(f"    uniform: pi = 1; w(0,9) = 9, w(0,5) = 1, w(0,1) = {1 / 9:.4f}")

    print("(d) QK-RMSNorm, d_h = 2, ölçek w = 1: q = (3, 4):")
    q = torch.tensor([3.0, 4.0], dtype=torch.float64)
    ms = q.pow(2).mean()
    qn = q * torch.rsqrt(ms + 1e-6)
    print(f"    ortalama kare = (9 + 16)/2 = {ms.item():.4f}; rms = {ms.sqrt().item():.5f}; q_norm = {[round(v, 5) for v in qn.tolist()]}; "
          f"||q_norm||^2 = {qn.pow(2).sum().item():.5f} (= d_h = 2)")
    print(f"    iki normlanmış vektör için |q.k|/sqrt(d_h) <= d_h/sqrt(d_h) = sqrt(d_h) = {math.sqrt(2):.5f}")

    print("(e) Üç tokenlık ortak dikkat: 1 metin (m), 2 görüntü (a, b); d = d_h = 2, tek kafa:")
    h_m = torch.tensor([[1.0, 2.0]], dtype=torch.float64)
    h_x = torch.tensor([[2.0, 1.0], [1.0, 1.0]], dtype=torch.float64)
    Wm_qk, Wm_v = torch.eye(2, dtype=torch.float64), torch.eye(2, dtype=torch.float64)
    Wx_qk = torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=torch.float64)
    Wx_v = torch.diag(torch.tensor([1.0, 2.0], dtype=torch.float64))
    q = torch.cat([h_m @ Wm_qk, h_x @ Wx_qk])
    k = q.clone()
    v = torch.cat([h_m @ Wm_v, h_x @ Wx_v])
    print(f"    metin ağırlıkları: W_q = W_k = W_v = I; görüntü: W_q = W_k = [[0,1],[1,0]], W_v = diag(1, 2)")
    print(f"    q = k = {q.tolist()}; v = {v.tolist()}")
    S = q @ k.T / math.sqrt(2)
    print(f"    puan q k^T / sqrt(2) =")
    for r in S.tolist():
        print(f"      {[round(x, 4) for x in r]}")
    A = torch.softmax(S, dim=-1)
    print("    softmax satırları (sıra: m, a, b):")
    for r in A.tolist():
        print(f"      {[round(x, 4) for x in r]}  (toplam {sum(r):.4f})")
    o = A @ v
    print(f"    çıktı A v = {[[round(x, 4) for x in r] for r in o.tolist()]}")
    print(f"    dört parça: metin->metin {A[0, 0]:.4f}, metin->görüntü {A[0, 1:].sum():.4f}; "
          f"görüntü->metin {A[1:, 0].mean():.4f} (a: {A[1, 0]:.4f}, b: {A[2, 0]:.4f}), görüntü->görüntü {A[1:, 1:].sum(1).mean():.4f}")
    S2 = (q[1:] @ k[1:].T) / math.sqrt(2)
    A2 = torch.softmax(S2, dim=-1)
    print(f"    metin yok (yalnız görüntü dikkati): a satırı {[round(x, 4) for x in A2[0].tolist()]}; metinle: a satırında görüntü payı {A[1, 1:].sum():.4f}")


# ====================================================================== 2. zaman doğrulaması
def zaman_dogrula():
    baslik("2. Zaman kaydırma, örnekleyiciler ve ağırlıklar: doğrulama")
    from diffusers import FlowMatchEulerDiscreteScheduler
    from diffusers.pipelines.flux.pipeline_flux import calculate_shift
    print("(a) diffusers FlowMatchEulerDiscreteScheduler(shift = s).sigmas ile kaydir(): sınıf ham sigmaları linspace(1, sigma_min) alır (sigma_min kaydırılmış değerdir), sonra kaydırır:")
    for n in (4, 10, 28):
        for s in (1.0, 3.0, 5.0):
            sk = FlowMatchEulerDiscreteScheduler(shift=s)
            sk.set_timesteps(n)
            taban = np.linspace(1.0, float(sk.sigma_min), n)
            fark = np.abs(sk.sigmas.numpy().astype(np.float64)[:-1] - kaydir(taban, s)).max()
            print(f"    n = {n:2d}, s = {s}: sigma_min = {float(sk.sigma_min):.6f}; en büyük |fark| = {fark:.2e}")
    s3 = FlowMatchEulerDiscreteScheduler(shift=3.0)
    s3.set_timesteps(4)
    print(f"    n = 4, s = 3: sigmalar = {[round(float(x), 4) for x in s3.sigmas]}; kaydirma = {[round(float(x), 4) for x in kaydir(np.linspace(1.0, 0.0, 5), 3.0)]} (bu derste linspace(1, 0) kullanılır)")
    s1 = FlowMatchEulerDiscreteScheduler(shift=1.0)
    print("(b) FLUX dinamik kaydırma: mu = calculate_shift(görüntü token sayısı); üstel kaydırma sigma = 1 ise t' = e^mu t / (1 + (e^mu - 1) t):")
    sd = FlowMatchEulerDiscreteScheduler(use_dynamic_shifting=True, base_shift=0.5, max_shift=1.15)
    for H in (256, 512, 1024):
        tok = (H // 16) ** 2
        mu = calculate_shift(tok)
        sd.set_timesteps(10, mu=mu)
        s1.set_timesteps(10)
        fark = np.abs(sd.sigmas.numpy().astype(np.float64) - kaydir(s1.sigmas.numpy().astype(np.float64), math.exp(mu))).max()
        print(f"    {H}x{H}: {tok} token, mu = {mu:.5f}, s = e^mu = {math.exp(mu):.5f}; sigmalar ile en büyük |fark| = {fark:.2e}")
    print("(c) Sabit görüntü tahmincisi (Monte Carlo, 40000 deneme): std(c_hat) = t/(1-t)/sqrt(n):")
    g = torch.Generator(device="cpu").manual_seed(0)
    for n, t in ((64, 0.5), (256, 0.5), (1024, 0.5), (64, 0.8)):
        z = (1 - t) * 1.0 + t * torch.randn(40000, n, generator=g, dtype=torch.float64)
        ch = z.mean(1) / (1 - t)
        print(f"    n = {n:4d}, t = {t}: ölçülen {ch.std().item():.5f}, formül {t / (1 - t) / math.sqrt(n):.5f}, ortalama c_hat {ch.mean().item():.4f}")
    n, m_, tn = 64, 256, 0.5
    tm = kaydir(tn, math.sqrt(m_ / n))
    z1 = (1 - tn) + tn * torch.randn(40000, n, generator=g, dtype=torch.float64)
    z2 = (1 - tm) + tm * torch.randn(40000, m_, generator=g, dtype=torch.float64)
    print(f"    eşleme n = {n} -> m = {m_}, s = 2: t_n = {tn} -> t_m = {tm:.5f}; std(c_hat): {(z1.mean(1) / (1 - tn)).std().item():.5f} ve {(z2.mean(1) / (1 - tm)).std().item():.5f}")
    print("(d) Kayıp ağırlığı özdeşliği (SD3 (11) -> (12)): ||v - u||^2 = (b_t lambda'_t / 2)^2 ||eps_theta - eps||^2, a = 1-t, b = t:")
    g2 = torch.Generator().manual_seed(1)
    for t in (0.2, 0.5, 0.8):
        x0, eps, v = (torch.randn(8, dtype=torch.float64, generator=g2) for _ in range(3))
        a, b, ap, bp = 1 - t, t, -1.0, 1.0
        lam_p = 2 * (ap / a - bp / b)
        zt = a * x0 + b * eps
        u = ap / a * zt - b / 2 * lam_p * eps               # (10)
        eps_th = -2.0 / (lam_p * b) * (v - ap / a * zt)     # eps_theta tanımı
        sol = ((v - u) ** 2).sum()
        sag = (b * lam_p / 2) ** 2 * ((eps_th - eps) ** 2).sum()
        print(f"    t = {t}: u == eps - x0: {bool(torch.allclose(u, eps - x0))}; sol {sol.item():.6f} sağ {sag.item():.6f}; "
              f"lambda' = {lam_p:.4f} = -2/(t(1-t)) = {-2 / (t * (1 - t)):.4f}; katsayı {(b * lam_p / 2) ** 2:.4f} = 1/(1-t)^2 = {1 / (1 - t) ** 2:.4f}")
    print("(e) Yoğunluk normalizasyonu (kuadratür, 400000 nokta) ve örnekleyici histogramı (200000 örnek, KS uzaklığı):")
    t = np.linspace(1e-6, 1 - 1e-6, 400000)
    dt = t[1] - t[0]
    for ad, pdf in (("logit-normal(0,1)", pi_ln(t, 0, 1)), ("logit-normal(1,0.6)", pi_ln(t, 1, 0.6)),
                    ("logit-normal(0.5,0.6)", pi_ln(t, 0.5, 0.6)), ("mode(1.29)", pi_mode(t, 1.29)), ("cosmap", pi_cosmap(t))):
        print(f"    {ad:22s}: integral = {pdf.sum() * dt:.5f}; maksimum {pdf.max():.4f}; pi(0,02) = {np.interp(0.02, t, pdf):.4f}, pi(0,5) = {np.interp(0.5, t, pdf):.4f}")
    N = 200000
    from math import erf
    cdfs = {"logit-normal(0,1)": lambda x: 0.5 * (1 + np.vectorize(erf)(np.log(x / (1 - x)) / math.sqrt(2))),
            "cosmap": lambda x: 2 / math.pi * np.arctan(x / (1 - x))}
    for ad, fn in (("logit-normal(0,1)", ORNEKLEYICI["lognorm(0,1)"]), ("cosmap", t_cosmap)):
        ks = []
        for tohum in range(5):
            gg = torch.Generator(device=CIHAZ).manual_seed(tohum)
            x = np.sort(fn(N, gg).cpu().numpy())
            ks.append(np.abs(np.arange(1, N + 1) / N - cdfs[ad](np.clip(x, 1e-9, 1 - 1e-9))).max())
        print(f"    {ad:22s}: KS uzaklığı, 5 tohum: {[round(float(v), 5) for v in ks]}; %5 kritik değer 1,36/sqrt(N) = {1.36 / math.sqrt(N):.5f}")
    gg = torch.Generator(device=CIHAZ).manual_seed(0)
    x = np.sort(t_mode(N, gg, 1.29).cpu().numpy())
    ecdf = np.arange(1, N + 1) / N
    print(f"    {'mode(1.29)':22s}: KS uzaklığı = {np.abs(ecdf - (1.0 - f_mode_ters(x, 1.29))).max():.5f} (CDF(t) = 1 - f^-1(t); %5 kritik değer {1.36 / math.sqrt(N):.5f}); f_mode monoton azalan: {bool(np.all(np.diff(f_mode(np.linspace(0, 1, 1001), 1.29)) < 0))}")
    print("(f) Ağırlıklar w^pi_t = t/(1-t) pi(t) (SD3 (18)):")
    ts = np.array([0.05, 0.1, 0.3, 0.5, 0.7, 0.9, 0.95])
    print("    t              " + "  ".join(f"{x:6.2f}" for x in ts))
    for ad, pi in (("uniform", np.ones_like(ts)), ("lognorm(0,1)", pi_ln(ts, 0, 1)), ("lognorm(1,0.6)", pi_ln(ts, 1, 0.6)),
                   ("mode(1.29)", pi_mode(ts, 1.29)), ("cosmap", pi_cosmap(ts))):
        print(f"    {ad:14s} " + "  ".join(f"{x:6.3f}" for x in pi_agirlik(ts, pi)))
    return


# ====================================================================== 3. MMDiT doğrulaması
def mmdit_dogrula():
    baslik("3. MMDiT bloğu: doğrulama")
    torch.manual_seed(0)
    d, bas, B, T, L = 32, 4, 3, 16, 5
    print(f"(a) Ağırlıklar bağlanınca MMDiT bloğu = Ders 0020'nin adaLN-Zero DiT bloğu, birleşik dizide (d = {d}, T = {T}, L = {L}, float64):")
    dit = d20.DiTBlok(d, bas, "adaln_sifir").double()
    mm = MMBlok(d, bas, qk_norm=False).double()
    for ak in (mm.x, mm.m):
        ak.qkv.load_state_dict(dit.dikkat.qkv.state_dict())
        ak.cik.load_state_dict(dit.dikkat.cik.state_dict())
        ak.mlp.load_state_dict(dit.mlp.state_dict())
        ak.mod.load_state_dict(dit.mod.state_dict())
    x = torch.randn(B, T, d, dtype=torch.float64)
    m = torch.randn(B, L, d, dtype=torch.float64)
    c = torch.randn(B, d, dtype=torch.float64)
    with torch.no_grad():
        xo, mo = mm(x, m, c)
        ref = dit(torch.cat([m, x], dim=1), c)
    print(f"    en büyük |fark| görüntü: {(xo - ref[:, L:]).abs().max().item():.2e}; metin: {(mo - ref[:, :L]).abs().max().item():.2e}")
    # bağlı değilken fark
    mm2 = MMBlok(d, bas, qk_norm=False).double()
    with torch.no_grad():
        torch.manual_seed(5)
        for ak in (mm2.x, mm2.m):
            for q_ in ak.parameters():
                q_.copy_(torch.randn_like(q_) * 0.2)
        xo2, mo2 = mm2(x, m, c)
    print(f"    ağırlıklar ayrıyken (rastgele) aynı karşılaştırma: görüntü fark {(xo2 - ref[:, L:]).abs().max().item():.3f}")

    print("(b) Dört parçalı dikkat elle: puan bloklarını ayrı ayrı yaz, tek softmax al; SDPA ile karşılaştır:")
    blok = MMBlok(d, bas, qk_norm=True).double()
    for q_ in blok.parameters():
        q_.data.normal_(0, 0.2)
    with torch.no_grad():
        qx, kx, vx = blok.x.qkv_ayir(modulate(blok.x.n1(x), *blok.x.mod(c).chunk(6, 1)[:2]))
        qm, km, vm = blok.m.qkv_ayir(modulate(blok.m.n1(m), *blok.m.mod(c).chunk(6, 1)[:2]))
        dh = d // bas
        s_mm, s_mx = qm @ km.transpose(-1, -2), qm @ kx.transpose(-1, -2)
        s_xm, s_xx = qx @ km.transpose(-1, -2), qx @ kx.transpose(-1, -2)
        ust = torch.cat([s_mm, s_mx], -1)
        alt = torch.cat([s_xm, s_xx], -1)
        A = torch.softmax(torch.cat([ust, alt], -2) / math.sqrt(dh), dim=-1)
        v = torch.cat([vm, vx], 2)
        el = A @ v
        sd = F.scaled_dot_product_attention(torch.cat([qm, qx], 2), torch.cat([km, kx], 2), v)
    print(f"    puan matrisi şekli: ({L + T}, {L + T}) = [[{L}x{L}, {L}x{T}], [{T}x{L}, {T}x{T}]]; en büyük |elle - SDPA| = {(el - sd).abs().max().item():.2e}")
    print(f"    her satırın toplamı 1: {bool(torch.allclose(A.sum(-1), torch.ones_like(A.sum(-1))))}")

    print("(c) Başlangıçta kimlik ve ilk gradyan (tam model, d = 64, derinlik 4):")
    tohum_sabitle(0)
    net = MMDiT(64, 4, 4).to(CIHAZ)
    z = torch.randn(8, 1, 4, 4, device=CIHAZ)
    t = torch.rand(8, device=CIHAZ)
    yz = yazi_ver(torch.randint(0, 10, (8,), device=CIHAZ))
    with torch.no_grad():
        cikis = net(z, t, yz)
    print(f"    çıktı şekli {tuple(cikis.shape)}; başlangıçta |çıktı| en büyük = {cikis.abs().max().item():.1e} (son doğrusal katman sıfır)")
    net.son.lin.weight.data.normal_(0, 0.02)                                 # son katmanı aç: bloklar için gradyan görülsün
    hedef = torch.randn_like(z)
    kayip = ((net(z, t, yz) - hedef) ** 2).mean()
    kayip.backward()
    sifir_kapi = net.bloklar[0].x.mod[1].weight.grad.chunk(6, 0)
    print(f"    blok 0 görüntü modülasyonu: kapı (alfa) satır gradyan normu {sifir_kapi[2].norm().item():.4f} (sıfır değil: kapı öğrenebilir); "
          f"metin kapısı {net.bloklar[0].m.mod[1].weight.grad.chunk(6, 0)[2].norm().item():.4f}")
    g_x = [b.x.mod[1].weight.grad.chunk(6, 0)[2].norm().item() for b in net.bloklar]
    g_m = [b.m.mod[1].weight.grad.chunk(6, 0)[2].norm().item() for b in net.bloklar]
    print(f"    dikkat kapısı gradyan normu, blok 0..3: görüntü {[round(v, 4) for v in g_x]}; metin {[round(v, 4) for v in g_m]}")
    print(f"    qkv gradyan normu blok 0 (kapı sıfırken dikkat çıkışı etkisiz, gradyan 0): görüntü {net.bloklar[0].x.qkv.weight.grad.norm().item():.2e}, metin {net.bloklar[0].m.qkv.weight.grad.norm().item():.2e}")

    print("(d) Çift yönlü bilgi akışı (kapıları aç, rastgele ağırlık, d = 32, 2 blok): metin değişince görüntü, görüntü değişince metin değişir:")
    torch.manual_seed(1)
    net2 = MMDiT(32, 2, 4).to(CIHAZ)
    for q_ in net2.parameters():
        q_.data.normal_(0, 0.15)
    mod_ = net2.bloklar[0]
    with torch.no_grad():
        x = net2.yama(yamala(z, 1)) + net2.pos
        m1 = net2.kelime(yz) + net2.mpos
        m2 = net2.kelime((yz + 1) % KELIME) + net2.mpos
        c = net2.t_gom(d9.zaman_gommesi(1000.0 * t, 256))
        xa, ma = mod_(x, m1, c)
        xb, mb = mod_(x, m2, c)
        xc, mc = mod_(x + 0.5 * torch.randn_like(x), m1, c)
    print(f"    metni değiştir: görüntü çıktısı değişimi {(xa - xb).abs().mean().item():.4f} (metin çıktısı {(ma - mb).abs().mean().item():.4f})")
    print(f"    görüntüyü değiştir: metin çıktısı değişimi {(ma - mc).abs().mean().item():.4f} (görüntü {(xa - xc).abs().mean().item():.4f})")

    print("(d2) Son bloğun metin akışı çıktısı hiçbir yerde kullanılmaz (son katman yalnız görüntü tokenlarını okur); rastgele ağırlık, 2 blok, bir geri geçiş:")
    net2.zero_grad()
    hedef2 = torch.randn_like(z)
    ((net2(z, t, yz) - hedef2) ** 2).mean().backward()
    gn = lambda q_: 0.0 if q_.grad is None else q_.grad.norm().item()          # kullanılmayan parametrenin gradyanı yok (None) = 0
    for i, b in enumerate(net2.bloklar):
        print(f"    blok {i}: metin çıkış katmanı grad {gn(b.m.cik.weight):.4f}; metin MLP grad {gn(b.m.mlp[0].weight):.4f}; "
              f"metin qkv grad {gn(b.m.qkv.weight):.4f}; görüntü çıkış grad {gn(b.x.cik.weight):.4f}")
    print("(e) Parametre ve MAC formülü:")
    for d_, b_ in ((32, 4), (64, 4), (96, 6)):
        blok = MMBlok(d_, b_, True)
        print(f"    d = {d_}, kafa {b_}: sayılan {parametre(blok):,}; formül 2 (18 d^2 + 15 d + 2 d_h) = {blok_parametre(d_, d_ // b_):,}; DiT bloğunun (adaLN-Zero) iki katı: {2 * parametre(d20.DiTBlok(d_, b_, 'adaln_sifir')):,} (QK-norm ağırlığı hariç)")
    d_, T_, L_ = 1536, 4096, 154
    mm_ = mac_blok(T_, L_, d_, ortak=False)
    dit_ = mac_blok(T_, 0, d_, ortak=True) - 12 * d_ * d_ + 6 * d_ * d_
    print(f"    SD3 d = 24 ölçeği (d = {d_}, 1024x1024: T = {T_}, L = {L_}): MMDiT blok {mm_ / 1e9:.2f} GMAC; yalnız görüntü DiT bloğu {dit_ / 1e9:.2f} GMAC; "
          f"oran {mm_ / dit_:.4f} (metin tokenı payı {L_ / (T_ + L_) * 100:.2f} %); parametre oranı 2,00")


# ====================================================================== 4. QK-normalizasyonu
def qk_deney():
    baslik("4. QK-normalizasyonu: dikkat logitinin büyümesi")
    tohum_sabitle(0)
    d, bas, B, N = 64, 4, 8, 32
    dh = d // bas
    print(f"d = {d}, kafa {bas} (d_h = {dh}), {N} token; girdi h ölçeği g ile büyütülür (aktivasyon büyümesi benzetimi); logit = q.k/sqrt(d_h):")
    ak0 = Akim(d, bas, False)
    ak1 = Akim(d, bas, True)
    ak1.load_state_dict(ak0.state_dict(), strict=False)
    h0 = torch.randn(B, N, d)
    print(f"g        QK-norm yok: maks logit   ort. entropi | QK-norm var: maks logit   ort. entropi   (düzgün dikkat entropisi ln {N} = {math.log(N):.3f}; sınır sqrt(d_h) = {math.sqrt(dh):.3f})")
    for g in (1, 3, 10, 30, 100):
        satir = f"{g:<4d}"
        for ak in (ak0, ak1):
            with torch.no_grad():
                q, k, _ = ak.qkv_ayir(h0 * g)
                lg = q @ k.transpose(-1, -2) / math.sqrt(dh)
                A = torch.softmax(lg, -1)
                H = -(A * torch.log(A + 1e-30)).sum(-1).mean().item()
            satir += f"      {lg.max().item():10.2f}      {H:8.3f}   |"
        print(satir)
    print("    sınır kanıtı: RMSNorm sonrası ||q||^2 = d_h (ölçek 1) -> |q.k| <= d_h (Cauchy-Schwarz) -> logit <= sqrt(d_h)")


# ====================================================================== 5. boyutlar
def boyutlar():
    baslik("5. Boyutlar: SD3 ve FLUX.1 (diffusers sınıfları, meta aygıtı: ağırlık indirilmez)")
    from diffusers import SD3Transformer2DModel, FluxTransformer2DModel
    for dd in (24, 38):
        with torch.device("meta"):
            net = SD3Transformer2DModel(num_layers=dd, attention_head_dim=64, num_attention_heads=dd, joint_attention_dim=4096,
                                        caption_projection_dim=64 * dd, pooled_projection_dim=2048, in_channels=16, out_channels=16,
                                        patch_size=2, qk_norm="rms_norm")
        n = parametre(net)
        print(f"SD3 d = {dd}: gizli boyut 64 d = {64 * dd}, {dd} kafa; blok {len(net.transformer_blocks)}; parametre {n:,} = {n / 1e9:.3f} milyar "
              f"(makale: d = 24 için 2B, en büyük model 8B)")
    with torch.device("meta"):
        fl = FluxTransformer2DModel(guidance_embeds=True)
    n = parametre(fl)
    cift = parametre(fl.transformer_blocks)
    tek = parametre(fl.single_transformer_blocks)
    print(f"FLUX.1 (sınıf varsayılanları, guidance_embeds = True): çift akışlı blok {len(fl.transformer_blocks)}, tek akışlı blok {len(fl.single_transformer_blocks)}, "
          f"gizli boyut {fl.inner_dim} = 24 x 128, in_channels {fl.config.in_channels} = 16 x 2 x 2")
    print(f"    parametre toplam {n:,} = {n / 1e9:.3f} milyar; çift akışlı bloklar {cift / 1e9:.3f} milyar; tek akışlı {tek / 1e9:.3f} milyar; geri kalan {(n - cift - tek) / 1e6:.1f} milyon")
    with torch.device("meta"):
        fs = FluxTransformer2DModel(guidance_embeds=False)
    print(f"    guidance_embeds = False: {parametre(fs):,}; fark (yönlendirme gömmesi) {n - parametre(fs):,}")
    ilk = fl.single_transformer_blocks[0]
    print(f"    tek akışlı blok: {[a for a, _ in ilk.named_children()]}")
    ilk = fl.transformer_blocks[0]
    print(f"    çift akışlı blok: {[a for a, _ in ilk.named_children()]}")
    print("FLUX.1 Kontext dizi uzunluğu (diffusers FluxKontextPipeline: bağlam gizili dizi ekseninde eklenir; kimlik sütunu 0 -> 1):")
    for H in (512, 1024):
        tok = (H // 16) ** 2
        for L in (512,):
            a = tok + L
            b = 2 * tok + L
            print(f"    {H}x{H} çıktı, {H}x{H} bağlam: görüntü tokenı {tok}; yalnız üretim {a}; Kontext {b}; dikkat puan sayısı oranı {(b / a) ** 2:.3f}")
    print("Dinamik kaydırma (FLUX): mu = calculate_shift: 256 -> 4096 görüntü tokenı arasında doğrusal 0,5 -> 1,15; s = e^mu:")
    for tok in (256, 1024, 4096):
        mu = 0.5 + (1.15 - 0.5) / (4096 - 256) * (tok - 256)
        print(f"    {tok} token: mu = {mu:.5f}, s = {math.exp(mu):.5f}")


# ====================================================================== 6. eğitim deneyleri
def veri_hazirla():
    V = d20.veri_hazirla()
    vae, mu_e, sig_e, ye, c, sinif, mu_ref, S_ref = V
    veri = v3.mnist(CIHAZ)
    with torch.no_grad():
        mt, lt = vae.kodla(veri["test"])
    tohum_sabitle(7)
    zt = c * (mt + torch.exp(0.5 * lt) * torch.randn_like(mt))
    return V, zt, veri["test_y"]


SEVIYE = torch.arange(1, 9) / 9.0            # kararlı doğrulama: sekiz eşit aralıklı t


@torch.no_grad()
def dogrulama_kaybi(model, zt, yt):
    """SD3 §5.3.3: eşit aralıklı t düzeylerinde ayrı ayrı doğrulama kaybı (hız kaybı); düzey ortalaması ve düzey vektörü."""
    g = torch.Generator(device=CIHAZ).manual_seed(11)
    eps = torch.randn(zt.shape, device=CIHAZ, generator=g)
    yz = yazi_ver(yt)
    kay = []
    for tk in SEVIYE.tolist():
        t = torch.full((zt.shape[0],), tk, device=CIHAZ)
        zz = (1 - tk) * zt + tk * eps
        v = torch.cat([model(zz[i:i + 5000].reshape(-1, 1, 4, 4), t[i:i + 5000], yz[i:i + 5000]).reshape(-1, 16) for i in range(0, zt.shape[0], 5000)])
        kay.append(((v - (eps - zt)) ** 2).sum(1).mean().item())
    return float(np.mean(kay)), kay


def egit(V, ornekleyici, d, derinlik, tohum, qk_norm=True, adim=None, ad=""):
    """SD3 hedefi: z_t = (1-t) x0 + t eps, hedef eps - x0; t ~ ornekleyici; yazı %10 oranında boş tokenlarla değiştirilir."""
    adim = adim or ADIM
    vae, mu_e, sig_e, ye, c, sinif, mu_ref, S_ref = V
    tohum_sabitle(tohum)
    g = torch.Generator(device=CIHAZ).manual_seed(tohum)
    model = MMDiT(d, derinlik, bas=max(1, d // 16), qk_norm=qk_norm).to(CIHAZ)
    ema = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.0, fused=True)
    son, t0 = [], time.time()
    for i in range(1, adim + 1):
        for gr in opt.param_groups:
            gr["lr"] = LR * min(1.0, i / ISINMA) * 0.5 * (1 + math.cos(math.pi * i / adim))
        j = torch.randint(0, mu_e.shape[0], (BATCH,), device=CIHAZ)
        x0 = c * (mu_e[j] + sig_e[j] * torch.randn(BATCH, 16, device=CIHAZ))
        yz = yazi_ver(ye[j])
        yz = torch.where((torch.rand(BATCH, device=CIHAZ) < SINIF_DUSUR)[:, None], torch.full_like(yz, BOS), yz)
        eps = torch.randn_like(x0)
        t = ornekleyici(BATCH, g).clamp(1e-4, 1 - 1e-4).float()    # örnekleyiciler float64 üretir
        zt = (1 - t[:, None]) * x0 + t[:, None] * eps
        v = model(zt.reshape(-1, 1, 4, 4), t, yz).reshape(BATCH, 16)
        kayip = ((v - (eps - x0)) ** 2).sum(1).mean()
        opt.zero_grad(set_to_none=True)
        kayip.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        d9.ema_guncelle(ema, model, EMA)
        if i > adim - 300:
            son.append(kayip.item())
    for q_ in ema.parameters():
        q_.requires_grad_(False)
    return ema, float(np.mean(son)), time.time() - t0


@torch.no_grad()
def ornekle(model, y, n_adim, s, tohum=123):
    """Euler, t = 1 -> 0 kaydırılmış takvimle; ağ çağrısı sayısı n_adim."""
    tohum_sabitle(tohum)
    tk = takvim(n_adim, s)
    x = torch.randn(len(y), 16, device=CIHAZ)
    yz = yazi_ver(y)
    for k in range(n_adim):
        t = torch.full((len(y),), float(tk[k]), device=CIHAZ)
        v = model(x.reshape(-1, 1, 4, 4), t, yz).reshape(-1, 16)
        x = x + float(tk[k + 1] - tk[k]) * v
    return x


@torch.no_grad()
def fid_olc(V, model, n_adim=EULER_ADIM, s=1.0):
    vae, mu_e, sig_e, ye, c, sinif, mu_ref, S_ref = V
    y = torch.arange(N_FID, device=CIHAZ) % 10
    z = torch.cat([ornekle(model, y[i:i + 5000], n_adim, s) for i in range(0, N_FID, 5000)])
    img = torch.cat([torch.sigmoid(vae.coz(z[i:i + 5000] / c)) for i in range(0, N_FID, 5000)])
    oz = torch.cat([sinif.oznitelik(img[i:i + 2000]).double().cpu() for i in range(0, N_FID, 2000)]).numpy()
    fid = d9.fid_hesapla(oz.mean(0), np.cov(oz, rowvar=False), mu_ref, S_ref)
    tahmin = torch.cat([sinif(img[i:i + 2000]).argmax(1) for i in range(0, N_FID, 2000)])
    return fid, (tahmin == y).float().mean().item()


@torch.no_grad()
def kutle_olc(V, model, tk, n=2000):
    vae, mu_e, sig_e, ye, c, sinif, mu_ref, S_ref = V
    tohum_sabitle(5)
    j = torch.randint(0, mu_e.shape[0], (n,), device=CIHAZ)
    x0 = c * (mu_e[j] + sig_e[j] * torch.randn(n, 16, device=CIHAZ))
    eps = torch.randn_like(x0)
    zt = (1 - tk) * x0 + tk * eps
    for b in model.bloklar:
        b.kaydet = True
    model(zt.reshape(-1, 1, 4, 4), torch.full((n,), tk, device=CIHAZ), yazi_ver(ye[j]))
    out = []
    for b in model.bloklar:
        A = b.son_agirlik                                   # (B, bas, L+T, L+T); sıra [metin, görüntü]
        L = L_METIN
        out.append((A[:, :, L:, :L].sum(-1).mean().item(),        # görüntü sorgusu -> metin anahtarları
                    A[:, :, :L, L:].sum(-1).mean().item()))       # metin sorgusu -> görüntü anahtarları
        b.kaydet = False
        b.son_agirlik = None
    return out


def deneyler():
    baslik(f"6. Metin-koşullu küçük MMDiT (Ders 0018 gizilleri: 16 boyut = 1x4x4, p = 1, T = 16, L = {L_METIN}; {ADIM} adım, batch {BATCH})")
    V, zt, yt = veri_hazirla()
    vae, mu_e, sig_e, ye, c, sinif, mu_ref, S_ref = V
    print(f"ölçek çarpanı c = {c:.5f}; yazı: [rakam, çift/tek, küçük/büyük]; boş yazı %{int(SINIF_DUSUR * 100)}; sözlük {KELIME}; Euler {EULER_ADIM} adım; N = {N_FID}; "
          f"doğrulama: test kümesi {zt.shape[0]} gizil, t = k/9, k = 1..8")
    d0, der0 = 64, 4
    net = MMDiT(d0, der0, 4)
    print(f"model: d = {d0}, derinlik {der0}, kafa 4; parametre {parametre(net):,} (blok başına {parametre(net.bloklar[0]):,})")
    res = {}

    print("\n(A) Zaman örnekleyicileri (aynı model, aynı adım; 2 tohum): eğitim kaybı yalnız bir örnekleyicinin kendi dağılımında ölçülür, karşılaştırma doğrulama kaybı (t düzeyi ortalaması) ve FID ile")
    print(f"{'örnekleyici':16s} {'tohum':>5s} {'eğitim kaybı':>13s} {'doğrulama':>10s} {'FID':>7s} {'tutarlılık':>10s} {'süre':>6s}")
    kayit = {}
    for ad, fn in ORNEKLEYICI.items():
        for tohum in (0, 1):
            ema, ek, sure = egit(V, fn, d0, der0, tohum)
            dv, dlist = dogrulama_kaybi(ema, zt, yt)
            fid, tut = fid_olc(V, ema)
            kayit[(ad, tohum)] = (ek, dv, fid, tut, dlist)
            print(f"{ad:16s} {tohum:5d} {ek:13.3f} {dv:10.3f} {fid:7.2f} {tut:10.4f} {sure:5.0f}s", flush=True)
            if ad == "lognorm(0,1)" and tohum == 0:
                res["model_d4"] = ema
    print("özet (2 tohum ortalaması):")
    for ad in ORNEKLEYICI:
        a = [kayit[(ad, t)] for t in (0, 1)]
        print(f"  {ad:16s} doğrulama {np.mean([x[1] for x in a]):.3f}; FID {np.mean([x[2] for x in a]):.2f} ± {np.std([x[2] for x in a]):.2f}; "
              f"tutarlılık {np.mean([x[3] for x in a]):.4f}")
    print("doğrulama kaybı düzey düzey (t = 1/9 .. 8/9; tohum 0):")
    print("  t               " + " ".join(f"{x:7.3f}" for x in SEVIYE.tolist()))
    for ad in ORNEKLEYICI:
        print(f"  {ad:15s} " + " ".join(f"{x:7.3f}" for x in kayit[(ad, 0)][4]))
    res["A"] = kayit

    print("\n(B) Boyut ölçekleme (SD3 §5.3.3'ün küçük modeli): gizli boyut 16 d, d kafa, derinlik d; zaman örnekleyicisi lognorm(0,1); tohum 0")
    print(f"{'d':>3s} {'gizli':>6s} {'parametre':>11s} {'eğitim kaybı':>13s} {'doğrulama':>10s} {'FID':>7s} {'süre':>6s}")
    olc = []
    for dd in (1, 2, 3, 4, 6):
        if dd == 4:                                   # (A)'daki lognorm(0,1), tohum 0 çalışması aynı yapılandırma: yeniden eğitilmez
            ek, dv, fid = kayit[("lognorm(0,1)", 0)][:3]
            n = parametre(res["model_d4"])
            olc.append((dd, 16 * dd, n, ek, dv, fid))
            print(f"{dd:3d} {16 * dd:6d} {n:11,d} {ek:13.3f} {dv:10.3f} {fid:7.2f}   (A'daki çalışma)", flush=True)
            continue
        ema, ek, sure = egit(V, ORNEKLEYICI["lognorm(0,1)"], 16 * dd, dd, 0)
        dv, _ = dogrulama_kaybi(ema, zt, yt)
        fid, tut = fid_olc(V, ema)
        n = parametre(ema)
        olc.append((dd, 16 * dd, n, ek, dv, fid))
        print(f"{dd:3d} {16 * dd:6d} {n:11,d} {ek:13.3f} {dv:10.3f} {fid:7.2f} {sure:5.0f}s", flush=True)
    res["B"] = olc
    P = np.array([x[2] for x in olc], dtype=np.float64)
    Lv = np.array([x[4] for x in olc])
    print("doğrulama kaybı log-log eğimi (ardışık boyutlar): " + ", ".join(
        f"d {olc[i][0]}->{olc[i + 1][0]}: {(math.log(Lv[i + 1]) - math.log(Lv[i])) / (math.log(P[i + 1]) - math.log(P[i])):.4f}" for i in range(len(olc) - 1)))
    res["olcek_egim"] = np.polyfit(np.log(P), np.log(Lv), 1)
    print(f"tüm noktalara log L = a + b log P uydurma: b = {res['olcek_egim'][0]:.4f}")

    print("\n(C) Kaydırmalı örnekleme (lognorm(0,1) modeli, tohum 0; yalnız örnekleme takvimi değişir; 16 boyutlu gizilde çözünürlük farkı yok, mekanik gösterilir):")
    print(f"{'adım':>5s} {'s':>5s} {'FID':>8s} {'tutarlılık':>10s}")
    ema = res["model_d4"]
    ks = {}
    for n_adim in (4, 8):
        for s in (1.0, 2.0, 3.0):
            fid, tut = fid_olc(V, ema, n_adim, s)
            ks[(n_adim, s)] = (fid, tut)
            print(f"{n_adim:5d} {s:5.1f} {fid:8.2f} {tut:10.4f}")
    print("  (n = 4, s = 1: takvim " + str([round(float(x), 4) for x in takvim(4, 1.0)]) + "; s = 3: " + str([round(float(x), 4) for x in takvim(4, 3.0)]) + ")")
    res["C"] = ks

    print("\n(D) QK-normalizasyonu açık / kapalı (lognorm(0,1), d = 64, derinlik 4, tohum 0):")
    ema2, ek2, _ = egit(V, ORNEKLEYICI["lognorm(0,1)"], d0, der0, 0, qk_norm=False)
    dv2, _ = dogrulama_kaybi(ema2, zt, yt)
    fid2, tut2 = fid_olc(V, ema2)
    a = kayit[("lognorm(0,1)", 0)]
    print(f"  QK-norm açık : eğitim {a[0]:.3f}, doğrulama {a[1]:.3f}, FID {a[2]:.2f}, tutarlılık {a[3]:.4f}")
    print(f"  QK-norm kapalı: eğitim {ek2:.3f}, doğrulama {dv2:.3f}, FID {fid2:.2f}, tutarlılık {tut2:.4f}")
    print("  (küçük modelde ve tek duyarlıkta kararsızlık görülmez: makalenin sorunu büyük modelde bf16 karışık duyarlıkta çıkar)")

    print("\n(E) Dikkat kütlesi (eğitilmiş d = 64 modeli, lognorm(0,1)): blok başına [görüntü sorgusu -> metin anahtarı payı | metin sorgusu -> görüntü anahtarı payı]")
    print(f"  (düzgün dikkatte beklenen: görüntü->metin {L_METIN / (L_METIN + 16):.4f}; metin->görüntü {16 / (L_METIN + 16):.4f})")
    for tk in (0.2, 0.5, 0.8):
        k = kutle_olc(V, res["model_d4"], tk)
        print(f"  t = {tk}: " + "  ".join(f"b{i}: {a:.3f}|{b:.3f}" for i, (a, b) in enumerate(k)))
    res["E"] = {tk: kutle_olc(V, res["model_d4"], tk) for tk in (0.2, 0.5, 0.8)}

    print("\n(F) Yazı kontrolü: aynı gürültü, farklı yazı; üretilen rakamın sınıflandırıcıdaki doğruluğu (yazı = istenen rakam) ve boş yazıyla:")
    with torch.no_grad():
        y = torch.arange(N_FID, device=CIHAZ) % 10
        tohum_sabitle(9)
        for ad, yz in (("dolu yazı", y), ("boş yazı", torch.full_like(y, BOS))):
            z = []
            for i in range(0, N_FID, 5000):
                tohum_sabitle(123)
                x = torch.randn(5000, 16, device=CIHAZ)
                tk = takvim(EULER_ADIM, 1.0)
                yy = yazi_ver(y[i:i + 5000]) if ad == "dolu yazı" else torch.full((5000, L_METIN), BOS, device=CIHAZ)
                for k in range(EULER_ADIM):
                    v = res["model_d4"](x.reshape(-1, 1, 4, 4), torch.full((5000,), float(tk[k]), device=CIHAZ), yy).reshape(-1, 16)
                    x = x + float(tk[k + 1] - tk[k]) * v
                z.append(x)
            z = torch.cat(z)
            img = torch.cat([torch.sigmoid(vae.coz(z[i:i + 5000] / c)) for i in range(0, N_FID, 5000)])
            tahmin = torch.cat([sinif(img[i:i + 2000]).argmax(1) for i in range(0, N_FID, 2000)])
            print(f"  {ad}: istenen rakamla eşleşme {(tahmin == y).float().mean().item():.4f}; tahmin dağılımı (rakam 0..9) " +
                  str([int((tahmin == k).sum().item()) for k in range(10)]))
    return res


# ====================================================================== 7. şekiller ve sayılar
def sekiller(res):
    baslik("7. Şekiller")
    t = np.linspace(1e-4, 1 - 1e-4, 2000)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for s in (1.0, 1.5, 2.0, 3.0, 5.0):
        ax[0].plot(t, kaydir(t, s), label=f"s = {s}")
        ax[1].plot(t, s / (s - (s - 1) * t) ** 2, label=f"s = {s}")
        ax[2].plot(t, log_snr(kaydir(t, s)), label=f"s = {s}")
    ax[0].plot(t, t, "k:", lw=0.8)
    ax[0].set(xlabel="t (kaydırmadan önce)", ylabel="t' (kaydırmadan sonra)", title="t' = s t / (1 + (s-1) t)")
    ax[1].set(xlabel="t'", ylabel="yoğunluk", title="t ~ U(0,1) iken t' yoğunluğu", ylim=(0, 6))
    ax[2].set(xlabel="t", ylabel="log-SNR", title="lambda(t') = lambda(t) - 2 ln s", ylim=(-8, 8))
    for a in ax:
        a.legend()
        a.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(CIKTI / "0021_zaman_kaydirma.png", dpi=110)
    plt.close()
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for ad, pdf in (("uniform", np.ones_like(t)), ("lognorm(0,1)", pi_ln(t, 0, 1)), ("lognorm(1,0.6)", pi_ln(t, 1, 0.6)),
                    ("mode(1.29)", pi_mode(t, 1.29)), ("cosmap", pi_cosmap(t))):
        ax[0].plot(t, pdf, label=ad)
        ax[1].plot(t, pi_agirlik(t, pdf), label=ad)
    ax[0].set(xlabel="t", ylabel="pi(t)", title="zaman yoğunluğu (SD3 (19), (20), (22))")
    ax[1].set(xlabel="t", ylabel="w^pi_t = t/(1-t) pi(t)", title="eşdeğer kayıp ağırlığı (SD3 (18))", yscale="log", ylim=(0.03, 50))
    for a in ax:
        a.legend()
        a.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(CIKTI / "0021_ornekleme.png", dpi=110)
    plt.close()
    olc = res["B"]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    P = [x[2] for x in olc]
    ax[0].loglog(P, [x[4] for x in olc], "o-")
    ax[0].set(xlabel="parametre", ylabel="doğrulama kaybı", title="boyut ölçekleme (küçük MMDiT)")
    ax[1].plot([x[2] for x in olc], [x[5] for x in olc], "o-")
    ax[1].set(xscale="log", xlabel="parametre", ylabel="FID", title="FID ve boyut")
    for tk, k in res["E"].items():
        ax[2].plot(range(len(k)), [a for a, _ in k], "o-", label=f"görüntü->metin, t={tk}")
    ax[2].axhline(L_METIN / (L_METIN + 16), color="k", ls=":", lw=0.8, label="düzgün dikkat")
    ax[2].set(xlabel="blok", ylabel="metin anahtarlarına dikkat payı", title="eğitilmiş modelde dikkat kütlesi")
    for a in ax:
        a.grid(alpha=0.3)
    ax[2].legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(CIKTI / "0021_olcekleme.png", dpi=110)
    plt.close()
    for ad in ("0021_zaman_kaydirma.png", "0021_ornekleme.png", "0021_olcekleme.png"):
        print(f"yazıldı: cikti/{ad}")


def sinav_sayilari():
    baslik("8. Sınav ve alıştırma sayıları")
    print(f"S1: t = 0,25, s = 3 -> t' = {kaydir(0.25, 3.0):.4f}; t = 0,5, s = 3 -> {kaydir(0.5, 3.0):.4f}")
    print(f"S2: lambda(0,5) = {log_snr(0.5):+.4f}; lambda(t' = 0,75) = {log_snr(0.75):+.4f} = -2 ln 3 = {-2 * math.log(3):+.4f}")
    print(f"S3: 1024x1024, 8x VAE, 2x2 yama: görüntü tokenı (1024/16)^2 = {(1024 // 16) ** 2}; metin 77 + 77 = 154; toplam {(1024 // 16) ** 2 + 154}")
    print(f"S4: uniform t için w(0,9)/w(0,1) = {pi_agirlik(0.9, 1.0) / pi_agirlik(0.1, 1.0):.1f}; lognorm(0,1): {pi_agirlik(0.9, pi_ln(0.9, 0, 1)) / pi_agirlik(0.1, pi_ln(0.1, 0, 1)):.1f}")
    print(f"S5: MMDiT blok parametresi d = 1536, kafa 24 (d_h = 64): {blok_parametre(1536, 64):,}; bir akış {blok_parametre(1536, 64) // 2:,}")
    print(f"A1: s = 3, t' = 0,5 olan t: t = t'/(s - (s-1) t') = 0,5/(3 - 1) = {0.5 / (3 - 2 * 0.5):.4f}")
    print(f"A2: m/n = 4 (iki kat kenar uzunluğu): s = {math.sqrt(4):.1f}; t_n = 0,5 -> t_m = {kaydir(0.5, 2.0):.4f}")
    print(f"A3: Kontext, 512 metin + 4096 üretim + 4096 bağlam = {512 + 4096 + 4096} token; yalnız üretim {512 + 4096}; puan sayısı oranı {((512 + 8192) / (512 + 4096)) ** 2:.3f}")


def main():
    elle()
    zaman_dogrula()
    mmdit_dogrula()
    qk_deney()
    boyutlar()
    print(f"torch {torch.__version__}, cihaz {CIHAZ}, {torch.cuda.get_device_name(0) if CIHAZ == 'cuda' else ''}")
    res = deneyler()
    sekiller(res)
    sinav_sayilari()
    if CIHAZ == "cuda":
        print(f"\ntepe GPU bellek {torch.cuda.max_memory_allocated() / 1e9:.2f} GB; toplam süre {time.time() - T0:.0f} sn")


if __name__ == "__main__":
    main()
