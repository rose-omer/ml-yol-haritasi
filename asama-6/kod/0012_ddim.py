"""Ders 0012 — DDIM: deterministik ve hızlı örnekleme.

Ders 0009'un eğitilmiş DDPM U-Net'i (EMA 0,999) yeniden eğitilmeden kullanılır; yalnız örnekleyici değişir.

Bölümler:
  1. Elle örnek: tek bir DDIM adımı (eta = 0; 0,5; 1), DDPM sonsalıyla ve ODE biçimiyle karşılaştırma.
  2. Makale denetimleri (CPU, float64): Lemma 1 (marjinaller), eta = 1 -> DDPM sonsalı,
     Lemma 1 momentleri + Monte Carlo, Teorem 1 ağırlıkları, ODE/Euler denklikleri,
     tek nokta ve Gauss verisinde DDIM hatası (adım sayısına göre).
  3. Ders 0009 modeli: DDIM örnekleyicisi, DDPM ile tek adım cebiri (ağ çıktısında).
  4. FID: eta ve sigma-şapka, S = 10/20/50/100, 3 tohum; S = 1000 başvurular; gerçek veri tabanı.
  5. Aynı x_T'den belirlenimcilik, adım sayısından bağımsız yüksek düzey içerik, süre.
  6. Doğrusal ve kare adım alt dizisi.
  7. DDIM tersine çevirme (kodlama) ve geri kurma hatası.
  8. Gizil gürültüde ara değerleme (doğrusal ve küresel).
  9. Şekiller.

Çalıştırma (GPU kuralı, asama-6/kaynaklar/ortak.md):
  python araclar/gpu_calistir.py asama-5/.venv-gpu/Scripts/python.exe -X utf8 asama-6/kod/0012_ddim.py > asama-6/kod/cikti/0012_cikti.txt
"""
import importlib.util
import math
import time
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

KOK = Path(__file__).resolve().parent
CIKTI = KOK / "cikti"
CIKTI.mkdir(exist_ok=True)
T0 = time.time()
np.set_printoptions(precision=6, suppress=True)

# Ders 0009: model, takvim, sınıflandırıcı ve FID (yeniden yazılmadı)
spec = importlib.util.spec_from_file_location("d9", KOK / "0009_ddpm_unet.py")
d9 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(d9)

T = 1000
_beta, _alfa, _abar = d9.takvim(T)            # float64; indis 0 <-> t = 1
AB = np.concatenate([[1.0], _abar.numpy()])   # AB[t], t = 0..T; AB[0] = 1 (makale: alpha_0 := 1)


def baslik(s):
    print("\n" + "=" * 70 + f"\n{s}\n" + "=" * 70)


# ---------------------------------------------------------------- takvim ve katsayılar
def zaman_dizisi(S, tur="dogrusal"):
    """tau_0 = 0 < tau_1 < ... < tau_S = T. Doğrusal: ceil(T i / S); kare: ceil(T i^2 / S^2) (Ek D.2)."""
    i = np.arange(1, S + 1)
    tau = np.ceil(T * i / S) if tur == "dogrusal" else np.ceil(T * i ** 2 / S ** 2)
    tau = tau.astype(int)
    assert tau[-1] == T and np.all(np.diff(tau) > 0)
    return np.concatenate([[0], tau])


def sigma_eta(ab, ap, eta):
    """Makale (16): sigma = eta sqrt((1 - ap)/(1 - ab)) sqrt(1 - ab/ap)."""
    return eta * math.sqrt((1 - ap) / (1 - ab)) * math.sqrt(1 - ab / ap)


def adim_katsayilari(t, tp, kip):
    """x_tp = a0 x0_hat + ce eps_hat + sg z. kip: sayı (eta) ya da 'sapka' (DDPM ortalaması, sigma-şapka gürültüsü)."""
    ab, ap = AB[t], AB[tp]
    if kip == "sapka":
        s1 = sigma_eta(ab, ap, 1.0)                    # ortalama eta = 1'deki gibi
        sg = math.sqrt(1 - ab / ap) if tp > 0 else 0.0    # Ders 0009: t = 1'de gürültü yok
    else:
        s1 = sg = sigma_eta(ab, ap, kip)
    ce = math.sqrt(max(1 - ap - s1 ** 2, 0.0))
    return math.sqrt(ap), ce, sg


# ---------------------------------------------------------------- örnekleyici ve kodlayıcı
@torch.no_grad()
def eps_tahmin(model, x, t):
    tt = torch.full((len(x),), int(t), device=x.device)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(x.device.type == "cuda")):
        return model(x, tt).float()


@torch.no_grad()
def ornekle(model, xT, S, kip, gen=None, tur="dogrusal"):
    """DDIM güncellemesi (makale (12)) ve alt dizi (Ek C.1). Son adımda tp = 0: çıktı x0_hat."""
    tau = zaman_dizisi(S, tur)
    x = xT.clone()
    for i in range(S, 0, -1):
        t, tp = int(tau[i]), int(tau[i - 1])
        a0, ce, sg = adim_katsayilari(t, tp, kip)
        eps = eps_tahmin(model, x, t)
        x0h = (x - math.sqrt(1 - AB[t]) * eps) / math.sqrt(AB[t])            # (9)
        x = a0 * x0h + ce * eps
        if sg > 0:
            x = x + sg * torch.randn(x.shape, device=x.device, generator=gen)
    return x


@torch.no_grad()
def kodla(model, x0, S, tur="dogrusal"):
    """DDIM tersine çevirme: (13)'ün zamanda ileri Euler adımı; eps, adımın BAŞLANGIÇ noktasında (t_prev; t_prev = 0 ise t = 1)."""
    tau = zaman_dizisi(S, tur)
    x = x0.clone()
    for i in range(1, S + 1):
        tp, t = int(tau[i - 1]), int(tau[i])
        eps = eps_tahmin(model, x, max(tp, 1))
        x0h = (x - math.sqrt(1 - AB[tp]) * eps) / math.sqrt(AB[tp])
        x = math.sqrt(AB[t]) * x0h + math.sqrt(1 - AB[t]) * eps
    return x


def senk():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


# ============================================================ 1. elle örnek
baslik("1. Elle örnek: tek bir DDIM adımı (skaler)")
ab, ap = 0.5, 0.8                      # abar_t, abar_(t-1)
xt, eh = 0.9, 0.4                      # x_t, eps_hat
al = ab / ap
print(f"abar_t = {ab}, abar_(t-1) = {ap}, alpha_t = abar_t/abar_(t-1) = {al}, beta_t = {1 - al}")
print(f"sqrt(abar_t) = {math.sqrt(ab):.6f}, sqrt(1 - abar_t) = {math.sqrt(1 - ab):.6f}, "
      f"sqrt(abar_(t-1)) = {math.sqrt(ap):.6f}, sqrt(1 - abar_(t-1)) = {math.sqrt(1 - ap):.6f}")
x0h = (xt - math.sqrt(1 - ab) * eh) / math.sqrt(ab)
print(f"x_t = {xt}, eps_hat = {eh} -> x0_hat = (x_t - sqrt(1-abar_t) eps_hat)/sqrt(abar_t) = {x0h:.6f}")
print(f"tahmin edilen x0 terimi: sqrt(abar_(t-1)) x0_hat = {math.sqrt(ap) * x0h:.6f}")
for eta in (0.0, 0.5, 1.0):
    sg = sigma_eta(ab, ap, eta)
    c = math.sqrt(1 - ap - sg ** 2)
    print(f"eta = {eta}: sigma^2 = {sg ** 2:.6f}, sigma = {sg:.6f}, yön katsayısı sqrt(1 - abar_(t-1) - sigma^2) = {c:.6f}, "
          f"yön terimi = {c * eh:.6f}, belirleyici kısım = {math.sqrt(ap) * x0h + c * eh:.6f}")
mu_ddpm = math.sqrt(ap) * (1 - al) / (1 - ab) * x0h + math.sqrt(al) * (1 - ap) / (1 - ab) * xt
beta_s = (1 - ap) / (1 - ab) * (1 - al)
c1 = math.sqrt(1 - ap - sigma_eta(ab, ap, 1.0) ** 2)
print(f"DDPM sonsalı (DDPM (7)): mu_tilde = {mu_ddpm:.6f}, beta_tilde = {beta_s:.6f}; "
      f"eta = 1 DDIM ortalaması {math.sqrt(ap) * x0h + c1 * eh:.6f}, sigma^2 = {sigma_eta(ab, ap, 1.0) ** 2:.6f}")
# ODE (13): xbar = x / sqrt(abar), rho = sqrt((1 - abar)/abar)
rho, rho_p = math.sqrt((1 - ab) / ab), math.sqrt((1 - ap) / ap)
xb = xt / math.sqrt(ab)
xb_yeni = xb + (rho_p - rho) * eh
print(f"ODE biçimi (13): xbar_t = {xb:.6f}, rho_t = {rho:.6f}, rho_(t-1) = {rho_p:.6f}, "
      f"xbar_(t-1) = xbar_t + (rho_(t-1) - rho_t) eps_hat = {xb_yeni:.6f}, x_(t-1) = {xb_yeni * math.sqrt(ap):.6f} (eta = 0 ile aynı)")
xb15 = xb + 0.5 * (rho_p ** 2 - rho ** 2) / rho * eh
print(f"makale (15) (rho^2 üzerinden Euler): xbar_(t-1) = {xb15:.6f}, x_(t-1) = {xb15 * math.sqrt(ap):.6f}")
# tersine çevirme: aynı eps ile geri
x_prev = xb_yeni * math.sqrt(ap)
x0h2 = (x_prev - math.sqrt(1 - ap) * eh) / math.sqrt(ap)
print(f"tersine çevirme, eps sabit: x0_hat' = {x0h2:.6f}, x_t' = {math.sqrt(ab) * x0h2 + math.sqrt(1 - ab) * eh:.6f} (başlangıç {xt})")
x0h3 = (x_prev - math.sqrt(1 - ap) * 0.45) / math.sqrt(ap)
print(f"tersine çevirme, eps = 0,45 (ağ x_(t-1)'de başka eps verir): x_t' = {math.sqrt(ab) * x0h3 + math.sqrt(1 - ab) * 0.45:.6f}, "
      f"hata {abs(math.sqrt(ab) * x0h3 + math.sqrt(1 - ab) * 0.45 - xt):.6f}")
theta, theta_p = math.degrees(math.acos(math.sqrt(ab))), math.degrees(math.acos(math.sqrt(ap)))
print(f"açı gösterimi abar = cos^2(theta): theta_t = {theta:.4f} derece, theta_(t-1) = {theta_p:.4f} derece")
tau10, tau50 = zaman_dizisi(10), zaman_dizisi(50)
tauk = zaman_dizisi(10, "kare")
print(f"alt dizi S = 10 (doğrusal): {tau10[1:].tolist()}")
print(f"alt dizi S = 10 (kare): {tauk[1:].tolist()}")
print(f"alt dizi S = 50 (doğrusal): ilk 5 = {tau50[1:6].tolist()}, son = {tau50[-1]}")
print(f"S = 10 ilk adım 1000 -> 900: abar_1000 = {AB[1000]:.4e}, abar_900 = {AB[900]:.6f}; "
      f"katsayılar a0, ce, sg (eta = 0) = {tuple(round(v, 6) for v in adim_katsayilari(1000, 900, 0.0))}")
print(f"S = 10 son adım 100 -> 0: abar_100 = {AB[100]:.6f}; "
      f"eta = 1: a0, ce, sg = {tuple(round(v, 6) for v in adim_katsayilari(100, 0, 1.0))}")

# ============================================================ 2. makale denetimleri
baslik("2. Makale denetimleri (CPU, float64)")
rng = np.random.default_rng(0)

# 2a. Lemma 1: momentler (tam özyineleme) ve Monte Carlo
print("--- 2a. Lemma 1 (Ek B, (22)-(28)): q_sigma marjinalleri ---")
x0v = 1.5
for kip in (0.0, 0.5, 1.0):
    m = math.sqrt(AB[T]) * x0v
    v = 1 - AB[T]
    enb = 0.0
    kayit = {}
    for t in range(T, 0, -1):
        a0, ce, sg = math.sqrt(AB[t - 1]), None, sigma_eta(AB[t], AB[t - 1], kip)
        ce = math.sqrt(1 - AB[t - 1] - sg ** 2)
        k = ce / math.sqrt(1 - AB[t])
        m = a0 * x0v + k * (m - math.sqrt(AB[t]) * x0v)
        v = k ** 2 * v + sg ** 2
        enb = max(enb, abs(m - math.sqrt(AB[t - 1]) * x0v), abs(v - (1 - AB[t - 1])))
        if t - 1 in (500, 100, 10, 1):
            kayit[t - 1] = (m, v)
    print(f"eta = {kip}: tam özyineleme, t = 999..0 üzerinde teoriden en büyük sapma {enb:.2e}")
n_mc = 200_000
for kip in (0.0, 1.0):
    x = math.sqrt(AB[T]) * x0v + math.sqrt(1 - AB[T]) * rng.standard_normal(n_mc)
    sat = []
    for t in range(T, 0, -1):
        sg = sigma_eta(AB[t], AB[t - 1], kip)
        ce = math.sqrt(1 - AB[t - 1] - sg ** 2)
        x = math.sqrt(AB[t - 1]) * x0v + ce * (x - math.sqrt(AB[t]) * x0v) / math.sqrt(1 - AB[t]) + sg * rng.standard_normal(n_mc)
        if t - 1 == 500:
            sat.append(f"t=500: ort {x.mean():.4f} (kuram {math.sqrt(AB[500]) * x0v:.4f}), var {x.var():.4f} (kuram {1 - AB[500]:.4f}); std. hata: ort {math.sqrt((1 - AB[500]) / n_mc):.4f}, var {(1 - AB[500]) * math.sqrt(2 / n_mc):.4f}")
    print(f"eta = {kip}: Monte Carlo ({n_mc} yol) {sat[0]}; t = 0: ort {x.mean():.4f} (kuram {x0v}), std {x.std():.4f} (kuram 0)")

# 2b. eta = 1 -> DDPM sonsalı (katsayı karşılaştırması, 100 rastgele (t, t') çifti)
print("--- 2b. eta = 1 ve DDPM sonsalı (DDPM (7)) ---")
fark = 0.0
for t in rng.integers(2, T + 1, 100):
    ab_, ap_ = AB[t], AB[t - 1]
    al_, be_ = ab_ / ap_, 1 - ab_ / ap_
    s1 = sigma_eta(ab_, ap_, 1.0)
    c_ = math.sqrt(1 - ap_ - s1 ** 2)
    kx0 = math.sqrt(ap_) - c_ * math.sqrt(ab_) / math.sqrt(1 - ab_)       # x0 katsayısı
    kxt = c_ / math.sqrt(1 - ab_)                                          # x_t katsayısı
    fark = max(fark, abs(kx0 - math.sqrt(ap_) * be_ / (1 - ab_)), abs(kxt - math.sqrt(al_) * (1 - ap_) / (1 - ab_)),
               abs(s1 ** 2 - (1 - ap_) / (1 - ab_) * be_))
print(f"x0 katsayısı, x_t katsayısı ve varyans: DDPM (6)-(7) ile en büyük fark {fark:.2e}")
print(f"1 - abar' - sigma^2 (eta = 1) = abar (1 - abar')^2 / (abar' (1 - abar)) kapalı biçimi, t = 500: "
      f"{1 - AB[499] - sigma_eta(AB[500], AB[499], 1.0) ** 2:.8f} / {AB[500] * (1 - AB[499]) ** 2 / (AB[499] * (1 - AB[500])):.8f}")

# 2c. Teorem 1: KL ağırlığı (Ek B (30)-(35)) — kendi türetmem ile makalenin yazdığı katsayı
print("--- 2c. Teorem 1: KL = gamma ||eps - eps_hat||^2 ---")
d = 5
for kip in (0.5, 1.0):
    for t in (2, 100, 500, 1000):
        ab_, ap_ = AB[t], AB[t - 1]
        sg = sigma_eta(ab_, ap_, kip)
        c_ = math.sqrt(1 - ap_ - sg ** 2)
        x0 = rng.standard_normal(d); ep = rng.standard_normal(d); eph = ep + 0.3 * rng.standard_normal(d)
        xt_ = math.sqrt(ab_) * x0 + math.sqrt(1 - ab_) * ep
        f = (xt_ - math.sqrt(1 - ab_) * eph) / math.sqrt(ab_)
        mu_q = math.sqrt(ap_) * x0 + c_ * (xt_ - math.sqrt(ab_) * x0) / math.sqrt(1 - ab_)
        mu_p = math.sqrt(ap_) * f + c_ * (xt_ - math.sqrt(ab_) * f) / math.sqrt(1 - ab_)
        kl = float(((mu_q - mu_p) ** 2).sum() / (2 * sg ** 2))
        gam = (c_ - math.sqrt(ap_ * (1 - ab_) / ab_)) ** 2 / (2 * sg ** 2)
        gam_mak = 1 / (2 * d * sg ** 2 * ab_)
        e2 = float(((ep - eph) ** 2).sum())
        w_ddpm = (1 - ab_ / ap_) ** 2 / (2 * sg ** 2 * (ab_ / ap_) * (1 - ab_)) if kip == 1.0 else float("nan")
        print(f"eta = {kip}, t = {t:4d}: KL = {kl:.6f}; gamma_t ||.||^2 = {gam * e2:.6f} (gamma_t = {gam:.6g}); "
              f"makalenin (32) katsayısı 1/(2 d sigma^2 abar) = {gam_mak:.6g} ile {gam_mak * e2:.6f}"
              + (f"; DDPM ağırlığı beta^2/(2 sigma^2 alpha (1-abar)) = {w_ddpm:.6g}" if kip == 1.0 else ""))
t = 500
x0 = rng.standard_normal(d); ep = rng.standard_normal(d); eph = ep + 0.3 * rng.standard_normal(d)
xt_ = math.sqrt(AB[t]) * x0 + math.sqrt(1 - AB[t]) * ep
f = (xt_ - math.sqrt(1 - AB[t]) * eph) / math.sqrt(AB[t])
print(f"||x0 - f||^2 = (1 - abar)/abar ||eps - eps_hat||^2 kimliği (t = 500): "
      f"{float(((x0 - f) ** 2).sum()):.6f} / {(1 - AB[t]) / AB[t] * float(((ep - eph) ** 2).sum()):.6f}")

# 2d. ODE denklikleri, tek nokta ve Gauss verisi
print("--- 2d. Euler denklikleri, tek nokta ve Gauss verisinde hata ---")
c0 = 1.2                                            # tek nokta veri
s0 = 0.5                                            # Gauss verisi N(0, s0^2)
xT = 1.0
rho_t = np.sqrt((1 - AB) / AB)
sig2 = lambda t: AB[t] * s0 ** 2 + 1 - AB[t]


def ddim_skaler(eps_fonk, xT, S, sapka15=False):
    tau = zaman_dizisi(S)
    x = xT
    for i in range(S, 0, -1):
        t, tp = int(tau[i]), int(tau[i - 1])
        e = eps_fonk(x, t)
        xb = x / math.sqrt(AB[t])
        if sapka15:
            xb = xb + 0.5 * (rho_t[tp] ** 2 - rho_t[t] ** 2) / rho_t[t] * e
        else:
            xb = xb + (rho_t[tp] - rho_t[t]) * e
        x = xb * math.sqrt(AB[tp])
    return x


eps_dirac = lambda x, t: (x - math.sqrt(AB[t]) * c0) / math.sqrt(1 - AB[t])
eps_gauss = lambda x, t: math.sqrt(1 - AB[t]) * x / sig2(t)
xT_dirac = math.sqrt(AB[T]) * c0 + math.sqrt(1 - AB[T]) * 0.7
print("tek nokta verisi x0 = 1,2, x_T = sqrt(abar_T) 1,2 + sqrt(1 - abar_T) 0,7:")
for S in (1, 2, 10, 100):
    print(f"  S = {S:4d}: DDIM x0 = {ddim_skaler(eps_dirac, xT_dirac, S):.12f}, hata {abs(ddim_skaler(eps_dirac, xT_dirac, S) - c0):.2e}")
print("Gauss verisi N(0; 0,25), x_T = 1, tam eps*; tam ODE haritası x0 = x_T s0 / sigma_T (Ders 0011 alıştırma 2):")
x0_tam = xT * s0 / math.sqrt(sig2(T))
print(f"  x0_tam = {x0_tam:.8f}")
onceki = None
for S in (2, 5, 10, 20, 50, 100, 200, 1000):
    h13 = abs(ddim_skaler(eps_gauss, xT, S) - x0_tam)
    h15 = abs(ddim_skaler(eps_gauss, xT, S, True) - x0_tam)
    print(f"  S = {S:4d}: DDIM (13) hata {h13:.3e}, (15) hata {h15:.3e}"
          + (f", (13) oranı önceki/şimdi {onceki / h13:.2f}" if onceki else ""))
    onceki = h13

# ============================================================ 3. model, örnekleyici, DDPM ile cebir
baslik("3. Ders 0009 modeli ve DDIM örnekleyicisi")
cihaz = "cuda" if torch.cuda.is_available() else "cpu"
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
print(f"torch {torch.__version__}, cihaz {cihaz}, {torch.cuda.get_device_name(0) if cihaz == 'cuda' else ''}")
model, kayit = d9.ddpm_yukle(cihaz)
P = sum(p.numel() for p in model.parameters())
print(f"model: Ders 0009 U-Net, {P / 1e6:.2f} M parametre, kayıttan seçilen {kayit['secilen']}; eğitim yok, ağ aynı")
sk = torch.load(d9.SINIFLANDIRICI, map_location=cihaz, weights_only=False)
sinif = d9.Siniflandirici().to(cihaz)
sinif.load_state_dict(sk["durum"])
sinif.eval()
mu_ref, S_ref = sk["mu_egitim"], sk["sigma_egitim"]

import torchvision
tv_test = torchvision.datasets.MNIST(root=str(d9.VERI), train=False, download=True)
Xtest = (tv_test.data.float() / 255.0 * 2 - 1).unsqueeze(1).to(cihaz)

# DDPM Algoritma 2 (Ders 0009, denklem (11)) ortalaması = eta = 1 DDIM ortalaması (ağ çıktısında, float64)
with torch.no_grad():
    xb64 = Xtest[:64]
    en = 0.0
    for t in (1000, 800, 500, 200, 50, 10, 2):
        e0 = torch.randn(64, 1, 28, 28, device=cihaz, generator=torch.Generator(device=cihaz).manual_seed(t))
        xt_ = math.sqrt(AB[t]) * xb64 + math.sqrt(1 - AB[t]) * e0
        eh_ = eps_tahmin(model, xt_, t).double()
        xt64 = xt_.double()
        be = 1 - AB[t] / AB[t - 1]
        ddpm_ort = (1 / math.sqrt(AB[t] / AB[t - 1])) * (xt64 - be / math.sqrt(1 - AB[t]) * eh_)
        x0h_ = (xt64 - math.sqrt(1 - AB[t]) * eh_) / math.sqrt(AB[t])
        a0, ce, _ = adim_katsayilari(t, t - 1, 1.0)
        ddim_ort = a0 * x0h_ + ce * eh_
        en = max(en, float((ddpm_ort - ddim_ort).abs().max()))
    print(f"ağ çıktısıyla: DDPM Alg. 2 ortalaması ile eta = 1 DDIM ortalaması, 7 zaman adımında en büyük |fark| = {en:.2e}")

# ============================================================ 4. FID
baslik("4. FID: eta, sigma-şapka ve adım sayısı (1000 örnek, 3 tohum)")
N = 1000
taban = []
for tohum in range(5):
    sec = torch.randperm(len(Xtest), generator=torch.Generator().manual_seed(tohum))[:N]
    taban.append(d9.degerlendir(sinif, Xtest[sec.to(cihaz)], mu_ref, S_ref)[0])
print(f"taban: rastgele {N} gerçek test görüntüsü (5 alt küme) FID = {', '.join(f'{f:.2f}' for f in taban)}; "
      f"ortalama {np.mean(taban):.3f}, std {np.std(taban, ddof=1):.3f}")
print("(Ders 0009 FID'i; Inception FID'iyle karşılaştırılamaz. 1000 örnekte FID yukarı yanlıdır.)")


def xt_uret(tohum):
    g = torch.Generator(device=cihaz).manual_seed(100 + tohum)
    return torch.randn(N, 1, 28, 28, device=cihaz, generator=g)


def gurultu(tohum):
    return torch.Generator(device=cihaz).manual_seed(500 + tohum)


KIPLER = [(0.0, "eta=0 (DDIM)"), (0.5, "eta=0,5"), (1.0, "eta=1"), ("sapka", "sigma-şapka")]
SAYILAR = [10, 20, 50, 100]
TOHUMLAR = [0, 1, 2]
fid_t, sure_t, cikti0 = {}, {}, {}
for kip, ad in KIPLER:
    for S in SAYILAR:
        fl = []
        for k in TOHUMLAR:
            senk(); t1 = time.time()
            xs = ornekle(model, xt_uret(k), S, kip, gurultu(k))
            senk(); dt = time.time() - t1
            fl.append(d9.degerlendir(sinif, xs, mu_ref, S_ref)[0])
            if k == 0:
                sure_t[(kip, S)] = dt
                cikti0[(kip, S)] = xs
        fid_t[(kip, S)] = fl
    print(f"{ad:13s}: " + " | ".join(f"S={S}: {np.mean(fid_t[(kip, S)]):7.2f} ± {np.std(fid_t[(kip, S)], ddof=1):5.2f}" for S in SAYILAR))
print(f"zaman: tohum 0, {N} örnek; eta=0 S=10/20/50/100: "
      + ", ".join(f"{sure_t[(0.0, S)]:.2f} s" for S in SAYILAR))

# S = 1000 başvurular (tek tohum)
senk(); t1 = time.time()
x_ddim1000 = ornekle(model, xt_uret(0), 1000, 0.0)
senk(); sure_ddim1000 = time.time() - t1
fid_ddim1000 = d9.degerlendir(sinif, x_ddim1000, mu_ref, S_ref)[0]
senk(); t1 = time.time()
x_ddpm1000 = ornekle(model, xt_uret(0), 1000, "sapka", gurultu(0))
senk(); sure_ddpm1000 = time.time() - t1
fid_ddpm1000 = d9.degerlendir(sinif, x_ddpm1000, mu_ref, S_ref)[0]
print(f"S = 1000, tohum 0: DDIM (eta=0) FID {fid_ddim1000:.2f}, {sure_ddim1000:.1f} s ({1000 * sure_ddim1000 / N:.1f} ms/örnek); "
      f"DDPM (sigma-şapka, Ders 0009 örnekleyicisi) FID {fid_ddpm1000:.2f}, {sure_ddpm1000:.1f} s ({1000 * sure_ddpm1000 / N:.1f} ms/örnek)")
print("ms/örnek (tohum 0): " + ", ".join(f"S={S}: {1000 * sure_t[(0.0, S)] / N:.2f}" for S in SAYILAR)
      + f", S=1000: {1000 * sure_ddim1000 / N:.2f}")
print(f"hız: S = 1000 / S = 10 süre oranı {sure_ddim1000 / sure_t[(0.0, 10)]:.1f}; 1000 / 50: {sure_ddim1000 / sure_t[(0.0, 50)]:.1f}")

# ============================================================ 5. belirlenimcilik ve içerik tutarlılığı
baslik("5. Belirlenimcilik ve x_T'nin taşıdığı içerik (tohum 0, 1000 örnek)")
xa = ornekle(model, xt_uret(0), 50, 0.0)
xb_ = ornekle(model, xt_uret(0), 50, 0.0)
print(f"eta = 0, S = 50, aynı x_T, iki çalıştırma: en büyük |fark| = {float((xa - xb_).abs().max()):.3e}, "
      f"bit düzeyinde eşit: {bool(torch.equal(xa, xb_))}")
xc = ornekle(model, xt_uret(0), 50, 1.0, gurultu(0))
xd = ornekle(model, xt_uret(0), 50, 1.0, torch.Generator(device=cihaz).manual_seed(900))
xe = ornekle(model, xt_uret(0), 50, 1.0, gurultu(0))
print(f"eta = 1, S = 50, aynı x_T, aynı gürültü tohumu: en büyük |fark| = {float((xc - xe).abs().max()):.3e}; "
      f"farklı gürültü tohumu: ortalama |fark| = {float((xc - xd).abs().mean()):.4f}")


@torch.no_grad()
def sinif_tahmin(x):
    return torch.cat([sinif(((x[i:i + 500].clamp(-1, 1) + 1) / 2)).argmax(1) for i in range(0, len(x), 500)])


def rmse01(a, b):
    return float((((a - b).clamp(-2, 2) / 2) ** 2).mean().sqrt())


ref_sinif = sinif_tahmin(x_ddim1000)
print("DDIM (eta=0) çıktısı ile S = 1000 DDIM çıktısı (aynı x_T): [0,1] ölçeğinde RMSE, sınıf uyumu")
uyum_s = {}
for S in SAYILAR:
    x = cikti0[(0.0, S)]
    uyum_s[S] = (rmse01(x, x_ddim1000), float((sinif_tahmin(x) == ref_sinif).float().mean()))
    print(f"  S = {S:4d}: RMSE {uyum_s[S][0]:.4f}, sınıf uyumu {uyum_s[S][1]:.3f}")
print(f"eta = 1, S = 50 iki farklı gürültü tohumu: RMSE {rmse01(xc, xd):.4f}, sınıf uyumu "
      f"{float((sinif_tahmin(xc) == sinif_tahmin(xd)).float().mean()):.3f}; eta = 1 ile S=1000 DDIM: "
      f"RMSE {rmse01(xc, x_ddim1000):.4f}, sınıf uyumu {float((sinif_tahmin(xc) == ref_sinif).float().mean()):.3f}")
print(f"sınıf uyumu rastgele eşleşme beklentisi ~ 0,10 (10 sınıf); farklı x_T ile S = 50 DDIM: "
      f"{float((sinif_tahmin(cikti0[(0.0, 50)]) == sinif_tahmin(ornekle(model, xt_uret(1), 50, 0.0))).float().mean()):.3f}")

# ============================================================ 6. alt dizi türü
baslik("6. Alt dizi: doğrusal ve kare (eta = 0, tohum 0)")
fid_kare = {}
for S in (10, 20, 50):
    xs = ornekle(model, xt_uret(0), S, 0.0, tur="kare")
    fid_kare[S] = d9.degerlendir(sinif, xs, mu_ref, S_ref)[0]
    print(f"S = {S:3d}: doğrusal FID {fid_t[(0.0, S)][0]:.2f}, kare FID {fid_kare[S]:.2f}; kare dizinin ilk üç adımı {zaman_dizisi(S, 'kare')[1:4].tolist()}")

# ============================================================ 7. tersine çevirme
baslik("7. DDIM tersine çevirme (500 test görüntüsü)")
x_gercek = Xtest[:500]
rec = {}
for S in (10, 20, 50, 100, 200, 500):
    zz = kodla(model, x_gercek, S)
    yk = ornekle(model, zz, S, 0.0)
    rec[S] = float((((yk - x_gercek) / 2) ** 2).mean())
    print(f"S = {S:3d}: kodlama + çözme, piksel başına MSE ([0,1] ölçeği) = {rec[S]:.6f}, kodlanan x_T: ort {float(zz.mean()):+.4f}, std {float(zz.std()):.4f}, "
          f"|x_T|/28 = {float(zz.flatten(1).norm(dim=1).mean()) / 28:.4f}")
zz = kodla(model, x_gercek[:200], 1000)
yk = ornekle(model, zz, 1000, 0.0)
rec[1000] = float((((yk - x_gercek[:200]) / 2) ** 2).mean())
print(f"S = 1000 (yalnız ilk 200 görüntü): MSE = {rec[1000]:.6f}, kodlanan x_T: ort {float(zz.mean()):+.4f}, std {float(zz.std()):.4f}, "
      f"|x_T|/28 = {float(zz.flatten(1).norm(dim=1).mean()) / 28:.4f}")
z50 = kodla(model, x_gercek, 50)
yk_ddpm = ornekle(model, z50, 50, 1.0, gurultu(0))
print(f"S = 50: kodlama DDIM, çözme eta = 1: MSE = {float((((yk_ddpm - x_gercek) / 2) ** 2).mean()):.6f} (DDIM çözme: {rec[50]:.6f})")
print(f"yeniden kurulan görüntünün sınıfı gerçekle aynı: S = 50: {float((sinif_tahmin(ornekle(model, z50, 50, 0.0)) == sinif_tahmin(x_gercek)).float().mean()):.3f}")
print(f"karşılaştırma: makale Tablo 2 (CIFAR-10): S = 10 -> 0,014; 50 -> 0,0023; 1000 -> 0,0001 (farklı veri ve model)")
yk50 = ornekle(model, z50, 50, 0.0)

# ============================================================ 8. ara değerleme
baslik("8. Gizil gürültüde ara değerleme (S = 50, eta = 0)")


def slerp(a, b, lam):
    om = torch.acos((a.flatten() @ b.flatten()) / (a.norm() * b.norm()))
    return (torch.sin((1 - lam) * om) * a + torch.sin(lam * om) * b) / torch.sin(om)


lams = [i / 8 for i in range(9)]
g = torch.Generator(device=cihaz).manual_seed(77)
cift = [torch.randn(2, 1, 28, 28, device=cihaz, generator=g) for _ in range(8)]
lin_n, sl_n, lin_g, sl_g = [], [], [], []
ara = {}
for j, (a, b) in enumerate(cift):
    zl = torch.stack([(1 - l) * a + l * b for l in lams])
    zs = torch.stack([slerp(a, b, l) for l in lams])
    xl = ornekle(model, zl, 50, 0.0)
    xs_ = ornekle(model, zs, 50, 0.0)
    lin_n.append(float(zl[4].norm())); sl_n.append(float(zs[4].norm()))
    pl = torch.softmax(sinif((xl[4:5].clamp(-1, 1) + 1) / 2), 1).max().item()
    ps = torch.softmax(sinif((xs_[4:5].clamp(-1, 1) + 1) / 2), 1).max().item()
    lin_g.append(pl); sl_g.append(ps)
    ara[j] = (xl, xs_)
print(f"|x_T|: uçlar ort. {np.mean([float(a.norm()) for a, b in cift]):.2f} (beklenen sqrt(784) = 28); λ=0,5'te doğrusal {np.mean(lin_n):.2f}, küresel {np.mean(sl_n):.2f}")
print(f"λ = 0,5 örneğinde sınıflandırıcının en büyük olasılığı (8 çift ort.): doğrusal {np.mean(lin_g):.3f}, küresel {np.mean(sl_g):.3f}")
print(f"λ = 0,5 örneklerinin piksel std'si (8 çift ort.): doğrusal {np.mean([float(ara[j][0][4].std()) for j in ara]):.3f}, "
      f"küresel {np.mean([float(ara[j][1][4].std()) for j in ara]):.3f}; uç örnekler {np.mean([float(ara[j][1][0].std()) for j in ara]):.3f}")

# ============================================================ 9. şekiller
baslik("9. Şekiller")
# ornekler: satırlar (S, eta) ; sütun: aynı 10 x_T
satirlar, etiket = [], []
for S in (10, 20, 50):
    for kip, ad in KIPLER[:3]:
        satirlar.append(d9.izgara(cikti0[(kip, S)][:10], 1)); etiket.append(f"S={S}, {ad}")
satirlar.append(d9.izgara(x_ddim1000[:10], 1)); etiket.append("S=1000, eta=0")
big = np.concatenate(satirlar, axis=0)
fig, ax = plt.subplots(figsize=(6.2, 7.2))
ax.imshow(big, cmap="gray", vmin=0, vmax=1)
ax.set_yticks([14 + 28 * i for i in range(len(etiket))]); ax.set_yticklabels(etiket, fontsize=8)
ax.set_xticks([]); ax.set_title("Aynı 10 başlangıç gürültüsü x_T, farklı (S, eta)", fontsize=10)
fig.tight_layout(); fig.savefig(CIKTI / "0012_ornekler.png", dpi=130); plt.close(fig)

fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 4))
for (kip, ad), r in zip(KIPLER, ("C0", "C2", "C3", "C1")):
    mu = [np.mean(fid_t[(kip, S)]) for S in SAYILAR]; sd = [np.std(fid_t[(kip, S)], ddof=1) for S in SAYILAR]
    a1.errorbar(SAYILAR, mu, yerr=sd, marker="o", color=r, label=ad, capsize=3)
a1.axhline(fid_ddpm1000, color="k", ls="--", lw=1, label=f"DDPM S=1000 ({fid_ddpm1000:.1f})")
a1.axhline(float(np.mean(taban)), color="gray", ls=":", lw=1, label=f"gerçek veri tabanı ({np.mean(taban):.1f})")
a1.set_xscale("log"); a1.set_yscale("log"); a1.set_xlabel("örnekleme adımı S (ağ çağrısı)"); a1.set_ylabel("FID (1000 örnek)")
a1.set_title("FID ve adım sayısı (3 tohum, ±1 std)"); a1.legend(fontsize=8)
Sk = sorted(rec)  # S = 1000: 200 görüntü
a2.plot(Sk, [rec[S] for S in Sk], "o-", color="C0")
a2.set_xscale("log"); a2.set_yscale("log"); a2.set_xlabel("S (kodlama ve çözme adımı)"); a2.set_ylabel("piksel başına MSE ([0,1] ölçeği)")
a2.set_title("DDIM tersine çevirme: geri kurma hatası")
fig.tight_layout(); fig.savefig(CIKTI / "0012_fid_geri_kurma.png", dpi=130); plt.close(fig)

satirlar = []
for j in (0, 1):
    satirlar.append(d9.izgara(ara[j][0], 1)); satirlar.append(d9.izgara(ara[j][1], 1))
fig, ax = plt.subplots(figsize=(7.5, 3.4))
ax.imshow(np.concatenate(satirlar, axis=0), cmap="gray", vmin=0, vmax=1)
ax.set_yticks([14 + 28 * i for i in range(4)]); ax.set_yticklabels(["doğrusal 1", "küresel 1", "doğrusal 2", "küresel 2"], fontsize=8)
ax.set_xticks([14 + 28 * i for i in range(9)]); ax.set_xticklabels([f"{l:.3g}".replace(".", ",") for l in lams], fontsize=8)
ax.set_xlabel("λ"); ax.set_title("x_T ara değerlemesi, DDIM S=50", fontsize=10)
fig.tight_layout(); fig.savefig(CIKTI / "0012_interpolasyon.png", dpi=130); plt.close(fig)

fig, ax = plt.subplots(1, 3, figsize=(10, 2.6))
ax[0].imshow(d9.izgara(x_gercek[:8], 1), cmap="gray", vmin=0, vmax=1); ax[0].set_title("gerçek", fontsize=9)
ax[1].imshow(d9.izgara(z50[:8], 1), cmap="gray"); ax[1].set_title("kodlanan x_T (S=50)", fontsize=9)
ax[2].imshow(d9.izgara(yk50[:8], 1), cmap="gray", vmin=0, vmax=1); ax[2].set_title("yeniden kurulan", fontsize=9)
for a in ax:
    a.axis("off")
fig.tight_layout(); fig.savefig(CIKTI / "0012_kodlama.png", dpi=130); plt.close(fig)
print("şekiller: 0012_ornekler.png, 0012_fid_geri_kurma.png, 0012_interpolasyon.png, 0012_kodlama.png")
print(f"tepe GPU belleği {torch.cuda.max_memory_allocated() / 2**30:.2f} GB" if cihaz == "cuda" else "")
print(f"toplam süre: {time.time() - T0:.1f} sn")
