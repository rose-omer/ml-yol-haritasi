"""Ders 0018 — Proje: gizil uzayda flow matching ve rectified flow (MNIST, Ders 0003 VAE'si dondurulmuş).

Zaman kuralı (Ders 0016-0017): t = 0 gürültü X0, t = 1 veri X1; X_t = t X1 + (1-t) X0.
Hat: VAE kodlayıcı (dondurulmuş) -> gizil z (16 boyut) -> ölçek c = 1/std -> x1 = c z
     hız ağı v(x, t) (MLP, sinüs zaman gömmesi) -> Euler -> x1 / c -> VAE kod çözücü -> FID (Ders 0001).
Bölümler:
  1. Elle örnekler (CPU, float64): ölçek, CFM ve RF hedefi, Euler adımları, reflow maliyet hesabı.
  2. VAE ve gizil istatistikleri, ölçek çarpanı; FID tabanları.
  3. Eğitim: CFM (sigma_min = 0,01), 1-rectified flow (sigma_min = 0), reflow (200000 ve 20000 çift).
  4. Düzlük, maliyet; adım sayısına göre FID tablosu (3 örnekleme tohumu); şekiller.
Ders 0003 (VAE), 0009 (FID, sınıflandırıcı, zaman gömmesi) ve 0001 (sınıflandırıcı ağırlığı) içe aktarılır.
Çalıştırma (GPU kuralı):
  python araclar/gpu_calistir.py asama-5/.venv-gpu/Scripts/python.exe -X utf8 asama-6/kod/0018_gizil_flow_matching.py > asama-6/kod/cikti/0018_cikti.txt
"""
import copy
import importlib.util
import json
import math
import random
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


v3 = yukle("v3", "0003_vae_egitim.py")        # VAE, vae_yukle, mnist
d9 = yukle("d9", "0009_ddpm_unet.py")         # Siniflandirici, fid_hesapla, zaman_gommesi, ema_guncelle


def baslik(s):
    print("\n" + "=" * 70 + f"\n{s}\n" + "=" * 70, flush=True)


def tohum_sabitle(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


# ---------------------------------------------------------------- ayarlar (tek yerde)
GIZIL = 16
ADIM, BATCH, LR, ISINMA, EMA = 20000, 1024, 1e-3, 200, 0.999
SMIN_CFM = 0.01                                # CFM: Lipman (22)-(23), sigma_min = 0,01
N_CIFT, N_CIFT_AZ = 200000, 20000              # reflow çift sayıları
K_UR = 100                                     # reflow çiftlerini üretirken Euler adımı
N_FID = 10000
ADIMLAR = (1, 2, 4, 8, 20, 100)
TOHUM_ORNEK = (0, 1, 2)


# ---------------------------------------------------------------- hız ağı (MLP + zaman gömmesi)
# >>> hiz_agi
class HizAgi(nn.Module):
    """v(x, t): 16 boyutlu gizil için artık MLP. t in [0, 1]; gömme 1000 t ile (Ders 0009 sinüs gömmesi)."""

    def __init__(self, d=GIZIL, h=512, derinlik=4, d_zaman=128):
        super().__init__()
        self.d_zaman = d_zaman
        self.zaman = nn.Sequential(nn.Linear(d_zaman, h), nn.SiLU(), nn.Linear(h, h))
        self.giris = nn.Linear(d, h)
        self.bloklar = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(h), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, h)) for _ in range(derinlik)])
        self.cikis = nn.Linear(h, d)
        nn.init.zeros_(self.cikis.weight)
        nn.init.zeros_(self.cikis.bias)

    def forward(self, x, t):
        if not torch.is_tensor(t):
            t = torch.full((x.shape[0],), float(t), device=x.device)
        te = self.zaman(d9.zaman_gommesi(1000.0 * t.reshape(-1), self.d_zaman))
        h = self.giris(x)
        for b in self.bloklar:
            h = h + b(h + te)
        return self.cikis(h)
# <<< hiz_agi


# ---------------------------------------------------------------- eğitim
# >>> egit
def egit(x1_ornekle, smin, tohum, adim=ADIM, ciftler=None, baslangic=None, lr=LR, ad=""):
    """Kayıp: E || (x1 - (1-smin) x0) - v(psi_t(x0), t) ||^2, psi_t = (1-(1-smin) t) x0 + t x1  (Lipman (22)-(23)).
    smin = 0 ise rectified flow (RF (1)). `ciftler` = (Z0, Z1) verilirse (x0, x1) bu havuzdan (reflow).
    Döndürür: (EMA ağı, son 1000 adım kayıp ortalaması, süre sn)."""
    tohum_sabitle(tohum)
    model = HizAgi().to(CIHAZ)
    if baslangic is not None:
        model.load_state_dict(baslangic.state_dict())
    ema = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    son, t0 = [], time.time()
    for i in range(1, adim + 1):
        for g in opt.param_groups:
            g["lr"] = lr * min(1.0, i / ISINMA) * 0.5 * (1 + math.cos(math.pi * i / adim))
        if ciftler is None:
            x1 = x1_ornekle(BATCH)
            x0 = torch.randn_like(x1)
        else:
            j = torch.randint(0, ciftler[0].shape[0], (BATCH,), device=CIHAZ)
            x0, x1 = ciftler[0][j], ciftler[1][j]
        t = torch.rand(BATCH, 1, device=CIHAZ)
        xt = (1 - (1 - smin) * t) * x0 + t * x1
        hedef = x1 - (1 - smin) * x0
        kayip = ((model(xt, t) - hedef) ** 2).sum(1).mean()
        opt.zero_grad(set_to_none=True)
        kayip.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        d9.ema_guncelle(ema, model, EMA)
        if i > adim - 1000:
            son.append(kayip.item())
        if i % 5000 == 0:
            print(f"  [{ad}] adım {i:5d}: kayıp {kayip.item():.4f}  ({time.time() - t0:.0f} sn)", flush=True)
    for p in ema.parameters():
        p.requires_grad_(False)
    return ema, float(np.mean(son)), time.time() - t0
# <<< egit


# >>> ornekle
@torch.no_grad()
def euler(m, x, n):
    """Euler, t = 0'dan 1'e n adım; n ağ çağrısı."""
    h = 1.0 / n
    for k in range(n):
        x = x + h * m(x, k * h)
    return x


@torch.no_grad()
def rk4(m, x, n):
    h = 1.0 / n
    for k in range(n):
        t = k * h
        k1 = m(x, t)
        k2 = m(x + h / 2 * k1, t + h / 2)
        k3 = m(x + h / 2 * k2, t + h / 2)
        k4 = m(x + h * k3, t + h)
        x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return x


@torch.no_grad()
def duzluk(m, x0, n=40):
    """S(Z) = integral_0^1 E || (Z1 - Z0) - v(Z_t, t) ||^2 dt, RF (3); RK4 yörüngesi, yamuk kuralı."""
    h = 1.0 / n
    zs, vs = [x0], [m(x0, 0.0)]
    x = x0
    for k in range(n):
        t = k * h
        with torch.no_grad():
            k1 = m(x, t)
            k2 = m(x + h / 2 * k1, t + h / 2)
            k3 = m(x + h / 2 * k2, t + h / 2)
            k4 = m(x + h * k3, t + h)
            x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            zs.append(x)
            vs.append(m(x, (k + 1) * h))
    d = zs[-1] - zs[0]
    ik = torch.stack([((v - d) ** 2).sum(1).mean() for v in vs]).double().cpu()
    maliyet = float((d ** 2).sum(1).mean())
    return float(torch.trapezoid(ik, dx=h)), maliyet
# <<< ornekle


# ====================================================================== 1. elle örnekler
def elle():
    baslik("1. Elle örnekler (CPU, float64)")
    D = torch.float64
    # (a) gizil ölçek çarpanı: tek boyut, 5 örnek
    z = torch.tensor([0.8, -1.5, 0.3, 1.9, -0.4], dtype=D)
    mu_, s_ = z.mean().item(), z.std(unbiased=False).item()
    c = 1.0 / s_
    print(f"(a) z = {z.tolist()}: ortalama {mu_:.4f}, sapma kareleri {[round((v - mu_) ** 2, 4) for v in z.tolist()]}, "
          f"varyans {s_ ** 2:.4f}, std {s_:.4f}, c = 1/std = {c:.4f}")
    print(f"    c z = {[round(v, 4) for v in (c * z).tolist()]}; ölçekli std = {(c * z).std(unbiased=False).item():.4f}")
    # (b) OT yolu: iki boyutlu x0, x1; t = 0,3
    x0 = torch.tensor([0.5, -1.0], dtype=D)
    x1 = torch.tensor([1.2, 0.4], dtype=D)
    t = 0.3
    xt = t * x1 + (1 - t) * x0
    hedef = x1 - x0
    v = torch.tensor([0.5, 1.0], dtype=D)
    print(f"(b) x0 = {x0.tolist()}, x1 = {x1.tolist()}, t = {t}")
    print(f"    sigma_min = 0: x_t = t x1 + (1-t) x0 = {[round(a, 4) for a in xt.tolist()]}; hedef x1 - x0 = {hedef.tolist()}")
    print(f"    v = {v.tolist()}: fark {(v - hedef).tolist()}, kayıp = {((v - hedef) ** 2).sum().item():.4f}")
    sm = 0.01
    xts = (1 - (1 - sm) * t) * x0 + t * x1
    hs = x1 - (1 - sm) * x0
    print(f"    sigma_min = {sm}: x_t = (1 - (1-sigma_min) t) x0 + t x1 = {[round(a, 4) for a in xts.tolist()]}; "
          f"hedef x1 - (1-sigma_min) x0 = {[round(a, 4) for a in hs.tolist()]}")
    print(f"    t = 1'de psi_1 = x1 + sigma_min x0 = {[round(a, 4) for a in (x1 + sm * x0).tolist()]} (veriden {sm} x0 kadar sapar)")
    # (c) tam hız alanıyla Euler: 1B, X1 in {+1, -1}, x0 = -0,5 (Ders 0017 alanı)
    def um(tt, x):
        return (math.tanh(x * tt / (1 - tt) ** 2) - x) / (1 - tt)
    print("(c) 1B alan v(x,t) = (tanh(x t/(1-t)^2) - x)/(1-t), x0 = -0,5; Euler adımları (Ders 0017):")
    for n in (1, 2, 4):
        x, izler = -0.5, []
        for k in range(n):
            tk = k / n
            vk = um(tk, x)
            xn = x + vk / n
            izler.append(f"t={tk:.2f}: v={vk:+.4f}, x={x:+.4f}->{xn:+.4f}")
            x = xn
        print(f"    n = {n}: " + "; ".join(izler))
    xr = -0.5
    for k in range(4000):
        h = 0.999 / 4000
        tk = k * h
        k1 = um(tk, xr); k2 = um(tk + h / 2, xr + h / 2 * k1); k3 = um(tk + h / 2, xr + h / 2 * k2); k4 = um(tk + h, xr + h * k3)
        xr += h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    print(f"    kesin akış (RK4, t = 0,999): x = {xr:+.4f} (veri noktası -1)")
    # (d) reflow maliyeti
    P, K, B, A = N_CIFT, K_UR, BATCH, ADIM
    print(f"(d) reflow maliyeti: çift üretimi = {P} çift x {K} adım = {P * K:,} ağ çağrısı (yalnız ileri geçiş)")
    print(f"    eğitim = {A} adım x batch {B} x 3 (ileri + geri ~ 3 ileri) = {A * B * 3:,} ileri-eşdeğer çağrı")
    print(f"    oran (üretim / eğitim) = {P * K / (A * B * 3):.3f};  her çift 2 x {GIZIL} sayı = {2 * GIZIL * 4} bayt (float32): "
          f"{P * 2 * GIZIL * 4 / 1e6:.1f} MB")
    print(f"    eğitim başına bakılan çift: {A * B:,}; {P:,} çift havuzunda her çift ortalama {A * B / P:.1f} kez görülür; "
          f"{N_CIFT_AZ:,} çiftte {A * B / N_CIFT_AZ:.1f} kez")
    # (e) Gauss veride kayıp tabanı: x1 ~ N(0, I); koşullu varyans 2 - (2t-1)^2 / (t^2 + (1-t)^2) boyut başına
    xg, wg = np.polynomial.legendre.leggauss(200)
    tg, wg = 0.5 * (xg + 1), 0.5 * wg
    kosul = 2 - (2 * tg - 1) ** 2 / (tg ** 2 + (1 - tg) ** 2)
    print(f"(e) Gauss veri x1 ~ N(0, I), x0 ~ N(0, I): E[(x1-x0) | x_t] doğrusal; boyut başına en küçük kayıp "
          f"2 - (2t-1)^2/(t^2+(1-t)^2); t = 0: {2 - 1 / 1:.4f}, t = 0,5: {2 - 0 / 0.5:.4f}, t = 1: {2 - 1 / 1:.4f}")
    print(f"    integral = {float((wg * kosul).sum()):.6f}  (kapalı biçim pi/2 = {math.pi / 2:.6f});  16 boyut: {16 * math.pi / 2:.4f}")


# ====================================================================== ana akış
def main():
    elle()
    baslik("2. VAE (Ders 0003, gizil 16) ve gizil istatistikleri")
    print(f"torch {torch.__version__}, cihaz {CIHAZ}, {torch.cuda.get_device_name(0) if CIHAZ == 'cuda' else ''}")
    vae = v3.vae_yukle(GIZIL, CIHAZ)
    for p in vae.parameters():
        p.requires_grad_(False)
    veri = v3.mnist(CIHAZ)
    Xe, Xt = veri["egitim"], veri["test"]
    sk = torch.load(d9.SINIFLANDIRICI, map_location=CIHAZ, weights_only=False)
    sinif = d9.Siniflandirici().to(CIHAZ)
    sinif.load_state_dict(sk["durum"])
    sinif.eval()
    mu_ref, S_ref = sk["mu_egitim"], sk["sigma_egitim"]
    print(f"VAE parametre sayısı {sum(p.numel() for p in vae.parameters()):,} (dondurulmuş); eğitim {tuple(Xe.shape)}, test {tuple(Xt.shape)}")

    @torch.no_grad()
    def kodla_hepsi(X):
        mus, lvs = [], []
        for i in range(0, len(X), 5000):
            m_, lv_ = vae.kodla(X[i:i + 5000])
            mus.append(m_)
            lvs.append(lv_)
        return torch.cat(mus), torch.cat(lvs)

    mu_e, lv_e = kodla_hepsi(Xe)
    sig_e = torch.exp(0.5 * lv_e)
    tohum_sabitle(0)
    z_e = mu_e + sig_e * torch.randn_like(mu_e)                 # bir çekim: z ~ q(z|x)
    sigma_z = z_e.std().item()
    sigma_mu = mu_e.std().item()
    c = 1.0 / sigma_z
    print(f"z = mu + sigma eps (60000 x 16): ortalama {z_e.mean().item():+.5f}, std {sigma_z:.5f}  (LDM Ek G: z <- z / std)")
    print(f"mu tek başına: std {sigma_mu:.5f}  -> 1/std = {1 / sigma_mu:.5f}  (yanlış seçim: sonsal belirsizliği saymaz)")
    print(f"ölçek çarpanı c = 1/std(z) = {c:.5f}; ölçekli std = {(c * z_e).std().item():.5f}")
    sd_boyut = z_e.std(0)
    mu_boyut = mu_e.var(0)
    etkin = int((mu_boyut > 0.01).sum())
    print(f"boyut başına std(z): en küçük {sd_boyut.min().item():.4f}, ortanca {sd_boyut.median().item():.4f}, en büyük {sd_boyut.max().item():.4f}")
    print(f"boyut başına Var_x(mu_j): " + " ".join(f"{v:.3f}" for v in mu_boyut.tolist()))
    print(f"etkin boyut (Var_x(mu_j) > 0,01): {etkin} / {GIZIL}")
    print(f"ortalama sonsal std (sigma_j(x) ortalaması): {sig_e.mean().item():.4f}; ortalama |z| ekseninde basıklık (ölçekli): "
          f"{(((c * z_e - (c * z_e).mean(0)) ** 4).mean(0) / ((c * z_e).var(0, unbiased=False) ** 2)).mean().item():.3f} (Gauss için 3)")

    @torch.no_grad()
    def coz(z_olcekli):
        """Ölçekli gizil -> görüntü olasılıkları [0, 1]."""
        return torch.cat([torch.sigmoid(vae.coz(z_olcekli[i:i + 5000] / c)) for i in range(0, len(z_olcekli), 5000)])

    @torch.no_grad()
    def fid_olc(x01):
        oz = torch.cat([sinif.oznitelik(x01[i:i + 2000]).double().cpu() for i in range(0, len(x01), 2000)]).numpy()
        return d9.fid_hesapla(oz.mean(0), np.cov(oz, rowvar=False), mu_ref, S_ref)

    # tabanlar
    baslik("FID tabanları (N = 10000; referans = 60000 eğitim görüntüsü; sınıflandırıcı öznitelikleri, Ders 0001)")
    tohum_sabitle(1)
    tb = {}
    tb["gercek_test"] = fid_olc(Xt)
    mu_t, _ = kodla_hepsi(Xt)
    tb["vae_yeniden_kurma"] = fid_olc(torch.sigmoid(vae.coz(mu_t)))
    ix = torch.randperm(60000, device=CIHAZ)[:N_FID]
    tb["vae_sonsal_ornek"] = fid_olc(coz(c * z_e[ix]))
    tb["vae_onsel_N01"] = fid_olc(coz(torch.randn(N_FID, GIZIL, device=CIHAZ)))
    print(f"gerçek test görüntüleri                          : FID {tb['gercek_test']:.3f}")
    print(f"VAE yeniden kurma (test, z = mu)                 : FID {tb['vae_yeniden_kurma']:.3f}")
    print(f"VAE: gerçek eğitim görüntüsünün z ~ q(z|x) örneği, kod çözücü: FID {tb['vae_sonsal_ornek']:.3f}  (gizil modeller için alt sınır)")
    print(f"VAE: z ~ N(0, I) (öncül), kod çözücü             : FID {tb['vae_onsel_N01']:.3f}  (Ders 0003'ün öncülden üretimi)")

    def x1_ornekle(B):
        i = torch.randint(0, mu_e.shape[0], (B,), device=CIHAZ)
        return c * (mu_e[i] + sig_e[i] * torch.randn(B, GIZIL, device=CIHAZ))

    # ------------------------------------------------------------ eğitim
    baslik("3. Eğitim (aynı tohum, aynı mimari: artık MLP 4 blok x 512, EMA 0,999, 20000 adım, batch 1024)")
    tohum_sabitle(0)
    nparam = sum(p.numel() for p in HizAgi().parameters())
    print(f"hız ağı parametre sayısı {nparam:,}; AdamW lr {LR}, kosinüs, ısınma {ISINMA}, düzgün t")
    sonuc = {"taban": tb, "c": c, "sigma_z": sigma_z, "param": nparam}
    mod, sure, kayip = {}, {}, {}
    mod["cfm"], kayip["cfm"], sure["cfm"] = egit(x1_ornekle, SMIN_CFM, 0, ad="CFM sigma_min=0,01")
    mod["rf1"], kayip["rf1"], sure["rf1"] = egit(x1_ornekle, 0.0, 0, ad="1-RF")
    for k in ("cfm", "rf1"):
        print(f"{k}: eğitim süresi {sure[k]:.1f} sn ({1000 * sure[k] / ADIM:.1f} ms/adım), son 1000 adım kaybı {kayip[k]:.4f}")

    # reflow çiftleri
    baslik("Reflow: 1-RF ile (Z0, Z1) çiftleri üret")
    tohum_sabitle(7)
    t0 = time.time()
    z0p = torch.randn(N_CIFT, GIZIL, device=CIHAZ)
    z1p = torch.cat([euler(mod["rf1"], z0p[i:i + 20000], K_UR) for i in range(0, N_CIFT, 20000)])
    torch.cuda.synchronize()
    sure_cift = time.time() - t0
    z1rk = rk4(mod["rf1"], z0p[:10000], 50)
    fark = (z1p[:10000] - z1rk).norm(dim=1)
    print(f"{N_CIFT} çift, her biri {K_UR} Euler adımı: {N_CIFT * K_UR:,} ağ çağrısı, {sure_cift:.1f} sn "
          f"({1e6 * sure_cift / (N_CIFT * K_UR):.2f} mikrosn/çağrı)")
    print(f"Euler-{K_UR} ile RK4-50 uç noktaları arası ortalama uzaklık {fark.mean().item():.4f} "
          f"(ortalama |z1| = {z1rk.norm(dim=1).mean().item():.4f}); bağıl {fark.mean().item() / z1rk.norm(dim=1).mean().item():.4f}")
    veri_norm = (c * z_e).norm(dim=1).mean().item()
    print(f"gerçek ölçekli gizillerin ortalama normu {veri_norm:.4f}; üretilen z1 normu {z1p.norm(dim=1).mean().item():.4f}; "
          f"üretilen z1 ortalama std {z1p.std().item():.4f}")
    print(f"E|X1 - X0|^2 (bağımsız eşleşme) = {((x1_ornekle(100000) - torch.randn(100000, GIZIL, device=CIHAZ)) ** 2).sum(1).mean().item():.4f}"
          f"   E|Z1 - Z0|^2 (1-RF çiftleri) = {((z1p - z0p) ** 2).sum(1).mean().item():.4f}")

    cift_maliyeti_x = ((x1_ornekle(100000) - torch.randn(100000, GIZIL, device=CIHAZ)) ** 2).sum(1).mean().item()
    print(f"Gauss tabanı (bölüm 1e): 16 pi/2 = {16 * math.pi / 2:.4f}; ölçülen 1-RF kaybı {kayip['rf1']:.4f} (gerçek gizil Gauss'tan yapılı olduğundan tabanın altında)")
    mod["rf2"], kayip["rf2"], sure["rf2"] = egit(None, 0.0, 2, ciftler=(z0p, z1p), baslangic=mod["rf1"], lr=5e-4, ad="2-RF (200000 çift)")
    mod["rf2_az"], kayip["rf2_az"], sure["rf2_az"] = egit(None, 0.0, 3, ciftler=(z0p[:N_CIFT_AZ], z1p[:N_CIFT_AZ]),
                                                          baslangic=mod["rf1"], lr=5e-4, ad="2-RF (20000 çift)")
    for k in ("rf2", "rf2_az"):
        print(f"{k}: eğitim süresi {sure[k]:.1f} sn, son 1000 adım kaybı {kayip[k]:.4f}")
    sonuc["sure"], sonuc["sure_cift"], sonuc["kayip"] = sure, sure_cift, kayip

    # ------------------------------------------------------------ düzlük
    baslik("4. Düzlük S(Z) (RF (3)), maliyet ve bağıl düzlük (5000 gürültü, RK4 40 adım)")
    tohum_sabitle(11)
    xs = torch.randn(5000, GIZIL, device=CIHAZ)
    ad = {"cfm": "CFM (sigma_min 0,01)", "rf1": "1-RF", "rf2": "2-RF (200000 çift)", "rf2_az": "2-RF (20000 çift)"}
    print(f"{'model':<24}{'E|Z1-Z0|^2':>13}{'S(Z)':>10}{'S / maliyet':>13}")
    sonuc["duzluk"] = {}
    for k in ("cfm", "rf1", "rf2", "rf2_az"):
        S, mal = duzluk(mod[k], xs, 40)
        sonuc["duzluk"][k] = dict(S=S, maliyet=mal)
        print(f"{ad[k]:<24}{mal:13.4f}{S:10.4f}{S / mal:13.4f}")
    print(f"Özdeşlik (RF (13)), 1-RF: E|X1-X0|^2 - E|Z1-Z0|^2 = {cift_maliyeti_x:.4f} - {sonuc['duzluk']['rf1']['maliyet']:.4f} = "
          f"{cift_maliyeti_x - sonuc['duzluk']['rf1']['maliyet']:.4f};  S + V <= S + eğitim kaybı = {sonuc['duzluk']['rf1']['S']:.4f} + {kayip['rf1']:.4f} = "
          f"{sonuc['duzluk']['rf1']['S'] + kayip['rf1']:.4f}  (kayıp V'nin üst sınırıdır)")

    # ------------------------------------------------------------ FID tablosu
    baslik("5. FID tablosu: Euler, aynı başlangıç gürültüsü, N = 10000, 3 örnekleme tohumu (ortalama ± std, ddof = 1)")
    print("FID: kod çözücüden geçen örnekler, Ders 0001 MNIST sınıflandırıcı öznitelikleri, referans 60000 eğitim görüntüsü.")
    print("Ders 0009'daki piksel uzayı DDIM/DDPM değerleriyle aynı ölçekte; Inception FID'iyle karşılaştırılamaz.")
    print(f"{'yöntem':<22}" + "".join(f"{'NFE=' + str(n):>16}" for n in ADIMLAR))
    tablo = {}
    for k in ("cfm", "rf1", "rf2", "rf2_az"):
        satir, tablo[k] = [], {}
        for n in ADIMLAR:
            f = []
            for ts in TOHUM_ORNEK:
                g = torch.Generator(device=CIHAZ).manual_seed(1000 + ts)
                x0 = torch.randn(N_FID, GIZIL, device=CIHAZ, generator=g)
                f.append(fid_olc(coz(euler(mod[k], x0, n))))
            tablo[k][n] = (float(np.mean(f)), float(np.std(f, ddof=1)), f)
            satir.append(f"{np.mean(f):9.3f} ± {np.std(f, ddof=1):5.3f}")
        print(f"{ad[k]:<22}" + "".join(f"{s:>16}" for s in satir), flush=True)
    sonuc["fid"] = {k: {str(n): dict(ort=v[0], std=v[1], fidler=v[2]) for n, v in tablo[k].items()} for k in tablo}
    print(f"taban: gerçek test {tb['gercek_test']:.3f}; VAE sonsal örnek (alt sınır) {tb['vae_sonsal_ornek']:.3f}; "
          f"VAE öncül N(0,I) {tb['vae_onsel_N01']:.3f}")

    # ------------------------------------------------------------ tek adım davranışı, moment denetimi
    baslik("6. Tek adım davranışı ve gizil moment denetimi")
    g = torch.Generator(device=CIHAZ).manual_seed(1000)
    x0 = torch.randn(N_FID, GIZIL, device=CIHAZ, generator=g)
    veri_ort, veri_std = (c * z_e).mean(0), (c * z_e).std(0)
    print(f"gerçek ölçekli gizil: boyut ortalamasının mutlak değeri ort. {veri_ort.abs().mean().item():.4f}, std ort. {veri_std.mean().item():.4f}")
    print(f"{'model':<24}{'NFE':>5}{'|ort - veri ort| ort.':>24}{'std ort.':>10}{'örnekler arası pikseller std':>30}")
    for k in ("cfm", "rf1", "rf2"):
        for n in (1, 20):
            zg = euler(mod[k], x0, n)
            gor = coz(zg)
            print(f"{ad[k]:<24}{n:5d}{(zg.mean(0) - veri_ort).abs().mean().item():24.4f}{zg.std(0).mean().item():10.4f}"
                  f"{gor.std(0).mean().item():30.4f}")
    gor_veri = Xt[:N_FID]
    print(f"gerçek test görüntüleri: piksel başına std ort. {gor_veri.std(0).mean().item():.4f}")
    # 1 ve 20 adım aynı gürültüden: piksel uzaklığı
    print("aynı gürültüden 1 ve 20 adımlı örnekler arasında ortalama piksel L2 uzaklığı (28 x 28, [0, 1]):")
    for k in ("cfm", "rf1", "rf2"):
        a, b = coz(euler(mod[k], x0, 1)), coz(euler(mod[k], x0, 20))
        print(f"  {ad[k]:<22}{(a - b).flatten(1).norm(dim=1).mean().item():8.4f}   gizilde: "
              f"{(euler(mod[k], x0, 1) - euler(mod[k], x0, 20)).norm(dim=1).mean().item():.4f}")

    # ------------------------------------------------------------ şekiller
    baslik("7. Şekiller")
    tohum_sabitle(5)
    gg = torch.Generator(device=CIHAZ).manual_seed(100)
    x0g = torch.randn(12, GIZIL, device=CIHAZ, generator=gg)
    satirlar = [("CFM, 1 adım", "cfm", 1), ("CFM, 20 adım", "cfm", 20), ("1-RF, 1 adım", "rf1", 1),
                ("1-RF, 20 adım", "rf1", 20), ("2-RF, 1 adım", "rf2", 1), ("2-RF, 20 adım", "rf2", 20)]
    fig, ax = plt.subplots(len(satirlar), 12, figsize=(12, 6.4))
    for r, (ba, k, n) in enumerate(satirlar):
        im = coz(euler(mod[k], x0g, n)).squeeze(1).cpu().numpy()
        for j in range(12):
            ax[r, j].imshow(im[j], cmap="gray", vmin=0, vmax=1)
            ax[r, j].set_xticks([]); ax[r, j].set_yticks([])
        ax[r, 0].set_ylabel(ba, rotation=0, ha="right", va="center", fontsize=8)
    plt.tight_layout()
    plt.savefig(CIKTI / "0018_izgara_1_ve_20.png", dpi=110)
    plt.close()

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    renk = {"cfm": "#e45756", "rf1": "#4c78a8", "rf2": "#54a24b", "rf2_az": "#f58518"}
    for k in ("cfm", "rf1", "rf2", "rf2_az"):
        ax[0].errorbar(ADIMLAR, [tablo[k][n][0] for n in ADIMLAR], yerr=[tablo[k][n][1] for n in ADIMLAR],
                       fmt="o-", color=renk[k], label=ad[k], capsize=2)
    ax[0].axhline(tb["vae_sonsal_ornek"], color="k", ls="--", lw=0.8, label="alt sınır (VAE sonsalı)")
    ax[0].axhline(tb["vae_onsel_N01"], color="gray", ls=":", lw=0.8, label="VAE öncülü N(0, I)")
    ax[0].set_xscale("log"); ax[0].set_yscale("log")
    ax[0].set_xlabel("Euler adım sayısı (NFE)"); ax[0].set_ylabel("FID"); ax[0].legend(fontsize=7)
    ax[1].hist((c * z_e).flatten().cpu().numpy(), bins=200, density=True, color="#4c78a8", alpha=0.7, label="ölçekli z")
    xx = np.linspace(-5, 5, 400)
    ax[1].plot(xx, np.exp(-xx ** 2 / 2) / math.sqrt(2 * math.pi), "k", lw=1, label="N(0, 1)")
    ax[1].set_xlabel("bileşen değeri"); ax[1].set_ylabel("yoğunluk"); ax[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(CIKTI / "0018_fid_olcek.png", dpi=110)
    plt.close()
    print("0018_izgara_1_ve_20.png, 0018_fid_olcek.png yazıldı")
    (CIKTI / "0018_sonuc.json").write_text(json.dumps(sonuc, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"tepe GPU bellek {torch.cuda.max_memory_allocated() / 1e9:.2f} GB; toplam süre {time.time() - T0:.0f} sn")


if __name__ == "__main__":
    main()
