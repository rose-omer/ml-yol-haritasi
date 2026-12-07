"""Ders 0015 — Proje: sıfırdan DDPM ve DDIM (MNIST).

Tek betik, üç aşama. Her aşama tek GPU çalıştırmasıdır (en çok 10 dk); sonuçlar
cikti/0015_sonuc.json içinde birikir, ağırlıklar cikti/0015_model.pt içindedir.

  egit           Elle örnekler (CPU) + etiket koşullu U-Net'i sıfırdan eğit (CFG Algoritma 1,
                 p_uncond = 0,1) + kontrol noktalarında FID + yapılandırma kaydı.
  degerlendir    İş listesi: DDIM (eta = 0 ve 1; S = 10, 20, 50, 100; 3 tohum), w taraması,
                 DDPM 1000 adım. Biten işi atlar, bütçe (varsayılan 420 s) dolunca durur;
                 "KALAN: 0" olana kadar yeniden çalıştırılır. DDPM işi 2000'lik parçalarla sürer.
  rapor          Özet tablolar, ezberleme denetimi, şekiller (CPU/GPU, kısa).

Çalıştırma (GPU kuralı, asama-6/kaynaklar/ortak.md):
  python araclar/gpu_calistir.py asama-5/.venv-gpu/Scripts/python.exe -X utf8 asama-6/kod/0015_ddpm_ddim_proje.py egit
  python araclar/gpu_calistir.py asama-5/.venv-gpu/Scripts/python.exe -X utf8 asama-6/kod/0015_ddpm_ddim_proje.py degerlendir
  (KALAN: 0 olana kadar yinele)
  python araclar/gpu_calistir.py asama-5/.venv-gpu/Scripts/python.exe -X utf8 asama-6/kod/0015_ddpm_ddim_proje.py rapor

Ders 0009'daki U-Net, takvim, EMA, sınıflandırıcı ve FID içe aktarılır (yeniden yazılmadı).
"""
import copy
import hashlib
import importlib.util
import json
import math
import platform
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

KOK = Path(__file__).resolve().parent
CIKTI = KOK / "cikti"
VERI = KOK.parent / "veri"
CIKTI.mkdir(exist_ok=True)
MODEL = CIKTI / "0015_model.pt"
SONUC = CIKTI / "0015_sonuc.json"
YAPI_DOSYA = CIKTI / "0015_yapi.json"
ORNEK_NPZ = CIKTI / "0015_ornekler.npz"
DDPM_KISMI = CIKTI / "0015_ddpm_kismi.npy"
DDPM_SURE = CIKTI / "0015_ddpm_kismi_sure.json"
T0 = time.time()

spec = importlib.util.spec_from_file_location("d9", KOK / "0009_ddpm_unet.py")
d9 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(d9)                                  # Ders 0009: takvim, UNet, EMA, FID, sınıflandırıcı

# ---------------------------------------------------------------- yapılandırma (tek yerde)
NULL = 10                                                    # "etiket yok" belirteci (CFG's null)
YAPI = dict(
    T=1000, beta_1=1e-4, beta_T=0.02,                        # DDPM §4 doğrusal takvim
    ayar=dict(kanallar=(32, 64, 128), d_sin=64, d_zaman=256, blok=2, dikkat_seviye=(2,), dropout=0.0,
              sinif_sayisi=10),
    adim=10000, batch=128, lr=3e-4, isinma=200, klip=1.0, ema=0.999, p_uncond=0.1,
    kontrol=[500, 1000, 2000, 5000, 10000],
    tohum_model=0, tohum_veri=0,                             # model ilkleme ve eğitim akışı
    tohum_ornek=[0, 1, 2],                                   # örnekleme tohumları (x_T ve gürültü)
    N_FID=10000, N_TARAMA=5000, B_ORNEK=2000, B_DDPM=2000,
    S_LISTE=[10, 20, 50, 100], W_LISTE=[0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0],
)
T = YAPI["T"]


def baslik(s):
    print("\n" + "=" * 70 + f"\n{s}\n" + "=" * 70, flush=True)


def tohum_sabitle(s):
    """Aşama 3, Ders 0030: bütün rastgelelik kaynakları."""
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def sonuc_oku():
    return json.loads(SONUC.read_text(encoding="utf-8")) if SONUC.exists() else {}


def sonuc_yaz(s):
    SONUC.write_text(json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8")


def cihaz_kur():
    cihaz = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    print(f"torch {torch.__version__}, cihaz {cihaz}, {torch.cuda.get_device_name(0) if cihaz == 'cuda' else ''}")
    return cihaz


def takvim_listeleri():
    beta, alfa, abar = d9.takvim(T, YAPI["beta_1"], YAPI["beta_T"])      # float64, indis 0 <-> t = 1
    return beta, alfa, abar


# ================================================================ 1. elle örnekler (CPU, float64)
def elle():
    baslik("1. Elle örnekler (CPU, float64)")
    beta, alfa, abar = takvim_listeleri()
    ab = abar.tolist()
    # --- DDIM adımı: abar_t = 0,5, abar_(t-1) = 0,8, x_t = 1, eps = 0,4 (Ders 0012'nin ikilisi)
    at, ap, xt, e, z = 0.5, 0.8, 1.0, 0.4, 0.5
    x0 = (xt - math.sqrt(1 - at) * e) / math.sqrt(at)
    print(f"DDIM adımı: abar_t = {at}, abar_(t-1) = {ap}, x_t = {xt}, eps = {e}, z = {z}")
    print(f"x0 kestirimi = (x_t - sqrt(1 - abar_t) eps) / sqrt(abar_t) = {x0:.6f}")
    for eta in (0.0, 0.5, 1.0):
        sig = eta * math.sqrt((1 - ap) / (1 - at)) * math.sqrt(1 - at / ap)
        yon = math.sqrt(1 - ap - sig ** 2)
        xs = math.sqrt(ap) * x0 + yon * e + sig * z
        print(f"eta = {eta}: sigma = {sig:.6f}, sigma^2 = {sig ** 2:.6f}, sqrt(1 - abar_(t-1) - sigma^2) = {yon:.6f}; "
              f"terimler: {math.sqrt(ap) * x0:.6f} + {yon * e:.6f} + {sig * z:.6f} = x_(t-1) = {xs:.6f}")
    # --- eta = 1 -> DDPM sonsalı (DDPM (6)-(7)); bütün t için katsayı denetimi
    fark = 0.0
    for t in range(2, T + 1):
        a_t, a_p, b = ab[t - 1], ab[t - 2], beta[t - 1].item()
        al = 1 - b
        sig2 = (1 - a_p) / (1 - a_t) * b                      # eta = 1: sigma^2 = beta~_t  ((16) ve (7))
        c_x0 = math.sqrt(a_p) - math.sqrt(1 - a_p - sig2) * math.sqrt(a_t) / math.sqrt(1 - a_t)   # DDIM (12), x0 payı
        c_xt = math.sqrt(1 - a_p - sig2) / math.sqrt(1 - a_t)                                      # DDIM (12), x_t payı
        d_x0 = math.sqrt(a_p) * b / (1 - a_t)                 # DDPM (6)
        d_xt = math.sqrt(al) * (1 - a_p) / (1 - a_t)
        fark = max(fark, abs(c_x0 - d_x0), abs(c_xt - d_xt))
    print(f"eta = 1: DDIM (12) ortalama katsayıları = DDPM sonsalı (6); t = 2..{T} için en büyük |fark| = {fark:.2e}")
    b = beta[T // 2 - 1].item()
    print(f"t = {T // 2}: beta_t = {b:.6f}; DDPM Alg. 2 gürültü std sqrt(beta_t) = {math.sqrt(b):.6f}; "
          f"sonsal std sqrt(beta~_t) = {math.sqrt((1 - ab[T // 2 - 2]) / (1 - ab[T // 2 - 1]) * b):.6f}")
    # --- zaman alt dizisi
    for S in (10, 50):
        ts = list(range(T, 0, -T // S))
        print(f"S = {S}: adım boyu {T // S}, t dizisi {ts[:3]} ... {ts[-2:]}, uzunluk {len(ts)}, son adım t' = 0 (abar_0 = 1)")
    print(f"abar_1000 = {ab[999]:.4e}, abar_900 = {ab[899]:.4e}, abar_100 = {ab[99]:.6f}, abar_1 = {ab[0]:.6f}")
    # --- CFG birleşimi
    ec, eu, w = 0.25, 0.05, 3.0
    print(f"CFG: eps_c = {ec}, eps_u = {eu}, w = {w:g}: (1 + w) eps_c - w eps_u = {(1 + w) * ec - w * eu:.6f}; "
          f"eps_c + w (eps_c - eps_u) = {ec + w * (ec - eu):.6f}; Diffusers guidance_scale = {1 + w:g}")
    # --- NFE ve süre
    for ad, S, kat in (("DDIM S=10", 10, 1), ("DDIM S=50", 50, 1), ("DDIM S=50 + CFG", 50, 2), ("DDPM", 1000, 1)):
        print(f"NFE {ad:<18}: {S} adım x {kat} ağ çağrısı = {S * kat} çağrı/örnek; 10 000 örnek = {S * kat * 10000 / 1e6:.2f} M ağ çağrısı")
    # --- FID, tek boyutlu elle: N(0, 1) ve N(1, 4)
    fid1 = d9.fid_hesapla(np.array([0.0]), np.array([[1.0]]), np.array([1.0]), np.array([[4.0]]))
    print(f"FID (1 boyut) N(0, 1) ve N(1, 4): |mu1 - mu2|^2 = 1, Tr(S1 + S2 - 2 (S1 S2)^(1/2)) = 1 + 4 - 2 sqrt(4) = 1; FID = {fid1:.6f}")
    # --- üç tohum ortalaması ve standart sapması
    f3 = np.array([3.0, 3.4, 3.2])
    print(f"üç tohum FID {f3.tolist()}: ortalama {f3.mean():.6f}, std (ddof = 1) {f3.std(ddof=1):.6f}, std (ddof = 0) {f3.std():.6f}")
    # --- en yakın komşu (ezberleme denetimi)
    tr = np.array([[0.0, 0.0], [3.0, 4.0], [6.0, 0.0]])
    g = np.array([2.0, 3.0])
    d = np.sqrt(((tr - g) ** 2).sum(1))
    print(f"en yakın komşu: örnek {g.tolist()}, eğitim noktaları {tr.tolist()}: uzaklıklar {np.round(d, 6).tolist()}, "
          f"en yakın indis {int(d.argmin())}, uzaklık {d.min():.6f}")
    # --- adım başına süre ve toplam süre
    print(f"süre modeli: örnek başına süre = adım sayısı x NFE x t_NFE; t_NFE = 62 mikrosaniye ise S=50, w=0: "
          f"{50 * 62e-3:.2f} ms, DDPM 1000: {1000 * 62e-3:.1f} ms")
    # --- alıştırma ve sınav sayıları
    def ddim_adim(at, ap, xt, e, eta, z):
        x0h = (xt - math.sqrt(1 - at) * e) / math.sqrt(at)
        sg = eta * math.sqrt((1 - ap) / (1 - at)) * math.sqrt(1 - at / ap)
        yn = math.sqrt(max(1 - ap - sg ** 2, 0.0))
        return x0h, sg, yn, math.sqrt(ap) * x0h + yn * e + sg * z
    for eta in (0.0, 1.0):
        x0h, sg, yn, xs = ddim_adim(0.36, 0.64, 0.5, -0.2, eta, -1.0)
        print(f"alıştırma 1: abar_t = 0,36, abar_(t-1) = 0,64, x_t = 0,5, eps = -0,2, z = -1, eta = {eta:g}: x0 kestirimi {x0h:.6f}, "
              f"sigma {sg:.6f}, sigma^2 {sg ** 2:.6f}, yön katsayısı {yn:.6f}, x_(t-1) = {xs:.6f}")
    print(f"alıştırma 2: t_NFE = 62 us, 10000 örnek: DDIM S=20 w=3 -> {20 * 2 * 10000} çağrı, {20 * 2 * 10000 * 62e-6:.2f} s; "
          f"DDPM 1000 w=0 -> {1000 * 10000} çağrı, {1000 * 10000 * 62e-6:.1f} s; oran {1000 * 10000 / (20 * 2 * 10000):.1f}")
    f2 = d9.fid_hesapla(np.array([1.0]), np.array([[1.0]]), np.array([3.0]), np.array([[9.0]]))
    print(f"alıştırma 3: FID (1 boyut) N(1, 1) ve N(3, 9): |mu1 - mu2|^2 = 4, 1 + 9 - 2 sqrt(9) = 4; FID = {f2:.6f}")
    print(f"sınav 1: abar_t = 0,36, abar_(t-1) = 0,64, eta = 1: ilk çarpan (1 - abar_(t-1))/(1 - abar_t) = {0.36 / 0.64:.6f}, "
          f"ikinci çarpan 1 - abar_t/abar_(t-1) = {1 - 0.36 / 0.64:.6f}, sigma^2 = {0.36 / 0.64 * (1 - 0.36 / 0.64):.6f}, "
          f"sigma = {math.sqrt(0.36 / 0.64 * (1 - 0.36 / 0.64)):.6f}")
    print(f"sınav 2: S = 20, w = 2, 10000 örnek: {20 * 2 * 10000} ağ çağrısı (CFG'siz {20 * 10000})")
    print(f"sınav 3: eps_c = 0,6, eps_u = 0,2, w = 1,5: (1 + w) eps_c - w eps_u = {2.5 * 0.6 - 1.5 * 0.2:.6f}; "
          f"yanlışlar: {2.5 * 0.6:.6f} (eps_u terimi yok), {1.5 * 0.6:.6f}, {2.5 * 0.6 + 1.5 * 0.2:.6f} (işaret hatası)")
    f5 = np.array([5.0, 5.4, 5.8])
    print(f"sınav 4: FID {f5.tolist()}: ortalama {f5.mean():.6f}, std (ddof = 1) {f5.std(ddof=1):.6f}, std (ddof = 0) {f5.std():.6f}, "
          f"varyans {f5.var(ddof=1):.6f}, standart hata {f5.std(ddof=1) / math.sqrt(3):.6f}")
    print(f"sınav 5: DDPM sigma_t (t = 500) = {math.sqrt(beta[499].item()):.6f}; DDIM eta = 1 sigma = "
          f"{math.sqrt((1 - ab[498]) / (1 - ab[499]) * beta[499].item()):.6f}; oran {math.sqrt(beta[499].item()) / math.sqrt((1 - ab[498]) / (1 - ab[499]) * beta[499].item()):.6f}; "
          f"t = 2: {math.sqrt(beta[1].item()):.6f} ve {math.sqrt((1 - ab[0]) / (1 - ab[1]) * beta[1].item()):.6f}")


# ================================================================ ortak: veri, ölçü, örnekleyici
def veri_yukle(cihaz):
    import torchvision
    tv = torchvision.datasets.MNIST(root=str(VERI), train=True, download=True)
    tt = torchvision.datasets.MNIST(root=str(VERI), train=False, download=True)
    X = (tv.data.float() / 255 * 2 - 1).unsqueeze(1).to(cihaz)
    Y = tv.targets.to(cihaz)
    Xte = (tt.data.float() / 255 * 2 - 1).unsqueeze(1).to(cihaz)
    Yte = tt.targets.to(cihaz)
    return X, Y, Xte, Yte


def siniflandirici_yukle(cihaz):
    sk = torch.load(d9.SINIFLANDIRICI, map_location=cihaz, weights_only=False)
    sinif = d9.Siniflandirici().to(cihaz)
    sinif.load_state_dict(sk["durum"])
    sinif.eval()
    return sinif, sk["mu_egitim"], sk["sigma_egitim"]


@torch.no_grad()
def olc(x, y, sinif, mu_ref, S_ref):
    """FID (Ders 0001 öznitelikleri, eğitim kümesi referansı), sınıf doğruluğu, ortalama güven."""
    x01 = ((x.clamp(-1, 1) + 1) / 2).float()
    oz, lg = [], []
    for i in range(0, len(x01), 2000):
        p = x01[i:i + 2000]
        oz.append(sinif.oznitelik(p).double().cpu())
        lg.append(sinif(p).double().cpu())
    oz = torch.cat(oz).numpy()
    lg = torch.cat(lg)
    fid = d9.fid_hesapla(oz.mean(0), np.cov(oz, rowvar=False), mu_ref, S_ref)
    pr = F.softmax(lg, 1)
    return dict(fid=fid, dogru=(pr.argmax(1) == y.cpu()).double().mean().item(), guven=pr.max(1).values.mean().item())


@torch.no_grad()
def eps_ag(model, x, t, y, cihaz):
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(cihaz == "cuda")):
        return model(x, t, y).float()


@torch.no_grad()
def eps_yonlendirilmis(model, x, tt, y, w, cihaz):
    """CFG (2207.12598 (6)): (1 + w) eps_c - w eps_u; iki çağrı tek birleşik geçişte. w = 0: yalnız koşullu."""
    if w == 0:
        return eps_ag(model, x, tt, y, cihaz)
    yn = torch.full_like(y, NULL)
    ec, eu = eps_ag(model, torch.cat([x, x]), torch.cat([tt, tt]), torch.cat([y, yn]), cihaz).chunk(2)
    return ec + w * (ec - eu)


@torch.no_grad()
def ddim_ornekle(model, y, xT, S, eta, w, gen, cihaz, ab):
    """DDIM (2010.02502 (12), (16)). t = T, T - T/S, ..., T/S; son adımda t' = 0 (abar_0 = 1)."""
    x = xT.clone()
    n = len(y)
    ts = list(range(T, 0, -T // S))
    for i, t in enumerate(ts):
        tp = ts[i + 1] if i + 1 < len(ts) else 0
        at, ap = ab[t - 1], (ab[tp - 1] if tp > 0 else 1.0)
        tt = torch.full((n,), t, device=cihaz)
        e = eps_yonlendirilmis(model, x, tt, y, w, cihaz)
        x0 = (x - math.sqrt(1 - at) * e) / math.sqrt(at)
        sig = eta * math.sqrt((1 - ap) / (1 - at)) * math.sqrt(1 - at / ap)
        x = math.sqrt(ap) * x0 + math.sqrt(max(1 - ap - sig ** 2, 0.0)) * e
        if sig > 0:
            x = x + sig * torch.randn(x.shape, device=cihaz, generator=gen)
    return x


@torch.no_grad()
def ddpm_ornekle(model, y, xT, w, gen, cihaz, beta, alfa, abar):
    """DDPM Algoritma 2 (2006.11239), sigma_t^2 = beta_t; etiket koşullu, istenirse CFG."""
    x = xT.clone()
    n = len(y)
    k1 = (beta / (1 - abar).sqrt()).tolist()
    k2 = (1 / alfa.sqrt()).tolist()
    sg = beta.sqrt().tolist()
    for t in range(T, 0, -1):
        tt = torch.full((n,), t, device=cihaz)
        e = eps_yonlendirilmis(model, x, tt, y, w, cihaz)
        x = k2[t - 1] * (x - k1[t - 1] * e)
        if t > 1:
            x = x + sg[t - 1] * torch.randn(x.shape, device=cihaz, generator=gen)
    return x


def xT_uret(n, tohum, cihaz):
    g = torch.Generator(device=cihaz).manual_seed(1000 + tohum)
    return torch.randn(n, 1, 28, 28, device=cihaz, generator=g)


def gurultu_ureteci(tohum, parca, cihaz):
    return torch.Generator(device=cihaz).manual_seed(500000 + 100 * tohum + parca)


def model_yukle(cihaz):
    kayit = torch.load(MODEL, map_location=cihaz, weights_only=False)
    m = d9.UNet(**kayit["ayar"]).to(cihaz)
    m.load_state_dict(kayit["durum"])
    m.eval()
    return m, kayit


# ================================================================ 2. eğitim
def egit():
    cihaz = cihaz_kur()
    elle()
    baslik("2. Etiket koşullu U-Net'i sıfırdan eğit (CFG Algoritma 1)")
    tohum_sabitle(YAPI["tohum_model"])
    X, Y, Xte, Yte = veri_yukle(cihaz)
    sinif, mu_ref, S_ref = siniflandirici_yukle(cihaz)
    beta, alfa, abar = takvim_listeleri()
    abar_f = abar.float().to(cihaz)
    ab = abar.tolist()
    ayar = YAPI["ayar"]
    model = d9.UNet(**ayar).to(cihaz)
    P = sum(p.numel() for p in model.parameters())
    ema = copy.deepcopy(model).requires_grad_(False)
    opt = torch.optim.Adam(model.parameters(), lr=YAPI["lr"], fused=(cihaz == "cuda"))
    print(f"eğitim {tuple(X.shape)}, aralık [{X.min().item():.1f}, {X.max().item():.1f}]; model {P:,} parametre "
          f"(Ders 0009 ağı 3,826,369 + etiket gömmesi 11 x 256 = {11 * 256})")
    print(f"ayar: adım {YAPI['adim']}, batch {YAPI['batch']}, lr {YAPI['lr']}, ısınma {YAPI['isinma']}, klip {YAPI['klip']}, "
          f"EMA {YAPI['ema']}, p_uncond {YAPI['p_uncond']}, tohum {YAPI['tohum_model']}")
    g = torch.Generator(device=cihaz).manual_seed(YAPI["tohum_veri"])
    B = YAPI["batch"]
    kayiplar, kontrol = [], []
    sonuc = sonuc_oku()
    egitim_s, kontrol_s = 0.0, 0.0
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    for adim in range(1, YAPI["adim"] + 1):
        model.train()
        j = torch.randint(0, len(X), (B,), device=cihaz, generator=g)
        x0, y = X[j], Y[j]
        dus = torch.rand(B, device=cihaz, generator=g) < YAPI["p_uncond"]          # CFG Alg. 1 satır 3
        y = torch.where(dus, torch.full_like(y, NULL), y)
        t = torch.randint(1, T + 1, (B,), device=cihaz, generator=g)
        eps = torch.randn(x0.shape, device=cihaz, generator=g)
        a = abar_f[t - 1][:, None, None, None]
        xt = a.sqrt() * x0 + (1 - a).sqrt() * eps
        for pg in opt.param_groups:
            pg["lr"] = YAPI["lr"] * min(1.0, adim / YAPI["isinma"])
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(cihaz == "cuda")):
            tah = model(xt, t, y)
        kayip = F.mse_loss(tah.float(), eps)
        opt.zero_grad(set_to_none=True)
        kayip.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), YAPI["klip"])
        opt.step()
        d9.ema_guncelle(ema, model, min(YAPI["ema"], (1 + adim) / (10 + adim)))
        kayiplar.append(kayip.detach())
        if adim in YAPI["kontrol"]:
            torch.cuda.synchronize()
            egitim_s += time.time() - t0
            t1 = time.time()
            ema.eval()
            n = 2000
            yk = torch.arange(n, device=cihaz) % 10
            xs = ddim_ornekle(ema, yk, xT_uret(n, 99, cihaz), 50, 0.0, 0.0, None, cihaz, ab)
            r = olc(xs, yk, sinif, mu_ref, S_ref)
            torch.cuda.synchronize()
            kontrol_s += time.time() - t1
            ort = torch.stack(kayiplar[-500:]).mean().item()
            kontrol.append(dict(adim=adim, kayip=ort, fid=r["fid"], dogru=r["dogru"]))
            print(f"adım {adim:5d}: son {min(500, adim)} adım kaybı {ort:.4f} | EMA, DDIM S=50, w=0, N=2000: FID {r['fid']:7.2f}, "
                  f"doğruluk {r['dogru']:.4f} | eğitim {egitim_s:.0f} s", flush=True)
            t0 = time.time()
    bellek = torch.cuda.max_memory_allocated() / 2 ** 30
    kay = torch.stack(kayiplar).cpu().numpy()
    print(f"eğitim süresi (kontrol hariç) {egitim_s:.1f} s = {egitim_s / 60:.2f} dk, adım başına {1000 * egitim_s / YAPI['adim']:.1f} ms; "
          f"kontrol noktaları toplamı {kontrol_s:.1f} s; tepe bellek {bellek:.2f} GB")
    print(f"kayıp: ilk 500 adım {kay[:500].mean():.4f}, 2001-2500 {kay[2000:2500].mean():.4f}, son 500 {kay[-500:].mean():.4f}")
    torch.save(dict(durum=ema.state_dict(), ayar=ayar, adim=YAPI["adim"], p_uncond=YAPI["p_uncond"]), MODEL)
    np.save(CIKTI / "0015_kayip.npy", kay)
    betik = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]
    yapi = dict(YAPI, surumler=dict(python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
                                    cihaz=torch.cuda.get_device_name(0)),
                betik_sha256_ilk16=betik, parametre=P, egitim_s=egitim_s, kontrol=kontrol)
    YAPI_DOSYA.write_text(json.dumps(yapi, ensure_ascii=False, indent=1), encoding="utf-8")
    sonuc["egitim"] = dict(egitim_s=egitim_s, kontrol_s=kontrol_s, bellek_gb=bellek, kontrol=kontrol, parametre=P,
                           kayip_ilk500=float(kay[:500].mean()), kayip_son500=float(kay[-500:].mean()))
    sonuc_yaz(sonuc)
    print(f"kayıt: {MODEL.name} ({MODEL.stat().st_size / 2 ** 20:.1f} MB), {YAPI_DOSYA.name} (tohumlar, ayar, sürümler, betik özeti {betik})")
    m2, _ = model_yukle(cihaz)
    with torch.no_grad():
        xd = torch.randn(8, 1, 28, 28, device=cihaz, generator=torch.Generator(device=cihaz).manual_seed(4))
        td = torch.tensor([1, 2, 10, 100, 300, 600, 900, 1000], device=cihaz)
        yd = torch.arange(8, device=cihaz)
        print(f"yeniden yükleme farkı {(m2(xd, td, yd) - ema.eval()(xd, td, yd)).abs().max().item():.2e}")
    print(f"[toplam {time.time() - T0:.1f} s]")


# ================================================================ 3. değerlendirme işleri
def is_listesi():
    isler = []
    N, NT = YAPI["N_FID"], YAPI["N_TARAMA"]
    for eta in (0.0, 1.0):
        for S in YAPI["S_LISTE"]:
            for ts in YAPI["tohum_ornek"]:
                isler.append(dict(tur="ddim", eta=eta, S=S, w=0.0, tohum=ts, N=N))
    for w in YAPI["W_LISTE"]:
        isler.append(dict(tur="ddim", eta=0.0, S=50, w=w, tohum=0, N=NT))
    for ts in YAPI["tohum_ornek"]:
        isler.append(dict(tur="ddpm", eta=1.0, S=T, w=0.0, tohum=ts, N=N))
    return isler


def anahtar(j):
    return f"{j['tur']}_e{j['eta']:g}_S{j['S']}_w{j['w']:g}_s{j['tohum']}_N{j['N']}"


def sakla_sayisi(j):
    """Şekil ve ezberleme denetimi için saklanan örnek sayısı."""
    if j["tur"] == "ddpm" or (j["eta"] == 0 and j["S"] == 50 and j["w"] == 0 and j["tohum"] == 0 and j["N"] == YAPI["N_FID"]):
        return 1000
    return 100


def ornek_sakla(ad, x, n):
    d = dict(np.load(ORNEK_NPZ)) if ORNEK_NPZ.exists() else {}
    d[ad] = x[:n].cpu().numpy().astype(np.float16)
    np.savez(ORNEK_NPZ, **d)


def is_calistir(j, model, cihaz, sinif, mu_ref, S_ref, beta, alfa, abar, ab, bitis):
    """Bir iş. DDPM işi parça parça sürer; bütçe (bitis) dolarsa (None, None) döner, kısmi sonuç diskte kalır."""
    N, ts = j["N"], j["tohum"]
    y_hepsi = torch.arange(N, device=cihaz) % 10
    xT_hepsi = xT_uret(N, ts, cihaz)
    B = YAPI["B_DDPM"] if j["tur"] == "ddpm" else YAPI["B_ORNEK"]
    sure = 0.0
    parcalar = []
    if j["tur"] == "ddpm" and DDPM_KISMI.exists():
        on = torch.from_numpy(np.load(DDPM_KISMI)).to(cihaz)
        parcalar.append(on)
        sure = json.loads(DDPM_SURE.read_text())["sure"]
        print(f"  DDPM işi kaldığı yerden: {len(on)} örnek hazır, şimdiye dek {sure:.1f} s", flush=True)
    basla = sum(len(p) for p in parcalar)
    for i in range(basla, N, B):
        yb, xb = y_hepsi[i:i + B], xT_hepsi[i:i + B]
        gen = gurultu_ureteci(ts, i // B, cihaz)
        torch.cuda.synchronize()
        t1 = time.time()
        if j["tur"] == "ddpm":
            x = ddpm_ornekle(model, yb, xb, j["w"], gen, cihaz, beta, alfa, abar)
        else:
            x = ddim_ornekle(model, yb, xb, j["S"], j["eta"], j["w"], gen, cihaz, ab)
        torch.cuda.synchronize()
        sure += time.time() - t1
        parcalar.append(x)
        if j["tur"] == "ddpm":
            np.save(DDPM_KISMI, torch.cat(parcalar).cpu().numpy())
            DDPM_SURE.write_text(json.dumps({"sure": sure}))
            print(f"  DDPM parça {i // B + 1}/{math.ceil(N / B)}: {time.time() - t1:.1f} s", flush=True)
            if time.time() > bitis and i + B < N:
                return None, None
    x = torch.cat(parcalar)
    r = olc(x, y_hepsi, sinif, mu_ref, S_ref)
    r.update(j, sure_ms=1000 * sure / N, sure_s=sure,
             tasma=(x.abs() > 1.1).float().mean().item(), min=x.min().item(), max=x.max().item())
    return r, x


def degerlendir(butce):
    cihaz = cihaz_kur()
    baslik(f"3. Değerlendirme işleri (bütçe {butce:.0f} s; biten iş atlanır)")
    model, kayit = model_yukle(cihaz)
    print(f"model: {MODEL.name}, adım {kayit['adim']}, p_uncond {kayit['p_uncond']}")
    X, Y, Xte, Yte = veri_yukle(cihaz)
    sinif, mu_ref, S_ref = siniflandirici_yukle(cihaz)
    beta, alfa, abar = takvim_listeleri()
    ab = abar.tolist()
    beta_c, alfa_c, abar_c = beta.float().to(cihaz), alfa.float().to(cihaz), abar.float().to(cihaz)
    sonuc = sonuc_oku()
    sonuc.setdefault("isler", {})
    if "taban" not in sonuc:
        yt = Yte
        tb = dict(tum10000=olc(Xte, yt, sinif, mu_ref, S_ref))
        for n in (5000,):
            tb[f"alt{n}"] = []
            for ts in range(3):
                sec = torch.randperm(len(Xte), generator=torch.Generator().manual_seed(ts))[:n].to(cihaz)
                tb[f"alt{n}"].append(olc(Xte[sec], yt[sec], sinif, mu_ref, S_ref))
        sonuc["taban"] = tb
        sonuc_yaz(sonuc)
    tb = sonuc["taban"]
    print(f"taban (gerçek test görüntüleri, referans: 60 bin eğitim): 10000 test FID {tb['tum10000']['fid']:.3f}, doğruluk {tb['tum10000']['dogru']:.4f}; "
          f"5000'lik 3 alt küme FID " + ", ".join(f"{r['fid']:.3f}" for r in tb["alt5000"]), flush=True)
    isler = is_listesi()
    bas = time.time()
    for j in isler:
        k = anahtar(j)
        if k in sonuc["isler"]:
            continue
        if time.time() - bas > butce:
            break
        r, x = is_calistir(j, model, cihaz, sinif, mu_ref, S_ref, beta_c, alfa_c, abar_c, ab, bas + butce)
        if r is None:
            print("  bütçe doldu; DDPM işi sonraki çalıştırmada sürer", flush=True)
            break
        sonuc["isler"][k] = r
        ornek_sakla(k, x, sakla_sayisi(j))
        if j["tur"] == "ddpm":
            DDPM_KISMI.unlink(missing_ok=True)
            DDPM_SURE.unlink(missing_ok=True)
        sonuc_yaz(sonuc)
        ms = f"{r['sure_ms']:.2f}"
        print(f"{j['tur']:<5} eta={j['eta']:g} S={j['S']:<4} w={j['w']:<4g} tohum={j['tohum']} N={j['N']:<6}: FID {r['fid']:8.3f}, "
              f"doğruluk {r['dogru']:.4f}, güven {r['guven']:.4f}, |x|>1,1 oranı {r['tasma']:.4f}, ms/örnek {ms} "
              f"[iş {time.time() - bas:.0f} s]", flush=True)
    kalan = sum(1 for j in isler if anahtar(j) not in sonuc["isler"])
    print(f"KALAN: {kalan}")
    print(f"[toplam {time.time() - T0:.1f} s]")


# ================================================================ 4. rapor
def ortstd(v):
    v = np.array(v, dtype=float)
    return v.mean(), (v.std(ddof=1) if len(v) > 1 else float("nan"))


def rapor():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cihaz = cihaz_kur()
    sonuc = sonuc_oku()
    R = sonuc["isler"]
    N = YAPI["N_FID"]
    tb = sonuc["taban"]
    yp = json.loads(YAPI_DOSYA.read_text(encoding="utf-8"))
    yp["betik_sha256_ilk16_degerlendirme"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]
    YAPI_DOSYA.write_text(json.dumps(yp, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"yapılandırma kaydı: eğitim betiği özeti {yp['betik_sha256_ilk16']}, değerlendirme betiği özeti {yp['betik_sha256_ilk16_degerlendirme']}")
    baslik("4. Adım sayısına göre FID tablosu (N = 10000, sınıf dengeli, 3 tohum; ortalama ± std, ddof = 1)")
    print(f"gerçek test görüntüleri (10000): FID {tb['tum10000']['fid']:.3f}; 10000'lik alt küme yok: test kümesi tam 10000 görüntüdür")
    print(f"{'yöntem':<22}{'S':>6}{'NFE':>6}{'FID ort':>10}{'std':>8}{'doğruluk':>10}{'ms/örnek (ortanca)':>20}")
    tablo = {}
    for eta in (0.0, 1.0):
        for S in YAPI["S_LISTE"]:
            rs = [R[anahtar(dict(tur="ddim", eta=eta, S=S, w=0.0, tohum=ts, N=N))] for ts in YAPI["tohum_ornek"]]
            f_o, f_s = ortstd([r["fid"] for r in rs])
            d_o, _ = ortstd([r["dogru"] for r in rs])
            ms_o = float(np.median([r["sure_ms"] for r in rs]))
            tablo[f"{eta:g}_{S}"] = dict(fid=f_o, std=f_s, dogru=d_o, ms=ms_o, fidler=[r["fid"] for r in rs])
            print(f"{'DDIM eta = ' + format(eta, 'g'):<22}{S:>6}{S:>6}{f_o:>10.3f}{f_s:>8.3f}{d_o:>10.4f}{ms_o:>20.2f}")
    rds = [R[anahtar(dict(tur="ddpm", eta=1.0, S=T, w=0.0, tohum=ts, N=N))] for ts in YAPI["tohum_ornek"]]
    df_o, df_s = ortstd([r["fid"] for r in rds])
    dd_o, _ = ortstd([r["dogru"] for r in rds])
    dms = float(np.median([r["sure_ms"] for r in rds]))
    rd = dict(fid=df_o, std=df_s, dogru=dd_o, sure_ms=dms, fidler=[r["fid"] for r in rds])
    print(f"{'DDPM (sigma^2 = beta)':<22}{T:>6}{T:>6}{df_o:>10.3f}{df_s:>8.3f}{dd_o:>10.4f}"
          f"{dms:>20.2f}  [parça sürelerinin toplamı; FID'ler {', '.join(f'{f:.3f}' for f in rd['fidler'])}]")
    sonuc["tablo"] = tablo
    sonuc["ddpm"] = dict(fid=rd["fid"], std=rd["std"], dogru=rd["dogru"], fidler=rd["fidler"])
    print("\nSüre/kalite: en az adımla DDPM-1000'in FID'ini (3 tohum ortalaması) ya da 'kabul edilebilir' bir bantı yakalayan ilk S:")
    for eta in (0.0, 1.0):
        for S in YAPI["S_LISTE"]:
            t = tablo[f"{eta:g}_{S}"]
            print(f"  eta = {eta:g}, S = {S:>3}: FID {t['fid']:.3f} (DDPM-1000'e oran {t['fid'] / rd['fid']:.2f}); hız kazancı 1000/S = {1000 // S}x; "
                  f"ölçülen ms oranı DDPM/S: {rd['sure_ms'] / t['ms']:.1f}x")

    baslik("5. Sınıflandırıcısız yönlendirme ölçeği taraması (DDIM, eta = 0, S = 50, N = 5000, tohum 0)")
    print("CFG makalesinin w'si: eps~ = (1 + w) eps_c - w eps_u; Diffusers guidance_scale = 1 + w")
    print(f"gerçek test 5000'lik 3 alt küme FID: " + ", ".join(f"{r['fid']:.3f}" for r in tb["alt5000"]))
    print(f"{'w':>5}{'guidance_scale':>16}{'FID':>9}{'doğruluk':>10}{'güven':>8}{'|x|>1,1':>9}{'ms/örnek':>10}")
    wt = []
    for w in YAPI["W_LISTE"]:
        r = R[anahtar(dict(tur="ddim", eta=0.0, S=50, w=w, tohum=0, N=YAPI["N_TARAMA"]))]
        wt.append(r)
        print(f"{w:>5g}{1 + w:>16g}{r['fid']:>9.3f}{r['dogru']:>10.4f}{r['guven']:>8.4f}{r['tasma']:>9.4f}{r['sure_ms']:>10.2f}")
    sonuc["w_tablo"] = [dict(w=r["w"], fid=r["fid"], dogru=r["dogru"], guven=r["guven"], tasma=r["tasma"], ms=r["sure_ms"]) for r in wt]
    en_iyi = min(wt, key=lambda r: r["fid"])
    print(f"en düşük FID: w = {en_iyi['w']:g} (FID {en_iyi['fid']:.3f}); N = 5000'de taban {np.mean([r['fid'] for r in tb['alt5000']]):.3f}")

    baslik("6. Ezberleme denetimi: en yakın eğitim örneği (piksel L2, [-1, 1] ölçeği)")
    X, Y, Xte, Yte = veri_yukle(cihaz)
    ornek = np.load(ORNEK_NPZ)
    Xf = X.flatten(1)
    nn_sonuc = {}
    def en_yakin(a):
        d = torch.cdist(a, Xf)
        m, i = d.min(1)
        return m.cpu().numpy(), i.cpu().numpy()
    kontrol_test, _ = en_yakin(Xte[:1000].flatten(1))
    g_ = torch.Generator(device=cihaz).manual_seed(5)
    kopya = Xf[:1000] + 0.05 * torch.randn(Xf[:1000].shape, device=cihaz, generator=g_)
    kontrol_kopya, _ = en_yakin(kopya)
    p5 = np.percentile(kontrol_test, 5)
    print(f"gerçek test (1000) -> eğitim: ortalama {kontrol_test.mean():.3f}, ortanca {np.median(kontrol_test):.3f}, "
          f"en küçük {kontrol_test.min():.3f}, %5 yüzdeliği {p5:.3f}")
    print(f"kopya kontrolü (1000 eğitim görüntüsü + N(0, 0,05^2) gürültü) -> eğitim: ortalama {kontrol_kopya.mean():.3f}, en büyük {kontrol_kopya.max():.3f} "
          f"(0,05 x sqrt(784) = {0.05 * math.sqrt(784):.3f})")
    ad_ddpm = anahtar(dict(tur="ddpm", eta=1.0, S=T, w=0.0, tohum=0, N=N))
    ad_ddim = anahtar(dict(tur="ddim", eta=0.0, S=50, w=0.0, tohum=0, N=N))
    pares = {}
    for ad, k in (("DDPM-1000", ad_ddpm), ("DDIM S=50", ad_ddim)):
        gx = torch.from_numpy(ornek[k][:1000].astype(np.float32)).to(cihaz).clamp(-1, 1)
        m, ind = en_yakin(gx.flatten(1))
        y_gen = torch.arange(1000, device=cihaz) % 10
        ayni = (Y[torch.from_numpy(ind).to(cihaz)] == y_gen).float().mean().item()
        kopya_say = int((m < kontrol_test.min()).sum())
        nn_sonuc[ad] = dict(ort=float(m.mean()), ortanca=float(np.median(m)), en_kucuk=float(m.min()), p5_alti=int((m < p5).sum()),
                            test_min_alti=kopya_say, sinif_ayni=ayni)
        pares[ad] = (gx.cpu().numpy(), ind, m)
        print(f"{ad:<10} (1000 örnek): ortalama {m.mean():.3f}, ortanca {np.median(m):.3f}, en küçük {m.min():.3f}; "
              f"test->eğitim %5 eşiğinin altında {int((m < p5).sum())}; gerçek testin en küçüğünün ({kontrol_test.min():.3f}) altında {kopya_say}; "
              f"en yakın komşunun sınıfı örnekle aynı: {ayni:.3f}")
    sonuc["ezber"] = dict(test_ort=float(kontrol_test.mean()), test_ortanca=float(np.median(kontrol_test)), test_min=float(kontrol_test.min()),
                          test_p5=float(p5), kopya_ort=float(kontrol_kopya.mean()), kopya_max=float(kontrol_kopya.max()), **{k: v for k, v in nn_sonuc.items()})
    sonuc_yaz(sonuc)

    baslik("7. Şekiller")
    def izg(a, satir, sut):
        a = (np.clip(a, -1, 1) + 1) / 2
        return a.reshape(satir, sut, 28, 28).transpose(0, 2, 1, 3).reshape(satir * 28, sut * 28)
    sec = [("DDPM, 1000 adım", ad_ddpm), ("DDIM eta=0, S=50", ad_ddim),
           ("DDIM eta=0, S=10", anahtar(dict(tur="ddim", eta=0.0, S=10, w=0.0, tohum=0, N=N))),
           ("DDIM eta=1, S=10", anahtar(dict(tur="ddim", eta=1.0, S=10, w=0.0, tohum=0, N=N))),
           ("DDIM S=50, w=3", anahtar(dict(tur="ddim", eta=0.0, S=50, w=3.0, tohum=0, N=YAPI["N_TARAMA"]))),
           ("DDIM S=50, w=7", anahtar(dict(tur="ddim", eta=0.0, S=50, w=7.0, tohum=0, N=YAPI["N_TARAMA"])))]
    fig, ax = plt.subplots(2, 3, figsize=(12, 8.3))
    for a_, (ad, k) in zip(ax.flat, sec):
        a_.imshow(izg(ornek[k][:100].astype(np.float32), 10, 10), cmap="gray", vmin=0, vmax=1)
        a_.set_title(ad.replace(".", ","), fontsize=10)
        a_.axis("off")
    fig.suptitle("Her sütun bir rakam (0-9); aynı x_T (tohum 0)", fontsize=10)
    fig.tight_layout()
    fig.savefig(CIKTI / "0015_ornek_izgarasi.png", dpi=110)
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.2))
    for eta, renk, ad in ((0.0, "C0", "DDIM eta = 0"), (1.0, "C3", "DDIM eta = 1")):
        ss = YAPI["S_LISTE"]
        m_ = [tablo[f"{eta:g}_{S}"]["fid"] for S in ss]
        s_ = [tablo[f"{eta:g}_{S}"]["std"] for S in ss]
        ax[0].errorbar(ss, m_, yerr=s_, fmt="o-", color=renk, capsize=3, label=ad)
    ax[0].errorbar([T], [rd["fid"]], yerr=[rd["std"]], fmt="s", color="k", capsize=3, label="DDPM (1000 adım, 3 tohum)")
    ax[0].axhline(tb["tum10000"]["fid"], color="0.5", ls="--", lw=1, label="gerçek test (10000)")
    ax[0].set_xscale("log")
    ax[0].set_yscale("log")
    ax[0].set_xlabel("örnekleme adımı S")
    ax[0].set_ylabel("FID (Ders 0001 öznitelikleri, log)")
    ax[0].set_title("Adım sayısına göre FID (3 tohum, ±1 std)")
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=0.3)
    ws = [r["w"] for r in wt]
    ax[1].plot(ws, [r["fid"] for r in wt], "o-", color="C0")
    ax[1].set_xlabel("w  (guidance_scale = 1 + w)")
    ax[1].set_ylabel("FID (N = 5000)", color="C0")
    a2 = ax[1].twinx()
    a2.plot(ws, [r["dogru"] for r in wt], "s--", color="C2")
    a2.set_ylabel("sınıf doğruluğu", color="C2")
    ax[1].set_title("w'ye göre FID ve doğruluk (DDIM S = 50)")
    ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(CIKTI / "0015_fid_adim_w.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(4, 10, figsize=(12, 5.4))
    for sat, ad in enumerate(("DDPM-1000", "DDIM S=50")):
        gx, ind, m = pares[ad]
        for c in range(10):
            ax[2 * sat, c].imshow((np.clip(gx[c], -1, 1)[0] + 1) / 2, cmap="gray", vmin=0, vmax=1)
            ax[2 * sat + 1, c].imshow((X[int(ind[c])].cpu().numpy()[0] + 1) / 2, cmap="gray", vmin=0, vmax=1)
            ax[2 * sat, c].set_title(f"d = {m[c]:.1f}".replace(".", ","), fontsize=7)
        ax[2 * sat, 0].set_ylabel(f"{ad}\nüretilen", fontsize=7)
        ax[2 * sat + 1, 0].set_ylabel("en yakın\neğitim", fontsize=7)
    for a_ in ax.flat:
        a_.set_xticks([])
        a_.set_yticks([])
    fig.tight_layout()
    fig.savefig(CIKTI / "0015_ezber.png", dpi=110)
    plt.close(fig)

    kay = np.load(CIKTI / "0015_kayip.npy")
    kc = sonuc["egitim"]["kontrol"]
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    ax.plot(np.arange(1, len(kay) + 1), kay, color="0.8", lw=0.5)
    ax.plot(np.arange(200, len(kay) + 1), np.convolve(kay, np.ones(200) / 200, mode="valid"), color="C0", lw=1.5)
    ax.set_ylim(0, 0.12)
    ax.set_xlabel("adım")
    ax.set_ylabel("MSE kaybı", color="C0")
    a2 = ax.twinx()
    a2.plot([k["adim"] for k in kc], [k["fid"] for k in kc], "o-", color="C3")
    a2.set_yscale("log")
    a2.set_ylabel("FID (N = 2000, log)", color="C3")
    fig.tight_layout()
    fig.savefig(CIKTI / "0015_egitim.png", dpi=120)
    plt.close(fig)
    print("şekiller: 0015_ornek_izgarasi.png, 0015_fid_adim_w.png, 0015_ezber.png, 0015_egitim.png")
    print(f"[toplam {time.time() - T0:.1f} s]")


def main():
    asama = sys.argv[1] if len(sys.argv) > 1 else "yok"
    if asama == "egit":
        egit()
    elif asama == "degerlendir":
        degerlendir(float(sys.argv[2]) if len(sys.argv) > 2 else 420.0)
    elif asama == "rapor":
        rapor()
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
