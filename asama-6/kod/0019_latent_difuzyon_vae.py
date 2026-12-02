"""Ders 0019 - Latent difüzyon ve otokodlayıcı sıkıştırması (Stable Diffusion bileşenleri, Diffusers).

Bölümler:
  1. Elle örnekler (CPU, float64): boyut ve maliyet, gizil ölçek, SNR kayması, DDIM adımı, CFG, çapraz dikkat.
  2. Otokodlayıcı: sd-vae-ft-mse ve SD 1.5 VAE'si ile kodla-çöz PSNR (12 doğal görüntü, 512 x 512),
     çift kübik küçültme tabanı, KL terimi, gizil standart sapması ve ölçek çarpanı.
  3. Gizilde U-Net: parametre sayıları ve gizil boyutuna göre ileri geçiş süresi.
  4. Elle yazılmış örnekleme döngüsü (pipeline çağırmadan) ve StableDiffusionPipeline ile karşılaştırma.
  5. Çapraz dikkat: ilk çapraz dikkat katmanında anahtar-değer metinden, sorgu görüntüden; dikkat kütlesi.
  6. Şekiller.
Ders 0012'deki DDIM güncellemesi ve Ders 0014'teki CFG birleşimi (MNIST modeli için yazılmıştı) burada SD takvimiyle
yeniden kurulur; ikisi de diffusers'ın zamanlayıcısına karşı doğrulanır.

Çalıştırma (GPU kuralı, asama-6/kaynaklar/ortak.md):
  python araclar/gpu_calistir.py asama-5/.venv-gpu/Scripts/python.exe -X utf8 asama-6/kod/0019_latent_difuzyon_vae.py > asama-6/kod/cikti/0019_cikti.txt
"""
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from huggingface_hub import snapshot_download

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

KOK = Path(__file__).resolve().parent
CIKTI = KOK / "cikti"
CIKTI.mkdir(exist_ok=True)
SITE = KOK.parent.parent / "asama-5" / ".venv-gpu" / "Lib" / "site-packages"
sys.stdout.reconfigure(encoding="utf-8")
T0 = time.time()
CIHAZ = "cuda"
TOHUM = 19
OLCEK = 0.18215          # vae.config.scaling_factor (SD 1.5 ve sd-vae-ft-mse)
ISTEM = "a photograph of an astronaut riding a horse on mars"


def baslik(s):
    print("\n" + "=" * 70 + f"\n{s}\n" + "=" * 70, flush=True)


# ------------------------------------------------------------------ bileşenleri yükle
def yerel(depo, desen):
    return Path(snapshot_download(depo, allow_patterns=desen, local_files_only=True))


SD = "stable-diffusion-v1-5/stable-diffusion-v1-5"
YOL_SD = yerel(SD, ["model_index.json", "scheduler/*", "tokenizer/*", "text_encoder/config.json",
                    "text_encoder/model.fp16.safetensors", "unet/config.json", "unet/diffusion_pytorch_model.fp16.safetensors",
                    "vae/config.json", "vae/diffusion_pytorch_model.fp16.safetensors"])
YOL_FT = yerel("stabilityai/sd-vae-ft-mse", ["config.json", "diffusion_pytorch_model.safetensors"])


def goruntu_yukle(yol, boy=512):
    """Merkezden kare kırp, boy x boy'a LANCZOS ile küçült/büyüt; uint8 (boy, boy, 3)."""
    im = Image.open(yol).convert("RGB")
    w, h = im.size
    k = min(w, h)
    im = im.crop(((w - k) // 2, (h - k) // 2, (w - k) // 2 + k, (h - k) // 2 + k)).resize((boy, boy), Image.LANCZOS)
    return np.asarray(im)


V4 = KOK.parent.parent / "asama-4" / "veri" / "opencv"
SK = SITE / "skimage" / "data"
SKL = SITE / "sklearn" / "datasets" / "images"
GORUNTULER = [("baboon", V4 / "baboon.jpg"), ("lena", V4 / "lena.jpg"), ("fruits", V4 / "fruits.jpg"),
              ("building", V4 / "building.jpg"), ("astronaut", SK / "astronaut.png"), ("chelsea", SK / "chelsea.png"),
              ("coffee", SK / "coffee.png"), ("rocket", SK / "rocket.jpg"), ("china", SKL / "china.jpg"),
              ("flower", SKL / "flower.jpg"), ("motorcycle", SK / "motorcycle_left.png"),
              ("hubble", SK / "hubble_deep_field.jpg")]


def psnr_u8(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return 10 * math.log10(255.0 ** 2 / mse)


# ================================================================ 1. elle örnekler
def elle(abar_sd):
    baslik("1. Elle örnekler (CPU, float64)")
    # (a) boyut ve maliyet
    px, lat = 512 * 512 * 3, 64 * 64 * 4
    print(f"piksel sayısı 512x512x3 = {px}; gizil 64x64x4 = {lat}; oran = {px / lat:.1f}")
    kon_p, kon_l = 512 * 512, 64 * 64
    print(f"uzamsal konum: piksel {kon_p}, gizil {kon_l}; evrişim maliyeti oranı (aynı kanal) = {kon_p / kon_l:.0f}")
    print(f"öz-dikkat matrisi N^2: gizil N={kon_l} -> {kon_l ** 2:,}; piksel N={kon_p} -> {kon_p ** 2:,}; oran = {(kon_p ** 2) / (kon_l ** 2):.0f}")
    print(f"öz-dikkat matrisi bir kafa, fp16 (2 bayt): gizil {kon_l ** 2 * 2 / 2 ** 20:.1f} MiB; piksel {kon_p ** 2 * 2 / 2 ** 30:.1f} GiB")
    for f, c in [(2, 3), (4, 3), (8, 4), (16, 8), (32, 16)]:
        print(f"  f={f:>2}, c={c:>2}: gizil sayı = {(512 // f) ** 2 * c:>8}; sıkıştırma oranı = {px / ((512 // f) ** 2 * c):6.1f}")

    # (b) gizil ölçek
    z = np.array([4.2, -6.1, 5.3, 8.8, -2.2], dtype=np.float64)
    mu = z.mean()
    sap = (z - mu) ** 2
    var = sap.sum() / len(z)
    sd = math.sqrt(var)
    print(f"\nölçek örneği z = {z.tolist()}: ortalama = {mu:.4f}; sapma kareleri = {np.round(sap, 4).tolist()}; "
          f"toplam = {sap.sum():.4f}; varyans (1/N) = {var:.4f}; std = {sd:.4f}; c = 1/std = {1 / sd:.5f}")
    print(f"ölçeklenmiş z*c = {np.round(z / sd, 4).tolist()}; std = {(z / sd).std():.4f}; ortalama = {(z / sd).mean():.4f}")
    print(f"SD çarpanı 0,18215 -> 1/0,18215 = {1 / OLCEK:.4f} (gizil std'si bu mertebede olmalı)")

    # (c) SNR kayması: Var(z_t) = abar sigma^2 + (1 - abar); SNR = abar sigma^2 / (1 - abar)
    ab = abar_sd.double()
    for sg in (1.0, 1 / OLCEK):
        snr = ab * sg ** 2 / (1 - ab)
        t1 = int((snr > 1).sum().item())      # SNR > 1 olan indis sayısı (azalan abar)
        print(f"sigma = {sg:.4f}: SNR(t=0) = {snr[0].item():.1f}; SNR=1 geçişi t = {t1} (abar = {ab[t1].item():.5f}); "
              f"SNR(t=T-1) = {snr[-1].item():.4f}")
    print(f"abar(T-1) = {ab[-1].item():.5f}; SNR=1 için abar* = 1/(1+sigma^2): sigma=1 -> {0.5:.4f}; "
          f"sigma={1 / OLCEK:.4f} -> {1 / (1 + (1 / OLCEK) ** 2):.5f}")

    # (d) DDIM adımı (Ders 0012 (12), eta = 0), gerçek SD takvimiyle t = 481 -> 441
    t, tp = 481, 441
    a, ap = ab[t].item(), ab[tp].item()
    zt, e = 0.80, 0.50
    x0 = (zt - math.sqrt(1 - a) * e) / math.sqrt(a)
    zp = math.sqrt(ap) * x0 + math.sqrt(1 - ap) * e
    print(f"\nDDIM: abar_t = {a:.6f}, abar_prev = {ap:.6f}; sqrt(1-abar_t) = {math.sqrt(1 - a):.6f}; sqrt(abar_t) = {math.sqrt(a):.6f}")
    print(f"  z_t = {zt}, eps = {e}: x0_hat = {x0:.6f}; sqrt(abar_prev) = {math.sqrt(ap):.6f}; "
          f"sqrt(1-abar_prev) = {math.sqrt(1 - ap):.6f}; z_prev = {zp:.6f}")

    # (e) CFG
    eu, ec, w = 0.20, 0.50, 7.5
    print(f"\nCFG: eps_u = {eu}, eps_c = {ec}, w = {w}: eps = eps_u + w (eps_c - eps_u) = {eu + w * (ec - eu):.4f}")

    # (f) çapraz dikkat, d = 2, 3 metin tokenı
    q = np.array([1.0, 0.5])
    K = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    V = np.array([[1.0, 0.0], [0.0, 1.0], [2.0, 2.0]])
    s = K @ q / math.sqrt(2)
    ex = np.exp(s)
    p = ex / ex.sum()
    print(f"\nçapraz dikkat: skorlar q.k/sqrt(2) = {np.round(s, 5).tolist()}; exp = {np.round(ex, 4).tolist()}; "
          f"toplam = {ex.sum():.4f}; ağırlıklar = {np.round(p, 4).tolist()}; çıktı = {np.round(p @ V, 4).tolist()}")


# ================================================================ 2. otokodlayıcı
def vae_yukle(yol, tur=torch.float32):
    from diffusers import AutoencoderKL
    var = "fp16" if "stable-diffusion" in str(yol) else None
    return AutoencoderKL.from_pretrained(str(yol), torch_dtype=tur, variant=var).to(CIHAZ).eval()


def parametre(m):
    return sum(p.numel() for p in m.parameters())


@torch.no_grad()
def kodla_coz(vae, u8, gen):
    """u8 (H, W, 3) -> (z_ort, z_ornek, geri_kurulan u8, kl_eleman_ort)."""
    x = torch.from_numpy(u8).permute(2, 0, 1)[None].float().div(127.5).sub(1).to(CIHAZ)
    d = vae.encode(x).latent_dist
    z = d.sample(generator=gen)
    y = vae.decode(z).sample.clamp(-1, 1)
    r = ((y[0].permute(1, 2, 0).cpu().float() + 1) * 127.5).round().clamp(0, 255).byte().numpy()
    kl = (0.5 * (d.mean ** 2 + d.var - 1 - d.logvar)).mean().item()
    return d.mean.cpu(), z.cpu(), r, kl


def bikubik(u8, f):
    x = torch.from_numpy(u8).permute(2, 0, 1)[None].float()
    k = F.interpolate(x, scale_factor=1 / f, mode="bicubic", antialias=True, align_corners=False)
    y = F.interpolate(k, size=x.shape[-2:], mode="bicubic", align_corners=False)
    return y[0].permute(1, 2, 0).round().clamp(0, 255).byte().numpy()


def vae_olc(imgs):
    baslik("2. Otokodlayıcı: kodla-çöz PSNR, KL, gizil istatistikleri (12 görüntü, 512 x 512)")
    sonuc = {}
    for ad, yol in [("sd-vae-ft-mse", YOL_FT), ("SD 1.5 VAE (kl-f8)", YOL_SD / "vae")]:
        vae = vae_yukle(yol)
        print(f"\n{ad}: kodlayıcı {parametre(vae.encoder) + parametre(vae.quant_conv):,} parametre; "
              f"kod çözücü {parametre(vae.decoder) + parametre(vae.post_quant_conv):,}; toplam {parametre(vae):,}; "
              f"latent_channels = {vae.config.latent_channels}; scaling_factor = {vae.config.scaling_factor}; "
              f"blok kanalları = {list(vae.config.block_out_channels)}")
        f_ = 2 ** (len(vae.config.block_out_channels) - 1)
        print(f"  uzamsal küçültme f = 2^(blok sayısı - 1) = {f_}")
        gen = torch.Generator(device=CIHAZ).manual_seed(TOHUM)
        ps, kls, zs, zm, recs = [], [], [], [], []
        for ad_i, yol_i in GORUNTULER:
            u8 = goruntu_yukle(yol_i)
            m, z, r, kl = kodla_coz(vae, u8, gen)
            ps.append(psnr_u8(u8, r))
            kls.append(kl)
            zs.append(z)
            zm.append(m)
            recs.append(r)
            print(f"  {ad_i:<11} PSNR = {ps[-1]:6.2f} dB   KL/eleman = {kl:7.3f}")
        z_all = torch.cat(zs)
        m_all = torch.cat(zm)
        print(f"  ortalama PSNR = {np.mean(ps):.3f} dB (min {np.min(ps):.2f}, maks {np.max(ps):.2f}); "
              f"ortalama KL/eleman = {np.mean(kls):.3f} nat; görüntü başına KL = {np.mean(kls) * 4 * 64 * 64:,.0f} nat")
        print(f"  zirve GPU belleği = {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB")
        sg = z_all.std(unbiased=False).item()
        print(f"  gizil z (örnek): ortalama = {z_all.mean().item():.4f}; std (1/N) = {sg:.4f}; c = 1/std = {1 / sg:.5f}; "
              f"SD çarpanı = {OLCEK}")
        print(f"  gizil ortalama mu: std = {m_all.std(unbiased=False).item():.4f} (örneklenen z'den {sg:.4f})")
        print("  kanal std'leri (z):", [round(z_all[:, c].std(unbiased=False).item(), 4) for c in range(4)],
              " kanal ortalamaları:", [round(z_all[:, c].mean().item(), 4) for c in range(4)])
        sonuc[ad] = dict(psnr=ps, z=z_all, recs=recs, f=f_)
        del vae
        torch.cuda.empty_cache()
    # çift kübik taban
    print("\nçift kübik küçültme (antialias) ve büyütme; sayı oranı = f^2 (3 kanal korunur)")
    bik = {}
    for f in (2, 4, 8):
        ps = [psnr_u8(goruntu_yukle(y), bikubik(goruntu_yukle(y), f)) for _, y in GORUNTULER]
        bik[f] = ps
        print(f"  f={f}: sıkıştırma oranı = {f * f:>2}; ortalama PSNR = {np.mean(ps):.3f} dB")
    print(f"  VAE (f=8, 4 kanal): sıkıştırma oranı = 48; ortalama PSNR = {np.mean(sonuc['sd-vae-ft-mse']['psnr']):.3f} dB")
    return sonuc, bik


# ================================================================ 3. gizilde U-Net
def bilesenler():
    from diffusers import UNet2DConditionModel, DDIMScheduler
    from transformers import CLIPTextModel, CLIPTokenizer
    tok = CLIPTokenizer.from_pretrained(str(YOL_SD / "tokenizer"))
    te = CLIPTextModel.from_pretrained(str(YOL_SD / "text_encoder"), torch_dtype=torch.float16, variant="fp16").to(CIHAZ).eval()
    unet = UNet2DConditionModel.from_pretrained(str(YOL_SD / "unet"), torch_dtype=torch.float16, variant="fp16").to(CIHAZ).eval()
    vae = vae_yukle(YOL_SD / "vae", torch.float16)
    sch = DDIMScheduler.from_pretrained(str(YOL_SD / "scheduler"))
    return tok, te, unet, vae, sch


@torch.no_grad()
def metin_gom(tok, te, istem):
    ids = tok(istem, padding="max_length", max_length=tok.model_max_length, truncation=True, return_tensors="pt").input_ids
    return te(ids.to(CIHAZ))[0], ids


@torch.no_grad()
def unet_olc(tok, te, unet):
    baslik("3. Gizilde U-Net: parametreler ve ileri geçiş süresi (fp16, grup 2 = CFG için koşullu + koşulsuz)")
    print(f"U-Net: {parametre(unet):,} parametre; in_channels = {unet.config.in_channels}; cross_attention_dim = "
          f"{unet.config.cross_attention_dim}; blok kanalları = {list(unet.config.block_out_channels)}")
    print(f"metin kodlayıcı (CLIP ViT-L/14 metin kulesi): {parametre(te):,} parametre; hidden = {te.config.hidden_size}; "
          f"katman = {te.config.num_hidden_layers}; sözcük dağarcığı = {te.config.vocab_size}; bağlam uzunluğu = {tok.model_max_length}")
    cond, _ = metin_gom(tok, te, ISTEM)
    cond = cond.repeat(2, 1, 1)
    print(f"metin gömmesi şekli = {tuple(cond.shape[1:])} (M x d_tau)")
    zaman = {}
    for n in (32, 64, 96, 128):
        torch.cuda.reset_peak_memory_stats()
        z = torch.randn(2, 4, n, n, device=CIHAZ, dtype=torch.float16)
        t = torch.tensor([500, 500], device=CIHAZ)
        try:
            for _ in range(2):
                unet(z, t, encoder_hidden_states=cond)
            torch.cuda.synchronize()
            ts = []
            for _ in range(5):
                a = time.time()
                unet(z, t, encoder_hidden_states=cond)
                torch.cuda.synchronize()
                ts.append(time.time() - a)
            zaman[n] = float(np.median(ts))
            print(f"  gizil {n}x{n} (görüntü {8 * n}x{8 * n}): medyan {zaman[n] * 1000:7.1f} ms; zirve bellek {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB")
        except torch.cuda.OutOfMemoryError:
            print(f"  gizil {n}x{n}: bellek yetmedi")
            torch.cuda.empty_cache()
    if 32 in zaman and 128 in zaman:
        e = math.log(zaman[128] / zaman[32]) / math.log(16)
        print(f"  süre ~ (konum sayısı)^e: n=32 -> 128 (konum 16 kat), süre oranı = {zaman[128] / zaman[32]:.2f}; e = {e:.3f}")
    return zaman


# ================================================================ 4. elle örnekleme döngüsü
@torch.no_grad()
def dongu(tok, te, unet, vae, sch, lat0, adim=25, w=7.5, kanca=None):
    """pipeline çağırmadan: metin -> CFG'li U-Net -> DDIM (eta=0) -> /0,18215 -> kod çözücü."""
    cond, ids = metin_gom(tok, te, ISTEM)
    unc, _ = metin_gom(tok, te, "")
    gom = torch.cat([unc, cond])
    sch.set_timesteps(adim)
    abar = sch.alphas_cumprod
    z = lat0.clone()                                           # fp16, N(0, I) (DDIM'de init_noise_sigma = 1)
    adim_t = sch.config.num_train_timesteps // adim
    fark = []
    for t in sch.timesteps.tolist():
        e = unet(torch.cat([z, z]), torch.tensor([t, t], device=CIHAZ), encoder_hidden_states=gom).sample
        eu, ec = e.chunk(2)
        e = eu + w * (ec - eu)                                 # Ders 0014: CFG birleşimi
        a = float(abar[t])
        ap = float(abar[t - adim_t]) if t - adim_t >= 0 else float(abar[0])   # set_alpha_to_one = False
        x0 = (z - math.sqrt(1 - a) * e) / math.sqrt(a)         # Ders 0012 (9)
        z_yeni = math.sqrt(ap) * x0 + math.sqrt(1 - ap) * e    # Ders 0012 (12), eta = 0
        if kanca is not None:
            z_ref = sch.step(e, t, z).prev_sample
            fark.append((z_yeni - z_ref).abs().max().item())
        z = z_yeni
    img = vae.decode(z / OLCEK).sample
    return z, img, fark, ids


def to_u8(img):
    return ((img[0].permute(1, 2, 0).float().cpu().clamp(-1, 1) + 1) * 127.5).round().byte().numpy()


@torch.no_grad()
def dongu_olc(tok, te, unet, vae, sch):
    from diffusers import StableDiffusionPipeline
    baslik("4. Elle yazılmış örnekleme döngüsü ve pipeline karşılaştırması")
    print(f"metin: {ISTEM!r}; adım = 25; w = 7,5; tohum = {TOHUM}; zamanlayıcı = DDIM, eta = 0")
    ab_el = torch.cumprod(1 - torch.linspace(0.00085 ** 0.5, 0.012 ** 0.5, 1000, dtype=torch.float64) ** 2, 0)
    print(f"elle kurulan abar ile sch.alphas_cumprod farkı (maks mutlak) = {(ab_el.float() - sch.alphas_cumprod).abs().max().item():.2e}")
    gen = torch.Generator(device="cpu").manual_seed(TOHUM)
    lat = torch.randn(1, 4, 64, 64, generator=gen).to(CIHAZ).half()
    z, img, fark, ids = dongu(tok, te, unet, vae, sch, lat, kanca=True)
    L = int((ids[0] != tok.pad_token_id).sum().item()) if tok.pad_token_id != tok.eos_token_id else int((ids[0] == tok.eos_token_id).nonzero()[0].item() + 1)
    print(f"belirteç sayısı (BOS ve EOS dahil) = {L}; ilk 8 kimlik = {ids[0][:8].tolist()}")
    print(f"her adımda elle DDIM güncellemesi ile sch.step farkı (maks mutlak): ilk = {fark[0]:.2e}; en büyük = {max(fark):.2e}; son = {fark[-1]:.2e}")
    pipe = StableDiffusionPipeline(vae=vae, text_encoder=te, tokenizer=tok, unet=unet, scheduler=sch,
                                   safety_checker=None, feature_extractor=None, requires_safety_checker=False)
    pipe.set_progress_bar_config(disable=True)
    zp = pipe(ISTEM, num_inference_steps=25, guidance_scale=7.5, latents=lat.clone(), output_type="latent").images
    print(f"pipeline gizil ile elle gizil: maks mutlak fark = {(zp.float() - z.float()).abs().max().item():.2e}; "
          f"ortalama mutlak = {(zp.float() - z.float()).abs().mean().item():.2e}; gizil std'si = {z.float().std().item():.4f}")
    ip = vae.decode(zp / OLCEK).sample
    u_el, u_pi = to_u8(img), to_u8(ip)
    print(f"görüntüler (uint8): PSNR(elle, pipeline) = {psnr_u8(u_el, u_pi) if (u_el != u_pi).any() else float('inf')} dB; "
          f"farklı piksel sayısı = {(u_el != u_pi).any(-1).sum()} / {u_el.shape[0] * u_el.shape[1]}")
    yanlis = to_u8(vae.decode(z).sample)               # ölçek geri alınmadan
    print(f"ölçek geri alınmadan kod çözme: PSNR(doğru, yanlış) = {psnr_u8(u_el, yanlis):.2f} dB; "
          f"yanlış görüntünün piksel std'si = {yanlis.std():.1f}, doğrunun = {u_el.std():.1f}")
    print(f"CFG kapalı (w = 1): ", end="")
    z1, img1, _, _ = dongu(tok, te, unet, vae, sch, lat, w=1.0)
    print(f"gizil farkı (w=7,5 ile) ortalama mutlak = {(z1.float() - z.float()).abs().mean().item():.4f}")
    # adım sayısı taraması: 25 adımı referans al
    for n in (5, 10, 50):
        zn, _, _, _ = dongu(tok, te, unet, vae, sch, lat, adim=n)
        print(f"  {n:>2} adım: gizil ortalama mutlak farkı (25 adıma göre) = {(zn.float() - z.float()).abs().mean().item():.4f}")
    return u_el, yanlis, u_el


# ================================================================ 5. çapraz dikkat
@torch.no_grad()
def dikkat_olc(tok, te, unet, vae, sch):
    baslik("5. Çapraz dikkat: sorgu görüntüden, anahtar ve değer metinden")
    attn = unet.down_blocks[0].attentions[0].transformer_blocks[0].attn2
    print(f"ilk çapraz dikkat katmanı: to_q {tuple(attn.to_q.weight.shape)} (d_i = {attn.to_q.in_features} -> {attn.to_q.out_features}); "
          f"to_k {tuple(attn.to_k.weight.shape)}; to_v {tuple(attn.to_v.weight.shape)}; kafa sayısı = {attn.heads}; "
          f"kafa boyutu = {attn.to_q.out_features // attn.heads}")
    yakala = []
    kanca = attn.register_forward_pre_hook(lambda m, a, kw: yakala.append((kw.get("hidden_states", a[0] if a else None).clone(),
                                                                          kw.get("encoder_hidden_states").clone())), with_kwargs=True)
    gen = torch.Generator(device="cpu").manual_seed(TOHUM)
    lat = torch.randn(1, 4, 64, 64, generator=gen).to(CIHAZ).half()
    dongu(tok, te, unet, vae, sch, lat)
    kanca.remove()
    ids = tok(ISTEM, padding="max_length", max_length=77, truncation=True, return_tensors="pt").input_ids[0]
    n_gercek = int((ids != tok.eos_token_id).sum().item())      # BOS dahil, EOS ve dolgu hariç
    print(f"yakalanan çağrı = {len(yakala)}; ilk çağrıda hidden_states = {tuple(yakala[0][0].shape)} (N = {yakala[0][0].shape[1]} konum, d_i), "
          f"encoder_hidden_states = {tuple(yakala[0][1].shape)}")
    print(f"belirteç dağılımı: BOS = 1; sözcükler = {n_gercek - 1}; EOS ve dolgu = {77 - n_gercek}")
    for ad, i in [("ilk adım (t = 961)", 0), ("son adım (t = 1)", -1)]:
        h, e = yakala[i]
        q = attn.to_q(h[1:2]).float()
        k = attn.to_k(e[1:2]).float()
        H, dh = attn.heads, attn.to_q.out_features // attn.heads
        q = q.view(1, -1, H, dh).transpose(1, 2)
        k = k.view(1, -1, H, dh).transpose(1, 2)
        p = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(dh), -1)         # (1, H, N, 77)
        v = p.mean((0, 1, 2))
        print(f"  {ad}: dikkat matrisi {tuple(p.shape[1:])}; satır toplamı min/maks = {p.sum(-1).min().item():.4f}/{p.sum(-1).max().item():.4f}; "
              f"kütle BOS = {v[0].item():.4f}, sözcükler = {v[1:n_gercek].sum().item():.4f}, EOS ve dolgu = {v[n_gercek:].sum().item():.4f}")


# ================================================================ 6. şekiller
def sekiller(imgs, sonuc, bik, u_dogru, u_yanlis):
    baslik("6. Şekiller")
    # (1) yeniden kurma
    sec = ["baboon", "building", "astronaut", "flower"]
    idx = [i for i, (a, _) in enumerate(GORUNTULER) if a in sec]
    fig, ax = plt.subplots(3, len(idx), figsize=(3.2 * len(idx), 9.4))
    for j, i in enumerate(idx):
        o = imgs[i]
        r = sonuc["sd-vae-ft-mse"]["recs"][i]
        b = bikubik(o, 8)
        for s, (im, bs) in enumerate([(o, "özgün"), (r, f"VAE f=8, 4 kanal  {psnr_u8(o, r):.1f} dB"), (b, f"çift kübik f=8  {psnr_u8(o, b):.1f} dB")]):
            ax[s, j].imshow(im)
            ax[s, j].set_title(f"{GORUNTULER[i][0]}: {bs}", fontsize=8)
            ax[s, j].axis("off")
    fig.tight_layout()
    fig.savefig(CIKTI / "0019_yeniden_kurma.png", dpi=90)
    plt.close(fig)
    # (2) gizil istatistik ve SNR
    z = sonuc["sd-vae-ft-mse"]["z"]
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    v = z.flatten().numpy()
    sg = v.std()
    ax[0].hist(v, bins=120, density=True, color="#4a7bd0", alpha=0.8, label="gizil z (12 görüntü)")
    xs = np.linspace(v.min(), v.max(), 400)
    ax[0].plot(xs, np.exp(-0.5 * ((xs - v.mean()) / sg) ** 2) / (sg * math.sqrt(2 * math.pi)), color="k", lw=1, label=f"N({v.mean():.2f}; {sg:.2f}²)")
    ax[0].plot(xs, np.exp(-0.5 * xs ** 2) / math.sqrt(2 * math.pi), color="#d06a2a", lw=1, label="N(0; 1)")
    ax[0].set_title("gizil değer dağılımı, ölçeklemeden önce")
    ax[0].legend(fontsize=7)
    ab = torch.cumprod(1 - torch.linspace(0.00085 ** 0.5, 0.012 ** 0.5, 1000, dtype=torch.float64) ** 2, 0).numpy()
    t = np.arange(1000)
    for s_, ad, rk in [(1.0, "σ = 1 (ölçekli)", "#d06a2a"), (sg, f"σ = {sg:.2f} (ölçeksiz)", "#4a7bd0")]:
        ax[1].semilogy(t, ab * s_ ** 2 / (1 - ab), color=rk, label=ad)
    ax[1].axhline(1, color="k", lw=0.6)
    ax[1].set_xlabel("t")
    ax[1].set_title("SNR(t) = ᾱ σ² / (1 − ᾱ)")
    ax[1].legend(fontsize=7)
    for c in range(4):
        ax[2].hist(z[:, c].flatten().numpy(), bins=80, histtype="step", density=True, label=f"kanal {c}")
    ax[2].set_title("kanal başına dağılım")
    ax[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(CIKTI / "0019_gizil_istatistik.png", dpi=100)
    plt.close(fig)
    # (3) sıkıştırma oranı - PSNR
    fig, ax = plt.subplots(figsize=(5.4, 3.8))
    ax.plot([4, 16, 64], [np.mean(bik[f]) for f in (2, 4, 8)], "o-", color="#d06a2a", label="çift kübik (f = 2, 4, 8)")
    ax.plot([48], [np.mean(sonuc["sd-vae-ft-mse"]["psnr"])], "s", color="#4a7bd0", ms=9, label="sd-vae-ft-mse (f = 8, 4 kanal)")
    ax.plot([48], [np.mean(sonuc["SD 1.5 VAE (kl-f8)"]["psnr"])], "^", color="#2a9d6a", ms=9, label="SD 1.5 VAE")
    ax.set_xscale("log")
    ax.set_xlabel("sıkıştırma oranı (sayı)")
    ax.set_ylabel("ortalama PSNR (dB)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(CIKTI / "0019_psnr_oran.png", dpi=110)
    plt.close(fig)
    # (4) örnek
    fig, ax = plt.subplots(1, 2, figsize=(8, 4.2))
    ax[0].imshow(u_dogru)
    ax[0].set_title("z / 0,18215 → D(·)", fontsize=9)
    ax[1].imshow(u_yanlis)
    ax[1].set_title("ölçek geri alınmadan D(z)", fontsize=9)
    for a in ax:
        a.axis("off")
    fig.tight_layout()
    fig.savefig(CIKTI / "0019_ornek.png", dpi=100)
    plt.close(fig)
    print("şekiller: 0019_yeniden_kurma.png 0019_gizil_istatistik.png 0019_psnr_oran.png 0019_ornek.png")


def main():
    torch.manual_seed(TOHUM)
    np.random.seed(TOHUM)
    abar = torch.cumprod(1 - torch.linspace(0.00085 ** 0.5, 0.012 ** 0.5, 1000, dtype=torch.float64) ** 2, 0)
    elle(abar)
    imgs = [goruntu_yukle(y) for _, y in GORUNTULER]
    sonuc, bik = vae_olc(imgs)
    tok, te, unet, vae, sch = bilesenler()
    unet_olc(tok, te, unet)
    u_dogru, u_yanlis, _ = dongu_olc(tok, te, unet, vae, sch)
    dikkat_olc(tok, te, unet, vae, sch)
    sekiller(imgs, sonuc, bik, u_dogru, u_yanlis)
    print(f"\ntoplam süre: {time.time() - T0:.1f} sn; zirve GPU belleği = {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB")


if __name__ == "__main__":
    main()
