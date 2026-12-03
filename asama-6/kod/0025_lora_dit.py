"""Ders 0025 — LoRA ile üretken modelde ince ayar.

Bölümler:
  1. Elle örnek (CPU, float64): W0 + (alpha/r) B A, gradyan (B = 0 iken dA = 0), alpha ve öğrenme oranı.
  2. Sayılar: parametre sayısı (GPT-3, DiT-XL/2, SD 1.5 UNet), Adam belleği, PEFT çapraz denetimi,
     küçük diffusers UNet'ine add_adapter.
  3. Ders 0020 DiT'i yalnız 0-7 rakamlarıyla ön eğitilir; 8 ve 9 yeni sınıftır (gömme satırı eğitilmemiş).
  4. Testler: başlangıç eşitliği, merge eşitliği (float64 katman, float32 model), PEFT ile eşitlik.
  5. E1 yöntem karşılaştırması: gömme (TI), LoRA (dikkat; tüm doğrusal), tam ince ayar.
  6. E2 rank taraması; E3 veri azlığı ve aşırı öğrenme; E4 öncül koruma; E5 ölçekle karıştırma; E6 iki LoRA.
  7. Bellek ölçümü (DiT-B boyutu); şekiller.
Ders 0020'den DiT, veri hazırlığı ve eğitim işlevi (egit_dit) içe aktarılır.
Çalıştırma (GPU kuralı):
  python araclar/gpu_calistir.py asama-5/.venv-gpu/Scripts/python.exe -X utf8 asama-6/kod/0025_lora_dit.py > asama-6/kod/cikti/0025_cikti.txt
"""
import copy
import importlib.util
import math
import os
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


d20 = yukle("d20", "0020_dit_adaln_zero.py")      # DiT, veri_hazirla, egit_dit, Kosullu
d18, v3, d9 = d20.d18, d20.v3, d20.d9
baslik, tohum_sabitle = d18.baslik, d18.tohum_sabitle

# ---------------------------------------------------------------- ayarlar (tek yerde)
ON_EGITIM_ADIM = 1500                 # Ders 0020 ile aynı (batch 2048, d = 128, 4 blok, adaLN-Zero)
GORULEN = list(range(8))              # ön eğitimde görülen sınıflar; 8 ve 9 yeni
YENI = 9                              # ana deney: yeni sınıf 9
IYILESTIR = dict(adim=300, n=32, batch=32, onsel_agirlik=0.0)
LR_LORA, LR_GOMME, LR_TAM = 1e-3, 1e-2, 1e-4
N_URET, N_KORUMA, EULER_ADIM = 1000, 800, 20
SMIN = d20.SMIN
TOHUMLAR = (0, 1, 2)
DIKKAT = ("dikkat.qkv", "dikkat.cik")
TUM = DIKKAT + ("mlp.0", "mlp.2", "mod.1")


# ====================================================================== LoRA (sıfırdan)
class LoRALinear(nn.Module):
    """h = W0 x + b + s (alpha/r) B (A x); W0 donuk; A: (r, k) kaiming-uniform (a = sqrt 5), B: (d, r) sıfır."""

    def __init__(self, taban: nn.Linear, r: int, alpha: float):
        super().__init__()
        self.taban = taban
        for q in self.taban.parameters():
            q.requires_grad_(False)
        self.r, self.alpha = r, alpha
        self.A = nn.Parameter(torch.empty(r, taban.in_features, dtype=taban.weight.dtype, device=taban.weight.device))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.B = nn.Parameter(torch.zeros(taban.out_features, r, dtype=taban.weight.dtype, device=taban.weight.device))
        self.s = 1.0                                    # çıkarımda karıştırma ölçeği (eğitimde 1)

    @property
    def olcek(self):
        return self.alpha / self.r

    def delta(self):
        return self.olcek * (self.B @ self.A)

    def forward(self, x):
        return self.taban(x) + self.s * self.olcek * F.linear(F.linear(x, self.A), self.B)


def lora_ekle(model, hedefler, r, alpha=None):
    """Adı 'bloklar.' ile başlayan ve hedeflerden biriyle biten her nn.Linear'ı LoRALinear ile değiştirir."""
    alpha = float(r if alpha is None else alpha)
    for ad, mod in list(model.named_modules()):
        if isinstance(mod, nn.Linear) and ad.startswith("bloklar.") and any(ad.endswith(h) for h in hedefler):
            ana, _, son = ad.rpartition(".")
            setattr(model.get_submodule(ana), son, LoRALinear(mod, r, alpha))
    return model


def lora_modulleri(model):
    return [(ad, m) for ad, m in model.named_modules() if isinstance(m, LoRALinear)]


def delta_sozluk(model):
    return {ad: m.delta().detach() for ad, m in lora_modulleri(model)}


def lora_sayisi(model):
    return sum(m.A.numel() + m.B.numel() for _, m in lora_modulleri(model))


def birlestir(model, olcek=1.0):
    """W = W0 + olcek (alpha/r) B A; LoRALinear'ları düz nn.Linear'a çevirip kopya döndürür."""
    k = copy.deepcopy(model)
    for ad, m in lora_modulleri(k):
        lin = nn.Linear(m.taban.in_features, m.taban.out_features).to(m.taban.weight.device, m.taban.weight.dtype)
        with torch.no_grad():
            lin.weight.copy_(m.taban.weight + olcek * m.delta())
            lin.bias.copy_(m.taban.bias)
        ana, _, son = ad.rpartition(".")
        setattr(k.get_submodule(ana), son, lin)
    return k


def coklu_birlestir(taban, lora_listesi):
    """lora_listesi: [(lora_model, sinif_indeksi, olcek)]; W = W0 + sum_i s_i dW_i; gömme satırı sınıfından alınır."""
    k = copy.deepcopy(taban)
    mod = dict(k.named_modules())
    for lm, sinif, olcek in lora_listesi:
        for ad, d in delta_sozluk(lm).items():
            with torch.no_grad():
                mod[ad].weight.add_(olcek * d)
        with torch.no_grad():
            k.y_gom.weight[sinif] = lm.y_gom.weight[sinif]
    return k


def say(m, sadece_egitilebilir=True):
    return sum(q.numel() for q in m.parameters() if q.requires_grad or not sadece_egitilebilir)


# ====================================================================== 1. elle
def elle():
    baslik("1. Elle örnek (CPU, float64)")
    f64 = torch.float64
    W0 = torch.tensor([[1.0, 2.0, 0.0], [0.0, 1.0, -1.0]], dtype=f64)
    x = torch.tensor([1.0, 0.5, 2.0], dtype=f64)
    ys = torch.tensor([3.0, 0.0], dtype=f64)
    A = torch.tensor([[0.5, -1.0, 0.25]], dtype=f64)
    B = torch.zeros(2, 1, dtype=f64)
    r, alpha, eta = 1, 2.0, 0.1
    s = alpha / r
    print("(a) W0 = [[1, 2, 0], [0, 1, -1]], x = [1, 0.5, 2], hedef y* = [3, 0]; r = 1, alpha = 2, s = alpha/r = 2")
    print("    A = [[0.5, -1, 0.25]] (verilen ilk değer), B = 0; L = 1/2 ||h - y*||^2; SGD eta = 0.1")
    print(f"    W0 x = {(W0 @ x).tolist()};  u = A x = {(A @ x).tolist()[0]:.4f}")
    for adim in range(3):
        A.requires_grad_(True)
        B.requires_grad_(True)
        h = W0 @ x + s * (B @ (A @ x))
        L = 0.5 * ((h - ys) ** 2).sum()
        L.backward()
        g = (h - ys).detach()
        u = (A @ x).detach()
        dB_el = s * g[:, None] * u[None, :]
        dA_el = s * (B.detach().T @ g)[:, None] * x[None, :]
        print(f"  adım {adim}: B = {[round(v, 4) for v in B.detach().flatten().tolist()]}  A = {[round(v, 4) for v in A.detach().flatten().tolist()]}")
        print(f"    h = {[round(v, 4) for v in h.detach().tolist()]}  g = h - y* = {[round(v, 4) for v in g.tolist()]}  L = {L.item():.4f}")
        print(f"    dL/dB = s g u^T = {[round(v, 4) for v in B.grad.flatten().tolist()]}  (elle: {[round(v, 4) for v in dB_el.flatten().tolist()]})")
        print(f"    dL/dA = s B^T g x^T = {[round(v, 4) for v in A.grad.flatten().tolist()]}  (elle: {[round(v, 4) for v in dA_el.flatten().tolist()]})")
        print(f"    otograd - elle en büyük fark: {max((B.grad - dB_el).abs().max().item(), (A.grad - dA_el).abs().max().item()):.2e}")
        with torch.no_grad():
            A_yeni, B_yeni = A - eta * A.grad, B - eta * B.grad
        A, B = A_yeni.detach(), B_yeni.detach()
        if adim == 0:
            G0 = g[:, None] * x[None, :]                       # tam ince ayarın gradyanı dL/dW = g x^T
            dW1 = s * (B @ A)
            dW1_f = -eta * s ** 2 * (G0 @ A.T @ A)
            print(f"    adım 0 sonrası Delta W = s B A = {[[round(v, 4) for v in sat] for sat in dW1.tolist()]}; "
                  f"-eta s^2 G A^T A = {[[round(v, 4) for v in sat] for sat in dW1_f.tolist()]}; fark {(dW1 - dW1_f).abs().max().item():.1e}")
    Wb = W0 + s * (B @ A)
    h_birlesik = Wb @ x
    h_ayri = W0 @ x + s * (B @ (A @ x))
    print(f"(b) 3 adım sonra birleştirme: W = W0 + s B A = {[[round(v, 4) for v in sat] for sat in Wb.tolist()]}")
    print(f"    W x = {[round(v, 6) for v in h_birlesik.tolist()]}; ayrı yol W0 x + s B (A x) = {[round(v, 6) for v in h_ayri.tolist()]}; fark {(h_birlesik - h_ayri).abs().max().item():.2e}")
    print(f"    Delta W = s B A, rank = {torch.linalg.matrix_rank(Wb - W0).item()} (r = 1)")

    print("(c) İkisi de sıfır olursa: A = 0, B = 0 -> dL/dA = 0 ve dL/dB = 0 (eğitim hiç başlamaz)")
    A0 = torch.zeros(1, 3, dtype=f64, requires_grad=True)
    B0 = torch.zeros(2, 1, dtype=f64, requires_grad=True)
    h = W0 @ x + s * (B0 @ (A0 @ x))
    (0.5 * ((h - ys) ** 2).sum()).backward()
    print(f"    |dL/dA| = {A0.grad.abs().max().item():.1f}, |dL/dB| = {B0.grad.abs().max().item():.1f}")

    Ao = torch.empty(8, 64, dtype=f64)
    toplam = torch.zeros(64, 64, dtype=f64)
    tohum_sabitle(0)
    for _ in range(4000):
        nn.init.kaiming_uniform_(Ao, a=math.sqrt(5))
        toplam += Ao.T @ Ao
    toplam /= 4000
    kose = toplam - torch.diag(torch.diag(toplam))
    print(f"(c2) SGD ilk adım: E[A^T A] = (r / (3k)) I: r = 8, k = 64: r/(3k) = {8 / (3 * 64):.5f}; 4000 örnekte köşegen ortalaması {torch.diag(toplam).mean().item():.5f}, köşegen dışı |ortalama| {kose.abs().mean().item():.5f}")
    print("(d) alpha ve öğrenme oranı: Adam'ın ilk adımı. Adam'da ilk adım güncellemesi = -lr g/(|g| + eps) ~ -lr işaret(g):")
    print("    g, s ile ölçeklendiği halde güncelleme s'ten bağımsız; Delta W = s Delta B A ~ (alpha/r) lr")
    d_in, d_out, r8 = 64, 96, 8
    tohum_sabitle(0)
    taban = nn.Linear(d_in, d_out).double()
    xb, yb = torch.randn(32, d_in, dtype=f64), torch.randn(32, d_out, dtype=f64)

    def ilk_adim(r, alpha, lr):
        tohum_sabitle(1)
        m = LoRALinear(copy.deepcopy(taban), r, alpha)
        opt = torch.optim.Adam([m.A, m.B], lr=lr)
        kayip = ((m(xb) - yb) ** 2).mean()
        kayip.backward()
        opt.step()
        return m.delta().detach()

    d1 = ilk_adim(r8, 8.0, 1e-3)
    for alpha, lr in ((4.0, 2e-3), (16.0, 5e-4), (8.0, 2e-3)):
        d2 = ilk_adim(r8, alpha, lr)
        print(f"    r = 8: (alpha = 8, lr = 1e-3) ile (alpha = {alpha:g}, lr = {lr:g}) Delta W farkı / ||Delta W|| = {((d1 - d2).norm() / d1.norm()).item():.2e}"
              f"  (alpha*lr {'eşit' if abs(alpha * lr - 8e-3) < 1e-12 else 'farklı'})")
    print("    ilk Adam adımından sonra ||Delta W||_F (alpha = r, yani s = 1; ve alpha = 16 sabit):")
    for r in (1, 2, 4, 8, 16, 32):
        n1 = ilk_adim(r, float(r), 1e-3).norm().item()
        n2 = ilk_adim(r, 16.0, 1e-3).norm().item()
        print(f"      r = {r:2d}: alpha = r: {n1:.5f}   alpha = 16: {n2:.5f}")


# ====================================================================== 2. sayılar
def lora_param_dit(d, derinlik, r, hedef="dikkat"):
    """Blok başına: qkv (d -> 3d): r(d + 3d); cik (d -> d): r(2d); mlp (d -> 4d, 4d -> d): 2 r (5d); mod (d -> 6d): r(7d)."""
    dikkat = r * (d + 3 * d) + r * (2 * d)
    mlp = 2 * r * (5 * d)
    mod = r * (7 * d)
    blok = dikkat if hedef == "dikkat" else dikkat + mlp + mod
    return derinlik * blok


def sayilar():
    baslik("2. Sayılar: parametre, bellek, PEFT, diffusers")
    # (a) GPT-3: r = 4, W_q ve W_v, 96 katman, d = 12288 (makale §4.2, §7.1)
    d, kat, r = 12288, 96, 4
    p = kat * 2 * r * (d + d)
    print(f"(a) GPT-3 175B: 96 katman, d = 12288, r = 4, W_q ve W_v: 96 * 2 * 4 * (12288 + 12288) = {p:,} (makale: 18M); 4 B/parametre ile {p * 4 / 1e6:.1f} MB, 2 B ile {p * 2 / 1e6:.1f} MB (makale: 35 MB)")
    print(f"    r = 8, tek tür: {kat * 1 * 8 * 2 * d:,}; r = 4, iki tür: {kat * 2 * 4 * 2 * d:,} (makale §7.1: ikisi de 18M bütçe)")
    # (b) DiT boyutları
    print("(b) DiT modelleri (d, N): dikkat (qkv + çıkış) ve tüm doğrusal (dikkat + MLP + adaLN) LoRA parametresi")
    print("    ad    d     N   tam model   r   dikkat LoRA  % tam    tüm LoRA   % tam")
    for ad in ("S", "B", "L", "XL"):
        N, dd, bas = d20.MODELLER[ad]
        with torch.device("meta"):
            m = d20.DiT(I=32, C=4, p=2, d=dd, derinlik=N, bas=bas, tur="adaln_sifir", sigma_ogren=True)
        tam = sum(q.numel() for q in m.parameters())
        for r in (4, 16):
            a, t = lora_param_dit(dd, N, r, "dikkat"), lora_param_dit(dd, N, r, "tum")
            print(f"    {ad:3s} {dd:5d} {N:4d} {tam:12,d} {r:3d} {a:12,d} {100 * a / tam:6.2f}% {t:12,d} {100 * t / tam:6.2f}%")
    # formülü küçük modelde doğrula
    k = d20.DiT(p=1, d=128, derinlik=4, bas=4, tur="adaln_sifir")
    lora_ekle(k, DIKKAT, 4)
    k2 = d20.DiT(p=1, d=128, derinlik=4, bas=4, tur="adaln_sifir")
    lora_ekle(k2, TUM, 4)
    print(f"    doğrulama (d = 128, N = 4, r = 4): dikkat formül {lora_param_dit(128, 4, 4)} = kodda {lora_sayisi(k)}; tüm formül {lora_param_dit(128, 4, 4, 'tum')} = kodda {lora_sayisi(k2)}")
    # (c) Adam belleği: bayt/parametre
    print("(c) Eğitim belleği (fp32, Adam): tam ince ayar 16 bayt/parametre (ağırlık 4 + gradyan 4 + m 4 + v 4); LoRA: tüm ağırlık 4 + (LoRA parametresi için 12 ek)")
    for ad in ("XL",):
        N, dd, bas = d20.MODELLER[ad]
        with torch.device("meta"):
            m = d20.DiT(I=32, C=4, p=2, d=dd, derinlik=N, bas=bas, tur="adaln_sifir", sigma_ogren=True)
        tam = sum(q.numel() for q in m.parameters())
        lo = lora_param_dit(dd, N, 16, "dikkat")
        print(f"    DiT-XL/2: tam {tam * 16 / 2**30:.2f} GiB; LoRA (r = 16, dikkat) {(tam * 4 + lo * 16) / 2**30:.2f} GiB (donuk ağırlık fp32); oran {(tam * 16) / (tam * 4 + lo * 16):.2f}")
    # (d) SD 1.5 UNet (yalnız yapı; ağırlık yok)
    try:
        from diffusers import UNet2DConditionModel
        from huggingface_hub import hf_hub_download
        yol = hf_hub_download("stable-diffusion-v1-5/stable-diffusion-v1-5", "unet/config.json", local_files_only=True)
        cfg = UNet2DConditionModel.load_config(str(Path(yol).parent))
        with torch.device("meta"):
            unet = UNet2DConditionModel.from_config(cfg)
        toplam = sum(q.numel() for q in unet.parameters())
        att = [(ad, m) for ad, m in unet.named_modules() if isinstance(m, nn.Linear) and ad.split(".")[-1] in ("to_q", "to_k", "to_v") or (isinstance(m, nn.Linear) and ad.endswith("to_out.0"))]
        conv = [(ad, m) for ad, m in unet.named_modules() if isinstance(m, nn.Conv2d) and m.kernel_size[0] > 1]
        tum_lin = [(ad, m) for ad, m in unet.named_modules() if isinstance(m, nn.Linear)]
        print(f"(d) SD 1.5 UNet (config'den, ağırlıksız): toplam {toplam:,} parametre; dikkat doğrusalları (to_q, to_k, to_v, to_out.0): {len(att)} katman;"
              f" 3x3 evrişim: {len(conv)}; tüm Linear: {len(tum_lin)}")
        for r in (4, 8, 16, 64):
            pa = sum(r * (m.in_features + m.out_features) for _, m in att)
            pc = sum(r * (m.in_channels * m.kernel_size[0] * m.kernel_size[1] + m.out_channels) for _, m in conv)
            pl = sum(r * (m.in_features + m.out_features) for _, m in tum_lin)
            print(f"    r = {r:2d}: dikkat {pa:>10,d} ({100 * pa / toplam:.3f}%); + 3x3 evrişim {pa + pc:>11,d} ({100 * (pa + pc) / toplam:.3f}%); tüm Linear {pl:>11,d} ({100 * pl / toplam:.3f}%)"
                  f"; fp16 dosya (dikkat) {pa * 2 / 1e6:.1f} MB")
    except Exception as e:                              # çevrimdışı ve config yoksa
        print(f"(d) SD 1.5 sayıları atlandı: {type(e).__name__}: {str(e)[:80]}")
    # (e) küçük diffusers UNet'ine PEFT ile add_adapter
    try:
        from diffusers import UNet2DConditionModel
        from peft import LoraConfig
        tohum_sabitle(0)
        u = UNet2DConditionModel(sample_size=8, in_channels=4, out_channels=4, layers_per_block=1,
                                 block_out_channels=(32, 64), down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"),
                                 up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"), cross_attention_dim=32,
                                 attention_head_dim=4, norm_num_groups=8)
        z, t, e = torch.randn(2, 4, 8, 8), torch.tensor([10, 500]), torch.randn(2, 5, 32)
        u.eval()
        y0 = u(z, t, e).sample
        tum = sum(q.numel() for q in u.parameters())
        for q in u.parameters():
            q.requires_grad_(False)
        u.add_adapter(LoraConfig(r=4, lora_alpha=4, init_lora_weights=True, target_modules=["to_q", "to_k", "to_v", "to_out.0"]))
        y1 = u(z, t, e).sample
        egitilebilir = sum(q.numel() for q in u.parameters() if q.requires_grad)
        print(f"(e) küçük diffusers UNet2DConditionModel (rastgele ağırlık): {tum:,} parametre; add_adapter (r = 4, to_q/to_k/to_v/to_out.0) sonrası eğitilebilir {egitilebilir:,}"
              f" (PEFT init_lora_weights=True: B = 0); çıktı farkı |y_LoRA - y| = {(y1 - y0).abs().max().item():.1e}")
        from diffusers import StableDiffusionPipeline
        from peft import get_peft_model_state_dict
        yok = [a for a in ("load_lora_weights", "save_lora_weights", "fuse_lora", "unfuse_lora", "set_adapters", "delete_adapters")
               if not hasattr(StableDiffusionPipeline, a)]
        print(f"    StableDiffusionPipeline LoRA işlevleri (load_lora_weights, save_lora_weights, fuse_lora, unfuse_lora, set_adapters, delete_adapters): eksik {yok if yok else 'yok'};"
              f" peft.get_peft_model_state_dict: {len(get_peft_model_state_dict(u))} tensör (A ve B)")
    except Exception as e:
        print(f"(e) diffusers add_adapter atlandı: {type(e).__name__}: {str(e)[:100]}")


# ====================================================================== 3. ön eğitim ve değerlendirme
class Ortam:
    pass


def ortam_hazirla():
    V = d20.veri_hazirla()
    vae, mu_e, sig_e, ye, c, sinif, mu_ref, S_ref = V
    veri = v3.mnist(CIHAZ)
    X, Y = veri["egitim"], veri["egitim_y"]
    o = Ortam()
    o.V, o.vae, o.mu, o.sig, o.y, o.c, o.sinif, o.X, o.Y = V, vae, mu_e, sig_e, ye, c, sinif, X, Y
    with torch.no_grad():
        oz = lambda im: torch.cat([sinif.oznitelik(im[i:i + 2000]).detach().double().cpu() for i in range(0, len(im), 2000)]).numpy()
        o.oz = oz
        o.ref = {}
        for k in (8, 9):
            f = oz(X[Y == k])
            o.ref[k] = (f.mean(0), np.cov(f, rowvar=False))
        ft = oz(veri["test"][veri["test_y"] == YENI][:N_URET])
        o.taban_fid_gercek = d9.fid_hesapla(ft.mean(0), np.cov(ft, rowvar=False), *o.ref[YENI])
        o.n_ozn = ft.shape[1]
    return o


def on_egit(o):
    m = torch.isin(o.y, torch.tensor(GORULEN, device=CIHAZ))
    V_on = (o.vae, o.mu[m], o.sig[m], o.y[m], o.c, o.sinif, o.V[6], o.V[7])
    ema, kayip, sure = d20.egit_dit(V_on, "adaln_sifir", 1, 128, 4, 0, adim=ON_EGITIM_ADIM)
    return ema, kayip, sure, int(m.sum())


@torch.no_grad()
def uret(o, model, y, x0):
    z = torch.cat([d18.euler(d20.Kosullu(model, y[i:i + 5000]), x0[i:i + 5000], EULER_ADIM) for i in range(0, len(y), 5000)])
    img = torch.cat([torch.sigmoid(o.vae.coz(z[i:i + 5000] / o.c)) for i in range(0, len(z), 5000)])
    return z, img


@torch.no_grad()
def tahmin(o, img):
    return torch.cat([o.sinif(img[i:i + 2000]).argmax(1) for i in range(0, len(img), 2000)])


def olc_yeni(o, model, k=YENI):
    """k etiketiyle N_URET örnek; (FID, tutarlılık, görüntüler)."""
    tohum_sabitle(123)
    y = torch.full((N_URET,), k, device=CIHAZ)
    x0 = torch.randn(N_URET, 16, device=CIHAZ)
    z, img = uret(o, model, y, x0)
    f = o.oz(img)
    fid = d9.fid_hesapla(f.mean(0), np.cov(f, rowvar=False), *o.ref[k])
    return fid, (tahmin(o, img) == k).float().mean().item(), img


def olc_koruma(o, model, taban_z):
    """0-7 sınıfları, aynı gürültü; (tutarlılık, taban çıktısından göreli sapma)."""
    tohum_sabitle(124)
    y = torch.arange(N_KORUMA, device=CIHAZ) % 8
    x0 = torch.randn(N_KORUMA, 16, device=CIHAZ)
    z, img = uret(o, model, y, x0)
    cons = (tahmin(o, img) == y).float().mean().item()
    sapma = (((z - taban_z) ** 2).sum(1).mean() / (taban_z ** 2).sum(1).mean()).item()
    return cons, sapma


def taban_z_hesapla(o, taban):
    tohum_sabitle(124)
    y = torch.arange(N_KORUMA, device=CIHAZ) % 8
    x0 = torch.randn(N_KORUMA, 16, device=CIHAZ)
    z, _ = uret(o, taban, y, x0)
    return z


def onsel_havuzu(o, taban, n=512):
    """DreamBooth öncül koruma: donuk taban modelin kendi ürettiği (z, etiket) örnekleri (0-7 sınıfları)."""
    tohum_sabitle(777)
    y = torch.arange(n, device=CIHAZ) % 8
    x0 = torch.randn(n, 16, device=CIHAZ)
    z, _ = uret(o, taban, y, x0)
    return z, y


# ====================================================================== ince ayar
def ince_ayar(o, taban, yontem, sinif, seed, n=None, adim=None, r=4, hedefler=DIKKAT, gomme=True, onsel=None,
              onsel_agirlik=1.0, lr=None, batch=None, alpha=None, kayip_izle=False):
    """yontem: 'ti' (yalnız gömme satırı), 'lora', 'tam'. Döndürür (model, bilgi)."""
    n = n or IYILESTIR["n"]
    adim = adim or IYILESTIR["adim"]
    batch = batch or IYILESTIR["batch"]
    m = copy.deepcopy(taban)
    for q in m.parameters():
        q.requires_grad_(False)
    tohum_sabitle(1000 + seed)
    idx_tum = torch.nonzero(o.Y == sinif).flatten()
    sec = idx_tum[torch.randperm(len(idx_tum), device=idx_tum.device)[: 2 * n]]
    egitim_idx, disarida_idx = sec[:n], sec[n:2 * n]
    gruplar = []
    if yontem == "lora":
        lora_ekle(m, hedefler, r, alpha)
        lp = [q for _, mm in lora_modulleri(m) for q in (mm.A, mm.B)]
        gruplar.append(dict(params=lp, lr=lr or LR_LORA))
    elif yontem == "tam":
        for q in m.parameters():
            q.requires_grad_(True)
        gruplar.append(dict(params=[q for ad, q in m.named_parameters() if not ad.startswith("y_gom")], lr=lr or LR_TAM))
    if gomme or yontem == "ti":
        m.y_gom.weight.requires_grad_(True)
        gruplar.append(dict(params=[m.y_gom.weight], lr=LR_GOMME))
    egitilebilir = sum(q.numel() for g in gruplar for q in g["params"] if q is not m.y_gom.weight) + (m.y_gom.weight.shape[1] if (gomme or yontem == "ti") else 0)
    opt = torch.optim.AdamW(gruplar, weight_decay=0.0)
    for g in opt.param_groups:
        g["lr0"] = g["lr"]
    maske = torch.zeros_like(m.y_gom.weight)
    maske[sinif] = 1.0
    izle = []
    for i in range(1, adim + 1):
        for g in opt.param_groups:
            g["lr"] = g["lr0"] * min(1.0, i / 20)
        j = egitim_idx[torch.randint(0, n, (batch,), device=CIHAZ)]
        x1 = o.c * (o.mu[j] + o.sig[j] * torch.randn(batch, 16, device=CIHAZ))
        y = torch.full((batch,), sinif, device=CIHAZ)
        if onsel is not None:
            pj = torch.randint(0, len(onsel[0]), (batch,), device=CIHAZ)
            x1 = torch.cat([x1, onsel[0][pj]])
            y = torch.cat([y, onsel[1][pj]])
        B_ = len(x1)
        x0 = torch.randn_like(x1)
        t = torch.rand(B_, device=CIHAZ)
        xt = (1 - (1 - SMIN) * t[:, None]) * x0 + t[:, None] * x1
        hedef = x1 - (1 - SMIN) * x0
        v = m(xt.reshape(-1, 1, 4, 4), t, y).reshape(B_, 16)
        kayip_e = ((v - hedef) ** 2).sum(1)
        if onsel is not None:
            kayip = kayip_e[:batch].mean() + onsel_agirlik * kayip_e[batch:].mean()
        else:
            kayip = kayip_e.mean()
        opt.zero_grad(set_to_none=True)
        kayip.backward()
        if m.y_gom.weight.grad is not None:
            m.y_gom.weight.grad.mul_(maske)
        torch.nn.utils.clip_grad_norm_([q for g in gruplar for q in g["params"]], 1.0)
        opt.step()
        if kayip_izle and i % 50 == 0:
            izle.append(kayip.item())
    for q in m.parameters():
        q.requires_grad_(False)
    return m, dict(egitilebilir=egitilebilir, egitim_idx=egitim_idx, disarida_idx=disarida_idx, izle=izle, son_kayip=kayip.item())


def kopya_olcut(o, img, egitim_idx, disarida_idx, n_g=300):
    """Aşırı öğrenme: üretilenin eğitim kümesine en yakın uzaklığı / aynı boyda başka gerçek kümeye en yakın uzaklık."""
    g = img[:n_g].flatten(1)
    a = o.X[egitim_idx].flatten(1)
    b = o.X[disarida_idx].flatten(1)
    d_tr = torch.cdist(g, a).min(1).values.mean().item()
    d_ref = torch.cdist(g, b).min(1).values.mean().item()
    cesit = torch.pdist(g).mean().item()
    gercek = o.X[o.Y == YENI][:n_g].flatten(1)
    cesit_gercek = torch.pdist(gercek).mean().item()
    return d_tr / d_ref, cesit / cesit_gercek


def ms(v):
    v = np.array(v)
    return f"{v.mean():.3f}±{v.std():.3f}"


# ====================================================================== testler
def testler(o, taban):
    baslik("4. Testler: başlangıç eşitliği, merge eşitliği, PEFT")
    # (a) float64 tek katman
    tohum_sabitle(0)
    lin = nn.Linear(128, 384).double().to(CIHAZ)
    L = LoRALinear(copy.deepcopy(lin), 4, 4.0)
    x = torch.randn(64, 128, dtype=torch.float64, device=CIHAZ)
    print(f"(a) tek katman, float64 (128 -> 384, r = 4): B = 0 iken |LoRA(x) - W0 x| en büyük = {(L(x) - lin(x)).abs().max().item():.1e}")
    with torch.no_grad():
        L.B.normal_(0, 0.1)
    m_ = birlestir(nn.ModuleDict({"bloklar": nn.ModuleDict({"0": nn.ModuleDict({"dikkat": nn.ModuleDict({"qkv": L})})})}))
    birl = m_["bloklar"]["0"]["dikkat"]["qkv"]
    print(f"    B != 0: |merge(x) - LoRA(x)| en büyük = {(birl(x) - L(x)).abs().max().item():.1e} (float64); |LoRA(x) - W0 x| = {(L(x) - lin(x)).abs().max().item():.2e}")
    print(f"    rank(Delta W) = {torch.linalg.matrix_rank(L.delta()).item()} (r = 4); ||Delta W||_F = {L.delta().norm().item():.4f}")
    # (b) model düzeyi: başlangıç eşitliği (DiT, eğitilmiş taban)
    tohum_sabitle(5)
    z = torch.randn(256, 1, 4, 4, device=CIHAZ)
    t = torch.rand(256, device=CIHAZ)
    y = torch.randint(0, 8, (256,), device=CIHAZ)
    taban.eval()
    with torch.no_grad():
        y0 = taban(z, t, y)
        k = lora_ekle(copy.deepcopy(taban), TUM, 4)
        y1 = k(z, t, y)
    print(f"(b) DiT (eğitilmiş, float32), LoRA tüm doğrusal katmanlara r = 4, B = 0: |çıktı - taban çıktısı| en büyük = {(y1 - y0).abs().max().item():.1e}; LoRA parametresi {lora_sayisi(k)}")
    # (c) B != 0: merge eşitliği (model düzeyi, float32)
    with torch.no_grad():
        for _, mm in lora_modulleri(k):
            mm.B.normal_(0, 0.05)
        ya = k(z, t, y)
        km = birlestir(k)
        yb = km(z, t, y)
    print(f"(c) B ~ N(0, 0.05^2): LoRA'lı çıktı ile taban farkı {(ya - y0).abs().max().item():.3f}; merge sonrası düz DiT çıktısı - LoRA'lı çıktı en büyük fark {(ya - yb).abs().max().item():.1e}"
          f" (göreli {((ya - yb).norm() / ya.norm()).item():.1e}); merge modelinde LoRALinear sayısı {len(lora_modulleri(km))}")
    # (d) PEFT çapraz denetimi
    try:
        from peft import LoraConfig, inject_adapter_in_model
        pm = copy.deepcopy(taban)
        pm = inject_adapter_in_model(LoraConfig(r=4, lora_alpha=4, target_modules=["qkv", "cik"], init_lora_weights=True), pm)
        with torch.no_grad():
            yp0 = pm(z, t, y)
        print(f"(d) PEFT (inject_adapter_in_model, r = 4, alpha = 4, qkv ve cik): B = 0 iken |PEFT - taban| en büyük = {(yp0 - y0).abs().max().item():.1e}")
        ben = lora_ekle(copy.deepcopy(taban), DIKKAT, 4)
        sd = dict(pm.named_modules())
        with torch.no_grad():
            for ad, mm in lora_modulleri(ben):
                mm.A.normal_(0, 0.1)
                mm.B.normal_(0, 0.05)
                pl = sd[ad]
                pl.lora_A["default"].weight.copy_(mm.A)
                pl.lora_B["default"].weight.copy_(mm.B)
            yb_ = ben(z, t, y)
            yp = pm(z, t, y)
        print(f"    aynı A, B ile: |benim LoRALinear - PEFT| en büyük = {(yb_ - yp).abs().max().item():.1e}; PEFT katman sınıfı: {type(sd['bloklar.0.dikkat.qkv']).__name__}")
        for _, mm in sd.items():
            if hasattr(mm, "merge") and hasattr(mm, "lora_A"):
                mm.merge()
        with torch.no_grad():
            ypm = pm(z, t, y)
        km2 = birlestir(ben)
        with torch.no_grad():
            ykm = km2(z, t, y)
        print(f"    PEFT merge() sonrası - benim birlestir() sonrası en büyük fark {(ypm - ykm).abs().max().item():.1e}")
    except Exception as e:
        print(f"(d) PEFT denetimi atlandı: {type(e).__name__}: {str(e)[:100]}")


# ====================================================================== deneyler
def deney_e1(o, taban, taban_z):
    baslik("5. E1 yöntem karşılaştırması (yeni sınıf 9; n = 32 görüntü; 300 adım; üç tohum ortalaması ± std)")
    print(f"ön eğitilmiş taban: 0-7 sınıfları tutarlılık ve gerçek-9 FID tabanı (1000 gerçek test 9'u, referans eğitim 9'ları): FID {o.taban_fid_gercek:.2f}")
    sonuc = {}
    ornek = {}
    yontemler = [
        ("taban (uyarlama yok)", None),
        ("gömme (TI benzeri)", dict(yontem="ti")),
        ("LoRA r=4 dikkat, gömme yok", dict(yontem="lora", r=4, hedefler=DIKKAT, gomme=False)),
        ("LoRA r=4 dikkat + gömme", dict(yontem="lora", r=4, hedefler=DIKKAT)),
        ("LoRA r=4 tüm doğrusal + gömme", dict(yontem="lora", r=4, hedefler=TUM)),
        ("tam ince ayar + gömme", dict(yontem="tam")),
    ]
    print(f"{'yöntem':32s} {'eğitilebilir':>12s} {'FID(9)':>13s} {'tutarlılık(9)':>15s} {'tutarlılık(0-7)':>16s} {'sapma(0-7)':>14s}")
    for ad, kw in yontemler:
        fs, cs, ks, ss, ep = [], [], [], [], 0
        seeds = (0,) if kw is None else TOHUMLAR
        for sd in seeds:
            if kw is None:
                m, bil = taban, dict(egitilebilir=0)
            else:
                m, bil = ince_ayar(o, taban, sinif=YENI, seed=sd, **kw)
            fid, cons, img = olc_yeni(o, m)
            ck, sp = olc_koruma(o, m, taban_z)
            fs.append(fid); cs.append(cons); ks.append(ck); ss.append(sp); ep = bil["egitilebilir"]
            if sd == 0:
                ornek[ad] = img[:10].cpu()
        sonuc[ad] = (np.mean(fs), np.mean(cs), np.mean(ks), np.mean(ss), ep)
        print(f"{ad:32s} {ep:12,d} {ms(fs):>13s} {ms(cs):>15s} {ms(ks):>16s} {ms(ss):>14s}", flush=True)
    return sonuc, ornek


def deney_rank(o, taban, taban_z):
    baslik("6. E2 rank taraması (LoRA dikkat + gömme; alpha = r; üç tohum)")
    print(f"{'r':>3s} {'eğitilebilir':>12s} {'FID(9)':>13s} {'tutarlılık(9)':>15s} {'sapma(0-7)':>14s}")
    sat = []
    for r in (1, 2, 4, 8, 16, 32):
        fs, cs, ss, ep = [], [], [], 0
        for sd in TOHUMLAR:
            m, bil = ince_ayar(o, taban, "lora", YENI, sd, r=r)
            fid, cons, _ = olc_yeni(o, m)
            _, sp = olc_koruma(o, m, taban_z)
            fs.append(fid); cs.append(cons); ss.append(sp); ep = bil["egitilebilir"]
        sat.append((r, np.mean(fs), np.mean(cs), np.mean(ss), ep))
        print(f"{r:3d} {ep:12,d} {ms(fs):>13s} {ms(cs):>15s} {ms(ss):>14s}", flush=True)
    return sat


def deney_rank_analizi(o, taban):
    """Tam ince ayarın Delta W'sinin tekil değer dağılımı: etkin rank ve en iyi rank-r yaklaşımın enerjisi."""
    baslik("6b. Tam ince ayarın Delta W'si düşük ranklı mı? (n = 32, 300 adım, tohum 0)")
    m, _ = ince_ayar(o, taban, "tam", YENI, 0)
    print(f"{'katman':22s} {'boyut':>10s} {'rank90':>7s} {'r=1':>7s} {'r=4':>7s} {'r=16':>7s}   (enerji: sum_i<=r s_i^2 / sum s_i^2)")
    pb, pm_ = dict(taban.named_parameters()), dict(m.named_parameters())
    tam_oran = []
    for ad in ("bloklar.0.dikkat.qkv.weight", "bloklar.3.dikkat.qkv.weight", "bloklar.0.dikkat.cik.weight", "bloklar.3.mlp.0.weight", "bloklar.3.mlp.2.weight"):
        dW = (pm_[ad] - pb[ad]).detach().double()
        s = torch.linalg.svdvals(dW)
        e = (s ** 2).cumsum(0) / (s ** 2).sum()
        r90 = int((e < 0.9).sum().item()) + 1
        print(f"{ad[:-7]:22s} {str(tuple(dW.shape)):>10s} {r90:7d} {e[0].item():7.3f} {e[3].item():7.3f} {e[15].item():7.3f}")
        tam_oran.append((dW.shape, r90))
    return tam_oran


def deney_veri(o, taban, taban_z):
    baslik("7. E3 veri azlığı ve aşırı öğrenme (LoRA r=4 dikkat + gömme, 300 adım; tam ince ayar karşılaştırma)")
    print("kopya oranı = (üretilenin n eğitim görüntüsüne en yakın L2 uzaklığı) / (aynı boyda başka gerçek 9'lara en yakın uzaklık); 1 = kopya yok, < 1 = ezber")
    print("çeşitlilik = üretilenlerin ikili ortalama uzaklığı / gerçek 9'ların")
    print(f"{'n':>4s} {'yöntem':>7s} {'FID(9)':>13s} {'tutarlılık(9)':>15s} {'kopya oranı':>13s} {'çeşitlilik':>12s}")
    sat = {}
    for n in (4, 8, 32, 128):
        for ad, kw in (("LoRA", dict(yontem="lora", r=4)), ("tam", dict(yontem="tam"))):
            fs, cs, ko, ce = [], [], [], []
            for sd in (0, 1):
                m, bil = ince_ayar(o, taban, sinif=YENI, seed=sd, n=n, **kw)
                fid, cons, img = olc_yeni(o, m)
                a, b = kopya_olcut(o, img, bil["egitim_idx"], bil["disarida_idx"])
                fs.append(fid); cs.append(cons); ko.append(a); ce.append(b)
            sat[(n, ad)] = (np.mean(fs), np.mean(cs), np.mean(ko), np.mean(ce))
            print(f"{n:4d} {ad:>7s} {ms(fs):>13s} {ms(cs):>15s} {ms(ko):>13s} {ms(ce):>12s}", flush=True)
    print("\nAdım sayısı (n = 8): ezber ne zaman başlar?")
    print(f"{'adım':>6s} {'yöntem':>7s} {'FID(9)':>13s} {'tutarlılık(9)':>15s} {'kopya oranı':>13s} {'son eğitim kaybı':>18s}")
    adimlar = {}
    for adim in (50, 150, 300, 1000, 3000):
        for ad, kw in (("LoRA", dict(yontem="lora", r=4)), ("tam", dict(yontem="tam"))):
            fs, cs, ko, kl = [], [], [], []
            for sd in (0, 1):
                m, bil = ince_ayar(o, taban, sinif=YENI, seed=sd, n=8, adim=adim, **kw)
                fid, cons, img = olc_yeni(o, m)
                a, _ = kopya_olcut(o, img, bil["egitim_idx"], bil["disarida_idx"])
                fs.append(fid); cs.append(cons); ko.append(a); kl.append(bil["son_kayip"])
            adimlar[(adim, ad)] = (np.mean(fs), np.mean(cs), np.mean(ko))
            print(f"{adim:6d} {ad:>7s} {ms(fs):>13s} {ms(cs):>15s} {ms(ko):>13s} {np.mean(kl):18.3f}", flush=True)
    return sat, adimlar


def deney_onsel(o, taban, taban_z):
    baslik("8. E4 öncül koruma (DreamBooth): n = 8, 1000 adım; öncül = donuk tabanın kendi ürettiği 0-7 örnekleri")
    onsel = onsel_havuzu(o, taban)
    print(f"{'yöntem':8s} {'öncül':>7s} {'FID(9)':>13s} {'tutarlılık(9)':>15s} {'tutarlılık(0-7)':>16s} {'sapma(0-7)':>14s}")
    sat = {}
    for ad, kw in (("LoRA", dict(yontem="lora", r=4)), ("tam", dict(yontem="tam", lr=1e-3))):
        for lam in (None, 1.0):
            fs, cs, ks, ss = [], [], [], []
            for sd in TOHUMLAR:
                m, _ = ince_ayar(o, taban, sinif=YENI, seed=sd, n=8, adim=1000, onsel=None if lam is None else onsel, onsel_agirlik=lam or 0.0, **kw)
                fid, cons, _ = olc_yeni(o, m)
                ck, sp = olc_koruma(o, m, taban_z)
                fs.append(fid); cs.append(cons); ks.append(ck); ss.append(sp)
            sat[(ad, lam)] = (np.mean(fs), np.mean(cs), np.mean(ks), np.mean(ss))
            print(f"{ad:8s} {'yok' if lam is None else f'λ={lam:g}':>7s} {ms(fs):>13s} {ms(cs):>15s} {ms(ks):>16s} {ms(ss):>14s}", flush=True)
    return sat


def deney_olcek(o, taban, taban_z):
    baslik("9. E5 çıkarımda ölçekle karıştırma: W = W0 + s (alpha/r) B A (LoRA r=4 dikkat + gömme; n = 32; tohum 0)")
    lm, _ = ince_ayar(o, taban, "lora", YENI, 0)
    print(f"{'s':>5s} {'FID(9)':>9s} {'tutarlılık(9)':>14s} {'tutarlılık(0-7)':>16s} {'sapma(0-7)':>11s}  merge farkı (|çıktı(LoRA, s) - çıktı(merge, s)|)")
    sat = []
    tohum_sabitle(5)
    z = torch.randn(256, 1, 4, 4, device=CIHAZ)
    t = torch.rand(256, device=CIHAZ)
    y = torch.randint(0, 8, (256,), device=CIHAZ)
    for s in (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0):
        for _, mm in lora_modulleri(lm):
            mm.s = s
        fid, cons, _ = olc_yeni(o, lm)
        ck, sp = olc_koruma(o, lm, taban_z)
        with torch.no_grad():
            fark = (lm(z, t, y) - birlestir(lm, s)(z, t, y)).abs().max().item()
        sat.append((s, fid, cons, ck, sp))
        print(f"{s:5.2f} {fid:9.2f} {cons:14.4f} {ck:16.4f} {sp:11.4f}  {fark:.1e}", flush=True)
    for _, mm in lora_modulleri(lm):
        mm.s = 1.0
    return sat


def deney_iki(o, taban, taban_z):
    baslik("10. E6 iki LoRA'nın birleşimi: sınıf 8 ve sınıf 9 için ayrı LoRA (r=4 dikkat + gömme; n = 32); tohum 0")
    l8, _ = ince_ayar(o, taban, "lora", 8, 0)
    l9, _ = ince_ayar(o, taban, "lora", 9, 0)
    d8, d9_ = delta_sozluk(l8), delta_sozluk(l9)
    kos, oran, ort_n8, ort_n9 = [], [], [], []
    for ad in d8:
        a, b = d8[ad].flatten().double(), d9_[ad].flatten().double()
        kos.append((a @ b / (a.norm() * b.norm())).item())
        oran.append(((a + b).norm() ** 2 / (a.norm() ** 2 + b.norm() ** 2)).item())
        ort_n8.append(a.norm().item()); ort_n9.append(b.norm().item())
    print(f"Delta W_8 ve Delta W_9 (katman başına {len(kos)} matris): Frobenius kosinüsü ortalama {np.mean(kos):+.4f}, en büyük |kosinüs| {np.max(np.abs(kos)):.4f};"
          f" ||dW8 + dW9||^2 / (||dW8||^2 + ||dW9||^2) ortalama {np.mean(oran):.4f} (1 = dik)")
    print(f"    ||dW8||_F ortalama {np.mean(ort_n8):.4f}, ||dW9||_F ortalama {np.mean(ort_n9):.4f}")
    print(f"{'model':36s} {'tut(8)':>8s} {'tut(9)':>8s} {'FID(8)':>8s} {'FID(9)':>8s} {'tut(0-7)':>9s} {'sapma(0-7)':>11s}")
    sat = []
    for ad, lm in (("taban", None), ("yalnız LoRA-8", [(l8, 8, 1.0)]), ("yalnız LoRA-9", [(l9, 9, 1.0)]),
                   ("LoRA-8 + LoRA-9 (1, 1)", [(l8, 8, 1.0), (l9, 9, 1.0)]),
                   ("LoRA-8 + LoRA-9 (0,5; 0,5)", [(l8, 8, 0.5), (l9, 9, 0.5)]),
                   ("LoRA-8 + LoRA-9 (0,75; 0,75)", [(l8, 8, 0.75), (l9, 9, 0.75)])):
        m = taban if lm is None else coklu_birlestir(taban, lm)
        fid8, c8, _ = olc_yeni(o, m, 8)
        fid9, c9, _ = olc_yeni(o, m, 9)
        ck, sp = olc_koruma(o, m, taban_z)
        sat.append((ad, c8, c9, fid8, fid9, ck, sp))
        print(f"{ad:36s} {c8:8.4f} {c9:8.4f} {fid8:8.2f} {fid9:8.2f} {ck:9.4f} {sp:11.4f}", flush=True)
    return sat, float(np.mean(kos)), float(np.mean(oran))


# ====================================================================== bellek
def bellek_olc(ad, yontem, r, hedef):
    """Tek yapılandırma: taze model, 5 eğitim adımı; tepe GPU belleği. Ayrı işlevde: önceki modelin grafı serbest kalır."""
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    taban_bellek = torch.cuda.memory_allocated()
    tohum_sabitle(0)
    m = d20.DiT(I=32, C=4, p=2, d=768, derinlik=12, bas=12, tur="adaln_sifir").to(CIHAZ)
    tum = sum(q.numel() for q in m.parameters())
    if yontem == "lora":
        for q in m.parameters():
            q.requires_grad_(False)
        lora_ekle(m, hedef, r)
        params = [q for _, mm in lora_modulleri(m) for q in (mm.A, mm.B)]
    else:
        params = list(m.parameters())
    egit = sum(q.numel() for q in params)
    opt = torch.optim.AdamW(params, lr=1e-4, fused=True)
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(5):
        z = torch.randn(16, 4, 32, 32, device=CIHAZ)
        t = torch.rand(16, device=CIHAZ)
        y = torch.randint(0, 10, (16,), device=CIHAZ)
        kayip = (m(z, t, y) - z).pow(2).mean()
        opt.zero_grad(set_to_none=True)
        kayip.backward()
        opt.step()
    torch.cuda.synchronize()
    sure = (time.time() - t0) / 5
    tepe = torch.cuda.max_memory_allocated() / 2**30
    print(f"{ad:26s} eğitilebilir {egit:>12,d} / {tum:,d} ({100 * egit / tum:6.3f}%)  tepe bellek {tepe:5.2f} GiB  adım {1000 * sure:6.1f} ms  (başlangıçta ayrılmış {taban_bellek / 2**30:.2f} GiB)")
    return egit, tepe, sure


def bellek():
    baslik("11. Bellek ölçümü: DiT-B/2 boyutu (d = 768, 12 blok, 32x32x4 gizil, batch 16, fp32, Adam); gerçek tepe GPU belleği")
    if CIHAZ != "cuda":
        print("GPU yok: atlandı")
        return {}
    sonuc = {}
    for ad, yontem, r, hedef in (("tam ince ayar", "tam", 0, None), ("LoRA r=4 dikkat", "lora", 4, DIKKAT), ("LoRA r=16 dikkat", "lora", 16, DIKKAT),
                                 ("LoRA r=16 tüm doğrusal", "lora", 16, TUM)):
        sonuc[ad] = bellek_olc(ad, yontem, r, hedef)
    return sonuc


# ====================================================================== şekiller
def sekiller(sonuc, ornek, rank_sat, olcek_sat, veri_sat, adim_sat, onsel_sat, taban_img):
    # Şekil A: örnekler
    gercek = None
    sat_adlari = list(ornek.keys())
    fig, ax = plt.subplots(len(sat_adlari), 1, figsize=(10, 1.15 * len(sat_adlari)))
    for a, ad in zip(ax, sat_adlari):
        sirt = torch.cat(list(ornek[ad][:10, 0]), dim=1).numpy()
        a.imshow(sirt, cmap="gray", vmin=0, vmax=1)
        a.set_xticks([]); a.set_yticks([])
        a.set_ylabel(ad, rotation=0, ha="right", va="center", fontsize=8)
    fig.suptitle("Etiket 9 ile üretim (aynı gürültü); satır = yöntem", fontsize=10)
    fig.tight_layout()
    fig.savefig(CIKTI / "0025_ornekler.png", dpi=110)
    plt.close(fig)
    # Şekil B: taramalar
    fig, ax = plt.subplots(1, 4, figsize=(17, 3.6))
    r = [x[0] for x in rank_sat]
    ax[0].plot(r, [x[1] for x in rank_sat], "o-", color="C0", label="FID(9)")
    ax[0].set_xscale("log", base=2); ax[0].set_xlabel("rank r"); ax[0].set_ylabel("FID(9)", color="C0")
    a2 = ax[0].twinx(); a2.plot(r, [x[2] for x in rank_sat], "s--", color="C1"); a2.set_ylabel("tutarlılık(9)", color="C1")
    ax[0].set_title("E2: rank taraması")
    s = [x[0] for x in olcek_sat]
    ax[1].plot(s, [x[2] for x in olcek_sat], "o-", label="tutarlılık(9)")
    ax[1].plot(s, [x[3] for x in olcek_sat], "s-", label="tutarlılık(0-7)")
    ax[1].set_xlabel("ölçek s"); ax[1].set_title("E5: ölçekle karıştırma"); ax[1].legend(fontsize=8)
    for ad, k in (("LoRA", "C0"), ("tam", "C3")):
        ns = (4, 8, 32, 128)
        ax[2].plot(ns, [veri_sat[(n, ad)][0] for n in ns], "o-", color=k, label=ad)
    ax[2].set_xscale("log", base=2); ax[2].set_xlabel("görüntü sayısı n"); ax[2].set_ylabel("FID(9)"); ax[2].set_title("E3: veri azlığı"); ax[2].legend(fontsize=8)
    for ad, k in (("LoRA", "C0"), ("tam", "C3")):
        st = (50, 150, 300, 1000, 3000)
        ax[3].plot(st, [adim_sat[(a, ad)][2] for a in st], "o-", color=k, label=ad)
    ax[3].axhline(1.0, color="gray", ls=":")
    ax[3].set_xscale("log"); ax[3].set_xlabel("adım (n = 8)"); ax[3].set_ylabel("kopya oranı"); ax[3].set_title("E3: ezber"); ax[3].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(CIKTI / "0025_tarama.png", dpi=110)
    plt.close(fig)


def main():
    if os.environ.get("LORA_YALNIZ_BELLEK"):          # yalnız bölüm 11 (ayrı çalıştırma; çıktı 11. bölümün yerine konur)
        bellek()
        print(f"\ntepe GPU bellek {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB (yalnız bölüm 11); toplam süre {time.time() - T0:.0f} sn")
        return
    print(f"torch {torch.__version__}, cihaz {CIHAZ}, {torch.cuda.get_device_name(0) if CIHAZ == 'cuda' else ''}")
    import peft
    print(f"peft {peft.__version__}")
    elle()
    sayilar()
    baslik("3. Ön eğitim: DiT (Ders 0020, adaLN-Zero, d = 128, 4 blok, p = 1), yalnız 0-7 rakamları; 8 ve 9 yeni")
    o = ortam_hazirla()
    taban, kayip, sure, nveri = on_egit(o)
    taban.eval()
    print(f"ön eğitim: {nveri} görüntü (0-7), {ON_EGITIM_ADIM} adım, son 500 adım ortalama kayıp {kayip:.4f}, {sure:.0f} sn; taban {say(taban, False):,} parametre")
    print(f"özellik boyutu {o.n_ozn}; sınıf 8 ve 9 gömme satırı ön eğitimde eğitilmedi (N(0, 0.02^2) ilk değeri): ||e_8|| = {taban.y_gom.weight[8].norm().item():.3f}, ||e_9|| = {taban.y_gom.weight[9].norm().item():.3f}, ||e_3|| = {taban.y_gom.weight[3].norm().item():.3f}")
    tz = taban_z_hesapla(o, taban)
    ck0, _ = olc_koruma(o, taban, tz)
    fid0, c90, img0 = olc_yeni(o, taban)
    c80 = olc_yeni(o, taban, 8)[1]
    print(f"taban: tutarlılık(0-7) = {ck0:.4f}; etiket 9: tutarlılık = {c90:.4f}, FID = {fid0:.2f}; etiket 8: tutarlılık = {c80:.4f}")
    testler(o, taban)
    sonuc, ornek = deney_e1(o, taban, tz)
    rank_sat = deney_rank(o, taban, tz)
    deney_rank_analizi(o, taban)
    veri_sat, adim_sat = deney_veri(o, taban, tz)
    onsel_sat = deney_onsel(o, taban, tz)
    olcek_sat = deney_olcek(o, taban, tz)
    deney_iki(o, taban, tz)
    tepe_deney = torch.cuda.max_memory_allocated() / 2**30 if CIHAZ == "cuda" else 0
    bellek()
    sekiller(sonuc, ornek, rank_sat, olcek_sat, veri_sat, adim_sat, onsel_sat, img0)
    if CIHAZ == "cuda":
        print(f"\ntepe GPU bellek (ön eğitim ve deneyler) {tepe_deney:.2f} GB; toplam süre {time.time() - T0:.0f} sn")


if __name__ == "__main__":
    main()
